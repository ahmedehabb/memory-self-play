"""verl tools for the per-episode memory store (plan M2.2).

Mirrors quarl/tool/search_tool.py, but talks to memory_server.py instead of the
wiki retriever, and is namespaced by episode_id.

Two tools:
  MemoryWriteTool  (writer phase only)  - memory_write(entries)
  MemorySearchTool (solver phase only)  - memory_search(query_list)

Phase availability is switched via the tool-config yaml (memory_write_tool_config.yaml
vs memory_search_tool_config.yaml) — the writer never gets a search tool and the
solver never gets a write tool.

episode_id is bound at instance creation from the dataset row's tools_kwargs
(create_kwargs: {episode_id: ...}); it is never model-controlled, so a trajectory
cannot read or write another episode's memory.
"""

import asyncio
import json
import logging
import os
import re
import threading
from typing import Any, Optional, Tuple
from uuid import uuid4

import requests

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema

try:
    # Newer veRL releases wrap multimodal tool output in a pydantic model.
    from verl.tools.schemas import ToolResponse as _VerlToolResponse
except ImportError:
    _VerlToolResponse = None


if _VerlToolResponse is None:
    class ToolResponse(str):
        """Text response compatible with Alibaba SSP's pinned veRL API.

        The a970718 veRL commit expects tool responses to be strings.  Keeping
        a ``text`` attribute also preserves the small unit-test and call-site
        surface written against newer veRL's ToolResponse model.
        """

        def __new__(cls, text: Optional[str] = None, **_kwargs):
            value = text or ""
            response = super().__new__(cls, value)
            response.text = text
            return response
else:
    ToolResponse = _VerlToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class MemoryServiceError(RuntimeError):
    """Memory infrastructure or protocol failed; the trajectory is unusable."""


class _MemoryToolBase(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        self.memory_service_url = config.get("memory_service_url")
        assert self.memory_service_url, "Configuration must include 'memory_service_url'"
        self.timeout = float(config.get("timeout", 30))
        if self.timeout <= 0:
            raise ValueError("memory tool timeout must be positive")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id: Optional[str] = None, **kwargs):
        if instance_id is None:
            instance_id = str(uuid4())
        episode_id = kwargs.get("episode_id")
        store_id = kwargs.get("store_id")
        revision = kwargs.get("revision")
        if (store_id is None) != (revision is None):
            raise ValueError("memory store_id and revision must be provided together")
        if store_id is not None and (
            not isinstance(store_id, str)
            or re.fullmatch(r"[0-9a-f]{32}", store_id) is None
        ):
            raise ValueError("memory store_id is not a canonical server identity")
        if revision is not None and (type(revision) is not int or revision < 0):
            raise ValueError("memory revision must be a nonnegative integer")
        self._instance_dict[instance_id] = {
            "episode_id": episode_id,
            "memory_store_id": store_id,
            "memory_revision": revision,
            "response": "",
            "reward": [],
            # Solver-search state is trajectory-local.  Keeping it here makes
            # duplicate suppression span separate tool turns, rather than only
            # the query_list inside one call.
            # A seeded verification turn (2026-08-10) claims, in its rendered
            # result text, that the search budget is already exhausted
            # (`search_calls_remaining=0`, "do not search again") -- but that
            # seeded turn never goes through this tool's own execute(), so
            # this counter previously started at 0 regardless of what the
            # text told the model, silently granting a full fresh budget. A
            # policy that searches anyway (ignoring the instruction, which
            # RL training does not guarantee) was then technically
            # permitted, and its real search always failed with a 404 (the
            # seeded episode is never created on the memory server --
            # confirmed via direct [EPDIAG] server-log tracing on the
            # overfit-ladder stage0 run: every qpropverify* episode had
            # `search` calls with no prior reset/write/commit at all).
            # `seeded_search_exhausted` sets the counter to this tool's own
            # `max_search_calls` (not a fixed count passed in from outside,
            # since the caller building `create_kwargs` does not know this
            # tool instance's own limit) so ANY subsequent real call hits
            # the existing budget-exhausted branch immediately -- same clean
            # message an honored instruction would have produced, never an
            # HTTP request against an episode that was never created.
            "search_calls": (
                self.max_search_calls
                if kwargs.get("seeded_search_exhausted") else 0
            ),
            "normalized_queries": set(),
            "query_history": [],
            "returned_entry_ids": set(),
            # The original solver question is environment-bound, not
            # model-authored. A configured search tool may rank it alongside
            # the model's focused first query to reduce one-query recall loss.
            "bound_question": kwargs.get("bound_question"),
            # Retrieval budgets can be routed by the environment-known
            # question type. This value is never model-controlled.
            "bound_qtype": kwargs.get("bound_qtype"),
        }
        if _VerlToolResponse is None:
            return instance_id
        return instance_id, ToolResponse()

    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.memory_service_url.rstrip('/')}/{endpoint}"
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict):
            raise MemoryServiceError(
                f"memory {endpoint} returned a non-object response"
            )
        return body

    def _episode_id(self, instance_id: str) -> Optional[str]:
        return self._instance_dict.get(instance_id, {}).get("episode_id")

    @staticmethod
    def _bind_lifecycle(state: dict, result: dict, *, write: bool = False) -> None:
        """Validate and bind one response to this trajectory's exact store."""
        store_id = result.get("store_id")
        revision = result.get("revision")
        if not isinstance(store_id, str) or re.fullmatch(
            r"[0-9a-f]{32}", store_id
        ) is None:
            raise ValueError("memory response has an invalid store_id")
        if type(revision) is not int or revision < 0:
            raise ValueError("memory response has an invalid revision")
        expected_store_id = state.get("memory_store_id")
        expected_revision = state.get("memory_revision")
        if expected_store_id is None:
            state["memory_store_id"] = store_id
            state["memory_revision"] = revision
            return
        if store_id != expected_store_id:
            raise ValueError(
                "memory store changed during one trajectory: "
                f"expected {expected_store_id}, got {store_id}"
            )
        allowed_revisions = (
            {expected_revision, expected_revision + 1}
            if write else {expected_revision}
        )
        if revision not in allowed_revisions:
            raise ValueError(
                "memory revision changed unexpectedly during one trajectory: "
                f"expected {sorted(allowed_revisions)}, got {revision}"
            )
        state["memory_revision"] = revision

    async def calc_reward(self, instance_id: str, **kwargs):
        return self._instance_dict[instance_id]["reward"]

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)


class MemoryWriteTool(_MemoryToolBase):
    """Writer-phase tool: append entries to the episode's memory store.

    Tool parameters (model-generated):
        entries: list[str]                       - plain adds (stage 1)
                 or list[{op, id?, text?}]       - add/update/delete ops (stage 2)
    """

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[ToolResponse, float, dict]:
        entries = parameters.get("entries")
        if not entries or not isinstance(entries, list):
            msg = "Error: 'entries' is missing, empty, or not a list."
            return ToolResponse(text=json.dumps({"result": msg})), 0.0, {}

        episode_id = self._episode_id(instance_id)
        if not episode_id:
            raise MemoryServiceError("memory write trajectory has no episode_id")

        try:
            state = self._instance_dict[instance_id]
            payload = {"episode_id": episode_id, "entries": entries}
            if state.get("memory_store_id"):
                payload["store_id"] = state["memory_store_id"]
            result = await asyncio.to_thread(self._post, "write", payload)
            if result.get("ok"):
                self._bind_lifecycle(state, result, write=True)
                skipped = list(result.get("near_duplicates_skipped") or [])
                text = json.dumps({
                    "result": "written" if not skipped else "written with near-duplicate adds skipped",
                    "n_entries": result["n_entries"],
                    "total_tokens": result["total_tokens"],
                    "budget_tokens": result["budget_tokens"],
                    "operations_applied": len(result.get("results") or []),
                    "near_duplicates_skipped": skipped,
                })
            else:
                text = json.dumps({"result": f"write rejected: {result.get('error')}", **{
                    k: result[k] for k in ("budget_tokens", "would_be_tokens", "current_tokens") if k in result}})
            metrics = {
                "ok": bool(result.get("ok")),
                "total_tokens": result.get("total_tokens", 0),
                "operations_applied": len(result.get("results") or []),
                "near_duplicates_skipped": len(result.get("near_duplicates_skipped") or []),
            }
            return ToolResponse(text=text), 0.0, metrics
        except Exception as e:
            logger.exception("[MemoryWriteTool] infrastructure failure")
            raise MemoryServiceError("memory write service failed") from e


class MemorySearchTool(_MemoryToolBase):
    """Solver-phase search over committed memory; dense is the safe default."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.topk = int(config.get("topk", 3))
        self.source_ledger_topk = int(config.get("source_ledger_topk", 0))
        self.topk_by_qtype = {
            str(key): int(value)
            for key, value in dict(config.get("topk_by_qtype", {}) or {}).items()
        }
        self.source_ledger_topk_by_qtype = {
            str(key): int(value)
            for key, value in dict(
                config.get("source_ledger_topk_by_qtype", {}) or {}
            ).items()
        }
        # Stage 4 forbids BM25/hybrid. Keep explicit legacy backends readable
        # for artifact replay, but a missing config must never silently opt the
        # live solver into lexical retrieval.
        self.backend = str(config.get("backend", "dense"))
        self.min_score = float(config.get("min_score", 0.0))
        self.dense_query_prefix = str(config.get("dense_query_prefix", ""))
        self.dense_weight = float(config.get("dense_weight", 0.5))
        self.include_bound_question_query = bool(
            config.get("include_bound_question_query", False)
        )
        self.max_search_calls = int(config.get("max_search_calls", 3))
        self.near_duplicate_threshold = float(
            config.get("near_duplicate_threshold", 0.6)
        )
        if self.topk < 1:
            raise ValueError("topk must be at least 1")
        if self.source_ledger_topk < 0:
            raise ValueError("source_ledger_topk must be nonnegative")
        if any(value < 1 for value in self.topk_by_qtype.values()):
            raise ValueError("every qtype-specific topk must be at least 1")
        if any(value < 0 for value in self.source_ledger_topk_by_qtype.values()):
            raise ValueError(
                "every qtype-specific source_ledger_topk must be nonnegative"
            )
        if self.backend not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"unsupported memory search backend: {self.backend}")
        if self.min_score < 0:
            raise ValueError("min_score must be nonnegative")
        if len(self.dense_query_prefix) > 256:
            raise ValueError("dense_query_prefix must be at most 256 characters")
        if not 0.0 <= self.dense_weight <= 1.0:
            raise ValueError("dense_weight must be in [0, 1]")
        if self.max_search_calls < 1:
            raise ValueError("max_search_calls must be at least 1")
        if not 0.0 <= self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in [0, 1]")
        # BM25 has no length ceiling, so only a dense/hybrid backend needs a
        # query-length guard at all. Word/character counts are approximations
        # of what the encoder's own tokenizer would produce and can be wrong
        # in either direction (heavy subword fragmentation on code, rare
        # names, or non-English text can blow the real token count while
        # staying under a word-count guess). Load the exact same tokenizer
        # the memory server's encoder uses (reported via GET /status) and
        # get an exact pre-flight token count instead -- no proxy, no safety
        # margin to tune. If the server can't report a real local encoder
        # (unreachable, or an API-based OpenAIDenseEncoder with no fixed
        # limit and no local tokenizer to load), there is no approximate
        # fallback: this guard is simply not enforced, and the memory
        # server's own strict, deliberately uncaught raise remains the one
        # authority on the limit in that case.
        self._dense_tokenizer = None
        self.max_query_tokens = None
        self._dense_tokenizer_lock = threading.Lock()
        if self.backend in ("dense", "hybrid"):
            self._dense_tokenizer, self.max_query_tokens = self._load_dense_tokenizer()
        self._stopwords = {"a", "an", "and", "or", "the", "when", "where", "what", "who"}

    def _load_dense_tokenizer(self):
        try:
            resp = requests.get(f"{self.memory_service_url.rstrip('/')}/status", timeout=self.timeout)
            resp.raise_for_status()
            status = resp.json()
            limit = status.get("dense_max_position_tokens")
            model_path = status.get("dense_encoder_model_path")
            if not (isinstance(limit, (int, float)) and limit > 0 and model_path):
                return None, None
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        except Exception:
            return None, None
        return tokenizer, int(limit)

    def _query_token_count(self, query: str) -> int:
        # Same thread-safety hazard as the server's DenseEncoder (HF fast
        # tokenizers are not safe under genuinely concurrent calls on one
        # instance): this tool instance is shared across every trajectory's
        # concurrent execute() calls, so lock around the one tokenizer
        # instance rather than assume single-threaded access.
        with self._dense_tokenizer_lock:
            return len(self._dense_tokenizer(query)["input_ids"])

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalize only surface form; never semantically rewrite a query."""
        return " ".join(re.findall(r"\w+", query.casefold()))

    def _query_terms(self, query: str) -> set[str]:
        """Content terms used only to reject redundant follow-up searches.

        A light plural fold catches real repetitions such as ``pet names`` vs
        ``pets names`` without pretending to be a semantic rewriter. The
        threshold is deliberately the same token-Jaccard family used by the
        self-play novelty diagnostics.
        """
        terms = set()
        for token in re.findall(r"\w+", query.casefold()):
            if token in self._stopwords:
                continue
            if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            terms.add(token)
        return terms

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[ToolResponse, float, dict]:
        state = self._instance_dict.get(instance_id)
        if state is None:
            raise MemoryServiceError("memory search trajectory is not initialized")

        # Count attempted tool calls, including duplicate/invalid calls.  If
        # duplicates were free, a policy could loop on them until the outer
        # assistant-turn cap and once again fail to leave a final-answer turn.
        state["search_calls"] += 1
        call_number = state["search_calls"]
        if call_number > self.max_search_calls:
            text = json.dumps({
                "result": (
                    "search budget exhausted; answer now using the information "
                    "already returned. Do not issue another search."
                ),
                "search_calls_used": self.max_search_calls,
                "search_calls_limit": self.max_search_calls,
            })
            state["reward"].append(text.strip())
            return ToolResponse(text=text), 0.0, {
                "query_count": 0,
                "valid_queries": 0,
                "invalid_queries": 0,
                "duplicate_queries": 0,
                "near_duplicate_queries": 0,
                "total_results": 0,
                "new_results": 0,
                "search_budget_exhausted": 1,
                "force_answer": 1,
            }

        query_list = parameters.get("query_list")
        if not query_list or not isinstance(query_list, list):
            msg = "Error: 'query_list' is missing, empty, or not a list."
            return ToolResponse(text=json.dumps({
                "result": msg,
                "search_calls_remaining": max(0, self.max_search_calls - call_number),
            })), 0.0, {
                "query_count": 0, "valid_queries": 0, "invalid_queries": 1,
                "duplicate_queries": 0, "near_duplicate_queries": 0,
                "total_results": 0, "new_results": 0,
                "search_budget_exhausted": int(call_number >= self.max_search_calls),
            }

        cleaned, normalized_this_call = [], set()
        accepted_term_sets = []
        prior_term_sets = state.setdefault("query_term_sets", [])
        invalid, duplicates, near_duplicates, too_long = 0, 0, 0, 0
        for query in query_list:
            query = str(query).strip()
            normalized = self._normalize_query(query)
            content = [
                token.lower() for token in re.findall(r"\w+", query)
                if token.lower() not in self._stopwords
            ]
            if not content:
                invalid += 1
                continue
            # Reject (never silently truncate or re-rank around) a query that
            # would exceed the memory server's dense encoder's architectural
            # token limit -- give the model explicit, actionable feedback
            # here at the tool boundary, the same "reject with a clear
            # message" policy already used below for duplicate/invalid/
            # budget-exhausted queries, rather than the memory server
            # crashing on it. Exact count from the real encoder tokenizer,
            # not a word/character approximation.
            dense_query = f"{self.dense_query_prefix}{query}"
            if (
                self._dense_tokenizer is not None
                and self._query_token_count(dense_query) > self.max_query_tokens
            ):
                too_long += 1
                continue
            if (
                normalized in normalized_this_call
                or normalized in state["normalized_queries"]
            ):
                duplicates += 1
                continue
            terms = self._query_terms(query)
            if any(
                terms and previous
                and len(terms & previous) / len(terms | previous)
                >= getattr(self, "near_duplicate_threshold", 0.6)
                for previous in prior_term_sets + accepted_term_sets
            ):
                near_duplicates += 1
                continue
            normalized_this_call.add(normalized)
            state["normalized_queries"].add(normalized)
            state.setdefault("query_history", []).append(query)
            accepted_term_sets.append(terms)
            cleaned.append(query)
        bound_question_added = False
        bound_question = str(state.get("bound_question") or "").strip()
        if (
            call_number == 1
            and getattr(self, "include_bound_question_query", False)
            and bound_question
        ):
            normalized = self._normalize_query(bound_question)
            content = [
                token.lower() for token in re.findall(r"\w+", bound_question)
                if token.lower() not in self._stopwords
            ]
            dense_query = f"{self.dense_query_prefix}{bound_question}"
            within_dense_limit = (
                self._dense_tokenizer is None
                or self._query_token_count(dense_query) <= self.max_query_tokens
            )
            if (
                content
                and within_dense_limit
                and normalized not in normalized_this_call
                and normalized not in state["normalized_queries"]
            ):
                normalized_this_call.add(normalized)
                state["normalized_queries"].add(normalized)
                state.setdefault("query_history", []).append(bound_question)
                # The environment-added full question improves first-call
                # recall, but it must not make a later model-authored facet
                # query look redundant.  For example, after the environment
                # adds "What are John and James' favorite games?", focused
                # follow-ups for John and James independently are necessary,
                # not wasteful.  Keep exact-string suppression via
                # normalized_queries, but reserve semantic near-duplicate
                # suppression for queries the model itself chose.
                cleaned.append(bound_question)
                bound_question_added = True
        prior_term_sets.extend(accepted_term_sets)
        if not cleaned:
            remaining = max(0, self.max_search_calls - call_number)
            if too_long:
                result = (
                    "query too long; use a short, focused query (a few keywords), not a long passage."
                    if remaining
                    else "search budget exhausted; answer now using the information already returned."
                )
            elif duplicates:
                result = (
                    "that normalized query was already searched; "
                    + (
                        "use a genuinely different query."
                        if remaining
                        else "search budget exhausted; answer now using the information already returned."
                    )
                )
            elif near_duplicates:
                result = (
                    "that query is a near-duplicate of one already searched; "
                    + (
                        "search a different entity/event or answer from existing evidence."
                        if remaining
                        else "search budget exhausted; answer now using the information already returned."
                    )
                )
            else:
                result = (
                    "invalid search query; use people plus event keywords."
                    if remaining
                    else "search budget exhausted; answer now using the information already returned."
                )
            text = json.dumps({
                "result": result,
                "search_calls_remaining": remaining,
                "queries_already_searched": list(state.get("query_history", [])),
                **({
                    "instruction": "do not repeat those queries; answer now from prior evidence"
                } if remaining == 0 else {}),
            })
            state["reward"].append(text.strip())
            return ToolResponse(text=text), -0.1, {
                "query_count": len(query_list), "valid_queries": 0,
                "invalid_queries": invalid, "duplicate_queries": duplicates,
                "near_duplicate_queries": near_duplicates,
                "too_long_queries": too_long,
                "total_results": 0, "new_results": 0,
                "search_budget_exhausted": int(remaining == 0),
                "force_answer": int(remaining == 0),
            }

        episode_id = self._episode_id(instance_id)
        if not episode_id:
            raise MemoryServiceError("memory search trajectory has no episode_id")

        try:
            bound_qtype = str(state.get("bound_qtype") or "")
            retrieval_topk = getattr(self, "topk_by_qtype", {}).get(
                bound_qtype, self.topk
            )
            source_ledger_topk = getattr(
                self, "source_ledger_topk_by_qtype", {}
            ).get(
                bound_qtype, getattr(self, "source_ledger_topk", 0)
            )
            search_payload = {
                "episode_id": episode_id,
                "queries": cleaned,
                "topk": retrieval_topk,
                "source_ledger_topk": source_ledger_topk,
                "backend": self.backend,
                "min_score": self.min_score,
                "dense_query_prefix": self.dense_query_prefix,
                "dense_weight": self.dense_weight,
            }
            if state.get("memory_store_id"):
                search_payload["store_id"] = state["memory_store_id"]
            result = await asyncio.to_thread(
                self._post, "search", search_payload
            )
            if result.get("ok") is not True:
                raise ValueError(
                    f"memory search rejected: {result.get('error', 'unknown error')}"
                )
            if result.get("committed") is not True:
                raise ValueError("memory search response is not from a committed store")
            self._bind_lifecycle(state, result)
            hits = result.get("result", [])
            if not isinstance(hits, list) or len(hits) != len(cleaned) or any(
                not isinstance(docs, list) for docs in hits
            ):
                raise ValueError("malformed memory search response")
            returned = []
            seen_ids = state["returned_entry_ids"]
            omitted_seen_ids = []
            for q, docs in zip(cleaned, hits):
                for d in docs:
                    entry_id = d.get("id")
                    if not isinstance(entry_id, str) or not re.fullmatch(
                        r"m[1-9]\d*", entry_id
                    ):
                        raise ValueError(
                            f"memory search returned invalid entry id {entry_id!r}"
                        )
                    if entry_id in seen_ids:
                        if entry_id not in omitted_seen_ids:
                            omitted_seen_ids.append(entry_id)
                        continue
                    seen_ids.add(entry_id)
                    returned.append({
                        "id": entry_id,
                        "fact": d.get("fact", d.get("contents", d.get("text", ""))),
                        "timestamps": d.get("timestamps", []),
                        "history": [
                            {
                                "fact": h.get("fact", ""),
                                "status": h.get("status", "superseded"),
                                "timestamps": [s.get("timestamp", "unknown")
                                               for s in h.get("source_sessions", [])],
                            }
                            for h in d.get("history", [])
                        ],
                    })
            remaining = max(0, self.max_search_calls - call_number)
            if returned:
                result_text: Any = returned
            elif any(hits):
                result_text = "no new results; entries returned by earlier searches were omitted"
            else:
                result_text = "no results"
            text = json.dumps({
                "result": result_text,
                "search_calls_remaining": remaining,
                "queries_executed": cleaned,
                "bound_question_query_added": bound_question_added,
                **({
                    "required_next_action": (
                        "multi_hop retrieval is not complete after one search: "
                        "issue one genuinely distinct search for the missing "
                        "person, event, time period, or list facet before answering"
                    )
                } if bound_qtype == "multi_hop" and call_number == 1 and remaining else {}),
                **({
                    "previously_returned_ids_omitted": omitted_seen_ids,
                } if omitted_seen_ids else {}),
                **({
                    "instruction": "answer now using the information already returned; do not search again"
                } if remaining == 0 else {}),
            }, ensure_ascii=False)
            state["reward"].append(text.strip())
            return ToolResponse(text=text), 0.0, {
                "query_count": len(query_list), "valid_queries": len(cleaned),
                "bound_question_queries": int(bound_question_added),
                "retrieval_topk": retrieval_topk,
                "source_ledger_topk": source_ledger_topk,
                "invalid_queries": invalid, "duplicate_queries": duplicates,
                "near_duplicate_queries": near_duplicates,
                "total_results": sum(len(d) for d in hits),
                "new_results": len(returned),
                "previously_returned_results_omitted": len(omitted_seen_ids),
                "search_budget_exhausted": int(remaining == 0),
                "force_answer": int(remaining == 0),
            }
        except Exception as e:
            logger.exception("[MemorySearchTool] infrastructure failure")
            raise MemoryServiceError("memory search service failed") from e
