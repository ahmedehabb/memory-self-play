"""M5.1: zero-shot memory-QA evaluation harness.

Protocol: stream a benchmark conversation through the writer (window by window,
entries appended to one per-conversation memory under a total budget) -> committed
M -> solver answers the OFFICIAL benchmark questions from M alone. Reports
per-category accuracy (EM + judge model-match).

Writer/solver run against an OpenAI-compatible endpoint, so the same harness
evaluates:
  - the frozen-writer baseline (base checkpoint endpoint) — zero-cost baseline
  - trained checkpoints (serve them with vllm/sglang first)
  - the no-memory ceiling: --mode full-history stuffs the raw dialog instead of M

Usage:
  python examples/memsp/eval_zero_shot.py --base-url http://hkn0905:5000/v1 \
      --model judge --benchmark locomo --mode memory --tag frozen_writer
"""

import argparse
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(REPO))
from quarl.memsp.stage2_prompts import (  # noqa: E402
    WRITER_OPS_JSON_SCHEMA, WRITER_OPS_SYSTEM, WRITER_OPS_TEMPLATE, apply_ops_locally,
    attach_provenance, charged_text, render_memory, render_sessions,
    render_writer_review_memory, retrieve_entries_multiquery, session_turn_queries,
    writer_output_contract_text, writer_review_messages, writer_update_guidance_text,
)
from quarl.memsp.locomo import apply_locomo_qa_repairs  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    deduplicate_exact_writer_operations,
    parse_and_validate_writer_operations,
    solver_search_messages,
)

# Reuse the exact current trainer prompts.  This harness used to carry an old
# copy that forced <think> tags and promised unlimited searching, making its
# reported zero-shot score incomparable to production validation.
SOLVER_SYSTEM = MemSPRayTrainer.SOLVER_SYSTEM
SOLVER_SEARCH_TEMPLATE = MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE
SOLVER_TEMPLATE = MemSPRayTrainer.SOLVER_TEMPLATE

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
ENTRY_RE = re.compile(r"^\s*[-*]\s+(.+)$", re.MULTILINE)
_LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)


def strip_leading_think(text: str) -> str:
    """Drop a native-thinking prefix so downstream parsing sees only the
    structured output. Qwen3 reasons inside <think>...</think> by default;
    this is deliberately kept ON (it measurably improves writer/solver
    quality here) rather than disabled, so every parser that expects strict
    structured output (ops JSON, <answer> tags) must strip this prefix first.
    """
    return _LEADING_THINK_RE.sub("", str(text or "")).strip()


def memory_call(base_url, endpoint, payload, timeout=60):
    r = requests.post(f"{base_url.rstrip('/')}/{endpoint}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def normalize(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    em = float(p == g or (g and g in p))
    pt, gt = p.split(), g.split()
    common = len(set(pt) & set(gt))
    if not pt or not gt or common == 0:
        return em, 0.0
    prec, rec = common / len(pt), common / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def load_longmemeval(path, limit):
    """LongMemEval: one official question per haystack of ~50 sessions.

    Emits the same conversation structure as load_locomo; category = question_type.
    The question_date is appended to the question so temporal reasoning is possible.
    """
    items = json.load(open(path))
    convs = []
    for it in items[: limit or None]:
        sessions = []
        for sid, date, sess in zip(it["haystack_session_ids"], it["haystack_dates"], it["haystack_sessions"]):
            turns = [
                {"speaker": "user" if m.get("role") == "user" else "assistant", "text": m.get("content") or ""}
                for m in sess if m.get("content")
            ]
            if turns:
                sessions.append({"session_id": str(sid), "timestamp": str(date), "turns": turns})
        q = it["question"]
        if it.get("question_date"):
            q = f"{q} (question asked on {it['question_date']})"
        convs.append({
            "conv_id": it["question_id"],
            "sessions": sessions,
            "qa": [{"question": q, "answer": it["answer"], "category": it.get("question_type", "unknown")}],
        })
    return convs


def load_locomo(path, limit):
    convs = []
    samples = apply_locomo_qa_repairs(json.load(open(path)))
    for sample in samples[: limit or None]:
        conv = sample["conversation"]
        sessions, k = [], 1
        while f"session_{k}" in conv:
            turns = []
            for t in conv[f"session_{k}"] or []:
                text = t.get("text") or ""
                if t.get("blip_caption"):
                    text = f"{text} [shared photo: {t['blip_caption']}]".strip()
                turns.append({"speaker": t["speaker"], "text": text})
            if turns:
                sessions.append({"session_id": f"s{k}", "timestamp": conv.get(f"session_{k}_date_time", ""), "turns": turns})
            k += 1
        qa = [q for q in sample["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("answer") is not None]
        convs.append({"conv_id": sample["sample_id"], "sessions": sessions, "qa": qa})
    return convs


class Runner:
    def __init__(self, base_url, model, api_key="none", timeout=120, tokenizer=None, memory_url=None,
                 writer_dense_retriever=None):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model = model
        self.tokenizer = tokenizer
        self.memory_url = memory_url
        # 2026-09-01: default None keeps the writer's own working-set
        # retrieval on BM25 (unchanged); pass a WriterMemoryDenseRetriever
        # (see quarl/memsp/stage2_prompts.py) to A/B it against dense.
        self.writer_dense_retriever = writer_dense_retriever

    def chat(self, system, user, temperature=0.0, max_tokens=700, json_schema=None):
        # Thinking stays ON (validated to help quality here); callers that
        # need strict structured output must run strip_leading_think() on
        # the result before parsing, and must budget max_tokens generously
        # enough for the <think> block plus the actual answer. For a JSON
        # response, prefer passing json_schema (sglang grammar-constrained
        # decoding applied after </think>) over hoping the model closes its
        # own JSON cleanly -- an unconstrained writer reliably appended one
        # stray trailing character after an otherwise-valid ops object.
        return self.chat_messages(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=json_schema,
        )

    def chat_messages(self, messages, temperature=0.0, max_tokens=700, json_schema=None):
        extra_body = {}
        if json_schema is not None:
            extra_body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema},
            }
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature, max_tokens=max_tokens,
            extra_body=extra_body,
        )
        return r.choices[0].message.content.strip()

    def write_memory(self, sessions, episode_id, budget_base=2500, budget_ratio=0.60,
                     budget_cap=0):
        """Stage-4 protocol (matches training): maintain ONE store across the
        stream via ADD/UPDATE/DELETE ops under the per-session budget schedule.

        budget = max(budget_base, ceil(budget_ratio * total raw-dialogue
        tokens across the whole conversation)), uncapped by default -- this
        mirrors MemSPRayTrainer._prefix_budget / rl_config.yaml's
        memsp.prefix_refresh block (budget_base=2500, budget_ratio=0.60,
        budget_cap=0, "held-out floor avoiding valid whole-session
        rejection"). The old defaults here (128 + 100/session, capped 4096)
        were roughly 10x too small: with a real conversation's per-session
        token count, the writer's natural output routinely exceeded that
        budget and the server rejects a whole-batch budget violation
        atomically -- nothing from that session gets written at all.

        The trainer recomputes this per training WINDOW (a fresh store each
        time); this eval streams one store across an ENTIRE conversation, and
        the memory server rejects any /write whose budget_tokens differs from
        the value the episode was created with ("budget mismatch for
        existing episode") -- so the budget must be fixed once upfront over
        the full conversation, not recomputed to grow with cumulative intake
        every session (that silently broke every write past the point where
        the recomputed value first changed, with only the visible symptom
        being a tiny final memory bank).

        Writes go through the real memory server (not a local Python replay)
        so entries get the same source_sessions-based relative-date
        resolution and dense-embedding indexing the trainer relies on -- a
        local replay that never attaches source_sessions silently produced
        entries with unresolved "yesterday"/"last week" wording that the
        solver then answered literally.
        """
        memory_call(self.memory_url, "reset", {"episode_id": episode_id})
        total_tokens = (
            len(self.tokenizer.encode(render_sessions(sessions), add_special_tokens=False))
            if self.tokenizer is not None else len(render_sessions(sessions).split())
        )
        budget = max(budget_base, math.ceil(budget_ratio * total_tokens))
        if budget_cap > 0:
            budget = min(budget_cap, budget)
        audit = defaultdict(int)
        audit["sessions"] = len(sessions)
        audit["budget_tokens"] = budget
        entries: list[dict] = []
        next_memory_id = 0
        for k, sess in enumerate(sessions):
            bank_tokens = (
                sum(len(self.tokenizer.encode(charged_text(e), add_special_tokens=False)) for e in entries)
                if self.tokenizer is not None
                else sum(len(charged_text(e).split()) for e in entries)
            )
            working = retrieve_entries_multiquery(
                entries, session_turn_queries([sess]), topk=24,
                dense_retriever=self.writer_dense_retriever,
            )
            session_text = render_sessions([sess])
            source_span_ids = [
                f"{sess['session_id']}:{turn_index}"
                for turn_index, _turn in enumerate(sess.get("turns", []), 1)
            ]
            addressable_ids = [
                str(entry["id"])
                for entry in working if entry.get("id") is not None
            ]
            prompt = WRITER_OPS_TEMPLATE.format(
                budget=budget, bank_tokens=bank_tokens, bank_entries=len(entries),
                shown_entries=len(working), memory=render_memory(working), sessions=session_text,
                output_contract=writer_output_contract_text(),
                update_guidance=writer_update_guidance_text(False))
            try:
                draft_raw = self.chat(
                    WRITER_OPS_SYSTEM, prompt, temperature=0.0, max_tokens=6144,
                    json_schema=WRITER_OPS_JSON_SCHEMA,
                )
            except Exception:
                audit["generation_failures"] += 1
                continue
            draft = strip_leading_think(draft_raw)
            draft_ops, draft_diagnostics = parse_and_validate_writer_operations(
                draft,
                allowed_source_span_ids=source_span_ids,
                addressable_memory_ids=addressable_ids,
            )
            audit["draft_contract_valid"] += int(
                bool(draft_diagnostics.get("contract_valid"))
            )
            cited_spans = {
                str(span_id)
                for operation in draft_ops
                for span_id in (operation.get("source_span_ids") or [])
            }
            draft_for_review = draft
            if not draft_diagnostics.get("contract_valid", False):
                draft_for_review = "(invalid draft omitted; reconstruct from the evidence)"
            elif len(draft_for_review) > 12000:
                draft_for_review = (
                    "(oversized draft omitted; reconstruct from the evidence while "
                    "preserving all durable facts)"
                )
            review_messages = writer_review_messages(
                memory=render_writer_review_memory(working),
                sessions=session_text,
                draft=draft_for_review,
                diagnostic=json.dumps(
                    draft_diagnostics, ensure_ascii=False, sort_keys=True
                ),
                unreferenced_spans=sorted(set(source_span_ids) - cited_spans),
                native_thinking=True,
                budget=budget,
                bank_tokens=bank_tokens,
                bank_entries=len(entries),
            )
            try:
                review_raw = self.chat_messages(
                    review_messages, temperature=0.0, max_tokens=6144,
                    json_schema=WRITER_OPS_JSON_SCHEMA,
                )
            except Exception:
                review_raw = ""
            review = strip_leading_think(review_raw)
            review_ops, review_diagnostics = parse_and_validate_writer_operations(
                review,
                allowed_source_span_ids=source_span_ids,
                addressable_memory_ids=addressable_ids,
            )
            review_valid = bool(review_diagnostics.get("contract_valid"))
            draft_valid = bool(draft_diagnostics.get("contract_valid"))
            audit["review_contract_valid"] += int(review_valid)
            audit["review_rescues"] += int(review_valid and not draft_valid)
            audit["review_damages"] += int(draft_valid and not review_valid)

            if review_valid:
                ops, diagnostics, selected_source = (
                    review_ops, review_diagnostics, "review"
                )
            elif draft_valid:
                ops, diagnostics, selected_source = (
                    draft_ops, draft_diagnostics, "draft_contract_fallback"
                )
            else:
                recovery_messages = writer_review_messages(
                    memory=render_writer_review_memory(working),
                    sessions=session_text,
                    draft=(
                        "(both prior transactions were invalid; reconstruct a "
                        "complete transaction from the literal evidence)"
                    ),
                    diagnostic=json.dumps({
                        "first_pass": draft_diagnostics,
                        "review": review_diagnostics,
                    }, ensure_ascii=False, sort_keys=True),
                    unreferenced_spans=source_span_ids,
                    native_thinking=False,
                    budget=budget,
                    bank_tokens=bank_tokens,
                    bank_entries=len(entries),
                )
                try:
                    recovery_raw = self.chat_messages(
                        recovery_messages, temperature=0.0, max_tokens=6144,
                        json_schema=WRITER_OPS_JSON_SCHEMA,
                    )
                except Exception:
                    recovery_raw = ""
                recovery_ops, recovery_diagnostics = (
                    parse_and_validate_writer_operations(
                        strip_leading_think(recovery_raw),
                        allowed_source_span_ids=source_span_ids,
                        addressable_memory_ids=addressable_ids,
                    )
                )
                if recovery_diagnostics.get("contract_valid", False):
                    ops, diagnostics, selected_source = (
                        recovery_ops, recovery_diagnostics, "contract_recovery"
                    )
                    audit["contract_recoveries"] += 1
                else:
                    ops, diagnostics, selected_source = [], recovery_diagnostics, "invalid"

            audit[f"selected_{selected_source}"] += 1
            if not diagnostics.get("contract_valid", False):
                audit["contract_rejections"] += 1
                continue
            audit["contract_valid"] += 1
            ops, dropped = deduplicate_exact_writer_operations(ops)
            audit["exact_duplicate_operations_dropped"] += dropped
            if not ops:
                audit["valid_zero_op"] += 1
                continue
            audit["operations_emitted"] += len(ops)
            # attach_provenance (stage2_prompts.py) is what the real trainer
            # uses to enrich both "add" and "update" ops before /write -- it
            # strips model-hallucinated fake provenance markup, validates
            # source_span_ids against the actual turns shown, resolves
            # day-precise relative dates inline, and correctly attaches
            # source_sessions for updates too (an earlier hand-rolled version
            # here only set it on "add", which silently wiped an updated
            # entry's timestamp -- merge_structured_entry replaces
            # source_sessions wholesale rather than merging with the prior
            # entry's provenance). Any invalid op rejects the whole batch,
            # matching memsp_ray_trainer.py's own handling of this exact call.
            try:
                wire_entries = [attach_provenance(op, [sess]) for op in ops]
            except (TypeError, ValueError):
                audit["provenance_rejections"] += 1
                continue
            counter = None if self.tokenizer is None else (
                lambda text: len(self.tokenizer.encode(text, add_special_tokens=False))
            )
            next_entries, candidate_next_id, apply_stats = apply_ops_locally(
                entries, wire_entries, budget, next_memory_id, count_tokens=counter
            )
            # Match validation/prefix selection: a budget-bloated review must
            # not erase a feasible independently valid draft.
            if (
                apply_stats.get("transaction_rejected", 0)
                and selected_source == "review"
                and draft_valid
            ):
                fallback_ops, _ = deduplicate_exact_writer_operations(draft_ops)
                try:
                    fallback_wire = [
                        attach_provenance(operation, [sess])
                        for operation in fallback_ops
                    ]
                    fallback_entries, fallback_next_id, fallback_stats = (
                        apply_ops_locally(
                            entries, fallback_wire, budget, next_memory_id,
                            count_tokens=counter,
                        )
                    )
                except (TypeError, ValueError):
                    fallback_stats = {"transaction_rejected": 1}
                if not fallback_stats.get("transaction_rejected", 0):
                    wire_entries = fallback_wire
                    next_entries = fallback_entries
                    candidate_next_id = fallback_next_id
                    apply_stats = fallback_stats
                    selected_source = "draft_budget_fallback"
                    audit["selected_review"] -= 1
                    audit["selected_draft_budget_fallback"] += 1
            if apply_stats.get("transaction_rejected", 0):
                audit["local_transaction_rejections"] += 1
                continue
            try:
                written = memory_call(self.memory_url, "write", {
                    "episode_id": episode_id, "entries": wire_entries, "budget_tokens": budget,
                })
            except Exception:
                audit["server_write_failures"] += 1
                continue
            if not written.get("ok"):
                audit["server_write_rejections"] += 1
                continue
            audit["writes_accepted"] += 1
            # Local mirror only to render the running bank/budget context in
            # the next session's writer prompt; the server's committed store
            # remains the source of truth read back after the loop.
            entries = next_entries
            next_memory_id = candidate_next_id
        memory_call(self.memory_url, "commit", {"episode_id": episode_id})
        audit["final_entries"] = len(entries)
        audit["final_memory_tokens"] = sum(
            len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
            for entry in entries
        ) if self.tokenizer is not None else sum(
            len(charged_text(entry).split()) for entry in entries
        )
        return dict(audit)

    def dump_memory(self, episode_id) -> list[dict]:
        dumped = memory_call(self.memory_url, "dump", {"episode_id": episode_id})
        return dumped.get("entries", [])

    @staticmethod
    def typed_question(question, qtype):
        return MemSPRayTrainer._solver_typed_question({
            "q": question,
            "qtype": qtype,
        })

    def solve(self, memory_text, question, qtype="single_hop"):
        typed_question = self.typed_question(question, qtype)
        try:
            out = self.chat(SOLVER_SYSTEM, SOLVER_TEMPLATE.format(
                                memory=memory_text, question=typed_question),
                            temperature=0.0, max_tokens=4096)
        except Exception:
            return ""
        out = strip_leading_think(out)
        m = ANSWER_RE.search(out)
        return (m.group(1) if m else out).strip()

    def solve_search(
        self, episode_id, question, qtype="single_hop", topk=8,
        source_ledger_topk=4, max_rounds=3, backend="dense",
        dense_query_prefix="", dense_weight=0.5,
        include_bound_question_query=True,
    ):
        """M6.4 protocol: solver searches the memory (<search>q</search> ->
        <information>top entries</information> loop), mirroring training.

        Retrieval goes through the real memory server with backend="dense"
        (BM25/hybrid are disabled by standing experiment policy for actual
        training runs -- see scripts/launch_overfit_ladder.sh -- so a local
        BM25 simulation here would evaluate a retrieval mechanism nothing
        actually trains or runs with).
        """
        typed_question = self.typed_question(question, qtype)
        messages = solver_search_messages(
            SOLVER_SYSTEM,
            SOLVER_SEARCH_TEMPLATE.format(question=typed_question),
        )
        seen_entry_ids = set()
        normalized_queries = set()
        for round_index in range(max_rounds):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=6144,
                    stop=["</search>"],
                )
            except Exception:
                return ""
            raw = r.choices[0].message.content or ""
            out = strip_leading_think(raw)
            m = ANSWER_RE.search(out)
            if m:
                return m.group(1).strip()
            q = re.search(r"<search>(.*)$", out, re.DOTALL)
            if q is None:
                break
            query = q.group(1).strip()
            normalized_query = " ".join(re.findall(r"\w+", query.casefold()))
            queries = []
            if normalized_query and normalized_query not in normalized_queries:
                queries.append(query)
                normalized_queries.add(normalized_query)
            if round_index == 0 and include_bound_question_query:
                normalized_question = " ".join(
                    re.findall(r"\w+", question.casefold())
                )
                if (
                    normalized_question
                    and normalized_question not in normalized_queries
                ):
                    queries.append(question)
                    normalized_queries.add(normalized_question)
            try:
                searched = memory_call(self.memory_url, "search", {
                    "episode_id": episode_id,
                    "queries": queries or [query],
                    "topk": topk,
                    "source_ledger_topk": source_ledger_topk,
                    "backend": backend,
                    "min_score": 0.0,
                    "dense_query_prefix": dense_query_prefix,
                    "dense_weight": dense_weight,
                })
                hit_groups = searched.get("result", [])
            except Exception:
                hit_groups = []
            returned = []
            for hits in hit_groups:
                for hit in hits:
                    entry_id = str(hit.get("id", ""))
                    if not entry_id or entry_id in seen_entry_ids:
                        continue
                    seen_entry_ids.add(entry_id)
                    returned.append({
                        "id": entry_id,
                        "fact": hit.get("fact", hit.get("contents", hit.get("text", ""))),
                        "timestamps": hit.get("timestamps", []),
                        "history": [
                            {
                                "fact": version.get("fact", ""),
                                "status": version.get("status", "superseded"),
                                "timestamps": [
                                    source.get("timestamp", "unknown")
                                    for source in version.get("source_sessions", [])
                                ],
                            }
                            for version in hit.get("history", [])
                        ],
                    })
            remaining = max(0, max_rounds - round_index - 1)
            tool_result = {
                "result": returned or "no new results",
                "search_calls_remaining": remaining,
                "queries_executed": queries or [query],
                "bound_question_query_added": bool(
                    round_index == 0 and len(queries) > 1
                ),
            }
            if qtype == "multi_hop" and round_index == 0 and remaining:
                tool_result["required_next_action"] = (
                    "multi_hop retrieval is not complete after one search: "
                    "issue one genuinely distinct search for the missing facet"
                )
            if remaining == 0:
                tool_result["instruction"] = (
                    "answer now using the information already returned; do not search again"
                )
            assistant_content = raw
            if not assistant_content.rstrip().endswith("</search>"):
                assistant_content += "</search>"
            messages.append({"role": "assistant", "content": assistant_content})
            messages.append({
                "role": "tool",
                "content": json.dumps(tool_result, ensure_ascii=False),
            })
        # final forced answer round
        messages.append({"role": "user", "content": "Now give your final answer inside <answer> and </answer>."})
        try:
            r = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0.0, max_tokens=4096,
            )
            out = strip_leading_think(r.choices[0].message.content or "")
        except Exception:
            return ""
        m = ANSWER_RE.search(out)
        return (m.group(1) if m else out).strip()

    def model_match(self, question, gold, answer):
        prompt = (f"Question: {question}\nModel Answer: {answer}\nReference Answer: {gold}\n\n"
                  "Is the model answer consistent with the reference answer in meaning? "
                  'Respond only with "Correct" or "Wrong".')
        try:
            out = self.chat("You are a professional judge of answer correctness.", prompt, 0.0, 2048)
            return strip_leading_think(out).strip().casefold().startswith("correct")
        except Exception:
            return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct",
                   help="HF tokenizer used for exact memory-budget accounting")
    p.add_argument("--judge-url", default=None, help="separate judge endpoint (default: same as policy)")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--memory-url", default="http://localhost:8100",
                   help="real memory_server.py endpoint; writes/search route through it "
                        "(dense retrieval, source_sessions-based date resolution) instead "
                        "of a local Python replay")
    p.add_argument("--retrieval-backend", default="dense", choices=["dense", "bm25", "hybrid"],
                   help="BM25/hybrid are disabled by standing experiment policy for actual "
                        "training; default matches that policy")
    p.add_argument("--no-writer-retrieval-dense", action="store_false",
                   dest="writer_retrieval_dense",
                   help="2026-09-01: the writer's OWN working-set retrieval "
                        "(distinct from --retrieval-backend above, which only "
                        "affects the solver's search tool) used to be local "
                        "BM25. Dense has proven out best by trial and is now "
                        "the default -- pass this flag to fall back to BM25 "
                        "for an A/B comparison.")
    p.add_argument("--writer-retrieval-embedding-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--writer-retrieval-embedding-device", default="cpu")
    p.add_argument("--search-topk", type=int, default=8,
                   help="hits returned per search; default matches TOOL_TOPK in training")
    p.add_argument("--max-search-rounds", type=int, default=3,
                   help="search calls allowed per question; default matches MAX_SEARCH_CALLS")
    p.add_argument("--source-ledger-topk", type=int, default=4,
                   help="lossless-source quota per search; default matches training")
    p.add_argument("--dense-query-prefix", default="",
                   help="encoder-only query prefix; empty matches the production baseline")
    p.add_argument("--dense-weight", type=float, default=0.5)
    p.add_argument("--no-bound-question-query", action="store_false",
                   dest="include_bound_question_query",
                   help="disable production's first-call environment-bound full-question query")
    p.add_argument("--benchmark", default="locomo", choices=["locomo", "longmemeval"])
    p.add_argument("--locomo-path", default=str(REPO / "data/raw/locomo10.json"))
    p.add_argument("--longmemeval-path", default=str(REPO / "data/raw/longmemeval/longmemeval_s"))
    p.add_argument("--mode", default="memory", choices=["memory", "full-history"])
    p.add_argument("--budget-base", type=int, default=2500,
                   help="matches memsp.prefix_refresh.budget_base in rl_config.yaml")
    p.add_argument("--budget-ratio", type=float, default=0.60,
                   help="matches memsp.prefix_refresh.budget_ratio; budget = "
                        "max(budget_base, ceil(budget_ratio * cumulative raw tokens))")
    p.add_argument("--budget-cap", type=int, default=0,
                   help="0 = uncapped, matching memsp.prefix_refresh.budget_cap")
    p.add_argument("--limit", type=int, default=0, help="max conversations")
    p.add_argument("--conv-ids", default="", help="comma-separated conv_ids to keep (val-split filter)")
    p.add_argument("--search-threshold", type=int, default=0,
                   help="memories above this word count are solved via the <search> loop (M6.4)")
    p.add_argument("--max-questions", type=int, default=0, help="max QA per conversation")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tag", default="run")
    p.add_argument("--out-dir", default=str(REPO / "outputs/eval"))
    args = p.parse_args()
    if args.search_topk < 1:
        p.error("--search-topk must be at least 1")
    if args.max_search_rounds < 0:
        p.error("--max-search-rounds must be non-negative")
    if args.source_ledger_topk < 0:
        p.error("--source-ledger-topk must be non-negative")
    if not 0.0 <= args.dense_weight <= 1.0:
        p.error("--dense-weight must be in [0, 1]")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)
    writer_dense_retriever = None
    if args.writer_retrieval_dense:
        from quarl.memsp.stage2_prompts import configure_writer_dense_retrieval
        writer_dense_retriever = configure_writer_dense_retrieval(
            args.writer_retrieval_embedding_model, args.writer_retrieval_embedding_device,
        )
    runner = Runner(args.base_url, args.model, tokenizer=tokenizer, memory_url=args.memory_url,
                     writer_dense_retriever=writer_dense_retriever)
    judge = Runner(args.judge_url or args.base_url, args.judge_model or args.model)

    if args.benchmark == "longmemeval":
        convs = load_longmemeval(args.longmemeval_path, args.limit)
    else:
        convs = load_locomo(args.locomo_path, args.limit)
    if args.conv_ids:
        keep = {c.strip() for c in args.conv_ids.split(",") if c.strip()}
        convs = [c for c in convs if c["conv_id"] in keep]
        print(f"conv-ids filter: {len(convs)} conversations kept ({sorted(keep)})")
    results = []
    writer_audits = {}
    cat_names = {
        1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"
    }  # LongMemEval uses string categories directly.

    for conv in convs:
        episode_id = f"eval_zero_shot::{args.tag}::{conv['conv_id']}"
        if args.mode == "memory":
            writer_audits[conv["conv_id"]] = runner.write_memory(
                conv["sessions"], episode_id, args.budget_base,
                args.budget_ratio, args.budget_cap,
            )
            entries = runner.dump_memory(episode_id)
            memory_text = render_memory(entries) if entries else "(empty)"
        else:
            memory_text = "\n".join(
                [f"[Session {s['session_id']} — {s.get('timestamp','')}]\n" +
                 "\n".join(f"{t['speaker']}: {t['text']}" for t in s["turns"]) for s in conv["sessions"]]
            )
        mem_words = len(memory_text.split())

        qa = conv["qa"][: args.max_questions or None]

        def eval_q(q):
            qtype = cat_names.get(q["category"], str(q["category"]))
            if args.mode == "memory" and mem_words > args.search_threshold:
                pred = runner.solve_search(
                    episode_id,
                    q["question"],
                    qtype=qtype,
                    topk=args.search_topk,
                    source_ledger_topk=args.source_ledger_topk,
                    max_rounds=args.max_search_rounds,
                    backend=args.retrieval_backend,
                    dense_query_prefix=args.dense_query_prefix,
                    dense_weight=args.dense_weight,
                    include_bound_question_query=args.include_bound_question_query,
                )
            else:
                pred = runner.solve(memory_text, q["question"], qtype=qtype)
            em, f1 = em_f1(pred, q["answer"])
            mm = judge.model_match(q["question"], q["answer"], pred) if em == 0 else True
            return {"conv_id": conv["conv_id"], "category": q["category"], "question": q["question"],
                    "gold": str(q["answer"]), "pred": pred, "em": em, "f1": f1, "match": bool(mm),
                    "mem_words": mem_words}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results.extend(ex.map(eval_q, qa))
        print(f"{conv['conv_id']}: mem={mem_words}w  questions={len(qa)}  done", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.benchmark}_{args.mode}_{args.tag}.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    print(f"\n=== {args.benchmark} {args.mode} [{args.tag}] n={len(results)} ===")
    print(f"{'category':<14}{'n':<7}{'EM':<8}{'F1':<8}{'judge-match'}")
    summary = {}
    for cat in sorted(by_cat, key=str):
        rs = by_cat[cat]
        em = sum(r["em"] for r in rs) / len(rs)
        f1 = sum(r["f1"] for r in rs) / len(rs)
        mm = sum(r["match"] for r in rs) / len(rs)
        summary[cat_names.get(cat, cat)] = {"n": len(rs), "em": round(em, 4), "f1": round(f1, 4), "match": round(mm, 4)}
        print(f"{str(cat_names.get(cat, cat)):<14}{len(rs):<7}{em:<8.3f}{f1:<8.3f}{mm:.3f}")
    overall = {
        "n": len(results),
        "em": round(sum(r["em"] for r in results) / max(1, len(results)), 4),
        "f1": round(sum(r["f1"] for r in results) / max(1, len(results)), 4),
        "match": round(sum(r["match"] for r in results) / max(1, len(results)), 4),
        "mem_words_mean": round(sum(r["mem_words"] for r in results) / max(1, len(results)), 1),
    }
    print("overall:", overall)
    writer_summary = {}
    if writer_audits:
        totals = defaultdict(int)
        for audit in writer_audits.values():
            for key, value in audit.items():
                totals[key] += value
        sessions = max(1, totals["sessions"])
        writer_summary = {
            **dict(totals),
            "draft_contract_valid_rate": totals["draft_contract_valid"] / sessions,
            "review_contract_valid_rate": totals["review_contract_valid"] / sessions,
            "review_rescue_rate": totals["review_rescues"] / sessions,
            "review_damage_rate": totals["review_damages"] / sessions,
            "contract_valid_rate": totals["contract_valid"] / sessions,
            "write_accepted_rate": totals["writes_accepted"] / sessions,
            "valid_zero_op_rate": totals["valid_zero_op"] / sessions,
            "session_transaction_accepted_rate": (
                totals["writes_accepted"] + totals["valid_zero_op"]
            ) / sessions,
            "per_conversation": writer_audits,
        }
        print("writer:", writer_summary)
    json.dump({"summary": summary, "overall": overall, "writer": writer_summary,
               "args": vars(args)},
              open(out_dir / f"{args.benchmark}_{args.mode}_{args.tag}_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
