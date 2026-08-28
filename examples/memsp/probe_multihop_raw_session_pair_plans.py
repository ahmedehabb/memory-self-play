#!/usr/bin/env python3
"""Per-anchor raw-session search + semantic-plan multi-hop probe.

This is the precision-oriented follow-up to
``probe_multihop_raw_session_search.py``.  It preserves the causal link between
one LLM-selected current anchor, one query, and each exact historical hit.  A
semantic planner must approve a literal two-source information need before a
fresh formatter writes the question.  Learned memory is consulted only after
the raw-supported candidate exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.audit_stage4_generation_architecture import (  # noqa: E402
    DEFAULT_PREFIX,
    DEFAULT_SESSIONS,
    load_sessions,
    reconstruct_prefix_states,
)
from examples.memsp.probe_multihop_raw_session_search import (  # noqa: E402
    choose_windows,
    invoke_many,
    memory_coverage_diagnostics,
    memory_spans,
)
from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    apply_gate_a,
    apply_gate_mh,
    composition_prompt,
    quality_prompt,
    support_prompt,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
    question_requests_time,
    temporal_answer_contract_violation,
)
from quarl.memsp.multihop_literal import (  # noqa: E402
    configure_raw_session_dense_retriever,
    contextualized_current_anchors,
    contextualized_historical_hits,
    dense_retrieval_queries,
    parse_search_plan,
    refinement_priority,
    SEARCH_CONTRACT_FAILURES,
    search_contract_repair_prompt,
    search_prompt,
    search_serialization_repair_prompt,
    search_raw_turns,
)
from quarl.memsp import multihop_graph as _production_graph  # noqa: E402
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    _parse_candidate_verdict,
    _parse_composition_verdict,
)


# The audit exercises the exact production prompt/parser contracts. Historical
# artifacts remain data inputs; obsolete parser implementations do not belong
# in the executable replay path.
from quarl.memsp import multihop_literal as _production_literal  # noqa: E402


def plan_prompt(
    spans: list[dict], *, architecture: str = "literal",
    search_intent: dict | None = None,
) -> list[dict]:
    if architecture == "graph":
        del search_intent
        return _production_graph.graph_plan_prompt(spans)
    if architecture != "literal":
        raise ValueError(f"unsupported multi-hop architecture: {architecture}")
    return _production_literal.plan_prompt(spans, search_intent=search_intent)


def parse_plan(
    raw: str, spans: list[dict], *, architecture: str = "literal",
) -> tuple[str, dict]:
    if architecture == "graph":
        return _production_graph.parse_graph_plan(raw, spans)
    if architecture != "literal":
        raise ValueError(f"unsupported multi-hop architecture: {architecture}")
    return _production_literal.parse_plan(raw, spans)


def format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    if "nodes" in plan:
        return _production_graph.graph_format_prompt(plan, spans)
    return _production_literal.format_prompt(plan, spans)


def format_repair_prompt(
    plan: dict, spans: list[dict], *, failure: str, attempt: int,
) -> list[dict]:
    if "nodes" in plan:
        return _production_graph.graph_format_repair_prompt(
            plan, spans, failure=failure, attempt=attempt
        )
    return _production_literal.format_repair_prompt(
        plan, spans, failure=failure, attempt=attempt
    )


def formatted_question_contract_violation(question: str, plan: dict) -> str | None:
    if "nodes" in plan:
        return _production_graph.graph_question_contract_violation(question, plan)
    return _production_literal.formatted_question_contract_violation(question, plan)


def parse_formatted_question(raw: str, task: dict) -> tuple[str, str | None]:
    plan = task["plan"]
    if "nodes" in plan:
        status, question = _production_graph.parse_graph_formatted_question(raw, plan)
    else:
        status, question = _production_literal.parse_formatted_question(raw, plan)
    if status != "parsed":
        return status, question
    # Preserve the audit's final end-to-end schema assertion in addition to
    # the production formatter contract.
    candidate = json.dumps({
        "question": question,
        "answer": task["answer"],
        "evidence_ids": (
            plan["selected_evidence_labels"]
            if "nodes" in plan
            else plan["historical_evidence_ids"] + plan["current_evidence_ids"]
        ),
    })
    labels = evidence_label_map(task["spans"])
    q, _a, evidence_ids = parse_candidate_details(
        candidate,
        qtype="multi_hop",
        allowed_evidence_ids={str(span["span_id"]) for span in task["spans"]},
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None or evidence_ids != task["selected_evidence_ids"]:
        return "invalid_candidate_contract", None
    violation = proposer_format_contract_violation(q, task["answer"])
    if violation is not None:
        return violation, None
    return "parsed", q


_PLAN_SERIALIZATION_FAILURES = (
    _production_literal.PLAN_SERIALIZATION_FAILURES
    | _production_graph.GRAPH_SERIALIZATION_FAILURES
)


def apply_graph_gate_mh(task: dict) -> None:
    """Require every hidden edge and every semantic node to be necessary."""
    edge_checks = task.get("gate_mh_edge_compositions", [])
    edge_pass = bool(
        len(edge_checks) == len(task["plan"]["edges"])
        and all(item.get("passed") for item in edge_checks)
    )
    verdicts = []
    for ablation in task.get("gate_mh_ablations", []):
        result = ablation.get("result", {})
        verdict = (
            _parse_candidate_verdict(extract_answer(result.get("raw", "")))
            if result.get("ok") else None
        )
        ablation["support_verdict"] = verdict
        verdicts.append(verdict)
    every_node_checked = len(verdicts) == len(task["plan"]["nodes"])
    all_contract_valid = every_node_checked and all(
        verdict in {"correct", "incorrect"} for verdict in verdicts
    )
    any_answerable = any(verdict == "correct" for verdict in verdicts)
    task["gate_mh"] = (
        "pass" if edge_pass and all_contract_valid and not any_answerable else "fail"
    )
    task["gate_mh_reason"] = (
        "every_graph_edge_supported_and_every_node_necessary"
        if task["gate_mh"] == "pass"
        else "one_or_more_graph_edges_not_independently_recovered"
        if not edge_pass
        else "graph_remains_answerable_after_node_removal"
        if any_answerable
        else "verifier_contract_invalid"
    )


def generation_diagnostics(results: list[dict]) -> dict:
    """Compact token/termination statistics for one generation stage."""
    valid = [result for result in results if isinstance(result, dict)]

    def distribution(field: str) -> dict:
        values = sorted(
            int(result.get(field, 0) or 0)
            for result in valid if result.get("ok")
        )
        if not values:
            return {"p50": 0, "p95": 0, "max": 0}
        return {
            "p50": values[len(values) // 2],
            "p95": values[int(0.95 * (len(values) - 1))],
            "max": values[-1],
        }

    return {
        "requests": len(valid),
        "request_errors": sum(not result.get("ok") for result in valid),
        "finish_reason": dict(Counter(
            result.get("finish_reason", "missing")
            for result in valid if result.get("ok")
        )),
        "prompt_tokens": distribution("prompt_tokens"),
        "completion_tokens": distribution("completion_tokens"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    parser.add_argument(
        "--stream-id", default="",
        help=(
            "Optional raw-session stream to probe without learned-memory diagnostics. "
            "When omitted, use the stream and pre/post states from --prefix."
        ),
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--searches-per-window", type=int, default=3)
    parser.add_argument(
        "--search-rollouts", type=int, default=1,
        help=(
            "Independent current-anchor/search analyses per raw session. "
            "Candidate evidence sets are deduplicated before planning."
        ),
    )
    parser.add_argument("--hits-per-search", type=int, default=3)
    parser.add_argument(
        "--embedding-model", required=True,
        help="Local HF encoder for dense raw-session retrieval; no BM25 fallback.",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument(
        "--refinements-per-window", type=int, default=1,
        help="Maximum failed first-pass anchors that may issue one refined search.",
    )
    parser.add_argument(
        "--graph-expansions-per-window", type=int, default=1,
        help=(
            "Maximum approved graphs per session that may request one targeted "
            "additional historical node; graph architecture only."
        ),
    )
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--proposer-temperature", type=float, default=0.9,
        help=(
            "Sampling temperature for final question wording. Production uses "
            "memsp.m7.temperature=0.9 for that stage."
        ),
    )
    parser.add_argument(
        "--plan-temperature", type=float, default=0.0,
        help=(
            "Temperature for semantic evidence selection. Production keeps this "
            "at zero because the plan is an untrained factual prepass, not a "
            "diversity-bearing question trajectory."
        ),
    )
    parser.add_argument(
        "--architecture", choices=("literal", "graph"), default="literal",
    )
    parser.add_argument(
        "--plan-retries", type=int, default=1,
        help="Same-evidence semantic-plan repairs after contract errors.",
    )
    parser.add_argument(
        "--search-serialization-retries", type=int, default=1,
        help=(
            "Same-session retries for malformed JSON, inexact anchors, or a "
            "query that drifted away from the selected clause."
        ),
    )
    parser.add_argument(
        "--formatter-retries", type=int, default=2,
        help="Contract-guided rewrite passes after a formatter failure.",
    )
    parser.add_argument(
        "--window-indices", default="",
        help="Optional comma-separated exact session indices; overrides --samples.",
    )
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument(
        "--search-max-tokens", type=int, default=None,
        help="Optional completion cap for current-anchor search planning.",
    )
    parser.add_argument(
        "--plan-max-tokens", type=int, default=None,
        help="Optional completion cap for evidence planning and its repairs.",
    )
    parser.add_argument(
        "--refine-max-tokens", type=int, default=None,
        help="Optional completion cap for the bounded refined-search turn.",
    )
    parser.add_argument(
        "--formatter-max-tokens", type=int, default=None,
        help="Optional completion cap for question formatting and its repairs.",
    )
    parser.add_argument(
        "--gate-max-tokens", type=int, default=None,
        help="Optional completion cap for local A/MH support checks.",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--minimum-approval-rate", type=float, default=0.5)
    parser.add_argument("--minimum-formatted-proposals", type=int, default=30)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_multihop_raw_session_pair_plans"),
    )
    args = parser.parse_args()

    if not 0.0 <= args.minimum_approval_rate <= 1.0:
        raise ValueError("--minimum-approval-rate must be between zero and one")
    if args.minimum_formatted_proposals < 0:
        raise ValueError("--minimum-formatted-proposals cannot be negative")
    if args.formatter_retries < 0:
        raise ValueError("--formatter-retries cannot be negative")
    if args.plan_retries < 0:
        raise ValueError("--plan-retries cannot be negative")
    if args.search_serialization_retries < 0:
        raise ValueError("--search-serialization-retries cannot be negative")
    if args.search_rollouts < 1:
        raise ValueError("--search-rollouts must be positive")
    if args.refinements_per_window < 0:
        raise ValueError("--refinements-per-window cannot be negative")
    if args.graph_expansions_per_window < 0:
        raise ValueError("--graph-expansions-per-window cannot be negative")
    if args.proposer_temperature < 0.0:
        raise ValueError("--proposer-temperature cannot be negative")
    if args.plan_temperature < 0.0:
        raise ValueError("--plan-temperature cannot be negative")
    stage_token_caps = {
        "search": args.search_max_tokens or args.max_tokens,
        "plan": args.plan_max_tokens or args.max_tokens,
        "refine": args.refine_max_tokens or args.max_tokens,
        "formatter": args.formatter_max_tokens or args.max_tokens,
        "gate": args.gate_max_tokens or args.max_tokens,
    }
    if any(value <= 0 for value in stage_token_caps.values()):
        raise ValueError("all generation token caps must be positive")

    configure_raw_session_dense_retriever(
        args.embedding_model, args.embedding_device
    )

    if args.stream_id.strip():
        stream_id = args.stream_id.strip()
        states = None
        replay = []
    else:
        stream_id, states, replay = reconstruct_prefix_states(args.prefix)
    sessions = load_sessions(args.sessions, stream_id)
    if not sessions:
        raise ValueError(f"no raw sessions found for {stream_id}")
    if states is not None and len(states) != len(sessions) + 1:
        raise RuntimeError("learned-memory states do not align with raw sessions")
    if args.window_indices.strip():
        windows = sorted({
            int(value.strip()) for value in args.window_indices.split(",")
            if value.strip()
        })
        if not windows or windows[0] < 1 or windows[-1] >= len(sessions):
            raise ValueError("--window-indices must be within the historical-prefix range")
    else:
        windows = choose_windows(len(sessions), args.samples, args.seed)
    window_tasks = []
    for k in windows:
        current = exact_turn_spans([sessions[k]], "current")
        for rollout in range(args.search_rollouts):
            window_tasks.append({
                "window_index": len(window_tasks),
                "session_index": k,
                "search_rollout": rollout,
                "current_spans": current,
                "search_prompt": search_prompt(current),
            })
    search_requests = [
        (index, "search_plan", task["search_prompt"])
        for index, task in enumerate(window_tasks)
    ]
    for index, label, result in invoke_many(
        search_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["search"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        window_tasks[index][label] = result

    for window in window_tasks:
        result = window["search_plan"]
        status, searches = parse_search_plan(
            result.get("raw", ""), window["current_spans"]
        ) if result.get("ok") else ("search_request_error", [])
        window["search_status"] = status
        window["searches"] = searches
        window["search_attempts"] = [{
            "attempt": 0, "search_status": status, "result": result,
        }]

    for retry in range(1, args.search_serialization_retries + 1):
        retry_requests = [
            (
                index,
                f"search_serialization_retry_{retry}",
                (
                    search_serialization_repair_prompt(window["current_spans"])
                    if window.get("search_status") == "invalid_search_json"
                    else search_contract_repair_prompt(
                        window["current_spans"],
                        failure=window.get("search_status", "invalid_search"),
                    )
                ),
            )
            for index, window in enumerate(window_tasks)
            if window.get("search_status") in SEARCH_CONTRACT_FAILURES
        ]
        if not retry_requests:
            break
        for index, label, result in invoke_many(
            retry_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=stage_token_caps["formatter"],
            timeout=args.timeout, seed=args.seed + 1000 + retry,
            enable_thinking=False,
        ):
            status, searches = parse_search_plan(
                result.get("raw", ""), window_tasks[index]["current_spans"]
            ) if result.get("ok") else ("search_request_error", [])
            window_tasks[index][label] = result
            window_tasks[index]["search_status"] = status
            window_tasks[index]["searches"] = searches
            window_tasks[index]["search_attempts"].append({
                "attempt": retry, "search_status": status, "result": result,
            })

    tasks, seen_pairs = [], set()
    for window in window_tasks:
        status, searches = window["search_status"], window["searches"]
        if status != "search_planned":
            continue
        k = window["session_index"]
        historical_all = exact_turn_spans(sessions[:k], "historical")
        for search_index, search in enumerate(searches[: args.searches_per_window]):
            retrieval_queries = dense_retrieval_queries(search)
            hits, _raw = search_raw_turns(
                historical_all, retrieval_queries,
                topk=args.hits_per_search, limit=args.hits_per_search,
            )
            current = contextualized_current_anchors(
                window["current_spans"], search["current_span_ids"],
                search["current_fact"],
            )
            hit_ids = tuple(str(hit["span_id"]) for hit in hits)
            key = (k, tuple(search["current_span_ids"]), hit_ids)
            if not hits or key in seen_pairs:
                continue
            seen_pairs.add(key)
            spans = current + contextualized_historical_hits(hits)
            tasks.append({
                "pair_idx": len(tasks),
                "arm": "repaired",
                "qtype": "multi_hop",
                "step": 20,
                "window_id": f"{stream_id}::k{k}j1",
                "stream_id": stream_id,
                "session_index": k,
                "search_index": search_index,
                "search_rank": None,
                "search_hit_count": len(hits),
                "search_hit_span_ids": list(hit_ids),
                "retrieval_queries": retrieval_queries,
                "search": search,
                "spans": spans,
                "plan_prompt": plan_prompt(
                    spans, architecture=args.architecture, search_intent=search,
                ),
            })
    print(
        f"planned {len(window_tasks)} raw-session searches; built {len(tasks)} "
        "one-anchor/ranked-hit-set semantic candidates",
        flush=True,
    )

    plan_requests = [
        (index, "plan_generation", task["plan_prompt"])
        for index, task in enumerate(tasks)
    ]
    for index, label, result in invoke_many(
        plan_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["plan"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
        temperature=args.plan_temperature,
    ):
        tasks[index][label] = result
    for task in tasks:
        result = task["plan_generation"]
        status, plan = parse_plan(
            result.get("raw", ""), task["spans"], architecture=args.architecture
        ) if result.get("ok") else ("plan_request_error", {})
        task["plan_status"] = status
        task["plan"] = plan
        task["plan_attempts"] = [{
            "attempt": 0, "plan_status": status, "result": result,
        }]

    # A compose attempt can fail because its JSON, quote, scope, component, or
    # operator is malformed even when the retrieved evidence is useful. Repair
    # that plan against the SAME evidence before asking retrieval for a
    # different endpoint. An explicit semantic abstention is not rewritten.
    for retry in range(1, args.plan_retries + 1):
        attempted = False
        for serialization_only in (True, False):
            repair_requests = [
                (
                    index,
                    f"plan_repair_{retry}",
                    (
                        (
                            _production_graph.graph_plan_serialization_repair_prompt(
                                task["spans"]
                            )
                            if args.architecture == "graph"
                            else _production_literal.plan_serialization_repair_prompt(
                                task["spans"]
                            )
                        )
                        if serialization_only
                        else (
                            _production_graph.graph_plan_repair_prompt(
                                task["spans"], failure=task["plan_status"],
                                previous_raw=task["plan_attempts"][-1]["result"].get(
                                    "raw", ""
                                ), attempt=retry,
                            )
                            if args.architecture == "graph"
                            else _production_literal.plan_repair_prompt(
                                task["spans"], failure=task["plan_status"],
                                previous_raw=task["plan_attempts"][-1]["result"].get(
                                    "raw", ""
                                ), attempt=retry,
                            )
                        )
                    ),
                )
                for index, task in enumerate(tasks)
                if task.get("plan_status") not in {"planned", "abstained"}
                and (
                    task.get("plan_status") in _PLAN_SERIALIZATION_FAILURES
                ) == serialization_only
            ]
            if not repair_requests:
                continue
            attempted = True
            for index, label, result in invoke_many(
                repair_requests, base_url=args.base_url, model=args.model,
                workers=args.workers,
                max_tokens=(
                    stage_token_caps["formatter"]
                    if serialization_only else stage_token_caps["plan"]
                ),
                timeout=args.timeout,
                seed=args.seed + retry + (10000 if serialization_only else 0),
                enable_thinking=not serialization_only,
            ):
                status, plan = parse_plan(
                    result.get("raw", ""), tasks[index]["spans"],
                    architecture=args.architecture,
                ) if result.get("ok") else ("plan_request_error", {})
                tasks[index][label] = result
                tasks[index]["plan_status"] = status
                tasks[index]["plan"] = plan
                tasks[index]["plan_attempts"].append({
                    "attempt": retry, "plan_status": status, "result": result,
                    "serialization_only": serialization_only,
                })
        if not attempted:
            break

    # One genuinely multi-turn refinement pass.  The proposer has now seen the
    # first raw hits and the semantic planner's concrete failure; only then may
    # it name one different query for a specific missing operator endpoint.
    # Failed first hits are never silently re-paired or forced into a question.
    refine_requests = []
    eligible_by_window = {}
    for index, task in enumerate(tasks):
        priority = refinement_priority(
            task.get("plan_status", ""), task.get("plan")
        )
        if priority is None:
            task["refine_status"] = (
                "not_needed" if task.get("plan_status") == "planned"
                else "refine_not_evidence_failure"
            )
            continue
        eligible_by_window.setdefault(task["window_id"], []).append(
            (priority, index)
        )
    selected_for_refinement = set()
    for candidates in eligible_by_window.values():
        candidates.sort()
        selected_for_refinement.update(
            index for _priority, index in candidates[: args.refinements_per_window]
        )
    for index, task in enumerate(tasks):
        if index not in selected_for_refinement:
            if refinement_priority(
                task.get("plan_status", ""), task.get("plan")
            ) is not None:
                task["refine_status"] = "refine_window_quota_exhausted"
            continue
        refine_requests.append((
            index,
            "refine_search_generation",
            _production_literal.refine_search_prompt(
                task["spans"],
                previous_query=task["search"]["query"],
                failure=(task.get("plan", {}).get("reason") or task["plan_status"]),
            ),
        ))
    for index, label, result in invoke_many(
        refine_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["refine"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        tasks[index][label] = result

    refined_tasks = []
    for task in tasks:
        result = task.get("refine_search_generation")
        if result is None:
            task.setdefault("refine_status", "not_needed")
            continue
        status, refined = _production_literal.parse_refined_search(
            result.get("raw", "") if result.get("ok") else "",
            previous_query=task["search"]["query"],
        )
        task["refine_status"] = status
        task["refined_search"] = refined
        if status != "refine_search_planned":
            continue
        historical_all = exact_turn_spans(
            sessions[: task["session_index"]], "historical"
        )
        refined_retrieval_queries = dense_retrieval_queries({
            **task["search"],
            "query": refined["query"],
            "missing_endpoint": refined["missing_endpoint"],
        })
        expanded_hits, _raw = search_raw_turns(
            historical_all, refined_retrieval_queries,
            topk=max(args.hits_per_search * 4, 8),
            limit=max(args.hits_per_search * 4, 8),
        )
        old_hit_ids = set(task.get("search_hit_span_ids", []))
        hits = [
            hit for hit in expanded_hits
            if str(hit["span_id"]) not in old_hit_ids
        ][: args.hits_per_search]
        if not hits:
            task["refine_status"] = "refine_no_new_hits"
            continue
        current = [
            dict(span) for span in task["spans"]
            if span.get("source_kind") == "current"
        ]
        hit_ids = [str(hit["span_id"]) for hit in hits]
        refined_search = {
            **task["search"],
            "query": refined["query"],
            "target_operator": refined["target_operator"],
            "missing_endpoint": refined["missing_endpoint"],
        }
        new_task = {
            **{
                key: value for key, value in task.items()
                if key not in {
                    "plan_prompt", "plan_generation", "plan_status", "plan",
                    "refine_search_generation", "refine_status", "refined_search",
                }
            },
            "pair_idx": len(tasks) + len(refined_tasks),
            "search": refined_search,
            "search_hit_count": len(hits),
            "search_hit_span_ids": hit_ids,
            "retrieval_queries": refined_retrieval_queries,
            "spans": current + contextualized_historical_hits(hits),
            "refinement_round": 1,
            "refinement_of_pair_idx": task["pair_idx"],
        }
        new_task["plan_prompt"] = plan_prompt(
            new_task["spans"], architecture=args.architecture,
            search_intent=refined_search,
        )
        refined_tasks.append(new_task)

    refined_plan_requests = [
        (index, "plan_generation", task["plan_prompt"])
        for index, task in enumerate(refined_tasks)
    ]
    for index, label, result in invoke_many(
        refined_plan_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["plan"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
        temperature=args.plan_temperature,
    ):
        refined_tasks[index][label] = result
    for task in refined_tasks:
        result = task["plan_generation"]
        status, plan = parse_plan(
            result.get("raw", ""), task["spans"], architecture=args.architecture
        ) if result.get("ok") else ("plan_request_error", {})
        task["plan_status"] = status
        task["plan"] = plan
        task["plan_attempts"] = [{
            "attempt": 0, "plan_status": status, "result": result,
        }]
    for retry in range(1, args.plan_retries + 1):
        attempted = False
        for serialization_only in (True, False):
            refined_repair_requests = [
                (
                    index,
                    f"refined_plan_repair_{retry}",
                    (
                        (
                            _production_graph.graph_plan_serialization_repair_prompt(
                                task["spans"]
                            )
                            if args.architecture == "graph"
                            else _production_literal.plan_serialization_repair_prompt(
                                task["spans"]
                            )
                        )
                        if serialization_only
                        else (
                            _production_graph.graph_plan_repair_prompt(
                                task["spans"], failure=task["plan_status"],
                                previous_raw=task["plan_attempts"][-1]["result"].get(
                                    "raw", ""
                                ), attempt=retry,
                            )
                            if args.architecture == "graph"
                            else _production_literal.plan_repair_prompt(
                                task["spans"], failure=task["plan_status"],
                                previous_raw=task["plan_attempts"][-1]["result"].get(
                                    "raw", ""
                                ), attempt=retry,
                            )
                        )
                    ),
                )
                for index, task in enumerate(refined_tasks)
                if task.get("plan_status") not in {"planned", "abstained"}
                and (
                    task.get("plan_status") in _PLAN_SERIALIZATION_FAILURES
                ) == serialization_only
            ]
            if not refined_repair_requests:
                continue
            attempted = True
            for index, label, result in invoke_many(
                refined_repair_requests, base_url=args.base_url, model=args.model,
                workers=args.workers,
                max_tokens=(
                    stage_token_caps["formatter"]
                    if serialization_only else stage_token_caps["plan"]
                ),
                timeout=args.timeout,
                seed=(
                    args.seed + 100 + retry
                    + (10000 if serialization_only else 0)
                ),
                enable_thinking=not serialization_only,
            ):
                status, plan = parse_plan(
                    result.get("raw", ""), refined_tasks[index]["spans"],
                    architecture=args.architecture,
                ) if result.get("ok") else ("plan_request_error", {})
                refined_tasks[index][label] = result
                refined_tasks[index]["plan_status"] = status
                refined_tasks[index]["plan"] = plan
                refined_tasks[index]["plan_attempts"].append({
                    "attempt": retry, "plan_status": status, "result": result,
                    "serialization_only": serialization_only,
                })
        if not attempted:
            break
    tasks.extend(refined_tasks)

    # A valid graph may expose one precise missing historical stage.  This is
    # the bounded second reasoning/retrieval turn requested by the graph
    # architecture: inspect the existing graph, optionally issue one targeted
    # dense raw-session query, then re-plan over the union.  The original graph
    # is retained, so an unnecessary expansion cannot erase a valid candidate.
    graph_expansion_results = []
    if args.architecture == "graph" and args.graph_expansions_per_window:
        expansion_requests = []
        by_window = {}
        for index, task in enumerate(tasks):
            if task.get("plan_status") == "planned":
                by_window.setdefault(task["window_id"], []).append(index)
        for indices in by_window.values():
            indices.sort(key=lambda value: (
                tasks[value]["plan"].get("semantic_endpoint_arity", 2), value
            ))
            for index in indices[: args.graph_expansions_per_window]:
                expansion_requests.append((
                    index, "graph_expansion_search",
                    _production_graph.graph_expansion_prompt(
                        tasks[index]["plan"], tasks[index]["spans"]
                    ),
                ))
        for index, label, result in invoke_many(
            expansion_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=stage_token_caps["refine"],
            timeout=args.timeout, seed=args.seed + 20000,
            enable_thinking=True, temperature=0.0,
        ):
            task = tasks[index]
            status, expansion = _production_graph.parse_graph_expansion(
                result.get("raw", "") if result.get("ok") else "",
                task["plan"],
            )
            task[label] = result
            task["graph_expansion_status"] = status
            task["graph_expansion"] = expansion
            graph_expansion_results.append(result)

        expanded_tasks = []
        for task in tasks:
            if task.get("graph_expansion_status") != "graph_expansion_search_planned":
                continue
            expansion = task["graph_expansion"]
            historical_all = exact_turn_spans(
                sessions[: task["session_index"]], "historical"
            )
            expansion_search = {
                **task["search"],
                "query": expansion["query"],
                "missing_endpoint": expansion["missing_endpoint"],
                "target_operator": expansion["target_operator"],
            }
            retrieval_queries = dense_retrieval_queries(expansion_search)
            hits, _raw = search_raw_turns(
                historical_all, retrieval_queries,
                topk=max(args.hits_per_search * 4, 8),
                limit=max(args.hits_per_search * 4, 8),
            )
            existing_ids = {str(span["span_id"]) for span in task["spans"]}
            hits = [
                hit for hit in hits if str(hit["span_id"]) not in existing_ids
            ][: args.hits_per_search]
            if not hits:
                task["graph_expansion_status"] = "graph_expansion_no_new_hits"
                continue
            combined = [dict(span) for span in task["spans"]]
            combined.extend(contextualized_historical_hits(hits))
            deduplicated, seen_span_ids = [], set()
            for span in combined:
                span_id = str(span["span_id"])
                if span_id in seen_span_ids:
                    continue
                seen_span_ids.add(span_id)
                deduplicated.append(span)
            new_task = {
                key: value for key, value in task.items()
                if key not in {
                    "answer", "selected_evidence_ids", "selected_spans", "plan",
                    "plan_generation", "plan_status", "plan_attempts",
                    "formatter_generation", "formatter_attempts", "parse_status",
                    "question", "composition_preflight_edges",
                    "composition_preflight_passed", "composition_preflight_verdict",
                }
            }
            new_task.update({
                "pair_idx": len(tasks) + len(expanded_tasks),
                "spans": deduplicated,
                "search": expansion_search,
                "retrieval_queries": retrieval_queries,
                "search_hit_span_ids": [str(hit["span_id"]) for hit in hits],
                "graph_expansion_round": 1,
                "graph_expansion_of_pair_idx": task["pair_idx"],
                "graph_expansion_parent_arity": task["plan"][
                    "semantic_endpoint_arity"
                ],
                "graph_expansion_new_span_ids": [
                    str(hit["span_id"]) for hit in hits
                ],
                "plan_prompt": _production_graph.graph_plan_prompt(deduplicated),
            })
            expanded_tasks.append(new_task)

        expanded_plan_requests = [
            (index, "plan_generation", task["plan_prompt"])
            for index, task in enumerate(expanded_tasks)
        ]
        for index, label, result in invoke_many(
            expanded_plan_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=stage_token_caps["plan"],
            timeout=args.timeout, seed=args.seed + 21000,
            enable_thinking=True, temperature=args.plan_temperature,
        ):
            expanded_tasks[index][label] = result
        for task in expanded_tasks:
            result = task.get("plan_generation", {})
            status, plan = parse_plan(
                result.get("raw", ""), task["spans"], architecture="graph"
            ) if result.get("ok") else ("plan_request_error", {})
            if status == "planned":
                selected = set(plan["selected_evidence_ids"])
                added = set(task["graph_expansion_new_span_ids"])
                if (
                    not selected.intersection(added)
                    or plan["semantic_endpoint_arity"]
                    <= task["graph_expansion_parent_arity"]
                ):
                    status, plan = "graph_expansion_added_no_semantic_node", {}
            task["plan_status"] = status
            task["plan"] = plan
            task["plan_attempts"] = [{
                "attempt": 0, "plan_status": status, "result": result,
            }]
        for retry in range(1, args.plan_retries + 1):
            repair_requests = []
            for index, task in enumerate(expanded_tasks):
                if task.get("plan_status") in {"planned", "abstained"}:
                    continue
                serialization_only = (
                    task.get("plan_status") in _PLAN_SERIALIZATION_FAILURES
                )
                repair_requests.append((
                    index, f"expanded_plan_repair_{retry}",
                    (
                        _production_graph.graph_plan_serialization_repair_prompt(
                            task["spans"]
                        )
                        if serialization_only
                        else _production_graph.graph_plan_repair_prompt(
                            task["spans"], failure=task["plan_status"],
                            previous_raw=task["plan_attempts"][-1]["result"].get(
                                "raw", ""
                            ), attempt=retry,
                        )
                    ),
                ))
            if not repair_requests:
                break
            for index, label, result in invoke_many(
                repair_requests, base_url=args.base_url, model=args.model,
                workers=args.workers,
                max_tokens=stage_token_caps["plan"], timeout=args.timeout,
                seed=args.seed + 21000 + retry,
                enable_thinking=True, temperature=0.0,
            ):
                task = expanded_tasks[index]
                status, plan = parse_plan(
                    result.get("raw", ""), task["spans"], architecture="graph"
                ) if result.get("ok") else ("plan_request_error", {})
                if status == "planned":
                    selected = set(plan["selected_evidence_ids"])
                    added = set(task["graph_expansion_new_span_ids"])
                    if (
                        not selected.intersection(added)
                        or plan["semantic_endpoint_arity"]
                        <= task["graph_expansion_parent_arity"]
                    ):
                        status, plan = "graph_expansion_added_no_semantic_node", {}
                task[label] = result
                task["plan_status"] = status
                task["plan"] = plan
                task["plan_attempts"].append({
                    "attempt": retry, "plan_status": status, "result": result,
                })
        tasks.extend(expanded_tasks)

    # Verify every exact graph edge before generating question text.
    # The verifier sees neither the proposed relation nor the question/final
    # answer, so a pass must be independently recoverable from the immutable
    # endpoints.  This also prevents it from cherry-picking another clause in
    # either conversational turn.
    preflight_requests = []
    for index, task in enumerate(tasks):
        plan = task.get("plan", {})
        if task.get("plan_status") != "planned":
            continue
        task.update({
            "answer": plan["answer"],
            "selected_evidence_ids": plan["selected_evidence_ids"],
            "selected_spans": plan["selected_spans"],
        })
        if args.architecture == "graph":
            task["composition_preflight_edges"] = []
            task["composition_preflight_edge_history"] = []
            for edge_index, edge_plan in enumerate(plan["edge_literal_plans"]):
                preflight_requests.append((
                    index, f"composition_preflight::edge{edge_index}",
                    composition_prompt({
                        "plan": edge_plan,
                        "selected_spans": edge_plan["selected_spans"],
                    }),
                ))
        else:
            preflight_requests.append((
                index, "composition_preflight", composition_prompt(task)
            ))
    for index, label, result in invoke_many(
        preflight_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["gate"],
        timeout=args.timeout, seed=args.seed + 30000,
        enable_thinking=True, temperature=0.0,
    ):
        task = tasks[index]
        verdict = (
            _parse_composition_verdict(result.get("raw", ""))
            if result.get("ok") else None
        )
        if "::edge" in label:
            edge_index = int(label.rsplit("edge", 1)[1])
            proposed = str(
                task["plan"]["edges"][edge_index].get("relation_kind", "")
            )
        else:
            edge_index = None
            proposed = str(task["plan"].get("relation_kind", ""))
        passed = bool(
            verdict
            and verdict["scope_link"] == "linked"
            and _production_literal.relation_kinds_compatible(
                verdict["relation"], proposed
            )
        )
        task[label] = result
        if edge_index is None:
            task["composition_preflight_verdict"] = verdict
            task["composition_preflight_passed"] = passed
        else:
            edge_record = {
                "edge_index": edge_index, "proposed_relation": proposed,
                "verdict": verdict, "passed": passed, "result": result,
            }
            task["composition_preflight_edges"].append(edge_record)
            task["composition_preflight_edge_history"].append(edge_record)
        task["composition_preflight_attempt"] = 0
    if args.architecture == "graph":
        for task in tasks:
            if task.get("plan_status") != "planned":
                continue
            edge_results = task.get("composition_preflight_edges", [])
            task["composition_preflight_passed"] = bool(
                len(edge_results) == len(task["plan"]["edges"])
                and all(item["passed"] for item in edge_results)
            )
            task["composition_preflight_verdict"] = edge_results

    # A single same-evidence re-plan may select a different ranked historical
    # hit. It cannot change the selected current anchor or retrieve again.
    composition_repair_requests = [
        (
            index,
            "composition_replan",
            (
                _production_graph.graph_plan_repair_prompt(
                    task["spans"],
                    failure="one_or_more_graph_edges_not_independently_recovered",
                    previous_raw=json.dumps(
                        _production_graph.graph_wire_object(task.get("plan") or {}),
                        ensure_ascii=False,
                    ),
                    attempt=1,
                )
                if args.architecture == "graph"
                else _production_literal.plan_repair_prompt(
                    task["spans"],
                    failure="composition_relation_not_independently_recovered",
                    previous_raw=json.dumps(task.get("plan") or {}, ensure_ascii=False),
                    attempt=1,
                )
            ),
        )
        for index, task in enumerate(tasks)
        if task.get("plan_status") == "planned"
        and not task.get("composition_preflight_passed", False)
    ]
    repaired_indices = []
    for index, label, result in invoke_many(
        composition_repair_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["plan"],
        timeout=args.timeout, seed=args.seed + 31000,
        enable_thinking=True, temperature=0.0,
    ):
        task = tasks[index]
        status, plan = parse_plan(
            result.get("raw", ""), task["spans"],
            architecture=args.architecture,
        ) if result.get("ok") else ("plan_request_error", {})
        task[label] = result
        task["plan_status"] = status
        task["plan"] = plan
        task.setdefault("plan_attempts", []).append({
            "attempt": "composition_replan_1",
            "plan_status": status,
            "result": result,
            "serialization_only": False,
        })
        if status != "planned":
            task["composition_preflight_passed"] = False
            task["composition_preflight_verdict"] = None
            task["composition_preflight_attempt"] = 1
            continue
        task.update({
            "answer": plan["answer"],
            "selected_evidence_ids": plan["selected_evidence_ids"],
            "selected_spans": plan["selected_spans"],
        })
        repaired_indices.append(index)

    composition_recheck_requests = []
    for index in repaired_indices:
        task = tasks[index]
        if args.architecture == "graph":
            task["composition_preflight_edges"] = []
            for edge_index, edge_plan in enumerate(task["plan"]["edge_literal_plans"]):
                composition_recheck_requests.append((
                    index, f"composition_preflight_recheck::edge{edge_index}",
                    composition_prompt({
                        "plan": edge_plan,
                        "selected_spans": edge_plan["selected_spans"],
                    }),
                ))
        else:
            composition_recheck_requests.append((
                index, "composition_preflight_recheck", composition_prompt(task)
            ))
    for index, label, result in invoke_many(
        composition_recheck_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["gate"],
        timeout=args.timeout, seed=args.seed + 32000,
        enable_thinking=True, temperature=0.0,
    ):
        task = tasks[index]
        verdict = (
            _parse_composition_verdict(result.get("raw", ""))
            if result.get("ok") else None
        )
        if "::edge" in label:
            edge_index = int(label.rsplit("edge", 1)[1])
            proposed = str(task["plan"]["edges"][edge_index]["relation_kind"])
        else:
            edge_index = None
            proposed = str(task["plan"].get("relation_kind", ""))
        passed = bool(
            verdict
            and verdict["scope_link"] == "linked"
            and _production_literal.relation_kinds_compatible(
                verdict["relation"], proposed
            )
        )
        task[label] = result
        if edge_index is None:
            task["composition_preflight_verdict"] = verdict
            task["composition_preflight_passed"] = passed
        else:
            edge_record = {
                "edge_index": edge_index, "proposed_relation": proposed,
                "verdict": verdict, "passed": passed, "result": result,
            }
            task["composition_preflight_edges"].append(edge_record)
            task["composition_preflight_edge_history"].append(edge_record)
        task["composition_preflight_attempt"] = 1
    if args.architecture == "graph":
        for index in repaired_indices:
            task = tasks[index]
            edge_results = task.get("composition_preflight_edges", [])
            task["composition_preflight_passed"] = bool(
                len(edge_results) == len(task["plan"]["edges"])
                and all(item["passed"] for item in edge_results)
            )
            task["composition_preflight_verdict"] = edge_results

    formatter_requests = []
    for index, task in enumerate(tasks):
        plan = task.get("plan", {})
        if (
            task.get("plan_status") != "planned"
            or not task.get("composition_preflight_passed", False)
        ):
            continue
        task.update({
            "answer": plan["answer"],
            "selected_evidence_ids": plan["selected_evidence_ids"],
            "selected_spans": plan["selected_spans"],
        })
        formatter_requests.append((index, "formatter_generation", format_prompt(plan, task["spans"])))
    for index, label, result in invoke_many(
        formatter_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["formatter"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
        temperature=args.proposer_temperature,
    ):
        tasks[index][label] = result
    for task in tasks:
        result = task.get("formatter_generation")
        if result is None:
            task["parse_status"] = "not_attempted"
            continue
        status, question = parse_formatted_question(result.get("raw", ""), task)
        task["parse_status"] = status
        task["formatter_attempts"] = [{
            "attempt": 0,
            "parse_status": status,
            "result": result,
        }]
        if question is not None:
            task["question"] = question

    for retry in range(1, args.formatter_retries + 1):
        retry_requests = [
            (
                index,
                f"formatter_retry_{retry}",
                format_repair_prompt(
                    task["plan"], task["spans"],
                    failure=task["parse_status"], attempt=retry,
                ),
            )
            for index, task in enumerate(tasks)
            if task.get("formatter_generation") is not None
            and task.get("parse_status") != "parsed"
        ]
        if not retry_requests:
            break
        for index, _label, result in invoke_many(
            retry_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=stage_token_caps["formatter"],
            timeout=args.timeout, seed=args.seed, enable_thinking=True,
            temperature=args.proposer_temperature,
        ):
            task = tasks[index]
            status, question = parse_formatted_question(result.get("raw", ""), task)
            task["formatter_generation"] = result
            task["parse_status"] = status
            task.setdefault("formatter_attempts", []).append({
                "attempt": retry,
                "parse_status": status,
                "result": result,
            })
            task.pop("question", None)
            if question is not None:
                task["question"] = question

    formatter_attempted = [
        task for task in tasks if task.get("formatter_generation") is not None
    ]
    parsed_all = [task for task in tasks if task.get("parse_status") == "parsed"]
    parsed, seen_formatted = [], set()
    for task in parsed_all:
        key = (
            " ".join(task["question"].casefold().split()),
            " ".join(task["answer"].casefold().split()),
        )
        task["distinct_formatted_question"] = key not in seen_formatted
        if key in seen_formatted:
            task["gate_exclusion_reason"] = "duplicate_question_answer"
            continue
        seen_formatted.add(key)
        parsed.append(task)
    gate_requests = []
    for index, task in enumerate(tasks):
        if task.get("parse_status") != "parsed":
            continue
        gate_requests.extend([
            (index, "gate_a_quality", quality_prompt(task)),
            (index, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])
        if states is not None:
            k = task["session_index"]
            task["memory_coverage"] = memory_coverage_diagnostics(
                task["selected_spans"], states[k], states[k + 1]
            )
            gate_requests.append((
                index, "postwrite_memory_support",
                support_prompt(task, memory_spans(states[k + 1])),
            ))
    for index, label, result in invoke_many(
        gate_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["gate"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
        temperature=0.0,
    ):
        tasks[index][label] = result
    for task in parsed:
        apply_gate_a(task)
        support = task.get("postwrite_memory_support", {})
        verdict = (
            _parse_candidate_verdict(extract_answer(support.get("raw", "")))
            if support.get("ok") else None
        )
        task["postwrite_memory_support_verdict"] = verdict
        task["postwrite_memory_semantically_sufficient"] = verdict == "correct"

    mh_requests = []
    for index, task in enumerate(tasks):
        if task.get("parse_status") != "parsed" or task.get("gate_a") != "pass":
            continue
        task["gate_mh_ablations"] = []
        if args.architecture == "graph":
            task["gate_mh_edge_compositions"] = []
            for edge_index, edge_plan in enumerate(
                task["plan"]["edge_literal_plans"]
            ):
                mh_requests.append((
                    index, f"gate_mh_composition::edge{edge_index}",
                    composition_prompt({
                        "plan": edge_plan,
                        "selected_spans": edge_plan["selected_spans"],
                    }),
                ))
            for view in _production_graph.semantic_node_ablation_views(
                task["plan"], task["selected_spans"]
            ):
                ablation = {
                    "removed_node_id": view["removed_node_id"],
                    "removed_span_ids": view["removed_span_ids"],
                }
                task["gate_mh_ablations"].append(ablation)
                mh_requests.append((
                    index, f"gate_mh::node{view['removed_node_id']}",
                    support_prompt(task, view["remaining_spans"], ablation=True),
                ))
        else:
            mh_requests.append((
                index, "gate_mh_composition", composition_prompt(task),
            ))
            for removed in task["selected_spans"]:
                remaining = [
                    span for span in task["selected_spans"]
                    if span["span_id"] != removed["span_id"]
                ]
                ablation = {"removed_span_id": removed["span_id"]}
                task["gate_mh_ablations"].append(ablation)
                mh_requests.append((
                    index, f"gate_mh::{removed['span_id']}",
                    support_prompt(task, remaining, ablation=True),
                ))
    for index, label, result in invoke_many(
        mh_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=stage_token_caps["gate"],
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
        temperature=0.0,
    ):
        if label.startswith("gate_mh_composition"):
            tasks[index][label] = result
            if "::edge" in label:
                edge_index = int(label.rsplit("edge", 1)[1])
                verdict = (
                    _parse_composition_verdict(result.get("raw", ""))
                    if result.get("ok") else None
                )
                proposed = tasks[index]["plan"]["edges"][edge_index][
                    "relation_kind"
                ]
                tasks[index]["gate_mh_edge_compositions"].append({
                    "edge_index": edge_index,
                    "proposed_relation": proposed,
                    "verdict": verdict,
                    "passed": bool(
                        verdict and verdict["scope_link"] == "linked"
                        and _production_literal.relation_kinds_compatible(
                            verdict["relation"], proposed
                        )
                    ),
                    "result": result,
                })
            continue
        removed_id = label.split("::", 1)[1]
        if removed_id.startswith("node"):
            node_id = removed_id[len("node"):]
            ablation = next(
                item for item in tasks[index]["gate_mh_ablations"]
                if str(item["removed_node_id"]) == node_id
            )
        else:
            ablation = next(
                item for item in tasks[index]["gate_mh_ablations"]
                if str(item["removed_span_id"]) == removed_id
            )
        ablation["result"] = result
    for task in parsed:
        if task.get("gate_a") == "pass":
            if args.architecture == "graph":
                apply_graph_gate_mh(task)
            else:
                apply_gate_mh(task)
        temporal_violation = (
            temporal_answer_contract_violation(
                task["answer"], task["selected_spans"]
            )
            if question_requests_time(task["question"])
            else None
        )
        task["gate_t"] = "fail" if temporal_violation else "pass"
        task["gate_t_reason"] = temporal_violation

    accepted = [
        task for task in parsed
        if task.get("gate_a") == "pass"
        and task.get("gate_mh") == "pass"
        and task.get("gate_t") == "pass"
    ]
    approval_rate = (
        len(accepted) / len(formatter_attempted) if formatter_attempted else 0.0
    )
    search_results = [
        attempt["result"]
        for window in window_tasks
        for attempt in window.get("search_attempts", [])
    ]
    plan_results = [
        attempt["result"]
        for task in tasks
        for attempt in task.get("plan_attempts", [])
    ]
    refine_results = [
        task["refine_search_generation"] for task in tasks
        if isinstance(task.get("refine_search_generation"), dict)
    ]
    formatter_results = [
        attempt["result"]
        for task in tasks
        for attempt in task.get("formatter_attempts", [])
    ]
    composition_results = [
        result
        for task in tasks
        for key in ("composition_preflight", "composition_preflight_recheck")
        if isinstance((result := task.get(key)), dict)
    ] + [
        edge["result"]
        for task in tasks
        for edge in task.get("composition_preflight_edge_history", [])
        if isinstance(edge.get("result"), dict)
    ]
    truncated_search_windows = [
        window for window in window_tasks
        if any(
            attempt.get("result", {}).get("finish_reason") == "length"
            for attempt in window.get("search_attempts", [])
        )
    ]
    truncated_plan_tasks = [
        task for task in tasks
        if any(
            attempt.get("result", {}).get("finish_reason") == "length"
            for attempt in task.get("plan_attempts", [])
        )
    ]
    summary = {
        "scope": {
            "stream_id": stream_id,
            "windows": windows,
            "window_count": len(window_tasks),
            "raw_session_window_count": len(windows),
            "search_rollouts": args.search_rollouts,
            "pair_count": len(tasks),
            "candidate_unit": "one_anchor_ranked_hit_set",
            "raw_generation_source": "exact_prefix_sessions_only",
            "learned_memory_used_for_generation": False,
            "optimizer_or_training": False,
            "architecture": args.architecture,
            "semantic_endpoint_arity": (
                "2-N" if args.architecture == "graph" else 2
            ),
            "citation_count_may_exceed_endpoint_arity_for_coreference": True,
            "retrieval_query_strategy": (
                "rank_interleaved_dense_generated_query_missing_endpoint_"
                "and_literal_current_fact"
            ),
            "self_contained_historical_window_context_can_be_answer_node": (
                args.architecture == "graph"
            ),
            "unresolved_context_can_replace_retrieval_target": False,
            "plan_retries": args.plan_retries,
            "search_serialization_retries": args.search_serialization_retries,
            "search_contract_retries": args.search_serialization_retries,
            "formatter_retries": args.formatter_retries,
            "proposer_temperature": args.proposer_temperature,
            "plan_temperature": args.plan_temperature,
            "deterministic_format_fallback_allowed": False,
            "refinements_per_window": args.refinements_per_window,
            "graph_expansions_per_window": args.graph_expansions_per_window,
            "stage_token_caps": stage_token_caps,
        },
        "window_search_status": dict(Counter(
            task.get("search_status") for task in window_tasks
        )),
        "refine_status": dict(Counter(
            task.get("refine_status") for task in tasks
            if not task.get("refinement_round")
        )),
        "graph_expansion_status": dict(Counter(
            task.get("graph_expansion_status", "not_selected")
            for task in tasks if not task.get("graph_expansion_round")
        )),
        "expanded_graph_candidates": sum(
            task.get("graph_expansion_round") == 1 for task in tasks
        ),
        "refined_candidate_sets": sum(
            task.get("refinement_round") == 1 for task in tasks
        ),
        "refined_plans": sum(
            task.get("refinement_round") == 1
            and task.get("plan_status") == "planned"
            for task in tasks
        ),
        "plan_status": dict(Counter(task.get("plan_status") for task in tasks)),
        "planned_semantic_arity": dict(Counter(
            str(task.get("plan", {}).get("semantic_endpoint_arity", 2))
            for task in tasks if task.get("plan_status") == "planned"
        )),
        "plan_recovered_by_retry": sum(
            task.get("plan_status") == "planned"
            and len(task.get("plan_attempts", [])) > 1
            for task in tasks
        ),
        "composition_preflight": {
            "attempted": sum(
                task.get("composition_preflight_attempt") is not None
                for task in tasks
            ),
            "edge_attempted": len(composition_results),
            "initial_pass": sum(
                task.get("composition_preflight_attempt") == 0
                and task.get("composition_preflight_passed") is True
                for task in tasks
            ),
            "replanned": len(composition_repair_requests),
            "recheck_attempted": len(composition_recheck_requests),
            "final_pass": sum(
                task.get("composition_preflight_passed") is True
                for task in tasks
            ),
            "final_fail": sum(
                task.get("composition_preflight_passed") is False
                for task in tasks
            ),
        },
        "abstention_reason_grounding_retries": sum(
            any(
                attempt.get("plan_status") == "abstention_reason_not_grounded"
                for attempt in task.get("plan_attempts", [])
            )
            for task in tasks
        ),
        "generation_diagnostics": {
            "search": generation_diagnostics(search_results),
            "plan": generation_diagnostics(plan_results),
            "refine": generation_diagnostics(refine_results),
            "graph_expansion": generation_diagnostics(graph_expansion_results),
            "composition_preflight": generation_diagnostics(
                composition_results
            ),
            "formatter": generation_diagnostics(formatter_results),
        },
        "truncation_recovery": {
            "search_windows_truncated": len(truncated_search_windows),
            "search_windows_recovered": sum(
                window.get("search_status") in {"search_planned", "no_searches"}
                for window in truncated_search_windows
            ),
            "search_windows_unrecovered": sum(
                window.get("search_status") not in {"search_planned", "no_searches"}
                for window in truncated_search_windows
            ),
            "plan_candidates_truncated": len(truncated_plan_tasks),
            "plan_candidates_recovered": sum(
                task.get("plan_status") in {"planned", "abstained"}
                for task in truncated_plan_tasks
            ),
            "plan_candidates_unrecovered": sum(
                task.get("plan_status") not in {"planned", "abstained"}
                for task in truncated_plan_tasks
            ),
        },
        "parse_status": dict(Counter(task.get("parse_status") for task in tasks)),
        "formatter_attempted": len(formatter_attempted),
        "formatter_generation_attempts": sum(
            len(task.get("formatter_attempts", [])) for task in tasks
        ),
        "formatter_recovered_by_retry": sum(
            task.get("parse_status") == "parsed"
            and len(task.get("formatter_attempts", [])) > 1
            and not task.get("formatter_generation", {}).get("deterministic_fallback")
            for task in tasks
        ),
        "formatter_recovered_by_deterministic_fallback": sum(
            task.get("parse_status") == "parsed"
            and task.get("formatter_generation", {}).get("deterministic_fallback", False)
            for task in tasks
        ),
        "parsed": len(parsed_all),
        "distinct_formatted": len(parsed),
        "duplicate_formatted": len(parsed_all) - len(parsed),
        "formatted_semantic_arity": dict(Counter(
            str(task.get("plan", {}).get("semantic_endpoint_arity", 2))
            for task in parsed
        )),
        "accepted_semantic_arity": dict(Counter(
            str(task.get("plan", {}).get("semantic_endpoint_arity", 2))
            for task in accepted
        )),
        "gate_a": dict(Counter(task.get("gate_a") for task in parsed)),
        "gate_mh_after_a": dict(Counter(
            task.get("gate_mh") for task in parsed if task.get("gate_a") == "pass"
        )),
        "gate_t": dict(Counter(task.get("gate_t") for task in parsed)),
        "gate_a_and_mh_pass": sum(
            task.get("gate_a") == "pass" and task.get("gate_mh") == "pass"
            for task in parsed
        ),
        "proposer_approved_a_mh_t": len(accepted),
        "approval_rate_among_formatted": approval_rate,
        "approval_rate_among_contract_valid": (
            len(accepted) / len(parsed) if parsed else 0.0
        ),
        "approval_rate_among_raw_pairs": len(accepted) / len(tasks) if tasks else 0.0,
        "acceptance_target": {
            "minimum_approval_rate": args.minimum_approval_rate,
            "minimum_formatted_proposals": args.minimum_formatted_proposals,
            "target_met": (
                len(parsed) >= args.minimum_formatted_proposals
                and approval_rate >= args.minimum_approval_rate
            ),
        },
        "approval_floor": {
            "minimum_rate": args.minimum_approval_rate,
            "minimum_formatted_proposals": args.minimum_formatted_proposals,
            "rate_passed": (
                not formatter_attempted
                and args.minimum_formatted_proposals == 0
            ) or (
                bool(formatter_attempted)
                and len(accepted) / len(formatter_attempted)
                >= args.minimum_approval_rate
            ),
            "sample_size_passed": (
                len(parsed) >= args.minimum_formatted_proposals
            ),
        },
        "postwrite_provenance_complete": (
            sum(
                task["memory_coverage"]["all_postwrite_provenance_complete"]
                for task in parsed
            ) if states is not None else None
        ),
        "postwrite_memory_semantically_sufficient": (
            sum(
                task.get("postwrite_memory_semantically_sufficient", False)
                for task in parsed
            ) if states is not None else None
        ),
        "accepted_postwrite_memory_semantically_sufficient": (
            sum(
                task.get("postwrite_memory_semantically_sufficient", False)
                for task in accepted
            ) if states is not None else None
        ),
        "prefix_replay_sessions": len(replay),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"records_n{len(tasks)}.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            clean = {
                key: value for key, value in task.items()
                if key not in {"plan_prompt"}
            }
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    window_records = args.output_dir / f"windows_n{len(window_tasks)}.jsonl"
    with window_records.open("w") as handle:
        for task in window_tasks:
            clean = {key: value for key, value in task.items() if key != "search_prompt"}
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / f"summary_n{len(tasks)}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nwindows: {window_records}\nsummary: {summary_path}", flush=True)
    if len(formatter_attempted) < args.minimum_formatted_proposals:
        raise RuntimeError(
            "proposer approval audit is underpowered: "
            f"formatter_attempted={len(formatter_attempted)} "
            f"required={args.minimum_formatted_proposals}"
        )
    if approval_rate < args.minimum_approval_rate:
        raise RuntimeError(
            "proposer approval floor not met: "
            f"approved={len(accepted)} formatter_attempted={len(formatter_attempted)} "
            f"rate={approval_rate:.6f} floor={args.minimum_approval_rate:.6f}"
        )


if __name__ == "__main__":
    main()
