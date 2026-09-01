#!/usr/bin/env python3
"""Extract-then-link self-play audit for variable-arity raw-session multi-hop.

This probe consumes previously retrieved dense raw-session candidate sets.  It
does not consult learned memory, BM25, an external judge, or an optimizer.  The
same policy first extracts literal nodes, then independently discovers and
adversarially rechecks each edge before any question is formatted.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.memsp.selfplay_gate_utils import (
    apply_gate_a,
    call_chat,
    composition_prompt,
    quality_prompt,
    stable_seed,
    support_prompt,
)
from quarl.memsp import multihop_graph as graph
from quarl.memsp import multihop_literal as literal
from quarl.memsp.multihop_graph import (
    edge_retry_prompt as _edge_retry_prompt,
    node_retry_prompt as _node_retry_prompt,
    parse_edge_result as _parse_edge_result,
)
from quarl.memsp.multihop_graph_discovery import (
    candidate_edge_tasks,
    connected_graph_plans,
    ordered_window_nodes,
)
from quarl.memsp.live_proposer import (
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
    question_requests_time,
    temporal_answer_contract_violation,
)
from quarl.memsp.scoring import extract_answer
from quarl.trainer.ppo.memsp_ray_trainer import (
    _parse_candidate_verdict,
    _parse_composition_verdict,
)


def _load_candidate_sets(paths: list[Path]) -> list[dict]:
    records, seen = [], set()
    for path in paths:
        for line in path.open():
            source = json.loads(line)
            spans = source.get("spans") or []
            if not spans:
                continue
            current = tuple(
                (str(span.get("span_id", "")), str(span.get("selected_anchor_fact", "")))
                for span in spans if span.get("source_kind") == "current"
            )
            historical = tuple(
                str(span.get("span_id", ""))
                for span in spans if span.get("source_kind") == "historical"
            )
            key = (str(source.get("stream_id", "")), current, historical)
            if key in seen:
                continue
            seen.add(key)
            records.append({
                "source_path": str(path),
                "source_pair_idx": source.get("pair_idx"),
                "stream_id": source.get("stream_id", ""),
                "session_index": source.get("session_index"),
                "window_id": source.get("window_id"),
                "search": source.get("search"),
                "retrieval_queries": source.get("retrieval_queries", []),
                "spans": spans,
            })
    for index, record in enumerate(records):
        record["candidate_set_idx"] = index
    return records


def _write_records(path: Path, records: list[dict]) -> None:
    path.write_text("".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    ))


def format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    return graph.graph_format_prompt(plan, spans)


def format_repair_prompt(
    plan: dict, spans: list[dict], *, failure: str, attempt: int,
) -> list[dict]:
    return graph.graph_format_repair_prompt(
        plan, spans, failure=failure, attempt=attempt,
    )


def parse_formatted_question(raw: str, task: dict) -> tuple[str, str | None]:
    """Apply graph privacy plus the deployed proposer wire contract."""
    plan = task["plan"]
    status, question = graph.parse_graph_formatted_question(raw, plan)
    if status != "parsed":
        return status, question
    candidate = json.dumps({
        "question": question,
        "answer": task["answer"],
        "evidence_ids": plan["selected_evidence_labels"],
    })
    labels = evidence_label_map(task["spans"])
    parsed, _answer, evidence_ids = parse_candidate_details(
        candidate,
        qtype="multi_hop",
        allowed_evidence_ids={
            str(span["span_id"]) for span in task["spans"]
        },
        evidence_label_map=labels,
        require_evidence=True,
    )
    if parsed is None or evidence_ids != task["selected_evidence_ids"]:
        return "invalid_candidate_contract", None
    violation = proposer_format_contract_violation(parsed, task["answer"])
    return (violation, None) if violation else ("parsed", parsed)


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


def invoke_many(
    requests: list[tuple[int, str, list[dict]]], *, base_url: str,
    model: str, workers: int, max_tokens: int, timeout: float, seed: int,
    enable_thinking: bool | None = None, temperature: float = 0.0,
) -> list[tuple[int, str, dict]]:
    """Run frozen-model self-play calls without importing a retrieval probe."""
    def invoke(item: tuple[int, str, list[dict]]) -> tuple[int, str, dict]:
        index, label, messages = item
        result = call_chat(
            base_url, model, messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=stable_seed("graph_discovery", index, label, base=seed),
            timeout=timeout,
            enable_thinking=enable_thinking,
        )
        return index, label, result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(invoke, requests))


def _load_session_streams(path: Path) -> dict[str, list[dict]]:
    """Load lossless raw sessions without consulting writer memory."""
    import pandas as pd

    frame = pd.read_parquet(path)
    streams: dict[str, list[dict]] = defaultdict(list)
    for row in frame.sort_values(["stream_id", "session_idx"]).itertuples():
        sessions = json.loads(row.sessions)
        if not isinstance(sessions, list):
            raise ValueError(f"sessions must decode to a list in {path}")
        streams[str(row.stream_id)].extend(sessions)
    return dict(streams)


def _build_dense_raw_candidate_sets(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    """Plan anchors with the frozen model, then dense-search exact raw history.

    This is deliberately implemented in the graph probe instead of importing
    an older replay artifact: several historical artifacts used a lexical
    audit helper even though their downstream graph stage was semantic.  Every
    emitted candidate records its actual backend and encoder so provenance can
    be audited from the JSONL itself.
    """
    streams = _load_session_streams(args.sessions)
    requested = list(dict.fromkeys(args.stream_id or sorted(streams)))
    missing = [stream_id for stream_id in requested if stream_id not in streams]
    if missing:
        raise ValueError(f"unknown stream ids in {args.sessions}: {missing}")

    windows = []
    for stream_id in requested:
        sessions = streams[stream_id]
        for session_index in range(1, len(sessions)):
            current = exact_turn_spans([sessions[session_index]], "current")
            historical = exact_turn_spans(sessions[:session_index], "historical")
            if not current or not historical:
                continue
            windows.append({
                "stream_id": stream_id,
                "session_index": session_index,
                "window_id": f"{stream_id}::k{session_index}j1",
                "current": current,
                "historical": historical,
                "search_attempts": [],
            })

    search_results = []
    requests = [
        (index, "search", literal.search_prompt(window["current"]))
        for index, window in enumerate(windows)
    ]
    for index, label, result in invoke_many(
        requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.search_max_tokens,
        timeout=args.timeout, seed=args.seed - 1000,
        enable_thinking=True, temperature=0.0,
    ):
        window = windows[index]
        status, searches = (
            literal.parse_search_plan(result.get("raw", ""), window["current"])
            if result.get("ok") else ("search_request_error", [])
        )
        window.update({
            "search_generation": result,
            "search_status": status,
            "searches": searches,
        })
        window["search_attempts"].append({
            "attempt": 0, "status": status, "result": result,
        })
        search_results.append(result)

    retry_requests = []
    for index, window in enumerate(windows):
        status = window.get("search_status")
        if status not in literal.SEARCH_CONTRACT_FAILURES:
            continue
        prompt = (
            literal.search_serialization_repair_prompt(window["current"])
            if status == "invalid_search_json"
            else literal.search_contract_repair_prompt(
                window["current"], failure=status,
            )
        )
        retry_requests.append((index, "search_retry", prompt))
    for index, label, result in invoke_many(
        retry_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.search_max_tokens,
        timeout=args.timeout, seed=args.seed - 900,
        enable_thinking=True, temperature=0.0,
    ):
        window = windows[index]
        status, searches = (
            literal.parse_search_plan(result.get("raw", ""), window["current"])
            if result.get("ok") else ("search_request_error", [])
        )
        window.update({
            "search_generation": result,
            "search_status": status,
            "searches": searches,
        })
        window["search_attempts"].append({
            "attempt": 1, "status": status, "result": result,
        })
        search_results.append(result)

    retriever = literal.configure_raw_session_dense_retriever(
        str(args.raw_session_embedding_model),
        args.raw_session_embedding_device,
        context_turns=args.raw_session_context_turns,
    )
    candidates = []
    for window in windows:
        if window.get("search_status") != "search_planned":
            continue
        grouped = literal.raw_session_candidate_sets(
            window["current"], window["historical"], window["searches"],
            searches_per_window=args.searches_per_window,
            hits_per_search=args.hits_per_search,
            retriever=retriever,
        )
        for candidate in grouped:
            candidates.append({
                **candidate,
                "source_path": str(args.sessions),
                "source_pair_idx": None,
                "stream_id": window["stream_id"],
                "session_index": window["session_index"],
                "window_id": window["window_id"],
                "search_attempts": window["search_attempts"],
                "search_status": window["search_status"],
                "retrieval_backend": "dense",
                "raw_session_embedding_model": str(args.raw_session_embedding_model),
                "raw_session_context_turns": args.raw_session_context_turns,
            })
    for index, candidate in enumerate(candidates):
        candidate["candidate_set_idx"] = index
    return candidates, search_results



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-records", type=Path, action="append", default=[])
    parser.add_argument(
        "--input-candidate-checkpoint", type=Path,
        help="Reuse a completed node-extraction JSONL and rerun edges/questions/gates only.",
    )
    parser.add_argument(
        "--sessions", type=Path,
        help=(
            "Build a fresh candidate pool from this raw-session parquet using "
            "dense retrieval. Mutually exclusive with replay inputs."
        ),
    )
    parser.add_argument(
        "--stream-id", action="append", default=[],
        help="Raw-session stream to include; repeatable. The default uses every stream.",
    )
    parser.add_argument("--raw-session-embedding-model", type=Path)
    parser.add_argument("--raw-session-embedding-device", default="cpu")
    parser.add_argument("--raw-session-context-turns", type=int, default=2)
    parser.add_argument("--searches-per-window", type=int, default=3)
    parser.add_argument("--hits-per-search", type=int, default=4)
    parser.add_argument("--search-max-tokens", type=int, default=8192)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--node-max-tokens", type=int, default=8192)
    parser.add_argument("--edge-max-tokens", type=int, default=6144)
    parser.add_argument("--formatter-max-tokens", type=int, default=4096)
    parser.add_argument("--gate-max-tokens", type=int, default=6144)
    parser.add_argument("--formatter-retries", type=int, default=2)
    parser.add_argument("--minimum-formatted-proposals", type=int, default=30)
    parser.add_argument("--minimum-approval-rate", type=float, default=0.5)
    parser.add_argument(
        "--max-candidate-sets", type=int, default=0,
        help="Optional deterministic prefix for a scheduler backfill pilot; zero uses all.",
    )
    parser.add_argument(
        "--max-arity", type=int, default=0,
        help=(
            "Drop plans above this many semantic nodes before formatting; "
            "zero keeps every arity. Arity 4-5 graphs showed 0-25%% approval "
            "vs ~42%% for arity 2-3 in the 2026-08-29 baseline (bundling "
            "several loosely-related facts makes each one individually "
            "removable, failing the node-necessity ablation gate)."
        ),
    )
    parser.add_argument(
        "--edge-discovery-mode", choices=("pairwise", "list"), default="pairwise",
        help=(
            "pairwise (default): candidate_edge_tasks's C(n,2) enumeration, "
            "one edge-discovery call per pair -- the mechanism that measured "
            "the 2026-08-29 24.2%%->~37%% baseline, kept as the default so "
            "this probe stays comparable to that history. list: one call per "
            "window listing every node at once, asking for every linked pair "
            "in one JSON list (2026-08-29 trainer port -- see "
            "quarl.memsp.multihop_graph.graph_edge_list_prompt / "
            "parse_graph_edge_list_verdict). Challenge and necessity are "
            "identical either way; only discovery's call volume differs."
        ),
    )
    parser.add_argument(
        "--require-relation-kind-compatibility", action="store_true",
        help=(
            "Reproduce the historical over-strict edge gate: after discovery "
            "and challenge both say linked, also require compatible internal "
            "taxonomy labels. The production default uses link agreement and "
            "leaves compositional validity to the relation-hidden necessity audit."
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    input_modes = sum(bool(value) for value in (
        args.input_records, args.input_candidate_checkpoint, args.sessions,
    ))
    if input_modes != 1:
        parser.error(
            "provide exactly one of --input-records, "
            "--input-candidate-checkpoint, or --sessions"
        )
    if args.sessions is not None and args.raw_session_embedding_model is None:
        parser.error("--sessions requires --raw-session-embedding-model")
    if args.raw_session_context_turns < 0:
        parser.error("--raw-session-context-turns must be non-negative")
    if args.searches_per_window < 1 or args.hits_per_search < 1:
        parser.error("searches/hits per window must be positive")

    search_results = []
    if args.input_candidate_checkpoint is not None:
        candidate_sets = [
            json.loads(line)
            for line in args.input_candidate_checkpoint.open()
            if line.strip()
        ]
    elif args.sessions is not None:
        candidate_sets, search_results = _build_dense_raw_candidate_sets(args)
    else:
        candidate_sets = _load_candidate_sets(args.input_records)
    if args.max_candidate_sets > 0:
        candidate_sets = candidate_sets[: args.max_candidate_sets]
        for index, record in enumerate(candidate_sets):
            record["candidate_set_idx"] = index
    observed_backends = sorted({
        str(task.get("retrieval_backend", "unrecorded"))
        for task in candidate_sets
    })
    observed_stream_ids = sorted({
        str(task.get("stream_id", "")) for task in candidate_sets
        if str(task.get("stream_id", ""))
    })
    print(
        f"loaded {len(candidate_sets)} distinct raw-session candidate sets "
        f"(retrieval_backends={observed_backends})",
        flush=True,
    )
    node_requests = [] if args.input_candidate_checkpoint is not None else [
        (index, "node_extraction", graph.graph_node_prompt(task["spans"]))
        for index, task in enumerate(candidate_sets)
    ]
    node_results = [
        attempt["result"]
        for task in candidate_sets for attempt in task.get("node_attempts", [])
        if isinstance(attempt.get("result"), dict)
    ] if args.input_candidate_checkpoint is not None else []
    for index, label, result in invoke_many(
        node_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.node_max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=True, temperature=0.0,
    ):
        candidate_sets[index][label] = result
        node_results.append(result)
    for task in candidate_sets:
        if args.input_candidate_checkpoint is not None:
            continue
        result = task.get("node_extraction", {})
        status, extraction = (
            graph.parse_graph_node_candidates(result.get("raw", ""), task["spans"])
            if result.get("ok") else ("node_request_error", {})
        )
        task["node_status"] = status
        task["node_extraction_parsed"] = extraction
        task["node_attempts"] = [{"status": status, "result": result}]

    retry_requests = [
        (index, "node_retry", _node_retry_prompt(task, task["node_status"]))
        for index, task in enumerate(candidate_sets)
        if args.input_candidate_checkpoint is None
        and task["node_status"] != "graph_nodes_extracted"
        and not (
            task["node_status"] == "no_valid_graph_node_pairs"
            and task.get("node_extraction_parsed", {}).get("candidate_count") == 0
        )
    ]
    for index, label, result in invoke_many(
        retry_requests, base_url=args.base_url, model=args.model,
        workers=args.workers,
        max_tokens=min(args.node_max_tokens, args.formatter_max_tokens),
        timeout=args.timeout, seed=args.seed + 1000,
        enable_thinking=False, temperature=0.0,
    ):
        task = candidate_sets[index]
        status, extraction = (
            graph.parse_graph_node_candidates(result.get("raw", ""), task["spans"])
            if result.get("ok") else ("node_request_error", {})
        )
        task[label] = result
        task["node_status"] = status
        task["node_extraction_parsed"] = extraction
        task["node_attempts"].append({"status": status, "result": result})
        node_results.append(result)
    _write_records(args.output_dir / "candidate_sets_partial.jsonl", candidate_sets)

    edge_results = []
    if args.edge_discovery_mode == "pairwise":
        edge_tasks = candidate_edge_tasks(candidate_sets)
        print(
            f"enumerated {len(edge_tasks)} chronological atomic-node pairs",
            flush=True,
        )

        discover_requests = [
            (index, "edge_discovery", graph.graph_edge_prompt(
                task["earlier_node"], task["later_node"], task["spans"]
            )) for index, task in enumerate(edge_tasks)
        ]
        for index, label, result in invoke_many(
            discover_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=args.edge_max_tokens,
            timeout=args.timeout, seed=args.seed + 2000,
            enable_thinking=True, temperature=0.0,
        ):
            edge_tasks[index][label] = result
            status, verdict = _parse_edge_result(edge_tasks[index], result)
            edge_tasks[index]["edge_discovery_status"] = status
            edge_tasks[index]["edge_discovery_verdict"] = verdict
            edge_results.append(result)

        discovery_retry_requests = [
            (index, "edge_discovery_retry", _edge_retry_prompt(
                task, task.get("edge_discovery_status", "missing"), challenge=False,
            )) for index, task in enumerate(edge_tasks)
            if task.get("edge_discovery_status") not in {"edge_linked", "edge_not_linked"}
        ]
        for index, label, result in invoke_many(
            discovery_retry_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=args.edge_max_tokens,
            timeout=args.timeout, seed=args.seed + 2100,
            enable_thinking=True, temperature=0.0,
        ):
            task = edge_tasks[index]
            task[label] = result
            status, verdict = _parse_edge_result(task, result)
            task["edge_discovery_status"] = status
            task["edge_discovery_verdict"] = verdict
            edge_results.append(result)
    else:
        # list mode: one call per window (all its nodes at once) instead of
        # one call per pair. See quarl/trainer/ppo/memsp_ray_trainer.py's
        # _multihop_graph_discover_edges for the production port of this
        # same mechanism; program.md 2026-08-29 "DECISION: replace edge
        # discovery's O(n^2) pairwise calls with one list-output call per
        # window".
        windows = []
        for candidate_set_idx, task in enumerate(candidate_sets):
            if task["node_status"] != "graph_nodes_extracted":
                continue
            ordered = ordered_window_nodes(task)
            if len(ordered) < 2:
                continue
            labeled = [
                (f"N{position + 1}", uid, node)
                for position, (uid, node) in enumerate(ordered)
            ]
            windows.append({
                "candidate_set_idx": candidate_set_idx, "task": task,
                "labeled_nodes": labeled,
                "node_by_label": {label: node for label, _uid, node in labeled},
                "uid_by_label": {label: uid for label, uid, _node in labeled},
            })
        print(
            f"enumerated {len(windows)} windows for list-output edge discovery "
            f"(pairwise mode would have enumerated "
            f"{len(candidate_edge_tasks(candidate_sets))} pairs)",
            flush=True,
        )

        def _discovery_requests(window_indices, retry=False):
            return [
                (wi, "edge_discovery_list", (
                    graph.graph_edge_list_retry_prompt(
                        [(label, node) for label, _uid, node in
                         windows[wi]["labeled_nodes"]],
                        windows[wi]["task"]["spans"],
                        windows[wi].get("discovery_status", "missing"),
                    ) if retry else graph.graph_edge_list_prompt(
                        [(label, node) for label, _uid, node in
                         windows[wi]["labeled_nodes"]],
                        windows[wi]["task"]["spans"],
                    )
                )) for wi in window_indices
            ]

        for wi, _label, result in invoke_many(
            _discovery_requests(range(len(windows))), base_url=args.base_url,
            model=args.model, workers=args.workers, max_tokens=args.edge_max_tokens,
            timeout=args.timeout, seed=args.seed + 2000,
            enable_thinking=True, temperature=0.0,
        ):
            status, parsed = (
                graph.parse_graph_edge_list_verdict(
                    result.get("raw", ""), windows[wi]["node_by_label"],
                ) if result.get("ok") else ("edge_request_error", {})
            )
            windows[wi]["discovery_status"] = status
            windows[wi]["discovery_result"] = parsed
            edge_results.append(result)

        pending = [
            wi for wi, w in enumerate(windows)
            if w.get("discovery_status") != "graph_edge_list_parsed"
        ]
        if pending:
            for wi, _label, result in invoke_many(
                _discovery_requests(pending, retry=True), base_url=args.base_url,
                model=args.model, workers=args.workers, max_tokens=args.edge_max_tokens,
                timeout=args.timeout, seed=args.seed + 2100,
                enable_thinking=True, temperature=0.0,
            ):
                status, parsed = (
                    graph.parse_graph_edge_list_verdict(
                        result.get("raw", ""), windows[wi]["node_by_label"],
                    ) if result.get("ok") else ("edge_request_error", {})
                )
                windows[wi]["discovery_status"] = status
                windows[wi]["discovery_result"] = parsed
                edge_results.append(result)

        edge_tasks = []
        for window in windows:
            if window.get("discovery_status") != "graph_edge_list_parsed":
                continue
            task = window["task"]
            uid_by_label, node_by_label = window["uid_by_label"], window["node_by_label"]
            for proposed in window["discovery_result"]["edges"]:
                edge_tasks.append({
                    "edge_idx": len(edge_tasks),
                    "candidate_set_idx": window["candidate_set_idx"],
                    "stream_id": task["stream_id"],
                    "session_index": task.get("session_index"),
                    "window_id": task.get("window_id"),
                    "spans": task["spans"],
                    "earlier_node_uid": uid_by_label[proposed["from_node"]],
                    "later_node_uid": uid_by_label[proposed["to_node"]],
                    "earlier_node": node_by_label[proposed["from_node"]],
                    "later_node": node_by_label[proposed["to_node"]],
                    "edge_discovery_status": "edge_linked",
                    "edge_discovery_verdict": {
                        "decision": "linked",
                        "relation_kind": proposed["relation_kind"],
                        "shared_scope": proposed["shared_scope"],
                        "earlier_witness": proposed["earlier_witness"],
                        "later_witness": proposed["later_witness"],
                    },
                })
        print(
            f"list-output discovery proposed {len(edge_tasks)} edges from "
            f"{len(windows)} windows",
            flush=True,
        )

    challenge_requests = [
        (index, "edge_challenge", graph.graph_edge_prompt(
            task["earlier_node"], task["later_node"], task["spans"], challenge=True,
        )) for index, task in enumerate(edge_tasks)
        if task.get("edge_discovery_status") == "edge_linked"
    ]
    for index, label, result in invoke_many(
        challenge_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.edge_max_tokens,
        timeout=args.timeout, seed=args.seed + 3000,
        enable_thinking=True, temperature=0.0,
    ):
        task = edge_tasks[index]
        task[label] = result
        status, verdict = _parse_edge_result(task, result)
        task["edge_challenge_status"] = status
        task["edge_challenge_verdict"] = verdict
        edge_results.append(result)

    challenge_retry_requests = [
        (index, "edge_challenge_retry", _edge_retry_prompt(
            task, task.get("edge_challenge_status", "missing"), challenge=True,
        )) for index, task in enumerate(edge_tasks)
        if task.get("edge_discovery_status") == "edge_linked"
        and task.get("edge_challenge_status") not in {"edge_linked", "edge_not_linked"}
    ]
    for index, label, result in invoke_many(
        challenge_retry_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.edge_max_tokens,
        timeout=args.timeout, seed=args.seed + 3100,
        enable_thinking=True, temperature=0.0,
    ):
        task = edge_tasks[index]
        task[label] = result
        status, verdict = _parse_edge_result(task, result)
        task["edge_challenge_status"] = status
        task["edge_challenge_verdict"] = verdict
        edge_results.append(result)

    relation_verified_edges = []
    for task in edge_tasks:
        first = task.get("edge_discovery_verdict", {})
        second = task.get("edge_challenge_verdict", {})
        selected_verdict = graph.select_double_confirmed_edge_verdict(
            task.get("edge_discovery_status", ""), first,
            task.get("edge_challenge_status", ""), second,
            require_relation_kind_compatibility=(
                args.require_relation_kind_compatibility
            ),
        )
        task["edge_agreed"] = selected_verdict is not None
        if selected_verdict is None:
            continue
        task["edge_verdict"] = selected_verdict
        relation_verified_edges.append(task)
    print(
        f"relation-verified {len(relation_verified_edges)} edges",
        flush=True,
    )

    # A third, relation-hidden audit asks the model a different question: not
    # which taxonomy label fits, but whether both records are actually needed
    # for one complete factual claim. This targets correlated self-play failures
    # where discovery and challenge agree on a plausible label despite an
    # independent-episode or intermediate-step interpretation.
    necessity_requests = [
        (index, "edge_necessity", graph.graph_edge_necessity_prompt(
            task["earlier_node"], task["later_node"], task["spans"],
        ))
        for index, task in enumerate(edge_tasks) if task.get("edge_agreed")
    ]
    for index, label, result in invoke_many(
        necessity_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.edge_max_tokens,
        timeout=args.timeout, seed=args.seed + 3200,
        enable_thinking=True, temperature=0.0,
    ):
        task = edge_tasks[index]
        task[label] = result
        status, verdict = (
            graph.parse_graph_edge_necessity(result.get("raw", ""))
            if result.get("ok") else ("edge_necessity_request_error", {})
        )
        task["edge_necessity_status"] = status
        task["edge_necessity_verdict"] = verdict
        edge_results.append(result)

    necessity_retry_requests = [
        (index, "edge_necessity_retry", (
            graph.graph_edge_necessity_prompt(
                task["earlier_node"], task["later_node"], task["spans"],
            )[:-1]
            + [{"role": "user", "content": (
                graph.graph_edge_necessity_prompt(
                    task["earlier_node"], task["later_node"], task["spans"],
                )[-1]["content"]
                + "\n\nSERIALIZATION RECOVERY: Return only the exact two-field JSON object."
            )}]
        ))
        for index, task in enumerate(edge_tasks)
        if task.get("edge_agreed")
        and task.get("edge_necessity_status") not in {
            "edge_necessary", "edge_not_necessary",
        }
    ]
    for index, label, result in invoke_many(
        necessity_retry_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.edge_max_tokens,
        timeout=args.timeout, seed=args.seed + 3210,
        enable_thinking=True, temperature=0.0,
    ):
        task = edge_tasks[index]
        task[label] = result
        status, verdict = (
            graph.parse_graph_edge_necessity(result.get("raw", ""))
            if result.get("ok") else ("edge_necessity_request_error", {})
        )
        task["edge_necessity_status"] = status
        task["edge_necessity_verdict"] = verdict
        edge_results.append(result)

    verified_edges = [
        task for task in relation_verified_edges
        if task.get("edge_necessity_status") == "edge_necessary"
    ]
    print(
        f"necessity-verified {len(verified_edges)} edges",
        flush=True,
    )
    _write_records(args.output_dir / "edges_partial.jsonl", edge_tasks)

    proposals, graph_build_status = connected_graph_plans(verified_edges)
    if args.max_arity > 0:
        before = len(proposals)
        proposals = [
            task for task in proposals
            if int(task["plan"]["semantic_endpoint_arity"]) <= args.max_arity
        ]
        print(
            f"arity cap <= {args.max_arity}: kept {len(proposals)}/{before} plans "
            "(arity 4-5 graphs showed 0-25% approval vs ~42% for 2-3 in the "
            "2026-08-29 baseline; see program.md)",
            flush=True,
        )
    deduplicated, seen_plans = [], set()
    semantic_plan_duplicates = 0
    for task in proposals:
        plan = task["plan"]
        task["arm"] = "repaired"
        task["qtype"] = "multi_hop"
        task["composition_mode"] = "graph"
        if not task.get("window_id"):
            task["window_id"] = (
                f"{task['stream_id']}::k{int(task['session_index'])}j1"
            )
        # A changed relation label/scope or paraphrased formatter question
        # does not create a new information need when the stream, evidence,
        # and literal answer values are identical.
        key = (
            str(task["stream_id"]),
            tuple(sorted(plan["selected_evidence_ids"])),
            " ".join(plan["answer"].casefold().split()),
        )
        if key in seen_plans:
            semantic_plan_duplicates += 1
            continue
        seen_plans.add(key)
        task["proposal_idx"] = len(deduplicated)
        task["answer"] = plan["answer"]
        task["selected_evidence_ids"] = plan["selected_evidence_ids"]
        task["selected_spans"] = plan["selected_spans"]
        deduplicated.append(task)
    proposals = deduplicated

    formatter_requests = [
        (index, "formatter_generation", format_prompt(task["plan"], task["spans"]))
        for index, task in enumerate(proposals)
    ]
    formatter_results = []
    for index, label, result in invoke_many(
        formatter_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.formatter_max_tokens,
        timeout=args.timeout, seed=args.seed + 4000,
        enable_thinking=True, temperature=0.9,
    ):
        proposals[index][label] = result
        formatter_results.append(result)
    for task in proposals:
        result = task.get("formatter_generation", {})
        status, question = (
            parse_formatted_question(result.get("raw", ""), task)
            if result.get("ok") else ("formatter_request_error", None)
        )
        task["parse_status"] = status
        task["formatter_attempts"] = [{"status": status, "result": result}]
        if question is not None:
            task["question"] = question
    for retry in range(1, args.formatter_retries + 1):
        requests = [
            (index, f"formatter_retry_{retry}", format_repair_prompt(
                task["plan"], task["spans"], failure=task["parse_status"], attempt=retry,
            )) for index, task in enumerate(proposals)
            if task["parse_status"] != "parsed"
        ]
        for index, label, result in invoke_many(
            requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=args.formatter_max_tokens,
            timeout=args.timeout, seed=args.seed + 4000 + retry,
            enable_thinking=True, temperature=0.9,
        ):
            task = proposals[index]
            status, question = (
                parse_formatted_question(result.get("raw", ""), task)
                if result.get("ok") else ("formatter_request_error", None)
            )
            task[label] = result
            task["parse_status"] = status
            task["formatter_attempts"].append({"status": status, "result": result})
            task.pop("question", None)
            if question is not None:
                task["question"] = question
            formatter_results.append(result)

    formatted, seen_qa = [], set()
    for task in proposals:
        if task.get("parse_status") != "parsed":
            continue
        key = (
            " ".join(task["question"].casefold().split()),
            " ".join(task["answer"].casefold().split()),
        )
        if key in seen_qa:
            task["gate_exclusion_reason"] = "duplicate_question_answer"
            task["distinct_formatted_question"] = False
            continue
        seen_qa.add(key)
        task["distinct_formatted_question"] = True
        formatted.append(task)
    formatted_indices = {task["proposal_idx"] for task in formatted}
    _write_records(args.output_dir / "proposals_partial.jsonl", proposals)

    gate_requests = []
    for index, task in enumerate(proposals):
        if task["proposal_idx"] not in formatted_indices:
            continue
        gate_requests.extend([
            (index, "gate_a_quality", quality_prompt(task)),
            (index, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])
    gate_results = []
    for index, label, result in invoke_many(
        gate_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.gate_max_tokens,
        timeout=args.timeout, seed=args.seed + 5000,
        enable_thinking=True, temperature=0.0,
    ):
        proposals[index][label] = result
        gate_results.append(result)
    for task in formatted:
        apply_gate_a(task)

    mh_requests = []
    for index, task in enumerate(proposals):
        if (
            task["proposal_idx"] not in formatted_indices
            or task.get("gate_a") != "pass"
        ):
            continue
        task["gate_mh_edge_compositions"] = []
        task["gate_mh_ablations"] = []
        for edge_index, edge_plan in enumerate(task["plan"]["edge_literal_plans"]):
            mh_requests.append((
                index, f"gate_mh_composition::edge{edge_index}",
                composition_prompt({
                    "plan": edge_plan, "selected_spans": edge_plan["selected_spans"],
                }),
            ))
        for view in graph.semantic_node_ablation_views(task["plan"], task["selected_spans"]):
            task["gate_mh_ablations"].append({
                "removed_node_id": view["removed_node_id"],
                "removed_span_ids": view["removed_span_ids"],
            })
            mh_requests.append((
                index, f"gate_mh::node{view['removed_node_id']}",
                support_prompt(task, view["remaining_spans"], ablation=True),
            ))
    for index, label, result in invoke_many(
        mh_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.gate_max_tokens,
        timeout=args.timeout, seed=args.seed + 6000,
        enable_thinking=True, temperature=0.0,
    ):
        task = proposals[index]
        gate_results.append(result)
        if label.startswith("gate_mh_composition"):
            edge_index = int(label.rsplit("edge", 1)[1])
            verdict = (
                _parse_composition_verdict(result.get("raw", ""))
                if result.get("ok") else None
            )
            proposed = task["plan"]["edges"][edge_index]["relation_kind"]
            # relation_kind is never rendered into the solver-facing question
            # or answer -- it is an internal graph-construction label, not a
            # claim the final question depends on. Requiring the independent
            # composition-verifier to reproduce the exact same one-of-7
            # category (rather than just confirming a real link exists)
            # measurably rejects genuine edges: on a 174-window baseline probe
            # (2026-08-29), 10 of 28 edge-composition failures were cases
            # where the verifier agreed the facts were "linked" but named a
            # different (frequently overlapping, e.g. state_progression vs
            # plan_to_outcome) relation label. See outputs/inference_probe_
            # 20260828/multihop_graph_discovery_baseline_v2/proposals.jsonl.
            task["gate_mh_edge_compositions"].append({
                "edge_index": edge_index, "proposed_relation": proposed,
                "verdict": verdict,
                "passed": bool(verdict and verdict["scope_link"] == "linked"),
                "result": result,
            })
        else:
            node_id = label.rsplit("node", 1)[1]
            ablation = next(item for item in task["gate_mh_ablations"]
                            if str(item["removed_node_id"]) == node_id)
            ablation["result"] = result
    for task in formatted:
        if task.get("gate_a") == "pass":
            apply_graph_gate_mh(task)
        temporal = (
            temporal_answer_contract_violation(task["answer"], task["selected_spans"])
            if question_requests_time(task["question"]) else None
        )
        task["gate_t"] = "fail" if temporal else "pass"
        task["gate_t_reason"] = temporal

    accepted = [
        task for task in formatted
        if task.get("gate_a") == task.get("gate_mh") == task.get("gate_t") == "pass"
    ]
    rate = len(accepted) / len(formatted) if formatted else 0.0

    def acceptance_breakdown(key_fn) -> dict:
        buckets = {}
        keys = sorted({str(key_fn(task)) for task in formatted})
        for key in keys:
            bucket = [task for task in formatted if str(key_fn(task)) == key]
            approved = sum(
                task.get("gate_a") == task.get("gate_mh") == task.get("gate_t") == "pass"
                for task in bucket
            )
            buckets[key] = {
                "distinct_formatted": len(bucket),
                "approved_a_mh_t": approved,
                "approval_rate": approved / len(bucket),
            }
        return buckets

    def relation_acceptance_breakdown() -> dict:
        """Question-incidence conversion for every relation used by a graph.

        A variable-arity graph can contain more than one operator, so these
        buckets intentionally overlap.  This is diagnostic only and never
        changes which proposal passes.
        """
        buckets = {}
        relation_kinds = sorted({
            str(edge["relation_kind"])
            for task in formatted for edge in task["plan"].get("edges", [])
        })
        for relation_kind in relation_kinds:
            bucket = [
                task for task in formatted
                if any(
                    edge.get("relation_kind") == relation_kind
                    for edge in task["plan"].get("edges", [])
                )
            ]
            approved = sum(
                task.get("gate_a") == task.get("gate_mh") == task.get("gate_t") == "pass"
                for task in bucket
            )
            buckets[relation_kind] = {
                "distinct_formatted_question_incidence": len(bucket),
                "approved_a_mh_t_question_incidence": approved,
                "approval_rate": approved / len(bucket),
            }
        return buckets

    def contains_exact_recording_timestamp(task: dict) -> bool:
        """Audit formatter leakage; do not treat timestamp equality as a gate."""
        question = " ".join(str(task.get("question", "")).casefold().split())
        return any(
            normalized and normalized in question
            for normalized in {
                " ".join(str(span.get("timestamp", "")).casefold().split())
                for span in task.get("selected_spans", [])
            }
        )

    relation_disagreements = Counter()
    for task in edge_tasks:
        first = task.get("edge_discovery_verdict", {})
        second = task.get("edge_challenge_verdict", {})
        if (
            task.get("edge_discovery_status") == "edge_linked"
            and task.get("edge_challenge_status") == "edge_linked"
            and not graph.relation_kinds_compatible(
                first.get("relation_kind"), second.get("relation_kind")
            )
        ):
            relation_disagreements[
                f"{first.get('relation_kind', 'missing')}->{second.get('relation_kind', 'missing')}"
            ] += 1

    summary = {
        "scope": {
            "architecture": "extract_then_independently_link_2-N",
            "model": args.model,
            "input_records": [str(path) for path in args.input_records],
            "input_candidate_checkpoint": (
                str(args.input_candidate_checkpoint)
                if args.input_candidate_checkpoint is not None else None
            ),
            "sessions": str(args.sessions) if args.sessions is not None else None,
            "requested_stream_ids": list(args.stream_id),
            "stream_ids": observed_stream_ids,
            "raw_generation_source": (
                "fresh_dense_raw_sessions"
                if args.sessions is not None
                else "replayed_candidate_sets"
            ),
            "learned_memory_used_for_generation": False,
            "retrieval_backends": observed_backends,
            "bm25_used": (
                True if "bm25" in observed_backends
                else False if observed_backends == ["dense"]
                else None
            ),
            "raw_session_embedding_model": (
                str(args.raw_session_embedding_model)
                if args.raw_session_embedding_model is not None else None
            ),
            "external_judge_used": False,
        },
        "candidate_sets": len(candidate_sets),
        "candidate_sets_by_stream": dict(Counter(
            str(task.get("stream_id", "missing")) for task in candidate_sets
        )),
        "node_status": dict(Counter(task["node_status"] for task in candidate_sets)),
        "node_pairs": len(edge_tasks),
        "edge_pair_source_kinds": dict(Counter(
            f"{task['earlier_node'].get('source_kind')}->{task['later_node'].get('source_kind')}"
            for task in edge_tasks
        )),
        "candidate_sets_with_historical_chain_pairs": len({
            task["candidate_set_idx"] for task in edge_tasks
            if task["later_node"].get("source_kind") == "historical"
        }),
        "edge_discovery_status": dict(Counter(
            task.get("edge_discovery_status", "not_attempted") for task in edge_tasks
        )),
        "edge_challenge_status": dict(Counter(
            task.get("edge_challenge_status", "not_attempted") for task in edge_tasks
        )),
        "edge_relation_disagreements": dict(relation_disagreements),
        "relation_verified_edges": len(relation_verified_edges),
        "edge_necessity_status": dict(Counter(
            task.get("edge_necessity_status", "not_attempted") for task in edge_tasks
        )),
        "edge_necessity_by_relation": {
            relation_kind: dict(Counter(
                task.get("edge_necessity_status", "not_attempted")
                for task in relation_verified_edges
                if task.get("edge_verdict", {}).get("relation_kind") == relation_kind
            ))
            for relation_kind in sorted({
                task.get("edge_verdict", {}).get("relation_kind")
                for task in relation_verified_edges
                if task.get("edge_verdict", {}).get("relation_kind")
            })
        },
        "verified_edges": len(verified_edges),
        "verified_relation_kinds": dict(Counter(
            task["edge_verdict"]["relation_kind"] for task in verified_edges
        )),
        "verified_edge_source_kinds": dict(Counter(
            f"{task['earlier_node'].get('source_kind')}->{task['later_node'].get('source_kind')}"
            for task in verified_edges
        )),
        "graph_build_status": dict(graph_build_status),
        "semantic_plan_duplicates_excluded": semantic_plan_duplicates,
        "proposals": len(proposals),
        "proposal_arity": dict(Counter(
            str(task["plan"]["semantic_endpoint_arity"]) for task in proposals
        )),
        "parse_status": dict(Counter(task.get("parse_status") for task in proposals)),
        "distinct_formatted": len(formatted),
        "formatted_arity": dict(Counter(
            str(task["plan"]["semantic_endpoint_arity"]) for task in formatted
        )),
        "gate_a": dict(Counter(task.get("gate_a") for task in formatted)),
        "gate_a_hidden_answer_match": {
            "strict_exact": sum(
                bool(task.get("gate_a_hidden_strict_exact")) for task in formatted
            ),
            "lenient_f1_exact": sum(
                float(task.get("gate_a_hidden_f1", 0.0)) >= 1.0 - 1e-12
                for task in formatted
            ),
            "canonical_f1_exact": sum(
                float(task.get("gate_a_hidden_canonical_f1", 0.0)) >= 1.0 - 1e-12
                for task in formatted
            ),
            "metric_exact_but_text_not_exact": sum(
                float(task.get("gate_a_hidden_f1", 0.0)) >= 1.0 - 1e-12
                and not bool(task.get("gate_a_hidden_strict_exact"))
                for task in formatted
            ),
        },
        "gate_mh_after_a": dict(Counter(
            task.get("gate_mh") for task in formatted if task.get("gate_a") == "pass"
        )),
        "gate_mh_failure_reasons_after_a": dict(Counter(
            task.get("gate_mh_reason", "missing")
            for task in formatted
            if task.get("gate_a") == "pass" and task.get("gate_mh") != "pass"
        )),
        "gate_t": dict(Counter(task.get("gate_t") for task in formatted)),
        "exact_recording_timestamp_leaks": sum(
            contains_exact_recording_timestamp(task) for task in formatted
        ),
        "approved_a_mh_t": len(accepted),
        "approval_rate_among_distinct_formatted": rate,
        "approved_arity": dict(Counter(
            str(task["plan"]["semantic_endpoint_arity"]) for task in accepted
        )),
        "approval_by_arity": acceptance_breakdown(
            lambda task: task["plan"]["semantic_endpoint_arity"]
        ),
        "approval_by_stream": acceptance_breakdown(
            lambda task: task["stream_id"]
        ),
        "approval_by_relation_question_incidence": relation_acceptance_breakdown(),
        "end_to_end_yield": {
            "distinct_formatted_per_candidate_set": (
                len(formatted) / len(candidate_sets) if candidate_sets else 0.0
            ),
            "approved_per_candidate_set": (
                len(accepted) / len(candidate_sets) if candidate_sets else 0.0
            ),
            "approved_per_semantic_plan": (
                len(accepted) / len(proposals) if proposals else 0.0
            ),
        },
        "generation_diagnostics": {
            "search": generation_diagnostics(search_results),
            "node": generation_diagnostics(node_results),
            "edge": generation_diagnostics(edge_results),
            "formatter": generation_diagnostics(formatter_results),
            "gates": generation_diagnostics(gate_results),
        },
        "acceptance_target": {
            "minimum_formatted_proposals": args.minimum_formatted_proposals,
            "minimum_approval_rate": args.minimum_approval_rate,
            "sample_size_passed": len(formatted) >= args.minimum_formatted_proposals,
            "rate_passed": rate >= args.minimum_approval_rate,
            "target_met": (
                len(formatted) >= args.minimum_formatted_proposals
                and rate >= args.minimum_approval_rate
            ),
        },
    }
    _write_records(args.output_dir / "candidate_sets.jsonl", candidate_sets)
    _write_records(args.output_dir / "edges.jsonl", edge_tasks)
    _write_records(args.output_dir / "proposals.jsonl", proposals)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if not summary["acceptance_target"]["target_met"]:
        raise RuntimeError(
            f"target not met: formatted={len(formatted)}, approved={len(accepted)}, "
            f"rate={rate:.3f}"
        )


if __name__ == "__main__":
    main()
