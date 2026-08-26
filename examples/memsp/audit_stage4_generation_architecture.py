#!/usr/bin/env python3
"""Measure Stage-4 evidence construction without training or model generation.

The audit reconstructs the selected prefix memory state from saved prefix-refresh
transactions, runs the production BM25 algorithm for every current turn, and
then calls the same pure bundle builders used by ``MemSPRayTrainer``.  It reports
structural facts only: feasibility, prompt/bundle sizes, source balance, and
quota allocation.  It deliberately does not label a retrieved pair coherent;
that semantic property requires a fresh proposer/gate inference probe.
"""

import argparse
import copy
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quarl.memsp.live_proposer import (
    allocate_stage4_qtypes,
    build_proposer_row,
    deduplicate_retrieved_memory_ids,
    exact_turn_spans,
    feasible_stage4_qtypes,
    filter_multihop_bundles_by_raw_bridge,
    frontier_multihop_bundles,
    historical_spans_from_retrieved_ids,
    filter_multihop_search_results,
    multihop_evidence_bundles,
    multihop_search_queries,
    retention_evidence_bundles,
)
from quarl.memsp.question_factory import span_has_event_time
from quarl.memsp.stage2_prompts import (
    apply_ops_locally,
    parse_ops,
    solver_view,
)
from quarl.tool.memory_server import _bm25_document_tokens, _bm25_tokenize


DEFAULT_PREFIX = Path(
    "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
    "refresh2_replicate5_r1/prefix_refresh_trajectories/step_0020.jsonl"
)
DEFAULT_SESSIONS = Path("data/streams/locomo_sessions.parquet")
DEFAULT_OUTPUT = Path(
    "outputs/analysis/stage4_generation_gate_repairs/architecture_stats.json"
)
QUOTA = {
    "single_hop": 0.25,
    "multi_hop": 0.25,
    "temporal": 0.25,
    "retention": 0.25,
}


def load_sessions(path: Path, stream_id: str) -> list[dict]:
    frame = pd.read_parquet(path)
    rows = frame[frame["stream_id"].astype(str) == stream_id]
    sessions = []
    for row in rows.sort_values("session_idx").itertuples():
        sessions.extend(json.loads(row.sessions))
    return sessions


def reconstruct_prefix_states(path: Path) -> tuple[str, list[list[dict]], list[dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no prefix-refresh rows in {path}")
    rows.sort(key=lambda row: int(row["session_index"]))
    expected = list(range(len(rows)))
    observed = [int(row["session_index"]) for row in rows]
    if observed != expected:
        raise ValueError(f"prefix session indices are not contiguous: {observed}")
    if not all(bool(row.get("selected_for_cache")) for row in rows):
        raise ValueError("audit input must contain only selected prefix trajectories")

    entries: list[dict] = []
    next_id = 0
    states = [[]]
    replay = []
    for row in rows:
        ops = parse_ops(row["response"])
        entries, next_id, stats = apply_ops_locally(
            entries,
            ops,
            budget_tokens=10**9,
            next_id_start=next_id,
        )
        expected_entries = int(row["memory_entries"])
        if stats["transaction_rejected"] or len(entries) != expected_entries:
            raise RuntimeError(
                f"prefix replay diverged at session {row['session_index']}: "
                f"replayed={len(entries)} artifact={expected_entries} stats={stats}"
            )
        states.append(copy.deepcopy(entries))
        replay.append({
            "session_index": int(row["session_index"]),
            "entries": len(entries),
            "artifact_entries": expected_entries,
            "operations": len(ops),
        })
    return str(rows[0]["stream_id"]), states, replay


def bm25_search_results(entries: list[dict], queries: list[str], topk: int) -> list[list[dict]]:
    """Mirror memory_server.search's BM25 eligibility and stable ranking."""
    if not entries:
        return [[] for _ in queries]
    ids = [str(entry["id"]) for entry in entries]
    texts = [solver_view(entry) for entry in entries]
    document_tokens = [
        _bm25_document_tokens(text, bool(entry.get("source_sessions")))
        for text, entry in zip(texts, entries)
    ]
    token_sets = [set(tokens) for tokens in document_tokens]
    bm25 = BM25Okapi(document_tokens)
    output = []
    for query in queries:
        query_tokens = _bm25_tokenize(query)
        if not query_tokens:
            output.append([])
            continue
        scores = bm25.get_scores(query_tokens)
        query_set = set(query_tokens)
        eligible = [
            index for index, tokens in enumerate(token_sets)
            if query_set.intersection(tokens)
        ]
        ranked = sorted(
            eligible,
            key=lambda index: float(scores[index]),
            reverse=True,
        )[:topk]
        output.append([
            {
                "document": {
                    "id": ids[index],
                    "fact": entries[index]["fact"],
                },
                "score": float(scores[index]),
            }
            for index in ranked
        ])
    return output


def summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": ordered[p95_index],
        "max": max(values),
    }


def audit(prefix_path: Path, sessions_path: Path, topk: int, qprop_n: int) -> dict:
    stream_id, states, replay = reconstruct_prefix_states(prefix_path)
    sessions = load_sessions(sessions_path, stream_id)
    if len(states) != len(sessions) + 1:
        raise RuntimeError(
            f"prefix states ({len(states) - 1}) and sessions ({len(sessions)}) differ"
        )

    windows = []
    new_bundle_span_counts = []
    frontier_bundle_span_counts = []
    new_bundle_prompt_words = []
    old_flat_span_counts = []
    quota_attempts = Counter()
    feasibility = Counter()
    for k, session in enumerate(sessions):
        entries = states[k]
        prefix = sessions[:k]
        new = [session]
        current = exact_turn_spans(new, "current")
        search_results = filter_multihop_search_results(
            current,
            bm25_search_results(
                entries, multihop_search_queries(current), topk
            ),
        )
        bundles = multihop_evidence_bundles(
            prefix,
            entries,
            current,
            search_results,
            per_query_memory_limit=topk,
        )
        bundles = filter_multihop_bundles_by_raw_bridge(
            bundles, backend="bm25"
        )
        frontier_bundles = frontier_multihop_bundles(bundles)
        retention = retention_evidence_bundles(prefix, new, entries)
        feasible = feasible_stage4_qtypes(
            prefix,
            new,
            entries,
            multi_hop_available=bool(bundles),
        )
        for qtype in feasible:
            feasibility[qtype] += 1
        schedule = allocate_stage4_qtypes(
            QUOTA,
            feasible,
            qprop_n,
            random.Random(k),
        )
        quota_attempts.update(schedule)

        global_ids = deduplicate_retrieved_memory_ids(search_results, limit=24)
        old_historical = historical_spans_from_retrieved_ids(
            prefix, entries, global_ids
        )
        old_flat_span_counts.append(len(current) + len(old_historical))

        for bundle in bundles:
            count = len(bundle["spans"])
            new_bundle_span_counts.append(count)
            row = build_proposer_row(
                f"{stream_id}::k{k}j1",
                stream_id,
                "multi_hop",
                bundle["spans"],
                0,
                context_spans=bundle["current_context_spans"],
            )
            new_bundle_prompt_words.append(
                len(row["prompt"][1]["content"].split())
            )
        frontier_bundle_span_counts.extend(
            len(bundle["spans"]) for bundle in frontier_bundles
        )

        temporal_spans = [span for span in current if span_has_event_time(span)]
        windows.append({
            "k": k,
            "session_id": session["session_id"],
            "memory_entries": len(entries),
            "current_turns": len(current),
            "temporal_citable_turns": len(temporal_spans),
            "retention_bundles": len(retention),
            "multi_hop_query_count": len(current),
            "multi_hop_nonempty_queries": sum(bool(hits) for hits in search_results),
            "multi_hop_bundles": len(bundles),
            "multi_hop_frontier_bundles": len(frontier_bundles),
            "multi_hop_bundle_span_counts": [len(bundle["spans"]) for bundle in bundles],
            "old_flat_multi_hop_spans": len(current) + len(old_historical),
            "feasible_qtypes": sorted(feasible),
            "allocated_attempts": dict(Counter(schedule)),
        })

    n_windows = len(windows)
    bundle_source_violations = sum(
        1
        for k, session in enumerate(sessions)
        for bundle in filter_multihop_bundles_by_raw_bridge(multihop_evidence_bundles(
            sessions[:k],
            states[k],
            exact_turn_spans([session], "current"),
            filter_multihop_search_results(
                exact_turn_spans([session], "current"),
                bm25_search_results(
                    states[k],
                    multihop_search_queries(
                        exact_turn_spans([session], "current")
                    ),
                    topk,
                ),
            ),
            per_query_memory_limit=topk,
        ), backend="bm25")
        if not any(span.get("source_kind") == "current" for span in bundle["spans"])
        or not any(span.get("source_kind") == "historical" for span in bundle["spans"])
    )
    return {
        "scope": {
            "stream_id": stream_id,
            "windows": n_windows,
            "prefix_artifact": str(prefix_path),
            "sessions_file": str(sessions_path),
            "retrieval_backend": "production_equivalent_bm25",
            "per_query_topk": topk,
            "qprop_n": qprop_n,
        },
        "prefix_replay": replay,
        "feasible_window_counts": dict(feasibility),
        "allocated_attempt_counts": dict(quota_attempts),
        "multi_hop": {
            "old_flat_pool_spans": summary(old_flat_span_counts),
            "new_query_linked_bundle_spans": summary(new_bundle_span_counts),
            "live_rank_frontier_bundle_spans": summary(
                frontier_bundle_span_counts
            ),
            "new_prompt_words": summary(new_bundle_prompt_words),
            "bundles": len(new_bundle_span_counts),
            "live_rank_frontier_bundles": len(frontier_bundle_span_counts),
            "source_balance_violations": bundle_source_violations,
            "current_only_candidate_parse_contract": "rejected_before_semantic_gates",
        },
        "coverage_target": {
            "mandatory_random_targets": 0,
            "historical_v68_v93_target_misses_removed_by_contract": 898,
        },
        "windows": windows,
        "semantic_limit": (
            "This audit does not infer whether a retrieved current/history pair has a genuine "
            "relationship; fresh proposer and gate inference is required."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--qprop-n", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.topk < 1 or args.qprop_n < 1:
        parser.error("--topk and --qprop-n must be positive")
    result = audit(args.prefix, args.sessions, args.topk, args.qprop_n)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "scope": result["scope"],
        "feasible_window_counts": result["feasible_window_counts"],
        "allocated_attempt_counts": result["allocated_attempt_counts"],
        "multi_hop": result["multi_hop"],
        "coverage_target": result["coverage_target"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
