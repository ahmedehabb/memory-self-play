#!/usr/bin/env python3
"""Legacy writer-memory pair-path smoke; not the raw-session graph benchmark."""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quarl.memsp.live_proposer import (
    build_proposer_row,
    candidate_is_explicit_abstention,
    deduplicate_retrieved_memory_ids,
    evidence_label_map,
    exact_turn_spans,
    filter_multihop_bundles_by_raw_bridge,
    gate_candidate,
    historical_spans_from_retrieved_ids,
    filter_multihop_search_results,
    multihop_evidence_bundles,
    multihop_search_queries,
    parse_candidate_details,
)
from quarl.memsp.question_factory import Factory


def load_stream_sessions(path):
    frame = pd.read_parquet(path)
    streams = {}
    for row in frame.sort_values("session_idx").itertuples():
        streams.setdefault(str(row.stream_id), []).extend(json.loads(row.sessions))
    return streams


def memory_call(base_url, endpoint, payload):
    response = requests.post(
        f"{base_url.rstrip('/')}/{endpoint}", json=payload, timeout=30
    )
    response.raise_for_status()
    return response.json()


def retrieve_exact_evidence(
    base_url, episode_id, prefix, new, entries, topk, backend, budget
):
    current = exact_turn_spans(new, "current")
    memory_call(base_url, "reset", {"episode_id": episode_id})
    try:
        seeded = []
        for entry in entries:
            item = {"op": "add", **entry}
            item["text"] = str(entry.get("fact", entry.get("text", "")))
            seeded.append(item)
        written = memory_call(base_url, "write", {
            "episode_id": episode_id,
            "entries": seeded,
            "budget_tokens": budget,
            "skip_near_duplicate_check": True,
        })
        if not written.get("ok"):
            raise RuntimeError(written.get("error", "memory seed failed"))
        memory_call(base_url, "commit", {"episode_id": episode_id})
        searched = memory_call(base_url, "search", {
            "episode_id": episode_id,
            "queries": multihop_search_queries(current),
            "topk": topk,
            "backend": backend,
        })
        memory_ids = deduplicate_retrieved_memory_ids(searched.get("result", []))
        historical = historical_spans_from_retrieved_ids(prefix, entries, memory_ids)
        return current + historical, memory_ids
    finally:
        memory_call(base_url, "reset", {"episode_id": episode_id})


def retrieve_exact_evidence_bundles(
    base_url, episode_id, prefix, new, entries, topk, backend, budget
):
    """Run production retrieval and preserve one result list per current turn."""
    current = exact_turn_spans(new, "current")
    memory_call(base_url, "reset", {"episode_id": episode_id})
    try:
        seeded = []
        for entry in entries:
            item = {"op": "add", **entry}
            item["text"] = str(entry.get("fact", entry.get("text", "")))
            seeded.append(item)
        written = memory_call(base_url, "write", {
            "episode_id": episode_id,
            "entries": seeded,
            "budget_tokens": budget,
            "skip_near_duplicate_check": True,
        })
        if not written.get("ok"):
            raise RuntimeError(written.get("error", "memory seed failed"))
        memory_call(base_url, "commit", {"episode_id": episode_id})
        searched = memory_call(base_url, "search", {
            "episode_id": episode_id,
            "queries": [span["text"] for span in current],
            "topk": topk,
            "backend": backend,
        })
        search_results = filter_multihop_search_results(
            current, searched.get("result", []), backend=backend
        )
        bundles = multihop_evidence_bundles(
            prefix,
            entries,
            current,
            search_results,
            per_query_memory_limit=topk,
        )
        bundles = filter_multihop_bundles_by_raw_bridge(
            bundles, backend=backend
        )
        return bundles, deduplicate_retrieved_memory_ids(search_results)
    finally:
        memory_call(base_url, "reset", {"episode_id": episode_id})


def stable_rng(window_id, seed):
    digest = hashlib.blake2b(
        f"{seed}:{window_id}".encode(), digest_size=8
    ).digest()
    return random.Random(int.from_bytes(digest, "big"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        default="data/streams/locomo_5train_conv30_41_43_44_50.parquet",
    )
    parser.add_argument("--sessions", default="data/streams/locomo_sessions.parquet")
    parser.add_argument(
        "--base-url", "--judge-url", dest="base_url",
        default=os.environ.get("SELF_PLAY_BASE_URL", "http://localhost:5000/v1"),
    )
    parser.add_argument(
        "--model", "--judge-model", dest="model",
        default=os.environ.get("SELF_PLAY_MODEL", "trained"),
        help="Frozen self-play checkpoint served name; external judges are out of scope.",
    )
    parser.add_argument(
        "--memory-url",
        default=os.environ.get("MEMORY_SERVER_URL", "http://localhost:8100"),
    )
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--backend", choices=("dense",), default="dense")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generation-max-tokens", type=int, default=6144)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--output", default="outputs/multi_hop_proposer_check.jsonl"
    )
    args = parser.parse_args()

    factory = Factory(
        base_url=args.base_url,
        model=args.model,
        n_votes=3,
        distractors=4,
    )
    streams = load_stream_sessions(args.sessions)
    rows = []
    for row in pd.read_parquet(args.train).itertuples():
        extra = row.extra_info
        if isinstance(extra, str):
            extra = json.loads(extra)
        entries = extra.get("mk_entries", [])
        entries = json.loads(entries) if isinstance(entries, str) else entries
        stream_id = str(extra["stream_id"])
        if stream_id in streams and entries:
            rows.append((extra, entries))
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.samples]

    def run_one(item):
        extra, entries = item
        stream_id = str(extra["stream_id"])
        k, j = int(extra["k"]), int(extra["j"])
        sessions = streams[stream_id]
        prefix, new = sessions[:k], sessions[k:k + j]
        window_id = str(extra["window_id"])
        episode_id = f"multihop-smoke::{window_id}"
        record = {
            "window_id": window_id,
            "stream_id": stream_id,
            "k": k,
            "j": j,
        }
        try:
            bundles, memory_ids = retrieve_exact_evidence_bundles(
                args.memory_url,
                episode_id,
                prefix,
                new,
                entries,
                args.topk,
                args.backend,
                int(extra.get("budget_words", 4096)),
            )
            record["retrieved_memory_ids"] = memory_ids
            record["available_query_linked_bundles"] = len(bundles)
            if not bundles:
                record["stage"] = "insufficient_evidence"
                return record
            bundle = stable_rng(window_id, args.seed).choice(bundles)
            evidence_pool = bundle["spans"]
            record["evidence_bundle_id"] = bundle["bundle_id"]
            record["candidate_evidence_pool"] = evidence_pool
            prompt_row = build_proposer_row(
                window_id,
                stream_id,
                "multi_hop",
                evidence_pool,
                0,
                composition_mode="evidence_driven",
                context_spans=bundle["current_context_spans"],
            )
            raw = factory.chat(
                prompt_row["prompt"], temperature=0.9,
                max_tokens=args.generation_max_tokens,
            )
            record["raw_response"] = raw
            span_by_id = {span["span_id"]: span for span in evidence_pool}
            labels = evidence_label_map(evidence_pool)
            question, answer, evidence_ids = parse_candidate_details(
                raw,
                "multi_hop",
                set(span_by_id),
                labels,
                require_evidence=True,
            )
            record["selected_evidence_ids"] = evidence_ids
            if not question:
                record["stage"] = (
                    "explicit_abstention"
                    if candidate_is_explicit_abstention(raw)
                    else "parse_fail"
                )
                return record
            selected = [span_by_id[span_id] for span_id in evidence_ids]
            if not {"current", "historical"} <= {
                span.get("source_kind") for span in selected
            }:
                record["stage"] = "cross_time_source_contract"
                return record
            record.update(
                question=question,
                answer=answer,
                source_spans=selected,
            )
            verdict = gate_candidate(
                factory,
                prefix + new,
                stream_id,
                question,
                answer,
                selected,
                "multi_hop",
                stable_rng(window_id, args.seed),
                skip_dedup=True,
            )
            record["gates"] = verdict.get("gates", {})
            record["valid"] = bool(verdict.get("valid"))
            record["stage"] = (
                "valid" if record["valid"]
                else f"reject_{verdict.get('reject_stage')}"
            )
            return record
        except Exception as exc:
            record["stage"] = f"error_{type(exc).__name__}"
            record["error"] = str(exc)
            return record

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_one, rows))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    stages = Counter(record["stage"] for record in results)
    print(f"multi-hop raw smoke: {len(results)} windows")
    for stage, count in stages.most_common():
        print(f"  {stage}: {count}")
    print(f"raw records: {output}")


if __name__ == "__main__":
    main()
