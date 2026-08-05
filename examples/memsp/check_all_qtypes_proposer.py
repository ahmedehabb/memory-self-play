#!/usr/bin/env python3
"""Side-by-side proposer check across ALL self-play qtypes (2026-07-27).

Runs single_hop, temporal, retention, and exact-turn multi_hop
through the SAME production pipeline (evidence pool -> generation ->
gate_candidate) on the SAME set of real training windows, so their pass
rates are directly comparable, not confounded by different data. multi_hop
uses batched solver-equivalent /search retrieval; the other three use
stage4_evidence_pool, i.e. the whole session with the proposer citing the
turns it used (2026-08-05).
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd

from quarl.memsp.question_factory import Factory
from quarl.memsp.live_proposer import (
    build_proposer_row, evidence_label_map, parse_candidate_details,
    stage4_evidence_pool, gate_candidate,
)
from quarl.memsp.stage2_prompts import render_memory
from check_multi_hop_proposer import retrieve_exact_evidence

QTYPES = ("single_hop", "temporal", "retention", "multi_hop")


def load_stream_sessions(sessions_parquet):
    sdf = pd.read_parquet(sessions_parquet)
    streams = {}
    for r in sdf.sort_values("session_idx").itertuples():
        streams.setdefault(r.stream_id, []).extend(json.loads(r.sessions))
    return streams


def run_one(factory, streams, ei, entries, seed, retrieval_cfg, qtype):
    r = random.Random(hash((ei["window_id"], qtype, seed)) & 0xFFFFFFFF)
    sid = str(ei["stream_id"])
    k, j = int(ei["k"]), int(ei["j"])
    sessions = streams[sid]
    prefix, new = sessions[:k], sessions[k:k + j]
    rec = {"window_id": ei["window_id"], "qtype": qtype}

    memory_ids = []
    if qtype == "multi_hop":
        spans, memory_ids = retrieve_exact_evidence(
            retrieval_cfg["memory_url"],
            f"all-qtypes-smoke::{ei['window_id']}",
            prefix,
            new,
            entries,
            retrieval_cfg["topk"],
            retrieval_cfg["backend"],
            int(ei.get("budget_words", 4096)),
        )
        if len(spans) < 2:
            rec["stage"] = "insufficient_evidence"
            return rec
        context_spans = None
    else:
        _qt, spans, context_spans, _dist = stage4_evidence_pool(
            prefix, new, qtype, r, memory_entries=entries
        )
        if _qt != qtype:
            rec["stage"] = f"qtype_downgraded_to_{_qt}"
            return rec

    memory_text = None if qtype == "multi_hop" else render_memory(entries[:12])
    row = build_proposer_row(ei["window_id"], sid, qtype, spans, 0,
                             memory_text=memory_text, context_spans=context_spans)
    try:
        out = factory.chat(row["prompt"], temperature=0.9, max_tokens=400)
    except Exception as e:
        rec["stage"] = f"gen_error:{type(e).__name__}"
        return rec
    # Every qtype cites its own evidence now, so gating always runs on the
    # cited turns rather than on whatever pool the prompt happened to offer.
    span_by_id = {span["span_id"]: span for span in spans}
    labels = evidence_label_map(spans)
    q, a, evidence_ids = parse_candidate_details(
        out, qtype, set(span_by_id), labels, require_evidence=True
    )
    if q:
        spans = [span_by_id[span_id] for span_id in evidence_ids]
        if qtype == "multi_hop" and not any(
            span.get("source_kind") == "current" for span in spans
        ):
            q, a = None, None
    if qtype == "multi_hop":
        rec["retrieved_memory_ids"] = memory_ids
    rec["selected_evidence_ids"] = evidence_ids
    if not q:
        rec["stage"] = "parse_fail"
        return rec
    rec["question"], rec["answer"] = q, a
    verdict = gate_candidate(factory, prefix + new, sid, q, a, spans, qtype, r, skip_dedup=True)
    rec["valid"] = bool(verdict.get("valid"))
    rec["stage"] = "valid" if verdict.get("valid") else f"reject_{verdict.get('reject_stage')}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/streams/locomo_5train_conv30_41_43_44_50.parquet")
    ap.add_argument("--sessions", default="data/streams/locomo_sessions.parquet")
    ap.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL", "http://localhost:5000/v1"))
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b"))
    ap.add_argument("--memory-url", default=os.environ.get("MEMORY_SERVER_URL", "http://localhost:8100"))
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--backend", choices=("bm25", "dense", "hybrid"), default="bm25")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--output", default="outputs/all_qtypes_proposer_check.jsonl")
    args = ap.parse_args()

    retrieval_cfg = {
        "memory_url": args.memory_url,
        "topk": args.topk,
        "backend": args.backend,
    }
    factory = Factory(base_url=args.base_url, model=args.model, n_votes=3, distractors=4)
    streams = load_stream_sessions(args.sessions)

    df = pd.read_parquet(args.train)
    rows = []
    for _, r in df.iterrows():
        ei = r["extra_info"]
        if isinstance(ei, str):
            ei = json.loads(ei)
        mk = ei.get("mk_entries")
        entries = json.loads(mk) if isinstance(mk, str) else (mk or [])
        k = int(ei.get("k", 0))
        if k >= 1 and entries and str(ei["stream_id"]) in streams:
            rows.append((ei, entries))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.samples]

    tasks = [(ei, entries, qtype) for ei, entries in rows for qtype in QTYPES]

    def worker(item):
        ei, entries, qtype = item
        return run_one(factory, streams, ei, entries, args.seed, retrieval_cfg, qtype)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(worker, tasks):
            results.append(rec)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for rec in results:
            f.write(json.dumps(rec) + "\n")

    print(f"\n===== all-qtypes proposer check: {len(rows)} windows x {len(QTYPES)} qtypes =====\n")
    by_qtype = {qt: [r for r in results if r["qtype"] == qt] for qt in QTYPES}
    header = f"{'qtype':<12} {'n':>4} {'valid':>6} {'valid%':>7}   top reject stages"
    print(header)
    print("-" * len(header))
    for qt in QTYPES:
        recs = by_qtype[qt]
        n = len(recs)
        valids = sum(1 for r in recs if r.get("valid"))
        stages = Counter(r["stage"] for r in recs if not r.get("valid"))
        top = ", ".join(f"{s}={c}" for s, c in stages.most_common(5))
        print(f"{qt:<12} {n:>4} {valids:>6} {100*valids/max(1,n):>6.1f}%   {top}")

    print("\n--- full reject-stage breakdown per qtype ---")
    for qt in QTYPES:
        recs = by_qtype[qt]
        print(f"\n{qt}:")
        for stage, count in Counter(r["stage"] for r in recs).most_common():
            print(f"  {stage:<28} {count:>3}  ({100*count/len(recs):.0f}%)")

    print(f"\nfull per-window records -> {args.output}")


if __name__ == "__main__":
    main()
