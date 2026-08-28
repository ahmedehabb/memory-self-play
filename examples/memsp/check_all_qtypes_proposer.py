#!/usr/bin/env python3
"""Legacy pair-path inference smoke across Stage-4 question types.

It reconstructs real checkpoint prefix memories, builds production evidence
views, calls a model endpoint for one candidate per qtype/window, and applies
the deterministic parse/source contracts plus the Factory verifier smoke. The
Factory verdict is not the trainer's candidate-hidden typed Gate A; use the
saved raw rows for review or the full production gate probe before claiming an
end-to-end acceptance rate. In particular, this script's multi-hop branch
searches writer memory and is not the current raw-session graph architecture;
do not use it for the >=50% graph claim.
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
    build_proposer_row, candidate_is_explicit_abstention, evidence_label_map,
    parse_candidate_details, stage4_evidence_pool, gate_candidate,
)
from audit_stage4_generation_architecture import reconstruct_prefix_states
from check_multi_hop_proposer import retrieve_exact_evidence_bundles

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
        bundles, memory_ids = retrieve_exact_evidence_bundles(
            retrieval_cfg["memory_url"],
            f"all-qtypes-smoke::{ei['window_id']}",
            prefix,
            new,
            entries,
            retrieval_cfg["topk"],
            retrieval_cfg["backend"],
            int(ei.get("budget_words", 4096)),
        )
        if not bundles:
            rec["stage"] = "insufficient_evidence"
            return rec
        bundle = r.choice(bundles)
        spans = bundle["spans"]
        rec["evidence_bundle_id"] = bundle["bundle_id"]
        context_spans = None
    else:
        try:
            spans, context_spans, _dist = stage4_evidence_pool(
                prefix, new, qtype, r, memory_entries=entries
            )
        except ValueError as exc:
            rec["stage"] = "infeasible_evidence"
            rec["error"] = str(exc)
            return rec

    row = build_proposer_row(ei["window_id"], sid, qtype, spans, 0,
                             context_spans=context_spans,
                             composition_mode="evidence_driven")
    try:
        out = factory.chat(
            row["prompt"], temperature=0.9,
            max_tokens=retrieval_cfg["generation_max_tokens"],
        )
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
        if qtype == "multi_hop" and not {"current", "historical"} <= {
            span.get("source_kind") for span in spans
        }:
            q, a = None, None
    if qtype == "multi_hop":
        rec["retrieved_memory_ids"] = memory_ids
    rec["selected_evidence_ids"] = evidence_ids
    if not q:
        rec["stage"] = (
            "explicit_abstention"
            if candidate_is_explicit_abstention(out)
            else "parse_or_source_contract_fail"
        )
        return rec
    rec["question"], rec["answer"] = q, a
    verdict = gate_candidate(factory, prefix + new, sid, q, a, spans, qtype, r, skip_dedup=True)
    rec["valid"] = bool(verdict.get("valid"))
    rec["stage"] = "valid" if verdict.get("valid") else f"reject_{verdict.get('reject_stage')}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prefix",
        default=(
            "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
            "refresh2_replicate5_r1/prefix_refresh_trajectories/step_0020.jsonl"
        ),
    )
    ap.add_argument("--sessions", default="data/streams/locomo_sessions.parquet")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("SELF_PLAY_BASE_URL", "http://localhost:5000/v1"),
    )
    ap.add_argument(
        "--model", default=os.environ.get("SELF_PLAY_MODEL", "trained"),
        help="Frozen self-play checkpoint served name; external judges are out of scope.",
    )
    ap.add_argument("--memory-url", default=os.environ.get("MEMORY_SERVER_URL", "http://localhost:8100"))
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--backend", choices=("dense",), default="dense")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--generation-max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--output", default="outputs/all_qtypes_proposer_check.jsonl")
    args = ap.parse_args()

    retrieval_cfg = {
        "memory_url": args.memory_url,
        "topk": args.topk,
        "backend": args.backend,
        "generation_max_tokens": args.generation_max_tokens,
    }
    factory = Factory(base_url=args.base_url, model=args.model, n_votes=3, distractors=4)
    streams = load_stream_sessions(args.sessions)

    stream_id, states, _replay = reconstruct_prefix_states(Path(args.prefix))
    sessions = streams.get(stream_id, [])
    if len(states) != len(sessions) + 1:
        raise RuntimeError(
            f"prefix states ({len(states) - 1}) and sessions ({len(sessions)}) differ"
        )
    rows = [
        ({
            "stream_id": stream_id,
            "window_id": f"{stream_id}::k{k}j1",
            "k": k,
            "j": 1,
            "budget_words": 4096,
        }, states[k])
        for k in range(1, len(sessions))
    ]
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
