#!/usr/bin/env python3
"""Inference-only proposer acceptance check for single_hop/temporal/retention.

Builds evidence windows directly from the raw LoCoMo sessions (same window
enumeration as ``probe_multihop_graph_discovery.py``'s ``--sessions`` mode),
so it needs no prior training-run artifact. ``stage4_evidence_pool`` does not
consult a memory bank for these three qtypes -- it builds citable spans
straight from the raw prefix/new session turns -- so no writer/memory-server
bootstrap step is required either. Multi-hop is intentionally out of scope
here; use ``probe_multihop_graph_discovery.py`` for that qtype.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from quarl.memsp.live_proposer import (  # noqa: E402
    build_proposer_row,
    candidate_is_explicit_abstention,
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
    stage4_evidence_pool,
)
from examples.memsp.selfplay_gate_utils import (  # noqa: E402
    apply_gate_a,
    call_chat,
    quality_prompt,
    support_prompt,
)
from quarl.memsp.multihop_literal import _strip_leading_think as strip_leading_think  # noqa: E402

QTYPES = ("single_hop", "temporal", "retention")


def load_stream_sessions(sessions_parquet: Path) -> dict[str, list]:
    sdf = pd.read_parquet(sessions_parquet)
    streams: dict[str, list] = {}
    for row in sdf.sort_values("session_idx").itertuples():
        streams.setdefault(str(row.stream_id), []).extend(json.loads(row.sessions))
    return streams


def run_one(base_url: str, model: str, prefix: list, new: list,
            sid: str, window_id: str, qtype: str, seed: int, max_tokens: int,
            gate_max_tokens: int) -> dict:
    r = random.Random(hash((window_id, qtype, seed)) & 0xFFFFFFFF)
    rec = {"window_id": window_id, "stream_id": sid, "qtype": qtype}
    try:
        spans, context_spans, _distance = stage4_evidence_pool(
            prefix, new, qtype, r, memory_entries=None,
        )
    except ValueError as exc:
        rec["stage"] = "infeasible_evidence"
        rec["error"] = str(exc)
        return rec

    row = build_proposer_row(
        window_id, sid, qtype, spans, 0,
        context_spans=context_spans, composition_mode="evidence_driven",
    )
    # Thinking stays ON (validated to help quality); parse_candidate_details
    # requires strict bare JSON, so strip the <think> prefix before parsing
    # rather than disabling reasoning.
    gen = call_chat(
        base_url, model, row["prompt"], temperature=0.9, max_tokens=max_tokens,
        seed=r.randint(0, 2**31 - 1), timeout=180.0, enable_thinking=True,
    )
    if not gen.get("ok"):
        rec["stage"] = f"gen_error:{gen.get('error')}"
        return rec
    out = strip_leading_think(gen["raw"])

    span_by_id = {span["span_id"]: span for span in spans}
    labels = evidence_label_map(spans)
    q, a, evidence_ids = parse_candidate_details(
        out, qtype, set(span_by_id), labels, require_evidence=True,
    )
    rec["selected_evidence_ids"] = evidence_ids
    if not q:
        rec["stage"] = (
            "explicit_abstention" if candidate_is_explicit_abstention(out)
            else "parse_or_source_contract_fail"
        )
        return rec
    rec["question"], rec["answer"] = q, a
    selected = [span_by_id[span_id] for span_id in evidence_ids]

    format_violation = proposer_format_contract_violation(q, a)
    if format_violation:
        rec["stage"] = f"reject_format_{format_violation}"
        rec["valid"] = False
        return rec

    task = {"qtype": qtype, "selected_spans": selected, "question": q, "answer": a}
    quality_res = call_chat(
        base_url, model, quality_prompt(task), temperature=0.0,
        max_tokens=gate_max_tokens, seed=r.randint(0, 2**31 - 1),
        timeout=180.0, enable_thinking=True,
    )
    support_res = call_chat(
        base_url, model, support_prompt(task, selected), temperature=0.0,
        max_tokens=gate_max_tokens, seed=r.randint(0, 2**31 - 1),
        timeout=180.0, enable_thinking=True,
    )
    task["gate_a_quality"] = quality_res
    task["gate_a_support"] = support_res
    apply_gate_a(task)
    rec["gate_a"] = task.get("gate_a")
    rec["gate_a_reason"] = task.get("gate_a_reason")
    rec["valid"] = task.get("gate_a") == "pass"
    rec["stage"] = "valid" if rec["valid"] else f"reject_gate_a_{task.get('gate_a_reason')}"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default="data/streams/locomo_sessions.parquet")
    ap.add_argument("--stream-id", action="append", default=[])
    ap.add_argument("--base-url", default="http://cn09:5000/v1,http://cn09:5001/v1,"
                                           "http://cn09:5002/v1,http://cn09:5003/v1")
    ap.add_argument("--model", default="trained")
    ap.add_argument("--samples-per-stream", type=int, default=0,
                     help="0 uses every session boundary in the stream")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--generation-max-tokens", type=int, default=8192)
    ap.add_argument("--gate-max-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=20260828)
    ap.add_argument("--output", default="outputs/inference_probe_20260828/atomic_qtypes_check.jsonl")
    args = ap.parse_args()

    streams = load_stream_sessions(Path(args.sessions))
    stream_ids = args.stream_id or sorted(streams)

    windows = []
    rng = random.Random(args.seed)
    for sid in stream_ids:
        sessions = streams[sid]
        ks = list(range(1, len(sessions)))
        if args.samples_per_stream and len(ks) > args.samples_per_stream:
            ks = sorted(rng.sample(ks, args.samples_per_stream))
        for k in ks:
            windows.append({
                "stream_id": sid, "k": k,
                "window_id": f"{sid}::k{k}j1",
                "prefix": sessions[:k], "new": sessions[k:k + 1],
            })

    tasks = [(w, qtype) for w in windows for qtype in QTYPES]
    print(f"enumerated {len(windows)} windows x {len(QTYPES)} qtypes = {len(tasks)} tasks", flush=True)

    def worker(item):
        w, qtype = item
        return run_one(
            args.base_url, args.model, w["prefix"], w["new"], w["stream_id"],
            w["window_id"], qtype, args.seed, args.generation_max_tokens,
            args.gate_max_tokens,
        )

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(worker, tasks):
            results.append(rec)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for rec in results:
            f.write(json.dumps(rec, default=str) + "\n")

    print(f"\n===== atomic qtypes proposer check: {len(windows)} windows =====\n")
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
        print(f"{qt:<12} {n:>4} {valids:>6} {100 * valids / max(1, n):>6.1f}%   {top}")

    print(f"\nfull per-window records -> {out_path}")


if __name__ == "__main__":
    main()
