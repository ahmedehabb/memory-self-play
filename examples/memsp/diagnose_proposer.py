#!/usr/bin/env python3
"""Offline proposer/Gate-A/Gate-B diagnostic on evidence-annotated LoCoMo QA.

This deliberately runs before training.  It uses LoCoMo's human evidence IDs to
separate bad evidence construction from bad generation and bad verification:

  gold       verify official LoCoMo multi-hop question/answer pairs;
  generated  hide the official QA, generate a new question from its evidence;

Every judge response and rejection reason is saved to JSONL for manual audit.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quarl.memsp.question_factory import Factory, sample_distractors, sample_spans
from quarl.memsp.live_proposer import provenance_turn_ids
from quarl.memsp.locomo import apply_locomo_qa_repairs


def _stage4_excerpt(prefix, new, qtype, rng, memory_entries):
    """Excerpt + realized qtype for the OFFLINE factory generator.

    This diagnostic generates through `Factory.generate_details`, which prompts
    from a 3-turn excerpt. The live proposer no longer works that way -- it sees
    whole sessions and cites its own turns (`stage4_evidence_pool`) -- so this
    keeps its own excerpt sampling rather than pretending to mirror production.
    Retention still may only probe a memory-backed prefix turn, degrading to
    single_hop when the episode has none.
    """
    if qtype == "retention" and prefix:
        provenance = provenance_turn_ids(memory_entries)
        eligible = [
            session for session in prefix
            if any(
                f"{session['session_id']}:{turn}" in provenance
                for turn in range(1, len(session.get("turns", [])) + 1)
            )
        ]
        if eligible:
            return "retention", sample_spans(
                [rng.choice(eligible)], "single_hop", rng
            )
        qtype = "single_hop"
    return qtype, sample_spans(new, qtype, rng)


def sessions_from_locomo(row):
    conv = row["conversation"]
    sessions = []
    i = 1
    while f"session_{i}" in conv:
        sessions.append({
            "session_id": f"s{i}",
            "timestamp": conv.get(f"session_{i}_date_time", ""),
            "turns": conv[f"session_{i}"],
        })
        i += 1
    return sessions


def evidence_spans(sessions, evidence_ids, radius=1):
    spans = []
    for evidence_id in evidence_ids:
        session_num, turn_num = evidence_id.lstrip("D").split(":")
        si, ti = int(session_num) - 1, int(turn_num) - 1
        session = sessions[si]
        start, end = max(0, ti - radius), min(len(session["turns"]), ti + radius + 1)
        spans.append({
            "session_id": session["session_id"],
            "timestamp": session["timestamp"],
            "span_id": f"{session['session_id']}:{start}",
            "text": " | ".join(
                f"{turn['speaker']}: {turn['text']}" for turn in session["turns"][start:end]
            ),
        })
    # Several official evidence IDs can fall in the same local context.
    return list({span["span_id"]: span for span in spans}.values())


def evaluate_one(factory, item, mode, seed, generator=None):
    rng = random.Random(seed)
    sessions = sessions_from_locomo(item["row"])
    if mode == "stage4":
        k = item["k"]
        actual_qtype, spans = _stage4_excerpt(
            sessions[:k], sessions[k:k + 1], item["qtype"], rng,
            item.get("memory_entries", []),
        )
        item = dict(item, qtype=actual_qtype)
    else:
        spans = evidence_spans(sessions, item["qa"]["evidence"])
    record = {
        "sample_id": item["row"]["sample_id"],
        "mode": mode,
        "qtype": item.get("qtype", "multi_hop" if mode == "generated" else None),
        "official_question": item.get("qa", {}).get("question"),
        "official_answer": str(item.get("qa", {}).get("answer", "")),
        "official_evidence": item.get("qa", {}).get("evidence", []),
        "spans": spans,
    }
    if mode == "gold":
        q, a = item["qa"]["question"], str(item["qa"]["answer"])
    else:
        if mode == "stage4":
            generation_qtype = {
                "retention": "single_hop",
                "single_hop": "single_hop", "temporal": "temporal",
            }[item["qtype"]]
        else:
            generation_qtype = "multi_hop"
        q, a, attempts = (generator or factory).generate_details(
            spans, generation_qtype, rng
        )
        record["generation_attempts"] = attempts
    record.update(question=q, answer=a)
    if not q:
        record.update(final="generation", passed=False)
        return record
    if re.search(r"\b(?:first|second|both|provided)\s+(?:excerpt|excerpts)\b", q, re.I):
        record.update(final="gate_format", passed=False)
        return record
    if mode == "stage4" and item["qtype"] == "temporal" and re.search(
        r"\b(?:today|yesterday|tomorrow|recently|last\s+\w+|next\s+\w+|\d+\s+\w+\s+ago)\b",
        a, re.I,
    ):
        record.update(final="gate_T", passed=False)
        return record

    gate_q = factory.gate_q_details(q, a, spans, qtype=item.get("qtype"))
    record["gate_q"] = gate_q
    if not gate_q["passed"]:
        record.update(final="gate_Q", passed=False)
        return record

    distractors = sample_distractors(
        sessions, {span["span_id"] for span in spans}, rng, factory.distractors
    )
    gate_a = factory.gate_a_details(q, a, spans, distractors, rng)
    record["gate_a"] = gate_a
    if not gate_a["passed"]:
        record.update(final="gate_A", passed=False)
        return record

    if len(spans) >= 2:
        record["both_spans_necessary"] = factory.gate_mh_necessity(
            q, a, spans, distractors, rng
        )
    else:
        record["both_spans_necessary"] = False
    requires_multihop = mode == "generated"
    if requires_multihop and not record["both_spans_necessary"]:
        record.update(final="gate_MH", passed=False)
        return record

    gate_b = factory.gate_b_details(q, a, spans, sessions, rng)
    record["gate_b"] = gate_b
    if gate_b["verdict"] == "reject":
        record.update(final=f"gate_B:{gate_b['reason']}", passed=False)
        return record
    if gate_b["verdict"] == "relabeled":
        # A judge-authored correction is evidence that the proposer output was
        # wrong.  Preserve it for diagnosis, but never accept or credit it.
        record.update(final="gate_B:relabeled", passed=False)
        return record
    record.update(
        question=gate_b["question"], answer=gate_b["answer"],
        final=gate_b["verdict"], passed=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/locomo10.json")
    parser.add_argument("--cache", default="data/prefix_cache_lossless_temporal_v2",
                        help="Prefix-memory snapshots used to ground stage-4 retention probes.")
    parser.add_argument("--base-url", default="http://hkn1952:5000/v1")
    parser.add_argument("--model", default="judge")
    parser.add_argument("--generator-url", default="",
                        help="Optional proposer endpoint; gates still use --base-url.")
    parser.add_argument("--generator-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--mode", choices=("gold", "generated", "stage4"), default="generated")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--qtype",
        choices=("retention", "single_hop", "temporal", "mixed"),
        default="retention",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", default="outputs/proposer_diagnostic.jsonl")
    args = parser.parse_args()

    rows = apply_locomo_qa_repairs(json.load(open(args.data)))
    if args.mode == "stage4":
        items = []
        type_rng = random.Random(args.seed)
        for row in rows:
            n_sessions = sum(
                key.startswith("session_") and not key.endswith("date_time")
                for key in row["conversation"]
            )
            for k in range(1, n_sessions):
                qtype = args.qtype
                if qtype == "mixed":
                    qtype = type_rng.choices(
                        ["single_hop", "temporal", "retention"],
                        weights=[0.35, 0.3, 0.35],
                    )[0]
                items.append({"row": row, "k": k, "qtype": qtype})
        for item in items:
            cache_path = Path(args.cache) / f"locomo_{item['row']['sample_id']}.json"
            if cache_path.exists():
                cached = json.load(open(cache_path))
                item["memory_entries"] = cached.get("snapshots", {}).get(str(item["k"] - 1), [])
    else:
        items = [
            {"row": row, "qa": qa}
            for row in rows for qa in row["qa"]
            if qa.get("category") == 3
            and (
                len(qa.get("evidence", [])) == 2
                if args.mode == "generated" else len(qa.get("evidence", [])) >= 2
            )
        ]
    rng = random.Random(args.seed)
    rng.shuffle(items)
    items = items[:args.samples]
    factory = Factory(
        base_url=args.base_url, model=args.model, n_votes=3,
        distractors=4, necessity_samples=2, timeout=120,
    )
    generator = (
        Factory(args.generator_url, args.generator_model, n_votes=1, timeout=120)
        if args.generator_url else None
    )

    def run(index_item):
        index, item = index_item
        return evaluate_one(
            factory, item, args.mode, args.seed + index * 1009, generator=generator
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, enumerate(items)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    stages = Counter(record["final"] for record in records)
    passed = sum(record["passed"] for record in records)
    necessary = sum(record.get("both_spans_necessary", False) for record in records)
    print(json.dumps({
        "mode": args.mode, "samples": len(records), "passed": passed,
        "pass_rate": passed / max(1, len(records)),
        "both_spans_necessary": necessary,
        "both_spans_necessary_rate": necessary / max(1, len(records)),
        "final": stages, "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
