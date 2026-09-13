#!/usr/bin/env python3
"""Build the writer-side judge-free discrimination test input.

Uses outputs/diag_20260905_ladder_writer_oracle_cn21/val/step_0000.jsonl,
which scores the writer-oracle rung's predictions against REAL human LoCoMo
gold answers (score_canonical) -- a clean, independent ground truth, unlike
the proposer-side test's Gate-B-derived labels.

Known-bad = writer's memory-based answer scored low against real gold
(the writer destroyed/lost the fact despite the question being grounded).
Baseline  = writer's memory-based answer scored high against real gold.

Both groups get the question's real official evidence_ids resolved to raw
text via data/raw/locomo10.json, in the same row format
probe_raw_evidence_answer_consensus.py expects. Offline only -- no GPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_raw_evidence_answer_consensus import (  # noqa: E402
    PROMPT_VERSION,
    _normalized_evidence,
    _question_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WRITER_ORACLE_PATH = REPO_ROOT / "outputs/diag_20260905_ladder_writer_oracle_cn21/val/step_0000.jsonl"
LOCOMO_PATH = REPO_ROOT / "data/raw/locomo10.json"
OUT_DIR = REPO_ROOT / "outputs/diag_20260907_judge_free_d_probe"

LOW_THRESHOLD = 0.3
HIGH_THRESHOLD = 0.8


def build_span_lookup(samples: list[dict]) -> dict[str, dict[str, dict]]:
    """conversation_id -> span_id -> {timestamp, text}."""
    lookup: dict[str, dict[str, dict]] = {}
    for sample in samples:
        sid = f"locomo_{sample['sample_id']}"
        conv = sample["conversation"]
        spans: dict[str, dict] = {}
        session_idx = 1
        while f"session_{session_idx}" in conv:
            session_key = f"session_{session_idx}"
            date_key = f"session_{session_idx}_date_time"
            timestamp = conv.get(date_key, "")
            for turn in conv[session_key]:
                dia_id = turn.get("dia_id", "")
                # "D3:17" -> "s3:17"
                if ":" in dia_id:
                    prefix, num = dia_id.split(":", 1)
                    span_id = f"s{prefix.lstrip('D')}:{num}"
                else:
                    continue
                text = turn.get("text", "")
                if turn.get("blip_caption"):
                    text = f"{text} [shared photo: {turn['blip_caption']}]"
                spans[span_id] = {"timestamp": timestamp, "text": text}
            session_idx += 1
        lookup[sid] = spans
    return lookup


def main() -> None:
    rows = [json.loads(line) for line in WRITER_ORACLE_PATH.open(encoding="utf-8")]
    samples = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    span_lookup = build_span_lookup(samples)

    def build_group(records: list[dict], role: str) -> list[dict]:
        out = []
        missing = 0
        for rec in records:
            conv = rec["conversation"]
            spans = span_lookup.get(conv, {})
            raw_spans = []
            for span_id in rec.get("evidence_ids") or []:
                span = spans.get(span_id)
                if span is None:
                    continue
                raw_spans.append({
                    "span_id": span_id,
                    "timestamp": span["timestamp"],
                    "text": span["text"],
                })
            evidence = _normalized_evidence(raw_spans)
            question = str(rec.get("question") or "").strip()
            qtype = str(rec.get("qtype") or "unspecified")
            if not evidence or not question:
                missing += 1
                continue
            out.append({
                "qtype": qtype,
                "evidence": evidence,
                "question": question,
                "question_id": _question_id(qtype, evidence, question),
                "candidate_answer": str(rec.get("prediction") or "").strip(),
                "real_gold_answer": rec.get("gold"),
                "real_score_canonical": rec.get("score_canonical"),
                "source_item_id": f"writer_oracle::{conv}::{question[:40]}",
                "item_role": role,
                "prompt_version": PROMPT_VERSION,
            })
        print(f"{role}: {len(out)} built, {missing} missing evidence", file=sys.stderr)
        return out

    low = [r for r in rows if r["score_canonical"] < LOW_THRESHOLD]
    high = [r for r in rows if r["score_canonical"] > HIGH_THRESHOLD]

    known_bad = build_group(low, "writer_semantic_loss_known_bad")
    baseline = build_group(high, "writer_semantic_preserved_baseline")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, group in [("writer_known_bad.jsonl", known_bad), ("writer_baseline.jsonl", baseline)]:
        unique = {r["question_id"]: r for r in group}
        with (OUT_DIR / name).open("w", encoding="utf-8") as handle:
            for row in sorted(unique.values(), key=lambda r: r["question_id"]):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "known_bad": len(known_bad),
        "baseline": len(baseline),
        "output_dir": str(OUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
