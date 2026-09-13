#!/usr/bin/env python3
"""Build a matched, non-flagged baseline comparison set for the judge-free
d-probe (see extract_known_bad_for_d_probe.py).

Draws selected-for-solver candidates from the SAME 20 source files as the
239 Step 16.62 Gate-B-conflict candidates, explicitly excluding those
candidate_idx values, matching the known-bad set's qtype proportions
(single_hop, multi_hop, temporal) as closely as possible. This tests
whether the known-bad set's disagreement/dispersion rate is actually
discriminative, or just the background rate for any selected candidate.

Offline extraction only -- no model call, no GPU.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_raw_evidence_answer_consensus import (  # noqa: E402
    PROMPT_VERSION,
    _normalized_evidence,
    _question_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_PATH = REPO_ROOT / "outputs/diag_20260906_proposer_semantic/gate_semantics_analysis.json"
OUTPUT_PATH = REPO_ROOT / "outputs/diag_20260907_judge_free_d_probe/baseline_non_conflict.jsonl"

TARGET_BY_QTYPE = {"single_hop": 51, "multi_hop": 55, "temporal": 74}


def main() -> None:
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    conflicts = [c for c in analysis["gate_b_conflict_candidates"] if c.get("selected_for_solver")]
    excluded = {(c["source"], c["candidate_idx"]) for c in conflicts}
    source_files = sorted({c["source"] for c in conflicts})

    by_qtype: dict[str, list[dict]] = defaultdict(list)
    for source_rel in source_files:
        source_path = REPO_ROOT / source_rel
        with source_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (source_rel, rec.get("candidate_idx"))
                if key in excluded:
                    continue
                if not rec.get("selected_for_solver"):
                    continue
                qtype = str(rec.get("qtype") or "unspecified")
                if qtype not in TARGET_BY_QTYPE:
                    continue
                evidence = _normalized_evidence(rec.get("source_spans") or [])
                question = str(rec.get("question") or "").strip()
                if not evidence or not question:
                    continue
                by_qtype[qtype].append({
                    "qtype": qtype,
                    "evidence": evidence,
                    "question": question,
                    "question_id": _question_id(qtype, evidence, question),
                    "candidate_answer": str(rec.get("proposed_answer") or "").strip(),
                    "source_item_id": f"{source_rel}::{rec['candidate_idx']}",
                    "item_role": "baseline_non_conflict_selected",
                    "prompt_version": PROMPT_VERSION,
                })

    rows = []
    for qtype, target_n in TARGET_BY_QTYPE.items():
        candidates = by_qtype.get(qtype, [])
        unique = {row["question_id"]: row for row in candidates}
        ordered = sorted(unique.values(), key=lambda r: r["question_id"])
        rows.extend(ordered[:target_n])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_qtype_count = defaultdict(int)
    for row in rows:
        by_qtype_count[row["qtype"]] += 1

    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "extracted": len(rows),
        "by_qtype": dict(by_qtype_count),
        "available_by_qtype": {k: len(v) for k, v in by_qtype.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
