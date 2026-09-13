#!/usr/bin/env python3
"""Build the judge-free d-collapse offline validation input.

Extracts the 239 Gate-B selected-despite-semantic-conflict candidates
(Step 16.62's already-computed disagreement set) plus their raw cited
evidence from the original stored trajectory files, in the exact row
format `scripts/probe_raw_evidence_answer_consensus.py sample` expects.

No new machinery: reuses the existing prepare-step helpers so the output
is byte-compatible with rows that script's own `prepare` subcommand would
produce. This is offline extraction only -- no model call, no GPU.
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
OUTPUT_PATH = REPO_ROOT / "outputs/diag_20260907_judge_free_d_probe/known_bad_gate_b_conflicts.jsonl"


def main() -> None:
    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    conflicts = [
        c for c in analysis["gate_b_conflict_candidates"] if c.get("selected_for_solver")
    ]

    by_source: dict[str, list[dict]] = defaultdict(list)
    for c in conflicts:
        by_source[c["source"]].append(c)

    rows = []
    missing = []
    for source_rel, wanted in by_source.items():
        source_path = REPO_ROOT / source_rel
        by_idx = {}
        with source_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                by_idx[rec.get("candidate_idx")] = rec
        for c in wanted:
            rec = by_idx.get(c["candidate_idx"])
            if rec is None:
                missing.append((source_rel, c["candidate_idx"]))
                continue
            evidence = _normalized_evidence(rec.get("source_spans") or [])
            question = str(rec.get("question") or "").strip()
            qtype = str(rec.get("qtype") or "unspecified")
            if not evidence or not question:
                missing.append((source_rel, c["candidate_idx"]))
                continue
            rows.append({
                "qtype": qtype,
                "evidence": evidence,
                "question": question,
                "question_id": _question_id(qtype, evidence, question),
                "candidate_answer": str(rec.get("proposed_answer") or "").strip(),
                "full_corpus_prediction": c.get("full_corpus_prediction"),
                "source_item_id": f"{source_rel}::{c['candidate_idx']}",
                "item_role": "gate_b_selected_despite_conflict",
                "prompt_version": PROMPT_VERSION,
            })

    # de-dup by question_id (a few conflicts may share identical evidence+question)
    unique = {row["question_id"]: row for row in rows}
    ordered = sorted(unique.values(), key=lambda r: r["question_id"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_qtype = defaultdict(int)
    for row in ordered:
        by_qtype[row["qtype"]] += 1

    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "requested": len(conflicts),
        "extracted": len(ordered),
        "missing": len(missing),
        "missing_examples": missing[:5],
        "by_qtype": dict(by_qtype),
    }, indent=2))


if __name__ == "__main__":
    main()
