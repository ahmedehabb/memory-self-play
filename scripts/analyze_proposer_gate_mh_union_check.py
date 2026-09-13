#!/usr/bin/env python3
"""Refine the Step 16.62/16.68 Gate-MH semantic ablation with a union check.

Step 16.68's small hand audit found the false-reject sample (current gate
rejects, privileged two-way ablation says both spans necessary) unreliable:
half of it was "neither span alone answers it", which is not proof that the
two spans TOGETHER actually support the proposed answer -- it is equally
consistent with an ungrounded/hallucinated answer. This script adds that
missing check using data already computed and already semantically judged:
`precomputed_verifier_outputs.A_grounding.solver_prediction` is the privileged
solver's answer from the exact same cited evidence, gold-direct (i.e. the
union of the spans, not an ablation), and its semantic judgment already exists
in gate_a_judgments.jsonl from Step 16.31 (same stable_id scheme). No new
model calls; this is pure re-analysis of existing judgments.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path


def stable_id(question: str, reference: str, prediction: str) -> str:
    value = json.dumps([question, reference, prediction], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def load_judgments(patterns: list[str]) -> dict[str, bool]:
    result = {}
    for pattern in patterns:
        for path in glob.glob(pattern):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("verdict") in {"correct", "incorrect"}:
                    result[row["pair_id"]] = row["verdict"] == "correct"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--judgments", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    judgments = load_judgments(args.judgments)
    rows = []
    for pattern in args.inputs:
        for path in glob.glob(pattern):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                record = json.loads(line)
                pre = record.get("precomputed_verifier_outputs") or {}
                mh = pre.get("MH_leave_one_out") or {}
                if not mh:
                    continue
                q = str(record.get("question") or "").strip()
                a = str(record.get("proposed_answer") or "").strip()

                ablation_same = []
                ablation_decisive = True
                for ablation in mh.get("ablations") or []:
                    vals = [
                        judgments[stable_id(q, a, str(p or "").strip())]
                        for p in ablation.get("solver_predictions") or []
                        if stable_id(q, a, str(p or "").strip()) in judgments
                    ]
                    if not vals:
                        ablation_decisive = False
                    else:
                        ablation_same.append(any(vals))
                neither_span_sufficient = (not any(ablation_same)) if ablation_decisive else None

                grounding = pre.get("A_grounding") or {}
                union_prediction = str(grounding.get("solver_prediction") or "").strip()
                union_id = stable_id(q, a, union_prediction) if union_prediction else None
                union_correct = judgments.get(union_id) if union_id else None

                current_pass = bool(mh.get("passed"))
                # v1 (Step 16.62/16.68): necessity only.
                semantic_pass_v1 = neither_span_sufficient
                # v2 (this script): necessity AND the union actually supports the answer.
                semantic_pass_v2 = (
                    (neither_span_sufficient and union_correct)
                    if neither_span_sufficient is not None and union_correct is not None
                    else None
                )
                rows.append({
                    "source": path, "candidate_idx": record.get("candidate_idx"), "question": q,
                    "proposed_answer": a,
                    "ablation_predictions": [ab.get("solver_prediction") for ab in mh.get("ablations") or []],
                    "union_prediction": union_prediction or None,
                    "neither_span_sufficient": neither_span_sufficient,
                    "union_correct": union_correct,
                    "current_gate_mh_passed": current_pass,
                    "semantic_gate_mh_passed_v1": semantic_pass_v1,
                    "semantic_gate_mh_passed_v2": semantic_pass_v2,
                    "selected_for_solver": record.get("selected_for_solver"),
                })

    v1_decisive = [r for r in rows if r["semantic_gate_mh_passed_v1"] is not None]
    v2_decisive = [r for r in rows if r["semantic_gate_mh_passed_v2"] is not None]
    # Rows where v1 said "necessary" (neither span alone sufficient) but the
    # union check downgrades it because the union itself doesn't support the
    # answer -- exactly the false-reject ambiguity Step 16.68 flagged.
    v1_true_v2_false = [
        r for r in v2_decisive
        if r["semantic_gate_mh_passed_v1"] is True and r["semantic_gate_mh_passed_v2"] is False
    ]

    summary = {
        "records_with_mh_ablation": len(rows),
        "v1_decisive": len(v1_decisive),
        "v2_decisive (also has a judged union prediction)": len(v2_decisive),
        "v1_agreement_with_current_gate": sum(
            r["current_gate_mh_passed"] == r["semantic_gate_mh_passed_v1"] for r in v1_decisive
        ) / len(v1_decisive) if v1_decisive else None,
        "v2_agreement_with_current_gate": sum(
            r["current_gate_mh_passed"] == r["semantic_gate_mh_passed_v2"] for r in v2_decisive
        ) / len(v2_decisive) if v2_decisive else None,
        "v1_pass_rate": sum(r["semantic_gate_mh_passed_v1"] for r in v1_decisive) / len(v1_decisive) if v1_decisive else None,
        "v2_pass_rate": sum(r["semantic_gate_mh_passed_v2"] for r in v2_decisive) / len(v2_decisive) if v2_decisive else None,
        "v1_true_v2_false_count": len(v1_true_v2_false),
        "note": (
            "v1_true_v2_false rows are exactly the Step 16.68 false-reject ambiguity resolved: "
            "v1 called them necessary (neither span alone answers), v2 additionally requires the "
            "union of both spans to actually support the answer and downgrades those that fail that."
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({
        "summary": summary,
        "v1_true_v2_false_examples": v1_true_v2_false,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
