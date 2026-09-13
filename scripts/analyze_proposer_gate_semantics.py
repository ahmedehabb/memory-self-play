#!/usr/bin/env python3
"""Compare stored Gate-B/Gate-MH decisions with frozen semantic answer judgments."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter, defaultdict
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


def analyze(args: argparse.Namespace) -> None:
    judgments = load_judgments(args.judgments)
    b_rows, mh_rows = [], []
    for pattern in args.inputs:
        for path in glob.glob(pattern):
            for line in open(path, encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                pre = row.get("precomputed_verifier_outputs") or {}
                q = str(row.get("question") or "").strip()
                a = str(row.get("proposed_answer") or "").strip()
                b = pre.get("B_full_corpus_consistency") or {}
                b_values = []
                for prediction in b.get("solver_predictions") or []:
                    verdict = judgments.get(stable_id(q, a, str(prediction or "").strip()))
                    if verdict is not None:
                        b_values.append(verdict)
                if b:
                    candidate_supported = b.get("candidate_verdict") == "correct"
                    b_rows.append({
                        "source": path, "candidate_idx": row.get("candidate_idx"), "qtype": row.get("qtype"),
                        "question": q, "proposed_answer": a,
                        "full_corpus_prediction": b.get("solver_prediction"),
                        "candidate_separately_supported": candidate_supported,
                        "semantic_same_answer": all(b_values) if b_values else None,
                        "semantic_conflict_needs_support_check": (
                            candidate_supported and bool(b_values) and not all(b_values)
                        ),
                        "current_gate_b_passed": (row.get("gates") or {}).get("B_uniqueness", {}).get("passed"),
                        "selected_for_solver": row.get("selected_for_solver"),
                        "proposer_trainable": row.get("proposer_trainable"),
                    })
                mh = pre.get("MH_leave_one_out") or {}
                if mh:
                    ablation_same = []
                    decisive = True
                    predictions = []
                    for ablation in mh.get("ablations") or []:
                        vals = []
                        predictions.append(ablation.get("solver_prediction"))
                        for prediction in ablation.get("solver_predictions") or []:
                            verdict = judgments.get(stable_id(q, a, str(prediction or "").strip()))
                            if verdict is not None:
                                vals.append(verdict)
                        if not vals:
                            decisive = False
                        else:
                            ablation_same.append(any(vals))
                    semantic_pass = not any(ablation_same) if decisive else None
                    current_pass = bool(mh.get("passed"))
                    mh_rows.append({
                        "source": path, "candidate_idx": row.get("candidate_idx"), "question": q,
                        "proposed_answer": a, "ablation_predictions": predictions,
                        "current_gate_mh_passed": current_pass,
                        "semantic_gate_mh_passed": semantic_pass,
                        "semantic_false_pass": current_pass and semantic_pass is False,
                        "semantic_false_reject": (not current_pass) and semantic_pass is True,
                        "selected_for_solver": row.get("selected_for_solver"),
                        "proposer_trainable": row.get("proposer_trainable"),
                    })
    b_conflicts = [r for r in b_rows if r["semantic_conflict_needs_support_check"]]
    mh_decisive = [r for r in mh_rows if r["semantic_gate_mh_passed"] is not None]
    summary = {
        "gate_b": {
            "records": len(b_rows),
            "decisive_semantic_comparisons": sum(r["semantic_same_answer"] is not None for r in b_rows),
            "candidate_supported_full_corpus_semantic_conflicts": len(b_conflicts),
            "conflict_selected_for_solver": sum(bool(r["selected_for_solver"]) for r in b_conflicts),
            "interpretation": (
                "These are counteranswer candidates, not proven counteranswers: the distinct "
                "full-corpus answer must itself pass an evidence-support check before Gate B may reject."
            ),
        },
        "gate_mh": {
            "records": len(mh_rows), "decisive": len(mh_decisive),
            "current_pass": sum(r["current_gate_mh_passed"] for r in mh_decisive),
            "semantic_pass": sum(r["semantic_gate_mh_passed"] for r in mh_decisive),
            "current_false_pass": sum(r["semantic_false_pass"] for r in mh_decisive),
            "current_false_reject": sum(r["semantic_false_reject"] for r in mh_decisive),
            "agreement": sum(
                r["current_gate_mh_passed"] == r["semantic_gate_mh_passed"] for r in mh_decisive
            ) / len(mh_decisive) if mh_decisive else None,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "summary": summary,
        "gate_b_conflict_candidates": b_conflicts,
        "gate_mh_disagreements": [r for r in mh_decisive if r["current_gate_mh_passed"] != r["semantic_gate_mh_passed"]],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--judgments", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
