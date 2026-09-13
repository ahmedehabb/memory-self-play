#!/usr/bin/env python3
"""Populate the new hill-climb TSV from durable per-run audit JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    report = json.loads(args.audit.read_text(encoding="utf-8"))
    run_name = report["run_name"]
    with args.results.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    target = next((row for row in rows if row["run_name"] == run_name), None)
    if target is None:
        raise SystemExit(f"run {run_name!r} is absent from {args.results}")

    curves = report.get("curves", {})
    progression = {
        int(item["step"]): item.get("canonical_f1")
        for item in curves.get("validation_progression", [])
    }
    writer = report.get("self_play", {}).get("writer", {})
    proposer = report.get("proposer", {})
    solver = report.get("self_play", {}).get("solver", {})
    prefix = report.get("prefix", {})
    curve_means = curves.get("tracked_training_means", {})
    last_step = int(curves.get("last_step") or 0)
    target.update({
        "status": "completed_pending_review" if last_step >= int(target["planned_steps"]) else "partial_pending_review",
        "completed_step": str(last_step),
        "val_f1_s0": fmt(progression.get(0)),
        "val_f1_s5": fmt(progression.get(5)),
        "val_f1_s10": fmt(progression.get(10)),
        "val_f1_s15": fmt(progression.get(15)),
        "val_f1_s20": fmt(progression.get(20)),
        "val_f1_peak": fmt(curves.get("peak_validation_f1")),
        "writer_reward_mean": fmt(writer.get("reward_mean")),
        "writer_contract_valid_rate": fmt(writer.get("contract_valid_rate")),
        "writer_transaction_rejected_rate": fmt(curve_means.get("memsp/writer_transaction_rejected_rate")),
        "attr_write_failure_rate": fmt(curve_means.get("memsp/attr_write_failure_rate")),
        "qprop_reward_mean": fmt(proposer.get("reward_mean")),
        "qprop_valid_rate": fmt(proposer.get("rates", {}).get("valid")),
        "qprop_trainable_rate": fmt(proposer.get("rates", {}).get("proposer_trainable")),
        "qprop_duplicate_rate": fmt(proposer.get("exact_normalized_question_duplicate_instance_rate")),
        "solver_train_f1_mean": fmt(solver.get("policy_reward_mean")),
        "solver_answer_contract_valid_rate": fmt(solver.get("answer_contract_valid_rate")),
        "solver_wasted_search_rate": fmt(solver.get("wasted_search_trajectory_rate")),
        "prefix_promotion_rate": fmt(prefix.get("selected_for_cache_rate")),
        "prefix_coverage": fmt(prefix.get("emitted_source_span_coverage_mean")),
        "failure_owner": "pending_manual_output_review",
        "reward_hacking_verdict": "pending_manual_output_review",
        "decision": "pending_manual_output_review",
    })
    target["audit_report"] = str(args.audit.parent / "audit.md")

    args.results.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=args.results.parent, delete=False
    ) as handle:
        writer_out = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer_out.writeheader()
        writer_out.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, args.results)
    print(json.dumps({"run_name": run_name, "status": target["status"], "completed_step": last_step}))


if __name__ == "__main__":
    main()
