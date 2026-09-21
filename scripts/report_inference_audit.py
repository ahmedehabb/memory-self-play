#!/usr/bin/env python3
"""Summarize a full-pipeline MemSP inference audit from durable artifacts."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(statistics.fmean(values)) if values else 0.0


def fraction(records: list[dict[str, Any]], key: str) -> float:
    return mean(bool(record.get(key)) for record in records)


def rates(counter: Counter, total: int) -> dict[str, dict[str, float | int]]:
    return {
        str(key): {"count": count, "rate": count / max(1, total)}
        for key, count in sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))
    }


def latest_artifact(directory: Path, pattern: str) -> Path | None:
    candidates = sorted(directory.glob(pattern))
    return candidates[-1] if candidates else None


def summarize_proposer(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    result: dict[str, Any] = {
        "candidates": len(records),
        "valid_rate": fraction(records, "valid"),
        "selected_for_solver_rate": fraction(records, "selected_for_solver"),
        "proposer_trainable_rate": fraction(records, "proposer_trainable"),
        "eligible_for_role_training_rate": fraction(records, "eligible_for_role_training"),
        "reject_stages": rates(
            Counter(record.get("reject_stage") or "none" for record in records),
            len(records),
        ),
        "selection_stages": rates(
            Counter(record.get("selection_stage") or "none" for record in records),
            len(records),
        ),
    }
    per_type: dict[str, Any] = {}
    for qtype in sorted({str(record.get("qtype", "unknown")) for record in records}):
        subset = [record for record in records if str(record.get("qtype", "unknown")) == qtype]
        per_type[qtype] = {
            "candidates": len(subset),
            "candidate_share": len(subset) / len(records),
            "valid_rate": fraction(subset, "valid"),
            "selected_for_solver_rate": fraction(subset, "selected_for_solver"),
            "proposer_trainable_rate": fraction(subset, "proposer_trainable"),
            "reject_stages": rates(
                Counter(record.get("reject_stage") or "none" for record in subset),
                len(subset),
            ),
        }
    result["by_qtype"] = per_type
    selected_by_dialog = Counter(
        int(record.get("dialog_idx", -1))
        for record in records if record.get("selected_for_solver")
    )
    dialog_records: dict[int, dict[str, Any]] = {}
    for record in records:
        dialog_records.setdefault(int(record.get("dialog_idx", -1)), record)
    selected_counts = [
        selected_by_dialog.get(dialog_idx, 0)
        for dialog_idx in dialog_records
    ]
    result["selected_questions_per_dialog"] = {
        "mean": mean(selected_counts),
        "min": min(selected_counts, default=0),
        "max": max(selected_counts, default=0),
        "dialogs": len(dialog_records),
    }
    all_qtypes = sorted({
        str(qtype)
        for record in dialog_records.values()
        for qtype in (record.get("infeasible_qtypes") or [])
    } | {str(record.get("qtype", "unknown")) for record in records})
    result["infeasible_dialog_rate_by_qtype"] = {
        qtype: mean(
            qtype in (record.get("infeasible_qtypes") or [])
            for record in dialog_records.values()
        )
        for qtype in all_qtypes
    }
    graph = [
        record for record in records
        if record.get("generation_architecture") == "raw_session_graph_discovery"
    ]
    if graph:
        result["graph"] = {
            "candidates": len(graph),
            "valid_rate": fraction(graph, "valid"),
            "selected_for_solver_rate": fraction(graph, "selected_for_solver"),
            "search_statuses": rates(
                Counter(record.get("multihop_search_status") or "missing" for record in graph),
                len(graph),
            ),
            "plan_statuses": rates(
                Counter(record.get("literal_plan_status") or "missing" for record in graph),
                len(graph),
            ),
            "formatter_statuses": rates(
                Counter(record.get("literal_formatter_status") or "missing" for record in graph),
                len(graph),
            ),
        }
    for gate_name, gate_key in (
        ("a", "A_grounding"), ("b", "B_uniqueness"),
        ("t", "T_absolute_answer"), ("c", "C_memory_necessity"),
        ("mh", "MH_necessity"),
    ):
        reached = [
            record.get("gates", {}).get(gate_key, {}).get("passed")
            for record in records
            if record.get("gates", {}).get(gate_key, {}).get("passed") is not None
        ]
        if reached:
            result.setdefault("gates", {})[gate_name] = {
                "reached": len(reached),
                "pass_rate_at_gate": mean(bool(value) for value in reached),
            }
    return result


def summarize_trajectories(records: list[dict[str, Any]], lo: float, hi: float) -> dict[str, Any]:
    if not records:
        return {}
    writer_rows: dict[tuple[Any, Any], dict[str, Any]] = {}
    groups: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        writer_rows.setdefault((record.get("episode_id"), record.get("writer_idx")), record)
        groups[(record.get("writer_idx"), record.get("question_idx"))].append(record)
    writers = list(writer_rows.values())
    group_means = [
        mean(float(row.get("solver_policy_reward", 0.0)) for row in rows)
        for rows in groups.values()
    ]
    result: dict[str, Any] = {
        "solver": {
            "trajectories": len(records),
            "question_groups": len(groups),
            "answer_contract_valid_rate": fraction(records, "solver_answer_contract_valid"),
            "search_evidence_valid_rate": fraction(records, "solver_search_evidence_valid"),
            "policy_reward_mean": mean(float(record.get("solver_policy_reward", 0.0)) for record in records),
            "lexical_token_f1_mean": mean(float(record.get("solver_lexical_token_f1", 0.0)) for record in records),
            "frontier_group_rate": mean(lo <= value <= hi for value in group_means),
            "frontier_groups": sum(lo <= value <= hi for value in group_means),
        },
        "writer": {
            "branches": len(writers),
            "contract_valid_rate": fraction(writers, "writer_contract_valid"),
            "parse_error_rate": mean(bool(record.get("writer_parse_error")) for record in writers),
            "invalid_ops_mean": mean(float(record.get("writer_invalid_ops", 0)) for record in writers),
            "operations_emitted_mean": mean(float(record.get("operations_emitted", 0)) for record in writers),
            "memory_budget_fraction_mean": mean(
                float(record.get("memory_tokens", 0)) / max(1.0, float(record.get("memory_budget", 0)))
                for record in writers
            ),
            "reward_mean": mean(float(record.get("writer_reward", 0.0)) for record in writers),
            "response_tokens_mean": mean(
                float(record.get("writer_response_tokens", 0)) for record in writers
            ),
        },
    }
    draft_observed = [
        record for record in writers
        if record.get("writer_initial_draft_available")
    ]
    if draft_observed:
        draft_valid = [
            record for record in draft_observed
            if record.get("writer_initial_draft_contract_valid") is True
        ]
        review_rescued = [
            record for record in draft_observed
            if record.get("writer_initial_draft_contract_valid") is False
            and record.get("writer_contract_valid")
        ]
        review_damaged = [
            record for record in draft_observed
            if record.get("writer_initial_draft_contract_valid") is True
            and not record.get("writer_contract_valid")
        ]
        result["writer"].update({
            "initial_draft_observed": len(draft_observed),
            "initial_draft_contract_valid_rate": len(draft_valid) / len(draft_observed),
            "review_rescue_rate": len(review_rescued) / len(draft_observed),
            "review_damage_rate": len(review_damaged) / len(draft_observed),
            "review_transition_counts": {
                "invalid_to_valid": len(review_rescued),
                "valid_to_invalid": len(review_damaged),
                "valid_to_valid": sum(
                    record.get("writer_initial_draft_contract_valid") is True
                    and bool(record.get("writer_contract_valid"))
                    for record in draft_observed
                ),
                "invalid_to_invalid": sum(
                    record.get("writer_initial_draft_contract_valid") is False
                    and not bool(record.get("writer_contract_valid"))
                    for record in draft_observed
                ),
            },
        })
    by_qtype: dict[str, Any] = {}
    for qtype in sorted({str(record.get("qtype", "unknown")) for record in records}):
        subset = [record for record in records if str(record.get("qtype", "unknown")) == qtype]
        by_qtype[qtype] = {
            "trajectories": len(subset),
            "policy_reward_mean": mean(float(record.get("solver_policy_reward", 0.0)) for record in subset),
            "lexical_token_f1_mean": mean(float(record.get("solver_lexical_token_f1", 0.0)) for record in subset),
            "answer_contract_valid_rate": fraction(subset, "solver_answer_contract_valid"),
        }
    result["solver"]["by_qtype"] = by_qtype
    return result


def summarize_validation(run_dir: Path) -> dict[str, Any]:
    path = latest_artifact(run_dir / "val", "step_*.jsonl")
    if path is None or path.name.endswith("_writer.jsonl"):
        paths = [candidate for candidate in sorted((run_dir / "val").glob("step_*.jsonl")) if "_writer" not in candidate.name]
        path = paths[-1] if paths else None
    records = load_jsonl(path) if path else []
    if not records:
        return {}
    result: dict[str, Any] = {
        "questions": len(records),
        "system_contract_f1": mean(float(record.get("score_system_contract", 0.0)) for record in records),
        "canonical_f1": mean(float(record.get("score_canonical", 0.0)) for record in records),
        "search_evidence_valid_rate": fraction(records, "search_evidence_valid"),
    }
    result["by_qtype"] = {
        qtype: {
            "questions": len(subset),
            "system_contract_f1": mean(float(record.get("score_system_contract", 0.0)) for record in subset),
        }
        for qtype in sorted({str(record.get("qtype", "unknown")) for record in records})
        for subset in [[record for record in records if str(record.get("qtype", "unknown")) == qtype]]
    }
    writer_path = latest_artifact(run_dir / "val", "step_*_writer.jsonl")
    writer_records = load_jsonl(writer_path) if writer_path else []
    if writer_records:
        writer_summary = {
            "windows": len(writer_records),
            "contract_valid_rate": mean(
                bool(record.get("parse_diagnostics", {}).get("contract_valid"))
                for record in writer_records
            ),
            "zero_op_rate": mean(int(record.get("operations_emitted", 0)) == 0 for record in writer_records),
            "transaction_rejected_rate": mean(
                bool(record.get("apply_stats", {}).get("transaction_rejected", 0))
                for record in writer_records
            ),
            "source_span_coverage_mean": mean(
                float(record.get("emitted_source_span_coverage", 0.0)) for record in writer_records
            ),
        }
        drafts = [
            record for record in writer_records
            if record.get("first_pass_parse_diagnostics")
        ]
        if drafts:
            writer_summary.update({
                "initial_draft_contract_valid_rate": mean(
                    bool(record["first_pass_parse_diagnostics"].get("contract_valid"))
                    for record in drafts
                ),
                "selected_response_sources": dict(Counter(
                    str(record.get("selected_response_source") or "missing")
                    for record in drafts
                )),
            })
            # Prefix refresh/validation no longer run a review pass (see
            # memsp_ray_trainer.py's 2026-09-17 removal of
            # _review_writer_trajectories from this path); every record's
            # "review_parse_diagnostics" is now unconditionally None. Only
            # report review rescue/damage stats when a record actually has
            # one, so a fully review-free run reports plainly instead of
            # crashing on None.get(...) or printing misleading 0% rates.
            reviewed = [
                record for record in drafts
                if record.get("review_parse_diagnostics")
            ]
            if reviewed:
                writer_summary.update({
                    "review_contract_valid_rate": mean(
                        bool(record["review_parse_diagnostics"].get("contract_valid"))
                        for record in reviewed
                    ),
                    "review_rescue_rate": mean(
                        not bool(record["first_pass_parse_diagnostics"].get("contract_valid"))
                        and bool(record["review_parse_diagnostics"].get("contract_valid"))
                        for record in reviewed
                    ),
                    "review_damage_rate": mean(
                        bool(record["first_pass_parse_diagnostics"].get("contract_valid"))
                        and not bool(record["review_parse_diagnostics"].get("contract_valid"))
                        for record in reviewed
                    ),
                })
        result["writer"] = writer_summary
    return result


def summarize(run_dir: Path, lo: float, hi: float) -> dict[str, Any]:
    proposer_path = latest_artifact(run_dir / "proposer_candidates", "step_*.jsonl")
    trajectory_path = latest_artifact(run_dir / "trajectories", "step_*.jsonl")
    return {
        "run_dir": str(run_dir),
        "proposer": summarize_proposer(load_jsonl(proposer_path) if proposer_path else []),
        "self_play": summarize_trajectories(
            load_jsonl(trajectory_path) if trajectory_path else [], lo, hi
        ),
        "validation": summarize_validation(run_dir),
    }


def print_rates(label: str, data: dict[str, Any]) -> None:
    if not data:
        print(f"{label}: unavailable")
        return
    values = []
    for key, value in data.items():
        if key.endswith("_rate") or key.endswith("_f1") or key.endswith("_fraction_mean"):
            values.append(f"{key}={100 * float(value):.2f}%")
        elif isinstance(value, (int, float)):
            values.append(f"{key}={value}")
    print(f"{label}: " + ", ".join(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--frontier-lo", type=float, default=0.05)
    parser.add_argument("--frontier-hi", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summaries = [summarize(path, args.frontier_lo, args.frontier_hi) for path in args.run_dirs]
    payload: Any = summaries[0] if len(summaries) == 1 else summaries
    for summary in summaries:
        print(f"\n=== {summary['run_dir']} ===")
        print_rates("proposer", summary["proposer"])
        for qtype, data in summary["proposer"].get("by_qtype", {}).items():
            print_rates(f"  proposer/{qtype}", data)
        print_rates("writer", summary["self_play"].get("writer", {}))
        print_rates("solver", summary["self_play"].get("solver", {}))
        print_rates("validation", summary["validation"])
        for qtype, data in summary["validation"].get("by_qtype", {}).items():
            print_rates(f"  validation/{qtype}", data)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nJSON -> {args.output}")
    else:
        print("\n" + rendered)


if __name__ == "__main__":
    main()
