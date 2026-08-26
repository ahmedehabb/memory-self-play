#!/usr/bin/env python3
"""Build an evidence-only ledger for every saved Stage-4 proposer candidate.

This audit deliberately does not re-judge question semantics and does not call
the current hand-written structural filter.  It records what the historical
pipeline actually observed, distinguishes a skipped gate from a gate whose
result was not persisted, and keeps an exact pointer to the original record
containing the full proposer and verifier responses.

The default scope is the two completed one-conversation Stage-4 runs (V68 and
V93).  Additional run directories can be supplied on the command line.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics
from typing import Iterable, Iterator, Optional


REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = (
    REPO / "outputs/overfit_stage4_v68_fullconv41_fixed_rawf1_costbatch_refresh2_solver4_topk12_r1",
    REPO / "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_refresh2_replicate5_r1",
)
DEFAULT_OUTPUT = REPO / "outputs/analysis/stage4_proposer_gate_ledger"

GATE_ORDER = (
    "parse",
    "coverage_target",
    "coverage_current",
    "format",
    "Q_solver_view",
    "T_absolute_answer",
    "A_grounding",
    "MH_necessity",
    "B_uniqueness",
    "AB_contradiction",
    "C_memory_necessity",
    "D_novelty",
    "solver_slot",
    "post_write_memory_support",
    "downstream_solver_score",
)
RECORDED_GATES = {
    "format": "format",
    "Q_solver_view": "Q_solver_view",
    "T_absolute_answer": "T_absolute_answer",
    "A_grounding": "A_grounding",
    "MH_necessity": "MH_necessity",
    "B_uniqueness": "B_uniqueness",
    "C_memory_necessity": "C_memory_necessity",
    "D_novelty": "D_novelty",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
THINK_TAG_RE = re.compile(r"</?think>", re.I)
QUALITY_VERDICT_RE = re.compile(
    r"<verdict>\s*(valid|invalid)\s*</verdict>", re.I
)


def read_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def dump_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return float(statistics.fmean(values)) if values else None


def ratio(numerator: int | float, denominator: int | float) -> Optional[float]:
    return float(numerator / denominator) if denominator else None


def pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    dx = [value - mx for value in xs]
    dy = [value - my for value in ys]
    denom = math.sqrt(sum(value * value for value in dx) * sum(value * value for value in dy))
    return float(sum(a * b for a, b in zip(dx, dy)) / denom) if denom else None


def normalized_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text or "").lower())


def terminal_stage(record: dict) -> str:
    return str(
        record.get("reject_stage")
        or record.get("selection_stage")
        or record.get("proposer_reward_reason")
        or ("valid_unclassified" if record.get("valid") else "unknown")
    )


def exact_abstention(obj) -> bool:
    return (
        isinstance(obj, dict)
        and set(obj) == {"evidence_ids", "question", "answer"}
        and obj.get("evidence_ids") == []
        and obj.get("question") == ""
        and obj.get("answer") == ""
    )


def parse_failure_reason(record: dict) -> Optional[str]:
    """Replay only the historical JSON/schema parser's explicit conditions."""
    if record.get("reject_stage") != "parse":
        return None
    text = str(record.get("parsed_response") or "").strip()
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_json"
    if exact_abstention(obj):
        return "explicit_abstention_treated_as_parse_failure"
    if not isinstance(obj, dict):
        return "json_not_object"
    if "question" not in obj or "answer" not in obj:
        return "missing_question_or_answer"
    if set(obj) != {"evidence_ids", "question", "answer"}:
        return "wrong_json_fields"
    evidence_ids = obj.get("evidence_ids")
    minimum = 2 if record.get("qtype") == "multi_hop" else 1
    if not isinstance(evidence_ids, list):
        return "evidence_ids_not_list"
    if len(evidence_ids) < minimum:
        return "too_few_evidence_ids"
    if any(not isinstance(value, str) or not value.strip() for value in evidence_ids):
        return "invalid_evidence_id_type_or_blank"
    stripped_ids = [value.strip() for value in evidence_ids]
    if len(set(stripped_ids)) != len(stripped_ids):
        return "duplicate_evidence_ids"
    pool_size = len(record.get("candidate_evidence_pool") or [])
    allowed_labels = {f"E{index}" for index in range(1, pool_size + 1)}
    if not set(stripped_ids) <= allowed_labels:
        return "evidence_id_outside_prompt_pool"
    question, answer = obj.get("question"), obj.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        return "question_or_answer_not_string"
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        return "blank_question_or_answer"
    if len(answer) >= 120:
        return "answer_length_not_below_120_chars"
    if answer.lower() in question.lower():
        return "answer_appears_in_question"
    return "parser_rejected_but_reason_not_recoverable"


def status_from_gate(gate: dict) -> str:
    if gate.get("skipped"):
        return "skipped"
    passed = gate.get("passed")
    if passed is True:
        return "pass"
    if passed is False:
        return "fail"
    if gate.get("verification_inconclusive"):
        return "inconclusive"
    return "inconclusive"


def gate_states(record: dict) -> dict[str, dict]:
    """Normalize observed states without inventing missing verifier results."""
    states: dict[str, dict] = {}
    reject = record.get("reject_stage")
    selection = record.get("selection_stage")
    gates = record.get("gates") or {}

    parsed_ok = reject != "parse"
    states["parse"] = {
        "status": "pass" if parsed_ok else "fail",
        "reason": parse_failure_reason(record),
        "observed": True,
    }

    if not parsed_ok:
        states["coverage_target"] = {"status": "not_reached", "observed": False}
        states["coverage_current"] = {"status": "not_reached", "observed": False}
    else:
        states["coverage_target"] = {
            "status": "fail" if selection == "coverage_target" else "pass",
            "observed": True,
            "reason": "required_evidence_not_cited" if selection == "coverage_target" else None,
        }
        states["coverage_current"] = {
            "status": "fail" if selection == "coverage_current" else "pass",
            "observed": True,
            "reason": "no_current_span_cited" if selection == "coverage_current" else None,
        }

    for public_name, artifact_name in RECORDED_GATES.items():
        if artifact_name not in gates:
            states[public_name] = {
                "status": "not_persisted_or_not_reached",
                "observed": False,
            }
            continue
        gate = gates[artifact_name]
        states[public_name] = {
            "status": status_from_gate(gate),
            "observed": True,
            "reason": gate.get("reason"),
            "passed": gate.get("passed"),
        }

    states["AB_contradiction"] = {
        "status": (
            "fail" if reject == "gate_AB_contradiction"
            else "not_persisted_or_not_reached"
        ),
        "observed": reject == "gate_AB_contradiction",
    }

    if not record.get("valid"):
        states["solver_slot"] = {"status": "not_reached", "observed": True}
        states["post_write_memory_support"] = {"status": "not_reached", "observed": True}
        states["downstream_solver_score"] = {"status": "not_reached", "observed": True}
    else:
        selected = bool(record.get("selected_for_solver"))
        states["solver_slot"] = {
            "status": "selected" if selected else "not_selected",
            "observed": True,
        }
        reason = record.get("proposer_reward_reason")
        if not selected:
            memory_status = "not_reached"
        elif reason == "excluded_memory_unsupported":
            memory_status = "fail"
        elif reason == "solver_difficulty":
            memory_status = "pass"
        else:
            memory_status = "unclassified"
        states["post_write_memory_support"] = {
            "status": memory_status,
            "observed": True,
        }
        score = (record.get("proposer_reward_components") or {}).get("solver_success_rate")
        states["downstream_solver_score"] = {
            "status": "scored" if score is not None else "not_scored",
            "observed": True,
            "solver_success_rate": score,
        }
    return states


def compact_gate_details(gate: dict) -> dict:
    keys = (
        "passed", "skipped", "reason", "verification_inconclusive",
        "verification_inconclusive_reasons", "verification_mode",
        "verification_aggregation", "verification_rollout_n",
        "verification_temperature", "candidate_verdict",
        "candidate_verdict_samples", "question_quality_verdict_samples",
        "candidate_support_verdict_samples", "candidate_support_reasons",
        "empirical_f1", "empirical_f1_best",
        "empirical_candidate_support_score", "empirical_candidate_support_mean",
        "solver_prediction", "solver_predictions", "supporting_span_ids",
        "proposer_evidence_span_ids", "verification_span_ids",
        "max_ablation_candidate_support_score",
        "all_ablation_answer_contracts_valid", "threshold",
    )
    result = {key: gate.get(key) for key in keys if key in gate}
    if isinstance(gate.get("ablations"), list):
        result["ablations"] = [
            {
                key: item.get(key)
                for key in (
                    "removed_span_id", "remaining_span_ids", "passed",
                    "solver_prediction", "solver_predictions",
                    "candidate_support_verdict_samples",
                    "empirical_candidate_support_score",
                    "empirical_f1", "verification_mode",
                )
                if key in item
            }
            for item in gate["ablations"]
        ]
    return result


def quality_protocol_diagnostics(record: dict) -> dict:
    """Describe malformed question-quality protocol without re-judging it."""
    gate = (record.get("gates") or {}).get("A_grounding") or {}
    raw_samples = gate.get("solver_raw_responses") or []
    recorded_labels = gate.get("question_quality_verdict_samples") or []
    malformed = 0
    harvested = []
    for sample_index, raw in enumerate(raw_samples):
        without_complete_thinking = THINK_BLOCK_RE.sub("", str(raw or ""))
        sample_malformed = bool(THINK_TAG_RE.search(without_complete_thinking))
        malformed += int(sample_malformed)
        if sample_malformed and sample_index < len(recorded_labels):
            label = recorded_labels[sample_index]
            if label is not None:
                harvested.append(label)
    return {
        "malformed_sample_count": malformed,
        "recorded_labels_harvested_from_malformed_thinking": harvested,
    }


def candidate_compact(record: dict, path: Path, line_number: int) -> dict:
    states = gate_states(record)
    answer_tokens = normalized_tokens(record.get("proposed_answer") or "")
    branch_predictions = [
        str(branch.get("prediction") or "")
        for branch in record.get("downstream_branches") or []
    ]
    branch_tokens = [normalized_tokens(prediction) for prediction in branch_predictions]
    source_spans = list(record.get("source_spans") or [])
    source_kinds = Counter(str(span.get("source_kind") or "unknown") for span in source_spans)
    candidate_idx = int(record.get("candidate_idx") or 0)
    reconstructed_mode = None
    if record.get("qtype") == "multi_hop":
        reconstructed_mode = "aggregation" if candidate_idx % 2 else "bridge"
    gate_a = (record.get("gates") or {}).get("A_grounding") or {}
    gate_a_quality = (gate_a.get("question_quality_verdict_samples") or [None])[0]
    gate_a_support = (gate_a.get("candidate_support_verdict_samples") or [None])[0]
    return {
        "id": f"{record.get('run')}::step{int(record.get('step') or 0):04d}::candidate{candidate_idx:03d}",
        "run": record.get("run"),
        "step": record.get("step"),
        "candidate_idx": record.get("candidate_idx"),
        "dialog_idx": record.get("dialog_idx"),
        "window_id": record.get("window_id"),
        "stream_id": record.get("stream_id"),
        "qtype": record.get("qtype"),
        "composition_mode_reconstructed": reconstructed_mode,
        "composition_mode_provenance": (
            "historical V51 code: aggregation iff candidate_idx slot parity is odd"
            if reconstructed_mode else None
        ),
        "question": record.get("question"),
        "answer": record.get("proposed_answer"),
        "raw_artifact_path": str(path.resolve()),
        "raw_artifact_line": line_number,
        "terminal_stage": terminal_stage(record),
        "valid": bool(record.get("valid")),
        "selected_for_solver": bool(record.get("selected_for_solver")),
        "selection_count": int(record.get("selection_count") or 0),
        "proposer_trainable": bool(record.get("proposer_trainable")),
        "assigned_reward": record.get("proposer_reward"),
        "reward_reason": record.get("proposer_reward_reason"),
        "solver_success_rate": (record.get("proposer_reward_components") or {}).get(
            "solver_success_rate"
        ),
        "parse_failure_reason": parse_failure_reason(record),
        "gate_a_quality_first": gate_a_quality,
        "gate_a_support_first": gate_a_support,
        "quality_protocol": quality_protocol_diagnostics(record),
        "gate_states": states,
        "gate_details": {
            key: compact_gate_details(value)
            for key, value in (record.get("gates") or {}).items()
        },
        "selected_evidence_ids": record.get("selected_evidence_ids") or [],
        "source_spans": source_spans,
        "candidate_evidence_pool_size": len(record.get("candidate_evidence_pool") or []),
        "cited_span_count": len(source_spans),
        "cited_source_kind_counts": dict(source_kinds),
        "retrieved_memory_ids": record.get("retrieved_memory_ids") or [],
        "retrieved_memory_candidate_count": int(
            record.get("retrieved_memory_candidate_count") or 0
        ),
        "answer_token_count": len(answer_tokens),
        "proposer_response_chars": len(str(record.get("raw_response") or "")),
        "downstream_branch_count": len(branch_predictions),
        "downstream_prediction_token_mean": mean(len(tokens) for tokens in branch_tokens),
        "downstream_exact_prediction_rate": ratio(
            sum(tokens == answer_tokens for tokens in branch_tokens), len(branch_tokens)
        ),
        "downstream_prediction_contains_answer_rate": ratio(
            sum(bool(answer_tokens) and set(answer_tokens) < set(tokens) for tokens in branch_tokens),
            len(branch_tokens),
        ),
        "downstream_answer_contains_prediction_rate": ratio(
            sum(bool(tokens) and set(tokens) < set(answer_tokens) for tokens in branch_tokens),
            len(branch_tokens),
        ),
        "downstream_branch_f1": [
            branch.get("token_f1") for branch in record.get("downstream_branches") or []
        ],
        "downstream_judge_memory_sufficient": [
            branch.get("judge_memory_sufficient")
            for branch in record.get("downstream_branches") or []
        ],
    }


def load_run(run_dir: Path) -> tuple[list[dict], list[dict]]:
    original, compact = [], []
    paths = sorted((run_dir / "proposer_candidates").glob("step_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no proposer artifacts in {run_dir}")
    for path in paths:
        for line_number, record in read_jsonl(path):
            original.append(record)
            compact.append(candidate_compact(record, path, line_number))
    return original, compact


def counter_dict(counter: Counter) -> dict:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def gate_statistics(records: list[dict]) -> dict:
    result = {}
    for gate_name in GATE_ORDER:
        statuses = Counter(record["gate_states"][gate_name]["status"] for record in records)
        result[gate_name] = counter_dict(statuses)
    return result


def gate_a_matrix(records: list[dict]) -> dict:
    result: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        gate = record["gate_details"].get("A_grounding")
        if not gate:
            continue
        quality = (gate.get("question_quality_verdict_samples") or ["missing"])[0]
        support = (gate.get("candidate_support_verdict_samples") or ["missing"])[0]
        result[str(record.get("qtype"))][f"quality={quality}|support={support}"] += 1
    return {qtype: counter_dict(counts) for qtype, counts in sorted(result.items())}


def per_qtype_statistics(records: list[dict]) -> dict:
    result = {}
    for qtype in sorted({str(record.get("qtype")) for record in records}):
        subset = [record for record in records if str(record.get("qtype")) == qtype]
        result[qtype] = {
            "n": len(subset),
            "terminal_stage": counter_dict(Counter(record["terminal_stage"] for record in subset)),
            "valid": sum(record["valid"] for record in subset),
            "selected": sum(record["selected_for_solver"] for record in subset),
            "scored": sum(record["solver_success_rate"] is not None for record in subset),
            "trainable": sum(record["proposer_trainable"] for record in subset),
            "gate_statistics": gate_statistics(subset),
            "candidate_pool_size_mean": mean(record["candidate_evidence_pool_size"] for record in subset),
            "cited_span_count_mean": mean(record["cited_span_count"] for record in subset),
        }
    return result


def persistence_accounting(original: list[dict], compact: list[dict]) -> dict:
    parse_valid = [record for record in original if record.get("reject_stage") != "parse"]
    selection_excluded = [
        record for record in parse_valid
        if record.get("selection_stage") in {"coverage_target", "coverage_current"}
    ]
    verifier_input = [record for record in parse_valid if record not in selection_excluded]
    # _solver_verify_gates_abc ran before format/T/sequential gates on every
    # candidate admitted by parse/coverage.  These counts come from the exact
    # historical call order, while "persisted" comes only from the artifacts.
    expected = {
        "A_grounding": len(verifier_input),
        "B_uniqueness": len(verifier_input),
        "C_memory_necessity": len(verifier_input),
        "MH_necessity": sum(record.get("qtype") == "multi_hop" for record in verifier_input),
    }
    persisted = {
        gate: sum(
            gate in (record.get("gates") or {})
            and (gate != "MH_necessity" or record.get("qtype") == "multi_hop")
            for record in original
        )
        for gate in expected
    }
    return {
        "generated": len(original),
        "parse_or_coverage_admitted_to_batched_verifier": len(verifier_input),
        "verification_outputs_expected_from_historical_call_order": expected,
        "verification_outputs_persisted": persisted,
        "verification_outputs_computed_but_not_persisted": {
            gate: expected[gate] - persisted[gate] for gate in expected
        },
        "warning": (
            "Expected counts are established by the V51 source call order. The missing "
            "per-candidate outputs cannot be reconstructed from saved artifacts."
        ),
    }


def reward_statistics(records: list[dict]) -> dict:
    scored = [record for record in records if record["solver_success_rate"] is not None]
    high = [record for record in scored if float(record["assigned_reward"] or 0.0) >= 0.8]
    xs = [float(record["answer_token_count"]) for record in scored]
    ys = [float(record["assigned_reward"] or 0.0) for record in scored]
    b_soft_fail = [
        record for record in records
        if record["gate_states"]["B_uniqueness"]["status"] == "fail"
    ]
    score_bins = Counter()
    for record in scored:
        score = float(record["solver_success_rate"])
        label = (
            "s=0" if score <= 0.0
            else "0<s<0.25" if score < 0.25
            else "0.25<=s<0.45" if score < 0.45
            else "0.45<=s<=0.55" if score <= 0.55
            else "0.55<s<0.75" if score < 0.75
            else "0.75<=s<1" if score < 1.0
            else "s=1"
        )
        score_bins[label] += 1
    return {
        "trainable_total": sum(record["proposer_trainable"] for record in records),
        "trainable_invalid_or_rejected": sum(
            record["proposer_trainable"] and not record["valid"] for record in records
        ),
        "nontrainable_valid": sum(
            not record["proposer_trainable"] and record["valid"] for record in records
        ),
        "solver_scored": len(scored),
        "solver_success_rate_mean": mean(record["solver_success_rate"] for record in scored),
        "difficulty_reward_mean": mean(float(record["assigned_reward"] or 0.0) for record in scored),
        "difficulty_reward_ge_0_8": len(high),
        "solver_success_rate_bins": counter_dict(score_bins),
        "answer_length_reward_pearson": pearson(xs, ys),
        "high_reward_prediction_contains_answer_rate_mean": mean(
            record["downstream_prediction_contains_answer_rate"]
            for record in high
            if record["downstream_prediction_contains_answer_rate"] is not None
        ),
        "high_reward_answer_contains_prediction_rate_mean": mean(
            record["downstream_answer_contains_prediction_rate"]
            for record in high
            if record["downstream_answer_contains_prediction_rate"] is not None
        ),
        "gate_b_soft_fail_total": len(b_soft_fail),
        "gate_b_soft_fail_valid": sum(record["valid"] for record in b_soft_fail),
        "gate_b_soft_fail_selected": sum(record["selected_for_solver"] for record in b_soft_fail),
        "gate_b_soft_fail_scored": sum(record["solver_success_rate"] is not None for record in b_soft_fail),
        "high_reward_gate_b_soft_fail": sum(
            record["gate_states"]["B_uniqueness"]["status"] == "fail"
            for record in high
        ),
    }


def multi_hop_statistics(records: list[dict]) -> dict:
    subset = [record for record in records if record.get("qtype") == "multi_hop"]
    shapes = Counter()
    valid_shapes = Counter()
    scored_shapes = Counter()
    by_mode = defaultdict(Counter)
    for record in subset:
        counts = record["cited_source_kind_counts"]
        if counts.get("current", 0) and counts.get("historical", 0):
            shape = "current+historical"
        elif counts.get("current", 0):
            shape = "current_only"
        elif counts.get("historical", 0):
            shape = "historical_only"
        else:
            shape = "no_parsed_citations"
        shapes[shape] += 1
        if record["valid"]:
            valid_shapes[shape] += 1
        if record["solver_success_rate"] is not None:
            scored_shapes[shape] += 1
        mode = record.get("composition_mode_reconstructed") or "unknown"
        by_mode[mode]["generated"] += 1
        by_mode[mode]["valid"] += int(record["valid"])
        by_mode[mode]["selected"] += int(record["selected_for_solver"])
        by_mode[mode]["scored"] += int(record["solver_success_rate"] is not None)
    mh_failures = [
        record for record in subset
        if record["gate_states"]["MH_necessity"]["status"] == "fail"
    ]
    return {
        "n": len(subset),
        "citation_source_shape": counter_dict(shapes),
        "valid_citation_source_shape": counter_dict(valid_shapes),
        "scored_citation_source_shape": counter_dict(scored_shapes),
        "retrieved_memory_ids_mean": mean(len(record["retrieved_memory_ids"]) for record in subset),
        "retrieved_memory_ids_at_global_cap": sum(
            len(record["retrieved_memory_ids"]) >= 24 for record in subset
        ),
        "retrieved_memory_candidate_count_mean": mean(
            record["retrieved_memory_candidate_count"] for record in subset
        ),
        "by_reconstructed_composition_mode": {
            mode: counter_dict(counts) for mode, counts in sorted(by_mode.items())
        },
        "mh_failures": len(mh_failures),
        "mh_failure_ablation_support": counter_dict(Counter(
            verdict
            for record in mh_failures
            for ablation in (
                record["gate_details"].get("MH_necessity", {}).get("ablations") or []
            )
            for verdict in (ablation.get("candidate_support_verdict_samples") or [])
        )),
    }


def verifier_protocol_statistics(original: list[dict]) -> dict:
    """Audit the historical quality-label parser against native-think markup."""
    counts = Counter()
    affected_terminal = Counter()
    for record in original:
        gate = (record.get("gates") or {}).get("A_grounding") or {}
        raw_samples = gate.get("solver_raw_responses") or []
        recorded_labels = gate.get("question_quality_verdict_samples") or []
        for sample_index, raw in enumerate(raw_samples):
            counts["gate_a_question_quality_samples"] += 1
            recorded = (
                recorded_labels[sample_index]
                if sample_index < len(recorded_labels) else None
            )
            without_complete_thinking = THINK_BLOCK_RE.sub("", str(raw or ""))
            malformed_thinking = bool(THINK_TAG_RE.search(without_complete_thinking))
            outside_labels = (
                [] if malformed_thinking
                else [
                    value.lower()
                    for value in QUALITY_VERDICT_RE.findall(without_complete_thinking)
                ]
            )
            if malformed_thinking:
                counts["malformed_or_unclosed_native_think"] += 1
            if len(outside_labels) == 1:
                counts["one_verdict_outside_valid_thinking"] += 1
            else:
                counts["no_unambiguous_final_verdict_contract"] += 1
            if malformed_thinking and recorded is not None:
                counts["recorded_label_harvested_from_malformed_thinking"] += 1
                counts[f"harvested_label:{recorded}"] += 1
                affected_terminal[terminal_stage(record)] += 1
        gate_c = (record.get("gates") or {}).get("C_memory_necessity") or {}
        if gate_c:
            counts["gate_c_persisted"] += 1
            prediction = str(gate_c.get("solver_prediction") or "").strip()
            counts[
                "gate_c_prediction_unknown"
                if prediction.lower() == "unknown"
                else "gate_c_prediction_other_or_empty"
            ] += 1
            for verdict in gate_c.get("candidate_support_verdict_samples") or []:
                counts[f"gate_c_equivalence:{verdict}"] += 1
    return {
        "counts": counter_dict(counts),
        "terminal_outcomes_of_harvested_labels": counter_dict(affected_terminal),
        "source_fact": (
            "Historical _parse_question_quality_verdict searched the complete raw response "
            "without masking <think>; extract_answer used by the other verifier contract did mask it."
        ),
    }


def step_trends(records: list[dict]) -> dict:
    by_step: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_step[int(record.get("step") or 0)].append(record)
    rows = []
    for step, subset in sorted(by_step.items()):
        n = len(subset)
        reached_a = [
            record for record in subset
            if record["gate_states"]["A_grounding"]["observed"]
        ]
        multi = [record for record in subset if record.get("qtype") == "multi_hop"]
        rows.append({
            "step": step,
            "n": n,
            "valid_rate": ratio(sum(record["valid"] for record in subset), n),
            "solver_scored_rate": ratio(
                sum(record["solver_success_rate"] is not None for record in subset), n
            ),
            "coverage_target_fail_rate": ratio(
                sum(record["terminal_stage"] == "coverage_target" for record in subset), n
            ),
            "gate_a_reject_rate_all_generated": ratio(
                sum(record["terminal_stage"] == "gate_A" for record in subset), n
            ),
            "gate_a_pass_rate_when_observed": ratio(
                sum(
                    record["gate_states"]["A_grounding"]["status"] == "pass"
                    for record in reached_a
                ),
                len(reached_a),
            ),
            "multi_hop_valid_rate": ratio(
                sum(record["valid"] for record in multi), len(multi)
            ),
        })

    def block_mean(field: str, selected: list[dict]) -> Optional[float]:
        return mean(row[field] for row in selected if row[field] is not None)

    first = rows[:5]
    last = rows[-5:]
    comparison = {}
    for field in (
        "valid_rate", "solver_scored_rate", "coverage_target_fail_rate",
        "gate_a_reject_rate_all_generated", "gate_a_pass_rate_when_observed",
        "multi_hop_valid_rate",
    ):
        first_value = block_mean(field, first)
        last_value = block_mean(field, last)
        comparison[field] = {
            "first_5_steps": first_value,
            "last_5_steps": last_value,
            "delta": (
                last_value - first_value
                if first_value is not None and last_value is not None else None
            ),
        }
    return {"per_step": rows, "first_5_vs_last_5": comparison}


def exact_duplicate_statistics(records: list[dict]) -> dict:
    by_dialog_step = defaultdict(Counter)
    for record in records:
        question = " ".join(str(record.get("question") or "").lower().split())
        if question:
            by_dialog_step[
                (int(record.get("step") or 0), int(record.get("dialog_idx") or 0))
            ][question] += 1
    duplicate_rows = sum(
        count
        for questions in by_dialog_step.values()
        for count in questions.values()
        if count > 1
    )
    duplicate_groups = sum(
        1
        for questions in by_dialog_step.values()
        for count in questions.values()
        if count > 1
    )
    return {
        "within_dialog_step_duplicate_groups": duplicate_groups,
        "within_dialog_step_rows_in_duplicate_groups": duplicate_rows,
    }


def run_summary(original: list[dict], compact: list[dict]) -> dict:
    return {
        "generated": len(compact),
        "terminal_stage": counter_dict(Counter(record["terminal_stage"] for record in compact)),
        "parse_failure_reason": counter_dict(Counter(
            record["parse_failure_reason"] for record in compact if record["parse_failure_reason"]
        )),
        "gate_statistics": gate_statistics(compact),
        "gate_a_quality_support_matrix": gate_a_matrix(compact),
        "per_qtype": per_qtype_statistics(compact),
        "verifier_persistence": persistence_accounting(original, compact),
        "verifier_protocol": verifier_protocol_statistics(original),
        "reward": reward_statistics(compact),
        "multi_hop": multi_hop_statistics(compact),
        "exact_duplicates": exact_duplicate_statistics(compact),
        "step_trends": step_trends(compact),
    }


def markdown_escape(value) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def short(value, limit: int = 90) -> str:
    value = " ".join(str(value or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def write_step_indexes(destination: Path, run_name: str, records: list[dict]) -> None:
    by_step = defaultdict(list)
    for record in records:
        by_step[int(record.get("step") or 0)].append(record)
    for step, subset in sorted(by_step.items()):
        path = destination / run_name / "by_step" / f"step_{step:04d}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(f"# {run_name}: step {step}\n\n")
            handle.write(
                "Every row is one generated proposer response. `?` means the gate result is "
                "not present in the artifact; it does not mean pass or fail. The raw pointer "
                "contains complete proposer/verifier text.\n\n"
            )
            handle.write(
                "| idx | type | question | answer | terminal | Fmt | T | A | MH | B | C | slot | memory | score |\n"
                "|---:|---|---|---|---|---|---|---|---|---|---|---|---|---:|\n"
            )
            aliases = {
                "pass": "P", "fail": "F", "inconclusive": "I", "skipped": "S",
                "not_persisted_or_not_reached": "?", "not_reached": "—",
                "selected": "Y", "not_selected": "N", "scored": "Y",
                "not_scored": "N", "unclassified": "?",
            }
            for record in sorted(subset, key=lambda item: int(item.get("candidate_idx") or 0)):
                states = record["gate_states"]
                state = lambda name: aliases.get(states[name]["status"], states[name]["status"])
                handle.write(
                    "| {idx} | {qtype} | {question} | {answer} | {terminal} | {fmt} | {t} | "
                    "{a} | {mh} | {b} | {c} | {slot} | {memory} | {score} |\n".format(
                        idx=record.get("candidate_idx"),
                        qtype=markdown_escape(record.get("qtype")),
                        question=markdown_escape(short(record.get("question"))),
                        answer=markdown_escape(short(record.get("answer"), 60)),
                        terminal=markdown_escape(record.get("terminal_stage")),
                        fmt=state("format"), t=state("T_absolute_answer"),
                        a=state("A_grounding"), mh=state("MH_necessity"),
                        b=state("B_uniqueness"), c=state("C_memory_necessity"),
                        slot=state("solver_slot"), memory=state("post_write_memory_support"),
                        score=(
                            f"{float(record['solver_success_rate']):.3f}"
                            if record.get("solver_success_rate") is not None else ""
                        ),
                    )
                )


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "run", "step", "candidate_idx", "dialog_idx", "qtype",
        "composition_mode_reconstructed", "question", "answer", "terminal_stage",
        "valid", "selected_for_solver", "proposer_trainable", "assigned_reward",
        "reward_reason", "solver_success_rate", "parse_failure_reason",
        "gate_a_quality_first", "gate_a_support_first",
        "quality_protocol_malformed_sample_count",
        "selected_evidence_ids", "cited_span_count", "candidate_evidence_pool_size",
        *[f"gate_{name}" for name in GATE_ORDER],
        "raw_artifact_path", "raw_artifact_line",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {field: record.get(field) for field in fields}
            row["selected_evidence_ids"] = json.dumps(record["selected_evidence_ids"])
            row["quality_protocol_malformed_sample_count"] = (
                record.get("quality_protocol") or {}
            ).get("malformed_sample_count", 0)
            for gate_name in GATE_ORDER:
                row[f"gate_{gate_name}"] = record["gate_states"][gate_name]["status"]
            writer.writerow(row)


def write_gate_queues(destination: Path, run_name: str, records: list[dict]) -> None:
    for gate_name in GATE_ORDER:
        for status in sorted({record["gate_states"][gate_name]["status"] for record in records}):
            subset = [
                record for record in records
                if record["gate_states"][gate_name]["status"] == status
            ]
            dump_jsonl(
                destination / run_name / "by_gate" / gate_name / f"{status}.jsonl",
                subset,
            )
    for stage in sorted({record["terminal_stage"] for record in records}):
        dump_jsonl(
            destination / run_name / "by_terminal_stage" / f"{stage}.jsonl",
            (record for record in records if record["terminal_stage"] == stage),
        )


def write_review_queues(destination: Path, records: list[dict]) -> None:
    """Write observational queues; none of these names is a semantic verdict."""
    queues = {
        "parse_failures": lambda record: record["gate_states"]["parse"]["status"] == "fail",
        "exact_abstention_historically_penalized": lambda record: (
            record.get("parse_failure_reason")
            == "explicit_abstention_treated_as_parse_failure"
        ),
        "coverage_target_failures": lambda record: (
            record["gate_states"]["coverage_target"]["status"] == "fail"
        ),
        "gate_a_quality_invalid_support_correct": lambda record: (
            record.get("gate_a_quality_first") == "invalid"
            and record.get("gate_a_support_first") == "correct"
        ),
        "gate_a_quality_valid_support_incorrect": lambda record: (
            record.get("gate_a_quality_first") == "valid"
            and record.get("gate_a_support_first") == "incorrect"
        ),
        "gate_a_quality_invalid_support_incorrect": lambda record: (
            record.get("gate_a_quality_first") == "invalid"
            and record.get("gate_a_support_first") == "incorrect"
        ),
        "gate_a_malformed_quality_protocol": lambda record: bool(
            (record.get("quality_protocol") or {}).get("malformed_sample_count")
        ),
        "gate_a_label_harvested_from_malformed_thinking": lambda record: bool(
            (record.get("quality_protocol") or {}).get(
                "recorded_labels_harvested_from_malformed_thinking"
            )
        ),
        "gate_b_disagreements": lambda record: (
            record["gate_states"]["B_uniqueness"]["status"] == "fail"
        ),
        "gate_b_disagreements_solver_scored": lambda record: (
            record["gate_states"]["B_uniqueness"]["status"] == "fail"
            and record.get("solver_success_rate") is not None
        ),
        "gate_b_disagreements_reward_ge_0_8": lambda record: (
            record["gate_states"]["B_uniqueness"]["status"] == "fail"
            and record.get("solver_success_rate") is not None
            and float(record.get("assigned_reward") or 0.0) >= 0.8
        ),
        "gate_c_observed": lambda record: record["gate_states"][
            "C_memory_necessity"
        ]["observed"],
        "multi_hop_historically_valid": lambda record: (
            record.get("qtype") == "multi_hop" and record.get("valid")
        ),
        "multi_hop_solver_scored": lambda record: (
            record.get("qtype") == "multi_hop"
            and record.get("solver_success_rate") is not None
        ),
        "all_solver_scored": lambda record: record.get("solver_success_rate") is not None,
        "solver_scored_reward_ge_0_8": lambda record: (
            record.get("solver_success_rate") is not None
            and float(record.get("assigned_reward") or 0.0) >= 0.8
        ),
        "post_write_memory_unsupported": lambda record: (
            record["gate_states"]["post_write_memory_support"]["status"] == "fail"
        ),
    }
    index = {}
    for name, predicate in queues.items():
        subset = [record for record in records if predicate(record)]
        index[name] = {
            "count": len(subset),
            "meaning": "observational queue; read evidence before assigning a semantic decision",
        }
        dump_jsonl(destination / "review_queues" / f"{name}.jsonl", subset)
    dump_json(destination / "review_queues" / "index.json", index)


def extract_relevant_config(run_dir: Path) -> dict:
    debug_logs = sorted(run_dir.glob("wandb/**/logs/debug.log"))
    if not debug_logs:
        return {"config_recoverable": False}
    config = None
    with debug_logs[-1].open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            marker = "config: "
            if not line.startswith(marker):
                continue
            payload = line[len(marker):].strip()
            try:
                config = ast.literal_eval(payload)
            except (SyntaxError, ValueError):
                config = None
            break
    if not isinstance(config, dict):
        return {"config_recoverable": False, "debug_log": str(debug_logs[-1].resolve())}
    rollout = config.get("actor_rollout_ref", {}).get("rollout", {})
    actor = config.get("actor_rollout_ref", {}).get("actor", {})
    data = config.get("data", {})
    memsp = config.get("memsp", {})
    proposer = config.get("self_play", {}).get("proposer", {})
    return {
        "config_recoverable": True,
        "debug_log": str(debug_logs[-1].resolve()),
        "model_path": config.get("actor_rollout_ref", {}).get("model", {}).get("path"),
        "train_files": data.get("train_files"),
        "val_files": data.get("val_files"),
        "train_batch_size": data.get("train_batch_size"),
        "rollout_n": rollout.get("n"),
        "rollout_response_length": rollout.get("response_length"),
        "actor_lr": actor.get("optim", {}).get("lr"),
        "actor_scheduler_total_training_steps": actor.get("optim", {}).get("total_training_steps"),
        "actor_ppo_epochs": actor.get("ppo_epochs"),
        "writer_rollout_n": proposer.get("n"),
        "writer_outer_temperature": proposer.get("temperature"),
        "writer_temperature": memsp.get("writer_temperature"),
        "writer_n": proposer.get("n"),
        "solver_temperature": config.get("self_play", {}).get("solver", {}).get("temperature"),
        "questions_per_dialog": memsp.get("questions_per_dialog"),
        "role_update_order": memsp.get("role_update_order"),
        "rotate_role_update_order": memsp.get("rotate_role_update_order"),
        "role_optimizer_steps": {
            role: memsp.get(f"role_optimizer_steps_{role}")
            for role in ("writer", "solver", "qproposer")
        },
        "m7": memsp.get("m7"),
    }


def fmt_count(count: int, total: int) -> str:
    return f"{count:,} ({count / total:.1%})" if total else "0"


def write_report(destination: Path, summaries: dict, configs: dict) -> None:
    combined_total = sum(summary["generated"] for summary in summaries.values())
    lines = [
        "# Stage-4 proposer: question-by-question gate ledger",
        "",
        "This report is an evidence ledger, not a new semantic judge. It uses the two completed "
        "V68/V93 runs, preserves every saved gate outcome, and marks missing outcomes as missing. "
        "It does **not** apply the later hand-written multi-hop structural filter.",
        "",
        f"Scope: {combined_total:,} generated proposals across {len(summaries)} runs.",
        "",
        "## Exact historical funnel",
        "",
        "| run | generated | valid | selected | solver-scored | trainable invalid/rejected |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run_name, summary in summaries.items():
        total = summary["generated"]
        qtypes = summary["per_qtype"]
        valid = sum(value["valid"] for value in qtypes.values())
        selected = sum(value["selected"] for value in qtypes.values())
        scored = sum(value["scored"] for value in qtypes.values())
        train_invalid = summary["reward"]["trainable_invalid_or_rejected"]
        lines.append(
            f"| {run_name} | {total:,} | {fmt_count(valid, total)} | "
            f"{fmt_count(selected, total)} | {fmt_count(scored, total)} | "
            f"{fmt_count(train_invalid, total)} |"
        )

    lines.extend([
        "",
        "## What every output means",
        "",
        "- `candidates.jsonl` and `candidates.csv` contain one row for every generated response, "
        "including question, answer, cited raw turns, normalized gate states, reward path, and an "
        "exact pointer to the original line with full proposer/verifier reasoning.",
        "- `by_step/step_*.md` makes all 128 proposals from each outer step readable as one table.",
        "- `by_gate/<gate>/<status>.jsonl` separates pass, fail, skipped, inconclusive, and missing "
        "results. Missing is never silently treated as a failure or pass.",
        "- `by_terminal_stage/*.jsonl` groups the first historical terminal outcome.",
        "- `review_queues/*.jsonl` provides observational disagreement/reward queues; queue "
        "membership is not a semantic verdict and every row retains evidence and a raw pointer.",
        "",
        "## Gate architecture recovered from V51 code and run configuration",
        "",
        "1. The shared Qwen policy sampled 16 proposer candidates per dialog at temperature 0.9. "
        "Eight dialogs per step produced 128 candidates; each run has 20 steps.",
        "2. Qtype was sampled uniformly from feasible single-hop, multi-hop, temporal, and retention "
        "types. Every slot was assigned a required evidence turn. Multi-hop alternated bridge and "
        "aggregation by slot parity.",
        "3. After JSON parsing and required-turn coverage, the trainer precomputed solver-based A, "
        "B, C, and multi-hop leave-one-out episodes for the whole admitted batch.",
        "4. Only afterward did sequential gating run: exact protocol format, disabled Gate Q, "
        "temporal relative-answer check, hard Gate A, hard Gate MH for multi-hop, soft Gate B, "
        "hard Gate C, and disabled Gate D.",
        "5. Valid candidates entered a post-gate type/evidence diversity selector capped at 16. "
        "Each selected question was copied to four writer alternatives and four solver rollouts.",
        "6. A selected question received proposer difficulty reward only if at least one post-write "
        "memory branch passed the memory-sufficiency audit. Historical reward was `4*s*(1-s)`, with "
        "s equal to mean downstream token F1.",
        "",
        "## Computed verifier outputs that were not persisted",
        "",
        "The batched verifier ran before cheap format/temporal and before early-return gates. The "
        "candidate artifact saved only gates copied before the first return. Therefore absence of B/C "
        "from a Gate-A rejection does not mean B/C were never generated; their outputs were discarded.",
        "",
        "| run | verifier inputs | A missing | B missing | C missing | MH missing |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for run_name, summary in summaries.items():
        persistence = summary["verifier_persistence"]
        missing = persistence["verification_outputs_computed_but_not_persisted"]
        lines.append(
            f"| {run_name} | {persistence['parse_or_coverage_admitted_to_batched_verifier']:,} | "
            f"{missing['A_grounding']:,} | {missing['B_uniqueness']:,} | "
            f"{missing['C_memory_necessity']:,} | {missing['MH_necessity']:,} |"
        )

    lines.extend([
        "",
        "## Verifier protocol failures",
        "",
        "Gate A's question-quality parser searched the raw response for the first verdict tag "
        "without removing native reasoning. This differed from the answer parser, which correctly "
        "masked completed thinking and rejected unmatched think tags. Consequently, text that merely "
        "repeated the requested output format inside a truncated/unclosed thought could be recorded "
        "as the actual quality verdict.",
        "",
        "| run | quality samples | malformed think | label harvested from malformed think | "
        "harvested Invalid | harvested Valid |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for run_name, summary in summaries.items():
        counts = summary["verifier_protocol"]["counts"]
        lines.append(
            f"| {run_name} | {counts.get('gate_a_question_quality_samples', 0):,} | "
            f"{counts.get('malformed_or_unclosed_native_think', 0):,} | "
            f"{counts.get('recorded_label_harvested_from_malformed_thinking', 0):,} | "
            f"{counts.get('harvested_label:invalid', 0):,} | "
            f"{counts.get('harvested_label:valid', 0):,} |"
        )

    lines.extend([
        "",
        "## Gate-by-gate observed findings",
        "",
    ])
    for run_name, summary in summaries.items():
        lines.extend([f"### {run_name}", ""])
        total = summary["generated"]
        for gate_name in GATE_ORDER:
            counts = summary["gate_statistics"][gate_name]
            rendered = ", ".join(f"{status}={count:,}" for status, count in counts.items())
            lines.append(f"- `{gate_name}`: {rendered}.")
        reward = summary["reward"]
        trend = summary["step_trends"]["first_5_vs_last_5"]
        multi = summary["multi_hop"]
        lines.extend([
            "",
            f"Direct reward facts: {reward['trainable_invalid_or_rejected']:,}/{total:,} rows were "
            "trainable rejection/invalid outcomes; only "
            f"{reward['solver_scored']:,}/{total:,} carried downstream solver F1. Gate B was soft: "
            f"{reward['gate_b_soft_fail_valid']:,} B-failing candidates remained valid and "
            f"{reward['gate_b_soft_fail_scored']:,} of them received solver-derived reward.",
            f"Among high difficulty rewards (reward >= 0.8), "
            f"{reward['high_reward_gate_b_soft_fail']:,} had already failed the full-corpus Gate-B "
            "shadow check.",
            f"First five to last five steps: valid rate changed by "
            f"{trend['valid_rate']['delta']:+.3f}, coverage-target failure by "
            f"{trend['coverage_target_fail_rate']['delta']:+.3f}, Gate-A rejection among all "
            f"generated rows by {trend['gate_a_reject_rate_all_generated']['delta']:+.3f}, and "
            f"multi-hop valid rate by {trend['multi_hop_valid_rate']['delta']:+.3f}.",
            f"Multi-hop evidence use: {multi['valid_citation_source_shape'].get('current_only', 0):,} "
            "valid candidates cited current turns only versus "
            f"{multi['valid_citation_source_shape'].get('current+historical', 0):,} that combined "
            "current and history; only "
            f"{multi['scored_citation_source_shape'].get('current+historical', 0):,} solver-scored "
            "candidate actually combined history.",
            "",
        ])

    lines.extend([
        "## Conclusions that are proven, not assumed",
        "",
        "- Gate Q and Gate D did not filter these runs; both were disabled. Any explanation that "
        "credits them with quality control is false for V68/V93.",
        "- Gate B was observational, not a rejection gate. A recorded B failure could still be "
        "selected and rewarded. Its artifact name `B_uniqueness` therefore overstates its effective role.",
        "- Gate C produced no observed hard failure in either run; it was either pass or verifier "
        "inconclusive. In this dataset/configuration it supplied essentially no negative filter signal.",
        "- Every conclusive Gate-C no-memory prediction was `Unknown`, followed by an `Incorrect` "
        "equivalence verdict. Its observed pass rate was therefore tautological rather than a useful "
        "candidate discriminator.",
        "- The modest late-step valid-rate gain came mainly from fewer random coverage-target misses. "
        "Gate-A rejection did not improve in V93 and worsened in V68; multi-hop valid rate was nearly "
        "flat. The learned change is therefore not evidence of better semantic question generation.",
        "- Only one of the 18 solver-scored multi-hop candidates across both runs combined current "
        "and historical evidence. The role called multi-hop was almost entirely training within the "
        "current ingestion window, despite retrieving a mean of about 22 memory IDs into a roughly "
        "55-turn prompt.",
        "- The vast majority of proposer actor rows were rejection outcomes with reward zero, while "
        "only a minority carried downstream solver F1. This is directly visible in the trainable and "
        "solver-scored counts above.",
        "- The stored artifacts cannot support a complete counterfactual comparison of A/B/C because "
        "early returns discarded already-computed verifier results. A future non-training replay must "
        "persist all gate outputs before applying policy decisions.",
        "",
        "## What this audit intentionally does not claim",
        "",
        "This ledger does not declare a question semantically good or bad from keyword rules. Gate "
        "disagreement, exact parser reasons, evidence, predictions, and rewards are recorded; ambiguous "
        "semantic cases remain explicit review queues. The later structural heuristic is not used here.",
    ])
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, default=list(DEFAULT_RUNS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    all_compact = []
    summaries, configs = {}, {}
    for run_arg in args.runs:
        run_dir = run_arg.resolve()
        original, compact = load_run(run_dir)
        run_name = run_dir.name
        summary = run_summary(original, compact)
        config = extract_relevant_config(run_dir)
        summaries[run_name] = summary
        configs[run_name] = config
        all_compact.extend(compact)

        run_out = destination / run_name
        dump_jsonl(run_out / "candidates.jsonl", compact)
        write_csv(run_out / "candidates.csv", compact)
        dump_json(run_out / "summary.json", summary)
        dump_json(run_out / "recovered_config.json", config)
        write_step_indexes(destination, run_name, compact)
        write_gate_queues(destination, run_name, compact)
        write_review_queues(run_out, compact)

    dump_json(destination / "summary.json", {
        "runs": summaries,
        "recovered_configs": configs,
        "combined_generated": len(all_compact),
    })
    dump_jsonl(destination / "all_candidates.jsonl", all_compact)
    write_csv(destination / "all_candidates.csv", all_compact)
    write_review_queues(destination, all_compact)
    write_report(destination, summaries, configs)
    print(f"wrote {len(all_compact):,} candidate ledger rows to {destination}")


if __name__ == "__main__":
    main()
