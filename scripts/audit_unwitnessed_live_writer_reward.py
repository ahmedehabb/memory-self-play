#!/usr/bin/env python3
"""Audit writer reward from live questions with no supporting writer witness.

For a freshly generated live question, z=0 means no contract-valid writer
alternative produced memory that the evidence-conditioned solver judged
sufficient. The proposed answer therefore has no same-step constrained
witness. Token-F1 variation against that answer can still create writer GRPO
advantages through guesses. This offline audit removes only those live
question groups and measures how writer rankings/advantages change.

Previously verified retention/replay questions are never removed here: their
answer was witnessed in an earlier step and they are a different causal case.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


def _center(values: list[float]) -> list[float]:
    center = _mean(values)
    return [value - center for value in values]


def _pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    lc, rc = _center(left), _center(right)
    denominator = math.sqrt(sum(v * v for v in lc) * sum(v * v for v in rc))
    if denominator == 0.0:
        return 1.0 if left == right else 0.0
    return sum(a * b for a, b in zip(lc, rc)) / denominator


def _valid_writer(first: dict[str, Any]) -> bool:
    components = first.get("writer_reward_components") or {}
    return (
        bool(first.get("writer_contract_valid", False))
        and components.get("reason") != "transaction_rejected_override"
    )


def _reward_from_content(first: dict[str, Any], content: float) -> float:
    components = first.get("writer_reward_components") or {}
    if not bool(first.get("writer_contract_valid", False)):
        return float(components.get("invalid_contract_penalty", -1.0))
    if components.get("reason") == "transaction_rejected_override":
        return float(components.get("transaction_rejected_penalty", -1.0))
    return (
        content
        - float(components.get("size_penalty", 0.0))
        - float(components.get("writer_quality_penalty", 0.0))
    )


def audit_rows(rows: Iterable[dict[str, Any]], *, writer_n: int = 4) -> dict[str, Any]:
    if writer_n <= 1:
        raise ValueError("writer_n must exceed one")
    candidates: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in rows:
        source = str(row.get("_source_file", "<memory>"))
        key = (source, int(row["step"]), int(row["writer_idx"]))
        candidate = candidates.setdefault(
            key, {"first": row, "questions": defaultdict(list)}
        )
        question_key = (
            int(row["question_idx"]),
            str(row.get("kind", "unknown")),
            str(row.get("qtype", "unknown")),
            str(row.get("question", "")),
            str(row.get("gold", "")),
        )
        candidate["questions"][question_key].append(row)

    groups: dict[tuple[str, int, int], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for (source, step, writer_idx), candidate in candidates.items():
        groups[(source, step, writer_idx // writer_n)].append((writer_idx, candidate))
    incomplete = [key for key, group in groups.items() if len(group) != writer_n]
    complete = {
        key: sorted(group) for key, group in groups.items() if len(group) == writer_n
    }

    live_status_counts = Counter()
    z_values = []
    ranges = defaultdict(list)
    contaminated_examples = []
    changed_groups = 0
    grounding_gated_changed_groups = 0
    no_op_groups = 0
    winner_agreement = 0
    grounding_gated_winner_agreement = 0
    sign_flips = 0
    grounding_gated_sign_flips = 0
    correlations = []
    grounding_gated_correlations = []
    advantage_l1 = []
    grounding_gated_advantage_l1 = []
    reconstruction_errors = []
    live_z_histogram = Counter()
    unwitnessed_rationale_classes = Counter()
    c0_answer_scores: list[float] = []
    c1_answer_scores: list[float] = []
    unsupported_answer_credit_mass = 0.0
    current_content_utility_mass = 0.0

    for group_key, group in complete.items():
        question_maps = [candidate["questions"] for _, candidate in group]
        key_sets = [set(mapping) for mapping in question_maps]
        if any(keys != key_sets[0] for keys in key_sets[1:]):
            raise ValueError(f"writer alternatives have misaligned questions: {group_key}")

        unwitnessed: set[tuple] = set()
        for question_key in sorted(key_sets[0]):
            _, kind, qtype, question, gold = question_key
            supports = []
            utilities = []
            predictions = []
            for _, candidate in group:
                question_rows = candidate["questions"][question_key]
                first = candidate["first"]
                support = _mean(float(row.get("judge_pass", 0.0)) for row in question_rows)
                answer = _mean(
                    float(row.get("solver_raw_answer_reward", 0.0))
                    for row in question_rows
                )
                weight = float(
                    (first.get("writer_reward_components") or {}).get(
                        "grounded_credit_weight", 0.3
                    )
                )
                if _valid_writer(first):
                    binary_support = float(support >= 0.5)
                    supports.append(binary_support)
                    if binary_support:
                        c1_answer_scores.append(answer)
                    else:
                        c0_answer_scores.append(answer)
                        unsupported_answer_credit_mass += (1.0 - weight) * answer
                    current_content_utility_mass += (
                        (1.0 - weight) * answer + weight * support
                    )
                utilities.append((1.0 - weight) * answer + weight * support)
                predictions.append([
                    str(row.get("prediction") or "") for row in question_rows
                ])
            if kind == "live":
                if not supports:
                    status = "inconclusive_no_valid_writer"
                elif any(supports):
                    status = "witnessed"
                    z = _mean(supports)
                    z_values.append(z)
                    live_z_histogram[
                        f"{int(sum(supports))}/{len(supports)}"
                    ] += 1
                else:
                    status = "unwitnessed_z0"
                    unwitnessed.add(question_key)
                    live_z_histogram[f"0/{len(supports)}"] += 1
                    rationales = [
                        str(row.get("judge_rationale") or "")
                        for _, candidate in group
                        for row in candidate["questions"][question_key]
                    ]
                    has_missing = any(
                        r.startswith("missing required provenance:") for r in rationales
                    )
                    has_empty = any(
                        r == "empty provenance-selected memory" for r in rationales
                    )
                    has_verifier_failure = any(
                        r.startswith("solver_preds=") for r in rationales
                    )
                    if has_missing:
                        unwitnessed_rationale_classes["missing_provenance"] += 1
                    if has_empty:
                        unwitnessed_rationale_classes["empty_provenance_hint"] += 1
                    if has_verifier_failure:
                        unwitnessed_rationale_classes["verifier_answer_failure"] += 1
                    active = sum([has_missing or has_empty, has_verifier_failure])
                    if active > 1:
                        unwitnessed_rationale_classes["mixed_provenance_and_verifier"] += 1
                    elif has_missing or has_empty:
                        unwitnessed_rationale_classes["provenance_only"] += 1
                    elif has_verifier_failure:
                        unwitnessed_rationale_classes["verifier_only"] += 1
                    else:
                        unwitnessed_rationale_classes["unclassified"] += 1
                live_status_counts[status] += 1
                score_range = max(utilities) - min(utilities)
                ranges[status].append(score_range)
                if status == "unwitnessed_z0" and score_range > 1e-12:
                    contaminated_examples.append({
                        "source": group_key[0],
                        "step": group_key[1],
                        "writer_group": group_key[2],
                        "qtype": qtype,
                        "question": question,
                        "gold": gold,
                        "writer_utilities": utilities,
                        "writer_predictions": predictions,
                        "utility_range": score_range,
                    })

        recorded = []
        reconstructed = []
        corrected = []
        grounding_gated = []
        any_remaining = False
        for _, candidate in group:
            first = candidate["first"]
            by_type_all: dict[str, list[float]] = defaultdict(list)
            by_type_kept: dict[str, list[float]] = defaultdict(list)
            by_type_grounding_gated: dict[str, list[float]] = defaultdict(list)
            for question_key, question_rows in candidate["questions"].items():
                _, _, qtype, _, _ = question_key
                post_answer = _mean(
                    float(row.get("solver_raw_answer_reward", 0.0))
                    for row in question_rows
                )
                post_grounding = _mean(
                    float(row.get("judge_pass", 0.0)) for row in question_rows
                )
                weight = float(
                    (first.get("writer_reward_components") or {}).get(
                        "grounded_credit_weight", 0.3
                    )
                )
                utility = (1.0 - weight) * post_answer + weight * post_grounding
                # Minimal architectural correction: preserve the current
                # utility exactly when the provenance-selected sufficiency
                # check passes, but allow no answer-overlap credit when it
                # fails.  This is c * [w + (1-w)F1], not a new threshold.
                gated_utility = post_grounding * (
                    weight + (1.0 - weight) * post_answer
                )
                by_type_all[qtype].append(utility)
                by_type_grounding_gated[qtype].append(gated_utility)
                if question_key not in unwitnessed:
                    by_type_kept[qtype].append(utility)
            content_all = _mean(_mean(values) for values in by_type_all.values())
            content_kept = _mean(_mean(values) for values in by_type_kept.values())
            content_grounding_gated = _mean(
                _mean(values) for values in by_type_grounding_gated.values()
            )
            if by_type_kept:
                any_remaining = True
            recorded.append(float(first["writer_reward"]))
            reconstructed.append(_reward_from_content(first, content_all))
            corrected.append(_reward_from_content(first, content_kept))
            grounding_gated.append(
                _reward_from_content(first, content_grounding_gated)
            )
            reconstruction_errors.append(
                abs(float(first["writer_reward"]) - reconstructed[-1])
            )

        if not any_remaining:
            no_op_groups += 1
            continue
        old_adv, new_adv = _center(recorded), _center(corrected)
        gated_adv = _center(grounding_gated)
        changed = any(abs(a - b) > 1e-12 for a, b in zip(old_adv, new_adv))
        changed_groups += int(changed)
        grounding_gated_changed_groups += int(any(
            abs(a - b) > 1e-12 for a, b in zip(old_adv, gated_adv)
        ))
        winner_agreement += recorded.index(max(recorded)) == corrected.index(max(corrected))
        grounding_gated_winner_agreement += (
            recorded.index(max(recorded)) == grounding_gated.index(max(grounding_gated))
        )
        sign_flips += sum(
            (a > 1e-12) != (b > 1e-12) for a, b in zip(old_adv, new_adv)
        )
        grounding_gated_sign_flips += sum(
            (a > 1e-12) != (b > 1e-12) for a, b in zip(old_adv, gated_adv)
        )
        correlations.append(_pearson(recorded, corrected))
        grounding_gated_correlations.append(_pearson(recorded, grounding_gated))
        advantage_l1.append(_mean(abs(a - b) for a, b in zip(old_adv, new_adv)))
        grounding_gated_advantage_l1.append(
            _mean(abs(a - b) for a, b in zip(old_adv, gated_adv))
        )

    ranked_examples = sorted(
        contaminated_examples, key=lambda row: row["utility_range"], reverse=True
    )
    comparable_groups = len(complete) - no_op_groups
    return {
        "writer_groups": len(complete),
        "writer_candidates": len(complete) * writer_n,
        "incomplete_groups": len(incomplete),
        "live_question_groups": sum(live_status_counts.values()),
        "live_status_counts": dict(live_status_counts),
        "live_z_histogram": dict(sorted(live_z_histogram.items())),
        "unwitnessed_rationale_classes_nonexclusive": dict(
            sorted(unwitnessed_rationale_classes.items())
        ),
        "valid_candidate_question_support_diagnostics": {
            "c0_count": len(c0_answer_scores),
            "c0_main_solver_f1_mean": _mean(c0_answer_scores),
            "c0_main_solver_exact_fraction": _mean(
                float(value >= 1.0 - 1e-12) for value in c0_answer_scores
            ),
            "c0_main_solver_at_least_half_fraction": _mean(
                float(value >= 0.5) for value in c0_answer_scores
            ),
            "c1_count": len(c1_answer_scores),
            "c1_main_solver_f1_mean": _mean(c1_answer_scores),
            "unsupported_answer_credit_mass": unsupported_answer_credit_mass,
            "unsupported_fraction_of_current_content_utility_mass": (
                unsupported_answer_credit_mass
                / max(1e-12, current_content_utility_mass)
            ),
        },
        "live_unwitnessed_fraction": (
            live_status_counts["unwitnessed_z0"] / sum(live_status_counts.values())
            if live_status_counts else 0.0
        ),
        "witnessed_z_mean": _mean(z_values),
        "unwitnessed_nonconstant_fraction": (
            sum(value > 1e-12 for value in ranges["unwitnessed_z0"])
            / max(1, len(ranges["unwitnessed_z0"]))
        ),
        "mean_writer_utility_range": {
            status: _mean(values) for status, values in sorted(ranges.items())
        },
        "groups_becoming_noop": no_op_groups,
        "comparable_groups": comparable_groups,
        "corrected_advantage_changed_group_fraction": (
            changed_groups / max(1, comparable_groups)
        ),
        "winner_agreement": winner_agreement / max(1, comparable_groups),
        "centered_reward_pearson_mean": _mean(correlations),
        "centered_advantage_sign_flip_fraction": (
            sign_flips / max(1, comparable_groups * writer_n)
        ),
        "mean_centered_advantage_l1_change": _mean(advantage_l1),
        "grounding_gated_changed_group_fraction": (
            grounding_gated_changed_groups / max(1, comparable_groups)
        ),
        "grounding_gated_winner_agreement": (
            grounding_gated_winner_agreement / max(1, comparable_groups)
        ),
        "grounding_gated_centered_reward_pearson_mean": _mean(
            grounding_gated_correlations
        ),
        "grounding_gated_advantage_sign_flip_fraction": (
            grounding_gated_sign_flips / max(1, comparable_groups * writer_n)
        ),
        "grounding_gated_mean_centered_advantage_l1_change": _mean(
            grounding_gated_advantage_l1
        ),
        "max_recorded_reward_reconstruction_error": max(reconstruction_errors, default=0.0),
        "top_unwitnessed_variable_examples": ranked_examples[:25],
        "interpretation": (
            "The corrected counterfactual removes only freshly generated live "
            "questions lacking any valid-writer support witness. It preserves "
            "retention/replay questions. This measures reward contamination and "
            "ranking changes on stored outcomes, not future-policy quality."
        ),
    }


def audit_files(patterns: list[str], *, writer_n: int = 4) -> dict[str, Any]:
    files = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not files:
        raise FileNotFoundError("no trajectory files matched")

    def rows():
        for filename in files:
            with open(filename, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        row["_source_file"] = filename
                        yield row

    result = audit_rows(rows(), writer_n=writer_n)
    result["files"] = files
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--writer-n", type=int, default=4)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = audit_files(args.paths, writer_n=args.writer_n)
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
