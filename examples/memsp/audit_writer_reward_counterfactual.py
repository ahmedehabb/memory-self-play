"""Replay writer reward choices from persisted MemSP trajectories.

This audit performs no model inference.  It reconstructs the post-write
utility of every saved memory and compares its within-GRPO-group ranking with
the reward that was used during training.  The important unit is a writer
candidate group, not the global reward mean: GRPO is invariant to a baseline
that is constant inside a group.

The audit deliberately refuses incomplete/misaligned groups.  It is a proof
tool for reward transformations on already generated outputs, not a proxy for
held-out memory quality; that requires fresh solver inference on a hidden
question bank.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


def _center(values: list[float]) -> list[float]:
    center = _mean(values)
    return [value - center for value in values]


def _zscore(values: list[float]) -> list[float]:
    centered = _center(values)
    scale = math.sqrt(_mean(value * value for value in centered))
    return [value / scale for value in centered] if scale > 1e-12 else [0.0] * len(values)


def _fractional_ranks(values: list[float]) -> list[float]:
    """Return tie-aware ranks in [0, 1], where larger scores rank higher."""
    if len(values) <= 1:
        return [0.0] * len(values)
    return [
        (sum(other < value for other in values) + 0.5 * sum(other == value for other in values))
        / len(values)
        for value in values
    ]


def _pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_centered, right_centered = _center(left), _center(right)
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0.0:
        return 1.0 if left == right else 0.0
    return sum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    ) / denominator


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _paired_cluster_bootstrap(
    differences: list[float], *, samples: int = 10_000, seed: int = 0
) -> dict:
    """Bootstrap complete writer groups, preserving all candidates per group."""
    if not differences:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "probability_gt_zero": 0.0}
    rng = random.Random(seed)
    count = len(differences)
    boot_means = [
        _mean(differences[rng.randrange(count)] for _ in range(count))
        for _ in range(samples)
    ]
    return {
        "mean": _mean(differences),
        "ci95": [_percentile(boot_means, 0.025), _percentile(boot_means, 0.975)],
        "probability_gt_zero": sum(value > 0.0 for value in boot_means) / samples,
    }


def _stream_cluster_id(row: dict) -> str:
    match = re.search(r"::(locomo_[^:]+)::", str(row.get("episode_id", "")))
    return match.group(1) if match else str(row.get("episode_id", "unknown"))


def _expand_paths(patterns: list[str]) -> list[str]:
    return sorted({path for pattern in patterns for path in glob.glob(pattern)})


def audit_rows(rows: Iterable[dict], *, writer_n: int = 4) -> dict:
    """Compare recorded and no-baseline rewards on complete writer groups."""
    if writer_n <= 1:
        raise ValueError("writer_n must exceed one for a ranking audit")

    # A trajectory row is one solver rollout.  Reconstruct one score per
    # writer/question before applying the production type-balanced aggregation.
    candidates: dict[tuple, dict] = {}
    for row in rows:
        source = str(row.get("_source_file", "<memory>"))
        key = (source, int(row["step"]), int(row["writer_idx"]))
        candidate = candidates.setdefault(key, {"first": row, "questions": defaultdict(list)})
        question_key = (
            int(row["question_idx"]),
            str(row.get("kind", "unknown")),
            str(row.get("qtype", "unknown")),
            str(row.get("question", "")),
            str(row.get("gold", "")),
        )
        candidate["questions"][question_key].append(row)

    reconstructed = {}
    for key, candidate in candidates.items():
        first = candidate["first"]
        components = first.get("writer_reward_components") or {}
        by_type = defaultdict(list)
        by_kind_type = defaultdict(lambda: defaultdict(list))
        for (_, kind, qtype, _, _), question_rows in candidate["questions"].items():
            post_answer = _mean(float(row.get("solver_raw_answer_reward", 0.0)) for row in question_rows)
            post_grounding = _mean(float(row.get("judge_pass", 0.0)) for row in question_rows)
            weight = float(components.get("grounded_credit_weight", 0.3))
            utility = (1.0 - weight) * post_answer + weight * post_grounding
            by_type[qtype].append(utility)
            by_kind_type[kind][qtype].append(utility)
        absolute_content = _mean(_mean(scores) for scores in by_type.values())
        utility_by_kind = {
            kind: _mean(_mean(scores) for scores in kind_types.values())
            for kind, kind_types in by_kind_type.items()
        }
        def reward_for_content(content: float) -> float:
            if not bool(first.get("writer_contract_valid", False)):
                return float(components.get("invalid_contract_penalty", -1.0))
            if components.get("reason") == "transaction_rejected_override":
                return float(components.get("transaction_rejected_penalty", -1.0))
            return (
                content
                - float(components.get("size_penalty", 0.0))
                - float(components.get("writer_quality_penalty", 0.0))
            )
        if not bool(first.get("writer_contract_valid", False)):
            absolute_reward = float(components.get("invalid_contract_penalty", -1.0))
        elif components.get("reason") == "transaction_rejected_override":
            absolute_reward = float(components.get("transaction_rejected_penalty", -1.0))
        else:
            absolute_reward = (
                absolute_content
                - float(components.get("size_penalty", 0.0))
                - float(components.get("writer_quality_penalty", 0.0))
            )
        reconstructed[key] = {
            "recorded_reward": float(first["writer_reward"]),
            "absolute_post_reward": absolute_reward,
            "absolute_post_content": absolute_content,
            "contract_valid": bool(first.get("writer_contract_valid", False)),
            "stream_cluster": _stream_cluster_id(first),
            "utility_by_kind": utility_by_kind,
            "reward_by_kind": {
                kind: reward_for_content(content)
                for kind, content in utility_by_kind.items()
            },
        }

    groups = defaultdict(list)
    for (source, step, writer_idx), candidate in reconstructed.items():
        groups[(source, step, writer_idx // writer_n)].append((writer_idx, candidate))

    incomplete = [key for key, group in groups.items() if len(group) != writer_n]
    complete = [sorted(group) for group in groups.values() if len(group) == writer_n]
    winner_agreement = 0
    sign_flips = 0
    centered_correlations = []
    maximum_centered_difference = 0.0
    replay_groups = 0
    replay_oracle_utility = []
    replay_uniform_utility = []
    replay_cluster_ids = []
    selector_results = defaultdict(lambda: {"agreement": 0, "selected": []})
    for group in complete:
        recorded = [candidate["recorded_reward"] for _, candidate in group]
        absolute = [candidate["absolute_post_reward"] for _, candidate in group]
        winner_agreement += recorded.index(max(recorded)) == absolute.index(max(absolute))
        recorded_centered, absolute_centered = _center(recorded), _center(absolute)
        sign_flips += sum(
            (left > 1e-12) != (right > 1e-12)
            for left, right in zip(recorded_centered, absolute_centered)
        )
        centered_correlations.append(_pearson(recorded, absolute))
        maximum_centered_difference = max(
            maximum_centered_difference,
            *(abs(left - right) for left, right in zip(recorded_centered, absolute_centered)),
        )
        reward_fold = [
            candidate["reward_by_kind"].get("hidden_replay_reward")
            for _, candidate in group
        ]
        evaluation_fold = [
            candidate["utility_by_kind"].get("hidden_replay_evaluation")
            for _, candidate in group
        ]
        live_rewards = [candidate["reward_by_kind"].get("live") for _, candidate in group]
        if all(value is not None for value in reward_fold + evaluation_fold + live_rewards):
            replay_groups += 1
            replay_cluster_ids.append(group[0][1]["stream_cluster"])
            oracle_winner = evaluation_fold.index(max(evaluation_fold))
            replay_oracle_utility.append(evaluation_fold[oracle_winner])
            replay_uniform_utility.extend(evaluation_fold)
            selectors = {
                "live_only": live_rewards,
                "replay_reward_fold_only": reward_fold,
                "live_replay_50_50": [
                    0.5 * live + 0.5 * replay
                    for live, replay in zip(live_rewards, reward_fold)
                ],
                "live_replay_zscore_50_50": [
                    live + replay
                    for live, replay in zip(_zscore(live_rewards), _zscore(reward_fold))
                ],
                "live_replay_rank_50_50": [
                    live + replay
                    for live, replay in zip(
                        _fractional_ranks(live_rewards), _fractional_ranks(reward_fold)
                    )
                ],
                "recorded_all_questions": recorded,
            }
            for name, scores in selectors.items():
                winner = scores.index(max(scores))
                selector_results[name]["agreement"] += winner == oracle_winner
                selector_results[name]["selected"].append(evaluation_fold[winner])

    count = len(complete)
    all_candidates = [candidate for group in complete for _, candidate in group]
    live_selected = selector_results["live_only"]["selected"]
    replay_streams = sorted(set(replay_cluster_ids))
    return {
        "writer_groups": count,
        "writer_candidates": len(all_candidates),
        "incomplete_groups": len(incomplete),
        "recorded_reward_mean": _mean(c["recorded_reward"] for c in all_candidates),
        "absolute_post_reward_mean": _mean(c["absolute_post_reward"] for c in all_candidates),
        "winner_agreement": winner_agreement / max(1, count),
        "centered_reward_pearson_mean": _mean(centered_correlations),
        "centered_advantage_sign_flip_fraction": sign_flips / max(1, count * writer_n),
        "maximum_centered_reward_difference": maximum_centered_difference,
        "hidden_replay": {
            "groups": replay_groups,
            "stream_clusters": len(replay_streams),
            "evaluation_oracle_utility": _mean(replay_oracle_utility),
            "evaluation_uniform_candidate_utility": _mean(replay_uniform_utility),
            "selectors": {
                name: {
                    "evaluation_winner_agreement": values["agreement"] / max(1, replay_groups),
                    "selected_evaluation_utility": _mean(values["selected"]),
                    "evaluation_top_candidate_regret": _mean(
                        oracle - selected for oracle, selected in zip(
                            replay_oracle_utility, values["selected"]
                        )
                    ),
                    "paired_evaluation_gain_vs_live": _paired_cluster_bootstrap([
                        _mean(group_differences)
                        for stream in replay_streams
                        for group_differences in [[
                            selected - live
                            for selected, live, cluster in zip(
                                values["selected"], live_selected, replay_cluster_ids
                            )
                            if cluster == stream
                        ]]
                    ]),
                    "paired_evaluation_gain_vs_live_by_stream": {
                        stream: _mean(
                            selected - live
                            for selected, live, cluster in zip(
                                values["selected"], live_selected, replay_cluster_ids
                            )
                            if cluster == stream
                        )
                        for stream in replay_streams
                    },
                }
                for name, values in sorted(selector_results.items())
            },
        },
        "interpretation": (
            "This establishes whether removing the shared pre-write baseline "
            "would change recorded GRPO rankings. It does not establish held-out "
            "memory quality; use fresh inference on a hidden question bank for that."
        ),
    }


def audit_files(patterns: list[str], *, writer_n: int = 4) -> dict:
    files = _expand_paths(patterns)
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
    parser.add_argument("paths", nargs="+", help="trajectory files or glob patterns")
    parser.add_argument("--writer-n", type=int, default=4)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = audit_files(args.paths, writer_n=args.writer_n)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
