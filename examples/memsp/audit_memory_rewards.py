"""Offline audit of real MemSP memories and alternative writer rewards.

Reads persisted ``trajectories/step_*.jsonl`` files only; it never contacts a
model, judge, or memory service. The audit reconstructs the writer's downstream
reward aggregation, checks whether GRPO alternatives saw identical questions,
measures question distribution, and compares several diagnostic counterfactual
rewards on the exact same generated memories.

The lexical gold-coverage score is deliberately labelled a proxy: it is useful
for comparing reward rankings offline, but is not a proposed production reward
because answers can be paraphrased or require composition.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def normalize(text: object) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def memory_entries(memory: str) -> list[str]:
    return [
        re.sub(r"^\s*[-*]\s+", "", line).strip()
        for line in str(memory).splitlines()
        if re.match(r"^\s*[-*]\s+\S", line)
    ]


def gold_token_recall(gold: str, entries: list[str]) -> float:
    tokens = normalize(gold).split()
    if not tokens:
        return 0.0
    best = 0.0
    for entry in entries:
        present = set(normalize(entry).split())
        best = max(best, sum(token in present for token in tokens) / len(tokens))
    return best


def mean(values) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        tied_rank = (start + end - 1) / 2
        for index in order[start:end]:
            result[index] = tied_rank
        start = end
    return result


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    xmean, ymean = mean(xs), mean(ys)
    numerator = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - xmean) ** 2 for x in xs)
        * sum((y - ymean) ** 2 for y in ys)
    )
    return numerator / denominator if denominator else 0.0


def question_key(row: dict) -> tuple:
    return (
        row.get("question", ""), row.get("gold", ""),
        row.get("kind", ""), row.get("qtype", ""),
    )


def load_rows(patterns: list[str]) -> tuple[list[dict], list[str]]:
    files = sorted({name for pattern in patterns for name in glob.glob(pattern)})
    rows = []
    for name in files:
        with open(name, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    row["_source_file"] = name
                    rows.append(row)
    return rows, files


def audit(patterns: list[str], writer_n: int = 4) -> dict:
    rows, files = load_rows(patterns)
    by_memory = defaultdict(list)
    by_file_index = defaultdict(lambda: defaultdict(set))
    for row in rows:
        by_memory[(row["_source_file"], row["episode_id"])].append(row)
        by_file_index[row["_source_file"]][int(row["writer_idx"])].add(question_key(row))

    unequal_groups = []
    total_groups = 0
    for filename, by_index in by_file_index.items():
        if not by_index:
            continue
        for start in range(0, max(by_index) + 1, writer_n):
            signatures = [by_index.get(i, set()) for i in range(start, start + writer_n)]
            total_groups += 1
            if any(signature != signatures[0] for signature in signatures[1:]):
                unequal_groups.append({"file": filename, "writer_group_start": start})

    memories = []
    distribution = Counter()
    for (_, episode_id), group in by_memory.items():
        first = group[0]
        per_question = defaultdict(list)
        judge_by_question = defaultdict(list)
        for row in group:
            key = question_key(row)
            per_question[key].append(float(row.get("solver_reward", 0.0)))
            judge_by_question[key].append(float(row.get("judge_pass", 0.0)))
        question_scores = {key: mean(scores) for key, scores in per_question.items()}
        question_judge = {key: mean(scores) for key, scores in judge_by_question.items()}
        entries = memory_entries(first.get("memory", ""))
        coverage = {
            key: gold_token_recall(key[1], entries) for key in per_question
        }
        by_type = defaultdict(list)
        judge_by_type = defaultdict(list)
        for key, score in question_scores.items():
            by_type[key[3]].append(score)
            judge_by_type[key[3]].append(question_judge[key])
            distribution[(key[2], key[3])] += 1
        downstream = mean(question_scores.values())
        type_balanced = mean(mean(scores) for scores in by_type.values())
        type_balanced_judge = mean(
            mean(scores) for scores in judge_by_type.values()
        )
        coverage_proxy = mean(coverage.values())
        normalized_entries = [normalize(entry) for entry in entries if normalize(entry)]
        entry_chars = [len(entry) for entry in entries]
        mean_entry_chars = mean(entry_chars)
        max_entry_chars = max(entry_chars, default=0)
        overlong_512_fraction = mean(length > 512 for length in entry_chars)
        exact_redundancy = 1.0 - len(set(normalized_entries)) / max(1, len(normalized_entries))
        budget = first.get("memory_budget")
        tokens = float(first.get("memory_tokens", 0.0))
        reconstructed_current = (
            -1.0 if not first.get("writer_contract_valid", False)
            else downstream - 0.01 * tokens / max(1.0, float(budget))
            if budget is not None else None
        )
        memories.append({
            "episode_id": episode_id,
            "file": first["_source_file"],
            "writer_idx": int(first["writer_idx"]),
            "step": int(first.get("step", 0)),
            "contract_valid": bool(first.get("writer_contract_valid", False)),
            "questions": len(per_question),
            "entries": len(entries),
            "memory_tokens": tokens,
            "downstream_f1": downstream,
            "type_balanced_f1": type_balanced,
            "judge_sufficiency": mean(question_judge.values()),
            "type_balanced_judge_sufficiency": type_balanced_judge,
            "lexical_gold_coverage_proxy": coverage_proxy,
            "exact_redundancy": exact_redundancy,
            "mean_entry_chars": mean_entry_chars,
            "max_entry_chars": max_entry_chars,
            "overlong_512_fraction": overlong_512_fraction,
            "diagnostic_blend_70f1_30coverage": 0.7 * downstream + 0.3 * coverage_proxy,
            "diagnostic_blend_70f1_30judge": (
                0.7 * downstream + 0.3 * mean(question_judge.values())
            ),
            "production_type_balanced_70f1_30judge": (
                0.7 * type_balanced + 0.3 * type_balanced_judge
            ),
            "recorded_writer_reward": first.get("writer_reward"),
            "reconstructed_current_reward": reconstructed_current,
        })

    valid = [memory for memory in memories if memory["contract_valid"]]
    current = [memory["downstream_f1"] for memory in valid]
    correlations = {}
    for key in (
        "type_balanced_f1", "judge_sufficiency",
        "type_balanced_judge_sufficiency", "lexical_gold_coverage_proxy",
        "diagnostic_blend_70f1_30coverage", "diagnostic_blend_70f1_30judge",
        "production_type_balanced_70f1_30judge", "memory_tokens",
        "mean_entry_chars", "max_entry_chars", "overlong_512_fraction",
        "exact_redundancy",
    ):
        correlations[key] = {
            "pearson_with_downstream_f1": pearson(
                current, [memory[key] for memory in valid]
            ),
            "spearman_with_downstream_f1": pearson(
                rank(current), rank([memory[key] for memory in valid])
            ),
        }

    divergences = sorted(
        valid,
        key=lambda memory: (
            memory["lexical_gold_coverage_proxy"] - memory["downstream_f1"]
        ),
        reverse=True,
    )[:5]

    # Replay the writer-choice decision within groups whose alternatives really
    # saw the same probes. This does not claim a lexical proxy is deployable; it
    # answers the useful offline question: "would this candidate reward have
    # selected different real memories, and what happened to downstream F1?"
    by_writer_group = defaultdict(list)
    unequal_keys = {
        (item["file"], item["writer_group_start"])
        for item in unequal_groups
    }
    for memory in valid:
        start = (memory["writer_idx"] // writer_n) * writer_n
        key = (memory["file"], start)
        if key not in unequal_keys:
            by_writer_group[key].append(memory)

    selectors = {
        "downstream_f1": "downstream_f1",
        "judge_sufficiency": "judge_sufficiency",
        "lexical_gold_coverage_proxy": "lexical_gold_coverage_proxy",
        "diagnostic_blend_70f1_30coverage": "diagnostic_blend_70f1_30coverage",
        "diagnostic_blend_70f1_30judge": "diagnostic_blend_70f1_30judge",
        "production_type_balanced_70f1_30judge": (
            "production_type_balanced_70f1_30judge"
        ),
    }
    choices = {}
    baseline_choices = {}
    usable_groups = {
        key: group for key, group in by_writer_group.items() if len(group) >= 2
    }
    for key, group in usable_groups.items():
        baseline_choices[key] = max(group, key=lambda memory: memory["downstream_f1"])
    for label, score_key in selectors.items():
        picked = {
            key: max(group, key=lambda memory: memory[score_key])
            for key, group in usable_groups.items()
        }
        choices[label] = {
            "groups": len(picked),
            "selection_agreement_with_f1": mean(
                picked[key]["writer_idx"] == baseline_choices[key]["writer_idx"]
                for key in picked
            ),
            "selected_downstream_f1": mean(
                memory["downstream_f1"] for memory in picked.values()
            ),
            "selected_coverage_proxy": mean(
                memory["lexical_gold_coverage_proxy"] for memory in picked.values()
            ),
            "selected_judge_sufficiency": mean(
                memory["judge_sufficiency"] for memory in picked.values()
            ),
        }
    valid_by_step = defaultdict(list)
    for memory in valid:
        valid_by_step[memory["step"]].append(memory)
    return {
        "files": files,
        "trajectory_rows": len(rows),
        "memories": len(memories),
        "valid_memories": len(valid),
        "writer_reward_semantics": (
            "mean over questions of mean solver-rollout F1 for that memory; "
            "then size penalty; invalid contract overrides to -1"
        ),
        "question_alignment": {
            "writer_groups": total_groups,
            "unequal_question_groups": len(unequal_groups),
            "unequal_fraction": len(unequal_groups) / max(1, total_groups),
            "first_unequal_groups": unequal_groups[:10],
        },
        "question_distribution": {
            f"{kind or 'unknown'}::{qtype or 'unknown'}": count
            for (kind, qtype), count in sorted(distribution.items())
        },
        "valid_memory_means": {
            key: mean(memory[key] for memory in valid)
            for key in (
                "downstream_f1", "type_balanced_f1", "judge_sufficiency",
                "type_balanced_judge_sufficiency",
                "lexical_gold_coverage_proxy", "diagnostic_blend_70f1_30coverage",
                "diagnostic_blend_70f1_30judge",
                "production_type_balanced_70f1_30judge", "memory_tokens",
                "entries", "mean_entry_chars", "max_entry_chars",
                "overlong_512_fraction", "exact_redundancy",
            )
        },
        "valid_memory_means_by_step": {
            str(step): {
                key: mean(memory[key] for memory in group)
                for key in (
                    "downstream_f1", "type_balanced_f1",
                    "type_balanced_judge_sufficiency", "memory_tokens",
                    "entries", "mean_entry_chars", "max_entry_chars",
                    "overlong_512_fraction",
                )
            }
            for step, group in sorted(valid_by_step.items())
        },
        "reward_rank_correlations": correlations,
        "same_probe_group_counterfactual_selection": choices,
        "largest_coverage_vs_solver_divergences": divergences,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="trajectory JSONL paths or glob patterns")
    parser.add_argument("--writer-n", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(audit(args.paths, writer_n=args.writer_n), indent=2))


if __name__ == "__main__":
    main()
