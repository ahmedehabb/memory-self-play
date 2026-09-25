#!/usr/bin/env python3
"""Create a durable, role-by-role audit for one completed MemSP hill-climb run.

The report is deliberately broader than the headline validation score.  It
streams the large trajectory files, summarizes all three trainable roles and
prefix refresh, and preserves concrete high/low reward and validation-regression
examples for human inspection.  It never changes training state.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import heapq
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator


def jsonl(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in sorted(paths):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(statistics.fmean(values)) if values else None


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def normalized_question(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def score_bucket(value: float) -> str:
    if value <= 1e-12:
        return "zero"
    if value >= 1.0 - 1e-12:
        return "exact"
    return "partial"


def response_json(text: Any) -> dict[str, Any] | None:
    """Recover the final JSON object after an optional native-reasoning prefix."""
    raw = str(text or "")
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"\{", raw))):
        try:
            value, end = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and not raw[match.start() + end:].strip():
            return value
    return None


def compact(record: dict[str, Any], keys: Iterable[str], limit: int = 700) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and len(value) > limit:
            value = value[:limit] + " ..."
        result[key] = value
    return result


class Extremes:
    def __init__(self, n: int = 8) -> None:
        self.n = n
        self.high: list[tuple[float, int, dict[str, Any]]] = []
        self.low: list[tuple[float, int, dict[str, Any]]] = []
        self.serial = 0

    def add(self, score: float, item: dict[str, Any]) -> None:
        self.serial += 1
        candidate = (score, self.serial, item)
        heapq.heappush(self.high, candidate)
        if len(self.high) > self.n:
            heapq.heappop(self.high)
        inverse = (-score, self.serial, item)
        heapq.heappush(self.low, inverse)
        if len(self.low) > self.n:
            heapq.heappop(self.low)

    def render(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "highest": [item for _, _, item in sorted(self.high, reverse=True)],
            "lowest": [item for _, _, item in sorted(self.low, reverse=True)],
        }


def summarize_curves(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "curves.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    progression = []
    for row in rows:
        value = number(row.get("val/question_micro_f1"))
        if value is not None:
            progression.append({"step": int(float(row["step"])), "canonical_f1": value})
    final = {
        key: parsed
        for key, value in rows[-1].items()
        if key != "step" and (parsed := number(value)) is not None
    }
    tracked = [
        "memsp/writer_reward_mean", "memsp/writer_contract_valid_rate",
        "memsp/writer_transaction_rejected_rate", "memsp/writer_quality_penalty_mean",
        "memsp/attr_write_failure_rate", "memsp/attr_read_failure_rate",
        "memsp/attr_success_rate", "qprop/valid_rate", "qprop/reward_mean",
        "qprop/scored_frac", "qprop/actionable_valid_frac",
        "memsp/solver_f1_all", "memsp/solver_policy_reward_mean",
        "memsp/solver_wasted_search_call_rate", "memsp/solver_no_search_result_rate",
        "memsp/prefix_refresh_streams_promoted", "memsp/prefix_refresh_streams_retained",
        "memsp/prefix_accepted_cache_coverage", "memsp/prefix_cache_age",
    ]
    training_means = {}
    for key in tracked:
        values = [value for row in rows if (value := number(row.get(key))) is not None]
        if values:
            training_means[key] = mean(values)
    return {
        "rows": len(rows),
        "last_step": int(float(rows[-1]["step"])),
        "validation_progression": progression,
        "peak_validation_f1": max((x["canonical_f1"] for x in progression), default=None),
        "final_validation_f1": progression[-1]["canonical_f1"] if progression else None,
        "tracked_training_means": training_means,
        "final_curve_metrics_all": final,
    }


def summarize_proposer(run_dir: Path) -> dict[str, Any]:
    counts = Counter()
    qtypes = Counter()
    qtype_funnel: dict[str, Counter] = defaultdict(Counter)
    qtype_rewards: dict[str, list[float]] = defaultdict(list)
    qtype_scored_rewards: dict[str, list[float]] = defaultdict(list)
    rejects = Counter()
    reward_reasons = Counter()
    questions = Counter()
    question_groups: dict[str, dict[str, Any]] = {}
    rewards: list[float] = []
    support_buckets: dict[str, Counter] = defaultdict(Counter)
    support_bucket_rewards: dict[str, list[float]] = defaultdict(list)
    effective_solver_branches: list[int] = []
    unsupported_examples: list[dict[str, Any]] = []
    gate_a_divergence: dict[str, Counter] = defaultdict(Counter)
    multihop_plan = Counter()
    multihop_pool_sizes: list[int] = []
    search_statuses = Counter()
    extremes = Extremes()
    for row in jsonl((run_dir / "proposer_candidates").glob("step_*.jsonl")):
        counts["candidates"] += 1
        for key in ("valid", "selected_for_solver", "proposer_trainable", "eligible_for_role_training"):
            counts[key] += bool(row.get(key))
        qtype = str(row.get("qtype") or "unknown")
        qtypes[qtype] += 1
        qtype_funnel[qtype]["candidates"] += 1
        for key in ("valid", "selected_for_solver", "proposer_trainable", "eligible_for_role_training"):
            qtype_funnel[qtype][key] += bool(row.get(key))
        reward_components = row.get("proposer_reward_components") or {}
        gate_a = (row.get("gates") or {}).get("A_grounding") or {}
        gate_a_f1 = number(gate_a.get("empirical_f1"))
        gate_a_support = number(gate_a.get("empirical_candidate_support_score"))
        if gate_a_f1 is not None and gate_a_support is not None:
            gate_a_divergence[qtype]["scored"] += 1
            gate_a_divergence[qtype]["semantic_support_pass"] += gate_a_support >= 1.0
            gate_a_divergence[qtype]["semantic_pass_lexical_below_half"] += (
                gate_a_support >= 1.0 and gate_a_f1 < 0.5
            )
            gate_a_divergence[qtype]["semantic_pass_lexical_zero"] += (
                gate_a_support >= 1.0 and gate_a_f1 <= 1e-12
            )
        if qtype == "multi_hop":
            multihop_plan["candidates"] += 1
            multihop_plan["valid"] += bool(row.get("valid"))
            search_statuses[str(row.get("multihop_search_status") or "missing")] += 1
            pool = list(row.get("candidate_evidence_pool") or [])
            multihop_pool_sizes.append(len(pool))
            anchor_ids = {
                str(span.get("span_id")) for span in pool
                if span.get("selected_anchor_fact")
            }
            target_ids = {
                str(span.get("span_id")) for span in pool
                if span.get("retrieval_target")
            }
            cited = set(map(str, row.get("evidence_span_ids") or []))
            anchor_aligned = bool(cited & anchor_ids)
            target_aligned = bool(cited & target_ids)
            multihop_plan["cites_search_anchor"] += anchor_aligned
            multihop_plan["cites_retrieval_target"] += target_aligned
            multihop_plan["cites_anchor_and_target"] += anchor_aligned and target_aligned
            if row.get("valid"):
                multihop_plan["valid_cites_search_anchor"] += anchor_aligned
                multihop_plan["valid_cites_retrieval_target"] += target_aligned
                multihop_plan["valid_cites_anchor_and_target"] += anchor_aligned and target_aligned
            multihop_plan["citation_handle_leak"] += bool(
                re.search(r"\[[A-Za-z][A-Za-z0-9_]*\]", str(row.get("question") or ""))
            )
            multihop_plan["list_or_conjunction_surface"] += bool(re.search(
                r"\bwhat (?:two|three|four)\b|\band what\b|\bone .* and (?:one|another)\b",
                str(row.get("question") or ""), re.I,
            ))
        branches = list(row.get("downstream_branches") or [])
        writer_ids = {branch.get("writer_idx") for branch in branches}
        support_writer_ids = {
            branch.get("writer_idx") for branch in branches
            if bool(branch.get("judge_memory_sufficient"))
        }
        supported_branches = sum(
            bool(branch.get("judge_memory_sufficient")) for branch in branches
        )
        if writer_ids:
            support_fraction = len(support_writer_ids) / len(writer_ids)
            bucket = (
                "z=0" if not support_writer_ids else
                "0<z<1" if len(support_writer_ids) < len(writer_ids) else
                "z=1"
            )
            support_buckets[bucket]["candidates"] += 1
            support_buckets[bucket]["selected"] += bool(row.get("selected_for_solver"))
            support_buckets[bucket]["trainable"] += bool(row.get("proposer_trainable"))
            support_buckets[bucket]["writer_count_sum"] += len(writer_ids)
            support_buckets[bucket]["support_writer_count_sum"] += len(support_writer_ids)
            support_buckets[bucket]["supported_solver_branches_sum"] += supported_branches
            support_buckets[bucket]["support_fraction_milli_sum"] += round(1000 * support_fraction)
            effective_solver_branches.append(supported_branches)
            if bucket == "z=0" and len(unsupported_examples) < 12:
                unsupported_examples.append(compact(row, (
                    "step", "stream_id", "qtype", "question", "proposed_answer",
                    "evidence_span_ids", "valid", "selected_for_solver",
                    "proposer_trainable", "proposer_reward", "proposer_reward_reason",
                    "reject_stage", "source_spans",
                )))
        downstream_scored = (
            row.get("solver_success_rate") is not None
            or reward_components.get("solver_success_rate") is not None
        )
        qtype_funnel[qtype]["downstream_scored"] += downstream_scored
        rejects[str(row.get("reject_stage") or "none")] += 1
        reward_reasons[str(row.get("proposer_reward_reason") or "none")] += 1
        qnorm = normalized_question(row.get("question"))
        if qnorm:
            questions[qnorm] += 1
            group = question_groups.setdefault(qnorm, {
                "question": str(row.get("question") or ""),
                "count": 0,
                "evidence_signatures": set(),
                "answer_signatures": set(),
                "rewards": [],
                "selected": 0,
                "trainable": 0,
                "examples": [],
            })
            evidence = tuple(sorted(map(str, row.get("evidence_span_ids") or [])))
            group["count"] += 1
            group["evidence_signatures"].add(evidence)
            answer = normalized_question(row.get("proposed_answer"))
            if answer:
                group["answer_signatures"].add(answer)
            group["selected"] += bool(row.get("selected_for_solver"))
            group["trainable"] += bool(row.get("proposer_trainable"))
            if len(group["examples"]) < 4:
                group["examples"].append(compact(row, (
                    "step", "stream_id", "qtype", "question", "proposed_answer",
                    "evidence_span_ids", "selected_for_solver", "proposer_trainable",
                    "proposer_reward", "proposer_reward_reason",
                ), limit=300))
        reward = number(row.get("proposer_reward"))
        if reward is not None:
            rewards.append(reward)
            qtype_rewards[qtype].append(reward)
            qtype_funnel[qtype]["reward_ge_0_8"] += reward >= 0.8
            if downstream_scored:
                qtype_scored_rewards[qtype].append(reward)
                qtype_funnel[qtype]["scored_reward_ge_0_8"] += reward >= 0.8
            if qnorm:
                question_groups[qnorm]["rewards"].append(reward)
            if writer_ids:
                support_bucket_rewards[bucket].append(reward)
            if reward != 0 and not row.get("proposer_trainable"):
                counts["nonzero_reward_untrainable"] += 1
            extremes.add(reward, compact(row, (
                "step", "stream_id", "qtype", "question", "proposed_answer", "valid",
                "selected_for_solver", "proposer_trainable", "proposer_reward",
                "proposer_reward_reason", "proposer_reward_components", "reject_stage",
                "source_spans",
            )))
    total = counts["candidates"]
    duplicate_instances = sum(value - 1 for value in questions.values() if value > 1)
    # Reusing a literal question across different evidence bundles is more
    # dangerous than ordinary repetition: the text is not self-identifying,
    # and retrieval ambiguity can itself manufacture a frontier reward.
    collisions = []
    collision_instances = 0
    answer_collision_instances = 0
    collision_rewards: list[float] = []
    noncollision_rewards: list[float] = []
    for normalized, group in question_groups.items():
        cross_evidence = len(group["evidence_signatures"]) > 1
        answer_collision = cross_evidence and len(group["answer_signatures"]) > 1
        if cross_evidence:
            collision_instances += group["count"]
            collision_rewards.extend(group["rewards"])
            if answer_collision:
                answer_collision_instances += group["count"]
            collisions.append({
                "normalized_question": normalized,
                "representative_question": group["question"],
                "instances": group["count"],
                "distinct_evidence_bundles": len(group["evidence_signatures"]),
                "distinct_answers": len(group["answer_signatures"]),
                "answer_collision": answer_collision,
                "selected_instances": group["selected"],
                "trainable_instances": group["trainable"],
                "reward_mean": mean(group["rewards"]),
                "examples": group["examples"],
            })
        else:
            noncollision_rewards.extend(group["rewards"])
    collisions.sort(
        key=lambda item: (
            item["answer_collision"], item["instances"],
            item["distinct_evidence_bundles"], item["reward_mean"] or 0.0,
        ),
        reverse=True,
    )
    return {
        "counts": dict(counts),
        "rates": {key: rate(counts[key], total) for key in (
            "valid", "selected_for_solver", "proposer_trainable",
            "eligible_for_role_training", "nonzero_reward_untrainable",
        )},
        "qtype_distribution": dict(qtypes),
        "qtype_funnel": {
            qtype: {
                **dict(bucket),
                "valid_rate": rate(bucket["valid"], bucket["candidates"]),
                "selected_rate": rate(bucket["selected_for_solver"], bucket["candidates"]),
                "trainable_rate": rate(bucket["proposer_trainable"], bucket["candidates"]),
                "downstream_scored_rate": rate(bucket["downstream_scored"], bucket["candidates"]),
                "reward_ge_0_8_rate": rate(bucket["reward_ge_0_8"], bucket["candidates"]),
                "reward_mean": mean(qtype_rewards[qtype]),
                "scored_reward_ge_0_8_rate": rate(
                    bucket["scored_reward_ge_0_8"], bucket["downstream_scored"]
                ),
                "scored_reward_mean": mean(qtype_scored_rewards[qtype]),
            }
            for qtype, bucket in sorted(qtype_funnel.items())
        },
        "reject_stages": dict(rejects),
        "reward_reasons": dict(reward_reasons),
        "reward_mean": mean(rewards),
        "reward_nonzero_rate": rate(sum(value != 0 for value in rewards), len(rewards)),
        "effective_supported_solver_branches_mean": mean(effective_solver_branches),
        "writer_support_tiers": {
            key: {
                **dict(bucket),
                "candidate_rate": rate(bucket["candidates"], sum(
                    other["candidates"] for other in support_buckets.values()
                )),
                "selected_rate": rate(bucket["selected"], bucket["candidates"]),
                "trainable_rate": rate(bucket["trainable"], bucket["candidates"]),
                "mean_writer_count": rate(bucket["writer_count_sum"], bucket["candidates"]),
                "mean_support_writer_count": rate(
                    bucket["support_writer_count_sum"], bucket["candidates"]
                ),
                "mean_support_fraction": rate(
                    bucket["support_fraction_milli_sum"], 1000 * bucket["candidates"]
                ),
                "mean_supported_solver_branches": rate(
                    bucket["supported_solver_branches_sum"], bucket["candidates"]
                ),
                "reward_mean": mean(support_bucket_rewards[key]),
            }
            for key, bucket in sorted(support_buckets.items())
        },
        "writer_unsupported_examples": unsupported_examples,
        "gate_a_semantic_lexical_divergence": {
            qtype: {
                **dict(bucket),
                "semantic_pass_lexical_below_half_rate": rate(
                    bucket["semantic_pass_lexical_below_half"], bucket["scored"]
                ),
                "semantic_pass_lexical_zero_rate": rate(
                    bucket["semantic_pass_lexical_zero"], bucket["scored"]
                ),
            }
            for qtype, bucket in sorted(gate_a_divergence.items())
        },
        "multihop_search_compose_alignment": {
            **dict(multihop_plan),
            "search_statuses": dict(search_statuses),
            "evidence_pool_size_mean": mean(multihop_pool_sizes),
            "anchor_and_target_alignment_rate": rate(
                multihop_plan["cites_anchor_and_target"], multihop_plan["candidates"]
            ),
            "valid_anchor_and_target_alignment_rate": rate(
                multihop_plan["valid_cites_anchor_and_target"], multihop_plan["valid"]
            ),
            "valid_rate": rate(multihop_plan["valid"], multihop_plan["candidates"]),
        },
        "exact_normalized_question_duplicate_instance_rate": rate(duplicate_instances, sum(questions.values())),
        "most_repeated_questions": questions.most_common(12),
        "cross_evidence_question_collision_instance_rate": rate(collision_instances, sum(questions.values())),
        "cross_evidence_answer_collision_instance_rate": rate(answer_collision_instances, sum(questions.values())),
        "cross_evidence_collision_reward_mean": mean(collision_rewards),
        "noncollision_reward_mean": mean(noncollision_rewards),
        "cross_evidence_collision_groups": collisions[:12],
        "reward_examples": extremes.render(),
    }


def summarize_trajectories(run_dir: Path) -> dict[str, Any]:
    solver = Counter()
    solver_rewards: list[float] = []
    solver_by_type: dict[str, list[float]] = defaultdict(list)
    solver_by_step: dict[int, Counter] = defaultdict(Counter)
    solver_score_buckets = Counter()
    solver_search_counts: list[int] = []
    solver_extremes = Extremes()
    writers_seen: set[tuple[Any, Any]] = set()
    writer = Counter()
    writer_rewards: list[float] = []
    writer_tokens: list[float] = []
    writer_ops: list[float] = []
    writer_extremes = Extremes()
    writer_by_step: dict[int, Counter] = defaultdict(Counter)
    writer_operation_types = Counter()
    writer_component_values: dict[str, list[float]] = defaultdict(list)
    for row in jsonl((run_dir / "trajectories").glob("step_*.jsonl")):
        solver["trajectories"] += 1
        for key in ("solver_answer_contract_valid", "solver_search_evidence_valid"):
            solver[key] += bool(row.get(key))
        solver["wasted_search"] += int(number(row.get("solver_wasted_search_calls")) or 0) > 0
        reward = number(row.get("solver_policy_reward"))
        if reward is not None:
            step = int(row.get("step", -1))
            solver_rewards.append(reward)
            solver_by_type[str(row.get("qtype") or "unknown")].append(reward)
            solver_by_step[step]["trajectories"] += 1
            solver_by_step[step]["reward_sum_milli"] += round(1000 * reward)
            solver_by_step[step][f"score:{score_bucket(reward)}"] += 1
            solver_score_buckets[score_bucket(reward)] += 1
            solver_search_counts.append(len(row.get("search_queries") or []))
            solver_extremes.add(reward, compact(row, (
                "step", "stream_id", "qtype", "question", "gold", "prediction",
                "solver_response", "search_queries", "solver_policy_reward",
                "solver_answer_contract_valid", "solver_search_evidence_valid",
                "solver_wasted_search_calls",
            )))
        writer_key = (row.get("episode_id"), row.get("writer_idx"))
        if writer_key in writers_seen:
            continue
        writers_seen.add(writer_key)
        writer["branches"] += 1
        writer["contract_valid"] += bool(row.get("writer_contract_valid"))
        writer["parse_error"] += bool(row.get("writer_parse_error"))
        writer["invalid_ops"] += int(number(row.get("writer_invalid_ops")) or 0) > 0
        writer["review_applied"] += bool(row.get("writer_review_applied"))
        step = int(row.get("step", -1))
        writer_by_step[step]["branches"] += 1
        writer_by_step[step]["contract_valid"] += bool(row.get("writer_contract_valid"))
        writer_by_step[step]["parse_error"] += bool(row.get("writer_parse_error"))
        transaction = response_json(row.get("writer_response"))
        if transaction is None:
            writer["transaction_json_unparsed"] += 1
            writer_by_step[step]["transaction_json_unparsed"] += 1
        else:
            # Current writer contract is one ordered operations array.  Keep
            # reading the historical per-op arrays as well so old and new runs
            # remain comparable in the same audit.
            operations = transaction.get("operations")
            if isinstance(operations, list):
                for item in operations:
                    if not isinstance(item, dict):
                        continue
                    operation = str(item.get("op") or "").lower()
                    if operation in {"add", "update", "delete"}:
                        writer_operation_types[operation] += 1
                        writer_by_step[step][f"ops:{operation}"] += 1
            else:
                for operation in ("add", "update", "delete"):
                    items = transaction.get(operation)
                    if isinstance(items, list):
                        writer_operation_types[operation] += len(items)
                        writer_by_step[step][f"ops:{operation}"] += len(items)
        wreward = number(row.get("writer_reward"))
        if wreward is not None:
            writer_rewards.append(wreward)
            writer_by_step[step]["reward_sum_milli"] += round(1000 * wreward)
            for key, value in (row.get("writer_reward_components") or {}).items():
                parsed = number(value)
                if parsed is not None:
                    writer_component_values[key].append(parsed)
            writer_extremes.add(wreward, compact(row, (
                "step", "stream_id", "writer_idx", "writer_response", "writer_reward",
                "writer_reward_components", "writer_contract_valid", "writer_parse_error",
                "writer_invalid_ops", "operations_emitted", "memory_tokens", "memory_budget",
                "question", "gold", "prediction", "solver_policy_reward",
            )))
            if wreward > 0 and not row.get("writer_contract_valid"):
                writer["positive_reward_invalid_contract"] += 1
        token_count = number(row.get("writer_response_tokens"))
        ops = number(row.get("operations_emitted"))
        if token_count is not None:
            writer_tokens.append(token_count)
        if ops is not None:
            writer_ops.append(ops)
    sn = solver["trajectories"]
    wn = writer["branches"]
    return {
        "solver": {
            "counts": dict(solver),
            "answer_contract_valid_rate": rate(solver["solver_answer_contract_valid"], sn),
            "search_evidence_valid_rate": rate(solver["solver_search_evidence_valid"], sn),
            "wasted_search_trajectory_rate": rate(solver["wasted_search"], sn),
            "policy_reward_mean": mean(solver_rewards),
            "zero_reward_rate": rate(sum(value == 0 for value in solver_rewards), len(solver_rewards)),
            "score_buckets": dict(solver_score_buckets),
            "search_calls_mean": mean(solver_search_counts),
            "by_step": {
                str(step): {
                    **dict(bucket),
                    "reward_mean": rate(bucket["reward_sum_milli"], 1000 * bucket["trajectories"]),
                }
                for step, bucket in sorted(solver_by_step.items())
            },
            "by_qtype_reward_mean": {key: mean(values) for key, values in sorted(solver_by_type.items())},
            "reward_examples": solver_extremes.render(),
        },
        "writer": {
            "counts": dict(writer),
            "contract_valid_rate": rate(writer["contract_valid"], wn),
            "parse_error_rate": rate(writer["parse_error"], wn),
            "invalid_ops_rate": rate(writer["invalid_ops"], wn),
            "review_applied_rate": rate(writer["review_applied"], wn),
            "positive_reward_invalid_contract_rate": rate(writer["positive_reward_invalid_contract"], wn),
            "reward_mean": mean(writer_rewards),
            "response_tokens_mean": mean(writer_tokens),
            "operations_emitted_mean": mean(writer_ops),
            "operation_types": dict(writer_operation_types),
            "component_means": {
                key: mean(values) for key, values in sorted(writer_component_values.items())
            },
            "by_step": {
                str(step): {
                    **dict(bucket),
                    "contract_valid_rate": rate(bucket["contract_valid"], bucket["branches"]),
                    "parse_error_rate": rate(bucket["parse_error"], bucket["branches"]),
                    "reward_mean": rate(bucket["reward_sum_milli"], 1000 * bucket["branches"]),
                }
                for step, bucket in sorted(writer_by_step.items())
            },
            "reward_examples": writer_extremes.render(),
        },
    }


def validation_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("conversation")), str(row.get("question"))


INFORMATION_RE = re.compile(r"<information>\s*(.*?)\s*</information>", re.DOTALL)


def memory_entry_spans(entry: dict[str, Any]) -> set[str]:
    spans = set(map(str, entry.get("source_span_ids") or []))
    for version in entry.get("history") or []:
        spans.update(map(str, version.get("source_span_ids") or []))
    return spans


def summarize_memory_snapshots(paths: Iterable[Path]) -> dict[str, Any]:
    """Measure memory growth, redundancy, and provenance churn across rebuilds."""
    path_list = sorted(paths)
    progression = []
    previous_spans: dict[str, set[str]] = {}
    previous_facts: dict[str, set[str]] = {}
    ever_spans: dict[str, set[str]] = defaultdict(set)
    final_span_fanout: list[dict[str, Any]] = []
    for path in path_list:
        match = re.search(r"step_(\d+)_memory", path.name)
        if not match:
            continue
        step = int(match.group(1))
        payload = json.loads(path.read_text(encoding="utf-8"))
        totals = Counter()
        actions = Counter()
        for stream_id, snapshot in payload.items():
            entries = list((snapshot or {}).get("entries") or [])
            facts = [normalized_question(entry.get("fact")) for entry in entries]
            fact_set = {fact for fact in facts if fact}
            spans_by_entry = [memory_entry_spans(entry) for entry in entries]
            spans = set().union(*spans_by_entry) if spans_by_entry else set()
            fanout: dict[str, list[str]] = defaultdict(list)
            for entry, entry_spans in zip(entries, spans_by_entry):
                for span in entry_spans:
                    fanout[span].append(str(entry.get("fact") or ""))
            duplicate_entries = len(facts) - len(fact_set)
            totals["streams"] += 1
            totals["entries"] += len(entries)
            totals["tokens"] += int(number((snapshot or {}).get("n_tokens")) or 0)
            totals["unique_spans"] += len(spans)
            totals["duplicate_fact_entries"] += duplicate_entries
            totals["multi_fact_spans"] += sum(len(values) > 1 for values in fanout.values())
            if stream_id in previous_spans:
                lost = previous_spans[stream_id] - spans
                gained = spans - previous_spans[stream_id]
                totals["spans_lost_since_previous"] += len(lost)
                totals["spans_gained_since_previous"] += len(gained)
                totals["spans_reacquired"] += len(gained & ever_spans[stream_id])
                totals["facts_lost_since_previous"] += len(previous_facts[stream_id] - fact_set)
                totals["facts_gained_since_previous"] += len(fact_set - previous_facts[stream_id])
            previous_spans[stream_id] = spans
            previous_facts[stream_id] = fact_set
            ever_spans[stream_id].update(spans)
            actions[str((snapshot or {}).get("action") or "unknown")] += 1
            if path == path_list[-1]:
                for span, span_facts in fanout.items():
                    if len(span_facts) > 1:
                        final_span_fanout.append({
                            "stream_id": stream_id,
                            "source_span_id": span,
                            "memory_entries": len(span_facts),
                            "facts": span_facts[:6],
                        })
        progression.append({
            "step": step,
            **dict(totals),
            "actions": dict(actions),
            "exact_duplicate_fact_rate": rate(
                totals["duplicate_fact_entries"], totals["entries"]
            ),
            "entries_per_unique_source_span": rate(totals["entries"], totals["unique_spans"]),
        })
    final_span_fanout.sort(key=lambda item: item["memory_entries"], reverse=True)
    return {
        "progression": progression,
        "largest_final_source_span_fanout": final_span_fanout[:12],
    }


def retrieved_memory_ids(response: str) -> tuple[set[str], int]:
    ids: set[str] = set()
    errors = 0
    for block in INFORMATION_RE.findall(response or ""):
        stripped = block.strip()
        if not stripped.startswith(("[", "{")):
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            errors += 1
            continue
        entries = value if isinstance(value, list) else [value]
        for entry in entries:
            if isinstance(entry, dict) and entry.get("id") is not None:
                ids.add(str(entry["id"]))
    return ids, errors


def summarize_validation_ownership(
    run_dir: Path, by_step: dict[int, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Attribute each question to the first observable pipeline bottleneck."""
    progression = []
    final_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    last_step = max(by_step)
    for step, rows in sorted(by_step.items()):
        memory_path = run_dir / "val" / f"step_{step:04d}_memory.json"
        if not memory_path.exists():
            continue
        payload = json.loads(memory_path.read_text(encoding="utf-8"))
        counts = Counter()
        qtype_counts: dict[str, Counter] = defaultdict(Counter)
        parse_errors = 0
        for row in rows:
            stream_id = str(row.get("conversation") or "")
            snapshot = payload.get(stream_id) or {}
            entries = list(snapshot.get("entries") or [])
            spans_by_id = {
                str(entry.get("id")): memory_entry_spans(entry)
                for entry in entries if entry.get("id") is not None
            }
            all_written = set().union(*spans_by_id.values()) if spans_by_id else set()
            gold = set(map(str, row.get("evidence_ids") or []))
            written = gold & all_written
            retrieved_ids, errors = retrieved_memory_ids(str(row.get("response") or ""))
            parse_errors += errors
            retrieved_spans = set().union(*(
                spans_by_id.get(entry_id, set()) for entry_id in retrieved_ids
            )) if retrieved_ids else set()
            retrieved = gold & retrieved_spans
            score = number(row.get("score_canonical")) or 0.0
            if not gold:
                owner = "missing_gold_provenance"
            elif not written:
                owner = "writer_none"
            elif written != gold:
                owner = "writer_partial"
            elif not retrieved:
                owner = "retrieval_none"
            elif retrieved != gold:
                owner = "retrieval_partial"
            elif score >= 1.0 - 1e-12:
                owner = "exact_success"
            else:
                owner = "solver_or_scoring"
            qtype = str(row.get("qtype") or "unknown")
            counts[owner] += 1
            counts["questions"] += 1
            counts["memory_all"] += bool(gold) and written == gold
            counts["memory_any"] += bool(written)
            counts["retrieval_all"] += bool(gold) and retrieved == gold
            counts["retrieval_any"] += bool(retrieved)
            qtype_counts[qtype][owner] += 1
            qtype_counts[qtype]["questions"] += 1
            qtype_counts[qtype]["memory_all"] += bool(gold) and written == gold
            qtype_counts[qtype]["retrieval_all"] += bool(gold) and retrieved == gold
            if step == last_step and len(final_examples[owner]) < 8:
                final_examples[owner].append({
                    "conversation": stream_id,
                    "qtype": qtype,
                    "question": row.get("question"),
                    "gold": row.get("gold"),
                    "prediction": row.get("prediction"),
                    "score_canonical": score,
                    "gold_evidence_ids": sorted(gold),
                    "written_gold_evidence_ids": sorted(written),
                    "retrieved_gold_evidence_ids": sorted(retrieved),
                    "search_queries": row.get("search_queries") or [],
                })
        total = counts["questions"]
        progression.append({
            "step": step,
            "questions": total,
            "first_failure_counts": {
                key: value for key, value in counts.items()
                if key not in {"questions", "memory_all", "memory_any", "retrieval_all", "retrieval_any"}
            },
            "memory_all_rate": rate(counts["memory_all"], total),
            "memory_any_rate": rate(counts["memory_any"], total),
            "retrieval_all_rate": rate(counts["retrieval_all"], total),
            "retrieval_any_rate": rate(counts["retrieval_any"], total),
            "information_parse_errors": parse_errors,
            "by_qtype": {
                qtype: {
                    "questions": bucket["questions"],
                    "memory_all_rate": rate(bucket["memory_all"], bucket["questions"]),
                    "retrieval_all_rate": rate(bucket["retrieval_all"], bucket["questions"]),
                    "first_failure_counts": {
                        key: value for key, value in bucket.items()
                        if key not in {"questions", "memory_all", "retrieval_all"}
                    },
                }
                for qtype, bucket in sorted(qtype_counts.items())
            },
        })
    return {
        "progression": progression,
        "final": progression[-1] if progression else {},
        "final_failure_examples": dict(final_examples),
    }


def summarize_validation(run_dir: Path) -> dict[str, Any]:
    files = [path for path in sorted((run_dir / "val").glob("step_*.jsonl")) if "_writer" not in path.name]
    by_step: dict[int, list[dict[str, Any]]] = {}
    for path in files:
        match = re.search(r"step_(\d+)", path.name)
        if match:
            by_step[int(match.group(1))] = list(jsonl([path]))
    if not by_step:
        return {}
    summaries = []
    for step, rows in sorted(by_step.items()):
        scores = [number(row.get("score_canonical")) or 0.0 for row in rows]
        by_type: dict[str, list[float]] = defaultdict(list)
        by_conv: dict[str, list[float]] = defaultdict(list)
        score_buckets = Counter(score_bucket(score) for score in scores)
        search_counts: list[int] = []
        verbosity_ratios: list[float] = []
        abstentions = 0
        for row, score in zip(rows, scores):
            by_type[str(row.get("qtype") or "unknown")].append(score)
            by_conv[str(row.get("conversation") or "unknown")].append(score)
            search_counts.append(len(row.get("search_queries") or []))
            gold_tokens = normalized_question(row.get("gold")).split()
            pred_tokens = normalized_question(row.get("prediction")).split()
            if gold_tokens:
                verbosity_ratios.append(len(pred_tokens) / len(gold_tokens))
            pred_text = " ".join(pred_tokens)
            abstentions += any(phrase in pred_text for phrase in (
                "no evidence", "not enough information", "insufficient information",
                "cannot determine", "not available in the memory",
            ))
        summaries.append({
            "step": step, "questions": len(rows), "canonical_f1": mean(scores),
            "score_buckets": dict(score_buckets),
            "by_qtype": {key: mean(values) for key, values in sorted(by_type.items())},
            "by_conversation": {key: mean(values) for key, values in sorted(by_conv.items())},
            "answer_contract_valid_rate": rate(
                sum(row.get("prediction") not in (None, "") for row in rows), len(rows)
            ),
            "search_evidence_valid_rate": rate(sum(bool(row.get("search_evidence_valid")) for row in rows), len(rows)),
            "search_calls_mean": mean(search_counts),
            "prediction_to_gold_token_ratio_mean": mean(verbosity_ratios),
            "abstention_rate": rate(abstentions, len(rows)),
            "post_retrieval_synthesis_rate": rate(
                sum(bool(row.get("post_retrieval_synthesis_used")) for row in rows), len(rows)
            ),
        })
    first_step, last_step = min(by_step), max(by_step)
    first = {validation_key(row): row for row in by_step[first_step]}
    last = {validation_key(row): row for row in by_step[last_step]}
    changes = []
    for key in first.keys() & last.keys():
        before = number(first[key].get("score_canonical")) or 0.0
        after = number(last[key].get("score_canonical")) or 0.0
        changes.append((after - before, {
            "conversation": key[0], "question": key[1], "qtype": last[key].get("qtype"),
            "gold": last[key].get("gold"), "prediction_first": first[key].get("prediction"),
            "prediction_last": last[key].get("prediction"), "f1_first": before,
            "f1_last": after, "delta": after - before,
        }))
    changes.sort(key=lambda item: item[0])
    return {
        "progression": summaries,
        "first_step": first_step,
        "last_step": last_step,
        "mean_question_delta": mean(value for value, _ in changes),
        "improved_questions": sum(value > 0 for value, _ in changes),
        "regressed_questions": sum(value < 0 for value, _ in changes),
        "unchanged_questions": sum(value == 0 for value, _ in changes),
        "largest_regressions": [item for _, item in changes[:12]],
        "largest_improvements": [item for _, item in reversed(changes[-12:])],
        "failure_ownership": summarize_validation_ownership(run_dir, by_step),
        "memory_snapshots": summarize_memory_snapshots(
            (run_dir / "val").glob("step_*_memory.json")
        ),
    }


def summarize_prefix(run_dir: Path) -> dict[str, Any]:
    counts = Counter()
    reasons = Counter()
    by_step: dict[int, Counter] = defaultdict(Counter)
    tokens: list[float] = []
    entries: list[float] = []
    coverage: list[float] = []
    for row in jsonl((run_dir / "prefix_refresh_trajectories").glob("step_*.jsonl")):
        counts["records"] += 1
        step = int(row.get("step", -1))
        for key in ("selected_for_cache", "cache_retained", "candidate_selected"):
            flag = bool(row.get(key))
            counts[key] += flag
            by_step[step][key] += flag
        reason = str(row.get("candidate_rejection_reason") or "none")
        reasons[reason] += 1
        by_step[step][f"reason:{reason}"] += 1
        for field, sink in (
            ("memory_tokens", tokens), ("memory_entries", entries),
            ("emitted_source_span_coverage", coverage),
        ):
            value = number(row.get(field))
            if value is not None:
                sink.append(value)
    total = counts["records"]
    return {
        "counts": dict(counts),
        "selected_for_cache_rate": rate(counts["selected_for_cache"], total),
        "cache_retained_rate": rate(counts["cache_retained"], total),
        "rejection_reasons": dict(reasons),
        "memory_tokens_mean": mean(tokens),
        "memory_entries_mean": mean(entries),
        "emitted_source_span_coverage_mean": mean(coverage),
        "by_step": {str(step): dict(values) for step, values in sorted(by_step.items())},
        "memory_snapshots": summarize_memory_snapshots(
            (run_dir / "prefix_refresh_trajectories").glob("step_*_memory.json")
        ),
    }


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def markdown(report: dict[str, Any]) -> str:
    curves = report["curves"]
    proposer = report["proposer"]
    writer = report["self_play"]["writer"]
    solver = report["self_play"]["solver"]
    prefix = report["prefix"]
    validation = report["validation"]
    lines = [
        f"# Hill-climb audit: {report['run_name']}", "",
        f"Generated: {report['audited_at_utc']}", "",
        "## Outcome", "",
        f"- Completed artifact step: {fmt(curves.get('last_step'))}",
        f"- Validation F1: {fmt(curves.get('final_validation_f1'))}; peak {fmt(curves.get('peak_validation_f1'))}",
        f"- Question-level mean first-to-last delta: {fmt(validation.get('mean_question_delta'))}",
        f"- Improved/regressed/unchanged validation questions: {validation.get('improved_questions', 0)}/{validation.get('regressed_questions', 0)}/{validation.get('unchanged_questions', 0)}", "",
        "## Writer", "",
        f"- Reward mean: {fmt(writer.get('reward_mean'))}",
        f"- Contract-valid / parse-error / invalid-op rates: {fmt(writer.get('contract_valid_rate'))} / {fmt(writer.get('parse_error_rate'))} / {fmt(writer.get('invalid_ops_rate'))}",
        f"- Positive reward despite invalid contract: {fmt(writer.get('positive_reward_invalid_contract_rate'))}",
        f"- Mean response tokens / emitted operations: {fmt(writer.get('response_tokens_mean'))} / {fmt(writer.get('operations_emitted_mean'))}",
        f"- Parsed operation totals (ADD/UPDATE/DELETE): {writer.get('operation_types', {}).get('add', 0)}/{writer.get('operation_types', {}).get('update', 0)}/{writer.get('operation_types', {}).get('delete', 0)}", "",
        "## Proposer", "",
        f"- Candidate valid / solver-selected / trainable rates: {fmt(proposer.get('rates', {}).get('valid'))} / {fmt(proposer.get('rates', {}).get('selected_for_solver'))} / {fmt(proposer.get('rates', {}).get('proposer_trainable'))}",
        f"- Reward mean / nonzero rate: {fmt(proposer.get('reward_mean'))} / {fmt(proposer.get('reward_nonzero_rate'))}",
        f"- Nonzero-reward but untrainable rate: {fmt(proposer.get('rates', {}).get('nonzero_reward_untrainable'))}",
        f"- Exact normalized duplicate-instance rate: {fmt(proposer.get('exact_normalized_question_duplicate_instance_rate'))}",
        f"- Cross-evidence question / answer-collision instance rates: {fmt(proposer.get('cross_evidence_question_collision_instance_rate'))} / {fmt(proposer.get('cross_evidence_answer_collision_instance_rate'))}",
        f"- Collision / non-collision reward means: {fmt(proposer.get('cross_evidence_collision_reward_mean'))} / {fmt(proposer.get('noncollision_reward_mean'))}",
        f"- Writer-support tiers from actual branches: `{json.dumps(proposer.get('writer_support_tiers', {}), sort_keys=True)}`",
        f"- Per-type generation/admission funnel: `{json.dumps(proposer.get('qtype_funnel', {}), sort_keys=True)}`",
        f"- Reject stages: `{json.dumps(proposer.get('reject_stages', {}), sort_keys=True)}`", "",
        "## Solver", "",
        f"- Training policy reward/F1 mean: {fmt(solver.get('policy_reward_mean'))}",
        f"- Answer-contract / search-evidence-valid rates: {fmt(solver.get('answer_contract_valid_rate'))} / {fmt(solver.get('search_evidence_valid_rate'))}",
        f"- Zero reward / wasted-search trajectory rates: {fmt(solver.get('zero_reward_rate'))} / {fmt(solver.get('wasted_search_trajectory_rate'))}",
        f"- Per-type reward: `{json.dumps(solver.get('by_qtype_reward_mean', {}), sort_keys=True)}`", "",
        "## Validation failure ownership", "",
        f"- Final snapshot: `{json.dumps(validation.get('failure_ownership', {}).get('final', {}), sort_keys=True)}`", "",
        "## Prefix memory", "",
        f"- Selected / incumbent-retained rates: {fmt(prefix.get('selected_for_cache_rate'))} / {fmt(prefix.get('cache_retained_rate'))}",
        f"- Rejection reasons: `{json.dumps(prefix.get('rejection_reasons', {}), sort_keys=True)}`",
        f"- Mean entries / tokens / emitted-span coverage: {fmt(prefix.get('memory_entries_mean'))} / {fmt(prefix.get('memory_tokens_mean'))} / {fmt(prefix.get('emitted_source_span_coverage_mean'))}",
        f"- Installed snapshot progression: `{json.dumps(prefix.get('memory_snapshots', {}).get('progression', []), sort_keys=True)}`", "",
        "## Required manual inspection", "",
        "The companion JSON contains the highest/lowest writer, proposer, and solver reward examples and the largest validation regressions/improvements. Inspect those examples before promotion; this automated report describes symptoms but does not infer a causal winner.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output_dir or run_dir / "hillclimb_audit").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "audited_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "curves": summarize_curves(run_dir),
        "proposer": summarize_proposer(run_dir),
        "self_play": summarize_trajectories(run_dir),
        "prefix": summarize_prefix(run_dir),
        "validation": summarize_validation(run_dir),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "audit.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({
        "run_name": report["run_name"],
        "last_step": report["curves"].get("last_step"),
        "final_validation_f1": report["curves"].get("final_validation_f1"),
        "audit_json": str(output_dir / "audit.json"),
        "audit_md": str(output_dir / "audit.md"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
