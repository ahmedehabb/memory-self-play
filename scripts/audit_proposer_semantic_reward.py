#!/usr/bin/env python3
"""Frozen-judge audit of lexical proposer difficulty on stored trajectories.

This tool never changes training rewards.  It prepares unique
(question, proposed answer, downstream prediction) triples, judges semantic
answer equivalence through a versioned OpenAI-compatible endpoint, validates
the judge on transparent controls, and compares lexical and semantic candidate
rankings.  Re-running is resumable by stable pair ID.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from openai import OpenAI


PROMPT_VERSION = "semantic-answer-equivalence-v1"
VERDICT_RE = re.compile(r"<answer>\s*(Correct|Incorrect)\s*</answer>", re.I)

SYSTEM = (
    "You are a frozen evaluator of answer meaning. Follow the supplied answer-"
    "comparison contract exactly and do not solve a different task."
)
TEMPLATE = (
    "Decide whether the observed answer gives the same complete factual answer "
    "to the question as the authoritative reference answer. Judge the answers as "
    "fills for the question, not as standalone sentences. Allow harmless "
    "paraphrases, equivalent date/number formats, reordered list items, and extra "
    "explanation that does not change the answer. Mark Incorrect for a different "
    "entity, event, date, count, relation, polarity, an omitted component explicitly "
    "requested by the question, an answer-changing addition, or Unknown versus a "
    "substantive reference. Do not require lexical overlap.\n\n"
    "Question: {question}\n"
    "Authoritative reference answer: {reference}\n"
    "Observed answer: {prediction}\n\n"
    "Return exactly <answer>Correct</answer> or <answer>Incorrect</answer>."
)


CONTROLS = [
    ("What city did Lee visit?", "Paris", "Paris, France", "correct"),
    ("When was the meeting?", "16 December 2022", "December 16, 2022", "correct"),
    ("Which two activities did Lee start?", "swimming and yoga", "swimming", "incorrect"),
    ("What pet does Lee have?", "a dog", "a cat", "incorrect"),
    ("What did the funding enable?", "repairs and renovations", "Repairs and renovations, making the school safer", "correct"),
    ("Where does Lee live?", "New York City", "NYC", "correct"),
    ("How many dogs does Lee have?", "two", "2", "correct"),
    ("What are the dogs' names?", "Poppy and Daisy", "Daisy and Poppy", "correct"),
    ("Which city did Lee visit most recently?", "Rome", "Paris", "incorrect"),
    ("Which book did Lee buy?", "The Great Gatsby", "Gatsby", "correct"),
    ("Why did Lee start painting?", "to relax", "because it helped Lee unwind", "correct"),
    ("What did Lee buy?", "a vintage camera", "a camera", "correct"),
    ("What did Lee buy?", "a camera", "a camera and a bicycle", "incorrect"),
    ("Did Lee attend the workshop?", "yes", "no", "incorrect"),
    ("When did Lee attend the workshop?", "11 May 2023", "Unknown", "incorrect"),
]


def _stable_id(question: str, reference: str, prediction: str) -> str:
    value = json.dumps([question, reference, prediction], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _iter_records(patterns: Iterable[str]) -> Iterable[tuple[str, dict]]:
    paths: list[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    for path in sorted(set(paths)):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield path, json.loads(line)


def prepare(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs: dict[str, dict] = {}
    occurrences = 0
    candidates = 0
    for path, record in _iter_records(args.inputs):
        branches = record.get("downstream_branches") or []
        if not branches:
            continue
        candidates += 1
        question = str(record.get("question") or "").strip()
        reference = str(record.get("proposed_answer") or "").strip()
        if not question or not reference:
            continue
        for branch in branches:
            prediction = str(branch.get("prediction") or "").strip()
            if not prediction:
                continue
            pair_id = _stable_id(question, reference, prediction)
            pairs.setdefault(pair_id, {
                "pair_id": pair_id,
                "question": question,
                "reference": reference,
                "prediction": prediction,
                "qtype": record.get("qtype"),
                "lexical_token_f1": branch.get("lexical_token_f1", branch.get("token_f1")),
                "prompt_version": PROMPT_VERSION,
                "first_source": path,
            })
            occurrences += 1
    with output.open("w", encoding="utf-8") as handle:
        for pair_id in sorted(pairs):
            handle.write(json.dumps(pairs[pair_id], ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(output), "files": len(set(p for p, _ in _iter_records(args.inputs))),
        "candidates_with_branches": candidates, "branch_occurrences": occurrences,
        "unique_pairs": len(pairs), "prompt_version": PROMPT_VERSION,
    }, sort_keys=True))


def prepare_gate_a(args: argparse.Namespace) -> None:
    """Prepare privileged-evidence predictions retained by Gate A.

    These are deliberately separate from downstream memory branches: they
    estimate answerability ``a``, while downstream pairs estimate ``m`` and
    ``m_sup``.  A shared stable ID still permits harmless judge-result reuse.
    """
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs: dict[str, dict] = {}
    occurrences = 0
    candidates = 0
    files: set[str] = set()
    for path, record in _iter_records(args.inputs):
        gate_a = (record.get("precomputed_verifier_outputs") or {}).get("A_grounding") or {}
        predictions = gate_a.get("solver_predictions") or []
        question = str(record.get("question") or "").strip()
        reference = str(record.get("proposed_answer") or "").strip()
        if not predictions or not question or not reference:
            continue
        candidates += 1
        files.add(path)
        lexical = gate_a.get("empirical_canonical_f1_samples") or gate_a.get("empirical_f1_samples") or []
        for index, prediction_value in enumerate(predictions):
            prediction = str(prediction_value or "").strip()
            if not prediction:
                continue
            pair_id = _stable_id(question, reference, prediction)
            pairs.setdefault(pair_id, {
                "pair_id": pair_id,
                "question": question,
                "reference": reference,
                "prediction": prediction,
                "qtype": record.get("qtype"),
                "lexical_token_f1": lexical[index] if index < len(lexical) else gate_a.get("empirical_f1"),
                "prompt_version": PROMPT_VERSION,
                "source_kind": "gate_a_privileged_evidence",
                "first_source": path,
            })
            occurrences += 1
    with output.open("w", encoding="utf-8") as handle:
        for pair_id in sorted(pairs):
            handle.write(json.dumps(pairs[pair_id], ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(output), "files": len(files), "candidates_with_gate_a": candidates,
        "gate_a_occurrences": occurrences, "unique_pairs": len(pairs),
        "prompt_version": PROMPT_VERSION,
    }, sort_keys=True))


def prepare_verifiers(args: argparse.Namespace) -> None:
    """Prepare stored full-corpus (B) and leave-one-span-out (MH) answers."""
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs: dict[str, dict] = {}
    occurrences = Counter()
    for path, record in _iter_records(args.inputs):
        pre = record.get("precomputed_verifier_outputs") or {}
        question = str(record.get("question") or "").strip()
        reference = str(record.get("proposed_answer") or "").strip()
        if not question or not reference:
            continue
        sources = []
        b = pre.get("B_full_corpus_consistency") or {}
        for index, prediction in enumerate(b.get("solver_predictions") or []):
            lexical = b.get("empirical_canonical_f1_samples") or b.get("empirical_f1_samples") or []
            sources.append(("gate_b_full_corpus", prediction, lexical[index] if index < len(lexical) else b.get("empirical_f1")))
        mh = pre.get("MH_leave_one_out") or {}
        for ablation_index, ablation in enumerate(mh.get("ablations") or []):
            lexical = ablation.get("empirical_canonical_f1_samples") or ablation.get("empirical_f1_samples") or []
            for index, prediction in enumerate(ablation.get("solver_predictions") or []):
                sources.append((f"gate_mh_ablation_{ablation_index}", prediction, lexical[index] if index < len(lexical) else ablation.get("empirical_f1")))
        for kind, prediction_value, lexical_f1 in sources:
            prediction = str(prediction_value or "").strip()
            if not prediction:
                continue
            pair_id = _stable_id(question, reference, prediction)
            if pair_id not in pairs:
                pairs[pair_id] = {
                    "pair_id": pair_id, "question": question, "reference": reference,
                    "prediction": prediction, "qtype": record.get("qtype"),
                    "lexical_token_f1": lexical_f1, "prompt_version": PROMPT_VERSION,
                    "source_kinds": [kind], "first_source": path,
                }
            elif kind not in pairs[pair_id]["source_kinds"]:
                pairs[pair_id]["source_kinds"].append(kind)
            occurrences[kind.split("_")[1]] += 1
    with output.open("w", encoding="utf-8") as handle:
        for pair_id in sorted(pairs):
            handle.write(json.dumps(pairs[pair_id], ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(output), "unique_pairs": len(pairs),
        "occurrences": dict(occurrences), "prompt_version": PROMPT_VERSION,
    }, sort_keys=True))


def _call_one(base_urls: list[str], model: str, row: dict, timeout: float, max_tokens: int) -> dict:
    endpoint = base_urls[int(row["pair_id"][:8], 16) % len(base_urls)]
    client = OpenAI(base_url=endpoint, api_key="none", timeout=timeout, max_retries=2)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(
                    question=row["question"], reference=row["reference"], prediction=row["prediction"],
                )},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            seed=int(row["pair_id"][8:16], 16) & 0x7FFFFFFF,
            extra_body={
                "top_k": -1,
                "repetition_penalty": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        raw = str(response.choices[0].message.content or "")
        match = VERDICT_RE.search(raw)
        return {
            **row,
            "verdict": match.group(1).lower() if match else "inconclusive",
            "raw_judge_response": raw,
            "finish_reason": response.choices[0].finish_reason,
            "endpoint": endpoint,
            "latency_s": time.monotonic() - started,
            "judge_model": model,
        }
    except Exception as exc:
        return {
            **row, "verdict": "error", "error": f"{type(exc).__name__}: {exc}",
            "endpoint": endpoint, "latency_s": time.monotonic() - started,
            "judge_model": model,
        }
    finally:
        client.close()


def judge(args: argparse.Namespace) -> None:
    base_urls = [x.strip().rstrip("/") for x in args.base_urls.split(",") if x.strip()]
    if not base_urls:
        raise SystemExit("--base-urls must contain at least one endpoint")
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    if output.exists():
        for line in output.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec.get("verdict") in {"correct", "incorrect"}:
                    completed[rec["pair_id"]] = rec
    pending = [row for row in rows if row["pair_id"] not in completed]
    mode = "a" if output.exists() else "w"
    counts = Counter(rec["verdict"] for rec in completed.values())
    with output.open(mode, encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(
                _call_one, base_urls, args.model, row, args.timeout, args.max_tokens,
            ) for row in pending]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                rec = future.result()
                counts[rec["verdict"]] += 1
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
                if index % 100 == 0:
                    print(json.dumps({"new_completed": index, "pending_total": len(pending), "verdicts": counts}))
    print(json.dumps({"output": str(output), "prior_completed": len(completed), "new": len(pending), "verdicts": counts}, default=dict))


def write_controls(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for i, (q, a, p, expected) in enumerate(CONTROLS):
            pair_id = _stable_id(q, a, p)
            handle.write(json.dumps({
                "pair_id": pair_id, "control_idx": i, "question": q, "reference": a,
                "prediction": p, "expected": expected, "prompt_version": PROMPT_VERSION,
            }, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "controls": len(CONTROLS)}))


def validate_controls(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    decisive = [r for r in rows if r.get("verdict") in {"correct", "incorrect"}]
    correct = sum(r.get("verdict") == r.get("expected") for r in decisive)
    accuracy = correct / len(rows) if rows else 0.0
    print(json.dumps({
        "controls": len(rows), "decisive": len(decisive), "correct": correct,
        "accuracy_all": accuracy,
        "failures": [{k: r.get(k) for k in ("question", "reference", "prediction", "expected", "verdict", "raw_judge_response")} for r in rows if r.get("verdict") != r.get("expected")],
    }, ensure_ascii=False))
    if len(decisive) != len(rows) or accuracy < args.min_accuracy:
        raise SystemExit(2)


def _rank(values: list[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = _rank(xs), _rank(ys)
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(args: argparse.Namespace) -> None:
    judgments: dict[str, dict] = {}
    for pattern in args.judgments:
        for path in glob.glob(pattern):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    judgments[rec["pair_id"]] = rec
    pair_flip = Counter()
    for rec in judgments.values():
        f1 = float(rec.get("lexical_token_f1") or 0.0)
        semantic = rec.get("verdict") == "correct"
        pair_flip[(f1 >= 0.5, semantic)] += 1

    candidates_out = []
    missing = 0
    missing_gate_a = 0
    for path, record in _iter_records(args.inputs):
        branches = record.get("downstream_branches") or []
        if not branches:
            continue
        question = str(record.get("question") or "").strip()
        reference = str(record.get("proposed_answer") or "").strip()
        gate_a = (record.get("precomputed_verifier_outputs") or {}).get("A_grounding") or {}
        a_values = []
        for prediction_value in gate_a.get("solver_predictions") or []:
            prediction = str(prediction_value or "").strip()
            verdict = judgments.get(_stable_id(question, reference, prediction))
            if verdict is None or verdict.get("verdict") not in {"correct", "incorrect"}:
                missing_gate_a += 1
            else:
                a_values.append(float(verdict.get("verdict") == "correct"))
        answerability_a = statistics.mean(a_values) if a_values else None
        judged_branches = []
        for pos, branch in enumerate(branches):
            prediction = str(branch.get("prediction") or "").strip()
            rec = judgments.get(_stable_id(question, reference, prediction))
            if rec is None or rec.get("verdict") not in {"correct", "incorrect"}:
                missing += 1
                continue
            judged_branches.append((pos, branch, rec.get("verdict") == "correct"))
        supported = [(pos, b, sem) for pos, b, sem in judged_branches if int(b.get("judge_memory_sufficient", 0)) == 1]
        end_to_end_m = statistics.mean(float(sem) for _, _, sem in judged_branches) if judged_branches else None
        lexical_s = statistics.mean(float(b.get("lexical_token_f1", b.get("token_f1", 0.0))) for _, b, _ in supported) if supported else None
        semantic_s = statistics.mean(float(sem) for _, _, sem in supported) if supported else None
        lexical_d = 4.0 * lexical_s * (1.0 - lexical_s) if lexical_s is not None else None
        semantic_d = 4.0 * semantic_s * (1.0 - semantic_s) if semantic_s is not None else None
        by_writer: dict[int, list[dict]] = defaultdict(list)
        for branch in branches:
            by_writer[int(branch.get("writer_idx", -1))].append(branch)
        z = statistics.mean(float(any(int(b.get("judge_memory_sufficient", 0)) == 1 for b in bs)) for bs in by_writer.values()) if by_writer else None
        solver_frontier_reward = (
            answerability_a * semantic_d
            if answerability_a is not None and semantic_d is not None else None
        )
        writer_gap_reward_witnessed = (
            answerability_a * (1.0 - z)
            if answerability_a is not None and z is not None and 0.0 < z < 1.0
            else 0.0 if answerability_a is not None and z == 1.0
            else None
        )
        system_regret = (
            max(0.0, answerability_a - end_to_end_m)
            if answerability_a is not None and end_to_end_m is not None else None
        )
        # Independent half-batches within every writer give a direct reward-rank
        # stability diagnostic without pretending they are extra writers.
        halves = [[], []]
        per_writer_seen = Counter()
        for _, branch, sem in supported:
            writer = int(branch.get("writer_idx", -1))
            half = per_writer_seen[writer] % 2
            per_writer_seen[writer] += 1
            halves[half].append(float(sem))
        half_d = []
        for vals in halves:
            s = statistics.mean(vals) if vals else None
            half_d.append(4.0 * s * (1.0 - s) if s is not None else None)
        candidates_out.append({
            "source": path, "step": record.get("step"), "stream_id": record.get("stream_id"),
            "candidate_idx": record.get("candidate_idx"), "qtype": record.get("qtype"),
            "question": question, "reference": reference,
            "current_reward": record.get("proposer_reward"), "current_reason": record.get("proposer_reward_reason"),
            "supported_branch_n": len(supported), "writer_support_fraction_derived": z,
            "answerability_a": answerability_a, "end_to_end_m": end_to_end_m,
            "lexical_s": lexical_s, "semantic_m_sup": semantic_s,
            "lexical_difficulty": lexical_d, "semantic_difficulty": semantic_d,
            "solver_frontier_reward": solver_frontier_reward,
            "writer_gap_reward_witnessed": writer_gap_reward_witnessed,
            "system_regret_diagnostic": system_regret,
            "semantic_half_difficulty_a": half_d[0], "semantic_half_difficulty_b": half_d[1],
        })
    comparable = [r for r in candidates_out if r["lexical_difficulty"] is not None and r["semantic_difficulty"] is not None]
    stable = [r for r in comparable if r["semantic_half_difficulty_a"] is not None and r["semantic_half_difficulty_b"] is not None]
    lexical = [r["lexical_difficulty"] for r in comparable]
    semantic = [r["semantic_difficulty"] for r in comparable]
    n_top = max(1, math.ceil(0.1 * len(comparable)))
    top_l = {id(r) for r in sorted(comparable, key=lambda x: x["lexical_difficulty"], reverse=True)[:n_top]}
    top_s = {id(r) for r in sorted(comparable, key=lambda x: x["semantic_difficulty"], reverse=True)[:n_top]}
    summary = {
        "prompt_version": PROMPT_VERSION,
        "judged_unique_pairs": len(judgments),
        "judgment_verdicts": Counter(r.get("verdict") for r in judgments.values()),
        "branch_threshold_vs_semantic": {f"lexical_ge_0.5={k[0]},semantic_correct={k[1]}": v for k, v in pair_flip.items()},
        "candidate_records": len(candidates_out), "comparable_supported_candidates": len(comparable),
        "missing_or_inconclusive_branch_occurrences": missing,
        "missing_or_inconclusive_gate_a_occurrences": missing_gate_a,
        "lexical_semantic_difficulty_spearman": _spearman(lexical, semantic),
        "top_decile_overlap_fraction": len(top_l & top_s) / n_top if comparable else None,
        "semantic_split_half_reward_rank_spearman": _spearman(
            [r["semantic_half_difficulty_a"] for r in stable],
            [r["semantic_half_difficulty_b"] for r in stable],
        ),
        "split_half_comparable_candidates": len(stable),
        "objective_complete_candidates": sum(
            r["answerability_a"] is not None
            and r["end_to_end_m"] is not None
            and r["semantic_m_sup"] is not None
            and r["writer_support_fraction_derived"] is not None
            for r in candidates_out
        ),
        "writer_support_tiers": {
            "z_eq_0": sum(r["writer_support_fraction_derived"] == 0.0 for r in candidates_out),
            "z_between_0_and_1": sum(
                r["writer_support_fraction_derived"] is not None
                and 0.0 < r["writer_support_fraction_derived"] < 1.0
                for r in candidates_out
            ),
            "z_eq_1": sum(r["writer_support_fraction_derived"] == 1.0 for r in candidates_out),
        },
        "objective_rank_spearman": {},
        "by_qtype": {},
    }
    complete = [
        r for r in candidates_out
        if r["lexical_difficulty"] is not None
        and r["solver_frontier_reward"] is not None
        and r["system_regret_diagnostic"] is not None
    ]
    rank_fields = [
        "lexical_difficulty", "semantic_difficulty", "solver_frontier_reward",
        "system_regret_diagnostic",
    ]
    for left in rank_fields:
        for right in rank_fields:
            if left < right:
                summary["objective_rank_spearman"][f"{left}__vs__{right}"] = _spearman(
                    [r[left] for r in complete], [r[right] for r in complete]
                )
    for qtype in sorted({str(r["qtype"]) for r in comparable}):
        subset = [r for r in comparable if str(r["qtype"]) == qtype]
        summary["by_qtype"][qtype] = {
            "n": len(subset),
            "lexical_s_mean": statistics.mean(r["lexical_s"] for r in subset),
            "semantic_s_mean": statistics.mean(r["semantic_m_sup"] for r in subset),
            "lexical_difficulty_mean": statistics.mean(r["lexical_difficulty"] for r in subset),
            "semantic_difficulty_mean": statistics.mean(r["semantic_difficulty"] for r in subset),
            "difficulty_spearman": _spearman(
                [r["lexical_difficulty"] for r in subset],
                [r["semantic_difficulty"] for r in subset],
            ),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "candidates": candidates_out}, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=dict))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare)
    p = sub.add_parser("write-controls")
    p.add_argument("--output", required=True)
    p.set_defaults(func=write_controls)
    p = sub.add_parser("prepare-gate-a")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare_gate_a)
    p = sub.add_parser("prepare-verifiers")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare_verifiers)
    p = sub.add_parser("judge")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base-urls", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.set_defaults(func=judge)
    p = sub.add_parser("validate-controls")
    p.add_argument("--input", required=True)
    p.add_argument("--min-accuracy", type=float, default=0.9)
    p.set_defaults(func=validate_controls)
    p = sub.add_parser("summarize")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--judgments", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
