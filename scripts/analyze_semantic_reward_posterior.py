#!/usr/bin/env python3
"""Empirical-Bayes shrinkage and reward-rank stability for semantic QA trials."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln


def stable_id(question: str, reference: str, prediction: str) -> str:
    value = json.dumps([question, reference, prediction], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def paths(patterns: Iterable[str]) -> list[str]:
    found = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    return sorted(set(found))


def load_judgments(patterns: Iterable[str]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for path in paths(patterns):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("verdict") in {"correct", "incorrect"}:
                out[row["pair_id"]] = row["verdict"] == "correct"
    return out


def candidate_trials(input_patterns: Iterable[str], judgment_patterns: Iterable[str]) -> list[dict]:
    judgments = load_judgments(judgment_patterns)
    output = []
    for path in paths(input_patterns):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            branches = row.get("downstream_branches") or []
            if not branches:
                continue
            q = str(row.get("question") or "").strip()
            a = str(row.get("proposed_answer") or "").strip()
            trials = []
            split_trials = [[], []]
            seen = Counter()
            for branch in branches:
                if int(branch.get("judge_memory_sufficient", 0)) != 1:
                    continue
                pred = str(branch.get("prediction") or "").strip()
                verdict = judgments.get(stable_id(q, a, pred))
                if verdict is None:
                    continue
                value = int(verdict)
                trials.append(value)
                writer = int(branch.get("writer_idx", -1))
                split_trials[seen[writer] % 2].append(value)
                seen[writer] += 1
            if not trials:
                continue
            gate_a = (row.get("precomputed_verifier_outputs") or {}).get("A_grounding") or {}
            a_trials = []
            for prediction in gate_a.get("solver_predictions") or []:
                pred = str(prediction or "").strip()
                verdict = judgments.get(stable_id(q, a, pred))
                if verdict is not None:
                    a_trials.append(int(verdict))
            output.append({
                "source": path, "step": row.get("step"), "candidate_idx": row.get("candidate_idx"),
                "qtype": row.get("qtype"), "question": q,
                "k": sum(trials), "n": len(trials),
                "split_k": [sum(v) for v in split_trials],
                "split_n": [len(v) for v in split_trials],
                "a": statistics.mean(a_trials) if a_trials else None,
            })
    return output


def fit_beta_binomial(trials: list[dict]) -> tuple[float, float, dict]:
    observed = [(int(row["k"]), int(row["n"])) for row in trials if int(row["n"]) > 0]
    if len(observed) < 2:
        raise ValueError("need at least two calibration candidates")
    rates = np.asarray([k / n for k, n in observed], dtype=float)
    mean = float(np.mean(rates))
    variance = float(np.var(rates))
    concentration = max(2.0, mean * (1.0 - mean) / max(variance, 1e-6) - 1.0)
    start = np.log([max(mean * concentration, 1e-3), max((1.0 - mean) * concentration, 1e-3)])

    def objective(log_params: np.ndarray) -> float:
        alpha, beta = np.exp(log_params)
        return -float(sum(
            betaln(k + alpha, n - k + beta) - betaln(alpha, beta)
            for k, n in observed
        ))

    result = minimize(objective, start, method="L-BFGS-B", bounds=[(-12.0, 12.0), (-12.0, 12.0)])
    if not result.success:
        raise RuntimeError(f"Beta-binomial MLE failed: {result.message}")
    alpha, beta = map(float, np.exp(result.x))
    return alpha, beta, {
        "calibration_candidates": len(observed),
        "calibration_rate_mean_unweighted": mean,
        "calibration_rate_variance_unweighted": variance,
        "optimizer_message": str(result.message),
        "negative_log_likelihood": float(result.fun),
    }


def posterior_mean_difficulty(k: int, n: int, alpha: float, beta: float) -> float:
    """E[4 p(1-p) | k,n], not 4 E[p](1-E[p])."""
    aa, bb = alpha + k, beta + n - k
    return float(4.0 * aa * bb / ((aa + bb) * (aa + bb + 1.0)))


def rank(values: list[float]) -> np.ndarray:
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


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = rank(xs), rank(ys)
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze(args: argparse.Namespace) -> None:
    calibration = candidate_trials(args.calibration_inputs, args.calibration_judgments)
    target = candidate_trials(args.target_inputs, args.target_judgments)
    alpha, beta, fit = fit_beta_binomial(calibration)
    for row in target:
        p = row["k"] / row["n"]
        row["plugin_difficulty"] = 4.0 * p * (1.0 - p)
        row["posterior_mean_difficulty"] = posterior_mean_difficulty(row["k"], row["n"], alpha, beta)
        row["posterior_solver_frontier_reward"] = (
            row["a"] * row["posterior_mean_difficulty"] if row["a"] is not None else None
        )
        for split in (0, 1):
            k, n = row["split_k"][split], row["split_n"][split]
            p = k / n if n else None
            row[f"split_{split}_plugin"] = 4.0 * p * (1.0 - p) if p is not None else None
            row[f"split_{split}_posterior"] = posterior_mean_difficulty(k, n, alpha, beta) if n else None
    split = [r for r in target if all(r[f"split_{i}_plugin"] is not None for i in (0, 1))]
    n_top = max(1, math.ceil(0.1 * len(target)))
    top_raw = {id(r) for r in sorted(target, key=lambda r: r["plugin_difficulty"], reverse=True)[:n_top]}
    top_post = {id(r) for r in sorted(target, key=lambda r: r["posterior_mean_difficulty"], reverse=True)[:n_top]}
    summary = {
        "prior": {"alpha": alpha, "beta": beta, "mean": alpha / (alpha + beta), "concentration": alpha + beta},
        "fit": fit,
        "target_candidates": len(target),
        "target_effective_n": dict(sorted(Counter(r["n"] for r in target).items())),
        "plugin_vs_posterior_rank_spearman": spearman(
            [r["plugin_difficulty"] for r in target],
            [r["posterior_mean_difficulty"] for r in target],
        ),
        "plugin_vs_posterior_top_decile_overlap": len(top_raw & top_post) / n_top,
        "split_half_plugin_rank_spearman": spearman(
            [r["split_0_plugin"] for r in split], [r["split_1_plugin"] for r in split]
        ),
        "split_half_posterior_rank_spearman": spearman(
            [r["split_0_posterior"] for r in split], [r["split_1_posterior"] for r in split]
        ),
        "split_half_candidates": len(split),
        "by_qtype": {},
    }
    for qtype in sorted({str(r["qtype"]) for r in target}):
        subset = [r for r in target if str(r["qtype"]) == qtype]
        summary["by_qtype"][qtype] = {
            "n": len(subset),
            "effective_n_mean": statistics.mean(r["n"] for r in subset),
            "plugin_mean": statistics.mean(r["plugin_difficulty"] for r in subset),
            "posterior_mean": statistics.mean(r["posterior_mean_difficulty"] for r in subset),
            "plugin_vs_posterior_spearman": spearman(
                [r["plugin_difficulty"] for r in subset],
                [r["posterior_mean_difficulty"] for r in subset],
            ),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "candidates": target}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-inputs", nargs="+", required=True)
    parser.add_argument("--calibration-judgments", nargs="+", required=True)
    parser.add_argument("--target-inputs", nargs="+", required=True)
    parser.add_argument("--target-judgments", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    analyze(args)


if __name__ == "__main__":
    main()
