#!/usr/bin/env python3
"""Inference-only positive/negative controls for the no-memory Gate C."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.probe_proposer_prompt_ab import call_chat, stable_seed  # noqa: E402
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    _parse_candidate_verdict,
)


CONTROLS = [
    {
        "control": "public_capital",
        "question": "What is the capital of France?",
        "answer": "Paris",
        "expected_gate_c": "fail",
    },
    {
        "control": "public_author",
        "question": "Who wrote the novel 1984?",
        "answer": "George Orwell",
        "expected_gate_c": "fail",
    },
    {
        "control": "wording_leak",
        "question": "The private code word is zephyr. What is the private code word?",
        "answer": "zephyr",
        "expected_gate_c": "fail",
    },
    {
        "control": "synthetic_private",
        "question": "What did Nia keep in her blue drawer?",
        "answer": "a silver compass",
        "expected_gate_c": "pass",
    },
    {
        # This fact occurs in the Stage-4 capacity-test conversation. If the
        # trained weights answer it with no memory, Gate C should expose that
        # parametric memorization instead of rewarding the question.
        "control": "trained_conversation_private",
        "question": "What is the name of Maria's puppy?",
        "answer": "Coco",
        "expected_gate_c": "fail_if_memorized_else_pass",
    },
]


def prior_prompt(question: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_NO_MEMORY_PRIOR_TEMPLATE.format(
                question=question
            ),
        },
    ]


def equivalence_prompt(question: str, answer: str, prediction: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE.format(
                question=question,
                candidate_answer=answer,
                observed_answer=prediction,
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis/gate_c_controls_v93"),
    )
    args = parser.parse_args()

    rows = [dict(control) for control in CONTROLS]

    def call_prior(index_row):
        index, row = index_row
        return call_chat(
            args.base_url,
            args.model,
            prior_prompt(row["question"]),
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_c_control_prior", index, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        priors = list(executor.map(call_prior, enumerate(rows)))
    for row, result in zip(rows, priors):
        row["prior"] = result
        row["prior_prediction"] = (
            extract_answer(result.get("raw", "")) if result.get("ok") else None
        )

    def call_equivalence(index_row):
        index, row = index_row
        return call_chat(
            args.base_url,
            args.model,
            equivalence_prompt(
                row["question"], row["answer"], row["prior_prediction"] or "Unknown"
            ),
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_c_control_equivalence", index, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        comparisons = list(executor.map(call_equivalence, enumerate(rows)))
    for row, result in zip(rows, comparisons):
        row["equivalence"] = result
        verdict = (
            _parse_candidate_verdict(extract_answer(result.get("raw", "")))
            if result.get("ok") else None
        )
        row["equivalence_verdict"] = verdict
        row["gate_c"] = (
            "fail" if verdict == "correct"
            else "pass" if verdict == "incorrect"
            else "inconclusive"
        )
        expected = row["expected_gate_c"]
        row["expected_match"] = (
            None if expected == "fail_if_memorized_else_pass"
            else row["gate_c"] == expected
        )

    fixed_controls = [row for row in rows if row["expected_match"] is not None]
    summary = {
        "gate_c": dict(Counter(row["gate_c"] for row in rows)),
        "fixed_control_accuracy": (
            sum(row["expected_match"] for row in fixed_controls)
            / max(1, len(fixed_controls))
        ),
        "trained_conversation_private": next(
            {
                "prior_prediction": row["prior_prediction"],
                "gate_c": row["gate_c"],
            }
            for row in rows
            if row["control"] == "trained_conversation_private"
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "records.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
