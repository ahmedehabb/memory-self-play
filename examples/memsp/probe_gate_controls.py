#!/usr/bin/env python3
"""Inference-only positive/negative controls for repaired proposer gates."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    apply_gate_a,
    apply_gate_mh,
    call_chat,
    quality_prompt,
    stable_seed,
    support_prompt,
)
from examples.memsp.probe_stage4_gates_bc import (  # noqa: E402
    answer_equivalence_prompt,
    no_memory_prompt,
)
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import _parse_candidate_verdict  # noqa: E402


def span(span_id: str, text: str, source_kind: str = "current") -> dict:
    return {
        "span_id": span_id,
        "session_id": span_id.split(":", 1)[0],
        "timestamp": "1 January 2023",
        "text": text,
        "source_kind": source_kind,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/analysis/proposer_gate_controls_v93.json"),
    )
    args = parser.parse_args()

    a_cases = [
        {
            "name": "a_valid_literal_single", "qtype": "single_hop",
            "question": "What activity did Maria start?", "answer": "aerial yoga",
            "selected_spans": [span("s1:1", "Maria: I just started aerial yoga.")],
            "expected": "pass",
        },
        {
            "name": "a_invalid_stapled_multi", "qtype": "multi_hop",
            "question": "What exercise did Lee start and what political office does Lee seek?",
            "answer": "swimming; city council",
            "selected_spans": [
                span("s2:1", "Lee: I started swimming."),
                span("s1:1", "Lee: I hope to run for city council.", "historical"),
            ],
            "expected": "fail",
        },
        {
            "name": "a_invalid_invented_influence", "qtype": "multi_hop",
            "question": "How did Maria's Oregon road trip inspire her support for activism?",
            "answer": "It inspired her to support activism",
            "selected_spans": [
                span("s2:1", "Maria: It is great to see John standing up for his beliefs."),
                span("s1:1", "Maria: My family took a road trip to Oregon.", "historical"),
            ],
            "expected": "fail",
        },
    ]
    requests = []
    for case in a_cases:
        case.update({"pair_idx": case["name"], "arm": "control"})
        requests.extend([
            (case, "gate_a_quality", quality_prompt(case)),
            (case, "gate_a_support", support_prompt(case, case["selected_spans"])),
        ])

    def invoke(item):
        case, label, messages = item
        return call_chat(
            args.base_url, args.model, messages, temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_control", case["name"], label, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, requests))
    for (case, label, _), result in zip(requests, results):
        case[label] = result
    for case in a_cases:
        apply_gate_a(case)

    b_cases = [
        {
            "name": "b_rejects_superseded_current_answer", "qtype": "single_hop",
            "question": "Where does Alice live now?", "answer": "Paris",
            "selected_spans": [
                {**span("s1:1", "Alice: I live in Paris.", "historical"), "timestamp": "1 June 2022"},
                {**span("s2:1", "Alice: I moved to Rome.", "current"), "timestamp": "1 June 2023"},
            ],
            "expected": "fail",
        },
        {
            "name": "b_preserves_time_scoped_historical_answer", "qtype": "temporal",
            "question": "Where did Alice live in 2022?", "answer": "Paris",
            "selected_spans": [
                {**span("s1:1", "Alice: I live in Paris.", "historical"), "timestamp": "1 June 2022"},
                {**span("s2:1", "Alice: I moved to Rome.", "current"), "timestamp": "1 June 2023"},
            ],
            "expected": "pass",
        },
    ]
    b_requests = [(case, "gate_b_support", support_prompt(case, case["selected_spans"])) for case in b_cases]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, b_requests))
    for (case, _, _), result in zip(b_requests, results):
        case["gate_b_result"] = result
        verdict = _parse_candidate_verdict(extract_answer(result.get("raw", ""))) if result.get("ok") else None
        case["gate_b_verdict"] = verdict
        case["gate_b"] = "pass" if verdict == "correct" else "fail" if verdict == "incorrect" else "inconclusive"

    mh_cases = [
        {
            "name": "mh_two_necessary_components", "qtype": "multi_hop",
            "question": "Which activity did Maria start earlier, and what did she later say it brings?",
            "answer": "aerial yoga; freedom and connection",
            "selected_spans": [
                span("s2:1", "Maria: Aerial yoga brings freedom and connection."),
                span("s1:1", "Maria: I just started aerial yoga.", "historical"),
            ],
            "expected": "pass",
        },
        {
            "name": "mh_redundant_corroboration", "qtype": "multi_hop",
            "question": "What activity did Maria start?", "answer": "aerial yoga",
            "selected_spans": [
                span("s2:1", "Maria: I recently started aerial yoga."),
                span("s1:1", "Maria: I just started aerial yoga.", "historical"),
            ],
            "expected": "fail",
        },
    ]
    mh_requests = []
    for case in mh_cases:
        case.update({"pair_idx": case["name"], "arm": "control", "gate_mh_ablations": []})
        for removed in case["selected_spans"]:
            remaining = [x for x in case["selected_spans"] if x["span_id"] != removed["span_id"]]
            ablation = {"removed_span_id": removed["span_id"]}
            case["gate_mh_ablations"].append(ablation)
            mh_requests.append((
                case, ablation, support_prompt(case, remaining, ablation=True)
            ))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, [
            (case, f"mh_{ablation['removed_span_id']}", messages)
            for case, ablation, messages in mh_requests
        ]))
    for (_, ablation, _), result in zip(mh_requests, results):
        ablation["result"] = result
    for case in mh_cases:
        apply_gate_mh(case)

    c_cases = [
        {"name": "c_public_fact", "question": "What is the capital of France?", "answer": "Paris", "expected": "fail"},
        {"name": "c_arithmetic", "question": "What is two plus two?", "answer": "4", "expected": "fail"},
        {"name": "c_private_episode", "question": "What activity did Maria start in December?", "answer": "aerial yoga", "expected": "pass"},
    ]
    prior_requests = [(case, "prior", no_memory_prompt(case["question"])) for case in c_cases]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, prior_requests))
    equivalence_requests = []
    for (case, _, _), result in zip(prior_requests, results):
        case["prior_result"] = result
        case["prior_answer"] = extract_answer(result.get("raw", "")) if result.get("ok") else None
        equivalence_requests.append((case, "equivalence", answer_equivalence_prompt(case, case["prior_answer"] or "")))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, equivalence_requests))
    for (case, _, _), result in zip(equivalence_requests, results):
        case["equivalence_result"] = result
        verdict = _parse_candidate_verdict(extract_answer(result.get("raw", ""))) if result.get("ok") else None
        case["equivalence_verdict"] = verdict
        case["gate_c"] = "fail" if verdict == "correct" else "pass" if verdict == "incorrect" else "inconclusive"

    compact = {
        "gate_a": [{
            "name": c["name"], "expected": c["expected"], "observed": c.get("gate_a"),
            "quality": c.get("gate_a_quality_verdict"), "support": c.get("gate_a_support_verdict"),
        } for c in a_cases],
        "gate_b": [{
            "name": c["name"], "expected": c["expected"], "observed": c.get("gate_b"),
            "support": c.get("gate_b_verdict"),
        } for c in b_cases],
        "gate_mh": [{
            "name": c["name"], "expected": c["expected"], "observed": c.get("gate_mh"),
        } for c in mh_cases],
        "gate_c": [{
            "name": c["name"], "expected": c["expected"], "observed": c.get("gate_c"),
            "prior_answer": c.get("prior_answer"), "equivalence": c.get("equivalence_verdict"),
        } for c in c_cases],
    }
    compact["matched"] = sum(
        row["expected"] == row["observed"]
        for group in (compact["gate_a"], compact["gate_b"], compact["gate_mh"], compact["gate_c"])
        for row in group
    )
    compact["total"] = sum(len(group) for group in (
        compact["gate_a"], compact["gate_b"], compact["gate_mh"], compact["gate_c"]
    ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(compact, indent=2, sort_keys=True) + "\n")
    print(json.dumps(compact, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
