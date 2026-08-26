#!/usr/bin/env python3
"""Inference-only production Gate-B/C audit over saved fresh proposer rows."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    call_chat,
    stable_seed,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    question_requests_time,
    temporal_answer_contract_violation,
)
from quarl.memsp.question_factory import (  # noqa: E402
    render_search_result_json,
    retrieve_audit_spans,
)
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    _gate_answer_scores,
    _parse_candidate_verdict,
)


def load_sessions(path: Path) -> dict[str, list[dict]]:
    import pandas as pd

    frame = pd.read_parquet(path)
    streams = defaultdict(list)
    for row in frame.sort_values("session_idx").itertuples():
        streams[str(row.stream_id)].extend(json.loads(row.sessions))
    return dict(streams)


def window_sessions(task: dict, streams: dict[str, list[dict]]) -> list[dict]:
    all_sessions = streams[str(task["stream_id"])]
    match = re.search(r"::k(\d+)j(\d+)$", str(task["window_id"]))
    if not match:
        raise ValueError(f"cannot parse window id {task['window_id']!r}")
    k, j = int(match.group(1)), int(match.group(2))
    return all_sessions[: k + j]


def direct_answer_prompt(question: str, spans: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE.format(
            information_json=render_search_result_json(spans),
            question=question,
        )},
    ]


def candidate_support_prompt(task: dict, spans: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE.format(
            information_json=render_search_result_json(spans),
            question=task["question"],
            candidate_answer=task["answer"],
        )},
    ]


def no_memory_prompt(question: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_NO_MEMORY_PRIOR_TEMPLATE.format(
            question=question,
        )},
    ]


def answer_equivalence_prompt(task: dict, prediction: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE.format(
            question=task["question"],
            candidate_answer=task["answer"],
            observed_answer=prediction,
        )},
    ]


def duplicate_diagnostics(tasks: list[dict], threshold: float = 0.7) -> dict:
    seen = []
    exact = 0
    near = 0
    groups = []
    for task in tasks:
        normalized = re.sub(r"\W+", " ", task["question"].lower()).strip()
        tokens = set(normalized.split())
        exact_matches = [old for old in seen if old[0] == normalized]
        near_matches = [
            old for old in seen
            if len(tokens & old[1]) / max(1, len(tokens | old[1])) >= threshold
        ]
        exact += bool(exact_matches)
        near += bool(near_matches)
        if exact_matches or near_matches:
            groups.append({
                "question": task["question"],
                "matches": [old[2] for old in near_matches],
            })
        seen.append((normalized, tokens, task["question"]))
    return {
        "threshold": threshold,
        "exact_repeat_rows": exact,
        "near_duplicate_rows": near,
        "examples": groups[:20],
    }


def normalize_qtype(task: dict) -> None:
    """Fill the one legacy probe omission without guessing arbitrary types."""
    if task.get("qtype"):
        return
    if task.get("composition_mode") is not None:
        task["qtype"] = "multi_hop"
        return
    raise ValueError(
        "gate record has no qtype and no multi-hop composition metadata: "
        f"pair_idx={task.get('pair_idx')!r}"
    )


def build_summary(tasks: list[dict], record_sources: list[str]) -> dict:
    summary = {}
    for qtype in sorted({task["qtype"] for task in tasks}):
        rows = [task for task in tasks if task["qtype"] == qtype]
        summary[qtype] = {
            "parsed": len(rows),
            "gate_a": dict(Counter(task.get("gate_a", "not_run") for task in rows)),
            "gate_b": dict(Counter(task["gate_b"] for task in rows)),
            "gate_c": dict(Counter(task["gate_c"] for task in rows)),
            "gate_t": dict(Counter(task["gate_t"] for task in rows)),
            "all_a_b_c_t_pass": sum(
                task.get("gate_a") == "pass"
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                for task in rows
            ),
        }
    summary["duplicate_diagnostic"] = duplicate_diagnostics(tasks)
    summary["scope"] = {
        "records": record_sources,
        "repaired_parse_valid_rows": len(tasks),
        "gate_b_mode": "bounded_full_dialog_candidate_support",
        "gate_c_mode": "candidate_hidden_public_prior_answer_equivalence",
        "gate_d_hard_reject": False,
        "gate_mh_hard_reject": False,
    }
    return summary


def apply_gate_outcomes(task: dict) -> None:
    b_result = task["gate_b_support"]
    b_verdict = (
        _parse_candidate_verdict(extract_answer(b_result.get("raw", "")))
        if b_result.get("ok") else None
    )
    hidden_result = task["gate_b_hidden"]
    hidden_prediction = (
        extract_answer(hidden_result.get("raw", ""))
        if hidden_result.get("ok") else None
    )
    hidden_f1, _, _ = _gate_answer_scores(
        hidden_prediction or "", task["answer"], task["qtype"]
    )
    hidden_exact = hidden_f1 >= 1.0 - 1e-12
    task["gate_b_verdict"] = b_verdict
    task["gate_b_hidden_prediction"] = hidden_prediction
    task["gate_b_hidden_f1"] = hidden_f1
    task["gate_b"] = (
        "pass" if b_verdict == "correct"
        or (b_verdict == "incorrect" and hidden_exact)
        else "fail" if b_verdict == "incorrect"
        else "inconclusive"
    )
    task["gate_b_reason"] = (
        "support_correct" if b_verdict == "correct"
        else "hidden_exact_rescue" if b_verdict == "incorrect" and hidden_exact
        else "support_incorrect" if b_verdict == "incorrect"
        else "verifier_contract_inconclusive"
    )
    c_result = task.get("gate_c_equivalence", {})
    c_verdict = (
        _parse_candidate_verdict(extract_answer(c_result.get("raw", "")))
        if c_result.get("ok") else None
    )
    task["gate_c_equivalence_verdict"] = c_verdict
    # Equivalent prior answer means memory was unnecessary: Gate C fails.
    task["gate_c"] = (
        "fail" if c_verdict == "correct"
        else "pass" if c_verdict == "incorrect"
        else "inconclusive"
    )
    temporal_violation = (
        temporal_answer_contract_violation(
            task["answer"], task.get("selected_spans", [])
        )
        if task["qtype"] == "temporal"
        or question_requests_time(task.get("question", ""))
        else None
    )
    task["gate_t"] = "fail" if temporal_violation is not None else "pass"
    task["gate_t_reason"] = temporal_violation


def write_results(output_dir: Path, tasks: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, action="append")
    parser.add_argument("--base-url")
    parser.add_argument(
        "--summarize-records",
        type=Path,
        help="rebuild per-qtype statistics from already evaluated gate records",
    )
    parser.add_argument("--model", default="trained")
    parser.add_argument("--sessions", type=Path, default=Path("data/streams/locomo_sessions.parquet"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis/proposer_all_gates_v93"),
    )
    args = parser.parse_args()

    if args.summarize_records is not None:
        tasks = [
            json.loads(line)
            for line in args.summarize_records.read_text().splitlines()
            if line.strip()
        ]
        for task in tasks:
            normalize_qtype(task)
            apply_gate_outcomes(task)
        summary = build_summary(tasks, [str(args.summarize_records)])
        write_results(args.output_dir, tasks, summary)
        return
    if not args.records or not args.base_url:
        parser.error("--records and --base-url are required unless --summarize-records is used")

    all_rows = []
    for path in args.records:
        all_rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    # Evaluate the repaired generation arm only. Old-arm A/B numbers belong to
    # the paired prompt comparison, not the acceptance estimate of the new pipeline.
    tasks = [
        row for row in all_rows
        if row.get("arm") == "repaired" and row.get("parse_status") == "parsed"
    ]
    for task in tasks:
        normalize_qtype(task)
    streams = load_sessions(args.sessions)
    requests = []
    for index, task in enumerate(tasks):
        sessions = window_sessions(task, streams)
        corpus_b = retrieve_audit_spans(
            task["question"], task["answer"], task["selected_spans"], sessions
        )
        task["gate_b_corpus_span_ids"] = [span["span_id"] for span in corpus_b]
        requests.extend([
            (index, "gate_b_hidden", direct_answer_prompt(task["question"], corpus_b)),
            (index, "gate_b_support", candidate_support_prompt(task, corpus_b)),
            (index, "gate_c_prior", no_memory_prompt(task["question"])),
        ])

    def invoke(item):
        index, label, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_bc", index, label, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, requests))
    for (index, label, _messages), result in zip(requests, results):
        tasks[index][label] = result

    equivalence = []
    for index, task in enumerate(tasks):
        prior = task["gate_c_prior"]
        prediction = extract_answer(prior.get("raw", "")) if prior.get("ok") else None
        task["gate_c_prior_prediction"] = prediction
        if prediction is not None:
            equivalence.append((index, answer_equivalence_prompt(task, prediction)))

    def invoke_equivalence(item):
        index, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_c_equivalence", index, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        equivalence_results = list(executor.map(invoke_equivalence, equivalence))
    for (index, _messages), result in zip(equivalence, equivalence_results):
        tasks[index]["gate_c_equivalence"] = result

    for task in tasks:
        apply_gate_outcomes(task)

    summary = build_summary(tasks, [str(path) for path in args.records])
    write_results(args.output_dir, tasks, summary)


if __name__ == "__main__":
    main()
