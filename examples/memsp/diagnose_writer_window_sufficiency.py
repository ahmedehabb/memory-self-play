#!/usr/bin/env python3
"""Judge answer coverage and BM25 loss for isolated writer-output JSONL."""

import argparse
import importlib.util
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from quarl.memsp.stage2_prompts import retrieve_entries, solver_view

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("judge", REPO / "quarl/utils/llm_as_a_judge.py")
judge_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge_module)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--judge-url", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--votes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = [json.loads(line) for line in open(args.input)]
    tasks = []
    for row_index, row in enumerate(source):
        for question_index, question in enumerate(row["questions"]):
            tasks.append((row_index, question_index, row, question))
    judge = judge_module.create_sync_llm_judge(
        base_url=args.judge_url, api_key="none", model=args.judge_model
    )

    def assess(task):
        row_index, question_index, row, question = task
        entries = row["memory"] if row["parse"]["contract_valid"] else []
        full = "\n".join(f"- {solver_view(entry)}" for entry in entries) or "(empty)"
        retrieved_entries = retrieve_entries(entries, question["q"], args.topk)
        retrieved = "\n".join(f"- {solver_view(entry)}" for entry in retrieved_entries) or "(empty)"

        def check(memory):
            if memory == "(empty)":
                return False
            result = judge.sufficiency_check(
                memory, question["q"], str(question["a"]),
                n_votes=args.votes, method="direct",
            )
            return bool(result["sufficient"])

        full_pass = check(full)
        retrieved_pass = check(retrieved)
        return {
            "row_index": row_index, "question_index": question_index,
            "stream_id": row["stream_id"], "window_id": row["window_id"],
            "kind": question["kind"], "qtype": question["qtype"],
            "question": question["q"], "answer": question["a"],
            "contract_valid": row["parse"]["contract_valid"],
            "full_pass": full_pass, "retrieved_pass": retrieved_pass,
            "retrieved_ids": [entry["id"] for entry in retrieved_entries],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(assess, tasks))

    def rates(subset):
        n = len(subset)
        return {
            "n": n,
            "full_pass_rate": round(sum(row["full_pass"] for row in subset) / max(1, n), 4),
            "retrieved_pass_rate": round(
                sum(row["retrieved_pass"] for row in subset) / max(1, n), 4
            ),
            "retrieval_only_failure_rate": round(
                sum(row["full_pass"] and not row["retrieved_pass"] for row in subset)
                / max(1, n), 4
            ),
        }

    summary = {"overall": rates(rows), "by_kind": {
        kind: rates([row for row in rows if row["kind"] == kind])
        for kind in sorted({row["kind"] for row in rows})
    }, "contract_invalid_questions": sum(not row["contract_valid"] for row in rows),
       "failure_counts": dict(Counter(
           "writer_or_target" if not row["full_pass"] else "retrieval"
           for row in rows if not row["retrieved_pass"]
       ))}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
