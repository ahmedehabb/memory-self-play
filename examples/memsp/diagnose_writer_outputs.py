#!/usr/bin/env python3
"""Generate writer outputs in isolation and preserve every contract/application decision."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.memory_budget import (  # noqa: E402
    default_actor_tokenizer_path, load_actor_tokenizer, token_counter,
)
from quarl.memsp.stage2_prompts import apply_ops_locally, parse_ops, solver_view  # noqa: E402
from quarl.memsp.writer_env import strip_leading_think  # noqa: E402


def plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(REPO / "data/streams/stage4_simple_writer_val.parquet"))
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", default=default_actor_tokenizer_path(),
                   help="the actor checkpoint whose tokenizer the memory store counts with")
    args = p.parse_args()
    # 2026-10-16 (memory store audit): the store's count, never word counts.
    count_tokens = token_counter(load_actor_tokenizer(args.tokenizer))

    frame = pd.read_parquet(args.data).sample(
        n=min(args.samples, len(pd.read_parquet(args.data))), random_state=args.seed
    )
    rows = [row.to_dict() for _, row in frame.iterrows()]
    client = OpenAI(base_url=args.base_url, api_key="none", timeout=180, max_retries=2)

    def run(row):
        messages = [{"role": item["role"], "content": item["content"]} for item in row["prompt"]]
        response = client.chat.completions.create(
            model=args.model, messages=messages, temperature=args.temperature, max_tokens=1536
        )
        raw = (response.choices[0].message.content or "").strip()
        # thinking is always on: the JSON follows the reasoning (as the trainer parses it)
        ops, diagnostics = parse_ops(strip_leading_think(raw), return_diagnostics=True)
        prompt_text = messages[-1]["content"]
        span_text = {
            span_id: text for span_id, text in re.findall(
                r"^\[span_id=(s\d+:\d+)\]\s*(.*)$", prompt_text, re.MULTILINE
            )
        }
        provenance_errors = []
        for index, op in enumerate(ops):
            if op["op"] not in {"add", "update"}:
                continue
            missing = [value for value in op["source_span_ids"] if value not in span_text]
            cited = "\n".join(span_text.get(value, "") for value in op["source_span_ids"])
            if missing:
                provenance_errors.append({"operation": index, "unknown_spans": missing,
                                          "nonverbatim_times": []})
        if provenance_errors:
            diagnostics.update({"partial": True, "contract_valid": False,
                                "invalid_operations": len(provenance_errors),
                                "error": "invalid_provenance"})
            ops = []
        info = row["extra_info"]
        initial = json.loads(info["mk_entries"])
        # the budget the row's prompt states, counted like the memory store
        memory, _, stats = apply_ops_locally(
            initial, ops, int(info["memory_target_tokens"]), int(info["next_id_start"]),
            count_tokens=count_tokens,
        )
        return {
            "stream_id": info["stream_id"], "window_id": info["window_id"],
            "j": int(info["j"]), "k": int(info["k"]),
            "questions": json.loads(info["questions"]),
            "raw_output": raw, "parse": diagnostics, "provenance_errors": provenance_errors,
            "finish_reason": response.choices[0].finish_reason,
            "completion_tokens": getattr(response.usage, "completion_tokens", None),
            "operations": ops,
            "application": stats,
            "memory": [dict(entry, rendered=solver_view(entry)) for entry in memory],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, rows))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    valid = sum(record["parse"]["contract_valid"] for record in records)
    applied = sum(record["application"]["applied"] for record in records)
    emitted = sum(len(record["operations"]) for record in records)
    print(json.dumps({
        "samples": len(records), "contract_valid": valid,
        "contract_valid_rate": valid / max(1, len(records)),
        "operations_emitted": emitted, "operations_applied": applied,
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
