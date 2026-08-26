#!/usr/bin/env python3
"""Run inference-only Gate A on already generated proposer records.

This isolates verifier choice from generation: no proposer, writer, solver
search, Ray, optimizer, or training loop is started. It is useful for comparing
the shared trained actor-as-verifier with a frozen independent checkpoint on
the exact same questions and cited raw evidence.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.memsp.probe_proposer_prompt_ab import (
    apply_gate_a,
    call_chat,
    quality_prompt,
    stable_seed,
    support_prompt,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--arm", default="repaired")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.records.read_text().splitlines()
        if line.strip()
    ]
    audited = [
        dict(row)
        for row in rows
        if row.get("arm") == args.arm
        and row.get("parse_status") == "parsed"
        and row.get("question")
        and row.get("answer")
        and row.get("selected_spans")
    ]
    for row in audited:
        row["source_gate_a"] = row.get("gate_a")
        row["source_gate_a_reason"] = row.get("gate_a_reason")

    requests = []
    for row in audited:
        requests.extend([
            (row, "gate_a_quality", quality_prompt(row)),
            (row, "gate_a_support", support_prompt(row, row["selected_spans"])),
        ])

    def run(item: tuple[dict, str, list[dict]]) -> dict:
        row, label, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed(
                "independent_gate_a", row.get("pair_idx"), label,
                base=args.seed,
            ),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run, requests))
    for (row, label, _messages), result in zip(requests, results):
        row[label] = result
    for row in audited:
        apply_gate_a(row)
        row["verifier_model"] = args.model

    source_counts = Counter(row.get("source_gate_a", "missing") for row in audited)
    independent_counts = Counter(row.get("gate_a", "missing") for row in audited)
    transitions = Counter(
        f"{row.get('source_gate_a', 'missing')} -> {row.get('gate_a', 'missing')}"
        for row in audited
    )
    summary = {
        "records": str(args.records),
        "arm": args.arm,
        "verifier_model": args.model,
        "audited": len(audited),
        "source_gate_a": dict(source_counts),
        "independent_gate_a": dict(independent_counts),
        "transitions": dict(transitions),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for row in audited:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
