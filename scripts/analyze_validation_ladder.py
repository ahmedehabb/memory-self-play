#!/usr/bin/env python3
"""Compare deterministic MemSP validation evidence modes question by question."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("run must be LABEL=JSONL_PATH")
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("run must be LABEL=JSONL_PATH")
    return label, Path(raw_path)


def load_rows(path: Path) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = (str(row["conversation"]), str(row["question"]))
            if key in rows:
                raise ValueError(f"duplicate validation question in {path}: {key}")
            rows[key] = row
    return rows


def score(row: dict) -> float:
    return float(row["score_canonical"])


def grouped_means(rows: dict[tuple[str, str], dict], field: str) -> dict[str, tuple[int, float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows.values():
        grouped[str(row[field])].append(score(row))
    return {
        key: (len(values), fmean(values))
        for key, values in sorted(grouped.items())
    }


def short(value: object, limit: int = 150) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run", action="append", required=True, type=parse_run,
        help="Ordered evidence rung as LABEL=path/to/step_NNNN.jsonl",
    )
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()

    runs = [(label, load_rows(path)) for label, path in args.run]
    print("# Evidence-ladder question-level analysis")
    print()
    for label, rows in runs:
        print(f"## {label}: n={len(rows)}, mean={fmean(map(score, rows.values())):.6f}")
        for field in ("conversation", "qtype"):
            values = ", ".join(
                f"{name}={mean:.4f} (n={count})"
                for name, (count, mean) in grouped_means(rows, field).items()
            )
            print(f"{field}: {values}")
        print()

    common = set.intersection(*(set(rows) for _, rows in runs))
    print(f"Common question set across all supplied runs: {len(common)}")
    print()

    for (left_label, left), (right_label, right) in zip(runs, runs[1:]):
        pair_keys = sorted(set(left) & set(right))
        changes = [
            (score(right[key]) - score(left[key]), key, left[key], right[key])
            for key in pair_keys
        ]
        better = sum(delta > 1e-12 for delta, *_ in changes)
        worse = sum(delta < -1e-12 for delta, *_ in changes)
        same = len(changes) - better - worse
        print(f"## {left_label} -> {right_label}")
        print(
            f"n={len(changes)}, mean_delta={fmean(delta for delta, *_ in changes):+.6f}, "
            f"better={better}, worse={worse}, unchanged={same}"
        )
        by_qtype: dict[str, list[float]] = defaultdict(list)
        by_conv: dict[str, list[float]] = defaultdict(list)
        for delta, _, left_row, _ in changes:
            by_qtype[str(left_row["qtype"])].append(delta)
            by_conv[str(left_row["conversation"])].append(delta)
        print(
            "qtype_delta: "
            + ", ".join(
                f"{name}={fmean(values):+.4f} (n={len(values)})"
                for name, values in sorted(by_qtype.items())
            )
        )
        print(
            "conversation_delta: "
            + ", ".join(
                f"{name}={fmean(values):+.4f} (n={len(values)})"
                for name, values in sorted(by_conv.items())
            )
        )
        for title, ordered in (
            ("largest gains", sorted(changes, reverse=True)),
            ("largest regressions", sorted(changes)),
        ):
            print(f"### {title}")
            for delta, _, left_row, right_row in ordered[: args.examples]:
                print(
                    f"- {delta:+.3f} [{left_row['qtype']}] "
                    f"{short(left_row['question'])} | gold={short(left_row['gold'], 80)} | "
                    f"{left_label}={short(left_row['prediction'], 100)} | "
                    f"{right_label}={short(right_row['prediction'], 100)}"
                )
        print()


if __name__ == "__main__":
    main()
