#!/usr/bin/env python3
"""Build repeated one/two-window datasets for pipeline overfit checks."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--windows", required=True, help="Comma-separated exact window ids.")
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frame = pd.read_parquet(args.input)
    wanted = [value.strip() for value in args.windows.split(",") if value.strip()]
    selected = frame[frame.extra_info.map(
        lambda info: info["stream_id"] == args.stream and info["window_id"] in wanted
    )].copy()
    found = set(selected.extra_info.map(lambda info: info["window_id"]))
    if found != set(wanted):
        raise ValueError(f"missing windows: {sorted(set(wanted) - found)}")
    selected["_order"] = selected.extra_info.map(lambda info: wanted.index(info["window_id"]))
    selected = selected.sort_values("_order").drop(columns="_order")
    output = pd.concat([selected] * args.repeat, ignore_index=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    print(f"{len(wanted)} unique windows x {args.repeat} = {len(output)} rows -> {args.output}")


if __name__ == "__main__":
    main()
