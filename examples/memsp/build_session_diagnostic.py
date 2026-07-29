#!/usr/bin/env python3
"""Build a one-conversation diagnostic stream capped at N sessions.

Rows are kept only when the complete episode span ends at or before the cap.
This preserves the original chronological ordering and question payloads while
making 8/16-session capacity experiments directly comparable on conv-50.
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--stream", default="locomo_conv-50")
    parser.add_argument("--max-sessions", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frame = pd.read_parquet(args.input)
    selected = frame[frame.extra_info.map(
        lambda info: info["stream_id"] == args.stream
        and int(info["k"]) + int(info["j"]) <= args.max_sessions
    )].copy()
    if selected.empty:
        raise ValueError(
            f"no rows for stream={args.stream} max_sessions={args.max_sessions}"
        )
    selected["_k"] = selected.extra_info.map(lambda info: int(info["k"]))
    selected = selected.sort_values("_k").drop(columns="_k").reset_index(drop=True)
    maximum = max(
        int(info["k"]) + int(info["j"]) for info in selected.extra_info
    )
    if maximum != args.max_sessions:
        raise ValueError(
            f"stream only reaches session {maximum}, requested {args.max_sessions}"
        )
    output = pd.concat([selected] * args.repeat, ignore_index=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    print(
        f"{args.stream}: {len(selected)} chronological rows through session "
        f"{maximum} x {args.repeat} = {len(output)} -> {args.output}"
    )


if __name__ == "__main__":
    main()
