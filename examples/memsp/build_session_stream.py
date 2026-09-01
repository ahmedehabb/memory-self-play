#!/usr/bin/env python3
"""Build the lossless one-row-per-session LoCoMo parquet used by MemSP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from examples.memsp.preprocess_dialogs import load_locomo, n_tokens


REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=REPO / "data/raw/locomo10.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=REPO / "data/streams/locomo_sessions.parquet",
    )
    args = parser.parse_args()

    rows = []
    for stream in load_locomo(args.input):
        for session_idx, session in enumerate(stream["sessions"]):
            rows.append({
                "stream_id": stream["stream_id"],
                "session_idx": session_idx,
                "sessions": json.dumps([session], ensure_ascii=False),
                "n_sessions": 1,
                "n_turns": len(session["turns"]),
                "n_tokens": n_tokens([session]),
                "source": stream["source"],
            })

    frame = pd.DataFrame(rows).sort_values(["stream_id", "session_idx"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    counts = frame.groupby("stream_id").size().to_dict()
    print(f"sessions={len(frame)} streams={len(counts)} -> {args.output}")
    print("stream session counts:", counts)


if __name__ == "__main__":
    main()
