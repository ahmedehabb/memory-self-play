#!/usr/bin/env python3
"""Build the canonical training data: conv-30, conv-43 plus 25 unlabeled worlds.

Produces, from data/raw/locomo10.json and the unlabeled historical corpus
(examples/memsp/build_historical_locomo_raw.py):

* data/streams/locomo_sessions_with_hist25.parquet -- every benchmark session
  plus every historical session (the trainer's ``memsp.m7.sessions_parquet``);
* data/streams/locomo_train_conv30_43_hist25.parquet -- one stage-4 row per
  session start for conv-30, conv-43 and the 25 ``locomo_hist-*`` streams.

No question pool is read, so no row carries any official or generated question.
Validation (stage4_small_writer_val.parquet) and the locked test files are left
untouched.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.split_contract import TRAIN_OFFICIAL_STREAMS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical-raw", type=Path,
                        default=REPO / "data/raw/locomo_historical25_unlabeled.json")
    parser.add_argument("--benchmark-sessions", type=Path,
                        default=REPO / "data/streams/locomo_sessions.parquet")
    parser.add_argument("--sessions-output", type=Path,
                        default=REPO / "data/streams/locomo_sessions_with_hist25.parquet")
    parser.add_argument("--train-output", type=Path,
                        default=REPO / "data/streams/locomo_train_conv30_43_hist25.parquet")
    args = parser.parse_args()

    hist_sessions = args.sessions_output.with_suffix(".hist_only.parquet")

    def run(*cmd) -> None:
        subprocess.run(
            [sys.executable, *map(str, cmd)], check=True, cwd=REPO,
            env={**os.environ, "PYTHONPATH": str(REPO)},
        )

    run(REPO / "examples/memsp/build_session_stream.py",
        "--input", args.historical_raw, "--output", hist_sessions)
    bench = pd.read_parquet(args.benchmark_sessions)
    hist = pd.read_parquet(hist_sessions)
    hist_ids = sorted(hist["stream_id"].unique())
    assert not set(hist_ids) & set(bench["stream_id"]), "historical ids collide with benchmark"
    pd.concat([bench, hist], ignore_index=True).sort_values(
        ["stream_id", "session_idx"]
    ).to_parquet(args.sessions_output, index=False)
    hist_sessions.unlink()

    stream_ids = sorted(TRAIN_OFFICIAL_STREAMS) + hist_ids
    run(REPO / "examples/memsp/build_stage2_dataset.py",
        "--sessions-parquet", args.sessions_output,
        "--stream-ids", ",".join(stream_ids),
        "--output", args.train_output)
    train = pd.read_parquet(args.train_output)
    print(f"train rows={len(train)} streams={len(stream_ids)} -> {args.train_output}")


if __name__ == "__main__":
    main()
