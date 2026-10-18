#!/usr/bin/env python3
"""Keep only the endpoint rows of a stream parquet whose session index is deep enough.

Training endpoints are drawn uniformly over every (stream, session) row of the train
parquet (one row per session, ``extra_info.k`` = session index) and the episode of
an endpoint ``k`` with horizon ``H`` is sessions ``[max(0, k-H+1), k]``. With the
recipe's uniform horizon 8 (2026-10-14 distribution audit, outputs/.. dist_episodes):
43.6% of the 493 rows have ``k <= 7``, so those episodes start at session 1 with an
EMPTY memory, 38.3% write chains shorter than 8 sessions (mean 6.5 writes, ~52
writes/step instead of 64), and the exam memory covers on average 53% of the
conversation (validation: 100%). Keeping ``k >= 7`` (304 rows) gives every episode
a full 8-write chain on a cached prefix (empty starts 7%, from the 7-session
stream only), 64 writes/step, exam depth 0.72.

Usage:
    python scripts/filter_endpoint_rows.py data/streams/locomo_train_conv30_43_hist25.parquet
    -> data/streams/locomo_train_conv30_43_hist25_kge7.parquet (every column kept)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def filtered_path(source: Path, min_k: int) -> Path:
    return source.with_name(f"{source.stem}_kge{int(min_k)}{source.suffix}")


def filter_endpoint_rows(source: Path, min_k: int, output: Path | None = None) -> Path:
    """Write the rows of ``source`` with ``extra_info.k >= min_k`` to the sibling file."""
    frame = pd.read_parquet(source)
    if "extra_info" not in frame.columns:
        raise ValueError(f"{source} has no extra_info column")
    keep = frame["extra_info"].apply(lambda info: int(info["k"]) >= int(min_k))
    kept = frame.loc[keep].reset_index(drop=True)
    if kept.empty:
        raise ValueError(f"no row of {source} has extra_info.k >= {min_k}")
    target = output if output is not None else filtered_path(source, min_k)
    kept.to_parquet(target, index=False)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="stream endpoint parquet (one row per session)")
    parser.add_argument("--min-k", type=int, default=7, help="keep rows with extra_info.k >= this (default 7)")
    parser.add_argument("--output", type=Path, default=None, help="default: <source>_kge<K>.parquet beside it")
    args = parser.parse_args()
    before = len(pd.read_parquet(args.source, columns=["extra_info"]))
    target = filter_endpoint_rows(args.source, args.min_k, args.output)
    after = len(pd.read_parquet(target, columns=["extra_info"]))
    print(f"{target}: kept {after} of {before} rows with extra_info.k >= {args.min_k}")
    # pyarrow's thread pool intermittently aborts (SIGABRT) during normal interpreter
    # teardown on this cluster (see examples/memsp/check_split_contract.py); nothing is
    # left to clean up after the parquet is written, so exit without the teardown.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
