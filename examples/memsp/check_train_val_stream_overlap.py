#!/usr/bin/env python3
"""Fail fast when MemSP training and validation contain the same stream.

MemSP parquets store the conversation identifier inside ``extra_info`` rather
than in a top-level column.  Comparing filenames is therefore insufficient:
two differently named files can still contain the same LoCoMo conversation.
This checker is intentionally small enough to run from launch scripts before
the memory server or any distributed worker is started.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


def _as_mapping(value) -> dict:
    if isinstance(value, dict):
        return value
    if hasattr(value, "as_py"):
        converted = value.as_py()
        return converted if isinstance(converted, dict) else {}
    return {}


def stream_ids(path: Path) -> set[str]:
    frame = pd.read_parquet(path, columns=["extra_info"])
    identifiers = {
        str(info["stream_id"])
        for value in frame["extra_info"]
        if (info := _as_mapping(value)).get("stream_id")
    }
    if not identifiers:
        raise ValueError(f"{path} contains no extra_info.stream_id values")
    return identifiers


def overlapping_stream_ids(train_paths: Iterable[Path], val_paths: Iterable[Path]) -> set[str]:
    train_ids = set().union(*(stream_ids(path) for path in train_paths))
    val_ids = set().union(*(stream_ids(path) for path in val_paths))
    return train_ids & val_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--val", nargs="+", type=Path, required=True)
    args = parser.parse_args()

    overlap = overlapping_stream_ids(args.train, args.val)
    if overlap:
        rendered = ", ".join(sorted(overlap))
        raise SystemExit(
            "FATAL: train/validation stream overlap: "
            f"{rendered}. Validation must use different conversations."
        )

    train_ids = set().union(*(stream_ids(path) for path in args.train))
    val_ids = set().union(*(stream_ids(path) for path in args.val))
    print(
        "[MemSP] verified disjoint train/validation streams: "
        f"train={sorted(train_ids)} val={sorted(val_ids)}"
    )


if __name__ == "__main__":
    main()
