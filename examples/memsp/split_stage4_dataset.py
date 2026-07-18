"""Create conversation-disjoint stage-4 train/dev/test files."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--train-streams", default="",
                   help="Explicit comma-separated training streams; empty means all non-validation streams")
    p.add_argument("--val-streams", default="locomo_conv-26,locomo_conv-49")
    p.add_argument("--train-output", required=True)
    p.add_argument("--val-output", required=True)
    p.add_argument("--test-output", default="",
                   help="When set, write every stream not explicitly assigned to train/dev here")
    args = p.parse_args()
    df = pd.read_parquet(args.input)
    train_ids = {x.strip() for x in args.train_streams.split(",") if x.strip()}
    val_ids = {x.strip() for x in args.val_streams.split(",") if x.strip()}
    stream_ids = df.extra_info.map(lambda x: x["stream_id"] if isinstance(x, dict) else json.loads(x)["stream_id"])
    available = set(stream_ids)
    requested = train_ids | val_ids
    missing = requested - available
    if missing:
        raise ValueError(f"unknown stream ids: {sorted(missing)}")
    if train_ids & val_ids:
        raise ValueError(f"streams assigned to both train and dev: {sorted(train_ids & val_ids)}")
    if args.test_output and not train_ids:
        raise ValueError("--test-output requires explicit --train-streams")

    train = df[stream_ids.isin(train_ids)] if train_ids else df[~stream_ids.isin(val_ids)]
    val = df[stream_ids.isin(val_ids)]
    test = df[~stream_ids.isin(train_ids | val_ids)] if args.test_output else None
    split_sets = [set(stream_ids[x.index]) for x in (train, val) + ((test,) if test is not None else ())]
    assert all(split_sets[i].isdisjoint(split_sets[j])
               for i in range(len(split_sets)) for j in range(i + 1, len(split_sets)))
    if args.test_output:
        assert set().union(*split_sets) == available
    for frame, path in ((train, args.train_output), (val, args.val_output)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.reset_index(drop=True).to_parquet(path, index=False)
    if test is not None:
        Path(args.test_output).parent.mkdir(parents=True, exist_ok=True)
        test.reset_index(drop=True).to_parquet(args.test_output, index=False)
    print(f"train={len(train)} dev={len(val)} test={len(test) if test is not None else 0} "
          f"train_streams={sorted(split_sets[0])} dev_streams={sorted(val_ids)} "
          f"test_streams={sorted(split_sets[2]) if test is not None else []}")


if __name__ == "__main__":
    main()
