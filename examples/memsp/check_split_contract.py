#!/usr/bin/env python3
"""Fail fast unless the train/val parquets obey the canonical split contract.

Run by train_s4_scratch.sh before any worker starts, so it covers every arm
whatever launcher or TRAIN_FILE/VAL_FILE override it uses.  See
quarl/memsp/split_contract.py for the split itself.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_train_val_stream_overlap import stream_ids  # noqa: E402
from quarl.memsp.split_contract import PROFILES, split_violations  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--val", nargs="+", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="strict")
    args = parser.parse_args()
    train = set().union(*(stream_ids(path) for path in args.train))
    val = set().union(*(stream_ids(path) for path in args.val))
    problems = split_violations(train, val, args.profile)
    if problems:
        print(f"FATAL: split contract ({args.profile}) violated:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        # Skip interpreter teardown: pyarrow's thread pool intermittently aborts
        # (SIGABRT, "terminate called without an active exception") during a
        # normal SystemExit, which would turn a clean refusal into exit -6.
        sys.stderr.flush()
        os._exit(2)
    print(
        f"split contract ({args.profile}) OK: {len(train)} train streams, "
        f"val={sorted(val)}"
    )
    # The same PyArrow shutdown race described on the refusal path can occur
    # after a successful check as well (observed in the subprocess contract
    # test: the OK line was emitted, then libc++ aborted and returned -6).
    # This CLI has no cleanup work after printing, so make both outcomes
    # deterministic instead of allowing interpreter teardown to change a
    # successful validation into a launcher failure.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
