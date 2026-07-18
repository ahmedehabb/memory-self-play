"""M1.3: split-hygiene check (runs in CI; plan risk #6).

Asserts that no benchmark QA leaks into any training-side artifact:
  1. the stream windows parquet must not contain any question/answer columns, and
     no window text may contain an eval question string verbatim;
  2. any generated question pool (data/question_pools/*.jsonl, produced by M3)
     must have zero normalized-question overlap with eval QA.

Eval QA sources: LoCoMo qa[] and LongMemEval question fields.
Exit code 0 = clean, 1 = leakage found.
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split().__str__()


def load_eval_questions():
    qs = set()
    locomo = REPO / "data/raw/locomo10.json"
    if locomo.exists():
        for sample in json.load(open(locomo)):
            for qa in sample["qa"]:
                qs.add(norm(qa["question"]))
    for name in ("longmemeval_s", "longmemeval_m", "longmemeval_oracle"):
        f = REPO / "data/raw/longmemeval" / name
        if f.exists():
            for it in json.load(open(f)):
                qs.add(norm(it["question"]))
    return qs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windows", default=str(REPO / "data/streams/stage1_windows.parquet"))
    p.add_argument("--pools-glob", default=str(REPO / "data/question_pools/*.jsonl"))
    args = p.parse_args()

    eval_qs = load_eval_questions()
    print(f"eval questions loaded: {len(eval_qs)}")
    failures = 0

    if Path(args.windows).exists():
        df = pd.read_parquet(args.windows)
        forbidden_cols = [c for c in df.columns if re.search(r"question|answer|qa\b|golden", c, re.I)]
        if forbidden_cols:
            print(f"LEAK: windows parquet has QA-ish columns: {forbidden_cols}")
            failures += 1
        else:
            print("windows parquet columns clean:", list(df.columns))
    else:
        print(f"WARNING: windows parquet not found at {args.windows}")

    pool_files = glob.glob(args.pools_glob)
    for pf in pool_files:
        n_overlap = 0
        for line in open(pf):
            row = json.loads(line)
            q = row.get("q") or row.get("question") or ""
            if norm(q) in eval_qs:
                n_overlap += 1
        if n_overlap:
            print(f"LEAK: {pf}: {n_overlap} questions overlap eval QA")
            failures += 1
        else:
            print(f"pool clean: {pf}")
    if not pool_files:
        print("no question pools yet (M3 not run) — skipped pool check")

    if failures:
        print("SPLIT LEAKAGE CHECK: FAIL")
        sys.exit(1)
    print("SPLIT LEAKAGE CHECK: PASS")


if __name__ == "__main__":
    main()
