"""M1.3: split-hygiene check (runs in CI; plan risk #6).

Asserts that no benchmark QA leaks into any training-side artifact:
  1. the stream windows parquet must not contain any question/answer columns, and
     no window text may contain an eval question string verbatim;
  2. any generated question pool (data/question_pools/*.jsonl, produced by M3)
     must have zero normalized-question overlap with eval QA.

Eval QA sources: held-out LoCoMo qa[] and LongMemEval question fields.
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
sys.path.insert(0, str(REPO))

from quarl.memsp.locomo import apply_locomo_qa_repairs  # noqa: E402


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def iter_strings(value):
    """Yield strings recursively from parquet object columns/JSON payloads."""
    if value is None:
        return
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "["):
            try:
                yield from iter_strings(json.loads(stripped))
                return
            except (json.JSONDecodeError, TypeError):
                pass
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from iter_strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from iter_strings(child)
    elif hasattr(value, "tolist"):
        # Pandas commonly returns numpy arrays for nested parquet columns.
        yield from iter_strings(value.tolist())


def leaked_questions_in_frame(df, eval_qs):
    """Find eval questions embedded in prompts, sessions, or nested metadata."""
    hits = set()
    for row in df.to_dict("records"):
        for text in iter_strings(row):
            normalized = norm(text)
            if not normalized:
                continue
            for question in eval_qs:
                if question and question in normalized:
                    hits.add(question)
    return hits


DEFAULT_LOCOMO_EVAL_IDS = ("conv-26", "conv-42", "conv-47", "conv-48", "conv-49")


def load_eval_questions(locomo_eval_ids=DEFAULT_LOCOMO_EVAL_IDS):
    """Load only held-out questions, never QA from a training conversation."""
    qs = set()
    locomo_eval_ids = set(locomo_eval_ids)
    locomo = REPO / "data/raw/locomo10.json"
    if locomo.exists():
        for sample in apply_locomo_qa_repairs(json.load(open(locomo))):
            if sample.get("sample_id") not in locomo_eval_ids:
                continue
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
    p.add_argument(
        "--locomo-eval-ids", nargs="*", default=list(DEFAULT_LOCOMO_EVAL_IDS),
        help="held-out LoCoMo sample_id values whose QA must not enter training artifacts",
    )
    args = p.parse_args()

    eval_qs = load_eval_questions(args.locomo_eval_ids)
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
        embedded = leaked_questions_in_frame(df, eval_qs)
        if embedded:
            print(f"LEAK: windows parquet embeds {len(embedded)} eval question(s)")
            for question in sorted(embedded)[:10]:
                print(f"  {question}")
            failures += 1
        else:
            print("windows parquet prompt/session/nested metadata clean")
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
