"""Legacy utility: augment a stream dataset's stored ``questions`` field.

The current stage-4 self-play trainer ignores this field and never loads an
offline pool. This script is retained only to reproduce or inspect older runs.

Augment an already-built stage-2/stage-4 stream dataset's "questions" field
with more candidates from the underlying pool, without rebuilding anything
else about the row (budgets, mk_entries, next_id_start stay byte-identical).

Why: build_stage2_dataset.py used to sample exactly n_new/n_retention
questions per row at build time and store only that many, so every epoch a
row was revisited during training it saw the IDENTICAL offline questions
(confirmed 2026-07-21 -- see program.md). Rebuilding a dataset from scratch
with the new --n-new-pool/--n-retention-pool args fixes this for new
datasets, but re-running build_stage2_dataset.py against an
already-in-flight training file risks producing a subtly different dataset
(session/budget assignment depends on prefix-cache state and RNG draw order)
and this script's only job is to touch the "questions" column, in place,
leaving every other column identical to the source file.

Usage:
  python examples/memsp/enrich_offline_question_pool.py \
      --input data/streams/locomo_5train_conv30_41_43_44_50.parquet \
      --output data/streams/locomo_5train_conv30_41_43_44_50_deeperpool.parquet \
      --pool data/question_pools/stage2_session_pool.jsonl \
      --n-new-pool 6 --n-retention-pool 6
"""

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

WID_RE = re.compile(r"_w1_(\d+)$")


def load_pool(pool_path: str) -> dict:
    pool: dict = {}
    for line in open(pool_path):
        r = json.loads(line)
        m = WID_RE.search(r["window_id"])
        if not m:
            continue
        r["session_idx"] = int(m.group(1))
        pool.setdefault((r["stream_id"], r["session_idx"]), []).append(r)
    return pool


def pack(q: dict, kind: str, k: int, j: int) -> dict:
    return {
        "q": q["q"], "a": q["a"], "qtype": q.get("qtype", ""),
        "kind": kind, "src_session": q["session_idx"],
        "distance": (k + j - 1) - q["session_idx"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pool", default="data/question_pools/stage2_session_pool.jsonl")
    p.add_argument("--n-new-pool", type=int, default=6)
    p.add_argument("--n-retention-pool", type=int, default=6)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    rng = random.Random(args.seed)
    pool = load_pool(args.pool)
    df = pd.read_parquet(args.input)

    n_new_added = 0
    n_ret_added = 0
    for idx, row in df.iterrows():
        ei = row["extra_info"]
        stored = json.loads(ei["questions"])
        sid = ei["stream_id"]
        k, j = int(ei["k"]), int(ei["j"])

        stored_new = [q for q in stored if q.get("kind") != "retention"]
        stored_ret = [q for q in stored if q.get("kind") == "retention"]
        seen_new = {(q["q"], q["src_session"]) for q in stored_new}
        seen_ret = {(q["q"], q["src_session"]) for q in stored_ret}

        new_idx = [k + d for d in range(j)]
        new_candidates = [
            q for i in new_idx for q in pool.get((sid, i), [])
            if (q["q"], i) not in seen_new
        ]
        rng.shuffle(new_candidates)
        take_new = max(0, args.n_new_pool - len(stored_new))
        added_new = [pack(q, "new", k, j) for q in new_candidates[:take_new]]

        old_idx = [i for i in range(k) if (sid, i) in pool]
        rng.shuffle(old_idx)
        added_ret = []
        for i in old_idx:
            if len(stored_ret) + len(added_ret) >= args.n_retention_pool:
                break
            cands = [q for q in pool[(sid, i)] if (q["q"], i) not in seen_ret]
            if not cands:
                continue
            q = rng.choice(cands)
            seen_ret.add((q["q"], i))
            added_ret.append(pack(q, "retention", k, j))

        n_new_added += len(added_new)
        n_ret_added += len(added_ret)
        new_questions = stored_new + added_new + stored_ret + added_ret
        ei = dict(ei)
        ei["questions"] = json.dumps(new_questions, ensure_ascii=False)
        df.at[idx, "extra_info"] = ei

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(
        f"enriched {len(df)} rows: +{n_new_added} new, +{n_ret_added} retention "
        f"candidates -> {out}"
    )


if __name__ == "__main__":
    main()
