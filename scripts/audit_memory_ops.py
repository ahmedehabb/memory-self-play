#!/usr/bin/env python3
"""Semantic audit of the UPDATE chains in saved validation banks (evaluation only).

Each consecutive (earlier version -> next version) pair of every updated entry is labelled
by an external model as STATE_CHANGE (same attribute, new value), CORRECTION (the old text
was wrong), ELABORATION (same single fact, only detail added), MERGE_DISTINCT (two different
events/facts on a shared topic) or UNRELATED. Also reports how many entries were updated.
Never used in training; the writer's operations are applied exactly as written.

Usage: python scripts/audit_memory_ops.py [--model gpt-4.1] outputs/<run>/val/step_0020_memory.json ...
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
from pathlib import Path

PROMPT = """A personal-memory system stores facts about people. It replaced an OLD memory entry with a NEW one (the OLD one is kept only as an earlier version). Classify this replacement.

OLD (recorded {t_old}): {old}
NEW (recorded {t_new}): {new}

Labels:
- STATE_CHANGE: the same attribute/situation changed, so the OLD fact is no longer the current truth (plan -> done, has 2 dogs -> has 3 dogs, single -> married, job A -> job B).
- CORRECTION: NEW corrects an error in OLD about the same fact.
- ELABORATION: the same single fact/event, NEW only adds detail or rewords it; OLD is still true.
- MERGE_DISTINCT: OLD and NEW describe DIFFERENT events or facts on a shared topic (two different visits, trips, activities, reasons); both remain true and should be separate entries.
- UNRELATED: different topics altogether.

Reply with one label inside <answer></answer>."""
LABELS = ["STATE_CHANGE", "CORRECTION", "ELABORATION", "MERGE_DISTINCT", "UNRELATED"]


def load_key() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    env = Path(__file__).resolve().parent.parent / ".env"
    for line in env.read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return


def chains(bank: dict) -> tuple[list, int, int]:
    pairs, n_entries, n_updated = [], 0, 0
    for stream in bank.values():
        for entry in stream["entries"]:
            n_entries += 1
            if not entry.get("history"):
                continue
            n_updated += 1
            versions = [(h["fact"], h["source_sessions"][0]["timestamp"]) for h in entry["history"]]
            versions.append((entry["fact"], entry["source_sessions"][0]["timestamp"]))
            pairs += list(zip(versions, versions[1:]))
    return pairs, n_entries, n_updated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("banks", nargs="+")
    args = parser.parse_args()
    load_key()
    from openai import OpenAI
    client = OpenAI()

    def label(pair):
        (old, t_old), (new, t_new) = pair
        msg = PROMPT.format(t_old=t_old, old=old, t_new=t_new, new=new)
        for _ in range(3):
            try:
                out = client.chat.completions.create(
                    model=args.model, temperature=0, messages=[{"role": "user", "content": msg}],
                ).choices[0].message.content or ""
                m = re.search(r"<answer>\s*([A-Z_]+)", out)
                if m and m.group(1) in LABELS:
                    return m.group(1)
            except Exception:  # transient API failure: retry
                pass
        return "FAIL"

    for path in args.banks:
        pairs, n_entries, n_updated = chains(json.load(open(path)))
        with cf.ThreadPoolExecutor(16) as ex:
            labels = list(ex.map(label, pairs))
        counts = collections.Counter(labels)
        n = max(1, len(labels))
        print(f"{path}: entries {n_entries}, updated {n_updated}, update pairs {len(labels)} | "
              + " ".join(f"{k}:{counts[k]}({counts[k] / n:.0%})" for k in LABELS + ["FAIL"] if counts[k]))


if __name__ == "__main__":
    main()
