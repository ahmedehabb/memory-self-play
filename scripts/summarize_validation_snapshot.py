#!/usr/bin/env python3
"""Summarize one saved validation snapshot only when its pinned set is complete.

No process monitoring, waits or polling. A complete primary validation set does
not imply that training or other merged validation groups have finished.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def summarize(records, reference):
    def key(row):
        return row["conversation"], row["question"]
    expected = {key(row): row for row in reference}
    if not expected or len(expected) != len(reference):
        raise ValueError("Reference must be nonempty with unique question keys")
    counts = Counter(key(row) for row in records)
    missing = expected.keys() - counts.keys()
    unexpected = counts.keys() - expected.keys()
    result = {"rows_observed": len(records), "rows_expected": len(expected),
              "missing_questions": len(missing), "unexpected_questions": len(unexpected)}
    if unexpected or any(n != 1 for n in counts.values()):
        return {**result, "status": "invalid", "reason": "unexpected_or_duplicate_questions"}
    if missing:
        return {**result, "status": "partial"}
    if any("gold" in row and "gold" in expected[key(row)] and
           row["gold"] != expected[key(row)]["gold"] for row in records):
        return {**result, "status": "invalid", "reason": "reference_gold_mismatch"}
    try:
        scores = [float(row["score"]) for row in records]
    except (KeyError, TypeError, ValueError):
        return {**result, "status": "invalid", "reason": "missing_or_invalid_score"}
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        return {**result, "status": "invalid", "reason": "nonfinite_or_out_of_range_score"}
    return {**result, "status": "primary_complete", "f1": statistics.mean(scores),
            "by_conversation": {
                sid: statistics.mean(score for row, score in zip(records, scores) if row["conversation"] == sid)
                for sid in sorted({row["conversation"] for row in records})},
            "note": "Primary question set complete; other validation groups/training may still be running."}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records")
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    reference = read_jsonl(args.reference)
    try:
        result = summarize(read_jsonl(args.records), reference)
    except (FileNotFoundError, json.JSONDecodeError):
        result = {"status": "partial", "reason": "missing_or_incomplete_jsonl"}
    print(json.dumps(result, indent=2, allow_nan=False))
