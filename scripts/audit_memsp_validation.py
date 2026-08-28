#!/usr/bin/env python3
"""Attribute MemSP validation failures to writer, retrieval, or solver.

The official evidence IDs come from a previously materialized audit.  This
keeps the attribution independent of the memory writer being evaluated while
allowing a repaired memory bank and fresh solver rollout to be audited without
re-reading the raw LoCoMo source.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any, Iterable


INFORMATION_RE = re.compile(r"<information>\s*(.*?)\s*</information>", re.DOTALL)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _memory_payload(path: Path) -> tuple[str, list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload) != 1:
        raise ValueError(f"expected one conversation in {path}, found {len(payload)}")
    stream_id, snapshot = next(iter(payload.items()))
    return stream_id, snapshot["entries"]


def _entry_span_ids(entry: dict[str, Any]) -> set[str]:
    spans = set(entry.get("source_span_ids") or [])
    for version in entry.get("history") or []:
        spans.update(version.get("source_span_ids") or [])
    return spans


def _retrieved_entries(response: str) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    for block in INFORMATION_RE.findall(response or ""):
        # The rollout renderer exposes clean tool status messages in the same
        # <information> wrapper as result arrays.  They contain no retrievable
        # evidence and are not JSON corruption.
        if block.strip().casefold() in {
            "no results",
            "no new results; entries returned by earlier searches were omitted",
            "that query is a near-duplicate of one already searched; search a different entity/event or answer from existing evidence.",
            "that normalized query was already searched; use a genuinely different query.",
            "search budget exhausted; answer now using the information already returned. do not issue another search.",
        }:
            continue
        try:
            value = json.loads(block)
        except json.JSONDecodeError as exc:
            errors.append(str(exc))
            continue
        if isinstance(value, list):
            entries.extend(item for item in value if isinstance(item, dict))
        elif isinstance(value, dict):
            entries.append(value)
        else:
            errors.append(f"unexpected information type: {type(value).__name__}")
    return entries, errors


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(collections.Counter(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-audit", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--memory-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--success-threshold", type=float, default=0.5)
    args = parser.parse_args()

    reference_rows = _read_jsonl(args.reference_audit)
    validation_rows = _read_jsonl(args.validation_jsonl)
    reference_by_question = {row["question"]: row for row in reference_rows}
    validation_by_question = {row["question"]: row for row in validation_rows}
    missing = set(validation_by_question) - set(reference_by_question)
    if missing:
        raise ValueError(f"reference audit lacks {len(missing)} questions: {sorted(missing)[:3]}")

    stream_id, memory_entries = _memory_payload(args.memory_json)
    memory_by_id = {entry["id"]: entry for entry in memory_entries}
    memory_spans = {entry_id: _entry_span_ids(entry) for entry_id, entry in memory_by_id.items()}
    all_written_spans = set().union(*memory_spans.values()) if memory_spans else set()

    audited: list[dict[str, Any]] = []
    for question, validation in validation_by_question.items():
        reference = reference_by_question[question]
        gold_ids = list(reference["gold_evidence_ids"])
        gold_set = set(gold_ids)
        written = gold_set & all_written_spans
        retrieved_entries, parse_errors = _retrieved_entries(validation.get("response", ""))
        retrieved_ids = {entry.get("id") for entry in retrieved_entries if entry.get("id")}
        retrieved_spans = set().union(
            *(memory_spans.get(entry_id, set()) for entry_id in retrieved_ids)
        ) if retrieved_ids else set()
        retrieved_gold = gold_set & retrieved_spans

        if not written:
            first_failure = "writer_none"
        elif written != gold_set:
            first_failure = "writer_partial"
        elif not retrieved_gold:
            first_failure = "retrieval_none"
        elif retrieved_gold != gold_set:
            first_failure = "retrieval_partial"
        elif float(validation["score"]) >= args.success_threshold:
            first_failure = "success"
        else:
            first_failure = "solver_or_scoring"

        gold_tokens = len(str(validation.get("gold", "")).split())
        prediction_tokens = len(str(validation.get("prediction", "")).split())
        audited.append(
            {
                "run": args.validation_jsonl.parents[1].name,
                "step": validation.get("step"),
                "stream_id": validation.get("conversation", stream_id),
                "qtype": validation.get("qtype"),
                "question": question,
                "gold": validation.get("gold"),
                "prediction": validation.get("prediction"),
                "score": validation.get("score"),
                "first_failure": first_failure,
                "gold_token_count": gold_tokens,
                "prediction_token_count": prediction_tokens,
                "prediction_to_gold_token_ratio": (
                    prediction_tokens / gold_tokens if gold_tokens else None
                ),
                "gold_evidence_ids": gold_ids,
                "gold_evidence_turns": reference.get("gold_evidence_turns", []),
                "written_gold_evidence_ids": sorted(written),
                "gold_backed_memory_entries": [
                    entry for entry in memory_entries if memory_spans[entry["id"]] & gold_set
                ],
                "retrieved_gold_evidence_ids": sorted(retrieved_gold),
                "retrieved_memory_ids": sorted(retrieved_ids),
                "retrieved_memory_entries": [
                    memory_by_id[entry_id]
                    for entry_id in sorted(retrieved_ids)
                    if entry_id in memory_by_id
                ],
                "search_queries": validation.get("search_queries", []),
                "information_parse_errors": parse_errors,
            }
        )

    first_failure_by_qtype: dict[str, dict[str, int]] = {}
    for qtype in sorted({row["qtype"] for row in audited}):
        first_failure_by_qtype[qtype] = _counts(
            row["first_failure"] for row in audited if row["qtype"] == qtype
        )
    summary = {
        "questions": len(audited),
        "stream_id": stream_id,
        "memory_entries": len(memory_entries),
        "success_threshold": args.success_threshold,
        "first_failure": _counts(row["first_failure"] for row in audited),
        "first_failure_by_qtype": first_failure_by_qtype,
        "mean_prediction_to_gold_token_ratio": sum(
            row["prediction_to_gold_token_ratio"] for row in audited
        ) / len(audited),
        "information_parse_error_questions": sum(
            bool(row["information_parse_errors"]) for row in audited
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "validation_questions.jsonl").open("w", encoding="utf-8") as handle:
        for row in audited:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
