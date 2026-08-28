#!/usr/bin/env python3
"""List official LoCoMo evidence spans absent from a MemSP memory snapshot."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from quarl.memsp.locomo import apply_locomo_qa_repairs


def normalize_evidence_id(value: str) -> str:
    match = re.fullmatch(r"[DdSs](\d+):(\d+)", str(value).strip())
    return f"s{match.group(1)}:{match.group(2)}" if match else str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo", type=Path, default=Path("data/raw/locomo10.json"))
    parser.add_argument("--conversation", required=True, help="conv-42 or 42")
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    conv = args.conversation if args.conversation.startswith("conv-") else f"conv-{args.conversation}"
    samples = apply_locomo_qa_repairs(json.loads(args.locomo.read_text(encoding="utf-8")))
    sample = next(item for item in samples if item["sample_id"] == conv)
    memory_payload = json.loads(args.memory.read_text(encoding="utf-8"))
    snapshot = next(iter(memory_payload.values()))
    entries = snapshot["entries"]
    written = set()
    for entry in entries:
        written.update(map(str, entry.get("source_span_ids") or []))
        for version in entry.get("history") or []:
            written.update(map(str, version.get("source_span_ids") or []))

    turn_by_span = {}
    conversation = sample["conversation"]
    for key, turns in conversation.items():
        match = re.fullmatch(r"session_(\d+)", key)
        if not match or not isinstance(turns, list):
            continue
        session_id = f"s{match.group(1)}"
        timestamp = conversation.get(f"session_{match.group(1)}_date_time", "")
        for index, turn in enumerate(turns, 1):
            span_id = f"{session_id}:{index}"
            turn_by_span[span_id] = {
                "span_id": span_id,
                "speaker": turn.get("speaker"),
                "text": turn.get("text"),
                "caption": turn.get("blip_caption"),
                "timestamp": timestamp,
            }

    uses: dict[str, list[dict]] = collections.defaultdict(list)
    for qa in sample.get("qa", []):
        evidence = qa.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        for raw_id in evidence:
            span_id = normalize_evidence_id(raw_id)
            uses[span_id].append({
                "question": qa.get("question"),
                "answer": qa.get("answer"),
                "category": qa.get("category"),
            })

    official = set(uses)
    missing = official - written
    missing_rows = []
    for span_id in sorted(missing, key=lambda value: tuple(map(int, re.findall(r"\d+", value)))):
        dependencies = uses[span_id]
        missing_rows.append({
            **turn_by_span.get(span_id, {"span_id": span_id}),
            "dependent_questions": len(dependencies),
            "categories": dict(collections.Counter(str(item["category"]) for item in dependencies)),
            "qa": dependencies,
        })
    result = {
        "conversation": conv,
        "memory_entries": len(entries),
        "official_unique_spans": len(official),
        "written_unique_official_spans": len(official & written),
        "missing_unique_official_spans": len(missing),
        "official_unique_span_recall": len(official & written) / max(1, len(official)),
        "missing_by_session": dict(collections.Counter(
            row["span_id"].split(":", 1)[0] for row in missing_rows
        )),
        "missing": missing_rows,
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
