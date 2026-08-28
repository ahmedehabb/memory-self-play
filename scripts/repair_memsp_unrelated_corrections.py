#!/usr/bin/env python3
"""Materialize the correction-preservation rule on an existing memory snapshot.

Fresh writer rebuilds apply this rule transactionally.  This utility upgrades
older fixed banks without regenerating them: an unrelated current fact that
retracted a different historical event is split into two independently
retrievable entries.  The source snapshot is never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from quarl.memsp.stage2_prompts import validate_memory_state, validate_update


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    conversions = []
    for stream_id, snapshot in payload.items():
        entries = copy.deepcopy(snapshot["entries"])
        _, next_id = validate_memory_state(entries)
        additions = []
        for entry in entries:
            history = list(entry.get("history") or [])
            if not history or str(history[-1].get("status", "")) != "retracted":
                continue
            prior = history[-1]
            candidate = {
                "op": "update",
                "id": entry["id"],
                "update_kind": "correction",
                "fact": entry["fact"],
            }
            valid, reason = validate_update(prior, candidate)
            if valid:
                continue
            old_current = {
                "fact": entry["fact"],
                "source_sessions": list(entry.get("source_sessions") or []),
                "source_span_ids": list(entry.get("source_span_ids") or []),
            }
            entry["fact"] = prior["fact"]
            entry["source_sessions"] = list(prior.get("source_sessions") or [])
            entry["source_span_ids"] = list(prior.get("source_span_ids") or [])
            entry["history"] = history[:-1]
            next_id += 1
            new_id = f"m{next_id}"
            additions.append({"id": new_id, **old_current, "history": []})
            conversions.append({
                "stream_id": stream_id,
                "preserved_id": entry["id"],
                "new_id": new_id,
                "reason": reason,
                "preserved_fact": entry["fact"],
                "separate_new_fact": old_current["fact"],
            })
        entries.extend(additions)
        validate_memory_state(entries)
        snapshot["entries"] = entries

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "conversions": conversions,
        "conversion_count": len(conversions),
    }
    summary_path = args.summary or args.output.with_name(
        args.output.stem + "_correction_summary.json"
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
