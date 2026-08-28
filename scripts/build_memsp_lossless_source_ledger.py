#!/usr/bin/env python3
"""Add an unbiased, actually lossless source ledger to a MemSP snapshot.

The learned writer remains responsible for compact, retrieval-friendly semantic
entries.  Every non-empty raw conversation turn is additionally retained
verbatim in a fixed within-session chunk, irrespective of whether the writer
cited that turn.  Provenance only proves that a turn was used; it does not prove
that every truth-conditional qualifier in the turn survived summarisation.

The ledger is built without consulting questions, answers, or gold evidence.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from quarl.memsp.stage2_prompts import charged_text, validate_memory_state


def entry_spans(entry: dict[str, Any]) -> set[str]:
    spans = set(map(str, entry.get("source_span_ids") or []))
    for version in entry.get("history") or []:
        spans.update(map(str, version.get("source_span_ids") or []))
    return spans


def raw_turn_fact(turn: dict[str, Any]) -> str:
    speaker = str(turn.get("speaker") or "Unknown speaker").strip()
    text = str(turn.get("text") or "").strip()
    visual = [
        str(value).strip()
        for value in (turn.get("blip_caption") or [])
        if str(value).strip()
    ] if isinstance(turn.get("blip_caption"), list) else [
        str(turn.get("blip_caption") or "").strip()
    ]
    visual = [value for value in visual if value]
    parts = [f"{speaker} said: {text}"] if text else []
    if visual:
        parts.append("Attached visual: " + "; ".join(dict.fromkeys(visual)))
    return " ".join(parts).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--raw-locomo", type=Path, required=True)
    parser.add_argument("--sample-id", required=True, help="For example conv-42")
    parser.add_argument(
        "--tokenizer",
        help="Optional actor tokenizer for exact combined-bank token accounting.",
    )
    parser.add_argument(
        "--chunk-turns",
        type=int,
        default=1,
        help=(
            "Group every non-empty raw turn into fixed within-session chunks. "
            "All chunks are added, including chunks already cited by the writer."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.chunk_turns < 1:
        parser.error("--chunk-turns must be at least 1")

    memory_payload = json.loads(args.memory.read_text(encoding="utf-8"))
    if len(memory_payload) != 1:
        raise ValueError("memory snapshot must contain exactly one stream")
    stream_id, snapshot = next(iter(memory_payload.items()))
    entries = list(snapshot.get("entries") or [])
    _, max_id = validate_memory_state(entries)

    raw_payload = json.loads(args.raw_locomo.read_text(encoding="utf-8"))
    matches = [row for row in raw_payload if row.get("sample_id") == args.sample_id]
    if len(matches) != 1:
        raise ValueError(
            f"expected one raw conversation for {args.sample_id}, found {len(matches)}"
        )
    conversation = matches[0].get("conversation") or {}
    represented = set().union(*(entry_spans(entry) for entry in entries)) if entries else set()
    appended = []
    all_raw_spans = set()
    session_numbers = sorted(
        int(match.group(1))
        for key in conversation
        if (match := re.fullmatch(r"session_(\d+)", str(key)))
    )
    for session_number in session_numbers:
        session_id = f"s{session_number}"
        timestamp = str(
            conversation.get(f"session_{session_number}_date_time") or "unknown"
        )
        session_turns = []
        for fallback_index, turn in enumerate(
            conversation.get(f"session_{session_number}") or [], start=1
        ):
            dia_id = str(turn.get("dia_id") or "")
            dia_match = re.fullmatch(r"D\d+:(\d+)", dia_id)
            turn_number = int(dia_match.group(1)) if dia_match else fallback_index
            span_id = f"{session_id}:{turn_number}"
            all_raw_spans.add(span_id)
            fact = raw_turn_fact(turn)
            if not fact:
                continue
            session_turns.append((span_id, fact))
        for chunk_start in range(0, len(session_turns), args.chunk_turns):
            chunk = session_turns[chunk_start : chunk_start + args.chunk_turns]
            chunk_spans = [span_id for span_id, _fact in chunk]
            fact = " || ".join(fact for _span_id, fact in chunk)
            max_id += 1
            appended.append({
                "id": f"m{max_id}",
                "fact": fact,
                "source_sessions": [{
                    "session_id": session_id,
                    "timestamp": timestamp,
                }],
                "source_span_ids": chunk_spans,
                "history": [],
                "storage_kind": "lossless_source_ledger",
            })
            represented.update(chunk_spans)

    merged = [*entries, *appended]
    validate_memory_state(merged)
    combined_tokens = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        combined_tokens = sum(
            len(tokenizer.encode(charged_text(entry), add_special_tokens=False))
            for entry in merged
        )
    output_snapshot = dict(snapshot)
    output_snapshot.update({
        "entries": merged,
        "n_entries": len(merged),
        "source_ledger": {
            "policy": "all non-empty raw turns verbatim; no QA access",
            "chunk_turns": args.chunk_turns,
            "raw_spans": len(all_raw_spans),
            "previously_represented_raw_spans": len(all_raw_spans & (
                set().union(*(entry_spans(entry) for entry in entries)) if entries else set()
            )),
            "appended_entries": len(appended),
            "represented_raw_spans_after": len(all_raw_spans & represented),
            "combined_token_count": combined_tokens,
            "original_writer_budget": snapshot.get("budget"),
        },
    })
    if combined_tokens is not None:
        output_snapshot["n_tokens"] = combined_tokens
    output = {stream_id: output_snapshot}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "stream_id": stream_id,
        "writer_entries": len(entries),
        "ledger_entries_added": len(appended),
        "merged_entries": len(merged),
        **output_snapshot["source_ledger"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
