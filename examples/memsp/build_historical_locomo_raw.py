#!/usr/bin/env python3
"""Convert the unreleased LoCoMo conversations into an unlabeled raw corpus.

Input is the authors' historical initial-release archive (raw dialogue only).
Conversations that are part of the public benchmark file are excluded, so the
result is disjoint from every train/val/test conversation in
``data/raw/locomo10.json``.  The output uses the same ``conversation`` schema as
``locomo10.json`` (so ``load_locomo`` and every downstream builder work
unchanged) but has NO ``qa`` and NO event annotations by construction, and
sample ids are ``hist-<n>`` so a historical world can never be mistaken for a
benchmark ``conv-<n>`` stream.

Repairs (audited by scripts/audit_locomo_history.py): turns with no usable text
(image-only turns without caption, whitespace-only turns) are dropped and the
remaining ``dia_id`` values renumbered to ``D<session>:<position>``.  Nothing
else is edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

SESSION_RE = re.compile(r"session_(\d+)$")


def _clean_session(turns: list[dict], number: int) -> tuple[list[dict], int]:
    kept, dropped = [], 0
    for turn in turns:
        text = (turn.get("text") or "").strip()
        if not text and not turn.get("blip_caption"):
            dropped += 1
            continue
        row = {k: v for k, v in turn.items() if k not in {"dia_id"}}
        row["dia_id"] = f"D{number}:{len(kept) + 1}"
        if "text" in row:
            row["text"] = text
        kept.append(row)
    return kept, dropped


def convert(archive: Path, benchmark: Path) -> tuple[list[dict], dict]:
    bench_ids = {
        s["sample_id"].removeprefix("conv-")
        for s in json.loads(benchmark.read_text(encoding="utf-8"))
    }
    samples, dropped_turns = [], {}
    with zipfile.ZipFile(archive) as z:
        members = {}
        for name in z.namelist():
            m = re.fullmatch(r"locomo/(\d+)\.json", name)
            if m:
                members[m.group(1)] = name
        missing_bench = bench_ids - set(members)
        if missing_bench:
            raise ValueError(f"archive lacks benchmark ids {sorted(missing_bench)}")
        for cid in sorted(set(members) - bench_ids, key=int):
            raw = json.loads(z.read(members[cid]))
            if "qa" in raw or "event_summary" in raw:
                raise ValueError(f"archive conversation {cid} unexpectedly carries labels")
            conv = {"speaker_a": raw["speaker_a"], "speaker_b": raw["speaker_b"]}
            dropped = 0
            numbers = sorted(
                int(SESSION_RE.fullmatch(k).group(1)) for k, v in raw.items()
                if SESSION_RE.fullmatch(k) and isinstance(v, list)
            )
            for number in numbers:
                turns, n_drop = _clean_session(raw[f"session_{number}"], number)
                dropped += n_drop
                if not turns:
                    continue
                conv[f"session_{number}_date_time"] = raw[f"session_{number}_date_time"]
                conv[f"session_{number}"] = turns
            dropped_turns[cid] = dropped
            samples.append({"sample_id": f"hist-{cid}", "conversation": conv})
    return samples, {
        "excluded_benchmark_ids": sorted(bench_ids, key=int),
        "conversations": len(samples),
        "dropped_textless_turns": {k: v for k, v in dropped_turns.items() if v},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path("data/raw/locomo10.json"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/locomo_historical25_unlabeled.json"))
    args = parser.parse_args()
    samples, summary = convert(args.archive, args.benchmark)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(samples, ensure_ascii=False, indent=1)
    args.output.write_text(payload, encoding="utf-8")
    summary["sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    summary["output"] = str(args.output)
    print(json.dumps(summary, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
