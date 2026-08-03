#!/usr/bin/env python3
"""Re-score saved MemSP validation artifacts with the current search contract.

The original artifact is never overwritten.  Each input ``step_XXXX.jsonl``
produces ``step_XXXX_strict_rescored.jsonl`` beside it.  This script imports
the live scoring implementation instead of copying its rules, preventing the
offline evaluator from drifting from training/validation again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

# Support direct execution from ``examples/memsp`` without relying on an
# editable install of SSP being active in the caller's environment.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quarl.memsp.scoring import search_contract_valid, solver_search_evidence_valid


def validation_files(paths: Iterable[str]) -> list[Path]:
    found: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            found.add(path)
        elif path.is_dir():
            found.update(path.glob("val/step_*.jsonl"))
            found.update(path.glob("step_*.jsonl"))
        else:
            raise FileNotFoundError(path)
    return sorted(
        path for path in found
        if not path.name.endswith(("_rescored.jsonl", "_strict_rescored.jsonl"))
    )


def rescore_file(path: Path, *, write: bool) -> dict[str, float | int | str]:
    records: list[dict] = []
    raw_sum = 0.0
    strict_sum = 0.0
    invalid = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        original = float(record.get("score", 0.0))
        response = record.get("response", "")
        valid = solver_search_evidence_valid(response, record.get("search_mode", 1))
        strict = original if valid else 0.0
        raw_sum += original
        strict_sum += strict
        invalid += int(not valid)
        record["score_original"] = original
        record["search_contract_valid"] = search_contract_valid(response)
        record["search_evidence_valid"] = valid
        record["score"] = strict
        records.append(record)

    if not records:
        raise ValueError(f"empty validation artifact: {path}")

    output = path.with_name(f"{path.stem}_strict_rescored.jsonl")
    if write:
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(temporary, output)

    count = len(records)
    return {
        "path": str(path),
        "output": str(output),
        "questions": count,
        "invalid_search_contracts": invalid,
        "raw_f1": raw_sum / count,
        "strict_f1": strict_sum / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Run dirs, val dirs, or JSONL files")
    parser.add_argument(
        "--dry-run", action="store_true", help="Report corrections without writing siblings"
    )
    args = parser.parse_args()
    files = validation_files(args.paths)
    if not files:
        raise SystemExit("no validation JSONL files found")
    for path in files:
        print(json.dumps(rescore_file(path, write=not args.dry_run), sort_keys=True))


if __name__ == "__main__":
    main()
