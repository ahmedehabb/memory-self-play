"""Build a writer-reward bank from official LoCoMo memory questions.

The bank is conversation-scoped and retains official evidence span ids, so a
streaming writer is only examined on questions whose evidence has already
occurred.  A stable hash creates disjoint reward and evaluation folds.
Open-domain and adversarial categories are excluded because they do not test
whether the writer preserved conversation evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from quarl.memsp.locomo import apply_locomo_qa_repairs


CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 4: "single_hop"}


def build(path: str, streams: set[str]) -> tuple[list[dict], dict]:
    samples = apply_locomo_qa_repairs(json.load(open(path, encoding="utf-8")))
    rows = []
    rejected = Counter()
    for sample in samples:
        stream_id = f"locomo_{sample['sample_id']}"
        if streams and stream_id not in streams:
            rejected["stream_not_selected"] += len(sample.get("qa", []))
            continue
        for qa in sample.get("qa", []):
            category = qa.get("category")
            if category not in CATEGORY_NAMES:
                rejected["non_memory_category"] += 1
                continue
            question, answer = qa.get("question"), qa.get("answer")
            evidence = []
            for raw_id in qa.get("evidence", []):
                match = re.fullmatch(r"[DS](\d+):(\d+)", str(raw_id), re.I)
                if match:
                    evidence.append(f"s{int(match.group(1))}:{int(match.group(2))}")
            if not question or answer is None or not evidence:
                rejected["missing_question_answer_or_evidence"] += 1
                continue
            identity = (stream_id, str(question), str(answer), tuple(evidence))
            stable_id = hashlib.blake2b(
                json.dumps(identity, ensure_ascii=False).encode(), digest_size=10
            ).hexdigest()
            rows.append({
                "id": stable_id,
                "stream_id": stream_id,
                "q": str(question),
                "a": str(answer),
                "qtype": CATEGORY_NAMES[category],
                "evidence_ids": evidence,
                "kind": "hidden_replay",
                "source_run": "official_locomo",
                "source_step": 0,
                "split": "reward" if int(stable_id, 16) % 2 == 0 else "evaluation",
            })
    rows.sort(key=lambda row: (row["stream_id"], row["id"]))
    return rows, {
        "questions": len(rows),
        "streams": len({row["stream_id"] for row in rows}),
        "qtypes": dict(Counter(row["qtype"] for row in rows)),
        "splits": dict(Counter(row["split"] for row in rows)),
        "rejected": dict(rejected),
        "selected_streams": sorted(streams),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo", default="data/raw/locomo10.json")
    parser.add_argument("--stream", action="append", default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows, summary = build(args.locomo, set(args.stream))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
