"""Build an immutable writer-reward replay bank from accepted proposer logs.

Only self-generated questions that cleared the run's real gates, role-
eligibility checks, and at least one successful post-write memory solver branch
are included.  This last requirement is important: "gate-valid" alone does not
show that the question was actually solvable through the trained pipeline.
Official or other human-authored dataset QA is not an accepted input schema.
Exact question/answer pairs are deduplicated per stream.  The bank retains
evidence ids so the trainer can exclude questions whose evidence lies after a
candidate memory's session cutoff.  No memory content participates in
selection.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path


def normalize(value: object) -> str:
    return " ".join(str(value or "").lower().split())


def _successful_downstream_f1(record: dict, threshold: float) -> float | None:
    successful = []
    for branch in record.get("downstream_branches") or []:
        if branch.get("judge_memory_sufficient") != 1:
            continue
        if branch.get("answer_contract_valid") is not True:
            continue
        score = branch.get("answer_reward", branch.get("token_f1"))
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        if float(score) >= threshold:
            successful.append(float(score))
    return max(successful) if successful else None


def build(
    patterns: list[str], excluded_runs: set[str], *, solver_f1_threshold: float = 0.5,
) -> tuple[list[dict], dict]:
    files = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    rows, seen = [], set()
    rejected = Counter()
    for filename in files:
        with open(filename, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if str(record.get("run", "")) in excluded_runs:
                    rejected["excluded_run"] += 1
                    continue
                if not record.get("valid"):
                    rejected["invalid"] += 1
                    continue
                if not record.get("eligible_for_role_training", False):
                    rejected["ineligible"] += 1
                    continue
                gates = record.get("gates") or {}
                if (gates.get("A_grounding") or {}).get("passed") is not True:
                    rejected["not_direct_evidence_verified"] += 1
                    continue
                verified_solver_f1 = _successful_downstream_f1(
                    record, solver_f1_threshold
                )
                if verified_solver_f1 is None:
                    rejected["no_successful_post_write_solver_branch"] += 1
                    continue
                question = record.get("question") or record.get("q")
                answer = record.get("proposed_answer") or record.get("a")
                evidence = record.get("selected_evidence_ids") or []
                stream_id = str(record.get("stream_id", ""))
                key = (stream_id, normalize(question), normalize(answer))
                if not stream_id or not all(key[1:]) or not evidence:
                    rejected["missing_required_field"] += 1
                    continue
                if key in seen:
                    rejected["exact_duplicate"] += 1
                    continue
                seen.add(key)
                stable_id = hashlib.blake2b(
                    json.dumps(key, ensure_ascii=False).encode(), digest_size=10
                ).hexdigest()
                rows.append({
                    "id": stable_id,
                    "stream_id": stream_id,
                    "q": str(question),
                    "a": str(answer),
                    "qtype": str(record.get("qtype", "unknown")),
                    "evidence_ids": [str(value) for value in evidence],
                    "kind": "hidden_replay",
                    "origin": "self_play_generated",
                    "replay_eligible": True,
                    "verification_stage": "post_write_memory_solver_success",
                    "verified_solver_f1": verified_solver_f1,
                    "source_run": str(record.get("run", "")),
                    "source_step": int(record.get("step", 0)),
                    "split": "reward" if int(stable_id, 16) % 2 == 0 else "evaluation",
                })
    answers_by_question = {}
    for row in rows:
        key = (row["stream_id"], normalize(row["q"]))
        answers_by_question.setdefault(key, set()).add(normalize(row["a"]))
    conflicting = {
        key for key, answers in answers_by_question.items() if len(answers) > 1
    }
    if conflicting:
        kept = []
        for row in rows:
            if (row["stream_id"], normalize(row["q"])) in conflicting:
                rejected["conflicting_answer_for_same_question"] += 1
            else:
                kept.append(row)
        rows = kept
    rows.sort(key=lambda row: (row["stream_id"], row["id"]))
    return rows, {
        "files": len(files),
        "questions": len(rows),
        "streams": len({row["stream_id"] for row in rows}),
        "qtypes": dict(Counter(row["qtype"] for row in rows)),
        "splits": dict(Counter(row["split"] for row in rows)),
        "rejected": dict(rejected),
        "excluded_runs": sorted(excluded_runs),
        "solver_f1_threshold": solver_f1_threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--exclude-run", action="append", default=[])
    parser.add_argument("--solver-f1-threshold", type=float, default=0.5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0.0 <= args.solver_f1_threshold <= 1.0:
        parser.error("--solver-f1-threshold must be in [0, 1]")
    rows, summary = build(
        args.paths,
        set(args.exclude_run),
        solver_f1_threshold=args.solver_f1_threshold,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
