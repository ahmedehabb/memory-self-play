"""Evaluate a chronological writer cache independently of PPO training.

Reports two distinct quantities on official LoCoMo questions:
  * full-bank sufficiency: did the writer store enough information anywhere?
  * retrieved sufficiency: can the deployed bounded retrieval path expose it?

The gap is retrieval failure; failure in both conditions is writer/storage loss.
"""

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.stage2_prompts import normalize_entry, retrieve_entries, solver_view  # noqa: E402
from quarl.memsp.locomo import apply_locomo_qa_repairs  # noqa: E402


def render_solver_memory(entries):
    return "\n".join(f"- {solver_view(e)}" for e in entries) if entries else "(empty)"


def extract_gold_spans(evidence):
    """Normalize every LoCoMo D<session>:<turn> reference, including compounds.

    Some annotations place multiple references in one string (for example
    ``D8:6; D9:17``), so whole-string matching silently under-counts coverage.
    """
    spans = []
    for value in evidence or []:
        for session_idx, turn_idx in re.findall(r"D(\d+):(\d+)", str(value), re.I):
            span = f"s{session_idx}:{turn_idx}"
            if span not in spans:
                spans.append(span)
    return spans

_spec = importlib.util.spec_from_file_location(
    "llm_as_a_judge", REPO / "quarl/utils/llm_as_a_judge.py"
)
_judge_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_judge_mod)


def summarize(rows):
    def rate(key, subset):
        values = [bool(r[key]) for r in subset if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    summary = {"n_questions": len(rows)}
    for key in ("evidence_pass", "oracle_pass", "full_pass", "retrieved_pass"):
        value = rate(key, rows)
        summary[f"{key}_rate"] = round(value, 4) if value is not None else None
    summary["full_bank_evaluated"] = sum(r.get("full_pass") is not None for r in rows)
    full_values = [r["full_pass"] for r in rows if r.get("full_pass") is not None]
    summary["memory_answerable_rate"] = (
        round(sum(bool(v) for v in full_values) / len(full_values), 4)
        if full_values else None
    )
    primary = "full_pass" if full_values else "oracle_pass"
    summary["writer_failure_rate"] = round(
        sum(not bool(r[primary]) for r in rows if r.get(primary) is not None)
        / sum(r.get(primary) is not None for r in rows), 4
    )
    summary["retrieval_failure_rate"] = round(
        sum(r["oracle_pass"] and not r["retrieved_pass"] for r in rows) / len(rows), 4
    )
    summary["evidence_span_any_recall"] = round(rate("evidence_span_any", rows), 4)
    summary["evidence_span_all_recall"] = round(rate("evidence_span_all", rows), 4)
    by_category = {}
    for category in sorted({r["category"] for r in rows}, key=str):
        subset = [r for r in rows if r["category"] == category]
        by_category[str(category)] = {
            "n": len(subset),
            "evidence_pass_rate": round(rate("evidence_pass", subset), 4),
            "oracle_pass_rate": round(rate("oracle_pass", subset), 4),
            "full_pass_rate": (round(rate("full_pass", subset), 4)
                               if rate("full_pass", subset) is not None else None),
            "retrieved_pass_rate": round(rate("retrieved_pass", subset), 4),
        }
    summary["by_category"] = by_category
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--raw", default=str(REPO / "data/raw/locomo10.json"))
    p.add_argument("--streams", default="")
    p.add_argument("--judge-url", required=True)
    p.add_argument("--judge-model", default="judge")
    p.add_argument("--oracle-topk", type=int, default=32,
                   help="Answer-augmented high-recall retrieval for writer-only evaluation.")
    p.add_argument("--solver-topk", type=int, default=8,
                   help="Answer-blind one-search retrieval diagnostic.")
    p.add_argument("--votes", type=int, default=3)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--full-bank-max-entries", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    wanted = {s.strip().removeprefix("locomo_") for s in args.streams.split(",") if s.strip()}
    repaired = apply_locomo_qa_repairs(json.load(open(args.raw)))
    samples = [s for s in repaired if not wanted or s["sample_id"] in wanted]
    tasks = []
    for sample in samples:
        sid = f"locomo_{sample['sample_id']}"
        cache_path = Path(args.cache) / f"{sid}.json"
        if not cache_path.exists():
            continue
        cached = json.load(open(cache_path))
        entries = cached["snapshots"][str(cached["n_sessions"] - 1)]
        for qi, qa in enumerate(sample["qa"]):
            answer = qa.get("answer", qa.get("adversarial_answer", ""))
            retrieved = retrieve_entries(entries, qa["question"], args.solver_topk)
            oracle = retrieve_entries(
                entries, f"{qa['question']} {answer}", args.oracle_topk
            )
            gold_spans = extract_gold_spans(qa.get("evidence", []))
            cited_by_entry = []
            for entry in entries:
                cited = set(normalize_entry(entry)["source_span_ids"])
                cited_by_entry.append(cited)
            evidence_entries = [
                entry for entry, cited in zip(entries, cited_by_entry)
                if cited.intersection(gold_spans)
            ]
            cited_all = set().union(*cited_by_entry) if cited_by_entry else set()
            tasks.append({
                "stream_id": sid,
                "question_idx": qi,
                "question": qa["question"],
                "answer": answer,
                "category": qa.get("category", ""),
                "evidence": qa.get("evidence", []),
                "gold_spans": gold_spans,
                "evidence_span_any": bool(cited_all.intersection(gold_spans)),
                "evidence_span_all": bool(gold_spans) and set(gold_spans).issubset(cited_all),
                "evidence_memory": render_solver_memory(evidence_entries),
                "oracle_memory": render_solver_memory(oracle),
                "full_memory": (render_solver_memory(entries)
                                if len(entries) <= args.full_bank_max_entries else "(skipped)"),
                "retrieved_memory": render_solver_memory(retrieved),
                "retrieved_ids": [e["id"] for e in retrieved],
            })
    if args.limit:
        tasks = tasks[:args.limit]

    judge = _judge_mod.create_sync_llm_judge(
        base_url=args.judge_url, api_key="none", model=args.judge_model
    )

    def evaluate(task):
        row = {k: v for k, v in task.items() if not k.endswith("_memory")}
        for label in ("evidence", "oracle", "full", "retrieved"):
            memory = task[f"{label}_memory"]
            if memory == "(skipped)":
                row[f"{label}_pass"] = None
                row[f"{label}_votes"] = []
                continue
            if memory == "(empty)":
                result = {"sufficient": False, "votes": []}
            else:
                result = judge.sufficiency_check(
                    memory, task["question"], task["answer"],
                    n_votes=args.votes, method="direct"
                )
            row[f"{label}_pass"] = bool(result["sufficient"])
            row[f"{label}_votes"] = [bool(v) for v in result.get("votes", [])]
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(evaluate, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % 50 == 0:
                print(f"judged {i}/{len(tasks)}", flush=True)

    rows.sort(key=lambda r: (r["stream_id"], r["question_idx"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
