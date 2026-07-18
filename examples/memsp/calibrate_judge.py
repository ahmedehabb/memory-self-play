"""Judge calibration harness (plan M0.2 — the gate for everything downstream).

Measures the sufficiency judge's precision/recall against the labeled triples in
data/judge_calibration/calibration.jsonl, sweeping n_votes in {1,3,5} and both
prompt variants ("answer_match", "direct").

For efficiency, MAX_VOTES samples are collected once per (item, method); the
n_votes sweep is computed from vote prefixes (votes are exchangeable i.i.d.
samples at fixed temperature, so a prefix is an unbiased n-vote draw).

GATE: proceed past M0 only if precision >= 0.9 at acceptable recall.

Usage:
  python examples/memsp/calibrate_judge.py --base-url http://hkn0905:5000/v1 --model judge
"""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# load llm_as_a_judge by file path: importing the quarl package would pull in verl
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("llm_as_a_judge", REPO / "quarl/utils/llm_as_a_judge.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
create_sync_llm_judge = _mod.create_sync_llm_judge

MAX_VOTES = 5
N_VOTES_SWEEP = (1, 3, 5)


def render_memory(entries):
    return "\n".join(f"- {e}" for e in entries)


def eval_item(judge, item, method, temperature, max_votes):
    res = judge.sufficiency_check(
        memory=render_memory(item["memory"]),
        question=item["question"],
        golden_answer=item["golden_answer"],
        n_votes=max_votes,
        method=method,
        temperature=temperature,
    )
    return {
        "id": item["id"],
        "kind": item["kind"],
        "category": item["category"],
        "label": item["label_sufficient"],
        "method": method,
        "votes": res["votes"],
        "details": res["details"],
    }


def metrics_at(results, n):
    tp = fp = fn = tn = 0
    by_kind = defaultdict(lambda: [0, 0])  # kind -> [correct, total]
    for r in results:
        pred = sum(r["votes"][:n]) * 2 > n
        lab = bool(r["label"])
        if pred and lab:
            tp += 1
        elif pred and not lab:
            fp += 1
        elif not pred and lab:
            fn += 1
        else:
            tn += 1
        by_kind[r["kind"]][0] += int(pred == lab)
        by_kind[r["kind"]][1] += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(results) if results else 0.0
    return {
        "n_votes": n,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acc_by_kind": {k: round(v[0] / v[1], 4) for k, v in sorted(by_kind.items())},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="judge")
    p.add_argument("--api-key", default="none")
    p.add_argument("--data", default=str(REPO / "data/judge_calibration/calibration.jsonl"))
    p.add_argument("--methods", nargs="+", default=["answer_match", "direct"])
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="debug: only first N items")
    p.add_argument("--max-votes", type=int, choices=(1, 3, 5), default=MAX_VOTES,
                   help="Maximum votes to sample; use 1 for deterministic reasoning judges.")
    p.add_argument("--out-dir", default=str(REPO / "data/judge_calibration"))
    args = p.parse_args()

    items = [json.loads(l) for l in open(args.data)]
    if args.limit:
        items = items[: args.limit]
    judge = create_sync_llm_judge(base_url=args.base_url, api_key=args.api_key, model=args.model)

    all_results = []
    for method in args.methods:
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(eval_item, judge, it, method, args.temperature, args.max_votes)
                    for it in items]
            for i, fut in enumerate(as_completed(futs)):
                results.append(fut.result())
                if (i + 1) % 50 == 0:
                    print(f"[{method}] {i + 1}/{len(items)}", flush=True)
        all_results.extend(results)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "calibration_results.jsonl", "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    print(f"\n{'method':<14}{'n_votes':<8}{'prec':<8}{'rec':<8}{'f1':<8}{'acc':<8}by-kind accuracy")
    for method in args.methods:
        rs = [r for r in all_results if r["method"] == method]
        summary[method] = []
        for n in (n for n in N_VOTES_SWEEP if n <= args.max_votes):
            m = metrics_at(rs, n)
            summary[method].append(m)
            print(f"{method:<14}{n:<8}{m['precision']:<8}{m['recall']:<8}{m['f1']:<8}{m['accuracy']:<8}{m['acc_by_kind']}")

    with open(out_dir / "calibration_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    best = max((m for ms in summary.values() for m in ms), key=lambda m: (m["precision"] >= 0.9, m["f1"]))
    gate = "PASS" if best["precision"] >= 0.9 else "FAIL"
    print(f"\nM0 GATE (precision >= 0.9): {gate}  (best config precision={best['precision']}, recall={best['recall']})")


if __name__ == "__main__":
    main()
