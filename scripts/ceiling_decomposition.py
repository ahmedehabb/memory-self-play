"""Paired per-question ceiling decomposition (evaluation only).

Joins a judged gold-evidence validation (answer quality with perfect evidence) with a judged
full-pipeline validation of the same questions, and attributes every pipeline loss to a stage:

  label/hard      : wrong even with gold evidence (reasoning, ambiguous or noisy label)
  writer_missing  : gold evidence turns not cited by ANY bank entry
  retrieval_miss  : cited in the bank, but no citing entry's fact text appears in the solver trajectory
  answer_select   : a citing entry was retrieved, the answer is still wrong

Inputs are `<val>.jsonl.judged.jsonl` files from scripts/judge_validation_offline.py --save-rows.
Usage: python scripts/ceiling_decomposition.py GOLD.judged.jsonl PIPE.judged.jsonl PIPE_memory.json [--dump N]
"""
from __future__ import annotations

import ast
import collections
import json
import sys


def load(path):
    return {(r["conversation"], r["question"]): r for r in map(json.loads, open(path))}


def as_list(v):
    if isinstance(v, list):
        return v
    try:
        return ast.literal_eval(v) if v else []
    except (ValueError, SyntaxError):
        return []


def main():
    gold_path, pipe_path, mem_path = sys.argv[1:4]
    dump = int(sys.argv[sys.argv.index("--dump") + 1]) if "--dump" in sys.argv else 0
    gold, pipe = load(gold_path), load(pipe_path)
    memory = json.load(open(mem_path))
    cite_index = {}  # (conv, span) -> list of facts citing it (current or history)
    for conv, bank in memory.items():
        for e in bank["entries"]:
            spans = set(as_list(e.get("source_span_ids")))
            for h in as_list(e.get("history")):
                if isinstance(h, dict):
                    spans |= set(as_list(h.get("source_span_ids")))
            for s in spans:
                cite_index.setdefault((conv, str(s)), []).append(str(e.get("fact", "")))

    buckets = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for key, p in pipe.items():
        g = gold.get(key)
        if g is None or p.get("judge_J") is None or g.get("judge_J") is None:
            continue
        qt = p.get("qtype", "?")
        gj, pj = float(g["judge_J"]), float(p["judge_J"])
        if gj >= 1 and pj >= 1:
            b = "both_correct"
        elif gj < 1 and pj < 1:
            b = "both_wrong(label/hard)"
        elif gj < 1 and pj >= 1:
            b = "pipeline_only_correct"
        else:
            ev = [str(x) for x in as_list(p.get("evidence_ids"))]
            citing = [f for s in ev for f in cite_index.get((p["conversation"], s), [])]
            resp = str(p.get("response", ""))
            if not citing:
                b = "loss:writer_missing"
            elif not any(f and f[:60] in resp for f in citing):
                b = "loss:retrieval_miss"
            else:
                b = "loss:answer_select"
            examples[b].append((qt, p["question"], p["gold"], p["prediction"], citing[:2]))
        if b == "both_wrong(label/hard)":
            examples[b].append((qt, p["question"], p["gold"], g["prediction"], [p["prediction"]]))
        buckets[qt][b] += 1
        buckets["ALL"][b] += 1

    order = ["both_correct", "pipeline_only_correct", "loss:writer_missing", "loss:retrieval_miss",
             "loss:answer_select", "both_wrong(label/hard)"]
    print(f"{'qtype':12s} {'n':>4s} " + " ".join(f"{o[:18]:>18s}" for o in order))
    for qt in ["ALL", "single_hop", "multi_hop", "temporal", "open_domain"]:
        c = buckets.get(qt)
        if not c:
            continue
        n = sum(c.values())
        print(f"{qt:12s} {n:4d} " + " ".join(f"{c[o]:>4d} ({c[o] / n:5.1%})".rjust(18) for o in order))
    for b, ex in examples.items():
        for qt, q, gold_ans, pred, extra in ex[:dump]:
            print(f"\n[{b}] {qt} | Q: {q}\n   gold: {gold_ans}\n   pred: {str(pred)[:160]}\n   extra: {str(extra)[:300]}")


if __name__ == "__main__":
    main()
