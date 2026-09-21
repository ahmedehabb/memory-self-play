#!/usr/bin/env python
"""Offline audit of false acceptances: re-judge questions that passed every gate.

The training gates use the policy being trained, so they cannot report their own
blind spots. This script samples gate-selected proposer candidates and asks an
independent closed model (OFFLINE AUDIT ONLY -- never a reward) to grade each on
the criteria a deployed solver would care about. It reports failure rates per
question type so a gate/prompt change can be judged by a measured false-accept
rate rather than by the online training F1.

Usage:
  python scripts/audit_question_false_accepts.py RUN_DIR --min-step 10 --n 120
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import random
import re
import sys

CRITERIA = {
    "answerable": "The answer is fully and correctly determined by the cited evidence alone.",
    "specific": "The answer is specific (not vague such as 'during his teenage years', not tautological).",
    "standalone": "The question mentions no conversation/session/chat/turn/label/ID or where a fact appeared, and is unambiguous without them.",
    "single_need": "The question asks for ONE information need (not two joined questions).",
    "natural": "A real person plausibly asks this about someone they talk to; not a contrived retrieval puzzle.",
}

PROMPT = """You audit generated question-answer pairs for a personal-memory benchmark.
Evidence (verbatim dialogue turns):
{evidence}

Question: {question}
Proposed answer: {answer}

For each criterion answer true/false. Criteria:
{criteria}

Reply with ONLY a JSON object mapping each criterion name to true/false, plus "note" (<=20 words on the main flaw, or "").""".strip()


def load_selected(run_dir, min_step):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "proposer_candidates", "step_*.jsonl"))):
        step = int(re.search(r"step_(\d+)", path).group(1))
        if step < min_step:
            continue
        for line in open(path):
            r = json.loads(line)
            if r.get("selected_for_solver") and r.get("question"):
                rows.append(r)
    return rows


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        key = (r["stream_id"], r["question"].strip().lower())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def judge(client, model, r):
    ev = "\n".join(f"[{s.get('timestamp','')}] {s['text']}" for s in r["source_spans"])
    prompt = PROMPT.format(
        evidence=ev, question=r["question"], answer=r["proposed_answer"],
        criteria="\n".join(f"- {k}: {v}" for k, v in CRITERIA.items()),
    )
    resp = client.chat.completions.create(
        model=model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(resp.choices[0].message.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--min-step", type=int, default=0)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env):
        for line in open(env):
            m = re.match(r"\s*(?:export\s+)?OPENAI_API_KEY=(.*)", line)
            if m and not os.environ.get("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = m.group(1).strip().strip("'\"")
    from openai import OpenAI
    client = OpenAI()

    rows = dedupe(load_selected(args.run_dir, args.min_step))
    random.Random(args.seed).shuffle(rows)
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r["qtype"]].append(r)
    per = max(1, args.n // max(1, len(by_type)))
    sample = [r for q in by_type.values() for r in q[:per]]
    print(f"{len(rows)} unique selected questions; judging {len(sample)}", file=sys.stderr)

    with cf.ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(lambda r: judge(client, args.model, r), sample))

    stats = collections.defaultdict(lambda: collections.Counter())
    out = []
    for r, v in zip(sample, verdicts):
        t = r["qtype"]
        stats[t]["n"] += 1
        bad = [k for k in CRITERIA if not v.get(k, False)]
        for k in bad:
            stats[t][k] += 1
        stats[t]["any_fail"] += bool(bad)
        out.append({"qtype": t, "question": r["question"], "answer": r["proposed_answer"],
                    "failed": bad, "note": v.get("note", "")})
    print(f"{'type':<12}{'n':>4}{'any_fail':>10}" + "".join(f"{k[:10]:>12}" for k in CRITERIA))
    for t, c in stats.items():
        n = c["n"]
        print(f"{t:<12}{n:>4}{c['any_fail']/n:>10.0%}" + "".join(f"{c[k]/n:>12.0%}" for k in CRITERIA))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
