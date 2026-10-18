"""Offline LLM-judge scoring of saved validation predictions (evaluation only, never a reward).

Scores every row of one or more ``val/step_XXXX.jsonl`` files with two graders:

* ``J``      - the lenient CORRECT/WRONG judge used for LoCoMo in the Mem0 / Memory-R1 line of
               work (same topic counts, relative or differently formatted dates count), so the
               number is comparable with published LoCoMo "J" scores;
* ``strict`` - the repository's three-way grader (quarl/memsp/llm_judge.py), CORRECT=1,
               PARTIAL=0.5, INCORRECT=0.

Reports token F1 next to both, per question type. The API key is read from the environment or
the repository's gitignored ``.env``; it is never printed.

Usage: python scripts/judge_validation_offline.py --model gpt-4o-mini FILE.jsonl [FILE.jsonl ...]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path

J_PROMPT = """Your task is to label an answer to a question as "CORRECT" or "WRONG". You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold}
Generated answer: {pred}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""

STRICT_PROMPT = """You grade an answer to a question about a person's life, given the reference answer.
Question: {question}
Reference answer: {gold}
Model answer: {pred}

Reply with exactly one word:
CORRECT   - the model answer commits to ONE answer conveying the reference information (different wording, order or date format is fine) and adds nothing the question did not ask for.
PARTIAL   - it contains the reference information but adds other facts or items the question did not ask for; or it gives only part of the reference information (part of a list, month without the day).
INCORRECT - it names a different thing, date (even one day off), count or period; contradicts the reference; is empty, evasive or "unknown"; or offers several candidates (two or more dates, "X or Y") for a single-answer question, even if one matches."""

CACHE = Path(__file__).resolve().parent.parent / "outputs" / "judge_cache.jsonl"


def load_key() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    env = Path(__file__).resolve().parent.parent / ".env"
    for line in env.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return
    sys.exit("OPENAI_API_KEY not found in environment or .env")


def parse_j(text: str):
    t = (text or "").upper()
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        label = str(json.loads(text[start:end]).get("label", "")).upper()
        if label in ("CORRECT", "WRONG"):
            return 1.0 if label == "CORRECT" else 0.0
    except (ValueError, json.JSONDecodeError, AttributeError):
        pass
    has_c, has_w = "CORRECT" in t, "WRONG" in t
    if has_c != has_w:
        return 1.0 if has_c else 0.0
    return None


def parse_strict(text: str):
    word = (text or "").strip().upper().strip(".")
    labels = {"CORRECT": 1.0, "PARTIAL": 0.5, "INCORRECT": 0.0}
    if word in labels:
        return labels[word]
    # a local judge may wrap the word (markdown, a trailing sentence): take the last label word
    import re
    found = re.findall(r"\b(INCORRECT|PARTIAL|CORRECT)\b", word)
    return labels[found[-1]] if found else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-rows", action="store_true",
                    help="write <file>.judged.jsonl with per-row J/strict next to each input")
    # 2026-10-15 (user rule: no automated paid judging): a local OpenAI-compatible server
    # (SGLang serving a frozen Qwen3-32B) is the default use; the paid OpenAI API is only
    # reachable with an explicit --allow-paid-api.
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint of a local judge server, e.g. http://cn19:30000/v1")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="completion budget; a thinking judge needs room for its reasoning (default 200/4 "
                         "for the paid API, 4096 for a local server)")
    ap.add_argument("--allow-paid-api", action="store_true",
                    help="required to call the paid OpenAI API (no --base-url)")
    args = ap.parse_args()
    from openai import OpenAI

    if args.base_url:
        client = OpenAI(base_url=args.base_url, api_key=os.environ.get("LOCAL_JUDGE_API_KEY", "EMPTY"))
    else:
        if not args.allow_paid_api:
            sys.exit("refusing to call the paid OpenAI API without --allow-paid-api (use --base-url for a local judge)")
        load_key()
        client = OpenAI()
    local = bool(args.base_url)
    cache = {}
    if CACHE.exists():
        for line in CACHE.open():
            rec = json.loads(line)
            cache[rec["k"]] = rec["v"]
    cache_out = CACHE.open("a")

    def ask(kind, q, gold, pred):
        prompt = (J_PROMPT if kind == "J" else STRICT_PROMPT).format(question=q, gold=gold, pred=pred)
        k = hashlib.sha256(json.dumps([args.model, kind, prompt]).encode()).hexdigest()
        if k in cache:
            return cache[k]
        parse = parse_j if kind == "J" else parse_strict
        for attempt in range(5):
            try:
                budget = args.max_tokens or (4096 if local else (200 if kind == "J" else 4))
                resp = client.chat.completions.create(
                    model=args.model, temperature=0, max_tokens=budget,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = resp.choices[0].message.content or ""
                if "</think>" in text:  # server without a reasoning parser: drop the thinking
                    text = text.rsplit("</think>", 1)[1]
                v = parse(text.strip())
                if v is not None:
                    cache[k] = v
                    cache_out.write(json.dumps({"k": k, "v": v}) + "\n"); cache_out.flush()
                    return v
            except Exception as exc:  # rate limits / transient errors
                last = exc
                time.sleep(2 ** attempt)
        return None

    for path in args.files:
        rows = [json.loads(l) for l in open(path)]
        jobs = []
        with cf.ThreadPoolExecutor(args.workers) as ex:
            class _Done:
                def __init__(self, v): self.v = v
                def result(self): return self.v

            for r in rows:
                pred = str(r.get("prediction", r.get("pred")) or "")  # val jsonl / eval_zero_shot.py
                gold = str(r.get("gold") or "")
                # 2026-10-01: a missing/empty answer (no <answer> tag -- 18-24% of
                # UNTRAINED validation rows) is INCORRECT, never sent to the grader:
                # gpt-4o-mini marked an empty model answer CORRECT 97% of the time,
                # inflating every step-0 baseline by ~+0.2 on those rows.
                if not pred.strip() or pred.strip().lower() == "none":
                    jobs.append((r, _Done(0.0), _Done(0.0)))
                    continue
                jobs.append((r, ex.submit(ask, "J", r["question"], gold, pred),
                             ex.submit(ask, "strict", r["question"], gold, pred)))
            per = collections.defaultdict(lambda: collections.defaultdict(list))
            failures = 0
            saved = open(path + ".judged.jsonl", "w") if args.save_rows else None
            for r, fj, fs in jobs:
                j, s = fj.result(), fs.result()
                if saved is not None:
                    saved.write(json.dumps({**r, "judge_J": j, "judge_strict": s, "judge_model": args.model}) + "\n")
                if j is None or s is None:
                    failures += 1
                    continue
                f1 = float(r.get("score", r.get("f1", 0)) or 0)  # val/question_micro_f1 row value, or harness f1
                qtype = r.get("qtype") or {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}.get(r.get("category"), "?")
                for key in ("ALL", qtype):
                    per[key]["f1"].append(f1); per[key]["J"].append(j); per[key]["strict"].append(s)
                    per[key]["j_but_f1_lt_.5"].append(float(j == 1.0 and f1 < 0.5))
        if saved is not None:
            saved.close()
        mode = rows[0].get("validation_evidence_mode", "?") if rows else "?"
        print(f"\n{path}\n  mode={mode} judge={args.model} rows={len(rows)} judge_failures={failures}")
        print(f"  {'qtype':14s} {'n':>4s} {'tokenF1':>8s} {'J':>6s} {'strict':>7s} {'J&F1<.5':>8s}")
        for key in ["ALL"] + sorted(k for k in per if k != "ALL"):
            v = per[key]
            mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
            print(f"  {key:14s} {len(v['f1']):4d} {mean(v['f1']):8.3f} {mean(v['J']):6.3f} "
                  f"{mean(v['strict']):7.3f} {mean(v['j_but_f1_lt_.5']):8.3f}")


if __name__ == "__main__":
    main()
