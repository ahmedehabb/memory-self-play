#!/usr/bin/env python3
"""LLM-as-a-Judge (J) following Memory-R2 Appendix C.1 / Figure 9: gpt-4o-mini, binary CORRECT/WRONG.

Input rows need "question", "gold", "prediction" and "qtype" fields.
Usage: OPENAI_API_KEY=... python3 eval_frameworks/llm_judge_locomo.py preds.jsonl out.jsonl
The key is read from the environment only; never write it into this file.
"""
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'.
You will be given:
(1) a question, (2) a gold (ground truth) answer, (3) a generated answer.
The gold answer is usually concise; the generated answer may be longer.
Be generous: if the generated answer touches on the same topic/date as
the gold, count CORRECT. Different formats for the same date (e.g. "May 7"
vs "7 May") are CORRECT.
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}
First give a one-sentence reasoning, then finish with CORRECT or WRONG. Do
NOT include both.
Return a JSON object with key "label" whose value is exactly "CORRECT"
or "WRONG"."""

KEY = os.environ["OPENAI_API_KEY"]


def judge(row):
    prompt = JUDGE_PROMPT.format(question=row["question"], gold_answer=row["gold"],
                                 generated_answer=row["prediction"] or "")
    body = json.dumps({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {KEY}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                content = json.load(r)["choices"][0]["message"]["content"]
            label = str(json.loads(content).get("label", "")).strip().upper()
            if label in ("CORRECT", "WRONG"):
                return {**row, "judge_label": label, "judge_raw": content}
        except Exception as exc:  # retry on rate limits / transient errors
            err = str(exc)
        time.sleep(2 ** attempt)
    return {**row, "judge_label": "ERROR", "judge_raw": locals().get("err", "")}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src) if l.strip()]
    with ThreadPoolExecutor(max_workers=16) as pool:
        out = list(pool.map(judge, rows))
    with open(dst, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = defaultdict(list)
    for r in out:
        by[r["qtype"]].append(r["judge_label"] == "CORRECT")
    errs = sum(r["judge_label"] == "ERROR" for r in out)
    j = 100 * sum(r["judge_label"] == "CORRECT" for r in out) / len(out)
    print(json.dumps({"file": src, "n": len(out), "errors": errs, "J": round(j, 2),
                      "by_qtype": {k: {"n": len(v), "J": round(100 * sum(v) / len(v), 2)} for k, v in sorted(by.items())}},
                     indent=1))


if __name__ == "__main__":
    main()
