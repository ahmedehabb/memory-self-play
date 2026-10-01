"""Bias audit for memsp.answer_reward_metric=self_judge (evaluation only).

The policy grades its own solver answers during training. This re-grades a sample of those
(question, gold, prediction) triples with an INDEPENDENT grader (gpt-4o-mini, the repo's
strict 3-way prompt) and reports, per training step:

  agreement   exact label agreement (1 / 0.5 / 0)
  bias        mean(self - external): > 0 means the self-judge is more lenient
  lenient%    share of rows where self > external (self says correct, external says not)
  harsh%      share where self < external

Rising bias/lenient% over steps = the policy learning to please its own grader (reward
hacking); flat = the self-judge is a faithful stand-in for an outside judge.

Usage: python scripts/audit_self_judge.py RUN_DIR --steps 1,5,10 [--sample 300] [--model gpt-4o-mini]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_validation_offline import STRICT_PROMPT, load_key, parse_strict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--steps", default="1,5,10")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by-qtype", action="store_true", help="also report per question type")
    ap.add_argument("--dump", type=int, default=0, help="print N disagreement examples per direction")
    args = ap.parse_args()
    load_key()
    from openai import OpenAI

    client = OpenAI()
    rng = random.Random(args.seed)

    def external(q, gold, pred):
        for _ in range(4):
            try:
                resp = client.chat.completions.create(
                    model=args.model, temperature=0, max_tokens=4,
                    messages=[{"role": "user", "content": STRICT_PROMPT.format(question=q, gold=gold, pred=pred)}],
                )
                v = parse_strict(resp.choices[0].message.content or "")
                if v is not None:
                    return v
            except Exception:
                continue
        return None

    print(f"{'step':>5s} {'n':>4s} {'agree':>6s} {'bias':>6s} {'lenient%':>8s} {'harsh%':>7s} {'self_mean':>9s} {'ext_mean':>8s}")
    for step in [int(s) for s in args.steps.split(",") if s.strip()]:
        path = Path(args.run_dir) / "trajectories" / f"step_{step:04d}.jsonl"
        if not path.exists():
            print(f"{step:5d}  (no trajectories file)")
            continue
        rows = [json.loads(l) for l in open(path)]
        rows = [r for r in rows if r.get("solver_answer_reward_metric") == "self_judge"
                and r.get("prediction") not in (None, "") and r.get("solver_raw_answer_reward") is not None]
        # prefer the pure verdict when recorded (blend arms store the blended reward in solver_raw_answer_reward)
        for r in rows:
            if r.get("solver_judge_score") is not None:
                r["solver_raw_answer_reward"] = r["solver_judge_score"]
        rng.shuffle(rows)
        rows = rows[:args.sample]
        with cf.ThreadPoolExecutor(16) as ex:
            ext = list(ex.map(lambda r: external(str(r["question"]), str(r["gold"]), str(r["prediction"])), rows))
        pairs = [(float(r["solver_raw_answer_reward"]), e) for r, e in zip(rows, ext) if e is not None]
        if args.by_qtype:
            groups = {}
            for r, e in zip(rows, ext):
                if e is not None:
                    groups.setdefault(r.get("qtype", "?"), []).append((float(r["solver_raw_answer_reward"]), e))
            for qt, ps in sorted(groups.items()):
                m = len(ps)
                print(f"      {qt:12s} n={m:3d} agree={sum(a == b for a, b in ps) / m:.3f} bias={sum(a - b for a, b in ps) / m:+.3f} "
                      f"lenient={sum(a > b for a, b in ps) / m:.1%} harsh={sum(a < b for a, b in ps) / m:.1%}")
        if args.dump:
            shown = {"lenient": 0, "harsh": 0}
            for r, e in zip(rows, ext):
                if e is None:
                    continue
                s_ = float(r["solver_raw_answer_reward"])
                kind = "lenient" if s_ > e else ("harsh" if s_ < e else None)
                if kind and shown[kind] < args.dump:
                    shown[kind] += 1
                    print(f"      [{kind}] {r.get('qtype')} | Q: {r['question']}\n         gold: {r['gold']}\n         pred: {str(r['prediction'])[:160]}\n         self={s_} ext={e}")
        if not pairs:
            print(f"{step:5d}  (no gradable rows)")
            continue
        n = len(pairs)
        agree = sum(s == e for s, e in pairs) / n
        bias = sum(s - e for s, e in pairs) / n
        lenient = sum(s > e for s, e in pairs) / n
        harsh = sum(s < e for s, e in pairs) / n
        print(f"{step:5d} {n:4d} {agree:6.3f} {bias:+6.3f} {lenient:8.1%} {harsh:7.1%} "
              f"{sum(s for s, _ in pairs) / n:9.3f} {sum(e for _, e in pairs) / n:8.3f}")


if __name__ == "__main__":
    main()
