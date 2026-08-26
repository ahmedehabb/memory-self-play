"""M5.1: zero-shot memory-QA evaluation harness.

Protocol: stream a benchmark conversation through the writer (window by window,
entries appended to one per-conversation memory under a total budget) -> committed
M -> solver answers the OFFICIAL benchmark questions from M alone. Reports
per-category accuracy (EM + judge model-match).

Writer/solver run against an OpenAI-compatible endpoint, so the same harness
evaluates:
  - the frozen-writer baseline (base checkpoint endpoint) — zero-cost baseline
  - trained checkpoints (serve them with vllm/sglang first)
  - the no-memory ceiling: --mode full-history stuffs the raw dialog instead of M

Usage:
  python examples/memsp/eval_zero_shot.py --base-url http://hkn0905:5000/v1 \
      --model judge --benchmark locomo --mode memory --tag frozen_writer
"""

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(REPO))
from quarl.memsp.stage2_prompts import (  # noqa: E402
    WRITER_OPS_SYSTEM, WRITER_OPS_TEMPLATE, apply_ops_locally, charged_text, parse_ops,
    render_memory, render_sessions,
)
from quarl.memsp.locomo import apply_locomo_qa_repairs  # noqa: E402

SOLVER_SYSTEM = "You are a helpful assistant answering questions from your long-term memory."
SOLVER_SEARCH_TEMPLATE = (
    "You have a long-term memory store about past conversations. It is too large to "
    "show in full, so you must SEARCH it: emit a query inside <search> and </search> "
    "and the top matching memory entries will be returned inside <information> and "
    "</information>. Search as many times as you need (rephrase if results are poor). "
    "Memory entries may carry bracketed session timestamps; resolve relative time "
    "expressions against them. Then reason briefly inside <think> and </think> and "
    "give a short final answer (entity/date/number) inside <answer> and </answer>.\n\n"
    "Question: {question}"
)
SOLVER_TEMPLATE = (
    "Your long-term memory about past conversations:\n{memory}\n\n"
    "Answer the question using ONLY this memory. Memory entries may carry bracketed session "
    "timestamps; resolve relative time expressions against them. Reason briefly inside <think> "
    "and </think>, then give a short final answer inside <answer> and </answer>.\n\nQuestion: {question}"
)

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
ENTRY_RE = re.compile(r"^\s*[-*]\s+(.+)$", re.MULTILINE)


def normalize(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def em_f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    em = float(p == g or (g and g in p))
    pt, gt = p.split(), g.split()
    common = len(set(pt) & set(gt))
    if not pt or not gt or common == 0:
        return em, 0.0
    prec, rec = common / len(pt), common / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def load_longmemeval(path, limit):
    """LongMemEval: one official question per haystack of ~50 sessions.

    Emits the same conversation structure as load_locomo; category = question_type.
    The question_date is appended to the question so temporal reasoning is possible.
    """
    items = json.load(open(path))
    convs = []
    for it in items[: limit or None]:
        sessions = []
        for sid, date, sess in zip(it["haystack_session_ids"], it["haystack_dates"], it["haystack_sessions"]):
            turns = [
                {"speaker": "user" if m.get("role") == "user" else "assistant", "text": m.get("content") or ""}
                for m in sess if m.get("content")
            ]
            if turns:
                sessions.append({"session_id": str(sid), "timestamp": str(date), "turns": turns})
        q = it["question"]
        if it.get("question_date"):
            q = f"{q} (question asked on {it['question_date']})"
        convs.append({
            "conv_id": it["question_id"],
            "sessions": sessions,
            "qa": [{"question": q, "answer": it["answer"], "category": it.get("question_type", "unknown")}],
        })
    return convs


def load_locomo(path, limit):
    convs = []
    samples = apply_locomo_qa_repairs(json.load(open(path)))
    for sample in samples[: limit or None]:
        conv = sample["conversation"]
        sessions, k = [], 1
        while f"session_{k}" in conv:
            turns = []
            for t in conv[f"session_{k}"] or []:
                text = t.get("text") or ""
                if t.get("blip_caption"):
                    text = f"{text} [shared photo: {t['blip_caption']}]".strip()
                turns.append({"speaker": t["speaker"], "text": text})
            if turns:
                sessions.append({"session_id": f"s{k}", "timestamp": conv.get(f"session_{k}_date_time", ""), "turns": turns})
            k += 1
        qa = [q for q in sample["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("answer") is not None]
        convs.append({"conv_id": sample["sample_id"], "sessions": sessions, "qa": qa})
    return convs


class Runner:
    def __init__(self, base_url, model, api_key="none", timeout=120, tokenizer=None):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model = model
        self.tokenizer = tokenizer

    def chat(self, system, user, temperature=0.0, max_tokens=700):
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature, max_tokens=max_tokens,
        )
        return r.choices[0].message.content.strip()

    def write_memory(self, sessions, budget_base=128, budget_per_session=100, budget_cap=4096):
        """Stage-4 protocol (matches training): maintain ONE store across the
        stream via ADD/UPDATE/DELETE ops under the per-session budget schedule."""
        entries, next_id = [], 0
        for k, sess in enumerate(sessions):
            budget = min(budget_cap, budget_base + budget_per_session * (k + 1))
            bank_tokens = (
                sum(len(self.tokenizer.encode(charged_text(e), add_special_tokens=False)) for e in entries)
                if self.tokenizer is not None
                else sum(len(charged_text(e).split()) for e in entries)
            )
            prompt = WRITER_OPS_TEMPLATE.format(
                budget=budget, bank_tokens=bank_tokens, bank_entries=len(entries),
                shown_entries=len(entries), memory=render_memory(entries), sessions=render_sessions([sess]))
            try:
                out = self.chat(WRITER_OPS_SYSTEM, prompt, temperature=0.0, max_tokens=1400)
            except Exception:
                continue
            ops = parse_ops(out)
            counter = None if self.tokenizer is None else (
                lambda text: len(self.tokenizer.encode(text, add_special_tokens=False))
            )
            entries, next_id, _ = apply_ops_locally(
                entries, ops, budget, next_id, count_tokens=counter
            )
        return [e["text"] for e in entries]

    def solve(self, memory_text, question):
        try:
            out = self.chat(SOLVER_SYSTEM, SOLVER_TEMPLATE.format(memory=memory_text, question=question),
                            temperature=0.0, max_tokens=400)
        except Exception:
            return ""
        m = ANSWER_RE.search(out)
        return (m.group(1) if m else out).strip()

    def solve_search(self, entries, question, topk=3, max_rounds=4):
        """M6.4 protocol: solver searches the memory (<search>q</search> ->
        <information>top entries</information> loop), mirroring training."""
        from rank_bm25 import BM25Okapi

        tok = lambda t: re.findall(r"\w+", t.lower())
        bm25 = BM25Okapi([tok(e) for e in entries]) if entries else None
        messages = [{"role": "system", "content": SOLVER_SYSTEM},
                    {"role": "user", "content": SOLVER_SEARCH_TEMPLATE.format(question=question)}]
        for _ in range(max_rounds):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=400,
                    stop=["</search>"],
                )
            except Exception:
                return ""
            out = r.choices[0].message.content or ""
            m = ANSWER_RE.search(out)
            if m:
                return m.group(1).strip()
            q = re.search(r"<search>(.*)$", out, re.DOTALL)
            if q is None or bm25 is None:
                break
            query = q.group(1).strip()
            scores = bm25.get_scores(tok(query))
            query_terms = set(tok(query))
            eligible = [i for i, entry in enumerate(entries) if query_terms.intersection(tok(entry))]
            top = sorted(eligible, key=lambda i: scores[i], reverse=True)[:topk]
            info = "\n".join(entries[i] for i in top) or "no results"
            messages.append({"role": "assistant", "content": out + "</search>"})
            messages.append({"role": "user", "content": f"<information>\n{info}\n</information>"})
        # final forced answer round
        messages.append({"role": "user", "content": "Now give your final answer inside <answer> and </answer>."})
        try:
            r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                    temperature=0.0, max_tokens=200)
            out = r.choices[0].message.content or ""
        except Exception:
            return ""
        m = ANSWER_RE.search(out)
        return (m.group(1) if m else out).strip()

    def model_match(self, question, gold, answer):
        prompt = (f"Question: {question}\nModel Answer: {answer}\nReference Answer: {gold}\n\n"
                  "Is the model answer consistent with the reference answer in meaning? "
                  'Respond only with "Correct" or "Wrong".')
        try:
            out = self.chat("You are a professional judge of answer correctness.", prompt, 0.0, 6)
            return out.strip().casefold() == "correct"
        except Exception:
            return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct",
                   help="HF tokenizer used for exact memory-budget accounting")
    p.add_argument("--judge-url", default=None, help="separate judge endpoint (default: same as policy)")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--benchmark", default="locomo", choices=["locomo", "longmemeval"])
    p.add_argument("--locomo-path", default=str(REPO / "data/raw/locomo10.json"))
    p.add_argument("--longmemeval-path", default=str(REPO / "data/raw/longmemeval/longmemeval_s"))
    p.add_argument("--mode", default="memory", choices=["memory", "full-history"])
    p.add_argument("--budget-base", type=int, default=128)
    p.add_argument("--budget-per-session", type=int, default=100)
    p.add_argument("--budget-cap", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0, help="max conversations")
    p.add_argument("--conv-ids", default="", help="comma-separated conv_ids to keep (val-split filter)")
    p.add_argument("--search-threshold", type=int, default=0,
                   help="memories above this word count are solved via the <search> loop (M6.4)")
    p.add_argument("--max-questions", type=int, default=0, help="max QA per conversation")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tag", default="run")
    p.add_argument("--out-dir", default=str(REPO / "outputs/eval"))
    args = p.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)
    runner = Runner(args.base_url, args.model, tokenizer=tokenizer)
    judge = Runner(args.judge_url or args.base_url, args.judge_model or args.model)

    if args.benchmark == "longmemeval":
        convs = load_longmemeval(args.longmemeval_path, args.limit)
    else:
        convs = load_locomo(args.locomo_path, args.limit)
    if args.conv_ids:
        keep = {c.strip() for c in args.conv_ids.split(",") if c.strip()}
        convs = [c for c in convs if c["conv_id"] in keep]
        print(f"conv-ids filter: {len(convs)} conversations kept ({sorted(keep)})")
    results = []

    for conv in convs:
        if args.mode == "memory":
            entries = runner.write_memory(conv["sessions"], args.budget_base,
                                          args.budget_per_session, args.budget_cap)
            memory_text = "\n".join(f"- {e}" for e in entries) or "- (empty)"
        else:
            memory_text = "\n".join(
                [f"[Session {s['session_id']} — {s.get('timestamp','')}]\n" +
                 "\n".join(f"{t['speaker']}: {t['text']}" for t in s["turns"]) for s in conv["sessions"]]
            )
        mem_words = len(memory_text.split())

        qa = conv["qa"][: args.max_questions or None]

        def eval_q(q):
            if args.mode == "memory" and mem_words > args.search_threshold:
                pred = runner.solve_search(entries, q["question"])
            else:
                pred = runner.solve(memory_text, q["question"])
            em, f1 = em_f1(pred, q["answer"])
            mm = judge.model_match(q["question"], q["answer"], pred) if em == 0 else True
            return {"conv_id": conv["conv_id"], "category": q["category"], "question": q["question"],
                    "gold": str(q["answer"]), "pred": pred, "em": em, "f1": f1, "match": bool(mm),
                    "mem_words": mem_words}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results.extend(ex.map(eval_q, qa))
        print(f"{conv['conv_id']}: mem={mem_words}w  questions={len(qa)}  done", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.benchmark}_{args.mode}_{args.tag}.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    cat_names = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}  # LME uses string categories directly
    print(f"\n=== {args.benchmark} {args.mode} [{args.tag}] n={len(results)} ===")
    print(f"{'category':<14}{'n':<7}{'EM':<8}{'F1':<8}{'judge-match'}")
    summary = {}
    for cat in sorted(by_cat, key=str):
        rs = by_cat[cat]
        em = sum(r["em"] for r in rs) / len(rs)
        f1 = sum(r["f1"] for r in rs) / len(rs)
        mm = sum(r["match"] for r in rs) / len(rs)
        summary[cat_names.get(cat, cat)] = {"n": len(rs), "em": round(em, 4), "f1": round(f1, 4), "match": round(mm, 4)}
        print(f"{str(cat_names.get(cat, cat)):<14}{len(rs):<7}{em:<8.3f}{f1:<8.3f}{mm:.3f}")
    overall = {
        "n": len(results),
        "em": round(sum(r["em"] for r in results) / max(1, len(results)), 4),
        "f1": round(sum(r["f1"] for r in results) / max(1, len(results)), 4),
        "match": round(sum(r["match"] for r in results) / max(1, len(results)), 4),
        "mem_words_mean": round(sum(r["mem_words"] for r in results) / max(1, len(results)), 1),
    }
    print("overall:", overall)
    json.dump({"summary": summary, "overall": overall, "args": vars(args)},
              open(out_dir / f"{args.benchmark}_{args.mode}_{args.tag}_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
