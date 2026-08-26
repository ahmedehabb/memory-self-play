"""Build the judge-calibration set for MemSP (plan M0.2).

Constructs labeled triples (M, q, sufficient?) from LoCoMo by evidence ablation:
  - positive  : memory contains all evidence turns + distractor turns  -> sufficient = 1
  - neg_ablate: memory contains distractor turns only                  -> sufficient = 0
  - neg_partial: (multi-evidence QA only) one evidence turn dropped    -> sufficient = 0

Only QA categories 1 (multi-hop), 2 (temporal), 4 (single-hop) are used: category 3
(open-domain) is answerable parametrically and category 5 (adversarial) has no
grounded answer, so ablation would not produce clean labels for either.

Output: data/judge_calibration/calibration.jsonl with
  {id, memory: [entries], question, golden_answer, label_sufficient, kind, category, sample_id}
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.locomo import apply_locomo_qa_repairs  # noqa: E402


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def answer_absent(gold: str, entries: list) -> bool:
    """True if the normalized gold string appears nowhere in the memory text.

    Guards negative labels against residual derivability: LoCoMo evidence
    annotations are often redundant, so ablating one evidence turn (or even all
    of them) does not guarantee the answer left the memory.
    """
    blob = _norm(" ".join(entries))
    g = _norm(gold)
    if not g:
        return False
    return g not in blob


def turn_to_entry(turn: dict, session_date: str) -> str:
    text = turn.get("text") or ""
    cap = turn.get("blip_caption")
    if cap:
        text = f"{text} [shared photo: {cap}]".strip()
    return f"[{session_date}] {turn['speaker']}: {text}"


def index_conversation(conv: dict):
    """Map dia_id -> formatted memory entry, over all sessions."""
    entries = {}
    k = 1
    while f"session_{k}" in conv:
        date = conv.get(f"session_{k}_date_time", "unknown date")
        for turn in conv[f"session_{k}"] or []:
            entries[turn["dia_id"]] = turn_to_entry(turn, date)
        k += 1
    return entries


def build(args):
    rng = random.Random(args.seed)
    data = apply_locomo_qa_repairs(json.load(open(args.locomo)))

    pos, neg_ablate, neg_partial = [], [], []
    for sample in data:
        conv_idx = index_conversation(sample["conversation"])
        all_ids = list(conv_idx)
        for qi, qa in enumerate(sample["qa"]):
            if qa.get("category") not in (1, 2, 4):
                continue
            ev = qa.get("evidence") or []
            if not ev or any(e not in conv_idx for e in ev):
                continue
            gold = qa.get("answer")
            if gold is None:
                continue
            gold = str(gold)
            non_ev = [i for i in all_ids if i not in ev]
            if len(non_ev) < args.distractors + 2:
                continue

            base = {
                "question": qa["question"],
                "golden_answer": gold,
                "category": qa["category"],
                "sample_id": sample["sample_id"],
                "qa_idx": qi,
            }

            distract = rng.sample(non_ev, args.distractors)
            mem_pos = [conv_idx[i] for i in ev + distract]
            rng.shuffle(mem_pos)
            pos.append({**base, "kind": "pos", "label_sufficient": 1, "memory": mem_pos})

            # negatives require a verifiable answer-absence check, which yes/no or
            # list-type golds do not support cleanly
            is_yesno = _norm(gold) in ("yes", "no")
            is_list_gold = "," in gold or " and " in gold.lower() or ";" in gold

            if not is_yesno:
                distract_n = rng.sample(non_ev, args.distractors + len(ev))
                mem_neg = [conv_idx[i] for i in distract_n]
                if answer_absent(gold, mem_neg):
                    rng.shuffle(mem_neg)
                    neg_ablate.append({**base, "kind": "neg_ablate", "label_sufficient": 0, "memory": mem_neg})

            # partial-evidence hard negatives: drop the answer-bearing evidence turn and
            # keep the rest; only valid if the answer string then truly left the memory
            if len(ev) >= 2 and not is_yesno and not is_list_gold:
                bearing = [i for i in ev if not answer_absent(gold, [conv_idx[i]])]
                if bearing:
                    kept = [i for i in ev if i not in bearing]
                    mem_part = [conv_idx[i] for i in kept + distract]
                    if kept and answer_absent(gold, mem_part):
                        rng.shuffle(mem_part)
                        neg_partial.append({**base, "kind": "neg_partial", "label_sufficient": 0, "memory": mem_part})

    # target composition: half positive, half negative (ablate + partial)
    n_pos = args.n_total // 2
    # Evidence annotations are not minimal proofs. Dropping one annotated turn
    # often leaves the answer inferable from another turn, so automatically
    # labeling such examples negative poisons precision calibration. Include
    # them only when explicitly requested for a separately reviewed hard set.
    n_part = min(len(neg_partial), args.n_partial)
    n_abl = args.n_total - n_pos - n_part
    rng.shuffle(pos), rng.shuffle(neg_ablate), rng.shuffle(neg_partial)
    picked = pos[:n_pos] + neg_ablate[:n_abl] + neg_partial[:n_part]
    rng.shuffle(picked)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, row in enumerate(picked):
            row["id"] = f"cal_{i:04d}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    from collections import Counter
    kinds = Counter(r["kind"] for r in picked)
    cats = Counter(r["category"] for r in picked)
    print(f"wrote {len(picked)} triples to {out}")
    print(f"kinds: {dict(kinds)}  categories: {dict(cats)}")
    print(f"pool sizes: pos={len(pos)} neg_ablate={len(neg_ablate)} neg_partial={len(neg_partial)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--locomo", default=str(REPO / "data/raw/locomo10.json"))
    p.add_argument("--output", default=str(REPO / "data/judge_calibration/calibration.jsonl"))
    p.add_argument("--n-total", type=int, default=200)
    p.add_argument("--distractors", type=int, default=6)
    p.add_argument("--n-partial", type=int, default=0,
                   help="Manually reviewed partial negatives to include (default: none).")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    build(args)
