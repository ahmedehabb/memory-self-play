"""Item-level verification of multi-hop answers (gate VI, 2026-10-15; user request 10-15 evening, gate only).

Gate V passes a multi-hop question when a majority of blind readers (searching the raw conversation) give an
answer the strict self-judge grades CORRECT. For a list gold one missing or extra item is PARTIAL = fail:
on qgen_bench_v9/run9 gate V passed 8/104 contract-ok list questions vs 15/53 others, and 238 of the 288
non-passing reader answers on lists were PARTIAL. The solver's reward keeps the strict judge (CORRECT 1,
PARTIAL 0); only this gate changes, and only behind a switch.

Gate VI replaces the whole-list match with three model-judged, item-level checks, each a reading task:

  support   one call sees the cited turns (dated), the question and the reference answer, lists the
            reference items and names the turn that tells each one (or none: another person, only a plan,
            a different thing). Passes when every item is told by a cited turn.
  recovery  the all-cited reader (tool-less, only the cited turns; the one-hop check's reader prompt)
            answers the question; an item judge counts how many reference items its answer names.
            Passes when a majority of its answers name every reference item (extra items are recorded,
            not failed: completeness against the rest of the conversation is gate U's job).
  need      each hop reader (``one_hop_readers``: the hop's session without the other cited turns) is
            item-judged the same way; a hop whose answers name every item in a majority answers alone
            (single-hop data, as today's one-hop check). A real multi-hop question: every hop gives a
            strict part.

Parsing reads the judges' own counts (``items=N found=K extra=E``, ``items=N supported=K``); no rule in
code decides whether an item matches. All names in the prompts are invented.
"""

from __future__ import annotations

import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from quarl.memsp.search_proposer import session_day

ITEM_JUDGE_SYSTEM = """You compare a model answer with a reference answer, item by item. The question is about a person's life; its reference answer names one or more items (things, places, people, activities, a number or a time).

First list the reference answer's items, one per line, numbered. Then for each reference item write whether the model answer names it: yes when it names the same thing, in any wording; no when it does not name it, names a different thing, or only gives a general word for it ('a painting' for 'a sunset painting'). Then list the items the model answer names that are not in the reference. For 'how many', the number is the one item: the same number is found, a different number is an other item. An empty answer, 'Unknown' or a refusal names no item.

End with exactly one line: <answer>items=N found=K extra=E</answer>, where N is the number of reference items, K how many of them the model answer names, and E how many other items it names.

Examples:
Question: What has Teodor cooked for Ilse?
Reference answer: a mushroom risotto, a lemon tart and a fish stew
Model answer: a fish stew and a risotto with mushrooms; he also made dumplings
1. a mushroom risotto: yes. 2. a lemon tart: no. 3. a fish stew: yes. Other items: dumplings.
<answer>items=3 found=2 extra=1</answer>

Question: How many races has Ilse run?
Reference answer: three
Model answer: two
1. three: no. Other items: two.
<answer>items=1 found=0 extra=1</answer>"""

ITEM_JUDGE_TEMPLATE = """Question: {question}
Reference answer: {gold}
Model answer: {pred}

Compare the model answer with the reference, item by item."""

SUPPORT_JUDGE_SYSTEM = """You check a reference answer against the conversation turns it was taken from, item by item. The question about a person's life is asked on the asking date; the reference answer names one or more items, and each item should be told by one of the turns as an answer to the question, for the person the question asks about.

List the reference answer's items, numbered. For each item name the turn that tells it (its number), or none: when no turn tells it, when a turn tells it about another person, when it is only a plan or a wish but the question asks what happened, or when the turn tells a different thing. For 'how many', the item is the number, told when the turns tell that many different times. A line '[shared photo: ...]' in a turn is an automatic description of a picture someone shared, not something they said.

End with exactly one line: <answer>items=N supported=K</answer>, where N is the number of reference items and K how many of them a turn tells.

Example:
Asking date: Friday, 16 September 2022
Turns:
1. [said on Monday, 4 April 2022] Ilse: We camped on the lake shore last weekend, so peaceful.
2. [said on Friday, 3 June 2022] Teodor: I camped in the dunes with my cousins, Ilse would have loved it.
Question: Where has Ilse gone camping?
Reference answer: the lake shore and the dunes
1. the lake shore: turn 1. 2. the dunes: none (Teodor camped there, not Ilse).
<answer>items=2 supported=1</answer>"""


def item_judge_messages(question: str, gold: str, pred: str) -> List[dict]:
    user = ITEM_JUDGE_TEMPLATE.format(question=str(question or "").strip(), gold=str(gold or "").strip(),
                                      pred=str(pred or "").strip() or "(empty)")
    return [{"role": "system", "content": ITEM_JUDGE_SYSTEM}, {"role": "user", "content": user}]


def support_user_message(asked_on: str, question: str, gold: str, turns: Sequence[Tuple[str, str]]) -> str:
    """``turns``: (timestamp, text) of the cited turns, in conversation order."""
    lines = [f"Asking date: {session_day(asked_on)}", "Turns:"]
    lines += [f"{i}. [said on {session_day(ts)}] {text}" for i, (ts, text) in enumerate(turns, 1)]
    lines += [f"Question: {str(question or '').strip()}", f"Reference answer: {str(gold or '').strip()}", "",
              "Check the reference answer item by item."]
    return "\n".join(lines)


def support_judge_messages(asked_on: str, question: str, gold: str, turns: Sequence[Tuple[str, str]]) -> List[dict]:
    return [{"role": "system", "content": SUPPORT_JUDGE_SYSTEM},
            {"role": "user", "content": support_user_message(asked_on, question, gold, turns)}]


_ITEMS_RE = re.compile(r"<answer>\s*items\s*=\s*(\d+)\s*,?\s*found\s*=\s*(\d+)\s*,?\s*extra\s*=\s*(\d+)\s*</answer>", re.I)
_SUPPORT_RE = re.compile(r"<answer>\s*items\s*=\s*(\d+)\s*,?\s*supported\s*=\s*(\d+)\s*</answer>", re.I)


def parse_item_counts(text: str) -> Optional[Tuple[int, int, int]]:
    """(items, found, extra) from the item judge's last verdict after its thinking; None when missing."""
    found = _ITEMS_RE.findall(str(text or "").split("</think>")[-1])
    if not found:
        return None
    n, k, e = (int(x) for x in found[-1])
    return (n, min(k, n), e) if n > 0 else None


def parse_support_counts(text: str) -> Optional[Tuple[int, int]]:
    """(items, supported) from the support judge's last verdict after its thinking; None when missing."""
    found = _SUPPORT_RE.findall(str(text or "").split("</think>")[-1])
    if not found:
        return None
    n, k = (int(x) for x in found[-1])
    return (n, min(k, n)) if n > 0 else None


def recovers_all(counts: Optional[Tuple[int, int, int]]) -> bool:
    """An answer names every reference item (its judge's own counts)."""
    return counts is not None and counts[1] >= counts[0]


def majority_recovers(answers: Sequence[Optional[Tuple[int, int, int]]]) -> Optional[bool]:
    """A majority of a reader's answers name every item; None when no answer was judged."""
    if not answers:
        return None
    return sum(1 for a in answers if recovers_all(a)) * 2 > len(answers)


def item_gate_decision(
    support: Optional[Tuple[int, int]],
    all_cited: Sequence[Optional[Tuple[int, int, int]]],
    hops: Mapping[str, Sequence[Optional[Tuple[int, int, int]]]],
) -> Dict[str, object]:
    """Gate VI's verdict for one candidate.

    ``passed``: True when every item is supported by a cited turn and the all-cited reader recovers every item;
    False when either fails; None (inconclusive, never a proposer failure) when the support verdict or every
    all-cited judgement is missing. ``answered_by``: the first hop whose reader recovers every item alone (the
    question is single-hop data then, as the strict one-hop check relabels), else None. ``hop_recall`` gives
    each hop's mean share of items found (a strict part is < 1)."""
    support_ok = None if support is None else support[1] >= support[0]
    judged = [a for a in all_cited if a is not None]
    all_ok = majority_recovers(judged) if judged else None
    if support_ok is None or all_ok is None:
        passed = None
    else:
        passed = bool(support_ok and all_ok)
    answered_by = next((hop for hop, answers in hops.items()
                        if majority_recovers([a for a in answers if a is not None] or [None]) is True), None)
    hop_recall = {hop: (sum(a[1] / a[0] for a in answers if a is not None) / max(1, sum(1 for a in answers if a is not None)))
                  for hop, answers in hops.items()}
    return {"passed": passed, "support": support, "support_ok": support_ok, "all_cited_ok": all_ok,
            "answered_by": answered_by, "hop_recall": hop_recall}


# ------------------------------------------------------------------------------------------------------------------
# Round 3 (qgen_bench_v10 run11, 2026-10-15 evening; coordinator: precision first). The run10 hand labels of accepted
# MXE/MXE2 lists put the wrong golds in three classes, each judged here by the model, never by a rule in code:
#   support v2    an item that is not THIS person's own instance of the asked relation (a cake they only ate, a
#                 carving they bought for 'painted', another artist's painting, a plan, a photo caption): the v1
#                 support check did not separate right from wrong (18/35 right with support, 4/8 without).
#   kind          a broad kind with no closed answer ('What has X made?', 'What does X own?'), judged on the drafted
#                 question so a pipeline can stop before composing.
#   completeness  the environment searches the whole conversation with the final question and its items; the
#                 model says whether a found turn tells a further item the answer misses.
SUPPORT_JUDGE_SYSTEM_V2 = """You check a reference answer item by item against the conversation turns it was taken from. The question asks about one person; the reference answer lists items (or, for 'how many', a number). Each cited turn is shown with the turn it replies to, so you can tell what 'it' or 'them' means.

An item counts only when a cited turn tells it as that person's own instance of exactly what the question asks:
- it is said by or about that person, not the other speaker or someone else;
- it is the same relation as the question: made is not bought, eaten, received or seen; cooked is not ordered or liked; hiked is not recommended; performed is not watched;
- it happened or holds by the asking date: a plan, a wish, an invitation or something they cannot wait to do does not count;
- the words of the turn tell it, not only the automatic description of a shared photo ('[shared photo: ...]');
- it is a different thing from the other items, not the same thing told again.
For 'how many', the number counts when the turns tell exactly that many different times.

List the reference items, numbered. For each, name the cited turn that tells it and say why it counts, or write 'none' and the reason. End with exactly one line: <answer>items=N supported=K</answer>, where N is the number of reference items and K how many of them count.

Example:
Asking date: Friday, 16 September 2022
Cited turns:
1. [said on Sunday, 3 April 2022] Teodor: I made you that lemon tart you liked, it's in your fridge! (replying to: Ilse: Any baking news?)
2. [said on Friday, 15 July 2022] Ilse: I cooked dumplings for you for the first time, and you ate twelve! (replying to: Teodor: Thanks for dinner!)
3. [said on Saturday, 27 August 2022] Teodor: Next week I'll cook you a proper paella, I promise. (replying to: Ilse: Your turn to cook!)
Question: What has Teodor cooked for Ilse?
Reference answer: a lemon tart, dumplings and paella
1. a lemon tart: turn 1, Teodor made it for Ilse. 2. dumplings: none, Ilse cooked them for Teodor. 3. paella: none, only a promise.
<answer>items=3 supported=1</answer>"""

KIND_JUDGE_SYSTEM = """You check a question that asks for all the things of one kind in one person's life, to be answered from a long conversation between two people. Decide whether the kind is closed: someone who read the whole conversation could list every item, each item is a specific thing of exactly that kind, and any thing either clearly belongs or clearly does not.

CLOSED, for example: 'What languages has Ilse learned?', 'What dishes has Teodor cooked for Ilse?', 'Which races has Teodor run?', 'What are the names of Ilse's cats?', 'Where has Teodor volunteered?', 'How many times has Ilse moved house?'.
OPEN, for example: a broad verb or category that gathers unrelated things or has no natural end ('What has Ilse made?', 'What does Teodor own?', 'What activities has Ilse done?', 'Where has Teodor been?', 'What has Ilse created?'); two kinds joined ('What has Ilse written or worked on?'); a question about two people; a question about what someone said, shared, showed or mentioned; a count of a habit ('How many times has Teodor gone jogging?').

End with exactly one line: <answer>CLOSED</answer> or <answer>OPEN: the reason</answer>."""

COMPLETENESS_JUDGE_SYSTEM = """You check whether a list answer is complete. The question asks about one person over a long conversation between two people, asked on the asking date. The reference answer lists items; the turns it cites are shown, then other turns of the conversation that a search found for the question (ids m1, m2, ...).

Decide whether any of the other turns tells a further item the reference answer misses: a different thing of exactly the asked kind, as that person's own instance (said by or about that person, the same relation as the question, something that happened by the asking date, told in the words of the turn and not only in a photo description), and not the same thing as a listed item told again. Most found turns are about other things: say so briefly.

End with exactly one line: <answer>COMPLETE</answer> or <answer>MISSING: m-id (the item), m-id (the item)</answer>."""


def _turn_with_context(index: int, timestamp: str, text: str, context: str = "") -> str:
    line = f"{index}. [said on {session_day(timestamp)}] {text}"
    return line + (f" (replying to: {context})" if context else "")


def support_v2_messages(asked_on: str, question: str, gold: str, turns: Sequence[Tuple[str, str, str]]) -> List[dict]:
    """``turns``: (timestamp, text, previous turn's text or '') of the cited turns, in conversation order."""
    lines = [f"Asking date: {session_day(asked_on)}", "Cited turns:"]
    lines += [_turn_with_context(i, ts, text, ctx) for i, (ts, text, ctx) in enumerate(turns, 1)]
    lines += [f"Question: {str(question or '').strip()}", f"Reference answer: {str(gold or '').strip()}", "",
              "Check the reference answer item by item."]
    return [{"role": "system", "content": SUPPORT_JUDGE_SYSTEM_V2}, {"role": "user", "content": "\n".join(lines)}]


def kind_judge_messages(question: str) -> List[dict]:
    return [{"role": "system", "content": KIND_JUDGE_SYSTEM},
            {"role": "user", "content": f"Question: {str(question or '').strip()}\n\nIs the kind closed?"}]


def completeness_messages(
    asked_on: str, question: str, gold: str, cited: Sequence[Tuple[str, str]], found: Sequence[Tuple[str, str, str]],
) -> List[dict]:
    """``cited``: (timestamp, text) of the cited turns; ``found``: (m-id, timestamp, text) of the search's other turns."""
    lines = [f"Asking date: {session_day(asked_on)}", f"Question: {str(question or '').strip()}",
             f"Reference answer: {str(gold or '').strip()}", "Turns the answer cites:"]
    lines += [f"- [said on {session_day(ts)}] {text}" for ts, text in cited]
    lines.append("Other turns the search found:")
    lines += [f"[{mid}] [said on {session_day(ts)}] {text}" for mid, ts, text in found]
    lines += ["", "Is the reference answer complete?"]
    return [{"role": "system", "content": COMPLETENESS_JUDGE_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def _verdict_tail(text: str) -> str:
    return str(text or "").split("</think>")[-1]


def parse_kind(text: str) -> Optional[bool]:
    """True for CLOSED, False for OPEN, None when the verdict after the thinking is missing."""
    found = re.findall(r"<answer>\s*(CLOSED|OPEN)\b", _verdict_tail(text), re.I)
    return None if not found else found[-1].upper() == "CLOSED"


def parse_completeness(text: str) -> Tuple[Optional[bool], List[str]]:
    """(True, []) for COMPLETE; (False, [m-ids]) for MISSING; (None, []) when the verdict is missing."""
    tail = _verdict_tail(text)
    found = re.findall(r"<answer>\s*(COMPLETE|MISSING)\b([^<]*)</answer>", tail, re.I)
    if not found:
        return None, []
    word, rest = found[-1]
    if word.upper() == "COMPLETE":
        return True, []
    return False, list(dict.fromkeys(re.findall(r"\bm\d+\b", rest)))


def parse_missing_items(text: str) -> Dict[str, str]:
    """``{m-id: item}`` of a MISSING verdict ('MISSING: m12 (a lemon tart), m40 (dumplings)'); {} otherwise."""
    found = re.findall(r"<answer>\s*MISSING\b([^<]*)</answer>", _verdict_tail(text), re.I)
    if not found:
        return {}
    items: Dict[str, str] = {}
    # the item is whatever follows the id up to the next id: 'm12 (a lemon tart)', 'm12: a lemon tart', 'm12 - tart'
    parts = re.split(r"\b(m\d+)\b", found[-1])
    for mid, rest in zip(parts[1::2], parts[2::2]):
        item = re.sub(r"\s+", " ", rest).strip(" \t\n.,;:()[]-\u2013\u2014'\"")
        item = re.sub(r"\s+(and|or)$", "", item).strip(" \t\n.,;:()[]-\u2013\u2014'\"")
        if item.count("(") != item.count(")"):
            item = item.replace("(", "").replace(")", "")
        if item and len(item) <= 120 and mid not in items:
            items[mid] = item
    return items


def agreed_missing_items(texts: Sequence[str]) -> Dict[str, str]:
    """Missing items a majority of the completeness votes name by the same m-id (2026-11-18 list gold repair).

    A list gold written from one session and a few searches misses items the whole conversation tells; the
    completeness judge names them and the turn telling each. Only an item most votes point at (same turn) is
    added, in the words of the first vote naming it."""
    parsed = [parse_missing_items(text) for text in texts]
    need = len(parsed) // 2 + 1
    out: Dict[str, str] = {}
    for items in parsed:
        for mid, item in items.items():
            if mid not in out and sum(mid in other for other in parsed) >= need:
                out[mid] = item
    return out


def extend_list_answer(answer: str, items: Sequence[str]) -> str:
    """The reference list with the agreed missing items appended (items already named are skipped)."""
    base = str(answer or "").strip().rstrip(".")
    low = base.lower()
    extra = [item for item in dict.fromkeys(items) if item.lower() not in low]
    return ", ".join([base] + extra) if extra else base


def majority(votes: Sequence[Optional[bool]]) -> Optional[bool]:
    """Majority of the parsed votes; None when none parsed (inconclusive, never a proposer failure)."""
    parsed = [v for v in votes if v is not None]
    return None if not parsed else sum(parsed) * 2 > len(parsed)


# ------------------------------------------------------------------------------------------------------------------
# Trainer gates of the list multi-hop share (2026-10-15 port; memsp.multi_session.multihop_list_share). The trainer
# runs item support v2 on the list candidates every earlier gate accepted, then completeness on those it keeps
# (memsp_ray_trainer._judge_list_gates), and applies the verdicts here, after gate U.
LIST_SUPPORT_STAGE = "gate_LS"
LIST_COMPLETENESS_STAGE = "gate_LC"
LIST_SUPPORT_KEY = "LS_item_support"
LIST_COMPLETENESS_KEY = "LC_completeness"


def support_verdict(votes: Sequence[Optional[Tuple[int, int]]]) -> Dict[str, object]:
    """Majority over the parsed support votes (every reference item supported); None when none parsed."""
    return {"passed": majority([None if v is None else v[1] >= v[0] for v in votes]),
            "votes": [list(v) if v is not None else None for v in votes]}


def completeness_verdict(votes: Sequence[Tuple[Optional[bool], List[str]]]) -> Dict[str, object]:
    """Majority over the parsed COMPLETE / MISSING votes, with the m-ids the MISSING votes named."""
    return {"passed": majority([v[0] for v in votes]), "votes": [v[0] for v in votes],
            "missing": list(dict.fromkeys(m for v in votes for m in v[1]))}


def apply_list_gate_verdicts(rec: dict, verdict: Optional[Mapping[str, object]],
                             completeness_required: bool = True) -> None:
    """Item support, then completeness, on a list candidate (after gate U).

    A failed check rejects (``reject_stage`` gate_LS / gate_LC, quality rejected). A missing verdict is
    inconclusive: the record leaves the exam (``valid`` False) without proposer credit
    (``verification_inconclusive``), as gate C's. Verdicts are kept under ``gates``."""
    verdict = dict(verdict or {})
    gates = rec.setdefault("gates", {})
    gates[LIST_SUPPORT_KEY] = verdict.get("support")
    gates[LIST_COMPLETENESS_KEY] = verdict.get("completeness")
    if verdict.get("repair"):
        gates["list_gold_repair"] = verdict.get("repair")
    if not rec.get("valid"):
        return
    stages = ((LIST_SUPPORT_STAGE, "support"), (LIST_COMPLETENESS_STAGE, "completeness"))
    for stage, key in stages if completeness_required else stages[:1]:
        passed = (verdict.get(key) or {}).get("passed")
        if passed is None:
            rec["valid"] = False
            rec["verification_inconclusive"] = True
            rec["verification_inconclusive_stage"] = stage
            rec["selection_stage"] = f"{stage}_verification_inconclusive"
            return
        if passed is not True:
            rec["valid"] = False
            rec["reject_stage"] = stage
            rec["quality_rejected"] = True
            return
