"""Gate C: is the proposer's answer correct? Judged from what the proposer saw (2026-10-10).

The only hard requirement on a proposed question is that its reference answer
is correct at the asking date (the format contract handles the mechanical
rest). Whether the model or a memory can answer it is not a requirement: that
is the training signal. Gate V tested answerability (three readers search the
raw conversation and must produce a matching answer) and so rejected right
golds on retrieval misses, wording and date arithmetic: on hand-labelled
round-41 questions it kept 15/36 right single-hop and 7/17 right temporal golds
(qgen_bench_v8/hand41_labels.py), and 18/45 questions equal to LoCoMo's.

Gate C asks the policy model one question, as Search Self-Play verifies with
the documents the proposer retrieved rather than the whole corpus: given the
turns the proposer saw (the shown session and the turns it cited), the asking
date, the question and the answer, is the answer correct? No search, no
answering of the question. Offline (judge_correct.py, context ``ssp``) it kept
36/36 and 17/17 of the same right golds and all 45 LoCoMo-equivalent ones.
Gates are the model: no rule in code decides correctness.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

CORRECTNESS_SYSTEM = (
    "You check quiz questions about a conversation between two people. The conversation took place in sessions on "
    "different dates; you see the part of it the writer used to make the question. A writer made the question and "
    "gave a reference answer. Decide whether the reference answer is correct.\n\n"
    "It is correct when the conversation supports it, nothing said later in the conversation changes it, and the "
    "question has no other right answer (a list answer names every item the conversation gives). Different or "
    "shorter wording is fine. A time phrase in a turn, such as 'yesterday' or 'last week', counts from the date of "
    "its session.\n\n"
    "End with <answer>CORRECT</answer> or <answer>WRONG: the reason</answer>."
)


def _span_order(span: dict):
    match = re.match(r"s(\d+):(\d+)$", str(span.get("span_id") or ""))
    return (int(match.group(1)), int(match.group(2))) if match else (10 ** 9, 0)


def correctness_turns(shown_spans: Sequence[dict], cited_spans: Sequence[dict]) -> List[dict]:
    """The proposer's material: the shown session and every cited turn, once, in conversation order."""
    seen, out = set(), []
    for span in list(shown_spans or []) + list(cited_spans or []):
        key = str(span.get("span_id") or "")
        if key and key not in seen:
            seen.add(key)
            out.append(span)
    return sorted(out, key=_span_order)


def correctness_user_message(asked_on: str, question: str, answer: str, turns: Sequence[dict]) -> str:
    lines, current = [], None
    for span in turns:
        session = str(span.get("session_id") or str(span.get("span_id") or "").split(":")[0])
        if session != current:
            current = session
            lines.append(f"\nSession {session.lstrip('s')} ({span.get('timestamp', '')})")
        lines.append(str(span.get("text") or ""))
    return (
        f"CONVERSATION\n\n{chr(10).join(lines).strip()}\n\n"
        f"The question is asked on {asked_on}.\nQUESTION: {question}\nREFERENCE ANSWER: {answer}"
    )


def correctness_messages(asked_on: str, question: str, answer: str, turns: Sequence[dict]) -> List[dict]:
    return [
        {"role": "system", "content": CORRECTNESS_SYSTEM},
        {"role": "user", "content": correctness_user_message(asked_on, question, answer, turns)},
    ]


def parse_correctness(text: str) -> Optional[bool]:
    """True for CORRECT, False for WRONG, None when the verdict after the thinking is missing."""
    tail = str(text or "").split("</think>")[-1]
    found = re.findall(r"<answer>\s*(CORRECT|WRONG)\b", tail, re.I)
    if not found:
        return None
    return found[-1].upper() == "CORRECT"


def correctness_decision(votes: Sequence[Optional[bool]]) -> Dict[str, object]:
    """Majority of the parsed votes; no parsed vote -> inconclusive (``passed`` None)."""
    parsed = [v for v in votes if v is not None]
    if not parsed:
        return {"passed": None, "votes": list(votes)}
    return {"passed": sum(parsed) * 2 > len(parsed), "votes": list(votes)}
