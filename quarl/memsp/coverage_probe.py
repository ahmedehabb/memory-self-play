"""Coverage probes: one recall question per sampled NEW-session turn, for the writer reward.

Why (2026-09-30): the writer is scored only on the proposer's questions -- a handful per
dialog, chosen for solver difficulty. With 20-40 turns per session, most of what the
writer keeps or drops is never asked about, so dropping a fact ("last Sunday", the second
list item) costs nothing (validation banks fill ~49% of the budget: it is not compression
pressure). A coverage probe asks the CURRENT policy, given one turn of the new session,
for a question that only that turn answers and its short answer. Probes join the writer's
question set like any live question: the solver answers them from the post-write memory,
the self-judge grades the answer, and every writer sibling is scored on the identical set.
No rule says which words to keep -- the judge decides what was answer-bearing.

Parsing is mechanical (tags present, short answer, one question); there is no gate, no
external model, and all names in the prompt are invented.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

COVERAGE_PROBE_SYSTEM = """You write one recall question about a single turn of a personal conversation.

Given the turn (with its speaker and the session date), write ONE question that a reader could answer only by remembering this turn, and its exact short answer taken from the turn. The previous turn, when shown, is context only: use it to resolve what "it", "this" or "that" in the turn refers to; never ask about the previous turn itself.
- Ask about a DURABLE fact the turn states about a person's life: an event, state, preference, plan, relationship, possession, place, count, reason, or WHEN something happened (keep the turn's own time wording, e.g. "last Sunday").
- Never ask about the conversation itself (what someone said, asked, shared, thanked, wished, was curious about) or about a photo caption in [shared photo: ...]; those are not durable facts.
- The question names the person (never "he", "she", "you") and is answerable without seeing the turn.
- The answer is a short phrase in the third person ("her sister", not "my sister"), copied or minimally normalized from the turn, not a sentence.
- If the turn contains no durable fact (greetings, reactions, encouragement, questions to the other speaker, a bare photo), reply <question>none</question><answer>none</answer>.

Reply with exactly: <question>...</question><answer>...</answer>

Examples:
Turn (session dated 3:00 pm on 12 June, 2023): Ivo: I finally ran the harbor half-marathon last Sunday, 1h58!
-> <question>When did Ivo run the harbor half-marathon?</question><answer>last Sunday</answer>

Turn (session dated 10:15 am on 2 March, 2022): Nell: My brother Teun gave me a ceramic mug with a fox on it for my birthday.
-> <question>What did Nell's brother Teun give her for her birthday?</question><answer>a ceramic mug with a fox on it</answer>

Turn (session dated 4:20 pm on 9 August, 2022): Nell: I told my parents about my job offer in Tromso and they were thrilled. [shared photo: a photo of a harbor at sunset]
-> <question>Where is Nell's job offer?</question><answer>Tromso</answer>

Turn (session dated 8:40 pm on 19 October, 2023): Ivo: Haha, that sounds great! How was your week? [shared photo: a photo of a dog on a couch]
-> <question>none</question><answer>none</answer>"""

COVERAGE_PROBE_TEMPLATE = "Turn (session dated {timestamp}): {text}"
COVERAGE_PROBE_CONTEXT_TEMPLATE = "Previous turn (context only): {context}\n"

_Q_RE = re.compile(r"<question>(.*?)</question>", re.S | re.I)
_A_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)

MAX_QUESTION_WORDS = 40
MAX_ANSWER_WORDS = 16


def coverage_probe_messages(text: str, timestamp: str, context: Optional[str] = None) -> List[dict]:
    """2026-10-01: ``context`` is the preceding turn. Probes saw one turn only, so ~15% of
    c23's probe golds referred to something they could not name ("Where did Megan get it?")."""
    prefix = (
        COVERAGE_PROBE_CONTEXT_TEMPLATE.format(context=str(context).strip())
        if context and str(context).strip() else ""
    )
    return [
        {"role": "system", "content": COVERAGE_PROBE_SYSTEM},
        {"role": "user", "content": prefix + COVERAGE_PROBE_TEMPLATE.format(
            timestamp=str(timestamp or "unknown").strip(), text=str(text or "").strip(),
        )},
    ]


def classify_coverage_probe(response: Optional[str]) -> str:
    """'valid' | 'none' (model declared no durable fact) | 'unparsed' -- for metrics."""
    text = str(response or "")
    qs, ans = _Q_RE.findall(text), _A_RE.findall(text)
    if qs and ans and (qs[-1].strip().lower() == "none" or ans[-1].strip().lower() == "none"):
        return "none"
    return "valid" if parse_coverage_probe(text) is not None else "unparsed"


def parse_coverage_probe(response: Optional[str]) -> Optional[Tuple[str, str]]:
    """(question, answer) from the LAST tag pair, or None (no tags, 'none', empty,
    an over-long answer, a multi-question string, or an answer that is itself a
    question). Mechanical checks only."""
    text = str(response or "")
    qs, ans = _Q_RE.findall(text), _A_RE.findall(text)
    if not qs or not ans:
        return None
    q = " ".join(qs[-1].split())
    a = " ".join(ans[-1].split())
    if not q or not a or q.lower() == "none" or a.lower() == "none":
        return None
    if q.count("?") > 1 or a.endswith("?"):
        return None
    if len(q.split()) > MAX_QUESTION_WORDS or len(a.split()) > MAX_ANSWER_WORDS:
        return None
    return q, a
