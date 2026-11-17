"""Self-play answer grading: the CURRENT policy grades the solver's own answer.

``memsp.answer_reward_metric=self_judge`` replaces token F1 as the solver's training
answer reward (and therefore the writer credit derived from it) with a verdict the
policy itself produces from (question, reference answer, model answer). Nothing
external is consulted. The verdict contract is deliberately tiny -- one word inside
``<answer>`` -- so parsing is mechanical; the meaning is judged by the model.

Why (2026-09-30 ceiling analysis): token F1 gives 0.67-0.75 to a wrong date and
partial credit to lossy answers, so the writer was never pushed to keep time wording
or answer-bearing detail. An external gpt-4o-mini reward was run as an experiment
only; the standing design rule is that every judgment stays inside our own model.

All names in the prompt are invented.
"""
from __future__ import annotations

import re
from typing import List, Optional

SELF_JUDGE_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

SELF_JUDGE_SYSTEM = """You grade one answer to a question about a person's life, given the reference answer.

Rules:
- CORRECT: the model answer commits to ONE answer that conveys the same information as the reference, and adds nothing the question did not ask for. Different wording, order, capitalization or notation of the SAME expression is fine (18 April 2021 = April 18th, 2021 = 2021-04-18). A brief justification of that one answer is fine.
- PARTIAL: it contains the reference information but also adds other facts, events or items the question did not ask for; or it gives only part of the reference information (part of a list; the right month but no day when the reference has a day; a category word such as "painting" where the reference names the specific thing); or it gives the reference's time in a different kind of expression (next rule).
- TIME ANSWERS must give the reference's kind of expression. When the reference is a calendar day, an offset from another day ("the day before 13 March 2022" for 12 March 2022) is PARTIAL: the information is there but it is not resolved to the day the reference gives. When the reference is an anchored period ("the Friday before 24 February 2023", "the week before 3 July 2023"), the same anchored period is CORRECT and a resolved calendar day that lies inside that period is PARTIAL (a day, not the period).
- INCORRECT: it names a different thing, person, place, date, count or period than the reference; it says the reference's opposite; it is empty, evasive or says the answer is unknown; or it does not commit (see below).
- ONE ANSWER ONLY: a question with a single answer must get a single answer. Offering several candidates -- two or more dates, "X or Y", "either", a list of possibilities where the reference is one item -- is INCORRECT even if one candidate matches. Guessing many things to hit one is not answering.
- Dates are strict: a date that differs from the reference by even one day is INCORRECT. A relative time that resolves to a different period than the reference ("the week before 20 July" when the reference is "the week before 3 July") is INCORRECT. A bare relative time with no calendar anchor ("last Saturday", "next month", "two weeks ago") names no date: when the reference is a date or a dated period, such an answer is INCORRECT even if the conversation turns above would let you resolve it; the answer must resolve it itself.
- List answers are strict: exactly the reference items (any order) is CORRECT; some reference items and nothing else is PARTIAL; every reference item plus items the reference does not list is PARTIAL; none of the reference items is INCORRECT.
- Words that only restate the question (the time period or topic the question itself names) are not required: for "Where is she visiting next year?" with reference "Japan next year", the answer "Japan" is CORRECT.

Decide in this fixed order and stop at the first step that applies:
1. Empty, evasive, or says the answer is unknown -> INCORRECT.
2. A single-answer question answered with more than one candidate -> INCORRECT.
2b. The reference is a calendar date or a dated period and the model answer gives only a relative time with no calendar anchor ("last Saturday", "next month", "two weeks ago") -> INCORRECT, whatever the turns above would let you work out.
3. Write down the model's core answer (the thing, person, place, date, count, period or list items it commits to). If it names something different from the reference, or a date or period that differs at all -> INCORRECT. (A time that resolves to the reference's day or period but is a different kind of expression is not different; it goes to step 5.)
4. For a list reference: no reference item -> INCORRECT; only some reference items -> PARTIAL.
5. The core answer matches but the answer adds facts, events or items the question did not ask for, gives only a category word for the specific thing, or gives a different kind of time expression (TIME ANSWERS) -> PARTIAL.
6. Otherwise -> CORRECT.

While reasoning, note the model's core answer and the number of the step that decided. Finish your reasoning first; your reply after it is exactly one label inside answer tags: <answer>CORRECT</answer>, <answer>PARTIAL</answer> or <answer>INCORRECT</answer>.

Examples:
Question: When did Ilse start her sourdough class?
Reference answer: 12 March 2022
Model answer: the day before 13 March 2022
-> <answer>PARTIAL</answer> (it resolves to the same day, but the reference gives the calendar day and the answer leaves it unresolved)

Question: When did Tomas pick up his new glasses?
Reference answer: the Friday before 24 February 2023
Model answer: the Friday before 24 February 2023
-> <answer>CORRECT</answer>
Model answer: 17 February 2023
-> <answer>PARTIAL</answer> (a day inside the period, not the period the reference gives)

Question: What instruments does Tomas play?
Reference answer: cello, oboe
Model answer: cello
-> <answer>PARTIAL</answer>

Question: What has Tomas painted?
Reference answer: a harbor at dusk, a fox
Model answer: a harbor at dusk, a fox, a portrait of his sister
-> <answer>PARTIAL</answer> (an item the reference does not list)

Question: Where did Ilse move from?
Reference answer: Sweden
Model answer: her home country
-> <answer>INCORRECT</answer> (the specific answer is missing)

Question: What did Tomas make for his friend's birthday?
Reference answer: a painting of a forest scene for his friend's birthday
Model answer: painting
-> <answer>PARTIAL</answer> (a category word, not the specific thing)

Question: When did Tomas visit the lighthouse?
Reference answer: 3 April 2022
Model answer: 3 April 2022; the weekend before 19 June 2022
-> <answer>INCORRECT</answer> (two candidates for a single-answer question)

Question: When did Ilse run the charity race?
Reference answer: 3 June 2023
Model answer: last Saturday
-> <answer>INCORRECT</answer> (a relative time with no date, step 2b)

Question: What did Ilse bake for the fair?
Reference answer: rye bread
Model answer: rye bread; she also ran the raffle, adopted a cat named Pim and started evening classes
-> <answer>PARTIAL</answer> (the answer is there but padded with things the question did not ask)"""

# 2026-11-17 (memsp.self_judge_choice_rule): a question that offers its own options. Step 1 of the fixed runs:
# "Which came first, A or B?" answered "A happened before B, on 9 May 2023 ..." was graded 0 against the reference
# "A" (the padding rule), so correct order questions failed gate V on the reader's wording (51-69 gate-V rejects of
# ~120 order slots without the adjudicator) and the solver's reward on choice questions measured answer length.
# The rule and example are appended to the system text only when the switch is on.
SELF_JUDGE_CHOICE_RULE = (
    "- CHOICE QUESTIONS: when the question itself offers the options (\"Which came first, A or B?\"), the answer "
    "is CORRECT when it picks the reference's option, in any wording, with or without its reason or dates; it is "
    "INCORRECT when it picks the other option, both, or neither. Apply this rule before the steps below."
)
SELF_JUDGE_CHOICE_EXAMPLE = (
    "Question: Which came first, Tomas's move to the coast or his first pottery class?\n"
    "Reference answer: his first pottery class\n"
    "Model answer: Tomas took his first pottery class before he moved to the coast; the class was in March 2022 "
    "and the move in June 2022.\n"
    "-> <answer>CORRECT</answer> (it picks the reference's option; the reason is not padding)\n"
    "Model answer: his move to the coast\n"
    "-> <answer>INCORRECT</answer> (the other option)"
)
_CHOICE_RULE = False


def set_choice_rule(enabled: bool) -> None:
    """Turn the choice-question rule of the grading prompt on or off (the trainer calls it once)."""
    global _CHOICE_RULE
    _CHOICE_RULE = bool(enabled)


def self_judge_system() -> str:
    """The grading instructions in force."""
    if not _CHOICE_RULE:
        return SELF_JUDGE_SYSTEM
    anchor = "\n\nDecide in this fixed order and stop at the first step that applies:"
    assert SELF_JUDGE_SYSTEM.count(anchor) == 1
    return (
        SELF_JUDGE_SYSTEM.replace(anchor, "\n" + SELF_JUDGE_CHOICE_RULE + anchor) + "\n\n" + SELF_JUDGE_CHOICE_EXAMPLE
    )


SELF_JUDGE_TEMPLATE = """Question: {question}
Reference answer: {gold}
Model answer: {pred}

Grade the model answer."""

# 2026-10-06: the judge also sees when the question is asked and the turns the
# reference answer was taken from, with the dates they were said. Without them
# it could not resolve relative times ("last week" said on 26 April) nor see a
# reference that misspells or contradicts its own evidence.
SELF_JUDGE_CONTEXT_TEMPLATE = """{context}

Question: {question}
Reference answer: {gold}
Model answer: {pred}

Grade the model answer."""


def judge_context(asked_on: str, spans) -> str:
    """Data block for the judge: the question's date and the cited turns."""
    lines = []
    if asked_on:
        lines.append(f"The question is asked on {asked_on}.")
    turns = [
        f"[{span.get('timestamp', '')}] {span.get('text', '')}".strip()
        for span in spans or [] if span.get("text")
    ]
    if turns:
        lines.append("Conversation turns the reference answer was taken from:")
        lines.extend(turns)
    return "\n".join(lines)

_LABEL_RE = re.compile(r"\b(CORRECT|PARTIAL|INCORRECT)\b", re.IGNORECASE)


def self_judge_messages(question: str, gold: str, pred: str, context: str = "") -> List[dict]:
    fields = dict(
        question=str(question or "").strip(),
        gold=str(gold or "").strip(),
        pred=str(pred or "").strip() or "(empty)",
    )
    user = (
        SELF_JUDGE_CONTEXT_TEMPLATE.format(context=context.strip(), **fields)
        if context and context.strip() else SELF_JUDGE_TEMPLATE.format(**fields)
    )
    return [
        {"role": "system", "content": self_judge_system()},
        {"role": "user", "content": user},
    ]


def parse_self_judge_verdict(
    answer_text: Optional[str], partial_score: float = SELF_JUDGE_SCORES["partial"]
) -> Optional[float]:
    """Score for the text inside the final <answer> tag; None when no single label.

    ``INCORRECT`` contains ``CORRECT`` as a substring, so labels are matched as whole
    words and the LAST label wins (the grader may restate the options first).
    """
    labels = _LABEL_RE.findall(str(answer_text or ""))
    if not labels:
        return None
    label = labels[-1].lower()
    return float(partial_score) if label == "partial" else SELF_JUDGE_SCORES[label]
