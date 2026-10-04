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
- CORRECT: the model answer commits to ONE answer that conveys the same information as the reference, and adds nothing the question did not ask for. Different wording, order, capitalization or date format is fine (7 May 2023 = May 7th, 2023; "the day before 8 May 2023" = 7 May 2023). A brief justification of that one answer is fine.
- PARTIAL: it contains the reference information but also adds other facts, events or items the question did not ask for; or it gives only part of the reference information (part of a list; the right month but no day when the reference has a day).
- INCORRECT: it names a different thing, person, place, date, count or period than the reference; it says the reference's opposite; it is empty, evasive or says the answer is unknown; or it does not commit (see below).
- ONE ANSWER ONLY: a question with a single answer must get a single answer. Offering several candidates -- two or more dates, "X or Y", "either", a list of possibilities where the reference is one item -- is INCORRECT even if one candidate matches. Guessing many things to hit one is not answering.
- Dates are strict: a date that differs from the reference by even one day is INCORRECT. A relative time that resolves to a different period than the reference ("the week before 20 July" when the reference is "the week before 3 July") is INCORRECT.
- List answers are strict: exactly the reference items (any order) is CORRECT; some reference items and nothing else is PARTIAL; every reference item plus items the reference does not list is PARTIAL; none of the reference items is INCORRECT.
- Words that only restate the question (the time period or topic the question itself names) are not required: for "Where is she visiting next year?" with reference "Japan next year", the answer "Japan" is CORRECT.

Decide in this fixed order and stop at the first step that applies:
1. Empty, evasive, or says the answer is unknown -> INCORRECT.
2. A single-answer question answered with more than one candidate -> INCORRECT.
3. Write down the model's core answer (the thing, person, place, date, count, period or list items it commits to). If it names something different from the reference, or a date or period that differs at all -> INCORRECT.
4. For a list reference: no reference item -> INCORRECT; only some reference items -> PARTIAL.
5. The core answer matches but the answer adds facts, events or items the question did not ask for -> PARTIAL.
6. Otherwise -> CORRECT.

While reasoning, note the model's core answer and the number of the step that decided. Finish your reasoning first; your reply after it is exactly one label inside answer tags: <answer>CORRECT</answer>, <answer>PARTIAL</answer> or <answer>INCORRECT</answer>.

Examples:
Question: When did Ilse start her sourdough class?
Reference answer: 12 March 2022
Model answer: the day before 13 March 2022
-> <answer>CORRECT</answer> (it resolves to the same day)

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

Question: When did Tomas visit the lighthouse?
Reference answer: 3 April 2022
Model answer: 3 April 2022; the weekend before 19 June 2022
-> <answer>INCORRECT</answer> (two candidates for a single-answer question)

Question: What did Ilse bake for the fair?
Reference answer: rye bread
Model answer: rye bread; she also ran the raffle, adopted a cat named Pim and started evening classes
-> <answer>PARTIAL</answer> (the answer is there but padded with things the question did not ask)"""

SELF_JUDGE_TEMPLATE = """Question: {question}
Reference answer: {gold}
Model answer: {pred}

Grade the model answer."""

_LABEL_RE = re.compile(r"\b(CORRECT|PARTIAL|INCORRECT)\b", re.IGNORECASE)


def self_judge_messages(question: str, gold: str, pred: str) -> List[dict]:
    return [
        {"role": "system", "content": SELF_JUDGE_SYSTEM},
        {"role": "user", "content": SELF_JUDGE_TEMPLATE.format(
            question=str(question or "").strip(),
            gold=str(gold or "").strip(),
            pred=str(pred or "").strip() or "(empty)",
        )},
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
