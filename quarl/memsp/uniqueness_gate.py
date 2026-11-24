"""Gate U: does the question have exactly one right answer in the WHOLE conversation? (2026-10-13)

Gate C (quarl/memsp/correctness_judge.py) judges the reference answer from the
turns the proposer saw: the shown session and the cited turns. Since v36 the
single-hop and temporal proposers no longer search, so nothing checked the
rest of the conversation, although the proposer's task text promises that
"the question has exactly one right answer" is verified. Measured on the live
run (2,307 accepted exam questions): 20% of hand-checked accepted questions
were ambiguous; temporal questions were re-accepted with two or three
different golds ("When did X go surfing?" with three golds, one per trip);
order questions compared a dated event with an undated habit. The proposer's
reward 4s(1-s) pays such questions MORE than clean ones, because mixed
solver outcomes look like ideal difficulty.

Gate U asks the policy model, with the raw-conversation search tool bound to
the candidate's store up to the asking date (the adjudicator's row path,
quarl/memsp/gate_adjudicator.build_search_verification_row), to check the
reference answer and the cited turns against everything said before the
asking date: UNIQUE when no other turn gives a different true answer or a
different time for the same event (and, for a question comparing events,
every compared event has a placeable time); otherwise AMBIGUOUS with the
reason. It runs after gate C on candidates every earlier gate accepted, one
search-enabled call each. Gates are the model: no rule in code decides.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from quarl.memsp.gate_adjudicator import build_search_verification_row
from quarl.memsp.search_proposer import _information, _search_call, session_day

REJECT_STAGE = "gate_U"
GATE_KEY = "U_uniqueness"

UNIQUENESS_SYSTEM = """You check quiz questions on a long conversation between two people, held in many sessions on different dates. A question is asked on its asking date, at the end of the conversation so far, so everything in the conversation has happened by then. A writer made the question from one part of the conversation and gave a reference answer with the turns it rests on. The writer did not read the rest, so the question may have another true answer elsewhere, or the thing it asks about may have happened more than once.

You can search the whole conversation by writing the words to search for between <search> and </search>; each result lists matching turns with an id, the words said, and the date they were said. You can search up to three times. Search for the thing the question asks about in the people's own words, and look for turns that answer the question differently, change the answer later, or tell of the same kind of event at another time.

Then decide, for the question as asked on the asking date:
- UNIQUE: the cited turns support the reference answer, and no other turn gives the question a different true answer, a later change, or a different time for the same event. For a question that compares events (which came first, how long between, before or after), every compared event is told with a time that can be placed on a date.
- AMBIGUOUS: another turn gives a different true answer; the event happened more than once and the question does not say which time; a compared event has no time that can be placed; or the cited turns do not support the reference answer.

Different wordings of one answer are the same answer. For when something happened, work out the event's date from the date the turn was said and its time phrase: 'yesterday' said on 5 May 2023 is 4 May 2023; 'last Friday' said on Tuesday, 9 May 2023 is 5 May 2023. The date a turn was said is not the event's date unless the turn says it happened that day. A habit, such as going running on Sundays, has no date of its own and cannot be placed before or after an event. A reference answer may instead keep the turn's time phrase attached to the date the turn was said ('the week before 7 March 2023' for 'last week' said on 7 March 2023, 'the Friday before 7 March 2023' for 'last Friday'): that is the same time as the worked-out date, not a different answer.

End with <answer>UNIQUE</answer> or <answer>AMBIGUOUS: the reason</answer>. Each user message is a different conversation."""

REMINDER = "Search the conversation before you decide."


def _turn_line(timestamp: str, text: str) -> str:
    return f"- said on {session_day(timestamp)}: {text}"


def uniqueness_user_message(
    asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str]]
) -> str:
    """The request: asking date, question, reference answer and the turns the writer cited."""
    lines = [
        f"Asking date: {session_day(asked_on)}",
        f"QUESTION: {question}",
        f"REFERENCE ANSWER: {answer}",
        "Turns the writer cited:",
    ]
    lines += [_turn_line(ts, text) for ts, text in cited_turns]
    return "\n".join(lines) + "\n\n" + REMINDER


# One invented demonstration in the environment's own format: the search tag, then a
# result of 32 rows (PROPOSER_SEARCH_TOPK) exactly as the rollout inserts it, then the
# decision. The case is the measured failure: the cited turn supports the reference,
# but the event happened again later, so the question has more than one true answer.
_DEMO_ASKED_ON = "6:00 pm on 28 October, 2022"
_DEMO_QUESTION = "When did Ilse go surfing?"
_DEMO_ANSWER = "9 July 2022"
_DEMO_CITED = [("8:15 pm on 12 July, 2022", "Ilse: I went surfing on Saturday, the waves were perfect.")]
_DEMO_QUERY = "Ilse surfing"
_DEMO_ROWS = [
    ("m57", "Ilse: I went surfing on Saturday, the waves were perfect.", "8:15 pm on 12 July, 2022"),
    ("m83", "Ilse: Back from another weekend of surfing at the cape, my arms are jelly.", "9:30 am on 15 September, 2022"),
    ("m58", "Teodor: Jealous! Did you rent a board or take your own?", "8:15 pm on 12 July, 2022"),
    ("m59", "Ilse: Rented one, mine is still in my parents' garage.", "8:15 pm on 12 July, 2022"),
    ("m84", "Teodor: The cape again? You are turning into a regular there.", "9:30 am on 15 September, 2022"),
    ("m21", "Ilse: I've signed up for a swimming course at the city pool, Tuesday evenings.", "7:40 pm on 8 March, 2022"),
    ("m33", "Teodor: We spent the whole afternoon at the lake, the water was freezing.", "6:05 pm on 29 April, 2022"),
    ("m34", "Ilse: Freezing is right, I lasted two minutes in it.", "6:05 pm on 29 April, 2022"),
    ("m42", "Ilse: Booked a week at the coast for July, finally.", "1:20 pm on 3 June, 2022"),
    ("m43", "Teodor: Nice, will you try surfing there?", "1:20 pm on 3 June, 2022"),
    ("m44", "Ilse: That's the plan, if the weather holds.", "1:20 pm on 3 June, 2022"),
    ("m61", "Teodor: I finally fixed the bike, the chain was the problem.", "8:15 pm on 12 July, 2022"),
    ("m67", "Ilse: My sister sent photos from her sailing trip, the boat looks tiny.", "10:50 am on 2 August, 2022"),
    ("m68", "Teodor: Sailing is on my list too, one day.", "10:50 am on 2 August, 2022"),
    ("m71", "Ilse: Started running again, three mornings a week.", "7:05 am on 19 August, 2022"),
    ("m72", "Teodor: Good for you, I can barely manage one.", "7:05 am on 19 August, 2022"),
    ("m75", "Ilse: The beach near the cape has a surf school now, I saw the sign.", "4:30 pm on 30 August, 2022"),
    ("m76", "Teodor: Maybe lessons would help with the standing-up part.", "4:30 pm on 30 August, 2022"),
    ("m85", "Ilse: Two days in the water and I still can't turn properly.", "9:30 am on 15 September, 2022"),
    ("m86", "Teodor: Turning took me a whole summer when I skated.", "9:30 am on 15 September, 2022"),
    ("m12", "Teodor: Went to the pool with my nephew, he only wanted the slide.", "5:10 pm on 20 January, 2022"),
    ("m13", "Ilse: Kids and slides, no surprise there.", "5:10 pm on 20 January, 2022"),
    ("m27", "Ilse: My new wetsuit arrived, it is a size too small.", "6:45 pm on 1 April, 2022"),
    ("m28", "Teodor: Send it back before the season starts.", "6:45 pm on 1 April, 2022"),
    ("m49", "Ilse: The coast house has no internet, so you won't hear from me for a week.", "9:00 pm on 5 July, 2022"),
    ("m50", "Teodor: Enjoy it, we will survive.", "9:00 pm on 5 July, 2022"),
    ("m63", "Ilse: Sunburnt shoulders, that's my souvenir from the coast.", "8:15 pm on 12 July, 2022"),
    ("m79", "Teodor: Our office is doing a kayak day in October, I said yes.", "12:15 pm on 6 September, 2022"),
    ("m80", "Ilse: You will love it, kayaking is easy on the arms compared to paddling a board.", "12:15 pm on 6 September, 2022"),
    ("m91", "Ilse: The storm took the roof off the surf school's shed, they posted photos.", "8:20 pm on 10 October, 2022"),
    ("m92", "Teodor: Hope nobody was there.", "8:20 pm on 10 October, 2022"),
    ("m95", "Ilse: Winter swimming group starts in November, I'm tempted.", "6:00 pm on 28 October, 2022"),
]
_DEMO_REASON = (
    "m57 is the cited turn: said on Tuesday, 12 July 2022, 'on Saturday' is 9 July 2022, so the reference answer "
    "is supported. But m83, said on 15 September 2022, tells of another weekend of surfing at the cape, and m85 "
    "describes those two days in the water. Ilse went surfing more than once, and the question does not say which "
    "time, so it has more than one true answer. m42-m44 are only the plan for July and the rest is about other things."
)
_DEMO_VERDICT = "AMBIGUOUS: m83 (said 15 September 2022) tells of a second surfing weekend, so the question has more than one true answer"


def uniqueness_demonstration() -> List[dict]:
    """The demonstration turns placed before the real request (environment's own format)."""
    entries = [{"id": i, "fact": f, "recorded_at": [d]} for i, f, d in _DEMO_ROWS]
    return [
        {"role": "user", "content": uniqueness_user_message(
            _DEMO_ASKED_ON, _DEMO_QUESTION, _DEMO_ANSWER, _DEMO_CITED)},
        {"role": "assistant", "content": (
            _search_call(_DEMO_QUERY) + _information(entries, _DEMO_QUERY)
            + _DEMO_REASON + f"\n<answer>{_DEMO_VERDICT}</answer>"
        )},
    ]


def uniqueness_messages(
    asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str]]
) -> List[dict]:
    return (
        [{"role": "system", "content": UNIQUENESS_SYSTEM}]
        + uniqueness_demonstration()
        + [{"role": "user", "content": uniqueness_user_message(asked_on, question, answer, cited_turns)}]
    )


def build_uniqueness_row(
    *,
    index: int,
    qtype: str,
    asked_on: str,
    question: str,
    answer: str,
    cited_turns: Sequence[Tuple[str, str]],
    store: dict,
) -> dict:
    """RLHFDataset row for one gate-U rollout, searching the candidate's raw store."""
    return build_search_verification_row(
        data_source="memsp_gate_uniqueness",
        prompt=uniqueness_messages(asked_on, question, answer, cited_turns),
        index=index, qtype=qtype, store=store,
    )


def parse_uniqueness(text: str) -> Optional[bool]:
    """True for UNIQUE, False for AMBIGUOUS, None when the verdict after the thinking is missing."""
    tail = str(text or "").split("</think>")[-1]
    found = re.findall(r"<answer>\s*(UNIQUE|AMBIGUOUS)\b", tail, re.I)
    if not found:
        return None
    return found[-1].upper() == "UNIQUE"


def uniqueness_reason(text: str) -> str:
    """The reason after AMBIGUOUS in the last verdict ("" when none)."""
    tail = str(text or "").split("</think>")[-1]
    found = re.findall(r"<answer>\s*AMBIGUOUS\b\s*:?\s*([^<]*?)\s*</answer>", tail, re.I)
    return found[-1].strip() if found else ""


def uniqueness_decision(votes: Sequence[Optional[bool]], reasons: Sequence[str] = ()) -> Dict[str, object]:
    """Majority of the parsed votes; no parsed vote -> inconclusive (``passed`` None).

    ``reason`` is the first AMBIGUOUS reason given, kept with the record for audits.
    """
    parsed = [v for v in votes if v is not None]
    reason = next((r for r in reasons if r), "")
    if not parsed:
        return {"passed": None, "votes": list(votes), "reason": reason}
    return {"passed": sum(parsed) * 2 > len(parsed), "votes": list(votes), "reason": reason}


def apply_uniqueness_verdict(rec: dict, verdict: Optional[dict]) -> None:
    """Gate U on a candidate record every earlier gate accepted.

    AMBIGUOUS rejects (``valid`` False, ``reject_stage`` gate_U, quality
    rejected, the reason under ``gates[U_uniqueness]``). A missing verdict is
    inconclusive: the verifier, not the proposer, failed, so the candidate
    stays valid exam data but carries gate C's inconclusive flags
    (``verification_inconclusive``: no proposer credit, a neutral advantage).
    UNIQUE keeps the candidate untouched.
    """
    rec.setdefault("gates", {})[GATE_KEY] = verdict
    if not rec.get("valid"):
        return
    if not verdict or verdict.get("passed") is None:
        import os as _os
        if _os.environ.get("GATE_U_REJECT_INCONCLUSIVE", "").strip().lower() in ("1", "true", "yes"):
            rec["valid"] = False
            rec["reject_stage"] = REJECT_STAGE
        rec["verification_inconclusive"] = True
        rec["verification_inconclusive_stage"] = REJECT_STAGE
        rec["selection_stage"] = f"{REJECT_STAGE}_verification_inconclusive"
    elif verdict.get("passed") is not True:
        rec["valid"] = False
        rec["reject_stage"] = REJECT_STAGE
        rec["quality_rejected"] = True
