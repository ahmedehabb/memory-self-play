"""Unified question gate (2026-11-02, inference-only bench; not wired into the trainer).

One contract for every question kind, in two layers:

Layer 1, exact code checks (facts about the output, no judgement):
  parses; not an exact duplicate within the exam; cited turns exist in the
  conversation up to the asking date; a multi-hop question cites turns of at
  least two sessions; no internal turn id in the question ("c15", "s3:4",
  "turn c17"); no relative-time phrase without a date in the question (the
  existing ``search_proposer.unpinned_relative_time`` rule).

Layer 2, one model gate: the policy model, with the raw-conversation search
tool up to the asking date, checks four things for every kind of question:
  1. the reference answer is correct and complete on the asking date;
  2. the question has exactly one right answer in the whole conversation
     (a repeated event says which time; no open category);
  3. it is about a person's life, not about the conversation, a session, a
     turn, a photo, or what someone said;
  4. the reference answer is short (a name, thing, place, date, number or a
     few words).
A question is kept only when every vote says YES.

The demonstrations are invented; no benchmark text appears in the prompt.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from quarl.memsp.search_proposer import _information, _search_call, session_day, unpinned_relative_time
from quarl.memsp.uniqueness_gate import _DEMO_ROWS as _SURF_ROWS

# ---------------------------------------------------------------- layer 1

_TURN_ID_RE = re.compile(r"\b[cms]\d{1,4}(?::\d{1,4})?\b|\b(?:turn|session|entry)\s*#?\s*[a-z]?\d+\b", re.IGNORECASE)


def normalize_question(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", str(text or "").lower()))


def internal_id(question: str) -> str:
    """The internal turn/session id written in the question, or ''."""
    for match in _TURN_ID_RE.finditer(str(question or "")):
        token = match.group(0)
        # a lone letter+digits id must be lowercase as the environment writes it (c15, s3:4, m57)
        if token[0].isupper() and not token.lower().startswith(("turn", "session", "entry")):
            continue
        return token
    return ""


def layer1_failures(
    *,
    question: str,
    answer: str,
    qtype: str,
    cited_span_ids: Sequence[str],
    conversation_span_ids: Sequence[str],
    cited_timestamps: Sequence[str],
    asked_on: str,
    earlier_exam_questions: Sequence[str] = (),
) -> List[str]:
    """Names of the failed exact checks, in order ([] = passes layer 1)."""
    failed: List[str] = []
    if not str(question or "").strip() or not str(answer or "").strip():
        return ["parse"]
    norm = normalize_question(question)
    if norm and norm in {normalize_question(q) for q in earlier_exam_questions}:
        failed.append("duplicate")
    known = set(conversation_span_ids)
    if not cited_span_ids or any(s not in known for s in cited_span_ids):
        failed.append("cited_turn_missing")
    if qtype == "multi_hop" and len({str(s).split(":")[0] for s in cited_span_ids}) < 2:
        failed.append("multi_hop_one_session")
    if internal_id(question):
        failed.append("internal_id")
    if unpinned_relative_time(question, asked_on, cited_timestamps):
        failed.append("relative_time")
    return failed


# ---------------------------------------------------------------- layer 2

GATE_SYSTEM = """You check quiz questions on a long conversation between two people, held in many sessions on different dates. A question is asked on its asking date, at the end of the conversation so far, so everything in the conversation has happened by then. A writer made the question and a reference answer from a few turns, which it cites. The writer did not read the rest of the conversation.

You can search the whole conversation by writing the words to search for between <search> and </search>; each result lists matching turns with an id, the words said, and the date they were said. You can search up to three times. Search for the thing the question asks about in the people's own words.

Keep the question only if all four rules hold:
1. CORRECT: the cited turns support the reference answer, it is complete, and it is still true on the asking date.
2. ONE ANSWER: the question has exactly one right answer in the whole conversation. No other turn gives it a different true answer or a later change. If the thing happened more than once, the question says which time. A question about a kind of thing that has several members (an activity, a food, a trip) has one answer only when it asks for all of them and the reference answer lists them all. A question that compares events needs every compared event told with a time that can be placed on a date.
3. ABOUT LIFE: it asks about the people's lives (what they did, have, like, plan; who, where, when), not about the conversation itself: not about a session, a turn, a shared photo, or what someone said, told, asked or mentioned.
4. SHORT: the reference answer is short: a name, a thing, a place, a date, a number, or a few words, not a sentence.

Different wordings of one answer are the same answer. For when something happened, work out the event's date from the date the turn was said and its time phrase: 'yesterday' said on 5 May 2023 is 4 May 2023; 'last Friday' said on Tuesday, 9 May 2023 is 5 May 2023, which a reference answer may also give as 'the Friday before 9 May 2023'. The date a turn was said is not the event's date unless the turn says it happened that day.

End with <answer>YES</answer> when all four rules hold, or <answer>NO: the number of the first rule that fails and why</answer>. Each user message is a different conversation."""

REMINDER = "Search the conversation before you decide."


def gate_user_message(asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str]]) -> str:
    lines = [
        f"Asking date: {session_day(asked_on)}",
        f"QUESTION: {question}",
        f"REFERENCE ANSWER: {answer}",
        "Turns the writer cited:",
    ]
    lines += [f"- said on {session_day(ts)}: {text}" for ts, text in cited_turns]
    return "\n".join(lines) + "\n\n" + REMINDER


# Demonstration 1 (invented, the surfing conversation of gate U): rule 2 fails.
_DEMO_NO = {
    "asked_on": "6:00 pm on 28 October, 2022",
    "q": "When did Ilse go surfing?",
    "a": "9 July 2022",
    "cited": [("8:15 pm on 12 July, 2022", "Ilse: I went surfing on Saturday, the waves were perfect.")],
    "query": "Ilse surfing",
    "rows": _SURF_ROWS,
    "reason": (
        "Rule 1: m57 was said on Tuesday, 12 July 2022, so 'on Saturday' is 9 July 2022; the reference answer is "
        "supported. Rule 2: m83, said on 15 September 2022, tells of another weekend of surfing at the cape. Ilse "
        "went surfing more than once and the question does not say which time, so it has more than one right answer."
    ),
    "verdict": "NO: 2, m83 (said 15 September 2022) tells of a second surfing weekend and the question does not say which time",
}

# Demonstration 2 (invented): every rule holds.
_DEMO_YES = {
    "asked_on": "9:10 pm on 14 March, 2024",
    "q": "What breed is the puppy Ravi adopted?",
    "a": "a beagle",
    "cited": [("7:30 pm on 2 February, 2024", "Ravi: We adopted a puppy on Sunday! A beagle, he howls at the vacuum.")],
    "query": "Ravi puppy dog breed",
    "rows": [
        ("m112", "Ravi: We adopted a puppy on Sunday! A beagle, he howls at the vacuum.", "7:30 pm on 2 February, 2024"),
        ("m113", "Noor: A beagle! What did you name him?", "7:30 pm on 2 February, 2024"),
        ("m114", "Ravi: Pickle. My daughter chose it, no debate allowed.", "7:30 pm on 2 February, 2024"),
        ("m131", "Ravi: Pickle chewed through the charger cable, so the puppy phase is real.", "6:45 pm on 19 February, 2024"),
        ("m132", "Noor: Ha, keep the cables high up for a few months.", "6:45 pm on 19 February, 2024"),
        ("m88", "Noor: My neighbour's dog had puppies, they are giving them away.", "8:05 pm on 11 January, 2024"),
        ("m89", "Ravi: Tempting, but our landlord said no pets until the new lease.", "8:05 pm on 11 January, 2024"),
        ("m97", "Ravi: The new lease allows pets, so we are looking at shelters.", "5:20 pm on 22 January, 2024"),
        ("m98", "Noor: The shelter on Elm Street has lots of small dogs.", "5:20 pm on 22 January, 2024"),
        ("m150", "Ravi: Took Pickle to puppy class, he was the loudest one there.", "9:10 pm on 14 March, 2024"),
        ("m151", "Noor: Beagles and their voices, no surprise there.", "9:10 pm on 14 March, 2024"),
        ("m72", "Noor: We are cat people, the two of them run the house.", "4:40 pm on 28 December, 2023"),
    ],
    "reason": (
        "Rule 1: m112 says the puppy they adopted is a beagle, and m131 and m150 show they still have him on the "
        "asking date. Rule 2: Ravi adopted one puppy; m88-m98 are plans and other people's dogs, so there is one "
        "right answer. Rule 3: it asks about Ravi's life, not about the conversation. Rule 4: 'a beagle' is short."
    ),
    "verdict": "YES",
}


def _demo_turns(case: dict) -> List[dict]:
    entries = [{"id": i, "fact": f, "recorded_at": [d]} for i, f, d in case["rows"]]
    return [
        {"role": "user", "content": gate_user_message(case["asked_on"], case["q"], case["a"], case["cited"])},
        {"role": "assistant", "content": (
            _search_call(case["query"]) + _information(entries, case["query"], history=False)
            + case["reason"] + f"\n<answer>{case['verdict']}</answer>"
        )},
    ]


def gate_messages(asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str]]) -> List[dict]:
    return (
        [{"role": "system", "content": GATE_SYSTEM}]
        + _demo_turns(_DEMO_NO)
        + _demo_turns(_DEMO_YES)
        + [{"role": "user", "content": gate_user_message(asked_on, question, answer, cited_turns)}]
    )


def parse_vote(text: str) -> Tuple[Optional[bool], Optional[int], str]:
    """(YES -> True / NO -> False / None when no verdict after the thinking, failed rule number, reason)."""
    tail = str(text or "").split("</think>")[-1]
    found = re.findall(r"<answer>\s*(YES|NO)\b\s*:?\s*([^<]*?)\s*</answer>", tail, re.I)
    if not found:
        return None, None, ""
    verdict, reason = found[-1]
    if verdict.upper() == "YES":
        return True, None, ""
    rule = re.search(r"\b([1-4])\b", reason)
    return False, int(rule.group(1)) if rule else None, reason.strip()


def gate_decision(votes: Sequence[Optional[bool]]) -> bool:
    """Kept only when every vote parsed and said YES."""
    return bool(votes) and all(v is True for v in votes)


def gate_summary(texts: Sequence[str]) -> Dict[str, object]:
    parsed = [parse_vote(t) for t in texts]
    return {
        "passed": gate_decision([p[0] for p in parsed]),
        "votes": [p[0] for p in parsed],
        "rules": [p[1] for p in parsed],
        "reasons": [p[2] for p in parsed],
    }


# ---------------------------------------------------------------- layer 2, version 2 (retrieved turns in the prompt)
#
# Bench finding (v1 above, 2026-11-02): with thinking on, the policy decides inside <think> before it can search
# (the tool runs only after </think>); 331 of 334 pre-search YES plans stayed YES after the search, 148 of 525
# votes never searched, and rules 2 and 3 almost never fired. Version 2 gives the gate the cited turns plus the
# best-matching turns of the whole conversation up to the asking date in the request itself, asks for one line
# per rule, and states rules 2 and 3 more operationally (still one contract for every kind of question).

GATE_SYSTEM_V2 = """You check quiz questions on a long conversation between two people, held in many sessions on different dates. A question is asked on its asking date, at the end of the conversation so far, so everything in the conversation has happened by then. A writer made the question and a reference answer from a few turns, which it cites. The writer did not read the rest of the conversation. You are given the cited turns and the other turns of the whole conversation that best match the question, each with an id and the date it was said.

Keep the question only if all four rules hold:
1. CORRECT: the cited turns support the reference answer for the person the question names, it is complete, and it is still true on the asking date.
2. ONE ANSWER: the question has exactly one right answer in the whole conversation. Read the other turns: if one of them tells of the same kind of event at another time, a different true answer, or a later change, the question has more than one answer unless it says which time. A question about a kind of thing (what someone has done, made, bought, tried, or likes) needs the reference answer to list every member the conversation tells of. A question that compares events needs every compared event told with a time that can be placed on a date.
3. ABOUT LIFE: it asks about the people's lives (what they did, have, like, plan; who, where, when). A question that asks what someone said, told, mentioned, shared, advised or asked, or that asks about the conversation, a session, a turn or a shared photo, fails this rule even when the words are about their life.
4. SHORT: the reference answer is short: a name, a thing, a place, a date, a number, or a few words, not a sentence.

Different wordings of one answer are the same answer. For when something happened, work out the event's date from the date the turn was said and its time phrase: 'yesterday' said on 5 May 2023 is 4 May 2023; 'last Friday' said on Tuesday, 9 May 2023 is 5 May 2023, which a reference answer may also give as 'the Friday before 9 May 2023'. The date a turn was said is not the event's date unless the turn says it happened that day.

Write one line per rule, 'Rule N: yes' or 'Rule N: no' with the turn ids that decide it, then end with <answer>YES</answer> when all four rules hold, or <answer>NO: the number of the first rule that fails and why</answer>. Each user message is a different conversation."""


def gate_user_message_v2(
    asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str, str]],
    other_turns: Sequence[Tuple[str, str, str]],
) -> str:
    """``cited_turns`` / ``other_turns``: (id, date said, words); other turns are the best-matching ones, in
    conversation order."""
    lines = [
        f"Asking date: {session_day(asked_on)}",
        f"QUESTION: {question}",
        f"REFERENCE ANSWER: {answer}",
        "Turns the writer cited:",
    ]
    lines += [f"- {mid} (said on {session_day(ts)}): {text}" for mid, ts, text in cited_turns]
    lines.append("Other turns of the conversation that best match the question:")
    lines += [f"- {mid} (said on {session_day(ts)}): {text}" for mid, ts, text in other_turns]
    return "\n".join(lines)


def _demo_v2(case: dict, cited_ids: Sequence[str], rule_lines: str, verdict: str) -> List[dict]:
    cited = set(cited_ids)
    other = sorted(((i, d, f) for i, f, d in case["rows"] if i not in cited), key=lambda r: int(r[0][1:]))
    cited_rows = [(i, d, f) for i, f, d in case["rows"] if i in cited]
    return [
        {"role": "user", "content": gate_user_message_v2(case["asked_on"], case["q"], case["a"], cited_rows, other)},
        {"role": "assistant", "content": rule_lines + f"\n<answer>{verdict}</answer>"},
    ]


# Demonstration 3 (invented): rule 3 fails, the question asks what someone said.
_DEMO_SAID = {
    "asked_on": "8:40 pm on 2 November, 2023",
    "q": "What did Lior say about his new bike?",
    "a": "it rides like a dream",
    "cited": [("6:15 pm on 16 October, 2023", "Lior: Picked up my new bike on Saturday, it rides like a dream!")],
    "rows": [
        ("m201", "Lior: Picked up my new bike on Saturday, it rides like a dream!", "6:15 pm on 16 October, 2023"),
        ("m202", "Mara: Which one did you get in the end?", "6:15 pm on 16 October, 2023"),
        ("m203", "Lior: The green gravel bike from the shop by the station.", "6:15 pm on 16 October, 2023"),
        ("m177", "Lior: My old bike's chain snapped again, I think it's time.", "7:05 pm on 30 September, 2023"),
        ("m230", "Lior: Rode the new bike to work all week, my legs hate me.", "8:40 pm on 2 November, 2023"),
        ("m231", "Mara: Give it a month, it gets easier.", "8:40 pm on 2 November, 2023"),
    ],
}

_V2_DEMOS = (
    (_DEMO_NO, ["m57"],
     "Rule 1: yes - m57 was said on Tuesday, 12 July 2022, so 'on Saturday' is 9 July 2022.\n"
     "Rule 2: no - m83 and m85 (said 15 September 2022) tell of another weekend of surfing, and the question does not say which time.\n"
     "Rule 3: yes - it asks about Ilse's life.\nRule 4: yes - a date.",
     "NO: 2, m83 tells of a second surfing weekend and the question does not say which time"),
    (_DEMO_SAID, ["m201"],
     "Rule 1: yes - m201 has those words.\nRule 2: yes - one statement.\n"
     "Rule 3: no - it asks what Lior said, not about his life; a question about the bike itself (which bike he bought: the green gravel bike, m203) would be about his life.\n"
     "Rule 4: yes - a few words.",
     "NO: 3, it asks what Lior said about the bike, not about his life"),
    (_DEMO_YES, ["m112"],
     "Rule 1: yes - m112 says the puppy they adopted is a beagle; m131 and m150 show they still have him.\n"
     "Rule 2: yes - one puppy; m88-m98 are plans and other people's dogs.\n"
     "Rule 3: yes - it asks about Ravi's life.\nRule 4: yes - 'a beagle'.",
     "YES"),
)


def gate_messages_v2(
    asked_on: str, question: str, answer: str, cited_turns: Sequence[Tuple[str, str, str]],
    other_turns: Sequence[Tuple[str, str, str]],
) -> List[dict]:
    messages = [{"role": "system", "content": GATE_SYSTEM_V2}]
    for case, cited_ids, rule_lines, verdict in _V2_DEMOS:
        messages += _demo_v2(case, cited_ids, rule_lines, verdict)
    messages.append({"role": "user", "content": gate_user_message_v2(asked_on, question, answer, cited_turns, other_turns)})
    return messages
