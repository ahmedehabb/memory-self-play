"""Gate-V adjudication for question validity (2026-10-08, v29).

Gate V asks the live solver to answer a proposed question blind from the raw
conversation and accepts the question when its answers match the proposer's
gold. For temporal questions that rejects many good questions: the blind
reader copies the session date or miscounts a weekday (system_review/
validity_yield_2026-10-08.md: 60% of temporal gate failures were good
questions). When gate V fails or splits on a question of an adjudicated kind,
the same policy model settles the disagreement between the proposer's answer
(A) and the reader's answer (B) by searching the whole conversation:

  A        A is right and B is wrong           -> vote for the question
  SAME     both say the same right thing       -> vote for the question
  B        B is right and A is wrong
  BOTH     different, both true (ambiguous)
  NEITHER  neither, or the conversation does not settle it

A question is accepted on a majority of votes for A or SAME. Offline (bench v2,
qgen_bench_v2_2026-10-08.md, 400 temporal slots) this took temporal valid per
slot from 41% to 84% and passed 47/52 hand-labelled good temporal questions
against 7/28 defective ones; it did NOT separate good from defective single-hop
or multi-hop questions, so it is enabled per kind (recipe: temporal only).
Gates are the model: no rule in code decides validity.
"""

from __future__ import annotations

import collections
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from quarl.memsp.search_proposer import session_day

VERDICTS = ("A", "B", "SAME", "BOTH", "NEITHER")
NOT_SAID = "The conversation does not say."

ADJUDICATOR_SYSTEM = """You settle disagreements about quiz questions on a long conversation between two people, held in many sessions on different dates. A question is asked on its asking date, at the end of the conversation so far, so everything in the conversation has happened by then.

Two answers to the question disagree. Answer A is from the question's writer, who read only part of the conversation. Answer B is from a reader who searched the whole conversation without seeing answer A. Either one may be wrong: the writer may have missed a later change or another true answer; the reader may have picked the wrong turn, missed the right one, or misread a date. Do not take either answer's word for it: check both against the conversation.

You can search the whole conversation by writing the words to search for between <search> and </search>; each result lists matching turns with an id, the words said, and when it was said. You can search up to three times. Search for what the question asks about, and look for the turns behind answer A and the turns behind answer B.

Then decide, for the question as asked on the asking date:
- A: answer A is right and answer B is wrong.
- B: answer B is right and answer A is wrong.
- SAME: both state the same thing and it is right, even if one is padded with extra words or quotes the turn nearly word for word.
- BOTH: they are different, and each is a true answer to the question, so the question has more than one right answer.
- NEITHER: neither is right, or the conversation does not settle the question.

For a question about when something happened, work out the event's date from the date the turn was said and its time phrase: 'yesterday' said on 5 May 2023 is 4 May 2023; 'last Friday' said on Tuesday, 9 May 2023 is 5 May 2023, which can also be written 'the Friday before 9 May 2023'; 'last week' said then is the week before 9 May 2023. The date a turn was said is not the event's date unless the turn says it happened that day. Different wordings of the same day or period are the same answer.

End with your decision in answer tags, for example <answer>B</answer>. Each user message is a different conversation."""

REMINDER = "Search the conversation before you decide."


def _turn_line(timestamp: str, text: str) -> str:
    return f"- said on {session_day(timestamp)}: {text}"


def adjudicator_user_message(
    asked_on: str,
    question: str,
    gold: str,
    gold_turns: Sequence[Tuple[str, str]],
    reader_answer: str,
) -> str:
    """The request: asking date, question, answer A with the turns the writer cited, answer B."""
    lines = [
        f"Asking date: {session_day(asked_on)}",
        f"QUESTION: {question}",
        f"ANSWER A (the writer's): {gold}",
        "Turns the writer cited:",
    ]
    lines += [_turn_line(ts, text) for ts, text in gold_turns]
    lines.append(f"ANSWER B (the reader's): {reader_answer}")
    return "\n".join(lines) + "\n\n" + REMINDER


# v31: the trainer's renderer (QuarkChatTemplate qwen3_think) shows no Qwen tool block, so
# <tool_call> was defined only by these demonstrations; live, the adjudicator searched in 0% of
# rollouts with it and in 100% with <search>, the renderer's own syntax (qgen_bench_v8/adj11).
def _search_call(query: str) -> str:
    return "<search>" + query + "</search>"


def _information(rows: Sequence[Tuple[str, str, str]], query: str) -> str:
    """A search result exactly as the rollout inserts it after a search call."""
    return "\n<information>\n" + json.dumps({
        "result": [{"id": i, "fact": f, "recorded_at": [d]} for i, f, d in rows],  # 2026-10-13: no history list
        "search_calls_remaining": 2,
        "queries_executed": [query],
    }, ensure_ascii=False) + "</information>\n\n"


# Invented demonstrations; outcomes B (stale writer), A (reader misread a date),
# BOTH (two parties), SAME (padded reader answer), so they do not favour the writer.
_DEMO_CASES = [
    {"asked_on": "2:10 pm on 2 August, 2022", "q": "Where does Ilse volunteer on Saturdays?",
     "gold": "the animal shelter",
     "gold_turns": [("4:02 pm on 3 March, 2022", "Ilse: I've started volunteering at the animal shelter on Saturdays.")],
     "b": "the town library", "query": "Ilse volunteering on Saturdays",
     "rows": [("m31", "Ilse: I've started volunteering at the animal shelter on Saturdays.", "4:02 pm on 3 March, 2022"),
              ("m64", "Ilse: The shelter closed down, so now I volunteer at the town library on Saturdays.", "9:41 am on 9 June, 2022"),
              ("m40", "Teodor: The storm last night bent two branches near the house.", "8:30 am on 10 February, 2022")],
     "reason": "m31 (March) supports the shelter, but m64 (June, later) says the shelter closed and she now volunteers at the library. As of 2 August 2022 the library is right; the shelter is out of date.",
     "outcome": "B"},
    {"asked_on": "7:15 pm on 20 April, 2022", "q": "When did Teodor sell his old car?",
     "gold": "2 March 2022",
     "gold_turns": [("1:15 pm on 3 March, 2022", "Teodor: I finally sold my old car yesterday!")],
     "b": "3 March 2022", "query": "Teodor sold his old car",
     "rows": [("m45", "Teodor: I finally sold my old car yesterday!", "1:15 pm on 3 March, 2022"),
              ("m12", "Teodor: Thinking about selling the car before summer.", "4:02 pm on 16 January, 2022")],
     "reason": "m45 was said on 3 March 2022 and says 'yesterday', so the sale was on 2 March 2022. 3 March 2022 is only the day he said it.",
     "outcome": "A"},
    {"asked_on": "6:00 pm on 30 November, 2022", "q": "What did Ilse bake for the party?",
     "gold": "a lemon cake",
     "gold_turns": [("3:20 pm on 14 May, 2022", "Ilse: I baked a lemon cake for Teodor's birthday party.")],
     "b": "cinnamon rolls", "query": "Ilse baked for a party",
     "rows": [("m20", "Ilse: I baked a lemon cake for Teodor's birthday party.", "3:20 pm on 14 May, 2022"),
              ("m77", "Ilse: I made cinnamon rolls for the office party, they were gone in minutes.", "11:05 am on 21 November, 2022")],
     "reason": "There were two parties: the lemon cake for the birthday party (m20) and the cinnamon rolls for the office party (m77). The question does not say which party, so both are true answers.",
     "outcome": "BOTH"},
    {"asked_on": "5:40 pm on 12 October, 2022", "q": "What did Teodor name his new puppy?",
     "gold": "Biscuit",
     "gold_turns": [("8:12 pm on 30 August, 2022", "Teodor: We brought the puppy home and named him Biscuit!")],
     "b": "Teodor named his new puppy Biscuit when they brought him home in August.",
     "query": "Teodor puppy name",
     "rows": [("m88", "Teodor: We brought the puppy home and named him Biscuit!", "8:12 pm on 30 August, 2022"),
              ("m90", "Ilse: Biscuit is adorable, how is he sleeping?", "8:12 pm on 30 August, 2022")],
     "reason": "m88 names the puppy Biscuit and nothing renames him. Both answers say Biscuit; one only adds when he came home.",
     "outcome": "SAME"},
]


def adjudicator_demonstration() -> List[dict]:
    """The demonstration turns placed before the real request (environment's own format)."""
    messages = []
    for case in _DEMO_CASES:
        messages.append({"role": "user", "content": adjudicator_user_message(
            case["asked_on"], case["q"], case["gold"], case["gold_turns"], case["b"])})
        messages.append({"role": "assistant", "content": (
            _search_call(case["query"]) + _information(case["rows"], case["query"])
            + case["reason"] + f"\n<answer>{case['outcome']}</answer>"
        )})
    return messages


def build_search_verification_row(
    *,
    data_source: str,
    prompt: List[dict],
    index: int,
    qtype: str,
    store: dict,
) -> dict:
    """RLHFDataset row for one verification rollout that searches the candidate's raw store.

    Shared by the adjudicator and gate U (quarl/memsp/uniqueness_gate.py): the
    search tool is bound to the raw conversation store up to the asking date
    with the proposer's own recall budget. ``index`` comes back in
    ``extra_info`` so the caller can match responses to candidates; -1 marks
    world-size padding that is ignored on read-back.
    """
    if not store.get("episode_id"):
        raise ValueError(f"{data_source} needs the candidate's raw conversation store")
    create_kwargs = {
        "episode_id": store["episode_id"],
        "bound_qtype": qtype,
        "multihop_proposer_search": True,  # the raw store's recall budget, as gate V and the proposer
    }
    if store.get("store_id") is not None and store.get("revision") is not None:
        create_kwargs["store_id"] = store["store_id"]
        create_kwargs["revision"] = store["revision"]
    return {
        "data_source": data_source,
        "prompt": list(prompt),
        "ability": "question-verification",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<not trained>"]}},
        "extra_info": {
            "index": index,
            "qtype": qtype,
            "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": create_kwargs}},
        },
    }


def build_adjudicator_row(
    *,
    index: int,
    qtype: str,
    asked_on: str,
    question: str,
    gold: str,
    gold_turns: Sequence[Tuple[str, str]],
    reader_answer: str,
    store: dict,
) -> dict:
    """RLHFDataset row for one adjudication rollout, searching the candidate's raw store."""
    return build_search_verification_row(
        data_source="memsp_gate_adjudication",
        prompt=(
            [{"role": "system", "content": ADJUDICATOR_SYSTEM}]
            + adjudicator_demonstration()
            + [{"role": "user", "content": adjudicator_user_message(
                asked_on, question, gold, gold_turns, reader_answer)}]
        ),
        index=index, qtype=qtype, store=store,
    )


def parse_verdict(text: str) -> Optional[str]:
    """The last <answer> verdict after the thinking, or None."""
    tail = str(text or "").split("</think>")[-1]
    found = re.findall(r"<answer>\s*([^<]{1,20}?)\s*</answer>", tail, re.I)
    if not found:
        return None
    verdict = found[-1].strip().upper().strip(".")
    verdict = {"ANSWER A": "A", "ANSWER B": "B"}.get(verdict, verdict)
    return verdict if verdict in VERDICTS else None


def accepts(votes: Sequence[Optional[str]]) -> bool:
    """A majority of votes for the question (A or SAME)."""
    return sum(1 for vote in votes if vote in ("A", "SAME")) * 2 > len(votes)


def pick_reader_answer(predictions: Sequence[str], scores: Sequence[float]) -> str:
    """Answer B: the most common non-empty gate answer that was not graded right."""
    wrong = [str(p or "").strip() for p, s in zip(predictions, scores) if float(s) < 1.0]
    nonempty = [p for p in wrong if p]
    if not wrong:
        nonempty = [str(p or "").strip() for p in predictions if str(p or "").strip()]
    if not nonempty:
        return NOT_SAID
    norm = lambda text: " ".join(re.findall(r"[a-z0-9]+", text.lower()))  # noqa: E731
    best = collections.Counter(norm(p) for p in nonempty).most_common(1)[0][0]
    return next(p for p in nonempty if norm(p) == best)
