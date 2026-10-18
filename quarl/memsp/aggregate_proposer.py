"""Multi-hop aggregation proposer (MXA, 2026-10-15): lists and counts over sessions, built by session readers.

Why. Validation multi-hop is 58-67% "all the things of one kind" (lists: "Where has P camped?" -> beach,
mountains, forest) plus 6% counts, with evidence in 2-4+ sessions; 100% of accepted training multi-hop
questions are "Which came first, A or B?". The seeded generalization (MXS, search_proposer.py,
qgen_bench_v9/run9) asked the proposer to read 32 search hits and compose the list itself: 32-51% of slots
never searched, and the lists it composed were mostly wrong (hand-read gate-V failures: 12/14 wrong, the
other speaker's items, photo captions, plans, invented items; accepted: 6/14 wrong) -> ~5% real & right per
slot against a 12% bar. The 8B cannot pick the instances of one relation out of 32 decontextualised turns,
but it reads ONE session well (single-hop golds are right ~70% per slot).

What. The work is split so that every step is one the model does well, and the structure, not the
proposer's own judgement, carries the multi-session need:

  stage A  (proposer, one session shown, no search)  asks for all the things of one kind in one person's
           life that this session tells -- a general question about the whole conversation -- and answers
           it from this session (``build_aggregate_question_row``).
  env      searches the raw conversation (up to the checkpoint, the shown session hidden) with exactly
           that question (query = question, structural: the environment runs it), and takes the sessions
           of the best hits (``finding_sessions``).
  readers  the trainer's tool-less one-hop reader (SOLVER_VERIFICATION_TEMPLATE over one whole session)
           answers the question from each of those sessions ALONE, twice; a session whose two answers are
           both real answers (not 'Unknown') is a finding (``session_finding``).
  stage B  (proposer, same policy) sees its question, its own answer and cited turns, and per finding
           session: the date, the reader's answer and the session's matching turns; it writes the final
           answer -- every different thing, each once -- citing its c-ids and the m-id of each added
           thing, or ends with the empty JSON when no other session adds anything
           (``build_aggregate_compose_row``, ``compose_contract``).

Every accepted question cites the shown session AND at least one other session's turn, each of which a
reader found on its own: the question needs both by construction (each session alone gives a strict
part), and the per-span readers and gates check it. The gold is the union of items, each tied to a turn.
No rule in code decides correctness: readers, gate V, adjudication, gate C and gate U are the model.

Status: BENCH-GATED, not wired into the trainer (``memsp.multi_session.proposer_multihop_aggregate``
defaults to false and the trainer refuses true until the port); bench
outputs/hourly_monitor/qgen_bench_v10/run_mxa_bench.py. All names in prompts are invented.

PORT PLAN (memsp_ray_trainer.py; only after the user decides on the bench):
 1. __init__: replace the refusal with validation (needs proposer_mode=search; exclusive with
    proposer_multihop_seeded); recipe/launcher/rl_config switches default false.
 2. _propose_terminal_questions_search: a multi-hop slot builds ``build_aggregate_question_row`` on the same
    focus session / turn window the order task uses; it runs in round 0 with the single-hop and temporal rows
    (no extra round); task carries the c-label map and ``aggregate_stage="question"``.
 3. _collect_gated_terminal_exams, after round 0: parse stage A (extract_multihop_candidate_json +
    parse_candidate_details, c-labels); the empty JSON ends the slot (abstention, as today).
 4. Environment search: the exam's raw store (already seeded for gate V) searched with exactly the stage-A
    question, the shown session hidden, PROPOSER_SEARCH_TOPK rows; ``finding_sessions`` picks <= 6 sessions.
 5. Readers: the one-hop check's tool-less reader rows (_assemble_solver_branches with direct_evidence_jsons
    = render_search_result_json(whole session)), rollout_n = READER_SAMPLES, batched over all exams;
    ``session_finding``. No finding -> the slot ends (no fallback to a shown-session question).
 6. Stage B: ``build_aggregate_compose_row`` rows generated in one batched round (the slot of MXS's seeded
    round); the unsearched-citation check uses the shown finding turns (``compose_contract``) instead of
    extract_returned_information_ids; spec: shown_spans = shown session, other_session_spans = the other
    cited sessions, seen_spans = the finding turns shown to stage B.
 7. Gates unchanged (gate V 2+1 + adjudication + one-hop + C + U), or with multihop_item_gate gate VI
    (list_item_gate.py) in place of gate V + adjudication for multi-hop.
 8. Credit: the stage-B row carries the question's proposer reward; the stage-A row joins the same group with
    the same reward (decision for the port); readers are not trained. Metrics memsp/question_data/aggregate_*.
 9. Check: replay the bench responses through _gate_proposals (0 disagreements), as qgen_bench_v9 did.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from quarl.memsp.search_proposer import (
    FOCUS_WINDOW_NOTE,
    asking_gap,
    proposer_context_line,
    render_proposer_session,
    session_day,
)

NONE_JSON = '{"question": "", "answer": "", "evidence_ids": []}'
REMINDER = "Reminder: after a short think, write the JSON."

# How many of the env search's best hits decide which sessions are read, and at most how many sessions
# are read per question (2 reader samples each). The search itself returns PROPOSER_SEARCH_TOPK (32).
FINDING_TOP_HITS = 16
FINDING_MAX_SESSIONS = 6
READER_SAMPLES = 2

_ROLE = (
    "You are a question proposer for a long conversation between two people, held in many sessions on different "
    "dates. You write one question about the people in it; it will be answered later by someone who only has a "
    "memory of the conversation."
)
_PHOTO = (
    "A line '[shared photo: ...]' in a turn is an automatic description of a picture someone shared, not something "
    "they said; do not ask about what a picture shows."
)
_JSON = 'End with one JSON object:\n{{"question": "...", "answer": "...", "evidence_ids": ["..."]}}\n'

AGG_QUESTION_TASK = (
    "Ask for all the things of one kind in one person's life: things this session tells, of a kind that other "
    "sessions may tell more of, such as what they have cooked, made, painted, bought, read or adopted, where they "
    "have travelled, camped or volunteered, which instruments, sports or classes they have taken up, what their "
    "pets or children are called, or how many times they have done one thing. Ask it about the whole "
    "conversation, without a date and without 'in this session': 'What has Ilse cooked for Teodor?', 'Where has "
    "Teodor gone camping?', 'How many races has Ilse run?'. Choose a kind narrow enough that every item is a "
    "specific thing the person did, made or has (not a feeling, a trait or a general topic), and count only "
    "things that happened, not plans or wishes. The answer is what this session tells: each item in a few words, "
    "or for 'how many' the number of times this session tells; evidence_ids are the c-ids of the turns that tell "
    "them. If this session tells nothing of that sort, end with " + NONE_JSON + "."
)

AGG_QUESTION_SYSTEM = (
    _ROLE + "\n\n"
    "You are shown one session of the conversation; the other sessions exist, but you cannot see them. Your "
    "question is about the whole conversation: after you write it, it is searched in the other sessions, each "
    "session that may answer it is read on its own, and you are then shown what they say, to complete the "
    "answer. " + _PHOTO + "\n\n"
    "{task}\n\n" + _JSON
    + "evidence_ids lists the c-ids of the turns your answer comes from. The question is read without the session, "
    "so never mention turn ids (c1, m5) or 'this session' in it; write the answer about the person in the third "
    "person ('her aunt', not 'my aunt')."
)

AGG_COMPOSE_TASK = (
    "Write the final answer to your question: every different thing that answers it for the same person, yours "
    "and those the other sessions add, each once and in a few words; for 'how many', the number of different "
    "times. Leave out a thing that is the same as one already listed (told again in another session), something "
    "another person did or has, and plans or wishes that did not happen. Keep your question. If no other session "
    "adds a different thing, end with " + NONE_JSON + "."
)

AGG_COMPOSE_SYSTEM = (
    _ROLE + "\n\n"
    "You asked a question about the whole conversation and answered it from one session (its turns have ids c1, "
    "c2, ...). The question was then searched in the rest of the conversation, and every other session with "
    "matching turns was read on its own by a reader who answered your question from that session alone. You are "
    "shown each session where the reader found an answer: its date, the reader's answer, and the turns of that "
    "session that matched the search (ids m1, m2, ...). A reader can be wrong: check each answer against the "
    "turns. " + _PHOTO + "\n\n"
    "{task}\n\n" + _JSON
    + "evidence_ids lists your c-ids and the m-id of the turn that tells each thing you add. The question is read "
    "without these turns, so never mention turn ids or sessions in it; write the answer about the person in the "
    "third person."
)


# Ablation arm "env search only" (MXE): stage B is shown the matching turns of the same sessions, without the
# readers' answers and without dropping sessions where no reader found anything. It separates what the
# environment-run search buys (no slot can skip searching) from what the session readers buy.
AGG_SEARCH_COMPOSE_SYSTEM = (
    _ROLE + "\n\n"
    "You asked a question about the whole conversation and answered it from one session (its turns have ids c1, "
    "c2, ...). The question was then searched in the rest of the conversation: below are the other sessions with "
    "the best matching turns, each with its date and its matching turns (ids m1, m2, ...). Many matching turns do "
    "not answer the question: check each. " + _PHOTO + "\n\n"
    "{task}\n\n" + _JSON
    + "evidence_ids lists your c-ids and the m-id of the turn that tells each thing you add. The question is read "
    "without these turns, so never mention turn ids or sessions in it; write the answer about the person in the "
    "third person."
)


# Ablation arm "retrieval keyed on the shown session, no draft" (MXK): ONE model call. The environment searches the
# raw store with each turn of the shown session (code, before the model runs) and puts the matching turns of other
# sessions under the session on the input side; the model writes the question and the whole answer at once.
AGG_KEYED_TASK = (
    "Ask for all the things of one kind in one person's life that this session tells and that turns of other "
    "sessions add to, such as what they have cooked, made, painted, bought, read or adopted, where they have "
    "travelled, camped or volunteered, which instruments, sports or classes they have taken up, what their pets or "
    "children are called, or how many times they have done one thing. Ask it about the whole conversation, without a "
    "date: 'What has Ilse cooked for Teodor?', 'Where has Teodor gone camping?', 'How many races has Ilse run?'. "
    "Choose a kind narrow enough that every item is a specific thing the person did, made or has (not a feeling, a "
    "trait or a general topic). The answer is every different thing of that kind, from this session and from the "
    "other sessions' turns, each once and in a few words; for 'how many', the number of different times. Leave out a "
    "thing that is the same as one already listed, something another person did or has, and plans or wishes that "
    "did not happen. If no turn of another session adds a different thing of a kind this session tells, end with "
    + NONE_JSON + "."
)
AGG_KEYED_SYSTEM = (
    _ROLE + "\n\n"
    "You are shown one session of the conversation (turns c1, c2, ...) and, after it, turns of other sessions that "
    "the conversation's search returned for the turns of this session (ids m1, m2, ...), under the date of their "
    "session. Many of them are about other things: check each. " + _PHOTO + "\n\n"
    "{task}\n\n" + _JSON
    + "evidence_ids lists the c-ids of this session's turns the answer uses and the m-id of the turn that tells each "
    "thing other sessions add. The question is read without these turns, so never mention turn ids or 'this "
    "session' in it; write the answer about the person in the third person."
)


# Round 2 (qgen_bench_v10 run10 hand labels, 62 accepted MXE/MXA lists, 34 wrong): ~18 wrong lists came from a broad
# kind ("What has Joan made?", "What has Tim created/collected/acquired?", "Where has Diana travelled?": no complete
# answer, unrelated things gathered), ~7 from items the person did not do themselves (a cake they only ate, a recipe
# card, someone else's dolls), ~3 from plans, ~4 incomplete, ~2 invented. The round-1 task listed broad verbs
# ("made, painted, bought ..."). v2 names narrow kinds and says what an item is; wording only.
_KIND_V2 = (
    "Name one narrow kind of thing in one person's life, such as the dishes they cooked for someone, the races they "
    "ran, the places they volunteered at, the instruments or sports they took up, the classes they took, the books "
    "they read, the trips they took with their family, or what their pets or children are called, or how many times "
    "they did one thing. A broad word such as 'made', 'created', 'bought', 'collected', 'did' or 'travelled' gathers "
    "unrelated things and has no complete answer, so do not ask with one. Every item is something the person did or "
    "has themselves: not something they only ate, saw, liked, were given, planned or showed a recipe or picture of."
)
AGG_QUESTION_TASK_V2 = (
    "Ask for all the things of one kind in one person's life that this session tells and that other sessions may "
    "tell more of. " + _KIND_V2 + " Ask it about the whole conversation, without a date and without 'in this "
    "session': 'What dishes has Teodor cooked for Ilse?', 'Where has Ilse volunteered?', 'How many races has Teodor "
    "run?'. The answer is what this session tells: each item in a few words, or for 'how many' the number of times "
    "this session tells; evidence_ids are the c-ids of the turns that tell them. If this session tells nothing of "
    "such a kind, end with " + NONE_JSON + "."
)
AGG_KEYED_TASK_V2 = (
    "Ask for all the things of one kind in one person's life that this session tells and that turns of other "
    "sessions add to. " + _KIND_V2 + " Ask it about the whole conversation, without a date: 'What dishes has Teodor "
    "cooked for Ilse?', 'Where has Ilse volunteered?', 'How many races has Teodor run?'. The answer is every "
    "different thing of that kind, from this session and from the other sessions' turns, each once and in a few "
    "words; for 'how many', the number of different times. Leave out a thing that is the same as one already listed, "
    "something another person did or has, and plans or wishes that did not happen. If no turn of another session "
    "adds a different thing of such a kind, end with " + NONE_JSON + "."
)
TASK_VERSIONS = (1, 2)


def aggregate_keyed_system(version: int = 1) -> str:
    return AGG_KEYED_SYSTEM.format(task=AGG_KEYED_TASK if int(version) == 1 else AGG_KEYED_TASK_V2)


def aggregate_question_system(version: int = 1) -> str:
    return AGG_QUESTION_SYSTEM.format(task=AGG_QUESTION_TASK if int(version) == 1 else AGG_QUESTION_TASK_V2)


def aggregate_compose_system(readers: bool = True) -> str:
    """Stage B instructions: with the session readers' answers (MXA) or the matching turns only (MXE)."""
    return (AGG_COMPOSE_SYSTEM if readers else AGG_SEARCH_COMPOSE_SYSTEM).format(task=AGG_COMPOSE_TASK)


# ------------------------------------------------------------------------------------------ rendering
def render_own_answer(question: str, answer: str, cited: Sequence[Tuple[str, dict]], asking_timestamp: str) -> str:
    """Stage B's reminder of stage A: the question, its answer and the cited turns under their session header.

    ``cited``: ``(c-label, span)`` pairs in conversation order (labels kept from stage A)."""
    lines = [f"Your question: {question}", f"Your answer: {answer}"]
    current = None
    for label, span in cited:
        session = str(span.get("session_id"))
        if session != current:
            current = session
            ts = str(span.get("timestamp") or "")
            lines.append(f"[Session of {session_day(ts)}{asking_gap(ts, asking_timestamp)}]")
        lines.append(f"[{label}] {span.get('text', '')}")
    return "\n".join(lines)


def render_findings(findings: Sequence[dict], asking_timestamp: str, readers: bool = True, title: str = "") -> str:
    """Stage B's evidence: one block per session, in conversation order.

    ``findings``: ``{"timestamp", "answer", "turns": [(m-label, span), ...]}`` -- the reader's answer and the
    session's turns among the search's best hits, in session order. ``readers=False`` (MXE) prints the matching
    turns only (no reader's answer line)."""
    blocks = [title or ("What other sessions say (each read on its own):" if readers else "Matching turns in other sessions:")]
    for finding in findings:
        ts = str(finding.get("timestamp") or "")
        lines = [f"[Session of {session_day(ts)}{asking_gap(ts, asking_timestamp)}]"]
        if readers:
            lines.append(f"Reader's answer: {finding['answer']}")
        lines += [f"[{label}] {span.get('text', '')}" for label, span in finding["turns"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ------------------------------------------------------------------------------------------ demonstrations
# Invented people and things only (Ilse, Teodor; tests/test_no_heldout_data_in_prompts.py). Rendered through the
# same functions as a live slot. No think block (search_proposer v31: a scripted think is copied and emptied).
def _ts(clock: str, day: int, month: str, year: int) -> str:
    return f"{clock} on {day} {month}, {year}"


def _span(session: str, k: int, ts: str, text: str) -> dict:
    return {"span_id": f"{session}:{k}", "session_id": session, "timestamp": ts, "text": text}


_A1_TS, _A1_PREV, _A1_ASK = _ts("5:45 pm", 26, "May", 2022), _ts("8:20 pm", 30, "April", 2022), _ts("3:20 pm", 16, "September", 2022)
_A1_SPANS = [
    _span("s6", 1, _A1_TS, "Ilse: That risotto last night was the best thing I've eaten all month!"),
    _span("s6", 2, _A1_TS, "Teodor: Glad you liked the mushroom risotto, I'll write down the recipe for you."),
    _span("s6", 3, _A1_TS, "Ilse: Please do. My dumplings never come out that well."),
    _span("s6", 4, _A1_TS, "Teodor: Next week I'll try a proper paella for you, I promise."),
]
_A2_TS, _A2_PREV, _A2_ASK = _ts("10:30 am", 2, "October", 2022), _ts("7:55 pm", 30, "July", 2022), _ts("12:10 pm", 14, "November", 2022)
_A2_SPANS = [
    _span("s9", 1, _A2_TS, "Ilse: Good morning! How was the weekend?"),
    _span("s9", 2, _A2_TS, "Teodor: I ran a 10k race in the park on Saturday, finished in 52 minutes! [shared photo: a "
                           "photography of a man with a medal at a finish line]"),
    _span("s9", 3, _A2_TS, "Ilse: That's fast! My sister wants to run one in the spring."),
    _span("s9", 4, _A2_TS, "Teodor: Tell her to come, the crowd was great."),
]


def _question_demo(spans, ts, prev, ask, position, n_sessions, reading, question, answer, cites) -> Tuple[str, str]:
    text, labels = render_proposer_session(spans, position=position, n_sessions=n_sessions, timestamp=ts,
                                           previous_timestamp=prev, asking_timestamp=ask)
    for label in cites:
        assert label in labels, label
    user = f"{proposer_context_line(n_sessions, ask)}\n{text}\n\n{REMINDER}"
    return user, reading + "\n" + json.dumps({"question": question, "answer": answer, "evidence_ids": list(cites)},
                                             ensure_ascii=False)


_QUESTION_DEMOS = (
    _question_demo(
        _A1_SPANS, _A1_TS, _A1_PREV, _A1_ASK, 6, 11,
        "c2 tells a dish Teodor cooked for Ilse, the mushroom risotto; c3 is Ilse's own cooking and c4 is only a "
        "plan. Other sessions may tell other dishes he cooked for her.",
        "What has Teodor cooked for Ilse?", "a mushroom risotto", ["c2"],
    ),
    _question_demo(
        _A2_SPANS, _A2_TS, _A2_PREV, _A2_ASK, 9, 12,
        "c2 tells one race Teodor ran, the 10k in the park; c3 is about Ilse's sister. Other sessions may tell more "
        "races, so the question asks how many in the whole conversation.",
        "How many races has Teodor run?", "one", ["c2"],
    ),
)

# Stage B: a list with a reader's mistake left out; a count with a repeat left out; nothing new -> empty JSON.
_B1_FINDINGS = [
    {"timestamp": _ts("1:30 pm", 3, "April", 2022), "answer": "a lemon tart",
     "turns": [("m61", {"text": "Teodor: I made you that lemon tart you liked, it's in your fridge!"})]},
    {"timestamp": _ts("4:00 pm", 15, "July", 2022), "answer": "dumplings",
     "turns": [("m135", {"text": "Ilse: I cooked dumplings for you for the first time, and you ate twelve!"}),
               ("m137", {"text": "Teodor: Twelve was too many, but they were worth it."})]},
    {"timestamp": _ts("9:30 am", 6, "August", 2022), "answer": "a fish stew for Ilse's birthday",
     "turns": [("m150", {"text": "Teodor: Happy birthday again! I hope the fish stew I made you last night was worth "
                                 "the wait."}),
               ("m152", {"text": "Teodor: The stew took four hours, but seeing you go back for seconds made it worth "
                                 "it."})]},
]
_B2_FINDINGS = [
    {"timestamp": _ts("2:40 pm", 10, "April", 2022), "answer": "a 5k along the river",
     "turns": [("m66", {"text": "Teodor: First race ever done, a 5k along the river! [shared photo: a photography of a "
                                "man with a medal at a finish line]"}),
               ("m70", {"text": "Teodor: Next time I want to run it under 25 minutes."})]},
    {"timestamp": _ts("7:55 pm", 30, "July", 2022), "answer": "a half marathon in the hills",
     "turns": [("m136", {"text": "Teodor: Ran the half marathon in the hills on Sunday, I'm exhausted but so happy."})]},
    {"timestamp": _ts("4:35 pm", 2, "November", 2022), "answer": "the 10k in the park",
     "turns": [("m181", {"text": "Teodor: My legs only stopped hurting from the 10k in the park last week."}),
               ("m183", {"text": "Teodor: I signed up for the city marathon in March!"})]},
]
_B3_FINDINGS = [
    {"timestamp": _ts("5:20 pm", 2, "July", 2022), "answer": "an old sewing machine",
     "turns": [("m116", {"text": "Ilse: The sewing machine from the flea market works perfectly after a bit of oil."})]},
]
_B3_TS = _ts("9:05 am", 7, "May", 2022)


# MXE demonstrations: the same three cases, with sessions whose matching turns answer nothing kept in.
_E1_EXTRA = {"timestamp": _ts("7:10 pm", 21, "June", 2022), "answer": None,
             "turns": [("m120", {"text": "Teodor: Thanks for dinner last night, your soup was perfect."})]}
_E2_EXTRA = {"timestamp": _ts("8:45 pm", 1, "June", 2022), "answer": None,
             "turns": [("m97", {"text": "Ilse: I ran my first 5k with my sister this morning!"}),
                       ("m104", {"text": "Teodor: Went for an easy 8k run before work, the river path was empty."})]}
_E3_EXTRA = {"timestamp": _ts("6:15 pm", 12, "March", 2022), "answer": None,
             "turns": [("m42", {"text": "Teodor: I picked up three old jazz records at the flea market, two euros "
                                      "each!"})]}


def _by_date(findings):
    import datetime as _dt

    return sorted(findings, key=lambda f: _dt.datetime.strptime(f["timestamp"].split(" on ")[1], "%d %B, %Y"))


def _compose_demo(ask, n_sessions, question, answer, cited, findings, reading, final, readers=True) -> Tuple[str, str]:
    user = (f"{proposer_context_line(n_sessions, ask)}\n\n{render_own_answer(question, answer, cited, ask)}\n\n"
            f"{render_findings(findings, ask, readers=readers)}\n\n{REMINDER}")
    return user, reading + "\n" + json.dumps(final, ensure_ascii=False)


_COMPOSE_DEMOS = (
    _compose_demo(
        _A1_ASK, 11, "What has Teodor cooked for Ilse?", "a mushroom risotto", [("c2", _A1_SPANS[1])], _B1_FINDINGS,
        "m61 adds a lemon tart and m150 a fish stew, both cooked by Teodor for Ilse; m152 is the same stew. The "
        "July reader's dumplings were cooked by Ilse (m135), so they are left out.",
        {"question": "What has Teodor cooked for Ilse?", "answer": "a mushroom risotto, a lemon tart and a fish stew",
         "evidence_ids": ["c2", "m61", "m150"]},
    ),
    _compose_demo(
        _A2_ASK, 12, "How many races has Teodor run?", "one", [("c2", _A2_SPANS[1])], _B2_FINDINGS,
        "m66 is a 5k in April and m136 a half marathon in July, two other races; the November reader's 10k is the "
        "same race as c2, and the marathon in m183 is only planned. With c2 that makes three races.",
        {"question": "How many races has Teodor run?", "answer": "three", "evidence_ids": ["c2", "m66", "m136"]},
    ),
    _compose_demo(
        _ts("6:05 pm", 19, "October", 2022), 10, "What has Ilse bought at the flea market?", "an old sewing machine",
        [("c3", _span("s5", 3, _B3_TS, "Ilse: Look what I found at the flea market this morning, an old sewing machine!"))],
        _B3_FINDINGS,
        "m116 is the same sewing machine again, so no other session adds a different thing.",
        {"question": "", "answer": "", "evidence_ids": []},
    ),
)

_SEARCH_COMPOSE_DEMOS = (
    _compose_demo(
        _A1_ASK, 11, "What has Teodor cooked for Ilse?", "a mushroom risotto", [("c2", _A1_SPANS[1])],
        _by_date(_B1_FINDINGS + [_E1_EXTRA]),
        "m61 adds a lemon tart and m150 a fish stew, both cooked by Teodor for Ilse; m152 is the same stew. m135 is "
        "Ilse cooking dumplings and m120 thanks her for a soup she made, so they are left out.",
        {"question": "What has Teodor cooked for Ilse?", "answer": "a mushroom risotto, a lemon tart and a fish stew",
         "evidence_ids": ["c2", "m61", "m150"]},
        readers=False,
    ),
    _compose_demo(
        _A2_ASK, 12, "How many races has Teodor run?", "one", [("c2", _A2_SPANS[1])],
        _by_date(_B2_FINDINGS + [_E2_EXTRA]),
        "m66 is a 5k in April and m136 a half marathon in July, two other races; m181 is the same 10k as c2, m183 is "
        "only planned, m97 is Ilse's race and m104 a training run. With c2 that makes three races.",
        {"question": "How many races has Teodor run?", "answer": "three", "evidence_ids": ["c2", "m66", "m136"]},
        readers=False,
    ),
    _compose_demo(
        _ts("6:05 pm", 19, "October", 2022), 10, "What has Ilse bought at the flea market?", "an old sewing machine",
        [("c3", _span("s5", 3, _B3_TS, "Ilse: Look what I found at the flea market this morning, an old sewing machine!"))],
        _by_date(_B3_FINDINGS + [_E3_EXTRA]),
        "m116 is the same sewing machine again and m42 is Teodor's records, so no other session adds a different "
        "thing Ilse bought there.",
        {"question": "", "answer": "", "evidence_ids": []},
        readers=False,
    ),
)


_K3_TS = _ts("9:05 am", 7, "May", 2022)
_K3_SPANS = [
    _span("s5", 1, _K3_TS, "Teodor: Morning! Any plans for the weekend?"),
    _span("s5", 2, _K3_TS, "Ilse: Look what I found at the flea market this morning, an old sewing machine! [shared "
                           "photo: a photography of a black sewing machine on a wooden table]"),
    _span("s5", 3, _K3_TS, "Teodor: Nice find! Will you sew curtains with it?"),
]


def _keyed_demo(spans, ts, prev, ask, position, n_sessions, blocks, reading, final) -> Tuple[str, str]:
    text, _labels = render_proposer_session(spans, position=position, n_sessions=n_sessions, timestamp=ts,
                                            previous_timestamp=prev, asking_timestamp=ask)
    user = (f"{proposer_context_line(n_sessions, ask)}\n{text}\n\n{render_findings(blocks, ask, readers=False)}"
            f"\n\n{REMINDER}")
    return user, reading + "\n" + json.dumps(final, ensure_ascii=False)


_KEYED_DEMOS = (
    _keyed_demo(
        _A1_SPANS, _A1_TS, _A1_PREV, _A1_ASK, 6, 11, _by_date(_B1_FINDINGS + [_E1_EXTRA]),
        "c2 is a mushroom risotto Teodor cooked for Ilse; m61 adds a lemon tart and m150 a fish stew, also cooked by "
        "him for her, and m152 is the same stew. m135 is Ilse cooking dumplings and m120 thanks her for a soup she "
        "made, so they are left out, as is the paella in c4, only a plan.",
        {"question": "What has Teodor cooked for Ilse?", "answer": "a mushroom risotto, a lemon tart and a fish stew",
         "evidence_ids": ["c2", "m61", "m150"]},
    ),
    _keyed_demo(
        _A2_SPANS, _A2_TS, _A2_PREV, _A2_ASK, 9, 12, _by_date(_B2_FINDINGS + [_E2_EXTRA]),
        "c2 is a 10k race Teodor ran; m66 is a 5k in April and m136 a half marathon in July, two other races. m181 "
        "is the same 10k, m183 is only planned, m97 is Ilse's race and m104 a training run. That makes three races.",
        {"question": "How many races has Teodor run?", "answer": "three", "evidence_ids": ["c2", "m66", "m136"]},
    ),
    _keyed_demo(
        _K3_SPANS, _K3_TS, _ts("2:40 pm", 10, "April", 2022), _ts("6:05 pm", 19, "October", 2022), 5, 10,
        _by_date(_B3_FINDINGS + [_E3_EXTRA]),
        "c2 is the sewing machine Ilse bought at the flea market; m116 is the same machine again and m42 is "
        "Teodor's records, so no other session adds a different thing of a kind this session tells.",
        {"question": "", "answer": "", "evidence_ids": []},
    ),
)


def aggregate_keyed_demonstration() -> List[dict]:
    return _pairs_to_messages(_KEYED_DEMOS)


def keyed_retrieval(ranked_per_turn: Sequence[Sequence[dict]], *, per_turn: int = 2, limit: int = 32) -> List[dict]:
    """The MXK environment retrieval: ``ranked_per_turn`` holds, for each turn of the shown session in order, the
    store's ranked hits for that turn's text (span dicts, shown session excluded). Takes each turn's best
    ``per_turn`` hits round by round (every turn's best first), without repeats, up to ``limit``."""
    out, seen = [], set()
    for rank in range(max(0, int(per_turn))):
        for hits in ranked_per_turn:
            if rank < len(hits):
                key = str(hits[rank].get("span_id"))
                if key not in seen:
                    seen.add(key)
                    out.append(hits[rank])
                if len(out) >= int(limit):
                    return out
    return out


def build_aggregate_keyed_row(
    *, window_id: str, stream_id: str, index: int, focus_text: str, focus_header: str, blocks: Sequence[dict],
    asking_timestamp: str, focus_window: Tuple[int, int] | None = None, version: int = 1,
) -> dict:
    """MXK row: the shown session, the environment's matching turns of other sessions (``blocks`` as for
    ``render_findings``, readers=False), the optional window note, the reminder. One model call; no tool."""
    user = f"{focus_header}\n{focus_text}" if focus_header else focus_text
    user += "\n\n" + render_findings(blocks, asking_timestamp, readers=False)
    if focus_window is not None:
        user += "\n\n" + FOCUS_WINDOW_NOTE.format(first=int(focus_window[0]), last=int(focus_window[1]))
    user += f"\n\n{REMINDER}"
    prompt = ([{"role": "system", "content": aggregate_keyed_system(version)}] + aggregate_keyed_demonstration()
              + [{"role": "user", "content": user}])
    return _row(index, window_id, stream_id, prompt, "aggregate_keyed", None)


def _pairs_to_messages(pairs) -> List[dict]:
    out = []
    for user, assistant in pairs:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return out


def aggregate_question_demonstration() -> List[dict]:
    return _pairs_to_messages(_QUESTION_DEMOS)


def aggregate_compose_demonstration(readers: bool = True) -> List[dict]:
    return _pairs_to_messages(_COMPOSE_DEMOS if readers else _SEARCH_COMPOSE_DEMOS)


# ------------------------------------------------------------------------------------------ rows
def _row(index: int, window_id: str, stream_id: str, prompt: List[dict], composition_mode: str,
         tools_kwargs: Optional[dict]) -> dict:
    extra = {
        "index": index, "window_id": window_id, "stream_id": stream_id, "qtype": "multi_hop",
        "composition_mode": composition_mode, "required_evidence_ids": [],
    }
    if tools_kwargs:
        extra.update({"need_tools_kwargs": True, "tools_kwargs": tools_kwargs})
    return {
        "data_source": "memsp_proposer",
        "prompt": prompt,
        "ability": "question-proposing",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
        "extra_info": extra,
    }


def store_tools_kwargs(episode_id: str, hidden_entry_ids: Sequence[str] = ()) -> Optional[dict]:
    """The search-tool binding every search-proposer row carries (search_proposer.build_search_proposer_row): the
    exam's raw store, the proposer's recall budget, the shown session hidden. The list prompts never mention a
    search (the environment runs it), as the session-only kinds' rows keep the tool without mentioning it; the row
    layout stays uniform within one proposer batch. None without a store (offline benches)."""
    if not episode_id:
        return None
    return {"search": {"create_kwargs": {
        "episode_id": episode_id, "bound_qtype": "multi_hop", "multihop_proposer_search": True,
        "hidden_entry_ids": list(hidden_entry_ids),
    }}}


def build_aggregate_question_row(
    *, window_id: str, stream_id: str, index: int, focus_text: str, focus_header: str,
    focus_window: Tuple[int, int] | None = None, version: int = 1, episode_id: str = "",
    hidden_entry_ids: Sequence[str] = (),
) -> dict:
    """Stage A row: the shown session (``render_proposer_session`` text with its ``cN`` labels), the optional
    turn-window note (two slots of one exam on one session, as the order task), the reminder. The environment
    searches with the question afterwards; ``episode_id`` binds the store as for every search-proposer row."""
    user = f"{focus_header}\n{focus_text}" if focus_header else focus_text
    if focus_window is not None:
        user += "\n\n" + FOCUS_WINDOW_NOTE.format(first=int(focus_window[0]), last=int(focus_window[1]))
    user += f"\n\n{REMINDER}"
    prompt = ([{"role": "system", "content": aggregate_question_system(version)}] + aggregate_question_demonstration()
              + [{"role": "user", "content": user}])
    return _row(index, window_id, stream_id, prompt, "aggregate_question", store_tools_kwargs(episode_id, hidden_entry_ids))


def build_aggregate_compose_row(
    *, window_id: str, stream_id: str, index: int, focus_header: str, question: str, answer: str,
    cited: Sequence[Tuple[str, dict]], findings: Sequence[dict], asking_timestamp: str, readers: bool = True,
    episode_id: str = "", hidden_entry_ids: Sequence[str] = (),
) -> dict:
    """Stage B row: asking-date line, stage A's question / answer / cited turns, the findings (MXA) or the matching
    turns of the read sessions (``readers=False``, MXE), the reminder."""
    user = (f"{focus_header}\n\n{render_own_answer(question, answer, cited, asking_timestamp)}\n\n"
            f"{render_findings(findings, asking_timestamp, readers=readers)}\n\n{REMINDER}")
    prompt = ([{"role": "system", "content": aggregate_compose_system(readers)}]
              + aggregate_compose_demonstration(readers) + [{"role": "user", "content": user}])
    return _row(index, window_id, stream_id, prompt, "aggregate_compose" if readers else "search_compose",
                store_tools_kwargs(episode_id, hidden_entry_ids))


# The trained list generator (2026-10-15 port, ledger 113/114): MXE2 = stage A with the v2 task text, environment
# search, stage B shown the matching turns without session readers; gates strict + item support v2 + completeness.
LIST_TASK_VERSION = 2
LIST_COMPOSE_READERS = False


def list_slot_indices(multihop_slots: Sequence[int], share: float, rng) -> List[int]:
    """The multi-hop slots of one exam that use the list generator: ``round(share * n)`` of them, chosen by ``rng``
    (a seeded ``random.Random``); the rest keep the order task. The slot count and quota are unchanged."""
    slots = list(multihop_slots)
    n = int(round(max(0.0, min(1.0, float(share))) * len(slots)))
    return sorted(rng.sample(slots, n)) if n else []


# ------------------------------------------------------------------------------------------ environment steps
def finding_sessions(
    hits: Sequence[dict], *, shown_session: str, top_hits: int = FINDING_TOP_HITS,
    max_sessions: int = FINDING_MAX_SESSIONS,
) -> List[str]:
    """Sessions to read for one question: the sessions of the search's ``top_hits`` best hits (``hits`` in rank
    order, span dicts with ``session_id``), other than the shown session, in order of their best hit, at most
    ``max_sessions``."""
    out: List[str] = []
    for span in list(hits)[: max(0, int(top_hits))]:
        session = str(span.get("session_id"))
        if session != str(shown_session) and session not in out:
            out.append(session)
        if len(out) >= int(max_sessions):
            break
    return out


_NO_ANSWER_RE = re.compile(
    r"^(unknown|none|n/?a|no answer|not (?:mentioned|stated|specified|given|provided|known)|"
    r"(?:the )?(?:information|memory|evidence|session) (?:is )?(?:insufficient|does not))",
    re.IGNORECASE,
)


def reader_found_answer(prediction: Optional[str]) -> bool:
    """Did a session reader commit to an answer? The reader template says to answer 'Unknown' when the evidence
    is insufficient; that word (and an empty or missing answer) is the reader's 'not in this session'. This
    reads the reader's commitment, it does not judge content."""
    text = " ".join(str(prediction or "").split()).strip(" .\"'")
    return bool(text) and not _NO_ANSWER_RE.match(text)


def session_finding(predictions: Sequence[Optional[str]], min_found: int = READER_SAMPLES) -> Optional[str]:
    """The answer a session's readers agree it holds: at least ``min_found`` of the samples committed to an answer
    (the first such answer is shown), else None."""
    found = [" ".join(str(p).split()) for p in predictions if reader_found_answer(p)]
    return found[0] if len(found) >= max(1, int(min_found)) else None


def compose_contract(
    evidence_labels: Sequence[str], *, own_labels: Sequence[str], shown_labels: Sequence[str],
) -> Optional[str]:
    """Stage B's citation contract (mechanical, on ids only): ``None`` when ok, else the reason.

    Every m-id must be one of the finding turns shown to stage B (``shown_labels``), every c-id one of the shown
    session's turns (``own_labels``: stage A's label map), at least one c-id (the question is about the shown
    session) and at least one m-id (another session adds a thing: the multi-session requirement)."""
    labels = [str(x) for x in evidence_labels]
    c_ids = [x for x in labels if x.startswith("c")]
    m_ids = [x for x in labels if x.startswith("m")]
    if any(x not in set(own_labels) for x in c_ids) or len(c_ids) + len(m_ids) != len(labels):
        return "unknown_citation"
    if any(x not in set(shown_labels) for x in m_ids):
        return "unshown_citation"
    if not c_ids:
        return "not_about_shown_session"
    if not m_ids:
        return "shown_session_only"
    return None



# ------------------------------------------------------------------------------------------------------------------
# Round 3 extend call (qgen_bench_v10 run11): when the completeness judge (list_item_gate.COMPLETENESS_JUDGE_SYSTEM)
# finds a turn that tells an item the answer misses, the proposer gets one more call, on the input side: its question,
# answer and cited turns, and the turns the environment's whole-conversation search found. It may add items (citing
# them) or repeat its JSON unchanged. Nothing is written into its turn.
EXTEND_TITLE = "Other turns the search of the whole conversation found:"
AGG_EXTEND_TASK = (
    "Write the final answer to your question: every different thing that answers it for the same person, those you "
    "already listed and any a found turn adds, each once and in a few words; for 'how many', the number of different "
    "times. Add only a thing the person did or has themselves, of exactly the asked kind, that happened by the asking "
    "date and that the words of a turn tell; leave out the same thing told again, another person's, and plans. Keep "
    "your question. If no found turn adds a different thing, write your question, answer and evidence_ids again "
    "unchanged."
)
AGG_EXTEND_SYSTEM = (
    _ROLE + "\n\n"
    "You asked a question about the whole conversation and answered it from the turns you cited (ids c1, c2, ... of "
    "one session and m-ids of others). The whole conversation was then searched again with your question and answer: "
    "below are the other turns the search found, under the date of their session (ids m1, m2, ...). Many of them are "
    "about other things: check each. " + _PHOTO + "\n\n"
    "{task}\n\n" + _JSON
    + "evidence_ids keeps the ids you cited and adds the m-id of the turn that tells each thing you add. The question "
    "is read without these turns, so never mention turn ids or sessions in it; write the answer about the person in "
    "the third person."
)


def aggregate_extend_system() -> str:
    return AGG_EXTEND_SYSTEM.format(task=AGG_EXTEND_TASK)


def _extend_demo(ask, n_sessions, question, answer, cited, blocks, reading, final) -> Tuple[str, str]:
    user = (f"{proposer_context_line(n_sessions, ask)}\n\n{render_own_answer(question, answer, cited, ask)}\n\n"
            f"{render_findings(blocks, ask, readers=False, title=EXTEND_TITLE)}\n\n{REMINDER}")
    return user, reading + "\n" + json.dumps(final, ensure_ascii=False)


_X1_CITED = [("m98", _span("s6", 8, _A1_TS, "Teodor: Glad you liked the mushroom risotto, I'll write down the recipe "
                                             "for you.")),
             ("c3", _span("s9", 3, _ts("9:30 am", 6, "August", 2022),
                          "Teodor: Happy birthday again! I hope the fish stew I made you last night was worth the wait."))]
_X2_CITED = [("c2", _A2_SPANS[1]),
             ("m66", _span("s4", 12, _ts("2:40 pm", 10, "April", 2022), "Teodor: First race ever done, a 5k along the "
                                                                          "river!"))]
_EXTEND_DEMOS = (
    _extend_demo(
        _A1_ASK, 11, "What has Teodor cooked for Ilse?", "a mushroom risotto and a fish stew", _X1_CITED,
        _by_date([_B1_FINDINGS[0], _B1_FINDINGS[1], _E1_EXTRA]),
        "m61 adds a lemon tart Teodor made for Ilse. m135 and m137 are Ilse's dumplings and m120 thanks her for her "
        "soup, so they are left out.",
        {"question": "What has Teodor cooked for Ilse?", "answer": "a mushroom risotto, a fish stew and a lemon tart",
         "evidence_ids": ["m98", "c3", "m61"]},
    ),
    _extend_demo(
        _A2_ASK, 12, "How many races has Teodor run?", "two", _X2_CITED, _by_date([_B2_FINDINGS[2], _E2_EXTRA]),
        "m181 is the same 10k again, m183 is only planned, m97 is Ilse's race and m104 a training run: nothing to add.",
        {"question": "How many races has Teodor run?", "answer": "two", "evidence_ids": ["c2", "m66"]},
    ),
)


def aggregate_extend_demonstration() -> List[dict]:
    return _pairs_to_messages(_EXTEND_DEMOS)


def build_aggregate_extend_row(
    *, window_id: str, stream_id: str, index: int, focus_header: str, question: str, answer: str,
    cited: Sequence[Tuple[str, dict]], found_blocks: Sequence[dict], asking_timestamp: str,
) -> dict:
    """Extend row: asking-date line, the question / answer / cited turns (their own labels), the whole-conversation
    search's other turns (``found_blocks`` as for ``render_findings``), the reminder. No tool."""
    user = (f"{focus_header}\n\n{render_own_answer(question, answer, cited, asking_timestamp)}\n\n"
            f"{render_findings(found_blocks, asking_timestamp, readers=False, title=EXTEND_TITLE)}\n\n{REMINDER}")
    prompt = ([{"role": "system", "content": aggregate_extend_system()}] + aggregate_extend_demonstration()
              + [{"role": "user", "content": user}])
    return _row(index, window_id, stream_id, prompt, "aggregate_extend", None)
