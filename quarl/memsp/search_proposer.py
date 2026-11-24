"""Checkpoint-exam proposer that reads one session and searches the rest.

The proposer is placed at the end of session ``t`` of a conversation: every
session up to ``t`` has happened, exactly as in validation and test, where
questions are asked after the conversation. It is shown one of those
sessions and can search all of them (raw turns in a read-only store, the
same search tool the solver uses on memory). It writes one question with its
answer and the turns the answer depends on.

Whether a question is correct is decided afterwards by a reader with the same
access (the solver searching the raw conversation up to ``t``): a question
whose answer changed later in the conversation, or that has no single answer,
fails. v12-v23 assumed the reward would teach the proposer when searching is
worth it; it never searched (0 of 11,168 candidates), so RL had nothing to
reinforce. v24 (2026-10-08) makes it a role with a search tool, says that
other sessions exist and are only reachable by search, makes a search the
first step, renders the shown session like the memory writer sees it (one
dated header with its position, no per-turn dates), states the asking date,
and demonstrates the interface as earlier chat turns in the environment's
own format.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Dict, List, Sequence, Tuple


# v28 (2026-10-08): one direct instruction per kind, each written against the
# failure it produced offline (system_review/proposer_search_ab_2026-10-08.md,
# validity_yield_2026-10-08.md; validation question style read for form only).
# Single-hop: "something the session says" produced questions about the
# conversation ("What did Ellen say about her jazz classes in her first
# message?", "What photo did Debra share?") with verbatim or long golds, and
# open questions with several true answers. Validation single-hop asks for a
# fact about the person ("What did the charity race raise awareness for?").
SINGLE_HOP_TASKS = {
    # v30 (bench v3, qgen_bench_v3_2026-10-08.md, 400 slots): "S1b" -- one specific event, object or
    # decision; no traits/feelings/passions (several true answers), no photos shared in the chat.
    # +15.5 points valid [+9.5, +21.2] and +15.3 right gold over v29; open golds 12.5% -> 6.2%.
    # v35 (qgen_bench_v8 rounds 33-34, review 10-09): validation single-hop asks how a person felt or why
    # they did something at one event (16%) and for the things of one kind (lists 32%); the v30 line
    # banned them because GENERAL ones have several true answers. Tied to one event they keep validity
    # (right & accepted per slot 52.0% vs 55.0%, n.s.) and move the forms toward validation (lists 10 ->
    # 20%, feelings/reasons 2 -> 7%, 'where' 24 -> 19%, gold words 3.0 -> 3.6).
    "scope": (
        'Ask for one fact about a person that the shown session states, about one specific event, object or '
        'decision in their life: what something was, who was involved, where it happened, what the person '
        'named, bought, made, chose or decided, how they felt about it or why they did it when the turn says '
        'so, or all the things of one kind they did or got there, such as what breed of puppy Nia adopted, '
        'how Teodor felt when the crowd sang along at his first gig, or what Nia planted on her balcony in '
        'May. Do not ask about a general trait, feeling, passion, hobby, habit or reason that is not tied to '
        "one event (not \"What is Nia's passion?\", \"What does Teodor enjoy?\", \"What brings Nia peace?\", \"Why "
        'does Teodor love hiking?"): those have several true answers across the conversation. The answer is '
        'short and taken from the conversation (a name, a thing, a place, or a feeling or reason in a few '
        'words), or, for things of one kind, all of them as the session names them, and the question has '
        'exactly one right answer in the whole conversation; if something like it happened more than once, '
        'say which time you mean. Ask about the person and the fact itself, never about the conversation or a '
        "photo shared in it: not \"What did Nia say about ...\", \"What did Nia share ...\", \"What does Nia's "
        'photo show" or "What did Nia mention first". The answer comes from the shown session; search only to '
        'check that no other session changes it or gives the question a second answer. If the answer may have '
        "changed later in the conversation, ask about it as of that session's date (for example \"In March "
        '2023, where was Nia planning to go?").'
    ),
    "fact": "Ask for one fact about a person that the shown session states.",
}
# memsp.single_hop_task selects the single-hop line (the trainer sets it).
QTYPE_TASK = {
    "single_hop": SINGLE_HOP_TASKS["scope"],
    # v19: the event's own date, not the date it was mentioned on. v23:
    # anchored to the session date (validation golds read "the Sunday before 25
    # May 2023", "The week before 9 June 2023", "2022", "10 years ago"). v28:
    # the v23 line ("worked out from a time phrase ... and the session's date")
    # still invited arithmetic: offline golds such as "18 February 2023" for
    # "last Friday" said on Tuesday 21 February were wrong in most checkable
    # cases, and the new asking-date line pulled anchors to the asking date
    # ("the weekend before 18 December" for a weekend before 10 November). The
    # solver is told the same mapping (memsp_ray_trainer TIME_ANSWER_RULE).
    # v35 (qgen_bench_v8 round 34): the time may also be given and the event asked, and the answer keeps
    # the phrase's precision (month, season, year), as validation does; with the pipeline's adjudicator
    # right golds per slot are unchanged (~69%) and accepted mention-date golds fall 32 -> 10.
    # 10-13/10-16: only "when" questions (validation temporal: 87% "when", 83% date golds). 10-16 (qgen_bench_v11
    # run1, 400 slots per arm, live rendering): the last date-given demonstration ("What did Teodor do on 7 March
    # 2022?") and "For a question about when," removed; when-questions 99.4% -> 100% of accepted, date golds 97.7%
    # -> 100%, right golds per slot 77.3% -> 77.7% (hand labels 31/35 vs 32/35).
    "temporal": (
        'Ask about the time of something a person did or will do, about one turn of the shown session that '
        'itself says when: ask when it happens. That '
        "turn has a time phrase such as 'yesterday', 'last Friday', 'last week', 'two years ago' or 'next "
        "month', or a date. The question is about that turn, so cite its c-id; search results only check it "
        "and are never what you ask about. A turn that only says something happened ('I finally sold my old "
        "bike', 'we adopted a kitten') does not say when, and the date a session took place is not the date "
        'of its events, so do not ask about such a turn. Do not work out weekdays or count days: copy the '
        "time phrase and attach the date of the session it was said in (the date in that session's header, "
        "not the asking date). For a session dated Tuesday, 7 March 2023: 'last Friday' -> 'the Friday before "
        "7 March 2023'; 'last week' -> 'the week before 7 March 2023'; 'this past weekend' -> 'the weekend "
        "before 7 March 2023'; 'next month' -> 'April 2023'; 'last month' -> 'February 2023'; 'two years ago' "
        "-> '2021'; 'yesterday' -> '6 March 2023'; 'today' -> '7 March 2023'; an explicit date stays as said. "
        "The answer keeps the time phrase's own precision (a month for 'last "
        "month', a year for 'last year', a season for 'last summer') and always names a day, week, month, "
        "season or year, never a bare 'last year' or 'two years ago'. The event must happen once in the "
        'conversation (search to check), and the question asks when it happened, not when it was mentioned.'
    ),
    # v28: v24's line ("what they later did with something mentioned earlier,
    # who or what both are about ...") produced invented links ("What did Daniel
    # do after planning a trip to Japan?"), questions about the conversation
    # ("What did Michelle share in a later session?", "how did Jennifer
    # respond?"), two questions joined, and long golds (82 of 103 failures were
    # list or two-part golds). Validation multi-hop asks about a person's life
    # with the answer spread over sessions, in short items.
    # v29 (bench v2, system_review/qgen_bench_v2_2026-10-08.md, 400 slots): the list form
    # ("everything of one specific kind") gave incomplete golds (191/305 gated); one fact that
    # needs two sessions ("MH1") gave +18.3 points valid per slot [+12.2, +24.5] at gate V and
    # right golds 89% of accepted. Lists (37% of validation multi-hop) are not asked for now.
    # v35 (qgen_bench_v8 rounds 23-31, 400 slots per arm, readers per cited session on every
    # contract-ok candidate): the 8B proposer cannot judge whether its own question needs more than
    # one session. Bridges ("who gave Nia the guitar", v34) were real & right in ~1% of slots (the
    # session giving the detail restates the topic); lists, an open "any connection" task, retrieved
    # matching turns and composition of verified facts stayed at 0.5-1.5% (decorative citations,
    # unconnected facts joined by 'and'). A form whose structure carries the need works: which of a
    # person's events, each dated in a different session, came first: 16.0% real & right per slot
    # (round 26), 19.0% with the second demonstration below (round 30; cite-only-the-shown-session
    # 105 -> 83, shown-session-answers 82 -> 60), the blind gold check undercounting dated golds.
    "multi_hop": (
        "Ask which of two or more events in one person's life came first, where the events are told in "
        "different sessions: one event from the shown session and one or more events of the same person "
        "from other sessions that you find by searching (a trip, a purchase, a new job, a move, a milestone "
        "of a project, something that happened to them). Events that are all told in the shown session do "
        "not need another session, so search for an event of another session. Name each event the way the "
        "turns tell it, without its date, so the question does not give the answer away. Use only events "
        "that happened (not plans or wishes), each with a time you can tell from its session's date and its "
        "time phrase ('last Friday', 'last summer'). Work out the order from those times. The answer is the "
        "event that came first, said as in the question. Ask about the people and their lives, never about "
        "the conversation (not \"her earlier mention of the cake\"). Cite the shown session's turn and the "
        "m-id of every other event. If no event of that person in another session has a time you can tell, "
        "end with {\"question\": \"\", \"answer\": \"\", \"evidence_ids\": []}."
    ),
}

# v24: the proposer is a role WITH a search tool, told what it cannot see, and
# searches first. The older multi-hop proposer ("... with access to a search tool
# ... Search first", a task that needs other sessions, a reminder in the user
# message) searched 95% of the time; the search proposer v12-v23 ("You can search
# ...", "Reply with one JSON object and nothing else", the example inside the
# system message, never saying other sessions exist) searched in 0 of 11,168
# candidates. A search inside a CLOSED think block is not executed; one written
# before ``</think>`` is (quarl.memsp.scoring.mask_native_thinking).
# v28: the search protocol is the model's own tool call. The chat template adds
# Qwen's tool block ("return ... within <tool_call></tool_call>") because the
# search tool is registered, and offline 139 of 154 proposer searches used it
# against 9 with the <search> tag the instructions showed; both are dispatched
# (sglang_rollout.QuarkSearchDetector). Instructions and demonstrations now use
# one syntax: the tool call.
# v31 (2026-10-09, qgen_bench_v8 rounds 8-11, every prompt rendered by the trainer's own
# QuarkChatTemplate qwen3_think): that renderer ignores `tools`, so the live prompt has no Qwen
# tool block and <tool_call> was defined only by the demonstration; 46-72% of live proposer
# outputs were a bare JSON call without the opening tag (unparseable: no search, no question).
# <search>query</search> is the renderer's own syntax (the gate reader uses it). The search comes
# after one short think and each result is followed by a plain-text sentence about what it shows
# (searches after </think> were otherwise never read: 1.5-5.5% of slots). Right golds per slot:
# single-hop 30% -> 59%, temporal golds right 32% -> 73% (with the demonstrations below).
# v32: the photo sentence + a caption in the demonstrations (47% of cited turns carry an automatic
# caption; 15-17% of single-hop proposals asked what a picture shows) halved photo questions
# (16.8% -> 8.2%); the temporal demonstration teaches choosing a turn that says when (right golds
# 69% -> 74% per slot, session-date golds 7.8% -> 5.0%) (qgen_bench_v8 run13/run14).
SEARCH_PROPOSER_SYSTEM = """You are a question proposer with a search tool over a long conversation between two people, held in many sessions on different dates. You write one question about the people in it; it will be answered later by someone who only has a memory of the conversation.

You are shown one session. The other sessions exist, but you cannot see them; you can only search them. A later session may have changed an answer, and other sessions may add to it or give a question a different answer, so after a short think, search before you choose the question: {search_target} The result comes back as <information>...</information>: matching turns of the whole conversation, each with an id (m1, m2, ...), the words said and when that session took place. After each result, say in a sentence what it shows; it may change the question or call for another search. You can search up to three times. Then write the question. A line '[shared photo: ...]' in a turn is an automatic description of a picture someone shared, not something they said; do not ask about what a picture shows.

{task}

End with one JSON object:
{{"question": "...", "answer": "...", "evidence_ids": ["..."]}}
evidence_ids lists every turn the answer depends on: c-ids of the shown session and m-ids from your search results.{answer_note}"""

# Sent after the shown session, closest to generation (the older proposer's
# search rate fell from 80% to 3% when its only search instruction sat in the
# system message, and came back with this reminder in the user message).
# v33: the syntax is described in words; a placeholder inside the tag ("<search>query</search>") was
# echoed back as the query in 2-8% of searches (24% when the model searched more; run15-run18).
SEARCH_FIRST_REMINDER = (
    "Reminder: after a short think, search by writing the words to search for between <search> and </search>; "
    "after each result, say what it shows, then write the JSON."
)

# Every kind is shown one session now (v24); multi-hop finds the other part by
# searching, as validation's multi-hop questions span 2-4 sessions.
QTYPE_SHOWN = {"single_hop": "one", "temporal": "one", "multi_hop": "one"}


# v35 (user 10-09: "search with the real thing that can bind stuff"; qgen_bench_v8 round 33): single-hop
# and temporal search with the person's name and the specific thing in the turns' own words. Single-hop then
# searches in 62% of slots (24% before) at the same validity. Multi-hop keeps the general target: its task looks
# for ANOTHER event of the person, and searching for the same thing found restatements (order questions real &
# right 17.8% -> 13.5%).
GENERAL_SEARCH_TARGET = (
    "write the words to search for between <search> and </search>: the person and the thing you want to ask about."
)
BOUND_SEARCH_TARGET = (
    "write the words to search for between <search> and </search>: the person's name and the specific "
    "thing you want to ask about, in the words the turns use for it (its name or the turn's distinctive "
    'words: Pip, the sewing machine, the half marathon in Lisbon), because that is how other sessions '
    "mention the same thing. General words ('trip', 'news', 'event'), a whole question or one common word "
    'find unrelated turns.'
)
BOUND_SEARCH_REMINDER = (
    "Reminder: after a short think, search by writing between <search> and </search> the person's name "
    "and the specific thing in the turns' own words; after each result, say what it shows, then write the "
    'JSON.'
)
SEARCH_TARGET = {"single_hop": BOUND_SEARCH_TARGET, "temporal": BOUND_SEARCH_TARGET,
                 "multi_hop": GENERAL_SEARCH_TARGET}
# v35 (round 34): turn ids leaked into 2% of questions ("the painting Ellen mentioned in turn c26") and 2-4%
# of golds were first person ("my aunt"); 3 -> 0 and 4 -> 1 of accepted single-hop with this note.
ANSWER_NOTE = (
    " The question is read without the session, so never mention turn ids (c1, m5) or 'this session' in "
    "it; write the answer about the person in the third person ('her aunt', not 'my aunt')."
)
ANSWER_NOTES = {"single_hop": ANSWER_NOTE, "temporal": ANSWER_NOTE, "multi_hop": ""}


# v36 (user 10-09: "why do single-hop and temporal need to search? let them focus on their own session";
# qgen_bench_v8 round 38, arm NS vs F35 on the same 400 slots per kind): their search was a check against the rest
# of the conversation, not context, and it changed the single-hop question ~1% of the time; the gate's readers do
# that check. Without it: single-hop right & accepted 54.0% vs 52.0% with fewer accepted wrong golds (14 vs 26),
# temporal calendar-right 60.8% vs 60.5% (with the adjudicator), and 38-47% fewer tokens per slot (no result blocks,
# shorter prompt). The rows keep the search tool (row layout unchanged); the prompt never mentions it and the model
# did not search. Multi-hop keeps its search.
SESSION_ONLY_QTYPES = ("single_hop", "temporal")
SESSION_PROPOSER_SYSTEM = (
    SEARCH_PROPOSER_SYSTEM.split("\n\n", 1)[0]
    + "\n\nYou are shown one session of the conversation. Ask about what this session says; the question is checked "
    "later against the whole conversation. A line '[shared photo: ...]' in a turn is an automatic description of a "
    "picture someone shared, not something they said; do not ask about what a picture shows.\n\n{task}\n\n"
    "End with one JSON object:\n{{\"question\": \"...\", \"answer\": \"...\", \"evidence_ids\": [\"...\"]}}\n"
    "evidence_ids lists the c-ids of the turns the answer depends on.{answer_note}"
)
SESSION_REMINDER = "Reminder: after a short think, write the JSON."
_SESSION_TASK_EDITS = (
    ("The answer comes from the shown session; search only to check that no other session changes it or gives the "
     "question a second answer.", "The answer comes from the shown session."),
    ("The question is about that turn, so cite its c-id; search results only check it and are never what you ask "
     "about.", "The question is about that turn, so cite its c-id."),
    ("The event must happen once in the conversation (search to check), and",
     "The event must happen once in the conversation, and"),
)
# The worked examples without their search: the reading is done from the session alone.
_SESSION_READINGS = {
    "Who did Ilse and Teodor build the treehouse for?": "c1 says they finished the treehouse for her nephew Bram.",
    "How did Teodor feel when the crowd sang along at his first gig at the Blue Fox?":
        "c1 tells how he felt when the crowd sang along at his first gig.",
    "What did Ilse plant on her balcony in May 2022?": "c1 names everything she planted on the balcony that Saturday.",
    "When did Teodor run his first half marathon?":
        "c1 does not say when he sold the bike, so it cannot be asked about; c3 says 'last Friday', said on 3 August "
        "2022: the Friday before 3 August 2022.",
    "When did Ilse learn to sail?": "c1 says 'last summer', said in August 2022, so she learned in the summer of 2021.",
    "When did Teodor pass his driving test?": "c1 says 'yesterday', said on 8 March 2022, so he passed the test on 7 March 2022.",
}


def session_task(qtype: str) -> str:
    """The task line of a session-only kind: its search clauses removed."""
    task = QTYPE_TASK[qtype]
    for old, new in _SESSION_TASK_EDITS:
        task = task.replace(old, new)
    assert "search" not in task, task
    return task


def _session_demos(qtype: str) -> List[Tuple[str, str]]:
    pairs = []
    for user, assistant in _DEMOS[qtype]:
        question_json = assistant[assistant.index('{"question"'):].strip()
        question = json.loads(question_json)["question"]
        pairs.append((user[: user.rindex("Reminder:")] + SESSION_REMINDER,
                      _SESSION_READINGS[question] + "\n" + question_json))
    return pairs


def search_reminder(qtype: str) -> str:
    """The reminder closing the request (and each demonstration request) of one kind."""
    if qtype in SESSION_ONLY_QTYPES:
        return SESSION_REMINDER
    return BOUND_SEARCH_REMINDER if SEARCH_TARGET[qtype] is BOUND_SEARCH_TARGET else SEARCH_FIRST_REMINDER


def proposer_system(qtype: str) -> str:
    """The proposer instructions for one kind of question."""
    if qtype in SESSION_ONLY_QTYPES:
        return SESSION_PROPOSER_SYSTEM.format(task=session_task(qtype), answer_note=ANSWER_NOTES[qtype])
    return SEARCH_PROPOSER_SYSTEM.format(task=QTYPE_TASK[qtype], search_target=SEARCH_TARGET[qtype],
                                         answer_note=ANSWER_NOTES[qtype])


def proposer_context_line(n_sessions: int, latest_timestamp: str) -> str:
    """First line of the user message: the asking date and how long the conversation is."""
    return (
        f"Asking date: {session_day(latest_timestamp)} (the end of the latest session; "
        f"the conversation has {int(n_sessions)} sessions so far)."
    )


def _session_date(timestamp: str):
    """``datetime.date`` of a LoCoMo timestamp such as "1:36 pm on 5 July, 2021", or None."""
    import datetime as _dt
    import re as _re

    match = _re.search(r"(\d{1,2}) (\w+),? (\d{4})", str(timestamp or ""))
    if not match:
        return None
    try:
        return _dt.datetime.strptime(" ".join(match.groups()), "%d %B %Y").date()
    except ValueError:
        return None


# Time phrases that count from the day they are said or read. The proposer copies them from a turn
# ("What did Joan buy yesterday?"); the question is asked at the end of the latest session.
_RELATIVE_TIME_RE = None
_RELATIVE_TIME_NO_ASKING_RE = None
_NAMES_A_DATE_RE = None
# 2026-11-04 (qgen_pipeline_audit_20261104 Q4; memsp.multi_session.qgen_unified): words that, in a question, refer
# to the asking date itself, which every proposer prompt states. Under qgen_unified they are not unpinned: a question
# such as "Where does Joan currently work?" asks for the latest answer on the stated asking date.
ASKING_DATE_WORDS = ("currently", "right now", "these days")


_TURN_LABEL_RE = re.compile(r"\b[cm][1-9]\d*\b")


def mentions_turn_label(question: str) -> bool:
    """True when a question names a turn or store id ("... as described in turn c20?").

    2026-11-17 format contract (memsp.multi_session.question_turn_id_contract). The prompt already forbids it
    (v35); nothing enforced it. Control run: 6% of single-hop questions at step 1, 20% at step 10 named a turn id,
    87% of them were accepted, and the solver cannot answer them from memory (all-wrong 62% vs 43%).
    """
    return bool(_TURN_LABEL_RE.search(str(question or "")))


_TIME_QUESTION_RE = re.compile(
    r"\b(?:when|how long|how often|how soon|how recently|how old|since when|until when|what time|what date|what day|"
    r"what month|what year|what season|which date|which day|which month|which year|which season|"
    r"how many (?:days|weeks|months|years|hours|minutes|times a)|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|(?:19|20)\d\d)\b",
    re.I,
)


def is_time_question(question: str) -> bool:
    """True when a question asks for a time ("When did ...", "How long has ...") or is anchored on a stated date
    ("Which hobby did Soren take up in May 2023?" -- 8 of the 70 temporal validation questions have this form).

    2026-11-19 format contract (memsp.multi_session.temporal_time_question_contract). Nothing made a temporal
    slot hold a time question: 41-51% of r9's accepted temporal questions at steps 20-23 and 62% of the budget-0.40
    rerun's at step 5 asked "Where does Soren prefer to watch sunsets?"-type questions, and they earned more
    proposer reward than the time questions of the same step (0.44-0.64 vs 0.31-0.46).
    """
    return bool(_TIME_QUESTION_RE.search(str(question or "")))


def unpinned_relative_time(
    question: str, asked_on: str, cited_timestamps: Sequence[str], *,
    asking_date_words: bool = True, require_earlier_session: bool = True,
) -> str:
    """The time phrase that makes ``question`` wrong at its asking date, or ''.

    2026-10-10 (format contract, user's choice): single-hop questions about an
    older session copied the speaker's "yesterday" / "last Saturday" /
    "recently" in 14-16% of slots while every question is asked at the end of
    the latest session, so the phrase points to the wrong time; no prompt
    fixed it (bench rounds 41-46) and no 8B judge saw it. A phrase is
    unpinned when the question names no date (LoCoMo pins the same way: "last
    weekend before April 10, 2023"), and it matters only when a cited turn was
    said before the asking date.

    ``asking_date_words=False`` (2026-11-04, qgen_unified): ``ASKING_DATE_WORDS`` are left out of the
    phrase list; every other phrase is unchanged.
    """
    import re as _re

    global _RELATIVE_TIME_RE, _RELATIVE_TIME_NO_ASKING_RE, _NAMES_A_DATE_RE
    if _RELATIVE_TIME_RE is None:
        unit = r"(?:week|weekend|night|morning|evening|afternoon|month|year|spring|summer|autumn|fall|winter|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
        tail = (
            rf"|(?:last|this|next|past|this past) {unit}"
            r"|(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|a few|a couple of|several|\d+) "
            r"(?:days?|weeks?|months?|years?) ago)\b"
        )
        _RELATIVE_TIME_RE = _re.compile(
            r"\b(?:yesterday|today|tonight|tomorrow|the other day|recently|lately|currently|right now|these days"
            + tail,
            _re.IGNORECASE,
        )
        _RELATIVE_TIME_NO_ASKING_RE = _re.compile(
            r"\b(?:yesterday|today|tonight|tomorrow|the other day|recently|lately" + tail,
            _re.IGNORECASE,
        )
        _NAMES_A_DATE_RE = _re.compile(
            r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
            r"|\b(?:19|20)\d\d\b",
            _re.IGNORECASE,
        )
    pattern = _RELATIVE_TIME_RE if asking_date_words else _RELATIVE_TIME_NO_ASKING_RE
    match = pattern.search(str(question or ""))
    if not match or _NAMES_A_DATE_RE.search(str(question or "")):
        return ""
    if require_earlier_session:
        asked = _session_date(asked_on)
        said = [_session_date(ts) for ts in cited_timestamps or []]
        if asked is None or not any(day is not None and day < asked for day in said):
            return ""
    return match.group(0)


_VAGUE_TIME_ANSWER_RE = None


def vague_time_answer(answer: str) -> str:
    """The words that make a temporal ``answer`` no time at all, or ''.

    2026-11-20 (r14 step 26): with relative phrases excluded, 22 of 279 accepted temporal answers still had no
    year; 16 named no time ("soon", "the future", "in the future", "once the album is completed", "when they
    perform it live", "not specified in the conversation") and were the best-paid kind for the proposer (0.44 vs
    0.30 for dated answers) while the solver solved 0.35 of them. An answer that holds a digit, a month or a
    weekday is never vague ("the 10th and 17th of August", "when he was 16 years old").
    """
    import re as _re

    global _VAGUE_TIME_ANSWER_RE
    if _VAGUE_TIME_ANSWER_RE is None:
        _VAGUE_TIME_ANSWER_RE = _re.compile(
            r"\b(?:soon|(?:in )?the (?:near )?future|eventually|some ?day|some ?time|later|"
            r"not (?:yet )?(?:specified|decided|stated|mentioned|known|given)|unknown|unspecified|"
            r"a (?:long|short) (?:time|while)|a while)\b"
            r"|^\s*(?:when|once|as soon as|after|before|whenever)\b",
            _re.IGNORECASE,
        )
        unpinned_relative_time("", "", [])  # builds _NAMES_A_DATE_RE
    text = str(answer or "")
    if _re.search(r"\d", text) or _NAMES_A_DATE_RE.search(text) or _re.search(
        r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", text, _re.IGNORECASE
    ):
        return ""
    match = _VAGUE_TIME_ANSWER_RE.search(text)
    return match.group(0).strip() if match else ""


def session_day(timestamp: str) -> str:
    """"1:36 pm on 5 July, 2021" -> "Monday, 5 July 2021" (the raw text when unparsable)."""
    day = _session_date(timestamp)
    return f"{day.strftime('%A')}, {day.day} {day.strftime('%B %Y')}" if day else str(timestamp or "unknown date")


def asking_gap(timestamp: str, asking_timestamp: str | None, *, latest: bool = False) -> str:
    """The session header's distance to the asking date (2026-10-10): "; 76 days before the
    asking date", or "; the latest session" when the session is the latest one (``latest``,
    or dated on or after the asking date); '' when no asking date is given or a date is
    unparsable. Shared by the shown-session header and the seeded multi-hop fact headers."""
    if asking_timestamp is None:
        return ""
    day, asked = _session_date(timestamp), _session_date(asking_timestamp or "")
    if latest or (day and asked and asked <= day):
        return "; the latest session"
    if day and asked:
        days = (asked - day).days
        return f"; {days} day{'s' if days != 1 else ''} before the asking date"
    return ""


def render_proposer_session(
    spans: Sequence[dict],
    *,
    position: int,
    n_sessions: int,
    timestamp: str,
    previous_timestamp: str | None = None,
    asking_timestamp: str | None = None,
) -> Tuple[str, Dict[str, str]]:
    """Render the shown session like the memory writer sees sessions (v24).

    One header with the session's weekday and date and the gap since the
    previous session; turns as ``[cN] Speaker: text`` with no per-turn date
    (v12-v23 repeated "[cN | 12:06 am on 17 August, 2022]" on every turn).
    ``position`` is 1-based; it decides only whether a gap is shown (v27: no
    session numbers in the text).
    2026-10-10: with ``asking_timestamp`` the header also says how long before
    the asking date the session was ("; 76 days before the asking date", or
    "; the latest session"): the question is written from this session but
    asked at the end of the latest one, and the proposer could not see the gap
    (single-hop copied "yesterday" of older sessions into 14% of questions).
    Returns the text and the ``cN -> span_id`` map used to resolve citations.
    """
    gap = ""
    day, before = _session_date(timestamp), _session_date(previous_timestamp or "")
    if position > 1 and day and before:
        days = (day - before).days
        gap = f"; {days} day{'s' if days != 1 else ''} after the previous session"
    gap += asking_gap(timestamp, asking_timestamp, latest=position >= n_sessions)
    # v27: no session numbers. "Session k of N" leaked into 7% of offline
    # questions ("as of the end of session 3"); the date and gap stay.
    lines = [f"[Session of {session_day(timestamp)}{gap}]"]
    label_map = {}
    for index, span in enumerate(spans, 1):
        label = f"c{index}"
        label_map[label] = str(span["span_id"])
        lines.append(f"[{label}] {span.get('text', '')}")
    return "\n".join(lines), label_map


# One demonstration per kind, given as earlier chat turns in exactly the format
# the environment produces (session header, c-ids, the search, the real search
# result JSON with LoCoMo-style dates), so it reads as what this role does rather
# than as the user's content. Invented people only.
# v31: no think block in the demonstration. The trainer's renderer shows an earlier
# assistant turn's think verbatim (Qwen's own template strips it); a one-line scripted
# think there made the model copy a trivial think and then empty it (empty thinks
# 32/98/55% single/temporal/multi; temporal golds right 33% after an empty think, 85%
# after a real one). Without it the model thinks on its own (0% empty thinks).
def _search_call(query: str) -> str:
    """One search in the trainer's own syntax (the renderer's search tag; the rollout dispatches it)."""
    return "<search>" + query + "</search>"


def _information(
    entries: List[dict], query: str, remaining: int = 2, *, omitted: Sequence[str] = (), history: bool = True,
) -> str:
    """A search result exactly as the rollout inserts it after the call
    (quarl.utils.chat_template "qwen3_think": "\\n<information>\\n" + tool JSON +
    "</information>\\n\\n", then the model continues in plain text).

    ``omitted`` adds the tool's ``previously_returned_ids_omitted`` key (a second
    search whose ranking repeats entries of the first). ``history=False`` writes
    the raw-store rows as quarl/tool/memory_tool.py returns them since
    2026-10-13 (id, fact, recorded_at; no ``history`` list); the seeded
    multi-hop demonstrations use it, the older demonstrations keep their bytes.
    """
    payload = {
        "result": [dict(entry, history=[]) if history else dict(entry) for entry in entries],
        "search_calls_remaining": remaining,
        "queries_executed": [query],
    }
    if omitted:
        payload["previously_returned_ids_omitted"] = list(omitted)
    return "\n<information>\n" + json.dumps(payload, ensure_ascii=False) + "</information>\n\n"


_ASKING = (
    "Asking date: Friday, 16 September 2022 (the end of the latest session; "
    "the conversation has 9 sessions so far).\n"
)

_DEMOS = {
    # single-hop: the answer comes from the shown session; the search checks it. v35 (round 34): a search
    # with the real thing, and two more exchanges: a feeling tied to one event, all the things of one kind.
    "single_hop": (
        (
            _ASKING
            + "[Session of Saturday, 2 July 2022; 11 days after the previous session; 76 days before the asking date]\n"
            "[c1] Ilse: Teodor and I finally finished the treehouse for my nephew Bram! "
            "[shared photo: a photography of a wooden house in a tree with a rope ladder]\n"
            "[c2] Teodor: It took a while, but he loves it.\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Ilse treehouse nephew Bram")
            + _information([
                {"id": "m12", "fact": "Ilse: We started building a treehouse for my nephew today.",
                 "recorded_at": ["10:15 am on 14 May, 2022"]},
                {"id": "m40", "fact": "Teodor: The storm last night bent two branches near the house.",
                 "recorded_at": ["7:02 pm on 21 June, 2022"]},
            ], "Ilse treehouse nephew Bram")
            + "No other session gives a different answer.\n"
            '{"question": "Who did Ilse and Teodor build the treehouse for?", '
            '"answer": "Ilse\'s nephew Bram", "evidence_ids": ["c1"]}',
        ),
        (
            "Asking date: Saturday, 9 July 2022 (the end of the latest session; the conversation has 8 sessions "
            "so far).\n"
            "[Session of Saturday, 9 July 2022; 12 days after the previous session; the latest session]\n"
            "[c1] Teodor: My first gig at the Blue Fox was last night. I was so nervous, but when the crowd sang "
            "along I felt on top of the world!\n"
            "[c2] Ilse: That's amazing, I wish I'd been there.\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Teodor gig Blue Fox")
            + _information([
                {"id": "m40", "fact": "Teodor: Booked my first gig at the Blue Fox for July!",
                 "recorded_at": ["5:20 pm on 14 June, 2022"]},
            ], "Teodor gig Blue Fox")
            + "m40 only says he booked the gig; no other session tells how it went, so this session's answer stands.\n"
            '{"question": "How did Teodor feel when the crowd sang along at his first gig at the Blue Fox?", '
            '"answer": "on top of the world", "evidence_ids": ["c1"]}',
        ),
        (
            "Asking date: Thursday, 12 May 2022 (the end of the latest session; the conversation has 6 sessions "
            "so far).\n"
            "[Session of Thursday, 12 May 2022; 9 days after the previous session; the latest session]\n"
            "[c1] Ilse: Spent Saturday on the balcony: I planted tomatoes, basil and a little lemon tree. "
            "[shared photo: a photography of pots with small plants on a balcony]\n"
            "[c2] Teodor: You'll have your own pizza garden.\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Ilse balcony plants")
            + _information([
                {"id": "m51", "fact": "Ilse: The basil on my balcony is huge now!",
                 "recorded_at": ["7:40 pm on 2 June, 2022"]},
            ], "Ilse balcony plants")
            + "m51 is a later turn about the same basil and adds no other plant, so the list from this session is "
            "complete.\n"
            '{"question": "What did Ilse plant on her balcony in May 2022?", '
            '"answer": "tomatoes, basil and a little lemon tree", "evidence_ids": ["c1"]}',
        ),
    ),
    # temporal: the time phrase copied and anchored to the session's own date. v32: the first event of
    # the session does not say when, and the reading line says so before asking about the turn that does
    # (gate-accepted temporal golds were often the session date of a turn that never says when). v35
    # (round 34): a season phrase keeps its precision. 10-16: every example asks when (the third one asked "What did
    # Teodor do on 7 March 2022?"; now the same session asks when, with a day gold as validation writes it).
    "temporal": (
        (
            _ASKING
            + "[Session of Wednesday, 3 August 2022; 8 days after the previous session; 44 days before the asking date]\n"
            "[c1] Teodor: I finally sold my old bike!\n"
            "[c2] Ilse: Good riddance, it was always breaking. Anything else new?\n"
            "[c3] Teodor: Last Friday I ran my first half marathon! "
            "[shared photo: a photography of a man running on a road with a number on his shirt]\n"
            "[c4] Ilse: Congratulations, that's huge!\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Teodor half marathon")
            + _information([
                {"id": "m31", "fact": "Teodor: I'm training for a half marathon at the end of July.",
                 "recorded_at": ["4:30 pm on 30 June, 2022"]},
            ], "Teodor half marathon")
            + "c1 does not say when he sold the bike, so it cannot be asked about; c3 says 'last Friday', said on "
            "3 August 2022, and the earlier session only mentions training, so he ran it once: the Friday before "
            "3 August 2022.\n"
            '{"question": "When did Teodor run his first half marathon?", '
            '"answer": "the Friday before 3 August 2022", "evidence_ids": ["c3"]}',
        ),
        (
            "Asking date: Monday, 15 August 2022 (the end of the latest session; the conversation has 9 sessions "
            "so far).\n"
            "[Session of Monday, 15 August 2022; 6 days after the previous session; the latest session]\n"
            "[c1] Ilse: Last summer I finally learned to sail on the lake.\n"
            "[c2] Teodor: Did you capsize? [shared photo: a photography of a small sailboat on a lake]\n"
            "[c3] Ilse: Twice!\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Ilse sailing lake")
            + _information([
                {"id": "m27", "fact": "Ilse: The lake is too cold to swim before June.",
                 "recorded_at": ["6:30 pm on 3 May, 2022"]},
            ], "Ilse sailing lake")
            + "m27 is about swimming, not sailing; c1 says 'last summer', said in August 2022, so she learned in the "
            "summer of 2021.\n"
            '{"question": "When did Ilse learn to sail?", "answer": "the summer of 2021", "evidence_ids": ["c1"]}',
        ),
        (
            "Asking date: Tuesday, 8 March 2022 (the end of the latest session; the conversation has 4 sessions "
            "so far).\n"
            "[Session of Tuesday, 8 March 2022; 13 days after the previous session; the latest session]\n"
            "[c1] Teodor: Yesterday I passed my driving test, first try!\n"
            "[c2] Ilse: Congratulations! Road trip soon?\n\n" + BOUND_SEARCH_REMINDER,
            _search_call("Teodor driving test")
            + _information([
                {"id": "m11", "fact": "Teodor: Driving lessons are going slowly.",
                 "recorded_at": ["8:15 pm on 23 February, 2022"]},
            ], "Teodor driving test")
            + "m11 only says he was taking lessons; c1 says 'yesterday', said on 8 March 2022, so he passed the test "
            "on 7 March 2022.\n"
            '{"question": "When did Teodor pass his driving test?", "answer": "7 March 2022", "evidence_ids": ["c1"]}',
        ),
    ),
    # multi-hop (v35): two exchanges. The order of two events, each dated in its own session; then a
    # session that tells two events, where the reading line takes one of them and an event of another
    # session (a wish is left out).
    "multi_hop": (
        (
            "Asking date: Wednesday, 3 August 2022 (the end of the latest session; the conversation has 7 "
            "sessions so far).\n"
            "[Session of Wednesday, 3 August 2022; 8 days after the previous session; the latest session]\n"
            "[c1] Teodor: Last Friday I ran my first half marathon!\n"
            "[c2] Ilse: Congratulations, that's huge! Were your legs okay after?\n"
            "[c3] Teodor: Sore for two days, but worth it.\n\n" + SEARCH_FIRST_REMINDER,
            _search_call("Teodor trip travel")
            + _information([
                {"id": "m18", "fact": "Teodor: Just back from two weeks in Japan, the trains are amazing!",
                 "recorded_at": ["7:50 pm on 12 May, 2022"]},
            ], "Teodor trip travel")
            + "He came back from Japan in May (m18); the half marathon was the Friday before this August "
            "session, so the trip came first. This session does not mention Japan and m18 does not mention "
            "the race, so the question needs both.\n"
            '{"question": "Which came first, Teodor\'s trip to Japan or his first half marathon?", '
            '"answer": "his trip to Japan", "evidence_ids": ["c1", "m18"]}',
        ),
        (
            "Asking date: Thursday, 18 August 2022 (the end of the latest session; the conversation has 9 "
            "sessions so far).\n"
            "[Session of Thursday, 18 August 2022; 15 days after the previous session; the latest session]\n"
            "[c1] Ilse: We brought our puppy home yesterday, meet Pip! "
            "[shared photo: a photography of a small brown dog on a blanket]\n"
            "[c2] Teodor: He's adorable! Did you finally sell the old bike?\n"
            "[c3] Ilse: Yes, last week, to a student.\n\n" + SEARCH_FIRST_REMINDER,
            _search_call("Ilse trip travel")
            + _information([
                {"id": "m15", "fact": "Ilse: Back from the climbing trip in the Alps, what a week!",
                 "recorded_at": ["8:30 pm on 19 June, 2022"]},
                {"id": "m22", "fact": "Ilse: Next year I want to see Iceland.", "recorded_at": ["6:10 pm on 2 July, 2022"]},
            ], "Ilse trip travel")
            + "The puppy and the bike are both told in this session, so I take the puppy and an event of "
            "another session: the Alps trip ended just before 19 June (m15); Iceland is only a wish (m22). The "
            "puppy came home the day before this August session, so the Alps trip came first.\n"
            '{"question": "Which came first, Ilse\'s climbing trip in the Alps or bringing her puppy Pip home?", '
            '"answer": "her climbing trip in the Alps", "evidence_ids": ["c1", "m15"]}',
        ),
    ),
}


def proposer_demonstration(qtype: str) -> List[dict]:
    """The demonstration turns (user, assistant, ...) placed before the real request: one exchange,
    or several for a kind whose demonstration is a tuple of (user, assistant) pairs (v35 multi-hop)."""
    demo = _session_demos(qtype) if qtype in SESSION_ONLY_QTYPES else _DEMOS[qtype]
    pairs = demo if isinstance(demo[0], tuple) else (demo,)
    out = []
    for user, assistant in pairs:
        if QGEN_FIXES_20261117 and qtype == "multi_hop":
            # both demonstrations searched "<name> trip travel" and 62 of 78 live searches copied it
            # (fresh-run step 1); the second one now searches in other words
            assistant = assistant.replace("Ilse trip travel", "Ilse new pet adopted moved")
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return out


# 2026-11-17 (memsp.multi_session.order_dated_candidates): dated turns of other sessions handed to an order slot.
# Step 1 of the fixed runs: 42 of 120 order slots still wrote no search and cited invented m-ids, and of the
# searched results only ~7% carried a time phrase, so most "other events" had no time the model could tell. The
# environment picks turns of OTHER sessions that say when (a date or a relative time phrase; an existing lexical
# test, used only to choose what to show, never to score) and lists them like a search result; their ids count as
# seen, so citing one is allowed without a search. The model still chooses the events and may search for more.
ORDER_CANDIDATES_NOTE = (
    "Turns of other sessions that say when something happened, found for you (id, the words said, when that "
    "session took place). If one of them is an event of the same person as your event of the shown session, you "
    "can use it as the other event and cite its id; you can still search for others."
)
_SAYS_WHEN_RE = None


def says_when(text: str) -> bool:
    """Does a turn carry a date or a relative time phrase (its shared-photo caption left out)?"""
    import re as _re

    global _SAYS_WHEN_RE
    if _SAYS_WHEN_RE is None:
        unit = (r"(?:week|weekend|night|month|year|summer|winter|spring|fall|autumn|monday|tuesday|wednesday|"
                r"thursday|friday|saturday|sunday)")
        _SAYS_WHEN_RE = _re.compile(
            r"\b(?:yesterday|the other day|"
            rf"(?:last|this past|next) {unit}"
            r"|(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|a few|a couple of|several|\d+) "
            r"(?:days?|weeks?|months?|years?) ago"
            r"|(?:january|february|march|april|june|july|august|september|october|november|december) \d{1,2}"
            r"|\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:january|february|march|april|may|june|july|august|september|"
            r"october|november|december)"
            r"|in (?:19|20)\d\d)\b",
            _re.IGNORECASE,
        )
    said = _re.sub(r"\[shared photo:[^\]]*\]", "", str(text or ""))
    return bool(_SAYS_WHEN_RE.search(said))


def pick_order_candidates(
    spans: Sequence[dict], m_by_span: Dict[str, str], shown_session_id: str, k: int, rng: random.Random,
) -> List[dict]:
    """Up to ``k`` turns of other sessions that say when, as search-result rows, in conversation order."""
    pool = [
        span for span in spans
        if str(span.get("session_id")) != str(shown_session_id)
        and str(span.get("span_id")) in m_by_span and says_when(span.get("text", ""))
    ]
    if len(pool) > k:
        keep = set(rng.sample(range(len(pool)), k))
        pool = [span for index, span in enumerate(pool) if index in keep]
    return [
        {"id": m_by_span[str(span["span_id"])], "fact": str(span["text"]),
         "recorded_at": [str(span.get("timestamp", ""))]}
        for span in pool
    ]


def render_order_candidates(rows: Sequence[dict]) -> str:
    """The user-message block of ``pick_order_candidates`` rows ('' when there are none)."""
    if not rows:
        return ""
    return ORDER_CANDIDATES_NOTE + "\n" + json.dumps({"result": list(rows)}, ensure_ascii=False)


# 2026-11-17 list_related_turns (all_r4 step 1: 37 of 120 list slots ended with an answer from the shown session
# alone, 31%): a list draft is written BLIND to the other sessions, so it names a kind the conversation tells once
# ("What has Cheryl taught the neighbor's kid?"). The environment searches the raw conversation with each turn of
# the shown session (input side, the same search the compose round runs with the draft) and lists the closest turns
# of other sessions under the session, so the draft can name a kind those turns tell too. Nothing is chosen for the
# model and nothing is scored with it; the compose round and the gates are unchanged.
LIST_RELATED_NOTE = (
    "Turns of other sessions closest to this session's turns, found for you (id, the words said, when that "
    "session took place). Prefer a kind of thing that both this session and some of these turns tell: the other "
    "sessions then add different things to the list."
)


def pick_related_turns(hit_lists: Sequence[Sequence[str]], hidden: Sequence[str], k: int) -> List[str]:
    """Up to ``k`` store ids of other sessions: round-robin over the shown turns' ranked hit lists.

    ``hit_lists[i]`` holds the ids the search returned for shown turn ``i``, best first. Each round takes every
    turn's best id not taken yet, so the picks spread over the session's turns instead of following one turn.
    Ids in ``hidden`` (the shown session's own turns) are skipped. Returned in store order (m1, m2, ...).
    """
    hidden_ids = set(str(item) for item in hidden)
    queues = [[str(mid) for mid in hits if str(mid) not in hidden_ids] for hits in hit_lists]
    taken: List[str] = []
    seen: set = set()
    while len(taken) < k and any(queues):
        for queue in queues:
            while queue and queue[0] in seen:
                queue.pop(0)
            if queue and len(taken) < k:
                mid = queue.pop(0)
                seen.add(mid)
                taken.append(mid)
    return sorted(taken, key=lambda mid: int(mid[1:]) if mid[1:].isdigit() else 0)


def render_related_turns(rows: Sequence[dict]) -> str:
    """The user-message block of related-turn rows (``{"id", "fact", "recorded_at"}``); '' when there are none."""
    if not rows:
        return ""
    return LIST_RELATED_NOTE + "\n" + json.dumps({"result": list(rows)}, ensure_ascii=False)


def raw_history_seed(spans: Sequence[dict]) -> Tuple[List[dict], Dict[str, str]]:
    """Memory-server entries for every raw turn, ids ``m1..mK`` in order.

    Each entry keeps its turn's date (returned to the searcher as
    ``recorded_at``). Provenance stays outside the store, in the returned
    ``mN -> span_id`` map (the same seeding format the earlier multi-hop
    search proposer used).
    """
    ops, label_map = [], {}
    for index, span in enumerate(spans, 1):
        mid = f"m{index}"
        label_map[mid] = str(span["span_id"])
        ops.append({
            "op": "add",
            "id": mid,
            "fact": str(span["text"]),
            "source_sessions": [{
                "session_id": str(span["session_id"]),
                "timestamp": str(span.get("timestamp", "")),
            }],
        })
    return ops, label_map


def choose_focus_session(
    n_sessions: int,
    *,
    writer_start: int,
    in_episode_prob: float,
    rng: random.Random,
) -> int:
    """Index of the session shown to one proposer slot.

    A full-horizon episode (``writer_start == 0``) samples uniformly over the
    conversation so far, the validation/test question distribution. In a
    bounded suffix the session is one the episode's writer processed with
    probability ``in_episode_prob`` (1.0 by default: an episode examines its
    own writes), otherwise any earlier session.
    """
    if n_sessions < 1:
        raise ValueError("no session to show")
    writer_start = max(0, min(int(writer_start), n_sessions - 1))
    if writer_start == 0 or rng.random() < float(in_episode_prob):
        return rng.randrange(writer_start, n_sessions)
    return rng.randrange(0, writer_start)


def stratified_focus_sessions(
    n_sessions: int,
    n_slots: int,
    *,
    writer_start: int,
    in_episode_prob: float,
    rng: random.Random,
    max_seed_slots_per_session: int = 8,
) -> List[int]:
    """Focus session of every proposer slot of one exam, covering sessions evenly.

    2026-10-06: per-slot independent draws left many of the writer's sessions
    without any question (49% of writes had none about their own session),
    so those writes were never measured. When every slot shows a session the
    episode's writer processed (``in_episode_prob >= 1``, or a full-horizon
    episode), the slots walk a shuffled list of those sessions: each session
    gets a slot before any gets a second.

    2026-10-08: a bounded suffix with seed-session questions mixed in
    (``in_episode_prob < 1``) used to draw every slot independently, so the
    even walk never applied in the configured runs and written sessions went
    unexamined. Now ``round(n_slots * in_episode_prob)`` slots walk the
    written sessions and the rest walk the seed sessions, each list shuffled
    and cycled, and the slot order is shuffled: the same expected seed share,
    with every written session covered before any repeats.

    2026-10-14 (distribution audit): the seed slots are capped at
    ``max_seed_slots_per_session`` (8, the written-session density) per seed
    session and the surplus walks the written sessions. The seed share of a
    64-slot exam (32 at 0.5) cycled a 1-4-session prefix, putting 8-32 slots
    on one session (24% of prefix slots sat in such exams); in the live run the
    duplicate-question rejection rose from 9% at 3-5 slots per session to 26%
    at 17+, which is why prefix questions were accepted at 65% vs 73%.
    """
    if n_sessions < 1:
        raise ValueError("no session to show")
    writer_start = max(0, min(int(writer_start), n_sessions - 1))
    written = list(range(writer_start, n_sessions))
    if writer_start == 0 or float(in_episode_prob) >= 1.0:
        order = rng.sample(written, len(written))
        return [order[slot % len(order)] for slot in range(n_slots)]
    p = max(0.0, float(in_episode_prob))
    n_in = min(n_slots, max(1 if n_slots else 0, int(round(n_slots * p))))
    n_in = max(n_in, n_slots - max(0, int(max_seed_slots_per_session)) * writer_start)
    seed = list(range(0, writer_start))
    in_order = rng.sample(written, len(written))
    seed_order = rng.sample(seed, len(seed))
    slots = [in_order[i % len(in_order)] for i in range(n_in)]
    slots += [seed_order[i % len(seed_order)] for i in range(n_slots - n_in)]
    rng.shuffle(slots)
    return slots


def split_turn_windows(n_turns: int, n_windows: int, min_size: int = 3) -> List[Tuple[int, int]]:
    """``n_windows`` contiguous 1-based inclusive turn ranges spread over a session.

    2026-10-08 (v23): v20 gives up to 8 proposer slots per written session, and
    79% of single-hop/temporal slots shared their (kind, session) prompt with
    another slot of the same exam: the same prompt sampled 2-12 times produced
    exact repeats (12% of gate-V runs) and near-copies, and only ~13% of training
    turns were ever cited (system_review/validity_yield_2026-10-08.md). Repeated
    slots now each get their own stretch of the session. Windows partition the
    session when it is long enough, otherwise they are spread evenly and overlap.
    """
    n_turns, n_windows = int(n_turns), int(n_windows)
    if n_turns < 1 or n_windows < 1:
        return []
    size = max(min(int(min_size), n_turns), -(-n_turns // n_windows))
    if n_windows == 1 or size >= n_turns:
        starts = [1] * n_windows if size >= n_turns else [1]
    else:
        span = n_turns - size
        starts = [1 + round(i * span / (n_windows - 1)) for i in range(n_windows)]
    return [(start, min(n_turns, start + size - 1)) for start in starts]


# Shown after the session when several slots of one exam ask the same kind of
# question about the same session (v23).
# 2026-11-19: the window note of a temporal slot names the slot's task and its way out
# (temporal_time_question_contract). With the general note, a temporal slot whose stretch held no time phrase asked
# an ordinary question about the stretch: the proposer's own reasoning read "the task is to ask about something
# mentioned in those turns ... the previous examples were about dates, but this time it's not about dates" (r9 steps
# 22-23: 267 of 697 temporal questions; 8% of their cited turns had a time phrase vs 70% for the time questions).
# The stretch is still an even split of the session (no search for time phrases by the environment): the proposer
# reads the turns and decides; the order is stretch -> any other turn of the session -> the empty JSON.
TEMPORAL_FOCUS_WINDOW_NOTE = (
    "Your question must ask when something happened or will happen. Look first at turns c{first} to c{last} above; "
    "if no turn there says when, use any other turn of this session that does. A turn says when if it gives a date, "
    "a day, a month, a year or a length of time; 'soon', 'in the future' or 'when it is done' is not a time. "
    "If no turn of this session says "
    "when, do not ask another kind of question: end with " + '{{"question": "", "answer": "", "evidence_ids": []}}' + "."
)
TEMPORAL_TIME_WINDOWS = False


FOCUS_WINDOW_NOTE = (
    "Ask about something in turns c{first} to c{last} above. If nothing there fits "
    "the kind of question asked, use any other turn of this session."
)


def build_search_proposer_row(
    *,
    window_id: str,
    stream_id: str,
    index: int,
    qtype: str,
    focus_text: str,
    focus_header: str,
    episode_id: str,
    focus_window: Tuple[int, int] | None = None,
    hidden_entry_ids: Sequence[str] = (),
    order_candidates: str = "",
) -> dict:
    """RLHFDataset row for one multi-turn search-proposer rollout.

    v24 layout: system = role, search-first instructions and the kind of
    question; then one demonstration exchange in the environment's own format;
    then the request: ``focus_header`` (the asking-date line), ``focus_text``
    (the shown session with its header), the optional turn-window note and the
    search-first reminder. ``focus_window`` is a 1-based inclusive
    ``(first, last)`` range of c-labels. ``hidden_entry_ids`` (v26) are the
    raw-store ids of the shown session: the search tool skips them, so a
    search returns other sessions.
    """
    if qtype not in QTYPE_TASK:
        raise ValueError(f"unsupported search-proposer qtype {qtype!r}")
    user = f"{focus_header}\n{focus_text}" if focus_header else focus_text
    if focus_window is not None:
        first, last = (int(focus_window[0]), int(focus_window[1]))
        note = TEMPORAL_FOCUS_WINDOW_NOTE if (TEMPORAL_TIME_WINDOWS and qtype == "temporal") else FOCUS_WINDOW_NOTE
        user = f"{user}\n\n" + note.format(first=first, last=last)
    if order_candidates:
        user = f"{user}\n\n{order_candidates}"
    user = f"{user}\n\n{search_reminder(qtype)}"
    return {
        "data_source": "memsp_proposer",
        "prompt": (
            [{"role": "system", "content": proposer_system(qtype)}]
            + proposer_demonstration(qtype)
            + [{"role": "user", "content": user}]
        ),
        "ability": "question-proposing",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
        "extra_info": {
            "index": index,
            "window_id": window_id,
            "stream_id": stream_id,
            "qtype": qtype,
            "composition_mode": "search_proposer",
            "required_evidence_ids": [],
            "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": {
                "episode_id": episode_id,
                "bound_qtype": qtype,
                # proposer-specific recall budget in the search tool
                "multihop_proposer_search": True,
                "hidden_entry_ids": list(hidden_entry_ids),
            }}},
        },
    }


# ---------------------------------------------------------------------------------------------
# Seeded multi-hop generalization (MXS, 2026-10-13; design: outputs/hourly_monitor/system_review/
# deep_dive_20261012/multihop_distractor_design.md section 2). 100% of accepted training multi-hop
# questions were "Which came first, A or B?" while 71% of validation multi-hop asks for every
# instance of one relation across sessions (lists, counts, recurring facts). The 8B proposer cannot
# judge whether its own open question needs two sessions (bench rounds 23-31: lists, bridges,
# retrieved turns and free composition all 0.5-1.5% real per slot, conjunctions of unrelated facts
# joined by "and"), so the need is carried by structure instead: a multi-hop slot is shown up to
# three facts this exam has just accepted (question, answer, cited turn, session date), picks one
# and asks the question it answers only in part -- every instance, how many, or what changed --
# searching the raw conversation with exactly that question; the other instances can only come
# from turns the environment's search returns. Behind memsp.multi_session.proposer_multihop_seeded
# (default off until the bench passes: >= 12% real & right per slot, >= 60% list/count/change,
# conjunctions <= 10%); the "which came first" task stays the live multi-hop prompt meanwhile.
NONE_ANSWER_JSON = '{"question": "", "answer": "", "evidence_ids": []}'
# The live raw-store recall budget of a proposer search (examples/sglang_multiturn/config/tool_config/
# memory_search_tool_config.yaml proposer_search_topk, set by the launcher: PROPOSER_SEARCH_TOPK=32).
# The demonstrations' result blocks hold exactly this many rows (user rule: examples match the
# environment; the order demonstrations' 1-2-row blocks did not).
SEED_SEARCH_TOPK = 32

SEED_PROPOSER_SYSTEM = (
    "You are a question proposer with a search tool over a long conversation between two people, held in many "
    "sessions on different dates. You write one question about the people in it; it will be answered later by "
    "someone who only has a memory of the conversation.\n\n"
    "You do not see the conversation. You are shown facts from it that have already been checked: each is a "
    "question with its answer and the turn it comes from (an id c1, c2, ..., the speaker and the words said), "
    "under the date of its session and how long before the asking date that session was. The rest of the "
    "conversation can only be searched: write the words to search for between <search> and </search>. The result "
    "comes back as <information>...</information>: the {topk} turns of the whole conversation that match best, each "
    "with an id (m1, m2, ...), the words said and when that session took place; the turns shown with the facts are "
    "left out. After each result, say in a sentence what it shows. You can search up to three times. A line "
    "'[shared photo: ...]' in a turn is an automatic description of a picture someone shared, not something they "
    "said; do not ask about what a picture shows.\n\n"
    "{task}\n\n"
    "End with one JSON object:\n"
    '{{"question": "...", "answer": "...", "evidence_ids": ["..."]}}\n'
    "evidence_ids lists the c-id of the fact you started from and the m-id of every other turn the answer uses. "
    "The question is read without these facts, so never mention turn ids or 'the fact' in it; write the answer "
    "about the person in the third person."
)

MULTIHOP_SEED_TASK = (
    "Pick one fact and ask the question it answers only in part: every time the same thing happened or every thing "
    "of the same kind for that person (from \"What did Ilse plant on her balcony in May 2022?\" ask \"What has "
    "Ilse grown on her balcony?\"), how many times it happened, or what it was before or after it changed. Search "
    "with exactly that question. The answer is the fact's answer together with every other turn's answer to the "
    "same question, as short items; leave out turns that only repeat an instance you already have, plans or wishes "
    "that did not happen, and what the other person did. Cite the fact's c-id and the m-id of every turn that adds "
    "to the answer. If no other turn answers the question, search the question of another fact. If no fact has "
    "another answer, end with " + NONE_ANSWER_JSON + "."
)

SEED_REMINDER = (
    "Reminder: after a short think, pick a fact and search with exactly the question you will ask, between <search> "
    "and </search>; after each result, say what it shows, then write the JSON."
)


def seed_proposer_system(topk: int = SEED_SEARCH_TOPK) -> str:
    """The seeded multi-hop instructions (the system message)."""
    return SEED_PROPOSER_SYSTEM.format(topk=int(topk), task=MULTIHOP_SEED_TASK)


def render_seed_facts(seeds: Sequence[dict], asking_timestamp: str) -> Tuple[str, Dict[str, str]]:
    """The checked facts shown to a seeded multi-hop slot, and the ``cN -> span_id`` map.

    ``seeds``: ``{"q", "a", "spans": [span dicts with span_id, text, timestamp]}``, in
    conversation order. One block per fact: the header of its session (weekday and date,
    the gap to the asking date as the shown-session header states it), the checked question
    and answer, then its turn(s) as ``[cN] Speaker: text``. c-ids run over all facts.
    """
    lines = ["Checked facts:"]
    labels: Dict[str, str] = {}
    for seed in seeds:
        spans = list(seed.get("spans") or [])
        if not spans:
            raise ValueError("a seed fact needs at least one cited turn")
        timestamp = str(spans[0].get("timestamp") or "")
        lines.append("")
        lines.append(f"[Session of {session_day(timestamp)}{asking_gap(timestamp, asking_timestamp)}]")
        lines.append(f"Question: {seed['q']} Answer: {seed['a']}")
        for span in spans:
            label = f"c{len(labels) + 1}"
            labels[label] = str(span["span_id"])
            lines.append(f"[{label}] {span.get('text', '')}")
    return "\n".join(lines), labels


def _seed_request(seeds: Sequence[dict], asking_timestamp: str, n_sessions: int) -> Tuple[str, Dict[str, str]]:
    """The user message of a seeded slot: asking-date line, the checked facts, the reminder."""
    facts, labels = render_seed_facts(seeds, asking_timestamp)
    return f"{proposer_context_line(n_sessions, asking_timestamp)}\n\n{facts}\n\n{SEED_REMINDER}", labels


# ---- demonstrations: two invented conversations rendered through the same functions as a live slot, with
# 32-row result blocks in the live tool's shape (id, fact, recorded_at). Names, places and things are
# invented (tests/test_no_heldout_data_in_prompts.py; grep against data/raw finds none of them).
def _stamp(clock: str, year: int, month: int, day: int) -> str:
    import datetime as _dt

    date = _dt.date(year, month, day)
    return f"{clock} on {date.day} {date.strftime('%B')}, {date.year}"


class _DemoWorld:
    """An invented conversation: sessions with LoCoMo timestamps and contiguous raw-store ids
    (m-ids in session order, ``per`` turns per session), so every demonstration id and date is
    consistent with the store's numbering."""

    def __init__(self, sessions, per: int = 18):
        self.ts = [_stamp(clock, *date) for clock, date in sessions]
        self.per = per

    def mid(self, session: int, k: int) -> str:  # 1-based session and turn
        assert 1 <= k <= self.per
        return f"m{(session - 1) * self.per + k}"

    def row(self, session: int, k: int, fact: str) -> dict:
        return {"id": self.mid(session, k), "fact": fact, "recorded_at": [self.ts[session - 1]]}

    def seed(self, session: int, k: int, question: str, answer: str, text: str) -> dict:
        return {"q": question, "a": answer, "spans": [{
            "span_id": f"s{session}:{k}", "session_id": f"s{session}", "timestamp": self.ts[session - 1],
            "text": text,
        }]}


# Demo A: a list over three sessions. Eleven sessions, asked on Friday, 16 September 2022.
_A = _DemoWorld([("10:15 am", (2022, 1, 8)), ("6:40 pm", (2022, 2, 2)), ("7:05 pm", (2022, 3, 9)),
                 ("1:30 pm", (2022, 4, 3)), ("8:20 pm", (2022, 4, 30)), ("5:45 pm", (2022, 5, 26)),
                 ("7:10 pm", (2022, 6, 21)), ("4:00 pm", (2022, 7, 15)), ("9:30 am", (2022, 8, 6)),
                 ("6:50 pm", (2022, 8, 27)), ("3:20 pm", (2022, 9, 16))])
_A_SEEDS = [
    _A.seed(3, 5, "What instrument did Teodor start learning in March 2022?", "the accordion",
            "Teodor: Guess what, I had my first accordion lesson on Monday! My fingers are so confused."),
    _A.seed(9, 3, "What did Teodor cook for Ilse's birthday?", "a fish stew",
            "Teodor: Happy birthday again! I hope the fish stew I made you last night was worth the wait."),
    _A.seed(11, 2, "What color did Ilse paint her kitchen?", "yellow",
            "Ilse: I spent the whole weekend painting the kitchen yellow, it feels so sunny now!"),
]
_A_QUERY = "What has Teodor cooked for Ilse?"
_A_ROWS = [  # 32 rows in the order the store ranked them; the other instances at ranks 2 and 6
    _A.row(9, 6, "Teodor: The stew took four hours, but seeing you go back for seconds made it worth it."),
    _A.row(4, 7, "Teodor: I made you that lemon tart you liked, it's in your fridge!"),
    _A.row(8, 9, "Ilse: I cooked dumplings for you for the first time, and you ate twelve!"),
    _A.row(11, 4, "Teodor: Next week I'll cook you a proper paella, I promise."),
    _A.row(7, 12, "Teodor: Thanks for dinner last night, your soup was perfect."),
    _A.row(6, 8, "Teodor: Glad you liked the mushroom risotto yesterday, I'll write down the recipe for you."),
    _A.row(2, 12, "Teodor: My sister taught me to make pancakes when we were kids."),
    _A.row(5, 3, "Teodor: I burned the rice again, maybe cooking isn't my thing."),
    _A.row(3, 14, "Ilse: Do you still have your grandmother's recipe book?"),
    _A.row(1, 9, "Teodor: My grandmother ran a small restaurant by the harbour for thirty years."),
    _A.row(10, 7, "Teodor: I'm learning to make fresh pasta from a video course."),
    _A.row(6, 15, "Teodor: I bought a cast iron pan, it weighs a ton!"),
    _A.row(4, 11, "Ilse: My mother makes the best plum dumplings, I should learn."),
    _A.row(8, 2, "Teodor: Lunch at work was terrible again, I'm bringing my own from now on."),
    _A.row(2, 5, "Ilse: I tried a vegetarian chili recipe from a blog, not bad at all."),
    _A.row(5, 10, "Ilse: Coffee and cake on the balcony this afternoon, want to come over?"),
    _A.row(7, 3, "Teodor: Grilling on the roof with the neighbours was fun, they brought sausages."),
    _A.row(10, 13, "Teodor: I want to take a cooking class this winter."),
    _A.row(1, 14, "Ilse: We should try the new noodle bar near the station."),
    _A.row(3, 8, "Teodor: The farmers market had the first strawberries today."),
    _A.row(9, 11, "Ilse: My sister is visiting next weekend, I need to plan the meals."),
    _A.row(6, 2, "Teodor: I forgot the oven was on and nearly set off the alarm."),
    _A.row(11, 9, "Ilse: The kitchen is finally clean after the party."),
    _A.row(2, 16, "Teodor: My colleague brought homemade baklava to the office."),
    _A.row(8, 15, "Ilse: Breakfast at the cafe on the corner is my Saturday ritual."),
    _A.row(4, 2, "Teodor: Tea or coffee when you come over on Sunday?"),
    _A.row(10, 3, "Ilse: Thanks again for helping me carry the new fridge up four floors!"),
    _A.row(5, 16, "Ilse: I've been eating way too much chocolate since the move."),
    _A.row(7, 17, "Teodor: I finally fixed the leaking kitchen tap."),
    _A.row(1, 4, "Ilse: The bakery on our street sells amazing rye bread."),
    _A.row(3, 17, "Teodor: Picnic by the river on Saturday? I'll bring the sandwiches."),
    _A.row(9, 16, "Ilse: I'm trying to drink less coffee this month."),
]
_A_READING = (
    "m{tart} (a lemon tart, in April) and m{risotto} (a mushroom risotto, in May) are other dishes Teodor made for "
    "Ilse, each told in its own session, and {seed} is the fish stew in August. m{stew2} is the same fish stew "
    "again, m{dumplings} and m{soup} are Ilse cooking for him, m{paella} is only a plan and m{pancakes} is about his "
    "sister; the rest are about other things.\n"
)

# Demo B: the first fact's search finds no other instance, so the next fact gives a count. Twelve sessions,
# asked on Monday, 14 November 2022.
_B = _DemoWorld([("11:00 am", (2022, 1, 15)), ("7:30 pm", (2022, 2, 9)), ("6:15 pm", (2022, 3, 12)),
                 ("2:40 pm", (2022, 4, 10)), ("9:05 am", (2022, 5, 7)), ("8:45 pm", (2022, 6, 1)),
                 ("5:20 pm", (2022, 7, 2)), ("7:55 pm", (2022, 7, 30)), ("10:30 am", (2022, 10, 2)),
                 ("6:05 pm", (2022, 10, 19)), ("4:35 pm", (2022, 11, 2)), ("12:10 pm", (2022, 11, 14))])
_B_SEEDS = [
    _B.seed(5, 2, "What did Ilse buy at the flea market in May 2022?", "an old sewing machine",
            "Ilse: Look what I found at the flea market this morning, an old sewing machine! [shared photo: a "
            "photography of a black sewing machine on a wooden table]"),
    _B.seed(9, 4, "When did Teodor run a 10k race in the park?", "the Saturday before 2 October 2022",
            "Teodor: I ran a 10k race in the park on Saturday, finished in 52 minutes!"),
    _B.seed(12, 6, "What did Teodor name his new kitten?", "Quince",
            "Teodor: Meet Quince, the kitten I adopted on Sunday! [shared photo: a photography of a small orange "
            "kitten in a basket]"),
]
_B_QUERY_1 = "What has Ilse bought at the flea market?"
_B_ROWS_1 = [  # 32 rows; no other purchase of Ilse's at the flea market
    _B.row(5, 5, "Ilse: The seller said the sewing machine is from the sixties and still has its original case."),
    _B.row(7, 8, "Ilse: The sewing machine from the flea market works perfectly after a bit of oil."),
    _B.row(9, 13, "Ilse: I'm going back to the flea market next month to look for a lamp."),
    _B.row(3, 6, "Teodor: I picked up three old jazz records at the flea market, two euros each!"),
    _B.row(4, 15, "Ilse: Second-hand shops are my favourite way to spend a rainy afternoon."),
    _B.row(2, 3, "Ilse: I found a vintage lamp online, but the shipping costs more than the lamp."),
    _B.row(6, 11, "Teodor: The market square is closed for the festival this weekend."),
    _B.row(8, 4, "Ilse: I sold my old bike to a student last week."),
    _B.row(10, 9, "Teodor: Did you get the curtains you wanted?"),
    _B.row(1, 12, "Ilse: I spent the morning sorting old clothes to give away."),
    _B.row(6, 3, "Teodor: My neighbour sells honey at the Saturday market."),
    _B.row(11, 7, "Ilse: The new sewing course starts on Thursday evenings."),
    _B.row(4, 6, "Teodor: I jog past the flea market every Saturday morning."),
    _B.row(3, 16, "Ilse: I'm saving up for a proper desk for the spare room."),
    _B.row(7, 14, "Teodor: Flea markets are too crowded for me, I prefer shopping online."),
    _B.row(2, 10, "Ilse: My aunt gave me her old teapot, it's beautiful."),
    _B.row(10, 2, "Teodor: I bought a used guitar amp from a friend."),
    _B.row(5, 14, "Ilse: The antique shop downtown had a mirror I loved, but it was too expensive."),
    _B.row(12, 3, "Ilse: My sister wants to sell her old sofa, do you know anyone?"),
    _B.row(1, 5, "Teodor: Moving boxes everywhere, I can't find anything."),
    _B.row(8, 13, "Ilse: I gave the old armchair a new cover, it looks like new."),
    _B.row(9, 6, "Teodor: The bookshop has a sale on, everything half price."),
    _B.row(3, 11, "Ilse: My grandmother had a sewing machine just like the one in that shop window."),
    _B.row(11, 15, "Teodor: You always find the best things, I never have that luck."),
    _B.row(6, 17, "Ilse: I repainted an old chair for the balcony."),
    _B.row(2, 14, "Teodor: The garage sale on our street was mostly toys."),
    _B.row(10, 16, "Ilse: I'm decluttering the hallway this weekend."),
    _B.row(4, 9, "Ilse: My budget is tight this month, no more shopping."),
    _B.row(12, 10, "Teodor: The Christmas market opens in two weeks."),
    _B.row(7, 2, "Ilse: Do you know a good place to get a bike repaired?"),
    _B.row(5, 17, "Teodor: Nice find! Will you sew curtains with it?"),
    _B.row(1, 2, "Ilse: Hi Teodor! The new flat is finally starting to feel like home."),
]
_B_QUERY_2 = "How many races has Teodor run?"
_B_ROWS_2 = [  # 32 fresh rows; the other instances at ranks 2 and 5
    _B.row(9, 7, "Teodor: My legs still hurt from the 10k in the park, I can barely climb the stairs."),
    _B.row(4, 12, "Teodor: First race ever done, a 5k along the river! [shared photo: a photography of a man with a "
                  "medal at a finish line]"),
    _B.row(11, 3, "Teodor: I signed up for the city marathon in March!"),
    _B.row(6, 7, "Ilse: I ran my first 5k with my sister this morning!"),
    _B.row(8, 10, "Teodor: Ran the half marathon in the hills on Sunday, I'm exhausted but so happy."),
    _B.row(6, 14, "Teodor: Went for an easy 8k run before work, the river path was empty."),
    _B.row(3, 9, "Teodor: My cousin is a marathon runner, she's done fifteen."),
    _B.row(7, 5, "Teodor: The running club meets every Wednesday by the bridge."),
    _B.row(2, 7, "Teodor: My running shoes are falling apart, time for new ones."),
    _B.row(9, 9, "Ilse: How do you stay motivated to run in the rain?"),
    _B.row(5, 11, "Teodor: Started a training plan with three runs a week."),
    _B.row(12, 2, "Teodor: My knee felt sore after training, so I'm resting this week."),
    _B.row(1, 16, "Teodor: I've been doing yoga to help my knees."),
    _B.row(8, 3, "Teodor: I bought a sports watch to track my pace."),
    _B.row(10, 12, "Ilse: The park was full of runners this morning."),
    _B.row(3, 2, "Teodor: Swimming is harder than running, I was out of breath after two laps."),
    _B.row(5, 8, "Teodor: I want to try a trail race one day."),
    _B.row(9, 15, "Teodor: The 10k had a great crowd, people were cheering the whole way."),
    _B.row(11, 12, "Ilse: You should rest before you start training for March."),
    _B.row(2, 17, "Teodor: Cycling to work is my new routine."),
    _B.row(7, 11, "Ilse: I watched a marathon on TV, those runners are incredible."),
    _B.row(3, 4, "Teodor: I'm so nervous about my first race next month."),
    _B.row(6, 5, "Ilse: My sister wants to run another race in autumn."),
    _B.row(12, 13, "Teodor: Quince chases my running shoes every morning."),
    _B.row(1, 7, "Teodor: Gym membership done, no more excuses!"),
    _B.row(8, 16, "Ilse: Your race photo is on my fridge now."),
    _B.row(3, 13, "Teodor: The hills near my parents' house are great for training."),
    _B.row(10, 17, "Teodor: Stretching every evening helps with the soreness."),
    _B.row(5, 4, "Ilse: Do you listen to music when you run?"),
    _B.row(9, 2, "Ilse: Good morning! How was the weekend?"),
    _B.row(11, 9, "Teodor: My colleague and I are doing a charity walk in December."),
    _B.row(2, 1, "Teodor: Happy new year! My resolution is to get fit."),
]
_B_OMITTED_2 = [_B.mid(4, 6)]  # "I jog past the flea market every Saturday morning", returned by search 1
_B_READING_1 = (
    "m{same1} and m{same2} are the same sewing machine again, m{plan} is only a plan and m{records} is Teodor's "
    "records; no other turn tells of something else Ilse bought there, so I take another fact.\n"
)
_B_READING_2 = (
    "m{first} (a 5k in April), m{half} (a half marathon in July) and {seed} (the 10k in the park) are three races "
    "Teodor ran, each told in its own session. m{again} is the same 10k again, m{plan} is only a plan, m{sister} is "
    "Ilse's race, m{easy} is a training run and m{cousin} is his cousin; the rest are about other things.\n"
)


def _check_demo_world(world: _DemoWorld, rows: List[dict], hidden: Sequence[str]) -> None:
    ids = [row["id"] for row in rows]
    assert len(ids) == SEED_SEARCH_TOPK and len(set(ids)) == SEED_SEARCH_TOPK, (len(ids), len(set(ids)))
    assert not set(ids) & set(hidden), set(ids) & set(hidden)
    for row in rows:
        k = int(row["id"][1:])
        assert row["recorded_at"] == [world.ts[(k - 1) // world.per]], row


def _n(mid: str) -> str:
    return mid[1:]


def _final_json(question: str, answer: str, evidence_ids: List[str]) -> str:
    return json.dumps({"question": question, "answer": answer, "evidence_ids": evidence_ids}, ensure_ascii=False)


def _seed_mid(world: _DemoWorld, span_id: str) -> str:
    session, k = span_id[1:].split(":")
    return world.mid(int(session), int(k))


def seed_demonstration(n_seeds: int = 3) -> List[Tuple[str, str]]:
    """The two demonstration exchanges of the seeded multi-hop slot, as (user, assistant) pairs.

    ``n_seeds`` 3 (the recipe): demo A, a list over three sessions, where the result also holds a
    restatement of the same instance, a plan and the other person's instance, all left out; demo B,
    where the first fact's search finds no other instance and the second fact yields a count. With
    ``n_seeds`` 1 the same two worlds show only the fact that is used (a slot with one seed).
    """
    out = []
    # demo A
    seeds_a = _A_SEEDS if n_seeds >= 3 else [_A_SEEDS[1]]
    user_a, labels_a = _seed_request(seeds_a, _A.ts[-1], len(_A.ts))
    seed_a = next(label for label, span_id in labels_a.items() if span_id == "s9:3")
    hidden_a = [_seed_mid(_A, seed["spans"][0]["span_id"]) for seed in _A_SEEDS]
    _check_demo_world(_A, _A_ROWS, hidden_a)
    reading_a = _A_READING.format(
        tart=_n(_A.mid(4, 7)), risotto=_n(_A.mid(6, 8)), seed=seed_a, stew2=_n(_A.mid(9, 6)),
        dumplings=_n(_A.mid(8, 9)), soup=_n(_A.mid(7, 12)), paella=_n(_A.mid(11, 4)), pancakes=_n(_A.mid(2, 12)),
    )
    assistant_a = (
        _search_call(_A_QUERY) + _information(_A_ROWS, _A_QUERY, 2, history=False) + reading_a
        + _final_json(_A_QUERY, "a lemon tart, a mushroom risotto and a fish stew",
                      [seed_a, _A.mid(4, 7), _A.mid(6, 8)])
    )
    out.append((user_a, assistant_a))
    # demo B
    seeds_b = _B_SEEDS if n_seeds >= 3 else [_B_SEEDS[1]]
    user_b, labels_b = _seed_request(seeds_b, _B.ts[-1], len(_B.ts))
    seed_b = next(label for label, span_id in labels_b.items() if span_id == "s9:4")
    hidden_b = [_seed_mid(_B, seed["spans"][0]["span_id"]) for seed in _B_SEEDS]
    _check_demo_world(_B, _B_ROWS_2, hidden_b)
    reading_2 = _B_READING_2.format(
        first=_n(_B.mid(4, 12)), half=_n(_B.mid(8, 10)), seed=seed_b, again=_n(_B.mid(9, 7)),
        plan=_n(_B.mid(11, 3)), sister=_n(_B.mid(6, 7)), easy=_n(_B.mid(6, 14)), cousin=_n(_B.mid(3, 9)),
    )
    answer_b = _final_json(_B_QUERY_2, "three", [seed_b, _B.mid(4, 12), _B.mid(8, 10)])
    if n_seeds >= 3:
        _check_demo_world(_B, _B_ROWS_1, hidden_b)
        assert not {row["id"] for row in _B_ROWS_1} & {row["id"] for row in _B_ROWS_2}
        assert set(_B_OMITTED_2) <= {row["id"] for row in _B_ROWS_1}
        reading_1 = _B_READING_1.format(
            same1=_n(_B.mid(5, 5)), same2=_n(_B.mid(7, 8)), plan=_n(_B.mid(9, 13)), records=_n(_B.mid(3, 6)),
        )
        assistant_b = (
            _search_call(_B_QUERY_1) + _information(_B_ROWS_1, _B_QUERY_1, 2, history=False) + reading_1
            + _search_call(_B_QUERY_2)
            + _information(_B_ROWS_2, _B_QUERY_2, 1, omitted=_B_OMITTED_2, history=False)
            + reading_2 + answer_b
        )
    else:
        assistant_b = (
            _search_call(_B_QUERY_2) + _information(_B_ROWS_2, _B_QUERY_2, 2, history=False) + reading_2 + answer_b
        )
    out.append((user_b, assistant_b))
    return out


_SEED_DEMOS = {3: tuple(seed_demonstration(3)), 1: tuple(seed_demonstration(1))}


def seed_proposer_demonstration(n_seeds: int = 3) -> List[dict]:
    """The demonstration turns (user, assistant, ...) placed before a seeded slot's request."""
    pairs = _SEED_DEMOS[3 if int(n_seeds) >= 2 else 1]
    out = []
    for user, assistant in pairs:
        out += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return out


def seed_pool(candidates: Sequence[dict]) -> List[dict]:
    """The seeds one exam offers its multi-hop slots: its accepted single-hop and temporal
    candidates that are not relabelled multi-hop slots (user decision 2026-10-12: seeds come
    from the same exam, never a cross-step bank). Each seed carries the candidate's index."""
    pool = []
    for index, candidate in enumerate(candidates):
        if not (candidate.get("valid") and candidate.get("eligible_for_role_training", True)):
            continue
        if str(candidate.get("qtype") or "") not in ("single_hop", "temporal") or candidate.get("relabeled"):
            continue
        span_ids = [str(x) for x in (candidate.get("selected_evidence_ids") or candidate.get("evidence_span_ids") or [])]
        if not candidate.get("q") or not candidate.get("a") or not span_ids:
            continue
        pool.append({
            "candidate_index": int(index), "q": str(candidate["q"]), "a": str(candidate["a"]),
            "qtype": str(candidate["qtype"]), "span_ids": span_ids,
        })
    return pool


def sample_slot_seeds(pool: Sequence[dict], n_slots: int, seeds_per_slot: int, rng: random.Random) -> List[List[dict]]:
    """``n_slots`` lists of up to ``seeds_per_slot`` distinct seeds each, sampled uniformly from
    ``pool`` (a shuffled order of the pool is walked and cycled, so every fact is shown about
    equally often; a pool smaller than ``seeds_per_slot`` gives every slot the whole pool). An
    empty pool gives no slots."""
    pool = list(pool)
    if not pool or int(n_slots) <= 0:
        return []
    take = min(max(1, int(seeds_per_slot)), len(pool))
    order = rng.sample(pool, len(pool))
    position, slots = 0, []
    for _ in range(int(n_slots)):
        seeds = []
        while len(seeds) < take:
            seeds.append(dict(order[position % len(order)]))
            position += 1
        slots.append(seeds)
    return slots


_SHAPE_ORDER_RE = None


def multihop_question_shape(question: str, answer: str) -> str:
    """A descriptive shape of a multi-hop question (metric only, never a gate): order (which came
    first), count (how many), change (before/after/used to), list (several items in the answer),
    other. Mirrors qgen_bench_v8/analyze_mxg.shape with the count form added."""
    import re as _re

    global _SHAPE_ORDER_RE
    if _SHAPE_ORDER_RE is None:
        _SHAPE_ORDER_RE = {
            "order": _re.compile(r"came first|which .{0,40}\bfirst\b|happened first|earlier,|more recently|\bbefore or after\b"),
            "count": _re.compile(r"\bhow many\b|\bhow often\b|\bhow many times\b|\bnumber of\b"),
            "change": _re.compile(r"\b(before|after|used to|previous|previously|former|originally|now|changed|switched|instead of)\b"),
            "list": _re.compile(r",| and |, then "),
        }
    q, a = str(question or "").lower(), str(answer or "")
    if _SHAPE_ORDER_RE["order"].search(q):
        return "order"
    if _SHAPE_ORDER_RE["count"].search(q):
        return "count"
    if _SHAPE_ORDER_RE["change"].search(q):
        return "change"
    if _SHAPE_ORDER_RE["list"].search(a) and not a.lower().startswith(("his ", "her ", "their ")):
        return "list"
    return "other"


def build_seed_proposer_row(
    *,
    window_id: str,
    stream_id: str,
    index: int,
    seeds: Sequence[dict],
    focus_header: str,
    episode_id: str,
    hidden_entry_ids: Sequence[str] = (),
    asking_timestamp: str = "",
    search_topk: int = SEED_SEARCH_TOPK,
) -> Tuple[dict, Dict[str, str]]:
    """RLHFDataset row for one seeded multi-hop slot, and its ``cN -> span_id`` map.

    Same layout as ``build_search_proposer_row``: system = the seeded role, the task and the JSON
    contract; the two demonstration exchanges; then the request: ``focus_header`` (the asking-date
    line), the checked facts and the reminder. ``hidden_entry_ids`` are the raw-store ids of the
    seeds' cited turns only, so a search can return the other turns of a seed's own session (a hop
    is a span). The tool kwargs keep ``multihop_proposer_search`` so ``proposer_search_topk``
    applies; ``composition_mode`` is ``seeded_multihop``.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("a seeded multi-hop slot needs at least one seed fact")
    facts, labels = render_seed_facts(seeds, asking_timestamp)
    user = f"{focus_header}\n\n{facts}\n\n{SEED_REMINDER}" if focus_header else f"{facts}\n\n{SEED_REMINDER}"
    row = {
        "data_source": "memsp_proposer",
        "prompt": (
            [{"role": "system", "content": seed_proposer_system(search_topk)}]
            + seed_proposer_demonstration(len(seeds))
            + [{"role": "user", "content": user}]
        ),
        "ability": "question-proposing",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
        "extra_info": {
            "index": index,
            "window_id": window_id,
            "stream_id": stream_id,
            "qtype": "multi_hop",
            "composition_mode": "seeded_multihop",
            "required_evidence_ids": [],
            "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": {
                "episode_id": episode_id,
                "bound_qtype": "multi_hop",
                # proposer-specific recall budget in the search tool
                "multihop_proposer_search": True,
                "hidden_entry_ids": list(hidden_entry_ids),
            }}},
        },
    }
    return row, labels


# ---------------------------------------------------------------------------------------------
# 2026-10-31 environment-composed order question (memsp.multi_session.order_task_env; ledger 254/255/344;
# user-approved 10-31 as one single-axis arm). The "which came first" proposer named its own option order and put
# the gold first ~80% of the time, so the 4B solver learned "first option" (gate-V reader correct 92% gold-first vs
# 18% gold-second at m4L s25) and gate V, being that solver, rejected most gold-second questions. Here the proposer
# keeps the order task and its search but ends with the two events ({"earlier", "later", "evidence_ids"}); the
# environment writes "Which came first, X or Y?" with the option order from a fair coin (stable hash of the slot
# seed) and the gold is the earlier event as written. Bench qgen_bench_v12 run2 (150 order slots/arm): valid per
# slot 20.0 -> 40.0 (base 4B), one-hop choice rejects 44.7 -> 18.7, gold-first 80.5 -> 47.2%.
ORDER_ENV_JSON = '{"earlier": "...", "later": "...", "evidence_ids": ["..."]}'
ORDER_ENV_ABSTAIN = '{"earlier": "", "later": "", "evidence_ids": []}'
ORDER_ENV_TASK = (
    "Find two events in one person's life for a question that asks which of them came first, where the two events "
    "are told in different sessions: one event from the shown session and one event of the same person from another "
    "session that you find by searching (a trip, a purchase, a new job, a move, a milestone of a project, something "
    "that happened to them). Events that are all told in the shown session do not need another session, so search "
    "for an event of another session. Name each event the way the turns tell it, without its date, so the question "
    "does not give the answer away. Use only events that happened (not plans or wishes), each with a time you can "
    "tell from its session's date and its time phrase ('last Friday', 'last summer'). Work out the order from those "
    "times. The question is written from your two event phrases as \"Which came first, <one event> or <the other>?\", "
    "with the two in random order, and its answer is your earlier event, so each phrase must read well in either "
    "place: name the person in one of the two phrases and refer to them with his, her or their in the other "
    "(\"Teodor's trip to Japan\" and \"his first half marathon\"); the name is put in whichever event the question "
    "names first. Write about the people and their lives, never about the conversation (not \"her earlier mention "
    "of the cake\"). Cite the shown session's turn and the m-id of the other event. If no event of that person in "
    "another session has a time you can tell, end with " + ORDER_ENV_ABSTAIN + "."
)
_ORDER_ENV_SYSTEM_EDITS = (
    ("You can search up to three times. Then write the question.",
     "You can search up to three times. Then write the two events."),
    ('End with one JSON object:\n{"question": "...", "answer": "...", "evidence_ids": ["..."]}\nevidence_ids lists every '
     "turn the answer depends on: c-ids of the shown session and m-ids from your search results.",
     "End with one JSON object:\n" + ORDER_ENV_JSON + "\nearlier is the event that came first and later the other "
     "one; evidence_ids lists every turn the two events depend on: c-ids of the shown session and m-ids from your "
     "search results."),
)
_ORDER_DEMO_JSON = (
    ('{"question": "Which came first, Teodor\'s trip to Japan or his first half marathon?", '
     '"answer": "his trip to Japan", "evidence_ids": ["c1", "m18"]}',
     {"earlier": "Teodor's trip to Japan", "later": "his first half marathon", "evidence_ids": ["c1", "m18"]}),
    ('{"question": "Which came first, Ilse\'s climbing trip in the Alps or bringing her puppy Pip home?", '
     '"answer": "her climbing trip in the Alps", "evidence_ids": ["c1", "m15"]}',
     {"earlier": "her climbing trip in the Alps", "later": "Ilse bringing her puppy Pip home",
      "evidence_ids": ["c1", "m15"]}),
)


# 2026-11-17 (question-generation audit, fresh5 steps 1-5; memsp.multi_session.qgen_fixes_20261117).
# Order task: 288 of 600 order slots never searched (214 said they would, 153 said the other sessions "aren't
# provided", 81 simulated a result, 42 cited an invented m-id) and no such slot was ever accepted; searched slots
# converted at 43%. The sentence below read as permission not to search. Single-hop: 52-59 of 576 slots per step
# copied a turn's "last week"/"recently" into the question and were dropped by unpinned_relative_time. List stage
# A: 86 of 108 slots drafted one question of a one-off kind, so 48 of 108 compose calls had nothing to add.
_ORDER_NO_SEARCH_SENTENCE = (
    "Events that are all told in the shown session do not need another session, so search for an event of another "
    "session."
)
_ORDER_SEARCH_IS_REAL = (
    "You cannot know what the other sessions tell without searching: writing the search ends your turn and a real "
    "result comes back, so search before you choose the other event and never imagine a result or an m-id. Two "
    "events that are both told in the shown session are not accepted, and neither is an m-id that no real result "
    "returned."
)
_SINGLE_HOP_TIME_WORDS = (
    " Never copy a relative time word of a turn ('last week', 'recently', 'yesterday', 'this weekend') into the "
    "question: say the month and year of the session instead (\"in March 2023\"), or leave the time out when the "
    "question has one answer without it."
)
_LIST_ONE_OFF_SENTENCE = "Ask fewer questions when the session tells fewer such kinds; if it tells none, end with "
_LIST_RECURRING_KIND = (
    "Choose kinds a person has several of over a long conversation (places visited, things made or bought, events "
    "attended, people met, activities taken up), never a one-off thing with a single possible answer ('What cafe "
    "has Nia visited that has a piano?'). Ask three when the session tells three such kinds and fewer when it tells "
    "fewer; if it tells none, end with "
)
QGEN_FIXES_20261117 = False


def apply_qgen_fixes_20261117() -> None:
    """Switch the proposer task lines to the 2026-11-17 wording (idempotent; the trainer calls it once)."""
    global ORDER_ENV_TASK, QGEN_FIXES_20261117
    from quarl.memsp import aggregate_proposer
    if QGEN_FIXES_20261117:
        return
    for holder, key in ((QTYPE_TASK, "multi_hop"),):
        assert holder[key].count(_ORDER_NO_SEARCH_SENTENCE) == 1
        holder[key] = holder[key].replace(_ORDER_NO_SEARCH_SENTENCE, _ORDER_SEARCH_IS_REAL)
    assert ORDER_ENV_TASK.count(_ORDER_NO_SEARCH_SENTENCE) == 1
    ORDER_ENV_TASK = ORDER_ENV_TASK.replace(_ORDER_NO_SEARCH_SENTENCE, _ORDER_SEARCH_IS_REAL)
    for name in SINGLE_HOP_TASKS:
        SINGLE_HOP_TASKS[name] = SINGLE_HOP_TASKS[name] + _SINGLE_HOP_TIME_WORDS
    assert aggregate_proposer.AGG_QUESTION_TASK_V3.count(_LIST_ONE_OFF_SENTENCE) == 1
    aggregate_proposer.AGG_QUESTION_TASK_V3 = aggregate_proposer.AGG_QUESTION_TASK_V3.replace(
        _LIST_ONE_OFF_SENTENCE, _LIST_RECURRING_KIND
    )
    QGEN_FIXES_20261117 = True


def order_env_messages(messages: List[dict]) -> List[dict]:
    """A multi-hop search-proposer prompt with the environment-composed order task (the bench's ENV arm, exactly).

    The task line, the final-object format and the two demonstrations' final JSON lines change; the
    demonstrations' searches and reasoning are kept. Every replaced text must occur exactly once.
    """
    out = [dict(m) for m in messages]
    system = out[0]["content"]
    assert out[0]["role"] == "system" and system.count(QTYPE_TASK["multi_hop"]) == 1
    system = system.replace(QTYPE_TASK["multi_hop"], ORDER_ENV_TASK)
    for old, new in _ORDER_ENV_SYSTEM_EDITS:
        assert system.count(old) == 1, old
        system = system.replace(old, new)
    out[0]["content"] = system
    demos = [i for i, m in enumerate(out) if m["role"] == "assistant"]
    assert len(demos) == len(_ORDER_DEMO_JSON), demos
    for i, (old, new) in zip(demos, _ORDER_DEMO_JSON):
        assert out[i]["content"].count(old) == 1 and out[i]["content"].endswith(old), i
        out[i]["content"] = out[i]["content"].replace(old, json.dumps(new, ensure_ascii=False))
    assert '"question"' not in "".join(m["content"] for m in out)
    return out


def parse_order_env_json(text: str):
    """('ok', earlier, later, evidence_ids) | ('abstain', None, None, None) | ('parse', None, None, None).

    The exact prompted object, never repaired (the proposer's output contract, as for every role).
    """
    try:
        obj = json.loads(str(text or "").strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return "parse", None, None, None
    if not isinstance(obj, dict) or set(obj) != {"earlier", "later", "evidence_ids"}:
        return "parse", None, None, None
    earlier, later, ids = obj["earlier"], obj["later"], obj["evidence_ids"]
    if earlier == "" and later == "" and ids == []:
        return "abstain", None, None, None
    if not (isinstance(earlier, str) and isinstance(later, str) and earlier.strip() and later.strip()
            and isinstance(ids, list)):
        return "parse", None, None, None
    return "ok", earlier, later, ids


_ORDER_PRONOUNS = ("his", "her", "their")
_ORDER_LEAD_NAME = re.compile(r"^((?:[A-Z][\w\-]*)(?: [A-Z][\w\-]*)?)(?:'s|’s)?\s+(\S.*)$")


def _order_clean_phrase(phrase: str, names: Sequence[str]) -> str:
    """Whitespace, end punctuation, and a sentence-initial capital that is not a name ("Her trip" -> "her trip")."""
    p = " ".join(str(phrase or "").split()).strip().rstrip("?.!;:").strip()
    first = p.split(" ", 1)[0] if p else ""
    if first in ("His", "Her", "Their", "The", "A", "An") or (first.endswith("ing") and first not in names):
        p = p[:1].lower() + p[1:]
    return p


def _order_first_name_index(words: Sequence[str], names: Sequence[str]):
    for i, word in enumerate(words):
        if re.sub(r"(?:'s|’s)$", "", word.strip(",.?")) in names:
            return i
    return None


def order_env_gold_index(slot_seed: int) -> int:
    """The fair coin of one slot: 0 = the earlier event is named first."""
    return int(hashlib.md5(f"order-env|{int(slot_seed)}".encode()).hexdigest(), 16) % 2


def render_order_question(earlier: str, later: str, gold_index: int, names: Sequence[str]) -> dict:
    """{"q", "a", "gold_index", "options", "moved_name"}: the environment's order question (bench v12 render_order).

    When the first option refers to the person by a pronoun and the second names them, the name moves to the first
    option ("his trip ... or Teodor's race" -> "Teodor's trip ... or his race"); the gold is the earlier event as
    written in the question.
    """
    e, l_ = _order_clean_phrase(earlier, names), _order_clean_phrase(later, names)
    opts = [e, l_] if gold_index == 0 else [l_, e]
    moved = False
    w0 = opts[0].split()
    pron_at = next((i for i, w in enumerate(w0) if w.lower() in _ORDER_PRONOUNS), None)
    name0 = _order_first_name_index(w0, names)
    m = _ORDER_LEAD_NAME.match(opts[1])
    if pron_at is not None and (name0 is None or pron_at < name0) and m and m.group(1) in names:
        name, rest = m.group(1), m.group(2)
        possessive = opts[1][len(name):].startswith(("'s", "’s"))
        pron = w0[pron_at].lower()
        w0[pron_at] = name + "'s"
        opts = [" ".join(w0), (pron + " " + rest) if possessive else rest]
        moved = True
    return {"q": f"Which came first, {opts[0]} or {opts[1]}?", "a": opts[gold_index], "gold_index": int(gold_index),
            "options": opts, "moved_name": moved}


def order_env_names(sessions: Sequence[dict]) -> List[str]:
    """Speaker names of the shown sessions and their first words: what 'the person is named' means here."""
    names = set()
    for session in sessions or []:
        for turn in session.get("turns") or []:
            who = str(turn.get("speaker") or "").strip()
            if who and len(who) < 40:
                names.add(who)
                names.add(who.split()[0])
    return sorted(names)
