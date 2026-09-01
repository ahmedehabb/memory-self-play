"""M7 (stage 3): in-loop trainable question proposer.

The proposer seat joins the self-play game: the POLICY generates questions from
qtype-specific raw-evidence views during training (replacing the frozen offline factory of M3), gates
A-D verify them in-loop, and the proposer is rewarded by the intermediate difficulty
of its accepted questions measured on the SAME step's solver outcomes — SSP's
minimax surrogate r = 4*s*(1-s), zero at s=0 and s=1, maximal at s=0.5.

Gates come from question_factory, so the live proposer and the offline factory
apply the same verification. Prompts no longer do: atomic/temporal questions see
the current session, retention sees an earlier raw session without consulting
writer output, and cross-time multi-hop sees a small query-linked current/history
bundle. Every live prompt has the proposer cite the turns it used. Memory
solvability is measured only after generation, so a writer omission remains
visible instead of deleting its own test question.
There is no offline pool anymore (removed 2026-07-27, user directive): a dialog
with zero valid candidates contributes no questions at all -- see
grouped_stage4_question_sources in memsp_ray_trainer.py.
"""

import json
import random
import re
from datetime import timedelta
from typing import Dict, Optional, Tuple

from dateutil import parser as date_parser

from quarl.memsp.question_factory import (
    Factory,
    sample_distractors,
)
from quarl.memsp.stage2_prompts import validate_memory_state

PROPOSER_SYSTEM = (
    "You write questions about durable long-term-memory facts. Target the underlying event, state, "
    "preference, plan, relationship, possession, location, or temporal change—not dialogue wording "
    "or a conversational act such as what someone said, told, asked, thanked, or promised."
)

# Stage-4 qtypes ask across the memory/session boundary. Evidence is always RAW
# session text (never the memory artifact) -- memory may be stale or wrong, and
# grounding questions in it would let the writer define its own exam.
#
# These are the qtypes whose prompt shows the WHOLE session and lets the proposer
# choose what to ask about, instead of pre-selecting a 3-turn excerpt for it
# (2026-08-05).
#
# Every one of these used to receive a single ``sample_spans`` excerpt: three
# consecutive turns of one session, drawn before generation. That made every
# question local to three turns, and -- combined with one draw being reused for
# a whole window's rollouts -- collapsed a window's candidates onto one fact.
# Multi-hop is intentionally excluded: it now uses query-linked current/history
# bundles rather than either a sampled excerpt or a flattened whole-session pool.
#
# ``citable`` is the subset a candidate may cite, which is what every gate then
# treats as its evidence; the remaining turns are shown as context only. The
# eligibility filters the old span sampling enforced implicitly (temporal needs
# an event-time turn) survive as that subset, so widening the VIEW does not
# widen what counts as valid evidence. Retention deliberately does not require
# M_k provenance: requiring it let the writer define and shrink its own exam.
WHOLE_SESSION_QTYPES = ("single_hop", "temporal", "retention")

# Temporal questions use an absolute/anchored answer contract.  Keep this
# detector deliberately broader than the old ``\d+ <unit> ago`` expression:
# real proposer outputs use word quantities ("a few years ago") and bare
# deictic forms just as often as digits. These answers may be faithful
# quotations, but they are not stable standalone memory targets and must be
# resolved/anchored before entering training. A named life stage ("growing
# up", "during childhood") is different: it is a coarse but stable period in
# the named person's life, and LoCoMo legitimately asks at that granularity.
_BARE_RELATIVE_TEMPORAL_RE = re.compile(
    r"\b(?:"
    r"today|yesterday|tomorrow|tonight|now|recently|lately|earlier|"
    r"the\s+other\s+day|this\s+(?:morning|afternoon|evening|week|month|year)|"
    r"last\s+(?:night|weekend|week|month|year|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"next\s+(?:weekend|week|month|year|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"a|an|few|a\s+few|several|some|many|a\s+couple(?:\s+of)?|couple(?:\s+of)?)"
    r"\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\s+ago|"
    r"a\s+while\s+ago"
    r")\b",
    re.I,
)

_EXPLICIT_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

_QUESTION_REQUESTS_TIME_RE = re.compile(
    r"(?:^|[?;,]\s*|\band\s+)(?:when\b|what\s+(?:date|day|month|year|time)\b)"
    r"|\bhow\s+long\s+ago\b",
    re.I,
)


def question_requests_time(question: str) -> bool:
    """Whether any clause explicitly asks the answer to supply a time."""
    return bool(_QUESTION_REQUESTS_TIME_RE.search(str(question or "").strip()))

def temporal_answer_is_bare_relative(answer: str) -> bool:
    """Whether a temporal answer violates the standalone-time contract."""
    text = str(answer or "")
    # "last weekend of April 2023" and "last Friday (7 April 2023)"
    # contain relative words but are already standalone answers. The previous
    # substring-only test rejected both, contradicting the proposer prompt's
    # explicit anchored-period allowance.
    if _EXPLICIT_YEAR_RE.search(text):
        return False
    return bool(_BARE_RELATIVE_TEMPORAL_RE.search(text))


_EXACT_DAY_RE = re.compile(
    r"\b(?:"
    r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:,)?"
    r")\s+(?:19|20)\d{2}\b",
    re.I,
)

_EXACT_DATE_RANGE_RE = re.compile(
    r"\b(?:"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:0?[1-9]|[12]\d|3[01])\s*[-–]\s*(?:0?[1-9]|[12]\d|3[01])(?:,)?\s+(?:19|20)\d{2}"
    r"|(?:0?[1-9]|[12]\d|3[01])\s*[-–]\s*(?:0?[1-9]|[12]\d|3[01])\s+"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:19|20)\d{2})\b",
    re.I,
)

_PRECISE_RELATIVE_DAY_RE = re.compile(
    r"\b(?:"
    r"(?P<simple>yesterday|today|tomorrow|last\s+night)"
    r"|(?P<number>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?P<unit>days?|weeks?)\s+ago"
    r"|last\s+(?P<weekday>monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r")\b",
    re.I,
)
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_WEEKDAY_INDEX = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _last_weekend_base_dates(spans: list) -> set:
    """Return usable recording dates for cited ``last weekend`` expressions."""
    candidates = set()
    for span in spans:
        if not re.search(r"\blast\s+weekend\b", str(span.get("text", "")), re.I):
            continue
        try:
            candidates.add(
                date_parser.parse(str(span.get("timestamp", "")), fuzzy=True).date()
            )
        except (ValueError, TypeError, OverflowError):
            continue
    return candidates


def _last_weekend_answer_supported(answer: str, spans: list) -> bool:
    """Validate an anchored rendering of one unambiguous ``last weekend``."""
    candidates = _last_weekend_base_dates(spans)
    if len(candidates) != 1:
        return False
    base = next(iter(candidates))
    text = str(answer or "")
    before = re.search(r"\bweekend\s+before\s+(.+)$", text, re.I)
    if before:
        try:
            return date_parser.parse(before.group(1), fuzzy=True).date() == base
        except (ValueError, TypeError, OverflowError):
            return False
    weekend_of = re.search(r"\bweekend\s+of\s+(.+)$", text, re.I)
    if weekend_of:
        try:
            anchor = date_parser.parse(weekend_of.group(1), fuzzy=True).date()
        except (ValueError, TypeError, OverflowError):
            return False
        delta = (base - anchor).days
        return anchor.weekday() in {5, 6} and 1 <= delta <= 7
    return False


def _expected_last_years(spans: list) -> set[int]:
    """Resolve every cited ``last year`` expression with usable provenance."""
    expected = set()
    for span in spans:
        if not re.search(r"\blast\s+year\b", str(span.get("text", "")), re.I):
            continue
        try:
            base = date_parser.parse(str(span.get("timestamp", "")), fuzzy=True)
        except (ValueError, TypeError, OverflowError):
            continue
        expected.add(base.year - 1)
    return expected


def temporal_answer_contract_violation(answer: str, spans: list) -> Optional[str]:
    """Return an objective answer-form/granularity defect, if one exists.

    Gate T historically checked only whether the *answer* still contained a
    bare relative phrase.  It therefore accepted an invented exact date for
    evidence that said only ``last week`` while rejecting the faithful phrase.
    This check compares answer precision with the cited wording.  It remains
    deliberately narrow: calendar arithmetic and semantic event correctness
    stay with Gate A/B; T only catches precision that the phrase cannot encode.
    """
    if temporal_answer_is_bare_relative(answer):
        return "relative_answer"
    evidence = "\n".join(str(span.get("text", "")) for span in spans)
    answer_text = str(answer or "")
    # With several citations this form-only gate cannot know which temporal
    # phrase supports which answer slot. A coarse phrase in an unrelated node
    # must not veto an exact date grounded by another node; those cases remain
    # for the semantic support/quality gates.
    single_evidence_span = len(spans) == 1

    # A weekend is a coarse period.  Month-day ranges such as "July 15-16,
    # 2023" previously bypassed `_EXACT_DAY_RE` and silently invented boundary
    # dates.  Require the answer to remain explicitly weekend-anchored; that
    # form is then checked by `_last_weekend_answer_supported` below.
    if (
        single_evidence_span
        and re.search(r"\blast\s+weekend\b", evidence, re.I)
        and not re.search(r"\bweekend\b", answer_text, re.I)
        and (_EXACT_DAY_RE.search(answer_text) or _EXACT_DATE_RANGE_RE.search(answer_text))
    ):
        return "unsupported_boundary_dates_from_weekend_period"

    # A year-only answer intentionally has no exact day, so validate this
    # mechanically resolvable coarse phrase before the day-precision branch
    # below returns early.  Keeping the check after `_EXACT_DAY_RE` made every
    # explicit year (including a provably wrong one) bypass Gate T.
    if single_evidence_span and re.search(r"\blast\s+year\b", evidence, re.I):
        expected_years = _expected_last_years(spans)
        observed_years = {
            int(value) for value in _EXPLICIT_YEAR_RE.findall(str(answer))
        }
        if len(expected_years) == 1 and observed_years != expected_years:
            return "incorrect_mechanical_relative_year"

    if not _EXACT_DAY_RE.search(answer_text):
        return None
    # A named weekday ("last Friday") selects one day.  Bare last week does
    # not.  "weekend of 15 July" is an anchored period, not a claimed single
    # event day, and is therefore allowed at the original granularity.
    if re.search(r"\bweekend\b", answer_text, re.I):
        weekend_bases = _last_weekend_base_dates(spans)
        if len(weekend_bases) == 1:
            return (
                None if _last_weekend_answer_supported(answer, spans)
                else "incorrect_anchored_weekend"
            )
        # With zero or several usable anchors this form-only check cannot map
        # the answer to one cited event. Do not manufacture a rejection from an
        # unrelated timestamp; the semantic support gates retain jurisdiction.
        return None
    if re.search(r"\b(?:the\s+)?week\b", str(answer), re.I):
        return None
    if single_evidence_span and re.search(
        r"\blast\s+week\b(?!end)|\b(?:a|an|few|a\s+few|several|some|many|"
        r"a\s+couple(?:\s+of)?|couple(?:\s+of)?)\s+weeks?\s+ago\b",
        evidence,
        re.I,
    ):
        return "unsupported_day_precision_from_week_period"
    if single_evidence_span and re.search(
        r"\blast\s+(?:month|year)\b|\b(?:a|an|few|a\s+few|several|some|many|"
        r"a\s+couple(?:\s+of)?|couple(?:\s+of)?)\s+(?:days?|months?|years?)\s+ago\b",
        evidence,
        re.I,
    ):
        return "unsupported_day_precision_from_coarse_period"

    # When the cited wording supplies one mechanically exact day, verify the
    # emitted calendar date rather than asking the language-model gate to do
    # arithmetic unreliably.  Multiple distinct relative dates are left to the
    # semantic gates because this narrow form checker cannot know which event
    # the question selected.
    expected_dates = set()
    for span in spans:
        try:
            base = date_parser.parse(str(span.get("timestamp", "")), fuzzy=True)
        except (ValueError, TypeError, OverflowError):
            continue
        for match in _PRECISE_RELATIVE_DAY_RE.finditer(str(span.get("text", ""))):
            simple = (match.group("simple") or "").lower()
            if simple:
                offset = {
                    "yesterday": -1, "today": 0, "tomorrow": 1,
                    "last night": -1,
                }[simple]
            elif match.group("number"):
                raw_number = match.group("number").lower()
                number = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS[raw_number]
                multiplier = 7 if match.group("unit").lower().startswith("week") else 1
                offset = -(number * multiplier)
            else:
                weekday = _WEEKDAY_INDEX[match.group("weekday").lower()]
                delta = (base.weekday() - weekday) % 7
                offset = -(delta or 7)
            expected_dates.add((base + timedelta(days=offset)).date())
    if single_evidence_span and len(expected_dates) == 1:
        try:
            observed = date_parser.parse(str(answer), fuzzy=True).date()
        except (ValueError, TypeError, OverflowError):
            return "unparseable_absolute_day_answer"
        if observed != next(iter(expected_dates)):
            return "incorrect_mechanical_relative_date"

    return None


def temporal_answer_mechanically_supported(answer: str, spans: list) -> bool:
    """Whether cited relative time objectively determines this answer.

    This is intentionally narrower than ``contract_violation(...) is None``:
    it returns true only when calendar arithmetic independently proves the
    emitted day/year/anchored-weekend. It therefore can rescue an unreliable
    language-model support verdict without rescuing a merely plausible date.
    """
    if temporal_answer_contract_violation(answer, spans) is not None:
        return False
    text = str(answer or "")
    evidence = "\n".join(str(span.get("text", "")) for span in spans)
    if re.search(r"\blast\s+weekend\b", evidence, re.I):
        return _last_weekend_answer_supported(text, spans)
    if re.search(r"\blast\s+year\b", evidence, re.I):
        expected_years = _expected_last_years(spans)
        observed_years = {
            int(value) for value in _EXPLICIT_YEAR_RE.findall(text)
        }
        # Mechanical support is a positive override of a model verdict, so it
        # must prove the emitted value.  Merely containing some year is not
        # evidence; that allowed an irrelevant second citation to make a wrong
        # year pass.  Ambiguous/missing provenance receives no override.
        return len(expected_years) == 1 and observed_years == expected_years
    if not _EXACT_DAY_RE.search(text):
        return False
    expected_dates = set()
    for span in spans:
        try:
            base = date_parser.parse(str(span.get("timestamp", "")), fuzzy=True)
        except (ValueError, TypeError, OverflowError):
            continue
        for match in _PRECISE_RELATIVE_DAY_RE.finditer(str(span.get("text", ""))):
            simple = (match.group("simple") or "").lower()
            if simple:
                offset = {
                    "yesterday": -1, "today": 0, "tomorrow": 1,
                    "last night": -1,
                }[simple]
            elif match.group("number"):
                raw_number = match.group("number").lower()
                number = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS[raw_number]
                multiplier = 7 if match.group("unit").lower().startswith("week") else 1
                offset = -(number * multiplier)
            else:
                weekday = _WEEKDAY_INDEX[match.group("weekday").lower()]
                delta = (base.weekday() - weekday) % 7
                offset = -(delta or 7)
            expected_dates.add((base + timedelta(days=offset)).date())
    if len(expected_dates) != 1:
        return False
    try:
        observed = date_parser.parse(text, fuzzy=True).date()
    except (ValueError, TypeError, OverflowError):
        return False
    return observed == next(iter(expected_dates))

# The excerpt-era instructions say "the excerpt"; under a whole-session view
# that wording would point at nothing. Same task, restated for the new view.
WHOLE_SESSION_INSTRUCTIONS = {
    "single_hop": (
        "Write ONE factual question about one explicit durable fact in the conversation below. "
        "The answer must be exactly determined by the turns you cite and must be the shortest "
        "complete evidence-grounded phrase: an entity, name, place, object, activity, number, "
        "cause, or consequence. Preserve every qualifier needed to identify the answer."
    ),
    "temporal": (
        "Write ONE question about WHEN something happened in the conversation below, whose answer is "
        "exactly determined by the turns you cite. Ask about the time of the underlying event, never "
        "about when something was said. Match the answer's precision to the evidence: use an explicit "
        "date or time when given; resolve a relative expression only when the cited timestamp determines "
        "it uniquely; otherwise preserve the shortest anchored period or relation that is supported. "
        "A coarse life stage such as 'growing up' or 'during childhood' is valid when the question "
        "names whose life it describes; do not invent a calendar date for it. "
        "The timestamp is context, not automatically the event date. Never invent a day, month, year, "
        "or finer precision that the cited turns do not determine."
    ),
    "retention": (
        "Write ONE factual question about a durable long-term-memory fact in the EARLIER raw "
        "session below. Choose the fact directly from the literal session; do not assume it was "
        "already preserved by a memory writer. Ask about the underlying fact, not "
        "what a speaker said, told, asked, thanked, or promised, and not a greeting, acknowledgement, "
        "generic encouragement, or vague intention to report back. The answer must be a short span: "
        "an entity, name, place, activity, state, or number."
    ),
}

QTYPE_GENERATION_RULES = {
    "single_hop": (
        "TYPE-SPECIFIC CHECKS:\n"
        "- Use one explicit declarative fact. A question, greeting, acknowledgement, or vague reaction "
        "is context, not an answer-bearing fact.\n"
        "- Prefer a speaker-specific memory fact over public trivia. For example, ask whom Tim is a "
        "fan of, not who played a publicly known movie role.\n"
        "- Preserve status and uncertainty exactly. 'Maybe', 'considering', 'would like', or a future "
        "plan is not a decision or accomplished event. Ask what the person was considering/planning, "
        "or choose a completed fact instead.\n"
        "- Ask for exactly one information need. If the wording is singular, return only that value; "
        "do not append other true details from nearby turns.\n"
        "- Multiple citations are allowed only when they jointly resolve the same fact, such as a "
        "pronoun plus its referent or an activity plus its explicitly stated reason."
        " A modifier in the question such as 'during the solo trip', 'with Maria', or 'because of X' "
        "also needs its own cited support; otherwise omit that modifier. "
        "Do not turn 'we' into a named companion unless a cited clause identifies every named "
        "participant. Do not say somebody shared a photo unless the cited clause actually states "
        "that sharing event; a nearby caption or an answer about the pictured place is insufficient. "
        "Photo-description questions are low priority. Use one only when the citable text supplies "
        "a unique person/event/object anchor, include that anchor in the question, and ask about the "
        "pictured content directly. Never emit the context-free template 'What does the shared photo "
        "depict?' because a long-term bank may contain many shared photos. A caption description is "
        "not evidence for a pictured person's proper name unless a citable assertion identifies them. "
        "The quality gate rejects generic caption-description probes; when the session contains a "
        "speaker-specific textual fact, choose that fact instead."
    ),
    "temporal": (
        "TYPE-SPECIFIC CHECKS:\n"
        "- The event time must be stated or mechanically determined. The recording timestamp alone "
        "does not date an otherwise undated event.\n"
        "- Resolve precise relative time against the cited timestamp: a turn recorded on 17 December "
        "2022 that says 'returned yesterday' yields "
        "{\"evidence_ids\":[\"E1\"],\"question\":\"When did Nia return?\","
        "\"answer\":\"16 December 2022\"}, not 17 December and not 'yesterday'. Spell out the "
        "month in the evidence's natural style; not an ISO/numeric rewrite such as \"2022-12-16\".\n"
        "- Preserve the relative expression's granularity. 'Last month' recorded in January 2023 "
        "means 'December 2022', not an invented day in December. Bare 'last week' does not name "
        "a weekday; answer with an anchored week such as 'the week before 6 May 2023', never a "
        "guessed boundary date. A named weekday such as 'last Friday' can resolve to one date.\n"
        "- Do not invent precision. 'Growing up' and 'during childhood' are valid stable life-stage "
        "answers when the question names whose life; 'a few years ago' is not a uniquely resolvable date.\n"
        "- Keep the event identity literal. 'Here is a photo from last Friday' dates when the photo "
        "was taken or what it depicts, not when the speaker shared it in the recorded conversation. "
        "Ask when the photographed event happened; never answer a sharing-time question with the "
        "photo's event date.\n"
        "- Preserve event status in the question: 'our opener is next week' supports when it was "
        "scheduled, not when it happened; a hypothetical or plan must not be rewritten as completed.\n"
        "- The event name and participant must come from the cited timed clause. 'I adopted another "
        "dog the other day' does not identify the dog's name, even if another dog is named elsewhere.\n"
        "- Make repeated events identifiable with a distinctive literal qualifier from the cited turn. "
        "For example, ask when Dave restored the car he later sold to a collector, not generically "
        "when Dave restored 'the car'."
    ),
    "retention": (
        "TYPE-SPECIFIC CHECKS:\n"
        "- Citable turns are exact raw turns from one earlier session. Choose a durable declarative "
        "fact yourself and cite every source needed for its complete answer. Whether a deployed "
        "memory bank retained that fact is tested only after this grounded question is formed.\n"
        "- Use [--] context only to resolve who/what an E-labelled phrase refers to. Never import a "
        "purpose, cause, category, time, or other question premise solely from [--]. If that premise "
        "is absent from the E-labelled text, ask a narrower question that the E-labelled text states.\n"
        "- Do not expand 'we', 'they', or another group reference into named companions unless an "
        "E-labelled source names those members. Ask about the named speaker instead when that is all "
        "the citable evidence establishes.\n"
        "- Prefer durable facts that remain useful later: identity, relationship, possession, "
        "preference, activity, location, achievement, substantive plan, or state.\n"
        "- Prefer a speaker-specific memory fact over public trivia, and preserve planning, "
        "hypothetical, approximate, and uncertain wording instead of presenting it as accomplished.\n"
        "- Do not ask for a current/latest state unless the cited evidence itself establishes that "
        "time scope.\n"
        "- A description is not a proper name. If the evidence says only 'a service-focused online "
        "group', ask what kind of group it was, not what its name was. Do not turn conversational "
        "recall ('I remember you mentioning ...') into a durable named-person fact unless the citable "
        "source locally identifies that person and the underlying fact.\n"
        "- Photo-description questions are low priority. If used, name a unique supported owner, "
        "event, or object anchor; never ask only what 'the shared photo' depicts, because earlier "
        "memory can contain several photos and the resulting question is not retrieval-specific. "
        "Do not infer a title or proper name from a generic image caption. The quality gate rejects "
        "generic caption-description probes; prefer a speaker-specific textual fact.\n"
        "- The answer must be a self-contained value. Bare conversational placeholders such as "
        "'that', 'it', 'this', 'something', or 'my fam' do not identify a durable fact; choose a "
        "different assertion unless the citable text explicitly resolves the referent."
    ),
}


def min_evidence_ids(qtype: str) -> int:
    """Fewest labels a candidate of this qtype must cite."""
    return 2 if qtype == "multi_hop" else 1


SESSION_PROMPT = """{instruction}

The conversation below is shown IN FULL as exact turns. Choose for yourself which turn or turns to
ask about; you are not restricted to any one part of it.

Citable turns carry a short label in square brackets, such as [E7]. Turns printed with [--] are
context only: read them freely, but the answer must not depend on them.

{coverage_requirement}

{qtype_rules}

{derived_hints}

Rules:
- The ONLY valid citation labels are the E-number labels printed in the CONVERSATION below. Never
  cite a memory id such as m12, a session id, a turn number, or [--].
- Cite by label, copied exactly as printed, every turn the answer depends on.
- The question must be self-contained: name the people explicitly (no "he/she/they").
- The question must have a single, unambiguous answer determined by the turns you cite.
- Assume the long-term bank contains many photos, trips, pets, cars, events, and projects belonging
  to the same person. A person's name plus a generic noun (for example, "Jon's photo" or "Dave's
  car") is not a unique referent. Add a distinctive literal event, state, purpose, location, or
  outcome from an E-labelled cited turn (for example, "the car he later sold to a collector"). If
  the citable evidence supplies no retrieval-specific anchor, choose a different fact. Never use the
  recording timestamp as that anchor unless the raw text states it is the event time.
- Do NOT include the answer in the question.
- Answer with the shortest COMPLETE evidence-grounded phrase or list, not a sentence. Preserve every
  item, cause, consequence, and identifying qualifier requested; do not shorten a specific answer
  such as "community gardening club" to merely "community". "Shortest" never means mechanically
  deleting a determiner: preserve `a`, `an`, or `the` when it belongs to a proper name or title,
  expresses quantity/type, or is needed for the answer to remain grammatical and faithful. For
  example, keep `A Little Life`, `The Who`, and `an MRI` when those are the supported values.
- The answer must identify its value outside the dialogue. Never return an unresolved demonstrative
  or placeholder such as "that", "it", "this", "something", or "my fam".
- Decide the answer shape before writing the question. A singular question gets one value; a plural,
  list, count, "which ... and why", or other multi-part question must include every requested part.
  The complete answer may be distributed across several citable turns; cite all of them when it is.
- Do not over-aggregate: never append related facts, dates, explanations, or activities that the
  question did not request.
- Do not decorate the question with an unsupported premise. Words such as "after", "because",
  "in order to", or "while" may be used only when the cited turns explicitly establish that
  timing or relation.
- When a question asks what an attached photo/image depicts, answer with the depicted content
  directly. Omit redundant wrappers such as "a photo of" or "an image showing" unless the medium
  itself is what the question asks for.
- Never write a broad summary question such as "What did they discuss?".
- Never mention turns, labels, excerpts, or the evidence format in the question. Ask naturally about
  the people, events, and time periods.
- If no such question exists, return empty question and answer strings and an empty evidence_ids list.

CONVERSATION:
{pool}

VALID CITATION LABELS FOR THIS CANDIDATE: {valid_labels}

Respond with exactly one JSON object and no other fields. This structural example uses labels that
actually exist above; replace the question and answer text, and choose only the labels you truly use:
{response_example}"""

MULTIHOP_PROMPT = """Construct ONE natural cross-time multi-hop memory question from the evidence bundle below.

CURRENT EVIDENCE BUNDLE contains a small local group of exact current-session turns. RETRIEVED
HISTORICAL EVIDENCE contains ONE exact earlier raw turn returned by searching the immutable earlier
sessions from a current anchor. No writer-produced memory entry or summary participates in question
formation. Each candidate gets one search hit rather than a menu of unrelated hits. Retrieval only
selected a potentially related pair; the raw turns below, not a retrieval score, are the evidence.

Every evidence unit carries a short label in square brackets, such as [E7]. Cite evidence only by
these labels, copied exactly as printed. The ONLY valid citation labels are E-number labels; never
cite a memory id such as m12, a session id, or a turn number. A current turn printed with [--] is
local context for resolving names or pronouns, not citable answer evidence.

COMPOSITION MODE FOR THIS CANDIDATE:
{composition_requirement}

{coverage_requirement}

Requirements:
- Select at least two distinct evidence labels: at least one from CURRENT EVIDENCE BUNDLE and at
  least one from RETRIEVED HISTORICAL EVIDENCE. A current-only question is not this qtype; it belongs
  to a within-session task and must not use the expensive historical retrieval path.
- Before wording the question, identify one short literal fact contributed only by the historical
  evidence and one short literal fact contributed only by the current evidence. If either side adds
  no requested information, this is not a multi-hop opportunity and you must return the empty JSON.
- Put both source-specific information needs into one natural cross-time question. Use neutral time
  location such as "earlier ... and later ..." or a complete shared-category question when that is
  all the evidence establishes. The answer must require every selected label: removing a selected
  label must remove at least one requested answer component.
- Do NOT use "changed", "shifted", "transitioned", "evolved", "inspired", "influenced", or
  "connected" as a generic wrapper for two facts. Change wording is supported only when both sides
  describe the same named person/entity AND the same concrete activity, object, event, or attribute
  in distinguishable states. Two different projects, trips, events, activities, or people do not
  become one change merely because they share a broad noun or occur at different dates.
- Use a precise shared event, activity, object, place, role, entity relation, or semantic answer
  category. The category need not repeat the same words: football and basketball can instantiate
  sports played, and distinct reported feelings can instantiate emotional states. The question must
  request those bounded values without inventing a shared event, change, or cause.
- Let the raw facts determine that shared scope; do not emit or predict a relation label.
- Prefer a literal comparison/change or complete shared-category aggregation. Use a causal or
  relational question only when the cited wording itself explicitly states that relation; never ask
  the reader to infer what "connected", "inspired", "influenced", or "led to" something.
- Every selected label must state an answer-bearing fact. A question, greeting, acknowledgement, or
  generic encouragement is not evidence for the missing fact.
- Treat unresolved references literally. A later phrase such as "that event", "your project", or
  "it" refers to the historical item only when the shown local context identifies the same item.
  Shared vocabulary alone is not coreference. If the identity cannot be resolved from the shown raw
  turns, abstain instead of borrowing the historical noun.
- A `[shared photo: ...]` caption describes visible image content. It does not establish that the
  speaker performed an activity at that place, knows the people shown, or changed from one pictured
  object/location to another. Use a caption only for the object visibly described, never as a bridge.
- Ask naturally without mentioning evidence, labels, turns, retrieval, or conversations.
- Use an explicit person/entity and enough concrete anchors for memory search.
- The answer must directly and completely answer every clause in the question. For example, if a
  question asks "which activity and why," an answer naming only the activity is INVALID; include
  both the activity and the reason, or ask a one-part question instead.
- Before emitting JSON, read the question followed by the proposed answer as a sentence. If the
  answer does not naturally fill every requested slot, rewrite it or abstain. Do not answer an
  event question with photo descriptions, a cause question with two objects, or a singular question
  with an unrelated list.
- Prefer answer components that are short literal fact values in the cited text. Do not replace them
  with an interpretive summary containing "led to," "reinforced," "highlighted," or "inspired" when
  the evidence does not state that relation.
- Keep the complete answer to the shortest evidence-grounded value or values requested. There is no
  fixed character or word cap: do not truncate a necessary modifier, quantity, recipient, purpose,
  determiner, or answer slot merely to make it shorter. Preserve `a`, `an`, or `the` when it is part
  of a proper name/title, expresses quantity/type, or is required by the answer's grammar; do not
  remove articles mechanically. Never copy irrelevant neighboring propositions, and
  never include a bracketed label, recording timestamp, or leading speaker prefix in the answer.
  The answer must be a JSON string, never an array, object, number, or null. The answer must not
  appear in the question.
- If no genuine composition exists, return empty question and answer strings and an empty
  evidence_ids list.

CURRENT EVIDENCE BUNDLE:
{current}

RETRIEVED HISTORICAL EVIDENCE:
{historical}

VALID CITATION LABELS FOR THIS CANDIDATE: {valid_labels}

Respond with exactly one JSON object and no other fields. This structural example uses one current
and one historical label that actually exist above; replace the question and answer text, and cite
only the labels your complete answer needs:
{response_example}"""

MEMORY_CONTEXT_TEMPLATE = (
    "Your current memory of the conversation so far (facts you may reference; questions should be "
    "answerable using this memory plus the recent conversation):\n{memory}\n\n"
)

MULTIHOP_COMPOSITION_REQUIREMENTS = {
    "evidence_driven": (
        "EVIDENCE-DRIVEN: choose a coherent cross-time comparison/change, explicit bridge, or complete "
        "aggregation according to what the raw evidence actually supports. Prefer a neutral complete "
        "aggregation over claiming change; use change only for the same concrete thing in two directly "
        "supported states. Do not manufacture one mode merely because it was pre-assigned."
    ),
    "bridge": (
        "BRIDGE/COMPARISON: connect the cited facts into one answer. The connection, comparison, "
        "or conclusion must genuinely require every cited turn."
    ),
    "aggregation": (
        "COMPLETE AGGREGATION: ask for a complete short list, set, or count assembled from the "
        "cited turns. Every cited turn must contribute at least one answer item; deduplicate "
        "equivalent items and put the complete canonical result in answer."
    ),
}


def multihop_evidence_order(spans: list) -> list:
    """Canonical presentation order of the multi-hop evidence pool.

    The prompt prints CURRENT SESSION before RETRIEVED HISTORICAL EVIDENCE, so
    the label numbering must follow that same order to stay readable. Prompt
    construction and label resolution both go through this helper: they must
    never drift into two independent orderings.
    """
    current = [span for span in spans if span.get("source_kind") == "current"]
    historical = [span for span in spans if span.get("source_kind") != "current"]
    return current + historical


def evidence_label_map(spans: list) -> Dict[str, str]:
    """Map short dense evidence labels (``E1``..``En``) to exact span IDs.

    2026-08-02. The proposer used to cite raw ``session:turn`` IDs directly.
    Those are sparse and non-contiguous -- the retrieved historical turns land
    on arbitrary indices -- so citing one meant copying several tokens exactly
    out of a ~40-line pool while also reasoning about content. It failed
    constantly: 590 of 1,133 multi-hop parse rejections in ``w2_qprop32`` cited
    an ID outside the pool, and 74% of those were within a distance of 2 of a
    real shown ID (412 off by exactly one). That is a transcription error, not
    a hallucinated claim, and it discarded the whole candidate at parse time.

    Dense sequential labels remove the arithmetic: they are one short token,
    they run in reading order, and a slip lands on another *valid* label whose
    composition is then judged on its merits by gate MH rather than being
    thrown away. ``span_id`` remains the internal identity for every gate,
    artifact, and provenance path -- this is a presentation layer only.
    """
    return {
        f"E{index}": span["span_id"]
        for index, span in enumerate(multihop_evidence_order(spans), 1)
    }


def _coverage_requirement(required_span_ids: list[str], labels: Dict[str, str]) -> str:
    if not required_span_ids:
        return (
            "EVIDENCE CHOICE: no label is pre-assigned. Choose citations only because they support "
            "the question and complete answer; diversity is handled after generation, not by forcing "
            "an arbitrary turn into this candidate."
        )
    label_by_span = {span_id: label for label, span_id in labels.items()}
    required_labels = [label_by_span[span_id] for span_id in required_span_ids]
    rendered = ", ".join(f"[{label}]" for label in required_labels)
    return (
        f"COVERAGE TARGET: the question and answer must genuinely depend on {rendered}, "
        "and every target must appear in evidence_ids. You may cite additional labels. "
        "If the target cannot support a valid durable-memory question of the requested "
        "type, return the specified empty JSON instead of switching to an easier turn."
    )


def _response_example(labels: Dict[str, str], qtype: str, spans: list) -> str:
    """Render a schema example whose citation labels exist in this exact view.

    The old constant examples used E3 for atomic prompts and E1/E9 for
    multi-hop. Once qtype-native bundles became compact, those labels often did
    not exist; the trained proposer copied the example and produced systematic
    parser failures. This helper preserves the schema demonstration without
    teaching an invalid label.
    """
    if not labels:
        raise ValueError("cannot render a proposer response example without evidence")
    if qtype == "multi_hop":
        current_ids = {
            str(span["span_id"]) for span in spans
            if span.get("source_kind") == "current"
        }
        historical_ids = {
            str(span["span_id"]) for span in spans
            if span.get("source_kind") != "current"
        }
        current_labels = [
            label for label, span_id in labels.items() if span_id in current_ids
        ]
        historical_labels = [
            label for label, span_id in labels.items() if span_id in historical_ids
        ]
        if not current_labels or not historical_labels:
            raise ValueError("multi-hop response example needs current and historical evidence")
        example_labels = [current_labels[0], historical_labels[0]]
    else:
        example_labels = [next(iter(labels))]
    return json.dumps(
        {
            "evidence_ids": example_labels,
            "question": "replace with one natural question",
            "answer": "replace with its shortest complete answer",
        },
        separators=(",", ":"),
    )


def temporal_generation_hints(spans: list, labels: Dict[str, str]) -> str:
    """Render objective timestamp arithmetic before temporal generation.

    These are derivations from the already-visible raw phrase and recording
    timestamp, not reference-answer labels.  They prevent the proposer from
    spending model capacity on calendar arithmetic and, importantly, state
    when the evidence does *not* license day precision.
    """
    label_by_span = {span_id: label for label, span_id in labels.items()}
    hints = []
    for span in spans:
        label = label_by_span.get(str(span.get("span_id", "")))
        if label is None:
            continue
        text = str(span.get("text", ""))
        try:
            base = date_parser.parse(str(span.get("timestamp", "")), fuzzy=True)
        except (ValueError, TypeError, OverflowError):
            continue
        rendered = []
        for match in _PRECISE_RELATIVE_DAY_RE.finditer(text):
            simple = (match.group("simple") or "").lower()
            if simple:
                offset = {
                    "yesterday": -1, "today": 0, "tomorrow": 1, "last night": -1,
                }[simple]
            elif match.group("number"):
                raw_number = match.group("number").lower()
                number = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS[raw_number]
                multiplier = 7 if match.group("unit").lower().startswith("week") else 1
                offset = -(number * multiplier)
            else:
                weekday = _WEEKDAY_INDEX[match.group("weekday").lower()]
                delta = (base.weekday() - weekday) % 7
                offset = -(delta or 7)
            resolved = (base + timedelta(days=offset)).date()
            rendered.append(f"{match.group(0)!r} = {resolved.strftime('%-d %B %Y')}")
        if re.search(r"\blast\s+week\b(?!end)", text, re.I):
            rendered.append(
                f"'last week' = the week before {base.date().strftime('%-d %B %Y')} "
                "(week granularity; no invented event day)"
            )
        if re.search(r"\blast\s+weekend\b", text, re.I):
            rendered.append(
                f"'last weekend' = the weekend before {base.date().strftime('%-d %B %Y')} "
                "(weekend granularity)"
            )
        if re.search(r"\bnext\s+week\b(?!end)", text, re.I):
            rendered.append(
                f"'next week' = the week after {base.date().strftime('%-d %B %Y')} "
                "(week granularity; no bare relative answer)"
            )
        if re.search(r"\bnext\s+weekend\b", text, re.I):
            rendered.append(
                f"'next weekend' = the weekend after {base.date().strftime('%-d %B %Y')} "
                "(weekend granularity)"
            )
        if re.search(r"\blast\s+month\b", text, re.I):
            previous_month = (base.replace(day=1) - timedelta(days=1)).date()
            rendered.append(f"'last month' = {previous_month.strftime('%B %Y')}")
        if re.search(r"\bnext\s+month\b", text, re.I):
            first_after_next = (base.replace(day=28) + timedelta(days=4)).replace(day=1)
            rendered.append(f"'next month' = {first_after_next.strftime('%B %Y')}")
        if re.search(r"\blast\s+year\b", text, re.I):
            rendered.append(f"'last year' = {base.year - 1}")
        if re.search(r"\bnext\s+year\b", text, re.I):
            rendered.append(f"'next year' = {base.year + 1}")
        for approximate in re.finditer(
            r"\b(?:about|around|roughly|approximately)\s+"
            r"(?:(?:a|one)\s+)?(?:few\s+)?(?:months?|years?)\s+ago\b",
            text,
            re.I,
        ):
            rendered.append(
                f"{approximate.group(0)!r} is approximate relative to "
                f"{base.date().strftime('%-d %B %Y')}; preserve that coarse "
                "anchored relation and never invent an exact day"
            )
        if re.search(r"\b(?:growing\s+up|during\s+[^.]*childhood)\b", text, re.I):
            rendered.append("preserve the stated life-stage granularity; do not invent a date")
        if rendered:
            hints.append(f"- [{label}]: " + "; ".join(rendered))
    if not hints:
        return "DERIVED TIME HINTS: none needed; use only the raw stated granularity."
    return (
        "DERIVED TIME HINTS (mechanical consequences of the shown timestamps; copy neither the "
        "label nor this explanation into the question):\n" + "\n".join(hints)
    )


def render_labeled_spans(spans: list, labels: Dict[str, str]) -> str:
    """Render evidence with its dense label instead of its raw span ID."""
    label_by_span = {span_id: label for label, span_id in labels.items()}
    return "\n".join(
        f"[{label_by_span[sp['span_id']]} | timestamp={sp['timestamp']}] {sp['text']}"
        for sp in spans
    )


def render_evidence_pool(context_spans: list, labels: Dict[str, str]) -> str:
    """Render the full shown context, labelling only the citable turns.

    Context turns print ``[--]`` rather than being omitted: the proposer needs
    the surrounding conversation to write a self-contained question (who "he"
    is, what "it" refers to), but must not anchor the answer outside the turns
    the gates will check. Keeping them in one numbered stream also preserves
    reading order, so a label always points at the turn printed beside it.
    """
    label_by_span = {span_id: label for label, span_id in labels.items()}
    return "\n".join(
        f"[{label_by_span.get(sp['span_id'], '--')} | timestamp={sp['timestamp']}] {sp['text']}"
        for sp in context_spans
    )


def provenance_turn_ids(memory_entries: list) -> set:
    """Exact raw turn IDs that pre-write M_k demonstrably represents.

    A retention probe may only target a fact the writer can actually still
    observe: it must start from an M_k entry with trusted source provenance,
    never from arbitrary old history the writer never sees. Resolving that to
    exact turn IDs lets retention select within an `exact_turn_spans` pool.
    """
    ids = set()
    for entry in memory_entries or []:
        for source_id in entry.get("source_span_ids", []) or []:
            if re.fullmatch(r"s\d+:\d+", str(source_id), re.I):
                ids.add(str(source_id))
    return ids


def retention_prefix_sessions(prefix_sessions: list, memory_entries: Optional[list]) -> list:
    """Indices of prefix sessions holding a turn that pre-write M_k represents."""
    provenance = provenance_turn_ids(memory_entries)
    return [
        index for index, session in enumerate(prefix_sessions)
        if any(
            f"{session['session_id']}:{turn}" in provenance
            for turn in range(1, len(session.get("turns", [])) + 1)
        )
    ]


def feasible_stage4_qtypes(
    prefix_sessions: list, new_sessions: list,
    memory_entries: Optional[list] = None, *, multi_hop_available: bool,
) -> set:
    """Which qtypes this episode can actually support.

    Not every type is structurally possible in every window: retention needs at
    least one earlier raw session, temporal needs current raw dialogue that a
    semantic proposer can inspect, and multi_hop needs a query-linked cross-time bundle: a
    substantive current turn plus historical raw provenance retrieved through
    shared distinctive content. Mere speaker-name/filler matches do not make
    multi-hop generation feasible.

    Computing this BEFORE the draw is what lets the quota be renormalized over
    feasible types instead of substituting a fixed type for an impossible one.
    Substituting would bias the realized curriculum toward whatever the
    substitute is; renormalizing spreads the impossible type's weight across the
    others in their configured proportions.
    """
    current = exact_turn_spans(new_sessions, "current")
    feasible = set()
    if current:
        feasible.add("single_hop")
        # Do not make a lexical event-time regex the semantic admission gate.
        # Valid temporal scopes can be expressed relationally ("before I moved"),
        # through life stages ("when I was in college"), or by discourse that a
        # finite phrase list cannot enumerate.  The whole-session proposer may
        # abstain when no supported temporal fact exists; Gate A/T remain
        # authoritative over emitted candidates.
        feasible.add("temporal")
    # Retention questions are formed from literal history before any memory
    # sufficiency check. Otherwise a writer omission removes the corresponding
    # question opportunity and the writer silently defines its own exam.
    if raw_retention_evidence_bundles(prefix_sessions, new_sessions):
        feasible.add("retention")
    if multi_hop_available:
        feasible.add("multi_hop")
    return feasible


def sample_stage4_qtype(
    quota: Dict[str, float], rng: random.Random, feasible: set
) -> str:
    """Draw one qtype under the quota, restricted to what this episode supports.

    The realized type is always the drawn type: there is no post-draw degrade,
    so `qtype` never silently differs from what the curriculum asked for.
    """
    weights = {
        qtype: weight for qtype, weight in quota.items()
        if qtype in feasible and weight > 0
    }
    if not weights:
        raise ValueError(
            f"no configured qtype is feasible for this episode (quota "
            f"{sorted(quota)}, feasible {sorted(feasible)})"
        )
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def allocate_stage4_qtypes(
    quota: Dict[str, float],
    feasible: set,
    n_slots: int,
    rng: random.Random,
    capacities: Optional[Dict[str, int]] = None,
) -> list[str]:
    """Allocate a dialog's slots by largest remainder, then shuffle order.

    Independent categorical draws add avoidable curriculum noise and can leave
    a feasible qtype with zero attempts in a dialog.  With the equal four-type
    quota and 16 slots this returns exactly four attempts per feasible type.
    When a type is infeasible, its mass is renormalized over the types the
    episode can actually support. Randomness changes only presentation order,
    never per-dialog counts.
    """
    if n_slots < 0:
        raise ValueError("n_slots must be non-negative")
    if n_slots == 0:
        return []
    capacities = {
        str(qtype): max(0, int(capacity))
        for qtype, capacity in (capacities or {}).items()
    }
    weights = {
        qtype: float(weight) for qtype, weight in quota.items()
        if qtype in feasible
        and float(weight) > 0
        and capacities.get(qtype, n_slots) > 0
    }
    if not weights:
        raise ValueError(
            f"no configured qtype is feasible for this episode (quota "
            f"{sorted(quota)}, feasible {sorted(feasible)})"
        )
    total_capacity = sum(capacities.get(qtype, n_slots) for qtype in weights)
    if total_capacity < n_slots:
        # A deliberately single-type ablation may demand more rollouts than
        # unique evidence bundles. There is no other configured type to receive
        # the remainder, so preserve the requested batch size in that special
        # case. In the normal mixed recipe, uncapped types absorb the slots and
        # a scarce multi-hop opportunity is never duplicated.
        if len(weights) != 1:
            raise ValueError(
                f"qtype capacities provide only {total_capacity} opportunities for "
                f"{n_slots} slots"
            )
        only = next(iter(weights))
        capacities[only] = n_slots
    counts = {qtype: 0 for qtype in weights}
    # Allocate one slot at a time by the largest quota deficit. Unlike clipping
    # a completed largest-remainder allocation, this immediately redistributes
    # a capped type's unused mass without silently relabelling any existing
    # slot. With no capacities it is equivalent to the intended proportional
    # schedule, including exact 4/4/4/4 allocation for the default recipe.
    for slot in range(n_slots):
        active = [
            qtype for qtype in weights
            if counts[qtype] < capacities.get(qtype, n_slots)
        ]
        if not active:
            raise ValueError(f"no qtype capacity remains at slot {slot}")
        qtype = max(
            active,
            key=lambda name: (
                (slot + 1) * weights[name] / sum(weights.values()) - counts[name],
                weights[name],
                name,
            ),
        )
        counts[qtype] += 1
    schedule = [
        qtype for qtype in sorted(counts)
        for _ in range(counts[qtype])
    ]
    rng.shuffle(schedule)
    return schedule


def choose_coverage_target(
    spans: list, usage: Dict[str, int], rng: random.Random, *, current_only: bool = False,
) -> list[str]:
    """Legacy helper retained only for frozen-run/offline comparisons.

    Production generation no longer calls this function: identity-only random
    targeting rejected 898 historical candidates without establishing quality.
    Diversity is measured or selected after generation instead of being a
    mandatory citation constraint.
    """
    candidates = [
        str(span["span_id"]) for span in spans
        if span.get("span_id")
        and (not current_only or span.get("source_kind") == "current")
    ]
    if not candidates:
        raise ValueError("coverage targeting needs at least one eligible evidence span")
    minimum = min(usage.get(span_id, 0) for span_id in candidates)
    least_used = sorted({
        span_id for span_id in candidates if usage.get(span_id, 0) == minimum
    })
    selected = rng.choice(least_used)
    usage[selected] = usage.get(selected, 0) + 1
    return [selected]


def coverage_target_for_qtype(
    qtype: str, spans: list, usage: Dict[str, int], rng: random.Random,
) -> list[str]:
    """Never turn evidence diversity into a semantic generation constraint.

    Historical V68/V93 discarded 898/5,120 outputs solely because a generated
    question did not cite one randomly assigned turn.  The assumption was
    invalid for every qtype: a turn can be an acknowledgement, a question, or
    simply incompatible with the requested temporal/retention task.  Evidence
    views are now qtype-native and diversity remains a post-generation
    selection concern, so no proposer slot has a mandatory span.

    The unused arguments remain for compatibility with frozen snapshots and
    offline tools that compare the old and repaired contracts.
    """
    return []


def stage4_evidence_pool(
    prefix_sessions: list, new_sessions: list, qtype: str, rng: random.Random,
    memory_entries: Optional[list] = None,
) -> Tuple[list, list, int]:
    """Whole-session evidence pool for one non-multi-hop stage-4 episode.

    Returns ``(citable_spans, context_spans, distance)``. Multi-hop is not
    handled here: its pool needs a batched memory-search round-trip and is
    assembled by the trainer.

    Deliberately returns no qtype and has no fallback branch. An infeasible type
    raises, because the caller is expected to have drawn only from
    `feasible_stage4_qtypes` -- so a question's type can never quietly become
    something other than what the quota selected.
    """
    if qtype == "retention":
        bundles = raw_retention_evidence_bundles(prefix_sessions, new_sessions)
        if not bundles:
            raise ValueError(
                "retention needs at least one earlier raw session; "
                "draw from feasible_stage4_qtypes instead"
            )
        bundle = rng.choice(bundles)
        distance = max(bundle["distance_by_span"].values(), default=0)
        return bundle["spans"], bundle["context_spans"], distance

    context = exact_turn_spans(new_sessions, "current")
    if not context:
        raise ValueError(
            "stage4_evidence_pool needs at least one dialogue turn in the new "
            "sessions; an empty evidence pool cannot support any question"
        )
    if qtype == "temporal":
        # Every exact current turn remains citable.  A regex-filtered subset
        # silently erased valid semantic temporal evidence such as "before I
        # moved to Germany".  The model must cite the actual temporal support,
        # and evidence-aware gates reject an undated/session-timestamp question.
        return context, context, 0
    if qtype != "single_hop":
        raise ValueError(f"stage4_evidence_pool does not build {qtype!r} pools")
    return context, context, 0


def exact_turn_spans(sessions: list, source_kind: str) -> list:
    """Represent each raw dialogue turn as one independently citable unit."""
    spans = []
    for session in sessions:
        for turn_index, turn in enumerate(session.get("turns", []), 1):
            spans.append({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{turn_index}",
                "text": f"{turn['speaker']}: {turn['text']}",
                "source_kind": source_kind,
            })
    return spans


def raw_retention_evidence_bundles(
    prefix_sessions: list,
    new_sessions: list,
) -> list[dict]:
    """Build writer-independent retention opportunities from literal history.

    One bundle is one complete earlier session. All its turns remain visible
    and citable, just like the current-session single-hop view; the proposer is
    responsible for choosing a durable declarative fact and may abstain when a
    session contains none. No memory entry, retrieval score, or writer-produced
    summary participates in question formation. Downstream sufficiency and
    solver evaluation then reveal whether the deployed bank actually retained
    the selected fact.
    """
    newest = len(prefix_sessions) + len(new_sessions) - 1
    bundles = []
    for session_index, session in enumerate(prefix_sessions):
        spans = exact_turn_spans([session], "historical")
        if not spans:
            continue
        distance = newest - session_index
        bundles.append({
            "bundle_id": f"retention_raw::{session['session_id']}",
            "session_id": str(session["session_id"]),
            "spans": spans,
            "context_spans": [dict(span) for span in spans],
            "distance_by_span": {
                str(span["span_id"]): distance for span in spans
            },
            "generation_source": "exact_prefix_sessions_only",
            "learned_memory_used_for_generation": False,
        })
    return bundles


def retention_evidence_bundles(
    prefix_sessions: list,
    new_sessions: list,
    memory_entries: Optional[list],
    *,
    context_radius: int = 1,
) -> list[dict]:
    """Build one raw-evidence bundle per provenance-backed memory entry.

    Retention is a property of an existing memory entry, not of a randomly
    selected historical session.  The old pool selected a session first and
    then exposed every provenance turn in it.  That mixed unrelated memories
    and could split a multi-source memory fact across sessions.  Here each
    bundle follows one validated entry's complete raw provenance. Only local
    neighboring turns are visible for reference resolution. Showing the full
    source session made a one-label task contain dozens of attractive but
    uncitable facts; the checkpoint then invented labels for those facts. The
    provenance turns remain the only citable evidence.
    """
    if context_radius < 0:
        raise ValueError("context_radius must be non-negative")
    if not prefix_sessions or not memory_entries:
        return []
    validated, _ = validate_memory_state(memory_entries)
    prefix_spans = exact_turn_spans(prefix_sessions, "historical")
    span_by_id = {span["span_id"]: span for span in prefix_spans}
    session_index = {
        str(session["session_id"]): index
        for index, session in enumerate(prefix_sessions)
    }
    newest = len(prefix_sessions) + len(new_sessions) - 1
    bundles = []
    for memory_id, entry in validated.items():
        source_ids = []
        for source_id in entry.get("source_span_ids", []) or []:
            source_id = str(source_id)
            if source_id in span_by_id and source_id not in source_ids:
                source_ids.append(source_id)
        if not source_ids:
            continue
        citable = [dict(span_by_id[source_id]) for source_id in source_ids]
        context_ids = set()
        for source_id in source_ids:
            match = re.fullmatch(r"(.+):(\d+)", source_id)
            if match is None:
                continue
            session_id, turn_index = match.group(1), int(match.group(2))
            session = prefix_sessions[session_index[session_id]]
            for neighbor in range(
                max(1, turn_index - context_radius),
                min(
                    len(session.get("turns", [])),
                    turn_index + context_radius,
                ) + 1,
            ):
                context_ids.add(f"{session_id}:{neighbor}")
        context = [
            dict(span) for span in prefix_spans
            if str(span["span_id"]) in context_ids
        ]
        distance_by_span = {
            span["span_id"]: newest - session_index[str(span["session_id"])]
            for span in citable
        }
        bundles.append({
            "bundle_id": f"retention::{memory_id}",
            "memory_id": str(memory_id),
            "spans": citable,
            "context_spans": context,
            "distance_by_span": distance_by_span,
        })
    return bundles


def historical_spans_from_retrieved_ids(
    prefix_sessions: list,
    memory_entries: list,
    retrieved_memory_ids: list,
) -> list:
    """Map retrieved memory IDs to their exact raw provenance turns.

    Selection is exclusively the memory server's retrieval output. This helper
    performs no lexical or semantic filtering; it only follows trusted
    ``source_span_ids`` back to raw turns and deduplicates exact turn IDs.
    """
    sessions = {}
    for session in prefix_sessions:
        session_id = str(session.get("session_id", ""))
        if not session_id or session_id in sessions:
            raise ValueError(f"invalid or duplicate prefix session id: {session_id!r}")
        sessions[session_id] = session
    entries, _ = validate_memory_state(memory_entries or [])
    spans, seen = [], set()
    for memory_id in retrieved_memory_ids:
        memory_id = str(memory_id)
        if re.fullmatch(r"m[1-9]\d*", memory_id) is None:
            raise ValueError(f"retrieval returned non-canonical memory id: {memory_id!r}")
        entry = entries.get(memory_id)
        if entry is None:
            raise ValueError(f"retrieval returned unknown memory id: {memory_id!r}")
        for source_id in entry.get("source_span_ids", []) or []:
            match = re.fullmatch(r"(.+):(\d+)", str(source_id))
            if not match:
                raise ValueError(
                    f"memory {memory_id} has invalid source span id: {source_id!r}"
                )
            if str(source_id) in seen:
                continue
            session = sessions.get(match.group(1))
            turn_index = int(match.group(2))
            if session is None or not (1 <= turn_index <= len(session.get("turns", []))):
                raise ValueError(
                    f"memory {memory_id} references unknown source span: {source_id!r}"
                )
            turn = session["turns"][turn_index - 1]
            seen.add(str(source_id))
            spans.append({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": str(source_id),
                "text": f"{turn['speaker']}: {turn['text']}",
                "source_kind": "historical",
                "retrieved_memory_id": str(memory_id),
            })
    return spans


_MULTIHOP_QUERY_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "im",
    "in", "is", "it", "its", "itself", "just", "me", "mine", "my", "myself",
    "no", "not", "of", "on", "or", "our", "ours", "ourselves", "she", "so",
    "that", "the", "their", "theirs", "them", "themselves", "there", "these",
    "they", "this", "those", "to", "too", "us", "was", "we", "well", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
    # Standard function/deictic words that were missing from the original
    # compact stop set.  A summary/raw pair sharing only one of these does not
    # preserve the BM25 retrieval reason in the evidence shown to the proposer.
    "about", "after", "again", "against", "all", "also", "am", "any", "before",
    "between", "both", "can", "could", "each", "few", "further", "get", "getting",
    "give", "given", "go", "going", "got", "into", "last", "less", "like", "more",
    "most", "much", "must", "new", "off", "once", "only", "other", "out", "over",
    "same", "since", "some", "something", "still", "such", "take", "than", "then",
    "through", "time", "times", "under", "until", "up", "very", "way", "while",
    # Conversational glue repeatedly dominated raw-turn BM25 and retrieved
    # unrelated memories merely because the same two speakers were supportive.
    "amazing", "cool", "good", "great", "hey", "hi", "nice", "okay", "really",
    "sure", "thank", "thanks", "thing", "things", "wow", "yeah", "yes",
    # Boilerplate visual nouns occur in nearly every LoCoMo attachment. Keep
    # concrete visual content (waterfall, bicycle, wall, dog, etc.) searchable,
    # but do not let "shared photo of people" manufacture a cross-time link.
    "group", "image", "man", "men", "people", "person", "photo", "photograph",
    "photography", "shared", "woman", "women",
    # Broad social/evaluative themes generated attractive but unsupported
    # cross-time stories in the paired probe. They are not distinctive search
    # anchors; concrete events, objects, places, roles, and times must do the
    # retrieval work.
    "appreciate", "appreciated", "community", "difference", "family", "help",
    "helped", "helping", "impact", "important", "inspire", "inspired",
    "inspiring", "kind", "kindness", "life", "love", "made", "make", "makes",
    "grateful", "gratitude", "making", "meaningful", "memories", "motivate",
    "motivated", "motivating", "people", "positive", "positivity", "support",
    "recently", "rewarding", "seeing", "supported", "supporting", "world",
}

_SHARED_PHOTO_RE = re.compile(r"\[shared photo:.*?\]", re.I | re.S)


def _text_without_shared_photo(text: str) -> str:
    """Remove image-caption terms from retrieval queries, not raw evidence."""
    return _SHARED_PHOTO_RE.sub(" ", str(text or ""))


def multihop_search_queries(current_turns: list) -> list[str]:
    """Build person-plus-distinctive-term queries from exact current turns.

    Searching the raw turn made ubiquitous speaker names and dialogue filler
    sufficient for retrieval. That yielded a nonempty history list for almost
    every acknowledgement and invited the proposer to manufacture a relation.
    Keep the anchor speaker for entity identity, but require at least one
    non-speaker content term. An anchor with no such term produces an empty
    query and therefore no multi-hop opportunity.
    """
    speakers = {
        str(span.get("text", "")).split(":", 1)[0].strip().lower()
        for span in current_turns
        if ":" in str(span.get("text", ""))
    }
    queries = []
    for span in current_turns:
        text = _text_without_shared_photo(span.get("text", ""))
        speaker, content = (text.split(":", 1) + [""])[:2]
        content_tokens = [
            token for token in re.findall(r"\w+", content.lower())
            if len(token) > 2
            and token not in _MULTIHOP_QUERY_STOP
            and token not in speakers
        ]
        if not content_tokens:
            queries.append("")
            continue
        ordered = []
        for token in [speaker.strip().lower(), *content_tokens]:
            if token and token not in ordered:
                ordered.append(token)
        queries.append(" ".join(ordered))
    return queries


def filter_multihop_search_results(
    current_turns: list,
    search_results: list,
    *,
    backend: str = "bm25",
) -> list[list[dict]]:
    """Require an exact distinctive content bridge for a BM25 opportunity.

    For BM25 this filters retrieval candidates, not generated questions: it
    makes the lexically retrieved history accountable to the current anchor
    without pretending that overlap proves a semantic relation. Dense/hybrid
    retrieval is deliberately not forced through a lexical-overlap assumption;
    its semantic ranker supplies the relevance relation. In every backend an
    empty/filler-only current query remains ineligible. Gate A still decides
    whether the generated composition is supported.
    """
    if len(search_results or []) != len(current_turns or []):
        raise ValueError("multi-hop search results must align one-to-one with current turns")
    queries = multihop_search_queries(current_turns)
    speakers = {
        str(span.get("text", "")).split(":", 1)[0].strip().lower()
        for span in current_turns
        if ":" in str(span.get("text", ""))
    }
    filtered = []
    for query, hits in zip(queries, search_results):
        if not query:
            filtered.append([])
            continue
        if backend in {"dense", "hybrid"}:
            filtered.append(list(hits))
            continue
        if backend != "bm25":
            raise ValueError(f"unknown multi-hop retrieval backend: {backend!r}")
        query_terms = {
            token for token in query.split()
            if token not in speakers and token not in _MULTIHOP_QUERY_STOP
        }
        kept = []
        for hit in hits:
            document = hit.get("document", hit) if isinstance(hit, dict) else {}
            fact_terms = {
                token for token in re.findall(
                    r"\w+",
                    _text_without_shared_photo(
                        document.get("fact", document.get("text", ""))
                    ).lower(),
                )
                if len(token) > 2
                and token not in speakers
                and token not in _MULTIHOP_QUERY_STOP
            }
            if query_terms.intersection(fact_terms):
                kept.append(hit)
        filtered.append(kept)
    return filtered


def multihop_evidence_bundles(
    prefix_sessions: list,
    memory_entries: list,
    current_turns: list,
    search_results: list,
    *,
    per_query_memory_limit: Optional[int] = None,
    current_context_radius: int = 1,
) -> list[dict]:
    """Build one compact candidate opportunity per current-query/search-hit pair.

    Each current turn was historically searched independently, but all results
    were rank-interleaved into one roughly 55-turn prompt.  That erased which
    history was retrieved for which current fact and let the proposer ignore
    history entirely. The first repair still put every top-k hit for one query
    into a 10-turn average prompt; the trained checkpoint then cherry-picked
    unrelated facts and only 2/12 paired probes passed Gate A+MH. A bundle now
    consists of one searched current anchor plus its local same-session group
    and the raw provenance of exactly one retrieved memory entry.

    Bundles are emitted rank-interleaved: every query's rank-1 pair appears
    before any rank-2 pair. Thus a four-slot multi-hop allocation explores four
    strong, distinct current/history opportunities instead of the first
    anchor's top four memories. Only the turn that actually issued the search
    is citable on the current side. Local neighbors remain visible as [--]
    context for resolving a referent, but cannot be used to invent a relation
    to history that retrieval never linked. Every neighboring turn is searched
    independently and receives its own citable-anchor bundle when substantive.
    """
    if current_context_radius < 0:
        raise ValueError("current_context_radius must be non-negative")
    if not memory_entries or not current_turns:
        return []
    if len(search_results or []) != len(current_turns or []):
        raise ValueError(
            "multi-hop search results must align one-to-one with current turns"
        )
    per_query_ids = [
        deduplicate_retrieved_memory_ids([hits], limit=per_query_memory_limit)
        for hits in search_results
    ]
    query_terms_by_anchor = []
    current_speakers = {
        str(span.get("text", "")).split(":", 1)[0].strip().lower()
        for span in current_turns if ":" in str(span.get("text", ""))
    }
    for query in multihop_search_queries(current_turns):
        query_terms_by_anchor.append([
            term for term in query.split()
            if term not in current_speakers and term not in _MULTIHOP_QUERY_STOP
        ])
    bundles = []
    seen_pairs = set()
    max_rank = max((len(ids) for ids in per_query_ids), default=0)
    for rank in range(max_rank):
        for anchor_index, (anchor, memory_ids) in enumerate(
            zip(current_turns, per_query_ids)
        ):
            if rank >= len(memory_ids):
                continue
            memory_id = memory_ids[rank]
            pair_key = (str(anchor["span_id"]), memory_id)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            historical = historical_spans_from_retrieved_ids(
                prefix_sessions, memory_entries, [memory_id]
            )
            if not historical:
                continue
            left = max(0, anchor_index - current_context_radius)
            right = min(
                len(current_turns), anchor_index + current_context_radius + 1
            )
            local_current = [
                dict(span) for span in current_turns[left:right]
                if str(span.get("session_id")) == str(anchor.get("session_id"))
            ]
            if not any(
                span.get("span_id") == anchor.get("span_id")
                for span in local_current
            ):
                local_current.append(dict(anchor))
            spans = [dict(anchor)] + [dict(span) for span in historical]
            bundles.append({
                "bundle_id": (
                    f"multihop::{anchor['span_id']}::{memory_id}::rank{rank + 1}"
                ),
                "anchor_span_id": str(anchor["span_id"]),
                "search_rank": rank + 1,
                "spans": spans,
                "current_context_spans": local_current,
                "retrieved_memory_ids": [memory_id],
                "retrieved_memory_candidate_count": len(memory_ids),
                # The terms that justified searching this anchor, after all
                # participant speaker names and filler were removed.  The raw
                # provenance fidelity check below must preserve at least one.
                "search_query_terms": list(query_terms_by_anchor[anchor_index]),
            })
    return bundles


def filter_multihop_bundles_by_raw_bridge(
    bundles: list[dict], *, backend: str = "bm25",
) -> list[dict]:
    """Keep a summary-retrieved BM25 link only when raw evidence preserves it.

    The memory server searches writer-produced fact summaries, but the proposer
    and its gates correctly operate on exact raw provenance.  A summary can add
    a convenient noun, resolve an unstated referent, or paraphrase a photo; in
    the historical pipeline that made two raw turns look related even though
    the lexical reason for retrieval was absent from the evidence actually
    shown.  For BM25, require at least one of the same distinctive terms on the
    current anchor and the retrieved raw provenance.  This is an evidence-view
    fidelity check, not a claim that lexical overlap proves semantic coherence;
    the proposer may still abstain and Gate A still audits the result.

    Dense/hybrid retrieval is semantic rather than lexical, so it is preserved
    without imposing this BM25-specific assumption.
    """
    if backend in {"dense", "hybrid"}:
        return [dict(bundle) for bundle in bundles]
    if backend != "bm25":
        raise ValueError(f"unknown multi-hop retrieval backend: {backend!r}")
    filtered = []
    for bundle in bundles:
        spans = list(bundle.get("spans") or [])
        current = [span for span in spans if span.get("source_kind") == "current"]
        historical = [span for span in spans if span.get("source_kind") != "current"]
        speakers = {
            str(span.get("text", "")).split(":", 1)[0].strip().lower()
            for span in spans if ":" in str(span.get("text", ""))
        }

        def terms(selected: list[dict]) -> set[str]:
            return {
                token
                for span in selected
                for token in re.findall(
                    r"\w+", _text_without_shared_photo(span.get("text", "")).lower()
                )
                if len(token) > 2
                and token not in speakers
                and token not in _MULTIHOP_QUERY_STOP
            }

        current_terms = set(bundle.get("search_query_terms") or terms(current))
        bridge_terms = sorted(current_terms.intersection(terms(historical)))
        if not bridge_terms:
            continue
        kept = dict(bundle)
        kept["raw_bridge_terms"] = bridge_terms
        filtered.append(kept)
    return filtered


def frontier_multihop_bundles(bundles: list[dict]) -> list[dict]:
    """Keep the best available search rank while preserving query diversity.

    Per-hit bundles expose lower retrieval ranks for audit, but feeding all of
    them into a four-slot proposer schedule would eventually prefer weak
    rank-8 pairs merely because the list is long. Production generation uses
    every current query's best surviving hit; later ranks remain available in
    artifacts/offline probes and become the frontier only if no rank-1 pair
    survives filtering.
    """
    if not bundles:
        return []
    best_rank = min(int(bundle.get("search_rank", 1)) for bundle in bundles)
    return [
        bundle for bundle in bundles
        if int(bundle.get("search_rank", 1)) == best_rank
    ]


def deduplicate_retrieved_memory_ids(search_results: list, limit: Optional[int] = None) -> list:
    """Rank-interleave batched search results and deduplicate exact memory IDs.

    Every query contributes its rank-1 result before any query contributes its
    rank-2 result.  This keeps a global cap from being consumed entirely by the
    earliest current-session turns.  No scores are combined and no semantic
    reranking or length-based selection is performed.
    """
    if limit is not None and limit <= 0:
        return []
    query_results = search_results or []
    if not isinstance(query_results, list) or any(
        not isinstance(hits, list) for hits in query_results
    ):
        raise ValueError("malformed batched memory search results")
    retrieved, seen = [], set()
    max_rank = max((len(hits) for hits in query_results), default=0)
    for rank in range(max_rank):
        for query_hits in query_results:
            if rank >= len(query_hits):
                continue
            hit = query_hits[rank]
            document = hit.get("document", hit) if isinstance(hit, dict) else {}
            memory_id = str(document.get("id", "")).strip()
            if re.fullmatch(r"m[1-9]\d*", memory_id) is None:
                raise ValueError(
                    f"memory search returned invalid entry id: {memory_id!r}"
                )
            if memory_id not in seen:
                seen.add(memory_id)
                retrieved.append(memory_id)
                if limit is not None and len(retrieved) >= limit:
                    return retrieved
    return retrieved


def build_proposer_row(
    window_id: str, stream_id: str, qtype: str, spans: list, index: int,
    memory_text: Optional[str] = None, context_spans: Optional[list] = None,
    composition_mode: str = "evidence_driven",
    required_evidence_ids: Optional[list[str]] = None,
) -> dict:
    """RLHFDataset-compatible row for one proposer generation prompt.

    ``memory_text`` is retained as a compatibility argument but deliberately
    not rendered. Earlier stage-4 prompts prepended ``[mN]`` memory entries to
    a citable ``[EN]`` conversation. The proposer then cited the visually
    adjacent memory ids (especially for temporal questions), even though every
    parser/gate accepts only E labels. Retention feasibility is already derived
    from M_k provenance before this function is called, and post-write
    actionability is tested downstream, so the summarized bank adds no needed
    information here and only leaks a second citation namespace.

    context_spans: the full set of turns to SHOW, of which ``spans`` is the
    citable subset -- required for every WHOLE_SESSION_QTYPES type. Multi-hop
    builds its own small two-part query-linked view.
    """
    required_evidence_ids = list(required_evidence_ids or [])
    available_span_ids = {str(span["span_id"]) for span in spans}
    if not set(required_evidence_ids) <= available_span_ids:
        raise ValueError(
            "required coverage evidence is outside the citable pool: "
            f"{sorted(set(required_evidence_ids) - available_span_ids)}"
        )
    if qtype == "multi_hop":
        if composition_mode not in MULTIHOP_COMPOSITION_REQUIREMENTS:
            raise ValueError(f"unknown multi-hop composition mode {composition_mode!r}")
        labels = evidence_label_map(spans)
        current = [span for span in spans if span.get("source_kind") == "current"]
        historical = [span for span in spans if span.get("source_kind") != "current"]
        current_view = list(context_spans) if context_spans is not None else current
        if not {span["span_id"] for span in current} <= {
            span["span_id"] for span in current_view
        }:
            raise ValueError(
                "multi-hop current context must contain every citable current span"
            )
        prompt = MULTIHOP_PROMPT.format(
            composition_requirement=MULTIHOP_COMPOSITION_REQUIREMENTS[composition_mode],
            coverage_requirement=_coverage_requirement(required_evidence_ids, labels),
            current=render_evidence_pool(current_view, labels) or "(empty)",
            historical=render_labeled_spans(historical, labels) or "(empty)",
            valid_labels=", ".join(f"[{label}]" for label in labels),
            response_example=_response_example(labels, qtype, spans),
        )
    elif context_spans is None:
        raise ValueError(
            f"qtype {qtype!r} needs context_spans: every non-multi-hop proposer "
            "prompt shows the whole session and has the proposer cite its own "
            "evidence out of it"
        )
    else:
        labels = evidence_label_map(spans)
        prompt = SESSION_PROMPT.format(
            instruction=WHOLE_SESSION_INSTRUCTIONS[qtype],
            coverage_requirement=_coverage_requirement(required_evidence_ids, labels),
            qtype_rules=QTYPE_GENERATION_RULES[qtype],
            derived_hints=(
                temporal_generation_hints(spans, labels)
                if qtype == "temporal"
                else "DERIVED HINTS: none; select only facts stated in the citable turns."
            ),
            pool=render_evidence_pool(context_spans, labels) or "(empty)",
            valid_labels=", ".join(f"[{label}]" for label in labels),
            response_example=_response_example(labels, qtype, spans),
        )
    return {
        "data_source": "memsp_proposer",
        "prompt": [
            {"role": "system", "content": PROPOSER_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "ability": "question-proposing",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
        "extra_info": {
            "index": index,
            "window_id": window_id,
            "stream_id": stream_id,
            "qtype": qtype,
            "composition_mode": composition_mode if qtype == "multi_hop" else None,
            "required_evidence_ids": required_evidence_ids,
            "need_tools_kwargs": False,
        },
    }


def parse_candidate_details(
    text: str,
    qtype: Optional[str] = None,
    allowed_evidence_ids: Optional[set] = None,
    evidence_label_map: Optional[Dict[str, str]] = None,
    require_evidence: Optional[bool] = None,
) -> Tuple[Optional[str], Optional[str], list]:
    """Accept only the exact prompted JSON object; never extract or coerce it.

    ``evidence_label_map`` resolves the dense ``E#`` labels the multi-hop prompt
    prints back to exact span IDs. When supplied, the emitted labels must all
    be keys of that map and the returned evidence IDs are the mapped span IDs,
    so every downstream gate and artifact keeps working on span IDs unchanged.
    When it is ``None`` the citation alphabet stays the raw span IDs, which is
    what the offline factory path and the older tests exercise.

    ``require_evidence`` selects the three-field schema. It defaults to
    multi-hop only, so the offline factory's excerpt prompts (which ask for two
    fields) keep parsing unchanged; the whole-session prompts pass it
    explicitly. Multi-hop still needs two citations, everything else one --
    see `min_evidence_ids`.
    """
    if require_evidence is None:
        require_evidence = qtype == "multi_hop"
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None, None, []
    if not isinstance(obj, dict) or "question" not in obj or "answer" not in obj:
        return None, None, []
    evidence_ids = []
    if require_evidence:
        if set(obj) != {"evidence_ids", "question", "answer"}:
            return None, None, []
        raw_ids = obj.get("evidence_ids")
        if not isinstance(raw_ids, list) or len(raw_ids) < min_evidence_ids(qtype):
            return None, None, []
        if any(not isinstance(value, str) or not value.strip() for value in raw_ids):
            return None, None, []
        evidence_ids = [value.strip() for value in raw_ids]
        if len(set(evidence_ids)) != len(evidence_ids):
            return None, None, []
        if evidence_label_map is not None:
            if not set(evidence_ids) <= set(evidence_label_map):
                return None, None, []
            evidence_ids = [evidence_label_map[label] for label in evidence_ids]
            # Two distinct labels must not alias the same underlying turn.
            if len(set(evidence_ids)) != len(evidence_ids):
                return None, None, []
        if allowed_evidence_ids is not None and not set(evidence_ids) <= allowed_evidence_ids:
            return None, None, []
    elif set(obj) != {"question", "answer"}:
        return None, None, []
    q, a = obj["question"], obj["answer"]
    if not isinstance(q, str) or not isinstance(a, str):
        return None, None, []
    q, a = q.strip(), a.strip()
    if q and a and not answer_phrase_occurs_in_question(q, a):
        return q, a, evidence_ids
    return None, None, []


def answer_phrase_occurs_in_question(question: str, answer: str) -> bool:
    """Detect exact answer-phrase leakage without rejecting morphology.

    Raw substring matching treated ``art`` as leaked by ``artistic`` and short
    entity names as leaked inside unrelated longer tokens. Whitespace-normalized
    phrase boundaries retain the mechanical no-answer-copy contract without
    turning shared stems into a lexical semantic rule.
    """
    normalized_question = " ".join(str(question or "").casefold().split())
    normalized_answer = " ".join(str(answer or "").casefold().split())
    return bool(
        normalized_answer
        and re.search(
            rf"(?<!\w){re.escape(normalized_answer)}(?!\w)",
            normalized_question,
        )
    )


def candidate_is_explicit_abstention(text: str) -> bool:
    """Recognize the exact no-valid-question response promised by the prompt.

    Abstention is different from malformed JSON.  The proposer is explicitly
    instructed to return this object when an assigned evidence view cannot
    support a valid task, so treating it as an invalid-output penalty makes the
    prompt and reward contract contradict one another.
    """
    try:
        obj = json.loads(str(text).strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return (
        isinstance(obj, dict)
        and set(obj) == {"evidence_ids", "question", "answer"}
        and obj.get("evidence_ids") == []
        and obj.get("question") == ""
        and obj.get("answer") == ""
    )


def proposer_format_contract_violation(question: str, answer: str) -> Optional[str]:
    """Return only literal leaks of prompt-local protocol identifiers.

    Semantic wording such as references to conversations or speech acts is not
    rejected here. Historical generations contain legitimate and illegitimate
    instances of both, so deciding from a regex would introduce an unaudited
    lexical gate rather than verify the candidate against its evidence.
    """
    # Reject an actual prompt-local citation reference, not every occurrence
    # of a token such as E3 (which can be a road, product, or entity name).
    if re.search(
        r"\[(?:A|C|E|N)\d+\]|"
        r"\b(?:answer|evidence|excerpt|label|node|turn)\s+(?:A|C|E|N)\d+\b",
        f"{question}\n{answer}",
        re.I,
    ):
        return "forbidden_evidence_label_reference"
    # These phrases refer to the temporary numbered evidence view, not to the
    # underlying conversation.  Keep this narrow so real entities such as the
    # E3 road remain legal and semantic wording stays with the model gates.
    if re.search(
        r"\b(?:first|second|third|last|both|provided|preceding|following)\s+"
        r"(?:evidence\s+)?(?:excerpt|passage|snippet)s?\b",
        f"{question}\n{answer}",
        re.I,
    ):
        return "forbidden_excerpt_reference"
    if re.search(
        r"\[(?:name|person|speaker|subject|entity|pronoun)\]|"
        r"\{(?:name|person|speaker|subject|entity|pronoun)\}",
        f"{question}\n{answer}",
        re.I,
    ):
        return "unresolved_template_placeholder"
    # Do not blacklist apparent placeholder words by answer string alone.
    # ``It`` and ``Unknown`` can be real titles or names; whether ``that thing``
    # is locally resolved requires the cited evidence and question. The prompt
    # discourages unresolved values and the evidence-aware gates decide them.
    return None


def parse_candidate(text: str, qtype: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    q, a, _ = parse_candidate_details(text, qtype=qtype)
    return q, a


def gate_candidate(
    factory: Factory,
    sessions: list,
    stream_id: str,
    q: str,
    a: str,
    spans: list,
    qtype: str,
    rng: random.Random,
    skip_dedup: bool = False,
    enable_gate_q: bool = False,
    enable_gate_mh: bool = False,
    gate_a_hard_reject: bool = True,
    gate_b_hard_reject: bool = True,
    gate_t_hard_reject: bool = True,
    gate_ab_joint_contradiction_hard_reject: bool = False,
    precomputed_gate_a: Optional[dict] = None,
    precomputed_gate_b: Optional[dict] = None,
    precomputed_gate_c: Optional[dict] = None,
    precomputed_gate_mh: Optional[dict] = None,
    gate_c_hard_reject: bool = True,
) -> dict:
    """Run gates A-C on a parsed candidate (gate D separately: shared buffer).

    Mirrors Factory.process_window minus generation. Returns
    {valid, q, a, qtype, reject_stage, relabeled} with (q, a) possibly
    relabeled to the latest state by gate B.

    enable_gate_q (2026-07-27, user-directed experiment; disabled by default
    2026-08-04): gate_Q is a subjective LLM-taste audit (atomic/unambiguous/
    lexical-anchors) rather than a functional test against evidence or
    solvability. Read the actual Skill-Self-Play paper (arXiv 2607.22529)
    directly: its validity gate is schema_compliant AND contract_valid (both
    deterministic/code-based) AND probe_consistent (K solver rollouts
    converge on the proposer's claimed answer -- empirical, tracks the
    CURRENT policy, not a frozen judge's opinion). SSP has zero LLM-judge
    taste-audit gates. gate_Q was also the dominant rejection reason
    (26-40% of attempts, uneven across qtypes -- crashed temporal valid_rate
    to 9% and multi_hop to 0% in some steps) and the largest driver of
    judge-call wall-clock cost (qproposer_gates: 40-51% of every step).
    Default False as of 2026-08-04 (see `w3_no_gate_q_current` /
    `w3_gate_disabled` in program.md for the evidence); set True only to
    reproduce a pre-2026-08-04 recipe.

    enable_gate_mh (2026-08-04, same rationale): gate_MH tests whether the
    proposer's multi_hop LABEL is accurate (leave-one-out: is the answer
    still derivable from one span alone), not whether the answer is correct
    or the question solvable -- a qualitative/labeling check, not a
    sufficiency/correctness one. A mislabeled question is already
    self-correcting via the downstream difficulty-shaped reward (a trivially
    single-hop question disguised as multi_hop gets solved too easily and
    scores low). Default False as of 2026-08-04; set True to restore it.

    precomputed_gate_b / precomputed_gate_c (2026-08-07, same rationale as
    precomputed_gate_a below): empirical self-play alternatives to gate_B's
    and gate_C's LLM-judge calls, computed alongside precomputed_gate_a in
    one combined batched pass by the caller (memsp_ray_trainer.py's
    `_solver_verify_gates_abc`). When provided, used INSTEAD of
    `factory.gate_b_details`/`factory.gate_c`. Gate_B's precomputed dict is
    treated as pass/reject only (`{"passed": bool, ...}`) -- the live path
    already discarded the judge version's "relabeled" verdict as a
    rejection (a judge-authored correction is not proposer output), so
    gate_B was already effectively binary here; this preserves that exactly
    while dropping the correction capability that was never actually used.

    ``gate_a_hard_reject=False`` keeps the current-policy direct-evidence
    attempt as a support audit but does not let one brittle answer-string
    comparison veto the candidate. The proposer's cited spans remain the
    provenance carried downstream; functional gates B/C/MH and the actual
    solver reward still evaluate the question in full self-play.

    ``gate_b_hard_reject=False`` likewise records the current-policy
    whole-history consistency attempt without letting the same brittle
    answer-string comparison become a second veto.  This is intentionally
    independent of gate A so both views remain separately observable.

    When both individual gates are soft, the optional joint-contradiction
    check retains one narrow hard failure: both evidence views produced
    contract-valid, mutually matching answers with zero overlap against the
    proposer's answer.  Empty verifier outputs and merely low-F1 paraphrases
    are inconclusive, not rejections.
    """
    rec = {
        "valid": False, "q": q, "a": a, "qtype": qtype,
        "reject_stage": None, "relabeled": False,
        "gates": {},
    }

    format_violation = proposer_format_contract_violation(q, a)
    if format_violation is not None:
        rec["gates"]["format"] = {
            "passed": False, "reason": format_violation,
        }
        rec["reject_stage"] = "gate_format"
        return rec
    rec["gates"]["format"] = {"passed": True}

    # Grounding gates answer "is this in the raw text?" but not "is this a
    # well-posed, atomic, searchable task for a solver that sees only memory?"
    if enable_gate_q:
        # Preserve compatibility with specialized factories that override only
        # the boolean method, while recording full production votes/rationales.
        if type(factory).gate_q is not Factory.gate_q:
            gate_q = {
                "passed": bool(factory.gate_q(q, a, spans, qtype=qtype)),
                "implementation": "boolean_override",
            }
        else:
            gate_q = factory.gate_q_details(q, a, spans, qtype=qtype)
        rec["gates"]["Q_solver_view"] = gate_q
        if not gate_q["passed"]:
            rec["reject_stage"] = "gate_Q"
            return rec
    else:
        rec["gates"]["Q_solver_view"] = {
            "passed": None, "skipped": True, "reason": "disabled_by_config"
        }

    evidence_ids = {sp["span_id"] for sp in spans}
    distractor_spans = sample_distractors(sessions, evidence_ids, rng, factory.distractors)
    # Time precision is an answer contract, not a qtype privilege. A multi-hop
    # candidate can contain a temporal clause ("what ... and when ...") and
    # previously bypassed Gate T merely because its outer label was multi_hop.
    temporal_violation = (
        temporal_answer_contract_violation(a, spans)
        if qtype == "temporal" or question_requests_time(q) else None
    )
    if temporal_violation is not None:
        rec["gates"]["T_absolute_answer"] = {
            "passed": False, "reason": temporal_violation
        }
        rec["gate_t_shadow_failed"] = True
        rec["gate_t_hard_reject_enabled"] = bool(gate_t_hard_reject)
        if gate_t_hard_reject:
            rec["reject_stage"] = "gate_T"
            return rec
    else:
        rec["gates"]["T_absolute_answer"] = {"passed": True}
        rec["gate_t_shadow_failed"] = False
        rec["gate_t_hard_reject_enabled"] = bool(gate_t_hard_reject)
    # precomputed_gate_a (2026-08-04): an empirical alternative to the LLM-judge
    # grounding call, matching Search Self-Play's actual RAG-verification
    # mechanism (arXiv 2510.18821, the paper this repo is built on) -- have the
    # CURRENT SOLVER POLICY actually attempt the question given only the
    # candidate's own cited evidence spans, instead of
    # asking a separate frozen judge model for its opinion. Computed in one
    # batched pass by the caller (memsp_ray_trainer.py's
    # _solver_verify_gates_abc, combined with gates B/C's own episodes into
    # one Ray/SGLang round trip) since solver generation must be batched,
    # not threaded per-candidate like the judge calls here. When provided, this
    # branch is used INSTEAD of the judge call; reduces judge dependency, the
    # stated goal, and directly tests "is this solvable" empirically rather
    # than via opinion.
    gate_a = dict(
        precomputed_gate_a
        if precomputed_gate_a is not None
        else factory.gate_a_details(q, a, list(spans), distractor_spans, rng)
    )
    gate_a.setdefault("semantic_role", "typed_quality_and_direct_evidence_support")
    rec["gates"]["A_grounding"] = gate_a
    rec["gate_a_hard_reject_enabled"] = bool(gate_a_hard_reject)
    rec["gate_a_shadow_failed"] = bool(not gate_a.get("passed"))
    # Recorded for EVERY candidate that reaches gate A, pass or fail, so
    # `qprop/solver_verified_frac` measures verification coverage. Solver
    # verification degrades to the judge silently and per-candidate (a
    # memory-server write error, or an exception anywhere in the batched pass),
    # and without this a step where every candidate fell back to a frozen
    # judge's opinion is indistinguishable from one where none did.
    rec["gate_a_source"] = (
        "solver_verification" if precomputed_gate_a is not None else "gate_A_verifier"
    )
    if gate_a.get("passed") is None and gate_a_hard_reject:
        rec["selection_stage"] = "gate_A_verification_inconclusive"
        rec["verification_inconclusive"] = True
        rec["verification_inconclusive_stage"] = "gate_A"
        return rec
    if gate_a.get("passed") is False and gate_a_hard_reject:
        rec["reject_stage"] = "gate_A"
        return rec
    # Verifier-derived support for live questions. This is useful provenance,
    # but unlike benchmark evidence it is not treated as infallible gold.
    proposer_span_ids = [str(span["span_id"]) for span in spans]
    verified_supporting_ids = list(gate_a.get("supporting_span_ids", []))
    rec["evidence_span_ids"] = verified_supporting_ids or proposer_span_ids
    rec["evidence_source"] = (
        "proposer_citation_gate_a_shadow"
        if not gate_a.get("passed")
        else "proposer_citation_gate_a_inconclusive"
        if gate_a.get("candidate_verdict") == "inconclusive"
        else "solver_verification"
        if precomputed_gate_a is not None
        else "gate_A_verifier"
    )

    # Multi-hop / cross-time must genuinely need both spans (leave-one-out).
    # Do not silently turn failed hard-question attempts into easy questions;
    # that lets the proposer satisfy its quota without learning composition.
    if enable_gate_mh and qtype == "multi_hop" and len(spans) >= 2:
        if precomputed_gate_mh is not None:
            gate_mh = precomputed_gate_mh
        elif type(factory).gate_mh_necessity is not Factory.gate_mh_necessity:
            gate_mh = {
                "passed": bool(factory.gate_mh_necessity(
                    q, a, list(spans), distractor_spans, rng
                )),
                "implementation": "boolean_override",
            }
        else:
            gate_mh = factory.gate_mh_necessity_details(
                q, a, list(spans), distractor_spans, rng
            )
        rec["gates"]["MH_necessity"] = gate_mh
        gate_mh.setdefault(
            "semantic_role", "leave_one_out_necessity_not_semantic_coherence"
        )
        rec["gate_mh_source"] = (
            "solver_verification"
            if precomputed_gate_mh is not None else "gate_MH_verifier"
        )
        if gate_mh.get("passed") is None:
            rec["selection_stage"] = "gate_MH_verification_inconclusive"
            rec["verification_inconclusive"] = True
            rec["verification_inconclusive_stage"] = "gate_MH"
            return rec
        if gate_mh.get("passed") is False:
            rec["reject_stage"] = "gate_MH"
            return rec
    elif not enable_gate_mh:
        rec["gates"]["MH_necessity"] = {
            "passed": None, "skipped": True, "reason": "disabled_by_config"
        }
    else:
        rec["gates"]["MH_necessity"] = {
            "passed": None, "skipped": True, "reason": "not_multi_hop"
        }

    gate_b = dict(
        precomputed_gate_b if precomputed_gate_b is not None
        else factory.gate_b_details(q, a, spans, sessions, rng)
    )
    gate_b.setdefault("semantic_role", "full_corpus_consistency")
    # Keep the historical artifact key for compatibility with existing ledgers;
    # the semantic_role above states what the repaired gate actually measures.
    rec["gates"]["B_uniqueness"] = gate_b
    rec["gate_b_hard_reject_enabled"] = bool(gate_b_hard_reject)
    rec["gate_b_shadow_failed"] = bool(
        not gate_b.get("passed")
        if precomputed_gate_b is not None
        else gate_b.get("verdict") in {"reject", "relabeled"}
    )
    rec["gate_ab_joint_contradiction_hard_reject_enabled"] = bool(
        gate_ab_joint_contradiction_hard_reject
    )
    rec["gate_ab_joint_contradiction"] = bool(
        gate_b.get("gate_ab_joint_contradiction", False)
    )
    # Same coverage-tracking convention as evidence_source/gate_a_source
    # below: lets qprop/gate_b_verified_frac distinguish "self-play ran"
    # from "fell back to a configured judge" without inferring it from dict
    # shape.
    rec["gate_b_source"] = (
        "solver_verification" if precomputed_gate_b is not None else "gate_B_verifier"
    )
    if precomputed_gate_b is not None:
        # Empirical self-play check is pass/reject only -- see docstring.
        if gate_b.get("passed") is None and gate_b_hard_reject:
            rec["selection_stage"] = "gate_B_verification_inconclusive"
            rec["verification_inconclusive"] = True
            rec["verification_inconclusive_stage"] = "gate_B"
            return rec
        if gate_b.get("passed") is False and gate_b_hard_reject:
            rec["reject_stage"] = "gate_B"
            return rec
    else:
        verdict, q2, a2 = (
            gate_b["verdict"], gate_b["question"], gate_b["answer"]
        )
        if verdict == "reject" and gate_b_hard_reject:
            rec["reject_stage"] = "gate_B"
            return rec
        if verdict == "relabeled" and gate_b_hard_reject:
            # A correction is evidence that the emitted candidate was wrong.  Do
            # not train on a judge-authored replacement as if the proposer wrote it.
            rec["reject_stage"] = "gate_B"
            return rec

    if (
        gate_ab_joint_contradiction_hard_reject
        and rec["gate_ab_joint_contradiction"]
    ):
        rec["reject_stage"] = "gate_AB_contradiction"
        return rec

    if precomputed_gate_c is not None:
        gate_c = precomputed_gate_c
    elif type(factory).gate_c is not Factory.gate_c:
        gate_c = {
            "passed": bool(factory.gate_c(q, a)),
            "implementation": "boolean_override",
        }
    else:
        gate_c = factory.gate_c_details(q, a)
    gate_c = dict(gate_c)
    gate_c.setdefault("semantic_role", "no_memory_public_prior_answerability")
    rec["gates"]["C_memory_necessity"] = gate_c
    rec["gate_c_source"] = (
        "solver_verification" if precomputed_gate_c is not None else "gate_C_verifier"
    )
    rec["gate_c_hard_reject_enabled"] = bool(gate_c_hard_reject)
    rec["gate_c_shadow_failed"] = gate_c.get("passed") is not True
    if gate_c.get("passed") is None and gate_c_hard_reject:
        rec["selection_stage"] = "gate_C_verification_inconclusive"
        rec["verification_inconclusive"] = True
        rec["verification_inconclusive_stage"] = "gate_C"
        return rec
    if gate_c.get("passed") is False and gate_c_hard_reject:
        rec["reject_stage"] = "gate_C"
        return rec

    if not skip_dedup and not factory.gate_d(stream_id, q):
        rec["gates"]["D_novelty"] = {"passed": False}
        rec["reject_stage"] = "gate_D"
        return rec
    rec["gates"]["D_novelty"] = {
        "passed": None if skip_dedup else True,
        "deferred": bool(skip_dedup),
    }

    review_reasons = [
        label for label, failed in (
            ("A_grounding", rec.get("gate_a_shadow_failed", False)),
            ("B_full_corpus", rec.get("gate_b_shadow_failed", False)),
            ("T_relative_time", rec.get("gate_t_shadow_failed", False)),
            ("C_no_memory", rec.get("gate_c_shadow_failed", False)),
        )
        if failed
    ]
    rec["shadow_review_reasons"] = review_reasons
    rec["review_required"] = bool(review_reasons)
    # Soft means "not declared semantically invalid," not "safe supervision."
    # Quarantine unresolved rows from writer/solver/proposer updates while
    # preserving their question, evidence, and verifier outputs for explicit
    # offline review.
    rec["eligible_for_role_training"] = not review_reasons
    rec["valid"] = True
    return rec
