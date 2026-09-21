"""M7 (stage 3): in-loop trainable question proposer.

The proposer seat joins the self-play game: the POLICY generates questions from
qtype-specific raw-evidence views during training (replacing the frozen offline factory of M3), gates
A-D verify them in-loop, and the proposer is rewarded by the intermediate difficulty
of its accepted questions measured on the SAME step's solver outcomes — SSP's
minimax surrogate r = 4*s*(1-s), zero at s=0 and s=1, maximal at s=0.5.

Gates A/B/C/MH are run by the CURRENT policy in one batched pass in the
trainer and passed in as precomputed results; there is no external judge. Prompts: atomic/temporal questions see
the current session, and cross-time multi-hop sees a small query-linked
current/history bundle. Every live prompt has the proposer cite the turns it
used.
There is no offline pool anymore (removed 2026-07-27, user directive): a dialog
with zero valid candidates contributes no questions at all -- see
grouped_stage4_question_sources in memsp_ray_trainer.py.

Retention is not live-generated (removed 2026-09-04, user directive): a
freshly-generated retention question tests a fact the CURRENT writer
candidates structurally cannot influence if it was already lost upstream,
a real causal-credit problem GRPO's own group-mean-centering does not fix
when candidates diverge for reasons unrelated to that fact. Retention
testing is instead filled by resampling previously-verified live proposer
questions from a growing reservoir, filtered to current pre-write
answerability -- see memsp_ray_trainer.py.
"""

import hashlib
import json
import random
import re
from datetime import timedelta
from typing import Dict, Iterable, Optional, Sequence, Tuple

from dateutil import parser as date_parser

from quarl.memsp.question_factory import Factory
from quarl.memsp.stage2_prompts import validate_memory_state

PROPOSER_SYSTEM = (
    "You are the question proposer: your job is to write a single grounded question, testable "
    "against evidence you are shown directly (no search tool in this role), about a specific "
    "person's durable long-term-memory facts. Target the underlying event, state, preference, "
    "plan, relationship, possession, location, or temporal change—not dialogue wording or a "
    "conversational act such as what someone said, told, asked, thanked, or promised."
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
# widen what counts as valid evidence.
#
# 2026-09-04: retention removed from live generation entirely (user directive
# -- a freshly-generated retention question tests a fact the CURRENT writer
# candidates structurally cannot influence if it was already lost upstream,
# a real causal-credit problem; see program.md same-day entries). Retention
# testing is being replaced by resampling previously-verified live proposer
# questions from a growing reservoir, filtered to current pre-write
# answerability -- no new retention-specific generation needed.
WHOLE_SESSION_QTYPES = ("single_hop", "temporal")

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
    "multi_hop": (
        "Write ONE genuine multi-hop question that a memory system could plausibly be asked, whose "
        "answer requires combining a fact from the CURRENT conversation below with a fact from an "
        "EARLIER session also shown below (found by searching this person's history). Only write the "
        "question if the two facts have a real, natural connection worth asking about together -- a "
        "shared subject with two distinct things about them, a genuine before/after or cause/effect "
        "relationship, or a real comparison. Do not force two unrelated facts into an artificial "
        "'what are the two things' template just because they mention the same topic. If nothing "
        "among the evidence below has a real connection worth asking about, return empty question and "
        "answer strings and an empty evidence_ids list -- abstaining is correct and expected here more "
        "often than for single-session questions."
    ),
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
}

# 2026-09-09: the first two bullets below are written for the OLD whole-
# session pool (build_proposer_row/SESSION_PROMPT, still exercised by
# tests/test_multi_hop_generalized.py), where every citable span -- current
# AND historical -- is shown upfront in one flat pool and each historical
# one is literally printed with a "| from an earlier session" marker
# (evidence_label_map, live_proposer.py's origin= logic). The live multi-
# turn multi-hop prompt (multihop_search_proposer.py) has no such marker
# and no such upfront pool: the CURRENT SESSION block shown to the model
# contains ONLY current turns, and a historical fact only ever appears
# later, inside a real <information> result the model's own search call
# returned. Splicing this text verbatim into that prompt told the model to
# "check... the marker" on a pool that structurally cannot carry it, and to
# "write a single_hop question... by returning empty..." -- a garbled
# instruction (returning empty is abstaining, not writing a different
# question). _MULTIHOP_TYPE_RULES_TAIL below (the connection/answer-shape
# bullets) is genuinely architecture-agnostic and shared by both variants.
_MULTIHOP_TYPE_RULES_TAIL = (
        "- The connection must be real, not just a shared topic. 'X mentioned cars twice at "
        "different times' is not enough on its own -- there must be something genuinely worth asking about "
        "the relationship between the two facts (what changed, what led to what, how they compare).\n"
        "- Do not manufacture a 'list the N things' question just to justify citing multiple turns. If "
        "the two facts don't naturally combine into one coherent question a person would actually ask, "
        "abstain instead.\n"
        "- The answer must be the shortest complete evidence-grounded phrase, not a semicolon-joined "
        "restatement of both source turns. If a natural single answer doesn't emerge, abstain.\n"
        "- Do not append a clause explaining how the two facts relate (for example 'the 5K charity "
        "run, which continued her earlier charity work' -- the 'which continued...' half is not part "
        "of the answer). The difficulty of a multi-hop question comes from FINDING the two facts, not "
        "from describing their relationship in the answer. Answer with only the single requested "
        "value, exactly as short as a single-hop answer would be for the same value.\n"
        "- The same rule applies to the QUESTION, not only the answer: do not phrase it as one "
        "answerable clause plus a relative clause that only describes or references the second fact "
        "(for example 'What team did John join, which he later referenced as a symbol of his "
        "teammates' support?' -- 'What team did John join?' alone is already a complete, single-span "
        "question; the 'which he later referenced...' clause adds no separate requested value, so "
        "this is not genuine multi-hop). Test it yourself: if deleting everything after the first "
        "clause still leaves a fully answerable question, the second fact is not load-bearing -- "
        "abstain, or find a question where BOTH facts are independently necessary to determine the "
        "SAME single requested value.\n"
        "- Never write the answer by pasting the speaker's own first-person wording verbatim ('I did "
        "X'); state the fact about them directly, the same way single-hop/temporal answers do."
)


QTYPE_GENERATION_RULES = {
    "multi_hop": (
        "TYPE-SPECIFIC CHECKS:\n"
        "- Cite at least one CURRENT turn and at least one turn from an EARLIER session -- a question "
        "answerable from only one of the two conversations is not multi-hop; abstain instead by "
        "returning empty question/answer/evidence_ids.\n"
        "- Before finalizing evidence_ids, check each cited label against the pool below: does it carry "
        "the '| from an earlier session' marker? Two facts both marked as earlier-session (even from two "
        "DIFFERENT earlier sessions) is not multi-hop, no matter how compelling the connection between "
        "them feels -- for example, citing a tattoo's meaning from one earlier session and a dance "
        "piece's name from another earlier session is not multi-hop even if they share a theme; that "
        "pairing needs a genuine current-session turn to qualify, or must be abstained on entirely.\n"
    ) + _MULTIHOP_TYPE_RULES_TAIL,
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
        "does not date an otherwise undated event. A present-tense or ongoing statement with no time "
        "word at all -- 'I'm prepping for my dance studio more than ever!' -- has NO event date, even "
        "though the turn itself carries a recording timestamp; do not answer such a question with that "
        "timestamp, and do not write a 'when' question from a turn like this at all -- abstain instead. "
        "This cuts both ways: when the cited turn DOES place the event on the same day it was said -- "
        "'I went there today', 'just got back' -- the recording date genuinely is the answer; the rule "
        "above forbids using it as a silent default when nothing establishes same-day timing, not using "
        "it when something does.\n"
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
}

# For multihop_search_proposer.py's live multi-turn prompt only. The
# citation-source and load-bearing-anchor checks that used to open this
# block (2026-09-09/2026-09-10) are now stated once, plainly, in
# MULTIHOP_SEARCH_TEMPLATE itself -- repeating them here as a second,
# denser rule list only bloated the rendered prompt and read like the same
# point made twice in two registers.
#
# 2026-09-11: this used to close with _MULTIHOP_TYPE_RULES_TAIL verbatim
# (the shared tail below, written entirely for the single-current-fact-
# resolved-by-one-historical-fact BRIDGE shape). That tail includes "Do
# not manufacture a 'list the N things' question just to justify citing
# multiple turns" -- a real, live, rendered-into-every-prompt instruction
# that directly contradicts the AGGREGATE-primary redesign (the whole
# point of which is to manufacture exactly that kind of question, when a
# genuine recurring category actually supports it). This was found via a
# detailed external review, verified against the actual injection site
# (multihop_search_proposer.py:760, qtype_rules=MULTIHOP_LIVE_SEARCH_TYPE_
# RULES) before treating it as a real bug, not a theoretical one -- unlike
# the SOLVER_QUESTION_QUALITY_TEMPLATE composition language found the same
# day, which turned out not to be actually cited in any real rejection.
# This one is structurally guaranteed to be read on every single
# generation, so it was fixed here rather than left as a lower-priority
# cleanup, rewritten as its own independent constant (no longer derived
# from _MULTIHOP_TYPE_RULES_TAIL). At the time of that fix,
# MULTIHOP_SEARCH_TEMPLATE still supported both AGGREGATE and BRIDGE
# shapes side by side (PHASE 1/PHASE 2 branching per shape), so this
# constant briefly had an explicit branch for each. Superseded again,
# same day: real data showed the shape-decision branching itself was a
# meaningful share of what made the whole rollout too much for the model
# to track (see multihop_search_proposer.py's module docstring for the
# full trace) -- the prompt is now AGGREGATE-only, and this constant is
# AGGREGATE-only to match, with no BRIDGE branch left to maintain. See
# program.md 2026-09-11 (both entries, chronological).
MULTIHOP_LIVE_SEARCH_TYPE_RULES = (
    "TYPE-SPECIFIC CHECKS:\n"
    "- Ask about a COUNTABLE kind of thing the person did, visited, owned, met or read (places "
    "camped, exercises done, books read, cities visited), so each answer item is one discrete, "
    "named instance. Never ask about an abstract topic such as what a business \"focused on\", "
    "\"involved\", \"was like\" or \"included\" -- those have no countable instances and are "
    "rejected.\n"
    "- Sharing the same specific category IS the connection here -- that is the point, not "
    "something to avoid manufacturing. But each item you count must be a DIFFERENT, "
    "EXPLICITLY STATED instance (a different named place, activity, event, or person), never "
    "the same instance restated, never a vague category mention with no specific instance "
    "named, and never a plausible-sounding detail you inferred rather than found stated.\n"
    "- Cite exactly one current-session cN id plus every historical mN id actually returned by "
    "search that supplies its own genuinely distinct instance -- at least one historical id, "
    "with NO fixed maximum: cite as many as your searches actually found real, distinct "
    "instances for, never extra supporting or redundant ids for an instance already covered.\n"
    "- Phrase the question as one natural information need about ONE category (\"Where has Dana "
    "gone camping?\"), never as a request for \"the instances in the current session and earlier "
    "ones\" and never as two joined questions (\"where X and what Y\"). Format the answer as one short, "
    "comma-separated string containing exactly those items, not a numbered restatement of the "
    "evidence and not a sentence describing the relationship between items. Do not merge two "
    "different categories into one list just because both came up in the same span -- if the "
    "question asks for activities, every item must actually be an activity, not a place, a "
    "person, or an unrelated aside.\n"
    "- Never write the answer by pasting the speaker's own first-person wording verbatim ('I did "
    "X'); state the fact about them directly, the same way single-hop/temporal answers do."
)


def min_evidence_ids(qtype: str) -> int:
    """Fewest labels a candidate of this qtype must cite."""
    return 2 if qtype == "multi_hop" else 1


# 2026-09-08: factored out of SESSION_PROMPT so the new multi-turn
# multi-hop search prompt (quarl/memsp/multihop_search_proposer.py) can
# share the exact same output contract instead of forking a copy that can
# drift. Behavior for every existing qtype is unchanged -- SESSION_PROMPT
# below still renders byte-identical text, just via this constant.
# 2026-09-09: the citation-format bullet is the one piece of this block that
# is NOT architecture-agnostic -- SESSION_PROMPT's whole-session pool uses
# bracket labels (e.g. [E1]) and explicitly forbids "a memory id such as
# m12", while the live multi-turn multi-hop prompt (multihop_search_proposer.
# py) uses exactly the opposite convention: mN IS the correct, and only,
# citation id there (both the CURRENT SESSION pool and every live <information>
# result are labeled mN). Splicing this bullet verbatim into that prompt told
# the model, in the same breath, "cite m7" (the template's own instructions)
# and "never cite a memory id such as m12" (this block) -- a direct, provable
# self-contradiction found by reading the fully-rendered prompt end to end
# after valid_rate stayed flat across three rounds of other fixes. Split so
# each prompt gets a citation rule that actually matches what it shows the
# model; everything else below is genuinely shared and unchanged.
_PROPOSER_BRACKET_CITATION_RULE = """- The ONLY valid citation labels are the bracket labels printed in the CONVERSATION below (copy them
  exactly, without the brackets, into evidence_ids). Never cite a memory id such as m12, a session id,
  a turn number, or [--].
- Cite by label, copied exactly as printed, every turn the answer depends on."""

_PROPOSER_LIVE_SEARCH_CITATION_RULE = """- Current-session turns use "cN" ids and historical search results use "mN" ids. Copy ids exactly as
  printed (for example "c3" and "m7"). Never use a session id, turn number, or an id that was not
  shown in the CURRENT SESSION or returned inside a real <information> result for this task.
- Cite by id, copied exactly as printed, every turn the answer depends on."""

_PROPOSER_OUTPUT_RULES_COMMON = """- The question must be self-contained: name the people explicitly (no "he/she/they").
- Write only in the person's world, never in the data pipeline's world. The final question must not
  mention a session, conversation, chat, turn, evidence item, label, source span, memory entry, or
  internal identifier. Do not say "current session", "earlier conversation", or similar provenance
  wording. If a genuine time contrast is supported and useful, express the real-world contrast
  naturally (for example, "before she moved" and "after she moved", or "previously" and "now")
  without saying where the facts appeared.
- Use the shortest natural wording that states the information need. Multi-hop describes how the
  answer is found, not how the question should sound; never narrate the retrieval path in the question.
- The question must have a single, unambiguous answer determined by the turns you cite.
- When several different facts could each support a valid question, choose one and commit to it.
  Do not repeatedly compare alternative questions or answers in reasoning.
- Assume the long-term bank contains many photos, trips, pets, cars, events, and projects belonging
  to the same person. A person's name plus a generic noun (for example, "Jon's photo" or "Dave's
  car") is not a unique referent. Add a distinctive literal event, state, purpose, location, or
  outcome from the cited turn's content (for example, "the car he later sold to a collector"). If
  the citable evidence supplies no retrieval-specific anchor, choose a different fact. Never use the
  recording timestamp as that anchor unless the raw text states it is the event time.
- The distinctive anchor above always comes from a cited turn's CONTENT, never from citing the
  turn's own bracket label. A photo with nothing distinctive to say about it besides its own content
  (describing that would leak the answer) is not a fixable referent by citing its label either --
  choose a different fact, or abstain. "The photo shared in [that turn's label]" and the same label
  written without brackets are the exact same forbidden pattern: the reader has no labels to resolve
  it by, brackets or not.
- Do NOT include the answer in the question.
- Answer with the shortest COMPLETE evidence-grounded phrase or list, not a sentence. Preserve every
  item, cause, consequence, and identifying qualifier requested; do not shorten a specific answer
  such as "community gardening club" to merely "community". "Shortest" never means mechanically
  deleting a determiner: preserve `a`, `an`, or `the` when it belongs to a proper name or title,
  expresses quantity/type, or is needed for the answer to remain grammatical and faithful. For
  example, keep `A Little Life`, `The Who`, and `an MRI` when those are the supported values.
- The answer must identify its value outside the dialogue. Never return an unresolved demonstrative
  or placeholder such as "that", "it", "this", "something", or "my fam". A vague noun phrase leaning
  on "the" plus a generic word is the same failure even when grammatical: "the charity thing" and
  "the new team" do not identify anything outside the dialogue either. If the cited turns name the
  actual charity, team, or thing, use that name; if they only gesture at it, choose a different
  question or abstain instead of answering with the vague phrase.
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
  the people, events, and time periods. This includes a bracket label's own text itself: never write
  a question like "What event was the trophy from that turn linked to?" -- the reader has no idea
  what label you mean. Name the thing directly ("the trophy Jon received") instead of pointing at its
  label. Writing a label's exact text after an ordinary word is the same violation as bracketing it
  -- there is no bracket requirement, any appearance of the label text itself is forbidden. Name the
  fact directly ("Gina's store concept") instead of pointing at where it came from.
- If no such question exists, return empty question and answer strings and an empty evidence_ids list."""

PROPOSER_OUTPUT_RULES = (
    "Rules:\n" + _PROPOSER_BRACKET_CITATION_RULE + "\n" + _PROPOSER_OUTPUT_RULES_COMMON
)
# For multihop_search_proposer.py's live multi-turn prompt only -- see the
# 2026-09-09 comment above _PROPOSER_BRACKET_CITATION_RULE.
PROPOSER_OUTPUT_RULES_LIVE_SEARCH = (
    "Rules:\n" + _PROPOSER_LIVE_SEARCH_CITATION_RULE + "\n" + _PROPOSER_OUTPUT_RULES_COMMON
)


# 2026-09-16: split from one SESSION_PROMPT (mixing per-qtype-but-constant
# instructions with genuinely per-call data) into a static rules block
# (SESSION_STATIC_RULES, composed into the SYSTEM message by
# build_proposer_row, one per qtype) and a data-only task template
# (SESSION_TASK_PROMPT, below) holding only this call's actual evidence/
# labels/coverage requirement. Per explicit user direction: "i want all the
# prompt rules for all roles to be system !! and then task or user prompt
# only contains like the new data or session or example to take and
# generate". No wording changed, only which message role carries it. See
# program.md 2026-09-16.
SESSION_STATIC_RULES = """{instruction}

The conversation below is shown IN FULL as exact turns. Choose for yourself which turn or turns to
ask about; you are not restricted to any one part of it.

Citable turns carry a short label in square brackets. Turns printed with [--] are context only: read
them freely, but the answer must not depend on them.

{qtype_rules}

The live user message may include REQUIRED EVIDENCE LABELS. If it says `(none)`, choose citations
only because they support the question and complete answer. Otherwise, the question and answer must
genuinely depend on every required label and every required label must appear in `evidence_ids`; if
that cannot produce a valid question of the requested type, abstain. If QUESTIONS ALREADY PROPOSED
THIS ROUND are listed, choose a genuinely different fact, time, or relation.

Respond with exactly one bare JSON object containing only `evidence_ids`, `question`, and `answer`.

""" + PROPOSER_OUTPUT_RULES

PROPOSER_INCONTEXT_EXAMPLES = {
    "single_hop": """FICTIONAL EXAMPLE — SINGLE_HOP
Input conversation:
[Dsingle_1 | timestamp=12 March 2024] Mara: I adopted a greyhound named Pip.
Valid citation labels: [Dsingle_1]
Output:
{"evidence_ids":["Dsingle_1"],"question":"What is the name of the greyhound Mara adopted?","answer":"Pip"}
The breed is a useful anchor in the question, but it is not part of the requested answer.
The example is unrelated to the live task; never reuse its person, fact, or label.""",
    "temporal": """FICTIONAL EXAMPLE — TEMPORAL
Input conversation:
[Dtime_1 | timestamp=17 December 2022] Nia: I returned from the retreat yesterday.
Derived time fact: [Dtime_1] yesterday = 16 December 2022
Valid citation labels: [Dtime_1]
Output:
{"evidence_ids":["Dtime_1"],"question":"When did Nia return from the retreat?","answer":"16 December 2022"}
The example is unrelated to the live task; never reuse its person, fact, or label.""",
    "multi_hop": """FICTIONAL EXAMPLE — MULTI_HOP
Input conversation:
[Dmulti_1 | timestamp=3 September 2023 | from an earlier session] Dana: I camped in the mountains.
[Dmulti_2 | timestamp=19 February 2024] Dana: I camped beside a lake this weekend.
Valid citation labels: [Dmulti_1], [Dmulti_2]
Output:
{"evidence_ids":["Dmulti_2","Dmulti_1"],"question":"Which two camping locations did Dana describe?","answer":"lake, mountains"}
The example is unrelated to the live task; never reuse its person, facts, or labels.""",
}

SESSION_TASK_PROMPT = """REQUIRED EVIDENCE LABELS: {coverage_requirement}

{derived_hints}

{prior_attempts}

CONVERSATION:
{pool}

VALID CITATION LABELS FOR THIS CANDIDATE: {valid_labels}
"""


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
    """Map short dense evidence labels to exact span IDs.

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

    2026-09-06 (Consolidated Diagnosis section 6). Plain ``E1``..``En`` reads
    as ordinary English ("mentioned in E1", "the store concept in E1") and the
    format checker's regex had to be kept deliberately narrow so a real
    entity named e.g. "E3" (a road, a product) was not rejected -- which left
    the bare-word leak pattern above completely unguarded, and any tighter
    regex would only be a bigger enumerated blacklist, not a fix. The label
    alphabet is salted per evidence pool from a hash of its own span IDs
    (deterministic, so parse time recomputes the identical map from the same
    ``spans`` without any extra persisted state) so it reads as an opaque
    handle no natural sentence produces by chance, while keeping the same
    short, dense, sequential-per-pool shape that fixed the transcription-error
    problem above. Never treat the salt as secret or reseed it per attempt:
    a fixed prompt->label mapping within one pool is what lets a slipped
    label still land on another valid, judgeable candidate.
    """
    ordered = multihop_evidence_order(spans)
    salt = hashlib.sha256(
        "|".join(str(span["span_id"]) for span in ordered).encode("utf-8")
    ).hexdigest()[:4]
    return {
        f"C{salt}_{index}": span["span_id"]
        for index, span in enumerate(ordered, 1)
    }


def _coverage_requirement(required_span_ids: list[str], labels: Dict[str, str]) -> str:
    if not required_span_ids:
        return "(none)"
    label_by_span = {span_id: label for label, span_id in labels.items()}
    required_labels = [label_by_span[span_id] for span_id in required_span_ids]
    rendered = ", ".join(f"[{label}]" for label in required_labels)
    return rendered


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
                f"{base.date().strftime('%-d %B %Y')}; exact event day is not determined"
            )
        if re.search(r"\b(?:growing\s+up|during\s+[^.]*childhood)\b", text, re.I):
            rendered.append("life-stage granularity only; calendar date is not determined")
        if rendered:
            hints.append(f"- [{label}]: " + "; ".join(rendered))
    if not hints:
        return "DERIVED TIME FACTS:\n(none)"
    return "DERIVED TIME FACTS:\n" + "\n".join(hints)


def render_evidence_pool(context_spans: list, labels: Dict[str, str]) -> str:
    """Render the full shown context, labelling only the citable turns.

    Context turns print ``[--]`` rather than being omitted: the proposer needs
    the surrounding conversation to write a self-contained question (who "he"
    is, what "it" refers to), but must not anchor the answer outside the turns
    the gates will check. Keeping them in one numbered stream also preserves
    reading order, so a label always points at the turn printed beside it.

    2026-09-03: a span whose ``source_kind`` is ``"historical"`` (retention's
    earlier-session spans, multi_hop's search-retrieved spans) gets an
    explicit "from an earlier session" marker. Without it the model has no
    way to tell which labels came from search versus the ongoing
    conversation except by guessing from dates/content -- live multi_hop
    output showed the model's own stated "this is the current turn"
    reasoning landing on a label that actually resolved to a historical
    span, and every candidate in that step failed the cross-session
    citation contract as a result (program.md 2026-09-03 "v12 live
    verification, bug #3"). This states an existing fact about the span's
    origin, not a relation between facts, so it does not reintroduce any
    relation-kind taxonomy.
    """
    label_by_span = {span_id: label for label, span_id in labels.items()}
    lines = []
    for sp in context_spans:
        label = label_by_span.get(sp["span_id"], "--")
        origin = " | from an earlier session" if sp.get("source_kind") == "historical" else ""
        lines.append(f"[{label} | timestamp={sp['timestamp']}{origin}] {sp['text']}")
    return "\n".join(lines)


def feasible_stage4_qtypes(
    prefix_sessions: list, new_sessions: list,
    memory_entries: Optional[list] = None, *, multi_hop_available: bool,
) -> set:
    """Which qtypes this episode can actually support.

    Not every type is structurally possible in every window: temporal needs
    current raw dialogue that a semantic proposer can inspect, and multi_hop
    needs a query-linked cross-time bundle: a substantive current turn plus
    historical raw provenance retrieved through shared distinctive content.
    Mere speaker-name/filler matches do not make multi-hop generation
    feasible. Retention is never live-generated (2026-09-04, see
    WHOLE_SESSION_QTYPES) -- its quota share is filled by resampling
    previously-verified questions from the proposer reservoir instead, so it
    never appears here.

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
    prior_attempt_questions: Optional[list[str]] = None,
) -> dict:
    """RLHFDataset-compatible row for one proposer generation prompt.

    ``memory_text`` is retained as a compatibility argument but deliberately
    not rendered. Earlier stage-4 prompts prepended ``[mN]`` memory entries to
    a citable ``[EN]`` conversation. The proposer then cited the visually
    adjacent memory ids (especially for temporal questions), even though every
    parser/gate accepts only E labels; the summarized bank adds no needed
    information here and only leaks a second citation namespace.

    context_spans: the full set of turns to SHOW, of which ``spans`` is the
    citable subset -- required for every WHOLE_SESSION_QTYPES type. Multi-hop
    builds its own small two-part query-linked view.

    ``prior_attempt_questions``: 2026-09-03, used only for a same-round
    diversity retry (see the caller in memsp_ray_trainer.py). Independent
    temperature-sampled attempts against the SAME unchanged evidence pool
    (temporal/single_hop have no per-attempt input variation, unlike
    multi_hop which draws a different bundle each time -- see program.md
    2026-09-03 entries) were found to converge on the literal
    same question far more often than genuinely distinct ones. This lists
    what THIS round already proposed and asks for something different --
    negative feedback from the model's own prior output, never a suggested
    topic/turn/answer. Deliberately not a restriction: the model chooses
    what to ask next entirely on its own judgment.
    """
    required_evidence_ids = list(required_evidence_ids or [])
    available_span_ids = {str(span["span_id"]) for span in spans}
    if not set(required_evidence_ids) <= available_span_ids:
        raise ValueError(
            "required coverage evidence is outside the citable pool: "
            f"{sorted(set(required_evidence_ids) - available_span_ids)}"
        )
    if context_spans is None:
        raise ValueError(
            f"qtype {qtype!r} needs context_spans: every non-multi-hop proposer "
            "prompt shows the whole session and has the proposer cite its own "
            "evidence out of it"
        )
    else:
        labels = evidence_label_map(spans)
        system_prompt = PROPOSER_SYSTEM + "\n\n" + SESSION_STATIC_RULES.format(
            instruction=WHOLE_SESSION_INSTRUCTIONS[qtype],
            qtype_rules=QTYPE_GENERATION_RULES[qtype],
        ) + "\n\n" + PROPOSER_INCONTEXT_EXAMPLES[qtype]
        prompt = SESSION_TASK_PROMPT.format(
            coverage_requirement=_coverage_requirement(required_evidence_ids, labels),
            derived_hints=(
                temporal_generation_hints(spans, labels)
                if qtype == "temporal"
                else "DERIVED FACTS:\n(none)"
            ),
            prior_attempts=(
                "QUESTIONS ALREADY PROPOSED THIS ROUND:\n"
                + "\n".join(f"- {q}" for q in prior_attempt_questions)
                if prior_attempt_questions else ""
            ),
            pool=render_evidence_pool(context_spans, labels) or "(empty)",
            valid_labels=", ".join(f"[{label}]" for label in labels),
        )
    return {
        "data_source": "memsp_proposer",
        "prompt": [
            {"role": "system", "content": system_prompt},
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


MAX_QUESTION_WORDS = 20
MAX_ANSWER_WORDS = 24
_PROVENANCE_RE = re.compile(
    r"\b(?:(?:current|previous|earlier|prior|past|recent|latest|same|other)\s+"
    r"(?:sessions?|conversations?|chats?)"
    r"|(?:across|between|in|from|during)\s+(?:the\s+|their\s+|our\s+|her\s+|his\s+)?"
    r"(?:sessions|conversations|chats)"
    r"|(?:in|from|during)\s+(?:the|this|that)\s+(?:conversation|chat|session))\b",
    re.I,
)
_JOINED_QUESTION_RE = re.compile(
    r"\band\s+(?:what|where|which|who|whom|when|how|why)\b", re.I
)
_ITEM_STOPWORDS = frozenset(
    "a an the of to in on at for and or with by from is was were be been "
    "his her their its my our your he she they it as that this".split()
)


def _content_tokens(text: str) -> list:
    return [
        t for t in re.findall(r"[a-z0-9']+", str(text).lower())
        if t not in _ITEM_STOPWORDS
    ]


_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:am|pm)\b", re.I)
_DMY_RE = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(\d{4})\b")
_MDY_RE = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b")
_SAME_DAY_CUE_RE = re.compile(
    r"\b(?:today|tonight|this\s+(?:morning|afternoon|evening)|earlier\s+today|"
    r"right\s+now|just\s+(?:now|got|finished|came|left|had|did|started|took|made|"
    r"returned|back|saw|heard|found|bought|signed|joined|adopted))\b",
    re.I,
)
_EXPLICIT_TIME_EXPR_RE = re.compile(
    r"\b(?:yesterday|tomorrow|ago|last|next|ago|week|weekend|month|year|monday|"
    r"tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|"
    r"april|may|june|july|august|september|october|november|december|"
    r"(?:19|20)\d\d)\b",
    re.I,
)


def _dates_in(text: str) -> set:
    out = set()
    for d, m, y in _DMY_RE.findall(str(text)):
        out.add((int(d), m.lower()[:3], int(y)))
    for m, d, y in _MDY_RE.findall(str(text)):
        out.add((int(d), m.lower()[:3], int(y)))
    return out


_SPEECH_EVENT_RE = re.compile(
    r"\b(?:share[sd]?|sen[dt]s?|post(?:ed|s)?|message[sd]?|text(?:ed|s)?|"
    r"told|say|said|ask(?:ed)?|mention(?:ed)?)\b",
    re.I,
)


def temporal_recording_time_default_violation(
    answer: str, spans: Sequence[dict], question: str = ""
) -> Optional[str]:
    """Reject temporal answers that merely echo the message's recording time.

    A turn's timestamp says when it was written, not when the event happened.
    The proposer is told this, but Gate A's temporal rescue (support-verdict
    correct) still accepted "When did Alice create her garden? -> 5:51 pm on 12
    June, 2022" when the turn had no time expression at all. Decidable without a
    model: the answer equals the cited turn's recording date, and that turn has
    neither a same-day cue ("today", "just got") nor any explicit time phrase.
    A clock time absent from the cited text is never event time.
    """
    text = str(answer or "")
    evidence = "\n".join(str(sp.get("text", "")) for sp in spans)
    if _CLOCK_TIME_RE.search(text) and not _CLOCK_TIME_RE.search(evidence):
        return "temporal_clock_time_answer"
    answer_dates = _dates_in(text)
    if not answer_dates:
        return None
    if _SPEECH_EVENT_RE.search(str(question or "")):
        # Sharing/sending/saying IS the recorded moment; its date is the turn's.
        return None
    for sp in spans:
        if not (answer_dates & _dates_in(sp.get("timestamp", ""))):
            continue
        body = str(sp.get("text", ""))
        if not _SAME_DAY_CUE_RE.search(body) and not _EXPLICIT_TIME_EXPR_RE.search(body):
            return "temporal_recording_date_default"
    return None


def multihop_answer_item_violation(
    answer: str, spans: Sequence[dict]
) -> Optional[str]:
    """Deterministic list-answer checks for multi-hop (aggregate) questions.

    The proposer contract is one distinct item per cited span, joined by
    commas. Audits of gate-selected multi-hop questions found repeated items
    ("coastal town, coastal town") and items absent from every cited span
    ("painting studio", "mountains") that the policy-based Gate A accepted on
    partial token-F1. Both are decidable without a model.
    """
    items = [i.strip() for i in re.split(r"[,;]", str(answer)) if i.strip()]
    if len(items) < 2:
        return None
    normalized = [" ".join(_content_tokens(i)) for i in items]
    if len(set(normalized)) < len(normalized):
        return "multihop_duplicate_items"
    evidence = set()
    for sp in spans:
        evidence.update(_content_tokens(sp.get("text", "")))
    for item in items:
        toks = _content_tokens(item)
        if toks and sum(t in evidence for t in toks) / len(toks) < 0.5:
            return "multihop_item_not_in_evidence"
    return None


def proposer_format_contract_violation(
    question: str, answer: str, candidate_labels: Optional[Iterable[str]] = None,
    quality_rules: bool = True,
) -> Optional[str]:
    """Return only violations of the user-facing question interface.

    Prompt-local identifiers and provenance language are not semantic question
    content: the deployed solver never sees the proposer prompt, its temporary
    labels, or its session partition. Reject those leaks deterministically and
    leave actual factual quality to the evidence-aware gates below.

    ``candidate_labels``: the exact label alphabet assigned to THIS
    candidate's evidence pool (``evidence_label_map(spans).keys()``), checked
    as literal substrings -- bracketed or bare -- with no surrounding-word
    heuristic. Consolidated Diagnosis section 6: the previous fixed-word
    heuristic (``evidence E1``, ``label E1``, ...) had to stay narrow so a
    real entity coincidentally named e.g. "E3" was not rejected, and that
    narrowness is exactly what let a bare "mentioned in E1" escape uncaught.
    Exact-substring matching against this call's real labels is safe only
    because `evidence_label_map` salts the alphabet per pool (see its
    docstring) -- a real entity name essentially never collides with an
    opaque salted handle. Passing the plain sequential "E1"-style alphabet
    here would reject genuine entity mentions instead; omit this argument
    only where no pool exists (isolated unit tests of the other checks
    below).
    """
    combined = f"{question}\n{answer}"
    for label in candidate_labels or ():
        if re.search(rf"(?<!\w){re.escape(str(label))}(?!\w)", combined):
            return "forbidden_evidence_label_reference"
    # A bracketed pseudo-code such as "[A1]" is never legal citation syntax in
    # any pool -- real labels are copied bare into evidence_ids, never
    # reproduced with brackets inside the question/answer text -- so this
    # catches a stray copy of the bracket notation itself, independent of
    # whichever per-pool alphabet is checked above.
    if re.search(r"\[[A-Za-z]{1,4}\d+\]", combined):
        return "forbidden_evidence_label_reference"
    # These phrases refer to the temporary numbered evidence view, not to the
    # underlying conversation.
    if re.search(
        r"\b(?:first|second|third|last|both|provided|preceding|following)\s+"
        r"(?:evidence\s+)?(?:excerpt|passage|snippet)s?\b",
        combined,
        re.I,
    ):
        return "forbidden_excerpt_reference"
    # Provenance phrasing only. Bare "session"/"conversation" are legitimate
    # content words ("her yoga session", "a conversation with his mother").
    if _PROVENANCE_RE.search(question):
        return "forbidden_provenance_reference"
    # Handcrafted quality heuristics; switchable so the policy-run Gate Q can be
    # A/B-tested against them (format_quality_rules=false).
    if quality_rules:
        # Two joined questions ("where X and what Y") are not one information need
        # and cannot have a single graded answer.
        if _JOINED_QUESTION_RE.search(question):
            return "multiple_information_needs"
        # A solver searching one person's memory needs a named anchor. "What does
        # the shared photo depict?" / "When was the scrimmage?" name nobody, so many
        # answers fit and none is gradable (3.4% of past accepted questions).
        _qtoks = re.findall(r"[A-Za-z][A-Za-z'\-]*", str(question))
        if _qtoks and not any(t[0].isupper() for t in _qtoks[1:]):
            return "unanchored_question"
        # Natural memory questions are short; long ones narrate the retrieval path
        # or pack several needs. (Generated multi-hop averaged 18 words vs ~9 for
        # real questions; answers are lists at most a couple dozen words.)
        if len(str(question).split()) > MAX_QUESTION_WORDS:
            return "question_too_long"
        if len(str(answer).split()) > MAX_ANSWER_WORDS:
            return "answer_too_long"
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


def _require_precomputed_gate(name: str, result: Optional[dict]) -> dict:
    """Gates A/B/C/MH are verified by the CURRENT policy in one batched pass
    (memsp_ray_trainer._solver_verify_gates_abc) and handed in. There is no
    other implementation: a missing result is a caller bug, never a reason to
    invent a verdict or call an external model."""
    if result is None:
        raise ValueError(
            f"gate_candidate requires precomputed_gate_{name.lower()} from the "
            "policy verification pass; there is no fallback verifier"
        )
    return result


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
    format_quality_rules: bool = True,
    candidate_labels: Optional[Iterable[str]] = None,
) -> dict:
    """Apply the format checks and gates A/B/C(/MH) to a parsed candidate.

    Gates A, B, C and MH are verified by the current policy (the caller's
    batched pass, memsp_ray_trainer._solver_verify_gates_abc) and must be
    passed as ``precomputed_gate_*``; ``ValueError`` if a required one is
    missing. Gate D (exact-text novelty) is separate: shared buffer.

    Returns {valid, q, a, qtype, reject_stage, relabeled, gates, ...}.

    enable_gate_mh (2026-08-04, same rationale): gate_MH tests whether the
    proposer's multi_hop LABEL is accurate (leave-one-out: is the answer
    still derivable from one span alone), not whether the answer is correct
    or the question solvable -- a qualitative/labeling check, not a
    sufficiency/correctness one. A mislabeled question is already
    self-correcting via the downstream difficulty-shaped reward (a trivially
    single-hop question disguised as multi_hop gets solved too easily and
    scores low). Default False as of 2026-08-04; set True to restore it.

    Gate_B's precomputed dict is pass/reject only (``{"passed": bool, ...}``);
    a verifier-authored correction is not proposer output.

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

    format_violation = proposer_format_contract_violation(
        q,
        a,
        # Use the namespace from the ORIGINAL prompt. Recomputing labels from
        # only the cited subset changes the deterministic salt and allowed a
        # literal prompt label such as ``[C7585_22]`` to escape this gate.
        candidate_labels=(
            candidate_labels
            if candidate_labels is not None
            else evidence_label_map(spans).keys()
        ),
        quality_rules=format_quality_rules,
    )
    if format_violation is not None:
        rec["gates"]["format"] = {
            "passed": False, "reason": format_violation,
        }
        rec["reject_stage"] = "gate_format"
        return rec
    if format_quality_rules and qtype == "temporal":
        item_violation = temporal_recording_time_default_violation(a, spans, q)
        if item_violation is not None:
            rec["gates"]["format"] = {"passed": False, "reason": item_violation}
            rec["reject_stage"] = "gate_format"
            return rec
    if format_quality_rules and qtype == "multi_hop":
        item_violation = multihop_answer_item_violation(a, spans)
        if item_violation is not None:
            rec["gates"]["format"] = {"passed": False, "reason": item_violation}
            rec["reject_stage"] = "gate_format"
            return rec
    rec["gates"]["format"] = {"passed": True}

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
    gate_a = dict(_require_precomputed_gate("A", precomputed_gate_a))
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
    )

    # Multi-hop / cross-time must genuinely need both spans (leave-one-out).
    # Do not silently turn failed hard-question attempts into easy questions;
    # that lets the proposer satisfy its quota without learning composition.
    if enable_gate_mh and qtype == "multi_hop" and len(spans) >= 2:
        gate_mh = _require_precomputed_gate("MH", precomputed_gate_mh)
        rec["gates"]["MH_necessity"] = gate_mh
        gate_mh.setdefault(
            "semantic_role", "leave_one_out_necessity_not_semantic_coherence"
        )
        rec["gate_mh_source"] = "solver_verification"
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

    gate_b = dict(_require_precomputed_gate("B", precomputed_gate_b))
    gate_b.setdefault("semantic_role", "full_corpus_consistency")
    # Keep the historical artifact key for compatibility with existing ledgers;
    # the semantic_role above states what the repaired gate actually measures.
    rec["gates"]["B_uniqueness"] = gate_b
    rec["gate_b_hard_reject_enabled"] = bool(gate_b_hard_reject)
    rec["gate_b_shadow_failed"] = bool(not gate_b.get("passed"))
    rec["gate_ab_joint_contradiction_hard_reject_enabled"] = bool(
        gate_ab_joint_contradiction_hard_reject
    )
    rec["gate_ab_joint_contradiction"] = bool(
        gate_b.get("gate_ab_joint_contradiction", False)
    )
    rec["gate_b_source"] = "solver_verification"
    # Empirical self-play check is pass/reject only -- see docstring.
    if gate_b.get("passed") is None and gate_b_hard_reject:
        rec["selection_stage"] = "gate_B_verification_inconclusive"
        rec["verification_inconclusive"] = True
        rec["verification_inconclusive_stage"] = "gate_B"
        return rec
    if gate_b.get("passed") is False and gate_b_hard_reject:
        rec["reject_stage"] = "gate_B"
        return rec

    if (
        gate_ab_joint_contradiction_hard_reject
        and rec["gate_ab_joint_contradiction"]
    ):
        rec["reject_stage"] = "gate_AB_contradiction"
        return rec

    gate_c = _require_precomputed_gate("C", precomputed_gate_c)
    gate_c = dict(gate_c)
    gate_c.setdefault("semantic_role", "no_memory_public_prior_answerability")
    rec["gates"]["C_memory_necessity"] = gate_c
    rec["gate_c_source"] = "solver_verification"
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
