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
from typing import Dict, Iterable, Optional, Sequence, Tuple


from quarl.memsp.question_factory import Factory
from quarl.memsp.scoring import normalize_text, normalize_tokens
from quarl.memsp.stage2_prompts import validate_memory_state


def prompt_label_leaks(
    question: str, answer: str, candidate_labels: Optional[Iterable[str]]
) -> list:
    """Exact prompt citation labels that appear in the question or answer.

    2026-09-29: ``gate_candidate`` has received ``candidate_labels`` since
    2026-09-21 but no longer used them after the hand-rule removal, and
    accepted questions such as "What color are the headphones Phil mentioned
    in [C7d3c_3]?" reached the solver (12 valid, 6 selected, over two runs).
    A label is an opaque handle printed only in THIS prompt, so its exact
    appearance in the question/answer is a provable interface leak, not a
    semantic judgement. Bracketed labels always count; bare labels count only
    when they are handle-shaped (contain ``_`` or are >=4 chars mixing letters
    and digits), so ordinary words and short tokens cannot collide.
    """
    text = f"{question or ''}\n{answer or ''}"
    leaked = []
    for label in candidate_labels or ():
        label = str(label or "").strip()
        if not label:
            continue
        if f"[{label}]" in text:
            leaked.append(label)
            continue
        handle_shaped = "_" in label or (
            len(label) >= 4
            and any(ch.isdigit() for ch in label)
            and any(ch.isalpha() for ch in label)
        )
        if handle_shaped and re.search(
            rf"(?<![\w]){re.escape(label)}(?![\w])", text
        ):
            leaked.append(label)
    return sorted(set(leaked))


def gate_b_content_disagreement(gate_b: Optional[dict], answer: str) -> bool:
    """Whether a failed full-history (gate B) check actually disagrees in content.

    2026-09-29: gate B is shadow-only (a current-solver capability probe over
    the whole history), but its failure used to quarantine the question from
    solver/writer/proposer training. Audit of 258 quarantined valid questions
    (two runs): 48 were content AGREEMENTS the verdict called incorrect
    (`4 October 2022` vs B `October 4, 2022`; `a Macy's store` vs `Macy's`;
    a shorter but consistent list) and 57 had no B answer at all (empty or
    Unknown) -- inconclusive, not evidence against the question. A B answer
    is released only when ALL of its content already appears in the
    candidate (B's tokens are a subset of the candidate's): a format variant
    (`October 4, 2022` / `4 October 2022`), a shorter wording (`Macy's` /
    `a Macy's store`), or a consistent subset of the candidate's list.
    Everything else stays quarantined: a partial overlap is a real conflict
    for dates (`4 November 2021` vs B `4 November 2022`), and the reverse
    direction -- the candidate contained in a LONGER B answer -- means the
    full history holds more than the candidate listed; in the audit those
    were broken lists (`rock concert, rock concert` vs B `local rock
    concert, epic rock concert`, `painting, painting, painting`).
    """
    if not gate_b or gate_b.get("passed") is not False:
        return False
    prediction = str(gate_b.get("solver_prediction") or "").strip()
    if not prediction or normalize_text(prediction) == "unknown":
        return False
    b_tokens = set(normalize_tokens(prediction))
    candidate_tokens = set(normalize_tokens(str(answer or "")))
    return not (b_tokens and b_tokens <= candidate_tokens)


def duplicate_list_items(answer: str) -> list:
    """Items that occur more than once in a comma/semicolon-separated answer.

    2026-09-29: gate A (a policy verdict) accepted multi-hop answers such as
    `forest, mountains, forest`, `truck breakdown, truck breakdown` and
    `painting, painting, painting` (1-3% of valid multi-hop, several reached
    the solver) although its own template marks a repeated item Incorrect.
    An exact repeat after normalisation is provable, not a semantic
    judgement, so it is rejected mechanically like a prompt-label leak.
    """
    items = [
        normalize_text(part) for part in re.split(r"[;,]", str(answer or ""))
    ]
    items = [item for item in items if item]
    seen, repeated = set(), []
    for item in items:
        if item in seen and item not in repeated:
            repeated.append(item)
        seen.add(item)
    return repeated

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

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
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
        "The answer must be fully supported by the turns you cite and must be the COMPLETE "
        "evidence-grounded phrase: an entity, name, place, object, activity, number, "
        "cause, or consequence. Preserve every qualifier needed to identify the answer -- do not "
        "truncate a specific answer down to a shorter fragment of itself (a full date such as "
        "'14 November 2021' must not become 'November 2021'; 'the week before 3 December 2021' must "
        "not become 'December 2021'; a reasoned yes/no such as 'Yes, since he restores vintage "
        "motorcycles' must not become a bare 'Yes')."
    ),
    "temporal": (
        "Write ONE question about WHEN something happened in the conversation below, whose answer is "
        "fully supported by the turns you cite. Ask about the time of the underlying event, never "
        "about when something was said. Match the answer's precision to the evidence: use an explicit "
        "date or time when given; resolve a relative expression only when the cited timestamp determines "
        "it uniquely; otherwise preserve the shortest anchored period or relation that is supported. "
        "A coarse life stage such as 'growing up' or 'during childhood' is valid when the question "
        "names whose life it describes; do not invent a calendar date for it. "
        "The timestamp is context, not automatically the event date. Never invent a day, month, year, "
        "or finer precision that the cited turns do not determine. "
        "When the cited turn times the event with a relative expression, anchor the answer to that "
        "turn's recording date: recorded 17 March 2021, 'yesterday' is '16 March 2021', 'last Friday' "
        "is 'the Friday before 17 March 2021', 'last week' is 'the week before 17 March 2021', 'a few "
        "days ago' is 'a few days before 17 March 2021'. Never answer with the bare relative expression "
        "('last Friday', 'recently', 'a while ago'); if the turn gives no time at all, do not write a "
        "'when' question from it."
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
        "- The answer must be the COMPLETE evidence-grounded phrase, not a semicolon-joined "
        "restatement of both source turns, and not truncated down to a shorter fragment of a "
        "specific answer (a full date, a named list, a reasoned yes/no). If a natural single "
        "answer doesn't emerge, abstain.\n"
        "- Do not append a clause explaining how the two facts relate (for example 'the 5K charity "
        "run, which continued her earlier charity work' -- the 'which continued...' half is not part "
        "of the answer). The difficulty of a multi-hop question comes from FINDING the two facts, not "
        "from describing their relationship in the answer. Answer with only the single requested "
        "value, exactly as short as a single-hop answer would be for the same value.\n"
        "- The same rule applies to the QUESTION, not only the answer: do not phrase it as one "
        "answerable clause plus a relative clause that only describes or references the second fact "
        "(for example 'What team did Rafi join, which he later referenced as a symbol of his "
        "teammates' support?' -- 'What team did Rafi join?' alone is already a complete, single-span "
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
        "- Do not ask when or on what day something happened; time questions are the temporal "
        "type. Ask about a person, place, object, activity, reason, or other non-time fact.\n"
        "- Use one explicit declarative fact. A question, greeting, acknowledgement, or vague reaction "
        "is context, not an answer-bearing fact.\n"
        "- Prefer a speaker-specific memory fact over public trivia. For example, ask whom Ilse is a "
        "fan of, not who played a publicly known movie role.\n"
        "- Preserve status and uncertainty exactly. 'Maybe', 'considering', 'would like', or a future "
        "plan is not a decision or accomplished event. Ask what the person was considering/planning, "
        "or choose a completed fact instead.\n"
        "- Ask for exactly one information need. If the wording is singular, return only that value; "
        "do not append other true details from nearby turns.\n"
        "- Multiple citations are allowed only when they jointly resolve the same fact, such as a "
        "pronoun plus its referent or an activity plus its explicitly stated reason."
        " A modifier in the question such as 'during the solo trip', 'with Odile', or 'because of X' "
        "also needs its own cited support; otherwise omit that modifier. "
        "Do not turn 'we' into a named companion unless a cited clause identifies every named "
        "participant. Do not say somebody shared a photo unless the cited clause actually states "
        "that sharing event; a nearby caption or an answer about the pictured place is insufficient. "
        "A photo question must name the person who shared the photo and a distinctive event or "
        "object from the dialogue text, and ask about the pictured content directly. 'What does the "
        "shared photo depict?' is never allowed, with or without a vivid caption, because a "
        "long-term bank holds many shared photos. A caption description is "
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
        "guessed boundary date. A named weekday keeps its anchored form: 'last Friday' recorded "
        "on 17 March 2021 is 'the Friday before 17 March 2021'.\n"
        "- Do not invent precision. 'Growing up' and 'during childhood' are valid stable life-stage "
        "answers when the question names whose life; 'some years back' is not a uniquely resolvable date.\n"
        "- Keep the event identity literal. 'Here is a photo from last Friday' dates when the photo "
        "was taken or what it depicts, not when the speaker shared it in the recorded conversation. "
        "Ask when the photographed event happened; never answer a sharing-time question with the "
        "photo's event date.\n"
        "- Preserve event status in the question: 'our opener is next week' supports when it was "
        "scheduled, not when it happened; a hypothetical or plan must not be rewritten as completed.\n"
        "- The event name and participant must come from the cited timed clause. 'I adopted another "
        "dog the other day' does not identify the dog's name, even if another dog is named elsewhere.\n"
        "- Make repeated events identifiable with a distinctive literal qualifier from the cited turn. "
        "For example, ask when Soren restored the boat he later sold to a collector, not generically "
        "when Soren restored 'the boat'."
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
    "- Any relative time in the answer must be resolved or anchored to the cited turn's recording date ('the Friday "
    "before 17 March 2021'), never a bare relative expression such as 'last Friday'; the recording "
    "date is the event date only when the turn places the event on that same day.\n"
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
    "person, or an unrelated aside. Each item is a short name (usually 1-4 words) of one "
    "instance, never a sentence or a description of a photo, and never repeated; close the "
    "JSON as soon as every cited id has its item.\n"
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
  to the same person. A person's name plus a generic noun (for example, "Soren's photo" or "Wren's
  boat") is not a unique referent. Add a distinctive literal event, state, purpose, location, or
  outcome from the cited turn's content (for example, "the boat he later sold to a collector"). If
  the citable evidence supplies no retrieval-specific anchor, choose a different fact. Never use the
  recording timestamp as that anchor unless the raw text states it is the event time.
- The distinctive anchor above always comes from a cited turn's CONTENT, never from citing the
  turn's own bracket label. A photo with nothing distinctive to say about it besides its own content
  (describing that would leak the answer) is not a fixable referent by citing its label either --
  choose a different fact, or abstain. "The photo shared in [that turn's label]" and the same label
  written without brackets are the exact same forbidden pattern: the reader has no labels to resolve
  it by, brackets or not.
- Do NOT include the answer in the question.
- State the answer about the person in the third person as a short phrase; never paste the
  speaker's own first-person wording ('I find it calming' -> 'she finds it calming'; 'a dance comp
  near me next month' -> 'a local dance competition').
- The question is answered later from long-term memory, long after this conversation, so a
  relative time in an answer ('yesterday', 'last Friday', 'next month', 'August last year') no
  longer points anywhere. Any relative time in any answer must be resolved or anchored to the
  cited turn's recording date ('the Friday before 17 March 2021', 'April 2021'); explicit dates
  already stand alone. The recording date itself is the answer only when the turn places the
  event on that same day.
- Completeness is about content, not copying: restating the speaker's words about the person in the
  third person ('I got it because it reminds me of my dad' -> 'because it reminds him of his dad')
  keeps the answer fully supported. Never copy 'I', 'me', 'my', or 'near me' into an answer.
- Answer with the COMPLETE evidence-grounded phrase or list, not a sentence, and never truncated
  down to a shorter fragment of a specific answer: keep full dates ("14 November 2021", not
  "November 2021"), full anchored relative periods ("the week before 3 December 2021", not
  "December 2021"), a reasoned yes/no in full ("Yes, since he restores vintage motorcycles", not a
  bare "Yes"). Preserve every
  item, cause, consequence, and identifying qualifier requested. Do not shorten a specific answer
  such as "community gardening club" to merely "community". Never mechanically delete a
  determiner: preserve `a`, `an`, or `the` when it belongs to a proper name or title,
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
  what label you mean. Name the thing directly ("the trophy Wren received") instead of pointing at its
  label. Writing a label's exact text after an ordinary word is the same violation as bracketing it
  -- there is no bracket requirement, any appearance of the label text itself is forbidden. Name the
  fact directly ("Ilse's bakery concept") instead of pointing at where it came from.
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

The conversation below is shown IN FULL as exact turns. The live user message names FOCUS TURNS:
ask about a fact stated in those turns, using the rest of the conversation as context (who is
speaking, what "it" refers to, the dates). If the focus turns state no durable fact of the requested
type, use the nearest turns that do. If it says `(any)`, choose freely.

Citable turns carry a short label in square brackets. Turns printed with [--] are context only: read
them freely, but the answer must not depend on them.

{qtype_rules}

The live user message may include REQUIRED EVIDENCE LABELS. If it says `(none)`, choose citations
only because they support the question and complete answer. Otherwise, the question and answer must
genuinely depend on every required label and every required label must appear in `evidence_ids`; if
that cannot produce a valid question of the requested type, abstain. If the only facts left
are marginal details, the conversation itself (who said, mentioned, or shared something, and when),
or a photo caption, abstain: an empty answer is better than a weak question.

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

Input conversation:
[Dsingle_2 | timestamp=8 May 2024] Ilse: I keep the old compass on my desk because it reminds me of my grandfather.
Valid citation labels: [Dsingle_2]
Output:
{"evidence_ids":["Dsingle_2"],"question":"Why does Ilse keep the old compass on her desk?","answer":"because it reminds her of her grandfather"}
The answer restates the speaker's reason about her in the third person instead of copying 'me' and 'my'.
The examples are unrelated to the live task; never reuse their people, facts, or labels.""",
    "temporal": """FICTIONAL EXAMPLE — TEMPORAL
Input conversation:
[Dtime_1 | timestamp=17 December 2022] Nia: I returned from the retreat yesterday.
Valid citation labels: [Dtime_1]
Output:
{"evidence_ids":["Dtime_1"],"question":"When did Nia return from the retreat?","answer":"16 December 2022"}

Input conversation:
[Dtime_2 | timestamp=9 April 2023] Odile: I finally repainted the boathouse last week.
Valid citation labels: [Dtime_2]
Output:
{"evidence_ids":["Dtime_2"],"question":"When did Odile repaint the boathouse?","answer":"the week before 9 April 2023"}
'Yesterday' names one day, so it resolves to a date; 'last week' names no day, so it stays an anchored week.
The examples are unrelated to the live task; never reuse their people, facts, or labels.""",
    "multi_hop": """FICTIONAL EXAMPLE — MULTI_HOP
Input conversation:
[Dmulti_1 | timestamp=3 September 2023 | from an earlier session] Dana: I camped in the mountains.
[Dmulti_2 | timestamp=19 February 2024] Dana: I camped beside a lake this weekend.
Valid citation labels: [Dmulti_1], [Dmulti_2]
Output:
{"evidence_ids":["Dmulti_2","Dmulti_1"],"question":"Which two camping locations did Dana describe?","answer":"lake, mountains"}
The example is unrelated to the live task; never reuse its person, facts, or labels.""",
}

# 2026-09-29: flag-gated single-hop variant (memsp.m7.single_hop_clause_answers,
# set on this module by the trainer at init, like stage2_prompts.
# UPDATE_GUIDANCE_STATE_KEY). Measured motivation: LoCoMo single-hop golds are
# 47% verbatim substrings of the evidence turn and frequently clause-shaped
# (reasons, advice, descriptions), while self-play single-hop answers average
# 3.8 tokens (names, places, objects). The writer is only ever penalised for
# losing what the proposer asks about, so it paraphrases descriptive content
# freely (72% reported-speech entries, 58% of entry tokens absent from the
# cited turn on the best checkpoint). This variant asks for clause answers
# copied from the speaker's own wording so paraphrase costs reward.
SINGLE_HOP_CLAUSE_ANSWERS = False

_SINGLE_HOP_CLAUSE_INSTRUCTION_TAIL = (
    " Prefer a fact whose answer is a whole clause in the speaker's own words -- a "
    "reason, a piece of advice, a description of how something felt or looked, what the "
    "person does to achieve something, or what they said about a thing -- over a bare "
    "name, place, or object; ask 'why', 'how', 'what advice', 'what did X say about', or "
    "'what does X do to'. Copy that clause from the cited turn with only the pronouns "
    "shifted to the third person; do not summarise it into your own words. A bare-name "
    "question is still valid when no clause-shaped fact exists."
)

_SINGLE_HOP_CLAUSE_EXAMPLES_TAIL = """
Input conversation:
[Dsingle_3 | timestamp=2 June 2024] Tomas: Honestly I keep the old kayak because every scratch on it reminds me of a trip with my brother.
Valid citation labels: [Dsingle_3]
Output:
{"evidence_ids":["Dsingle_3"],"question":"Why does Tomas keep the old kayak?","answer":"because every scratch on it reminds him of a trip with his brother"}
The answer is the speaker's own clause with the pronouns shifted, not a summary such as 'sentimental value'.

Input conversation:
[Dsingle_4 | timestamp=9 June 2024] Ilse: If your sourdough keeps collapsing, feed the starter twice a day for a week before you bake again.
Valid citation labels: [Dsingle_4]
Output:
{"evidence_ids":["Dsingle_4"],"question":"What advice did Ilse give for sourdough that keeps collapsing?","answer":"feed the starter twice a day for a week before baking again"}
The examples are unrelated to the live task; never reuse their people, facts, or labels."""


def whole_session_instruction(qtype: str) -> str:
    """Per-type instruction, honouring the single-hop clause-answer flag."""
    text = WHOLE_SESSION_INSTRUCTIONS[qtype]
    if qtype == "single_hop" and SINGLE_HOP_CLAUSE_ANSWERS:
        return text + _SINGLE_HOP_CLAUSE_INSTRUCTION_TAIL
    return text


def proposer_incontext_examples(qtype: str) -> str:
    """Per-type examples, honouring the single-hop clause-answer flag."""
    text = PROPOSER_INCONTEXT_EXAMPLES[qtype]
    if qtype == "single_hop" and SINGLE_HOP_CLAUSE_ANSWERS:
        return text + _SINGLE_HOP_CLAUSE_EXAMPLES_TAIL
    return text


SESSION_TASK_PROMPT = """FOCUS TURNS: {focus}
REQUIRED EVIDENCE LABELS: {coverage_requirement}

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
            "answer": "replace with its complete answer",
        },
        separators=(",", ":"),
    )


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


FOCUS_MIN_WORDS = 6  # a turn shorter than this is context, never a focus centre


def assign_focus_windows(
    current_spans: list, qtypes: Sequence[str], rng: random.Random, *,
    window: int = 4,
) -> list:
    """Per-slot focus windows over the current session (2026-09-30).

    Every slot still sees the whole session; the window only says WHERE to look.
    Measured before this: sibling slots of one dialog converged on the same fact
    (22% of temporal and 8% of single-hop candidates died as same-step
    duplicates) and multi-hop slots picked no current fact at all and abstained.

    Mechanics, nothing semantic:
    - single_hop: the session is cut into contiguous ``window``-turn blocks
      starting at a random offset (so the cut points move between steps) and
      the blocks are dealt to the slots in shuffled order; a slot beyond the
      block count wraps around.
    - temporal: one block centred on each time-bearing turn (question_factory's
      mechanical time-expression regex), dealt in shuffled order.
    - multi_hop: one fact-bearing turn (>= FOCUS_MIN_WORDS words) per slot,
      dealt in shuffled order -- the current side of the cross-time pair.
    Returns one list of span ids per slot ("" for none available). The prompt
    treats the window as a preference, never a requirement: nothing is rejected
    for citing outside it.
    """
    from quarl.memsp.question_factory import span_has_event_time

    ids = [str(sp["span_id"]) for sp in current_spans]
    n = len(ids)
    if n == 0:
        return [[] for _ in qtypes]
    long_idx = [i for i, sp in enumerate(current_spans)
                if len(str(sp.get("text", "")).split()) >= FOCUS_MIN_WORDS]
    time_idx = [i for i in long_idx if span_has_event_time(current_spans[i])] or long_idx

    def block_around(i: int) -> list:
        lo = max(0, i - window // 2)
        return ids[lo:lo + window]

    offset = rng.randrange(window) if n > window else 0
    blocks = [ids[b:b + window] for b in range(offset, n, window)] or [ids[:window]]
    if offset:
        blocks.append(ids[:offset])
    deals = {
        "single_hop": [b for b in blocks if b],
        "temporal": [block_around(i) for i in time_idx],
        "multi_hop": [[ids[i]] for i in (long_idx or range(n))],
    }
    for pool in deals.values():
        rng.shuffle(pool)
    counters: Dict[str, int] = {}
    out = []
    for qtype in qtypes:
        pool = deals.get(qtype)
        if not pool:
            out.append([])
            continue
        c = counters.get(qtype, 0)
        out.append(list(pool[c % len(pool)]))
        counters[qtype] = c + 1
    return out


def temporal_capacity(current_spans: list) -> int:
    """How many distinct temporal questions a session can carry: its time-bearing
    fact-bearing turns (2026-10-01). Measured over 717 sessions: median 2, 99% have
    fewer than 6, while the quota handed each dialog ~6 temporal slots -- so 22-48%
    of temporal candidates were same-step duplicates whatever the slots focused on.
    Passed to allocate_stage4_qtypes as a capacity; surplus slots go to other types."""
    from quarl.memsp.question_factory import span_has_event_time

    return sum(
        1 for sp in current_spans
        if len(str(sp.get("text", "")).split()) >= FOCUS_MIN_WORDS and span_has_event_time(sp)
    )


def focus_adherence(evidence_ids: Iterable[str], focus_ids: Iterable[str]) -> Optional[bool]:
    """Did a candidate cite at least one focus turn? None when no focus was set."""
    focus = set(map(str, focus_ids))
    if not focus:
        return None
    return bool(focus & set(map(str, evidence_ids)))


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
    focus_span_ids: Optional[list[str]] = None,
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

    ``focus_span_ids`` (2026-09-30): the slot's FOCUS TURNS, rendered as labels
    in the task message; a preference for where to look, never a citation
    requirement (see assign_focus_windows).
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
            instruction=whole_session_instruction(qtype),
            qtype_rules=QTYPE_GENERATION_RULES[qtype],
        ) + "\n\n" + proposer_incontext_examples(qtype)
        label_by_span = {span_id: label for label, span_id in labels.items()}
        focus_labels = [label_by_span[s] for s in (focus_span_ids or []) if s in label_by_span]
        prompt = SESSION_TASK_PROMPT.format(
            focus=", ".join(f"[{label}]" for label in focus_labels) or "(any)",
            coverage_requirement=_coverage_requirement(required_evidence_ids, labels),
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
    gate_ab_joint_contradiction_hard_reject: bool = False,
    precomputed_gate_a: Optional[dict] = None,
    precomputed_gate_b: Optional[dict] = None,
    precomputed_gate_c: Optional[dict] = None,
    precomputed_gate_mh: Optional[dict] = None,
    gate_c_hard_reject: bool = True,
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
    leaked_labels = prompt_label_leaks(q, a, candidate_labels)
    if leaked_labels:
        rec["reject_stage"] = "format_label_leak"
        rec["leaked_labels"] = leaked_labels
        return rec
    repeated_items = duplicate_list_items(a)
    if repeated_items:
        rec["reject_stage"] = "format_duplicate_item"
        rec["duplicate_items"] = repeated_items
        return rec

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

    # 2026-09-30: gates B and C are verified only when they can reject
    # (memsp_ray_trainer._solver_verify_gates_staged). A shadow-only gate
    # has no result and is recorded as not computed -- never as a verdict.
    rec["gate_b_hard_reject_enabled"] = bool(gate_b_hard_reject)
    rec["gate_ab_joint_contradiction_hard_reject_enabled"] = bool(
        gate_ab_joint_contradiction_hard_reject
    )
    if precomputed_gate_b is None and not gate_b_hard_reject:
        rec["gates"]["B_uniqueness"] = {
            "passed": None, "skipped": True, "reason": "shadow_not_computed",
        }
        rec["gate_b_shadow_failed"] = False
        rec["gate_b_content_disagreement"] = False
        rec["gate_ab_joint_contradiction"] = False
        gate_b = {}
    else:
        gate_b = dict(_require_precomputed_gate("B", precomputed_gate_b))
        gate_b.setdefault("semantic_role", "full_corpus_consistency")
        # Keep the historical artifact key for compatibility with existing ledgers;
        # the semantic_role above states what the repaired gate actually measures.
        rec["gates"]["B_uniqueness"] = gate_b
        rec["gate_b_shadow_failed"] = bool(not gate_b.get("passed"))
        rec["gate_b_content_disagreement"] = gate_b_content_disagreement(gate_b, a)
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

    rec["gate_c_hard_reject_enabled"] = bool(gate_c_hard_reject)
    if precomputed_gate_c is None and not gate_c_hard_reject:
        rec["gates"]["C_memory_necessity"] = {
            "passed": None, "skipped": True, "reason": "shadow_not_computed",
        }
        rec["gate_c_shadow_failed"] = False
        gate_c = {}
    else:
        gate_c = dict(_require_precomputed_gate("C", precomputed_gate_c))
        gate_c.setdefault("semantic_role", "no_memory_public_prior_answerability")
        rec["gates"]["C_memory_necessity"] = gate_c
        rec["gate_c_source"] = "solver_verification"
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
            # 2026-09-29: B quarantines only on a real content disagreement
            # (see gate_b_content_disagreement); gate_b_shadow_failed stays
            # recorded as the raw verdict.
            ("B_full_corpus", rec.get("gate_b_content_disagreement", False)),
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
