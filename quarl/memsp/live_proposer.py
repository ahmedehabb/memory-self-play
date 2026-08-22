"""M7 (stage 3): in-loop trainable question proposer.

The proposer seat joins the self-play game: the POLICY generates questions from
whole sessions during training (replacing the frozen offline factory of M3), gates
A-D verify them in-loop, and the proposer is rewarded by the intermediate difficulty
of its accepted questions measured on the SAME step's solver outcomes — SSP's
minimax surrogate r = 4*s*(1-s), zero at s=0 and s=1, maximal at s=0.5.

Gates come from question_factory, so the live proposer and the offline factory
apply the same verification. Prompts no longer do: the offline factory generates
from a sampled 3-turn excerpt, while every prompt here shows a whole session and
has the proposer cite the turns it used (2026-08-05, see WHOLE_SESSION_QTYPES).
There is no offline pool anymore (removed 2026-07-27, user directive): a dialog
with zero valid candidates contributes no questions at all -- see
grouped_stage4_question_sources in memsp_ray_trainer.py.
"""

import json
import random
import re
from typing import Dict, Optional, Tuple

from quarl.memsp.question_factory import (
    Factory,
    sample_distractors,
    span_has_event_time,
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
# Multi-hop already did the right thing (whole current session as exact turns,
# proposer cites what it used); this generalizes that mechanism to the rest.
#
# ``citable`` is the subset a candidate may cite, which is what every gate then
# treats as its evidence; the remaining turns are shown as context only. The
# eligibility filters the old span sampling enforced implicitly (temporal needs
# an event-time turn, retention needs M_k provenance) survive as that subset,
# so widening the VIEW does not widen what counts as valid evidence.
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

# The excerpt-era instructions say "the excerpt"; under a whole-session view
# that wording would point at nothing. Same task, restated for the new view.
WHOLE_SESSION_INSTRUCTIONS = {
    "single_hop": (
        "Write ONE factual question about the conversation below whose answer is exactly determined "
        "by the turns you cite. The answer must be the shortest complete evidence-grounded phrase: "
        "an entity, name, place, object, activity, number, cause, or consequence. Preserve every "
        "qualifier needed to identify the answer."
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
        "Write ONE factual question about a durable long-term-memory fact in the EARLIER conversation "
        "below whose answer is exactly determined by the turns you cite. Ask about the underlying "
        "fact, not what a speaker said, told, asked, thanked, or promised, and not a greeting, "
        "acknowledgement, generic encouragement, or vague intention to report back. The answer must "
        "be a short span: an entity, name, place, activity, state, or number."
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

Rules:
- The ONLY valid citation labels are the E-number labels printed in the CONVERSATION below. Never
  cite a memory id such as m12, a session id, a turn number, or [--].
- Cite by label, copied exactly as printed, every turn the answer depends on.
- The question must be self-contained: name the people explicitly (no "he/she/they").
- The question must have a single, unambiguous answer determined by the turns you cite.
- Do NOT include the answer in the question.
- Answer with the shortest COMPLETE evidence-grounded phrase or list, not a sentence. Preserve every
  item, cause, consequence, and identifying qualifier requested; do not shorten a specific answer
  such as "community gardening club" to merely "community".
- For an absolute calendar date, spell out the month in the evidence's natural style. Example:
  a turn recorded on 17 December 2022 that says "returned yesterday" should produce
  {{"evidence_ids":["E1"],"question":"When did Nia return?","answer":"16 December 2022"}},
  not an ISO/numeric rewrite such as "2022-12-16" and not the recording date.
- Never write a broad summary question such as "What did they discuss?".
- Never mention turns, labels, excerpts, or the evidence format in the question. Ask naturally about
  the people, events, and time periods.
- If no such question exists, return empty question and answer strings and an empty evidence_ids list.

CONVERSATION:
{pool}

Respond with exactly one JSON object and no other fields:
{{"evidence_ids":["E3"],"question":"...","answer":"..."}}"""

MULTIHOP_PROMPT = """Construct ONE natural multi-hop memory question from the evidence pool below.

The CURRENT SESSION is shown in full as exact turns, so a question may connect distant turns such as
turn 1 and turn 10. RETRIEVED HISTORICAL EVIDENCE contains exact raw turns reached by searching every
current turn against the pre-write memory bank. Memory retrieval only selected candidates; the raw
turns below, not a memory summary, are the evidence.

Every evidence unit carries a short label in square brackets, such as [E7]. Cite evidence only by
these labels, copied exactly as printed. The ONLY valid citation labels are E-number labels; never
cite a memory id such as m12, a session id, or a turn number.

COMPOSITION MODE FOR THIS CANDIDATE:
{composition_requirement}

{coverage_requirement}

Requirements:
- Select at least two distinct evidence labels, including at least one CURRENT SESSION label. They
  may both come from CURRENT SESSION, or pair it with RETRIEVED HISTORICAL EVIDENCE -- either is a
  genuine composition.
- The answer must require every selected label. Removing any selected label must make the answer
  impossible from the remaining selected evidence.
- Every selected label must state an answer-bearing fact. A turn that merely asks for the missing
  fact, greets someone, or acknowledges another turn is not evidence for that fact.
- Let the evidence determine the connection. Do not emit or predict a relation label.
- Do not staple independent questions together and do not invent a connection.
- Ask naturally without mentioning evidence, labels, turns, retrieval, or conversations.
- Use an explicit person/entity and enough concrete anchors for memory search.
- The answer must directly and completely answer every clause in the question. For example, if a
  question asks "which activity and why," an answer naming only the activity is INVALID; include
  both the activity and the reason, or ask a one-part question instead.
- Keep the complete answer concise and under 120 characters. A short list or clause is allowed; do
  not truncate away a requested component merely to make it a few words. Never copy a whole turn,
  and never include the bracketed label, the timestamp, or the leading "Speaker:" prefix in the
  answer. The answer must not appear in the question.
- If no genuine composition exists, return empty question and answer strings and an empty
  evidence_ids list.

CURRENT SESSION:
{current}

RETRIEVED HISTORICAL EVIDENCE:
{historical}

Respond with exactly one JSON object and no other fields:
{{"evidence_ids":["E1","E9"],"question":"...","answer":"..."}}"""

MEMORY_CONTEXT_TEMPLATE = (
    "Your current memory of the conversation so far (facts you may reference; questions should be "
    "answerable using this memory plus the recent conversation):\n{memory}\n\n"
)

MULTIHOP_COMPOSITION_REQUIREMENTS = {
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
        return "No evidence label is pre-assigned for this candidate."
    label_by_span = {span_id: label for label, span_id in labels.items()}
    required_labels = [label_by_span[span_id] for span_id in required_span_ids]
    rendered = ", ".join(f"[{label}]" for label in required_labels)
    return (
        f"COVERAGE TARGET: the question and answer must genuinely depend on {rendered}, "
        "and every target must appear in evidence_ids. You may cite additional labels. "
        "If the target cannot support a valid durable-memory question of the requested "
        "type, return the specified empty JSON instead of switching to an easier turn."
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

    Not every type is answerable in every window: retention needs a prefix turn
    that pre-write M_k demonstrably represents, temporal needs a turn stating an
    event time (without one the only answerable "when" is the session timestamp
    already stapled to every memory entry -- once 73.8% of accepted temporal
    questions), and multi_hop needs at least two evidence turns, which depends
    on a memory-search round-trip the caller performs.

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
        if any(span_has_event_time(span) for span in current):
            feasible.add("temporal")
    if retention_prefix_sessions(prefix_sessions, memory_entries):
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


def choose_coverage_target(
    spans: list, usage: Dict[str, int], rng: random.Random, *, current_only: bool = False,
) -> list[str]:
    """Assign one least-used evidence span to a proposer slot.

    Independent whole-session generations otherwise converge on the same long,
    concrete, easy-to-question turns.  This is content-agnostic coverage: it
    uses only span identity, never benchmark labels or a handcrafted durability
    classifier.  The proposer may decline when the assigned turn truly cannot
    support a valid durable-memory question.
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
        eligible = retention_prefix_sessions(prefix_sessions, memory_entries)
        if not eligible:
            raise ValueError(
                "retention needs a prefix turn represented in pre-write M_k; "
                "draw from feasible_stage4_qtypes instead"
            )
        # One prefix session, shown whole. Restricting to a single session keeps
        # `distance` (sessions between the probe and now) exact for every
        # citable turn in the pool.
        session_index = rng.choice(eligible)
        provenance = provenance_turn_ids(memory_entries)
        context = exact_turn_spans([prefix_sessions[session_index]], "historical")
        citable = [span for span in context if span["span_id"] in provenance]
        distance = (
            len(prefix_sessions) + len(new_sessions) - 1
        ) - session_index
        return citable, context, distance

    context = exact_turn_spans(new_sessions, "current")
    if not context:
        raise ValueError(
            "stage4_evidence_pool needs at least one dialogue turn in the new "
            "sessions; an empty evidence pool cannot support any question"
        )
    if qtype == "temporal":
        citable = [span for span in context if span_has_event_time(span)]
        if not citable:
            raise ValueError(
                "temporal needs a turn stating an event time; draw from "
                "feasible_stage4_qtypes instead"
            )
        return citable, context, 0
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
    composition_mode: str = "bridge",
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
    builds its own two-part view (current session + retrieved historical) and
    is the one type that does not take it.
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
        prompt = MULTIHOP_PROMPT.format(
            composition_requirement=MULTIHOP_COMPOSITION_REQUIREMENTS[composition_mode],
            coverage_requirement=_coverage_requirement(required_evidence_ids, labels),
            current=render_labeled_spans(current, labels) or "(empty)",
            historical=render_labeled_spans(historical, labels) or "(empty)",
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
            pool=render_evidence_pool(context_spans, labels) or "(empty)",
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
    if q and a and len(a) < 120 and a.lower() not in q.lower():
        return q, a, evidence_ids
    return None, None, []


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
    gate_ab_joint_contradiction_hard_reject: bool = False,
    precomputed_gate_a: Optional[dict] = None,
    precomputed_gate_b: Optional[dict] = None,
    precomputed_gate_c: Optional[dict] = None,
    precomputed_gate_mh: Optional[dict] = None,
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

    if re.search(r"\b(?:first|second|both|provided)\s+(?:excerpt|excerpts)\b", q, re.I):
        rec["gates"]["format"] = {
            "passed": False, "reason": "forbidden_excerpt_reference"
        }
        rec["reject_stage"] = "gate_format"
        return rec
    # E-labels are prompt-local protocol identifiers, never part of the task.
    # This is an exact contract check rather than a lexical quality heuristic:
    # allowing them into either field makes the saved question/answer depend on
    # labels the downstream solver will never receive.
    if re.search(r"\bE\d+\b", f"{q}\n{a}", re.I):
        rec["gates"]["format"] = {
            "passed": False, "reason": "forbidden_evidence_label_reference"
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
    if qtype == "temporal" and temporal_answer_is_bare_relative(a):
        rec["gates"]["T_absolute_answer"] = {
            "passed": False, "reason": "relative_answer"
        }
        rec["reject_stage"] = "gate_T"
        return rec
    rec["gates"]["T_absolute_answer"] = {"passed": True}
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
    rec["gates"]["C_memory_necessity"] = gate_c
    rec["gate_c_source"] = (
        "solver_verification" if precomputed_gate_c is not None else "gate_C_verifier"
    )
    if gate_c.get("passed") is None:
        rec["selection_stage"] = "gate_C_verification_inconclusive"
        rec["verification_inconclusive"] = True
        rec["verification_inconclusive_stage"] = "gate_C"
        return rec
    if gate_c.get("passed") is False:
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

    rec["valid"] = True
    return rec
