"""M7 (stage 3): in-loop trainable question proposer.

The proposer seat joins the self-play game: the POLICY generates span-conditioned
questions during training (replacing the frozen offline factory of M3), gates A-D
verify them in-loop, and the proposer is rewarded by the intermediate difficulty
of its accepted questions measured on the SAME step's solver outcomes — SSP's
minimax surrogate r = 4*s*(1-s), zero at s=0 and s=1, maximal at s=0.5.

Prompts and gates are imported from question_factory so the live proposer and the
offline factory sample the same question distribution; only the generator changes
(policy rollout instead of a frozen endpoint). There is no offline pool anymore
(removed 2026-07-27, user directive): a dialog with zero valid candidates
contributes no questions at all -- see grouped_stage4_question_sources in
memsp_ray_trainer.py.
"""

import json
import random
import re
from typing import Dict, List, Optional, Tuple

from quarl.memsp.question_factory import (
    GEN_INSTRUCTIONS,
    GEN_PROMPT,
    QTYPES,
    Factory,
    generation_schema,
    render_spans,
    sample_distractors,
    sample_spans,
    span_has_event_time,
)

PROPOSER_SYSTEM = (
    "You write questions about durable long-term-memory facts. Target the underlying event, state, "
    "preference, plan, relationship, possession, location, or temporal change—not dialogue wording "
    "or a conversational act such as what someone said, told, asked, thanked, or promised."
)

# stage-4 qtypes: questions across the memory/session boundary. Evidence spans are
# always RAW session text (never the memory artifact) — memory may be stale or
# wrong, and grounding questions in it would let the writer define its own exam.
STAGE4_INSTRUCTIONS = {
    "retention": (
        "Write ONE factual question about a durable long-term-memory fact in the EARLIER conversation "
        "excerpt below whose answer is exactly determined by it. Ask about the underlying fact, not "
        "what a speaker said, told, asked, thanked, or promised and not a greeting, acknowledgement, "
        "generic encouragement, or vague intention to report back. The answer must be a short span: "
        "an entity, name, place, activity, state, or number."
    ),
}

MULTIHOP_PROMPT = """Construct ONE natural multi-hop memory question from the evidence pool below.

The CURRENT SESSION is shown in full as exact turns, so a question may connect distant turns such as
turn 1 and turn 10. RETRIEVED HISTORICAL EVIDENCE contains exact raw turns reached by searching every
current turn against the pre-write memory bank. Memory retrieval only selected candidates; the raw
turns below, not a memory summary, are the evidence.

Every evidence unit carries a short label in square brackets, such as [E7]. Cite evidence only by
these labels, copied exactly as printed.

Requirements:
- Select at least two distinct evidence labels, including at least one CURRENT SESSION label.
- The answer must require every selected label. Removing any selected label must make the answer
  impossible from the remaining selected evidence.
- Let the evidence determine the connection. Do not emit or predict a relation label.
- Do not staple independent questions together and do not invent a connection.
- Ask naturally without mentioning evidence, labels, turns, retrieval, or conversations.
- Use an explicit person/entity and enough concrete anchors for memory search.
- The answer must be one short canonical span: under 120 characters, and normally only a few words.
  Never copy a whole turn, and never include the bracketed label, the timestamp, or the leading
  "Speaker:" prefix in the answer. The answer must not appear in the question.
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


def render_labeled_spans(spans: list, labels: Dict[str, str]) -> str:
    """Render evidence with its dense label instead of its raw span ID."""
    label_by_span = {span_id: label for label, span_id in labels.items()}
    return "\n".join(
        f"[{label_by_span[sp['span_id']]} | timestamp={sp['timestamp']}] {sp['text']}"
        for sp in spans
    )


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
    sessions = {str(session["session_id"]): session for session in prefix_sessions}
    entries = {
        str(entry.get("id")): entry
        for entry in memory_entries or []
        if entry.get("id") is not None
    }
    spans, seen = [], set()
    for memory_id in retrieved_memory_ids:
        entry = entries.get(str(memory_id))
        if entry is None:
            continue
        for source_id in entry.get("source_span_ids", []) or []:
            match = re.fullmatch(r"(.+):(\d+)", str(source_id))
            if not match or str(source_id) in seen:
                continue
            session = sessions.get(match.group(1))
            turn_index = int(match.group(2))
            if session is None or not (1 <= turn_index <= len(session.get("turns", []))):
                continue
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
    retrieved, seen = [], set()
    max_rank = max((len(hits) for hits in query_results), default=0)
    for rank in range(max_rank):
        for query_hits in query_results:
            if rank >= len(query_hits):
                continue
            hit = query_hits[rank]
            document = hit.get("document", hit) if isinstance(hit, dict) else {}
            memory_id = str(document.get("id", "")).strip()
            if memory_id and memory_id not in seen:
                seen.add(memory_id)
                retrieved.append(memory_id)
                if limit is not None and len(retrieved) >= limit:
                    return retrieved
    return retrieved


def memory_provenance_span_candidates(
    prefix_sessions: list,
    memory_entries: list,
) -> list:
    """Return raw old spans that are demonstrably represented in pre-write M_k.

    Retention probes train the current writer to preserve observable memory,
    not to recover arbitrary old history it never sees. Every candidate must
    therefore start from an M_k entry with trusted source provenance and map
    that provenance back to a raw prefix span for proposer grounding/gating.
    """
    by_session = {
        session["session_id"]: (index, session)
        for index, session in enumerate(prefix_sessions)
    }
    candidates, seen = [], set()
    for entry in memory_entries or []:
        for source_id in entry.get("source_span_ids", []) or []:
            match = re.fullmatch(r"(s\d+):(\d+)", str(source_id), re.I)
            if not match or match.group(1) not in by_session:
                continue
            old_index, session = by_session[match.group(1)]
            turn_index = max(0, int(match.group(2)) - 1)
            start = max(0, turn_index - 1)
            span_id = f"{session['session_id']}:{start}"
            if span_id in seen:
                continue
            seen.add(span_id)
            turns = session["turns"][start:start + 3]
            candidates.append(({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": span_id,
                "text": " | ".join(
                    f"{turn['speaker']}: {turn['text']}" for turn in turns
                ),
            }, old_index))
    return candidates


def _temporal_span(sessions: list, rng: random.Random) -> dict:
    """Prefer excerpts that state an event time, not merely a session time.

    Keep this live route on the same eligibility predicate as the offline
    factory.  The prior independent cue matcher counted generic words such as
    ``later`` and then used communication-act presence as a *positive*
    tie-breaker.  That quietly steered the live proposer back toward the
    "when was it mentioned?" curriculum the temporal prompt now rejects.
    """
    candidates = []
    for session in sessions:
        for start in range(0, max(1, len(session["turns"]) - 2)):
            turns = session["turns"][start:start + 3]
            text = " | ".join(f"{t['speaker']}: {t['text']}" for t in turns)
            candidates.append({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{start}",
                "text": text,
            })
    if not candidates:
        raise ValueError("temporal sampling requires at least one dialogue turn")
    eligible = [span for span in candidates if span_has_event_time(span)]
    # If no event-time span exists, still provide a deterministic raw excerpt;
    # the proposer instruction must decline with empty q/a. Never replace the
    # missing event time with the recording timestamp.
    return rng.choice(eligible or candidates)


def sample_stage4_task(
    prefix_sessions: list, new_sessions: list, quota: Dict[str, float], rng: random.Random,
    memory_entries: Optional[list] = None,
) -> Tuple[str, list, int]:
    """Stage 4: sample a qtype + evidence spans for a (M_k, new sessions) episode.

    retention  -> one M_k-provenance-backed PREFIX span
    multi_hop  -> placeholder only; the trainer builds the exact-turn evidence pool
    others     -> span(s) from the NEW sessions (fresh-ingestion questions)

    Returns (qtype, spans, distance) with distance = sessions between the oldest
    evidence span and the current ingestion point (0 for new-only questions).
    """
    qtype = rng.choices(list(quota), weights=list(quota.values()))[0]
    if qtype == "retention" and not prefix_sessions:
        qtype = "single_hop"

    k = len(prefix_sessions)
    retention_candidates = memory_provenance_span_candidates(
        prefix_sessions, memory_entries or []
    )

    def retention_or_new():
        if retention_candidates:
            span, src = rng.choice(retention_candidates)
            return "retention", [span], (k + len(new_sessions) - 1) - src
        return "single_hop", sample_spans(new_sessions, "single_hop", rng), 0

    if qtype == "retention":
        return retention_or_new()
    if qtype == "temporal":
        return qtype, [_temporal_span(new_sessions, rng)], 0
    if qtype == "multi_hop":
        # Placeholder only. The trainer replaces it with all exact current
        # turns plus exact historical turns returned by batched memory search.
        return qtype, sample_spans(new_sessions, "single_hop", rng), 0
    spans = sample_spans(new_sessions, qtype, rng)
    return qtype, spans, 0


def sample_proposer_task(meta: dict, quota: Dict[str, float], rng: random.Random) -> Tuple[str, list]:
    """Pick a qtype under the quota (respecting window constraints) and sample spans."""
    qtype = rng.choices(list(quota), weights=list(quota.values()))[0]
    sessions = json.loads(meta["sessions"]) if isinstance(meta["sessions"], str) else meta["sessions"]
    spans = sample_spans(sessions, qtype, rng)
    return qtype, spans


def build_proposer_row(
    window_id: str, stream_id: str, qtype: str, spans: list, index: int,
    memory_text: Optional[str] = None,
) -> dict:
    """RLHFDataset-compatible row for one proposer generation prompt.

    memory_text (stage 4): M_k shown as CONTEXT so the proposer learns to ask
    actionable questions; evidence + gating stay anchored to raw session text.
    """
    if qtype == "multi_hop":
        labels = evidence_label_map(spans)
        current = [span for span in spans if span.get("source_kind") == "current"]
        historical = [span for span in spans if span.get("source_kind") != "current"]
        prompt = MULTIHOP_PROMPT.format(
            current=render_labeled_spans(current, labels) or "(empty)",
            historical=render_labeled_spans(historical, labels) or "(empty)",
        )
    else:
        instruction = {**GEN_INSTRUCTIONS, **STAGE4_INSTRUCTIONS}[qtype]
        prompt = GEN_PROMPT.format(
            instruction=instruction, spans=render_spans(spans),
            schema=generation_schema(qtype, len(spans)),
        )
    if memory_text is not None:
        prompt = MEMORY_CONTEXT_TEMPLATE.format(memory=memory_text or "- (empty)") + prompt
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
            "need_tools_kwargs": False,
        },
    }


def parse_candidate_details(
    text: str,
    qtype: Optional[str] = None,
    allowed_evidence_ids: Optional[set] = None,
    evidence_label_map: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], Optional[str], list]:
    """Accept only the exact prompted JSON object; never extract or coerce it.

    ``evidence_label_map`` resolves the dense ``E#`` labels the multi-hop prompt
    prints back to exact span IDs. When supplied, the emitted labels must all
    be keys of that map and the returned evidence IDs are the mapped span IDs,
    so every downstream gate and artifact keeps working on span IDs unchanged.
    When it is ``None`` the citation alphabet stays the raw span IDs, which is
    what the offline factory path and the older tests exercise.
    """
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None, None, []
    if not isinstance(obj, dict) or "question" not in obj or "answer" not in obj:
        return None, None, []
    evidence_ids = []
    if qtype == "multi_hop":
        if set(obj) != {"evidence_ids", "question", "answer"}:
            return None, None, []
        raw_ids = obj.get("evidence_ids")
        if not isinstance(raw_ids, list) or len(raw_ids) < 2:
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
    enable_gate_q: bool = True,
) -> dict:
    """Run gates A-C on a parsed candidate (gate D separately: shared buffer).

    Mirrors Factory.process_window minus generation. Returns
    {valid, q, a, qtype, reject_stage, relabeled} with (q, a) possibly
    relabeled to the latest state by gate B.

    enable_gate_q (2026-07-27, user-directed experiment): gate_Q is the only
    gate in this chain that's a subjective LLM-taste audit (atomic/unambiguous/
    lexical-anchors) rather than a functional test against evidence, unlike
    gate_A/gate_C/gate_MH below (all "does the evidence/model actually support
    this claim", closer to SSP's own search-validated design). It's also the
    dominant rejection reason (26-40% of attempts) and a major driver of the
    ~78% of step wall-clock time spent on judge calls (qproposer_gates alone:
    40-51% of every step). Default stays True (no behavior change for any
    existing launcher); set False to test whether the existing downstream
    solver-accuracy reward (`_compute_qproposer_rewards`'s minimax signal,
    already SSP-style and already built) is sufficient to keep question
    quality in check on its own, the way SSP's own proposer has no separate
    upfront quality-audit gate at all.
    """
    rec = {
        "valid": False, "q": q, "a": a, "qtype": qtype,
        "reject_stage": None, "relabeled": False, "mh_downgraded": False,
        "gates": {},
    }

    if re.search(r"\b(?:first|second|both|provided)\s+(?:excerpt|excerpts)\b", q, re.I):
        rec["gates"]["format"] = {
            "passed": False, "reason": "forbidden_excerpt_reference"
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
    if qtype == "temporal" and re.search(
        r"\b(?:today|yesterday|tomorrow|recently|last\s+\w+|next\s+\w+|\d+\s+\w+\s+ago)\b",
        a, re.I,
    ):
        rec["gates"]["T_absolute_answer"] = {
            "passed": False, "reason": "relative_answer"
        }
        rec["reject_stage"] = "gate_T"
        return rec
    rec["gates"]["T_absolute_answer"] = {"passed": True}
    gate_a = factory.gate_a_details(q, a, list(spans), distractor_spans, rng)
    rec["gates"]["A_grounding"] = gate_a
    if not gate_a["passed"]:
        rec["reject_stage"] = "gate_A"
        return rec
    # Verifier-derived support for live questions. This is useful provenance,
    # but unlike benchmark evidence it is not treated as infallible gold.
    rec["evidence_span_ids"] = gate_a.get("supporting_span_ids", [])
    rec["evidence_source"] = "gate_A_verifier"

    # Multi-hop / cross-time must genuinely need both spans (leave-one-out).
    # Do not silently turn failed hard-question attempts into easy questions;
    # that lets the proposer satisfy its quota without learning composition.
    if qtype == "multi_hop" and len(spans) >= 2:
        if type(factory).gate_mh_necessity is not Factory.gate_mh_necessity:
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
        if not gate_mh["passed"]:
            rec["reject_stage"] = "gate_MH"
            return rec
    else:
        rec["gates"]["MH_necessity"] = {
            "passed": None, "skipped": True, "reason": "not_multi_hop"
        }

    gate_b = factory.gate_b_details(q, a, spans, sessions, rng)
    rec["gates"]["B_uniqueness"] = gate_b
    verdict, q2, a2 = (
        gate_b["verdict"], gate_b["question"], gate_b["answer"]
    )
    if verdict == "reject":
        rec["reject_stage"] = "gate_B"
        return rec
    if verdict == "relabeled":
        # A correction is evidence that the emitted candidate was wrong.  Do
        # not train on a judge-authored replacement as if the proposer wrote it.
        rec["reject_stage"] = "gate_B"
        return rec

    if type(factory).gate_c is not Factory.gate_c:
        gate_c = {
            "passed": bool(factory.gate_c(q, a)),
            "implementation": "boolean_override",
        }
    else:
        gate_c = factory.gate_c_details(q, a)
    rec["gates"]["C_memory_necessity"] = gate_c
    if not gate_c["passed"]:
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
