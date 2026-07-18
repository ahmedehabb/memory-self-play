"""M7 (stage 3): in-loop trainable question proposer.

The proposer seat joins the self-play game: the POLICY generates span-conditioned
questions during training (replacing the frozen offline factory of M3), gates A-D
verify them in-loop, and the proposer is rewarded by the intermediate difficulty
of its accepted questions measured on the SAME step's solver outcomes — SSP's
minimax surrogate r = 4*s*(1-s), zero at s=0 and s=1, maximal at s=0.5.

Prompts and gates are imported from question_factory so the live proposer and the
offline factory sample the same question distribution; only the generator changes
(policy rollout instead of a frozen endpoint). The offline pool remains as
fallback fill for dialogs where every candidate is rejected, which also mixes
difficulties per dialog (risk register #4).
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
    "cross_time": (
        "Write ONE natural comparison or composition question that strictly requires one fact from "
        "the EARLIER excerpt and one fact from the RECENT excerpt. Do not merely ask for a fact stated "
        "in either excerpt. Compute the final answer from both facts: for example a change status "
        "(yes/no), a before-versus-after pair, a difference, or a union count. A reader given either "
        "excerpt alone must have to answer 'insufficient information'. Never force a relation when "
        "the facts do not describe the same person/entity and topic. The answer must be a short "
        "before-to-after phrase, entity, date, number, or yes/no. In the "
        "JSON, identify fact_from_excerpt_1, fact_from_excerpt_2, and composition before question and "
        "answer. If the excerpts cannot support this without guessing, return empty question and "
        "answer strings."
    ),
    "retention": (
        "Write ONE factual question about a durable long-term-memory fact in the EARLIER conversation "
        "excerpt below whose answer is exactly determined by it. Ask about the underlying fact, not "
        "what a speaker said, told, asked, thanked, or promised and not a greeting, acknowledgement, "
        "generic encouragement, or vague intention to report back. The answer must be a short span: "
        "an entity, name, place, activity, state, or number."
    ),
}

MEMORY_CONTEXT_TEMPLATE = (
    "Your current memory of the conversation so far (facts you may reference; questions should be "
    "answerable using this memory plus the recent conversation):\n{memory}\n\n"
)


def _span_from(session: dict, rng: random.Random, span_turns: int = 3) -> dict:
    ti = rng.randrange(max(1, len(session["turns"]) - span_turns + 1))
    turns = session["turns"][ti : ti + span_turns]
    return {
        "session_id": session["session_id"],
        "timestamp": session.get("timestamp", ""),
        "span_id": f"{session['session_id']}:{ti}",
        "text": " | ".join(f"{t['speaker']}: {t['text']}" for t in turns),
    }


_PAIR_STOP = {
    "about", "after", "again", "also", "been", "could", "from", "have", "just",
    "like", "really", "that", "their", "there", "they", "this", "very", "what",
    "when", "where", "which", "with", "would", "yeah", "your",
}


def _content_terms(span: dict) -> set:
    speaker_terms = {
        token.lower()
        for label in re.findall(r"(?:^|\|)\s*([^:|]+):", span["text"])
        for token in re.findall(r"[A-Za-z][A-Za-z'-]+", label)
    }
    return {
        token for token in re.findall(r"[A-Za-z][A-Za-z'-]+", span["text"].lower())
        if len(token) >= 4 and token not in _PAIR_STOP and token not in speaker_terms
    }


def _related_cross_time_spans(prefix_sessions: list, new_sessions: list,
                              rng: random.Random, candidates: int = 32) -> Tuple[list, int]:
    """Sample a related old/new pair instead of two arbitrary excerpts."""
    old = []
    for _ in range(min(candidates, max(1, len(prefix_sessions) * 3))):
        si = rng.randrange(len(prefix_sessions))
        old.append((si, _span_from(prefix_sessions[si], rng)))
    recent = []
    for session in new_sessions:
        for start in range(0, max(1, len(session["turns"]) - 2), 3):
            turns = session["turns"][start:start + 3]
            recent.append({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{start}",
                "text": " | ".join(f"{t['speaker']}: {t['text']}" for t in turns),
            })
    if len(recent) > candidates:
        recent = rng.sample(recent, candidates)
    scored = []
    for si, a in old:
        ta = _content_terms(a)
        for b in recent:
            tb = _content_terms(b)
            overlap = len(ta & tb)
            jaccard = overlap / max(1, len(ta | tb))
            scored.append((overlap, jaccard, rng.random(), si, a, b))
    _, _, _, si, a, b = max(scored, key=lambda x: (x[0], x[1], x[2]))
    return [a, b], si


def _memory_grounded_cross_time_spans(prefix_sessions: list, new_sessions: list,
                                      memory_entries: list, rng: random.Random):
    """Find an old-memory/new-evidence bridge without forcing a fake relation.

    The old side must be a real memory entry that can be traced back to a raw
    prefix turn.  The new side must mention the same person/entity and at least
    one distinctive topic term.  Returning ``None`` is intentional: some
    windows simply do not support a natural cross-time question.
    """
    by_session = {session["session_id"]: (index, session)
                  for index, session in enumerate(prefix_sessions)}
    recent = []
    for session in new_sessions:
        for start in range(0, max(1, len(session["turns"]) - 2)):
            turns = session["turns"][start:start + 3]
            recent.append({
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{start}",
                "text": " | ".join(f"{turn['speaker']}: {turn['text']}" for turn in turns),
            })

    pairs = []
    for entry in memory_entries or []:
        fact = str(entry.get("fact", entry.get("text", ""))).strip()
        fact_terms = _content_terms({"text": fact})
        for source_id in entry.get("source_span_ids", []) or []:
            match = re.fullmatch(r"(s\d+):(\d+)", str(source_id), re.I)
            if not match or match.group(1) not in by_session:
                continue
            old_index, session = by_session[match.group(1)]
            # Writer provenance is one-based; proposer chunk labels are
            # zero-based. Include local context but preserve a citable label.
            turn_index = max(0, int(match.group(2)) - 1)
            start = max(0, turn_index - 1)
            turns = session["turns"][start:start + 3]
            old = {
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{start}",
                "text": " | ".join(f"{turn['speaker']}: {turn['text']}" for turn in turns),
            }
            speakers = {
                token.lower()
                for turn in turns for token in re.findall(r"[A-Za-z][A-Za-z'-]+", turn["speaker"])
            }
            old_terms = _content_terms(old)
            if not (fact_terms & old_terms):
                continue
            for new in recent:
                new_lower = new["text"].lower()
                shared_people = {name for name in speakers if name in fact.lower() and name in new_lower}
                shared_topics = fact_terms & _content_terms(new)
                if not shared_people or not shared_topics:
                    continue
                pairs.append((len(shared_people), len(shared_topics), rng.random(), old_index,
                              old, new))
    if not pairs:
        return None
    _, _, _, old_index, old, new = max(pairs, key=lambda value: value[:3])
    return [old, new], old_index


def cross_time_span_candidates(prefix_sessions: list, new_sessions: list,
                               memory_entries: list, rng: random.Random,
                               limit: int = 6) -> list:
    """Return several distinct, ranked old/new bridge candidates.

    Lexical relatedness is only a cheap eligibility proposal, not proof of a
    compositional relation.  Returning several pairs lets the frozen semantic
    planner say ``unusable`` without throwing away an otherwise eligible
    window merely because its top lexical pair was a false positive.
    """
    candidates = []
    seen = set()
    # Re-sample because the underlying selector deliberately uses randomized
    # local contexts around provenance anchors.  Deduplication makes the result
    # stable enough for auditing while preserving useful alternative contexts.
    attempts = max(limit * 5, 12)
    for _ in range(attempts):
        result = _memory_grounded_cross_time_spans(
            prefix_sessions, new_sessions, memory_entries, rng
        )
        if result is None:
            break
        spans, old_index = result
        key = tuple(span["span_id"] for span in spans)
        if key in seen:
            continue
        seen.add(key)
        candidates.append((spans, old_index))
        if len(candidates) >= limit:
            break
    return candidates


_TEMPORAL_CUE = re.compile(
    r"\b(?:today|yesterday|tomorrow|last|next|ago|earlier|later|since|until|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|march|april|may|june|july|august|september|october|"
    r"november|december|\d{4}|\d+\s+(?:day|week|month|year)s?)\b",
    re.IGNORECASE,
)


def _temporal_span(sessions: list, rng: random.Random) -> dict:
    """Prefer excerpts with an explicit event-time anchor."""
    candidates = []
    for session in sessions:
        for start in range(0, max(1, len(session["turns"]) - 2)):
            turns = session["turns"][start:start + 3]
            text = " | ".join(f"{t['speaker']}: {t['text']}" for t in turns)
            cues = len(_TEMPORAL_CUE.findall(text))
            communication = int(bool(re.search(
                r"\b(?:said|mentioned|discussed|shared|sent|showed|told)\b", text, re.I
            )))
            candidates.append((cues, communication, rng.random(), {
                "session_id": session["session_id"],
                "timestamp": session.get("timestamp", ""),
                "span_id": f"{session['session_id']}:{start}",
                "text": text,
            }))
    return max(candidates, key=lambda x: (x[0], x[1], x[2]))[3]


def sample_stage4_task(
    prefix_sessions: list, new_sessions: list, quota: Dict[str, float], rng: random.Random,
    memory_entries: Optional[list] = None,
) -> Tuple[str, list, int]:
    """Stage 4: sample a qtype + evidence spans for a (M_k, new sessions) episode.

    cross_time -> one span from a raw PREFIX session + one from a NEW session
    retention  -> one span from a raw PREFIX session
    others     -> span(s) from the NEW sessions (fresh-ingestion questions)

    Returns (qtype, spans, distance) with distance = sessions between the oldest
    evidence span and the current ingestion point (0 for new-only questions).
    """
    qtype = rng.choices(list(quota), weights=list(quota.values()))[0]
    if qtype in ("cross_time", "retention") and not prefix_sessions:
        qtype = "single_hop"
    if qtype == "multi_hop" and len(new_sessions) < 2:
        qtype = "single_hop"
    if qtype == "update":
        # update questions need old state + new state: anchor old span + new span
        qtype = "cross_time" if prefix_sessions else "temporal"

    k = len(prefix_sessions)
    if qtype == "cross_time":
        candidates = cross_time_span_candidates(
            prefix_sessions, new_sessions, memory_entries or [], rng, limit=1
        )
        if not candidates:
            # Do not manufacture a relation. Retention still tests the old
            # memory, while single-hop tests ingestion when no prefix exists.
            if prefix_sessions:
                src = rng.randrange(k)
                return "retention", [_span_from(prefix_sessions[src], rng)], (
                    k + len(new_sessions) - 1
                ) - src
            return "single_hop", sample_spans(new_sessions, "single_hop", rng), 0
        spans, src = candidates[0]
        return qtype, spans, (k + len(new_sessions) - 1) - src
    if qtype == "retention":
        src = rng.randrange(k)
        return qtype, [_span_from(prefix_sessions[src], rng)], (k + len(new_sessions) - 1) - src
    if qtype == "temporal":
        return qtype, [_temporal_span(new_sessions, rng)], 0
    spans = sample_spans(new_sessions, qtype, rng)
    return qtype, spans, 0


def sample_proposer_task(meta: dict, quota: Dict[str, float], rng: random.Random) -> Tuple[str, list]:
    """Pick a qtype under the quota (respecting window constraints) and sample spans."""
    qtype = rng.choices(list(quota), weights=list(quota.values()))[0]
    if qtype == "multi_hop" and meta["n_sessions"] < 2:
        qtype = "single_hop"
    if qtype == "update" and not meta["has_update_signal"]:
        qtype = "temporal"
    sessions = json.loads(meta["sessions"]) if isinstance(meta["sessions"], str) else meta["sessions"]
    spans = sample_spans(sessions, qtype, rng)
    return qtype, spans


def build_proposer_row(
    window_id: str, stream_id: str, qtype: str, spans: list, index: int,
    memory_text: Optional[str] = None, bridge_plan: Optional[dict] = None,
) -> dict:
    """RLHFDataset-compatible row for one proposer generation prompt.

    memory_text (stage 4): M_k shown as CONTEXT so the proposer learns to ask
    actionable questions; evidence + gating stay anchored to raw session text.
    """
    instruction = {**GEN_INSTRUCTIONS, **STAGE4_INSTRUCTIONS}[qtype]
    prompt = GEN_PROMPT.format(
        instruction=instruction, spans=render_spans(spans), schema=generation_schema(qtype)
    )
    if bridge_plan:
        prompt = (
            "A frozen evidence planner verified this composition. Express exactly this information "
            "as one natural question; do not substitute a single-excerpt fact:\n"
            f"{json.dumps(bridge_plan, ensure_ascii=False)}\n\n" + prompt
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


def parse_candidate(text: str, qtype: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Accept only the exact prompted JSON object; never extract or coerce it."""
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(obj, dict) or "question" not in obj or "answer" not in obj:
        return None, None
    required = {"question", "answer"}
    if qtype in ("multi_hop", "cross_time"):
        required.update({"fact_from_excerpt_1", "fact_from_excerpt_2", "composition"})
    if set(obj) != required:
        return None, None
    q, a = obj["question"], obj["answer"]
    if not isinstance(q, str) or not isinstance(a, str):
        return None, None
    q, a = q.strip(), a.strip()
    if q and a and len(a) < 120 and a.lower() not in q.lower():
        return q, a
    return None, None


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
) -> dict:
    """Run gates A-C on a parsed candidate (gate D separately: shared buffer).

    Mirrors Factory.process_window minus generation. Returns
    {valid, q, a, qtype, reject_stage, relabeled} with (q, a) possibly
    relabeled to the latest state by gate B.
    """
    rec = {"valid": False, "q": q, "a": a, "qtype": qtype, "reject_stage": None,
           "relabeled": False, "mh_downgraded": False}

    if re.search(r"\b(?:first|second|both|provided)\s+(?:excerpt|excerpts)\b", q, re.I):
        rec["reject_stage"] = "gate_format"
        return rec

    # Grounding gates answer "is this in the raw text?" but not "is this a
    # well-posed, atomic, searchable task for a solver that sees only memory?"
    if not factory.gate_q(q, a, spans, qtype=qtype):
        rec["reject_stage"] = "gate_Q"
        return rec

    evidence_ids = {sp["span_id"] for sp in spans}
    distractor_spans = sample_distractors(sessions, evidence_ids, rng, factory.distractors)
    if qtype == "temporal" and re.search(
        r"\b(?:today|yesterday|tomorrow|recently|last\s+\w+|next\s+\w+|\d+\s+\w+\s+ago)\b",
        a, re.I,
    ):
        rec["reject_stage"] = "gate_T"
        return rec
    gate_a = factory.gate_a_details(q, a, list(spans), distractor_spans, rng)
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
    if qtype in ("multi_hop", "cross_time") and len(spans) >= 2:
        if not factory.gate_mh_necessity(q, a, list(spans), distractor_spans, rng):
            rec["reject_stage"] = "gate_MH"
            return rec

    verdict, q2, a2 = factory.gate_b(q, a, spans, sessions, rng)
    if verdict == "reject":
        rec["reject_stage"] = "gate_B"
        return rec
    if verdict == "relabeled":
        # A correction is evidence that the emitted candidate was wrong.  Do
        # not train on a judge-authored replacement as if the proposer wrote it.
        rec["reject_stage"] = "gate_B"
        return rec

    if not factory.gate_c(q, a):
        rec["reject_stage"] = "gate_C"
        return rec

    if not skip_dedup and not factory.gate_d(stream_id, q):
        rec["reject_stage"] = "gate_D"
        return rec

    rec["valid"] = True
    return rec
