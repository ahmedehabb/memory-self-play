"""Evidence-span helpers and gate D (exact-text novelty) shared by MemSP.

Gates A/B/C/MH are verified by the current policy in the trainer
(``memsp_ray_trainer._solver_verify_gates_abc``) and passed to
``live_proposer.gate_candidate``; nothing here calls a model.
"""

import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

QTYPES = ("single_hop", "multi_hop", "temporal", "retention")


# An event-time expression a speaker states about something that happened, as
# opposed to the session's own recording timestamp. These are exactly the spans
# LoCoMo's own temporal answers are derived from: "I went to the pottery fair
# yesterday" recorded on day D becomes the gold "the day before D". They occur
# in 9.4% of turns and 22.6% of three-turn windows across the corpus.
EVENT_TIME_RE = re.compile(
    r"\b("
    r"yesterday|today|tonight|tomorrow"
    r"|last\s+(night|week|weekend|month|year|summer|winter|spring|fall"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|this\s+(morning|afternoon|evening|week|weekend|month|year)"
    r"|next\s+(week|month|year)"
    r"|(a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple\s+of|few|\d+)"
    r"[\s-]+(day|week|month|year)s?\s+ago"
    r"|(in|since|back\s+in)\s+(19|20)\d\d"
    r"|(19|20)\d\d"
    r"|the\s+other\s+day"
    r"|earlier\s+this\s+(week|month|year)"
    r"|(?:while\s+)?growing\s+up"
    r"|during\s+(?:my|his|her|their|[A-Z][A-Za-z'-]+(?:'s)?)?\s*childhood"
    r"|as\s+(?:a|an)\s+(?:child|teenager|teen|young\s+adult)"
    r")\b",
    re.I,
)


def span_has_event_time(span) -> bool:
    return bool(EVENT_TIME_RE.search(str(span.get("text", ""))))


# ---------------------------------------------------------------- span sampling

def sample_spans(sessions, qtype, rng, span_turns=3):
    """Return list of spans; a span = {session_id, timestamp, span_id, text}."""

    def make_span(si, ti):
        s = sessions[si]
        turns = s["turns"][ti : ti + span_turns]
        text = " | ".join(f"{t['speaker']}: {t['text']}" for t in turns)
        return {
            "session_id": s["session_id"],
            "timestamp": s.get("timestamp", ""),
            "span_id": f"{s['session_id']}:{ti}",
            "text": text,
        }

    n_sess = len(sessions)
    if qtype == "multi_hop":
        raise RuntimeError(
            "legacy lexical multi-hop pair sampling is retired; use dense raw-session "
            "retrieval plus the 2-N evidence-graph proposer"
        )
    if qtype == "temporal":
        # A uniformly random window usually states no event time at all, and the
        # generator then has nothing to ask "when" about. Its old instruction let
        # it fall back to asking when something was *said*, whose answer is just
        # the session timestamp already stapled to every memory entry: 73.8% of
        # accepted temporal training questions took that shape, against 1.6% of
        # LoCoMo's own 321 temporal questions. Draw a bounded candidate set and
        # prefer windows that actually carry an event-time expression. This is
        # eligibility sampling exactly like the multi_hop branch above -- the
        # gates stay authoritative, and a stream with no such window still
        # yields its random draw rather than failing.
        candidates = []
        for si, session in enumerate(sessions):
            n_starts = max(1, len(session["turns"]) - span_turns + 1)
            starts = list(range(n_starts))
            if len(starts) > 8:
                starts = rng.sample(starts, 8)
            candidates.extend(make_span(si, start) for start in starts)
        eligible = [span for span in candidates if span_has_event_time(span)]
        if eligible:
            return [rng.choice(eligible)]
    si = rng.randrange(n_sess)
    ti = rng.randrange(max(1, len(sessions[si]["turns"]) - span_turns + 1))
    return [make_span(si, ti)]


def chronological_spans(sessions, span_turns=3):
    """Render the closed dialog corpus without retrieval or shuffled chronology."""
    spans = []
    for s in sessions:
        for ti in range(0, max(1, len(s["turns"]) - span_turns + 1), span_turns):
            spans.append({
                "span_id": f"{s['session_id']}:{ti}",
                "timestamp": s.get("timestamp", ""),
                "text": " | ".join(
                    f"{t['speaker']}: {t['text']}" for t in s["turns"][ti : ti + span_turns]
                ),
            })
    return spans


_AUDIT_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "in", "is", "it", "of", "on", "or", "the", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with", "would",
}


def retrieve_audit_spans(question, answer, evidence_spans, sessions, limit=20):
    """Legacy lexical diagnostic; never use this to produce Gate-B results.

    Kept only to read historical artifacts and explicit offline probes. Live and
    admissible replay paths must construct Gate B with dense raw-session retrieval
    and pass that corpus explicitly; silently falling back here invalidates
    retrieval provenance.
    """
    corpus = chronological_spans(sessions)
    # Match the solver's information boundary: retrieval may use the question,
    # never the proposed/gold answer.  Including `answer` here previously leaked
    # the target into Gate B and could surface evidence a real solver could not.
    query = {
        t for t in re.findall(r"\w+", question.lower())
        if t not in _AUDIT_STOP and len(t) > 2
    }
    scored = []
    for pos, span in enumerate(corpus):
        terms = set(re.findall(r"\w+", span["text"].lower()))
        overlap = len(query & terms)
        scored.append((overlap, pos, span))

    # A pure recency tie-break contradicted this gate's supersession purpose:
    # when many old/new mentions had equal overlap, the bounded top-20 view
    # retained only the newest ones and could not compare the prior state. For
    # each relevance level, alternate newest and oldest matches. Relevance
    # still dominates, while both chronological ends remain observable.
    ranked = []
    for overlap in sorted({item[0] for item in scored if item[0] > 0}, reverse=True):
        group = sorted(
            (item for item in scored if item[0] == overlap),
            key=lambda item: item[1],
        )
        left, right = 0, len(group) - 1
        take_newest = True
        while left <= right:
            index = right if take_newest else left
            ranked.append(group[index][2])
            if take_newest:
                right -= 1
            else:
                left += 1
            take_newest = not take_newest
    # Zero-overlap chunks are only bounded fallback context. Keep them in
    # chronology rather than allowing arbitrary recency to masquerade as
    # question relevance.
    ranked.extend(
        item[2] for item in sorted(scored, key=lambda item: item[1])
        if item[0] == 0
    )
    chosen = {}
    for span in evidence_spans:
        chosen[span["span_id"]] = span
    for span in ranked:
        if len(chosen) >= limit:
            break
        chosen.setdefault(span["span_id"], span)

    def order(span):
        m = re.match(r"s(\d+):(\d+)", span["span_id"], re.I)
        return (int(m.group(1)), int(m.group(2))) if m else (10**9, 10**9)

    return sorted(chosen.values(), key=order)


def render_spans(spans):
    # IDs are part of the verifier protocol: the closed-corpus auditor must cite
    # evidence that we can check mechanically. They are metadata, never answers.
    return "\n".join(
        f"[span_id={sp['span_id']} | timestamp={sp['timestamp']}] {sp['text']}" for sp in spans
    )


def render_search_result_json(
    spans, search_calls_remaining=0, *, include_provenance=False,
):
    """Render direct gate evidence in the real search-tool response shape."""
    if not spans:
        result = "no results"
    else:
        result = []
        for i, sp in enumerate(spans):
            item = {
                "id": f"m{i + 1}",
                "fact": sp["text"],
                "recorded_at": [sp.get("timestamp", "unknown")],
                # 2026-10-13: no "history" list -- the live tool (memory_tool) no
                # longer returns one; UPDATE overwrites.
            }
            if include_provenance:
                # The composition verifier receives no proposer question,
                # answer, scope, or relation. Raw source chronology is safe
                # provenance and prevents it from having to guess which
                # endpoint is historical when timestamps are coarse/equal.
                item["source_kind"] = sp.get("source_kind", "unknown")
                item["source_span_id"] = sp.get("span_id", "unknown")
            result.append(item)
    # Same shape as the live search tool, which states the remaining budget
    # and nothing else (no "answer now" instruction since 2026-10-05).
    payload = {
        "result": result,
        "search_calls_remaining": int(search_calls_remaining),
    }
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------- generation

class Factory:
    """Gate D: exact-text novelty dedup state. Plain Python, no model calls.

    Gates A/B/C/MH are NOT implemented here: the live trainer verifies them
    with the current policy (memsp_ray_trainer._solver_verify_gates_abc) and
    passes the results into ``live_proposer.gate_candidate``.
    """

    def __init__(self, dedup_threshold=0.7):
        self.dedup_threshold = dedup_threshold
        self.dedup_buffers = {}  # stream_id -> [normalized questions]

    def gate_d(self, stream_id, q):
        # 2026-09-09: was token-Jaccard fuzzy matching against
        # dedup_threshold -- removed project-wide per explicit user
        # direction ("I dont want any jaccard in the project ?? bec it has
        # a lot of false positives"). A question that merely shares several
        # words with a prior one (a common, legitimate outcome when several
        # questions are drawn from the same conversation) is not the same
        # question; exact normalized-text match is the only comparison that
        # cannot misfire on a genuinely different, independently valid
        # question.
        normalized = " ".join(re.findall(r"\w+", q.lower()))
        buf = self.dedup_buffers.setdefault(stream_id, [])
        if normalized in buf:
            return False
        buf.append(normalized)
        return True
