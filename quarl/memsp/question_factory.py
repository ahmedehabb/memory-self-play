"""Question generation, planning, and gates shared by MemSP.

The ``Factory`` and gate helpers are used by the current live self-play
proposer. The command-line entry point at the bottom is the legacy M3 offline
pool builder; its output is diagnostic/backward-compatible only and is not
loaded by the current MemSP trainer. The frozen planner/judge is served over an
OpenAI-compatible endpoint.

Current live pipeline per candidate:
  1. evidence view      qtype-native raw evidence; multi-hop preserves each current
                        query and its historical search results as one bundle
  2. generation         typed prompt; proposer chooses and cites sufficient evidence
  3. Gate A             typed question quality plus direct-evidence answer/support
  4. Gate B             full-corpus consistency/supersession audit over lexically
                        relevant early and late raw evidence
  5. Gate C             public-prior/no-memory answerability audit; the no-memory
                        solver may use ordinary public knowledge, but not private facts
  6. Gate D             optional historical lexical-novelty selector, not semantic
                        answer validity

Output rows: {stream_id, window_id, q, a, evidence_span_ids, qtype, gates, meta}
Per-gate decisions and shadow disagreements are persisted. A high rejection
rate is not presumed healthy: it must be attributed to generation, schema,
retrieval, or verifier error from the saved evidence and outputs.
"""

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI
from quarl.utils.openai_pool import RoundRobinOpenAI

REPO = Path(__file__).resolve().parents[2]

QTYPES = ("single_hop", "multi_hop", "temporal", "retention")


# An event-time expression a speaker states about something that happened, as
# opposed to the session's own recording timestamp. These are exactly the spans
# LoCoMo's own temporal answers are derived from: "I went to a LGBTQ support
# group yesterday" recorded 8 May 2023 becomes the gold "7 May 2023". They occur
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


def sample_distractors(sessions, evidence_ids, rng, k, span_turns=3):
    evidence_ranges = []
    for evidence_id in evidence_ids:
        match = re.fullmatch(r"s(\d+):(\d+)", evidence_id, re.I)
        if match:
            evidence_ranges.append((int(match.group(1)), int(match.group(2)),
                                    int(match.group(2)) + span_turns))

    def overlaps_evidence(session_num, start):
        end = start + span_turns
        return any(
            session_num == ev_session and start < ev_end and ev_start < end
            for ev_session, ev_start, ev_end in evidence_ranges
        )

    spans = []
    for session_num, s in enumerate(sessions, start=1):
        for ti in range(0, max(1, len(s["turns"]) - span_turns + 1), span_turns):
            sid = f"{s['session_id']}:{ti}"
            if sid in evidence_ids or overlaps_evidence(session_num, ti):
                continue
            text = " | ".join(f"{t['speaker']}: {t['text']}" for t in s["turns"][ti : ti + span_turns])
            spans.append({"span_id": sid, "timestamp": s.get("timestamp", ""), "text": text})
    rng.shuffle(spans)
    return spans[:k]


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


def support_ids_are_covered(support_ids, spans, span_turns=3):
    """Accept exact rendered IDs or turn IDs covered by a rendered span.

    Judges sometimes cite the specific inner turn (s3:10) when the displayed
    three-turn chunk is labelled by its start (s3:9). This is valid provenance,
    not an invented citation.

    They also sometimes cite the session as a whole (s3, no turn number) rather
    than a specific inner turn -- equally valid provenance for a claim the
    session's rendered spans support, just coarser. Found 2026-08-04 auditing
    gate_A rejections directly: multiple candidates with a unanimous or
    majority "supported" verdict (matching canonical_answer across all votes)
    were still failing this coverage check and getting rejected, because the
    judge cited a bare session id and the old strict `s(\\d+):(\\d+)` pattern
    required a turn number, silently discarding an otherwise-correct vote.
    """
    ranges = []
    sessions = set()
    for span in spans:
        match = re.fullmatch(r"s(\d+):(\d+)", span["span_id"], re.I)
        if match:
            ranges.append((int(match.group(1)), int(match.group(2)),
                           int(match.group(2)) + span_turns))
            sessions.add(int(match.group(1)))
    if not support_ids:
        return False
    for support_id in support_ids:
        turn_match = re.search(r"\bs?(\d+):(\d+)\b", str(support_id), re.I)
        if turn_match:
            session_num, turn_num = int(turn_match.group(1)), int(turn_match.group(2))
            if not any(s == session_num and start <= turn_num < end for s, start, end in ranges):
                return False
            continue
        session_only_match = re.fullmatch(r"\s*s?(\d+)\s*", str(support_id), re.I)
        if session_only_match and int(session_only_match.group(1)) in sessions:
            continue
        return False
    return True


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


def rank_memory_lines_by_overlap(memory_text, question, top_k=10):
    """Fixed, non-learned lexical ranking of rendered memory lines against a
    QUESTION only (never the answer -- same anti-leakage rule as
    `retrieve_audit_spans`). Used by the writer's self-play sufficiency
    check (2026-08-07) to hand the solver a narrowed, evidence-relevant
    hint set instead of the full bank, without involving the solver's own
    learned retrieval/search behavior -- keeping the writer's reward close
    to the retrieval-independent property the judge-based version had.

    Returns `memory_text` unchanged if it already has `top_k` lines or
    fewer (narrowing a bank that small has no effect worth the reordering).
    """
    lines = [ln for ln in memory_text.split("\n") if ln.strip()]
    if len(lines) <= top_k:
        return memory_text
    q_terms = {
        t for t in re.findall(r"\w+", question.lower())
        if t not in _AUDIT_STOP and len(t) > 2
    }
    scored = []
    for pos, line in enumerate(lines):
        line_terms = set(re.findall(r"\w+", line.lower()))
        overlap = len(q_terms & line_terms)
        scored.append((overlap, pos, line))
    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:top_k]
    top.sort(key=lambda x: x[1])
    return "\n".join(line for _, _, line in top)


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
                "timestamps": [sp.get("timestamp", "unknown")],
                "history": [],
            }
            if include_provenance:
                # The composition verifier receives no proposer question,
                # answer, scope, or relation. Raw source chronology is safe
                # provenance and prevents it from having to guess which
                # endpoint is historical when timestamps are coarse/equal.
                item["source_kind"] = sp.get("source_kind", "unknown")
                item["source_span_id"] = sp.get("span_id", "unknown")
            result.append(item)
    payload = {
        "result": result,
        "search_calls_remaining": int(search_calls_remaining),
    }
    if search_calls_remaining == 0:
        payload["instruction"] = (
            "answer now using the information already returned; do not search again"
        )
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------- generation

GEN_INSTRUCTIONS = {
    "single_hop": "Write ONE factual question about the dialog excerpt whose answer is exactly determined by the excerpt. The answer must be a short span: an entity, name, place, object, activity, or number.",
    "multi_hop": (
        "Write ONE natural question whose answer strictly requires combining at least two selected "
        "evidence units. Select the necessary evidence by its exact span_id. A reader missing any "
        "selected unit must be unable to answer. Do not join two independent questions, invent a "
        "connection, or classify the connection into a predefined relation type. The final answer "
        "must be a short entity, name, place, activity, number, date, or yes/no. If the evidence "
        "cannot support such a question without guessing, return empty question and answer strings."
    ),
    "temporal": (
        "Write ONE precise 'when'-style question about WHEN AN EVENT HAPPENED. If the text gives an "
        "explicit event time, or a relative one such as 'three days ago' or 'last year' that can be "
        "resolved against the bracketed session timestamp, ask about that event. Never assign the "
        "session date to an undated event. If no event time is stated at all, do NOT fall back to "
        "asking when the person said, mentioned, discussed, or shared something -- that only asks "
        "for the session timestamp, which is attached to every memory entry and tests nothing. In "
        "that case return empty question and answer strings instead. The answer must be an absolute "
        "date, month, or year, or a weekday/period anchored to a stated date such as 'the Tuesday "
        "before 20 July 2023'; never a bare 'recently', 'yesterday', or 'last year'."
    ),
    "retention": (
        "Write ONE factual question about a durable fact in the earlier evidence whose answer is "
        "exactly determined by it. Ask about the underlying fact, not the conversational act."
    ),
}

GEN_PROMPT = """{instruction}

Rules:
- The question must be self-contained: name the people explicitly (no "he/she/they").
- The question must have a single, unambiguous answer determined by the excerpt(s).
- Do NOT include the answer in the question.
- Answer with a short span only (entity/date/number), not a sentence.
- For multi-excerpt tasks, silently verify that removing ANY one excerpt makes the answer impossible.
- Never write a broad summary question such as "What did they discuss?".
- Never mention "the first excerpt", "the second excerpt", "both excerpts", or the evidence format
  in the question. Ask naturally about the people, events, and time periods.

Excerpt(s):
{spans}

Respond with exactly one JSON object using this exact schema and no other fields:
{schema}"""


def generation_schema(qtype, n_facts=2):
    if qtype == "multi_hop":
        return '{"evidence_ids":["s1:1","s2:3"],"question":"...","answer":"..."}'
    return '{"question":"...","answer":"..."}'


class Factory:
    """Gate_D (exact-text novelty dedup) is plain Python and needs no LLM at all.

    Gates A/B/C used to route through this class's judge-calling methods
    (`gate_a_details`/`gate_b_details`/`gate_c_details` etc.) below; as of
    2026-08-07 the live self-play trainer replaces all three with empirical
    solver-verification (see memsp_ray_trainer.py's
    `_solver_verify_gates_abc`, one batched call for all three) and never
    calls them. They remain
    here only for the legacy offline `process_window`/CLI pool builder at
    the bottom of this file (explicitly documented as diagnostic/backward-
    compatible, not loaded by the trainer) -- `base_url`/`model` are
    therefore optional now, and the OpenAI client pool is constructed
    lazily on first real `chat()` call rather than eagerly at __init__, so
    the live trainer can build a `Factory` for gate_D alone with no judge
    endpoint configured at all.
    """

    def __init__(self, base_url=None, model=None, api_key="none", n_votes=3, distractors=4,
                 necessity_samples=4, dedup_threshold=0.7, timeout=60):
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout
        self.client_pool = None
        self.client = None
        self.model = model
        self.n_votes = n_votes
        self.distractors = distractors
        self.necessity_samples = necessity_samples
        self.dedup_threshold = dedup_threshold
        self.dedup_buffers = {}  # stream_id -> [token sets]

    def chat(self, messages, temperature=0.7, max_tokens=200):
        if self.client_pool is None:
            if not self._base_url or not self.model:
                raise RuntimeError(
                    "Factory.chat() called with no judge endpoint configured "
                    "(base_url/model). The live self-play trainer no longer "
                    "calls any judge-based gate; this Factory instance was "
                    "only constructed for gate_D's dedup state. If you "
                    "reached this from the legacy offline pool builder, pass "
                    "--base-url/--model explicitly."
                )
            self.client_pool = RoundRobinOpenAI(
                self._base_url, api_key=self._api_key, timeout=self._timeout, max_retries=2
            )
            self.client = self.client_pool.clients[0]
        is_gptoss = "gpt-oss" in self.model.lower()
        r = self.client_pool.chat_completion_create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max(max_tokens, 256) if is_gptoss else max_tokens,
            extra_body={"reasoning_effort": "low"} if is_gptoss else {},
        )
        return (r.choices[0].message.content or "").strip()

    # -------------------------------------------------- generation
    def generate_details(self, spans, qtype, rng):
        prompt = GEN_PROMPT.format(
            instruction=GEN_INSTRUCTIONS[qtype], spans=render_spans(spans),
            schema=generation_schema(qtype),
        )
        attempts = []
        for _ in range(2):
            out = ""
            try:
                out = self.chat(
                    [{"role": "system", "content": "You are an expert question writer for memory benchmarks."},
                     {"role": "user", "content": prompt}],
                    temperature=0.8, max_tokens=200,
                )
                attempt = {"raw": out, "error": None}
                obj = json.loads(out.strip())
                required = {"question", "answer"}
                if qtype == "multi_hop":
                    required.add("evidence_ids")
                if not isinstance(obj, dict) or set(obj) != required:
                    attempt["error"] = "invalid_schema"
                    attempts.append(attempt)
                    continue
                if not isinstance(obj["question"], str) or not isinstance(obj["answer"], str):
                    attempt["error"] = "invalid_types"
                    attempts.append(attempt)
                    continue
                q, a = obj["question"].strip(), obj["answer"].strip()
                normalized_q = " ".join(q.casefold().split())
                normalized_a = " ".join(a.casefold().split())
                leaked = bool(
                    normalized_a
                    and re.search(
                        rf"(?<!\w){re.escape(normalized_a)}(?!\w)", normalized_q
                    )
                )
                if q and a and not leaked:
                    attempts.append(attempt)
                    return q, a, attempts
                attempt["error"] = "invalid_content"
                attempts.append(attempt)
            except json.JSONDecodeError:
                attempts.append({"raw": locals().get("out", ""), "error": "invalid_json"})
            except Exception as exc:
                attempts.append({"raw": locals().get("out", ""), "error": f"exception:{exc}"})
                continue
        return None, None, attempts

    def generate(self, spans, qtype, rng):
        q, a, _ = self.generate_details(spans, qtype, rng)
        return q, a

    # -------------------------------------------------- gates
    def gate_q_details(self, q, a, spans, qtype=None):
        """Audit question quality from the downstream memory solver's viewpoint.

        Grounding alone is insufficient: a question can be supported by raw
        dialogue yet remain vague, compound, subjective, or impossible to find
        with question-only lexical retrieval over atomic memory facts.
        """
        composition_rule = (
            "For this multi-excerpt task, one coherent comparison or composition is atomic and allowed, "
            "but it must genuinely require both facts. Reject two independent questions joined together "
            "and reject a question whose answer is recoverable from either excerpt alone."
            if qtype == "multi_hop" else
            "This is a single-fact task; reject comparisons and compound information needs."
        )
        prompt = (
            "Audit a proposed memory-benchmark question from the viewpoint of a downstream "
            "solver. The solver will receive only the QUESTION and a bank of short atomic MEMORY "
            "FACTS derived from the evidence; it will not see the raw dialogue, the proposed answer, "
            "or this audit prompt. Its retrieval is lexical BM25 using a query derived from the "
            "question, so the question must name the person/entity and contain a concrete relation, "
            "event, object, place, or time anchor that appears in the evidence (without copying the "
            "answer into the question).\n\n"
            f"Task-specific rule: {composition_rule}\n\n"
            "Accept only if ALL are true: (1) it is one natural, self-contained, atomic information "
            "need, not two questions joined together; (2) it has exactly one unambiguous answer; "
            "(3) the proposed answer is a short canonical span that directly answers it, with no "
            "subjective embellishment or unsupported wording; (4) it does not rely on phrases such "
            "as 'the conversation', 'the hint', 'the shared thing', or unspecified he/she/they; "
            "(5) a solver searching from the question alone has explicit lexical anchors for the "
            "relevant atomic fact; (6) it targets a durable long-term-memory fact: a substantive event, "
            "state, preference, plan, relationship, possession, location, achievement, or temporal "
            "change. Reject questions whose target is merely dialogue wording or a conversational act "
            "(for example what someone said, told, asked, thanked, or promised), and reject greetings, "
            "acknowledgements, generic encouragement/advice, or a vague promise to report back. A "
            "substantive plan is allowed when the question asks about the planned real-world action, "
            "not the act of promising it. Reject brittle paraphrase distinctions such as 'great' versus "
            "'interesting', broad summaries, and questions whose answer requires guessing intent.\n\n"
            f"EVIDENCE:\n{render_spans(spans)}\n\nQUESTION: {q}\nPROPOSED ANSWER: {a}\n\n"
            "Return exactly one JSON object with verdict 'accept' or 'reject', and a short reason."
        )
        votes, details = [], []
        for temperature in (0.0, 0.1, 0.2)[: self.n_votes]:
            out = self.chat(
                [{"role": "system", "content": "You are a strict benchmark question-quality auditor."},
                 {"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=120,
            )
            try:
                obj = json.loads(out)
                if set(obj) != {"verdict", "reason"} or obj["verdict"] not in {"accept", "reject"}:
                    raise ValueError("Gate Q judge violated output contract")
                accepted = obj["verdict"] == "accept"
            except (json.JSONDecodeError, ValueError):
                accepted = False
            votes.append(accepted)
            details.append(out)
        return {"passed": sum(votes) * 2 > len(votes), "votes": votes, "details": details}

    def gate_q(self, q, a, spans, qtype=None):
        return self.gate_q_details(q, a, spans, qtype=qtype)["passed"]

    def answer_from(self, materials, question, temperature):
        prompt = (
            "Answer the question using ONLY the materials below. Entries begin with a bracketed session "
            "timestamp; resolve relative time expressions against it and answer with absolute dates. "
            "If the materials do not contain the needed information, reply exactly: insufficient information\n"
            "Reason concisely (under 40 words), then give the final answer after 'Answer:'.\n\n"
            f"MATERIALS:\n{materials}\n\nQuestion: {question}"
        )
        return self.chat(
            [{"role": "system", "content": "You answer strictly from the provided materials."},
             {"role": "user", "content": prompt}],
            temperature=temperature, max_tokens=180,
        )

    def match(self, question, gold, answer):
        prompt = f"""
Please determine whether the model’s answer is consistent with the reference answer:

Question: {question}
Model Answer: {answer}
Reference Answer: {gold}

Evaluation Criteria:
1. The model answer must accurately respond to the question and be consistent with the reference answer in meaning.
2. For numerical questions, the values must be equal or very close.
3. For textual questions, the core meaning must be correct.
4. Differences in wording or language are allowed as long as the core answer is the same.
5. If the reference answer lists multiple distinct items, the model answer must cover all of them.

Please respond only with "Correct" or "Wrong". Do not provide any additional explanation.
"""
        out = self.chat(
            [{"role": "system", "content": "You are a professional judge who evaluates the correctness of answers."},
             {"role": "user", "content": prompt}],
            temperature=0.1, max_tokens=6,
        )
        return out.strip().casefold() == "correct"

    def gate_a_details(self, q, a, spans, distractor_spans, rng):
        """Grounded answerability: the proposed answer must follow from evidence.

        This is a support audit rather than exact answer reproduction. Multi-hop
        questions often require combining two facts, and a free-form answering
        pass can produce a valid paraphrase that an answer matcher rejects.
        """
        mixed = spans + distractor_spans
        rng.shuffle(mixed)
        materials = render_spans(mixed)
        votes, answers, supporting_ids = [], [], []
        temperatures = (0.0, 0.2, 0.4)
        for vote_idx in range(self.n_votes):
            ans = ""
            prompt = (
                "Audit whether the PROPOSED ANSWER is uniquely supported by the EVIDENCE for the "
                "QUESTION. You may combine multiple explicit facts and perform simple comparison, "
                "counting, temporal, or causal reasoning. Do not require the answer to be copied "
                "verbatim. Do not use outside knowledge or unsupported speculation. Mark ambiguous "
                "if the evidence permits multiple materially different answers.\n\n"
                "Each evidence line begins with its own [span_id | timestamp]. If the PROPOSED "
                "ANSWER is an absolute date/month/year and the evidence instead states a RELATIVE "
                "time expression (e.g. 'one year ago', 'last month', 'three days ago'), resolve "
                "that expression against the timestamp of the span it appears in and check whether "
                "the resolved date matches the proposed answer -- mark it supported if so, do not "
                "reject merely because the evidence's wording is relative rather than absolute.\n\n"
                f"EVIDENCE:\n{materials}\n\nQUESTION: {q}\nPROPOSED ANSWER: {a}\n\n"
                "Return exactly one JSON object with verdict supported, unsupported, or ambiguous; "
                "canonical_answer; and supporting_span_ids."
            )
            ans = self.chat(
                [{"role": "system", "content": "You strictly audit evidence-grounded QA."},
                 {"role": "user", "content": prompt}],
                temperature=temperatures[vote_idx % len(temperatures)], max_tokens=160,
            )
            try:
                obj = json.loads(ans.strip())
                if set(obj) != {"verdict", "canonical_answer", "supporting_span_ids"}:
                    raise ValueError("unexpected Gate A JSON fields")
                if obj["verdict"] not in {"supported", "unsupported", "ambiguous"}:
                    raise ValueError("invalid Gate A verdict")
                if not isinstance(obj["canonical_answer"], (str, int, float)) or isinstance(
                    obj["canonical_answer"], bool
                ):
                    raise TypeError("canonical_answer must be a string or number")
                obj["canonical_answer"] = str(obj["canonical_answer"])
                if not isinstance(obj["supporting_span_ids"], list) or not all(
                    isinstance(value, str) for value in obj["supporting_span_ids"]
                ):
                    raise TypeError("supporting_span_ids must be a string list")
                support_ids = set(obj["supporting_span_ids"])
                matched = (
                    obj.get("verdict") == "supported"
                    and support_ids_are_covered(support_ids, mixed)
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                support_ids = set()
                matched = False
            votes.append(matched)
            answers.append(ans)
            supporting_ids.append(sorted(support_ids) if matched else [])
        accepted_support = sorted({value for ids in supporting_ids for value in ids})
        return {"passed": sum(votes) * 2 > len(votes), "votes": votes, "answers": answers,
                "supporting_span_ids": accepted_support}

    def gate_a(self, q, a, spans, distractor_spans, rng):
        return self.gate_a_details(q, a, spans, distractor_spans, rng)["passed"]

    def gate_mh_necessity_details(self, q, a, spans, distractor_spans, rng):
        """Multi-hop leave-one-out: q must be UNanswerable with any evidence span
        removed (given the remaining span + distractors). Answerable from a single
        span => not genuinely multi-hop."""
        if len(spans) < 2:
            return {"passed": False, "leave_one_out": [], "reason": "fewer_than_two_spans"}
        audits = []
        for i in range(len(spans)):
            rest = [sp for j, sp in enumerate(spans) if j != i] + list(distractor_spans)
            rng.shuffle(rest)
            materials = render_spans(rest)
            votes = []
            details = []
            for _ in range(self.n_votes):
                out = ""
                prompt = (
                    "Does the EVIDENCE ALONE logically determine the PROPOSED ANSWER to the QUESTION? "
                    "The question's wording and presuppositions are not evidence. For questions asking "
                    "whether something continued, changed, matched, or differed across time, one time point "
                    "alone is insufficient even if it contains the answer phrase. Use no outside knowledge.\n\n"
                    f"EVIDENCE:\n{materials}\n\nQUESTION: {q}\nPROPOSED ANSWER: {a}\n\n"
                    "Return exactly one JSON object with fields sufficient (boolean) and reason."
                )
                out = self.chat(
                    [{"role": "system", "content": "You strictly audit evidence sufficiency."},
                     {"role": "user", "content": prompt}],
                    temperature=0.1, max_tokens=100,
                )
                try:
                    obj = json.loads(out.strip())
                    if set(obj) != {"sufficient", "reason"} or not isinstance(obj["sufficient"], bool):
                        raise ValueError("multi-hop necessity judge violated output contract")
                    sufficient = obj["sufficient"]
                except (json.JSONDecodeError, ValueError):
                    sufficient = True
                votes.append(sufficient)
                details.append(out)
            audits.append({
                "removed_span_id": spans[i].get("span_id"),
                "votes_sufficient": votes,
                "details": details,
            })
            if sum(votes) * 2 > len(votes):
                return {
                    "passed": False,
                    "leave_one_out": audits,
                    "reason": "answerable_with_span_removed",
                }
        return {"passed": True, "leave_one_out": audits, "reason": "all_spans_necessary"}

    def gate_mh_necessity(self, q, a, spans, distractor_spans, rng):
        return self.gate_mh_necessity_details(
            q, a, spans, distractor_spans, rng
        )["passed"]

    def gate_b_details(self, q, a, spans, sessions, rng, audit_spans=None):
        """Natural closed-corpus QA audit over the full chronological dialog.

        Returns (verdict, new_q, new_a): verdict in {"unique", "relabeled", "reject"}.
        """
        # Never silently substitute lexical/full-corpus retrieval for the
        # production dense audit. Callers that intentionally need the legacy
        # full-dialog behavior must make that choice explicitly (``gate_b``
        # below does so for the offline Factory pipeline).
        if audit_spans is None:
            return {
                "verdict": "reject", "question": q, "answer": a,
                "reason": "dense_audit_spans_required", "raw": "",
                "n_audit_spans": 0, "retrieval_backend": None,
            }
        corpus = list(audit_spans)
        prompt = (
            "Audit this proposed question and answer using ONLY the retrieved dialog excerpts below, which "
            "are in chronological order and include the cited evidence plus the most relevant earlier and "
            "later excerpts. Decide whether a reader can give exactly one answer under the question's "
            "wording. Respect explicit time qualifiers. If the question asks for a current/latest state, use "
            "the latest supported state. Do not invent facts.\n\n"
            f"PROPOSED QUESTION: {q}\nPROPOSED ANSWER: {a}\n\n"
            f"RETRIEVED DIALOG EXCERPTS:\n{render_spans(corpus)}\n\n"
            "Return exactly one JSON object. Use verdict 'supported' when the proposed answer is uniquely "
            "supported; 'corrected' when the question is uniquely answerable but the canonical answer or "
            "time wording needs correction; or 'ambiguous' when no unique answer exists. For supported or "
            "corrected, include canonical_answer and supporting_span_ids. For corrected, also include "
            "corrected_question (keep the original meaning and add only a necessary time qualifier)."
        )
        out = self.chat(
            [{"role": "system", "content": "You are a strict auditor of answer uniqueness over a dialog corpus."},
             {"role": "user", "content": prompt}],
            temperature=0.1, max_tokens=240,
        )
        try:
            obj = json.loads(out.strip())
            v = obj.get("verdict")
            required = {"verdict", "canonical_answer", "supporting_span_ids"}
            if v == "corrected":
                required.add("corrected_question")
            if set(obj) != required:
                raise ValueError("unexpected Gate B JSON fields")
            if v not in {"supported", "corrected", "ambiguous"}:
                raise ValueError("invalid Gate B verdict")
            if not isinstance(obj["canonical_answer"], (str, int, float)) or isinstance(
                obj["canonical_answer"], bool
            ):
                raise TypeError("canonical_answer must be a string or number")
            obj["canonical_answer"] = str(obj["canonical_answer"])
            if not isinstance(obj["supporting_span_ids"], list) or not all(
                isinstance(value, str) for value in obj["supporting_span_ids"]
            ):
                raise TypeError("supporting_span_ids must be a string list")
            if v == "corrected" and not isinstance(obj["corrected_question"], str):
                raise TypeError("corrected_question must be a string")
        except (json.JSONDecodeError, ValueError, TypeError):
            return {"verdict": "reject", "question": q, "answer": a,
                    "reason": "invalid_judge_json", "raw": out, "n_audit_spans": len(corpus)}
        support_ids = set(obj.get("supporting_span_ids") or [])
        if v == "ambiguous":
            return {"verdict": "reject", "question": q, "answer": a,
                    "reason": "ambiguous", "raw": out, "n_audit_spans": len(corpus)}
        if not support_ids_are_covered(support_ids, corpus):
            return {"verdict": "reject", "question": q, "answer": a,
                    "reason": "bad_support_ids", "raw": out, "n_audit_spans": len(corpus)}
        if v == "supported" and obj.get("canonical_answer"):
            if self.match(q, a, str(obj["canonical_answer"])):
                return {"verdict": "unique", "question": q, "answer": a,
                        "reason": "supported", "raw": out, "n_audit_spans": len(corpus)}
            return {"verdict": "reject", "question": q, "answer": a,
                    "reason": "canonical_mismatch", "raw": out, "n_audit_spans": len(corpus)}
        if v == "corrected" and obj.get("canonical_answer"):
            q2 = str(obj.get("corrected_question") or q).strip()
            a2 = str(obj["canonical_answer"]).strip()
            if not q2 or not a2:
                return {"verdict": "reject", "question": q, "answer": a,
                        "reason": "empty_correction", "raw": out, "n_audit_spans": len(corpus)}
            # A correction is admitted only if a fresh answer pass over the full
            # chronological corpus independently recovers it.
            if not self.gate_a(q2, a2, corpus, [], rng):
                return {"verdict": "reject", "question": q, "answer": a,
                        "reason": "correction_revalidation", "raw": out,
                        "n_audit_spans": len(corpus)}
            return {"verdict": "relabeled", "question": q2, "answer": a2,
                    "reason": "corrected", "raw": out, "n_audit_spans": len(corpus)}
        return {"verdict": "reject", "question": q, "answer": a,
                "reason": "unsupported_verdict", "raw": out, "n_audit_spans": len(corpus)}

    def gate_b(self, q, a, spans, sessions, rng):
        # This compatibility API predates the production dense retriever and
        # explicitly means a complete chronological closed-dialog audit.
        details = self.gate_b_details(
            q, a, spans, sessions, rng,
            audit_spans=chronological_spans(sessions),
        )
        return details["verdict"], details["question"], details["answer"]

    def gate_c_details(self, q, a):
        """Memory-necessity: if the frozen model answers correctly with NO materials, reject."""
        hits = 0
        attempts = []
        for _ in range(self.necessity_samples):
            ans = ""
            try:
                ans = self.chat(
                    [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": f"Answer concisely with a short span only.\nQuestion: {q}\nAnswer:"}],
                    temperature=0.7, max_tokens=40,
                )
            except Exception as exc:
                raise RuntimeError("Gate C judge request failed") from exc
            matched = self.match(q, a, ans)
            attempts.append({"answer": ans, "matched": matched, "error": None})
            if matched:
                hits += 1
        return {
            "passed": hits * 2 <= self.necessity_samples,
            "match_count": hits,
            "n_samples": self.necessity_samples,
            "attempts": attempts,
        }

    def gate_c(self, q, a):
        return self.gate_c_details(q, a)["passed"]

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

    # -------------------------------------------------- per-window pipeline
    def process_window(self, row, qtype, seed):
        rng = random.Random(seed)
        sessions = json.loads(row["sessions"])
        rec = {
            "stream_id": row["stream_id"], "window_id": row["window_id"],
            "qtype": qtype, "source": row["source"], "gates": {},
        }
        spans = sample_spans(sessions, qtype, rng)
        q, a = self.generate(spans, qtype, rng)
        if not q:
            rec["reject_stage"] = "generation"
            return rec
        rec.update(q=q, a=a, evidence_span_ids=[sp["span_id"] for sp in spans])

        rec["gates"]["Q_solver_view"] = self.gate_q(q, a, spans, qtype=qtype)
        if not rec["gates"]["Q_solver_view"]:
            rec["reject_stage"] = "gate_Q"
            return rec

        distractor_spans = sample_distractors(sessions, set(rec["evidence_span_ids"]), rng, self.distractors)
        rec["gates"]["A_grounded"] = self.gate_a(q, a, list(spans), distractor_spans, rng)
        if not rec["gates"]["A_grounded"]:
            rec["reject_stage"] = "gate_A"
            return rec

        # A claimed multi-hop question must actually need both spans.
        if qtype == "multi_hop":
            if not self.gate_mh_necessity(q, a, list(spans), distractor_spans, rng):
                rec["reject_stage"] = "gate_MH"
                return rec

        verdict, q2, a2 = self.gate_b(q, a, spans, sessions, rng)
        rec["gates"]["B_supersession"] = verdict
        if verdict == "reject":
            rec["reject_stage"] = "gate_B"
            return rec
        if verdict == "relabeled":
            # The generator emitted the wrong question/answer.  Reject it; a
            # judge-authored correction is not proposer output and must never
            # enter the training pool under the proposer's credit.
            rec["reject_stage"] = "gate_B"
            return rec

        rec["gates"]["C_necessity"] = self.gate_c(q, a)
        if not rec["gates"]["C_necessity"]:
            rec["reject_stage"] = "gate_C"
            return rec

        rec["gates"]["D_dedup"] = self.gate_d(row["stream_id"], q)
        if not rec["gates"]["D_dedup"]:
            rec["reject_stage"] = "gate_D"
            return rec

        rec["accepted"] = True
        return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="judge")
    p.add_argument("--windows", default=str(REPO / "data/streams/stage1_windows.parquet"))
    p.add_argument("--n-windows", type=int, default=100)
    p.add_argument("--questions-per-window", type=int, default=6)
    p.add_argument(
        "--qtype-quota",
        default="single_hop:0.3,multi_hop:0.2,temporal:0.2,retention:0.3",
    )
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--prefer-locomo", action="store_true", help="sample LoCoMo windows first")
    p.add_argument("--output", default=str(REPO / "data/question_pools/stage1_pool.jsonl"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    df = pd.read_parquet(args.windows)
    if args.prefer_locomo:
        df = pd.concat([df[df.source == "locomo"], df[df.source != "locomo"]])
        picked = df.head(args.n_windows)
    else:
        picked = df.sample(n=min(args.n_windows, len(df)), random_state=args.seed)

    quota = {}
    for part in args.qtype_quota.split(","):
        k, v = part.split(":")
        quota[k.strip()] = float(v)

    factory = Factory(args.base_url, args.model)

    jobs = []
    for _, row in picked.iterrows():
        for j in range(args.questions_per_window):
            qtype = rng.choices(list(quota), weights=list(quota.values()))[0]
            if qtype == "multi_hop" and row["n_sessions"] < 2:
                qtype = "single_hop"
            jobs.append((row, qtype, rng.randrange(1 << 30)))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(factory.process_window, row, qtype, seed) for row, qtype, seed in jobs]
        for i, f in enumerate(as_completed(futs)):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"reject_stage": f"exception:{e}"})
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    accepted = [r for r in results if r.get("accepted")]
    with open(out, "w") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out.with_suffix(".rejects.jsonl"), "w") as f:
        for r in results:
            if not r.get("accepted"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stages = Counter(r.get("reject_stage", "accepted") for r in results)
    qtypes = Counter(r["qtype"] for r in accepted)
    relabeled = sum(1 for r in accepted if r.get("relabeled"))
    print(f"\ntotal generated jobs: {len(jobs)}  accepted: {len(accepted)} ({len(accepted)/max(1,len(jobs)):.1%})")
    print("per-stage outcomes:", dict(stages))
    print("accepted qtypes:", dict(qtypes), f" relabeled-by-gate-B: {relabeled}")
    print(f"pool -> {out}")


if __name__ == "__main__":
    main()
