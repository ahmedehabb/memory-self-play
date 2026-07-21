"""M3: offline question factory for MemSP.

Runs OFFLINE (ahead of the trainer) over dialog windows (M1 parquet) and emits a
gated question pool per stream, later loaded into SSPDataManager. The proposer
model is FROZEN (stage 1) and served over an OpenAI-compatible endpoint — the
same frozen checkpoint used as the sufficiency judge.

Pipeline per window E (plan M3):
  1. span sampling      stratified over sessions/positions; multi-hop = spans from
                        two different sessions; temporal-distance & hop count are
                        the difficulty dials
  2. generation         span-conditioned prompt; answer must be a span/entity/date
  3. Gate A             grounded answerability: judge answers q from cited spans
                        + distractor spans only; majority model-match vs a*
  4. Gate B             uniqueness/supersession (closed corpus): BM25 over ALL of E
                        for evidence bearing on q; conflicting/later evidence =>
                        relabel to latest state w/ temporal qualifier, or reject
  5. Gate C             memory-necessity: frozen model answers q with NO materials;
                        if it succeeds, the question never touches memory -> reject
  6. Gate D             dedup: token-Jaccard vs per-stream accepted-question buffer

Output rows: {stream_id, window_id, q, a, evidence_span_ids, qtype, gates, meta}
Per-gate rejection stats are printed and saved (expect 30-50% total rejection
early; that is the verifier working).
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

REPO = Path(__file__).resolve().parents[2]

QTYPES = ("single_hop", "multi_hop", "temporal", "update")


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
    if qtype == "multi_hop" and n_sess >= 2:
        si1, si2 = rng.sample(range(n_sess), 2)
        return [
            make_span(si1, rng.randrange(max(1, len(sessions[si1]["turns"]) - span_turns + 1))),
            make_span(si2, rng.randrange(max(1, len(sessions[si2]["turns"]) - span_turns + 1))),
        ]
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
    """
    ranges = []
    for span in spans:
        match = re.fullmatch(r"s(\d+):(\d+)", span["span_id"], re.I)
        if match:
            ranges.append((int(match.group(1)), int(match.group(2)),
                           int(match.group(2)) + span_turns))
    if not support_ids:
        return False
    for support_id in support_ids:
        match = re.search(r"\bs?(\d+):(\d+)\b", str(support_id), re.I)
        if not match:
            return False
        session_num, turn_num = int(match.group(1)), int(match.group(2))
        if not any(s == session_num and start <= turn_num < end for s, start, end in ranges):
            return False
    return True


def retrieve_audit_spans(question, answer, evidence_spans, sessions, limit=20):
    """Retrieve a bounded chronological closed-corpus audit context.

    Full LoCoMo conversations exceed the judge's context window.  Always retain
    proposer-cited evidence, then add the most lexically relevant corpus chunks,
    including both old and recent matches so superseded states remain visible.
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
        # Break equal-overlap ties toward recent evidence, which is important
        # for mutable states, without allowing recency to beat lexical relevance.
        scored.append((overlap, pos / max(1, len(corpus)), span))
    ranked = [x[2] for x in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)]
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


# ---------------------------------------------------------------- generation

GEN_INSTRUCTIONS = {
    "single_hop": "Write ONE factual question about the dialog excerpt whose answer is exactly determined by the excerpt. The answer must be a short span: an entity, name, place, object, activity, or number.",
    "multi_hop": (
        "Write ONE question that strictly requires one fact from EACH excerpt. A reader given either "
        "excerpt alone must be unable to answer. Build it using a concrete comparison, count, shared "
        "entity, changed state, or explicit relationship across the excerpts. The final answer must be "
        "a short entity, name, place, activity, number, or yes/no. In the JSON, identify "
        "fact_from_excerpt_1, fact_from_excerpt_2, and composition before question and answer. If the "
        "excerpts cannot support such a question without guessing, return empty question and answer strings."
    ),
    "temporal": (
        "Write ONE precise 'when'-style question. If the text gives an explicit relative time such as "
        "'three days ago' or 'last year', resolve it against the bracketed session timestamp and ask "
        "about that event. If no event time is stated, the timestamp supports ONLY when the person "
        "said, mentioned, discussed, or shared something; ask about that communication act, not when "
        "the underlying event happened. Never assign the session date to an undated event. The answer "
        "must be an absolute date, month, or year, never 'recently', 'yesterday', or 'last year'."
    ),
    "update": "The dialog excerpt describes a state that may change over time (location, job, relationship, plan, possession). Write ONE question asking about this state, phrased with a temporal qualifier like 'as of <date>'. The answer must be a short span.",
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

For multi-excerpt tasks, follow patterns like these only when supported. The instruction above names
five valid composition types (comparison, count, shared entity, changed state, explicit relationship)
-- use whichever one the excerpts actually support, not just count/comparison:
- [count] Earlier: Maya adopted a cat. Recent: Maya adopted a dog. Question: How many different
  kinds of pets did Maya adopt across the two excerpts? Answer: 2.
- [comparison] Earlier: Lee preferred hiking. Recent: Lee preferred kayaking. Question: Did Lee
  mention the same preferred activity in both excerpts? Answer: no.
- [shared entity] Earlier: Priya's sister Anjali started a bakery. Recent: Priya visited Anjali's
  bakery for her birthday. Question: Whose bakery did Priya visit for her birthday? Answer: Anjali's.
- [changed state] Earlier: Tom was renting an apartment downtown. Recent: Tom mentioned closing on a
  house in the suburbs. Question: Did Tom's housing situation change from renting to owning? Answer:
  yes.
- [explicit relationship] Earlier: Noah said his coworker Dana recommended a trail. Recent: Noah went
  hiking with Dana on that same trail. Question: Who recommended the trail Noah later hiked with
  them? Answer: Dana.
In each example, neither excerpt alone determines the answer about BOTH excerpts.

AVOID "how many times did X mention/do Y"-style frequency counts: that count is almost always
fully answerable from a single excerpt (a reader just tallies mentions within it), which fails the
multi-hop requirement even though it looks like a counting question. Only ask a counting question
when the count itself requires combining DISTINCT excerpts, as in the pet example above (one item
per excerpt), never a tally of repeated mentions within one excerpt.

Excerpt(s):
{spans}

Respond with exactly one JSON object using this exact schema and no other fields:
{schema}"""


def generation_schema(qtype):
    if qtype in {"multi_hop", "cross_time"}:
        return (
            '{"fact_from_excerpt_1":"...","fact_from_excerpt_2":"...",'
            '"composition":"...","question":"...","answer":"..."}'
        )
    return '{"question":"...","answer":"..."}'


class Factory:
    def __init__(self, base_url, model, api_key="none", n_votes=3, distractors=4,
                 necessity_samples=4, dedup_threshold=0.7, timeout=60):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model = model
        self.n_votes = n_votes
        self.distractors = distractors
        self.necessity_samples = necessity_samples
        self.dedup_threshold = dedup_threshold
        self.dedup_buffers = {}  # stream_id -> [token sets]

    def chat(self, messages, temperature=0.7, max_tokens=200):
        is_gptoss = "gpt-oss" in self.model.lower()
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max(max_tokens, 256) if is_gptoss else max_tokens,
            extra_body={"reasoning_effort": "low"} if is_gptoss else {},
        )
        return (r.choices[0].message.content or "").strip()

    # -------------------------------------------------- generation
    def generate_details(self, spans, qtype, rng, bridge_plan=None):
        prompt = GEN_PROMPT.format(
            instruction=GEN_INSTRUCTIONS[qtype], spans=render_spans(spans),
            schema=generation_schema(qtype),
        )
        if bridge_plan:
            prompt = (
                "A frozen evidence planner verified this composition. Express exactly this information "
                "as one natural question; do not substitute a single-excerpt fact:\n"
                f"{json.dumps(bridge_plan, ensure_ascii=False)}\n\n" + prompt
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
                if qtype in {"multi_hop", "cross_time"}:
                    required.update({"fact_from_excerpt_1", "fact_from_excerpt_2", "composition"})
                if not isinstance(obj, dict) or set(obj) != required:
                    attempt["error"] = "invalid_schema"
                    attempts.append(attempt)
                    continue
                if not isinstance(obj["question"], str) or not isinstance(obj["answer"], str):
                    attempt["error"] = "invalid_types"
                    attempts.append(attempt)
                    continue
                q, a = obj["question"].strip(), obj["answer"].strip()
                if q and a and len(a) < 120 and a.lower() not in q.lower():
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

    def plan_cross_time_bridge(self, spans):
        """Return a strict, evidence-grounded composition plan or ``None``."""
        if len(spans) != 2:
            return None
        prompt = (
            "Determine whether these EARLIER and RECENT excerpts support one natural cross-time "
            "question about the same person/entity and topic. Do not force a relationship. A usable "
            "plan must compute its answer from BOTH excerpts; either excerpt alone must be insufficient. "
            "Allowed relations: changed, same, difference, union_count, before_after. Do not label a "
            "health warning, plan, hope, or intention as an accomplished change. Avoid subjective "
            "comparisons such as better, worse, more rewarding, or more important unless BOTH values "
            "are explicitly stated. Prefer a concrete before-to-after pair over a vague yes/no. The "
            "answer must be a short number, entity, or explicit before-to-after phrase; use yes/no only "
            "for a concrete same-versus-different relation.\n\n"
            f"{render_spans(spans)}\n\n"
            "Return exactly one JSON object with fields usable (boolean), relation, old_fact, new_fact, "
            "and answer. When unusable, use empty strings for the other four fields."
        )
        try:
            out = self.chat(
                [{"role": "system", "content": "You strictly plan evidence-grounded cross-time QA."},
                 {"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=180,
            )
            obj = json.loads(out.strip())
            if set(obj) != {"usable", "relation", "old_fact", "new_fact", "answer"}:
                return None
            if obj["usable"] is not True or obj["relation"] not in {
                "changed", "same", "difference", "union_count", "before_after"
            }:
                return None
            if not all(isinstance(obj[key], str) and obj[key].strip()
                       for key in ("old_fact", "new_fact", "answer")):
                return None
            return obj
        except Exception:
            return None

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
            if qtype in {"multi_hop", "cross_time"} else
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
            try:
                out = self.chat(
                    [{"role": "system", "content": "You are a strict benchmark question-quality auditor."},
                     {"role": "user", "content": prompt}],
                    temperature=temperature, max_tokens=120,
                )
                obj = json.loads(out)
                accepted = set(obj) == {"verdict", "reason"} and obj["verdict"] == "accept"
            except Exception:
                accepted, out = False, locals().get("out", "")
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
            try:
                ans = self.chat(
                    [{"role": "system", "content": "You strictly audit evidence-grounded QA."},
                     {"role": "user", "content": prompt}],
                    temperature=temperatures[vote_idx % len(temperatures)], max_tokens=160,
                )
                obj = json.loads(ans.strip())
                if set(obj) != {"verdict", "canonical_answer", "supporting_span_ids"}:
                    raise ValueError("unexpected Gate A JSON fields")
                if obj["verdict"] not in {"supported", "unsupported", "ambiguous"}:
                    raise ValueError("invalid Gate A verdict")
                if not isinstance(obj["canonical_answer"], str):
                    raise TypeError("canonical_answer must be a string")
                if not isinstance(obj["supporting_span_ids"], list) or not all(
                    isinstance(value, str) for value in obj["supporting_span_ids"]
                ):
                    raise TypeError("supporting_span_ids must be a string list")
                support_ids = set(obj["supporting_span_ids"])
                matched = (
                    obj.get("verdict") == "supported"
                    and support_ids_are_covered(support_ids, mixed)
                )
            except Exception:
                matched = False
                support_ids = set()
            votes.append(matched)
            answers.append(ans)
            supporting_ids.append(sorted(support_ids) if matched else [])
        accepted_support = sorted({value for ids in supporting_ids for value in ids})
        return {"passed": sum(votes) * 2 > len(votes), "votes": votes, "answers": answers,
                "supporting_span_ids": accepted_support}

    def gate_a(self, q, a, spans, distractor_spans, rng):
        return self.gate_a_details(q, a, spans, distractor_spans, rng)["passed"]

    def gate_mh_necessity(self, q, a, spans, distractor_spans, rng):
        """Multi-hop leave-one-out: q must be UNanswerable with any evidence span
        removed (given the remaining span + distractors). Answerable from a single
        span => not genuinely multi-hop."""
        if len(spans) < 2:
            return False
        for i in range(len(spans)):
            rest = [sp for j, sp in enumerate(spans) if j != i] + list(distractor_spans)
            rng.shuffle(rest)
            materials = render_spans(rest)
            votes = []
            for _ in range(self.n_votes):
                prompt = (
                    "Does the EVIDENCE ALONE logically determine the PROPOSED ANSWER to the QUESTION? "
                    "The question's wording and presuppositions are not evidence. For questions asking "
                    "whether something continued, changed, matched, or differed across time, one time point "
                    "alone is insufficient even if it contains the answer phrase. Use no outside knowledge.\n\n"
                    f"EVIDENCE:\n{materials}\n\nQUESTION: {q}\nPROPOSED ANSWER: {a}\n\n"
                    "Return exactly one JSON object with fields sufficient (boolean) and reason."
                )
                try:
                    out = self.chat(
                        [{"role": "system", "content": "You strictly audit evidence sufficiency."},
                         {"role": "user", "content": prompt}],
                        temperature=0.1, max_tokens=100,
                    )
                    obj = json.loads(out.strip())
                    votes.append(
                        set(obj) == {"sufficient", "reason"}
                        and isinstance(obj["sufficient"], bool)
                        and obj["sufficient"]
                    )
                except Exception:
                    # A malformed audit cannot establish the leave-one-out
                    # requirement, so reject the candidate rather than infer.
                    return False
            if sum(votes) * 2 > len(votes):
                return False
        return True

    def gate_b_details(self, q, a, spans, sessions, rng):
        """Natural closed-corpus QA audit over the full chronological dialog.

        Returns (verdict, new_q, new_a): verdict in {"unique", "relabeled", "reject"}.
        """
        corpus = retrieve_audit_spans(q, a, spans, sessions)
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
        try:
            out = self.chat(
                [{"role": "system", "content": "You are a strict auditor of answer uniqueness over a dialog corpus."},
                 {"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=240,
            )
            obj = json.loads(out.strip())
            v = obj.get("verdict")
            required = {"verdict", "canonical_answer", "supporting_span_ids"}
            if v == "corrected":
                required.add("corrected_question")
            if set(obj) != required:
                raise ValueError("unexpected Gate B JSON fields")
            if v not in {"supported", "corrected", "ambiguous"}:
                raise ValueError("invalid Gate B verdict")
            if not isinstance(obj["canonical_answer"], str):
                raise TypeError("canonical_answer must be a string")
            if not isinstance(obj["supporting_span_ids"], list) or not all(
                isinstance(value, str) for value in obj["supporting_span_ids"]
            ):
                raise TypeError("supporting_span_ids must be a string list")
            if v == "corrected" and not isinstance(obj["corrected_question"], str):
                raise TypeError("corrected_question must be a string")
        except Exception as exc:
            return {"verdict": "reject", "question": q, "answer": a,
                    "reason": "audit_parse", "error": str(exc), "raw": locals().get("out", ""),
                    "n_audit_spans": len(corpus)}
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
        # Backward compatibility with cached responses from the old prompt.
        if v == "unique":
            return {"verdict": "unique", "question": q, "answer": a,
                    "reason": "legacy_unique", "raw": out, "n_audit_spans": len(corpus)}
        return {"verdict": "reject", "question": q, "answer": a,
                "reason": "unsupported_verdict", "raw": out, "n_audit_spans": len(corpus)}

    def gate_b(self, q, a, spans, sessions, rng):
        details = self.gate_b_details(q, a, spans, sessions, rng)
        return details["verdict"], details["question"], details["answer"]

    def gate_c(self, q, a):
        """Memory-necessity: if the frozen model answers correctly with NO materials, reject."""
        hits = 0
        for _ in range(self.necessity_samples):
            try:
                ans = self.chat(
                    [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": f"Answer concisely with a short span only.\nQuestion: {q}\nAnswer:"}],
                    temperature=0.7, max_tokens=40,
                )
            except Exception:
                continue
            if self.match(q, a, ans):
                hits += 1
        return hits * 2 <= self.necessity_samples  # True = passes (model can NOT answer parametrically)

    def gate_d(self, stream_id, q):
        toks = set(re.findall(r"\w+", q.lower()))
        buf = self.dedup_buffers.setdefault(stream_id, [])
        for prev in buf:
            j = len(toks & prev) / max(1, len(toks | prev))
            if j >= self.dedup_threshold:
                return False
        buf.append(toks)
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
    p.add_argument("--qtype-quota", default="single_hop:0.4,multi_hop:0.2,temporal:0.2,update:0.2")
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
            # update questions only make sense where an update signal exists
            if qtype == "update" and not row["has_update_signal"]:
                qtype = "temporal"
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
