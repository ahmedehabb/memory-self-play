#!/usr/bin/env python3
"""Per-anchor raw-session search + semantic-plan multi-hop probe.

This is the precision-oriented follow-up to
``probe_multihop_raw_session_search.py``.  It preserves the causal link between
one LLM-selected current anchor, one query, and each exact historical hit.  A
semantic planner must approve a literal two-source information need before a
fresh formatter writes the question.  Learned memory is consulted only after
the raw-supported candidate exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.audit_stage4_generation_architecture import (  # noqa: E402
    DEFAULT_PREFIX,
    DEFAULT_SESSIONS,
    load_sessions,
    reconstruct_prefix_states,
)
from examples.memsp.probe_multihop_raw_session_search import (  # noqa: E402
    choose_windows,
    invoke_many,
    memory_coverage_diagnostics,
    memory_spans,
)
from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    apply_gate_a,
    apply_gate_mh,
    quality_prompt,
    support_prompt,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
    question_requests_time,
    temporal_answer_contract_violation,
)
from quarl.memsp.multihop_literal import (  # noqa: E402
    parse_search_plan,
    search_prompt,
    search_raw_turns,
)
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    _parse_candidate_verdict,
    strip_leading_think,
)


PLAN_SYSTEM = (
    "You are a conservative evidence analyst. Approve only literal, coherent "
    "cross-time information needs; never repair an incompatible evidence pair."
)

PLAN_TEMPLATE = """Judge this ONE query-linked current/historical raw-evidence pair.

COMPOSE only if all are true:
1. both sides state answer-bearing facts;
2. the facts concern the same named subject and the same concrete activity, event, object, place,
   role, project, attribute, or explicitly stated category;
3. each side supplies one distinct requested answer component;
4. one natural question can request both components without inventing change, cause, inspiration,
   influence, motivation, symbolism, or coreference.

Two merely independent facts, broad emotional themes, wordplay, and two unrelated objects do not
form a multi-hop opportunity. A photo caption states only visible content. Repetition of a complete
fact is single-hop corroboration. The search hit is only a candidate; retrieval does not prove a
relationship.

CURRENT ANCHOR:
{current}

ONE HISTORICAL SEARCH HIT:
{historical}

Valid labels: {valid_labels}

For rejection return exactly:
{{"decision":"abstain","reason":"short evidence-specific reason"}}

For approval return exactly:
{{"decision":"compose","current_evidence_ids":["E..."],
"historical_evidence_ids":["E..."],"shared_scope":"specific shared scope",
"historical_answer_component":"short literal value",
"current_answer_component":"short literal value",
"information_need":"what one natural question should request"}}

Keep each answer component under 50 characters. Do not write the final question."""


LITERAL_PLAN_TEMPLATE = """Extract and judge this ONE query-linked current/historical raw-evidence
pair. First isolate one directly asserted, answer-bearing claim on each side. Then compose only when
the two claims form one coherent cross-time information need.

COMPOSE only if all are true:
1. Each answer component is copied VERBATIM as one contiguous substring of its own raw turn.
2. Each support quote is a minimal complete clause copied VERBATIM from its own raw turn and
   contains its answer component. Do not quote a whole turn to hide a bad attachment.
3. Each support quote directly asserts the submitted component. A greeting, acknowledgement,
   generic praise, question, unsupported presupposition, intention attributed as completion, or
   photo similarity is not an asserted fact.
   The quote must also identify WHO owns the fact locally: use a named person in the quote, or use
   a first-person claim when that person is the raw turn's speaker. A bare gerund, `you/your`,
   praise of someone else's plan, or a missing antecedent cannot be assigned to the speaker.
4. The shared scope is supported inside both quoted clauses. Do not attach one clause's activity to
   a place, event, group, person, cause, or object mentioned only in another clause. A neighboring
   conjunct is not an effect, cause, location, or property of the other conjunct.
5. The pair is either about the same named subject and specific scope, or an explicit comparison of
   the same specific category across two named subjects. Broad themes such as help, impact,
   positivity, memories, groups, photos, or activities are not specific scopes.
6. Each component completely answers its requested slot. For a photo asking who is shown, include
   every described person; for an activity, copy the action rather than only its place or occasion.
7. At least one specific non-generic bridge word must occur literally in BOTH support quotes, and
   the two answer components must supply distinct information. If the information need claims an
   effect, cause, motivation, participation, change, influence, or result, both quotes must state
   that same relation rather than merely occurring near it.
8. Each answer component is a minimal private VALUE, not a restatement of the whole event. Each
   side must contribute at least one value token that the other side does not already contain.

CURRENT ANCHOR:
{current}

ONE HISTORICAL SEARCH HIT:
{historical}

Valid labels: {valid_labels}

Allowed relation kinds:
- same_subject_same_activity
- same_subject_same_event
- same_subject_same_role
- same_subject_same_object
- same_subject_same_place
- same_subject_same_attribute
- explicit_category_comparison

For rejection return exactly:
{{"decision":"abstain","reason":"first concrete evidence defect"}}

For approval return exactly:
{{"decision":"compose","current_evidence_ids":["E..."],
"historical_evidence_ids":["E..."],"relation_kind":"allowed value",
"historical_subject":"literal named subject","current_subject":"literal named subject",
"shared_scope":"specific shared scope",
"historical_support_quote":"verbatim minimal complete clause",
"current_support_quote":"verbatim minimal complete clause",
"historical_answer_component":"verbatim substring of historical quote",
"current_answer_component":"verbatim substring of current quote",
"information_need":"one natural request for exactly these two components"}}

Keep each answer component under 60 characters. Do not write the final question."""


LITERAL_RELATION_KINDS = {
    "same_subject_same_activity",
    "same_subject_same_event",
    "same_subject_same_role",
    "same_subject_same_object",
    "same_subject_same_place",
    "same_subject_same_attribute",
    "explicit_category_comparison",
}


FORMAT_SYSTEM = (
    "You verbalize an approved literal evidence plan. Do not add, infer, "
    "merge, reinterpret, or correct any fact."
)

FORMAT_TEMPLATE = """Write one natural cross-time question from the approved plan and exact raw
evidence below. The question must test recall; it must NOT disclose its answer.

Relation kind: {relation_kind}
Earlier subject: {historical_subject}
Later subject: {current_subject}
Shared scope: {shared_scope}

PRIVATE ANSWER VALUES -- use these only to check that the question requests the right two slots:
- Earlier value: {historical_component}
- Later value: {current_component}

EXACT EVIDENCE:
{evidence}

Ask for BOTH private values through the subject(s), shared scope, and earlier/later distinction.
NEVER copy, quote, enumerate, paraphrase, hint at, or parenthetically reveal either private value in
the question. In particular, never write "with the earlier ... and the later ..." followed by the
values. A reader must need the evidence to know both values.

Do not claim cause, influence, change, symbolism, or coreference unless the approved plan already
states it. Keep each modifier with its own value: never move a person, recipient, purpose, location,
or time from the later clause to the earlier clause or vice versa. When the two subjects differ,
name both subjects explicitly and do not address them jointly as you/your/they. Do not ask when,
which came first, or any other extra slot unless a private value is itself an explicit time. Do not
mention evidence, labels, turns, sessions, retrieval, conversations, or the private values.

Return exactly {{"question":"..."}} and no other fields."""


def render_pair(spans: list[dict]) -> tuple[str, str, str, dict[str, str]]:
    labels = evidence_label_map(spans)
    by_id = {span_id: label for label, span_id in labels.items()}

    def render(source: str) -> str:
        return "\n".join(
            f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}] "
            f"{span.get('text', '')}"
            for span in spans if span.get("source_kind") == source
        )

    current = render("current")
    historical = render("historical")
    return current, historical, f"{current}\n{historical}", labels


def plan_prompt(spans: list[dict], *, architecture: str = "literal") -> list[dict]:
    current, historical, _all, labels = render_pair(spans)
    template = LITERAL_PLAN_TEMPLATE if architecture == "literal" else PLAN_TEMPLATE
    return [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": template.format(
            current=current,
            historical=historical,
            valid_labels=", ".join(labels),
        )},
    ]


def _normalized_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _quote_sources(quote: str, spans: list[dict], source_kind: str) -> list[dict]:
    needle = _normalized_text(quote)
    if not needle:
        return []
    return [
        span for span in spans
        if span.get("source_kind") == source_kind
        and needle in _normalized_text(span.get("text", ""))
    ]


def _quote_occurs_outside_question(text: str, quote: str) -> bool:
    """Return whether at least one verbatim quote occurrence is not in a question."""
    normalized_text = _normalized_text(text)
    normalized_quote = _normalized_text(quote)
    if normalized_quote.rstrip().endswith("?"):
        return False
    start = normalized_text.find(normalized_quote)
    while start >= 0:
        end = start + len(normalized_quote)
        left = max(
            normalized_text.rfind(".", 0, start),
            normalized_text.rfind("!", 0, start),
            normalized_text.rfind("?", 0, start),
        )
        terminators = [
            pos for pos in (
                normalized_text.find(".", end),
                normalized_text.find("!", end),
                normalized_text.find("?", end),
            ) if pos >= 0
        ]
        right = min(terminators) if terminators else len(normalized_text)
        sentence = normalized_text[left + 1:right + 1].strip()
        if not sentence.endswith("?"):
            return True
        start = normalized_text.find(normalized_quote, start + 1)
    return False


_BRIDGE_STOPWORDS = {
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be",
    "been", "being", "before", "both", "but", "by", "did", "do", "does",
    "doing", "earlier", "for", "from", "great", "good", "had", "has", "have",
    "he", "help", "her", "here", "him", "his", "i", "impact", "in", "into",
    "is", "it", "its", "john", "later", "make", "maria", "me", "more", "my",
    "of", "on", "one", "our", "people", "person", "photo", "pic", "picture",
    "really", "same", "she", "some", "support", "than", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "two", "up", "was", "we",
    "were", "what", "when", "which", "who", "with", "work", "you", "your",
    "activity", "activities", "event", "events", "group", "groups", "remind",
    "new", "set", "setup", "thing", "things", "stuff", "way",
}


_TOKEN_ALIASES = {
    "classes": "class", "fam": "family", "families": "family",
    "joined": "join", "joining": "join", "joins": "join",
    "photos": "photo", "pics": "photo", "pictures": "photo",
    "reminded": "remind", "reminders": "remind", "reminds": "remind",
    "ran": "run", "running": "run", "runs": "run",
    "served": "serve", "serves": "serve", "serving": "serve",
    "shelters": "shelter", "tests": "test",
    "volunteered": "volunteer", "volunteering": "volunteer",
    "volunteers": "volunteer",
}


_RISKY_RELATION_ROOTS = {
    "caus", "chang", "effect", "impact", "influenc", "inspir", "motivat",
    "participat", "reason", "result",
}


def _contract_tokens(text: str, *, keep_generic: bool = False) -> set[str]:
    tokens = set()
    for raw in re.findall(r"[a-z0-9]+", _normalized_text(text)):
        if len(raw) < 2:
            continue
        token = _TOKEN_ALIASES.get(raw, raw)
        if token.endswith("ing") and len(token) > 6:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 5:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if keep_generic or token not in _BRIDGE_STOPWORDS:
            tokens.add(token)
    return tokens


def _relation_roots(text: str) -> set[str]:
    roots = set()
    for token in _contract_tokens(text, keep_generic=True):
        for root in _RISKY_RELATION_ROOTS:
            if token.startswith(root):
                roots.add(root)
    return roots


def literal_coherence_contract_violation(obj: dict) -> str | None:
    historical_quote = obj["historical_support_quote"]
    current_quote = obj["current_support_quote"]
    historical_bridge = _contract_tokens(historical_quote)
    current_bridge = _contract_tokens(current_quote)
    if not historical_bridge.intersection(current_bridge):
        return "no_specific_cross_source_bridge"

    historical_component = _contract_tokens(obj["historical_answer_component"])
    current_component = _contract_tokens(obj["current_answer_component"])
    component_union = historical_component | current_component
    if component_union:
        similarity = len(historical_component & current_component) / len(component_union)
        if similarity >= 0.8:
            return "answer_components_not_distinct"
    if not historical_component - current_component:
        return "historical_component_has_no_unique_information"
    if not current_component - historical_component:
        return "current_component_has_no_unique_information"

    risky_need = _relation_roots(obj["information_need"])
    if risky_need:
        historical_relations = _relation_roots(historical_quote)
        current_relations = _relation_roots(current_quote)
        if not risky_need <= historical_relations.intersection(current_relations):
            return "unsupported_cross_source_relation"
    return None


def _literal_plan_violation(obj: dict, spans: list[dict], labels: dict[str, str]) -> str | None:
    for source_kind, prefix in (("historical", "historical"), ("current", "current")):
        quote = obj[f"{prefix}_support_quote"].strip()
        component = obj[f"{prefix}_answer_component"].strip()
        quoted_spans = _quote_sources(quote, spans, source_kind)
        if not quoted_spans:
            return f"{prefix}_support_quote_not_verbatim"
        if _normalized_text(component) not in _normalized_text(quote):
            return f"{prefix}_component_not_extractive"
        cited_span_ids = {labels[label] for label in obj[f"{prefix}_evidence_ids"]}
        quoted_spans = [
            span for span in quoted_spans if str(span["span_id"]) in cited_span_ids
        ]
        if not quoted_spans:
            return f"{prefix}_quote_not_in_cited_span"
        if not any(
            _quote_occurs_outside_question(str(span.get("text", "")), quote)
            for span in quoted_spans
        ):
            return f"{prefix}_support_is_question"
        subject = _normalized_text(obj[f"{prefix}_subject"])
        quote_text = _normalized_text(quote)
        subject_is_explicit = bool(re.search(
            rf"(?<!\w){re.escape(subject)}(?!\w)", quote_text
        ))
        first_person_claim = bool(re.search(
            r"\b(?:i|me|my|mine|we|our|ours)\b", quote_text
        ))
        speakers = {
            _normalized_text(str(span.get("text", "")).split(":", 1)[0])
            for span in quoted_spans
            if ":" in str(span.get("text", ""))
        }
        if subject in speakers:
            if not subject_is_explicit and not first_person_claim:
                return f"{prefix}_subject_not_locally_grounded"
        elif not subject_is_explicit:
            return f"{prefix}_mentioned_subject_not_explicit"
        if len(component) >= 60:
            return f"{prefix}_component_too_long"
        if len(quote.split()) < 3:
            return f"{prefix}_support_quote_too_short"

    relation_kind = obj["relation_kind"]
    if relation_kind not in LITERAL_RELATION_KINDS:
        return "invalid_relation_kind"
    historical_subject = _normalized_text(obj["historical_subject"])
    current_subject = _normalized_text(obj["current_subject"])
    if (
        relation_kind != "explicit_category_comparison"
        and historical_subject != current_subject
    ):
        return "same_subject_relation_has_different_subjects"
    for prefix in ("historical", "current"):
        subject = _normalized_text(obj[f"{prefix}_subject"])
        cited_span_ids = {labels[label] for label in obj[f"{prefix}_evidence_ids"]}
        cited_text = " ".join(
            _normalized_text(span.get("text", "")) for span in spans
            if str(span["span_id"]) in cited_span_ids
        )
        if subject not in cited_text:
            return f"{prefix}_subject_not_in_cited_span"
    return None


def parse_plan(
    raw: str, spans: list[dict], *, architecture: str = "literal",
) -> tuple[str, dict]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_plan_json", {}
    if not isinstance(obj, dict):
        return "invalid_plan_schema", {}
    if obj.get("decision") == "abstain":
        if set(obj) == {"decision", "reason"} and isinstance(obj.get("reason"), str):
            return "abstained", obj
        return "invalid_abstention_schema", {}
    required = {
        "decision", "current_evidence_ids", "historical_evidence_ids",
        "shared_scope", "historical_answer_component",
        "current_answer_component", "information_need",
    }
    if architecture == "literal":
        required |= {
            "relation_kind", "historical_subject", "current_subject",
            "historical_support_quote", "current_support_quote",
        }
    if obj.get("decision") != "compose" or set(obj) != required:
        return "invalid_plan_schema", {}
    labels = evidence_label_map(spans)
    by_id = {str(span["span_id"]): span for span in spans}
    current_labels = {
        label for label, span_id in labels.items()
        if by_id[span_id].get("source_kind") == "current"
    }
    historical_labels = set(labels) - current_labels
    current_ids = obj.get("current_evidence_ids")
    historical_ids = obj.get("historical_evidence_ids")
    if (
        not isinstance(current_ids, list) or not current_ids
        or not isinstance(historical_ids, list) or not historical_ids
        or any(not isinstance(value, str) for value in current_ids + historical_ids)
        or not set(current_ids) <= current_labels
        or not set(historical_ids) <= historical_labels
    ):
        return "invalid_plan_labels", {}
    text_keys = [
        "shared_scope", "historical_answer_component",
        "current_answer_component", "information_need",
    ]
    if architecture == "literal":
        text_keys += [
            "relation_kind", "historical_subject", "current_subject",
            "historical_support_quote", "current_support_quote",
        ]
    for key in text_keys:
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            return "invalid_plan_text", {}
    historical = obj["historical_answer_component"].strip()
    current = obj["current_answer_component"].strip()
    if architecture == "legacy" and (len(historical) >= 50 or len(current) >= 50):
        return "plan_component_too_long", {}
    if architecture == "literal":
        violation = _literal_plan_violation(obj, spans, labels)
        if violation is not None:
            return violation, {}
        violation = literal_coherence_contract_violation(obj)
        if violation is not None:
            return violation, {}
    answer = f"{historical}; {current}"
    if len(answer) >= 120:
        return "planned_answer_too_long", {}
    selected_labels = historical_ids + current_ids
    selected_ids = [labels[label] for label in selected_labels]
    return "planned", {
        **obj,
        "answer": answer,
        "selected_evidence_ids": selected_ids,
        "selected_spans": [by_id[span_id] for span_id in selected_ids],
    }


def format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    _current, _historical, evidence, _labels = render_pair(spans)
    return [
        {"role": "system", "content": FORMAT_SYSTEM},
        {"role": "user", "content": FORMAT_TEMPLATE.format(
            relation_kind=plan["relation_kind"],
            historical_subject=plan["historical_subject"],
            current_subject=plan["current_subject"],
            shared_scope=plan["shared_scope"],
            historical_component=plan["historical_answer_component"],
            current_component=plan["current_answer_component"],
            evidence=evidence,
        )},
    ]


_FORMAT_REPAIR_GUIDANCE = {
    "question_copies_answer_component": (
        "The draft copied a private answer phrase. Ask only through the subject, "
        "shared scope, and earlier/later slots; disclose none of the values."
    ),
    "question_leaks_answer_value": (
        "The draft leaked one or more words unique to a private answer value. Start "
        "over and use only the shared category plus the subject and time distinction."
    ),
    "cross_subject_pronoun_collapse": (
        "The draft collapsed two people into a pronoun. Name each subject explicitly."
    ),
    "cross_subject_names_missing": (
        "The draft omitted a subject name. Name both subjects explicitly."
    ),
    "question_requests_unanswered_time": (
        "The draft requested a time value absent from the answer. Ask for the two "
        "facts, not their dates or ordering."
    ),
    "invalid_formatter_json": (
        "The output was not one parseable JSON object. Return exactly the required "
        "one-field JSON object."
    ),
    "invalid_formatter_schema": (
        "The output used the wrong JSON schema. Return exactly one question field."
    ),
}


def format_repair_prompt(
    plan: dict, spans: list[dict], *, failure: str, attempt: int,
) -> list[dict]:
    messages = format_prompt(plan, spans)
    guidance = _FORMAT_REPAIR_GUIDANCE.get(
        failure,
        "The draft violated the question contract. Start over and obey every constraint.",
    )
    messages[-1]["content"] += (
        f"\n\nREPAIR PASS {attempt}: The previous draft was rejected as `{failure}`. "
        f"{guidance} Do not defend or minimally edit the rejected wording. Return a "
        "fresh question in exactly the required JSON object."
    )
    return messages


def deterministic_format_fallback(plan: dict) -> str:
    """Write a value-hiding question skeleton when the LLM cannot obey format.

    This fallback verbalizes only fields already approved by the semantic plan:
    fact owners, shared scope, and source order. It never sees or copies either
    private answer component. The ordinary format, Gate A, Gate MH, and Gate T
    checks still apply afterward.
    """
    historical_subject = plan["historical_subject"].strip()
    current_subject = plan["current_subject"].strip()
    shared_scope = plan["shared_scope"].strip()
    if historical_subject.casefold() != current_subject.casefold():
        return (
            f"What did {historical_subject} and {current_subject} respectively "
            f"report regarding {shared_scope}?"
        )
    return (
        f"What did {historical_subject} report earlier and later regarding "
        f"{shared_scope}?"
    )


_EXPLICIT_TIME_VALUE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,2}(?::\d{2})?\b|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b|"
    r"\b(?:yesterday|today|tomorrow|tonight|last|next)\s+"
    r"(?:day|night|week|weekend|month|year|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)


def formatted_question_contract_violation(question: str, plan: dict) -> str | None:
    historical_subject = plan.get("historical_subject", "").strip()
    current_subject = plan.get("current_subject", "").strip()
    lowered = question.casefold()
    if historical_subject.casefold() != current_subject.casefold():
        if re.search(r"\b(?:you|your|yours|they|their|theirs)\b", lowered):
            return "cross_subject_pronoun_collapse"
        if (
            historical_subject.casefold() not in lowered
            or current_subject.casefold() not in lowered
        ):
            return "cross_subject_names_missing"
    asks_explicit_time = bool(re.search(
        r"\bwhen\b|\bwhat\s+(?:date|day|month|year)\b|"
        r"\bwhich\b[^?.]{0,40}\b(?:first|earlier|later)\b",
        lowered,
    ))
    if asks_explicit_time and not _EXPLICIT_TIME_VALUE.search(plan["answer"]):
        return "question_requests_unanswered_time"

    # The component intersection is the permissible category/bridge (for
    # example, "tournament"). Tokens unique to either component are the
    # answer values and must remain hidden from the question.
    historical_component = plan["historical_answer_component"]
    current_component = plan["current_answer_component"]
    normalized_question = _normalized_text(question)
    for component in (historical_component, current_component):
        normalized_component = _normalized_text(component)
        if len(normalized_component) >= 3 and normalized_component in normalized_question:
            return "question_copies_answer_component"
    historical_tokens = _contract_tokens(historical_component)
    current_tokens = _contract_tokens(current_component)
    shared_scope_tokens = _contract_tokens(plan.get("shared_scope", ""))
    private_tokens = (
        (historical_tokens - current_tokens) | (current_tokens - historical_tokens)
    ) - shared_scope_tokens
    leaked_tokens = private_tokens & _contract_tokens(question)
    if leaked_tokens:
        return "question_leaks_answer_value"
    return None


def parse_formatted_question(raw: str, task: dict) -> tuple[str, str | None]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_formatter_json", None
    if not isinstance(obj, dict) or set(obj) != {"question"}:
        return "invalid_formatter_schema", None
    question = obj.get("question")
    if not isinstance(question, str) or not question.strip():
        return "invalid_formatted_question", None
    question = question.strip()
    if task.get("plan", {}).get("relation_kind"):
        violation = formatted_question_contract_violation(question, task["plan"])
        if violation is not None:
            return violation, None
    candidate = json.dumps({
        "question": question,
        "answer": task["answer"],
        "evidence_ids": task["plan"]["historical_evidence_ids"]
        + task["plan"]["current_evidence_ids"],
    })
    labels = evidence_label_map(task["spans"])
    q, _a, evidence_ids = parse_candidate_details(
        candidate,
        qtype="multi_hop",
        allowed_evidence_ids={str(span["span_id"]) for span in task["spans"]},
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None or evidence_ids != task["selected_evidence_ids"]:
        return "invalid_candidate_contract", None
    violation = proposer_format_contract_violation(q, task["answer"])
    if violation is not None:
        return violation, None
    return "parsed", q


# The locked audit now exercises the exact production prompt/parser contracts.
# Keep the older definitions above in this artifact script so historical JSONL
# files remain interpretable, but do not let them drift from the live trainer.
from quarl.memsp import multihop_literal as _production_literal  # noqa: E402


def plan_prompt(spans: list[dict], *, architecture: str = "literal") -> list[dict]:
    if architecture != "literal":
        raise ValueError("the production multi-hop architecture is literal only")
    return _production_literal.plan_prompt(spans)


def parse_plan(
    raw: str, spans: list[dict], *, architecture: str = "literal",
) -> tuple[str, dict]:
    if architecture != "literal":
        raise ValueError("the production multi-hop architecture is literal only")
    return _production_literal.parse_plan(raw, spans)


def format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    return _production_literal.format_prompt(plan, spans)


def format_repair_prompt(
    plan: dict, spans: list[dict], *, failure: str, attempt: int,
) -> list[dict]:
    return _production_literal.format_repair_prompt(
        plan, spans, failure=failure, attempt=attempt
    )


def formatted_question_contract_violation(question: str, plan: dict) -> str | None:
    return _production_literal.formatted_question_contract_violation(question, plan)


def parse_formatted_question(raw: str, task: dict) -> tuple[str, str | None]:
    status, question = _production_literal.parse_formatted_question(
        raw, task["plan"]
    )
    if status != "parsed":
        return status, question
    # Preserve the audit's final end-to-end schema assertion in addition to
    # the production formatter contract.
    candidate = json.dumps({
        "question": question,
        "answer": task["answer"],
        "evidence_ids": task["plan"]["historical_evidence_ids"]
        + task["plan"]["current_evidence_ids"],
    })
    labels = evidence_label_map(task["spans"])
    q, _a, evidence_ids = parse_candidate_details(
        candidate,
        qtype="multi_hop",
        allowed_evidence_ids={str(span["span_id"]) for span in task["spans"]},
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None or evidence_ids != task["selected_evidence_ids"]:
        return "invalid_candidate_contract", None
    violation = proposer_format_contract_violation(q, task["answer"])
    if violation is not None:
        return violation, None
    return "parsed", q


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    parser.add_argument(
        "--stream-id", default="",
        help=(
            "Optional raw-session stream to probe without learned-memory diagnostics. "
            "When omitted, use the stream and pre/post states from --prefix."
        ),
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--searches-per-window", type=int, default=2)
    parser.add_argument("--hits-per-search", type=int, default=3)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--architecture", choices=("literal",), default="literal")
    parser.add_argument(
        "--formatter-retries", type=int, default=2,
        help="Contract-guided rewrite passes after a formatter failure.",
    )
    parser.add_argument(
        "--window-indices", default="",
        help="Optional comma-separated exact session indices; overrides --samples.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--minimum-approval-rate", type=float, default=0.5)
    parser.add_argument("--minimum-formatted-proposals", type=int, default=10)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_multihop_raw_session_pair_plans"),
    )
    args = parser.parse_args()

    if not 0.0 <= args.minimum_approval_rate <= 1.0:
        raise ValueError("--minimum-approval-rate must be between zero and one")
    if args.minimum_formatted_proposals < 1:
        raise ValueError("--minimum-formatted-proposals must be positive")
    if args.formatter_retries < 0:
        raise ValueError("--formatter-retries cannot be negative")

    if args.stream_id.strip():
        stream_id = args.stream_id.strip()
        states = None
        replay = []
    else:
        stream_id, states, replay = reconstruct_prefix_states(args.prefix)
    sessions = load_sessions(args.sessions, stream_id)
    if not sessions:
        raise ValueError(f"no raw sessions found for {stream_id}")
    if states is not None and len(states) != len(sessions) + 1:
        raise RuntimeError("learned-memory states do not align with raw sessions")
    if args.window_indices.strip():
        windows = sorted({
            int(value.strip()) for value in args.window_indices.split(",")
            if value.strip()
        })
        if not windows or windows[0] < 1 or windows[-1] >= len(sessions):
            raise ValueError("--window-indices must be within the historical-prefix range")
    else:
        windows = choose_windows(len(sessions), args.samples, args.seed)
    window_tasks = []
    for index, k in enumerate(windows):
        current = exact_turn_spans([sessions[k]], "current")
        window_tasks.append({
            "window_index": index,
            "session_index": k,
            "current_spans": current,
            "search_prompt": search_prompt(current),
        })
    search_requests = [
        (index, "search_plan", task["search_prompt"])
        for index, task in enumerate(window_tasks)
    ]
    for index, label, result in invoke_many(
        search_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=False,
    ):
        window_tasks[index][label] = result

    tasks, seen_pairs = [], set()
    for window in window_tasks:
        status, searches = parse_search_plan(
            window["search_plan"].get("raw", ""), window["current_spans"]
        ) if window["search_plan"].get("ok") else ("search_request_error", [])
        window["search_status"] = status
        window["searches"] = searches
        if status != "search_planned":
            continue
        k = window["session_index"]
        historical_all = exact_turn_spans(sessions[:k], "historical")
        current_by_id = {
            str(span["span_id"]): span for span in window["current_spans"]
        }
        for search_index, search in enumerate(searches[: args.searches_per_window]):
            hits, _raw = search_raw_turns(
                historical_all, [search["query"]],
                topk=args.hits_per_search, limit=args.hits_per_search,
            )
            current = [
                dict(current_by_id[span_id]) for span_id in search["current_span_ids"]
            ]
            for rank, hit in enumerate(hits, 1):
                key = (
                    k, tuple(search["current_span_ids"]), str(hit["span_id"])
                )
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                spans = current + [dict(hit)]
                tasks.append({
                    "pair_idx": len(tasks),
                    "arm": "repaired",
                    "qtype": "multi_hop",
                    "step": 20,
                    "window_id": f"{stream_id}::k{k}j1",
                    "stream_id": stream_id,
                    "session_index": k,
                    "search_index": search_index,
                    "search_rank": rank,
                    "search": search,
                    "spans": spans,
                    "plan_prompt": plan_prompt(spans, architecture=args.architecture),
                })
    print(
        f"planned {len(window_tasks)} raw-session searches; built {len(tasks)} "
        "one-anchor/one-hit semantic pairs",
        flush=True,
    )

    plan_requests = [
        (index, "plan_generation", task["plan_prompt"])
        for index, task in enumerate(tasks)
    ]
    for index, label, result in invoke_many(
        plan_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        tasks[index][label] = result
    formatter_requests = []
    for index, task in enumerate(tasks):
        result = task["plan_generation"]
        status, plan = parse_plan(
            result.get("raw", ""), task["spans"], architecture=args.architecture
        ) if result.get("ok") else ("plan_request_error", {})
        task["plan_status"] = status
        task["plan"] = plan
        if status != "planned":
            continue
        task.update({
            "answer": plan["answer"],
            "selected_evidence_ids": plan["selected_evidence_ids"],
            "selected_spans": plan["selected_spans"],
        })
        formatter_requests.append((index, "formatter_generation", format_prompt(plan, task["spans"])))
    for index, label, result in invoke_many(
        formatter_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        tasks[index][label] = result
    for task in tasks:
        result = task.get("formatter_generation")
        if result is None:
            task["parse_status"] = "not_attempted"
            continue
        status, question = parse_formatted_question(result.get("raw", ""), task)
        task["parse_status"] = status
        task["formatter_attempts"] = [{
            "attempt": 0,
            "parse_status": status,
            "result": result,
        }]
        if question is not None:
            task["question"] = question

    for retry in range(1, args.formatter_retries + 1):
        retry_requests = [
            (
                index,
                f"formatter_retry_{retry}",
                format_repair_prompt(
                    task["plan"], task["spans"],
                    failure=task["parse_status"], attempt=retry,
                ),
            )
            for index, task in enumerate(tasks)
            if task.get("formatter_generation") is not None
            and task.get("parse_status") != "parsed"
        ]
        if not retry_requests:
            break
        for index, _label, result in invoke_many(
            retry_requests, base_url=args.base_url, model=args.model,
            workers=args.workers, max_tokens=args.max_tokens,
            timeout=args.timeout, seed=args.seed, enable_thinking=True,
        ):
            task = tasks[index]
            status, question = parse_formatted_question(result.get("raw", ""), task)
            task["formatter_generation"] = result
            task["parse_status"] = status
            task.setdefault("formatter_attempts", []).append({
                "attempt": retry,
                "parse_status": status,
                "result": result,
            })
            task.pop("question", None)
            if question is not None:
                task["question"] = question

    for task in tasks:
        if (
            task.get("formatter_generation") is None
            or task.get("parse_status") == "parsed"
        ):
            continue
        question = deterministic_format_fallback(task["plan"])
        result = {
            "ok": True,
            "raw": json.dumps({"question": question}),
            "deterministic_fallback": True,
        }
        status, parsed_question = parse_formatted_question(result["raw"], task)
        task["formatter_generation"] = result
        task["parse_status"] = status
        task.setdefault("formatter_attempts", []).append({
            "attempt": "deterministic_fallback",
            "parse_status": status,
            "result": result,
        })
        task.pop("question", None)
        if parsed_question is not None:
            task["question"] = parsed_question

    formatter_attempted = [
        task for task in tasks if task.get("formatter_generation") is not None
    ]
    parsed = [task for task in tasks if task.get("parse_status") == "parsed"]
    gate_requests = []
    for index, task in enumerate(tasks):
        if task.get("parse_status") != "parsed":
            continue
        gate_requests.extend([
            (index, "gate_a_quality", quality_prompt(task)),
            (index, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])
        if states is not None:
            k = task["session_index"]
            task["memory_coverage"] = memory_coverage_diagnostics(
                task["selected_spans"], states[k], states[k + 1]
            )
            gate_requests.append((
                index, "postwrite_memory_support",
                support_prompt(task, memory_spans(states[k + 1])),
            ))
    for index, label, result in invoke_many(
        gate_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        tasks[index][label] = result
    for task in parsed:
        apply_gate_a(task)
        support = task.get("postwrite_memory_support", {})
        verdict = (
            _parse_candidate_verdict(extract_answer(support.get("raw", "")))
            if support.get("ok") else None
        )
        task["postwrite_memory_support_verdict"] = verdict
        task["postwrite_memory_semantically_sufficient"] = verdict == "correct"

    mh_requests = []
    for index, task in enumerate(tasks):
        if task.get("parse_status") != "parsed" or task.get("gate_a") != "pass":
            continue
        task["gate_mh_ablations"] = []
        for removed in task["selected_spans"]:
            remaining = [
                span for span in task["selected_spans"]
                if span["span_id"] != removed["span_id"]
            ]
            ablation = {"removed_span_id": removed["span_id"]}
            task["gate_mh_ablations"].append(ablation)
            mh_requests.append((
                index, f"gate_mh::{removed['span_id']}", support_prompt(task, remaining)
            ))
    for index, label, result in invoke_many(
        mh_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed, enable_thinking=True,
    ):
        removed_id = label.split("::", 1)[1]
        ablation = next(
            item for item in tasks[index]["gate_mh_ablations"]
            if str(item["removed_span_id"]) == removed_id
        )
        ablation["result"] = result
    for task in parsed:
        if task.get("gate_a") == "pass":
            apply_gate_mh(task)
        temporal_violation = (
            temporal_answer_contract_violation(
                task["answer"], task["selected_spans"]
            )
            if question_requests_time(task["question"])
            else None
        )
        task["gate_t"] = "fail" if temporal_violation else "pass"
        task["gate_t_reason"] = temporal_violation

    accepted = [
        task for task in parsed
        if task.get("gate_a") == "pass"
        and task.get("gate_mh") == "pass"
        and task.get("gate_t") == "pass"
    ]
    approval_rate = (
        len(accepted) / len(formatter_attempted) if formatter_attempted else 0.0
    )
    summary = {
        "scope": {
            "stream_id": stream_id,
            "windows": windows,
            "window_count": len(window_tasks),
            "pair_count": len(tasks),
            "raw_generation_source": "exact_prefix_sessions_only",
            "learned_memory_used_for_generation": False,
            "optimizer_or_training": False,
            "architecture": args.architecture,
            "formatter_retries": args.formatter_retries,
        },
        "window_search_status": dict(Counter(
            task.get("search_status") for task in window_tasks
        )),
        "plan_status": dict(Counter(task.get("plan_status") for task in tasks)),
        "parse_status": dict(Counter(task.get("parse_status") for task in tasks)),
        "formatter_attempted": len(formatter_attempted),
        "formatter_generation_attempts": sum(
            len(task.get("formatter_attempts", [])) for task in tasks
        ),
        "formatter_recovered_by_retry": sum(
            task.get("parse_status") == "parsed"
            and len(task.get("formatter_attempts", [])) > 1
            and not task.get("formatter_generation", {}).get("deterministic_fallback")
            for task in tasks
        ),
        "formatter_recovered_by_deterministic_fallback": sum(
            task.get("parse_status") == "parsed"
            and task.get("formatter_generation", {}).get("deterministic_fallback", False)
            for task in tasks
        ),
        "parsed": len(parsed),
        "gate_a": dict(Counter(task.get("gate_a") for task in parsed)),
        "gate_mh_after_a": dict(Counter(
            task.get("gate_mh") for task in parsed if task.get("gate_a") == "pass"
        )),
        "gate_t": dict(Counter(task.get("gate_t") for task in parsed)),
        "gate_a_and_mh_pass": sum(
            task.get("gate_a") == "pass" and task.get("gate_mh") == "pass"
            for task in parsed
        ),
        "proposer_approved_a_mh_t": len(accepted),
        "approval_rate_among_formatted": approval_rate,
        "approval_rate_among_contract_valid": (
            len(accepted) / len(parsed) if parsed else 0.0
        ),
        "approval_rate_among_raw_pairs": len(accepted) / len(tasks) if tasks else 0.0,
        "acceptance_target": {
            "minimum_approval_rate": args.minimum_approval_rate,
            "minimum_formatted_proposals": args.minimum_formatted_proposals,
            "target_met": (
                len(formatter_attempted) >= args.minimum_formatted_proposals
                and approval_rate >= args.minimum_approval_rate
            ),
        },
        "approval_floor": {
            "minimum_rate": args.minimum_approval_rate,
            "minimum_formatted_proposals": args.minimum_formatted_proposals,
            "rate_passed": bool(formatter_attempted) and (
                len(accepted) / len(formatter_attempted)
                >= args.minimum_approval_rate
            ),
            "sample_size_passed": (
                len(formatter_attempted) >= args.minimum_formatted_proposals
            ),
        },
        "postwrite_provenance_complete": (
            sum(
                task["memory_coverage"]["all_postwrite_provenance_complete"]
                for task in parsed
            ) if states is not None else None
        ),
        "postwrite_memory_semantically_sufficient": (
            sum(
                task.get("postwrite_memory_semantically_sufficient", False)
                for task in parsed
            ) if states is not None else None
        ),
        "accepted_postwrite_memory_semantically_sufficient": (
            sum(
                task.get("postwrite_memory_semantically_sufficient", False)
                for task in accepted
            ) if states is not None else None
        ),
        "prefix_replay_sessions": len(replay),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"records_n{len(tasks)}.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            clean = {
                key: value for key, value in task.items()
                if key not in {"plan_prompt"}
            }
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    window_records = args.output_dir / f"windows_n{len(window_tasks)}.jsonl"
    with window_records.open("w") as handle:
        for task in window_tasks:
            clean = {key: value for key, value in task.items() if key != "search_prompt"}
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / f"summary_n{len(tasks)}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nwindows: {window_records}\nsummary: {summary_path}", flush=True)
    if len(formatter_attempted) < args.minimum_formatted_proposals:
        raise RuntimeError(
            "proposer approval audit is underpowered: "
            f"formatter_attempted={len(formatter_attempted)} "
            f"required={args.minimum_formatted_proposals}"
        )
    if approval_rate < args.minimum_approval_rate:
        raise RuntimeError(
            "proposer approval floor not met: "
            f"approved={len(accepted)} formatter_attempted={len(formatter_attempted)} "
            f"rate={approval_rate:.6f} floor={args.minimum_approval_rate:.6f}"
        )


if __name__ == "__main__":
    main()
