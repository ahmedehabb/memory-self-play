"""Production contracts for raw-session, literal multi-hop generation.

This module deliberately contains no model-serving or training code.  It owns
the prompts and deterministic contracts shared by the live trainer and the
inference-only acceptance audit:

1. select concrete current-session anchors and search exact earlier turns;
2. approve a literal two-source semantic plan or abstain;
3. verbalize the immutable plan without exposing its answer values.

Writer-produced memory is not consulted while constructing the question.  It
is tested only after the raw-supported question exists, so a missing fact is a
writer-coverage failure rather than a proposer blind spot.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from quarl.memsp.stage2_prompts import solver_view
from quarl.tool.memory_server import _bm25_document_tokens, _bm25_tokenize


SEARCH_SYSTEM = (
    "You are an evidence-search planner. Inspect only literal facts in the "
    "current raw session and formulate focused searches over earlier raw sessions."
)

SEARCH_TEMPLATE = """Inspect the CURRENT SESSION below. Select up to three concrete, answer-bearing
current facts that might have a meaningful earlier counterpart: the same named person plus the same
specific activity, event, object, place, role, project, or attribute. For each fact, write one short
historical search query using the person's name and distinctive literal keywords.

You are NOT being asked to inspect or predict the earlier results in this stage. A separate search
tool will execute your query after you return JSON. Your only job now is to select current anchors
and serialize search queries. Do not propose a final question yet. Do not search for generic themes
such as support, positivity, kindness, impact, or memories. A greeting, question, acknowledgement,
generic praise, and a photo caption with no stated participant action are not answer-bearing facts.
It is valid to return no searches when this current session has no useful anchor.

CURRENT SESSION:
{current}

Valid current labels: {valid_labels}

Return exactly one JSON object:
{{"searches":[{{"current_evidence_ids":["C1"],"current_fact":"short literal fact",
"query":"person plus distinctive event keywords"}}]}}

Use only valid C-labels. Emit at most three searches and no other fields."""


PLAN_SYSTEM = (
    "You are a conservative evidence analyst. Approve only literal, coherent "
    "cross-time information needs; never repair an incompatible evidence pair."
)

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
9. Preserve assertion status. "Could write an application" is a hypothetical proposal, not an
   application that was developed; the answer component and information need must retain that
   modality. "Created something awesome" is not a complete value because it never identifies what.
10. Every specific modifier in shared_scope must be supported on BOTH sides. For example,
   "interviews with developers" plus "mentoring game developers" supports a developers scope, not
   a game-development scope: the earlier clause never says those developers worked on games.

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


LITERAL_RELATION_KINDS = {
    "same_subject_same_activity",
    "same_subject_same_event",
    "same_subject_same_role",
    "same_subject_same_object",
    "same_subject_same_place",
    "same_subject_same_attribute",
    "explicit_category_comparison",
}


def _strip_leading_think(text: str) -> str:
    """Remove a native-thinking prefix while preserving the final JSON."""
    value = str(text or "").strip()
    value = re.sub(r"^\s*<think>.*?</think>\s*", "", value, flags=re.I | re.S)
    return value.strip()


def evidence_labels(spans: list[dict]) -> dict[str, str]:
    """Dense labels in the same current-then-history order as production."""
    ordered = [s for s in spans if s.get("source_kind") == "current"] + [
        s for s in spans if s.get("source_kind") != "current"
    ]
    return {f"E{index}": str(span["span_id"]) for index, span in enumerate(ordered, 1)}


def render_current_for_search(current: list[dict]) -> tuple[str, dict[str, str]]:
    label_map = {
        f"C{index}": str(span["span_id"])
        for index, span in enumerate(current, 1)
    }
    by_id = {span_id: label for label, span_id in label_map.items()}
    lines = [
        f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}] "
        f"{span.get('text', '')}"
        for span in current
    ]
    return "\n".join(lines), label_map


def search_prompt(current: list[dict]) -> list[dict]:
    rendered, labels = render_current_for_search(current)
    user = SEARCH_TEMPLATE.format(
        current=rendered,
        valid_labels=", ".join(labels),
    )
    # Qwen3's native switch keeps this bounded serialization stage from
    # spending the completion budget reasoning about search hits it has not
    # seen. The semantic-plan and formatter stages retain native thinking.
    user = f"{user.rstrip()}\n\n/no_think"
    return [
        {"role": "system", "content": SEARCH_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_search_plan(raw: str, current: list[dict]) -> tuple[str, list[dict]]:
    try:
        obj = json.loads(_strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_search_json", []
    if not isinstance(obj, dict) or set(obj) != {"searches"}:
        return "invalid_search_schema", []
    searches = obj.get("searches")
    if not isinstance(searches, list) or len(searches) > 3:
        return "invalid_search_schema", []
    _, labels = render_current_for_search(current)
    cleaned = []
    for item in searches:
        if not isinstance(item, dict) or set(item) != {
            "current_evidence_ids", "current_fact", "query"
        }:
            return "invalid_search_schema", []
        cited = item.get("current_evidence_ids")
        fact = item.get("current_fact")
        query = item.get("query")
        if (
            not isinstance(cited, list) or not cited
            or any(not isinstance(label, str) for label in cited)
            or not set(cited) <= set(labels)
            or not isinstance(fact, str) or not fact.strip()
            or not isinstance(query, str) or len(query.split()) < 2
        ):
            return "invalid_search_content", []
        cleaned.append({
            "current_evidence_ids": list(cited),
            "current_span_ids": [labels[label] for label in cited],
            "current_fact": fact.strip(),
            "query": query.strip(),
        })
    return ("no_searches" if not cleaned else "search_planned"), cleaned


def _raw_turn_entries(historical: list[dict]) -> list[dict]:
    return [
        {
            "id": str(span["span_id"]),
            "fact": str(span.get("text", "")),
            "source_sessions": [],
            "source_span_ids": [str(span["span_id"])],
            "history": [],
        }
        for span in historical
    ]


def search_raw_turns(
    historical: list[dict], queries: list[str], *, topk: int, limit: int,
) -> tuple[list[dict], list[list[dict]]]:
    """BM25-search immutable exact turns and rank-interleave query results."""
    if not historical or not queries:
        return [], [[] for _ in queries]
    entries = _raw_turn_entries(historical)
    ids = [str(entry["id"]) for entry in entries]
    texts = [solver_view(entry) for entry in entries]
    document_tokens = [
        _bm25_document_tokens(text, False) for text in texts
    ]
    token_sets = [set(tokens) for tokens in document_tokens]
    bm25 = BM25Okapi(document_tokens)
    results = []
    for query in queries:
        query_tokens = _bm25_tokenize(query)
        if not query_tokens:
            results.append([])
            continue
        scores = bm25.get_scores(query_tokens)
        query_set = set(query_tokens)
        eligible = [
            index for index, tokens in enumerate(token_sets)
            if query_set.intersection(tokens)
        ]
        ranked = sorted(
            eligible, key=lambda index: float(scores[index]), reverse=True
        )[:topk]
        results.append([
            {
                "document": {"id": ids[index], "fact": entries[index]["fact"]},
                "score": float(scores[index]),
            }
            for index in ranked
        ])
    by_id = {str(span["span_id"]): span for span in historical}
    selected, seen = [], set()
    max_rank = max((len(hits) for hits in results), default=0)
    for rank in range(max_rank):
        for hits in results:
            if rank >= len(hits):
                continue
            span_id = str(hits[rank]["document"]["id"])
            if span_id in seen or span_id not in by_id:
                continue
            seen.add(span_id)
            selected.append(dict(by_id[span_id]))
            if len(selected) >= limit:
                return selected, results
    return selected, results


def raw_session_pairs(
    current: list[dict], historical: list[dict], searches: list[dict], *,
    searches_per_window: int = 2, hits_per_search: int = 3,
) -> list[dict]:
    """Preserve one selected current anchor and one exact hit per pair."""
    current_by_id = {str(span["span_id"]): span for span in current}
    pairs, seen = [], set()
    for search_index, search in enumerate(searches[:searches_per_window]):
        hits, _ = search_raw_turns(
            historical, [search["query"]], topk=hits_per_search,
            limit=hits_per_search,
        )
        anchors = [
            dict(current_by_id[span_id]) for span_id in search["current_span_ids"]
            if span_id in current_by_id
        ]
        if not anchors:
            continue
        for rank, hit in enumerate(hits, 1):
            key = (tuple(search["current_span_ids"]), str(hit["span_id"]))
            if key in seen:
                continue
            seen.add(key)
            pairs.append({
                "pair_id": f"raw::{search_index}::{rank}::{hit['span_id']}",
                "search_index": search_index,
                "search_rank": rank,
                "search": dict(search),
                "spans": anchors + [dict(hit)],
            })
    return pairs


def render_pair(spans: list[dict]) -> tuple[str, str, str, dict[str, str]]:
    labels = evidence_labels(spans)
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


def plan_prompt(spans: list[dict]) -> list[dict]:
    current, historical, _all, labels = render_pair(spans)
    return [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": LITERAL_PLAN_TEMPLATE.format(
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
    "activities": "activity", "classes": "class", "combining": "combine",
    "fam": "family", "families": "family", "gaming": "game",
    "joined": "join", "joining": "join", "joins": "join",
    "photos": "photo", "pics": "photo", "pictures": "photo",
    "reminded": "remind", "reminders": "remind", "reminds": "remind",
    "ran": "run", "running": "run", "runs": "run",
    "served": "serve", "serves": "serve", "serving": "serve",
    "shelters": "shelter", "tests": "test", "trip": "travel", "trips": "travel",
    "volunteered": "volunteer", "volunteering": "volunteer",
    "volunteers": "volunteer",
}

_NONACTUAL_MARKER_RE = re.compile(
    r"\b(?:could|would|might|hope(?:d)?\s+to|want(?:ed)?\s+to|"
    r"plan(?:ned)?\s+to|intend(?:ed)?\s+to)\b",
    re.I,
)

_VAGUE_VALUE_RE = re.compile(
    r"\b(?:something|stuff|some\s+(?:kind|sort)\s+of\s+thing|things?)\b",
    re.I,
)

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


def literal_coherence_contract_violation(obj: dict) -> Optional[str]:
    historical_bridge = _contract_tokens(obj["historical_support_quote"])
    current_bridge = _contract_tokens(obj["current_support_quote"])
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
        historical_relations = _relation_roots(obj["historical_support_quote"])
        current_relations = _relation_roots(obj["current_support_quote"])
        if not risky_need <= historical_relations.intersection(current_relations):
            return "unsupported_cross_source_relation"
    return None


def _literal_plan_violation(
    obj: dict, spans: list[dict], labels: dict[str, str],
) -> Optional[str]:
    for source_kind, prefix in (("historical", "historical"), ("current", "current")):
        quote = obj[f"{prefix}_support_quote"].strip()
        component = obj[f"{prefix}_answer_component"].strip()
        quoted_spans = _quote_sources(quote, spans, source_kind)
        if not quoted_spans:
            return f"{prefix}_support_quote_not_verbatim"
        if _normalized_text(component) not in _normalized_text(quote):
            return f"{prefix}_component_not_extractive"
        if _VAGUE_VALUE_RE.search(component):
            return f"{prefix}_component_is_vague_placeholder"
        if (
            _NONACTUAL_MARKER_RE.search(quote)
            and not _NONACTUAL_MARKER_RE.search(component)
        ):
            return f"{prefix}_component_drops_nonactual_modality"
        cited_span_ids = {labels[label] for label in obj[f"{prefix}_evidence_ids"]}
        quoted_spans = [
            span for span in quoted_spans
            if str(span["span_id"]) in cited_span_ids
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
            for span in quoted_spans if ":" in str(span.get("text", ""))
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
    if relation_kind != "explicit_category_comparison" and historical_subject != current_subject:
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


def parse_plan(raw: str, spans: list[dict]) -> tuple[str, dict[str, Any]]:
    try:
        obj = json.loads(_strip_leading_think(raw))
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
        "relation_kind", "historical_subject", "current_subject", "shared_scope",
        "historical_support_quote", "current_support_quote",
        "historical_answer_component", "current_answer_component", "information_need",
    }
    if obj.get("decision") != "compose" or set(obj) != required:
        return "invalid_plan_schema", {}
    labels = evidence_labels(spans)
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
    for key in required - {"decision", "current_evidence_ids", "historical_evidence_ids"}:
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            return "invalid_plan_text", {}
    violation = _literal_plan_violation(obj, spans, labels)
    if violation is not None:
        return violation, {}
    violation = literal_coherence_contract_violation(obj)
    if violation is not None:
        return violation, {}
    answer = (
        f"{obj['historical_answer_component'].strip()}; "
        f"{obj['current_answer_component'].strip()}"
    )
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
        "The draft leaked words unique to a private answer value. Start over and "
        "use only the shared category, subject names, and time distinction."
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
    """Build a contract-specific formatter retry without changing the plan.

    The retry can repair only verbalization.  Evidence, answer components,
    citations, subjects, and shared scope remain immutable, so a formatter
    retry cannot smuggle in a semantic repair or receive credit for one.
    """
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


_EXPLICIT_TIME_VALUE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,2}(?::\d{2})?\b|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b|"
    r"\b(?:yesterday|today|tomorrow|tonight|last|next)\s+"
    r"(?:day|night|week|weekend|month|year|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)\b",
    re.I,
)


def formatted_question_contract_violation(question: str, plan: dict) -> Optional[str]:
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
    normalized_question = _normalized_text(question)
    historical_component = plan["historical_answer_component"]
    current_component = plan["current_answer_component"]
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
    if private_tokens & _contract_tokens(question):
        return "question_leaks_answer_value"
    return None


def parse_formatted_question(raw: str, plan: dict) -> tuple[str, Optional[str]]:
    try:
        obj = json.loads(_strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_formatter_json", None
    if not isinstance(obj, dict) or set(obj) != {"question"}:
        return "invalid_formatter_schema", None
    question = obj.get("question")
    if not isinstance(question, str) or not question.strip():
        return "invalid_formatted_question", None
    question = question.strip()
    violation = formatted_question_contract_violation(question, plan)
    if violation is not None:
        return violation, None
    if len(plan["answer"]) >= 120 or plan["answer"].casefold() in question.casefold():
        return "invalid_candidate_contract", None
    return "parsed", question


def generation_row(
    prompt: list[dict], *, index: int, window_id: str, stream_id: str,
    qtype: str, stage: str,
) -> dict:
    """Create the standard RLHFDataset row used by live inference calls."""
    return {
        "data_source": "memsp_proposer",
        "prompt": prompt,
        "ability": "question-proposing",
        "reward_model": {
            "style": "rule",
            "ground_truth": {"target": ["<computed downstream>"]},
        },
        "extra_info": {
            "index": index,
            "window_id": window_id,
            "stream_id": stream_id,
            "qtype": qtype,
            "generation_stage": stage,
            "need_tools_kwargs": False,
        },
    }
