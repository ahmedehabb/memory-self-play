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
import threading
from typing import Any, Optional

from quarl.tool.memory_server import DenseEncoder


SEARCH_SYSTEM = (
    "You are an evidence-search planner. Inspect only literal facts in the "
    "current raw session and formulate focused searches over earlier raw sessions."
)

SEARCH_TEMPLATE = """Inspect the CURRENT SESSION and select at most three atomic current facts worth
searching against earlier raw sessions. This stage proposes retrieval hypotheses only; it does not
write a question or assume that a related historical fact exists.

A valid anchor must be a directly asserted, answer-bearing fact. It may be an actual update, result,
changed stage, same-event detail, explicit cause/consequence, one member of a precise semantic
category, or one side of an explicit entity refinement. Plans and feelings can be answer-bearing
category values; they simply must not be mislabeled as completed outcomes. Questions, praise, and
photos without a stated fact are not anchors. Words such as "still", "again", or a later timestamp
do not by themselves create progression.

For each anchor:
1. Copy current_fact verbatim as exactly one smallest complete clause that states one proposition.
   Do not copy the speaker label, an adjacent sentence, or a second proposition from the turn.
2. Preserve any phrase needed to resolve a local reference. Keep the query faithful to the selected
   fact, but allow ordinary paraphrase, instance-to-category search, and semantic entity refinement;
   the query need not repeat the anchor's words. Include a person/entity when it helps disambiguate.
3. Choose one plausible operator and describe the precise earlier endpoint it would require:
   - plan_to_outcome: an explicit earlier plan, attempt, or unfinished goal followed by an actual
     completion or result;
   - state_progression: two different asserted stages of the same identifiable entity or goal;
   - explicit_same_event_update: a later fact about the exact same unique event;
   - explicit_causal_chain: one clause explicitly identifies the other fact as its cause/reference;
   - semantic_category_aggregation: a distinct earlier member/value of the same precise answer
     category, without claiming the reports are one event or a change;
   - explicit_entity_refinement: a broader/narrower identity or containment relation supported by
     explicit context or reliable semantics.
   - semantic_relation: another specific, evidence-supported semantic relation not captured above;
     name the relation in the missing endpoint instead of forcing it into a wrong operator.
4. Write a short dense query from names, entities, actions, states, categories, or relations likely
   to retrieve the raw earlier turn. Temporal/relational terms are allowed when actually useful.

Do not select facts merely because they share a broad topic or noun. Repeated or parallel facts are
eligible only when they supply distinct values in one precise bounded category; do not redescribe
them as a progression, shared event, or cause. For asymmetric operators the current fact occupies
the later side; category aggregation is chronological only for routing. The operator and missing
endpoint are search intent, not evidence. Return no searches when no anchor satisfies these
conditions; abstention is expected.

CURRENT SESSION:
{current}

Valid current labels: {valid_labels}

Return exactly one JSON object and no other fields:
{{"searches":[{{"current_evidence_ids":["C1"],"current_fact":"verbatim complete clause",
"target_operator":"one allowed operator","missing_endpoint":"precise historical fact needed",
"query":"literal person entity action state terms"}}]}}

Use only valid C-labels and at most three search objects. Reason briefly, reserve room for the JSON,
and end with exactly that object."""


PLAN_SYSTEM = (
    "You are a conservative evidence analyst. Approve only literal, coherent "
    "cross-time information needs; never repair an incompatible evidence pair."
)

REFINE_SYSTEM = (
    "You refine evidence retrieval only when one precise missing historical endpoint can be "
    "named. Never change the current anchor or manufacture a relationship."
)

REFINE_SEARCH_TEMPLATE = """The first raw-session search did not produce an approvable plan.
Issue at most one genuinely different historical query, and only when the immutable current anchor
is already a valid later endpoint and the failure identifies a precise missing earlier endpoint.

Keep the same immutable current fact. Search names, entities, actions, states, categories, or
semantic refinements that could retrieve the needed raw earlier turn. Do not switch to a different
current clause. Evidence labels and protocol placeholders are not useful search content. If the
current anchor is unusable or the missing fact cannot be named precisely, abstain.

Allowed operators: plan_to_outcome, state_progression, explicit_same_event_update,
explicit_causal_chain, semantic_category_aggregation, explicit_entity_refinement,
semantic_relation.

PLANNER FAILURE: {failure}
PREVIOUS QUERY: {previous_query}

IMMUTABLE CURRENT ANCHOR AND FAILED HISTORICAL HITS:
{evidence}

For abstention return one JSON object with exactly two fields: decision set to abstain, and reason
set to a concrete diagnosis naming a person, entity, action, or state shown above.

For a refined query return exactly:
{{"decision":"search","target_operator":"one allowed operator",
"missing_endpoint":"precise historical fact needed",
"query":"literal person entity action state terms"}}

The query must differ materially from the previous query and be non-empty. Return one
JSON object; do not write a question or answer."""


def refinement_priority(status: str, plan: Optional[dict] = None) -> Optional[int]:
    """Route a semantic abstention to the model-driven refinement turn.

    Words in a free-form reason cannot reliably tell Python whether retrieval
    is repairable. The refinement model sees the immutable anchor and failed
    hits and can either issue a new query or abstain. Serialization/provenance
    failures still use same-evidence repair instead.
    """
    del plan
    if status == "abstained":
        return 0
    return None

LITERAL_PLAN_TEMPLATE = """Inspect one immutable current anchor and its ranked raw historical
search hits. Dense similarity is only retrieval; approve nothing unless the displayed literal
claims form one coherent, necessary two-source relation. Do not write a question.

SELECTED ATOMIC CURRENT FACT (immutable):
{selected_current_fact}

Other clauses in the current turn cannot replace the selected fact. Marked context labels are exact
preceding turns: they may resolve a reference but cannot donate an unstated claim.

Apply these general tests in order:
1. Endpoint validity. Each node must assert the literal value the final question would request.
   Plans, feelings, counts, locations, and category members are valid values when their modality is
   preserved. Questions and unsupported guesses fail.
2. Relation identity. The endpoints must support the proposed operator through a specific entity,
   bounded category, containment, or explicit relation. Subject equality and surface-word overlap
   are unnecessary. Topic, place, category, or verb overlap alone is insufficient. Do not erase a
   modifier that distinguishes one entity from another.
3. Operator. Exactly one relation is literally supported:
   - plan_to_outcome: explicit earlier plan/attempt/unfinished goal and actual later result;
     the result must realize that same planned action/goal, preserving any integral recipient,
     destination, object, or purpose; a different action involving the same object is not its
     outcome;
   - state_progression: different asserted states of the same identifiable entity or goal; a new
     location, reaction, related project, continued participation, or record is not itself a
     changed state; a future commitment or obligation is not an observed status;
   - explicit_same_event_update: later fact about the exact same unique event, proved by a
     bilateral identifier or an explicit reference back to it;
   - explicit_causal_chain: a clause explicitly names the other fact as its cause/reference;
   - semantic_category_aggregation: distinct values in one precise bounded answer category,
     without asserting that separate reports are one event, transition, or cause;
   - explicit_entity_refinement: broader/narrower identity or containment supported by explicit
     context or reliable semantics; surface-word overlap is unnecessary.
   - semantic_relation: another precise relation supported by the literal endpoints. Use this only
     instead of mislabeling it as change, identity, category membership, or cause.
4. Necessity. Removing either citation must make its requested value unknown. Reject paraphrases,
   arbitrary chronology, parallel facts without a precise bounded category, independent details,
   and prerequisites already entailed by a later result.
5. Fidelity. Copy minimal complete support clauses and the shortest contiguous substring that fills
   each slot. The question supplies subject, scope, and role. Preserve modality, negation, object
   identity, modifiers, quantities, recipients, purposes, determiners, and qualifiers needed for
   truth. Keep `a`, `an`, or `the` when part of a name/title, quantity/type, or grammar; never strip
   articles mechanically. There is no
   word-count cap. Never turn intent into outcome or assign a claim to the wrong subject.

A side may use multiple labels only for one contiguous context bundle needed to interpret its
answer-bearing reply. Otherwise use one label. Do not cite unused context.

CURRENT ANCHOR AND PROVENANCE:
{current}

RANKED HISTORICAL RAW HITS WITH CONTEXT:
{historical}

Valid current_evidence_ids: {valid_current_labels}
Valid historical_evidence_ids: {valid_historical_labels}

Allowed relation kinds: plan_to_outcome, state_progression, explicit_same_event_update,
explicit_causal_chain, semantic_category_aggregation, explicit_entity_refinement,
semantic_relation.

For rejection return one JSON object with exactly two fields: decision set to abstain, and reason
set to the specific failed test plus a person, entity, action, or state copied from the evidence.
A generic reason is unusable for retrieval refinement.

For approval return exactly:
{{"decision":"compose","current_evidence_ids":["E..."],
"historical_evidence_ids":["E..."],"relation_kind":"allowed value",
"historical_subject":"person or entity whose earlier fact is asserted",
"current_subject":"person or entity whose later fact is asserted",
"shared_scope":"write the concrete semantic category, entity, or relation",
"historical_support_quote":"verbatim minimal complete support",
"current_support_quote":"verbatim minimal complete support",
"historical_answer_component":"concise self-contained verbatim value",
"current_answer_component":"concise self-contained verbatim value"}}

An answer component must preserve whatever wording is necessary for its requested value to remain
true. Whether a short count, object, or locally interpreted phrase is sufficient depends on the
question and evidence and is checked semantically, not by a word-class rule.

Use only valid labels. Reason once, reserve room for the final JSON, and end with exactly one JSON
object."""


FORMAT_SYSTEM = (
    "You verbalize an approved literal evidence plan. Do not add, infer, "
    "merge, reinterpret, or correct any fact."
)

FORMAT_TEMPLATE = """Write one natural cross-time question from the approved literal plan.
The question must require every evidence endpoint without disclosing any private answer value.

Relation kind: {relation_kind}
Earlier subject: {historical_subject}
Later subject: {current_subject}
Shared scope: {shared_scope}
Earlier evidence time: {historical_time}
Later evidence time: {current_time}

PRIVATE ANSWER VALUES (validation only; never reveal or paraphrase them):
- Earlier value: {historical_component}
- Later value: {current_component}

Evidence endpoints: 2
Distinct answer values: {answer_value_arity}

EXACT EVIDENCE:
{evidence}

Identify the two answer slots only through their subjects, the bilateral shared scope, temporal
order, and the approved operator roles:
- plan_to_outcome: earlier goal/attempt and later outcome;
- state_progression: earlier state and later state/result;
- explicit_same_event_update: earlier fact and later new fact about that event;
- explicit_causal_chain: the two explicitly linked endpoints.
- semantic_category_aggregation: distinct values in one semantic category;
- explicit_entity_refinement: a broader and narrower identity or containment;
- semantic_relation: the specific approved relation and its two endpoint roles.

Use a natural empty-slot syntax for the selected role, such as "What was SUBJECT's earlier state
regarding SCOPE, and what later state did SUBJECT report?" Replace the placeholders, but never
copy a private value into the question. Keep every subject--predicate relation grammatical: a
person reports or experiences a state, while an activity or project has a state.

{answer_cardinality_instruction}
Do not copy, quote, paraphrase, synonymize,
hint at, enumerate, or parenthetically expose either private value. Do not replace operator roles
with semantic descriptions inferred from the values. Avoid arbitrary wrappers such as two things,
activities, events, aspects, experiences, mentions, or interactions.

Bind the slots tightly enough that another fact about the same broad scope cannot also answer the
question. The displayed evidence times are recording timestamps, not event times. Never say that an
underlying event occurred "on" a recording timestamp. Prefer earlier/later operator roles and a
uniquely named event/project/object. If a timestamp is essential to distinguish two reports,
explicitly attach it to the report rather than the event; never ask the answerer to return it.

Use only relationships asserted by the approved plan. Do not invent cause, influence, change,
identity, purpose, location, time, or coreference. Keep modifiers with the source that states them.
When subjects differ, name both explicitly. Do not add a third answer slot or ask when unless a
private value is itself a time. Do not mention evidence, labels, turns, sessions, retrieval,
conversation, or private values.

Return exactly {{"question":"..."}} and no other fields."""


LITERAL_RELATION_KINDS = {
    "plan_to_outcome",
    "state_progression",
    "explicit_same_event_update",
    "explicit_causal_chain",
    "semantic_category_aggregation",
    "explicit_entity_refinement",
    "semantic_relation",
}


def relation_kinds_compatible(left: str, right: str) -> bool:
    """Compare relation labels under the open-ontology fallback.

    ``semantic_relation`` is the declared superclass for a precise relation
    outside (or more cautiously described than) the named operators. Treating
    it as compatible with a linked specific label avoids making taxonomy
    wording a hard rejection while still rejecting two conflicting specific
    operators and every ``none`` verdict.
    """
    values = {str(left or ""), str(right or "")}
    return bool(
        values <= LITERAL_RELATION_KINDS
        and (left == right or "semantic_relation" in values)
    )

PLAN_SERIALIZATION_FAILURES = {
    "invalid_abstention_schema",
    "invalid_plan_json",
    "invalid_plan_labels",
    "invalid_plan_schema",
    "invalid_plan_text",
}

_ROUTING_ENDPOINT_ONLY_RE = re.compile(
    r"^\s*(?:the\s+)?(?:(?:specific|missing|earlier|prior)\s+)*"
    r"(?:state|event|fact|endpoint)\s*$",
    re.I,
)


def _routing_endpoint_is_placeholder(value: str) -> bool:
    """Reject only a routing label with no concrete evidence concept.

    A bare routing phrase such as ``the earlier state`` is empty, while the
    same phrase followed by a concrete entity can name a legitimate dense
    retrieval target. Reject only the former.
    """
    return bool(_ROUTING_ENDPOINT_ONLY_RE.fullmatch(str(value or "")))


def _contains_protocol_reference(value: str) -> bool:
    """Detect an actual wire-protocol citation, not a bare real-world name.

    Strings such as ``E3`` and ``N1`` can be legitimate product, road, model,
    or entity names. Only bracketed labels or labels explicitly introduced as
    evidence/node metadata are mechanically recognizable as protocol leakage.
    """
    return bool(re.search(
        r"\[(?:C|E|N)\d+\]|"
        r"\b(?:evidence|excerpt|label|node|turn)\s+(?:C|E|N)\d+\b",
        str(value or ""), re.I,
    ))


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
    return [
        {"role": "system", "content": SEARCH_SYSTEM},
        {"role": "user", "content": user},
    ]


def search_serialization_repair_prompt(current: list[dict]) -> list[dict]:
    """Retry only the bounded JSON decision after a reasoning trace overflow."""
    messages = search_prompt(current)
    messages[-1]["content"] += (
        "\n\nSERIALIZATION RECOVERY: The previous reasoning pass exhausted its "
        "completion budget before producing parseable JSON. Do not analyze aloud or "
        "restate the instructions. Return the final JSON object immediately. It is "
        "valid to return {\"searches\":[]} when no anchor qualifies."
    )
    return messages


SEARCH_CONTRACT_FAILURES = {
    "current_fact_not_extractive",
    "invalid_search_content",
    "invalid_search_json",
    "invalid_search_schema",
}


def search_contract_repair_prompt(
    current: list[dict], *, failure: str,
) -> list[dict]:
    """Correct one search contract failure from the unchanged raw session."""
    messages = search_prompt(current)
    guidance = {
        "current_fact_not_extractive": (
            "Copy current_fact byte-for-byte as one complete clause from its cited turn."
        ),
        "invalid_search_content": (
            "Use valid C-labels and a nonempty concrete semantic query. A one-token proper "
            "entity is valid when it is the most discriminative search target."
        ),
        "invalid_search_schema": "Return only the exact searches JSON schema.",
        "invalid_search_json": "Return one parseable JSON object immediately.",
    }.get(str(failure), "Return a contract-valid search decision.")
    messages[-1]["content"] += (
        f"\n\nCONTRACT REPAIR: The previous search failed `{failure}`. {guidance} "
        "Do not reconstruct or defend the previous output. Re-extract once from the "
        "unchanged session and return exactly one JSON object; {\"searches\":[]} is valid."
    )
    return messages


def parse_search_plan(raw: str, current: list[dict]) -> tuple[str, list[dict]]:
    try:
        obj = json.loads(_strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_search_json", []
    if not isinstance(obj, dict) or set(obj) != {"searches"}:
        return "invalid_search_schema", []
    searches = obj.get("searches")
    if not isinstance(searches, list):
        return "invalid_search_schema", []
    _, labels = render_current_for_search(current)
    current_by_id = {str(span["span_id"]): span for span in current}
    cleaned = []
    first_invalid_status = None
    for item in searches:
        required = {"current_evidence_ids", "current_fact", "query"}
        optional = {"target_operator", "missing_endpoint"}
        if (
            not isinstance(item, dict)
            or not required <= set(item)
            or not set(item) <= required | optional
            or bool(set(item) & optional) != (optional <= set(item))
        ):
            first_invalid_status = first_invalid_status or "invalid_search_schema"
            continue
        cited = item.get("current_evidence_ids")
        fact = item.get("current_fact")
        query = item.get("query")
        if (
            not isinstance(cited, list) or not cited
            or any(not isinstance(label, str) for label in cited)
            or not set(cited) <= set(labels)
            or not isinstance(fact, str) or not fact.strip()
            or not isinstance(query, str)
            or not re.search(r"[\w]", query, re.UNICODE)
        ):
            first_invalid_status = first_invalid_status or "invalid_search_content"
            continue
        cited_text = " ".join(
            str(current_by_id[labels[label]].get("text", ""))
            for label in cited
        )
        if not extractive_phrase_occurs(fact, cited_text):
            first_invalid_status = first_invalid_status or "current_fact_not_extractive"
            continue
        query = " ".join(query.split())
        if not query:
            first_invalid_status = first_invalid_status or "invalid_search_content"
            continue
        # Do not require token overlap between the literal anchor and a dense
        # query.  A valid semantic query may move from an instance to its
        # category (``football`` -> ``sports``), from a country to a city, or
        # use an ordinary paraphrase.  Anchor fidelity is a semantic judgment
        # for the evidence planner and hidden verifier, not a lexical contract.
        cleaned_item = {
            "current_evidence_ids": list(cited),
            "current_span_ids": [labels[label] for label in cited],
            "current_fact": fact.strip(),
            "query": query.strip(),
        }
        if optional <= set(item):
            target_operator = item.get("target_operator")
            missing_endpoint = item.get("missing_endpoint")
            invalid_endpoint = bool(
                isinstance(missing_endpoint, str)
                and _routing_endpoint_is_placeholder(missing_endpoint)
            )
            if (
                target_operator not in LITERAL_RELATION_KINDS
                or not isinstance(missing_endpoint, str)
                or not re.search(r"[\w]", missing_endpoint, re.UNICODE)
                or invalid_endpoint
            ):
                first_invalid_status = first_invalid_status or "invalid_search_content"
                continue
            # Operator and endpoint are retrieval hypotheses only. Do not
            # duplicate the model's semantic endpoint judgment with a growing
            # Python verb list; the evidence planner and the independent
            # question-hidden composition gate evaluate it after retrieval.
            cleaned_item.update({
                "target_operator": target_operator,
                "missing_endpoint": missing_endpoint.strip(),
            })
        cleaned.append(cleaned_item)
    if cleaned:
        return "search_planned", cleaned
    return first_invalid_status or "no_searches", []


def _preceding_raw_context(
    historical: list[dict], index: int, *, limit: int,
) -> list[dict]:
    """Return a bounded, same-session antecedent window for one raw turn."""
    if limit <= 0 or index <= 0:
        return []
    session_id = str(historical[index].get("session_id", ""))
    context = []
    cursor = index - 1
    while cursor >= 0 and len(context) < limit:
        span = historical[cursor]
        if str(span.get("session_id", "")) != session_id:
            break
        context.append(span)
        cursor -= 1
    context.reverse()
    return context


def contextualized_historical_hits(hits: list[dict]) -> list[dict]:
    """Flatten exact retrieval antecedents and targets without synthetic facts."""
    expanded, by_id = [], {}
    for hit in hits:
        target_id = str(hit.get("span_id", ""))
        for context in hit.get("retrieval_context_spans", []):
            span = dict(context)
            span_id = str(span.get("span_id", ""))
            if not span_id:
                continue
            if span_id not in by_id:
                span["retrieval_context_for"] = [target_id]
                by_id[span_id] = span
                expanded.append(span)
            else:
                targets = by_id[span_id].setdefault(
                    "retrieval_context_for", []
                )
                if not isinstance(targets, list):
                    targets = [str(targets)]
                    by_id[span_id]["retrieval_context_for"] = targets
                if target_id not in targets:
                    targets.append(target_id)
        span = {
            key: value for key, value in hit.items()
            if key != "retrieval_context_spans"
        }
        if target_id:
            # A raw turn may first appear as the antecedent of one hit and then
            # as a dense target in its own right. Preserve that distinction so
            # the plan contract can require every context bundle to include an
            # actual retrieved target instead of citing a convenient preceding
            # turn by itself.
            if target_id in by_id:
                by_id[target_id].update(span)
                by_id[target_id]["retrieval_target"] = True
            else:
                span["retrieval_target"] = True
                by_id[target_id] = span
                expanded.append(span)
    return expanded


def contextualized_current_anchors(
    current: list[dict], selected_span_ids: list[str], selected_fact: str,
    *, context_turns: int = 2,
) -> list[dict]:
    """Return selected current anchors with exact local antecedent turns.

    Current replies can be just as coreferential as historical retrieval hits
    (for example, "Here it is").  Earlier code contextualized only history,
    leaving the planner unable to prove what a current reply referred to.
    Context remains separate raw provenance and is explicitly marked; it is
    never merged into a synthetic fact.
    """
    wanted = {str(span_id) for span_id in selected_span_ids}
    expanded, by_id = [], {}
    for index, raw_span in enumerate(current):
        target_id = str(raw_span.get("span_id", ""))
        if target_id not in wanted:
            continue
        for context in _preceding_raw_context(
            current, index, limit=context_turns,
        ):
            span = dict(context)
            span_id = str(span.get("span_id", ""))
            if not span_id:
                continue
            if span_id not in by_id:
                span["current_context_for"] = [target_id]
                by_id[span_id] = span
                expanded.append(span)
            else:
                targets = by_id[span_id].setdefault("current_context_for", [])
                if target_id not in targets:
                    targets.append(target_id)
        anchor = dict(raw_span)
        anchor["selected_anchor_fact"] = selected_fact
        if target_id:
            if target_id in by_id:
                by_id[target_id].update(anchor)
            else:
                by_id[target_id] = anchor
                expanded.append(anchor)
    return expanded


class RawSessionDenseRetriever:
    """Cached dense retrieval over immutable exact raw turns.

    This index is intentionally independent of both writer memory and the
    deployed memory server.  It never uses a lexical/BM25 fallback: failure to
    configure the encoder is an error rather than a silent backend change.
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self, model_path: str, device: str = "cpu", context_turns: int = 2,
    ):
        if not str(model_path or "").strip():
            raise ValueError("raw-session dense retrieval needs an embedding model")
        if context_turns < 0:
            raise ValueError("raw-session retrieval context cannot be negative")
        self.model_path = str(model_path)
        self.device = str(device)
        self.context_turns = int(context_turns)
        self.encoder = DenseEncoder(self.model_path, self.device)
        # A raw turn plus its exact antecedent window can exceed a small
        # encoder's positional limit.  Cache every lossless document chunk,
        # rather than forcing one truncated vector or failing the audit.
        self._cache: dict[str, list[list[float]]] = {}
        self._lock = threading.Lock()

    def _encode_cached(self, texts: list[str]) -> list[list[list[float]]]:
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        for start in range(0, len(missing), 128):
            chunk = missing[start : start + 128]
            encoded_groups = self.encoder.encode_documents(chunk)
            for text, embeddings in zip(chunk, encoded_groups):
                self._cache[text] = [
                    list(map(float, embedding)) for embedding in embeddings
                ]
        return [self._cache[text] for text in texts]

    def search(
        self, historical: list[dict], queries: list[str], *, topk: int,
    ) -> list[list[dict]]:
        if not historical or not queries:
            return [[] for _ in queries]
        texts = [str(span.get("text", "")) for span in historical]
        contexts = [
            _preceding_raw_context(
                historical, index, limit=self.context_turns,
            )
            for index in range(len(historical))
        ]
        retrieval_documents = [
            "\n".join(
                [str(span.get("text", "")) for span in contexts[index]]
                + [texts[index]]
            )
            for index in range(len(historical))
        ]
        with self._lock:
            exact_documents = self._encode_cached(texts)
            context_documents = self._encode_cached(retrieval_documents)
            query_texts = [f"{self.QUERY_PREFIX}{query}" for query in queries]
            encoded_queries = self.encoder.encode(query_texts)
            query_vectors = (
                encoded_queries.tolist()
                if hasattr(encoded_queries, "tolist") else list(encoded_queries)
            )
        results = []
        for query_vector in query_vectors:
            def document_score(chunks: list[list[float]]) -> float:
                # Max-passage similarity lets the query select the relevant
                # exact region while all raw tokens remain represented.
                return max(
                    float(sum(left * right for left, right in zip(
                        query_vector, embedding,
                    )))
                    for embedding in chunks
                )

            exact_scores = [document_score(chunks) for chunks in exact_documents]
            context_scores = [document_score(chunks) for chunks in context_documents]
            # Avoid a lexical pronoun/deixis classifier. Every turn receives a
            # soft contextual score, but the exact target must contribute half
            # of the combined score. This can recover semantically dependent
            # replies without allowing an unrelated next turn to inherit the
            # entire relevance of its antecedent.
            scores = [
                max(exact, 0.5 * exact + 0.5 * context)
                for exact, context in zip(exact_scores, context_scores)
            ]
            ranked = sorted(
                range(len(historical)), key=lambda index: scores[index], reverse=True
            )[:topk]
            results.append([
                {
                    "document": {
                        "id": str(historical[index]["span_id"]),
                        "fact": texts[index],
                        "context_span_ids": [
                            str(span["span_id"]) for span in contexts[index]
                        ],
                    },
                    "score": scores[index],
                    "exact_score": exact_scores[index],
                    "context_score": context_scores[index],
                    "backend": "dense",
                }
                for index in ranked
            ])
        return results


_RAW_SESSION_DENSE_RETRIEVER: Optional[RawSessionDenseRetriever] = None


def configure_raw_session_dense_retriever(
    model_path: str, device: str = "cpu", context_turns: int = 2,
) -> RawSessionDenseRetriever:
    """Configure the process-wide raw-turn encoder exactly once per model."""
    global _RAW_SESSION_DENSE_RETRIEVER
    wanted = (str(model_path), str(device), int(context_turns))
    current = _RAW_SESSION_DENSE_RETRIEVER
    if current is None or (
        current.model_path, current.device, current.context_turns
    ) != wanted:
        _RAW_SESSION_DENSE_RETRIEVER = RawSessionDenseRetriever(*wanted)
    return _RAW_SESSION_DENSE_RETRIEVER


def search_raw_turns(
    historical: list[dict], queries: list[str], *, topk: int, limit: int,
    retriever: Optional[RawSessionDenseRetriever] = None,
) -> tuple[list[dict], list[list[dict]]]:
    """Dense-search immutable exact turns and rank-interleave query results."""
    if not historical or not queries:
        return [], [[] for _ in queries]
    active = retriever or _RAW_SESSION_DENSE_RETRIEVER
    if active is None:
        raise RuntimeError(
            "raw-session dense retriever is not configured; refusing BM25 fallback"
        )
    results = active.search(historical, queries, topk=topk)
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
            selected_span = dict(by_id[span_id])
            context_ids = hits[rank]["document"].get("context_span_ids", [])
            selected_span["retrieval_context_spans"] = [
                dict(by_id[context_id]) for context_id in context_ids
                if context_id in by_id and context_id != span_id
            ]
            selected.append(selected_span)
            if len(selected) >= limit:
                return selected, results
    return selected, results


def dense_retrieval_queries(search: dict) -> list[str]:
    """Return complementary dense formulations for one immutable anchor.

    A single generated query is a brittle retrieval bottleneck. The literal
    current fact and the explicitly requested missing endpoint are already
    audited parts of the search plan, so encode all three views and
    rank-interleave their dense results. This remains semantic dense retrieval;
    it neither adds lexical/BM25 scoring nor invents domain-specific aliases.
    """
    queries, seen = [], set()
    for field in ("query", "missing_endpoint", "current_fact"):
        value = " ".join(str(search.get(field, "")).split())
        normalized = value.casefold()
        if not value or normalized in seen:
            continue
        seen.add(normalized)
        queries.append(value)
    return queries


def raw_session_pairs(
    current: list[dict], historical: list[dict], searches: list[dict], *,
    searches_per_window: int = 2, hits_per_search: int = 3,
    retriever: Optional[RawSessionDenseRetriever] = None,
) -> list[dict]:
    """Preserve one selected current anchor and one exact hit per pair."""
    pairs, seen = [], set()
    for search_index, search in enumerate(searches[:searches_per_window]):
        retrieval_queries = dense_retrieval_queries(search)
        hits, _ = search_raw_turns(
            historical, retrieval_queries, topk=hits_per_search,
            limit=hits_per_search, retriever=retriever,
        )
        anchors = contextualized_current_anchors(
            current, search["current_span_ids"], search["current_fact"]
        )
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
                "retrieval_queries": retrieval_queries,
                "spans": anchors + contextualized_historical_hits([hit]),
            })
    return pairs


def raw_session_candidate_sets(
    current: list[dict], historical: list[dict], searches: list[dict], *,
    searches_per_window: int = 2, hits_per_search: int = 3,
    retriever: Optional[RawSessionDenseRetriever] = None,
) -> list[dict]:
    """Return one anchor plus its complete ranked hit set per planned search.

    ``raw_session_pairs`` is retained for exact replay of earlier artifacts.
    Production uses this grouped form so retrieval does not make a random
    current--historical pairing decision and the semantic planner cannot gain
    several independent opportunities to rationalize weak topically similar
    hits.  The planner sees every retrieved alternative, selects evidence IDs
    itself, and may abstain when none has a literal relationship.
    """
    candidate_sets, seen = [], set()
    for search_index, search in enumerate(searches[:searches_per_window]):
        retrieval_queries = dense_retrieval_queries(search)
        hits, raw_results = search_raw_turns(
            historical, retrieval_queries, topk=hits_per_search,
            limit=hits_per_search, retriever=retriever,
        )
        anchors = contextualized_current_anchors(
            current, search["current_span_ids"], search["current_fact"]
        )
        hit_ids = tuple(str(hit["span_id"]) for hit in hits)
        key = (tuple(search["current_span_ids"]), hit_ids)
        if not anchors or not hits or key in seen:
            continue
        seen.add(key)
        candidate_sets.append({
            "pair_id": f"raw-set::{search_index}::{'-'.join(hit_ids)}",
            "search_index": search_index,
            "search_rank": None,
            "search": dict(search),
            "retrieval_queries": retrieval_queries,
            "search_hit_count": len(hits),
            "search_hit_span_ids": list(hit_ids),
            "search_results": raw_results[0] if raw_results else [],
            "search_result_groups": raw_results,
            "spans": anchors + contextualized_historical_hits(hits),
        })
    return candidate_sets


def render_pair(spans: list[dict]) -> tuple[str, str, str, dict[str, str]]:
    labels = evidence_labels(spans)
    by_id = {span_id: label for label, span_id in labels.items()}

    def context_note(span: dict) -> str:
        notes = []
        for marker in ("current_context_for", "retrieval_context_for"):
            targets = span.get(marker, [])
            if not isinstance(targets, list):
                targets = [targets]
            # The planner's output contract uses E-labels, so provenance links
            # must use that same namespace. Rendering opaque raw span IDs here
            # made it impossible for the model to know which allowed label was
            # the target of a context turn.
            rendered = ",".join(
                by_id.get(str(target), str(target))
                for target in targets if str(target)
            )
            if rendered:
                notes.append(f"{marker}={rendered}")
        return " | " + " | ".join(notes) if notes else ""

    def render(source: str) -> str:
        return "\n".join(
            f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}"
            f"{context_note(span)}] "
            f"{span.get('text', '')}"
            for span in spans if span.get("source_kind") == source
        )

    current = render("current")
    historical = render("historical")
    return current, historical, f"{current}\n{historical}", labels


def composition_endpoint_spans(plan: dict, spans: list[dict]) -> list[dict]:
    """Project a plan to its two exact, provenance-bearing support clauses.

    Whole conversational turns contain neighbouring claims.  If a composition
    verifier sees all of them, it can accidentally validate a convenient pair
    different from the answer-bearing endpoints selected by the planner.  The
    plan parser has already required each support quote to be verbatim and
    owned by its cited raw span.  Preserve only those quotes for the relation
    audit while retaining their source chronology.

    This function performs no semantic classification.  It contains no entity,
    verb, modality, relation, or dataset-specific rule; the model still decides
    whether the two exact clauses compose.
    """
    by_id = {str(span.get("span_id", "")): span for span in spans}
    label_to_id = evidence_labels(spans)
    projected = []
    for source_kind in ("historical", "current"):
        submitted_ids = [
            str(value)
            for value in plan.get(f"{source_kind}_evidence_ids", [])
        ]
        plan_selected_ids = [
            str(span.get("span_id", ""))
            for span in plan.get("selected_spans", [])
            if span.get("source_kind") == source_kind
            and str(span.get("span_id", ""))
        ]
        evidence_ids = plan_selected_ids or [
            label_to_id.get(value, value) for value in submitted_ids
        ]
        selected = [by_id[value] for value in evidence_ids if value in by_id]
        quote = str(plan.get(f"{source_kind}_support_quote", "")).strip()
        if not quote or not selected:
            raise ValueError(
                f"composition endpoint missing {source_kind} quote/provenance"
            )
        timestamps = list(dict.fromkeys(
            str(span.get("timestamp", "unknown")) for span in selected
        ))
        projected.append({
            "span_id": "composition::" + source_kind + "::" + "+".join(
                evidence_ids
            ),
            "timestamp": " / ".join(timestamps),
            "text": quote,
            "source_kind": source_kind,
            "source_span_ids": evidence_ids,
        })
    return projected


def plan_prompt(
    spans: list[dict], *, search_intent: Optional[dict] = None,
) -> list[dict]:
    # Retrieval intent is deliberately not shown to the semantic planner.
    # Even after hiding the searcher's proposed operator, its natural-language
    # "missing endpoint" anchored repairs to that operator (for example a
    # failed attempt followed by a successful retake was forced into
    # plan_to_outcome). The raw evidence is sufficient and is the only valid
    # source for independent relation classification. Keep the parameter for
    # caller/API compatibility and audit metadata.
    del search_intent
    current, historical, _all, labels = render_pair(spans)
    source_by_span_id = {
        str(span["span_id"]): str(span.get("source_kind", ""))
        for span in spans
    }
    valid_current_labels = ", ".join(
        label for label, span_id in labels.items()
        if source_by_span_id[span_id] == "current"
    )
    valid_historical_labels = ", ".join(
        label for label, span_id in labels.items()
        if source_by_span_id[span_id] == "historical"
    )
    selected_current_facts = list(dict.fromkeys(
        str(span.get("selected_anchor_fact", "")).strip()
        for span in spans
        if span.get("source_kind") == "current"
        and str(span.get("selected_anchor_fact", "")).strip()
    ))
    selected_current_fact = (
        "\n".join(f"- {fact}" for fact in selected_current_facts)
        if selected_current_facts else "- Use the minimal asserted fact in the current quote."
    )
    return [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": LITERAL_PLAN_TEMPLATE.format(
            current=current,
            historical=historical,
            valid_current_labels=valid_current_labels,
            valid_historical_labels=valid_historical_labels,
            selected_current_fact=selected_current_fact,
        )},
    ]


def plan_serialization_repair_prompt(spans: list[dict]) -> list[dict]:
    """Retry a malformed plan without replaying its long reasoning trace."""
    messages = plan_prompt(spans)
    messages[-1]["content"] += (
        "\n\nSERIALIZATION RECOVERY: The previous response was truncated or malformed "
        "and is deliberately withheld. Re-evaluate the displayed evidence, do not "
        "reason aloud, and immediately return exactly one approval or abstention JSON "
        "object in the schema above."
    )
    return messages


def plan_repair_guidance(failure: str) -> str:
    """Map a general provenance/serialization invariant to one repair action.

    These instructions depend only on the failed contract, never on benchmark
    entities, verbs, question templates, or hand-authored data cases.
    """
    failure_text = str(failure or "invalid_plan")
    if "component_not_extractive" in failure_text:
        return (
            "Copy one contiguous answer substring exactly from its support clause; "
            "trim only at the ends and never delete or reorder middle words."
        )
    if "support_quote_not_verbatim" in failure_text:
        return (
            "Copy one support clause that occurs verbatim in its cited raw turn; "
            "choose another citation or abstain if none exists."
        )
    if "ignores_selected_anchor" in failure_text:
        return (
            "Use the immutable selected current anchor, not a neighbouring clause "
            "from the same current turn."
        )
    if "context_bundle" in failure_text:
        return (
            "Use a self-contained value, or cite the displayed E-labelled antecedent "
            "and its E-labelled target together inside the same semantic node."
        )
    if "shared_scope" in failure_text:
        return (
            "Use a non-placeholder semantic category, entity, or relation supported "
            "by both endpoints. Identical surface words are not required."
        )
    if "composition_relation_not_independently_recovered" in failure_text:
        return (
            "Select endpoints whose proposed operator is directly recoverable from "
            "their exact clauses, or abstain."
        )
    return "Return the exact minimal schema with verbatim, provenance-grounded fields."


def plan_repair_prompt(
    spans: list[dict], *, failure: str, previous_raw: str, attempt: int = 1,
) -> list[dict]:
    """Repair one contract-invalid plan without changing its evidence view."""
    _current, _historical, evidence, labels = render_pair(spans)
    source_by_span_id = {
        str(span["span_id"]): str(span.get("source_kind", ""))
        for span in spans
    }
    valid_current_labels = ", ".join(
        label for label, span_id in labels.items()
        if source_by_span_id[span_id] == "current"
    )
    valid_historical_labels = ", ".join(
        label for label, span_id in labels.items()
        if source_by_span_id[span_id] == "historical"
    )
    selected_current_facts = list(dict.fromkeys(
        str(span.get("selected_anchor_fact", "")).strip()
        for span in spans
        if span.get("source_kind") == "current"
        and str(span.get("selected_anchor_fact", "")).strip()
    ))
    immutable_anchor = (
        "\n".join(f"- {fact}" for fact in selected_current_facts)
        if selected_current_facts
        else "- Use only the minimal asserted fact in the current evidence."
    )
    previous = _strip_leading_think(previous_raw)
    if len(previous) > 3000:
        previous = previous[-3000:]
    failure_text = str(failure or "invalid_plan")
    if "component_not_extractive" in failure_text:
        guidance = (
            "Copy one contiguous answer substring exactly from its support clause; "
            "do not delete or reorder words from the middle."
        )
    elif "support_quote_not_verbatim" in failure_text:
        guidance = (
            "The submitted support quote was already checked and does not occur "
            "byte-for-byte in its cited raw turn. Do not repeat or defend it. Copy "
            "one actually occurring complete clause, choose another hit, or abstain."
        )
    elif "ignores_selected_anchor" in failure_text:
        guidance = (
            "The current support switched to a different proposition from the same raw turn. "
            "Copy the immutable selected current anchor below (or a complete clause containing "
            "that exact anchor); every neighboring current-turn clause is a distractor."
        )
    elif "context_bundle" in failure_text:
        guidance = (
            "The answer value contains a pronoun or deictic phrase without its "
            "referent. Copy a self-contained value, or cite the marked contiguous "
            "context bundle and copy the complete locally coreferential excerpt."
        )
    elif "shared_scope" in failure_text:
        guidance = (
            "Use a non-placeholder semantic category, entity, or relation supported "
            "by both endpoints. It need not repeat the same words on both sides."
        )
    elif "composition_relation_not_independently_recovered" in failure_text:
        guidance = (
            "An evidence-only audit could not recover the proposed operator from the "
            "two exact support clauses. Do not relabel or broaden those clauses using "
            "neighbouring text. Select a different literal endpoint pair from this same "
            "evidence view whose operator is directly supported, or abstain."
        )
    else:
        guidance = "Return the exact minimal schema and verbatim evidence fields."
    if int(attempt) >= 2:
        previous_section = (
            "PREVIOUS FINAL OBJECT:\n"
            "Withheld on this second repair pass because the first repair remained invalid. "
            "Re-extract independently from the raw evidence; do not reconstruct or defend "
            "the prior wording."
        )
    else:
        previous_section = f"PREVIOUS FINAL OBJECT:\n{previous}"
    user = f"""Repair ONE semantic-plan JSON against the unchanged raw evidence below.

VALIDATOR FAILURE: {failure_text}
REQUIRED REPAIR: {guidance}

Do not repeat the unchanged invalid object. Keep this exact current anchor and ranked historical
hit set, and do not issue a new search, invent evidence, or write a question. You may select a
different historical hit from this same ranked set. If no valid repair
exists, abstain.

RAW EVIDENCE:
{evidence}

IMMUTABLE SELECTED CURRENT ANCHOR:
{immutable_anchor}

Valid current_evidence_ids: {valid_current_labels}
Valid historical_evidence_ids: {valid_historical_labels}

{previous_section}

Allowed operators: plan_to_outcome, state_progression, explicit_same_event_update,
explicit_causal_chain, semantic_category_aggregation, explicit_entity_refinement,
semantic_relation.

For abstention return one JSON object with exactly two fields: decision set to abstain, and reason
set to a concrete unrecoverable defect naming a person, entity, action, or state in RAW EVIDENCE.

For a repaired plan return exactly:
{{"decision":"compose","current_evidence_ids":["E..."],
"historical_evidence_ids":["E..."],"relation_kind":"allowed operator",
"historical_subject":"person or entity whose earlier fact is asserted",
"current_subject":"person or entity whose later fact is asserted",
"shared_scope":"concrete semantic category, entity, or relation",
"historical_support_quote":"verbatim complete clause or locally coreferential two-sentence excerpt",
"current_support_quote":"verbatim complete clause or locally coreferential two-sentence excerpt",
"historical_answer_component":"shortest complete contiguous verbatim value",
"current_answer_component":"shortest complete contiguous verbatim value"}}

Each component preserves exactly the wording needed for the requested value. A one-word entity,
count, duration, category member, or state is valid when the question supplies its subject and
predicate. Preserve modality, negation, identity-changing modifiers, quantities, recipients,
purposes, determiners, and qualifiers; there is no character or word-count cap. Never mechanically
drop `a`, `an`, or `the` when it belongs to a title/name, expresses quantity/type, or is needed for
grammatical fidelity. The shared scope need not repeat
surface words from both excerpts, but the semantic relation must be supported by both.

Use multiple labels on either side only for one contiguous marked context bundle whose final reply
requires its displayed antecedent; then copy the whole exchange as support. Do not add unused
context labels to an otherwise self-contained support quote.

Reason once without repeating or reconsidering the same repair. Reserve enough completion budget
for the final object and return only one corrected JSON object."""
    return [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": user},
    ]


def refine_search_prompt(
    spans: list[dict], *, previous_query: str, failure: str,
) -> list[dict]:
    _current, _historical, evidence, _labels = render_pair(spans)
    user = REFINE_SEARCH_TEMPLATE.format(
        failure=str(failure or "planner_abstained"),
        previous_query=str(previous_query or "(missing)"),
        evidence=evidence,
    )
    return [
        {"role": "system", "content": REFINE_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_refined_search(raw: str, *, previous_query: str) -> tuple[str, dict]:
    try:
        obj = json.loads(_strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_refine_json", {}
    if not isinstance(obj, dict):
        return "invalid_refine_schema", {}
    if obj.get("decision") == "abstain":
        if (
            set(obj) == {"decision", "reason"}
            and isinstance(obj.get("reason"), str)
            and obj["reason"].strip()
        ):
            return "refine_abstained", obj
        return "invalid_refine_schema", {}
    if set(obj) != {"decision", "target_operator", "missing_endpoint", "query"}:
        return "invalid_refine_schema", {}
    if obj.get("decision") != "search" or obj.get("target_operator") not in LITERAL_RELATION_KINDS:
        return "invalid_refine_content", {}
    query = obj.get("query")
    endpoint = obj.get("missing_endpoint")
    if (
        not isinstance(query, str) or not re.search(r"[\w]", query, re.UNICODE)
        or not isinstance(endpoint, str)
        or not re.search(r"[\w]", endpoint, re.UNICODE)
        or _contains_protocol_reference(f"{query} {endpoint}")
    ):
        return "invalid_refine_content", {}
    copied_placeholder = _routing_endpoint_is_placeholder(endpoint)
    routing_metadata_in_query = re.search(
        r"\b(?:specific|missing)\s+(?:earlier\s+)?endpoint\b",
        query,
        re.I,
    )
    if copied_placeholder or routing_metadata_in_query:
        return "invalid_refine_content", {}
    if _normalized_text(query) == _normalized_text(previous_query):
        return "repeated_refine_query", {}
    return "refine_search_planned", {
        "target_operator": obj["target_operator"],
        "missing_endpoint": endpoint.strip(),
        "query": query.strip(),
    }


def _normalized_text(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def extractive_phrase_occurs(phrase: str, text: str) -> bool:
    """Whether ``phrase`` occurs as a complete whitespace-normalized span.

    Extractive provenance is character based, but an arbitrary stem inside a
    longer word is not an answer span (``art`` in ``artistic``).  Word-edge
    lookarounds keep punctuation-bearing values such as ``C++`` and hyphenated
    titles legal.  This does not remove articles, stem words, or decide semantic
    equivalence; it only checks the exact model-selected source span.
    """
    normalized_phrase = _normalized_text(phrase)
    normalized_text = _normalized_text(text)
    return bool(
        normalized_phrase
        and re.search(
            rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)",
            normalized_text,
        )
    )


def _span_utterance(span: dict) -> str:
    raw = str(span.get("text", ""))
    _speaker, separator, utterance = raw.partition(":")
    return utterance.strip() if separator else raw.strip()


def _quote_sources(quote: str, spans: list[dict], source_kind: str) -> list[dict]:
    needle = _normalized_text(quote)
    if not needle:
        return []
    direct = [
        span for span in spans
        if span.get("source_kind") == source_kind
        and needle in _normalized_text(span.get("text", ""))
    ]
    if direct:
        return direct
    # A conversational answer can be locally meaningful only with its exact
    # preceding question/antecedent.  Match at most the bounded context window
    # exposed by dense retrieval; never concatenate turns from different raw
    # sessions or manufacture a synthetic evidence sentence.
    source_spans = [
        span for span in spans if span.get("source_kind") == source_kind
    ]
    for width in range(2, len(source_spans) + 1):
        for start in range(0, len(source_spans) - width + 1):
            bundle = source_spans[start : start + width]
            if len({str(span.get("session_id", "")) for span in bundle}) != 1:
                continue
            joined = _normalized_text(" ".join(
                _span_utterance(span) for span in bundle
            ))
            if needle in joined:
                return bundle
    return []


def _valid_context_bundle(
    selected: list[dict], marker: str, *, target_marker: str,
) -> bool:
    """Require one target plus only its bounded exact antecedent turns."""
    def context_targets(span: dict) -> set[str]:
        values = span.get(marker, [])
        if not isinstance(values, list):
            values = [values]
        return {str(value) for value in values if str(value)}

    def is_target(span: dict) -> bool:
        # Older/manual exact spans have no context marker and are targets by
        # construction. A marked antecedent is a target only when retrieval or
        # current-anchor selection explicitly marked it as one as well.
        return bool(span.get(target_marker)) or not context_targets(span)

    if len(selected) == 1:
        return is_target(selected[0])
    if len(selected) < 2:
        return False
    if len({str(span.get("session_id", "")) for span in selected}) != 1:
        return False
    target_ids = {
        str(span.get("span_id", "")) for span in selected if is_target(span)
    }
    if not target_ids:
        return False

    # Overlapping dense hits can make one exact raw turn both a target and the
    # antecedent of a later target. Accept a bundle only if there exists one
    # selected target for which every other selected span explicitly declares
    # itself as context; unrelated multi-label citations still fail closed.
    return any(
        all(
            span_id == target_id or target_id in context_targets(span)
            for span_id, span in (
                (str(item.get("span_id", "")), item) for item in selected
            )
        )
        for target_id in target_ids
    )


def _valid_historical_context_bundle(selected: list[dict]) -> bool:
    return _valid_context_bundle(
        selected, "retrieval_context_for", target_marker="retrieval_target",
    )


def _valid_current_context_bundle(selected: list[dict]) -> bool:
    return _valid_context_bundle(
        selected, "current_context_for", target_marker="selected_anchor_fact",
    )


def literal_coherence_contract_violation(obj: dict) -> Optional[str]:
    """Check only surface-form invariants of a proposed evidence plan.

    This function deliberately does *not* decide whether an event is an actual
    outcome, whether two mentions identify the same entity, or whether two
    states form a progression. Those are semantic questions and are evaluated
    by the independent question-hidden composition gate. Keeping them out of
    Python prevents the contract from becoming a benchmark-specific verb and
    synonym blacklist.
    """
    relation_kind = obj.get("relation_kind")
    if relation_kind not in LITERAL_RELATION_KINDS:
        return "invalid_relation_kind"
    raw_scope = _normalized_text(obj["shared_scope"])
    if (
        not re.search(r"[a-z0-9]", raw_scope)
        or raw_scope in {
            "...", "scope", "shared scope", "specific scope",
            "specific bilateral scope", "actual scope", "concrete scope",
        }
    ):
        return "shared_scope_is_generic"
    historical_component = _normalized_text(obj["historical_answer_component"])
    current_component = _normalized_text(obj["current_answer_component"])
    if not historical_component or not current_component:
        return "answer_component_has_no_content"
    # Equal components can be a valid intersection/continuity question: two
    # independent records may be necessary to establish one shared value.
    # Necessity is tested by evidence ablation, not by forcing distinct strings.
    # Do not compare token subsets. A narrower entity legitimately contains
    # all words of its broader value (Germany -> Munich, Germany), while a
    # semantic category may use no shared words at all (football -> basketball
    # under sports played). Redundancy and necessity are model/ablation tests.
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
        if not extractive_phrase_occurs(component, quote):
            return f"{prefix}_component_not_extractive"
        cited_span_ids = {labels[label] for label in obj[f"{prefix}_evidence_ids"]}
        # Whether a pronoun is locally resolved is semantic and context
        # dependent (for example, idiomatic ``made it`` needs no antecedent).
        # The extraction prompt requests context citations when necessary and
        # the hidden evidence gate judges resolution. Python only checks that
        # every submitted quote is actually present in its cited provenance.
        quote_span_ids = {str(span["span_id"]) for span in quoted_spans}
        if not quote_span_ids or not cited_span_ids <= quote_span_ids:
            return f"{prefix}_quote_not_in_cited_span"
        quoted_spans = [
            span for span in quoted_spans
            if str(span["span_id"]) in cited_span_ids
        ]
        if prefix == "current":
            selected_anchors = [
                str(span.get("selected_anchor_fact", "")).strip()
                for span in quoted_spans
                if str(span.get("selected_anchor_fact", "")).strip()
            ]
            normalized_quote = _normalized_text(quote)
            if selected_anchors and not any(
                _normalized_text(anchor) in normalized_quote
                for anchor in selected_anchors
            ):
                return "current_support_ignores_selected_anchor"
    relation_kind = obj["relation_kind"]
    if relation_kind not in LITERAL_RELATION_KINDS:
        return "invalid_relation_kind"
    # Subject equality is semantic, not structural. Ownership transfer, a
    # hand-off, comparison, or explicit causal relation can legitimately span
    # speakers. The hidden composition audit decides whether the proposed
    # operator actually connects them.
    return None


def parse_plan(
    raw: str, spans: list[dict], *, enforce_lexical_coherence: bool = True,
) -> tuple[str, dict[str, Any]]:
    try:
        obj = json.loads(_strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_plan_json", {}
    if not isinstance(obj, dict):
        return "invalid_plan_schema", {}
    if obj.get("decision") == "abstain":
        if (
            set(obj) == {"decision", "reason"}
            and isinstance(obj.get("reason"), str)
            and obj["reason"].strip()
        ):
            return "abstained", obj
        return "invalid_abstention_schema", {}
    allowed = {
        "decision", "current_evidence_ids", "historical_evidence_ids",
        "relation_kind", "historical_subject", "current_subject", "shared_scope",
        "historical_support_quote", "current_support_quote",
        "historical_answer_component", "current_answer_component", "information_need",
    }
    # Older artifacts omitted subjects, so keep them optional and fall back to
    # the speaker. New plans provide them because a third-party fact's subject
    # need not be its speaker. information_need remains derived from the
    # operator/scope and is never trusted as a semantic input.
    model_required = allowed - {
        "historical_subject", "current_subject", "information_need",
    }
    if (
        obj.get("decision") != "compose"
        or not model_required <= set(obj)
        or not set(obj) <= allowed
    ):
        return "invalid_plan_schema", {}
    for key in ("historical_subject", "current_subject"):
        if key in obj and (
            not isinstance(obj[key], str) or not obj[key].strip()
        ):
            return "invalid_plan_text", {}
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
    selected_historical_spans = [
        by_id[labels[label]] for label in historical_ids
    ]
    selected_current_spans = [
        by_id[labels[label]] for label in current_ids
    ]
    if (
        not _valid_current_context_bundle(selected_current_spans)
        or not _valid_historical_context_bundle(selected_historical_spans)
    ):
        return "plan_requires_one_evidence_per_side", {}
    for key in model_required - {
        "decision", "current_evidence_ids", "historical_evidence_ids"
    }:
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            return "invalid_plan_text", {}
    selected_for_source = {
        "historical": selected_historical_spans,
        "current": selected_current_spans,
    }
    for prefix, selected_spans in selected_for_source.items():
        component = _normalized_text(obj[f"{prefix}_answer_component"])
        owner_span = next(
            (
                span for span in selected_spans
                if extractive_phrase_occurs(component, _span_utterance(span))
            ),
            selected_spans[-1],
        )
        speaker, separator, _utterance = str(
            owner_span.get("text", "")
        ).partition(":")
        if not separator or not speaker.strip():
            return f"{prefix}_speaker_missing", {}
        submitted_subject = str(obj.get(f"{prefix}_subject", "")).strip()
        # The claimant and the fact's subject need not be identical (for
        # example, ``Bob: Alice plays football``). Preserve an explicitly
        # proposed subject; the speaker is only the fallback for older plans
        # and first-person facts. Hidden evidence gates judge ownership.
        obj[f"{prefix}_subject"] = submitted_subject or speaker.strip()
    # Never rewrite a model-proposed entity merely because it begins with a
    # first-person-looking token: ``My Chemical Romance`` and ``Our Town`` are
    # proper names. Explicit subject fields let the formatter repair ordinary
    # ownership wording without a lexical mutation here.
    scope = obj["shared_scope"].strip()
    relation_need = {
        "plan_to_outcome": f"earlier plan and later outcome for {scope}",
        "state_progression": f"earlier and later state for {scope}",
        "explicit_same_event_update": (
            f"earlier fact and later new detail for {scope}"
        ),
        "explicit_causal_chain": (
            f"explicit cause and consequence for {scope}"
        ),
        "semantic_category_aggregation": (
            f"distinct values in the bounded semantic category {scope}"
        ),
        "explicit_entity_refinement": (
            f"explicit broader and narrower identity for {scope}"
        ),
        "semantic_relation": (
            f"two values connected by the evidence-supported relation {scope}"
        ),
    }
    if obj["relation_kind"] not in relation_need:
        return "invalid_relation_kind", {}
    obj["information_need"] = relation_need[obj["relation_kind"]]
    violation = _literal_plan_violation(obj, spans, labels)
    if violation is not None:
        return violation, {}
    violation = (
        literal_coherence_contract_violation(obj)
        if enforce_lexical_coherence else None
    )
    if violation is not None:
        return violation, {}
    raw_components = [
        obj["historical_answer_component"].strip(),
        obj["current_answer_component"].strip(),
    ]
    unique_components: dict[str, str] = {}
    for component in raw_components:
        unique_components.setdefault(_normalized_text(component), component)
    answer_values = list(unique_components.values())
    answer = "; ".join(answer_values)
    selected_labels = historical_ids + current_ids
    selected_ids = [labels[label] for label in selected_labels]
    return "planned", {
        **obj,
        "answer": answer,
        "semantic_endpoint_arity": 2,
        "answer_value_arity": len(answer_values),
        "selected_evidence_ids": selected_ids,
        "selected_spans": [by_id[span_id] for span_id in selected_ids],
    }


def format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    _current, _historical, evidence, _labels = render_pair(spans)
    selected_ids = set(plan.get("selected_evidence_ids", []))
    selected = [
        span for span in spans if str(span.get("span_id")) in selected_ids
    ]
    historical_time = next(
        (
            str(span.get("timestamp", "")) for span in selected
            if span.get("source_kind") == "historical"
        ),
        "",
    )
    current_time = next(
        (
            str(span.get("timestamp", "")) for span in selected
            if span.get("source_kind") == "current"
        ),
        "",
    )
    answer_value_arity = int(plan.get("answer_value_arity", 2))
    answer_cardinality_instruction = (
        "Both evidence endpoints establish the same unknown value. Ask for that "
        "one shared value once, in wording that still requires both endpoints."
        if answer_value_arity == 1
        else "Ask for each distinct unknown value exactly once and bind every value "
        "to its evidence role."
    )
    return [
        {"role": "system", "content": FORMAT_SYSTEM},
        {"role": "user", "content": FORMAT_TEMPLATE.format(
            relation_kind=plan["relation_kind"],
            historical_subject=plan["historical_subject"],
            current_subject=plan["current_subject"],
            shared_scope=plan["shared_scope"],
            historical_time=historical_time,
            current_time=current_time,
            historical_component=plan["historical_answer_component"],
            current_component=plan["current_answer_component"],
            answer_value_arity=answer_value_arity,
            answer_cardinality_instruction=answer_cardinality_instruction,
            evidence=evidence,
        )},
    ]


_FORMAT_REPAIR_GUIDANCE = {
    "question_copies_answer_component": (
        "The draft copied a private answer phrase. Ask only through the subject, "
        "shared scope, and earlier/later slots; disclose none of the values."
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
    if failure == "question_copies_answer_component":
        relation_frame = {
            "plan_to_outcome": (
                "Use the empty-slot frame `What earlier plan did SUBJECT report involving "
                "SCOPE, and what later outcome did SUBJECT achieve?`"
            ),
            "state_progression": (
                "Use the empty-slot frame `What earlier state and later update did SUBJECT "
                "report concerning SCOPE?`"
            ),
            "explicit_same_event_update": (
                "Use the empty-slot frame `What earlier fact and later update did SUBJECT "
                "report concerning SCOPE?`"
            ),
            "explicit_causal_chain": (
                "Use the empty-slot frame `What earlier cause and later consequence were "
                "reported concerning SCOPE?`"
            ),
            "semantic_category_aggregation": (
                "Use the empty-slot frame `Which SCOPE values did SUBJECT report across "
                "the two dated records?`"
            ),
            "explicit_entity_refinement": (
                "Use the empty-slot frame `What broader entity and more specific identity "
                "did SUBJECT explicitly report for SCOPE?`"
            ),
            "semantic_relation": (
                "Use the approved SCOPE relation to request both endpoint values without "
                "inventing a stronger relation."
            ),
        }.get(str(plan.get("relation_kind", "")), "")
        if relation_frame:
            guidance = (
                f"{guidance} {relation_frame}, replacing only SUBJECT and SCOPE. "
                "Keep the role words verbatim; do not synonymize either private value."
            )
    messages[-1]["content"] += (
        f"\n\nREPAIR PASS {attempt}: The previous draft was rejected as `{failure}`. "
        f"{guidance} Do not defend or minimally edit the rejected wording. Return a "
        "fresh question in exactly the required JSON object."
    )
    return messages


def formatted_question_contract_violation(question: str, plan: dict) -> Optional[str]:
    normalized_question = _normalized_text(question)
    historical_component = plan["historical_answer_component"]
    current_component = plan["current_answer_component"]
    for component in (historical_component, current_component):
        normalized_component = _normalized_text(component)
        if normalized_component and re.search(
            rf"(?<!\w){re.escape(normalized_component)}(?!\w)",
            normalized_question,
        ):
            return "question_copies_answer_component"
    # Do not reject a formatter merely because one token overlaps a private
    # value. Public categories and entity descriptions can be valid semantic
    # paraphrases of those values. Exact answer-phrase copying is mechanical
    # leakage (checked above); partial semantic leakage belongs to Gate A.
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
