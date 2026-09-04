"""Variable-arity literal multi-hop plans over raw-session evidence.

The legacy proposer represents multi-hop as one historical/current pair.  This
module keeps the same extractive evidence contracts, but represents a question
as a connected graph of two or more *semantic* nodes.  Conversational context
citations remain provenance inside a node and never increase the hop count.

Python validates graph/provenance/serialization invariants only.  Whether an
edge is a real semantic relationship remains a model decision and is audited
independently for every edge before a question can be emitted.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from quarl.memsp import multihop_literal as literal


relation_kinds_compatible = literal.relation_kinds_compatible


def select_double_confirmed_edge_verdict(
    discovery_status: str,
    discovery_verdict: dict,
    challenge_status: str,
    challenge_verdict: dict,
    *,
    require_relation_kind_compatibility: bool = False,
) -> Optional[dict]:
    """Return a conservative label after two independent ``linked`` votes.

    ``relation_kind`` is an internal graph-construction taxonomy, not a
    solver-facing claim.  Two judges can therefore agree that the literal
    records are linked while choosing neighbouring labels such as
    ``plan_to_outcome`` and ``state_progression``.  Rejecting that edge makes
    label wording an unintended hard gate before the separate, relation-hidden
    necessity audit.

    Keep the challenge verdict as the canonical re-audit decision when two
    specific labels differ.  If either judge uses the open-ontology
    ``semantic_relation`` fallback, retain that weaker label rather than
    strengthening the edge to a named subtype.
    """
    if discovery_status != "edge_linked" or challenge_status != "edge_linked":
        return None
    if require_relation_kind_compatibility and not relation_kinds_compatible(
        discovery_verdict.get("relation_kind"),
        challenge_verdict.get("relation_kind"),
    ):
        return None
    for verdict in (discovery_verdict, challenge_verdict):
        if verdict.get("relation_kind") == "semantic_relation":
            return verdict
    return challenge_verdict


GRAPH_PLAN_SYSTEM = (
    "You are a conservative evidence-graph analyst. Select only literal, "
    "connected, individually necessary facts from the displayed raw sessions."
)

GRAPH_NODE_SYSTEM = (
    "You extract literal atomic facts from raw conversation records. Do not "
    "invent, rank, or classify relationships between them."
)

GRAPH_NODE_TEMPLATE = """Extract answer-bearing atomic facts before any multi-hop relation is
considered.

SELECTED ATOMIC CURRENT FACT (immutable):
{selected_current_fact}

CURRENT ANCHOR AND PROVENANCE:
{current}

RANKED HISTORICAL RAW HITS WITH CONTEXT:
{historical}

Return exactly one current_node for the selected current fact and zero to {max_historical}
historical_nodes. A node is eligible only when its raw record literally asserts a self-contained
private fact rather than asking a question, guessing, or merely supplying conversational context.
Do not decide whether any two nodes are related. Dense retrieval rank and topical similarity are
not evidence of a relationship.

For every node:
- subject is the person or entity whose fact/value the node asserts. For a first-person claim use
  the speaker; for a third-party claim use that explicitly named third party rather than the speaker;
- evidence_ids cite only its exact answer-bearing turn plus a displayed antecedent when the answer
  is otherwise coreferential;
- support_quote is the minimal complete verbatim asserted clause;
- answer_component is the shortest contiguous substring of support_quote that can fill a natural
  question slot. The question will already supply the subject, category/scope, and endpoint role,
  so do not copy the speaker, reporting wrapper, or whole predicate unless that wording is itself
  the requested value. Prefer a boundary that leaves assertion status such as negation,
  possibility, desire, plan, offer, or reported attitude visible around the value in support_quote;
  for example, a place can be redacted from "might visit [VALUE]" without erasing "might". Include
  status inside the component only when status itself is the requested value or cannot remain
  grammatical outside it. A one-word entity/activity is valid. Preserve every value-internal
  modifier, quantity, object, recipient, purpose, or determiner needed for identity or grammar;
  there is no fixed word limit. Never mechanically drop `a`, `an`, or `the`: retain it when it is
  part of a proper name/title, expresses quantity/type, or is required for grammatical fidelity.
An endpoint containing an unresolved pronoun, deictic expression, or omitted object is not
self-contained: include its displayed marked antecedent in the same node or omit that endpoint.

Valid current labels: {valid_current_labels}
Valid historical labels: {valid_historical_labels}

Return exactly:
{{"current_node":{{"subject":"...","evidence_ids":["E..."],"support_quote":"...",
"answer_component":"..."}},"historical_nodes":[
{{"subject":"...","evidence_ids":["E..."],"support_quote":"...","answer_component":"..."}}
]}}

An empty historical_nodes list is valid. Return one JSON object only."""

GRAPH_EDGE_SYSTEM = (
    "You independently discover literal cross-record relationships. The question, "
    "answer, retrieval query, and any proposed relation are hidden."
)

GRAPH_EDGE_TEMPLATE = """Classify the relationship between exactly these two immutable atomic
records. Earlier and later are chronological roles, not a claim that a relationship exists.

EARLIER ATOMIC RECORD:
{earlier}

LATER ATOMIC RECORD:
{later}

A link exists only through one specifically identifiable entity, explicit relation, or semantic
answer category and one supported operator:
- plan_to_outcome: earlier is a plan/attempt/unfinished goal and later reports its completed
  realization. Another step, intention, promise, or related action is not an outcome.
- state_progression: both give observably different values or completed stages of the same
  persistent entity or explicit goal. Two statements that can both be true with no change are not
  progression.
- explicit_same_event_update: both identify the exact same event/project/object through bilateral
  identity or an explicit back-reference, and each contributes a different fact.
- explicit_causal_chain: a record explicitly says one endpoint caused or referred to the other.
  Chronology, plausibility, and shared topic are not causality.
- semantic_category_aggregation: the endpoints assert distinct values in one specific semantic
  answer category for the same named subject, or that category is explicitly comparable across
  named subjects. For example football and basketball can be distinct values of sports played.
  This does not claim that the episodes are the same event or that one caused the other.
  Before choosing this operator, confirm BOTH values are independently necessary: if either
  record alone could already answer a reasonable single-fact question about that category, the
  pairing is not a valid multi-hop edge. Prefer not_linked over this operator whenever a question
  about just one of the two values would already be a complete, natural question.
- explicit_entity_refinement: the records give a broader entity and a narrower identity or member
  connected by explicit context or a reliable semantic containment relation. For example a country
  and a city in that country can be related even when they share no surface words. Reject when the
  identity/containment claim is uncertain, not merely because it is semantic rather than lexical.
- semantic_relation: another precise relation supported by the two literal records that does not
  fit the operators above. State that relation in shared_scope; never use this as a topical fallback.

First test the independent-episode/null interpretation. Separate facts cannot support a shared
event, progression, or cause merely through similarity. They may support
semantic_category_aggregation only when they assert distinct requested values in one precise
category without claiming any stronger connection. The same unchanged value adds a second node only
when the task asks for a shared/continuous value and each record is independently necessary to
establish that claim; a duplicate paraphrase is not another node.
Preserve identity-changing modifiers and quantifiers: words such as another,
different, other, first, or second cannot be erased to make two class-level nouns look identical.
An unresolved pronoun or omitted object cannot borrow an antecedent that is absent from its atomic
record. For linked, copy one verbatim witness substring from each record that establishes the
operator. Do not import neighbouring claims or an umbrella goal.

Return exactly one of:
{{"decision":"not_linked","reason":"brief evidence-grounded failure"}}
{{"decision":"linked","relation_kind":"allowed operator","shared_scope":"...",
"earlier_witness":"verbatim substring","later_witness":"verbatim substring"}}

Replace every ellipsis. shared_scope is a concise semantic category, persistent entity, or explicit
relation supported by the two verbatim witnesses; it need not repeat identical surface words from
both records. Express only the public relation/category role, not either private answer value. The
witnesses, not dense similarity, must justify it. Protocol placeholders such as
specific bilateral scope, actual scope, or concrete scope are invalid.
"""

GRAPH_EDGE_CHALLENGE_TEMPLATE = """Perform an adversarial false-link audit over exactly two atomic
records. No question, answer, retrieval query, or previous verdict is shown.

EARLIER ATOMIC RECORD:
{earlier}

LATER ATOMIC RECORD:
{later}

Try to falsify composition before approving it. A shared person/topic/activity is expected inside
a real relation; reject only when that similarity ALONE explains the match and no operator-specific
transition remains. Do not reject a literal transition merely because its endpoints also share a
topic. Two ongoing/repeated intentions or activities are unchanged unless the later record reports
a different observable state. For plan_to_outcome, compare the literal action/target that was
planned or attempted with what later happened; never replace it with an unstated stricter ultimate
success criterion. Only explicit_causal_chain requires causal/reference words. Plan-to-outcome and
state progression do not require words such as because or as-a-result when their literal endpoint
identity and transition are directly stated. A same-event update still needs bilateral event
identity. Preserve identity-changing modifiers and quantifiers rather than collapsing another,
different, other, first, or second item into the same class. Reject an endpoint whose pronoun or
omitted object needs a neighbouring record that is absent from the atomic record.

If a literal relationship survives that audit, classify it as plan_to_outcome, state_progression,
explicit_same_event_update, explicit_causal_chain, semantic_category_aggregation, or
explicit_entity_refinement; otherwise use semantic_relation only for a precise recoverable relation.
Copy one verbatim witness substring from each record. A category
aggregation asks for distinct members/values and must not be redescribed as one event, progression,
or cause. It also requires both records to be independently necessary: reject it if either record
alone would already answer a reasonable single-fact question about that category. Otherwise reject it.

Return exactly one of:
{{"decision":"not_linked","reason":"brief evidence-grounded failure"}}
{{"decision":"linked","relation_kind":"allowed operator","shared_scope":"...",
"earlier_witness":"verbatim substring","later_witness":"verbatim substring"}}

Replace every ellipsis. shared_scope is a concise semantic category, persistent entity, or explicit
relation supported by the two verbatim witnesses; identical surface words are not required.
Do not copy a private endpoint value into it. Protocol placeholders such as specific bilateral scope, actual scope, or concrete scope are
invalid.
"""

GRAPH_EDGE_NECESSITY_TEMPLATE = """Judge whether these two raw atomic records can support one
genuinely compositional factual question. The proposed relation, previous verdicts, question, and
answer are hidden. Start from the null hypothesis that the records are independent.

EARLIER ATOMIC RECORD:
{earlier}

LATER ATOMIC RECORD:
{later}

Return necessary only when there is a specific natural question for which BOTH records are needed
to establish the complete requested claim. State in the reason what becomes unknown or unproved if
the earlier record is removed and what becomes unknown or unproved if the later record is removed.
A shared person, topic, place, positive sentiment, broad theme, or chronological order is not enough.
For a plan/outcome claim, the later record must complete the same planned action/goal rather than an
intermediate step or merely related activity. For a progression/update, both must concern the same
identifiable state/event and add different states/details. A category question is valid only for a
precise bounded answer category and must preserve each endpoint's actual modality (past, future,
hypothetical, negated). Two records may establish one shared value only when each is necessary for
an explicit continuity/intersection claim. Do not strengthen the evidence to invent cause, event
identity, completion, attendance, or change.

Return exactly one JSON object:
{{"decision":"necessary","reason":"specific two-sided ablation reason"}}
or
{{"decision":"not_necessary","reason":"specific null/independence failure"}}
"""

# List-output variant of GRAPH_EDGE_TEMPLATE: one call classifies every pair
# among a window's already-extracted nodes, instead of one call per pair.
# candidate_edge_tasks's C(n,2) pairwise enumeration produced 187 discovery
# calls from a single 19-row conversation (see program.md 2026-08-29 entries)
# -- this replaces that enumeration's LLM cost with one call per window,
# without arbitrarily discarding far-apart pairs the way a distance cap does.
# The taxonomy below is copied verbatim from GRAPH_EDGE_TEMPLATE: only the
# framing (one call, many pairs, list output) changes, not the relation
# rules themselves. Challenge and necessity are UNCHANGED downstream -- they
# still re-verify each edge this proposes one at a time, exactly as they
# already did for edges found by the old per-pair enumeration.
GRAPH_EDGE_LIST_TEMPLATE = """Classify every linked relationship among the immutable atomic
records below. Each record is independent; do not assume any two are related merely because they
appear in the same list. List order is chronological (earliest first, current-session record
last); it fixes each pair's earlier/later role, not a claim that a relationship exists.

ATOMIC RECORDS (chronological order):
{records}

For every pair you consider, a link exists only through one specifically identifiable entity,
explicit relation, or semantic answer category and one supported operator, applied with the
chronologically earlier record in that pair as "earlier" and the later one as "later":
- plan_to_outcome: earlier is a plan/attempt/unfinished goal and later reports its completed
  realization. Another step, intention, promise, or related action is not an outcome.
- state_progression: both give observably different values or completed stages of the same
  persistent entity or explicit goal. Two statements that can both be true with no change are not
  progression.
- explicit_same_event_update: both identify the exact same event/project/object through bilateral
  identity or an explicit back-reference, and each contributes a different fact.
- explicit_causal_chain: a record explicitly says one endpoint caused or referred to the other.
  Chronology, plausibility, and shared topic are not causality.
- semantic_category_aggregation: the endpoints assert distinct values in one specific semantic
  answer category for the same named subject, or that category is explicitly comparable across
  named subjects. For example football and basketball can be distinct values of sports played.
  This does not claim that the episodes are the same event or that one caused the other.
  Before choosing this operator, confirm BOTH values are independently necessary: if either
  record alone could already answer a reasonable single-fact question about that category, the
  pairing is not a valid multi-hop edge. Prefer omitting the pair over this operator whenever a
  question about just one of the two values would already be a complete, natural question.
- explicit_entity_refinement: the records give a broader entity and a narrower identity or member
  connected by explicit context or a reliable semantic containment relation. For example a country
  and a city in that country can be related even when they share no surface words. Reject when the
  identity/containment claim is uncertain, not merely because it is semantic rather than lexical.
- semantic_relation: another precise relation supported by the two literal records that does not
  fit the operators above. State that relation in shared_scope; never use this as a topical fallback.

First test the independent-episode/null interpretation for every pair. Separate facts cannot
support a shared event, progression, or cause merely through similarity. They may support
semantic_category_aggregation only when they assert distinct requested values in one precise
category without claiming any stronger connection. The same unchanged value adds a second node
only when the task asks for a shared/continuous value and each record is independently necessary
to establish that claim; a duplicate paraphrase is not another node.
Preserve identity-changing modifiers and quantifiers: words such as another, different, other,
first, or second cannot be erased to make two class-level nouns look identical. An unresolved
pronoun or omitted object cannot borrow an antecedent that is absent from its atomic record. For
every pair you report linked, copy one verbatim witness substring from each of its two records.
Do not import neighbouring claims or an umbrella goal across records that were not paired.

Return a JSON list with one entry for every pair you judge linked; omit every pair you judge
not_linked instead of listing it. An empty list is valid when no pair links. Return exactly:
[{{"from_node":"N1","to_node":"N3","relation_kind":"allowed operator","shared_scope":"...",
"earlier_witness":"verbatim substring of N1","later_witness":"verbatim substring of N3"}}]

from_node must be the chronologically earlier record's label in that pair and to_node the later
one. Replace every ellipsis. shared_scope is a concise semantic category, persistent entity, or
explicit relation supported by the two verbatim witnesses; it need not repeat identical surface
words from both records. Express only the public relation/category role, not either private
answer value. The witnesses, not dense similarity, must justify each edge. Protocol placeholders
such as specific bilateral scope, actual scope, or concrete scope are invalid. Return the JSON
list only, no surrounding object or prose.
"""

GRAPH_PLAN_TEMPLATE = """Build one evidence graph from an immutable current anchor and ranked raw
historical hits. Dense similarity is retrieval only. Do not write a question.

SELECTED ATOMIC CURRENT FACT (immutable):
{selected_current_fact}

A semantic node is one answer-bearing fact. It may cite a bounded contiguous context bundle only
when the answer-bearing reply needs its displayed antecedent; those context citations remain part
of ONE node and are not extra hops. Use two or more nodes only when all are genuinely needed.

Requirements:
1. Include the selected current-anchor node and at least one historical node. Preserve the selected
   current fact. Additional current answer nodes are allowed only when they add necessary values;
   neighboring context is not automatically a node.
2. Every node copies one minimal complete support quote and the shortest verbatim answer value that
   a question can request. The answer_component must be one contiguous character substring of
   support_quote: trim only at its ends, never delete/reorder middle words. The question supplies
   subject/scope/role. Keep negation, possibility, desire, plan, offer, and reported attitude in the
   surrounding support quote when possible so value redaction preserves assertion status; include
   status in the component only when it is itself requested or grammatically inseparable. Preserve
   every value-internal modifier, quantity, object, recipient, purpose, or determiner needed for
   identity or grammar. Never mechanically remove `a`, `an`, or `the` from a title/name, quantified
   value, or grammatical answer. No word-count cap.
3. Connect all nodes with evidence-supported directed edges. Each edge must use one supported
   operator: plan_to_outcome, state_progression, explicit_same_event_update,
   explicit_causal_chain, semantic_category_aggregation, explicit_entity_refinement, or
   semantic_relation. Mere
   similarity is not an edge, but distinct values can form a semantic_category_aggregation when
   they belong to one precise answer category and the question does not invent event identity,
   progression, or causality.
4. The graph must be connected, and each node must add a distinct necessary evidence contribution.
Nodes may establish different values, or multiple independent nodes may establish one shared value
for an intersection/continuity question. Do not pad a valid graph with related context or redundant
intermediate facts. If removing a node leaves the complete requested claim established, omit it.
5. JSON node-list order and node labels carry no chronology. Direct each edge from earlier evidence
   to later evidence. Every terminal node must be current-session evidence, so every historical
   node reaches at least one current answer node. An edge's shared_scope must be a specific semantic
   category, entity, or explicit relation supported by both endpoint quotes; identical words are
   not required. It describes the public link and must not reveal a private endpoint value.

CURRENT ANCHOR AND PROVENANCE:
{current}

RANKED HISTORICAL RAW HITS WITH CONTEXT:
{historical}

Valid current labels: {valid_current_labels}
Valid historical labels: {valid_historical_labels}

For rejection return exactly:
{{"decision":"abstain","reason":"specific failed requirement grounded in shown evidence"}}

For approval return exactly:
{{"decision":"compose","nodes":[
  {{"node_id":"N1","evidence_ids":["E..."],
   "support_quote":"verbatim minimal complete support",
   "answer_component":"concise self-contained verbatim predicate"}},
  {{"node_id":"N2","evidence_ids":["E..."],
   "support_quote":"verbatim minimal complete support",
   "answer_component":"concise self-contained verbatim predicate"}}
],"edges":[
  {{"from_node":"N1","to_node":"N2","relation_kind":"allowed operator",
   "shared_scope":"specific semantic category, entity, or relation"}}
]}}

Add N3, N4, and further nodes only when the evidence supports a longer connected information need.
Every evidence label belongs to at most one semantic node. A label marked
current_context_for=E# or retrieval_context_for=E# is an antecedent: cite it only together with that
target E# inside the same semantic node, and only when the target needs the antecedent. Return one
JSON object only."""


GRAPH_FORMAT_SYSTEM = (
    "You verbalize an approved literal evidence graph. Do not add, infer, "
    "merge, reinterpret, or reveal any private answer value."
)

GRAPH_EXPANSION_SYSTEM = (
    "You decide whether a valid evidence graph has one precise missing historical "
    "answer node. Extra related facts and context are not graph nodes."
)

GRAPH_EXPANSION_TEMPLATE = """Inspect the approved raw-session evidence graph and decide whether
ONE targeted search could add a genuinely necessary historical answer node.

APPROVED GRAPH:
{graph}

CURRENT RAW EVIDENCE VIEW:
{evidence}

Search only when the shown graph exposes a specific missing earlier stage, cause, plan, outcome, or
same-event update that would connect by one allowed literal edge and would become a distinct slot in
the final question. Do not search merely for more detail, corroboration, an antecedent, a topical
match, or a third fact that makes a complete two-node question longer. The new node must not be
entailed by an existing node. Abstaining here keeps the approved graph unchanged and is expected.

Allowed operators: plan_to_outcome, state_progression, explicit_same_event_update,
explicit_causal_chain, semantic_category_aggregation, explicit_entity_refinement,
semantic_relation.

If the graph is complete return exactly:
{{"decision":"complete","reason":"specific evidence-grounded reason"}}

If one endpoint is precisely missing return exactly:
{{"decision":"search","attach_to_node":"N...","target_operator":"allowed operator",
"missing_endpoint":"precise literal historical fact needed",
"query":"short person entity action state terms"}}

The query must contain concrete entity/action/state terms. A one-token proper entity, a date that is
actually present in the evidence, or relational wording such as earlier/prior can be useful; do not
invent them. Do not emit protocol placeholders or evidence/node labels. Return one JSON object."""

GRAPH_FORMAT_TEMPLATE = """Write one natural question whose answer requires EVERY node in this
approved public evidence graph. The graph may contain two or more evidence endpoints and one or
more distinct answer groups.

PUBLIC GRAPH:
{public_graph}

Ask one coherent question through the named subjects, specific shared scopes, value-redacted claims,
and the approved edge roles. A token such as [A1] is an internal marker for YOUR OWN reasoning only,
never something to output: it marks the unknown value to request. Replace it with natural
fill-in-the-blank phrasing that asks for that value directly, preserving the claim's actual
predicate, modality, negation, and temporal status -- for example, replace [A1] in "SUBJECT reported
[A1] about SCOPE" with wording like "what SUBJECT reported about SCOPE", exactly as you would fill in
a blank. The returned question must never contain a literal bracketed token like [A1] or [A2] -- that
is a formatting failure, not a valid answer. Nodes with the
same answer_group establish one shared unknown value;
request that group once while making every member node necessary. Request different answer groups
separately. When a value-redacted claim retains a distinctive public entity, object, place, event,
or predicate, preserve that retrieval anchor in the question or a faithful semantic paraphrase.
Do not invent an anchor when the evidence exposes none. Do not guess or state any
private value: it was deliberately removed. Weave every requested value into ONE flowing question -- never two questions stapled together with
"and" (for example "What did SUBJECT report about SCOPE, and what is SUBJECT planning about SCOPE?"
is two questions, not one; a real question naturally requiring both facts reads more like "What is
SUBJECT planning to do at the SCOPE they mentioned?", where the earlier report is presupposed context
for the later request rather than a separately-asked half). If the graph's roles cannot be woven into
one natural question this way, that is a signal the underlying edge may not have been a genuine single
question in the first place. When every edge's relation_kind is semantic_category_aggregation, the
nodes are parallel distinct values in one shared category rather than an earlier report feeding a
later one. Default to ONE quantified plural request naming how many/which values are wanted, built
from THIS graph's own specific scope and subjects: "What are the N things SUBJECT has done/said/
reported about SCOPE?" for one subject with several values, "Who has SCOPE_VERB, NAME1 or NAME2?" for
a yes/either comparison, "What did both NAME1 and NAME2 SCOPE_VERB?" when both values are wanted
side by side -- these name the shape, not phrases to reuse verbatim or pad with a generic trailing
clause like "across both X and Y" when X/Y add no real information (never repeat the same scope
twice, never bolt on a list of vague nouns like "their reported actions and experiences" just to
gesture at multiple nodes). Writing a separate "what did/has SUBJECT [verb] about SCOPE" clause for
each node and chaining them with commas/"and" is the specific failure this quantified-request shape
exists to replace -- treat that enumerate-one-clause-per-node pattern as never acceptable for a
semantic_category_aggregation graph, not merely as a style to avoid when a cleaner option is handy: a
question with more than one such clause, or more than one "and" joining full clauses rather than
joining items inside a single list, is a stapling failure regardless of how many nodes the graph has
-- so is a technically-one-sentence question that still reads as a clause dump. When two or more
nodes share one subject, name that subject once, not once per node ("Maria, John, and John" is a
bug, not a list). Do not collapse the graph into a generic request for
"things", "events", or "activities", and do not invent a relationship between non-adjacent nodes.
Recording timestamps are deliberately withheld because they are not event times. Use the graph's
earlier/later roles and redacted claims; do not invent an event date or ask for a timestamp. Do not
mention evidence, labels, tokens, nodes, graphs, turns, sessions, conversations, or retrieval.

Return exactly {{"question":"..."}} and no other fields."""


GRAPH_SERIALIZATION_FAILURES = {
    "invalid_abstention_schema",
    "invalid_graph_json",
    "invalid_graph_schema",
    "invalid_graph_nodes",
    "invalid_graph_edges",
    "invalid_graph_labels",
}


def graph_wire_object(plan: dict) -> dict:
    """Strip derived audit fields before showing a plan back to the model."""
    return {
        "decision": "compose",
        "nodes": [
            {
                key: node[key]
                for key in (
                    "node_id", "subject", "evidence_ids", "support_quote",
                    "answer_component",
                )
                if key in node
            }
            for node in plan.get("nodes", [])
        ],
        "edges": [
            {
                key: edge[key]
                for key in (
                    "from_node", "to_node", "relation_kind", "shared_scope"
                )
            }
            for edge in plan.get("edges", [])
        ],
    }


def graph_plan_prompt(spans: list[dict]) -> list[dict]:
    current, historical, _all, labels = literal.render_pair(spans)
    by_id = {str(span["span_id"]): span for span in spans}
    current_labels = [
        label for label, span_id in labels.items()
        if by_id[span_id].get("source_kind") == "current"
    ]
    historical_labels = [
        label for label, span_id in labels.items()
        if by_id[span_id].get("source_kind") != "current"
    ]
    selected = list(dict.fromkeys(
        str(span.get("selected_anchor_fact", "")).strip()
        for span in spans
        if span.get("source_kind") == "current"
        and str(span.get("selected_anchor_fact", "")).strip()
    ))
    selected_fact = (
        "\n".join(f"- {fact}" for fact in selected)
        if selected else "- Use the minimal asserted current fact."
    )
    return [
        {"role": "system", "content": GRAPH_PLAN_SYSTEM},
        {"role": "user", "content": GRAPH_PLAN_TEMPLATE.format(
            selected_current_fact=selected_fact,
            current=current,
            historical=historical,
            valid_current_labels=", ".join(current_labels),
            valid_historical_labels=", ".join(historical_labels),
        )},
    ]


def graph_node_prompt(
    spans: list[dict], *, max_historical: Optional[int] = None,
) -> list[dict]:
    """Extract atomic candidates without exposing a proposed relation."""
    current, historical, _all, labels = literal.render_pair(spans)
    by_id = {str(span["span_id"]): span for span in spans}
    current_labels = [
        label for label, span_id in labels.items()
        if by_id[span_id].get("source_kind") == "current"
    ]
    historical_labels = [
        label for label, span_id in labels.items()
        if by_id[span_id].get("source_kind") != "current"
    ]
    if max_historical is None:
        # The retrieved view already bounds context size; do not impose a
        # second arbitrary semantic-node ceiling inside it.
        max_historical = len(historical_labels)
    if max_historical < 1:
        raise ValueError("max_historical must be positive")
    selected = list(dict.fromkeys(
        str(span.get("selected_anchor_fact", "")).strip()
        for span in spans
        if span.get("source_kind") == "current"
        and str(span.get("selected_anchor_fact", "")).strip()
    ))
    selected_fact = (
        "\n".join(f"- {fact}" for fact in selected)
        if selected else "- Use the minimal asserted current fact."
    )
    return [
        {"role": "system", "content": GRAPH_NODE_SYSTEM},
        {"role": "user", "content": GRAPH_NODE_TEMPLATE.format(
            selected_current_fact=selected_fact,
            current=current,
            historical=historical,
            max_historical=max_historical,
            valid_current_labels=", ".join(current_labels),
            valid_historical_labels=", ".join(historical_labels),
        )},
    ]


def _atomic_record(node: dict, spans: list[dict]) -> str:
    del spans  # earlier/later routing supplies chronology; recording time is not event time
    return json.dumps({
        "support_quote": str(node.get("support_quote", "")),
    }, ensure_ascii=False)


def graph_edge_prompt(
    earlier_node: dict, later_node: dict, spans: list[dict], *, challenge: bool = False,
) -> list[dict]:
    """Discover one edge without showing retrieval intent or proposer labels."""
    template = GRAPH_EDGE_CHALLENGE_TEMPLATE if challenge else GRAPH_EDGE_TEMPLATE
    return [
        {"role": "system", "content": GRAPH_EDGE_SYSTEM},
        {"role": "user", "content": template.format(
            earlier=_atomic_record(earlier_node, spans),
            later=_atomic_record(later_node, spans),
        )},
    ]


def graph_edge_necessity_prompt(
    earlier_node: dict, later_node: dict, spans: list[dict],
) -> list[dict]:
    """Run a relation-hidden, question-hidden two-sided necessity audit."""
    return [
        {"role": "system", "content": (
            "You are an independent evidence-necessity auditor. Prefer the null "
            "hypothesis and never infer a relationship from retrieval similarity."
        )},
        {"role": "user", "content": GRAPH_EDGE_NECESSITY_TEMPLATE.format(
            earlier=_atomic_record(earlier_node, spans),
            later=_atomic_record(later_node, spans),
        )},
    ]


def graph_edge_list_prompt(
    ordered_nodes: list[tuple[str, dict]], spans: list[dict],
) -> list[dict]:
    """Discover every linked pair among a window's nodes in one call.

    ``ordered_nodes`` is ``[(node_id, node), ...]`` in chronological order
    (the same order/labeling ``connected_graph_plans`` already uses), node_id
    values like "N1".."Nk". Returns a list-output prompt; see
    ``parse_graph_edge_list_verdict`` for the matching parser.
    """
    records = "\n\n".join(
        f"RECORD {node_id}:\n{_atomic_record(node, spans)}"
        for node_id, node in ordered_nodes
    )
    return [
        {"role": "system", "content": GRAPH_EDGE_SYSTEM},
        {"role": "user", "content": GRAPH_EDGE_LIST_TEMPLATE.format(records=records)},
    ]


def graph_edge_list_retry_prompt(
    ordered_nodes: list[tuple[str, dict]], spans: list[dict], failure: str,
) -> list[dict]:
    messages = graph_edge_list_prompt(ordered_nodes, spans)
    messages[-1]["content"] += (
        f"\n\nSERIALIZATION RECOVERY: The previous response was malformed or "
        f"invalid ({failure}). Re-evaluate silently and return the JSON list only."
    )
    return messages


def graph_plan_serialization_repair_prompt(spans: list[dict]) -> list[dict]:
    messages = graph_plan_prompt(spans)
    messages[-1]["content"] += (
        "\n\nSERIALIZATION RECOVERY: The previous response was malformed or truncated. "
        "Re-evaluate silently and immediately return exactly one graph or abstention JSON object."
    )
    return messages


def graph_plan_repair_prompt(
    spans: list[dict], *, failure: str, previous_raw: str, attempt: int = 1,
) -> list[dict]:
    """Retry one graph against the identical evidence without changing retrieval."""
    messages = graph_plan_prompt(spans)
    previous = literal._strip_leading_think(previous_raw)
    if len(previous) > 2400:
        previous = previous[-2400:]
    guidance = literal.plan_repair_guidance(failure)
    previous_section = (
        "PREVIOUS FINAL OBJECT:\n" + previous
        if int(attempt) < 2 else
        "PREVIOUS FINAL OBJECT:\nWithheld because the first repair stayed invalid. "
        "Re-extract from the unchanged raw evidence instead of defending the prior wording."
    )
    messages[-1]["content"] += (
        f"\n\nREPAIR PASS {attempt}: The previous graph failed `{failure}`. "
        f"Required repair: {guidance} "
        "Keep the immutable current anchor and the exact displayed evidence. "
        "Repair only the failed graph/provenance field; remove an unsupported or "
        "redundant node/edge instead of inventing a bridge. Do not repeat or rationalize "
        "an unchanged invalid object. Abstain if no connected graph remains.\n" + previous_section
    )
    return messages


def graph_expansion_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    _current, _historical, evidence, _labels = literal.render_pair(spans)
    compact_graph = {
        "nodes": [
            {
                "node_id": node["node_id"],
                "subject": node["subject"],
                "support_quote": node["support_quote"],
                "answer_component": node["answer_component"],
            }
            for node in plan["nodes"]
        ],
        "edges": plan["edges"],
    }
    return [
        {"role": "system", "content": GRAPH_EXPANSION_SYSTEM},
        {"role": "user", "content": GRAPH_EXPANSION_TEMPLATE.format(
            graph=json.dumps(compact_graph, ensure_ascii=False),
            evidence=evidence,
        )},
    ]


def parse_graph_expansion(
    raw: str, plan: dict,
) -> tuple[str, dict[str, Any]]:
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_expansion_json", {}
    if not isinstance(obj, dict):
        return "invalid_graph_expansion_schema", {}
    if obj.get("decision") == "complete":
        if set(obj) == {"decision", "reason"} and isinstance(obj.get("reason"), str):
            return "graph_complete", obj
        return "invalid_graph_expansion_schema", {}
    required = {
        "decision", "attach_to_node", "target_operator", "missing_endpoint", "query"
    }
    if set(obj) != required or obj.get("decision") != "search":
        return "invalid_graph_expansion_schema", {}
    node_ids = {node["node_id"] for node in plan.get("nodes", [])}
    query = obj.get("query")
    missing = obj.get("missing_endpoint")
    if (
        obj.get("attach_to_node") not in node_ids
        or obj.get("target_operator") not in literal.LITERAL_RELATION_KINDS
        or not isinstance(query, str)
        or not re.search(r"[\w]", query, re.UNICODE)
        or not isinstance(missing, str)
        or not re.search(r"[\w]", missing, re.UNICODE)
        or literal._contains_protocol_reference(query)
        or re.search(r"\b(?:specific|missing)\s+(?:earlier\s+)?endpoint\b", query, re.I)
    ):
        return "invalid_graph_expansion_content", {}
    return "graph_expansion_search_planned", {
        key: str(obj[key]).strip() for key in required if key != "decision"
    }


def _node_source(node: dict, labels: dict[str, str], by_id: dict[str, dict]) -> str:
    sources = {
        str(by_id[labels[label]].get("source_kind", "historical"))
        for label in node["evidence_ids"]
    }
    return next(iter(sources)) if len(sources) == 1 else "mixed"


def _normalize_context_markers(
    span: dict, source_kind: str, *, force_answer_target: bool = False,
    answer_target: Optional[str] = None,
) -> dict:
    """Map provenance markers when an edge is projected into earlier/later sides."""
    copied = dict(span)
    copied["source_kind"] = source_kind
    if source_kind == "current" and "retrieval_context_for" in copied:
        copied["current_context_for"] = copied.pop("retrieval_context_for")
        if copied.pop("retrieval_target", False):
            copied["selected_anchor_fact"] = literal._span_utterance(copied)
    elif source_kind == "historical" and "current_context_for" in copied:
        copied["retrieval_context_for"] = copied.pop("current_context_for")
        if copied.pop("selected_anchor_fact", None):
            copied["retrieval_target"] = True
    if force_answer_target:
        if source_kind == "historical":
            copied.pop("retrieval_context_for", None)
            copied["retrieval_target"] = True
        else:
            copied.pop("current_context_for", None)
            copied["selected_anchor_fact"] = (
                str(answer_target).strip()
                if str(answer_target or "").strip()
                else literal._span_utterance(copied)
            )
    return copied


def _edge_as_literal_plan(
    edge: dict, nodes: dict[str, dict], spans: list[dict], labels: dict[str, str],
) -> tuple[str, dict[str, Any]]:
    by_id = {str(span["span_id"]): span for span in spans}
    earlier = nodes[edge["from_node"]]
    later = nodes[edge["to_node"]]
    earlier_spans = [
        _normalize_context_markers(
            by_id[labels[label]], "historical",
            force_answer_target=len(earlier["evidence_ids"]) == 1,
            answer_target=earlier["support_quote"],
        )
        for label in earlier["evidence_ids"]
    ]
    later_spans = [
        _normalize_context_markers(
            by_id[labels[label]], "current",
            # Preserve the immutable selected current fact. Promotion is only
            # needed when a historical intermediate is projected as the later
            # side of an edge-local audit.
            force_answer_target=(
                len(later["evidence_ids"]) == 1
                and later.get("source_kind") != "current"
            ),
            answer_target=later["support_quote"],
        )
        for label in later["evidence_ids"]
    ]
    projected_spans = earlier_spans + later_spans
    projected_labels = literal.evidence_labels(projected_spans)
    earlier_span_ids = {str(span["span_id"]) for span in earlier_spans}
    later_span_ids = {str(span["span_id"]) for span in later_spans}
    earlier_labels = [
        label for label, span_id in projected_labels.items()
        if span_id in earlier_span_ids
    ]
    later_labels = [
        label for label, span_id in projected_labels.items()
        if span_id in later_span_ids
    ]
    edge_wire = {
        "decision": "compose",
        "historical_evidence_ids": earlier_labels,
        "current_evidence_ids": later_labels,
        "relation_kind": edge["relation_kind"],
        "shared_scope": edge["shared_scope"],
        "historical_support_quote": earlier["support_quote"],
        "current_support_quote": later["support_quote"],
        "historical_answer_component": earlier["answer_component"],
        "current_answer_component": later["answer_component"],
    }
    for key, node in (
        ("historical_subject", earlier), ("current_subject", later)
    ):
        if str(node.get("subject", "")).strip():
            edge_wire[key] = str(node["subject"]).strip()
    raw = json.dumps(edge_wire)
    # The graph has already obtained its semantic edge from two independent
    # model calls. Reuse the legacy parser only for serialization, quote, and
    # provenance checks. Its historical token-set coherence heuristic would
    # incorrectly reject valid subset relations such as Germany -> Munich,
    # Germany, or class-level links with no lexical overlap.
    return literal.parse_plan(
        raw, projected_spans, enforce_lexical_coherence=False,
    )


def _connected(node_ids: set[str], edges: list[dict]) -> bool:
    adjacency = {node_id: set() for node_id in node_ids}
    for edge in edges:
        left, right = edge["from_node"], edge["to_node"]
        adjacency[left].add(right)
        adjacency[right].add(left)
    reached, frontier = set(), [next(iter(node_ids))]
    while frontier:
        node_id = frontier.pop()
        if node_id in reached:
            continue
        reached.add(node_id)
        frontier.extend(adjacency[node_id] - reached)
    return reached == node_ids


def _topological_order(node_ids: set[str], edges: list[dict]) -> Optional[list[str]]:
    """Return a stable DAG order without treating JSON list position as semantics."""
    outgoing = {node_id: set() for node_id in node_ids}
    indegree = {node_id: 0 for node_id in node_ids}
    for edge in edges:
        left, right = edge["from_node"], edge["to_node"]
        outgoing[left].add(right)
        indegree[right] += 1
    ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    ordered: list[str] = []
    while ready:
        node_id = ready.pop(0)
        ordered.append(node_id)
        for target in sorted(outgoing[node_id]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    return ordered if len(ordered) == len(node_ids) else None


def parse_graph_plan(
    raw: str, spans: list[dict], *, max_nodes: Optional[int] = None,
) -> tuple[str, dict[str, Any]]:
    """Parse and provenance-check a connected 2-N semantic evidence graph."""
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_json", {}
    if not isinstance(obj, dict):
        return "invalid_graph_schema", {}
    if obj.get("decision") == "abstain":
        if (
            set(obj) != {"decision", "reason"}
            or not isinstance(obj.get("reason"), str)
            or not obj["reason"].strip()
        ):
            return "invalid_abstention_schema", {}
        return "abstained", obj
    if set(obj) != {"decision", "nodes", "edges"} or obj.get("decision") != "compose":
        return "invalid_graph_schema", {}
    raw_nodes, raw_edges = obj.get("nodes"), obj.get("edges")
    if (
        not isinstance(raw_nodes, list) or len(raw_nodes) < 2
        or (max_nodes is not None and len(raw_nodes) > max_nodes)
    ):
        return "invalid_graph_nodes", {}
    if not isinstance(raw_edges, list) or not raw_edges:
        return "invalid_graph_edges", {}
    labels = literal.evidence_labels(spans)
    by_id = {str(span["span_id"]): span for span in spans}
    nodes: dict[str, dict] = {}
    used_labels: set[str] = set()
    for node in raw_nodes:
        node_fields = {
            "node_id", "evidence_ids", "support_quote", "answer_component"
        }
        if not isinstance(node, dict) or not (
            set(node) == node_fields or set(node) == node_fields | {"subject"}
        ):
            return "invalid_graph_nodes", {}
        node_id = node.get("node_id")
        evidence_ids = node.get("evidence_ids")
        if (
            not isinstance(node_id, str) or not re.fullmatch(r"N[1-9][0-9]*", node_id)
            or node_id in nodes
            or not isinstance(evidence_ids, list) or not evidence_ids
            or any(not isinstance(value, str) for value in evidence_ids)
            or not set(evidence_ids) <= set(labels)
            or used_labels.intersection(evidence_ids)
            or not isinstance(node.get("support_quote"), str)
            or not node["support_quote"].strip()
            or not isinstance(node.get("answer_component"), str)
            or not node["answer_component"].strip()
            or (
                "subject" in node
                and (
                    not isinstance(node["subject"], str)
                    or not node["subject"].strip()
                )
            )
        ):
            return "invalid_graph_nodes", {}
        source = _node_source(node, labels, by_id)
        if source == "mixed":
            return "invalid_graph_labels", {}
        selected_spans = [by_id[labels[label]] for label in evidence_ids]
        if source == "current":
            if not literal._valid_current_context_bundle(selected_spans):
                return "invalid_graph_context_bundle", {}
        # Dense retrieval returns a bounded raw-session window. A preceding
        # historical turn may itself be a complete answer-bearing fact even
        # when it was originally included to contextualize the following hit.
        # Permit that singleton exact turn; coreferential text is still caught
        # by the support/component contract. Multi-turn nodes must remain an
        # exact marked bundle. The immutable current anchor stays strict.
        elif len(selected_spans) > 1 and not literal._valid_historical_context_bundle(
            selected_spans
        ):
            return "invalid_graph_context_bundle", {}
        nodes[node_id] = {**node, "source_kind": source}
        used_labels.update(evidence_ids)
    current_node_ids = {
        node_id for node_id, node in nodes.items()
        if node["source_kind"] == "current"
    }
    historical_node_ids = set(nodes) - current_node_ids
    if not current_node_ids or not historical_node_ids:
        return "graph_requires_current_and_historical_nodes", {}
    edge_pairs: set[tuple[str, str]] = set()
    edges: list[dict] = []
    for edge in raw_edges:
        if not isinstance(edge, dict) or set(edge) != {
            "from_node", "to_node", "relation_kind", "shared_scope"
        }:
            return "invalid_graph_edges", {}
        left, right = edge.get("from_node"), edge.get("to_node")
        pair = tuple(sorted((str(left), str(right))))
        if (
            left not in nodes or right not in nodes or left == right
            or pair in edge_pairs
            or edge.get("relation_kind") not in literal.LITERAL_RELATION_KINDS
            or not isinstance(edge.get("shared_scope"), str)
            or not edge["shared_scope"].strip()
        ):
            return "invalid_graph_edges", {}
        edge_pairs.add(pair)
        edges.append(dict(edge))
    if not _connected(set(nodes), edges):
        return "graph_not_connected", {}
    node_order = _topological_order(set(nodes), edges)
    if node_order is None:
        return "graph_contains_cycle", {}
    outgoing_nodes = {edge["from_node"] for edge in edges}
    sink_nodes = set(nodes) - outgoing_nodes
    # Chronology gives edges a direction, but a valid aggregation can have
    # several current-session answer nodes. Every terminal must therefore be a
    # current node; requiring one arbitrarily selected current sink erased such
    # graphs without adding any semantic guarantee.
    if not sink_nodes or not sink_nodes <= current_node_ids:
        return "graph_requires_current_terminal_sink", {}
    # Each edge is checked by the existing extractive pair contract.  This
    # deliberately does not prove semantic validity; the hidden model audit
    # still has to recover every edge independently.
    edge_literal_plans = []
    node_subjects: dict[str, str] = {}
    for edge_index, edge in enumerate(edges, 1):
        status, edge_plan = _edge_as_literal_plan(edge, nodes, spans, labels)
        if status != "planned":
            return f"edge_{edge_index}_{status}", {}
        edge_literal_plans.append(edge_plan)
        for node_id, key in (
            (edge["from_node"], "historical_subject"),
            (edge["to_node"], "current_subject"),
        ):
            subject = edge_plan[key]
            if node_id in node_subjects and node_subjects[node_id] != subject:
                return "graph_node_subject_inconsistent", {}
            node_subjects[node_id] = subject
    components = [nodes[node_id]["answer_component"].strip() for node_id in node_order]
    normalized_components = [literal._normalized_text(value) for value in components]
    unique_components: dict[str, str] = {}
    for normalized, component in zip(normalized_components, components):
        unique_components.setdefault(normalized, component)
    answer_values = list(unique_components.values())
    answer = "; ".join(answer_values)
    selected_labels = [
        label for node_id in node_order for label in nodes[node_id]["evidence_ids"]
    ]
    selected_ids = [labels[label] for label in selected_labels]
    node_groups = [
        {
            "node_id": node_id,
            "span_ids": [labels[label] for label in nodes[node_id]["evidence_ids"]],
            "answer_component": nodes[node_id]["answer_component"].strip(),
        }
        for node_id in node_order
    ]
    normalized_nodes = [
        {**nodes[node_id], "subject": node_subjects[node_id]}
        for node_id in node_order
    ]
    return "planned", {
        **obj,
        "nodes": normalized_nodes,
        "edges": edges,
        "edge_literal_plans": edge_literal_plans,
        "answer": answer,
        "semantic_endpoint_arity": len(nodes),
        "answer_value_arity": len(answer_values),
        "selected_evidence_labels": selected_labels,
        "selected_evidence_ids": selected_ids,
        "selected_spans": [by_id[span_id] for span_id in selected_ids],
        "node_groups": node_groups,
    }


def parse_graph_node_candidates(
    raw: str, spans: list[dict], *, max_historical: Optional[int] = None,
) -> tuple[str, dict[str, Any]]:
    """Validate extracted nodes independently of any semantic edge decision.

    Each historical candidate is checked separately so one malformed candidate
    cannot erase other literal facts from the same dense hit set.  A temporary
    edge exercises the existing quote/provenance/component contracts only; it
    is never retained as a semantic judgment.
    """
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_node_json", {}
    if not isinstance(obj, dict) or set(obj) != {
        "current_node", "historical_nodes"
    }:
        return "invalid_graph_node_schema", {}
    current = obj.get("current_node")
    historical = obj.get("historical_nodes")
    base_node_fields = {"evidence_ids", "support_quote", "answer_component"}
    allowed_node_fields = (base_node_fields, base_node_fields | {"subject"})
    if (
        not isinstance(current, dict) or set(current) not in allowed_node_fields
        or not isinstance(historical, list)
        or (max_historical is not None and len(historical) > max_historical)
    ):
        return "invalid_graph_node_schema", {}

    accepted, rejected = [], []
    for index, candidate in enumerate(historical):
        if not isinstance(candidate, dict) or set(candidate) not in allowed_node_fields:
            rejected.append({"index": index, "status": "invalid_graph_node_schema"})
            continue
        wire = {
            "decision": "compose",
            "nodes": [
                {"node_id": "N1", **candidate},
                {"node_id": "N2", **current},
            ],
            "edges": [{
                "from_node": "N1", "to_node": "N2",
                # This placeholder is used only to invoke deterministic node
                # contracts. It is discarded before model edge discovery.
                "relation_kind": "explicit_causal_chain",
                "shared_scope": "pending relationship discovery",
            }],
        }
        status, mechanical = parse_graph_plan(
            json.dumps(wire, ensure_ascii=False), spans, max_nodes=2,
        )
        if status != "planned":
            rejected.append({"index": index, "status": status})
            continue
        accepted.append({
            "index": index,
            "historical_node": mechanical["nodes"][0],
            "current_node": mechanical["nodes"][1],
        })
    if not accepted:
        return "no_valid_graph_node_pairs", {
            "candidate_count": len(historical), "rejected": rejected,
        }
    return "graph_nodes_extracted", {
        "candidate_count": len(historical),
        "candidates": accepted,
        "rejected": rejected,
    }


def parse_graph_edge_verdict(
    raw: str, earlier_node: dict, later_node: dict,
) -> tuple[str, dict[str, str]]:
    """Parse a model semantic verdict; code checks serialization and witnesses."""
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_edge_json", {}
    if not isinstance(obj, dict):
        return "invalid_graph_edge_schema", {}
    if obj.get("decision") == "not_linked":
        if set(obj) == {"decision", "reason"} and isinstance(obj.get("reason"), str):
            return "edge_not_linked", {
                "decision": "not_linked", "reason": obj["reason"].strip(),
            }
        return "invalid_graph_edge_schema", {}
    required = {
        "decision", "relation_kind", "shared_scope",
        "earlier_witness", "later_witness",
    }
    if (
        set(obj) != required or obj.get("decision") != "linked"
        or obj.get("relation_kind") not in literal.LITERAL_RELATION_KINDS
        or any(not isinstance(obj.get(key), str) or not obj[key].strip()
               for key in required - {"decision"})
    ):
        return "invalid_graph_edge_schema", {}
    earlier_quote = earlier_node.get("support_quote", "")
    later_quote = later_node.get("support_quote", "")
    if not literal.extractive_phrase_occurs(obj["earlier_witness"], earlier_quote):
        return "graph_edge_earlier_witness_not_extractive", {}
    if not literal.extractive_phrase_occurs(obj["later_witness"], later_quote):
        return "graph_edge_later_witness_not_extractive", {}
    normalized_scope = literal._normalized_text(obj["shared_scope"])
    if normalized_scope in {
        "...", "scope", "shared scope", "specific scope",
        "specific bilateral scope", "actual scope", "concrete scope",
    }:
        return "graph_edge_scope_is_generic", {}
    # Semantic scope identity deliberately remains a model judgment. Code has
    # already proved that both relation witnesses are verbatim substrings of
    # their own immutable records; requiring shared tokens here would erase
    # valid bridges such as football/basketball -> sports played or an explicit
    # country/city refinement. The independent challenge and hidden Gate-MH
    # composition calls must both recover the semantic bridge.
    return "edge_linked", {
        key: str(obj[key]).strip() for key in required
    }


def parse_graph_edge_list_verdict(
    raw: str, node_by_id: dict[str, dict],
) -> tuple[str, dict[str, Any]]:
    """Parse a list-output discovery response against known, pre-labeled nodes.

    Unlike ``parse_graph_edge_verdict`` (one call, one pair, decision required
    either way), an omitted pair here silently means not_linked -- the model
    only reports pairs it judges linked. Each entry is checked independently
    with the identical code-side contracts ``parse_graph_edge_verdict`` uses
    (allowed relation_kind, extractive witnesses, non-generic shared_scope) so
    one malformed entry cannot smuggle an ungrounded edge past the others.
    """
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_edge_list_json", {}
    if not isinstance(obj, list):
        return "invalid_graph_edge_list_schema", {}
    required = {
        "from_node", "to_node", "relation_kind", "shared_scope",
        "earlier_witness", "later_witness",
    }
    accepted, rejected = [], []
    seen_pairs: set[tuple[str, str]] = set()
    for index, entry in enumerate(obj):
        if (
            not isinstance(entry, dict) or set(entry) != required
            or any(not isinstance(entry.get(key), str) or not entry[key].strip()
                   for key in required)
        ):
            rejected.append({"index": index, "status": "invalid_graph_edge_list_entry"})
            continue
        from_id, to_id = entry["from_node"], entry["to_node"]
        if (
            from_id not in node_by_id or to_id not in node_by_id
            or from_id == to_id
            or (from_id, to_id) in seen_pairs
            or entry["relation_kind"] not in literal.LITERAL_RELATION_KINDS
        ):
            rejected.append({"index": index, "status": "invalid_graph_edge_list_entry"})
            continue
        earlier_quote = node_by_id[from_id].get("support_quote", "")
        later_quote = node_by_id[to_id].get("support_quote", "")
        if not literal.extractive_phrase_occurs(entry["earlier_witness"], earlier_quote):
            rejected.append({
                "index": index, "status": "graph_edge_earlier_witness_not_extractive",
            })
            continue
        if not literal.extractive_phrase_occurs(entry["later_witness"], later_quote):
            rejected.append({
                "index": index, "status": "graph_edge_later_witness_not_extractive",
            })
            continue
        normalized_scope = literal._normalized_text(entry["shared_scope"])
        if normalized_scope in {
            "...", "scope", "shared scope", "specific scope",
            "specific bilateral scope", "actual scope", "concrete scope",
        }:
            rejected.append({"index": index, "status": "graph_edge_scope_is_generic"})
            continue
        seen_pairs.add((from_id, to_id))
        accepted.append({
            "from_node": from_id, "to_node": to_id,
            "relation_kind": entry["relation_kind"].strip(),
            "shared_scope": entry["shared_scope"].strip(),
            "earlier_witness": entry["earlier_witness"].strip(),
            "later_witness": entry["later_witness"].strip(),
        })
    return "graph_edge_list_parsed", {
        "proposed_count": len(obj), "edges": accepted, "rejected": rejected,
    }


def parse_graph_edge_necessity(raw: str) -> tuple[str, dict[str, str]]:
    """Parse the independent two-sided necessity decision."""
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_edge_necessity_json", {}
    if (
        not isinstance(obj, dict)
        or set(obj) != {"decision", "reason"}
        or obj.get("decision") not in {"necessary", "not_necessary"}
        or not isinstance(obj.get("reason"), str)
        or not obj["reason"].strip()
    ):
        return "invalid_edge_necessity_schema", {}
    status = (
        "edge_necessary"
        if obj["decision"] == "necessary" else "edge_not_necessary"
    )
    return status, {
        "decision": obj["decision"], "reason": obj["reason"].strip(),
    }


def build_discovered_two_node_plan(
    earlier_node: dict, later_node: dict, verdict: dict, spans: list[dict],
) -> tuple[str, dict[str, Any]]:
    """Materialize an independently discovered edge through all graph contracts."""
    if verdict.get("decision") != "linked":
        return "edge_not_linked", {}
    wire = {
        "decision": "compose",
        "nodes": [
            {"node_id": "N1", **{
                key: earlier_node[key] for key in (
                    "evidence_ids", "support_quote", "answer_component"
                )
            }},
            {"node_id": "N2", **{
                key: later_node[key] for key in (
                    "evidence_ids", "support_quote", "answer_component"
                )
            }},
        ],
        "edges": [{
            "from_node": "N1", "to_node": "N2",
            "relation_kind": verdict["relation_kind"],
            "shared_scope": verdict["shared_scope"],
        }],
    }
    return parse_graph_plan(json.dumps(wire, ensure_ascii=False), spans, max_nodes=2)


def graph_edge_endpoint_spans(plan: dict, spans: list[dict]) -> list[list[dict]]:
    """Return one exact two-clause projection for each graph edge."""
    del spans  # edge literal plans already retain immutable source provenance
    return [
        literal.composition_endpoint_spans(edge_plan, edge_plan["selected_spans"])
        for edge_plan in plan.get("edge_literal_plans", [])
    ]


def semantic_node_ablation_views(
    plan: dict, selected_spans: list[dict],
) -> list[dict[str, Any]]:
    """Remove one semantic node at a time, including its context provenance.

    Raw citation leave-one-out is wrong for coreferential bundles: removing an
    antecedent alone tests grammar, while retaining it alone can look like an
    extra hop.  Necessity belongs to the answer-bearing semantic node, so every
    provenance span assigned to that node is ablated atomically.
    """
    views = []
    for group in plan.get("node_groups", []):
        removed_ids = {str(value) for value in group.get("span_ids", [])}
        views.append({
            "removed_node_id": str(group["node_id"]),
            "removed_span_ids": sorted(removed_ids),
            "remaining_spans": [
                span for span in selected_spans
                if str(span.get("span_id", "")) not in removed_ids
            ],
        })
    return views


def graph_format_prompt(plan: dict, spans: list[dict]) -> list[dict]:
    del spans  # provenance timestamps are intentionally hidden from the formatter
    public_nodes = []
    answer_groups: dict[str, str] = {}
    for node in plan["nodes"]:
        normalized_answer = literal._normalized_text(node["answer_component"])
        answer_group = answer_groups.setdefault(
            normalized_answer, f"A{len(answer_groups) + 1}"
        )
        component_tokens = str(node["answer_component"]).split()
        component_pattern = r"\s+".join(
            re.escape(token) for token in component_tokens
        )
        redacted_claim = (
            re.sub(
                rf"(?<!\w){component_pattern}(?!\w)",
                f"[{answer_group}]",
                str(node["support_quote"]),
                count=1,
                flags=re.I,
            )
            if component_pattern else str(node["support_quote"])
        )
        public_nodes.append({
            "node_id": node["node_id"],
            "subject": node["subject"],
            "answer_group": answer_group,
            "value_redacted_claim": redacted_claim,
        })
    public_graph = {
        "nodes": public_nodes,
        "edges": plan["edges"],
        "answer_value_arity": len(answer_groups),
    }
    return [
        {"role": "system", "content": GRAPH_FORMAT_SYSTEM},
        {"role": "user", "content": GRAPH_FORMAT_TEMPLATE.format(
            public_graph=json.dumps(public_graph, ensure_ascii=False),
        )},
    ]


def graph_format_repair_prompt(
    plan: dict, spans: list[dict], *, failure: str, attempt: int = 1,
) -> list[dict]:
    messages = graph_format_prompt(plan, spans)
    messages[-1]["content"] += (
        f"\n\nREPAIR PASS {attempt}: The previous question failed `{failure}`. "
        "Keep the approved nodes, edges, subjects, scopes, and number of answer "
        "slots unchanged. Rewrite only the question and return the one-field JSON."
    )
    return messages


def graph_question_contract_violation(question: str, plan: dict) -> Optional[str]:
    # The public graph's own value_redacted_claim uses `[A1]`-style tokens as
    # an internal marker (see graph_format_prompt) for the formatter to
    # replace with natural empty-slot phrasing. Found 2026-08-31: a live
    # audit sample showed these tokens leaking verbatim into the returned
    # question ("How do Gina's [A1] and Jon's [A2] connect...") -- this
    # check previously only looked for copied private answer VALUES, never
    # for the formatter's own placeholder tokens, so this exact failure mode
    # reached the generic downstream gate_format check instead of being
    # caught and retried here within the graph pipeline's own repair loop.
    if re.search(r"\[[AN]\d+\]", question):
        return "question_leaks_placeholder_token"
    normalized_question = literal._normalized_text(question)
    components = [str(node["answer_component"]) for node in plan["nodes"]]
    for component in components:
        normalized = literal._normalized_text(component)
        if normalized and re.search(
            rf"(?<!\w){re.escape(normalized)}(?!\w)", normalized_question
        ):
            return "question_copies_answer_component"
    # The graph formatter never sees private answer values. Token overlap can
    # therefore be a legitimate public category or paraphrase (``game`` for
    # football/basketball), not proof of leakage. Exact phrase copying remains
    # a deterministic violation; semantic leakage is checked by Gate A.
    return None


def parse_graph_formatted_question(
    raw: str, plan: dict,
) -> tuple[str, Optional[str]]:
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_formatter_json", None
    if not isinstance(obj, dict) or set(obj) != {"question"}:
        return "invalid_formatter_schema", None
    question = obj.get("question")
    if not isinstance(question, str) or not question.strip():
        return "invalid_formatted_question", None
    question = question.strip()
    violation = graph_question_contract_violation(question, plan)
    return (violation, None) if violation else ("parsed", question)


def node_retry_prompt(task: dict, failure: str) -> list[dict]:
    """Serialization-only recovery for a failed node-extraction response.

    Shared by the offline probe (examples/memsp/probe_multihop_graph_
    discovery.py) and MemSPRayTrainer's online graph-generation path so both
    retry a contract failure identically.
    """
    messages = graph_node_prompt(task["spans"])
    messages[-1]["content"] += (
        f"\n\nCONTRACT RECOVERY: The previous extraction failed `{failure}`. "
        "The semantic analysis was already attempted. Do not produce another extended analysis. "
        "Serialize the unchanged records compactly: keep valid atomic facts, remove malformed "
        "candidates, and return only the required JSON object."
    )
    return messages


def edge_retry_prompt(task: dict, failure: str, *, challenge: bool) -> list[dict]:
    """Serialization-only recovery for a failed edge-discovery/challenge response."""
    messages = graph_edge_prompt(
        task["earlier_node"], task["later_node"], task["spans"],
        challenge=challenge,
    )
    messages[-1]["content"] += (
        f"\n\nSERIALIZATION RECOVERY: The previous output failed `{failure}`. "
        "Judge the same two immutable records once and return only one of the exact JSON "
        "objects. Do not assume that the earlier verdict was linked."
    )
    return messages


def parse_edge_result(task: dict, result: dict) -> tuple[str, dict]:
    """Parse one edge-discovery/challenge generation result into (status, verdict)."""
    if not result.get("ok"):
        return "edge_request_error", {}
    return parse_graph_edge_verdict(
        result.get("raw", ""), task["earlier_node"], task["later_node"],
    )
