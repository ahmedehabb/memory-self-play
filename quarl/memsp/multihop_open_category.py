"""Open-vocabulary category grouping for real-shaped multi-hop questions.

Why this module exists (see program.md's LoCoMo multi-hop audit): the
existing ``multihop_graph``/``multihop_literal`` relation-discovery pipeline
asks a model to classify an edge into a fixed, human-authored taxonomy
(``LITERAL_RELATION_KINDS``) and then adversarially re-verify that
classification with two more model calls (challenge + necessity). Measured
against what the trainer actually produced, that pipeline lands almost
entirely on ``state_progression``/``plan_to_outcome`` (59%/29% of generated
multi-hop edges) while real LoCoMo's actual 2-evidence multi-hop questions
(47.9% of all real multi-hop questions, the largest single bucket) are
dominated by same-subject aggregation (~75%) and cross-subject comparison
(~16%) -- both of which the taxonomy already has a correctly-scoped label
for: ``semantic_category_aggregation`` is defined in
``multihop_literal.SEARCH_TEMPLATE`` as "a distinct earlier member/value of
the same precise answer category, without claiming the reports are one
event or a change" -- nothing in that definition requires the two endpoints
to share a subject, so it already covers both the real "what are X's
favorite Y and Z" pattern and the real "who prefers Y, A or B" pattern.

What was missing was not a taxonomy label; it was a way to RECOGNIZE that
two extracted facts belong to the same category without paying for three
LLM calls (discover/challenge/necessity) per candidate pair, and without
inventing a new hand-authored heuristic to do it. This module closes that
gap the same way the rest of the pipeline already closes it elsewhere: by
reusing the dense encoder already used for retrieval and writer-memory
ranking (``quarl.tool.memory_server.DenseEncoder``, see
``multihop_literal.RawSessionDenseRetriever`` and
``stage2_prompts.WriterMemoryDenseRetriever``) to compare an open-vocabulary
``category`` label the SAME node-extraction call already proposes for every
fact -- free text written by the model under the same verbatim-grounding
discipline as ``subject``/``support_quote``/``answer_component`` in
``multihop_graph.GRAPH_NODE_TEMPLATE``, never chosen from a fixed list.

Two facts join one group when their category embeddings clear a similarity
threshold under that encoder. This is a mechanical, provable check given
the embeddings (exact-threshold comparison, no keyword list, no regex, no
hand-authored stoplist) -- grouping REPLACES relation discovery for this
subset of questions rather than adding a new gate on top of it: it removes
three LLM calls per candidate pair and asks the (still fully model-authored)
category label to do the work a model already had to do implicitly to
answer "is this the same kind of fact" during discover/challenge/necessity.

Everything downstream of grouping -- node/quote/evidence-bundle validation,
graph connectivity, topological/sink checks, subject-consistency checks,
and the natural-language compose step -- reuses ``multihop_graph``'s
existing, already-proven machinery unchanged
(``graph.parse_graph_plan``, ``graph.graph_format_prompt``,
``multihop_graph.GRAPH_FORMAT_TEMPLATE``'s anti-stapling phrasing guidance).
Nothing here is a new judge, a new hard-coded relation, or a new gate that
can silently reject a model action: a category that fails to clear the
similarity threshold simply does not form a group, exactly the way a
low-similarity retrieval hit is simply not returned elsewhere in this
codebase.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from quarl.memsp import multihop_graph as graph
from quarl.memsp import multihop_literal as literal

GRAPH_OPEN_CATEGORY_NODE_SYSTEM = graph.GRAPH_NODE_SYSTEM

GRAPH_OPEN_CATEGORY_NODE_TEMPLATE = """Extract answer-bearing atomic facts before any multi-hop relation is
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
NEVER extract a node from a turn whose answer-bearing content is a `[shared photo: ...]` caption or
a bare photo-sharing utterance ("Here's a pic of...", "Sharing this photo...", "Attached is..."): the
caption describes only what an image shows, not a fact the speaker asserted about themselves, and a
photo turn's surrounding sentence is eligible only when IT ALONE (with the photo tag removed) already
states a complete private fact needing no image content to be understood. Do not decide whether any
two nodes are related. Dense retrieval rank and topical similarity are not evidence of a relationship.

For every node:
- subject is the person or entity whose fact/value the node asserts. For a first-person claim use
  the speaker; for a third-party claim use that explicitly named third party rather than the speaker;
- category is a short (2-5 word) open-ended noun phrase naming what KIND of value this fact reports
  -- for example "job", "weekend plan", "favorite book genre", "pet" -- independent of who holds the
  value or what the value itself is. Two facts belong to the same category when they would both
  answer one "what is the CATEGORY of ..." question, even for different people or different points
  in time. Make the category as PRECISE and narrow as the fact supports, never a broad life theme:
  "military aptitude test outcome" is a category, "personal achievement" is not; "weekend hiking
  plan" is a category, "activity" is not. When unsure, prefer the narrower phrasing -- a category so
  broad that many unrelated facts in this conversation would technically qualify is a defect, not a
  feature. Do not choose category from a fixed list and do not describe the relationship between
  nodes; name only what this one fact, alone, is an instance of. Never let category leak the value
  itself (e.g. category for "works as a nurse" is "job", not "nursing");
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
{{"current_node":{{"subject":"...","category":"...","evidence_ids":["E..."],"support_quote":"...",
"answer_component":"..."}},"historical_nodes":[
{{"subject":"...","category":"...","evidence_ids":["E..."],"support_quote":"...",
"answer_component":"..."}}
]}}

An empty historical_nodes list is valid. Return one JSON object only."""


def graph_open_category_node_prompt(
    spans: list[dict], *, max_historical: Optional[int] = None,
) -> list[dict]:
    """Extract atomic candidates plus an open-vocabulary category label.

    Mirrors ``multihop_graph.graph_node_prompt`` exactly except for the added
    ``category`` field; see that function for the labeling/selection logic
    this reuses verbatim.
    """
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
        {"role": "system", "content": GRAPH_OPEN_CATEGORY_NODE_SYSTEM},
        {"role": "user", "content": GRAPH_OPEN_CATEGORY_NODE_TEMPLATE.format(
            selected_current_fact=selected_fact,
            current=current,
            historical=historical,
            max_historical=max_historical,
            valid_current_labels=", ".join(current_labels),
            valid_historical_labels=", ".join(historical_labels),
        )},
    ]


def parse_open_category_node_candidates(
    raw: str, spans: list[dict], *, max_historical: Optional[int] = None,
) -> tuple[str, dict[str, Any]]:
    """Validate extracted nodes and their category labels.

    Reuses ``graph.parse_graph_plan``'s node/quote/evidence-bundle contract
    for every (historical, current) pair via the same synthetic-wire trick
    ``multihop_graph.parse_graph_node_candidates`` uses -- a placeholder
    relation_kind exercises deterministic node contracts only and is
    discarded before any grouping happens. Unlike that function, every
    validated node keeps its own ``category`` string so grouping can run
    across the WHOLE candidate set at once, not just pairwise.
    """
    try:
        obj = json.loads(literal._strip_leading_think(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_graph_node_json", {}
    if not isinstance(obj, dict) or set(obj) != {"current_node", "historical_nodes"}:
        return "invalid_graph_node_schema", {}
    current = obj.get("current_node")
    historical = obj.get("historical_nodes")
    base_node_fields = {"evidence_ids", "support_quote", "answer_component", "category"}
    allowed_node_fields = (base_node_fields, base_node_fields | {"subject"})
    if (
        not isinstance(current, dict) or set(current) not in allowed_node_fields
        or not isinstance(historical, list)
        or (max_historical is not None and len(historical) > max_historical)
    ):
        return "invalid_graph_node_schema", {}

    def _split_category(node: dict) -> tuple[dict, str]:
        core = {key: value for key, value in node.items() if key != "category"}
        category = str(node.get("category", "")).strip()
        return core, category

    current_core, current_category = _split_category(current)
    if not current_category:
        return "invalid_graph_node_schema", {}

    accepted, rejected = [], []
    for index, candidate in enumerate(historical):
        if not isinstance(candidate, dict) or set(candidate) not in allowed_node_fields:
            rejected.append({"index": index, "status": "invalid_graph_node_schema"})
            continue
        candidate_core, candidate_category = _split_category(candidate)
        if not candidate_category:
            rejected.append({"index": index, "status": "empty_category"})
            continue
        wire = {
            "decision": "compose",
            "nodes": [
                {"node_id": "N1", **candidate_core},
                {"node_id": "N2", **current_core},
            ],
            "edges": [{
                "from_node": "N1", "to_node": "N2",
                # Placeholder only, to invoke deterministic node contracts;
                # discarded before grouping. See parse_graph_node_candidates.
                "relation_kind": "semantic_category_aggregation",
                "shared_scope": candidate_category or current_category,
            }],
        }
        status, mechanical = graph.parse_graph_plan(
            json.dumps(wire, ensure_ascii=False), spans, max_nodes=2,
        )
        if status != "planned":
            rejected.append({"index": index, "status": status})
            continue
        historical_node = dict(mechanical["nodes"][0])
        historical_node["category"] = candidate_category
        current_node_out = dict(mechanical["nodes"][1])
        current_node_out["category"] = current_category
        accepted.append({
            "index": index,
            "historical_node": historical_node,
            "current_node": current_node_out,
        })
    if not accepted:
        return "no_valid_graph_node_pairs", {
            "candidate_count": len(historical), "rejected": rejected,
        }
    return "graph_nodes_extracted", {
        "candidate_count": len(historical),
        # Every accepted pair carries the SAME normalized current_node (only
        # its subject can vary run to run through the edge-plan default-fill
        # in multihop_literal.parse_plan); expose it once at the top level so
        # callers group across the full candidate set without re-deriving it.
        "current_node": accepted[0]["current_node"],
        "candidates": accepted,
        "rejected": rejected,
    }


def group_by_category(
    current_category: str,
    historical_nodes: list[dict],
    encoder,
    *,
    similarity_threshold: float = 0.78,
    max_group_size: Optional[int] = 3,
) -> list[dict]:
    """Select historical nodes whose category matches the current node's.

    Pure code: no relation is discovered or asserted by a model call here.
    ``historical_nodes`` items need a ``category`` key (plus whatever other
    fields the caller wants preserved through selection). Matches are
    ranked by similarity, highest first, and capped at ``max_group_size``
    when given -- this bounds how many endpoints one question can request,
    the same role ``max_historical`` already plays for the discovery
    architecture, not a semantic judgment about which matches are "real".

    Defaults calibrated 2026-09-01 against a live probe over real LoCoMo
    candidate sets (see program.md): 0.72/uncapped let thematically-related
    but not-really-one-category facts through (five loosely related
    "volunteer work impact" quotes composed into one unnatural stapled
    question); 0.78/3 tracks real LoCoMo's own evidence-count distribution,
    where 2-evidence questions are the largest single bucket (47.9%) and
    the mass past 3 tapers off sharply.

    Two accepted nodes citing an overlapping evidence span cannot both enter
    one graph -- ``graph.parse_graph_plan`` already rejects that as
    ``invalid_graph_nodes`` (an evidence label belongs to at most one
    semantic node). Rather than let a good match get silently thrown away
    together with a colliding lower-similarity one when the caller finds
    out at plan-build time, resolve the collision here, deterministically,
    by keeping only the higher-similarity node of any pair that shares an
    evidence id.
    """
    if not historical_nodes:
        return []
    categories = [current_category] + [
        str(node.get("category", "")) for node in historical_nodes
    ]
    vectors = encoder.encode(categories)
    vectors = vectors.tolist() if hasattr(vectors, "tolist") else list(vectors)
    current_vector = vectors[0]
    scored = [
        (float(sum(a * b for a, b in zip(current_vector, vectors[index + 1]))), node)
        for index, node in enumerate(historical_nodes)
    ]
    matched = [
        (score, node) for score, node in scored if score >= similarity_threshold
    ]
    matched.sort(key=lambda pair: pair[0], reverse=True)
    selected: list[tuple[float, dict]] = []
    used_evidence_ids: set[str] = set()
    for score, node in matched:
        node_evidence_ids = set(map(str, node.get("evidence_ids") or []))
        if node_evidence_ids & used_evidence_ids:
            continue
        selected.append((score, node))
        used_evidence_ids |= node_evidence_ids
        if max_group_size is not None and len(selected) >= max_group_size:
            break
    return [node for _score, node in selected]


def build_category_aggregation_plan(
    current_node: dict,
    matched_historical_nodes: list[dict],
    spans: list[dict],
) -> tuple[str, dict[str, Any]]:
    """Wire a validated star-shaped aggregation/comparison graph.

    All matched historical nodes point at the single current node (the
    graph's required sink, per ``graph.parse_graph_plan``); relation_kind is
    always ``semantic_category_aggregation``, which
    ``multihop_literal.SEARCH_TEMPLATE`` already defines without requiring a
    shared subject -- so this one label covers both the real same-subject
    aggregation pattern and the real cross-subject comparison pattern.
    ``shared_scope`` is the current node's own model-written category text:
    by construction (see the node-extraction prompt) that names a KIND of
    value, never the value itself, so it is safe to expose as the public
    link the way ``GRAPH_PLAN_TEMPLATE`` already requires.
    """
    if not matched_historical_nodes:
        raise ValueError("build_category_aggregation_plan needs at least one match")
    node_fields = {"evidence_ids", "support_quote", "answer_component", "subject"}

    def _core(node: dict) -> dict:
        return {key: node[key] for key in node_fields if key in node}

    nodes = []
    edges = []
    for index, historical_node in enumerate(matched_historical_nodes, 1):
        node_id = f"N{index}"
        nodes.append({"node_id": node_id, **_core(historical_node)})
        edges.append({
            "from_node": node_id,
            "to_node": f"N{len(matched_historical_nodes) + 1}",
            "relation_kind": "semantic_category_aggregation",
            "shared_scope": str(current_node.get("category", "")).strip(),
        })
    current_id = f"N{len(matched_historical_nodes) + 1}"
    nodes.append({"node_id": current_id, **_core(current_node)})
    wire = {"decision": "compose", "nodes": nodes, "edges": edges}
    return graph.parse_graph_plan(
        json.dumps(wire, ensure_ascii=False), spans,
        max_nodes=len(matched_historical_nodes) + 1,
    )


def open_category_node_retry_prompt(spans: list[dict], failure: str) -> list[dict]:
    """Serialization-only recovery for a failed node-extraction response.

    Mirrors multihop_graph.node_retry_prompt exactly, calling
    graph_open_category_node_prompt instead of graph_node_prompt -- the
    graph architecture's own retry helper is not reusable here since it
    hardcodes that call.
    """
    messages = graph_open_category_node_prompt(spans)
    messages[-1]["content"] += (
        f"\n\nCONTRACT RECOVERY: The previous extraction failed `{failure}`. "
        "The semantic analysis was already attempted. Do not produce another extended analysis. "
        "Serialize the unchanged records compactly: keep valid atomic facts, remove malformed "
        "candidates, and return only the required JSON object."
    )
    return messages
