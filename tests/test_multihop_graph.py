import json

from quarl.memsp.multihop_graph import (
    build_discovered_two_node_plan,
    graph_edge_endpoint_spans,
    graph_edge_list_prompt,
    graph_edge_necessity_prompt,
    graph_edge_prompt,
    graph_expansion_prompt,
    graph_format_prompt,
    graph_node_prompt,
    graph_question_contract_violation,
    parse_graph_edge_list_verdict,
    parse_graph_edge_verdict,
    parse_graph_edge_necessity,
    select_double_confirmed_edge_verdict,
    graph_plan_prompt,
    parse_graph_expansion,
    parse_graph_formatted_question,
    parse_graph_node_candidates,
    parse_graph_plan,
    semantic_node_ablation_views,
)
from quarl.memsp.multihop_literal import (
    extractive_phrase_occurs,
    relation_kinds_compatible,
    render_pair,
)
from quarl.memsp.multihop_graph_discovery import (
    candidate_edge_tasks,
    connected_graph_plans,
    node_uid,
)
from quarl.trainer.ppo.memsp_ray_trainer import parse_planned_multihop_candidate


def _spans():
    return [
        {
            "span_id": "s1:1", "session_id": "s1",
            "timestamp": "1 January 2024", "source_kind": "historical",
            "text": "Jon: I planned to find a space for my dance studio.",
            "retrieval_target": True,
        },
        {
            "span_id": "s2:1", "session_id": "s2",
            "timestamp": "1 February 2024", "source_kind": "historical",
            "text": "Jon: I found a space for my dance studio.",
            "retrieval_target": True,
        },
        {
            "span_id": "s3:1", "session_id": "s3",
            "timestamp": "1 March 2024", "source_kind": "current",
            "text": "Jon: I opened my dance studio.",
            "selected_anchor_fact": "I opened my dance studio.",
        },
    ]


def _three_node_plan():
    # Production labels current evidence first, then historical evidence.
    return {
        "decision": "compose",
        "nodes": [
            {
                "node_id": "N1", "evidence_ids": ["E2"],
                "support_quote": "I planned to find a space for my dance studio.",
                "answer_component": "planned to find a space for my dance studio",
            },
            {
                "node_id": "N2", "evidence_ids": ["E3"],
                "support_quote": "I found a space for my dance studio.",
                "answer_component": "found a space for my dance studio",
            },
            {
                "node_id": "N3", "evidence_ids": ["E1"],
                "support_quote": "I opened my dance studio.",
                "answer_component": "opened my dance studio",
            },
        ],
        "edges": [
            {
                "from_node": "N1", "to_node": "N2",
                "relation_kind": "plan_to_outcome",
                "shared_scope": "my dance studio",
            },
            {
                "from_node": "N2", "to_node": "N3",
                "relation_kind": "state_progression",
                "shared_scope": "my dance studio",
            },
        ],
    }


def test_graph_plan_accepts_three_connected_semantic_nodes():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    assert plan["semantic_endpoint_arity"] == 3
    assert len(plan["node_groups"]) == 3
    assert plan["selected_evidence_ids"] == ["s1:1", "s2:1", "s3:1"]
    assert len(graph_edge_endpoint_spans(plan, _spans())) == 2


def test_discovery_enumerates_historical_chain_and_materializes_three_nodes():
    spans = _spans()
    raw = _three_node_plan()
    historical_one = {**raw["nodes"][0], "source_kind": "historical"}
    historical_two = {**raw["nodes"][1], "source_kind": "historical"}
    current = {**raw["nodes"][2], "source_kind": "current"}
    for node in (historical_one, historical_two, current):
        node.pop("node_id")
    candidate_set = {
        "candidate_set_idx": 0,
        "stream_id": "stream",
        "session_index": 2,
        "window_id": "stream::k2j1",
        "spans": spans,
        "node_status": "graph_nodes_extracted",
        "node_extraction_parsed": {"candidates": [
            {"historical_node": historical_one, "current_node": current},
            {"historical_node": historical_two, "current_node": current},
        ]},
    }

    all_edges = candidate_edge_tasks([candidate_set])

    assert len(all_edges) == 3
    chain = []
    wanted = [
        (historical_one, historical_two, "plan_to_outcome"),
        (historical_two, current, "state_progression"),
    ]
    for edge_idx, (earlier, later, relation) in enumerate(wanted):
        edge = next(
            item for item in all_edges
            if item["earlier_node_uid"] == node_uid(earlier)
            and item["later_node_uid"] == node_uid(later)
        )
        edge["edge_idx"] = edge_idx
        edge["edge_verdict"] = {
            "decision": "linked", "relation_kind": relation,
            "shared_scope": "dance studio",
        }
        chain.append(edge)

    proposals, statuses = connected_graph_plans(chain)

    assert {proposal["plan"]["semantic_endpoint_arity"] for proposal in proposals} == {2, 3}
    three = next(
        proposal for proposal in proposals
        if proposal["plan"]["semantic_endpoint_arity"] == 3
    )
    assert len(three["source_edge_indices"]) == 2
    assert three["construction"] == "verified_connected_edge_graph"
    assert statuses["planned"] == 2


def _three_node_candidate_set():
    raw = _three_node_plan()
    historical_one = {**raw["nodes"][0], "source_kind": "historical"}
    historical_two = {**raw["nodes"][1], "source_kind": "historical"}
    current = {**raw["nodes"][2], "source_kind": "current"}
    for node in (historical_one, historical_two, current):
        node.pop("node_id")
    return {
        "candidate_set_idx": 0,
        "stream_id": "stream",
        "session_index": 2,
        "window_id": "stream::k2j1",
        "spans": _spans(),
        "node_status": "graph_nodes_extracted",
        "node_extraction_parsed": {"candidates": [
            {"historical_node": historical_one, "current_node": current},
            {"historical_node": historical_two, "current_node": current},
        ]},
    }, historical_one, historical_two, current


def test_ordered_window_nodes_matches_candidate_edge_tasks_ordering():
    from quarl.memsp.multihop_graph_discovery import ordered_window_nodes

    candidate_set, historical_one, historical_two, current = _three_node_candidate_set()
    ordered = ordered_window_nodes(candidate_set)

    assert [node_uid(node) for _uid, node in ordered] == [
        node_uid(historical_one), node_uid(historical_two), node_uid(current),
    ]
    # Same helper candidate_edge_tasks now delegates to -- pair count and
    # identities must stay exactly what they were before the refactor.
    all_edges = candidate_edge_tasks([candidate_set])
    assert len(all_edges) == 3


def test_graph_edge_list_prompt_labels_nodes_in_given_order():
    candidate_set, historical_one, historical_two, current = _three_node_candidate_set()
    labeled = [("N1", historical_one), ("N2", historical_two), ("N3", current)]

    messages = graph_edge_list_prompt(labeled, candidate_set["spans"])

    assert messages[0]["role"] == "system"
    body = messages[1]["content"]
    assert "RECORD N1:" in body and "RECORD N2:" in body and "RECORD N3:" in body
    assert historical_one["support_quote"] in body
    assert historical_two["support_quote"] in body
    assert current["support_quote"] in body
    # The answer_component field (the redactable value) must never leak into
    # a link-discovery prompt -- only support_quote is shown per record.
    assert "answer_component" not in body


def test_parse_graph_edge_list_verdict_accepts_valid_and_rejects_bad_entries():
    candidate_set, historical_one, historical_two, current = _three_node_candidate_set()
    node_by_label = {"N1": historical_one, "N2": historical_two, "N3": current}

    raw = json.dumps([
        {  # valid: extractive witnesses, allowed relation_kind, real scope
            "from_node": "N1", "to_node": "N2",
            "relation_kind": "plan_to_outcome", "shared_scope": "my dance studio",
            "earlier_witness": "planned to find a space",
            "later_witness": "found a space",
        },
        {  # invalid: witness is not an extractive substring of N2/N3
            "from_node": "N2", "to_node": "N3",
            "relation_kind": "state_progression", "shared_scope": "my dance studio",
            "earlier_witness": "found a space", "later_witness": "invented text",
        },
        {  # invalid: unknown node label
            "from_node": "N1", "to_node": "N9",
            "relation_kind": "plan_to_outcome", "shared_scope": "my dance studio",
            "earlier_witness": "planned to find a space", "later_witness": "opened",
        },
        {  # invalid: relation_kind not in the allowed vocabulary
            "from_node": "N1", "to_node": "N3",
            "relation_kind": "made_up_operator", "shared_scope": "my dance studio",
            "earlier_witness": "planned to find a space", "later_witness": "opened",
        },
        {  # invalid: generic placeholder shared_scope
            "from_node": "N2", "to_node": "N3",
            "relation_kind": "state_progression", "shared_scope": "specific scope",
            "earlier_witness": "found a space", "later_witness": "opened",
        },
    ])

    status, parsed = parse_graph_edge_list_verdict(raw, node_by_label)

    assert status == "graph_edge_list_parsed"
    assert parsed["proposed_count"] == 5
    assert len(parsed["edges"]) == 1
    accepted = parsed["edges"][0]
    assert accepted["from_node"] == "N1" and accepted["to_node"] == "N2"
    assert accepted["relation_kind"] == "plan_to_outcome"
    assert len(parsed["rejected"]) == 4


def test_parse_graph_edge_list_verdict_empty_list_is_valid():
    status, parsed = parse_graph_edge_list_verdict("[]", {})
    assert status == "graph_edge_list_parsed"
    assert parsed["edges"] == [] and parsed["rejected"] == []


def test_parse_graph_edge_list_verdict_rejects_non_list_top_level():
    status, _parsed = parse_graph_edge_list_verdict(
        '{"decision": "not_linked"}', {},
    )
    assert status == "invalid_graph_edge_list_schema"

    status, _parsed = parse_graph_edge_list_verdict("not json", {})
    assert status == "invalid_graph_edge_list_json"


def test_graph_plan_still_supports_two_nodes_as_minimum():
    raw = _three_node_plan()
    raw["nodes"].pop(1)
    raw["nodes"][1]["node_id"] = "N2"
    raw["edges"] = [{
        "from_node": "N1", "to_node": "N2",
        "relation_kind": "plan_to_outcome", "shared_scope": "my dance studio",
    }]
    status, plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "planned"
    assert plan["semantic_endpoint_arity"] == 2


def test_graph_allows_distinct_evidence_nodes_to_establish_same_value():
    raw = _three_node_plan()
    current = raw["nodes"][2]
    current["node_id"] = "N2"
    current["support_quote"] = "I still planned to find a space for my dance studio."
    current["answer_component"] = "planned to find a space for my dance studio"
    raw["nodes"] = [raw["nodes"][0], current]
    raw["edges"] = [{
        "from_node": "N1", "to_node": "N2",
        "relation_kind": "semantic_relation",
        "shared_scope": "plan maintained across both reports",
    }]
    spans = _spans()
    spans[2]["text"] = "Jon: I still planned to find a space for my dance studio."
    spans[2]["selected_anchor_fact"] = (
        "I still planned to find a space for my dance studio."
    )
    status, parsed = parse_graph_plan(json.dumps(raw), spans)
    assert status == "planned"
    assert parsed["answer_value_arity"] == 1
    assert parsed["answer"] == "planned to find a space for my dance studio"
    prompt = graph_format_prompt(parsed, spans)[-1]["content"]
    assert prompt.count('"answer_group": "A1"') == 2


def test_graph_node_list_order_is_not_treated_as_chronology():
    raw = _three_node_plan()
    raw["nodes"] = [raw["nodes"][2], raw["nodes"][0], raw["nodes"][1]]
    status, plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "planned"
    assert [node["node_id"] for node in plan["nodes"]] == ["N1", "N2", "N3"]


def test_graph_requires_current_node_as_topological_sink():
    raw = _three_node_plan()
    raw["edges"][-1] = {
        "from_node": "N3", "to_node": "N2",
        "relation_kind": "state_progression", "shared_scope": "my dance studio",
    }
    status, _plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "graph_requires_current_terminal_sink"


def test_graph_rejects_directed_cycle_independent_of_node_list_order():
    raw = _three_node_plan()
    raw["edges"].append({
        "from_node": "N3", "to_node": "N1",
        "relation_kind": "state_progression", "shared_scope": "my dance studio",
    })
    status, _plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "graph_contains_cycle"


def test_graph_rejects_disconnected_padding_node():
    raw = _three_node_plan()
    raw["edges"] = raw["edges"][:1]
    status, _plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "graph_not_connected"


def test_graph_rejects_reusing_one_citation_as_two_hops():
    raw = _three_node_plan()
    raw["nodes"][1]["evidence_ids"] = ["E2"]
    status, _plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status == "invalid_graph_nodes"


def test_graph_rejects_duplicate_answer_nodes():
    raw = _three_node_plan()
    raw["nodes"][1]["support_quote"] = raw["nodes"][0]["support_quote"]
    raw["nodes"][1]["answer_component"] = raw["nodes"][0]["answer_component"]
    status, _plan = parse_graph_plan(json.dumps(raw), _spans())
    assert status.startswith("edge_1_")


def test_graph_formatter_defers_possessive_paraphrase_leakage_to_gate_a():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    status, question = parse_graph_formatted_question(
        json.dumps({"question": "What did Jon plan before he opened his dance studio?"}),
        plan,
    )
    # ``opened my`` -> ``opened his`` is a semantic rewrite. A token rule that
    # catches it also rejects legitimate public paraphrases, so Gate A owns it.
    assert status == "parsed"
    assert question is not None

    status, question = parse_graph_formatted_question(
        json.dumps({"question": "What happened before opened my dance studio?"}),
        plan,
    )
    assert status == "question_copies_answer_component"
    assert question is None


def test_graph_formatter_uses_phrase_boundaries_not_raw_substrings_for_leakage():
    plan = {"nodes": [{"answer_component": "art"}]}
    assert graph_question_contract_violation(
        "Which artistic practice was discussed?", plan
    ) is None
    assert graph_question_contract_violation(
        "Was the answer art?", plan
    ) == "question_copies_answer_component"


def test_graph_formatter_rejects_leaked_placeholder_tokens():
    # Regression: a live audit sample showed the formatter leaving the
    # internal [A1]/[A2] marker literally in the returned question ("How do
    # Gina's [A1] and Jon's [A2] connect through their shared support
    # quotes?") instead of replacing it with natural phrasing -- this check
    # previously only looked for copied private answer VALUES, so this
    # entire failure mode reached the generic downstream gate_format check
    # (as "forbidden_evidence_label_reference") instead of being caught and
    # retried here within the graph pipeline's own repair loop.
    plan = {"nodes": [{"answer_component": "a dance studio"}]}
    assert graph_question_contract_violation(
        "How do Gina's [A1] and Jon's [A2] connect through their shared support quotes?",
        plan,
    ) == "question_leaks_placeholder_token"
    assert graph_question_contract_violation(
        "What did Jon and Gina each report about their shared support quotes?",
        plan,
    ) is None

    status, question = parse_graph_formatted_question(
        json.dumps({
            "question": "How do Gina's [A1] and Jon's [A2] connect through their shared support quotes?",
        }),
        {"nodes": [{"answer_component": "a dance studio"}]},
    )
    assert status == "question_leaks_placeholder_token"
    assert question is None


def test_answer_extraction_preserves_articles_and_rejects_word_fragments():
    assert extractive_phrase_occurs("A Little Life", "I finished A Little Life yesterday.")
    assert extractive_phrase_occurs("The Who", "We listened to The Who.")
    assert extractive_phrase_occurs("an MRI", "The doctor ordered an MRI.")
    assert extractive_phrase_occurs("C++", "I use C++ for this project.")
    assert not extractive_phrase_occurs("art", "I joined an artistic workshop.")


def test_graph_formatter_allows_public_operator_roles_without_values():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    status, question = parse_graph_formatted_question(json.dumps({
        "question": (
            "What earlier plan, intermediate outcome, and later state did Jon "
            "report for his dance studio?"
        )
    }), plan)
    assert status == "parsed"
    assert question is not None


def test_graph_question_only_formatter_restores_plan_answer_and_citations():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    raw = json.dumps({
        "question": (
            "What earlier plan, intermediate outcome, and later state did Jon "
            "report for his dance studio?"
        )
    })

    status, question, answer, evidence_ids = parse_planned_multihop_candidate(
        raw, plan, "raw_session_graph_discovery"
    )

    assert status == "parsed"
    assert question is not None
    assert answer == plan["answer"]
    assert evidence_ids == plan["selected_evidence_ids"]


def test_graph_formatter_prompt_contains_only_public_graph():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    rendered = "\n".join(
        message["content"] for message in graph_format_prompt(plan, _spans())
    )
    assert "I opened my dance studio" not in rendered
    assert "PRIVATE ANSWER VALUES" not in rendered
    assert "EXACT RAW EVIDENCE" not in rendered
    assert "plan_to_outcome" in rendered
    assert "value_redacted_claim" in rendered
    assert "preserve that retrieval anchor" in rendered
    assert "Do not invent an anchor" in rendered
    assert "Recording timestamps are deliberately withheld" in rendered
    assert "1 January 2024" not in rendered
    assert "1 February 2024" not in rendered
    assert "1 March 2024" not in rendered
    for component in (
        "planned to find a space for my dance studio",
        "found a space for my dance studio",
        "opened my dance studio",
    ):
        assert component not in rendered


def test_graph_formatter_redaction_preserves_modality_around_value():
    plan = {
        "nodes": [{
            "node_id": "N1", "subject": "Ari",
            "support_quote": "I might visit Berlin.",
            "answer_component": "Berlin",
        }],
        "node_groups": [{"node_id": "N1", "span_ids": ["s1:1"]}],
        "edges": [],
    }
    rendered = "\n".join(
        message["content"] for message in graph_format_prompt(plan, [])
    )
    assert "might visit [A1]" in rendered
    assert "Berlin" not in rendered


def test_extract_then_link_keeps_relation_out_of_node_prompt():
    prompt = graph_node_prompt(_spans())[-1]["content"]
    assert "Do not decide whether any two nodes are related" in prompt
    assert "plan_to_outcome" not in prompt
    assert "shortest contiguous substring" in prompt
    assert "one-word entity/activity is valid" in prompt
    assert "no fixed word limit" in prompt
    assert "leaves assertion status" in prompt
    assert '"might visit [VALUE]"' in prompt
    assert "Never mechanically drop `a`, `an`, or `the`" in prompt
    raw = json.dumps({
        "current_node": {
            "evidence_ids": ["E1"],
            "support_quote": "I opened my dance studio.",
            "answer_component": "opened my dance studio",
        },
        "historical_nodes": [{
            "evidence_ids": ["E2"],
            "support_quote": "I planned to find a space for my dance studio.",
            "answer_component": "planned to find a space for my dance studio",
        }],
    })
    status, extracted = parse_graph_node_candidates(raw, _spans())
    assert status == "graph_nodes_extracted"
    assert len(extracted["candidates"]) == 1


def test_edge_discovery_requires_two_extractive_witnesses():
    earlier = {
        "evidence_ids": ["E2"],
        "support_quote": "I planned to find a space for my dance studio.",
        "answer_component": "planned to find a space for my dance studio",
    }
    later = {
        "evidence_ids": ["E1"],
        "support_quote": "I opened my dance studio.",
        "answer_component": "opened my dance studio",
    }
    prompt = graph_edge_prompt(earlier, later, _spans(), challenge=True)[-1]["content"]
    assert "previous verdict" in prompt
    assert "plan_to_outcome" in prompt
    assert "Only explicit_causal_chain requires causal/reference words" in prompt
    assert "unstated stricter ultimate" in prompt
    raw = json.dumps({
        "decision": "linked", "relation_kind": "plan_to_outcome",
        "shared_scope": "dance studio",
        "earlier_witness": "planned to find a space",
        "later_witness": "opened my dance studio",
    })
    status, verdict = parse_graph_edge_verdict(raw, earlier, later)
    assert status == "edge_linked"
    status, plan = build_discovered_two_node_plan(
        earlier, later, verdict, _spans()
    )
    assert status == "planned"
    assert plan["edges"][0]["relation_kind"] == "plan_to_outcome"

    bad = json.loads(raw)
    bad["later_witness"] = "became successful"
    assert parse_graph_edge_verdict(
        json.dumps(bad), earlier, later
    )[0] == "graph_edge_later_witness_not_extractive"

    placeholder = json.loads(raw)
    placeholder["shared_scope"] = "specific bilateral scope"
    assert parse_graph_edge_verdict(
        json.dumps(placeholder), earlier, later
    )[0] == "graph_edge_scope_is_generic"


def test_edge_necessity_audit_is_relation_hidden_and_contract_checked():
    earlier = {
        "evidence_ids": ["E2"],
        "support_quote": "I applied to adoption agencies.",
        "answer_component": "adoption agencies",
    }
    later = {
        "evidence_ids": ["E1"],
        "support_quote": "I passed the adoption agency interviews.",
        "answer_component": "adoption agency interviews",
    }
    prompt = graph_edge_necessity_prompt(earlier, later, _spans())[-1]["content"]
    assert "proposed relation" in prompt
    assert "hidden" in prompt
    assert "intermediate step" in prompt
    assert "what becomes unknown" in prompt
    assert parse_graph_edge_necessity(json.dumps({
        "decision": "not_necessary",
        "reason": "Passing an interview is an intermediate step, not adoption.",
    }))[0] == "edge_not_necessary"
    assert parse_graph_edge_necessity(json.dumps({
        "decision": "necessary",
        "reason": "The earlier value and later value are separately unknown under ablation.",
    }))[0] == "edge_necessary"
    assert parse_graph_edge_necessity(
        '{"decision":"necessary"}'
    )[0] == "invalid_edge_necessity_schema"

def test_edge_scope_can_be_semantic_without_lexical_overlap():
    spans = [
        {
            "span_id": "s1:1", "session_id": "s1",
            "timestamp": "1 January 2024", "source_kind": "historical",
            "text": "Jon: I play football.", "retrieval_target": True,
        },
        {
            "span_id": "s2:1", "session_id": "s2",
            "timestamp": "1 February 2024", "source_kind": "current",
            "text": "Jon: I play basketball.",
            "selected_anchor_fact": "I play basketball.",
        },
    ]
    earlier = {
        "evidence_ids": ["E2"],
        "support_quote": "I play football.",
        "answer_component": "play football",
    }
    later = {
        "evidence_ids": ["E1"],
        "support_quote": "I play basketball.",
        "answer_component": "play basketball",
    }
    raw = json.dumps({
        "decision": "linked",
        "relation_kind": "semantic_category_aggregation",
        "shared_scope": "sports played",
        "earlier_witness": "play football",
        "later_witness": "play basketball",
    })
    status, verdict = parse_graph_edge_verdict(raw, earlier, later)
    assert status == "edge_linked"
    status, plan = build_discovered_two_node_plan(
        earlier, later, verdict, spans,
    )
    assert status == "planned"
    assert plan["edges"][0]["shared_scope"] == "sports played"


def test_entity_refinement_allows_semantic_country_city_subset_relation():
    spans = [
        {
            "span_id": "s1:1", "session_id": "s1",
            "timestamp": "1 January 2024", "source_kind": "historical",
            "text": "Jon: I traveled to Germany.", "retrieval_target": True,
        },
        {
            "span_id": "s2:1", "session_id": "s2",
            "timestamp": "1 February 2024", "source_kind": "current",
            "text": "Jon: I spent a weekend in Munich, Germany.",
            "selected_anchor_fact": "I spent a weekend in Munich, Germany.",
        },
    ]
    earlier = {
        "evidence_ids": ["E2"],
        "support_quote": "I traveled to Germany.",
        "answer_component": "traveled to Germany",
    }
    later = {
        "evidence_ids": ["E1"],
        "support_quote": "I spent a weekend in Munich, Germany.",
        "answer_component": "spent a weekend in Munich, Germany",
    }
    status, verdict = parse_graph_edge_verdict(json.dumps({
        "decision": "linked",
        "relation_kind": "explicit_entity_refinement",
        "shared_scope": "country and city visited",
        "earlier_witness": "traveled to Germany",
        "later_witness": "weekend in Munich, Germany",
    }), earlier, later)
    assert status == "edge_linked"
    status, plan = build_discovered_two_node_plan(
        earlier, later, verdict, spans,
    )
    assert status == "planned"
    assert plan["semantic_endpoint_arity"] == 2


def test_open_semantic_relation_does_not_force_wrong_closed_operator():
    spans = [
        {
            "span_id": "s1:1", "session_id": "s1",
            "timestamp": "1 January 2024", "source_kind": "historical",
            "text": "John: Alice is my mentor.", "retrieval_target": True,
        },
        {
            "span_id": "s2:1", "session_id": "s2",
            "timestamp": "1 February 2024", "source_kind": "current",
            "text": "Alice: I recommended a data-science course to John.",
            "selected_anchor_fact": "I recommended a data-science course to John.",
        },
    ]
    earlier = {
        "evidence_ids": ["E2"], "support_quote": "Alice is my mentor.",
        "answer_component": "Alice is my mentor",
    }
    later = {
        "evidence_ids": ["E1"],
        "support_quote": "I recommended a data-science course to John.",
        "answer_component": "recommended a data-science course to John",
    }
    status, verdict = parse_graph_edge_verdict(json.dumps({
        "decision": "linked", "relation_kind": "semantic_relation",
        "shared_scope": "mentor-recommendation relationship",
        "earlier_witness": "Alice is my mentor",
        "later_witness": "recommended a data-science course to John",
    }), earlier, later)
    assert status == "edge_linked"
    assert build_discovered_two_node_plan(
        earlier, later, verdict, spans,
    )[0] == "planned"


def test_graph_prompt_explicitly_distinguishes_context_from_hops():
    prompt = graph_plan_prompt(_spans())[-1]["content"]
    assert "not extra hops" in prompt
    assert "N3, N4, and further nodes" in prompt


def test_context_provenance_is_rendered_in_citable_evidence_labels():
    spans = _spans()
    spans.insert(1, {
        "span_id": "s1:0", "session_id": "s1",
        "timestamp": "1 January 2024", "source_kind": "historical",
        "text": "Gina: Which location did you mean?",
        "retrieval_context_for": ["s1:1"],
    })
    _current, historical, _all, labels = render_pair(spans)
    target_label = next(label for label, span_id in labels.items() if span_id == "s1:1")
    assert f"retrieval_context_for={target_label}" in historical
    assert "retrieval_context_for=s1:1" not in historical


def test_self_contained_historical_window_context_can_be_a_graph_node():
    spans = _spans()
    spans[0].pop("retrieval_target")
    spans[0]["retrieval_context_for"] = ["s2:1"]
    raw = _three_node_plan()
    status, plan = parse_graph_plan(json.dumps(raw), spans)
    assert status == "planned"
    assert plan["selected_evidence_ids"][0] == "s1:1"


def test_singleton_context_promotion_does_not_replace_immutable_current_fact():
    spans = _spans()
    spans[-1]["text"] = (
        "Jon: I thanked Gina for the advice. I opened my dance studio."
    )
    spans[-1]["selected_anchor_fact"] = "I opened my dance studio."
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), spans)
    assert status == "planned"
    assert plan["nodes"][-1]["support_quote"] == "I opened my dance studio."


def test_graph_expansion_is_bounded_to_one_precise_attachment():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    raw = json.dumps({
        "decision": "search", "attach_to_node": "N2",
        "target_operator": "state_progression",
        "missing_endpoint": "Jon renovated the dance studio",
        "query": "Jon renovated dance studio",
    })
    assert parse_graph_expansion(raw, plan)[0] == "graph_expansion_search_planned"
    prompt = graph_expansion_prompt(plan, _spans())[-1]["content"]
    assert "Do not search merely for more detail" in prompt


def test_graph_expansion_accepts_one_word_entity_and_grounded_temporal_terms():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    raw = json.dumps({
        "decision": "search", "attach_to_node": "N2",
        "target_operator": "explicit_entity_refinement",
        "missing_endpoint": "Munich",
        "query": "Munich prior 2024",
    })
    assert parse_graph_expansion(raw, plan)[0] == "graph_expansion_search_planned"

    entity = json.dumps({
        "decision": "search", "attach_to_node": "N2",
        "target_operator": "semantic_relation",
        "missing_endpoint": "E3 motorway",
        "query": "E3 motorway",
    })
    assert parse_graph_expansion(entity, plan)[0] == "graph_expansion_search_planned"

    protocol = json.loads(entity)
    protocol["query"] = "evidence E3"
    assert parse_graph_expansion(
        json.dumps(protocol), plan,
    )[0] == "invalid_graph_expansion_content"


def test_graph_expansion_rejects_routing_metadata_query():
    status, plan = parse_graph_plan(json.dumps(_three_node_plan()), _spans())
    assert status == "planned"
    raw = json.dumps({
        "decision": "search", "attach_to_node": "N2",
        "target_operator": "state_progression",
        "missing_endpoint": "Jon renovated the dance studio",
        "query": "missing earlier endpoint",
    })
    assert parse_graph_expansion(raw, plan)[0] == "invalid_graph_expansion_content"


def test_node_ablation_removes_coreference_context_as_one_semantic_hop():
    selected = [
        {"span_id": "context"}, {"span_id": "reply"},
        {"span_id": "middle"}, {"span_id": "current"},
    ]
    plan = {"node_groups": [
        {"node_id": "N1", "span_ids": ["context", "reply"]},
        {"node_id": "N2", "span_ids": ["middle"]},
        {"node_id": "N3", "span_ids": ["current"]},
    ]}
    views = semantic_node_ablation_views(plan, selected)
    assert views[0]["removed_span_ids"] == ["context", "reply"]
    assert [span["span_id"] for span in views[0]["remaining_spans"]] == [
        "middle", "current",
    ]
    assert len(views) == 3
def test_open_semantic_relation_is_compatible_but_specific_labels_are_not_collapsed():
    assert relation_kinds_compatible("semantic_relation", "state_progression")
    assert relation_kinds_compatible("explicit_causal_chain", "semantic_relation")
    assert relation_kinds_compatible("plan_to_outcome", "plan_to_outcome")
    assert not relation_kinds_compatible("plan_to_outcome", "explicit_causal_chain")
    assert not relation_kinds_compatible("", "semantic_relation")


def test_double_link_confirmation_does_not_gate_on_internal_taxonomy_wording():
    discovery = {
        "relation_kind": "plan_to_outcome", "shared_scope": "dance studio",
    }
    challenge = {
        "relation_kind": "state_progression", "shared_scope": "dance studio",
    }

    assert select_double_confirmed_edge_verdict(
        "edge_linked", discovery, "edge_linked", challenge,
    ) == challenge
    assert select_double_confirmed_edge_verdict(
        "edge_linked", discovery, "edge_linked", challenge,
        require_relation_kind_compatibility=True,
    ) is None
    assert select_double_confirmed_edge_verdict(
        "edge_linked", discovery, "edge_not_linked", {},
    ) is None


def test_double_link_confirmation_keeps_open_ontology_label_conservative():
    discovery = {
        "relation_kind": "semantic_relation", "shared_scope": "dance studio",
    }
    challenge = {
        "relation_kind": "state_progression", "shared_scope": "dance studio",
    }

    assert select_double_confirmed_edge_verdict(
        "edge_linked", discovery, "edge_linked", challenge,
    ) == discovery
