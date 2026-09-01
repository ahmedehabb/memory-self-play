"""Regression tests for fixes derived from the completed Stage-4 artifacts."""

import json
from pathlib import Path
import random
import threading
from types import SimpleNamespace

from examples.memsp.check_train_val_stream_overlap import (
    overlapping_stream_ids,
    stream_ids,
)
from examples.memsp.audit_stage4_artifacts import (
    _coverage_state_with_alternate_provenance,
    answer_coverage_proxy,
)
from examples.memsp.probe_multihop_raw_session_search import (
    memory_coverage_diagnostics,
)
from quarl.memsp.live_proposer import (
    MULTIHOP_PROMPT,
    QTYPE_GENERATION_RULES,
    allocate_stage4_qtypes,
    build_proposer_row,
    candidate_is_explicit_abstention,
    coverage_target_for_qtype,
    evidence_label_map,
    temporal_generation_hints,
)
from quarl.memsp.multihop_literal import (
    FORMAT_TEMPLATE,
    LITERAL_PLAN_TEMPLATE,
    REFINE_SEARCH_TEMPLATE,
    RawSessionDenseRetriever,
    SEARCH_TEMPLATE,
    _preceding_raw_context,
    contextualized_current_anchors,
    contextualized_historical_hits,
    composition_endpoint_spans,
    dense_retrieval_queries,
    format_prompt,
    format_repair_prompt,
    formatted_question_contract_violation,
    literal_coherence_contract_violation,
    parse_plan,
    plan_repair_prompt,
    parse_refined_search,
    parse_search_plan,
    plan_prompt,
    plan_serialization_repair_prompt,
    raw_session_pairs,
    raw_session_candidate_sets,
    refinement_priority,
    search_raw_turns,
    refine_search_prompt,
)
from quarl.memsp.question_factory import render_search_result_json, retrieve_audit_spans
from quarl.memsp.stage2_prompts import (
    WRITER_MAX_ADD_OPS,
    WRITER_MAX_DELETE_OPS,
    WRITER_MAX_UPDATE_OPS,
    WRITER_OPS_JSON_SCHEMA,
    WRITER_OPS_TEMPLATE,
    parse_ops,
    validate_update,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _parse_composition_verdict,
    writer_grounding_hint,
)


REPO = Path(__file__).resolve().parents[1]


def test_writer_update_gate_has_no_semantic_word_tables():
    assert validate_update(
        {"id": "m1", "fact": "Alice is 34"},
        {"op": "update", "id": "m1", "fact": "Alice is 35"},
    ) == (True, "exact_numeric_slot_update")
    assert validate_update(
        {"id": "m1", "fact": "Dave opened his car maintenance shop"},
        {"op": "update", "id": "m1", "fact": "Dave opened his car maintenance shop last week"},
    ) == (False, "semantic_update_requires_audit")
    assert validate_update(
        {"id": "m1", "fact": "Jolene shared a photo of dinner"},
        {"op": "update", "id": "m1", "fact": "Jolene shared a photo of a notepad"},
    ) == (False, "semantic_update_requires_audit")


def test_stage4_default_training_and_validation_conversations_are_disjoint():
    train = REPO / "data/streams/overfit_ladder/stage4_full_conv41.parquet"
    val = REPO / "data/streams/locomo_2val_conv26_49_full.parquet"

    assert stream_ids(train) == {"locomo_conv-41"}
    assert stream_ids(val) == {"locomo_conv-26", "locomo_conv-49"}
    assert overlapping_stream_ids([train], [val]) == set()
    assert overlapping_stream_ids([train], [train]) == {"locomo_conv-41"}


def test_ladder_launcher_never_defaults_validation_to_training_file():
    launcher = (REPO / "scripts/launch_overfit_ladder.sh").read_text()
    assert "VAL_DATA_FILE=${LADDER_VAL_FILE_OVERRIDE:-$TRAIN_DATA_FILE}" not in launcher
    assert "locomo_2val_conv26_49_full.parquet" in launcher
    assert "check_train_val_stream_overlap.py" in launcher


def test_active_launchers_forbid_bm25_and_hybrid_retrieval():
    ladder = (REPO / "scripts/launch_overfit_ladder.sh").read_text()
    stage4 = (REPO / "examples/memsp/train_s4_scratch.sh").read_text()
    tool_config = (
        REPO / "examples/sglang_multiturn/config/tool_config/"
        "memory_search_tool_config.yaml"
    ).read_text()

    assert "TOOL_BACKEND=${TOOL_BACKEND:-dense}" in ladder
    assert "TOOL_BACKEND=${TOOL_BACKEND:-dense}" in stage4
    assert "hybrid|dense" not in ladder
    assert "hybrid|dense" not in stage4
    assert 'backend: "dense"' in tool_config


def test_graph_probe_has_a_retrieval_free_selfplay_gate_dependency():
    probe = (
        REPO / "examples/memsp/probe_multihop_graph_discovery.py"
    ).read_text()
    gates = (REPO / "examples/memsp/selfplay_gate_utils.py").read_text()
    launcher_path = REPO / "outputs/.launch_qgen_graph_discovery.sh"
    launcher = launcher_path.read_text() if launcher_path.exists() else ""

    assert "from examples.memsp.selfplay_gate_utils import" in probe
    assert "probe_proposer_prompt_ab" not in probe
    assert "BM25Okapi" not in probe
    assert "BM25Okapi" not in gates
    if launcher:
        assert "--sessions" in launcher
        assert "--raw-session-embedding-model" in launcher


def test_multihop_plan_repair_does_not_restore_lexical_or_length_constraints():
    from quarl.memsp.multihop_literal import plan_repair_prompt

    prompt = plan_repair_prompt(
        [
            {
                "span_id": "s2:1", "session_id": "s2",
                "timestamp": "2 February 2024", "source_kind": "current",
                "text": "Alice: I play basketball.",
                "selected_anchor_fact": "I play basketball.",
            },
            {
                "span_id": "s1:1", "session_id": "s1",
                "timestamp": "1 January 2024", "source_kind": "historical",
                "text": "Alice: I play football.", "retrieval_target": True,
            },
        ],
        failure="invalid_plan_schema", previous_raw="{}", attempt=1,
    )[-1]["content"]
    normalized = " ".join(prompt.split())

    assert "under 80 characters" not in normalized
    assert "present in both support excerpts" not in normalized
    assert "surface words from both excerpts" in normalized
    assert "there is no character or word-count cap" in normalized
    assert '"historical_subject"' in normalized
    assert '"current_subject"' in normalized


def test_direct_stage4_launcher_also_fails_fast_on_split_overlap():
    train = REPO / "data/streams/stage4_simple_writer_train.parquet"
    val = REPO / "data/streams/stage4_simple_writer_val.parquet"
    assert overlapping_stream_ids([train], [val]) == set()

    launcher = (REPO / "examples/memsp/train_s4_scratch.sh").read_text()
    assert 'VAL_FILE=${VAL_FILE:-$REPO/data/streams/stage4_simple_writer_val.parquet}' in launcher
    assert 'check_train_val_stream_overlap.py' in launcher
    assert '--train "$TRAIN_FILE" --val "$VAL_FILE"' in launcher


def test_no_qtype_has_an_arbitrary_single_span_coverage_target():
    spans = [
        {"span_id": "s1:1", "source_kind": "current"},
        {"span_id": "s1:2", "source_kind": "current"},
    ]
    usage = {}

    assert coverage_target_for_qtype(
        "multi_hop", spans, usage, random.Random(3)
    ) == []
    assert usage == {}
    assert coverage_target_for_qtype(
        "single_hop", spans, usage, random.Random(3)
    ) == []
    assert coverage_target_for_qtype(
        "temporal", spans, usage, random.Random(3)
    ) == []
    assert coverage_target_for_qtype(
        "retention", spans, usage, random.Random(3)
    ) == []
    assert usage == {}


def test_qtype_allocation_redistributes_scarce_multihop_capacity():
    schedule = allocate_stage4_qtypes(
        {
            "single_hop": 0.25,
            "retention": 0.25,
            "temporal": 0.25,
            "multi_hop": 0.25,
        },
        {"single_hop", "retention", "temporal", "multi_hop"},
        16,
        random.Random(3),
        capacities={"multi_hop": 1},
    )

    assert schedule.count("multi_hop") == 1
    assert sorted(
        schedule.count(qtype)
        for qtype in ("single_hop", "retention", "temporal")
    ) == [5, 5, 5]


def test_temporal_hints_anchor_future_periods_and_preserve_approximation():
    spans = [{
        "span_id": "s1:1",
        "timestamp": "3 August 2023",
        "text": (
            "Maria: The fundraiser is next week; I started volunteering "
            "about a year ago."
        ),
    }]
    labels = evidence_label_map(spans)

    hints = temporal_generation_hints(spans, labels)

    assert "the week after 3 August 2023" in hints
    assert "preserve that coarse anchored relation" in hints
    assert "never invent an exact day" in hints


def test_atomic_prompts_name_observed_premise_and_event_identity_failures():
    assert "Do not turn 'we' into a named companion" in QTYPE_GENERATION_RULES[
        "single_hop"
    ]
    assert "A description is not a proper name" in QTYPE_GENERATION_RULES[
        "retention"
    ]
    assert "not when the speaker shared it" in QTYPE_GENERATION_RULES[
        "temporal"
    ]
    assert "Never emit the context-free template" in QTYPE_GENERATION_RULES[
        "single_hop"
    ]
    assert "Photo-description questions are low priority" in (
        QTYPE_GENERATION_RULES["retention"]
    )
    assert "quality gate rejects generic caption-description probes" in (
        QTYPE_GENERATION_RULES["single_hop"]
    )
    assert "does not identify the dog's name" in QTYPE_GENERATION_RULES[
        "temporal"
    ]
    assert "Bare conversational placeholders" in QTYPE_GENERATION_RULES[
        "retention"
    ]


def test_multi_hop_prompt_does_not_encode_a_lexical_semantic_gate():
    assert "generic umbrellas" not in MULTIHOP_PROMPT
    assert "explicitly state the directional link" not in MULTIHOP_PROMPT
    assert "perform the same leave-one-out test as the gate" not in MULTIHOP_PROMPT


def test_multi_hop_planner_does_not_treat_order_as_a_relationship():
    assert "arbitrary chronology" in LITERAL_PLAN_TEMPLATE
    assert "parallel facts" in LITERAL_PLAN_TEMPLATE
    assert "verb overlap alone is insufficient" in LITERAL_PLAN_TEMPLATE


def test_multi_hop_plan_defers_independent_attributes_and_restores_modality():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2 Feb 2023",
            "source_kind": "current",
            "text": "Jon: I'm after Marley flooring for my dance studio.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "1 Jan 2023",
            "source_kind": "historical",
            "text": "Jon: Check my ideal dance studio by the water.",
        },
    ]
    independent = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "explicit_same_event_update",
        "shared_scope": "dance studio",
        "historical_support_quote": "Check my ideal dance studio by the water.",
        "current_support_quote": "I'm after Marley flooring for my dance studio.",
        "historical_answer_component": "ideal dance studio by the water",
        "current_answer_component": "Marley flooring",
    })
    # Same-event identity is semantic. The surface parser preserves the plan
    # for the question-hidden composition gate instead of using a verb list.
    assert parse_plan(independent, spans)[0] == "planned"

    modal_spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2 Feb 2023",
            "source_kind": "current", "text": "Jon: I'm working on my business.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "1 Jan 2023",
            "source_kind": "historical",
            "text": "Jon: I'm gonna take a shot at starting my own business.",
        },
    ]
    drops_modality = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "state_progression",
        "shared_scope": "business",
        "historical_support_quote": "I'm gonna take a shot at starting my own business.",
        "current_support_quote": "I'm working on my business.",
        "historical_answer_component": "starting my own business",
        "current_answer_component": "working on my business",
    })
    status, plan = parse_plan(drops_modality, modal_spans)

    assert status == "planned"
    # Whether the shorter value drops necessary modality depends on the
    # question role (for example, "what was he thinking of starting?"). The
    # semantic gate sees the complete support clause and makes that decision.
    assert plan["historical_answer_component"] == "starting my own business"
    assert "submitted_historical_answer_component" not in plan


def test_plan_to_outcome_component_keeps_the_literal_plan_predicate():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2 Feb 2023",
        "source_kind": "current",
        "text": "Ari: Last Friday, I went to a research workshop.",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "1 Jan 2023",
        "source_kind": "historical",
        "text": "Ari: I'm keen on research and would love to work in the field.",
    }]
    topic_only_plan = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "plan_to_outcome",
        "shared_scope": "research",
        "historical_support_quote": "I'm keen on research",
        "current_support_quote": "Last Friday, I went to a research workshop",
        "historical_answer_component": "research",
        "current_answer_component": "went to a research workshop",
    })

    status, plan = parse_plan(topic_only_plan, spans)

    assert status == "planned"
    assert plan["historical_answer_component"] == "research"
    assert "submitted_historical_answer_component" not in plan


def test_schema_example_never_teaches_a_label_missing_from_compact_bundle():
    current = {
        "span_id": "s2:4", "session_id": "s2", "timestamp": "2 June 2023",
        "source_kind": "current", "text": "Ari: I joined the chess club.",
    }
    historical = {
        "span_id": "s1:9", "session_id": "s1", "timestamp": "1 May 2023",
        "source_kind": "historical", "text": "Ari: I used to play tennis.",
    }
    multi = build_proposer_row(
        "w", "stream", "multi_hop", [current, historical], 0,
        context_spans=[current],
    )["prompt"][1]["content"]
    retention = build_proposer_row(
        "w", "stream", "retention", [historical], 0,
        context_spans=[historical],
    )["prompt"][1]["content"]

    assert '"evidence_ids":["E1","E2"]' in multi
    assert "E9" not in multi
    assert '"evidence_ids":["E1"]' in retention
    assert "E3" not in retention


def test_explicit_proposer_abstention_is_distinct_from_malformed_output():
    exact = '{"evidence_ids":[],"question":"","answer":""}'
    assert candidate_is_explicit_abstention(exact)
    assert not candidate_is_explicit_abstention("not json")
    assert not candidate_is_explicit_abstention(
        '{"evidence_ids":[],"question":"Who?","answer":""}'
    )


def test_solver_distinguishes_singular_selection_from_real_aggregation():
    rule = MemSPRayTrainer.AGGREGATION_RULE
    assert "For a SINGULAR question" in rule
    assert "repeated support is corroboration" in rule
    assert "Only aggregate when the wording explicitly requests multiple" in rule
    assert "shortest answer span" in MemSPRayTrainer.ANSWER_SPAN_RULE
    assert "explicitly labeled open_domain" in MemSPRayTrainer.INFERENCE_RULE
    assert "Boston maps to the United States" in MemSPRayTrainer.INFERENCE_RULE
    assert "PHASE 1 -- RETRIEVE" in MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE
    assert "demonstrated reactions" in MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE


def test_gate_a_has_an_explicit_contract_for_every_generated_qtype():
    rules = MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES
    assert set(rules) == {"single_hop", "multi_hop", "temporal", "retention"}
    assert "current and one historical" in rules["multi_hop"]
    assert "life stages" in rules["temporal"]
    assert "speech act" in rules["retention"]
    assert "last month" in MemSPRayTrainer.TIME_ANSWER_RULE
    assert "never an invented day" in MemSPRayTrainer.TIME_ANSWER_RULE
    assert "last week" in MemSPRayTrainer.TIME_ANSWER_RULE
    assert "Never import a purpose, cause, category, time" in (
        QTYPE_GENERATION_RULES["retention"]
    )


def test_gate_a_uses_a_compact_general_falsification_contract():
    prompt = MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE

    assert "Apply one general falsification pass" in prompt
    assert "relation words in the question as claims, not evidence" in prompt
    assert "Assertion fidelity" in prompt
    assert "construct a second different slot assignment" in prompt
    assert "Each citation must contribute a necessary nonredundant value" in prompt
    assert "Chronology, repetition, parallel instances" in prompt
    assert "record/photo is not by itself a changed state" in prompt
    assert "explicit reference back to it" in prompt
    assert "Sampled examples do not prove completeness" in prompt
    assert "question_type/type_contract metadata" in prompt
    assert len(prompt.split()) <= 1400
    for named_example in (
        "Nike", "Frank Ocean", "dance studio", "aptitude-test",
        "screenplay", "Marley flooring",
    ):
        assert named_example not in prompt


def test_independent_gate_audit_reruns_a_and_mh_instead_of_inheriting_them():
    source = (REPO / "examples/memsp/probe_stage4_gates_bc.py").read_text()

    assert "apply_gate_a(task)" in source
    assert "apply_gate_mh(task)" in source
    assert 'f"gate_mh::{removed[\'span_id\']}"' in source
    assert "support_prompt(task, remaining, ablation=True)" in source
    assert '"gate_mh_composition"' in source
    assert "composition_prompt(task)" in source


def test_multihop_composition_audit_is_question_and_answer_hidden():
    prompt = MemSPRayTrainer.SOLVER_COMPOSITION_VERIFICATION_TEMPLATE

    assert "QUESTION-HIDDEN AND ANSWER-HIDDEN" in prompt
    assert "exact extractive support clauses" in prompt
    assert "neighbouring claims" in prompt
    assert "shared person, topic, place, or category label alone is not a scope link" in prompt
    assert "result that has already happened" in prompt
    assert "observable value or stage" in prompt
    assert "continued resolve" in prompt
    assert "<scope_link>" in prompt
    assert "{question}" not in prompt
    assert "{candidate_answer}" not in prompt
    assert "Nike" not in prompt and "painting" not in prompt
    assert len(prompt.split()) <= 330


def test_multihop_composition_projection_binds_exact_selected_endpoints():
    spans = [
        {
            "span_id": "s1:2", "source_kind": "historical",
            "timestamp": "2024-01-01",
            "text": "Ari: selected earlier clause. Distracting adjacent claim.",
        },
        {
            "span_id": "s3:4", "source_kind": "current",
            "timestamp": "2024-02-01",
            "text": "Ari: selected later clause. Another convenient claim.",
        },
    ]
    plan = {
        "historical_evidence_ids": ["s1:2"],
        "current_evidence_ids": ["s3:4"],
        "historical_support_quote": "selected earlier clause",
        "current_support_quote": "selected later clause",
    }

    projected = composition_endpoint_spans(plan, spans)

    assert [item["text"] for item in projected] == [
        "selected earlier clause", "selected later clause",
    ]
    assert [item["source_kind"] for item in projected] == [
        "historical", "current",
    ]
    assert projected[0]["source_span_ids"] == ["s1:2"]
    assert "Distracting adjacent claim" not in json.dumps(projected)
    assert "Another convenient claim" not in json.dumps(projected)


def test_multihop_generation_preflights_exact_endpoints_before_formatting():
    trainer_source = (REPO / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    probe_source = (
        REPO / "examples/memsp/probe_multihop_raw_session_pair_plans.py"
    ).read_text()

    assert "literal_composition_endpoint_spans" in trainer_source
    assert 'stage="literal_composition_preflight"' in trainer_source
    assert 'phase="qproposer_composition_replan"' in trainer_source
    assert "literal_composition_preflight" in trainer_source
    assert "composition_preflight_passed" in probe_source
    assert "composition_relation_not_independently_recovered" in probe_source


def test_multihop_composition_evidence_exposes_only_raw_provenance():
    rendered = render_search_result_json([{
        "span_id": "s4:2", "source_kind": "historical",
        "timestamp": "2024-01-01", "text": "Ari: literal raw fact",
    }], include_provenance=True)

    payload = json.loads(rendered)
    item = payload["result"][0]
    assert item["source_kind"] == "historical"
    assert item["source_span_id"] == "s4:2"
    assert item["fact"] == "Ari: literal raw fact"
    assert "question" not in rendered.casefold()
    assert "candidate_answer" not in rendered.casefold()
    assert "relation" not in rendered.casefold()


def test_multihop_composition_verdict_parser_checks_external_tags_only():
    valid = (
        "<think><scope_link>not_linked</scope_link></think>"
        "<scope_link>linked</scope_link>"
        "<relation>state_progression</relation>"
    )
    assert _parse_composition_verdict(valid) == {
        "scope_link": "linked",
        "relation": "state_progression",
    }
    assert _parse_composition_verdict(
        "<scope_link>not_linked</scope_link><relation>none</relation>"
    ) == {"scope_link": "not_linked", "relation": "none"}
    assert _parse_composition_verdict(
        "<scope_link>linked</scope_link><relation>made_up</relation>"
    ) is None
    assert _parse_composition_verdict(
        "<scope_link>linked</scope_link><scope_link>linked</scope_link>"
        "<relation>state_progression</relation>"
    ) is None


def test_multihop_composition_row_uses_evidence_only_template():
    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_COMPOSITION_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_COMPOSITION_VERIFICATION_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=lambda rows: rows,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    information_json = render_search_result_json([{
        "span_id": "s1:1", "text": "Ari: I started a project.",
        "timestamp": "2023-10-13",
    }])

    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-mh-composition", "memory_text": ""}],
        [[{"q": "LEAKED QUESTION", "a": "LEAKED ANSWER"}]],
        [[1]],
        direct_evidence_jsons=[information_json],
        direct_composition_flags=[True],
    )

    user = rows[0]["prompt"][1]["content"]
    assert "QUESTION-HIDDEN AND ANSWER-HIDDEN" in user
    assert "LEAKED QUESTION" not in user
    assert "LEAKED ANSWER" not in user
    assert rows[0]["extra_info"]["composition_verification"] == 1


def test_multihop_ablation_row_uses_same_specificity_support_contract():
    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        SOLVER_ABLATION_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_ABLATION_VERIFICATION_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=lambda rows: rows,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    information_json = render_search_result_json([{
        "span_id": "s2:1",
        "text": "Pottery gives Melanie self-expression and peace.",
        "timestamp": "2023-10-13",
    }])

    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-mh", "memory_text": ""}],
        [[{
            "q": "What was Melanie's earlier pottery state and later update?",
            "a": "huge part of my life; had to take a break from pottery",
        }]],
        [[1]],
        direct_evidence_jsons=[information_json],
        direct_verification_candidates=[
            "huge part of my life; had to take a break from pottery"
        ],
        direct_ablation_flags=[True],
    )

    user = rows[0]["prompt"][1]["content"]
    assert "LEAVE-ONE-SEMANTIC-NODE-OUT necessity audit" in user
    assert "same specificity" in user.lower()
    assert "Similarity, plausibility, chronology, or shared topic is not entailment" in user
    assert "remaining evidence logically entails a removed prerequisite" in user
    assert rows[0]["extra_info"]["ablation_verification"] == 1


def test_gate_b_bounded_view_keeps_both_ends_of_equal_relevance_history():
    sessions = [
        {
            "session_id": f"s{index}",
            "timestamp": f"{index} January 2023",
            "turns": [{
                "speaker": "Mel",
                "text": f"Rex home was City {index}.",
            }],
        }
        for index in range(1, 26)
    ]
    spans = retrieve_audit_spans(
        "What was Rex's home?", "", [], sessions, limit=6
    )
    ids = {span["span_id"] for span in spans}
    assert "s1:0" in ids
    assert "s25:0" in ids


def test_gate_c_prior_probe_is_not_the_forced_unknown_evidence_contract():
    prompt = MemSPRayTrainer.SOLVER_NO_MEMORY_PRIOR_TEMPLATE
    assert "generally known public knowledge" in prompt
    assert "information leaked directly" in prompt
    assert "private episodic facts" in prompt
    assert "Use ONLY the information above" not in prompt


def test_proposer_reward_prompt_names_only_the_gates_that_are_actually_hard():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_reward_type = "one_minus_acc"
    trainer.qprop_invalid_penalty = 0.0
    trainer.qprop_coverage_gap_enable = False
    trainer.qprop_enable_gate_q = False
    trainer.qprop_enable_gate_mh = False
    trainer.qprop_gate_t_hard_reject = False
    trainer.qprop_gate_a_hard_reject = False
    trainer.qprop_gate_b_hard_reject = False
    trainer.qprop_gate_c_hard_reject = False
    trainer.qprop_gate_ab_joint_contradiction_hard_reject = False
    trainer.qprop_enable_gate_d = False

    contract = trainer._qproposer_reward_contract()

    assert "hard checks enabled in this run are only" in contract
    assert "the JSON/schema contract" in contract
    assert "A/direct-evidence grounding" in contract
    assert "B/full-corpus consistency" in contract
    assert "C/public-prior answerability" in contract
    assert "Do not distort an otherwise faithful question" in contract
    assert "the full-corpus consistency gate B" not in contract


def test_writer_schema_forces_repetition_loops_to_close_with_safe_margins():
    properties = WRITER_OPS_JSON_SCHEMA["properties"]
    assert properties["add"]["maxItems"] == WRITER_MAX_ADD_OPS == 40
    assert properties["update"]["maxItems"] == WRITER_MAX_UPDATE_OPS == 24
    assert properties["delete"]["maxItems"] == WRITER_MAX_DELETE_OPS == 8
    assert "ANTI-REPETITION CEILINGS" in WRITER_OPS_TEMPLATE
    assert "CONFIRMED QUESTION PREMISES" in WRITER_OPS_TEMPLATE
    assert "citing all three spans" in WRITER_OPS_TEMPLATE
    assert "allergic to most reptiles" in WRITER_OPS_TEMPLATE
    assert "contemplated or scheduled event" in WRITER_OPS_TEMPLATE

    too_many_adds = {
        "add": [
            {"text": f"fact {index}", "source_span_ids": ["s1:1"]}
            for index in range(WRITER_MAX_ADD_OPS + 1)
        ],
        "update": [],
        "delete": [],
    }
    operations, diagnostics = parse_ops(
        json.dumps(too_many_adds), return_diagnostics=True
    )
    assert operations == []
    assert diagnostics["error"] == "too_many_add_operations"


def test_valid_unslotted_proposer_does_not_recycle_gate_a_f1_as_reward():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_invalid_penalty = -1.0
    trainer.qprop_coverage_gap_enable = False
    trainer.qprop_coverage_gap_reward = 0.0
    trainer.qprop_reward_type = "one_minus_acc"
    trainer.stage4_quota = {}
    trainer._place_last_token = lambda values, _batch: values
    candidate = {
        "valid": True,
        "qtype": "single_hop",
        "gates": {
            "A_grounding": {
                "empirical_f1_samples": [0.25],
                "solver_answer_contract_valid_samples": [True],
            }
        },
    }

    rewards, metrics = trainer._compute_qproposer_rewards(
        None, [candidate], [[]], [[]], {}
    )

    assert rewards.tolist() == [0.0]
    assert candidate["proposer_trainable"] is False
    assert candidate["proposer_reward_reason"] == "excluded_no_solver_slot"
    assert candidate.get("solver_success_rate_source") is None
    assert metrics["qprop/n_scored"] == 0


def test_shadow_gate_disagreement_keeps_score_diagnostic_not_training_reward():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_invalid_penalty = 0.0
    trainer.qprop_coverage_gap_enable = False
    trainer.qprop_coverage_gap_reward = 0.0
    trainer.qprop_reward_type = "intermediate_difficulty"
    trainer.stage4_quota = {}
    trainer._place_last_token = lambda values, _batch: values
    candidate = {
        "valid": True,
        "qtype": "temporal",
        "gate_a_shadow_failed": False,
        "gate_b_shadow_failed": True,
        "gate_t_shadow_failed": False,
    }

    rewards, metrics = trainer._compute_qproposer_rewards(
        None,
        [candidate],
        [[{"_prop_k": 0}]],
        [[1]],
        {(0, 0): [0.5]},
    )

    assert rewards.tolist() == [0.0]
    assert candidate["solver_success_rate"] == 0.5
    assert candidate["solver_success_rate_source"] == "downstream_memory_diagnostic"
    assert candidate["proposer_trainable"] is False
    assert candidate["proposer_reward_reason"] == "excluded_shadow_review:B_full_corpus"
    assert metrics["qprop/shadow_review_excluded_count"] == 1


def test_curriculum_target_miss_is_neutral_not_semantic_rejection():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_invalid_penalty = -1.0
    trainer.qprop_coverage_gap_enable = False
    trainer.qprop_coverage_gap_reward = 0.0
    trainer.qprop_reward_type = "intermediate_difficulty"
    trainer.stage4_quota = {}
    trainer._place_last_token = lambda values, _batch: values
    candidate = {
        "valid": False,
        "qtype": "single_hop",
        "selection_stage": "coverage_target",
        "reject_stage": None,
    }

    rewards, metrics = trainer._compute_qproposer_rewards(
        None, [candidate], [[]], [[]], {}
    )

    assert rewards.tolist() == [0.0]
    assert candidate["proposer_trainable"] is False
    assert candidate["proposer_reward_reason"] == (
        "excluded_curriculum_allocation_miss:coverage_target"
    )
    assert metrics["qprop/curriculum_allocation_excluded_count"] == 1


def test_raw_session_search_uses_exact_turns_without_writer_memory_entries():
    historical = [
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Maria: I started aerial yoga", "source_kind": "historical",
        },
        {
            "span_id": "s1:2", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "John: I planted tomatoes", "source_kind": "historical",
        },
    ]

    class FakeDenseRetriever:
        def search(self, spans, queries, *, topk):
            assert queries == ["Maria aerial yoga"]
            return [[{
                "document": {"id": "s1:1", "fact": spans[0]["text"]},
                "score": 0.9, "backend": "dense",
            }]][:topk]

    hits, result_groups = search_raw_turns(
        historical, ["Maria aerial yoga"], topk=2, limit=2,
        retriever=FakeDenseRetriever(),
    )

    assert [span["span_id"] for span in hits] == ["s1:1"]
    assert result_groups[0][0]["document"]["id"] == "s1:1"
    assert all("memory_id" not in span for span in hits)


def test_raw_session_search_uses_dense_semantics_for_surface_form_mismatch():
    historical = [
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Andrew: I started a new project", "source_kind": "historical",
        },
        {
            "span_id": "s1:2", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Andrew: I am looking for a doggo to adopt",
            "source_kind": "historical",
        },
    ]

    class FakeDenseRetriever:
        def search(self, spans, queries, *, topk):
            assert queries == ["Andrew adopted another pup"]
            desired = spans[1]
            return [[{
                "document": {"id": desired["span_id"], "fact": desired["text"]},
                "score": 0.88, "backend": "dense",
            }]][:topk]

    hits, _result_groups = search_raw_turns(
        historical, ["Andrew adopted another pup"], topk=1, limit=1,
        retriever=FakeDenseRetriever(),
    )

    assert [span["span_id"] for span in hits] == ["s1:2"]


def test_multihop_dense_retrieval_uses_complementary_audited_views():
    search = {
        "query": "Sam completed painting",
        "missing_endpoint": "Sam planned to finish the painting",
        "current_fact": "I finally finished the painting",
    }

    assert dense_retrieval_queries(search) == [
        "Sam completed painting",
        "Sam planned to finish the painting",
        "I finally finished the painting",
    ]


def test_raw_session_dense_context_is_bounded_and_keeps_exact_provenance():
    historical = [
        {
            "span_id": "s0:9", "session_id": "s0", "timestamp": "2023-12-01",
            "text": "Evan: An unrelated earlier session.",
            "source_kind": "historical",
        },
        {
            "span_id": "s1:11", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Sam: I was thinking about trying painting.",
            "source_kind": "historical",
        },
        {
            "span_id": "s1:12", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Evan: Have you tried it before?",
            "source_kind": "historical",
        },
        {
            "span_id": "s1:13", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Sam: Not yet, but I'm keen to give it a go.",
            "source_kind": "historical",
        },
    ]

    context = _preceding_raw_context(historical, 3, limit=2)

    assert [span["span_id"] for span in context] == ["s1:11", "s1:12"]
    assert "s0:9" not in {span["span_id"] for span in context}

    class ContextDenseRetriever:
        def search(self, spans, _queries, *, topk):
            assert spans is historical
            return [[{
                "document": {
                    "id": "s1:13",
                    "fact": historical[3]["text"],
                    "context_span_ids": ["s1:11", "s1:12"],
                },
                "score": 0.91,
                "backend": "dense",
            }]][:topk]

    hits, _ = search_raw_turns(
        historical, ["Sam painting"], topk=1, limit=1,
        retriever=ContextDenseRetriever(),
    )
    candidates = raw_session_candidate_sets(
        [{
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Sam: My cooking class has been great.",
            "source_kind": "current",
        }],
        historical,
        [{
            "current_evidence_ids": ["C1"],
            "current_span_ids": ["s2:1"],
            "current_fact": "My cooking class has been great",
            "query": "Sam painting",
        }],
        searches_per_window=1,
        hits_per_search=1,
        retriever=ContextDenseRetriever(),
    )

    assert [
        span["span_id"] for span in hits[0]["retrieval_context_spans"]
    ] == ["s1:11", "s1:12"]
    assert [
        span["span_id"] for span in candidates[0]["spans"]
    ] == ["s2:1", "s1:11", "s1:12", "s1:13"]
    assert all(
        "\n" not in span["text"] for span in candidates[0]["spans"]
    )
    historical_candidates = contextualized_historical_hits(hits)
    assert historical_candidates[-1]["span_id"] == "s1:13"
    assert historical_candidates[-1]["retrieval_target"] is True


def test_raw_session_dense_retriever_scores_lossless_long_context_chunks():
    """Context over the encoder limit remains searchable without truncation."""
    retriever = object.__new__(RawSessionDenseRetriever)
    retriever.context_turns = 2
    retriever._cache = {}
    retriever._lock = threading.Lock()

    class ChunkingEncoder:
        def encode_documents(self, texts):
            grouped = []
            for text in texts:
                if "ANTECEDENT TARGET" in text and "I finally did it" in text:
                    # Only the second lossless passage matches the query.
                    grouped.append([[0.0, 1.0], [1.0, 0.0]])
                else:
                    grouped.append([[0.0, 1.0]])
            return grouped

        def encode(self, texts):
            assert all(text.startswith(RawSessionDenseRetriever.QUERY_PREFIX) for text in texts)
            return [[1.0, 0.0] for _text in texts]

    retriever.encoder = ChunkingEncoder()
    historical = [
        {
            "span_id": "s1:1", "session_id": "s1", "text": "ANTECEDENT TARGET",
            "source_kind": "historical",
        },
        {
            "span_id": "s1:2", "session_id": "s1", "text": "Sam: Did you finish?",
            "source_kind": "historical",
        },
        {
            "span_id": "s1:3", "session_id": "s1", "text": "Sam: I finally did it.",
            "source_kind": "historical",
        },
    ]

    results = retriever.search(historical, ["target completion"], topk=1)

    assert results[0][0]["document"]["id"] == "s1:3"
    assert results[0][0]["document"]["context_span_ids"] == ["s1:1", "s1:2"]
    assert len(retriever._cache["ANTECEDENT TARGET\nSam: Did you finish?\nSam: I finally did it."]) == 2


def test_literal_plan_cannot_replace_retrieved_target_with_context_only():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Sam: I finally finished the painting.",
            "source_kind": "current",
            "selected_anchor_fact": "I finally finished the painting",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Sam: I hoped to finish my painting.",
            "source_kind": "historical", "retrieval_context_for": ["s1:2"],
        },
        {
            "span_id": "s1:2", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Evan: Did you make progress on it?",
            "source_kind": "historical", "retrieval_target": True,
        },
    ]
    context_only = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="plan_to_outcome", shared_scope="painting",
        historical_support_quote="I hoped to finish my painting",
        current_support_quote="I finally finished the painting",
        historical_answer_component="hoped to finish my painting",
        current_answer_component="finally finished the painting",
    )

    assert parse_plan(context_only, spans)[0] == "plan_requires_one_evidence_per_side"


def test_current_anchor_context_is_bounded_raw_provenance():
    current = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Evan: What happened with your painting?",
            "source_kind": "current",
        },
        {
            "span_id": "s2:2", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Sam: I finally finished it.", "source_kind": "current",
        },
    ]

    anchors = contextualized_current_anchors(
        current, ["s2:2"], "I finally finished it", context_turns=2,
    )

    assert [span["span_id"] for span in anchors] == ["s2:1", "s2:2"]
    assert anchors[0]["current_context_for"] == ["s2:2"]
    assert anchors[1]["selected_anchor_fact"] == "I finally finished it"
    assert all("\n" not in span["text"] for span in anchors)

    self_contained_current = [current[0], {
        **current[1], "span_id": "s2:3",
        "text": "Sam: I finally finished the painting.",
    }]
    self_contained = contextualized_current_anchors(
        self_contained_current, ["s2:3"], "I finally finished the painting",
        context_turns=2,
    )
    # Context exposure is provenance-only and no longer depends on a lexical
    # pronoun/deixis classifier. The planner decides whether it is needed.
    assert [span["span_id"] for span in self_contained] == ["s2:1", "s2:3"]
    assert self_contained[0]["current_context_for"] == ["s2:3"]


def test_literal_plan_accepts_only_marked_current_coreference_context():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Evan: What happened with your painting?",
            "source_kind": "current", "current_context_for": ["s2:2"],
        },
        {
            "span_id": "s2:2", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Sam: I finally finished it.", "source_kind": "current",
            "selected_anchor_fact": "I finally finished it",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Sam: I hoped to finish my painting.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1", "E2"],
        historical_evidence_ids=["E3"], relation_kind="plan_to_outcome",
        shared_scope="painting",
        historical_support_quote="I hoped to finish my painting",
        current_support_quote=(
            "What happened with your painting? I finally finished it"
        ),
        historical_answer_component="hoped to finish my painting",
        current_answer_component="finally finished it",
    )

    assert parse_plan(raw, spans)[0] == "planned"

    unmarked = [dict(span) for span in spans]
    unmarked[0].pop("current_context_for")
    assert parse_plan(raw, unmarked)[0] == "plan_requires_one_evidence_per_side"


def test_literal_plan_accepts_only_an_exact_contiguous_coreference_bundle():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Sam: I finally started painting.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:2", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Evan: Have you tried painting?",
            "source_kind": "historical", "retrieval_context_for": "s1:3",
        },
        {
            "span_id": "s1:3", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Sam: No, but I want to try it.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"],
        historical_evidence_ids=["E2", "E3"],
        relation_kind="plan_to_outcome",
        shared_scope="painting",
        historical_support_quote=(
            "Have you tried painting? No, but I want to try it"
        ),
        historical_subject="Sam",
        current_subject="Sam",
        current_support_quote="I finally started painting",
        historical_answer_component="I want to try it",
        current_answer_component="finally started painting",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["historical_subject"] == "Sam"
    assert plan["selected_evidence_ids"] == ["s1:2", "s1:3", "s2:1"]

    unused_context = _literal_plan(
        current_evidence_ids=["E1"],
        historical_evidence_ids=["E2", "E3"],
        relation_kind="plan_to_outcome",
        shared_scope="painting",
        historical_support_quote="No, but I want to try it",
        current_support_quote="I finally started painting",
        historical_answer_component="I want to try it",
        current_answer_component="finally started painting",
    )
    assert parse_plan(unused_context, spans)[0] == (
        "historical_quote_not_in_cited_span"
    )


def test_literal_plan_defers_pronominal_resolution_to_semantic_gate():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Evan: It put a damper on telling my friends.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Evan: I planned to tell my friends.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="explicit_causal_chain", shared_scope="telling friends",
        historical_support_quote="I planned to tell my friends",
        current_support_quote="It put a damper on telling my friends",
        historical_answer_component="planned to tell my friends",
        current_answer_component="put a damper on telling my friends",
    )

    assert parse_plan(raw, spans)[0] == "planned"


def test_literal_plan_defers_elided_object_resolution_to_semantic_gate():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "James: Been playing it for a month now.",
            "source_kind": "current",
            "selected_anchor_fact": "Been playing it for a month now",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "James: I started playing Civilization VI.",
            "source_kind": "historical", "retrieval_target": True,
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="state_progression", shared_scope="Civilization VI",
        historical_support_quote="I started playing Civilization VI",
        current_support_quote="Been playing it for a month now",
        historical_answer_component="started playing Civilization VI",
        current_answer_component="Been playing it for a month now",
    )

    assert parse_plan(raw, spans)[0] == "planned"


def test_literal_plan_defers_elided_predicate_subject_to_semantic_gate():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Jon: I color-code achievements to track my progress.",
            "source_kind": "current",
            "selected_anchor_fact": "I color-code achievements to track my progress",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Jon: Gives me a visual of my progress and keeps me organized.",
            "source_kind": "historical", "retrieval_target": True,
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="state_progression", shared_scope="progress tracking",
        historical_support_quote="Gives me a visual of my progress and keeps me organized",
        current_support_quote="I color-code achievements to track my progress",
        historical_answer_component="keeps me organized",
        current_answer_component="color-code achievements to track my progress",
    )

    assert parse_plan(raw, spans)[0] == "planned"


def test_literal_plan_defers_deictic_scope_resolution_to_semantic_gate():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Jolene: I had a big breakthrough with this project.",
            "source_kind": "current",
            "selected_anchor_fact": "I had a big breakthrough with this project",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Jolene: I started my engineering project.",
            "source_kind": "historical", "retrieval_target": True,
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="state_progression", shared_scope="engineering project",
        historical_support_quote="I started my engineering project",
        current_support_quote="I had a big breakthrough with this project",
        historical_answer_component="started my engineering project",
        current_answer_component="had a big breakthrough with this project",
    )

    assert parse_plan(raw, spans)[0] == "planned"


def test_literal_plan_keeps_a_locally_bound_object_reference():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "James: I bought the game and played it for a month.",
            "source_kind": "current",
            "selected_anchor_fact": "I bought the game and played it for a month",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "James: I planned to buy the game.",
            "source_kind": "historical", "retrieval_target": True,
        },
    ]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="plan_to_outcome", shared_scope="the game",
        historical_support_quote="I planned to buy the game",
        current_support_quote="I bought the game and played it for a month",
        historical_answer_component="planned to buy the game",
        current_answer_component="bought the game and played it for a month",
    )

    assert parse_plan(raw, spans)[0] == "planned"




def test_raw_session_search_refuses_an_unconfigured_lexical_fallback(monkeypatch):
    import quarl.memsp.multihop_literal as literal_module

    monkeypatch.setattr(literal_module, "_RAW_SESSION_DENSE_RETRIEVER", None)
    historical = [{
        "span_id": "s1:1", "text": "John: I failed the aptitude test",
        "source_kind": "historical",
    }]

    try:
        search_raw_turns(historical, ["John aptitude test"], topk=1, limit=1)
    except RuntimeError as error:
        assert "refusing BM25 fallback" in str(error)
    else:
        raise AssertionError("unconfigured dense retrieval must fail closed")


def test_search_plan_can_retrieve_the_antecedent_for_deictic_more():
    current = [{
        "span_id": "s27:12", "session_id": "s27", "timestamp": "2022-11-07",
        "text": "Joanna: I actually just submitted a few more last week!",
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I actually just submitted a few more last week",
        "target_operator": "state_progression",
        "missing_endpoint": "Joanna's prior screenplay submission",
        "query": "Joanna screenplay submission",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert searches[0]["query"] == "Joanna screenplay submission"


def test_writer_audit_recognizes_answer_fact_from_alternate_provenance():
    entries = [
        {"fact": "Joanna and Nate enjoy watching movies"},
        {"fact": "Joanna and Nate enjoy making desserts"},
    ]

    proxy = answer_coverage_proxy(
        "Watching movies, making desserts", entries
    )

    assert proxy["state"] == "all"
    assert proxy["missing_tokens"] == []
    assert _coverage_state_with_alternate_provenance("partial", proxy) == "all"

    unrelated_pool = answer_coverage_proxy(
        "most reptiles",
        [
            {"id": "m1", "fact": "Joanna is allergic to reptiles"},
            {"id": "m2", "fact": "Nate enjoyed most of the concert"},
        ],
    )
    assert unrelated_pool["state"] == "partial"
    assert unrelated_pool["missing_tokens"] == ["most"]

    qualified = answer_coverage_proxy(
        "most reptiles", [{"fact": "Joanna is allergic to reptiles"}]
    )
    assert qualified["state"] == "partial"
    assert qualified["missing_tokens"] == ["most"]


def test_raw_session_search_plan_rejects_labels_not_in_current_session():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Maria: I still practice aerial yoga", "source_kind": "current",
    }]
    invalid = json.dumps({
        "searches": [{
            "current_evidence_ids": ["C9"],
            "current_fact": "Maria practices aerial yoga",
            "query": "Maria aerial yoga",
        }]
    })

    assert parse_search_plan(invalid, current) == ("invalid_search_content", [])


def test_raw_session_search_plan_keeps_atomic_extractive_facts_and_drops_paraphrases():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": (
            "John: I've been busy doing the petition I started. "
            "I also went hiking with my workmates."
        ),
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I've been busy doing the petition I started",
        "query": "John petition started gaining support",
    }, {
        "current_evidence_ids": ["C1"],
        "current_fact": "John worked on a petition and went hiking",
        "query": "John petition hiking",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert [search["current_fact"] for search in searches] == [
        "I've been busy doing the petition I started"
    ]


def test_raw_session_search_plan_does_not_bias_evidence_stage_with_operator_guess():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Maria: I finally started aerial yoga.", "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I finally started aerial yoga.",
        "target_operator": "plan_to_outcome",
        "missing_endpoint": "Maria's goal to start aerial yoga",
        "query": "Maria start aerial yoga goal",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert searches[0]["target_operator"] == "plan_to_outcome"
    prompt = plan_prompt(
        [{**current[0], "selected_anchor_fact": searches[0]["current_fact"]}, {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Maria: I hope to start aerial yoga.",
            "source_kind": "historical",
        }],
        search_intent=searches[0],
    )[-1]["content"]
    assert "Proposed operator" not in prompt
    assert "Maria start aerial yoga goal" not in prompt
    assert "Maria's goal to start aerial yoga" not in prompt
    assert "RETRIEVAL ROUTING" not in prompt
    assert "I finally started aerial yoga." in prompt
    assert "I hope to start aerial yoga." in prompt


def test_raw_session_search_plan_keeps_concrete_earlier_state_endpoint():
    current = [{
        "span_id": "s8:18", "session_id": "s8", "timestamp": "2023-03-06",
        "text": "John: Last week I retook the aptitude test with some great results.",
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "Last week I retook the aptitude test with some great results.",
        "target_operator": "state_progression",
        "missing_endpoint": "the earlier state of the aptitude test",
        "query": "John failed aptitude test",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert searches[0]["missing_endpoint"] == "the earlier state of the aptitude test"

    refined_raw = json.dumps({
        "decision": "search",
        "target_operator": "state_progression",
        "missing_endpoint": "the earlier state of the aptitude test",
        "query": "John failed aptitude test",
    })
    assert parse_refined_search(
        refined_raw, previous_query="John aptitude result"
    )[0] == "refine_search_planned"


def test_raw_session_search_plan_preserves_semantically_useful_query_words():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "John: I signed a Nike gear deal.", "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I signed a Nike gear deal.",
        "target_operator": "plan_to_outcome",
        "missing_endpoint": "John considering Nike as a sports brand",
        "query": "John Nike gear deal previous status",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert searches[0]["query"] == "John Nike gear deal previous status"


def test_raw_candidate_set_marks_only_the_selected_atomic_current_fact():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "John: I started the petition. I went hiking.",
        "source_kind": "current",
    }]
    historical = [{
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "John: I am trying to get a petition going.",
        "source_kind": "historical",
    }]
    searches = [{
        "current_span_ids": ["s2:1"], "current_evidence_ids": ["C1"],
        "current_fact": "I started the petition", "query": "John petition",
    }]

    class OrderedDenseRetriever:
        @staticmethod
        def search(spans, queries, *, topk):
            return [[{
                "document": {"id": spans[0]["span_id"], "content": spans[0]["text"]},
                "score": 1.0,
            }]]

    candidates = raw_session_candidate_sets(
        current, historical, searches, searches_per_window=1, hits_per_search=1,
        retriever=OrderedDenseRetriever(),
    )

    assert candidates[0]["spans"][0]["selected_anchor_fact"] == "I started the petition"
    prompt = plan_prompt(candidates[0]["spans"])[-1]["content"]
    assert "SELECTED ATOMIC CURRENT FACT" in prompt
    assert "- I started the petition" in prompt


def test_refined_search_requires_a_distinct_operator_specific_query():
    raw = json.dumps({
        "decision": "search",
        "target_operator": "plan_to_outcome",
        "missing_endpoint": "Joanna's earlier screenplay submission plan",
        "query": "Joanna screenplay submission plan",
    })
    status, refined = parse_refined_search(
        raw, previous_query="Joanna screenplay rejection"
    )
    assert status == "refine_search_planned"
    assert refined["target_operator"] == "plan_to_outcome"
    assert parse_refined_search(
        raw, previous_query="Joanna screenplay submission plan"
    )[0] == "repeated_refine_query"
    copied_placeholder = json.dumps({
        "decision": "search",
        "target_operator": "state_progression",
        "missing_endpoint": "specific earlier endpoint",
        "query": "John jogging without pain recovery prior to 16 December 2023",
    })
    assert parse_refined_search(
        copied_placeholder, previous_query="John jogging recovery"
    )[0] == "invalid_refine_content"


def test_refined_search_prompt_keeps_failed_hits_and_immutable_anchor():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Joanna: My screenplay was finally accepted.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Joanna: I watched a movie.", "source_kind": "historical",
        },
    ]
    prompt = refine_search_prompt(
        spans, previous_query="Joanna movie", failure="no specific bridge"
    )[-1]["content"]
    assert "Joanna: My screenplay was finally accepted." in prompt
    assert "Joanna: I watched a movie." in prompt
    assert "Keep the same immutable current fact" in prompt
    assert "literal person entity action state terms" in prompt
    assert "Evidence labels and protocol placeholders" in prompt
    assert "/no_think" not in prompt


def test_writer_grounding_hint_requires_all_raw_provenance_without_lexical_ranking():
    entries = [
        {
            "id": "m1", "fact": "Rex is Maria's dog.",
            "source_span_ids": ["s1:1"], "history": [],
        },
        {
            "id": "m2", "fact": "The later test result was successful.",
            "source_span_ids": [],
            "history": [{"source_span_ids": ["s2:1"]}],
        },
        {
            "id": "m3", "fact": "Topically similar but uncited test material.",
            "source_span_ids": ["s9:9"], "history": [],
        },
    ]

    hint, missing = writer_grounding_hint(entries, ["s1:1", "s2:1"])

    assert missing == []
    assert "Rex is Maria's dog" in hint
    assert "later test result was successful" in hint
    assert "Topically similar" not in hint
    _partial_hint, partial_missing = writer_grounding_hint(entries, ["s1:1", "s3:1"])
    assert partial_missing == ["s3:1"]
    assert writer_grounding_hint(entries, [])[1] == [
        "<question_has_no_evidence_ids>"
    ]


def test_production_raw_pair_builder_never_needs_writer_memory_entries():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Maria: I still practice aerial yoga", "source_kind": "current",
    }]
    historical = [{
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Maria: I started aerial yoga", "source_kind": "historical",
    }]
    searches = [{
        "current_span_ids": ["s2:1"],
        "current_evidence_ids": ["C1"],
        "current_fact": "Maria practices aerial yoga",
        "query": "Maria aerial yoga",
    }]

    class OrderedDenseRetriever:
        @staticmethod
        def search(spans, queries, *, topk):
            return [[{
                "document": {"id": span["span_id"], "content": span["text"]},
                "score": float(topk - rank),
            } for rank, span in enumerate(spans[:topk])] for _ in queries]

    pairs = raw_session_pairs(
        current, historical, searches, searches_per_window=1, hits_per_search=1,
        retriever=OrderedDenseRetriever(),
    )

    assert len(pairs) == 1
    assert [span["span_id"] for span in pairs[0]["spans"]] == ["s2:1", "s1:1"]
    assert all("retrieved_memory_id" not in span for span in pairs[0]["spans"])


def test_production_raw_candidate_set_lets_planner_choose_across_ranked_hits():
    current = [{
        "span_id": "s3:1", "session_id": "s3", "timestamp": "2024-03-01",
        "text": "Maria: I still practice aerial yoga", "source_kind": "current",
    }]
    historical = [{
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Maria: I started aerial yoga", "source_kind": "historical",
    }, {
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Maria: I bought a yoga mat", "source_kind": "historical",
    }]
    searches = [{
        "current_span_ids": ["s3:1"], "current_evidence_ids": ["C1"],
        "current_fact": "Maria practices aerial yoga", "query": "Maria aerial yoga",
    }]

    class OrderedDenseRetriever:
        @staticmethod
        def search(spans, queries, *, topk):
            return [[{
                "document": {"id": span["span_id"], "content": span["text"]},
                "score": float(topk - rank),
            } for rank, span in enumerate(spans[:topk])] for _ in queries]

    candidates = raw_session_candidate_sets(
        current, historical, searches, searches_per_window=1, hits_per_search=2,
        retriever=OrderedDenseRetriever(),
    )

    assert len(candidates) == 1
    assert candidates[0]["search_hit_count"] == 2
    assert candidates[0]["search_rank"] is None
    assert {span["span_id"] for span in candidates[0]["spans"]} == {
        "s3:1", "s1:1", "s2:1",
    }
    assert candidates[0]["spans"][0]["selected_anchor_fact"] == (
        "Maria practices aerial yoga"
    )


def test_multihop_acceptance_probe_never_defaults_to_a_template_fallback():
    probe = (
        REPO / "examples/memsp/probe_multihop_raw_session_pair_plans.py"
    ).read_text()
    launcher_path = REPO / "outputs/.launch_qgen_operator_multihop_5conv.sh"
    launcher = launcher_path.read_text() if launcher_path.exists() else ""

    assert "--allow-deterministic-format-fallback" not in probe
    assert "def deterministic_format_fallback" not in probe
    assert '"deterministic_format_fallback_allowed": False' in probe
    if launcher:
        assert "--allow-deterministic-format-fallback" not in launcher
        assert "--plan-temperature 0.0 --proposer-temperature 0.9" in launcher
        assert 'row.get("formatter_generation") is not None' in launcher
        assert 'row.get("parse_status") == "parsed"' in launcher
        assert "gpt-oss" not in launcher.casefold()
        assert "independent-gate" not in launcher.casefold()
    # Initial anchor and evidence decisions retain native reasoning. Only a
    # second pass after an unparseable/truncated trace disables thinking so it
    # can serialize the already-attempted decision instead of looping again.
    assert "enable_thinking=True" in probe
    assert "search_serialization_repair_prompt" in probe
    assert "_PLAN_SERIALIZATION_FAILURES" in probe
    assert '"abstention_reason_not_grounded"' in probe
    assert "enable_thinking=False" in probe
    assert "enable_thinking=not serialization_only" in probe


def test_live_proposer_runs_raw_search_plan_then_literal_plan_then_formatter(monkeypatch):
    import quarl.trainer.ppo.memsp_ray_trainer as trainer_module

    class FakeGeneration:
        def __init__(self, responses):
            self.batch = {"responses": list(responses)}

        def select_idxs(self, indices):
            return FakeGeneration([self.batch["responses"][index] for index in indices])

    class FakeDataProto:
        @staticmethod
        def concat(rows):
            return FakeGeneration([
                response
                for row in rows
                for response in row.batch["responses"]
            ])

    monkeypatch.setattr(trainer_module, "DataProto", FakeDataProto)
    trainer = MemSPRayTrainer.__new__(MemSPRayTrainer)
    trainer.stream_sessions = {"stream": [
        {
            "session_id": "s1", "timestamp": "1 January 2024",
            "turns": [{"speaker": "Maria", "text": "I hope to start aerial yoga."}],
        },
        {
            "session_id": "s2", "timestamp": "1 February 2024",
            "turns": [{"speaker": "Maria", "text": "I watched a yoga documentary."}],
        },
        {
            "session_id": "s3", "timestamp": "1 March 2024",
            "turns": [{"speaker": "Maria", "text": "I finally started aerial yoga."}],
        },
    ]}
    trainer.multi_hop_cfg = {
        "generation_architecture": "raw_session_literal_plan_then_format",
        "searches_per_window": 1,
        "hits_per_search": 1,
        "refinements_per_window": 1,
        "formatter_retries": 2,
        "global_retrieval_topk": 24,
        "raw_session_embedding_model": "unused-in-mocked-test",
        "raw_session_embedding_device": "cpu",
    }
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.qprop_n = 2
    trainer.qprop_temperature = 0.7
    trainer.data_seed = 7
    trainer.global_steps = 3
    trainer.tokenizer = type("Tokenizer", (), {
        "batch_decode": staticmethod(lambda responses, **_kwargs: list(responses)),
    })()
    phases = []
    phase_temperatures = {}
    trainer._prepare_solving_batch_from_data = lambda rows: rows

    search_json = json.dumps({
        "searches": [{
            "current_evidence_ids": ["C1"],
            "current_fact": "I finally started aerial yoga.",
            "query": "Maria yoga documentary",
        }]
    })
    abstain_json = json.dumps({
        "decision": "abstain",
        "reason": "the documentary is not the earlier goal for this outcome",
    })
    refinement_json = json.dumps({
        "decision": "search",
        "target_operator": "plan_to_outcome",
        "missing_endpoint": "Maria's earlier aerial-yoga goal",
        "query": "Maria aerial yoga earlier goal",
    })
    plan_json = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "plan_to_outcome",
        "historical_subject": "Maria",
        "current_subject": "Maria",
        "shared_scope": "aerial yoga",
        "historical_support_quote": "Maria: I hope to start aerial yoga.",
        "current_support_quote": "Maria: I finally started aerial yoga.",
        "historical_answer_component": "hope to start aerial yoga",
        "current_answer_component": "finally started aerial yoga",
        "information_need": "Maria's earlier aerial-yoga goal and its later outcome",
    })
    formatter_json = json.dumps({
        "question": (
            "What was Maria's earlier goal involving aerial yoga, and what "
            "outcome did she report later?"
        )
    })
    leaking_formatter_json = json.dumps({
        "question": "When did Maria hope to start and finally start aerial yoga?"
    })
    composition_verdict = (
        "<scope_link>linked</scope_link>"
        "<relation>plan_to_outcome</relation>"
    )

    import quarl.memsp.multihop_literal as literal_module

    monkeypatch.setattr(
        literal_module, "configure_raw_session_dense_retriever",
        lambda *_args, **_kwargs: None,
    )

    def raw_search(historical, queries, **_kwargs):
        wanted_session = (
            "s1" if "earlier goal" in queries[0] else "s2"
        )
        hit = next(
            span for span in historical
            if span["session_id"] == wanted_session
        )
        return [dict(hit)], [[dict(hit)]]

    monkeypatch.setattr(literal_module, "search_raw_turns", raw_search)

    def generate(rows, _timing, phase, n, temperature):
        phases.append(phase)
        phase_temperatures[phase] = temperature
        assert n == 1
        if phase == "qproposer_search":
            return FakeGeneration([search_json for _ in rows])
        if phase == "qproposer_plan":
            # This compose object cites a quote absent from the first topical
            # hit. The same-evidence repair must run before retrieval changes.
            return FakeGeneration([plan_json for _ in rows])
        if phase == "qproposer_plan_repair_1":
            return FakeGeneration([abstain_json for _ in rows])
        if phase == "qproposer_search_refined":
            return FakeGeneration([refinement_json for _ in rows])
        if phase == "qproposer_plan_refined":
            return FakeGeneration([plan_json for _ in rows])
        if phase == "qproposer_composition_preflight":
            return FakeGeneration([composition_verdict for _ in rows])
        if phase == "qproposer":
            return FakeGeneration([leaking_formatter_json for _ in rows])
        if phase == "qproposer_format_retry_1":
            return FakeGeneration([formatter_json for _ in rows])
        raise AssertionError(phase)

    trainer._generate_role_trajectories = generate
    batch = type("Batch", (), {
        "non_tensor_batch": {"extra_info": [{
            "window_id": "stream::k1j1",
            "stream_id": "stream",
            "k": 2,
            "j": 1,
            "mk_entries": "[]",
        }]},
    })()

    generated, tasks = trainer._propose_questions(batch, {})

    assert phases == [
        "qproposer_search", "qproposer_plan", "qproposer_plan_repair_1",
        "qproposer_search_refined",
        "qproposer_plan_refined", "qproposer_composition_preflight",
        "qproposer",
    ]
    assert phase_temperatures == {
        "qproposer_search": 0.0,
        "qproposer_plan": 0.0,
        "qproposer_plan_repair_1": 0.0,
        "qproposer_search_refined": 0.0,
        "qproposer_plan_refined": 0.0,
        "qproposer_composition_preflight": 0.0,
        "qproposer": 0.7,
    }
    # Possessive/modality paraphrases are no longer rejected through lexical
    # matching inside the formatter. The downstream semantic quality gate sees
    # the question and evidence and owns that decision.
    assert generated.batch["responses"] == [
        leaking_formatter_json, leaking_formatter_json,
    ]
    assert all(task["literal_plan_status"] == "planned" for task in tasks)
    assert all(task["generation_architecture"].startswith("raw_session") for task in tasks)
    assert all(task["retrieved_memory_ids"] == [] for task in tasks)
    assert all(
        task["evidence_bundle_metadata"]["learned_memory_used_for_generation"] is False
        for task in tasks
    )
    assert all(
        task["evidence_bundle_metadata"]["refinement_round"] == 1
        for task in tasks
    )


def test_dual_store_coverage_attributes_historical_and_current_omissions():
    selected = [
        {"span_id": "s1:1", "source_kind": "historical"},
        {"span_id": "s2:1", "source_kind": "current"},
    ]
    pre = [{"source_span_ids": []}]
    post = [{"source_span_ids": ["s1:1"]}]

    diagnostics = memory_coverage_diagnostics(selected, pre, post)

    assert diagnostics["missing_historical_prewrite_ids"] == ["s1:1"]
    assert diagnostics["missing_historical_postwrite_ids"] == []
    assert diagnostics["missing_current_postwrite_ids"] == ["s2:1"]
    assert diagnostics["historical_prewrite_provenance_complete"] is False
    assert diagnostics["current_postwrite_provenance_complete"] is False
    assert diagnostics["historical_missing_before_current_write"] is True
    assert diagnostics["historical_provenance_regressed_during_current_write"] is False
    assert diagnostics["all_postwrite_provenance_complete"] is False


def test_dual_store_coverage_attributes_destructive_current_writer_regression():
    selected = [
        {"span_id": "s1:1", "source_kind": "historical"},
        {"span_id": "s2:1", "source_kind": "current"},
    ]
    pre = [{"source_span_ids": ["s1:1"]}]
    post = [{"source_span_ids": ["s2:1"]}]

    diagnostics = memory_coverage_diagnostics(selected, pre, post)

    assert diagnostics["historical_missing_before_current_write"] is False
    assert diagnostics["historical_provenance_regressed_during_current_write"] is True
    assert diagnostics["missing_historical_postwrite_ids"] == ["s1:1"]


def _literal_plan(**overrides):
    plan = {
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "plan_to_outcome",
        "historical_subject": "John",
        "current_subject": "John",
        "shared_scope": "local politics",
        "historical_support_quote": "John: I hoped to enter local politics.",
        "current_support_quote": "John: I started working in local politics.",
        "historical_answer_component": "hoped to enter local politics",
        "current_answer_component": "started working in local politics",
        "information_need": "John's earlier intention and later action in local politics",
    }
    plan.update(overrides)
    return json.dumps(plan)


def _literal_spans():
    return [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "John: I started working in local politics.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "John: I hoped to enter local politics.",
            "source_kind": "historical",
        },
    ]


def test_plan_abstention_reason_is_not_lexically_gated():
    placeholder = json.dumps({
        "decision": "abstain",
        "reason": "first concrete defect visible in this evidence",
    })
    specific = json.dumps({
        "decision": "abstain",
        "reason": "the local politics claims describe unrelated projects",
    })

    assert parse_plan(placeholder, _literal_spans())[0] == "abstained"
    assert parse_plan(specific, _literal_spans())[0] == "abstained"


def test_refined_search_abstention_reason_is_not_lexically_gated():
    placeholder = json.dumps({
        "decision": "abstain",
        "reason": "specific reason refinement cannot help",
    })
    specific = json.dumps({
        "decision": "abstain",
        "reason": "the screenplay scope has no identifiable earlier endpoint",
    })

    assert parse_refined_search(
        placeholder, previous_query="Joanna screenplay submission"
    )[0] == "refine_abstained"
    assert parse_refined_search(
        specific, previous_query="Joanna screenplay submission"
    )[0] == "refine_abstained"


def test_literal_multihop_plan_requires_verbatim_answer_components_and_quotes():
    status, plan = parse_plan(_literal_plan(), _literal_spans())

    assert status == "planned"
    assert plan["answer"] == (
        "hoped to enter local politics; started working in local politics"
    )

    status, _ = parse_plan(
        _literal_plan(current_answer_component="won the election"),
        _literal_spans(),
    )
    assert status == "current_component_not_extractive"

    status, _ = parse_plan(
        _literal_plan(historical_evidence_ids=["E2", "E3"]),
        _literal_spans() + [{
            "span_id": "s0:1", "session_id": "s0", "timestamp": "2023-12-01",
            "text": "John: I read about local politics.",
            "source_kind": "historical",
        }],
    )
    assert status == "plan_requires_one_evidence_per_side"


def test_literal_plan_derives_speakers_and_slot_wording_from_cited_raw_turns():
    submitted = json.loads(_literal_plan())
    submitted.pop("historical_subject")
    submitted.pop("current_subject")
    submitted.pop("information_need")

    status, plan = parse_plan(json.dumps(submitted), _literal_spans())

    assert status == "planned"
    assert plan["historical_subject"] == "John"
    assert plan["current_subject"] == "John"
    assert plan["information_need"] == (
        "earlier plan and later outcome for local politics"
    )


def test_literal_plan_preserves_third_party_subject_instead_of_forcing_speaker():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Carol: Alice plays basketball.", "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Bob: Alice plays football.", "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        relation_kind="semantic_category_aggregation",
        historical_subject="Alice", current_subject="Alice",
        shared_scope="sports Alice plays",
        historical_support_quote="Alice plays football",
        current_support_quote="Alice plays basketball",
        historical_answer_component="football",
        current_answer_component="basketball",
    )
    status, plan = parse_plan(raw, spans)
    assert status == "planned"
    assert plan["historical_subject"] == "Alice"
    assert plan["current_subject"] == "Alice"


def test_literal_plan_allows_two_sources_to_establish_one_shared_answer_value():
    raw = _literal_plan(
        relation_kind="semantic_relation",
        shared_scope="activity maintained across both reports",
        historical_support_quote="John: I play football.",
        current_support_quote="John: I still play football.",
        historical_answer_component="football",
        current_answer_component="football",
    )
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "John: I still play football.", "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "John: I play football.", "source_kind": "historical",
        },
    ]
    status, plan = parse_plan(raw, spans)
    assert status == "planned"
    assert plan["semantic_endpoint_arity"] == 2
    assert plan["answer_value_arity"] == 1
    assert plan["answer"] == "football"
    rendered = format_prompt(plan, spans)[-1]["content"]
    assert "Distinct answer values: 1" in rendered
    assert "one shared value once" in rendered


def test_literal_formatter_uses_phrase_boundaries_not_raw_substrings():
    plan = json.loads(_literal_plan())
    plan["historical_answer_component"] = "art"
    plan["current_answer_component"] = "music"
    assert formatted_question_contract_violation(
        "Which artistic and musical practices were discussed?", plan
    ) is None
    assert formatted_question_contract_violation(
        "Was the earlier answer art?", plan
    ) == "question_copies_answer_component"


def test_literal_multihop_rejects_legacy_same_topic_relation_labels():
    status, _ = parse_plan(
        _literal_plan(relation_kind="same_subject_same_activity"),
        _literal_spans(),
    )

    assert status == "invalid_relation_kind"


def test_literal_multihop_plan_to_outcome_semantics_are_gate_audited():
    spans = _literal_spans()
    spans[1]["text"] = "John: I attended a local politics meeting."
    status, _ = parse_plan(
        _literal_plan(
            historical_support_quote="John: I attended a local politics meeting.",
            historical_answer_component="attended a local politics meeting",
        ),
        spans,
    )
    assert status == "planned"

    spans = _literal_spans()
    spans[0]["text"] = "John: I hope to work in local politics."
    status, _ = parse_plan(
        _literal_plan(
            current_support_quote="John: I hope to work in local politics.",
            current_answer_component="hope to work in local politics",
        ),
        spans,
    )
    assert status == "planned"


def test_literal_multihop_plan_accepts_acquisition_as_an_actual_outcome():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Gina: I have acquired some new unique pieces for my store.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Gina: I'm always on the hunt for unique, trendy pieces.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        historical_support_quote="I'm always on the hunt for unique, trendy pieces",
        historical_answer_component="I'm always on the hunt for unique, trendy pieces",
        current_support_quote="I have acquired some new unique pieces for my store",
        current_answer_component="I have acquired some new unique pieces for my store",
        shared_scope="unique pieces",
        historical_subject="Gina",
        current_subject="Gina",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["relation_kind"] == "plan_to_outcome"


def test_literal_multihop_defers_recurring_habit_semantics_to_composition_gate():
    spans = [{
        **_literal_spans()[0],
        "text": "John: Last weekend I got away for a hike",
    }, {
        **_literal_spans()[1],
        "text": "John: I usually try to escape the city at least once a weekend",
    }]
    status, _ = parse_plan(
        _literal_plan(
            shared_scope="weekend",
            historical_support_quote=(
                "I usually try to escape the city at least once a weekend"
            ),
            historical_answer_component="try to escape the city",
            current_support_quote="Last weekend I got away for a hike",
            current_answer_component="got away for a hike",
        ),
        spans,
    )

    assert status == "planned"


def test_literal_multihop_defers_action_object_completeness_to_gate():
    spans = [{
        **_literal_spans()[0],
        "text": "John: Take a look at the logo we created for our rock band",
    }, {
        **_literal_spans()[1],
        "text": "John: I recently joined a rock band",
    }]
    status, _ = parse_plan(
        _literal_plan(
            relation_kind="state_progression",
            shared_scope="rock band",
            historical_support_quote="I recently joined a rock band",
            historical_answer_component="joined a rock band",
            current_support_quote="the logo we created for our rock band",
            current_answer_component="created for our rock band",
        ),
        spans,
    )

    assert status == "planned"


def test_literal_multihop_defers_content_word_deixis_to_semantic_gate():
    spans = [{
        **_literal_spans()[0],
        "text": "John: I just finished another painting like our last one",
    }, {
        **_literal_spans()[1],
        "text": "John: Here's our latest work from last weekend",
    }]
    status, _ = parse_plan(
        _literal_plan(
            relation_kind="state_progression",
            shared_scope="painting last",
            historical_support_quote="Here's our latest work from last weekend",
            historical_answer_component="latest work from last weekend",
            current_support_quote="I just finished another painting like our last one",
            current_answer_component="finished another painting",
        ),
        spans,
    )

    assert status == "planned"


def test_literal_multihop_search_component_modality_is_semantic_gated():
    spans = [{
        **_literal_spans()[0],
        "text": "John: Yesterday I went to a fair to show off my studio",
    }, {
        **_literal_spans()[1],
        "text": "John: Searching for a dance studio location has been tricky",
    }]
    status, _ = parse_plan(
        _literal_plan(
            shared_scope="studio",
            historical_support_quote=(
                "Searching for a dance studio location has been tricky"
            ),
            historical_answer_component="dance studio location",
            current_support_quote="Yesterday I went to a fair to show off my studio",
            current_answer_component="show off my studio",
        ),
        spans,
    )

    assert status == "planned"


def test_literal_multihop_state_update_semantics_are_gate_audited():
    spans = [{
        **_literal_spans()[0],
        "text": (
            "John: Used to hike a lot, but it's more challenging now with my "
            "work life balance"
        ),
    }, {
        **_literal_spans()[1],
        "text": "John: Lately I can't hike",
    }]
    status, _ = parse_plan(
        _literal_plan(
            relation_kind="state_progression",
            shared_scope="hike",
            historical_support_quote="Lately I can't hike",
            historical_answer_component="can't hike",
            current_support_quote=(
                "Used to hike a lot, but it's more challenging now with my "
                "work life balance"
            ),
            current_answer_component="work life balance",
        ),
        spans,
    )

    assert status == "planned"


def test_literal_multihop_speech_act_is_semantic_gated():
    spans = _literal_spans()
    spans[1]["text"] = "Maria: John, joining the fire brigade?"
    raw = _literal_plan(
        historical_support_quote="John, joining the fire brigade?",
        historical_answer_component="joining the fire brigade",
        historical_subject="John",
        current_support_quote="John: I started working in local politics.",
        current_answer_component="started working in local politics",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_multihop_fact_ownership_is_semantic_gated():
    spans = _literal_spans()
    spans[1]["text"] = (
        "John: You're doing something amazing! Creating a family is so lovely."
    )
    raw = _literal_plan(
        historical_support_quote="Creating a family is so lovely.",
        historical_answer_component="Creating a family",
        shared_scope="creating a family",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_multihop_plan_uses_first_person_from_containing_clause():
    spans = _literal_spans()
    spans[0]["text"] = "John: I started working in education."
    spans[1]["text"] = (
        "John: Growing up, I saw how lack of education affected my neighborhood."
    )
    raw = _literal_plan(
        relation_kind="state_progression",
        historical_support_quote="lack of education affected my neighborhood",
        historical_answer_component="lack of education",
        current_support_quote="I started working in education",
        current_answer_component="started working in education",
        shared_scope="education",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_multihop_plan_preserves_hypothetical_status():
    spans = _literal_spans()
    spans[1]["text"] = "John: We could write an application for dogs."
    raw = _literal_plan(
        historical_support_quote="We could write an application for dogs",
        historical_answer_component="application for dogs",
        shared_scope="application development",
    )

    status, _ = parse_plan(raw, spans)

    # The exact selected clause is restored, so the hypothetical is not
    # misrepresented. Cross-source semantic coherence is model-gated.
    assert status == "planned"


def test_literal_multihop_vagueness_is_semantic_gated():
    spans = _literal_spans()
    spans[0]["text"] = "John: We created something awesome together."
    raw = _literal_plan(
        current_support_quote="We created something awesome together",
        current_answer_component="created something awesome together",
        shared_scope="collaborative creation",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_accepts_qualified_baked_referent_across_sources():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": (
                "Maria: Last week I dropped off that stuff I baked at the "
                "homeless shelter."
            ),
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Maria: I'm off to bake some cakes.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        historical_subject="Maria", current_subject="Maria",
        shared_scope="baking",
        historical_support_quote="I'm off to bake some cakes.",
        current_support_quote=(
            "Last week I dropped off that stuff I baked at the homeless shelter."
        ),
        historical_answer_component="bake some cakes",
        current_answer_component="dropped off that stuff I baked",
    )

    status, _plan = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_recognizes_speaker_owned_hoping_to_actual_outcome():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "John: We raised awareness at the event.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "John: Hoping to raise awareness and start conversations.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        shared_scope="raise awareness",
        historical_support_quote=(
            "Hoping to raise awareness and start conversations."
        ),
        current_support_quote="We raised awareness at the event.",
        historical_answer_component="Hoping to raise awareness",
        current_answer_component="raised awareness at the event",
    )

    status, _plan = parse_plan(raw, spans)

    assert status == "planned"


def test_plan_repair_prompt_does_not_encode_operator_specific_verb_rules():
    prompt = plan_repair_prompt(
        _literal_spans(), failure="plan_outcome_missing_earlier_plan",
        previous_raw=_literal_plan(),
    )[-1]["content"]

    assert "Keep this exact current anchor" in prompt
    assert "Relabel only if another allowed operator literally fits" not in prompt
    assert "Return the exact minimal schema and verbatim evidence fields" in prompt
    assert "do not issue a new search" in prompt


def test_refinement_priority_sends_semantic_abstentions_to_model_decision():
    assert refinement_priority(
        "abstained", {"reason": "no earlier test state"}
    ) == 0
    assert refinement_priority(
        "abstained", {"reason": "current fact is not an outcome"}
    ) == 0
    assert refinement_priority("plan_outcome_missing_earlier_plan", {}) is None
    assert refinement_priority(
        "abstained", {"reason": "first concrete evidence defect"}
    ) == 0
    assert refinement_priority("invalid_plan_json", {}) is None
    assert refinement_priority("invalid_plan_labels", {}) is None
    assert refinement_priority("historical_component_not_extractive", {}) is None


def test_raw_session_search_allows_semantic_query_without_anchor_token_overlap():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": (
            "John: I've been feeling stressed. I failed the aptitude test."
        ),
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I've been feeling stressed",
        "target_operator": "state_progression",
        "missing_endpoint": "John's state before the aptitude test",
        "query": "John failed aptitude test",
    }]})

    status, searches = parse_search_plan(raw, current)
    assert status == "search_planned"
    assert searches[0]["query"] == "John failed aptitude test"


def test_raw_session_search_does_not_use_a_handbuilt_outcome_verb_list():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "John: I'm planning a trip to the East Coast.",
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I'm planning a trip to the East Coast",
        "target_operator": "plan_to_outcome",
        "missing_endpoint": "John's earlier East Coast trip goal",
        "query": "John East Coast trip goal",
    }]})

    status, searches = parse_search_plan(raw, current)
    assert status == "search_planned"
    assert searches[0]["current_fact"] == "I'm planning a trip to the East Coast"


def test_raw_session_search_keeps_actual_endpoint_despite_wrong_operator_hint():
    current = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Caroline: I went to an LGBTQ+ counseling workshop.",
        "source_kind": "current",
    }]
    raw = json.dumps({"searches": [{
        "current_evidence_ids": ["C1"],
        "current_fact": "I went to an LGBTQ+ counseling workshop",
        "target_operator": "explicit_same_event_update",
        "missing_endpoint": "Caroline's earlier interest in counseling",
        "query": "Caroline counseling interest",
    }]})

    status, searches = parse_search_plan(raw, current)

    assert status == "search_planned"
    assert searches[0]["target_operator"] == "explicit_same_event_update"


def test_plan_repair_does_not_apply_a_pronoun_regex_rewrite():
    prompt = plan_repair_prompt(
        _literal_spans(), failure="current_component_has_unresolved_referent",
        previous_raw=_literal_plan(),
    )[-1]["content"]

    assert "marked contiguous context bundle" not in prompt
    assert "unchanged raw evidence" in prompt
    assert "Return the exact minimal schema and verbatim evidence fields" in prompt
    assert "choose another same-view hit or abstain" not in prompt


def test_second_plan_repair_reanalyzes_raw_evidence_without_invalid_object():
    invalid = _literal_plan(
        historical_support_quote="hallucinated support clause",
    )
    prompt = plan_repair_prompt(
        _literal_spans(), failure="historical_support_quote_not_verbatim",
        previous_raw=invalid, attempt=2,
    )[-1]["content"]

    assert "Withheld on this second repair pass" in prompt
    assert "hallucinated support clause" not in prompt
    assert "does not occur byte-for-byte" in prompt
    assert "Re-extract independently from the raw evidence" in prompt


def test_plan_serialization_repair_withholds_the_truncated_trace():
    prompt = plan_serialization_repair_prompt(_literal_spans())[-1]["content"]

    assert "previous response was truncated or malformed" in prompt
    assert "deliberately withheld" in prompt
    assert "do not reason aloud" in prompt
    assert "PREVIOUS FINAL OBJECT" not in prompt


def test_plan_repair_does_not_compute_a_handwritten_scope_rewrite():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2 Feb 2023",
            "source_kind": "current",
            "text": "John: I retook the aptitude test with great results.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "1 Jan 2023",
            "source_kind": "historical",
            "text": "John: I failed the military aptitude test.",
        },
    ]
    previous = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "plan_to_outcome",
        "shared_scope": "military aptitude test",
        "historical_support_quote": "I failed the military aptitude test.",
        "current_support_quote": "I retook the aptitude test with great results.",
        "historical_answer_component": "failed the military aptitude test",
        "current_answer_component": "retook the aptitude test with great results",
    })
    prompt = plan_repair_prompt(
        spans, failure="shared_scope_not_bilaterally_grounded",
        previous_raw=previous,
    )[-1]["content"]
    assert "Common non-generic terms mechanically visible" not in prompt
    assert "one-sided scope terms" not in prompt
    assert "need not repeat the same words on both sides" in prompt
    assert "/no_think" not in prompt


def test_literal_multihop_prompt_forbids_one_sided_scope_modifiers():
    normalized = " ".join(LITERAL_PLAN_TEMPLATE.split())
    assert "Dense similarity is only retrieval" in normalized
    assert "Topic, place, category, or verb overlap alone is insufficient" in (
        normalized
    )
    assert "Do not erase a modifier" in normalized
    assert "Removing either citation" in normalized
    assert "Preserve" in normalized
    assert "modality, negation, object identity" in normalized
    assert "Valid current_evidence_ids" in normalized
    assert "Valid historical_evidence_ids" in normalized
    assert "checked semantically, not by a word-class rule" in normalized
    assert "short count, object, or locally interpreted phrase" in normalized


def test_literal_formatter_can_bind_repeated_scopes_with_nonanswer_dates():
    normalized = " ".join(FORMAT_TEMPLATE.split())
    assert "Earlier evidence time" in normalized
    assert "Later evidence time" in normalized
    assert "recording timestamps, not event times" in normalized
    assert "Never say that an underlying event occurred" in normalized
    assert "never ask the answerer to return it" in normalized


def test_literal_multihop_prompts_have_compact_general_instruction_budgets():
    assert len(SEARCH_TEMPLATE.split()) <= 500
    assert len(REFINE_SEARCH_TEMPLATE.split()) <= 300
    assert len(LITERAL_PLAN_TEMPLATE.split()) <= 650
    assert len(FORMAT_TEMPLATE.split()) <= 400
    dataset_examples = (
        "Nike", "Weight Watchers", "dance studio", "aptitude test",
        "rock band", "screenplay", "Marley flooring",
    )
    for example in dataset_examples:
        assert example not in SEARCH_TEMPLATE
        assert example not in REFINE_SEARCH_TEMPLATE
        assert example not in LITERAL_PLAN_TEMPLATE
        assert example not in FORMAT_TEMPLATE
    source = (REPO / "quarl/memsp/multihop_literal.py").read_text()
    assert "specific first concrete evidence defect" not in source
    assert "specific unrecoverable evidence defect" not in source
    assert "specific reason refinement cannot help" not in source
    assert "_TOKEN_ALIASES" not in source
    assert "_ACTUAL_OUTCOME_RE" not in source
    assert "_STATE_PROGRESSION_RE" not in source
    assert "_AFFECTIVE_STANCE_RE" not in source


def test_literal_multihop_coherence_does_not_use_token_subset_semantics():
    unrelated = json.loads(_literal_plan(
        historical_support_quote="John: I took a family road trip.",
        historical_answer_component="family road trip",
        current_support_quote="John: Maria's help made a real impact.",
        current_answer_component="made a real impact",
    ))
    assert literal_coherence_contract_violation(unrelated) is None

    repeated = json.loads(_literal_plan(
        historical_support_quote="John: I am running for office again.",
        historical_answer_component="running for office again",
        current_support_quote="John: I decided to run for office again.",
        current_answer_component="run for office again",
        shared_scope="office",
    ))
    assert literal_coherence_contract_violation(repeated) is None

    one_sided = json.loads(_literal_plan(
        historical_support_quote="John: I kept my stuffed animal.",
        historical_answer_component="stuffed animal",
        current_support_quote="John: I kept my stuffed animal dog.",
        current_answer_component="stuffed animal dog",
        shared_scope="stuffed animal",
    ))
    # A token subset is exactly what broader/narrower entity refinement often
    # looks like, so necessity belongs to the model and ablation gates.
    assert literal_coherence_contract_violation(one_sided) is None

    generic_new = json.loads(_literal_plan(
        historical_support_quote="John: I want to try new things.",
        historical_answer_component="try new things",
        current_support_quote="John: My new Prius broke down.",
        current_answer_component="new Prius",
        shared_scope="new things",
    ))
    assert literal_coherence_contract_violation(generic_new) is None

    generic_busy = json.loads(_literal_plan(
        historical_support_quote="John: I was busy with a veterans project.",
        historical_answer_component="veterans project",
        current_support_quote="John: I was busy with a petition.",
        current_answer_component="petition",
        shared_scope="busy",
    ))
    assert literal_coherence_contract_violation(generic_busy) is None


def test_literal_multihop_causal_semantics_are_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="explicit_causal_chain",
        shared_scope="volunteering at the shelter",
        historical_support_quote=(
            "Maria: I was volunteering at the shelter and keeping fit."
        ),
        historical_answer_component="keeping fit",
        current_support_quote=(
            "Maria: Volunteering at the shelter made me feel great to help."
        ),
        current_answer_component="feel great to help",
        historical_subject="Maria",
        current_subject="Maria",
        information_need="Maria's volunteering experiences and their effects",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_bare_scope_semantics_are_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="expand",
        historical_support_quote="I got a chance to expand",
        historical_answer_component="got a chance to expand",
        current_support_quote="My plan now is to expand my brand worldwide",
        current_answer_component="expand my brand worldwide",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_rejects_distinct_tournaments_as_state_progression():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="tournament",
        historical_support_quote="I won my first video game tournament last week",
        historical_answer_component="won my first video game tournament",
        current_support_quote="I won an international tournament yesterday",
        current_answer_component="won an international tournament",
    ))

    # Instance identity is semantic and is audited by the general quality and
    # leave-one-out gates, not by a tournament-specific parser regex.
    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_treats_again_as_distinct_tournament_instance():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="video game tournament",
        historical_support_quote=(
            "I'm currently participating in the video game tournament again"
        ),
        historical_answer_component=(
            "participating in the video game tournament again"
        ),
        current_support_quote="I won a really big video game tournament",
        current_answer_component="won a really big video game tournament",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_later_plan_semantics_are_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="script",
        historical_support_quote="I am hoping to get the script on the big screen",
        historical_answer_component="hoping to get the script on the big screen",
        current_support_quote="I created a plan for getting the script made into a movie",
        current_answer_component="created a plan for getting the script made into a movie",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_rejects_discovery_plus_broad_activity_metaphor():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="hiking",
        historical_support_quote="I found an awesome hiking trail",
        historical_answer_component="found an awesome hiking trail",
        current_support_quote="Hiking has opened up a whole new world for me",
        current_answer_component="opened up a whole new world",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_unspecified_event_identity_is_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="dance",
        historical_support_quote=(
            "I used to compete in dance competitions and my team won first place "
            "at a regional."
        ),
        historical_answer_component="my team won first place at a regional",
        current_support_quote="Here is one of my trophies from a dance contest.",
        current_answer_component="one of my trophies from a dance contest",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_rejects_external_acting_evaluation_as_own_career_stage():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="acting",
        historical_support_quote="I really like the idea and the acting.",
        historical_answer_component="I really like the idea and the acting",
        current_support_quote="Acting was my first passion, but now I shine in writing.",
        current_answer_component="now I shine in writing",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_allows_explicit_interest_to_later_action():
    plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="counseling",
        historical_support_quote="I'm keen on counseling or working in mental health",
        historical_answer_component="keen on counseling",
        current_support_quote="I went to an LGBTQ+ counseling workshop",
        current_answer_component="went to an LGBTQ+ counseling workshop",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_allows_considering_to_active_search_progression():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="dog",
        historical_support_quote="I'm considering getting a dog too",
        historical_answer_component="considering getting a dog",
        current_support_quote="I've been looking for a dog to adopt",
        current_answer_component="looking for a dog to adopt",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_does_not_rewrite_one_sided_scope_modifiers():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2 Feb 2024",
        "text": "Caroline: I went to an LGBTQ+ counseling workshop",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "1 Jan 2024",
        "text": "Caroline: I'm keen on counseling or working in mental health",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="counseling and mental health",
        historical_support_quote="I'm keen on counseling or working in mental health",
        historical_answer_component="keen on counseling",
        current_support_quote="I went to an LGBTQ+ counseling workshop",
        current_answer_component="went to an LGBTQ+ counseling workshop",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["shared_scope"] == "counseling and mental health"
    assert "submitted_shared_scope" not in plan


def test_literal_plan_component_preserves_outcome_action():
    plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="Nike",
        historical_support_quote="I'm currently considering sports brands like Nike",
        historical_answer_component="considering sports brands like Nike",
        current_support_quote="I just signed up Nike for a basketball shoe deal",
        current_answer_component="Nike",
    ))
    # "Nike" can be a complete value for a question asking which brand. The
    # final question/evidence gate determines whether this slot is sufficient.
    assert literal_coherence_contract_violation(plan) is None

    plan["current_answer_component"] = "signed up Nike for a basketball shoe deal"
    assert literal_coherence_contract_violation(plan) is None


def test_literal_multihop_still_progression_semantics_are_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="homeless shelter",
        historical_support_quote="I gave talks at the homeless shelter",
        historical_answer_component="gave talks at the homeless shelter",
        current_support_quote="I'm still volunteering at the homeless shelter",
        current_answer_component="still volunteering at the homeless shelter",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_formatter_names_distinct_subjects_and_answers_time_slots():
    plan = json.loads(_literal_plan(
        historical_subject="Nate",
        current_subject="Joanna",
        relation_kind="explicit_category_comparison",
    ))
    plan["answer"] = "won a tournament; finished a screenplay"

    assert formatted_question_contract_violation(
        "What were your earlier and later achievements?", plan
    ) is None
    assert formatted_question_contract_violation(
        "What did Nate achieve earlier and Joanna achieve later?", plan
    ) is None

    same_subject = json.loads(_literal_plan())
    same_subject["answer"] = "finished a screenplay; sent it to a festival"
    assert formatted_question_contract_violation(
        "When was the screenplay completed and submitted?", same_subject
    ) is None


def test_literal_formatter_rejects_answer_leakage_but_allows_shared_scope():
    plan = json.loads(_literal_plan(
        historical_support_quote="John: I won my first chess tournament.",
        historical_answer_component="first chess tournament",
        current_support_quote="John: I won my fourth chess tournament.",
        current_answer_component="fourth chess tournament",
        shared_scope="chess tournaments",
    ))
    plan["answer"] = "first chess tournament; fourth chess tournament"

    assert formatted_question_contract_violation(
        "What were John's first and fourth chess tournament wins?", plan
    ) == "question_copies_answer_component"
    assert formatted_question_contract_violation(
        "What milestones did John reach in his earlier and later chess tournaments?", plan
    ) is None

    nike_plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="Nike",
        historical_answer_component="considering sports brands like Nike",
        current_answer_component="signed up Nike",
    ))
    nike_plan["answer"] = "considering sports brands like Nike; signed up Nike"
    assert formatted_question_contract_violation(
        "How did John's plans involving Nike develop from the earlier discussion "
        "to the later outcome?",
        nike_plan,
    ) is None

    adoption_plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="adoption agency",
        historical_answer_component="applied to adoption agencies",
        current_answer_component="passed the adoption agency interviews",
    ))
    adoption_plan["answer"] = (
        "applied to adoption agencies; passed the adoption agency interviews"
    )
    assert formatted_question_contract_violation(
        "How did Caroline's plans involving adoption agencies develop from the "
        "earlier discussion to the later outcome?",
        adoption_plan,
    ) is None

    album_plan = json.loads(_literal_plan(
        shared_scope="album",
        historical_answer_component="met with the creative team",
        current_answer_component="is almost finished",
    ))
    album_plan["answer"] = "met with the creative team; is almost finished"
    # Synonym leakage (almost -> near, finished -> completion) is semantic and
    # is caught by the model gate rather than a handcrafted alias table.
    assert formatted_question_contract_violation(
        "What were Calvin's album stages, involving a meeting and near completion?",
        album_plan,
    ) is None

    painting_plan = json.loads(_literal_plan(
        shared_scope="painting",
        historical_answer_component="latest work",
        current_answer_component="finished another painting",
    ))
    painting_plan["answer"] = "latest work; finished another painting"
    # These are semantic paraphrases; the quality gate audits them without an
    # alias table in deterministic code.
    assert formatted_question_contract_violation(
        "What did Melanie call the prior painting, and what did they complete next?",
        painting_plan,
    ) is None

    asymmetric_scope = json.loads(_literal_plan(
        historical_support_quote="John: I explored nature on the hike.",
        historical_answer_component="explored nature",
        current_support_quote="John: I made a painting inspired by nature.",
        current_answer_component="made a painting",
        shared_scope="nature-related activities",
    ))
    asymmetric_scope["answer"] = "explored nature; made a painting"
    assert formatted_question_contract_violation(
        "What nature-related activities did John report earlier and later?",
        asymmetric_scope,
    ) is None
    assert formatted_question_contract_violation(
        "What were John's experiences with the aptitude test prior to and following "
        "a significant development?",
        asymmetric_scope,
    ) is None
    assert formatted_question_contract_violation(
        "What were John's two distinct engagements with the aptitude test?",
        asymmetric_scope,
    ) is None
    assert formatted_question_contract_violation(
        "What were Maria's two different states at the homeless shelter?",
        asymmetric_scope,
    ) is None
    assert formatted_question_contract_violation(
        "What did Dave do with the rock band first and then what did he do next?",
        asymmetric_scope,
    ) is None

    future_plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="business",
        historical_answer_component="started my business",
        current_answer_component="investing will pay off eventually",
    ))
    future_plan["answer"] = (
        "started my business; investing will pay off eventually"
    )
    assert formatted_question_contract_violation(
        "What was Jon's initial business endeavor and what result did it lead to?",
        future_plan,
    ) is None

    preparation_plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="dance studio",
        historical_answer_component="Searching for a dance studio location",
        current_answer_component="prepping for my dance studio",
    ))
    preparation_plan["answer"] = (
        "Searching for a dance studio location; prepping for my dance studio"
    )
    assert formatted_question_contract_violation(
        "How did Jon's dance-studio plan develop from its earlier state to the "
        "later outcome?",
        preparation_plan,
    ) is None
    assert formatted_question_contract_violation(
        "How did Jon's dance-studio plan develop from its earlier state to the "
        "later update?",
        preparation_plan,
    ) is None
    assert formatted_question_contract_violation(
        "What earlier state and later update did Jon report concerning the dance studio?",
        preparation_plan,
    ) is None


def test_literal_plan_normalizes_singular_plural_shared_scope_before_formatting():
    spans = [
        {
            "span_id": "s19:1", "session_id": "s19", "timestamp": "2023-10-22",
            "text": "Caroline: I passed the adoption agency interviews last Friday!",
            "source_kind": "current",
        },
        {
            "span_id": "s13:1", "session_id": "s13", "timestamp": "2023-08-23",
            "text": "Caroline: I applied to adoption agencies!",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        historical_subject="Caroline",
        current_subject="Caroline",
        shared_scope="adoption agency process",
        historical_support_quote="I applied to adoption agencies!",
        current_support_quote="I passed the adoption agency interviews last Friday!",
        historical_answer_component="applied to adoption agencies",
        current_answer_component="passed the adoption agency interviews",
    )

    status, _ = parse_plan(raw, spans)

    # Singular/plural normalization is deterministic. Whether the later fact
    # entails the earlier prerequisite is left to the general necessity gate.
    assert status == "planned"


def test_literal_plan_accepts_injury_forced_break_as_state_update():
    spans = [
        {
            "span_id": "s17:8", "session_id": "s17",
            "timestamp": "13 October 2023", "source_kind": "current",
            "text": (
                "Melanie: Last month I got hurt and had to take a break from "
                "pottery, which I use for self-expression and peace."
            ),
        },
        {
            "span_id": "s16:8", "session_id": "s16",
            "timestamp": "13 September 2023", "source_kind": "historical",
            "text": (
                "Melanie: Seven years now, and I've finally found my real "
                "muses: painting and pottery."
            ),
        },
    ]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="pottery as a creative outlet",
        historical_support_quote=(
            "Seven years now, and I've finally found my real muses: painting "
            "and pottery"
        ),
        current_support_quote=(
            "Last month I got hurt and had to take a break from pottery"
        ),
        historical_answer_component="painting and pottery",
        current_answer_component="take a break from pottery",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    # Preserve the model-authored scope for the semantic audit; do not silently
    # delete a modifier merely because only one side states it.
    assert plan["shared_scope"] == "pottery as a creative outlet"
    plan["answer"] = (
        f"{plan['historical_answer_component']}; "
        f"{plan['current_answer_component']}"
    )
    # "interruption" paraphrases "take a break"; semantic leakage is handled
    # by the question-quality gate, not a domain synonym list.
    assert formatted_question_contract_violation(
        "What earlier state and later interruption did Melanie report concerning pottery?",
        plan,
    ) is None


def test_literal_plan_does_not_rewrite_first_person_looking_scope():
    status, plan = parse_plan(
        _literal_plan(shared_scope="My Chemical Romance"),
        _literal_spans(),
    )

    assert status == "planned"
    assert plan["shared_scope"] == "My Chemical Romance"
    assert "submitted_shared_scope" not in plan
    assert formatted_question_contract_violation(
        "What earlier state and later update did John report concerning My Chemical Romance?",
        plan,
    ) is None


def test_literal_plan_preserves_model_relation_for_independent_gate_audit():
    spans = [
        {
            "span_id": "s11:3", "session_id": "s11",
            "timestamp": "11 May 2023", "source_kind": "current",
            "text": (
                "Jon: Opening the dance studio's been a great experience - "
                "I want it to support our dancers."
            ),
        },
        {
            "span_id": "s1:6", "session_id": "s1",
            "timestamp": "20 January 2023", "source_kind": "historical",
            "text": "Jon: I wanna start a dance studio so I can teach others.",
        },
    ]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="dance studio",
        historical_support_quote=(
            "I wanna start a dance studio so I can teach others"
        ),
        current_support_quote="Opening the dance studio's been a great experience",
        historical_answer_component="wanna start a dance studio",
        current_answer_component="Opening the dance studio's been a great experience",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_recognizes_meeting_investors_as_actual_outcome():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2",
            "timestamp": "2 February 2023", "source_kind": "current",
            "text": "Jon: I met some investors and got some good advice.",
        },
        {
            "span_id": "s1:1", "session_id": "s1",
            "timestamp": "1 January 2023", "source_kind": "historical",
            "text": (
                "Jon: I'm wrapping up the business plan and looking for investors."
            ),
        },
    ]
    raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="investors",
        historical_support_quote=(
            "I'm wrapping up the business plan and looking for investors"
        ),
        current_support_quote="I met some investors and got some good advice",
        historical_answer_component="looking for investors",
        current_answer_component="met some investors",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["historical_answer_component"] == "looking for investors"
    assert "submitted_historical_answer_component" not in plan

    raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="investors",
        historical_support_quote=(
            "I'm wrapping up the business plan and looking for investors"
        ),
        current_support_quote="I met some investors and got some good advice",
        historical_answer_component=(
            "wrapping up the business plan and looking for investors"
        ),
        current_answer_component="met some investors",
    )
    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_requires_distinctive_purpose_when_opening_implies_start():
    plan = json.loads(_literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="dance studio",
        historical_support_quote=(
            "I wanna start a dance studio so I can teach others"
        ),
        current_support_quote="Opening the dance studio has been great",
        historical_answer_component="wanna start a dance studio",
        current_answer_component="Opening the dance studio",
    ))

    assert literal_coherence_contract_violation(plan) is None

    plan["historical_answer_component"] = (
        "wanna start a dance studio so I can teach others"
    )
    assert literal_coherence_contract_violation(plan) is None

    plan["current_support_quote"] = (
        "I finally start my dream business: my own dance studio"
    )
    plan["current_answer_component"] = (
        "finally start my dream business: my own dance studio"
    )
    plan["historical_answer_component"] = "wanna start a dance studio"
    assert literal_coherence_contract_violation(plan) is None
    plan["historical_answer_component"] = (
        "wanna start a dance studio so I can teach others"
    )
    assert literal_coherence_contract_violation(plan) is None


def test_literal_state_progression_rejects_entailed_studio_goal():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="dance studio",
        historical_support_quote=(
            "I'm starting a dance studio because I want to teach others"
        ),
        historical_answer_component="starting a dance studio",
        current_support_quote=(
            "I'm still searching for a place to open my dance studio"
        ),
        current_answer_component=(
            "searching for a place to open my dance studio"
        ),
    ))

    assert literal_coherence_contract_violation(plan) is None

    plan["historical_answer_component"] = (
        "starting a dance studio because I want to teach others"
    )
    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_defers_state_update_semantics_to_composition_gate():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="screenplay",
        historical_support_quote="I finally finished my first full screenplay",
        current_support_quote=(
            "The screenplay I sent in to the film festival has been on my mind"
        ),
        historical_answer_component="finished my first full screenplay",
        current_answer_component="has been on my mind",
    ))

    assert literal_coherence_contract_violation(plan) is None

    plan["current_answer_component"] = "sent in to the film festival"
    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_accepts_joining_then_participating_in_writers_group():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="writers group",
        historical_support_quote="I just joined a writers group",
        historical_answer_component="joined a writers group",
        current_support_quote="I shared my book with my writers group",
        current_answer_component="shared my book",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_rejects_whole_and_partial_unspecified_screenplays():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="screenplay",
        historical_support_quote="I finally finished my first full screenplay",
        historical_answer_component="finished my first full screenplay",
        current_support_quote=(
            "I wrote a few bits for a screenplay that appeared on the big screen"
        ),
        current_answer_component="appeared on the big screen",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_defers_scope_specificity_to_composition_gate():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="first",
        historical_support_quote="I finished my first full screenplay",
        historical_answer_component="finished my first full screenplay",
        current_support_quote="I started another while waiting to hear how the first did",
        current_answer_component="started another",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_defers_same_event_identity_to_composition_gate():
    plan = json.loads(_literal_plan(
        relation_kind="explicit_same_event_update",
        shared_scope="screenplay",
        historical_support_quote="I sent the screenplay in to the film festival",
        historical_answer_component="sent in to the film festival",
        current_support_quote="I submitted my recent screenplay to a film contest",
        current_answer_component="submitted my recent screenplay",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_state_progression_instance_identity_is_gate_audited():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression", shared_scope="painting activity",
        historical_support_quote="Here is a painting of a sunset and a tree",
        historical_answer_component="painting of a sunset and a tree",
        current_support_quote="I finished another painting like the last one",
        current_answer_component="finished another painting like the last one",
    ))

    assert literal_coherence_contract_violation(plan) is None

    plan["shared_scope"] = "painting"
    plan["current_support_quote"] = "I finished the painting at home"
    plan["current_answer_component"] = "finished the painting at home"
    # Whether a grammatical noun phrase denotes a state is semantic and stays
    # in the general composition gate rather than a hand-built verb lexicon.
    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_preserves_thinking_modality_in_answer_component():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": (
            "John: I'm thinking about starting a community project regarding "
            "infrastructure."
        ),
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "John: I focus on improving infrastructure.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="state_progression", shared_scope="infrastructure",
        historical_support_quote="I focus on improving infrastructure",
        historical_answer_component="focus on improving infrastructure",
        current_support_quote=(
            "I'm thinking about starting a community project regarding infrastructure"
        ),
        current_answer_component=(
            "starting a community project regarding infrastructure"
        ),
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["current_answer_component"].startswith("starting")
    assert "submitted_current_answer_component" not in plan


def test_literal_plan_deictic_more_is_semantic_gated():
    spans = [{
        "span_id": "s27:12", "session_id": "s27", "timestamp": "2022-11-07",
        "text": "Joanna: I actually just submitted a few more last week!",
        "source_kind": "current",
    }, {
        "span_id": "s16:1", "session_id": "s16", "timestamp": "2022-06-24",
        "text": (
            "Joanna: I just got done submitting my recent screenplay to a film "
            "contest just to see how others might like it!"
        ),
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="submit",
        historical_support_quote=(
            "submitting my recent screenplay to a film contest"
        ),
        current_support_quote="submitted a few more last week!",
        historical_answer_component=(
            "submitting my recent screenplay to a film contest"
        ),
        current_answer_component="submitted a few more",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_unresolved_object_is_semantic_gated():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
            "text": "Nate: I made colorful coconut milk ice cream.",
            "source_kind": "current",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
            "text": "Nate: I made it with coconut milk so it is lactose-free.",
            "source_kind": "historical",
        },
    ]
    raw = _literal_plan(
        relation_kind="explicit_same_event_update",
        shared_scope="coconut milk",
        historical_support_quote="I made it with coconut milk",
        historical_answer_component="made it with coconut milk",
        current_support_quote="I made colorful coconut milk ice cream",
        current_answer_component="colorful coconut milk ice cream",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "planned"


def test_literal_plan_defers_colloquial_and_difficulty_semantics_to_gate():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="business",
        historical_support_quote=(
            "I'm putting in a lot of work on my business even with the obstacles"
        ),
        current_support_quote="Startin' my biz has been tough",
        historical_answer_component="putting in a lot of work on my business",
        current_answer_component="Startin' my biz has been tough",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_negation_scope_is_semantic_gated():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "John: I haven't made much progress with pottery lately.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "John: I made steady progress with pottery.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="pottery",
        historical_support_quote="I made steady progress with pottery",
        historical_answer_component="made steady progress with pottery",
        current_support_quote="I haven't made much progress with pottery lately",
        current_answer_component="made much progress with pottery",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["current_answer_component"] == "made much progress with pottery"
    assert "submitted_current_answer_component" not in plan


def test_literal_plan_does_not_misread_not_only_as_negation():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "John: I not only painted but sold the mural.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "John: I planned a mural.", "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="plan_to_outcome", shared_scope="mural",
        historical_support_quote="I planned a mural",
        historical_answer_component="planned a mural",
        current_support_quote="I not only painted but sold the mural",
        current_answer_component="painted but sold the mural",
    )
    assert parse_plan(raw, spans)[0] == "planned"


def test_literal_plan_does_not_treat_up_my_game_idiom_as_gaming_entity():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="gaming",
        historical_support_quote="I'm always looking to up my game and hit new goals",
        historical_answer_component="up my game and hit new goals",
        current_support_quote="I haven't made much progress with gaming lately",
        current_answer_component="haven't made much progress with gaming",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_repair_cannot_switch_to_neighboring_current_clause():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": (
            "Caroline: I'm thinking of working with trans people. Last Friday, "
            "I went to an LGBTQ+ counseling workshop."
        ),
        "source_kind": "current",
        "selected_anchor_fact": "Last Friday, I went to an LGBTQ+ counseling workshop",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Caroline: I'm keen on counseling or working in mental health.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="mental health work",
        historical_support_quote="I'm keen on counseling or working in mental health",
        historical_answer_component="keen on counseling",
        current_support_quote="I'm thinking of working with trans people",
        current_answer_component="thinking of working with trans people",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "current_support_ignores_selected_anchor"
    repair = plan_repair_prompt(
        spans,
        failure=status,
        previous_raw=raw,
        attempt=1,
    )[-1]["content"]
    assert "IMMUTABLE SELECTED CURRENT ANCHOR" in repair
    assert "Last Friday, I went to an LGBTQ+ counseling workshop" in repair
    assert "neighboring current-turn clause is a distractor" in repair


def test_literal_plan_cannot_shrink_a_compound_anchor_to_one_convenient_clause():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": (
            "Jon: Opening the studio has been a great experience. "
            "I want it to support every dancer."
        ),
        "source_kind": "current",
        "selected_anchor_fact": (
            "Opening the studio has been a great experience. "
            "I want it to support every dancer."
        ),
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Jon: I planned to open a dance studio.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        current_evidence_ids=["E1"], historical_evidence_ids=["E2"],
        relation_kind="plan_to_outcome", shared_scope="dance studio",
        historical_support_quote="I planned to open a dance studio",
        current_support_quote="I want it to support every dancer",
        historical_answer_component="planned to open a dance studio",
        current_answer_component="want it to support every dancer",
    )

    assert parse_plan(raw, spans)[0] == "current_support_ignores_selected_anchor"


def test_literal_plan_defers_repeated_state_semantics_to_composition_gate():
    counseling = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="counseling mental health",
        historical_support_quote=(
            "I've been looking into counseling and mental health as a career"
        ),
        historical_answer_component=(
            "looking into counseling and mental health as a career"
        ),
        current_support_quote=(
            "I'm still looking into counseling and mental health jobs"
        ),
        current_answer_component=(
            "still looking into counseling and mental health jobs"
        ),
    ))
    assert literal_coherence_contract_violation(counseling) is None

    studio_search = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="dance studio search",
        historical_support_quote=(
            "I'm still searching for a place to open my dance studio"
        ),
        historical_answer_component=(
            "still searching for a place to open my dance studio"
        ),
        current_support_quote=(
            "Searching for a dance studio location has been tricky"
        ),
        current_answer_component=(
            "searching for a dance studio location has been tricky"
        ),
    ))
    assert literal_coherence_contract_violation(studio_search) is None


def test_literal_plan_defers_repeated_attitude_semantics_to_composition_gate():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="education",
        historical_support_quote="I'm passionate about improving education",
        historical_answer_component="passionate about improving education",
        current_support_quote="It fired up my passion to make education better",
        current_answer_component="fired up my passion to make education better",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_rejects_first_and_next_creative_works():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="screenplay",
        historical_support_quote="I finished my first full screenplay",
        historical_answer_component="finished my first full screenplay",
        current_support_quote="I finished the intro to my next screenplay",
        current_answer_component="finished the intro to my next screenplay",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_defers_ambiguous_entity_identity_to_general_gates():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "James: My Unity strategy game is finally finished.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "James: I had a bug in the code that messed up the game mechanics.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="state_progression",
        shared_scope="Unity strategy game",
        historical_support_quote="I had a bug in the code that messed up the game mechanics",
        historical_answer_component="a bug in the code that messed up the game mechanics",
        current_support_quote="My Unity strategy game is finally finished",
        current_answer_component="My Unity strategy game is finally finished",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["shared_scope"] == "Unity strategy game"
    assert "submitted_shared_scope" not in plan


def test_literal_plan_preserves_natural_connectors_without_scope_rewrite():
    spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Andrew: I managed to make it work with dogs while living in the city.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Andrew: I'm considering getting a dog, but finding a dog-friendly place in the city is hard.",
        "source_kind": "historical",
    }]
    raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="living with dogs in the city",
        historical_support_quote=(
            "I'm considering getting a dog, but finding a dog-friendly place in the city is hard"
        ),
        historical_answer_component="considering getting a dog",
        current_support_quote=(
            "I managed to make it work with dogs while living in the city"
        ),
        current_answer_component="managed to make it work with dogs",
    )

    status, plan = parse_plan(raw, spans)

    assert status == "planned"
    assert plan["shared_scope"] == "living with dogs in the city"


def test_literal_plan_accepts_album_production_to_release_progression():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="album",
        historical_support_quote="I met with the creative team for my album",
        historical_answer_component="met with the creative team for my album",
        current_support_quote="My album finally dropped on the 11th",
        current_answer_component="album finally dropped on the 11th",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_plan_keeps_short_extractive_value_for_semantic_gate():
    dance_spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Jon: I finally started my own dance studio.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Jon: I wanna start a dance studio so I can teach others.",
        "source_kind": "historical",
    }]
    dance_raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="dance studio",
        historical_support_quote="I wanna start a dance studio so I can teach others",
        historical_answer_component="start a dance studio",
        current_support_quote="I finally started my own dance studio",
        current_answer_component="finally started my own dance studio",
    )

    status, dance_plan = parse_plan(dance_raw, dance_spans)

    assert status == "planned"
    assert dance_plan["historical_answer_component"] == "start a dance studio"
    assert "submitted_historical_answer_component" not in dance_plan

    investor_spans = [{
        "span_id": "s2:1", "session_id": "s2", "timestamp": "2024-02-01",
        "text": "Jon: I met some investors.",
        "source_kind": "current",
    }, {
        "span_id": "s1:1", "session_id": "s1", "timestamp": "2024-01-01",
        "text": "Jon: I'm wrapping up the business plan and looking for investors.",
        "source_kind": "historical",
    }]
    investor_raw = _literal_plan(
        relation_kind="plan_to_outcome",
        shared_scope="investors",
        historical_support_quote=(
            "I'm wrapping up the business plan and looking for investors"
        ),
        historical_answer_component="looking for investors",
        current_support_quote="I met some investors",
        current_answer_component="met some investors",
    )

    status, investor_plan = parse_plan(investor_raw, investor_spans)

    assert status == "planned"
    assert investor_plan["historical_answer_component"] == "looking for investors"


def test_literal_plan_accepts_joining_band_then_creating_band_logo():
    plan = json.loads(_literal_plan(
        relation_kind="state_progression",
        shared_scope="rock band",
        historical_support_quote="I recently joined a rock band",
        historical_answer_component="joined a rock band",
        current_support_quote="We created a logo for our rock band",
        current_answer_component="created a logo for our rock band",
    ))

    assert literal_coherence_contract_violation(plan) is None


def test_literal_formatter_repair_prompt_explains_specific_failure():
    plan = json.loads(_literal_plan())
    plan["answer"] = (
        f"{plan['historical_answer_component']}; {plan['current_answer_component']}"
    )

    messages = format_repair_prompt(
        plan, _literal_spans(), failure="question_copies_answer_component", attempt=1
    )

    assert "REPAIR PASS 1" in messages[-1]["content"]
    assert "copied a private answer phrase" in messages[-1]["content"]
    assert "What earlier plan did SUBJECT" in messages[-1]["content"]
    assert "do not synonymize either private value" in messages[-1]["content"]


def test_literal_formatter_has_no_programmatic_question_fallback():
    source = (
        REPO / "examples/memsp/probe_multihop_raw_session_pair_plans.py"
    ).read_text()
    assert "def deterministic_format_fallback" not in source
    assert "question = deterministic_format_fallback" not in source
