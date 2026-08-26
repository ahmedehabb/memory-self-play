"""Regression tests for fixes derived from the completed Stage-4 artifacts."""

import json
from pathlib import Path
import random

from examples.memsp.check_train_val_stream_overlap import (
    overlapping_stream_ids,
    stream_ids,
)
from examples.memsp.probe_multihop_raw_session_search import (
    memory_coverage_diagnostics,
)
from examples.memsp.probe_multihop_raw_session_pair_plans import (
    deterministic_format_fallback,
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
    LITERAL_PLAN_TEMPLATE,
    format_repair_prompt,
    formatted_question_contract_violation,
    literal_coherence_contract_violation,
    parse_plan,
    parse_search_plan,
    raw_session_pairs,
    search_raw_turns,
)
from quarl.memsp.question_factory import retrieve_audit_spans
from quarl.memsp.stage2_prompts import (
    WRITER_MAX_ADD_OPS,
    WRITER_MAX_DELETE_OPS,
    WRITER_MAX_UPDATE_OPS,
    WRITER_OPS_JSON_SCHEMA,
    WRITER_OPS_TEMPLATE,
    parse_ops,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


REPO = Path(__file__).resolve().parents[1]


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


def test_multi_hop_prompt_does_not_encode_a_lexical_semantic_gate():
    assert "generic umbrellas" not in MULTIHOP_PROMPT
    assert "explicitly state the directional link" not in MULTIHOP_PROMPT
    assert "perform the same leave-one-out test as the gate" not in MULTIHOP_PROMPT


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
    assert "When, and only when" in MemSPRayTrainer.INFERENCE_RULE
    assert "search for concrete indicators" in MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE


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


def test_gate_a_calibrates_observed_multihop_false_positives():
    prompt = MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE

    assert "Only the later evidence says game" in prompt
    assert "A hypothetical proposal is not completed development" in prompt
    assert "'Something awesome' never identifies the object" in prompt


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

    hits, result_groups = search_raw_turns(
        historical, ["Maria aerial yoga"], topk=2, limit=2
    )

    assert [span["span_id"] for span in hits] == ["s1:1"]
    assert result_groups[0][0]["document"]["id"] == "s1:1"
    assert all("memory_id" not in span for span in hits)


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

    pairs = raw_session_pairs(
        current, historical, searches, searches_per_window=1, hits_per_search=1,
    )

    assert len(pairs) == 1
    assert [span["span_id"] for span in pairs[0]["spans"]] == ["s2:1", "s1:1"]
    assert all("retrieved_memory_id" not in span for span in pairs[0]["spans"])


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
            "turns": [{"speaker": "Maria", "text": "I started aerial yoga."}],
        },
        {
            "session_id": "s2", "timestamp": "1 February 2024",
            "turns": [{"speaker": "Maria", "text": "I still practice aerial yoga."}],
        },
    ]}
    trainer.multi_hop_cfg = {
        "generation_architecture": "raw_session_literal_plan_then_format",
        "searches_per_window": 1,
        "hits_per_search": 1,
        "formatter_retries": 2,
        "global_retrieval_topk": 24,
    }
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.qprop_n = 2
    trainer.qprop_temperature = 0.0
    trainer.data_seed = 7
    trainer.global_steps = 3
    trainer.tokenizer = type("Tokenizer", (), {
        "batch_decode": staticmethod(lambda responses, **_kwargs: list(responses)),
    })()
    phases = []
    trainer._prepare_solving_batch_from_data = lambda rows: rows

    search_json = json.dumps({
        "searches": [{
            "current_evidence_ids": ["C1"],
            "current_fact": "Maria still practices aerial yoga",
            "query": "Maria aerial yoga",
        }]
    })
    plan_json = json.dumps({
        "decision": "compose",
        "current_evidence_ids": ["E1"],
        "historical_evidence_ids": ["E2"],
        "relation_kind": "same_subject_same_activity",
        "historical_subject": "Maria",
        "current_subject": "Maria",
        "shared_scope": "aerial yoga",
        "historical_support_quote": "Maria: I started aerial yoga.",
        "current_support_quote": "Maria: I still practice aerial yoga.",
        "historical_answer_component": "started aerial yoga",
        "current_answer_component": "still practice aerial yoga",
        "information_need": "Maria's earlier and later aerial-yoga activity",
    })
    formatter_json = json.dumps({
        "question": "What did Maria report earlier and later about aerial yoga?"
    })
    leaking_formatter_json = json.dumps({
        "question": "When did Maria started aerial yoga and still practice aerial yoga?"
    })

    def generate(rows, _timing, phase, n, temperature):
        phases.append(phase)
        assert n == 1
        if phase == "qproposer_search":
            return FakeGeneration([search_json for _ in rows])
        if phase == "qproposer_plan":
            return FakeGeneration([plan_json for _ in rows])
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
            "k": 1,
            "j": 1,
            "mk_entries": "[]",
        }]},
    })()

    generated, tasks = trainer._propose_questions(batch, {})

    assert phases == [
        "qproposer_search", "qproposer_plan", "qproposer",
        "qproposer_format_retry_1",
    ]
    assert generated.batch["responses"] == [formatter_json, formatter_json]
    assert all(task["literal_plan_status"] == "planned" for task in tasks)
    assert all(task["generation_architecture"].startswith("raw_session") for task in tasks)
    assert all(task["retrieved_memory_ids"] == [] for task in tasks)
    assert all(
        task["evidence_bundle_metadata"]["learned_memory_used_for_generation"] is False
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
        "relation_kind": "same_subject_same_activity",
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


def test_literal_multihop_plan_rejects_question_as_historical_assertion():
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

    assert status == "historical_support_is_question"


def test_literal_multihop_plan_rejects_fact_owner_inferred_from_speaker():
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

    assert status == "historical_subject_not_locally_grounded"


def test_literal_multihop_plan_preserves_hypothetical_status():
    spans = _literal_spans()
    spans[1]["text"] = "John: We could write an application for dogs."
    raw = _literal_plan(
        historical_support_quote="We could write an application for dogs",
        historical_answer_component="application for dogs",
        shared_scope="application development",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "historical_component_drops_nonactual_modality"


def test_literal_multihop_plan_rejects_vague_answer_placeholders():
    spans = _literal_spans()
    spans[0]["text"] = "John: We created something awesome together."
    raw = _literal_plan(
        current_support_quote="We created something awesome together",
        current_answer_component="created something awesome together",
        shared_scope="collaborative creation",
    )

    status, _ = parse_plan(raw, spans)

    assert status == "current_component_is_vague_placeholder"


def test_literal_multihop_prompt_forbids_one_sided_scope_modifiers():
    assert "Every specific modifier in shared_scope" in LITERAL_PLAN_TEMPLATE
    assert "supports a developers scope, not" in LITERAL_PLAN_TEMPLATE


def test_literal_multihop_coherence_rejects_generic_or_repeated_bridges():
    unrelated = json.loads(_literal_plan(
        historical_support_quote="John: I took a family road trip.",
        historical_answer_component="family road trip",
        current_support_quote="John: Maria's help made a real impact.",
        current_answer_component="made a real impact",
    ))
    assert literal_coherence_contract_violation(unrelated) == (
        "no_specific_cross_source_bridge"
    )

    repeated = json.loads(_literal_plan(
        historical_support_quote="John: I am running for office again.",
        historical_answer_component="running for office again",
        current_support_quote="John: I decided to run for office again.",
        current_answer_component="run for office again",
    ))
    assert literal_coherence_contract_violation(repeated) == (
        "answer_components_not_distinct"
    )

    one_sided = json.loads(_literal_plan(
        historical_support_quote="John: I kept my stuffed animal.",
        historical_answer_component="stuffed animal",
        current_support_quote="John: I kept my stuffed animal dog.",
        current_answer_component="stuffed animal dog",
        shared_scope="stuffed animal",
    ))
    assert literal_coherence_contract_violation(one_sided) == (
        "historical_component_has_no_unique_information"
    )

    generic_new = json.loads(_literal_plan(
        historical_support_quote="John: I want to try new things.",
        historical_answer_component="try new things",
        current_support_quote="John: My new Prius broke down.",
        current_answer_component="new Prius",
        shared_scope="new things",
    ))
    assert literal_coherence_contract_violation(generic_new) == (
        "no_specific_cross_source_bridge"
    )


def test_literal_multihop_coherence_rejects_neighboring_clause_as_effect():
    plan = json.loads(_literal_plan(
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

    assert literal_coherence_contract_violation(plan) == (
        "unsupported_cross_source_relation"
    )


def test_literal_formatter_names_distinct_subjects_and_answers_time_slots():
    plan = json.loads(_literal_plan(
        historical_subject="Nate",
        current_subject="Joanna",
        relation_kind="explicit_category_comparison",
    ))
    plan["answer"] = "won a tournament; finished a screenplay"

    assert formatted_question_contract_violation(
        "What were your earlier and later achievements?", plan
    ) == "cross_subject_pronoun_collapse"
    assert formatted_question_contract_violation(
        "What did Nate achieve earlier and Joanna achieve later?", plan
    ) is None

    same_subject = json.loads(_literal_plan())
    same_subject["answer"] = "finished a screenplay; sent it to a festival"
    assert formatted_question_contract_violation(
        "When was the screenplay completed and submitted?", same_subject
    ) == "question_requests_unanswered_time"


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


def test_literal_formatter_repair_prompt_explains_specific_failure():
    plan = json.loads(_literal_plan())
    plan["answer"] = (
        f"{plan['historical_answer_component']}; {plan['current_answer_component']}"
    )

    messages = format_repair_prompt(
        plan, _literal_spans(), failure="question_leaks_answer_value", attempt=1
    )

    assert "REPAIR PASS 1" in messages[-1]["content"]
    assert "words unique to a private answer value" in messages[-1]["content"]


def test_literal_formatter_fallback_names_both_subjects_without_values():
    plan = json.loads(_literal_plan(
        historical_subject="Evan",
        current_subject="Sam",
        relation_kind="explicit_category_comparison",
        shared_scope="relaxation during car rides",
        historical_answer_component="nature chilled me out",
        current_answer_component="chill and enjoy the view",
    ))
    plan["answer"] = "nature chilled me out; chill and enjoy the view"

    question = deterministic_format_fallback(plan)

    assert question == (
        "What did Evan and Sam respectively report regarding relaxation during car rides?"
    )
    assert formatted_question_contract_violation(question, plan) is None
