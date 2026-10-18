"""2026-10-08: exam density per written session and even focus coverage.

A fixed 16 proposer slots per exam over up to 9 written sessions gave <1 valid
question per written session, so a writer group could not reward coverage.
"""
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from quarl.memsp.search_proposer import stratified_focus_sessions
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    exam_slot_counts,
    question_funnel_metrics,
    writer_memory_funnel_metrics,
)


def slots(k, n_sessions, writer_start, qprop_n=16, cap=96):
    trainer = SimpleNamespace(
        qprop_n=qprop_n,
        terminal_proposer_slots_per_session=k,
        terminal_proposer_max_slots=cap,
    )
    episode = {"sessions": [{} for _ in range(n_sessions)], "writer_start_session_index": writer_start}
    return MemSPRayTrainer._terminal_exam_slots(trainer, episode)


def test_quota_off_keeps_fixed_candidates():
    assert slots(0, 12, 3) == 16


def test_quota_scales_with_written_sessions():
    assert slots(8, 12, 3) == 72      # 9 written sessions
    assert slots(8, 5, 0) == 40       # 5 written
    assert slots(8, 2, 1) == 16       # 1 written: never below n_candidates
    assert slots(5, 5, 0) == 32       # 25 rounded up to a multiple of 8


def test_quota_is_capped():
    assert slots(8, 20, 7) == 96      # 13 written -> 104 -> cap
    assert slots(8, 20, 7, cap=100) == 96


def test_explicit_refill_slots_override_density():
    trainer = SimpleNamespace(
        qprop_n=16,
        terminal_proposer_slots_per_session=8,
        terminal_proposer_max_slots=96,
    )
    episode = {
        "sessions": [{} for _ in range(12)],
        "writer_start_session_index": 4,
        "proposer_slots_override": 13,
    }
    assert MemSPRayTrainer._terminal_exam_slots(trainer, episode) == 16


def test_accepted_quota_scales_with_written_sessions_and_caps():
    trainer = SimpleNamespace(
        terminal_valid_questions_per_session=2.0,
        terminal_valid_questions_min=8,
        terminal_valid_questions_max=24,
    )
    assert MemSPRayTrainer._terminal_accepted_quota(
        trainer, {"sessions": [{}] * 5, "writer_start_session_index": 1}
    ) == 8
    assert MemSPRayTrainer._terminal_accepted_quota(
        trainer, {"sessions": [{}] * 20, "writer_start_session_index": 2}
    ) == 24


def test_exam_slot_counts_from_tasks():
    tasks = [{"exam_index": 0}] * 16 + [{"exam_index": 1}] * 40 + [{"exam_index": 2}] * 72
    assert exam_slot_counts(tasks, 3, 16) == [16, 40, 72]
    assert exam_slot_counts([{}] * 48, 3, 16) == [16, 16, 16]
    with pytest.raises(RuntimeError):
        exam_slot_counts([{"exam_index": 1}, {"exam_index": 0}], 2, 16)


def test_focus_walk_covers_written_sessions_with_seed_share():
    rng = random.Random(3)
    focus = stratified_focus_sessions(12, 16, writer_start=4, in_episode_prob=0.5, rng=rng)
    counts = Counter(focus)
    written = [counts[i] for i in range(4, 12)]
    seed = [counts[i] for i in range(0, 4)]
    assert written == [1] * 8             # every written session once before any repeats
    assert seed == [2] * 4                # the other half walks the seed sessions
    assert len(focus) == 16


def test_focus_walk_in_episode_only_unchanged():
    rng = random.Random(5)
    focus = stratified_focus_sessions(12, 24, writer_start=4, in_episode_prob=1.0, rng=rng)
    assert Counter(focus) == Counter({i: 3 for i in range(4, 12)})


def test_question_funnel_reports_per_type_yield_and_quota():
    candidates = [
        {
            "q": "Where did A go?", "a": "Rome", "qtype": "single_hop",
            "valid": True, "eligible_for_role_training": True,
            "selected_for_solver": True, "proposer_trainable": True,
            "selected_evidence_ids": ["s1:1"], "proposal_round": 0,
            "accepted_quota_target": 3,
            "accepted_qtype_targets": {"single_hop": 1, "multi_hop": 1},
        },
        {
            "q": "What hobbies?", "a": "art", "qtype": "multi_hop",
            "valid": False, "reject_stage": "gate_V",
            "proposal_round": 0, "accepted_quota_target": 3,
            "accepted_qtype_targets": {"single_hop": 1, "multi_hop": 1},
        },
        {
            "q": "When?", "a": "June", "qtype": "multi_hop",
            "valid": True, "eligible_for_role_training": True,
            "selected_for_solver": True, "proposer_trainable": True,
            "selected_evidence_ids": ["s1:2", "s2:1"], "proposal_round": 1,
            "accepted_quota_target": 3,
            "accepted_qtype_targets": {"single_hop": 1, "multi_hop": 1},
        },
    ]
    metrics = question_funnel_metrics(candidates)
    assert metrics["qprop/funnel/attempted_count"] == 3
    assert metrics["qprop/funnel/role_eligible_count"] == 2
    assert metrics["qprop/funnel/valid_rate_multi_hop"] == 0.5
    assert metrics["qprop/funnel/reject_gate_V_count_multi_hop"] == 1
    assert metrics["qprop/funnel/refill_attempted_count"] == 1
    assert metrics["qprop/funnel/accepted_quota_shortfall"] == 1
    assert metrics["qprop/funnel/accepted_quota_met_multi_hop"] == 1


def test_writer_memory_funnel_counts_valid_useful_states_and_credit():
    records = [[
        {
            "contract_valid": True, "transaction_rejected": False,
            "entries": [{"id": "m1"}], "n_ops_applied": 1,
            "attempted_op_kinds": {"add": 1}, "op_kinds": {"add": 1},
            "new_source_span_ids": ["s1:1", "s1:2"],
            "emitted_source_span_ids": ["s1:1"],
        },
        {
            "contract_valid": False, "transaction_rejected": False,
            "entries": [], "n_ops_applied": 0,
            "attempted_op_kinds": {"update": 1}, "op_kinds": {},
            "new_source_span_ids": ["s1:1", "s1:2"],
            "emitted_source_span_ids": [],
        },
    ]]
    metrics = writer_memory_funnel_metrics(records, [[0.8, -0.5]], [[True, True]])
    assert metrics["memsp/writer_data/action_sample_count"] == 2
    assert metrics["memsp/writer_data/contract_valid_count"] == 1
    assert metrics["memsp/writer_data/changed_memory_count"] == 1
    assert metrics["memsp/writer_data/source_span_emission_coverage"] == 0.5
    assert metrics["memsp/writer_data/nonzero_credit_count"] == 2
    assert metrics["memsp/writer_data/reward_discriminating_group_count"] == 1


def test_question_shape_metrics_track_drift_per_kind():
    """v29: per-step shape of accepted questions (metrics only): gold length, list share, real
    search rate, sessions cited, about-the-conversation share, adjudicated share."""
    from quarl.trainer.ppo.memsp_ray_trainer import question_shape_metrics

    candidates = [
        {"qtype": "multi_hop", "valid": True, "q": "Who gave Nia the guitar?", "a": "her aunt",
         "selected_evidence_ids": ["s1:2", "s4:1"], "search_calls": 1},
        {"qtype": "multi_hop", "valid": True, "q": "What did Nia share about her trip?", "a": "Rome, Pisa and Siena",
         "selected_evidence_ids": ["s1:2", "s3:1", "s6:4"], "search_calls": 2},
        {"qtype": "multi_hop", "valid": False, "q": "x", "a": "y", "search_calls": 0},
        {"qtype": "temporal", "valid": True, "q": "When did Teo run?", "a": "the Friday before 3 August 2022",
         "selected_evidence_ids": ["s2:1"], "search_calls": 0,
         "gates": {"V_full_history": {"passed": True, "adjudication": {"accepted": True}}}},
    ]
    m = question_shape_metrics(candidates)
    assert m["qprop/shape/search_rate_multi_hop"] == 2 / 3
    assert m["qprop/shape/accepted_count_multi_hop"] == 2
    assert m["qprop/shape/gold_list_rate_multi_hop"] == 0.5
    assert m["qprop/shape/sessions_cited_mean_multi_hop"] == 2.5
    assert m["qprop/shape/three_plus_sessions_rate_multi_hop"] == 0.5
    assert m["qprop/shape/about_conversation_rate_multi_hop"] == 0.5
    assert m["qprop/shape/adjudicated_rate_temporal"] == 1.0
    assert m["qprop/shape/gold_words_mean_temporal"] == 6.0
