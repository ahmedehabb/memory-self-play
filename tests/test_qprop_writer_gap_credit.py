"""Writer-gap proposer credit: R = d + lambda*(1-z)*(1-d), where d is the
existing solver-difficulty reward and z is the support fraction among
CONTRACT-VALID, non-transaction-rejected writer alternatives (2026-09-04).

Exercises the real `MemSPRayTrainer._compute_qproposer_rewards` code behind
`qprop_writer_gap_credit_enable`, not a hand reimplementation of the formula
-- these checks are what the user asked to verify before spending real GPU
time: boundedness, invalid writers never generate gap credit, inherited
prefix gaps are separated from actionable ones, supported solver-frontier
rewards are never reduced, partial-support rewards vary continuously, and
disabling the flag reproduces the pre-existing behavior exactly.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer  # noqa: E402


def _dp(n):
    from verl.protocol import DataProto
    from tensordict import TensorDict

    tensors = {
        "responses": torch.zeros((n, 4), dtype=torch.long),
        "response_mask": torch.ones((n, 4), dtype=torch.long),
    }
    return DataProto(batch=TensorDict(tensors, batch_size=[n]))


def _stub(writer_gap_credit_enable, writer_gap_lambda, writer_n, qprop_n,
          reward_type="intermediate_difficulty", coverage_gap_enable=False, all_wrong_neutral=False):
    stub = SimpleNamespace(
        qprop_all_wrong_neutral=all_wrong_neutral,
        qprop_invalid_penalty=-1.0,
        qprop_reward_type=reward_type,
        qprop_coverage_gap_enable=coverage_gap_enable,
        qprop_coverage_gap_reward=0.5,
        qprop_writer_gap_credit_enable=writer_gap_credit_enable,
        qprop_writer_gap_lambda=writer_gap_lambda,
        writer_n=writer_n,
        qprop_n=qprop_n,
        stage4_quota={
            "single_hop": 0.25, "multi_hop": 0.25,
            "temporal": 0.25, "retention": 0.25,
        },
        stage=4,
    )
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    return stub


def _run(
    cands, writer_valid_flags, support, scores,
    qtypes=None, mk_entries=None,
    writer_gap_credit_enable=True, writer_gap_lambda=0.5,
    reward_type="intermediate_difficulty", coverage_gap_enable=False, all_wrong_neutral=False,
):
    """One dialog. cands: list of candidate dicts (len == qprop_n, one
    proposer generation per slot). writer_valid_flags: List[bool], len ==
    writer_n. support: {k: [bool]*writer_n} whether writer i supported
    candidate k. scores: {k: float} solver F1 to record wherever supported.
    qtypes: {k: str}, default single_hop. mk_entries: shared pre-write
    memory entries (list of dicts with source_span_ids) for all writers in
    this dialog, default groundable against evidence_ids=["s1:1"]."""
    n = len(cands)
    writer_n = len(writer_valid_flags)
    qtypes = qtypes or {}
    mk_entries = mk_entries if mk_entries is not None else [
        {"source_span_ids": ["s1:1"]}
    ]
    stub = _stub(
        writer_gap_credit_enable, writer_gap_lambda, writer_n, n,
        reward_type=reward_type, coverage_gap_enable=coverage_gap_enable,
        all_wrong_neutral=all_wrong_neutral,
    )
    for k, rec in enumerate(cands):
        rec.setdefault("qtype", qtypes.get(k, "single_hop"))
        rec.setdefault("selected_evidence_ids", ["s1:1"])

    questions_per_mem = []
    c = []
    acc = {}
    for i in range(writer_n):
        qs = [
            {
                "_prop_k": k, "qtype": cands[k]["qtype"],
                "selected_evidence_ids": cands[k]["selected_evidence_ids"],
            }
            for k in range(n)
        ]
        questions_per_mem.append(qs)
        row = []
        for k in range(n):
            supported = support.get(k, [False] * writer_n)[i]
            row.append(1 if supported else 0)
            if supported:
                acc[(i, k)] = [scores.get(k, 0.5)]
        c.append(row)

    mem_records = [
        {"contract_valid": bool(v), "transaction_rejected": False}
        for v in writer_valid_flags
    ]
    writer_extras = [
        {"mk_entries": json.dumps(mk_entries)} for _ in range(writer_n)
    ]

    prop_gen = _dp(n)
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc,
        mem_records=mem_records, writer_extras=writer_extras,
    )
    return [float(vals[k, 3]) for k in range(n)], cands, metrics


# ---------------------------------------------------------------- z == 1

def test_all_valid_writers_support_leaves_reward_exactly_the_current_d():
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [True, True, True, True]},
        scores={0: 0.5},  # 4*s*(1-s) = 1.0
    )
    assert rewards[0] == pytest.approx(1.0)
    assert cands_out[0]["proposer_reward_reason"] == "solver_difficulty"
    assert metrics["qprop/actionable_writer_gap"] == 0


# ---------------------------------------------------------------- z == 0

def test_zero_of_n_valid_writers_support_gets_lambda_not_exclusion():
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        writer_gap_lambda=0.5,
    )
    assert rewards[0] == pytest.approx(0.5)
    assert cands_out[0]["proposer_trainable"] is True
    assert cands_out[0]["proposer_reward_reason"] == "writer_gap_credit_unsupported"
    assert metrics["qprop/actionable_writer_gap"] == 1


def test_zero_support_disabled_flag_reproduces_old_exclusion_exactly():
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        writer_gap_credit_enable=False,
    )
    assert rewards[0] == 0.0
    assert cands_out[0]["proposer_trainable"] is False
    assert "writer_gap_credit" not in cands_out[0]


# ---------------------------------------------------------- partial support

def test_partial_support_never_reduces_reward_below_current_d():
    """The exact case the user flagged as broken in the FIRST proposed
    formula (z*d+(1-z)*0.5): d=1, z=0.25 used to fall to 0.625. The
    corrected additive form must hold d=1 fixed regardless of z."""
    cands = [{"valid": True}]
    rewards, _, _ = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [True, False, False, False]},  # z = 0.25
        scores={0: 0.5},  # 4*s*(1-s) = 1.0 -> d=1
    )
    assert rewards[0] == pytest.approx(1.0)


def test_partial_support_increases_reward_above_d_continuously_in_z():
    """d=0.5 (s chosen so 4*s*(1-s)=0.5); reward should rise strictly as z
    falls, and match the closed-form R = d + lambda*(1-z)*(1-d) exactly."""
    s = 0.5 - (0.5 ** 0.5) / 2  # 4*s*(1-s) == 0.5
    d = 4.0 * s * (1.0 - s)
    assert d == pytest.approx(0.5, abs=1e-6)

    prev_reward = d
    for supported_count in (0, 1, 2, 3, 4):
        support_pattern = [True] * supported_count + [False] * (4 - supported_count)
        cands = [{"valid": True}]
        rewards, _, _ = _run(
            cands,
            writer_valid_flags=[True, True, True, True],
            support={0: support_pattern},
            scores={0: s} if supported_count > 0 else {},
        )
        z = supported_count / 4.0
        expected = d + 0.5 * (1.0 - z) * (1.0 - d) if supported_count > 0 else 0.5
        assert rewards[0] == pytest.approx(expected, abs=1e-6)
        assert rewards[0] >= d - 1e-9
        if supported_count < 4:
            assert rewards[0] >= prev_reward - 1e-9  # monotonic non-increasing in supported_count
    # z=1 (supported_count=4) must land back exactly at d
    cands = [{"valid": True}]
    rewards, _, _ = _run(
        cands, writer_valid_flags=[True] * 4, support={0: [True] * 4}, scores={0: s},
    )
    assert rewards[0] == pytest.approx(d, abs=1e-6)


# -------------------------------------------------------- invalid writers

def test_invalid_writers_never_dilute_or_generate_gap_credit():
    """2 invalid (contract-invalid) writers both fail to support; the 2
    VALID writers both support -- z must be 1.0 (invalid writers excluded
    from the denominator entirely), not 0.5."""
    cands = [{"valid": True}]
    rewards, cands_out, _ = _run(
        cands,
        writer_valid_flags=[True, True, False, False],
        support={0: [True, True, False, False]},
        scores={0: 0.5},  # d = 1.0
    )
    assert rewards[0] == pytest.approx(1.0)
    assert cands_out[0]["writer_support_fraction"] == pytest.approx(1.0)


def test_invalid_writer_unsupported_alone_never_pays_gap_credit_via_invalid_only():
    """Only 1 valid writer exists (the rest contract-invalid) -- fewer than
    2 valid writers means the comparison is inconclusive; no gap credit is
    paid even though the lone valid writer didn't support it (falls back to
    plain exclusion, same as the flag being off)."""
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, False, False, False],
        support={0: [False, False, False, False]},
        scores={},
    )
    assert rewards[0] == 0.0
    assert cands_out[0]["proposer_trainable"] is False
    assert metrics["qprop/writer_comparison_inconclusive"] == 1
    assert metrics["qprop/actionable_writer_gap"] == 0


# ------------------------------------------------------- actionability

def test_multihop_evidence_missing_from_prewrite_memory_is_inherited_not_actionable():
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "multi_hop"},
        mk_entries=[{"source_span_ids": ["s9:9"]}],  # does not ground s1:1
    )
    assert rewards[0] == 0.0
    assert cands_out[0]["proposer_trainable"] is False
    assert cands_out[0].get("writer_comparison_status") == "inherited_prefix_gap"
    assert metrics["qprop/inherited_prefix_gap"] == 1
    assert metrics["qprop/actionable_writer_gap"] == 0


def test_multihop_evidence_present_in_prewrite_memory_is_actionable():
    cands = [{"valid": True}]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "multi_hop"},
        mk_entries=[{"source_span_ids": ["s1:1"]}],  # grounds evidence_ids=["s1:1"]
    )
    assert rewards[0] == pytest.approx(0.5)
    assert metrics["qprop/actionable_writer_gap"] == 1
    assert metrics["qprop/inherited_prefix_gap"] == 0


def test_single_hop_is_always_actionable_regardless_of_prewrite_memory():
    cands = [{"valid": True}]
    rewards, _, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "single_hop"},
        mk_entries=[{"source_span_ids": ["s9:9"]}],  # irrelevant for single_hop
    )
    assert rewards[0] == pytest.approx(0.5)
    assert metrics["qprop/actionable_writer_gap"] == 1


def test_temporal_is_always_actionable_regardless_of_prewrite_memory():
    """2026-09-04 bug fix: temporal is ALSO current-session-scoped (same as
    single_hop, per _propose_questions' own docstring) but was previously
    missing from the always-actionable fast path, so it wrongly fell
    through to the pre-write-memory check and was misclassified as an
    inherited gap almost every time (current-session evidence isn't yet IN
    the pre-write memory being checked against)."""
    cands = [{"valid": True}]
    rewards, _, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "temporal"},
        mk_entries=[{"source_span_ids": ["s9:9"]}],  # irrelevant for temporal now
    )
    assert rewards[0] == pytest.approx(0.5)
    assert metrics["qprop/actionable_writer_gap"] == 1
    assert metrics["qprop/inherited_prefix_gap"] == 0


def test_partial_evidence_coverage_is_not_actionable_even_with_one_match():
    """2026-09-04 bug fix: writer_grounding_hint returns (rendered_text,
    missing_ids); the actionability check used to test the TEXT for
    truthiness, so a single matching span among several required ones made
    it "actionable" even though other required evidence was still missing.
    Two required evidence ids, only one grounds -- must be treated as NOT
    fully actionable (some necessary historical evidence was already
    unavailable), matching the reservoir's own writer_grounding_hint
    convention of requiring every cited span."""
    cands = [{
        "valid": True,
        "selected_evidence_ids": ["s1:1", "s2:2"],
    }]
    rewards, cands_out, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "multi_hop"},
        # only s1:1 grounds; s2:2 is missing -- partial coverage
        mk_entries=[{"source_span_ids": ["s1:1"]}],
    )
    assert rewards[0] == 0.0
    assert cands_out[0]["proposer_trainable"] is False
    assert cands_out[0].get("writer_comparison_status") == "inherited_prefix_gap"
    assert metrics["qprop/actionable_writer_gap"] == 0
    assert metrics["qprop/inherited_prefix_gap"] == 1


def test_full_evidence_coverage_across_multiple_spans_is_actionable():
    cands = [{
        "valid": True,
        "selected_evidence_ids": ["s1:1", "s2:2"],
    }]
    rewards, _, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [False, False, False, False]},
        scores={},
        qtypes={0: "multi_hop"},
        mk_entries=[{"source_span_ids": ["s1:1", "s2:2"]}],
    )
    assert rewards[0] == pytest.approx(0.5)
    assert metrics["qprop/actionable_writer_gap"] == 1


# ---------------------------------------------------------------- bounds

@pytest.mark.parametrize("supported_count", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("s", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_reward_always_bounded_in_zero_one(supported_count, s):
    support_pattern = [True] * supported_count + [False] * (4 - supported_count)
    cands = [{"valid": True}]
    rewards, _, _ = _run(
        cands,
        writer_valid_flags=[True] * 4,
        support={0: support_pattern},
        scores={0: s} if supported_count > 0 else {},
    )
    assert 0.0 <= rewards[0] <= 1.0


# --------------------------------------------------- support histogram metric

def test_support_histogram_diagnostic_logs_regardless_of_flag():
    cands = [{"valid": True}, {"valid": True}]
    rewards, _, metrics = _run(
        cands,
        writer_valid_flags=[True, True, True, True],
        support={0: [True, True, False, False], 1: [True, True, True, True]},
        scores={0: 0.5, 1: 0.5},
        writer_gap_credit_enable=False,
    )
    assert metrics["qprop/support_histogram_2_of_4"] == pytest.approx(0.5)
    assert metrics["qprop/support_histogram_4_of_4"] == pytest.approx(0.5)


# ------------------------------------------------- all-wrong downstream (2026-10-10)

def test_all_wrong_question_is_neutral_for_the_proposer_when_enabled():
    """Every downstream sample failed: mostly a writer or solver failure (14/16 in role attribution), so the
    proposer gets no gradient instead of 4s(1-s)=0, which pushed it away from facts the writer drops."""
    support = {0: [True] * 4, 1: [True] * 4}
    rewards, cands_out, metrics = _run(
        [{"valid": True}, {"valid": True}], writer_valid_flags=[True] * 4,
        support=support, scores={0: 0.0, 1: 0.5}, writer_gap_credit_enable=False, all_wrong_neutral=True,
    )
    assert cands_out[0]["proposer_trainable"] is False
    assert cands_out[0]["proposer_reward_reason"] == "excluded_all_wrong_downstream"
    assert cands_out[0]["solver_success_rate"] == 0.0  # still logged
    assert rewards[0] == pytest.approx(1.0)  # parked at the scored mean (neutral), not 0
    assert cands_out[1]["proposer_trainable"] is True and rewards[1] == pytest.approx(1.0)
    assert metrics["qprop/all_wrong_excluded_count"] == 1


def test_all_wrong_question_keeps_the_old_zero_reward_when_disabled():
    rewards, cands_out, _ = _run(
        [{"valid": True}, {"valid": True}], writer_valid_flags=[True] * 4,
        support={0: [True] * 4, 1: [True] * 4}, scores={0: 0.0, 1: 0.5}, writer_gap_credit_enable=False,
    )
    assert cands_out[0]["proposer_trainable"] is True and rewards[0] == pytest.approx(0.0)



def test_choice_question_difficulty_is_chance_corrected():
    """2026-10-10: a coin flip on "Which came first, A or B?" is not ideal difficulty."""
    q, a = "Which came first, Nia's trip to Japan or her first marathon?", "her trip to Japan"
    rewards, cands_out, metrics = _run(
        [{"valid": True, "q": q, "a": a}, {"valid": True, "q": q.replace("Japan", "Peru"), "a": "her trip to Peru"}],
        writer_valid_flags=[True] * 4, support={0: [True] * 4, 1: [True] * 4},
        scores={0: 0.5, 1: 0.75}, writer_gap_credit_enable=False, all_wrong_neutral=True,
    )
    assert cands_out[0]["choice_options"] == 2 and cands_out[0]["solver_success_rate"] == pytest.approx(0.0)
    assert cands_out[0]["proposer_reward_reason"] == "excluded_all_wrong_downstream"  # at chance: neutral
    assert cands_out[1]["solver_success_rate"] == pytest.approx(0.5)  # (0.75 - 0.5) / 0.5
    assert rewards[1] == pytest.approx(1.0)
