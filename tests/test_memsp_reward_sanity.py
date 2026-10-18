"""Reward-function sanity checks: exercise the ACTUAL reward code
(MemSPRayTrainer._compute_memsp_rewards / _compute_qproposer_rewards) against
synthetic scenarios, with no Ray/FSDP/GPU/training loop involved.

Purpose (distinct from test_memsp_pipeline.py, which covers parsing/gates):
catch reward-hacking incentives and magnitude bugs BEFORE they poison a
training run -- "does a degenerate/adversarial generation actually get a bad
reward" and "does a genuinely good generation actually get a good reward",
checked directly against the real formulas, not a hand reimplementation of
them.

Runs in seconds on CPU: solver-response text is injected via a stub
tokenizer.batch_decode (the reward code never inspects token ids directly,
only the decoded text), so no real tokenizer/model load is needed.
"""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quarl.memsp.live_proposer import allocate_stage4_qtypes, feasible_stage4_qtypes
from quarl.trainer.ppo.memsp_ray_trainer import (
    _answer_tokens_in_observations,
    _has_near_duplicate_query,
    _useful_search_calls,
    _wasted_search_calls,
    qproposer_update_indices,
)


# Verbatim shapes taken from real w2_qprop32 solver rollouts.
_REAL_ROLLOUT = (
    "<think>looking</think>\n"
    '<search>Melanie pets names</search><information>\n'
    '[{"id": "m58", "fact": "Melanie\'s family has a dog named Luna and a cat named Oliver"}]'
    "</information>\n\n"
    "<search>Melanie pet names</search><information>\n"
    "no new results; entries returned by earlier searches were omitted</information>\n\n"
    "<search>Melanie animals</search><information>\n"
    "search budget exhausted; answer now using the information already returned. "
    "Do not issue another search.</information>\n\n"
    "<answer>Luna and Oliver</answer>"
)


def test_search_efficiency_diagnostics_separate_useful_from_wasted_calls():
    # three search calls, only the first returned an actual memory entry
    assert _useful_search_calls(_REAL_ROLLOUT) == 1
    assert _wasted_search_calls(_REAL_ROLLOUT) == 2


def test_near_duplicate_query_detection_matches_gate_d_similarity_rule():
    """Token Jaccard, the same rule and scale gate D uses for novelty.

    Real rollouts include exact repeats ("Audrey dogs explore" twice, 18% of
    rollouts) which must always flag. "Melanie pets names" -> "Melanie pet
    names" sits at Jaccard 0.5: a real near-duplicate in substance, below the
    0.6 default. Both boundaries are asserted so the reported rate is never
    silently redefined by a threshold change.
    """
    repeat = (
        "<search>Audrey dogs explore</search><information>[{\"id\": \"m1\"}]</information>"
        "<search>Audrey dogs explore</search><information>no new results</information>"
        "<answer>parks</answer>"
    )
    assert _has_near_duplicate_query(repeat) is True
    assert _has_near_duplicate_query(_REAL_ROLLOUT) is False
    assert _has_near_duplicate_query(_REAL_ROLLOUT, threshold=0.5) is True


def test_near_duplicate_detection_accepts_a_genuine_reformulation():
    response = (
        "<search>Audrey puppy Pixie</search><information>[{\"id\": \"m1\"}]</information>"
        "<search>dog friendly cafes city</search><information>[{\"id\": \"m2\"}]</information>"
        "<answer>Pixie</answer>"
    )
    assert _has_near_duplicate_query(response) is False
    assert _useful_search_calls(response) == 2
    assert _wasted_search_calls(response) == 0


def test_evidence_hit_rate_reads_only_retrieved_observations():
    # gold tokens present in what retrieval returned
    assert _answer_tokens_in_observations(_REAL_ROLLOUT, "Luna and Oliver") == 1.0
    # an answer the model produced but retrieval never supplied scores 0 --
    # this is the split between "never saw it" and "saw it and misread it"
    assert _answer_tokens_in_observations(_REAL_ROLLOUT, "Rex") == 0.0
    assert _answer_tokens_in_observations(_REAL_ROLLOUT, "") == 0.0
    # the model's own <answer> text must not count as evidence
    assert _answer_tokens_in_observations(
        "<answer>parks and trails</answer>", "parks and trails"
    ) == 0.0
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _dp(responses_shape, response_mask=None, non_tensor_batch=None):
    """Minimal DataProto: only shape matters for tensors (content is decoded
    via the stubbed tokenizer below), non_tensor_batch carries extra_info."""
    from verl.protocol import DataProto

    n, resp_len = responses_shape
    tensors = {
        "responses": torch.zeros((n, resp_len), dtype=torch.long),
        "response_mask": (
            response_mask if response_mask is not None
            else torch.ones((n, resp_len), dtype=torch.long)
        ),
    }
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensor_batch or {})


class _StubTokenizer:
    """batch_decode returns exactly the canned text list, ignoring token ids --
    _compute_memsp_rewards never reads solver token ids directly. encode is a
    trivial whitespace tokenizer, only used by the metrics section for a
    max_entry_tokens_mean length count (not reward-relevant)."""

    def __init__(self, texts):
        self.texts = texts

    def batch_decode(self, ids, skip_special_tokens=True):
        assert len(ids) == len(self.texts)
        return self.texts

    def encode(self, text, add_special_tokens=False):
        return text.split()


def _trainer_stub(
    mu=0.05, invalid_penalty=-1.0, reward_type="intermediate_difficulty",
    grounded_credit=0.3,
    grounding_gated_f1=False,
    coverage_gap_enable=False, coverage_gap_reward=0.5,
    search_efficiency_penalty=0.0, answer_reward_metric="token_f1",
    exact_duplicate_penalty=0.0, quality_penalty_cap=0.1,
    bad_reference_penalty=0.0,
    qprop_n=0,
):
    """A bare object carrying only the attributes the two reward functions
    actually read from `self` -- bypasses MemSPRayTrainer.__init__ (Ray/FSDP)
    entirely while calling the REAL unbound methods below."""
    stub = SimpleNamespace(
        mu=mu,
        memory_budget=512,
        writer_invalid_penalty=invalid_penalty,
        writer_transaction_rejected_penalty=invalid_penalty,
        writer_grounded_credit=grounded_credit,
        writer_grounding_gated_f1=grounding_gated_f1,
        writer_type_balanced_reward=True,
        writer_exact_duplicate_penalty=exact_duplicate_penalty,
        writer_quality_penalty_cap=quality_penalty_cap,
        writer_bad_reference_penalty=bad_reference_penalty,
        solver_search_efficiency_penalty=search_efficiency_penalty,
        answer_reward_metric=answer_reward_metric,
        dense_entry_max_tokens=512,
        qprop_invalid_penalty=invalid_penalty,
        qprop_reward_type=reward_type,
        qprop_coverage_gap_enable=coverage_gap_enable,
        qprop_coverage_gap_reward=coverage_gap_reward,
        qprop_n=qprop_n,
        # config is the authority on which qtypes exist, so the requested-vs-
        # realized metrics report a row per configured qtype even when a step
        # requested none of it -- an absent row and a genuine 0.0 must not look
        # the same on a curve.
        stage4_quota={
            "single_hop": 0.25, "multi_hop": 0.25,
            "temporal": 0.25, "retention": 0.25,
        },
        stage=4,
    )
    # both reward functions call self._place_last_token(...) internally --
    # bind the real implementation onto the stub instance.
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    return stub


def _writer_reward(
    mem_records, solver_answers, gold_answers, budget=None, n_tokens=None,
    judge_passes=None, grounded_credit=0.3,
    grounding_gated_f1=False,
    answer_reward_metric="token_f1",
    exact_duplicate_penalty=0.0,
    quality_penalty_cap=0.1,
    bad_reference_penalty=0.0,
):
    """One writer (i=0) with len(solver_answers) questions, each answered by
    exactly one solver rollout. Returns the writer's scalar reward.
    """
    stub = _trainer_stub(
        grounded_credit=grounded_credit,
        grounding_gated_f1=grounding_gated_f1,
        answer_reward_metric=answer_reward_metric,
    )
    stub.writer_exact_duplicate_penalty = exact_duplicate_penalty
    stub.writer_quality_penalty_cap = quality_penalty_cap
    stub.writer_bad_reference_penalty = bad_reference_penalty
    n_q = len(solver_answers)
    solver_batch = _dp(
        (n_q, 4),
        non_tensor_batch={
            "extra_info": np.array(
                [{"answer": g, "qtype": "single_hop", "writer_idx": 0, "q_idx": j}
                 for j, g in enumerate(gold_answers)],
                dtype=object,
            )
        },
    )
    stub.tokenizer = _StubTokenizer(solver_answers)
    writer_batch = _dp((1, 4))
    rec = dict(mem_records[0])
    if budget is not None:
        rec["budget"] = budget
    if n_tokens is not None:
        rec["n_tokens"] = n_tokens
    c = [list(judge_passes) if judge_passes is not None else [1] * n_q]
    questions_per_mem = [[{"kind": "new", "qtype": "single_hop"} for _ in range(n_q)]]
    writer_rewards, _, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [rec], c, questions_per_mem,
    )
    # reward is placed at the last real response token (index 3 here)
    return float(writer_rewards[0, 3]), metrics


def _solver_score(
    response_text, gold, qtype="single_hop", search_efficiency_penalty=0.0,
    answer_reward_metric="token_f1", return_details=False,
):
    stub = _trainer_stub(
        search_efficiency_penalty=search_efficiency_penalty,
        answer_reward_metric=answer_reward_metric,
    )
    stub.tokenizer = _StubTokenizer([response_text])
    extra = {
        "answer": gold,
        "qtype": qtype,
        "writer_idx": 0,
        "q_idx": 0,
    }
    solver_batch = _dp(
        (1, 4),
        non_tensor_batch={
            "extra_info": np.array([extra], dtype=object)
        },
    )
    writer_batch = _dp((1, 4))
    rec = {"n_tokens": 10, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}
    c = [[1]]
    questions_per_mem = [[{"kind": "new"}]]
    _, solver_rewards, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [rec], c, questions_per_mem
    )
    score = float(solver_rewards[0, 3])
    return (score, extra, metrics) if return_details else score


# --------------------------------------------------------------- writer reward

def test_exact_match_axis_removes_partial_solver_and_writer_credit():
    response = "<search>capital</search><answer>Paris France</answer>"
    assert 0.0 < _solver_score(response, "Paris", answer_reward_metric="token_f1") < 1.0
    exact_score, exact_extra, exact_metrics = _solver_score(
        response, "Paris", answer_reward_metric="exact_match", return_details=True
    )
    assert exact_score == 0.0
    assert 0.0 < exact_extra["solver_lexical_token_f1"] < 1.0
    assert exact_extra["solver_raw_f1_reward"] == pytest.approx(
        exact_extra["solver_lexical_token_f1"]
    )
    assert exact_extra["solver_raw_answer_reward"] == 0.0
    assert exact_extra["solver_answer_reward_metric"] == "exact_match"
    assert exact_metrics["memsp/solver_f1_all"] > 0.0
    assert exact_metrics["memsp/solver_answer_reward_all"] == 0.0

    common = dict(
        mem_records=[{"n_tokens": 0, "budget": 512, "entries": [], "overflow": False}],
        solver_answers=[response],
        gold_answers=["Paris"],
        grounded_credit=0.0,
    )
    dense_reward, _ = _writer_reward(**common, answer_reward_metric="token_f1")
    exact_reward, _ = _writer_reward(**common, answer_reward_metric="exact_match")
    assert dense_reward > 0.0
    assert exact_reward == 0.0


def test_self_judge_is_the_solver_and_accumulator_dimension_when_selected():
    stub = _trainer_stub(answer_reward_metric="self_judge")
    stub.answer_reward_f1_blend = 0.0
    stub._self_judge_scores = lambda items: [0.5 for _ in items]
    stub.tokenizer = _StubTokenizer([
        "<search>capital</search><answer>Paris</answer>"
    ])
    extra = {
        "answer": "Paris", "question": "What is the capital?",
        "qtype": "single_hop", "writer_idx": 0, "q_idx": 0,
    }
    solver_batch = _dp(
        (1, 4),
        non_tensor_batch={"extra_info": np.array([extra], dtype=object)},
    )
    writer_batch = _dp((1, 4))
    record = {"n_tokens": 0, "budget": 512, "entries": [], "overflow": False}
    _, solver_rewards, _, acc = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [record], [[1]],
        [[{"kind": "new", "qtype": "single_hop"}]],
    )
    # Lexical F1 is perfect, but both policy reward and downstream/proposer
    # accumulator follow the selected PARTIAL self-judge score.
    assert extra["solver_lexical_token_f1"] == pytest.approx(1.0)
    assert float(solver_rewards[0, 3]) == pytest.approx(0.5)
    assert acc[(0, 0)] == pytest.approx([0.5])
    assert extra["solver_answer_reward_metric"] == "self_judge"


def test_precomputed_self_judge_keeps_reward_without_a_second_judge_call():
    stub = _trainer_stub(answer_reward_metric="self_judge")
    stub.answer_reward_f1_blend = 0.0
    stub._self_judge_scores = lambda items: (_ for _ in ()).throw(
        AssertionError("batched judge must not run again per exam")
    )
    stub.tokenizer = _StubTokenizer([
        "<search>capital</search><answer>Paris</answer>"
    ])
    extra = {
        "answer": "Paris", "question": "What is the capital?",
        "qtype": "single_hop", "writer_idx": 0, "q_idx": 0,
    }
    solver_batch = _dp(
        (1, 4),
        non_tensor_batch={"extra_info": np.array([extra], dtype=object)},
    )
    writer_batch = _dp((1, 4))
    record = {"n_tokens": 0, "budget": 512, "entries": [], "overflow": False}

    _, solver_rewards, _, acc = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [record], [[1]],
        [[{"kind": "new", "qtype": "single_hop"}]],
        precomputed_answer_judges=([0.5], 0),
    )

    assert float(solver_rewards.sum()) == pytest.approx(0.5)
    assert acc[(0, 0)] == pytest.approx([0.5])


def test_writer_perfect_memory_scores_near_one():
    reward, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=[
            "<search>q</search><answer>Paris</answer>",
            "<search>q</search><answer>Tuesday</answer>",
        ],
        gold_answers=["Paris", "Tuesday"],
    )
    # near 1.0 minus a tiny size penalty (50/512 * 0.05 ~= 0.005)
    assert reward > 0.9


def test_writer_useless_memory_scores_near_zero():
    reward, _ = _writer_reward(
        mem_records=[{"n_tokens": 20, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>I don't know</answer>", "<search>q</search><answer>unclear</answer>"],
        gold_answers=["Paris", "Tuesday"],
        judge_passes=[0, 0],
    )
    assert reward < 0.1


def test_writer_gets_neutral_zero_reward_not_size_penalty_when_dialog_has_no_questions():
    """2026-07-27 P0 fix: a dialog whose live proposer produced zero valid
    questions this step must NOT be scored as a memory failure. An earlier
    version borrowed a question from a sibling dialog (which corrupted the
    writer/proposer signal -- see grouped_stage4_question_sources); the
    corrected behavior is an empty question list. Reward calculation remains
    neutral for diagnostics, while writer_update_indices removes these rows
    from the actor update entirely so entropy/KL cannot move them. A large
    memory must therefore not drag this diagnostic reward below zero."""
    reward, metrics = _writer_reward(
        mem_records=[{"n_tokens": 5000, "budget": 512, "entries": [{"fact": "x"}] * 200, "overflow": True}],
        solver_answers=[], gold_answers=[],
    )
    assert reward == pytest.approx(0.0, abs=1e-9)
    assert metrics["memsp/writer_reward_f1_component_mean"] == pytest.approx(0.0)


def test_writer_gets_partial_grounding_credit_on_solver_read_failure():
    reward, metrics = _writer_reward(
        mem_records=[{"n_tokens": 0, "budget": 512, "entries": [{"fact": "Paris"}], "overflow": False}],
        solver_answers=["<search>capital</search><answer>wrong</answer>"],
        gold_answers=["Paris"],
        judge_passes=[1],
    )
    assert reward == pytest.approx(0.3)
    assert metrics["memsp/writer_reward_f1_component_mean"] == 0.0
    assert metrics["memsp/writer_reward_grounded_component_mean"] == 1.0


def test_grounding_gated_f1_preserves_supported_reward_exactly():
    common = dict(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "Paris"}],
            "overflow": False,
        }],
        solver_answers=["<search>capital</search><answer>Paris France</answer>"],
        gold_answers=["Paris"],
        judge_passes=[1],
        grounded_credit=0.3,
    )
    legacy, _ = _writer_reward(**common, grounding_gated_f1=False)
    gated, _ = _writer_reward(**common, grounding_gated_f1=True)
    assert gated == pytest.approx(legacy)


def test_grounding_gated_f1_removes_unsupported_exact_guess_credit():
    common = dict(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "unsupported distractor"}],
            "overflow": False,
        }],
        solver_answers=["<search>capital</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        judge_passes=[0],
        grounded_credit=0.3,
    )
    legacy, _ = _writer_reward(**common, grounding_gated_f1=False)
    gated, _ = _writer_reward(**common, grounding_gated_f1=True)
    assert legacy == pytest.approx(0.7)
    assert gated == pytest.approx(0.0)


def test_grounding_gated_f1_uses_continuous_sufficiency_score_not_binary_threshold():
    """2026-09-25: c[i][j] is a hard int(mean_f1 >= 0.5) verdict from a
    NARROWER in-context probe than the full live-search solver reward.
    Measured this session: ~30% of temporal/multi-hop questions land at
    c=0, and per the check's own rationale text, over 90% of those have the
    evidence present -- the probe just missed the threshold (the same
    token_f1 brittleness already confirmed elsewhere this session), not a
    real write failure. grounded_for must use the continuous score
    (_last_sufficiency_f1, set by _solver_sufficiency_check right before
    _compute_memsp_rewards runs in production) instead of hard-zeroing the
    whole per-question reward whenever the binary gate says 0."""
    common = dict(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "unsupported distractor"}],
            "overflow": False,
        }],
        solver_answers=["<search>capital</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        judge_passes=[0],  # binary verdict says "insufficient"
        grounded_credit=0.3,
        grounding_gated_f1=True,
    )
    stub = _trainer_stub(
        grounded_credit=common["grounded_credit"],
        grounding_gated_f1=True,
    )
    stub.writer_exact_duplicate_penalty = 0.0
    stub.writer_quality_penalty_cap = 0.1
    stub.writer_bad_reference_penalty = 0.0
    stub.tokenizer = _StubTokenizer(common["solver_answers"])
    solver_batch = _dp(
        (1, 4),
        non_tensor_batch={
            "extra_info": np.array(
                [{"answer": "Paris", "qtype": "single_hop", "writer_idx": 0, "q_idx": 0}],
                dtype=object,
            )
        },
    )
    writer_batch = _dp((1, 4))
    c = [[0]]
    # The continuous probe actually scored 0.4 -- below the 0.5 threshold
    # (hence c=0), but real, nonzero partial credit, not "no evidence".
    stub._last_sufficiency_f1 = [[0.4]]
    questions_per_mem = [[{"kind": "new", "qtype": "single_hop"}]]
    writer_rewards, _, _, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [common["mem_records"][0]], c,
        questions_per_mem,
    )
    reward = float(writer_rewards[0, 3])
    # Old behavior (test above, same inputs minus _last_sufficiency_f1) was
    # a hard 0.0. With the continuous score, the writer must earn SOME
    # credit proportional to the 0.4 probe score, not be zeroed outright:
    # the solver's answer ("Paris") matches gold exactly (f1=1.0), so
    # gated = grounded_for * (grounded_credit + (1-grounded_credit)*f1)
    #       = 0.4 * (0.3 + 0.7*1.0) = 0.4.
    assert reward > 0.0
    assert reward == pytest.approx(0.4)


def test_invalid_writer_cannot_inherit_perfect_solver_credit_from_cached_memory():
    reward, metrics = _writer_reward(
        mem_records=[{
            "n_tokens": 300,
            "budget": 512,
            "entries": [{"fact": "Old cached memory already contains Paris."}],
            "overflow": False,
            "contract_valid": False,
            "parse_error": "invalid_json",
        }],
        solver_answers=["<search>capital</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
    )
    assert reward == pytest.approx(-1.0)
    assert metrics["memsp/writer_invalid_reward_override_rate"] == 1.0


def test_budget_rejected_writer_gets_explicit_penalty_not_neutral_noop_reward():
    reward, metrics = _writer_reward(
        mem_records=[{
            "n_tokens": 300,
            "budget": 512,
            "entries": [{"fact": "Old cached memory already contains Paris."}],
            "overflow": True,
            "contract_valid": True,
            "transaction_rejected": True,
            "transaction_rejection": {
                "reason": "budget_exceeded",
                "budget_tokens": 512,
                "would_be_tokens": 520,
                "overage_tokens": 8,
            },
        }],
        solver_answers=["<search>capital</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
    )

    assert reward == pytest.approx(-1.0)
    assert metrics["memsp/writer_transaction_rejected_rate"] == 1.0


def test_writer_copy_everything_reward_hacking_is_suppressed_by_size_penalty():
    """The one deliberately-kept shaping term (mu) exists specifically to stop
    this: dumping the whole raw session as memory trivially maximizes F1 with
    zero extraction effort. Confirm it actually costs measurable reward."""
    small_reward, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
    )
    huge_reward, _ = _writer_reward(
        mem_records=[{"n_tokens": 5000, "budget": 512, "entries": [{"fact": "x"}] * 200, "overflow": True}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
    )
    # both get F1=1, but the oversized memory must score meaningfully lower
    assert huge_reward < small_reward - 0.1


def test_writer_resource_charges_are_action_relative():
    reward, _ = _writer_reward(
        mem_records=[{
            "n_tokens": 450,
            "pre_memory_n_tokens": 400,
            "pre_memory_exact_duplicate_count": 2,
            "budget": 500,
            "entries": [
                {"fact": "Paris"}, {"fact": "Paris"},
                {"fact": "Rome"}, {"fact": "Rome"},
                {"fact": "Berlin"}, {"fact": "Berlin"},
            ],
            "overflow": False,
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        grounded_credit=0.0,
        exact_duplicate_penalty=0.1,
        quality_penalty_cap=0.1,
    )
    # Content stays raw post-write F1 (=1), while the independent resource
    # term charges only the +50/500 tokens caused by this action (the duplicate penalty
    # was deleted 2026-10-01: a duplicate costs budget; DELETE removes it).
    assert reward == pytest.approx(1.0 - 0.05 * (50 / 500))


def test_writer_reward_no_longer_weights_retention_over_new():
    """Confirms the retention_weight=3.0 removal actually took effect: a
    memory that's good on new facts but bad on retention scores identically
    to one that's good on retention but bad on new facts."""
    good_new_bad_retention, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>", "<search>q</search><answer>wrong</answer>"],
        gold_answers=["Paris", "London"],
    )
    good_retention_bad_new, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>wrong</answer>", "<search>q</search><answer>London</answer>"],
        gold_answers=["Paris", "London"],
    )
    assert good_new_bad_retention == pytest.approx(good_retention_bad_new, abs=1e-6)


# --------------------------------------------------------------- solver reward

def test_solver_answer_without_search_is_scored_like_validation():
    """2026-10-05: no "must search" rule. Validation and test score an answer
    given without searching like any other, so training does too; only a
    malformed search attempt zeroes the answer (protocol)."""
    assert _solver_score("<answer>Paris</answer>", gold="Paris") == pytest.approx(1.0)
    assert _solver_score(
        "<search>Paris</search</search><answer>Paris</answer>", gold="Paris"
    ) == 0.0


def test_solver_correct_answer_with_search_scores_full_f1():
    score = _solver_score(
        "<search>where does she live</search><answer>Paris</answer>", gold="Paris"
    )
    assert score == pytest.approx(1.0)


def test_solver_no_longer_penalized_for_duplicate_search_queries():
    """invalid_search_penalty was removed: duplicate/junk queries alongside a
    correct final answer must now score the FULL f1, not a docked value."""
    score = _solver_score(
        "<search>a</search><search>a</search><search>a</search><answer>Paris</answer>",
        gold="Paris",
    )
    assert score == pytest.approx(1.0)


def test_solver_policy_reward_penalizes_wasted_search_without_changing_raw_f1():
    response = (
        "<search>Caroline adoption</search>"
        "<information>[{\"id\":\"m1\",\"fact\":\"Caroline researched adoption agencies\"}]</information>"
        "<search>Caroline agencies</search>"
        "<information>no new results; entries returned earlier were omitted</information>"
        "<answer>Adoption agencies</answer>"
    )
    unshaped = _solver_score(response, "Adoption agencies")
    shaped = _solver_score(
        response, "Adoption agencies", search_efficiency_penalty=0.05
    )
    assert unshaped == pytest.approx(1.0)
    assert shaped == pytest.approx(0.95)


def test_role_reward_components_are_attached_to_exact_outputs():
    stub = _trainer_stub(search_efficiency_penalty=0.05)
    response = (
        "<search>Caroline adoption</search>"
        "<information>no results</information>"
        "<answer>Adoption agencies</answer>"
    )
    stub.tokenizer = _StubTokenizer([response])
    extra = {
        "answer": "Adoption agencies", "qtype": "single_hop",
        "writer_idx": 0, "q_idx": 0, "search_mode": 1,
    }
    solver_batch = _dp(
        (1, 4), non_tensor_batch={"extra_info": np.array([extra], dtype=object)}
    )
    writer_batch = _dp((1, 4))
    record = {
        "n_tokens": 10, "budget": 512, "entries": [{"fact": "x"}],
        "overflow": False, "contract_valid": True,
    }
    _, solver_rewards, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [record], [[1]],
        [[{"kind": "new", "qtype": "single_hop"}]],
    )
    assert extra["solver_raw_f1_reward"] == pytest.approx(1.0)
    assert extra["solver_wasted_search_calls"] == 1
    assert extra["solver_search_efficiency_penalty"] == pytest.approx(0.05)
    assert extra["solver_policy_reward"] == pytest.approx(0.95)
    assert metrics["memsp/solver_wasted_search_calls_mean"] == pytest.approx(1.0)
    assert metrics["memsp/solver_wasted_search_call_rate"] == pytest.approx(1.0)
    assert float(solver_rewards[0, 3]) == pytest.approx(0.95)
    assert record["writer_reward_components"]["final_reward"] == pytest.approx(
        record["writer_reward_components"]["content_reward"]
        - record["writer_reward_components"]["size_penalty"]
    )


def test_solver_one_malformed_search_zeroes_reward_even_alongside_a_clean_one():
    """2026-08-01: the reward gate used to check only 'does at least one
    valid query exist' (extract_search_queries non-empty) -- a response with
    one clean search AND a separate malformed/dangling search elsewhere still
    earned full credit. Real data showed this under-corrected the original
    malformed-search bug fix (qprop32 step30: 0.3473 loose vs 0.3386 strict).
    The gate now uses search_contract_valid, matching extract_answer's own
    fail-the-whole-response-on-any-malformation precedent: one bad attempt
    must zero the reward even alongside an otherwise-clean one."""
    score = _solver_score(
        "<search>where does she live</search><search>dangling with no close"
        "<answer>Paris</answer>",
        gold="Paris",
    )
    assert score == 0.0


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("20 July 2022", "2022-07-20"),
        ("17 July 2022", "20 July 2022"),
        ("20 July 2022", "20 July 2022 at 11:01 AM"),
    ],
)
def test_solver_temporal_reward_uses_the_same_token_f1_as_other_types(answer, gold):
    response = f"<search>q</search><answer>{answer}</answer>"
    temporal_score = _solver_score(response, gold=gold, qtype="temporal")
    ordinary_score = _solver_score(response, gold=gold, qtype="single_hop")
    assert temporal_score == pytest.approx(ordinary_score)


# ------------------------------------------------------------- qproposer reward

def _qprop_reward(
    cands, per_cand_scores, slotted_ks, reward_type="intermediate_difficulty",
    invalid_penalty=0.0, all_wrong_neutral=False,
):
    """cands: list of candidate dicts (valid/reject_stage). per_cand_scores:
    {k: [solver answer-reward scores]} for scored candidates. The dimension is
    selected by answer_reward_metric in production (self-judge, F1, etc.). slotted_ks:
    set of k's that got a live solver slot at all (valid ones not in here are
    the 'never reached a slot' case).

    invalid_penalty defaults to 0.0, matching the real production default
    (quarl/config/rl_config.yaml's memsp.m7.invalid_penalty, CHANGED
    2026-08-03 from -1.0 -- see that config's own comment for why -1.0
    dominated the gradient toward "avoid the format gates" over the actual
    minimax objective). A -1.0 default here would silently test a penalty
    the running system no longer uses; tests that specifically exercise a
    negative penalty pass invalid_penalty=-1.0 explicitly.
    """
    stub = _trainer_stub(reward_type=reward_type, invalid_penalty=invalid_penalty)
    stub.qprop_all_wrong_neutral = all_wrong_neutral  # the reward mechanism alone; production default is True
    n = len(cands)
    questions_per_mem = [[
        {"_prop_k": k} for k in slotted_ks
    ]]
    c = [[1] * len(slotted_ks)]
    acc = {}
    for idx, k in enumerate(slotted_ks):
        acc[(0, idx)] = per_cand_scores.get(k, [0.0])
    prop_gen = _dp((n, 4))
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    return [float(vals[k, 3]) for k in range(n)], metrics


def test_qprop_invalid_candidate_gets_flat_penalty_regardless_of_stage():
    # gate_D removed from this case 2026-09-15 -- see the dedicated
    # neutral-exclusion test below. Every OTHER invalid reason (parse
    # failure, any content gate testing the rollout's OWN output) keeps the
    # flat penalty unchanged. invalid_penalty=-1.0 requested explicitly:
    # this test exercises the MECHANISM (any invalid reason gets the exact
    # configured penalty, uniformly), not today's production value (0.0,
    # see _qprop_reward's docstring) -- a nonzero value makes the assertion
    # meaningful instead of vacuously true at the current default.
    cands = [
        {"valid": False, "reject_stage": "parse"},
        {"valid": False, "reject_stage": "gate_A"},
    ]
    rewards, _ = _qprop_reward(cands, {}, slotted_ks=[], invalid_penalty=-1.0)
    assert rewards == [-1.0, -1.0]
    assert all(cand["proposer_reward"] == -1.0 for cand in cands)
    assert all(cand["proposer_reward_components"]["trainable"] for cand in cands)


def test_qprop_gate_d_duplicate_is_neutral_and_not_trainable():
    # 2026-09-15: gate_D (cross-step or same-step novelty, exact-text or
    # semantic) used to get the same flat qprop_invalid_penalty as every
    # other invalid reason. Corrected after explicit user challenge: with 4
    # duplicate candidates where only 1 survives to be kept, the other 3
    # rejections are not something THAT rollout could have controlled (no
    # rollout has visibility into what other rollouts/prior steps already
    # asked), so flat
    # -1.0 there is noise, not a learnable lesson. Neutral exclusion (like
    # verification_inconclusive) is the principled treatment.
    cands = [{
        "valid": False,
        "reject_stage": "gate_D",
        "gates": {"D_novelty": {"passed": False, "reason": "semantic_duplicate"}},
    }]
    rewards, _ = _qprop_reward(cands, {}, slotted_ks=[])
    assert rewards == [0.0]
    assert cands[0]["proposer_trainable"] is False
    assert cands[0]["proposer_reward_reason"] == (
        "excluded_gate_d_duplicate:semantic_duplicate"
    )


def test_qprop_scheduled_abstention_is_always_trainable():
    # 2026-09-19: every abstention that reaches this branch was drawn from
    # feasible_stage4_qtypes -- allocate_stage4_qtypes restricts the
    # schedule to feasible types and is never substituted afterwards, so a
    # real candidate's qtype can never appear in its own infeasible_qtypes.
    # An earlier version of this code branched on exactly that condition
    # ("infeasible_qtypes") and was dead in production; this test pins the
    # honest behavior instead -- every scheduled abstention is trainable,
    # full stop, regardless of what infeasible_qtypes happens to say
    # (including this adversarial case where it's set, to prove the field
    # is no longer consulted).
    cands = [{
        "valid": False,
        "reject_stage": None,
        "selection_stage": "abstained_no_valid_question",
        "qtype": "multi_hop",
        "infeasible_qtypes": ["multi_hop"],
    }]
    _, metrics = _qprop_reward(cands, {}, slotted_ks=[])
    assert cands[0]["proposer_trainable"] is True
    assert cands[0]["proposer_reward_reason"] == "abstained_scheduled"
    assert metrics["qprop/abstained_scheduled_count"] == 1


def test_qprop_scheduled_abstention_reward_tracks_invalid_penalty_not_hardcoded():
    # 2026-09-19: abstention reward is self.qprop_invalid_penalty, not an
    # independently hardcoded literal that merely happens to equal today's
    # production default (0.0). Requesting a nonzero invalid_penalty here
    # and asserting the abstention reward MATCHES it (rather than reading
    # 0.0 regardless) is what actually distinguishes "tied to the knob"
    # from "hardcoded to a number that currently matches the knob" -- the
    # two are indistinguishable at invalid_penalty=0.0.
    cands = [{
        "valid": False, "reject_stage": None,
        "selection_stage": "abstained_no_valid_question",
    }]
    rewards, _ = _qprop_reward(cands, {}, slotted_ks=[], invalid_penalty=-1.0)
    assert rewards == [-1.0]
    assert cands[0]["proposer_trainable"] is True
    # And it can never be a cheaper escape than an attempted-but-rejected
    # question: both land on the exact same floor.
    rejected = [{"valid": False, "reject_stage": "parse"}]
    rejected_rewards, _ = _qprop_reward(
        rejected, {}, slotted_ks=[], invalid_penalty=-1.0
    )
    assert rewards == rejected_rewards


def test_qprop_scheduled_abstention_reaches_optimizer_batch_under_reinforce_plus_plus():
    """End-to-end: allocate_stage4_qtypes -> candidate -> reward -> indices.

    Confirms the fix actually changes what enters the optimizer, not just
    what a reward dict says in isolation -- the concern that motivated the
    "entered vs eligible" distinction on qprop/reward_mean_trainable, and
    the gap this fix closes for REINFORCE++ specifically (GRPO already
    included these rows via a filled group-mean).
    """
    feasible = feasible_stage4_qtypes([], [], [], multi_hop_available=False)
    assert feasible == set()  # no current turns -> nothing schedulable
    # A dialog WITH current turns, so single_hop/temporal are feasible and a
    # model abstaining on one of them is the scenario under test.
    feasible = feasible_stage4_qtypes(
        [], [{"session_id": "s1", "timestamp": "t", "turns": [
            {"speaker": "A", "text": "hello"}
        ]}], [], multi_hop_available=False,
    )
    assert feasible == {"single_hop", "temporal"}
    schedule = allocate_stage4_qtypes(
        {"single_hop": 1.0, "temporal": 1.0}, feasible, 4, random.Random(0)
    )
    assert set(schedule) <= feasible

    cands = [
        {  # a real success, so the group/batch has a nonzero mean to beat
            "valid": True, "reject_stage": None, "qtype": schedule[0],
        },
        {  # the abstention under test
            "valid": False, "reject_stage": None,
            "selection_stage": "abstained_no_valid_question",
            "qtype": schedule[1],
            "infeasible_qtypes": sorted(set(["single_hop", "temporal"]) - feasible),
        },
    ]
    vals, _ = _qprop_reward(
        cands, per_cand_scores={0: [1.0]}, slotted_ks=[0]
    )
    assert cands[1]["proposer_trainable"] is True
    selected = qproposer_update_indices(
        cands, qprop_n=1, world_size=1, adv_estimator="reinforce_plus_plus"
    )
    assert 1 in selected, "abstention did not reach the optimizer batch"


def test_qprop_reward_mean_trainable_excludes_neutral_filled_rows():
    # A mixed batch: one scored success (s=0.5 -> difficulty 1.0), one
    # trainable invalid-penalty row (NOT part of scored_vals), and one
    # neutral-excluded gate_D duplicate (filled at mean(scored_vals)=1.0 for
    # logging only, not trainable). invalid_penalty=-1.0 requested
    # explicitly -- at production's current 0.0 default the invalid row
    # would coincidentally equal the scored row's difficulty (also 0 at the
    # extremes) often enough to make this assertion flaky/uninformative; a
    # distinct nonzero value makes the divergence unambiguous. If
    # reward_mean_trainable silently fell back to averaging every row like
    # reward_mean does, the two would be identical; because the invalid-
    # penalty row pulls the trainable-only mean down while the neutral fill
    # (pinned to the scored-only mean) keeps reward_mean anchored higher,
    # they must differ.
    cands = [
        {"valid": True, "reject_stage": None},
        {"valid": False, "reject_stage": "parse"},
        {
            "valid": False,
            "reject_stage": "gate_D",
            "gates": {"D_novelty": {"passed": False, "reason": "dup"}},
        },
    ]
    _, metrics = _qprop_reward(
        cands, per_cand_scores={0: [0.5]}, slotted_ks=[0], invalid_penalty=-1.0
    )
    assert [c["proposer_trainable"] for c in cands] == [True, True, False]
    assert metrics["qprop/reward_mean"] == pytest.approx((1.0 + -1.0 + 1.0) / 3)
    assert metrics["qprop/reward_mean_trainable"] == pytest.approx((1.0 + -1.0) / 2)
    assert metrics["qprop/reward_mean"] != pytest.approx(
        metrics["qprop/reward_mean_trainable"]
    )


def test_qprop_verifier_contract_failure_is_neutral_and_not_trainable():
    cands = [{
        "valid": False,
        "reject_stage": None,
        "selection_stage": "gate_C_verification_inconclusive",
        "quality_rejected": False,
        "verification_inconclusive": True,
        "verification_inconclusive_stage": "gate_C",
    }]
    rewards, metrics = _qprop_reward(cands, {}, slotted_ks=[])
    assert rewards == [0.0]
    assert cands[0]["proposer_trainable"] is False
    assert cands[0]["proposer_reward_reason"] == (
        "excluded_verification_inconclusive:gate_C"
    )
    assert metrics["qprop/verification_inconclusive_count"] == 1


def test_qprop_gate_metrics_exclude_inconclusive_tristate_verdicts():
    def candidate(passed, verdict):
        return {
            "valid": passed is True,
            "reject_stage": None,
            "selection_stage": (
                None if passed is True else "gate_A_verification_inconclusive"
            ),
            "verification_inconclusive": passed is None,
            "gate_a_source": "solver_verification",
            "gate_mh_source": "solver_verification",
            "gates": {
                "A_grounding": {
                    "passed": passed,
                    "candidate_verdict": verdict,
                    "verification_mode": (
                        "candidate_hidden_quality_plus_direct_support"
                    ),
                },
                "MH_necessity": {"passed": passed},
            },
        }

    _, metrics = _qprop_reward(
        [candidate(None, "inconclusive"), candidate(True, "correct")],
        {},
        slotted_ks=[],
    )
    for gate in ("a", "mh"):
        assert metrics[f"qprop/gate_{gate}_conclusive_frac_at_gate"] == 0.5
        assert metrics[f"qprop/gate_{gate}_pass_rate_at_gate"] == 1.0
    assert metrics["qprop/gate_a_shadow_fail_rate_at_gate"] == 0.0


def test_qprop_curriculum_miss_is_selection_exclusion_not_quality_rejection():
    cands = [{
        "valid": False,
        "reject_stage": None,
        "selection_stage": "coverage_target",
        "quality_rejected": False,
    }]
    rewards, metrics = _qprop_reward(cands, {}, slotted_ks=[])
    assert rewards == [0.0]
    assert cands[0]["proposer_reward_reason"] == (
        "excluded_curriculum_allocation_miss:coverage_target"
    )
    assert cands[0]["proposer_reward_components"]["quality_rejected"] is False
    assert metrics["qprop/selection_excluded_coverage_target"] == 1
    assert metrics["qprop/reject_parse"] == 0


def test_qprop_valid_but_unsupported_gets_literal_zero_not_a_penalty():
    cands = [{"valid": True, "reject_stage": None}]
    rewards, _ = _qprop_reward(cands, per_cand_scores={0: []}, slotted_ks=[0])
    # slotted, judge never passed (c=0 for this q) -> unused_valid path, k in
    # `slotted` -> literal 0.0, not a negative constant
    assert rewards[0] == 0.0


def test_qprop_no_actionability_floor_trivial_easy_question_near_zero():
    """A trivially-easy-but-SUPPORTED question (s=1.0, c=1) must still land
    near 0 -- it never tested the solver's boundary, so the raw difficulty
    formula (not an arbitrary bonus) is what should suppress it. This is
    unaffected by the P0 #3 coverage-gap fix below, which only changes
    behavior for c=0 (judge-unsupported) candidates."""
    cands = [{"valid": True, "reject_stage": None}]
    stub = _trainer_stub()
    questions_per_mem = [[{"_prop_k": 0}]]
    c = [[1]]
    acc = {(0, 0): [1.0]}
    prop_gen = _dp((1, 4))
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    assert float(vals[0, 3]) == pytest.approx(0.0, abs=1e-6)


def test_qprop_coverage_gap_reward_for_slotted_judge_unsupported_question():
    """The optional coverage-gap ablation is explicit and testable; it is not
    part of the default solver-F1-only proposer objective."""
    cands = [
        {"valid": True, "reject_stage": None},  # k=0: supported, trivial (s=1.0)
        {"valid": True, "reject_stage": None},  # k=1: judge-unsupported, slotted
    ]
    stub = _trainer_stub(coverage_gap_enable=True, coverage_gap_reward=0.5)
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 1}]]
    c = [[1, 0]]
    acc = {(0, 0): [1.0], (0, 1): [0.0]}
    prop_gen = _dp((2, 4))
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    assert float(vals[0, 3]) == pytest.approx(0.0, abs=1e-6)
    assert float(vals[1, 3]) == pytest.approx(0.5, abs=1e-6)
    assert cands[1]["coverage_gap"] is True
    assert cands[1]["proposer_trainable"] is True
    assert metrics["qprop/coverage_gap_count"] == 1


def test_qprop_coverage_gap_reward_does_not_apply_to_never_slotted_candidates():
    """A valid candidate that never reached ANY slot (pure capacity miss, not
    a judge verdict) must still use the old neutral-fill path, not the new
    coverage-gap reward -- the two are different situations (no evidence
    either way, vs. a judge explicitly saying insufficient)."""
    cands = [
        {"valid": True, "reject_stage": None},  # k=0: scored normally
        {"valid": True, "reject_stage": None},  # k=1: never slotted at all
    ]
    stub = _trainer_stub()
    questions_per_mem = [[{"_prop_k": 0}]]
    c = [[1]]
    acc = {(0, 0): [0.5]}
    prop_gen = _dp((2, 4))
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    assert "coverage_gap" not in cands[1]
    assert cands[1]["proposer_trainable"] is False
    assert metrics["qprop/valid_unslotted"] == 1
    assert metrics["qprop/coverage_gap_count"] == 0


def test_qprop_intermediate_difficulty_peaks_at_fifty_fifty():
    cands = [{"valid": True, "reject_stage": None}]
    r_mid, _ = _qprop_reward(cands, {0: [0.5]}, slotted_ks=[0], reward_type="intermediate_difficulty")
    r_easy, _ = _qprop_reward(cands, {0: [1.0]}, slotted_ks=[0], reward_type="intermediate_difficulty")
    r_hard, _ = _qprop_reward(cands, {0: [0.0]}, slotted_ks=[0], reward_type="intermediate_difficulty")
    assert r_mid[0] == pytest.approx(1.0)   # 4*0.5*0.5
    assert r_easy[0] == pytest.approx(0.0)
    assert r_hard[0] == pytest.approx(0.0)  # correctly does NOT reward unsolvable questions


def test_qprop_difficulty_success_threshold_zeroes_consistent_partial_matches():
    """2026-09-29: under mean-F1, a question EVERY rollout gets half right
    (F1 0.4 x4: 'soccer' vs gold 'playing soccer', a consistently wrong date)
    earns s=0.4 -> 4*s*(1-s)=0.96, nearly the maximum, although the solver
    is not uncertain at all. With the threshold the same branches are four
    failures (s=0 -> 0.0); four consistent F1 0.6 answers are four successes
    (s=1 -> 0.0); only genuine disagreement (1,0,1,0 -> s=0.5) pays 1.0."""
    cands = [{"valid": True, "reject_stage": None}]
    legacy, _ = _qprop_reward(cands, {0: [0.4, 0.4, 0.4, 0.4]}, slotted_ks=[0])
    assert legacy[0] == pytest.approx(0.96)

    def _binarized(scores):
        stub = _trainer_stub(reward_type="intermediate_difficulty", invalid_penalty=0.0)
        stub.qprop_difficulty_success_threshold = 0.5
        cands_local = [{"valid": True, "reject_stage": None}]
        acc = {(0, 0): scores}
        vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
            stub, _dp((1, 4)), cands_local, [[{"_prop_k": 0}]], [[1]], acc
        )
        return float(vals[0, 3]), cands_local[0], metrics

    reward, rec, metrics = _binarized([0.4, 0.4, 0.4, 0.4])
    assert reward == pytest.approx(0.0)
    assert rec["solver_success_rate"] == pytest.approx(0.0)
    assert rec["solver_success_rate_raw_f1"] == pytest.approx(0.4)
    assert rec["consistent_partial_match"] is True
    assert metrics["qprop/consistent_partial_share"] == pytest.approx(1.0)
    assert metrics["qprop/difficulty_success_threshold"] == pytest.approx(0.5)

    reward, rec, _ = _binarized([0.6, 0.6, 0.6, 0.6])
    assert reward == pytest.approx(0.0)
    assert rec["solver_success_rate"] == pytest.approx(1.0)

    reward, rec, metrics = _binarized([1.0, 0.0, 1.0, 0.0])
    assert reward == pytest.approx(1.0)
    assert rec["consistent_partial_match"] is False
    assert metrics["qprop/consistent_partial_share"] == pytest.approx(0.0)

    # Legacy mode still reports the diagnostic share without changing reward.
    stub = _trainer_stub(reward_type="intermediate_difficulty", invalid_penalty=0.0)
    cands_local = [{"valid": True, "reject_stage": None}]
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp((1, 4)), cands_local, [[{"_prop_k": 0}]], [[1]],
        {(0, 0): [0.4, 0.4, 0.4, 0.4]},
    )
    assert float(vals[0, 3]) == pytest.approx(0.96)
    assert metrics["qprop/consistent_partial_share"] == pytest.approx(1.0)
    assert metrics["qprop/difficulty_success_threshold"] == pytest.approx(0.0)


def test_qprop_threshold_uses_self_judge_dimension_without_f1_fallback():
    stub = _trainer_stub(reward_type="intermediate_difficulty")
    stub.answer_reward_metric = "self_judge"
    stub.qprop_difficulty_success_threshold = 1.0
    cand = {"valid": True, "reject_stage": None}
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp((1, 4)), [cand], [[{"_prop_k": 0}]], [[1]],
        {(0, 0): [0.5, 0.5, 0.5, 0.5]},
    )
    assert float(vals[0, 3]) == pytest.approx(0.0)
    assert cand["solver_success_rate_raw"] == pytest.approx(0.5)
    assert cand["solver_success_rate"] == pytest.approx(0.0)
    assert cand["proposer_reward_components"]["answer_reward_metric"] == "self_judge"


def test_qprop_one_minus_acc_REWARD_HACKING_maximally_rewards_unsolvable_questions():
    """DOCUMENTED VULNERABILITY, not a bug to silently fix: under
    one_minus_acc (SSP's raw minimax), a question the solver gets COMPLETELY
    wrong (s=0.0) despite the memory genuinely supporting it earns MAXIMUM
    reward (1.0) -- identical to a perfectly-calibrated 50/50 question. This
    is a real incentive toward generating technically-grounded-but-
    practically-unanswerable/adversarial questions. intermediate_difficulty
    (test above) does not have this failure mode (s=0.0 -> reward 0.0). If
    v7_minimax (one_minus_acc) shows qprop/success_rate_mean trending toward
    0 over training while judge_pass stays high, THIS is the mechanism to
    suspect first."""
    cands = [{"valid": True, "reject_stage": None}]
    r_unsolvable, _ = _qprop_reward(cands, {0: [0.0]}, slotted_ks=[0], reward_type="one_minus_acc")
    r_calibrated, _ = _qprop_reward(cands, {0: [0.5]}, slotted_ks=[0], reward_type="one_minus_acc")
    assert r_unsolvable[0] == pytest.approx(1.0)
    assert r_calibrated[0] == pytest.approx(0.5)
    assert r_unsolvable[0] > r_calibrated[0]
    # 2026-10-10: with all-wrong neutrality (the production default) the unsolvable
    # question earns the proposer nothing either way, which closes this hole
    cands = [{"valid": True, "reject_stage": None}]
    _qprop_reward(cands, {0: [0.0]}, slotted_ks=[0], reward_type="one_minus_acc", all_wrong_neutral=True)
    assert cands[0]["proposer_trainable"] is False
    assert cands[0]["proposer_reward_reason"] == "excluded_all_wrong_downstream"


def test_no_role_exposes_exact_reward_formula_or_coefficients():
    # 2026-09-16: writer and proposer used to spell out every exact reward
    # coefficient (penalty values, credit weights, caps, the literal "reward =
    # 4 * s * (1 - s)" formula) directly to the model -- a real reward-hacking
    # surface a model could calibrate against (this project's own diagnosis
    # already found a real "collision/ambiguous questions score higher" bias;
    # showing the model the precise peaked-at-0.5 curve makes deliberately
    # targeting that bias easier, not harder). Rewritten so all three roles
    # now match solver's own already-established pattern (see
    # SEARCH_CONTRACT_STATEMENT): qualitative behavioral guidance -- what is
    # rewarded/penalized and in which direction -- never the exact numbers.
    # Explicit user direction: "remove that totally !! so no new ones could
    # use it". _solver_reward_contract(stub, search_mode) was removed
    # entirely earlier the same day -- its old per-call, config-dependent
    # sentence pair is now the constant SEARCH_CONTRACT_STATEMENT, baked
    # into SOLVER_SYSTEM, which takes no trainer config at all any more so
    # it structurally cannot leak numeric internals.
    stub = _trainer_stub(
        mu=0.01, invalid_penalty=-1.0, reward_type="one_minus_acc",
        grounded_credit=0.3, search_efficiency_penalty=0.05,
    )
    writer = MemSPRayTrainer._writer_reward_contract(stub)
    solver = MemSPRayTrainer.SEARCH_CONTRACT_STATEMENT
    proposer = MemSPRayTrainer._qproposer_reward_contract(stub)

    # No exact numeric reward coefficients anywhere, for any role.
    for text, label in [(writer, "writer"), (solver, "solver"), (proposer, "proposer")]:
        assert "0.7" not in text, label
        assert "0.01" not in text, label
        assert "0.05" not in text, label
        assert "512" not in text, label
        assert "4 * s * (1 - s)" not in text, label
        assert "reward = 1 - s" not in text, label
        assert "EXACT TRAINING REWARD" not in text, label

    # Writer/proposer reward-contract shims are deliberately empty so no
    # future call site can accidentally re-expose qualitative reward hints.
    assert writer == ""
    assert proposer == ""
    assert "Interface contract" in solver
    assert "one non-empty final answer inside <answer>" in solver


def test_proposer_prompt_never_reflects_writer_gap_credit():
    """Trainer configuration must not alter model-visible reward text."""
    stub = _trainer_stub(reward_type="intermediate_difficulty")
    stub.qprop_writer_gap_credit_enable = False
    stub.qprop_writer_gap_lambda = 0.5
    off_text = MemSPRayTrainer._qproposer_reward_contract(stub)
    assert off_text == ""

    stub.qprop_writer_gap_credit_enable = True
    on_text = MemSPRayTrainer._qproposer_reward_contract(stub)
    assert on_text == ""


def test_qprop_never_slotted_valid_candidate_filled_to_scored_mean_not_penalized():
    """A valid candidate that never got a live solver slot (capacity, not its
    fault) must not be pushed below the REINFORCE++ baseline like an actual
    failure would be."""
    stub = _trainer_stub()
    cands = [
        {"valid": True, "reject_stage": None},  # k=0: gets a slot, scored s=0.8
        {"valid": True, "reject_stage": None},  # k=1: never gets a slot
    ]
    questions_per_mem = [[{"_prop_k": 0}]]  # only k=0 occupies a slot
    c = [[1]]
    acc = {(0, 0): [0.8]}
    prop_gen = _dp((2, 4))
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    difficulty_k0 = 4.0 * 0.8 * 0.2  # intermediate_difficulty default
    assert float(vals[0, 3]) == pytest.approx(difficulty_k0)
    assert float(vals[1, 3]) == pytest.approx(difficulty_k0)  # filled to scored mean, not 0


def test_qprop_duplicate_copies_share_the_first_copy_reward():
    """Two exact copies of one dialog's question: the gate rejects the second
    ("duplicate_question", the solver answers the question once) and both
    copies get the first copy's reward divided by two, whatever their order,
    so the pair earns no more than one question and neither is penalized."""
    cands = [
        {"valid": True, "reject_stage": None, "q": "Same question?", "question_norm": "same question"},
        {"valid": False, "reject_stage": "duplicate_question", "q": "same question",
         "question_norm": "same question"},
    ]
    questions_per_mem = [[{"_prop_k": 0}]]
    c = [[1]]
    acc = {(0, 0): [0.8]}
    prop_gen = _dp((2, 4))
    stub = _trainer_stub(qprop_n=2)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    split_val = (4.0 * 0.8 * 0.2) / 2
    assert float(vals[0, 3]) == pytest.approx(split_val)
    assert float(vals[1, 3]) == pytest.approx(split_val)
    assert cands[0]["proposer_trainable"] is True
    assert cands[1]["proposer_trainable"] is True
    assert "duplicate_share:2" in cands[0]["proposer_reward_reason"]
    assert "duplicate_share:2" in cands[1]["proposer_reward_reason"]


def test_qprop_duplicate_reward_split_ignores_distinct_questions():
    """A candidate that never got a slot for a reason OTHER than being an
    exact-text duplicate (here: a genuinely distinct question, still capped
    out under a hypothetical scarce-slot scenario) must not be pulled into
    someone else's cluster and must keep the plain neutral-fill treatment."""
    cands = [
        {"valid": True, "reject_stage": None, "question": "question A"},
        {"valid": True, "reject_stage": None, "question": "question B"},
    ]
    questions_per_mem = [[{"_prop_k": 0}]]
    c = [[1]]
    acc = {(0, 0): [0.8]}
    prop_gen = _dp((2, 4))
    stub = _trainer_stub(qprop_n=2)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    difficulty_k0 = 4.0 * 0.8 * 0.2
    assert float(vals[0, 3]) == pytest.approx(difficulty_k0)
    assert float(vals[1, 3]) == pytest.approx(difficulty_k0)
    assert cands[1]["proposer_trainable"] is False
    assert cands[1]["proposer_reward_reason"] == "excluded_no_solver_slot"


def test_qprop_duplicate_share_is_scoped_per_dialog():
    """A copy is matched to the first occurrence in its own dialog, never to the
    same text in another dialog."""
    cands = [
        {"valid": True, "reject_stage": None, "q": "same question", "question_norm": "same question"},  # dialog 0
        {"valid": True, "reject_stage": None, "q": "other", "question_norm": "other"},  # dialog 0
        {"valid": True, "reject_stage": None, "q": "same question", "question_norm": "same question"},  # dialog 1
        {"valid": False, "reject_stage": "duplicate_question", "q": "same question",
         "question_norm": "same question"},  # dialog 1 copy
    ]
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 2}]]
    c = [[1, 1]]
    acc = {(0, 0): [0.8], (0, 1): [0.6]}
    prop_gen = _dp((4, 4))
    stub = _trainer_stub(qprop_n=2)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    assert float(vals[0, 3]) == pytest.approx(4.0 * 0.8 * 0.2)
    assert "duplicate_share" not in cands[0]["proposer_reward_reason"]
    assert float(vals[2, 3]) == pytest.approx(4.0 * 0.6 * 0.4 / 2)
    assert float(vals[3, 3]) == pytest.approx(4.0 * 0.6 * 0.4 / 2)


def _solver_extra(rows):
    return [{"writer_idx": w, "q_idx": q, "judge_pass": j} for w, q, j in rows]


class _FilterOnly:
    """Exercise the branch selector without constructing a full trainer."""
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
    _select = MemSPRayTrainer._select_solver_update_rows

    def __init__(self, mode):
        self.solver_branch_filter = mode

    def select(self, extra, acc):
        return type(self)._select(self, extra, acc)


def test_solver_branch_filter_modes_are_two_sided():
    # group A: judge said no, but a rollout scored -> demonstrably solvable
    # group B: judge said yes, but every rollout scored zero -> no evidence
    # group C: judge said yes and a rollout scored -> uncontroversial
    extra = _solver_extra([(0, 0, 0), (0, 0, 0), (0, 1, 1), (0, 1, 1), (1, 0, 1), (1, 0, 1)])
    acc = {(0, 0): [0.0, 0.6], (0, 1): [0.0, 0.0], (1, 0): [0.4, 0.9]}

    judge = _FilterOnly("judge").select(extra, acc)
    # the historical filter rejects the solvable group and admits the unsolvable one
    assert judge == [2, 3, 4, 5]

    solvable = _FilterOnly("solvable").select(extra, acc)
    # never reject a question the memory demonstrably answered ...
    assert 0 in solvable and 1 in solvable
    # ... and never train on one nothing could answer
    assert 2 not in solvable and 3 not in solvable
    assert solvable == [0, 1, 4, 5]

    assert _FilterOnly("none").select(extra, acc) == [0, 1, 2, 3, 4, 5]

    frontier = _FilterOnly("frontier").select(extra, acc)
    # GRPO needs within-group reward variance. Both mixed groups teach; the
    # equal all-wrong group does not.
    assert frontier == [0, 1, 4, 5]


def test_solver_frontier_drops_equal_partial_rewards():
    extra = _solver_extra([(0, 0, 1), (0, 0, 1), (0, 1, 1), (0, 1, 1)])
    acc = {(0, 0): [0.5, 0.5], (0, 1): [0.0, 0.5]}
    assert _FilterOnly("frontier").select(extra, acc) == [2, 3]


def test_optional_frontier_matches_shaped_solver_policy_reward():
    extra = _solver_extra([(0, 0, 1), (0, 0, 1)])
    extra[0]["solver_policy_reward"] = 0.5
    extra[1]["solver_policy_reward"] = 0.4
    # Raw self-judge answers are equal, but an explicitly configured shaping
    # term made the actual GRPO rewards differ. The optional filter must follow
    # the same scalar as the optimizer, not a stale side channel.
    assert _FilterOnly("frontier").select(extra, {(0, 0): [0.5, 0.5]}) == [0, 1]


def test_solver_branch_filter_solvable_handles_empty_accumulator():
    extra = _solver_extra([(0, 0, 1), (0, 0, 1)])
    assert _FilterOnly("solvable").select(extra, {}) == []
    assert _FilterOnly("solvable").select(extra, None) == []


def test_llm_judge_metric_falls_back_to_token_f1_for_non_solver_callers():
    from quarl.memsp.scoring import answer_reward_score, best_token_f1

    assert answer_reward_score("blue car", ["a blue car"], "llm_judge") == (
        best_token_f1("blue car", ["a blue car"])
    )


def test_llm_judge_module_scores_and_reports_failures(monkeypatch):
    import quarl.memsp.llm_judge as lj

    class _Msg:
        def __init__(self, c): self.message = type("M", (), {"content": c})()

    class _Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    text = kw["messages"][0]["content"]
                    if "boom" in text:
                        raise RuntimeError("api down")
                    word = "CORRECT" if "Model answer: yes" in text else "PARTIAL."
                    return type("R", (), {"choices": [_Msg(word)]})()

    lj._cache.clear()
    monkeypatch.setattr("openai.OpenAI", lambda **kw: _Client())
    monkeypatch.setattr(lj, "_sleep", lambda seconds: None)  # retries back off; keep the test instant
    out = lj.judge_scores([("q", "yes", "yes"), ("q", "a, b", "a"), ("q", "x", "boom")])
    assert out == [1.0, 0.5, None]


def test_qprop_parse_failure_penalty_hits_unterminated_output_not_abstention():
    """S2 multi-hop collapsed to endless never-closing list loops at the same 0.0
    reward as an honest gate rejection. Unterminated parse failures now cost
    parse_failure_penalty; a well-formed abstention and a gate rejection do not."""
    cands = [
        {"valid": False, "reject_stage": "parse",
         "raw_response": "<search>x</search> a, b, c, d, e, f, g"},
        {"valid": False, "reject_stage": "parse",
         "raw_response": '{"question":"","answer":"","evidence_ids":[]}'},
        {"valid": False, "reject_stage": "gate_A", "raw_response": '{"question":"Q?"}'},
    ]
    stub = _trainer_stub()
    stub.qprop_invalid_penalty = 0.0  # production value
    stub.qprop_parse_failure_penalty = -0.3
    questions_per_mem = [[]]
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp((3, 4)), cands, questions_per_mem, [[]], {}
    )
    assert float(vals[0, 3]) == pytest.approx(-0.3)
    assert cands[0]["proposer_reward_reason"] == "parse_failure_contract"
    assert float(vals[1, 3]) == pytest.approx(0.0)
    assert float(vals[2, 3]) == pytest.approx(0.0)


def test_multihop_no_search_penalty_targets_only_unsearched_invalid_candidates():
    """2026-09-30: ~60% of multi-hop search-proposer trajectories never searched and
    then abstained at the same 0.0 as a real attempt. With no_search_penalty set,
    an invalid multi-hop candidate that received no real <information> result is
    penalized; abstaining AFTER a real search, other qtypes, and the default 0.0
    are untouched. A model quoting the literal tag inside its thinking is not a search."""
    arch = "raw_session_multiturn_search"
    searched = ('<think>look</think><search>Doug guitar</search>\nuser\n<information>\n'
                '[{"id": "m3", "fact": "Doug bought a guitar"}]</information>\n'
                'assistant\n{"question":"","answer":"","evidence_ids":[]}')
    quoted = ('<think>no <information> block was returned, so abstain</think>'
              '{"question":"","answer":"","evidence_ids":[]}')

    def cands():
        return [
            {"valid": False, "qtype": "multi_hop", "generation_architecture": arch,
             "selection_stage": "abstained_no_valid_question", "raw_response": quoted},
            {"valid": False, "qtype": "multi_hop", "generation_architecture": arch,
             "selection_stage": "abstained_no_valid_question", "raw_response": searched},
            {"valid": False, "qtype": "single_hop", "generation_architecture": arch,
             "selection_stage": "abstained_no_valid_question", "raw_response": quoted},
        ]

    stub = _trainer_stub()
    stub.qprop_invalid_penalty = 0.0
    stub.qprop_parse_failure_penalty = -0.3
    stub.qprop_no_search_penalty = -0.3
    c = cands()
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(stub, _dp((3, 4)), c, [[]], [[]], {})
    assert float(vals[0, 3]) == pytest.approx(-0.3)
    assert c[0]["proposer_reward_reason"] == "multihop_no_search"
    assert float(vals[1, 3]) == pytest.approx(0.0)
    assert float(vals[2, 3]) == pytest.approx(0.0)
    assert metrics["qprop/multihop_no_search_count"] == 1

    stub.qprop_no_search_penalty = 0.0  # default: historical behaviour
    c = cands()
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(stub, _dp((3, 4)), c, [[]], [[]], {})
    assert float(vals[0, 3]) == pytest.approx(0.0)
    assert c[0]["proposer_reward_reason"] != "multihop_no_search"


def test_solver_training_metrics_are_split_by_qtype():
    """2026-09-26: per-qtype training-time solver F1/reward mirror the aggregates."""
    _, _, metrics = _solver_score(
        "<search>country</search><answer>Portugal</answer>", "Portugal",
        qtype="temporal", return_details=True,
    )
    assert metrics["memsp/solver_f1_temporal"] == pytest.approx(metrics["memsp/solver_f1_all"])
    assert metrics["memsp/solver_answer_reward_temporal"] == pytest.approx(
        metrics["memsp/solver_answer_reward_all"]
    )
    assert metrics["memsp/solver_policy_reward_temporal"] == pytest.approx(
        metrics["memsp/solver_policy_reward_mean"]
    )
    assert metrics["memsp/solver_n_temporal"] == 1.0


def test_qprop_reward_metrics_are_split_by_qtype():
    cands = [
        {"valid": True, "reject_stage": None, "qtype": "temporal"},
        {"valid": False, "reject_stage": "parse", "qtype": "single_hop"},
    ]
    vals, metrics = _qprop_reward(
        cands, per_cand_scores={0: [0.5]}, slotted_ks=[0], invalid_penalty=-1.0
    )
    assert metrics["qprop/reward_mean_temporal"] == pytest.approx(float(vals[0]))
    assert metrics["qprop/reward_mean_single_hop"] == pytest.approx(float(vals[1]))
    assert metrics["qprop/reward_mean_trainable_temporal"] == pytest.approx(float(vals[0]))
    assert metrics["qprop/n_temporal"] == 1.0


def test_literal_information_tag_before_a_real_search_still_counts_as_searched():
    """2026-10-02: a tag mentioned in prose BEFORE a real tool result used to swallow that
    result (match from the prose tag to the real closing tag, not JSON, skipped), so a real
    search scored as 'no search' and its returned ids were lost."""
    from quarl.memsp.scoring import extract_returned_information_ids
    from quarl.trainer.ppo.memsp_ray_trainer import accumulated_information_entries

    response = (
        "<think>I need a real <information> result after searching.</think>"
        "<search>Doug guitar</search>"
        '<information>{"result": [{"id": "m3", "fact": "Doug bought a guitar"}]}</information>'
        'Doug bought a guitar. {"question":"q","answer":"a","evidence_ids":["m3"]}'
    )
    assert extract_returned_information_ids(response) == {"m3"}
    assert [e["id"] for e in accumulated_information_entries(response)] == ["m3"]
    quoted_only = '<think>no <information> block was returned</think>{"question":""}'
    assert extract_returned_information_ids(quoted_only) == set()


def test_qprop_questions_citing_the_same_evidence_share_their_reward():
    cands = [
        {"valid": True, "reject_stage": None, "q": "What did Mia organize?", "qtype": "single_hop",
         "a": "A bake sale", "selected_evidence_ids": ["s5:1"]},
        {"valid": True, "reject_stage": None, "q": "What event did Mia put together?", "qtype": "single_hop",
         "a": "a bake sale.", "selected_evidence_ids": ["s5:1"]},
        {"valid": True, "reject_stage": None, "q": "What is Mia's job?", "qtype": "single_hop",
         "a": "nurse", "selected_evidence_ids": ["s2:3"]},
    ]
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 1}, {"_prop_k": 2}]]
    c = [[1, 1, 1]]
    acc = {(0, 0): [0.5], (0, 1): [0.5], (0, 2): [0.5]}
    stub = _trainer_stub(qprop_n=3)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(stub, _dp((3, 4)), cands, questions_per_mem, c, acc)
    assert float(vals[0, 3]) == pytest.approx(0.5) and float(vals[1, 3]) == pytest.approx(0.5)
    assert float(vals[2, 3]) == pytest.approx(1.0)
    assert "evidence_share:2" in cands[0]["proposer_reward_reason"]


def test_qprop_distinct_facts_from_one_turn_keep_their_own_reward():
    """2026-10-10: sharing is keyed by (cited turns, normalized gold): two different facts asked
    about one rich turn are two real questions, not a paraphrase."""
    cands = [
        {"valid": True, "reject_stage": None, "q": "What did Mia buy?", "qtype": "single_hop",
         "a": "a red bike", "selected_evidence_ids": ["s5:1"]},
        {"valid": True, "reject_stage": None, "q": "Where did Mia go after work?", "qtype": "single_hop",
         "a": "the pottery studio", "selected_evidence_ids": ["s5:1"]},
    ]
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 1}]]
    acc = {(0, 0): [0.5], (0, 1): [0.5]}
    stub = _trainer_stub(qprop_n=2)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(stub, _dp((2, 4)), cands, questions_per_mem, [[1, 1]], acc)
    assert float(vals[0, 3]) == pytest.approx(1.0) and float(vals[1, 3]) == pytest.approx(1.0)
    assert "evidence_share" not in cands[0]["proposer_reward_reason"]


def test_qprop_evidence_share_spans_the_whole_variable_size_exam():
    """2026-10-08: v20 exams hold more slots than the configured qprop_n. Paraphrases of one fact
    sitting in different qprop_n-sized blocks of the same exam must still share their reward."""
    other = {"valid": True, "reject_stage": None, "q": "What is Mia's job?", "qtype": "single_hop",
             "selected_evidence_ids": ["s2:3"]}
    cands = [dict(other, q=f"Other question {i}", selected_evidence_ids=[f"s2:{i}"]) for i in range(6)]
    cands[1] = {"valid": True, "reject_stage": None, "q": "What did Mia organize?", "qtype": "single_hop",
                "a": "a bake sale", "selected_evidence_ids": ["s5:1"]}
    cands[4] = {"valid": True, "reject_stage": None, "q": "What event did Mia put together?",
                "qtype": "single_hop", "a": "A bake sale", "selected_evidence_ids": ["s5:1"]}
    questions_per_mem = [[{"_prop_k": k} for k in range(6)]]
    c = [[1] * 6]
    acc = {(0, k): [0.5] for k in range(6)}
    stub = _trainer_stub(qprop_n=3)  # configured block size smaller than this exam
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp((6, 4)), cands, questions_per_mem, c, acc, group_size=6
    )
    assert float(vals[1, 3]) == pytest.approx(0.5) and float(vals[4, 3]) == pytest.approx(0.5)
    assert float(vals[0, 3]) == pytest.approx(1.0)
    assert "evidence_share:2" in cands[4]["proposer_reward_reason"]


def test_salvaged_multi_hop_question_earns_the_proposer_no_credit():
    """v30: a multi-hop slot whose question cites only the shown session is kept as single-hop
    data, but its proposer sample earns the invalid value, however easy or hard it was."""
    cands = [
        {"valid": True, "reject_stage": None, "q": "Where did Nia buy her bike?", "qtype": "single_hop",
         "slot_qtype": "multi_hop", "relabeled": True, "relabeled_from": "multi_hop",
         "proposer_credit": False, "selected_evidence_ids": ["s5:1"]},
        {"valid": True, "reject_stage": None, "q": "Who gave Nia the guitar?", "qtype": "multi_hop",
         "selected_evidence_ids": ["s5:2", "s2:1"]},
    ]
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 1}]]
    c = [[1, 1]]
    acc = {(0, 0): [0.5], (0, 1): [0.5]}
    stub = _trainer_stub(qprop_n=2, invalid_penalty=0.0)
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(stub, _dp((2, 4)), cands, questions_per_mem, c, acc)
    assert float(vals[0, 3]) == pytest.approx(0.0)
    assert cands[0]["proposer_reward_reason"] == "salvaged_as_single_hop_no_credit"
    assert cands[0]["proposer_trainable"] is True
    assert float(vals[1, 3]) == pytest.approx(1.0)  # a real multi-hop question at s=0.5 earns 4s(1-s)


def test_proposer_groups_follow_the_slot_kind_not_the_salvaged_question_kind():
    from quarl.trainer.ppo.memsp_ray_trainer import proposer_group_uids

    cands = [{"qtype": "single_hop", "slot_qtype": "multi_hop"}, {"qtype": "multi_hop"},
             {"qtype": "single_hop"}, {"qtype": "temporal"}]
    uids = proposer_group_uids(cands, 4, "exam")
    assert uids[0] == uids[1] == "exam::dialog0::multi_hop"
    assert uids[2] == "exam::dialog0::single_hop"
