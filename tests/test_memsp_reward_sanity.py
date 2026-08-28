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

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quarl.trainer.ppo.memsp_ray_trainer import (
    _answer_tokens_in_observations,
    _has_near_duplicate_query,
    _useful_search_calls,
    _wasted_search_calls,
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
    grounded_credit=0.3, delta_f1=False,
    coverage_gap_enable=False, coverage_gap_reward=0.5,
    search_efficiency_penalty=0.0, answer_reward_metric="token_f1",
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
        writer_type_balanced_reward=True,
        writer_delta_f1=delta_f1,
        solver_search_efficiency_penalty=search_efficiency_penalty,
        answer_reward_metric=answer_reward_metric,
        dense_entry_max_tokens=512,
        qprop_invalid_penalty=invalid_penalty,
        qprop_reward_type=reward_type,
        qprop_coverage_gap_enable=coverage_gap_enable,
        qprop_coverage_gap_reward=coverage_gap_reward,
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
    baseline_answers=None, baseline_judge_passes=None, baseline_n_tokens=0,
    delta_f1=False, baseline_same_memory=False,
    answer_reward_metric="token_f1",
    exact_duplicate_penalty=0.0, near_duplicate_attempt_penalty=0.0,
    near_duplicate_attempt_penalty_cap=0.1,
    quality_penalty_cap=0.1,
    semantic_warning_penalty=0.0,
):
    """One writer (i=0) with len(solver_answers) questions, each answered by
    exactly one solver rollout. Returns the writer's scalar reward.

    baseline_answers (optional, same length as solver_answers): the solver's
    answers against the PRE-write memory, for exercising writer_delta_f1.
    """
    stub = _trainer_stub(
        grounded_credit=grounded_credit,
        delta_f1=delta_f1,
        answer_reward_metric=answer_reward_metric,
    )
    stub.writer_exact_duplicate_penalty = exact_duplicate_penalty
    stub.writer_near_duplicate_attempt_penalty = near_duplicate_attempt_penalty
    stub.writer_near_duplicate_attempt_penalty_cap = near_duplicate_attempt_penalty_cap
    stub.writer_quality_penalty_cap = quality_penalty_cap
    stub.writer_semantic_warning_penalty = semantic_warning_penalty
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
    baseline_gen, writer_group_index = None, None
    if baseline_answers is not None:
        baseline_gen = _dp(
            (n_q, 4),
            non_tensor_batch={
                "extra_info": np.array(
                    [{"answer": g, "qtype": "single_hop", "writer_idx": 0, "q_idx": j}
                     for j, g in enumerate(gold_answers)],
                    dtype=object,
                )
            },
        )
        # batch_decode is called twice (post-write solver_batch, then this
        # baseline) against the SAME stub tokenizer -- swap the canned text
        # in between via a tiny wrapper that serves each call's own list.
        texts_by_call = iter([solver_answers, baseline_answers])
        stub.tokenizer = SimpleNamespace(
            batch_decode=lambda ids, skip_special_tokens=True, _it=texts_by_call: next(_it),
            encode=lambda text, add_special_tokens=False: text.split(),
        )
        writer_group_index = [0]  # one writer candidate (i=0) -> baseline group 0
    baseline_records = (
        [{
            "n_tokens": baseline_n_tokens,
            "budget": rec.get("budget", 512),
            "memory_text": (
                rec.get("memory_text") if baseline_same_memory
                else "__different_baseline_memory__"
            ),
        }]
        if baseline_answers is not None else None
    )
    baseline_c = (
        [list(baseline_judge_passes or [0] * n_q)]
        if baseline_answers is not None else None
    )
    writer_rewards, _, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [rec], c, questions_per_mem,
        baseline_gen=baseline_gen, writer_group_index=writer_group_index,
        baseline_c=baseline_c, baseline_records=baseline_records,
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


def test_writer_reward_penalizes_duplicate_growth_and_failed_redundant_updates():
    reward, metrics = _writer_reward(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "Paris"}, {"fact": "Paris"}],
            "overflow": False,
            "near_duplicate_skips": [{"id": "m1"}, {"id": "m2"}],
            "semantic_update_warnings": [{"id": "m3"}],
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        grounded_credit=0.0,
        exact_duplicate_penalty=0.1,
        near_duplicate_attempt_penalty=0.05,
        semantic_warning_penalty=0.05,
    )
    # The three handcrafted terms total 0.25 before capping, but one response
    # can never lose more than 0.1 to these mechanical quality heuristics.
    assert reward == pytest.approx(0.9)
    assert metrics["memsp/writer_quality_penalty_mean"] == pytest.approx(0.1)
    assert metrics["memsp/writer_quality_penalty_uncapped_mean"] == pytest.approx(0.25)
    assert metrics["memsp/writer_quality_penalty_cap_hit_rate"] == pytest.approx(1.0)


def test_writer_near_duplicate_attempt_penalty_is_response_capped():
    reward, _ = _writer_reward(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "Paris"}],
            "overflow": False,
            "near_duplicate_skips": [{"id": f"m{i}"} for i in range(90)],
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        grounded_credit=0.0,
        near_duplicate_attempt_penalty=0.05,
        near_duplicate_attempt_penalty_cap=0.1,
    )
    assert reward == pytest.approx(0.9)


def test_writer_exact_duplicate_penalty_is_response_capped():
    reward, _ = _writer_reward(
        mem_records=[{
            "n_tokens": 0,
            "budget": 512,
            "entries": [{"fact": "Paris"}] * 15,
            "overflow": False,
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        grounded_credit=0.0,
        exact_duplicate_penalty=0.1,
        quality_penalty_cap=0.1,
    )
    assert reward == pytest.approx(0.9)


def test_writer_resource_charges_are_action_relative_even_without_delta_f1():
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
        delta_f1=False,
        exact_duplicate_penalty=0.1,
        quality_penalty_cap=0.1,
    )
    # Content stays raw post-write F1 (=1), while the independent resource
    # terms charge only +50/500 tokens and +1 duplicate caused by this action.
    assert reward == pytest.approx(1.0 - 0.05 * (50 / 500) - 0.1)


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


def test_delta_f1_disabled_by_default_matches_raw_f1_even_with_baseline_data():
    """writer_delta_f1=False (the explicit rollback) ignores baseline
    data and reproduce today's raw-F1 behavior exactly -- this is the
    disable/rollback path: flipping the flag off must be a true no-op."""
    without_baseline, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
    )
    with_baseline_but_disabled, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],  # perfect baseline too
        delta_f1=False,
    )
    assert with_baseline_but_disabled == pytest.approx(without_baseline, abs=1e-6)


def test_delta_f1_zeroes_credit_for_facts_the_pre_write_memory_already_answered():
    """The core case this mechanism exists for: a retention question the OLD
    memory could already answer must not inflate the reward for THIS write,
    even though post-write F1 is also perfect."""
    reward, metrics = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],  # pre-write already correct
        grounded_credit=0.0, delta_f1=True,
    )
    # post F1=1.0, pre F1=1.0 -> delta=0.0 -> content reward ~0 (minus tiny size_pen)
    assert reward == pytest.approx(-0.05 * 50 / 512, abs=1e-6)
    assert metrics["memsp/writer_reward_baseline_f1_component_mean"] == pytest.approx(1.0, abs=1e-6)


def test_delta_f1_credits_genuinely_new_content_the_baseline_could_not_answer():
    """A fact the pre-write memory had no way to answer, now answered
    correctly post-write, should score close to raw F1 (delta ~= post - 0)."""
    reward, metrics = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>Paris</answer>"], gold_answers=["Paris"],
        baseline_answers=["<search>q</search><answer>I don't know</answer>"],  # pre-write: no info
        grounded_credit=0.0, delta_f1=True,
    )
    size_pen = 0.05 * 50 / 512
    assert reward == pytest.approx(1.0 - size_pen, abs=1e-6)
    assert metrics["memsp/writer_reward_baseline_f1_component_mean"] == pytest.approx(0.0, abs=1e-6)


def test_delta_f1_can_go_negative_when_write_makes_retrieval_worse():
    """A write that displaces/dilutes previously-retrievable content (the
    documented over-consolidation failure mode) should show up as negative
    delta -- raw F1 alone can't distinguish this from 'just mediocre'."""
    reward, _ = _writer_reward(
        mem_records=[{"n_tokens": 50, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}],
        solver_answers=["<search>q</search><answer>wrong</answer>"], gold_answers=["Paris"],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],  # pre-write: was correct
        grounded_credit=0.0, delta_f1=True,
    )
    size_pen = 0.05 * 50 / 512
    # post F1=0, pre F1=1 -> delta=-1.0
    assert reward == pytest.approx(-1.0 - size_pen, abs=1e-6)


def test_causal_noop_memory_has_exact_zero_despite_independent_sample_noise():
    reward, metrics = _writer_reward(
        mem_records=[{
            "n_tokens": 50, "budget": 512, "entries": [{"fact": "Paris"}],
            "memory_text": "- Paris", "overflow": False,
        }],
        # Deliberately disagreeing stochastic samples. Identical environment
        # state means neither difference belongs to the writer action.
        solver_answers=["<search>q</search><answer>wrong</answer>"],
        gold_answers=["Paris"],
        judge_passes=[0],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],
        baseline_judge_passes=[1],
        baseline_n_tokens=50,
        grounded_credit=0.3,
        delta_f1=True,
        baseline_same_memory=True,
    )
    assert reward == pytest.approx(0.0, abs=1e-6)
    assert metrics["memsp/writer_reward_f1_component_mean"] == pytest.approx(0.0)
    assert metrics["memsp/writer_reward_grounded_component_mean"] == pytest.approx(0.0)


def test_causal_writer_reward_does_not_charge_inherited_memory_size():
    reward, _ = _writer_reward(
        mem_records=[{
            "n_tokens": 500, "budget": 1000, "entries": [{"fact": "old"}],
            "overflow": False,
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],
        baseline_n_tokens=500,
        grounded_credit=0.0,
        delta_f1=True,
    )
    assert reward == pytest.approx(0.0, abs=1e-6)


def test_causal_writer_reward_subtracts_inherited_grounded_support():
    reward, metrics = _writer_reward(
        mem_records=[{
            "n_tokens": 100, "budget": 1000, "entries": [{"fact": "old"}],
            "overflow": False,
        }],
        solver_answers=["<search>q</search><answer>Paris</answer>"],
        gold_answers=["Paris"],
        judge_passes=[1],
        baseline_answers=["<search>q</search><answer>Paris</answer>"],
        baseline_judge_passes=[1],
        baseline_n_tokens=100,
        grounded_credit=0.3,
        delta_f1=True,
    )
    assert reward == pytest.approx(0.0, abs=1e-6)
    assert metrics["memsp/writer_reward_grounded_component_mean"] == pytest.approx(0.0)


# --------------------------------------------------------------- solver reward

def test_solver_no_search_call_scores_zero_even_with_correct_looking_answer():
    """A solver that never issued a <search> call has, by the environment's
    own rule, no grounded evidence -- must be zero regardless of answer text."""
    score = _solver_score("<answer>Paris</answer>", gold="Paris")
    assert score == 0.0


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

def _qprop_reward(cands, per_cand_scores, slotted_ks, reward_type="intermediate_difficulty"):
    """cands: list of candidate dicts (valid/reject_stage). per_cand_scores:
    {k: [solver F1 scores]} for scored (judge-passing) candidates. slotted_ks:
    set of k's that got a live solver slot at all (valid ones not in here are
    the 'never reached a slot' case)."""
    stub = _trainer_stub(reward_type=reward_type)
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
    cands = [
        {"valid": False, "reject_stage": "parse"},
        {"valid": False, "reject_stage": "gate_A"},
        {"valid": False, "reject_stage": "gate_D"},
    ]
    rewards, _ = _qprop_reward(cands, {}, slotted_ks=[])
    assert rewards == [-1.0, -1.0, -1.0]
    assert all(cand["proposer_reward"] == -1.0 for cand in cands)
    assert all(cand["proposer_reward_components"]["trainable"] for cand in cands)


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
                None if passed is True else "gate_B_verification_inconclusive"
            ),
            "verification_inconclusive": passed is None,
            "gate_a_source": "solver_verification",
            "gate_mh_source": "solver_verification",
            "gate_b_source": "solver_verification",
            "gate_c_source": "solver_verification",
            "gates": {
                "A_grounding": {
                    "passed": passed,
                    "candidate_verdict": verdict,
                    "verification_mode": (
                        "candidate_hidden_quality_plus_direct_support"
                    ),
                },
                "MH_necessity": {"passed": passed},
                "B_uniqueness": {
                    "passed": passed,
                    "candidate_verdict": verdict,
                    "verification_mode": (
                        "candidate_hidden_quality_plus_direct_support"
                    ),
                },
                "C_memory_necessity": {"passed": passed},
            },
        }

    _, metrics = _qprop_reward(
        [candidate(None, "inconclusive"), candidate(True, "correct")],
        {},
        slotted_ks=[],
    )
    for gate in ("a", "mh", "b", "c"):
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


def test_solver_prompt_exposes_only_interface_not_reward_formula():
    stub = _trainer_stub(
        mu=0.01, invalid_penalty=-1.0, reward_type="one_minus_acc",
        grounded_credit=0.3, delta_f1=True, search_efficiency_penalty=0.05,
    )
    writer = MemSPRayTrainer._writer_reward_contract(stub)
    solver = MemSPRayTrainer._solver_reward_contract(stub, True)
    proposer = MemSPRayTrainer._qproposer_reward_contract(stub)
    assert "0.7 * (post-write minus pre-write solver token-F1)" in writer
    assert "0.01 * (post-write minus pre-write memory tokens)" in writer
    assert "retrieval encoder's hard limit of 512 tokens" in writer
    assert "every raw evidence span selected for the question" in writer
    assert "Merely attaching source IDs to a vague fact does not pass" in writer
    assert "Interface contract" in solver
    assert "one non-empty final answer inside <answer>" in solver
    assert "EXACT TRAINING REWARD" not in solver
    assert "0.05 * wasted search calls" not in solver
    assert "reward = 1 - s" in proposer
    assert "never repaired, canonicalized, or replaced" in proposer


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


def test_solver_branch_filter_solvable_handles_empty_accumulator():
    extra = _solver_extra([(0, 0, 1), (0, 0, 1)])
    assert _FilterOnly("solvable").select(extra, {}) == []
    assert _FilterOnly("solvable").select(extra, None) == []
