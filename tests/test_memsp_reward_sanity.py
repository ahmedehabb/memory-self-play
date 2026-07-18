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


def _trainer_stub(mu=0.05, invalid_penalty=-1.0, reward_type="intermediate_difficulty"):
    """A bare object carrying only the attributes the two reward functions
    actually read from `self` -- bypasses MemSPRayTrainer.__init__ (Ray/FSDP)
    entirely while calling the REAL unbound methods below."""
    stub = SimpleNamespace(
        mu=mu,
        memory_budget=512,
        qprop_invalid_penalty=invalid_penalty,
        qprop_reward_type=reward_type,
        stage=4,
    )
    # both reward functions call self._place_last_token(...) internally --
    # bind the real implementation onto the stub instance.
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    return stub


def _writer_reward(mem_records, solver_answers, gold_answers, budget=None, n_tokens=None):
    """One writer (i=0) with len(solver_answers) questions, each answered by
    exactly one solver rollout. Returns the writer's scalar reward."""
    stub = _trainer_stub()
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
    c = [[1] * n_q]
    questions_per_mem = [[{"kind": "new"} for _ in range(n_q)]]
    writer_rewards, _, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [rec], c, questions_per_mem
    )
    # reward is placed at the last real response token (index 3 here)
    return float(writer_rewards[0, 3]), metrics


def _solver_score(response_text, gold, qtype="single_hop"):
    stub = _trainer_stub()
    stub.tokenizer = _StubTokenizer([response_text])
    solver_batch = _dp(
        (1, 4),
        non_tensor_batch={
            "extra_info": np.array(
                [{"answer": gold, "qtype": qtype, "writer_idx": 0, "q_idx": 0}], dtype=object
            )
        },
    )
    writer_batch = _dp((1, 4))
    rec = {"n_tokens": 10, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}
    c = [[1]]
    questions_per_mem = [[{"kind": "new"}]]
    _, solver_rewards, _, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_batch, [rec], c, questions_per_mem
    )
    return float(solver_rewards[0, 3])


# --------------------------------------------------------------- writer reward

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
    )
    assert reward < 0.1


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


def test_solver_temporal_date_format_equivalence():
    score = _solver_score(
        "<search>q</search><answer>20 July 2022</answer>", gold="2022-07-20", qtype="temporal"
    )
    assert score == pytest.approx(1.0)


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


def test_qprop_valid_but_unsupported_gets_literal_zero_not_a_penalty():
    cands = [{"valid": True, "reject_stage": None}]
    rewards, _ = _qprop_reward(cands, per_cand_scores={0: []}, slotted_ks=[0])
    # slotted, judge never passed (c=0 for this q) -> unused_valid path, k in
    # `slotted` -> literal 0.0, not a negative constant
    assert rewards[0] == 0.0


def test_qprop_no_actionability_floor_easy_and_unsupported_both_near_zero():
    """Without the removed bonus, a trivially-easy-but-supported question
    (s=1.0) and an unsupported one should both land at/near 0 -- neither
    tested the solver's boundary, so they shouldn't be reward-separated by
    an arbitrary floor."""
    cands = [
        {"valid": True, "reject_stage": None},  # k=0: supported, s=1.0 (trivial)
        {"valid": True, "reject_stage": None},  # k=1: unsupported
    ]
    # k=0 is scored (judge passed, c=1); k=1 is unsupported (never in acc-with-pass)
    stub = _trainer_stub()
    questions_per_mem = [[{"_prop_k": 0}, {"_prop_k": 1}]]
    c = [[1, 0]]
    acc = {(0, 0): [1.0], (0, 1): [0.0]}
    prop_gen = _dp((2, 4))
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        stub, prop_gen, cands, questions_per_mem, c, acc
    )
    assert float(vals[0, 3]) == pytest.approx(0.0, abs=1e-6)
    assert float(vals[1, 3]) == pytest.approx(0.0, abs=1e-6)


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
