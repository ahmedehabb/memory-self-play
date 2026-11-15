"""Split self-judge votes make an exam question ungradable (2026-11-02, ledger 410-411)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from quarl.memsp.judge_ungradable import (
    JudgeSplitStats,
    drop_ungradable_exam_questions,
    drop_ungradable_solver_rows,
    gradable_question_indices,
    mark_ungradable_candidates,
    require_split_config,
    ungradable_question_indices,
    votes_disagree,
)
from quarl.memsp.multisession import (
    question_delta_probe_plan,
    question_touches,
    writer_action_question_delta_rewards,
    writer_action_terminal_rewards,
)


# ---------------------------------------------------------------- per-answer / per-question flags

def test_an_answer_is_ungradable_only_when_its_votes_disagree():
    assert votes_disagree([1.0, 0.0])
    assert votes_disagree([0.5, 1.0])            # PARTIAL vs CORRECT is a disagreement too
    assert not votes_disagree([1.0, 1.0])
    assert not votes_disagree([0.0, 0.0, 0.0])
    assert not votes_disagree([1.0])             # one parsed vote cannot disagree
    assert not votes_disagree(None) and not votes_disagree([])


def test_one_ungradable_answer_in_any_branch_makes_the_question_ungradable():
    extras = [
        {"writer_idx": 0, "q_idx": 0, "solver_judge_ungradable": False},
        {"writer_idx": 1, "q_idx": 0, "solver_judge_ungradable": True},    # branch 1 split
        {"writer_idx": 0, "q_idx": 1, "solver_judge_ungradable": False},
        {"writer_idx": 1, "q_idx": 1, "solver_judge_ungradable": False},
        {"writer_idx": 0, "q_idx": 2},                                     # no verdict sampled
    ]
    assert ungradable_question_indices(extras) == {0}


def test_split_needs_two_votes_and_the_self_judge():
    require_split_config(False, 1, "token_f1")      # off: nothing to check
    require_split_config(True, 2, "self_judge")
    with pytest.raises(ValueError, match="self_judge_votes >= 2"):
        require_split_config(True, 1, "self_judge")
    with pytest.raises(ValueError, match="answer_reward_metric=self_judge"):
        require_split_config(True, 2, "llm_judge")


def test_precompute_attaches_votes_and_flags_beside_the_scores():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
    from test_memsp_reward_sanity import _dp

    responses = ["<answer>a</answer>", "<answer>b</answer>", "no answer tag", "<answer>a</answer>"]
    extras = np.array([
        {"question": "q?", "answer": "gold", "writer_idx": 0, "q_idx": 0},
        {"question": "q?", "answer": "gold", "writer_idx": 0, "q_idx": 0},
        {"question": "q?", "answer": "gold", "writer_idx": 0, "q_idx": 1},
        {"question": "q?", "answer": "gold", "writer_idx": 1, "q_idx": 0},
    ], dtype=object)
    votes = {"a": [1.0, 1.0], "b": [1.0, 0.0]}

    def fake_judge(items):
        stub._last_self_judge_votes = {item: votes[item[2]] for item in items}
        return [float(np.mean(votes[item[2]])) for item in items]

    stub = SimpleNamespace(
        answer_reward_metric="self_judge",
        tokenizer=SimpleNamespace(batch_decode=lambda ids, skip_special_tokens=True: responses),
        _self_judge_scores=fake_judge,
    )
    batch = _dp((4, 3), non_tensor_batch={"extra_info": extras})
    scores, failures = MemSPRayTrainer._precompute_solver_answer_judges(stub, batch)
    assert scores == [1.0, 0.5, None, 1.0] and failures == 0     # scores unchanged: no sentinel
    assert [e["solver_judge_ungradable"] for e in extras] == [False, True, False, False]
    assert [e["solver_judge_votes"] for e in extras] == [[1.0, 1.0], [1.0, 0.0], None, [1.0, 1.0]]
    assert ungradable_question_indices(extras) == {0}


# ---------------------------------------------------------------- proposer

def test_ungradable_candidate_becomes_a_gate_rejection():
    cands = [{"valid": True, "q": "q0", "a": "a"}, {"valid": True, "q": "q1", "a": "b"}]
    questions = [{"_prop_k": 1, "qtype": "single_hop"}, {"_prop_k": 0, "qtype": "temporal"}]
    assert mark_ungradable_candidates(cands, questions, {0}) == [1]
    assert cands[1]["valid"] is False and cands[1]["reject_stage"] == "judge_ungradable"
    assert cands[1]["judge_ungradable"] and cands[1]["gate_valid_before_judge"]
    assert questions[0]["judge_ungradable"] and "judge_ungradable" not in questions[1]
    assert cands[0]["valid"] is True


def test_proposer_reward_of_an_ungradable_question_is_the_gate_rejection_value():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
    from test_memsp_reward_sanity import _dp, _trainer_stub

    def base():
        return [
            {"valid": True, "reject_stage": None, "qtype": "single_hop", "q": "Where?", "a": "Rome"},
            {"valid": True, "reject_stage": None, "qtype": "single_hop", "q": "Why?", "a": "a long essay " * 10},
            {"valid": False, "reject_stage": "gate_V", "qtype": "single_hop", "q": "Who?", "a": "x"},
        ]

    questions = [{"_prop_k": 0, "qtype": "single_hop"}, {"_prop_k": 1, "qtype": "single_hop"}]
    # the judge split on question 1: s = .5 -> 4s(1-s) = 1.0 without the split
    acc = {(0, 0): [1.0, 0.0], (0, 1): [1.0, 0.0]}
    cands = base()
    vals, _ = MemSPRayTrainer._compute_qproposer_rewards(
        _trainer_stub(invalid_penalty=-0.25), _dp((3, 4)), cands, [questions], [[1, 1]], acc,
    )
    assert float(vals[1, 3]) == pytest.approx(1.0)

    cands = base()
    mark_ungradable_candidates(cands, [dict(q) for q in questions], {1})
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        _trainer_stub(invalid_penalty=-0.25), _dp((3, 4)), cands, [questions], [[1, 1]], acc,
    )
    assert float(vals[1, 3]) == pytest.approx(-0.25) == pytest.approx(float(vals[2, 3]))  # same as gate_V
    assert cands[1]["proposer_trainable"] is True and cands[2]["proposer_trainable"] is True
    assert cands[1]["proposer_reward_reason"] == "judge_ungradable"
    assert cands[1]["solver_success_rate"] is None
    assert float(vals[0, 3]) == pytest.approx(1.0)                 # the gradable question is unchanged
    assert metrics["qprop/funnel/reject_judge_ungradable_count"] == 1.0
    assert metrics["qprop/reject_judge_ungradable_rate"] == pytest.approx(1 / 3)
    assert metrics["qprop/judge_ungradable_count"] == 1


# ---------------------------------------------------------------- solver

def test_solver_rows_of_an_ungradable_question_take_no_update_in_any_branch():
    extras = [{"writer_idx": w, "q_idx": q} for w in range(2) for q in range(3) for _ in range(2)]
    rows = list(range(len(extras)))
    kept = drop_ungradable_solver_rows(rows, extras, {1})
    assert all(extras[k]["q_idx"] != 1 for k in kept)
    assert len(kept) == len(rows) - 4                              # 2 branches x 2 samples
    assert drop_ungradable_solver_rows(rows, extras, set()) == rows
    # an earlier filter's choice is kept (only removal)
    assert drop_ungradable_solver_rows([0, 2, 3], extras, {1}) == [0]


# ---------------------------------------------------------------- writer

def _q(session, hi=1):
    return {"qtype": "single_hop", "evidence_ids": [f"s{session}:1"], "first_evidence_session_index": session,
            "last_evidence_session_index": session, "evaluation_session_index": hi, "terminal_session_index": hi}


RECORDS = [[{"entries": [], "contract_valid": True} for _ in range(2)] for _ in range(2)]


def _question_delta(questions, scores):
    touches = question_touches(questions, RECORDS, ["s0", "s1"], [])
    assert question_delta_probe_plan(questions, touches, 0) == {}    # every value is the exam's own
    rewards, _, _ = writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=scores, probe_values={}, touches=touches,
        action_session_indices=[0, 1], records_by_action=RECORDS, size_penalty_coefficient=0.0,
        invalid_penalty=-1.0, transaction_rejected_penalty=-1.0,
    )
    return rewards


def _terminal(questions, scores):
    rewards, _, _ = writer_action_terminal_rewards(
        questions=questions, terminal_scores_by_branch=scores, action_session_indices=[0, 1],
        records_by_action=RECORDS, size_penalty_coefficient=0.0, invalid_penalty=-1.0,
        transaction_rejected_penalty=-1.0,
    )
    return rewards


@pytest.mark.parametrize("credit", [_question_delta, _terminal])
def test_an_ungradable_question_contributes_to_no_writer_credit(credit):
    # q0 (session 0) is gradable; q1 (session 1) is ungradable, its scores are judge noise
    questions = [_q(0), _q(1)]
    noisy_a = [[0.9, 0.5], [0.2, 0.5]]
    noisy_b = [[0.9, 0.0], [0.2, 1.0]]
    assert credit(questions, noisy_a) != credit(questions, noisy_b)     # unfiltered, the noise moves credit
    kept_a = drop_ungradable_exam_questions(questions, noisy_a, {1})
    kept_b = drop_ungradable_exam_questions(questions, noisy_b, {1})
    assert kept_a[0] == [questions[0]] and kept_a[1] == [[0.9], [0.2]]
    assert credit(*kept_a) == credit(*kept_b) == credit([_q(0)], [[0.9], [0.2]])
    assert gradable_question_indices(3, {1}) == [0, 2]


# ---------------------------------------------------------------- metrics

def test_split_stats_pool_answers_questions_and_gold_length_by_kind():
    state = JudgeSplitStats()
    questions = [
        {"qtype": "single_hop", "a": "Rome"},
        {"qtype": "single_hop", "a": "a long answer of seven words here"},
        {"qtype": "temporal", "a": "May 2023"},
    ]
    extras = [
        {"q_idx": 0, "solver_judge_votes": [1.0, 1.0], "solver_judge_ungradable": False},
        {"q_idx": 1, "solver_judge_votes": [1.0, 0.0], "solver_judge_ungradable": True},
        {"q_idx": 1, "solver_judge_votes": [0.0, 0.0], "solver_judge_ungradable": False},
        {"q_idx": 2, "solver_judge_votes": [0.0, 0.0], "solver_judge_ungradable": False},
        {"q_idx": 2, "solver_judge_votes": None},                 # no answer: not judged
    ]
    state.add_exam(questions, extras, {1})
    other = JudgeSplitStats()
    other.add_exam([{"qtype": "single_hop", "a": "x y z"}], [], set())
    state.merge(other)
    m = state.metrics()
    assert m["memsp/judge_split/judged_answer_count"] == 4
    assert m["memsp/judge_split/answer_ungradable_share"] == pytest.approx(0.25)
    assert m["memsp/judge_split/answer_ungradable_share_single_hop"] == pytest.approx(1 / 3)
    assert m["memsp/judge_split/answer_ungradable_share_temporal"] == 0.0
    assert m["memsp/judge_split/question_ungradable_share"] == pytest.approx(1 / 3)
    assert m["memsp/judge_split/question_ungradable_share_single_hop"] == pytest.approx(0.5)
    assert m["memsp/judge_split/accepted_gold_words_median_single_hop"] == 3.0   # 1, 3, 7 words
    assert m["memsp/judge_split/accepted_gold_words_median_temporal"] == 2.0


def test_split_metrics_land_in_a_diag_section():
    from quarl.memsp.metric_names import dashboard_name

    assert dashboard_name("memsp/judge_split/question_ungradable_share_single_hop") == (
        "judge_diag/split/question_ungradable_share_single_hop"
    )


# 2026-11-06 (ledger 432-433): rule "majority"
def _ex(q, split, votes=(1.0, 0.0)):
    return {"q_idx": q, "solver_judge_votes": list(votes) if split else [1.0, 1.0], "solver_judge_ungradable": split}


def test_majority_rule_keeps_question_with_one_split_answer():
    from quarl.memsp.judge_ungradable import ungradable_question_indices
    extras = [_ex(0, True)] + [_ex(0, False)] * 11 + [_ex(1, True)] * 7 + [_ex(1, False)] * 5
    assert ungradable_question_indices(extras, "any") == {0, 1}
    assert ungradable_question_indices(extras, "majority") == {1}


def test_majority_rule_half_split_is_still_gradable_and_all_split_is_not():
    from quarl.memsp.judge_ungradable import ungradable_question_indices
    extras = [_ex(0, True)] * 2 + [_ex(0, False)] * 2 + [_ex(1, True)]
    assert ungradable_question_indices(extras, "majority") == {1}


def test_split_answer_rows_are_dropped_from_updates():
    from quarl.memsp.judge_ungradable import drop_split_answer_rows
    extras = [_ex(0, False), _ex(0, True), _ex(0, False)]
    assert drop_split_answer_rows([0, 1, 2], extras) == [0, 2]


def test_unknown_rule_is_refused():
    import pytest
    from quarl.memsp.judge_ungradable import ungradable_question_indices
    with pytest.raises(ValueError):
        ungradable_question_indices([], "some")


def test_trainer_wires_majority_rule():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'mcfg.get("self_judge_ungradable_rule", "majority")' in src
    assert "drop_split_answer_rows(passing" in src
    assert "key in group_has_unsplit" in src
