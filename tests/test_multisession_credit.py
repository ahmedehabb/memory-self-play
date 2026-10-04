import pytest

from quarl.memsp.multisession import (
    annotate_terminal_question,
    causal_question_indices,
    exam_session_indices,
    terminal_question_interval,
    type_balanced_terminal_content,
    writer_action_terminal_rewards,
)


SESSIONS = ["s0", "s1", "s2", "s3"]


def _record(**overrides):
    record = {
        "n_tokens": 110,
        "pre_memory_n_tokens": 100,
        "budget": 1000,
        "contract_valid": True,
        "envelope_valid": True,
        "valid_op_frac": 1.0,
        "transaction_rejected": False,
    }
    record.update(overrides)
    return record


def test_terminal_question_interval_requires_real_provenance():
    question = {"evidence_ids": ["s0:2", "s2:4"]}
    assert terminal_question_interval(question, SESSIONS) == (0, 2)
    with pytest.raises(ValueError, match="unknown evidence"):
        terminal_question_interval(
            {"evidence_ids": ["missing:1"]}, SESSIONS
        )


def test_exam_schedule_has_varying_delay_and_always_terminal():
    assert exam_session_indices(2, intermediate_exams=1, seed=3) == [1]
    indices = exam_session_indices(8, intermediate_exams=2, seed=3)
    assert len(indices) == 3
    assert indices[-1] == 7
    assert len(set(indices)) == len(indices)
    assert all(index >= 1 for index in indices)


def test_intermediate_exam_never_credits_later_writer_actions():
    question = annotate_terminal_question({
        "q": "Where did Maya live then?", "a": "Paris",
        "qtype": "single_hop", "evidence_ids": ["s0:1"],
    }, SESSIONS[:2])
    assert question["evaluation_session_index"] == 1
    assert [causal_question_indices([question], i) for i in range(4)] == [
        [0], [0], [], []
    ]


def test_latest_state_question_does_not_credit_earlier_states():
    # Paris at s0, a plan at s1, and the final move to Rome at s2. A terminal
    # latest-state question cites only the actual move, so s0/s1 receive no
    # reward from it.
    question = annotate_terminal_question({
        "q": "Where does Maya live now?",
        "a": "Rome",
        "qtype": "single_hop",
        "evidence_ids": ["s2:3"],
    }, SESSIONS)
    assert causal_question_indices([question], 0) == []
    assert causal_question_indices([question], 1) == []
    assert causal_question_indices([question], 2) == [0]


def test_historical_update_question_credits_source_and_preservation_actions():
    question = annotate_terminal_question({
        "q": "Where did Maya live before moving to Rome?",
        "a": "Paris",
        "qtype": "multi_hop",
        "evidence_ids": ["s0:1", "s2:3"],
    }, SESSIONS)
    # The first source action and every later action can affect whether the
    # complete history survives. Nothing before s0 exists in this example.
    assert [causal_question_indices([question], i) for i in range(4)] == [
        [0], [0], [0], [0]
    ]


def test_terminal_content_is_balanced_by_question_type_not_question_count():
    questions = [
        annotate_terminal_question({
            "q": "old one", "a": "a", "qtype": "single_hop",
            "evidence_ids": ["s0:1"],
        }, SESSIONS),
        annotate_terminal_question({
            "q": "old two", "a": "b", "qtype": "single_hop",
            "evidence_ids": ["s0:2"],
        }, SESSIONS),
        annotate_terminal_question({
            "q": "when", "a": "date", "qtype": "temporal",
            "evidence_ids": ["s1:1"],
        }, SESSIONS),
    ]
    # single-hop mean=.5, temporal mean=1 => type-balanced result=.75.
    assert type_balanced_terminal_content(questions, [1.0, 0.0, 1.0], 1) == .75


def test_writer_terminal_reward_masks_pre_evidence_actions_and_keeps_cost_local():
    questions = [annotate_terminal_question({
        "q": "Where does Maya live now?", "a": "Rome",
        "qtype": "single_hop", "evidence_ids": ["s2:1"],
    }, SESSIONS)]
    rewards, trainable, components = writer_action_terminal_rewards(
        questions=questions,
        terminal_scores_by_branch=[[1.0], [0.0]],
        action_session_indices=[0, 1, 2, 3],
        records_by_action=[
            [_record(), _record()],
            [_record(), _record()],
            [_record(), _record()],
            [_record(n_tokens=140), _record(n_tokens=140)],
        ],
        size_penalty_coefficient=.1,
        invalid_penalty=-1.0,
        transaction_rejected_penalty=-1.0,
    )
    assert trainable[:2] == [[False, False], [False, False]]
    assert rewards[:2] == [[0.0, 0.0], [0.0, 0.0]]
    assert rewards[2][0] == pytest.approx(.999)
    assert rewards[2][1] == pytest.approx(-.001)
    # The later action pays its own larger growth cost, not action s2's cost.
    assert rewards[3][0] == pytest.approx(.996)
    assert components[3][0]["charged_memory_token_change"] == 40


def test_invalid_and_rejected_writer_actions_override_terminal_success():
    questions = [annotate_terminal_question({
        "q": "What happened?", "a": "x", "qtype": "single_hop",
        "evidence_ids": ["s0:1"],
    }, SESSIONS)]
    rewards, trainable, components = writer_action_terminal_rewards(
        questions=questions,
        terminal_scores_by_branch=[[1.0], [1.0]],
        action_session_indices=[0],
        records_by_action=[[
            _record(contract_valid=False, envelope_valid=False),
            _record(transaction_rejected=True),
        ]],
        size_penalty_coefficient=.1,
        invalid_penalty=-1.0,
        transaction_rejected_penalty=-.75,
    )
    assert trainable == [[True, True]]
    assert rewards == [[-1.0, -.75]]
    assert components[0][0]["reason"] == "invalid_contract_override"
    assert components[0][1]["reason"] == "transaction_rejected_override"
