import pytest

from quarl.memsp.multisession import writer_action_question_delta_rewards
from quarl.memsp.search_proposer import unpinned_relative_time


def test_size_cost_no_refund_blocks_delete_cash_exploit():
    # Two actions so allowance is well-defined (budget grows 800 -> 1000, allowance = 200).
    # At action 1: b0 keeps memory at 900 tok, b1 deletes 200 tokens (900 -> 700, above free=600).
    questions = [
        {"id": "q1", "first_evidence_session_index": 1, "last_evidence_session_index": 1, "terminal_session_index": 2},
        {"id": "q2", "first_evidence_session_index": 2, "last_evidence_session_index": 2, "terminal_session_index": 2},
    ]
    scores = {0: [0.5, 0.5], 1: [0.5, 0.5]}
    probe_values = {}
    touches = [
        [{0}, {0}],
        [{1}, {1}],
    ]
    action_sessions = [1, 2]
    records = [
        [
            {"budget": 800, "pre_memory_n_tokens": 700, "n_tokens": 700, "contract_valid": True},
            {"budget": 800, "pre_memory_n_tokens": 700, "n_tokens": 700, "contract_valid": True},
        ],
        [
            {"budget": 1000, "pre_memory_n_tokens": 900, "n_tokens": 900, "contract_valid": True},
            {"budget": 1000, "pre_memory_n_tokens": 900, "n_tokens": 700, "contract_valid": True},
        ],
    ]
    # Legacy (refund on): deleting 200 tokens above free_fill gives b1 strictly higher reward than b0
    rew_legacy, _, _ = writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=scores, probe_values=probe_values,
        touches=touches, action_session_indices=action_sessions, records_by_action=records,
        size_penalty_coefficient=0.0, invalid_penalty=-0.5, transaction_rejected_penalty=-0.25,
        size_cost_lambda=0.10, size_cost_free_fill=0.6, size_cost_no_refund=False,
    )
    assert rew_legacy[1][1] > rew_legacy[1][0]

    # Fixed (no_refund=True): deleting gives ZERO cash bonus (same reward when exam scores tie)
    rew_fixed, _, _ = writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=scores, probe_values=probe_values,
        touches=touches, action_session_indices=action_sessions, records_by_action=records,
        size_penalty_coefficient=0.0, invalid_penalty=-0.5, transaction_rejected_penalty=-0.25,
        size_cost_lambda=0.10, size_cost_free_fill=0.6, size_cost_no_refund=True,
    )
    assert rew_fixed[1][1] == pytest.approx(rew_fixed[1][0])

    # Bloating above free_fill still incurs a cost
    records_bloat = [
        records[0],
        [
            {"budget": 1000, "pre_memory_n_tokens": 900, "n_tokens": 900, "contract_valid": True},
            {"budget": 1000, "pre_memory_n_tokens": 900, "n_tokens": 980, "contract_valid": True},
        ],
    ]
    rew_bloat, _, _ = writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=scores, probe_values=probe_values,
        touches=touches, action_session_indices=action_sessions, records_by_action=records_bloat,
        size_penalty_coefficient=0.0, invalid_penalty=-0.5, transaction_rejected_penalty=-0.25,
        size_cost_lambda=0.10, size_cost_free_fill=0.6, size_cost_no_refund=True,
    )
    assert rew_bloat[1][1] < rew_bloat[1][0]


def test_unpinned_relative_time_rejects_latest_session_temporal_answer():
    asked = "2:00 pm on 22 October, 2023"
    same_day = ["2:00 pm on 22 October, 2023"]
    assert unpinned_relative_time("next month", asked, same_day, asking_date_words=False, require_earlier_session=True) == ""
    assert unpinned_relative_time("next month", asked, same_day, asking_date_words=False, require_earlier_session=False) == "next month"
    assert unpinned_relative_time("June 2023", asked, same_day, asking_date_words=False, require_earlier_session=False) == ""
