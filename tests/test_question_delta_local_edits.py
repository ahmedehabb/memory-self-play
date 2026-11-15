"""question_delta local edit credit (2026-11-02, ledger 402): an edit is credited with the change across itself."""

import pytest

from quarl.memsp.multisession import question_delta_probe_plan, writer_action_question_delta_rewards


def _q(first, hi):
    return {"qtype": "single_hop", "first_evidence_session_index": first, "last_evidence_session_index": first,
            "evaluation_session_index": hi, "terminal_session_index": hi, "evidence_ids": [f"s{first}:1"]}


def _credit(questions, touches, exam, probes, local_edits):
    n_actions, n_branches = len(touches), len(touches[0])
    return writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=exam, probe_values=probes, touches=touches,
        action_session_indices=list(range(n_actions)),
        records_by_action=[[{"entries": [], "contract_valid": True} for _ in range(n_branches)]
                           for _ in range(n_actions)],
        size_penalty_coefficient=0.0, invalid_penalty=-1.0, transaction_rejected_penalty=-1.0,
        local_edits=local_edits,
    )


# q0 stored at write 0 (value 1.0 right after); untouched writes 1-2 crowd it down to 0.7; write 3 edits its entry
# without changing its value (0.7 -> 0.7); writes 4-5 crowd it further, the exam reads 0.5.
QUESTIONS = [_q(0, 5)]
TOUCHES = [[{0}], [set()], [set()], [{0}], [set()], [set()]]
EXAM = [[0.5]]
PROBES = {(0, 0, 0): 1.0, (2, 0, 0): 0.7, (3, 0, 0): 0.7}


def test_old_rule_charges_the_edit_all_crowding_since_storage():
    assert question_delta_probe_plan(QUESTIONS, TOUCHES, 0) == {(0, 0): [0]}
    rewards, _, _ = _credit(QUESTIONS, TOUCHES, EXAM, PROBES, local_edits=False)
    assert rewards[0] == [pytest.approx(1.0)]
    assert rewards[3] == [pytest.approx(-0.5)]          # 0.5 (exam) - 1.0 (after storage): crowding, not the edit


def test_local_rule_credits_only_the_change_across_the_edit():
    assert question_delta_probe_plan(QUESTIONS, TOUCHES, 0, local_edits=True) == {
        (0, 0): [0], (2, 0): [0], (3, 0): [0]}
    rewards, _, _ = _credit(QUESTIONS, TOUCHES, EXAM, PROBES, local_edits=True)
    assert rewards[0] == [pytest.approx(1.0)]          # storage unchanged
    assert rewards[3] == [pytest.approx(0.0)]          # 0.7 after - 0.7 before


def test_local_rule_still_charges_a_destructive_edit():
    probes = dict(PROBES)
    probes[(3, 0, 0)] = 0.0                            # the edit deleted the fact
    rewards, _, _ = _credit(QUESTIONS, TOUCHES, EXAM, probes, local_edits=True)
    assert rewards[3] == [pytest.approx(-0.7)]


def test_local_rule_requires_its_probes():
    with pytest.raises(ValueError, match="missing probe"):
        _credit(QUESTIONS, TOUCHES, EXAM, {(0, 0, 0): 1.0}, local_edits=True)
