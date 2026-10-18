"""Per-write writer credit from a fixed exam probed on every memory snapshot."""
import pytest

from quarl.memsp.multisession import (
    potential_probe_plan,
    question_window,
    writer_action_potential_rewards,
)


def q(first, evaluation, qtype="single_hop"):
    return {
        "first_evidence_session_index": first,
        "evaluation_session_index": evaluation,
        "terminal_session_index": evaluation,
        "qtype": qtype,
    }


def rec(**kw):
    base = {"n_tokens": 0, "pre_memory_n_tokens": 0, "budget": 100, "contract_valid": True}
    base.update(kw)
    return base


def call(questions, potentials, sessions, n_branches, mode, **kw):
    records = [[rec() for _ in range(n_branches)] for _ in sessions]
    for (a, b), r in kw.pop("records", {}).items():
        records[a][b] = rec(**r)
    return writer_action_potential_rewards(
        questions=questions, potentials=potentials, action_session_indices=sessions,
        records_by_action=records, mode=mode, size_penalty_coefficient=kw.get("mu", 0.0),
        invalid_penalty=-0.5, transaction_rejected_penalty=-0.5,
    )


def test_window_and_plan_respect_first_evidence_and_checkpoint():
    questions = [q(1, 3), q(0, 1), q(2, 2)]
    assert question_window(questions[0], 0) == (1, 3)
    assert question_window(q(-3, 2), 0) == (0, 2)  # evidence before a bounded suffix
    assert potential_probe_plan(questions, [0, 1, 2, 3]) == [[1], [0, 1], [0, 2], [0]]


def test_add_then_update_telescopes_and_splits_credit():
    # one question introduced at session 0, asked at session 2
    questions = [q(0, 2)]
    # branch 0: ADD gets the fact partly right (0.5), UPDATE completes it (1.0)
    potentials = [[{0: 0.5}], [{0: 0.5}], [{0: 1.0}]]
    r, t, c = call(questions, potentials, [0, 1, 2], 1, "potential_delta")
    assert [round(x[0], 6) for x in r] == [0.5, 0.0, 0.5]
    assert sum(x[0] for x in r) == pytest.approx(1.0)  # telescopes to the final score
    r, _, _ = call(questions, potentials, [0, 1, 2], 1, "potential_return")
    # return-to-go = final - pre-write: ADD 1.0, no-op 0.5, UPDATE 0.5
    assert [round(x[0], 6) for x in r] == [1.0, 0.5, 0.5]


def test_forgetting_write_is_penalized_and_earlier_luck_does_not_leak():
    questions = [q(0, 2)]
    # branch 0 stored the fact early and a later write deleted it;
    # branch 1 never stored it and its later writes were harmless.
    potentials = [
        [{0: 1.0}, {0: 0.0}],
        [{0: 1.0}, {0: 0.0}],
        [{0: 0.0}, {0: 0.0}],
    ]
    r, _, _ = call(questions, potentials, [0, 1, 2], 2, "potential_delta")
    assert r[0] == [1.0, 0.0]   # storing it is credited
    assert r[1] == [0.0, 0.0]   # keeping it costs nothing, and the head start is not credited to write 1
    assert r[2] == [-1.0, 0.0]  # the deleting write is the one blamed


def test_question_outside_window_gives_no_credit_and_marks_untrainable():
    questions = [q(2, 2)]
    potentials = [[{}], [{}], [{0: 1.0}]]
    r, t, c = call(questions, potentials, [0, 1, 2], 1, "potential_delta")
    assert t == [[False], [False], [True]]
    assert c[0][0]["reason"] == "no_causally_eligible_terminal_question"
    assert r[2] == [1.0]  # prev is 0: memory before session 2 cannot hold session-2 evidence


def test_seeded_prefix_evidence_uses_shared_offset_at_first_action():
    # bounded episode over sessions 5..6, question evidence in session 1 (seeded memory)
    questions = [q(1, 6)]
    potentials = [[{0: 0.75}, {0: 0.25}], [{0: 0.75}, {0: 0.5}]]
    r, _, _ = call(questions, potentials, [5, 6], 2, "potential_delta")
    # first action: the seed offset is shared, so branches differ by their own score
    assert r[0] == [0.75, 0.25]
    assert r[1] == [0.0, 0.25]


def test_type_balanced_macro_average_and_local_penalties():
    questions = [q(0, 1, "temporal"), q(0, 1, "single_hop"), q(0, 1, "single_hop")]
    potentials = [[{0: 1.0, 1: 0.0, 2: 0.0}], [{0: 1.0, 1: 1.0, 2: 1.0}]]
    r, _, c = call(questions, potentials, [0, 1], 1, "potential_delta",
                   records={(1, 0): {"n_tokens": 20, "pre_memory_n_tokens": 10}}, mu=0.5)
    # action 0: temporal 1.0, single_hop mean 0.0 -> 0.5
    assert r[0][0] == pytest.approx(0.5)
    # action 1: temporal delta 0, single_hop delta 1 -> 0.5, minus size 0.5*10/100
    assert r[1][0] == pytest.approx(0.45)
    assert c[1][0]["size_penalty"] == pytest.approx(0.05)
    r, _, c = call(questions, potentials, [0, 1], 1, "potential_delta",
                   records={(1, 0): {"contract_valid": False, "envelope_valid": False}})
    assert r[1][0] == -0.5 and c[1][0]["reason"] == "invalid_contract_override"


def test_missing_probe_fails_loudly_and_bad_mode_rejected():
    with pytest.raises(ValueError):
        call([q(0, 1)], [[{0: 1.0}], [{}]], [0, 1], 1, "potential_delta")
    with pytest.raises(ValueError):
        call([q(0, 0)], [[{0: 1.0}]], [0], 1, "terminal")
