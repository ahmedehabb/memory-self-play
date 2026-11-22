"""Per-write writer credit for multi-session episodes (question_delta, 2026-10-10)."""

import pytest

from quarl.memsp.multisession import (
    WRITER_CREDIT_MODES,
    question_delta_probe_plan,
    question_touches,
    writer_action_question_delta_rewards,
)


def _q(first, hi, qtype="single_hop", last=None, sessions=None):
    last = first if last is None else last
    sessions = sessions or [first] if last == first else [first, last]
    return {
        "qtype": qtype,
        "first_evidence_session_index": first,
        "last_evidence_session_index": last,
        "evaluation_session_index": hi,
        "terminal_session_index": hi,
        "evidence_ids": [f"s{s}:1" for s in sessions],
    }


def _records(n_actions, n_branches):
    return [[{"entries": [], "contract_valid": True} for _ in range(n_branches)] for _ in range(n_actions)]


def _credit(questions, touches, exam, probes=None, start=0, records=None, gamma=0.0, apply_overrides=False):
    n_actions, n_branches = len(touches), len(touches[0])
    return writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=exam, probe_values=probes or {},
        touches=touches, action_session_indices=list(range(start, start + n_actions)),
        records_by_action=records or _records(n_actions, n_branches),
        size_penalty_coefficient=0.0, invalid_penalty=-1.0, transaction_rejected_penalty=-1.0,
        return_gamma=gamma, apply_overrides=apply_overrides,
    )


def test_question_delta_is_the_first_mode():
    assert WRITER_CREDIT_MODES[0] == "question_delta"


def test_one_write_is_credited_from_the_exam_without_probes():
    # H=1 on a seeded memory: two storage questions and one seed question
    questions = [_q(5, 5), _q(5, 5), _q(2, 5)]
    touches = [[{0, 1}, {0, 1}]]
    exam = [[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    assert question_delta_probe_plan(questions, touches, 5) == {}
    rewards, trainable, comps = _credit(questions, touches, exam, start=5)
    # the untouched seed question is not part of either write's credit (it
    # still counts in its type's 1/N weight: every question weighs 1/3)
    assert rewards == [[pytest.approx(1 / 3), 0.0]]
    assert trainable == [[True, True]]
    assert comps[0][0]["question_delta_storage_questions"] == 2


def test_storage_credit_is_not_copied_onto_later_writes():
    # write 0 stores q0; writes 1 and 2 touch nothing about it
    questions = [_q(0, 2), _q(1, 2)]
    touches = [[{0}, {0}], [{1}, {1}], [set(), set()]]
    exam = [[1.0, 1.0], [0.0, 1.0]]
    assert question_delta_probe_plan(questions, touches, 0) == {}
    rewards, trainable, _ = _credit(questions, touches, exam)
    assert rewards[0] == [pytest.approx(0.5), 0.0]   # q0: 1/2 weight each
    assert rewards[1] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert trainable[2] == [False, False]           # no write touched anything


def test_a_later_edit_is_credited_with_the_change_it_made():
    # q0 stored at write 0; branch 1 deletes its entry at write 2
    questions = [_q(0, 3)]
    touches = [[{0}, {0}], [set(), set()], [set(), {0}], [set(), set()]]
    exam = [[1.0], [0.0]]
    plan = question_delta_probe_plan(questions, touches, 0)
    assert plan == {(0, 1): [0]}                     # value right after storing, branch 1 only
    rewards, trainable, _ = _credit(questions, touches, exam, probes={(0, 1, 0): 1.0})
    assert rewards[0] == [1.0, 1.0]                  # both stored it
    assert rewards[2] == [0.0, -1.0]                 # the delete lost it
    assert trainable[2] == [True, True]


def test_multi_hop_evidence_writes_share_the_answerable_value():
    questions = [_q(0, 3, qtype="multi_hop", last=2)]
    touches = [[{0}], [set()], [{0}], [set()]]
    rewards, _, comps = _credit(questions, touches, [[1.0]])
    assert rewards[0] == [0.5] and rewards[2] == [0.5]
    assert comps[0][0]["question_delta_storage_questions"] == 1


def test_seed_question_first_touched_later_is_measured_against_the_value_before():
    # all evidence before the episode (start=4); branch 0 edits its entry at write 2
    questions = [_q(1, 6)]
    touches = [[set(), set()], [set(), set()], [{0}, set()]]
    plan = question_delta_probe_plan(questions, touches, 4)
    assert plan == {(1, 0): [0]}
    rewards, trainable, _ = _credit(questions, touches, [[1.0], [0.0]], probes={(1, 0, 0): 0.0}, start=4)
    assert rewards[2] == [1.0, 0.0]
    assert trainable[0] == [False, False]


def test_seed_question_touched_at_the_first_write_counts_for_every_branch():
    questions = [_q(1, 5)]
    touches = [[{0}, set()], [set(), set()]]
    rewards, _, _ = _credit(questions, touches, [[0.0], [1.0]], start=4)
    # same seeded memory: the branch that edited the entry lost it, the other kept it
    assert rewards[0] == [0.0, 1.0]


def test_credit_sums_to_the_type_balanced_exam_score():
    questions = [_q(0, 3), _q(1, 3), _q(0, 3, qtype="temporal"), _q(0, 3, qtype="multi_hop", last=2)]
    touches = [[{0, 2, 3}, {0, 2, 3}], [{1}, {1, 0}], [{3}, {3}], [set(), set()]]
    exam = [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
    plan = question_delta_probe_plan(questions, touches, 0)
    probes = {(a, b, q): 0.5 for (a, b), qs in plan.items() for q in qs}
    rewards, _, _ = _credit(questions, touches, exam, probes=probes)
    for b in range(2):
        total = sum(rewards[a][b] for a in range(4))
        balanced = (exam[b][0] + exam[b][1]) / 2 + exam[b][2] + exam[b][3]
        assert total == pytest.approx(balanced)


def test_touches_follow_session_evidence_and_edits_of_cited_entries():
    questions = [_q(0, 1), _q(1, 1)]
    entry = {"id": "m1", "fact": "x", "source_span_ids": ["s0:1"], "history": []}
    edited = dict(entry, fact="y")
    records = [
        [{"entries": [entry]}, {"entries": [entry]}],
        [{"entries": [edited]}, {"entries": [entry]}],
    ]
    touches = question_touches(questions, records, ["s0", "s1"], [])
    assert touches[0] == [{0}, {0}]
    assert touches[1] == [{0, 1}, {1}]


def test_placement_metrics_split_credit_by_memory_size_and_sign_majority():
    from quarl.memsp.multisession import writer_credit_placement_metrics

    small = [{"id": str(i)} for i in range(10)]
    large = [{"id": str(i)} for i in range(130)]
    records = [
        [{"entries": small}, {"entries": small}],
        [{"entries": large}, {"entries": large}],
        [{"entries": large}, {"entries": large}],
    ]
    rewards = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    trainable = [[True, True]] * 3
    metrics = writer_credit_placement_metrics(records, rewards, trainable, [])
    # writes 0 and 1 start from at most 10 entries, write 2 from 130
    assert metrics["memsp/writer_credit/abs_share_mem_lt25"] == pytest.approx(2 / 3)
    assert metrics["memsp/writer_credit/abs_share_mem_125p"] == pytest.approx(1 / 3)
    assert metrics["memsp/writer_credit/branch_sign_majority"] == pytest.approx(2 / 3)


def test_horizon_curriculum_switches_stage_by_training_step():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizons = [0, 4, 8]
    trainer.multi_session_horizon_schedule = [(0, [1]), (10, [1, 4]), (20, [4, 8])]
    for step, expected in ((1, [1]), (9, [1]), (10, [1, 4]), (25, [4, 8])):
        trainer.global_steps = step
        assert trainer._scheduled_horizons() == expected
    trainer.multi_session_horizon_schedule = []
    assert trainer._scheduled_horizons() == [0, 4, 8]


def test_a_curriculum_stage_without_horizon_0_has_no_full_conversation_episodes():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.terminal_proposer_slots_per_session = 0
    trainer.multi_session_horizons = [0, 4, 8]
    trainer.multi_session_full_prefix_from_depth = 0.6
    trainer.stream_sessions = {"a": [None] * 21}
    extras = [{"stream_id": "a", "k": 20}, {"stream_id": "a", "k": 15}, {"stream_id": "a", "k": 5}]
    trainer.multi_session_horizon_schedule = [(0, [1, 2]), (12, [0, 4, 8])]
    trainer.global_steps = 3
    assert trainer._episode_horizons(extras, 0) == [1, 2, 1]   # late endpoints stay short
    trainer.global_steps = 12
    assert trainer._episode_horizons(extras, 0) == [0, 0, 4]   # production stage: late -> full


def test_drift_sample_takes_only_carried_values_and_never_feeds_the_credit():
    import random

    from quarl.memsp.multisession import question_delta_drift_sample

    # q0 carried from write 0 to the exam at write 2; q1 edited at write 1 (probed anyway);
    # q2 stored at the exam write (nothing carried)
    questions = [_q(0, 2), _q(0, 2), _q(2, 2)]
    touches = [[{0, 1}], [{1}], [{2}]]
    cells = question_delta_drift_sample(questions, touches, 0, 1.0, random.Random(0))
    assert cells == [(0, 0, 0)]
    assert question_delta_drift_sample(questions, touches, 0, 0.0, random.Random(0)) == []
    plan = question_delta_probe_plan(questions, touches, 0)
    probes = {(0, 0, 1): 1.0, (0, 0, 0): 0.0}   # the drift probe says q0 was 0 after write 0
    rewards, _, _ = _credit(questions, touches, [[1.0, 1.0, 1.0]], probes=probes)
    assert plan == {(0, 0): [1]}
    assert rewards[0][0] == pytest.approx(2 / 3)  # q0 still credited from the exam


def test_diagnostics_report_drift_and_cited_share():
    from quarl.memsp.multisession import question_delta_diagnostics

    questions = [_q(0, 2), _q(1, 2)]
    cited = {"id": "m1", "fact": "x", "source_span_ids": ["s0:1"], "history": []}
    uncited = {"id": "m2", "fact": "y", "source_span_ids": ["s1:9"], "history": []}
    records = [[{"entries": []}], [{"entries": []}], [{"entries": [cited, uncited]}]]
    metrics = question_delta_diagnostics(
        questions, [[1.0, 1.0]], records, 0, [(0, 0, 0)], {(0, 0, 0): 0.5},
    )
    assert metrics["memsp/writer_question_delta/drift_mean"] == pytest.approx(0.5)
    assert metrics["memsp/writer_question_delta/drift_per_write"] == pytest.approx(0.25)
    # both answered correctly; only q0's evidence is cited by an entry
    assert metrics["memsp/writer_question_delta/correct_cited_share"] == pytest.approx(0.5)


def test_fact_grouping_merges_repeats_of_one_fact_only(monkeypatch):
    import quarl.memsp.writer_critic as wc

    monkeypatch.setattr(wc, "CREDIT_GROUPING", "fact")
    what = dict(_q(0, 1), a="a bake sale")
    what_again = dict(_q(0, 1), a="A bake sale.")
    when = dict(_q(0, 1, qtype="temporal"), a="the Friday before 12 July 2022")
    keys = [wc.credit_group_key(q, by_checkpoint=False) for q in (what, what_again, when)]
    assert keys[0] == keys[1] and keys[0] != keys[2]
    # credit: the repeated fact counts once, the distinct question about the same turn fully
    rewards, _, _ = _credit([what, what_again, when], [[{0, 1, 2}], [set()]], [[1.0, 1.0, 1.0]])
    assert rewards[0] == [pytest.approx(2.0)]


def test_writer_only_exam_metric_scores_gold_presence_in_final_memories():
    from quarl.memsp.multisession import writer_only_exam_metrics

    questions = [dict(_q(3, 5), a="a red bike"), dict(_q(1, 5), a="pottery")]  # second: seeded evidence
    memories = [[{"fact": "Mia bought a red bike on Friday"}], [{"fact": "Mia went to a pottery class"}]]
    m = writer_only_exam_metrics(questions, memories, start_index=2)
    assert m["memsp/writer_only/exam_questions"] == 2.0      # only the in-episode question, on 2 branches
    # normalisation drops articles: {red, bike} found on branch 0 only
    assert m["memsp/writer_only/exam_gold_recall"] == pytest.approx(0.5)


# ---- discounted return over the branch's later measured credits (2026-10-13) ----

# three writes, one question per written session, two branches; credits per
# (write, branch) are the exam scores (nothing is edited later, no probes):
#   write 0: [1, 0]   write 1: [0, 1]   write 2: [1, 1]
_RETURN_QUESTIONS = [_q(0, 2), _q(1, 2), _q(2, 2)]
_RETURN_TOUCHES = [[{0}, {0}], [{1}, {1}], [{2}, {2}]]
_RETURN_EXAM = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]


def test_gamma_zero_reproduces_the_per_write_credit_exactly():
    base = _credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM)
    zero = _credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM, gamma=0.0)
    assert zero[0] == base[0] and zero[1] == base[1]
    for row_base, row_zero in zip(base[2], zero[2]):
        for c_base, c_zero in zip(row_base, row_zero):
            assert c_zero["final_reward"] == c_base["final_reward"]
            assert c_zero["question_delta_future_return"] == 0.0
            assert c_zero["question_delta_own_credit"] == c_zero["question_delta_content_reward"]
    # the weights are 1/3 per question: write 0 = [1/3, 0], write 1 = [0, 1/3], write 2 = [1/3, 1/3]
    assert base[0] == [[pytest.approx(1 / 3), 0.0], [0.0, pytest.approx(1 / 3)], [pytest.approx(1 / 3)] * 2]


def test_an_earlier_write_gains_half_of_its_branch_s_next_credit_at_gamma_half():
    # branch 1's later write (write 1) has credit +1 (one question weighing 1)
    questions = [_q(0, 1), _q(1, 1)]
    touches = [[{0}, {0}], [{1}, {1}]]
    exam = [[0.5, 0.0], [0.5, 1.0]]
    base, _, _ = _credit(questions, touches, exam)
    rewards, trainable, comps = _credit(questions, touches, exam, gamma=0.5)
    # per-question weight 1/2 (two questions of one type): branch 1's later credit is 0.5
    assert base == [[0.25, 0.25], [0.0, 0.5]]
    # earlier write: own credit + 0.5 x the later credit of the same branch
    assert rewards[0] == [pytest.approx(0.25), pytest.approx(0.25 + 0.5 * 0.5)]
    assert comps[0][1]["question_delta_future_return"] == pytest.approx(0.25)
    assert comps[0][1]["question_delta_own_credit"] == pytest.approx(0.25)
    assert comps[0][1]["question_delta_content_reward"] == pytest.approx(0.5)
    # centred across the siblings the earlier write of branch 1 gains +0.5 x 0.5 relative to branch 0
    gain = (rewards[0][1] - rewards[0][0]) - (base[0][1] - base[0][0])
    assert gain == pytest.approx(0.5 * (base[1][1] - base[1][0]))
    # the last write has no future term
    assert rewards[1] == base[1]
    assert comps[1][0]["question_delta_future_return"] == 0.0
    assert trainable == [[True, True], [True, True]]


def test_return_is_discounted_over_every_later_write_in_branch_order():
    rewards, _, comps = _credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM, gamma=0.5)
    w = 1 / 3
    # branch 0: credits [w, 0, w] -> G0 = w + 0.5*0 + 0.25*w; branch 1: [0, w, w] -> G0 = 0.5w + 0.25w
    assert rewards[0] == [pytest.approx(w + 0.25 * w), pytest.approx(0.5 * w + 0.25 * w)]
    assert rewards[1] == [pytest.approx(0.5 * w), pytest.approx(w + 0.5 * w)]
    assert rewards[2] == [pytest.approx(w), pytest.approx(w)]
    assert comps[0][0]["question_delta_future_return"] == pytest.approx(0.25 * w)
    assert comps[0][0]["writer_return_gamma"] == 0.5
    with pytest.raises(ValueError):
        _credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM, gamma=1.5)


def test_the_last_write_gets_no_future_term_even_when_later_positions_are_inactive():
    # write 2 touches nothing (untrainable); write 1 is the last measured write
    questions = [_q(0, 2), _q(1, 2)]
    touches = [[{0}, {0}], [{1}, {1}], [set(), set()]]
    exam = [[1.0, 1.0], [0.0, 1.0]]
    rewards, trainable, comps = _credit(questions, touches, exam, gamma=0.5)
    assert trainable[2] == [False, False]
    assert rewards[1] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert comps[1][0]["question_delta_future_return"] == 0.0
    assert rewards[0] == [pytest.approx(0.5 + 0.25), pytest.approx(0.25)]


def test_invalid_writes_are_handled_as_before_the_return():
    from quarl.memsp.multisession import cap_invalid_writes

    questions = [_q(0, 1), _q(1, 1)]
    touches = [[{0}, {0}], [{1}, {1}]]
    exam = [[0.0, 1.0], [1.0, 1.0]]
    # branch 0's first write is unreadable: with overrides the penalty replaces the credit, gamma or not
    records = _records(2, 2)
    records[0][0] = {"entries": [], "contract_valid": False, "envelope_valid": False}
    for gamma in (0.0, 0.5):
        rewards, _, comps = _credit(questions, touches, exam, records=records, gamma=gamma, apply_overrides=True)
        assert rewards[0][0] == -1.0 and comps[0][0]["reason"] == "invalid_contract_override"
    # without overrides (the recipe) the measured credit carries the return like
    # every row and the cap still keeps the invalid write at or below its siblings
    rewards, _, comps = _credit(questions, touches, exam, records=records, gamma=0.5)
    assert comps[0][0]["question_delta_future_return"] == pytest.approx(0.25)
    assert cap_invalid_writes(records, rewards, comps) == 0  # already below branch 1
    assert rewards[0][0] <= rewards[0][1]
    # the invalid write (now branch 1) stored its fact anyway and sits above its sibling: capped as today
    records[0] = [records[0][1], records[0][0]]
    rewards, _, comps = _credit(questions, touches, exam, records=records, gamma=0.5)
    assert rewards[0] == [pytest.approx(0.25), pytest.approx(0.75)]
    assert cap_invalid_writes(records, rewards, comps) == 1
    assert rewards[0][1] == pytest.approx(rewards[0][0])
    assert comps[0][1]["reason"] == "invalid_capped_at_branch_mean"


def test_return_metrics_report_future_share_and_correlation():
    from quarl.memsp.multisession import writer_credit_metrics

    rewards, trainable, comps = _credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM, gamma=0.5)
    m = writer_credit_metrics(rewards, trainable, comps)
    w = 1 / 3
    # centred per position: own write 0 [+w/2, -w/2], write 1 [-w/2, +w/2], write 2 [0, 0];
    # future write 0 [0.25w, 0.75w] -> [-w/4, +w/4], write 1 [0.5w, 0.5w] -> [0, 0], write 2 [0, 0]
    own_mass = 4 * (w / 2)
    future_mass = 2 * (w / 4)
    assert m["memsp/writer_credit/future_return_abs_share"] == pytest.approx(future_mass / (own_mass + future_mass))
    assert m["memsp/writer_credit/future_return_abs_share"] == pytest.approx(0.2)
    assert m["memsp/writer_credit/future_return_corr"] == pytest.approx(-(0.5 ** 0.5))
    zero = writer_credit_metrics(*_credit(_RETURN_QUESTIONS, _RETURN_TOUCHES, _RETURN_EXAM))
    assert zero["memsp/writer_credit/future_return_abs_share"] == 0.0
    assert "memsp/writer_credit/future_return_corr" not in zero


def test_delete_and_shortening_update_credit_is_logged():
    from quarl.memsp.multisession import write_frees_room, writer_credit_placement_metrics

    long_entry = {"id": "m1", "fact": "Mia bought a red bike on Friday"}
    short_entry = {"id": "m1", "fact": "Mia bought a bike"}
    other = {"id": "m2", "fact": "Mia likes tea"}
    records = [
        [{"entries": [long_entry, other]}, {"entries": [long_entry, other]}],
        [{"entries": [other]}, {"entries": [long_entry, other]}],          # branch 0 deleted m1
        [{"entries": [other]}, {"entries": [short_entry, other]}],         # branch 1 shortened m1
        [{"entries": [other]}, {"entries": [short_entry, other]}],         # nothing freed
    ]
    assert write_frees_room({"entries": [], "op_kinds": {"delete": 1}}, [])
    assert not write_frees_room(records[3][1], records[2][1]["entries"])
    rewards = [[1.0, 0.0], [-1.0, 1.0], [0.5, -0.5], [0.0, 0.0]]
    trainable = [[True, True]] * 4
    m = writer_credit_placement_metrics(records, rewards, trainable, [])
    # centred: branch 0 at write 1 -> -1, branch 1 at write 2 -> -0.5
    assert m["memsp/writer_credit/delete_write_credit_mean"] == pytest.approx(-0.75)
    assert m["memsp/writer_credit/delete_write_rows"] == 2.0


def _size_records(budgets, added):
    """One record per (write, branch): cumulative budget of the write and the tokens each branch added."""
    return [
        [{"entries": [], "contract_valid": True, "budget": budget, "pre_memory_n_tokens": 100,
          "n_tokens": 100 + tokens} for tokens in row]
        for budget, row in zip(budgets, added)
    ]


def _size_credit(lam, records, questions, touches, exam, free_fill=0.0):
    return writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=exam, probe_values={}, touches=touches,
        action_session_indices=list(range(len(touches))), records_by_action=records,
        size_penalty_coefficient=0.0, invalid_penalty=-1.0, transaction_rejected_penalty=-1.0,
        size_cost_lambda=lam, size_cost_free_fill=free_fill,
    )


def test_size_cost_is_lambda_per_question_weight_and_share_of_the_sessions_allowance():
    # two writes, two branches; each write stores one question; both branches answer both
    questions = [_q(0, 1), _q(1, 1)]
    touches = [[{0}, {0}], [{1}, {1}]]
    exam = [[1.0, 1.0], [1.0, 1.0]]
    # write 1's allowance is 1400 - 1000 = 400 tokens; branch 0 adds 400 (all of it), branch 1 adds 100
    records = _size_records([1000, 1400], [[200, 200], [400, 100]])
    base, _, base_comps = _size_credit(0.0, records, questions, touches, exam)
    assert "size_cost" not in base_comps[1][0]
    rewards, _, comps = _size_credit(0.1, records, questions, touches, exam)
    weight = comps[1][0]["size_cost_question_weight"]
    assert weight == pytest.approx(0.5)   # one of two questions under the default macro-average
    assert comps[1][0]["size_cost_allowance"] == 400 and comps[1][1]["size_cost_allowance"] == 400
    assert comps[1][0]["size_cost"] == pytest.approx(0.1 * weight * 400 / 400)
    assert comps[1][1]["size_cost"] == pytest.approx(0.1 * weight * 100 / 400)
    assert rewards[1][0] == pytest.approx(base[1][0] - 0.1 * weight)
    assert rewards[1][1] == pytest.approx(base[1][1] - 0.1 * weight * 0.25)
    # the episode's first write has no previous budget: it uses the median allowance of the later writes (400)
    assert comps[0][0]["size_cost_allowance"] == 400
    assert rewards[0][0] == pytest.approx(base[0][0] - 0.1 * weight * 200 / 400)


def test_size_cost_free_fill_charges_only_tokens_above_that_share_of_the_budget():
    questions = [_q(0, 1), _q(1, 1)]
    touches = [[{0}, {0}], [{1}, {1}]]
    exam = [[1.0, 1.0], [1.0, 1.0]]
    # write 1: budget 1400, free share 0.25 = 350 tokens; branch 0 goes 100 -> 500 (150 above), branch 1 100 -> 200
    records = _size_records([1000, 1400], [[200, 200], [400, 100]])
    base, _, _ = _size_credit(0.0, records, questions, touches, exam)
    rewards, _, comps = _size_credit(0.1, records, questions, touches, exam, free_fill=0.25)
    weight = comps[1][0]["size_cost_question_weight"]
    assert comps[1][0]["size_cost_charged_tokens"] == pytest.approx(150)
    assert comps[1][0]["size_cost"] == pytest.approx(0.1 * weight * 150 / 400)
    assert comps[1][1]["size_cost"] == 0.0 and rewards[1][1] == pytest.approx(base[1][1])
    # write 0: budget 1000, free 250; 100 -> 300 is 50 above
    assert comps[0][0]["size_cost"] == pytest.approx(0.1 * weight * 50 / 400)
    # free share 0 is the every-token behaviour
    every, _, _ = _size_credit(0.1, records, questions, touches, exam)
    assert every[1][0] == pytest.approx(base[1][0] - 0.1 * weight)


def test_size_cost_refunds_freed_tokens_and_skips_invalid_writes():
    questions = [_q(0, 1), _q(1, 1)]
    touches = [[{0}, {0}], [{1}, {1}]]
    exam = [[1.0, 1.0], [1.0, 1.0]]
    records = _size_records([1000, 1400], [[200, 200], [-200, 100]])   # branch 0 frees 200 tokens at write 1
    records[1][1]["contract_valid"] = False
    rewards, _, comps = writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=exam, probe_values={}, touches=touches,
        action_session_indices=[0, 1], records_by_action=records,
        size_penalty_coefficient=0.0, invalid_penalty=-1.0, transaction_rejected_penalty=-1.0,
        size_cost_lambda=0.1, apply_overrides=True,
    )
    assert comps[1][0]["size_cost"] == pytest.approx(-0.1 * 0.5 * 200 / 400)   # a refund
    assert comps[1][1]["reason"] != "question_delta_credit" and comps[1][1]["size_cost"] == 0.0
