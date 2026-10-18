"""Writer credit in every case, terminal and memory-value critic modes.

Scenario: a bounded episode whose writer processes sessions 7..15 (one write
per session, two persistent branches), an intermediate exam at checkpoint 11
and the terminal exam at 15. One question per case:

  seed       fact from session 2, before the episode (lives in the seed memory)
  mid        fact from session 8, asked at the intermediate checkpoint 11
  acq        fact from session 10, asked at 15
  multihop   facts from sessions 2 and 12, asked at 15
  correction a value stated (changed) in session 13, asked at 15
  last       fact from session 15, asked at 15
"""

import json

import numpy as np
import pytest
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp.multisession import (
    causal_question_indices,
    question_window,
    writer_action_terminal_rewards,
)
from quarl.memsp.writer_critic import memory_value_advantages
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

START, END = 7, 15
ACTIONS = list(range(START, END + 1))


def _q(name, first, last, checkpoint, qtype="single_hop"):
    return {
        "name": name, "q": name, "a": name, "qtype": qtype,
        "first_evidence_session_index": first,
        "last_evidence_session_index": last,
        "evaluation_session_index": checkpoint,
        "terminal_session_index": checkpoint,
    }


QUESTIONS = [
    _q("seed", 2, 2, 15),
    _q("mid", 8, 8, 11),
    _q("acq", 10, 10, 15),
    _q("multihop", 2, 12, 15, "multi_hop"),
    _q("correction", 13, 13, 15),
    _q("last", 15, 15, 15),
]
EXPECTED_ELIGIBLE = {
    7: {"seed", "multihop"},
    8: {"seed", "multihop", "mid"},
    9: {"seed", "multihop", "mid"},
    10: {"seed", "multihop", "mid", "acq"},
    11: {"seed", "multihop", "mid", "acq"},
    12: {"seed", "multihop", "acq"},
    13: {"seed", "multihop", "acq", "correction"},
    14: {"seed", "multihop", "acq", "correction"},
    15: {"seed", "multihop", "acq", "correction", "last"},
}


def test_eligibility_windows_cover_every_case():
    for t in ACTIONS:
        names = {QUESTIONS[i]["name"] for i in causal_question_indices(QUESTIONS, t)}
        assert names == EXPECTED_ELIGIBLE[t], t
    # Evidence older than the episode is credited only to writes that exist.
    assert question_window(QUESTIONS[0], START) == (7, 15)
    # Nothing before the first evidence, nothing after the exam's snapshot.
    assert "acq" not in EXPECTED_ELIGIBLE[9] and "mid" not in EXPECTED_ELIGIBLE[12]
    # A correction is never charged to writes before it was stated.
    assert all("correction" not in EXPECTED_ELIGIBLE[t] for t in range(7, 13))


def _records(invalid_at=None):
    rows = []
    for t in ACTIONS:
        row = []
        for branch in range(2):
            record = {"n_tokens": 100, "pre_memory_n_tokens": 100, "budget": 1000,
                      "contract_valid": True}
            if invalid_at == (t, branch):
                record = {**record, "contract_valid": False, "envelope_valid": False}
            row.append(record)
        rows.append(row)
    return rows


def test_terminal_mode_copies_branch_scores_onto_exactly_the_eligible_writes():
    scores = [[1.0, 0.0, 1.0, 0.5, 1.0, 1.0], [0.0, 1.0, 0.0, 0.5, 0.0, 1.0]]
    rewards, trainable, _ = writer_action_terminal_rewards(
        questions=QUESTIONS, terminal_scores_by_branch=scores,
        action_session_indices=ACTIONS, records_by_action=_records((9, 0)),
        size_penalty_coefficient=0.1, invalid_penalty=-0.5,
        transaction_rejected_penalty=-0.5,
    )
    assert all(all(row) for row in trainable)
    by_type = lambda names, b: np.mean([  # noqa: E731
        np.mean([scores[b][i] for i, q in enumerate(QUESTIONS) if q["name"] in names and q["qtype"] == "single_hop"]),
        np.mean([scores[b][i] for i, q in enumerate(QUESTIONS) if q["name"] in names and q["qtype"] == "multi_hop"]),
    ])
    assert rewards[0][0] == pytest.approx(by_type(EXPECTED_ELIGIBLE[7], 0))
    assert rewards[8][1] == pytest.approx(by_type(EXPECTED_ELIGIBLE[15], 1))
    assert rewards[2][0] == pytest.approx(-0.5)  # invalid write at session 9, branch 0


NAMES = [q["name"] for q in QUESTIONS]
EXAM = {q["name"]: q["evaluation_session_index"] for q in QUESTIONS}
# memory-value critic rows: every question until its exam (not from its evidence on)
ALL_UNTIL_EXAM = {t: {n for n in NAMES if EXAM[n] >= t} for t in ACTIONS}


def _value_rows(values, touched=(), rewards=None):
    """values[(t, branch)] -> {name: V(state before write t)} (centred values)."""
    rewards = rewards or {}
    rows = []
    for t in ACTIONS:
        for branch in range(2):
            rows.append({
                "row_id": f"a{t}b{branch}",
                "next_row_id": f"a{t + 1}b{branch}" if t < END else "",
                "group": ("ep", t), "episode_id": "ep", "branch_index": branch,
                "reward": rewards.get((t, branch), 0.0),
                "questions": [
                    {"key": n, "value": values[(t, branch)][n], "target": 0.0,
                     "touched": (t, branch, n) in touched, "weight": 1.0,
                     "exam_after": EXAM[n] == t}
                    for n in NAMES if n in ALL_UNTIL_EXAM[t]
                ],
            })
    return rows


def _zero_values():
    return {(t, b): {n: 0.0 for n in NAMES} for t in ACTIONS for b in range(2)}


def _terminal(values):
    """V of the memory at each exam = the (unchanged) last pre-write value unless given."""
    return {("ep", b, n): values[(EXAM[n], b)][n] for b in range(2) for n in NAMES}


def test_memory_value_credits_each_write_with_its_own_effect_on_untouched_facts():
    values = _zero_values()
    # branch 1's write 12 crowds out the seed fact (never touched): V drops from s13 on
    for t in range(13, 16):
        values[(t, 1)]["seed"] = -0.2
    # branch 0 stores the session-10 fact: touched, measured +0.4 vs 0
    touched = {(10, 0, "acq"), (10, 1, "acq")}
    rewards = {(10, 0): 0.4, (10, 1): 0.0}
    for t in range(11, 16):
        values[(t, 0)]["acq"] = 0.9   # the critic's view of it is not used at write 10
    terminal = _terminal(values)
    out = memory_value_advantages(_value_rows(values, touched, rewards), terminal)
    assert out["a10b0"]["advantage"] == pytest.approx(0.2) and out["a10b1"]["advantage"] == pytest.approx(-0.2)
    assert out["a10b0"]["critic_advantage"] == pytest.approx(0.0)
    # write 12: the crowding is charged to branch 1 relative to branch 0
    assert out["a12b1"]["advantage"] == pytest.approx(-0.1) and out["a12b0"]["advantage"] == pytest.approx(0.1)
    # later writes carry no blame for it
    for t in (13, 14, 15):
        assert out[f"a{t}b1"]["advantage"] == pytest.approx(0.0)
    # write 7: nothing changed for anyone
    assert out["a7b0"]["advantage"] == pytest.approx(0.0)


def test_the_intermediate_exam_question_is_valued_at_its_own_exam_memory():
    values = _zero_values()
    terminal = _terminal(values)
    terminal[("ep", 0, "mid")], terminal[("ep", 1, "mid")] = 0.3, -0.3  # write 11 kept / lost "mid"
    out = memory_value_advantages(_value_rows(values), terminal)
    assert out["a11b0"]["advantage"] == pytest.approx(0.3) and out["a11b1"]["advantage"] == pytest.approx(-0.3)
    assert all(r["missing_after_values"] == 0 for r in out.values())
    # without the session-11 exam memory the term is skipped and counted, never guessed
    del terminal[("ep", 0, "mid")]
    out = memory_value_advantages(_value_rows(values), terminal)
    assert out["a11b0"]["missing_after_values"] == 1


def test_invalid_write_keeps_its_measured_penalty_and_never_leaks_to_the_previous_write():
    values = _zero_values()
    out = memory_value_advantages(
        _value_rows(values, rewards={(9, 0): -0.5, (9, 1): 0.0}), _terminal(values))
    assert out["a9b0"]["advantage"] == pytest.approx(-0.25)
    assert out["a8b0"]["advantage"] == pytest.approx(0.0)


def test_critic_records_cover_every_question_until_its_exam():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps = 1
    sessions = [{"session_id": f"s{i}", "timestamp": f"d{i}", "turns": [{"speaker": "A", "text": "x"}]}
                for i in range(START, END + 1)]
    episode = {"episode_id": "ep", "stream_id": "conv", "start_session_index": START,
               "end_session_index": END, "sessions": sessions}
    batches = [DataProto(batch=TensorDict({}, batch_size=[2]),
                         non_tensor_batch={"extra_info": np.asarray([{"mk_entries": "[]"}] * 2, dtype=object)})
               for _ in ACTIONS]
    scores = [[0.5] * len(QUESTIONS), [0.5] * len(QUESTIONS)]
    trainable = [[True, True] for _ in ACTIONS]
    components = [[{"reason": "terminal_causal_return", "final_reward": 0.5}] * 2 for _ in ACTIONS]
    records = trainer._writer_critic_records(episode, batches, QUESTIONS, scores, trainable, components)
    by_action = {}
    for record in records:
        by_action.setdefault(record["absolute_session_index"], set()).update(
            QUESTIONS[q["question_index"]]["name"] for q in record["questions"])
    # the value of the memory for every fact still to be examined
    assert by_action == ALL_UNTIL_EXAM


def test_terminal_rows_hold_the_memory_at_each_exam():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps = 1
    sessions = [{"session_id": f"s{i}", "timestamp": f"d{i}", "turns": [{"speaker": "A", "text": "x"}]}
                for i in range(START, END + 1)]
    episode = {"episode_id": "ep", "stream_id": "conv", "start_session_index": START,
               "end_session_index": END, "sessions": sessions}
    batches = [DataProto(batch=TensorDict({}, batch_size=[2]),
                         non_tensor_batch={"extra_info": np.asarray(
                             [{"mk_entries": "[]", "memory_target_tokens": 2500}] * 2, dtype=object)})
               for _ in ACTIONS]
    scores = [[0.5] * len(QUESTIONS), [0.25] * len(QUESTIONS)]
    trainable = [[True, True] for _ in ACTIONS]
    components = [[{"reason": "terminal_causal_return", "final_reward": 0.5}] * 2 for _ in ACTIONS]
    post = [[[{"id": f"m{a}", "fact": "x"}] for _ in range(2)] for a in range(len(ACTIONS))]
    records = trainer._writer_critic_records(
        episode, batches, QUESTIONS, scores, trainable, components, post_memories=post)
    actor = [r for r in records if not r.get("terminal")]
    terminal = [r for r in records if r.get("terminal")]
    by_action = {}
    for record in actor:
        by_action.setdefault(record["absolute_session_index"], set()).update(
            QUESTIONS[q["question_index"]]["name"] for q in record["questions"])
    # every write sees every question whose exam is still ahead of it
    assert by_action[7] == {"seed", "mid", "acq", "multihop", "correction", "last"}
    assert by_action[12] == {"seed", "acq", "multihop", "correction", "last"}  # "mid" (exam at 11) is past
    # one terminal row per exam checkpoint and branch, holding the memory after that write
    assert sorted((r["absolute_session_index"], r["branch_index"]) for r in terminal) == [
        (11, 0), (11, 1), (15, 0), (15, 1)]
    t11 = next(r for r in terminal if r["absolute_session_index"] == 11 and r["branch_index"] == 1)
    assert {QUESTIONS[q["question_index"]]["name"] for q in t11["questions"]} == {"mid"}
    # centred target: 0.25 - mean(0.5, 0.25)
    assert t11["pre_memory"] == [{"id": "m4", "fact": "x"}] and t11["questions"][0]["target"] == pytest.approx(-0.125)
    assert not t11["questions"][0]["touched"]
    from quarl.memsp.writer_critic import writer_critic_user_prompt
    text = writer_critic_user_prompt(t11, include_session=True,
                                     render_memory=lambda m: str(m), render_sessions=lambda s: "")
    assert "MEMORY AT THE EXAM" in text and "EXAM AFTER SESSION: 11" in text
