"""memory_value: the critic is the value of the memory per fact (2026-10-11)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl import DataProto

from quarl.memsp.writer_critic import memory_value_advantages


def _row(row_id, branch, action, questions, reward=0.0, next_row_id=""):
    return {"row_id": row_id, "next_row_id": next_row_id, "group": ("ep", action),
            "episode_id": "ep", "branch_index": branch, "reward": reward,
            "questions": questions}


def _q(key, value, touched=False, weight=1.0, exam_after=False, target=0.0):
    return {"key": key, "value": value, "target": target, "touched": touched,
            "weight": weight, "exam_after": exam_after}


def test_untouched_facts_are_credited_with_the_critic_one_step_change():
    # two branches, two writes; fact "f" is never touched. Branch 1's first write
    # crowds it out (V drops), branch 0's leaves it alone.
    rows = [
        _row("a0b0", 0, 0, [_q("f", 0.0)], next_row_id="a1b0"),
        _row("a0b1", 1, 0, [_q("f", 0.0)], next_row_id="a1b1"),
        _row("a1b0", 0, 1, [_q("f", 0.1, exam_after=True)]),
        _row("a1b1", 1, 1, [_q("f", -0.3, exam_after=True)]),
    ]
    terminal = {("ep", 0, "f"): 0.1, ("ep", 1, "f"): -0.3}
    out = memory_value_advantages(rows, terminal)
    assert out["a0b0"]["critic_advantage"] == pytest.approx(0.2)    # (+0.1) - mean(+0.1, -0.3)
    assert out["a0b1"]["critic_advantage"] == pytest.approx(-0.2)
    # the later write changed nothing for f: no blame for the earlier crowding
    assert out["a1b0"]["advantage"] == pytest.approx(0.0)
    assert out["a1b1"]["advantage"] == pytest.approx(0.0)


def test_touched_facts_use_only_the_measured_credit():
    rows = [
        _row("b0", 0, 0, [_q("s", 0.0, touched=True, exam_after=True)], reward=0.9),
        _row("b1", 1, 0, [_q("s", 0.0, touched=True, exam_after=True)], reward=0.1),
    ]
    # the critic thinks the opposite of what was measured: ignored for touched facts
    out = memory_value_advantages(rows, {("ep", 0, "s"): -0.5, ("ep", 1, "s"): 0.5})
    assert out["b0"]["advantage"] == pytest.approx(0.4)
    assert out["b1"]["advantage"] == pytest.approx(-0.4)
    assert out["b0"]["critic_advantage"] == 0.0 and out["b0"]["untouched_questions"] == 0


def test_both_terms_are_centred_within_the_position_and_weighted():
    rows = [
        _row("b0", 0, 0, [_q("s", 0.0, touched=True, exam_after=True),
                          _q("u", 0.0, weight=0.5, exam_after=True)], reward=0.6),
        _row("b1", 1, 0, [_q("s", 0.0, touched=True, exam_after=True),
                          _q("u", 0.0, weight=0.5, exam_after=True)], reward=0.2),
    ]
    terminal = {("ep", 0, "u"): 0.4, ("ep", 1, "u"): -0.2}
    out = memory_value_advantages(rows, terminal, critic_weight=1.0)
    # measured: +-0.2; critic: 0.5 * (0.4, -0.2) centred -> +-0.15
    assert out["b0"]["advantage"] == pytest.approx(0.2 + 0.15)
    assert out["b1"]["advantage"] == pytest.approx(-0.2 - 0.15)
    assert sum(r["advantage"] for r in out.values()) == pytest.approx(0.0)
    off = memory_value_advantages(rows, terminal, critic_weight=0.0)
    assert off["b0"]["advantage"] == pytest.approx(0.2)  # weight 0 = question_delta credit


def test_untouched_one_step_changes_telescope_to_the_exam_memory_value():
    # lambda 0 on untouched facts is a decomposition: along a branch, the
    # critic terms of a never-touched fact sum to V(exam memory) - V(first state),
    # so no later write's effect is counted twice.
    values = [0.0, 0.2, -0.1, 0.3]
    rows = [
        _row(f"a{t}", 0, t, [_q("f", v, exam_after=(t == 3), target=0.5)],
             next_row_id=f"a{t + 1}" if t < 3 else "")
        for t, v in enumerate(values)
    ]
    out = memory_value_advantages(rows, {("ep", 0, "f"): 0.45})
    total = sum(out[f"a{t}"]["untouched_td"] for t in range(4))
    assert total == pytest.approx(0.45 - 0.0)
    assert out["a1"]["after_values"] == {"f": pytest.approx(-0.1)}
    assert out["a3"]["after_values"] == {"f": pytest.approx(0.45)}   # the exam memory


def _check_rows(before, after, y, category="old"):
    """One untouched fact per write position, two branches each: cell i = (before, after, y) pairs."""
    from quarl.memsp.writer_critic import memory_value_check_metrics

    rows, results = [], {}
    for i in range(len(y) // 2):
        for b in range(2):
            k = 2 * i + b
            row_id = f"p{i}b{b}"
            rows.append({"row_id": row_id, "group": ("ep", i), "episode_id": "ep", "branch_index": b,
                         "questions": [{"key": "f", "value": before[k], "target": y[k],
                                        "touched": False, "category": category}]})
            results[row_id] = {"after_values": {"f": after[k]}}
    return memory_value_check_metrics(rows, results, {})


def test_check_is_zero_for_a_useless_critic_where_the_old_metric_read_half():
    rng = np.random.default_rng(0)
    n = 20000
    y, before, after = rng.normal(size=(3, n))
    m = _check_rows(before, after, y)
    assert abs(m["critic/check/old/td_outcome_corr"]) < 0.03
    assert m["critic/check/old/after_rank_acc"] == pytest.approx(0.5, abs=0.02)
    assert m["critic/check/old/after_mse_ratio"] > 1.0
    # the removed metric corr(TD, y - V(before)) on the same useless critic (both centred per position)
    c = lambda v: v - np.repeat(v.reshape(-1, 2).mean(1), 2)  # noqa: E731
    assert np.corrcoef(c(after) - c(before), c(y) - c(before))[0, 1] == pytest.approx(0.5, abs=0.03)


def test_check_is_zero_when_a_noisy_before_sits_next_to_a_flat_after():
    # a paired MSE gain would read +1 here; the critic term (-V(before)) is pure noise
    rng = np.random.default_rng(1)
    n = 20000
    y, before = rng.normal(size=(2, n))
    m = _check_rows(before, np.zeros(n), y)
    assert abs(m["critic/check/old/td_outcome_corr"]) < 0.03
    assert np.mean((y - before) ** 2) - np.mean(y ** 2) > 0.9


def test_check_finds_a_perfect_critic_and_its_scale():
    rng = np.random.default_rng(2)
    n = 20000
    before = 0.5 * rng.normal(size=n)
    after = before + 0.4 * rng.normal(size=n)       # what the write changed
    y = after + 0.8 * rng.normal(size=n)            # later writes + exam noise
    m = _check_rows(before, after, y, category="future")
    assert m["critic/check/future/td_outcome_corr"] > 0.3
    assert m["critic/check/future/td_outcome_slope"] == pytest.approx(1.0, abs=0.1)
    assert m["critic/check/future/after_rank_acc"] > 0.6
    assert m["critic/check/future/after_mse_ratio"] < 1.0
    assert m["critic/check/all/cells"] == m["critic/check/future/cells"] == n
    half = _check_rows(0.5 * before, 0.5 * after, y, category="future")
    assert half["critic/check/future/td_outcome_slope"] == pytest.approx(2.0, abs=0.2)  # under-credits


def test_check_categories():
    from quarl.memsp.writer_critic import memory_value_category

    assert memory_value_category({"exam_after": True, "last_evidence_session_index": 3}, 5) == "exam"
    assert memory_value_category({"last_evidence_session_index": 7}, 5) == "future"
    # multi-hop with one half still to come is future
    assert memory_value_category({"first_evidence_session_index": 2, "last_evidence_session_index": 9}, 5) == "future"
    assert memory_value_category({"first_evidence_session_index": 2, "last_evidence_session_index": 4}, 5) == "old"


def test_drift_check_compares_measured_drift_with_the_critic_change_over_the_same_writes():
    from quarl.memsp.writer_critic import memory_value_check_metrics

    rows, terminal = [], {}
    for b, (drift, v_after_storage, v_exam) in enumerate([(-0.5, 0.1, -0.3), (0.0, 0.0, 0.0), (0.25, -0.1, 0.2)]):
        rows.append({"row_id": f"r{b}", "group": ("ep", 1), "episode_id": "ep", "branch_index": b,
                     "questions": [{"key": "q", "value": v_after_storage, "target": 0.0, "touched": False,
                                    "measured_drift": drift}]})
        terminal[("ep", b, "q")] = v_exam
    m = memory_value_check_metrics(rows, {}, terminal)
    assert m["critic/check/drift_cells"] == 3.0
    assert m["critic/check/drift_corr"] > 0.9


def test_missing_after_value_is_skipped_and_counted():
    rows = [
        _row("a0", 0, 0, [_q("f", 0.1)], next_row_id=""),               # next action untrainable
        _row("a1", 1, 0, [_q("f", 0.0, exam_after=True)]),               # its terminal row was trimmed
    ]
    out = memory_value_advantages(rows, {})
    assert out["a0"]["missing_after_values"] == 1 and out["a1"]["missing_after_values"] == 1
    assert out["a0"]["advantage"] == 0.0


def test_duplicate_rows_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        memory_value_advantages([_row("a", 0, 0, []), _row("a", 1, 0, [])], {})


def test_invalid_writes_keep_their_shortfall_but_are_never_reinforced():
    from quarl.memsp.multisession import cap_invalid_writes

    records = [[{"contract_valid": False}, {"contract_valid": True}, {"transaction_rejected": True}]]
    rewards = [[0.9, 0.5, 0.1]]
    components = [[{}, {}, {}]]
    assert cap_invalid_writes(records, rewards, components) == 1
    assert rewards[0] == [pytest.approx(0.3), 0.5, 0.1]   # capped at the others mean (0.5+0.1)/2; 0.1 is below its ceiling (0.7)
    assert components[0][0]["final_reward"] == pytest.approx(0.3)


def test_proposer_row_selection_and_advantage_groups_use_the_same_key():
    from quarl.trainer.ppo.memsp_ray_trainer import proposer_group_uids, qproposer_update_indices

    # one exam of 4 slots: two multi-hop slots (one salvaged as single-hop data), two single-hop
    cands = [
        {"proposer_trainable": True, "slot_qtype": "multi_hop", "qtype": "multi_hop"},
        {"proposer_trainable": True, "slot_qtype": "multi_hop", "qtype": "single_hop", "relabeled": True},
        {"proposer_trainable": True, "slot_qtype": "single_hop", "qtype": "single_hop"},
        {"proposer_trainable": True, "slot_qtype": "single_hop", "qtype": "single_hop"},
    ]
    uids = proposer_group_uids(cands, 4, "ex")
    assert uids[0] == uids[1] != uids[2] == uids[3]
    kept = qproposer_update_indices(cands, qprop_n=4, world_size=2, adv_estimator="grpo")
    groups = {}
    for i in kept:
        groups.setdefault(uids[i], []).append(i)
    assert all(len(rows) >= 2 for rows in groups.values())  # no singleton advantage group
    assert sorted(kept) == [0, 1, 2, 3]


# --- trainer wiring ---------------------------------------------------------


def _value_spec(row_id, branch, questions, final_reward=0.0, invalid=False, terminal=False,
                absolute=1):
    from test_multisession_actor_critic import _spec

    spec = _spec(row_id, "", [q["target"] for q in questions])
    spec["questions"] = [
        {"key": q["key"], "qtype": "single_hop", "evaluation_session_index": q.get("exam", 1),
         "target": q["target"], "touched": q.get("touched", False), "weight": 1.0}
        for q in questions
    ]
    spec["local"] = ({"reason": "terminal_state"} if terminal else
                     {"reason": "question_delta_credit", "final_reward": final_reward,
                      "invalid": invalid})
    spec["record"] = {"action_index": 0, "questions": [], "episode_id": "ep",
                      "branch_index": branch, "absolute_session_index": absolute,
                      "terminal": terminal}
    return spec


class _Critic:
    world_size = 1

    def __init__(self, values, captured):
        self.values, self.captured = values, captured

    def compute_values(self, batch):
        out = torch.zeros(batch.batch["responses"].shape)
        for i, row_id in enumerate(batch.non_tensor_batch["critic_row_id"]):
            for j, value in enumerate(self.values.get(str(row_id), [])):
                out[i, 2 * j + 1] = value          # value at each question's marker
        return DataProto.from_dict(tensors={"values": out * batch.batch["response_mask"]})

    def update_critic(self, batch):
        self.captured["update_rows"] = batch.non_tensor_batch["critic_row_id"].tolist()
        self.captured["returns"] = batch.batch["returns"].clone()
        return DataProto(batch=None, meta_info={"metrics": {"critic/vf_loss": [0.1]}})


class _Actor:
    def __init__(self, captured):
        self.captured = captured

    def update_actor(self, batch):
        self.captured["advantages"] = batch.batch["advantages"].clone()
        return DataProto(batch=None, meta_info={"metrics": {"actor/pg_loss": [0.1]}})


def _authority_trainer():
    from test_multisession_actor_critic import _update_trainer

    trainer = _update_trainer(0)
    trainer.writer_critic_shadow = False
    trainer.writer_critic_replay_ratio = 0.0
    return trainer


def test_writer_advantage_is_measured_credit_plus_the_exam_memory_value_change():
    from test_multisession_actor_critic import _actor_batch

    trainer = _authority_trainer()
    # last write of each branch: q0 touched (measured), q1 untouched (critic)
    q = [{"key": "0", "target": 0.25, "touched": True}, {"key": "1", "target": 0.1}]
    q1 = [{"key": "0", "target": -0.25, "touched": True}, {"key": "1", "target": -0.1}]
    specs = [_value_spec("r0", 0, q, final_reward=0.6), _value_spec("r1", 1, q1, final_reward=0.2)]
    trainer._writer_critic_terminal_specs = [
        _value_spec("t0", 0, [{"key": "1", "target": 0.1}], terminal=True),
        _value_spec("t1", 1, [{"key": "1", "target": -0.1}], terminal=True),
    ]
    captured = {}
    trainer.critic_wg = _Critic({"r0": [0.0, 0.1], "r1": [0.0, 0.0], "t0": [0.3], "t1": [-0.1]}, captured)
    trainer.actor_rollout_wg = _Actor(captured)
    metrics = trainer._update_on_trajectories(_actor_batch(["r1", "r0"]), "writer", {}, critic_batch=specs)
    assert captured["update_rows"] == ["r0", "r1", "t0", "t1"]   # exam memories train the critic
    assert captured["returns"][0, 1].item() == pytest.approx(0.25)  # centred per-fact targets
    # r0: measured +0.2, critic (0.3-0.1)=0.2 vs r1 (-0.1-0)=-0.1 -> centred +0.15
    raw = torch.tensor([-0.2 - 0.15, 0.2 + 0.15])   # actor order r1, r0
    expected = raw / raw.std(unbiased=False)
    assert torch.allclose(captured["advantages"][:, 0], expected, atol=1e-6)
    assert metrics["critic/untouched_questions_per_row"] == 1.0
    assert metrics["critic/missing_after_values_per_row"] == 0.0
    assert metrics["critic/critic_share"] == pytest.approx(0.3 / 0.7)
    assert metrics["critic/check/exam/cells"] == 2.0          # q1 at the exam memory, both branches
    assert "critic/check/exam/after_rank_acc" not in metrics  # statistics need >= 3 cells
    assert "critic/untouched_td_mc_corr" not in metrics       # removed: 0.5 for a useless critic
    assert trainer._writer_critic_terminal_specs == []  # consumed


def test_an_intermediate_exam_uses_its_own_exam_memory():
    from test_multisession_actor_critic import _actor_batch

    trainer = _authority_trainer()
    # write at session 4: q "mid" (exam at 4) untouched, q "late" (exam at 8) untouched
    q = lambda t: [{"key": "mid", "target": t, "exam": 4}, {"key": "late", "target": t, "exam": 8}]  # noqa: E731
    specs = [_value_spec("r0", 0, q(0.1), absolute=4), _value_spec("r1", 1, q(-0.1), absolute=4)]
    specs[0]["next_row_id"], specs[1]["next_row_id"] = "", ""   # next write untrainable
    trainer._writer_critic_terminal_specs = [
        _value_spec("t0", 0, [{"key": "mid", "target": 0.1, "exam": 4}], terminal=True, absolute=4),
        _value_spec("t1", 1, [{"key": "mid", "target": -0.1, "exam": 4}], terminal=True, absolute=4),
    ]
    captured = {}
    trainer.critic_wg = _Critic({"r0": [0.0, 0.0], "r1": [0.0, 0.0], "t0": [0.2], "t1": [-0.2]}, captured)
    trainer.actor_rollout_wg = _Actor(captured)
    metrics = trainer._update_on_trajectories(_actor_batch(["r0", "r1"]), "writer", {}, critic_batch=specs)
    adv = captured["advantages"][:, 0]
    assert adv[0] > 0 > adv[1]                                   # "mid" valued at the session-4 exam memory
    assert metrics["critic/missing_after_values_per_row"] == 1.0  # "late": no next row


def test_invalid_write_is_never_reinforced_by_the_critic_term():
    from test_multisession_actor_critic import _actor_batch

    trainer = _authority_trainer()
    q = [{"key": "1", "target": 0.0}]
    specs = [_value_spec("r0", 0, q, invalid=True), _value_spec("r1", 1, q)]
    trainer._writer_critic_terminal_specs = [
        _value_spec("t0", 0, q, terminal=True), _value_spec("t1", 1, q, terminal=True),
    ]
    captured = {}
    # the rejected write left more room: the critic likes it
    trainer.critic_wg = _Critic({"r0": [0.0], "r1": [0.0], "t0": [0.3], "t1": [-0.3]}, captured)
    trainer.actor_rollout_wg = _Actor(captured)
    trainer._update_on_trajectories(_actor_batch(["r0", "r1"]), "writer", {}, critic_batch=specs)
    adv = captured["advantages"][:, 0]
    assert adv[0].item() == 0.0 and adv[1].item() < 0


def test_shadow_critic_is_fitted_but_the_writer_trains_on_the_branch_baseline():
    from test_multisession_actor_critic import _actor_batch, _update_trainer

    trainer = _update_trainer(warmup_steps=9)      # warm-up must not freeze a shadow writer
    trainer.writer_critic_shadow = True
    trainer.writer_adv_estimator = "grpo"
    trainer.writer_n = 2
    trainer.writer_critic_replay_ratio = 0.0
    trainer.sp_config = type("C", (), {"proposer": type("P", (), {"n": 2, "adv_estimator": "grpo"})()})()
    for key, value in {"gamma": 1.0, "lam": 1.0, "adv_estimator": "grpo", "norm_adv_by_std_in_grpo": True}.items():
        OmegaConf.update(trainer.config, f"algorithm.{key}", value, force_add=True)

    q = [{"key": "0", "target": 0.5, "touched": True}]
    specs = [_value_spec("r0", 0, q, final_reward=1.0), _value_spec("r1", 1, q, final_reward=0.0)]
    batch = _actor_batch(["r0", "r1"])
    batch.batch["token_level_scores"] = torch.tensor([[0.0, 1.0], [0.0, 0.0]])  # measured credit 1 vs 0
    batch.non_tensor_batch["uid"] = np.asarray(["ep::writer_action::0"] * 2, dtype=object)
    captured = {}
    trainer.critic_wg = _Critic({"r0": [0.9], "r1": [-0.9]}, captured)
    trainer.actor_rollout_wg = _Actor(captured)
    metrics = trainer._update_on_trajectories(batch, "writer", {}, critic_batch=specs)
    assert "update_rows" in captured and metrics["critic/shadow"] == 1.0
    adv = captured["advantages"][:, -1]
    assert adv[0] > 0 > adv[1]          # branch-centred measured credit, not the critic's


def test_records_carry_drift_probes_and_evidence_sessions_and_the_dump_holds_after_values(tmp_path):
    import json

    from test_multisession_actor_critic import _critic_trainer, _episode_and_questions

    trainer = _critic_trainer()
    episode, questions, writer_batches = _episode_and_questions()
    scores = [[0.8, 0.6], [0.3, 0.1]]
    components = [[{"reason": "question_delta_credit", "final_reward": 0.5}] * 2] * 2
    records = trainer._writer_critic_records(
        episode, writer_batches, questions, scores, [[True, True]] * 2, components,
        measured_drift={(0, 1, 0): -0.25},   # q0 stored at write 0 of branch 1, probed there
    )
    row = next(r for r in records if r["action_index"] == 1 and r["branch_index"] == 1)
    q0 = next(q for q in row["questions"] if q["question_index"] == 0)
    assert q0["measured_drift"] == -0.25 and q0["last_evidence_session_index"] == 0
    assert all("measured_drift" not in q for r in records if r is not row for q in r["questions"])
    specs, _ = trainer._writer_critic_specs(records)
    spec = next(s for s in specs if s["row_id"] == row["row_id"])
    assert spec["questions"][0]["measured_drift"] == -0.25

    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(tmp_path / "ckpt")}})
    trainer.global_steps = 3
    results = {s["row_id"]: {"advantage": 0.1, "measured_advantage": 0.1, "critic_advantage": 0.0,
                             "untouched_td": 0.0, "after_values": {"0": 0.2}} for s in specs}
    value_rows = [{"row_id": s["row_id"], "group": ("ep", 1),
                   "questions": [{"key": "0", "category": "exam"}, {"key": "1", "category": "exam"}]}
                  for s in specs]
    trainer._dump_writer_critic_rows(specs, [[0.0, 0.0]] * len(specs), results, value_rows)
    lines = [json.loads(line) for line in open(tmp_path / "writer_critic" / "step_0003.jsonl")]
    assert lines[0]["group"] == ["ep", 1]
    assert lines[0]["record"]["questions"][0]["value_after"] == 0.2
    assert lines[0]["record"]["questions"][0]["category"] == "exam"
    assert lines[0]["record"]["questions"][1]["value_after"] is None
