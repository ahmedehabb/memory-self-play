"""2026-10-10 credit and optimization audit: every fix is the default, and each does what it claims."""
import inspect
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from quarl.memsp.live_proposer import choice_option_count
from quarl.memsp.multisession import neutralize_invalid_writes
from quarl.trainer.ppo import memsp_ray_trainer as T
from quarl.trainer.ppo import ssp_ray_trainer as S

ROOT = Path(__file__).resolve().parents[1]


def test_invalid_write_gets_zero_advantage_and_keeps_its_group():
    records = [[{"contract_valid": True}, {"contract_valid": True},
                {"contract_valid": False, "envelope_valid": False}, {"transaction_rejected": True}]]
    rewards = [[0.8, 0.2, 0.9, 0.7]]
    components = [[{"reason": "terminal_causal_return"} for _ in range(4)]]
    assert neutralize_invalid_writes(records, rewards, components) == 2
    assert rewards[0] == pytest.approx([0.8, 0.2, 0.5, 0.5])  # invalid -> mean of the valid branches
    centered = np.asarray(rewards[0]) - np.mean(rewards[0])
    assert centered[2] == pytest.approx(0.0) and centered[3] == pytest.approx(0.0)
    assert centered[0] > 0 > centered[1]  # the valid branches are still compared
    assert components[0][2]["reason"] == "invalid_no_credit"
    every = [[0.3, 0.6]]
    assert neutralize_invalid_writes([[{"contract_valid": False}] * 2], every, [[{}, {}]]) == 0  # nothing valid: unchanged
    assert every == [[0.3, 0.6]]


def test_overflowing_write_is_capped_like_an_invalid_one_and_room_making_is_not():
    # 2026-10-21 (ms24 q4b): a write whose last transaction still overflowed the budget stored what fit and
    # earned for it while the refused rest cost nothing; emitting everything was weakly dominant. Default: such a
    # write is invalid (advantage <= its siblings' mean); a write that made room and fitted keeps its credit.
    from quarl.memsp.multisession import cap_invalid_writes, write_is_invalid
    overflowed = {"contract_valid": True, "overflow": True, "op_failures": {"budget": 3}}
    fitted = {"contract_valid": True, "overflow": False, "op_failures": {}}
    assert write_is_invalid(overflowed) and not write_is_invalid(fitted)
    assert not write_is_invalid(overflowed, overflow_invalid=False)
    records = [[dict(overflowed), dict(fitted), dict(fitted), dict(fitted)]]
    rewards = [[0.9, 0.5, 0.3, 0.4]]
    components = [[{"reason": "question_delta"} for _ in range(4)]]
    assert cap_invalid_writes(records, rewards, components) == 1
    assert rewards[0] == pytest.approx([0.4, 0.5, 0.3, 0.4])  # capped at the other branches' mean
    assert components[0][0]["reason"] == "overflow_capped_at_branch_mean"
    rewards = [[0.9, 0.5, 0.3, 0.4]]
    assert cap_invalid_writes(records, rewards, [[{} for _ in range(4)]], overflow_invalid=False) == 0  # opt-out
    assert rewards[0] == pytest.approx([0.9, 0.5, 0.3, 0.4])
    low = [[0.2, 0.5, 0.3, 0.4]]  # an overflowing write that scored below its siblings keeps its shortfall
    assert cap_invalid_writes(records, low, [[{} for _ in range(4)]]) == 0 and low[0][0] == pytest.approx(0.2)
    neutral = [[0.9, 0.5, 0.3, 0.4]]
    assert neutralize_invalid_writes(records, neutral, [[{} for _ in range(4)]]) == 1
    assert neutral[0][0] == pytest.approx(0.4)


def _batch(rewards, lengths, uids, width=60):
    mask = torch.zeros(len(rewards), width)
    scores = torch.zeros(len(rewards), width)
    for i, (r, n) in enumerate(zip(rewards, lengths)):
        mask[i, :n] = 1
        scores[i, n - 1] = r
    return scores, mask, np.asarray(uids, dtype=object)


def test_reinforce_whitening_flipped_rejected_proposals_and_batch_std_does_not():
    from verl.trainer.ppo import core_algos
    # group a: two rejected proposals (0, long outputs); group b: right answer short, wrong answer long
    scores, mask, uids = _batch([0.0, 0.0, 1.0, 0.0], [50, 50, 5, 50], ["a", "a", "b", "b"])
    old, _ = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(scores, mask, uids)
    assert float(old[0, 0]) > 0  # a rejected proposal ends with a positive advantage
    new, _ = core_algos.compute_grpo_outcome_advantage(scores, mask, uids, norm_adv_by_std_in_grpo=False)
    new, _ = S.scale_advantages_by_batch_std(new, mask)
    assert float(new[0, 0]) == pytest.approx(0.0) and float(new[2, 0]) > 0 > float(new[3, 0])
    src = inspect.getsource(S.SSPRayPPOTrainer._update_on_trajectories)
    assert 'getattr(self, "qprop_adv_norm", "batch_std") == "batch_std"' in src and 'adv_estimator = "grpo"' in src


def test_choice_questions_are_detected_by_option_not_by_copy():
    assert choice_option_count("Which came first, Joan's trip to Japan or her first marathon?", "her trip to Japan") == 2
    assert choice_option_count("Which came first, the move, the race, or the wedding?", "the race") == 3
    assert choice_option_count("What did Joan buy?", "a kayak") == 0
    assert choice_option_count("What did Ilse plant, tomatoes or basil?", "tomatoes, basil and a lemon tree") == 0


def test_role_first_minibatch_metrics_are_logged():
    src = inspect.getsource(S.SSPRayPPOTrainer._update_on_trajectories)
    assert 'first_values[f"{_key}_first"]' in src
    # reduce_metrics replaces each list with its mean in place: the first value
    # must be read before it (ms16 v24 logged the mean as "_first")
    assert src.index('first_values[f"{_key}_first"]') < src.index("reduce_metrics(actor_output")
    assert 'first_values[f"{_key}_last"]' in src


def test_reduce_metrics_mutates_its_input():
    from verl.utils.metric import reduce_metrics

    metrics = {"actor/ppo_kl": [1.0, 3.0]}
    reduce_metrics(metrics)
    assert metrics["actor/ppo_kl"] == 2.0


def test_every_fix_is_the_default_in_code():
    src = inspect.getsource(T)
    for text in (
        'episode_cfg.get("search_proposer_gates", "correctness")',
        'm7.get("all_wrong_neutral", True)',
        'episode_cfg.get("writer_informative_questions", True)',
        'episode_cfg.get("writer_invalid_no_credit", True)',
        'episode_cfg.get("writer_overflow_invalid", True)',  # 10-21: still-overflowing writes are invalid
        'm7.get("adv_norm", "batch_std")',
        'm7.get("choice_chance_correction", True)',
        '"role_update_order", ["solver", "qproposer", "writer"]',
        'mcfg.get("writer_adv_norm", "batch_std")',
        'mcfg.get("writer_adv_clip", 5.0)',  # 10-13: robust writer advantage scale + clip
        'episode_cfg.get("writer_return_gamma", 0.5)',  # 10-13: discounted return over later measured credits
    ):
        assert text in src, text
    # the return is the question_delta path's only; memory_value keeps its critic
    assert 'if writer_credit == "question_delta" else 0.0' in src
    # the GRPO writer path (ssp trainer) and the memory_value path
    # (_writer_critic_update) share one normalizer; module sources, because
    # per-method getsource reads stale line offsets while the file is edited
    assert src.count("robust_writer_advantages(") == 1
    assert inspect.getsource(S).count("robust_writer_advantages(") == 1


def test_every_fix_is_the_default_in_the_composed_config(monkeypatch):
    from hydra import compose, initialize_config_dir
    verl = Path(inspect.getfile(__import__("verl"))).parent
    monkeypatch.setenv("VERL_CONFIG_DIR", str(verl / "trainer" / "config"))
    with initialize_config_dir(config_dir=str(ROOT / "quarl" / "config"), version_base=None):
        cfg = compose(config_name="rl_config")
    assert list(cfg.actor_rollout_ref.actor.optim.betas) == [0.0, 0.999]
    assert list(cfg.memsp.role_update_order) == ["solver", "qproposer", "writer"]
    ms, m7 = cfg.memsp.multi_session, cfg.memsp.m7
    assert ms.search_proposer_gates == "correctness" and list(ms.gate_v_qtypes) == ["multi_hop"]
    assert list(ms.correctness_gate_qtypes) == ["single_hop", "temporal", "multi_hop"]
    assert list(ms.gate_adjudication_qtypes) == ["multi_hop"]  # 2026-10-12 (user): list golds under the strict judge
    assert ms.multihop_one_session_check is True  # 2026-10-12: per hop (user: a hop is a span)
    assert ms.one_hop_relabel_min_correct == 2  # 2026-10-13: majority of a hop's readers, not one guess
    assert ms.writer_informative_questions and ms.writer_invalid_no_credit
    assert ms.writer_overflow_invalid  # 10-21
    assert m7.all_wrong_neutral and m7.choice_chance_correction and m7.adv_norm == "batch_std"
    assert cfg.memsp.writer_adv_norm == "batch_std" and float(cfg.memsp.writer_adv_clip) == 5.0
    assert ms.writer_credit == "question_delta" and float(ms.writer_return_gamma) == 0.5  # 10-13


def test_every_fix_is_the_default_in_the_launcher():
    train = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    for text in (
        "search_proposer_gates=${MULTI_SESSION_SEARCH_PROPOSER_GATES:-correctness}",
        "memsp.m7.all_wrong_neutral=${QPROP_ALL_WRONG_NEUTRAL:-true}",
        "writer_informative_questions=${MULTI_SESSION_WRITER_INFORMATIVE_QUESTIONS:-true}",
        "writer_invalid_no_credit=${MULTI_SESSION_WRITER_INVALID_NO_CREDIT:-true}",
        "writer_overflow_invalid=${MULTI_SESSION_WRITER_OVERFLOW_INVALID:-true}",
        "memsp.m7.adv_norm=${QPROP_ADV_NORM:-batch_std}",
        "memsp.m7.choice_chance_correction=${QPROP_CHOICE_CHANCE_CORRECTION:-true}",
        "++actor_rollout_ref.actor.optim.betas=${ADAM_BETAS:-[0.0,0.999]}",
        "ROLE_UPDATE_ORDER=${ROLE_UPDATE_ORDER:-'[solver,qproposer,writer]'}",
        "gate_adjudication_qtypes=${MULTI_SESSION_GATE_ADJUDICATION_QTYPES:-[multi_hop]}",
        "multihop_one_session_check=${MULTI_SESSION_MULTIHOP_ONE_SESSION_CHECK:-true}",
        "one_hop_relabel_min_correct=${MULTI_SESSION_ONE_HOP_RELABEL_MIN_CORRECT:-2}",
        "memsp.writer_adv_clip=${WRITER_ADV_CLIP:-5.0}",
        "memsp.multi_session.writer_return_gamma=${MULTI_SESSION_WRITER_RETURN_GAMMA:-0.5}",
    ):
        assert text in train, text


def test_role_rows_are_shuffled_before_the_optimizer_split():
    from tensordict import TensorDict
    from verl import DataProto

    from quarl.worker.fsdp_worker import shuffle_role_rows
    rows = torch.arange(12).unsqueeze(-1)
    data = DataProto(batch=TensorDict({"x": rows.clone()}, batch_size=[12]),
                     non_tensor_batch={"tag": np.arange(12)})
    shuffle_role_rows(data, outer_step=7, role="solver", rank=0)
    order = data.batch["x"].squeeze(-1).tolist()
    assert sorted(order) == list(range(12)) and order != list(range(12))  # a permutation, not the original order
    assert data.non_tensor_batch["tag"].tolist() == order  # tensors and non-tensors stay aligned
    again = DataProto(batch=TensorDict({"x": rows.clone()}, batch_size=[12]), non_tensor_batch={"tag": np.arange(12)})
    shuffle_role_rows(again, outer_step=7, role="solver", rank=0)
    assert again.batch["x"].squeeze(-1).tolist() == order  # deterministic per (step, role, rank)


def test_actor_optimizer_config_stays_mapping_like_the_worker(monkeypatch):
    """The FSDP worker passes actor.optim through as a mapping, including betas.

    It deliberately does not instantiate FSDPOptimizerConfig: this pinned veRL
    dataclass has no ``betas`` field even though its worker's AdamW construction
    reads ``optim_config.get("betas", ...)``.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    verl = Path(inspect.getfile(__import__("verl"))).parent
    monkeypatch.setenv("VERL_CONFIG_DIR", str(verl / "trainer" / "config"))
    with initialize_config_dir(config_dir=str(ROOT / "quarl" / "config"), version_base=None):
        cfg = compose(config_name="rl_config", overrides=["++actor_rollout_ref.actor.optim.betas=[0.0,0.999]"])
    optim = cfg.actor_rollout_ref.actor.optim
    assert OmegaConf.is_config(optim)
    assert list(optim.get("betas", (0.9, 0.999))) == [0.0, 0.999]


def test_episodes_are_bounded_to_what_the_exam_covers():
    """2026-10-10: 8 slots per written session, cap 96 -> at most 12 writes per episode, so no write is starved."""
    from types import SimpleNamespace
    trainer = object.__new__(T.MemSPRayTrainer)
    trainer.terminal_proposer_slots_per_session, trainer.terminal_proposer_max_slots = 8, 96
    assert trainer._max_examined_writes() == 12
    assert trainer._covered_horizon(0, 28) == 12   # a 29-write full-conversation episode becomes 12 writes
    assert trainer._covered_horizon(0, 9) == 0     # 10 writes: kept whole
    assert trainer._covered_horizon(8, 28) == 8    # bounded horizons that fit are unchanged
    assert trainer._covered_horizon(16, 28) == 12
    trainer.multi_session_horizons = [0, 4, 8]
    trainer.multi_session_full_prefix_from_depth = 0.6
    trainer.stream_sessions = {"c": list(range(30))}
    extras = [{"stream_id": "c", "k": 28}, {"stream_id": "c", "k": 5}, {"stream_id": "c", "k": 5}]
    assert trainer._episode_horizons(extras, 0) == [12, 8, 4]  # bounded horizons rotate by batch slot
    for horizon, extra in zip(trainer._episode_horizons(extras, 0), extras):
        written = extra["k"] + 1 if horizon == 0 else min(horizon, extra["k"] + 1)
        assert 8 * written <= 96
    trainer.terminal_proposer_slots_per_session = 0  # legacy fixed exam: no bound
    assert trainer._max_examined_writes() == 0 and trainer._covered_horizon(0, 28) == 0


def test_per_write_coverage_metrics():
    from quarl.memsp.multisession import written_session_coverage
    qs = [{"evidence_ids": ["s3:1"]}, {"evidence_ids": ["s3:4", "s5:2"]}, {"evidence_ids": ["s1:1"]}]
    m = written_session_coverage(qs, ["s3", "s4", "s5"])
    assert m["memsp/coverage/written_sessions"] == 3.0
    assert m["memsp/coverage/questions_per_written_session"] == pytest.approx(1.0)  # s3: 2, s4: 0, s5: 1
    assert m["memsp/coverage/unexamined_write_share"] == pytest.approx(1 / 3)


def test_exam_density_is_the_default():
    src = inspect.getsource(T)
    assert 'episode_cfg.get("proposer_slots_per_written_session", 8)' in src
    train = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "proposer_slots_per_written_session=${MULTI_SESSION_PROPOSER_SLOTS_PER_SESSION:-8}" in train
    assert "proposer_slots_per_written_session: 8" in (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()


def test_critic_value_region_fits_scaled_exams():
    """ms16 a1 died on a 4121-token value region with the old 4096 cap (exams scale with the horizon)."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cfg = (root / "quarl/config/rl_config.yaml").read_text()
    launcher = (root / "examples/memsp/train_s4_scratch.sh").read_text()
    assert "writer_critic_max_response_length: 8192" in cfg
    assert "WRITER_CRITIC_MAX_RESPONSE_LENGTH=${WRITER_CRITIC_MAX_RESPONSE_LENGTH:-8192}" in launcher
    assert 'episode_cfg.get("writer_critic_max_response_length", 8192)' in inspect.getsource(T)
