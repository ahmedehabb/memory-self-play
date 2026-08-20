"""Static contracts for the production MemSP launcher."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_LAUNCHER = REPO_ROOT / "examples" / "memsp" / "train_s4_scratch.sh"
OVERFIT_LAUNCHER = REPO_ROOT / "scripts" / "launch_overfit_ladder.sh"


def test_search_budget_derives_rollout_horizon_with_answer_recovery():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "MAX_TURNS=$(( MAX_SEARCH_CALLS + 2 ))" in launcher
    assert "MAX_TURNS != MAX_SEARCH_CALLS + 2" in launcher
    assert "FATAL: rollout/search budget mismatch" in launcher
    assert "readonly MAX_SEARCH_CALLS MAX_TURNS" in launcher
    assert (
        "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS}"
        in launcher
    )
    assert "MAX_TURNS=4" not in launcher


def test_default_proposer_supply_has_no_implicit_oversampling():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "QPROP_N=${QPROP_N:-16}" in launcher
    assert "QPROP_N=${QPROP_N:-24}" not in launcher


def test_verification_does_not_inherit_solver_grpo_rollout_count():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "ROLLOUT_N=${ROLLOUT_N:-4}" in launcher
    assert "VERIFICATION_ROLLOUT_N=${VERIFICATION_ROLLOUT_N:-1}" in launcher
    assert "readonly VERIFICATION_ROLLOUT_N VERIFICATION_TEMPERATURE" in launcher
    assert (
        "memsp.m7.verification_rollout_n=${VERIFICATION_ROLLOUT_N}"
        in launcher
    )
    assert (
        "memsp.m7.verification_temperature=${VERIFICATION_TEMPERATURE}"
        in launcher
    )


def test_launcher_uses_standard_sglang_backend():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "actor_rollout_ref.rollout.name=sglang \\" in launcher
    assert "actor_rollout_ref.rollout.name=sglang_async" not in launcher
    assert "ROLLOUT_TP=${ROLLOUT_TP:-2}" in launcher


def test_overfit_ladder_disables_only_historical_novelty_gate_by_default():
    launcher = OVERFIT_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "ENABLE_GATE_D=${ENABLE_GATE_D:-false}" in launcher
    assert "memsp.gates.enable_gate_d=${ENABLE_GATE_D}" in launcher
    assert "memsp.m7.enable_solver_verification=true" in launcher
    assert "memsp.m7.enable_gate_mh=true" in launcher
    assert "enable_gate_d: false" in config


def test_overfit_ladder_uses_exact_small_batch_role_balance():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    ladder = OVERFIT_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-4}" in train_launcher
    assert "memsp.role_optimizer_steps=${ROLE_OPTIMIZER_STEPS}" in train_launcher
    assert "role_optimizer_steps_writer: 4" in config
    assert "role_optimizer_steps_solver: 4" in config
    assert "role_optimizer_steps_qproposer: 4" in config
    assert "ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-1}" in ladder


def test_writer_temperature_is_independent_from_proposer_temperature():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    ladder = OVERFIT_LAUNCHER.read_text(encoding="utf-8")

    assert "WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-null}" in train_launcher
    assert "memsp.writer_temperature=${WRITER_TEMPERATURE}" in train_launcher
    assert "WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-0.5}" in ladder


def test_actor_lr_warmup_is_launch_controlled():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-5}" in launcher
    assert (
        "actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP_STEPS}"
        in launcher
    )
    assert "actor_rollout_ref.actor.optim.lr_warmup_steps=5" not in launcher
