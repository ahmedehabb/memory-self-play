"""Static contracts for the production MemSP launcher."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_LAUNCHER = REPO_ROOT / "examples" / "memsp" / "train_s4_scratch.sh"
OVERFIT_LAUNCHER = REPO_ROOT / "scripts" / "launch_overfit_ladder.sh"
SMOKE_LAUNCHER = REPO_ROOT / "scripts" / "launch_smoke_gate.sh"
INFERENCE_LAUNCHER = REPO_ROOT / "scripts" / "launch_inference_audit.sh"
REAL_TRAINING_LAUNCHER = REPO_ROOT / "scripts" / "launch_real_training.sh"
FIXED_BANK_DIAGNOSTIC_LAUNCHER = REPO_ROOT / "scripts" / "run_fixed_bank_diagnostic.sh"
ZERO_SHOT_EVAL = REPO_ROOT / "examples" / "memsp" / "eval_zero_shot.py"
PREFIX_CACHE_BUILDER = REPO_ROOT / "examples" / "memsp" / "build_prefix_cache.py"
STAGE2_DATASET_BUILDER = REPO_ROOT / "examples" / "memsp" / "build_stage2_dataset.py"
V34_LAUNCHER = REPO_ROOT / "outputs" / ".launch_v34_gate_reward_novelty_fixes.sh"


def test_checkpoint_load_contents_defaults_to_full_resume():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "CHECKPOINT_LOAD_CONTENTS=${CHECKPOINT_LOAD_CONTENTS:-'[model,optimizer,extra]'}" in launcher
    assert "actor_rollout_ref.actor.checkpoint.load_contents=${CHECKPOINT_LOAD_CONTENTS}" in launcher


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


def test_training_seed_is_explicit_and_overridable():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "DATA_SEED=${DATA_SEED:-1}" in launcher
    assert "+data.seed=${DATA_SEED}" in launcher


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
    assert "SGLANG_MAX_RUNNING_REQUESTS=${SGLANG_MAX_RUNNING_REQUESTS:-128}" in launcher


def test_actor_gradient_checkpointing_is_a_launcher_switch_defaulting_on():
    # 2026-10-15 update-path memory benchmark: activation checkpointing stays the
    # memory-safe default; ACTOR_GRADIENT_CHECKPOINTING=False is the measured arm.
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "ACTOR_GRADIENT_CHECKPOINTING=${ACTOR_GRADIENT_CHECKPOINTING:-True}" in launcher
    assert (
        "actor_rollout_ref.model.enable_gradient_checkpointing=${ACTOR_GRADIENT_CHECKPOINTING}"
        in launcher
    )
    assert "actor_rollout_ref.model.enable_gradient_checkpointing=True" not in launcher


def test_throughput_defaults_pack_all_policy_passes_and_size_kv_by_gpu():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-True}" in launcher
    assert "actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}" in launcher
    assert "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ}" in launcher
    assert "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ}" in launcher
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU" in launcher
    assert launcher.count(
        "log_prob_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU"
    ) == 2
    assert "_memsp_gpu_mem_mib >= 120000" in launcher
    assert "PPO_MAX_TOKEN_LEN_PER_GPU=32768" in launcher
    assert "ROLLOUT_GPU_MEM_UTIL=0.35" in launcher
    assert "ROLLOUT_GPU_MEM_UTIL=0.20" in launcher
    assert "gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}" in launcher
    assert "ROLLOUT_MAX_BATCHED_TOKENS=65536" in launcher
    assert "ROLLOUT_MAX_BATCHED_TOKENS=32768" in launcher
    assert "max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS}" in launcher
    assert "QPROP_VERIFICATION_BATCH_SIZE=${QPROP_VERIFICATION_BATCH_SIZE:-128}" in launcher
    assert "cross_episode_batching: true" in config
    assert "memory_commit_workers: 16" in config
    assert "MULTI_SESSION_MEMORY_COMMIT_WORKERS=${MULTI_SESSION_MEMORY_COMMIT_WORKERS:-16}" in launcher


def test_memory_value_mode_enables_a_shadow_8b_critic_worker():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "MULTI_SESSION_WRITER_CREDIT=${MULTI_SESSION_WRITER_CREDIT:-question_delta}" in launcher
    assert 'if [[ "$MULTI_SESSION_WRITER_CREDIT" == memory_value ]]; then' in launcher
    assert "CRITIC_ENABLE=true" in launcher
    assert "CRITIC_PATH=${CRITIC_PATH:-$ACTOR_PATH}" in launcher         # the actor's own 8B
    assert "CRITIC_OFFLOAD=${CRITIC_OFFLOAD:-False}" in launcher
    assert "WRITER_CRITIC_SHADOW=${WRITER_CRITIC_SHADOW:-true}" in launcher
    assert (
        'if [[ "$WRITER_CRITIC_SHADOW" != true && "$MULTI_SESSION_WRITER_CREDIT" == memory_value ]]; then'
    ) in launcher
    assert "WRITER_ADV_ESTIMATOR=actor_critic" in launcher
    assert "critic.enable=${CRITIC_ENABLE}" in launcher
    assert "critic.model.path=${CRITIC_PATH}" in launcher
    assert "critic.optim.lr=${CRITIC_LEARNING_RATE}" in launcher
    assert "critic.use_dynamic_bsz=${USE_DYNAMIC_BSZ}" in launcher
    # 2026-10-10: no value clipping by default (it blocked 25-31% of value tokens early in ms16 a1)
    assert "critic.cliprange_value=${CRITIC_CLIPRANGE_VALUE:-100.0}" in launcher
    assert "memsp.multi_session.writer_critic_weight=${WRITER_CRITIC_WEIGHT}" in launcher
    assert "memsp.multi_session.writer_credit=${MULTI_SESSION_WRITER_CREDIT}" in launcher
    assert "memsp.writer_adv_estimator=${WRITER_ADV_ESTIMATOR}" in launcher
    for removed in ("writer_critic_lambda", "writer_critic_window", "writer_critic_causal_only",
                    "writer_critic_terminal_bootstrap", "writer_critic_untouched_weight"):
        assert removed not in launcher

def test_role_actions_default_to_equal_sequence_weight():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert (
        "LOSS_AGG_MODE=${LOSS_AGG_MODE:-seq-mean-token-mean}" in launcher
    )
    assert "LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}" not in launcher


def test_overfit_ladder_keeps_non_parity_writer_gate_disabled_by_default():
    launcher = OVERFIT_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "memsp.m7.enable_solver_verification=true" in launcher
    assert "ENABLE_GATE_MH=${ENABLE_GATE_MH:-true}" in launcher
    assert "memsp.m7.enable_gate_mh=${ENABLE_GATE_MH}" in launcher
    # 2026-09-15: cross-step Gate D removed entirely per explicit user
    # direction; only same-step semantic dedup remains, off by default
    # until validated by a real hillclimb run.
    assert "same_step_semantic_dedup: false" in config


def test_deleted_gates_b_and_c_are_not_configured_anywhere():
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    for launcher in (OVERFIT_LAUNCHER, TRAIN_LAUNCHER):
        text = launcher.read_text(encoding="utf-8")
        assert "gate_b_hard_reject" not in text and "gate_c_hard_reject" not in text
    assert "gate_b_hard_reject:" not in config and "gate_c_hard_reject:" not in config


def test_overfit_ladder_uses_exact_small_batch_role_balance():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    ladder = OVERFIT_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-1}" in train_launcher  # 2026-10-12 o1 default
    assert "memsp.role_optimizer_steps=${ROLE_OPTIMIZER_STEPS}" in train_launcher
    assert "role_optimizer_steps_writer: 1" in config
    assert "role_optimizer_steps_solver: 1" in config
    assert "role_optimizer_steps_qproposer: 1" in config
    assert "ROLE_OPTIMIZER_STEPS_SOLVER=${ROLE_OPTIMIZER_STEPS_SOLVER:-$ROLE_OPTIMIZER_STEPS}" in train_launcher
    assert "LEARNING_RATE=${LEARNING_RATE:-4e-6}" in train_launcher
    assert "ROLE_UPDATE_ORDER=${ROLE_UPDATE_ORDER:-'[solver,qproposer,writer]'}" in train_launcher  # 10-10: tightest trust region first
    assert "role_update_order: [solver, qproposer, writer]" in config
    assert "ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-1}" in ladder


def test_writer_temperature_is_independent_from_proposer_temperature():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    ladder = OVERFIT_LAUNCHER.read_text(encoding="utf-8")

    assert "WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-null}" in train_launcher
    assert "memsp.writer_temperature=${WRITER_TEMPERATURE}" in train_launcher
    assert "WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-0.3}" in ladder


def test_difficulty_success_threshold_is_launch_controlled_and_legacy_by_default():
    """2026-09-29: the proposer difficulty reward's per-branch success
    threshold must be reachable from the launcher and default to the legacy
    mean-F1 behaviour so no in-flight arm changes."""
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    assert (
        "QPROP_DIFFICULTY_SUCCESS_THRESHOLD=${QPROP_DIFFICULTY_SUCCESS_THRESHOLD:-0.0}"
        in train_launcher
    )
    assert (
        "memsp.m7.difficulty_success_threshold=${QPROP_DIFFICULTY_SUCCESS_THRESHOLD}"
        in train_launcher
    )
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    assert "difficulty_success_threshold: 0.0" in config


def test_answer_form_gate_and_clause_answers_are_launch_controlled():
    """2026-09-29: the temporal answer-form hard reject and the single-hop
    clause-answer prompt variant are opt-in per arm and off by default."""
    real = REAL_TRAINING_LAUNCHER.read_text(encoding="utf-8")
    assert (
        "${ANSWER_FORM_HARD_REJECT_QTYPES:+memsp.m7.answer_form_hard_reject_qtypes="
        "${ANSWER_FORM_HARD_REJECT_QTYPES}}" in real
    )
    assert 'memsp.m7.single_hop_clause_answers="${PROPOSER_CLAUSE_ANSWERS:-false}"' in real
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    assert "answer_form_hard_reject_qtypes: []" in config
    assert "single_hop_clause_answers: false" in config


def test_sampling_truncation_and_validation_solver_temperature_are_launch_controlled():
    """2026-09-29: top_p/top_k for sampled generation and the validation solver
    temperature are launcher knobs whose defaults keep the historical behaviour."""
    train = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    assert "ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}" in train
    assert "ROLLOUT_TOP_K=${ROLLOUT_TOP_K:--1}" in train
    assert "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P}" in train
    assert "actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K}" in train
    assert "VALIDATION_SOLVER_TEMPERATURE=${VALIDATION_SOLVER_TEMPERATURE:-0.0}" in train
    assert "memsp.validation_solver_temperature=${VALIDATION_SOLVER_TEMPERATURE}" in train
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    assert "validation_solver_temperature: 0.0" in config


def test_prefix_refresh_has_no_review_or_recovery_knob():
    """Prefix candidates must come from the ordinary one-pass writer policy."""
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert "PREFIX_REFRESH_REVIEW" not in train_launcher
    assert "prefix_refresh_review" not in config
    assert "WRITER_REVIEW_PASSES" not in train_launcher
    assert "WRITER_REVIEW_TEMPERATURE" not in train_launcher


def test_fresh_writer_runs_keep_native_thinking_explicitly_enabled():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    # 2026-09-29: the switch is removed entirely; thinking is always on and no
    # launcher, config key or prompt builder can append /no_think.
    assert "WRITER_NATIVE_THINKING" not in train_launcher
    assert "writer_native_thinking:" not in config


def test_standalone_writer_tools_use_system_data_split_without_schema_forcing():
    sources = [
        path.read_text(encoding="utf-8")
        for path in (PREFIX_CACHE_BUILDER, STAGE2_DATASET_BUILDER, ZERO_SHOT_EVAL)
    ]

    for source in sources:
        assert "WRITER_STATIC_RULES" in source
        # 2026-10-13: the data message comes from writer_task_prompt (it adds the
        # room for this write), never from formatting the template by hand.
        assert "writer_task_prompt(" in source
        assert "WRITER_TASK_TEMPLATE.format(" not in source
        assert "writer_ops_messages(" in source
        assert "WRITER_OPS_TEMPLATE.format(" not in source
        assert "writer_update_guidance_text(False)" not in source
    assert "WRITER_OPS_JSON_SCHEMA" not in sources[-1]
    assert "response_format" not in sources[-1]


def test_inference_audit_restores_writer_length_and_runs_multihop_gate():
    inference = INFERENCE_LAUNCHER.read_text(encoding="utf-8")
    smoke = SMOKE_LAUNCHER.read_text(encoding="utf-8")

    assert "export INFERENCE_ONLY=true" in inference
    assert "export SAVE_FREQ=0" in inference
    assert "export WRITER_MAX_NEW_TOKENS=${WRITER_MAX_NEW_TOKENS:-6144}" in inference
    assert "export ENABLE_GATE_MH=${ENABLE_GATE_MH:-true}" in inference
    assert 'memsp.m7.enable_gate_mh="${ENABLE_GATE_MH:-false}"' in smoke


def test_real_training_preserves_per_attempt_ray_crash_evidence():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    launcher = REAL_TRAINING_LAUNCHER.read_text(encoding="utf-8")

    assert "RAY_NUM_CPUS=${RAY_NUM_CPUS:-null}" in train_launcher
    assert "ray_init.num_cpus=${RAY_NUM_CPUS}" in train_launcher
    assert "len(os.sched_getaffinity(0))" in launcher
    assert "export RAY_NUM_CPUS=16" in launcher
    # Keep the Ray root short enough for its derived plasma-store AF_UNIX
    # socket path (107-byte limit); the run name is preserved separately in
    # RAY_DIAGNOSTIC_DIR.
    assert "RAY_TMPDIR=${TMPDIR:-/tmp}/sr$$" in launcher
    assert "RAY_DIAGNOSTIC_DIR=${SSP_OUTPUT_ROOT:-$CANONICAL_REPO/outputs}/ray_diagnostics/$RUN_NAME" in launcher
    assert "unset RAY_ADDRESS" in launcher
    assert 'cp -a "$ray_session/logs" "$ray_target/"' in launcher
    assert "ALLOCATION_LOCK_ROOT=${SSP_OUTPUT_ROOT:-$CANONICAL_REPO/outputs}/hourly_monitor/allocation_locks" in launcher
    assert 'ALLOCATION_LOCK=$ALLOCATION_LOCK_ROOT/$SLURM_JOB_ID.lockdir' in launcher
    assert 'if ! mkdir "$ALLOCATION_LOCK"' in launcher
    assert 'rmdir "$ALLOCATION_LOCK"' in launcher


def test_real_training_no_longer_overrides_prefix_refresh_candidates():
    launcher = REAL_TRAINING_LAUNCHER.read_text(encoding="utf-8")

    assert "export PREFIX_REFRESH_N_CANDIDATES" not in launcher
    assert "export PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS" not in launcher
    assert "export PREFIX_REFRESH_CHALLENGER_ATTEMPTS" not in launcher


def test_train_launcher_prefix_refresh_bootstrap_and_challenger_defaults():
    train_launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert (
        "PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS="
        "${PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS:-3}" in train_launcher
    )
    assert (
        "PREFIX_REFRESH_CHALLENGER_ATTEMPTS="
        "${PREFIX_REFRESH_CHALLENGER_ATTEMPTS:-1}" in train_launcher
    )
    assert (
        "memsp.prefix_refresh.bootstrap_max_attempts="
        "${PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS}" in train_launcher
    )
    assert (
        "memsp.prefix_refresh.challenger_attempts="
        "${PREFIX_REFRESH_CHALLENGER_ATTEMPTS}" in train_launcher
    )
    assert "PREFIX_REFRESH_N_CANDIDATES=${PREFIX_REFRESH_N_CANDIDATES" not in train_launcher


def test_smoke_gate_and_ladder_no_longer_override_prefix_refresh_candidates():
    smoke = SMOKE_LAUNCHER.read_text(encoding="utf-8")
    ladder = OVERFIT_LAUNCHER.read_text(encoding="utf-8")

    assert "export PREFIX_REFRESH_N_CANDIDATES" not in smoke
    assert "export PREFIX_REFRESH_N_CANDIDATES" not in ladder


def test_fixed_bank_diagnostic_requires_ckpt_and_memory_snapshot(tmp_path):
    import subprocess

    result = subprocess.run(
        ["bash", str(FIXED_BANK_DIAGNOSTIC_LAUNCHER), "run_name"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "usage:" in result.stderr

    missing_ckpt = tmp_path / "no_such_ckpt"
    fixed_memory = tmp_path / "step_0000_memory.json"
    fixed_memory.write_text("{}", encoding="utf-8")
    result = subprocess.run(
        ["bash", str(FIXED_BANK_DIAGNOSTIC_LAUNCHER), "run_name",
         str(missing_ckpt), str(fixed_memory)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "CKPT_DIR does not exist" in result.stderr

    real_ckpt = tmp_path / "ckpt"
    real_ckpt.mkdir()
    missing_memory = tmp_path / "no_such_memory.json"
    result = subprocess.run(
        ["bash", str(FIXED_BANK_DIAGNOSTIC_LAUNCHER), "run_name",
         str(real_ckpt), str(missing_memory)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "FIXED_MEMORY_JSON does not exist" in result.stderr


def test_fixed_bank_diagnostic_sets_val_only_resume_and_fixed_memory_path():
    launcher = FIXED_BANK_DIAGNOSTIC_LAUNCHER.read_text(encoding="utf-8")

    assert "export VAL_ONLY=True" in launcher
    assert "export RESUME_MODE=resume_path" in launcher
    assert "export RESUME_FROM_PATH" in launcher
    assert "export VALIDATION_FIXED_MEMORY_PATH" in launcher
    assert 'exec bash "$SCRIPT_DIR/launch_real_training.sh"' in launcher


def test_zero_shot_eval_reuses_current_role_protocols():
    evaluator = ZERO_SHOT_EVAL.read_text(encoding="utf-8")

    assert "SOLVER_SEARCH_TEMPLATE = MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE" in evaluator
    assert "solver_search_messages(" in evaluator
    assert "parse_and_validate_writer_operations(" in evaluator
    assert "writer_review_messages(" not in evaluator
    assert 'draft_ops, draft_diagnostics, "normal_policy"' in evaluator
    assert 'p.add_argument("--source-ledger-topk", type=int, default=4' in evaluator
    assert 'include_bound_question_query' not in evaluator


def test_actor_lr_warmup_is_launch_controlled():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    assert "LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-5}" in launcher
    assert (
        "actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP_STEPS}"
        in launcher
    )
    assert "actor_rollout_ref.actor.optim.lr_warmup_steps=5" not in launcher


def test_h100_actor_offload_is_launch_controlled():
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")

    # false is the proven default (2026-09-04): v4/v5 real training only
    # succeeded on shared 256G-cgroup nodes with offload off (params/Adam
    # state resident on GPU); offload=true silently OOM'd the writer update
    # via the host-memory cgroup, confirmed live the same day.
    assert "ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-false}" in launcher
    assert "ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-false}" in launcher
    assert "ACTOR_FSDP_OFFLOAD_POLICY=${ACTOR_FSDP_OFFLOAD_POLICY:-false}" in launcher
    assert (
        "actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD}"
        in launcher
    )
    assert (
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD}"
        in launcher
    )


def test_v34_fails_fast_if_corrected_staged_runtime_is_missing():
    if not V34_LAUNCHER.exists():
        return  # historical ignored output is not part of a source checkout
    launcher = V34_LAUNCHER.read_text(encoding="utf-8")

    for contract in (
        "post_search_reasoning_bonus_eligible_flags",
        "qprop_reject_closeness_scale",
        "_validate_memsp_with_secondary",
        "memsp_state.json",
        "verification_inconclusive",
    ):
        assert f"require_source_contract {contract}" in launcher
    for config_contract in (
        "solver_post_search_reasoning_bonus:",
        "validation_secondary_fixed_memory_path:",
        "gate_a_soft_exclude_from_solver:",
        "reject_closeness_scale:",
    ):
        assert f"require_source_contract {config_contract}" in launcher
    assert 'bash -n "$STAGED_REPO/examples/memsp/train_s4_scratch.sh"' in launcher


def test_real_training_launcher_defaults_gate_mh_on_like_the_config():
    """2026-09-05: launch_real_training.sh hardcoded
    memsp.m7.enable_gate_mh="${ENABLE_GATE_MH:-false}" -- silently
    overriding rl_config.yaml's own `enable_gate_mh: true` default for
    every real-training run launched through this script (distinct from
    launch_smoke_gate.sh, which intentionally defaults gate_mh off for
    smoke speed/determinism -- see
    test_inference_audit_restores_writer_length_and_runs_multihop_gate).
    No real-training run had ever exercised gate_mh's leave-one-out
    multi-hop necessity check as a result. Fixed to default true,
    matching the config and the overfit-ladder/inference launchers."""
    launcher = REAL_TRAINING_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(
        encoding="utf-8"
    )

    assert 'memsp.m7.enable_gate_mh="${ENABLE_GATE_MH:-true}"' in launcher
    assert "enable_gate_mh: true" in config


def test_real_training_launcher_exposes_validation_evidence_ladder_only_by_opt_in():
    launcher = REAL_TRAINING_LAUNCHER.read_text(encoding="utf-8")
    assert (
        'memsp.validation_evidence_mode="${VALIDATION_EVIDENCE_MODE:-writer_search}"'
        in launcher
    )


def test_step_time_knobs_adaptive_exam_sampling_and_monitor_cadence():
    """2026-10-13: adaptive exam sampling (2 answers first, the other
    ROLLOUT_N - 2 only for groups whose first answers disagree) and the
    train-side transfer monitor on its own cadence are wired config ->
    launcher -> recipe with matching defaults."""
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    recipe = (REPO_ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text(encoding="utf-8")

    assert "memsp.multi_session.exam_adaptive_samples=${MULTI_SESSION_EXAM_ADAPTIVE_SAMPLES:-true}" in launcher
    assert "memsp.multi_session.exam_first_samples=${MULTI_SESSION_EXAM_FIRST_SAMPLES:-3}" in launcher
    assert "memsp.validation_train_monitor_every=${VALIDATION_TRAIN_MONITOR_EVERY:-10}" in launcher
    assert "exam_adaptive_samples: true" in config
    assert "exam_first_samples: 3" in config
    assert "validation_train_monitor_every: 10" in config
    assert "export MULTI_SESSION_EXAM_ADAPTIVE_SAMPLES=${MULTI_SESSION_EXAM_ADAPTIVE_SAMPLES:-true}" in recipe
    assert "export MULTI_SESSION_EXAM_FIRST_SAMPLES=${MULTI_SESSION_EXAM_FIRST_SAMPLES:-3}" in recipe
    assert "export VALIDATION_TRAIN_MONITOR_EVERY=${VALIDATION_TRAIN_MONITOR_EVERY:-10}" in recipe


def test_eval_only_checkpoints_and_in_loop_validation_are_wired_recipe_launcher_config():
    """2026-10-15: eval-only HF checkpoints every 5 steps (no optimizer state, last 3 kept) are
    wired recipe -> launcher -> config; without the recipe the launcher keeps full resume saves.
    2026-10-17 (user): runs are self-contained -- validation is in-loop only (every TEST_FREQ
    steps); the asynchronous-validation switches are gone from recipe, launcher and config."""
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    recipe = (REPO_ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text(encoding="utf-8")

    assert "export SAVE_FREQ=${SAVE_FREQ:-5}" in recipe
    assert "export CHECKPOINT_SAVE_CONTENTS=${CHECKPOINT_SAVE_CONTENTS:-'[hf_model]'}" in recipe
    assert "export CHECKPOINT_HF_DTYPE=${CHECKPOINT_HF_DTYPE:-bf16}" in recipe
    assert "export MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-3}" in recipe
    assert "TEST_FREQ=${TEST_FREQ:-5}" in recipe
    assert "CHECKPOINT_SAVE_CONTENTS=${CHECKPOINT_SAVE_CONTENTS:-'[model,optimizer,extra]'}" in launcher
    assert "actor_rollout_ref.actor.checkpoint.save_contents=${CHECKPOINT_SAVE_CONTENTS}" in launcher
    assert "memsp.checkpoint_hf_dtype=${CHECKPOINT_HF_DTYPE}" in launcher
    assert "trainer.test_freq=${TEST_FREQ}" in launcher
    assert "checkpoint_hf_dtype: null" in config
    # 2026-10-17 (user): keep the best checkpoint (recipe on; legacy launcher/config default off)
    assert "export KEEP_BEST_CHECKPOINT=${KEEP_BEST_CHECKPOINT:-true}" in recipe
    assert "KEEP_BEST_CHECKPOINT=${KEEP_BEST_CHECKPOINT:-false}" in launcher
    assert "memsp.keep_best_checkpoint=${KEEP_BEST_CHECKPOINT}" in launcher
    assert "keep_best_checkpoint: false" in config
    assert '"${OUTPUT_ROOT:-$REPO/outputs}"/*/ckpt/best_step_*/actor/huggingface' in launcher
    for text in (recipe, launcher, config):
        for removed in ("VALIDATION_ASYNC", "validation_async", "VALIDATION_STEP_OVERRIDE",
                        "validation_step_override", "async_validation"):
            assert removed not in text, removed


def test_demand_driven_prefix_refresh_and_diagnostics_cadence_are_wired():
    """2026-10-15 (step time): the demand-driven prefix refresh and the cadence of the
    gradient-alignment / post-update probes are wired config -> launcher -> recipe with
    matching defaults (true / 5; false and 1 restore the former behaviour)."""
    import re

    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    recipe = (REPO_ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text(encoding="utf-8")

    assert "PREFIX_REFRESH_DEMAND_DRIVEN=${PREFIX_REFRESH_DEMAND_DRIVEN:-true}" in launcher
    assert "memsp.prefix_refresh.demand_driven=${PREFIX_REFRESH_DEMAND_DRIVEN}" in launcher
    assert "MEMSP_DIAGNOSTICS_EVERY=${MEMSP_DIAGNOSTICS_EVERY:-5}" in launcher
    assert "memsp.diagnostics_every=${MEMSP_DIAGNOSTICS_EVERY}" in launcher
    assert re.search(r"^\s*demand_driven:\s*true\b", config, re.M)
    assert re.search(r"^\s*diagnostics_every:\s*5\b", config, re.M)
    assert "export PREFIX_REFRESH_DEMAND_DRIVEN=${PREFIX_REFRESH_DEMAND_DRIVEN:-true}" in recipe
    assert "export MEMSP_DIAGNOSTICS_EVERY=${MEMSP_DIAGNOSTICS_EVERY:-5}" in recipe


def test_writer_room_credit_is_wired_config_launcher_recipe_and_off_by_default():
    """2026-10-15: the measured room credit of freeing writes is wired config -> launcher ->
    recipe -> trainer, OFF everywhere: the offline replay on ms22 m1/m2/m3 steps 10-22 left
    freeing writes' centred credit negative in all three runs."""
    import re

    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    recipe = (REPO_ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text(encoding="utf-8")
    trainer = (REPO_ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text(encoding="utf-8")

    assert "memsp.multi_session.writer_room_credit=${MULTI_SESSION_WRITER_ROOM_CREDIT:-false}" in launcher
    assert re.search(r"^\s*writer_room_credit:\s*false\b", config, re.M)
    assert "export MULTI_SESSION_WRITER_ROOM_CREDIT=${MULTI_SESSION_WRITER_ROOM_CREDIT:-false}" in recipe
    assert 'episode_cfg.get("writer_room_credit", False)' in trainer
    # the room credit rides on the question_delta path only, like the discounted return
    assert 'and writer_credit == "question_delta"' in trainer


def test_list_multihop_share_is_launch_controlled():
    """2026-10-15: the list multi-hop share and its gate votes reach the trainer config; the launcher's own
    default keeps the order task only (the recipe sets 0.5)."""
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    assert "MULTI_SESSION_MULTIHOP_LIST_SHARE=${MULTI_SESSION_MULTIHOP_LIST_SHARE:-0.0}" in launcher
    assert "memsp.multi_session.multihop_list_share=${MULTI_SESSION_MULTIHOP_LIST_SHARE}" in launcher
    assert "MULTI_SESSION_MULTIHOP_LIST_GATE_VOTES=${MULTI_SESSION_MULTIHOP_LIST_GATE_VOTES:-3}" in launcher
    assert "memsp.multi_session.multihop_list_gate_votes=${MULTI_SESSION_MULTIHOP_LIST_GATE_VOTES}" in launcher


def test_writer_prompt_style_is_launch_controlled_and_the_recipe_uses_full_v3_all():
    """2026-10-16: the writer prompt style reaches the trainer from the recipe; the recipe default is full_v3_all (the
    full rulebook with room-making refusal guidance, no conversation-style or "shared a photo" prescriptions, dated
    examples), the launcher's own fallback and the config default stay full, and the trainer accepts every style the
    prompts module renders."""
    launcher = TRAIN_LAUNCHER.read_text(encoding="utf-8")
    recipe = (REPO_ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text(encoding="utf-8")
    config = (REPO_ROOT / "quarl" / "config" / "rl_config.yaml").read_text(encoding="utf-8")
    trainer = (REPO_ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text(encoding="utf-8")
    assert "memsp.writer_prompt_style=${WRITER_PROMPT_STYLE:-full}" in launcher
    assert "export WRITER_PROMPT_STYLE=${WRITER_PROMPT_STYLE:-full_v3_all}" in recipe
    import quarl.memsp.stage2_prompts as prompts

    for style in ("full", "full_v2", "full_v3", "full_v3_dated", "full_v3_all", "protocol", "budget"):
        assert f'"{style}"' in trainer                                # every rendered style is accepted
    assert set(prompts.FULL_V2_STYLES) >= {"full_v2", "full_v3", "full_v3_dated", "full_v3_all"}
    assert "writer_prompt_style: full " in config
    assert '"full", "full_v2", "full_v3", "full_v3_dated", "full_v3_all", "protocol", "budget",' in trainer
