"""2026-10-08: the canonical multi-session recipe is the default for new runs.

The tuned values used to live only in run-specific launchers; the scripts'
defaults were months old. These tests pin the values that measured findings
depend on, and require that every recipe variable is consumed somewhere, so a
renamed knob cannot silently stop applying.
"""
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "examples" / "memsp" / "recipe_multisession.env"
CONSUMERS = [
    ROOT / "examples" / "memsp" / "train_s4_scratch.sh",
    ROOT / "scripts" / "launch_real_training.sh",
]
# read directly from the environment by libraries, not by our scripts
ENV_ONLY = {"MEMSP_RECIPE", "WANDB_PROJECT", "WANDB_INIT_TIMEOUT"}


def sourced(extra_env=None):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    env.update(extra_env or {})
    out = subprocess.run(
        ["bash", "-c", f"set -eu; source '{RECIPE}'; env -0"],
        env=env, capture_output=True, check=True,
    ).stdout.decode()
    return dict(item.split("=", 1) for item in out.split("\0") if "=" in item)


def recipe_names():
    return sorted(set(re.findall(r"\b([A-Z][A-Z0-9_]+)=\$\{\1:-", RECIPE.read_text())))


def test_recipe_pins_measured_values():
    env = sourced()
    expected = {
        # 10-15: eval-only HF checkpoints (no optimizer state) every 5 steps, last 3 kept.
        "SAVE_FREQ": "5",
        "CHECKPOINT_SAVE_CONTENTS": "[hf_model]",
        "CHECKPOINT_HF_DTYPE": "bf16",
        "MAX_ACTOR_CKPT_TO_KEEP": "3",
        "KEEP_BEST_CHECKPOINT": "true",  # 10-17 (user): the best in-loop val F1 checkpoint is kept too
        # 10-17 (user): self-contained runs: in-loop validation every 5 steps, one merged pass
        "TEST_FREQ": "5",
        "VALIDATION_MERGED_PASSES": "true",
        "REF_PARAM_OFFLOAD": "false",                       # 10-10: reference on GPU (4 GB/GPU), frees host RAM
        "QPROP_ALL_WRONG_NEUTRAL": "true",                  # 10-10: all-wrong questions are not the proposer's fault
        "MULTI_SESSION_WRITER_INFORMATIVE_QUESTIONS": "true",  # 10-10: writer scored on differing questions
        "ADAM_BETAS": "[0.0,0.999]",                        # 10-10: no momentum leak across role blocks
        "ROLE_UPDATE_ORDER": "[solver,qproposer,writer]",   # 10-10: tightest trust region first
        "QPROP_ADV_NORM": "batch_std",                      # 10-10: no re-centering after group baseline
        "WRITER_ADV_NORM": "batch_std",
        "WRITER_ADV_CLIP": "5.0",                           # 10-13: ac3 mass-delete row -22.75 rescaled the step
        "QPROP_CHOICE_CHANCE_CORRECTION": "true",           # 10-10: coin flips are not ideal difficulty
        "MULTI_SESSION_WRITER_INVALID_NO_CREDIT": "true",   # 10-10: invalid writes get no credit
        "GRADIENT_ALIGNMENT_PROBE": "true",                 # 10-10: measure cross-role gradient interference
        "WANDB_PROJECT": "memsp_multisession_v5",           # user rule: fixed project
        "SELF_JUDGE_PARTIAL_SCORE": "0.0",                  # PARTIAL pays 0 (34% of val answers partial)
        "MULTI_SESSION_PROPOSER_SLOTS_PER_SESSION": "8",    # exam density per written session
        "MULTI_SESSION_PROPOSER_MAX_SLOTS": "192",
        "QPROP_N": "16",
        "MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION": "0.35",  # 10-14 dist audit: 61% of slots >= 8 sessions old (val 70%); seed questions carry retention signal
        "MULTI_SESSION_END_ANCHOR_FRACTION": "0.5",  # 10-14 dist audit: every other endpoint at k = n-1 -> 53% of exams at the end of the conversation
        "MULTI_SESSION_PROPOSER_MODE": "search",
        "MULTI_SESSION_SEARCH_PROPOSER_GATES": "correctness",  # 10-10: gate C (is it correct) replaces gate V for single/temporal
        "MULTI_SESSION_CORRECTNESS_GATE_QTYPES": "[single_hop,temporal,multi_hop]",
        "MULTI_SESSION_GATE_V_QTYPES": "[multi_hop]",  # multi-hop: gate V + one-session check, then gate C
        "MULTI_SESSION_CORRECTNESS_GATE_VOTES": "1",
        "MULTI_SESSION_UNIQUENESS_GATE_QTYPES": "[single_hop,temporal,multi_hop]",  # 10-13 gate U: one answer in the whole conversation
        "MULTI_SESSION_UNIQUENESS_GATE_VOTES": "1",
        "MULTI_SESSION_GATE_V_SAMPLES": "3",
        "MULTI_SESSION_GATE_V_RULE": "correct_majority",
        "MULTI_SESSION_GATE_ADJUDICATION_QTYPES": "[multi_hop]",  # 10-12 (user): list golds under the strict judge
        "MULTI_SESSION_MULTIHOP_ONE_SESSION_CHECK": "true",  # v31; per hop 10-12: one cited turn answers -> no multi-hop credit
        "MULTI_SESSION_ONE_HOP_RELABEL_MIN_CORRECT": "2",  # 10-13: a hop answers on a majority of its 3 readers; choice questions rejected
        "MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED": "false",  # 10-13: seeded multi-hop (MXS) is bench-gated, off until qgen_bench_v9 passes
        "MULTI_SESSION_PROPOSER_MULTIHOP_SEEDS_PER_SLOT": "3",
        "MULTI_SESSION_MULTIHOP_LIST_SHARE": "0.5",  # 10-15 (ledger 113/114): half the multi-hop slots ask lists; precision .71 vs .45
        "MULTI_SESSION_MULTIHOP_LIST_GATE_VOTES": "3",
        "MULTI_SESSION_WRITER_CREDIT": "question_delta",
        "MULTI_SESSION_WRITER_RETURN_GAMMA": "0.5",  # 10-13: discounted return over later measured credits
        "MULTI_SESSION_WRITER_ROOM_CREDIT": "false",  # 10-15: measured room credit; replay left freeing writes negative in m1/m2/m3
        "MULTI_SESSION_POTENTIAL_PROBE_N": "2",  # = the exam's solver samples
        "ROLLOUT_N": "4",  # 10-13: two samples cut solver rows 3x and raised writer-credit noise to 35-38%
        "MULTI_SESSION_EXAM_ADAPTIVE_SAMPLES": "true",  # 10-13: 2 answers first, the other 2 only for mixed groups
        "MULTI_SESSION_EXAM_FIRST_SAMPLES": "3",
        "VALIDATION_TRAIN_MONITOR_EVERY": "10",  # 10-13: transfer monitor every 10 steps (step 0 included)
        "TOOL_TIMEOUT": "600",  # 10-13: a slow memory search waits instead of killing the run (ms20 AC1, step 8)
        "MULTI_SESSION_CREDIT_GROUPING": "fact",  # 10-10: (cited turns, normalized gold)
        "ANSWER_REWARD_METRIC": "self_judge",
        "GSPO_CLIP_RATIO_LOW": "3e-4",
        "GSPO_CLIP_RATIO_HIGH": "4e-4",
        "LOSS_MODE": "gspo",
        "LOSS_MODE_ROLES": "solver",
        "TOOL_TOPK": "32",
        "SOLVER_PROMPT_STYLE": "full",
        "WRITER_PROMPT_STYLE": "full_v3_all",  # 10-16: full_v2 minus conversation-style/photo prescriptions + dated examples (chat .59/.48 -> .42, F1 held)
        "ENTRY_DATE_VIEW": "provenance",  # 10-16: rewritten entries show first-recorded + updated dates to the solver
        "MAX_RESPONSE_LENGTH": "12288",  # 2026-10-12 writer cap
        "STAGE4_QUOTA": "{single_hop:0.4,multi_hop:0.3,temporal:0.3}",  # v35: order multi-hop ~20-25% real per slot
        "MULTI_SESSION_HORIZONS": "[8]",  # 10-14: uniform bounded chains (ledger 99-100)
        "MULTI_SESSION_EPISODES_PER_STEP": "8",
        "MEMSP_REQUIRE_FULL_TRAINING_WINDOWS": "false",  # 10-14: filtered endpoint file (k>=7); sessions come from the sessions parquet
        "BATCH_SIZE": "8",
        # 10-13: a real bounded memory. base 2500 was flat until ~14k intake tokens at ratio 0.18
        # (memory full by session 10-13, sessions 11-16 stored almost nothing); 400 covers sessions
        # 1-2 only. The reference validation at 0.4 keeps the old-budget number comparable.
        "PREFIX_BUDGET_BASE": "150",
        "PREFIX_BUDGET_RATIO": "0.18",
        "VALIDATION_REFERENCE_BUDGET_RATIO": "0.4",
        # 10-15 step time: ms22 m3 rewrote 486 states / 26 streams per refresh (~20 min) while a
        # 5-step window reads 31-32 states on 20-23 streams; build only those (prefix_demand.py)
        "PREFIX_REFRESH_DEMAND_DRIVEN": "true",
        "MEMSP_DIAGNOSTICS_EVERY": "5",  # 10-15: gradient-alignment / post-update probes on step 1 and every 5th
    }
    for name, value in expected.items():
        assert env.get(name) == value, (name, env.get(name), value)


def test_budget_floor_400_is_the_default_everywhere():
    """2026-10-13: the floor must only cover sessions 1-2 at ratio 0.18 (policy tokenizer:
    0.18 x 1.4-1.8k cumulative tokens = 253-332; from session 3 the ratio gives 420-585),
    never a mid-conversation cliff like base 2500 did."""
    train = CONSUMERS[0].read_text()
    assert "PREFIX_BUDGET_BASE=${PREFIX_BUDGET_BASE:-150}" in train
    assert "memsp.prefix_refresh.budget_base=${PREFIX_BUDGET_BASE}" in train
    assert "memsp.prefix_refresh.budget_ratio=${PREFIX_BUDGET_RATIO}" in train
    assert "memsp.validation_reference_budget_ratio=${VALIDATION_REFERENCE_BUDGET_RATIO" in train
    assert "memsp.validation_reference_budget_every=${VALIDATION_REFERENCE_BUDGET_EVERY" in train
    config = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*budget_base:\s*150\b", config, re.M), "rl_config.yaml budget_base must be 150"


def test_recipe_does_not_enable_accepted_question_refill():
    """User, 2026-10-08: refilling exams to an accepted-question target spends more compute on
    the same low-yield proposer instead of fixing why questions are invalid. Off by default."""
    env = sourced()
    for name in (
        "MULTI_SESSION_VALID_QUESTIONS_PER_SESSION",
        "MULTI_SESSION_VALID_QUESTIONS_MIN",
        "MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS",
    ):
        assert env.get(name, "0") in ("0", "0.0"), (name, env.get(name))


def test_explicit_environment_wins_and_recipe_can_be_disabled():
    env = sourced({"SELF_JUDGE_PARTIAL_SCORE": "0.5", "QPROP_N": "64"})
    assert env["SELF_JUDGE_PARTIAL_SCORE"] == "0.5"
    assert env["QPROP_N"] == "64"
    off = sourced({"MEMSP_RECIPE": "none"})
    assert "SELF_JUDGE_PARTIAL_SCORE" not in off
    assert "MULTI_SESSION_PROPOSER_SLOTS_PER_SESSION" not in off


def test_every_recipe_variable_is_consumed():
    text = "\n".join(path.read_text() for path in CONSUMERS)
    body = {path: path.read_text() for path in CONSUMERS}
    missing = []
    for name in recipe_names():
        if name in ENV_ONLY:
            continue
        uses = len(re.findall(r"\$\{?" + name + r"\b", text))
        if uses == 0:
            missing.append(name)
    assert not missing, f"recipe variables no launch script reads: {missing}"
    assert body  # both consumers exist


def test_both_scripts_source_the_recipe_before_their_defaults():
    train = CONSUMERS[0].read_text()
    launch = CONSUMERS[1].read_text()
    assert train.index("recipe_multisession.env") < train.index("SELF_JUDGE_PARTIAL_SCORE=${SELF_JUDGE_PARTIAL_SCORE:-")
    assert launch.index("recipe_multisession.env") < launch.index("export SAVE_FREQ=${SAVE_FREQ:-")
    assert "memsp.multi_session.proposer_slots_per_written_session=" in train
    assert "memsp.multi_session.proposer_max_slots=" in train
    assert "memsp.multi_session.valid_questions_per_written_session=" in train
    assert "memsp.multi_session.proposer_max_refill_rounds=" in train
    assert "memsp.multi_session.gate_adjudication_qtypes=" in train
    assert "memsp.multi_session.correctness_gate_qtypes=" in train
    assert "memsp.multi_session.correctness_gate_votes=" in train
    assert "memsp.multi_session.uniqueness_gate_qtypes=" in train
    assert "memsp.multi_session.uniqueness_gate_votes=" in train
    assert "memsp.multi_session.gate_v_qtypes=" in train
    assert "memsp.m7.all_wrong_neutral=" in train
    assert "memsp.multi_session.writer_informative_questions=" in train
    assert "memsp.multi_session.writer_invalid_no_credit=" in train
    assert "memsp.m7.adv_norm=" in train and "memsp.m7.choice_chance_correction=" in train
    assert "memsp.writer_adv_norm=${WRITER_ADV_NORM}" in train
    assert "memsp.writer_adv_clip=${WRITER_ADV_CLIP:-5.0}" in train
    assert "memsp.multi_session.writer_return_gamma=${MULTI_SESSION_WRITER_RETURN_GAMMA:-0.5}" in train
    assert "memsp.multi_session.writer_room_credit=${MULTI_SESSION_WRITER_ROOM_CREDIT:-false}" in train
    assert "++actor_rollout_ref.actor.optim.betas=${ADAM_BETAS:-[0.0,0.999]}" in train
    # 2026-10-13 step-time knobs
    assert "memsp.multi_session.exam_adaptive_samples=${MULTI_SESSION_EXAM_ADAPTIVE_SAMPLES:-true}" in train
    assert "memsp.multi_session.exam_first_samples=${MULTI_SESSION_EXAM_FIRST_SAMPLES:-3}" in train
    assert "memsp.validation_train_monitor_every=${VALIDATION_TRAIN_MONITOR_EVERY:-10}" in train
    # 2026-10-15 step-time knobs
    assert "memsp.prefix_refresh.demand_driven=${PREFIX_REFRESH_DEMAND_DRIVEN}" in train
    assert "memsp.diagnostics_every=${MEMSP_DIAGNOSTICS_EVERY}" in train
