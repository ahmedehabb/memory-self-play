#!/bin/bash
set -euo pipefail
cd /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
source /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/common_v16.env

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=64
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=8 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"

# Qwen3-8B TRUE low-LR push from s25 (54.99 val / 54.75 locked test, MH 46.51, Temp 61.85) -> s35 on 4x H200 (625838)!
# 2026-12-04: continuation of 625838 (preempted 12-03 01:53 during step 32) from its global_step_31 on 626182 (cn37), launched by the postrain session at the user's request.
export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36
export WRITER_SIZE_COST_LAMBDA=0.02
export WRITER_SIZE_COST_FREE_FILL=0.85
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true

# TRUE 1e-6 LR: drop 'extra' so old 4e-6 LR scheduler is NOT restored; gentle 5e-7 writer LR scale!
export LEARNING_RATE=1e-6
export LR_WARMUP_STEPS=0
export ROLE_LR_SCALE_WRITER=0.5
export CHECKPOINT_LOAD_CONTENTS='[model]'

# Proven 4x H200 fast Qwen3-8B settings (~1.6h/step)
export ROLLOUT_TP=1
export ULYSSES_SP=1
export FREE_CACHE_ENGINE=False
export ROLLOUT_GPU_MEM_UTIL=0.38
export PPO_MAX_TOKEN_LEN_PER_GPU=32768
export ROLLOUT_MAX_BATCHED_TOKENS=65536
export SGLANG_MAX_RUNNING_REQUESTS=256
export REF_PARAM_OFFLOAD=false
export ACTOR_OPTIMIZER_OFFLOAD=false
export VERL_ADAMW_FUSED=1

export RESUME_MODE=resume_path
export RESUME_FROM_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/paper_20261202_625838_h200_q8b_v17_T6_s25_to_35_truelr1e6/ckpt/global_step_31
export TOTAL_STEPS=35
export SAVE_FREQ=1
export TEST_FREQ=5
export KEEP_BEST_CHECKPOINT=true
export VAL_BEFORE_TRAIN=False
export LOGGER=console,tensorboard,wandb

export RUN=paper_20261204_626182_h200_q8b_v17_T6_s31_to_35_truelr1e6
export STAGED_SRC=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/source_v17_nov24_f3
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN" "$STAGED_SRC"
