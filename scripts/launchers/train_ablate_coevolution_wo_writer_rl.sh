#!/bin/bash
set -euo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
cd "$REPO"
source "$REPO/outputs/analysis/starvation_fixes_20261117/common_v16.env"

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=64
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=8 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"

# Proven rock-solid 4x H100 settings for Qwen3-4B
export MAX_PROMPT_LENGTH=32768
export MAX_RESPONSE_LENGTH=8192
export WRITER_MAX_NEW_TOKENS=8192
export ROLLOUT_TP=2
export ULYSSES_SP=2
export FREE_CACHE_ENGINE=True
export ROLLOUT_GPU_MEM_UTIL=0.35
export PPO_MAX_TOKEN_LEN_PER_GPU=24576
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export SGLANG_MAX_RUNNING_REQUESTS=128
export REF_PARAM_OFFLOAD=true

export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36
export WRITER_SIZE_COST_LAMBDA=0.05
export WRITER_SIZE_COST_FREE_FILL=0.75
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true
export VALIDATION_TRAIN_MONITOR_EVERY=0
export VALIDATION_TRAIN_MONITOR_STREAMS=[]
export STAGED_SRC="$REPO"

# =========================================================================
# TABLE 3 ABLATION: w/o Writer RL (Solver + Proposer only; writer_train_updates=false)
# =========================================================================
export TRAIN_WRITER_UPDATES=false
export TRAIN_PROPOSER_UPDATES=true
export VAL_ONLY=False
export RESUME_MODE=disable
unset RESUME_FROM_PATH || true
export TOTAL_STEPS=15
export SAVE_FREQ=1
export TEST_FREQ=5
export KEEP_BEST_CHECKPOINT=true
export VAL_BEFORE_TRAIN=False
export LOGGER=console,tensorboard,wandb
export FINAL_TEST_FILE=

RUN1=ablate_20261206_625475_h100_q4b_wo_writer_rl_15s
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN1" "$STAGED_SRC"

# Locked test (973-Q) on global_step_15 of w/o Writer RL
export VAL_ONLY=True
export SPLIT_CONTRACT=diagnostic
export VAL_FILE="$REPO/data/streams/stage4_small_writer_test.parquet"
export RESUME_MODE=resume_path
export RESUME_FROM_PATH="$REPO/outputs/$RUN1/ckpt/global_step_15"
export TOTAL_STEPS=15
export LOGGER=console
bash "$STAGED_SRC/scripts/launch_real_training.sh" "test_20261206_625475_q4b_wo_writer_rl_s15_lockedtest" "$STAGED_SRC"

echo "WO_WRITER_RL_DONE status=0"
