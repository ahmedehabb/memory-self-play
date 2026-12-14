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

export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36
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

# Proven 4x H100 Qwen3-4B settings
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

# =========================================================================
# HILL-CLIMB ARM 3 (Complementary to hk2's Control & MH-0.45 Polish):
# Seed 1 s20 (53.15) -> s30 with:
#   - Gentle size cost: lam=0.02, free_fill=0.85
#   - Asymmetric role LR damping (from fig_d3 gradient cosine): writer x 0.5, proposer x 0.25
#   - Balanced quota (avoiding T8 MH-50% starvation)
#   - True low LR (1e-6) + KL=0.02 + model-only load
# =========================================================================
export WRITER_SIZE_COST_LAMBDA=0.02
export WRITER_SIZE_COST_FREE_FILL=0.85
export LEARNING_RATE=1e-6
export LR_WARMUP_STEPS=0
export KL_LOSS_COEF=0.02
export ROLE_LR_SCALE_WRITER=0.5
export ROLE_LR_SCALE_QPROPOSER=0.25
export CHECKPOINT_LOAD_CONTENTS='[model]'

export VAL_ONLY=False
export RESUME_MODE=resume_path
export RESUME_FROM_PATH="$REPO/outputs/confirm_20261128_567367_q4b_final_v17_T6_bgelarge_topk36_scratch/ckpt/global_step_20"
export TOTAL_STEPS=30
export SAVE_FREQ=5
export TEST_FREQ=5
export KEEP_BEST_CHECKPOINT=true
export VAL_BEFORE_TRAIN=False
export LOGGER=console,tensorboard,wandb
export FINAL_TEST_FILE=

RUN_HC2=hc_20261208_644480_q4b_s20_to_30_lam002_free085_asymlr_kl002
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN_HC2" "$STAGED_SRC"

export VAL_ONLY=True
export SPLIT_CONTRACT=diagnostic
export VAL_FILE="$REPO/data/streams/stage4_small_writer_test.parquet"
export RESUME_MODE=resume_path
export RESUME_FROM_PATH="$REPO/outputs/$RUN_HC2/ckpt/global_step_30"
export TOTAL_STEPS=30
export LOGGER=console
bash "$STAGED_SRC/scripts/launch_real_training.sh" "test_20261208_644480_q4b_v18_polish_s30_lockedtest" "$STAGED_SRC"

echo "ALL_644480_V18_POLISH_DONE status=0"
