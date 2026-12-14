#!/bin/bash
set -euo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
cd "$REPO"
source "$REPO/outputs/analysis/starvation_fixes_20261117/common_v16.env"

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=64
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=8 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 WRITER_SIZE_COST_LAMBDA=0.02 WRITER_SIZE_COST_FREE_FILL=0.85 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0

export MAX_PROMPT_LENGTH=32768
export MAX_RESPONSE_LENGTH=8192
export WRITER_MAX_NEW_TOKENS=8192
export ROLLOUT_TP=2
export ULYSSES_SP=2
export FREE_CACHE_ENGINE=True
export PPO_MAX_TOKEN_LEN_PER_GPU=24576
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export SGLANG_MAX_RUNNING_REQUESTS=128
export REF_PARAM_OFFLOAD=true
export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36

export VAL_ONLY=True
export VAL_BEFORE_TRAIN=True
export SPLIT_CONTRACT=diagnostic
export VAL_FILE="$REPO/data/streams/stage4_small_writer_test.parquet"
export FINAL_TEST_FILE=
export VALIDATION_TRAIN_MONITOR_EVERY=0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true
export RESUME_MODE=resume_path
export CHECKPOINT_LOAD_CONTENTS='[model]'
export LOGGER=console
export STAGED_SRC="$REPO"

# =========================================================================
# 1) Qwen3-8B Dedicated Budget 0.25 (s35, val 50.07 / maj 52.31!)
# =========================================================================
export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
export ROLLOUT_GPU_MEM_UTIL=0.40
export PREFIX_BUDGET_RATIO=0.25
export RESUME_FROM_PATH="$REPO/outputs/paper_20261208_635331_h200_q8b_budget025_from_s25_10s/ckpt/global_step_35"
export TOTAL_STEPS=35
bash "$STAGED_SRC/scripts/launch_real_training.sh" "test_20261209_644480_q8b_budget025_s35_lockedtest" "$STAGED_SRC"

# =========================================================================
# 2) Qwen3-4B v18-polish-asym-lr best_step_25 (val 53.12 / maj 54.29!)
# =========================================================================
export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
export ROLLOUT_GPU_MEM_UTIL=0.35
export PREFIX_BUDGET_RATIO=0.40
ln -sfn "$REPO/outputs/hc_20261208_644480_q4b_s20_to_30_lam002_free085_asymlr_kl002/ckpt/best_step_25" \
        "$REPO/outputs/hc_20261208_644480_q4b_s20_to_30_lam002_free085_asymlr_kl002/ckpt/global_step_25"
export RESUME_FROM_PATH="$REPO/outputs/hc_20261208_644480_q4b_s20_to_30_lam002_free085_asymlr_kl002/ckpt/global_step_25"
export TOTAL_STEPS=25
bash "$STAGED_SRC/scripts/launch_real_training.sh" "test_20261209_644480_q4b_v18_polish_s25_lockedtest" "$STAGED_SRC"

# =========================================================================
# 3) Qwen3-4B v18-polish-asym-lr global_step_30
# =========================================================================
export RESUME_FROM_PATH="$REPO/outputs/hc_20261208_644480_q4b_s20_to_30_lam002_free085_asymlr_kl002/ckpt/global_step_30"
export TOTAL_STEPS=30
bash "$STAGED_SRC/scripts/launch_real_training.sh" "test_20261209_644480_q4b_v18_polish_s30_lockedtest" "$STAGED_SRC"

echo "ALL_3_LOCKEDTESTS_DONE status=0"
