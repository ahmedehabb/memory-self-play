#!/bin/bash
set -euo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
cd "$REPO"
source "$REPO/outputs/analysis/starvation_fixes_20261117/common_v16.env"

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=64
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=8 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 WRITER_SIZE_COST_LAMBDA=0.05 WRITER_SIZE_COST_FREE_FILL=0.75 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0

export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
export REF_PARAM_OFFLOAD=true
export MAX_PROMPT_LENGTH=32768
export MAX_RESPONSE_LENGTH=8192
export WRITER_MAX_NEW_TOKENS=8192
export ROLLOUT_TP=2
export ULYSSES_SP=2
export PPO_MAX_TOKEN_LEN_PER_GPU=24576
export FREE_CACHE_ENGINE=True
export ROLLOUT_GPU_MEM_UTIL=0.40
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export SGLANG_MAX_RUNNING_REQUESTS=128
export TOOL_TOPK=36
export MEMORY_EMBEDDING_DEVICE=cpu

export VAL_ONLY=True
export SPLIT_CONTRACT=diagnostic
export FINAL_TEST_FILE=
export VALIDATION_TRAIN_MONITOR_EVERY=0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true
export LOGGER=console
export STAGED_SRC="$REPO"

BGE_LARGE=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
BGE_SMALL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-small-en-v1.5

# =========================================================================
# PART A: Qwen3-8B + MemSP (s25) — Table 2 OOD (MSC-QA, MemBench, LME-S)
# =========================================================================
export RESUME_MODE=resume_path
export RESUME_FROM_PATH="$REPO/outputs/paper_20261201_608691_h200_q8b_v17_T6_s20_to_25_lr1e6/ckpt/global_step_25"
export TOTAL_STEPS=25

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_msc_qa_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_mscqa_q8b_locomo_s25" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_membench_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_membench_q8b_locomo_s25" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_SMALL"
export VAL_FILE="$REPO/data/streams/open_mix_eval_lme_test_20261102.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/open_mix_sessions_20261102.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_lme_q8b_locomo_s25" "$STAGED_SRC"

# =========================================================================
# PART B: Qwen3-8B Base — Table 2 OOD (MSC-QA, MemBench, LME-S)
# =========================================================================
export RESUME_MODE=disable
unset RESUME_FROM_PATH || true
export TOTAL_STEPS=1

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_msc_qa_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_mscqa_q8b_base" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_membench_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_membench_q8b_base" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_SMALL"
export VAL_FILE="$REPO/data/streams/open_mix_eval_lme_test_20261102.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/open_mix_sessions_20261102.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261205_625475_ood_lme_q8b_base" "$STAGED_SRC"

echo "ALL_6_OOD_Q8B_PAIR_DONE status=0"
