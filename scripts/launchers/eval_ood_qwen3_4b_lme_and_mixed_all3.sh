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

export MAX_PROMPT_LENGTH=32768
export MAX_RESPONSE_LENGTH=8192
export WRITER_MAX_NEW_TOKENS=8192
export ROLLOUT_TP=2
export ULYSSES_SP=2
export PPO_MAX_TOKEN_LEN_PER_GPU=24576
export FREE_CACHE_ENGINE=True
export ROLLOUT_GPU_MEM_UTIL=0.35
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
export RESUME_MODE=resume_path
export LOGGER=console
export STAGED_SRC="$REPO"

BGE_LARGE=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
BGE_SMALL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-small-en-v1.5

# =========================================================================
# PART 1: Qwen3-4B LongMemEval raw (s15) — MSC-QA (OOD), MemBench (OOD), LME-S (ID!)
# =========================================================================
export RESUME_FROM_PATH="$REPO/outputs/paper_20261202_625839_h200_q4b_lme_v17_T6_r13_to_15/ckpt/global_step_15"
export TOTAL_STEPS=15

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_msc_qa_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_ood_mscqa_q4b_lme_s15" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_membench_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_ood_membench_q4b_lme_s15" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_SMALL"
export VAL_FILE="$REPO/data/streams/open_mix_eval_lme_test_20261102.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/open_mix_sessions_20261102.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_id_lme_q4b_lme_s15" "$STAGED_SRC"

# =========================================================================
# PART 2: Qwen3-4B Mixed (LoCoMo+LME s20 lam=0.02) — MSC-QA (OOD), MemBench (OOD), LME-S (ID!)
# =========================================================================
export RESUME_FROM_PATH="$REPO/outputs/paper_20261205_626182_h200_q4b_mixed_v17_T6_s15_to_20_lam002/ckpt/global_step_20"
export TOTAL_STEPS=20

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_msc_qa_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_ood_mscqa_q4b_mixed_s20" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_LARGE"
export VAL_FILE="$REPO/data/streams/ood_eval_membench_test_20261205.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/ood_eval_msc_membench_sessions_20261205.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_ood_membench_q4b_mixed_s20" "$STAGED_SRC"

export MEMORY_EMBEDDING_MODEL="$BGE_SMALL"
export VAL_FILE="$REPO/data/streams/open_mix_eval_lme_test_20261102.parquet"
export SESSIONS_PARQUET="$REPO/data/streams/open_mix_sessions_20261102.parquet"
bash "$STAGED_SRC/scripts/launch_real_training.sh" "eval_20261207_625475_id_lme_q4b_mixed_s20" "$STAGED_SRC"

echo "ALL_6_Q4B_LME_MIXED_EVALS_DONE status=0"
