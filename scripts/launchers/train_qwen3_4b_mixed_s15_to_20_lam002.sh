#!/bin/bash
set -euo pipefail
cd /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
source /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/common_v16.env

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=16
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"

# PAPER TABLE 1 — Raw Conversation Sources: Qwen3-4B Mixed (LoCoMo+LME) s15 -> s20 with gentle size cost (lam=0.02, free=0.85, true lr=1.5e-6)
export TRAIN_FILE=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/data/streams/mixed_train_locomo_lme_stride2_20261123.parquet
export SESSIONS_PARQUET=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/data/streams/open_mix_sessions_20261102.parquet
export MULTI_SESSION_PROPOSER_CONTEXT_SESSIONS=2
export MULTI_SESSION_LIST_RELATED_TURNS=4
export PROPOSER_SEARCH_TOPK=6
export VALIDATION_TRAIN_MONITOR_EVERY=0
export VALIDATION_TRAIN_MONITOR_STREAMS=[]
export MAX_PROMPT_LENGTH=32768
export MAX_RESPONSE_LENGTH=8192
export WRITER_MAX_NEW_TOKENS=8192

# Gentle size cost + true lr=1.5e-6 to let the bank recover from 53.6% fill -> ~85% fill
export CHECKPOINT_LOAD_CONTENTS='[model]'
export LEARNING_RATE=1.5e-6
export WRITER_SIZE_COST_LAMBDA=0.02
export WRITER_SIZE_COST_FREE_FILL=0.85
export WRITER_SIZE_COST_NO_REFUND=true

# Proven fast 4x H200 settings for Qwen3-4B
export ROLLOUT_TP=1
export ULYSSES_SP=1
export FREE_CACHE_ENGINE=False
export ROLLOUT_GPU_MEM_UTIL=0.45
export PPO_MAX_TOKEN_LEN_PER_GPU=40960
export ROLLOUT_MAX_BATCHED_TOKENS=65536
export SGLANG_MAX_RUNNING_REQUESTS=256
export REF_PARAM_OFFLOAD=false
export ACTOR_OPTIMIZER_OFFLOAD=false
export VERL_ADAMW_FUSED=1

export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-small-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true

export RESUME_MODE=resume_path
export RESUME_FROM_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/paper_20261204_626182_h200_q4b_mixed_v17_T6_r1_to_15/ckpt/global_step_15
export TOTAL_STEPS=20
export SAVE_FREQ=1
export TEST_FREQ=5
export KEEP_BEST_CHECKPOINT=true
export VAL_BEFORE_TRAIN=False
export LOGGER=console,tensorboard,wandb

export RUN=paper_20261205_626182_h200_q4b_mixed_v17_T6_s15_to_20_lam002
export STAGED_SRC=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/source_v17_nov24_f3
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN" "$STAGED_SRC"
