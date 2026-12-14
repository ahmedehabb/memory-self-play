#!/bin/bash
set -euo pipefail
cd /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
source /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/common_v16.env

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=16
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=4 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 WRITER_SIZE_COST_LAMBDA=0.05 WRITER_SIZE_COST_FREE_FILL=0.75 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export WRITER_FOLLOWUP_THINK_FIRST=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0

# Fast 4x H200 eval + winning bge-large-en-v1.5 + TOOL_TOPK=36 + F3 greedy synthesis
export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export TOOL_TOPK=36
export MEMORY_EMBEDDING_DEVICE=cpu
export ROLLOUT_TP=1
export ULYSSES_SP=1
export PPO_MAX_TOKEN_LEN_PER_GPU=32768
export FREE_CACHE_ENGINE=False
export ROLLOUT_GPU_MEM_UTIL=0.50
export ROLLOUT_MAX_BATCHED_TOKENS=65536
export SGLANG_MAX_RUNNING_REQUESTS=256

# OFFICIAL 973-Q LOCKED TEST FOR PAPER TABLE 1 — Qwen3-4B trained on LongMemEval raw (global_step_15, 44.61 val!)
export VAL_ONLY=True
export VAL_FILE=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/data/streams/stage4_small_writer_test.parquet
export SPLIT_CONTRACT=diagnostic
export FINAL_TEST_FILE=
export VALIDATION_TRAIN_MONITOR_EVERY=0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true

export RESUME_MODE=resume_path
export RESUME_FROM_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/paper_20261202_625839_h200_q4b_lme_v17_T6_r13_to_15/ckpt/global_step_15
export TOTAL_STEPS=15
export LOGGER=console

export RUN=test_20261202_625839_q4b_lme_lockedtest_s15_bgelarge_topk36_f3
export STAGED_SRC=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/source_v17_nov24_f3
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN" "$STAGED_SRC"
