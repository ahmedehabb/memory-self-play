#!/bin/bash
set -euo pipefail
cd /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
source /mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play/outputs/analysis/starvation_fixes_20261117/common_v16.env

export QPROP_VALIDITY_REWARD=0.3 QPROP_ADV_PER_TYPE_STD=true MULTI_SESSION_QGEN_FIXES_20261117=true MULTI_SESSION_ORDER_TASK_ENV=false MULTI_SESSION_ORDER_DATED_CANDIDATES=8 SELF_JUDGE_CHOICE_RULE=true MULTI_SESSION_LIST_GATE_V_ADVISORY=true
export MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION=0.7 MULTI_SESSION_VALID_QUESTIONS_PER_SESSION=8 MULTI_SESSION_PROPOSER_MAX_REFILL_ROUNDS=2 MULTI_SESSION_PROPOSER_REFILL_PER_SESSION=true MULTI_SESSION_PROPOSER_REFILL_MAX_SLOTS=64 MULTI_SESSION_WRITER_RETURN_GAMMA=0.25 MULTI_SESSION_WRITER_QD_LOCAL_EDITS=true MULTI_SESSION_RETENTION_EXAM_SLOTS=16
export QPROP_REWARD=between_branch MULTI_SESSION_QUESTION_TURN_ID_CONTRACT=true MULTI_SESSION_LIST_RELATED_TURNS=8 MULTI_SESSION_LIST_LOOSE_GOLD=true ANSWER_REWARD_LIST_ITEM_F1=true MULTI_SESSION_MULTIHOP_LIST_SHARE=0.75
export PREFIX_BUDGET_RATIO=0.40 VALIDATION_REFERENCE_BUDGET_RATIO=0.0 MAX_ACTOR_CKPT_TO_KEEP=1 MAX_CRITIC_CKPT_TO_KEEP=1 MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT=true MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE=true
export STAGE4_QUOTA="{single_hop:0.334,multi_hop:0.333,temporal:0.333}"

# PAPER TABLE 1 — Model Families: Llama-3.2-3B-Instruct + MemSP (20 steps from scratch, SmolLM3 stabilization: KL=0.05, lr=1.5e-6, writer*0.5, gentle size cost)
export ACTOR_PATH=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--unsloth--Llama-3.2-3B-Instruct/snapshots/006f5dcd1393c3add266de40994ba96225e9689d
export QUARK_SEARCH_CHAT_TEMPLATE=llama3p1
export SGLANG_REASONING_PARSER=null
export WRITER_FOLLOWUP_THINK_FIRST=false
export KL_LOSS_COEF=0.05
export LEARNING_RATE=1.5e-6
export LR_WARMUP_STEPS=2
export ROLE_LR_SCALE_WRITER=0.5
export PREFIX_REFRESH_N_CANDIDATES=4

# 4x H100 settings
export ROLLOUT_TP=2
export ULYSSES_SP=2
export FREE_CACHE_ENGINE=True
export ROLLOUT_GPU_MEM_UTIL=0.25
export PPO_MAX_TOKEN_LEN_PER_GPU=24576
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export SGLANG_MAX_RUNNING_REQUESTS=128
export REF_PARAM_OFFLOAD=false
export ACTOR_OPTIMIZER_OFFLOAD=false
export VERL_ADAMW_FUSED=1

export MEMORY_EMBEDDING_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/models/bge-large-en-v1.5
export MEMORY_EMBEDDING_DEVICE=cpu
export TOOL_TOPK=36
export WRITER_SIZE_COST_LAMBDA=0.02
export WRITER_SIZE_COST_FREE_FILL=0.85
export WRITER_SIZE_COST_NO_REFUND=true
export WRITER_MEMORY_CITATIONS=true
export SOLVER_TASK_ANSWER_CONTRACT=true
export SOLVER_SEARCH_EFFICIENCY_PENALTY=0.0
export VALIDATION_POST_RETRIEVAL_SYNTHESIS=true
export VALIDATION_SYNTH_ALL_QTYPES=true
export VALIDATION_SYNTH_GREEDY=true

export RESUME_MODE=disable
export TOTAL_STEPS=20
export SAVE_FREQ=1
export TEST_FREQ=5
export KEEP_BEST_CHECKPOINT=true
export VAL_BEFORE_TRAIN=False
export LOGGER=console,tensorboard,wandb

export RUN=paper_20261205_625474_llama32_3b_v17_T6_kl005_lr15e6_20steps
export STAGED_SRC=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
bash "$STAGED_SRC/scripts/launch_real_training.sh" "$RUN" "$STAGED_SRC"
