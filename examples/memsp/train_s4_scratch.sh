#!/bin/bash
# Stage 4: ops episodes (stage 2) + live cross-time proposer (M7) — full self-play
# at stream scale. Proposer sees M_k as context + raw prefix/new session spans;
# gates verify against raw text; live slots capped at 2/4 (collusion insurance).
# Init = stage-2 leg2 step-60 (ops-trained). Services on hkn1952 (memory :8101).
# Run ON a compute node: srun --jobid=<id> --overlap ... bash examples/memsp/train_s4_scratch.sh

set -x
ulimit -n 65535

WS=/hkfs/work/workspace/scratch/tum_eyi5958-myspace2
REPO=$WS/projects/harness/SSP
VERL=$WS/projects/harness/verl
source $WS/miniconda3/etc/profile.d/conda.sh
conda activate ssp

HFHUB=$HOME/.cache/huggingface/hub
# Overridable for model-family comparisons (Phase 6); defaults to Qwen2.5-7B.
ACTOR_PATH=${ACTOR_PATH:-$(ls -d $HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/ | head -1)}
ACTOR_PATH=${ACTOR_PATH%/}
CRITIC_PATH=$ACTOR_PATH   # unused under GRPO but the config requires a valid path
REWARD_PATH=$ACTOR_PATH

TRAIN_FILE=${TRAIN_FILE:-$REPO/data/streams/stage4_simple_writer_train.parquet}
VAL_FILE=${VAL_FILE:-$REPO/data/streams/stage4_simple_writer_val.parquet}
TRAIN_FILES_STR="[$TRAIN_FILE]"
TEST_FILES_STR="[$VAL_FILE]" # stream-disjoint: conv-26/49

RUN_NAME=${RUN_NAME:-train_s4_scratch_control}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${RUN_NAME#train_}}
OUTPUT_DIR=$REPO/outputs/$RUN_NAME
SAVE_CHECKPOINT_DIR=$OUTPUT_DIR/ckpt
export TENSORBOARD_DIR=$OUTPUT_DIR/tb
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/val $OUTPUT_DIR/rollout $OUTPUT_DIR/tb

# Frozen external judge. Override these for a stronger OpenAI-compatible server,
# e.g. GPT-OSS-120B, without changing the shared trainable Qwen policy.
JUDGE_BASE_URL=${JUDGE_BASE_URL:-http://hkn1956:5000/v1}
# The current GPT-OSS vLLM service exposes its canonical Hugging Face model ID
# (see /v1/models), not the old local alias "judge".  Keep this overridable for
# other OpenAI-compatible servers, but make the production default valid.
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}
JUDGE_VOTES=${JUDGE_VOTES:-3}
# Each item requests JUDGE_VOTES completions.  Six simultaneous experiments at
# 32 workers create up to 576 in-flight generations across two GPT-OSS servers,
# which causes long queues and empty/truncated completions during synchronized
# validation.  Eight workers keeps both servers busy without the burst overload.
JUDGE_WORKERS=${JUDGE_WORKERS:-8}
VALIDATION_MAX_BATCHES=${VALIDATION_MAX_BATCHES:-999} # all held-out windows (both LoCoMo conversations)
export QUARK_BASE_URL=$JUDGE_BASE_URL
export QUARK_MODEL=$JUDGE_MODEL
export QUARK_SEARCH_CHAT_TEMPLATE=${QUARK_SEARCH_CHAT_TEMPLATE:-qwen2p5}
SEARCH_IP=${SEARCH_IP:-hkn1956}
# Accept the older MEMORY_URL spelling as a compatibility alias, then use one
# normalized value everywhere.  Previously a misspelled override silently fell
# back to a stale node and was only discovered after model initialization.
MEMORY_SERVER_URL=${MEMORY_SERVER_URL:-${MEMORY_URL:-http://${SEARCH_IP}:8101}}

# Fail before allocating Ray/FSDP state when either external service is wrong.
JUDGE_MODELS_JSON=$(curl -fsS --max-time 10 "${JUDGE_BASE_URL%/}/models") || {
    echo "Judge service is unreachable: ${JUDGE_BASE_URL}" >&2
    exit 2
}
grep -Fq "\"id\":\"${JUDGE_MODEL}\"" <<<"$JUDGE_MODELS_JSON" || {
    echo "Judge model '${JUDGE_MODEL}' is not served by ${JUDGE_BASE_URL}" >&2
    echo "Available models: ${JUDGE_MODELS_JSON}" >&2
    exit 2
}
curl -fsS --max-time 10 "${MEMORY_SERVER_URL%/}/openapi.json" >/dev/null || {
    echo "Memory service is unreachable: ${MEMORY_SERVER_URL}" >&2
    exit 2
}

export PYTHONPATH=$VERL:$REPO
export REPO_DIR=$REPO
export LOG_LEVEL=DEBUG
export SELF_PLAY_DEBUG=True
export NCCL_TIMEOUT=72000000
export TORCH_DISTRIBUTED_TIMEOUT=72000
export LANG=en
export HF_HUB_OFFLINE=1
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
# module CUDA 12.4 libs shadow the cu126 pip wheels (nvJitLink symbol mismatch).
# Rebuild LD_LIBRARY_PATH from the pip nvidia wheel libs so subprocesses
# (torch_memory_saver LD_PRELOAD, sglang engine) resolve consistent cu126 libs.
NVLIBS=$(ls -d $WS/miniconda3/envs/ssp/lib/python3.10/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NVLIBS}$WS/miniconda3/envs/ssp/lib"
# triton JIT must not use the Intel compiler (links libsvml, gone without module paths)
export CC=gcc CXX=g++
export TRITON_CACHE_DIR=$OUTPUT_DIR/triton_cache
rm -rf "$TRITON_CACHE_DIR"

TOOL_CONFIG_SOURCE=$REPO/examples/sglang_multiturn/config/tool_config/memory_search_tool_config.yaml
# Every concurrent run owns its resolved endpoints. Mutating the repository-wide
# YAML made launches race with one another and made old runs irreproducible.
TOOL_CONFIG=$OUTPUT_DIR/memory_search_tool_config.yaml
cp "$TOOL_CONFIG_SOURCE" "$TOOL_CONFIG"
sed -i "s|http://[0-9a-zA-Z.]*:8000/retrieve|http://${SEARCH_IP}:8000/retrieve|g" "$TOOL_CONFIG"
# The tool config's memory_service_url is a separate hardcoded host:port that
# the sed above never touched (it only matched a :8000/retrieve pattern this
# file doesn't contain) -- every run silently kept using whatever host was
# baked in last, regardless of SEARCH_IP/MEMORY_SERVER_URL. Slurm allocations
# are ephemeral, so a stale hostname here means the writer/solver's memory
# tool silently points at a dead node. Keep it in lockstep with the trainer's
# own memsp.memory_server_url.
sed -i "s|memory_service_url:.*|memory_service_url: \"${MEMORY_SERVER_URL}\"|" "$TOOL_CONFIG"
# Overridable retrieval backend/topk. bm25 (default) matches every prior run;
# dense/hybrid require the target memory server to have been started with
# --embedding_model, or its /search calls raise (see memory_server.py).
TOOL_BACKEND=${TOOL_BACKEND:-bm25}
TOOL_TOPK=${TOOL_TOPK:-8}
# NOTE: use '@' as the sed delimiter here, not '|' -- the replacement text
# itself contains literal '|' characters (the "bm25 | dense | hybrid" comment),
# which previously broke the 's|...|...|' expression ("unknown option to `s'")
# and silently left backend at its old value with no script-level failure
# (this file has `set -x` but not `set -e`). Confirmed 2026-07-21: every run
# launched with TOOL_BACKEND=dense/hybrid to date actually trained on bm25.
sed -i "s@backend:.*@backend: \"${TOOL_BACKEND}\"             # bm25 | dense | hybrid@" "$TOOL_CONFIG"
sed -i "s|topk:.*|topk: ${TOOL_TOPK}|" "$TOOL_CONFIG"
if ! grep -q "backend: \"${TOOL_BACKEND}\"" "$TOOL_CONFIG"; then
    echo "FATAL: failed to set tool backend to '${TOOL_BACKEND}' in ${TOOL_CONFIG} -- refusing to silently train against the wrong backend." >&2
    exit 1
fi

MAX_TURNS=4
TRAIN_METHOD=grpo
# Stage 4 is three-player self-play by default. Controls must explicitly set
# LIVE_PROPOSER=false so a missing environment override cannot silently turn a
# self-play experiment into writer/solver-only training.
LIVE_PROPOSER=${LIVE_PROPOSER:-true}
TRAIN_PROPOSER_UPDATES=${TRAIN_PROPOSER_UPDATES:-true}
PREFIX_MAX_AGE_STEPS=${PREFIX_MAX_AGE_STEPS:-5}
PREFIX_KL_THRESHOLD=${PREFIX_KL_THRESHOLD:-0.02}
# Best-of-N refresh (2026-07-20): default 1 reproduces prior exact behavior
# (temperature forced to 0.0 for a single candidate). Set >1 to draw multiple
# independent full rollouts and keep the richest one that stays contract-valid,
# guarding against one unlucky greedy sample being cached for a whole window.
PREFIX_REFRESH_N_CANDIDATES=${PREFIX_REFRESH_N_CANDIDATES:-1}
PREFIX_REFRESH_TEMPERATURE=${PREFIX_REFRESH_TEMPERATURE:-0.7}
PREFIX_REFRESH_CONTRACT_VALID_FLOOR=${PREFIX_REFRESH_CONTRACT_VALID_FLOOR:-0.7}
PREFIX_BUDGET_BASE=${PREFIX_BUDGET_BASE:-2500}
PREFIX_BUDGET_RATIO=${PREFIX_BUDGET_RATIO:-0.45}
QPROP_REWARD=${QPROP_REWARD:-intermediate_difficulty}
TOTAL_STEPS=${TOTAL_STEPS:-60}
# Whichever of total_epochs/total_training_steps is hit first stops training.
# The default of 10 assumes the default (larger) TRAIN_FILE. With the small
# locomo_1train_conv50.parquet stream (24 windows / batch_size 8 = 3
# steps/epoch), 10 epochs = 30 steps and silently truncates a TOTAL_STEPS=60
# run half way with no error - confirmed 2026-07-19 on two from-scratch runs
# that stopped cleanly (exit 0) at step 30. Set TOTAL_EPOCHS>=30 explicitly
# for that stream so total_training_steps is always the binding constraint.
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}
BATCH_SIZE=${BATCH_SIZE:-8}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
MAX_PROMPT_LENGTH=8192
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1536}
PPO_MAX_TOKEN_LEN_PER_GPU=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))
ROLLOUT_TP=${ROLLOUT_TP:-2}
# Each live question is evaluated across four writer alternatives, so two solver
# samples already provide up to eight outcomes per candidate without doubling
# the dominant generation cost.
ROLLOUT_N=${ROLLOUT_N:-2}
WRITER_N=${WRITER_N:-4}
# verl's FSDPOptimizerConfig default (1.0) still lets a single bad step move
# the shared policy far enough to matter - a raw pre-clip grad_norm of 3-4.6
# was observed on the writer role right before it locked permanently onto
# byte-identical malformed output for 12+ consecutive steps (2026-07-19,
# kl03_musize0_rep2). Exposed so a tighter value can be tested directly.
GRAD_CLIP=${GRAD_CLIP:-1.0}
# Circuit breaker distinct from GRAD_CLIP: rescaling still applies a spiked
# update, just smaller. This skips the writer's optimizer step outright above
# the threshold. Root-caused 2026-07-20: dense-seed1's collapse (step 41)
# showed grad_norm 3.5->6.1 and mem_budget_frac 0.78->0.14 in the same step;
# healthy runs stayed under ~4.7 throughout. Empty means off (verl default).
GRAD_NORM_SKIP_THRESHOLD=${GRAD_NORM_SKIP_THRESHOLD:-}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}
LEARNING_RATE=${LEARNING_RATE:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
# GRPO is the reference writer recipe.  REINFORCE++ must be an explicit
# ablation: the no-GRPO arm collapsed after step 20 when the old default was
# inherited accidentally by a relaunch.
WRITER_ADV_ESTIMATOR=${WRITER_ADV_ESTIMATOR:-grpo}
MU_SIZE_PENALTY=${MU_SIZE_PENALTY:-0.01}
WRITER_INVALID_PENALTY=${WRITER_INVALID_PENALTY:--1.0}
QPROP_N=${QPROP_N:-16}
QUESTIONS_PER_DIALOG=${QUESTIONS_PER_DIALOG:-10}
# Default to an equal live/offline mix. The trainer also clamps this value so
# the explicit new/retention anchors can never be displaced by live questions.
LIVE_QUESTIONS_MAX=${LIVE_QUESTIONS_MAX:-2}
OFFLINE_NEW_QUESTIONS=${OFFLINE_NEW_QUESTIONS:-2}
OFFLINE_RETENTION_QUESTIONS=${OFFLINE_RETENTION_QUESTIONS:-2}
ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-True}
# SGLang's torch_memory_saver sleep/wake path intermittently faults while
# restoring static state on H200 (CUDA illegal memory access).  The 7B policy
# plus TP=2 rollout stays within measured device headroom while resident, so
# default to the stable no-sleep path; it remains overridable for other hosts.
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-False}
# This SGLang build loads TorchMemorySaver while constructing its model runner,
# even when free_cache_engine is disabled. TorchMemorySaver rejects PyTorch's
# expandable-segments allocator at initialization, so it must stay unset for
# every SGLang rollout configuration.
unset PYTORCH_CUDA_ALLOC_CONF
FSDP_TYPE=fsdp

# quarl.main_rl initializes a local Ray runtime with the four Slurm-visible GPUs.
# Starting it through `python -m ray.scripts.scripts` is fragile with newer Click
# versions (Sentinel deepcopy failure) and is unnecessary for a single-node run.
ray stop --force >/dev/null 2>&1 || true

python3 -m quarl.main_rl \
    quark.task_type=quark_deep_search \
    algorithm.adv_estimator=grpo \
    data.train_files=${TRAIN_FILES_STR} \
    data.val_files=${TEST_FILES_STR} \
    data.train_batch_size=${BATCH_SIZE} \
    data.val_batch_size=${BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.shuffle=True \
    data.custom_cls.name=null \
    actor_rollout_ref.model.path=${ACTOR_PATH} \
    actor_rollout_ref.actor.optim.lr=${LEARNING_RATE} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.grad_clip=${GRAD_CLIP} \
    $( [ -n "${GRAD_NORM_SKIP_THRESHOLD}" ] && echo "actor_rollout_ref.actor.grad_norm_skip_threshold=${GRAD_NORM_SKIP_THRESHOLD}" ) \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.strategy=${FSDP_TYPE} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.offload_policy=True \
    actor_rollout_ref.actor.clip_ratio_high=0.285 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.name=sglang_async \
    actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER} \
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE} \
    actor_rollout_ref.rollout.multi_turn.format=quark \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS} \
    actor_rollout_ref.rollout.multi_turn.use_inference_chat_template=False \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.6} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.ref.strategy=${FSDP_TYPE} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.kl_penalty='low_var_kl' \
    algorithm.gamma=1.0 \
    critic.optim.lr=1e-5 \
    critic.ppo_micro_batch_size_per_gpu=1 \
    critic.strategy=${FSDP_TYPE} \
    critic.model.use_remove_padding=True \
    critic.model.path=${CRITIC_PATH} \
    critic.model.enable_gradient_checkpointing=True \
    critic.model.fsdp_config.param_offload=True \
    critic.model.fsdp_config.optimizer_offload=True \
    reward_model.enable=False \
    reward_model.strategy=${FSDP_TYPE} \
    reward_model.model.type=default \
    reward_model.model.path=${REWARD_PATH} \
    reward_model.model.use_remove_padding=True \
    reward_model.max_length=$PPO_MAX_TOKEN_LEN_PER_GPU \
    reward_model.micro_batch_size_per_gpu=1 \
    reward_model.model.fsdp_config.param_offload=True \
    reward_model.reward_manager=quark \
    +custom_reward_functions.quark_score.labels=['unknown'] \
    +custom_reward_functions.quark_score.integration=sum \
    quark.diff_val_reward_fn_config.reward_model.reward_manager=naive_with_prompt \
    quark.diff_val_reward_fn_config.custom_reward_function.path=$REPO/quarl/reward/score/search_eval_score.py \
    quark.diff_val_reward_fn_config.custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=memsp \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.val_before_train=True \
    trainer.val_only=${VAL_ONLY:-False} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR} \
    trainer.rollout_data_dir=$OUTPUT_DIR/rollout \
    trainer.validation_data_dir=$OUTPUT_DIR/val \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.total_training_steps=${TOTAL_STEPS} \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    +actor_rollout_ref.rollout.val_kwargs.frequency_penalty=0 \
    +actor_rollout_ref.rollout.val_kwargs.repetition_penalty=1 \
    +actor_rollout_ref.rollout.repetition_penalty=1 \
    self_play.enable=True \
    self_play.lang=en \
    self_play.save_freq=5 \
    self_play.use_rag_filter=True \
    self_play.noisy_RAG_materials=4 \
    self_play.proposer.enable=True \
    self_play.proposer.warm_up_steps=-1 \
    self_play.proposer.format_penalty=0 \
    self_play.proposer.n=${WRITER_N} \
    self_play.proposer.reward_type=1-acc \
    self_play.proposer.adv_estimator=grpo \
    self_play.proposer.right=1.0 \
    self_play.proposer.left=0.0 \
    self_play.extraction_failure.strategy=reuse \
    self_play.solver.enable=True \
    self_play.dynamic_sampling.enable=False \
    self_play.reward_dynamic_sampling.enable=False \
    self_play.use_search_terms_filter=False \
    self_play.extraction_failure.reuse_success_rate_threshold=1.0 \
    self_play.combine_update=False \
    self_play.mini_epochs=1 \
    self_play.extraction_failure.pool_clear_interval=10 \
    self_play.answer_pattern=question \
    self_play.validate_config=True \
    self_play.extraction_failure.keep_ratio=0 \
    memsp.enable=True \
    memsp.question_pool=$REPO/data/question_pools/stage1_pool_v2.jsonl \
    memsp.memory_server_url=${MEMORY_SERVER_URL} \
    memsp.require_memory_tokenizer=True \
    memsp.questions_per_dialog=${QUESTIONS_PER_DIALOG} \
    memsp.offline_new_questions=${OFFLINE_NEW_QUESTIONS} \
    memsp.offline_retention_questions=${OFFLINE_RETENTION_QUESTIONS} \
    memsp.memory_budget_tokens=1024 \
    memsp.stage=4 \
    memsp.writer_adv_estimator=${WRITER_ADV_ESTIMATOR} \
    memsp.mu_size_penalty=${MU_SIZE_PENALTY} \
    memsp.writer_invalid_penalty=${WRITER_INVALID_PENALTY} \
    memsp.prefix_refresh.max_age_steps=${PREFIX_MAX_AGE_STEPS} \
    memsp.prefix_refresh.kl_threshold=${PREFIX_KL_THRESHOLD} \
    memsp.prefix_refresh.n_candidates=${PREFIX_REFRESH_N_CANDIDATES} \
    memsp.prefix_refresh.temperature=${PREFIX_REFRESH_TEMPERATURE} \
    memsp.prefix_refresh.contract_valid_floor=${PREFIX_REFRESH_CONTRACT_VALID_FLOOR} \
    memsp.prefix_refresh.budget_base=${PREFIX_BUDGET_BASE} \
    memsp.prefix_refresh.budget_ratio=${PREFIX_BUDGET_RATIO} \
    memsp.m7.enable=${LIVE_PROPOSER} \
    memsp.m7.train_updates=${TRAIN_PROPOSER_UPDATES} \
    memsp.m7.reward_type=${QPROP_REWARD} \
    memsp.m7.n_candidates=${QPROP_N} \
    memsp.m7.live_questions_max=${LIVE_QUESTIONS_MAX} \
    memsp.judge.n_votes=${JUDGE_VOTES} \
    memsp.judge.workers=${JUDGE_WORKERS} \
    memsp.validation_max_batches=${VALIDATION_MAX_BATCHES}
