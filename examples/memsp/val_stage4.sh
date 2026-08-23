#!/bin/bash
# Stage-4 validation: zero-shot official-QA eval of a checkpoint on the HELD-OUT
# streams (conv-26, conv-49 — never seen in stage-4 training) + LongMemEval(100).
#   bash examples/memsp/val_stage4.sh <global_step>          # s4 checkpoint
#   bash examples/memsp/val_stage4.sh init                   # s2_leg2 baseline
set -euo pipefail

STEP=${1:?usage: val_stage4.sh <global_step|init>}
WS=/hkfs/work/workspace/scratch/tum_eyi5958-myspace3
REPO=$WS/projects/harness/SSP
PY=$WS/miniconda3/envs/ssp_ms3/bin/python
# Slurm allocations are ephemeral -- these must be set per allocation
# (e.g. SERVE_JOB=4837443 SERVICE_HOST=hkn1959), not left pointed at a dead job.
SERVE_JOB="${SERVE_JOB:?set SERVE_JOB to the current jobid hosting the eval GPU}"
SERVICE_HOST="${SERVICE_HOST:?set SERVICE_HOST to that jobid node}"
PORT=5003
VAL_CONVS="conv-26,conv-49"

if [ "$STEP" = "init" ]; then
    # from-scratch baseline = the base model itself; the judge endpoint serves the
    # same weights (Qwen2.5-7B-Instruct), so no extra model server is needed
    TAG=base7b_baseline
    BASE_URL=http://${SERVICE_HOST}:5000/v1
    MODEL=judge
else
    RUN_DIR=${RUN_DIR:-train_s4}
    HF=$REPO/outputs/$RUN_DIR/hf_step_${STEP}
    TAG=${RUN_DIR#train_}_step${STEP}
    if [ ! -d "$HF" ]; then
        $PY -m verl.model_merger merge --backend fsdp \
            --local_dir $REPO/outputs/$RUN_DIR/ckpt/global_step_${STEP}/actor --target_dir "$HF"
    fi
fi

if [ "$STEP" != "init" ]; then
# free the eval GPU slot, then serve
srun --jobid=$SERVE_JOB --overlap -N1 -n1 bash -c \
  "pkill -u \$USER -f 'vllm serve.*port $PORT' || true" >/dev/null 2>&1 || true
sleep 10
srun --jobid=$SERVE_JOB --overlap -N1 -n1 bash -c "
  export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
  $WS/miniconda3/envs/stealth/bin/vllm serve $HF \
      --host 0.0.0.0 --port $PORT --served-model-name trained \
      --gpu-memory-utilization 0.85 --max-model-len 16384" \
  > $WS/projects/harness/val_server_${TAG}.log 2>&1 &
SERVE_PID=$!
for i in $(seq 1 60); do
    curl -s --max-time 5 http://${SERVICE_HOST}:$PORT/v1/models >/dev/null 2>&1 && break
    sleep 10
done
BASE_URL=http://${SERVICE_HOST}:$PORT/v1
MODEL=trained
fi

$PY $REPO/examples/memsp/eval_zero_shot.py \
    --base-url $BASE_URL --model $MODEL \
    --judge-url http://${SERVICE_HOST}:5000/v1 --judge-model judge \
    --benchmark locomo --mode memory --conv-ids "$VAL_CONVS" \
    --workers 24 --tag "${TAG}_valconvs"

# fast feedback during training: held-out LoCoMo only. LME runs once, on the
# final checkpoint (init's LME already exists: longmemeval_memory_s2_leg2_step60)
if [ "$STEP" = "60" ]; then
    $PY $REPO/examples/memsp/eval_zero_shot.py \
        --base-url $BASE_URL --model $MODEL \
        --judge-url http://${SERVICE_HOST}:5000/v1 --judge-model judge \
        --benchmark longmemeval --limit 100 --workers 24 --tag "$TAG"
fi

kill ${SERVE_PID:-0} 2>/dev/null || true
srun --jobid=$SERVE_JOB --overlap -N1 -n1 bash -c \
  "pkill -u \$USER -f 'vllm serve.*port $PORT' || true" >/dev/null 2>&1 || true
echo "=== val done: $TAG ==="
