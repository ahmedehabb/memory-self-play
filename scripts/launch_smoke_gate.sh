#!/usr/bin/env bash
# Pre-launch smoke gate: exercises the exact same bootstrap + gate-verification
# code paths as a real 20-step arm (prefix-refresh contract floor, seeded
# search-turn tool wiring), but against a tiny 19-row train / 25-row val
# subset (conv30 only / conv49 only -- the two dialogs that have repeatedly
# been the ones borderline on the 0.7 contract_valid_floor) and 1 total step.
# Finishes in minutes, not the ~1 hour a full val@0 on the real 138/44-row
# files costs. Run this before committing a new axis's launcher to a real
# 4-GPU 20-step allocation.
#
# Usage: srun --overlap --jobid=<id> --ntasks=1 --nodes=1 \
#          bash scripts/launch_smoke_gate.sh <RUN_NAME> [STAGED_REPO]
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 RUN_NAME [STAGED_REPO]" >&2
    exit 2
fi

WS=/hkfs/work/workspace/scratch/tum_eyi5958-myspace3
CANONICAL_REPO=$WS/projects/harness/SSP
STAGED_REPO=${2:-$WS/projects/harness/SSP_staging.Nu1yW6}
RUN_NAME=$1
ACTOR_PATH=$WS/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
MEMORY_PORT=${MEMORY_PORT:-18199}
NODE_HOST=$(hostname -s)
SERVICE_LOG=${TMPDIR:-/tmp}/${RUN_NAME}_smoke_memory_server.log

source "$WS/miniconda3/etc/profile.d/conda.sh"
conda activate "$WS/miniconda3/envs/ssp_ms3"
export PYTHONPATH="$WS/projects/harness/verl:$STAGED_REPO"
export HF_HOME=$WS/hf_home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

python3 "$STAGED_REPO/quarl/tool/memory_server.py" \
    --host 0.0.0.0 --port "$MEMORY_PORT" --default_budget 4096 \
    --tokenizer "$ACTOR_PATH" --embedding_model BAAI/bge-small-en-v1.5 \
    --embedding_device cpu --embedding_provider hf \
    >"$SERVICE_LOG" 2>&1 &
MEMORY_PID=$!
trap 'kill "$MEMORY_PID" 2>/dev/null || true; wait "$MEMORY_PID" 2>/dev/null || true' EXIT INT TERM

for _attempt in $(seq 1 120); do
    if curl -fsS --max-time 2 "http://${NODE_HOST}:${MEMORY_PORT}/openapi.json" >/dev/null; then
        break
    fi
    if ! kill -0 "$MEMORY_PID" 2>/dev/null; then
        echo "FATAL: smoke memory server exited; see $SERVICE_LOG" >&2
        exit 2
    fi
    sleep 1
done
curl -fsS --max-time 2 "http://${NODE_HOST}:${MEMORY_PORT}/openapi.json" >/dev/null || {
    echo "FATAL: smoke memory server did not become ready; see $SERVICE_LOG" >&2
    exit 2
}

export REPO_OVERRIDE=$STAGED_REPO
export DATA_REPO_OVERRIDE=$CANONICAL_REPO
export OUTPUT_ROOT=$CANONICAL_REPO/outputs
export ACTOR_PATH
export RUN_NAME
export EXPERIMENT_NAME=${RUN_NAME#train_}
export TRAIN_FILE=$CANONICAL_REPO/data/streams/smoke_conv30_train.parquet
export VAL_FILE=$CANONICAL_REPO/data/streams/smoke_conv49_val.parquet
export MEMORY_SERVER_URL=http://${NODE_HOST}:${MEMORY_PORT}
export SEARCH_IP=$NODE_HOST
export TOTAL_STEPS=1
export TOTAL_EPOCHS=1
export SAVE_FREQ=1
export TEST_FREQ=1
export BATCH_SIZE=8
export MINI_BATCH_SIZE=8
export WRITER_N=4
export ROLLOUT_N=4
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.25}
export MAX_SEARCH_CALLS=3
# Same values a real arm uses -- this is what makes the gate meaningful.
export PREFIX_REFRESH_N_CANDIDATES=${PREFIX_REFRESH_N_CANDIDATES:-3}
export SOLVER_REQUIRE_POST_SEARCH_REASONING=1
export SOLVER_REASON_ONLY_AFTER_SEARCH=1
export LOGGER=console

cd "$STAGED_REPO"
set +e
bash "$STAGED_REPO/examples/memsp/train_s4_scratch.sh" \
    memsp.m7.enable_solver_verification=true \
    memsp.m7.verification_f1_threshold=0.5 \
    memsp.m7.gate_a_hard_reject=false \
    memsp.m7.gate_b_hard_reject=false \
    memsp.m7.gate_t_hard_reject=false \
    memsp.m7.gate_c_hard_reject=false \
    memsp.m7.enable_gate_mh=false \
    memsp.gates.enable_gate_d="${ENABLE_GATE_D:-false}" \
    memsp.disable_near_duplicate_gate=true \
    memsp.validation_max_batches=4
status=$?
set -e
echo "SMOKE_GATE_RESULT status=$status run=$RUN_NAME staged_repo=$STAGED_REPO"
exit "$status"
