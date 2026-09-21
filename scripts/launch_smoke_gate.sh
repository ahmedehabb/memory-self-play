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

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/ssp_runtime.sh"
ssp_activate
WS=$SSP_WORKSPACE_ROOT
CANONICAL_REPO=$SSP_REPO_ROOT
STAGED_REPO=${2:-${STAGED_REPO:-$CANONICAL_REPO}}
RUN_NAME=$1
QWEN_REVISION=${QWEN_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}
# train_s4_scratch.sh requires ACTOR_PATH under $SSP_HF_HOME/hub specifically
# (a deliberate reproducibility guard); the flat $SSP_MODEL_ROOT/Qwen3-8B
# download does not satisfy it. See scripts/setup_ssp_models.sh's second,
# cache-layout download and program.md 2026-08-29 "three more cluster-
# migration launcher bugs" entry.
ACTOR_PATH=${ACTOR_PATH:-$SSP_HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$QWEN_REVISION}
MEMORY_PORT=${MEMORY_PORT:-18199}
NODE_HOST=$(hostname -s)
SERVICE_LOG=${TMPDIR:-/tmp}/${RUN_NAME}_smoke_memory_server.log

# 2026-09-19: WANDB_API_KEY/HF_TOKEN live in the repo .env, not the caller's
# environment (same reason launch_real_training.sh sources it); needed now
# that this gate logs to wandb by default.
if [[ -f "$CANONICAL_REPO/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$CANONICAL_REPO/.env"
    set +a
fi

# 2026-09-19: mirror launch_real_training.sh's Ray setup. Without it every
# smoke attempt today (cn34/cn20, 6 runs) died at engine/worker init with
# "CUDA error: out of memory" on idle GPUs; with it (private short RAY_TMPDIR,
# RAY_ADDRESS unset, explicit CPU budget) the same gate on cn07 completed
# val@0, 1 training step, val@1 and a checkpoint. Cause not proven beyond that
# A/B -- keep in sync with launch_real_training.sh.
RAY_TMPDIR=${TMPDIR:-/tmp}/sr$$
export RAY_TMPDIR
unset RAY_ADDRESS
mkdir -p "$RAY_TMPDIR"
if [[ -z "${RAY_NUM_CPUS:-}" ]]; then
    AVAILABLE_CPUS=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
    if (( AVAILABLE_CPUS < 6 )); then
        echo "FATAL: Ray needs at least 6 CPUs in the Slurm step; affinity exposes $AVAILABLE_CPUS" >&2
        exit 2
    fi
    if (( AVAILABLE_CPUS < 16 )); then
        export RAY_NUM_CPUS=$AVAILABLE_CPUS
    else
        export RAY_NUM_CPUS=16
    fi
fi

export PYTHONPATH="$SSP_VERL_ROOT:$STAGED_REPO"
# 2026-09-07: matches launch_real_training.sh's own fix for the same issue --
# the pinned protobuf build's C++ extension rejects tensorboard's older
# precompiled _pb2 descriptors ("Descriptors cannot be created directly").
# Force the pure-Python protobuf implementation so tensorboard logging
# doesn't crash trainer.fit() before any training step runs.
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export HF_HOME=$SSP_HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

python3 "$STAGED_REPO/quarl/tool/memory_server.py" \
    --host 0.0.0.0 --port "$MEMORY_PORT" --default_budget 4096 \
    --tokenizer "$ACTOR_PATH" --embedding_model "$SSP_MODEL_ROOT/bge-small-en-v1.5" \
    --embedding_device cpu --embedding_provider hf \
    >"$SERVICE_LOG" 2>&1 &
MEMORY_PID=$!
trap 'kill "$MEMORY_PID" 2>/dev/null || true; wait "$MEMORY_PID" 2>/dev/null || true' EXIT INT TERM

# LD_LIBRARY_PATH=$CONDA_PREFIX/lib (exported above, needed for GPU library
# loading) makes the system curl binary pick up a conda-bundled libssl that
# conflicts with /lib64/libldap.so.2 ("symbol lookup error: undefined symbol:
# EVP_md2") on this cluster's system libraries -- curl fails every attempt
# regardless of whether the server is actually up. Use the already-activated
# Python's own urllib instead, which isn't affected by this LD_LIBRARY_PATH
# override.
http_ok() {
    python3 -c "
import sys, urllib.request
try:
    urllib.request.urlopen(sys.argv[1], timeout=2)
except Exception:
    sys.exit(1)
" "$1"
}
for _attempt in $(seq 1 120); do
    if http_ok "http://${NODE_HOST}:${MEMORY_PORT}/openapi.json"; then
        break
    fi
    if ! kill -0 "$MEMORY_PID" 2>/dev/null; then
        echo "FATAL: smoke memory server exited; see $SERVICE_LOG" >&2
        exit 2
    fi
    sleep 1
done
http_ok "http://${NODE_HOST}:${MEMORY_PORT}/openapi.json" || {
    echo "FATAL: smoke memory server did not become ready; see $SERVICE_LOG" >&2
    exit 2
}

export REPO_OVERRIDE=$STAGED_REPO
export DATA_REPO_OVERRIDE=$CANONICAL_REPO
export OUTPUT_ROOT=$CANONICAL_REPO/outputs
export ACTOR_PATH
export RUN_NAME
export EXPERIMENT_NAME=${RUN_NAME#train_}
export TRAIN_FILE=${TRAIN_FILE_OVERRIDE:-$CANONICAL_REPO/data/streams/smoke_conv30_train.parquet}
export VAL_FILE=$CANONICAL_REPO/data/streams/smoke_conv49_val.parquet
# Single-conversation plumbing check, never an arm: opt out of the canonical split.
export SPLIT_CONTRACT=diagnostic
export MEMORY_SERVER_URL=http://${NODE_HOST}:${MEMORY_PORT}
export SEARCH_IP=$NODE_HOST
export TOTAL_STEPS=${TOTAL_STEPS:-1}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
export SAVE_FREQ=${SAVE_FREQ:-1}
export TEST_FREQ=${TEST_FREQ:-1}
export BATCH_SIZE=${BATCH_SIZE:-8}
export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
export WRITER_N=${WRITER_N:-4}
export ROLLOUT_N=${ROLLOUT_N:-4}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.25}
export MAX_SEARCH_CALLS=3
# 2026-09-02: was an explicit PREFIX_REFRESH_N_CANDIDATES=3 override "to
# match what a real arm uses" -- train_s4_scratch.sh's own default
# (bootstrap_max_attempts=3, challenger_attempts=1) already is what a real
# arm uses now, so this smoke gate needs no override to stay meaningful.
export SOLVER_REQUIRE_POST_SEARCH_REASONING=1
export SOLVER_REASON_ONLY_AFTER_SEARCH=1
# 2026-09-19: was console-only; wandb on by default so smoke runs are tracked
# alongside real arms (project memsp). Override LOGGER=console to disable.
export LOGGER=${LOGGER:-console,tensorboard,wandb}

cd "$STAGED_REPO"
set +e
bash "$STAGED_REPO/examples/memsp/train_s4_scratch.sh" \
    memsp.m7.enable_solver_verification=true \
    memsp.m7.verification_f1_threshold=0.5 \
    memsp.m7.gate_a_hard_reject=true \
    memsp.m7.gate_b_hard_reject=false \
    memsp.m7.gate_t_hard_reject=false \
    memsp.m7.gate_c_hard_reject=false \
    memsp.m7.parse_failure_penalty="${PROPOSER_PARSE_FAILURE_PENALTY:-0.0}" \
    memsp.m7.format_quality_rules="${FORMAT_QUALITY_RULES:-true}" \
    memsp.m7.enable_gate_mh="${ENABLE_GATE_MH:-false}" \
    memsp.m7.gate_mh_require_union_support="${GATE_MH_REQUIRE_UNION_SUPPORT:-false}" \
    memsp.m7.writer_semantic_preservation_check="${WRITER_SEMANTIC_PRESERVATION_CHECK:-false}" \
    memsp.validation_max_batches="${VALIDATION_MAX_BATCHES:-4}"
status=$?
set -e
echo "SMOKE_GATE_RESULT status=$status run=$RUN_NAME staged_repo=$STAGED_REPO"
exit "$status"
