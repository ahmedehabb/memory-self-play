#!/usr/bin/env bash
# Overfit ladder: instead of debugging on the full 5-conversation/whole-session
# setup where problems from simple mechanisms and problems from combined-config
# complexity are impossible to tell apart, start from the smallest possible
# unit (one conversation, one session, empty starting memory) and grow one
# axis at a time, analyzing every role's raw output at each stage. The parquet
# stream IDs are shared, but from 2026-08-14 validation deliberately rebuilds
# and scores the complete conversation while training prefixes remain capped
# to the stage. Consequently full-validation values are not directly comparable
# with older stage-scoped validation runs.
#
# Usage: srun --overlap --jobid=<id> --ntasks=1 --nodes=1 \
#          bash scripts/launch_overfit_ladder.sh <STAGE_NAME> <RUN_NAME>
# STAGE_NAME in: stage0_k0 stage1_k0to2 stage2_k0to9 stage3_k0to19 stage4_full_conv41
# A promotion/scaling scout may keep the stage-4 mechanism while supplying
# explicit train/validation files through LADDER_{TRAIN,VAL}_FILE_OVERRIDE.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 STAGE_NAME RUN_NAME" >&2
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/ssp_runtime.sh"
ssp_activate
WS=$SSP_WORKSPACE_ROOT
CANONICAL_REPO=$SSP_REPO_ROOT
STAGED_REPO=${STAGED_REPO:-$CANONICAL_REPO}
STAGE_NAME=$1
RUN_NAME=$2
QWEN_REVISION=${QWEN_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}
# train_s4_scratch.sh requires ACTOR_PATH under $SSP_HF_HOME/hub specifically
# (a deliberate reproducibility guard); the flat $SSP_MODEL_ROOT/Qwen3-8B
# download does not satisfy it. See scripts/setup_ssp_models.sh's second,
# cache-layout download and program.md 2026-08-29 "three more cluster-
# migration launcher bugs" entry.
ACTOR_PATH=${ACTOR_PATH:-$SSP_HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$QWEN_REVISION}
MEMORY_PORT=${MEMORY_PORT:-18104}
NODE_HOST=$(hostname -s)
SERVICE_LOG=${TMPDIR:-/tmp}/${RUN_NAME}_memory_server.log

DEFAULT_DATA_FILE="$CANONICAL_REPO/data/streams/overfit_ladder/${STAGE_NAME}.parquet"
TRAIN_DATA_FILE=${LADDER_TRAIN_FILE_OVERRIDE:-$DEFAULT_DATA_FILE}
# Even a one-conversation capacity ladder needs a disjoint validation signal.
# Reusing the training conversation made the old Stage-4 number an in-domain
# pipeline probe, not validation.  An explicit override may choose another
# held-out file, but the overlap check below always rejects shared stream_ids.
DEFAULT_VAL_DATA_FILE="$CANONICAL_REPO/data/streams/locomo_2val_conv26_49_full.parquet"
VAL_DATA_FILE=${LADDER_VAL_FILE_OVERRIDE:-$DEFAULT_VAL_DATA_FILE}
if [[ ! -f "$TRAIN_DATA_FILE" ]]; then
    echo "FATAL: no training data for '$STAGE_NAME' at $TRAIN_DATA_FILE" >&2
    exit 2
fi
if [[ ! -f "$VAL_DATA_FILE" ]]; then
    echo "FATAL: no validation data for '$STAGE_NAME' at $VAL_DATA_FILE" >&2
    exit 2
fi

# 1-indexed TRAINING cutoff. Validation is intentionally uncapped and therefore
# rebuilds the complete conversation and asks all official questions. Keeping
# this separate prevents later sessions from leaking into online training
# prefixes for a truncated ladder stage. Unset for stage4.
case "$STAGE_NAME" in
    stage0_k0)          TRAINING_SESSION_CUTOFF=1 ;;   # k0j1 covers session 1 only
    stage1_k0to2)       TRAINING_SESSION_CUTOFF=4 ;;   # k0,k1,k2(j2) covers sessions 1-4
    stage2_k0to9)       TRAINING_SESSION_CUTOFF=10 ;;  # k0..k9 covers sessions 1-10
    stage3_k0to19)      TRAINING_SESSION_CUTOFF=21 ;;  # k0..k19(j2) covers sessions 1-21
    stage4_full_conv41) TRAINING_SESSION_CUTOFF= ;;
    *)
        echo "FATAL: no session-cutoff mapping for stage '$STAGE_NAME'" >&2
        exit 2
        ;;
esac

# Same allocation-ownership lock discipline as launch_w12_axis.sh.
ALLOCATION_ID=${SLURM_JOB_ID:-}
if [[ -z "$ALLOCATION_ID" ]]; then
    echo "FATAL: SLURM_JOB_ID is required for allocation ownership" >&2
    exit 73
fi
LOCK_DIR=$CANONICAL_REPO/outputs/hourly_monitor/allocation_locks
mkdir -p "$LOCK_DIR"
ALLOCATION_LOCK=$LOCK_DIR/${ALLOCATION_ID}.lockdir
if ! mkdir "$ALLOCATION_LOCK" 2>/dev/null; then
    echo "FATAL: allocation $ALLOCATION_ID already has a trainer owner" >&2
    exit 73
fi
MEMORY_PID=
cleanup() {
    if [[ -n "$MEMORY_PID" ]]; then
        kill "$MEMORY_PID" 2>/dev/null || true
        wait "$MEMORY_PID" 2>/dev/null || true
    fi
    rmdir "$ALLOCATION_LOCK" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

export PYTHONPATH="$SSP_VERL_ROOT:$STAGED_REPO"
export HF_HOME=$SSP_HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

python3 "$CANONICAL_REPO/examples/memsp/check_train_val_stream_overlap.py" \
    --train "$TRAIN_DATA_FILE" --val "$VAL_DATA_FILE"

python3 "$STAGED_REPO/quarl/tool/memory_server.py" \
    --host 0.0.0.0 --port "$MEMORY_PORT" --default_budget 4096 \
    --tokenizer "$ACTOR_PATH" --embedding_model "$SSP_MODEL_ROOT/bge-small-en-v1.5" \
    --embedding_device cpu --embedding_provider hf \
    >"$SERVICE_LOG" 2>&1 &
MEMORY_PID=$!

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
        echo "FATAL: memory server exited; see $SERVICE_LOG" >&2
        exit 2
    fi
    sleep 1
done
http_ok "http://${NODE_HOST}:${MEMORY_PORT}/openapi.json" || {
    echo "FATAL: memory server did not become ready; see $SERVICE_LOG" >&2
    exit 2
}

export REPO_OVERRIDE=$STAGED_REPO
export DATA_REPO_OVERRIDE=$CANONICAL_REPO
export OUTPUT_ROOT=$CANONICAL_REPO/outputs
export ACTOR_PATH
export RUN_NAME
export EXPERIMENT_NAME=${RUN_NAME#train_}
export TRAIN_FILE=$TRAIN_DATA_FILE
export VAL_FILE=$VAL_DATA_FILE
export MEMORY_SERVER_URL=http://${NODE_HOST}:${MEMORY_PORT}
export SEARCH_IP=$NODE_HOST
# Many cheap steps: the point is watching reward/F1 saturate under repeated
# exposure, not covering ground. TEST_FREQ/SAVE_FREQ every 5 steps for
# intermediate readings to analyze without waiting for the full run.
export TOTAL_STEPS=${TOTAL_STEPS:-40}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-40}
export SAVE_FREQ=${SAVE_FREQ:-5}
export TEST_FREQ=${TEST_FREQ:-5}
export BATCH_SIZE=${BATCH_SIZE:-8}
export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
export WRITER_N=${WRITER_N:-4}
export ROLLOUT_N=${ROLLOUT_N:-4}
# Stage 0 has only four global writer branches (one per actor rank), so it can
# take exactly one optimizer step without replay. The large solver batch was
# silently taking 4--6 steps under the nominal "equal" setting. One step is the
# only exact, data-independent balance for the small-data ladder; increase the
# number of outer exposures instead of giving one shared-policy role more say.
export ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-1}
# Writer transactions have a strict JSON boundary and do not need the question
# proposer's high sampling temperature. Keep both roles trainable and sampled,
# but decouple writer syntax stability from proposer diversity.
export WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-0.3}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.25}
export MAX_SEARCH_CALLS=${MAX_SEARCH_CALLS:-3}
export TOOL_BACKEND=${TOOL_BACKEND:-dense}
case "$TOOL_BACKEND" in
    dense) ;;
    *)
        echo "FATAL: BM25 and hybrid retrieval are disabled by standing experiment policy; TOOL_BACKEND must be dense, got '$TOOL_BACKEND'" >&2
        exit 2
        ;;
esac
export PREFIX_REFRESH_N_CANDIDATES=${PREFIX_REFRESH_N_CANDIDATES:-3}
export ENABLE_GATE_D=${ENABLE_GATE_D:-false}
export DISABLE_NEAR_DUPLICATE_GATE=${DISABLE_NEAR_DUPLICATE_GATE:-true}
export ENABLE_GATE_MH=${ENABLE_GATE_MH:-true}
export GATE_A_HARD_REJECT=${GATE_A_HARD_REJECT:-false}
export GATE_B_HARD_REJECT=${GATE_B_HARD_REJECT:-false}
export GATE_T_HARD_REJECT=${GATE_T_HARD_REJECT:-false}
export GATE_C_HARD_REJECT=${GATE_C_HARD_REJECT:-false}
export GATE_AB_JOINT_CONTRADICTION_HARD_REJECT=${GATE_AB_JOINT_CONTRADICTION_HARD_REJECT:-false}
export ANSWER_REWARD_METRIC=${ANSWER_REWARD_METRIC:-token_f1}
case "$ANSWER_REWARD_METRIC" in
    token_f1|exact_match) ;;
    *)
        echo "FATAL: ANSWER_REWARD_METRIC must be token_f1 or exact_match, got '$ANSWER_REWARD_METRIC'" >&2
        exit 2
        ;;
esac
export LOGGER=${LOGGER:-console,tensorboard,wandb}

# Full-conversation validation is a permanent ladder invariant from generation
# V9 onward. Pass null explicitly so a staged config or inherited override
# cannot silently restore the historical stage-scoped validation behavior.
RUN_SCOPE_ARGS=(
    "memsp.validation_session_cutoff=null"
    "memsp.answer_reward_metric=$ANSWER_REWARD_METRIC"
)
if [[ -n "$TRAINING_SESSION_CUTOFF" ]]; then
    RUN_SCOPE_ARGS+=("memsp.training_session_cutoff=$TRAINING_SESSION_CUTOFF")
fi

cd "$STAGED_REPO"
set +e
bash "$STAGED_REPO/examples/memsp/train_s4_scratch.sh" \
    memsp.m7.enable_solver_verification=true \
    memsp.m7.verification_f1_threshold=0.5 \
    memsp.m7.gate_a_hard_reject=${GATE_A_HARD_REJECT} \
    memsp.m7.gate_b_hard_reject=${GATE_B_HARD_REJECT} \
    memsp.m7.gate_t_hard_reject=${GATE_T_HARD_REJECT} \
    memsp.m7.gate_c_hard_reject=${GATE_C_HARD_REJECT} \
    memsp.m7.gate_ab_joint_contradiction_hard_reject=${GATE_AB_JOINT_CONTRADICTION_HARD_REJECT} \
    memsp.m7.enable_gate_mh=${ENABLE_GATE_MH} \
    memsp.gates.enable_gate_d=${ENABLE_GATE_D} \
    memsp.disable_near_duplicate_gate=${DISABLE_NEAR_DUPLICATE_GATE} \
    memsp.require_full_training_windows=false \
    "${RUN_SCOPE_ARGS[@]}"
status=$?
set -e
exit "$status"
