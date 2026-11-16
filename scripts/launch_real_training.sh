#!/usr/bin/env bash
# Real (not smoke) Stage-4 training arm: identical bootstrap (own dedicated
# memory server, readiness poll, SEARCH_IP/MEMORY_SERVER_URL wiring) to
# scripts/launch_smoke_gate.sh, but against the real 138/44-row stage4
# train/val files and a real step count instead of the 19/25-row smoke
# subset and 1 total step. Use this once launch_smoke_gate.sh has cleared a
# new axis/config; see that script's own header for why the smoke gate
# exists first.
#
# Usage: srun --overlap --jobid=<id> --ntasks=1 --nodes=1 \
#          bash scripts/launch_real_training.sh <RUN_NAME> [STAGED_REPO]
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
SERVICE_LOG=${TMPDIR:-/tmp}/${RUN_NAME}_memory_server.log
# Ray's useful crash evidence normally lives only on the compute node's local
# scratch and disappeared with all three 2026-08-30 registration failures.
# Give every attempt its own Ray root (also preventing stale session/address
# reuse inside a long-held allocation) and preserve the session logs on exit.
# Kept deliberately short: Ray's plasma_store socket path (RAY_TMPDIR +
# /ray/session_<timestamp>_<pid>/sockets/plasma_store) must fit inside
# AF_UNIX's 107-byte limit. A long RUN_NAME embedded here (e.g.
# "train_20260830_a_baseline_gatemh_on") pushed it over and made every
# 2026-08-30 real-training attempt fail in ray.init() itself. /tmp is
# node-local, so the PID alone is already unique -- no need for RUN_NAME.
RAY_TMPDIR=${TMPDIR:-/tmp}/sr$$
RAY_DIAGNOSTIC_DIR=${SSP_OUTPUT_ROOT:-$CANONICAL_REPO/outputs}/ray_diagnostics/$RUN_NAME
export RAY_TMPDIR
unset RAY_ADDRESS
mkdir -p "$RAY_TMPDIR"

# WANDB_API_KEY/HF_TOKEN live in the repo .env, not the caller's environment
# (a systemd-run transient unit starts with a near-empty env, and even an
# interactive srun --overlap shell doesn't source .env on its own).
if [[ -f "$CANONICAL_REPO/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$CANONICAL_REPO/.env"
    set +a
fi

# LOGGER defaults to tensorboard on, and tensorboard's precompiled _pb2.py
# files were built against an older protobuf than this env's installed one,
# so `from tensorboard.compat.proto import event_pb2` dies with "Descriptors
# cannot be created directly" the instant Tracking() constructs its
# tensorboard adapter (verl/utils/tracking.py). Standard documented
# workaround, not a version downgrade: fall back to the pure-Python protobuf
# implementation so the precompiled descriptors load without the C++
# extension's stricter check.
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# 2026-10-08: canonical multi-session recipe from the code snapshot being launched, before
# this script's own defaults (TOTAL_STEPS, SAVE_FREQ, ...); explicit environment values win,
# MEMSP_RECIPE=none skips it. Snapshots older than v20 have no recipe file.
if [[ -f "$STAGED_REPO/examples/memsp/recipe_multisession.env" ]]; then
    # shellcheck disable=SC1091
    source "$STAGED_REPO/examples/memsp/recipe_multisession.env"
fi

export PYTHONPATH="$SSP_VERL_ROOT:$STAGED_REPO"
export HF_HOME=$SSP_HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# Shared-filesystem allocation ownership guard.  The systemd unit and numeric
# Slurm step are the durable controller evidence; this atomic lock prevents a
# second launcher from racing between those observations.  A failed mkdir is
# never treated as stale automatically: ownership must first be resolved from
# the unit, numeric step, and compute-node processes.
if [[ -z "${SLURM_JOB_ID:-}" || ! "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "FATAL: launch_real_training.sh requires a numeric SLURM_JOB_ID" >&2
    exit 2
fi
ALLOCATION_LOCK_ROOT=${SSP_OUTPUT_ROOT:-$CANONICAL_REPO/outputs}/hourly_monitor/allocation_locks
ALLOCATION_LOCK=$ALLOCATION_LOCK_ROOT/$SLURM_JOB_ID.lockdir
mkdir -p "$ALLOCATION_LOCK_ROOT"
if ! mkdir "$ALLOCATION_LOCK"; then
    echo "FATAL: allocation $SLURM_JOB_ID already has a trainer owner: $ALLOCATION_LOCK" >&2
    exit 73
fi
ALLOCATION_LOCK_HELD=true

# 2026-10-12: MEMORY_EMBEDDING_DEVICE=cuda runs the server's dense encoder on a GPU. On cn18 (CPU cores ~13x
# slower than cn37) CPU embedding made a solver search exceed the 90 s tool timeout and killed k1 at step 2.
# 2026-10-08: cap glibc malloc arenas for the threaded memory server (277 threads kept
# freed memory per arena: 65 GB RSS with no live store; the 256 GB step was OOM-killed).
# 2026-10-24: MEMORY_EMBEDDING_GPUS puts the encoder on its own GPU. By default it inherits the trainer's
# CUDA_VISIBLE_DEVICES and lands on trainer GPU 0 (~5.3 GB); on 80 GB H100 SP=2 lanes that GPU 0 OOMed in
# update_actor (m4wc s2, m4w s9, m4c s13 of 10-23, ledger 203) while GPU 1, without it, did not.
# 2026-10-29 (ledger 299): MEMORY_EMBEDDING_MODEL picks the search encoder (default bge-small, unchanged); offline on the
# m4LR s15 val bank, bge-large + BGE query prefix ranks the gold entry first .521 vs .475.
env MALLOC_ARENA_MAX="${MEMORY_SERVER_MALLOC_ARENA_MAX:-4}" \
    ${MEMORY_EMBEDDING_GPUS:+CUDA_VISIBLE_DEVICES=$MEMORY_EMBEDDING_GPUS} python3 "$STAGED_REPO/quarl/tool/memory_server.py" \
    --host 0.0.0.0 --port "$MEMORY_PORT" --default_budget 4096 \
    --tokenizer "$ACTOR_PATH" --embedding_model "${MEMORY_EMBEDDING_MODEL:-$SSP_MODEL_ROOT/bge-small-en-v1.5}" \
    --embedding_device "${MEMORY_EMBEDDING_DEVICE:-cpu}" --embedding_provider hf \
    --entry_date_view "${ENTRY_DATE_VIEW:-last}" \
    >"$SERVICE_LOG" 2>&1 &
MEMORY_PID=$!
cleanup() {
    local ray_session ray_target
    kill "$MEMORY_PID" 2>/dev/null || true
    wait "$MEMORY_PID" 2>/dev/null || true
    # 2026-10-27: release the lock BEFORE copying the Ray logs. On `systemctl stop`
    # Slurm SIGKILLs the step ~30 s after SIGTERM; the log copy used to run first
    # and the kill landed before the rmdir, leaving a stale lock (exit 73 on the
    # next launch in the same allocation: 388457, 376699 twice on 10-27).
    if [[ "${ALLOCATION_LOCK_HELD:-false}" == true ]]; then
        # rmdir succeeds only for the exact empty directory this process
        # acquired.  Unexpected contents leave the lock in place for audit.
        rmdir "$ALLOCATION_LOCK" 2>/dev/null || true
        ALLOCATION_LOCK_HELD=false
    fi
    mkdir -p "$RAY_DIAGNOSTIC_DIR"
    # Preserve the server's own failure evidence alongside Ray logs. Node-local
    # /tmp is inaccessible once the allocation ends, including on cancellation.
    if [[ -f "$SERVICE_LOG" ]]; then
        cp -a "$SERVICE_LOG" "$RAY_DIAGNOSTIC_DIR/memory_server.log" 2>/dev/null || true
    fi
    for ray_session in "$RAY_TMPDIR"/ray/session_*; do
        [[ -d "$ray_session/logs" ]] || continue
        ray_target=$RAY_DIAGNOSTIC_DIR/$(basename "$ray_session")
        mkdir -p "$ray_target"
        cp -a "$ray_session/logs" "$ray_target/" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
export OUTPUT_ROOT=${SSP_OUTPUT_ROOT:-$CANONICAL_REPO/outputs}
export ACTOR_PATH
export RUN_NAME
export EXPERIMENT_NAME=${RUN_NAME#train_}
# Canonical split (2026-09-20; enforced by quarl/memsp/split_contract.py via
# examples/memsp/check_split_contract.py inside train_s4_scratch.sh, so no
# per-arm override can silently break it):
#   validation  conv-26, conv-49 (44 rows) -- identical for every arm so
#               validation numbers stay comparable; never trained on.
#   train       conv-30, conv-43 (official) + the 25 unlabeled historical
#               conversations locomo_hist-* (445 sessions, no QA); 493 rows.
#   locked test conv-41, 42, 44, 47, 48, 50 -- never trained on by any arm
#               following this contract. (Earlier 2026-09-01 arms trained on
#               conv-41/44/50 and are not comparable on those streams.)
# Rebuild the train file with examples/memsp/build_hist25_training_data.py.
# Rationale and audit: docs/locomo_data_provenance_and_replay.md.
# 2026-10-14: the recipe (sourced above) already defaults TRAIN_FILE to the
# k >= 7 endpoint subset (locomo_train_conv30_43_hist25_kge7.parquet, 304 rows,
# scripts/filter_endpoint_rows.py) so every horizon-8 episode has a full chain
# on a cached prefix; this line is the MEMSP_RECIPE=none fallback (all 493 rows).
export TRAIN_FILE=${TRAIN_FILE:-$CANONICAL_REPO/data/streams/locomo_train_conv30_43_hist25.parquet}
export SESSIONS_PARQUET=${SESSIONS_PARQUET:-$CANONICAL_REPO/data/streams/locomo_sessions_with_hist25.parquet}
export VAL_FILE=${VAL_FILE:-$CANONICAL_REPO/data/streams/stage4_small_writer_val.parquet}
# Held-out test pass on the final in-memory model (no checkpoint needed).
# OFF by default: enable only for the final, validation-selected configuration,
# e.g. FINAL_TEST_FILE=$CANONICAL_REPO/data/streams/locomo_6test_conv41_42_44_47_48_50.parquet
# (the six LoCoMo conversations used by neither training nor validation).
export FINAL_TEST_FILE=${FINAL_TEST_FILE:-}
export MEMORY_SERVER_URL=http://${NODE_HOST}:${MEMORY_PORT}
export SEARCH_IP=$NODE_HOST
export TOTAL_STEPS=${TOTAL_STEPS:-20}
# One epoch over the small 48-row train set (train_batch_size=8) is only 6
# steps -- with TOTAL_EPOCHS=1 the trainer correctly stops there even
# though TOTAL_STEPS asks for more, exiting status=0 (not a crash) at
# "6/20". Default epochs high enough that TOTAL_STEPS is always the
# actual binding constraint.
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
export SAVE_FREQ=${SAVE_FREQ:-10}
export TEST_FREQ=${TEST_FREQ:-5}
export BATCH_SIZE=${BATCH_SIZE:-8}
export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
# Do not let Ray interpret the physical host CPU count as its Slurm budget.
# Use this step's sched_getaffinity mask and cap at 16: enough for the driver,
# TaskRunner and four colocated GPU workers without recreating an unbounded
# raylet thread/resource pool on these long-held allocations.
AVAILABLE_CPUS=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')
if (( AVAILABLE_CPUS < 6 )); then
    echo "FATAL: Ray training needs at least 6 CPUs in the Slurm step; affinity exposes $AVAILABLE_CPUS" >&2
    exit 2
fi
if (( AVAILABLE_CPUS < 16 )); then
    export RAY_NUM_CPUS=$AVAILABLE_CPUS
else
    export RAY_NUM_CPUS=16
fi
export WRITER_N=${WRITER_N:-4}
export ROLLOUT_N=${ROLLOUT_N:-4}
# 2026-10-01: 0.25 -> 0.20. The rollout engine stays resident during the actor update
# (free_cache_engine=False, required on this cluster), and the update OOM-crashed c19, c25,
# c31(v29), c30(v30) and c31(v30) short by ~0.5 GB (3.6-3.8 GB requested, 2-3 GB free on GPU 0).
# With TP=2 the engine holds ~8 GB of weights; 0.20 x 80 GB leaves ~7.5 GB of KV cache per GPU
# (about nine 22k-token sequences) and frees ~4 GB for the update. No change to training math.
# 2026-10-03: 0.20 -> 0.25 now that USE_FUSED_KERNELS (default True) cut peak allocated actor memory 55.8 -> ~42 GB.
# Arm f2 (canon_v42, 0.25): s0->s5 116 min vs 130 (e1f, 0.20), bootstrap 74 vs 88 min, peak allocated 42.3 GB,
# reserved 57.2 GB, s5 val clean. 42 + 0.25 x 80 = ~62 GB of 80 vs ~72 GB at the old crash point. With fused kernels
# off, set ROLLOUT_GPU_MEM_UTIL=0.20 (the OOM history above applies).
# 2026-10-05: no default here any more. examples/memsp/train_s4_scratch.sh owns the hardware profile (H100 0.20 /
# H200 0.35); exporting 0.25 here silently overrode it (ms3 c0/c1 ran 0.25 on both). Explicit launcher values still win.
if [[ -n "${ROLLOUT_GPU_MEM_UTIL:-}" ]]; then export ROLLOUT_GPU_MEM_UTIL; fi
export MAX_SEARCH_CALLS=3
# 2026-09-02: was PREFIX_REFRESH_N_CANDIDATES=3 (best-of-3 by final token
# count, for both bootstrap and every later refresh alike). Split into
# separate bootstrap/challenger controls in train_s4_scratch.sh -- its own
# defaults (bootstrap_max_attempts=3, matching this override's old
# generation count so bootstrap reliability is unchanged; challenger_
# attempts=1) are exactly the desired baseline here, so this real-training
# launcher no longer needs to override either one. See that script's own
# comment and program.md 2026-09-02 for the full rationale: with writer
# behavior already ~98-100% ADD / ~0% DELETE / 0-2% UPDATE, ranking
# refresh challengers by final token count structurally rewarded whichever
# rollout hoarded the most text, not the most correct memory -- measured
# consequence was LoCoMo source-span coverage falling 6-16 percentage
# points from step 0 to step 20 across every completed round-6 arm.
# Steady-state refresh now uses prefix_challenger_passes_promotion_gate
# (memsp_ray_trainer.py) instead of ranking. Still open: prefix refresh
# still decodes at temperature=0.0 when challenger_attempts==1, vs the
# trainable writer's sampled rollouts.
# train_s4_scratch.sh's own default is console,tensorboard,wandb -- unlike
# the smoke gate (which deliberately forces console-only for throwaway
# 1-step runs), a real training arm should keep that default so it actually
# gets tracked.
export LOGGER=${LOGGER:-console,tensorboard,wandb}

cd "$STAGED_REPO"
set +e
bash "$STAGED_REPO/examples/memsp/train_s4_scratch.sh" \
    memsp.m7.enable_solver_verification=true \
    memsp.m7.verification_f1_threshold=0.5 \
    memsp.m7.gate_a_hard_reject=true \
    ${ANSWER_FORM_HARD_REJECT_QTYPES:+memsp.m7.answer_form_hard_reject_qtypes=${ANSWER_FORM_HARD_REJECT_QTYPES}} \
    memsp.m7.single_hop_clause_answers="${PROPOSER_CLAUSE_ANSWERS:-false}" \
    memsp.m7.enable_gate_mh="${ENABLE_GATE_MH:-true}" \
    memsp.m7.gate_mh_require_union_support="${GATE_MH_REQUIRE_UNION_SUPPORT:-false}" \
    memsp.writer_grounding_gated_f1="${WRITER_GROUNDING_GATED_F1:-false}" \
    memsp.m7.writer_semantic_preservation_check="${WRITER_SEMANTIC_PRESERVATION_CHECK:-false}" \
    memsp.gates.same_step_semantic_dedup="${GATE_D_SAME_STEP_SEMANTIC_DEDUP:-false}" \
    memsp.validation_max_batches="${VALIDATION_MAX_BATCHES:-999}" \
    memsp.validation_evidence_mode="${VALIDATION_EVIDENCE_MODE:-writer_search}" \
    "memsp.final_test_files=[${FINAL_TEST_FILE}]"
status=$?
set -e
echo "REAL_TRAINING_RESULT status=$status run=$RUN_NAME staged_repo=$STAGED_REPO"
exit "$status"
