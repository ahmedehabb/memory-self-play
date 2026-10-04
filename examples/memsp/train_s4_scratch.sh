#!/bin/bash
# Stage 4: ops episodes (stage 2) + live cross-time proposer (M7) — full self-play
# at stream scale. Proposer sees M_k plus new-session evidence; provenance maps
# old facts to raw prefix spans and gates verify against raw text.
# Init = stage-2 leg2 step-60 (ops-trained). Services on hkn1952 (memory :8101).
# Run ON a compute node: srun --jobid=<id> --overlap ... bash examples/memsp/train_s4_scratch.sh

set -euxo pipefail
ulimit -n 65535

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../../scripts/ssp_runtime.sh"
ssp_activate
WS=$SSP_WORKSPACE_ROOT
REPO=${DATA_REPO_OVERRIDE:-$SSP_REPO_ROOT}
VERL=$SSP_VERL_ROOT
# Long validation/training processes must import and execute one immutable code
# revision.  Launchers that create a snapshot set SSP_CODE_ROOT to it; direct
# interactive runs retain the historical repository-root behavior.
CODE_ROOT=${SSP_CODE_ROOT:-${REPO_OVERRIDE:-$SSP_REPO_ROOT}}

HF_HOME_ROOT=${HF_HOME_ROOT:-$SSP_HF_HOME}
HF_HUB_ROOT=$HF_HOME_ROOT/hub
# Never choose an arbitrary cached revision. An explicit ACTOR_PATH is
# preferred; auto-resolution is allowed only when exactly one snapshot exists.
if [[ -z "${ACTOR_PATH:-}" ]]; then
    shopt -s nullglob
    actor_candidates=("$HF_HUB_ROOT"/models--Qwen--Qwen3-8B/snapshots/*/)
    shopt -u nullglob
    if (( ${#actor_candidates[@]} != 1 )); then
        echo "FATAL: set ACTOR_PATH explicitly; found ${#actor_candidates[@]} Qwen3-8B snapshots" >&2
        exit 2
    fi
    ACTOR_PATH=${actor_candidates[0]}
fi
ACTOR_PATH=${ACTOR_PATH%/}
case "$ACTOR_PATH" in
    "$HF_HUB_ROOT"/*) ;;
    "$REPO"/outputs/analysis/*)
        # Inference-only audits may load a fully exported Hugging Face
        # checkpoint directly.  FSDP checkpoints are world-size dependent
        # (for example V93 step 20 has four rank shards), whereas the exported
        # model is the exact same policy in a portable one-GPU layout.  Keep
        # this narrowly scoped to repository-owned analysis exports and
        # require the files that distinguish a complete HF model from a
        # partial/accidental directory.
        if [[ "${VAL_ONLY:-False}" != True && "${VAL_ONLY:-False}" != true ]]; then
            echo "FATAL: repository analysis ACTOR_PATH is allowed only with VAL_ONLY=True" >&2
            exit 2
        fi
        if [[ ! -f "$ACTOR_PATH/config.json" || \
              ( ! -f "$ACTOR_PATH/model.safetensors" && \
                ! -f "$ACTOR_PATH/model.safetensors.index.json" ) ]]; then
            echo "FATAL: ACTOR_PATH is not a complete exported Hugging Face checkpoint: $ACTOR_PATH" >&2
            exit 2
        fi
        ;;
    *)
        echo "FATAL: ACTOR_PATH must resolve under $HF_HUB_ROOT (or a VAL_ONLY repository analysis export), got: $ACTOR_PATH" >&2
        exit 2
        ;;
esac
CRITIC_PATH=$ACTOR_PATH   # unused under GRPO but the config requires a valid path
REWARD_PATH=$ACTOR_PATH

TRAIN_FILE=${TRAIN_FILE:-$REPO/data/streams/stage4_simple_writer_train.parquet}
VAL_FILE=${VAL_FILE:-$REPO/data/streams/stage4_simple_writer_val.parquet}
TRAIN_FILES_STR="[$TRAIN_FILE]"
TEST_FILES_STR="[$VAL_FILE]" # stream-disjoint: conv-26/49

# File names are not a split guarantee: the conversation id lives inside each
# parquet row. Refuse overlap even when this launcher is invoked directly
# instead of through scripts/launch_overfit_ladder.sh.
python3 "$CODE_ROOT/examples/memsp/check_train_val_stream_overlap.py" \
    --train "$TRAIN_FILE" --val "$VAL_FILE"
# Canonical split (quarl/memsp/split_contract.py): fixed validation, no locked
# test conversation in training. Smoke gates and overfit ladders must opt out
# explicitly with SPLIT_CONTRACT=diagnostic; a real arm never should.
python3 "$CODE_ROOT/examples/memsp/check_split_contract.py" \
    --train "$TRAIN_FILE" --val "$VAL_FILE" --profile "${SPLIT_CONTRACT:-strict}"
SESSIONS_PARQUET=${SESSIONS_PARQUET:-null}

RUN_NAME=${RUN_NAME:-train_s4_scratch_control}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-${RUN_NAME#train_}}
RESUME_MODE=${RESUME_MODE:-disable}
# 2026-09-02: a disk-quota crash mid-checkpoint-save can truncate the (much
# larger) optimizer shard while leaving the model shard intact and the
# truncated file's on-disk SIZE unchanged from what a complete write would
# have produced -- `torch.load` fails on it with "failed finding central
# directory" only at actual load time, not from any size/existence check.
# Exposed as an escape hatch for exactly that recovery: default preserves
# normal resume behavior (load everything), override to e.g. "[model,extra]"
# to skip a known-corrupted optimizer shard and let the optimizer
# reinitialize from scratch rather than losing the run's model weights too.
CHECKPOINT_LOAD_CONTENTS=${CHECKPOINT_LOAD_CONTENTS:-'[model,optimizer,extra]'}
# Unbounded by upstream default (verl's max_actor_ckpt_to_keep=null) -- every
# save_freq interval keeps a full ~92GB checkpoint (model+optimizer+extra x4
# ranks) forever. 2026-09-02: this filled the shared /mnt/vast filesystem to
# 0 bytes free mid-session, silently killing/hanging multiple concurrent
# training runs (some crashed outright, others hung indefinitely in
# futex_wait on a write that never completed -- no traceback, just a dead
# training loop that still showed as a live process). verl's checkpoint
# manager already rotates old local checkpoints via shutil.rmtree once a
# save exceeds this count (verl/utils/checkpoint/fsdp_checkpoint_manager.py)
# -- it was just never wired to a launcher default. Keep 2 (not 1) so a
# resume always has a fallback if the very latest save is somehow bad.
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-2}
MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-2}
case "$RESUME_MODE" in
    disable) RESUME_FROM_PATH= ;;
    resume_path)
        if [[ -z "${RESUME_FROM_PATH:-}" || ! -d "$RESUME_FROM_PATH" ]]; then
            echo "FATAL: RESUME_MODE=resume_path requires an existing RESUME_FROM_PATH" >&2
            exit 2
        fi
        ;;
    *) echo "FATAL: RESUME_MODE must be disable or resume_path, got: $RESUME_MODE" >&2; exit 2 ;;
esac
OUTPUT_DIR=${OUTPUT_ROOT:-$REPO/outputs}/$RUN_NAME
SAVE_CHECKPOINT_DIR=$OUTPUT_DIR/ckpt
if [[ "$RESUME_MODE" == disable && -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]]; then
    echo "FATAL: fresh run requires an empty evidence directory, but $OUTPUT_DIR is nonempty" >&2
    echo "Choose a unique RUN_NAME or archive the complete old directory first." >&2
    exit 2
fi
export TENSORBOARD_DIR=$OUTPUT_DIR/tb
export WANDB_DIR=${WANDB_DIR:-$OUTPUT_DIR/wandb}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-$WS/cache/wandb-data}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-$WS/cache/wandb-cache}
mkdir -p $OUTPUT_DIR/logs $OUTPUT_DIR/val $OUTPUT_DIR/rollout $OUTPUT_DIR/tb \
    "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"

# Frozen external judge -- OPTIONAL as of 2026-08-07. Gates A/MH and the
# writer's dense reward are all empirical self-play checks against the
# CURRENT solver policy by default now (see memsp_ray_trainer.py's
# _solver_verify_gates_abc / _solver_sufficiency_check); a normal
# launch needs no judge server at all. Leave JUDGE_BASE_URL unset (the
# default). Set it explicitly only to fall back to the pre-2026-08-07
# judge-based gates via memsp.m7.enable_solver_verification=false.
JUDGE_BASE_URL=${JUDGE_BASE_URL:-}
# Equivalent judge replicas, comma-separated. Independent requests are sharded
# round-robin; a logical vote is still exactly one request, never broadcast to
# all replicas. Example for four GPUs:
#   JUDGE_BASE_URLS=http://host:5000/v1,http://host:5001/v1,http://host:5002/v1,http://host:5003/v1
JUDGE_BASE_URLS=${JUDGE_BASE_URLS:-$JUDGE_BASE_URL}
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
VALIDATION_POST_RETRIEVAL_SYNTHESIS=${VALIDATION_POST_RETRIEVAL_SYNTHESIS:-false}
VALIDATION_EVIDENCE_MODE=${VALIDATION_EVIDENCE_MODE:-writer_search}
ANSWER_REWARD_METRIC=${ANSWER_REWARD_METRIC:-token_f1}
ANSWER_REWARD_F1_BLEND=${ANSWER_REWARD_F1_BLEND:-0.0}
SELF_JUDGE_VOTES=${SELF_JUDGE_VOTES:-1}
SELF_JUDGE_PARTIAL_SCORE=${SELF_JUDGE_PARTIAL_SCORE:-0.5}
WRITER_GROUNDING_SELF_JUDGE=${WRITER_GROUNDING_SELF_JUDGE:-false}
PROPOSER_PARSE_FAILURE_PENALTY=${PROPOSER_PARSE_FAILURE_PENALTY:-0.0}
PROPOSER_NO_SEARCH_PENALTY=${PROPOSER_NO_SEARCH_PENALTY:-0.0}
# Per-branch success threshold for the proposer's difficulty reward. It
# operates on ANSWER_REWARD_METRIC, not always F1: with self_judge, 1.0 means
# only CORRECT counts and an all-PARTIAL group earns no difficulty reward.
# With token_f1, the same threshold is applied to token F1 instead.
QPROP_DIFFICULTY_SUCCESS_THRESHOLD=${QPROP_DIFFICULTY_SUCCESS_THRESHOLD:-0.0}
# 2026-09-29: nucleus/top-k truncation for every SAMPLED generation (training
# rollouts of all roles, sampled gate verification, sampled validation).
# Defaults reproduce the historical full-vocabulary sampling (1.0 / -1).
# Measured: with full-vocabulary sampling at T=0.9 the proposer's reasoning
# turns into multilingual token salad in 25-48% of outputs by step 25-30 in
# every run. Qwen3's thinking-mode recommendation is top_p 0.95 / top_k 20.
ROLLOUT_TOP_P=${ROLLOUT_TOP_P:-1.0}
ROLLOUT_TOP_K=${ROLLOUT_TOP_K:--1}
VALIDATION_SOLVER_TEMPERATURE=${VALIDATION_SOLVER_TEMPERATURE:-0.0}
GATE_A_AGREEMENT_F1=${GATE_A_AGREEMENT_F1:-}
# Optionally re-render the complete native chat after each tool result instead
# of using Quark's incremental token path. Both paths append a verified
# assistant marker; this switch is an inference-format arm, not a contract fix.
USE_INFERENCE_CHAT_TEMPLATE=${USE_INFERENCE_CHAT_TEMPLATE:-false}
export QUARK_BASE_URL=$JUDGE_BASE_URL
export QUARK_BASE_URLS=$JUDGE_BASE_URLS
export QUARK_MODEL=$JUDGE_MODEL
if [[ -z ${QUARK_SEARCH_CHAT_TEMPLATE:-} ]]; then
    if [[ $ACTOR_PATH == *Qwen3* ]]; then
        QUARK_SEARCH_CHAT_TEMPLATE=qwen3_think
    else
        QUARK_SEARCH_CHAT_TEMPLATE=qwen2p5
    fi
fi
export QUARK_SEARCH_CHAT_TEMPLATE
SEARCH_IP=${SEARCH_IP:-hkn1956}
# Accept the older MEMORY_URL spelling as a compatibility alias, then use one
# normalized value everywhere.  Previously a misspelled override silently fell
# back to a stale node and was only discovered after model initialization.
MEMORY_SERVER_URL=${MEMORY_SERVER_URL:-${MEMORY_URL:-http://${SEARCH_IP}:8101}}

# LD_LIBRARY_PATH=$CONDA_PREFIX/lib (exported by the caller for GPU library
# loading) makes the system curl binary pick up a conda-bundled libssl that
# conflicts with /lib64/libldap.so.2 ("symbol lookup error: undefined symbol:
# EVP_md2") on this cluster's system libraries -- curl fails regardless of
# whether the service is actually up. Use the already-activated Python's own
# urllib instead.
http_get() {
    python3 -c "
import sys, urllib.request
try:
    print(urllib.request.urlopen(sys.argv[1], timeout=10).read().decode())
except Exception as exc:
    print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
    sys.exit(1)
" "$1"
}

# Fail before allocating Ray/FSDP state when any configured replica is wrong.
# Skipped entirely when no judge is configured (the default -- see above).
if [[ -n "$JUDGE_BASE_URLS" ]]; then
    IFS=',' read -ra JUDGE_ENDPOINTS <<<"$JUDGE_BASE_URLS"
    for JUDGE_ENDPOINT in "${JUDGE_ENDPOINTS[@]}"; do
        JUDGE_ENDPOINT=${JUDGE_ENDPOINT//[[:space:]]/}
        JUDGE_MODELS_JSON=$(http_get "${JUDGE_ENDPOINT%/}/models") || {
            echo "Judge service is unreachable: ${JUDGE_ENDPOINT}" >&2
            exit 2
        }
        grep -Fq "\"id\":\"${JUDGE_MODEL}\"" <<<"$JUDGE_MODELS_JSON" || {
            echo "Judge model '${JUDGE_MODEL}' is not served by ${JUDGE_ENDPOINT}" >&2
            echo "Available models: ${JUDGE_MODELS_JSON}" >&2
            exit 2
        }
    done
fi
http_get "${MEMORY_SERVER_URL%/}/openapi.json" >/dev/null || {
    echo "Memory service is unreachable: ${MEMORY_SERVER_URL}" >&2
    exit 2
}

export PYTHONPATH=$VERL:$CODE_ROOT
export REPO_DIR=$REPO
export LOG_LEVEL=DEBUG
export SELF_PLAY_DEBUG=True
export NCCL_TIMEOUT=72000000
export TORCH_DISTRIBUTED_TIMEOUT=72000
export LANG=en
export HF_HUB_OFFLINE=1
# _prepare_solving_batch_from_data (ssp_ray_trainer.py) builds a fresh temp
# parquet "dataset" via datasets.load_dataset() on every training step, for
# every role's solver-branch assembly -- each gets a unique hash-keyed cache
# entry that's never reused or cleaned up. Left on the default $HOME/.cache
# location (a small, quota-limited filesystem), this exhausted the disk quota
# after ~7h across 8 concurrent arms (OSError: [Errno 122] Disk quota exceeded,
# 2026-07-22 ~20:45, killed 3 arms simultaneously). Redirected ONLY the
# datasets cache to the large work/scratch filesystem (16PB, 62% used at the
# time) where this unbounded growth pattern isn't a near-term problem.
# The datasets-cache growth itself is still unbounded at the source -- this is
# a location change, not a fix for the leak. Model resolution is separately
# pinned below to the populated workspace hub.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SSP_CACHE_ROOT/huggingface/datasets}
# All Hugging Face model resolution is pinned to the shared workspace hub.
# Set both current and compatibility names so child processes cannot silently
# fall back to the user-home cache.
export HF_HOME=$HF_HOME_ROOT
export HF_HUB_CACHE=$HF_HUB_ROOT
export HUGGINGFACE_HUB_CACHE=$HF_HUB_ROOT
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SSP_CACHE_ROOT/xdg}
export VLLM_NO_USAGE_STATS=1
# Every generation-only sub-stage that conditionally retries a FILTERED
# subset of a batch (multi-hop search-serialization/plan/formatter repairs,
# graph node/edge retries, etc. -- quarl/trainer/ppo/memsp_ray_trainer.py's
# many `retry_batch = self._prepare_solving_batch_from_data(retry_rows)`
# call sites) can produce a batch whose size isn't a multiple of
# trainer.n_gpus_per_node: DataProto.chunk() hard-asserts equal division
# unless padding is enabled, and none of quarl's own DataProto construction
# opts in per-instance. This is a latent bug in EVERY such retry call site,
# old literal pipeline included -- it just hadn't been hit before the graph
# architecture's node-retry path drew a 2-item pending set against 4 GPUs
# (smoke_gate_20260829_015: "AssertionError: only support equal chunk. Got
# size of DataProto 2 and chunk 4."). Fixed globally via verl's own
# supported escape hatch rather than patching each call site individually:
# this pads to the next multiple of chunks before dispatch and transparently
# strips the padding back off the collected result (verl/single_controller/
# ray/base.py's _padding_size_key round-trip), so it's a no-op whenever a
# batch already happens to divide evenly.
export VERL_AUTO_PADDING=TRUE
mkdir -p "$XDG_CACHE_HOME"
# Triton (PyTorch/vLLM/sglang kernel compiler) defaults its compile cache to
# $HOME/.triton/cache -- same quota-limited filesystem as the datasets cache
# above, and this project runs many distinct response-length/batch-size
# combinations (1536 vs 4096 tokens etc.), each compiling its own kernel
# cache entries. Redirected proactively, not yet a crisis (906M at last
# check) but same risk class as the cache that just caused an outage.
# Verified the actual env var by reading triton.runtime.cache.get_home_dir()
# directly: it reads TRITON_HOME (falling back to Path.home()), NOT
# TRITON_CACHE_DIR -- an initial edit set the wrong variable and would have
# silently done nothing; caught by checking the real source before trusting it.
export TRITON_HOME=${TRITON_HOME:-$SSP_CACHE_ROOT/triton}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$SSP_CACHE_ROOT/torch_extensions}
export HF_XET_CACHE=${HF_XET_CACHE:-$SSP_CACHE_ROOT/huggingface/xet}
# TMPDIR and Ray's own temp dir are already correctly set by Slurm to a
# per-job local NVMe scratch disk (/scratch/slurm_tmpdir/job_<id>, 14TB,
# ~1% used at last check) -- verified, not a risk, no override needed.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
# module CUDA 12.4 libs shadow the cu126 pip wheels (nvJitLink symbol mismatch).
# Rebuild LD_LIBRARY_PATH from the pip nvidia wheel libs so subprocesses
# (torch_memory_saver LD_PRELOAD, sglang engine) resolve consistent cu126 libs.
NVLIBS=$(find "$CONDA_PREFIX/lib/python3.10/site-packages/nvidia" \
    -mindepth 2 -maxdepth 2 -type d -name lib -printf '%p:' 2>/dev/null || true)
export LD_LIBRARY_PATH="${NVLIBS}${CONDA_PREFIX}/lib"
export VERL_CONFIG_DIR=$VERL/verl/trainer/config
# triton JIT must not use the Intel compiler (links libsvml, gone without module paths)
export CC=gcc CXX=g++
export TRITON_CACHE_DIR=$OUTPUT_DIR/triton_cache
rm -rf "$TRITON_CACHE_DIR"
# torch._inductor.triton_bundler.TritonBundler.read_and_emit does
# os.replace(tmp_dir, directory) to materialize a compiled kernel's cache
# entry -- os.replace cannot atomically overwrite an existing *non-empty*
# directory on POSIX, so two concurrent compiles of the identical kernel
# racing for the same cache key crash the loser with FileExistsError. Seen
# both across this colocated hybrid engine's per-GPU-rank processes AND,
# even after giving each rank's PID its own cache subdirectory
# (quarl/worker/fsdp_worker.py), *within a single process* -- SGLang's
# TpModelWorkerClient runs its own compile from a background thread that
# can race the main thread's compile of the same kernel, and both threads
# share one process's env var / cache directory. Bundling triton binaries
# into the FX graph cache is the specific feature that does this
# non-atomic directory replace; disabling just that (not the whole FX
# graph cache) avoids the crash while keeping graph-level caching.
export TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0

TOOL_CONFIG_SOURCE=$CODE_ROOT/examples/sglang_multiturn/config/tool_config/memory_search_tool_config.yaml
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
# Overridable retrieval backend/topk. By standing experiment policy, training
# uses dense only: hybrid also contains BM25 and is therefore forbidden. Dense
# requires the target memory server to have been started
# with --embedding_model, or its /search calls raise (see memory_server.py).
TOOL_BACKEND=${TOOL_BACKEND:-dense}
case "$TOOL_BACKEND" in
    dense) ;;
    *)
        echo "FATAL: BM25 and hybrid retrieval are disabled; TOOL_BACKEND must be dense, got '$TOOL_BACKEND'" >&2
        exit 2
        ;;
esac
TOOL_TOPK=${TOOL_TOPK:-8}
# Raw turns omitted by the learned writer can be retained in a separately
# marked lossless ledger. Rank a small quota independently so those entries
# cannot displace the semantic top-k. Banks without ledger entries are
# byte-for-byte unaffected.
TOOL_SOURCE_LEDGER_TOPK=${TOOL_SOURCE_LEDGER_TOPK:-4}
if ! [[ "$TOOL_SOURCE_LEDGER_TOPK" =~ ^[0-9]+$ ]]; then
    echo "FATAL: TOOL_SOURCE_LEDGER_TOPK must be a non-negative integer, got: $TOOL_SOURCE_LEDGER_TOPK" >&2
    exit 2
fi
# Optional JSON objects route retrieval budgets by the environment-bound
# question type. They are empty by default, preserving the global controls.
TOOL_TOPK_BY_QTYPE_JSON=${TOOL_TOPK_BY_QTYPE_JSON:-}
TOOL_SOURCE_LEDGER_TOPK_BY_QTYPE_JSON=${TOOL_SOURCE_LEDGER_TOPK_BY_QTYPE_JSON:-}
if [[ -z "$TOOL_TOPK_BY_QTYPE_JSON" ]]; then
    TOOL_TOPK_BY_QTYPE_JSON='{}'
fi
if [[ -z "$TOOL_SOURCE_LEDGER_TOPK_BY_QTYPE_JSON" ]]; then
    TOOL_SOURCE_LEDGER_TOPK_BY_QTYPE_JSON='{}'
fi
# Dense-only minimum cosine similarity an entry must clear to be eligible for
# top-k ranking. 0.0 keeps every dense result eligible.
TOOL_MIN_SCORE=${TOOL_MIN_SCORE:-0.0}
# Optional dense-retrieval controls. Defaults reproduce all historical runs.
# The BGE v1.5 instruction shown here is an experimental arm, not the default:
#   TOOL_DENSE_QUERY_PREFIX='Represent this sentence for searching relevant passages: '
TOOL_DENSE_QUERY_PREFIX=${TOOL_DENSE_QUERY_PREFIX:-}
TOOL_DENSE_WEIGHT=${TOOL_DENSE_WEIGHT:-0.5}
MAX_SEARCH_CALLS=${MAX_SEARCH_CALLS:-3}
if ! [[ "$MAX_SEARCH_CALLS" =~ ^[0-9]+$ ]]; then
    echo "FATAL: MAX_SEARCH_CALLS must be a non-negative integer, got: $MAX_SEARCH_CALLS" >&2
    exit 2
fi
# Keep the rollout horizon coupled to the tool budget.  A solver may use every
# legal search turn, then needs one final-answer turn.  Reserve one additional
# recovery turn so that a mistaken extra search is actually executed and the
# tool can return its force-answer/budget-exhausted observation before the last
# answer generation.  This makes search-3 -> 5 turns and search-4 -> 6 turns;
# an independent hardcoded turn cap previously made both use four turns.
MAX_TURNS=$(( MAX_SEARCH_CALLS + 2 ))
if (( MAX_TURNS != MAX_SEARCH_CALLS + 2 )); then
    echo "FATAL: rollout/search budget mismatch: max_search_calls=${MAX_SEARCH_CALLS}, max_assistant_turns=${MAX_TURNS}; expected $(( MAX_SEARCH_CALLS + 2 ))" >&2
    exit 2
fi
readonly MAX_SEARCH_CALLS MAX_TURNS
echo "[MemSP] coupled rollout budget: max_search_calls=${MAX_SEARCH_CALLS}, max_assistant_turns=${MAX_TURNS} (one recovery + one final answer)"
# Per-request timeout for the solver's memory-search HTTP call. 90s (was 30s)
# after a 2026-08-01 hourly-check incident: a single shared memory server
# under sustained ~8-arm concurrent load can legitimately take longer than
# 30s per request even while healthy (confirmed via the server's own log
# showing zero errors and normal 200 OK responses during two separate
# trainer crashes) -- this is a real capacity/latency tradeoff, not a hung
# server, so widening the deadline is the correct mitigation, not a bug fix.
# Does not paper over a genuinely dead server: a truly down/hung service
# still times out and raises, just later.
TOOL_TIMEOUT=${TOOL_TIMEOUT:-90}
# The only accepted backend is dense; verify the rewritten YAML below.
sed -i "s@backend:.*@backend: \"${TOOL_BACKEND}\"             # dense only@" "$TOOL_CONFIG"
sed -i "s|^\([[:space:]]*\)topk:.*|\1topk: ${TOOL_TOPK}|" "$TOOL_CONFIG"
sed -i "s|^\([[:space:]]*\)source_ledger_topk:.*|\1source_ledger_topk: ${TOOL_SOURCE_LEDGER_TOPK}|" "$TOOL_CONFIG"
sed -i "s|^\([[:space:]]*\)proposer_search_topk:.*|\1proposer_search_topk: ${PROPOSER_SEARCH_TOPK:-0}|" "$TOOL_CONFIG"
sed -i "s|min_score:.*|min_score: ${TOOL_MIN_SCORE}|" "$TOOL_CONFIG"
sed -i "s|max_search_calls:.*|max_search_calls: ${MAX_SEARCH_CALLS}|" "$TOOL_CONFIG"
sed -i "s|timeout:.*|timeout: ${TOOL_TIMEOUT}|" "$TOOL_CONFIG"
# Use YAML rather than sed for the free-form prefix so punctuation in a model
# instruction cannot corrupt the generated config.
python3 - "$TOOL_CONFIG" "$TOOL_DENSE_QUERY_PREFIX" "$TOOL_DENSE_WEIGHT" \
    "$TOOL_TOPK_BY_QTYPE_JSON" "$TOOL_SOURCE_LEDGER_TOPK_BY_QTYPE_JSON" \
    "${SOLVER_MAX_QUERIES_PER_CALL:-1}" <<'PY'
import json
import sys
import yaml

path, prefix, weight, topk_by_qtype_json, ledger_by_qtype_json, max_queries = sys.argv[1:]
with open(path, encoding="utf-8") as fh:
    payload = yaml.safe_load(fh)
config = payload["tools"][0]["config"]
config["dense_query_prefix"] = prefix
config["dense_weight"] = float(weight)
config["topk_by_qtype"] = json.loads(topk_by_qtype_json)
config["source_ledger_topk_by_qtype"] = json.loads(ledger_by_qtype_json)
config["max_queries_per_call"] = int(max_queries)
if config["max_queries_per_call"] < 1:
    raise SystemExit("FATAL: SOLVER_MAX_QUERIES_PER_CALL must be >= 1")
if len(prefix) > 256:
    raise SystemExit("FATAL: TOOL_DENSE_QUERY_PREFIX exceeds 256 characters")
if not 0.0 <= config["dense_weight"] <= 1.0:
    raise SystemExit("FATAL: TOOL_DENSE_WEIGHT must be in [0, 1]")
if not isinstance(config["topk_by_qtype"], dict) or any(
    type(value) is not int or value < 1
    for value in config["topk_by_qtype"].values()
):
    raise SystemExit("FATAL: qtype top-k overrides must be integers >= 1")
if not isinstance(config["source_ledger_topk_by_qtype"], dict) or any(
    type(value) is not int or value < 0
    for value in config["source_ledger_topk_by_qtype"].values()
):
    raise SystemExit("FATAL: qtype ledger overrides must be integers >= 0")
with open(path, "w", encoding="utf-8") as fh:
    yaml.safe_dump(payload, fh, sort_keys=False)
PY
python3 - "$TOOL_CONFIG" "$MEMORY_SERVER_URL" "$TOOL_BACKEND" "$TOOL_TOPK" \
    "$TOOL_SOURCE_LEDGER_TOPK" \
    "$TOOL_MIN_SCORE" "$MAX_SEARCH_CALLS" "$TOOL_TIMEOUT" \
    "$TOOL_DENSE_QUERY_PREFIX" "$TOOL_DENSE_WEIGHT" <<'PY'
import math
import sys
import yaml

(
    path, expected_url, expected_backend, expected_topk, expected_ledger_topk, expected_score,
    expected_calls, expected_timeout, expected_prefix, expected_weight,
) = sys.argv[1:]
with open(path, encoding="utf-8") as fh:
    config = yaml.safe_load(fh)
actual = config["tools"][0]["config"]
expected = {
    "memory_service_url": expected_url,
    "backend": expected_backend,
    "topk": int(expected_topk),
    "source_ledger_topk": int(expected_ledger_topk),
    "min_score": float(expected_score),
    "max_search_calls": int(expected_calls),
    "timeout": float(expected_timeout),
    "dense_query_prefix": expected_prefix,
    "dense_weight": float(expected_weight),
}
for key, value in expected.items():
    got = actual.get(key)
    equal = (
        math.isclose(float(got), value)
        if key in {"min_score", "dense_weight"}
        else got == value
    )
    if not equal:
        raise SystemExit(f"FATAL: resolved tool config {key}={got!r}, expected {value!r}")
print("[MemSP] verified resolved tool config:", expected)
PY

TRAIN_METHOD=grpo
# Stage 4 is three-player self-play by default. Controls must explicitly set
# LIVE_PROPOSER=false so a missing environment override cannot silently turn a
# self-play experiment into writer/solver-only training.
LIVE_PROPOSER=${LIVE_PROPOSER:-true}
TRAIN_PROPOSER_UPDATES=${TRAIN_PROPOSER_UPDATES:-true}
PREFIX_MAX_AGE_STEPS=${PREFIX_MAX_AGE_STEPS:-5}
PPO_EPOCHS=${PPO_EPOCHS:-1}
PREFIX_KL_THRESHOLD=${PREFIX_KL_THRESHOLD:-0.02}
# 2026-09-02: replaced the single PREFIX_REFRESH_N_CANDIDATES (best-of-N by
# final token count, for both bootstrap and every later refresh alike) with
# two separate knobs -- see memsp_ray_trainer.py's __init__ comment for the
# full rationale. Bootstrap (no incumbent cache exists yet) needs retries,
# not ranking; steady-state refresh (an incumbent exists) needs a promotion
# gate, not more candidates.
PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS=${PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS:-3}
PREFIX_REFRESH_CHALLENGER_ATTEMPTS=${PREFIX_REFRESH_CHALLENGER_ATTEMPTS:-1}
PREFIX_REFRESH_CONTRACT_VALID_FLOOR=${PREFIX_REFRESH_CONTRACT_VALID_FLOOR:-0.7}
PREFIX_BUDGET_BASE=${PREFIX_BUDGET_BASE:-2500}
# Held-out conv42/47/48 replays showed that 0.45 atomically rejected 1/2/2
# otherwise-valid session transactions. Exact-op dedup plus 0.60 removed every
# budget rejection and raised complete official-provenance coverage on all
# three conversations without exceeding the same dynamically stated budget.
# 2026-08-31/09-01: real 20/20-completion training since then established
# 0.85 as the actual peak, not 0.60/0.75 -- round 1 (0.60->0.75: F1
# 0.3671->0.4325) then round 2 pushed further (0.75: 0.4468/0.4439/0.4485
# across 3 replicates; 0.85 (B2): 0.4551, the best full-completion run to
# date; 0.90: 0.4361, confirming 0.85 is the peak not a monotonic ramp).
# Proven by repeated trial, so it's the default now -- a proven value must
# not depend on every future launcher remembering to override it.
PREFIX_BUDGET_RATIO=${PREFIX_BUDGET_RATIO:-0.85}
# rl_config.yaml's own default is the bare HF repo id "BAAI/bge-small-en-v1.5",
# which RawSessionDenseRetriever (quarl/memsp/multihop_literal.py) resolves via
# AutoTokenizer.from_pretrained at the first real training step (not the
# pre-train validation pass, which never reaches this code path) -- under this
# launcher's HF_HUB_OFFLINE=1/TRANSFORMERS_OFFLINE=1 that raises
# LocalEntryNotFoundError, since the flat `hf download --local-dir` layout
# this project uses is not in HF's resolvable cache. Point it at the same
# local copy launch_smoke_gate.sh/launch_overfit_ladder.sh already pass to the
# standalone memory_server.py via --embedding_model (see program.md 2026-08-29
# "5th launcher bug").
# Real Hydra path is memsp.m7.multi_hop.raw_session_embedding_model --
# multi_hop nests under memsp.m7, not directly under memsp (easy to
# miscount by eye in rl_config.yaml across a 150-line gap; confirmed with
# `python -m quarl.main_rl --cfg job`). A plain `memsp.multi_hop.foo=` override
# doesn't error, it silently creates an unused sibling key.
RAW_SESSION_EMBEDDING_MODEL=${RAW_SESSION_EMBEDDING_MODEL:-$SSP_MODEL_ROOT/bge-small-en-v1.5}
# 2026-09-01: writer's own memory-retrieval scorer. ON by default -- dense
# has already proven out best by trial; a proven ingredient must not depend
# on every future launcher remembering to flip a flag. Set
# WRITER_RETRIEVAL_DENSE=false explicitly to fall back to BM25. Same local
# embedding-model path convention as RAW_SESSION_EMBEDDING_MODEL above --
# avoids a second HF network fetch under HF_HUB_OFFLINE=1.
WRITER_RETRIEVAL_DENSE=${WRITER_RETRIEVAL_DENSE:-true}
WRITER_RETRIEVAL_EMBEDDING_MODEL=${WRITER_RETRIEVAL_EMBEDDING_MODEL:-$SSP_MODEL_ROOT/bge-small-en-v1.5}
WRITER_RETRIEVAL_EMBEDDING_DEVICE=${WRITER_RETRIEVAL_EMBEDDING_DEVICE:-cpu}
# Expose every inference-time graph opportunity knob to launchers. These do not
# alter PPO math; they only control how many raw-session search/node/edge
# attempts precede the trainable answer-hiding formatter. Keeping them as
# explicit environment axes lets inference audits measure acceptance/cost before
# committing a future H200 training recipe.
# 2026-09-03: raw_session_free_synthesis is the only supported value now --
# the plan/graph/relation-taxonomy architectures are disabled completely
# (program.md 2026-09-03 "DECISION: remove graph/relation multi-hop
# machinery"). This knob is effectively vestigial (multi_hop tasks are
# hardcoded to raw_session_free_synthesis regardless of this value) but is
# left wired so an explicit override doesn't silently do nothing without
# explanation -- see memsp_ray_trainer.py's __init__ validation.
MULTIHOP_GENERATION_ARCHITECTURE=${MULTIHOP_GENERATION_ARCHITECTURE:-raw_session_free_synthesis}
MULTIHOP_GRAPH_NODE_RETRIES=${MULTIHOP_GRAPH_NODE_RETRIES:-1}
MULTIHOP_GRAPH_EDGE_RETRIES=${MULTIHOP_GRAPH_EDGE_RETRIES:-1}
MULTIHOP_GRAPH_REQUIRE_RELATION_KIND_COMPATIBILITY=${MULTIHOP_GRAPH_REQUIRE_RELATION_KIND_COMPATIBILITY:-false}
MULTIHOP_GRAPH_NODE_MAX_TOKENS=${MULTIHOP_GRAPH_NODE_MAX_TOKENS:-8192}
MULTIHOP_GRAPH_EDGE_MAX_TOKENS=${MULTIHOP_GRAPH_EDGE_MAX_TOKENS:-6144}
QPROP_REWARD=${QPROP_REWARD:-intermediate_difficulty}  # ANTIPATTERNS.md #4
QPROP_TEMPERATURE=${QPROP_TEMPERATURE:-0.8}
# 2026-09-03: QPROP_TEMPERATURE above only reaches self_play.proposer.temperature,
# which is NOT the sampling temperature the real terminal proposer generation
# call actually uses -- that call
# (memsp_ray_trainer.py:9131, `_generate_role_trajectories(..., temperature=
# self.qprop_temperature)`) reads `self.qprop_temperature = memsp.m7.get(
# "temperature", 0.9)`, which had NO launcher exposure at all before this line
# -- every run silently used the hardcoded 0.9 default with no way to test a
# different value. Default kept at 0.9
# to preserve existing behavior; only takes effect when explicitly overridden.
M7_TEMPERATURE=${M7_TEMPERATURE:-0.9}
SOLVER_TEMPERATURE=${SOLVER_TEMPERATURE:-1.0}
# Requested share of each self-play question type. Empty keeps rl_config.yaml's
# own default; set it to a Hydra dict literal to make the curriculum an explicit
# per-arm axis, e.g.
#   STAGE4_QUOTA='{single_hop:0.25,multi_hop:0.5,temporal:0.25}'
# Requested share is not realized share: multi_hop loses ~97% of its candidates
# to parse/gate attrition, so raising its quota alone does not reach parity.
STAGE4_QUOTA=${STAGE4_QUOTA:-}
# none (default) lets GRPO center every group without manual question
# selection. frontier/solvable/judge remain explicit ablations and follow the
# configured ANSWER_REWARD_METRIC (self_judge, token_f1, exact_match, or
# llm_judge) rather than silently using lexical F1.
SOLVER_BRANCH_FILTER=${SOLVER_BRANCH_FILTER:-none}  # ANTIPATTERNS.md #2
QPROP_ADV_ESTIMATOR=${QPROP_ADV_ESTIMATOR:-reinforce_plus_plus}
INFERENCE_ONLY=${INFERENCE_ONLY:-false}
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
# Multi-session collection consumes one sampled endpoint and expands it into
# writer_n persistent branches across the complete causal horizon. Endpoint
# batch >1 is not variable-length padded yet and would silently waste rows.
MULTI_SESSION_ENABLE=${MULTI_SESSION_ENABLE:-true}
MULTI_SESSION_HORIZON=${MULTI_SESSION_HORIZON:-0}
MULTI_SESSION_EPISODES_PER_STEP=${MULTI_SESSION_EPISODES_PER_STEP:-1}
MULTI_SESSION_PROPOSER_CONTEXT_SESSIONS=${MULTI_SESSION_PROPOSER_CONTEXT_SESSIONS:-4}
BATCH_SIZE=${BATCH_SIZE:-1}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
# 2026-09-25: val_batch_size previously always inherited BATCH_SIZE (no
# separate override existed), which confounds any train-batch-size
# comparison since validation decoding is itself batch-size-dependent
# (byte-identical memory produced different F1 at different val_batch_size
# purely from floating-point non-determinism in the rollout engine's
# sequence packing -- ported from the batch16 arms' own fix, previously
# only in those staged copies, not the base script every other arm used).
# Fixed at 8 unconditionally (not inherited from BATCH_SIZE) so no future
# arm that changes BATCH_SIZE can silently reintroduce the confound.
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-8}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-4}
# veRL's inherited `ray_init.num_cpus: null` means "use every detected CPU"
# and its own config warns this can hang under Slurm. Real held-allocation
# attempts on cn08/cn16/cn35 all lost raylet during the first worker
# registration before model initialization. Launch wrappers therefore set an
# explicit affinity-derived budget; keep null only for historical/direct runs.
RAY_NUM_CPUS=${RAY_NUM_CPUS:-null}
# 2026-09-01: PREFIX_BUDGET_RATIO's default is now 0.85 (see above); a real
# crash was hit at that ratio -- NotImplementedError: sequence_length=8195
# is larger than max_length=8192 -- because the online-refreshed memory
# prefix at 0.85 built a prompt 3 tokens over the old 8192 cap (data.
# truncation=error is deliberately strict, no silent truncation). The
# memory bank only grows with more sessions ingested, so this risk gets
# MORE likely later in training, not less. 9216 gave real headroom for
# that -- but TRAIN_FILE's default is now the expanded 5-conversation set
# (also 2026-09-01, see launch_real_training.sh), and round-6's R3 arm
# (writer_retrieval_topk=40) hit a SECOND real overflow at 9216 --
# sequence_length=9295 -- during its very first writer-rebuild pass, and
# round-6's R2 (topk=24, unmodified) independently measured
# prompt/max_length_utilization=93.3% (8603/9216) by just step 2. The
# larger training corpus alone, independent of any topk change, is
# pushing every arm meaningfully closer to the old ceiling than the
# 2-conversation corpus this value was originally sized against.
# 12288 gives real headroom again for the expanded-data default.
# 2026-09-08: raised again to 14336 alongside writer_retrieval_topk going
# 24->32 (rl_config.yaml). The 93.3% utilization figure above was measured
# at step 2, before the bank had grown -- late-training prompts are larger
# than that measurement suggests, and topk=40 (a smaller jump than this)
# already overflowed once at the previous ceiling. This is a conservative
# margin, not a re-verified safe value; watch prompt/max_length_utilization
# on the next real run before pushing topk any further.
# 2026-09-20: Arm M reached sequence_length=14365 at step 15, only 29 tokens
# above that ceiling, in a solver-verification branch.  The run correctly
# failed instead of truncating, but this proves 14336 is no longer real
# headroom at the current bank sizes.  Raise the input envelope to 16384;
# with the 6144 response envelope the combined 22528 remains well inside
# Qwen3-8B's native max_position_embeddings=40960.  This is capacity, not a
# request to truncate or silently discard an overlong example.
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-16384}
# Qwen3 native thinking shares this pooled budget with the final JSON/tool
# output. Live w8 still truncated most writer JSON at 4096, so the engine
# reserves 6144 while per-role caps below keep solver/proposer at 4096.
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-6144}
# Solver/proposer rarely need more than 4096; reserve the larger shared engine
# envelope for the exhaustive writer JSON that was visibly truncating.
TRAINABLE_MAX_NEW_TOKENS=${TRAINABLE_MAX_NEW_TOKENS:-4096}
WRITER_MAX_NEW_TOKENS=${WRITER_MAX_NEW_TOKENS:-$MAX_RESPONSE_LENGTH}
# Standing experiment rule: every fresh Qwen3 run keeps writer thinking on.
# Historical no-think arms may only be reproduced by an explicit override;
# they must never be selected by a launcher's default.
# 2026-09-01: was a static rl_config.yaml-only value with no launcher
# override at all -- adding wiring to test whether a wider working set
# (beyond the current 24) lets the writer actually see both halves of a
# redundant/inductive pair at once, the structural constraint flagged
# during the comprehensive fix pass (a bounded 24-entry retrieval window
# can't reliably surface global-bank redundancy no matter how good the
# retrieval scoring is).
# 2026-09-08: promoted to 32 as the new default -- see rl_config.yaml's
# matching comment for the real bank-size measurement and the topk=40
# crash history that's why this is a conservative step, not 40 itself.
WRITER_RETRIEVAL_TOPK=${WRITER_RETRIEVAL_TOPK:-32}
PPO_MAX_TOKEN_LEN_PER_GPU=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))
ROLLOUT_TP=${ROLLOUT_TP:-2}
SGLANG_MAX_RUNNING_REQUESTS=${SGLANG_MAX_RUNNING_REQUESTS:-null}
# Solver GRPO group size. The "four writer alternatives already give eight
# outcomes" argument that justified 2 was wrong: advantage is computed WITHIN a
# (writer, question) group, so the group size is exactly ROLLOUT_N, and outcomes
# spread across different writers never share a baseline.
#
# Measured at ROLLOUT_N=2 on 2,064 real groups: 73.1% had identical rewards
# (zero advantage, no gradient at all) and 37.9% were all-zero. Raised to 4 on
# 2026-08-03. Skill-Self-Play uses 5 solver rollouts plus K=10 probes; 4 is the
# compromise that bounds the solver-generation cost increase at 2x.
# See ANTIPATTERNS.md #2.
ROLLOUT_N=${ROLLOUT_N:-4}
WRITER_N=${WRITER_N:-4}
# Use SGLang's own reasoning-aware grammar backend. A model-specific parser is
# explicit and overridable; no custom token masks/log-prob replay are involved.
if [[ -z ${SGLANG_REASONING_PARSER+x} ]]; then
    if [[ $ACTOR_PATH == *Qwen3* ]]; then
        SGLANG_REASONING_PARSER=qwen3
    else
        SGLANG_REASONING_PARSER=null
    fi
fi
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
# MemSP advances the shared scheduler once after all non-empty role updates in
# one outer self-play iteration, so 5 means five complete iterations (not five
# writer/solver/proposer calls). All roles in an iteration see the same LR.
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-5}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
# GRPO is the reference writer recipe.  REINFORCE++ must be an explicit
# ablation: the no-GRPO arm collapsed after step 20 when the old default was
# inherited accidentally by a relaunch.
# wandb confirmed working from compute nodes (network egress + existing login
# verified 2026-07-22) and every launcher already shares trainer.project_name
# =memsp, so enabling it by default puts every run from every launcher on one
# shared dashboard with no per-run setup. Override to 'console,tensorboard'
# to disable for a specific run without editing this script.
LOGGER=${LOGGER:-console,tensorboard,wandb}
# 2026-09-19: solver has no dedicated per-role override the way writer
# (WRITER_ADV_ESTIMATOR) and qproposer (memsp.m7.adv_estimator) do -- it
# reads this same top-level `algorithm.adv_estimator` value directly (see
# memsp_ray_trainer.py's own logging line, the only reference to
# `self.config.algorithm.adv_estimator` in that file). Exposed as its own
# override for the same reason WRITER_ADV_ESTIMATOR is: real evidence
# (2026-09-18, writer_adv_estimator=reinforce_plus_plus real-training arm)
# showed GRPO's zero-advantage-on-uniform-reward-groups blind spot was
# silently discarding gradient signal; solver's own contract-valid rate
# is well below 100%, so the same blind spot plausibly applies there too.
ALGORITHM_ADV_ESTIMATOR=${ALGORITHM_ADV_ESTIMATOR:-grpo}
WRITER_ADV_ESTIMATOR=${WRITER_ADV_ESTIMATOR:-grpo}
MU_SIZE_PENALTY=${MU_SIZE_PENALTY:-0.1}
# 2026-09-08: was -1.0, drifted from the proven -0.5 (see writer_invalid_penalty
# in quarl/config/rl_config.yaml for the measured GRPO-group-contamination fix).
WRITER_INVALID_PENALTY=${WRITER_INVALID_PENALTY:--0.5}
WRITER_TRANSACTION_REJECTED_PENALTY=${WRITER_TRANSACTION_REJECTED_PENALTY:--0.5}
WRITER_TEMPERATURE=${WRITER_TEMPERATURE:-null}
# Writer training, validation, standalone inference, and prefix construction
# all use the same ordinary one-pass prompt/generation path. Prefix bootstrap
# may draw several independent candidates, but it has no review or recovery
# distribution and no launcher knob that can silently enable one.
WRITER_GROUNDED_CREDIT=${WRITER_GROUNDED_CREDIT:-0.3}
WRITER_GROUNDING_GATED_F1=${WRITER_GROUNDING_GATED_F1:-true}
WRITER_TYPE_BALANCED_REWARD=${WRITER_TYPE_BALANCED_REWARD:-true}
SOLVER_SEARCH_EFFICIENCY_PENALTY=${SOLVER_SEARCH_EFFICIENCY_PENALTY:-0.0}   # ANTIPATTERNS.md #3
EQUAL_ROLE_UPDATES=${EQUAL_ROLE_UPDATES:-true}
# A tiny retained role batch cannot be split into more optimizer steps without
# replaying trajectories. Expose the existing trainer controls so ladder runs
# can request one exact step for every active role instead of claiming equality
# while the large solver batch silently takes 4--6 times as many steps.
ROLE_OPTIMIZER_STEPS=${ROLE_OPTIMIZER_STEPS:-4}
ROLE_OPTIMIZER_STEPS_WRITER=${ROLE_OPTIMIZER_STEPS_WRITER:-$ROLE_OPTIMIZER_STEPS}
# Solver is the downstream task and recent runs show no stable fixed-validation
# improvement. Give it twice the default update budget; an explicit environment
# override still permits equal-step controls.
ROLE_OPTIMIZER_STEPS_SOLVER=${ROLE_OPTIMIZER_STEPS_SOLVER:-8}
ROLE_OPTIMIZER_STEPS_QPROPOSER=${ROLE_OPTIMIZER_STEPS_QPROPOSER:-$ROLE_OPTIMIZER_STEPS}
# All three roles update one shared policy. Keep solver last so the following
# rollout/validation sees the solver objective after the other role updates.
ROLE_UPDATE_ORDER=${ROLE_UPDATE_ORDER:-'[writer,qproposer,solver]'}
ROTATE_ROLE_UPDATE_ORDER=${ROTATE_ROLE_UPDATE_ORDER:-false}
# Policy-loss knobs, exposed for algorithm-axis experiments (e.g. GSPO, a true
# symmetric-clip GRPO control). Defaults reproduce the exact fixed values this
# script has always launched with -- vanilla token-level ratios with the
# already-asymmetric clip_ratio_high=0.285. GSPO's own recipe
# (verl/recipe/gspo/test_gspo_3b_math.sh) needs all four changed together:
# loss_mode=gspo uses a per-sequence geometric-mean ratio, which needs a much
# tighter epsilon than the token-level 0.2/0.285 -- reusing the token-level
# clip range with loss_mode=gspo would almost never clip.
LOSS_MODE=${LOSS_MODE:-vanilla}
LOSS_MODE_ROLES=${LOSS_MODE_ROLES:-}
CLIP_RATIO_LOW=${CLIP_RATIO_LOW:-0.2}
CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH:-0.285}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
GRADIENT_ALIGNMENT_PROBE=${GRADIENT_ALIGNMENT_PROBE:-false}
GRADIENT_ALIGNMENT_SAMPLES=${GRADIENT_ALIGNMENT_SAMPLES:-8192}
VALIDATION_FIXED_MEMORY_PATH=${VALIDATION_FIXED_MEMORY_PATH:-null}
# Explicit experiment seed for the dataloader and MemSP's stable per-example
# sampling.  Historically this was absent from Hydra's data schema, so every
# nominal "seed" launcher silently fell back to 1 inside main_rl/trainer.
DATA_SEED=${DATA_SEED:-1}
QPROP_N=${QPROP_N:-16}
QPROP_VERIFICATION_BATCH_SIZE=${QPROP_VERIFICATION_BATCH_SIZE:-64}
VERIFICATION_ROLLOUT_N=${VERIFICATION_ROLLOUT_N:-1}
VERIFICATION_TEMPERATURE=${VERIFICATION_TEMPERATURE:-0.0}
WRITER_SEMANTIC_PRESERVATION_CHECK=${WRITER_SEMANTIC_PRESERVATION_CHECK:-false}
WRITER_SEMANTIC_PRESERVATION_K=${WRITER_SEMANTIC_PRESERVATION_K:-8}
WRITER_SEMANTIC_PRESERVATION_TEMPERATURE=${WRITER_SEMANTIC_PRESERVATION_TEMPERATURE:-0.8}
WRITER_SEMANTIC_PRESERVATION_THRESHOLD=${WRITER_SEMANTIC_PRESERVATION_THRESHOLD:-0.5}
if ! [[ $VERIFICATION_ROLLOUT_N =~ ^[1-9][0-9]*$ ]]; then
    echo "FATAL: VERIFICATION_ROLLOUT_N must be a positive integer; got '$VERIFICATION_ROLLOUT_N'" >&2
    exit 2
fi
# Do not let inference-only verification silently inherit solver GRPO n=4.
# An override remains possible only when explicitly requested for an ablation.
readonly VERIFICATION_ROLLOUT_N VERIFICATION_TEMPERATURE
COVERAGE_GAP_ENABLE=${COVERAGE_GAP_ENABLE:-false}
COVERAGE_GAP_REWARD=${COVERAGE_GAP_REWARD:-0.5}
# 2026-09-04: additive, bounded writer-gap credit (R = d + lambda*(1-z)*
# (1-d)) -- an alternate arm to COVERAGE_GAP_ENABLE for the same "question
# no writer supported" case. See _compute_qproposer_rewards' own comments.
QPROP_WRITER_GAP_CREDIT=${QPROP_WRITER_GAP_CREDIT:-false}
QPROP_WRITER_GAP_LAMBDA=${QPROP_WRITER_GAP_LAMBDA:-0.5}
# 2026-07-27: no offline pool anymore (user directive -- self-play only), so
# both values are caps on unique LIVE questions and there is no longer a second
# source to reserve slots for. Keep the default proposal supply equal to the 16
# live slots: no implicit oversampling, refill, retry, or replacement. A launch
# may explicitly override QPROP_N for a controlled cost/quality experiment.
# Cost: each selected question generates WRITER_N*ROLLOUT_N post-write solver
# trajectories plus ROLLOUT_N baseline ones, so lowering these is the knob for
# cutting solver generation time. A dialog with fewer accepted questions stays
# shorter; the trainer never repeats questions to fill the cap.
QUESTIONS_PER_DIALOG=${QUESTIONS_PER_DIALOG:-16}
# 2026-10-02: eager stays the default. CUDA graphs measured no bootstrap speedup (same arms eager vs graphs: rounds
# 2-7 = 938 s vs 938 s) and no s0 quality change, while costing part of sglang's small memory share.
ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-True}
# Pack several sequences per actor/log-prob micro-batch up to PPO_MAX_TOKEN_LEN_PER_GPU tokens (gradient-equivalent
# under seq-mean-token-mean). Default False: e5s OOM'd in the actor backward at its first update (needed 6.17 GiB,
# 6.14 GiB free) -- packing fills every micro-batch to the 22.5k cap, and the cap cannot go lower because single
# sequences reach ~22k tokens.
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-False}
# verl fused linear-cross-entropy log-prob/entropy kernel: never materializes the (tokens x 152k vocab) logits tensor
# (~6.7 GB bf16 for a 22k-token sequence). Same log-probs. 2026-10-03 default True: e1f peak allocated actor memory
# 41.5-41.9 GB vs 55.8 GB non-fused (e2) at step 1, no errors; the actor-backward OOMs at ROLLOUT_GPU_MEM_UTIL=0.20
# (d4 s19, e1 s10) were 0.2 GiB short. Set False to restore the full-logits path.
USE_FUSED_KERNELS=${USE_FUSED_KERNELS:-True}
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
# 2026-10-01: with the rollout engine resident (~17-20 GB) the actor update had
# ~3 GB headroom; one long sequence's full-vocabulary (152k) entropy tensor
# OOM-crashed c19 (s13) and c25 (s1, 256k tokens -- c21 trains 850k fine). verl's
# chunked entropy + entropy checkpointing (numerically identical) are enabled on
# the actor below.
FSDP_TYPE=${FSDP_TYPE:-fsdp}
# CPU offload was originally unconditional. On four H100s, Gate 020/021 were
# killed by the host-memory cgroup at the first writer optimizer update while
# each GPU still had 33--37 GiB free. no-offload (params/Adam state resident
# on GPU) is now the default -- proven across v4/v5 (2026-09-02, real
# training, 10-13 steps each, shared 256G-cgroup nodes) and re-confirmed
# 2026-09-04 (smoke_20260904_real_training_check OOM'd purely from silently
# falling back to the old offload=true default). Override to true only for a
# deliberately memory-constrained-GPU / plentiful-host-RAM scenario.
ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-false}
ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-false}
ACTOR_FSDP_OFFLOAD_POLICY=${ACTOR_FSDP_OFFLOAD_POLICY:-false}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-true}
USE_KL_LOSS=${USE_KL_LOSS:-true}
# Keep the optimizer-safe upstream FP32 actor default for training, but allow
# validation-only launchers to load checkpoint parameters directly in BF16.
# This avoids a needless ~2x host-memory copy when no optimizer step will run.
FSDP_MODEL_DTYPE=${FSDP_MODEL_DTYPE:-null}

# quarl.main_rl initializes a fresh local Ray runtime with the four
# Slurm-visible GPUs. Do not invoke the Ray CLI first: Ray 2.49.2 plus the
# installed Click version crashes while constructing that CLI (Sentinel
# deepcopy failure), and cleanup is unnecessary after the prior Slurm step and
# its process cgroup have exited.

# Standard SGLang SPMD rollout below. The old `sglang_async` name is only a
# deprecated alias for this same QuarkSGLangRollout implementation.
python3 -m quarl.main_rl \
    ray_init.num_cpus=${RAY_NUM_CPUS} \
    quark.task_type=quark_deep_search \
    algorithm.adv_estimator=${ALGORITHM_ADV_ESTIMATOR} \
    +data.seed=${DATA_SEED} \
    data.train_files=${TRAIN_FILES_STR} \
    data.val_files=${TEST_FILES_STR} \
    data.train_batch_size=${BATCH_SIZE} \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.shuffle=True \
    data.custom_cls.name=null \
    actor_rollout_ref.model.path=${ACTOR_PATH} \
    actor_rollout_ref.actor.optim.lr=${LEARNING_RATE} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=${LR_WARMUP_STEPS} \
    actor_rollout_ref.actor.grad_clip=${GRAD_CLIP} \
    $( [ -n "${GRAD_NORM_SKIP_THRESHOLD}" ] && echo "actor_rollout_ref.actor.grad_norm_skip_threshold=${GRAD_NORM_SKIP_THRESHOLD}" ) \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.strategy=${FSDP_TYPE} \
    actor_rollout_ref.actor.checkpoint.load_contents=${CHECKPOINT_LOAD_CONTENTS} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS} \
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU \
    ++actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    ++actor_rollout_ref.actor.entropy_checkpointing=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.offload_policy=${ACTOR_FSDP_OFFLOAD_POLICY} \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=${FSDP_MODEL_DTYPE} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${LOSS_MODE} \
    actor_rollout_ref.actor.policy_loss.loss_mode_roles=${LOSS_MODE_ROLES} \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER} \
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE} \
    actor_rollout_ref.rollout.multi_turn.format=quark \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS} \
    actor_rollout_ref.rollout.multi_turn.use_inference_chat_template=${USE_INFERENCE_CHAT_TEMPLATE} \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.6} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.engine_kwargs.sglang.reasoning_parser=${SGLANG_REASONING_PARSER} \
    actor_rollout_ref.rollout.engine_kwargs.sglang.max_running_requests=${SGLANG_MAX_RUNNING_REQUESTS} \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.ref.strategy=${FSDP_TYPE} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD} \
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
    trainer.critic_warmup=0 \
    "trainer.logger=[$(echo "$LOGGER" | sed "s/,/','/g" | sed "s/^/'/;s/\$/'/")]" \
    trainer.project_name=memsp \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.val_before_train=True \
    trainer.val_only=${VAL_ONLY:-False} \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP} \
    trainer.max_critic_ckpt_to_keep=${MAX_CRITIC_CKPT_TO_KEEP} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.default_local_dir=${SAVE_CHECKPOINT_DIR} \
    trainer.resume_mode=${RESUME_MODE} \
    trainer.resume_from_path=${RESUME_FROM_PATH:-null} \
    trainer.rollout_data_dir=$OUTPUT_DIR/rollout \
    trainer.validation_data_dir=$OUTPUT_DIR/val \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.total_training_steps=${TOTAL_STEPS} \
    actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P} \
    actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K} \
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
    self_play.use_rag_filter=False \
    self_play.noisy_RAG_materials=4 \
    self_play.proposer.enable=True \
    self_play.proposer.warm_up_steps=-1 \
    self_play.proposer.format_penalty=0 \
    self_play.proposer.n=${WRITER_N} \
    self_play.proposer.reward_type=1-acc \
    self_play.proposer.temperature=${QPROP_TEMPERATURE} \
    self_play.proposer.right=1.0 \
    self_play.proposer.left=0.0 \
    self_play.extraction_failure.strategy=reuse \
    self_play.solver.enable=True \
    self_play.solver.temperature=${SOLVER_TEMPERATURE} \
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
    memsp.memory_server_url=${MEMORY_SERVER_URL} \
    memsp.require_memory_tokenizer=True \
    memsp.questions_per_dialog=${QUESTIONS_PER_DIALOG} \
    memsp.memory_budget_tokens=1024 \
    memsp.stage=4 \
    memsp.multi_session.enable=${MULTI_SESSION_ENABLE} \
    memsp.multi_session.horizon=${MULTI_SESSION_HORIZON} \
    memsp.multi_session.episodes_per_step=${MULTI_SESSION_EPISODES_PER_STEP} \
    memsp.multi_session.proposer_context_sessions=${MULTI_SESSION_PROPOSER_CONTEXT_SESSIONS} \
    memsp.inference_only=${INFERENCE_ONLY} \
    memsp.writer_adv_estimator=${WRITER_ADV_ESTIMATOR} \
    memsp.m7.sessions_parquet=${SESSIONS_PARQUET} \
    memsp.mu_size_penalty=${MU_SIZE_PENALTY} \
    memsp.solver_commit_rule=${SOLVER_COMMIT_RULE:-false} \
    memsp.validation_writer_temperature=${VALIDATION_WRITER_TEMPERATURE:-0.0} \
    memsp.validation_solver_temperature=${VALIDATION_SOLVER_TEMPERATURE} \
    memsp.writer_invalid_penalty=${WRITER_INVALID_PENALTY} \
    memsp.writer_transaction_rejected_penalty=${WRITER_TRANSACTION_REJECTED_PENALTY} \
    memsp.trainable_max_new_tokens=${TRAINABLE_MAX_NEW_TOKENS} \
    memsp.writer_max_new_tokens=${WRITER_MAX_NEW_TOKENS} \
    memsp.writer_retrieval_topk=${WRITER_RETRIEVAL_TOPK} \
    memsp.writer_temperature=${WRITER_TEMPERATURE} \
    memsp.writer_grounded_credit=${WRITER_GROUNDED_CREDIT} \
    memsp.writer_grounding_gated_f1=${WRITER_GROUNDING_GATED_F1} \
    memsp.writer_type_balanced_reward=${WRITER_TYPE_BALANCED_REWARD} \
    memsp.solver_search_efficiency_penalty=${SOLVER_SEARCH_EFFICIENCY_PENALTY} \
    memsp.equal_role_optimizer_steps=${EQUAL_ROLE_UPDATES} \
    memsp.role_optimizer_steps=${ROLE_OPTIMIZER_STEPS} \
    memsp.role_optimizer_steps_writer=${ROLE_OPTIMIZER_STEPS_WRITER} \
    memsp.role_optimizer_steps_solver=${ROLE_OPTIMIZER_STEPS_SOLVER} \
    memsp.role_optimizer_steps_qproposer=${ROLE_OPTIMIZER_STEPS_QPROPOSER} \
    memsp.role_update_order=${ROLE_UPDATE_ORDER} \
    memsp.rotate_role_update_order=${ROTATE_ROLE_UPDATE_ORDER} \
    memsp.gradient_alignment_probe=${GRADIENT_ALIGNMENT_PROBE} \
    memsp.gradient_alignment_samples=${GRADIENT_ALIGNMENT_SAMPLES} \
    memsp.validation_fixed_memory_path=${VALIDATION_FIXED_MEMORY_PATH} \
    memsp.validation_post_retrieval_synthesis=${VALIDATION_POST_RETRIEVAL_SYNTHESIS} \
    memsp.validation_evidence_mode=${VALIDATION_EVIDENCE_MODE} \
    memsp.answer_reward_metric=${ANSWER_REWARD_METRIC} \
    memsp.answer_reward_f1_blend=${ANSWER_REWARD_F1_BLEND} \
    memsp.self_judge_votes=${SELF_JUDGE_VOTES} \
    memsp.self_judge_partial_score=${SELF_JUDGE_PARTIAL_SCORE} \
    memsp.writer_grounding_self_judge=${WRITER_GROUNDING_SELF_JUDGE} \
    memsp.m7.parse_failure_penalty=${PROPOSER_PARSE_FAILURE_PENALTY} \
    memsp.m7.no_search_penalty=${PROPOSER_NO_SEARCH_PENALTY} \
    memsp.m7.difficulty_success_threshold=${QPROP_DIFFICULTY_SUCCESS_THRESHOLD} \
    ${GATE_A_AGREEMENT_F1:+memsp.m7.gate_a_agreement_f1=${GATE_A_AGREEMENT_F1}} \
    memsp.prefix_refresh.max_age_steps=${PREFIX_MAX_AGE_STEPS} \
    memsp.prefix_refresh.kl_threshold=${PREFIX_KL_THRESHOLD} \
    memsp.prefix_refresh.bootstrap_max_attempts=${PREFIX_REFRESH_BOOTSTRAP_MAX_ATTEMPTS} \
    memsp.prefix_refresh.challenger_attempts=${PREFIX_REFRESH_CHALLENGER_ATTEMPTS} \
    memsp.prefix_refresh.contract_valid_floor=${PREFIX_REFRESH_CONTRACT_VALID_FLOOR} \
    memsp.prefix_refresh.budget_base=${PREFIX_BUDGET_BASE} \
    memsp.prefix_refresh.budget_ratio=${PREFIX_BUDGET_RATIO} \
    memsp.m7.multi_hop.raw_session_embedding_model=${RAW_SESSION_EMBEDDING_MODEL} \
    memsp.writer_retrieval_dense=${WRITER_RETRIEVAL_DENSE} \
    memsp.writer_retrieval_embedding_model=${WRITER_RETRIEVAL_EMBEDDING_MODEL} \
    memsp.writer_retrieval_embedding_device=${WRITER_RETRIEVAL_EMBEDDING_DEVICE} \
    memsp.m7.multi_hop.generation_architecture=${MULTIHOP_GENERATION_ARCHITECTURE} \
    memsp.m7.multi_hop.graph_node_retries=${MULTIHOP_GRAPH_NODE_RETRIES} \
    memsp.m7.multi_hop.graph_edge_retries=${MULTIHOP_GRAPH_EDGE_RETRIES} \
    memsp.m7.multi_hop.graph_require_relation_kind_compatibility=${MULTIHOP_GRAPH_REQUIRE_RELATION_KIND_COMPATIBILITY} \
    memsp.m7.multi_hop.graph_node_max_tokens=${MULTIHOP_GRAPH_NODE_MAX_TOKENS} \
    memsp.m7.multi_hop.graph_edge_max_tokens=${MULTIHOP_GRAPH_EDGE_MAX_TOKENS} \
    memsp.m7.enable=${LIVE_PROPOSER} \
    memsp.m7.temperature=${M7_TEMPERATURE} \
    memsp.m7.train_updates=${TRAIN_PROPOSER_UPDATES} \
    memsp.m7.adv_estimator=${QPROP_ADV_ESTIMATOR} \
    memsp.m7.reward_type=${QPROP_REWARD} \
    memsp.m7.coverage_gap_enable=${COVERAGE_GAP_ENABLE} \
    memsp.m7.coverage_gap_reward=${COVERAGE_GAP_REWARD} \
    memsp.m7.writer_gap_credit_enable=${QPROP_WRITER_GAP_CREDIT} \
    memsp.m7.writer_gap_lambda=${QPROP_WRITER_GAP_LAMBDA} \
    memsp.m7.n_candidates=${QPROP_N} \
    memsp.m7.verification_batch_size=${QPROP_VERIFICATION_BATCH_SIZE} \
    memsp.m7.verification_rollout_n=${VERIFICATION_ROLLOUT_N} \
    memsp.m7.verification_temperature=${VERIFICATION_TEMPERATURE} \
    memsp.m7.writer_semantic_preservation_check=${WRITER_SEMANTIC_PRESERVATION_CHECK} \
    memsp.m7.writer_semantic_preservation_k=${WRITER_SEMANTIC_PRESERVATION_K} \
    memsp.m7.writer_semantic_preservation_temperature=${WRITER_SEMANTIC_PRESERVATION_TEMPERATURE} \
    memsp.m7.writer_semantic_preservation_threshold=${WRITER_SEMANTIC_PRESERVATION_THRESHOLD} \
    memsp.judge.n_votes=${JUDGE_VOTES} \
    memsp.judge.workers=${JUDGE_WORKERS} \
    memsp.validation_max_batches=${VALIDATION_MAX_BATCHES} \
    memsp.solver_branch_filter=${SOLVER_BRANCH_FILTER} \
    ${STAGE4_QUOTA:+memsp.m7.stage4_quota=${STAGE4_QUOTA}} \
    "$@"
