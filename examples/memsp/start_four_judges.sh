#!/bin/bash
set -euo pipefail

# Start one equivalent frozen-judge replica per visible GPU. Keep this process
# alive inside the Slurm step so its cgroup does not reap the services.
#
# Required:
#   JUDGE_MODEL_PATH=/absolute/path/to/gpt-oss-120b
# Optional:
#   JUDGE_PORT_BASE=5000 JUDGE_LOG_DIR=outputs/judge_logs

: "${JUDGE_MODEL_PATH:?set JUDGE_MODEL_PATH to the local GPT-OSS checkpoint}"
JUDGE_PORT_BASE=${JUDGE_PORT_BASE:-5000}
JUDGE_LOG_DIR=${JUDGE_LOG_DIR:-outputs/judge_logs}
JUDGE_SERVED_MODEL=${JUDGE_SERVED_MODEL:-openai/gpt-oss-120b}
mkdir -p "$JUDGE_LOG_DIR"

pids=()
cleanup() {
    for pid in "${pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for gpu in 0 1 2 3; do
    port=$((JUDGE_PORT_BASE + gpu))
    CUDA_VISIBLE_DEVICES=$gpu VLLM_NO_USAGE_STATS=1 \
        vllm serve "$JUDGE_MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$port" \
        --served-model-name "$JUDGE_SERVED_MODEL" \
        --reasoning-parser openai_gptoss \
        --gpu-memory-utilization 0.85 \
        --max-model-len 16384 \
        >"$JUDGE_LOG_DIR/judge_${port}.log" 2>&1 &
    pids+=("$!")
done

echo "Started four judge replicas on ports ${JUDGE_PORT_BASE}-$((JUDGE_PORT_BASE + 3)); waiting."
wait
