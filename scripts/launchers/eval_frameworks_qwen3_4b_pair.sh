#!/bin/bash
set -euo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
SSP_PY=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/conda_env/ssp_upstream/bin/python
EVAL_PY=/mnt/vast/home/ym56kacy/miniconda3/envs/eval/bin/python
BASE_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
MEMSP_MODEL="$REPO/outputs/confirm_20261128_567367_q4b_final_v17_T6_bgelarge_topk36_scratch/ckpt/global_step_20/actor/huggingface"

cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false
export MEM0_TELEMETRY=False

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

run_both_frameworks() {
  local LABEL="$1"
  local MODEL_PATH="$2"
  local MEM0_DIR="$REPO/outputs/eval_frameworks/mem0_${LABEL}"
  local AMEM_DIR="$REPO/outputs/eval_frameworks/amem_${LABEL}"
  mkdir -p "$MEM0_DIR" "$AMEM_DIR"

  echo "=== Starting SGLang server for $LABEL ($MODEL_PATH) ==="
  "$SSP_PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$LABEL" \
    --tp 4 \
    --host 127.0.0.1 \
    --port 30000 \
    --reasoning-parser qwen3 \
    --mem-fraction-static 0.85 \
    > "$MEM0_DIR/sglang.log" 2>&1 &
  SERVER_PID=$!

  echo "Waiting for SGLang server on 127.0.0.1:30000..."
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:30000/v1/models >/dev/null 2>&1; then
      echo "SGLang server ready (${i}x2s)!"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "FATAL: SGLang server exited early; tail:"
      tail -n 30 "$MEM0_DIR/sglang.log"
      exit 1
    fi
    sleep 2
  done

  echo "=== [1/2] Running Mem0 v1.0.11 LoCoMo 973-Q eval for $LABEL ==="
  CUDA_VISIBLE_DEVICES="" "$EVAL_PY" "$REPO/eval_frameworks/eval_mem0_locomo.py" \
    --base-url http://127.0.0.1:30000/v1 \
    --model "$LABEL" \
    --out-dir "$MEM0_DIR" \
    --topk 20 \
    --qa-workers 16

  echo "=== [2/2] Running A-Mem LoCoMo 973-Q eval for $LABEL ==="
  CUDA_VISIBLE_DEVICES="" "$EVAL_PY" "$REPO/eval_frameworks/eval_amem_locomo.py" \
    --base-url http://127.0.0.1:30000/v1 \
    --model "$LABEL" \
    --out-dir "$AMEM_DIR" \
    --topk 10 \
    --qa-workers 16

  echo "=== Stopping SGLang server for $LABEL ==="
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  sleep 3
}

run_both_frameworks "qwen3_4b_base" "$BASE_MODEL"
run_both_frameworks "qwen3_4b_memsp_s20" "$MEMSP_MODEL"
echo "ALL_Q4B_FRAMEWORK_EVALS_DONE status=0"
