#!/bin/bash
set -euo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
SSP_PY=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/conda_env/ssp_upstream/bin/python
EVAL_PY=/mnt/vast/home/ym56kacy/miniconda3/envs/eval/bin/python
BASE_MODEL=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
MEMSP_MODEL="$REPO/outputs/paper_20261201_608691_h200_q8b_v17_T6_s20_to_25_lr1e6/ckpt/global_step_25/actor/huggingface"

cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

run_one() {
  local LABEL="$1"
  local MODEL_PATH="$2"
  local OUT_DIR="$REPO/outputs/eval_frameworks/amem_${LABEL}"
  mkdir -p "$OUT_DIR"

  echo "=== Starting SGLang server for $LABEL ($MODEL_PATH) ==="
  "$SSP_PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$LABEL" \
    --tp 4 \
    --host 127.0.0.1 \
    --port 30000 \
    --reasoning-parser qwen3 \
    --mem-fraction-static 0.85 \
    > "$OUT_DIR/sglang.log" 2>&1 &
  SERVER_PID=$!

  echo "Waiting for SGLang server on 127.0.0.1:30000..."
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:30000/v1/models >/dev/null 2>&1; then
      echo "SGLang server ready (${i}x2s)!"
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "FATAL: SGLang server exited early; tail:"
      tail -n 30 "$OUT_DIR/sglang.log"
      exit 1
    fi
    sleep 2
  done

  echo "=== Running A-Mem LoCoMo 973-Q eval for $LABEL ==="
  CUDA_VISIBLE_DEVICES="" "$EVAL_PY" "$REPO/eval_frameworks/eval_amem_locomo.py" \
    --base-url http://127.0.0.1:30000/v1 \
    --model "$LABEL" \
    --out-dir "$OUT_DIR" \
    --topk 10 \
    --qa-workers 16

  echo "=== Stopping SGLang server for $LABEL ==="
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  sleep 3
}

run_one "qwen3_8b_base" "$BASE_MODEL"
run_one "qwen3_8b_memsp_s25" "$MEMSP_MODEL"
echo "ALL_AMEM_EVALS_DONE status=0"
