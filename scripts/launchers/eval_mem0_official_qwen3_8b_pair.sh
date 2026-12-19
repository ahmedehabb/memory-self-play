#!/bin/bash
# Mem0 official-protocol LoCoMo eval: Qwen3-8B base and MemSP s25 in parallel (TP=2 each on one 4xH100 node).
# Usage: bash eval_mem0_official_qwen3_8b_pair.sh <run_tag> [which=both|base|memsp] [extra eval args...]
set -uo pipefail
REPO=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/memory-self-play
SSP_PY=/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/conda_env/ssp_upstream/bin/python
EVAL_PY=/mnt/vast/home/ym56kacy/miniconda3/envs/eval/bin/python
BASE_MODEL=${BASE_MODEL:-/mnt/vast/workspaces/cot_pixel_prediction/memory/workspace_memoryselfplay/hf_home/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
MEMSP_MODEL="${MEMSP_MODEL:-$REPO/outputs/paper_20261201_608691_h200_q8b_v17_T6_s20_to_25_lr1e6/ckpt/global_step_25/actor/huggingface}"
BASE_LABEL="${BASE_LABEL:-qwen3_8b_base}"
MEMSP_LABEL="${MEMSP_LABEL:-qwen3_8b_memsp_s25}"

TAG="$1"; shift
WHICH="${1:-both}"; shift || true
EXTRA=("$@")

cd "$REPO"
export TOKENIZERS_PARALLELISM=false
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null; }
trap cleanup EXIT

run_one() {
  local LABEL="$1" MODEL_PATH="$2" GPUS="$3" PORT="$4"
  local OUT_DIR="$REPO/outputs/eval_frameworks/mem0official_${TAG}_${LABEL}"
  mkdir -p "$OUT_DIR"
  echo "[$LABEL] starting SGLang on GPUs $GPUS port $PORT"
  CUDA_VISIBLE_DEVICES="$GPUS" "$SSP_PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" --served-model-name "$LABEL" \
    --tp 2 --host 127.0.0.1 --port "$PORT" \
    --reasoning-parser qwen3 --mem-fraction-static 0.85 \
    > "$OUT_DIR/sglang.log" 2>&1 &
  local SPID=$!
  PIDS+=("$SPID")
  trap "kill $SPID 2>/dev/null || true" EXIT
  for i in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "[$LABEL] server ready"; break; }
    kill -0 "$SPID" 2>/dev/null || { echo "[$LABEL] FATAL server died"; tail -n 30 "$OUT_DIR/sglang.log"; return 1; }
    sleep 2
  done
  CUDA_VISIBLE_DEVICES="" "$EVAL_PY" "$REPO/eval_frameworks/eval_mem0_locomo_official.py" \
    --base-url "http://127.0.0.1:$PORT/v1" --model "$LABEL" --out-dir "$OUT_DIR" "${EXTRA[@]}" \
    > "$OUT_DIR/eval.log" 2>&1
  local RC=$?
  echo "[$LABEL] eval finished rc=$RC"
  kill "$SPID" 2>/dev/null || true
  return $RC
}

[ "$WHICH" = "both" -o "$WHICH" = "base" ] && { run_one "$BASE_LABEL" "$BASE_MODEL" 0,1 30000 & }
[ "$WHICH" = "both" -o "$WHICH" = "memsp" ] && { run_one "$MEMSP_LABEL" "$MEMSP_MODEL" 2,3 30001 & }
wait
echo "ALL_DONE tag=$TAG"
