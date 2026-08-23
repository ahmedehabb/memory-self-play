#!/bin/bash
# Start the episode memory service with the exact policy tokenizer. Run this on
# the service node; it does not allocate or release Slurm resources.
set -euo pipefail

WS=/hkfs/work/workspace/scratch/tum_eyi5958-myspace3
REPO=$WS/projects/harness/SSP
PY=$WS/miniconda3/envs/ssp_ms3/bin/python
if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "FATAL: MODEL_PATH must be the exact actor tokenizer snapshot" >&2
    exit 2
fi
MODEL_PATH=${MODEL_PATH%/}
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "FATAL: MODEL_PATH does not exist: $MODEL_PATH" >&2
    exit 2
fi
PORT=${PORT:-8101}
DEFAULT_BUDGET=${DEFAULT_BUDGET:-4096}
EMBEDDING_MODEL=${EMBEDDING_MODEL:-}
EMBEDDING_DEVICE=${EMBEDDING_DEVICE:-cpu}
EMBEDDING_PROVIDER=${EMBEDDING_PROVIDER:-hf}

export PYTHONPATH=$REPO
export HF_HUB_OFFLINE=1
ARGS=(--host 0.0.0.0 --port "$PORT" --default_budget "$DEFAULT_BUDGET" --tokenizer "$MODEL_PATH")
if [ -n "$EMBEDDING_MODEL" ]; then
    ARGS+=(--embedding_model "$EMBEDDING_MODEL" --embedding_device "$EMBEDDING_DEVICE" --embedding_provider "$EMBEDDING_PROVIDER")
fi
exec "$PY" "$REPO/quarl/tool/memory_server.py" "${ARGS[@]}"
