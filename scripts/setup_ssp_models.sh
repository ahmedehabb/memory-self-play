#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/ssp_runtime.sh"
ssp_activate

QWEN_REVISION=${QWEN_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}
mkdir -p "$SSP_MODEL_ROOT"

hf download Qwen/Qwen3-8B \
    --revision "$QWEN_REVISION" \
    --local-dir "$SSP_MODEL_ROOT/Qwen3-8B"
hf download BAAI/bge-small-en-v1.5 \
    --local-dir "$SSP_MODEL_ROOT/bge-small-en-v1.5"

# examples/memsp/train_s4_scratch.sh requires ACTOR_PATH to resolve under
# $SSP_HF_HOME/hub (a deliberate reproducibility guard, not a stale check --
# see program.md 2026-08-29 "DECISION: wire the graph multihop architecture"
# entry), which the flat --local-dir download above does not satisfy. Also
# fetch the standard HF cache layout so training can point ACTOR_PATH at
# $SSP_HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$QWEN_REVISION directly.
# The two downloads are independent copies (no dedup between --local-dir and
# the cache) -- both are kept since inference scripts in this repo already
# reference the flat $SSP_MODEL_ROOT/Qwen3-8B path.
# HF_HUB_CACHE (if set in the shell -- this account has one pointing at an
# unrelated project's cache) takes precedence over HF_HOME for cache
# location, so both must be overridden or the download silently lands
# somewhere else entirely.
HF_HOME="$SSP_HF_HOME" HF_HUB_CACHE="$SSP_HF_HOME/hub" \
    hf download Qwen/Qwen3-8B --revision "$QWEN_REVISION"

python - "$SSP_MODEL_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name in ("Qwen3-8B", "bge-small-en-v1.5"):
    path = root / name
    config = path / "config.json"
    if not config.is_file():
        raise SystemExit(f"missing model config: {config}")
    json.loads(config.read_text())
    print(f"verified {name}: {path}")
PY
