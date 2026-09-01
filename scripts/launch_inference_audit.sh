#!/usr/bin/env bash
# Complete one-step MemSP inference audit: official held-out validation plus
# proposer -> graph -> gates -> writer -> memory -> solver -> reward/artifacts,
# with no log-prob/reference/optimizer calls and no checkpoint writes.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 RUN_NAME [STAGED_REPO]" >&2
    exit 2
fi

export INFERENCE_ONLY=true
export TOTAL_STEPS=${TOTAL_STEPS:-1}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
export SAVE_FREQ=0
# launch_smoke_gate performs the official step-0 validation. Avoid repeating
# the same held-out validation after the self-play inference batch.
export TEST_FREQ=0
# Keep the production writer envelope explicit. Gate 021's temporary 1536
# override must never leak into inference tuning or the next training run.
export WRITER_MAX_NEW_TOKENS=${WRITER_MAX_NEW_TOKENS:-6144}
export PREFIX_MAX_NEW_TOKENS=${PREFIX_MAX_NEW_TOKENS:-6144}
# The ordinary smoke gate keeps the expensive multi-hop necessity verifier off.
# A full inference audit must exercise it: otherwise graph candidates can be
# counted as accepted without testing whether every semantic node is needed.
export ENABLE_GATE_MH=${ENABLE_GATE_MH:-true}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
RUN_NAME=$1
set +e
bash "$SCRIPT_DIR/launch_smoke_gate.sh" "$@"
status=$?
set -e

# Always summarize durable partial artifacts. A completed audit contains all
# three sections; on failure this still identifies the last role/stage reached.
RUN_DIR="${OUTPUT_ROOT:-$SCRIPT_DIR/../outputs}/$RUN_NAME"
python "$SCRIPT_DIR/report_inference_audit.py" "$RUN_DIR" \
    --output "$RUN_DIR/inference_audit_summary.json" || true
exit "$status"
