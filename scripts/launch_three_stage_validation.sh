#!/usr/bin/env bash
# Three-stage validation attribution for one model (base by default):
#   gold_direct   : solver reads the official gold evidence turns  (solver ceiling)
#   writer_oracle : solver reads the policy-written memory entries that cite the
#                   gold spans, no retrieval needed               (writer loss)
#   writer_search : full writer -> retrieval -> solver pipeline    (deployment)
# gold_direct - writer_oracle isolates writer compression; writer_oracle -
# writer_search isolates retrieval. Each stage is one VAL_ONLY smoke-gate pass.
#
# Usage: srun --overlap --jobid=<id> -N1 -w <node> bash scripts/launch_three_stage_validation.sh <TAG>
set -euo pipefail
[[ $# -ge 1 ]] || { echo "usage: $0 TAG" >&2; exit 2; }
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
TAG=$1
export VAL_ONLY=True INFERENCE_ONLY=true TOTAL_STEPS=1 SAVE_FREQ=0 TEST_FREQ=0
export VALIDATION_MAX_BATCHES=${VALIDATION_MAX_BATCHES:-999}
BASE_PORT=${MEMORY_PORT:-18210}
i=0
for mode in gold_direct writer_oracle writer_search; do
    export VALIDATION_EVIDENCE_MODE=$mode
    export MEMORY_PORT=$((BASE_PORT + i))
    i=$((i + 1))
    set +e
    bash "$SCRIPT_DIR/launch_smoke_gate.sh" "val3_${TAG}_${mode}"
    echo "THREE_STAGE_RESULT mode=$mode status=$?"
    set -e
done
