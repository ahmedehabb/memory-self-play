#!/usr/bin/env bash
# Frozen-diagnostic-bank checkpoint evaluation: measures solver F1 for one
# saved checkpoint against a memory bank that never changes, isolating
# solver-policy learning from prefix-refresh/writer drift.
#
# Why this exists (program.md 2026-09-02): every completed round-6/7 arm's
# `val/solver_f1_all` conflates two different things that both move at
# once -- the solver's own policy improving, and the prefix cache being
# regenerated from scratch every prefix_refresh.max_age_steps (default 5),
# which can silently lose LoCoMo evidence coverage (measured 6-16
# percentage points of source-span coverage lost from step 0 to step 20
# across R1-R4). A frozen bank removes the second variable entirely: same
# questions, same memory, every checkpoint, so any F1 change is real
# solver learning.
#
# This needs NO trainer code changes. It is exactly
# `trainer.val_only=True` + `trainer.resume_mode=resume_path` +
# `memsp.validation_fixed_memory_path=<snapshot>` -- three already-wired,
# already-tested config knobs (memsp_ray_trainer.py:5455-5492,
# fixed_validation_snapshots at :843) that have simply never been
# orchestrated together before. Any run's `val/step_0000_memory.json` (or
# any other step's) is already the exact format `fixed_validation_snapshots`
# expects -- no export/conversion step needed.
#
# Usage: srun --overlap --jobid=<id> --ntasks=1 --nodes=1 \
#          bash scripts/run_fixed_bank_diagnostic.sh <RUN_NAME> <CKPT_DIR> <FIXED_MEMORY_JSON> [STAGED_REPO]
#   RUN_NAME           unique name for this diagnostic pass's own output dir
#   CKPT_DIR            e.g. outputs/train_20260902_r8a_baseline/ckpt/global_step_10
#   FIXED_MEMORY_JSON   e.g. outputs/train_20260902_r8a_baseline/val/step_0000_memory.json
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: $0 RUN_NAME CKPT_DIR FIXED_MEMORY_JSON [STAGED_REPO]" >&2
    exit 2
fi

RUN_NAME=$1
CKPT_DIR=$2
FIXED_MEMORY_JSON=$3
STAGED_REPO_ARG=${4:-}

if [[ ! -d "$CKPT_DIR" ]]; then
    echo "FATAL: CKPT_DIR does not exist: $CKPT_DIR" >&2
    exit 2
fi
if [[ ! -f "$FIXED_MEMORY_JSON" ]]; then
    echo "FATAL: FIXED_MEMORY_JSON does not exist: $FIXED_MEMORY_JSON" >&2
    exit 2
fi

export VAL_ONLY=True
export RESUME_MODE=resume_path
export RESUME_FROM_PATH
RESUME_FROM_PATH=$(cd "$CKPT_DIR" && pwd -P)
export VALIDATION_FIXED_MEMORY_PATH
VALIDATION_FIXED_MEMORY_PATH=$(cd "$(dirname "$FIXED_MEMORY_JSON")" && pwd -P)/$(basename "$FIXED_MEMORY_JSON")

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "$SCRIPT_DIR/launch_real_training.sh" "$RUN_NAME" "$STAGED_REPO_ARG"
