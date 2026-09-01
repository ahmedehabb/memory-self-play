#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/ssp_runtime.sh"
ssp_activate

REPO=$SSP_REPO_ROOT
RAW=$REPO/data/raw/locomo10.json
SESSIONS=$REPO/data/streams/locomo_sessions.parquet
ALL_EPISODES=$REPO/data/streams/stage4_all_streams.parquet
TRAIN=$REPO/data/streams/stage4_simple_writer_train.parquet
VAL=$REPO/data/streams/stage4_simple_writer_val.parquet
LADDER_DIR=$REPO/data/streams/overfit_ladder
EXPECTED_SHA256=79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
SOURCE_URL=https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json

mkdir -p "$(dirname "$RAW")" "$(dirname "$SESSIONS")" "$LADDER_DIR"
if [[ ! -f "$RAW" ]]; then
    curl --fail --location --retry 3 --output "$RAW" "$SOURCE_URL"
fi
printf '%s  %s\n' "$EXPECTED_SHA256" "$RAW" | sha256sum --check --status || {
    echo "FATAL: LoCoMo source checksum mismatch: $RAW" >&2
    exit 1
}

cd "$REPO"
python examples/memsp/build_session_stream.py --input "$RAW" --output "$SESSIONS"
python examples/memsp/build_stage2_dataset.py \
    --sessions-parquet "$SESSIONS" --output "$ALL_EPISODES"
python examples/memsp/split_stage4_dataset.py \
    --input "$ALL_EPISODES" \
    --val-streams locomo_conv-26,locomo_conv-49 \
    --train-output "$TRAIN" --val-output "$VAL"
cp --reflink=auto "$VAL" "$REPO/data/streams/locomo_2val_conv26_49_full.parquet"

# Ladder levels are chronological prefixes of the same complete conversation,
# independent of the random one/two-session span assigned to a row.
python - "$ALL_EPISODES" "$LADDER_DIR" <<'PY'
import sys
from pathlib import Path
import pandas as pd

source, output = Path(sys.argv[1]), Path(sys.argv[2])
frame = pd.read_parquet(source)
frame = frame[frame.extra_info.map(lambda x: x["stream_id"] == "locomo_conv-41")].copy()
frame["_k"] = frame.extra_info.map(lambda x: int(x["k"]))
frame = frame.sort_values("_k").drop(columns="_k").reset_index(drop=True)
for name, count in (
    ("stage0_k0", 1),
    ("stage1_k0to2", 3),
    ("stage2_k0to9", 10),
    ("stage3_k0to19", 20),
    ("stage4_full_conv41", len(frame)),
):
    frame.iloc[:count].to_parquet(output / f"{name}.parquet", index=False)
    print(f"{name}: {min(count, len(frame))} rows")
PY

python examples/memsp/check_train_val_stream_overlap.py \
    --train "$TRAIN" "$LADDER_DIR/stage4_full_conv41.parquet" --val "$VAL"
