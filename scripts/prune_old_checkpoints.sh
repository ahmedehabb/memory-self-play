#!/usr/bin/env bash
# Disk-hygiene sweep (2026-09-03, see program.md 2026-09-02/03 disk-full
# incident entry). For every run under outputs/train_*/ckpt/, keeps the
# newest checkpoint's optimizer+extra state intact (the real resume point)
# and strips optimizer+extra (keeping only model weights, ~31G vs ~92G)
# from every OLDER checkpoint of that same run -- older checkpoints are
# never a live resume target once a newer one exists, and model-only
# weights are all the frozen-bank/writer-isolation diagnostics in this
# session ever needed (CHECKPOINT_LOAD_CONTENTS=[model]).
#
# Exception: a run whose own launch log(s) contain "[MemSP] training
# complete" is fully finished and will never be resumed, so even ITS
# newest checkpoint gets stripped too -- "keep the newest resumable"
# doesn't apply to a run with no more resuming left to do. Found this gap
# 2026-09-03 when v4/v5 (both complete) sat at 153G each (1 full 92G final
# checkpoint + 2 already-stripped older ones) while disk kept climbing
# toward 100% with the script reporting no-op every cycle -- the pruning
# was working exactly as designed, the design just didn't cover completed
# runs.
#
# Safe to re-run any time; a no-op if nothing new has been saved since the
# last pass. Does not delete any checkpoint directory outright -- only
# trims optimizer/extra shards. Complements (does not replace)
# trainer.max_actor_ckpt_to_keep=2, now the default in train_s4_scratch.sh
# for new/resumed runs -- this script is the manual backstop for the runs
# already active before that default landed, and for the fact that the
# rotation resets on every resume.
set -euo pipefail
MEMSP_WORKSPACE="${MEMSP_WORKSPACE:-$HOME/memsp_workspace}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for run_ckpt_dir in outputs/train_*/ckpt; do
    [ -d "$run_ckpt_dir" ] || continue
    run_dir=$(dirname "$run_ckpt_dir")
    run_name=$(basename "$run_dir")

    # A run is "complete" if any of its launch logs (including .resumeN
    # ones) recorded a clean finish -- in which case even its newest
    # checkpoint is prunable (see header comment).
    complete=false
    for log in "outputs/${run_name}.launch.log" "outputs/${run_name}.launch.log."*; do
        [ -f "$log" ] || continue
        if grep -qF '[MemSP] training complete' "$log" 2>/dev/null; then
            complete=true
            break
        fi
    done

    # Sort by the numeric global_step_N in the path, NOT mtime (ls -dt) --
    # stripping a dir's optimizer files bumps ITS OWN mtime to "now",
    # which can make an older, already-pruned step look newer than the
    # real latest checkpoint and get the sort backwards. Bit us once
    # (2026-09-03): stripped v4/v5's actual step-15 resume point instead
    # of the superseded step-10 dirs. Never use mtime here.
    mapfile -t steps < <(
        for d in "$run_ckpt_dir"/global_step_*/actor; do
            [ -d "$d" ] || continue
            n=$(basename "$(dirname "$d")" | sed 's/global_step_//')
            printf '%d\t%s\n' "$n" "$d"
        done | sort -t$'\t' -k1,1nr | cut -f2
    )
    [ "${#steps[@]}" -eq 0 ] && continue
    if [ "$complete" = true ]; then
        prune_targets=("${steps[@]}")        # every checkpoint, including newest
    elif [ "${#steps[@]}" -le 1 ]; then
        continue                              # active run, only 1 checkpoint: nothing to prune yet
    else
        prune_targets=("${steps[@]:1}")      # active run: skip index 0 (newest, live resume point)
    fi
    for old in "${prune_targets[@]}"; do
        shopt -s nullglob
        stale=("$old"/optim_world_size_*_rank_*.pt "$old"/extra_state_world_size_*_rank_*.pt)
        shopt -u nullglob
        [ "${#stale[@]}" -eq 0 ] && continue  # already pruned
        before=$(du -sh "$old" | cut -f1)
        rm -f "${stale[@]}"
        after=$(du -sh "$old" | cut -f1)
        echo "pruned $old: $before -> $after"
    done
done

echo "--- quota now ---"
df -h "$MEMSP_WORKSPACE"
