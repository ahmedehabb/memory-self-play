#!/usr/bin/env bash
# Launch LAUNCHER on allocation JOB/NODE as soon as UNIT_TO_WAIT has ended AND the
# allocation is verifiably free (AGENTS.md: systemd unit + numeric Slurm step + trainer
# process must all be gone). A leftover allocation lock is removed only in that case.
# Usage: bash scripts/launch_when_free.sh JOB NODE UNIT_TO_WAIT LAUNCHER_FILE NEW_UNIT LOG
set -uo pipefail
JOB=$1; NODE=$2; WAIT_UNIT=$3; LAUNCHER=$4; NEW_UNIT=$5; LOG=$6
REPO_OUT=$(dirname "$LAUNCHER")
while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 60; done
sleep 45
for attempt in 1 2 3 4 5; do
    # extern and batch are the allocation's own housekeeping steps, not runs
    steps=$(squeue --steps -j "$JOB" -h -o '%i' | grep -Evc 'extern|batch' || true)
    procs=$(ssh -o ConnectTimeout=10 "$NODE" "pgrep -u $USER -f '[q]uarl.main_rl' | wc -l" 2>/dev/null || echo 99)
    if [[ "$steps" == "0" && "$procs" == "0" ]]; then break; fi
    echo "$(date +%T) allocation $JOB not free yet (steps=$steps trainer_procs=$procs)" >> "$LOG.watch"
    sleep 60
done
if [[ "$steps" != "0" || "$procs" != "0" ]]; then
    echo "$(date +%T) NOT launching: allocation still busy" >> "$LOG.watch"; exit 3
fi
rmdir "$REPO_OUT/hourly_monitor/allocation_locks/$JOB.lockdir" 2>/dev/null || true
echo "$(date +%T) launching $NEW_UNIT on $JOB/$NODE" >> "$LOG.watch"
systemd-run --user --unit="$NEW_UNIT" /bin/bash -c \
  "cd $(dirname "$REPO_OUT") && exec /usr/bin/srun --overlap --jobid=$JOB -N1 -w $NODE bash -c 'bash $LAUNCHER' > $LOG 2>&1"
