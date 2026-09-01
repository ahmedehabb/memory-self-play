#!/usr/bin/env bash
# Audit, launch, and verify the diagnosed 2026-08-30 MemSP 20-step fleet.
#
# This script must run on a login/controller host with access to both the user
# systemd bus and Slurm.  It never backgrounds srun itself: each allocation gets
# one user-systemd service whose foreground process is the exact srun owner.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(cd "$SCRIPT_DIR/.." && pwd -P)
LOCK_ROOT=$REPO/outputs/hourly_monitor/allocation_locks
LOG_ROOT=$REPO/outputs/launch_logs

# unit|job|node|launcher|run|log
FLEET=(
  "ssp-train-a20-r2|273701|cn21|outputs/.launch_train_20260830_a_baseline_gatemh_on_20s_r2.sh|train_20260830_a_baseline_gatemh_on_20s_r2|train_20260830_a_baseline_gatemh_on_20s_r2.log"
  "ssp-train-b20-r2|250269|cn09|outputs/.launch_train_20260830_b_gatemh_on_20s_r2.sh|train_20260830_b_gatemh_on_20s_r2|train_20260830_b_gatemh_on_20s_r2.log"
  "ssp-train-c20-r2|273838|cn01|outputs/.launch_train_20260830_c_wide_retrieval_20s_r2.sh|train_20260830_c_wide_retrieval_20s_r2|train_20260830_c_wide_retrieval_20s_r2.log"
  "ssp-train-d20-r2|273851|cn07|outputs/.launch_train_20260830_d_wide_memory_budget_20s_r2.sh|train_20260830_d_wide_memory_budget_20s_r2|train_20260830_d_wide_memory_budget_20s_r2.log"
  "ssp-train-e20-mhrelax|273852|cn19|outputs/.launch_train_20260830_e_multihop_taxonomy_relaxed_20s.sh|train_20260830_e_multihop_taxonomy_relaxed_20s|train_20260830_e_multihop_taxonomy_relaxed_20s.log"
)

usage() {
  echo "usage: $0 audit|launch|verify" >&2
  exit 2
}

split_row() {
  IFS='|' read -r unit job node launcher run log_name <<<"$1"
  launcher=$REPO/$launcher
  out_dir=$REPO/outputs/$run
  log_path=$LOG_ROOT/$log_name
}

job_record() {
  squeue -h -j "$1" -o '%T|%j|%N' | head -n 1
}

numeric_steps() {
  local job=$1
  squeue --steps -h -j "$job" -o '%i|%T|%N' \
    | awk -F'|' -v job="$job" '$1 ~ ("^" job "\\.[0-9]+$") {print}'
}

remote_trainers() {
  local job=$1 node=$2
  # This short overlapping diagnostic step is read-only. Its srun remains in
  # the foreground and exits before ownership is evaluated.
  srun --overlap --jobid="$job" -N1 -w "$node" --ntasks=1 \
    /bin/bash -c "pgrep -af 'quarl[.]main_rl|memsp_ray_trainer|launch_real_training[.]sh' || true"
}

audit_one() {
  local row=$1 record state job_name job_node steps procs load_state
  split_row "$row"

  [[ -x "$launcher" ]] || {
    echo "FATAL $unit: missing executable launcher $launcher" >&2
    return 1
  }
  [[ ! -e "$out_dir" ]] || {
    echo "FATAL $unit: fresh output path already exists: $out_dir" >&2
    return 1
  }
  load_state=$(systemctl --user show "$unit.service" -p LoadState --value 2>/dev/null || true)
  if [[ -n "$load_state" && "$load_state" != "not-found" ]]; then
    echo "FATAL $unit: controller unit already exists (LoadState=$load_state)" >&2
    return 1
  fi

  record=$(job_record "$job")
  [[ -n "$record" ]] || {
    echo "FATAL $unit: allocation $job is absent from squeue" >&2
    return 1
  }
  IFS='|' read -r state job_name job_node <<<"$record"
  [[ "$state" == "RUNNING" ]] || {
    echo "FATAL $unit: allocation $job state is $state, not RUNNING" >&2
    return 1
  }
  [[ "$job_name" == hold* ]] || {
    echo "FATAL $unit: allocation $job name is $job_name, not hold*" >&2
    return 1
  }
  [[ "$job_node" == "$node" ]] || {
    echo "FATAL $unit: allocation $job is on $job_node, expected $node" >&2
    return 1
  }

  steps=$(numeric_steps "$job")
  [[ -z "$steps" ]] || {
    echo "FATAL $unit: allocation $job already has numeric step(s): $steps" >&2
    return 1
  }
  procs=$(remote_trainers "$job" "$node")
  [[ -z "$procs" ]] || {
    echo "FATAL $unit: trainer process already resides on $node: $procs" >&2
    return 1
  }
  [[ ! -d "$LOCK_ROOT/$job.lockdir" ]] || {
    echo "FATAL $unit: allocation lock exists: $LOCK_ROOT/$job.lockdir" >&2
    return 1
  }
  echo "AUDIT_OK unit=$unit job=$job node=$node name=$job_name"
}

audit_fleet() {
  local row
  command -v systemctl >/dev/null
  command -v squeue >/dev/null
  command -v srun >/dev/null
  for row in "${FLEET[@]}"; do
    audit_one "$row"
  done
}

launch_fleet() {
  local row service_command
  # Resolve every owner before creating any service. Never partially launch a
  # fleet because a later allocation was stale or already occupied.
  audit_fleet
  mkdir -p "$LOG_ROOT"
  for row in "${FLEET[@]}"; do
    split_row "$row"
    service_command="cd $REPO && exec /usr/bin/srun --overlap --jobid=$job -N1 -w $node bash -c 'bash $launcher' > $log_path 2>&1"
    systemd-run --user --unit="$unit" /bin/bash -c "$service_command"
    echo "LAUNCH_SUBMITTED unit=$unit job=$job node=$node log=$log_path"
  done
  echo "Run '$0 verify' from a separate command after services have initialized."
}

verify_one() {
  local row steps procs size
  split_row "$row"
  systemctl --user is-active --quiet "$unit.service" || {
    echo "FATAL $unit: systemd controller is not active" >&2
    return 1
  }
  steps=$(numeric_steps "$job")
  [[ -n "$steps" ]] || {
    echo "FATAL $unit: no persistent numeric Slurm step for $job" >&2
    return 1
  }
  [[ -d "$LOCK_ROOT/$job.lockdir" ]] || {
    echo "FATAL $unit: expected allocation lock is absent" >&2
    return 1
  }
  procs=$(remote_trainers "$job" "$node")
  [[ -n "$procs" ]] || {
    echo "FATAL $unit: no compute-node trainer process" >&2
    return 1
  }
  [[ -f "$log_path" ]] || {
    echo "FATAL $unit: launch log is absent" >&2
    return 1
  }
  size=$(stat -c '%s' "$log_path")
  (( size > 0 )) || {
    echo "FATAL $unit: launch log is empty" >&2
    return 1
  }
  if rg -n -i 'Traceback|REAL_TRAINING_RESULT status=[1-9]|CUDA out of memory|OutOfMemoryError|NCCL.*error|FATAL:' "$log_path" >/dev/null; then
    echo "FATAL $unit: fatal signature present in $log_path" >&2
    rg -n -i 'Traceback|REAL_TRAINING_RESULT status=[1-9]|CUDA out of memory|OutOfMemoryError|NCCL.*error|FATAL:' "$log_path" | tail -n 20 >&2
    return 1
  fi
  echo "VERIFY_OK unit=$unit job=$job node=$node step=$steps log_bytes=$size"
}

verify_fleet() {
  local row jobs
  jobs=$(IFS=,; echo "273701,250269,273838,273851,273852")
  systemctl --user list-units 'ssp-*' --all --no-pager
  squeue --steps -j "$jobs"
  find "$LOCK_ROOT" -name '*.lockdir' -print 2>/dev/null | sort || true
  for row in "${FLEET[@]}"; do
    verify_one "$row"
  done
}

case "${1:-}" in
  audit) audit_fleet ;;
  launch) launch_fleet ;;
  verify) verify_fleet ;;
  *) usage ;;
esac
