"""Observable runtime costs; these metrics never select or modify training rows."""

import importlib.metadata
import csv
import io
import os
import platform
import subprocess
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import time
import uuid


@contextmanager
def phase_progress(run_dir, operation, role, step, rows):
    """Coordinator-only phase records; never periodic or a training decision.

    A start without a terminal record identifies interrupted/in-flight work.
    Telemetry write failures must not mask a training exception or stop work.
    """
    if run_dir is None:
        yield
        return
    identity = uuid.uuid4().hex
    start = time.perf_counter()
    common = {"id": identity, "operation": operation, "role": role,
              "step": int(step), "rows": int(rows)}

    def emit(status, **extra):
        record = {**common, "status": status, "unix_time": time.time(), **extra}
        try:
            with (Path(run_dir) / "phase_progress.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as error:
            logging.getLogger(__name__).warning("Could not record phase progress: %s", type(error).__name__)

    emit("start")
    try:
        yield
    except BaseException as error:
        emit("error", seconds=time.perf_counter() - start, exception_type=type(error).__name__)
        raise
    else:
        emit("end", seconds=time.perf_counter() - start)


def trainer_phase_progress(trainer, operation, role, rows):
    config = getattr(trainer, "config", None)
    settings = getattr(config, "trainer", None)
    target = getattr(settings, "default_local_dir", None)
    return phase_progress(os.path.dirname(target) if target else None, operation,
                          role, getattr(trainer, "global_steps", 0), rows)


def runtime_profile(actor_rollout_ref=None):
    packages = {}
    for name in ("torch", "transformers", "sglang", "ray", "flash-attn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    profile = {
        "python": platform.python_version(), "host": platform.node(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "packages": packages,
        "environment": {key: os.environ.get(key) for key in (
            "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "SLURM_STEP_ID",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAY_NUM_CPUS",
            "SSP_VERL_ROOT", "MEMORY_EMBEDDING_DEVICE", "ACTOR_OPTIMIZER_OFFLOAD",
            "ROLLOUT_GPU_MEM_UTIL", "ULYSSES_SP",
            "TORCHINDUCTOR_COMPILE_THREADS", "ROLLOUT_TP", "ROLLOUT_MAX_BATCHED_TOKENS",
            "SGLANG_MAX_RUNNING_REQUESTS", "ACTOR_PARAM_OFFLOAD",
        )},
    }
    # Persist resolved values: launcher environment alone misses defaults and
    # Hydra overrides. Keep only runtime fields, rather than arbitrary config.
    config = actor_rollout_ref or {}
    fields = {
        "actor": ("ppo_micro_batch_size_per_gpu", "ppo_max_token_len_per_gpu",
                  "use_dynamic_bsz", "ulysses_sequence_parallel_size", "fsdp_config"),
        "rollout": ("gpu_memory_utilization", "tensor_model_parallel_size",
                    "max_num_batched_tokens", "max_num_seqs", "free_cache_engine",
                    "engine_kwargs", "log_prob_max_token_len_per_gpu"),
        "model": ("use_fused_kernels",),
    }
    profile["resolved_runtime"] = {
        section: {key: config.get(section, {}).get(key) for key in keys}
        for section, keys in fields.items()
    }
    fsdp = config.get("actor", {}).get("fsdp_config") or {}
    profile["resolved_runtime"]["actor"]["fsdp_config"] = {
        key: fsdp.get(key) for key in ("param_offload", "optimizer_offload", "offload_policy", "fsdp_size")
    }
    engine = (config.get("rollout", {}).get("engine_kwargs") or {}).get("sglang") or {}
    profile["resolved_runtime"]["rollout"]["engine_kwargs"] = {"sglang": {
        key: engine.get(key) for key in (
            "max_running_requests", "chunked_prefill_size", "disable_cuda_graph",
            "disable_radix_cache", "attention_backend", "mem_fraction_static",
        )
    }}
    # Query without initializing CUDA in the trainer driver. nvidia-smi can
    # expose every node GPU, so retain UUIDs and the visibility environment;
    # this snapshot must not be interpreted as per-worker peak allocation.
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
             "--format=csv,nounits"], capture_output=True, text=True, timeout=3, check=True,
        )
        profile["node_gpus"] = [
            {key.strip(): value.strip() for key, value in row.items()}
            for row in csv.DictReader(io.StringIO(result.stdout))
        ]
    except (OSError, subprocess.SubprocessError) as error:
        profile["gpu_snapshot_error"] = type(error).__name__
    return profile


def efficiency_metrics(metrics, wall_seconds):
    """Rates use outer iteration wall time, including prefix, validation and save.

    A retained row is not necessarily a nonzero gradient row. Keep the name
    explicit; these rates must not be called effective policy improvements.
    """
    result = {"timing_s/iteration_wall": float(wall_seconds)}
    if wall_seconds <= 0:
        return result
    generated = float(metrics.get("memsp/solver_branches_generated", 0) or 0)
    retained = float(metrics.get("memsp/solver_branches_trained", 0) or 0)
    if generated:
        result["efficiency/solver_generated_rows_per_hour"] = generated * 3600 / wall_seconds
        result["efficiency/solver_retained_rows_per_hour"] = retained * 3600 / wall_seconds
        result["efficiency/solver_retained_row_fraction"] = retained / generated
    return result
