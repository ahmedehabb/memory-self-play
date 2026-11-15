"""Observable runtime costs; these metrics never select or modify training rows."""

import importlib.metadata
import os
import platform


def runtime_profile():
    packages = {}
    for name in ("torch", "transformers", "sglang", "ray", "flash-attn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(), "host": platform.node(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "packages": packages,
        "environment": {key: os.environ.get(key) for key in (
            "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "SLURM_STEP_ID",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAY_NUM_CPUS",
            "SSP_VERL_ROOT", "MEMORY_EMBEDDING_DEVICE", "ACTOR_OPTIMIZER_OFFLOAD",
            "ROLLOUT_GPU_MEM_UTIL", "ULYSSES_SP",
        )},
    }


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
