import pytest

from quarl.main_rl import ray_object_store_bytes


def test_default_is_fraction_of_slurm_job_memory():
    # 256 GB job (SLURM_MEM_PER_NODE is in MB) -> 20% of it, far below Ray's 200 GB node default.
    assert ray_object_store_bytes({"SLURM_MEM_PER_NODE": "262144"}) == int(262144 * 1024 * 1024 * 0.2)


def test_explicit_override_wins():
    env = {"SLURM_MEM_PER_NODE": "262144", "RAY_OBJECT_STORE_MEMORY_BYTES": "1000"}
    assert ray_object_store_bytes(env) == 1000


def test_outside_slurm_keeps_ray_default():
    assert ray_object_store_bytes({}) is None
    assert ray_object_store_bytes({"SLURM_MEM_PER_NODE": "0"}) is None


def test_non_positive_override_rejected():
    with pytest.raises(ValueError):
        ray_object_store_bytes({"RAY_OBJECT_STORE_MEMORY_BYTES": "0"})
