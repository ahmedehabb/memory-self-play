import pytest
import subprocess
from types import SimpleNamespace

from quarl.memsp.runtime_metrics import efficiency_metrics, runtime_profile


def test_rates_include_whole_iteration_and_keep_retained_distinct():
    source = {"memsp/solver_branches_generated": 1000, "memsp/solver_branches_trained": 100}
    rates = efficiency_metrics(source, 7200)
    assert rates["efficiency/solver_generated_rows_per_hour"] == 500
    assert rates["efficiency/solver_retained_rows_per_hour"] == 50
    assert rates["efficiency/solver_retained_row_fraction"] == pytest.approx(.1)
    assert efficiency_metrics(source, 0) == {"timing_s/iteration_wall": 0}


def test_profile_records_allowlisted_runtime_without_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-never-be-recorded")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="index, uuid, name\n0, GPU-example, H100\n"))
    profile = runtime_profile()
    assert profile["cpu_affinity"]
    assert "torch" in profile["packages"]
    assert "OPENAI_API_KEY" not in profile["environment"]
    assert "must-never-be-recorded" not in str(profile)
    assert profile["node_gpus"] == [{"index": "0", "uuid": "GPU-example", "name": "H100"}]


def test_profile_uses_resolved_config_and_survives_gpu_query_timeout(monkeypatch):
    monkeypatch.setenv("ROLLOUT_GPU_MEM_UTIL", "0.7")
    def timed_out(*args, **kwargs):
        assert kwargs["timeout"] == 3
        raise subprocess.TimeoutExpired(args[0], 3)
    monkeypatch.setattr(subprocess, "run", timed_out)
    config = {"rollout": {"gpu_memory_utilization": .2,
                          "engine_kwargs": {"sglang": {"max_running_requests": 128, "api_key": "secret"}}},
              "actor": {"fsdp_config": {"optimizer_offload": True}}}
    profile = runtime_profile(config)
    assert profile["environment"]["ROLLOUT_GPU_MEM_UTIL"] == "0.7"
    assert profile["resolved_runtime"]["rollout"]["gpu_memory_utilization"] == .2
    assert profile["resolved_runtime"]["actor"]["fsdp_config"]["optimizer_offload"] is True
    assert profile["gpu_snapshot_error"] == "TimeoutExpired"
    assert "secret" not in str(profile)
    assert config["rollout"]["engine_kwargs"]["sglang"]["api_key"] == "secret"
