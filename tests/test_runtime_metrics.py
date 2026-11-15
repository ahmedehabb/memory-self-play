import pytest
import subprocess
from types import SimpleNamespace

from quarl.memsp.runtime_metrics import efficiency_metrics, runtime_profile
from quarl.memsp.runtime_metrics import phase_progress, trainer_phase_progress
import json
import time
from pathlib import Path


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


def test_phase_progress_pairs_role_events_and_measures_wall_time(tmp_path, monkeypatch):
    ticks = iter([10., 12.5])
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks))
    with phase_progress(tmp_path, "actor_update", "solver", 7, 128):
        pass
    rows = [json.loads(l) for l in (tmp_path / "phase_progress.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["start", "end"]
    assert rows[0]["id"] == rows[1]["id"]
    assert rows[1]["seconds"] == 2.5
    assert rows[1]["rows"] == 128
    assert rows[1]["role"] == "solver" and rows[1]["step"] == 7


def test_phase_progress_records_error_without_replacing_original_exception(tmp_path):
    original = ValueError("do not record raw training text")
    with pytest.raises(ValueError) as caught:
        with phase_progress(tmp_path, "old_logprob", "writer", 1, 4):
            raise original
    assert caught.value is original
    text = (tmp_path / "phase_progress.jsonl").read_text()
    final = json.loads(text.splitlines()[-1])
    assert final["status"] == "error" and final["exception_type"] == "ValueError"
    assert "raw training text" not in text


def test_phase_progress_write_failure_does_not_stop_training(tmp_path, monkeypatch, caplog):
    def denied(*args, **kwargs):
        raise PermissionError()
    monkeypatch.setattr(Path, "open", denied)
    with phase_progress(tmp_path, "actor_update", "qproposer", 1, 8):
        reached = True
    assert reached
    assert "Could not record phase progress" in caplog.text


def test_partial_trainer_without_output_config_still_executes():
    with trainer_phase_progress(SimpleNamespace(), "old_logprob", "solver", 4):
        reached = True
    assert reached
