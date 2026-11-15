import pytest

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
    profile = runtime_profile()
    assert profile["cpu_affinity"]
    assert "torch" in profile["packages"]
    assert "OPENAI_API_KEY" not in profile["environment"]
    assert "must-never-be-recorded" not in str(profile)
