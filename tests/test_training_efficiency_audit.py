from scripts.audit_training_efficiency import analyze


def test_resume_slowdown_with_stable_workload_is_flagged():
    rows = [
        {"step": "5", "timing_s/solver_generation": "60", "timing_s/iteration_wall": "120",
         "memsp/solver_branches_generated": "100", "memsp/solver_branches_trained": "20"},
        {"step": "6", "timing_s/solver_generation": "360", "timing_s/iteration_wall": "600",
         "memsp/solver_branches_generated": "100", "memsp/solver_branches_trained": "20"},
    ]
    result = analyze(rows, 5)
    assert result["steps"][1]["slow_phases"] == ["solver_generation"]
    assert result["steps"][1]["retained_rows_per_hour"] == 120
    assert result["steps"][1]["phase_ratios"]["solver_generation"] == 6


def test_legacy_timing_and_missing_values_are_explicit():
    result = analyze([{"step": "1", "timing_s/memsp_step": "60", "timing_s/solver_generation": "nan"}], 1)
    assert result["steps"][0]["denominator"] == "training_phase_only"
    assert result["baseline_median_seconds"] == {}
