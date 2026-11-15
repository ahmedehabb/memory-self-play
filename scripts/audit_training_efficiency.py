#!/usr/bin/env python3
"""Compare a run's phase costs with its own pre-resume baseline; never stop jobs.

Usage: python scripts/audit_training_efficiency.py RUN_DIR --baseline-end-step 5
Historical phase timers may overlap. Ratios are diagnostics, not attribution.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def number(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except (KeyError, TypeError, ValueError):
        return None


def analyze(rows, baseline_end_step, threshold=2.0):
    phases = ("solver_generation", "solver_old_logprob", "qproposer_gates",
              "model_updates", "save_checkpoint", "prefix_refresh", "memsp_validation")
    baseline = [r for r in rows if 0 < float(r["step"]) <= baseline_end_step]
    reference = {}
    for phase in phases:
        values = [number(r, f"timing_s/{phase}") for r in baseline]
        values = [v for v in values if v is not None and v > 0]
        if values:
            reference[phase] = statistics.median(values)
    report = []
    for row in rows:
        step = number(row, "step")
        wall = number(row, "timing_s/iteration_wall")
        wall_kind = "iteration_wall"
        if wall is None:
            wall, wall_kind = number(row, "timing_s/memsp_step"), "training_phase_only"
        generated = number(row, "memsp/solver_branches_generated")
        retained = number(row, "memsp/solver_branches_trained")
        record = {"step": step, "denominator": wall_kind, "phase_ratios": {}, "slow_phases": []}
        if wall and generated is not None and retained is not None:
            record.update(generated_rows=generated, retained_rows=retained,
                          retained_rows_per_hour=3600 * retained / wall,
                          retained_fraction=retained / generated if generated else None)
        for phase, ref in reference.items():
            current = number(row, f"timing_s/{phase}")
            if current is None:
                continue
            ratio = current / ref
            record["phase_ratios"][phase] = ratio
            if step is not None and step > baseline_end_step and ratio >= threshold:
                record["slow_phases"].append(phase)
        report.append(record)
    return {"baseline_end_step": baseline_end_step, "baseline_median_seconds": reference,
            "note": "Phase ratios are not token-normalized; inspect workload, runtime profiles and tokens/sec.",
            "steps": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline-end-step", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=2.0)
    args = parser.parse_args()
    if args.baseline_end_step < 1 or args.threshold <= 1:
        parser.error("baseline end step must be positive and threshold must exceed one")
    with (args.run_dir / "curves.csv").open() as handle:
        result = analyze(list(csv.DictReader(handle)), args.baseline_end_step, args.threshold)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
