import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_semantic_reward_posterior.py"
SPEC = importlib.util.spec_from_file_location("analyze_semantic_reward_posterior", SCRIPT)
POST = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(POST)


def test_posterior_mean_difficulty_uses_second_moment():
    # Uniform posterior: E[p(1-p)] = 1/6, whereas plugging E[p]=1/2
    # into 4p(1-p) would incorrectly return 1.
    assert POST.posterior_mean_difficulty(0, 0, 1.0, 1.0) == pytest.approx(2.0 / 3.0)


def test_beta_binomial_fit_is_positive_and_tracks_calibration_mean():
    trials = [
        {"k": 0, "n": 4}, {"k": 1, "n": 4}, {"k": 2, "n": 4},
        {"k": 3, "n": 4}, {"k": 4, "n": 4},
    ] * 4
    alpha, beta, info = POST.fit_beta_binomial(trials)
    assert alpha > 0 and beta > 0
    assert alpha / (alpha + beta) == pytest.approx(0.5, abs=1e-3)
    assert info["calibration_candidates"] == 20

