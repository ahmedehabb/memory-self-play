"""Self-judge vote aggregation (2026-11-02, ledger 410)."""

import pytest

from quarl.memsp.scoring import aggregate_judge_votes


def test_mean_is_the_legacy_rule():
    assert aggregate_judge_votes([1.0, 0.0]) == 0.5
    assert aggregate_judge_votes([1.0]) == 1.0


def test_unanimous_counts_only_agreed_correct():
    assert aggregate_judge_votes([1.0, 1.0], "unanimous") == 1.0
    assert aggregate_judge_votes([1.0, 0.0], "unanimous") == 0.0   # a split vote is not graded correct
    assert aggregate_judge_votes([0.0, 0.0], "unanimous") == 0.0


def test_split_votes_no_longer_look_like_ideal_difficulty():
    # four solver answers to one essay-gold question, two judge votes each, the judge splitting on three
    votes = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
    s_mean = sum(aggregate_judge_votes(v) for v in votes) / 4
    s_unan = sum(aggregate_judge_votes(v, "unanimous") for v in votes) / 4
    assert 4 * s_mean * (1 - s_mean) == pytest.approx(0.9375)   # near the reward's maximum
    assert 4 * s_unan * (1 - s_unan) == pytest.approx(0.75)


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        aggregate_judge_votes([1.0], "majority")
