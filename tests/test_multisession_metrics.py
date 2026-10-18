import pytest

from quarl.memsp.multisession import (
    exam_age_bucket,
    exam_age_metrics,
    finalize_exam_age_metrics,
)
from quarl.trainer.ppo.memsp_ray_trainer import _aggregate_episode_metrics


def _q(first, evaluation, qtype="single_hop"):
    return {"first_evidence_session_index": first,
            "evaluation_session_index": evaluation, "qtype": qtype}


def test_age_buckets():
    assert [exam_age_bucket(_q(5, e)) for e in (5, 7, 10, 15, 30)] == [
        "d0", "d1_2", "d3_5", "d6_10", "d11p"]
    with pytest.raises(ValueError):
        exam_age_bucket(_q(5, 4))


def test_exam_age_metrics_are_population_weighted_across_episodes():
    # Episode A: two branches, one old temporal question; episode B: one fresh question.
    a = exam_age_metrics([_q(0, 12, "temporal")], [[1.0], [0.0]], [[0.8], [0.2]], horizon=8)
    b = exam_age_metrics([_q(3, 3)], [[1.0], [1.0]], [[1.0], [1.0]], horizon=0)
    observations = {}
    for episode in (a, b):
        for key, value in episode.items():
            observations.setdefault(key, []).append(value)
    out = _aggregate_episode_metrics(observations)
    assert out["memsp/exam_age/d11p/n"] == 2
    assert out["memsp/exam_age/d11p/answer_mean"] == 0.5
    assert out["memsp/exam_age/d11p/credit_mean"] == 0.5
    assert out["memsp/exam_age_temporal/d11p/answer_mean"] == 0.5
    assert out["memsp/exam_age/d0/answer_mean"] == 1.0
    assert out["memsp/exam_horizon/h8/answer_mean"] == 0.5
    assert out["memsp/exam_horizon/h0/n"] == 2


def test_exam_age_metrics_reject_misaligned_scores():
    with pytest.raises(ValueError):
        exam_age_metrics([_q(0, 1)], [[1.0, 0.0]], [[1.0, 0.0]], horizon=2)


def test_finalize_skips_empty_buckets():
    assert "memsp/exam_age/d0/answer_mean" not in finalize_exam_age_metrics(
        {"memsp/exam_age/d0/n": 0.0, "memsp/exam_age/d0/answer_sum": 0.0})
