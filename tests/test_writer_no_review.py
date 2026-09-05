"""2026-09-05: the writer's review-then-train step was removed from the
main per-step training path entirely (not just defaulted off) -- it
discarded the sampled draft's own tokens/log-probs and trained PPO only
on a greedy (temperature=0.0) reviewed rewrite, confirmed via a live
4-arm real-training run to be collapsing writer policy entropy. This
test exercises the REAL `_generate_writer_trajectories` method, not a
reimplementation, to lock in that review is never called from this path.

Prefix-refresh's own separate use of `_review_writer_trajectories`
(never PPO-trained, a best-of-attempts memory-candidate mechanism with no
gradient-mismatch consequence) is untouched and out of scope here.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer  # noqa: E402


class _FakeGeneration:
    def __init__(self, tag):
        self.tag = tag


def test_generate_writer_trajectories_never_calls_review():
    calls = []

    def fake_generate_role_trajectories(batch, timing_raw, *, phase, n, temperature):
        calls.append({"phase": phase, "n": n, "temperature": temperature})
        return _FakeGeneration(phase)

    def fail_if_review_called(*_args, **_kwargs):
        raise AssertionError(
            "_review_writer_trajectories must never be called from the "
            "main writer training path"
        )

    stub = SimpleNamespace(
        writer_n=4,
        writer_temperature=0.8,
        _generate_role_trajectories=fake_generate_role_trajectories,
        _review_writer_trajectories=fail_if_review_called,
    )
    batch = SimpleNamespace(non_tensor_batch={"extra_info": [{}]})

    result = MemSPRayTrainer._generate_writer_trajectories(stub, batch, {})

    assert len(calls) == 1
    assert calls[0]["phase"] == "writer"
    assert calls[0]["n"] == 4
    assert calls[0]["temperature"] == 0.8
    # the sampled draft generation is returned as-is -- no post-processing,
    # no wrapping, no second generation call of any kind.
    assert result.tag == "writer"


def test_generate_writer_trajectories_ignores_stale_review_config():
    """Even if writer_review_passes/writer_review_temperature are still
    set on self (e.g. carried over from prefix-refresh's own config),
    the main writer path must not read or act on them anymore."""
    calls = []

    def fake_generate_role_trajectories(batch, timing_raw, *, phase, n, temperature):
        calls.append(phase)
        return _FakeGeneration(phase)

    def fail_if_review_called(*_args, **_kwargs):
        raise AssertionError("review must not run regardless of passes config")

    stub = SimpleNamespace(
        writer_n=2,
        writer_temperature=1.0,
        writer_review_passes=3,  # would have looped 3x under the old code
        writer_review_temperature=0.0,
        _generate_role_trajectories=fake_generate_role_trajectories,
        _review_writer_trajectories=fail_if_review_called,
    )
    batch = SimpleNamespace(non_tensor_batch={"extra_info": [{}, {}]})

    MemSPRayTrainer._generate_writer_trajectories(stub, batch, {})

    assert calls == ["writer"]
