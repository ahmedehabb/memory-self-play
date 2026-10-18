"""2026-10-13: robust writer advantage normalization.

On ac3 (budget 0.18) one write that deleted many cited entries scored a
``question_delta`` sum of -22.75 while the rest of the writer batch sat within
+-1. Under ``batch_std`` that row set the step's std and shrank every other
write's advantage toward 0; the normalized advantage itself had no bound.
"""
import numpy as np
import pytest
import torch

from quarl.memsp.multisession import WRITER_ADV_METRIC_PREFIX, robust_writer_advantages

M = WRITER_ADV_METRIC_PREFIX


def _batch_with_outlier(seed=0, n=200, sigma=0.5, outlier=-22.75):
    rng = np.random.default_rng(seed)
    inliers = rng.normal(0.0, sigma, size=n - 1)
    return np.concatenate([inliers, [outlier]]), inliers


def test_one_mass_delete_row_does_not_set_the_batch_scale():
    raw, inliers = _batch_with_outlier()
    adv, metrics = robust_writer_advantages(raw.tolist(), norm="batch_std", clip=5.0)
    adv = np.asarray(adv)
    true_std = float(inliers.std())
    expected = inliers / true_std
    assert np.all(np.abs(adv[:-1] - expected) <= 0.05 * np.abs(expected) + 1e-9)
    assert metrics[M + "scale_robust"] == pytest.approx(true_std, rel=0.05)
    assert metrics[M + "scale_plain"] > 3 * metrics[M + "scale_robust"]  # the old divisor
    assert metrics[M + "raw_abs_max"] == pytest.approx(22.75)
    assert adv[-1] == -5.0 and metrics[M + "adv_clipped_frac"] == pytest.approx(1 / 200)
    # the old normalizer: every inlier shrunk by the outlier's std
    plain = raw / raw.std()
    assert np.abs(plain[:-1]).max() < 0.5 * np.abs(expected).max()


def test_clip_bounds_every_mode_and_zero_disables_it():
    raw = [0.0, 0.3, -0.3, 12.0, -40.0, 0.1, -0.1, 0.2]
    for norm in ("batch_std", "group_std", "none"):
        adv, metrics = robust_writer_advantages(raw, norm=norm, clip=2.5)
        assert max(abs(a) for a in adv) <= 2.5, norm
        assert metrics[M + "adv_clipped_frac"] == pytest.approx(2 / 8), norm
        unclipped, metrics0 = robust_writer_advantages(raw, norm=norm, clip=0.0)
        assert metrics0[M + "adv_clipped_frac"] == 0.0
        if norm == "batch_std":
            assert max(abs(a) for a in unclipped) > 2.5  # scaled, not bounded
        else:
            assert unclipped == pytest.approx(raw)       # group_std / none: untouched without a clip
    # group_std / none never rescale: only the clip applies
    adv, _ = robust_writer_advantages(raw, norm="none", clip=5.0)
    assert adv == pytest.approx([0.0, 0.3, -0.3, 5.0, -5.0, 0.1, -0.1, 0.2])


def test_zero_rows_stay_zero_and_small_batches_use_the_plain_std():
    raw = [0.0, 0.4, 0.0, -0.4, 0.0, 3.0]
    adv, _ = robust_writer_advantages(raw, norm="batch_std", clip=5.0)
    assert [a for a, r in zip(adv, raw) if r == 0.0] == [0.0, 0.0, 0.0]
    for norm in ("group_std", "none"):
        adv, _ = robust_writer_advantages(raw, norm=norm, clip=1.0)
        assert [a for a, r in zip(adv, raw) if r == 0.0] == [0.0, 0.0, 0.0]
    # fewer than four rows: nothing to winsorize, the plain std is the divisor
    pair = torch.tensor([-0.35, 0.35])
    adv, metrics = robust_writer_advantages(pair.tolist(), norm="batch_std", clip=5.0)
    assert adv == pytest.approx((pair / pair.std(unbiased=False)).tolist())
    assert metrics[M + "scale_robust"] == metrics[M + "scale_plain"]
    # a constant batch is left alone (no division by ~0)
    adv, metrics = robust_writer_advantages([0.0] * 5, norm="batch_std", clip=5.0)
    assert adv == [0.0] * 5 and metrics[M + "scale_robust"] == 0.0
    with pytest.raises(ValueError):
        robust_writer_advantages(raw, norm="per_group", clip=5.0)


def test_grpo_writer_path_uses_the_robust_normalizer_and_leaves_the_proposer_alone():
    """The writer's GRPO path (ssp trainer) scales rows by the robust std and clips;
    the question proposer keeps the plain batch std."""
    import inspect

    from quarl.trainer.ppo import ssp_ray_trainer as S
    src = inspect.getsource(S.SSPRayPPOTrainer._update_on_trajectories)
    writer_block = src.index('if role == "writer":\n', src.index("compute_advantage("))
    proposer_block = src.index('elif writer_norm == "batch_std":', writer_block)
    assert "robust_writer_advantages(" in src[writer_block:proposer_block]
    assert "scale_advantages_by_batch_std(" in src[proposer_block:]
    assert "robust_writer_advantages(" not in src[proposer_block:]
    # the exact tensor arithmetic the writer block performs
    n, width = 200, 6
    raw, inliers = _batch_with_outlier(n=n)
    mask = torch.zeros(n, width)
    mask[:, :3] = 1.0
    adv = torch.tensor(raw, dtype=torch.float32).unsqueeze(-1) * mask
    rows = (adv * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
    scaled, _ = robust_writer_advantages(rows.tolist(), norm="batch_std", clip=5.0)
    out = torch.tensor(scaled, dtype=adv.dtype).unsqueeze(-1) * mask
    assert torch.allclose(out[:, 3:], torch.zeros(n, width - 3))  # only response tokens carry it
    assert float(out[-1, 0]) == -5.0
    assert torch.allclose(out[:-1, 0], torch.tensor(inliers / inliers.std(), dtype=torch.float32), rtol=0.05, atol=1e-6)
