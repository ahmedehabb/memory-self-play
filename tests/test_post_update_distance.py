"""Post-update behavior-policy distance probe (2026-10-11)."""

import inspect
import math

import pytest
import torch

from quarl.worker.fsdp_worker import policy_distance_metrics


def test_unchanged_policy_has_zero_distance():
    old = torch.log(torch.full((2, 3), 0.5))
    m = policy_distance_metrics(old, old.clone(), torch.ones(2, 3))
    assert m["k1_sum"] == 0.0 and m["k3_sum"] == 0.0
    assert m["token_clip_sum"] == 0.0 and m["seq_clip_sum"] == 0.0
    assert m["tokens"] == 6.0 and m["seqs"] == 2.0


def test_moved_policy_reports_kl_clip_and_sequence_ratio():
    old = torch.zeros(1, 4)                      # log 1
    new = torch.tensor([[0.5, 0.0, -0.5, 0.0]])  # token 0 up, token 2 down; token 3 masked out
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    m = policy_distance_metrics(old, new, mask, token_clip=(0.2, 0.285), seq_clip=(3e-4, 4e-4))
    k3 = (math.exp(0.5) - 1 - 0.5) + (math.exp(-0.5) - 1 + 0.5)
    assert m["k3_sum"] == pytest.approx(k3)
    assert m["k1_sum"] == pytest.approx(0.0)       # signed estimate cancels; k3 does not
    assert m["token_clip_sum"] == 2.0               # e^0.5 > 1.285 and e^-0.5 < 0.8
    assert m["seq_clip_sum"] == 0.0                 # sequence mean log-ratio 0
    assert m["seq_abs_log_ratio"] == [pytest.approx(0.0)]


def test_trainer_passes_the_probe_rows_to_every_role_update():
    from quarl.trainer.ppo import ssp_ray_trainer as S

    src = inspect.getsource(S.SSPRayPPOTrainer._update_on_trajectories)
    assert 'gen_batch.meta_info["post_update_probe_rows"]' in src


def test_parameter_sample_uses_fixed_coordinates():
    from quarl.worker.fsdp_worker import QuarkActorRolloutRefWorker as W

    worker = object.__new__(W)
    module = torch.nn.Linear(64, 64)

    class Actor:
        actor_module = module

    worker.actor = Actor()
    first = worker._sample_parameters(n_params=1, n_coords=16)
    second = worker._sample_parameters(n_params=1, n_coords=16)
    assert torch.equal(first[0][1], second[0][1])


def test_heavy_tail_token_is_reported_separately():
    # 2026-11-02 (ledger 393): one token whose probability rose by e^17 dominates k3 (r63 step 5: 1354.8 with k1 .020)
    old = torch.tensor([[-20.0, -1.0, -1.0, -1.0]])
    new = torch.tensor([[-3.0, -1.0, -1.0, -1.0]])
    m = policy_distance_metrics(old, new, torch.ones(1, 4))
    assert m["token_abs_log_ratio_max"] == pytest.approx(17.0)
    assert m["far_token_sum"] == 1.0
    assert m["k3_sum"] > 1e6
