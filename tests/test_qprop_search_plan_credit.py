"""Search-plan credit attribution (2026-09-04): each dialog's ORIGINAL
(non-retry) search-plan generation is credited with the mean
`proposer_reward` of its own eligible multi-hop candidates, once every
candidate's reward is final -- exercised against the real
`MemSPRayTrainer._attribute_search_plan_credit`, not a reimplementation.

Covers the properties explicitly required before spending real GPU time:
a dialog whose plan needed a serialization retry never gets credited (not
on the original sampling distribution); a dialog with zero eligible
downstream candidates is EXCLUDED, not assigned zero; the credited reward
is the correct per-dialog mean; and a dialog absent from window_row (no
search rows generated at all) is a no-op.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer  # noqa: E402


def _dp(n, resp_len=4):
    from verl.protocol import DataProto
    from tensordict import TensorDict

    tensors = {
        "responses": torch.zeros((n, resp_len), dtype=torch.long),
        "response_mask": torch.ones((n, resp_len), dtype=torch.long),
    }
    return DataProto(batch=TensorDict(tensors, batch_size=[n]))


def _stub():
    stub = SimpleNamespace()
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    return stub


def _run(
    prop_cands, prop_tasks, window_row, from_retry, raw_candidate_count=None,
    world_size=1,
):
    stub = _stub()
    n = len(window_row)
    gen = _dp(n) if n else _dp(0)
    info = {
        "gen": gen,
        "window_row": window_row,
        "from_retry": from_retry,
        "raw_candidate_count": raw_candidate_count or {},
    }
    return MemSPRayTrainer._attribute_search_plan_credit(
        stub, prop_cands, prop_tasks, info, world_size=world_size,
    )


def _cand(wid_index, qtype, reason, reward):
    """A prop_cands[k]/prop_tasks[k] pair sharing index kk."""
    cand = {"qtype": qtype, "proposer_reward_reason": reason, "proposer_reward": reward}
    task = {"window_id": f"w{wid_index}"}
    return cand, task


def test_none_info_is_a_clean_noop():
    batch, metrics = MemSPRayTrainer._attribute_search_plan_credit(
        _stub(), [], [], None,
    )
    assert batch is None
    assert metrics == {}


def test_dialog_with_eligible_candidates_gets_their_mean_reward():
    cands, tasks = [], []
    for reward in (0.2, 0.8, 1.0):
        c, t = _cand(0, "multi_hop", "solver_difficulty", reward)
        cands.append(c)
        tasks.append(t)
    batch, metrics = _run(
        cands, tasks,
        window_row={"w0": 0}, from_retry={"w0": False},
    )
    assert batch is not None
    assert len(batch.batch) == 1
    assert float(batch.batch["token_level_scores"][0, -1]) == pytest.approx(
        np.mean([0.2, 0.8, 1.0])
    )
    assert metrics["qprop/search_plan_credited_dialogs"] == 1.0
    assert metrics["qprop/search_plan_excluded_all_inconclusive"] == 0.0
    assert metrics["qprop/search_plan_reward_mean"] == pytest.approx(np.mean([0.2, 0.8, 1.0]))


def test_retry_dialog_is_excluded_even_with_eligible_downstream_candidates():
    c, t = _cand(0, "multi_hop", "solver_difficulty", 0.9)
    batch, metrics = _run(
        [c], [t],
        window_row={"w0": 0}, from_retry={"w0": True},
    )
    assert batch is None
    assert metrics["qprop/search_plan_credited_dialogs"] == 0.0
    assert metrics["qprop/search_plan_excluded_from_retry"] == 1.0
    assert metrics["qprop/search_plan_excluded_all_inconclusive"] == 0.0


def test_purely_inconclusive_downstream_excludes_not_zeroes():
    """Every multi-hop candidate for this dialog is genuinely inconclusive
    (verifier disagreement / curriculum miss / etc, none of them the search
    plan's own fault) -- the dialog must be excluded, never assigned a
    reward of 0.0 (0.0 is a legitimate, very-easy-question reward, not the
    same thing as 'we learned nothing about this plan')."""
    cands, tasks = [], []
    for reason in (
        "excluded_verification_inconclusive:gate_C",
        "excluded_curriculum_allocation_miss:coverage_target",
    ):
        c, t = _cand(0, "multi_hop", reason, -1.0)
        cands.append(c)
        tasks.append(t)
    batch, metrics = _run(
        cands, tasks,
        window_row={"w0": 0}, from_retry={"w0": False},
    )
    assert batch is None
    assert metrics["qprop/search_plan_credited_dialogs"] == 0.0
    assert metrics["qprop/search_plan_excluded_all_inconclusive"] == 1.0
    assert metrics["qprop/search_plan_reward_mean"] == 0.0


def test_malformed_candidate_counts_against_the_plan_at_the_invalid_penalty():
    """2026-09-04 survivorship-bias fix: a malformed/gate-rejected question
    IS the search plan's own fault (its evidence pool fed a composition
    that couldn't even satisfy the format contract), so it now counts at
    the plain invalid penalty rather than being silently excluded like a
    genuinely inconclusive outcome."""
    c, t = _cand(0, "multi_hop", "invalid_or_rejected:parse", -1.0)
    batch, metrics = _run(
        [c], [t],
        window_row={"w0": 0}, from_retry={"w0": False},
    )
    assert batch is not None
    assert float(batch.batch["token_level_scores"][0, -1]) == pytest.approx(-1.0)
    assert metrics["qprop/search_plan_credited_dialogs"] == 1.0


def test_one_good_and_five_malformed_no_longer_scores_like_six_good():
    """The exact survivorship-bias example: averaging only the eligible
    subset let a plan producing one good question and many failures score
    identically to a plan whose candidates were ALL good. Now the
    malformed ones drag the mean down."""
    cands, tasks = [], []
    good, _ = _cand(0, "multi_hop", "solver_difficulty", 1.0)
    cands.append(good)
    tasks.append({"window_id": "w0"})
    for _ in range(5):
        bad, _ = _cand(0, "multi_hop", "invalid_or_rejected:parse", -1.0)
        cands.append(bad)
        tasks.append({"window_id": "w0"})
    mixed_batch, mixed_metrics = _run(
        cands, tasks, window_row={"w0": 0}, from_retry={"w0": False},
    )
    all_good = [_cand(0, "multi_hop", "solver_difficulty", 1.0)[0] for _ in range(6)]
    all_good_tasks = [{"window_id": "w0"} for _ in range(6)]
    clean_batch, clean_metrics = _run(
        all_good, all_good_tasks, window_row={"w0": 0}, from_retry={"w0": False},
    )
    mixed_reward = float(mixed_batch.batch["token_level_scores"][0, -1])
    clean_reward = float(clean_batch.batch["token_level_scores"][0, -1])
    assert mixed_reward == pytest.approx((1.0 + 5 * -1.0) / 6)
    assert clean_reward == pytest.approx(1.0)
    assert mixed_reward < clean_reward


def test_zero_reward_eligible_candidate_is_still_credited_not_excluded():
    """A genuinely trivial-difficulty (reward=0.0) but ELIGIBLE candidate
    must still credit the dialog at 0.0 -- distinct from the inconclusive
    case above, which excludes entirely."""
    c, t = _cand(0, "multi_hop", "solver_difficulty", 0.0)
    batch, metrics = _run(
        [c], [t],
        window_row={"w0": 0}, from_retry={"w0": False},
    )
    assert batch is not None
    assert float(batch.batch["token_level_scores"][0, -1]) == pytest.approx(0.0)
    assert metrics["qprop/search_plan_credited_dialogs"] == 1.0


def test_non_multihop_candidates_never_contribute_to_search_plan_credit():
    c1, t1 = _cand(0, "single_hop", "solver_difficulty", 1.0)
    c2, t2 = _cand(0, "multi_hop", "solver_difficulty", 0.4)
    batch, metrics = _run(
        [c1, c2], [t1, t2],
        window_row={"w0": 0}, from_retry={"w0": False},
    )
    assert float(batch.batch["token_level_scores"][0, -1]) == pytest.approx(0.4)


def test_dialog_absent_from_window_row_is_never_credited():
    """No search rows exist for a dialog at all (e.g. search generation was
    skipped) -- nothing to select_idxs against, so it's simply absent, not
    an error and not a credited/excluded count."""
    c, t = _cand(0, "multi_hop", "solver_difficulty", 0.7)
    batch, metrics = _run([c], [t], window_row={}, from_retry={})
    assert batch is None
    assert metrics["qprop/search_plan_credited_dialogs"] == 0.0


def test_multiple_dialogs_each_get_their_own_dialogs_mean_not_a_global_mean():
    cands, tasks = [], []
    for wid, reward in ((0, 0.9), (0, 0.1), (1, 0.5)):
        c, t = _cand(wid, "multi_hop", "solver_difficulty", reward)
        cands.append(c)
        tasks.append(t)
    batch, metrics = _run(
        cands, tasks,
        window_row={"w0": 0, "w1": 1}, from_retry={"w0": False, "w1": False},
    )
    assert len(batch.batch) == 2
    rewards = sorted(float(batch.batch["token_level_scores"][i, -1]) for i in range(2))
    assert rewards == [pytest.approx(0.5), pytest.approx(0.5)]  # w0 mean(0.9,0.1)=0.5, w1=0.5
    assert metrics["qprop/search_plan_credited_dialogs"] == 2.0


# --------------------------------------------------- world-size divisibility

def test_batch_is_padded_to_a_world_size_multiple_not_dropped():
    """2026-09-04 bug fix: the distributed actor hard-asserts
    len(batch) % world_size == 0 (reproduced crash: 'AssertionError: number
    of items:[3] < k_partitions:[4]'). 3 real credited dialogs, world_size=4
    -- must come back as a multiple of 4 by padding (duplicating a real
    credited row), never by dropping one of the 3 genuine dialogs, and the
    metrics must still report the true (unpadded) count."""
    cands, tasks = [], []
    for wid, reward in ((0, 0.2), (1, 0.5), (2, 0.9)):
        c, t = _cand(wid, "multi_hop", "solver_difficulty", reward)
        cands.append(c)
        tasks.append(t)
    batch, metrics = _run(
        cands, tasks,
        window_row={"w0": 0, "w1": 1, "w2": 2},
        from_retry={"w0": False, "w1": False, "w2": False},
        world_size=4,
    )
    assert len(batch.batch) == 4
    assert len(batch.batch) % 4 == 0
    assert metrics["qprop/search_plan_credited_dialogs"] == 3.0
    rewards = [float(batch.batch["token_level_scores"][i, -1]) for i in range(4)]
    # every row's reward is one of the 3 real credited rewards -- the 4th
    # (padded) row duplicates one of them, never introduces a new value.
    assert all(r in (pytest.approx(0.2), pytest.approx(0.5), pytest.approx(0.9)) for r in rewards)


def test_already_divisible_batch_is_untouched_by_padding():
    cands, tasks = [], []
    for wid, reward in ((0, 0.2), (1, 0.5), (2, 0.9), (3, 0.1)):
        c, t = _cand(wid, "multi_hop", "solver_difficulty", reward)
        cands.append(c)
        tasks.append(t)
    batch, metrics = _run(
        cands, tasks,
        window_row={"w0": 0, "w1": 1, "w2": 2, "w3": 3},
        from_retry=dict.fromkeys(["w0", "w1", "w2", "w3"], False),
        world_size=4,
    )
    assert len(batch.batch) == 4
    assert metrics["qprop/search_plan_credited_dialogs"] == 4.0
