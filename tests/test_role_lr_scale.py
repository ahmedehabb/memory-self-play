"""Per-role learning-rate scale on the shared optimizer (2026-10-31, ledger 347)."""
import pytest
import torch

from quarl.worker.fsdp_worker import maybe_pause_scheduler_step, scaled_role_lr


def _opt():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([p], lr=4e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    return opt, sched


def test_scale_applies_during_the_update_and_is_undone_without_a_scheduler_step():
    opt, sched = _opt()
    seen = []
    with maybe_pause_scheduler_step(sched, advance=False), scaled_role_lr(opt, 0.25):
        seen.append(opt.param_groups[0]["lr"])
        sched.step()                       # paused: does nothing
    assert seen == [pytest.approx(1e-6)]
    assert opt.param_groups[0]["lr"] == pytest.approx(4e-6)


def test_a_scheduler_step_inside_the_update_wins():
    opt, sched = _opt()
    with maybe_pause_scheduler_step(sched, advance=True), scaled_role_lr(opt, 0.25):
        sched.step()                       # resets lr to base * lambda
    assert opt.param_groups[0]["lr"] == pytest.approx(4e-6)


def test_unit_scale_and_bad_scale():
    opt, _ = _opt()
    with scaled_role_lr(opt, 1.0):
        assert opt.param_groups[0]["lr"] == pytest.approx(4e-6)
    with pytest.raises(ValueError):
        with scaled_role_lr(opt, 0.0):
            pass
