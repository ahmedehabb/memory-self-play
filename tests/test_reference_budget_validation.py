"""Budget arms also validate at the reference budget ratio (2026-10-10)."""

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _trainer(ratio, reference, every=10):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.prefix_budget_ratio = ratio
    trainer.validation_reference_budget_ratio = reference
    trainer.validation_reference_budget_every = every
    trainer.global_steps = 10
    return trainer


def test_reference_pass_runs_only_for_a_different_budget_on_its_schedule():
    assert _trainer(0.25, 0.4)._reference_budget_due(False)
    assert not _trainer(0.4, 0.4)._reference_budget_due(True)     # same budget: nothing to add
    assert not _trainer(0.25, 0.0)._reference_budget_due(True)    # off
    off_schedule = _trainer(0.25, 0.4)
    off_schedule.global_steps = 15
    assert not off_schedule._reference_budget_due(False)
    assert off_schedule._reference_budget_due(True)               # always at the last step


def test_reference_pass_uses_the_reference_ratio_and_restores_it():
    trainer = _trainer(0.25, 0.4)
    seen = {}

    def validate():
        seen["ratio"] = trainer.prefix_budget_ratio
        seen["dir"] = trainer._eval_split_dir
        return {"val/f1": 0.5, "val/span_oracle_bank_f1": 0.7}

    trainer._validate_memsp = validate
    metrics = trainer._reference_budget_validation()
    assert seen == {"ratio": 0.4, "dir": "val_ref_budget"}
    assert metrics == {"val/ref_budget/f1": 0.5, "val/ref_budget/span_oracle_bank_f1": 0.7}
    assert trainer.prefix_budget_ratio == 0.25 and trainer._eval_split_dir == "val"
