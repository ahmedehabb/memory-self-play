"""In-loop validation (2026-10-17: the only validation path).

Every run is self-contained: it validates on its own allocation at step 0
(val_before_train), every trainer.test_freq steps and at the last step, and
logs to its own tracking run. valtrain/* (validation_train_monitor_every) and
val/ref_budget/* (validation_reference_budget_every and the last step, budget
arms only) run inside that validation, as one merged pass when
memsp.validation_merged_passes is on (the recipe) or as separate passes.
Asynchronous validation (memsp.validation_async / validation_step_override,
scripts/async_validation*) was removed on 2026-10-17.
"""

import csv
import inspect
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

ROOT = Path(__file__).resolve().parents[1]


def _bare(test_freq=5, **attrs):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {"test_freq": test_freq, "val_only": False}})
    for key, value in attrs.items():
        setattr(trainer, key, value)
    return trainer


def test_in_loop_validation_is_due_at_test_freq_multiples_and_the_last_step():
    trainer = _bare(test_freq=5)
    due = []
    for step in range(1, 63):
        trainer.global_steps = step
        if trainer._in_loop_validation_due(step == 62):
            due.append(step)
    assert due == [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 62]
    trainer.config.trainer.test_freq = 10
    trainer.global_steps = 15
    assert not trainer._in_loop_validation_due(False)
    trainer.global_steps = 20
    assert trainer._in_loop_validation_due(False)
    trainer.config.trainer.test_freq = 0                              # 0 = off, even at the last step
    assert not trainer._in_loop_validation_due(True)


def test_the_removed_asynchronous_switches_are_gone():
    config = OmegaConf.load(ROOT / "quarl" / "config" / "rl_config.yaml")
    assert "validation_async" not in config.memsp
    assert "validation_step_override" not in config.memsp
    assert "validation_merged_passes" in config.memsp                 # the merged pass stays
    for name in ("_apply_validation_step_override", "_async_eval_reference_budget_due"):
        assert not hasattr(MemSPRayTrainer, name), name
    source = inspect.getsource(MemSPRayTrainer)
    assert "validation_async" not in source and "validation_step_override" not in source
    for path in (ROOT / "scripts" / "async_validation.py", ROOT / "scripts" / "async_validation_watcher.sh"):
        assert not path.exists(), path
    for path in (ROOT / "examples" / "memsp" / "recipe_multisession.env",
                 ROOT / "examples" / "memsp" / "train_s4_scratch.sh",
                 ROOT / "scripts" / "launch_real_training.sh"):
        text = path.read_text()
        assert "VALIDATION_ASYNC" not in text and "VALIDATION_STEP_OVERRIDE" not in text, path


def test_train_monitor_and_reference_budget_run_only_inside_the_in_loop_validation():
    fit = inspect.getsource(MemSPRayTrainer.fit)
    block = fit[fit.index("if self._in_loop_validation_due(is_last_step):"):]
    block = block[: block.index("_drain_prefix_build_timing()")]
    assert "self._validation_round(" in block
    assert "train_monitor=self._train_monitor_due()," in block
    assert "reference_budget=self._reference_budget_due(is_last_step)," in block
    assert fit.count("self._validation_round(") == 2                  # step 0 + the in-loop one
    assert "self.config.trainer.test_freq > 0 and (" not in fit       # one cadence rule, in one place
    # step 0 (val_before_train): the monitor on its cadence, no reference-budget pass (as before 10-15)
    pre = fit[: fit.index("if val_only:")]
    assert "initial_val = self._validation_round(" in pre
    assert "reference_budget=False," in pre
    # the separate-pass form of a round: validation, then monitor, then reference budget
    round_src = inspect.getsource(MemSPRayTrainer._validation_round)
    assert round_src.index("self._validate_memsp()") < round_src.index("self._train_monitor_validation()")
    assert round_src.index("self._train_monitor_validation()") < round_src.index("self._reference_budget_validation()")


# ---------------------------------------------------------------- the fit loop itself
class _RecordingTracking:
    logged = []

    def __init__(self, *args, **kwargs):
        self.logger = {}

    def log(self, data, step, backend=None):
        type(self).logged.append((step, dict(data)))


def _fit_trainer(tmp_path, monkeypatch, *, merged, val_only=False, total_steps=62, test_freq=5):
    """A trainer whose fit loop runs for real with every rollout/update stubbed out."""
    import quarl.memsp.plot_curves as plot_curves
    import verl.trainer.ppo.metric_utils as metric_utils
    import verl.utils.tracking as tracking

    _RecordingTracking.logged = []
    monkeypatch.setattr(tracking, "Tracking", _RecordingTracking)
    monkeypatch.setattr(metric_utils, "compute_timing_metrics", lambda batch, timing_raw: {})
    monkeypatch.setattr(plot_curves, "plot_curves", lambda *a, **k: None)
    (tmp_path / "run").mkdir()
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({
        "trainer": {"project_name": "p", "experiment_name": "e", "logger": ["console"], "val_only": val_only,
                    "val_before_train": True, "resume_mode": "disable", "default_hdfs_dir": None,
                    "default_local_dir": str(tmp_path / "run" / "ckpt"), "test_freq": test_freq,
                    "total_epochs": 1, "save_freq": 0},
        "actor_rollout_ref": {"rollout": {"n": 4}},
        "memsp": {"dashboard_metric_names": False},
    })
    trainer.total_training_steps = total_steps
    trainer.train_dataloader = [{"input_ids": torch.zeros(1, 2, dtype=torch.long)} for _ in range(total_steps)]
    trainer.prefix_refresh_enabled = False
    trainer._endpoint_prefetch = None
    trainer._prefix_refresh_step = 0
    trainer._online_prefixes = {}
    trainer.multi_session_enabled = True
    trainer.inference_only = False
    trainer.answer_reward_metric = "f1"
    trainer._final_test_files = None
    # recipe cadences: valtrain every 10, reference budget 0.4 every 10 (+ last) on a 0.18 arm
    trainer.validation_train_monitor_every = 10
    trainer.validation_reference_budget_ratio = 0.4
    trainer.validation_reference_budget_every = 10
    trainer.prefix_budget_ratio = 0.18
    trainer.validation_merged_passes = merged
    trainer.validation_fixed_memory_path = None
    trainer._eval_split_dir = "val"
    calls = []

    def validate(**kwargs):
        calls.append((trainer.global_steps, "val", trainer._eval_split_dir, trainer.prefix_budget_ratio))
        return {"val/question_micro_f1": 0.5}

    def monitor():
        calls.append((trainer.global_steps, "valtrain"))
        return {"valtrain/question_micro_f1": 0.6}

    def reference():
        calls.append((trainer.global_steps, "ref_budget"))
        return {"val/ref_budget/question_micro_f1": 0.55}

    def merged_pass(*, train_monitor, reference_budget):
        calls.append((trainer.global_steps, "merged", train_monitor, reference_budget))
        result = {"val/question_micro_f1": 0.5}
        if train_monitor:
            result["valtrain/question_micro_f1"] = 0.6
        if reference_budget:
            result["val/ref_budget/question_micro_f1"] = 0.55
        return result

    trainer._validate_memsp = validate
    trainer._train_monitor_validation = monitor
    trainer._reference_budget_validation = reference
    trainer._merged_validation = merged_pass
    trainer._refresh_online_prefixes = lambda: pytest.fail("no prefix refresh in this test")
    trainer._run_multisession_training_step = lambda batch, timing_raw: (object(), {"memsp/x": 1.0})
    trainer._drain_on_demand_prefix_metrics = lambda: {}
    trainer._prompt_length_metrics_for_step = lambda step: {}
    return trainer, calls


def test_fit_validates_in_loop_every_test_freq_steps_with_the_merged_pass(tmp_path, monkeypatch):
    trainer, calls = _fit_trainer(tmp_path, monkeypatch, merged=True)
    trainer.fit()
    tens = [10, 20, 30, 40, 50, 60]
    fives = [5, 15, 25, 35, 45, 55]
    expected = (
        [(0, "merged", True, False)]                                    # step 0: val + valtrain
        + [(s, "val", "val", 0.18) for s in fives]                      # plain validation
        + [(s, "merged", True, True) for s in tens]                     # val + valtrain + ref budget
        + [(62, "merged", False, True)]                                 # last step: val + ref budget
    )
    assert sorted(calls) == sorted(expected)
    # every validation is logged at its own training step, in the run's own tracking + curves.csv
    val_steps = sorted(step for step, data in _RecordingTracking.logged if "val/question_micro_f1" in data)
    assert val_steps == sorted([0, 62] + fives + tens)
    ref_steps = sorted(s for s, d in _RecordingTracking.logged if "val/ref_budget/question_micro_f1" in d)
    assert ref_steps == tens + [62]
    rows = list(csv.DictReader(open(tmp_path / "run" / "curves.csv")))
    assert [int(r["step"]) for r in rows] == list(range(0, 63))
    assert [int(r["step"]) for r in rows if r.get("val/question_micro_f1")] == sorted([0, 62] + fives + tens)
    assert [int(r["step"]) for r in rows if r.get("valtrain/question_micro_f1")] == [0] + tens


def test_fit_separate_passes_keep_the_same_cadence_and_order(tmp_path, monkeypatch):
    trainer, calls = _fit_trainer(tmp_path, monkeypatch, merged=False, total_steps=12)
    trainer.fit()
    assert calls == [
        (0, "val", "val", 0.18), (0, "valtrain"),
        (5, "val", "val", 0.18),
        (10, "val", "val", 0.18), (10, "valtrain"), (10, "ref_budget"),
        (12, "val", "val", 0.18), (12, "ref_budget"),
    ]


def test_val_only_fit_validates_once_at_step_zero_without_training(tmp_path, monkeypatch):
    """A manual VAL_ONLY evaluation (e.g. ACTOR_PATH = a saved HF export) validates once at step 0:
    val + valtrain (monitor cadence includes 0), no reference-budget pass, no prefix rebuild."""
    trainer, calls = _fit_trainer(tmp_path, monkeypatch, merged=False, val_only=True)
    trainer.prefix_refresh_enabled = True                             # still never rebuilt in val-only
    trainer._run_multisession_training_step = lambda *a: pytest.fail("val-only must not train")
    trainer.fit()
    assert calls == [(0, "val", "val", 0.18), (0, "valtrain")]
    assert {s for s, _ in _RecordingTracking.logged} == {0}
    data = _RecordingTracking.logged[-1][1]
    assert "valtrain/question_micro_f1" in data and "val/ref_budget/question_micro_f1" not in data
    rows = list(csv.DictReader(open(tmp_path / "run" / "curves.csv")))
    assert [int(r["step"]) for r in rows] == [0]
