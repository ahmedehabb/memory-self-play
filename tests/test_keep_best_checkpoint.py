"""Keep the best checkpoint (2026-10-17, user: "keep the BEST checkpoint", no early stopping).

After each in-loop validation at step N > 0 whose val/question_micro_f1 is strictly
higher than the best so far, ckpt/global_step_N is recreated as ckpt/best_step_N with
hard links (built in .partial, marker last, then renamed); the previous best_step_* is
removed only after that, and ckpt/best.json {step, f1, se, path} is written. Validation
and save of step N may come in either order; a step without a checkpoint
(TEST_FREQ != SAVE_FREQ) can never become best. Errors are logged, never raised.
"""

import json
import os

import pytest
import torch
from omegaconf import OmegaConf

from quarl.memsp import checkpoint_export as ckpt
from quarl.memsp.checkpoint_export import BestCheckpointKeeper
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _save(root, step, payload=None):
    """A complete eval-only checkpoint global_step_N (HF export + trainer files + marker)."""
    hf = ckpt.hf_export_dir(str(root), step)
    os.makedirs(hf, exist_ok=True)
    with open(os.path.join(hf, "config.json"), "w") as handle:
        json.dump({"model_type": "qwen3"}, handle)
    with open(os.path.join(hf, "model.safetensors"), "wb") as handle:
        handle.write(payload if payload is not None else f"weights of step {step}".encode())
    with open(os.path.join(ckpt.step_dir(str(root), step), "memsp_state.json"), "w") as handle:
        json.dump({"version": 7}, handle)
    ckpt.write_completion_marker(str(root), step)


def _weights(directory):
    with open(os.path.join(directory, "actor", "huggingface", "model.safetensors"), "rb") as handle:
        return handle.read()


def _best_dirs(root):
    return sorted(name for name in os.listdir(root) if name.startswith("best_step_"))


def _step(keeper, root, step, f1, *, se=0.02, saved=True):
    """One fit-loop step: validation first, then the save of the same step (the trainer's order)."""
    keeper.observe_validation(step, f1, se, save_due=saved)
    if saved:
        _save(root, step)
        keeper.observe_checkpoint(step)


def _keeper(root, messages=None):
    return BestCheckpointKeeper(str(root), log=(messages.append if messages is not None else (lambda m: None)))


def test_an_improvement_is_kept_and_the_previous_best_removed(tmp_path):
    keeper = _keeper(tmp_path)
    _step(keeper, tmp_path, 5, 0.40)
    assert _best_dirs(tmp_path) == ["best_step_5"]
    assert os.path.isfile(tmp_path / "best_step_5" / ckpt.BEST_DIR_MARKER)
    assert _weights(tmp_path / "best_step_5") == b"weights of step 5"
    _step(keeper, tmp_path, 10, 0.50, se=0.021)
    assert _best_dirs(tmp_path) == ["best_step_10"]                    # old best removed after the new one
    best = json.loads((tmp_path / "best.json").read_text())
    assert (best["step"], best["f1"], best["se"]) == (10, 0.50, 0.021)
    assert best["path"] == str(tmp_path / "best_step_10")
    assert keeper.best["step"] == 10
    # the copy is a complete checkpoint: HF export, trainer files, completion marker
    for rel in ("actor/huggingface/config.json", "actor/huggingface/model.safetensors",
                "memsp_state.json", ckpt.COMPLETE_MARKER):
        assert (tmp_path / "best_step_10" / rel).is_file(), rel
    assert not list(tmp_path.glob("*.partial"))


def test_an_equal_or_worse_validation_leaves_the_best_unchanged(tmp_path):
    keeper = _keeper(tmp_path)
    _step(keeper, tmp_path, 10, 0.50)
    before = (tmp_path / "best.json").read_text()
    _step(keeper, tmp_path, 15, 0.50)                                  # equal: not strictly higher
    _step(keeper, tmp_path, 20, 0.45)                                  # worse
    assert _best_dirs(tmp_path) == ["best_step_10"]
    assert (tmp_path / "best.json").read_text() == before
    assert keeper.best["step"] == 10 and keeper.pending is None


def test_step_zero_and_missing_or_nan_metrics_are_ignored(tmp_path):
    keeper = _keeper(tmp_path)
    keeper.observe_validation(0, 0.9, save_due=True)                   # untrained model: no checkpoint
    keeper.observe_validation(5, None, save_due=True)
    keeper.observe_validation(5, float("nan"), save_due=True)
    assert keeper.pending is None and keeper.best is None
    assert not (tmp_path / "best.json").exists()


def test_the_rotation_of_global_step_dirs_never_touches_best_step_dirs(tmp_path):
    from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager

    keeper = _keeper(tmp_path)
    _step(keeper, tmp_path, 5, 0.60)                                   # the best, early
    for step in (10, 15, 20):
        _step(keeper, tmp_path, step, 0.50)
    # verl's rotation (max_actor_ckpt_to_keep) removes the tracked global_step_M/actor paths ...
    BaseCheckpointManager.remove_previous_save_local_path(
        None, [os.path.join(ckpt.step_dir(str(tmp_path), s), "actor") for s in (5, 10)]
    )
    # ... and the trainer prunes what it left behind
    removed = ckpt.prune_weightless_step_dirs(str(tmp_path), 20)
    assert sorted(os.path.basename(p) for p in removed) == ["global_step_10", "global_step_5"]
    assert ckpt.saved_steps(str(tmp_path)) == [15, 20]                 # best_step_* is no global_step
    assert _best_dirs(tmp_path) == ["best_step_5"]
    assert _weights(tmp_path / "best_step_5") == b"weights of step 5"  # the weights survive the rotation
    assert json.loads((tmp_path / "best.json").read_text())["step"] == 5


def test_the_copy_uses_hard_links_and_falls_back_to_a_copy(tmp_path, monkeypatch):
    keeper = _keeper(tmp_path)
    _step(keeper, tmp_path, 5, 0.40)
    source = os.stat(os.path.join(ckpt.hf_export_dir(str(tmp_path), 5), "model.safetensors"))
    kept = os.stat(tmp_path / "best_step_5" / "actor" / "huggingface" / "model.safetensors")
    assert kept.st_ino == source.st_ino and kept.st_nlink == 2         # no extra disk
    marker = json.loads((tmp_path / "best_step_5" / ckpt.BEST_DIR_MARKER).read_text())
    assert marker["copied"] == 0 and marker["linked"] >= 4

    def no_links(src, dst):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", no_links)
    _step(keeper, tmp_path, 10, 0.50)
    source = os.stat(os.path.join(ckpt.hf_export_dir(str(tmp_path), 10), "model.safetensors"))
    kept = os.stat(tmp_path / "best_step_10" / "actor" / "huggingface" / "model.safetensors")
    assert kept.st_ino != source.st_ino
    assert _weights(tmp_path / "best_step_10") == b"weights of step 10"
    assert json.loads((tmp_path / "best_step_10" / ckpt.BEST_DIR_MARKER).read_text())["linked"] == 0


def test_a_restart_reads_best_json(tmp_path):
    first = _keeper(tmp_path)
    _step(first, tmp_path, 10, 0.50)
    restarted = _keeper(tmp_path)
    assert restarted.restore()["step"] == 10
    _step(restarted, tmp_path, 15, 0.45)                               # below the restored best
    assert _best_dirs(tmp_path) == ["best_step_10"]
    _step(restarted, tmp_path, 20, 0.55)
    assert _best_dirs(tmp_path) == ["best_step_20"]
    assert json.loads((tmp_path / "best.json").read_text())["f1"] == 0.55


def test_a_restart_ignores_a_best_json_without_its_complete_copy(tmp_path):
    (tmp_path / "best.json").write_text(json.dumps({"step": 10, "f1": 0.9, "se": None,
                                                   "path": str(tmp_path / "best_step_10")}))
    keeper = _keeper(tmp_path)
    assert keeper.restore() is None and keeper.best is None
    _step(keeper, tmp_path, 15, 0.40)                                  # the run keeps a best again
    assert _best_dirs(tmp_path) == ["best_step_15"]


def test_validation_before_save_waits_for_the_save_of_the_same_step(tmp_path):
    keeper = _keeper(tmp_path)
    _save(tmp_path, 5, b"an earlier incarnation's step 5")             # on disk, but not saved by this run
    keeper.observe_validation(5, 0.40, 0.02, save_due=True)
    assert keeper.pending["step"] == 5 and _best_dirs(tmp_path) == []  # not taken from disk
    _save(tmp_path, 5)
    keeper.observe_checkpoint(5)
    assert _best_dirs(tmp_path) == ["best_step_5"] and keeper.pending is None
    assert _weights(tmp_path / "best_step_5") == b"weights of step 5"


def test_save_before_validation_keeps_the_best_at_once(tmp_path):
    keeper = _keeper(tmp_path)
    _save(tmp_path, 5)
    keeper.observe_checkpoint(5)
    assert _best_dirs(tmp_path) == []
    keeper.observe_validation(5, 0.40, 0.02, save_due=True)
    assert _best_dirs(tmp_path) == ["best_step_5"] and keeper.pending is None


def test_only_steps_with_a_validation_and_a_checkpoint_can_become_best(tmp_path):
    messages = []
    keeper = _keeper(tmp_path, messages)
    # TEST_FREQ=5, SAVE_FREQ=10: step 5 is validated but never saved
    keeper.observe_validation(5, 0.90, save_due=False)
    assert keeper.best is None and keeper.pending is None
    assert any("cannot become the best checkpoint" in m for m in messages)
    _step(keeper, tmp_path, 10, 0.50)                                  # .90 did not raise the bar
    assert _best_dirs(tmp_path) == ["best_step_10"]
    # a pending improvement whose save never happened is dropped at the next save
    keeper.observe_validation(15, 0.70, save_due=True)
    _save(tmp_path, 20)
    keeper.observe_checkpoint(20)
    assert keeper.pending is None and _best_dirs(tmp_path) == ["best_step_10"]


def test_an_incomplete_checkpoint_is_not_kept(tmp_path):
    messages = []
    keeper = _keeper(tmp_path, messages)
    keeper.observe_validation(5, 0.40, save_due=True)
    keeper.observe_checkpoint(5)                                       # export failed: no marker
    assert keeper.best is None and _best_dirs(tmp_path) == []
    assert any("has no checkpoint_complete.json" in m for m in messages)


def test_an_error_never_raises_and_keeps_the_previous_best(tmp_path, monkeypatch):
    messages = []
    keeper = _keeper(tmp_path, messages)
    _step(keeper, tmp_path, 5, 0.40)
    before = (tmp_path / "best.json").read_text()

    def broken(src, dst):
        os.makedirs(dst, exist_ok=True)
        raise OSError("disk full")

    monkeypatch.setattr(ckpt, "link_or_copy_tree", broken)
    _step(keeper, tmp_path, 10, 0.50)                                  # must not raise
    assert any("disk full" in m for m in messages)
    assert _best_dirs(tmp_path) == ["best_step_5"]                     # no .partial left behind
    assert (tmp_path / "best.json").read_text() == before
    assert keeper.best["step"] == 5
    # a log function that itself fails is no reason to stop either
    keeper.log = lambda message: (_ for _ in ()).throw(RuntimeError("closed stdout"))
    keeper.observe_validation("not a step", 0.9, save_due=True)
    keeper.observe_checkpoint(15)


def test_the_trainer_hooks_never_raise():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps = 5

    class Exploding:
        metric = ckpt.BEST_METRIC

        def observe_validation(self, *args, **kwargs):
            raise RuntimeError("boom")

        def observe_checkpoint(self, *args, **kwargs):
            raise RuntimeError("boom")

    trainer._best_checkpoint_keeper = Exploding()
    trainer._keep_best_after_validation({"val/question_micro_f1": 0.5}, True)
    trainer._keep_best_after_save()
    trainer._best_checkpoint_keeper = None                             # off: no-ops
    trainer._keep_best_after_validation({"val/question_micro_f1": 0.5}, True)
    trainer._keep_best_after_save()


def test_the_keeper_is_created_only_when_on_and_something_is_saved(tmp_path):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.inference_only = False
    trainer.config = OmegaConf.create({"trainer": {"save_freq": 5, "val_only": False,
                                                   "default_local_dir": str(tmp_path)}})
    assert trainer._create_best_checkpoint_keeper() is None            # attribute missing = off
    trainer.keep_best_checkpoint = True
    assert isinstance(trainer._create_best_checkpoint_keeper(), BestCheckpointKeeper)
    trainer.config.trainer.save_freq = 0
    assert trainer._create_best_checkpoint_keeper() is None
    trainer.config.trainer.save_freq = 5
    trainer.config.trainer.val_only = True
    assert trainer._create_best_checkpoint_keeper() is None
    trainer.config.trainer.val_only = False
    trainer.inference_only = True
    assert trainer._create_best_checkpoint_keeper() is None


def test_config_default_and_the_trainer_reads_the_switch():
    config = OmegaConf.load(os.path.join(os.path.dirname(__file__), "..", "quarl", "config", "rl_config.yaml"))
    assert config.memsp.keep_best_checkpoint is False
    import inspect

    source = inspect.getsource(MemSPRayTrainer)
    assert 'self.keep_best_checkpoint = bool(mcfg.get("keep_best_checkpoint", False))' in source


# ---------------------------------------------------------------- the fit loop itself
class _NullTracking:
    def __init__(self, *args, **kwargs):
        self.logger = {}

    def log(self, data, step, backend=None):
        pass


def _fit_trainer(tmp_path, monkeypatch, *, total_steps, test_freq, save_freq, f1_by_step, keep_last):
    import quarl.memsp.plot_curves as plot_curves
    import verl.trainer.ppo.metric_utils as metric_utils
    import verl.utils.tracking as tracking

    monkeypatch.setattr(tracking, "Tracking", _NullTracking)
    monkeypatch.setattr(metric_utils, "compute_timing_metrics", lambda batch, timing_raw: {})
    monkeypatch.setattr(plot_curves, "plot_curves", lambda *a, **k: None)
    root = tmp_path / "run" / "ckpt"
    root.mkdir(parents=True)
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({
        "trainer": {"project_name": "p", "experiment_name": "e", "logger": ["console"], "val_only": False,
                    "val_before_train": True, "resume_mode": "disable", "default_hdfs_dir": None,
                    "default_local_dir": str(root), "test_freq": test_freq, "total_epochs": 1,
                    "save_freq": save_freq},
        "actor_rollout_ref": {"rollout": {"n": 4}},
        "memsp": {"dashboard_metric_names": False},
    })
    trainer.keep_best_checkpoint = True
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
    trainer.validation_train_monitor_every = 0
    trainer.validation_reference_budget_ratio = 0.0
    trainer.validation_reference_budget_every = 0
    trainer.prefix_budget_ratio = 0.18
    trainer.validation_merged_passes = False
    trainer.validation_fixed_memory_path = None
    trainer._eval_split_dir = "val"
    events = []

    def validate(**kwargs):
        events.append(("val", trainer.global_steps))
        return {"val/question_micro_f1": f1_by_step[trainer.global_steps], "val/question_micro_f1_se": 0.02}

    def save():
        events.append(("save", trainer.global_steps))
        _save(root, trainer.global_steps)
        older = [s for s in ckpt.saved_steps(str(root)) if s < trainer.global_steps]
        for step in older[: max(0, len(older) - (keep_last - 1))]:     # verl's rotation
            import shutil

            shutil.rmtree(ckpt.step_dir(str(root), step))

    trainer._validate_memsp = validate
    trainer._save_checkpoint = save
    trainer._refresh_online_prefixes = lambda: pytest.fail("no prefix refresh in this test")
    trainer._run_multisession_training_step = lambda batch, timing_raw: (object(), {"memsp/x": 1.0})
    trainer._drain_on_demand_prefix_metrics = lambda: {}
    trainer._prompt_length_metrics_for_step = lambda step: {}
    return trainer, root, events


def test_fit_keeps_the_best_checkpoint_after_it_rotated_out(tmp_path, monkeypatch):
    trainer, root, events = _fit_trainer(
        tmp_path, monkeypatch, total_steps=22, test_freq=5, save_freq=5, keep_last=3,
        f1_by_step={0: 0.30, 5: 0.60, 10: 0.50, 15: 0.55, 20: 0.58, 22: 0.40},
    )
    trainer.fit()
    # in the fit loop the validation of a step comes before its save
    assert events.index(("val", 5)) < events.index(("save", 5))
    assert ckpt.saved_steps(str(root)) == [15, 20, 22]                 # the rotation kept the last 3
    assert _best_dirs(root) == ["best_step_5"]                         # step 0 (no checkpoint) never counts
    assert _weights(root / "best_step_5") == b"weights of step 5"
    assert json.loads((root / "best.json").read_text())["step"] == 5


def test_fit_with_test_freq_different_from_save_freq(tmp_path, monkeypatch):
    trainer, root, events = _fit_trainer(
        tmp_path, monkeypatch, total_steps=22, test_freq=5, save_freq=10, keep_last=3,
        f1_by_step={0: 0.30, 5: 0.90, 10: 0.50, 15: 0.95, 20: 0.45, 22: 0.52},
    )
    trainer.fit()
    assert [s for kind, s in events if kind == "save"] == [10, 20, 22]
    # 5 and 15 were validated but never saved: only 10, 20 and the last step (22) qualify
    assert _best_dirs(root) == ["best_step_22"]
    best = json.loads((root / "best.json").read_text())
    assert (best["step"], best["f1"], best["se"]) == (22, 0.52, 0.02)
