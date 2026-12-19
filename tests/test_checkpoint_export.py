"""Eval-only checkpoints (2026-10-15).

The trainer saves the exported HF model every SAVE_FREQ steps (recipe: 5, bf16,
last 3 kept, no optimizer state) and marks each finished export with
global_step_N/checkpoint_complete.json. A saved export can be loaded as
ACTOR_PATH by a manual VAL_ONLY evaluation. (Moved from the removed
asynchronous-validation tests, 2026-10-17.)
"""

import inspect
import json
import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from quarl.memsp import checkpoint_export as ckpt
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "examples" / "memsp" / "recipe_multisession.env"
TRAIN_LAUNCHER = ROOT / "examples" / "memsp" / "train_s4_scratch.sh"
REAL_LAUNCHER = ROOT / "scripts" / "launch_real_training.sh"
VERL_ROOT = Path(os.environ.get(
    "SSP_VERL_ROOT",
    os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/staged_verl_20261006_gspo_clip",
))


# ---------------------------------------------------------------- fake exports
def _fake_export(ckpt_root, step, *, sharded=True, missing_shard=False, config=True):
    hf_dir = Path(ckpt.hf_export_dir(str(ckpt_root), step))
    hf_dir.mkdir(parents=True, exist_ok=True)
    if config:
        (hf_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "torch_dtype": "float32"}))
    if sharded:
        shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        (hf_dir / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": 0},
            "weight_map": {"a": shards[0], "b": shards[1]},
        }))
        for name in shards[: 1 if missing_shard else 2]:
            (hf_dir / name).write_bytes(b"x")
    else:
        (hf_dir / "model.safetensors").write_bytes(b"x")
    return hf_dir


# ---------------------------------------------------------------- completeness
def test_marker_makes_a_complete_export_loadable(tmp_path):
    root = tmp_path / "ckpt"
    _fake_export(root, 5)
    assert not ckpt.checkpoint_is_complete(str(root), 5)            # no marker, no tracker yet
    ckpt.write_completion_marker(str(root), 5)
    assert ckpt.checkpoint_is_complete(str(root), 5)
    assert ckpt.complete_steps(str(root)) == [5]
    assert ckpt.read_completion_marker(str(root), 5)["step"] == 5


def test_incomplete_exports_are_never_complete(tmp_path):
    root = tmp_path / "ckpt"
    _fake_export(root, 5, missing_shard=True)
    _fake_export(root, 10, config=False)
    for step in (5, 10):
        assert not ckpt.checkpoint_is_complete(str(root), step)
        with pytest.raises(FileNotFoundError):
            ckpt.write_completion_marker(str(root), step)          # refuses to mark a partial export
    (root / ckpt.LATEST_ITERATION_FILE).write_text("10")
    assert ckpt.complete_steps(str(root), quiet_seconds=0) == []


def test_without_marker_the_tracker_and_a_quiet_period_decide(tmp_path):
    """Snapshots before 2026-10-15 write no marker: verl's latest_checkpointed_iteration.txt
    (written after the whole save) plus no change in the export for quiet_seconds."""
    root = tmp_path / "ckpt"
    hf_dir = _fake_export(root, 5, sharded=False)
    newest = ckpt.newest_mtime(str(hf_dir))
    assert not ckpt.checkpoint_is_complete(str(root), 5, quiet_seconds=60, now=newest + 1000)
    (root / ckpt.LATEST_ITERATION_FILE).write_text("5")
    assert not ckpt.checkpoint_is_complete(str(root), 5, quiet_seconds=60, now=newest + 10)
    assert ckpt.checkpoint_is_complete(str(root), 5, quiet_seconds=60, now=newest + 61)
    (root / ckpt.LATEST_ITERATION_FILE).write_text("4")             # tracker behind the dir
    assert not ckpt.checkpoint_is_complete(str(root), 5, quiet_seconds=60, now=newest + 1000)


def test_rotated_step_dirs_without_weights_are_pruned_and_weights_never_touched(tmp_path):
    root = tmp_path / "ckpt"
    _fake_export(root, 10)
    for step in (5, 15):
        (root / f"global_step_{step}").mkdir(parents=True)
        (root / f"global_step_{step}" / "data.pt").write_bytes(b"x")    # verl rotated actor/ away
    removed = ckpt.prune_weightless_step_dirs(str(root), keep_step=15)
    assert removed == [str(root / "global_step_5")]
    assert (root / "global_step_10" / "actor" / "huggingface" / "config.json").exists()
    assert (root / "global_step_15").exists()                         # the step being saved


def test_cast_hf_export_rewrites_fp32_shards_in_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "torch_dtype": "float32"}))
    save_file({"w": torch.ones(4, 4), "idx": torch.arange(3)}, str(hf_dir / "model-00001-of-00002.safetensors"),
              metadata={"format": "pt"})
    save_file({"v": torch.full((2,), 0.5)}, str(hf_dir / "model-00002-of-00002.safetensors"),
              metadata={"format": "pt"})
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 88},
        "weight_map": {"w": "model-00001-of-00002.safetensors", "idx": "model-00001-of-00002.safetensors",
                       "v": "model-00002-of-00002.safetensors"},
    }))
    summary = ckpt.cast_hf_export(str(hf_dir), "bf16")
    first = load_file(str(hf_dir / "model-00001-of-00002.safetensors"))
    second = load_file(str(hf_dir / "model-00002-of-00002.safetensors"))
    assert first["w"].dtype == torch.bfloat16 and torch.equal(first["w"].float(), torch.ones(4, 4))
    assert first["idx"].dtype == torch.int64                          # non-float tensors untouched
    assert second["v"].dtype == torch.bfloat16
    assert summary["casts"] == 2 and summary["dtype"] == "bfloat16"
    index = json.loads((hf_dir / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 16 * 2 + 3 * 8 + 2 * 2
    assert json.loads((hf_dir / "config.json").read_text())["torch_dtype"] == "bfloat16"
    assert not list(hf_dir.glob("*.tmp-*"))


# ---------------------------------------------------------------- trainer side
def test_checkpoint_save_casts_the_export_and_writes_the_marker_last(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    root = tmp_path / "ckpt"
    hf_dir = Path(ckpt.hf_export_dir(str(root), 5))
    hf_dir.mkdir(parents=True)
    (hf_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    save_file({"w": torch.ones(2, 2)}, str(hf_dir / "model.safetensors"), metadata={"format": "pt"})
    (root / "global_step_0").mkdir()                                  # a weightless leftover dir
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(root)}})
    trainer.global_steps = 5
    trainer.total_training_steps = 5
    trainer.checkpoint_hf_dtype = "bf16"
    marker = trainer._finalize_hf_checkpoint_export()
    payload = json.loads(Path(marker).read_text())
    assert payload["step"] == 5 and payload["hf_dtype"] == "bfloat16" and payload["is_last_step"] is True
    assert load_file(str(hf_dir / "model.safetensors"))["w"].dtype == torch.bfloat16
    assert ckpt.checkpoint_is_complete(str(root), 5)
    assert not (root / "global_step_0").exists()

    # no hf_model in save_contents: nothing exported, no marker, no error
    trainer.global_steps = 10
    assert trainer._finalize_hf_checkpoint_export() is None


def test_checkpoint_save_never_fails_the_step_on_an_export_error(tmp_path, monkeypatch):
    root = tmp_path / "ckpt"
    _fake_export(root, 5, sharded=False)
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(root)}})
    trainer.global_steps = 5
    trainer.checkpoint_hf_dtype = "bf16"
    monkeypatch.setattr(ckpt, "cast_hf_export", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert trainer._finalize_hf_checkpoint_export() is None
    assert not ckpt.checkpoint_is_complete(str(root), 5)


def test_memsp_save_checkpoint_calls_the_export_after_the_state_file():
    source = inspect.getsource(MemSPRayTrainer._save_checkpoint)
    assert source.index("os.replace(temporary_path, path)") < source.index("self._finalize_hf_checkpoint_export()")


# ---------------------------------------------------------------- recipe / launcher contract
def _sourced(script, **extra_env):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **extra_env}
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout


def test_recipe_saves_eval_only_hf_checkpoints_every_5_steps_and_validates_in_loop_every_5():
    out = _sourced(f"set -eu; source '{RECIPE}'; "
                   "echo $SAVE_FREQ $CHECKPOINT_SAVE_CONTENTS $CHECKPOINT_HF_DTYPE $MAX_ACTOR_CKPT_TO_KEEP "
                   "$TEST_FREQ $VALIDATION_MERGED_PASSES")
    assert out.split() == ["5", "[hf_model]", "bf16", "3", "5", "true"]


def test_both_launch_paths_resolve_the_checkpoint_settings_from_the_recipe():
    """launch_real_training.sh and train_s4_scratch.sh both source the recipe before their own
    defaults; the launcher's checkpoint defaults must therefore resolve to the recipe."""
    train = TRAIN_LAUNCHER.read_text()
    real = REAL_LAUNCHER.read_text()
    assert 'source "$CODE_ROOT/examples/memsp/recipe_multisession.env"' in train
    assert 'source "$STAGED_REPO/examples/memsp/recipe_multisession.env"' in real
    assert "memsp.checkpoint_hf_dtype=${CHECKPOINT_HF_DTYPE}" in train
    assert "actor_rollout_ref.actor.checkpoint.save_contents=${CHECKPOINT_SAVE_CONTENTS}" in train
    assert "trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP}" in train
    assert "trainer.save_freq=${SAVE_FREQ}" in train
    # what the launcher's own default lines resolve to after the recipe (both paths source it first)
    defaults = (
        "SAVE_FREQ=${SAVE_FREQ:-10}; CHECKPOINT_SAVE_CONTENTS=${CHECKPOINT_SAVE_CONTENTS:-'[model,optimizer,extra]'}; "
        "CHECKPOINT_HF_DTYPE=${CHECKPOINT_HF_DTYPE:-null}; MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-2}; "
        "echo $SAVE_FREQ $CHECKPOINT_SAVE_CONTENTS $CHECKPOINT_HF_DTYPE $MAX_ACTOR_CKPT_TO_KEEP"
    )
    for line in defaults.split("; ")[:-1]:
        assert line.replace("'", "") in train.replace("'", ""), line
    assert _sourced(f"source '{RECIPE}'; {defaults}").split() == ["5", "[hf_model]", "bf16", "3"]
    # MEMSP_RECIPE=none keeps the legacy behaviour (full resume state)
    legacy = _sourced(f"source '{RECIPE}'; {defaults}", MEMSP_RECIPE="none").split()
    assert legacy == ["10", "[model,optimizer,extra]", "null", "2"]


def test_config_default_keeps_verl_s_export_without_the_recipe():
    config = OmegaConf.load(ROOT / "quarl" / "config" / "rl_config.yaml")
    assert config.memsp.checkpoint_hf_dtype is None


def test_train_launcher_accepts_the_trainer_s_own_hf_exports_only_in_val_only_mode():
    train = TRAIN_LAUNCHER.read_text()
    assert '"${OUTPUT_ROOT:-$REPO/outputs}"/*/ckpt/global_step_*/actor/huggingface' in train
    assert 'FATAL: repository analysis ACTOR_PATH is allowed only with VAL_ONLY=True' in train
    # a checkpoint path has no "Qwen3" in it: the family comes from config.json
    assert "grep -qs '\"model_type\": *\"qwen3\"' \"$ACTOR_PATH/config.json\"" in train
    assert train.count("$ACTOR_IS_QWEN3 == true") == 2
    assert "$ACTOR_PATH == *Qwen3* ]]; then\n        QUARK_SEARCH_CHAT_TEMPLATE" not in train


def test_verl_fork_supports_hf_model_only_saves():
    manager = (VERL_ROOT / "verl" / "utils" / "checkpoint" / "fsdp_checkpoint_manager.py").read_text()
    base = (VERL_ROOT / "verl" / "utils" / "checkpoint" / "checkpoint_manager.py").read_text()
    assert 'return "hf_model" in self.checkpoint_save_contents' in base
    assert "if self.should_save_hf_model:" in manager
    assert "get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)" in manager
    assert 'hf_local_path = os.path.join(local_path, "huggingface")' in manager
    assert "self.processing_class.save_pretrained(hf_config_tokenizer_path)" in manager
    # the model/optimizer asserts only apply when those contents are requested
    assert "if self.should_save_model:\n            assert self.model is not None" in manager
