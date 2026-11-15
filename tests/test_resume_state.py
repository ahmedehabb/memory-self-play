"""Resume state of preempted runs (2026-10-27): which step a restart resumes from, and what the pruning keeps."""
import json
import os

from quarl.memsp import checkpoint_export as ckpt


def _save(root, step, *, shards=True, marker=True, hf=True, side=True):
    d = ckpt.step_dir(root, step)
    os.makedirs(os.path.join(d, "actor"), exist_ok=True)
    if shards:
        for kind in ("model", "optim", "extra_state"):
            for rank in range(2):
                open(os.path.join(d, "actor", f"{kind}_world_size_2_rank_{rank}.pt"), "w").close()
    if hf:
        os.makedirs(os.path.join(d, "actor", "huggingface"), exist_ok=True)
        open(os.path.join(d, "actor", "huggingface", "model.safetensors"), "w").close()
    if side:
        for name in ckpt.RESUME_SIDE_FILES:
            open(os.path.join(d, name), "w").close()
    if marker:
        with open(ckpt.marker_path(root, step), "w") as f:
            json.dump({"step": step}, f)


def test_latest_resume_step_skips_a_save_cut_before_its_marker(tmp_path):
    root = str(tmp_path)
    _save(root, 3)
    _save(root, 4, marker=False)  # preempted mid-save
    assert ckpt.latest_resume_step(root) == 3


def test_latest_resume_step_needs_optimizer_and_side_files(tmp_path):
    root = str(tmp_path)
    _save(root, 5, shards=False)  # eval-only HF export
    _save(root, 6, side=False)
    assert ckpt.latest_resume_step(root) is None


def test_prune_keeps_newest_states_and_cadence_exports(tmp_path):
    root = str(tmp_path)
    for s in range(1, 8):
        _save(root, s)
    ckpt.prune_resume_state(root, keep_step=7, keep_last=2, export_every=5)
    assert ckpt.saved_steps(root) == [5, 6, 7]
    assert ckpt.has_resume_state(root, 6) and ckpt.has_resume_state(root, 7)
    assert not ckpt.resume_shard_files(root, 5)  # export only
    assert os.path.isfile(os.path.join(ckpt.hf_export_dir(root, 5), "model.safetensors"))
    assert os.path.isfile(ckpt.marker_path(root, 5))


def test_prune_after_restart_still_rotates_older_saves(tmp_path):
    root = str(tmp_path)
    for s in (9, 10, 11):
        _save(root, s)
    # a restarted trainer saves step 12; verl's in-memory rotation list would be empty here
    _save(root, 12)
    ckpt.prune_resume_state(root, keep_step=12, keep_last=2, export_every=5)
    assert ckpt.saved_steps(root) == [10, 11, 12]
    assert not ckpt.resume_shard_files(root, 10)
    assert ckpt.latest_resume_step(root) == 12
