"""Exported Hugging Face checkpoints (eval-only saves, 2026-10-15).

The trainer saves ``trainer.default_local_dir/global_step_N/actor/huggingface``
(verl's ``hf_model`` save content: ``config.json``, tokenizer files and
``model*.safetensors``). verl exports the FSDP master weights as they are,
i.e. fp32 for the actor (~33 GB for Qwen3-8B); :func:`cast_hf_export`
rewrites the shards in bf16 (~16 GB) shard by shard on the driver. For
``save_contents=[hf_model]`` the actor worker streams the export itself
(quarl/worker/streaming_hf_export.py, bf16 when ``CHECKPOINT_HF_DTYPE=bf16``)
and the cast finds nothing to do (header check only). Then
:func:`write_completion_marker` writes ``global_step_N/checkpoint_complete.json``
AFTER everything a VAL_ONLY evaluation of the export needs is on disk;
:func:`checkpoint_is_complete` treats a step as loadable only when that
marker exists and the files it names are present, so a half-written export
is never used. Checkpoints of a trainer without the marker (older code
snapshots) fall back to verl's ``latest_checkpointed_iteration.txt`` plus a
quiet period on the export directory.

Nothing here imports torch at module level, so the checks also run on the
login shell's Python.
"""

from __future__ import annotations

import json
import os
import re
import struct
import time
from typing import Dict, List, Optional

COMPLETE_MARKER = "checkpoint_complete.json"
LATEST_ITERATION_FILE = "latest_checkpointed_iteration.txt"
STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")


def step_dir(ckpt_root: str, step: int) -> str:
    return os.path.join(ckpt_root, f"global_step_{int(step)}")


def hf_export_dir(ckpt_root: str, step: int) -> str:
    """Where verl's FSDP checkpoint manager puts the ``hf_model`` export."""
    return os.path.join(step_dir(ckpt_root, step), "actor", "huggingface")


def marker_path(ckpt_root: str, step: int) -> str:
    return os.path.join(step_dir(ckpt_root, step), COMPLETE_MARKER)


def hf_weight_files(hf_dir: str) -> List[str]:
    """The safetensors files a complete export must contain ([] = nothing found).

    A sharded export lists its shards in ``model.safetensors.index.json``; a
    single-file export is ``model.safetensors``.
    """
    index = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index, encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map", {})
        except (OSError, ValueError):
            return []
        return sorted(set(str(name) for name in weight_map.values()))
    single = os.path.join(hf_dir, "model.safetensors")
    return ["model.safetensors"] if os.path.isfile(single) else []


def hf_export_files_present(hf_dir: str) -> bool:
    """config.json plus every weight file the index names (the launcher's own check)."""
    if not os.path.isfile(os.path.join(hf_dir, "config.json")):
        return False
    files = hf_weight_files(hf_dir)
    return bool(files) and all(os.path.isfile(os.path.join(hf_dir, name)) for name in files)


def latest_checkpointed_iteration(ckpt_root: str) -> Optional[int]:
    path = os.path.join(ckpt_root, LATEST_ITERATION_FILE)
    try:
        with open(path, encoding="utf-8") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


def newest_mtime(directory: str) -> float:
    newest = 0.0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(root, name)))
            except OSError:
                continue
    return newest


def checkpoint_is_complete(
    ckpt_root: str, step: int, *, quiet_seconds: float = 600.0, now: Optional[float] = None
) -> bool:
    """Is ``global_step_N`` a finished, loadable HF export?

    Complete when the trainer's completion marker exists and the export files
    are present. Without a marker (trainer snapshots before 2026-10-15) the
    export counts as complete when verl's ``latest_checkpointed_iteration.txt``
    has reached the step and nothing in the export changed for
    ``quiet_seconds`` (the fp32 export of an 8B model takes a few minutes).
    """
    hf_dir = hf_export_dir(ckpt_root, step)
    if not os.path.isdir(hf_dir) or not hf_export_files_present(hf_dir):
        return False
    if os.path.isfile(marker_path(ckpt_root, step)):
        return True
    latest = latest_checkpointed_iteration(ckpt_root)
    if latest is None or latest < int(step):
        return False
    current = time.time() if now is None else float(now)
    return current - newest_mtime(hf_dir) >= float(quiet_seconds)


def saved_steps(ckpt_root: str) -> List[int]:
    """Every ``global_step_N`` directory under ``ckpt_root`` (sorted; may be incomplete)."""
    try:
        names = os.listdir(ckpt_root)
    except OSError:
        return []
    steps = []
    for name in names:
        match = STEP_DIR_RE.match(name)
        if match and os.path.isdir(os.path.join(ckpt_root, name)):
            steps.append(int(match.group(1)))
    return sorted(steps)


def complete_steps(ckpt_root: str, **kwargs) -> List[int]:
    return [step for step in saved_steps(ckpt_root) if checkpoint_is_complete(ckpt_root, step, **kwargs)]


def _safetensors_dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


_HF_DTYPE_NAMES = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "float16": "float16",
                   "fp32": "float32", "float32": "float32"}
_SAFETENSORS_FLOAT_CODES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64",
                            "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}


def safetensors_header(path: str) -> Dict[str, object]:
    """The JSON header of a safetensors file (no torch, no tensor data read)."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        if size > 100_000_000:
            raise ValueError(f"implausible safetensors header size {size} in {path}")
        return json.loads(handle.read(size))


def export_float_dtypes(hf_dir: str, files: Optional[List[str]] = None) -> Dict[str, object]:
    """Float dtypes (torch names) and data bytes of the export's weight files, from the headers only."""
    files = hf_weight_files(hf_dir) if files is None else files
    dtypes = set()
    total = 0
    for name in files:
        header = safetensors_header(os.path.join(hf_dir, name))
        for key, info in header.items():
            if key == "__metadata__":
                continue
            code = str(info["dtype"])
            if code in _SAFETENSORS_FLOAT_CODES:
                dtypes.add(_SAFETENSORS_FLOAT_CODES[code])
            total += int(info["data_offsets"][1]) - int(info["data_offsets"][0])
    return {"float_dtypes": dtypes, "bytes": total}


def _write_config_dtype(hf_dir: str, dtype_name: str, *, only_if_different: bool = False) -> None:
    """config.json ``torch_dtype``: the dtype SGLang/transformers assume when none is given."""
    config_path = os.path.join(hf_dir, "config.json")
    if not os.path.isfile(config_path):
        return
    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        if only_if_different and config.get("torch_dtype") == dtype_name:
            return
        config["torch_dtype"] = dtype_name
        tmp = f"{config_path}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
        os.replace(tmp, config_path)
    except (OSError, ValueError):
        pass


def cast_hf_export(hf_dir: str, dtype: str = "bf16") -> Dict[str, object]:
    """Rewrite every safetensors shard of ``hf_dir`` with its float tensors in ``dtype``.

    Shard by shard (a 5 GB fp32 shard needs ~7.5 GB of host RAM while it is
    cast), written to a temporary file and renamed into place, so a crash
    leaves either the old or the new shard. ``model.safetensors.index.json``
    keeps its weight map; ``metadata.total_size`` is recomputed. Non-float
    tensors and tensors already in ``dtype`` are copied as they are.
    Returns a summary (files, bytes, casts).

    A no-op (``skipped: True``) when the safetensors headers show every float
    tensor already in ``dtype`` -- the actor worker's streaming export
    (quarl/worker/streaming_hf_export.py) writes bf16 directly; only a
    disagreeing ``config.json`` ``torch_dtype`` is corrected then.
    """
    target_name = _HF_DTYPE_NAMES[str(dtype)]
    files = hf_weight_files(hf_dir)
    if not files:
        raise FileNotFoundError(f"no safetensors weights under {hf_dir}")
    try:
        present = export_float_dtypes(hf_dir, files)
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        present = None  # unreadable header: let safetensors decide below
    if present is not None and present["float_dtypes"] <= {target_name}:
        _write_config_dtype(hf_dir, target_name, only_if_different=True)
        return {"files": files, "bytes": int(present["bytes"]), "casts": 0, "dtype": target_name,
                "skipped": True}

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    target = getattr(torch, target_name)
    total_bytes = 0
    cast_count = 0
    for name in files:
        path = os.path.join(hf_dir, name)
        tensors = {}
        metadata = None
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if tensor.is_floating_point() and tensor.dtype != target:
                    tensor = tensor.to(target)
                    cast_count += 1
                tensors[key] = tensor.contiguous()
        total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
        tmp = f"{path}.tmp-{os.getpid()}"
        save_file(tensors, tmp, metadata=metadata or {"format": "pt"})
        os.replace(tmp, path)
        del tensors
    index = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload.setdefault("metadata", {})["total_size"] = int(total_bytes)
        tmp = f"{index}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp, index)
    _write_config_dtype(hf_dir, _safetensors_dtype_name(target))
    return {"files": files, "bytes": int(total_bytes), "casts": int(cast_count),
            "dtype": _safetensors_dtype_name(target), "skipped": False}


def write_completion_marker(ckpt_root: str, step: int, extra: Optional[Dict[str, object]] = None) -> str:
    """Write ``global_step_N/checkpoint_complete.json`` atomically (the export is finished and loadable)."""
    hf_dir = hf_export_dir(ckpt_root, step)
    if not hf_export_files_present(hf_dir):
        raise FileNotFoundError(f"incomplete HF export, refusing to mark complete: {hf_dir}")
    files = hf_weight_files(hf_dir)
    payload = {
        "step": int(step),
        "hf_model_dir": hf_dir,
        "weight_files": files,
        "bytes": int(sum(os.path.getsize(os.path.join(hf_dir, name)) for name in files)),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload.update(extra or {})
    path = marker_path(ckpt_root, step)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)
    return path


def read_completion_marker(ckpt_root: str, step: int) -> Optional[Dict[str, object]]:
    try:
        with open(marker_path(ckpt_root, step), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def prune_weightless_step_dirs(ckpt_root: str, keep_step: int) -> List[str]:
    """Remove ``global_step_M`` (M < keep_step) directories verl's rotation emptied of weights.

    verl's checkpoint manager rotates ``global_step_M/actor`` only; the
    trainer's own ``data.pt``/``memsp_state.json``/marker stay behind and
    would look like checkpoints. Only directories WITHOUT an ``actor``
    subdirectory are removed; nothing with weights is ever touched.
    """
    import shutil

    removed = []
    for step in saved_steps(ckpt_root):
        if step >= int(keep_step):
            continue
        directory = step_dir(ckpt_root, step)
        if os.path.isdir(os.path.join(directory, "actor")):
            continue
        shutil.rmtree(directory, ignore_errors=True)
        removed.append(directory)
    return removed


# ---------------------------------------------------------------------------
# Resume state (2026-10-27: H200 holds are preempted every few hours; a run that
# saves only the HF export restarts from step 0 each time)
# ---------------------------------------------------------------------------
RESUME_SHARD_RE = re.compile(r"^(model|optim|extra_state)_world_size_\d+_rank_\d+\.pt$")
RESUME_SIDE_FILES = ("data.pt", "memsp_state.json")


def resume_shard_files(ckpt_root: str, step: int) -> List[str]:
    """verl's FSDP resume shards (model, optimizer, extra state) of ``global_step_N/actor``."""
    actor = os.path.join(step_dir(ckpt_root, step), "actor")
    try:
        names = os.listdir(actor)
    except OSError:
        return []
    return sorted(os.path.join(actor, n) for n in names if RESUME_SHARD_RE.match(n))


def has_resume_state(ckpt_root: str, step: int) -> bool:
    """A step can be resumed from: completion marker, optimizer shards, dataloader and MemSP state.

    The marker is written last by the trainer's save (after verl's shards,
    ``data.pt`` and ``memsp_state.json``), so a save cut by a preemption never
    qualifies.
    """
    shards = [os.path.basename(p) for p in resume_shard_files(ckpt_root, step)]
    return (
        os.path.isfile(marker_path(ckpt_root, step))
        and any(n.startswith("optim_") for n in shards)
        and any(n.startswith("model_") for n in shards)
        and all(os.path.isfile(os.path.join(step_dir(ckpt_root, step), f)) for f in RESUME_SIDE_FILES)
    )


def latest_resume_step(ckpt_root: str) -> Optional[int]:
    """Newest step that :func:`has_resume_state`; None when there is none."""
    for step in reversed(saved_steps(ckpt_root)):
        if has_resume_state(ckpt_root, step):
            return step
    return None


def prune_resume_state(ckpt_root: str, keep_step: int, keep_last: int, export_every: int) -> List[str]:
    """Keep the newest ``keep_last`` resume states; older saves keep only their HF export on the export cadence.

    Replaces verl's rotation for runs that save the full state every step
    (``trainer.max_actor_ckpt_to_keep=null``). verl's rotation would delete
    whole step directories, including the HF exports of the validated steps
    that the locked test evaluates, and after a restart it no longer knows the
    older saves at all. Here, for every saved step M older than the newest
    ``keep_last`` resumable steps (all <= ``keep_step``): a step on the export
    cadence (M % export_every == 0) loses only its resume shards and keeps
    ``actor/huggingface`` + marker; any other step directory is removed. Hard
    links under ``best_step_N`` keep their own copy of the data.
    """
    import shutil

    keep_last = max(1, int(keep_last))
    resumable = [s for s in saved_steps(ckpt_root) if s <= int(keep_step) and has_resume_state(ckpt_root, s)]
    protected = set(resumable[-keep_last:])
    removed: List[str] = []
    for step in saved_steps(ckpt_root):
        if step > int(keep_step) or step in protected:
            continue
        if not resume_shard_files(ckpt_root, step) and step not in resumable:
            continue  # already an export-only step (or not ours to judge)
        if export_every > 0 and step % int(export_every) == 0:
            for path in resume_shard_files(ckpt_root, step):
                os.remove(path)
                removed.append(path)
        else:
            directory = step_dir(ckpt_root, step)
            shutil.rmtree(directory, ignore_errors=True)
            removed.append(directory)
    return removed


# ---------------------------------------------------------------------------
# Best checkpoint (2026-10-17, user: "keep the best checkpoint", no early stopping)
# ---------------------------------------------------------------------------
BEST_METRIC = "val/question_micro_f1"
BEST_JSON = "best.json"
BEST_DIR_MARKER = ".complete"  # written last inside best_step_N (same name as outputs/hourly_monitor/keep_best_ckpt.py)
BEST_DIR_RE = re.compile(r"^best_step_(\d+)$")
# every directory name a keeper ever creates: the kept copy, its in-progress build, a displaced copy
_BEST_OWNED_RE = re.compile(r"^best_step_\d+(\.partial|\.replaced)?$")


def best_step_dir(ckpt_root: str, step: int) -> str:
    return os.path.join(ckpt_root, f"best_step_{int(step)}")


def link_or_copy_tree(src: str, dst: str) -> Dict[str, int]:
    """Recreate ``src`` under ``dst`` with hard links (no extra disk), copying a file whose link fails.

    A hard link shares the inode, so the copy keeps the weights after verl's
    rotation removes ``src`` (``shutil.rmtree`` only unlinks names). Returns
    ``{"linked": n, "copied": m}``.
    """
    import shutil

    counts = {"linked": 0, "copied": 0}
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target, exist_ok=True)
        for name in files:
            source, destination = os.path.join(root, name), os.path.join(target, name)
            try:
                os.link(source, destination)
                counts["linked"] += 1
            except OSError:
                shutil.copy2(source, destination)
                counts["copied"] += 1
    return counts


def read_best_json(ckpt_root: str) -> Optional[Dict[str, object]]:
    try:
        with open(os.path.join(ckpt_root, BEST_JSON), encoding="utf-8") as handle:
            payload = json.load(handle)
        return {**payload, "step": int(payload["step"]), "f1": float(payload["f1"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


class BestCheckpointKeeper:
    """Keeps the checkpoint with the highest in-loop ``val/question_micro_f1`` as ``ckpt/best_step_N``.

    The trainer saves every ``save_freq`` steps and verl keeps only the last
    ``max_actor_ckpt_to_keep`` ``global_step_*`` directories, so a run's best
    checkpoint is deleted once the run declines (ms22 m2 peaked at s25). After
    each in-loop validation at step N > 0 whose F1 is STRICTLY higher than the
    best so far, ``global_step_N`` is recreated as ``best_step_N`` with hard
    links (:func:`link_or_copy_tree`: no extra disk while the original exists;
    the files survive rotation; a copy where a link fails). The copy is built in
    ``best_step_N.partial`` with :data:`BEST_DIR_MARKER` written last and then
    renamed; only then is ``best.json`` (``{step, f1, se, path}``) replaced and
    the previous ``best_step_*`` removed, so a crash at any point leaves the
    previous best or the new one complete. ``global_step_*`` is never touched
    (the rotation and :func:`prune_weightless_step_dirs` match ``global_step_N`` only).

    Ordering. Validation and the save of step N can happen in either order:
    the trainer reports both (:meth:`observe_validation`, :meth:`observe_checkpoint`).
    When the validation finishes first, an improvement waits as ``pending``
    until the save of the same step; when the save came first, the improvement
    is kept at once. Only the trainer's own report of a save counts (a
    ``global_step_N`` left on disk by an earlier incarnation of the run is never
    taken for this one). A step that is validated but not saved
    (``test_freq`` != ``save_freq``) can never become best and does not raise the
    bar either: the best is the best of the steps that have BOTH a validation and
    a complete checkpoint (``checkpoint_complete.json``, i.e. an HF export).

    Restart: :meth:`restore` reads ``best.json`` (written by this class or by the
    login-node stop-gap ``keep_best_ckpt.py``, same format) when its
    ``best_step_N`` is complete. A resume from a step EARLIER than the kept best
    re-saves ``global_step_<best>`` if that directory still exists; the weights
    are written through temporary files and renames and stay intact, files
    rewritten in place (verl's ``data.pt``) would be shared with the kept copy.

    Never raises from :meth:`observe_validation` / :meth:`observe_checkpoint`:
    an error is logged and leaves the previous best as it was.
    """

    def __init__(self, ckpt_root: str, *, log=print, metric: str = BEST_METRIC):
        self.ckpt_root = str(ckpt_root)
        self.metric = metric
        self.log = log
        self.best: Optional[Dict[str, object]] = None
        self.pending: Optional[Dict[str, object]] = None
        self.saved_steps: set = set()

    # ------------------------------------------------------------------ state
    def restore(self) -> Optional[Dict[str, object]]:
        """Adopt ``best.json`` as the best so far (its ``best_step_N`` must be complete)."""
        try:
            payload = read_best_json(self.ckpt_root)
            if payload is None:
                return None
            path = best_step_dir(self.ckpt_root, payload["step"])
            if not os.path.isfile(os.path.join(path, BEST_DIR_MARKER)):
                self._say(f"best.json names step {payload['step']} but {path} is missing or incomplete; ignored")
                return None
            self.best = {"step": payload["step"], "f1": payload["f1"], "se": payload.get("se"), "path": path}
            self._say(f"restored best checkpoint step {payload['step']} (F1 {payload['f1']:.4f}) from best.json")
            return dict(self.best)
        except Exception as error:  # restoring must never stop the run
            self._say(f"reading best.json failed: {error!r}")
            return None

    def improves(self, f1: float) -> bool:
        return self.best is None or float(f1) > float(self.best["f1"])

    # ------------------------------------------------------------- events
    def observe_validation(self, step: int, f1, se=None, *, save_due: bool) -> Optional[str]:
        """An in-loop validation of step ``step`` finished (``save_due``: the step is (to be) saved)."""
        try:
            step = int(step)
            if step <= 0 or f1 is None:
                return None  # step 0 is the untrained model; no checkpoint exists for it
            f1 = float(f1)
            if f1 != f1 or f1 in (float("inf"), float("-inf")):
                return None
            if not self.improves(f1):
                return None
            candidate = {"step": step, "f1": f1, "se": None if se is None else float(se)}
            if step in self.saved_steps:  # the save came first
                return self._promote(candidate)
            if save_due:
                self.pending = candidate
                return None
            return self._say(
                f"step {step} validated F1 {f1:.4f} (best so far "
                f"{'none' if self.best is None else format(float(self.best['f1']), '.4f')}) but saves no "
                f"checkpoint (test_freq != save_freq); it cannot become the best checkpoint"
            )
        except Exception as error:
            return self._say(f"keep-best after the validation of step {step} failed: {error!r}")

    def observe_checkpoint(self, step: int) -> Optional[str]:
        """The trainer saved step ``step`` (``global_step_N`` with its completion marker, if the export succeeded)."""
        try:
            step = int(step)
            self.saved_steps.add(step)
            pending, self.pending = self.pending, None
            if pending is None:
                return None
            if int(pending["step"]) != step:
                if int(pending["step"]) > step:
                    self.pending = pending  # its own save is still to come
                    return None
                return self._say(f"step {pending['step']} was never saved; it cannot become the best checkpoint")
            if not self.improves(float(pending["f1"])):
                return None
            return self._promote(pending)
        except Exception as error:
            return self._say(f"keep-best after the save of step {step} failed: {error!r}")

    # ------------------------------------------------------------ promote
    def _promote(self, candidate: Dict[str, object]) -> Optional[str]:
        import shutil

        step = int(candidate["step"])
        if not os.path.isfile(marker_path(self.ckpt_root, step)):
            return self._say(
                f"step {step} (F1 {float(candidate['f1']):.4f}) is the best so far but "
                f"{step_dir(self.ckpt_root, step)} has no {COMPLETE_MARKER}; cannot keep it"
            )
        source = step_dir(self.ckpt_root, step)
        target = best_step_dir(self.ckpt_root, step)
        partial = target + ".partial"
        try:
            if os.path.lexists(partial):
                shutil.rmtree(partial)
            counts = link_or_copy_tree(source, partial)
            kept_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            record = {"step": step, "f1": float(candidate["f1"]), "se": candidate.get("se"),
                      "source": source, "kept_at": kept_at, **counts}
            with open(os.path.join(partial, BEST_DIR_MARKER), "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=1, sort_keys=True)
            if os.path.lexists(target):  # same step kept before (e.g. a resumed run redid it)
                displaced = target + ".replaced"
                if os.path.lexists(displaced):
                    shutil.rmtree(displaced)
                os.replace(target, displaced)
            os.replace(partial, target)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        previous = self.best
        self.best = {"step": step, "f1": float(candidate["f1"]), "se": candidate.get("se"), "path": target}
        best_json = os.path.join(self.ckpt_root, BEST_JSON)
        tmp = f"{best_json}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({**self.best, "metric": self.metric, "kept_at": kept_at}, handle, indent=1, sort_keys=True)
        os.replace(tmp, best_json)
        removed = []
        for name in os.listdir(self.ckpt_root):  # the previous best (and leftovers of an interrupted keep)
            if _BEST_OWNED_RE.match(name) and name != os.path.basename(target):
                shutil.rmtree(os.path.join(self.ckpt_root, name), ignore_errors=True)
                removed.append(name)
        return self._say(
            f"best checkpoint is now step {step} (F1 {float(candidate['f1']):.4f}"
            + ("" if previous is None else f", was step {previous['step']} F1 {float(previous['f1']):.4f}")
            + f") -> {target} ({counts['linked']} linked, {counts['copied']} copied; removed {removed or 'none'})"
        )

    def _say(self, message: str) -> str:
        try:
            self.log(f"[MemSP] keep-best: {message}")
        except Exception:
            pass
        return message
