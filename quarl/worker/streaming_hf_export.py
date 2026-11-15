"""Streaming Hugging Face export of the FSDP actor (2026-10-15).

Why: the recipe saves an HF checkpoint every 5 steps (``save_contents=[hf_model]``,
eval-only checkpoints) or, with full resume (2026-10-27), every step next to the
model/optimizer/extra shards. verl's ``hf_model``
path (``FSDPCheckpointManager.save_checkpoint``) builds the whole fp32 state
dict in rank 0's host RAM (``get_fsdp_full_state_dict(offload_to_cpu=True,
rank0_only=True)``, ~33 GB for Qwen3-8B), materialises a bf16 model with
``from_config`` + ``to_empty`` (~16 GB more) and calls ``save_pretrained``,
whose safetensors writer copies every shard once more into Python bytes.
The training jobs already peak at ~200-240 GB of their 256 GB Slurm cap, so
a save could OOM-kill the run.

This export instead walks the FSDP units (FSDP1: every wrapped module, i.e.
the root -- embeddings, final norm, lm_head -- and each decoder layer;
FSDP2: every parameter), gathers one unit at a time, casts it to the export
dtype ON THE GPU, copies it to rank 0's host memory and appends it to a
safetensors shard that is written to disk as soon as it is full. Rank 0
holds at most one shard (``max_shard_bytes``, default 5 GB as in
``save_pretrained``) of host RAM; the shard file is written straight from
the tensors' memory (no bytes copy) and fsync'ed, so the page cache does not
accumulate either. All ranks run the same collectives in the same order;
only rank 0 writes. Key names, the index file (``model.safetensors.index.json``
with ``total_size``/``total_parameters`` and a sorted weight map), the
``-0000i-of-0000N`` shard names and ``config.json`` (``torch_dtype``,
``architectures``) match what ``save_pretrained`` writes; tied weights
(``tie_word_embeddings``) are stored once, under the kept name, as
``save_pretrained`` does.

A rank-0 write error never desynchronises the collectives: rank 0 keeps
gathering with the others, removes its partial files and reports the error;
the export then has no weights and the trainer writes no completion marker
(the step has no loadable checkpoint; training continues).
"""

from __future__ import annotations

import copy
import json
import os
import re
import struct
import sys
import time
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import nn

SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
DEFAULT_MAX_SHARD_BYTES = 5 * 10**9  # save_pretrained's default max_shard_size="5GB"
ENV_SWITCH = "QUARL_STREAMING_HF_EXPORT"  # "0"/"false" -> verl's hf_model path
ENV_MAX_SHARD_GB = "QUARL_HF_EXPORT_MAX_SHARD_GB"
ENV_DTYPE = "CHECKPOINT_HF_DTYPE"  # exported by examples/memsp/recipe_multisession.env

_FSDP_PREFIX = "_fsdp_wrapped_module."
_CHECKPOINT_PREFIX = "_checkpoint_wrapped_module."
_FLAT_PARAM = "_flat_param"
_SHARD_RE = re.compile(r"^model-\d{5}-of-\d{5}\.safetensors$")

_SAFETENSORS_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
for _name, _code in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
    if hasattr(torch, _name):
        _SAFETENSORS_DTYPES[getattr(torch, _name)] = _code

_DTYPE_ALIASES = {
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
    "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
    "fp32": torch.float32, "float32": torch.float32, "float": torch.float32,
}


# ------------------------------------------------------------------ selection
def resolve_export_dtype(value) -> Optional[torch.dtype]:
    """``CHECKPOINT_HF_DTYPE`` -> torch dtype; None/null/"" keeps the master dtype (verl's fp32 export)."""
    if value is None or isinstance(value, torch.dtype):
        return value
    text = str(value).strip().lower()
    if text in ("", "none", "null", "as_exported"):
        return None
    if text not in _DTYPE_ALIASES:
        raise ValueError(f"unknown HF export dtype {value!r}")
    return _DTYPE_ALIASES[text]


def max_shard_bytes_from_env(env=None) -> int:
    env = os.environ if env is None else env
    value = env.get(ENV_MAX_SHARD_GB)
    if value in (None, ""):
        return DEFAULT_MAX_SHARD_BYTES
    return max(1, int(float(value) * 10**9))


def fsdp_version(model) -> int:
    """1 for ``FullyShardedDataParallel``, 2 for ``fully_shard`` modules, 0 otherwise."""
    from torch.distributed.fsdp import FullyShardedDataParallel

    if isinstance(model, FullyShardedDataParallel):
        return 1
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:  # torch < 2.6
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except ImportError:
            return 0
    return 2 if isinstance(model, FSDPModule) else 0


def unwrap_fsdp(model) -> nn.Module:
    """The transformers model inside an FSDP1 root (FSDP2 modifies the model in place)."""
    inner = getattr(model, "_fsdp_wrapped_module", None)
    return inner if isinstance(inner, nn.Module) else model


def hf_model_class(model: nn.Module) -> type:
    """The transformers class of ``model``: FSDP2 swaps ``__class__`` for ``FSDP<Name>``."""
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:  # torch < 2.6
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except ImportError:
            return type(model)
    for klass in type(model).__mro__:
        if not issubclass(klass, FSDPModule):
            return klass
    return type(model)


def model_unsupported_reason(model) -> Optional[str]:
    """Why the HF names of ``model``'s parameters may differ from save_pretrained's (None = supported)."""
    from transformers import PreTrainedModel

    if not isinstance(model, PreTrainedModel):
        return f"{type(model).__name__} is not a transformers PreTrainedModel"
    if getattr(model, "peft_config", None):
        return "PEFT/LoRA model"
    if getattr(model, "_checkpoint_conversion_mapping", None):
        return "model renames checkpoint keys (_checkpoint_conversion_mapping)"
    fix = getattr(hf_model_class(model), "_fix_state_dict_keys_on_save", None)
    if fix is not None and fix is not getattr(PreTrainedModel, "_fix_state_dict_keys_on_save", fix):
        return "model overrides _fix_state_dict_keys_on_save"
    if getattr(model, "_tp_size", None) not in (None, 1):
        return "tensor-parallel transformers model"
    return None


def streaming_export_skip_reason(save_contents, model, *, is_lora: bool = False, env=None) -> Optional[str]:
    """None when the streaming export replaces verl's ``hf_model`` save, else why it does not."""
    env = os.environ if env is None else env
    if str(env.get(ENV_SWITCH, "1")).strip().lower() in ("0", "false", "no", "off"):
        return f"disabled by {ENV_SWITCH}"
    contents = sorted({str(item) for item in (save_contents or [])})
    # 2026-10-28: also with model/optimizer/extra next to hf_model (the full-resume saves). verl's hf_model path
    # kept the sharded model and optimizer state dicts alive while it gathered the fp32 masters on rank 0, and
    # an 8B 2-GPU run (m2hR, 470045) was OOM-killed at its 256 GB cap in the step-4 save.
    if "hf_model" not in contents:
        return f"save_contents={contents} (no hf_model)"
    if is_lora:
        return "LoRA actor"
    if model is None or fsdp_version(model) not in (1, 2):
        return "actor is not FSDP-wrapped"
    return model_unsupported_reason(unwrap_fsdp(model))


# ------------------------------------------------------------------ safetensors
def _byte_view(tensor: torch.Tensor):
    """Zero-copy little-endian byte view of a contiguous CPU tensor (for file.write)."""
    flat = tensor.detach().reshape(-1)
    if flat.dtype != torch.uint8:
        flat = flat.view(torch.uint8)
    return flat.numpy()


def write_safetensors_file(path: str, items: Sequence[Tuple[str, torch.Tensor]], metadata=None) -> int:
    """Write ``items`` (key, contiguous CPU tensor) as one safetensors file; returns the data bytes.

    Same format as ``safetensors.torch.save_file`` (8-byte little-endian header
    length, JSON header padded to 8 bytes, tensor data back to back), but the
    data is written from the tensors' own memory instead of an intermediate
    ``bytes`` copy of the whole shard.
    """
    if sys.byteorder != "little":  # pragma: no cover - x86/arm hosts only
        raise RuntimeError("safetensors streaming writer assumes a little-endian host")
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for key, tensor in items:
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"{key}: expected a contiguous CPU tensor")
        if tensor.dtype not in _SAFETENSORS_DTYPES:
            raise ValueError(f"{key}: dtype {tensor.dtype} has no safetensors code")
        nbytes = tensor.numel() * tensor.element_size()
        header[key] = {
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for _key, tensor in items:
            if tensor.numel():
                handle.write(_byte_view(tensor))
        handle.flush()
        os.fsync(handle.fileno())
    return offset


class SafetensorsShardWriter:
    """Accumulates CPU tensors into shards of at most ``max_shard_bytes`` and writes each when full.

    Call :meth:`make_room` with the byte size of the next tensor BEFORE copying
    it to host memory: a full shard is flushed first, so the host never holds
    more than one shard (a single tensor larger than the limit gets a shard of
    its own, as in ``save_pretrained``). Shards are written under temporary
    names and renamed to ``model-0000i-of-0000N.safetensors`` (or
    ``model.safetensors`` when there is one) by :meth:`finalize`, which writes
    the index last.
    """

    def __init__(self, directory: str, max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES, metadata=None):
        self.directory = directory
        self.max_shard_bytes = int(max_shard_bytes)
        self.metadata = dict(metadata or {"format": "pt"})
        self._pending: List[Tuple[str, torch.Tensor]] = []
        self._pending_bytes = 0
        self._shards: List[Tuple[str, List[str], int]] = []
        self._renamed: List[str] = []
        self._keys: set = set()
        self._tag = f"{os.getpid()}-{time.monotonic_ns()}"
        self.total_bytes = 0
        self.peak_pending_bytes = 0
        os.makedirs(directory, exist_ok=True)

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    @property
    def shard_count(self) -> int:
        return len(self._shards)

    def make_room(self, nbytes: int) -> None:
        if self._pending and self._pending_bytes + int(nbytes) > self.max_shard_bytes:
            self.flush()

    def add(self, key: str, tensor: torch.Tensor) -> None:
        if key in self._keys:
            raise ValueError(f"duplicate checkpoint key {key}")
        if tensor.device.type != "cpu":
            raise ValueError(f"{key}: expected a CPU tensor, got {tensor.device}")
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        self.make_room(nbytes)
        self._pending.append((key, tensor))
        self._keys.add(key)
        self._pending_bytes += nbytes
        self.peak_pending_bytes = max(self.peak_pending_bytes, self._pending_bytes)

    def flush(self) -> None:
        if not self._pending:
            return
        path = os.path.join(self.directory, f".streaming-{self._tag}-{len(self._shards) + 1:05d}.safetensors.partial")
        written = write_safetensors_file(path, self._pending, self.metadata)
        self._shards.append((path, [key for key, _ in self._pending], written))
        self.total_bytes += written
        self._pending = []
        self._pending_bytes = 0

    def finalize(self, total_parameters: Optional[int] = None) -> Dict[str, object]:
        self.flush()
        if not self._shards:
            raise ValueError("nothing was exported")
        count = len(self._shards)
        names = (
            [SAFE_WEIGHTS_NAME]
            if count == 1
            else [f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]
        )
        # like save_pretrained: drop weight files of an earlier export that this one does not replace
        for name in os.listdir(self.directory):
            stale = name == SAFE_WEIGHTS_INDEX_NAME or name == SAFE_WEIGHTS_NAME or _SHARD_RE.match(name)
            if stale and name not in names:
                os.remove(os.path.join(self.directory, name))
        weight_map: Dict[str, str] = {}
        for (temporary, keys, _size), name in zip(self._shards, names):
            os.replace(temporary, os.path.join(self.directory, name))
            self._renamed.append(os.path.join(self.directory, name))
            weight_map.update({key: name for key in keys})
        if count > 1:  # the index goes last: without it the shards are not an export
            metadata: Dict[str, int] = {"total_size": int(self.total_bytes)}
            if total_parameters is not None:
                metadata["total_parameters"] = int(total_parameters)
            index = {"metadata": metadata, "weight_map": weight_map}
            path = os.path.join(self.directory, SAFE_WEIGHTS_INDEX_NAME)
            temporary = f"{path}.tmp-{self._tag}"
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, path)
        self._shards = []
        return {
            "files": names,
            "weight_map": weight_map,
            "bytes": int(self.total_bytes),
            "peak_pending_bytes": int(self.peak_pending_bytes),
        }

    def abort(self) -> None:
        """Remove every shard of this export (a failed export leaves no weights behind)."""
        self._pending = []
        self._pending_bytes = 0
        for path in [temporary for temporary, _keys, _size in self._shards] + self._renamed:
            try:
                os.remove(path)
            except OSError:
                pass
        self._shards = []
        self._renamed = []
        for name in os.listdir(self.directory):
            if name.startswith(f".streaming-{self._tag}-") or name.endswith(f".tmp-{self._tag}"):
                try:
                    os.remove(os.path.join(self.directory, name))
                except OSError:
                    pass


# ------------------------------------------------------------------ tensor walk
def clean_tensor_name(name: str) -> str:
    """Remove FSDP1 / activation-checkpoint wrapper prefixes (torch's own clean_tensor_name)."""
    name = name.replace(_FSDP_PREFIX, "").replace(_CHECKPOINT_PREFIX, "")
    if name.endswith("_fsdp_wrapped_module"):
        name = name[: -len("_fsdp_wrapped_module")].rstrip(".")
    return name


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix and name else (prefix or name)


def iter_module_tensors(
    module: nn.Module, prefix: str = "", stop: Optional[Callable[[nn.Module], bool]] = None
) -> Iterator[Tuple[str, torch.Tensor, bool]]:
    """(name, tensor, is_parameter) in ``state_dict`` order: a module's parameters, its
    persistent buffers, then its children; children for which ``stop`` is true are skipped
    (nested FSDP1 units are exported on their own)."""
    for name, param in module._parameters.items():
        if param is not None:
            yield _join(prefix, name), param, True
    non_persistent = getattr(module, "_non_persistent_buffers_set", set())
    for name, buf in module._buffers.items():
        if buf is not None and name not in non_persistent:
            yield _join(prefix, name), buf, False
    for name, child in module._modules.items():
        if child is None or (stop is not None and stop(child)):
            continue
        yield from iter_module_tensors(child, _join(prefix, name), stop)


class KeyFilter:
    """Which (key, tensor) pairs save_pretrained would write.

    Drops repeated tensors (tied parameters appear once, under the first name
    in module order: ``model.embed_tokens.weight`` for Qwen/LLaMA), keys in
    ``_keys_to_ignore_on_save`` and -- when the config ties the word
    embeddings -- the declared tied keys (``lm_head.weight``), which
    ``save_pretrained`` deletes as aliases and ``from_pretrained`` re-ties.
    Identity dedup is scoped (:meth:`new_scope`) because FSDP1 creates fresh
    parameter views for every unit it unshards.
    """

    def __init__(self, model: nn.Module):
        self.ignore = set(getattr(model, "_keys_to_ignore_on_save", None) or [])
        config = getattr(model, "config", None)
        text_config = config
        if config is not None and hasattr(config, "get_text_config"):
            try:
                text_config = config.get_text_config(decoder=True)
            except TypeError:
                text_config = config.get_text_config()
        tied = bool(getattr(text_config, "tie_word_embeddings", False)) if text_config is not None else False
        patterns: List[str] = []
        if tied:
            try:
                from transformers.modeling_utils import _get_tied_weight_keys

                patterns = list(_get_tied_weight_keys(model))
            except ImportError:
                patterns = list(getattr(model, "_tied_weights_keys", None) or [])
        self.tied_patterns = [clean_tensor_name(pattern) for pattern in patterns]
        self._seen: Dict[int, str] = {}
        self.skipped: List[Tuple[str, str]] = []
        # found while walking a gathered unit; reported after the walk (raising inside the
        # gather would leave the other ranks waiting in the next collective)
        self.problems: List[str] = []

    def new_scope(self) -> None:
        self._seen = {}

    def accept(self, key: str, tensor: torch.Tensor) -> bool:
        identity = id(tensor)
        if identity in self._seen:
            self.skipped.append((key, f"alias of {self._seen[identity]}"))
            return False
        self._seen[identity] = key
        if key in self.ignore:
            self.skipped.append((key, "_keys_to_ignore_on_save"))
            return False
        if any(re.search(pattern, key) for pattern in self.tied_patterns):
            self.skipped.append((key, "tied to the input embeddings"))
            return False
        return True


TensorStream = Iterator[Tuple[str, Optional[torch.Tensor], bool]]


def fsdp1_tensor_stream(root: nn.Module, rank: int, key_filter: KeyFilter, *, fsdp_cls=None, summon=None) -> TensorStream:
    """FSDP1: unshard one FSDP unit at a time (root first, then nested units in module order).

    ``summon_full_params(unit, recurse=False, writeback=False, rank0_only=True)``
    all-gathers that unit's full-precision flat parameter on every rank; ranks
    other than 0 free it immediately, rank 0 sees the original parameters as
    views on its GPU and yields them under their cleaned FQNs. Nested units are
    skipped while walking a unit (they are their own step). ``fsdp_cls`` /
    ``summon`` are injectable for CPU tests (FSDP1 needs an accelerator).
    """
    if fsdp_cls is None or summon is None:
        from torch.distributed.fsdp import FullyShardedDataParallel

        fsdp_cls = fsdp_cls or FullyShardedDataParallel
        summon = summon or FullyShardedDataParallel.summon_full_params
    units = [(clean_tensor_name(name), module) for name, module in root.named_modules() if isinstance(module, fsdp_cls)]
    is_unit = lambda module: isinstance(module, fsdp_cls)  # noqa: E731
    for prefix, unit in units:
        with summon(unit, recurse=False, writeback=False, rank0_only=True, offload_to_cpu=False):
            if rank != 0:
                continue
            key_filter.new_scope()
            inner = getattr(unit, "_fsdp_wrapped_module", unit)
            for name, tensor, is_param in iter_module_tensors(inner, "", stop=is_unit):
                key = clean_tensor_name(_join(prefix, name))
                if key.endswith(_FLAT_PARAM):
                    key_filter.problems.append(f"{key}: FSDP flat parameter still registered inside summon_full_params")
                    continue
                if key_filter.accept(key, tensor):
                    yield key, tensor, is_param


def fsdp2_tensor_stream(root: nn.Module, rank: int, key_filter: KeyFilter, dtype: Optional[torch.dtype]) -> TensorStream:
    """FSDP2: every rank walks the same parameters in the same order; each sharded
    parameter is cast on its local shard and gathered with ``full_tensor()``."""
    from torch.distributed.tensor import DTensor

    for key, tensor, is_param in iter_module_tensors(root):
        key = clean_tensor_name(key)
        if not key_filter.accept(key, tensor):  # name/identity only: identical on every rank
            continue
        if isinstance(tensor, DTensor):
            local = tensor.detach()
            if dtype is not None and local.is_floating_point() and local.dtype != dtype:
                local = local.to(dtype)
            mesh_device = getattr(local.device_mesh, "device_type", "cpu")
            if local.to_local().device.type == "cpu" and mesh_device != "cpu":
                local = local.to(mesh_device)  # CPU-offloaded shards: NCCL gathers device tensors
            full = local.full_tensor()
            yield key, (full if rank == 0 else None), is_param
            del full, local
        else:
            yield key, (tensor if rank == 0 else None), is_param


# ------------------------------------------------------------------ export
def _host_copy(tensor: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Contiguous CPU copy that never aliases ``source`` (FSDP frees unsharded storage on exit)."""
    if tensor.device.type != "cpu":
        return tensor.contiguous().to("cpu")
    if tensor.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


def stream_to_writer(stream: Iterable[Tuple[str, Optional[torch.Tensor], bool]], writer: Optional[SafetensorsShardWriter],
                     dtype: Optional[torch.dtype]) -> Dict[str, object]:
    """Drive ``stream`` to the end on every rank; rank 0 (``writer`` not None) casts and writes.

    A write error stops writing but not the stream: the other ranks are in the
    same collectives, so rank 0 must keep gathering until the end.
    """
    error: Optional[BaseException] = None
    tensors = parameters = casts = 0
    float_dtype: Optional[torch.dtype] = None
    for key, tensor, is_param in stream:
        if writer is None or tensor is None or error is not None:
            continue
        try:
            out = tensor.detach()
            if out.is_floating_point():
                if dtype is not None and out.dtype != dtype:
                    out = out.to(dtype)  # on the tensor's device: the GPU casts before the host copy
                    casts += 1
                float_dtype = float_dtype or out.dtype
            writer.make_room(out.numel() * out.element_size())
            writer.add(key, _host_copy(out, tensor))
            tensors += 1
            if is_param:
                parameters += out.numel()
            del out
        except Exception as exc:  # noqa: BLE001 - reported by the caller, never raised mid-collective
            error = exc
    return {"error": error, "tensors": tensors, "parameters": parameters, "casts": casts, "float_dtype": float_dtype}


def write_hf_config_files(model: nn.Module, hf_dir: str, dtype: Optional[torch.dtype]) -> None:
    """config.json as save_pretrained writes it (torch_dtype of the saved weights, architectures
    = the model class); generation_config.json from the model when none was saved yet (verl's
    rank-0 block already copies the base model's generation config when it has one)."""
    hf_class = hf_model_class(model)
    config = copy.deepcopy(model.config)
    if dtype is not None:
        config.torch_dtype = dtype
    config.architectures = [hf_class.__name__]
    path = os.path.join(hf_dir, "config.json")
    temporary = f"{path}.tmp-{os.getpid()}"
    config.to_json_file(temporary, use_diff=True)
    os.replace(temporary, path)
    can_generate = getattr(hf_class, "can_generate", None)
    if callable(can_generate) and can_generate() and not os.path.isfile(os.path.join(hf_dir, "generation_config.json")):
        from transformers import GenerationConfig

        generation_config = getattr(model, "generation_config", None) or GenerationConfig.from_model_config(config)
        generation_config.save_pretrained(hf_dir)


def export_fsdp_model_streaming(
    model: nn.Module,
    hf_dir: str,
    *,
    dtype: Optional[torch.dtype] = torch.bfloat16,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    rank: Optional[int] = None,
    stream: Optional[TensorStream] = None,
    key_filter: Optional[KeyFilter] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, object]:
    """Export ``model`` (FSDP1 or FSDP2 root) to ``hf_dir`` unit by unit; collective on all ranks.

    Returns a summary on every rank (``ok`` is meaningful on rank 0). Never
    raises for a rank-0 write problem; collective failures propagate.
    ``stream``/``key_filter`` let tests substitute the FSDP gather.
    """
    import torch.distributed as dist

    if rank is None:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    started = time.time()
    unwrapped = unwrap_fsdp(model)
    key_filter = key_filter or KeyFilter(unwrapped)
    if stream is None:
        version = fsdp_version(model)
        if version == 1:
            stream = fsdp1_tensor_stream(model, rank, key_filter)
        elif version == 2:
            stream = fsdp2_tensor_stream(model, rank, key_filter, dtype)
        else:
            raise ValueError(f"{type(model).__name__} is not an FSDP module")
    writer = None
    setup_error: Optional[BaseException] = None
    if rank == 0:
        try:
            writer = SafetensorsShardWriter(hf_dir, max_shard_bytes)
        except Exception as exc:  # noqa: BLE001 - keep the collectives in step
            setup_error = exc
    result = stream_to_writer(stream, writer, dtype)
    summary: Dict[str, object] = {
        "ok": False, "hf_dir": hf_dir, "rank": rank, "tensors": result["tensors"],
        "parameters": result["parameters"], "casts": result["casts"],
        "dtype": str(result["float_dtype"] or dtype).replace("torch.", ""),
        "skipped": list(key_filter.skipped),
    }
    if rank != 0:
        summary["seconds"] = round(time.time() - started, 1)
        return summary
    error = setup_error or result["error"]
    if error is None and key_filter.problems:
        error = RuntimeError("; ".join(key_filter.problems[:5]))
    try:
        if error is None:
            if writer is None:
                raise RuntimeError("no shard writer on rank 0")
            # config first, weights renamed into place last (index last of all): an
            # interrupted export never looks complete to checkpoint_export.hf_export_files_present
            write_hf_config_files(unwrapped, hf_dir, result["float_dtype"] or dtype)
            files = writer.finalize(total_parameters=result["parameters"])
            summary.update(ok=True, files=files["files"], bytes=files["bytes"],
                           shards=len(files["files"]), peak_host_shard_bytes=files["peak_pending_bytes"])
    except Exception as exc:  # noqa: BLE001
        error = exc
    if error is not None:
        if writer is not None:
            writer.abort()
        summary["error"] = f"{type(error).__name__}: {error}"
        log(f"[streaming_hf_export] FAILED, no weights left in {hf_dir}: {summary['error']}")
    summary["seconds"] = round(time.time() - started, 1)
    if summary["ok"]:
        log(
            f"[streaming_hf_export] {summary['tensors']} tensors ({summary['parameters']} parameters, "
            f"{summary['dtype']}) -> {summary['shards']} shard(s), {summary['bytes'] / 1e9:.2f} GB in "
            f"{summary['seconds']} s; peak host shard {summary['peak_host_shard_bytes'] / 1e9:.2f} GB; {hf_dir}"
        )
    return summary
