"""Streaming bf16 HF export of the FSDP actor (2026-10-15).

quarl/worker/streaming_hf_export.py replaces verl's ``hf_model`` save (whole
fp32 state dict + a bf16 model copy on rank 0's host) for model-only
checkpoints. These tests check, on CPU: the exported directory loads with
``AutoModelForCausalLM.from_pretrained`` and equals the source model cast to
bf16; the keys, index metadata and config.json match ``save_pretrained``;
every key is in the index exactly once; shards respect the size bound; tied
embeddings are stored once. FSDP1 cannot run without an accelerator in torch
2.6, so its unit walk is driven through a wrapper with FSDP1's exact module
naming and a recording ``summon_full_params``; FSDP2 runs for real with gloo
on two CPU processes.
"""

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from quarl.memsp import checkpoint_export as ckpt
from quarl.worker import streaming_hf_export as hx

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- tiny models
def _qwen3(tied=False):
    from transformers import AutoModelForCausalLM, Qwen3Config

    config = Qwen3Config(vocab_size=67, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=tied)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)


def _llama(tied=True):
    from transformers import AutoModelForCausalLM, LlamaConfig

    config = LlamaConfig(vocab_size=61, hidden_size=32, intermediate_size=40, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    torch.manual_seed(1)
    return AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)


def _perturb(model):
    """Random non-init values (norm weights start at exactly 1.0) and fp32 bits that do not fit bf16."""
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 1e-3 + 1e-6)
    return model


class FakeFSDP1(nn.Module):
    """Same module tree and names as torch FSDP1 (``_fsdp_wrapped_module``), full params already."""

    def __init__(self, module):
        super().__init__()
        self._fsdp_wrapped_module = module


def _wrap_like_verl_fsdp1(model):
    """verl's FSDP1 actor: transformer_auto_wrap_policy on the decoder layers + the root unit."""
    layers = model.model.layers
    for i in range(len(layers)):
        layers[i] = FakeFSDP1(layers[i])
    return FakeFSDP1(model)


class RecordingSummon:
    def __init__(self):
        self.calls = []

    @contextlib.contextmanager
    def __call__(self, unit, *, recurse, writeback, rank0_only, offload_to_cpu):
        self.calls.append({"unit": unit, "recurse": recurse, "writeback": writeback,
                           "rank0_only": rank0_only, "offload_to_cpu": offload_to_cpu})
        yield


def _export_fake_fsdp1(model, out_dir, *, max_shard_bytes, rank=0, dtype=torch.bfloat16):
    root = _wrap_like_verl_fsdp1(model)
    summon = RecordingSummon()
    key_filter = hx.KeyFilter(hx.unwrap_fsdp(root))
    stream = hx.fsdp1_tensor_stream(root, rank, key_filter, fsdp_cls=FakeFSDP1, summon=summon)
    summary = hx.export_fsdp_model_streaming(
        root, str(out_dir), dtype=dtype, max_shard_bytes=max_shard_bytes, rank=rank,
        stream=stream, key_filter=key_filter, log=lambda message: None,
    )
    return root, summon, summary


# ---------------------------------------------------------------- helpers
def _weight_files(hf_dir):
    return ckpt.hf_weight_files(str(hf_dir))


def _keys_per_file(hf_dir):
    from safetensors import safe_open

    out = {}
    for name in _weight_files(hf_dir):
        with safe_open(os.path.join(hf_dir, name), framework="pt") as handle:
            out[name] = list(handle.keys())
    return out


def _all_tensors(hf_dir):
    from safetensors.torch import load_file

    tensors = {}
    for name in _weight_files(hf_dir):
        for key, value in load_file(os.path.join(hf_dir, name)).items():
            assert key not in tensors, f"{key} stored twice"
            tensors[key] = value
    return tensors


def _reference_save(model, out_dir, max_shard_size):
    """What verl's hf path + the trainer's bf16 cast produce: save_pretrained of the bf16 model."""
    import copy

    reference = copy.deepcopy(model).to(torch.bfloat16)
    reference.save_pretrained(str(out_dir), max_shard_size=max_shard_size)
    return out_dir


def _assert_loads_and_equals(hf_dir, source):
    from transformers import AutoModelForCausalLM

    loaded, info = AutoModelForCausalLM.from_pretrained(str(hf_dir), torch_dtype="auto", output_loading_info=True)
    assert info["missing_keys"] == [] and info["unexpected_keys"] == []
    assert info["mismatched_keys"] == []
    expected = source.state_dict()
    actual = loaded.state_dict()
    assert set(actual) == set(expected)
    for key, value in expected.items():
        got = actual[key]
        assert got.dtype == torch.bfloat16, key
        assert torch.equal(got, value.detach().to(torch.bfloat16)), key
    if source.config.tie_word_embeddings:
        assert loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()


def _assert_matches_save_pretrained(hf_dir, reference_dir):
    ours, theirs = _all_tensors(hf_dir), _all_tensors(reference_dir)
    assert sorted(ours) == sorted(theirs)
    for key in theirs:
        assert ours[key].dtype == theirs[key].dtype, key
        assert torch.equal(ours[key], theirs[key]), key
    config = json.loads((Path(hf_dir) / "config.json").read_text())
    reference_config = json.loads((Path(reference_dir) / "config.json").read_text())
    assert config["torch_dtype"] == "bfloat16" and config["architectures"] == reference_config["architectures"]
    assert config == reference_config
    ours_index = json.loads((Path(hf_dir) / hx.SAFE_WEIGHTS_INDEX_NAME).read_text())
    theirs_index = json.loads((Path(reference_dir) / hx.SAFE_WEIGHTS_INDEX_NAME).read_text())
    assert ours_index["metadata"] == theirs_index["metadata"]
    assert sorted(ours_index["weight_map"]) == sorted(theirs_index["weight_map"])


def _assert_index_and_shard_bound(hf_dir, max_shard_bytes):
    index = json.loads((Path(hf_dir) / hx.SAFE_WEIGHTS_INDEX_NAME).read_text())
    per_file = _keys_per_file(hf_dir)
    stored = [key for keys in per_file.values() for key in keys]
    assert len(stored) == len(set(stored))                          # every key once
    assert sorted(stored) == sorted(index["weight_map"])            # index covers every key exactly
    for key, name in index["weight_map"].items():
        assert key in per_file[name]
    total = 0
    for name, keys in per_file.items():
        data = ckpt.export_float_dtypes(str(hf_dir), [name])["bytes"]
        total += data
        assert data <= max_shard_bytes or len(keys) == 1, (name, data)
    assert index["metadata"]["total_size"] == total
    count = len(per_file)
    assert sorted(per_file) == [f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)]
    assert not [p for p in os.listdir(hf_dir) if p.endswith(".partial") or ".tmp-" in p]


# ---------------------------------------------------------------- safetensors writer
def test_writer_files_load_with_safetensors_for_every_dtype_and_shape(tmp_path):
    from safetensors.torch import load_file

    tensors = {
        "bf16": torch.randn(3, 5).to(torch.bfloat16),
        "fp32": torch.randn(7),
        "fp16": torch.randn(2, 2, 2).half(),
        "i64": torch.arange(5),
        "flag": torch.tensor([True, False, True]),
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 4),
    }
    path = tmp_path / "x.safetensors"
    written = hx.write_safetensors_file(str(path), list(tensors.items()), {"format": "pt"})
    assert written == sum(t.numel() * t.element_size() for t in tensors.values())
    loaded = load_file(str(path))
    assert sorted(loaded) == sorted(tensors)
    for key, value in tensors.items():
        assert loaded[key].dtype == value.dtype and loaded[key].shape == value.shape
        assert torch.equal(loaded[key], value), key
    assert ckpt.safetensors_header(str(path))["__metadata__"] == {"format": "pt"}


def test_shard_writer_flushes_before_the_shard_overflows_and_indexes_every_key_once(tmp_path):
    writer = hx.SafetensorsShardWriter(str(tmp_path), max_shard_bytes=1000)
    added = {}
    sizes = [100, 300, 400, 250, 2600, 10, 990, 5, 600]       # bytes (fp32 -> /4 elements); 2600 > bound
    for i, size in enumerate(sizes):
        tensor = torch.randn(size // 4) if size % 4 == 0 else torch.randint(0, 9, (size,), dtype=torch.uint8)
        writer.make_room(tensor.numel() * tensor.element_size())
        assert writer.pending_bytes + tensor.numel() * tensor.element_size() <= 1000 or writer.pending_bytes == 0
        writer.add(f"t{i}", tensor)
        added[f"t{i}"] = tensor
    summary = writer.finalize(total_parameters=123)
    assert writer.peak_pending_bytes == 2600                  # the oversized tensor, alone
    assert summary["bytes"] == sum(sizes)
    _assert_index_and_shard_bound(tmp_path, 1000)
    index = json.loads((tmp_path / hx.SAFE_WEIGHTS_INDEX_NAME).read_text())
    assert index["metadata"] == {"total_size": sum(sizes), "total_parameters": 123}
    tensors = _all_tensors(tmp_path)
    assert sorted(tensors) == sorted(added)
    for key, value in added.items():
        assert torch.equal(tensors[key], value)
    with pytest.raises(ValueError):
        hx.SafetensorsShardWriter(str(tmp_path / "again")).add("x", torch.ones(1).to("meta"))


def test_one_shard_is_model_safetensors_without_index_and_stale_shards_are_removed(tmp_path):
    (tmp_path / "model-00001-of-00003.safetensors").write_bytes(b"old")
    (tmp_path / hx.SAFE_WEIGHTS_INDEX_NAME).write_text("{}")
    writer = hx.SafetensorsShardWriter(str(tmp_path))
    writer.add("w", torch.ones(4))
    assert writer.finalize()["files"] == [hx.SAFE_WEIGHTS_NAME]
    assert sorted(os.listdir(tmp_path)) == [hx.SAFE_WEIGHTS_NAME]


# ---------------------------------------------------------------- FSDP1 unit walk (verl's layout)
@pytest.mark.parametrize("build,tied", [(_qwen3, False), (_qwen3, True), (_llama, True), (_llama, False)])
def test_fsdp1_unit_export_equals_save_pretrained_and_loads(tmp_path, build, tied):
    source = _perturb(build(tied=tied))
    import copy

    original = copy.deepcopy(source)
    max_shard = 6000                                           # several shards for a ~30 KB model
    root, summon, summary = _export_fake_fsdp1(source, tmp_path / "export", max_shard_bytes=max_shard)
    assert summary["ok"], summary
    # one summon per unit, root first then the decoder layers, FSDP1's memory-safe arguments
    assert [call["unit"] for call in summon.calls] == [m for m in root.modules() if isinstance(m, FakeFSDP1)]
    assert summon.calls[0]["unit"] is root and len(summon.calls) == 1 + source.config.num_hidden_layers
    assert all(c["recurse"] is False and c["writeback"] is False and c["rank0_only"] is True
               and c["offload_to_cpu"] is False for c in summon.calls)
    assert summary["dtype"] == "bfloat16" and summary["casts"] == summary["tensors"]
    assert ("lm_head.weight" in [k for k, _ in summary["skipped"]]) == tied
    _assert_index_and_shard_bound(tmp_path / "export", max_shard)
    reference = _reference_save(original, tmp_path / "reference", max_shard_size=max_shard)
    _assert_matches_save_pretrained(tmp_path / "export", reference)
    _assert_loads_and_equals(tmp_path / "export", original)


def test_non_zero_ranks_gather_but_write_nothing(tmp_path):
    out = tmp_path / "export"
    out.mkdir()
    _root, summon, summary = _export_fake_fsdp1(_qwen3(), out, max_shard_bytes=6000, rank=1)
    assert len(summon.calls) == 4                              # same collectives as rank 0
    assert summary["tensors"] == 0 and os.listdir(out) == []


def test_a_rank0_write_error_keeps_gathering_and_leaves_no_weights(tmp_path, monkeypatch):
    out = tmp_path / "export"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"model_type": "qwen3"}))   # verl's rank-0 block
    real_write = hx.write_safetensors_file
    calls = {"n": 0}

    def failing_write(path, items, metadata=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("No space left on device")
        return real_write(path, items, metadata)

    monkeypatch.setattr(hx, "write_safetensors_file", failing_write)
    messages = []
    root = _wrap_like_verl_fsdp1(_qwen3())
    summon = RecordingSummon()
    key_filter = hx.KeyFilter(hx.unwrap_fsdp(root))
    summary = hx.export_fsdp_model_streaming(
        root, str(out), max_shard_bytes=6000, rank=0, log=messages.append, key_filter=key_filter,
        stream=hx.fsdp1_tensor_stream(root, 0, key_filter, fsdp_cls=FakeFSDP1, summon=summon),
    )
    assert len(summon.calls) == 4                              # every unit still gathered
    assert summary["ok"] is False and "No space left" in summary["error"]
    assert sorted(os.listdir(out)) == ["config.json"]          # no shard, temporary or index left
    assert not ckpt.hf_export_files_present(str(out))          # -> the trainer writes no marker
    assert messages and "FAILED" in messages[0]


def test_master_dtype_export_when_no_hf_dtype_is_configured(tmp_path):
    import copy

    source = _perturb(_qwen3())
    _root, _summon, summary = _export_fake_fsdp1(copy.deepcopy(source), tmp_path / "export",
                                                 max_shard_bytes=10**9, dtype=None)
    assert summary["ok"] and summary["dtype"] == "float32" and summary["casts"] == 0
    assert json.loads((tmp_path / "export" / "config.json").read_text())["torch_dtype"] == "float32"
    assert summary["files"] == [hx.SAFE_WEIGHTS_NAME]
    # the trainer's bf16 cast still works on such an export (verl-path semantics)
    cast = ckpt.cast_hf_export(str(tmp_path / "export"), "bf16")
    assert cast["skipped"] is False and cast["casts"] == summary["tensors"]
    _assert_loads_and_equals(tmp_path / "export", source)


# ---------------------------------------------------------------- trainer side
def test_trainer_cast_is_a_no_op_on_a_streamed_bf16_export_and_the_marker_is_still_last(tmp_path):
    from omegaconf import OmegaConf

    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    root = tmp_path / "ckpt"
    hf_dir = Path(ckpt.hf_export_dir(str(root), 5))
    _export_fake_fsdp1(_qwen3(), hf_dir, max_shard_bytes=6000)
    before = {name: os.stat(hf_dir / name).st_mtime_ns for name in os.listdir(hf_dir)}
    summary = ckpt.cast_hf_export(str(hf_dir), "bf16")
    assert summary["skipped"] is True and summary["casts"] == 0 and summary["dtype"] == "bfloat16"
    assert {name: os.stat(hf_dir / name).st_mtime_ns for name in os.listdir(hf_dir)} == before
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(root)}})
    trainer.global_steps = 5
    trainer.total_training_steps = 10
    trainer.checkpoint_hf_dtype = "bf16"
    marker = trainer._finalize_hf_checkpoint_export()
    payload = json.loads(Path(marker).read_text())
    assert payload["cast_skipped"] is True and payload["cast_tensors"] == 0 and payload["hf_dtype"] == "bfloat16"
    assert sorted(payload["weight_files"]) == sorted(_weight_files(hf_dir))
    assert ckpt.checkpoint_is_complete(str(root), 5)
    assert {name: os.stat(hf_dir / name).st_mtime_ns for name in os.listdir(hf_dir)} == before


# ---------------------------------------------------------------- selection + worker wiring
def test_streaming_export_applies_to_every_save_with_hf_model(monkeypatch):
    model = _qwen3()
    assert "not FSDP" in hx.streaming_export_skip_reason(["hf_model"], model)
    monkeypatch.setattr(hx, "fsdp_version", lambda module: 1)
    assert hx.streaming_export_skip_reason(["hf_model"], model, env={}) is None
    assert hx.streaming_export_skip_reason(["hf_model", "hf_model"], model, env={}) is None
    for contents in (["model", "hf_model"], ["model", "optimizer", "extra", "hf_model"]):   # full-resume saves
        assert hx.streaming_export_skip_reason(contents, model, env={}) is None
    for contents in (["model", "optimizer", "extra"], [], None):
        assert "no hf_model" in hx.streaming_export_skip_reason(contents, model, env={})
    assert hx.streaming_export_skip_reason(["hf_model"], model, is_lora=True, env={}) == "LoRA actor"
    assert "disabled" in hx.streaming_export_skip_reason(["hf_model"], model, env={hx.ENV_SWITCH: "0"})
    monkeypatch.setattr(type(model), "_checkpoint_conversion_mapping", {"^model": "model.language_model"},
                        raising=False)
    assert "renames" in hx.streaming_export_skip_reason(["hf_model"], model, env={})
    assert hx.resolve_export_dtype("bf16") is torch.bfloat16
    assert hx.resolve_export_dtype("null") is None and hx.resolve_export_dtype(None) is None
    assert hx.max_shard_bytes_from_env({}) == 5 * 10**9
    assert hx.max_shard_bytes_from_env({hx.ENV_MAX_SHARD_GB: "2"}) == 2 * 10**9


class _Manager:
    def __init__(self, contents):
        self.checkpoint_save_contents = contents
        self.saved = []

    def save_checkpoint(self, **kwargs):
        self.saved.append((list(self.checkpoint_save_contents), kwargs))


def test_worker_streams_hf_saves_and_keeps_verl_for_everything_else(tmp_path, monkeypatch):
    import verl.workers.fsdp_workers as verl_workers

    from quarl.worker.fsdp_worker import QuarkActorRolloutRefWorker

    worker = object.__new__(QuarkActorRolloutRefWorker)
    worker._is_actor = True
    worker._is_lora = False
    worker._is_offload_param = False
    worker.actor_module_fsdp = object()
    exports, verl_saves = [], []
    monkeypatch.setattr(hx, "streaming_export_skip_reason",
                        lambda contents, model, is_lora=False, env=None:
                        None if "hf_model" in list(contents) else "no hf_model")
    monkeypatch.setattr(hx, "export_fsdp_model_streaming",
                        lambda model, hf_dir, **kwargs: exports.append((model, hf_dir, kwargs)) or {"ok": True})
    monkeypatch.setattr(verl_workers.ActorRolloutRefWorker, "save_checkpoint",
                        lambda self, *args, **kwargs: verl_saves.append((args, kwargs)))
    monkeypatch.setenv("CHECKPOINT_HF_DTYPE", "bf16")

    worker.checkpoint_manager = _Manager(["hf_model"])
    step_dir = str(tmp_path / "global_step_5" / "actor")
    worker.save_checkpoint(step_dir, None, 5, max_ckpt_to_keep=3)
    # verl saves everything but the weights (rotation, config/tokenizer); the stream writes the weights
    assert worker.checkpoint_manager.saved == [
        ([], {"local_path": step_dir, "hdfs_path": None, "global_step": 5, "max_ckpt_to_keep": 3})
    ]
    assert worker.checkpoint_manager.checkpoint_save_contents == ["hf_model"]       # restored
    assert len(exports) == 1 and exports[0][0] is worker.actor_module_fsdp
    assert exports[0][1] == os.path.join(step_dir, "huggingface")
    assert exports[0][2]["dtype"] is torch.bfloat16 and exports[0][2]["max_shard_bytes"] == 5 * 10**9
    assert verl_saves == []

    monkeypatch.setenv("CHECKPOINT_HF_DTYPE", "null")
    worker.save_checkpoint(step_dir, None, 10, max_ckpt_to_keep=3)
    assert exports[-1][2]["dtype"] is None                                           # fp32 masters

    worker.checkpoint_manager = _Manager(["model", "optimizer", "extra"])
    worker.save_checkpoint(step_dir, None, 15, max_ckpt_to_keep=3)
    assert len(exports) == 2 and len(verl_saves) == 1 and worker.checkpoint_manager.saved == []

    # full-resume save: verl writes the shards (hf_model stripped) and returns before the stream starts
    resume = ["model", "optimizer", "extra", "hf_model"]
    worker.checkpoint_manager = _Manager(list(resume))
    worker.save_checkpoint(step_dir, None, 20, max_ckpt_to_keep=None)
    assert worker.checkpoint_manager.saved == [
        (["model", "optimizer", "extra"], {"local_path": step_dir, "hdfs_path": None, "global_step": 20,
                                           "max_ckpt_to_keep": None})
    ]
    assert worker.checkpoint_manager.checkpoint_save_contents == resume             # restored
    assert len(exports) == 3 and len(verl_saves) == 1


# ---------------------------------------------------------------- real FSDP2 (gloo, 2 CPU ranks)
_FSDP2_SCRIPT = r"""
import json, sys
import torch, torch.distributed as dist
rank, world, work = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
dist.init_process_group("gloo", init_method=f"file://{work}/rendezvous", rank=rank, world_size=world)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import AutoConfig, AutoModelForCausalLM
from quarl.worker import streaming_hf_export as hx
results = {}
for case in json.load(open(f"{work}/cases.json")):
    config = AutoConfig.from_pretrained(case["config_dir"])
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)
    model.load_state_dict(torch.load(case["state"]))
    mesh = init_device_mesh("cpu", (world,))
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    summary = hx.export_fsdp_model_streaming(model, case["out"], dtype=torch.bfloat16,
                                             max_shard_bytes=case["max_shard_bytes"], rank=rank, log=lambda m: None)
    dist.barrier()
    results[case["name"]] = {
        "reason": hx.streaming_export_skip_reason(["hf_model"], model, env={}),
        "version": hx.fsdp_version(model),
        "sharded": type(next(model.parameters())).__name__,
        "summary": {k: summary.get(k) for k in ("ok", "tensors", "parameters", "error", "dtype")},
    }
json.dump(results, open(f"{work}/rank{rank}.json", "w"))
dist.destroy_process_group()
"""


def test_fsdp2_gloo_two_ranks_export_equals_save_pretrained_and_loads(tmp_path):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    max_shard = 6000
    cases, sources = [], {}
    for name, build, tied in (("qwen3_untied", _qwen3, False), ("llama_tied", _llama, True)):
        source = _perturb(build(tied=tied))
        sources[name] = source
        config_dir = tmp_path / f"{name}_config"
        source.config.save_pretrained(str(config_dir))
        state = tmp_path / f"{name}.pt"
        torch.save(source.state_dict(), str(state))
        cases.append({"name": name, "config_dir": str(config_dir), "state": str(state),
                      "out": str(tmp_path / f"{name}_export"), "max_shard_bytes": max_shard})
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    script = tmp_path / "fsdp2_export.py"
    script.write_text(_FSDP2_SCRIPT)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    procs = [subprocess.Popen([sys.executable, str(script), str(rank), "2", str(tmp_path)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for rank in range(2)]
    outputs = [proc.communicate(timeout=900)[0] for proc in procs]
    assert all(proc.returncode == 0 for proc in procs), "\n".join(o[-4000:] for o in outputs)
    ranks = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    for case in cases:
        name = case["name"]
        zero, one = ranks[0][name], ranks[1][name]
        assert zero["version"] == 2 and zero["sharded"] == "DTensor" and zero["reason"] is None
        assert zero["summary"]["ok"] and zero["summary"]["dtype"] == "bfloat16"
        assert one["summary"]["tensors"] == 0                  # only rank 0 writes
        export = Path(case["out"])
        _assert_index_and_shard_bound(export, max_shard)
        reference = _reference_save(sources[name], tmp_path / f"{name}_reference", max_shard_size=max_shard)
        _assert_matches_save_pretrained(export, reference)
        _assert_loads_and_equals(export, sources[name])
