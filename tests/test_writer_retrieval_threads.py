"""The driver's CPU writer encoder uses several threads (2026-10-11: single-threaded under Ray)."""
from pathlib import Path

import quarl.memsp.stage2_prompts as sp

ROOT = Path(__file__).resolve().parents[1]


def test_threads_are_capped_at_half_the_usable_cpus(monkeypatch):
    import os

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(32)))
    assert sp.writer_retrieval_threads(16) == 16
    assert sp.writer_retrieval_threads(64) == 16
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0})
    assert sp.writer_retrieval_threads(16) == 1


def test_a_cpu_encoder_sets_torch_threads_and_a_gpu_one_does_not(monkeypatch):
    import os

    import torch

    calls = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(n))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(192)))

    class Fake:
        def __init__(self, model_path, device):
            self.model_path, self.device = model_path, device

    monkeypatch.setattr(sp, "WriterMemoryDenseRetriever", Fake)
    monkeypatch.setattr(sp, "_WRITER_DENSE_RETRIEVER", None)
    sp.configure_writer_dense_retrieval("bge", "cpu", 16)
    assert calls == [16]
    monkeypatch.setattr(sp, "_WRITER_DENSE_RETRIEVER", None)
    sp.configure_writer_dense_retrieval("bge", "cuda", 16)
    sp.configure_writer_dense_retrieval("bge", "cpu", 0)  # 0 keeps torch's setting
    assert calls == [16]


def test_default_is_16_threads_in_config_and_launcher():
    yaml = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "writer_retrieval_cpu_threads: 16" in yaml
    launcher = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "WRITER_RETRIEVAL_CPU_THREADS=${WRITER_RETRIEVAL_CPU_THREADS:-16}" in launcher
    assert "memsp.writer_retrieval_cpu_threads=${WRITER_RETRIEVAL_CPU_THREADS}" in launcher
