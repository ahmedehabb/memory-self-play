"""2026-10-08: the memory server must not hold training-run memory.

ms10 g was OOM-killed (256 GB step limit) with the memory server at 65 GB RSS
and zero live stores: embeddings were cached as Python float lists and freed
memory stayed in the allocator.
"""
import random

import numpy as np

import quarl.tool.memory_server as ms


def python_cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def test_cosine_matches_the_old_pure_python_scores():
    rng = random.Random(0)
    for _ in range(50):
        a = [rng.uniform(-1, 1) for _ in range(384)]
        b = [rng.uniform(-1, 1) for _ in range(384)]
        b32 = np.asarray(b, dtype=np.float32)
        assert abs(ms._cosine(a, b) - python_cosine(a, b)) < 1e-12
        assert abs(ms._cosine(a, b32) - python_cosine(a, b32.tolist())) < 1e-12
    assert ms._cosine([0.0] * 4, [1.0] * 4) == 0.0


def test_cache_chunks_are_compact_float32_arrays():
    chunks = ms._as_float32_chunks([[0.1] * 384, [0.2] * 384])
    assert all(isinstance(c, np.ndarray) and c.dtype == np.float32 for c in chunks)
    assert chunks[0].nbytes == 384 * 4


def test_reset_still_reports_the_removed_store_and_trims_when_idle(monkeypatch):
    calls = []
    monkeypatch.setattr(ms, "_release_freed_memory", lambda: calls.append(1))
    ms._stores.clear()
    store = ms.EpisodeStore(budget_tokens=100)
    ms._stores["episode-a"] = store
    out = ms.reset(ms.ResetRequest(episode_id="episode-a"))
    assert out == {"ok": True, "cleared": 1, "removed_store_id": store.store_id}
    assert calls == [1]                    # server idle -> memory handed back
    out = ms.reset(ms.ResetRequest(episode_id="episode-a"))
    assert out["cleared"] == 0 and out["removed_store_id"] is None
    assert calls == [1]                    # nothing freed -> no trim
    ms._stores.clear()
