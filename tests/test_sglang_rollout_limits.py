import asyncio
from types import SimpleNamespace

import pytest

from quarl.worker.rollout.sglang_rollout import QuarkSGLangRollout


class _FakeEngine:
    def __init__(self):
        self.kwargs = None

    async def async_generate(self, **kwargs):
        self.kwargs = kwargs
        return kwargs


def _run(requested: int, *, response_length: int = 6144, max_model_len: int = 10000,
         prompt_length: int = 100):
    engine = _FakeEngine()
    rollout = SimpleNamespace(
        config=SimpleNamespace(
            response_length=response_length, max_model_len=max_model_len
        ),
        _engine=engine,
    )
    asyncio.run(QuarkSGLangRollout._handle_engine_generate(
        rollout,
        [1] * prompt_length,
        {"max_new_tokens": requested, "n": 99},
    ))
    return engine.kwargs["sampling_params"]


def test_multiturn_generation_honors_smaller_per_role_cap():
    params = _run(1536)
    assert params["max_new_tokens"] == 1536
    assert params["n"] == 1


def test_multiturn_generation_caps_at_response_tensor_length():
    assert _run(9000)["max_new_tokens"] == 6144


def test_multiturn_generation_caps_at_remaining_context():
    assert _run(4096, max_model_len=1000, prompt_length=900)["max_new_tokens"] == 99


def test_multiturn_generation_rejects_exhausted_context():
    with pytest.raises(ValueError, match="no generation capacity remains"):
        _run(4096, max_model_len=100, prompt_length=100)
