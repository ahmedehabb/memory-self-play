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


# ---- 2026-10-12: a row's own temperature wins over the call's (one writer pass for
# ---- validation and training streams)

def _sampling_seen(row_sampling, call_kwargs, do_sample=True):
    from verl.workers.rollout.schemas import AsyncRolloutRequestStateEnum

    seen = {}

    async def engine_call(_req, sampling_params, image_data=None):
        seen.update(sampling_params)
        return {"text": "done", "meta_info": {"finish_reason": {"type": "stop"}}}

    async def pending(_req):
        return None

    rollout = object.__new__(QuarkSGLangRollout)
    rollout._tp_rank = 0
    rollout.sampling_params = {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 4096}
    rollout.config = SimpleNamespace(
        response_length=4096, max_model_len=32768,
        multi_turn=SimpleNamespace(max_assistant_turns=2, max_user_turns=1),
    )
    rollout._function_call_parser, rollout.interaction_map, rollout._tool_map = None, {}, {}
    rollout.processing_class = None
    rollout._handle_pending_state, rollout._handle_engine_call = pending, engine_call
    request = SimpleNamespace(
        state=AsyncRolloutRequestStateEnum.PENDING, tools_kwargs={}, interaction_kwargs={},
        multi_modal_data=None, writer_env=None, row_sampling=row_sampling, messages=[],
        get_generation_prompt_ids=lambda _processing_class: [1, 2, 3],
        add_assistant_message=lambda _processing_class, _content: None,
        finalize=lambda *_args, **_kwargs: None,
    )
    asyncio.run(rollout._async_rollout_a_request(request, do_sample=do_sample, **call_kwargs))
    return seen


def test_a_row_without_its_own_temperature_uses_the_calls():
    seen = _sampling_seen(None, {"temperature": 0.8, "max_new_tokens": 12288})
    assert seen["temperature"] == 0.8 and seen["max_new_tokens"] == 12288


def test_a_rows_own_temperature_wins_over_the_calls():
    seen = _sampling_seen({"temperature": 0.6}, {"temperature": 0.8, "max_new_tokens": 12288})
    assert seen["temperature"] == 0.6 and seen["max_new_tokens"] == 12288 and seen["top_p"] == 0.95


def test_a_greedy_row_in_a_sampled_call_is_greedy_and_keeps_the_calls_token_cap():
    seen = _sampling_seen({"temperature": 0.0}, {"temperature": 0.8, "max_new_tokens": 12288})
    assert seen["temperature"] == 0 and seen["top_k"] == -1 and seen["repetition_penalty"] == 1.1
    assert seen["max_new_tokens"] == 12288
