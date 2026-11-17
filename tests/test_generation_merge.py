"""Merged proposer/writer generation (2026-11-17): barrier merger, request merge and result split."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verl.protocol import DataProto  # noqa: E402

from quarl.memsp.generation_merge import GenerationMerger, run_merged  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    merge_generation_requests,
    split_generation_results,
)


def test_single_step_and_multi_step_pipelines_share_calls_and_get_their_own_results():
    calls = []

    def dispatch(requests):
        calls.append(list(requests))
        time.sleep(0.01)
        return [f"out:{request}" for request in requests]

    merger = GenerationMerger(dispatch, pipelines=2)
    proposer = lambda: [merger.submit(f"p{i}") for i in range(2)]   # noqa: E731  two calls, then done
    writer = lambda: [merger.submit(f"w{i}") for i in range(5)]     # noqa: E731  a five-round chain
    got_p, got_w = run_merged(merger, [proposer, writer])
    assert got_p == ["out:p0", "out:p1"] and got_w == [f"out:w{i}" for i in range(5)]
    # the first two rounds are merged, the writer's remaining rounds go out alone
    assert sorted(map(sorted, calls[:2])) == [["p0", "w0"], ["p1", "w1"]]
    assert calls[2:] == [["w2"], ["w3"], ["w4"]]
    assert merger.calls == 5 and merger.merged_calls == 2 and merger.requests == 7


def test_a_round_never_starts_before_the_previous_round_returned():
    order = []

    def dispatch(requests):
        order.append(("start", tuple(sorted(requests))))
        time.sleep(0.02)
        order.append(("end", tuple(sorted(requests))))
        return list(requests)

    merger = GenerationMerger(dispatch, pipelines=2)

    def chain(tag, n):
        def run():
            for i in range(n):
                merger.submit(f"{tag}{i}")
        return run

    run_merged(merger, [chain("a", 3), chain("b", 3)])
    assert [kind for kind, _ in order] == ["start", "end"] * 3   # one engine call at a time


def test_a_failing_pipeline_releases_the_other_and_its_error_is_raised():
    merger = GenerationMerger(lambda requests: list(requests), pipelines=2)

    def bad():
        merger.submit("x")
        raise ValueError("gate crashed")

    def good():
        for i in range(50):
            merger.submit(i)

    started = time.time()
    with pytest.raises(ValueError, match="gate crashed"):
        run_merged(merger, [bad, good])
    assert time.time() - started < 5
    assert threading.active_count() < 20


def test_a_dispatch_error_reaches_every_caller_of_that_call():
    def dispatch(requests):
        raise RuntimeError("engine down")

    merger = GenerationMerger(dispatch, pipelines=2)
    with pytest.raises(RuntimeError, match="engine down"):
        run_merged(merger, [lambda: merger.submit("a"), lambda: merger.submit("b")])


def _request(n, phase, temperature, cap, extra=None, do_sample=True):
    columns = {"raw_prompt": np.array([[{"role": "user", "content": f"{phase}{i}"}] for i in range(n)], dtype=object)}
    columns.update(extra or {})
    return DataProto(
        batch=TensorDict({"input_ids": torch.full((n, 6), 7), "attention_mask": torch.ones((n, 6), dtype=torch.long),
                          "position_ids": torch.arange(6).repeat(n, 1)}, batch_size=[n]),
        non_tensor_batch=columns,
        meta_info={"global_steps": 3, "phase": phase, "do_sample": do_sample, "temperature": temperature,
                   "max_new_tokens": cap},
    )


def test_merged_request_keeps_each_rows_own_temperature_and_token_cap():
    env = np.empty(2, dtype=object)
    env[:] = ['{"retries": 1}', '{"retries": 1}']
    writer = _request(2, "writer_multisession_a3", 0.8, 12288, {"writer_env": env})
    preset = np.empty(3, dtype=object)
    preset[:] = [None, json.dumps({"temperature": 0.0}), None]
    gate = _request(3, "gate_correctness", 0.6, 4096, {"row_sampling": preset})
    greedy = _request(1, "gate_uniqueness", 0.0, 4096, do_sample=False)
    merged = merge_generation_requests([writer, gate, greedy])
    assert len(merged.batch) == 6 and merged.meta_info["phase"].startswith("merged:writer_multisession_a3+gate")
    assert merged.meta_info["max_new_tokens"] == 12288 and merged.meta_info["global_steps"] == 3
    rows = [json.loads(value) for value in merged.non_tensor_batch["row_sampling"]]
    assert rows[0] == rows[1] == {"temperature": 0.8, "max_new_tokens": 12288}
    assert rows[2] == rows[4] == {"temperature": 0.6, "max_new_tokens": 4096}
    assert rows[3] == {"temperature": 0.0, "max_new_tokens": 4096}       # a row's own value is kept
    assert rows[5] == {"temperature": 0.0, "max_new_tokens": 4096}       # a greedy call stays greedy
    assert list(merged.non_tensor_batch["writer_env"]) == ['{"retries": 1}', '{"retries": 1}', None, None, None, None]
    assert merged.non_tensor_batch["raw_prompt"][4][0]["content"] == "gate_correctness2"


def test_a_request_without_a_token_cap_keeps_the_rollouts_own_limit():
    solver = _request(4, "solver", 0.7, None)
    gate = _request(4, "gate_correctness", 0.6, 4096)
    merged = merge_generation_requests([solver, gate])
    assert merged.meta_info["max_new_tokens"] is None
    rows = [json.loads(value) for value in merged.non_tensor_batch["row_sampling"]]
    assert rows[0] == {"temperature": 0.7} and rows[4] == {"temperature": 0.6, "max_new_tokens": 4096}


def test_requests_that_cannot_share_a_call_are_not_merged():
    a = _request(2, "writer", 0.8, 100)
    wide = _request(2, "gate", 0.6, 100)
    wide.batch = TensorDict({key: torch.cat([value, value], dim=1) for key, value in wide.batch.items()},
                            batch_size=[2])
    assert merge_generation_requests([a, wide]) is None
    validation = _request(2, "val", 0.6, 100)
    validation.meta_info["validate"] = True
    assert merge_generation_requests([a, validation]) is None
    assert merge_generation_requests([a]) is None


def test_split_returns_each_request_its_rows_and_the_timing_once():
    out = DataProto(
        batch=TensorDict({"responses": torch.arange(5).unsqueeze(-1)}, batch_size=[5]),
        non_tensor_batch={"request_id": np.array(list("abcde"), dtype=object)},
        meta_info={"timing": {"generate_sequences": 9.0}},
    )
    first, second = split_generation_results(out, [2, 3])
    assert first.batch["responses"].flatten().tolist() == [0, 1]
    assert second.batch["responses"].flatten().tolist() == [2, 3, 4]
    assert list(second.non_tensor_batch["request_id"]) == ["c", "d", "e"]
    assert "timing" in first.meta_info and "timing" not in second.meta_info
    with pytest.raises(RuntimeError):
        split_generation_results(out, [2, 2])
