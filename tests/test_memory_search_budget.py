import asyncio
import json
import threading

import pytest

from quarl.tool.memory_tool import MemorySearchTool, MemoryServiceError
from quarl.utils.openai_pool import RoundRobinOpenAI, parse_base_urls


def _tool(results):
    tool = object.__new__(MemorySearchTool)
    tool.topk = 16
    tool.backend = "bm25"
    tool.min_score = 0.0
    tool.max_search_calls = 2
    tool._stopwords = {"a", "an", "and", "or", "the", "when", "where", "what", "who"}
    tool._instance_dict = {
        "request": {
            "episode_id": "episode",
            "response": "",
            "reward": [],
            "search_calls": 0,
            "normalized_queries": set(),
            "returned_entry_ids": set(),
        }
    }
    calls = []

    def post(endpoint, payload):
        calls.append((endpoint, payload))
        return {"result": results[len(calls) - 1]}

    tool._post = post
    return tool, calls


def _execute(tool, queries):
    response, _, metrics = asyncio.run(
        tool.execute("request", {"query_list": queries})
    )
    return json.loads(response.text), metrics


def test_search_deduplicates_stable_ids_across_different_queries():
    tool, calls = _tool([
        [[{"id": "m1", "fact": "Alice moved."}, {"id": "m2", "fact": "Alice works."}]],
        [[{"id": "m2", "fact": "Alice works."}, {"id": "m3", "fact": "Alice paints."}]],
    ])

    first, first_metrics = _execute(tool, ["Alice move"])
    second, second_metrics = _execute(tool, ["Alice painting"])

    assert [entry["id"] for entry in first["result"]] == ["m1", "m2"]
    assert [entry["id"] for entry in second["result"]] == ["m3"]
    assert second["previously_returned_ids_omitted"] == ["m2"]
    assert first_metrics["new_results"] == 2
    assert second_metrics["new_results"] == 1
    assert second_metrics["force_answer"] == 1
    assert len(calls) == 2


def test_repeated_normalized_query_consumes_budget_without_server_call():
    tool, calls = _tool([
        [[{"id": "m1", "fact": "Alice moved."}]],
    ])

    _execute(tool, ["Alice,   moved!"])
    duplicate, metrics = _execute(tool, ["alice moved"])

    assert "already searched" in duplicate["result"]
    assert metrics["duplicate_queries"] == 1
    assert metrics["search_budget_exhausted"] == 1
    assert metrics["force_answer"] == 1
    assert len(calls) == 1


def test_over_budget_search_returns_answer_now_observation():
    tool, calls = _tool([
        [[]],
        [[]],
    ])

    _execute(tool, ["Alice move"])
    _execute(tool, ["Alice relocation"])
    exhausted, metrics = _execute(tool, ["Alice city"])

    assert "answer now" in exhausted["result"]
    assert metrics["search_budget_exhausted"] == 1
    assert metrics["force_answer"] == 1
    assert len(calls) == 2


def test_search_service_failure_aborts_instead_of_becoming_observation():
    tool, _ = _tool([])
    tool._post = lambda endpoint, payload: (_ for _ in ()).throw(TimeoutError("down"))

    with pytest.raises(MemoryServiceError, match="service failed"):
        _execute(tool, ["Alice move"])


def test_malformed_search_service_response_aborts():
    tool, _ = _tool([])
    tool._post = lambda endpoint, payload: {"result": "not-a-list"}

    with pytest.raises(MemoryServiceError, match="service failed"):
        _execute(tool, ["Alice move"])


def test_round_robin_pool_shards_without_broadcasting():
    calls = []

    class Client:
        def __init__(self, name):
            self.name = name
            self.chat = type("Chat", (), {})()
            self.chat.completions = type("Completions", (), {})()
            self.chat.completions.create = self.create

        def create(self, **kwargs):
            calls.append(self.name)
            return self.name

    pool = object.__new__(RoundRobinOpenAI)
    pool.base_urls = ["a", "b", "c", "d"]
    pool.clients = [Client(name) for name in pool.base_urls]
    pool._lock = threading.Lock()
    pool._next_index = 0
    pool._stats = [
        {
            "requests": 0, "errors": 0, "latency_seconds": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0,
        }
        for _ in pool.clients
    ]

    assert [pool.chat_completion_create() for _ in range(6)] == [
        "a", "b", "c", "d", "a", "b"
    ]
    assert calls == ["a", "b", "c", "d", "a", "b"]
    assert [row["requests"] for row in pool.snapshot_metrics()] == [2, 2, 1, 1]
    assert parse_base_urls(" a, b, a ,c ") == ["a", "b", "c"]
