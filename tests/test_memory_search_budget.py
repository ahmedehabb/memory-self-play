import asyncio
import json
import threading

import pytest

from quarl.tool import memory_tool
from quarl.tool.memory_tool import MemorySearchTool, MemoryServiceError
from quarl.utils.openai_pool import RoundRobinOpenAI, parse_base_urls


def _tool(results):
    tool = object.__new__(MemorySearchTool)
    tool.topk = 16
    tool.backend = "bm25"
    tool.min_score = 0.0
    tool.max_search_calls = 2
    tool.max_query_words = 60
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


def _bare_search_tool():
    tool = object.__new__(MemorySearchTool)
    tool.memory_service_url = "http://memory.example"
    tool.timeout = 5
    return tool


def test_max_query_words_derived_from_servers_actual_encoder_limit(monkeypatch):
    # Regression test: the guard must track whatever encoder the server is
    # actually configured with, not an independent hardcoded constant that
    # could silently drift out of sync with it.
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"dense_max_position_tokens": 512}

    monkeypatch.setattr(memory_tool.requests, "get", lambda *a, **k: _Resp())
    assert _bare_search_tool()._derive_max_query_words() == 256  # 512 // 2 safety margin


def test_max_query_words_falls_back_when_server_reports_no_dense_limit(monkeypatch):
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"dense_max_position_tokens": None}  # e.g. OpenAIDenseEncoder, or no dense backend

    monkeypatch.setattr(memory_tool.requests, "get", lambda *a, **k: _Resp())
    assert (
        _bare_search_tool()._derive_max_query_words()
        == MemorySearchTool._FALLBACK_MAX_QUERY_WORDS
    )


def test_max_query_words_falls_back_when_status_request_fails(monkeypatch):
    def _raise(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(memory_tool.requests, "get", _raise)
    assert (
        _bare_search_tool()._derive_max_query_words()
        == MemorySearchTool._FALLBACK_MAX_QUERY_WORDS
    )


def test_bm25_backend_has_no_query_length_guard():
    # BM25 has no length ceiling, so a dense-encoder-specific query guard
    # would be meaningless (and would needlessly reject long BM25 queries).
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice moved."}]]])
    tool.backend = "bm25"
    tool.max_query_words = None
    long_query = " ".join(["word"] * 200)

    result, metrics = _execute(tool, [long_query])

    assert metrics["valid_queries"] == 1
    assert len(calls) == 1


def test_over_length_query_rejected_with_explicit_message_without_server_call():
    # Regression test for the 2026-07-31 next-4-batch incident: a
    # solver-generated 529-token query reached the memory server's dense
    # encoder (512-token architectural limit) and crashed the entire
    # trainer. Reject at the tool boundary instead, with an explicit
    # message the model can act on, the same pattern already used for
    # duplicate/invalid/budget-exhausted queries -- and never call the
    # server for it at all.
    tool, calls = _tool([[[]]])
    long_query = " ".join(["word"] * 61)  # over tool.max_query_words=60

    rejected, metrics = _execute(tool, [long_query])

    assert "too long" in rejected["result"]
    assert metrics["too_long_queries"] == 1
    assert metrics["valid_queries"] == 0
    assert len(calls) == 0


def test_query_at_word_limit_is_not_rejected():
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice moved."}]]])
    borderline_query = " ".join(["word"] * 60)  # exactly tool.max_query_words

    result, metrics = _execute(tool, [borderline_query])

    assert metrics["valid_queries"] == 1
    assert len(calls) == 1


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
