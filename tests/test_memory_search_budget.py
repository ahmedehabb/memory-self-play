import asyncio
import json
import sys
import threading

import pytest
from verl.tools.schemas import OpenAIFunctionParametersSchema, OpenAIFunctionSchema, OpenAIFunctionToolSchema

from quarl.tool import memory_tool
from quarl.tool.memory_tool import MemorySearchTool, MemoryServiceError, MemoryWriteTool
from quarl.utils.openai_pool import RoundRobinOpenAI, parse_base_urls


class _FakeDenseTokenizer:
    """Word count stands in for subword-token count in these unit tests --
    the rejection *logic* (exact `> max`, no margin) is what's under test
    here, not BGE's actual subword behavior, which is exercised for real
    against the live encoder in production, not re-implemented in a mock."""

    def __call__(self, text):
        return {"input_ids": text.split()}


def _real_search_tool(config, monkeypatch, status_json=None):
    """Construct a MemorySearchTool through its real __init__ (not
    object.__new__), so a test can catch attribute-initialization bugs that
    every other test in this file -- which all bypass __init__ -- cannot.
    This is a regression test for exactly that: an earlier max_query_words
    refactor accidentally stranded `self._stopwords = ...` as dead code after
    a `return` inside a helper method, so it never executed and every real
    MemorySearchTool instance crashed on its first search call with
    AttributeError. No test using object.__new__ could have caught this,
    since none of them exercise __init__ at all."""
    status_json = status_json if status_json is not None else {
        "dense_max_position_tokens": 512, "dense_encoder_model_path": "fake/model",
    }
    monkeypatch.setattr(memory_tool.requests, "get", lambda *a, **k: type(
        "R", (), {"raise_for_status": lambda self: None, "json": lambda self: status_json}
    )())
    monkeypatch.setattr(
        memory_tool.MemorySearchTool, "_load_dense_tokenizer",
        lambda self: (_FakeDenseTokenizer(), status_json.get("dense_max_position_tokens")),
    )
    schema = OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name="memory_search",
            description="search",
            parameters=OpenAIFunctionParametersSchema(type="object", properties={}, required=[]),
        ),
    )
    return MemorySearchTool({"memory_service_url": "http://memory.example", **config}, schema)


def test_real_init_sets_every_attribute_execute_depends_on(monkeypatch):
    tool = _real_search_tool({"backend": "dense"}, monkeypatch)
    assert tool._stopwords == {"a", "an", "and", "or", "the", "when", "where", "what", "who"}
    assert tool.max_query_tokens == 512
    assert tool._dense_tokenizer is not None
    assert tool.dense_query_prefix == ""
    assert tool.dense_weight == 0.5
    assert tool.include_bound_question_query is False
    assert tool.topk_by_qtype == {}
    assert tool.source_ledger_topk_by_qtype == {}


def _tool(results):
    tool = object.__new__(MemorySearchTool)
    tool.topk = 16
    tool.backend = "bm25"
    tool.min_score = 0.0
    tool.dense_query_prefix = ""
    tool.dense_weight = 0.5
    tool.max_search_calls = 2
    tool._dense_tokenizer = None
    tool.max_query_tokens = None
    tool._dense_tokenizer_lock = threading.Lock()
    tool._stopwords = {"a", "an", "and", "or", "the", "when", "where", "what", "who"}
    tool._instance_dict = {
        "request": {
            "episode_id": "episode",
            "memory_store_id": None,
            "memory_revision": None,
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
        return {
            "ok": True,
            "committed": True,
            "store_id": "a" * 32,
            "revision": 3,
            "result": results[len(calls) - 1],
        }

    tool._post = post
    return tool, calls


def test_search_passes_dense_retrieval_controls_to_server(monkeypatch):
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice works."}]]])
    tool.backend = "hybrid"
    tool.dense_query_prefix = "retrieve: "
    tool.dense_weight = 0.75
    tool.source_ledger_topk = 4

    _execute(tool, ["Alice employment"])

    payload = calls[0][1]
    assert payload["dense_query_prefix"] == "retrieve: "
    assert payload["dense_weight"] == pytest.approx(0.75)
    assert payload["source_ledger_topk"] == 4


def test_search_routes_retrieval_budget_by_bound_qtype():
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice works."}]]])
    tool.source_ledger_topk = 4
    tool.topk_by_qtype = {"temporal": 8}
    tool.source_ledger_topk_by_qtype = {"temporal": 0}
    tool._instance_dict["request"]["bound_qtype"] = "temporal"

    _response, metrics = _execute(tool, ["Alice employment"])

    payload = calls[0][1]
    assert payload["topk"] == 8
    assert payload["source_ledger_topk"] == 0
    assert metrics["retrieval_topk"] == 8
    assert metrics["source_ledger_topk"] == 0


def test_multihop_proposer_search_uses_its_own_recall_budget():
    """2026-10-01: the proposer's raw-history episode gets proposer_search_topk
    (recall@16 0.49 vs @32 0.61 on validation multi-hop evidence); solver rows of
    the same bound_qtype keep the memory-bank topk."""
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice works."}]]])
    tool.proposer_search_topk = 32
    tool._instance_dict["request"]["bound_qtype"] = "multi_hop"
    tool._instance_dict["request"]["multihop_proposer_search"] = True
    _execute(tool, ["Alice employment"])
    assert calls[0][1]["topk"] == 32

    tool, calls = _tool([[[{"id": "m1", "fact": "Alice works."}]]])
    tool.proposer_search_topk = 32
    tool._instance_dict["request"]["bound_qtype"] = "multi_hop"
    tool._instance_dict["request"]["multihop_proposer_search"] = False
    _execute(tool, ["Alice employment"])
    assert calls[0][1]["topk"] == tool.topk


def test_first_search_fuses_model_query_with_bound_original_question():
    tool, calls = _tool([[
        [{"id": "m1", "fact": "Maria has friends from church."}],
        [{"id": "m2", "fact": "Maria met friends at the gym."}],
    ]])
    tool.include_bound_question_query = True
    tool._instance_dict["request"]["bound_question"] = "Where has Maria made friends?"

    response, metrics = _execute(tool, ["Maria friends location"])

    assert calls[0][1]["queries"] == [
        "Maria friends location",
        "Where has Maria made friends?",
    ]
    assert [item["id"] for item in response["result"]] == ["m1", "m2"]
    assert response["bound_question_query_added"] is True
    assert metrics["bound_question_queries"] == 1


def test_bound_question_does_not_block_distinct_model_facet_followup():
    tool, calls = _tool([
        [
            [{"id": "m1", "fact": "John likes strategy games."}],
            [{"id": "m2", "fact": "James likes role-playing games."}],
        ],
        [[{"id": "m3", "fact": "James also likes chess."}]],
    ])
    tool.include_bound_question_query = True
    tool._instance_dict["request"]["bound_question"] = (
        "What are John and James' favorite games?"
    )

    _execute(tool, ["John favorite games"])
    response, metrics = _execute(tool, ["James favorite games"])

    assert calls[1][1]["queries"] == ["James favorite games"]
    assert [item["id"] for item in response["result"]] == ["m3"]


def test_first_multihop_observation_does_not_force_a_second_search():
    # 2026-09-10: previously asserted an unconditional "required_next_action"
    # nudge demanding a second search after the very first multi_hop call,
    # regardless of whether the first result already connected -- this
    # directly contradicted the live prompt's own "one good search is
    # enough, you do not need a second search" instruction (confirmed via
    # real data: the tool cannot judge relevance, so it was always wrong
    # some of the time). Removed; the model's own judgment, not a blind
    # tool nudge, now decides whether to search again. See program.md
    # 2026-09-10.
    tool, _calls = _tool([[
        [{"id": "m1", "fact": "John likes strategy games."}],
    ]])
    tool._instance_dict["request"]["bound_qtype"] = "multi_hop"

    response, metrics = _execute(tool, ["John favorite games"])

    assert "required_next_action" not in response
    assert response["search_calls_remaining"] == 1
    assert metrics["force_answer"] == 0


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


def test_search_fails_if_store_identity_or_revision_changes_mid_trajectory():
    tool, _calls = _tool([
        [[{"id": "m1", "fact": "Alice moved."}]],
        [[{"id": "m2", "fact": "Alice works."}]],
    ])
    original_post = tool._post
    count = 0

    def changing_post(endpoint, payload):
        nonlocal count
        response = original_post(endpoint, payload)
        count += 1
        if count == 2:
            response["revision"] += 1
        return response

    tool._post = changing_post
    _execute(tool, ["Alice move"])
    with pytest.raises(MemoryServiceError, match="memory search service failed"):
        _execute(tool, ["Alice employment"])


def test_write_tool_binds_store_identity_and_rejects_revision_jump():
    tool = object.__new__(MemoryWriteTool)
    tool._instance_dict = {
        "request": {
            "episode_id": "episode",
            "memory_store_id": None,
            "memory_revision": None,
            "reward": [],
        }
    }
    calls = []
    revisions = iter([1, 2, 4])

    def post(endpoint, payload):
        calls.append((endpoint, payload))
        return {
            "ok": True,
            "store_id": "b" * 32,
            "revision": next(revisions),
            "n_entries": 1,
            "total_tokens": 1,
            "budget_tokens": 10,
            "results": [{"op": "add", "id": "m1"}],
        }

    tool._post = post
    asyncio.run(tool.execute("request", {"entries": ["one"]}))
    asyncio.run(tool.execute("request", {"entries": ["two"]}))
    assert "store_id" not in calls[0][1]
    assert calls[1][1]["store_id"] == "b" * 32
    with pytest.raises(MemoryServiceError, match="memory write service failed"):
        asyncio.run(tool.execute("request", {"entries": ["three"]}))


def test_tool_create_rejects_partial_or_malformed_lifecycle_metadata(monkeypatch):
    tool = _real_search_tool({"backend": "dense"}, monkeypatch)
    with pytest.raises(ValueError, match="provided together"):
        asyncio.run(tool.create("request", episode_id="e", store_id="a" * 32))
    with pytest.raises(ValueError, match="canonical"):
        asyncio.run(
            tool.create("request", episode_id="e", store_id="not-a-store", revision=0)
        )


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


# 2026-09-09: the near-duplicate (token-Jaccard) query rejection this test
# covered was removed project-wide per explicit user direction ("I dont want
# any jaccard in the project ?? bec it has a lot of false positives") --
# a genuinely different follow-up query sharing several words with a prior
# one (exactly the kind of refined re-query PHASE 2 of the multi-hop prompt
# asks the model to make) could trip the threshold and get rejected as if it
# were the same query. Only exact-normalized-duplicate rejection remains
# (see test_repeated_normalized_query_consumes_budget_without_server_call).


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


def test_dense_tokenizer_loaded_from_servers_actual_encoder(monkeypatch):
    # The guard must track whatever encoder the server is actually
    # configured with -- an exact tokenizer load, not an independent
    # hardcoded constant that could silently drift out of sync with it.
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"dense_max_position_tokens": 512, "dense_encoder_model_path": "fake/model"}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_path, **kwargs):
            assert model_path == "fake/model"
            return _FakeDenseTokenizer()

    monkeypatch.setattr(memory_tool.requests, "get", lambda *a, **k: _Resp())
    monkeypatch.setitem(sys.modules, "transformers", type("M", (), {"AutoTokenizer": _FakeAutoTokenizer}))
    tokenizer, limit = _bare_search_tool()._load_dense_tokenizer()
    assert limit == 512
    assert tokenizer("a b c")["input_ids"] == ["a", "b", "c"]


def test_dense_tokenizer_not_loaded_when_server_reports_no_dense_limit(monkeypatch):
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            # e.g. OpenAIDenseEncoder (no fixed limit) or no dense backend at all
            return {"dense_max_position_tokens": None, "dense_encoder_model_path": None}

    monkeypatch.setattr(memory_tool.requests, "get", lambda *a, **k: _Resp())
    assert _bare_search_tool()._load_dense_tokenizer() == (None, None)


def test_dense_tokenizer_not_loaded_when_status_request_fails(monkeypatch):
    def _raise(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(memory_tool.requests, "get", _raise)
    assert _bare_search_tool()._load_dense_tokenizer() == (None, None)


def test_bm25_backend_has_no_query_length_guard():
    # BM25 has no length ceiling, so a dense-encoder-specific query guard
    # would be meaningless (and would needlessly reject long BM25 queries).
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice moved."}]]])
    tool.backend = "bm25"
    long_query = " ".join(["word"] * 200)

    result, metrics = _execute(tool, [long_query])

    assert metrics["valid_queries"] == 1
    assert len(calls) == 1


def test_over_length_query_rejected_with_explicit_message_without_server_call():
    # Regression test: a solver-issued query that would exceed the memory
    # server's dense encoder's architectural token limit previously reached
    # the server and crashed the entire trainer. Reject at the tool boundary
    # instead, with an explicit message the model can act on, the same
    # pattern already used for duplicate/invalid/budget-exhausted queries --
    # and never call the server for it at all. Exact tokenizer count, not a
    # word-count proxy: this fake tokenizer's "token" count is word count,
    # but the rejection logic itself (`> max_query_tokens`, no margin) is
    # what's under test.
    tool, calls = _tool([[[]]])
    tool._dense_tokenizer = _FakeDenseTokenizer()
    tool.max_query_tokens = 60
    long_query = " ".join(["word"] * 61)  # over max_query_tokens=60

    rejected, metrics = _execute(tool, [long_query])

    assert "too long" in rejected["result"]
    assert metrics["too_long_queries"] == 1
    assert metrics["valid_queries"] == 0
    assert len(calls) == 0


def test_query_at_token_limit_is_not_rejected():
    tool, calls = _tool([[[{"id": "m1", "fact": "Alice moved."}]]])
    tool._dense_tokenizer = _FakeDenseTokenizer()
    tool.max_query_tokens = 60
    borderline_query = " ".join(["word"] * 60)  # exactly max_query_tokens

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
