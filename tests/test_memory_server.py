"""M2 acceptance tests for the per-episode memory server (plan M2)."""

import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quarl/tool"))
import memory_server  # noqa: E402


@pytest.fixture()
def client():
    memory_server._stores.clear()
    return TestClient(memory_server.app)


def test_dense_encoder_serializes_concurrent_tokenizer_calls():
    # Regression test for a 2026-08-01 live crash: HF fast (Rust-backed)
    # tokenizers raise `RuntimeError: Already borrowed` under genuinely
    # concurrent calls on the same instance. EpisodeStore.cache_lock only
    # serializes one store's cache dict -- distinct episodes (distinct
    # stores, e.g. different arms/trajectories hitting one shared memory
    # server) could still call the one shared DenseEncoder's tokenizer at
    # the same time. This constructs a real DenseEncoder (skipping the
    # heavy model/tokenizer load via __new__) with a fake tokenizer that
    # sleeps mid-call to make a race observable, and drives it from many
    # threads through token_length() to prove DenseEncoder._lock actually
    # serializes access rather than just happening to look correct.
    enc = memory_server.DenseEncoder.__new__(memory_server.DenseEncoder)
    enc._lock = threading.Lock()
    enc.max_positions = 512
    enc.torch = None
    concurrent = {"count": 0, "max": 0}
    guard = threading.Lock()

    class _SlowFakeTokenizer:
        def __call__(self, *args, **kwargs):
            with guard:
                concurrent["count"] += 1
                concurrent["max"] = max(concurrent["max"], concurrent["count"])
            time.sleep(0.03)
            with guard:
                concurrent["count"] -= 1
            return {"input_ids": [0, 1, 2]}

    enc.tokenizer = _SlowFakeTokenizer()

    threads = [
        threading.Thread(target=enc.token_length, args=(f"text {i}",))
        for i in range(10)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert concurrent["max"] == 1


def test_dense_encoder_encode_only_serializes_tokenization_not_the_forward_pass():
    # Regression test for a 2026-08-01 throughput incident, discovered right
    # after the fix above: locking all of encode() (tokenize + model forward)
    # correctly prevented "Already borrowed" but also fully serialized the
    # much slower BERT forward pass across every concurrently-running arm --
    # observed live as 20 queued connections and the memory server process
    # pinned at 100% CPU on an otherwise ~97%-idle node once load reached 8
    # concurrent arms, causing real client timeouts (30s) and two trainer
    # crashes. An eval-mode model under torch.no_grad() is safe for genuinely
    # concurrent forward calls (no gradient/train-mode state), so only the
    # tokenizer call itself needs to be inside the lock. This proves both
    # halves at once with a fake tokenizer and a fake "model": the tokenizer
    # calls must still serialize (max concurrency 1), but the forward-pass
    # calls must be able to overlap (max concurrency > 1).
    enc = memory_server.DenseEncoder.__new__(memory_server.DenseEncoder)
    enc._lock = threading.Lock()
    enc.max_positions = 0  # skip the length check, not what's under test here
    enc.device = "cpu"

    tok_concurrent = {"count": 0, "max": 0}
    fwd_concurrent = {"count": 0, "max": 0}
    guard = threading.Lock()

    class _SlowFakeTokenizer:
        def __call__(self, texts, **kwargs):
            with guard:
                tok_concurrent["count"] += 1
                tok_concurrent["max"] = max(tok_concurrent["max"], tok_concurrent["count"])
            time.sleep(0.02)
            with guard:
                tok_concurrent["count"] -= 1
            return {"input_ids": _FakeTensor([[0, 1]]), "attention_mask": _FakeTensor([[1, 1]])}

    class _FakeTensor:
        def __init__(self, data):
            self.data = data

        @property
        def shape(self):
            return (len(self.data), len(self.data[0]) if self.data else 0)

        def to(self, device):
            return self

        def unsqueeze(self, dim):
            return self

        def sum(self, dim):
            return self

        def clamp_min(self, v):
            return self

        def __mul__(self, other):
            return self

        def __truediv__(self, other):
            return self

        def cpu(self):
            return self

    class _FakeModelOutput:
        last_hidden_state = _FakeTensor([[[0.0]]])

    class _FakeModel:
        def __call__(self, **kwargs):
            with guard:
                fwd_concurrent["count"] += 1
                fwd_concurrent["max"] = max(fwd_concurrent["max"], fwd_concurrent["count"])
            time.sleep(0.05)
            with guard:
                fwd_concurrent["count"] -= 1
            return _FakeModelOutput()

    class _FakeTorch:
        class no_grad:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        class nn:
            class functional:
                @staticmethod
                def normalize(x, dim=-1):
                    return x

    enc.tokenizer = _SlowFakeTokenizer()
    enc.model = _FakeModel()
    enc.torch = _FakeTorch()

    threads = [threading.Thread(target=enc.encode, args=(["text"],)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert tok_concurrent["max"] == 1, "tokenizer calls must still be fully serialized"
    assert fwd_concurrent["max"] > 1, "model forward passes must be able to overlap"


def test_dense_encoder_groups_all_overflow_chunks_by_source_document():
    enc = memory_server.DenseEncoder.__new__(memory_server.DenseEncoder)
    enc._lock = threading.Lock()
    enc.max_positions = 4

    class _ListWithToList(list):
        def tolist(self):
            return list(self)

    class _OverflowTokenizer:
        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is True
            assert kwargs["max_length"] == 4
            assert kwargs["return_overflowing_tokens"] is True
            return {
                "overflow_to_sample_mapping": _ListWithToList([0, 0, 1]),
                "input_ids": "bounded chunks",
            }

    class _Embeddings(list):
        def tolist(self):
            return list(self)

    enc.tokenizer = _OverflowTokenizer()
    enc._encode_from_tokenized = lambda inp: _Embeddings([
        [1.0, 0.0], [0.5, 0.5], [0.0, 1.0]
    ])
    assert enc.encode_documents(["long first", "second"]) == [
        [[1.0, 0.0], [0.5, 0.5]], [[0.0, 1.0]]
    ]


def test_budget_enforced(client):
    long_entry = " ".join(["tok"] * 600)  # 600 whitespace tokens > default 512
    r = client.post("/write", json={"episode_id": "e1", "entries": [long_entry]}).json()
    assert r["ok"] is False and "budget" in r["error"]
    # rejected write must leave the store untouched
    d = client.post("/dump", json={"episode_id": "e1"}).json()
    assert d["entries"] == []


def test_budget_partial_batch_atomic(client):
    # Distinct vocabulary in each entry is deliberate: identical repeated-word
    # filler (e.g. two entries of just "tok") would trigger the near-duplicate
    # gate (Jaccard 1.0 on a one-word token set) before the budget check ever
    # runs, testing the wrong mechanism.
    ok_entry = " ".join(["alpha"] * 400)
    over_entry = " ".join(["zeta"] * 200)
    r = client.post("/write", json={"episode_id": "e2", "entries": [ok_entry, over_entry]}).json()
    assert r["ok"] is False
    assert client.post("/dump", json={"episode_id": "e2"}).json()["entries"] == []


def test_rejected_batch_does_not_consume_add_ids(client):
    oversized = " ".join(["tok"] * 600)
    rejected = client.post("/write", json={
        "episode_id": "id-rollback", "entries": ["temporary", oversized],
    }).json()
    assert rejected["ok"] is False
    accepted = client.post("/write", json={
        "episode_id": "id-rollback", "entries": ["permanent"],
    }).json()
    assert accepted["ok"] is True
    assert accepted["results"][0]["id"] == "m1"


def test_unknown_edit_rejects_all_sibling_operations(client):
    rejected = client.post("/write", json={
        "episode_id": "unknown-atomic",
        "entries": [
            {"op": "add", "text": "must not survive"},
            {"op": "delete", "id": "m999"},
        ],
    }).json()
    assert rejected["ok"] is False
    assert client.post("/dump", json={
        "episode_id": "unknown-atomic",
    }).json()["entries"] == []


def test_write_skips_near_duplicate_add_without_failing_the_transaction(client):
    # Changed 2026-08-04: a near-duplicate ADD is skipped individually, not
    # treated as a whole-transaction failure -- it's a content-quality signal
    # on the one offending entry, not a format contract violation, and must
    # not cost the writer every other (good) op submitted alongside it.
    first = client.post("/write", json={
        "episode_id": "dup1",
        "entries": [{"op": "add", "text": "Sam thanked Evan for his support and mentioned it means a lot to him"}],
    }).json()
    assert first["ok"] is True
    result = client.post("/write", json={
        "episode_id": "dup1",
        "entries": [
            {"op": "add", "text": "Sam thanked Evan for support and mentioned it means a lot to him"},
            {"op": "add", "text": "Evan suggested going hiking together next weekend"},
        ],
    }).json()
    assert result["ok"] is True
    assert len(result["near_duplicates_skipped"]) == 1
    assert result["near_duplicates_skipped"][0]["duplicate_of"] == "m1"
    # the near-dup was skipped, but the genuinely different sibling op still applied
    dump = client.post("/dump", json={"episode_id": "dup1"}).json()
    assert len(dump["entries"]) == 2
    facts = {e["fact"] for e in dump["entries"]}
    assert "Evan suggested going hiking together next weekend" in facts


def test_write_skip_near_duplicate_check_allows_reconstructing_prior_state(client):
    # Bulk-reseeding an episode with a memory state that was already legitimately
    # built elsewhere (streaming validation, prefix-cache/baseline reconstruction)
    # must not be blocked by the live-writer near-duplicate gate at all, even
    # when that prior state itself contains near-duplicate entries (real writer
    # memory banks do, per the step40 audit that motivated the gate in the
    # first place) -- unlike the default per-op skip above, this path must
    # faithfully replay every entry, including ones near-dup of each other.
    partial = client.post("/write", json={
        "episode_id": "reseed1",
        "entries": [
            {"op": "add", "text": "Sam thanked Evan for his support and mentioned it means a lot to him"},
            {"op": "add", "text": "Sam thanked Evan for support and mentioned it means a lot to him"},
        ],
    }).json()
    assert partial["ok"] is True
    assert len(partial["near_duplicates_skipped"]) == 1

    accepted = client.post("/write", json={
        "episode_id": "reseed2",
        "skip_near_duplicate_check": True,
        "entries": [
            {"op": "add", "text": "Sam thanked Evan for his support and mentioned it means a lot to him"},
            {"op": "add", "text": "Sam thanked Evan for support and mentioned it means a lot to him"},
        ],
    }).json()
    assert accepted["ok"] is True
    dump = client.post("/dump", json={"episode_id": "reseed2"}).json()
    assert len(dump["entries"]) == 2


def test_write_accepts_update_of_near_duplicate_content(client):
    client.post("/write", json={
        "episode_id": "dup2",
        "entries": [{"op": "add", "text": "Sam started a new diet and exercise routine last Monday"}],
    })
    accepted = client.post("/write", json={
        "episode_id": "dup2",
        "entries": [{
            "op": "update", "id": "m1", "update_kind": "progression",
            "text": "Sam started a new diet and exercise routine last Monday and it's made a huge difference",
        }],
    }).json()
    assert accepted["ok"] is True


def test_write_accepts_genuinely_different_add_despite_shared_vocabulary(client):
    client.post("/write", json={
        "episode_id": "dup3",
        "entries": [{"op": "add", "text": "Evan shared a photo of a lake with a mountain in the background"}],
    })
    accepted = client.post("/write", json={
        "episode_id": "dup3",
        "entries": [{"op": "add", "text": "Evan suggested going hiking together next weekend"}],
    }).json()
    assert accepted["ok"] is True


def test_commit_freezes(client):
    r = client.post("/write", json={"episode_id": "e3", "entries": ["Alice lives in Berlin"]}).json()
    assert r["ok"] is True
    assert client.post("/commit", json={"episode_id": "e3"}).json()["ok"] is True
    r = client.post("/write", json={"episode_id": "e3", "entries": ["Alice moved to Munich"]}).json()
    assert r["ok"] is False and "committed" in r["error"]
    d = client.post("/dump", json={"episode_id": "e3"}).json()
    assert len(d["entries"]) == 1 and d["committed"] is True


def test_search_is_episode_scoped(client):
    client.post("/write", json={"episode_id": "eA", "entries": ["Alice adopted a cat named Whiskers"]})
    client.post("/write", json={"episode_id": "eB", "entries": ["Bob bought a red bicycle"]})
    client.post("/commit", json={"episode_id": "eA"})
    client.post("/commit", json={"episode_id": "eB"})

    hits = client.post("/search", json={"episode_id": "eA", "queries": ["cat Whiskers"], "topk": 3}).json()["result"][0]
    assert hits and all("Whiskers" in h["text"] for h in hits)
    assert not any("bicycle" in h["text"] for h in hits)

    hits_b = client.post("/search", json={"episode_id": "eB", "queries": ["cat Whiskers"], "topk": 3}).json()["result"][0]
    assert not any("Whiskers" in h["text"] for h in hits_b)


def test_empty_and_zero_signal_search_return_no_arbitrary_docs(client):
    client.post("/write", json={"episode_id": "search-safe", "entries": ["Alice lives in Berlin"]})
    client.post("/commit", json={"episode_id": "search-safe"})
    assert client.post("/search", json={
        "episode_id": "search-safe", "queries": [""], "topk": 3
    }).json()["result"] == [[]]


def test_provenance_is_retrievable_with_natural_date_vocabulary(client):
    episode = "date-alias"
    client.post("/write", json={
        "episode_id": episode,
        "entries": ["[source_sessions: s13@3:00 pm on 25 May, 2022] Nate walked Max."],
    })
    client.post("/commit", json={"episode_id": episode})
    hits = client.post("/search", json={
        "episode_id": episode,
        "queries": ["What was the conversation recording date?"],
    }).json()["result"][0]
    assert hits and "25 May, 2022" in hits[0]["text"]
    assert client.post("/search", json={
        "episode_id": "search-safe", "queries": ["unrelated-zebra-token"], "topk": 3
    }).json()["result"] == [[]]


def test_update_delete_ops(client):
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "add", "text": "Alice lives in Berlin"}]}).json()
    eid = r["results"][0]["id"]
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "update", "id": eid, "text": "Alice lives in Munich"}]}).json()
    assert r["ok"] is True
    d = client.post("/dump", json={"episode_id": "e4"}).json()
    assert d["entries"][0]["fact"] == "Alice lives in Munich"
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "delete", "id": eid}]}).json()
    assert r["ok"] is True
    assert client.post("/dump", json={"episode_id": "e4"}).json()["entries"] == []
    # bad ops
    assert client.post("/write", json={"episode_id": "e4", "entries": [{"op": "update", "id": "nope", "text": "x"}]}).json()["ok"] is False


def test_update_unions_trusted_lineage(client):
    old = (
        '[source_sessions: s1@1 May 2023] [source_spans: s1:3] Alice lived in Berlin. '
        '<source_evidence span_id="s1:3">Alice: I live in Berlin.</source_evidence>'
    )
    new = (
        '[source_sessions: s2@2 May 2023] [source_spans: s2:4] Alice moved from Berlin to Munich. '
        '<source_evidence span_id="s2:4">Alice: I moved to Munich.</source_evidence>'
    )
    result = client.post("/write", json={
        "episode_id": "lineage-update", "budget_tokens": 512,
        "entries": [{"op": "add", "text": old}],
    }).json()
    eid = result["results"][0]["id"]
    assert client.post("/write", json={
        "episode_id": "lineage-update",
        "entries": [{"op": "update", "id": eid, "text": new}],
    }).json()["ok"]
    entry = client.post("/dump", json={"episode_id": "lineage-update"}).json()["entries"][0]
    assert entry["source_span_ids"] == ["s2:4"]
    assert entry["fact"] == "Alice moved from Berlin to Munich."
    assert len(entry["source_sessions"]) == 1
    assert entry["history"] == [{
        "fact": "Alice lived in Berlin.",
        "source_sessions": [{"session_id": "s1", "timestamp": "1 May 2023"}],
        "source_span_ids": ["s1:3"],
        "status": "superseded",
    }]


def test_structured_provenance_survives_text_transport(client):
    result = client.post("/write", json={
        "episode_id": "structured-text", "budget_tokens": 128,
        "entries": [{
            "op": "add",
            "text": "Mel adopted Rex in Berlin.",
            "source_sessions": [{"session_id": "s1", "timestamp": "1 Jan 2023"}],
            "source_span_ids": ["s1:1"],
        }],
    }).json()
    assert result["ok"]
    entry = client.post(
        "/dump", json={"episode_id": "structured-text"}
    ).json()["entries"][0]
    assert entry["fact"] == "Mel adopted Rex in Berlin."
    assert entry["source_span_ids"] == ["s1:1"]
    assert entry["source_sessions"] == [{
        "session_id": "s1", "timestamp": "1 Jan 2023"
    }]


def test_correction_marks_old_claim_retracted(client):
    result = client.post("/write", json={
        "episode_id": "correction", "budget_tokens": 128,
        "entries": [{"op": "add", "fact": "Alice lives in Berlin."}],
    }).json()
    eid = result["results"][0]["id"]
    assert client.post("/write", json={
        "episode_id": "correction", "entries": [{
            "op": "update", "id": eid, "update_kind": "correction",
            "fact": "Alice has always lived in Munich.",
        }],
    }).json()["ok"]
    entry = client.post("/dump", json={"episode_id": "correction"}).json()["entries"][0]
    assert entry["history"][0]["status"] == "retracted"


def test_per_episode_budget_override(client):
    r = client.post("/write", json={"episode_id": "e5", "budget_tokens": 5, "entries": ["one two three four five six"]}).json()
    assert r["ok"] is False
    r = client.post("/write", json={"episode_id": "e5", "entries": ["one two three"]}).json()
    assert r["ok"] is True and r["budget_tokens"] == 5


def test_reset(client):
    client.post("/write", json={"episode_id": "e6", "entries": ["x"]})
    client.post("/commit", json={"episode_id": "e6"})
    client.post("/reset", json={"episode_id": "e6"})
    r = client.post("/write", json={"episode_id": "e6", "entries": ["fresh"]}).json()
    assert r["ok"] is True


@pytest.mark.parametrize("field,value", [
    ("backend", "typo"),
    ("topk", 0),
    ("min_score", -0.01),
])
def test_search_rejects_invalid_configuration(client, field, value):
    payload = {
        "episode_id": "invalid-config",
        "queries": ["Alice"],
        field: value,
    }
    assert client.post("/search", json=payload).status_code == 422


class _FakeDenseEncoder:
    """Deterministic 2D embeddings so cosine similarity is exact and
    controllable: axis-aligned vectors give cosine 1.0 for a matching text
    and 0.0 for an unrelated one, with no real model/network involved."""

    _VECTORS = {
        "CURRENT: Alice works at Acme Corp as a software engineer": [1.0, 0.0],
        "CURRENT: Bob enjoys eating pizza on weekends": [0.0, 1.0],
        "Alice's job": [1.0, 0.0],
    }

    def encode(self, texts):
        return [self._VECTORS[t] for t in texts]


def test_dense_search_min_score_zero_is_a_no_op_matching_prior_behavior(client, monkeypatch):
    monkeypatch.setattr(memory_server, "_dense_encoder", _FakeDenseEncoder())
    client.post("/write", json={
        "episode_id": "dense-thresh",
        "entries": ["Alice works at Acme Corp as a software engineer", "Bob enjoys eating pizza on weekends"],
    })
    client.post("/commit", json={"episode_id": "dense-thresh"})

    hits = client.post("/search", json={
        "episode_id": "dense-thresh", "queries": ["Alice's job"], "topk": 3, "backend": "dense",
    }).json()["result"][0]
    # Default min_score=0.0: the unrelated entry (cosine 0.0) is still
    # eligible and returned, exactly matching pre-threshold behavior.
    assert len(hits) == 2


class _FixedMaxPositionsDenseEncoder(_FakeDenseEncoder):
    """Reports a real max_positions so write-time rejection has something to
    check against, without loading an actual HF model."""
    max_positions = 512

    def token_length(self, text):
        return len(text.split())


class _ChunkingFixedMaxPositionsDenseEncoder(_FixedMaxPositionsDenseEncoder):
    supports_document_chunking = True

    def encode(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def encode_documents(self, texts):
        return [[[1.0, 0.0]] for _ in texts]


def test_write_rejects_entry_too_large_for_dense_encoder(client, monkeypatch):
    # Regression test: before this fix, an oversized entry was accepted at
    # write time (only the *total* store budget was checked, using the
    # trainer's Qwen tokenizer, not the dense encoder's own tokenizer/limit)
    # and only failed much later inside an unrelated solver trajectory's
    # /search call -- misattributing a writer mistake as a search-time crash.
    monkeypatch.setattr(memory_server, "_dense_encoder", _FixedMaxPositionsDenseEncoder())
    huge_entry = " ".join(["tok"] * 600)  # 600 "tokens" > the fake encoder's 512 max
    r = client.post("/write", json={
        "episode_id": "dense-oversized", "entries": [huge_entry], "budget_tokens": 4096,
    }).json()
    assert r["ok"] is False
    assert r["error"] == "entry too large for dense encoder"
    # Rejected write must leave the store untouched, same guarantee as an
    # ordinary budget rejection.
    d = client.post("/dump", json={"episode_id": "dense-oversized"}).json()
    assert d["entries"] == []


def test_write_accepts_entry_within_dense_encoder_limit(client, monkeypatch):
    monkeypatch.setattr(memory_server, "_dense_encoder", _FixedMaxPositionsDenseEncoder())
    small_entry = " ".join(["tok"] * 10)
    r = client.post("/write", json={
        "episode_id": "dense-small", "entries": [small_entry], "budget_tokens": 4096,
    }).json()
    assert r["ok"] is True


def test_write_accepts_long_entry_when_dense_encoder_chunks_losslessly(client, monkeypatch):
    monkeypatch.setattr(
        memory_server, "_dense_encoder", _ChunkingFixedMaxPositionsDenseEncoder()
    )
    huge_entry = " ".join(["tok"] * 600)
    r = client.post("/write", json={
        "episode_id": "dense-chunked", "entries": [huge_entry], "budget_tokens": 4096,
    }).json()
    assert r["ok"] is True
    client.post("/commit", json={"episode_id": "dense-chunked"})
    hits = client.post("/search", json={
        "episode_id": "dense-chunked", "queries": ["tok"],
        "topk": 1, "backend": "dense",
    }).json()["result"][0]
    assert len(hits) == 1


def test_write_add_then_delete_same_id_in_one_transaction_does_not_crash(client, monkeypatch):
    # Regression test (2026-08-02): a batch containing an add/update for id
    # X followed later, in the same transaction, by a delete of X left X in
    # touched_ids (populated when the add/update was processed) while
    # already removed from `staged` (by the later delete) -- the dense-encoder
    # size-check loop then did staged[eid] unconditionally and crashed the
    # whole ASGI worker with an unhandled KeyError, taking down every trainer
    # process connected to this server (a single malformed-looking but
    # legal-per-op-schema transaction should never do that).
    monkeypatch.setattr(memory_server, "_dense_encoder", _FixedMaxPositionsDenseEncoder())
    r = client.post("/write", json={
        "episode_id": "add-then-delete-same-id",
        "entries": [
            {"op": "add", "id": "m1", "text": "temporary fact", "source_span_ids": ["s1:1"]},
            {"op": "delete", "id": "m1"},
        ],
        "budget_tokens": 4096,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    d = client.post("/dump", json={"episode_id": "add-then-delete-same-id"}).json()
    assert d["entries"] == []


def test_dense_search_min_score_filters_irrelevant_entries(client, monkeypatch):
    monkeypatch.setattr(memory_server, "_dense_encoder", _FakeDenseEncoder())
    client.post("/write", json={
        "episode_id": "dense-thresh2",
        "entries": ["Alice works at Acme Corp as a software engineer", "Bob enjoys eating pizza on weekends"],
    })
    client.post("/commit", json={"episode_id": "dense-thresh2"})

    hits = client.post("/search", json={
        "episode_id": "dense-thresh2", "queries": ["Alice's job"], "topk": 3,
        "backend": "dense", "min_score": 0.5,
    }).json()["result"][0]
    assert len(hits) == 1
    assert "Acme" in hits[0]["text"]


def test_status_reports_budget_counter(client, monkeypatch):
    monkeypatch.setattr(memory_server, "_tokenizer", None)
    monkeypatch.setattr(memory_server, "_tokenizer_name", None)
    status = client.get("/status").json()
    assert status["tokenizer_enabled"] is False
    assert status["default_budget_tokens"] == memory_server.DEFAULT_BUDGET

    class TinyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text)  # deliberately differs from whitespace counting

    monkeypatch.setattr(memory_server, "_tokenizer", TinyTokenizer())
    monkeypatch.setattr(memory_server, "_tokenizer_name", "tiny-test")
    assert memory_server.count_tokens("a b") == 3
    status = client.get("/status").json()
    assert status["tokenizer_enabled"] is True
    assert status["tokenizer_name"] == "tiny-test"
