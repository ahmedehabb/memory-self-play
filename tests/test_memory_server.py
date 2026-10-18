"""M2 acceptance tests for the per-episode memory server (plan M2)."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quarl.memsp.stage2_prompts import apply_ops_locally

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


def test_dense_encoder_reads_checkpoint_pooling_contract(tmp_path):
    pooling_dir = tmp_path / "1_Pooling"
    pooling_dir.mkdir()
    (pooling_dir / "config.json").write_text(json.dumps({
        "pooling_mode_cls_token": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }))

    assert memory_server.DenseEncoder._load_pooling_modes(str(tmp_path)) == ("cls",)


def test_dense_encoder_cls_pooling_uses_first_token():
    torch = pytest.importorskip("torch")
    enc = memory_server.DenseEncoder.__new__(memory_server.DenseEncoder)
    enc.torch = torch
    enc.device = "cpu"
    enc.max_positions = 512
    enc.pooling_modes = ("cls",)

    class _FakeModel:
        def __call__(self, **kwargs):
            return type("Output", (), {
                "last_hidden_state": torch.tensor([
                    [[3.0, 4.0], [100.0, 0.0], [0.0, 100.0]],
                ])
            })()

    enc.model = _FakeModel()
    result = enc._encode_from_tokenized({
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    })
    assert result.tolist()[0] == pytest.approx([0.6, 0.8])


def test_budget_enforced(client):
    # 2026-10-12: an ADD that does not fit the budget is not applied (reported, never truncated)
    long_entry = " ".join(["tok"] * 600)  # 600 whitespace tokens > default 512
    r = client.post("/write", json={"episode_id": "e1", "entries": [long_entry]}).json()
    assert r["ok"] is True and r["results"] == []
    assert r["not_applied"] == [{"index": 0, "op": "add", "reason": "budget", "tokens": 600}]
    d = client.post("/dump", json={"episode_id": "e1"}).json()
    assert d["entries"] == []


def test_budget_applies_operations_in_order_until_the_memory_is_full(client):
    # Distinct vocabulary in each entry is deliberate: identical repeated-word
    # filler (e.g. two entries of just "tok") would trigger the near-duplicate
    # gate (Jaccard 1.0 on a one-word token set) before the budget check ever
    # runs, testing the wrong mechanism.
    ok_entry = " ".join(["alpha"] * 400)
    over_entry = " ".join(["zeta"] * 200)
    small_entry = "beta gamma"
    r = client.post("/write", json={"episode_id": "e2", "entries": [ok_entry, over_entry, small_entry]}).json()
    # the first fits; the second does not, and the later ADD is not applied either
    assert r["ok"] is True and [x["id"] for x in r["results"]] == ["m1"]
    assert [(x["index"], x["reason"], x["tokens"]) for x in r["not_applied"]] == [
        (1, "budget", 200), (2, "budget", 2),
    ]
    assert r["total_tokens"] == 400
    entries = client.post("/dump", json={"episode_id": "e2"}).json()["entries"]
    assert [e["id"] for e in entries] == ["m1"]
    # a delete always applies and frees the space for what follows it
    r = client.post("/write", json={"episode_id": "e2", "entries": [
        {"op": "delete", "id": "m1"}, over_entry,
    ]}).json()
    assert r["not_applied"] == [] and r["total_tokens"] == 200 and r["freed_tokens"] == 400


def test_update_overwrites_the_charged_text_and_the_local_apply_agrees(client):
    """2026-10-13: UPDATE overwrites. The old text stays on the entry as provenance
    (``history``) but is neither charged nor rendered: a lengthening UPDATE costs only
    the difference, a shortening one always applies and frees tokens, and search results
    carry no earlier version. ``apply_ops_locally`` gives the same numbers."""
    from quarl.memsp.stage2_prompts import charged_text, normalize_entry, solver_view

    long_text = " ".join(f"w{i}" for i in range(10))       # 10 tokens
    too_long = " ".join(f"v{i}" for i in range(13))        # 13 tokens: +3 over a 12 budget
    short = "cat dog bird"                                  # 3 tokens: frees 7
    filler = " ".join(f"n{i}" for i in range(9))           # 9 tokens: fits only after the shortening
    r = client.post("/write", json={"episode_id": "ow", "budget_tokens": 12, "entries": [long_text]}).json()
    assert r["ok"] and r["total_tokens"] == 10
    r = client.post("/write", json={"episode_id": "ow", "entries": [
        {"op": "update", "id": "m1", "text": too_long},
    ]}).json()
    assert r["results"] == [] and r["not_applied"] == [
        {"index": 0, "op": "update", "id": "m1", "reason": "budget", "tokens": 3},
    ]
    r = client.post("/write", json={"episode_id": "ow", "entries": [
        {"op": "update", "id": "m1", "text": short}, filler,
    ]}).json()
    assert r["results"] == [{"op": "update", "id": "m1"}, {"op": "add", "id": "m2"}]
    assert r["freed_tokens"] == 7 and r["total_tokens"] == 12
    dump = client.post("/dump", json={"episode_id": "ow"}).json()
    assert dump["total_tokens"] == 12                      # the superseded text is not charged
    m1 = next(e for e in dump["entries"] if e["id"] == "m1")
    assert [h["fact"] for h in m1["history"]] == [long_text]   # ... but kept as provenance
    assert memory_server.solver_view(m1) == "CURRENT: cat dog bird"
    client.post("/commit", json={"episode_id": "ow"})
    hits = client.post("/search", json={"episode_id": "ow", "queries": ["cat dog"], "topk": 5}).json()["result"][0]
    assert [h["id"] for h in hits] == ["m1"]
    assert "history" not in hits[0] and "SUPERSEDED" not in hits[0]["text"] and "w0" not in hits[0]["text"]

    # the python-side store: same charge, same growth, same freed tokens
    entries = [normalize_entry({"id": "m1", "fact": long_text})]
    _bank, _next, stats = apply_ops_locally(entries, [{"op": "update", "id": "m1", "fact": too_long}], 12, 1, count_tokens=lambda text: len(text.split()))
    assert stats["skipped_budget"] == 1 and stats["op_results"][0]["tokens"] == 3
    bank, next_id, stats = apply_ops_locally(
        entries, [{"op": "update", "id": "m1", "fact": short}, {"op": "add", "fact": filler}], 12, 1, count_tokens=lambda text: len(text.split()),
    )
    assert stats["applied"] == 2 and stats["freed_tokens"] == 7 and next_id == 2
    assert sum(len(charged_text(e).split()) for e in bank) == 12
    assert [h["fact"] for h in bank[0]["history"]] == [long_text]
    assert solver_view(bank[0]) == "CURRENT: cat dog bird"


def test_reconstruction_writes_stay_all_or_nothing(client):
    # a cached memory must never be seeded partially
    r = client.post("/write", json={"episode_id": "e2r", "reconstruction_write": True, "entries": [
        " ".join(["alpha"] * 400), " ".join(["zeta"] * 200),
    ]}).json()
    assert r["ok"] is False and "budget" in r["error"] and r["would_be_tokens"] == 600
    assert client.post("/dump", json={"episode_id": "e2r"}).json()["entries"] == []


def test_an_unapplied_add_does_not_consume_an_id(client):
    oversized = " ".join(["tok"] * 600)
    first = client.post("/write", json={
        "episode_id": "id-rollback", "entries": [oversized, "temporary"],
    }).json()
    assert first["ok"] is True and first["results"] == [] and len(first["not_applied"]) == 2
    accepted = client.post("/write", json={
        "episode_id": "id-rollback", "entries": ["permanent"],
    }).json()
    assert accepted["ok"] is True
    assert accepted["results"][0]["id"] == "m1"


def test_reseeded_explicit_ids_advance_allocator_without_overwriting(client):
    seeded = client.post("/write", json={
        "episode_id": "restored-ids",
        "reconstruction_write": True,
        "entries": [
            {"op": "add", "id": "m1", "text": "Alice moved to Berlin"},
            {"op": "add", "id": "m2", "text": "Alice works at TUM"},
        ],
    }).json()
    assert seeded["ok"] is True

    added = client.post("/write", json={
        "episode_id": "restored-ids",
        "entries": [{"op": "add", "text": "Alice adopted a dog"}],
    }).json()
    assert added["ok"] is True
    assert added["results"][0]["id"] == "m3"

    dump = client.post("/dump", json={"episode_id": "restored-ids"}).json()
    assert [(entry["id"], entry["fact"]) for entry in dump["entries"]] == [
        ("m1", "Alice moved to Berlin"),
        ("m2", "Alice works at TUM"),
        ("m3", "Alice adopted a dog"),
    ]


def test_reseeded_gapped_ids_advance_allocator_to_maximum(client):
    seeded = client.post("/write", json={
        "episode_id": "restored-gapped-ids",
        "reconstruction_write": True,
        "entries": [
            {"op": "add", "id": "m2", "text": "early fact"},
            {"op": "add", "id": "m7", "text": "later fact"},
        ],
    }).json()
    assert seeded["ok"] is True

    added = client.post("/write", json={
        "episode_id": "restored-gapped-ids",
        "entries": [{"op": "add", "text": "new fact"}],
    }).json()
    assert added["ok"] is True
    assert added["results"][0]["id"] == "m8"


def test_reseeded_add_does_not_redirect_sibling_update(client):
    assert client.post("/write", json={
        "episode_id": "restored-add-update",
        "reconstruction_write": True,
        "entries": [
            {"op": "add", "id": "m1", "text": "Alice lives in Berlin"},
            {"op": "add", "id": "m2", "text": "Bob lives in Paris"},
        ],
    }).json()["ok"]

    result = client.post("/write", json={
        "episode_id": "restored-add-update",
        "entries": [
            {"op": "add", "text": "Caroline lives in Rome"},
            {"op": "update", "id": "m1", "text": "Alice moved to Munich"},
        ],
    }).json()
    assert result["ok"] is True
    assert result["results"][0]["id"] == "m3"

    dump = client.post("/dump", json={"episode_id": "restored-add-update"}).json()
    # UPDATE content is always trusted (2026-09-16): the genuinely new fact
    # replaces m1's current text directly, with the old fact preserved in
    # m1's own history rather than split off into a disconnected m4 ADD.
    assert {entry["id"]: entry["fact"] for entry in dump["entries"]} == {
        "m1": "Alice moved to Munich",
        "m2": "Bob lives in Paris",
        "m3": "Caroline lives in Rome",
    }
    m1_history = next(e for e in dump["entries"] if e["id"] == "m1")["history"]
    assert [h["fact"] for h in m1_history] == ["Alice lives in Berlin"]


def test_duplicate_explicit_add_id_rejects_transaction_without_overwrite(client):
    rejected = client.post("/write", json={
        "episode_id": "duplicate-explicit-id",
        "entries": [
            {"op": "add", "id": "m1", "text": "original fact"},
            {"op": "add", "id": "m1", "text": "replacement fact"},
            {"op": "add", "id": "m9", "text": "sibling fact"},
        ],
        "reconstruction_write": True,
    }).json()
    assert rejected["ok"] is False
    assert "duplicate id" in rejected["error"]

    dump = client.post("/dump", json={"episode_id": "duplicate-explicit-id"}).json()
    assert dump["entries"] == []


def test_explicit_add_ids_are_reconstruction_only_and_require_empty_store(client):
    live = client.post("/write", json={
        "episode_id": "explicit-id-guard",
        "entries": [{"op": "add", "id": "m7", "text": "hidden replacement"}],
    }).json()
    assert live["ok"] is False
    assert "reconstruction-only" in live["error"]

    assert client.post("/write", json={
        "episode_id": "explicit-id-guard",
        "entries": ["ordinary live fact"],
    }).json()["ok"]
    incremental_restore = client.post("/write", json={
        "episode_id": "explicit-id-guard",
        "entries": [{"op": "add", "id": "m9", "text": "late seed"}],
        "reconstruction_write": True,
    }).json()
    assert incremental_restore["ok"] is False
    assert "empty reconstruction store" in incremental_restore["error"]
    dump = client.post("/dump", json={"episode_id": "explicit-id-guard"}).json()
    assert [entry["fact"] for entry in dump["entries"]] == ["ordinary live fact"]


@pytest.mark.parametrize("entry_id", ["m0", "m01", "M1", "m-1", "memory1", " m1"])
def test_noncanonical_explicit_memory_ids_are_rejected(client, entry_id):
    response = client.post("/write", json={
        "episode_id": f"invalid-id-{entry_id}",
        "entries": [{"op": "add", "id": entry_id, "text": "fact"}],
        "reconstruction_write": True,
    })
    assert response.status_code == 200
    assert response.json()["ok"] is False


def test_unknown_edit_target_is_skipped_not_the_whole_transaction(client):
    # Changed 2026-09-02: an unknown UPDATE/DELETE target id used to reject
    # the WHOLE transaction -- see drop_invalid_target_ops's docstring in
    # stage2_prompts.py for the measured impact (round 6: writer op-kind
    # share 98-100% ADD / ~0% DELETE / 0-2% UPDATE at every step of every
    # arm, including the untrained step-0 base checkpoint). This now
    # follows the same individual-skip precedent already used for a
    # near-duplicate ADD: drop only the offending op, apply the rest.
    result = client.post("/write", json={
        "episode_id": "unknown-atomic",
        "entries": [
            {"op": "add", "text": "must survive"},
            {"op": "delete", "id": "m999"},
        ],
    }).json()
    assert result["ok"] is True
    assert result["bad_target_ids_skipped"] == [
        {"op": "delete", "id": "m999", "reason": "unknown_id"}
    ]
    dump = client.post("/dump", json={"episode_id": "unknown-atomic"}).json()
    assert [e["fact"] for e in dump["entries"]] == ["must survive"]


def test_write_never_silently_drops_a_near_duplicate_add(client):
    # 2026-09-08: the near-duplicate (Jaccard>=0.7) ADD gate is removed. It
    # used to convert a matching op into a silent no-op within a transaction
    # whose writer reward is computed as a whole, with no signal to the
    # writer about which op vanished or why -- every op the writer emits is
    # now applied exactly as written, live or reconstructed alike; duplicate
    # content is charged (or, for a reduction, credited) through
    # writer_exact_duplicate_penalty/writer_consolidation_credit in
    # memsp_ray_trainer.py instead of being pre-empted here.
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
    assert "near_duplicates_skipped" not in result
    dump = client.post("/dump", json={"episode_id": "dup1"}).json()
    assert len(dump["entries"]) == 3
    facts = {e["fact"] for e in dump["entries"]}
    assert "Sam thanked Evan for support and mentioned it means a lot to him" in facts
    assert "Evan suggested going hiking together next weekend" in facts


def test_write_accepts_update_of_near_duplicate_content(client):
    client.post("/write", json={
        "episode_id": "dup2",
        "entries": [{"op": "add", "text": "Sam started a new diet and exercise routine last Monday"}],
    })
    accepted = client.post("/write", json={
        "episode_id": "dup2",
        "entries": [{
            "op": "update", "id": "m1", "text": "Sam started a new diet and exercise routine last Monday and it's made a huge difference",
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


def test_search_ranks_source_ledger_in_an_independent_quota(client):
    written = client.post("/write", json={
        "episode_id": "tiered-ledger",
        "reconstruction_write": True,
        "entries": [
            {"op": "add", "id": "m1", "text": "Alice adopted a cat"},
            {"op": "add", "id": "m2", "text": "Alice likes tea"},
            {
                "op": "add", "id": "m3",
                "text": "Alice said she adopted a cat named Whiskers",
                "storage_kind": "lossless_source_ledger",
            },
            {
                "op": "add", "id": "m4", "text": "Alice greeted Bob",
                "storage_kind": "lossless_source_ledger",
            },
        ],
    }).json()
    assert written["ok"] is True
    assert client.post("/commit", json={"episode_id": "tiered-ledger"}).json()["ok"]

    hits = client.post("/search", json={
        "episode_id": "tiered-ledger",
        "queries": ["cat Whiskers"],
        "topk": 1,
        "source_ledger_topk": 1,
    }).json()["result"][0]

    assert [hit["id"] for hit in hits] == ["m1", "m3"]
    assert all("storage_kind" not in hit["text"] for hit in hits)

    semantic_only = client.post("/search", json={
        "episode_id": "tiered-ledger",
        "queries": ["cat Whiskers"],
        "topk": 4,
        "source_ledger_topk": 0,
    }).json()["result"][0]
    assert [hit["id"] for hit in semantic_only] == ["m1"]


def test_store_identity_and_revision_are_visible_and_stable_after_commit(client):
    written = client.post("/write", json={
        "episode_id": "observable-state", "entries": ["Alice moved to Berlin"],
    }).json()
    assert written["ok"] is True
    assert written["revision"] == 1
    assert written["n_entries"] == 1
    assert written["committed"] is False
    assert written["store_id"]

    committed = client.post("/commit", json={"episode_id": "observable-state"}).json()
    searched = client.post("/search", json={
        "episode_id": "observable-state", "queries": ["Alice Berlin"],
    }).json()
    dumped = client.post("/dump", json={"episode_id": "observable-state"}).json()
    for response in (committed, searched, dumped):
        assert response["store_id"] == written["store_id"]
        assert response["revision"] == 1
        assert response["n_entries"] == 1
        assert response["committed"] is True


def test_status_detects_allocator_cursor_behind_stored_ids(client):
    assert client.post("/write", json={
        "episode_id": "allocator-invariant",
        "reconstruction_write": True,
        "entries": [{"op": "add", "id": "m7", "text": "restored fact"}],
    }).json()["ok"]
    # Simulate the exact historical defect: restored IDs exist but the
    # allocator still believes none have been assigned. This must be visible
    # immediately at a health/audit boundary, never wait for a later ADD.
    memory_server._stores["allocator-invariant"]._next_id = 0
    with pytest.raises(RuntimeError, match="allocator is behind stored ids"):
        client.get("/status")


def test_lifecycle_token_must_be_exact_canonical_identity(client):
    written = client.post("/write", json={
        "episode_id": "strict-store-id", "entries": ["fact"],
    }).json()
    response = client.post("/commit", json={
        "episode_id": "strict-store-id",
        "store_id": written["store_id"] + "suffix",
    })
    assert response.status_code == 422


def test_stale_lifecycle_token_cannot_touch_recreated_episode(client):
    first = client.post("/write", json={
        "episode_id": "recreated", "entries": ["old fact"],
    }).json()
    old_store_id = first["store_id"]
    assert client.post("/reset", json={
        "episode_id": "recreated", "store_id": old_store_id,
    }).json()["ok"]

    second = client.post("/write", json={
        "episode_id": "recreated", "entries": ["new fact"],
    }).json()
    assert second["store_id"] != old_store_id

    stale_calls = [
        ("/write", {"episode_id": "recreated", "store_id": old_store_id,
                    "entries": ["stale writer fact"]}),
        ("/commit", {"episode_id": "recreated", "store_id": old_store_id}),
        ("/dump", {"episode_id": "recreated", "store_id": old_store_id}),
        ("/search", {"episode_id": "recreated", "store_id": old_store_id,
                     "queries": ["fact"]}),
        ("/reset", {"episode_id": "recreated", "store_id": old_store_id}),
    ]
    for endpoint, payload in stale_calls:
        assert client.post(endpoint, json=payload).status_code == 409

    dump = client.post("/dump", json={
        "episode_id": "recreated", "store_id": second["store_id"],
    }).json()
    assert [entry["fact"] for entry in dump["entries"]] == ["new fact"]


def test_search_uses_one_entry_snapshot_if_store_pointer_changes_mid_request(client, monkeypatch):
    assert client.post("/write", json={
        "episode_id": "snapshot-search",
        "entries": ["Alice owns a red bicycle", "Alice adopted a blue parrot"],
    }).json()["ok"]
    assert client.post("/commit", json={"episode_id": "snapshot-search"}).json()["ok"]

    store = memory_server._stores["snapshot-search"]
    original_solver_view = memory_server.solver_view
    swapped = False

    def swap_pointer_after_snapshot(entry):
        nonlocal swapped
        if not swapped:
            swapped = True
            store.entries = {
                "m9": memory_server.normalize_entry({
                    "id": "m9", "text": "replacement from another lifecycle",
                })
            }
        return original_solver_view(entry)

    monkeypatch.setattr(memory_server, "solver_view", swap_pointer_after_snapshot)
    response = client.post("/search", json={
        "episode_id": "snapshot-search", "queries": ["Alice"], "topk": 5,
    })
    assert response.status_code == 200
    assert {entry["id"] for entry in response.json()["result"][0]} == {"m1", "m2"}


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
    unknown = client.post("/search", json={
        "episode_id": "search-safe", "queries": ["unrelated-zebra-token"], "topk": 3
    })
    assert unknown.status_code == 404


def test_update_delete_ops(client):
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "add", "text": "Alice lives in Berlin"}]}).json()
    eid = r["results"][0]["id"]
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "update", "id": eid, "text": "Alice lives in Munich"}]}).json()
    assert r["ok"] is True
    # UPDATE content is always trusted (2026-09-16): applied in place, not
    # redirected to a fresh ADD.
    assert r["results"][0]["op"] == "update"
    assert r["results"][0]["id"] == eid
    d = client.post("/dump", json={"episode_id": "e4"}).json()
    assert [entry["fact"] for entry in d["entries"]] == ["Alice lives in Munich"]
    assert [h["fact"] for h in d["entries"][0]["history"]] == ["Alice lives in Berlin"]
    r = client.post("/write", json={"episode_id": "e4", "entries": [{"op": "delete", "id": eid}]}).json()
    assert r["ok"] is True
    remaining = client.post("/dump", json={"episode_id": "e4"}).json()["entries"]
    assert remaining == []
    # bad ops
    assert client.post("/write", json={"episode_id": "e4", "entries": [{"op": "update", "id": "nope", "text": "x"}]}).json()["ok"] is False


def test_delete_without_absorbed_into_is_unchanged_hard_delete(client):
    seeded = client.post("/write", json={
        "episode_id": "plain-delete-e1",
        "entries": [{"op": "add", "text": "exact duplicate restatement"}],
    }).json()
    only_id = seeded["results"][0]["id"]
    r = client.post("/write", json={
        "episode_id": "plain-delete-e1",
        "entries": [{"op": "delete", "id": only_id}],
    }).json()
    assert r["ok"] is True
    assert "absorbed_into" not in r["results"][0]
    dump = client.post("/dump", json={"episode_id": "plain-delete-e1"}).json()
    assert dump["entries"] == []


def test_write_rejects_derive_consolidate_era_fields_with_clear_error(client):
    # Regression: a raw WriteEntry payload carrying a field the schema no
    # longer accepts (derive/consolidate were removed 2026-08-31) must be
    # rejected, not silently accepted -- catches a schema/prompt drift, the
    # same class of bug that crashed 3 real inference audits when a
    # reconstruction boundary spread a stale-field entry into /write
    # instead of going through `entry_to_add_seed_op`.
    r = client.post("/write", json={
        "episode_id": "stale-fields-e1",
        "entries": [{
            "op": "add", "text": "Alice moved to Berlin",
            "derived_from": ["m2", "m3"],
        }],
    })
    assert r.status_code == 422


def test_update_applies_as_written_even_across_people(client):
    """2026-10-01: every UPDATE is applied exactly as written (no name guard that
    silently stored a disjoint-name UPDATE as a new ADD); the old text becomes a
    superseded earlier version."""
    episode = "update-as-written"
    created = client.post("/write", json={
        "episode_id": episode,
        "entries": [{"op": "add", "text": "Caroline joined a support group"}],
    }).json()
    target = created["results"][0]["id"]
    result = client.post("/write", json={
        "episode_id": episode,
        "entries": [{
            "op": "update", "id": target, "text": "Melanie plans to swim with the kids",
        }],
    }).json()
    assert result["ok"] is True
    assert result["results"] == [{"op": "update", "id": target}]
    entries = client.post("/dump", json={"episode_id": episode}).json()["entries"]
    assert [entry["fact"] for entry in entries] == ["Melanie plans to swim with the kids"]
    assert [(h["fact"], h["status"]) for h in entries[0]["history"]] == [
        ("Caroline joined a support group", "superseded"),
    ]


def test_update_kind_field_is_rejected(client):
    created = client.post("/write", json={
        "episode_id": "no-update-kind",
        "entries": [{"op": "add", "text": "Ava has 2 cats"}],
    }).json()
    target = created["results"][0]["id"]
    r = client.post("/write", json={
        "episode_id": "no-update-kind",
        "entries": [{
            "op": "update", "id": target, "update_kind": "correction", "text": "Ava has 3 cats",
        }],
    })
    assert r.status_code == 422


def test_server_and_local_replay_keep_identical_ids_and_state(client):
    """Guard parity between live training writes and prefix-cache replay."""
    batches = [
        [
            {"op": "add", "text": "Alice moved to Berlin"},
            {"op": "add", "text": "Bob works in Paris"},
        ],
        [{"op": "update", "id": "m1", "text": "Alice moved to Munich"}],
        [
            {"op": "delete", "id": "m2"},
            {"op": "add", "text": "Caroline lives in Rome"},
        ],
        [{"op": "add", "text": "David studies in London"}],
    ]
    local_entries, next_id = [], 0
    for ops in batches:
        written = client.post("/write", json={
            "episode_id": "server-local-parity",
            "entries": ops,
            "budget_tokens": 200,
        }).json()
        assert written["ok"] is True
        local_entries, next_id, stats = apply_ops_locally(
            local_entries,
            ops,
            budget_tokens=200,
            next_id_start=next_id,
            count_tokens=lambda text: len(text.split()),
        )
        assert stats["transaction_rejected"] == 0
        dumped = client.post("/dump", json={
            "episode_id": "server-local-parity",
        }).json()
        assert dumped["entries"] == local_entries
        assert memory_server._stores["server-local-parity"]._next_id == next_id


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
    update = client.post("/write", json={
        "episode_id": "lineage-update",
        "entries": [{"op": "update", "id": eid, "text": new}],
    }).json()
    assert update["ok"]
    # UPDATE content is always trusted (2026-09-16): applied in place under
    # the same id, carrying only the NEW text's own provenance -- the OLD
    # fact's provenance moves into history, never unioned into the live entry.
    assert update["results"][0]["op"] == "update"
    assert update["results"][0]["id"] == eid
    entries = client.post("/dump", json={"episode_id": "lineage-update"}).json()["entries"]
    assert [entry["source_span_ids"] for entry in entries] == [["s2:4"]]
    assert [entry["fact"] for entry in entries] == [
        "Alice moved from Berlin to Munich."
    ]
    assert [h["fact"] for h in entries[0]["history"]] == ["Alice lived in Berlin."]
    assert [h["source_span_ids"] for h in entries[0]["history"]] == [["s1:3"]]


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


def test_correction_is_an_ordinary_update_with_superseded_history(client):
    result = client.post("/write", json={
        "episode_id": "correction", "budget_tokens": 128,
        "entries": [{"op": "add", "fact": "Alice lives in Berlin."}],
    }).json()
    eid = result["results"][0]["id"]
    correction = client.post("/write", json={
        "episode_id": "correction", "entries": [{
            "op": "update", "id": eid, "fact": "Alice has always lived in Munich.",
        }],
    }).json()
    assert correction["ok"]
    assert correction["results"][0] == {"op": "update", "id": eid}
    entries = client.post("/dump", json={"episode_id": "correction"}).json()["entries"]
    assert [entry["fact"] for entry in entries] == ["Alice has always lived in Munich."]
    assert [(h["fact"], h["status"]) for h in entries[0]["history"]] == [
        ("Alice lives in Berlin.", "superseded"),
    ]


def test_per_episode_budget_override(client):
    r = client.post("/write", json={"episode_id": "e5", "budget_tokens": 5, "entries": ["one two three four five six"]}).json()
    assert r["ok"] is True and r["results"] == [] and r["not_applied"][0]["reason"] == "budget"
    r = client.post("/write", json={"episode_id": "e5", "entries": ["one two three"]}).json()
    assert r["ok"] is True and r["budget_tokens"] == 5 and r["not_applied"] == []


def test_reset(client):
    client.post("/write", json={"episode_id": "e6", "entries": ["x"]})
    client.post("/commit", json={"episode_id": "e6"})
    client.post("/reset", json={"episode_id": "e6"})
    r = client.post("/write", json={"episode_id": "e6", "entries": ["fresh"]}).json()
    assert r["ok"] is True


def test_reset_requires_exact_episode_and_cannot_clear_everything_by_omission(client):
    assert client.post("/write", json={
        "episode_id": "must-survive", "entries": ["important fact"],
    }).json()["ok"]
    response = client.post("/reset", json={})
    assert response.status_code == 422
    assert client.post("/dump", json={"episode_id": "must-survive"}).json()["n_entries"] == 1


def test_unknown_and_uncommitted_search_fail_closed(client):
    assert client.post("/search", json={
        "episode_id": "missing", "queries": ["anything"],
    }).status_code == 404
    assert client.post("/commit", json={"episode_id": "missing"}).status_code == 404

    assert client.post("/write", json={
        "episode_id": "not-yet-committed", "entries": ["Alice moved"],
    }).json()["ok"]
    assert client.post("/search", json={
        "episode_id": "not-yet-committed", "queries": ["Alice"],
    }).status_code == 409


def test_existing_episode_rejects_silent_budget_change(client):
    first = client.post("/write", json={
        "episode_id": "budget-identity", "budget_tokens": 20, "entries": ["one two"],
    }).json()
    assert first["ok"] is True
    changed = client.post("/write", json={
        "episode_id": "budget-identity", "budget_tokens": 30, "entries": ["three four"],
    }).json()
    assert changed["ok"] is False
    assert "budget mismatch" in changed["error"]
    dump = client.post("/dump", json={"episode_id": "budget-identity"}).json()
    assert dump["budget_tokens"] == 20
    assert [entry["fact"] for entry in dump["entries"]] == ["one two"]


def test_conflicting_content_fields_still_rejects_atomically(client):
    # Conflicting fact/text is a schema-level content error, not a
    # target-id error -- unlike the repeated-target case below, this is
    # unchanged by the 2026-09-02 fix and still hard-rejects.
    conflicting = client.post("/write", json={
        "episode_id": "conflicting-content",
        "entries": [{"op": "add", "fact": "Alice moved", "text": "Bob moved"}],
    }).json()
    assert conflicting["ok"] is False
    assert client.post("/dump", json={"episode_id": "conflicting-content"}).json()["entries"] == []


def test_update_then_delete_of_the_same_still_live_id_both_apply(client):
    # 2026-09-17: touching "m1" twice while it stays live is not inherently
    # broken -- ops apply strictly in order against the same mutating
    # store, so an UPDATE followed by a DELETE of the same id is just a
    # normal sequential edit (update it, then remove it), not a conflict.
    # Removed the old whole-op-skip ("conflicting_target_id") per explicit
    # user direction against a hand-crafted rule with no real consequence
    # behind it -- a hard-crafted rejection with no technical grounding,
    # since this sequence was never actually ambiguous or unsafe.
    assert client.post("/write", json={
        "episode_id": "repeated-target", "entries": ["original"],
    }).json()["ok"]
    repeated = client.post("/write", json={
        "episode_id": "repeated-target",
        "entries": [
            {"op": "update", "id": "m1", "text": "first update"},
            {"op": "delete", "id": "m1"},
        ],
    }).json()
    assert repeated["ok"] is True
    assert repeated["bad_target_ids_skipped"] == []
    dump = client.post("/dump", json={"episode_id": "repeated-target"}).json()
    assert dump["entries"] == []


def test_op_targeting_an_already_deleted_id_is_skipped_not_crashed(client):
    # The one genuinely unaddressable case: a LATER op naming an id THIS
    # same transaction already deleted. That id is now truly gone -- skip
    # only that op (same "unknown_id" reason as an invented id), never
    # crash the whole write.
    assert client.post("/write", json={
        "episode_id": "delete-then-touch", "entries": ["original"],
    }).json()["ok"]
    result = client.post("/write", json={
        "episode_id": "delete-then-touch",
        "entries": [
            {"op": "delete", "id": "m1"},
            {"op": "update", "id": "m1", "text": "too late, m1 is gone"},
        ],
    }).json()
    assert result["ok"] is True
    assert result["bad_target_ids_skipped"] == [
        {"op": "update", "id": "m1", "reason": "unknown_id"}
    ]
    dump = client.post("/dump", json={"episode_id": "delete-then-touch"}).json()
    assert dump["entries"] == []


@pytest.mark.parametrize("field,value", [
    ("backend", "typo"),
    ("topk", 0),
    ("min_score", -0.01),
    ("dense_weight", 1.01),
    ("dense_query_prefix", "x" * 257),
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
        "retrieve: Alice's job": [1.0, 0.0],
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


def test_dense_query_prefix_is_applied_only_to_encoder_query(client, monkeypatch):
    encoder = _FakeDenseEncoder()
    encoded = []
    original_encode = encoder.encode

    def capture(texts):
        encoded.extend(texts)
        return original_encode(texts)

    encoder.encode = capture
    monkeypatch.setattr(memory_server, "_dense_encoder", encoder)
    client.post("/write", json={
        "episode_id": "dense-prefix",
        "entries": ["Alice works at Acme Corp as a software engineer"],
    })
    client.post("/commit", json={"episode_id": "dense-prefix"})

    hits = client.post("/search", json={
        "episode_id": "dense-prefix",
        "queries": ["Alice's job"],
        "backend": "dense",
        "dense_query_prefix": "retrieve: ",
    }).json()["result"][0]

    assert len(hits) == 1
    assert "retrieve: Alice's job" in encoded


def test_hybrid_dense_weight_changes_ranking_and_half_preserves_old_scale(client, monkeypatch):
    monkeypatch.setattr(memory_server, "_dense_encoder", _FakeDenseEncoder())
    client.post("/write", json={
        "episode_id": "hybrid-weight",
        "entries": [
            "Alice works at Acme Corp as a software engineer",
            "Bob enjoys eating pizza on weekends",
        ],
    })
    client.post("/commit", json={"episode_id": "hybrid-weight"})

    dense_only = client.post("/search", json={
        "episode_id": "hybrid-weight",
        "queries": ["Alice's job"],
        "backend": "hybrid",
        "dense_weight": 1.0,
        "return_scores": True,
    }).json()["result"][0]
    half = client.post("/search", json={
        "episode_id": "hybrid-weight",
        "queries": ["Alice's job"],
        "backend": "hybrid",
        "dense_weight": 0.5,
        "return_scores": True,
    }).json()["result"][0]

    assert dense_only[0]["document"]["fact"].startswith("Alice")
    # Equal weighting retains the historical normalized-sum score range.
    assert half[0]["score"] == pytest.approx(1.0)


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


def test_write_does_not_apply_an_entry_too_large_for_dense_encoder(client, monkeypatch):
    # Regression test: before this fix, an oversized entry was accepted at
    # write time (only the *total* store budget was checked, using the
    # trainer's Qwen tokenizer, not the dense encoder's own tokenizer/limit)
    # and only failed much later inside an unrelated solver trajectory's
    # /search call -- misattributing a writer mistake as a search-time crash.
    monkeypatch.setattr(memory_server, "_dense_encoder", _FixedMaxPositionsDenseEncoder())
    huge_entry = " ".join(["tok"] * 600)  # 600 "tokens" > the fake encoder's 512 max
    r = client.post("/write", json={
        "episode_id": "dense-oversized", "entries": [huge_entry, "a short fact"], "budget_tokens": 4096,
    }).json()
    # 2026-10-12: only that operation is not applied; its sibling is
    assert r["ok"] is True and [x["id"] for x in r["results"]] == ["m1"]
    assert r["not_applied"][0]["reason"] == "entry_limit" and r["not_applied"][0]["index"] == 0
    d = client.post("/dump", json={"episode_id": "dense-oversized"}).json()
    assert [e["fact"] for e in d["entries"]] == ["a short fact"]
    # seeding a cached memory with such an entry still fails as a whole
    r = client.post("/write", json={
        "episode_id": "dense-oversized-seed", "entries": [huge_entry], "budget_tokens": 4096,
        "reconstruction_write": True,
    }).json()
    assert r["ok"] is False and r["error"] == "entry too large for dense encoder"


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
    # legal-per-op-schema transaction should never do that). The no-crash
    # guarantee is the point of this test and is unchanged by the
    # 2026-09-02 fix; the transaction's outcome changed from a hard reject
    # to a partial success, since "m1" is invented within this same
    # transaction and so isn't addressable yet when the delete runs --
    # exactly the unknown-target-id case that fix now skips instead of
    # voiding the whole response (the ADD still applies).
    monkeypatch.setattr(memory_server, "_dense_encoder", _FixedMaxPositionsDenseEncoder())
    r = client.post("/write", json={
        "episode_id": "add-then-delete-same-id",
        "entries": [
            {"op": "add", "id": "m1", "text": "temporary fact", "source_span_ids": ["s1:1"]},
            {"op": "delete", "id": "m1"},
        ],
        "budget_tokens": 4096,
        "reconstruction_write": True,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["bad_target_ids_skipped"] == [
        {"op": "delete", "id": "m1", "reason": "unknown_id"}
    ]
    d = client.post("/dump", json={"episode_id": "add-then-delete-same-id"}).json()
    assert [e["fact"] for e in d["entries"]] == ["temporary fact"]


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


def test_text_embedding_cache_embeds_identical_prefix_text_once_across_stores(monkeypatch):
    """2026-10-14: the per-store cache re-embedded every inherited prefix entry once per
    branch store and once per episode; a text-keyed process-wide cache embeds it once."""
    from quarl.tool import memory_server as ms

    calls = []

    class FakeEncoder:
        supports_document_chunking = False

        def encode(self, texts):
            calls.append(list(texts))
            return [[float(len(t)), 1.0] for t in texts]

    monkeypatch.setattr(ms, "_dense_encoder", FakeEncoder())
    monkeypatch.setattr(ms, "_TEXT_EMBEDDING_CACHE", type(ms._TEXT_EMBEDDING_CACHE)())
    monkeypatch.setattr(ms, "_text_embedding_stats", {"hits": 0, "misses": 0})
    prefix = ["Ilse adopted a greyhound named Pip", "Tomas repaired his sailboat"]
    branch_a, branch_b = ms.EpisodeStore(500), ms.EpisodeStore(500)
    out_a = ms._cached_entry_embeddings(branch_a, ["m1", "m2"], prefix)
    out_b = ms._cached_entry_embeddings(branch_b, ["m1", "m2"], prefix)
    assert len(calls) == 1 and calls[0] == prefix, "the second store must not re-embed the shared prefix"
    assert [c[0].tolist() for c in out_a] == [c[0].tolist() for c in out_b]
    # a changed text in one store is embedded again, once, and the other store keeps its vector
    ms._cached_entry_embeddings(branch_a, ["m1", "m2"], [prefix[0], "Tomas sold his sailboat"])
    assert len(calls) == 2 and calls[1] == ["Tomas sold his sailboat"]
    ms._cached_entry_embeddings(branch_b, ["m1", "m2"], [prefix[0], "Tomas sold his sailboat"])
    assert len(calls) == 2, "the changed text is already in the process-wide cache"
    assert ms._text_embedding_stats["hits"] == 3 and ms._text_embedding_stats["misses"] == 3
    # the LRU bound holds
    monkeypatch.setattr(ms, "_TEXT_EMBEDDING_CACHE_MAX", 2)
    ms._cached_entry_embeddings(ms.EpisodeStore(500), ["m1", "m2", "m3"], ["a", "b", "c"])
    assert len(ms._TEXT_EMBEDDING_CACHE) == 2
