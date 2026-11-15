from concurrent.futures import ThreadPoolExecutor

import quarl.tool.memory_server as ms


class Encoder:
    def __init__(self, offset=0):
        self.calls = []
        self.offset = offset

    def encode(self, texts):
        self.calls.extend(texts)
        return [[len(t) + self.offset, 1.0] for t in texts]


def test_exact_queries_reuse_embeddings_and_prefixes_remain_distinct(monkeypatch):
    encoder = Encoder()
    monkeypatch.setattr(ms, "_dense_encoder", encoder)
    assert ms._cached_query_embedding("job") == [3, 1.0]
    assert ms._cached_query_embedding("job") == [3, 1.0]
    assert ms._cached_query_embedding("retrieve: job") == [13, 1.0]
    assert encoder.calls == ["job", "retrieve: job"]


def test_encoder_replacement_cannot_reuse_previous_vectors(monkeypatch):
    monkeypatch.setattr(ms, "_dense_encoder", Encoder())
    assert ms._cached_query_embedding("job") == [3, 1.0]
    monkeypatch.setattr(ms, "_dense_encoder", Encoder(10))
    assert ms._cached_query_embedding("job") == [13, 1.0]


def test_lru_is_bounded_and_zero_disables_retention(monkeypatch):
    encoder = Encoder()
    monkeypatch.setattr(ms, "_dense_encoder", encoder)
    monkeypatch.setattr(ms, "_QUERY_EMBEDDING_CACHE_MAX", 2)
    for text in ["a", "b", "a", "c", "b"]:
        ms._cached_query_embedding(text)
    assert encoder.calls == ["a", "b", "c", "b"]
    assert len(ms._QUERY_EMBEDDING_CACHE) == 2
    monkeypatch.setattr(ms, "_dense_encoder", Encoder())
    monkeypatch.setattr(ms, "_QUERY_EMBEDDING_CACHE_MAX", 0)
    ms._cached_query_embedding("a")
    ms._cached_query_embedding("a")
    assert ms._dense_encoder.calls == ["a", "a"]


def test_concurrent_queries_preserve_vectors_and_bound(monkeypatch):
    monkeypatch.setattr(ms, "_dense_encoder", Encoder())
    monkeypatch.setattr(ms, "_QUERY_EMBEDDING_CACHE_MAX", 2)
    texts = ["a", "bb", "ccc"] * 20
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(ms._cached_query_embedding, texts)) == [[len(t), 1.0] for t in texts]
    assert len(ms._QUERY_EMBEDDING_CACHE) <= 2
