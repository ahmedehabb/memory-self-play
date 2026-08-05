"""Per-episode memory store server for MemSP (plan M2.1).

Fork of examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py,
with the global wiki corpus replaced by per-episode namespaced stores.

Endpoints:
  POST /write   {episode_id, entries[], budget_tokens?}  - append/update/delete entries;
                 rejects if the store would exceed the token budget B, or is committed.
  POST /commit  {episode_id}                             - freeze the store. Further writes
                 are rejected: this mechanically enforces the temporal firewall (risk #3).
  POST /search  {episode_id, queries[], topk?}           - BM25 over the episode's entries.
  POST /dump    {episode_id}                              - full memory (for the sufficiency judge).
  POST /reset   {episode_id?}                             - clear one episode, or all.
  GET  /status

Entries may be plain strings (op=add) or {op: add|update|delete, id?, text?} —
the op schema is what stage 2 (M6) uses for incremental memory maintenance.

Token counting uses a HF tokenizer when --tokenizer is given, else whitespace tokens.
The count must match what the trainer uses for the size penalty; keep them in sync.
"""

import argparse
import re
import threading
from typing import Dict, List, Literal, Optional, Union

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from quarl.memsp.stage2_prompts import (
    charged_text, merge_structured_entry, normalize_entry, solver_view,
)

_WORD_RE = re.compile(r"\S+")

_tokenizer = None  # set in __main__ when --tokenizer is given
_tokenizer_name = None


def count_tokens(text: str) -> int:
    if _tokenizer is not None:
        return len(_tokenizer.encode(text, add_special_tokens=False))
    return len(_WORD_RE.findall(text))


def _bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _bm25_document_tokens(text: str, has_timestamp: bool = False) -> List[str]:
    """Expose machine-readable provenance through natural date vocabulary."""
    tokens = _bm25_tokenize(text)
    if has_timestamp or "source_sessions" in tokens:
        tokens.extend(["source", "session", "sessions", "timestamp", "date",
                       "conversation", "recorded", "recording"])
    return tokens


# Offline audit of step40 val memory banks (w3_reference/w3_no_gate_q, 2026-08-03)
# found 288-356 entry pairs per run at token-Jaccard >=0.35 -- e.g. "Sam thanked
# Evan for his support and mentioned it means a lot to him" (m38) restated near-
# verbatim three steps later as a separate entry (m56, Jaccard 0.93) -- despite
# the writer prompt already instructing ADD-only-if-truly-new. A prompt
# instruction alone was not sufficient; this is a hard gate at the same layer
# as the existing budget/dense-entry-limit checks. Threshold 0.7 is deliberately
# above the observed 0.35-0.95 near-duplicate band's low end (many genuinely
# distinct-but-topically-related facts, e.g. two different photos of "a lake
# with a mountain in the background", sit at 0.6-0.69) to avoid rejecting
# legitimately new information that merely shares vocabulary.
NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.7


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class EpisodeStore:
    def __init__(self, budget_tokens: int):
        self.budget_tokens = budget_tokens
        self.entries: Dict[str, dict] = {}  # structured, insertion-ordered
        self.committed = False
        self._next_id = 0
        # Per-entry-id dense-embedding cache, keyed on the exact solver_view
        # text last embedded. Without this, dense/hybrid search re-embeds the
        # entire bank on every call -- fine for a small local encoder, but
        # unusable latency/cost against an API-based encoder (OpenAI) once
        # bank size and search volume both grow. Only entries whose text
        # actually changed since the last search need re-embedding.
        self.dense_cache: Dict[str, tuple] = {}  # id -> (text, embedding)
        # /search runs as a sync FastAPI route, which Starlette executes in a
        # threadpool -- concurrent requests for the SAME episode_id (e.g.
        # parallel writer/solver branches) can genuinely overlap. Reads of
        # store.entries were already safe (plain reference reads under the
        # GIL), but dense_cache is now read-check-written here, which is not.
        # A dedicated per-store lock (not the module-level _lock used by
        # write/commit/reset) avoids serializing every episode's searches, and
        # every other store's writes, behind one search's embedding-API call.
        self.cache_lock = threading.Lock()

    def new_id(self) -> str:
        self._next_id += 1
        return f"m{self._next_id}"

    def total_tokens(self) -> int:
        return sum(count_tokens(charged_text(e)) for e in self.entries.values())


class WriteEntry(BaseModel):
    op: str = "add"  # add | update | delete
    id: Optional[str] = None
    text: Optional[str] = None
    fact: Optional[str] = None
    source_sessions: List[dict] = []
    source_span_ids: List[str] = []
    history: List[dict] = []
    update_kind: str = "progression"


class WriteRequest(BaseModel):
    episode_id: str
    entries: List[Union[str, WriteEntry]]
    budget_tokens: Optional[int] = None  # only honored on the episode's first write
    # The near-duplicate ADD gate shapes a LIVE writer's behavior (discourage it from
    # creating new restatements); it must not apply when bulk-reseeding an episode with
    # a memory state that was already legitimately built and accepted elsewhere (e.g.
    # streaming validation reconstructing a trained writer's final memory bank in one
    # transaction) -- that reseed is replaying accepted history, not generating content
    # that needs behavioral shaping, and a false-positive rejection there is a hard
    # crash, not a learning signal anyone benefits from.
    skip_near_duplicate_check: bool = False
    # Distinct from skip_near_duplicate_check above: that flag exists for bulk
    # reconstruction of already-accepted state (see its docstring) and must
    # never apply to a live writer commit. This flag is the opposite case --
    # an explicit, arm-scoped experimental control letting a specific training
    # run's LIVE writer commits skip the gate on purpose, to isolate the
    # gate's own causal contribution from the other reward/config changes
    # bundled with it (2026-08-04 gate-vs-antipattern-4-fix disentangling).
    # Defaults to False (gate active) for every arm that doesn't explicitly
    # opt out.
    near_duplicate_gate_disabled: bool = False


class EpisodeRequest(BaseModel):
    episode_id: str


class ResetRequest(BaseModel):
    episode_id: Optional[str] = None


class SearchRequest(BaseModel):
    episode_id: str
    queries: List[str]
    topk: int = Field(default=3, gt=0)
    return_scores: bool = False
    backend: Literal["bm25", "dense", "hybrid"] = "bm25"
    # dense/hybrid only: minimum similarity score an entry must clear to be
    # eligible for top-k ranking. Unlike bm25 (already gated on lexical
    # token overlap before ranking, see `eligible` below), dense/hybrid had
    # no floor at all -- every stored entry was eligible regardless of
    # relevance, so an irrelevant-but-syntactically-valid query always got
    # some memory back. Default 0.0 is an exact no-op in the ranking code;
    # negative thresholds are rejected.
    min_score: float = Field(default=0.0, ge=0.0)


class DenseEncoder:
    """Optional small HF encoder for per-episode dense/hybrid retrieval."""

    def __init__(self, model_path: str, device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device).eval()
        self.max_positions = int(getattr(self.model.config, "max_position_embeddings", 0) or 0)
        # Long memory entries include environment-owned UPDATE history. Blaming
        # the writer when that rendered document crosses the encoder limit is
        # incorrect; embed every token in bounded overlapping chunks instead.
        self.supports_document_chunking = bool(self.max_positions)
        # HF "fast" (Rust-backed) tokenizers are not safe to call concurrently
        # on the same instance -- distinct requests for distinct episodes each
        # take their own EpisodeStore.cache_lock, which only serializes that
        # one store's cache dict, not this shared tokenizer/model across
        # stores. Observed live as `RuntimeError: Already borrowed` once
        # enough arms were running concurrently against one memory server.
        # This lock protects ONLY the tokenizer call, not the model forward
        # pass: an eval-mode nn.Module under torch.no_grad() (no gradient
        # state, no train()/eval() toggling after init) is safe for genuinely
        # concurrent forward calls from multiple threads, the standard
        # pattern for CPU/GPU inference serving. Locking the whole encode()
        # call (tokenize + forward) was tried first and observed live to
        # serialize the CPU-bound BERT forward pass across every concurrent
        # arm once load grew to 8 -- correct for the crash, but a new
        # self-inflicted throughput bottleneck (20 requests queued, server
        # process pinned at 100% CPU on an otherwise ~97%-idle 192-core node,
        # client requests timing out at the tool's 30s timeout). Narrowing
        # the lock to just the (fast, ms-scale) tokenizer call lets the
        # (slow, dominant-cost) forward passes overlap across requests while
        # still making "Already borrowed" structurally impossible.
        self._lock = threading.Lock()

    def token_length(self, text: str) -> int:
        """Exact token count this encoder would assign `text` -- a different
        tokenizer/vocab than the trainer's own (Qwen) tokenizer used for the
        store's word/token budget, so that budget cannot substitute for this
        check."""
        with self._lock:
            return int(len(self.tokenizer(text, truncation=False)["input_ids"]))

    def encode(self, texts):
        with self._lock:
            inp = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        return self._encode_from_tokenized(inp)

    def encode_documents(self, texts):
        """Losslessly encode long documents as bounded overlapping chunks."""
        if not self.max_positions:
            encoded = self.encode(texts)
            encoded = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
            return [[embedding] for embedding in encoded]
        stride = min(32, max(0, self.max_positions // 8))
        with self._lock:
            inp = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_positions,
                stride=stride,
                return_overflowing_tokens=True,
                return_tensors="pt",
            )
        mapping = inp.pop("overflow_to_sample_mapping")
        embeddings = self._encode_from_tokenized(inp)
        embeddings = embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
        grouped = [[] for _ in texts]
        for source_index, embedding in zip(mapping.tolist(), embeddings):
            grouped[int(source_index)].append(embedding)
        return grouped

    def _encode_from_tokenized(self, inp):
        torch = self.torch
        max_positions = self.max_positions
        if max_positions and int(inp["input_ids"].shape[-1]) > max_positions:
            raise ValueError(
                f"dense retrieval text is {inp['input_ids'].shape[-1]} tokens, above "
                f"encoder max_position_embeddings={max_positions}; refusing to truncate"
            )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            hidden = self.model(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu()


class OpenAIDenseEncoder:
    """Dense retrieval via the OpenAI embeddings API instead of a local HF encoder.

    Per-entry embeddings are cached by the /search handler (_cached_entry_embeddings),
    so steady-state cost/latency is one API call for the query plus one batched call
    for any bank entries whose text actually changed since the last search -- not the
    full bank on every call. Still a real operational tradeoff against the free, local
    DenseEncoder: network dependency, per-call cost on cache misses, and a new external
    failure mode (rate limits, outages) mid-training.
    """

    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def encode(self, texts):
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


app = FastAPI()
_stores: Dict[str, EpisodeStore] = {}
_lock = threading.Lock()
DEFAULT_BUDGET = 512
_dense_encoder = None


def _get_store(episode_id: str, budget: Optional[int] = None) -> EpisodeStore:
    with _lock:
        if episode_id not in _stores:
            _stores[episode_id] = EpisodeStore(budget or DEFAULT_BUDGET)
        return _stores[episode_id]


@app.post("/write")
def write(req: WriteRequest):
    store = _get_store(req.episode_id, req.budget_tokens)
    with _lock:
        if store.committed:
            return {"ok": False, "error": "episode is committed; writes rejected"}

        # apply ops to a copy so budget violations leave the store untouched
        staged = dict(store.entries)
        initial_next_id = store._next_id

        def reject(payload):
            # ADD ids are part of the transaction too: rejected batches must
            # not consume ids and create hidden gaps in later memory state.
            store._next_id = initial_next_id
            return payload
        results = []
        touched_ids = []
        # Near-duplicate ADDs are skipped individually, not treated as a
        # whole-transaction failure (changed 2026-08-04): the near-dup check
        # is a content-quality signal about ONE proposed entry, not a format
        # contract violation like a malformed op or an unknown id -- an
        # otherwise-good 10-op batch should not lose all 10 ops (and get
        # scored as a full contract failure, see memsp_ray_trainer.py) over
        # one accidental restatement. Every other op in the same transaction
        # still applies normally.
        skipped_near_duplicates = []
        for raw in req.entries:
            e = WriteEntry(text=raw) if isinstance(raw, str) else raw
            op = e.op.lower()
            if op == "add":
                if not (e.fact or e.text):
                    return reject({"ok": False, "error": "add requires text"})
                if not req.skip_near_duplicate_check and not req.near_duplicate_gate_disabled:
                    candidate_tokens = set(_bm25_tokenize(e.fact or e.text or ""))
                    duplicate_of, best_similarity = None, 0.0
                    for existing_id, existing_entry in staged.items():
                        existing_fact = existing_entry.get("fact") or ""
                        similarity = _jaccard(candidate_tokens, set(_bm25_tokenize(existing_fact)))
                        if similarity >= NEAR_DUPLICATE_JACCARD_THRESHOLD and similarity > best_similarity:
                            duplicate_of, best_similarity = existing_id, similarity
                    if duplicate_of is not None:
                        skipped_near_duplicates.append({
                            "duplicate_of": duplicate_of,
                            "similarity": best_similarity,
                            "fact": e.fact or e.text,
                        })
                        continue
                eid = e.id or store.new_id()
                staged[eid] = normalize_entry({**e.model_dump(), "id": eid})
                results.append({"op": "add", "id": eid})
                touched_ids.append(eid)
            elif op == "update":
                if not e.id or e.id not in staged:
                    return reject({"ok": False, "error": f"update: unknown id {e.id!r}"})
                if not (e.fact or e.text):
                    return reject({"ok": False, "error": "update requires text"})
                staged[e.id] = merge_structured_entry(staged[e.id], e.model_dump())
                results.append({"op": "update", "id": e.id})
                touched_ids.append(e.id)
            elif op == "delete":
                if not e.id or e.id not in staged:
                    return reject({"ok": False, "error": f"delete: unknown id {e.id!r}"})
                del staged[e.id]
                results.append({"op": "delete", "id": e.id})
            else:
                return reject({"ok": False, "error": f"unknown op {op!r}"})

        # Reject (never truncate) an add/update whose rendered document text
        # would exceed the dense encoder's own architectural limit -- the
        # same check encode() makes later, done here instead so the failure
        # is attributed to the writer that caused it, not to an unrelated
        # solver trajectory's /search call minutes or steps later.
        if (
            _dense_encoder is not None
            and getattr(_dense_encoder, "max_positions", 0)
            and not getattr(_dense_encoder, "supports_document_chunking", False)
        ):
            for eid in touched_ids:
                # A later op in the same transaction can delete an id that an
                # earlier add/update touched (e.g. ADD m2 then DELETE m2 in
                # one batch) -- nothing to size-check once it's gone.
                if eid not in staged:
                    continue
                n = _dense_encoder.token_length(solver_view(staged[eid]))
                if n > _dense_encoder.max_positions:
                    return reject({
                        "ok": False,
                        "error": "entry too large for dense encoder",
                        "entry_id": eid,
                        "entry_tokens": n,
                        "encoder_max_tokens": _dense_encoder.max_positions,
                    })

        total = sum(count_tokens(charged_text(e)) for e in staged.values())
        current = store.total_tokens()
        # reject growth past the budget, but always allow shrinking ops —
        # otherwise a store that arrives full can never be consolidated
        if total > store.budget_tokens and total >= current:
            return reject({
                "ok": False,
                "error": "budget exceeded",
                "budget_tokens": store.budget_tokens,
                "would_be_tokens": total,
                "current_tokens": current,
            })

        store.entries = staged
        return {"ok": True, "results": results, "total_tokens": total,
                "budget_tokens": store.budget_tokens, "n_entries": len(staged),
                "near_duplicates_skipped": skipped_near_duplicates}


@app.post("/commit")
def commit(req: EpisodeRequest):
    store = _get_store(req.episode_id)
    with _lock:
        store.committed = True
        return {"ok": True, "n_entries": len(store.entries), "total_tokens": store.total_tokens()}


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _cached_entry_embeddings(store, ids, texts):
    """Return one embedding per id, re-embedding only entries whose text
    changed (or that were never embedded) since the last call. Without this,
    every /search call re-embeds the entire bank -- negligible for a tiny
    local encoder but prohibitive in latency/cost against an API encoder
    (OpenAI) as bank size and search volume grow."""
    with store.cache_lock:
        to_embed_idx = [
            i for i, (eid, text) in enumerate(zip(ids, texts))
            if store.dense_cache.get(eid, (None, None))[0] != text
        ]
        if to_embed_idx:
            fresh_texts = [texts[i] for i in to_embed_idx]
            if getattr(_dense_encoder, "supports_document_chunking", False):
                fresh_groups = _dense_encoder.encode_documents(fresh_texts)
            else:
                fresh_embs = _dense_encoder.encode(fresh_texts)
                fresh_embs = (
                    fresh_embs.tolist()
                    if hasattr(fresh_embs, "tolist") else list(fresh_embs)
                )
                fresh_groups = [[embedding] for embedding in fresh_embs]
            for i, embeddings in zip(to_embed_idx, fresh_groups):
                store.dense_cache[ids[i]] = (texts[i], embeddings)
        # Drop cache entries for ids no longer in the bank (deleted/superseded).
        stale = set(store.dense_cache) - set(ids)
        for eid in stale:
            del store.dense_cache[eid]
        return [store.dense_cache[eid][1] for eid in ids]


@app.post("/search")
def search(req: SearchRequest):
    from rank_bm25 import BM25Okapi

    store = _stores.get(req.episode_id)
    if store is None or not store.entries:
        return {"result": [[] for _ in req.queries]}

    ids = list(store.entries)
    texts = [solver_view(store.entries[i]) for i in ids]
    document_tokens = [
        _bm25_document_tokens(t, bool(store.entries[i].get("source_sessions")))
        for i, t in zip(ids, texts)
    ]
    document_token_sets = [set(tokens) for tokens in document_tokens]
    bm25 = BM25Okapi(document_tokens)

    entry_embeddings = None
    if req.backend in ("dense", "hybrid"):
        if _dense_encoder is None:
            raise ValueError("dense retrieval requested but server has no --embedding_model")
        entry_embeddings = _cached_entry_embeddings(store, ids, texts)

    resp = []
    for q in req.queries:
        query_tokens = _bm25_tokenize(q)
        if not query_tokens:
            resp.append([])
            continue
        bm25_scores = bm25.get_scores(query_tokens)
        scores = bm25_scores
        if req.backend in ("dense", "hybrid"):
            # The client (quarl/tool/memory_tool.py) is responsible for
            # rejecting an over-length query before it ever reaches here,
            # with an explicit message the model can see and act on -- the
            # same "reject with clear feedback, don't silently degrade"
            # policy as the write-time entry-size check above. This server
            # deliberately has no fallback for that case: if an over-length
            # query still reaches this point, the client-side guard has a
            # gap, and that should surface loudly, not be quietly patched
            # over a second time here.
            q_emb = _dense_encoder.encode([q])
            q_emb = q_emb.tolist()[0] if hasattr(q_emb, "tolist") else list(q_emb)[0]
            dense_scores = [
                max((_cosine(q_emb, chunk) for chunk in chunks), default=0.0)
                for chunks in entry_embeddings
            ]
            if req.backend == "dense":
                scores = dense_scores
            else:
                def norm(values):
                    lo, hi = float(min(values)), float(max(values))
                    return [(float(v) - lo) / (hi - lo) if hi > lo else 0.0 for v in values]
                scores = [a + b for a, b in zip(norm(bm25_scores), norm(dense_scores))]
        # A BM25 score is not a match predicate.  In very small episode stores
        # (especially a single document), rank_bm25 can assign matching terms
        # zero or negative IDF.  Filtering on score > 0 therefore hid exact
        # memories and provenance/date aliases.  Use lexical overlap to decide
        # BM25 eligibility, and reserve the score only for ranking.
        if req.backend == "bm25":
            query_token_set = set(query_tokens)
            eligible = [
                i for i, doc_tokens in enumerate(document_token_sets)
                if query_token_set.intersection(doc_tokens)
            ]
        elif req.min_score > 0.0:
            # Threshold the semantic (dense) score specifically, not the
            # hybrid combined/normalized score -- "minimum similarity" means
            # minimum semantic relevance regardless of whether bm25 is also
            # blended in for ranking.
            eligible = [i for i, s in enumerate(dense_scores) if s >= req.min_score]
        else:
            eligible = list(range(len(ids)))
        ranked = sorted(eligible, key=lambda i: float(scores[i]), reverse=True)[: req.topk]
        hits = []
        for i in ranked:
            entry = store.entries[ids[i]]
            doc = {
                "id": ids[i], "title": ids[i], "fact": entry["fact"],
                "timestamps": [s.get("timestamp", "unknown")
                               for s in entry.get("source_sessions", [])],
                "history": entry.get("history", []),
                "text": texts[i], "contents": texts[i],
            }
            hits.append({"document": doc, "score": float(scores[i])} if req.return_scores else doc)
        resp.append(hits)
    return {"result": resp}


@app.post("/dump")
def dump(req: EpisodeRequest):
    store = _stores.get(req.episode_id)
    if store is None:
        return {"ok": False, "error": "unknown episode"}
    return {
        "ok": True,
        "entries": [dict(e, id=i) for i, e in store.entries.items()],
        "total_tokens": store.total_tokens(),
        "committed": store.committed,
    }


@app.post("/reset")
def reset(req: ResetRequest):
    with _lock:
        if req.episode_id is None:
            n = len(_stores)
            _stores.clear()
        else:
            n = int(req.episode_id in _stores)
            _stores.pop(req.episode_id, None)
    return {"ok": True, "cleared": n}


@app.get("/status")
def status():
    return {
        "ok": True,
        "episodes": len(_stores),
        "tokenizer_enabled": _tokenizer is not None,
        "tokenizer_name": _tokenizer_name,
        "default_budget_tokens": DEFAULT_BUDGET,
        "dense_retrieval_enabled": _dense_encoder is not None,
        # Local HF encoders (DenseEncoder) have a fixed architectural cap and
        # a loadable tokenizer path; API-based encoders (OpenAIDenseEncoder)
        # expose neither the same way. Clients (quarl/tool/memory_tool.py)
        # load this exact tokenizer to get an exact pre-flight token count
        # for a query, rather than approximating from word/character count,
        # so the two stay correct if the configured embedding model changes.
        "dense_max_position_tokens": getattr(_dense_encoder, "max_positions", None),
        "dense_encoder_model_path": getattr(_dense_encoder, "model_path", None),
        "dense_document_chunking_enabled": bool(getattr(
            _dense_encoder, "supports_document_chunking", False
        )),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the per-episode memory store server.")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--default_budget", type=int, default=512, help="Default token budget B per episode.")
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="HF tokenizer path for token counting (else whitespace tokens).")
    parser.add_argument("--embedding_model", type=str, default=None,
                        help="Optional HF encoder path (embedding_provider=hf) or "
                             "OpenAI embedding model name (embedding_provider=openai) "
                             "for dense/hybrid retrieval.")
    parser.add_argument("--embedding_device", type=str, default="cpu")
    parser.add_argument("--embedding_provider", type=str, default="hf", choices=["hf", "openai"],
                        help="hf: local HF encoder, free, no network dependency. "
                             "openai: OpenAI embeddings API, re-embeds the full episode "
                             "bank on every /search call -- real per-call latency/cost.")
    args = parser.parse_args()

    DEFAULT_BUDGET = args.default_budget
    if args.tokenizer:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)
        _tokenizer_name = args.tokenizer
    if args.embedding_model:
        if args.embedding_provider == "openai":
            _dense_encoder = OpenAIDenseEncoder(args.embedding_model)
        else:
            _dense_encoder = DenseEncoder(args.embedding_model, args.embedding_device)

    uvicorn.run(app, host=args.host, port=args.port)
