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
  POST /reset   {episode_id}                              - clear exactly one episode.
  GET  /status

Entries may be plain strings (op=add) or {op: add|update|delete, id?, text?} —
the op schema is what stage 2 (M6) uses for incremental memory maintenance.

Token counting uses a HF tokenizer when --tokenizer is given, else whitespace tokens.
The count must match what the trainer uses for the size penalty; keep them in sync.
"""

import argparse
import json
import os
import re
import threading
from collections import OrderedDict
import uuid
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from quarl.memsp import stage2_prompts as _stage2_prompts
from quarl.memsp.stage2_prompts import (
    charged_text, history_evicted_by_merge, merge_structured_entry,
    normalize_entry, search_hit_dates, solver_view, validate_memory_state,
)

_WORD_RE = re.compile(r"\S+")
_CANONICAL_MEMORY_ID_RE = re.compile(r"m([1-9]\d*)\Z")
_CANONICAL_STORE_ID_RE = re.compile(r"[0-9a-f]{32}\Z")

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


class EpisodeStore:
    def __init__(self, budget_tokens: int):
        self.budget_tokens = budget_tokens
        self.entries: Dict[str, dict] = {}  # structured, insertion-ordered
        self.committed = False
        self._next_id = 0
        # Distinguishes a recreated episode from an older store that happened
        # to use the same human-readable episode_id. Returned on every state
        # response so clients can detect lifecycle/namespace races.
        self.store_id = uuid.uuid4().hex
        self.revision = 0
        # Per-entry-id dense-embedding cache, keyed on the exact solver_view
        # text last embedded. Without this, dense/hybrid search re-embeds the
        # entire bank on every call -- fine for a small local encoder, but
        # unusable latency/cost against an API-based encoder (OpenAI) once
        # bank size and search volume both grow. Only entries whose text
        # actually changed since the last search need re-embedding.
        self.dense_cache: Dict[str, tuple] = {}  # id -> (text, embedding)
        # 2026-09-16: same rationale as dense_cache, for BM25's tokenization
        # step. /search used to re-tokenize (regex word-split, every entry)
        # on every single call regardless of whether the bank changed since
        # the last search -- negligible per call, but real CPU cost under a
        # burst of concurrent search calls against a large bank (measured:
        # this exact cost pattern contributed to memory_server request
        # queueing past the client's 90s read-timeout under a ~1500-
        # trajectory generation burst, killing two real training runs).
        # BM25Okapi's own corpus-wide IDF/avgdl statistics still can't be
        # cached (rank_bm25 has no incremental-update API), so this only
        # removes the tokenization cost, not the full rebuild -- still a
        # real, safe win with no correctness change.
        self.bm25_token_cache: Dict[str, tuple] = {}  # id -> (text, tokens)
        # /search runs as a sync FastAPI route, which Starlette executes in a
        # threadpool -- concurrent requests for the SAME episode_id (e.g.
        # parallel writer/solver branches) can genuinely overlap. Reads of
        # store.entries were already safe (plain reference reads under the
        # GIL), but dense_cache is now read-check-written here, which is not.
        # A dedicated per-store lock (not the module-level _lock used by
        # write/commit/reset) avoids serializing every episode's searches, and
        # every other store's writes, behind one search's embedding-API call.
        self.cache_lock = threading.Lock()

    def observe_id(self, entry_id: str) -> None:
        """Advance the allocator past an explicitly restored ``mN`` id.

        Prefix-cache and validation reconstruction seed entries with their
        original ids.  Those writes used to bypass ``new_id()``, leaving the
        counter at zero; the next id-less ADD then allocated ``m1`` and silently
        replaced the restored ``m1`` entry in the dict-backed store.
        """
        match = _CANONICAL_MEMORY_ID_RE.fullmatch(entry_id)
        if match:
            self._next_id = max(self._next_id, int(match.group(1)))

    def new_id(self, occupied_ids=()) -> str:
        """Allocate an id above restored ids and never reuse an occupied key."""
        occupied = set(occupied_ids)
        while True:
            self._next_id += 1
            entry_id = f"m{self._next_id}"
            if entry_id not in occupied:
                return entry_id

    def total_tokens(self) -> int:
        return sum(count_tokens(charged_text(e)) for e in self.entries.values())


class WriteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["add", "update", "delete"] = "add"
    id: Optional[str] = None
    text: Optional[str] = None
    fact: Optional[str] = None
    source_sessions: List[dict] = Field(default_factory=list)
    source_span_ids: List[str] = Field(default_factory=list)
    history: List[dict] = Field(default_factory=list)
    storage_kind: Optional[Literal["semantic", "lossless_source_ledger"]] = None


class WriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1, pattern=r".*\S.*")
    store_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    entries: List[Union[str, WriteEntry]]
    budget_tokens: Optional[int] = Field(default=None, gt=0)
    # 2026-09-08: was `skip_near_duplicate_check`, doing double duty as both
    # "disable the near-duplicate (Jaccard>=0.7 paraphrase) ADD gate" and
    # "permit reconstruction-only fields (explicit id, history)". The near-
    # duplicate gate itself (and its sibling near_duplicate_gate_disabled
    # experimental-control flag) is removed: it silently converted some ADD
    # ops into no-ops within a transaction whose writer reward is computed as
    # a whole, with no signal back to the writer about which op vanished or
    # why. NOTE: this reopens a real, previously-measured gap -- the offline
    # w3_reference/w3_no_gate_q audit (2026-08-03) found 288-356 near-
    # duplicate entry pairs per run at Jaccard>=0.35 that the writer prompt
    # alone did not prevent, which is why this gate existed. Only EXACT
    # duplicates are charged post-write today (writer_exact_duplicate_penalty
    # / writer_consolidation_credit in memsp_ray_trainer.py); a Jaccard-band
    # paraphrase restatement currently has no reward consequence at all. A
    # non-blocking post-write near-duplicate counter (same idea as the exact
    # one, computed client-side from the dumped entries) is the natural
    # follow-up if this gap matters in practice -- not added here since a
    # full pairwise Jaccard census over a 1500+-entry bank on every writer
    # branch is materially more expensive than the O(n) exact-match count and
    # deserves its own sign-off. What remains here is a real, unrelated
    # integrity boundary: only a bulk reconstruction (reseeding an episode
    # with a memory state already legitimately built and accepted elsewhere,
    # e.g. streaming validation replaying a trained writer's final bank) may
    # set an explicit id or history -- a live writer commit never should.
    reconstruction_write: bool = False
    # 2026-09-16: trust_content_update removed as a request field entirely
    # (was a bool toggling between trusting genuinely new UPDATE content vs.
    # a restricted numeric-slot-only mode) per explicit user direction ("why
    # trust content update is bool? we should never have the option of only
    # like numbers update!! we need real update? so we dont need bool and
    # its always on?"). Any UPDATE with a genuinely different, non-empty new
    # fact is now always trusted and applied via merge_structured_entry,
    # which keeps the OLD fact in the entry's own history. 2026-10-13: that
    # history is server-side provenance for metrics only -- it is neither
    # rendered to any role nor charged; UPDATE overwrites (the old text no
    # longer counts) and DELETE frees the entry's charge.


class EpisodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1, pattern=r".*\S.*")
    store_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Global reset used to be selected merely by omitting this field. A typo
    # could therefore erase every concurrent arm's memories while returning
    # HTTP 200. Production cleanup is deliberately exact and idempotent now.
    episode_id: str = Field(min_length=1, pattern=r".*\S.*")
    store_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1, pattern=r".*\S.*")
    store_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    queries: List[str]
    topk: int = Field(default=3, gt=0)
    # Optional independently ranked quota for deterministic raw-source ledger
    # entries. Learned semantic entries keep the ordinary top-k, so raw
    # omission insurance cannot crowd them out of the result set.
    source_ledger_topk: int = Field(default=0, ge=0)
    return_scores: bool = False
    backend: Literal["bm25", "dense", "hybrid"] = "bm25"
    # Optional encoder-specific instruction applied only to the dense query,
    # never to BM25 tokens or the model-visible query.  Empty preserves every
    # historical run exactly.  BGE v1.5, for example, can benefit from
    # "Represent this sentence for searching relevant passages: ".
    dense_query_prefix: str = Field(default="", max_length=256)
    # Weight of dense similarity in hybrid fusion.  0.5 reproduces the old
    # equal min-max-normalized sum exactly (up to a positive constant factor).
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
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
        # AutoModel exposes transformer hidden states but does not apply the
        # sentence-transformers pooling module shipped beside many embedding
        # checkpoints. Honor that checkpoint-owned contract instead of
        # imposing one pooling rule on every model. BGE's 1_Pooling config,
        # for example, explicitly selects CLS pooling; mean-pooling it changes
        # the embedding function and therefore every retrieval ranking.
        self.pooling_modes = self._load_pooling_modes(model_path)
        # A rendered entry is its CURRENT text plus the environment's recorded
        # date (2026-10-13: no UPDATE history). Embed every token of a long
        # document in bounded overlapping chunks instead of truncating it.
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
        # On CUDA, serialize and micro-batch forward passes so concurrent
        # /search requests across 100+ LME banks cannot spike GPU 0 VRAM
        # (shared with SGLang) and OOM. CPU concurrency remains unaffected.
        self._cuda_lock = threading.Lock()
        self._cuda_batch_size = int(os.environ.get("MEMORY_EMBEDDING_CUDA_BATCH_SIZE", "64"))

    @staticmethod
    def _load_pooling_modes(model_path: str) -> tuple[str, ...]:
        """Read sentence-transformers pooling metadata when it is available.

        Plain transformer checkpoints have no ``1_Pooling/config.json``; mean
        pooling remains the backwards-compatible default for those models.
        A present pooling config is authoritative and fails loudly if it asks
        for a mode this lightweight encoder cannot reproduce.
        """
        pooling_path = os.path.join(str(model_path), "1_Pooling", "config.json")
        if not os.path.isfile(pooling_path):
            # A repo id may already be present in the local HF cache even when
            # model_path is not a filesystem directory. Do not introduce a
            # new network dependency merely to discover optional metadata.
            try:
                from transformers.utils.hub import cached_file

                pooling_path = cached_file(
                    model_path,
                    "1_Pooling/config.json",
                    local_files_only=True,
                    _raise_exceptions_for_gated_repo=False,
                    _raise_exceptions_for_missing_entries=False,
                    _raise_exceptions_for_connection_errors=False,
                )
            except Exception:
                pooling_path = None
        if not pooling_path:
            return ("mean",)
        try:
            with open(pooling_path, encoding="utf-8") as handle:
                config = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"could not read embedding pooling config {pooling_path!r}"
            ) from exc
        mode_fields = (
            ("cls", "pooling_mode_cls_token"),
            ("max", "pooling_mode_max_tokens"),
            ("mean", "pooling_mode_mean_tokens"),
            ("mean_sqrt_len", "pooling_mode_mean_sqrt_len_tokens"),
        )
        modes = tuple(mode for mode, field in mode_fields if bool(config.get(field)))
        unsupported = [
            field for field in (
                "pooling_mode_weightedmean_tokens",
                "pooling_mode_lasttoken",
            )
            if bool(config.get(field))
        ]
        if unsupported:
            raise ValueError(
                "embedding checkpoint requests unsupported pooling modes: "
                + ", ".join(unsupported)
            )
        if not modes:
            raise ValueError(
                f"embedding pooling config {pooling_path!r} enables no supported mode"
            )
        return modes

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
        is_cuda = str(self.device).startswith("cuda")
        if not is_cuda:
            return self._encode_batch_tensors(inp)
        n = int(inp["input_ids"].shape[0])
        bs = max(1, int(getattr(self, "_cuda_batch_size", 64)))
        if n <= bs:
            with self._cuda_lock:
                return self._encode_batch_tensors(inp)
        chunks = []
        with self._cuda_lock:
            for start in range(0, n, bs):
                sub = {k: v[start : start + bs] for k, v in inp.items()}
                chunks.append(self._encode_batch_tensors(sub))
        return torch.cat(chunks, dim=0)

    def _encode_batch_tensors(self, inp):
        torch = self.torch
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            hidden = self.model(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1)
            modes = getattr(self, "pooling_modes", ("mean",))
            pooled = []
            if "cls" in modes:
                pooled.append(hidden[:, 0])
            if "max" in modes:
                pooled.append(
                    hidden.masked_fill(mask == 0, -1e9).max(dim=1).values
                )
            if "mean" in modes:
                pooled.append(
                    (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                )
            if "mean_sqrt_len" in modes:
                pooled.append(
                    (hidden * mask).sum(1)
                    / mask.sum(1).clamp_min(1).sqrt()
                )
            if not pooled:
                raise ValueError("dense encoder has no active pooling mode")
            emb = pooled[0] if len(pooled) == 1 else torch.cat(pooled, dim=-1)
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


def _validate_entry_map(entries: Dict[str, dict]) -> None:
    """Refuse corrupted/ambiguous identity state instead of masking it.

    Values are intentionally checked against their dictionary keys.  `/dump`
    used to overwrite the value's id with the key while rendering, which could
    make an internal mismatch look healthy to every downstream audit.
    """
    for entry_id, entry in entries.items():
        if not _CANONICAL_MEMORY_ID_RE.fullmatch(entry_id):
            raise RuntimeError(f"non-canonical memory id in store: {entry_id!r}")
        if entry.get("id") != entry_id:
            raise RuntimeError(
                f"memory entry key/id mismatch: key={entry_id!r}, "
                f"value_id={entry.get('id')!r}"
            )
    try:
        validate_memory_state(list(entries.values()))
    except ValueError as exc:
        raise RuntimeError(f"invalid memory store state: {exc}") from exc


def _validate_store(store: EpisodeStore, entries: Optional[Dict[str, dict]] = None) -> None:
    """Check lifecycle and allocator invariants at every observable boundary."""
    entries = store.entries if entries is None else entries
    _validate_entry_map(entries)
    max_observed_id = max(
        (int(entry_id[1:]) for entry_id in entries), default=0
    )
    if not isinstance(store._next_id, int) or store._next_id < max_observed_id:
        raise RuntimeError(
            "memory allocator is behind stored ids: "
            f"next={store._next_id!r}, max_stored={max_observed_id}"
        )
    if not _CANONICAL_STORE_ID_RE.fullmatch(store.store_id):
        raise RuntimeError(f"invalid memory store identity: {store.store_id!r}")
    if not isinstance(store.revision, int) or store.revision < 0:
        raise RuntimeError(f"invalid memory store revision: {store.revision!r}")
    if not isinstance(store.budget_tokens, int) or store.budget_tokens <= 0:
        raise RuntimeError(f"invalid memory store budget: {store.budget_tokens!r}")


def _store_metadata(store: EpisodeStore, entries: Optional[Dict[str, dict]] = None) -> dict:
    entries = store.entries if entries is None else entries
    _validate_store(store, entries)
    return {
        "store_id": store.store_id,
        "revision": store.revision,
        "n_entries": len(entries),
        "budget_tokens": store.budget_tokens,
        "committed": store.committed,
    }


def _require_store_id(requested_store_id: Optional[str], store: EpisodeStore) -> None:
    if requested_store_id is not None and requested_store_id != store.store_id:
        raise HTTPException(
            status_code=409,
            detail=(
                "memory store identity changed; refusing stale lifecycle operation "
                f"(expected {requested_store_id}, current {store.store_id})"
            ),
        )


@app.post("/write")
def write(req: WriteRequest):
    with _lock:
        store = _stores.get(req.episode_id)
        if store is None:
            if req.store_id is not None:
                raise HTTPException(
                    status_code=409,
                    detail="memory store disappeared; refusing stale write",
                )
            store = EpisodeStore(
                req.budget_tokens if req.budget_tokens is not None else DEFAULT_BUDGET
            )
            _stores[req.episode_id] = store
        elif (
            req.budget_tokens is not None
            and req.budget_tokens != store.budget_tokens
        ):
            return {
                "ok": False,
                "error": "budget mismatch for existing episode",
                "requested_budget_tokens": req.budget_tokens,
                **_store_metadata(store),
            }
        _require_store_id(req.store_id, store)
        if store.committed:
            return {"ok": False, "error": "episode is committed; writes rejected"}

        # apply ops to a copy so budget violations leave the store untouched
        initial_entries = store.entries
        _validate_store(store, initial_entries)
        staged = dict(initial_entries)
        addressable_ids = frozenset(initial_entries)
        initial_next_id = store._next_id

        def reject(payload):
            # ADD ids are part of the transaction too: rejected batches must
            # not consume ids and create hidden gaps in later memory state.
            store._next_id = initial_next_id
            return payload
        results = []
        touched_ids = []
        # 2026-09-17: this used to be `edited_ids`, tracking every id ANY
        # update/delete touched, and rejecting a second op on that id
        # ("conflicting_target_id") even when the id was still perfectly
        # live -- a hand-crafted rule with no real consequence behind it,
        # since ops apply strictly in order against this same mutating
        # `staged` dict: a second UPDATE, or a DELETE after an UPDATE, of
        # one id just sees that id's post-first-op state, same as any other
        # sequential edit. Only a delete genuinely removes the id, so only
        # a LATER op naming an id THIS transaction already deleted is
        # unaddressable -- narrowed to that, per explicit user direction
        # against rejecting a double-update that was never actually broken.
        deleted_ids: set = set()
        skipped_bad_target_ids = []
        # Permanent provenance loss from MAX_ENTRY_HISTORY's cap, counted
        # when it happens (see history_evicted_by_merge).
        history_evicted_versions = 0
        history_evicted_source_spans = 0
        # 2026-10-12: operations apply one by one in the order written. A DELETE, and an
        # UPDATE that does not make its entry longer, always applies. An ADD or lengthening
        # UPDATE applies when the memory stays within the budget after it; the first one
        # that would not fit is not applied, and neither is any later one. An entry too
        # long for the dense encoder is not applied either. (A growth transaction over the
        # budget used to apply nothing, which lost a whole session for a few tokens.)
        # 2026-10-13: charged_text is the CURRENT text only, so an UPDATE's growth is
        # new minus old current tokens (a shortening UPDATE frees tokens) and a DELETE
        # frees the entry's whole charge; ``freed_tokens`` reports both.
        # Same rule as stage2_prompts.apply_ops_locally. Reconstruction writes stay
        # all-or-nothing: a cached memory must never be seeded partially.
        staged_tokens = {key: count_tokens(charged_text(v)) for key, v in initial_entries.items()}
        current = sum(staged_tokens.values())
        total = current
        budget_full = False
        freed_tokens = 0
        not_applied = []
        check_entry_size = (
            _dense_encoder is not None
            and getattr(_dense_encoder, "max_positions", 0)
            and not getattr(_dense_encoder, "supports_document_chunking", False)
        )

        def refusal(index, kind, entry, old_tokens):
            """Why this ADD/UPDATE result is not applied (None when it is)."""
            nonlocal budget_full
            if check_entry_size:
                n = _dense_encoder.token_length(solver_view(entry))
                if n > _dense_encoder.max_positions:
                    return {
                        "index": index, "op": kind, "reason": "entry_limit",
                        "entry_tokens": n, "encoder_max_tokens": _dense_encoder.max_positions,
                    }
            growth = count_tokens(charged_text(entry)) - old_tokens
            if growth > 0 and (budget_full or total + growth > store.budget_tokens):
                budget_full = True
                return {"index": index, "op": kind, "reason": "budget", "tokens": growth}
            return None

        for index, raw in enumerate(req.entries):
            e = WriteEntry(text=raw) if isinstance(raw, str) else raw
            op = e.op
            if op == "add":
                fact = str(e.fact).strip() if e.fact is not None else ""
                text = str(e.text).strip() if e.text is not None else ""
                if not (fact or text):
                    return reject({"ok": False, "error": "add requires text"})
                if fact and text and fact != text:
                    return reject({
                        "ok": False,
                        "error": "add has conflicting fact and text fields",
                    })
                if e.id:
                    if not _CANONICAL_MEMORY_ID_RE.fullmatch(e.id):
                        return reject({
                            "ok": False,
                            "error": f"add: non-canonical id {e.id!r}",
                        })
                    if not req.reconstruction_write:
                        return reject({
                            "ok": False,
                            "error": "explicit add ids are reconstruction-only",
                        })
                    if initial_entries:
                        return reject({
                            "ok": False,
                            "error": "explicit add ids require an empty reconstruction store",
                        })
                if e.history and not (req.reconstruction_write and e.id):
                    return reject({
                        "ok": False,
                        "error": "history is server-owned outside explicit reconstruction",
                    })
                if e.id:
                    eid = e.id
                    if eid in staged:
                        return reject({
                            "ok": False,
                            "error": f"add: duplicate id {eid!r}",
                        })
                    store.observe_id(eid)
                else:
                    id_cursor = store._next_id
                    eid = store.new_id(staged)
                entry = normalize_entry({**e.model_dump(), "id": eid})
                refused = refusal(index, "add", entry, 0)
                if refused is not None:
                    if not e.id:
                        store._next_id = id_cursor  # an ADD that is not applied consumes no id
                    not_applied.append(refused)
                    continue
                staged[eid] = entry
                staged_tokens[eid] = count_tokens(charged_text(entry))
                total += staged_tokens[eid]
                results.append({"op": "add", "id": eid})
                touched_ids.append(eid)
            elif op == "update":
                if not e.id or not _CANONICAL_MEMORY_ID_RE.fullmatch(e.id):
                    return reject({"ok": False, "error": f"update: invalid id {e.id!r}"})
                # 2026-09-02: an unknown/conflicting target id used to reject
                # the WHOLE transaction -- see drop_invalid_target_ops's
                # docstring in stage2_prompts.py for the measured impact
                # (round 6: writer op-kind share 98-100% ADD / ~0% DELETE /
                # 0-2% UPDATE at every step of every arm, including the
                # untrained step-0 base checkpoint). This now follows the
                # same individual-skip precedent already used for a
                # near-duplicate ADD a few lines above: drop only this one
                # op, apply every other op in the transaction normally.
                if e.id not in addressable_ids or e.id in deleted_ids:
                    skipped_bad_target_ids.append({
                        "op": "update", "id": e.id, "reason": "unknown_id",
                    })
                    continue
                fact = str(e.fact).strip() if e.fact is not None else ""
                text = str(e.text).strip() if e.text is not None else ""
                if not (fact or text):
                    return reject({"ok": False, "error": "update requires text"})
                if fact and text and fact != text:
                    return reject({
                        "ok": False,
                        "error": "update has conflicting fact and text fields",
                    })
                if e.history:
                    return reject({
                        "ok": False,
                        "error": "update history is server-owned",
                    })
                operation = e.model_dump()
                # 2026-10-01: every UPDATE is applied as written; the old text moves to
                # the entry's history (status superseded). The mechanical person-name
                # guard that silently stored a disjoint-name UPDATE as a new ADD (and
                # never told the writer) was deleted.
                merged = merge_structured_entry(staged[e.id], operation)
                refused = refusal(index, "update", merged, staged_tokens[e.id])
                if refused is not None:
                    not_applied.append({**refused, "id": e.id})
                    continue
                n_versions, n_spans = history_evicted_by_merge(staged[e.id], merged)
                history_evicted_versions += n_versions
                history_evicted_source_spans += n_spans
                staged[e.id] = merged
                merged_tokens = count_tokens(charged_text(merged))
                total += merged_tokens - staged_tokens[e.id]
                freed_tokens += max(0, staged_tokens[e.id] - merged_tokens)
                staged_tokens[e.id] = merged_tokens
                results.append({"op": "update", "id": e.id})
                touched_ids.append(e.id)
            elif op == "delete":
                if not e.id or not _CANONICAL_MEMORY_ID_RE.fullmatch(e.id):
                    return reject({"ok": False, "error": f"delete: invalid id {e.id!r}"})
                # 2026-09-02: see the matching comment in the update branch
                # above and drop_invalid_target_ops's docstring in
                # stage2_prompts.py -- an unknown/conflicting target id (the
                # delete's own id) now
                # drops only this one delete, never the whole transaction.
                if e.id not in addressable_ids or e.id in deleted_ids:
                    skipped_bad_target_ids.append({
                        "op": "delete", "id": e.id, "reason": "unknown_id",
                    })
                    continue
                if (
                    e.fact or e.text or e.source_sessions or e.source_span_ids
                    or e.history or e.storage_kind
                ):
                    return reject({
                        "ok": False,
                        "error": "delete contains ignored content fields",
                    })
                del staged[e.id]
                deleted_tokens = staged_tokens.pop(e.id)
                total -= deleted_tokens
                freed_tokens += deleted_tokens
                deleted_ids.add(e.id)
                results.append({"op": "delete", "id": e.id})

        if req.reconstruction_write and not_applied:
            first = not_applied[0]
            if first["reason"] == "entry_limit":
                return reject({
                    "ok": False,
                    "error": "entry too large for dense encoder",
                    "entry_tokens": first["entry_tokens"],
                    "encoder_max_tokens": first["encoder_max_tokens"],
                })
            return reject({
                "ok": False,
                "error": "budget exceeded",
                "budget_tokens": store.budget_tokens,
                "would_be_tokens": total + sum(item.get("tokens", 0) for item in not_applied),
                "current_tokens": current,
            })

        _validate_store(store, staged)
        if staged != initial_entries:
            store.revision += 1
        store.entries = staged
        return {
            "ok": True,
            "results": results,
            "not_applied": not_applied,
            "total_tokens": total,
            "current_tokens": current,
            "freed_tokens": freed_tokens,
            "bad_target_ids_skipped": skipped_bad_target_ids,
            "history_evicted_versions": history_evicted_versions,
            "history_evicted_source_spans": history_evicted_source_spans,
            **_store_metadata(store),
        }


@app.post("/commit")
def commit(req: EpisodeRequest):
    with _lock:
        store = _stores.get(req.episode_id)
        if store is None:
            raise HTTPException(status_code=404, detail="unknown episode")
        _require_store_id(req.store_id, store)
        _validate_store(store)
        store.committed = True
        return {
            "ok": True,
            "total_tokens": store.total_tokens(),
            **_store_metadata(store),
        }


def _cosine(a, b):
    # float64 math as before (the cache now holds float32 arrays, 2026-10-08)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.sqrt(a @ a))
    nb = float(np.sqrt(b @ b))
    return float(a @ b) / (na * nb) if na and nb else 0.0


def _as_float32_chunks(chunks):
    """One float32 array per chunk embedding.

    2026-10-08: the cache held every embedding as a Python list of floats
    (~12 KB per 384-dim vector instead of 1.5 KB). Across a training run the
    server reached 65 GB RSS with zero live stores (freed lists fragment the
    heap; ~277 threads each keep a glibc arena), and the 256 GB allocation
    was OOM-killed (ms10 g, step ~50).
    """
    return [np.asarray(chunk, dtype=np.float32) for chunk in chunks]


_resets_since_trim = 0


def _release_freed_memory() -> None:
    """Return freed heap pages to the OS (glibc malloc_trim; no-op elsewhere)."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


# 2026-10-14: process-wide embedding cache keyed by the rendered entry text. The per-store
# cache below re-embedded every inherited prefix entry once per branch store and once per
# episode (4 branches x 8 episodes x hundreds of entries per step): that queue on the CPU
# encoder is what pushed searches past the 90 s timeout and killed ms20 AC1/AC2 at step 8.
# Identical text has an identical embedding, so a text-keyed LRU shared by all stores
# embeds each prefix entry once per process. Bounded (entries x ~1.5 KB for bge-small).
_TEXT_EMBEDDING_CACHE: "OrderedDict[str, list]" = OrderedDict()
_TEXT_EMBEDDING_CACHE_MAX = int(os.environ.get("MEMORY_TEXT_EMBEDDING_CACHE_MAX", "200000"))
_text_embedding_lock = threading.Lock()
_text_embedding_stats = {"hits": 0, "misses": 0}

# Query embeddings depend on the encoder and exact prefixed query, not the
# episode. Repeated solver samples can share this work without sharing results.
_QUERY_EMBEDDING_CACHE = OrderedDict()
_QUERY_EMBEDDING_CACHE_MAX = max(0, int(os.environ.get("MEMORY_QUERY_EMBEDDING_CACHE_MAX", "8192")))
_query_embedding_lock = threading.Lock()
_query_embedding_stats = {"hits": 0, "misses": 0}
_query_cache_encoder = None


def _cached_query_embedding(text):
    global _query_cache_encoder
    encoder = _dense_encoder
    with _query_embedding_lock:
        if _query_cache_encoder is not encoder:
            _QUERY_EMBEDDING_CACHE.clear()
            _query_cache_encoder = encoder
        if text in _QUERY_EMBEDDING_CACHE:
            _QUERY_EMBEDDING_CACHE.move_to_end(text)
            _query_embedding_stats["hits"] += 1
            return _QUERY_EMBEDDING_CACHE[text]
        _query_embedding_stats["misses"] += 1
    # Do not serialize unrelated forwards behind the cache lock. Concurrent
    # misses may duplicate work; the cache never holds request/store state.
    max_positions = int(getattr(encoder, "max_positions", 0) or 0)
    if max_positions and encoder.token_length(text) > max_positions:
        # A query longer than the encoder's window (a whole long turn used as a query, as in
        # LongMemEval) is encoded like a long document, in overlapping chunks, and the chunk
        # vectors are averaged and re-normalised: nothing is truncated.
        chunks = encoder.encode_documents([text])[0]
        dim = len(chunks[0])
        mean = [sum(chunk[i] for chunk in chunks) / len(chunks) for i in range(dim)]
        norm = sum(value * value for value in mean) ** 0.5 or 1.0
        embedding = [value / norm for value in mean]
    else:
        encoded = encoder.encode([text])
        embedding = encoded.tolist()[0] if hasattr(encoded, "tolist") else list(encoded)[0]
    with _query_embedding_lock:
        if _QUERY_EMBEDDING_CACHE_MAX and _query_cache_encoder is encoder:
            _QUERY_EMBEDDING_CACHE[text] = embedding
            _QUERY_EMBEDDING_CACHE.move_to_end(text)
            while len(_QUERY_EMBEDDING_CACHE) > _QUERY_EMBEDDING_CACHE_MAX:
                _QUERY_EMBEDDING_CACHE.popitem(last=False)
    return embedding


def _text_cache_get(text):
    with _text_embedding_lock:
        chunks = _TEXT_EMBEDDING_CACHE.get(text)
        if chunks is not None:
            _TEXT_EMBEDDING_CACHE.move_to_end(text)
            _text_embedding_stats["hits"] += 1
        else:
            _text_embedding_stats["misses"] += 1
        return chunks


def _text_cache_put(text, chunks):
    with _text_embedding_lock:
        _TEXT_EMBEDDING_CACHE[text] = chunks
        _TEXT_EMBEDDING_CACHE.move_to_end(text)
        while len(_TEXT_EMBEDDING_CACHE) > _TEXT_EMBEDDING_CACHE_MAX:
            _TEXT_EMBEDDING_CACHE.popitem(last=False)


def _cached_entry_embeddings(store, ids, texts):
    """Return one embedding per id, re-embedding only entries whose text
    changed (or that were never embedded) since the last call. Without this,
    every /search call re-embeds the entire bank -- negligible for a tiny
    local encoder but prohibitive in latency/cost against an API encoder
    (OpenAI) as bank size and search volume grow. Texts already embedded by
    ANY store in this process (the shared prefix of an episode's branches)
    come from ``_TEXT_EMBEDDING_CACHE`` without touching the encoder."""
    with store.cache_lock:
        to_embed_idx = [
            i for i, (eid, text) in enumerate(zip(ids, texts))
            if store.dense_cache.get(eid, (None, None))[0] != text
        ]
        still_missing = []
        for i in to_embed_idx:
            chunks = _text_cache_get(texts[i])
            if chunks is not None:
                store.dense_cache[ids[i]] = (texts[i], chunks)
            else:
                still_missing.append(i)
        to_embed_idx = still_missing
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
                chunks = _as_float32_chunks(embeddings)
                store.dense_cache[ids[i]] = (texts[i], chunks)
                _text_cache_put(texts[i], chunks)
        # Drop cache entries for ids no longer in the bank (deleted/superseded).
        stale = set(store.dense_cache) - set(ids)
        for eid in stale:
            del store.dense_cache[eid]
        return [store.dense_cache[eid][1] for eid in ids]


def _cached_bm25_document_tokens(store, ids, texts, has_timestamp_flags):
    """Return one BM25 token list per id, retokenizing only entries whose
    text changed (or that were never tokenized) since the last call. Mirrors
    _cached_entry_embeddings's own change-detection pattern exactly."""
    with store.cache_lock:
        to_tokenize_idx = [
            i for i, (eid, text) in enumerate(zip(ids, texts))
            if store.bm25_token_cache.get(eid, (None, None))[0] != text
        ]
        for i in to_tokenize_idx:
            tokens = _bm25_document_tokens(texts[i], has_timestamp_flags[i])
            store.bm25_token_cache[ids[i]] = (texts[i], tokens)
        stale = set(store.bm25_token_cache) - set(ids)
        for eid in stale:
            del store.bm25_token_cache[eid]
        return [store.bm25_token_cache[eid][1] for eid in ids]


@app.post("/search")
def search(req: SearchRequest):
    from rank_bm25 import BM25Okapi

    # Snapshot the exact immutable-by-convention dictionary reference under
    # the lifecycle lock. Writes replace `store.entries` atomically; repeatedly
    # dereferencing it here used to mix ids from one revision with values from
    # another revision during a concurrent reset/write.
    with _lock:
        store = _stores.get(req.episode_id)
        if store is None:
            raise HTTPException(status_code=404, detail="unknown episode")
        _require_store_id(req.store_id, store)
        if not store.committed:
            raise HTTPException(status_code=409, detail="episode is not committed")
        entries = store.entries
        metadata = _store_metadata(store, entries)

    if not entries:
        return {"ok": True, "result": [[] for _ in req.queries], **metadata}

    ids = list(entries)
    texts = [solver_view(entries[i]) for i in ids]

    # BM25 (tokenization, corpus-wide IDF/avgdl statistics, and per-query
    # scoring) is only ever read below when backend is "bm25" (the eligibility
    # filter) or "hybrid" (score blending) -- for "dense" its result is
    # computed then immediately discarded (`scores` gets unconditionally
    # overwritten). The real deployed tool config is dense-only, so this used
    # to be 100% wasted CPU work on every single search call -- a real
    # contributor to memory_server request queueing under concurrent load
    # (measured: this exact throughput pattern killed two real training runs
    # via the client's 90s read-timeout). Skip it entirely when not needed.
    bm25 = None
    document_token_sets = None
    if req.backend in ("bm25", "hybrid"):
        has_timestamp_flags = [bool(entries[i].get("source_sessions")) for i in ids]
        document_tokens = _cached_bm25_document_tokens(
            store, ids, texts, has_timestamp_flags
        )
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
        bm25_scores = bm25.get_scores(query_tokens) if bm25 is not None else None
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
            q_emb = _cached_query_embedding(f"{req.dense_query_prefix}{q}")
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
                bm25_norm = norm(bm25_scores)
                dense_norm = norm(dense_scores)
                # The factor of two keeps returned scores byte-for-byte equal
                # to the historical a+b scale when dense_weight == 0.5.
                scores = [
                    2.0 * (
                        (1.0 - req.dense_weight) * lexical
                        + req.dense_weight * semantic
                    )
                    for lexical, semantic in zip(bm25_norm, dense_norm)
                ]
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
        ledger_all_indices = [
            i for i in range(len(ids))
            if entries[ids[i]].get("storage_kind") == "lossless_source_ledger"
        ]
        ledger_indices = [
            i for i in eligible
            if entries[ids[i]].get("storage_kind") == "lossless_source_ledger"
        ]
        ledger_all_set = set(ledger_all_indices)
        semantic_indices = [i for i in eligible if i not in ledger_all_set]
        if req.backend == "hybrid" and ledger_all_indices:
            # Normalize the two independently ranked storage tiers within
            # their own pools. Otherwise merely adding lossless ledger rows
            # changes the min/max normalization, and therefore the ordering,
            # of learned semantic entries even when their quota is zero.
            isolated_scores = list(scores)
            semantic_all = [
                i for i in range(len(ids)) if i not in ledger_all_set
            ]
            for pool in (semantic_all, ledger_all_indices):
                if not pool:
                    continue
                bm25_pool = [float(bm25_scores[i]) for i in pool]
                dense_pool = [float(dense_scores[i]) for i in pool]

                def pool_norm(values):
                    lo, hi = min(values), max(values)
                    return [
                        (value - lo) / (hi - lo) if hi > lo else 0.0
                        for value in values
                    ]

                for i, lexical, semantic in zip(
                    pool, pool_norm(bm25_pool), pool_norm(dense_pool)
                ):
                    isolated_scores[i] = 2.0 * (
                        (1.0 - req.dense_weight) * lexical
                        + req.dense_weight * semantic
                    )
            scores = isolated_scores
        if ledger_all_indices:
            ranked = sorted(
                semantic_indices, key=lambda i: float(scores[i]), reverse=True
            )[: req.topk]
            if req.source_ledger_topk and ledger_indices:
                ranked += sorted(
                    ledger_indices, key=lambda i: float(scores[i]), reverse=True
                )[: req.source_ledger_topk]
        else:
            ranked = sorted(
                eligible, key=lambda i: float(scores[i]), reverse=True
            )[: req.topk]
        hits = []
        for i in ranked:
            entry = entries[ids[i]]
            doc = {
                "id": ids[i], "title": ids[i], "fact": entry["fact"],
                "timestamps": [s.get("timestamp", "unknown")
                               for s in entry.get("source_sessions", [])],
                # 2026-10-13: earlier versions are not returned (UPDATE
                # overwrites; ``history`` is metrics-only provenance).
                "text": texts[i], "contents": texts[i],
            }
            if _stage2_prompts.ENTRY_DATE_VIEW != "last":
                # 2026-10-16 (--entry_date_view provenance / last_with_first): a rewritten
                # entry's first-recorded and rewrite dates (stage2_prompts.search_hit_dates).
                doc.update(search_hit_dates(entry))
            hits.append({"document": doc, "score": float(scores[i])} if req.return_scores else doc)
        resp.append(hits)
    return {"ok": True, "result": resp, **metadata}


@app.post("/dump")
def dump(req: EpisodeRequest):
    with _lock:
        store = _stores.get(req.episode_id)
        if store is None:
            raise HTTPException(status_code=404, detail="unknown episode")
        _require_store_id(req.store_id, store)
        entries = store.entries
        metadata = _store_metadata(store, entries)
    return {
        "ok": True,
        "entries": [dict(e) for e in entries.values()],
        "total_tokens": sum(count_tokens(charged_text(e)) for e in entries.values()),
        **metadata,
    }


@app.post("/reset")
def reset(req: ResetRequest):
    global _resets_since_trim
    with _lock:
        current = _stores.get(req.episode_id)
        if current is not None:
            _require_store_id(req.store_id, current)
        elif req.store_id is not None:
            raise HTTPException(
                status_code=409,
                detail="memory store disappeared; refusing stale reset",
            )
        n = int(req.episode_id in _stores)
        removed = _stores.pop(req.episode_id, None)
        removed_store_id = removed.store_id if removed is not None else None
        # 2026-10-08: hand freed memory back to the OS once the server is idle
        # (no live store) or every 256 resets; done outside the lock.
        _resets_since_trim += int(removed is not None)
        trim = removed is not None and (not _stores or _resets_since_trim >= 256)
        if trim:
            _resets_since_trim = 0
    del removed, current
    if trim:
        _release_freed_memory()
    return {
        "ok": True,
        "cleared": n,
        "removed_store_id": removed_store_id,
    }


@app.get("/status")
def status():
    with _lock:
        stores = list(_stores.values())
        for store in stores:
            _validate_store(store)
    return {
        "ok": True,
        "episodes": len(stores),
        "integrity_checks_enabled": True,
        "tokenizer_enabled": _tokenizer is not None,
        "tokenizer_name": _tokenizer_name,
        "default_budget_tokens": DEFAULT_BUDGET,
        "dense_retrieval_enabled": _dense_encoder is not None,
        "text_embedding_cache_size": len(_TEXT_EMBEDDING_CACHE),
        "text_embedding_cache_hits": _text_embedding_stats["hits"],
        "text_embedding_cache_misses": _text_embedding_stats["misses"],
        "query_embedding_cache_size": len(_QUERY_EMBEDDING_CACHE),
        "query_embedding_cache_hits": _query_embedding_stats["hits"],
        "query_embedding_cache_misses": _query_embedding_stats["misses"],
        # Local HF encoders (DenseEncoder) have a fixed architectural cap and
        # a loadable tokenizer path; API-based encoders (OpenAIDenseEncoder)
        # expose neither the same way. Clients (quarl/tool/memory_tool.py)
        # load this exact tokenizer to get an exact pre-flight token count
        # for a query, rather than approximating from word/character count,
        # so the two stay correct if the configured embedding model changes.
        "dense_max_position_tokens": getattr(_dense_encoder, "max_positions", None),
        "dense_encoder_model_path": getattr(_dense_encoder, "model_path", None),
        "dense_encoder_pooling_modes": list(getattr(
            _dense_encoder, "pooling_modes", ()
        )),
        "dense_document_chunking_enabled": bool(getattr(
            _dense_encoder, "supports_document_chunking", False
        )),
        # 2026-10-16: which dates entries are shown with (stage2_prompts.ENTRY_DATE_VIEW);
        # the trainer refuses to run when its memsp.entry_date_view differs.
        "entry_date_view": _stage2_prompts.ENTRY_DATE_VIEW,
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
    parser.add_argument("--entry_date_view", type=str, default="last",
                        choices=list(_stage2_prompts.ENTRY_DATE_VIEWS),
                        help="last: an entry shows the date of the session that last wrote it "
                             "(default). provenance / last_with_first: a rewritten entry also "
                             "shows when it was first recorded (stage2_prompts.entry_date_groups).")
    args = parser.parse_args()
    _stage2_prompts.ENTRY_DATE_VIEW = args.entry_date_view

    if args.default_budget <= 0:
        parser.error("--default_budget must be positive")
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
