#!/usr/bin/env python3
"""Replay MemSP validation queries against a fixed memory bank.

This is an inference-free retrieval diagnostic.  It uses the exact BM25
tokenization, BGE encoder, and hybrid-fusion equation from the memory server,
then reports provenance recall over a top-k / dense-weight grid.  The bound
question is included exactly as the live tool does on the first search call.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from quarl.memsp.stage2_prompts import solver_view
from quarl.tool.memory_server import (
    DenseEncoder,
    _bm25_document_tokens,
    _bm25_tokenize,
    _cosine,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def entry_spans(entry: dict[str, Any]) -> set[str]:
    spans = set(map(str, entry.get("source_span_ids") or []))
    for version in entry.get("history") or []:
        spans.update(map(str, version.get("source_span_ids") or []))
    return spans


def load_memory(path: Path) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload) != 1:
        raise ValueError(f"expected one stream in {path}, found {len(payload)}")
    stream_id, snapshot = next(iter(payload.items()))
    return stream_id, snapshot, list(snapshot["entries"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("AUDIT_JSONL", "MEMORY_JSON"),
        required=True,
        help="May be repeated; audit rows must contain gold evidence and live queries.",
    )
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--topk", default="5,8,12,16")
    parser.add_argument(
        "--source-ledger-topk",
        default="",
        help=(
            "Optional comma-separated raw-ledger quota. When set, --topk is "
            "applied only to the original semantic writer entries and this "
            "quota is ranked independently over appended source-ledger entries."
        ),
    )
    parser.add_argument("--dense-weights", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    topks = [int(value) for value in args.topk.split(",")]
    ledger_topks: list[int | None] = (
        [int(value) for value in args.source_ledger_topk.split(",")]
        if args.source_ledger_topk.strip() else [None]
    )
    weights = [float(value) for value in args.dense_weights.split(",")]
    encoder = DenseEncoder(args.embedding_model, device=args.device)
    totals: dict[tuple[int, int | None, float], dict[str, float]] = {
        (topk, ledger_topk, weight): {
            "questions": 0,
            "written_full_questions": 0,
            "full_recall_questions": 0,
            "any_recall_questions": 0,
            "gold_spans": 0,
            "retrieved_gold_spans": 0,
        }
        for topk in topks
        for ledger_topk in ledger_topks
        for weight in weights
    }
    per_run: dict[str, Any] = {}
    per_qtype: dict[str, dict[tuple[int, float], dict[str, float]]] = {}
    question_diagnostics: dict[tuple[int, float], list[dict[str, Any]]] = {
        key: [] for key in totals
    }

    for audit_name, memory_name in args.run:
        audit_path, memory_path = Path(audit_name), Path(memory_name)
        rows = read_jsonl(audit_path)
        stream_id, snapshot, entries = load_memory(memory_path)
        source_ledger = snapshot.get("source_ledger") or {}
        appended_entries = int(source_ledger.get("appended_entries") or 0)
        semantic_count = len(entries) - appended_entries
        if any(value is not None for value in ledger_topks):
            if appended_entries <= 0 or semantic_count <= 0:
                raise ValueError(
                    f"{memory_path} has no source-ledger boundary metadata"
                )
        semantic_indices = list(range(max(0, semantic_count)))
        ledger_indices = list(range(max(0, semantic_count), len(entries)))
        texts = [solver_view(entry) for entry in entries]
        ids = [str(entry["id"]) for entry in entries]
        spans_by_id = {str(entry["id"]): entry_spans(entry) for entry in entries}
        document_tokens = [
            _bm25_document_tokens(text, bool(entry.get("source_sessions")))
            for text, entry in zip(texts, entries)
        ]
        bm25 = BM25Okapi(document_tokens)
        embedding_groups = encoder.encode_documents(texts)

        unique_queries: list[str] = []
        for row in rows:
            for query in [*(row.get("search_queries") or []), row["question"]]:
                query = str(query).strip()
                if query and query not in unique_queries:
                    unique_queries.append(query)
        query_embeddings = encoder.encode(unique_queries).tolist()
        dense_by_query = dict(zip(unique_queries, query_embeddings))

        run_totals = {
            key: {metric: 0.0 for metric in value}
            for key, value in totals.items()
        }
        all_written_spans = set().union(*spans_by_id.values()) if spans_by_id else set()
        for row in rows:
            gold = set(map(str, row.get("gold_evidence_ids") or []))
            written = gold & all_written_spans
            qtype = str(row.get("qtype") or "unknown")
            qtype_totals = per_qtype.setdefault(
                qtype,
                {
                    key: {metric: 0.0 for metric in value}
                    for key, value in totals.items()
                },
            )
            queries = []
            for query in [*(row.get("search_queries") or []), row["question"]]:
                query = str(query).strip()
                if query and query not in queries:
                    queries.append(query)
            score_vectors: list[tuple[list[float], list[float]]] = []
            for query in queries:
                bm25_scores = [float(value) for value in bm25.get_scores(_bm25_tokenize(query))]
                dense_scores = [
                    max((_cosine(dense_by_query[query], chunk) for chunk in chunks), default=0.0)
                    for chunks in embedding_groups
                ]
                score_vectors.append((normalize(bm25_scores), normalize(dense_scores)))

            for key in totals:
                topk, ledger_topk, weight = key
                selected: set[str] = set()
                for lexical, semantic in score_vectors:
                    scores = [
                        (1.0 - weight) * lex + weight * dense
                        for lex, dense in zip(lexical, semantic)
                    ]
                    if ledger_topk is None:
                        ranked = sorted(
                            range(len(ids)), key=lambda idx: scores[idx], reverse=True
                        )[:topk]
                    else:
                        ranked = sorted(
                            semantic_indices, key=lambda idx: scores[idx], reverse=True
                        )[:topk]
                        ranked += sorted(
                            ledger_indices, key=lambda idx: scores[idx], reverse=True
                        )[:ledger_topk]
                    selected.update(ids[idx] for idx in ranked)
                retrieved_spans = set().union(
                    *(spans_by_id[entry_id] for entry_id in selected)
                ) if selected else set()
                retrieved = gold & retrieved_spans
                question_diagnostics[key].append({
                    "stream_id": stream_id,
                    "qtype": qtype,
                    "question": str(row.get("question") or ""),
                    "queries": queries,
                    "gold_evidence_ids": sorted(gold),
                    "written_gold_evidence_ids": sorted(written),
                    "retrieved_gold_evidence_ids": sorted(retrieved),
                    "missing_written_evidence_ids": sorted(gold - written),
                    "missing_retrieved_evidence_ids": sorted(written - retrieved),
                    "full_recall": bool(gold) and retrieved == gold,
                    "any_recall": bool(retrieved),
                })
                for bucket in (totals[key], run_totals[key], qtype_totals[key]):
                    bucket["questions"] += 1
                    bucket["written_full_questions"] += float(bool(gold) and written == gold)
                    bucket["full_recall_questions"] += float(bool(gold) and retrieved == gold)
                    bucket["any_recall_questions"] += float(bool(retrieved))
                    bucket["gold_spans"] += len(gold)
                    bucket["retrieved_gold_spans"] += len(retrieved)
        per_run[stream_id] = run_totals

    def render(bucket: dict[str, float]) -> dict[str, Any]:
        questions = int(bucket["questions"])
        written_full = int(bucket["written_full_questions"])
        gold_spans = int(bucket["gold_spans"])
        return {
            **{key: int(value) for key, value in bucket.items()},
            "full_question_recall_all": bucket["full_recall_questions"] / max(1, questions),
            "full_question_recall_when_fully_written": (
                bucket["full_recall_questions"] / max(1, written_full)
            ),
            "any_question_recall": bucket["any_recall_questions"] / max(1, questions),
            "evidence_span_recall": bucket["retrieved_gold_spans"] / max(1, gold_spans),
        }

    output = {
        "runs": len(args.run),
        "method": "live model queries + first-call bound question; exact memory-server hybrid fusion",
        "grid": {
            (
                f"semantic_topk={topk},source_ledger_topk={ledger_topk},dense_weight={weight:g}"
                if ledger_topk is not None else f"topk={topk},dense_weight={weight:g}"
            ): render(totals[(topk, ledger_topk, weight)])
            for topk in topks
            for ledger_topk in ledger_topks
            for weight in weights
        },
        "per_run": {
            stream_id: {
                (
                    f"semantic_topk={topk},source_ledger_topk={ledger_topk},dense_weight={weight:g}"
                    if ledger_topk is not None else f"topk={topk},dense_weight={weight:g}"
                ): render(run[(topk, ledger_topk, weight)])
                for topk in topks
                for ledger_topk in ledger_topks
                for weight in weights
            }
            for stream_id, run in per_run.items()
        },
        "per_qtype": {
            qtype: {
                (
                    f"semantic_topk={topk},source_ledger_topk={ledger_topk},dense_weight={weight:g}"
                    if ledger_topk is not None else f"topk={topk},dense_weight={weight:g}"
                ): render(qtype_run[(topk, ledger_topk, weight)])
                for topk in topks
                for ledger_topk in ledger_topks
                for weight in weights
            }
            for qtype, qtype_run in sorted(per_qtype.items())
        },
        "question_diagnostics": {
            (
                f"semantic_topk={topk},source_ledger_topk={ledger_topk},dense_weight={weight:g}"
                if ledger_topk is not None else f"topk={topk},dense_weight={weight:g}"
            ): question_diagnostics[(topk, ledger_topk, weight)]
            for topk in topks
            for ledger_topk in ledger_topks
            for weight in weights
        },
    }
    rendered = json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
