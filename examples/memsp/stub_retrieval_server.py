"""Lightweight /retrieve stub for the M0.1 plumbing smoke test.

Serves the same API shape as retrieval_server.py (POST /retrieve with
{queries, topk, return_scores} -> {"result": [[{"document": {"contents": ...}, "score": ...}]]})
but uses BM25 over a small local corpus (SQuAD contexts from the HF cache) instead
of the 60GB wiki-18 FAISS index. Retrieval *quality* is irrelevant here — M0.1 only
verifies the veRL/sglang/Ray plumbing end-to-end. Not for real SSP reproduction runs.
"""

import argparse
import re
from typing import List, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


def _tok(t):
    return re.findall(r"\w+", t.lower())


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = 3
    return_scores: bool = False


app = FastAPI()
bm25 = None
docs = []


@app.post("/retrieve")
def retrieve(req: QueryRequest):
    topk = req.topk or 3
    resp = []
    for q in req.queries:
        scores = bm25.get_scores(_tok(q))
        ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:topk]
        hits = [{"document": {"contents": docs[i]}, "score": float(scores[i])} for i in ranked]
        resp.append(hits)
    return {"result": resp}


@app.get("/status")
def status():
    return "ok"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max_docs", type=int, default=20000)
    args = parser.parse_args()

    import datasets

    ds = datasets.load_dataset("rajpurkar/squad", split="train")
    seen = {}
    for row in ds:
        if row["context"] not in seen:
            seen[row["context"]] = row["title"]
        if len(seen) >= args.max_docs:
            break
    docs = [f"{title}\n{ctx}" for ctx, title in seen.items()]

    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([_tok(d) for d in docs])
    print(f"stub retriever ready with {len(docs)} docs")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
