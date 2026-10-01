"""Optional LLM-judge answer reward (experimental axis; token-F1 stays default).

Scores a solver answer against the gold answer with a closed model. It replaces
token-F1 only for the solver *training* reward (and therefore the writer credit
derived from it); every gate, validation metric and comparator keeps token-F1.
A judge failure never fabricates a score: the caller falls back to token-F1 for
that item and the fallback count is reported.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import threading
import time
from typing import List, Optional, Sequence, Tuple

JUDGE_PROMPT = """You grade an answer to a question about a person's life, given the reference answer.
Question: {question}
Reference answer: {gold}
Model answer: {pred}

Reply with exactly one word:
CORRECT   - the model answer conveys the reference information (different wording, format or date style is fine; extra harmless detail is fine).
PARTIAL   - it gives some but not all of the reference information (for example part of a list).
INCORRECT - it is wrong, contradicts the reference, or is empty/evasive."""

_SCORES = {"CORRECT": 1.0, "PARTIAL": 0.5, "INCORRECT": 0.0}
_cache: dict = {}
_sleep = time.sleep  # backoff hook (tests replace it)
_lock = threading.Lock()


def _key(model: str, question: str, gold: str, pred: str) -> str:
    return hashlib.sha256(
        json.dumps([model, question, gold, pred]).encode()
    ).hexdigest()


def _judge_one(client, model: str, question: str, gold: str, pred: str) -> Optional[float]:
    k = _key(model, question, gold, pred)
    with _lock:
        if k in _cache:
            return _cache[k]
    # 2026-09-30: arm x (GPT-4o, 3 immediate retries) lost 910/1040 calls at step 25 to API
    # throttling. Retry with exponential backoff; a failure still never fabricates a score.
    for attempt in range(6):
        if attempt:
            _sleep(min(30.0, 2.0 ** attempt))
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=4,
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                    question=question, gold=gold, pred=pred)}],
            )
            word = (resp.choices[0].message.content or "").strip().upper().strip(".")
            if word in _SCORES:
                with _lock:
                    _cache[k] = _SCORES[word]
                return _SCORES[word]
        except Exception:
            continue
    return None


def judge_scores(
    items: Sequence[Tuple[str, str, str]],
    model: Optional[str] = None,
    max_workers: int = 16,
) -> List[Optional[float]]:
    """Return one score in {0, .5, 1} per (question, gold, prediction), or None on failure."""
    if not items:
        return []
    from openai import OpenAI

    model = model or os.environ.get("MEMSP_JUDGE_MODEL", "gpt-4o-mini")
    client = OpenAI(timeout=60.0, max_retries=2)
    with cf.ThreadPoolExecutor(max_workers) as ex:
        return list(ex.map(lambda it: _judge_one(client, model, *it), items))
