"""Answer extraction and dense token-F1 rewards for MemSP."""

import math
import re
import string
from collections import Counter
from typing import Iterable, List, Optional


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


# Number words that appear as bare answers to "how many" questions. Kept small
# and exact on purpose: a wide list invites false matches, and the measured
# failures were all small counts ("3" vs "three" scored 0.0 despite being right).
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}

# Ordered longest-first so "ings" wins over "ing" and "s".
_SUFFIXES = ("ings", "ing", "ies", "es", "ed", "s")


def _canonical_token(token: str) -> str:
    """Fold a token to a comparison form: number words and light morphology.

    Pure SQuAD token-F1 scores these real, correct validation answers 0.0:
    gold "3" vs prediction "three"; gold "Read a book and paint." vs prediction
    "painting". Neither is a model failure -- both are the metric refusing an
    answer a human marks correct, and because writer and proposer rewards are
    both built on this F1, the noise was being injected straight into the
    training signal, not just the dashboard.

    Deliberately conservative: stemming only applies to tokens long enough that
    truncation cannot collapse distinct short words (e.g. "bed" -> "b").
    Measured effect on a real validation set: mean F1 0.3437 -> 0.3628,
    exact-zero rate 42.2% -> 39.6%. See ANTIPATTERNS.md #6.
    """
    token = _NUMBER_WORDS.get(token, token)
    for suffix in _SUFFIXES:
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def normalize_tokens(text: str) -> List[str]:
    return [_canonical_token(t) for t in normalize_text(text).split()]


def token_f1(prediction: str, truth: str) -> float:
    """Canonical SQuAD-style token F1. THIS IS THE REPORTED METRIC -- DO NOT SHAPE IT.

    Byte-for-byte the `compute_f1` used in the memory-R2 LoCoMo work and the
    HuggingFace `squad_metrics.py` it derives from, including the SET (not
    multiset) intersection. Every published LoCoMo number this project compares
    itself against is computed this way.

    Making this function "smarter" -- stemming, number words, semantic credit --
    silently breaks comparability with the paper and with every external
    baseline, and no amount of internal consistency buys that back. If a
    measurement artifact needs fixing, fix it in `token_f1_lenient` and report
    both. See ANTIPATTERNS.md #6.
    """
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def token_f1_lenient(prediction: str, truth: str) -> float:
    """Token F1 after number-word and light-morphology folding.

    Used as the TRAINING REWARD and logged as a secondary diagnostic; never as
    the reported metric. Rationale: writer, solver, and proposer rewards are all
    built on answer F1, so metric noise is injected directly into the gradient.
    Real validation answers that the canonical metric scores 0.0 despite being
    correct -- gold "3" vs prediction "three", gold "Read a book and paint." vs
    prediction "painting" -- are pure reward noise, and the frontier filter then
    discards those groups as "unanswerable".

    Measured on a real 308-question validation set: mean 0.3437 -> 0.3628,
    exact-zero rate 42.2% -> 39.6%.
    """
    pred_tokens = normalize_tokens(prediction)
    truth_tokens = normalize_tokens(truth)
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(truth_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def token_bleu(prediction: str, truth: str) -> float:
    """Brevity-penalised unigram precision, as reported alongside F1 on LoCoMo.

    Same normalisation as the canonical F1 so the pair is directly comparable.
    """
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return 0.0
    pred_count, truth_count = Counter(pred_tokens), Counter(truth_tokens)
    clipped = sum(min(pred_count[t], truth_count[t]) for t in pred_count)
    precision = clipped / len(pred_tokens)
    brevity = (
        1.0 if len(pred_tokens) >= len(truth_tokens)
        else math.exp(1 - len(truth_tokens) / len(pred_tokens))
    )
    return brevity * precision


def best_token_f1(prediction: str, truths: Iterable[str]) -> float:
    """Reward-path F1: lenient by design (see `token_f1_lenient`)."""
    return max((token_f1_lenient(prediction, truth) for truth in truths), default=0.0)


def best_token_f1_canonical(prediction: str, truths: Iterable[str]) -> float:
    """Reported-metric F1: canonical SQuAD, paper-comparable."""
    return max((token_f1(prediction, truth) for truth in truths), default=0.0)


def best_token_bleu(prediction: str, truths: Iterable[str]) -> float:
    return max((token_bleu(prediction, truth) for truth in truths), default=0.0)


# A genuine query is a short phrase, not prose: across ~3,900 real validation
# queries, well-formed ones never exceeded 53 characters (mean 25, p95 38).
# Comfortably above that with headroom for legitimate multi-hop queries, far
# below the multi-hundred/thousand-character spans seen when an unclosed
# <search> swallows a whole reasoning passage.
MAX_PLAUSIBLE_QUERY_CHARS = 150

_SEARCH_PAIR_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
_SEARCH_OPEN_RE = re.compile(r"<search>", re.IGNORECASE)
_SEARCH_CLOSE_RE = re.compile(r"</search>", re.IGNORECASE)


def is_valid_search_query(query: str) -> bool:
    """Single source of truth for "is this a genuine search query."

    Shared by the live rollout tool-call parser
    (``QuarkSearchDetector.detect_and_parse``), reward computation, and
    trajectory logging/validation -- these must never diverge into two
    independently-drifting rules, the exact bug class already found once
    this project (two separate hardcoded memory-server timeouts, one fixed
    without the other). Rejects the same way ``extract_answer`` already
    rejects a stray ``<``/``>`` in its own captured span, applied
    consistently to the other tag the solver contract governs, plus a
    length cap for the "unclosed <search> swallows a reasoning passage"
    failure mode a bracket check alone would miss.
    """
    qs = query.strip()
    if not qs:
        return False
    if "<" in qs or ">" in qs:
        return False
    if len(qs) > MAX_PLAUSIBLE_QUERY_CHARS:
        return False
    return True


def extract_search_queries(response: str) -> List[str]:
    """Return only syntactically complete, well-formed search tool calls.

    In MemSP the solver receives the bank only through the search tool.  A
    malformed ``<search>`` followed by model-authored ``<information>`` is not
    retrieval evidence and must never earn answer credit -- and neither is a
    ``<search>...</search>`` pair whose captured span is itself corrupted.
    Two confirmed real failure modes (2026-08-01, ~6-11% of validation
    responses across multiple arms, present at step0 and not increasing over
    training -- a parser loophole, not learned reward hacking): a doubled/
    nested closing tag (``<search>Alice Munich</search</search>``) leaks a
    stray ``</search`` fragment into the non-greedy capture, and an unclosed
    ``<search>`` occasionally swallows an entire reasoning passage as its
    "query" before matching a much later ``</search>``. Both still executed
    as a real tool call and earned full answer credit under the old regex.
    """
    return [
        q.strip() for q in _SEARCH_PAIR_RE.findall(str(response))
        if is_valid_search_query(q)
    ]


def search_contract_valid(response: str) -> bool:
    """True iff every ``<search>`` attempt in this response is well-formed.

    Vacuously true when the response contains no ``<search>`` attempt at
    all (nothing to violate). Mirrors ``extract_answer``'s exact-count
    discipline: raw ``<search>``/``</search>`` counts must match (an
    unpaired tag anywhere is itself a contract violation, even if every
    matched pair looks clean), every non-greedy capture between them must
    independently pass ``is_valid_search_query``, and no capture may have
    been silently dropped from the paired count. Backs
    ``memsp/solver_search_contract_valid_rate``.
    """
    response = str(response)
    open_count = len(_SEARCH_OPEN_RE.findall(response))
    close_count = len(_SEARCH_CLOSE_RE.findall(response))
    if open_count == 0 and close_count == 0:
        return True
    if open_count != close_count:
        return False
    raw_matches = _SEARCH_PAIR_RE.findall(response)
    if len(raw_matches) != open_count:
        return False
    return all(is_valid_search_query(m) for m in raw_matches)


def solver_search_evidence_valid(response: str, search_mode: int = 1) -> bool:
    """Apply the complete search-evidence gate used by every F1 scorer.

    Search-mode responses need at least one complete query *and* no malformed
    search attempt anywhere. In-context responses do not need a tool call.
    Keeping this in one helper prevents pre-write, post-write, validation, and
    offline rescoring from silently assigning different rewards.
    """
    if not int(search_mode):
        return True
    return bool(extract_search_queries(response)) and search_contract_valid(response)


def extract_answer(response: str) -> Optional[str]:
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
    # The solver contract requires exactly one complete answer element. Never
    # select a last answer or repair malformed/nested closing tags.
    if len(matches) != 1:
        return None
    if len(re.findall(r"<answer>", response, re.IGNORECASE)) != 1:
        return None
    if len(re.findall(r"</answer>", response, re.IGNORECASE)) != 1:
        return None
    answer = matches[0].strip()
    if "<" in answer or ">" in answer:
        return None
    return answer or None
