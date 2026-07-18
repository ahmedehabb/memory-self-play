"""Answer extraction and dense token-F1 rewards for MemSP."""

import re
import string
from collections import Counter
from typing import Iterable, List, Optional


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(truth_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


def best_token_f1(prediction: str, truths: Iterable[str]) -> float:
    return max((token_f1(prediction, truth) for truth in truths), default=0.0)


def extract_search_queries(response: str) -> List[str]:
    """Return only syntactically complete search tool calls.

    In MemSP the solver receives the bank only through the search tool.  A
    malformed ``<search>`` followed by model-authored ``<information>`` is not
    retrieval evidence and must never earn answer credit.
    """
    return [q.strip() for q in re.findall(
        r"<search>(.*?)</search>", str(response), re.DOTALL | re.IGNORECASE
    ) if q.strip()]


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
