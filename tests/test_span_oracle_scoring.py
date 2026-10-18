"""Tests for the 2026-09-29 validation loss-decomposition oracles.

``best_span_token_f1`` is a gold-aware upper bound on what an extractive
answerer could score from a set of texts; ``token_recall_in_texts`` is its
scattered-tokens companion. Neither is ever a reward.
"""
import pytest

from quarl.memsp.scoring import (
    best_span_token_f1,
    token_f1,
    token_recall_in_texts,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    bank_answer_texts,
    bank_cited_span_ids,
    entry_novel_token_rate,
)


def test_span_oracle_is_one_when_gold_is_a_verbatim_window():
    texts = ["Evan encouraged Sam to keep trying new things until something sparks your excitement"]
    assert best_span_token_f1(texts, "trying new things until something sparks your excitement") == 1.0
    # One dropped gold token inside the window ("your") is no longer verbatim:
    # best window keeps it, precision 8/9, recall 1.
    assert best_span_token_f1(
        texts, "keep trying new things until something sparks excitement"
    ) == pytest.approx(2 * (8 / 9) / (8 / 9 + 1))


def test_span_oracle_matches_canonical_f1_of_the_best_window():
    # Paraphrased entry from the real step-35 bank vs the real LoCoMo gold.
    entry = "Evan encouraged Sam to continue trying new activities until finding something that sparks enthusiasm"
    gold = "keep trying new things until something sparks excitement"
    oracle = best_span_token_f1([entry], gold)
    # The best window is "trying new activities until finding something that sparks":
    # brute-force every window and check the oracle equals the true maximum.
    tokens = entry.lower().split()
    brute = max(
        token_f1(" ".join(tokens[i:j]), gold)
        for i in range(len(tokens))
        for j in range(i + 1, min(len(tokens), i + 14) + 1)
    )
    assert oracle == pytest.approx(brute)
    assert 0.0 < oracle < 1.0


def test_span_oracle_zero_without_shared_tokens_or_empty_gold():
    assert best_span_token_f1(["Melanie painted a sunset over a lake"], "Charlotte's Web") == 0.0
    assert best_span_token_f1(["anything"], "") == 0.0
    assert best_span_token_f1([], "sunset") == 0.0


def test_span_oracle_takes_the_best_text_and_respects_the_window_bound():
    texts = ["Caroline has a guinea pig named Oscar", "Caroline loves her pet"]
    assert best_span_token_f1(texts, "guinea pig") == 1.0
    long_gold = " ".join(f"w{i}" for i in range(20))
    text = long_gold
    # A 20-token gold cannot be matched by a 14-token window: precision 1,
    # recall 14/20.
    assert best_span_token_f1([text], long_gold, max_span_tokens=14) == pytest.approx(
        2 * 1.0 * 0.7 / 1.7
    )


def test_token_recall_in_texts_counts_scattered_gold_tokens():
    texts = ["Melanie painted a sunset", "the sky was pink that evening"]
    # Canonical normalisation: articles dropped, no stemming -> gold tokens
    # {painting, inspired, by, sunsets, with, pink, sky}; only pink/sky occur.
    assert token_recall_in_texts(texts, "A painting inspired by sunsets with a pink sky.") == pytest.approx(2 / 7)
    assert token_recall_in_texts(texts, "") == 0.0
    assert token_recall_in_texts(["pink sky sunsets painting inspired by with"], "A painting inspired by sunsets with a pink sky.") == 1.0


def test_bank_helpers_include_history_and_cited_spans():
    entries = [
        {
            "fact": "Omar has 3 dogs",
            "source_span_ids": ["s2:1"],
            "history": [{"fact": "Omar has 2 dogs", "source_span_ids": ["s1:4"]}],
        },
        {"text": "legacy text entry", "source_span_ids": ["s3:2"]},
        "not an entry",
    ]
    # 2026-10-13: UPDATE overwrites -- the solver never sees "Omar has 2 dogs", so it is
    # not answer-bearing; its cited span still counts as provenance (metrics).
    assert bank_answer_texts(entries) == ["Omar has 3 dogs", "legacy text entry"]
    assert bank_cited_span_ids(entries) == {"s2:1", "s1:4", "s3:2"}


def test_entry_novel_token_rate_is_zero_for_extractive_and_high_for_reported_speech():
    sessions = [{
        "session_id": "s1",
        "timestamp": "1:47 pm on 18 May, 2023",
        "turns": [
            {"speaker": "Evan", "text": "My friend got me into it and gave me some advice, and I was hooked right away!"},
        ],
    }]
    extractive = [{"fact": "Evan: My friend got me into it and gave me some advice", "source_span_ids": ["s1:1"]}]
    reported = [{"fact": "Evan attributed his interest in painting to his friend's introduction and advice", "source_span_ids": ["s1:1"]}]
    assert entry_novel_token_rate(extractive, sessions) == 0.0
    assert entry_novel_token_rate(reported, sessions) > 0.5
    # Entries citing unknown spans are skipped rather than counted as novel.
    assert entry_novel_token_rate([{"fact": "x y z", "source_span_ids": ["s9:9"]}], sessions) == 0.0
