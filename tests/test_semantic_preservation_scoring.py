"""Focused tests for the containment/abstention scoring added in diagnosis
doc Step 16.82 -- the judge-free writer semantic-preservation signal.

These fix the two failure mechanisms diagnosed in Step 16.80: symmetric
token-F1 penalizing terse-vs-verbose paraphrase mismatches, and mutual
"unknown" abstention being counted as agreement.
"""
from quarl.memsp.scoring import containment_score, mutual_abstention, token_f1_lenient


def test_containment_full_agreement_terse_vs_verbose():
    # Real case from Step 16.80: correct writer answer "kayak" vs a correct
    # but verbose privileged restatement. Symmetric F1 wrongly scores this low.
    terse = "kayak"
    verbose = "evan shared photo of kayak taken on camping trip"
    assert token_f1_lenient(terse, verbose) < 0.3
    assert containment_score(terse, verbose) == 1.0
    assert containment_score(verbose, terse) == 1.0  # symmetric under min()


def test_containment_low_for_genuinely_different_answers():
    assert containment_score("Prius", "kayak") == 0.0
    assert containment_score("7 May 2023", "unknown") == 0.0


def test_containment_partial_overlap():
    # Shares one content word out of two -- partial but real containment.
    score = containment_score("grilled chicken", "grilled vegetables")
    assert 0.0 < score < 1.0


def test_containment_empty_strings():
    assert containment_score("", "") == 1.0
    assert containment_score("", "kayak") == 0.0
    assert containment_score("kayak", "") == 0.0


def test_mutual_abstention_true_only_when_both_unknown():
    assert mutual_abstention("Unknown", "unknown") is True
    assert mutual_abstention("unknown", "UNKNOWN") is True


def test_mutual_abstention_false_when_only_one_side_abstains():
    assert mutual_abstention("Unknown", "7 May 2023") is False
    assert mutual_abstention("7 May 2023", "Unknown") is False


def test_mutual_abstention_false_for_non_abstaining_pair():
    assert mutual_abstention("kayak", "Prius") is False
