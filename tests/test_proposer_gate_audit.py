import random

import pytest

from quarl.memsp.live_proposer import evidence_label_map, gate_candidate
from quarl.memsp.question_factory import Factory


def test_precomputed_gate_a_result_is_used_directly():
    # Empirical alternative to gate_A (2026-08-04): when the caller supplies
    # an already-computed grounding result (from the batched solver-
    # verification pass), gate_candidate must use it directly and never call
    # the judge -- reducing judge dependence is the whole point.

    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    precomputed = {"passed": True, "supporting_span_ids": ["s1:1"], "empirical_f1": 0.9}
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, precomputed_gate_a=precomputed,
        precomputed_gate_b={"passed": True, "empirical_f1": 0.9},
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert rec["valid"] is True
    assert rec["gates"]["A_grounding"] == {
        **precomputed,
        "semantic_role": "typed_quality_and_direct_evidence_support",
    }
    assert rec["evidence_source"] == "solver_verification"

    rejecting = {"passed": False, "supporting_span_ids": [], "empirical_f1": 0.0}
    rejected_rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, precomputed_gate_a=rejecting,
    )
    assert rejected_rec["valid"] is False
    assert rejected_rec["reject_stage"] == "gate_A"

    soft_rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, gate_a_hard_reject=False,
        precomputed_gate_a=rejecting,
        precomputed_gate_b={"passed": True, "empirical_f1": 0.9},
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert soft_rec["valid"] is True
    assert soft_rec["gate_a_shadow_failed"] is True
    assert soft_rec["evidence_span_ids"] == ["s1:1"]
    assert soft_rec["evidence_source"] == "proposer_citation_gate_a_shadow"


def test_precomputed_gate_b_and_gate_c_results_are_used_directly():
    # Self-play alternatives to gate_B/gate_C (2026-08-07), mirroring
    # precomputed_gate_a above: when the caller supplies already-computed
    # solver-verification results for gates B and C, gate_candidate must use
    # them directly and never call the judge for either.

    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    precomputed_a = {"passed": True, "supporting_span_ids": ["s1:1"], "empirical_f1": 0.9}

    passing_rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": True, "empirical_f1": 0.8},
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert passing_rec["valid"] is True
    assert passing_rec["gates"]["B_uniqueness"] == {
        "passed": True,
        "empirical_f1": 0.8,
        "semantic_role": "full_corpus_consistency",
    }
    assert passing_rec["gates"]["C_memory_necessity"] == {
        "passed": True,
        "empirical_f1": 0.0,
        "semantic_role": "no_memory_public_prior_answerability",
    }

    rejected_by_b = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": False, "empirical_f1": 0.0},
    )
    assert rejected_by_b["valid"] is False
    assert rejected_by_b["reject_stage"] == "gate_B"

    shadowed_by_b = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, gate_b_hard_reject=False,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": False, "empirical_f1": 0.0},
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert shadowed_by_b["valid"] is True
    assert shadowed_by_b["gate_b_shadow_failed"] is True
    assert shadowed_by_b["gate_b_hard_reject_enabled"] is False

    contradicted = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What improved Ann's school?", a="crumbling infrastructure",
        spans=spans, qtype="single_hop", rng=random.Random(1), skip_dedup=True,
        gate_a_hard_reject=False, gate_b_hard_reject=False,
        gate_ab_joint_contradiction_hard_reject=True,
        precomputed_gate_a={
            "passed": False, "empirical_f1": 0.0,
            "solver_prediction": "additional funding",
        },
        precomputed_gate_b={
            "passed": False, "empirical_f1": 0.0,
            "solver_prediction": "funding",
            "gate_ab_prediction_f1": 0.66,
            "gate_ab_joint_contradiction": True,
        },
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert contradicted["valid"] is False
    assert contradicted["reject_stage"] == "gate_AB_contradiction"

    shadowed_contradiction = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What improved Ann's school?", a="2022-12-16",
        spans=spans, qtype="single_hop", rng=random.Random(1), skip_dedup=True,
        gate_a_hard_reject=False, gate_b_hard_reject=False,
        precomputed_gate_a={"passed": False, "empirical_f1": 0.0},
        precomputed_gate_b={
            "passed": False, "empirical_f1": 0.0,
            "gate_ab_joint_contradiction": True,
        },
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert shadowed_contradiction["valid"] is True
    assert shadowed_contradiction["gate_ab_joint_contradiction"] is True
    assert (
        shadowed_contradiction[
            "gate_ab_joint_contradiction_hard_reject_enabled"
        ] is False
    )

    inconclusive = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What improved Ann's school?", a="crumbling infrastructure",
        spans=spans, qtype="single_hop", rng=random.Random(1), skip_dedup=True,
        gate_a_hard_reject=False, gate_b_hard_reject=False,
        precomputed_gate_a={
            "passed": False, "empirical_f1": 0.0, "solver_prediction": "",
        },
        precomputed_gate_b={
            "passed": False, "empirical_f1": 0.0, "solver_prediction": "",
            "gate_ab_prediction_f1": 0.0,
            "gate_ab_joint_contradiction": False,
        },
        precomputed_gate_c={"passed": True, "empirical_f1": 0.0},
    )
    assert inconclusive["valid"] is True

    rejected_by_c = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": True, "empirical_f1": 0.8},
        precomputed_gate_c={"passed": False, "empirical_f1": 0.9},
    )
    assert rejected_by_c["valid"] is False
    assert rejected_by_c["reject_stage"] == "gate_C"


def _passing_gates(spans):
    """Policy-verification results for a candidate that passes every gate."""
    return dict(
        precomputed_gate_a={
            "passed": True,
            "votes": [True],
            "answers": ['{"verdict":"supported"}'],
            "supporting_span_ids": [span["span_id"] for span in spans],
        },
        precomputed_gate_b={"passed": True, "empirical_f1": 0.9},
        precomputed_gate_c={
            "passed": True,
            "match_count": 0,
            "n_samples": 1,
            "attempts": [{"answer": "wrong", "matched": False, "error": None}],
        },
        precomputed_gate_mh={
            "passed": True,
            "reason": "all_spans_necessary",
            "leave_one_out": [{"removed_span_id": span["span_id"]} for span in spans],
        },
    )


@pytest.mark.parametrize(
    "template",
    [
        "What caused John's focus, according to {label}?",
        "What caused John's focus? (see {label})",
    ],
)
def test_gate_format_rejects_prompt_local_evidence_labels(template):
    """Consolidated Diagnosis section 6: the label alphabet is salted per
    pool precisely so this check can be an exact match against the real
    assigned label -- with no enumerated keyword/prefix list -- instead of
    the old fixed-word regex that a bare 'mentioned in E1' could evade."""
    spans = [{
        "span_id": "s1:1",
        "text": "John's childhood experience shaped his focus.",
        "timestamp": "2023-01-01",
    }]
    label = next(iter(evidence_label_map(spans)))
    question = template.format(label=label)
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q=question, a="childhood experience", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
    )
    assert rec["valid"] is False
    assert rec["reject_stage"] == "gate_format"
    assert rec["gates"]["format"]["reason"] == "forbidden_evidence_label_reference"


def test_live_candidate_retains_detailed_gate_audit():
    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
    # gate_MH defaults to disabled; enable it here since this test verifies the
    # FULL audit trail's detail retention when every gate does run.
    rec = gate_candidate(
        Factory(),
        sessions=[],
        stream_id="stream",
        q="How many kinds of pets did Alice adopt?",
        a="2",
        spans=spans,
        qtype="multi_hop",
        rng=random.Random(1),
        skip_dedup=True,
        enable_gate_mh=True,
        **_passing_gates(spans),
    )

    assert rec["valid"] is True
    assert rec["evidence_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["A_grounding"]["supporting_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["MH_necessity"]["reason"] == "all_spans_necessary"
    assert rec["gates"]["B_uniqueness"]["passed"] is True
    assert rec["gates"]["C_memory_necessity"]["attempts"][0]["answer"] == "wrong"
    assert rec["gates"]["D_novelty"]["deferred"] is True


def test_gate_mh_is_skipped_by_default():
    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
    passing = _passing_gates(spans)
    passing.pop("precomputed_gate_mh")  # MH disabled: no result is needed
    rec = gate_candidate(
        Factory(),
        sessions=[],
        stream_id="stream",
        q="How many kinds of pets did Alice adopt?",
        a="2",
        spans=spans,
        qtype="multi_hop",
        rng=random.Random(1),
        skip_dedup=True,
        **passing,
    )
    assert rec["valid"] is True
    assert rec["gates"]["MH_necessity"] == {
        "passed": None, "skipped": True, "reason": "disabled_by_config"
    }


@pytest.mark.parametrize("missing", ["a", "b", "c", "mh"])
def test_missing_policy_gate_result_raises_and_never_falls_back(missing):
    """There is no second verifier: a missing policy result is a caller bug."""
    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
    passing = _passing_gates(spans)
    passing.pop(f"precomputed_gate_{missing}")
    with pytest.raises(ValueError, match=f"precomputed_gate_{missing}"):
        gate_candidate(
            Factory(), sessions=[], stream_id="stream",
            q="How many kinds of pets did Alice adopt?", a="2", spans=spans,
            qtype="multi_hop", rng=random.Random(1), skip_dedup=True,
            enable_gate_mh=True, **passing,
        )
