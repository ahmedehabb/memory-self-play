import random

import pytest

from quarl.memsp.live_proposer import evidence_label_map, gate_candidate
from quarl.memsp.question_factory import (
    Factory, rank_memory_lines_by_overlap, support_ids_are_covered,
)


def test_rank_memory_lines_by_overlap_prefers_question_relevant_lines():
    # Writer sufficiency self-play hint selection (2026-08-07): a fixed,
    # non-learned lexical ranking, never the answer, to avoid leaking it and
    # to avoid depending on the solver's own learned search behavior.
    memory_text = "\n".join([
        "- CURRENT: Alice's dog is named Rex.",
        "- CURRENT: Alice enjoys pottery on weekends.",
        "- CURRENT: Bob moved to Chile last year.",
        "- CURRENT: Alice's favorite color is blue.",
    ])
    hint = rank_memory_lines_by_overlap(memory_text, "What is Alice's dog's name?", top_k=2)
    lines = hint.split("\n")
    assert len(lines) == 2
    assert "Rex" in hint
    # Original relative order preserved among the selected lines.
    assert lines[0] == "- CURRENT: Alice's dog is named Rex."


def test_rank_memory_lines_by_overlap_is_noop_under_top_k():
    memory_text = "- CURRENT: only one line."
    assert rank_memory_lines_by_overlap(memory_text, "anything?", top_k=5) == memory_text


def test_factory_chat_without_endpoint_raises_instead_of_silently_using_none_url():
    # 2026-08-07: base_url/model are now optional (gate_D-only construction
    # is common in the live trainer), but an actual chat() call with no
    # endpoint configured must fail loudly, not silently hit a client built
    # from the literal string "None".
    factory = Factory(dedup_threshold=0.7)
    with pytest.raises(RuntimeError, match="no judge endpoint configured"):
        factory.chat([{"role": "user", "content": "hi"}])


def test_support_ids_are_covered_accepts_bare_session_citation():
    # Bug found 2026-08-04 auditing real gate_A rejections: judges sometimes
    # cite a bare session id (e.g. "s11") rather than a specific inner turn
    # (e.g. "s11:11") when the whole session supports the claim -- equally
    # valid provenance, but the old strict `s(\d+):(\d+)` pattern required a
    # turn number and silently failed the coverage check, discarding
    # otherwise-unanimous "supported" verdicts and causing wrongful gate_A
    # rejections of correctly-grounded questions.
    spans = [{"span_id": "s11:11", "text": "x"}, {"span_id": "s11:14", "text": "y"}]
    assert support_ids_are_covered({"s11"}, spans) is True
    assert support_ids_are_covered({"s99"}, spans) is False
    assert support_ids_are_covered({"s11:12"}, spans) is True  # inner-turn case still works
    assert support_ids_are_covered(set(), spans) is False


def test_precomputed_gate_a_bypasses_the_judge_call():
    # Empirical alternative to gate_A (2026-08-04): when the caller supplies
    # an already-computed grounding result (from the batched solver-
    # verification pass), gate_candidate must use it directly and never call
    # the judge -- reducing judge dependence is the whole point.
    class _WouldAlwaysRejectIfCalledFactory(Factory):
        def __init__(self):
            self.distractors = 0
            self.dedup_threshold = 0.7

        def gate_a_details(self, q, a, spans, distractor_spans, rng):
            raise AssertionError("gate_A judge call must not happen when precomputed")

        def gate_mh_necessity_details(self, q, a, spans, distractor_spans, rng):
            return {"passed": True, "reason": "all_spans_necessary", "leave_one_out": []}

        def gate_b_details(self, q, a, spans, sessions, rng):
            return {"verdict": "unique", "question": q, "answer": a, "reason": "supported"}

        def gate_c_details(self, q, a):
            return {"passed": True}

    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    precomputed = {"passed": True, "supporting_span_ids": ["s1:1"], "empirical_f1": 0.9}
    rec = gate_candidate(
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, precomputed_gate_a=precomputed,
    )
    assert rec["valid"] is True
    assert rec["gates"]["A_grounding"] == {
        **precomputed,
        "semantic_role": "typed_quality_and_direct_evidence_support",
    }
    assert rec["evidence_source"] == "solver_verification"

    rejecting = {"passed": False, "supporting_span_ids": [], "empirical_f1": 0.0}
    rejected_rec = gate_candidate(
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True, precomputed_gate_a=rejecting,
    )
    assert rejected_rec["valid"] is False
    assert rejected_rec["reject_stage"] == "gate_A"

    soft_rec = gate_candidate(
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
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


def test_precomputed_gate_b_and_gate_c_bypass_the_judge_call():
    # Self-play alternatives to gate_B/gate_C (2026-08-07), mirroring
    # precomputed_gate_a above: when the caller supplies already-computed
    # solver-verification results for gates B and C, gate_candidate must use
    # them directly and never call the judge for either.
    class _WouldAlwaysRejectIfCalledFactory(Factory):
        def __init__(self):
            self.distractors = 0
            self.dedup_threshold = 0.7

        def gate_a_details(self, q, a, spans, distractor_spans, rng):
            raise AssertionError("gate_A judge call must not happen when precomputed")

        def gate_b_details(self, q, a, spans, sessions, rng):
            raise AssertionError("gate_B judge call must not happen when precomputed")

        def gate_c_details(self, q, a):
            raise AssertionError("gate_C judge call must not happen when precomputed")

    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    precomputed_a = {"passed": True, "supporting_span_ids": ["s1:1"], "empirical_f1": 0.9}

    passing_rec = gate_candidate(
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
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
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": False, "empirical_f1": 0.0},
    )
    assert rejected_by_b["valid"] is False
    assert rejected_by_b["reject_stage"] == "gate_B"

    shadowed_by_b = gate_candidate(
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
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
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What improved the school?", a="crumbling infrastructure",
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
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What improved the school?", a="2022-12-16",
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
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What improved the school?", a="crumbling infrastructure",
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
        _WouldAlwaysRejectIfCalledFactory(), sessions=[], stream_id="stream",
        q="What pet did Alice adopt?", a="cat", spans=spans, qtype="single_hop",
        rng=random.Random(1), skip_dedup=True,
        precomputed_gate_a=precomputed_a,
        precomputed_gate_b={"passed": True, "empirical_f1": 0.8},
        precomputed_gate_c={"passed": False, "empirical_f1": 0.9},
    )
    assert rejected_by_c["valid"] is False
    assert rejected_by_c["reject_stage"] == "gate_C"


class _PassingAuditFactory(Factory):
    def __init__(self):
        self.distractors = 0
        self.dedup_threshold = 0.7

    def gate_q_details(self, q, a, spans, qtype=None):
        return {"passed": True, "votes": [True], "details": ['{"verdict":"accept"}']}

    def gate_a_details(self, q, a, spans, distractor_spans, rng):
        return {
            "passed": True,
            "votes": [True],
            "answers": ['{"verdict":"supported"}'],
            "supporting_span_ids": [span["span_id"] for span in spans],
        }

    def gate_mh_necessity_details(self, q, a, spans, distractor_spans, rng):
        return {
            "passed": True,
            "reason": "all_spans_necessary",
            "leave_one_out": [{"removed_span_id": span["span_id"]} for span in spans],
        }

    def gate_b_details(self, q, a, spans, sessions, rng):
        return {
            "verdict": "unique",
            "question": q,
            "answer": a,
            "reason": "supported",
            "raw": '{"verdict":"supported"}',
        }

    def gate_c_details(self, q, a):
        return {
            "passed": True,
            "match_count": 0,
            "n_samples": 1,
            "attempts": [{"answer": "wrong", "matched": False, "error": None}],
        }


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
        _PassingAuditFactory(), sessions=[], stream_id="stream",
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
    # gate_Q/gate_MH default to disabled (2026-08-04); explicitly enable both
    # here since this test's purpose is verifying the FULL audit trail's
    # detail retention when every gate does run, not the on/off toggle itself.
    rec = gate_candidate(
        _PassingAuditFactory(),
        sessions=[],
        stream_id="stream",
        q="How many kinds of pets did Alice adopt?",
        a="2",
        spans=spans,
        qtype="multi_hop",
        rng=random.Random(1),
        skip_dedup=True,
        enable_gate_q=True,
        enable_gate_mh=True,
    )

    assert rec["valid"] is True
    assert rec["evidence_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["Q_solver_view"]["votes"] == [True]
    assert rec["gates"]["A_grounding"]["supporting_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["MH_necessity"]["reason"] == "all_spans_necessary"
    assert rec["gates"]["B_uniqueness"]["verdict"] == "unique"
    assert rec["gates"]["C_memory_necessity"]["attempts"][0]["answer"] == "wrong"
    assert rec["gates"]["D_novelty"]["deferred"] is True


def test_gate_q_and_gate_mh_are_skipped_by_default():
    # Dropped 2026-08-04 per user direction: LLM-taste/labeling audits, not
    # sufficiency or correctness checks (see live_proposer.py's gate_candidate
    # docstring for the full rationale, grounded in Skill-Self-Play's own
    # zero-judge-gate validity mechanism). A factory whose gate_q/gate_mh
    # would themselves reject anything confirms the candidate still passes
    # when those two are left at their new defaults -- they're never called.
    class _WouldAlwaysRejectFactory(_PassingAuditFactory):
        def gate_q_details(self, q, a, spans, qtype=None):
            raise AssertionError("gate_Q must not be called when disabled")

        def gate_mh_necessity_details(self, q, a, spans, distractor_spans, rng):
            raise AssertionError("gate_MH must not be called when disabled")

    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
    rec = gate_candidate(
        _WouldAlwaysRejectFactory(),
        sessions=[],
        stream_id="stream",
        q="How many kinds of pets did Alice adopt?",
        a="2",
        spans=spans,
        qtype="multi_hop",
        rng=random.Random(1),
        skip_dedup=True,
    )
    assert rec["valid"] is True
    assert rec["gates"]["Q_solver_view"] == {
        "passed": None, "skipped": True, "reason": "disabled_by_config"
    }
    assert rec["gates"]["MH_necessity"] == {
        "passed": None, "skipped": True, "reason": "disabled_by_config"
    }


class _MalformedChatFactory(Factory):
    """Real Factory whose judge always returns malformed/off-schema JSON.

    Regression test for the 2026-07-31 next-4-batch incident: gate_q_details,
    gate_a_details, gate_mh_necessity_details, and gate_b_details called
    json.loads() on judge output with no error handling, unlike
    generate_details a few lines above them, so a single truncated or
    off-schema judge response (observed live as both a JSONDecodeError and a
    schema ValueError within the first minute across 3 of 4 freshly launched
    arms) killed the entire Ray trainer instead of just failing that audit.
    """

    def __init__(self, out="not json"):
        self.distractors = 0
        self.necessity_samples = 1
        self.dedup_threshold = 0.7
        self.n_votes = 2
        self._out = out

    def chat(self, messages, temperature=0.7, max_tokens=200):
        return self._out


@pytest.mark.parametrize("bad_out", ["not json at all", '{"verdict": "accept"}extra', '{"unterminated'])
def test_gate_q_details_survives_malformed_judge_json(bad_out):
    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    result = _MalformedChatFactory(bad_out).gate_q_details("q?", "a", spans, qtype="single_hop")
    assert result["passed"] is False
    assert len(result["votes"]) == 2


@pytest.mark.parametrize("bad_out", ["not json at all", '{"verdict": "supported"}'])
def test_gate_a_details_survives_malformed_judge_json(bad_out):
    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    result = _MalformedChatFactory(bad_out).gate_a_details("q?", "a", spans, [], random.Random(1))
    assert result["passed"] is False
    assert result["supporting_span_ids"] == []


def test_gate_mh_necessity_details_survives_malformed_judge_json():
    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
    result = _MalformedChatFactory("not json").gate_mh_necessity_details(
        "q?", "a", spans, [], random.Random(1)
    )
    # Malformed judge output must default toward rejecting the multi-hop
    # candidate (evidence treated as "sufficient without this span"), the
    # same conservative direction as the other three gates, not toward
    # silently accepting an unverified composition.
    assert result["passed"] is False


def test_gate_b_details_survives_malformed_judge_json():
    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    result = _MalformedChatFactory("unexpected Gate B JSON fields").gate_b_details(
        "q?", "a", spans, sessions=[], rng=random.Random(1), audit_spans=spans
    )
    assert result["verdict"] == "reject"
    assert result["reason"] == "invalid_judge_json"


def test_gate_b_never_silently_falls_back_to_lexical_corpus_retrieval():
    spans = [{"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"}]
    result = _MalformedChatFactory("would otherwise be called").gate_b_details(
        "Which pet did Alice adopt?", "a cat", spans,
        sessions=[], rng=random.Random(1),
    )
    assert result["verdict"] == "reject"
    assert result["reason"] == "dense_audit_spans_required"
    assert result["retrieval_backend"] is None
