import random

import pytest

from quarl.memsp.live_proposer import gate_candidate
from quarl.memsp.question_factory import Factory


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


def test_live_candidate_retains_detailed_gate_audit():
    spans = [
        {"span_id": "s1:1", "text": "Alice adopted a cat.", "timestamp": "2023-01-01"},
        {"span_id": "s2:1", "text": "Alice adopted a dog.", "timestamp": "2023-01-02"},
    ]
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
    )

    assert rec["valid"] is True
    assert rec["evidence_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["Q_solver_view"]["votes"] == [True]
    assert rec["gates"]["A_grounding"]["supporting_span_ids"] == ["s1:1", "s2:1"]
    assert rec["gates"]["MH_necessity"]["reason"] == "all_spans_necessary"
    assert rec["gates"]["B_uniqueness"]["verdict"] == "unique"
    assert rec["gates"]["C_memory_necessity"]["attempts"][0]["answer"] == "wrong"
    assert rec["gates"]["D_novelty"]["deferred"] is True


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
        "q?", "a", spans, sessions=[], rng=random.Random(1)
    )
    assert result["verdict"] == "reject"
    assert result["reason"] == "invalid_judge_json"
