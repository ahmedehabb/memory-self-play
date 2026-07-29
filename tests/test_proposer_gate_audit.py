import random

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
        {"span_id": "s1:1", "text": "Alice adopted a cat."},
        {"span_id": "s2:1", "text": "Alice adopted a dog."},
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
