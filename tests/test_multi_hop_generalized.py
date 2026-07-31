"""Regression tests for exact-turn, retrieval-grounded multi-hop proposals."""

import json
import random

from quarl.memsp.live_proposer import (
    build_proposer_row,
    deduplicate_retrieved_memory_ids,
    exact_turn_spans,
    historical_spans_from_retrieved_ids,
    parse_candidate,
    parse_candidate_details,
    sample_stage4_task,
)
from quarl.memsp.question_factory import Factory, QTYPES, generation_schema


def _window():
    prefix = [{"session_id": "s1", "timestamp": "1 Jan 2023", "turns": [
        {"speaker": "Mel", "text": "Mel adopted a dog named Rex in Berlin."},
        {"speaker": "Jon", "text": "Jon said congrats on Rex."},
        {"speaker": "Mel", "text": "Rex is a husky."},
    ]}]
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Mel moved with Rex to Munich."},
        {"speaker": "Jon", "text": "Jon asked how Rex likes Munich."},
        {"speaker": "Mel", "text": "Rex loves the Munich park."},
    ]}]
    memory = [
        {"id": "m7", "fact": "Mel adopted Rex in Berlin", "source_span_ids": ["s1:1"]},
        {"id": "m8", "fact": "Rex is a husky", "source_span_ids": ["s1:3"]},
    ]
    return prefix, new, memory


def test_active_question_types_have_no_cross_time_or_update():
    assert QTYPES == ("single_hop", "multi_hop", "temporal", "retention")


def test_whole_current_session_is_rendered_as_exact_turns():
    _, new, _ = _window()
    spans = exact_turn_spans(new, "current")
    assert [span["span_id"] for span in spans] == ["s2:1", "s2:2", "s2:3"]
    assert all(span["source_kind"] == "current" for span in spans)
    assert spans[0]["text"] == "Mel: Mel moved with Rex to Munich."


def test_distant_turns_remain_independently_selectable():
    session = [{"session_id": "s9", "timestamp": "t", "turns": [
        {"speaker": "A", "text": f"turn {index}"} for index in range(1, 11)
    ]}]
    spans = exact_turn_spans(session, "current")
    assert spans[0]["span_id"] == "s9:1"
    assert spans[-1]["span_id"] == "s9:10"
    assert len(spans) == 10


def test_retrieved_memory_ids_map_only_to_exact_raw_provenance():
    prefix, _, memory = _window()
    spans = historical_spans_from_retrieved_ids(prefix, memory, ["m8", "m7"])
    assert [span["span_id"] for span in spans] == ["s1:3", "s1:1"]
    assert [span["retrieved_memory_id"] for span in spans] == ["m8", "m7"]
    assert all(span["source_kind"] == "historical" for span in spans)


def test_batched_search_union_deduplicates_only_exact_memory_ids():
    results = [
        [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}],
        [{"id": "m4"}, {"id": "m2"}, {"id": "m5"}],
        [{"document": {"id": "m6"}}],
    ]
    assert deduplicate_retrieved_memory_ids(results) == [
        "m1", "m4", "m6", "m2", "m3", "m5",
    ]
    assert deduplicate_retrieved_memory_ids(results, limit=4) == [
        "m1", "m4", "m6", "m2",
    ]


def test_mapping_deduplicates_turns_but_does_no_semantic_selection():
    prefix, _, memory = _window()
    memory.append({
        "id": "m9",
        "fact": "A duplicate memory representation",
        "source_span_ids": ["s1:1", "unknown:2"],
    })
    spans = historical_spans_from_retrieved_ids(prefix, memory, ["m7", "m9"])
    assert [span["span_id"] for span in spans] == ["s1:1"]


def test_multihop_prompt_has_one_pool_and_no_relation_taxonomy():
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    row = build_proposer_row("w", "stream", "multi_hop", spans, 0)
    prompt = row["prompt"][1]["content"]
    assert "CURRENT SESSION:" in prompt
    assert "RETRIEVED HISTORICAL EVIDENCE:" in prompt
    assert "s2:1" in prompt and "s2:3" in prompt and "s1:1" in prompt
    assert "relation label" in prompt
    assert '"evidence_ids"' in prompt
    assert "Allowed relations" not in prompt
    assert "fact_from_excerpt" not in prompt


def test_multihop_schema_and_parser_use_evidence_ids():
    assert generation_schema("multi_hop") == (
        '{"evidence_ids":["s1:1","s2:3"],"question":"...","answer":"..."}'
    )
    raw = json.dumps({
        "evidence_ids": ["s2:1", "s1:3"],
        "question": "What breed is the dog Mel moved with to Munich?",
        "answer": "husky",
    })
    q, a, evidence_ids = parse_candidate_details(
        raw, "multi_hop", {"s2:1", "s1:3"}
    )
    assert (q, a) == ("What breed is the dog Mel moved with to Munich?", "husky")
    assert evidence_ids == ["s2:1", "s1:3"]
    assert parse_candidate(raw, "multi_hop") == (q, a)


def test_multihop_parser_rejects_bad_evidence_contracts():
    base = {
        "question": "What breed is Mel's dog?",
        "answer": "husky",
    }
    for evidence_ids in (
        ["s1:1"],
        ["s1:1", "s1:1"],
        ["s1:1", "invented:4"],
    ):
        raw = json.dumps({**base, "evidence_ids": evidence_ids})
        assert parse_candidate_details(
            raw, "multi_hop", {"s1:1", "s2:1"}
        ) == (None, None, [])


def test_multihop_can_be_sampled_without_prefix_history():
    _, new, _ = _window()
    qtype, _, _ = sample_stage4_task(
        [], new, {"multi_hop": 1.0}, random.Random(0), memory_entries=[]
    )
    assert qtype == "multi_hop"


def test_retention_still_requires_prewrite_memory_provenance():
    prefix, new, memory = _window()
    qtype, spans, distance = sample_stage4_task(
        prefix, new, {"retention": 1.0}, random.Random(0), memory_entries=memory
    )
    assert qtype == "retention"
    assert spans[0]["session_id"] == "s1"
    assert distance == 1


class _JudgeFactory(Factory):
    def __init__(self, response):
        self.response = response
        self.n_votes = 1

    def chat(self, messages, temperature=0.7, max_tokens=200):
        return self.response


def test_gate_a_accepts_numeric_canonical_answer():
    response = json.dumps({
        "verdict": "supported",
        "canonical_answer": 4,
        "supporting_span_ids": ["s9:2"],
    })
    spans = [{
        "session_id": "s9",
        "timestamp": "t",
        "span_id": "s9:2",
        "text": "four years",
    }]
    result = _JudgeFactory(response).gate_a_details(
        "How many years?", "4", spans, [], random.Random(0)
    )
    assert result["passed"] is True
