"""Regression tests for exact-turn, retrieval-grounded multi-hop proposals."""

import json
import re
import random

import pytest

from quarl.memsp.live_proposer import (
    build_proposer_row,
    deduplicate_retrieved_memory_ids,
    evidence_label_map,
    exact_turn_spans,
    historical_spans_from_retrieved_ids,
    parse_candidate,
    parse_candidate_details,
    sample_stage4_qtype,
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
        "source_span_ids": ["s1:1"],
    })
    spans = historical_spans_from_retrieved_ids(prefix, memory, ["m7", "m9"])
    assert [span["span_id"] for span in spans] == ["s1:1"]


def test_retrieval_identity_and_provenance_corruption_fail_loudly():
    prefix, _, memory = _window()
    with pytest.raises(ValueError, match="invalid entry id"):
        deduplicate_retrieved_memory_ids([[{"id": "m0"}]])
    with pytest.raises(ValueError, match="unknown memory id"):
        historical_spans_from_retrieved_ids(prefix, memory, ["m99"])

    duplicate = memory + [{**memory[0], "fact": "hidden replacement"}]
    with pytest.raises(ValueError, match="duplicate memory id"):
        historical_spans_from_retrieved_ids(prefix, duplicate, ["m7"])

    bad_provenance = [{**memory[0], "source_span_ids": ["missing:1"]}, memory[1]]
    with pytest.raises(ValueError, match="unknown source span"):
        historical_spans_from_retrieved_ids(prefix, bad_provenance, ["m7"])


def test_multihop_prompt_has_one_pool_and_no_relation_taxonomy():
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    row = build_proposer_row("w", "stream", "multi_hop", spans, 0)
    prompt = row["prompt"][1]["content"]
    assert "CURRENT SESSION:" in prompt
    assert "RETRIEVED HISTORICAL EVIDENCE:" in prompt
    assert "relation label" in prompt
    assert '"evidence_ids"' in prompt
    assert "Allowed relations" not in prompt
    assert "fact_from_excerpt" not in prompt
    # Evidence is cited by dense E# labels; the raw sparse span IDs the
    # proposer used to mistranscribe are no longer part of its alphabet.
    labels = evidence_label_map(spans)
    assert set(labels) == {f"E{i}" for i in range(1, len(spans) + 1)}
    for label in labels:
        assert f"[{label} | timestamp=" in prompt
    for span_id in labels.values():
        assert span_id not in prompt


def test_multihop_labels_follow_prompt_reading_order():
    """Label numbering must match the order the prompt prints evidence in."""
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    labels = evidence_label_map(spans)
    prompt = build_proposer_row("w", "stream", "multi_hop", spans, 0)["prompt"][1]["content"]
    positions = [prompt.index(f"[{label} |") for label in sorted(labels, key=lambda x: int(x[1:]))]
    assert positions == sorted(positions)
    current_ids = {s["span_id"] for s in spans if s.get("source_kind") == "current"}
    # every current-session span is labelled before any historical one
    current_labels = {int(k[1:]) for k, v in labels.items() if v in current_ids}
    assert max(current_labels) == len(current_labels)


def test_multihop_answer_length_limit_is_stated_not_just_enforced():
    """442 of 1,133 real parse rejections were over-long verbatim turn copies."""
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    prompt = build_proposer_row("w", "stream", "multi_hop", spans, 0)["prompt"][1]["content"]
    assert "120 characters" in prompt
    assert "Speaker:" in prompt


def test_multihop_labels_resolve_to_span_ids_and_reject_unknown_labels():
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    labels = evidence_label_map(spans)
    first, second = "E1", f"E{len(labels)}"
    raw = json.dumps({
        "evidence_ids": [first, second],
        "question": "What breed is the dog Mel moved with to Munich?",
        "answer": "husky",
    })
    q, a, evidence_ids = parse_candidate_details(
        raw, "multi_hop", set(labels.values()), labels
    )
    assert (q, a) == ("What breed is the dog Mel moved with to Munich?", "husky")
    # downstream gating/provenance still receives exact span IDs
    assert evidence_ids == [labels[first], labels[second]]

    beyond = json.dumps({
        "evidence_ids": ["E1", f"E{len(labels) + 5}"],
        "question": "q", "answer": "a",
    })
    assert parse_candidate_details(
        beyond, "multi_hop", set(labels.values()), labels
    ) == (None, None, [])

    # a raw span ID is no longer a citation the proposer may use
    raw_span = json.dumps({
        "evidence_ids": [labels["E1"], labels[second]],
        "question": "q", "answer": "a",
    })
    assert parse_candidate_details(
        raw_span, "multi_hop", set(labels.values()), labels
    ) == (None, None, [])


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


def test_temporal_instruction_asks_for_event_time_not_the_recording_date():
    """73.8% of accepted temporal training questions asked when something was
    *said*, whose answer is just the session timestamp attached to every entry.
    0% of validation temporal questions are that shape -- the curriculum was
    training the exact behaviour the metric penalises."""
    from quarl.memsp.question_factory import GEN_INSTRUCTIONS

    temporal = GEN_INSTRUCTIONS["temporal"]
    assert "WHEN AN EVENT HAPPENED" in temporal
    # the undated-event protection must survive, expressed as a decline
    assert "Never assign the session date to an undated event" in temporal
    assert "return empty question and answer strings" in temporal
    assert "do NOT fall back to" in temporal
    # an anchored weekday answer is explicitly permitted and must not collide
    # with gate_T's bare-relative-answer rejection
    assert "the Tuesday before 20 July 2023" in temporal
    assert not re.search(
        r"\b(?:today|yesterday|tomorrow|recently|last\s+\w+|next\s+\w+|\d+\s+\w+\s+ago)\b",
        "the Tuesday before 20 July 2023", re.I,
    )


def test_multihop_does_not_require_prefix_history():
    """A stream's very first window has no prefix, and multi_hop must still be
    drawable there -- its evidence pool starts from the current session's own
    turns, with retrieved history as a bonus."""
    assert sample_stage4_qtype(
        {"multi_hop": 1.0}, random.Random(0), {"single_hop", "multi_hop"}
    ) == "multi_hop"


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
