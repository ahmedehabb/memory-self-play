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
    filter_multihop_bundles_by_raw_bridge,
    frontier_multihop_bundles,
    historical_spans_from_retrieved_ids,
    multihop_evidence_bundles,
    filter_multihop_search_results,
    multihop_search_queries,
    parse_candidate,
    parse_candidate_details,
    sample_stage4_qtype,
)
from quarl.memsp.question_factory import Factory, QTYPES, generation_schema


def test_multi_hop_queries_require_distinctive_content_beyond_speaker_and_filler():
    turns = [
        {"text": "Maria: Thanks John, that is really great!"},
        {"text": "John: The community meeting focused on education infrastructure."},
    ]
    queries = multihop_search_queries(turns)
    assert queries[0] == ""
    assert queries[1].startswith("john ")
    assert {"meeting", "education", "infrastructure"} <= set(
        queries[1].split()
    )
    assert "community" not in queries[1].split()


def test_multihop_queries_ignore_photo_captions_and_generic_social_themes():
    turns = [{
        "text": (
            "John: Your support made a positive impact in our community. "
            "[shared photo: people working on a brick wall]"
        )
    }]
    assert multihop_search_queries(turns) == [""]


def test_multi_hop_retrieval_drops_name_only_matches_before_bundling():
    turns = [{"text": "John: The community meeting focused on education."}]
    results = [[
        {"document": {"id": "m1", "fact": "John enjoys family pizza nights."}},
        {"document": {"id": "m2", "fact": "John advocated for education funding."}},
    ]]
    filtered = filter_multihop_search_results(turns, results)
    assert [hit["document"]["id"] for hit in filtered[0]] == ["m2"]


def test_dense_multi_hop_retrieval_is_not_forced_through_lexical_overlap():
    turns = [{"text": "John: The community meeting focused on schools."}]
    semantic_hit = {
        "document": {"id": "m1", "fact": "John advocated for education funding."}
    }
    assert filter_multihop_search_results(
        turns, [[semantic_hit]], backend="dense"
    ) == [[semantic_hit]]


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
    """2026-09-03: multi_hop now goes through the same free-form
    SESSION_PROMPT path as every other qtype -- one combined pool, no
    CURRENT/RETRIEVED split, no relation_kind or relation-label vocabulary
    at all (see program.md 2026-09-03 "DECISION: remove graph/relation
    multi-hop machinery").
    """
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    row = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=spans,
    )
    # 2026-09-16: static rules/output-contract JSON now live in the system
    # message (only per-call data is in the task message) -- see
    # SESSION_STATIC_RULES's comment in live_proposer.py. Check the
    # combined system+task text the model actually sees.
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]
    assert "CURRENT EVIDENCE BUNDLE:" not in prompt
    assert "RETRIEVED HISTORICAL EVIDENCE:" not in prompt
    assert "relation label" not in prompt
    assert "relation_kind" not in prompt
    assert '"evidence_ids"' in prompt
    assert "Allowed relations" not in prompt
    assert "fact_from_excerpt" not in prompt
    # Evidence is cited by dense per-pool labels; the raw sparse span IDs the
    # proposer used to mistranscribe are no longer part of its alphabet, and
    # the label alphabet itself is salted per pool (Consolidated Diagnosis
    # section 6) so it can never collide with plain English.
    labels = evidence_label_map(spans)
    assert len(labels) == len(spans)
    assert len(set(labels.values())) == len(spans)
    for label in labels:
        assert f"[{label} | timestamp=" in prompt
    for span_id in labels.values():
        assert span_id not in prompt


def test_multihop_prompt_marks_historical_spans_so_the_model_can_tell_them_apart():
    """2026-09-03: without any CURRENT/RETRIEVED section split, the model has
    no way to know which E-labels are from the ongoing conversation versus
    an earlier session except an explicit per-span marker -- live generation
    showed the model's own reasoning misidentifying a historical span as
    current, and every candidate in that step then failed the multi_hop
    cross-session citation contract (program.md 2026-09-03 "v12 live
    verification, bug #3"). This is a factual origin marker, not a relation
    classification, so it does not reintroduce any relation-kind taxonomy.
    """
    prefix, new, memory = _window()
    current_spans = exact_turn_spans(new, "current")
    historical_spans = historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    spans = current_spans + historical_spans
    prompt = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=spans,
    )["prompt"][1]["content"]
    labels = evidence_label_map(spans)
    label_by_span = {span_id: label for label, span_id in labels.items()}
    for span in current_spans:
        label = label_by_span[span["span_id"]]
        line = next(l for l in prompt.splitlines() if l.startswith(f"[{label} |"))
        assert "from an earlier session" not in line
    for span in historical_spans:
        label = label_by_span[span["span_id"]]
        line = next(l for l in prompt.splitlines() if l.startswith(f"[{label} |"))
        assert "from an earlier session" in line


def test_multihop_keeps_each_current_query_with_only_its_retrieved_history():
    prefix, new, memory = _window()
    current = exact_turn_spans(new, "current")
    results = [
        [{"id": "m7"}],
        [{"id": "m8"}],
        [],
    ]
    bundles = multihop_evidence_bundles(
        prefix, memory, current, results, current_context_radius=0
    )
    assert [bundle["anchor_span_id"] for bundle in bundles] == ["s2:1", "s2:2"]
    assert [bundle["retrieved_memory_ids"] for bundle in bundles] == [["m7"], ["m8"]]
    assert [[span["span_id"] for span in bundle["spans"]] for bundle in bundles] == [
        ["s2:1", "s1:1"],
        ["s2:2", "s1:3"],
    ]
    assert all(
        {span["source_kind"] for span in bundle["spans"]}
        == {"current", "historical"}
        for bundle in bundles
    )

    with_context = multihop_evidence_bundles(
        prefix, memory, current, results, current_context_radius=1
    )[1]
    assert [
        span["span_id"] for span in with_context["current_context_spans"]
    ] == ["s2:1", "s2:2", "s2:3"]
    # Local neighbors resolve references but cannot contribute answer evidence
    # to a historical pair they were not used to retrieve.
    assert [span["span_id"] for span in with_context["spans"]] == [
        "s2:2", "s1:3",
    ]


def test_multihop_emits_one_memory_hit_per_bundle_in_rank_interleaved_order():
    prefix, new, memory = _window()
    current = exact_turn_spans(new, "current")
    results = [
        [{"id": "m7"}, {"id": "m8"}],
        [{"id": "m8"}, {"id": "m7"}],
        [],
    ]

    bundles = multihop_evidence_bundles(
        prefix, memory, current, results, current_context_radius=0
    )

    assert [bundle["retrieved_memory_ids"] for bundle in bundles] == [
        ["m7"], ["m8"], ["m8"], ["m7"],
    ]
    assert [bundle["search_rank"] for bundle in bundles] == [1, 1, 2, 2]
    assert all(len(bundle["retrieved_memory_ids"]) == 1 for bundle in bundles)
    assert [
        bundle["retrieved_memory_ids"]
        for bundle in frontier_multihop_bundles(bundles)
    ] == [["m7"], ["m8"]]


def test_bm25_bundle_filter_requires_summary_link_to_survive_in_raw_provenance():
    bundles = [
        {
            "bundle_id": "unsupported-summary-link",
            "spans": [
                {"source_kind": "current", "text": "John: John joined aerial yoga."},
                {"source_kind": "historical", "text": "Maria: Maria donated a bicycle."},
            ],
        },
        {
            "bundle_id": "raw-link",
            "spans": [
                {"source_kind": "current", "text": "John: John returned to aerial yoga."},
                {"source_kind": "historical", "text": "John: John started aerial yoga."},
            ],
        },
    ]
    kept = filter_multihop_bundles_by_raw_bridge(bundles, backend="bm25")
    assert [bundle["bundle_id"] for bundle in kept] == ["raw-link"]
    assert kept[0]["raw_bridge_terms"] == ["aerial", "yoga"]
    # Semantic retrieval must not be silently converted into a lexical gate.
    assert len(filter_multihop_bundles_by_raw_bridge(
        bundles, backend="dense"
    )) == 2


def test_multihop_labels_follow_prompt_reading_order():
    """Label numbering must match the order the prompt prints evidence in."""
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    labels = evidence_label_map(spans)
    prompt = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=spans,
    )["prompt"][1]["content"]
    # dict insertion order IS pool reading order (evidence_label_map builds it
    # via one enumerate() over that same order); do not assume anything about
    # the label string's own shape.
    ordered_labels = list(labels)
    positions = [prompt.index(f"[{label} |") for label in ordered_labels]
    assert positions == sorted(positions)
    current_ids = {s["span_id"] for s in spans if s.get("source_kind") == "current"}
    current_positions = [
        i for i, label in enumerate(ordered_labels) if labels[label] in current_ids
    ]
    historical_positions = [
        i for i, label in enumerate(ordered_labels) if labels[label] not in current_ids
    ]
    # every current-session span is labelled before any historical one
    assert max(current_positions) < min(historical_positions)


def test_multihop_prompt_requires_minimal_complete_answers_without_length_cap():
    """2026-09-03: multi_hop's answer-format guidance now comes from the
    same generic SESSION_PROMPT rules block every qtype shares, not a
    multi-hop-specific "no fixed character or word cap" sentence -- the
    generic rules convey the same no-truncation intent in different words.
    """
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    # Production multi-hop views always contain both temporal sides. This test
    # only inspects prompt wording, so mark one fixture turn historical rather
    # than constructing an impossible current-only multi-hop prompt.
    spans[-1] = {**spans[-1], "source_kind": "historical"}
    # 2026-09-16: QTYPE_GENERATION_RULES["multi_hop"] moved into the row's
    # SYSTEM message -- see SESSION_STATIC_RULES's comment in
    # live_proposer.py. Check the combined system+task text.
    row = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=spans,
    )
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]
    assert "120 characters" not in prompt
    normalized_prompt = " ".join(prompt.casefold().split())
    assert "do not shorten a specific answer" in normalized_prompt
    assert "preserve every" in normalized_prompt


def test_candidate_parser_keeps_long_but_complete_answer_values():
    answer = (
        "the community gardening club for families displaced by the flood, "
        "including its weekend food-distribution and school-supply program"
    )
    assert len(answer) >= 120
    raw = json.dumps({
        "evidence_ids": ["E1"],
        "question": "Which community program did Alice establish?",
        "answer": answer,
    })
    question, parsed_answer, evidence_ids = parse_candidate_details(
        raw,
        qtype="retention",
        allowed_evidence_ids={"s1:1"},
        evidence_label_map={"E1": "s1:1"},
        require_evidence=True,
    )
    assert question == "Which community program did Alice establish?"
    assert parsed_answer == answer
    assert evidence_ids == ["s1:1"]


def test_candidate_answer_leakage_uses_phrase_boundaries_not_stems():
    safe = json.dumps({
        "evidence_ids": ["E1"],
        "question": "Which artistic practice did Alice pursue?",
        "answer": "art",
    })
    assert parse_candidate_details(
        safe, qtype="single_hop", allowed_evidence_ids={"s1:1"},
        evidence_label_map={"E1": "s1:1"}, require_evidence=True,
    )[:2] == ("Which artistic practice did Alice pursue?", "art")

    leaked = json.dumps({
        "evidence_ids": ["E1"],
        "question": "Was the answer art?",
        "answer": "art",
    })
    assert parse_candidate_details(
        leaked, qtype="single_hop", allowed_evidence_ids={"s1:1"},
        evidence_label_map={"E1": "s1:1"}, require_evidence=True,
    ) == (None, None, [])


def test_candidate_parser_preserves_answer_articles_verbatim():
    raw = json.dumps({
        "evidence_ids": ["E1"],
        "question": "Which novel did Alice finish?",
        "answer": "A Little Life",
    })
    assert parse_candidate_details(
        raw, qtype="single_hop", allowed_evidence_ids={"s1:1"},
        evidence_label_map={"E1": "s1:1"}, require_evidence=True,
    ) == ("Which novel did Alice finish?", "A Little Life", ["s1:1"])


def test_multihop_labels_resolve_to_span_ids_and_reject_unknown_labels():
    prefix, new, memory = _window()
    spans = exact_turn_spans(new, "current")
    spans += historical_spans_from_retrieved_ids(prefix, memory, ["m7"])
    labels = evidence_label_map(spans)
    first, second = list(labels)[0], list(labels)[-1]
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
        "evidence_ids": [first, f"{second}_nonexistent"],
        "question": "q", "answer": "a",
    })
    assert parse_candidate_details(
        beyond, "multi_hop", set(labels.values()), labels
    ) == (None, None, [])

    # a raw span ID is no longer a citation the proposer may use
    raw_span = json.dumps({
        "evidence_ids": [labels[first], labels[second]],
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
