"""The proposer sees whole sessions and cites its own evidence (2026-08-05).

Every non-multi-hop qtype used to be handed one pre-selected 3-turn excerpt, so
questions could only ever be about those three turns. These tests pin the two
properties that replaced it: the prompt shows the entire session, and the turns
a candidate is judged on are the ones it cited, not the ones it was offered.
"""

import json
import random

import pytest

from quarl.memsp.live_proposer import (
    WHOLE_SESSION_QTYPES,
    allocate_stage4_qtypes,
    build_proposer_row,
    choose_coverage_target,
    evidence_label_map,
    feasible_stage4_qtypes,
    min_evidence_ids,
    parse_candidate_details,
    provenance_turn_ids,
    retention_evidence_bundles,
    sample_stage4_qtype,
    stage4_evidence_pool,
)


def _window():
    prefix = [{"session_id": "s1", "timestamp": "1 Jan 2023", "turns": [
        {"speaker": "Mel", "text": "Mel adopted a dog named Rex in Berlin."},
        {"speaker": "Jon", "text": "Jon said congrats on Rex."},
        {"speaker": "Mel", "text": "Rex is a husky."},
        {"speaker": "Jon", "text": "Jon asked about the weather."},
    ]}]
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Mel moved with Rex to Munich on 3 March 2022."},
        {"speaker": "Jon", "text": "Jon asked how Rex likes Munich."},
        {"speaker": "Mel", "text": "Rex loves the Munich park."},
        {"speaker": "Jon", "text": "Jon plans to visit."},
        {"speaker": "Mel", "text": "Mel bought a red bicycle."},
    ]}]
    memory = [
        {"id": "m7", "fact": "Mel adopted Rex in Berlin", "source_span_ids": ["s1:1"]},
        {"id": "m8", "fact": "Rex is a husky", "source_span_ids": ["s1:3"]},
    ]
    return prefix, new, memory


def test_single_hop_pool_is_every_turn_of_the_new_sessions():
    prefix, new, memory = _window()
    citable, context, distance = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    assert distance == 0
    # every turn shown, every turn citable -- no 3-turn excerpt anywhere
    assert [span["span_id"] for span in context] == [f"s2:{i}" for i in range(1, 6)]
    assert citable == context


def test_temporal_shows_the_session_but_only_event_time_turns_are_citable():
    """Widening the VIEW must not widen what counts as evidence: without an
    event-time turn the only answerable "when" is the session timestamp already
    stapled to every memory entry, which was 73.8% of accepted temporal
    questions before the old sampler started filtering for event times."""
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    assert len(context) == 5
    assert [span["span_id"] for span in citable] == ["s2:1"]


def test_retention_pool_follows_one_memory_entry_with_only_local_context():
    prefix, new, memory = _window()
    citable, context, distance = stage4_evidence_pool(
        prefix, new, "retention", random.Random(0), memory_entries=memory
    )
    assert [span["span_id"] for span in context] == ["s1:2", "s1:3", "s1:4"]
    assert [span["span_id"] for span in citable] == ["s1:3"]
    assert distance == 1

    bundles = retention_evidence_bundles(prefix, new, memory)
    assert [bundle["memory_id"] for bundle in bundles] == ["m7", "m8"]
    assert [[span["span_id"] for span in bundle["spans"]] for bundle in bundles] == [
        ["s1:1"], ["s1:3"],
    ]
    assert [[span["span_id"] for span in bundle["context_spans"]] for bundle in bundles] == [
        ["s1:1", "s1:2"], ["s1:2", "s1:3", "s1:4"],
    ]


def test_retention_without_memory_provenance_is_infeasible_not_substituted():
    """An impossible type is excluded from the DRAW, never swapped afterwards:
    always substituting single_hop would bias the realized curriculum toward it.
    The pool builder raises so no caller can reintroduce the substitution."""
    prefix, new, _ = _window()
    feasible = feasible_stage4_qtypes(
        prefix, new, [], multi_hop_available=True
    )
    assert "retention" not in feasible
    assert {"single_hop", "multi_hop"} <= feasible
    with pytest.raises(ValueError, match="provenance-backed pre-write memory entry"):
        stage4_evidence_pool(prefix, new, "retention", random.Random(0), memory_entries=[])


def test_provenance_turn_ids_ignores_malformed_sources():
    assert provenance_turn_ids([
        {"source_span_ids": ["s1:1", "not-a-span", "s2:4"]},
        {"source_span_ids": None},
        {},
    ]) == {"s1:1", "s2:4"}


def test_prompt_prints_the_whole_session_with_context_turns_unlabelled():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    row = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0, context_spans=context
    )
    prompt = row["prompt"][1]["content"]
    for turn in new[0]["turns"]:
        assert turn["text"] in prompt
    assert "[E1 |" in prompt
    assert prompt.count("[-- |") == 4
    assert '"evidence_ids"' in prompt


def test_temporal_prompt_demonstrates_shared_natural_date_style():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    prompt = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0,
        context_spans=context,
    )["prompt"][1]["content"]

    assert '"answer":"16 December 2022"' in prompt
    assert 'not an ISO/numeric rewrite such as "2022-12-16"' in prompt
    assert "shortest COMPLETE evidence-grounded phrase or list" in prompt
    assert "Match the answer's precision to the evidence" in prompt
    assert "Never invent a day, month, year" in prompt


def test_session_prompt_forbids_unsupported_premises_and_photo_wrappers():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    prompt = build_proposer_row(
        "s2::k1j1", "s2", "single_hop", citable, index=0,
        context_spans=context,
    )["prompt"][1]["content"]
    assert "unsupported premise" in prompt
    assert 'Omit redundant wrappers such as "a photo of"' in prompt


def test_coverage_targets_spread_slots_across_span_identity_without_content_rules():
    spans = [
        {"span_id": f"s2:{index}", "source_kind": "current"}
        for index in range(1, 6)
    ]
    usage = {}
    targets = [
        choose_coverage_target(spans, usage, random.Random(slot))[0]
        for slot in range(5)
    ]

    assert set(targets) == {span["span_id"] for span in spans}
    assert set(usage.values()) == {1}


def test_proposer_prompt_requires_its_assigned_coverage_label():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    row = build_proposer_row(
        "s2::k1j1", "s2", "single_hop", citable, index=0,
        context_spans=context, required_evidence_ids=["s2:5"],
    )

    prompt = row["prompt"][1]["content"]
    labels = evidence_label_map(citable)
    required_label = next(label for label, span_id in labels.items() if span_id == "s2:5")
    assert f"COVERAGE TARGET:" in prompt
    assert f"[{required_label}]" in prompt
    assert row["extra_info"]["required_evidence_ids"] == ["s2:5"]


def test_whole_session_candidates_are_judged_on_the_turns_they_cite():
    prefix, new, memory = _window()
    citable, _, _ = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    labels = evidence_label_map(citable)
    raw = json.dumps({
        "evidence_ids": ["E5"],
        "question": "What colour was the bicycle Mel bought?",
        "answer": "red",
    })
    q, a, evidence_ids = parse_candidate_details(
        raw, "single_hop", set(labels.values()), labels, require_evidence=True
    )
    assert (q, a) == ("What colour was the bicycle Mel bought?", "red")
    assert evidence_ids == ["s2:5"]


def test_single_hop_needs_one_citation_multi_hop_still_needs_two():
    assert min_evidence_ids("single_hop") == 1
    assert min_evidence_ids("multi_hop") == 2
    empty = json.dumps({"evidence_ids": [], "question": "q", "answer": "a"})
    assert parse_candidate_details(
        empty, "single_hop", {"s2:1"}, None, require_evidence=True
    ) == (None, None, [])


def test_excerpt_era_two_field_schema_still_parses_when_evidence_not_required():
    """The offline factory keeps prompting for {question, answer}; requiring a
    citation is opt-in so that path is untouched."""
    raw = json.dumps({"question": "Where did Mel move?", "answer": "Munich"})
    assert parse_candidate_details(raw, "single_hop") == (
        "Where did Mel move?", "Munich", []
    )
    assert parse_candidate_details(
        raw, "single_hop", {"s2:1"}, None, require_evidence=True
    ) == (None, None, [])


def test_qtype_is_redrawn_per_candidate_so_one_window_covers_the_quota():
    """The collapse this replaced: one qtype per (window, step) meant a whole
    window's candidate set attempted one task, and 16 samples of one prompt are
    paraphrases of each other by construction."""
    quota = {"single_hop": 0.25, "multi_hop": 0.25, "temporal": 0.25, "retention": 0.25}
    drawn = {
        sample_stage4_qtype(quota, random.Random(slot), set(quota))
        for slot in range(16)
    }
    assert len(drawn) >= 3


def test_qtype_schedule_has_exact_counts_instead_of_random_underfill():
    quota = {
        "single_hop": 0.25,
        "multi_hop": 0.25,
        "temporal": 0.25,
        "retention": 0.25,
    }
    schedule = allocate_stage4_qtypes(
        quota, set(quota), 16, random.Random(7)
    )
    assert len(schedule) == 16
    assert {qtype: schedule.count(qtype) for qtype in quota} == {
        qtype: 4 for qtype in quota
    }


def test_temporal_life_stage_is_eligible_at_the_same_granularity_as_prompt_and_gate():
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Growing up, Mel spent summers with her grandmother."},
    ]}]
    feasible = feasible_stage4_qtypes([], new, [], multi_hop_available=False)
    assert feasible == {"single_hop", "temporal"}
    citable, _, _ = stage4_evidence_pool(
        [], new, "temporal", random.Random(0)
    )
    assert [span["span_id"] for span in citable] == ["s2:1"]


def test_retention_is_infeasible_without_a_prefix():
    _, new, memory = _window()
    feasible = feasible_stage4_qtypes([], new, memory, multi_hop_available=False)
    assert "retention" not in feasible


def test_temporal_without_an_event_time_turn_is_infeasible_not_substituted():
    """The old sampler fell back to "any excerpt" and trusted the instruction to
    make the proposer decline -- knowingly spending a rollout on a question whose
    only answerable form is the degenerate session-timestamp one."""
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Mel likes the park."},
        {"speaker": "Jon", "text": "Jon agrees."},
    ]}]
    feasible = feasible_stage4_qtypes([], new, [], multi_hop_available=False)
    assert feasible == {"single_hop"}
    with pytest.raises(ValueError, match="turn stating an event time"):
        stage4_evidence_pool([], new, "temporal", random.Random(0))


def test_infeasible_weight_is_redistributed_over_the_quota_not_dumped_on_one_type():
    """Renormalizing keeps the remaining types in their configured proportions;
    substituting a fixed type would hand all of temporal's 25% to single_hop."""
    quota = {"single_hop": 0.1, "multi_hop": 0.1, "temporal": 0.7, "retention": 0.1}
    feasible = {"single_hop", "multi_hop", "retention"}
    drawn = [
        sample_stage4_qtype(quota, random.Random(slot), feasible)
        for slot in range(400)
    ]
    assert set(drawn) == feasible
    # temporal's weight spread evenly over three equal-weight types (~1/3 each),
    # rather than single_hop absorbing all of it (~0.8)
    assert 0.25 < drawn.count("single_hop") / len(drawn) < 0.42


def test_a_qtype_the_episode_cannot_carry_is_never_drawn():
    quota = {"single_hop": 0.25, "temporal": 0.75}
    assert {
        sample_stage4_qtype(quota, random.Random(slot), {"single_hop"})
        for slot in range(50)
    } == {"single_hop"}


def test_no_feasible_qtype_raises_rather_than_inventing_one():
    with pytest.raises(ValueError, match="no configured qtype is feasible"):
        sample_stage4_qtype({"temporal": 1.0}, random.Random(0), {"single_hop"})


def test_an_episode_with_no_turns_raises_instead_of_an_empty_pool():
    empty = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": []}]
    with pytest.raises(ValueError, match="at least one dialogue turn"):
        stage4_evidence_pool([], empty, "single_hop", random.Random(0))


def test_missing_context_spans_raises_rather_than_reviving_the_excerpt_prompt():
    _, new, _ = _window()
    citable, _, _ = stage4_evidence_pool(
        [], new, "single_hop", random.Random(0), memory_entries=[]
    )
    with pytest.raises(ValueError, match="needs context_spans"):
        build_proposer_row("w", "s", "single_hop", citable, index=0)


def test_whole_session_qtypes_are_the_non_multihop_stage4_types():
    from quarl.memsp.question_factory import QTYPES

    assert set(WHOLE_SESSION_QTYPES) == set(QTYPES) - {"multi_hop"}
