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


def test_temporal_shows_the_session_and_keeps_all_raw_turns_citable():
    """A finite time-expression regex cannot define semantic temporal evidence."""
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    assert len(context) == 5
    assert citable == context
    assert [span["span_id"] for span in citable] == [f"s2:{i}" for i in range(1, 6)]


def test_retention_is_never_live_generated():
    """2026-09-04: retention removed from live generation entirely -- a
    freshly-generated retention question tests a fact the CURRENT writer
    candidates structurally cannot influence if already lost upstream (real
    causal-credit problem). Retention testing is filled by resampling
    previously-verified reservoir questions instead, not by asking
    stage4_evidence_pool/feasible_stage4_qtypes for it."""
    prefix, new, memory = _window()
    feasible = feasible_stage4_qtypes(
        prefix, new, memory, multi_hop_available=True
    )
    assert "retention" not in feasible
    with pytest.raises(ValueError, match="does not build 'retention' pools"):
        stage4_evidence_pool(prefix, new, "retention", random.Random(0), memory_entries=memory)


def test_literal_multihop_defers_generic_bridge_semantics_to_model_gate():
    from quarl.memsp.multihop_literal import literal_coherence_contract_violation

    generic_scope = {
        "historical_subject": "Tim",
        "current_subject": "John",
        "relation_kind": "state_progression",
        "shared_scope": "photo",
        "historical_support_quote": "I won a basketball tournament in this photo",
        "current_support_quote": "I opened a bakery in this photo",
        "historical_answer_component": "won a basketball tournament",
        "current_answer_component": "opened a bakery",
        "information_need": "what the photos report",
    }
    assert literal_coherence_contract_violation(generic_scope) is None

    vacuous_value = {
        "historical_subject": "John",
        "current_subject": "Tim",
        "relation_kind": "state_progression",
        "shared_scope": "joining a club",
        "historical_support_quote": "I just joined a club",
        "current_support_quote": "I joined a travel club",
        "historical_answer_component": "just joined",
        "current_answer_component": "joined a travel club",
        "information_need": "which clubs they joined",
    }
    assert literal_coherence_contract_violation(vacuous_value) is None


def test_temporal_prompt_prints_the_whole_session_as_semantically_citable():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    row = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0, context_spans=context
    )
    # 2026-09-16: the output-contract JSON now lives in the system message
    # -- see SESSION_STATIC_RULES's comment in live_proposer.py. Check the
    # combined system+task text the model actually sees.
    prompt = row["prompt"][1]["content"]
    full = row["prompt"][0]["content"] + prompt
    for turn in new[0]["turns"]:
        assert turn["text"] in prompt
    for label in evidence_label_map(citable):
        assert f"[{label} |" in prompt
    assert "[-- |" not in prompt
    assert '"evidence_ids"' in full


def test_temporal_prompt_demonstrates_shared_natural_date_style():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    # 2026-09-16: QTYPE_GENERATION_RULES["temporal"] moved into the row's
    # SYSTEM message -- see SESSION_STATIC_RULES's comment in
    # live_proposer.py. Check the combined system+task text.
    row = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0,
        context_spans=context,
    )
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]

    assert '"answer":"16 December 2022"' in prompt
    assert 'not an ISO/numeric rewrite such as "2022-12-16"' in prompt
    assert "COMPLETE evidence-grounded phrase or list" in prompt
    assert "Match the answer's precision to the evidence" in prompt
    assert "Never invent a day, month, year" in prompt


def test_focus_turns_render_as_labels_and_default_to_any():
    """2026-09-30: FOCUS TURNS are a preference line in the task message; every
    turn stays shown and citable exactly as without a focus."""
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "temporal", random.Random(0), memory_entries=memory
    )
    baseline = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0, context_spans=context,
    )["prompt"][1]["content"]
    assert "FOCUS TURNS: (any)" in baseline and "ALREADY PROPOSED" not in baseline
    focus_ids = [str(sp["span_id"]) for sp in citable[:2]]
    focused_row = build_proposer_row(
        "s2::k1j1", "s2", "temporal", citable, index=0, context_spans=context,
        focus_span_ids=focus_ids,
    )
    focused = focused_row["prompt"][1]["content"]
    line = focused.splitlines()[0]
    assert line.startswith("FOCUS TURNS: [") and line.count("[") == 2
    assert "ask about a fact stated in those turns" in focused_row["prompt"][0]["content"]
    # the conversation block is identical: nothing is hidden or restricted
    assert focused.split("CONVERSATION:")[1] == baseline.split("CONVERSATION:")[1]


def test_assign_focus_windows_deals_distinct_windows_and_rotates():
    from quarl.memsp.live_proposer import assign_focus_windows, focus_adherence
    spans = [{"span_id": f"s3:{i}", "text": f"Ana said something long enough number {i} yesterday"
              if i % 3 else "ok", "timestamp": "1 May 2023"} for i in range(1, 13)]
    qtypes = ["single_hop", "single_hop", "temporal", "temporal", "multi_hop", "multi_hop"]
    out = assign_focus_windows(spans, qtypes, random.Random(3))
    assert len(out) == 6 and all(out)
    assert out[0] != out[1]                      # sibling single-hop windows differ
    assert out[2] != out[3]                      # sibling temporal windows differ
    assert out[4] != out[5] and len(out[4]) == 1 # one current turn per multi-hop slot
    assert all(len(w) <= 4 for w in out)
    for w in out[4:]:                            # multi-hop anchors are fact-bearing turns
        assert spans[int(w[0].split(":")[1]) - 1]["text"] != "ok"
    # different seeds cut the session at different offsets
    other = assign_focus_windows(spans, qtypes, random.Random(4))
    assert set(map(tuple, out[:2])) != set(map(tuple, other[:2])) or out[0] != other[0]
    assert focus_adherence(["s3:2", "s3:9"], out[0]) in (True, False)
    assert focus_adherence(["s3:2"], []) is None
    assert assign_focus_windows([], qtypes, random.Random(0)) == [[] for _ in qtypes]


def test_session_prompt_forbids_unsupported_premises_and_photo_wrappers():
    prefix, new, memory = _window()
    citable, context, _ = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    # 2026-09-16: QTYPE_GENERATION_RULES["single_hop"] moved into the row's
    # SYSTEM message -- see SESSION_STATIC_RULES's comment in
    # live_proposer.py. Check the combined system+task text.
    row = build_proposer_row(
        "s2::k1j1", "s2", "single_hop", citable, index=0,
        context_spans=context,
    )
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]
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
    # 2026-09-16: renamed from "COVERAGE TARGET:" to "REQUIRED EVIDENCE
    # LABELS:" -- see _coverage_requirement's call site in live_proposer.py.
    assert "REQUIRED EVIDENCE LABELS:" in prompt
    assert f"[{required_label}]" in prompt
    assert row["extra_info"]["required_evidence_ids"] == ["s2:5"]


def test_whole_session_candidates_are_judged_on_the_turns_they_cite():
    prefix, new, memory = _window()
    citable, _, _ = stage4_evidence_pool(
        prefix, new, "single_hop", random.Random(0), memory_entries=memory
    )
    labels = evidence_label_map(citable)
    label_for_s2_5 = next(label for label, span_id in labels.items() if span_id == "s2:5")
    raw = json.dumps({
        "evidence_ids": [label_for_s2_5],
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
    quota = {"single_hop": 1 / 3, "multi_hop": 1 / 3, "temporal": 1 / 3}
    drawn = {
        sample_stage4_qtype(quota, random.Random(slot), set(quota))
        for slot in range(16)
    }
    assert len(drawn) >= 3


def test_qtype_schedule_has_exact_counts_instead_of_random_underfill():
    quota = {
        "single_hop": 1 / 3,
        "multi_hop": 1 / 3,
        "temporal": 1 / 3,
    }
    schedule = allocate_stage4_qtypes(
        quota, set(quota), 15, random.Random(7)
    )
    assert len(schedule) == 15
    assert {qtype: schedule.count(qtype) for qtype in quota} == {
        qtype: 5 for qtype in quota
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


def test_temporal_without_an_obvious_time_phrase_remains_semantically_audited():
    """Structural scheduling must not mistake a finite regex for semantics.

    This view may yield a model abstention, but it may not be rewritten into a
    different qtype or reduced to a regex-selected citation subset.
    """
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Mel likes the park."},
        {"speaker": "Jon", "text": "Jon agrees."},
    ]}]
    feasible = feasible_stage4_qtypes([], new, [], multi_hop_available=False)
    assert feasible == {"single_hop", "temporal"}
    citable, context, _ = stage4_evidence_pool(
        [], new, "temporal", random.Random(0)
    )
    assert citable == context
    assert [span["span_id"] for span in citable] == ["s2:1", "s2:2"]


def test_temporal_relations_do_not_need_a_lexical_time_regex_match():
    new = [{"session_id": "s2", "timestamp": "1 Feb 2023", "turns": [
        {"speaker": "Mel", "text": "Before I moved to Germany, I played football."},
        {"speaker": "Mel", "text": "After graduation, I started coaching basketball."},
    ]}]
    citable, _, _ = stage4_evidence_pool(
        [], new, "temporal", random.Random(0)
    )
    assert [span["span_id"] for span in citable] == ["s2:1", "s2:2"]


def test_infeasible_weight_is_redistributed_over_the_quota_not_dumped_on_one_type():
    """Renormalizing keeps the remaining types in their configured proportions;
    substituting a fixed type would hand all of temporal's 80% to single_hop."""
    quota = {"single_hop": 0.1, "multi_hop": 0.1, "temporal": 0.8}
    feasible = {"single_hop", "multi_hop"}
    drawn = [
        sample_stage4_qtype(quota, random.Random(slot), feasible)
        for slot in range(400)
    ]
    assert set(drawn) == feasible
    # temporal's weight spread evenly over the two equal-weight remaining
    # types (~1/2 each), rather than single_hop absorbing all of it (~0.9)
    assert 0.4 < drawn.count("single_hop") / len(drawn) < 0.6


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


def test_whole_session_qtypes_no_longer_includes_retention():
    """2026-09-04: retention removed from live generation. question_factory.
    QTYPES is the legacy offline-factory module's own constant and is
    deliberately NOT kept in lockstep any more -- the two are allowed to
    diverge now that retention only exists on the live-generation side as
    a reservoir-recycled label, never a thing WHOLE_SESSION_QTYPES builds
    a pool for."""
    assert set(WHOLE_SESSION_QTYPES) == {"single_hop", "temporal"}


def test_temporal_capacity_caps_slots_to_time_bearing_turns():
    from quarl.memsp.live_proposer import allocate_stage4_qtypes, temporal_capacity
    spans = [{"span_id": f"s1:{i}", "text": t} for i, t in enumerate([
        "Mara adopted a greyhound named Pip last Sunday after months of searching",
        "ok", "Mara's brother moved to Oslo two weeks ago for a new job",
        "Mara likes rye bread and swims most mornings at the harbor pool",
    ], 1)]
    assert temporal_capacity(spans) == 2
    quota = {"single_hop": 0.3, "multi_hop": 0.3, "temporal": 0.3, "retention": 0.1}
    sched = allocate_stage4_qtypes(
        quota, {"single_hop", "temporal", "multi_hop"}, 16, random.Random(0),
        capacities={"temporal": max(1, temporal_capacity(spans))},
    )
    assert sched.count("temporal") == 2 and len(sched) == 16
    # a session with no regex-visible time keeps exactly one temporal slot
    sched0 = allocate_stage4_qtypes(
        quota, {"single_hop", "temporal", "multi_hop"}, 16, random.Random(0),
        capacities={"temporal": max(1, temporal_capacity(spans[1:2] + spans[3:]))},
    )
    assert sched0.count("temporal") == 1

