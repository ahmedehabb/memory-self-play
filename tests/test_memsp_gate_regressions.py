import json
import random
import re
from types import SimpleNamespace

import pytest

from quarl.memsp.live_proposer import (
    build_proposer_row,
    evidence_label_map,
    gate_candidate,
    candidate_format_violation,
    proposer_format_contract_violation,
    question_requests_time,
    temporal_answer_contract_violation,
    temporal_answer_mechanically_supported,
    temporal_answer_is_bare_relative,
)
from quarl.memsp.question_factory import Factory
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _combine_gate_a_verdict,
    accumulated_information_entries,
    deduplicate_exact_memory_entries,
    deduplicate_exact_writer_operations,
    parse_and_validate_writer_operations,
)
from examples.memsp.probe_stage4_gates_bc import (
    apply_gate_outcomes,
    build_summary as build_gate_summary,
    retrieve_dense_audit_spans,
)
import examples.memsp.probe_stage4_gates_bc as gate_probe


def test_post_retrieval_synthesis_collects_unique_evidence_only():
    response = (
        '<information>[{"id":"m1","fact":"Alice moved."}]</information>'
        '<information>that query is a near-duplicate of one already searched; '
        'search a different entity/event or answer from existing evidence.</information>'
        '<information>[{"id":"m1","fact":"Alice moved."},'
        '{"id":"m2","fact":"Alice works."}]</information>'
    )

    assert accumulated_information_entries(response) == [
        {"id": "m1", "fact": "Alice moved."},
        {"id": "m2", "fact": "Alice works."},
    ]


def test_all_gate_summary_counts_multihop_necessity_as_strict():
    base = {
        "qtype": "multi_hop", "question": "q", "gate_a": "pass",
        "gate_b": "pass", "gate_c": "pass", "gate_t": "pass",
    }
    summary = build_gate_summary([
        {
            **base, "gate_mh": "pass",
            "gate_b_dense_full_evidence_recall": True,
            "gate_b_dense_hidden_exact": True,
        },
        {**base, "question": "q2", "gate_mh": "fail"},
    ], ["records.jsonl"])

    assert summary["multi_hop"]["all_a_b_c_t_pass"] == 2
    assert summary["multi_hop"]["all_strict_pass"] == 1
    assert summary["multi_hop"]["all_strict_pass_with_dense_recall"] == 1
    assert summary["multi_hop"]["gate_mh"] == {"pass": 1, "fail": 1}
    assert summary["scope"]["gate_mh_hard_reject"] is True


def test_dense_recall_is_not_conflated_with_solver_exactness():
    base = {
        "qtype": "multi_hop", "question": "q", "gate_a": "pass",
        "gate_mh": "pass", "gate_b": "pass", "gate_c": "pass",
        "gate_t": "pass", "gate_b_dense_full_evidence_recall": True,
        "gate_b_dense_hidden_exact": False, "gate_b_dense_hidden_f1": 0.6,
    }
    summary = build_gate_summary([base], ["records.jsonl"])["multi_hop"]

    assert summary["all_strict_pass"] == 1
    assert summary["all_strict_pass_with_dense_recall"] == 1
    assert summary["all_strict_pass_with_dense_solver_f1_ge_0_5"] == 1
    assert summary["all_strict_pass_with_dense_solver_exact"] == 0


def test_gate_b_reports_unmodified_dense_recall_separately_from_oracle_view(
    monkeypatch,
):
    context = {"span_id": "s1:1", "text": "Context"}
    target = {
        "span_id": "s1:2", "text": "Retrieved target",
        "retrieval_context_spans": [context],
    }
    gold_missed = {"span_id": "s2:1", "text": "Required but not retrieved"}
    monkeypatch.setattr(
        gate_probe, "chronological_spans",
        lambda sessions, *, span_turns: sessions,
    )
    monkeypatch.setattr(
        gate_probe, "search_raw_turns",
        lambda corpus, queries, *, topk, limit: ([target], [[{"rank": 1}]]),
    )

    oracle, dense = retrieve_dense_audit_spans(
        "question", [gold_missed], [context, target, gold_missed], limit=2,
    )

    assert [span["span_id"] for span in dense] == ["s1:1", "s1:2"]
    assert [span["span_id"] for span in oracle] == ["s1:1", "s1:2", "s2:1"]


def test_gate_b_dense_corpus_uses_exact_raw_turn_ids(monkeypatch):
    sessions = [{
        "session_id": "s4",
        "timestamp": "27 June 2023",
        "turns": [
            {"speaker": "A", "text": f"turn {index}"}
            for index in range(15)
        ],
    }]
    observed = {}

    def fake_search(corpus, queries, *, topk, limit):
        observed["ids"] = [span["span_id"] for span in corpus]
        target = next(span for span in corpus if span["span_id"] == "s4:13")
        return [target], [[{"rank": 1}]]

    monkeypatch.setattr(gate_probe, "search_raw_turns", fake_search)
    oracle, dense = retrieve_dense_audit_spans(
        "What happened?",
        [{"span_id": "s4:13", "text": "A: turn 13"}],
        sessions,
        limit=2,
    )

    assert "s4:13" in observed["ids"]
    assert [span["span_id"] for span in dense] == ["s4:13"]
    assert [span["span_id"] for span in oracle] == ["s4:13"]


def test_gate_b_rescues_objectively_proven_relative_date():
    task = {
        "qtype": "temporal",
        "question": "When did Audrey buy toys?",
        "answer": "16 October 2023",
        "selected_spans": [{
            "timestamp": "19 October 2023",
            "text": "Audrey: I bought toys last Monday.",
        }],
        "gate_b_support": {"ok": True, "raw": "<answer>Incorrect</answer>"},
        "gate_b_hidden": {"ok": True, "raw": "<answer>9 October 2023</answer>"},
        "gate_c_equivalence": {"ok": True, "raw": "<answer>Incorrect</answer>"},
    }
    apply_gate_outcomes(task)
    assert task["gate_b"] == "pass"
    assert task["gate_b_reason"] == "temporal_mechanical_rescue"


def test_gate_b_full_corpus_quality_rejects_ambiguous_aggregation():
    task = {
        "qtype": "multi_hop",
        "question": "What two activities did Maria do at the shelter?",
        "answer": "donated a car; gave talks",
        "selected_spans": [],
        "gate_b_quality": {
            "ok": True,
            "raw": "<verdict>Invalid</verdict><answer>Unknown</answer>",
        },
        "gate_b_support": {"ok": True, "raw": "<answer>Correct</answer>"},
        "gate_b_hidden": {"ok": True, "raw": "<answer>donated a car; gave talks</answer>"},
        "gate_c_equivalence": {"ok": True, "raw": "<answer>Incorrect</answer>"},
    }
    apply_gate_outcomes(task)
    assert task["gate_b"] == "fail"
    assert task["gate_b_reason"] == "corpus_quality_invalid"


def test_post_retrieval_synthesis_prompt_has_no_search_instruction():
    # 2026-09-16: the final-answer-format rule ("<answer>...</answer>") moved
    # to SOLVER_SYSTEM's SEARCH_CONTRACT_STATEMENT (a constant, shared by
    # every solver template) rather than being repeated in this one
    # template -- see that constant's own comment. Check the combined
    # system+task text, matching what the model actually sees at runtime.
    prompt = MemSPRayTrainer.SOLVER_POST_RETRIEVAL_SYNTHESIS_TEMPLATE.format(
        information_json='[{"id":"m1","fact":"Alice moved."}]',
        base_answer="Boston",
        question="Where did Alice move?",
    )
    full = MemSPRayTrainer.SOLVER_SYSTEM + prompt

    assert "retrieval phase is complete" in prompt
    assert "do not emit <search>" in prompt
    assert "Where did Alice move?" in prompt
    assert "BASE ANSWER:\nBoston" in prompt
    assert "preserve it when it is supported and complete" in prompt
    assert "<answer>" in full


def test_solver_does_not_treat_first_multihop_match_as_complete():
    """2026-09-16: the old hard rule ("For every multi_hop question, never
    answer after only one search call") was removed entirely per explicit
    user direction ("i dont want any hard rules that is so bad like that!!!!")
    -- replaced with completeness-based guidance that applies uniformly
    regardless of the question's type. This pins that replacement stays in
    place: multi-hop-shaped questions are pointed at checking whether a
    single result really covers everything asked, not gated on qtype alone,
    and the old absolute "never answer after one search" rule must not
    reappear. See SOLVER_SEARCH_RULES's PHASE 2 text."""
    prompt = MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE.format(
        question=MemSPRayTrainer._solver_typed_question({
            "q": "Which games did Ana and Bo prefer?",
            "qtype": "multi_hop",
        })
    )
    full = (
        MemSPRayTrainer.SOLVER_SYSTEM + "\n\n"
        + MemSPRayTrainer._solver_qtype_system_rule("multi_hop") + "\n\n"
        + MemSPRayTrainer.SOLVER_SEARCH_RULES + prompt
    )
    assert "For every multi_hop question, never" not in full
    assert (
        "check carefully whether a single top-ranked result really covers "
        "every requested part before treating it as sufficient"
    ) in full
    assert "genuinely different follow-up query" in full
    assert "do not search again just because the question happens to be "\
        "multi-part in shape once you actually have everything it requests" in full


def test_solver_preserves_temporal_granularity_and_ordinal_event_identity():
    # 2026-09-16: TIME_ANSWER_RULE moved into SOLVER_SYSTEM (constant across
    # every solver template) instead of being re-spliced into each one --
    # see SOLVER_SYSTEM's reassignment comment. The ordinal/event-identity
    # rule lives in SOLVER_QTYPE_RULES["temporal"], appended to the system
    # message per-row by _solver_qtype_system_rule (see the real
    # construction around _generate_solver_trajectories). Check the
    # combined system+task text the model actually sees.
    prompt = MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE.format(
        question=MemSPRayTrainer._solver_typed_question({
            "q": "When did Nate win his first tournament?",
            "qtype": "temporal",
        })
    )
    full = (
        MemSPRayTrainer.SOLVER_SYSTEM + "\n\n"
        + MemSPRayTrainer._solver_qtype_system_rule("temporal") + "\n\n"
        + MemSPRayTrainer.SOLVER_SEARCH_RULES + prompt
    )
    assert "Preserve the ORIGINAL expression's granularity" in full
    assert "for 'last Friday', 'last week', or 'the weekend after'" in full
    assert "An ordinal such as first, second, third, fourth" in full
    assert "later entry that merely mentions the old event does not move" in full
    assert "make an event-time ledger before answering" in full
    assert "not the entry timestamp" in full
    assert "use that parenthetical value" not in full


@pytest.mark.parametrize(
    "answer",
    [
        "a few years ago",
        "two months ago",
        "last Friday",
        "the other day",
        "this morning",
    ],
)
def test_temporal_gate_rejects_unanchored_relative_answers(answer):
    assert temporal_answer_is_bare_relative(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "25 May 2022",
        "Friday, 25 May 2022",
        "summer 2019",
        "growing up",
        "during childhood",
        "when he was growing up",
        "last weekend of April 2023",
        "last Friday (7 April 2023)",
    ],
)
def test_temporal_gate_accepts_anchored_answers(answer):
    assert not temporal_answer_is_bare_relative(answer)


def test_temporal_gate_rejects_invented_day_for_bare_week_evidence():
    spans = [{
        "text": "John: Last week I visited the veterans' hospital.",
        "timestamp": "3:34 pm on 17 July, 2023",
    }]
    assert temporal_answer_contract_violation("10 July 2023", spans) == (
        "unsupported_day_precision_from_week_period"
    )
    assert temporal_answer_contract_violation(
        "the week before 17 July 2023", spans
    ) is None


def test_temporal_gate_preserves_mechanical_and_coarse_granularity():
    assert temporal_answer_contract_violation(
        "28 July 2023",
        [{"text": "Maria: I got a puppy two weeks ago."}],
    ) is None
    assert temporal_answer_contract_violation(
        "March 2023",
        [{"text": "John: I attended the convention last month."}],
    ) is None
    assert temporal_answer_contract_violation(
        "the weekend of 15 July 2023",
        [{"text": "Maria: I went hiking last weekend."}],
    ) is None

    weekend_span = [{
        "text": "Maria: I went hiking last weekend.",
        "timestamp": "7 April 2023",
    }]
    assert temporal_answer_contract_violation(
        "the weekend before 7 April 2023", weekend_span
    ) is None
    assert temporal_answer_contract_violation(
        "the weekend of 1 April 2023", weekend_span
    ) is None
    assert temporal_answer_contract_violation(
        "the weekend of 4 April 2023", weekend_span
    ) == "incorrect_anchored_weekend"
    assert temporal_answer_contract_violation(
        "July 15-16, 2023",
        [{
            "text": "Maria: I went hiking last weekend.",
            "timestamp": "22 July 2023",
        }],
    ) == "unsupported_boundary_dates_from_weekend_period"


def test_temporal_gate_checks_exact_relative_date_arithmetic():
    spans = [{
        "text": "Maria: I got a puppy two weeks ago.",
        "timestamp": "12:10 am on 11 August, 2023",
    }]
    assert temporal_answer_contract_violation("28 July 2023", spans) is None
    assert temporal_answer_contract_violation("29 July 2023", spans) == (
        "incorrect_mechanical_relative_date"
    )
    assert temporal_answer_mechanically_supported("28 July 2023", spans)
    assert not temporal_answer_mechanically_supported("29 July 2023", spans)

    last_night = [{
        "text": "Calvin: I took the Tokyo photo last night.",
        "timestamp": "16 May 2023",
    }]
    assert temporal_answer_contract_violation("15 May 2023", last_night) is None
    assert temporal_answer_mechanically_supported("15 May 2023", last_night)
    assert temporal_answer_contract_violation(
        "14 May 2023", last_night
    ) == "incorrect_mechanical_relative_date"


def test_weekend_form_check_does_not_borrow_an_unrelated_citation_timestamp():
    spans = [
        {"text": "Maria: I went hiking last weekend.", "timestamp": ""},
        {"text": "Dave: I prefer football.", "timestamp": "4 May 2023"},
    ]
    assert temporal_answer_contract_violation(
        "the weekend of 29 April 2023", spans
    ) is None
    assert not temporal_answer_mechanically_supported(
        "the weekend of 29 April 2023", spans
    )


def test_temporal_gate_checks_and_proves_last_year_arithmetic():
    spans = [{
        "text": "Maria: Last year I took a solo trip.",
        "timestamp": "4 May 2023",
    }]
    assert temporal_answer_contract_violation("2022", spans) is None
    assert temporal_answer_contract_violation("2021", spans) == (
        "incorrect_mechanical_relative_year"
    )
    assert temporal_answer_mechanically_supported("2022", spans)


def test_temporal_mechanical_year_override_cannot_be_opened_by_extra_citation():
    spans = [
        {
            "text": "Maria: Last year I took a solo trip.",
            "timestamp": "4 May 2023",
        },
        {
            "text": "Dave: I prefer hiking.",
            "timestamp": "1 June 2023",
        },
    ]
    assert temporal_answer_mechanically_supported("2022", spans)
    assert not temporal_answer_mechanically_supported("2019", spans)

    # Two incompatible relative-year anchors are ambiguous, so neither value
    # receives the positive mechanical override.
    ambiguous = spans + [{
        "text": "Ana: Last year I started basketball.",
        "timestamp": "1 June 2024",
    }]
    assert not temporal_answer_mechanically_supported("2022", ambiguous)
    assert not temporal_answer_mechanically_supported("2023", ambiguous)


@pytest.mark.parametrize(
    "question",
    [
        "When did Maria start aerial yoga?",
        "What activity does Maria use for peace, and when did she start it?",
        "What year did John graduate?",
        "How long ago did Maria move?",
    ],
)
def test_temporal_clause_detection_is_independent_of_qtype(question):
    assert question_requests_time(question)


def test_multihop_temporal_clause_cannot_bypass_gate_t():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "source_kind": "current",
            "timestamp": "12 June 2023", "text": "Maria: Aerial yoga helps me switch off.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "source_kind": "historical",
            "timestamp": "17 December 2022", "text": "Maria: I just started aerial yoga.",
        },
    ]
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="When did Maria start the activity that helps her relax?",
        a="recently", spans=spans, qtype="multi_hop",
        rng=random.Random(0), skip_dedup=True,
        gate_t_hard_reject=False,
        precomputed_gate_a={"passed": True},
        precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
    )
    assert rec["gates"]["T_absolute_answer"]["reason"] == "relative_answer"
    assert rec["gate_t_shadow_failed"] is True
    assert rec["eligible_for_role_training"] is False


def test_temporal_proposer_receives_objective_granularity_hints():
    spans = [{
        "span_id": "s30:1",
        "session_id": "s30",
        "source_kind": "current",
        "timestamp": "12:10 am on 11 August, 2023",
        "text": "Maria: I got a puppy two weeks ago.",
    }]
    prompt = build_proposer_row(
        "w", "stream", "temporal", spans, 0, context_spans=spans
    )["prompt"][1]["content"]
    assert "'two weeks ago' = 28 July 2023" in prompt

    week_span = [{
        **spans[0],
        "span_id": "s24:1",
        "timestamp": "3:34 pm on 17 July, 2023",
        "text": "John: Last week I visited the veterans' hospital.",
    }]
    prompt = build_proposer_row(
        "w", "stream", "temporal", week_span, 0, context_spans=week_span
    )["prompt"][1]["content"]
    assert "the week before 17 July 2023" in prompt
    assert "no invented event day" in prompt


@pytest.mark.parametrize("qtype", ["single_hop", "temporal"])
def test_atomic_proposer_requires_full_bank_retrieval_specific_anchor(qtype):
    spans = [{
        "span_id": "s30:1",
        "session_id": "s30",
        "source_kind": "current",
        "timestamp": "23 October 2023",
        "text": "Dave: I restored a car last year and sold it to a collector.",
    }]
    # 2026-09-16: WHOLE_SESSION_INSTRUCTIONS[qtype] moved into the row's
    # SYSTEM message (constant per qtype) instead of the per-call task
    # message -- see SESSION_STATIC_RULES's comment in live_proposer.py.
    row = build_proposer_row("w", "stream", qtype, spans, 0, context_spans=spans)
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]

    assert "long-term bank contains many photos, trips, pets, cars" in prompt
    assert "the boat he later sold to a collector" in prompt
    assert "recording timestamp" in prompt


def test_atomic_proposer_preserves_modality_and_personalizes_public_facts():
    spans = [{
        "span_id": "s30:1", "session_id": "s30", "source_kind": "current",
        "timestamp": "23 October 2023",
        "text": "Tim: I might visit Edinburgh because I am an Emma Watson fan.",
    }]
    # 2026-09-16: QTYPE_GENERATION_RULES[qtype] moved into the row's SYSTEM
    # message -- see SESSION_STATIC_RULES's comment in live_proposer.py.
    single_row = build_proposer_row(
        "w", "stream", "single_hop", spans, 0, context_spans=spans
    )
    single = single_row["prompt"][0]["content"] + single_row["prompt"][1]["content"]
    temporal_row = build_proposer_row(
        "w", "stream", "temporal", spans, 0, context_spans=spans
    )
    temporal = temporal_row["prompt"][0]["content"] + temporal_row["prompt"][1]["content"]

    assert "ask whom Ilse is a fan of" in single
    assert "Maybe" in single and "not a decision" in single
    assert "supports when it was scheduled, not when it happened" in temporal


def test_format_gate_rejects_unresolved_template_placeholder():
    assert proposer_format_contract_violation(
        "What did [Name] do earlier and later?", "aerial yoga; volunteering"
    ) == "unresolved_template_placeholder"


@pytest.mark.parametrize("answer", ["It", "Unknown", "that thing"])
def test_format_gate_defers_apparent_placeholder_answers_to_evidence_gate(answer):
    # ``It``/``Unknown`` can be real titles or names, while the referent of
    # ``that thing`` depends on cited context. None is a wire-format defect.
    assert proposer_format_contract_violation(
        "What title or locally resolved value did Ann state?", answer
    ) is None


def test_format_gate_rejects_prompt_local_excerpt_but_not_real_e3_entity():
    assert proposer_format_contract_violation(
        "What did Dave say in the first excerpt?", "Berlin"
    ) == "forbidden_excerpt_reference"
    assert proposer_format_contract_violation(
        "Which road did Dave take?", "E3"
    ) is None
    assert proposer_format_contract_violation(
        "What did [A1] represent?", "football"
    ) == "forbidden_evidence_label_reference"


def test_evidence_label_map_is_salted_deterministic_and_distinct_per_pool():
    """Consolidated Diagnosis section 6: labels must be reserved/unguessable
    rather than plain sequential E-numbers, and must be recomputable at parse
    time from the same spans with no persisted extra state."""
    spans_a = [{"span_id": "s1:1", "source_kind": "current", "timestamp": "t"}]
    spans_b = [{"span_id": "s1:2", "source_kind": "current", "timestamp": "t"}]
    labels_a = evidence_label_map(spans_a)
    labels_a_again = evidence_label_map(spans_a)
    labels_b = evidence_label_map(spans_b)
    assert labels_a == labels_a_again
    assert set(labels_a) != set(labels_b)
    for label in labels_a:
        assert re.fullmatch(r"[A-Za-z0-9_]+", label)  # still a plain copyable token
        assert label != "E1"


def test_format_gate_catches_a_bare_assigned_label_mentioned_in_prose():
    """The bug this replaces: 'mentioned in E1' was not caught by the old
    fixed-word regex (it only matched 'evidence E1', 'label E1', etc.).
    Exact membership against the real per-candidate alphabet catches any
    surrounding wording, and a real entity that is NOT one of this
    candidate's labels is left alone."""
    spans = [{"span_id": "s1:1", "source_kind": "current", "timestamp": "t"}]
    labels = evidence_label_map(spans)
    assigned = next(iter(labels))
    assert proposer_format_contract_violation(
        f"What was the store concept mentioned in {assigned}?", "a bakery",
        candidate_labels=labels.keys(),
    ) == "forbidden_evidence_label_reference"
    # an unrelated real entity name is never flagged just because some other
    # pool's alphabet happens to look similar
    assert proposer_format_contract_violation(
        "Which road did Dave take?", "E3", candidate_labels=labels.keys(),
    ) is None


@pytest.mark.parametrize(
    "question",
    [
        "What changed in Joan's current session and an earlier conversation?",
        "Which places did Joan mention across sessions?",
        "What did Joan discuss in the previous chat?",
    ],
)
def test_format_gate_rejects_pipeline_provenance_language(question):
    assert proposer_format_contract_violation(
        question, "coastal town"
    ) == "forbidden_provenance_reference"


def test_format_gate_uses_original_full_prompt_label_namespace():
    """A cited subset has a different salted label map from the full prompt.

    Gate-time label detection must therefore use the original prompt map, not
    recompute a fresh salt from only the one span the proposer cited.
    """
    full_spans = [
        {
            "span_id": "s25:22", "session_id": "s25",
            "source_kind": "current", "timestamp": "19 August 2022",
            "text": "Kylie: The photo was taken at a mountain resort.",
        },
        {
            "span_id": "s25:24", "session_id": "s25",
            "source_kind": "current", "timestamp": "19 August 2022",
            "text": "Kylie: I was snowboarding there.",
        },
    ]
    original_labels = evidence_label_map(full_spans)
    leaked_label = next(iter(original_labels))
    cited_span_id = original_labels[leaked_label]
    cited_span = next(
        span for span in full_spans if span["span_id"] == cited_span_id
    )
    assert leaked_label not in evidence_label_map([cited_span])

    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q=f"Where was the photo in [{leaked_label}] taken?",
        a="a mountain resort", spans=[cited_span], qtype="single_hop",
        rng=random.Random(0), skip_dedup=True,
        precomputed_gate_a={"passed": True},
        precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
        candidate_labels=original_labels.keys(),
    )
    assert rec["valid"] is False
    assert rec["reject_stage"] == "gate_format"
    assert rec["gates"]["format"]["reason"] == (
        "forbidden_evidence_label_reference"
    )


def test_multihop_prompt_requires_real_connection_not_shared_topic_alone():
    """2026-09-03: multi_hop now goes through the same free-form
    SESSION_PROMPT/QTYPE_GENERATION_RULES path as every other qtype (see
    program.md 2026-09-03 "DECISION: remove graph/relation multi-hop
    machinery") -- no separate MULTIHOP_PROMPT, no relation_kind taxonomy,
    no phrasing bans on specific words like "changed"/"shifted". The
    guardrail against a lazy "same topic mentioned twice" question is now
    carried by asking for a genuinely worth-asking-about connection and
    letting the model abstain, not by banning specific wrapper words.
    """
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "source_kind": "current",
            "timestamp": "2 February 2023", "text": "Jo: I now visit the yoga studio often.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "source_kind": "historical",
            "timestamp": "1 January 2023", "text": "Jo: A colleague invited me to beginner yoga.",
        },
    ]
    # 2026-09-16: QTYPE_GENERATION_RULES["multi_hop"] moved into the row's
    # SYSTEM message -- see SESSION_STATIC_RULES's comment in
    # live_proposer.py.
    row = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=[spans[0]],
        composition_mode="evidence_driven",
    )
    prompt = row["prompt"][0]["content"] + row["prompt"][1]["content"]

    assert "The connection must be real, not just a shared topic" in prompt
    assert "abstain" in prompt.lower()
    assert "relation_kind" not in prompt
    assert "relation label" not in prompt.lower()


def test_gate_a_general_contract_covers_identity_coreference_and_completeness():
    template = MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE
    assert "unresolved references" in template
    assert "A plan is not an outcome" in template
    assert "modifiers may apply only to citations that state them" in template
    assert "does not identify the same event or object" in template
    assert "Each citation must contribute a necessary nonredundant value" in template
    assert "Chronology, repetition, and independent answerable facts" in template
    assert "semantic_category_aggregation, a real graph edge, not a defect" in template
    assert "Sampled examples do not prove completeness" in template


def test_gate_a_rescues_only_temporal_protocol_inconclusive_with_support():
    assert _combine_gate_a_verdict(
        quality_verdict=None,
        support_verdict="correct",
        hidden_exact=False,
        qtype="temporal",
        temporal_contract_ok=True,
    ) == "correct"
    assert _combine_gate_a_verdict(
        quality_verdict=None,
        support_verdict="correct",
        hidden_exact=False,
        qtype="multi_hop",
        temporal_contract_ok=True,
    ) == "inconclusive"


def test_gate_a_temporal_explicit_invalid_quality_no_longer_overrides_correct_support():
    # 2026-09-16: real data kept surfacing new sub-patterns (life-stage vague
    # answers, calculated relative dates, same-day-timing answers, even
    # plain directly-stated dates) where the candidate-HIDDEN quality pass
    # answers "Unknown" -- it has no candidate to anchor its own reasoning
    # and is measurably less reliable at temporal's non-trivial calendar
    # inference than the candidate-SHOWN support pass, which independently
    # re-derives the same evidence with calendar-resolution rules spelled
    # out in its own prompt. A dedicated false-acceptance audit found zero
    # bad temporal acceptances across 40 sampled support-verdict passes, so
    # that pass has earned the trust the hidden quality pass repeatedly
    # failed to earn for this qtype. This is temporal-only.
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="correct",
        hidden_exact=True,
        qtype="temporal",
        temporal_contract_ok=True,
    ) == "correct"
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="correct",
        hidden_exact=False,
        qtype="multi_hop",
        temporal_contract_ok=True,
    ) == "incorrect"
    # A genuinely incorrect temporal support verdict still is not rescued --
    # this only stops Invalid quality from overriding a CORRECT support read.
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="incorrect",
        hidden_exact=False,
        qtype="temporal",
        temporal_contract_ok=True,
    ) == "incorrect"


def test_gate_a_temporal_mechanical_proof_rescues_an_explicit_invalid_quality_verdict():
    # temporal_mechanically_supported is now a redundant-but-still-correct
    # path given the broader support_verdict=="correct" rescue above; kept
    # as its own gate since it's a deterministic, non-LLM proof (regex +
    # date arithmetic) independent of any LLM verdict at all.
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="correct",
        hidden_exact=False,
        qtype="temporal",
        temporal_contract_ok=True,
        temporal_mechanically_supported=True,
    ) == "correct"
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="correct",
        hidden_exact=False,
        qtype="multi_hop",
        temporal_contract_ok=True,
        temporal_mechanically_supported=True,
    ) == "incorrect"


def test_candidate_support_prompt_resolves_calendar_relations():
    prompt = MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE.format(
        information_json="[]",
        question="When did it happen?",
        candidate_answer="20 July 2023",
    )
    assert "dated timestamp determines its weekday mechanically" in prompt
    assert "resolve 'yesterday', 'last Friday', 'last year'" in prompt


def test_multihop_ablation_prompt_forbids_weaker_plausible_substitution():
    prompt = MemSPRayTrainer.SOLVER_ABLATION_VERIFICATION_TEMPLATE.format(
        information_json="[]",
        question="What was the earlier state and later update?",
        candidate_answer="huge part of my life; had to take a break",
    )

    assert "LEAVE-ONE-SEMANTIC-NODE-OUT necessity audit" in prompt
    assert "same specificity" in prompt
    assert "assertion strength" in prompt
    assert "question and candidate answer are claims to test" in prompt
    assert "logically entails a removed prerequisite" in prompt


def test_temporal_proposer_prompt_allows_supported_life_stage_granularity():
    from quarl.memsp.live_proposer import WHOLE_SESSION_INSTRUCTIONS

    prompt = WHOLE_SESSION_INSTRUCTIONS["temporal"]
    assert "coarse life stage" in prompt
    assert "do not invent a calendar date" in prompt


def test_relative_temporal_gate_can_be_preserved_as_shadow_review():
    span = {
        "span_id": "s1:1",
        "session_id": "s1",
        "timestamp": "2023-01-01",
        "text": "Alice: I went there last year.",
    }
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="When did Alice go there?", a="last year", spans=[span],
        qtype="temporal", rng=random.Random(0), skip_dedup=True,
        gate_t_hard_reject=False,
        precomputed_gate_a={"passed": True},
        precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
    )
    assert rec["valid"] is True
    assert rec["gate_t_shadow_failed"] is True
    assert rec["gate_t_hard_reject_enabled"] is False
    assert rec["gates"]["T_absolute_answer"]["reason"] == "relative_answer"
    assert rec["review_required"] is True
    assert rec["eligible_for_role_training"] is False


def test_prefix_exact_operation_dedup_is_structural_and_provenance_safe():
    repeated = {
        "op": "add", "text": "Alice visited Rome",
        "source_span_ids": ["s1:2"],
    }
    different_provenance = {
        **repeated, "source_span_ids": ["s2:3"],
    }
    unique, dropped = deduplicate_exact_writer_operations([
        repeated, dict(repeated), different_provenance,
    ])

    assert unique == [{
        **repeated, "source_span_ids": ["s1:2", "s2:3"],
    }]
    assert dropped == 2

    update = {
        "op": "update", "id": "m4", "update_kind": "progression",
        "text": "Alice visited Rome", "source_span_ids": ["s3:1"],
    }
    unique, dropped = deduplicate_exact_writer_operations([
        update, different_provenance,
    ])
    assert unique == [{
        **update, "source_span_ids": ["s3:1", "s2:3"],
    }]
    assert dropped == 1


def test_prefix_exact_memory_dedup_keeps_earliest_id_and_all_evidence():
    entries = [{
        "id": "m2", "fact": "Alice likes tea",
        "source_span_ids": ["s1:1"], "source_sessions": [{"session_id": "s1"}],
        "history": [],
    }, {
        "id": "m9", "fact": "Alice likes tea",
        "source_span_ids": ["s2:3"], "source_sessions": [{"session_id": "s2"}],
        "history": [{"fact": "Alice was trying tea", "status": "superseded"}],
    }]

    unique, dropped = deduplicate_exact_memory_entries(entries)

    assert dropped == 1
    assert len(unique) == 1
    assert unique[0]["id"] == "m2"
    assert unique[0]["source_span_ids"] == ["s1:1", "s2:3"]
    assert unique[0]["source_sessions"] == [
        {"session_id": "s1"}, {"session_id": "s2"},
    ]
    assert unique[0]["history"] == [
        {"fact": "Alice was trying tea", "status": "superseded"}
    ]


def test_prefix_candidate_contract_includes_provenance_and_edit_targets():
    unknown_span = json.dumps({
        "operations": [{"op": "add", "text": "Alice likes tea", "source_span_ids": ["s9:9"]}],
    })
    _ops, diagnostics = parse_and_validate_writer_operations(
        unknown_span,
        allowed_source_span_ids=["s1:1"],
        addressable_memory_ids=["m1"],
    )
    assert diagnostics["contract_valid"] is False
    assert diagnostics["error"] == "unknown_source_span_ids:['s9:9']"

    hidden_target = json.dumps({
        "operations": [{
            "op": "update", "id": "m2", "update_kind": "progression",
            "text": "Alice now likes coffee", "source_span_ids": ["s1:1"],
        }],
    })
    _ops, diagnostics = parse_and_validate_writer_operations(
        hidden_target,
        allowed_source_span_ids=["s1:1"],
        addressable_memory_ids=["m1"],
    )
    assert diagnostics["contract_valid"] is False
    assert "m2" in diagnostics["error"]


def test_prefix_refresh_uses_only_normal_policy_generation():
    class FakeTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return str(text).split()

        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    draft = json.dumps({
        "operations": [
            {"op": "add", "text": "Alice likes tea", "source_span_ids": ["s1:1"]},
            {"op": "update", "id": "", "update_kind": "progression",
             "text": "invalid sibling", "source_span_ids": ["s1:1"]},
        ],
    })

    def fail_if_review_called(*_args, **_kwargs):
        raise AssertionError("prefix refresh must not call a review/rewrite policy")

    trainer = SimpleNamespace(
        stream_sessions={"stream": [{
            "session_id": "s1",
            "turns": [{"speaker": "Alice", "text": "I like tea"}],
        }]},
        actor_rollout_wg=SimpleNamespace(world_size=1),
        tokenizer=FakeTokenizer(),
        writer_retrieval_topk=10,
        _writer_dense_retriever=None,
        writer_native_thinking=True,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 100,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=lambda *_args, **_kwargs: SimpleNamespace(
            batch={"responses": [draft]}
        ),
        _review_writer_trajectories=fail_if_review_called,
    )
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    snapshots, _totals, records, _stats = run(0.0, 1)[0]

    assert [entry["fact"] for entry in snapshots["stream"][0]] == [
        "Alice likes tea"
    ]
    assert records[0]["selected_response_source"] == "normal_policy"
    assert records[0]["parse_diagnostics"]["contract_valid"] is False
    assert records[0]["parse_diagnostics"]["envelope_valid"] is True
    assert records[0]["parse_diagnostics"]["valid_operation_frac"] == 0.5
    assert records[0]["review_raw_response"] is None
    assert records[0]["contract_recovery_raw_response"] is None
    assert records[0]["apply_stats"]["transaction_rejected"] == 0


def test_prefix_refresh_does_not_recover_invalid_normal_policy_generation():
    class FakeTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return str(text).split()

        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    invalid_draft = "<think>unfinished"

    def fail_if_review_called(*_args, **_kwargs):
        raise AssertionError(
            "prefix refresh must not call a review/recovery policy"
        )

    trainer = SimpleNamespace(
        stream_sessions={"stream": [{
            "session_id": "s1",
            "turns": [{"speaker": "Alice", "text": "I like tea"}],
        }]},
        actor_rollout_wg=SimpleNamespace(world_size=1),
        tokenizer=FakeTokenizer(),
        writer_retrieval_topk=10,
        _writer_dense_retriever=None,
        writer_native_thinking=True,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 100,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=lambda *_args, **_kwargs: SimpleNamespace(
            batch={"responses": [invalid_draft]}
        ),
        _review_writer_trajectories=fail_if_review_called,
    )
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    snapshots, _totals, records, _stats = run(0.0, 1)[0]

    assert snapshots["stream"][0] == []
    assert records[0]["selected_response_source"] == "normal_policy"
    assert records[0]["parse_diagnostics"]["contract_valid"] is False
    assert records[0]["contract_recovery_raw_response"] is None
    assert records[0]["apply_stats"]["transaction_rejected"] == 0


def test_prefix_candidates_share_padded_dispatch_but_keep_independent_state():
    dispatches = []

    class FakeTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return str(text).split()

        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    def prepare(rows):
        dispatches.append(rows)
        return rows

    def generate(rows, _timing, **kwargs):
        assert kwargs == {
            "phase": "prefix_refresh", "n": 1, "temperature": 0.7,
        }
        session_index = len(dispatches)
        responses = []
        for row_index, _row in enumerate(rows):
            candidate_index = min(row_index, 2)
            responses.append(json.dumps({
                "operations": [{
                    "op": "add",
                    "text": f"Alice candidate {candidate_index} session {session_index}",
                    "source_span_ids": [f"s{session_index}:1"],
                }],
            }))
        return SimpleNamespace(batch={"responses": responses})

    trainer = SimpleNamespace(
        stream_sessions={"stream": [
            {"session_id": "s1", "turns": [{"speaker": "A", "text": "Alice one"}]},
            {"session_id": "s2", "turns": [{"speaker": "A", "text": "Alice two"}]},
        ]},
        actor_rollout_wg=SimpleNamespace(world_size=4),
        tokenizer=FakeTokenizer(),
        writer_retrieval_topk=10,
        _writer_dense_retriever=None,
        writer_native_thinking=False,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 1000,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=prepare,
        _generate_role_trajectories=generate,
    )
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    candidates = run(0.7, 3)

    # One 3-real + 1-padding dispatch per session.  The previous sequential
    # implementation made three 1-real + 3-padding dispatches per session.
    assert len(dispatches) == 2
    assert [len(rows) for rows in dispatches] == [4, 4]
    assert [row["extra_info"]["index"] for row in dispatches[0][:3]] == [0, 1, 2]
    assert dispatches[0][3]["extra_info"]["refresh_stream_id"] == "__padding__"

    assert len(candidates) == 3
    for candidate_index, (snapshots, _totals, records, stats) in enumerate(candidates):
        final_facts = [entry["fact"] for entry in snapshots["stream"][1]]
        assert final_facts == [
            f"Alice candidate {candidate_index} session 1",
            f"Alice candidate {candidate_index} session 2",
        ]
        assert len(records) == 2
        assert stats["stream"]["contract_valid_rate"] == 1.0


def test_trajectory_dump_preserves_per_row_reward_values(tmp_path):
    import torch

    class FakeTokenizer:
        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=str(tmp_path / "checkpoints"))
        ),
        tokenizer=FakeTokenizer(),
        global_steps=3,
        run_namespace="dump-test",
        memory_budget=100,
        answer_reward_metric="token_f1",
    )
    writer_batch = SimpleNamespace(batch={
        "responses": ["writer zero", "writer one"],
        "token_level_scores": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    })
    solver_batch = SimpleNamespace(
        batch={
            "responses": ["<answer>zero</answer>", "<answer>one</answer>"],
            "token_level_scores": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        },
        non_tensor_batch={"extra_info": [
            {"writer_idx": 0, "q_idx": 0, "question": "q0", "answer": "zero"},
            {"writer_idx": 1, "q_idx": 0, "question": "q1", "answer": "one"},
        ]},
    )
    mem_records = [
        {"episode_id": "e0", "memory_text": "m0", "n_tokens": 1},
        {"episode_id": "e1", "memory_text": "m1", "n_tokens": 2},
    ]
    dump = MemSPRayTrainer._dump_memsp_step.__get__(trainer)

    dump(
        writer_batch, solver_batch, mem_records,
        [[{"kind": "single_hop"}], [{"kind": "temporal"}]],
        [[1], [0]],
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trajectories" / "step_0003.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["writer_reward"] for record in records] == [3.0, 7.0]
    assert [record["solver_reward"] for record in records] == [11.0, 15.0]


def test_gate_c_equivalence_row_contains_answers_but_no_evidence():
    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        SOLVER_ANSWER_EQUIVALENCE_TEMPLATE=(
            MemSPRayTrainer.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=lambda rows: rows,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-c", "memory_text": ""}],
        [[{"q": "What is the dog's name?", "a": "Rex"}]],
        [[1]],
        direct_evidence_jsons=["[]"],
        direct_verification_candidates=["Rex"],
        direct_verification_predictions=["Unknown"],
    )
    user = rows[0]["prompt"][1]["content"]
    assert "Reference answer: Rex" in user
    assert "Observed no-memory answer: Unknown" in user
    assert "Information:" not in user
    assert rows[0]["extra_info"]["answer_equivalence_verification"] == 1
    assert rows[0]["extra_info"]["tools_kwargs"] == {}


def test_gate_b_audits_full_corpus_quality_and_gate_c_compares_hidden_answer():
    calls = []
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        phase = (
            "support" if "direct_verification_candidates" in kwargs
            else "evidence"
        )
        state["phase"] = phase
        state["n"] = len(mem_records)
        calls.append((phase, kwargs))
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        assert state["n"] == 3
        responses = (
            [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>Unknown</answer>",
            ]
            if state["phase"] == "evidence"
            else [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
            ]
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={
                "extra_info": [{"writer_idx": i} for i in range(3)]
            },
        )

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5,
        qprop_verification_batch_size=8,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    parsed = {0: {
        "q": "What is the dog's name?",
        "a": "Rex",
        "spans": [span],
        "sessions": [],
        "stream_id": "stream",
        "rng": random.Random(0),
    }}

    gate_a, gate_b, gate_c, gate_mh = trainer._solver_verify_gates_abc(
        parsed, {}
    )

    evidence_kwargs = calls[0][1]
    support_kwargs = calls[1][1]
    assert evidence_kwargs["direct_question_quality_flags"] == [
        True, True, False,
    ]
    assert support_kwargs["direct_verification_predictions"] == [
        None, None, "Unknown",
    ]
    assert gate_a[0]["verification_mode"] == (
        "candidate_hidden_quality_plus_direct_support"
    )
    assert gate_b[0]["verification_mode"] == (
        "full_corpus_quality_and_answer_plus_direct_support"
    )
    assert gate_b[0]["question_quality_verdict_samples"] == ["valid"]
    assert gate_c[0]["verification_mode"] == (
        "candidate_hidden_public_prior_answer_equivalence"
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["passed"] is True
    assert gate_mh == {}


def _run_single_candidate_gate_verification(
    evidence_responses, support_responses,
):
    """Exercise the exact two-pass gate aggregation without a GPU worker."""
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs
            else "evidence"
        )
        assert len(mem_records) == 3
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        responses = (
            support_responses
            if state["phase"] == "support"
            else evidence_responses
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={
                "extra_info": [{"writer_idx": i} for i in range(3)]
            },
        )

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5,
        qprop_verification_batch_size=8,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    return trainer._solver_verify_gates_abc({0: {
        "q": "What is the dog's name?",
        "a": "Rex",
        "spans": [span],
        "sessions": [],
        "stream_id": "stream",
        "rng": random.Random(0),
    }}, {})


def test_gate_a_missing_quality_verdict_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<answer>Rex</answer>",  # Missing the required quality verdict.
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["candidate_verdict"] == "inconclusive"
    assert gate_a[0]["passed"] is None
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["passed"] is True


def test_gate_a_exact_hidden_answer_rescues_wrong_support_verdict():
    gate_a, _gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>wrong</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            # Mirrors the observed temporal failure: independent answer was
            # exact, but the disclosed-candidate verifier misread a timestamp.
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["empirical_f1"] == pytest.approx(1.0)
    assert gate_a[0]["candidate_support_verdict_samples"] == ["incorrect"]
    assert gate_a[0]["candidate_verdict"] == "correct"
    assert gate_a[0]["passed"] is True


def test_gate_a_partial_hidden_date_overlap_cannot_rescue_rejection():
    gate_a, _gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            # Partial overlap with the reference answer "Rex".
            "<verdict>Valid</verdict><answer>Rex dog</answer>",
            "<answer>wrong</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    # Different dates likewise share most tokens; only exact hidden agreement
    # is a rescue signal. Candidate-support Incorrect remains a rejection.
    assert 0.5 < gate_a[0]["empirical_f1"] < 1.0
    assert gate_a[0]["candidate_verdict"] == "incorrect"
    assert gate_a[0]["passed"] is False


def test_gate_b_exact_hidden_answer_rescues_wrong_support_verdict():
    _gate_a, gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_b[0]["empirical_f1"] == pytest.approx(1.0)
    assert gate_b[0]["candidate_support_verdict_samples"] == ["incorrect"]
    assert gate_b[0]["candidate_verdict"] == "correct"
    assert gate_b[0]["passed"] is True


def test_gate_b_malformed_support_verdict_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Maybe</answer>",  # Outside the tiny verdict contract.
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["candidate_verdict"] == "inconclusive"
    assert gate_b[0]["passed"] is None
    assert gate_c[0]["passed"] is True


def test_gate_c_malformed_no_memory_answer_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "malformed response without an answer contract",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["solver_answer_contract_valid_samples"] == [False]
    assert gate_c[0]["passed"] is None


@pytest.mark.parametrize("stage", ["A", "B", "C"])
def test_gate_candidate_excludes_inconclusive_verification_neutrally(stage):
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    gate_a = {"passed": True, "candidate_verdict": "correct"}
    gate_b = {"passed": True, "candidate_verdict": "correct"}
    gate_c = {"passed": True}
    target = {"A": gate_a, "B": gate_b, "C": gate_c}[stage]
    target.update({
        "passed": None,
        "verification_inconclusive": True,
        "verification_inconclusive_reasons": ["contract_invalid"],
    })
    rec = gate_candidate(
        Factory(),
        sessions=[],
        stream_id="stream",
        q="What is Ann's dog's name?",
        a="Rex",
        spans=[span],
        qtype="single_hop",
        rng=random.Random(0),
        skip_dedup=True,
        precomputed_gate_a=gate_a,
        precomputed_gate_b=gate_b,
        precomputed_gate_c=gate_c,
    )
    assert rec["valid"] is False
    assert rec["reject_stage"] is None
    assert rec["verification_inconclusive"] is True
    assert rec["verification_inconclusive_stage"] == f"gate_{stage}"
    assert rec["selection_stage"] == (
        f"gate_{stage}_verification_inconclusive"
    )


@pytest.mark.parametrize(
    "question",
    [
        "What did Tim do in his yoga session?",
        "What did Jon talk about in a conversation with his mother?",
        "Where has Dana gone camping?",
        "What do Jon and Gina both have in common?",
    ],
)
def test_format_gate_keeps_legitimate_session_and_conversation_words(question):
    assert proposer_format_contract_violation(question, "answer") is None


@pytest.mark.parametrize(
    "q,a,qtype",
    [
        ("Where has Dana gone camping?", "lake, forest", "multi_hop"),
        ("What changed in Ann's current session?", "x", "single_hop"),
        ("What did [Name] say?", "x", "single_hop"),
        ("When did Alice create her garden?", "12 June 2022", "temporal"),
    ],
)
def test_prefilter_agrees_with_gate_candidate_format_stage(q, a, qtype):
    """The trainer skips policy verification for exactly the candidates that
    gate_candidate would reject at gate_format, so the two must never differ."""
    spans = [{"span_id": "s1:1", "session_id": "s1", "source_kind": "current",
              "timestamp": "5:51 pm on 12 June, 2022",
              "text": "Alice: I recently created a garden by the lake and forest."}]
    reason = candidate_format_violation(q, a, spans)
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="s", q=q, a=a, spans=spans, qtype=qtype,
        rng=random.Random(0), skip_dedup=True,
        precomputed_gate_a={"passed": True}, precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
    )
    assert (reason is not None) == (rec["reject_stage"] == "gate_format")
    if reason is not None:
        assert rec["gates"]["format"]["reason"] == reason


@pytest.mark.parametrize(
    "floor,expect_pass",
    [({}, True), ({"single_hop": 0.4}, True), ({"single_hop": 0.6}, False),
     ({"temporal": 0.9}, True)],
)
def test_gate_a_agreement_floor_uses_the_hidden_solver_answer(floor, expect_pass):
    """The disclosed-candidate support verdict alone let a 3-item answer through
    although the candidate-hidden solver reproduced only 1 item (F1 0.5). The
    opt-in per-qtype floor rejects that; it is off by default and per-qtype."""
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        state["n"] = len(mem_records)
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        responses = (
            ["<verdict>Valid</verdict><answer>Rex</answer>"] * 2
            + ["<answer>Unknown</answer>"]
            if state["phase"] == "evidence"
            else ["<answer>Correct</answer>"] * 2 + ["<answer>Incorrect</answer>"]
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(3)]},
        )

    trainer = SimpleNamespace(
        run_namespace="test", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True, qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5, qprop_verification_batch_size=8,
        qprop_gate_a_agreement_f1=floor,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {"span_id": "s1:1", "text": "Rex, Max and Bella are the dogs.",
            "session_id": "s1", "timestamp": "2023-01-01"}
    parsed = {0: {
        "q": "What are the names of Ann's dogs?", "a": "Rex, Max, Bella",
        "qtype": "single_hop", "spans": [span], "sessions": [],
        "stream_id": "stream", "rng": random.Random(0),
    }}
    gate_a, *_ = trainer._solver_verify_gates_abc(parsed, {})
    assert gate_a[0]["passed"] is expect_pass
    assert gate_a[0]["gate_a_agreement_rejected"] is (not expect_pass)
    assert gate_a[0]["empirical_f1"] == pytest.approx(0.5)


def _staged_verification_fixture():
    """Five candidates covering every place gate_candidate stops reading results."""
    def span(i):
        return {"span_id": f"s{i}:1", "session_id": f"s{i}", "source_kind": "current",
                "timestamp": "1 June 2023", "text": f"Ann: I adopted pet number {i}."}
    parsed = {
        0: {"q": "What pet did Ann adopt?", "a": "cat", "qtype": "single_hop", "spans": [span(0)]},
        1: {"q": "Which pets has Ann adopted?", "a": "cat, dog", "qtype": "multi_hop",
            "spans": [span(1), span(2)]},
        2: {"q": "Which pets has Ann adopted?", "a": "cat, dog", "qtype": "multi_hop",
            "spans": [span(3), span(4)]},
        3: {"q": "What pet did Ann adopt?", "a": "cat", "qtype": "single_hop", "spans": [span(5)]},
        4: {"q": "What pet did Ann adopt?", "a": "cat", "qtype": "single_hop", "spans": [span(6)]},
    }
    for k, spec in parsed.items():
        spec.update(sessions=[], stream_id="s", rng=random.Random(k))
    ok = {"passed": True, "candidate_verdict": "correct"}
    table = {  # per candidate: (A, MH, B, C)
        0: ({"passed": False, "candidate_verdict": "incorrect"}, None, ok, ok),
        1: (ok, {"passed": False}, ok, ok),
        2: (ok, {"passed": True}, ok, ok),
        3: ({"passed": None, "candidate_verdict": "inconclusive"}, None, ok, ok),
        4: (ok, None, ok, ok),
    }
    return parsed, table


def _run_gate_candidates(parsed, a, b, c, mh):
    out = {}
    for k, spec in parsed.items():
        rec = gate_candidate(
            Factory(), spec["sessions"], spec["stream_id"], spec["q"], spec["a"],
            spec["spans"], spec["qtype"], spec["rng"], skip_dedup=True,
            enable_gate_mh=True,
            precomputed_gate_a=a.get(k), precomputed_gate_b=b.get(k),
            precomputed_gate_c=c.get(k), precomputed_gate_mh=mh.get(k),
        )
        out[k] = (rec["valid"], rec["reject_stage"], rec.get("selection_stage"))
    return out


def test_staged_gate_verification_matches_full_pass_with_less_work():
    parsed, table = _staged_verification_fixture()
    calls = []

    def fake_abc(self_, subset, timing, labels=None, prior_a=None):
        calls.append((set(subset), None if labels is None else set(labels)))
        want = labels or {"a", "b", "c", "mh"}
        a = {k: dict(table[k][0]) for k in subset} if "a" in want else {}
        mh = {k: dict(table[k][1]) for k in subset
              if "mh" in want and table[k][1] is not None
              and subset[k]["qtype"] == "multi_hop"}
        b = {k: dict(table[k][2]) for k in subset} if "b" in want else {}
        c = {k: dict(table[k][3]) for k in subset} if "c" in want else {}
        return a, b, c, mh

    stub = SimpleNamespace(
        qprop_enable_solver_verification=True, qprop_gate_a_hard_reject=True,
        qprop_enable_gate_mh=True, _solver_verify_gates_abc=None,
    )
    stub._solver_verify_gates_abc = lambda subset, timing, labels=None, prior_a=None: fake_abc(
        stub, subset, timing, labels, prior_a
    )
    full = stub._solver_verify_gates_abc(parsed, {})
    full_calls = list(calls); calls.clear()
    staged = MemSPRayTrainer._solver_verify_gates_staged.__get__(stub)(parsed, {})

    # Same accept/reject/inconclusive outcome for every candidate.
    assert _run_gate_candidates(parsed, *full) == _run_gate_candidates(parsed, *staged)
    outcome = _run_gate_candidates(parsed, *staged)
    assert outcome[0][1] == "gate_A" and outcome[1][1] == "gate_MH"
    assert outcome[2][0] is True and outcome[4][0] is True
    assert outcome[3][2] is not None  # inconclusive A -> selection excluded

    # Each stage only receives the survivors of the previous one.
    assert calls == [
        ({0, 1, 2, 3, 4}, {"a"}),      # A on everything
        ({1, 2}, {"mh"}),              # MH only on multi-hop A-survivors
        ({2, 4}, {"b", "c"}),          # B/C only on candidates that reach them
    ]
    # Less work than the full pass over all four gates.
    def episodes(call_log):
        n = 0
        for subset, labels in call_log:
            n += len(subset) * len(labels or {"a", "b", "c"})
        return n
    assert episodes(calls) < episodes(full_calls)


def test_verify_pass_label_restriction_builds_only_requested_episodes():
    seen = []

    def gate_label(episode_id):
        # evidence ids: "qpropverify<X>::...", support ids: "qpropsupport::ns::stream::sN::<x>::k..."
        head = episode_id.split("::")
        return head[0][-1].lower() if head[0].startswith("qpropverify") else head[4]

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        seen.append(sorted(gate_label(r["episode_id"]) for r in mem_records))
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        n = len(seen[-1])
        phase_support = len(seen) % 2 == 0
        text = "<answer>Correct</answer>" if phase_support else "<verdict>Valid</verdict><answer>Rex</answer>"
        return SimpleNamespace(
            batch={"responses": [text] * n},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    trainer = SimpleNamespace(
        run_namespace="test", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True, qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5, qprop_verification_batch_size=8,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {"span_id": "s1:1", "text": "Rex is the dog.", "session_id": "s1",
            "timestamp": "2023-01-01"}
    parsed = {0: {"q": "What is the dog's name?", "a": "Rex", "qtype": "single_hop",
                  "spans": [span], "sessions": [], "stream_id": "s",
                  "rng": random.Random(0)}}
    a, b, c, mh = trainer._solver_verify_gates_abc(
        parsed, {}, labels=frozenset({"a"})
    )
    assert set(a) == {0} and b == {} and c == {} and mh == {}
    assert {x for batch in seen for x in batch} == {"a"}
    assert trainer._verify_episode_counts == {"a": 1}
    seen.clear()
    a2, b2, c2, _ = trainer._solver_verify_gates_abc(
        parsed, {}, labels=frozenset({"b", "c"}), prior_a=a
    )
    assert a2 == {} and set(b2) == {0} and set(c2) == {0}
    assert trainer._verify_episode_counts == {"a": 1, "b": 1, "c": 1}
    assert {x for batch in seen for x in batch} <= {"b", "c"} and seen
    # The A/B agreement figure is computed from the earlier A verdict.
    assert "gate_ab_prediction_f1" in b2[0] and "gate_ab_prediction_f1" in a[0]
