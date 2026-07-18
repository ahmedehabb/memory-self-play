import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.memsp.question_factory import Factory, render_spans
from quarl.memsp.live_proposer import cross_time_span_candidates, parse_candidate
from quarl.memsp.stage2_prompts import (
    apply_ops_locally, attach_provenance, canonicalize_relative_date, parse_ops,
    retrieve_entries,
)
from quarl.memsp.scoring import extract_answer, normalize_text, token_f1
from quarl.memsp.scoring import extract_search_queries
from examples.memsp.build_stage2_dataset import valid_learning_target


def test_normalized_token_f1_is_dense_and_counts_duplicates():
    assert normalize_text("The Pottery-class!") == "potteryclass"
    assert token_f1("Melanie joined a pottery class", "pottery class") == 2 / 3
    assert token_f1("cat cat", "cat cat") == 1.0
    assert token_f1("Munich", "Berlin") == 0.0
    assert extract_answer("<answer>old</answer> x <answer>25 May 2022</answer>") is None
    assert extract_answer("<answer>Marley.</answer</answer>") is None


def test_only_complete_search_calls_count_as_retrieval():
    assert extract_search_queries("<search>Alice Munich</search>") == ["Alice Munich"]
    assert extract_search_queries("<search>Alice Munich<j/search>") == []
    assert extract_search_queries("<search>Alice Munich <information>invented</information>") == []


def test_local_ops_accept_exact_token_counter():
    entries, _, stats = apply_ops_locally(
        [], [{"op": "add", "text": "ab cd"}], budget_tokens=20,
        next_id_start=0, count_tokens=lambda text: len(text.replace(" ", "")),
    )
    assert stats["applied"] == 1 and entries

    entries, _, stats = apply_ops_locally(
        [], [{"op": "add", "text": "ab cd"}], budget_tokens=10,
        next_id_start=0, count_tokens=lambda text: len(text.replace(" ", "")),
    )
    assert stats["skipped_budget"] == 1 and not entries


def test_local_ops_cannot_address_an_add_from_the_same_response():
    entries, next_id, stats = apply_ops_locally(
        [],
        [
            {"op": "add", "text": "Alice moved to Munich."},
            {"op": "update", "id": "m1", "text": "Alice moved to Berlin."},
            {"op": "delete", "id": "m1"},
        ],
        budget_tokens=100,
        next_id_start=0,
    )
    assert next_id == 1
    assert [entry["fact"] for entry in entries] == ["Alice moved to Munich."]
    assert stats["applied"] == 1
    assert stats["skipped_unknown_id"] == 2


def test_semantically_bad_but_valid_update_executes_for_downstream_reward():
    old = [{
        "id": "m1", "fact": "Caroline visited an LGBTQ support group.",
        "source_sessions": [], "source_span_ids": [], "history": [],
    }]
    new, _, stats = apply_ops_locally(old, [{
        "op": "update", "id": "m1", "update_kind": "progression",
        "fact": (
            "Caroline visited an LGBTQ support group. Caroline is researching adoption "
            "agencies and plans to create a home for children."
        ),
    }], budget_tokens=200, next_id_start=1)
    assert stats["applied"] == 1
    assert new[0]["fact"] != old[0]["fact"]
    assert "adoption agencies" in new[0]["fact"]


def test_writer_working_set_is_bounded_and_query_relevant():
    entries = [
        {"id": "m1", "text": "Alice adopted a dog named Max."},
        {"id": "m2", "text": "Bob moved to Munich."},
        {"id": "m3", "text": "Caroline started pottery classes."},
    ]
    hits = retrieve_entries(entries, "What is Alice's dog's name?", topk=1)
    assert hits == [entries[0]]


def test_writer_ops_parser_rejects_unprompted_line_format_atomically():
    assert parse_ops(
        "<memory_ops>\nADD Alice adopted a dog.\nDELETE 12\n</memory_ops>"
    ) == []


def test_writer_ops_parser_rejects_truncated_json_atomically():
    text = (
        '<memory_ops>{"add":['
        '{"text":"Alice moved to Munich.","source_span_ids":["s1:2"]},'
        '{"text":"Bob adopted a dog"'
    )
    ops, partial = parse_ops(text, return_status=True)
    assert partial is True
    assert ops == []


def test_writer_ops_parser_rejects_one_bad_operation_atomically():
    text = (
        '<memory_ops>{"add":[{"text":"Alice moved to Munich.","source_span_ids":["s1:1"]}],'
        '"update":[{"id":"","update_kind":"progression","text":"Bob adopted a dog.","source_span_ids":["s1:2"]}],'
        '"delete":[]}</memory_ops>'
    )
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["partial"] is True
    assert diagnostics["raw_operations"] == 2
    assert diagnostics["error"] == "operation_1_invalid_id"


def test_writer_ops_parser_marks_truncation_before_first_complete_object():
    text = (
        '<memory_ops>{"add":['
        '{"text":"Alice moved to Munich and then'
    )
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["partial"] is True
    assert diagnostics["raw_operations"] == 0


def test_writer_ops_parser_accepts_all_memory_operations():
    ops = parse_ops(
        '<memory_ops>{"add":[{"text":"Alice adopted Max.","source_span_ids":["s2:3"]}],'
        '"update":[{"id":"m2","update_kind":"progression","text":"Bob moved to Munich.","source_span_ids":["s2:4"]}],'
        '"delete":[{"id":"m3"}]}</memory_ops>'
    )
    assert ops == [
        {"op": "add", "text": "Alice adopted Max.", "source_span_ids": ["s2:3"],
        },
        {"op": "update", "id": "m2", "update_kind": "progression",
         "text": "Bob moved to Munich.", "source_span_ids": ["s2:4"]},
        {"op": "delete", "id": "m3"},
    ]


def test_writer_ops_parser_rejects_mixed_operation_fields_atomically():
    text = json.dumps({
        "add": [{"text": "Alice adopted Max.", "source_span_ids": ["s2:3"], "id": "m2"}],
        "update": [], "delete": [],
    })
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["error"] == "operation_0_invalid_fields"


def test_writer_ops_parser_allows_many_operations_and_leaves_capacity_to_environment():
    text = json.dumps({"add": [
        {"text": f"Alice fact {i}", "source_span_ids": ["s1:1"]} for i in range(33)
    ], "update": [], "delete": []})
    assert len(parse_ops(text)) == 33
    assert parse_ops(text, max_ops=32) == []


def test_writer_ops_parser_rejects_xml_operations():
    assert parse_ops(
        '<ADD>Alice adopted Max.</ADD>\n'
        '<UPDATE id="m2">Bob moved.</UPDATE>\n'
        '<DELETE m3/>'
    ) == []


def test_provenance_and_relative_date_are_mechanical():
    sessions = [{"session_id": "s2", "timestamp": "25 May 2022", "turns": [
        {"speaker": "Gina", "text": "I heard back today."}
    ]}]
    op = attach_provenance({"op": "add", "text": "Gina heard back today.",
                            "source_span_ids": ["s2:1"]}, sessions)
    assert op["fact"] == "Gina heard back today."
    assert op["source_sessions"] == [
        {"session_id": "s2", "timestamp": "25 May 2022"}
    ]
    assert canonicalize_relative_date("today", "25 May 2022") == "2022-05-25"
    assert canonicalize_relative_date("yesterday", "25 May 2022") == "2022-05-24"


def test_writer_cannot_copy_or_invent_provenance():
    sessions = [{"session_id": "s3", "timestamp": "26 May 2022", "turns": [
        {"speaker": "Gina", "text": "I adopted Max."}
    ]}]
    op = attach_provenance(
        {
            "op": "add",
            "text": (
                "[source_sessions: s1@24 May 2022, s2@25 May 2022] "
                "Gina adopted Max."
            ),
            "source_span_ids": ["s3:1"],
        },
        sessions,
    )
    assert op["text"] == "Gina adopted Max."
    assert op["source_sessions"] == [
        {"session_id": "s3", "timestamp": "26 May 2022"}
    ]


def test_writer_span_citations_are_validated_mechanically():
    sessions = [{
        "session_id": "s3", "timestamp": "26 May 2022",
        "turns": [{"speaker": "Gina", "text": "I adopted Max."}],
    }]
    with pytest.raises(ValueError, match="unknown source_span_ids"):
        attach_provenance({
            "op": "add", "text": "Gina adopted Max.",
            "source_span_ids": ["s3:1", "s99:4"],
        }, sessions)


def test_writer_keeps_temporal_wording_in_fact_text():
    sessions = [{
        "session_id": "s3", "timestamp": "26 May 2022",
        "turns": [{"speaker": "Gina", "text": "I adopted Max yesterday."}],
    }]
    op = attach_provenance({
        "op": "add", "text": "Gina adopted Max yesterday.",
        "source_span_ids": ["s3:1"],
    }, sessions)
    assert op["fact"] == "Gina adopted Max yesterday."


def test_rendered_spans_expose_citable_ids():
    rendered = render_spans([{"span_id": "s2:3", "timestamp": "2022-05-25", "text": "fact"}])
    assert "span_id=s2:3" in rendered


def test_live_proposer_parser_rejects_surrounding_text_and_markdown():
    text = (
        'I considered {an invalid sketch}.\n```json\n'
        '{"question":"Where does Alice live?","answer":"Munich"}\n```'
    )
    assert parse_candidate(text) == (None, None)


def test_live_proposer_parser_accepts_exact_prompted_json():
    assert parse_candidate(
        '{"question":"Where does Alice live?","answer":"Munich"}'
    ) == ("Where does Alice live?", "Munich")


def test_live_proposer_cross_time_parser_requires_composition_fields():
    assert parse_candidate(
        '{"question":"How did Alice travel change?","answer":"bus to train"}',
        qtype="cross_time",
    ) == (None, None)
    complete = json.dumps({
        "fact_from_excerpt_1": "Alice traveled by bus.",
        "fact_from_excerpt_2": "Alice later traveled by train.",
        "composition": "transport changed from bus to train",
        "question": "How did Alice's mode of travel change over time?",
        "answer": "bus to train",
    })
    assert parse_candidate(complete, qtype="cross_time") == (
        "How did Alice's mode of travel change over time?", "bus to train"
    )


def test_cross_time_candidate_search_returns_no_forced_unrelated_pair():
    prefix = [{
        "session_id": "s1", "timestamp": "old",
        "turns": [{"speaker": "Alice", "text": "I adopted a cat named Max."}],
    }]
    recent = [{
        "session_id": "s2", "timestamp": "new",
        "turns": [{"speaker": "Bob", "text": "I moved to Munich."}],
    }]
    memory = [{
        "id": "m1", "fact": "Alice adopted a cat named Max.",
        "source_span_ids": ["s1:1"],
    }]
    assert cross_time_span_candidates(
        prefix, recent, memory, __import__("random").Random(3)
    ) == []


def test_writer_learning_targets_exclude_judge_rewrites_and_metadata_questions():
    base = {
        "accepted": True, "gates": {"B_supersession": "unique"},
        "q": "What did Alice adopt?", "a": "a cat",
    }
    assert valid_learning_target(base)
    assert not valid_learning_target({**base, "relabeled": True})
    assert not valid_learning_target({
        **base, "q": "On what date did this conversation take place?"
    })
    assert not valid_learning_target({
        **base, "q": "What time was the dialogue exchanged?"
    })
    assert not valid_learning_target({
        **base, "q": "When did Alice and Bob have their conversation?"
    })
    assert not valid_learning_target({
        **base, "a": "This is an entire utterance incorrectly used as a short canonical answer span"
    })


def test_writer_parser_accepts_quoted_titles_inside_json_strings():
    text = json.dumps({"add": [{
        "text": "Calvin sang the song \"California Love\".",
        "source_span_ids": ["s2:8"],
    }], "update": [], "delete": []})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert diagnostics["contract_valid"]
    assert ops[0]["text"] == 'Calvin sang the song "California Love".'


class _AuditFactory(Factory):
    def __init__(self, response):
        self.response = response

    def chat(self, messages, temperature=0.7, max_tokens=200):
        return self.response

    def match(self, question, gold, answer):
        return gold.lower() == answer.lower()

    def gate_a(self, q, a, spans, distractor_spans, rng):
        self.revalidated = (q, a, [s["span_id"] for s in spans])
        return True


def test_full_dialog_audit_revalidates_correction():
    factory = _AuditFactory(
        '{"verdict":"corrected","canonical_answer":"Munich",'
        '"corrected_question":"Where does Alice currently live?",'
        '"supporting_span_ids":["s2:0"]}'
    )
    sessions = [
        {"session_id": "s1", "timestamp": "2024-01-01", "turns": [
            {"speaker": "Alice", "text": "I live in Berlin."}]},
        {"session_id": "s2", "timestamp": "2024-02-01", "turns": [
            {"speaker": "Alice", "text": "I moved to Munich."}]},
    ]
    verdict, question, answer = factory.gate_b(
        "Where does Alice live?", "Berlin", [], sessions, None
    )
    assert (verdict, question, answer) == (
        "relabeled", "Where does Alice currently live?", "Munich"
    )
    assert factory.revalidated[2] == ["s1:0", "s2:0"]


def test_full_dialog_audit_rejects_unknown_support_span():
    factory = _AuditFactory(
        '{"verdict":"supported","canonical_answer":"Berlin",'
        '"supporting_span_ids":["invented:0"]}'
    )
    sessions = [{"session_id": "s1", "timestamp": "", "turns": [
        {"speaker": "Alice", "text": "I live in Berlin."}]}]
    verdict, _, _ = factory.gate_b("Where does Alice live?", "Berlin", [], sessions, None)
    assert verdict == "reject"
