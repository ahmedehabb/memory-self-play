import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/probe_raw_evidence_answer_consensus.py"
SPEC = importlib.util.spec_from_file_location("answer_consensus", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_control_prompt_is_candidate_hidden_and_controls_cover_both_classes(tmp_path):
    output = tmp_path / "controls.jsonl"
    MODULE.write_controls(argparse.Namespace(output=str(output)))
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 12
    assert any(row["expected_answers"] for row in rows)
    assert any(not row["expected_answers"] for row in rows)
    prompt = MODULE.TEMPLATE.format(
        qtype=rows[0]["qtype"],
        evidence=MODULE._render_evidence(rows[0]["evidence"]),
        question=rows[0]["question"],
    )
    assert "June 2023" not in prompt
    assert "Candidate answer" not in prompt
    assert "answer Unknown" in prompt


def test_summary_reports_correct_concentration_and_uncertainty(tmp_path):
    questions = tmp_path / "questions.jsonl"
    samples = tmp_path / "samples.jsonl"
    report = tmp_path / "report.json"
    answerable = {
        "question_id": "q1", "qtype": "single_hop", "question": "What?",
        "expected_answers": ["A vintage camera"], "purpose": "direct",
        "item_role": "control",
    }
    unanswerable = {
        "question_id": "q2", "qtype": "temporal", "question": "When?",
        "expected_answers": [], "purpose": "unknown", "item_role": "control",
    }
    questions.write_text(
        json.dumps(answerable) + "\n" + json.dumps(unanswerable) + "\n"
    )
    rows = [
        {"question_id": "q1", "answer": "vintage camera", "normalized_answer": "vintage camera"},
        {"question_id": "q1", "answer": "A vintage camera", "normalized_answer": "vintage camera"},
        {"question_id": "q2", "answer": "Unknown", "normalized_answer": "unknown"},
        {"question_id": "q2", "answer": "June 2023", "normalized_answer": "june 2023"},
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows))
    MODULE.summarize(argparse.Namespace(
        questions=str(questions), samples=str(samples), output=str(report),
    ))
    result = json.loads(report.read_text())
    assert result["answerable_control_expected_exact_mean"] == 1.0
    assert result["unanswerable_control_unknown_mean"] == 0.5
    q2 = next(row for row in result["details"] if row["question_id"] == "q2")
    assert q2["modal_fraction_parsed"] == 0.5
    assert q2["distinct_normalized_answers"] == 2


def test_candidate_preparation_is_deterministic_and_keeps_answer_out_of_identity(tmp_path):
    source = tmp_path / "items.jsonl"
    output = tmp_path / "candidates.jsonl"
    base = {
        "item_role": "proposed_answer",
        "qtype": "single_hop",
        "evidence": [{"span_id": "D1:1", "timestamp": "today", "text": "Lee bought a camera."}],
        "question": "What did Lee buy?",
    }
    source.write_text(
        json.dumps({**base, "item_id": "a", "answer": "a camera"}) + "\n"
        + json.dumps({**base, "item_id": "b", "answer": "camera"}) + "\n"
    )
    MODULE.prepare_candidates(argparse.Namespace(
        input=str(source), output=str(output), max_per_qtype=0,
    ))
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["question"] == base["question"]
    assert rows[0]["candidate_answer"] in {"a camera", "camera"}
    prompt = MODULE.TEMPLATE.format(
        qtype=rows[0]["qtype"],
        evidence=MODULE._render_evidence(rows[0]["evidence"]),
        question=rows[0]["question"],
    )
    assert "Candidate answer" not in prompt
    assert rows[0]["question_id"] == MODULE._question_id(
        rows[0]["qtype"], rows[0]["evidence"], rows[0]["question"]
    )
