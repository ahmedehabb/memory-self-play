import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_proposer_evidence_semantics.py"
SPEC = importlib.util.spec_from_file_location("audit_proposer_evidence_semantics", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_stable_id_is_evidence_conditioned():
    first = [{"span_id": "s1:1", "timestamp": "1 May", "text": "Lee: next month."}]
    second = [{"span_id": "s1:1", "timestamp": "1 June", "text": "Lee: next month."}]
    assert MODULE._stable_id("temporal", first, "When?", "June") != MODULE._stable_id(
        "temporal", second, "When?", "June"
    )


def test_prepare_deduplicates_same_answer_but_keeps_candidate_and_branch(tmp_path):
    source = tmp_path / "step.jsonl"
    row = {
        "qtype": "single_hop",
        "question": "What did Lee buy?",
        "proposed_answer": "a camera",
        "source_spans": [{"span_id": "s1:1", "timestamp": "1 May", "text": "Lee: I bought a camera."}],
        "downstream_branches": [
            {"writer_idx": 0, "prediction": "a camera", "judge_memory_sufficient": 1, "judge_rationale": "solver_preds=['a camera'] mean_f1=1.000 n=1", "lexical_token_f1": 1.0},
            {"writer_idx": 1, "prediction": "a bicycle", "judge_memory_sufficient": 1, "judge_rationale": "solver_preds=['a bicycle'] mean_f1=0.500 n=1", "lexical_token_f1": 0.5},
        ],
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "items.jsonl"
    MODULE.prepare(type("Args", (), {"inputs": [str(source)], "output": str(output)})())
    items = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(items) == 2
    assert {item["answer"] for item in items} == {"a camera", "a bicycle"}


def test_summary_uses_independent_evidence_verdict_for_answerability(tmp_path):
    source = tmp_path / "step.jsonl"
    evidence = [{"span_id": "s1:1", "timestamp": "11 May 2023", "text": "Lee: I signed up for a workshop next month."}]
    row = {
        "qtype": "temporal", "question": "When did Lee sign up?", "proposed_answer": "June 2023",
        "source_spans": evidence, "proposer_reward": 1.0,
        "downstream_branches": [
            {"writer_idx": 0, "prediction": "June 2023", "judge_memory_sufficient": 1, "judge_rationale": "solver_preds=['June 2023'] mean_f1=1.000 n=1", "lexical_token_f1": 1.0},
            {"writer_idx": 1, "prediction": "Unknown", "judge_memory_sufficient": 1, "judge_rationale": "solver_preds=['Unknown'] mean_f1=0.000 n=1", "lexical_token_f1": 0.0},
        ],
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    judgments = tmp_path / "judgments.jsonl"
    judged = []
    for answer, verdict in [("June 2023", "incorrect"), ("Unknown", "incorrect")]:
        judged.append({
            "item_id": MODULE._stable_id("temporal", evidence, row["question"], answer),
            "verdict": verdict,
        })
    judgments.write_text("\n".join(json.dumps(item) for item in judged) + "\n", encoding="utf-8")
    output = tmp_path / "summary.json"
    MODULE.summarize(type("Args", (), {
        "inputs": [str(source)], "judgments": [str(judgments)], "output": str(output),
    })())
    candidate = json.loads(output.read_text(encoding="utf-8"))["candidates"][0]
    assert candidate["answerability_a"] == 0.0
    assert candidate["semantic_m_sup"] is None
    assert candidate["solver_frontier_reward"] == 0.0


def test_historical_sufficiency_rationale_parser_is_three_state():
    assert MODULE._sufficiency_predictions("solver_preds=['Paris'] mean_f1=1.000 n=1") == ["Paris"]
    assert MODULE._sufficiency_predictions("missing required provenance: ['s1:2']") == []
    assert MODULE._sufficiency_predictions("not a recognized rationale") is None
