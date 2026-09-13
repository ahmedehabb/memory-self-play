import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_proposer_semantic_reward.py"
SPEC = importlib.util.spec_from_file_location("audit_proposer_semantic_reward", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(AUDIT)


def _candidate():
    return {
        "step": 1,
        "stream_id": "conv",
        "candidate_idx": 0,
        "qtype": "single_hop",
        "question": "What did Lee buy?",
        "proposed_answer": "a camera",
        "proposer_reward": 1.0,
        "proposer_reward_reason": "solver_difficulty",
        "precomputed_verifier_outputs": {
            "A_grounding": {
                "solver_predictions": ["camera"],
                "empirical_canonical_f1_samples": [1.0],
            }
        },
        "downstream_branches": [
            {"writer_idx": 0, "prediction": "camera", "lexical_token_f1": 1.0, "judge_memory_sufficient": 1},
            {"writer_idx": 0, "prediction": "bicycle", "lexical_token_f1": 0.0, "judge_memory_sufficient": 1},
            {"writer_idx": 1, "prediction": "camera", "lexical_token_f1": 1.0, "judge_memory_sufficient": 0},
            {"writer_idx": 1, "prediction": "bicycle", "lexical_token_f1": 0.0, "judge_memory_sufficient": 0},
        ],
    }


def test_prepare_gate_a_keeps_privileged_predictions(tmp_path):
    source = tmp_path / "candidates.jsonl"
    source.write_text(json.dumps(_candidate()) + "\n")
    output = tmp_path / "gate_a.jsonl"
    AUDIT.prepare_gate_a(SimpleNamespace(inputs=[str(source)], output=str(output)))
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["source_kind"] == "gate_a_privileged_evidence"
    assert rows[0]["prediction"] == "camera"


def test_summary_separates_a_m_msup_and_z(tmp_path):
    source = tmp_path / "candidates.jsonl"
    source.write_text(json.dumps(_candidate()) + "\n")
    judgments = tmp_path / "judgments.jsonl"
    rows = []
    for prediction, verdict in (("camera", "correct"), ("bicycle", "incorrect")):
        rows.append({
            "pair_id": AUDIT._stable_id("What did Lee buy?", "a camera", prediction),
            "lexical_token_f1": float(verdict == "correct"),
            "verdict": verdict,
        })
    judgments.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "summary.json"
    AUDIT.summarize(SimpleNamespace(
        inputs=[str(source)], judgments=[str(judgments)], output=str(output)
    ))
    result = json.loads(output.read_text())
    candidate = result["candidates"][0]
    assert candidate["answerability_a"] == pytest.approx(1.0)
    assert candidate["end_to_end_m"] == pytest.approx(0.5)
    assert candidate["semantic_m_sup"] == pytest.approx(0.5)
    assert candidate["writer_support_fraction_derived"] == pytest.approx(0.5)
    assert candidate["solver_frontier_reward"] == pytest.approx(1.0)
    assert candidate["writer_gap_reward_witnessed"] == pytest.approx(0.5)
    assert candidate["system_regret_diagnostic"] == pytest.approx(0.5)

