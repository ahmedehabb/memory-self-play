import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_proposer_gate_semantics.py"
SPEC = importlib.util.spec_from_file_location("analyze_proposer_gate_semantics", SCRIPT)
ANALYZE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ANALYZE)


def test_gate_conflict_and_semantic_mh_false_pass(tmp_path):
    question, answer = "Which two pets?", "Poppy and Daisy"
    candidate = {
        "candidate_idx": 0,
        "qtype": "multi_hop",
        "question": question,
        "proposed_answer": answer,
        "selected_for_solver": True,
        "precomputed_verifier_outputs": {
            "B_full_corpus_consistency": {
                "candidate_verdict": "correct",
                "solver_prediction": "Poppy and Pepper",
                "solver_predictions": ["Poppy and Pepper"],
            },
            "MH_leave_one_out": {
                "passed": True,
                "ablations": [
                    {"solver_prediction": answer, "solver_predictions": [answer]},
                    {"solver_prediction": "Unknown", "solver_predictions": ["Unknown"]},
                ],
            },
        },
    }
    source = tmp_path / "candidates.jsonl"
    source.write_text(json.dumps(candidate) + "\n")
    judgments = tmp_path / "judgments.jsonl"
    pairs = [("Poppy and Pepper", "incorrect"), (answer, "correct"), ("Unknown", "incorrect")]
    judgments.write_text("".join(json.dumps({
        "pair_id": ANALYZE.stable_id(question, answer, prediction), "verdict": verdict,
    }) + "\n" for prediction, verdict in pairs))
    output = tmp_path / "summary.json"
    ANALYZE.analyze(SimpleNamespace(
        inputs=[str(source)], judgments=[str(judgments)], output=str(output)
    ))
    result = json.loads(output.read_text())
    assert result["summary"]["gate_b"]["candidate_supported_full_corpus_semantic_conflicts"] == 1
    assert result["summary"]["gate_mh"]["current_false_pass"] == 1
    assert result["summary"]["gate_mh"]["current_false_reject"] == 0

