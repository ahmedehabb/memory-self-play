import importlib.util
from pathlib import Path


_PATH = Path(__file__).resolve().parents[1] / "examples/memsp/audit_writer_reward_counterfactual.py"
_SPEC = importlib.util.spec_from_file_location("writer_reward_counterfactual", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def _row(writer_idx, question_idx, post, recorded, *, valid=True, qtype="single_hop"):
    return {
        "step": 1,
        "writer_idx": writer_idx,
        "question_idx": question_idx,
        "question": f"q{question_idx}",
        "gold": f"a{question_idx}",
        "qtype": qtype,
        "solver_raw_answer_reward": post,
        "judge_pass": post == 1.0,
        "writer_contract_valid": valid,
        "writer_reward": recorded if valid else -1.0,
        "writer_reward_components": {
            "grounded_credit_weight": 0.0,
            "size_penalty": 0.0,
            "writer_quality_penalty": 0.0,
            "invalid_contract_penalty": -1.0,
            "reason": "valid_causal_reward" if valid else "invalid_contract_override",
        },
    }


def test_shared_delta_offset_preserves_writer_ranking_and_centered_signs():
    # recorded = absolute post reward - one shared pre-write baseline.
    rows = [
        _row(0, 0, 0.1, -0.3),
        _row(1, 0, 0.4, 0.0),
        _row(2, 0, 0.7, 0.3),
        _row(3, 0, 1.0, 0.6),
    ]
    result = _MODULE.audit_rows(rows, writer_n=4)
    assert result["winner_agreement"] == 1.0
    assert result["centered_advantage_sign_flip_fraction"] == 0.0
    assert result["maximum_centered_reward_difference"] < 1e-12


def test_audit_detects_a_reward_transformation_that_changes_training_choice():
    rows = [
        _row(0, 0, 0.1, 0.9),
        _row(1, 0, 0.4, 0.2),
        _row(2, 0, 0.7, 0.1),
        _row(3, 0, 1.0, 0.0),
    ]
    result = _MODULE.audit_rows(rows, writer_n=4)
    assert result["winner_agreement"] == 0.0
    assert result["centered_advantage_sign_flip_fraction"] > 0.0


def test_invalid_contract_override_is_reconstructed():
    rows = [
        _row(0, 0, 0.1, 0.1),
        _row(1, 0, 0.4, 0.4),
        _row(2, 0, 1.0, 1.0, valid=False),
        _row(3, 0, 0.7, 0.7),
    ]
    result = _MODULE.audit_rows(rows, writer_n=4)
    assert result["winner_agreement"] == 1.0
    assert result["writer_candidates"] == 4
