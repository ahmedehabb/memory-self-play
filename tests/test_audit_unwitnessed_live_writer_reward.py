import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit_unwitnessed_live_writer_reward.py"
SPEC = importlib.util.spec_from_file_location("unwitnessed_writer", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _rows(writer, question, kind, support, score, recorded):
    return [{
        "step": 1,
        "writer_idx": writer,
        "question_idx": question,
        "kind": kind,
        "qtype": "single_hop",
        "question": f"q{question}",
        "gold": f"a{question}",
        "prediction": f"p{writer}",
        "judge_pass": support,
        "solver_raw_answer_reward": score,
        "writer_contract_valid": True,
        "writer_reward": recorded,
        "writer_reward_components": {
            "reason": "valid_causal_reward",
            "grounded_credit_weight": 0.0,
            "size_penalty": 0.0,
            "writer_quality_penalty": 0.0,
        },
    }]


def test_unwitnessed_live_variation_changes_writer_advantage():
    rows = []
    # q0 is an unwitnessed live question whose wrong-target score favors w0.
    # q1 is witnessed and favors w3. Recorded reward averages both questions.
    live_scores = [1.0, 0.0, 0.0, 0.0]
    witnessed_scores = [0.0, 0.2, 0.4, 0.8]
    recorded = [
        (live_scores[writer] + witnessed_scores[writer]) / 2
        for writer in range(4)
    ]
    for writer in range(4):
        rows += _rows(writer, 0, "live", 0, live_scores[writer], recorded[writer])
        rows += _rows(
            writer, 1, "live", int(writer == 3),
            witnessed_scores[writer], recorded[writer],
        )
    result = MODULE.audit_rows(rows)
    assert result["live_status_counts"] == {
        "unwitnessed_z0": 1, "witnessed": 1
    }
    assert result["unwitnessed_nonconstant_fraction"] == 1.0
    assert result["corrected_advantage_changed_group_fraction"] == 1.0
    assert result["winner_agreement"] == 0.0
    assert result["max_recorded_reward_reconstruction_error"] < 1e-12


def test_retention_z0_is_preserved_and_all_live_z0_group_becomes_noop():
    retention_rows = []
    for writer, score in enumerate([0.0, 0.2, 0.4, 0.8]):
        retention_rows += _rows(writer, 0, "reservoir_retention", 0, score, score)
    retained = MODULE.audit_rows(retention_rows)
    assert retained["groups_becoming_noop"] == 0
    assert retained["corrected_advantage_changed_group_fraction"] == 0.0

    live_rows = []
    for writer, score in enumerate([0.0, 0.2, 0.4, 0.8]):
        live_rows += _rows(writer, 0, "live", 0, score, score)
    live = MODULE.audit_rows(live_rows)
    assert live["groups_becoming_noop"] == 1
    assert live["comparable_groups"] == 0


def test_grounding_gated_counterfactual_removes_unsupported_f1_only():
    rows = []
    # Current additive utility gives writer 0 a 0.7 reward for an unsupported
    # exact guess. The grounding-gated formula makes it zero while preserving
    # writer 3's supported utility: c * [0.3 + 0.7 F1].
    scores = [1.0, 0.0, 0.0, 0.5]
    supports = [0, 0, 0, 1]
    current = [0.7, 0.0, 0.0, 0.65]
    for writer in range(4):
        writer_rows = _rows(
            writer, 0, "live", supports[writer], scores[writer], current[writer]
        )
        writer_rows[0]["writer_reward_components"]["grounded_credit_weight"] = 0.3
        rows += writer_rows
    result = MODULE.audit_rows(rows)
    assert result["live_z_histogram"] == {"1/4": 1}
    assert result["grounding_gated_changed_group_fraction"] == 1.0
    assert result["grounding_gated_winner_agreement"] == 0.0
    assert result["grounding_gated_advantage_sign_flip_fraction"] > 0.0
