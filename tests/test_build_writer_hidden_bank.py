import importlib.util
import json
from pathlib import Path


_PATH = Path(__file__).resolve().parents[1] / "examples/memsp/build_writer_hidden_bank.py"
_SPEC = importlib.util.spec_from_file_location("build_writer_hidden_bank", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def _record(*, downstream_score=None, sufficient=1, contract_valid=True):
    branches = []
    if downstream_score is not None:
        branches.append({
            "judge_memory_sufficient": sufficient,
            "answer_contract_valid": contract_valid,
            "answer_reward": downstream_score,
        })
    return {
        "run": "selfplay-run",
        "step": 3,
        "stream_id": "stream-1",
        "qtype": "single_hop",
        "question": "What did Ada adopt?",
        "proposed_answer": "a dog",
        "selected_evidence_ids": ["s2:4"],
        "valid": True,
        "eligible_for_role_training": True,
        "gates": {"A_grounding": {"passed": True}},
        "downstream_branches": branches,
    }


def test_builder_keeps_only_empirically_solved_selfplay_questions(tmp_path):
    audit = tmp_path / "audit.jsonl"
    records = [
        _record(downstream_score=0.75),
        {**_record(downstream_score=0.49), "question": "Below threshold?"},
        {**_record(downstream_score=1.0, sufficient=0), "question": "Unsupported memory?"},
        {**_record(downstream_score=1.0, contract_valid=False), "question": "Malformed answer?"},
    ]
    audit.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    rows, summary = _MODULE.build([str(audit)], set(), solver_f1_threshold=0.5)

    assert len(rows) == 1
    assert rows[0]["origin"] == "self_play_generated"
    assert rows[0]["replay_eligible"] is True
    assert rows[0]["verified_solver_f1"] == 0.75
    assert rows[0]["verification_stage"] == "post_write_memory_solver_success"
    assert summary["rejected"] == {
        "no_successful_post_write_solver_branch": 3,
    }


def test_builder_requires_direct_evidence_verification(tmp_path):
    audit = tmp_path / "audit.jsonl"
    record = _record(downstream_score=1.0)
    record["gates"]["A_grounding"]["passed"] = False
    audit.write_text(json.dumps(record) + "\n", encoding="utf-8")

    rows, summary = _MODULE.build([str(audit)], set())

    assert rows == []
    assert summary["rejected"] == {"not_direct_evidence_verified": 1}
