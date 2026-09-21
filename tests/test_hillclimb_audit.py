import json

from scripts.audit_hillclimb_run import (
    response_json,
    summarize_memory_snapshots,
    summarize_proposer,
    summarize_trajectories,
    summarize_validation,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_proposer_audit_separates_cross_evidence_answer_collisions(tmp_path):
    rows = [
        {
            "question": "What does the shared photo depict?",
            "proposed_answer": "a mountain",
            "evidence_span_ids": ["s1:1"],
            "proposer_reward": 1.0,
            "selected_for_solver": True,
            "proposer_trainable": True,
            "valid": True,
            "qtype": "single_hop",
        },
        {
            "question": "What does the shared photo depict!",
            "proposed_answer": "a dog",
            "evidence_span_ids": ["s2:1"],
            "proposer_reward": 0.8,
            "selected_for_solver": True,
            "proposer_trainable": True,
            "valid": True,
            "qtype": "single_hop",
        },
        {
            "question": "Where did Nia travel?",
            "proposed_answer": "Berlin",
            "evidence_span_ids": ["s3:1"],
            "proposer_reward": 0.2,
            "selected_for_solver": False,
            "proposer_trainable": False,
            "valid": True,
            "qtype": "single_hop",
        },
    ]
    _write_jsonl(tmp_path / "proposer_candidates" / "step_0001.jsonl", rows)

    result = summarize_proposer(tmp_path)

    assert result["cross_evidence_question_collision_instance_rate"] == 2 / 3
    assert result["cross_evidence_answer_collision_instance_rate"] == 2 / 3
    assert result["cross_evidence_collision_reward_mean"] == 0.9
    collision = result["cross_evidence_collision_groups"][0]
    assert collision["distinct_evidence_bundles"] == 2
    assert collision["distinct_answers"] == 2
    assert collision["answer_collision"] is True


def test_proposer_audit_reconstructs_writer_support_tiers(tmp_path):
    rows = [
        {
            "question": "q0", "qtype": "single_hop", "proposer_reward": 0.0,
            "proposer_trainable": False, "selected_for_solver": True,
            "downstream_branches": [
                {"writer_idx": 0, "judge_memory_sufficient": 0},
                {"writer_idx": 1, "judge_memory_sufficient": 0},
            ],
        },
        {
            "question": "q1", "qtype": "single_hop", "proposer_reward": 0.8,
            "proposer_trainable": True, "selected_for_solver": True,
            "downstream_branches": [
                {"writer_idx": 0, "judge_memory_sufficient": 1},
                {"writer_idx": 1, "judge_memory_sufficient": 0},
            ],
        },
        {
            "question": "q2", "qtype": "single_hop", "proposer_reward": 0.2,
            "proposer_trainable": True, "selected_for_solver": True,
            "downstream_branches": [
                {"writer_idx": 0, "judge_memory_sufficient": 1},
                {"writer_idx": 1, "judge_memory_sufficient": 1},
            ],
        },
    ]
    _write_jsonl(tmp_path / "proposer_candidates" / "step_0001.jsonl", rows)

    result = summarize_proposer(tmp_path)

    assert set(result["writer_support_tiers"]) == {"z=0", "0<z<1", "z=1"}
    assert result["writer_support_tiers"]["0<z<1"]["mean_support_fraction"] == 0.5
    assert result["writer_support_tiers"]["z=0"]["trainable_rate"] == 0.0


def test_writer_audit_parses_operation_mix_after_thinking(tmp_path):
    row = {
        "step": 1, "episode_id": "ep", "writer_idx": 0,
        "writer_response": '<think>draft {not json}</think>\n{"add":[{"text":"a"}],"update":[{"id":"m1"}],"delete":[]}',
        "writer_contract_valid": True, "writer_reward": 0.5,
        "solver_policy_reward": 1.0, "qtype": "single_hop",
    }
    _write_jsonl(tmp_path / "trajectories" / "step_0001.jsonl", [row])

    assert response_json(row["writer_response"])["add"][0]["text"] == "a"
    result = summarize_trajectories(tmp_path)
    assert result["writer"]["operation_types"] == {"add": 1, "update": 1, "delete": 0}


def test_writer_audit_parses_current_operations_array_contract(tmp_path):
    row = {
        "step": 1, "episode_id": "ep", "writer_idx": 0,
        "writer_response": json.dumps({"operations": [
            {"op": "add", "text": "a", "source_span_ids": ["s1:1"]},
            {"op": "update", "id": "m1", "text": "b", "source_span_ids": ["s1:2"]},
            {"op": "delete", "id": "m2"},
        ]}),
        "writer_contract_valid": True, "writer_reward": 0.5,
        "solver_policy_reward": 1.0, "qtype": "single_hop",
    }
    _write_jsonl(tmp_path / "trajectories" / "step_0001.jsonl", [row])

    result = summarize_trajectories(tmp_path)
    assert result["writer"]["operation_types"] == {
        "add": 1, "update": 1, "delete": 1,
    }


def test_memory_snapshot_audit_tracks_loss_and_reacquisition(tmp_path):
    rows = [
        (0, [
            {"id": "m1", "fact": "alpha", "source_span_ids": ["s1:1"]},
            {"id": "m2", "fact": "alpha", "source_span_ids": ["s1:1"]},
        ]),
        (5, [{"id": "m3", "fact": "beta", "source_span_ids": ["s1:2"]}]),
        (10, [{"id": "m4", "fact": "alpha", "source_span_ids": ["s1:1"]}]),
    ]
    for step, entries in rows:
        payload = {"conv": {"entries": entries, "n_tokens": 10}}
        path = tmp_path / f"step_{step:04d}_memory.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

    result = summarize_memory_snapshots(tmp_path.glob("step_*_memory.json"))

    assert result["progression"][0]["duplicate_fact_entries"] == 1
    assert result["progression"][1]["spans_lost_since_previous"] == 1
    assert result["progression"][2]["spans_reacquired"] == 1


def test_validation_audit_attributes_writer_retrieval_and_solver(tmp_path):
    memory = {
        "conv": {
            "entries": [
                {"id": "m1", "fact": "alpha", "source_span_ids": ["s1:1"]},
                {"id": "m2", "fact": "beta", "source_span_ids": ["s1:2"]},
            ]
        }
    }
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    (val_dir / "step_0000_memory.json").write_text(json.dumps(memory), encoding="utf-8")
    rows = [
        {
            "conversation": "conv", "question": "q1", "qtype": "single_hop",
            "evidence_ids": ["s1:1"], "gold": "a", "prediction": "a",
            "score_canonical": 1.0,
            "response": '<information>[{"id":"m1"}]</information>',
        },
        {
            "conversation": "conv", "question": "q2", "qtype": "single_hop",
            "evidence_ids": ["s1:2"], "gold": "b", "prediction": "wrong",
            "score_canonical": 0.0,
            "response": '<information>[{"id":"m2"}]</information>',
        },
        {
            "conversation": "conv", "question": "q3", "qtype": "multi_hop",
            "evidence_ids": ["s1:1", "s1:2"], "gold": "a and b", "prediction": "a",
            "score_canonical": 0.5,
            "response": '<information>[{"id":"m1"}]</information>',
        },
        {
            "conversation": "conv", "question": "q4", "qtype": "single_hop",
            "evidence_ids": ["s9:9"], "gold": "lost", "prediction": "wrong",
            "score_canonical": 0.0, "response": "<answer>wrong</answer>",
        },
    ]
    _write_jsonl(val_dir / "step_0000.jsonl", rows)

    result = summarize_validation(tmp_path)
    final = result["failure_ownership"]["final"]

    assert final["memory_all_rate"] == 3 / 4
    assert final["retrieval_all_rate"] == 2 / 4
    assert final["first_failure_counts"] == {
        "exact_success": 1,
        "solver_or_scoring": 1,
        "retrieval_partial": 1,
        "writer_none": 1,
    }
