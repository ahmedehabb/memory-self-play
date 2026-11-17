"""Retention exam (2026-11-17): questions aimed at the turns behind entries the writers deleted or rewrote."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verl.protocol import DataProto  # noqa: E402

from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    edited_source_spans,
    retention_windows,
)


def _entry(key, fact, spans):
    return {"id": key, "fact": fact, "source_span_ids": list(spans)}


def test_edited_source_spans_counts_deletes_and_rewrites_per_branch_chain():
    initial = [_entry("m1", "Roy hikes", ["s0:1"]), _entry("m2", "Carol paints", ["s1:2"]),
               _entry("m3", "Lucy is a dog", ["s1:3", "s1:4"])]
    records = [
        [   # write 0: branch 0 keeps all (+ one new), branch 1 deletes m2
            {"entries": initial + [_entry("m4", "new", ["s2:1"])]},
            {"entries": [initial[0], initial[2]]},
        ],
        [   # write 1: branch 0 rewrites m3, branch 1 keeps its two (m2 already gone: not counted again)
            {"entries": [initial[0], initial[1], _entry("m3", "Lucy is Carol's dog", ["s1:3", "s1:4"]),
                         _entry("m4", "new", ["s2:1"])]},
            {"entries": [initial[0], initial[2]]},
        ],
    ]
    touched = edited_source_spans(initial, records)
    assert touched == {"s1:2": 1, "s1:3": 1, "s1:4": 1}
    assert edited_source_spans(initial, [[{"entries": initial}, {"entries": initial}]]) == {}


def test_retention_windows_rank_by_edits_and_skip_tested_or_unknown_turns():
    touched = {"s1:2": 3, "s1:9": 5, "s0:1": 1, "s7:1": 9, "junk": 4, "s2:1": 2}
    targets = retention_windows(touched, ["s0", "s1", "s2"], {"s0": 2, "s1": 4, "s2": 3}, ["s2:1"], limit=5)
    # s7 is outside the exam, s1:9 is past the session's last turn, s2:1 is already asked
    assert targets == [(1, 1, 3), (0, 1, 2)]
    assert retention_windows(touched, ["s0", "s1", "s2"], {"s0": 2, "s1": 4, "s2": 3}, [], limit=1) == [(1, 1, 3)]


def _batch(n):
    ids = torch.ones((n, 5), dtype=torch.long)
    extra = np.empty(n, dtype=object)
    extra[:] = [{} for _ in range(n)]
    return DataProto(batch=TensorDict({
        "prompts": ids[:, :3], "responses": ids[:, 3:], "input_ids": ids, "attention_mask": torch.ones_like(ids),
        "position_ids": torch.arange(5).repeat(n, 1), "response_mask": torch.ones((n, 2), dtype=torch.long),
    }, batch_size=[n]), non_tensor_batch={"extra_info": extra})


def test_retention_round_targets_edited_turns_and_joins_the_exam():
    sessions = [{"session_id": f"s{i}", "timestamp": f"2026-01-0{i + 1}",
                 "turns": [{"speaker": "A", "text": f"t{i}{j}"} for j in range(4)]} for i in range(3)]
    initial = [_entry("m1", "old fact", ["s0:2"]), _entry("m2", "kept fact", ["s0:3"])]
    episode = {"episode_id": "ep", "sessions": sessions[1:], "session_ids": ["s1", "s2"], "start_session_index": 1,
               "initial_entries": initial}
    exam_episode = {**episode, "window_id": "w::exam1", "sessions": sessions, "session_ids": ["s0", "s1", "s2"],
                    "start_session_index": 0, "writer_start_session_index": 1}
    plan = {
        "checkpoint": 1, "episode": exam_episode, "prop_gen": _batch(2), "prop_tasks": [{}, {}],
        "prop_cands": [{"valid": True, "q": "Old question?", "a": "x"}, {"valid": False, "q": ""}],
        "questions": [{"q": "Old question?", "evidence_ids": ["s0:3"], "_prop_k": 0}],
    }
    state = {"episode": episode, "exam_plans": [plan], "records_by_action": [
        [{"entries": initial}, {"entries": [initial[1]]}],          # branch 1 deletes m1 (source s0:2)
        [{"entries": initial}, {"entries": [initial[1]]}],
    ]}
    trainer = object.__new__(MemSPRayTrainer)
    trainer.retention_exam_slots = 8
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    seen_requests = []

    def collect(requests, timing):
        seen_requests.extend(requests)
        cands = [
            {"valid": True, "eligible_for_role_training": True, "q": "What was the old fact?", "a": "old",
             "qtype": "single_hop", "selected_evidence_ids": ["s0:2"], "source_spans": [], "distance": 2},
            {"valid": True, "eligible_for_role_training": True, "q": "Old question?", "a": "x",
             "qtype": "single_hop", "selected_evidence_ids": ["s0:3"], "source_spans": [], "distance": 2},
            {"valid": False, "q": "", "a": "", "qtype": "single_hop"},
        ]
        return [{"prop_gen": _batch(3), "prop_tasks": [{}, {}, {}], "prop_cands": cands}], {}

    trainer._collect_gated_terminal_exams = collect
    stats = {}
    trainer._add_retention_exam_questions([state], {}, stats)

    request = seen_requests[0]
    assert request["proposer_window_override"] == [[0, 1, 3]]          # session s0, around its turn 2
    assert request["proposer_qtype_quota_override"] == {"single_hop": 1.0} and request["proposer_no_refill"]
    assert request["window_id"].endswith("::retention")
    assert len(plan["prop_cands"]) == 5 and len(plan["prop_tasks"]) == 5 and len(plan["prop_gen"].batch) == 5
    assert [q["q"] for q in plan["questions"]] == ["Old question?", "What was the old fact?"]
    new = plan["questions"][1]
    assert new["_prop_k"] == 2 and new["retention_exam"] and new["evidence_ids"] == ["s0:2"]
    # a retention question that repeats an exam question is a duplicate, not a second question
    assert plan["prop_cands"][3]["valid"] is False and plan["prop_cands"][3]["reject_stage"] == "duplicate_question"
    assert stats["memsp/batching/retention_exam_questions"] == 1.0
    assert stats["memsp/batching/retention_exam_targets"] == 1.0


def test_no_edits_means_no_extra_round():
    sessions = [{"session_id": "s0", "timestamp": "d", "turns": [{"speaker": "A", "text": "t"}]}]
    initial = [_entry("m1", "f", ["s0:1"])]
    episode = {"episode_id": "ep", "sessions": sessions, "session_ids": ["s0"], "start_session_index": 0,
               "initial_entries": initial}
    plan = {"checkpoint": 0, "episode": {**episode, "window_id": "w"}, "prop_gen": _batch(1), "prop_tasks": [{}],
            "prop_cands": [{"valid": False}], "questions": []}
    state = {"episode": episode, "exam_plans": [plan], "records_by_action": [[{"entries": initial}]]}
    trainer = object.__new__(MemSPRayTrainer)
    trainer.retention_exam_slots = 8
    trainer._collect_gated_terminal_exams = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run"))
    stats = {}
    trainer._add_retention_exam_questions([state], {}, stats)
    assert stats == {"memsp/batching/retention_exam_targets": 0.0} and len(plan["prop_cands"]) == 1
