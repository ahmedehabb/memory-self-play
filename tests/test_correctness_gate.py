"""Gate C (2026-10-10): the policy judges whether the proposer's answer is correct from what the proposer saw."""
from types import SimpleNamespace

import numpy as np

from quarl.memsp.correctness_judge import (
    CORRECTNESS_SYSTEM,
    correctness_decision,
    correctness_messages,
    correctness_turns,
    parse_correctness,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

SHOWN = [
    {"span_id": "s3:2", "session_id": "s3", "timestamp": "2:10 pm on 23 June, 2022", "text": "Joan: I bought a kayak!"},
    {"span_id": "s3:1", "session_id": "s3", "timestamp": "2:10 pm on 23 June, 2022", "text": "Grace: Hi Joan!"},
]
OTHER = {"span_id": "s1:4", "session_id": "s1", "timestamp": "9:00 am on 2 May, 2022", "text": "Joan: I love the lake."}


def test_context_is_what_the_proposer_saw_in_conversation_order():
    turns = correctness_turns(SHOWN, [SHOWN[0], OTHER])
    assert [t["span_id"] for t in turns] == ["s1:4", "s3:1", "s3:2"]  # cited once, sessions in order
    messages = correctness_messages("6:00 pm on 6 August, 2022", "What did Joan buy?", "a kayak", turns)
    assert messages[0]["content"] == CORRECTNESS_SYSTEM and "<search>" not in CORRECTNESS_SYSTEM
    user = messages[1]["content"]
    assert "Session 1 (Monday, 2 May 2022)" in user and "Session 3 (Thursday, 23 June 2022)" in user  # 2026-11-06: weekday headers
    assert user.endswith("The question is asked on 6:00 pm on 6 August, 2022.\nQUESTION: What did Joan buy?\n"
                         "REFERENCE ANSWER: a kayak")


def test_verdicts():
    assert parse_correctness("<think>maybe <answer>WRONG</answer></think>\n<answer>CORRECT</answer>") is True
    assert parse_correctness("<think>x</think>\n<answer>WRONG: the turn says a canoe</answer>") is False
    assert parse_correctness("<think>x</think>\nIt is fine.") is None
    assert correctness_decision([True])["passed"] is True
    assert correctness_decision([False, True, False])["passed"] is False
    assert correctness_decision([None, True])["passed"] is True  # unparsed votes do not count
    assert correctness_decision([None])["passed"] is None  # inconclusive, never a proposer failure


def test_trainer_judges_each_candidate_once_per_vote_and_pads_to_world_size():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.correctness_gate_votes = 1
    trainer.verification_temperature = 0.6
    trainer.qprop_verification_batch_size = 64
    trainer.actor_rollout_wg = SimpleNamespace(world_size=4)
    specs = {
        5: {"q": "What did Joan buy?", "a": "a kayak", "qtype": "single_hop", "spans": [SHOWN[0]],
            "shown_spans": SHOWN, "asked_on": "6:00 pm on 6 August, 2022"},
        9: {"q": "When did Joan buy a kayak?", "a": "May 2022", "qtype": "temporal", "spans": [SHOWN[0]],
            "shown_spans": SHOWN, "asked_on": "6:00 pm on 6 August, 2022"},
        11: {"q": "What does Joan love?", "a": "the lake", "qtype": "multi_hop", "spans": [OTHER],
             "shown_spans": SHOWN, "seen_spans": [OTHER, SHOWN[0]], "asked_on": "6:00 pm on 6 August, 2022"},
    }
    verdicts = {0: "<answer>CORRECT</answer>", 1: "<answer>WRONG: it was June</answer>", 2: "no verdict"}
    seen = {}

    def generate(batch, timing, phase, n, temperature):
        seen.update(phase=phase, n=n, rows=len(batch), prompt=batch[0]["prompt"])
        extras = [row["extra_info"] for row in batch for _ in range(n)]
        texts = [verdicts.get(e["judge_index"], "<answer>CORRECT</answer>") for e in extras]
        return SimpleNamespace(batch={"responses": texts},
                               non_tensor_batch={"extra_info": np.asarray(extras, dtype=object)})

    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = generate
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: list(r))
    out = trainer._judge_correctness(specs, {})
    assert seen["phase"] == "gate_correctness" and seen["n"] == 1 and seen["rows"] == 4  # 3 padded to 4
    assert seen["prompt"][0]["content"] == CORRECTNESS_SYSTEM
    assert out[5]["passed"] is True and out[9]["passed"] is False and out[11]["passed"] is None
    assert out[5]["context_turns"] == 2
    assert out[11]["context_turns"] == 3  # shown session + a search result from another session, each once


def test_gate_flow_routes_configured_kinds_to_gate_c():
    import inspect
    src = inspect.getsource(MemSPRayTrainer)
    assert 'spec.get("qtype") in correctness_kinds' in src
    assert 'and (gate_v_kinds is None or spec.get("qtype") in gate_v_kinds)' in src  # gate V only for its kinds
    assert '"seen_spans": [' in src  # gate C sees the proposer's search results too
    assert 'rec["reject_stage"] = "gate_C"' in src
    assert 'rec["selection_stage"] = "gate_C_verification_inconclusive"' in src
