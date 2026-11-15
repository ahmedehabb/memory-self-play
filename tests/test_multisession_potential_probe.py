"""The writer potential probe places every score on the right (action, branch, question)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

import quarl.trainer.ppo.memsp_ray_trainer as trainer_module
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _role_batch(extras, *, prompt_width=3, response_width=2):
    n = len(extras)
    prompts = torch.ones((n, prompt_width), dtype=torch.long)
    responses = torch.ones((n, response_width), dtype=torch.long)
    input_ids = torch.cat([prompts, responses], dim=-1)
    tensors = {
        "prompts": prompts,
        "responses": responses,
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(input_ids.shape[-1]).repeat(n, 1),
        "response_mask": torch.ones_like(responses),
    }
    return DataProto(
        batch=TensorDict(tensors, batch_size=[n]),
        non_tensor_batch={
            "uid": np.array([f"u{i}" for i in range(n)], dtype=object),
            "extra_info": np.array(extras, dtype=object),
        },
    )


def _question(text, first, evaluation):
    return {
        "q": text, "a": f"answer to {text}", "qtype": "single_hop",
        "first_evidence_session_index": first,
        "evaluation_session_index": evaluation,
        "terminal_session_index": evaluation,
    }


def _trainer(monkeypatch, table, seen):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace, trainer.global_steps, trainer.data_seed = "run", 3, 1
    trainer.multisession_potential_probe_n = 2
    trainer.answer_reward_metric = "self_judge"
    # Ungated blend with zero grounding weight: the probe score is the answer
    # score, isolating score placement (the blend has its own test below).
    trainer.writer_grounded_credit = 0.0
    trainer.writer_grounding_gated_f1 = False
    seen["grounding"] = 1.0

    def sufficiency(records, questions, timing, store_rationale=True, return_scores=False):
        assert return_scores and not store_rationale
        grid = [[seen["grounding"]] * len(qs) for qs in questions]
        return [[1] * len(qs) for qs in questions], grid

    trainer._solver_sufficiency_check = sufficiency

    def assemble(records, questions, c, **kwargs):
        assert all(all(flag == 1 for flag in row) for row in c)
        extras = [{
            "writer_idx": i, "q_idx": j, "question": question["q"],
            "answer": question["a"], "store": records[i]["episode_id"],
        } for i in range(len(records)) for j, question in enumerate(questions[i])]
        return _role_batch(extras), extras

    def generate(batch, timing, rollout_n=None, **kwargs):
        seen["rollout_n"] = rollout_n
        extras = [dict(e) for e in batch.non_tensor_batch["extra_info"] for _ in range(rollout_n)]
        for k, extra in enumerate(extras):
            extra["attempt"] = k % rollout_n
        return _role_batch(extras)

    def judges(batch):
        extras = batch.non_tensor_batch["extra_info"]
        return [table[(e["store"], e["question"])][e["attempt"]] for e in extras], 0

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = judges
    trainer.tokenizer = SimpleNamespace(
        batch_decode=lambda responses, skip_special_tokens=True: ["r"] * responses.shape[0]
    )
    monkeypatch.setattr(trainer_module, "extract_answer", lambda text: "ans")
    monkeypatch.setattr(trainer_module, "solver_search_evidence_valid", lambda text, mode: True)
    return trainer


def test_probe_scores_each_snapshot_and_averages_attempts(monkeypatch):
    seen = {}
    # actions at sessions 4..6 of a bounded episode, 2 branches
    records = [[{"episode_id": f"a{a}b{b}"} for b in range(2)] for a in range(3)]
    questions = [_question("early", 2, 6), _question("mid", 5, 5)]
    table = {}
    for a in range(3):
        for b in range(2):
            table[(f"a{a}b{b}", "early")] = [a * 0.25, a * 0.25 + 0.5 * b]
            table[(f"a{a}b{b}", "mid")] = [1.0, 0.0]
    trainer = _trainer(monkeypatch, table, seen)
    episode = {"episode_id": "ep", "start_session_index": 4, "end_session_index": 6}

    potentials, stats = trainer._probe_writer_potentials(episode, records, questions, {})

    assert seen["rollout_n"] == 2
    # "early" is probed on all three snapshots; "mid" only on the session-5 snapshot
    assert set(potentials[0][0]) == {0} and set(potentials[1][0]) == {0, 1} and set(potentials[2][0]) == {0}
    assert potentials[2][1][0] == pytest.approx((0.5 + 1.0) / 2)  # mean over the 2 attempts
    assert potentials[1][0][1] == pytest.approx(0.5)
    assert stats["memsp/writer_potential/probe_snapshots"] == 6
    assert stats["memsp/writer_potential/probe_rows"] == (3 * 2 + 1 * 2) * 2


def test_probe_scores_zero_with_a_malformed_search(monkeypatch):
    seen = {}
    records = [[{"episode_id": "a0b0"}]]
    table = {("a0b0", "q"): [1.0, 1.0]}
    trainer = _trainer(monkeypatch, table, seen)
    monkeypatch.setattr(trainer_module, "search_contract_valid", lambda text: False)
    potentials, _ = trainer._probe_writer_potentials(
        {"episode_id": "ep", "start_session_index": 0, "end_session_index": 0},
        records, [_question("q", 0, 0)], {},
    )
    assert potentials[0][0][0] == 0.0


def test_probe_score_uses_the_exam_grounded_blend(monkeypatch):
    seen = {}
    records = [[{"episode_id": "a0b0"}]]
    table = {("a0b0", "q"): [1.0, 0.0]}
    trainer = _trainer(monkeypatch, table, seen)
    trainer.writer_grounded_credit = 0.3
    trainer.writer_grounding_gated_f1 = True
    seen["grounding"] = 0.5
    potentials, _ = trainer._probe_writer_potentials(
        {"episode_id": "ep", "start_session_index": 0, "end_session_index": 0},
        records, [_question("q", 0, 0)], {},
    )
    assert potentials[0][0][0] == pytest.approx(0.5 * (0.3 + 0.7 * 0.5))


@pytest.mark.parametrize("metric,gated,blend,judge,expected", [
    ("self_judge", True, 0.0, 1.0, 2 / 3),
    ("self_judge", False, 0.25, 1.0, 0.75 + 0.25 * 2 / 3),
    ("token_f1", False, 0.0, None, 2 / 3),
    ("exact_match", False, 0.0, None, 0.0),
])
def test_probe_uses_configured_answer_reward_not_bare_judge(
    monkeypatch, metric, gated, blend, judge, expected,
):
    trainer = _trainer(monkeypatch, {("a0b0", "q"): [judge, judge]}, {})
    trainer.answer_reward_metric = metric
    trainer.answer_reward_judge_gated_f1 = gated
    trainer.answer_reward_f1_blend = blend
    question = {**_question("q", 0, 0), "a": "ans extra"}
    values, _ = trainer._probe_writer_potentials(
        {"episode_id": "ep", "start_session_index": 0, "end_session_index": 0},
        [[{"episode_id": "a0b0"}]], [question], {},
    )
    assert values[0][0][0] == pytest.approx(expected)
