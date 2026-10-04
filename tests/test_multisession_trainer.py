from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _session(index: int) -> dict:
    return {
        "session_id": f"s{index}",
        "timestamp": f"2026-01-{index + 1:02d}",
        "turns": [
            {"speaker": "A", "text": f"durable event number {index}"},
            {"speaker": "B", "text": f"response about event {index}"},
        ],
    }


def test_full_episode_plan_starts_empty_and_ends_at_sampled_row():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizon = 0
    trainer.stream_sessions = {"stream": [_session(i) for i in range(6)]}
    trainer.memory_namespace = "test"
    trainer.run_namespace = "run"
    trainer.global_steps = 3
    batch = SimpleNamespace(non_tensor_batch={
        "extra_info": np.array([{
            "stream_id": "stream", "k": 4, "window_id": "w4",
        }], dtype=object)
    })

    episode = trainer._plan_multisession_episode(batch)

    assert episode["start_session_index"] == 0
    assert episode["end_session_index"] == 4
    assert episode["session_ids"] == [f"s{i}" for i in range(5)]
    assert episode["initial_entries"] == []


def test_bounded_episode_uses_exact_preceding_policy_prefix():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizon = 3
    trainer.stream_sessions = {"stream": [_session(i) for i in range(6)]}
    trainer._online_prefixes = {
        "stream": {1: [{"id": "m1", "fact": "sampled policy state"}]}
    }
    trainer.memory_namespace = "test"
    trainer.run_namespace = "run"
    trainer.global_steps = 3
    batch = SimpleNamespace(non_tensor_batch={
        "extra_info": np.array([{
            "stream_id": "stream", "k": 4, "window_id": "w4",
        }], dtype=object)
    })

    episode = trainer._plan_multisession_episode(batch)

    assert episode["start_session_index"] == 2
    assert episode["session_ids"] == ["s2", "s3", "s4"]
    assert episode["initial_entries"][0]["fact"] == "sampled policy state"
    episode["initial_entries"][0]["fact"] = "mutated"
    assert trainer._online_prefixes["stream"][1][0]["fact"] == "sampled policy state"


def test_terminal_multihop_context_is_bounded_complete_sessions_and_includes_final():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.qprop_n = 6
    trainer.global_steps = 2
    trainer.data_seed = 7
    trainer.terminal_proposer_context_sessions = 3
    trainer.qprop_temperature = 0.9
    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = (
        lambda rows, _timing, phase, n, temperature: rows
    )
    sessions = [_session(i) for i in range(8)]
    episode = {
        "window_id": "w7",
        "stream_id": "stream",
        "sessions": sessions,
    }

    rows, tasks = trainer._propose_terminal_questions([episode], {})

    assert len(rows) == len(tasks) == 6
    for task in tasks:
        shown_sessions = {span["session_id"] for span in task["spans"]}
        assert 2 <= len(shown_sessions) <= 3
        assert "s7" in shown_sessions
        assert any(session_id != "s7" for session_id in shown_sessions)
        assert task["focus_span_ids"] == []
        # Complete sessions, not exact assigned turns: every selected session
        # contributes both turns to the free-choice evidence view.
        counts = {
            session_id: sum(
                span["session_id"] == session_id for span in task["spans"]
            )
            for session_id in shown_sessions
        }
        assert set(counts.values()) == {2}


def _generated(prompt, response):
    prompt = torch.tensor([prompt], dtype=torch.long)
    response = torch.tensor([response], dtype=torch.long)
    input_ids = torch.cat([prompt, response], dim=-1)
    tensors = {
        "prompts": prompt,
        "responses": response,
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(input_ids.shape[-1]).view(1, -1),
        "response_mask": torch.ones_like(response),
        "old_log_probs": torch.zeros_like(response, dtype=torch.float32),
        "token_level_scores": torch.zeros_like(response, dtype=torch.float32),
    }
    return DataProto(
        batch=TensorDict(tensors, batch_size=[1]),
        non_tensor_batch={
            "uid": np.array(["u"], dtype=object),
            "extra_info": np.array([{}], dtype=object),
        },
    )


def test_action_concat_left_pads_prompt_and_keeps_response_at_sequence_tail():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = SimpleNamespace(pad_token_id=99)
    short = _generated([10, 11], [20, 21])
    long = _generated([30, 31, 32, 33], [40, 41])

    combined = trainer._concat_generated_batches([short, long])

    assert combined.batch["prompts"][0].tolist() == [99, 99, 10, 11]
    assert combined.batch["input_ids"][0].tolist() == [99, 99, 10, 11, 20, 21]
    assert combined.batch["input_ids"][0, -2:].tolist() == [20, 21]
    assert combined.batch["attention_mask"][0].tolist() == [0, 0, 1, 1, 1, 1]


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


def test_episode_orchestration_chains_sampled_memory_and_defers_every_update(tmp_path):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizon = 0
    trainer.stream_sessions = {"stream": [_session(0), _session(1)]}
    trainer.memory_namespace = "test"
    trainer.run_namespace = "run"
    trainer.global_steps = 4
    trainer.data_seed = 1
    trainer.writer_n = 2
    trainer.live_proposer_train_updates = True
    trainer.inference_only = False
    trainer.qprop_n = 1
    trainer.qprop_temperature = 0.9
    trainer.writer_temperature = 0.8
    trainer.rollout_n = 1
    trainer.writer_grounding_gated_f1 = True
    trainer.writer_grounded_credit = 0.3
    trainer.mu = 0.1
    trainer.writer_invalid_penalty = -0.5
    trainer.writer_transaction_rejected_penalty = -0.5
    trainer.qprop_adv_estimator = "reinforce_plus_plus"
    trainer.sp_config = {"solver": {"temperature": 0.7}}
    trainer.role_update_order = ["writer", "qproposer", "solver"]
    trainer.rotate_role_update_order = False
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(default_local_dir=str(tmp_path / "ckpt"))
    )
    trainer.tokenizer = SimpleNamespace(
        pad_token_id=0,
        batch_decode=lambda responses, skip_special_tokens=True: [
            "{}" for _ in range(responses.shape[0])
        ],
    )
    trainer._place_last_token = MemSPRayTrainer._place_last_token.__get__(trainer)

    events = []
    carried_states = []
    prop_gen = _role_batch([{"slot": 0}])
    prop_tasks = [{"stream_id": "stream", "window_id": "w1"}]
    trainer._propose_terminal_questions = lambda episodes, timing: (
        events.append("proposer_generated") or prop_gen,
        prop_tasks,
    )
    trainer._capture_role_log_prob = lambda batch, role, temperature: (
        events.append(f"old_logprob:{role}") or batch
    )
    trainer._gate_proposals = lambda generated, tasks, timing: [{
        "valid": True,
        "eligible_for_role_training": True,
        "q": "What historical event happened in the first session?",
        "a": "durable event number 0",
        "qtype": "single_hop",
        "selected_evidence_ids": ["s0:1"],
        "source_spans": [],
        "distance": 1,
    }]

    def build_writer(episode, action_index, branch_entries):
        carried_states.append((action_index, [list(entries) for entries in branch_entries]))
        return _role_batch([{
            "writer_action_index": action_index,
            "writer_session_id": episode["session_ids"][action_index],
            "writer_absolute_session_index": action_index,
            "writer_branch_index": index,
            "mk_entries": __import__("json").dumps(entries),
        } for index, entries in enumerate(branch_entries)])

    trainer._build_writer_action_batch = build_writer

    def generate_role(batch, timing, phase, n, temperature):
        events.append(f"generated:{phase}")
        extras = []
        for extra in batch.non_tensor_batch["extra_info"]:
            for _ in range(n):
                extras.append(dict(extra))
        return _role_batch(extras, prompt_width=3 + int("a1" in phase))

    trainer._generate_role_trajectories = generate_role

    def commit(batch):
        action = int(batch.non_tensor_batch["extra_info"][0]["writer_action_index"])
        records = []
        for branch, extra in enumerate(batch.non_tensor_batch["extra_info"]):
            previous = __import__("json").loads(extra["mk_entries"])
            entries = previous + [{
                "id": f"m{action}-{branch}",
                "fact": f"sampled action {action} branch {branch}",
                "source_span_ids": [f"s{action}:1"],
            }]
            records.append({
                "episode_id": f"store-a{action}-b{branch}",
                "entries": entries,
                "memory_text": str(entries),
                "n_tokens": len(entries) * 10,
                "pre_memory_n_tokens": len(previous) * 10,
                "budget": 100,
                "contract_valid": True,
                "envelope_valid": True,
                "transaction_rejected": False,
                "n_ops": 1,
                "op_failures": {},
            })
        return records

    trainer._commit_memories = commit

    def sufficiency(records, questions, timing):
        events.append("terminal_sufficiency")
        trainer._last_sufficiency_answer_reward = [[1.0] for _ in records]
        trainer._last_sufficiency_f1 = [[1.0] for _ in records]
        return [[1] for _ in records]

    trainer._solver_sufficiency_check = sufficiency

    def assemble(records, questions, c, **kwargs):
        extras = [{
            "writer_idx": index,
            "q_idx": 0,
            "question": questions[index][0]["q"],
            "answer": questions[index][0]["a"],
            "qtype": questions[index][0]["qtype"],
            "proposer_candidate_idx": 0,
        } for index in range(len(records))]
        return _role_batch(extras), extras

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = lambda batch, timing: (
        events.append("terminal_solver_generated") or batch
    )

    def rewards(writer_batch, solver_batch, records, c, questions):
        events.append("terminal_rewards")
        acc = {(index, 0): [0.5 + 0.1 * index] for index in range(len(records))}
        zeros = torch.zeros(len(records))
        solver_values = torch.tensor([0.5, 0.6])
        return (
            trainer._place_last_token(zeros, writer_batch),
            trainer._place_last_token(solver_values, solver_batch),
            {},
            acc,
        )

    trainer._compute_memsp_rewards = rewards

    def proposer_rewards(generated, candidates, *args, **kwargs):
        candidates[0]["proposer_trainable"] = True
        return trainer._place_last_token(torch.tensor([0.5]), generated), {}

    trainer._compute_qproposer_rewards = proposer_rewards
    trainer._select_solver_update_rows = lambda extras, acc: list(range(len(extras)))
    trainer._dump_memsp_step = lambda *args, **kwargs: None
    trainer._dump_multisession_writer_step = lambda *args, **kwargs: None
    trainer._dump_proposer_step = lambda *args, **kwargs: None
    trainer._mem = lambda endpoint, payload: {"ok": True}

    def update(batch, role, timing):
        events.append(f"update:{role}")
        return {}

    trainer._update_on_trajectories = update
    input_batch = SimpleNamespace(non_tensor_batch={
        "extra_info": np.array([{
            "stream_id": "stream", "k": 1, "window_id": "w1",
        }], dtype=object)
    })

    solver, metrics = trainer._run_multisession_training_step(input_batch, {})

    assert solver is not None
    assert metrics["memsp/multisession_actions"] == 2
    assert len(carried_states[0][1]) == 1
    assert len(carried_states[1][1]) == 2
    assert carried_states[1][1][0][0]["fact"] == "sampled action 0 branch 0"
    assert carried_states[1][1][1][0]["fact"] == "sampled action 0 branch 1"
    first_update = next(i for i, event in enumerate(events) if event.startswith("update:"))
    assert events.index("terminal_solver_generated") < first_update
    assert events.index("terminal_rewards") < first_update
    assert all(
        not event.startswith("update:") for event in events[:first_update]
    )
