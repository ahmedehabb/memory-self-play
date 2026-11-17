from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto

from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _ExamMetricAccumulator,
    _aggregate_episode_metrics,
)
from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer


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
    trainer.multi_session_horizons = [0]
    trainer.multi_session_episodes_per_step = 1
    trainer.multisession_intermediate_exams = 1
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
    assert episode["raw_prefix_session_ids"] == [f"s{i}" for i in range(5)]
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
    assert episode["raw_prefix_session_ids"] == ["s0", "s1", "s2", "s3", "s4"]
    assert episode["initial_entries"][0]["fact"] == "sampled policy state"
    episode["initial_entries"][0]["fact"] = "mutated"
    assert trainer._online_prefixes["stream"][1][0]["fact"] == "sampled policy state"


def test_one_write_episode_writes_only_the_endpoint_on_its_seeded_prefix():
    """2026-10-08 ladder rung 1: horizon 1 = one write (the endpoint session) on the
    current-policy memory of every earlier session; the proposer still sees the raw prefix."""
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizon = 1
    trainer.stream_sessions = {"stream": [_session(i) for i in range(6)]}
    trainer._online_prefixes = {
        "stream": {3: [{"id": "m1", "fact": "seed state through s3"}]}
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

    assert episode["start_session_index"] == 4
    assert episode["session_ids"] == ["s4"]
    assert episode["realized_horizon"] == 1
    assert episode["raw_prefix_session_ids"] == ["s0", "s1", "s2", "s3", "s4"]
    assert episode["initial_entries"][0]["fact"] == "seed state through s3"
    with pytest.raises(ValueError, match="horizon must be 0 or >= 1"):
        trainer._plan_multisession_episode(batch, horizon=-1)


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


@pytest.mark.parametrize("role", ["writer", "qproposer", "solver"])
def test_every_trainable_role_masks_prompt_context(role):
    batch = _generated([10, 11, 12], [20, 21])

    SSPRayPPOTrainer._assert_policy_action_mask(batch, role)

    # The actor's loss mask has response width only; it cannot address any of
    # the three prompt/context tokens (raw sessions, memory, or instructions).
    assert batch.batch["response_mask"].shape[-1] == 2
    assert batch.batch["prompts"].shape[-1] == 3


def test_solver_allows_masked_inline_environment_but_other_roles_do_not():
    batch = _generated([10, 11], [20, 21])
    batch.batch["response_mask"][0, 0] = 0

    SSPRayPPOTrainer._assert_policy_action_mask(batch, "solver")
    with pytest.raises(RuntimeError, match="non-tool row"):
        SSPRayPPOTrainer._assert_policy_action_mask(batch, "writer")
    with pytest.raises(RuntimeError, match="non-tool row"):
        SSPRayPPOTrainer._assert_policy_action_mask(batch, "qproposer")


def test_tool_using_proposer_rows_may_carry_masked_tool_results():
    """The search proposer's rows call the search tool (need_tools_kwargs), so
    their responses legitimately contain masked tool results (ms7 e6 crashed
    on the old role-wide check at its first proposer update)."""
    batch = _generated([10, 11], [20, 21])
    batch.batch["response_mask"][0, 0] = 0
    batch.non_tensor_batch["extra_info"] = np.array([{"need_tools_kwargs": True}], dtype=object)
    SSPRayPPOTrainer._assert_policy_action_mask(batch, "qproposer")


def test_feedback_capable_writer_rows_may_carry_masked_store_results():
    """A store answer is environment context, not a writer action token."""
    batch = _generated([10, 11], [20, 21, 22])
    batch.batch["response_mask"][0, 1] = 0
    batch.non_tensor_batch["extra_info"] = np.array(
        [{"writer_env": '{"retries": 1}'}], dtype=object
    )

    SSPRayPPOTrainer._assert_policy_action_mask(batch, "writer")

    # The same marker must not grant another role permission to hide tokens.
    with pytest.raises(RuntimeError, match="non-tool row"):
        SSPRayPPOTrainer._assert_policy_action_mask(batch, "qproposer")


def test_exam_metrics_use_stable_scopes_and_population_weighting():
    checkpoint_a = _ExamMetricAccumulator()
    checkpoint_a.add_exam(
        "checkpoint",
        reward_metrics={
            "memsp/solver_answer_reward_single_hop": 0.2,
            "memsp/solver_n_single_hop": 2,
        },
        qprop_metrics={
            "qprop/valid_rate": 0.5,
            "qprop/reject_gate_Q": 1,
            "qprop/valid_rate_single_hop": 0.5,
            "qprop/n_single_hop": 2,
            "qprop/n_scored": 2,
            "qprop/success_rate_mean": 0.25,
            "qprop/success_rate_std": 0.25,
        },
        solver_rows=2,
        writer_rows=2,
        questions=[{}, {}],
        candidates=[
            {"qtype": "single_hop", "valid": True},
            {"qtype": "single_hop", "valid": False},
        ],
    )
    checkpoint_b = _ExamMetricAccumulator()
    checkpoint_b.add_exam(
        "checkpoint",
        reward_metrics={
            "memsp/solver_answer_reward_single_hop": 0.8,
            "memsp/solver_n_single_hop": 4,
        },
        qprop_metrics={
            "qprop/valid_rate": 0.75,
            "qprop/reject_gate_Q": 2,
            "qprop/valid_rate_single_hop": 0.75,
            "qprop/n_single_hop": 4,
            "qprop/n_scored": 4,
            "qprop/success_rate_mean": 0.75,
            "qprop/success_rate_std": 0.25,
        },
        solver_rows=4,
        writer_rows=2,
        questions=[{}, {}, {}, {}],
        candidates=[
            {"qtype": "single_hop", "valid": value}
            for value in (True, True, True, False)
        ],
    )
    terminal = _ExamMetricAccumulator()
    terminal.add_exam(
        "terminal",
        reward_metrics={},
        qprop_metrics={"qprop/valid_rate": 1.0},
        solver_rows=1,
        writer_rows=2,
        questions=[{}],
        candidates=[{"qtype": "temporal", "valid": True}],
    )

    checkpoint_a.merge(checkpoint_b)
    checkpoint_a.merge(terminal)
    metrics = checkpoint_a.metrics()

    assert not any(
        __import__("re").match(r"memsp/exam_\d+/", key)
        for key in metrics
    )
    assert metrics["memsp/exam_checkpoint/exam_count"] == 2
    assert metrics["memsp/exam_terminal/exam_count"] == 1
    assert metrics["memsp/exam_all/exam_count"] == 3
    assert metrics["memsp/exam_all/question_count"] == 7
    assert metrics["memsp/exam_checkpoint/qprop/reject_gate_Q"] == 3
    assert metrics["memsp/exam_checkpoint/qprop/valid_rate"] == pytest.approx(
        (0.5 * 2 + 0.75 * 4) / 6
    )
    assert metrics[
        "memsp/exam_checkpoint/solver_answer_reward_single_hop"
    ] == pytest.approx((0.2 * 2 + 0.8 * 4) / 6)
    assert metrics[
        "memsp/exam_checkpoint/qprop/success_rate_std"
    ] == pytest.approx(np.std([0.0, 0.5, 0.5, 0.5, 1.0, 1.0]))
    assert metrics["memsp/exam_all/qprop/valid_rate"] == pytest.approx(5 / 7)


def test_episode_metrics_sum_work_but_do_not_publish_batch_slot_keys():
    metrics = _aggregate_episode_metrics({
        "memsp/multisession_actions": [2.0, 8.0],
        "memsp/terminal_questions": [3.0, 5.0],
        "memsp/writer_branches_generated": [8.0, 32.0],
        "memsp/writer_branches_trained": [4.0, 24.0],
    })

    assert metrics["memsp/multisession_actions"] == 5.0
    assert metrics["memsp/multisession_actions_min"] == 2.0
    assert metrics["memsp/multisession_actions_max"] == 8.0
    assert metrics["memsp/terminal_questions"] == 8.0
    assert metrics["memsp/writer_branches_generated"] == 40.0
    assert metrics["memsp/writer_branch_train_rate"] == pytest.approx(28 / 40)
    assert not any("/episode_" in key for key in metrics)


def test_mask_contract_rejects_response_not_at_input_tail():
    batch = _generated([10, 11], [20, 21])
    batch.batch["input_ids"][0, -1] = 99

    with pytest.raises(RuntimeError, match="final response-width region"):
        SSPRayPPOTrainer._assert_policy_action_mask(batch, "solver")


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


@pytest.mark.parametrize("writer_credit", ["question_delta", "question_delta_drift", "terminal", "potential_delta", "potential_return"])
def test_episode_orchestration_chains_sampled_memory_and_defers_every_update(tmp_path, writer_credit):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multisession_writer_credit = writer_credit.replace("_drift", "")
    trainer.multisession_potential_probe_n = 1
    # "_drift": every carried value is also probed (the drift diagnostic path)
    trainer.question_delta_drift_probe_fraction = 1.0 if writer_credit.endswith("_drift") else 0.0
    trainer.multi_session_horizon = 0
    trainer.multi_session_horizons = [0]
    trainer.multi_session_episodes_per_step = 1
    trainer.multisession_intermediate_exams = 1
    trainer.stream_sessions = {
        "stream": [_session(0), _session(1), _session(2)]
    }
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
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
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
    dumped_exam_indices = []
    prop_gen = _role_batch([{"slot": 0}])
    prop_tasks = [{"stream_id": "stream", "window_id": "w1"}]
    trainer._propose_terminal_questions = lambda episodes, timing: (
        events.append("proposer_generated") or prop_gen,
        prop_tasks,
    )
    trainer._capture_role_log_prob = lambda batch, role, temperature: (
        events.append(f"old_logprob:{role}") or batch
    )
    trainer._gate_proposals = lambda generated, tasks, timing, **kwargs: [{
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

    def sufficiency(records, questions, timing, store_rationale=True, return_scores=False):
        if return_scores:  # potential-probe grounding of every snapshot
            return (
                [[1] * len(qs) for qs in questions],
                [[1.0] * len(qs) for qs in questions],
            )
        events.append("terminal_sufficiency")
        trainer._last_sufficiency_answer_reward = [[1.0] for _ in records]
        trainer._last_sufficiency_f1 = [[1.0] for _ in records]
        return [[1] for _ in records]

    trainer._solver_sufficiency_check = sufficiency

    def assemble(records, questions, c, **kwargs):
        extras = [{
            "writer_idx": index,
            "q_idx": q_index,
            "question": question["q"],
            "answer": question["a"],
            "qtype": question["qtype"],
            "proposer_candidate_idx": 0,
        } for index in range(len(records))
            for q_index, question in enumerate(questions[index])]
        return _role_batch(extras), extras

    trainer._assemble_solver_branches = assemble
    def solver_generation(batch, timing, **kwargs):
        if "rollout_n" in kwargs:
            events.append(f"potential_probe:{kwargs['rollout_n']}:{len(batch.batch)}")
        else:
            events.append("terminal_solver_generated")
        return batch

    trainer._generate_solver_trajectories = solver_generation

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
    trainer._dump_memsp_step = lambda *args, **kwargs: (
        dumped_exam_indices.append(
            args[3][0][0]["evaluation_session_index"]
        )
    )
    trainer._dump_multisession_writer_step = lambda *args, **kwargs: None
    trainer._dump_proposer_step = lambda *args, **kwargs: None
    trainer._mem = lambda endpoint, payload: {"ok": True}

    def update(batch, role, timing):
        events.append(f"update:{role}")
        return {}

    trainer._update_on_trajectories = update
    input_batch = DataProto(
        batch=TensorDict({}, batch_size=[1]),
        non_tensor_batch={
            "extra_info": np.array([{
                "stream_id": "stream", "k": 2, "window_id": "w2",
            }], dtype=object)
        },
    )

    solver, metrics = trainer._run_multisession_training_step(input_batch, {})

    assert solver is not None
    assert metrics["memsp/multisession_actions"] == 3
    assert metrics["memsp/exam_checkpoint/exam_count"] == 1
    assert metrics["memsp/exam_terminal/exam_count"] == 1
    assert metrics["memsp/exam_all/exam_count"] == 2
    assert not any(
        __import__("re").match(r"memsp/exam_\d+/", key)
        for key in metrics
    )
    assert dumped_exam_indices == [1, 2]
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
    probes = [event for event in events if event.startswith("potential_probe:")]
    if writer_credit == "question_delta_drift":
        # both exams' copies of the question are carried from write 0 on both
        # branches: one probe pass of 2 snapshots x 2 questions, metrics only
        assert probes == ["potential_probe:1:4"]
        assert metrics["memsp/writer_question_delta/drift_n"] == 4
        assert metrics["memsp/writer_credit/trainable_frac"] == pytest.approx(1 / 3)
        return
    if writer_credit == "question_delta":
        # the only question cites session 0 and no later write edits an entry
        # citing it: action 0 is credited from the exam scores, nothing is probed,
        # and actions 1-2 touched no question
        assert not probes
        assert metrics["memsp/writer_question_delta/probe_snapshots"] == 0
        assert metrics["memsp/writer_credit/trainable_frac"] == pytest.approx(1 / 3)
        return
    assert metrics["memsp/writer_credit/trainable_frac"] == 1.0
    if writer_credit == "terminal":
        assert not probes
        assert "memsp/writer_credit/terminal_content_reward" in metrics
    else:
        # one probe pass per episode, before any update: 3 snapshots x 2 branches,
        # checkpoint question on actions 0-1, terminal question on actions 0-2 -> 10 rows
        assert probes == ["potential_probe:1:10"]
        assert events.index(probes[0]) < first_update
        assert metrics["memsp/writer_potential/probe_rows"] == 10
        assert "memsp/writer_credit/potential_mean_delta" in metrics


def test_episode_batch_cycles_horizons_and_updates_only_after_all_collection():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_episodes_per_step = 4
    trainer.multi_session_horizons = [0, 2, 4, 8]
    trainer.global_steps = 1
    trainer.inference_only = False
    trainer.role_update_order = ["writer", "qproposer", "solver"]
    trainer.rotate_role_update_order = False
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)

    events = []
    observed_horizons = []

    def collect(endpoint, timing, *, horizon, episode_batch_index):
        observed_horizons.append(horizon)
        events.append(f"collect:{episode_batch_index}")
        batch = _role_batch([{"episode": episode_batch_index}])
        return batch, {
            "memsp/multisession_actions": float(max(2, horizon)),
        }, {role: batch for role in ("writer", "qproposer", "solver")}

    trainer._collect_multisession_episode_steps = collect
    trainer._update_on_trajectories = lambda batch, role, timing: (
        events.append(f"update:{role}") or {}
    )

    extras = np.array([
        {"stream_id": f"stream-{i}", "k": i + 1, "window_id": f"w{i}"}
        for i in range(4)
    ], dtype=object)
    endpoints = DataProto(
        batch=TensorDict({}, batch_size=[4]),
        non_tensor_batch={"extra_info": extras},
    )

    solver, metrics = trainer._run_multisession_training_step(endpoints, {})

    assert solver is not None
    assert observed_horizons == [0, 2, 4, 8]
    assert metrics["memsp/episodes_realized"] == 4
    assert metrics["memsp/unique_streams_per_step"] == 4
    assert events[:4] == ["collect:0", "collect:1", "collect:2", "collect:3"]
    assert events[4:] == ["update:writer", "update:qproposer", "update:solver"]
    assert not any("/episode_" in key for key in metrics)


@pytest.mark.parametrize("merged", [False, True])
def test_cross_episode_collection_batches_writer_depths_and_preserves_memory_chains(merged):
    trainer = object.__new__(MemSPRayTrainer)
    # 2026-11-17: merged = the question pipeline and the writer chain run in two threads over one
    # generation merger; states, call shapes and memory chains must be exactly the sequential ones.
    trainer.merge_proposer_writer_generation = merged
    trainer._merge_local = __import__("threading").local()
    trainer.global_steps = 3
    trainer.data_seed = 11
    trainer.multisession_intermediate_exams = 0
    trainer.qprop_n = 2
    trainer.writer_n = 2
    trainer.live_proposer_train_updates = True
    trainer.inference_only = False
    trainer.qprop_temperature = 0.9
    trainer.writer_temperature = 0.8
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)

    def plan(endpoint, *, horizon):
        extra = endpoint.non_tensor_batch["extra_info"][0]
        n = int(extra["k"]) + 1
        sessions = [_session(i) for i in range(n)]
        return {
            "episode_id": f"ep-{extra['stream_id']}",
            "window_id": extra["window_id"],
            "stream_id": extra["stream_id"],
            "start_session_index": 0,
            "end_session_index": n - 1,
            "requested_horizon": horizon,
            "realized_horizon": n,
            "sessions": sessions,
            "session_ids": [s["session_id"] for s in sessions],
            "raw_prefix_sessions": sessions,
            "raw_prefix_session_ids": [s["session_id"] for s in sessions],
            "initial_entries": [],
        }

    trainer._plan_multisession_episode = plan
    proposer_calls = []

    def propose(episodes, timing):
        proposer_calls.append(len(episodes))
        extras, tasks = [], []
        for exam_index, episode in enumerate(episodes):
            for slot in range(trainer.qprop_n):
                extras.append({"exam": exam_index, "slot": slot})
                tasks.append({
                    "stream_id": episode["stream_id"],
                    "window_id": episode["window_id"],
                })
        return _role_batch(extras), tasks

    trainer._propose_terminal_questions = propose
    capture_calls = []

    def capture(batch, role, temperature):
        capture_calls.append((role, len(batch.batch)))
        return batch

    trainer._capture_role_log_prob = capture
    observed_dedup = []

    def gate(generated, tasks, timing, *, dedup_group_ids=None):
        observed_dedup.extend(dedup_group_ids)
        return [{
            "valid": True,
            "eligible_for_role_training": True,
            "q": f"question {i}",
            "a": f"answer {i}",
            "qtype": "single_hop",
            "selected_evidence_ids": ["s0:1"],
            "source_spans": [],
            "distance": 0,
        } for i in range(len(tasks))]

    trainer._gate_proposals = gate

    def writer_rows(episode, action_index, branch_entries):
        return [{"extra_info": {
            "multisession_episode_id": episode["episode_id"],
            "writer_action_index": action_index,
            "writer_session_id": episode["session_ids"][action_index],
            "writer_absolute_session_index": action_index,
            "mk_entries": __import__("json").dumps(entries),
        }} for entries in branch_entries]

    trainer._build_writer_action_rows = writer_rows
    trainer._prepare_solving_batch_from_data = lambda rows: _role_batch([
        row["extra_info"] for row in rows
    ])
    generation_shapes = []

    def generate(batch, timing, phase, n, temperature):
        extras = [
            dict(extra)
            for extra in batch.non_tensor_batch["extra_info"]
            for _ in range(n)
        ]
        generation_shapes.append((phase, len(batch.batch), n, len(extras)))
        return _role_batch(extras)

    trainer._generate_role_trajectories = generate

    def commit(batch, *, parallel=False):
        assert parallel is True
        records = []
        for extra in batch.non_tensor_batch["extra_info"]:
            previous = __import__("json").loads(extra["mk_entries"])
            action = int(extra["writer_action_index"])
            branch = int(extra["writer_branch_index"])
            entries = previous + [{"fact": f"a{action}b{branch}"}]
            records.append({"entries": entries})
        return records

    trainer._commit_memories = commit
    trainer._prepare_cross_episode_exams = lambda states, timing: None

    endpoints = DataProto(
        batch=TensorDict({}, batch_size=[2]),
        non_tensor_batch={"extra_info": np.array([
            {"stream_id": "short", "k": 1, "window_id": "w-short"},
            {"stream_id": "long", "k": 2, "window_id": "w-long"},
        ], dtype=object)},
    )
    states = trainer._prepare_cross_episode_collection(
        endpoints, {}, [2, 0]
    )

    assert proposer_calls == [2]
    assert observed_dedup == [0, 0, 1, 1]
    assert generation_shapes == [
        ("writer_multisession_a0", 2, 2, 4),
        ("writer_multisession_a1", 4, 1, 4),
        ("writer_multisession_a2", 2, 1, 2),
    ]
    assert capture_calls == [("qproposer", 4), ("writer", 10)]
    assert len(states[0]["records_by_action"]) == 2
    assert len(states[1]["records_by_action"]) == 3
    # Every branch's next action starts from its own sampled prior memory.
    assert states[1]["records_by_action"][2][0]["entries"] == [
        {"fact": "a0b0"}, {"fact": "a1b0"}, {"fact": "a2b0"}
    ]
    assert states[1]["records_by_action"][2][1]["entries"] == [
        {"fact": "a0b1"}, {"fact": "a1b1"}, {"fact": "a2b1"}
    ]


def test_cross_episode_exam_batch_restores_local_writer_indices_and_scores():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace = "run"
    trainer.global_steps = 2
    trainer.data_seed = 5
    trainer.inference_only = False
    trainer.sp_config = {"solver": {"temperature": 0.7}}

    def state(tag):
        records = [{"tag": f"{tag}-{i}"} for i in range(2)]
        return {
            "records_by_action": [records],
            "exam_plans": [{
                "checkpoint": 0,
                "questions": [{"q": tag, "a": tag}],
            }],
        }

    states = [state("a"), state("b")]
    sufficiency_calls = []

    def sufficiency(records, questions, timing):
        sufficiency_calls.append((len(records), len(questions)))
        trainer._last_sufficiency_answer_reward = [
            [0.1 * (i + 1)] for i in range(len(records))
        ]
        return [[1] for _ in records]

    trainer._solver_sufficiency_check = sufficiency
    trainer._assemble_solver_branches = lambda records, questions, c, **kwargs: (
        _role_batch([{
            "writer_idx": i,
            "q_idx": 0,
            "question": questions[i][0]["q"],
            "answer": questions[i][0]["a"],
        } for i in range(len(records))]),
        [],
    )
    trainer._generate_solver_trajectories = lambda batch, timing: batch
    trainer._capture_role_log_prob = lambda batch, role, temperature: batch
    trainer._precompute_solver_answer_judges = lambda batch: (
        [0.2, 0.3, 0.4, 0.5], 0
    )

    trainer._prepare_cross_episode_exams(states, {})

    assert sufficiency_calls == [(4, 4)]
    first = states[0]["exam_plans"][0]["prepared_exam"]
    second = states[1]["exam_plans"][0]["prepared_exam"]
    assert [
        int(extra["writer_idx"])
        for extra in first["solver_gen"].non_tensor_batch["extra_info"]
    ] == [0, 1]
    assert [
        int(extra["writer_idx"])
        for extra in second["solver_gen"].non_tensor_batch["extra_info"]
    ] == [0, 1]
    assert first["grounded"] == [[0.1], [0.2]]
    assert second["grounded"] == [[pytest.approx(0.3)], [0.4]]
    assert first["answer_judges"][0] == [0.2, 0.3]
    assert second["answer_judges"][0] == [0.4, 0.5]


def test_parallel_memory_commit_preserves_input_order_and_row_identity():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.memory_commit_workers = 4
    batch = _role_batch([{"window_id": f"w{i}"} for i in range(4)])

    def commit_singleton(singleton):
        extra = singleton.non_tensor_batch["extra_info"][0]
        return [{
            "window_id": extra["window_id"],
            "row": extra["_commit_row_index"],
        }]

    trainer._commit_memories_stage2 = commit_singleton
    records = trainer._commit_memories(batch, parallel=True)

    assert records == [
        {"window_id": f"w{i}", "row": i} for i in range(4)
    ]


def test_adaptive_exam_refills_until_accepted_quota():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_n = 8
    trainer.live_proposer_train_updates = False
    trainer.inference_only = False
    trainer.terminal_valid_questions_per_session = 1.0
    trainer.terminal_valid_questions_min = 1
    trainer.terminal_valid_questions_max = 1
    trainer.terminal_valid_questions_min_per_type = 0
    trainer.terminal_proposer_max_refill_rounds = 2
    trainer.terminal_proposer_refill_oversample = 2.0
    trainer.terminal_proposer_refill_max_slots = 16
    trainer.stage4_quota = {"single_hop": 1.0}
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    calls = []

    def propose(episodes, timing):
        calls.append([dict(episode) for episode in episodes])
        extras = []
        tasks = []
        for exam_index, episode in enumerate(episodes):
            count = int(episode.get("proposer_slots_override", 8))
            for slot in range(count):
                extras.append({"exam_index": exam_index, "slot": slot})
                tasks.append({
                    "exam_index": exam_index,
                    "stream_id": "stream",
                    "qtype": "single_hop",
                })
        return _role_batch(extras), tasks

    trainer._propose_terminal_questions = propose

    def gate(generated, tasks, timing, **kwargs):
        proposal_round = int(calls[-1][0].get("proposer_round", 0))
        return [{
            "valid": proposal_round > 0,
            "eligible_for_role_training": True,
            "q": f"question {proposal_round} {index}",
            "a": "answer",
            "qtype": "single_hop",
            "selected_evidence_ids": [f"s1:{index}"],
        } for index in range(len(tasks))]

    trainer._gate_proposals = gate
    exams, stats = trainer._collect_gated_terminal_exams([{
        "sessions": [{"session_id": "s1"}],
        "writer_start_session_index": 0,
    }], {})
    assert len(calls) == 2
    assert stats["proposer_rows"] == 16
    assert stats["proposer_refill_rows"] == 8
    assert exams[0]["accepted_quota_met"] is True
    assert exams[0]["accepted_count"] == 8
    assert len(exams[0]["prop_cands"]) == 16
    assert {
        candidate["proposal_round"] for candidate in exams[0]["prop_cands"]
    } == {0, 1}


def test_probes_of_all_episodes_go_out_in_one_call():
    """2026-10-12 (step time): each episode runs up to its probe request, the requests are
    answered together, and each episode then finishes; results stay in episode order."""
    trainer = object.__new__(MemSPRayTrainer)
    events = []

    def steps(endpoint, timing, *, horizon, episode_batch_index):
        events.append(f"before:{episode_batch_index}")
        if episode_batch_index == 1:          # an episode with nothing to probe
            return f"episode-{episode_batch_index}", {}, {}
        values, stats = yield {"episode": {"episode_id": f"e{episode_batch_index}"},
                               "plan": {(0, 0): [episode_batch_index]}, "prefix": "p"}
        events.append(f"after:{episode_batch_index}:{sorted(values.items())}")
        return f"episode-{episode_batch_index}", stats, {}

    def probe_many(requests, timing):
        events.append("probe:" + ",".join(r["episode"]["episode_id"] for r in requests))
        return [({(0, 0, r["plan"][(0, 0)][0]): 0.5}, {"rows": 1.0}) for r in requests]

    trainer._collect_multisession_episode_steps = steps
    trainer._probe_question_values_many = probe_many
    calls = [(("endpoint", {}), {"horizon": 4, "episode_batch_index": i}) for i in range(3)]
    outcomes = trainer._collect_multisession_episodes(calls, {})

    assert [o[0] for o in outcomes] == ["episode-0", "episode-1", "episode-2"]
    assert events == [
        "before:0", "before:1", "before:2",
        "probe:e0,e2",
        "after:0:[((0, 0, 0), 0.5)]", "after:2:[((0, 0, 2), 0.5)]",
    ]
    # one episode on its own takes the same path
    events.clear()
    assert trainer._collect_multisession_episode("endpoint", {}, horizon=4, episode_batch_index=0)[0] == "episode-0"
    assert events == ["before:0", "probe:e0", "after:0:[((0, 0, 0), 0.5)]"]


def test_one_probe_call_serves_several_episodes_and_splits_the_values():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace, trainer.global_steps, trainer.data_seed = "unit", 3, 1
    trainer.multisession_potential_probe_n = 2
    calls = []

    def assemble(records, questions, c, shuffle_seed):
        calls.append(("assemble", [r["name"] for r in records]))
        return {"records": records, "questions": questions}, None

    def generate(batch, timing, rollout_n):
        calls.append(("generate", rollout_n))
        rows, extra = [], []
        for writer_idx, questions in enumerate(batch["questions"]):
            for q_idx, _question in enumerate(questions):
                for _sample in range(rollout_n):
                    rows.append("<search>x</search><information>r</information><answer>a</answer>")
                    extra.append({"writer_idx": writer_idx, "q_idx": q_idx, "answer": "a"})
        return SimpleNamespace(batch={"responses": rows}, non_tensor_batch={"extra_info": extra})

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = lambda probe: ([1.0] * len(probe.batch["responses"]), [])
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda responses, skip_special_tokens=True: responses)
    trainer._solver_sufficiency_check = lambda records, questions, timing, **_kw: (
        None, [[1.0 for _ in qs] for qs in questions]
    )
    trainer._writer_question_score = lambda grounded, answer: grounded * answer

    def request(name, plan):
        return {
            "episode": {"episode_id": name}, "prefix": "memsp/writer_question_delta",
            "records_by_action": [[{"name": f"{name}-a{a}-b{b}"} for b in range(2)] for a in range(2)],
            "questions": [{"q": f"{name}-q{i}"} for i in range(3)], "plan": plan,
        }

    results = trainer._probe_question_values_many([
        request("e0", {(0, 1): [0, 2], (1, 0): [1]}),
        request("e1", {}),                                   # nothing to probe
        request("e2", {(1, 1): [2]}),
    ], {})

    assert [c[0] for c in calls] == ["assemble", "generate"]          # one solver call for all episodes
    assert calls[0][1] == ["e0-a0-b1", "e0-a1-b0", "e2-a1-b1"] and calls[1][1] == 2

    (v0, s0), (v1, s1), (v2, s2) = results
    assert v0 == {(0, 1, 0): 1.0, (0, 1, 2): 1.0, (1, 0, 1): 1.0} and v1 == {} and v2 == {(1, 1, 2): 1.0}
    assert s0["memsp/writer_question_delta/probe_rows"] == 6 and s2["memsp/writer_question_delta/probe_rows"] == 2
    assert s0["memsp/writer_question_delta/probe_snapshots"] == 2
    assert s1["memsp/writer_question_delta/probe_rows"] == 0
    assert "memsp/writer_question_delta/probe_score_mean" not in s1

    # 2026-10-13: never more than probe_memories_per_call snapshot memories in one call (ms20
    # step 8: ~100 memories at once starved the memory server's searches); values are unchanged
    calls.clear()
    trainer.multisession_probe_memories_per_call = 2
    bounded = trainer._probe_question_values_many([
        request("e0", {(0, 1): [0, 2], (1, 0): [1]}),
        request("e1", {}),
        request("e2", {(1, 1): [2]}),
    ], {})
    assert [c[1] for c in calls if c[0] == "assemble"] == [["e0-a0-b1", "e0-a1-b0"], ["e2-a1-b1"]]
    assert [values for values, _stats in bounded] == [v0, v1, v2]
    assert bounded[0][1]["memsp/writer_question_delta/probe_rows"] == 6
    assert bounded[2][1]["memsp/writer_question_delta/probe_rows"] == 2


# ---- 2026-10-12 (step time): one writer pass for validation and the starting-memory rebuild

def _pass_trainer(global_steps=5, last_refresh=1):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.stream_sessions = {"t1": ["a", "b", "c"], "t2": ["a"], "v1": ["a", "b"]}
    trainer._validation_stream_ids, trainer._test_stream_ids = ["v1"], []
    trainer.validation_session_cutoff = trainer.training_session_cutoff = None
    trainer.writer_temperature, trainer.validation_writer_temperature = 0.8, 0.6
    trainer.prefix_refresh_enabled, trainer.prefix_refresh_challenger_attempts = True, 1
    trainer.prefix_refresh_max_age, trainer._prefix_refresh_requested = 5, False
    trainer._prefix_refresh_step, trainer.global_steps, trainer.total_training_steps = last_refresh, global_steps, 60
    trainer._online_prefixes, trainer.prefix_budget_ratio = {"t1": {}}, 0.4
    trainer.config = SimpleNamespace(trainer={"val_only": False, "val_before_train": True})
    trainer.calls = []

    def candidates(temperature, n, stream_temperatures=None):
        streams = sorted(trainer.stream_sessions)
        trainer.calls.append((temperature, n, dict(stream_temperatures or {}), streams))
        return [(
            {sid: {"snap": sid} for sid in streams},
            Counter({f"{sid}::emitted": 2 for sid in streams}),
            [{"stream_id": sid, "step": trainer.global_steps} for sid in streams],
            {sid: {"contract_valid_rate": 1.0} for sid in streams},
        )]

    trainer._run_prefix_refresh_candidates = candidates
    trainer._run_one_prefix_refresh_candidate = lambda temperature: candidates(temperature, 1)[0]
    return trainer


def test_validation_shares_its_writer_pass_with_the_rebuild_due_next_step():
    trainer = _pass_trainer(global_steps=5, last_refresh=1)      # next step: cache age 5 -> rebuild due
    snapshots, totals, records, stats = trainer._build_validation_prefixes()
    # one pass over training and validation streams, each at its own temperature
    assert trainer.calls == [(0.8, 1, {"v1": 0.6}, ["t1", "t2", "v1"])]
    assert set(snapshots) == {"v1"} and dict(totals) == {"v1::emitted": 2}
    assert [r["stream_id"] for r in records] == ["v1"] and set(stats) == {"v1"}
    assert trainer.stream_sessions == {"t1": ["a", "b", "c"], "t2": ["a"], "v1": ["a", "b"]}
    # the rebuild at the start of the next step takes the other half instead of generating again
    (train_snapshots, train_totals, train_records, _train_stats), = trainer._take_writer_pass("training")
    assert set(train_snapshots) == {"t1", "t2"} and set(train_totals) == {"t1::emitted", "t2::emitted"}
    assert trainer._take_writer_pass("training") is None        # only once


def test_validation_runs_alone_when_no_rebuild_follows_on_the_same_weights():
    not_due = _pass_trainer(global_steps=3, last_refresh=1)
    not_due._build_validation_prefixes()
    assert not_due.calls == [(0.6, 1, {}, ["v1"])]

    reference_budget = _pass_trainer()
    reference_budget._eval_split_dir = "val_ref_budget"         # another budget: never shared
    reference_budget._build_validation_prefixes()
    assert reference_budget.calls == [(0.6, 1, {}, ["v1"])]

    last_step = _pass_trainer(global_steps=60, last_refresh=1)
    last_step._build_validation_prefixes()
    assert last_step.calls == [(0.6, 1, {}, ["v1"])]


def test_a_shared_writer_pass_is_stale_after_a_policy_update_or_at_another_budget():
    trainer = _pass_trainer()
    trainer._build_validation_prefixes()
    trainer._policy_update_count = 1                             # an update happened in between
    assert trainer._take_writer_pass("training") is None

    trainer = _pass_trainer()
    trainer._build_validation_prefixes()
    trainer.prefix_budget_ratio = 0.18
    assert trainer._take_writer_pass("training") is None


def test_start_up_rebuild_hands_validation_its_half_of_the_pass():
    trainer = _pass_trainer(global_steps=0, last_refresh=-1)
    trainer._online_prefixes = {}
    assert trainer._validation_follows_bootstrap()
    trainer._stash_writer_pass("validation", ("v-snapshots", {}, [], {}))
    assert trainer._build_validation_prefixes() == ("v-snapshots", {}, [], {})
    assert trainer.calls == []                                   # validation generated nothing itself
    resumed = _pass_trainer(global_steps=7, last_refresh=5)
    resumed._online_prefixes = {}
    assert not resumed._validation_follows_bootstrap()           # no pre-training validation on a resume


# ------------------------------------------------ adaptive exam sampling (2026-10-13)

from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    align_trainable_rows_to_world_size,
    equal_weight_group_samples,
    exam_group_is_unanimous,
)


def _exam_prompts(n_groups):
    return _role_batch([{
        "writer_idx": 0, "q_idx": q, "question": f"q{q}", "answer": "a", "qtype": "single_hop",
    } for q in range(n_groups)])


def _adaptive_trainer(judge_plan, *, world_size=4, adaptive=True, first=2, rollout_n=4):
    """A trainer whose solver generator repeats each prompt ``rollout_n`` times
    (one uid per prompt) and whose judge answers from ``judge_plan[(q_idx,
    generation call, sample)]``; every call is recorded."""
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multisession_exam_adaptive_samples = adaptive
    trainer.multisession_exam_first_samples = first
    trainer.rollout_n = rollout_n
    trainer.answer_reward_metric = "self_judge"
    trainer.answer_reward_judge_gated_f1 = False
    trainer.answer_reward_f1_blend = 0.0
    trainer.solver_search_efficiency_penalty = 0.05
    trainer.inference_only = False
    trainer.sp_config = {"solver": {"temperature": 0.7}}
    trainer.actor_rollout_wg = SimpleNamespace(world_size=world_size)
    trainer.tokenizer = SimpleNamespace(
        pad_token_id=0,
        batch_decode=lambda ids, skip_special_tokens=True: ["<answer>a</answer>"] * len(ids),
    )
    log = {"generate": [], "judge": [], "captured": []}

    def generate(batch, timing, rollout_n=None):
        n = int(rollout_n) if rollout_n is not None else int(trainer.rollout_n)
        call = len(log["generate"])
        rows, uids = [], []
        for extra in batch.non_tensor_batch["extra_info"]:
            for sample in range(n):
                rows.append({**extra, "sample": sample, "call": call})
                uids.append(f"uid-q{extra['q_idx']}-c{call}")
        log["generate"].append((len(batch.non_tensor_batch["extra_info"]), rollout_n))
        out = _role_batch(rows)
        out.non_tensor_batch["uid"] = np.array(uids, dtype=object)
        return out

    def judge(batch):
        extras = batch.non_tensor_batch["extra_info"]
        log["judge"].append(len(extras))
        return [
            judge_plan[(int(e["q_idx"]), int(e["call"]), int(e["sample"]))] for e in extras
        ], 0

    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = judge
    trainer._capture_role_log_prob = lambda batch, role, temperature: (
        log["captured"].append((role, len(batch.batch))) or batch
    )
    return trainer, log


def _reward_stub(solver_texts):
    """The attributes `_compute_memsp_rewards` reads (see test_memsp_reward_sanity)."""
    stub = SimpleNamespace(
        mu=0.0, memory_budget=512, writer_invalid_penalty=-1.0,
        writer_transaction_rejected_penalty=-1.0, writer_grounded_credit=0.0,
        writer_grounding_gated_f1=False, writer_type_balanced_reward=True,
        writer_exact_duplicate_penalty=0.0, writer_quality_penalty_cap=0.1,
        writer_bad_reference_penalty=0.0, solver_search_efficiency_penalty=0.05,
        answer_reward_metric="self_judge", answer_reward_f1_blend=0.0,
        answer_reward_judge_gated_f1=False, dense_entry_max_tokens=512,
        stage4_quota={"single_hop": 1.0}, stage=4,
        tokenizer=SimpleNamespace(
            batch_decode=lambda ids, skip_special_tokens=True: list(solver_texts)[:len(ids)],
            encode=lambda text, add_special_tokens=False: text.split(),
        ),
    )
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    return stub


def test_adaptive_exam_second_round_only_for_mixed_groups_and_groups_stay_contiguous():
    # group 0 unanimous CORRECT, group 1 unanimous PARTIAL, group 2 mixed -> second round
    plan = {
        (0, 0, 0): 1.0, (0, 0, 1): 1.0,
        (1, 0, 0): 0.5, (1, 0, 1): 0.5,
        (2, 0, 0): 1.0, (2, 0, 1): 0.0,
        (2, 1, 0): 1.0, (2, 1, 1): 1.0,          # the second round (generation call 1)
    }
    trainer, log = _adaptive_trainer(plan)
    timing = {}

    solver_gen, judges, counts = trainer._generate_exam_solver_answers(_exam_prompts(3), timing)

    assert log["generate"] == [(3, 2), (1, 2)]              # 2 first, then the rest for the mixed group only
    assert log["judge"] == [6, 2]
    extras = list(solver_gen.non_tensor_batch["extra_info"])
    assert [e["q_idx"] for e in extras] == [0, 0, 1, 1, 2, 2, 2, 2]   # sizes 2/2/4, contiguous
    assert [(e["call"], e["sample"]) for e in extras[4:]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert list(solver_gen.non_tensor_batch["uid"]) == (
        ["uid-q0-c0"] * 2 + ["uid-q1-c0"] * 2 + ["uid-q2-c0"] * 4   # one GRPO uid per group
    )
    assert judges == ([1.0, 1.0, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0], 0)
    assert counts == {"groups": 3.0, "second_round_groups": 1.0, "rows": 8.0}
    assert log["captured"] == [("solver", 8)]                # one old-log-prob pass, after both rounds
    assert timing["solver_generation"] >= 0 and timing["self_judge_scoring"] >= 0
    metrics = trainer._adaptive_exam_metrics(counts)
    assert metrics["memsp/exam/adaptive_second_round_groups"] == 1.0
    assert metrics["memsp/exam/samples_per_group_mean"] == pytest.approx(8 / 3)

    # the real reward path: a unanimous group's value is the mean of its 2 samples
    stub = _reward_stub(["<answer>a</answer>"] * 8)
    writer_batch = _role_batch([{"writer_branch_index": 0}])
    records = [{"episode_id": "e", "n_tokens": 1, "budget": 512, "entries": [], "overflow": False}]
    questions = [[{"q": f"q{q}", "a": "a", "qtype": "single_hop", "kind": "terminal"} for q in range(3)]]
    _w, _s, _m, acc = MemSPRayTrainer._compute_memsp_rewards(
        stub, writer_batch, solver_gen, records, [[1, 1, 1]], questions,
        precomputed_answer_judges=judges,
    )
    assert acc[(0, 0)] == [1.0, 1.0] and acc[(0, 1)] == [0.5, 0.5]
    assert acc[(0, 2)] == [1.0, 0.0, 1.0, 1.0]
    assert float(np.mean(acc[(0, 1)])) == 0.5                 # writer question value of the unanimous group
    # the frontier filter keeps the mixed group only, 4 rows, world-size aligned
    trainer.solver_branch_filter = "frontier"
    passing = trainer._select_solver_update_rows(solver_gen.non_tensor_batch["extra_info"], acc)
    assert passing == [4, 5, 6, 7]
    keys = [(int(e["writer_idx"]), int(e["q_idx"])) for e in extras]
    assert align_trainable_rows_to_world_size(passing, keys, 4) == [4, 5, 6, 7]
    assert metrics["memsp/exam/adaptive_groups"] == 3.0


def test_adaptive_exam_rounds_do_not_share_generation_metadata():
    from verl.utils.py_functional import union_two_dict

    # The real generator ends with ``prompts.union(output)``, which writes the
    # round's generation statistics into the prompt batch's meta_info and
    # asserts on a key that is already there with another value. select_idxs
    # shares that dictionary: ms21 m3 died in the second round of step 1 on
    # "total_vllm_time in meta_dict1 and meta_dict2 are not the same object".
    plan = {
        (0, 0, 0): 1.0, (0, 0, 1): 0.0, (0, 1, 0): 1.0, (0, 1, 1): 1.0,
        (1, 0, 0): 1.0, (1, 0, 1): 1.0,
    }
    trainer, log = _adaptive_trainer(plan)
    stub_generate = trainer._generate_solver_trajectories

    def generate(batch, timing, rollout_n=None):
        out = stub_generate(batch, timing, rollout_n=rollout_n)
        # what DataProto.union does to the prompt batch's meta_info
        union_two_dict(batch.meta_info, {"total_vllm_time": 10.0 + len(log["generate"])})
        return out

    trainer._generate_solver_trajectories = generate
    prompts = _exam_prompts(2)
    prompts.meta_info = {"global_steps": 1}

    solver_gen, _judges, counts = trainer._generate_exam_solver_answers(prompts, {})

    assert log["generate"] == [(2, 2), (1, 2)]
    assert counts["second_round_groups"] == 1.0
    assert len(solver_gen.batch) == 6
    assert prompts.meta_info == {"global_steps": 1}      # the caller's batch is left as it was


def test_adaptive_exam_missing_verdict_or_disagreement_sends_a_group_to_the_second_round():
    assert exam_group_is_unanimous([1.0, 1.0])
    assert exam_group_is_unanimous([0.0, 0.0])
    assert not exam_group_is_unanimous([1.0, 0.5])
    assert not exam_group_is_unanimous([1.0, None])
    assert not exam_group_is_unanimous([])
    plan = {(0, 0, 0): 1.0, (0, 0, 1): None, (0, 1, 0): 0.0, (0, 1, 1): 1.0,
            (1, 0, 0): 0.0, (1, 0, 1): 0.0}
    trainer, log = _adaptive_trainer(plan)
    solver_gen, judges, counts = trainer._generate_exam_solver_answers(_exam_prompts(2), {})
    assert log["generate"] == [(2, 2), (1, 2)]
    assert [e["q_idx"] for e in solver_gen.non_tensor_batch["extra_info"]] == [0, 0, 0, 0, 1, 1]
    assert judges == ([1.0, None, 0.0, 1.0, 0.0, 0.0], 0)
    assert counts["second_round_groups"] == 1.0


def test_adaptive_exam_skips_the_second_round_when_every_group_is_unanimous():
    plan = {(0, 0, 0): 1.0, (0, 0, 1): 1.0, (1, 0, 0): 0.0, (1, 0, 1): 0.0}
    trainer, log = _adaptive_trainer(plan, world_size=3)
    solver_gen, judges, counts = trainer._generate_exam_solver_answers(_exam_prompts(2), {})
    assert log["generate"] == [(2, 2)] and log["judge"] == [4]
    assert len(solver_gen.batch) == 4 and judges == ([1.0, 1.0, 0.0, 0.0], 0)
    assert counts == {"groups": 2.0, "second_round_groups": 0.0, "rows": 4.0}
    # the old-log-prob pass is padded to a world-size multiple and unpadded again
    assert log["captured"] == [("solver", 6)]
    assert [e["q_idx"] for e in solver_gen.non_tensor_batch["extra_info"]] == [0, 0, 1, 1]


def test_adaptive_exam_off_is_one_round_of_rollout_n_with_the_caller_judging():
    trainer, log = _adaptive_trainer({}, adaptive=False)
    solver_gen, judges, counts = trainer._generate_exam_solver_answers(_exam_prompts(3), {})
    assert log["generate"] == [(3, None)] and log["judge"] == []       # the configured n, judged later
    assert len(solver_gen.batch) == 12 and judges is None and counts == {}
    assert log["captured"] == [("solver", 12)]
    assert trainer._adaptive_exam_metrics(counts) == {}
    # a non-judge answer metric also keeps the single round
    trainer, log = _adaptive_trainer({}, adaptive=True)
    trainer.answer_reward_metric = "token_f1"
    assert trainer._generate_exam_solver_answers(_exam_prompts(1), {})[1:] == (None, {})
    assert log["generate"] == [(1, None)]
    # first >= rollout_n: nothing left for a second round
    trainer, log = _adaptive_trainer({}, adaptive=True, first=4, rollout_n=4)
    assert trainer._generate_exam_solver_answers(_exam_prompts(1), {})[2] == {}
    assert log["generate"] == [(1, None)]


def test_adaptive_exam_decision_score_is_the_frontier_filter_s_quantity():
    trainer, _log = _adaptive_trainer({})
    texts = [
        "<answer>Paris</answer>",                                              # verdict as is
        "<search></search><answer>Paris</answer>",                             # invalid search protocol -> 0
        "no answer tag",                                                       # no verdict -> None
        "<search>q</search><information>no new results</information><answer>Paris</answer>",  # wasted search
    ]
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda ids, skip_special_tokens=True: texts)
    batch = _role_batch([{"answer": "Paris"}] * 4)
    scores = trainer._exam_group_decision_scores(batch, [1.0, 1.0, None, 1.0])
    assert scores == [1.0, 0.0, None, pytest.approx(0.95)]
    trainer.answer_reward_judge_gated_f1 = True                                # the verdict alone
    assert trainer._exam_group_decision_scores(batch, [1.0, 1.0, None, 1.0]) == [1.0, 0.0, None, 1.0]


def test_variable_group_helpers_are_the_identity_for_fixed_groups():
    # equal-weight flattening: identity for equal sizes, repeats the smaller groups otherwise
    assert equal_weight_group_samples([[1.0, 0.0], [0.5, 0.5]]) == [1.0, 0.0, 0.5, 0.5]
    assert equal_weight_group_samples([[1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]) == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert equal_weight_group_samples([[], [0.0]]) == [0.0]
    assert equal_weight_group_samples([]) == []
    # world-size alignment drops whole trailing groups
    keys = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    assert align_trainable_rows_to_world_size(list(range(10)), keys, 4) == list(range(8))
    assert align_trainable_rows_to_world_size(list(range(8)), keys, 4) == list(range(8))
    assert align_trainable_rows_to_world_size(list(range(8)), keys, 8) == list(range(8))
    assert align_trainable_rows_to_world_size([4, 5, 6, 7, 8, 9], keys, 4) == [4, 5, 6, 7]
    assert align_trainable_rows_to_world_size([8, 9], keys, 4) == []
    assert align_trainable_rows_to_world_size([], keys, 4) == []


def test_prefix_refresh_is_timed_in_the_step_and_in_validation():
    import inspect
    import time

    fit = inspect.getsource(MemSPRayTrainer.fit)
    assert fit.count('marked_timer("prefix_refresh", ') == 2             # start-up rebuild + in-step rebuild
    assert "_drain_prefix_build_timing()" in fit
    validate = inspect.getsource(MemSPRayTrainer._validate_memsp)
    assert "self._build_validation_prefixes_timed()" in validate
    trainer = object.__new__(MemSPRayTrainer)
    trainer._build_validation_prefixes = lambda: time.sleep(0.01) or ("snap", {}, [], {})
    assert trainer._build_validation_prefixes_timed() == ("snap", {}, [], {})
    trainer._build_validation_prefixes_timed()
    drained = trainer._drain_prefix_build_timing()
    assert drained["prefix_refresh"] >= 0.02
    assert trainer._drain_prefix_build_timing() == {}                   # drained once per step


def test_train_monitor_runs_on_its_own_cadence_with_step_zero_included():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.validation_train_monitor_every = 10
    due = []
    for step in (0, 5, 10, 15, 20):
        trainer.global_steps = step
        due.append(trainer._train_monitor_due())
    assert due == [True, False, True, False, True]
    trainer.validation_train_monitor_every = 0
    trainer.global_steps = 10
    assert not trainer._train_monitor_due()                              # 0 = off
    import inspect
    fit = inspect.getsource(MemSPRayTrainer.fit)
    # pre-train and in-step (2026-10-15: through _validation_round, merged or separate passes)
    assert fit.count("train_monitor=self._train_monitor_due(),") == 2
