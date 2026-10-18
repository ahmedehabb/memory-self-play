"""Memory-value writer critic: state construction, targets, data, wiring.

The advantage itself is tested in test_memory_value_critic.py.
"""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp.writer_critic import (
    WriterCriticReplay,
    build_value_response,
    explained_variance,
    gather_question_values,
    tensorize_value_rows,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
from quarl.trainer.ppo.ssp_ray_trainer import scale_advantages_by_batch_std


def test_value_rows_tensorize_with_question_positions():
    response, positions = build_value_response([[5, 6], [7]], marker_id=9)
    assert response == [5, 6, 9, 7, 9]
    assert positions == [2, 4]
    specs = [
        {"prompt_ids": [1, 2, 3], "response_ids": response,
         "value_positions": positions, "targets": [0.8, 0.1]},
        {"prompt_ids": [4], "response_ids": [5, 9], "value_positions": [1],
         "targets": [0.5]},
    ]
    t = tensorize_value_rows(specs, pad_token_id=0)
    assert t["input_ids"].shape == (2, 3 + 5)
    assert t["prompts"][1].tolist() == [0, 0, 4]
    assert t["attention_mask"][1].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    assert t["response_mask"][0].tolist() == [0, 0, 1, 0, 1]
    assert t["returns"][0, 2].item() == pytest.approx(0.8)
    assert t["returns"][0, 4].item() == pytest.approx(0.1)
    assert t["position_ids"][1].tolist() == [0, 0, 0, 1, 2, 2, 2, 2]
    values = torch.arange(10, dtype=torch.float32).reshape(2, 5)
    assert gather_question_values(values, specs) == [[2.0, 4.0], [6.0]]


def test_replay_keeps_recent_rows_only():
    replay = WriterCriticReplay(max_age_steps=2, seed=0)
    replay.add(1, [{"row_id": "s1"}])
    replay.add(2, [{"row_id": "s2"}])
    assert {r["row_id"] for r in replay.sample(3, 10)} == {"s1", "s2"}
    replay.add(4, [{"row_id": "s4"}])
    # step 1 is older than 2 steps at step 4; rows of the current step are
    # never replayed into their own update.
    assert {r["row_id"] for r in replay.sample(4, 10)} == {"s2"}


def test_explained_variance():
    assert explained_variance([0, 1, 0, 1], [0, 1, 0, 1]) == pytest.approx(1.0)
    assert explained_variance([0, 1, 0, 1], [0.5] * 4) == pytest.approx(0.0)


def _session(index):
    return {
        "session_id": f"s{index}",
        "timestamp": f"day {index}",
        "turns": [{"speaker": "A", "text": f"fact {index}"}],
    }


def _writer_batch(extras):
    return DataProto(
        batch=TensorDict({}, batch_size=[len(extras)]),
        non_tensor_batch={"extra_info": np.asarray(extras, dtype=object)},
    )


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[3 + (ord(c) % 200) for c in text] for text in texts]}

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 200) for c in text]


def _critic_trainer():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = _CharTokenizer()
    trainer.global_steps = 7
    trainer.writer_critic_include_session = True
    trainer.writer_critic_include_answers = True
    trainer.writer_critic_max_prompt_length = 100000
    trainer.writer_critic_max_response_length = 100000
    return trainer


def _episode_and_questions():
    episode = {
        "episode_id": "ep", "stream_id": "conv",
        "start_session_index": 0, "end_session_index": 1,
        "sessions": [_session(0), _session(1)],
    }
    questions = [
        {"q": "What happened first?", "a": "fact 0", "qtype": "single_hop",
         "first_evidence_session_index": 0, "evaluation_session_index": 1,
         "terminal_session_index": 1},
        {"q": "What happened second?", "a": "fact 1", "qtype": "temporal",
         "first_evidence_session_index": 1, "evaluation_session_index": 1,
         "terminal_session_index": 1},
    ]
    writer_batches = [
        _writer_batch([{"mk_entries": "[]"}, {"mk_entries": "[]"}]),
        _writer_batch([
            {"mk_entries": json.dumps([{"id": "m0", "fact": "branch zero"}])},
            {"mk_entries": json.dumps([{"id": "m1", "fact": "branch one"}])},
        ]),
    ]
    return episode, questions, writer_batches


def test_critic_records_are_pre_action_with_per_question_targets():
    trainer = _critic_trainer()
    episode, questions, writer_batches = _episode_and_questions()
    scores = [[0.8, 0.6], [0.3, 0.1]]  # [branch][question]
    trainable = [[True, True], [True, True]]
    components = [
        [{"reason": "question_delta_credit", "final_reward": 0.79, "size_penalty": 0.01}] * 2,
        [{"reason": "invalid_contract_override", "final_reward": -1.0, "contract_valid": False}] * 2,
    ]
    touched = {(0, 0): {0: (0.8, True)}, (1, 1): {1: (0.1, True)}}  # question_delta terms_out
    records = trainer._writer_critic_records(
        episode, writer_batches, questions, scores, trainable, components,
        dense_terms=touched,
    )
    assert [r["row_id"] for r in records] == [
        "ep::writer_critic::a0::b0", "ep::writer_critic::a0::b1",
        "ep::writer_critic::a1::b0", "ep::writer_critic::a1::b1",
    ]
    assert records[0]["next_row_id"] == "ep::writer_critic::a1::b0"
    assert records[2]["next_row_id"] == ""
    # Every write values EVERY exam question, also those about later sessions.
    assert [q["question_index"] for q in records[0]["questions"]] == [0, 1]
    # Targets: the branch's score minus the branches' mean (difficulty cancels).
    assert [q["target"] for q in records[3]["questions"]] == pytest.approx([-0.25, -0.25])
    assert [q["target"] for q in records[0]["questions"]] == pytest.approx([0.25, 0.25])
    assert [q["touched"] for q in records[0]["questions"]] == [True, False]
    assert [q["touched"] for q in records[3]["questions"]] == [False, True]
    assert [q["touched"] for q in records[1]["questions"]] == [False, False]
    assert [q["weight"] for q in records[0]["questions"]] == [1.0, 1.0]
    assert records[2]["pre_memory"] == [{"id": "m0", "fact": "branch zero"}]
    assert records[2]["local"]["reason"] == "invalid_contract_override"
    assert records[2]["local"]["invalid"] and not records[0]["local"]["invalid"]
    assert [r["last_write"] for r in records] == [False, False, True, True]

    specs, skipped = trainer._writer_critic_specs(records)
    assert skipped == 0
    prompt = "".join(chr(i - 3) for i in specs[2]["prompt_ids"])
    value_region = "".join(chr(i - 3) for i in specs[2]["response_ids"])
    assert "MEMORY BEFORE WRITE" in prompt and "branch zero" in prompt
    assert "fact 1" in prompt  # the session the write is about to process
    assert "What happened" not in prompt  # questions live in the value region
    assert "What happened first?" in value_region
    assert "Reference answer: fact 1" in value_region
    assert len(specs[2]["value_positions"]) == 2
    assert specs[2]["targets"] == pytest.approx([0.25, 0.25])
    assert [q["touched"] for q in specs[0]["questions"]] == [True, False]

    trainer.writer_critic_include_answers = False
    trainer.writer_critic_include_session = False
    specs, _ = trainer._writer_critic_specs(records)
    prompt = "".join(chr(i - 3) for i in specs[2]["prompt_ids"])
    value_region = "".join(chr(i - 3) for i in specs[2]["response_ids"])
    assert "Reference answer" not in value_region
    assert "SESSION TO WRITE" not in prompt

    trainer.writer_critic_max_prompt_length = 10
    with pytest.raises(ValueError, match="prompt"):
        trainer._writer_critic_specs(records)
    specs, skipped = trainer._writer_critic_specs(records, skip_overlong=True)
    assert specs == [] and skipped == 4


def _update_trainer(warmup_steps=0):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({
        "trainer": {"balance_batch": False, "critic_warmup": 0},
        "actor_rollout_ref": {
            "actor": {"loss_agg_mode": "token-mean"},
            "rollout": {"multi_turn": {"enable": True}},
        },
        "algorithm": {"use_kl_in_reward": False},
    })
    trainer.tokenizer = _CharTokenizer()
    trainer.global_steps = 5
    trainer.use_critic = True
    trainer.use_reference_policy = False
    trainer.writer_actor_critic_enabled = True
    trainer.writer_critic_warmup_steps = warmup_steps
    trainer.writer_critic_shadow = False
    trainer.writer_critic_weight = 1.0
    trainer.writer_adv_norm = "batch_std"
    trainer.writer_invalid_penalty = -1.0
    trainer.multisession_credit_group_by_checkpoint = False
    trainer.writer_critic_replay_ratio = 1.0
    trainer.writer_critic_replay_max_rows = 8
    trainer._writer_critic_replay = WriterCriticReplay(4, seed=0)
    trainer.equal_role_optimizer_steps = False
    trainer.role_optimizer_steps = 1
    trainer.role_optimizer_steps_by_role = {"writer": 1}
    trainer.gradient_alignment_probe = False
    trainer.gradient_alignment_samples = 8
    trainer._dump_writer_critic_rows = lambda *args: None
    return trainer


def _spec(row_id, next_row_id, targets, local=None, action_index=0):
    response, positions = build_value_response([[5]] * len(targets), marker_id=9)
    return {
        "row_id": row_id, "next_row_id": next_row_id,
        "prompt_ids": [1, 2, 3], "response_ids": response,
        "value_positions": positions, "targets": list(targets),
        "questions": [
            {"key": str(i), "qtype": "single_hop", "evaluation_session_index": 1,
             "target": t}
            for i, t in enumerate(targets)
        ],
        "local": local or {"reason": "terminal_causal_return", "final_reward": 0.0,
                           "size_penalty": 0.0},
        "stream_id": "conv",
        "record": {"action_index": action_index, "questions": []},
    }


def _actor_batch(row_ids):
    n = len(row_ids)
    prompts = torch.ones((n, 3), dtype=torch.long)
    responses = torch.ones((n, 2), dtype=torch.long)
    input_ids = torch.cat([prompts, responses], dim=-1)
    return DataProto(
        batch=TensorDict({
            "prompts": prompts, "responses": responses, "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "position_ids": torch.arange(5).repeat(n, 1),
            "response_mask": torch.ones_like(responses),
            "token_level_scores": torch.zeros((n, 2)),
            "old_log_probs": torch.zeros((n, 2)),
            "entropys": torch.zeros((n, 2)),
        }, batch_size=[n]),
        non_tensor_batch={
            "critic_row_id": np.asarray(row_ids, dtype=object),
            "extra_info": np.asarray([{} for _ in row_ids], dtype=object),
        },
    )


@pytest.mark.parametrize("warmup_steps", [0, 9])
def test_writer_update_fits_the_critic_on_fresh_and_replayed_rows(warmup_steps):
    trainer = _update_trainer(warmup_steps)
    trainer._writer_critic_replay.add(4, [_spec("old", "", [0.5])])
    credit = lambda r: {"reason": "question_delta_credit", "final_reward": r}  # noqa: E731
    specs = [_spec("r0", "", [0.9, 0.7], local=credit(0.9)), _spec("r1", "", [0.1], local=credit(0.1))]
    captured = {}

    class Critic:
        world_size = 1

        def compute_values(self, batch):
            captured["value_rows"] = batch.non_tensor_batch["critic_row_id"].tolist()
            values = torch.zeros(batch.batch["responses"].shape)
            values[0, 1], values[0, 3] = 0.4, 0.2   # r0 question values
            values[1, 1] = 0.3                      # r1
            values[2, 1] = 0.5                      # replayed row
            return DataProto.from_dict(tensors={"values": values * batch.batch["response_mask"]})

        def update_critic(self, batch):
            captured["update_rows"] = batch.non_tensor_batch["critic_row_id"].tolist()
            captured["returns"] = batch.batch["returns"].clone()
            return DataProto(batch=None, meta_info={"metrics": {"critic/vf_loss": [0.1]}})

    class Actor:
        def update_actor(self, batch):
            captured["advantages"] = batch.batch["advantages"].clone()
            return DataProto(batch=None, meta_info={"metrics": {"actor/pg_loss": [0.1]}})

    trainer.critic_wg = Critic()
    trainer.actor_rollout_wg = Actor()
    metrics = trainer._update_on_trajectories(
        _actor_batch(["r1", "r0"]), "writer", {}, critic_batch=specs
    )
    # Fresh rows plus one replayed row; the replayed row trains the critic
    # but never produces an actor advantage.
    assert captured["update_rows"] == ["r0", "r1", "old"]
    assert captured["returns"][0, 1].item() == pytest.approx(0.9)
    assert captured["returns"][0, 3].item() == pytest.approx(0.7)
    assert metrics["critic/replay_rows"] == 1.0
    # no next row and no exam memory: the untouched values are skipped (counted)
    assert metrics["critic/missing_after_values_per_row"] == pytest.approx(1.5)
    if warmup_steps:
        assert "advantages" not in captured
        return
    raw = torch.tensor([0.1 - 0.5, 0.9 - 0.5])  # measured credit centred at the position, actor order r1, r0
    expected = raw / raw.std(unbiased=False)
    assert torch.allclose(captured["advantages"][:, 0], expected, atol=1e-6)
    assert torch.allclose(captured["advantages"][:, 1], expected, atol=1e-6)


def test_batch_std_scaling_does_not_amplify_near_ties():
    advantages = torch.tensor([[0.01, 0.01], [-0.01, -0.01], [1.0, 1.0], [-1.0, -1.0]])
    mask = torch.ones_like(advantages)
    scaled, std = scale_advantages_by_batch_std(advantages, mask)
    assert std == pytest.approx(float(torch.tensor([0.01, -0.01, 1.0, -1.0]).std(unbiased=False)))
    # A near-tied pair stays small relative to a decisive one.
    assert abs(scaled[0, 0]) < 0.02 * abs(scaled[2, 0])


def test_init_validates_writer_adv_estimator_without_unset_attribute():
    """Every self.writer_adv_estimator read in __init__ follows its assignment."""
    import inspect
    import re

    source = inspect.getsource(MemSPRayTrainer.__init__)
    first_assign = source.index("self.writer_adv_estimator = ")
    for match in re.finditer(r"self\.writer_adv_estimator\b(?!\s*=[^=])", source):
        assert match.start() > first_assign, source[max(0, match.start() - 200):match.start() + 60]


def test_critic_specs_carry_the_evidence_the_credit_grouping_reads():
    # 2026-10-06: specs dropped evidence_ids/q, so evidence grouping put every
    # question of a row into one group (the critic path averaged paraphrases
    # of one fact as separate questions).
    from quarl.memsp import writer_critic

    trainer = _critic_trainer()
    episode, questions, writer_batches = _episode_and_questions()
    questions = [dict(q, evidence_ids=["s1:2"]) for q in questions]  # one fact, asked twice
    scores = [[0.8, 0.6], [0.3, 0.1]]
    trainable = [[True, True], [True, True]]
    components = [[{"reason": "terminal_causal_return", "final_reward": 0.7,
                    "size_penalty": 0.0}] * 2] * 2
    records = trainer._writer_critic_records(
        episode, writer_batches, questions, scores, trainable, components
    )
    specs, _ = trainer._writer_critic_specs(records)
    spec_questions = specs[2]["questions"]
    assert [q["evidence_ids"] for q in spec_questions] == [["s1:2"], ["s1:2"]]
    assert [q["q"] for q in spec_questions] == ["What happened first?", "What happened second?"]
    old = writer_critic.CREDIT_GROUPING
    try:
        writer_critic.CREDIT_GROUPING = "evidence"
        keys = {writer_critic.credit_group_key(q, by_checkpoint=False) for q in spec_questions}
        assert keys == {("evidence", "s1:2")}
        distinct = [dict(q, evidence_ids=[f"s1:{i}"]) for i, q in enumerate(spec_questions)]
        assert len({writer_critic.credit_group_key(q, by_checkpoint=False) for q in distinct}) == 2
    finally:
        writer_critic.CREDIT_GROUPING = old


def test_question_affected_by_write_sees_storage_edits_and_deletes():
    from quarl.memsp.writer_critic import question_affected_by_write

    q = {"evidence_ids": ["s3:2"]}
    assert question_affected_by_write(q, session_span_ids={"s3:1", "s3:2"}, pre_memory=[], post_memory=[])
    assert not question_affected_by_write(q, session_span_ids={"s4:1"}, pre_memory=[], post_memory=None)
    citing = [{"id": "m1", "fact": "old", "source_span_ids": ["s3:2"]}]
    updated = [{"id": "m1", "fact": "new", "source_span_ids": ["s3:2"], "history": [{"source_span_ids": ["s3:2"]}]}]
    assert question_affected_by_write(q, session_span_ids={"s4:1"}, pre_memory=citing, post_memory=updated)
    assert question_affected_by_write(q, session_span_ids={"s4:1"}, pre_memory=citing, post_memory=[])  # deleted
    assert not question_affected_by_write(q, session_span_ids={"s4:1"}, pre_memory=citing, post_memory=citing)

