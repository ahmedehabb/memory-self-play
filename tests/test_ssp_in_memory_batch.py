from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl import DataProto

from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer


class _Tokenizer:
    pad_token_id = 0

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=False,
    ):
        text = "|".join(message["content"] for message in messages)
        if add_generation_prompt:
            text += "|"
        if tokenize:
            return [ord(character) % 200 + 1 for character in text]
        return text

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        input_ids = torch.tensor(
            [[ord(character) % 200 + 1 for character in text]], dtype=torch.long
        )
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    def encode(self, text, add_special_tokens=False):
        return [ord(character) % 200 + 1 for character in text]


def test_dynamic_solving_batch_is_built_in_memory(monkeypatch):
    """Per-step role batches must not create persistent HF cache entries."""
    import datasets

    def fail_if_disk_loader_is_used(*args, **kwargs):
        raise AssertionError("one-use solving batches must not call load_dataset")

    monkeypatch.setattr(datasets, "load_dataset", fail_if_disk_loader_is_used)
    trainer = SimpleNamespace(
        config=OmegaConf.create(
            {
                "data": {
                    "prompt_key": "prompt",
                    "max_prompt_length": 64,
                    "truncation": "right",
                    "filter_overlong_prompts": False,
                    "need_tools_kwargs": False,
                },
            }
        ),
        tokenizer=_Tokenizer(),
        processor=None,
    )
    rows = [
        {
            "prompt": [{"role": "user", "content": question}],
            "ability": "memory-maintenance",
            "reward_model": {
                "style": "rule",
                "ground_truth": {"target": [answer]},
            },
            "extra_info": {"index": index},
        }
        for index, (question, answer) in enumerate(
            [("question one", "answer one"), ("question two", "answer two")]
        )
    ]

    batch = SSPRayPPOTrainer._prepare_solving_batch_from_data(trainer, rows)

    assert len(batch) == 2
    assert batch.batch["input_ids"].dtype == torch.long
    assert list(batch.non_tensor_batch["ability"]) == [
        "memory-maintenance",
        "memory-maintenance",
    ]


@pytest.mark.parametrize("async_mode", [False, True])
def test_solver_generation_pads_odd_inference_batch_only_for_dispatch(tmp_path, async_mode):
    """Verifier n=1 batches need not be divisible by rollout DP/world size.

    The dispatch receives an aligned copy, while the returned batch must contain
    exactly the seven real trajectories so padding cannot affect gate scores or
    optimizer data.
    """
    n_rows = 7
    solver_batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.ones((n_rows, 2), dtype=torch.long),
            "attention_mask": torch.ones((n_rows, 2), dtype=torch.long),
            "position_ids": torch.arange(2).repeat(n_rows, 1),
        },
        non_tensors={
            "raw_prompt_ids": np.array([[1, 2]] * n_rows, dtype=object),
            "extra_info": np.array(
                [{"row": index} for index in range(n_rows)], dtype=object
            ),
        },
    )

    class _RolloutWorkerGroup:
        world_size = 4

        def __init__(self):
            self.received = None

        def generate_sequences(self, batch):
            self.received = len(batch)
            size = len(batch)
            return DataProto.from_dict(
                tensors={
                    "prompts": torch.ones((size, 2), dtype=torch.long),
                    "responses": torch.ones((size, 1), dtype=torch.long),
                    "input_ids": torch.ones((size, 3), dtype=torch.long),
                    "attention_mask": torch.ones((size, 3), dtype=torch.long),
                    "position_ids": torch.arange(3).repeat(size, 1),
                },
                meta_info={"timing": {"dispatch": 1.0}},
            )

    worker_group = _RolloutWorkerGroup()
    trainer = SimpleNamespace(
        global_steps=1,
        sp_config={"solver": {"do_sample": False, "temperature": 0.0}},
        config=OmegaConf.create({
            "actor_rollout_ref": {"rollout": {"n": 4, "agent": {"num_workers": 4}}},
            "trainer": {"default_local_dir": str(tmp_path / "checkpoints")},
        }),
        rollout_n=4,
        async_rollout_mode=async_mode,
        actor_rollout_wg=worker_group,
        async_rollout_manager=worker_group,
    )
    timing = {}

    result = SSPRayPPOTrainer._generate_solver_trajectories(
        trainer,
        solver_batch,
        timing,
        rollout_n=1,
        do_sample=False,
        temperature=0.0,
    )

    assert worker_group.received == 8
    assert len(result) == 7
    assert [extra["row"] for extra in result.non_tensor_batch["extra_info"]] == list(
        range(7)
    )
    assert timing == {"dispatch": 1.0}
    events = [json.loads(line) for line in (tmp_path / "phase_progress.jsonl").read_text().splitlines()]
    assert [event["status"] for event in events] == ["start", "end"]
    assert all(event["operation"] == "generation" and event["role"] == "solver"
               and event["rows"] == 7 for event in events)
