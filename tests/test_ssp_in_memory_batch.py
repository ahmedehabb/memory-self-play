from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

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
