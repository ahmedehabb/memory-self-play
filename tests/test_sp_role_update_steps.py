"""2026-10-23: one optimizer step per role must stay one step under Ulysses SP (ledger 199).

verl's update_actor all-gathers the SP group's rows (FSDPUlyssesShardingManager.preprocess_data) before
update_policy splits them into mini-batches. The role mini-batch was sized from the pre-gather len(data),
so SP=2 split every role update into 2 optimizer steps; GSPO clipped ~90% of the second (off-policy) one.
"""
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
fsdp_worker = pytest.importorskip("quarl.worker.fsdp_worker")
from verl import DataProto  # noqa: E402
from verl.workers.fsdp_workers import ActorRolloutRefWorker  # noqa: E402


def _optimizer_steps(monkeypatch, sp_size, local_rows=8, role_steps=1):
    seen = {}

    def fake_parent_update(self, data):
        gathered = len(data) * sp_size  # what preprocess_data hands update_policy
        steps = math.ceil(gathered / self.actor.config.ppo_mini_batch_size)
        seen["steps"] = steps
        return SimpleNamespace(meta_info={"metrics": {"actor/grad_norm": [1.0] * steps}})

    monkeypatch.setattr(ActorRolloutRefWorker, "update_actor", fake_parent_update)
    monkeypatch.setattr(fsdp_worker, "log_gpu_memory_usage", lambda *a, **k: None)
    worker = object.__new__(fsdp_worker.QuarkActorRolloutRefWorker)
    worker.actor = SimpleNamespace(
        config=SimpleNamespace(ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=1),
        _optimizer_step=lambda: None,
    )
    worker.ulysses_sequence_parallel_size = sp_size
    data = DataProto.from_dict(
        tensors={"x": torch.arange(local_rows).unsqueeze(-1)},
        meta_info={"full_role_batch_update": True, "role_optimizer_steps": role_steps,
                   "memsp_role": "solver", "global_steps": 3},
    )
    fsdp_worker.QuarkActorRolloutRefWorker.update_actor(worker, data)
    assert worker.actor.config.ppo_mini_batch_size == 4  # configured value restored
    return seen["steps"]


@pytest.mark.parametrize("sp_size", [1, 2, 4])
def test_one_role_step_stays_one_step_under_sp(monkeypatch, sp_size):
    assert _optimizer_steps(monkeypatch, sp_size) == 1


@pytest.mark.parametrize("sp_size", [1, 2])
def test_role_optimizer_steps_is_independent_of_sp(monkeypatch, sp_size):
    assert _optimizer_steps(monkeypatch, sp_size, role_steps=4) == 4
