from types import SimpleNamespace

from omegaconf import OmegaConf

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


class _ActorCheckpointStub:
    def save_checkpoint(self, *args, **kwargs):
        return None

    def load_checkpoint(self, *args, **kwargs):
        return None


class _DataloaderCheckpointStub:
    def __init__(self):
        self.loaded = None

    def state_dict(self):
        return {"cursor": 7}

    def load_state_dict(self, state):
        self.loaded = state


def _checkpoint_trainer(path, *, resume_mode):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps = 3
    trainer.config = OmegaConf.create({
        "trainer": {
            "default_local_dir": str(path),
            "default_hdfs_dir": None,
            "remove_previous_ckpt_in_save": False,
            "max_actor_ckpt_to_keep": None,
            "max_critic_ckpt_to_keep": None,
            "resume_mode": resume_mode,
            "resume_from_path": None,
            "del_local_ckpt_after_load": False,
        }
    })
    trainer.actor_rollout_wg = _ActorCheckpointStub()
    trainer.use_critic = False
    trainer.train_dataloader = _DataloaderCheckpointStub()
    trainer._factory = SimpleNamespace(dedup_buffers={})
    trainer.qprop_dedup_buffer = 64
    return trainer


def test_gate_d_novelty_history_survives_checkpoint_resume(tmp_path):
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original.factory.dedup_buffers = {
        "stream-a": [{"what", "is", "new"}, {"where", "did", "it", "happen"}],
    }
    original._save_checkpoint()

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed.factory.dedup_buffers = {}
    resumed._load_checkpoint()

    assert resumed.global_steps == 3
    assert resumed.train_dataloader.loaded == {"cursor": 7}
    assert resumed.factory.dedup_buffers == original.factory.dedup_buffers
