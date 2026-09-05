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


def test_reservoir_and_prefix_state_survive_checkpoint_resume_version_3(tmp_path):
    """2026-09-04, version 2->3: online_prefix_coverage, prefix_refresh_step,
    and prefix_refresh_requested were still never persisted after the
    version-2 fix added the reservoir and online_prefixes themselves --
    a resumed trainer's first post-resume refresh had no incumbent coverage
    to compare a challenger against. Also verifies the integer session-
    index keys inside online_prefixes[sid] round-trip back to real ints,
    not JSON-stringified ones (_latest_snapshot_entries's own
    `snapshot[max(snapshot)]` needs a numeric max: max(["9","10"])=="9" as
    strings, wrong for any stream with >=10 sessions)."""
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._proposer_reservoir = {
        "stream-a": [{"q": "what?", "a": "this", "qtype": "single_hop",
                      "evidence_ids": ["s1:1"], "support_count": 2}],
    }
    original._online_prefixes = {
        "stream-a": {0: [{"text": "early fact"}], 9: [{"text": "mid"}],
                     10: [{"text": "latest fact"}]},
    }
    original._online_prefix_coverage = {"stream-a": 0.83}
    original._prefix_refresh_step = 5
    original._prefix_refresh_requested = True
    original._save_checkpoint()

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()

    assert resumed._proposer_reservoir == original._proposer_reservoir
    assert resumed._online_prefixes == {
        "stream-a": {0: [{"text": "early fact"}], 9: [{"text": "mid"}],
                     10: [{"text": "latest fact"}]},
    }
    # the whole point: max() over the restored keys must be numeric 10,
    # not the lexicographic string max "9"
    assert max(resumed._online_prefixes["stream-a"]) == 10
    assert resumed._online_prefix_coverage == {"stream-a": 0.83}
    assert resumed._prefix_refresh_step == 5
    assert resumed._prefix_refresh_requested is True
