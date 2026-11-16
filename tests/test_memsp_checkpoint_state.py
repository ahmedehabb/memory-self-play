import json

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
    return trainer


def test_checkpoint_save_no_longer_writes_gate_d_dedup_buffers(tmp_path):
    # 2026-09-15: cross-step Gate D (and the dedup_buffers state it needed
    # across resumes) was removed entirely per explicit user direction --
    # same-step semantic dedup keeps no cross-step state to persist.
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._save_checkpoint()
    with open(original._memsp_checkpoint_state_path(), encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["version"] == 7
    assert "gate_d_dedup_buffers" not in payload
    assert "proposer_reservoir" not in payload


def test_frozen_judge_anchor_survives_resume_with_context_keys(tmp_path):
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    items = [("question", "gold", "prediction"),
             ("question", "gold", "prediction", "cited evidence")]
    original._collect_judge_anchor(items, [0.0, 1.0])
    original._save_checkpoint()
    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()
    assert resumed._judge_anchor == original._judge_anchor
    resumed.global_steps += 1
    resumed._collect_judge_anchor([("new", "gold", "answer")], [1.0])
    assert resumed._judge_anchor == original._judge_anchor


def test_older_checkpoint_without_judge_anchor_still_loads(tmp_path):
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._save_checkpoint()
    path = original._memsp_checkpoint_state_path()
    with open(path) as handle:
        payload = json.load(handle)
    payload.pop("judge_anchor")
    with open(path, "w") as handle:
        json.dump(payload, handle)
    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()
    assert getattr(resumed, "_judge_anchor", None) is None


def test_explicit_parent_resume_restores_auxiliary_state_into_new_run(tmp_path):
    parent = _checkpoint_trainer(tmp_path / "parent", resume_mode="disable")
    parent._online_prefixes = {"stream-a": {10: [{"text": "parent fact"}]}}
    parent._online_prefix_coverage = {"stream-a": .8}
    parent._online_prefix_last_promoted_step = {"stream-a": 2}
    parent._prefix_refresh_step = 3
    parent._collect_judge_anchor([("question", "gold", "answer")], [1.0])
    parent._save_checkpoint()
    parent_path = tmp_path / "parent/global_step_3"
    parent_bytes = (parent_path / "memsp_state.json").read_bytes()

    child = _checkpoint_trainer(tmp_path / "child", resume_mode="resume_path")
    child.config.trainer.resume_from_path = str(parent_path)
    # A local state file must not override the explicitly selected parent.
    local = tmp_path / "child/global_step_3/memsp_state.json"
    local.parent.mkdir(parents=True)
    local.write_text("not the parent checkpoint")
    child._load_checkpoint()
    assert child.train_dataloader.loaded == {"cursor": 7}
    assert child._online_prefixes == parent._online_prefixes
    assert child._online_prefix_coverage == parent._online_prefix_coverage
    assert child._judge_anchor == parent._judge_anchor
    child.global_steps = 4
    child._save_checkpoint()
    assert (tmp_path / "child/global_step_4/memsp_state.json").is_file()
    assert (parent_path / "memsp_state.json").read_bytes() == parent_bytes


def test_checkpoint_resume_tolerates_old_gate_d_dedup_buffers_payload(tmp_path):
    # Backward compatibility: a version-5 checkpoint saved before Gate D's
    # removal still carries gate_d_dedup_buffers. Resuming from it must not
    # error even though nothing reads that field anymore.
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._save_checkpoint()
    path = original._memsp_checkpoint_state_path()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["version"] = 5
    payload["gate_d_dedup_buffers"] = {
        "stream-a": [["what", "is", "new"]],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()

    assert resumed.global_steps == 3
    assert resumed.train_dataloader.loaded == {"cursor": 7}


def test_prefix_state_survives_checkpoint_resume_without_retention_reservoir(tmp_path):
    """Version 7 persists prefix state but no off-policy question reservoir.

    It also verifies that session-index keys inside online_prefixes[sid]
    round-trip as integers, not JSON strings (`max(["9", "10"]) == "9"`).
    """
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._online_prefixes = {
        "stream-a": {0: [{"text": "early fact"}], 9: [{"text": "mid"}],
                     10: [{"text": "latest fact"}]},
    }
    original._online_prefix_coverage = {"stream-a": 0.83}
    original._online_prefix_last_promoted_step = {"stream-a": 2}
    original._prefix_refresh_step = 5
    original._prefix_refresh_requested = True
    original._save_checkpoint()

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()

    assert not hasattr(resumed, "_proposer_reservoir")
    assert resumed._online_prefixes == {
        "stream-a": {0: [{"text": "early fact"}], 9: [{"text": "mid"}],
                     10: [{"text": "latest fact"}]},
    }
    # the whole point: max() over the restored keys must be numeric 10,
    # not the lexicographic string max "9"
    assert max(resumed._online_prefixes["stream-a"]) == 10
    assert resumed._online_prefix_coverage == {"stream-a": 0.83}
    assert resumed._online_prefix_last_promoted_step == {"stream-a": 2}
    assert resumed._prefix_refresh_step == 5
    assert resumed._prefix_refresh_requested is True


def test_version_3_emitted_coverage_is_migrated_from_final_snapshot(tmp_path):
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._online_prefixes = {
        "stream-a": {0: [{"text": "kept", "source_span_ids": ["s1:2"]}]},
    }
    original._online_prefix_coverage = {"stream-a": 0.99}
    original._prefix_refresh_step = 5
    original._prefix_refresh_requested = False
    original._save_checkpoint()

    state_path = original._memsp_checkpoint_state_path()
    payload = json.loads(open(state_path, encoding="utf-8").read())
    payload["version"] = 3
    payload["online_prefix_coverage"] = payload.pop(
        "online_prefix_retained_coverage"
    )
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed.stream_sessions = {
        "stream-a": [{"session_id": "s1", "turns": [{}, {}]}],
    }
    resumed._load_checkpoint()

    # Ignore the persisted 0.99 emitted-operation value. Only one of the two
    # raw turns survives in the installed final snapshot.
    assert resumed._online_prefix_coverage == {"stream-a": 0.5}
    # Old checkpoints only know the latest refresh attempt, so use that as
    # the conservative migration bound for every restored stream.
    assert resumed._online_prefix_last_promoted_step == {"stream-a": 5}


def test_version_4_prefix_age_migrates_from_refresh_attempt(tmp_path):
    original = _checkpoint_trainer(tmp_path, resume_mode="disable")
    original._online_prefixes = {
        "stream-a": {0: [{"text": "kept", "source_span_ids": ["s1:1"]}]},
    }
    original._online_prefix_coverage = {"stream-a": 1.0}
    original._online_prefix_last_promoted_step = {"stream-a": 2}
    original._prefix_refresh_step = 5
    original._prefix_refresh_requested = False
    original._save_checkpoint()

    state_path = original._memsp_checkpoint_state_path()
    payload = json.loads(open(state_path, encoding="utf-8").read())
    payload["version"] = 4
    payload.pop("online_prefix_last_promoted_step")
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    resumed = _checkpoint_trainer(tmp_path, resume_mode="auto")
    resumed._load_checkpoint()
    assert resumed._online_prefix_last_promoted_step == {"stream-a": 5}
