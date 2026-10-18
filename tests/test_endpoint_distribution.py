"""2026-10-14 distribution audit: training episodes vs the LoCoMo validation.

Endpoints are uniform over every (stream, session) row and the horizon-8 episode is
sessions [k-7, k], so 44% of episodes started with an empty memory, 38% of chains were
short and the exam was asked mid-conversation (mean depth 0.53; validation 1.0). Fixes:
the k >= 7 endpoint file (scripts/filter_endpoint_rows.py), end-anchoring every other
endpoint (memsp.multi_session.end_anchor_fraction), a cap of 8 seed slots per prefix
session in stratified_focus_sessions, and IN_EPISODE_MIN_FRACTION 0.35.
"""
import os
import random
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto

from quarl.memsp.search_proposer import stratified_focus_sessions
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
from scripts.filter_endpoint_rows import filter_endpoint_rows, filtered_path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "examples" / "memsp" / "recipe_multisession.env"
TRAIN_LAUNCHER = ROOT / "examples" / "memsp" / "train_s4_scratch.sh"
REAL_LAUNCHER = ROOT / "scripts" / "launch_real_training.sh"
CONFIG = ROOT / "quarl" / "config" / "rl_config.yaml"


# ----------------------------------------------------------------- 1. filtered endpoint file

def _endpoint_frame(rows):
    return pd.DataFrame({
        "data_source": ["memsp_stage2"] * len(rows),
        "prompt": [np.array([{"role": "user", "content": f"session {k}"}], dtype=object) for _s, k in rows],
        "ability": ["memory-maintenance"] * len(rows),
        "reward_model": [{"style": "rule", "ground_truth": {"target": "x"}}] * len(rows),
        "extra_info": [{"stream_id": sid, "k": k, "j": 1, "index": i, "window_id": f"{sid}::k{k}"}
                       for i, (sid, k) in enumerate(rows)],
    })


def test_filter_keeps_exactly_rows_with_k_at_least_min_k_and_every_column(tmp_path):
    rows = [("a", k) for k in range(10)] + [("b", k) for k in range(7)] + [("c", k) for k in range(12)]
    source = tmp_path / "train.parquet"
    _endpoint_frame(rows).to_parquet(source, index=False)

    target = filter_endpoint_rows(source, 7)

    assert target == tmp_path / "train_kge7.parquet" == filtered_path(source, 7)
    before = pd.read_parquet(source)
    after = pd.read_parquet(target)
    assert list(after.columns) == list(before.columns)
    kept = [(e["stream_id"], int(e["k"])) for e in after["extra_info"]]
    assert kept == [(s, k) for s, k in rows if k >= 7]      # order preserved, stream b (7 sessions) gone
    assert len(kept) == 3 + 5
    assert all(int(e["k"]) >= 7 for e in after["extra_info"])
    assert [e["index"] for e in after["extra_info"]] == [i for i, (_s, k) in enumerate(rows) if k >= 7]
    assert after["prompt"].iloc[0][0]["content"] == "session 7"


def test_filter_cli_defaults_to_min_k_7_sibling_file(tmp_path):
    source = tmp_path / "s.parquet"
    _endpoint_frame([("a", k) for k in range(9)]).to_parquet(source, index=False)
    out = subprocess.run(
        ["python", str(ROOT / "scripts" / "filter_endpoint_rows.py"), str(source)],
        capture_output=True, text=True, check=True, cwd=str(ROOT),
    ).stdout
    assert "kept 2 of 9 rows" in out
    assert len(pd.read_parquet(tmp_path / "s_kge7.parquet")) == 2


def test_repo_filtered_train_file_matches_the_source_when_present():
    source = ROOT / "data" / "streams" / "locomo_train_conv30_43_hist25.parquet"
    target = ROOT / "data" / "streams" / "locomo_train_conv30_43_hist25_kge7.parquet"
    if not (source.exists() and target.exists()):
        return  # data/streams is not part of the git checkout
    before = pd.read_parquet(source, columns=["extra_info"])
    after = pd.read_parquet(target, columns=["extra_info"])
    expected = sum(int(e["k"]) >= 7 for e in before["extra_info"])
    assert len(after) == expected == 304
    assert all(int(e["k"]) >= 7 for e in after["extra_info"])


# ----------------------------------------------------------------- 2. end-anchored endpoints

def _session(index):
    return {"session_id": f"s{index}", "timestamp": f"2026-01-{index + 1:02d}",
            "turns": [{"speaker": "A", "text": f"event {index}"}]}


def _trainer(n_sessions=20, fraction=0.5):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_end_anchor_fraction = fraction
    trainer.multi_session_horizon = 8
    trainer.multi_session_horizons = [8]
    trainer.multi_session_horizon_schedule = []
    trainer.multi_session_full_prefix_from_depth = 0.6
    trainer.terminal_proposer_slots_per_session = 8
    trainer.terminal_proposer_max_slots = 192
    trainer.stream_sessions = {
        "long": [_session(i) for i in range(n_sessions)],
        "short": [_session(i) for i in range(12)],
    }
    trainer._online_prefixes = {
        "long": {i: [{"id": f"m{i}", "fact": f"prefix through {i}"}] for i in range(n_sessions)},
        "short": {i: [{"id": f"m{i}", "fact": f"prefix through {i}"}] for i in range(12)},
    }
    trainer.memory_namespace = "test"
    trainer.run_namespace = "run"
    trainer.global_steps = 3
    return trainer


def _batch(endpoints):
    return DataProto(
        batch=TensorDict({"x": torch.zeros(len(endpoints))}, batch_size=[len(endpoints)]),
        non_tensor_batch={"extra_info": np.array(
            [{"stream_id": sid, "k": k, "window_id": f"{sid}::k{k}", "index": i}
             for i, (sid, k) in enumerate(endpoints)], dtype=object)},
    )


def test_end_anchoring_moves_every_other_endpoint_to_the_last_session():
    trainer = _trainer()
    sampled = [("long", 7), ("long", 9), ("short", 8), ("long", 15), ("short", 11), ("long", 19), ("long", 8), ("short", 7)]
    batch = _batch(sampled)
    original = [dict(e) for e in batch.non_tensor_batch["extra_info"]]

    anchored = trainer._end_anchor_endpoints(batch)

    extras = list(batch.non_tensor_batch["extra_info"])
    assert anchored == 4
    # positions 0, 2, 4, 6 -> the last session of their stream (20 and 12 sessions); the rest keep the sampled k
    assert [int(e["k"]) for e in extras] == [19, 9, 11, 15, 11, 19, 19, 7]
    assert [e["window_id"] for e in extras] == [e["window_id"] for e in original]   # exam seeds stay distinct
    assert [e.get("sampled_k") for e in extras] == [7, None, 8, None, 11, None, 8, None]
    assert original == [dict(e) for e in _batch(sampled).non_tensor_batch["extra_info"]]  # no mutation of inputs
    # every downstream reader goes through the batch: select_idxs sees the anchored k
    assert int(batch.select_idxs([0]).non_tensor_batch["extra_info"][0]["k"]) == 19
    assert int(batch.select_idxs([1]).non_tensor_batch["extra_info"][0]["k"]) == 9
    assert trainer._episode_horizons(extras, 0) == [8] * 8


def test_end_anchored_episode_writes_the_last_eight_sessions_on_the_cached_prefix():
    trainer = _trainer()
    batch = _batch([("long", 7), ("long", 9)])
    trainer._end_anchor_endpoints(batch)

    anchored = trainer._plan_multisession_episode(batch.select_idxs([0]), horizon=8)
    kept = trainer._plan_multisession_episode(batch.select_idxs([1]), horizon=8)

    assert (anchored["start_session_index"], anchored["end_session_index"]) == (12, 19)   # n - 8 .. n - 1
    assert anchored["session_ids"] == [f"s{i}" for i in range(12, 20)]
    assert anchored["initial_entries"] == [{"id": "m11", "fact": "prefix through 11"}]
    assert anchored["window_id"] == "long::k7"
    assert (kept["start_session_index"], kept["end_session_index"]) == (2, 9)


def test_end_anchored_endpoints_of_one_stream_get_distinct_episode_ids():
    # The episode id names the memory server's stores. Two rows of one stream
    # anchored to the same last window used to get one id, so the second
    # episode's reset replaced the first one's stores (ms22 m1/m2 died at step 8).
    trainer = _trainer()
    batch = _batch([("long", 7), ("short", 9), ("long", 8), ("short", 11)])
    trainer._end_anchor_endpoints(batch)

    episodes = [
        trainer._plan_multisession_episode(batch.select_idxs([i]), horizon=8)
        for i in range(4)
    ]

    assert [(e["start_session_index"], e["end_session_index"]) for e in episodes[::2]] == [(12, 19), (12, 19)]
    assert len({e["episode_id"] for e in episodes}) == 4
    assert [e["window_id"] for e in episodes] == ["long::k7", "short::k9", "long::k8", "short::k11"]


def _raw_store_name(trainer, episode, proposal_round=0):
    # The search proposer's raw conversation store, named exactly as
    # _propose_terminal_questions_search names it (pinned on the source below).
    return (
        f"{trainer.memory_namespace}::qprop_raw::{episode['episode_id']}"
        f"::t{episode['end_session_index']}::s{trainer.global_steps}::r{proposal_round}"
    )


def test_two_end_anchored_rows_of_one_stream_keep_separate_raw_stores_on_the_memory_server():
    """The step-8 mechanism of ms22 m1/m2/m3 (2026-10-14), against the real server.

    _propose_terminal_questions_search resets, seeds and commits one raw-turn
    store per exam, named after the episode id, and gate V later searches it
    with the store_id that commit returned. Two rows of one stream anchored to
    the same last window shared that name: the second exam's reset replaced
    the first exam's store (new uuid), so the first exam's gate-V /search
    carried a stale store_id and the server answered 409.
    """
    import sys

    sys.path.insert(0, str(ROOT / "quarl" / "tool"))
    import memory_server  # noqa: E402
    from fastapi.testclient import TestClient

    from quarl.memsp.live_proposer import exact_turn_spans
    from quarl.memsp.search_proposer import raw_history_seed

    source = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert "f\"{namespace}::qprop_raw::{episode.get('episode_id', episode['window_id'])}\"" in source
    assert "f\"::t{episode['end_session_index']}::s{self.global_steps}::r{proposal_round}\"" in source

    trainer = _trainer()
    batch = _batch([("long", 7), ("short", 9), ("long", 8), ("short", 11)])
    assert trainer._end_anchor_endpoints(batch) == 2
    first, second = (
        trainer._plan_multisession_episode(batch.select_idxs([i]), horizon=8) for i in (0, 2)
    )
    assert first["session_ids"] == second["session_ids"]      # one window of one stream, twice
    memory_server._stores.clear()
    client = TestClient(memory_server.app)

    def seed_store(name):
        # reset -> write every raw turn -> commit, as the search proposer does
        ops, _labels = raw_history_seed(exact_turn_spans(trainer.stream_sessions["long"][:20], "history"))
        assert client.post("/reset", json={"episode_id": name}).json()["ok"] is True
        written = client.post("/write", json={
            "episode_id": name, "entries": ops, "budget_tokens": 4096, "reconstruction_write": True,
        }).json()
        assert written["ok"] is True, written
        return client.post("/commit", json={"episode_id": name}).json()["store_id"]

    def gate_v_search(name, store_id):
        return client.post("/search", json={
            "episode_id": name, "store_id": store_id, "queries": ["event 19"], "topk": 3,
        })

    # The failure as it happened: before the window id was part of the episode
    # id both exams named one store; seeding the second replaced the first.
    stale_name = _raw_store_name(trainer, {**first, "episode_id": first["episode_id"].split("::w")[0]})
    assert stale_name == _raw_store_name(trainer, {**second, "episode_id": second["episode_id"].split("::w")[0]})
    first_store = seed_store(stale_name)
    second_store = seed_store(stale_name)
    assert first_store != second_store
    stale = gate_v_search(stale_name, first_store)
    assert stale.status_code == 409 and "memory store identity changed" in stale.json()["detail"]
    assert gate_v_search(stale_name, second_store).status_code == 200

    # Fixed: the two anchored rows own two stores and both gate-V searches succeed.
    names = [_raw_store_name(trainer, first), _raw_store_name(trainer, second)]
    assert names[0] != names[1]
    stores = [seed_store(name) for name in names]
    assert all(gate_v_search(name, store).status_code == 200 for name, store in zip(names, stores))
    assert len(memory_server._stores) == 3
    memory_server._stores.clear()


def test_cross_episode_planning_refuses_two_slots_with_one_episode_id():
    # Defence in depth: a duplicated endpoint row (same stream, k and window id)
    # still yields one episode id for two slots; the batched collector must stop
    # before any rollout instead of letting the slots share memory stores.
    trainer = _trainer()
    trainer.multisession_intermediate_exams = 0
    trainer.data_seed = 1
    batch = _batch([("long", 19), ("long", 19), ("short", 9)])

    with pytest.raises(RuntimeError) as excinfo:
        trainer._prepare_cross_episode_collection(batch, {}, [8, 8, 8])

    message = str(excinfo.value)
    assert "planned the same multi-session episode" in message
    assert "long::s3::k12-19::wlong::k19 at batch slots [0, 1]" in message
    assert "short" not in message


def test_end_anchoring_fraction_zero_is_off_and_other_fractions_are_deterministic():
    batch = _batch([("long", 3)] * 6)
    assert _trainer(fraction=0.0)._end_anchor_endpoints(batch) == 0
    assert [int(e["k"]) for e in batch.non_tensor_batch["extra_info"]] == [3] * 6

    third = _trainer(fraction=0.34)
    batch = _batch([("long", 3)] * 6)
    assert third._end_anchor_endpoints(batch) == 2
    assert [int(e["k"]) for e in batch.non_tensor_batch["extra_info"]] == [19, 3, 3, 19, 3, 3]

    everything = _trainer(fraction=1.0)
    batch = _batch([("long", 3), ("short", 2)])
    assert everything._end_anchor_endpoints(batch) == 2
    assert [int(e["k"]) for e in batch.non_tensor_batch["extra_info"]] == [19, 11]

    plain = SimpleNamespace(non_tensor_batch={"extra_info": np.array([{"stream_id": "long", "k": 1}], dtype=object)})
    assert _trainer(fraction=0.5)._end_anchor_endpoints(plain) == 1
    assert int(plain.non_tensor_batch["extra_info"][0]["k"]) == 19


# ----------------------------------------------------------------- 3. prefix-slot cap

def test_seed_slots_are_capped_at_eight_per_prefix_session():
    for seed in range(50):
        focus = stratified_focus_sessions(10, 64, writer_start=2, in_episode_prob=0.35, rng=random.Random(seed))
        counts = Counter(focus)
        assert len(focus) == 64
        seed_slots = sum(v for s, v in counts.items() if s < 2)
        assert seed_slots <= 16                                   # 8 x writer_start
        assert max(counts[s] for s in range(2)) <= 8
        assert all(counts[s] >= 1 for s in range(2, 10))          # every written session examined
        assert min(counts[s] for s in range(2, 10)) >= 5          # the even walk: 48 slots over 8 sessions
    # a long prefix keeps the configured share: 0.35 x 64 = 22 written, 42 seed slots over 12 sessions
    focus = stratified_focus_sessions(20, 64, writer_start=12, in_episode_prob=0.35, rng=random.Random(1))
    counts = Counter(focus)
    assert sum(v for s, v in counts.items() if s >= 12) == 22
    assert max(counts[s] for s in range(12)) <= 4


def test_focus_walk_with_long_prefix_unchanged_by_the_cap():
    rng = random.Random(3)
    focus = stratified_focus_sessions(12, 16, writer_start=4, in_episode_prob=0.5, rng=rng)
    counts = Counter(focus)
    assert [counts[i] for i in range(4, 12)] == [1] * 8
    assert [counts[i] for i in range(0, 4)] == [2] * 4


# ----------------------------------------------------------------- 4/5. recipe, launcher, config pins

def _sourced(extra_env=None):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    env.update(extra_env or {})
    out = subprocess.run(["bash", "-c", f"set -eu; source '{RECIPE}'; env -0"],
                         env=env, capture_output=True, check=True).stdout.decode()
    return dict(item.split("=", 1) for item in out.split("\0") if "=" in item)


def test_recipe_defaults_train_file_to_the_filtered_endpoints_under_the_data_repo():
    env = _sourced({"CANONICAL_REPO": "/repo"})
    assert env["TRAIN_FILE"] == "/repo/data/streams/locomo_train_conv30_43_hist25_kge7.parquet"
    env = _sourced({"REPO": "/data"})                       # train_s4_scratch.sh's data repo variable
    assert env["TRAIN_FILE"] == "/data/data/streams/locomo_train_conv30_43_hist25_kge7.parquet"
    assert "TRAIN_FILE" not in _sourced()                   # no repo path known: the launcher's default applies
    assert _sourced({"CANONICAL_REPO": "/repo", "TRAIN_FILE": "/mine.parquet"})["TRAIN_FILE"] == "/mine.parquet"
    assert "_MEMSP_DATA_REPO" not in _sourced({"CANONICAL_REPO": "/repo"})
    # the launchers define their data-repo variable before sourcing the recipe
    real = REAL_LAUNCHER.read_text()
    assert real.index("CANONICAL_REPO=$SSP_REPO_ROOT") < real.index("recipe_multisession.env")
    assert real.index("recipe_multisession.env") < real.index("export TRAIN_FILE=${TRAIN_FILE:-")
    train = TRAIN_LAUNCHER.read_text()
    assert train.index("REPO=${DATA_REPO_OVERRIDE:-") < train.index("recipe_multisession.env")
    assert train.index("recipe_multisession.env") < train.index("TRAIN_FILE=${TRAIN_FILE:-")
    # validation files untouched
    assert "VAL_FILE" not in RECIPE.read_text()
    assert "stage4_small_writer_val.parquet" in real


def test_end_anchor_and_in_episode_fraction_are_wired_config_to_launcher_to_recipe():
    env = _sourced()
    assert env["MULTI_SESSION_END_ANCHOR_FRACTION"] == "0.5"
    assert env["MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION"] == "0.35"
    assert env["MULTI_SESSION_HORIZONS"] == "[8]"
    train = TRAIN_LAUNCHER.read_text()
    assert "memsp.multi_session.end_anchor_fraction=${MULTI_SESSION_END_ANCHOR_FRACTION:-0.0}" in train
    assert "memsp.multi_session.proposer_in_episode_min_fraction=${MULTI_SESSION_PROPOSER_IN_EPISODE_MIN_FRACTION}" in train
    config = CONFIG.read_text()
    assert re.search(r"^\s*end_anchor_fraction:\s*0\.0\b", config, re.M)
    assert re.search(r"^\s*full_prefix_from_depth:", config, re.M)
    assert _sourced({"MULTI_SESSION_END_ANCHOR_FRACTION": "0"})["MULTI_SESSION_END_ANCHOR_FRACTION"] == "0"


def test_trainer_rejects_an_end_anchor_fraction_outside_the_unit_interval():
    source = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'episode_cfg.get("end_anchor_fraction", 0.0)' in source
    assert "memsp.multi_session.end_anchor_fraction must be in [0, 1]" in source
    assert '"memsp/multisession_end_anchored_episodes": float(n_end_anchored)' in source
    assert source.index("n_end_anchored = self._end_anchor_endpoints(batch)") < source.index(
        "horizons = self._episode_horizons(\n            list(batch.non_tensor_batch[\"extra_info\"]), horizon_offset"
    )
