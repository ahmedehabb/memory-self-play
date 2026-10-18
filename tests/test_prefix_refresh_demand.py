"""2026-10-15: demand-driven prefix refresh and the diagnostics cadence.

Measured on train_20261014_ms22_m3_v41_budget040: every 5-step refresh rewrote
all 486 prefix states of 26 streams (chains up to 32 writes, ~20 min) while the
window's 40 episodes read 31-32 states on 20-23 streams, chains <= 22 writes.
The trainer now prefetches the next ``max_age_steps`` batches with a shadow of
its dataloader (quarl/memsp/prefix_demand.py), derives the (stream, position)
states they read and builds only those chains; a state it missed is built on
the spot. The gradient-alignment / post-update probes run on a cadence.
"""
import os
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch.utils.data import Dataset
from torchdata.stateful_dataloader import StatefulDataLoader

from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn

from quarl.main_rl import create_rl_sampler
from quarl.memsp.prefix_demand import (
    EndpointPrefetch,
    chain_depths,
    endpoint_keys,
    episode_prefix_positions,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 1. prefetch == dataloader

class _EndpointDataset(Dataset):
    """Rows like the endpoint parquet (module-level so worker processes can pickle it)."""

    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        stream_id, k = self.rows[index]
        return {
            "input_ids": torch.tensor([index]),
            "extra_info": {"stream_id": stream_id, "k": k, "index": index, "window_id": f"{stream_id}::k{k}"},
        }


def _loader_trainer(rows, *, batch_size=4, seed=7, num_workers=0, total_epochs=2, max_age=3, global_steps=0):
    trainer = object.__new__(MemSPRayTrainer)
    dataset = _EndpointDataset(rows)
    trainer.config = OmegaConf.create({"data": {"shuffle": True, "seed": seed}, "trainer": {"total_epochs": total_epochs}})
    trainer.train_dataloader = StatefulDataLoader(
        dataset=dataset, batch_size=batch_size, num_workers=num_workers, drop_last=True,
        collate_fn=collate_fn, sampler=create_rl_sampler(trainer.config.data, dataset),
    )
    trainer.prefix_refresh_max_age = max_age
    trainer.global_steps = global_steps
    return trainer


ROWS = [("a", k) for k in range(7)] + [("b", k) for k in range(6)]   # 13 rows, batch 4 -> 3 batches/epoch


def _real_batches(trainer, epochs=2):
    return [endpoint_keys(list(batch["extra_info"])) for _epoch in range(epochs) for batch in trainer.train_dataloader]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_prefetch_reproduces_the_real_dataloader_across_epochs(num_workers):
    trainer = _loader_trainer(ROWS, num_workers=num_workers)
    real = _real_batches(trainer)
    assert len(real) == 6 and real != sorted(real)               # shuffled, drop_last, two epochs

    prefetch = trainer._create_endpoint_prefetch()
    assert [endpoint_keys(b) for b in prefetch.peek(3)] == real[:3]
    seen = []
    while (batch := prefetch.advance()) is not None:
        seen.append(endpoint_keys(batch))
        assert [endpoint_keys(b) for b in prefetch.peek(3)] == real[len(seen):len(seen) + 3]
    assert seen == real
    assert prefetch.peek(3) == [] and prefetch.position == 6


def test_prefetch_is_seed_bound_and_a_resume_skips_the_trained_batches():
    other_seed = _real_batches(_loader_trainer(ROWS, seed=8))
    assert other_seed != _real_batches(_loader_trainer(ROWS))

    resumed = _loader_trainer(ROWS, global_steps=2)
    real = _real_batches(_loader_trainer(ROWS))
    prefetch = resumed._create_endpoint_prefetch()
    assert prefetch.position == 2
    assert endpoint_keys(prefetch.advance()) == real[2]


def test_prefix_window_covers_the_batch_in_training_and_the_following_max_age_minus_one():
    trainer = _loader_trainer(ROWS, max_age=3)
    real = _real_batches(_loader_trainer(ROWS))
    trainer._endpoint_prefetch = trainer._create_endpoint_prefetch()
    # start-up (no batch trained yet): the first max_age batches, steps 1..3
    assert [(s, endpoint_keys(b)) for s, b in trainer._prefix_window()] == [(1, real[0]), (2, real[1]), (3, real[2])]
    # in the loop at step 1: the current batch and the next two
    trainer._endpoint_prefetch.advance()
    trainer.global_steps = 1
    assert [(s, endpoint_keys(b)) for s, b in trainer._prefix_window()] == [(1, real[0]), (2, real[1]), (3, real[2])]
    # validation at the end of step 1 feeds the rebuild of step 2: the next max_age batches
    assert [(s, endpoint_keys(b)) for s, b in trainer._prefix_window(next_step=True)] == [
        (2, real[1]), (3, real[2]), (4, real[3]),
    ]
    # steps past the last training step never run: not part of any window
    trainer.total_training_steps = 3
    assert [s for s, _b in trainer._prefix_window(next_step=True)] == [2, 3]
    assert EndpointPrefetch(lambda: [], 1, 1).advance() is None
    with pytest.raises(ValueError):
        EndpointPrefetch(lambda: [], 1, 0)


# ------------------------------------------------------------------ 2. needed states

def _session(index):
    return {"session_id": f"s{index}", "timestamp": f"2026-01-{index + 1:02d}",
            "turns": [{"speaker": "A", "text": f"event {index}"}]}


class _FakePrefetch:
    def __init__(self, batches):
        self.batches = [list(b) for b in batches]
        self.current = None
        self.position = 0

    def advance(self):
        if self.position >= len(self.batches):
            self.current = None
            return None
        self.current = self.batches[self.position]
        self.position += 1
        return self.current

    def peek(self, n):
        return [list(b) for b in self.batches[self.position:self.position + n]]


def _rows(endpoints):
    return [{"stream_id": sid, "k": k, "window_id": f"{sid}::k{k}", "index": i} for i, (sid, k) in enumerate(endpoints)]


BATCH_1 = [("long", 7), ("long", 9), ("short", 8), ("long", 15)]
BATCH_2 = [("short", 11), ("long", 19), ("long", 8), ("short", 7)]


def _episode_rules(trainer, *, max_slots=192):
    trainer.multi_session_end_anchor_fraction = 0.5
    trainer.multi_session_horizon = 8
    trainer.multi_session_horizons = [8]
    trainer.multi_session_horizon_schedule = []
    trainer.multi_session_full_prefix_from_depth = 0.6
    trainer.terminal_proposer_slots_per_session = 8
    trainer.terminal_proposer_max_slots = max_slots
    trainer.multi_session_episodes_per_step = 4
    trainer.stream_sessions = {
        "long": [_session(i) for i in range(20)],
        "short": [_session(i) for i in range(12)],
        "v1": [_session(i) for i in range(5)],
    }
    return trainer


def test_pure_helpers_mirror_the_episode_planner():
    extras = _rows([("a", 10), ("a", 3), ("b", 7), ("b", 9)])
    # horizon 8 ending at k starts at k-7 and reads position k-8; a3 starts at 0 and b7 is
    # a full-conversation episode (horizon 0): neither reads a cached state
    assert episode_prefix_positions(extras, [8, 8, 0, 8]) == [("a", 2), ("b", 1)]
    assert chain_depths([("a", 2), ("a", 9), ("b", 1)]) == {"a": 9, "b": 1}
    with pytest.raises(ValueError):
        episode_prefix_positions(extras, [8])


def test_needed_states_apply_end_anchoring_horizons_and_the_exam_truncation():
    trainer = _episode_rules(object.__new__(MemSPRayTrainer))
    window = [(1, _rows(BATCH_1)), (2, _rows(BATCH_2))]

    depths, n_states = trainer._needed_prefix_states(window)

    # positions 0 and 2 of each batch anchor to k = n-1 (19 / 11); horizon 8 starts at k-7 and
    # reads the state after session k-8: long {11, 1, 7, 11}, short {3, 3}; short k7 starts at 0
    assert depths == {"long": 11, "short": 3} and n_states == 4
    assert [r["k"] for r in _rows(BATCH_1)] == [7, 9, 8, 15]           # inputs untouched

    # the exam-coverage bound shortens every chain (3 writes at 24 slots): states after k-3,
    # long {16, 6, 12}, short {8, 4}
    bounded = _episode_rules(object.__new__(MemSPRayTrainer), max_slots=24)
    assert bounded._needed_prefix_states(window) == ({"long": 16, "short": 8}, 5)

    # a curriculum stage is evaluated at the window batch's own step
    staged = _episode_rules(object.__new__(MemSPRayTrainer))
    staged.multi_session_horizon_schedule = [(2, [3])]
    staged.global_steps = 1
    assert staged._episode_horizons(_rows(BATCH_2), 4) == [8] * 4
    assert staged._episode_horizons(_rows(BATCH_2), 4, step=2) == [3] * 4
    assert staged._needed_prefix_states([(2, _rows(BATCH_2))]) == ({"long": 16, "short": 8}, 3)

    # batch anchoring on a DataProto goes through the same helper
    batch = DataProto(
        batch=TensorDict({"x": torch.zeros(4)}, batch_size=[4]),
        non_tensor_batch={"extra_info": np.array(_rows(BATCH_1), dtype=object)},
    )
    assert trainer._end_anchor_endpoints(batch) == 2
    assert [int(e["k"]) for e in batch.non_tensor_batch["extra_info"]] == [19, 9, 11, 15]


# ------------------------------------------------------------------ 3. the refresh builds what is needed

def _refresh_trainer(tmp_path, *, demand=True, batches=None, cache=None, global_steps=5, max_age=2):
    trainer = _episode_rules(object.__new__(MemSPRayTrainer))
    trainer._validation_stream_ids, trainer._test_stream_ids = ["v1"], []
    trainer.training_session_cutoff = trainer.validation_session_cutoff = None
    trainer.writer_temperature, trainer.validation_writer_temperature = 0.8, 0.0
    trainer.prefix_refresh_enabled = True
    trainer.prefix_refresh_demand_driven = demand
    trainer.prefix_refresh_bootstrap_max_attempts = 1
    trainer.prefix_refresh_challenger_attempts = 1
    trainer.prefix_refresh_contract_valid_floor = 0.0
    trainer.prefix_refresh_install_as_sampled = True
    trainer.prefix_refresh_max_age = max_age
    trainer._online_prefixes = cache if cache is not None else {}
    trainer._online_prefix_coverage = {}
    trainer._online_prefix_last_promoted_step = {}
    trainer._prefix_refresh_step, trainer._prefix_refresh_requested = 1, False
    trainer.global_steps, trainer.total_training_steps = global_steps, 60
    trainer.validation_fixed_memory_path = None
    trainer.config = OmegaConf.create({"trainer": {
        "val_only": False, "val_before_train": True, "default_local_dir": str(tmp_path / "ckpt"),
    }})
    trainer.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: str(text).split())
    trainer.memory_namespace, trainer.run_namespace = "test", "run"
    trainer._endpoint_prefetch = _FakePrefetch(batches) if batches is not None else None
    trainer.calls = []

    def candidates(temperature, n, stream_temperatures=None):
        sessions = {sid: list(s) for sid, s in trainer.stream_sessions.items()}
        trainer.calls.append({sid: len(s) for sid, s in sessions.items()})
        snapshots = {
            sid: {t: [{"id": f"{sid}-m{t}", "fact": f"state after {t}", "source_span_ids": [f"s{t}:1"]}]
                  for t in range(len(s))}
            for sid, s in sessions.items()
        }
        stats = {sid: {
            "contract_valid_rate": getattr(trainer, "fake_rate", 1.0),
            "transaction_rejections": 0, "final_tokens": 3, "final_entries": 1,
            "emitted_source_span_coverage": 1.0, "retained_source_span_coverage": 1.0,
        } for sid in sessions}
        records = [{"stream_id": sid, "step": trainer.global_steps, "apply_stats": {}} for sid in sessions]
        totals = Counter({f"{sid}::applied": len(s) for sid, s in sessions.items()})
        return [(snapshots, totals, records, stats) for _ in range(n)]

    trainer._run_prefix_refresh_candidates = candidates
    return trainer


def _in_loop(trainer):
    """The fake prefetch has yielded the batch of the current step."""
    trainer._endpoint_prefetch.advance()
    return trainer


def test_demand_driven_refresh_builds_only_the_needed_streams_to_their_deepest_position(tmp_path):
    trainer = _in_loop(_refresh_trainer(tmp_path, batches=[_rows(BATCH_1), _rows(BATCH_2)]))

    metrics = trainer._refresh_online_prefixes()

    assert trainer.calls == [{"long": 12, "short": 4}]                 # v1 held out; chains stop at the need
    assert set(trainer._online_prefixes) == {"long", "short"}
    assert sorted(trainer._online_prefixes["long"]) == list(range(12))
    assert sorted(trainer._online_prefixes["short"]) == list(range(4))
    assert trainer._prefix_refresh_step == 5 and trainer._prefix_refresh_requested is False
    assert metrics["memsp/prefix_refresh/demand_driven"] == 1.0
    assert metrics["memsp/prefix_refresh/states_needed"] == 4.0
    assert metrics["memsp/prefix_refresh/states_built"] == 16.0
    assert metrics["memsp/prefix_refresh/streams_built"] == 2.0
    assert metrics["memsp/prefix_refresh/max_chain_depth"] == 12.0
    assert metrics["memsp/prefix_states"] == 16.0
    assert (tmp_path / "prefix_refresh_trajectories" / "step_0005.jsonl").exists()
    assert (tmp_path / "prefix_refresh_trajectories" / "step_0005_memory.json").exists()


def test_flag_off_rebuilds_every_training_stream_in_full(tmp_path):
    trainer = _in_loop(_refresh_trainer(tmp_path, demand=False, batches=[_rows(BATCH_1), _rows(BATCH_2)]))

    metrics = trainer._refresh_online_prefixes()

    assert trainer.calls == [{"long": 20, "short": 12}]
    assert sorted(trainer._online_prefixes["long"]) == list(range(20))
    assert metrics["memsp/prefix_refresh/demand_driven"] == 0.0
    assert metrics["memsp/prefix_refresh/states_needed"] == 4.0        # still measured against the window
    assert metrics["memsp/prefix_refresh/states_built"] == 32.0
    assert metrics["memsp/prefix_refresh/max_chain_depth"] == 20.0

    # no prefetch at all (a non-fit caller): the full rebuild, nothing to measure
    bare = _refresh_trainer(tmp_path, demand=True)
    bare.global_steps = 6
    bare._refresh_online_prefixes()
    assert bare.calls == [{"long": 20, "short": 12}]


def test_a_dropped_stream_is_not_served_stale_and_the_coverage_follows_the_cache(tmp_path):
    stale = {"long": {5: [{"id": "old", "fact": "stale"}]}, "gone": {3: [{"id": "g", "fact": "stale"}]}}
    trainer = _in_loop(_refresh_trainer(tmp_path, batches=[_rows(BATCH_1), _rows(BATCH_2)], cache=stale))
    trainer._online_prefix_coverage = {"long": 0.5, "gone": 0.2}

    trainer._refresh_online_prefixes()

    assert "gone" not in trainer._online_prefixes and "gone" not in trainer._online_prefix_coverage
    assert trainer._online_prefixes["long"][5][0]["fact"] == "state after 5"


def test_a_window_that_reads_no_cached_state_generates_nothing(tmp_path):
    trainer = _refresh_trainer(tmp_path, batches=[_rows([("long", 5), ("short", 7)])])
    trainer.multi_session_end_anchor_fraction = 0.0                   # both episodes start at session 0
    _in_loop(trainer)

    metrics = trainer._refresh_online_prefixes()

    assert trainer.calls == [] and trainer._online_prefixes == {}
    assert metrics["memsp/prefix_refresh/states_built"] == 0.0
    assert metrics["memsp/prefix_refresh/streams_built"] == 0.0
    assert metrics["memsp/prefix_refresh/max_chain_depth"] == 0.0


def test_a_chain_without_a_covering_incumbent_is_selected_like_a_bootstrap(tmp_path):
    """A rejected challenger keeps a COVERING incumbent (the existing steady-state rule), but a
    stream whose installed chain is shorter than the need has nothing to fall back to: it never
    serves the shorter, older chain and fails loudly below the contract floor."""
    full = {sid: {t: [{"id": f"old-{t}", "fact": "old"}] for t in range(n)} for sid, n in (("long", 12), ("short", 4))}
    covered = _in_loop(_refresh_trainer(tmp_path, batches=[_rows(BATCH_1), _rows(BATCH_2)], cache=full))
    covered.prefix_refresh_install_as_sampled = False
    covered.prefix_refresh_contract_valid_floor = 0.7
    covered.fake_rate = 0.5
    metrics = covered._refresh_online_prefixes()
    assert metrics["memsp/prefix_refresh_streams_retained"] == 2.0
    assert covered._online_prefixes["long"][11][0]["fact"] == "old"

    shallow = {"long": {t: [{"id": f"old-{t}", "fact": "old"}] for t in range(6)}, "short": full["short"]}
    trainer = _in_loop(_refresh_trainer(tmp_path, batches=[_rows(BATCH_1), _rows(BATCH_2)], cache=shallow))
    trainer.prefix_refresh_install_as_sampled = False
    trainer.prefix_refresh_contract_valid_floor = 0.7
    trainer.fake_rate = 0.5
    with pytest.raises(RuntimeError, match="prefix bootstrap failed the contract-validity floor 0.7: long=0.500"):
        trainer._refresh_online_prefixes()

    trainer.fake_rate = 0.9                                           # clears the floor: a fresh chain
    trainer._refresh_online_prefixes()
    assert sorted(trainer._online_prefixes["long"]) == list(range(12))
    assert trainer._online_prefixes["long"][11][0]["fact"] == "state after 11"


def test_a_missing_state_is_built_on_demand_and_counted(tmp_path):
    cache = {"long": {11: [{"id": "long-m11", "fact": "cached"}]}}
    trainer = _refresh_trainer(tmp_path, batches=[_rows(BATCH_2)], cache=cache)
    batch = DataProto(
        batch=TensorDict({"x": torch.zeros(1)}, batch_size=[1]),
        non_tensor_batch={"extra_info": np.array(_rows([("short", 11)]), dtype=object)},
    )

    episode = trainer._plan_multisession_episode(batch, horizon=8)   # starts at 4, reads short@3

    assert trainer.calls == [{"short": 4}]                            # only that chain, only that deep
    assert episode["initial_entries"] == [{"id": "short-m3", "fact": "state after 3", "source_span_ids": ["s3:1"]}]
    assert sorted(trainer._online_prefixes["short"]) == [0, 1, 2, 3]
    assert trainer._online_prefixes["long"] == cache["long"]           # merged, not replaced
    assert trainer._prefix_refresh_step == 1                          # the schedule did not move
    assert (tmp_path / "prefix_refresh_trajectories" / "step_0005_on_demand_01.jsonl").exists()
    assert trainer._drain_on_demand_prefix_metrics() == {
        "memsp/prefix_refresh/on_demand_builds": 1.0,
        "memsp/prefix_refresh/on_demand_states_built": 4.0,
    }
    assert trainer._drain_on_demand_prefix_metrics()["memsp/prefix_refresh/on_demand_builds"] == 0.0

    # a cached state is read without any build
    trainer._plan_multisession_episode(batch, horizon=8)
    assert len(trainer.calls) == 1


def test_an_on_demand_build_that_cannot_produce_the_state_raises(tmp_path):
    trainer = _refresh_trainer(tmp_path, batches=[_rows(BATCH_2)])
    batch = DataProto(
        batch=TensorDict({"x": torch.zeros(1)}, batch_size=[1]),
        non_tensor_batch={"extra_info": np.array(_rows([("v1", 4)]), dtype=object)},
    )
    with pytest.raises(RuntimeError, match="require an installed current-policy prefix for v1"):
        trainer._plan_multisession_episode(batch, horizon=3)          # v1 is held out: nothing is built
    assert trainer.calls == [] and trainer._online_prefixes == {}


def test_shared_validation_pass_and_stash_follow_the_next_window(tmp_path):
    trainer = _in_loop(_refresh_trainer(tmp_path, batches=[_rows(BATCH_1), _rows(BATCH_2)], global_steps=4))
    trainer._online_prefixes = {"long": {0: []}}
    trainer._prefix_refresh_step = 3                                  # 4 + 1 - 3 >= max_age 2: due next step

    assert {sid: len(s) for sid, s in trainer._training_pass_sessions_due_next().items()} == {"long": 12, "short": 4}

    # a stashed pass that is shallower than the need is rebuilt, a covering one is consumed
    trainer.global_steps = 5
    trainer._prefix_refresh_step = 3
    trainer._policy_update_count = 0
    trainer.prefix_budget_ratio = 0.0
    shallow = ({"long": {t: [] for t in range(3)}, "short": {t: [] for t in range(4)}}, Counter(), [],
               {"long": {"contract_valid_rate": 1.0, "transaction_rejections": 0, "final_tokens": 0, "final_entries": 0,
                         "emitted_source_span_coverage": 0.0, "retained_source_span_coverage": 0.0},
                "short": {"contract_valid_rate": 1.0, "transaction_rejections": 0, "final_tokens": 0, "final_entries": 0,
                          "emitted_source_span_coverage": 0.0, "retained_source_span_coverage": 0.0}})
    trainer._stash_writer_pass("training", [shallow])
    trainer._refresh_online_prefixes()
    assert trainer.calls == [{"long": 12, "short": 4}]

    covering = ({sid: {t: [] for t in range(n)} for sid, n in (("long", 12), ("short", 4))}, Counter(), [], shallow[3])
    trainer._stash_writer_pass("training", [covering])
    trainer.global_steps = 7
    trainer._refresh_online_prefixes()
    assert len(trainer.calls) == 1                                    # nothing generated again


# ------------------------------------------------------------------ 4. diagnostics cadence

def test_diagnostics_run_on_step_one_and_every_nth_step():
    trainer = object.__new__(SSPRayPPOTrainer)
    trainer.diagnostics_every = 5
    due = []
    for step in range(1, 12):
        trainer.global_steps = step
        due.append(trainer._diagnostics_due())
    assert due == [True, False, False, False, True, False, False, False, False, True, False]
    trainer.diagnostics_every = 1
    assert all(setattr(trainer, "global_steps", s) or trainer._diagnostics_due() for s in range(1, 8))
    assert object.__new__(SSPRayPPOTrainer)._diagnostics_due()        # no attribute: every step


def test_probe_meta_flags_are_off_on_other_steps():
    ssp = (ROOT / "quarl" / "trainer" / "ppo" / "ssp_ray_trainer.py").read_text()
    assert "diagnostics_due = self._diagnostics_due()" in ssp
    assert 'gen_batch.meta_info["gradient_alignment_probe"] = bool(\n                    getattr(self, "gradient_alignment_probe", False)\n                ) and diagnostics_due' in ssp
    assert "if diagnostics_due else 0" in ssp
    trainer = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'mcfg.get("diagnostics_every", 5)' in trainer
    assert "memsp.diagnostics_every must be >= 1" in trainer
    assert 'refresh_cfg.get("demand_driven", True)' in trainer
    config = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*diagnostics_every:\s*5\b", config, re.M)
    assert re.search(r"^\s*demand_driven:\s*true\b", config, re.M)
