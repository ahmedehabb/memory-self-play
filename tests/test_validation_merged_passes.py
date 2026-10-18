"""Merged validation passes (2026-10-15).

The reference-budget copies ('<stream>@ref<ratio>') and the train-side monitor
conversations ('<stream>@valtrain') run as aliased extra streams of ONE
validation writer pass and ONE solver batch. These tests drive the real
`_validate_memsp` body on a fake trainer (fake writer pass, memory server and
solver) and require the merged form to reproduce the separate passes' metrics
and artifacts exactly.
"""

import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    merge_writer_passes,
    split_writer_pass,
    validation_alias_real_stream,
    validation_stream_alias,
)

ROOT = Path(__file__).resolve().parents[1]
VAL = ["locomo_conv-26", "locomo_conv-49"]
MONITOR = ["locomo_conv-30", "locomo_conv-43"]


def _sessions(sid, n):
    return [
        {
            "session_id": f"s{t + 1}",
            "timestamp": f"2023-0{1 + t % 9}-1{t % 9}",
            "turns": [
                {"speaker": "Ana", "text": f"{sid} fact {t} " + "word " * (20 + 7 * t)},
                {"speaker": "Ben", "text": f"reply {t} " + "more " * (5 + t)},
            ],
        }
        for t in range(n)
    ]


def _questions(sid):
    kinds = ["single_hop", "temporal", "multi_hop"]
    return [
        {
            "question": f"{sid} q{i}?",
            "answer": f"{sid.split('-')[-1]} answer {i}",
            "qtype": kinds[i % 3],
            "distance": 2 + 4 * i,
            "evidence_ids": [f"s{1 + i % 3}:1"],
        }
        for i in range(5)
    ]


class _Tokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return str(text).split()

    @staticmethod
    def batch_decode(responses, skip_special_tokens=True):
        return list(responses)


class _MemoryServer:
    def __init__(self):
        self.stores = {}
        self.history = []
        self.next_store = 0

    def __call__(self, endpoint, payload):
        eid = payload.get("episode_id")
        self.history.append((endpoint, eid))
        if endpoint == "reset":
            self.stores.pop(eid, None)
            return {"ok": True}
        if endpoint == "write":
            self.next_store += 1
            entries = [
                {key: op.get(key) for key in ("id", "fact", "source_sessions", "source_span_ids", "history")}
                for op in payload["entries"]
            ]
            self.stores[eid] = {"store_id": f"store-{self.next_store}", "entries": entries,
                                "budget": payload["budget_tokens"]}
            return {"ok": True}
        if endpoint == "commit":
            return {"ok": True}
        if endpoint == "dump":
            store = self.stores[eid]
            tokens = sum(len(str(e["fact"]).split()) for e in store["entries"])
            return {"entries": store["entries"], "total_tokens": tokens, "store_id": store["store_id"],
                    "revision": 1}
        raise AssertionError(endpoint)


def _fake_trainer(tmp_path, *, merged):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {
        "default_local_dir": str(tmp_path / "run" / "ckpt"), "val_only": False, "val_before_train": True,
    }})
    (tmp_path / "run").mkdir(parents=True, exist_ok=True)
    trainer.global_steps = 10
    trainer.total_training_steps = 62
    trainer.tokenizer = _Tokenizer()
    lengths = {"locomo_conv-26": 6, "locomo_conv-49": 5, "locomo_conv-30": 4, "locomo_conv-43": 7,
               "locomo_hist-1": 3}
    trainer.stream_sessions = {sid: _sessions(sid, n) for sid, n in lengths.items()}
    trainer._validation_stream_ids = list(VAL)
    trainer._streaming_validation_questions = {sid: _questions(sid) for sid in VAL}
    trainer.validation_train_monitor_streams = list(MONITOR)
    trainer._train_monitor_questions = {sid: _questions(sid) for sid in MONITOR}
    trainer._test_stream_ids = None
    trainer._online_prefixes = {"locomo_hist-1": {0: []}}
    trainer.prefix_refresh_enabled = False
    trainer.prefix_budget_ratio = 0.18
    trainer.prefix_budget_base = 150
    trainer.prefix_budget_cap = 0
    trainer.prefix_budget_per_session = 0
    trainer.validation_reference_budget_ratio = 0.4
    trainer.validation_reference_budget_every = 10
    trainer.validation_train_monitor_every = 10
    trainer.validation_fixed_memory_path = None
    trainer.validation_evidence_mode = "writer_search"
    trainer.validation_session_cutoff = None
    trainer.validation_max_batches = 999
    trainer.validation_solver_temperature = 0.6
    trainer.validation_solver_samples = 2
    trainer.validation_post_retrieval_synthesis = False
    trainer.validation_writer_temperature = 0.6
    trainer.writer_temperature = 1.0
    trainer.run_namespace = "run"
    trainer.memory_namespace = "run.abc"
    trainer._eval_split_dir = "val"
    trainer.validation_merged_passes = merged
    trainer.memory = _MemoryServer()
    trainer._mem = trainer.memory
    trainer.writer_calls = []

    def run_candidates(temperature, n_candidates, stream_temperatures=None):
        """One fake writer pass: per session, an entry whose text depends on the stream's budget."""
        trainer.writer_calls.append(sorted(trainer.stream_sessions))
        snapshots, totals, records, stats = {}, Counter(), [], {}
        for sid, sessions in trainer.stream_sessions.items():
            real = validation_alias_real_stream(sid)
            entries, snapshot = [], {}
            for t, session in enumerate(sessions):
                budget = trainer._prefix_budget(t + 1, sid)
                entries = entries + [{
                    "id": f"m{t}", "fact": f"{real} answer {t} kept at budget {budget}",
                    "source_sessions": [{"session_id": session["session_id"], "timestamp": session["timestamp"]}],
                    "source_span_ids": [f"{session['session_id']}:1"], "history": [],
                }]
                snapshot[t] = [dict(e) for e in entries]
                records.append({
                    "stream_id": sid, "session_index": t, "budget": budget,
                    "parse_diagnostics": {"contract_valid": budget % 3 != 0},
                    "operations_emitted": 1 + budget % 2,
                    "apply_stats": {"freed_tokens": budget % 5, "transaction_rejected": 0},
                    "emitted_source_span_coverage": (budget % 10) / 10.0,
                    "whole_memory_shown": t % 2 == 0,
                })
                totals[f"{sid}::ops"] += 1 + budget % 2
            snapshots[sid] = snapshot
            stats[sid] = {"final_tokens": float(budget)}
        return [(snapshots, totals, records, stats)]

    trainer._run_prefix_refresh_candidates = run_candidates

    def assemble(mem_records, questions_per_mem, passing, direct_evidence_jsons=None):
        rows = []
        for writer_idx, (record, questions) in enumerate(zip(mem_records, questions_per_mem)):
            for q_idx, question in enumerate(questions):
                rows.append((writer_idx, q_idx, question, record))
        return rows, []

    def generate(batch, timing, rollout_n=1, do_sample=False, temperature=0.0):
        responses, extras = [], []
        for writer_idx, q_idx, question, record in batch:
            budget = int(record["budget"])
            for sample in range(rollout_n):
                # deterministic: right when the budget is large enough for this question
                right = (budget + 13 * q_idx + 7 * sample) % 4 != 0
                answer = question["answer"] if right else "something else"
                responses.append(f"<answer>{answer}</answer>")
                extras.append({"writer_idx": writer_idx, "q_idx": q_idx, "answer": question["answer"],
                               "question": question["question"], "qtype": question["qtype"],
                               "search_mode": 1, "episode_id": record["episode_id"]})
        return SimpleNamespace(batch={"responses": responses}, non_tensor_batch={"extra_info": extras})

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    return trainer


def _artifacts(run_dir):
    found = {}
    for split in ("val", "val_ref_budget", "val_train"):
        directory = run_dir / split
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            text = path.read_text()
            if path.suffix == ".jsonl":
                found[f"{split}/{path.name}"] = [json.loads(line) for line in text.splitlines() if line]
            else:
                found[f"{split}/{path.name}"] = json.loads(text)
    return found


# ---------------------------------------------------------------- aliases
def test_alias_round_trip_and_rejections():
    alias = validation_stream_alias("locomo_conv-26", "ref0.4")
    assert alias == "locomo_conv-26@ref0.4"
    assert validation_alias_real_stream(alias) == "locomo_conv-26"
    assert validation_alias_real_stream("locomo_conv-26") == "locomo_conv-26"
    with pytest.raises(ValueError):
        validation_stream_alias(alias, "valtrain")                     # no alias of an alias
    for bad in ("", "a@b", "x::y"):
        with pytest.raises(ValueError):
            validation_stream_alias("locomo_conv-26", bad)


def test_merge_writer_passes_is_the_inverse_of_split():
    candidate = (
        {"a": {0: [1]}, "b@ref0.4": {0: [2]}},
        Counter({"a::ops": 2, "b@ref0.4::ops": 3}),
        [{"stream_id": "a"}, {"stream_id": "b@ref0.4"}],
        {"a": {"x": 1}, "b@ref0.4": {"x": 2}},
    )
    left, right = split_writer_pass(candidate, ["a"]), split_writer_pass(candidate, ["b@ref0.4"])
    merged = merge_writer_passes(left, right)
    assert merged[0] == candidate[0] and dict(merged[1]) == dict(candidate[1])
    assert merged[2] == candidate[2] and merged[3] == candidate[3]
    with pytest.raises(ValueError, match="overlap"):
        merge_writer_passes(left, left)


def test_groups_map_aliases_back_and_refuse_collisions(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=True)
    groups, sessions, questions, overrides = trainer._merged_validation_groups(
        train_monitor=True, reference_budget=True)
    assert groups[0] == ("val/", "val", {sid: sid for sid in VAL})
    assert groups[1] == ("val/ref_budget/", "val_ref_budget",
                         {f"{sid}@ref0.4": sid for sid in VAL})
    assert groups[2] == ("valtrain/", "val_train", {f"{sid}@valtrain": sid for sid in MONITOR})
    assert overrides == {f"{sid}@ref0.4": 0.4 for sid in VAL}            # monitor keeps the run's budget
    for alias, real in {**groups[1][2], **groups[2][2]}.items():
        assert sessions[alias] is trainer.stream_sessions[real]
    assert questions["locomo_conv-26@ref0.4"] is trainer._streaming_validation_questions["locomo_conv-26"]
    assert questions["locomo_conv-30@valtrain"] is trainer._train_monitor_questions["locomo_conv-30"]
    trainer.stream_sessions["locomo_conv-26@ref0.4"] = []               # a real stream with that name
    with pytest.raises(RuntimeError, match="collide"):
        trainer._merged_validation_groups(train_monitor=False, reference_budget=True)


def test_per_stream_budget_override_applies_only_to_its_stream(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=True)
    trainer.stream_sessions["locomo_conv-26@ref0.4"] = trainer.stream_sessions["locomo_conv-26"]
    base = trainer._prefix_budget(4, "locomo_conv-26")
    trainer._stream_budget_ratio_overrides = {"locomo_conv-26@ref0.4": 0.4}
    assert trainer._prefix_budget(4, "locomo_conv-26") == base           # the real stream: run's ratio
    reference = trainer._prefix_budget(4, "locomo_conv-26@ref0.4")
    trainer.prefix_budget_ratio = 0.4                                    # what the separate pass does
    trainer._stream_budget_ratio_overrides = None
    assert reference == trainer._prefix_budget(4, "locomo_conv-26") > base


# ---------------------------------------------------------------- merged == separate
@pytest.mark.parametrize("train_monitor,reference_budget", [(True, True), (True, False), (False, True)])
def test_merged_pass_reproduces_the_separate_passes(tmp_path, train_monitor, reference_budget):
    merged = _fake_trainer(tmp_path / "merged", merged=True)
    separate = _fake_trainer(tmp_path / "separate", merged=False)
    timing_m, timing_s = {}, {}
    result_m = merged._validation_round(train_monitor=train_monitor, reference_budget=reference_budget,
                                        timing_raw=timing_m)
    result_s = separate._validation_round(train_monitor=train_monitor, reference_budget=reference_budget,
                                          timing_raw=timing_s)
    assert set(result_m) == set(result_s)
    for key in result_s:
        assert result_m[key] == pytest.approx(result_s[key], abs=1e-12), key
    assert any(k.startswith("val/ref_budget/") for k in result_s) == reference_budget
    assert any(k.startswith("valtrain/") for k in result_s) == train_monitor
    if reference_budget:   # the reference copies really ran at the other budget
        assert result_s["val/ref_budget/mem_tokens_mean"] != result_s["val/mem_tokens_mean"] or \
            result_s["val/ref_budget/question_micro_f1"] != result_s["val/question_micro_f1"]
    # identical artifacts under the same split dirs, aliases mapped back
    assert _artifacts(tmp_path / "merged" / "run") == _artifacts(tmp_path / "separate" / "run")
    # ONE writer pass and ONE solver batch per round instead of one per pass
    expected_passes = 1 + int(train_monitor) + int(reference_budget)
    assert len(separate.writer_calls) == expected_passes
    assert len(merged.writer_calls) == 1
    assert set(timing_m) == {"memsp_validation"}
    # state restored, real stream table untouched, no alias leaks
    for trainer in (merged, separate):
        assert trainer._validation_stream_ids == VAL
        assert not any("@" in sid for sid in trainer.stream_sessions)
        assert trainer.prefix_budget_ratio == 0.18 and trainer._eval_split_dir == "val"
    assert not getattr(merged, "_stream_budget_ratio_overrides", None)


def test_aliased_streams_have_their_own_memory_stores(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=True)
    trainer._validation_round(train_monitor=True, reference_budget=True)
    written = [eid for endpoint, eid in trainer.memory.history if endpoint == "write"]
    assert len(written) == len(set(written)) == 6
    assert "run.abc.streaming_val::locomo_conv-26::s10" in written
    assert "run.abc.streaming_val::locomo_conv-26@ref0.4::s10" in written
    assert "run.abc.streaming_val::locomo_conv-30@valtrain::s10" in written
    # every store is reset at the end; the real and the reference copy held different banks
    assert trainer.memory.stores == {}
    resets = [eid for endpoint, eid in trainer.memory.history if endpoint == "reset"]
    assert set(written) <= set(resets)


def test_metrics_of_the_aliases_use_the_real_conversation_names(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=True)
    result = trainer._validation_round(train_monitor=True, reference_budget=True)
    assert "val/ref_budget/f1_conv_26" in result and "valtrain/f1_conv_30" in result
    assert not any("@" in key for key in result)
    records = [json.loads(line) for line in
               (tmp_path / "run" / "val_ref_budget" / "step_0010.jsonl").read_text().splitlines()]
    assert {r["conversation"] for r in records} == set(VAL)
    memory = json.loads((tmp_path / "run" / "val_train" / "step_0010_memory.json").read_text())
    assert set(memory) == set(MONITOR)


def test_a_stashed_validation_pass_is_completed_with_one_pass_for_the_extra_streams(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=True)
    stashed = trainer._run_prefix_refresh_candidates(0.6, 1)[0]
    stashed = split_writer_pass(stashed, VAL)
    trainer.writer_calls.clear()
    trainer._stash_writer_pass("validation", stashed)
    result = trainer._validation_round(train_monitor=True, reference_budget=True)
    assert len(trainer.writer_calls) == 1
    assert not any(sid in VAL for sid in trainer.writer_calls[0])     # only the aliased extras
    assert "val/question_micro_f1" in result and "val/ref_budget/question_micro_f1" in result


def test_switch_off_and_fixed_memory_keep_the_separate_passes(tmp_path):
    trainer = _fake_trainer(tmp_path, merged=False)
    trainer._validation_round(train_monitor=True, reference_budget=True)
    assert len(trainer.writer_calls) == 3
    fixed = _fake_trainer(tmp_path / "fixed", merged=True)
    fixed.validation_fixed_memory_path = "/some/bank.json"
    assert not fixed._merged_validation_applies()
    plain = _fake_trainer(tmp_path / "plain", merged=True)
    plain._validation_round(train_monitor=False, reference_budget=False)
    assert plain.writer_calls == [VAL]                                 # nothing due: the plain validation


def test_merged_validation_is_wired_recipe_launcher_config():
    recipe = (ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text()
    launcher = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    config = OmegaConf.load(ROOT / "quarl" / "config" / "rl_config.yaml")
    assert "export VALIDATION_MERGED_PASSES=${VALIDATION_MERGED_PASSES:-true}" in recipe
    assert "memsp.validation_merged_passes=${VALIDATION_MERGED_PASSES:-false}" in launcher
    assert config.memsp.validation_merged_passes is False
