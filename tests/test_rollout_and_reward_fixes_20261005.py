"""Fixes of 2026-10-05: sampling temperature, no type hint, grounding off, exam dedup."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def test_rollout_samples_at_each_calls_own_temperature(monkeypatch):
    import quarl.worker.rollout.sglang_rollout as ro

    captured = {}
    monkeypatch.setattr(ro.SGLangRollout, "generate_sequences",
                        lambda self, prompts, **kwargs: captured.update(kwargs) or "out")
    rollout = object.__new__(ro.QuarkSGLangRollout)
    batch = DataProto(batch=None, meta_info={"temperature": 0.6, "do_sample": True, "max_new_tokens": 64})
    assert rollout.generate_sequences(batch) == "out"
    assert captured == {"max_new_tokens": 64, "temperature": 0.6}
    captured.clear()
    greedy = DataProto(batch=None, meta_info={"temperature": 0.0, "do_sample": False})
    rollout.generate_sequences(greedy)
    assert "temperature" not in captured  # greedy path keeps temperature 0


def test_grounding_check_is_skipped_when_it_cannot_change_the_score():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.writer_grounded_credit = 0.0
    trainer.writer_grounding_gated_f1 = False
    trainer._mem = lambda *a, **k: pytest.fail("no memory-server work expected")
    c, grid = trainer._solver_sufficiency_check(
        [{}, {}], [[{"q": "a"}], [{"q": "b"}, {"q": "c"}]], {}, return_scores=True)
    assert c == [[1], [1, 1]] and grid == [[1.0], [1.0, 1.0]]
    assert trainer._writer_question_score(1.0, 0.25) == pytest.approx(0.25)


def test_solver_is_not_told_the_question_type():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.solver_search_threshold = 0
    trainer.solver_question_type_hint = False
    trainer._prepare_solving_batch_from_data = lambda rows: rows
    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "e", "memory_text": "x"}],
        [[{"q": "When did Mia move?", "a": "July", "qtype": "temporal"}]], [[1]])
    text = " ".join(m["content"] for m in rows[0]["prompt"])
    assert "<question_type>" not in text and "When did Mia move?" in text
    trainer.solver_question_type_hint = True
    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "e", "memory_text": "x"}],
        [[{"q": "When did Mia move?", "a": "July", "qtype": "temporal"}]], [[1]])
    assert "<question_type>temporal</question_type>" in rows[0]["prompt"][-1]["content"]


def test_protocol_solver_prompt_has_the_interface_and_no_rulebook():
    trainer = object.__new__(MemSPRayTrainer)
    # This regression checks the original protocol-only prompt. The optional
    # task answer contract now defaults on and has its own coverage.
    trainer.solver_task_answer_contract = False
    trainer.solver_search_threshold = 0
    trainer.solver_question_type_hint = False
    trainer.solver_max_queries_per_call = 1
    trainer.solver_prompt_style = "protocol"
    trainer._prepare_solving_batch_from_data = lambda rows: rows
    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "e", "memory_text": "x"}],
        [[{"q": "When did Mia move?", "a": "July", "qtype": "temporal"}]], [[1]],
        force_search=True)
    system = rows[0]["prompt"][0]["content"]
    assert rows[0]["extra_info"]["search_mode"] == 1
    assert "<search>" in system and "<answer>" in system and "Memory format:" in system
    assert "Ilse" in system  # the one interface example
    for rule in (MemSPRayTrainer.TIME_ANSWER_RULE, MemSPRayTrainer.ANSWER_SPAN_RULE,
                 MemSPRayTrainer.AGGREGATION_RULE, MemSPRayTrainer.SOLVER_SEARCH_RULES):
        assert rule[:60] not in system
    assert "<question_type>" not in system and "TEACHING EXAMPLES" not in system
    assert len(system.split()) < 400
    assert rows[0]["prompt"][-1]["content"].endswith("When did Mia move?")


def test_protocol_writer_prompt_keeps_the_contract_and_drops_the_content_rules(monkeypatch):
    import quarl.memsp.stage2_prompts as sp
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "protocol")
    monkeypatch.setattr(sp, "WRITER_ENTRY_TOKEN_LIMIT", 512)
    system = sp.writer_ops_messages("TASK", system_prompt=sp.writer_system_prompt(2500))[0]["content"]
    for kept in ('"op":"add"', '"op":"update"', '"op":"delete"', "2500 tokens", "512",
                 "[recorded:", "EXAMPLE 4"):
        assert kept in system
    for dropped in ("INDUCTION", "PHOTO CAPTIONS", "LOSSLESS ATOMICITY", "coverage check",
                    "EXAMPLE 5", "Final reminder"):
        assert dropped not in system
    assert len(system.split()) < 900
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "full")
    full = sp.writer_ops_messages("TASK", system_prompt=sp.writer_system_prompt(2500))[0]["content"]
    assert "INDUCTION" in full and "EXAMPLE 5" in full


def test_writer_sees_its_whole_memory_when_the_prompt_fits(monkeypatch):
    import quarl.memsp.stage2_prompts as sp
    from omegaconf import OmegaConf

    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "protocol")
    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: text.split())
    trainer.writer_working_set = "full"
    trainer.writer_retrieval_topk = 2
    trainer._writer_dense_retriever = None
    entries = [
        {"id": f"m{i}", "fact": f"Mia fact number {i}",
         "source_sessions": [{"session_id": "s1", "timestamp": "d"}], "history": []}
        for i in range(1, 6)
    ]
    session = {"session_id": "s2", "timestamp": "d2",
               "turns": [{"speaker": "Mia", "text": "fact number 3 changed"}]}
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": 100000}})
    messages, shown, whole = trainer._writer_messages(entries, [session], 2500)
    assert whole and shown == 5
    assert all(f"[m{i}]" in messages[-1]["content"] for i in range(1, 6))
    assert "MEMORY (5 entries" in messages[-1]["content"]
    # too large for the prompt limit -> the most related entries only
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": 300}})
    messages, shown, whole = trainer._writer_messages(entries, [session], 2500)
    assert not whole and shown == 2
    assert "the 2 most related to the new session are shown" in messages[-1]["content"]


def test_judge_anchor_is_frozen_and_reports_drift():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps = 1
    trainer.judge_anchor_every = 5
    items = [(f"q{i}", "gold", "pred") for i in range(40)]
    trainer._collect_judge_anchor(items, [1.0] * 20 + [0.0] * 20)
    trainer.global_steps = 2
    trainer._collect_judge_anchor([("late", "g", "p")], [1.0])  # frozen after step 1
    assert len(trainer._judge_anchor["items"]) == 40
    trainer.global_steps = 4
    assert trainer._judge_anchor_metrics() == {}  # not a multiple of 5
    trainer.global_steps = 5
    trainer._self_judge_scores = lambda triples: [1.0] * len(triples)  # judge got lenient
    metrics = trainer._judge_anchor_metrics()
    assert metrics["memsp/judge_anchor/agreement"] == pytest.approx(0.5)
    assert metrics["memsp/judge_anchor/shift"] == pytest.approx(0.5)


def test_bootstrap_installs_the_sampled_seed_even_after_an_over_budget_write(tmp_path):
    from collections import Counter
    from omegaconf import OmegaConf

    trainer = object.__new__(MemSPRayTrainer)
    trainer._online_prefixes = {}
    trainer._online_prefix_coverage = {}
    trainer.prefix_refresh_bootstrap_max_attempts = 1
    trainer.prefix_refresh_challenger_attempts = 1
    trainer.prefix_refresh_contract_valid_floor = 0.0
    trainer.writer_temperature = 0.8
    trainer.training_session_cutoff = None
    trainer.stream_sessions = {"conv": [{"session_id": "s1", "timestamp": "d", "turns": []}]}
    trainer._validation_stream_ids = []
    trainer.global_steps = 0
    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(tmp_path / "ckpt")}})
    trainer.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: text.split())
    entry = {"id": "m1", "fact": "x", "source_sessions": [], "history": []}
    stats = {"contract_valid_rate": 0.9, "transaction_rejections": 2, "final_tokens": 10,
             "final_entries": 1, "retained_source_span_coverage": 0.5}
    trainer._run_prefix_refresh_candidates = lambda temperature, n: [
        ({"conv": {0: [entry]}}, Counter(), [], {"conv": stats})
    ]
    trainer.prefix_refresh_install_as_sampled = False
    with pytest.raises(RuntimeError, match="prefix bootstrap failed"):
        trainer._refresh_online_prefixes()
    trainer.prefix_refresh_install_as_sampled = True
    trainer._refresh_online_prefixes()
    assert trainer._online_prefixes["conv"][0][0]["id"] == "m1"
