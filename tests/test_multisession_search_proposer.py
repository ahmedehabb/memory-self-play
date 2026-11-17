"""Search proposer: one shown session + raw-history search, verified by gate V."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp.search_proposer import (
    QTYPE_TASK,
    SEARCH_PROPOSER_SYSTEM,
    build_search_proposer_row,
    choose_focus_session,
    SEARCH_FIRST_REMINDER,
    BOUND_SEARCH_REMINDER,
    SESSION_ONLY_QTYPES,
    SESSION_REMINDER,
    search_reminder,
    session_task,
    proposer_context_line,
    raw_history_seed,
    render_proposer_session,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _session(index, texts):
    return {
        "session_id": f"s{index}",
        "timestamp": f"{index} May 2023",
        "turns": [{"speaker": "Mia", "text": text} for text in texts],
    }


def test_v24_prompt_is_a_search_first_role_with_a_matching_demonstration():
    """v24: role with a search tool, told that other sessions exist and can only be searched,
    a search as the first step, the demonstration as earlier chat turns in the environment's
    own format, and the search-first reminder after the shown session (user message)."""
    for qtype in QTYPE_TASK:
        row = build_search_proposer_row(
            window_id="w", stream_id="conv", index=0, qtype=qtype,
            focus_text="[Session of Tuesday, 2 May 2023; 1 day after the previous session]\n[c1] Mia: I live in Paris.",
            focus_header=proposer_context_line(3, "4:00 pm on 3 May, 2023"), episode_id="store",
        )
        roles = [m["role"] for m in row["prompt"]]
        # v35: multi-hop shows two demonstration exchanges, the other kinds one
        n_pairs = 2 if qtype == "multi_hop" else 3  # v35: single-hop and temporal show three exchanges
        assert roles == ["system"] + ["user", "assistant"] * n_pairs + ["user"]
        system, user = row["prompt"][0]["content"], row["prompt"][-1]["content"]
        demo_user, demo_reply = row["prompt"][1]["content"], row["prompt"][2]["content"]
        for banned in ("CURRENT", "historical", "currently", "scoped", "before she moved", "nothing else"):
            assert banned not in system
        assert "End with one JSON object" in system
        assert demo_user.startswith("Asking date:") and "[Session " in demo_user
        assert demo_user.endswith(search_reminder(qtype))
        assert "<think>" not in demo_reply and "<tool_call>" not in demo_reply and '"evidence_ids"' in demo_reply
        if qtype in SESSION_ONLY_QTYPES:
            # v36 (round 38): single-hop and temporal ask about the shown session without searching
            assert session_task(qtype) in system and "<search>" not in system
            assert search_reminder(qtype) == SESSION_REMINDER and "<search>" not in demo_reply
            continue
        assert QTYPE_TASK[qtype] in system
        assert "search tool" in system and "you cannot see them" in system
        assert "after a short think, search before you choose the question" in system
        assert search_reminder(qtype) == SEARCH_FIRST_REMINDER
        # v31: the demonstration searches with the renderer's <search> tag and shows no think
        assert "<search>" in demo_reply and "<information>" in demo_reply
        assert demo_reply.index("<search>") < demo_reply.index('"question"')  # search first
        assert user.startswith("Asking date: Wednesday, 3 May 2023 (the end of the latest session; the conversation has 3")
        assert user.endswith(search_reminder(qtype))
        kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
        assert kwargs["episode_id"] == "store" and kwargs["multihop_proposer_search"]
        assert row["extra_info"]["need_tools_kwargs"] is True
    assert len(SEARCH_PROPOSER_SYSTEM.split()) < 260
    # A kind without a supported generation task is refused.
    with pytest.raises(ValueError):
        build_search_proposer_row(window_id="w", stream_id="c", index=0, qtype="adversarial",
                                  focus_text="", focus_header="", episode_id="x")

def test_seed_and_focus_rendering_keep_dates_and_provenance():
    spans = [
        {"span_id": "s0:1", "session_id": "s0", "timestamp": "1 May", "text": "Mia: I live in Paris."},
        {"span_id": "s2:1", "session_id": "s2", "timestamp": "9 July", "text": "Mia: We moved to Rome."},
    ]
    ops, labels = raw_history_seed(spans)
    assert [op["id"] for op in ops] == ["m1", "m2"]
    assert ops[1]["source_sessions"][0]["timestamp"] == "9 July"
    assert labels == {"m1": "s0:1", "m2": "s2:1"}
    # v24: one dated header (position, weekday, gap) and no per-turn date, as the writer sees it
    text, c_labels = render_proposer_session(
        spans[:1], position=4, n_sessions=9, timestamp="2:40 pm on 2 July, 2022",
        previous_timestamp="10:00 am on 21 June, 2022",
    )
    assert text.splitlines() == [
        "[Session of Saturday, 2 July 2022; 11 days after the previous session]",
        "[c1] Mia: I live in Paris.",
    ]
    assert c_labels == {"c1": "s0:1"}
    first, _ = render_proposer_session(spans[:1], position=1, n_sessions=9, timestamp="2 July, 2022")
    assert first.splitlines()[0] == "[Session of Saturday, 2 July 2022]"
    assert "Session 4" not in text and "of 9" not in text  # v27: no session numbers
    # 10-10: written from this session, asked at the end of the latest one -> the header says how long before
    older, _ = render_proposer_session(
        spans[:1], position=4, n_sessions=9, timestamp="2:40 pm on 2 July, 2022",
        previous_timestamp="10:00 am on 21 June, 2022", asking_timestamp="1:00 pm on 16 September, 2022",
    )
    assert older.splitlines()[0] == (
        "[Session of Saturday, 2 July 2022; 11 days after the previous session; 76 days before the asking date]"
    )
    latest, _ = render_proposer_session(
        spans[:1], position=9, n_sessions=9, timestamp="1:00 pm on 16 September, 2022",
        previous_timestamp="10:00 am on 9 September, 2022", asking_timestamp="1:00 pm on 16 September, 2022",
    )
    assert latest.splitlines()[0] == "[Session of Friday, 16 September 2022; 7 days after the previous session; the latest session]"


def test_proposer_demo_headers_state_the_asking_gap():
    """Every demonstration header states its real gap to the demonstration's own asking date, as the live
    renderer computes it."""
    import datetime
    import re

    from quarl.memsp.search_proposer import proposer_demonstration

    def day(text):
        return datetime.datetime.strptime(text.split(", ", 1)[1], "%d %B %Y").date()

    n = 0
    for qtype in ("single_hop", "temporal", "multi_hop"):
        for m in proposer_demonstration(qtype):
            asked = re.search(r"Asking date: ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4})", m["content"])
            for date, suffix in re.findall(r"\[Session of ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4})[^\]]*; ([^;\]]+)\]",
                                          m["content"]):
                gap = (day(asked.group(1)) - day(date)).days
                assert suffix == ("the latest session" if gap == 0 else f"{gap} days before the asking date"), (qtype, date)
                n += 1
    assert n >= 8


def _trainer():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace = "run"
    trainer.memory_namespace = "run"
    trainer.global_steps = 4
    trainer.data_seed = 1
    trainer.qprop_n = 3
    trainer.stage4_quota = {"single_hop": 1.0, "temporal": 1.0, "multi_hop": 1.0}
    trainer.qprop_temperature = 0.9
    trainer.terminal_proposer_in_episode_min_fraction = 0.5
    trainer.terminal_proposer_mode = "search"
    calls = []

    def mem(endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == "commit":
            return {"ok": True, "store_id": "a" * 32, "revision": 1}
        return {"ok": True}

    trainer._mem = mem
    trainer._prepare_solving_batch_from_data = lambda rows, **kw: rows
    trainer._generate_role_trajectories = lambda rows, timing, **kw: ("generated", rows, kw)
    return trainer, calls


def _episode():
    sessions = [
        _session(0, ["I live in Paris.", "I adopted a cat named Luna."]),
        _session(1, ["Work is busy."]),
        _session(2, ["We moved to Rome last week."]),
    ]
    return {
        "episode_id": "ep", "window_id": "conv::k2::exam2", "stream_id": "conv",
        "sessions": sessions, "session_ids": [s["session_id"] for s in sessions],
        "start_session_index": 0, "end_session_index": 2, "writer_start_session_index": 1,
    }


def test_search_proposer_seeds_one_store_and_builds_tasks():
    trainer, calls = _trainer()
    generated, tasks = trainer._propose_terminal_questions([_episode()], {})
    assert generated[0] == "generated" and generated[2]["phase"] == "qproposer_search"
    writes = [p for e, p in calls if e == "write"]
    assert len(writes) == 1 and len(writes[0]["entries"]) == 4  # every raw turn, one store
    assert [e for e, _ in calls] == ["reset", "write", "commit"]
    assert len(tasks) == 3
    for task in tasks:
        assert task["search_proposer"] and task["terminal_scope"]
        assert task["search_store"]["store_id"] == "a" * 32
        assert set(task["search_label_map"]) >= {"m1", "m2", "m3", "m4"}
        assert task["search_focus_labels"] and all(l.startswith("c") for l in task["search_focus_labels"])
        assert not task["terminal_full_history_spans"]  # no gate T in search mode
        assert task["distance_by_span"]["s0:1"] == 2 and task["distance_by_span"]["s2:1"] == 0


def _gate_trainer(responses, tasks, gate_v):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.search_proposer_gates = "outcome"  # these tests exercise gate V (the default is gate C, 10-10)
    trainer.run_namespace = "run"
    trainer.global_steps = 4
    trainer.data_seed = 1
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: list(responses))
    trainer.qprop_enable_gate_mh = False
    trainer.qprop_gate_a_hard_reject = True
    trainer.qprop_answer_form_hard_reject_qtypes = ()
    trainer.judge_workers = 2
    trainer.qprop_same_step_semantic_dedup = False
    resets = []
    trainer._mem = lambda endpoint, payload: resets.append((endpoint, payload)) or {"ok": True}
    trainer._solver_verify_gates_staged = lambda parsed, timing: (
        {k: {"passed": True} for k in parsed}, {}
    )
    seen = {}

    def verify(specs, timing):
        seen["specs"] = sorted(specs)
        return {k: {"passed": gate_v[k], "score": float(gate_v[k])} for k in specs}

    trainer._verify_full_history = verify
    batch = DataProto(batch=TensorDict({"responses": torch.zeros((len(responses), 2))},
                                       batch_size=[len(responses)]))
    return trainer, batch, seen, resets


def _final(question, answer, ids):
    return json.dumps({"question": question, "answer": answer, "evidence_ids": ids})


def test_gate_flow_parses_search_citations_and_applies_gate_v(monkeypatch):
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = tasks[:3]
    for task in tasks:
        task["qtype"] = "single_hop"
    info = json.dumps({"result": [{"id": "m4", "fact": "Mia: We moved to Rome last week.",
                                   "recorded_at": ["2 May 2023"], "history": []}]})
    searched = "<think>check</think><search>Mia moved</search><information>" + info + "</information>\n"
    shown_label = tasks[0]["search_focus_labels"][0]
    tasks = [dict(tasks[0]) for _ in range(4)]
    for task in tasks:  # deterministic shown session: c1 is the Paris turn s0:1
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
    responses = [
        searched + _final("Where does Mia live?", "Rome", ["c1", "m4"]),        # valid, gate V passes
        searched + _final("Is Mia busy at work?", "yes", ["c1", "m3"]),         # m3 never returned
        searched + _final("What is Mia's cat called?", "Luna", ["c1", "m4"]),   # gate V fails
        searched + _final("Where does Mia live?", "Rome", ["m4"]),              # not about the shown session
    ]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 2: False, 3: True})
    import quarl.memsp.live_proposer as lp

    def fake_gate(factory, sessions, stream_id, q, a, spans, qtype, rng, **kw):
        return {"valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None,
                "relabeled": False, "gates": {"A": kw.get("precomputed_gate_a")}}

    monkeypatch.setattr(lp, "gate_candidate", fake_gate)
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert cands[0]["valid"] and cands[0]["selected_evidence_ids"] == ["s0:1", "s2:1"]
    assert not cands[3]["valid"] and cands[3]["selection_stage"] == "not_about_shown_session"
    assert not cands[1]["valid"] and cands[1]["selection_stage"] == "unsearched_citation"
    assert not cands[2]["valid"] and cands[2]["reject_stage"] == "gate_V"
    assert seen["specs"] == [0, 2]
    assert cands[0]["search_calls"] == 1
    assert ("reset", {"episode_id": tasks[0]["search_store"]["episode_id"]}) in resets


def test_gate_v_searches_the_raw_store_and_scores_against_gold(monkeypatch):
    import quarl.trainer.ppo.memsp_ray_trainer as module

    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace, trainer.global_steps, trainer.data_seed = "run", 4, 1
    trainer.answer_reward_metric = "self_judge"
    trainer.verification_temperature = 0.6
    trainer.verification_rollout_n = 1
    trainer.qprop_verification_batch_size = 64
    seen = {}

    def assemble(records, questions, c, **kwargs):
        seen["records"] = records
        seen["force_search"] = kwargs.get("force_search")
        extras = [{"writer_idx": i, "q_idx": 0, "search_mode": 1} for i in range(len(records))]
        return SimpleNamespace(extras=extras), extras

    def generate(batch, timing, **kwargs):
        n = len(batch.extras)
        return DataProto(
            batch=TensorDict({"responses": torch.zeros((n, 2))}, batch_size=[n]),
            non_tensor_batch={"extra_info": np.asarray(batch.extras, dtype=object)},
        )

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = lambda gen: ([1.0, 0.0], 0)
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: ["a", "b"])
    monkeypatch.setattr(module, "extract_answer", lambda text: "Rome")
    monkeypatch.setattr(module, "solver_search_evidence_valid", lambda text, mode: True)
    specs = {
        3: {"q": "Where does Mia live?", "a": "Rome", "qtype": "single_hop",
            "search_store": {"episode_id": "store", "store_id": "b" * 32, "revision": 2}},
        7: {"q": "Where does Mia live?", "a": "Paris", "qtype": "single_hop",
            "search_store": {"episode_id": "store", "store_id": "b" * 32, "revision": 2}},
    }
    result = trainer._verify_full_history(specs, {})
    assert seen["force_search"] is True
    assert seen["records"][0]["episode_id"] == "store" and seen["records"][0]["store_id"] == "b" * 32
    assert result[3]["passed"] is True and result[7]["passed"] is False


def test_gate_v_draws_the_third_answer_only_on_a_split(monkeypatch):
    """v23: correct_majority over 3 samples; the third answer can change acceptance only after a
    1-1 split, so it is drawn only then (same accepted set, ~28% fewer gate rollouts)."""
    import quarl.trainer.ppo.memsp_ray_trainer as module

    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace, trainer.global_steps, trainer.data_seed = "run", 4, 1
    trainer.answer_reward_metric = "self_judge"
    trainer.verification_temperature = 0.6
    trainer.gate_v_samples = 3
    trainer.gate_v_rule = "correct_majority"
    trainer.qprop_verification_batch_size = 64
    plan = {"a": [1.0, 1.0], "b": [0.0, 0.0], "c": [1.0, 0.0, 1.0], "d": [0.0, 1.0, 0.0]}
    rounds = []

    def assemble(records, questions, c, **kwargs):
        extras = [{"writer_idx": i, "q": questions[i][0]["q"]} for i in range(len(records))]
        return SimpleNamespace(extras=extras), extras

    def generate(batch, timing, rollout_n=1, **kwargs):
        rows = [e for e in batch.extras for _ in range(rollout_n)]
        rounds.append((sorted(e["q"] for e in batch.extras), rollout_n))
        return DataProto(
            batch=TensorDict({"responses": torch.zeros((len(rows), 2))}, batch_size=[len(rows)]),
            non_tensor_batch={"extra_info": np.asarray(rows, dtype=object)},
        )

    def judge(gen):
        return [plan[e["q"]].pop(0) for e in gen.non_tensor_batch["extra_info"]], 0

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = judge
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: ["x"] * len(r))
    monkeypatch.setattr(module, "extract_answer", lambda text: "ans")
    monkeypatch.setattr(module, "search_contract_valid", lambda text: True)
    store = {"episode_id": "store", "store_id": "b" * 32, "revision": 2}
    specs = {i: {"q": q, "a": "g", "qtype": "single_hop", "search_store": store}
             for i, q in enumerate("abcd")}
    result = trainer._verify_full_history(specs, {})
    assert rounds == [(["a", "b", "c", "d"], 2), (["c", "d"], 1)]
    assert [result[i]["passed"] for i in range(4)] == [True, False, True, None]
    assert [result[i]["samples"] for i in range(4)] == [2, 2, 3, 3]
    assert all(not left for left in plan.values())


def test_identical_questions_in_one_exam_are_kept_once(monkeypatch):
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(2)]
    for task in tasks:
        task["qtype"] = "single_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
    responses = ["<think>x</think>" + _final("Where does Mia live?", "Paris", ["c1"]),
                 "<think>y</think>" + _final("Where does Mia live ?", "Paris", ["c1"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    cands = trainer2._gate_proposals(batch, tasks, {}, dedup_group_ids=["exam", "exam"])
    assert cands[0]["valid"] and not cands[1]["valid"]
    assert cands[1]["reject_stage"] == "duplicate_question"
    # 2026-10-08 (v23): the copy is settled before the gates; gate V runs once
    assert seen["specs"] == [0]
    assert cands[1]["duplicate_settled_before_gates"] is True
    assert cands[1]["question_norm"] == "where does mia live"


def test_exact_copies_are_never_gated_even_when_the_first_fails(monkeypatch):
    """v23: only the first copy of a question in one exam reaches gate V. A copy of a failed
    question stays a duplicate (it would earn the same 0); copies in another exam are gated."""
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(3)]
    for task in tasks:
        task["qtype"] = "single_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
    q = _final("What is Mia's cat called?", "Luna", ["c1"])
    responses = ["<think>x</think>" + q, "<think>y</think>" + q, "<think>z</think>" + q]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: False, 1: True, 2: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    cands = trainer2._gate_proposals(batch, tasks, {}, dedup_group_ids=["e1", "e1", "e2"])
    assert seen["specs"] == [0, 2]
    assert not cands[0]["valid"] and cands[0]["reject_stage"] == "gate_V"
    assert not cands[1]["valid"] and cands[1]["reject_stage"] == "duplicate_question"
    assert cands[1]["precomputed_verifier_outputs"]["V_full_history"] is None
    assert cands[2]["valid"]


def test_split_turn_windows_spread_over_the_session():
    from quarl.memsp.search_proposer import split_turn_windows
    assert split_turn_windows(21, 3) == [(1, 7), (8, 14), (15, 21)]
    assert split_turn_windows(5, 3) == [(1, 3), (2, 4), (3, 5)]  # short session: overlapping, distinct
    assert split_turn_windows(2, 3) == [(1, 2)] * 3                  # too short to split
    assert split_turn_windows(12, 1) == [(1, 12)]
    assert split_turn_windows(0, 2) == []
    windows = split_turn_windows(20, 8)
    assert len(set(windows)) == 8 and all(b - a + 1 == 3 for a, b in windows)
    assert windows[0][0] == 1 and windows[-1][1] == 20


def test_repeated_slots_of_one_session_get_their_own_turn_windows():
    """v23: 79% of single-hop/temporal slots shared a (kind, session) prompt with another
    slot of the same exam and produced exact repeats; each repeat now gets its own stretch."""
    trainer, calls = _trainer()
    trainer.qprop_n = 4
    trainer.stage4_quota = {"single_hop": 1.0}
    long_session = _session(0, [f"Line {i} about Mia." for i in range(1, 13)])
    episode = {
        "episode_id": "ep", "window_id": "conv::k0::exam0", "stream_id": "conv",
        "sessions": [long_session], "session_ids": ["s0"],
        "start_session_index": 0, "end_session_index": 0, "writer_start_session_index": 0,
    }
    (_tag, rows, _kw), tasks = trainer._propose_terminal_questions([episode], {})
    windows = [tuple(task["search_focus_window"]) for task in tasks]
    assert sorted(windows) == [(1, 3), (4, 6), (7, 9), (10, 12)]
    for row, (first, last) in zip(rows, windows):
        assert f"turns c{first} to c{last} above" in row["prompt"][-1]["content"]
    # a lone slot per session keeps the plain prompt
    trainer.qprop_n = 3
    (_tag, rows, _kw), tasks = trainer._propose_terminal_questions([_episode()], {})
    singles = [t for t in tasks if t["qtype"] in ("single_hop", "temporal")]
    assert all(task["search_focus_window"] is None for task in singles)
    assert all("above. If nothing there fits" not in row["prompt"][-1]["content"] for row in rows)


def test_outcome_gates_skip_the_rubric_gates_and_let_gate_v_decide(monkeypatch):
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(2)]
    for task in tasks:
        task["qtype"] = "single_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
    responses = ["<think>x</think>" + _final("Where did Mia live first?", "Paris", ["c1"]),
                 "<think>y</think>" + _final("What is Mia's cat called?", "Luna", ["c1"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: False})
    trainer2.search_proposer_gates = "outcome"
    trainer2.qprop_enable_gate_mh = True
    staged = {}
    trainer2._solver_verify_gates_staged = lambda parsed, timing: (
        staged.setdefault("parsed", dict(parsed)) and ({}, {}) or ({}, {}))
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda *a, **k: pytest.fail("no rubric gate expected"))
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert staged["parsed"] == {}  # gate A / MH never run for search candidates
    assert seen["specs"] == [0, 1]  # gate V runs for every parsed candidate
    assert cands[0]["valid"] and cands[0]["evidence_source"] == "proposer_citation"
    assert not cands[1]["valid"] and cands[1]["reject_stage"] == "gate_V"


def test_gate_v_correct_majority_passes_fails_and_leaves_splits_inconclusive(monkeypatch):
    import quarl.trainer.ppo.memsp_ray_trainer as module

    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace, trainer.global_steps, trainer.data_seed = "run", 4, 1
    trainer.answer_reward_metric = "self_judge"
    trainer.verification_temperature = 0.6
    trainer.verification_rollout_n = 1
    trainer.gate_v_samples = 3
    trainer.gate_v_rule = "correct_majority"
    trainer.qprop_verification_batch_size = 64
    seen = {}

    def assemble(records, questions, c, **kwargs):
        extras = [{"writer_idx": i, "q_idx": 0, "search_mode": 1} for i in range(len(records))]
        return SimpleNamespace(extras=extras), extras

    def generate(batch, timing, **kwargs):
        seen.setdefault("rollout_n", []).append(kwargs.get("rollout_n"))
        extras = [e for e in batch.extras for _ in range(kwargs["rollout_n"])]
        n = len(extras)
        return DataProto(
            batch=TensorDict({"responses": torch.zeros((n, 2))}, batch_size=[n]),
            non_tensor_batch={"extra_info": np.asarray(extras, dtype=object)},
        )

    # v23 staged sampling: two answers each, a third only after a 1-1 split.
    # candidate 0: CORRECT x2 -> pass; 1: CORRECT + PARTIAL, third INCORRECT -> split (1 of 3);
    # 2: PARTIAL x2 -> fail (PARTIAL never counts as CORRECT under this rule)
    calls = [[1.0, 1.0, 1.0, 0.5, 0.5, 0.5], [0.0]]
    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    trainer._precompute_solver_answer_judges = lambda gen: (calls.pop(0), 0)
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: ["x"] * len(r))
    monkeypatch.setattr(module, "extract_answer", lambda text: "answer")
    store = {"episode_id": "store", "store_id": "b" * 32, "revision": 2}
    specs = {k: {"q": f"q{k}", "a": "a", "qtype": "single_hop", "search_store": store} for k in range(3)}
    result = trainer._verify_full_history(specs, {})
    assert seen["rollout_n"] == [2, 1]
    assert result[0]["passed"] is True
    assert result[1]["passed"] is None and result[1]["samples"] == 3
    assert result[2]["passed"] is False  # PARTIAL never passes under this rule


def test_split_gate_v_verdict_is_excluded_not_penalised(monkeypatch):
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(2)]
    for task in tasks:
        task["qtype"] = "single_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
    responses = ["<think>x</think>" + _final("Where did Mia live first?", "Paris", ["c1"]),
                 "<think>y</think>" + _final("What is Mia's cat called?", "Luna", ["c1"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: True})
    trainer2._verify_full_history = lambda specs, timing: {
        0: {"passed": True, "score": 1.0}, 1: {"passed": None, "score": 1 / 3}}
    trainer2.search_proposer_gates = "outcome"
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda *a, **k: pytest.fail("no rubric gate expected"))
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert cands[0]["valid"]
    assert not cands[1]["valid"] and cands[1]["verification_inconclusive"] is True
    assert cands[1]["selection_stage"] == "gate_V_verification_inconclusive"
    assert cands[1].get("reject_stage") is None


def test_task_lines_target_each_kind_s_offline_failures():
    """v28: each kind's instruction names the failure it produced offline."""
    from quarl.memsp.search_proposer import QTYPE_TASK, build_search_proposer_row, proposer_demonstration
    multi = QTYPE_TASK["multi_hop"]
    # v35 (bench v8 rounds 23-31): the order of a person's events, each dated in a different session; the
    # other events are found by searching; no dates in the question; only events that happened
    assert "came first" in multi and "told in different sessions" in multi and "by searching" in multi
    assert "without its date" in multi and "not plans or wishes" in multi and "m-id" in multi
    assert "never about the conversation" in multi
    demo = proposer_demonstration("multi_hop")
    assert [m["role"] for m in demo] == ["user", "assistant", "user", "assistant"]
    assert '"evidence_ids": ["c1", "m18"]' in demo[1]["content"]  # the shown session + one found by search
    # the second exchange: the session tells two events; one of them is paired with another session's event
    assert "both told in this session" in demo[3]["content"] and '"evidence_ids": ["c1", "m15"]' in demo[3]["content"]
    row = build_search_proposer_row(window_id="w", stream_id="s", index=0, qtype="multi_hop",
                                    focus_text="[Session of d]\n[c1] A: x", focus_header="",
                                    episode_id="e")
    assert multi in row["prompt"][0]["content"]
    assert row["prompt"][-1]["content"].startswith("[Session of d]\n[c1] A: x")
    temporal = QTYPE_TASK["temporal"]
    assert "Do not work out weekdays or count days" in temporal
    assert "not the asking date" in temporal
    assert "'last Friday' -> 'the Friday before 7 March 2023'" in temporal
    assert "not when it was mentioned" in temporal
    single = QTYPE_TASK["single_hop"]
    assert "never about the conversation" in single and "exactly one right answer" in single
    assert '"evidence_ids": ["c1"]' in proposer_demonstration("single_hop")[1]["content"]  # one session

def test_gate_v_rows_search_the_raw_store_with_the_proposer_recall_budget():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.solver_search_threshold = 0
    trainer.solver_question_type_hint = False
    trainer._prepare_solving_batch_from_data = lambda rows: rows
    record = {"episode_id": "store", "store_id": "b" * 32, "revision": 2, "memory_text": "",
              "raw_store": True}
    _batch, rows = trainer._assemble_solver_branches(
        [record], [[{"q": "Where does Mia live?", "a": "Rome", "qtype": "single_hop"}]], [[1]],
        force_search=True)
    kwargs = rows[0]["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
    assert kwargs["multihop_proposer_search"] is True
    _batch, rows = trainer._assemble_solver_branches(
        [{**record, "raw_store": False}], [[{"q": "Where does Mia live?", "a": "Rome", "qtype": "single_hop"}]],
        [[1]], force_search=True)
    assert "multihop_proposer_search" not in rows[0]["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]


def test_stratified_focus_sessions_cover_every_written_session_first():
    from quarl.memsp.search_proposer import stratified_focus_sessions
    for seed in range(50):
        focus = stratified_focus_sessions(20, 16, writer_start=12, in_episode_prob=1.0,
                                          rng=random.Random(seed))
        assert set(focus) == set(range(12, 20))  # 8 written sessions, each covered
        assert max(focus.count(i) for i in set(focus)) == 2
        full = stratified_focus_sessions(30, 16, writer_start=0, in_episode_prob=1.0,
                                         rng=random.Random(seed))
        assert len(set(full)) == 16  # no repeats before every session had a slot


def test_single_hop_task_line_is_selected_by_config():
    from quarl.memsp import search_proposer as sp
    from quarl.memsp.search_proposer import build_search_proposer_row

    assert sp.QTYPE_TASK["single_hop"] == sp.SINGLE_HOP_TASKS["scope"]
    old = sp.QTYPE_TASK["single_hop"]
    try:
        sp.QTYPE_TASK["single_hop"] = sp.SINGLE_HOP_TASKS["fact"]
        row = build_search_proposer_row(window_id="w", stream_id="s", index=0, qtype="single_hop",
                                        focus_text="[c1 | d] A: x", focus_header="Session of d:",
                                        episode_id="e")
        assert "one fact about a person" in row["prompt"][0]["content"]
    finally:
        sp.QTYPE_TASK["single_hop"] = old


def test_proposer_uses_the_renderers_search_tag_and_demonstrations_show_no_think():
    """v31: the trainer renders prompts with QuarkChatTemplate (no Qwen tool block), so <tool_call>
    was defined only by the demonstration and 46-72% of live outputs were bare JSON calls. One
    syntax, the renderer's <search> tag, in the instructions, every demonstration and the reminder;
    the search comes after the think and each result is read in plain text before the JSON.
    Demonstrations show no think block: a scripted one-line think there made the model empty its own."""
    from quarl.memsp import search_proposer as sp

    for qtype in sp.QTYPE_TASK:
        if qtype in sp.SESSION_ONLY_QTYPES:
            continue  # v36: no search for single-hop and temporal
        system = sp.proposer_system(qtype)
        assert "between <search> and </search>" in system and "<tool_call>" not in system
        # v33: no placeholder inside the tag (it was echoed back as the query)
        assert "<search>a short query</search>" not in system and "<search>query</search>" not in system
        assert "After each result, say in a sentence what it shows" in system
        replies = [m["content"] for m in sp.proposer_demonstration(qtype) if m["role"] == "assistant"]
        for reply in replies:
            assert reply.startswith("<search>") and reply.count("<search>") == 1
            assert "<think>" not in reply and "<tool_call>" not in reply
            assert reply.index("</information>") < reply.index('{"question"')
            reading = reply.split("</information>")[1].split('{"question"')[0].strip()
            assert len(reading) > 20  # the result is read in plain text before the JSON
    assert "between <search> and </search>" in sp.SEARCH_FIRST_REMINDER
    assert "<search>query</search>" not in sp.SEARCH_FIRST_REMINDER

def test_search_proposer_shows_one_dated_session_to_every_slot():
    """v24: every kind is shown ONE session with its position, weekday and gap, after the
    asking-date line; multi-hop finds its other sessions by searching (v17-v23 showed two)."""
    trainer = object.__new__(MemSPRayTrainer)
    trainer.stage4_quota = {"single_hop": 0.5, "temporal": 0.25, "multi_hop": 0.25}
    trainer.run_namespace = "ns"
    trainer.global_steps = 3
    trainer.data_seed = 1
    trainer.qprop_n = 8
    trainer.qprop_temperature = 0.9
    trainer.terminal_proposer_in_episode_min_fraction = 1.0
    trainer._mem = lambda op, payload: {"ok": True, "store_id": "x", "revision": 1}
    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = lambda batch, timing, **kw: batch
    topics = ["boat sailing race", "painting a fox", "cooking soup", "boat sailing repair", "garden roses"]
    sessions = [
        {"session_id": f"s{i}", "timestamp": f"10:00 am on {i + 1} May, 2023",
         "turns": [{"speaker": "Ana", "text": f"I talked about {topic} today."},
                   {"speaker": "Ben", "text": f"Tell me more about {topic}."}]}
        for i, topic in enumerate(topics)
    ]
    episode = {"sessions": sessions, "window_id": "w", "stream_id": "conv", "episode_id": "ep",
               "end_session_index": 4, "writer_start_session_index": 0}
    rows, tasks = trainer._propose_terminal_questions_search([episode], {})
    assert len(rows) == len(tasks) == 8
    assert any(task["qtype"] == "multi_hop" for task in tasks)
    for row, task in zip(rows, tasks):
        assert len(task["sessions"]) == 1 and task["search_related_session_index"] is None
        user = row["prompt"][-1]["content"]
        assert user.startswith("Asking date: Friday, 5 May 2023 (the end of the latest session;")
        from quarl.memsp.search_proposer import session_day
        k = task["search_focus_session_index"]
        assert f"[Session of {session_day(sessions[k]['timestamp'])}" in user
        assert user.count("[Session of ") == 1 and " of 5 —" not in user
        assert "[c1] Ana: I talked about" in user and "| 10:00 am" not in user
        labels = {task["search_label_map"][label] for label in task["search_focus_labels"]}
        assert {span_id.split(":")[0] for span_id in labels} == {task["sessions"][0]["session_id"]}
        # v26: the shown session's raw-store ids are hidden from the proposer's own searches
        hidden = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]["hidden_entry_ids"]
        assert {task["search_label_map"][m] for m in hidden} == labels


def test_one_session_multi_hop_candidate_is_gated_as_single_hop_data(monkeypatch):
    """v30: a multi-hop slot whose citations are all in the shown session is not rejected: it is
    gated as a single-hop question (kept as role data) and marked for no proposer credit."""
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(2)]
    for task in tasks:
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1", "c2": "s0:2"}
        task["search_focus_labels"] = ["c1", "c2"]
    tasks[0]["qtype"] = "multi_hop"
    tasks[1]["qtype"] = "single_hop"
    responses = ["<think>x</think>" + _final("Where did Mia live first?", "Paris", ["c1", "c2"]),
                 "<think>y</think>" + _final("What is Mia's cat called?", "Luna", ["c1"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert seen["specs"] == [0, 1]  # both gated
    assert cands[0]["valid"] and cands[0]["qtype"] == "single_hop"
    assert cands[0]["relabeled"] is True and cands[0]["relabeled_from"] == "multi_hop"
    assert cands[0]["slot_qtype"] == "multi_hop" and cands[0]["proposer_credit"] is False
    assert "proposer_credit" not in cands[1] and cands[1]["qtype"] == "single_hop"


def test_one_hop_answerable_multi_hop_becomes_single_hop_data_credited_from_that_hop(monkeypatch):
    """v30/v31, per hop 2026-10-12: an accepted multi-hop question that ONE hop answers alone (a reader
    given that cited turn's session without the other cited turns) is relabelled single-hop: its
    evidence (the writer-credit window) keeps only that turn, and the proposer earns no multi-hop
    credit; a question that needs both hops is untouched."""
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(3)]
    info = json.dumps({"result": [{"id": "m4", "fact": "Mia: We moved to Rome last week.",
                                   "recorded_at": ["2 May 2023"], "history": []}]})
    searched = "<think>check</think><search>Mia moved</search><information>" + info + "</information>\n"
    for task in tasks:
        task["qtype"] = "multi_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
        task["context_spans"] = [{"span_id": "s0:1", "session_id": "s0", "timestamp": "1 May 2023",
                                  "text": "Mia: I live in Paris."}]
    responses = [searched + _final("Where did Mia live before moving to Rome?", "Paris", ["c1", "m4"]),
                 searched + _final("Which city did Mia move to from Paris?", "Rome", ["c1", "m4"]),
                 searched + _final("Where did Mia move last week?", "Rome", ["c1", "m4"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: True, 2: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    trainer2.multihop_one_session_check = True

    def one_hop(specs, results, timing):
        assert all(specs[k]["shown_spans"][0]["span_id"] == "s0:1" for k in specs)
        # the other cited session (s2) is given whole, and only it
        assert all({str(x["session_id"]) for x in specs[k]["other_session_spans"]} == {"s2"} for k in specs)
        assert all([str(x["span_id"]) for x in specs[k]["spans"]] == ["s0:1", "s2:1"] for k in specs)

        def hop(span_id, answerable):
            # 2026-10-13: a hop answers alone on a MAJORITY of CORRECT readers (2 of 3)
            return {"hop": span_id, "session_id": span_id.split(":")[0], "shown": span_id == "s0:1",
                    "answerable": answerable, "scores": [1.0 if answerable else 0.0, 1.0 if answerable else 0.0, 0.0]}
        results[0]["one_hop"] = [hop("s0:1", True), hop("s2:1", False)]
        results[1]["one_hop"] = [hop("s0:1", False), hop("s2:1", False)]
        results[2]["one_hop"] = [hop("s0:1", False), hop("s2:1", True)]

    trainer2._multihop_one_hop_check = one_hop
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert cands[0]["valid"] and cands[0]["qtype"] == "single_hop" and cands[0]["proposer_credit"] is False
    assert cands[0]["slot_qtype"] == "multi_hop" and cands[0]["selected_evidence_ids"] == ["s0:1"]
    assert cands[0]["cited_evidence_ids_before_relabel"] == ["s0:1", "s2:1"]
    assert cands[0]["relabel_reason"] == "answerable_from_one_hop"
    assert cands[0]["relabel_hop"] == {"span_id": "s0:1", "session_id": "s0", "shown": True}
    assert cands[1]["valid"] and cands[1]["qtype"] == "multi_hop" and "proposer_credit" not in cands[1]
    assert cands[1]["selected_evidence_ids"] == ["s0:1", "s2:1"]
    assert cands[2]["valid"] and cands[2]["qtype"] == "single_hop" and cands[2]["proposer_credit"] is False
    assert cands[2]["relabel_hop"]["span_id"] == "s2:1" and cands[2]["relabel_hop"]["shown"] is False
    assert cands[2]["selected_evidence_ids"] == ["s2:1"]


def test_one_hop_relabel_needs_a_majority_and_rejects_choice_questions(monkeypatch):
    """2026-10-13 (ms20 steps 10-13, 2,307 accepted questions): the one-hop check relabelled a
    multi-hop question whenever ANY of a hop's 3 readers was CORRECT; training multi-hop questions
    are binary "Which came first, A or B?", so a guess relabelled 17% of the exam as one-sided order
    questions (solver 0.83, chance 0.5; half name an event absent from the cited evidence).
    (a) 1 of 3 CORRECT no longer relabels, 2 of 3 does; (b) a CHOICE question one hop answers is
    rejected (gate_MH1H_choice_one_hop, invalid reward, counted as rejected), a non-choice one is
    relabelled; the threshold is memsp.multi_session.one_hop_relabel_min_correct."""
    from quarl.trainer.ppo.memsp_ray_trainer import question_funnel_metrics

    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(4)]
    info = json.dumps({"result": [{"id": "m4", "fact": "Mia: We moved to Rome last week.",
                                   "recorded_at": ["2 May 2023"], "history": []}]})
    searched = "<think>check</think><search>Mia moved</search><information>" + info + "</information>\n"
    for task in tasks:
        task["qtype"] = "multi_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1"}
        task["search_focus_labels"] = ["c1"]
        task["context_spans"] = [{"span_id": "s0:1", "session_id": "s0", "timestamp": "1 May 2023",
                                  "text": "Mia: I live in Paris."}]
    choice = "Which came first, Mia's move to Rome or her living in Paris?"
    responses = [searched + _final("Where did Mia live before moving to Rome?", "Paris", ["c1", "m4"]),  # 1 of 3
                 searched + _final("Where did Mia live before Rome?", "Paris", ["c1", "m4"]),             # 2 of 3
                 searched + _final(choice, "her living in Paris", ["c1", "m4"]),                          # choice, 3 of 3
                 searched + _final("Which came first, Rome or Paris for Mia?", "Paris", ["c1", "m4"])]    # choice, 1 of 3
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {k: True for k in range(4)})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    trainer2.multihop_one_session_check = True
    trainer2.one_hop_relabel_min_correct = 2

    def one_hop(specs, results, timing):
        def hop(span_id, scores):
            return {"hop": span_id, "session_id": span_id.split(":")[0], "shown": span_id == "s0:1",
                    "answerable": any(s >= 1.0 for s in scores), "scores": scores}
        results[0]["one_hop"] = [hop("s0:1", [1.0, 0.0, 0.0]), hop("s2:1", [0.0, 0.0, 0.0])]
        results[1]["one_hop"] = [hop("s0:1", [1.0, 0.0, 1.0]), hop("s2:1", [0.0, 0.0, 0.0])]
        results[2]["one_hop"] = [hop("s0:1", [0.0, 0.0, 0.0]), hop("s2:1", [1.0, 1.0, 1.0])]
        results[3]["one_hop"] = [hop("s0:1", [0.0, 1.0, 0.0]), hop("s2:1", [0.0, 0.0, 0.0])]

    trainer2._multihop_one_hop_check = one_hop
    cands = trainer2._gate_proposals(batch, tasks, {})
    # (a) one guess of three keeps the multi-hop label; a majority relabels (non-choice question)
    assert cands[0]["valid"] and cands[0]["qtype"] == "multi_hop" and not cands[0].get("relabeled")
    assert cands[0]["selected_evidence_ids"] == ["s0:1", "s2:1"] and "proposer_credit" not in cands[0]
    assert cands[1]["valid"] and cands[1]["qtype"] == "single_hop" and cands[1]["relabeled"] is True
    assert cands[1]["relabel_reason"] == "answerable_from_one_hop" and cands[1]["selected_evidence_ids"] == ["s0:1"]
    # (b) a choice question one hop answers is rejected, never single-hop data
    assert cands[2]["valid"] is False and cands[2]["reject_stage"] == "gate_MH1H_choice_one_hop"
    assert cands[2]["quality_rejected"] is True and cands[2]["proposer_credit"] is False
    assert not cands[2].get("relabeled") and cands[2]["qtype"] == "multi_hop" and cands[2]["slot_qtype"] == "multi_hop"
    assert cands[2]["one_hop_answered_by"] == {"span_id": "s2:1", "session_id": "s2", "shown": False, "correct": 3}
    assert cands[2]["choice_options"] == 2 and cands[2].get("selection_stage") is None
    # a choice question only ONE reader answered is still multi-hop (no verdict, nothing to reject)
    assert cands[3]["valid"] and cands[3]["qtype"] == "multi_hop" and not cands[3].get("relabeled")
    # the reject stage is counted like any other gate rejection
    funnel = question_funnel_metrics(cands)
    assert funnel["qprop/funnel/reject_gate_MH1H_choice_one_hop_count"] == 1.0
    assert funnel["qprop/funnel/valid_rate"] == 0.75


def test_all_in_shown_session_salvage_rejects_choice_questions(monkeypatch):
    """2026-10-13: the v30 salvage (every citation in the shown session -> single-hop data) fed the
    same junk: all 181 salvaged questions in ms20 steps 10-13 were "Which came first" choices. A choice
    question is rejected before gating (gate_MH1H_choice_one_hop); a non-choice one is still salvaged."""
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0]) for _ in range(2)]
    for task in tasks:
        task["qtype"] = "multi_hop"
        task["search_label_map"] = {**task["search_label_map"], "c1": "s0:1", "c2": "s0:2"}
        task["search_focus_labels"] = ["c1", "c2"]
    responses = ["<think>x</think>" + _final("Which came first, Mia living in Paris or adopting Luna?",
                                             "living in Paris", ["c1", "c2"]),
                 "<think>y</think>" + _final("Where did Mia live first?", "Paris", ["c1", "c2"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True, 1: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert seen["specs"] == [1]  # the choice question never reaches the gates
    assert cands[0]["valid"] is False and cands[0]["reject_stage"] == "gate_MH1H_choice_one_hop"
    assert cands[0]["quality_rejected"] is True and cands[0]["proposer_credit"] is False
    assert cands[0]["qtype"] == "multi_hop" and cands[0]["relabeled"] is False and cands[0]["slot_qtype"] == "multi_hop"
    assert cands[0]["choice_options"] == 2 and cands[0]["selection_stage"] is None
    assert cands[1]["valid"] and cands[1]["qtype"] == "single_hop" and cands[1]["relabeled"] is True
    assert cands[1]["proposer_credit"] is False


def test_v32_photo_lines_are_explained_and_the_temporal_demo_picks_a_turn_that_says_when():
    """v32: the proposer is told a '[shared photo: ...]' line is an automatic picture description, every
    demonstration session carries one and still asks about what was said (photo questions 16.8% -> 8.2%);
    the temporal demonstration's first event does not say when, and its reading line says so before asking
    about the turn that does (session-date golds 7.8% -> 5.0%)."""
    from quarl.memsp import search_proposer as sp

    for qtype in sp.QTYPE_TASK:
        system = sp.proposer_system(qtype)
        assert "is an automatic description of a picture someone shared" in system
        demo = [m["content"] for m in sp.proposer_demonstration(qtype)]
        users, replies = demo[0::2], demo[1::2]
        # v35: several exchanges per kind; at least one demonstration session carries a caption
        assert sum(u.count("[shared photo: ") for u in users) >= 1
        for demo_reply in replies:
            question = demo_reply[demo_reply.index('{"question"'):]
            assert "photo" not in question and "picture" not in question
    demo_user, demo_reply = (m["content"] for m in sp.proposer_demonstration("temporal")[:2])
    assert "[c1] Teodor: I finally sold my old bike!" in demo_user
    assert "c1 does not say when" in demo_reply and '"evidence_ids": ["c3"]' in demo_reply


def test_one_citation_multi_hop_candidate_is_salvaged_not_parse_rejected(monkeypatch):
    """v33: a search-proposer multi-hop candidate that cites ONE turn of the shown session reaches the
    salvage (single-hop data, no proposer credit); the parser's two-citation minimum used to discard it."""
    trainer, calls = _trainer()
    _gen, tasks = trainer._propose_terminal_questions([_episode()], {})
    tasks = [dict(tasks[0])]
    tasks[0]["search_label_map"] = {**tasks[0]["search_label_map"], "c1": "s0:1"}
    tasks[0]["search_focus_labels"] = ["c1"]
    tasks[0]["qtype"] = "multi_hop"
    responses = ["<think>x</think>" + _final("Where did Mia live first?", "Paris", ["c1"])]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {0: True})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda factory, sessions, stream_id, q, a, spans, qtype, rng, **kw: {
        "valid": True, "q": q, "a": a, "qtype": qtype, "reject_stage": None, "relabeled": False, "gates": {}})
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert seen["specs"] == [0]
    assert cands[0]["valid"] and cands[0]["qtype"] == "single_hop" and cands[0]["proposer_credit"] is False
    assert cands[0]["relabeled_from"] == "multi_hop"


def test_v35_forms_tied_to_one_event_and_searches_with_the_real_thing():
    """v35 (qgen_bench_v8 rounds 33-34): single-hop allows a feeling, reason or list tied to one event; temporal
    allows the time given and the event asked; both search with the specific thing in the turns' own words and
    carry the no-turn-id / third-person note; multi-hop keeps the general search target."""
    from quarl.memsp import search_proposer as sp

    single, temporal = sp.QTYPE_TASK["single_hop"], sp.QTYPE_TASK["temporal"]
    assert "how they felt about it or why they did it when the turn says so" in single
    assert "that is not tied to one event" in single and "all of them as the session names them" in single
    assert "name the time and ask what the person did then" not in temporal and "a season for 'last summer'" in temporal  # 10-14: "What did X do on <date>" was 10% of temporal, CORRECT 0.16, 0% of validation
    for qtype in ("single_hop", "temporal"):
        system = sp.proposer_system(qtype)
        # v36: no search at all for these kinds (round 38 NS); the forms and the answer note stay
        assert "<search>" not in system and sp.ANSWER_NOTE in system
        assert "You are shown one session of the conversation." in system
        replies = [m["content"] for m in sp.proposer_demonstration(qtype) if m["role"] == "assistant"]
        assert len(replies) == 3 and all("<search>" not in r for r in replies)
    multi = sp.proposer_system("multi_hop")
    assert sp.GENERAL_SEARCH_TARGET in multi and sp.BOUND_SEARCH_TARGET not in multi and sp.ANSWER_NOTE not in multi
    single_replies = " ".join(m["content"] for m in sp.proposer_demonstration("single_hop"))
    assert '"answer": "on top of the world"' in single_replies
    assert '"answer": "tomatoes, basil and a little lemon tree"' in single_replies
    temporal_replies = " ".join(m["content"] for m in sp.proposer_demonstration("temporal"))
    assert '"answer": "the summer of 2021"' in temporal_replies
    assert '"question": "When did Teodor pass his driving test?", "answer": "7 March 2022"' in temporal_replies


def test_no_temporal_example_gives_the_date_and_asks_for_the_event():
    """10-16 (m2 s30 diagnosis; qgen_bench_v11 run1): validation temporal is 87% "when" questions with date golds.
    Every temporal example, in the session-only and the search form, names the event and asks when; none names a
    time in the question ("What did Teodor do on 7 March 2022?" was the last one), every gold is a time, and the task
    text no longer speaks of "a question about when" as if other forms were asked."""
    import re

    from quarl.memsp import search_proposer as sp

    months = ("january|february|march|april|may|june|july|august|september|october|november|december|"
              "monday|tuesday|wednesday|thursday|friday|saturday|sunday|yesterday|today|week|weekend|month|year|"
              "summer|winter|spring|autumn")
    time_word = re.compile(rf"\b({months})\b|\b(19|20)\d\d\b|\d", re.I)
    session_pairs = sp.proposer_demonstration("temporal")
    search_replies = [assistant for _user, assistant in sp._DEMOS["temporal"]]
    replies = [m["content"] for m in session_pairs if m["role"] == "assistant"] + search_replies
    assert len(replies) == 6
    for reply in replies:
        final = json.loads(reply[reply.index('{"question"'):])
        assert final["question"].startswith("When "), final
        assert not time_word.search(final["question"]), final
        assert time_word.search(final["answer"]), final
    assert set(sp._SESSION_READINGS) >= {json.loads(r[r.index('{"question"'):])["question"] for r in search_replies}
    task = sp.QTYPE_TASK["temporal"]
    assert "ask when it happens" in task and "For a question about when" not in task
    assert "For a question about when" not in sp.proposer_system("temporal")


def test_unpinned_relative_time_contract():
    """10-10 format contract: a time phrase copied from a turn said before the asking date is wrong when the
    question is asked (bench rounds 41-46: 14% of single-hop, unfixable by prompts), unless a date pins it."""
    from quarl.memsp.search_proposer import unpinned_relative_time

    asked, older, latest = "6:00 pm on 6 August, 2022", ["2:10 pm on 23 June, 2022"], ["6:00 pm on 6 August, 2022"]
    assert unpinned_relative_time("What did Joan buy yesterday?", asked, older) == "yesterday"
    assert unpinned_relative_time("What did Sara attend last weekend?", asked, older) == "last weekend"
    assert unpinned_relative_time("What is Charlie currently restoring?", asked, older) == "currently"
    assert unpinned_relative_time("Where is Molly planning to go next month?", asked, older) == "next month"
    assert unpinned_relative_time("What did Tom find two weeks ago?", asked, older) == "two weeks ago"
    # pinned to a date (LoCoMo's form), said on the asking day, or no time phrase: kept
    assert unpinned_relative_time("What did Steven buy last Monday before 16 July 2022?", asked, older) == ""
    assert unpinned_relative_time("What did Joan buy yesterday?", asked, latest) == ""
    assert unpinned_relative_time("Who did Ilse build the treehouse for?", asked, older) == ""
    # multi-hop: any cited turn said before the asking date counts
    assert unpinned_relative_time("Which came first, X's trip or the race last Friday?", asked, latest + older)
    # no dates known: nothing to judge
    assert unpinned_relative_time("What did Joan buy yesterday?", "", older) == ""


def test_trainer_applies_the_relative_time_contract():
    from quarl.trainer.ppo import memsp_ray_trainer as T
    src = open(T.__file__).read()
    assert 'selection_stage = "unpinned_relative_time"' in src
    assert "and not relative_time" in src  # never salvaged into single-hop data


def test_retention_window_override_gives_every_slot_its_session_and_turn_window():
    # 2026-11-17 retention exam: slots are single-hop, shown the edited entry's session with its turn window
    trainer, _calls = _trainer()
    episode = {
        **_episode(),
        "proposer_slots_override": 8,
        "proposer_qtype_quota_override": {"single_hop": 1.0},
        "proposer_window_override": [[0, 1, 2], [2, 1, 1]],
        "proposer_no_refill": True,
    }
    generated, tasks = trainer._propose_terminal_questions([episode], {})
    assert len(tasks) == 8 and {task["qtype"] for task in tasks} == {"single_hop"}
    assert [task["search_focus_session_index"] for task in tasks] == [0, 2] * 4
    assert [task["search_focus_window"] for task in tasks] == [[1, 2], [1, 1]] * 4
    users = [row["prompt"][-1]["content"] for row in generated[1]]
    assert "turns c1 to c2" in users[0] and "turns c1 to c1" in users[1]
    assert trainer._terminal_accepted_quota(episode) == 0


def test_order_slots_list_dated_turns_of_other_sessions_and_may_cite_them():
    trainer, _calls = _trainer()
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.order_dated_candidates = 4
    generated, tasks = trainer._propose_terminal_questions([_episode()], {})
    shown_any = False
    for row, task in zip(generated[1], tasks):
        user = row["prompt"][-1]["content"]
        shown = task.get("env_shown_m_labels") or []
        if shown:
            shown_any = True
            assert "found for you" in user and all(f'"{label}"' in user for label in shown)
            # never a turn of the session the slot is shown
            focus_session = task["sessions"][0]["session_id"]
            assert all(not task["search_label_map"][label].startswith(focus_session + ":") for label in shown)
    assert shown_any  # "We moved to Rome last week." is a dated turn for slots shown another session


def test_list_drafts_are_shown_the_closest_turns_of_other_sessions():
    # 2026-11-17 list_related_turns: the environment searches with the shown session's turns and lists the
    # closest turns of OTHER sessions under the session, before the draft is written
    trainer, _calls = _trainer()
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.multihop_list_share = 1.0
    trainer.multihop_list_task_version = 3
    trainer.list_related_turns = 3
    plain_mem = trainer._mem
    searches = []

    def mem(endpoint, payload):
        if endpoint == "search" and "queries" in payload:
            searches.append(payload)
            # every turn's query returns every store id, best first
            return {"ok": True, "store_id": "x" * 32, "revision": 1,
                    "result": [[{"id": f"m{i}"} for i in range(1, 40)] for _ in payload["queries"]]}
        return plain_mem(endpoint, payload)

    trainer._mem = mem
    generated, tasks = trainer._propose_terminal_questions([_episode()], {})
    drafts = [(row, task) for row, task in zip(generated[1], tasks) if task.get("list_stage") == "draft"]
    assert drafts and searches
    for row, task in drafts:
        user = row["prompt"][-1]["content"]
        assert "closest to this session's turns" in user
        block = json.loads(user.split("sessions then add different things to the list.\n", 1)[1].split("\n", 1)[0])
        ids = [item["id"] for item in block["result"]]
        assert 0 < len(ids) <= 3
        focus_session = task["sessions"][0]["session_id"]
        assert all(not task["search_label_map"][label].startswith(focus_session + ":") for label in ids)
    trainer.list_related_turns = 0
    generated, tasks = trainer._propose_terminal_questions([_episode()], {})
    assert all("closest to this session's turns" not in row["prompt"][-1]["content"] for row in generated[1])
