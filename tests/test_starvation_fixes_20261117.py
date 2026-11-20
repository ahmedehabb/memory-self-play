"""Starvation fixes of 2026-11-17: proposer validity reward, per-kind advantage std, degenerate solver
groups, question-generation wording switch. Exercises the real trainer code paths."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    drop_degenerate_solver_groups,
)
from quarl.trainer.ppo.ssp_ray_trainer import proposer_slot_advantages  # noqa: E402


def _dp(n):
    from tensordict import TensorDict
    from verl.protocol import DataProto

    return DataProto(batch=TensorDict({
        "responses": torch.zeros((n, 4), dtype=torch.long),
        "response_mask": torch.ones((n, 4), dtype=torch.long),
    }, batch_size=[n]))


def _rewards(cands, scores, validity_reward, salvage=0.5):
    """One dialog, one writer; ``scores[k]`` = solver sample scores of candidate k (absent = no slot)."""
    stub = SimpleNamespace(
        qprop_all_wrong_neutral=True, qprop_invalid_penalty=0.0,
        qprop_reward_type="intermediate_difficulty", qprop_coverage_gap_enable=False,
        qprop_coverage_gap_reward=0.5, qprop_writer_gap_credit_enable=False,
        qprop_writer_gap_lambda=0.5, qprop_choice_chance_correction=False,
        qprop_difficulty_success_threshold=1.0, qprop_validity_reward=validity_reward,
        qprop_salvage_validity_fraction=salvage, writer_n=1, qprop_n=len(cands),
        stage4_quota={"single_hop": 0.5, "multi_hop": 0.2, "temporal": 0.3}, stage=4,
    )
    stub._place_last_token = MemSPRayTrainer._place_last_token.__get__(stub)
    for k, rec in enumerate(cands):
        rec.setdefault("qtype", "multi_hop")
        rec.setdefault("q", f"question {k}")
        rec.setdefault("a", f"answer {k}")
        rec.setdefault("selected_evidence_ids", [f"s1:{k}"])
    questions = [[{"_prop_k": k, "qtype": cands[k]["qtype"]} for k in scores]]
    c = [[1] * len(scores)]
    acc = {(0, j): list(scores[k]) for j, k in enumerate(scores)}
    vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp(len(cands)), cands, questions, c, acc,
    )
    return [float(vals[k, 3]) for k in range(len(cands))], metrics


def _cands():
    return [
        {"valid": True},                                   # 0 mixed outcome
        {"valid": True},                                   # 1 every sample right
        {"valid": True},                                   # 2 every sample wrong
        {"valid": True},                                   # 3 accepted, never reached a solver slot
        {"valid": True, "proposer_credit": False},         # 4 salvaged as single-hop
        {"valid": False, "reject_stage": "gate_C"},        # 5 rejected
    ]


SCORES = {0: [1.0, 0.0], 1: [1.0, 1.0], 2: [0.0, 0.0], 4: [1.0, 0.0]}


def test_without_validity_reward_valid_easy_salvaged_and_invalid_all_earn_zero():
    cands = _cands()
    vals, _ = _rewards(cands, SCORES, 0.0)
    assert vals[0] == pytest.approx(1.0)
    assert vals[1] == vals[4] == vals[5] == 0.0
    assert not cands[2]["proposer_trainable"] and not cands[3]["proposer_trainable"]


def test_validity_reward_orders_valid_above_salvaged_above_invalid():
    cands = _cands()
    vals, metrics = _rewards(cands, SCORES, 0.3)
    assert vals[0] == pytest.approx(1.0)                  # v + (1 - v) * 1
    assert vals[1] == pytest.approx(0.3)                  # valid, no difficulty
    assert vals[2] == pytest.approx(0.3) and cands[2]["proposer_trainable"]
    assert cands[2]["proposer_reward_reason"] == "valid_all_wrong_validity_only"
    assert vals[3] == pytest.approx(0.3) and cands[3]["proposer_trainable"]
    assert vals[4] == pytest.approx(0.15)
    assert vals[5] == 0.0 and cands[5]["proposer_trainable"]
    assert metrics["qprop/validity_only_count"] == 2
    assert max(vals) <= 1.0 and vals[5] < vals[4] < vals[1] <= vals[0]


def test_per_type_std_gives_a_low_reward_kind_the_same_advantage_scale():
    rng = np.random.default_rng(0)
    single = list(rng.uniform(0, 1, 40))
    multi = [0.0] * 38 + [0.3, 0.3]
    scores = single + multi
    uids = ["x::dialog0::single_hop"] * 40 + ["x::dialog0::multi_hop"] * 40
    slots = [f"s{k}" for k in range(80)]
    lengths = [10.0] * 80
    flat, _ = proposer_slot_advantages(scores, uids, slots, lengths)
    typed, metrics = proposer_slot_advantages(scores, uids, slots, lengths, per_type_std=True)
    share = lambda adv: sum(abs(a) for a in adv[40:]) / sum(abs(a) for a in adv)  # noqa: E731
    assert share(flat) < 0.15 < share(typed)
    assert np.std(typed[:40]) == pytest.approx(1.0) and np.std(typed[40:]) == pytest.approx(1.0)
    assert metrics["advantage_std_multi_hop"] < metrics["advantage_std_single_hop"]
    # signs and within-kind order are unchanged
    assert all((a > 0) == (b > 0) for a, b in zip(flat, typed))


def test_per_type_std_keeps_the_batch_std_for_a_kind_without_spread():
    scores = [0.0, 1.0, 0.0, 1.0, 0.2, 0.2]
    uids = ["x::d::single_hop"] * 4 + ["x::d::temporal"] * 2
    typed, _ = proposer_slot_advantages(scores, uids, [f"s{k}" for k in range(6)], [1.0] * 6, per_type_std=True)
    assert typed[4] == typed[5] == 0.0
    assert all(np.isfinite(typed))


def test_degenerate_solver_groups_are_dropped_after_split_rows_leave():
    extra = (
        [{"writer_idx": 0, "q_idx": 0, "solver_policy_reward": r} for r in (1.0, 0.0, 1.0)]  # real spread
        + [{"writer_idx": 0, "q_idx": 1, "solver_policy_reward": r} for r in (1.0, 1.0)]     # constant now
        + [{"writer_idx": 0, "q_idx": 2, "solver_policy_reward": 1.0}]                       # singleton
    )
    assert drop_degenerate_solver_groups(list(range(6)), extra) == [0, 1, 2]
    assert drop_degenerate_solver_groups([0, 2], extra) == []  # the group's remaining rows agree


def test_qgen_fix_switch_changes_only_the_named_sentences():
    code = (
        "from quarl.memsp import search_proposer as sp, aggregate_proposer as ap\n"
        "old = (sp.QTYPE_TASK['multi_hop'], sp.ORDER_ENV_TASK, ap.AGG_QUESTION_TASK_V3, dict(sp.SINGLE_HOP_TASKS))\n"
        "sp.apply_qgen_fixes_20261117(); sp.apply_qgen_fixes_20261117()\n"
        "assert sp._ORDER_NO_SEARCH_SENTENCE in old[0] and sp._ORDER_NO_SEARCH_SENTENCE not in sp.QTYPE_TASK['multi_hop']\n"
        "assert sp.QTYPE_TASK['multi_hop'].count('never imagine a result') == 1\n"
        "assert sp.ORDER_ENV_TASK.count('never imagine a result') == 1\n"
        "assert ap.AGG_QUESTION_TASK_V3.count('never a one-off thing') == 1\n"
        "assert all(sp.SINGLE_HOP_TASKS[k] == old[3][k] + sp._SINGLE_HOP_TIME_WORDS for k in old[3])\n"
        "assert 'search' not in sp.SINGLE_HOP_TASKS['scope'].replace(\n"
        "    'The answer comes from the shown session; search only to check that no other session changes it or '\n"
        "    'gives the question a second answer.', '')\n"
        "msgs = sp.build_search_proposer_row(window_id='w', stream_id='s', index=0, qtype='multi_hop',\n"
        "    focus_text='t', focus_header='h', episode_id='e')['prompt']\n"
        "assert 'never imagine a result' in sp.order_env_messages(msgs)[0]['content']\n"
        "sp.QTYPE_TASK['single_hop'] = sp.SINGLE_HOP_TASKS['scope']; sp.proposer_system('single_hop')\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-2000:]


def test_pooled_session_is_per_thread_and_never_resends_a_delivered_request():
    import threading

    from quarl.utils.http_pool import pooled_session

    mine = pooled_session()
    assert pooled_session() is mine
    other = []
    worker = threading.Thread(target=lambda: other.append(pooled_session()))
    worker.start()
    worker.join()
    assert other[0] is not mine
    retry = mine.get_adapter("http://cn01:19470/commit").max_retries
    assert retry.connect == 2 and retry.read == 0 and retry.status == 0


def test_memory_reads_retry_once_and_store_changes_never_use_the_pool(monkeypatch):
    import requests

    from quarl.utils import http_pool

    calls = []

    class Flaky:
        def post(self, url, **kwargs):
            calls.append(("pool", url))
            if len(calls) == 1:
                raise requests.ConnectionError("Connection reset by peer")
            return "pooled"

    session = Flaky()
    monkeypatch.setattr(http_pool, "pooled_session", lambda: session)
    monkeypatch.setattr(http_pool.requests, "post", lambda url, **kw: calls.append(("fresh", url)) or "fresh")
    assert http_pool.memory_request("search", "u/search", {}, 5) == "pooled"
    assert calls == [("pool", "u/search"), ("pool", "u/search")]
    for endpoint in ("write", "commit", "reset"):
        assert http_pool.memory_request(endpoint, "u/" + endpoint, {}, 5) == "fresh"
    assert [kind for kind, _ in calls[2:]] == ["fresh"] * 3

    class Dead:
        def post(self, url, **kwargs):
            raise requests.ConnectionError("down")

    monkeypatch.setattr(http_pool, "pooled_session", lambda: Dead())
    import pytest
    with pytest.raises(requests.ConnectionError):
        http_pool.memory_request("search", "u/search", {}, 5)


def test_solver_logprob_capture_is_deferred_only_behind_its_switch():
    trainer = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert trainer.count('not getattr(self, "solver_logprob_selected_only", False)') == 2
    deferred = trainer.index('"old_log_probs" not in combined_roles["solver"].batch.keys()')
    assert deferred < trainer.index('with marked_timer("model_updates", timing_raw):')


def test_order_candidates_are_dated_turns_of_other_sessions_in_search_result_form():
    import json
    import random

    from quarl.memsp import search_proposer as sp

    assert sp.says_when("Carol: We went road-tripping last winter with Stella")
    assert sp.says_when("I moved in on 3 May")
    assert sp.says_when("That was two years ago")
    assert not sp.says_when("Roy: Yeah! It's been such a rewarding experience.")
    assert not sp.says_when("Nice! [shared photo: a calendar page showing last week]")
    spans = [
        {"span_id": "s1:1", "session_id": "s1", "text": "Roy: I went hiking last Friday.", "timestamp": "9 Jan 2023"},
        {"span_id": "s1:2", "session_id": "s1", "text": "Carol: Nice!", "timestamp": "9 Jan 2023"},
        {"span_id": "s2:1", "session_id": "s2", "text": "Carol: I started painting last month.", "timestamp": "2 Feb 2023"},
        {"span_id": "s3:1", "session_id": "s3", "text": "Roy: We moved two years ago.", "timestamp": "5 Mar 2023"},
    ]
    m_by_span = {span["span_id"]: f"m{index}" for index, span in enumerate(spans, 1)}
    rows = sp.pick_order_candidates(spans, m_by_span, "s2", 5, random.Random(0))
    assert [row["id"] for row in rows] == ["m1", "m4"]            # the shown session and undated turns are left out
    assert rows[0] == {"id": "m1", "fact": "Roy: I went hiking last Friday.", "recorded_at": ["9 Jan 2023"]}
    assert len(sp.pick_order_candidates(spans, m_by_span, "s2", 1, random.Random(0))) == 1
    block = sp.render_order_candidates(rows)
    assert block.startswith(sp.ORDER_CANDIDATES_NOTE) and json.loads(block.split("\n", 1)[1])["result"] == rows
    assert sp.render_order_candidates([]) == ""
    row = sp.build_search_proposer_row(window_id="w", stream_id="s", index=0, qtype="multi_hop", focus_text="t",
                                       focus_header="h", episode_id="e", order_candidates=block)
    user = row["prompt"][-1]["content"]
    assert block in user and user.rstrip().endswith(sp.search_reminder("multi_hop"))


def test_choice_rule_is_added_to_the_grading_prompt_only_when_switched_on():
    from quarl.memsp import self_judge as sj

    try:
        sj.set_choice_rule(False)
        assert sj.self_judge_messages("q", "g", "p")[0]["content"] == sj.SELF_JUDGE_SYSTEM
        sj.set_choice_rule(True)
        system = sj.self_judge_messages("q", "g", "p")[0]["content"]
        assert system.count(sj.SELF_JUDGE_CHOICE_RULE) == 1 and system.endswith(sj.SELF_JUDGE_CHOICE_EXAMPLE)
        assert system.index(sj.SELF_JUDGE_CHOICE_RULE) < system.index("Decide in this fixed order")
        assert system.replace("\n" + sj.SELF_JUDGE_CHOICE_RULE, "").replace(
            "\n\n" + sj.SELF_JUDGE_CHOICE_EXAMPLE, "") == sj.SELF_JUDGE_SYSTEM
    finally:
        sj.set_choice_rule(False)


def test_related_turns_spread_over_the_shown_turns_and_skip_the_shown_session():
    import json

    from quarl.memsp import aggregate_proposer as ap
    from quarl.memsp import search_proposer as sp

    hits = [["m5", "m9", "m2", "m7"], ["m9", "m30", "m5"], [], ["m5", "m11"]]
    # round 1: m9 (m5 is the shown session's), m30 (m9 taken), m11; round 2: m2
    assert sp.pick_related_turns(hits, hidden=["m5"], k=4) == ["m2", "m9", "m11", "m30"]
    assert sp.pick_related_turns(hits, hidden=["m5"], k=2) == ["m9", "m30"]
    assert sp.pick_related_turns([[], []], hidden=[], k=3) == []
    assert sp.render_related_turns([]) == ""
    block = sp.render_related_turns([{"id": "m9", "fact": "Ilse: I ran a 10k", "recorded_at": ["3 May 2023"]}])
    assert block.startswith(sp.LIST_RELATED_NOTE)
    assert json.loads(block.split("\n", 1)[1])["result"][0]["id"] == "m9"

    plain = ap.build_aggregate_drafts_row(window_id="w", stream_id="s", index=0, focus_text="SESSION", focus_header="")
    shown = ap.build_aggregate_drafts_row(
        window_id="w", stream_id="s", index=0, focus_text="SESSION", focus_header="", related_turns=block,
    )
    user_plain, user_shown = plain["prompt"][-1]["content"], shown["prompt"][-1]["content"]
    assert block not in user_plain and block in user_shown
    assert user_shown.index("SESSION") < user_shown.index(block) < user_shown.index(ap.REMINDER)
    assert plain["prompt"][:-1] == shown["prompt"][:-1]


def test_between_branch_difficulty_pays_for_bank_differences_not_sample_noise():
    from quarl.trainer.ppo.memsp_ray_trainer import between_branch_difficulty as d

    assert d([[1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]]) == 1.0      # two banks know it, two do not
    assert d([[1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]) == 0.75     # one bank of four
    assert d([[1, 1, 1]] * 4) == 0.0 and d([[0, 0, 0]] * 4) == 0.0     # no bank difference
    # every bank answers about half the time: sample disagreement only, pooled 4s(1-s) would pay ~1.0
    assert d([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]) == 0.0
    noisy = d([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
    assert noisy < 0.05
    assert d([[1, 1, 1]]) == 0.0 and d([]) == 0.0                       # one bank cannot be compared
    assert 0.0 <= d([[1], [0], [1, 0], [1, 1, 1, 0]]) <= 1.0


def test_turn_label_contract_matches_ids_only():
    from quarl.memsp.search_proposer import mentions_turn_label as m

    assert m("What is Angela's new project about, as described in turn c20?")
    assert m("How do the kids' smiles affect Megan according to c10?") and m("What did m5 say?")
    assert not m("What did Tim say about the C3PO toy?") and not m("Which vitamin c brand does Ann use?")
    assert not m("What is the M25 like at 5 pm?") and not m("")
    trainer = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'selection_stage = "mentions_turn_id"' in trainer
    assert 'getattr(self, "question_turn_id_contract", False)' in trainer


def test_list_gold_repair_adds_only_items_most_votes_name():
    from quarl.memsp.list_item_gate import agreed_missing_items, extend_list_answer, parse_missing_items

    votes = [
        "<think>x</think><answer>MISSING: m12 (The Cat Coder), m40 (Dune)</answer>",
        "<answer>MISSING: m12 (the Cat Coder book)</answer>",
        "<answer>COMPLETE</answer>",
    ]
    assert parse_missing_items(votes[0]) == {"m12": "The Cat Coder", "m40": "Dune"}
    assert parse_missing_items(votes[2]) == {}
    assert agreed_missing_items(votes) == {"m12": "The Cat Coder"}
    assert agreed_missing_items(votes[2:]) == {}
    assert extend_list_answer("The Secret, The Alchemist.", ["The Cat Coder"]) == "The Secret, The Alchemist, The Cat Coder"
    assert extend_list_answer("The Secret, the cat coder", ["The Cat Coder"]) == "The Secret, the cat coder"


def test_list_gold_repair_extends_the_gold_and_checks_it_again():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_hop_cfg = {"proposer_search_topk": 32, "retrieval_backend": "dense", "min_score": 0.0,
                             "dense_query_prefix": "", "dense_weight": 0.5}
    trainer.list_gold_repair = True
    phases = []

    def mem(endpoint, payload):
        return {"ok": True, "result": [[{"id": "m1"}, {"id": "m3"}], [{"id": "m3"}, {"id": "m2"}]]}

    def texts(prompts, phase, timing):
        phases.append((phase, [p[1]["content"] for p in prompts]))
        if phase == "gate_list_support":
            return [["<answer>items=3 supported=3</answer>"] * 3 for _ in prompts]
        if "Lyon" in prompts[0][1]["content"].split("Turns the answer cites:")[0]:
            return [["<answer>COMPLETE</answer>"] * 3]
        return [["<answer>MISSING: m2 (Lyon)</answer>", "<answer>MISSING: m2 (Lyon), m3 (Oslo)</answer>",
                 "<answer>COMPLETE</answer>"]]

    trainer._mem = mem
    trainer._list_judge_texts = texts
    spans = [{"span_id": f"s{i}:1", "session_id": f"s{i}", "timestamp": f"10:00 am on {i + 1} May, 2023",
              "text": f"Mia: turn {i}"} for i in range(4)]
    spec = {"q": "Where has Mia lived?", "a": "Rome and Paris", "asked_on": "10:00 am on 9 May, 2023",
            "spans": [spans[0], spans[3]], "list_all_spans": spans,
            "search_store": {"episode_id": "store", "store_id": "b" * 32}}
    out = trainer._judge_list_gates({4: spec}, {})
    assert spec["a"] == "Rome and Paris, Lyon"  # Oslo: one vote of three, not added
    assert [s["span_id"] for s in spec["spans"]] == ["s0:1", "s3:1", "s1:1"]
    assert out[4]["support"]["passed"] is True and out[4]["completeness"]["passed"] is True
    assert out[4]["repair"]["original_answer"] == "Rome and Paris"
    assert out[4]["repair"]["first"]["completeness"]["passed"] is False
    assert [p for p, _ in phases] == ["gate_list_support", "gate_list_completeness"] * 2

    trainer.list_gold_repair = False
    spec2 = dict(spec, a="Rome and Paris", spans=[spans[0], spans[3]])
    out2 = trainer._judge_list_gates({4: spec2}, {})
    assert spec2["a"] == "Rome and Paris" and out2[4]["completeness"]["passed"] is False and "repair" not in out2[4]


def test_list_gold_repair_switch_is_declared_in_the_config_and_launcher():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    assert "list_gold_repair: false" in (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "memsp.multi_session.list_gold_repair=${MULTI_SESSION_LIST_GOLD_REPAIR:-false}" in (
        root / "examples" / "memsp" / "train_s4_scratch.sh").read_text()


def test_missing_items_are_read_in_any_punctuation():
    from quarl.memsp.list_item_gate import parse_missing_items

    assert parse_missing_items("<answer>MISSING: m12: a lemon tart, m40 - dumplings</answer>") == {
        "m12": "a lemon tart", "m40": "dumplings"}
    assert parse_missing_items("<answer>MISSING: m90 (the kitten (Coco)), and m3 (Oslo).</answer>") == {
        "m90": "the kitten Coco", "m3": "Oslo"}
    assert parse_missing_items("<answer>MISSING: m7</answer>") == {}


def test_list_loose_gold_asks_only_item_support():
    import pathlib

    from quarl.memsp.list_item_gate import apply_list_gate_verdicts
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    rec = {"valid": True}
    apply_list_gate_verdicts(rec, {"support": {"passed": True}, "completeness": None}, completeness_required=False)
    assert rec["valid"] is True
    rec = {"valid": True}
    apply_list_gate_verdicts(rec, {"support": {"passed": False}, "completeness": None}, completeness_required=False)
    assert rec["valid"] is False and rec["reject_stage"] == "gate_LS"
    rec = {"valid": True}
    apply_list_gate_verdicts(rec, {"support": {"passed": True}, "completeness": {"passed": False}})
    assert rec["reject_stage"] == "gate_LC"

    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_hop_cfg = {}
    trainer.list_loose_gold = True
    phases = []
    trainer._mem = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no completeness search"))
    trainer._list_judge_texts = lambda prompts, phase, timing: (
        phases.append(phase) or [["<answer>items=2 supported=2</answer>"] * 3 for _ in prompts])
    spans = [{"span_id": f"s{i}:1", "session_id": f"s{i}", "timestamp": "10:00 am on 1 May, 2023", "text": "Mia: x"}
             for i in range(2)]
    out = trainer._judge_list_gates({1: {"q": "Where has Mia lived?", "a": "Rome and Paris", "spans": spans,
                                         "list_all_spans": spans, "search_store": {"episode_id": "e"}}}, {})
    assert out[1]["support"]["passed"] is True and out[1]["completeness"] is None and phases == ["gate_list_support"]

    root = pathlib.Path(__file__).resolve().parents[1]
    assert "list_loose_gold: false" in (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "memsp.multi_session.list_loose_gold=${MULTI_SESSION_LIST_LOOSE_GOLD:-false}" in (
        root / "examples" / "memsp" / "train_s4_scratch.sh").read_text()


def test_list_reference_pays_item_credit_only_below_correct():
    import pathlib

    from quarl.memsp.scoring import answer_reward_score, is_list_answer, list_item_credit

    assert is_list_answer("Rome and Paris") and is_list_answer("soda, candy")
    assert not is_list_answer("7 May, 2023") and not is_list_answer("Sweden") and not is_list_answer("scared but resilient")
    assert list_item_credit(0.0, 0.6, ["Rome and Paris"], True) == 0.6
    assert list_item_credit(1.0, 0.6, ["Rome and Paris"], True) == 1.0
    assert list_item_credit(0.0, 0.6, ["Rome and Paris"], False) == 0.0
    assert list_item_credit(0.0, 0.6, ["Sweden"], True) == 0.0
    partial = answer_reward_score("paintings, maps and sheet music", ["maps and paintings"], "self_judge",
                                  judge_score=0.0, list_item_f1=True)
    assert 0.5 < partial < 1.0
    assert answer_reward_score("paintings, maps and sheet music", ["maps and paintings"], "self_judge",
                               judge_score=0.0) == 0.0
    assert answer_reward_score("London", ["Sweden"], "self_judge", judge_score=0.0, list_item_f1=True) == 0.0
    root = pathlib.Path(__file__).resolve().parents[1]
    assert "answer_reward_list_item_f1: false" in (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "memsp.answer_reward_list_item_f1=${ANSWER_REWARD_LIST_ITEM_F1:-false}" in (
        root / "examples" / "memsp" / "train_s4_scratch.sh").read_text()


def test_list_reference_items_are_short_phrases_and_proposer_list_threshold_is_declared():
    """2026-11-18: a sentence with one "and" is not a list; the proposer counts a list answer as solved at 0.5."""
    from pathlib import Path

    from quarl.memsp.scoring import is_list_answer

    assert is_list_answer("maps and paintings") and is_list_answer("Nike, Under Armour and Adidas")
    assert not is_list_answer(
        "He was passionate about it and felt it was the right decision after leaving his old job"
    )
    root = Path(__file__).resolve().parents[1]
    assert "qprop_list_success_threshold: 0.5" in (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "memsp.qprop_list_success_threshold=${QPROP_LIST_SUCCESS_THRESHOLD:-0.5}" in (
        root / "examples" / "memsp" / "train_s4_scratch.sh"
    ).read_text()
    trainer = (root / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert 'rec["list_success_threshold"] = success_threshold' in trainer


def test_stray_think_closers_after_the_leading_block_do_not_make_a_reply_unreadable():
    """r4-long step 27: "<think>\\n</think>\\n\\n</think>\\n\\n{json}" was 89% of proposer replies, 81% rejected as parse."""
    from quarl.memsp import multihop_literal
    from quarl.memsp.scoring import extract_multihop_candidate_json
    from quarl.memsp.writer_env import strip_leading_think

    obj = '{"question": "When did Ingrid take her solo trip to Lisbon?", "answer": "2020", "evidence_ids": ["c3"]}'
    for raw in ("<think>\n</think>\n\n</think>\n\n" + obj, "<think>\nreasoning\n</think>\n</think></think>\n" + obj):
        assert strip_leading_think(raw) == obj
        assert multihop_literal._strip_leading_think(raw) == obj
        assert extract_multihop_candidate_json(strip_leading_think(raw)) == obj
    # unchanged contracts: one normal block; an unclosed block stays as written (still rejected downstream)
    assert strip_leading_think("<think>\nreasoning\n</think>\n\n" + obj) == obj
    assert strip_leading_think('<think>unclosed {"add":[]}') == '<think>unclosed {"add":[]}'
    assert strip_leading_think(obj + " </think>") == obj + " </think>"


def test_temporal_slot_time_question_contract_is_declared_and_recognises_time_questions():
    import yaml
    from quarl.memsp.search_proposer import is_time_question

    for q in ("When did Soren start working out at the gym?", "How long has Ingrid owned his bike?",
              "In which month did Tobias visit the museum?", "What year did Ingrid get married?",
              "How many years ago did Tobias open the studio?", "Since when has Ingrid sold clothes online?",
              "Which hobby did Soren take up in May 2023?", "What was Soren doing on December 4, 2023?"):
        assert is_time_question(q), q
    for q in ("Where does Soren prefer to watch sunsets?", "How does Tobias make music?",
              "What did Ingrid learn from her research?", "What is Soren's goal for the race?"):
        assert not is_time_question(q), q
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "quarl/config/rl_config.yaml").read_text())
    assert cfg["memsp"]["multi_session"]["temporal_time_question_contract"] is False
    launcher = (root / "examples/memsp/train_s4_scratch.sh").read_text()
    assert "memsp.multi_session.temporal_time_question_contract=${MULTI_SESSION_TEMPORAL_TIME_QUESTION_CONTRACT:-false}" in launcher
    trainer = (root / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert 'selection_stage = "not_a_time_question"' in trainer


def test_temporal_stretch_note_names_the_task_and_the_way_out():
    import yaml
    from quarl.memsp import search_proposer as sp
    from quarl.memsp.live_proposer import candidate_is_explicit_abstention

    assert not hasattr(sp, "time_turn_windows")  # the environment does not search turns for time phrases
    kwargs = dict(window_id="w", stream_id="s", index=0, focus_text="SESSION", focus_header="", episode_id="e",
                  focus_window=(3, 4))
    old = sp.TEMPORAL_TIME_WINDOWS
    try:
        sp.TEMPORAL_TIME_WINDOWS = True
        user = sp.build_search_proposer_row(qtype="temporal", **kwargs)["prompt"][-1]["content"]
        assert "Your question must ask when something happened or will happen. Look first at turns c3 to c4" in user
        assert "any other turn of this session that does" in user and sp.NONE_ANSWER_JSON in user
        user = sp.build_search_proposer_row(qtype="single_hop", **kwargs)["prompt"][-1]["content"]
        assert "Ask about something in turns c3 to c4 above." in user
        sp.TEMPORAL_TIME_WINDOWS = False
        user = sp.build_search_proposer_row(qtype="temporal", **kwargs)["prompt"][-1]["content"]
        assert "Ask about something in turns c3 to c4 above." in user
    finally:
        sp.TEMPORAL_TIME_WINDOWS = old
    assert candidate_is_explicit_abstention(sp.NONE_ANSWER_JSON)
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "quarl/config/rl_config.yaml").read_text())
    assert cfg["memsp"]["multi_session"]["list_single_session_salvage"] is False
    launcher = (root / "examples/memsp/train_s4_scratch.sh").read_text()
    assert "memsp.multi_session.list_single_session_salvage=${MULTI_SESSION_LIST_SINGLE_SESSION_SALVAGE:-false}" in launcher


def test_temporal_answer_that_is_a_relative_phrase_is_unpinned():
    # 2026-11-19 (r12 step 21): "next month" / "a few days ago" answers of a turn said before the asking date
    from quarl.memsp.search_proposer import unpinned_relative_time

    asked, said = "1:36 pm on 5 July, 2021", ["2:00 pm on 3 May, 2021"]
    for answer in ("next month", "a few days ago", "Last year", "3 years ago", "the next Saturday"):
        assert unpinned_relative_time(answer, asked, said, asking_date_words=False), answer
    for answer in ("18 December 2022", "the week before 16 April 2022", "the summer of 2024", "for three months",
                   "4 years"):
        assert not unpinned_relative_time(answer, asked, said, asking_date_words=False), answer
    # a turn of the asking session itself is still pinned by the asking date
    assert not unpinned_relative_time("next month", asked, [asked], asking_date_words=False)
    trainer = (ROOT / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert 'base["unpinned_relative_answer"] = answer_relative_time' in trainer


def test_one_item_list_answer_is_single_hop_data_not_a_list():
    from quarl.memsp.scoring import list_item_count

    assert list_item_count("horses") == 1
    assert list_item_count("a cure for a strain of the common cold") == 1
    assert list_item_count("church and the farm") == 2
    assert list_item_count("a kids' hospital, a cancer hospital and a homeless shelter") == 3
    trainer = (ROOT / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert "and (len(selected_session_ids) == 1 or one_item_list)" in trainer
    assert 'list_compose and getattr(self, "list_single_session_salvage", False)' in trainer


def test_temporal_answer_that_names_no_time_is_vague():
    # 2026-11-20 (r14 step 26)
    from quarl.memsp.search_proposer import unpinned_relative_time, vague_time_answer

    for answer in ("soon", "the future", "in the future", "once the album is completed", "when they perform it live",
                   "not specified in the conversation", "Not yet decided", "for a long time", "as soon as the album is done"):
        assert vague_time_answer(answer), answer
    for answer in ("the 10th and 17th of August", "when he was 16 years old", "18 December 2022", "for three months",
                   "the week before 16 April 2022", "the Friday before 7 March 2023", "four months", "2022"):
        assert not vague_time_answer(answer), answer
    asked, said = "1:36 pm on 5 July, 2021", ["2:00 pm on 3 May, 2021"]
    assert unpinned_relative_time("last summer", asked, said, asking_date_words=False)
    assert not unpinned_relative_time("the summer of 2024", asked, said, asking_date_words=False)
    trainer = (ROOT / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert 'base["vague_time_answer"] = relative_time' in trainer
