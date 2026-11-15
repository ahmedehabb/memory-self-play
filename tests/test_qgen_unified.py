"""Unified question generation (2026-11-04; memsp.multi_session.qgen_unified; ledger 425-426;
outputs/hourly_monitor/qgen_pipeline_audit_20261104/README.md P1-P3).

P1: focus sessions walk all sessions 0..k evenly. P2: quota {single .4, temporal .25, multi .25, open .1}.
P3: every slot = stage-A drafts of its kind -> environment search with each draft -> stage B of the same kind,
seeing the shown session and the found turns (emitted when nothing is found). Flag off: byte-identical rows.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from quarl.memsp import aggregate_proposer as ap
from quarl.memsp.live_proposer import allocate_stage4_qtypes
from quarl.memsp.search_proposer import (
    ASKING_DATE_WORDS,
    proposer_context_line,
    render_proposer_session,
    stratified_focus_sessions,
    unpinned_relative_time,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    QGEN_UNIFIED_QUOTA,
    MemSPRayTrainer,
    apply_qgen_unified_overrides,
    proposer_slot_units,
    qgen_mix_metrics,
)
from test_multisession_search_proposer import _final, _gate_trainer, _session, _trainer

import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
V66 = ROOT.parent / "staged_repo_20261102_multisession_v66"
QTYPES = ("single_hop", "temporal", "multi_hop", "open_domain")
MH_CFG = {"proposer_search_topk": 32, "retrieval_backend": "dense", "min_score": 0.0,
          "dense_query_prefix": "", "dense_weight": 0.5}


def _long_episode(n_sessions=10, writer_start=6):
    sessions = [
        {"session_id": f"s{i}", "timestamp": f"10:00 am on {i + 1} May, 2023",
         "turns": [{"speaker": "Mia", "text": f"thing {i} one."}, {"speaker": "Leo", "text": f"thing {i} two."}]}
        for i in range(n_sessions)
    ]
    return {
        "episode_id": "ep", "window_id": f"conv::k{n_sessions - 1}::exam", "stream_id": "conv",
        "sessions": sessions, "session_ids": [s["session_id"] for s in sessions],
        "start_session_index": 0, "end_session_index": n_sessions - 1, "writer_start_session_index": writer_start,
    }


def _unified_trainer(qprop_n=40, quota=None, unified=True):
    trainer, calls = _trainer()
    trainer.qprop_n = qprop_n
    trainer.stage4_quota = dict(quota or QGEN_UNIFIED_QUOTA)
    trainer.terminal_proposer_in_episode_min_fraction = 0.35
    trainer.multi_hop_cfg = dict(MH_CFG)
    trainer.multihop_list_share = 0.5
    trainer.multihop_list_task_version = 2
    trainer.order_task_env = True
    trainer.terminal_proposer_multihop_seeded = False
    trainer.correctness_gate_qtypes = ("single_hop", "temporal", "multi_hop")
    trainer.uniqueness_gate_qtypes = ("single_hop", "temporal", "multi_hop")
    trainer.gate_v_qtypes = ("multi_hop",)
    trainer.qgen_unified = unified
    if unified:
        apply_qgen_unified_overrides(trainer)
    return trainer, calls


# ----------------------------------------------------------------------------------------------- P1
def test_p1_focus_walks_all_sessions_evenly_without_an_in_episode_floor():
    trainer, _ = _unified_trainer(qprop_n=40)
    _gen, tasks = trainer._propose_terminal_questions_search([_long_episode(10, writer_start=6)], {})
    counts = Counter(task["search_focus_session_index"] for task in tasks)
    assert sorted(counts) == list(range(10)) and set(counts.values()) == {4}  # 40 slots, 10 sessions: 4 each
    # flag off (in-episode minimum .35 + prefix cap): the written sessions 6..9 get more than the prefix
    trainer0, _ = _unified_trainer(qprop_n=40, unified=False)
    _g0, tasks0 = trainer0._propose_terminal_questions_search([_long_episode(10, writer_start=6)], {})
    counts0 = Counter(task["search_focus_session_index"] for task in tasks0)
    assert counts0 != counts
    # the walk itself: every session once before any twice
    walk = stratified_focus_sessions(23, 50, writer_start=0, in_episode_prob=0.35, rng=random.Random(3))
    assert all(len(set(walk[i:i + 23])) == 23 for i in (0, 23))


# ----------------------------------------------------------------------------------------------- P2
def test_p2_quota_and_overrides():
    # 2026-11-06 (ledger 435, v69): re-derived against the validation question forms
    assert QGEN_UNIFIED_QUOTA == {"single_hop": 0.43, "temporal": 0.17, "multi_hop": 0.35, "open_domain": 0.05}
    schedule = allocate_stage4_qtypes(QGEN_UNIFIED_QUOTA, set(QTYPES), 144, random.Random(0))
    assert Counter(schedule) == {"single_hop": 62, "temporal": 25, "multi_hop": 50, "open_domain": 7}
    stub = SimpleNamespace(multihop_list_share=0.5, multihop_list_task_version=2, order_task_env=True,
                           terminal_proposer_multihop_seeded=True,
                           correctness_gate_qtypes=("single_hop", "temporal", "multi_hop"),
                           uniqueness_gate_qtypes=("single_hop", "temporal", "multi_hop", "open_domain"),
                           gate_v_qtypes=("multi_hop",))
    replaced = apply_qgen_unified_overrides(stub)
    assert (stub.multihop_list_share, stub.multihop_list_task_version, stub.order_task_env,
            stub.terminal_proposer_multihop_seeded) == (0.0, 3, False, False)
    assert stub.correctness_gate_qtypes[-1] == "open_domain" and stub.gate_v_qtypes == ("multi_hop", "open_domain")
    assert stub.uniqueness_gate_qtypes.count("open_domain") == 1 and "uniqueness_gate_qtypes" not in replaced
    assert replaced["multihop_list_share"] == (0.5, 0.0) and replaced["order_task_env"] == (True, False)
    # the trainer's stage-4 block replaces STAGE4_QUOTA with the flag's quota, and the flag is wired
    source = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert "self.stage4_quota = dict(QGEN_UNIFIED_QUOTA)" in source
    assert re.search(r"^\s*qgen_unified: true\b", (ROOT / "quarl" / "config" / "rl_config.yaml").read_text(), re.M)
    launcher = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "MULTI_SESSION_QGEN_UNIFIED=${MULTI_SESSION_QGEN_UNIFIED:-true}" in launcher
    assert "memsp.multi_session.qgen_unified=${MULTI_SESSION_QGEN_UNIFIED}" in launcher


# ----------------------------------------------------------------------------------------------- P3
def test_p3_every_slot_is_a_draft_row_of_its_own_kind():
    trainer, _ = _unified_trainer(qprop_n=40)
    gen, tasks = trainer._propose_terminal_questions_search([_long_episode()], {})
    rows = gen[1]
    assert Counter(task["qtype"] for task in tasks) == {"single_hop": 17, "temporal": 7, "multi_hop": 14, "open_domain": 2}
    for row, task in zip(rows, tasks):
        qtype = task["qtype"]
        assert task["list_stage"] == "draft" and task["qgen_unified"] and task["list_task_version"] == 3
        assert task["composition_mode"] == "aggregate_question" and not task.get("order_env")
        assert row["extra_info"]["qtype"] == qtype
        assert row["prompt"][0]["content"] == ap.unified_draft_system(qtype)
        assert "came first" not in row["prompt"][0]["content"]
        assert row["prompt"][-1]["content"].endswith(ap.REMINDER)
        focus = task["search_focus_session_index"]
        kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
        shown = {label for label, span in task["search_label_map"].items()
                 if label.startswith("m") and span.startswith(f"s{focus}:")}
        assert set(kwargs["hidden_entry_ids"]) == shown and shown
    # single-hop's kind line has no "as of that session's date" clause and no search clause
    for qtype in QTYPES:
        assert "as of that session's date" not in ap.unified_draft_system(qtype)
        assert "<search>" not in ap.unified_draft_system(qtype) + ap.unified_compose_system(qtype)
    assert "came first" not in ap.unified_kind_task("multi_hop")


def _compose(hits_by_query, qtypes=QTYPES):
    trainer, calls = _unified_trainer(qprop_n=8)

    def mem(endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == "commit":
            return {"ok": True, "store_id": "a" * 32, "revision": 1}
        if endpoint == "search":
            return {"ok": True, "result": [[{"id": mid} for mid in hits_by_query(q)] for q in payload["queries"]]}
        return {"ok": True}

    trainer._mem = mem
    episode = _long_episode(10, writer_start=6)
    # session s4 (index 4) shown: its turns are m9, m10 (two turns per session, m-ids in order)
    drafts = [
        {"draft_index": 10 + k, "slot": k, "focus": 4, "window": None, "c_labels": {"c1": "s4:1", "c2": "s4:2"},
         "q": f"Draft question {qtype}?", "a": "thing 4", "evidence_span_ids": ["s4:1"], "qtype": qtype,
         "drafts": [{"q": f"Draft question {qtype}?", "a": "thing 4", "evidence_span_ids": ["s4:1"]}]}
        for k, qtype in enumerate(qtypes)
    ]
    gen, tasks = trainer._propose_terminal_questions_search([episode], {}, kinds=("multi_hop",),
                                                            list_drafts_by_exam=[drafts])
    return calls, gen, tasks


def test_p3_environment_search_and_compose_row_keep_the_slot_kind():
    calls, gen, tasks = _compose(lambda q: ["m9", "m13", "m3", "m10"])
    searches = [payload for endpoint, payload in calls if endpoint == "search"]
    assert len(searches) == 1 and searches[0]["queries"] == [f"Draft question {q}?" for q in QTYPES]
    assert searches[0]["topk"] == 32 + 2  # the recall budget plus the shown session's two hidden turns
    rows = gen[1]
    assert [task["qtype"] for task in tasks] == list(QTYPES)  # stage B carries the slot's real kind
    for row, task in zip(rows, tasks):
        qtype = task["qtype"]
        assert row["extra_info"]["qtype"] == qtype and task["list_stage"] == "compose" and task["qgen_unified"]
        assert row["prompt"][0]["content"] == ap.unified_compose_system(qtype)
        user = row["prompt"][-1]["content"]
        assert user.startswith("Asking date: ")
        assert "[c1] Mia: thing 4 one.\n[c2] Leo: thing 4 two." in user  # the shown session again
        assert "Turns from other sessions found by searching the conversation with draft 1:" in user
        # found turns: s6 (m13) and s1 (m3), in conversation order, labelled by position; the shown session hidden
        assert user.index("[m3]") < user.index("[m13]") and "[m9]" not in user and "[m10]" not in user
        assert "; 3 sessions before the shown session;" in user and "; 2 sessions after the shown session;" in user
        assert task["list_shown_m_labels"] == ["m3", "m13"] and task["search_focus_labels"] == ["c1", "c2"]
        assert task["qgen_found_turns"] == 2


def test_p3_stage_b_is_emitted_when_the_search_finds_nothing():
    _calls, gen, tasks = _compose(lambda q: ["m9", "m10"])  # only the hidden shown session
    assert [task["qtype"] for task in tasks] == list(QTYPES)
    for row in gen[1]:
        assert "found by searching the conversation with draft 1: none" in row["prompt"][-1]["content"]
    assert all(task["list_shown_m_labels"] == [] and task["qgen_found_turns"] == 0 for task in tasks)


def test_p3_gates_hold_only_multihop_to_the_list_contract_and_pair_rows_for_credit(monkeypatch):
    _calls, _gen, tasks = _compose(lambda q: ["m13", "m3"], qtypes=("single_hop", "single_hop", "multi_hop", "multi_hop"))
    responses = [
        "<think>x</think>\nm13 changes it.\n" + _final("Where does Mia currently live?", "Lyon", ["c1", "m13"]),
        "<think>x</think>\n" + _final("What did Mia name thing four?", "thing 4", ["c1"]),
        "<think>x</think>\n" + _final("What pets has Mia had?", "thing 4", ["c1"]),
        "<think>x</think>\n" + _final("What things has Mia had?", "thing 4 and thing 6", ["c1", "m13"]),
    ]
    trainer, batch, _seen, _resets = _gate_trainer(responses, tasks, {k: True for k in range(4)})
    import quarl.memsp.live_proposer as lp

    monkeypatch.setattr(lp, "gate_candidate", lambda *a, **kw: pytest.fail("search rows skip gate_candidate"))
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    judged = {}

    def judge(specs, timing):
        judged["keys"] = sorted(specs)
        return {k: {"support": {"passed": True}, "completeness": {"passed": True}} for k in specs}

    trainer._judge_list_gates = judge
    cands = trainer._gate_proposals(batch, tasks, {}, dedup_group_ids=[0, 0, 0, 0])
    # single-hop: "currently" names the stated asking date (not unpinned); citing one session is allowed
    assert cands[0]["valid"] and cands[0]["qtype"] == "single_hop" and cands[0]["unpinned_relative_time"] is None
    assert cands[0]["qgen_cited_distances"] == [3, 5] and cands[0]["qgen_focus_distance"] == 5
    assert cands[1]["valid"] and cands[1]["qtype"] == "single_hop"
    # multi-hop compose: a shown-session-only answer is single-session data like any salvaged multi-hop slot
    # (2026-11-06, ledger 433; it was a cross_time_source_contract rejection); item support + completeness only for
    # multi-hop
    assert cands[2]["valid"] and cands[2]["qtype"] == "single_hop" and cands[2]["relabeled"]
    assert cands[2]["proposer_credit"] is False
    # the salvaged list still takes item support + completeness: completeness is what checks that no other
    # session adds to a list told in one session
    assert cands[3]["valid"] and judged["keys"] == [2, 3]
    # credit pairing: each compose row with its draft row, one slot (proposer_slot_units)
    drafts = [{"selection_stage": "list_draft", "list_compose_index": 4 + k, "qtype": tasks[k]["qtype"]}
              for k in range(4)]
    composed = [dict(c, list_draft_index=k) for k, c in enumerate(cands)]
    assert proposer_slot_units(drafts + composed) == [[0, 4], [1, 5], [2, 6], [3, 7]]
    metrics = qgen_mix_metrics([dict(d, valid=False) for d in drafts] + composed)
    assert metrics["memsp/question_data/qgen_slots"] == 4.0  # a two-row slot counts once
    assert metrics["memsp/question_data/qgen_accepted_per_slot_single_hop"] == 1.0
    assert metrics["memsp/question_data/qgen_later_session_share_single_hop"] == 0.5
    assert metrics["memsp/question_data/qgen_current_state_share_single_hop"] == 0.5
    assert metrics["memsp/question_data/qgen_multi_session_share"] == pytest.approx(2 / 4)  # + the salvaged list (11-06)
    assert metrics["memsp/question_data/qgen_age_4_7_share"] == 1.0


def test_new_metrics_land_in_diag_sections():
    from quarl.memsp.metric_names import dashboard_name

    for key in qgen_mix_metrics([{"valid": True, "qtype": "single_hop", "q": "x", "distance": 3}]):
        assert dashboard_name(key).startswith("proposer_diag/"), key


def test_regex_change_only_under_the_flag():
    asked, said = "1:00 pm on 16 September, 2022", ["2:00 pm on 2 July, 2022"]
    for word in ASKING_DATE_WORDS:
        question = f"Where does Mia live {word}?" if word != "currently" else "Where does Mia currently live?"
        assert unpinned_relative_time(question, asked, said) == word
        assert unpinned_relative_time(question, asked, said, asking_date_words=False) == ""
    for question in ("What did Mia buy yesterday?", "What did Mia do last week?", "Where did Mia go recently?"):
        assert unpinned_relative_time(question, asked, said) == unpinned_relative_time(
            question, asked, said, asking_date_words=False) != ""


def test_unified_demonstrations_follow_the_live_format():
    import datetime

    def day(text):
        return datetime.datetime.strptime(text.split(", ", 1)[1], "%d %B %Y").date()

    for qtype in QTYPES:
        for demo in (ap.unified_draft_demonstration(qtype), ap.unified_compose_demonstration(qtype)):
            users = [m["content"] for m in demo if m["role"] == "user"]
            replies = [m["content"] for m in demo if m["role"] == "assistant"]
            assert users and len(users) == len(replies)
            for user, reply in zip(users, replies):
                assert user.startswith("Asking date: ") and user.endswith(ap.REMINDER)
                asked = day(re.search(r"Asking date: ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4})", user).group(1))
                for date, suffix in re.findall(r"\[Session of ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4})[^\]]*; ([^;\]]+)\]",
                                               user):
                    gap = (asked - day(date)).days
                    assert suffix == ("the latest session" if gap == 0 else f"{gap} days before the asking date")
                final = json.loads(reply.rsplit("\n", 1)[1])
                assert "<think>" not in reply and "<search>" not in reply
                assert set(final) in ({"questions"}, {"question", "answer", "evidence_ids"})
        # stage-B demonstrations: the found blocks are in conversation order
        for m in ap.unified_compose_demonstration(qtype):
            if m["role"] == "user":
                rel = [(-1 if side == "before" else 1) * int(n)
                       for n, side in re.findall(r"; (\d+) sessions? (before|after) the shown session;", m["content"])]
                assert rel
    # invented people only (the held-out data check reads every prompt string)
    text = json.dumps([ap.unified_compose_demonstration(q) + ap.unified_draft_demonstration(q) for q in QTYPES])
    assert "Teodor" in text and "Ilse" in text


# ----------------------------------------------------------------------------------------------- flag off
_DUMP = r'''
import json, random, sys
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from verl import DataProto
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
from quarl.memsp import aggregate_proposer as ap, search_proposer as sp

def trainer(**kw):
    t = object.__new__(MemSPRayTrainer)
    t.run_namespace = t.memory_namespace = "run"; t.global_steps = 4; t.data_seed = 1; t.qprop_n = 24
    t.qprop_temperature = 0.9; t.terminal_proposer_mode = "search"; t.terminal_proposer_in_episode_min_fraction = 0.35
    t.multi_hop_cfg = {"proposer_search_topk": 32, "retrieval_backend": "dense", "min_score": 0.0,
                       "dense_query_prefix": "", "dense_weight": 0.5}
    t.stage4_quota = {"single_hop": 0.4, "temporal": 0.3, "multi_hop": 0.2, "open_domain": 0.1}
    for k, v in kw.items(): setattr(t, k, v)
    def mem(endpoint, payload):
        if endpoint == "commit": return {"ok": True, "store_id": "a" * 32, "revision": 1}
        if endpoint == "search":
            return {"ok": True, "result": [[{"id": m} for m in ("m9", "m13", "m3")] for _ in payload["queries"]]}
        return {"ok": True}
    t._mem = mem
    t._prepare_solving_batch_from_data = lambda rows, **k: rows
    t._generate_role_trajectories = lambda rows, timing, **k: rows
    return t

def episode():
    sessions = [{"session_id": f"s{i}", "timestamp": f"10:00 am on {i + 1} May, 2023",
                 "turns": [{"speaker": "Mia", "text": f"Mia: I moved to city {i} yesterday."},
                           {"speaker": "Leo", "text": f"Leo: Last week I ran race {i}."}]} for i in range(10)]
    return {"episode_id": "ep", "window_id": "conv::k9::exam", "stream_id": "conv", "sessions": sessions,
            "session_ids": [s["session_id"] for s in sessions], "start_session_index": 0, "end_session_index": 9,
            "writer_start_session_index": 6}

out = {}
for name, kw in (("list_v3", dict(multihop_list_share=0.5, multihop_list_task_version=3)),
                 ("list_v2_order_env", dict(multihop_list_share=0.5, multihop_list_task_version=2, order_task_env=True)),
                 ("order_only", dict(multihop_list_share=0.0))):
    rows, tasks = trainer(**kw)._propose_terminal_questions_search([episode()], {})
    out[name] = [rows, tasks]
drafts = [{"draft_index": 3, "slot": 1, "focus": 4, "window": None, "c_labels": {"c1": "s4:1", "c2": "s4:2"},
           "q": "Where has Mia lived?", "a": "city 4", "evidence_span_ids": ["s4:1"],
           "drafts": [{"q": "Where has Mia lived?", "a": "city 4", "evidence_span_ids": ["s4:1"]},
                      {"q": "What races has Leo run?", "a": "race 4", "evidence_span_ids": ["s4:2"]}]}]
out["compose_v3"] = list(trainer(multihop_list_share=0.5, multihop_list_task_version=3)._propose_terminal_questions_search(
    [episode()], {}, kinds=("multi_hop",), list_drafts_by_exam=[drafts]))
out["unpinned"] = [sp.unpinned_relative_time(q, "1:00 pm on 16 September, 2022", ["2:00 pm on 2 July, 2022"])
                   for q in ("Where does Mia currently live?", "What did Mia buy yesterday?", "Where is Mia these days?",
                             "What does Mia do right now?", "In July 2022, what did Mia buy yesterday?")]
# the gate parse of compose and list rows (outcome gates, every gate V passes)
compose_tasks = out["compose_v3"][1]
tasks = [t for t in out["list_v3"][1] if t.get("list_stage") == "draft"][:1] + compose_tasks * 3
responses = ['<think>x</think>\n{"questions": [{"question": "Where has Mia lived?", "answer": "city 4", "evidence_ids": ["c1"]}]}',
             '<think>x</think>\n{"question": "Where has Mia lived?", "answer": "city 4 and city 6", "evidence_ids": ["c1", "m13"]}',
             '<think>x</think>\n{"question": "Where has Mia lived?", "answer": "city 4", "evidence_ids": ["c1"]}',
             '<think>x</think>\n{"question": "Where does Mia currently live?", "answer": "city 6", "evidence_ids": ["c1", "m13"]}']
t = trainer(); t.search_proposer_gates = "outcome"
t.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: list(responses))
t.qprop_enable_gate_mh = False; t.qprop_gate_a_hard_reject = True; t.qprop_answer_form_hard_reject_qtypes = ()
t.judge_workers = 1; t.qprop_same_step_semantic_dedup = False
t._solver_verify_gates_staged = lambda parsed, timing: ({k: {"passed": True} for k in parsed}, {})
t._verify_full_history = lambda specs, timing: {k: {"passed": True, "score": 1.0} for k in specs}
t._judge_list_gates = lambda specs, timing: {k: {"support": {"passed": True}, "completeness": {"passed": True}} for k in specs}
MemSPRayTrainer.factory = None
batch = DataProto(batch=TensorDict({"responses": torch.zeros((len(responses), 2))}, batch_size=[len(responses)]))
cands = t._gate_proposals(batch, tasks, {}, dedup_group_ids=[0, 1, 2, 3])
out["cands"] = [{k: v for k, v in c.items() if k not in ("rng",)} for c in cands]
print(json.dumps(out, sort_keys=True, default=str))
'''


_OPEN_DOMAIN_20261106 = (
    ("Ask about what the facts speak against as readily as what they speak for: 'Likely no' is as good "
     "an answer as 'Likely yes'. For a would/likely question the answer is 'Likely yes' or 'Likely no' (or 'Yes'/'No' "
     "when it is certain) followed by",
     "For a would/likely question the answer is 'Likely yes' or 'Likely no' (or 'Yes'/'No' when it is "
     "certain) followed by"),
    ("c1 and c3: he trains at 5 am every day before work, so he would likely not sleep in on weekday mornings; "
     "the photo only shows the track.\n"
     '{"question": "Would Teodor likely sleep in on weekday mornings?", '
     '"answer": "Likely no; he trains at 5 am every day", "evidence_ids": ["c1", "c3"]}',
     "c1 and c3: he trains at 5 am every day before work, so he is likely an early riser; the photo only shows "
     "the track.\n"
     '{"question": "Would Teodor likely be considered an early riser?", '
     '"answer": "Likely yes; he trains at 5 am every day", "evidence_ids": ["c1", "c3"]}'),
)


def _dump(root: pathlib.Path) -> str:
    import verl

    verl_root = os.path.dirname(os.path.dirname(verl.__file__))
    env = dict(os.environ, PYTHONPATH=f"{root}:{verl_root}", PYTHONHASHSEED="0")
    result = subprocess.run([sys.executable, "-c", _DUMP], cwd=str(root), env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(not (V66 / "quarl").is_dir(), reason="the pre-change v66 snapshot is not staged")
def test_flag_off_rows_tasks_and_gate_records_are_byte_identical_to_v66():
    """Flag off: the proposer rows (every prompt), tasks, compose rows, the unpinned-time rule and the gate records
    of list/compose rows equal those of the pre-change code (staged_repo_20261102_multisession_v66)."""
    now_text = _dump(ROOT)
    # 2026-11-06 (ledger 433): the open-domain task and its third demonstration changed on purpose in every path
    # (no run before qgen_unified asked open-domain questions); undo exactly those edits before comparing
    for new_text, old_text in _OPEN_DOMAIN_20261106:
        now_text = now_text.replace(json.dumps(new_text)[1:-1], json.dumps(old_text)[1:-1])
    now, before = json.loads(now_text), json.loads(_dump(V66))
    assert now.keys() == before.keys()
    for key in now:
        assert now[key] == before[key], key
    assert now["unpinned"][0] == "currently"
