"""Several drafts per list multi-hop slot (2026-10-18, agent B; memsp.multi_session.multihop_list_task_version=3).

Stage A writes up to three drafts of different kinds from the shown session; the environment searches the raw store
with each draft question (shown session hidden); ONE stage-B call sees every draft with its matching turns and itself
chooses the question other sessions add to (aggregate_proposer v3). Version 2 (one draft) is unchanged.
Also: the funnel's unique-evidence count is per conversation (span ids repeat across streams).
"""
import json
import re

import pytest

from quarl.memsp import aggregate_proposer as ap
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer, question_funnel_metrics
from test_multihop_list_share import _list_trainer
from test_multisession_search_proposer import _episode, _final, _gate_trainer


def _drafts(*items):
    return "<think>x</think>\nreading.\n" + json.dumps({"questions": [
        {"question": q, "answer": a, "evidence_ids": ids} for q, a, ids in items]})


def test_parse_draft_list_reads_the_last_questions_object_strictly():
    labels = {"c1": "s2:1", "c2": "s2:2", "m1": "s0:1"}
    text = _drafts(("Where has Mia lived?", "Rome", ["c1"]), ("What pets has Mia had?", "a cat", ["c2"]),
                   ("where has mia lived?", "Rome", ["c1"]), ("What has Mia read?", "x", ["c9"]),
                   ("What races has Mia run?", "a 5k", ["c1"]))
    out = ap.parse_draft_list(text, evidence_label_map=labels)
    # at most MAX_DRAFTS considered; the repeat and the unknown citation are left out
    assert [d["q"] for d in out] == ["Where has Mia lived?", "What pets has Mia had?"]
    assert out[0]["evidence_span_ids"] == ["s2:1"] and out[0]["labels"] == ["c1"]
    assert ap.parse_draft_list("<think>x</think>\n" + ap.NONE_DRAFTS_JSON, evidence_label_map=labels) == []
    assert ap.parse_draft_list(_final("Where has Mia lived?", "Rome", ["c1"]), evidence_label_map=labels) is None
    assert ap.parse_draft_list('{"questions": [], "x": 1}', evidence_label_map=labels) is None
    assert ap.parse_draft_list('{"questions": [ {"question"', evidence_label_map=labels) is None


def test_v3_prompts_render_without_think_and_with_invented_names_only():
    from quarl.utils.chat_template import QuarkChatTemplate

    assert QuarkChatTemplate.set_template("qwen3_think")
    for messages in (ap.aggregate_question_demonstration_v3(), ap.aggregate_compose_demonstration_v3()):
        assert [m["role"] for m in messages] == ["user", "assistant"] * (len(messages) // 2)
        for m in messages:
            assert "<think>" not in m["content"]
        rendered = QuarkChatTemplate.apply_chat_template(
            [{"role": "system", "content": ap.aggregate_question_system_v3()}] + messages, tools=None,
            add_generation_prompt=True)
        assert rendered.count("<think>") <= 1  # only the generation prompt may open one
    # every demonstration answer is the prompted JSON: stage A a questions object, stage B the one-question object
    labels = {f"c{i}": f"s6:{i}" for i in range(1, 6)}
    for m in ap.aggregate_question_demonstration_v3()[1::2]:
        assert ap.parse_draft_list(m["content"], evidence_label_map=labels)
    for m in ap.aggregate_compose_demonstration_v3()[1::2]:
        obj = json.loads(m["content"][m["content"].rindex("{"):])
        assert set(obj) == {"question", "answer", "evidence_ids"}
    text = " ".join(m["content"] for m in ap.aggregate_compose_demonstration_v3()) + ap.aggregate_compose_system_v3()
    names = set(re.findall(r"\] ([A-Z][a-z]+):", text))  # speakers of shown turns
    assert names <= {"Ilse", "Teodor"}, names


def _v3_trainer():
    trainer, calls = _list_trainer(0.5)
    trainer.multihop_list_task_version = 3
    return trainer, calls


def test_v3_share_builds_several_draft_rows():
    trainer, _calls = _v3_trainer()
    gen, tasks = trainer._propose_terminal_questions_search([_episode()], {})
    drafts = [i for i, task in enumerate(tasks) if task.get("list_stage") == "draft"]
    assert len(drafts) == 4 and len(tasks) == 8  # same slots and share as version 2
    for i in drafts:
        assert gen[1][i]["prompt"][0]["content"] == ap.aggregate_question_system_v3()
        assert tasks[i]["list_task_version"] == 3
    trainer2, _ = _list_trainer(0.5)  # version 2 unchanged
    gen2, tasks2 = trainer2._propose_terminal_questions_search([_episode()], {})
    i = next(i for i, task in enumerate(tasks2) if task.get("list_stage") == "draft")
    assert gen2[1][i]["prompt"][0]["content"] == ap.aggregate_question_system(ap.LIST_TASK_VERSION)


def _v3_compose(hits_by_query):
    trainer, calls = _v3_trainer()

    def mem(endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == "commit":
            return {"ok": True, "store_id": "a" * 32, "revision": 1}
        if endpoint == "search":
            return {"ok": True, "store_id": "a" * 32, "revision": 1,
                    "result": [[{"id": mid} for mid in hits_by_query[q]] for q in payload["queries"]]}
        return {"ok": True}

    trainer._mem = mem
    subs = [{"q": "Where has Mia lived?", "a": "Rome", "evidence_span_ids": ["s2:1"]},
            {"q": "What pets has Mia had?", "a": "none yet", "evidence_span_ids": ["s2:1"]}]
    draft = {"draft_index": 5, "slot": 3, "focus": 2, "window": None, "c_labels": {"c1": "s2:1"},
             "q": subs[0]["q"], "a": subs[0]["a"], "evidence_span_ids": ["s2:1"], "drafts": subs}
    gen, tasks = trainer._propose_terminal_questions_search([_episode()], {}, kinds=("multi_hop",),
                                                            list_drafts_by_exam=[[draft]])
    return calls, gen, tasks


def test_v3_compose_searches_every_draft_and_shows_them_in_one_choose_row():
    calls, gen, tasks = _v3_compose({"Where has Mia lived?": ["m4", "m1"], "What pets has Mia had?": ["m2", "m4"]})
    searches = [payload for endpoint, payload in calls if endpoint == "search"]
    assert len(searches) == 1 and searches[0]["queries"] == ["Where has Mia lived?", "What pets has Mia had?"]
    (task,) = tasks
    row = gen[1][0]
    assert row["prompt"][0]["content"] == ap.aggregate_compose_system_v3()
    user = row["prompt"][-1]["content"]
    assert "Question 1: Where has Mia lived?" in user and "Question 2: What pets has Mia had?" in user
    q1, q2 = user.split("Question 2:")
    assert "[m1] Mia: I live in Paris." in q1 and "[m2] Mia: I adopted a cat named Luna." in q2
    assert "[m4]" not in user  # the shown session stays hidden
    assert task["list_shown_m_labels"] == ["m1", "m2"] and task["list_draft_count"] == 2
    assert task["list_stage"] == "compose" and task["list_draft_index"] == 5
    # no draft found another session: no compose row
    _calls, gen2, tasks2 = _v3_compose({"Where has Mia lived?": ["m4"], "What pets has Mia had?": ["m4"]})
    assert gen2 is None and tasks2 == []


def test_v3_draft_records_parse_and_abstain():
    trainer, _ = _v3_trainer()
    _g, base_tasks = trainer._propose_terminal_questions_search([_episode()], {})
    draft = next(task for task in base_tasks if task.get("list_stage") == "draft")
    c_label = sorted(draft["list_focus_c_labels"])[0]
    responses = [_drafts(("Where has Mia lived?", "Rome", [c_label]), ("What pets has Mia had?", "a cat", [c_label])),
                 "<think>x</think>\n" + ap.NONE_DRAFTS_JSON]
    parsed = MemSPRayTrainer._parse_list_draft(responses[0], draft)
    span = draft["list_focus_c_labels"][c_label]
    assert parsed["q"] == "Where has Mia lived?" and parsed["evidence_span_ids"] == [span]
    assert [d["q"] for d in parsed["drafts"]] == ["Where has Mia lived?", "What pets has Mia had?"]
    assert MemSPRayTrainer._parse_list_draft(responses[1], draft) is None
    trainer2, batch, _seen, _resets = _gate_trainer(responses, [draft, draft], {0: True, 1: True})
    cands = trainer2._gate_proposals(batch, [draft, draft], {}, dedup_group_ids=[0, 0])
    assert cands[0]["selection_stage"] == "list_draft" and cands[0]["list_draft"] == parsed
    assert cands[1]["selection_stage"] == "abstained_no_valid_question"


def test_list_task_version_config_default_and_validation():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    config = (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*multihop_list_task_version: 2\b", config, re.M)
    launcher = (root / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "memsp.multi_session.multihop_list_task_version=${MULTI_SESSION_MULTIHOP_LIST_TASK_VERSION}" in launcher
    source = (root / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert "multihop_list_task_version must be 2 or 3" in source


def test_unique_evidence_is_counted_per_conversation():
    rows = [
        {"q": "When did Sara move?", "a": "x", "valid": True, "qtype": "temporal", "stream_id": "a",
         "selected_evidence_ids": ["s9:5"]},
        {"q": "When did Paul move?", "a": "x", "valid": True, "qtype": "temporal", "stream_id": "b",
         "selected_evidence_ids": ["s9:5"]},
        {"q": "What did Sara move to?", "a": "x", "valid": True, "qtype": "single_hop", "stream_id": "a",
         "selected_evidence_ids": ["s9:5"]},
    ]
    out = question_funnel_metrics(rows)
    assert out["qprop/funnel/unique_evidence_count"] == 2.0  # same turn id in two conversations = two sets
    assert out["qprop/funnel/unique_question_count"] == 3.0


def test_parse_draft_list_reads_a_pretty_printed_object():
    # 2026-10-29 (ledger 301): live stage-A drafts end with indented JSON; all 35 parse rejects of m4LR s25 were this
    labels = {"c1": "s2:1", "c2": "s2:2"}
    obj = {"questions": [{"question": "Where has Mia lived?", "answer": "Rome", "evidence_ids": ["c1"]},
                         {"question": "What pets has Mia had?", "answer": "a cat", "evidence_ids": ["c2"]}]}
    text = "<think>x</think>\n\n" + json.dumps(obj, indent=2)
    out = ap.parse_draft_list(text, evidence_label_map=labels)
    assert [d["q"] for d in out] == ["Where has Mia lived?", "What pets has Mia had?"]
    assert ap.parse_draft_list('{\n  "questions": []\n}', evidence_label_map=labels) == []
