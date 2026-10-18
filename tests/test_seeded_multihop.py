"""Seeded multi-hop generalization (MXS, 2026-10-13): the multi-hop slots of an exam are shown
the exam's own accepted facts and ask the question one of them answers only in part.

Design: outputs/hourly_monitor/system_review/deep_dive_20261012/multihop_distractor_design.md
section 2 and section 5 ("Trainer changes"). Behind memsp.multi_session.proposer_multihop_seeded
(off until the offline bench passes); with the flag off the exam flow is unchanged.
"""
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp import search_proposer as sp
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    multihop_supply_metrics,
    question_funnel_metrics,
)
from test_multisession_search_proposer import _episode, _final, _gate_trainer, _trainer

ROOT = Path(__file__).resolve().parents[1]


def _seed_episode():
    """The search-proposer test episode with parsable LoCoMo timestamps (1, 2 and 3 May 2023)."""
    episode = _episode()
    for index, session in enumerate(episode["sessions"]):
        session["timestamp"] = f"10:00 am on {index + 1} May, 2023"
    return episode


# ----------------------------------------------------------------------------------------- prompts

def test_seed_demonstrations_render_live_with_no_think_and_topk_result_rows():
    """The two demonstrations are rendered by the trainer's own QuarkChatTemplate qwen3_think, carry no
    think block, search with the renderer's tag, read each result in plain text before the JSON, and every
    result block holds exactly proposer_search_topk rows in the live tool's shape (id, fact, recorded_at)."""
    from quarl.utils.chat_template import QuarkChatTemplate

    recipe = (ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text()
    assert f"PROPOSER_SEARCH_TOPK:-{sp.SEED_SEARCH_TOPK}" in recipe  # the live recall budget
    for n_seeds in (3, 1):
        demo = sp.seed_proposer_demonstration(n_seeds)
        assert [m["role"] for m in demo] == ["user", "assistant", "user", "assistant"]
        for reply in (m["content"] for m in demo if m["role"] == "assistant"):
            assert "<think>" not in reply and "<tool_call>" not in reply
            assert reply.startswith("<search>")
            blocks = re.findall(r"<information>\n(.*?)</information>", reply, re.S)
            assert blocks
            for block in blocks:
                payload = json.loads(block)
                assert len(payload["result"]) == sp.SEED_SEARCH_TOPK
                assert all(set(row) == {"id", "fact", "recorded_at"} for row in payload["result"])
                assert {"result", "search_calls_remaining", "queries_executed"} <= set(payload)
            # the result is read in plain text before the JSON; the query equals the final question
            reading = reply.split("</information>")[-1].split('{"question"')[0].strip()
            assert len(reading) > 40
            final = json.loads(reply[reply.index('{"question"'):])
            queries = re.findall(r"<search>(.*?)</search>", reply)
            assert final["question"] in queries and final["evidence_ids"][0].startswith("c")
            assert all(e.startswith("m") for e in final["evidence_ids"][1:])
        for user in (m["content"] for m in demo if m["role"] == "user"):
            assert user.startswith("Asking date:") and "Checked facts:" in user
            assert user.endswith(sp.SEED_REMINDER)
            assert user.count("[c") == (3 if n_seeds == 3 else 1)
    # demo B (3 seeds): the first fact's search finds no other instance, the second gives a count
    demo = sp.seed_proposer_demonstration(3)
    assert demo[3]["content"].count("<search>") == 2 and '"answer": "three"' in demo[3]["content"]
    assert "previously_returned_ids_omitted" in demo[3]["content"]
    # demo A: a list over three sessions; the restatement, the plan and the other person's instance left out
    assert "only a plan" in demo[1]["content"] and "same fish stew again" in demo[1]["content"]
    final_a = json.loads(demo[1]["content"][demo[1]["content"].index('{"question"'):])
    assert len(final_a["evidence_ids"]) == 3
    # rendered by the live template: every demonstration answer is closed, no think anywhere
    previous = QuarkChatTemplate.get_current_template()
    try:
        assert QuarkChatTemplate.set_template("qwen3_think")
        row, _ = sp.build_seed_proposer_row(
            window_id="w", stream_id="s", index=0, seeds=sp._A_SEEDS, focus_header="Asking date: x",
            episode_id="e", asking_timestamp=sp._A.ts[-1])
        prompt = QuarkChatTemplate.apply_chat_template(row["prompt"], tools=None, add_generation_prompt=True)
    finally:
        QuarkChatTemplate.set_template(previous)
    assert "<think>" not in prompt
    assert prompt.count("<|im_start|>user\n") == 3 and prompt.endswith("<|im_start|>assistant\n")
    assert prompt.count("<|im_end|>\n<|im_start|>user\n") == 3


def test_seed_demo_headers_state_the_gap_to_their_asking_date():
    import datetime

    def day(text):
        return datetime.datetime.strptime(text.split(", ", 1)[1], "%d %B %Y").date()

    n = 0
    for m in sp.seed_proposer_demonstration(3):
        asked = re.search(r"Asking date: ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4})", m["content"])
        for date, suffix in re.findall(r"\[Session of ([A-Za-z]+, \d{1,2} [A-Za-z]+ \d{4}); ([^;\]]+)\]", m["content"]):
            gap = (day(asked.group(1)) - day(date)).days
            assert suffix == ("the latest session" if gap == 0 else f"{gap} days before the asking date"), date
            n += 1
    assert n == 6
    # the seed header uses the shown-session header's own gap logic
    assert sp.asking_gap("2:40 pm on 2 July, 2022", "1:00 pm on 16 September, 2022") == "; 76 days before the asking date"
    assert sp.asking_gap("1:00 pm on 16 September, 2022", "1:00 pm on 16 September, 2022") == "; the latest session"
    assert sp.asking_gap("2 July 2022", None) == ""


def test_seeded_prompt_states_the_whole_task_and_the_contract():
    system = sp.seed_proposer_system()
    assert sp.MULTIHOP_SEED_TASK in system and f"the {sp.SEED_SEARCH_TOPK} turns" in system
    assert "You do not see the conversation" in system and "between <search> and </search>" in system
    assert "the turns shown with the facts are left out" in system
    assert sp.NONE_ANSWER_JSON in sp.MULTIHOP_SEED_TASK and "Search with exactly that question" in sp.MULTIHOP_SEED_TASK
    assert "every time the same thing happened" in sp.MULTIHOP_SEED_TASK and "how many times" in sp.MULTIHOP_SEED_TASK
    assert "before or after it changed" in sp.MULTIHOP_SEED_TASK
    assert "c-id of the fact you started from and the m-id of every other turn" in system
    assert "<tool_call>" not in system and "<search>query</search>" not in system


def test_real_name_scan_covers_the_seeded_constants():
    """Invented people only: no speaker of any conversation (training, historical, held-out) appears
    in the seeded system text, task, reminder or demonstrations."""
    names = set()
    for path in (ROOT / "data" / "raw" / "locomo10.json", ROOT / "data" / "raw" / "locomo_historical25_unlabeled.json"):
        if not path.exists():
            continue
        for conv in json.load(open(path)):
            c = conv.get("conversation") or {}
            names |= {str(c[k]) for k in ("speaker_a", "speaker_b") if c.get(k)}
    assert names
    texts = [sp.seed_proposer_system(), sp.SEED_REMINDER]
    for n_seeds in (3, 1):
        texts += [m["content"] for m in sp.seed_proposer_demonstration(n_seeds)]
    blob = "\n".join(texts)
    hits = sorted(name for name in names if re.search(rf"\b{re.escape(name)}\b", blob))
    assert not hits, hits


# ------------------------------------------------------------------------------------------- seeds

def test_seed_pool_takes_only_valid_unrelabeled_single_hop_or_temporal_candidates():
    cands = [
        {"valid": True, "qtype": "single_hop", "q": "Where?", "a": "Rome", "selected_evidence_ids": ["s1:1"]},
        {"valid": True, "qtype": "temporal", "q": "When?", "a": "May 2023", "selected_evidence_ids": ["s2:3"]},
        {"valid": True, "qtype": "single_hop", "relabeled": True, "slot_qtype": "multi_hop", "q": "Which first?",
         "a": "x", "selected_evidence_ids": ["s1:2"]},                                   # salvaged: never a seed
        {"valid": True, "qtype": "multi_hop", "q": "What all?", "a": "a, b", "selected_evidence_ids": ["s1:1", "s2:1"]},
        {"valid": False, "qtype": "single_hop", "q": "Who?", "a": "Bo", "selected_evidence_ids": ["s1:4"]},
        {"valid": True, "qtype": "single_hop", "eligible_for_role_training": False, "q": "x", "a": "y",
         "selected_evidence_ids": ["s1:5"]},
        {"valid": True, "qtype": "single_hop", "q": "", "a": "y", "selected_evidence_ids": ["s1:6"]},
    ]
    pool = sp.seed_pool(cands)
    assert [(s["candidate_index"], s["qtype"], s["span_ids"]) for s in pool] == [
        (0, "single_hop", ["s1:1"]), (1, "temporal", ["s2:3"]),
    ]


def test_sample_slot_seeds_gives_distinct_seeds_per_slot_and_cycles_a_small_pool():
    pool = [{"candidate_index": i, "span_ids": [f"s1:{i}"]} for i in range(5)]
    slots = sp.sample_slot_seeds(pool, 4, 3, random.Random(3))
    assert len(slots) == 4 and all(len(s) == 3 for s in slots)
    assert all(len({x["candidate_index"] for x in s}) == 3 for s in slots)
    shown = [x["candidate_index"] for s in slots for x in s]
    assert set(shown) == set(range(5))  # every fact shown; 12 showings over 5 facts
    assert max(shown.count(i) for i in range(5)) - min(shown.count(i) for i in range(5)) <= 1
    small = sp.sample_slot_seeds(pool[:2], 3, 3, random.Random(0))
    assert len(small) == 3 and all(sorted(x["candidate_index"] for x in s) == [0, 1] for s in small)
    assert sp.sample_slot_seeds([], 3, 3, random.Random(0)) == []
    assert sp.sample_slot_seeds(pool, 2, 3, random.Random(7)) == sp.sample_slot_seeds(pool, 2, 3, random.Random(7))


def test_seed_rows_hide_only_the_seed_turns_and_show_the_seeds_sessions():
    """A seeded slot's prompt shows the facts (asking line, per-fact dated header, Q/A, the turn with its
    c-id); only the seeds' cited turns are hidden from its searches (a hop is a span: the rest of a seed's
    session stays searchable); the task's shown side is the seeds' turns and their sessions."""
    trainer, calls = _trainer()
    episode = _seed_episode()
    seeds = [[
        {"candidate_index": 2, "q": "What is Mia's cat called?", "a": "Luna", "qtype": "single_hop", "span_ids": ["s0:2"]},
        {"candidate_index": 5, "q": "Where did Mia move?", "a": "Rome", "qtype": "single_hop", "span_ids": ["s2:1"]},
    ]]
    (_tag, rows, kw), tasks = trainer._propose_terminal_questions_search(
        [episode], {}, kinds=("multi_hop",), seeds_by_exam=[seeds])
    assert kw["phase"] == "qproposer_search" and len(rows) == len(tasks) == 1
    row, task = rows[0], tasks[0]
    assert row["extra_info"]["composition_mode"] == "seeded_multihop" and row["extra_info"]["qtype"] == "multi_hop"
    kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
    assert kwargs["multihop_proposer_search"] is True and kwargs["episode_id"].endswith("::seeded")
    # the raw store holds every turn (m1..m4); only the two seed turns are hidden
    assert task["search_label_map"]["m2"] == "s0:2" and task["search_label_map"]["m4"] == "s2:1"
    assert sorted(kwargs["hidden_entry_ids"]) == ["m2", "m4"]
    assert {task["search_label_map"][c] for c in task["search_focus_labels"]} == {"s0:2", "s2:1"}
    assert task["seeded_multihop"] is True and task["seed_span_ids"] == ["s0:2", "s2:1"]
    assert [s["session_id"] for s in task["sessions"]] == ["s0", "s2"]
    assert [s["span_id"] for s in task["context_spans"]] == ["s0:2", "s2:1"]
    assert task["search_focus_session_index"] == 0 and task["search_focus_window"] is None
    assert [s["candidate_index"] for s in task["seeds"]] == [2, 5]
    system, user = row["prompt"][0]["content"], row["prompt"][-1]["content"]
    assert system == sp.seed_proposer_system()
    assert [m["role"] for m in row["prompt"]] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert user.startswith("Asking date: Wednesday, 3 May 2023 (the end of the latest session; the conversation has 3")
    assert "\n\nChecked facts:\n\n[Session of Monday, 1 May 2023; 2 days before the asking date]\n" in user
    assert "Question: What is Mia's cat called? Answer: Luna\n[c1] Mia: I adopted a cat named Luna." in user
    assert "[Session of Wednesday, 3 May 2023; the latest session]\nQuestion: Where did Mia move? Answer: Rome\n[c2] Mia: We moved to Rome last week." in user
    assert user.endswith(sp.SEED_REMINDER) and "[Session of" not in user.split("Checked facts:")[0]
    # stage A of the seeded exam: single-hop and temporal rows only; the multi-hop slots are written back
    episode_a = _seed_episode()
    (_tag, rows_a, _kw), tasks_a = trainer._propose_terminal_questions_search(
        [episode_a], {}, kinds=("single_hop", "temporal"))
    assert all(t["qtype"] != "multi_hop" for t in tasks_a) and len(rows_a) == len(tasks_a)
    assert episode_a["seeded_multihop_slots"] == 3 - len(tasks_a) and episode_a["seeded_multihop_slots"] >= 1
    # without ``kinds`` the call is the unchanged exam (every scheduled slot, no write-back)
    episode_all = _seed_episode()
    (_tag, rows_all, _kw), tasks_all = trainer._propose_terminal_questions_search([episode_all], {})
    assert len(tasks_all) == 3 and "seeded_multihop_slots" not in episode_all
    assert not any(t.get("seeded_multihop") for t in tasks_all)


# ------------------------------------------------------------------------------------------- gates

def _seeded_tasks(trainer, n):
    """n copies of a seeded multi-hop task over the test episode: seeds c1 = s0:2 (cat Luna) and c2 = s2:1."""
    seeds = [[
        {"candidate_index": 2, "q": "What is Mia's cat called?", "a": "Luna", "qtype": "single_hop", "span_ids": ["s0:2"]},
        {"candidate_index": 5, "q": "Where did Mia move?", "a": "Rome", "qtype": "single_hop", "span_ids": ["s2:1"]},
    ]]
    _gen, tasks = trainer._propose_terminal_questions_search(
        [_seed_episode()], {}, kinds=("multi_hop",), seeds_by_exam=[seeds])
    return [dict(tasks[0]) for _ in range(n)]


def test_seed_only_candidate_is_not_salvaged_and_a_searched_turn_of_the_seed_session_counts(monkeypatch):
    """A seeded slot has no shown session to salvage from: a question citing only seed turns (one, or two
    facts joined) is a cross_time_source_contract failure, never single-hop data. A seed turn plus a turn
    its own search returned reaches the gates, also when that turn is in the seed's own session (a hop is a
    span); the one-hop readers then get every cited session whole."""
    trainer, calls = _trainer()
    tasks = _seeded_tasks(trainer, 5)
    info = json.dumps({"result": [
        {"id": "m1", "fact": "Mia: I live in Paris.", "recorded_at": ["1 May 2023"]},
        {"id": "m3", "fact": "Mia: Work is busy.", "recorded_at": ["2 May 2023"]},
    ]})
    searched = "<think>check</think><search>What pets has Mia had?</search><information>" + info + "</information>\n"
    responses = [
        searched + _final("What is Mia's cat called?", "Luna", ["c1"]),                    # seed only
        searched + _final("Where did Mia live before Rome?", "Paris", ["c1", "c2"]),       # two seeds joined
        searched + _final("Where has Mia lived?", "Paris and Rome", ["c2", "m1"]),         # seed + searched turn
        searched + _final("Where has Mia lived?", "Paris and Rome", ["m1", "m3"]),         # no seed cited
        searched + _final("What has Mia told about her life in Paris?", "a cat named Luna; work is busy",
                          ["c1", "m1"]),                                                  # seed + its own session
    ]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {k: True for k in range(5)})
    import quarl.memsp.live_proposer as lp
    monkeypatch.setattr(lp, "gate_candidate", lambda *a, **k: pytest.fail("no rubric gate expected"))
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    trainer2.search_proposer_gates = "outcome"
    trainer2.multihop_one_session_check = True
    readers = {}

    def one_hop(specs, results, timing):
        for k, spec in specs.items():
            readers[k] = spec
            results[k]["one_hop"] = [
                {"hop": str(s["span_id"]), "session_id": s["session_id"], "shown": True, "answerable": False,
                 "scores": [0.0, 0.0, 0.0]} for s in spec["spans"]]

    trainer2._multihop_one_hop_check = one_hop
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert seen["specs"] == [2, 4]  # only the searched candidates reach gate V
    for k in (0, 1):
        assert cands[k]["valid"] is False and cands[k]["selection_stage"] == "cross_time_source_contract"
        assert not cands[k].get("relabeled") and cands[k]["qtype"] == "multi_hop" and cands[k].get("reject_stage") is None
    assert cands[3]["valid"] is False and cands[3]["selection_stage"] == "not_about_shown_session"
    assert cands[2]["valid"] and cands[2]["qtype"] == "multi_hop" and not cands[2].get("relabeled")
    assert cands[2]["selected_evidence_ids"] == ["s2:1", "s0:1"] and cands[2]["seeded_multihop"] is True
    assert cands[2]["seed_span_ids"] == ["s0:2", "s2:1"] and [s["candidate_index"] for s in cands[2]["seeds"]] == [2, 5]
    assert cands[2]["search_calls"] == 1
    assert cands[4]["valid"] and cands[4]["qtype"] == "multi_hop"  # two spans of one session
    # gate C / the readers see what the proposer saw: the seed turns are the shown side, and every cited
    # session is given whole to the one-hop readers (the seed's own session included)
    assert [s["span_id"] for s in readers[2]["shown_spans"]] == ["s0:2", "s2:1"]
    assert {s["span_id"] for s in readers[2]["other_session_spans"]} == {"s0:1", "s0:2", "s2:1"}
    assert {s["span_id"] for s in readers[4]["other_session_spans"]} == {"s0:1", "s0:2"}
    assert cands[0]["search_calls"] == 1  # counted for every search-proposer row, question or not


def test_abstention_and_no_search_rows_carry_their_search_count():
    trainer, calls = _trainer()
    tasks = _seeded_tasks(trainer, 2)
    responses = ["<think>nothing</think>" + sp.NONE_ANSWER_JSON, "<think>x</think>not json at all"]
    trainer2, batch, seen, resets = _gate_trainer(responses, tasks, {})
    trainer2.search_proposer_gates = "outcome"
    cands = trainer2._gate_proposals(batch, tasks, {})
    assert cands[0]["selection_stage"] == "abstained_no_valid_question" and cands[0]["search_calls"] == 0
    assert cands[1]["reject_stage"] == "parse" and cands[1]["search_calls"] == 0
    assert seen.get("specs", []) == []


# ----------------------------------------------------------------------------------------- metrics

def test_real_multihop_metric_counts_salvage_as_failure_and_reports_shapes():
    cands = [
        {"valid": True, "qtype": "multi_hop", "q": "What has Mia grown on her balcony?", "a": "tomatoes, basil and a lemon tree",
         "selected_evidence_ids": ["s1:2", "s4:1", "s7:3"]},
        {"valid": True, "qtype": "single_hop", "relabeled": True, "slot_qtype": "multi_hop", "relabeled_from": "multi_hop",
         "q": "Which came first, A or B?", "a": "A", "selected_evidence_ids": ["s1:1"]},     # salvaged = failure
        {"valid": False, "qtype": "multi_hop", "reject_stage": "gate_V", "q": "How many races has Teodor run?", "a": "three",
         "selected_evidence_ids": ["s2:1", "s3:1"]},
        {"valid": True, "qtype": "single_hop", "q": "Where?", "a": "Rome", "selected_evidence_ids": ["s1:1"]},
        {"valid": True, "qtype": "multi_hop", "q": "How many races has Teodor run?", "a": "three",
         "selected_evidence_ids": ["s2:1", "s3:1"]},
    ]
    supply = multihop_supply_metrics(cands, multihop_slots=4)
    assert supply["memsp/question_data/multihop_slots"] == 4
    assert supply["memsp/question_data/real_multihop_count"] == 2
    assert supply["memsp/question_data/real_multihop_per_slot"] == 0.5
    assert supply["memsp/question_data/multihop_shape_list_count"] == 1
    assert supply["memsp/question_data/multihop_shape_count_count"] == 1
    assert supply["memsp/question_data/multihop_shape_order_count"] == 0
    assert supply["memsp/question_data/multihop_sessions_cited_3_count"] == 1
    assert supply["memsp/question_data/multihop_sessions_cited_2_count"] == 1
    assert supply["memsp/question_data/multihop_sessions_cited_4plus_rate"] == 0.0
    assert multihop_supply_metrics([], multihop_slots=0)["memsp/question_data/real_multihop_per_slot"] == 0.0
    # the funnel's per-kind rates group by the SLOT's kind: the salvaged row is a multi-hop failure, not a
    # single-hop success; the aggregate scope is unchanged
    funnel = question_funnel_metrics(cands)
    assert funnel["qprop/funnel/attempted_count_multi_hop"] == 4
    assert funnel["qprop/funnel/valid_rate_multi_hop"] == 0.5
    assert funnel["qprop/funnel/reject_relabeled_single_hop_count_multi_hop"] == 1
    assert funnel["qprop/funnel/attempted_count_single_hop"] == 1 and funnel["qprop/funnel/valid_rate_single_hop"] == 1.0
    assert funnel["qprop/funnel/valid_count"] == 4


def test_multihop_question_shape_is_descriptive():
    shape = sp.multihop_question_shape
    assert shape("Which came first, the trip or the race?", "the trip") == "order"
    assert shape("How many races has Teodor run?", "three") == "count"
    assert shape("Where did Liam live before his studio apartment?", "a factory dorm") == "change"
    assert shape("What has Ilse grown on her balcony?", "tomatoes, basil and a lemon tree") == "list"
    assert shape("Where has John gone on road trips?", "his parents' town") == "other"
    assert shape("What is Evan's favorite food?", "pizza") == "other"


# ------------------------------------------------------------------------------------- exam flow

def _role_batch(extras, *, prompt_width=3, response_width=2):
    n = len(extras)
    prompts = torch.ones((n, prompt_width), dtype=torch.long)
    responses = torch.ones((n, response_width), dtype=torch.long)
    input_ids = torch.cat([prompts, responses], dim=-1)
    tensors = {
        "prompts": prompts, "responses": responses, "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "position_ids": torch.arange(input_ids.shape[-1]).repeat(n, 1),
        "response_mask": torch.ones_like(responses),
    }
    return DataProto(batch=TensorDict(tensors, batch_size=[n]), non_tensor_batch={
        "uid": np.array([f"u{i}" for i in range(n)], dtype=object),
        "extra_info": np.array(extras, dtype=object),
    })


def _collector(seeded):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_n = 8
    trainer.live_proposer_train_updates = False
    trainer.inference_only = False
    trainer.terminal_valid_questions_per_session = 0.0
    trainer.terminal_valid_questions_min = 0
    trainer.terminal_valid_questions_max = 0
    trainer.terminal_valid_questions_min_per_type = 0
    trainer.terminal_proposer_max_refill_rounds = 0
    trainer.terminal_proposer_refill_oversample = 2.0
    trainer.terminal_proposer_refill_max_slots = 0
    trainer.stage4_quota = {"single_hop": 0.5, "temporal": 0.25, "multi_hop": 0.25}
    trainer.terminal_proposer_mode = "search"
    trainer.terminal_proposer_multihop_seeded = seeded
    trainer.terminal_proposer_multihop_seeds_per_slot = 3
    trainer.global_steps, trainer.data_seed = 4, 1
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    return trainer


def test_seed_round_uses_only_the_same_exams_accepted_facts_and_skips_exams_without_any():
    """Stage A gates single-hop/temporal rows; the seed round shows each multi-hop slot seeds sampled
    from THAT exam's accepted candidates (never another exam's), an exam with no accepted fact gets no
    multi-hop rows this step, and the real-multi-hop supply counts every scheduled multi-hop slot."""
    trainer = _collector(True)
    calls = []

    def propose(episodes, timing, kinds=None, seeds_by_exam=None):
        calls.append({"kinds": kinds, "seeds": seeds_by_exam, "episodes": [dict(e) for e in episodes]})
        extras, tasks = [], []
        for exam_index, episode in enumerate(episodes):
            if set(kinds) == {"single_hop", "temporal"}:
                episode["seeded_multihop_slots"] = 2
                for slot in range(6):
                    extras.append({"exam_index": exam_index})
                    tasks.append({"exam_index": exam_index, "stream_id": episode["stream_id"], "qtype": "single_hop",
                                  "window_id": episode["window_id"]})
            else:
                assert "seed_pool_size" in episode
                for slot, seeds in enumerate(seeds_by_exam[exam_index]):
                    extras.append({"exam_index": exam_index})
                    tasks.append({"exam_index": exam_index, "stream_id": episode["stream_id"], "qtype": "multi_hop",
                                  "window_id": episode["window_id"], "seeded_multihop": True, "seeds": seeds})
        return _role_batch(extras), tasks

    trainer._propose_terminal_questions_search = propose
    trainer._propose_terminal_questions = lambda *a, **k: pytest.fail("the seeded exam uses the search proposer")

    def gate(generated, tasks, timing, **kwargs):
        out = []
        for index, task in enumerate(tasks):
            if task["qtype"] == "single_hop":
                exam = task["exam_index"]
                out.append({"valid": exam == 0, "eligible_for_role_training": True, "qtype": "single_hop",
                            "q": f"question {exam} {index}", "a": "answer", "reject_stage": None if exam == 0 else "gate_C",
                            "selected_evidence_ids": [f"s{exam}:{index}"], "window_id": task["window_id"]})
            else:
                real = index == 0
                out.append({"valid": True, "eligible_for_role_training": True, "qtype": "multi_hop" if real else "single_hop",
                            "relabeled": not real, "slot_qtype": "multi_hop", "q": f"multi {index}", "a": "x, y",
                            "selected_evidence_ids": ["s0:1", "s0:3"], "seeded_multihop": True})
        return out

    trainer._gate_proposals = gate
    episodes = [
        {"sessions": [{"session_id": "s0"}], "writer_start_session_index": 0, "window_id": "w0", "stream_id": "c0"},
        {"sessions": [{"session_id": "s1"}], "writer_start_session_index": 0, "window_id": "w1", "stream_id": "c1"},
    ]
    exams, stats = trainer._collect_gated_terminal_exams(episodes, {})
    assert [c["kinds"] for c in calls] == [("single_hop", "temporal"), ("multi_hop",)]
    seed_call = calls[1]
    assert [e["window_id"] for e in seed_call["episodes"]] == ["w0"]  # exam 1 had no accepted fact
    assert seed_call["episodes"][0]["seed_pool_size"] == 6 and seed_call["episodes"][0]["seeded_multihop_slots"] == 2
    slots = seed_call["seeds"][0]
    assert len(slots) == 2 and all(len(s) == 3 for s in slots)
    for slot in slots:
        assert all(seed["span_ids"][0].startswith("s0:") and seed["q"].startswith("question 0 ") for seed in slot)
        assert len({seed["candidate_index"] for seed in slot}) == 3
    assert len(exams) == 2 and len(exams[0]["prop_cands"]) == 8 and len(exams[1]["prop_cands"]) == 6
    assert len(exams[0]["prop_gen"].batch) == 8 and len(exams[1]["prop_gen"].batch) == 6
    assert stats["proposer_calls"] == 2 and stats["proposer_rows"] == 14
    assert stats["memsp/question_data/seeded_multihop_rows"] == 2
    assert stats["memsp/question_data/multihop_slots"] == 4          # 2 seeded + 2 without seeds
    assert stats["memsp/question_data/multihop_slots_unseeded"] == 2
    assert stats["memsp/question_data/seed_pool_empty_exam_count"] == 1
    assert stats["memsp/question_data/seed_pool_size_mean"] == 3.0   # (6 + 0) / 2 exams with multi-hop slots
    assert stats["memsp/question_data/real_multihop_count"] == 1     # the relabelled one is a failure
    assert stats["memsp/question_data/real_multihop_per_slot"] == 0.25
    assert stats["memsp/question_data/valid_rate_multi_hop"] == 0.5


def test_flag_off_keeps_the_exam_flow_unchanged():
    """With proposer_multihop_seeded off the collector runs exactly the pre-existing flow: one call to
    _propose_terminal_questions per round (never the kinds/seeds path), no seeded metrics, and the real
    multi-hop supply metric over the multi-hop rows generated as before."""
    for flag in (False, None):
        trainer = _collector(False)
        if flag is None:
            del trainer.terminal_proposer_multihop_seeded
        calls = []

        def propose(episodes, timing):
            calls.append([dict(e) for e in episodes])
            extras, tasks = [], []
            for exam_index, episode in enumerate(episodes):
                for slot in range(8):
                    extras.append({"exam_index": exam_index})
                    tasks.append({"exam_index": exam_index, "stream_id": "stream",
                                  "qtype": "multi_hop" if slot < 2 else "single_hop"})
            return _role_batch(extras), tasks

        trainer._propose_terminal_questions = propose
        trainer._propose_terminal_questions_search = lambda *a, **k: pytest.fail("flag off: unchanged flow")
        trainer._gate_proposals = lambda generated, tasks, timing, **kw: [
            {"valid": True, "eligible_for_role_training": True, "q": f"q{i}", "a": "a",
             "qtype": "single_hop" if i == 1 else t["qtype"],  # slot 1: a salvaged multi-hop slot
             "selected_evidence_ids": ["s1:1", "s2:1"] if t["qtype"] == "multi_hop" else ["s1:1"],
             "relabeled": t["qtype"] == "multi_hop" and i == 1, "slot_qtype": t["qtype"]}
            for i, t in enumerate(tasks)]
        exams, stats = trainer._collect_gated_terminal_exams([
            {"sessions": [{"session_id": "s1"}], "writer_start_session_index": 0}], {})
        assert len(calls) == 1 and "seeded_multihop_slots" not in calls[0][0]
        assert stats["proposer_calls"] == 1 and stats["proposer_rows"] == 8
        assert not any(key.startswith("memsp/question_data/seed") for key in stats)
        assert "memsp/question_data/multihop_slots_unseeded" not in stats
        assert stats["memsp/question_data/multihop_slots"] == 2
        assert stats["memsp/question_data/real_multihop_per_slot"] == 0.5
        assert len(exams[0]["prop_cands"]) == 8 and {c["proposal_round"] for c in exams[0]["prop_cands"]} == {0}


def test_stage_b_batch_is_padded_to_the_data_parallel_size():
    """A seeded round's rows are padded to a world-size multiple (copies of the last row flagged
    proposer_padding) for the worker dispatch and the proposer's old log-probs, and the padding is
    dropped from the returned rows; without padding the generate call is the unchanged one."""
    trainer, calls = _trainer()
    trainer.actor_rollout_wg = SimpleNamespace(world_size=4)
    trainer.live_proposer_train_updates = True
    trainer.inference_only = False
    seen = {}

    def generate(batch, timing, **kw):
        seen["rows"] = batch
        return _role_batch([dict(r["extra_info"]) for r in batch])

    def capture(gen, role, *, temperature):
        seen["captured"] = (len(gen.batch), role, temperature)
        gen.batch["old_log_probs"] = torch.zeros_like(gen.batch["responses"], dtype=torch.float32)
        return gen

    trainer._generate_role_trajectories = generate
    trainer._capture_role_log_prob = capture
    seeds = [[
        [{"candidate_index": 2, "q": "What is Mia's cat called?", "a": "Luna", "qtype": "single_hop", "span_ids": ["s0:2"]}],
        [{"candidate_index": 5, "q": "Where did Mia move?", "a": "Rome", "qtype": "single_hop", "span_ids": ["s2:1"]}],
    ]]
    gen, tasks = trainer._propose_terminal_questions_search([_episode()], {}, kinds=("multi_hop",), seeds_by_exam=seeds)
    assert len(tasks) == 2 and len(seen["rows"]) == 4
    assert [r["extra_info"].get("proposer_padding", False) for r in seen["rows"]] == [False, False, True, True]
    assert seen["rows"][2]["prompt"] == seen["rows"][1]["prompt"]
    assert seen["captured"] == (4, "qproposer", trainer.qprop_temperature)
    assert len(gen.batch) == 2 and "old_log_probs" in gen.batch.keys()
    assert gen.meta_info["qproposer_log_prob_captured"] is True
    assert [e["index"] for e in gen.non_tensor_batch["extra_info"]] == [0, 1]
    # a one-seed slot shows the one-fact demonstrations
    assert tasks[0]["seeds"][0]["candidate_index"] == 2
    assert seen["rows"][0]["prompt"][1]["content"].count("[c") == 1
    # no padding needed: the plain call, nothing captured here (the collector captures as before)
    seen.clear()
    trainer.actor_rollout_wg = SimpleNamespace(world_size=2)
    gen, tasks = trainer._propose_terminal_questions_search([_episode()], {}, kinds=("multi_hop",), seeds_by_exam=seeds)
    assert len(seen["rows"]) == 2 and "captured" not in seen and "qproposer_log_prob_captured" not in gen.meta_info


def test_collector_does_not_recapture_log_probs_of_a_padded_round():
    trainer = _collector(True)
    trainer.live_proposer_train_updates = True
    captured = []
    trainer._capture_role_log_prob = lambda gen, role, *, temperature: captured.append(len(gen.batch)) or gen
    trainer.qprop_temperature = 0.9

    def propose(episodes, timing, kinds=None, seeds_by_exam=None):
        extras, tasks = [], []
        for exam_index, episode in enumerate(episodes):
            if "multi_hop" not in kinds:
                episode["seeded_multihop_slots"] = 1
                extras += [{"exam_index": exam_index}] * 2
                tasks += [{"exam_index": exam_index, "stream_id": "c", "qtype": "single_hop"}] * 2
            else:
                extras.append({"exam_index": exam_index})
                tasks.append({"exam_index": exam_index, "stream_id": "c", "qtype": "multi_hop"})
        batch = _role_batch(extras)
        if "multi_hop" in kinds:
            batch.meta_info["qproposer_log_prob_captured"] = True  # padded in _generate_proposer_rows
        return batch, tasks

    trainer._propose_terminal_questions_search = propose
    trainer._gate_proposals = lambda generated, tasks, timing, **kw: [
        {"valid": True, "eligible_for_role_training": True, "qtype": t["qtype"], "q": f"q{i}", "a": "a",
         "selected_evidence_ids": ["s0:1"]} for i, t in enumerate(tasks)]
    trainer._collect_gated_terminal_exams([
        {"sessions": [{"session_id": "s0"}], "writer_start_session_index": 0, "window_id": "w", "stream_id": "c"}], {})
    assert captured == [2]  # stage A captured here; the padded seed round was captured on its padded batch


def test_seeded_flag_requires_search_mode_and_seeds_in_the_same_exam_only():
    trainer = _collector(True)
    trainer.stage4_quota = {"multi_hop": 1.0}
    with pytest.raises(ValueError, match="positive single_hop or temporal quota"):
        trainer._collect_gated_terminal_exams([
            {"sessions": [{"session_id": "s0"}], "writer_start_session_index": 0, "window_id": "w", "stream_id": "c"}], {})
    trainer2, _calls = _trainer()
    with pytest.raises(ValueError, match="one slot list per episode"):
        trainer2._propose_terminal_questions_search([_episode()], {}, kinds=("multi_hop",), seeds_by_exam=[])
    with pytest.raises(RuntimeError, match="outside its exam"):
        trainer2._propose_terminal_questions_search(
            [_episode()], {}, kinds=("multi_hop",),
            seeds_by_exam=[[[{"candidate_index": 0, "q": "x", "a": "y", "qtype": "single_hop", "span_ids": ["s9:1"]}]]])


def test_config_launcher_and_recipe_carry_the_flag_off():
    config = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*proposer_multihop_seeded: false\b", config, re.M)
    assert re.search(r"^\s*proposer_multihop_seeds_per_slot: 3\b", config, re.M)
    train = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert "memsp.multi_session.proposer_multihop_seeded=${MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED}" in train
    assert "memsp.multi_session.proposer_multihop_seeds_per_slot=${MULTI_SESSION_PROPOSER_MULTIHOP_SEEDS_PER_SLOT}" in train
    assert "MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED=${MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED:-false}" in train
    recipe = (ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text()
    assert "MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED=${MULTI_SESSION_PROPOSER_MULTIHOP_SEEDED:-false}" in recipe
    assert "BENCH-GATED" in recipe and "run_mxs_bench.py" in recipe
