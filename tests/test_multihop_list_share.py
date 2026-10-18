"""List multi-hop share in the trainer (2026-10-15; memsp.multi_session.multihop_list_share; ledger 113/114).

A share of each exam's multi-hop slots drafts a list question from the shown session (stage A); the environment
searches the exam's raw store with the draft question and a second proposer call composes the list from the
matching turns, placed in a new user message (stage B). The composed candidate goes through the multi-hop gates
plus item support v2 and completeness; the draft row mirrors the composed question's reward.
"""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp import aggregate_proposer as ap
from quarl.memsp import list_item_gate as li
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
from test_memsp_reward_sanity import _dp, _trainer_stub
from test_multisession_search_proposer import _episode, _final, _gate_trainer, _trainer
from test_seeded_multihop import _role_batch


def _list_trainer(share=0.5):
    trainer, calls = _trainer()
    trainer.qprop_n = 8
    trainer.stage4_quota = {"multi_hop": 1.0}
    trainer.multihop_list_share = share
    trainer.multi_hop_cfg = {"proposer_search_topk": 32, "retrieval_backend": "dense", "min_score": 0.0,
                             "dense_query_prefix": "", "dense_weight": 0.5}
    return trainer, calls


def test_share_turns_that_fraction_of_multihop_slots_into_list_drafts():
    trainer, _calls = _list_trainer(0.5)
    _gen, tasks = trainer._propose_terminal_questions_search([_episode()], {})
    rows = _gen[1]
    assert len(tasks) == 8 and all(task["qtype"] == "multi_hop" for task in tasks)  # slots unchanged
    drafts = [i for i, task in enumerate(tasks) if task.get("list_stage") == "draft"]
    assert len(drafts) == 4
    for i, (row, task) in enumerate(zip(rows, tasks)):
        system = row["prompt"][0]["content"]
        if i in drafts:
            assert system == ap.aggregate_question_system(ap.LIST_TASK_VERSION)
            assert task["composition_mode"] == "aggregate_question" and task["list_focus_c_labels"]
            kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
            focus = task["search_focus_session_index"]
            shown = {label for label, span in task["search_label_map"].items()
                     if label.startswith("m") and span.startswith(f"s{focus}:")}
            assert set(kwargs["hidden_entry_ids"]) == shown  # the shown session stays hidden, as for every slot
        else:
            assert "came first" in system and task["composition_mode"] == "search_proposer"
    trainer0, _ = _list_trainer(0.0)
    _gen0, tasks0 = trainer0._propose_terminal_questions_search([_episode()], {})
    assert not any(task.get("list_stage") for task in tasks0)


def _compose_round(hits):
    trainer, calls = _list_trainer(0.5)

    def mem(endpoint, payload):
        calls.append((endpoint, payload))
        if endpoint == "commit":
            return {"ok": True, "store_id": "a" * 32, "revision": 1}
        if endpoint == "search":
            return {"ok": True, "store_id": "a" * 32, "revision": 1,
                    "result": [[{"id": mid} for mid in hits] for _ in payload["queries"]]}
        return {"ok": True}

    trainer._mem = mem
    draft = {"draft_index": 5, "slot": 3, "focus": 2, "window": None, "c_labels": {"c1": "s2:1"},
             "q": "Where has Mia lived?", "a": "Rome", "evidence_span_ids": ["s2:1"]}
    gen, tasks = trainer._propose_terminal_questions_search([_episode()], {}, kinds=("multi_hop",),
                                                            list_drafts_by_exam=[[draft]])
    return trainer, calls, gen, tasks


def test_compose_round_searches_with_the_draft_question_and_shows_the_matching_turns():
    _trainer_, calls, gen, tasks = _compose_round(["m4", "m1", "m3"])
    searches = [payload for endpoint, payload in calls if endpoint == "search"]
    assert len(searches) == 1 and searches[0]["queries"] == ["Where has Mia lived?"]
    assert searches[0]["topk"] == 32 + 1  # the recall budget plus the shown session's hidden turn (m4)
    assert any(payload["episode_id"].endswith("::list") for endpoint, payload in calls if endpoint == "write")
    (task,) = tasks
    row = gen[1][0]
    user = row["prompt"][-1]["content"]
    assert "Your question: Where has Mia lived?" in user and "[c1] Mia: We moved to Rome last week." in user
    assert "[m1] Mia: I live in Paris." in user and "[m3] Mia: Work is busy." in user and "[m4]" not in user
    assert "Reader's answer" not in user  # MXE2: matching turns only
    assert row["prompt"][0]["content"] == ap.aggregate_compose_system(ap.LIST_COMPOSE_READERS)
    assert all(m["role"] != "assistant" or "<search>" not in m["content"] for m in row["prompt"])
    assert task["list_stage"] == "compose" and task["list_draft_index"] == 5
    assert task["list_shown_m_labels"] == ["m1", "m3"] and task["qtype"] == "multi_hop"
    assert task["search_focus_labels"] == ["c1"] and task["context_spans"][0]["span_id"] == "s2:1"
    # a draft whose search finds no other session gets no compose row
    _t, _c, gen2, tasks2 = _compose_round(["m4"])
    assert gen2 is None and tasks2 == []


def test_gates_turn_drafts_into_records_and_hold_compose_rows_to_the_list_contract(monkeypatch):
    _t, _c, _gen, (compose,) = _compose_round(["m4", "m1", "m3"])
    trainer, _calls = _list_trainer(0.5)
    _g, base_tasks = trainer._propose_terminal_questions_search([_episode()], {})
    draft = next(task for task in base_tasks if task.get("list_stage") == "draft")
    c_label = sorted(draft["list_focus_c_labels"])[0]
    tasks = [draft, draft, compose, compose, compose, compose, compose]
    responses = [
        "<think>x</think>\nc tells it.\n" + _final("Where has Mia lived?", "Rome", [c_label]),
        "<think>x</think>\n" + _final("", "", []),
        "<think>x</think>\nm1 adds Paris.\n" + _final("Where has Mia lived?", "Rome and Paris", ["c1", "m1"]),
        "<think>x</think>\n" + _final("Where has Mia lived?", "Rome", ["c1"]),
        "<think>x</think>\n" + _final("Where has Mia lived?", "Rome and Paris", ["c1", "m2"]),
        "<think>x</think>\n" + _final("Where has Mia lived?", "Rome and Paris", ["c1", "m1"]) + " ",
        "<think>x</think>\n" + _final("Where has Mia lived?", "Rome, Paris", ["c1", "m1"]),
    ]
    trainer2, batch, seen, _resets = _gate_trainer(responses, tasks, {k: True for k in range(7)})
    import quarl.memsp.live_proposer as lp

    monkeypatch.setattr(lp, "gate_candidate", lambda *a, **kw: pytest.fail("search rows skip gate_candidate"))
    monkeypatch.setattr(MemSPRayTrainer, "factory", property(lambda self: None), raising=False)
    verdicts = {
        2: {"support": {"passed": True}, "completeness": {"passed": True}},
        6: {"support": {"passed": False}, "completeness": None},
    }
    judged = {}

    def judge(specs, timing):
        judged["keys"] = sorted(specs)
        return {k: verdicts.get(k, {"support": {"passed": True}, "completeness": {"passed": None}}) for k in specs}

    trainer2._judge_list_gates = judge
    cands = trainer2._gate_proposals(batch, tasks, {}, dedup_group_ids=[0, 0, 0, 0, 0, 1, 2])
    assert cands[0]["selection_stage"] == "list_draft" and not cands[0]["valid"]
    assert cands[0]["list_draft"] == {"q": "Where has Mia lived?", "a": "Rome",
                                      "evidence_span_ids": [draft["list_focus_c_labels"][c_label]]}
    assert cands[1]["selection_stage"] == "abstained_no_valid_question"
    # the collector composes drafts before the gate pass with the same parser
    assert MemSPRayTrainer._parse_list_draft(responses[0], draft) == cands[0]["list_draft"]
    assert MemSPRayTrainer._parse_list_draft(responses[1], draft) is None
    assert cands[2]["valid"] and cands[2]["selected_evidence_ids"] == ["s2:1", "s0:1"]
    assert cands[2]["list_stage"] == "compose" and cands[2]["gates"]["LS_item_support"]["passed"] is True
    # shown-session only: a contract failure, never salvaged as single-hop data
    assert not cands[3]["valid"] and cands[3]["selection_stage"] == "cross_time_source_contract"
    assert not cands[3].get("relabeled")
    assert not cands[4]["valid"] and cands[4]["selection_stage"] == "unsearched_citation"  # m2 was not shown
    assert not cands[5]["valid"] and cands[5]["verification_inconclusive_stage"] == "gate_LC"
    assert not cands[6]["valid"] and cands[6]["reject_stage"] == "gate_LS"
    assert judged["keys"] == [2, 5, 6]


def test_list_gate_verdicts_reject_and_mark_inconclusive():
    rec = {"valid": True}
    li.apply_list_gate_verdicts(rec, {"support": li.support_verdict([(2, 2), (2, 1), (2, 2)]),
                                      "completeness": li.completeness_verdict([(True, []), (False, ["m3"]), (True, [])])})
    assert rec["valid"] and rec["gates"]["LC_completeness"]["missing"] == ["m3"]
    rec = {"valid": True}
    li.apply_list_gate_verdicts(rec, {"support": li.support_verdict([(2, 2)]),
                                      "completeness": li.completeness_verdict([(False, ["m3"]), (False, []), (True, [])])})
    assert not rec["valid"] and rec["reject_stage"] == "gate_LC" and rec["quality_rejected"]
    rec = {"valid": True}
    li.apply_list_gate_verdicts(rec, None)
    assert not rec["valid"] and rec["verification_inconclusive_stage"] == "gate_LS"
    rec = {"valid": False, "reject_stage": "gate_V"}
    li.apply_list_gate_verdicts(rec, {"support": {"passed": False}})
    assert rec["reject_stage"] == "gate_V"


def test_draft_row_mirrors_its_composed_question_reward():
    cands = [
        {"valid": True, "reject_stage": None, "list_stage": "compose", "list_draft_index": 1},
        {"valid": False, "reject_stage": None, "selection_stage": "list_draft", "list_compose_index": 0},
        {"valid": False, "reject_stage": None, "selection_stage": "list_draft"},  # its search found nothing
    ]
    stub = _trainer_stub()
    vals, _metrics = MemSPRayTrainer._compute_qproposer_rewards(
        stub, _dp((3, 4)), cands, [[{"_prop_k": 0}]], [[1]], {(0, 0): [0.5]},
    )
    assert float(vals[0, 3]) == pytest.approx(1.0) and cands[0]["proposer_trainable"]
    assert float(vals[1, 3]) == pytest.approx(1.0) and cands[1]["proposer_trainable"]
    assert cands[1]["proposer_reward_reason"].startswith("list_draft_mirrors:")
    assert cands[2]["proposer_trainable"] is False
    assert cands[2]["proposer_reward_reason"] == "excluded_list_draft_without_compose"
    # the proposer's own-search metrics leave the list rows out (the environment searched for them)
    for cand in cands:
        cand["qtype"] = "multi_hop"
    cands[1]["list_stage"] = cands[2]["list_stage"] = "draft"
    order = {"valid": False, "reject_stage": "gate_V", "qtype": "multi_hop",
             "raw_response": "<search>Mia Rome</search><information>m1</information>"}
    _vals, metrics = MemSPRayTrainer._compute_qproposer_rewards(
        _trainer_stub(), _dp((4, 4)), cands + [order], [[{"_prop_k": 0}]], [[1]], {(0, 0): [0.5]},
    )
    assert metrics["qprop/multihop_search_zero_frac"] == 0.0
    assert metrics["qprop/multihop_search_count_mean"] == 1.0


def test_collector_composes_drafts_before_one_shared_gate_pass_and_links_them():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_n = 8
    trainer.live_proposer_train_updates = False
    trainer.inference_only = False
    for name in ("terminal_valid_questions_per_session", "terminal_valid_questions_min", "terminal_valid_questions_max",
                 "terminal_valid_questions_min_per_type", "terminal_proposer_max_refill_rounds",
                 "terminal_proposer_refill_max_slots"):
        setattr(trainer, name, 0)
    trainer.terminal_proposer_refill_oversample = 2.0
    trainer.stage4_quota = {"single_hop": 0.5, "multi_hop": 0.5}
    trainer.terminal_proposer_mode = "search"
    trainer.terminal_proposer_multihop_seeded = False
    trainer.multihop_list_share = 0.5
    trainer.global_steps, trainer.data_seed = 4, 1
    # each generated row's first response token names its text
    texts = {}

    def decode(responses, skip_special_tokens=True):
        return [texts[int(row[0])] for row in responses]

    trainer.tokenizer = SimpleNamespace(pad_token_id=0, batch_decode=decode)
    spans = [{"span_id": "s0:1", "session_id": "s0"}, {"span_id": "s1:1", "session_id": "s1"}]
    calls, gate_calls = [], []

    def batch(extras, row_texts):
        out = _role_batch(extras)
        for row, text in enumerate(row_texts):
            key = len(texts) + 1
            texts[key] = text
            out.batch["responses"][row, 0] = key
        return out

    def propose(episodes, timing, kinds=None, seeds_by_exam=None, list_drafts_by_exam=None):
        calls.append({"kinds": kinds, "drafts": list_drafts_by_exam})
        extras, tasks, row_texts = [], [], []
        for exam_index, episode in enumerate(episodes):
            if list_drafts_by_exam is None:
                for slot in range(4):
                    extras.append({"exam_index": exam_index})
                    task = {"exam_index": exam_index, "stream_id": episode["stream_id"], "window_id": episode["window_id"],
                            "qtype": "multi_hop" if slot >= 2 else "single_hop", "search_focus_session_index": 0,
                            "search_focus_window": None}
                    text = "<think>x</think>\n" + _final(f"q{slot}?", "a", ["c1"])
                    if slot == 3:
                        task.update({"list_stage": "draft", "list_slot": slot, "list_focus_c_labels": {"c1": "s0:1"},
                                     "spans": spans, "search_label_map": {"c1": "s0:1", "m2": "s1:1"}})
                        # exam 0's draft abstains (no compose row); exam 1's draft names a list
                        text = "<think>x</think>\n" + (
                            _final("", "", []) if exam_index == 0 else _final("Where has Mia lived?", "Rome", ["c1"])
                        )
                    tasks.append(task)
                    row_texts.append(text)
            else:
                for draft in list_drafts_by_exam[exam_index]:
                    extras.append({"exam_index": exam_index})
                    tasks.append({"exam_index": exam_index, "stream_id": episode["stream_id"],
                                  "window_id": episode["window_id"], "qtype": "multi_hop", "list_stage": "compose",
                                  "list_draft_index": draft["draft_index"]})
                    row_texts.append("composed")
        return batch(extras, row_texts), tasks

    trainer._propose_terminal_questions = lambda episodes, timing: propose(episodes, timing)
    trainer._propose_terminal_questions_search = propose

    def gate(generated, tasks, timing, **kwargs):
        gate_calls.append({"rows": len(generated.batch), "groups": list(kwargs["dedup_group_ids"]),
                           "stages": [task.get("list_stage") for task in tasks]})
        out = []
        for index, (task, text) in enumerate(zip(tasks, decode(generated.batch["responses"]))):
            if task.get("list_stage") == "draft":
                draft = MemSPRayTrainer._parse_list_draft(text, task)
                out.append({"valid": False, "qtype": "multi_hop", "list_stage": "draft",
                            "selection_stage": "list_draft" if draft else "abstained_no_valid_question",
                            **({"list_draft": draft} if draft else {})})
            elif task.get("list_stage") == "compose":
                out.append({"valid": True, "eligible_for_role_training": True, "qtype": "multi_hop", "list_stage": "compose",
                            "q": "Where has Mia lived?", "a": "Rome, Paris", "selected_evidence_ids": ["s0:1", "s1:1"]})
            else:
                out.append({"valid": False, "reject_stage": "gate_C", "qtype": task["qtype"], "q": f"q{index}"})
        return out

    trainer._gate_proposals = gate
    episodes = [{"sessions": [{"session_id": "s0"}, {"session_id": "s1"}], "writer_start_session_index": 0,
                 "window_id": f"w{i}", "stream_id": f"c{i}"} for i in range(2)]
    exams, stats = trainer._collect_gated_terminal_exams(episodes, {})
    assert [c["kinds"] for c in calls] == [None, ("multi_hop",)]
    (drafts,) = calls[1]["drafts"]  # only exam 1's draft parsed
    assert [d["draft_index"] for d in drafts] == [3] and drafts[0]["q"] == "Where has Mia lived?"
    assert drafts[0]["evidence_span_ids"] == ["s0:1"]
    # ONE gate pass over the round's rows and the composed row; the composed row is grouped with its exam
    (gated,) = gate_calls
    assert gated["rows"] == 9 and gated["stages"][-1] == "compose"
    assert gated["groups"] == [0, 0, 0, 0, 1, 1, 1, 1, 1]
    exam0, exam1 = (exam["prop_cands"] for exam in exams)
    assert len(exam0) == 4 and len(exams[0]["prop_gen"].batch) == 4 and "list_compose_index" not in exam0[3]
    assert len(exam1) == 5 and len(exams[1]["prop_gen"].batch) == 5
    assert exam1[3]["list_compose_index"] == 4 and exam1[4]["list_draft_index"] == 3
    assert decode(exams[1]["prop_gen"].batch["responses"])[4] == "composed"  # rows stayed aligned
    assert stats["memsp/question_data/list_draft_rows"] == 2 and stats["memsp/question_data/list_compose_rows"] == 1
    assert stats["memsp/question_data/list_accepted_count"] == 1
    assert stats["memsp/question_data/multihop_slots"] == 4  # compose rows are not extra slots


def test_config_switch_default_and_validation():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    config = (root / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*multihop_list_share: 0\.0\b", config, re.M)
    assert re.search(r"^\s*multihop_list_gate_votes: 3\b", config, re.M)
    assert "proposer_multihop_aggregate" not in config and "multihop_item_gate" not in config
    source = (root / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    block = source[source.index('episode_cfg.get("multihop_list_share", 0.0)'):][:1200]
    assert "needs proposer_mode=search" in block and "exclusive" in block


def test_judge_list_gates_runs_completeness_only_after_support_and_searches_the_whole_store():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_hop_cfg = {"proposer_search_topk": 32, "retrieval_backend": "dense", "min_score": 0.0,
                             "dense_query_prefix": "", "dense_weight": 0.5}
    searches, phases = [], []

    def mem(endpoint, payload):
        searches.append(payload)
        return {"ok": True, "result": [[{"id": "m1"}, {"id": "m3"}], [{"id": "m3"}, {"id": "m2"}]]}

    def texts(prompts, phase, timing):
        phases.append((phase, [p[1]["content"] for p in prompts]))
        if phase == "gate_list_support":
            return [["<answer>items=2 supported=2</answer>"] * 3, ["<answer>items=2 supported=1</answer>"] * 3]
        return [["<answer>MISSING: m2 (Lyon)</answer>", "<answer>COMPLETE</answer>", "<answer>COMPLETE</answer>"]]

    trainer._mem = mem
    trainer._list_judge_texts = texts
    spans = [{"span_id": f"s{i}:1", "session_id": f"s{i}", "timestamp": f"10:00 am on {i + 1} May, 2023",
              "text": f"Mia: turn {i}"} for i in range(4)]
    spec = {"q": "Where has Mia lived?", "a": "Rome and Paris", "asked_on": "10:00 am on 9 May, 2023",
            "spans": [spans[0], spans[3]], "list_all_spans": spans,
            "search_store": {"episode_id": "store", "store_id": "b" * 32}}
    out = trainer._judge_list_gates({4: spec, 7: dict(spec)}, {})
    assert out[4]["support"]["passed"] is True and out[7]["support"]["passed"] is False
    assert out[4]["completeness"]["passed"] is True and out[4]["completeness"]["missing"] == ["m2"]
    assert out[7]["completeness"] is None  # support failed: no completeness call
    assert [p for p, _ in phases] == ["gate_list_support", "gate_list_completeness"]
    (search,) = searches
    assert search["queries"] == ["Where has Mia lived?", "Where has Mia lived? Rome and Paris"]
    found = phases[1][1][0].split("Other turns the search found:")[1]
    assert "[m2]" in found and "[m3]" in found and "[m1]" not in found and "[m4]" not in found  # cited turns left out


# ------------------------------------------------------------------ 2026-10-16: a list slot counts ONCE in the update
def _slot_cands():
    """0 order, 1 draft (-> 5), 2 order, 3 temporal, 4 temporal, 5 composed (<- 1); every row trainable."""
    cands = [{"qtype": "multi_hop", "proposer_trainable": True} for _ in range(6)]
    cands[3]["qtype"] = cands[4]["qtype"] = "temporal"
    cands[1].update({"selection_stage": "list_draft", "list_stage": "draft", "list_compose_index": 5})
    cands[5].update({"list_stage": "compose", "list_draft_index": 1, "slot_qtype": "multi_hop"})
    return cands


def test_slot_units_pair_the_draft_with_its_composed_row():
    from quarl.trainer.ppo.memsp_ray_trainer import proposer_slot_ids, proposer_slot_units

    cands = _slot_cands()
    assert proposer_slot_units(cands) == [[0], [1, 5], [2], [3], [4]]
    ids = list(proposer_slot_ids(cands, "ex"))
    assert ids[1] == ids[5] == "ex::slot1" and len(set(ids)) == 5
    # a draft whose composed row does not point back is its own slot
    cands[5]["list_draft_index"] = 2
    assert proposer_slot_units(cands) == [[0], [1], [2], [3], [4], [5]]


def test_update_rows_keep_a_list_slot_whole_and_count_it_once():
    from quarl.trainer.ppo.memsp_ray_trainer import qproposer_update_indices

    cands = _slot_cands()
    # 6 rows, world size 5: one SINGLE-row slot goes (the old row trim dropped the composed row 5 and kept its draft)
    kept = qproposer_update_indices(cands, qprop_n=6, world_size=5, adv_estimator="reinforce_plus_plus_baseline")
    assert kept == [0, 1, 5, 3, 4]
    assert qproposer_update_indices(cands, qprop_n=6, world_size=5, adv_estimator="reinforce_plus_plus") == [0, 1, 5, 2, 3]
    # a group whose only member is one list slot (two rows) is a singleton group: dropped
    lone = _slot_cands()
    lone[0]["proposer_trainable"] = lone[2]["proposer_trainable"] = False
    assert qproposer_update_indices(lone, qprop_n=6, world_size=1, adv_estimator="grpo") == [3, 4]
    # a slot is trainable only as a whole
    half = _slot_cands()
    half[5]["proposer_trainable"] = False
    assert qproposer_update_indices(half, qprop_n=6, world_size=1, adv_estimator="grpo") == [0, 2, 3, 4]
    # one row per slot: the selection is the old one
    plain = [{"qtype": q, "proposer_trainable": True} for q in ["multi_hop"] * 3 + ["temporal"] * 3]
    assert qproposer_update_indices(plain, qprop_n=6, world_size=4, adv_estimator="grpo") == [0, 1, 3, 4]


def test_slot_advantages_count_each_slot_once_in_baseline_std_and_loss_weight():
    from quarl.trainer.ppo.ssp_ray_trainer import proposer_slot_advantages

    # group G: order slot (1.0, 10 tokens) and a list slot of two rows (0.0; 30 + 10 tokens); group T: 0.5 and 0.9
    scores = [1.0, 0.0, 0.0, 0.5, 0.9]
    uids = ["G", "G", "G", "T", "T"]
    slots = ["a", "b", "b", "c", "d"]
    lengths = [10, 30, 10, 5, 5]
    adv, metrics = proposer_slot_advantages(scores, uids, slots, lengths)
    centred = [0.5, -0.5, -0.2, 0.2]  # group mean over SLOTS: G (1 + 0) / 2, not (1 + 0 + 0) / 3
    std = float(np.std(centred))
    assert metrics["advantage_batch_std"] == pytest.approx(std) and metrics["slots"] == 4
    rows_per_slot = 5 / 4
    assert adv[0] == pytest.approx(0.5 / std * rows_per_slot)
    # draft and composed row carry the same slot advantage, split by their token shares: equal weight per token
    slot_adv = [adv[1] / (30 / 40 * rows_per_slot), adv[2] / (10 / 40 * rows_per_slot)]
    assert slot_adv[0] == pytest.approx(slot_adv[1]) == pytest.approx(-0.5 / std)
    assert adv[1] / 30 == pytest.approx(adv[2] / 10)
    assert adv[3] == pytest.approx(-0.2 / std * rows_per_slot) and adv[4] == pytest.approx(0.2 / std * rows_per_slot)
    with pytest.raises(ValueError):
        proposer_slot_advantages([1.0, 0.5], ["G", "G"], ["x", "x"], [3, 3])  # one slot, two rewards


def test_one_row_per_slot_reproduces_grpo_centring_and_batch_std():
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    from quarl.trainer.ppo.ssp_ray_trainer import proposer_slot_advantages, scale_advantages_by_batch_std

    rng = np.random.default_rng(3)
    n, width = 9, 6
    mask = torch.zeros((n, width))
    lengths = rng.integers(1, width + 1, size=n)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1.0
    rewards = torch.zeros((n, width))
    scores = rng.random(n)
    for row, length in enumerate(lengths):
        rewards[row, length - 1] = float(scores[row])
    uids = np.array(["G"] * 4 + ["T"] * 3 + ["S"] + ["U"], dtype=object)  # S, U: singleton groups
    old, _ = compute_grpo_outcome_advantage(rewards, mask, uids, norm_adv_by_std_in_grpo=False)
    old, _std = scale_advantages_by_batch_std(old, mask)
    new, _m = proposer_slot_advantages(rewards.sum(-1).tolist(), list(uids), [f"s{k}" for k in range(n)],
                                       mask.sum(-1).tolist())
    old_rows = ((old * mask).sum(-1) / mask.sum(-1)).tolist()
    assert new == pytest.approx(old_rows, abs=1e-5)


def test_token_share_weights_make_the_two_rows_one_two_turn_trajectory_in_the_loss():
    """seq-mean-token-mean + the vanilla dual-clip surrogate: scaling a row's advantage by w scales its loss by w,
    so the draft + composed rows weighted by token share (x rows/slots) give exactly the loss of ONE row holding
    both turns."""
    from omegaconf import OmegaConf
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

    from quarl.trainer.ppo.ssp_ray_trainer import proposer_slot_advantages

    cfg = OmegaConf.create({"clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "clip_ratio_c": 3.0})
    torch.manual_seed(0)
    t1, t2 = 3, 5
    old = torch.randn(1, t1 + t2) * 0.1 - 1.0
    new = old + torch.randn(1, t1 + t2) * 0.3  # ratios on both sides of the clip range
    for value in (-0.7, 0.7):  # both advantage signs (the dual clip applies to A < 0)
        one, *_ = compute_policy_loss_vanilla(old, new, torch.full((1, t1 + t2), value), torch.ones(1, t1 + t2),
                                              loss_agg_mode="seq-mean-token-mean", config=cfg)
        adv, _m = proposer_slot_advantages([value, value], ["G", "G"], ["s", "s"], [t1, t2])
        # the batch here is one slot: no centring partner, so take its raw value and the computed weights
        weights = [a / value if value else 0.0 for a in adv]
        assert sum(weights) == pytest.approx(2.0)  # rows / slots = 2; token shares 3/8 and 5/8
        rows_old = torch.zeros(2, max(t1, t2))
        rows_new = torch.zeros(2, max(t1, t2))
        mask = torch.zeros(2, max(t1, t2))
        rows_old[0, :t1], rows_new[0, :t1], mask[0, :t1] = old[0, :t1], new[0, :t1], 1.0
        rows_old[1, :t2], rows_new[1, :t2], mask[1, :t2] = old[0, t1:], new[0, t1:], 1.0
        advantages = torch.tensor([[value * weights[0]], [value * weights[1]]]) * mask
        two, *_ = compute_policy_loss_vanilla(rows_old, rows_new, advantages, mask,
                                              loss_agg_mode="seq-mean-token-mean", config=cfg)
        assert float(two) == pytest.approx(float(one), rel=1e-5)


def test_apply_slot_advantages_on_a_proposer_batch():
    from quarl.trainer.ppo.ssp_ray_trainer import apply_proposer_slot_advantages, proposer_slots_span_rows

    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    rewards = torch.zeros_like(mask)
    rewards[:, 0] = torch.tensor([1.0, 0.0, 0.0, 0.5])
    batch = DataProto(batch=TensorDict({"token_level_rewards": rewards, "response_mask": mask,
                                        "advantages": torch.zeros_like(mask)}, batch_size=[4]),
                      non_tensor_batch={"uid": np.array(["G", "G", "G", "G"], dtype=object),
                                        "proposer_slot": np.array(["a", "b", "b", "c"], dtype=object)})
    assert proposer_slots_span_rows(batch)
    metrics = apply_proposer_slot_advantages(batch)
    adv = batch.batch["advantages"]
    assert metrics["multi_row_slots"] == 1 and metrics["slots"] == 3
    assert torch.all(adv[2, 1:] == 0) and float(adv[1, 0]) / 3 == pytest.approx(float(adv[2, 0]) / 1)
    assert float(adv[0, 0]) > 0 > float(adv[1, 0])
    batch.non_tensor_batch["proposer_slot"] = np.array(["a", "b", "c", "d"], dtype=object)
    assert not proposer_slots_span_rows(batch)
    del batch.non_tensor_batch["proposer_slot"]
    assert not proposer_slots_span_rows(batch)


def test_list_share_with_live_updates_needs_the_batch_std_advantage():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    trainer = (root / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert "multihop_list_share needs memsp.m7.adv_norm=batch_std" in trainer
    update = (root / "quarl" / "trainer" / "ppo" / "ssp_ray_trainer.py").read_text()
    branch = update[update.index('elif role == "qproposer" and proposer_slots_span_rows(gen_batch):'):][:900]
    assert "apply_proposer_slot_advantages(gen_batch)" in branch
