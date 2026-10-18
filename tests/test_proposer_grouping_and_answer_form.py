"""2026-09-29 proposer fixes: per-(dialog, qtype) uid grouping, the answer-form hard
reject, and the flag-gated clause-answer single-hop prompt."""
import random

import pytest

from quarl.memsp import live_proposer
from quarl.memsp.live_proposer import build_proposer_row
from quarl.trainer.ppo.memsp_ray_trainer import (
    GROUP_BASELINE_ESTIMATORS,
    apply_answer_form_hard_reject,
    proposer_group_uids,
    qproposer_update_indices,
)


def _cand(qtype, trainable):
    return {"qtype": qtype, "proposer_trainable": trainable}


def test_proposer_group_uids_split_each_dialog_by_qtype():
    cands = [_cand("multi_hop", True), _cand("temporal", True),
             _cand("multi_hop", False), _cand("single_hop", True),
             _cand("temporal", True), _cand("temporal", True),
             _cand("single_hop", True), _cand("multi_hop", True)]
    uids = list(proposer_group_uids(cands, 4, "run::s3"))
    assert uids[0] == uids[2] == "run::s3::dialog0::multi_hop"
    assert uids[1] == "run::s3::dialog0::temporal"
    assert uids[4] == uids[5] == "run::s3::dialog1::temporal"
    assert uids[0] != uids[7]  # same qtype, different dialog
    with pytest.raises(ValueError):
        proposer_group_uids(cands[:6], 4, "run::s3")


def test_group_estimators_train_only_trainable_rows_and_drop_singletons():
    # dialog 0: two trainable multi-hop, one trainable temporal (singleton),
    #           one excluded multi-hop that must never enter the update
    # dialog 1: two trainable temporal, one trainable single_hop (singleton)
    cands = [_cand("multi_hop", True), _cand("temporal", True),
             _cand("multi_hop", False), _cand("multi_hop", True),
             _cand("temporal", True), _cand("temporal", True),
             _cand("single_hop", True), _cand("temporal", False)]
    assert "reinforce_plus_plus_baseline" in GROUP_BASELINE_ESTIMATORS
    assert "reinforce_plus_plus" not in GROUP_BASELINE_ESTIMATORS
    for estimator in ("grpo", "reinforce_plus_plus_baseline", "rloo"):
        assert qproposer_update_indices(
            cands, qprop_n=4, world_size=2, adv_estimator=estimator,
        ) == [0, 3, 4, 5]
    # World-size trimming never leaves a singleton group behind.
    three = [_cand("multi_hop", True), _cand("multi_hop", True),
             _cand("multi_hop", True), _cand("temporal", False)]
    assert qproposer_update_indices(
        three, qprop_n=4, world_size=2, adv_estimator="grpo") == [0, 1]
    assert qproposer_update_indices(
        [_cand("multi_hop", True), _cand("temporal", True),
         _cand("single_hop", False), _cand("temporal", False)],
        qprop_n=4, world_size=1, adv_estimator="grpo") == []
    # REINFORCE++ keeps every trainable row (it ignores uid).
    assert qproposer_update_indices(
        cands, qprop_n=4, world_size=2, adv_estimator="reinforce_plus_plus",
    ) == [0, 1, 3, 4, 5, 6]


def test_answer_form_hard_reject_only_for_listed_qtypes_and_incorrect_verdicts():
    gate_a = {"passed": True, "answer_form_shadow_verdict": "incorrect"}
    rejected = apply_answer_form_hard_reject(gate_a, "temporal", ["temporal"])
    assert rejected["passed"] is False and rejected["answer_form_rejected"] is True
    assert gate_a["passed"] is True  # input untouched
    assert apply_answer_form_hard_reject(gate_a, "single_hop", ["temporal"]) is gate_a
    assert apply_answer_form_hard_reject(gate_a, "temporal", []) is gate_a
    inconclusive = {"passed": True, "answer_form_shadow_verdict": None}
    assert apply_answer_form_hard_reject(inconclusive, "temporal", ["temporal"]) is inconclusive
    correct = {"passed": True, "answer_form_shadow_verdict": "correct"}
    assert apply_answer_form_hard_reject(correct, "temporal", ["temporal"]) is correct
    assert apply_answer_form_hard_reject(None, "temporal", ["temporal"]) is None


def _single_hop_prompt():
    spans = [{
        "span_id": "s2:1", "timestamp": "10:00 am on 8 May, 2023",
        "text": "Ava: I keep the old compass because it belonged to my grandmother.",
    }]
    row = build_proposer_row(
        "s2::k1j1", "s2", "single_hop", spans, index=0, context_spans=spans,
    )
    return row["prompt"][0]["content"]


def test_single_hop_clause_answer_variant_is_flag_gated():
    previous = live_proposer.SINGLE_HOP_CLAUSE_ANSWERS
    try:
        live_proposer.SINGLE_HOP_CLAUSE_ANSWERS = False
        off = _single_hop_prompt()
        assert "Dsingle_3" not in off
        assert "whole clause in the speaker's own words" not in off
        assert "COMPLETE evidence-grounded phrase or list" in off

        live_proposer.SINGLE_HOP_CLAUSE_ANSWERS = True
        on = _single_hop_prompt()
        assert "whole clause in the speaker's own words" in on
        assert "Why does Tomas keep the old kayak?" in on
        assert "feed the starter twice a day for a week before baking again" in on
        assert "COMPLETE evidence-grounded phrase or list" in on
        # Other qtypes are untouched by the flag.
        assert live_proposer.whole_session_instruction("temporal") == (
            live_proposer.WHOLE_SESSION_INSTRUCTIONS["temporal"]
        )
    finally:
        live_proposer.SINGLE_HOP_CLAUSE_ANSWERS = previous


# --- 2026-09-29 gate fixes -------------------------------------------------
from quarl.memsp.live_proposer import prompt_label_leaks
from quarl.trainer.ppo.memsp_ray_trainer import _is_well_formed_abstention


def test_prompt_label_leaks_catch_exact_prompt_labels_only():
    labels = ["C7d3c_1", "C7d3c_3", "c1", "m185"]
    assert prompt_label_leaks(
        "What color are the headphones Phil mentioned in [C7d3c_3]?", "black", labels
    ) == ["C7d3c_3"]
    assert prompt_label_leaks("What did Phil say in C7d3c_1", "x", labels) == ["C7d3c_1"]
    assert prompt_label_leaks("Where was entry m185 recorded?", "x", labels) == ["m185"]
    assert prompt_label_leaks("What is in [c1]?", "a car", labels) == ["c1"]
    assert prompt_label_leaks("What color are Phil's headphones?", "black", labels) == []
    assert prompt_label_leaks("anything", "x", None) == []


def test_prompt_label_leaks_catch_short_live_search_ids():
    # 2026-10-18: the live search proposer prints c/m ids; 580 accepted ms23 questions
    # pointed at a turn by its bare short id
    labels = ["c1", "c8", "c13", "c17", "m7", "m101"]
    assert prompt_label_leaks("What does the photo shared in turn c13 show?", "a beach", labels) == ["c13"]
    assert prompt_label_leaks("What did Joan mention in c8?", "her cheeseboard", labels) == ["c8"]
    assert prompt_label_leaks(
        "What book did Ellen recommend between c1 and c17?", "Dune", labels
    ) == ["c1", "c17"]
    assert prompt_label_leaks(
        "Which came first, Charlie's repair or his restoration in session m101?", "the repair", labels
    ) == ["m101"]
    assert prompt_label_leaks("Where did Dana camp?", "the lake (c8)", labels) == ["c8"]
    # exact printed label only: other case, longer tokens, or ids not printed in this prompt never match
    assert prompt_label_leaks("Which car did Tom restore?", "a Corvette C8", labels) == []
    assert prompt_label_leaks("What did Mia name her robot?", "c13x", labels) == []
    assert prompt_label_leaks("What did Mia say in c99?", "x", labels) == []


def test_abstention_exemption_uses_only_the_final_json_object():
    assert _is_well_formed_abstention('<think>x</think>{"evidence_ids":[],"question":"","answer":""}')
    hedged = ('{"question":"","answer":"","evidence_ids":[]}\n\n'
              '{"question":"What events has Mia organized?","answer":"fundraiser","evidence_ids":["c1","m5"]}')
    assert not _is_well_formed_abstention(hedged)
    assert not _is_well_formed_abstention('{"question":"Q?","answer":"A","evidence_ids":["c1"]}')
    assert not _is_well_formed_abstention("no json at all")


def test_repeated_list_items_are_not_rejected_mechanically():
    """2026-10-05: the duplicate-items rule is gone (0.1% fire rate, mostly false
    positives such as the song title 'Sing, Sing, Sing')."""
    import quarl.memsp.live_proposer as live_proposer
    assert not hasattr(live_proposer, "duplicate_list_items")


def test_search_results_label_recording_time_as_recorded_at():
    from quarl.trainer.ppo.memsp_ray_trainer import (
        MemSPRayTrainer, _solver_demo_information_block,
    )
    block = _solver_demo_information_block([("m1", "Nia learned violin", "4 March 2024", [])], "Nia violin", 2)
    assert '"recorded_at": ["4 March 2024"]' in block and "timestamps" not in block
    assert "recorded_at" in MemSPRayTrainer.TIME_ANSWER_RULE
    assert "recorded_at" in MemSPRayTrainer.SOLVER_SEARCH_RULES
    import inspect
    from quarl.tool import memory_tool
    source = inspect.getsource(memory_tool)
    assert '"recorded_at": d.get("timestamps", [])' in source


def test_update_indices_trim_takes_single_rows_from_the_largest_groups():
    from quarl.trainer.ppo.memsp_ray_trainer import qproposer_update_indices

    # one exam of 16 trainable rows: 8 single_hop, 4 temporal, 3 multi_hop + 1 untrainable
    cands = ([{"proposer_trainable": True, "qtype": "single_hop"}] * 8
             + [{"proposer_trainable": True, "qtype": "temporal"}] * 4
             + [{"proposer_trainable": True, "qtype": "multi_hop"}] * 3
             + [{"proposer_trainable": False, "qtype": "multi_hop"}])
    kept = qproposer_update_indices(cands, qprop_n=16, world_size=4, adv_estimator="reinforce_plus_plus_baseline")
    assert len(kept) == 12 and len(kept) % 4 == 0
    by = {}
    for i in kept:
        by.setdefault(cands[i]["qtype"], 0)
        by[cands[i]["qtype"]] += 1
    # 3 rows trimmed from the largest group only; temporal and multi-hop untouched
    assert by == {"single_hop": 5, "temporal": 4, "multi_hop": 3}
