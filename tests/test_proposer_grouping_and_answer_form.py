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
from quarl.memsp.live_proposer import (
    duplicate_list_items, gate_b_content_disagreement, prompt_label_leaks,
)
from quarl.trainer.ppo.memsp_ray_trainer import _is_well_formed_abstention


def test_prompt_label_leaks_catch_exact_prompt_labels_only():
    labels = ["C7d3c_1", "C7d3c_3", "c1", "m185"]
    assert prompt_label_leaks(
        "What color are the headphones Phil mentioned in [C7d3c_3]?", "black", labels
    ) == ["C7d3c_3"]
    assert prompt_label_leaks("What did Phil say in C7d3c_1", "x", labels) == ["C7d3c_1"]
    assert prompt_label_leaks("Where was entry m185 recorded?", "x", labels) == ["m185"]
    # short ids count only when bracketed; ordinary words never match
    assert prompt_label_leaks("What did the c1 driver buy?", "a car", labels) == []
    assert prompt_label_leaks("What is in [c1]?", "a car", labels) == ["c1"]
    assert prompt_label_leaks("What color are Phil's headphones?", "black", labels) == []
    assert prompt_label_leaks("anything", "x", None) == []


def test_gate_b_quarantines_only_real_content_disagreement():
    # Real audited cases: format / paraphrase agreements and empty answers are not disagreements.
    assert not gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "October 4, 2022"}, "4 October 2022")
    assert not gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "Macy's"}, "a Macy's store")
    assert not gate_b_content_disagreement({"passed": False, "solver_prediction": ""}, "2 March 2022")
    assert not gate_b_content_disagreement({"passed": False, "solver_prediction": "Unknown"}, "2016")
    assert gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "Galway, London, Paris, The Cliffs of Moher"},
        "Ireland, London, NYC")
    assert gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "30 May 2022"}, "in the past few weeks")
    # The candidate contained in a LONGER B answer: the full history holds more
    # than the candidate listed (audited broken lists) -> stays quarantined.
    assert gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "local rock concert, epic rock concert"},
        "rock concert, rock concert")
    # Partial overlap is a real conflict for dates and lists: stays quarantined.
    assert gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "4 November 2022"}, "4 November 2021")
    assert gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "Paradise Lake"}, "lake, mountains")
    # A consistent subset of the candidate's list is released.
    assert not gate_b_content_disagreement(
        {"passed": False, "solver_prediction": "The Name of the Wind"},
        "The Name of the Wind, Harry Potter, Game of Thrones")
    # A passing or inconclusive B never quarantines.
    assert not gate_b_content_disagreement({"passed": True, "solver_prediction": "x"}, "y")
    assert not gate_b_content_disagreement({"passed": None, "solver_prediction": "x"}, "y")
    assert not gate_b_content_disagreement(None, "y")


def test_abstention_exemption_uses_only_the_final_json_object():
    assert _is_well_formed_abstention('<think>x</think>{"evidence_ids":[],"question":"","answer":""}')
    hedged = ('{"question":"","answer":"","evidence_ids":[]}\n\n'
              '{"question":"What events has Mia organized?","answer":"fundraiser","evidence_ids":["c1","m5"]}')
    assert not _is_well_formed_abstention(hedged)
    assert not _is_well_formed_abstention('{"question":"Q?","answer":"A","evidence_ids":["c1"]}')
    assert not _is_well_formed_abstention("no json at all")


def test_duplicate_list_items_are_exact_repeats_only():
    assert duplicate_list_items("forest, mountains, forest") == ["forest"]
    assert duplicate_list_items("painting, painting, painting") == ["painting"]
    assert duplicate_list_items("Doll; doll") == ["doll"]
    assert duplicate_list_items("rock concert, jazz concert") == []
    assert duplicate_list_items("7 May 2023") == []
    assert duplicate_list_items("") == []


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
