"""Question-pipeline fixes of 2026-11-06 (ledger 432-433; outputs/hourly_monitor/qgen_pipeline_deep_dive_20261106)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINER = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()


def test_temporal_slots_get_turn_windows_under_qgen_unified():
    # v67: repeated temporal slots of one session wrote the same question (26% duplicates)
    assert 'QTYPE_SHOWN.get(qtype) == "one" and (qtype != "temporal" or unified)' in TRAINER
    assert 'if t.get("qgen_unified"):\n                    base["search_focus_window"] = t.get("search_focus_window")' in TRAINER


def test_single_session_list_answers_are_salvaged_under_qgen_unified():
    # v67 rejected 367 such slots (cross_time_source_contract) while relabeling other single-session multi slots
    assert 'and (not list_compose or bool(t.get("qgen_unified")))' in TRAINER


def test_gates_know_the_writers_date_convention():
    from quarl.memsp.correctness_judge import CORRECTNESS_SYSTEM, TIME_ANSWER_CONVENTION
    from quarl.memsp.uniqueness_gate import UNIQUENESS_SYSTEM
    from quarl.memsp.search_proposer import QTYPE_TASK

    assert TIME_ANSWER_CONVENTION in CORRECTNESS_SYSTEM
    # the gate's examples are the writer's own (same session date, same phrases)
    for pair in ("'last Friday' -> 'the Friday before 7 March 2023'", "'last week' -> 'the week before 7 March 2023'",
                 "'yesterday' -> '6 March 2023'"):
        assert pair in TIME_ANSWER_CONVENTION and pair in QTYPE_TASK["temporal"]
    assert "the same time as the worked-out date, not a different answer" in UNIQUENESS_SYSTEM


def test_gate_c_session_headers_carry_the_weekday():
    from quarl.memsp.correctness_judge import correctness_messages

    user = correctness_messages("x", "q", "a", [{"span_id": "s1:1", "session_id": "s1",
                                                  "timestamp": "9:14 pm on 4 July, 2022", "text": "Mia: hi"}])[1]["content"]
    assert "Session 1 (Monday, 4 July 2022)" in user


def test_named_person_rule_in_compose_and_gate_c():
    from quarl.memsp.aggregate_proposer import unified_compose_system
    from quarl.memsp.correctness_judge import CORRECTNESS_SYSTEM

    for qtype in ("single_hop", "temporal", "multi_hop", "open_domain"):
        assert "what the other person did is not theirs" in unified_compose_system(qtype)
    assert "what the other person did, has or said is not theirs" in CORRECTNESS_SYSTEM


def test_open_domain_shows_a_no_answer():
    from quarl.memsp.aggregate_proposer import unified_draft_demonstration, unified_draft_system

    demos = str(unified_draft_demonstration("open_domain"))
    assert "Likely no; he trains at 5 am every day" in demos and "Likely yes" in demos
    assert "'Likely no' is as good an answer as 'Likely yes'" in unified_draft_system("open_domain")
