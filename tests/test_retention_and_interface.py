"""2026-10-01: retention reservoir selection and the solver/writer memory-format definitions."""
import json

from quarl.memsp.stage2_prompts import (
    WRITER_STATIC_RULES,
    merge_structured_entry,
    solver_view,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer, select_hidden_writer_replay


def _question(q, qtype, span):
    return {"q": q, "a": "x", "qtype": qtype, "evidence_ids": [span],
            "origin": "self_play_generated", "replay_eligible": True}


def _extras(entries, writer_n=2):
    return [{"stream_id": "st", "k": 5, "j": 1, "mk_entries": json.dumps(entries)}
            for _ in range(writer_n)]


def test_retention_spends_whole_quota_on_questions_whose_evidence_is_still_stored():
    bank = {"st": [
        _question("q1", "single_hop", "s1:1"),
        _question("q2", "temporal", "s2:1"),
        _question("q3", "multi_hop", "s3:1"),
        _question("lost", "single_hop", "s4:1"),  # evidence no longer cited by the bank
    ]}
    entries = [{"id": f"m{i}", "fact": f"f{i}", "source_span_ids": [span],
                "source_sessions": [], "history": []}
               for i, span in enumerate(["s1:1", "s2:1", "s3:1"], 1)]
    chosen = select_hidden_writer_replay(
        bank, _extras(entries), writer_n=2, max_per_dialog=3, seed=0,
        evaluation_split=False, require_prewrite_evidence=True,
    )[0]
    assert sorted(q["q"] for q in chosen) == ["q1", "q2", "q3"]
    assert {q["qtype"] for q in chosen} == {"single_hop", "temporal", "multi_hop"}


def test_hidden_replay_default_keeps_reward_evaluation_split():
    bank = {"st": [_question(f"q{i}", "single_hop", f"s{i}:1") for i in range(1, 5)]}
    chosen = select_hidden_writer_replay(bank, _extras([]), writer_n=2, max_per_dialog=4, seed=0)[0]
    # reservoir-style questions carry no split -> only the reward half is filled by default
    assert len(chosen) == 2


def test_solver_system_defines_every_memory_field_it_can_see():
    system = MemSPRayTrainer.SOLVER_SYSTEM
    for token in ("CURRENT", "recorded_at", "history", "superseded", "SUPERSEDED:",
                  "queries_executed", "queries_rejected", "previously_returned_ids_omitted",
                  "search_calls_remaining"):
        assert token in system, token
    assert "retracted" not in system.lower()


def test_writer_rules_define_the_rendered_memory_format():
    entry = merge_structured_entry(
        {"id": "m1", "fact": "Omar has 1 dog", "source_span_ids": ["s1:1"],
         "source_sessions": [{"session_id": "s1", "timestamp": "1 May, 2023"}], "history": []},
        {"op": "update", "id": "m1", "fact": "Omar has 2 dogs", "source_span_ids": ["s2:1"],
         "source_sessions": [{"session_id": "s2", "timestamp": "2 June, 2023"}]},
    )
    view = solver_view(entry)
    assert view.startswith("SUPERSEDED: Omar has 1 dog") and "| CURRENT: Omar has 2 dogs" in view
    assert "MEMORY FORMAT" in WRITER_STATIC_RULES and "SUPERSEDED:" in WRITER_STATIC_RULES
