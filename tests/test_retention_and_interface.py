"""Solver/writer memory-format interface definitions."""

from quarl.memsp.stage2_prompts import (
    WRITER_STATIC_RULES,
    merge_structured_entry,
    solver_view,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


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
