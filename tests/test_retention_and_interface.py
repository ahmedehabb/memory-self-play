"""Solver/writer memory-format interface definitions."""

from quarl.memsp.stage2_prompts import (
    WRITER_STATIC_RULES,
    merge_structured_entry,
    solver_view,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def test_solver_system_defines_every_memory_field_it_can_see():
    system = MemSPRayTrainer.SOLVER_SYSTEM
    for token in ("CURRENT", "recorded_at",
                  "queries_executed", "queries_rejected", "previously_returned_ids_omitted",
                  "search_calls_remaining"):
        assert token in system, token
    assert "retracted" not in system.lower()
    # 2026-10-13: UPDATE overwrites; a search result has no history list and the
    # solver is told about no such field.
    assert "superseded" not in system.lower() and "history (" not in system


def test_writer_rules_define_the_rendered_memory_format():
    entry = merge_structured_entry(
        {"id": "m1", "fact": "Omar has 1 dog", "source_span_ids": ["s1:1"],
         "source_sessions": [{"session_id": "s1", "timestamp": "1 May, 2023"}], "history": []},
        {"op": "update", "id": "m1", "fact": "Omar has 2 dogs", "source_span_ids": ["s2:1"],
         "source_sessions": [{"session_id": "s2", "timestamp": "2 June, 2023"}]},
    )
    view = solver_view(entry)
    # 2026-10-13: the earlier version stays as provenance (metrics) but is not rendered
    assert [h["fact"] for h in entry["history"]] == ["Omar has 1 dog"]
    assert view == "CURRENT: Omar has 2 dogs [recorded: 2 June, 2023]"
    # 2026-10-13: UPDATE overwrites; the rendered format carries no history clause.
    assert "MEMORY FORMAT" in WRITER_STATIC_RULES and "[recorded:" in WRITER_STATIC_RULES
    assert "SUPERSEDED" not in WRITER_STATIC_RULES
