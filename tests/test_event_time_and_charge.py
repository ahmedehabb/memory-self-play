"""2026-09-29: authored-text-only budget charge; 2026-09-30: update guards (event_time field removed)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quarl.memsp.stage2_prompts import (
    attach_provenance, charged_text, merge_structured_entry, normalize_entry,
    parse_ops, solver_view, writer_ops_messages, writer_output_contract_text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quarl/tool"))
import memory_server  # noqa: E402

SESSIONS = [{"session_id": "s1", "timestamp": "3:00 pm on 12 June, 2023",
             "turns": [{"speaker": "Ivo", "text": "I ran the half-marathon last Sunday!"}]}]


def test_charge_counts_only_authored_text_not_metadata():
    entry = {"id": "m1", "fact": "Ivo ran the half-marathon last Sunday",
             "source_sessions": [{"session_id": "s1", "timestamp": "3:00 pm on 12 June, 2023"}],
             "source_span_ids": ["s1:1"], "history": [
                 {"fact": "Ivo trained for a half-marathon", "status": "superseded",
                  "source_sessions": [{"session_id": "s0", "timestamp": "1 May, 2023"}]}]}
    view = solver_view(entry)
    # 2026-10-13: UPDATE overwrites -- the superseded version is provenance only
    assert "CURRENT:" in view and "[recorded:" in view and "SUPERSEDED" not in view
    assert "trained for" not in view
    charged = charged_text(entry)
    assert "CURRENT" not in charged and "recorded" not in charged and "SUPERSEDED" not in charged
    assert charged == "Ivo ran the half-marathon last Sunday"


def test_writer_ops_reject_unknown_fields_and_server_charges_authored_text_only():
    # 2026-09-30: `event_time` was removed; an op carrying it (or any extra key) is invalid.
    extra = ('{"operations":[{"op":"add","text":"x","event_time":"the Sunday before 12 June 2023",'
             '"source_span_ids":["s1:1"]}]}')
    _, status = parse_ops(extra, return_diagnostics=True)
    assert not status["contract_valid"]
    assert "event_time" not in writer_output_contract_text()
    assert "event_time" not in writer_ops_messages("task")[0]["content"]
    memory_server._stores.clear()
    client = TestClient(memory_server.app)
    op = attach_provenance({"op": "add", "text": "Ivo ran the half-marathon last Sunday",
                            "source_span_ids": ["s1:1"]}, SESSIONS)
    op.pop("text")
    out = client.post("/write", json={"episode_id": "ev", "entries": [op]}).json()
    assert out["ok"], out
    assert client.post("/commit", json={"episode_id": "ev"}).json()["ok"]
    hits = client.post("/search", json={"episode_id": "ev", "queries": ["half-marathon"],
                                         "topk": 3}).json()["result"][0]
    assert hits and "event_time" not in hits[0]
    dump = client.post("/dump", json={"episode_id": "ev"}).json()
    stored = dump["entries"][0]
    expected = memory_server.count_tokens(charged_text(stored))
    assert dump["total_tokens"] == expected
    assert expected < memory_server.count_tokens(solver_view(stored))


def test_reasserted_update_is_applied_as_written_and_keeps_old_version():
    """2026-10-01: an UPDATE that repeats the old text is applied as written (no silent
    date-keeping no-op); the old version and its original date stay in history."""
    from quarl.memsp.stage2_prompts import merge_structured_entry

    old = {"id": "m34", "fact": "Melanie took her kids to a pottery workshop last Friday",
           "source_sessions": [{"session_id": "s8", "timestamp": "1:51 pm on 15 July, 2023"}],
           "source_span_ids": ["s8:2"], "history": []}
    same = {"op": "update", "id": "m34", "fact": "Melanie took her kids to a pottery workshop last Friday.",
            "source_sessions": [{"session_id": "s16", "timestamp": "12:09 am on 13 September, 2023"}],
            "source_span_ids": ["s16:8"]}
    merged = merge_structured_entry(old, same)
    assert merged["source_sessions"] == same["source_sessions"]
    assert [(h["fact"], h["source_sessions"], h["status"]) for h in merged["history"]] == [
        (old["fact"], old["source_sessions"], "superseded"),
    ]


