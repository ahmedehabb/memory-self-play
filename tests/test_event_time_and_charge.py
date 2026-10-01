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
    assert "CURRENT:" in view and "[recorded:" in view and "SUPERSEDED:" in view
    charged = charged_text(entry)
    assert "CURRENT" not in charged and "recorded" not in charged and "SUPERSEDED" not in charged
    assert charged == "Ivo trained for a half-marathon\nIvo ran the half-marathon last Sunday"


def test_writer_ops_reject_unknown_fields_and_server_charges_authored_text_only():
    # 2026-09-30: `event_time` was removed; an op carrying it (or any extra key) is invalid.
    extra = ('{"operations":[{"op":"add","text":"x","event_time":"the Sunday before 12 June 2023",'
             '"source_span_ids":["s1:1"]}]}')
    _, status = parse_ops(extra, return_diagnostics=True)
    assert not status["contract_valid"]
    assert "event_time" not in writer_output_contract_text()
    assert "EXAMPLE 7" not in writer_ops_messages("task")[0]["content"]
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


def test_reasserted_update_keeps_original_dates_and_pushes_no_history():
    """2026-09-30: an UPDATE with unchanged fact text re-mentions, it does not re-date.
    Real case: 'took her kids to a pottery workshop last Friday' said 15 July, re-asserted
    verbatim on 13 September -> recorded_at must stay 15 July (else 'last Friday' resolves
    to the wrong week). New spans are kept as extra provenance; changed text still merges."""
    from quarl.memsp.stage2_prompts import merge_structured_entry

    old = {"id": "m34", "fact": "Melanie took her kids to a pottery workshop last Friday",
           "source_sessions": [{"session_id": "s8", "timestamp": "1:51 pm on 15 July, 2023"}],
           "source_span_ids": ["s8:2"], "history": []}
    same = {"op": "update", "id": "m34", "fact": "Melanie took her kids to a pottery workshop last Friday.",
            "source_sessions": [{"session_id": "s16", "timestamp": "12:09 am on 13 September, 2023"}],
            "source_span_ids": ["s16:8"]}
    merged = merge_structured_entry(old, same)
    assert merged["source_sessions"] == old["source_sessions"]
    assert merged["source_span_ids"] == ["s8:2", "s16:8"]
    assert merged["history"] == []
    changed = dict(same, fact="Melanie took her kids to a second pottery workshop last Friday")
    merged2 = merge_structured_entry(old, changed)
    assert merged2["source_sessions"] == changed["source_sessions"]
    assert len(merged2["history"]) == 1 and merged2["history"][0]["fact"] == old["fact"]


def test_update_naming_only_other_people_is_a_wrong_target():
    """2026-09-30: an UPDATE whose fact names none of the people the current fact names is
    preserved as a separate ADD (the server path), never merged over the old fact."""
    from quarl.memsp.stage2_prompts import validate_update

    old = {"id": "m10", "fact": "Caroline felt accepted through the LGBTQ support group",
           "source_sessions": [], "source_span_ids": ["s1:7"], "history": []}
    ok, reason = validate_update(old, {"op": "update", "id": "m10",
                                       "fact": "Melanie plans to swim with the kids", "source_span_ids": ["s8:34"]})
    assert (ok, reason) == (False, "subject_mismatch")
    ok, reason = validate_update(old, {"op": "update", "id": "m10",
                                       "fact": "Caroline now leads the LGBTQ support group she joined", "source_span_ids": ["s9:1"]})
    assert ok and reason == "trusted_content_update"
    # facts without any name on one side are not judged
    ok, _ = validate_update(old, {"op": "update", "id": "m10", "fact": "She now leads the group", "source_span_ids": ["s9:1"]})
    assert ok
