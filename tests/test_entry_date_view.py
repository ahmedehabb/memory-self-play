"""2026-10-16: memsp.entry_date_view / memory_server --entry_date_view.

``last`` (default) must render every entry exactly as before. ``provenance`` shows a rewritten
entry with the date it was first recorded plus the date of each later rewrite, from the
server-side history (no history text), in the text view and in search results;
``last_with_first`` keeps the last-write date as recorded_at and adds first_recorded_at. The writer
view keeps the last-write date under every view.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quarl.memsp import stage2_prompts
from quarl.memsp.stage2_prompts import (
    ENTRY_PROVENANCE_DATES_DEFINITION, entry_dates, merge_structured_entry, render_memory,
    search_hit_dates, solver_view, writer_view,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quarl/tool"))
import memory_server  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MAY8 = "1:56 pm on 8 May, 2023"
JUN9 = "7:55 pm on 9 June, 2023"
JUL6 = "8:18 pm on 6 July, 2023"


def _entry(eid, fact, sid, ts, spans):
    return {"id": eid, "fact": fact, "source_sessions": [{"session_id": sid, "timestamp": ts}],
            "source_span_ids": spans, "history": []}


def _rewritten():
    """m2 written at s1 (8 May), rewritten at s3 (9 June) and again at s6 (6 July)."""
    e = _entry("m2", "Caroline attended an LGBTQ support group yesterday", "s1", MAY8, ["s1:3"])
    e = merge_structured_entry(e, _entry("m2", "Caroline attended an LGBTQ support group yesterday "
                                         "and now volunteers there", "s3", JUN9, ["s3:2"]))
    return merge_structured_entry(e, _entry("m2", "Caroline attended an LGBTQ support group yesterday "
                                            "and now volunteers there weekly", "s6", JUL6, ["s6:4"]))


def _old_solver_view(entry):
    """solver_view as it was before 2026-10-16 (the ``last`` view must stay byte-identical)."""
    e = stage2_prompts.normalize_entry(entry)
    times = [str(s.get("timestamp", "unknown")) for s in e["source_sessions"]]
    suffix = f" [recorded: {'; '.join(dict.fromkeys(times))}]" if times else ""
    return f"CURRENT: {e['fact']}{suffix}".strip()


@pytest.fixture()
def view(monkeypatch):
    def set_view(value):
        monkeypatch.setattr(stage2_prompts, "ENTRY_DATE_VIEW", value)
    return set_view


def test_default_view_is_last_and_renders_exactly_as_before():
    assert stage2_prompts.ENTRY_DATE_VIEW == "last"
    plain = _entry("m1", "Melanie paints sunsets", "s1", MAY8, ["s1:5"])
    two_sessions = {**plain, "source_sessions": [{"session_id": "s1", "timestamp": MAY8},
                                                 {"session_id": "s2", "timestamp": JUN9},
                                                 {"session_id": "s1", "timestamp": MAY8}]}
    undated = {**plain, "source_sessions": []}
    for entry in (plain, two_sessions, undated, _rewritten()):
        assert solver_view(entry) == _old_solver_view(entry)
        assert writer_view(entry) == f"[{entry['id']}] {_old_solver_view(entry)}"
    assert solver_view(_rewritten()).endswith(f"[recorded: {JUL6}]")
    assert search_hit_dates(_rewritten()) == {"timestamps": [JUL6]}


def test_provenance_shows_first_recorded_and_every_rewrite_date(view):
    view("provenance")
    rewritten = _rewritten()
    assert entry_dates(rewritten) == ([MAY8], [JUN9, JUL6])
    assert solver_view(rewritten) == (
        "CURRENT: Caroline attended an LGBTQ support group yesterday and now volunteers there "
        f"weekly [recorded: {MAY8}; updated: {JUN9}; {JUL6}]"
    )
    assert search_hit_dates(rewritten) == {"timestamps": [MAY8], "updated_timestamps": [JUN9, JUL6]}
    # never-rewritten entries are unchanged
    plain = _entry("m1", "Melanie paints sunsets", "s1", MAY8, ["s1:5"])
    assert solver_view(plain) == _old_solver_view(plain)
    assert search_hit_dates(plain) == {"timestamps": [MAY8]}


def test_last_with_first_keeps_the_last_write_and_adds_the_first_date(view):
    view("last_with_first")
    rewritten = _rewritten()
    assert solver_view(rewritten).endswith(f"[recorded: {JUL6}; first recorded: {MAY8}]")
    assert search_hit_dates(rewritten) == {"timestamps": [JUL6], "first_timestamps": [MAY8]}
    plain = _entry("m1", "Melanie paints sunsets", "s1", MAY8, ["s1:5"])
    assert solver_view(plain) == _old_solver_view(plain)
    assert search_hit_dates(plain) == {"timestamps": [MAY8]}
    same_session = merge_structured_entry(plain, _entry("m1", "Melanie paints sunsets at dawn", "s1", MAY8, ["s1:6"]))
    assert search_hit_dates(same_session) == {"timestamps": [MAY8]}


def test_provenance_lists_a_date_once_and_skips_same_session_rewrites(view):
    view("provenance")
    e = _entry("m3", "Sam started painting", "s4", JUN9, ["s4:1"])
    same_session = merge_structured_entry(e, _entry("m3", "Sam started painting landscapes", "s4", JUN9, ["s4:2"]))
    assert entry_dates(same_session) == ([JUN9], [])
    back_and_forth = merge_structured_entry(
        merge_structured_entry(e, _entry("m3", "Sam paints weekly", "s6", JUL6, ["s6:1"])),
        _entry("m3", "Sam paints weekly with Evan", "s6", JUL6, ["s6:3"]),
    )
    assert entry_dates(back_and_forth) == ([JUN9], [JUL6])


def test_writer_view_keeps_the_last_write_date_under_provenance(view):
    view("provenance")
    rewritten = _rewritten()
    assert writer_view(rewritten).endswith(f"[recorded: {JUL6}]")
    assert render_memory([rewritten]) == f"- {writer_view(rewritten)}"
    assert "updated:" not in render_memory([rewritten])


def test_unknown_view_is_refused(view):
    view("first_only")
    with pytest.raises(ValueError, match="unknown entry date view"):
        solver_view(_rewritten())


# ---------------------------------------------------------------- memory server


@pytest.fixture()
def client():
    memory_server._stores.clear()
    return TestClient(memory_server.app)


def _seed_and_search(client, episode):
    rewritten = _rewritten()
    plain = _entry("m1", "Melanie paints sunsets by the lake", "s1", MAY8, ["s1:5"])
    out = client.post("/write", json={
        "episode_id": episode, "reconstruction_write": True,
        "entries": [stage2_prompts.entry_to_add_seed_op(e) for e in (plain, rewritten)],
    }).json()
    assert out["ok"], out
    assert client.post("/commit", json={"episode_id": episode}).json()["ok"]
    hits = client.post("/search", json={
        "episode_id": episode, "queries": ["Caroline support group", "Melanie sunsets lake"], "topk": 1,
    }).json()["result"]
    return hits[0][0], hits[1][0]


def test_server_last_view_returns_the_old_hit_shape(client):
    caroline, melanie = _seed_and_search(client, "last-view")
    assert caroline["id"] == "m2" and caroline["timestamps"] == [JUL6]
    assert "updated_timestamps" not in caroline and "updated_timestamps" not in melanie
    assert caroline["text"].endswith(f"[recorded: {JUL6}]")
    assert client.get("/status").json()["entry_date_view"] == "last"


def test_server_provenance_view_returns_first_and_update_dates(client, view):
    view("provenance")
    caroline, melanie = _seed_and_search(client, "provenance-view")
    assert caroline["timestamps"] == [MAY8]
    assert caroline["updated_timestamps"] == [JUN9, JUL6]
    assert caroline["text"].endswith(f"[recorded: {MAY8}; updated: {JUN9}; {JUL6}]")
    assert melanie["timestamps"] == [MAY8] and "updated_timestamps" not in melanie
    assert client.get("/status").json()["entry_date_view"] == "provenance"


def test_server_live_update_is_dated_by_provenance(client, view):
    """A live UPDATE (not a reconstruction) moves the entry's last-write date; under
    provenance the first-recorded date is still shown."""
    view("provenance")
    add = {"op": "add", "text": "Evan went on a trip to Canada last week",
           "source_sessions": [{"session_id": "s5", "timestamp": MAY8}], "source_span_ids": ["s5:1"]}
    assert client.post("/write", json={"episode_id": "live", "entries": [add]}).json()["ok"]
    update = {"op": "update", "id": "m1", "text": "Evan went on a trip to Canada last week and met a Canadian woman",
              "source_sessions": [{"session_id": "s6", "timestamp": JUL6}], "source_span_ids": ["s6:2"]}
    assert client.post("/write", json={"episode_id": "live", "entries": [update]}).json()["ok"]
    client.post("/commit", json={"episode_id": "live"})
    hit = client.post("/search", json={"episode_id": "live", "queries": ["Evan Canada trip"], "topk": 1}).json()["result"][0][0]
    assert hit["timestamps"] == [MAY8] and hit["updated_timestamps"] == [JUL6]


def test_server_cli_flag_sets_the_view():
    source = (REPO / "quarl/tool/memory_server.py").read_text()
    assert '"--entry_date_view", type=str, default="last"' in source
    assert "_stage2_prompts.ENTRY_DATE_VIEW = args.entry_date_view" in source


# ---------------------------------------------------------------- memory tool (solver JSON)


def _tool_returning(doc):
    from quarl.tool.memory_tool import MemorySearchTool
    import threading

    tool = object.__new__(MemorySearchTool)
    tool.topk, tool.backend, tool.min_score = 16, "bm25", 0.0
    tool.dense_query_prefix, tool.dense_weight, tool.max_search_calls = "", 0.5, 2
    tool._dense_tokenizer, tool.max_query_tokens = None, None
    tool._dense_tokenizer_lock = threading.Lock()
    tool._instance_dict = {"request": {
        "episode_id": "episode", "memory_store_id": None, "memory_revision": None, "response": "",
        "reward": [], "search_calls": 0, "normalized_queries": set(), "returned_entry_ids": set(),
    }}
    tool._post = lambda endpoint, payload: {
        "ok": True, "committed": True, "store_id": "a" * 32, "revision": 1, "result": [[doc]],
    }
    response, _, _ = asyncio.run(tool.execute("request", {"query_list": ["Caroline group"]}))
    return json.loads(response.text)["result"][0]


def test_solver_json_shows_updated_at_only_for_rewritten_entries():
    rewritten = _tool_returning({"id": "m2", "fact": "f", "timestamps": [MAY8], "updated_timestamps": [JUL6]})
    assert rewritten == {"id": "m2", "fact": "f", "recorded_at": [MAY8], "updated_at": [JUL6]}
    first = _tool_returning({"id": "m2", "fact": "f", "timestamps": [JUL6], "first_timestamps": [MAY8]})
    assert first == {"id": "m2", "fact": "f", "recorded_at": [JUL6], "first_recorded_at": [MAY8]}
    plain = _tool_returning({"id": "m1", "fact": "g", "timestamps": [MAY8]})
    assert plain == {"id": "m1", "fact": "g", "recorded_at": [MAY8]}


def test_server_last_with_first_view(client, view):
    view("last_with_first")
    caroline, melanie = _seed_and_search(client, "first-view")
    assert caroline["timestamps"] == [JUL6] and caroline["first_timestamps"] == [MAY8]
    assert "updated_timestamps" not in caroline and "first_timestamps" not in melanie
    assert caroline["text"].endswith(f"[recorded: {JUL6}; first recorded: {MAY8}]")


# ---------------------------------------------------------------- trainer / launchers


def test_solver_format_sentence_anchor_exists_once():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    anchor = "Shown as text, an entry reads 'CURRENT: <fact> [recorded: ...]'. "
    assert MemSPRayTrainer.SOLVER_SYSTEM.count(anchor) == 1
    assert MemSPRayTrainer.MEMORY_INTERFACE_DEFINITION.count(anchor) == 1
    assert "updated_at" in ENTRY_PROVENANCE_DATES_DEFINITION
    assert "[recorded: ...; updated: ...]" in ENTRY_PROVENANCE_DATES_DEFINITION
    definitions = stage2_prompts.ENTRY_DATE_VIEW_DEFINITIONS
    assert set(definitions) == set(stage2_prompts.ENTRY_DATE_VIEWS) - {"last"}
    assert "first_recorded_at" in definitions["last_with_first"]
    assert "[recorded: ...; first recorded: ...]" in definitions["last_with_first"]
    source = (REPO / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert 'self.entry_date_view = str(mcfg.get("entry_date_view", "last"))' in source
    assert 'server_date_view = str(status.get("entry_date_view") or "last")' in source


def test_config_and_launchers_default_to_last():
    config = (REPO / "quarl/config/rl_config.yaml").read_text()
    assert "\n  entry_date_view: last  #" in config
    assert "memsp.entry_date_view=${ENTRY_DATE_VIEW:-last}" in (REPO / "examples/memsp/train_s4_scratch.sh").read_text()
    assert '--entry_date_view "${ENTRY_DATE_VIEW:-last}"' in (REPO / "scripts/launch_real_training.sh").read_text()
