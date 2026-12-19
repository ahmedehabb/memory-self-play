"""Memory store audit (2026-10-16): every layer that counts, applies, indexes or shows memory.

User: "make sure we don't have any bug in terms of memory servers themselves: in the calculation
of tokens (should be the real tokenizer), in updating counts, in updating stuff, all!"

Semantics under test (user decisions 2026-10-13/14): UPDATE overwrites (the old text leaves the
memory, every view, search and the budget; ``history`` is invisible provenance); DELETE frees the
entry's tokens; budget = base + ceil(ratio x intake tokens); the charge is the CURRENT text of each
entry only (ids and dates are not counted); operations apply in order; an ADD or lengthening UPDATE
that does not fit is refused and so is every later one of the transaction ("an earlier operation did
not fit"); the follow-up merge is idempotent; the store's answer reports tokens_needed / tokens_free.

The same transaction goes through four implementations that must agree: the memory server
(/write, training commits and validation seeding), ``apply_ops_locally`` (prefix refresh and
validation rebuilds), ``review_writer_transaction`` (the store answer the rollout gives the writer)
and ``merged_writer_transaction`` (how the trainer turns an answered reply into one write). Token
counts use the real Qwen3 tokenizer everywhere (the tests skip when it is not on this machine).
"""
import os
import asyncio
import json
import math
import random
import re
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from quarl.memsp.stage2_prompts import (
    apply_ops_locally,
    attach_provenance,
    charged_text,
    drop_invalid_provenance_ops,
    drop_invalid_target_ops,
    entry_to_add_seed_op,
    parse_ops,
    render_memory,
    render_sessions,
    solver_view,
    writer_task_prompt,
)
from quarl.memsp.writer_env import (
    merged_writer_transaction,
    review_writer_transaction,
    writer_feedback_text,
)
from quarl.tool import memory_server

_QWEN3 = Path(
    os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/hf_home/hub/"
    "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)


@pytest.fixture(scope="module")
def qwen():
    if not _QWEN3.is_dir():
        pytest.skip("Qwen3-8B tokenizer not on this machine")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(_QWEN3))


@pytest.fixture()
def count(qwen):
    return lambda text: len(qwen.encode(str(text), add_special_tokens=False))


@pytest.fixture()
def client(qwen, monkeypatch):
    """The real memory server with the real tokenizer (as launched with --tokenizer <actor>)."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(memory_server, "_tokenizer", qwen)
    monkeypatch.setattr(memory_server, "_tokenizer_name", str(_QWEN3))
    monkeypatch.setattr(memory_server, "_dense_encoder", None)
    monkeypatch.setattr(memory_server, "_TEXT_EMBEDDING_CACHE", OrderedDict())
    memory_server._stores.clear()
    yield TestClient(memory_server.app)
    memory_server._stores.clear()


OLD_TS = "1:56 pm on 8 May, 2023"
NEW_TS = "7:30 pm on 20 June, 2023"
SESSION = {
    "session_id": "s5", "timestamp": NEW_TS,
    "turns": [
        {"speaker": "Noor", "text": "I finally finished the pottery course and kept the blue vase."},
        {"speaker": "Dana", "text": "Nice! Did you sign up for the Larkspur 10K in September?"},
        {"speaker": "Noor", "text": "Yes, on 30 September; my running club is the Dawn Striders."},
        {"speaker": "Dana", "text": "Café naïve question: is Fig the kitten still hissing at Quill? 🙂"},
    ],
}


def _entry(entry_id, fact, ts=OLD_TS, session_id="s1"):
    return {"id": entry_id, "fact": fact, "source_sessions": [{"session_id": session_id, "timestamp": ts}],
            "source_span_ids": [f"{session_id}:1"], "history": []}


BASE = [
    _entry("m1", "Noor is taking a pottery course"),
    _entry("m2", "Noor has 2 cats, Quill and Sorrel"),
    _entry("m3", "Noor works night shifts as a pharmacist and is saving for a trip to Japan"),
    _entry("m4", "Dana runs a bakery called Crumb & Co. in Leeds"),
]


def _add(text, span="s5:1"):
    return {"op": "add", "text": text, "source_span_ids": [span]}


def _update(entry_id, text, span="s5:1"):
    return {"op": "update", "id": entry_id, "text": text, "source_span_ids": [span]}


def _delete(entry_id):
    return {"op": "delete", "id": entry_id}


def _total(entries, count):
    return sum(count(charged_text(e)) for e in entries)


def _seed(client, eid, entries, budget):
    out = client.post("/write", json={
        "episode_id": eid, "entries": [entry_to_add_seed_op(e) for e in entries],
        "budget_tokens": budget, "reconstruction_write": True,
    }).json()
    assert out["ok"], out
    return out


def _dump(client, eid):
    return client.post("/dump", json={"episode_id": eid}).json()


def _server_write(client, eid, ops, addressable):
    """The training commit's order: provenance, then only addressable targets, then the store."""
    staged = [attach_provenance(op, [SESSION]) for op in ops]
    staged, _dropped = drop_invalid_target_ops(staged, addressable)
    out = client.post("/write", json={"episode_id": eid, "entries": staged}).json()
    assert out["ok"], out
    return out, staged


def _assert_store_invariants(client, eid, budget, count, before_total):
    state = _dump(client, eid)
    entries = state["entries"]
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)) == state["n_entries"]
    assert all(re.fullmatch(r"m[1-9]\d*", i) for i in ids)
    assert all(e["fact"].strip() for e in entries)
    recount = _total(entries, count)
    assert state["total_tokens"] == recount                       # the server's count is the tokenizer's
    # nothing over the budget is ever stored, except an inherited memory that only shrank
    assert recount <= budget or recount <= before_total
    return state


# --------------------------------------------------------------------------------------------
# 1. token counting
# --------------------------------------------------------------------------------------------


def test_server_charges_the_real_tokenizer_count_of_the_current_text_only(client, count):
    assert client.get("/status").json()["tokenizer_enabled"] is True
    _seed(client, "t", BASE, 4096)
    out, _ = _server_write(client, "t", [
        _add("  Noor's kitten Fig (adopted last Saturday) still hisses at Quill 🙂  \n"),
        _add("Café naïve: Noor's 10K is on 30 September, 2023 with the Dawn Striders"),
    ], ["m1", "m2", "m3", "m4"])
    state = _dump(client, "t")
    facts = [e["fact"] for e in state["entries"]]
    assert facts[-2] == "Noor's kitten Fig (adopted last Saturday) still hisses at Quill 🙂"   # stripped
    expected = sum(count(f) for f in facts)
    assert out["total_tokens"] == state["total_tokens"] == expected
    # not a whitespace count, and not the rendered view: ids and recorded dates are free
    assert expected != sum(len(f.split()) for f in facts)
    rendered = sum(count(solver_view(e)) for e in state["entries"])
    assert rendered > expected
    assert sum(count(charged_text(e)) for e in state["entries"]) == expected


def test_counts_are_recomputed_when_the_same_id_is_updated(client, count):
    _seed(client, "u", BASE, 4096)
    ids = ["m1", "m2", "m3", "m4"]
    base_total = _total(BASE, count)
    longer = "Noor finished the pottery course in June 2023 and kept the blue vase she glazed herself"
    out, _ = _server_write(client, "u", [_update("m1", longer)], ids)
    assert out["total_tokens"] == base_total - count(BASE[0]["fact"]) + count(longer)
    assert out["freed_tokens"] == 0
    shorter = "Noor finished pottery"
    out, _ = _server_write(client, "u", [_update("m1", shorter)], ids)
    assert out["total_tokens"] == base_total - count(BASE[0]["fact"]) + count(shorter)
    assert out["freed_tokens"] == count(longer) - count(shorter)
    _assert_store_invariants(client, "u", 4096, count, base_total)


def test_writer_header_numbers_are_the_store_numbers(client, count, qwen):
    """'X of B tokens already used; room for this write: R' == the store the write goes to."""
    from omegaconf import OmegaConf

    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    budget = _total(BASE, count) + 37
    trainer = SimpleNamespace(
        tokenizer=qwen, writer_working_set="full", writer_retrieval_topk=8,
        _writer_dense_retriever=None, config=OmegaConf.create({"data": {"max_prompt_length": 40000}}),
    )
    messages, shown, whole, addressable = MemSPRayTrainer._writer_messages(
        trainer, BASE, [SESSION], budget, return_addressable_ids=True,
    )
    header = re.search(
        r"CURRENT BANK STATUS: (\d+) of (\d+) tokens already used \((\d+)% full\); "
        r"room for this write: (\d+) tokens \((\d+) entries total", messages[1]["content"],
    )
    used, shown_budget, _pct, room, n_entries = map(int, header.groups())
    seeded = _seed(client, "h", BASE, budget)
    assert used == seeded["total_tokens"] == _dump(client, "h")["total_tokens"]
    assert (shown_budget, room, n_entries) == (budget, budget - used, len(BASE))
    assert whole and shown == len(BASE) and addressable == ["m1", "m2", "m3", "m4"]
    # an ADD of exactly `room` tokens fits; one more token does not
    fit = ("the " * room).strip()
    assert count(fit) == room
    out, _ = _server_write(client, "h", [_add(fit)], addressable)
    assert out["not_applied"] == [] and out["total_tokens"] == budget
    out, _ = _server_write(client, "h", [_add("the")], addressable)
    assert out["not_applied"][0]["tokens"] == 1 and out["total_tokens"] == budget


def test_prefix_budget_intake_is_the_rendered_sessions_in_every_pass(qwen, count):
    """Training writes, prefix refresh, validation and its aliases use one budget definition."""
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer, validation_stream_alias

    sessions = [dict(SESSION, session_id=f"s{i}") for i in range(1, 5)]
    ref, monitor = validation_stream_alias("conv", "ref0.4"), validation_stream_alias("conv", "valtrain")
    trainer = SimpleNamespace(
        tokenizer=qwen, prefix_budget_ratio=0.25, prefix_budget_base=150, prefix_budget_cap=0,
        prefix_budget_per_session=0, stream_sessions={"conv": sessions, ref: sessions, monitor: sessions},
        _stream_budget_ratio_overrides={ref: 0.4},
    )
    intake_text = render_sessions(sessions[:3])
    # the intake is what the writer reads: session header with weekday and date, span ids, speaker names
    assert "[Session s1 — Tuesday, 7:30 pm on 20 June, 2023]" in intake_text
    assert "[span_id=s3:2] Dana: Nice!" in intake_text
    intake = count(intake_text)
    assert MemSPRayTrainer._prefix_budget(trainer, 3, "conv") == 150 + math.ceil(0.25 * intake)
    assert MemSPRayTrainer._prefix_budget(trainer, 3, monitor) == 150 + math.ceil(0.25 * intake)
    assert MemSPRayTrainer._prefix_budget(trainer, 3, ref) == 150 + math.ceil(0.4 * intake)
    budgets = [MemSPRayTrainer._prefix_budget(trainer, n, "conv") for n in range(1, 5)]
    assert budgets == sorted(budgets) and len(set(budgets)) == 4  # grows with every session written


# --------------------------------------------------------------------------------------------
# 2. budget accounting through sequences (server == local copy == store answer)
# --------------------------------------------------------------------------------------------


def _three_ways(client, count, entries, ops, budget, eid, addressable=None):
    """Apply one transaction on the server, locally and in the writer's store review; all must agree."""
    addressable = [e["id"] for e in entries] if addressable is None else addressable
    memory_server._stores.pop(eid, None)
    _seed(client, eid, entries, budget)
    before = _total(entries, count)
    server, staged = _server_write(client, eid, ops, addressable)
    state = _assert_store_invariants(client, eid, budget, count, before)
    local, _next, stats = apply_ops_locally([dict(e) for e in entries], staged, budget, 0, count_tokens=count)
    review = review_writer_transaction(
        json.dumps({"operations": ops}), entries=entries, sessions=[SESSION], budget_tokens=budget,
        count_tokens=count, addressable_ids=addressable,
    )
    assert [(e["id"], e["fact"]) for e in state["entries"]] == [(e["id"], e["fact"]) for e in local]
    assert state["total_tokens"] == _total(local, count) == review["memory_tokens"]
    assert server["freed_tokens"] == stats["freed_tokens"]
    assert review["tokens_free"] == max(0, budget - state["total_tokens"])
    refused_server = [(i["index"], i["reason"], i.get("tokens")) for i in server["not_applied"]]
    refused_local = [
        (r["index"], r["reason"], r.get("tokens")) for r in stats["op_results"]
        if not r["applied"] and r.get("reason") != "unknown_id"
    ]
    assert refused_server == refused_local
    return server, state, review


def test_add_update_longer_shorter_equal_and_delete_keep_exact_counts(client, count):
    budget = 4096
    entries = [dict(e) for e in BASE]
    total = _total(entries, count)
    steps = [
        ([_add("Noor adopted a grey kitten named Fig")], lambda t, c: t + c("Noor adopted a grey kitten named Fig")),
        ([_update("m2", "Noor has 3 cats: Quill, Sorrel and the kitten Fig")],
         lambda t, c: t - c(BASE[1]["fact"]) + c("Noor has 3 cats: Quill, Sorrel and the kitten Fig")),
        ([_update("m3", "Noor is a night-shift pharmacist")],
         lambda t, c: t - c(BASE[2]["fact"]) + c("Noor is a night-shift pharmacist")),
        ([_update("m4", "Dana runs a bakery called Crumb & Co. in Leeds")], lambda t, c: t),   # equal length
        ([_delete("m1")], lambda t, c: t - c(BASE[0]["fact"])),
    ]
    for index, (ops, expected) in enumerate(steps):
        server, state, _review = _three_ways(client, count, entries, ops, budget, f"seq{index}")
        total = expected(total, count)
        assert state["total_tokens"] == total
        entries = state["entries"]
    assert [e["id"] for e in entries] == ["m2", "m3", "m4", "m5"]
    assert len(entries) == 4


def test_unknown_and_deleted_targets_are_skipped_alone(client, count):
    ops = [
        _delete("m9"),                                   # never existed
        _update("m8", "Noor likes tea"),                 # never existed
        _delete("m2"),
        _update("m2", "Noor has 3 cats"),                # deleted earlier in this transaction
        _delete("m2"),                                   # deleted twice
        _add("Noor kept the blue vase"),
    ]
    server, state, review = _three_ways(client, count, BASE, ops, 4096, "unknown")
    assert [e["id"] for e in state["entries"]] == ["m1", "m3", "m4", "m5"]
    assert server["freed_tokens"] == count(BASE[1]["fact"])
    reasons = [item["reason"] for item in review["not_applied"]]
    assert len(reasons) == 4 and all("there is no entry" in r or "not an addressable id" in r for r in reasons)


def test_several_operations_on_one_id_apply_in_order(client, count):
    first, second = "Noor has 3 cats now", "Noor has 3 cats: Quill, Sorrel and Fig"
    _server, state, _ = _three_ways(client, count, BASE, [_update("m2", first), _update("m2", second)], 4096, "two")
    m2 = next(e for e in state["entries"] if e["id"] == "m2")
    assert m2["fact"] == second and [v["fact"] for v in m2["history"]] == [BASE[1]["fact"], first]
    server, state, _ = _three_ways(client, count, BASE, [_update("m2", second), _delete("m2")], 4096, "upd-del")
    assert "m2" not in [e["id"] for e in state["entries"]]
    # the shortening (if any) plus the entry's charge at deletion time = its original charge or more
    assert server["freed_tokens"] == max(0, count(BASE[1]["fact"]) - count(second)) + count(second)
    assert state["total_tokens"] == _total(BASE, count) - count(BASE[1]["fact"])


def test_delete_then_add_gets_a_fresh_id_and_a_new_entry_is_not_addressable(client, count):
    _server, state, _ = _three_ways(client, count, BASE, [_delete("m4"), _add("Dana moved to York")], 4096, "da")
    assert [e["id"] for e in state["entries"]] == ["m1", "m2", "m3", "m5"]          # m4 is not reissued
    # an ADD's own id cannot be edited in the same transaction (it was not displayed)
    _server, state, review = _three_ways(
        client, count, BASE, [_add("Dana moved to York"), _delete("m5")], 4096, "ad",
    )
    assert [e["fact"] for e in state["entries"]][-1] == "Dana moved to York"
    assert review["not_applied"][0]["operation"] == 2


def test_a_refused_operation_refuses_later_growth_but_not_later_frees(client, count):
    small = "Noor kept the blue vase"
    big = "Noor finished the pottery course in June 2023, kept the blue vase, and plans a second course"
    budget = _total(BASE, count) + count(small) + 2
    ops = [
        _add(big),                                            # 1 does not fit
        _add(small),                                          # 2 would fit, refused: an earlier one did not
        _delete("m4"),                                        # 3 applies
        _update("m3", "Noor is a pharmacist"),                # 4 shortening: applies
        _update("m2", "Noor has 3 cats: Quill, Sorrel and the kitten Fig, adopted in June"),  # 5 refused
    ]
    server, state, review = _three_ways(client, count, BASE, ops, budget, "cascade")
    assert [i["index"] for i in server["not_applied"]] == [0, 1, 4]
    assert server["not_applied"][0]["tokens"] == count(big)
    assert server["not_applied"][2]["tokens"] == (
        count("Noor has 3 cats: Quill, Sorrel and the kitten Fig, adopted in June") - count(BASE[1]["fact"])
    )
    assert server["freed_tokens"] == count(BASE[3]["fact"]) + count(BASE[2]["fact"]) - count("Noor is a pharmacist")
    items = review["not_applied"]
    # the DELETE and the shortening written after it freed enough for it, too late: the answer
    # says so instead of "does not fit (needs X; Y free)" with X <= Y (2026-10-16 fix)
    assert items[0]["tokens_needed"] <= items[0]["tokens_free"]
    assert items[0]["reason"] == (
        "it did not fit the memory budget when it was applied; the room later operations of this "
        "transaction freed came after it (operations apply in order; "
        f"needs {items[0]['tokens_needed']} tokens; {items[0]['tokens_free']} free)"
    )
    assert items[1]["reason"].startswith("an earlier operation did not fit")
    assert [i["tokens_needed"] for i in items] == [i["tokens"] for i in server["not_applied"]]
    assert all(i["tokens_free"] == budget - state["total_tokens"] for i in items)
    answer = json.loads(writer_feedback_text(review))
    assert answer["memory_tokens"] == state["total_tokens"] and answer["budget_tokens"] == budget
    assert answer["tokens_free"] == budget - state["total_tokens"] and "mechanics" in answer


def test_an_inherited_memory_over_budget_only_shrinks(client, count):
    budget = _total(BASE, count) - 5                        # e.g. a smaller reference budget
    ops = [_add("Noor kept the blue vase"), _update("m1", "Noor does pottery"), _delete("m4"),
           _update("m2", "Noor has 2 cats, Quill and Sorrel, and wants a third")]
    eid = "over"
    memory_server._stores.pop(eid, None)
    client.post("/write", json={"episode_id": eid, "entries": [], "budget_tokens": budget})
    memory_server._stores[eid].entries = {e["id"]: dict(e) for e in BASE}          # inherited state
    memory_server._stores[eid]._next_id = 4
    server, staged = _server_write(client, eid, ops, ["m1", "m2", "m3", "m4"])
    state = _assert_store_invariants(client, eid, budget, count, _total(BASE, count))
    assert [i["index"] for i in server["not_applied"]] == [0, 3]
    assert state["total_tokens"] < _total(BASE, count)
    local, _n, _s = apply_ops_locally([dict(e) for e in BASE], staged, budget, 0, count_tokens=count)
    assert [(e["id"], e["fact"]) for e in state["entries"]] == [(e["id"], e["fact"]) for e in local]


def test_a_refused_add_consumes_no_id_and_an_exact_fit_applies(client, count):
    budget = _total(BASE, count) + count("Noor kept the blue vase")
    _server, state, _ = _three_ways(client, count, BASE, [
        _add("Noor finished the pottery course in June and kept the blue vase"),     # refused
    ], budget, "noid")
    assert [e["id"] for e in state["entries"]] == ["m1", "m2", "m3", "m4"]
    eid = "noid"
    server, _staged = _server_write(client, eid, [_add("Noor kept the blue vase")], ["m1", "m2", "m3", "m4"])
    assert server["results"] == [{"op": "add", "id": "m5"}] and server["total_tokens"] == budget
    server, _staged = _server_write(client, eid, [_add("Fig")], ["m1", "m2", "m3", "m4", "m5"])
    assert server["not_applied"][0]["tokens"] == count("Fig") and server["total_tokens"] == budget


# --------------------------------------------------------------------------------------------
# 3. the writer's store answer, follow-ups and the merged write
# --------------------------------------------------------------------------------------------


def _answer(feedback):
    return "\n<information>\n" + feedback + "</information>\n\n"


def _trainer_apply(merged, entries, addressable, budget, count, session=SESSION):
    """The trainer's apply of one (merged) writer transaction, as in prefix refresh/validation."""
    ops, _diag = parse_ops(merged, return_diagnostics=True)
    ops, _bad = drop_invalid_provenance_ops(ops, [session])
    ops = [attach_provenance(op, [session]) for op in ops]
    ops, _dropped = drop_invalid_target_ops(ops, addressable)
    return apply_ops_locally([dict(e) for e in entries], ops, budget, 0, count_tokens=count), ops


def test_follow_ups_merge_idempotently_into_the_state_the_writer_was_told(client, count):
    small, fig = "Noor kept the blue vase", "Fig hisses at Quill"
    big = "Noor finished the pottery course in June 2023 and kept the blue vase she glazed"
    m4 = count(BASE[3]["fact"])
    assert count(big) > m4 + 1
    budget = _total(BASE, count) + count(small) + count(big) - m4 + 1       # big fits once m4 is deleted
    ids = ["m1", "m2", "m3", "m4"]
    first = [_add(small), _add(big), _add(fig)]
    r1 = review_writer_transaction(json.dumps({"operations": first}), entries=BASE, sessions=[SESSION],
                                   budget_tokens=budget, count_tokens=count, addressable_ids=ids)
    assert r1["applied_ops"] == [_add(small)] and len(r1["not_applied"]) == 2
    second = [_add(small), _delete("m4"), _add(big), _add(fig)]              # re-send + make room + retry
    r2 = review_writer_transaction(json.dumps({"operations": second}), entries=BASE, sessions=[SESSION],
                                   budget_tokens=budget, count_tokens=count, carried_ops=r1["applied_ops"],
                                   addressable_ids=ids)
    assert [item["operation"] for item in r2["not_applied"]] == [4]          # small in effect, fig refused
    third = [_add(big), _update("m3", "Noor is a pharmacist"), _add(fig)]    # big in effect; shorten, then fig
    r3 = review_writer_transaction(json.dumps({"operations": third}), entries=BASE, sessions=[SESSION],
                                   budget_tokens=budget, count_tokens=count, carried_ops=r2["applied_ops"],
                                   addressable_ids=ids)
    assert r3["ok"]
    reply = (
        "<think>a</think>" + json.dumps({"operations": first}) + _answer(writer_feedback_text(r1))
        + json.dumps({"operations": second}) + _answer(writer_feedback_text(r2))
        + json.dumps({"operations": third})
    )
    merged = merged_writer_transaction(
        reply, entries=BASE, sessions=[SESSION], budget_tokens=budget, count_tokens=count,
        addressable_ids=ids, feedback_texts=[writer_feedback_text(r1), writer_feedback_text(r2)],
    )
    (local, _n, _stats), staged = _trainer_apply(merged, BASE, ids, budget, count)
    facts = [e["fact"] for e in local]
    assert facts.count(small) == facts.count(big) == facts.count(fig) == 1   # nothing applied twice
    assert "m4" not in [e["id"] for e in local]
    assert _total(local, count) == r3["memory_tokens"] <= budget
    _seed(client, "merge", BASE, budget)
    out = client.post("/write", json={"episode_id": "merge", "entries": staged}).json()
    assert out["ok"] and out["total_tokens"] == r3["memory_tokens"]
    assert [(e["id"], e["fact"]) for e in _dump(client, "merge")["entries"]] == [(e["id"], e["fact"]) for e in local]


def _random_text(rng):
    words = ("Noor Dana Fig Quill pottery vase 10K September Leeds bakery kitten café naïve 🙂 "
             "2023 ran adopted kept moved finished loves - , ; ' \"").split()
    text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 18)))
    return ("  " + text + " \n") if rng.random() < 0.2 else text


def _random_item(rng, ids, previous):
    if previous and rng.random() < 0.25:
        return dict(rng.choice(previous))                                       # a re-send
    span = f"s5:{rng.randint(1, 5)}"                                            # s5:5 is not a turn
    roll = rng.random()
    if roll < 0.04:
        return {"op": "add", "text": "missing spans"}                          # invalid item
    if roll < 0.55 or not ids:
        return _add(_random_text(rng), span)
    target = rng.choice(ids + ["m99"])
    return _update(target, _random_text(rng), span) if roll < 0.8 else _delete(target)


@pytest.mark.parametrize("seed", range(40))
def test_random_replies_agree_across_server_local_copy_and_store_answer(client, count, seed):
    """Differential check over random transactions with up to 3 store answers per reply."""
    rng = random.Random(seed)
    entries = [_entry(f"m{i}", _random_text(rng).strip() or "x") for i in range(1, rng.randint(1, 9))]
    entries = [e for e in entries if rng.random() < 0.85]
    budget = max(_total(entries, count), rng.randint(20, 220))
    ids = [e["id"] for e in entries]
    shown = [i for i in ids if rng.random() < 0.75]
    retries = rng.randint(0, 3)
    carried, reply, answers, previous = [], "", [], []
    review = None
    for attempt in range(retries + 1):
        items = [_random_item(rng, ids, previous) for _ in range(rng.randint(0, 7))]
        previous.extend(items)
        text = json.dumps({"operations": items})
        reply += ("<think>x</think>" if attempt == 0 else "") + text
        review = review_writer_transaction(text, entries=entries, sessions=[SESSION], budget_tokens=budget,
                                           count_tokens=count, carried_ops=carried, addressable_ids=shown)
        carried = review["applied_ops"]
        for item in review["not_applied"]:
            if "tokens_needed" in item:
                assert item["tokens_free"] == max(0, budget - review["memory_tokens"])
                if item["reason"].startswith("it does not fit"):      # never "needs X; Y free" with X <= Y
                    assert item["tokens_needed"] > item["tokens_free"]
        if review["ok"] or attempt == retries:
            break
        answers.append(writer_feedback_text(review))
        reply += _answer(answers[-1])
    merged = merged_writer_transaction(
        reply, entries=entries, sessions=[SESSION], budget_tokens=budget, count_tokens=count,
        addressable_ids=shown, feedback_texts=answers,
    ) if answers else reply.split("</think>", 1)[1]
    (local, _n, _stats), staged = _trainer_apply(merged, entries, shown, budget, count)
    assert _total(local, count) == review["memory_tokens"]
    told = apply_ops_locally([dict(e) for e in entries], [attach_provenance(dict(op), [SESSION]) for op in carried],
                             budget, 0, count_tokens=count)[0]
    assert [(e["id"], e["fact"]) for e in told] == [(e["id"], e["fact"]) for e in local]
    eid = f"rand{seed}"
    _seed(client, eid, entries, budget)
    if staged:
        assert client.post("/write", json={"episode_id": eid, "entries": staged}).json()["ok"]
    state = _assert_store_invariants(client, eid, budget, count, _total(entries, count))
    assert [(e["id"], e["fact"]) for e in state["entries"]] == [(e["id"], e["fact"]) for e in local]


# --------------------------------------------------------------------------------------------
# 4. search index, embedding cache, ids, isolation, concurrency
# --------------------------------------------------------------------------------------------


class _BagOfWordsEncoder:
    """Deterministic stand-in for the dense encoder (chunking path, like bge-small in production)."""

    supports_document_chunking = True
    max_positions = 0

    def __init__(self):
        self.encoded = []

    @staticmethod
    def vector(text):
        v = np.zeros(97)
        for word in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(word.encode()) % 97] += 1.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    def encode(self, texts):
        return np.stack([self.vector(t) for t in texts])

    def encode_documents(self, texts):
        self.encoded.extend(texts)
        return [[self.vector(t)] for t in texts]


def _search(client, eid, query, backend="bm25", topk=50):
    return client.post("/search", json={
        "episode_id": eid, "queries": [query], "topk": topk, "backend": backend, "return_scores": True,
    }).json()["result"][0]


def test_search_after_update_and_delete_returns_only_current_text(client, count, monkeypatch):
    encoder = _BagOfWordsEncoder()
    monkeypatch.setattr(memory_server, "_dense_encoder", encoder)
    for backend in ("bm25", "dense", "hybrid"):
        eid = f"search-{backend}"
        _seed(client, eid, BASE, 4096)
        _server_write(client, eid, [_update("m1", "Noor finished ceramics and kept the blue vase"),
                                    _delete("m4")], ["m1", "m2", "m3", "m4"])
        client.post("/commit", json={"episode_id": eid})
        current = {e["id"]: solver_view(e) for e in _dump(client, eid)["entries"]}
        for query in ("pottery course", "bakery Crumb Leeds", "blue vase ceramics", "Noor"):
            hits = _search(client, eid, query, backend)
            ids = [h["document"]["id"] for h in hits]
            assert len(ids) == len(set(ids)) and "m4" not in ids
            for hit in hits:
                doc = hit["document"]
                assert doc["text"] == current[doc["id"]] and "pottery course" not in doc["text"]
        if backend == "bm25":                                       # the old wording matches nothing
            assert all(h["document"]["id"] != "m1" for h in _search(client, eid, "pottery course taking"))
        if backend == "dense":                                      # m1's vector is its NEW text's
            q = encoder.encode(["blue vase ceramics"])[0]
            m1 = next(h for h in _search(client, eid, "blue vase ceramics", "dense") if h["document"]["id"] == "m1")
            assert m1["score"] == pytest.approx(float(q @ encoder.vector(current["m1"])))


def test_the_text_keyed_embedding_cache_cannot_cross_texts_or_stores(client, monkeypatch):
    encoder = _BagOfWordsEncoder()
    monkeypatch.setattr(memory_server, "_dense_encoder", encoder)
    a = [_entry("m1", "Noor loves pottery"), _entry("m2", "Dana runs a bakery")]
    b = [_entry("m1", "Dana runs a bakery"), _entry("m2", "Noor loves pottery")]    # same ids, swapped texts
    for eid, entries in (("cache-a", a), ("cache-b", b)):
        _seed(client, eid, entries, 4096)
        client.post("/commit", json={"episode_id": eid})
    q = encoder.encode(["pottery"])[0]
    for eid, entries in (("cache-a", a), ("cache-b", b)):
        for hit in _search(client, eid, "pottery", "dense"):
            text = solver_view(next(e for e in entries if e["id"] == hit["document"]["id"]))
            assert hit["document"]["text"] == text
            assert hit["score"] == pytest.approx(float(q @ encoder.vector(text)))
    # each distinct text was embedded once for both stores; every cached vector is its own text's
    assert sorted(encoder.encoded) == sorted({solver_view(e) for e in a})
    for text, chunks in memory_server._TEXT_EMBEDDING_CACHE.items():
        assert np.allclose(chunks[0], encoder.vector(text))


def test_ids_are_never_reused_within_a_store(client, count):
    eid = "ids"
    _seed(client, eid, [BASE[0], dict(BASE[2], id="m3")], 4096)              # restored with a gap (m2)
    out, _ = _server_write(client, eid, [_add("Noor kept the blue vase")], ["m1", "m3"])
    assert out["results"] == [{"op": "add", "id": "m4"}]                      # above the restored ids
    _server_write(client, eid, [_delete("m4")], ["m1", "m3", "m4"])
    out, _ = _server_write(client, eid, [_add("Fig hisses at Quill")], ["m1", "m3"])
    assert out["results"] == [{"op": "add", "id": "m5"}]                      # the deleted m4 is not reissued
    assert [e["id"] for e in _dump(client, eid)["entries"]] == ["m1", "m3", "m5"]


def test_stores_are_isolated_across_episodes_branches_and_validation_aliases(client, count):
    from quarl.trainer.ppo.memsp_ray_trainer import validation_stream_alias

    ns = "run.abc.streaming_val"
    eids = [f"{ns}::{sid}::s5" for sid in (
        "locomo_conv-26", validation_stream_alias("locomo_conv-26", "ref0.4"),
        validation_stream_alias("locomo_conv-26", "valtrain"),
    )] + ["run.abc::w7::a0::b0::r0::s5", "run.abc::w7::a0::b1::r1::s5"]
    budgets = [_total(BASE, count) + 10 * (i + 1) for i in range(len(eids))]
    for eid, budget in zip(eids, budgets):
        _seed(client, eid, BASE, budget)
    _server_write(client, eids[1], [_delete("m1"), _add("Noor kept the blue vase")], ["m1", "m2", "m3", "m4"])
    _server_write(client, eids[3], [_update("m2", "Noor has 3 cats")], ["m1", "m2", "m3", "m4"])
    client.post("/reset", json={"episode_id": eids[4]})
    states = {eid: _dump(client, eid) for eid in eids[:4]}
    assert [e["fact"] for e in states[eids[0]]["entries"]] == [e["fact"] for e in BASE]
    assert [e["fact"] for e in states[eids[2]]["entries"]] == [e["fact"] for e in BASE]
    assert [e["id"] for e in states[eids[1]]["entries"]] == ["m2", "m3", "m4", "m5"]
    assert states[eids[3]]["entries"][1]["fact"] == "Noor has 3 cats"
    assert [states[eid]["budget_tokens"] for eid in eids[:4]] == budgets[:4]
    assert client.post("/dump", json={"episode_id": eids[4]}).status_code == 404


def test_concurrent_writes_to_one_store_never_interleave(client, count):
    """memory_commit_workers=16 threads share one server: each /write is one atomic transaction."""
    eid = "concurrent"
    budget = _total(BASE, count) + 120
    _seed(client, eid, BASE, budget)
    results, errors = [], []

    def worker(worker_index):
        rng = random.Random(worker_index)
        for j in range(6):
            ops = [attach_provenance(op, [SESSION]) for op in (
                [_add(f"worker {worker_index} fact {j} " + _random_text(rng))]
                + ([_update(f"m{rng.randint(1, 4)}", _random_text(rng).strip() or "x")] if rng.random() < 0.5 else [])
                + ([_delete(f"m{rng.randint(1, 30)}")] if rng.random() < 0.3 else [])
            )]
            try:
                out = memory_server.write(memory_server.WriteRequest(episode_id=eid, entries=ops))
                results.append((out, ops))
            except Exception as exc:  # pragma: no cover - a failure is the finding
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert all(out["ok"] and out["total_tokens"] <= budget for out, _ops in results)
    changed = sorted(((out["revision"], out, ops) for out, ops in results if out["results"]), key=lambda r: r[0])
    revisions = [revision for revision, _out, _ops in changed]
    assert revisions == list(range(revisions[0], revisions[0] + len(revisions)))   # one per applied write
    # replaying the applied transactions serially, in revision order, reproduces every result and the end state
    state, next_id = [dict(e) for e in BASE], 4
    for _revision, out, ops in changed:
        kept, _dropped = drop_invalid_target_ops(ops, [e["id"] for e in state])
        state, next_id, stats = apply_ops_locally(state, kept, budget, next_id, count_tokens=count)
        assert [{"op": r["op"], "id": r["id"]} for r in stats["op_results"] if r["applied"]] == out["results"]
        assert _total(state, count) == out["total_tokens"]
    final = _dump(client, eid)
    assert final["total_tokens"] == _total(final["entries"], count) == _total(state, count)
    assert [(e["id"], e["fact"]) for e in final["entries"]] == [(e["id"], e["fact"]) for e in state]


# --------------------------------------------------------------------------------------------
# 5. views: writer memory, solver search results, history
# --------------------------------------------------------------------------------------------


def test_every_view_shows_only_the_current_text_and_its_recorded_date(client, count):
    from quarl.tool.memory_tool import MemorySearchTool

    eid = "views"
    _seed(client, eid, BASE, 4096)
    new_text = "Noor finished ceramics and kept the blue vase"
    for text in ("Noor finished pottery", new_text):                         # two updates: two history versions
        _server_write(client, eid, [_update("m1", text)], ["m1", "m2", "m3", "m4"])
    client.post("/commit", json={"episode_id": eid})
    entries = _dump(client, eid)["entries"]
    m1 = entries[0]
    assert [v["fact"] for v in m1["history"]] == [BASE[0]["fact"], "Noor finished pottery"]   # no cap
    shown = [render_memory(entries), solver_view(m1)]
    hits = _search(client, eid, "Noor pottery ceramics vase")
    shown += [h["document"]["text"] for h in hits]
    for text in shown:
        assert BASE[0]["fact"] not in text and "Noor finished pottery" not in text
        assert "SUPERSEDED" not in text and "history" not in text.lower()
    assert f"[m1] CURRENT: {new_text} [recorded: {NEW_TS}]" in render_memory(entries)
    m1_hit = next(h["document"] for h in hits if h["document"]["id"] == "m1")
    assert m1_hit["timestamps"] == [NEW_TS] and m1_hit["fact"] == new_text
    # the charge is the current text only, however many versions the entry had
    assert _dump(client, eid)["total_tokens"] == _total(BASE[1:], count) + count(new_text)

    # the solver's tool result
    tool = object.__new__(MemorySearchTool)
    tool.topk, tool.backend, tool.min_score, tool.dense_query_prefix = 8, "bm25", 0.0, ""
    tool.dense_weight, tool.max_search_calls, tool.max_queries_per_call = 0.5, 3, 1
    tool._dense_tokenizer, tool.max_query_tokens, tool._dense_tokenizer_lock = None, None, threading.Lock()
    tool.memory_service_url, tool.timeout, tool._instance_dict = "http://unused", 30.0, {}
    tool._post = lambda endpoint, payload: client.post(f"/{endpoint}", json=payload).json()
    asyncio.run(tool.create("r", episode_id=eid))
    response, _reward, _metrics = asyncio.run(tool.execute("r", {"query_list": ["Noor ceramics vase"]}))
    returned = json.loads(getattr(response, "text", response))["result"]
    m1_result = next(item for item in returned if item["id"] == "m1")
    assert m1_result == {"id": "m1", "fact": new_text, "recorded_at": [NEW_TS]}


# --------------------------------------------------------------------------------------------
# 6. trainer copies vs the store, end to end (rows -> rollout store answers -> commit / rebuild)
# --------------------------------------------------------------------------------------------


def _rollout_reply(env, policy, qwen):
    """The rollout's real store loop (QuarkSGLangRollout._writer_env_feedback) around a scripted writer."""
    from quarl.worker.rollout.sglang_rollout import QuarkSGLangRollout

    rollout = object.__new__(QuarkSGLangRollout)
    rollout.config = SimpleNamespace(response_length=100000)
    rollout.processing_class = qwen
    request = SimpleNamespace(writer_env=env, writer_env_log=[], input_ids=torch.zeros((1, 60)),
                              prompt_ids=torch.zeros((1, 50)))
    reply, feedback, attempt, sent = "", None, 0, []
    while True:
        content = json.dumps({"operations": policy(env, attempt, feedback, sent)})
        if attempt == 0:
            content = "<think>\nplan the write\n</think>\n\n" + content
        reply += content
        feedback, _remaining = rollout._writer_env_feedback(request, content, {"max_new_tokens": 100000})
        if feedback is None:
            return reply, request.writer_env_log, env
        reply += _answer(feedback)
        attempt += 1


def _greedy_policy(env, attempt, feedback, sent):
    """Write every turn; edit the shown memory; after an answer re-send, make room and shorten."""
    session = env["sessions"][0]
    sid, shown = session["session_id"], list(env.get("addressable_ids") or [])
    if attempt == 0:
        ops = [_add(f"{t['speaker']} said: {t['text']}", f"{sid}:{i}") for i, t in enumerate(session["turns"], 1)]
        if shown:
            ops.insert(0, _update(shown[0], f"{session['turns'][0]['text']} (updated in {sid})", f"{sid}:1"))
        if len(shown) > 2:
            ops.append(_delete(shown[-1]))
        sent.extend(ops)
        return ops
    answer = json.loads(feedback)
    refused = [sent[item["operation"] - 1] for item in answer["not_applied"] if "tokens_needed" in item]
    ops = [sent[0]]                                                    # a re-send: already in effect
    if len(shown) > 3 and attempt == 1:
        ops.append(_delete(shown[1]))
    ops += [dict(op, text=" ".join(op["text"].split()[:4])) for op in refused if op["op"] == "add"]
    sent[:] = ops
    return ops


def _told_bank(env, count):
    carried = [attach_provenance(dict(op), env["sessions"]) for op in env.get("carried_ops") or []]
    return apply_ops_locally([dict(e) for e in env["entries"]], carried, int(env["budget_tokens"]), 0,
                             count_tokens=count)[0]


def _conversation(n_sessions, n_turns=4):
    lines = [
        ("Noor", "I finally finished the pottery course last Friday and I kept the blue vase I glazed."),
        ("Dana", "That is wonderful, are you signing up for the advanced wheel class in the autumn?"),
        ("Noor", "Maybe; first I run the Larkspur 10K on 30 September with the Dawn Striders club."),
        ("Dana", "My bakery Crumb & Co. is sponsoring the water station at kilometre five, café naïve 🙂"),
    ][:n_turns]
    return [
        {"session_id": f"s{i}", "timestamp": f"{i}:00 pm on {i} June, 2023",
         "turns": [{"speaker": s, "text": f"{t} (session {i})"} for s, t in lines]}
        for i in range(1, n_sessions + 1)
    ]


def _objects(items):
    array = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        array[index] = item
    return array


class _ReplyTokenizer:
    """The real tokenizer for every count; batch_decode returns the scripted replies."""

    def __init__(self, qwen, replies=None):
        self.qwen, self.replies = qwen, replies

    def encode(self, text, add_special_tokens=False):
        return self.qwen.encode(text, add_special_tokens=add_special_tokens)

    def batch_decode(self, responses, skip_special_tokens=True):
        return list(self.replies) if self.replies is not None else list(responses)


def _trainer(qwen, sessions_by_stream, *, ratio, base, overrides=None):
    from omegaconf import OmegaConf

    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = _ReplyTokenizer(qwen)
    trainer.stream_sessions = sessions_by_stream
    trainer.prefix_budget_ratio, trainer.prefix_budget_base = ratio, base
    trainer.prefix_budget_cap, trainer.prefix_budget_per_session = 0, 0
    trainer._stream_budget_ratio_overrides = overrides or {}
    trainer.writer_working_set, trainer.writer_retrieval_topk, trainer._writer_dense_retriever = "full", 8, None
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": 60000}})
    trainer.writer_feedback_retries = 2
    trainer._dense_entry_tokenizer, trainer.dense_entry_max_tokens = None, None
    trainer.global_steps, trainer.run_namespace, trainer.memory_budget = 7, "audit", 512
    trainer.actor_rollout_wg = SimpleNamespace(world_size=1)
    return trainer


def test_training_commit_equals_the_store_the_writer_was_told_about(client, count, qwen):
    """Training rows -> rollout answers -> _commit_memories_stage2 on the real server, real tokenizer."""
    from verl import DataProto

    sessions = _conversation(3)
    trainer = _trainer(qwen, {"conv": sessions}, ratio=0.18, base=20)
    trainer._mem = lambda op, payload: client.post(f"/{op}", json=payload).json()
    pre = [_entry(f"m{i}", f"Noor said something memorable number {i} in session one", sessions[0]["timestamp"])
           for i in range(1, 5)]
    episode = {"sessions": sessions[2:], "start_session_index": 2, "stream_id": "conv",
               "window_id": "w", "episode_id": "ep"}
    rows = trainer._build_writer_action_rows(episode, 0, [pre, pre[:2]])
    budget = trainer._prefix_budget(3, "conv")
    assert _total(pre, count) <= budget
    replies, logs, envs = [], [], []
    for row in rows:
        env = json.loads(row["extra_info"]["writer_env"])
        assert env["budget_tokens"] == row["extra_info"]["budget_words"] == budget
        assert env["addressable_ids"] == row["extra_info"]["writer_addressable_ids"]
        reply, log, env = _rollout_reply(env, _greedy_policy, qwen)
        replies.append(reply), logs.append(log), envs.append(env)
    assert logs[0][0]["feedback_sent"] and logs[0][0]["not_applied"] > 0   # the scenario exercises refusals
    trainer.tokenizer = _ReplyTokenizer(qwen, replies)
    batch = DataProto.from_dict(
        tensors={"responses": torch.zeros((len(rows), 1), dtype=torch.long)},
        non_tensors={"extra_info": _objects([row["extra_info"] for row in rows]), "writer_env_log": _objects(logs)},
    )
    records = trainer._commit_memories_stage2(batch)
    for row, record, log, env in zip(rows, records, logs, envs):
        header = re.search(r"CURRENT BANK STATUS: (\d+) of (\d+) tokens", row["prompt"][1]["content"])
        pre_entries = json.loads(row["extra_info"]["mk_entries"])
        assert int(header.group(1)) == record["pre_memory_n_tokens"] == _total(pre_entries, count)
        assert int(header.group(2)) == record["budget"] == budget
        told = _told_bank(env, count)
        assert [(e["id"], e["fact"]) for e in record["entries"]] == [(e["id"], e["fact"]) for e in told]
        assert record["n_tokens"] == log[-1]["memory_tokens"] == _total(record["entries"], count) <= budget
        assert record["op_failures"].get("bad_target_id", 0) == 0


def test_prefix_and_validation_copies_equal_the_store_for_every_stream_and_alias(client, count, qwen):
    """_run_prefix_refresh_candidates (prefix refresh and validation): the local copy after every
    write is the memory the store told the writer about, per stream, for aliases with their own
    budget too; the final copy seeds the server (validation) with the same count.

    The last stream of the pass keeps a small memory (one turn per session), so an edit checked
    against another stream's ids (ledger 116: conv-26 checked against conv-49) is caught: the
    long streams delete and update ids the last stream does not have."""
    from quarl.trainer.ppo.memsp_ray_trainer import validation_stream_alias

    ref = validation_stream_alias("conv-a", "ref0.4")
    streams = {"conv-a": _conversation(4), ref: _conversation(4), "conv-b": _conversation(3, n_turns=1)}
    trainer = _trainer(qwen, streams, ratio=0.18, base=20, overrides={ref: 0.4})
    told_by_write = {}

    def generate(rows, *_args, **_kwargs):
        replies, logs = [], []
        for row in rows:
            env = json.loads(row["extra_info"]["writer_env"])
            reply, log, env = _rollout_reply(env, _greedy_policy, qwen)
            told_by_write[(row["extra_info"]["refresh_stream_id"], env["sessions"][0]["session_id"])] = (
                _told_bank(env, count), log,
            )
            replies.append(reply), logs.append(log)
        return SimpleNamespace(batch={"responses": replies}, non_tensor_batch={"writer_env_log": logs})

    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = generate
    snapshots, _totals, records, _stats = trainer._run_prefix_refresh_candidates(0.6, 1)[0]
    assert any(r["writer_feedback"] for r in records)
    assert any(r["apply_stats"]["freed_tokens"] for r in records)            # deletes/shortening exercised
    for record in records:
        sid, t = record["stream_id"], record["session_index"]
        told, log = told_by_write[(sid, record["session_id"])]
        copy = snapshots[sid][t]
        assert [(e["id"], e["fact"]) for e in copy] == [(e["id"], e["fact"]) for e in told], (sid, t)
        assert record["memory_tokens"] == log[-1]["memory_tokens"] == _total(copy, count)
        assert log[-1]["budget_tokens"] == trainer._prefix_budget(t + 1, sid)
        assert record["apply_stats"]["skipped_unknown_id"] == 0
    # the scenario has teeth: conv-a deleted ids the last stream of the pass never had
    deleted = {
        r["id"] for record in records if record["stream_id"] == "conv-a"
        for r in record["apply_stats"]["op_results"] if r["op"] == "delete" and r["applied"]
    }
    assert deleted - {e["id"] for entries in snapshots["conv-b"].values() for e in entries}
    for sid, sessions in streams.items():
        final = snapshots[sid][len(sessions) - 1]
        eid = f"audit.streaming_val::{sid}::s7"
        seeded = _seed(client, eid, final, trainer._prefix_budget(len(sessions), sid))
        assert seeded["total_tokens"] == _dump(client, eid)["total_tokens"] == _total(final, count)
    # the reference copy wrote under its own (larger) budget, so it never held less than the base stream
    assert trainer._prefix_budget(4, ref) > trainer._prefix_budget(4, "conv-a")


def test_training_and_rebuild_paths_build_the_same_memory_from_the_same_reply(client, count, qwen):
    """One reply, one pre-write memory: the server path (training) and the local path (prefix /
    validation) must store the same entries with the same count."""
    from verl import DataProto

    sessions = _conversation(2)
    trainer = _trainer(qwen, {"conv": sessions}, ratio=0.18, base=20)
    trainer._mem = lambda op, payload: client.post(f"/{op}", json=payload).json()
    pre = [_entry("m1", "Noor said: placeholder memory for the first session", sessions[0]["timestamp"]),
           _entry("m2", "Dana runs a bakery called Crumb & Co.", sessions[0]["timestamp"]),
           _entry("m3", "Noor is training for a 10K", sessions[0]["timestamp"]),
           _entry("m4", "Noor glazed a blue vase", sessions[0]["timestamp"])]
    episode = {"sessions": sessions[1:], "start_session_index": 1, "stream_id": "conv",
               "window_id": "w", "episode_id": "ep"}
    row = trainer._build_writer_action_rows(episode, 0, [pre])[0]
    reply, log, env = _rollout_reply(json.loads(row["extra_info"]["writer_env"]), _greedy_policy, qwen)
    trainer.tokenizer = _ReplyTokenizer(qwen, [reply])
    batch = DataProto.from_dict(
        tensors={"responses": torch.zeros((1, 1), dtype=torch.long)},
        non_tensors={"extra_info": _objects([row["extra_info"]]), "writer_env_log": _objects([log])},
    )
    record = trainer._commit_memories_stage2(batch)[0]
    assert any(event.get("feedback_sent") for event in log)
    trainer.tokenizer = _ReplyTokenizer(qwen)
    rebuilt = trainer._writer_transaction_text(
        reply, pre, [sessions[1]], row["extra_info"]["budget_words"], feedback_used=True,
        addressable_ids=row["extra_info"]["writer_addressable_ids"],
        feedback_texts=[event["feedback_text"] for event in log if event.get("feedback_sent")],
    )
    (local, _n, _stats), _ops = _trainer_apply(
        rebuilt, pre, row["extra_info"]["writer_addressable_ids"], row["extra_info"]["budget_words"],
        count, session=sessions[1],
    )
    assert [(e["id"], e["fact"]) for e in record["entries"]] == [(e["id"], e["fact"]) for e in local]
    assert record["n_tokens"] == _total(local, count) == log[-1]["memory_tokens"]


def test_writer_task_prompt_room_never_goes_negative_for_an_inherited_memory_over_budget():
    prompt = writer_task_prompt(budget=100, bank_tokens=130, bank_entries=3, shown_entries=3,
                                memory="(m)", sessions="(s)")
    assert "130 of 100 tokens already used (130% full); room for this write: 0 tokens" in prompt


def test_training_dump_keeps_the_store_answers_and_the_addressable_ids(tmp_path):
    """multisession_trajectories must be replayable exactly (2026-10-16 audit): without the
    rollout's answer log a replay split replies at writer-written <information> blocks (41 of
    911 in the ms22 dumps), and without the shown ids the action space of a large memory was
    unknown."""
    from omegaconf import OmegaConf
    from verl import DataProto

    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"trainer": {"default_local_dir": str(tmp_path / "ckpt")}})
    trainer.global_steps, trainer.run_namespace = 3, "audit"
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda ids, skip_special_tokens=True: ["reply"])
    log = [{"ok": False, "feedback_sent": True, "feedback_text": "{}", "memory_tokens": 5, "budget_tokens": 9}]
    extra = {"writer_session_id": "s2", "writer_absolute_session_index": 1, "mk_entries": "[]",
             "writer_addressable_ids": ["m1", "m3"]}
    batch = DataProto.from_dict(
        tensors={"responses": torch.zeros((1, 1), dtype=torch.long),
                 "token_level_scores": torch.zeros((1, 1))},
        non_tensors={"extra_info": _objects([extra])},
    )
    episode = {"episode_id": "ep", "stream_id": "conv", "start_session_index": 1, "end_session_index": 1}
    MemSPRayTrainer._dump_multisession_writer_step(
        trainer, episode, [batch], [[{"entries": [], "writer_feedback_log": log}]], [],
    )
    row = json.loads((tmp_path / "multisession_trajectories" / "step_0003.jsonl").read_text())
    assert row["writer_feedback_log"] == log
    assert row["writer_addressable_ids"] == ["m1", "m3"]


# --------------------------------------------------------------------------------------------
# 7. one budget and one token counter for training and the offline tools (2026-10-16)
# --------------------------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parents[1]


def _load_example(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_audit_{name}", _ROOT / "examples" / "memsp" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _turn_adds(session):
    """A writer that stores every turn verbatim (more than the budget holds)."""
    return "<think>\nstore every turn\n</think>\n\n" + json.dumps({"operations": [
        _add(f"{t['speaker']} said: {t['text']}", f"{session['session_id']}:{i}")
        for i, t in enumerate(session["turns"], 1)
    ]})


def test_recipe_budget_and_actor_tokenizer_defaults_are_the_launchers(monkeypatch):
    from quarl.memsp.memory_budget import (
        QWEN3_8B_REVISION, RECIPE_BUDGET_BASE, RECIPE_BUDGET_RATIO, default_actor_tokenizer_path,
    )

    recipe = (_ROOT / "examples/memsp/recipe_multisession.env").read_text(encoding="utf-8")
    assert f"PREFIX_BUDGET_BASE=${{PREFIX_BUDGET_BASE:-{RECIPE_BUDGET_BASE}}}" in recipe
    assert f"PREFIX_BUDGET_RATIO=${{PREFIX_BUDGET_RATIO:-{RECIPE_BUDGET_RATIO}}}" in recipe
    launcher = (_ROOT / "scripts/launch_real_training.sh").read_text(encoding="utf-8")
    assert f"QWEN_REVISION=${{QWEN_REVISION:-{QWEN3_8B_REVISION}}}" in launcher
    assert "ACTOR_PATH=${ACTOR_PATH:-$SSP_HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$QWEN_REVISION}" in launcher
    for name in ("ACTOR_PATH", "QWEN_REVISION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSP_HF_HOME", "/hf")
    assert default_actor_tokenizer_path() == f"/hf/hub/models--Qwen--Qwen3-8B/snapshots/{QWEN3_8B_REVISION}"
    monkeypatch.setenv("ACTOR_PATH", "/ckpt/actor")
    assert default_actor_tokenizer_path() == "/ckpt/actor"


def test_the_trainer_and_the_offline_tools_share_one_budget(qwen, count):
    from quarl.memsp.memory_budget import memory_budget_tokens
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    sessions = _conversation(5)
    trainer = SimpleNamespace(
        tokenizer=qwen, prefix_budget_ratio=0.18, prefix_budget_base=150, prefix_budget_cap=0,
        prefix_budget_per_session=0, stream_sessions={"c": sessions}, _stream_budget_ratio_overrides={},
    )
    for n in range(1, 6):
        expected = 150 + math.ceil(0.18 * count(render_sessions(sessions[:n])))
        assert MemSPRayTrainer._prefix_budget(trainer, n, "c") == expected
        assert memory_budget_tokens(sessions, n, ratio=0.18, base=150, count_tokens=count) == expected
    trainer.prefix_budget_per_session = 7                       # legacy schedule: unknown stream or ratio 0
    assert MemSPRayTrainer._prefix_budget(trainer, 3, "unknown") == 171
    assert memory_budget_tokens(None, 3, ratio=0.0, base=150, per_session=7) == 171
    assert memory_budget_tokens(sessions, 5, ratio=0.18, base=150, count_tokens=count, cap=160) == 160
    with pytest.raises(ValueError, match="token counter"):
        memory_budget_tokens(sessions, 2, ratio=0.18, base=150)


def test_apply_ops_locally_has_no_word_count_default():
    with pytest.raises(ValueError, match="count_tokens"):
        apply_ops_locally([], [attach_provenance(_add("Noor kept the blue vase"), [SESSION])], 100, 0)


def test_zero_shot_eval_writes_under_the_trainer_budget_of_every_session(client, count, qwen, monkeypatch):
    from quarl.memsp.memory_budget import memory_budget_tokens

    module = _load_example("eval_zero_shot")
    monkeypatch.setattr(module, "memory_call", lambda _url, endpoint, payload, timeout=60: client.post(
        f"/{endpoint}", json=payload).json())
    sessions = _conversation(3)
    replies = [_turn_adds(session) for session in sessions]
    prompts = []
    runner = object.__new__(module.Runner)
    runner.tokenizer, runner.memory_url, runner.writer_dense_retriever = qwen, "http://unused", None
    runner.writer_temperature, runner.writer_max_tokens = 0.0, 100
    runner.chat_messages = lambda messages, temperature=0.0, max_tokens=0: (
        prompts.append(messages[-1]["content"]), replies.pop(0))[1]

    audit = runner.write_memory(sessions, "zero-shot", 20, 0.18, 0)

    budgets = [memory_budget_tokens(sessions, t, ratio=0.18, base=20, count_tokens=count) for t in (1, 2, 3)]
    shown = [int(re.search(r"\d+ of (\d+) tokens (?:already )?used", p).group(1)) for p in prompts]
    assert shown == budgets                                       # grows per session, like training
    state = _dump(client, "zero-shot")
    assert audit["budget_tokens"] == state["budget_tokens"] == budgets[-1] and state["committed"]
    assert state["total_tokens"] == audit["final_memory_tokens"] == _total(state["entries"], count)
    assert state["total_tokens"] <= budgets[-1] and audit["operations_over_budget"] > 0   # it binds


def test_prefix_cache_builder_holds_every_write_to_the_trainer_budget(count, qwen):
    from quarl.memsp.memory_budget import memory_budget_tokens

    module = _load_example("build_prefix_cache")
    sessions = _conversation(3)
    replies = [_turn_adds(session) for session in sessions]
    chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=replies.pop(0)))])))

    snapshots, stats, session_stats = module.roll_stream(
        SimpleNamespace(chat=chat), "model", "conv", sessions, (20, 0, 0), 100, qwen, budget_ratio=0.18,
    )
    for t in range(3):
        budget = memory_budget_tokens(sessions, t + 1, ratio=0.18, base=20, count_tokens=count)
        assert session_stats[t]["budget_tokens"] == budget and "capacity_tokens" not in session_stats[t]
        assert session_stats[t]["intake_tokens"] == count(render_sessions(sessions[: t + 1]))
        assert session_stats[t]["memory_tokens"] == _total(snapshots[t], count) <= budget
    assert stats["skipped_budget"] > 0


def test_no_offline_tool_counts_memory_with_words_or_another_tokenizer():
    for name in ("eval_zero_shot", "build_prefix_cache", "build_stage2_dataset", "diagnose_writer_outputs"):
        source = (_ROOT / "examples" / "memsp" / f"{name}.py").read_text(encoding="utf-8")
        assert "Qwen2.5" not in source and "default=default_actor_tokenizer_path()" in source, name
        assert "charged_text(e).split()" not in source and "charged_text(entry).split()" not in source, name
        assert "max(budget_base" not in source and "max(base, round(" not in source, name
    for name in ("eval_zero_shot", "build_prefix_cache", "build_stage2_dataset"):
        assert "memory_budget_tokens(" in (_ROOT / "examples" / "memsp" / f"{name}.py").read_text(encoding="utf-8")
    diagnose = (_ROOT / "examples/memsp/diagnose_writer_outputs.py").read_text(encoding="utf-8")
    assert "count_tokens=count_tokens" in diagnose


def test_offline_writer_tools_read_the_transaction_after_the_reasoning():
    """Thinking is always on: build_prefix_cache and diagnose_writer_outputs parsed the raw reply,
    so every reply with a <think> block was unreadable and applied nothing (2026-10-16)."""
    for name in ("build_prefix_cache", "diagnose_writer_outputs"):
        source = (_ROOT / "examples" / "memsp" / f"{name}.py").read_text(encoding="utf-8")
        assert "parse_ops(strip_leading_think(" in source, name
