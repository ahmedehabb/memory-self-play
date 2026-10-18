"""Writer room credit: counterfactual replay of the memory budget (2026-10-15).

A write that frees room (applied DELETE, shortening UPDATE) is credited with
the measured question_delta terms of the later ops of its branch that the
freed tokens enabled: the later writes are replayed with the store's own
rules (in order; after the first ADD / lengthening UPDATE that does not fit,
no later one in that transaction applies; a DELETE and a non-lengthening
UPDATE always apply) against the token state "as if this write had freed
nothing". Ops the store applied in reality that the replay refuses were
enabled by the freeing write.
"""
import json

import pytest

from quarl.memsp.multisession import (
    op_frees_room,
    room_counterfactual,
    writer_action_question_delta_rewards,
    writer_credit_metrics,
    writer_reply_op_trace,
    writer_room_attribution,
    writer_room_credit_metrics,
)
from quarl.memsp.stage2_prompts import apply_ops_locally, attach_provenance, parse_ops
from quarl.memsp.writer_env import merged_writer_transaction, review_writer_transaction, writer_feedback_text


# ---- hand-built traces (the replay only reads these fields) ----

def _op(kind, status="applied", id=None, tokens=None, target=None, spans=(), attempt=0, cause=None, dup_of=None):
    op = {"attempt": attempt, "kind": kind, "status": status, "cause": cause, "id": id, "spans": list(spans)}
    if tokens is not None:
        op["tokens"] = tokens
    if target is not None:
        op["target_tokens"] = target
    if dup_of is not None:
        op["dup_of"] = dup_of
    if status == "not_applied" and cause is None:
        op["cause"] = "budget"
    return op


def _trace(budget, pre_total, *ops):
    return {"budget": budget, "pre_total": pre_total, "ops": list(ops)}


def _frees(traces, w):
    return {(w, i) for i, op in enumerate(traces[w]["ops"]) if op_frees_room(op) > 0}


def test_freed_tokens_of_a_delete_and_a_shortening_update():
    assert op_frees_room(_op("delete", id="m1", target=10)) == 10
    assert op_frees_room(_op("update", id="m1", tokens=12, target=20)) == 8
    assert op_frees_room(_op("update", id="m1", tokens=25, target=20)) == 0
    assert op_frees_room(_op("add", id="m2", tokens=5)) == 0
    assert op_frees_room(_op("delete", status="not_applied", cause="unknown_id", id="m1")) == 0


def test_enabled_ops_follow_the_store_s_in_order_rule():
    # write 0 deletes a 10-token entry; write 1 (budget 102) adds 8 then 2 tokens.
    # Without the delete the 8-token ADD does not fit (100 + 8 > 102), and the
    # 2-token ADD after it is refused too although it alone would fit
    # ("an earlier operation did not fit"): both were enabled by write 0.
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(102, 90, _op("add", id="m2", tokens=8), _op("add", id="m3", tokens=2)),
    ]
    result = room_counterfactual(traces, _frees(traces, 0))
    assert result["enabled"] == [(1, 0), (1, 1)]
    assert result["displaced"] == [] and result["complete"]


def test_room_that_was_not_needed_enables_nothing():
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(200, 90, _op("add", id="m2", tokens=8), _op("add", id="m3", tokens=2)),
    ]
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == []


def test_a_shortening_update_frees_its_difference():
    # 20 -> 12 tokens frees 8; the later 8-token ADD needs exactly those 8
    traces = [
        _trace(100, 100, _op("update", id="m1", tokens=12, target=20)),
        _trace(100, 92, _op("add", id="m2", tokens=8)),
    ]
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == [(1, 0)]
    # 7 tokens of slack less would not matter if the ADD needed only 0 of the freed tokens
    traces[1] = _trace(108, 92, _op("add", id="m2", tokens=8))
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == []


def test_the_freeing_write_s_own_later_ops_are_its_own_credit():
    # write 0: delete (10) then add (10) that only fits thanks to the delete
    traces = [_trace(100, 100, _op("delete", id="m1", target=10), _op("add", id="m2", tokens=10))]
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == [(0, 1)]
    rows = writer_room_attribution(traces, [{0: 1.0}], [{"s0:1"}])
    assert rows[0]["own_enabled_ops"] == 1 and rows[0]["enabled_ops"] == 0
    assert rows[0]["room_credit"] == 0.0


def test_ops_on_an_entry_that_exists_only_thanks_to_the_room_are_enabled_too():
    # write 1 adds m9 with the freed room; write 2 shortens m9 (always applies in
    # reality) and deletes it: in the counterfactual m9 never existed
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(100, 90, _op("add", id="m9", tokens=10)),
        _trace(100, 100, _op("update", id="m9", tokens=6, target=10), _op("delete", id="m9", target=6)),
    ]
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == [(1, 0), (2, 0), (2, 1)]


def test_displaced_ops_are_counted_and_never_valued():
    # 5 tokens freed; the enabled ADD takes 10, so the counterfactual keeps 5
    # more tokens free and later fits an ADD that reality refused
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=5)),
        _trace(105, 95, _op("add", id="m2", tokens=10)),
        _trace(105, 105, _op("add", status="not_applied", tokens=5)),
    ]
    result = room_counterfactual(traces, _frees(traces, 0))
    assert result["enabled"] == [(1, 0)] and result["displaced"] == [(2, 0)]
    rows = writer_room_attribution(traces, [{}, {0: 1.0}, {}], [{"s1:1"}])
    assert rows[0]["displaced_ops"] == 1


def test_retry_resets_budget_full_and_a_repeat_can_recover_the_op():
    # write 1, attempt 0: ADD a (12) applied in reality; the counterfactual
    # refuses it. Attempt 1 (after the store's answer): DELETE z (12) and the
    # repeat of ADD a (in effect in reality), then a new 1-token ADD b. In the
    # counterfactual the delete makes room, the repeat applies a (recovered,
    # not enabled), and budget_full was reset for the follow-up.
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(102, 90,
               _op("add", id="m5", tokens=12, attempt=0),
               _op("delete", id="m4", target=12, attempt=1),
               _op("add", status="in_effect", id="m5", tokens=12, attempt=1, dup_of=0),
               _op("add", id="m6", tokens=1, attempt=1)),
    ]
    result = room_counterfactual(traces, _frees(traces, 0))
    assert result["enabled"] == []
    # without the follow-up's delete the repeat does not fit either: a stays enabled,
    # and the new ADD after the refused repeat is refused too (budget_full in attempt 1)
    traces[1]["ops"][1] = _op("add", id="m7", tokens=0, attempt=1)
    result = room_counterfactual(traces, _frees(traces, 0))
    assert (1, 0) in result["enabled"] and (1, 3) in result["enabled"]


def test_each_freeing_write_gets_its_own_counterfactual():
    # two writes free 5 each and a later 10-token ADD needs both: each is a
    # but-for cause, so each is credited
    both = [
        _trace(100, 100, _op("delete", id="m1", target=5)),
        _trace(100, 95, _op("delete", id="m2", target=5)),
        _trace(100, 90, _op("add", id="m3", tokens=10, spans=["s2:1"])),
    ]
    rows = writer_room_attribution(both, [{}, {}, {0: 1.0}], [{"s2:1"}])
    assert [r["enabled_ops"] for r in rows] == [1, 1, 0]
    assert [r["room_credit"] for r in rows] == [1.0, 1.0, 0.0]
    # two writes free 10 each and the ADD needs 10: either alone was enough,
    # so neither individual counterfactual finds it; the joint one does
    either = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(100, 90, _op("delete", id="m2", target=10)),
        _trace(100, 80, _op("add", id="m3", tokens=10, spans=["s2:1"])),
    ]
    rows = writer_room_attribution(either, [{}, {}, {0: 1.0}], [{"s2:1"}])
    assert [r["room_credit"] for r in rows] == [0.0, 0.0, 0.0]
    assert rows[0]["joint_only_ops"] == 1


def test_room_credit_takes_the_enabled_op_s_citation_precision_share_of_measured_terms():
    # write 1 applies two ADDs citing q0's evidence; only the second (9 tokens)
    # needed the room: without it the memory is at 99 + 1, then 100 + 9 > 100
    traces = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(100, 89, _op("add", id="m2", tokens=1, spans=["s1:1"]),
               _op("add", id="m3", tokens=9, spans=["s1:1", "s1:2"])),
    ]
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == [(1, 1)]
    terms = [{}, {0: 0.8, 1: 0.5, 2: 0.3, 3: 0.0}]
    evidence = [{"s1:1"}, {"s1:2"}, {"s1:9"}, {"s1:2"}]
    rows = writer_room_attribution(traces, terms, evidence)
    # the enabled op cites 2 turns: claim 1/2 on q0 and on q1 (and q3, whose term is 0).
    # q0 is also claimed whole by m2: claims sum to 1.5 -> the enabled op gets 1/3 of it;
    # q1 is claimed only by it (sum 0.5 < 1, not scaled up) -> half; q2 not cited; q3 measured 0
    assert rows[0]["room_credit"] == pytest.approx(0.8 / 3 + 0.5 / 2)
    assert rows[0]["room_questions"] == 2
    assert rows[0]["frees_room"] and rows[0]["freed_tokens"] == 10 and rows[0]["enabled_ops"] == 1


def test_citing_more_turns_cannot_grow_the_room_credit():
    # ten questions, one per turn of session 1, each with measured term 0.5;
    # the enabled ADD either cites the one turn it stores or many turns
    terms = [{}, {k: 0.5 for k in range(10)}]
    evidence = [{f"s1:{k}"} for k in range(10)]

    def room(spans):
        traces = [
            _trace(100, 100, _op("delete", id="m1", target=10)),
            _trace(100, 90, _op("add", id="m2", tokens=10, spans=spans)),
        ]
        return writer_room_attribution(traces, terms, evidence)[0]["room_credit"]

    precise = room(["s1:0"])
    assert precise == pytest.approx(0.5)
    assert room([f"s1:{k}" for k in range(10)]) == pytest.approx(precise)           # every examined turn
    assert room(["s1:0"] + [f"s1:{k}" for k in range(20, 30)]) < precise            # padding with unexamined turns
    assert room([f"s1:{k}" for k in range(27)]) < precise


def test_a_missing_trace_gives_the_branch_no_room_credit():
    traces = [_trace(100, 100, _op("delete", id="m1", target=10)), None]
    rows = writer_room_attribution(traces, [{}, {0: 1.0}], [{"s1:1"}])
    assert [r["room_credit"] for r in rows] == [0.0, 0.0]
    assert rows[0]["trace_ok"] and not rows[1]["trace_ok"]


# ---- the credit itself ----

def _q(first, hi, span):
    return {
        "qtype": "single_hop", "first_evidence_session_index": first,
        "last_evidence_session_index": first, "evaluation_session_index": hi,
        "terminal_session_index": hi, "evidence_ids": [span],
    }


def _credit(records, touches, exam, questions, gamma=0.0, room=True):
    return writer_action_question_delta_rewards(
        questions=questions, exam_scores_by_branch=exam, probe_values={},
        touches=touches, action_session_indices=list(range(len(touches))),
        records_by_action=records, size_penalty_coefficient=0.0, invalid_penalty=-1.0,
        transaction_rejected_penalty=-1.0, return_gamma=gamma, room_credit=room,
    )


def _room_episode():
    """Branch 0 deletes at write 0 and stores q0's fact at write 1 with that room;
    branch 1 frees nothing and its write 1 ADD is refused for room."""
    questions = [_q(1, 2, "s1:1"), _q(2, 2, "s2:1")]
    traces_0 = [
        _trace(100, 100, _op("delete", id="m1", target=10)),
        _trace(100, 90, _op("add", id="m2", tokens=10, spans=["s1:1"])),
        _trace(110, 100, _op("add", id="m3", tokens=5, spans=["s2:1"])),
    ]
    traces_1 = [
        _trace(100, 100, _op("add", status="not_applied", tokens=4, spans=["s0:2"])),
        _trace(100, 100, _op("add", status="not_applied", tokens=10, spans=["s1:1"])),
        _trace(110, 100, _op("add", id="m3", tokens=5, spans=["s2:1"])),
    ]
    records = [
        [{"entries": [], "op_trace": traces_0[a]}, {"entries": [], "op_trace": traces_1[a]}]
        for a in range(3)
    ]
    touches = [[set(), set()], [{0}, {0}], [{1}, {1}]]
    exam = [[1.0, 1.0], [0.0, 1.0]]
    return questions, records, touches, exam


def test_the_freeing_write_gets_the_measured_value_of_what_its_room_stored():
    questions, records, touches, exam = _room_episode()
    base = _credit(records, touches, exam, questions, room=False)
    rewards, trainable, comps = _credit(records, touches, exam, questions)
    # without the room credit write 0 touches no question: untrainable, 0
    assert base[0][0] == [0.0, 0.0] and base[1][0] == [False, False]
    # with it, branch 0's delete is credited with q0's measured term (weight 1/2, exam 1.0)
    assert rewards[0] == [pytest.approx(0.5), 0.0] and trainable[0] == [True, True]
    assert comps[0][0]["question_delta_room_credit"] == pytest.approx(0.5)
    assert comps[0][0]["room_enabled_ops"] == 1 and comps[0][0]["room_frees"]
    assert comps[0][1]["question_delta_room_credit"] == 0.0 and not comps[0][1]["room_frees"]
    # every later write keeps exactly its own credit
    assert rewards[1:] == base[0][1:]


def test_room_credit_is_undiscounted_and_kept_out_of_the_return():
    questions, records, touches, exam = _room_episode()
    rewards, _, comps = _credit(records, touches, exam, questions, gamma=0.5)
    c = comps[0][0]
    # branch 0: own 0; future = 0.5 * (0.5 + 0.5 * 0.5); room 0.5 whole
    assert c["question_delta_own_credit"] == 0.0
    assert c["question_delta_future_return"] == pytest.approx(0.5 * (0.5 + 0.25))
    assert c["question_delta_room_credit"] == pytest.approx(0.5)
    assert c["question_delta_content_reward"] == pytest.approx(0.375 + 0.5)
    # the room credit of write 0 does not leak into anything else
    no_room = _credit(records, touches, exam, questions, gamma=0.5, room=False)
    assert rewards[1:] == no_room[0][1:]


def test_a_freeing_write_that_enabled_nothing_keeps_today_s_credit():
    questions, records, touches, exam = _room_episode()
    # give writes 1 and 2 room to spare: the delete enabled nothing
    records[1][0]["op_trace"] = _trace(200, 90, _op("add", id="m2", tokens=10, spans=["s1:1"]))
    records[2][0]["op_trace"] = _trace(200, 100, _op("add", id="m3", tokens=5, spans=["s2:1"]))
    # and a question about session 0 so write 0 is measured on its own (the delete lost it)
    questions = questions + [_q(0, 2, "s0:1")]
    touches = [[{2}, {2}]] + touches[1:]
    exam = [row + [s] for row, s in zip(exam, (0.0, 1.0))]
    on = _credit(records, touches, exam, questions, gamma=0.5)
    off = _credit(records, touches, exam, questions, gamma=0.5, room=False)
    assert on[0] == off[0]
    assert on[2][0][0]["room_frees"] and on[2][0][0]["question_delta_room_credit"] == 0.0
    assert on[0][0][0] < on[0][0][1]  # the needless delete stays below its sibling


def test_room_metrics_compare_the_freeing_writes_centred_credit_without_and_with_it():
    questions, records, touches, exam = _room_episode()
    # a later measured loss for branch 0 at write 0 (an edited seed fact) keeps write 0 trainable
    rewards, trainable, comps = _credit(records, touches, exam, questions)
    m = writer_room_credit_metrics(trainable, comps)
    assert m["memsp/writer_credit/room_freeing_writes"] == 1.0
    assert m["memsp/writer_credit/room_enabled_ops"] == 1.0
    assert m["memsp/writer_credit/room_credited_writes"] == 1.0
    # position 0: contents [0.5, 0] (without room [0, 0]) -> centred 0 before, +0.25 after
    assert m["memsp/writer_credit/room_freeing_credit_before_mean"] == pytest.approx(0.0)
    assert m["memsp/writer_credit/room_freeing_credit_after_mean"] == pytest.approx(0.25)
    assert m["memsp/writer_credit/room_freeing_sign_flips_up"] == 1.0
    assert 0.0 < m["memsp/writer_credit/room_credit_abs_share"] < 1.0
    # writer_credit_metrics carries them; nothing when the room credit is off
    assert "memsp/writer_credit/room_freeing_writes" in writer_credit_metrics(rewards, trainable, comps)
    off = _credit(records, touches, exam, questions, room=False)
    assert writer_room_credit_metrics(off[1], off[2]) == {}


def test_drift_metrics_report_cited_turns_per_written_entry_and_touched_questions():
    from quarl.memsp.multisession import written_entry_citation_metrics

    kept = {"id": "m1", "fact": "Ana works as a nurse", "source_span_ids": ["s0:1"]}
    records = [
        [{"entries": [kept, {"id": "m2", "fact": "Ana adopted Miso", "source_span_ids": ["s1:1"]}]}],
        [{"entries": [kept, {"id": "m2", "fact": "Ana adopted a cat, Miso",
                             "source_span_ids": ["s1:1", "s2:1", "s2:2", "s2:3"]}]}],
    ]
    m = written_entry_citation_metrics(records, [kept])
    # written: m2 at write 0 (1 turn), m2 rewritten at write 1 (4 turns); m1 untouched
    assert m["memsp/writer_data/written_entries"] == 2.0
    assert m["memsp/writer_data/cited_turns_per_written_entry"] == pytest.approx(2.5)
    assert m["memsp/writer_data/written_entries_citing_3plus_share"] == pytest.approx(0.5)
    questions, records, touches, exam = _room_episode()
    rewards, trainable, comps = _credit(records, touches, exam, questions, room=False)
    credit_metrics = writer_credit_metrics(rewards, trainable, comps)
    # trainable writes: positions 1 and 2, one storage question each
    assert credit_metrics["memsp/writer_credit/touched_questions_per_write"] == pytest.approx(1.0)
    assert credit_metrics["memsp/writer_credit/retention_questions_per_write"] == 0.0


# ---- the op trace is the store's own decisions ----

SESSION = {"session_id": "s4", "timestamp": "10:00 am on 3 May, 2021",
           "turns": [{"speaker": "Ana", "text": "I adopted a cat named Miso yesterday."},
                     {"speaker": "Ben", "text": "Congrats! I started rowing classes."}]}
ENTRIES = [{"id": "m1", "fact": "Ana works as a nurse", "source_span_ids": ["s1:1"],
            "source_sessions": [{"session_id": "s1", "timestamp": "9:00 am on 1 April, 2021"}],
            "history": []}]
ADD_CAT = {"op": "add", "text": "Ana adopted a cat named Miso", "source_span_ids": ["s4:1"]}   # 6 tokens
ADD_ROWING = {"op": "add", "text": "Ben started rowing classes", "source_span_ids": ["s4:2"]}  # 4 tokens


def _count(text):
    return len(str(text).split())


def _ops(*ops):
    return json.dumps({"operations": list(ops)})


def _store_apply(reply, budget):
    """What the trainer applies: the merged transaction, parsed and applied in order."""
    merged = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=budget,
                                       count_tokens=_count)
    ops = [attach_provenance(op, [SESSION]) for op in parse_ops(merged)]
    bank, _next, stats = apply_ops_locally([dict(e) for e in ENTRIES], ops, budget, 0, count_tokens=_count)
    return bank


def test_trace_restates_the_store_s_in_order_decisions():
    # budget 11: the nurse entry (5) + the cat (6) fill it; rowing does not fit;
    # the delete applies; the ADD after it is refused (an earlier op did not fit)
    reply = "<think>x</think>" + _ops(
        ADD_CAT, ADD_ROWING, {"op": "delete", "id": "m1"},
        {"op": "add", "text": "Ben rows", "source_span_ids": ["s4:2"]},
    )
    trace = writer_reply_op_trace(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=11, count_tokens=_count)
    assert [(op["kind"], op["status"], op["cause"]) for op in trace["ops"]] == [
        ("add", "applied", None), ("add", "not_applied", "budget"),
        ("delete", "applied", None), ("add", "not_applied", "budget"),
    ]
    assert trace["pre_total"] == 5 and trace["budget"] == 11
    assert trace["ops"][0]["tokens"] == 6 and trace["ops"][2]["target_tokens"] == 5
    assert trace["ops"][2]["spans"] == ["s1:1"]  # a delete carries the spans its target cited
    bank = _store_apply(reply, 11)
    assert trace["final_ids"] == sorted(e["id"] for e in bank) == [trace["ops"][0]["id"]]
    assert trace["final_total"] == sum(_count(e["fact"]) for e in bank) == 6


def test_trace_of_a_retried_reply_keeps_attempts_and_marks_repeats():
    first = _ops(ADD_CAT, ADD_ROWING)
    answer = review_writer_transaction(first, entries=ENTRIES, sessions=[SESSION], budget_tokens=11,
                                       count_tokens=_count)
    reply = (first + "\n<information>\n" + writer_feedback_text(answer) + "</information>\n\n"
             + _ops(ADD_CAT, {"op": "delete", "id": "m1"}, ADD_ROWING))
    trace = writer_reply_op_trace(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=11,
                                  count_tokens=_count, feedback_texts=[writer_feedback_text(answer)],
                                  feedback_used=True)
    assert [(op["attempt"], op["kind"], op["status"]) for op in trace["ops"]] == [
        (0, "add", "applied"), (0, "add", "not_applied"),
        (1, "add", "in_effect"), (1, "delete", "applied"), (1, "add", "applied"),
    ]
    assert trace["ops"][2]["dup_of"] == 0 and trace["ops"][2]["id"] == trace["ops"][0]["id"]
    bank = _store_apply(reply, 11)
    assert trace["final_ids"] == sorted(e["id"] for e in bank)
    assert trace["final_total"] == sum(_count(e["fact"]) for e in bank) == 10


def test_traces_of_real_replies_detect_the_room_a_delete_made():
    # write 0: the writer deletes the nurse entry (5 tokens); write 1 (budget 6)
    # stores the cat (6 tokens), which fits only because of that delete
    reply_0 = _ops({"op": "delete", "id": "m1"})
    trace_0 = writer_reply_op_trace(reply_0, entries=ENTRIES, sessions=[SESSION], budget_tokens=6, count_tokens=_count)
    reply_1 = _ops(ADD_CAT)
    trace_1 = writer_reply_op_trace(reply_1, entries=[], sessions=[SESSION], budget_tokens=6, count_tokens=_count)
    traces = [trace_0, trace_1]
    assert _frees(traces, 0) == {(0, 0)}
    assert room_counterfactual(traces, _frees(traces, 0))["enabled"] == [(1, 0)]
