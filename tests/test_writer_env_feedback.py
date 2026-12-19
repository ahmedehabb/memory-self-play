"""The memory store's answer to a writer transaction (2026-10-12).

The store applies a transaction operation by operation. What it did not apply
is answered with loss-masked <information> feedback naming each operation; the
writer continues the same reply with a follow-up transaction, and the trainer
applies the reply as one equivalent transaction (one write, one credit).
"""
import os
import json
from types import SimpleNamespace

import pytest
import torch

from quarl.memsp.stage2_prompts import apply_ops_locally, attach_provenance, parse_ops
from quarl.memsp.writer_env import (
    merged_writer_transaction,
    review_writer_transaction,
    strip_leading_think,
    writer_attempts,
    writer_feedback_was_sent,
    writer_feedback_text,
)

SESSION = {"session_id": "s4", "timestamp": "10:00 am on 3 May, 2021",
           "turns": [{"speaker": "Ana", "text": "I adopted a cat named Miso yesterday."},
                     {"speaker": "Ben", "text": "Congrats! I started rowing classes."}]}
ENTRIES = [{"id": "m1", "fact": "Ana works as a nurse", "source_span_ids": ["s1:1"],
            "source_sessions": [{"session_id": "s1", "timestamp": "9:00 am on 1 April, 2021"}],
            "history": []}]


def _count(text):
    return len(str(text).split())


def _ops(*ops):
    return json.dumps({"operations": list(ops)})


def _review(attempt, budget=200):
    return review_writer_transaction(attempt, entries=ENTRIES, sessions=[SESSION],
                                     budget_tokens=budget, count_tokens=_count)


ADD_CAT = {"op": "add", "text": "Ana adopted a cat named Miso", "source_span_ids": ["s4:1"]}
ADD_ROWING = {"op": "add", "text": "Ben started rowing classes", "source_span_ids": ["s4:2"]}
ADD_LONG = {"op": "add", "text": "Ana adopted a cat named Miso who sleeps all day on the sofa",
            "source_span_ids": ["s4:1"]}


def _answer(review):
    return "\n<information>\n" + writer_feedback_text(review) + "</information>\n\n"


def test_a_reply_is_split_into_its_transactions():
    first = "<think>a</think>" + _ops(ADD_CAT)
    second = "<think>b</think>" + _ops({"op": "delete", "id": "m1"})
    answer = "\n<information>\n{\"result\": \"applied 0 of 1 operations\"}</information>\n\n"
    assert writer_attempts(first) == [_ops(ADD_CAT)]
    assert writer_attempts(first + answer + second) == [_ops(ADD_CAT) , _ops({"op": "delete", "id": "m1"})]
    assert writer_attempts(first + answer) == [_ops(ADD_CAT)]       # the writer stopped after the answer


def test_a_valid_transaction_is_applied_whole_and_the_store_stays_silent():
    review = _review("<think>x</think>" + _ops(
        ADD_CAT,
        {"op": "update", "id": "m1", "text": "Ana works as a nurse and adopted Miso", "source_span_ids": ["s4:1"]},
    ))
    assert review["ok"] and review["not_applied"] == [] and review["applied"] == 2


def test_the_store_applies_what_is_valid_and_names_each_operation_it_did_not_apply():
    review = _review(_ops(
        ADD_CAT,                                                            # 1 applied
        {"op": "add", "text": "Ben rows", "source_span_ids": ["s9:3"]},    # 2 not a turn of this session
        {"op": "add", "text": "Ben"},                                       # 3 invalid item
        {"op": "delete", "id": "m7"},                                       # 4 no such entry
        ADD_ROWING,                                                         # 5 applied
    ))
    assert not review["ok"] and review["operations"] == 5 and review["applied"] == 2
    assert review["applied_ops"] == [ADD_CAT, ADD_ROWING]
    by_number = {item["operation"]: item for item in review["not_applied"]}
    assert sorted(by_number) == [2, 3, 4]
    # the answer names the id that is not a turn, and the turns that exist
    assert by_number[2]["reason"] == (
        "it cites ['s9:3'], which is not a turn of the session being written (its turns are s4:1 to s4:2)"
    )
    assert "does not have exactly the fields" in by_number[3]["reason"]
    assert "no entry m7" in by_number[4]["reason"] and by_number[4]["id"] == "m7"
    answer = json.loads(writer_feedback_text(review))
    assert answer["result"] == "applied 2 of 5 operations" and len(answer["not_applied"]) == 3
    assert answer["budget_tokens"] == 200 and answer["memory_tokens"] == 5 + 6 + 4


def test_an_unreadable_transaction_applies_nothing_and_says_so():
    review = _review("I will add the cat.")
    assert not review["ok"] and not review["readable"] and review["applied"] == 0
    answer = json.loads(writer_feedback_text(review))
    assert answer["result"].startswith("nothing applied") and answer["memory_tokens"] == 5
    assert "invalid_json: Expecting value at character 0 of 19" in answer["result"]
    # the usual slip, a transaction that is not closed: the parser's message and where it stopped
    unclosed = _ops(ADD_CAT)[:-1]
    detail = _review(unclosed)["unreadable"]
    assert detail == f"invalid_json: Expecting ',' delimiter at character {len(unclosed)} of {len(unclosed)}"
    assert "Extra data" in _review(_ops(ADD_CAT) + "}")["unreadable"]
    # only some of the cited turns are wrong: only those are named
    mixed = _review(_ops({"op": "add", "text": "Ben rows", "source_span_ids": ["s4:2", "s4:9"]}))
    assert "it cites ['s4:9'], which is not a turn" in mixed["not_applied"][0]["reason"]


def test_feedback_cannot_address_an_entry_hidden_from_the_writer():
    attempt = _ops({"op": "delete", "id": "m1"})
    hidden = review_writer_transaction(
        attempt, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
        count_tokens=_count, addressable_ids=[],
    )
    assert hidden["applied"] == 0
    assert hidden["applied_ops"] == []
    assert "not an addressable id" in hidden["not_applied"][0]["reason"]

    shown = review_writer_transaction(
        attempt, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
        count_tokens=_count, addressable_ids=["m1"],
    )
    assert shown["ok"] and shown["applied_ops"] == [{"op": "delete", "id": "m1"}]


def test_operations_apply_in_order_until_the_budget_is_full():
    # m1 holds 5 tokens; budget 12: the cat (6) fits, the long add (13) does not, and the
    # short add after it is not applied either (the written order is the priority order)
    review = _review(_ops(ADD_CAT, ADD_LONG, ADD_ROWING), budget=12)
    assert review["applied_ops"] == [ADD_CAT] and review["memory_tokens"] == 11
    second, third = review["not_applied"]
    assert second["operation"] == 2 and "does not fit the memory budget" in second["reason"]
    assert second["tokens_needed"] == 13
    assert third["operation"] == 3 and "an earlier operation did not fit" in third["reason"]
    # a delete always applies and frees space for what follows it
    freed = _review(_ops({"op": "delete", "id": "m1"}, ADD_LONG), budget=14)
    assert freed["ok"], freed["not_applied"]
    # ... but not for what precedes it
    late = _review(_ops(ADD_LONG, {"op": "delete", "id": "m1"}), budget=14)
    assert [item["operation"] for item in late["not_applied"]] == [1] and late["applied"] == 1


def test_the_answer_states_the_room_and_the_store_mechanics_as_facts():
    # 2026-10-13: m1 holds 5 tokens; budget 12: the cat (6) fits -> 11 used, 1 free; the long
    # add needs 13. The answer states exactly that and, once, how tokens are freed.
    review = _review(_ops(ADD_CAT, ADD_LONG), budget=12)
    item = review["not_applied"][0]
    assert item["tokens_needed"] == 13 and item["tokens_free"] == 1 and "mechanics" not in item
    assert item["reason"] == "it does not fit the memory budget (needs 13 tokens; 1 free)"
    assert review["tokens_free"] == 1
    answer = json.loads(writer_feedback_text(review))
    assert answer["memory_tokens"] == 11 and answer["budget_tokens"] == 12 and answer["tokens_free"] == 1
    assert "a delete frees its entry's tokens" in answer["mechanics"]
    assert "the old text no longer counts" in answer["mechanics"]
    # the later operation names its own need and the same free count
    later = _review(_ops(ADD_CAT, ADD_LONG, ADD_ROWING), budget=12)["not_applied"][1]
    assert later["reason"].endswith("(operations apply in order; needs 4 tokens; 1 free)")
    # nothing over budget: the room is stated, the mechanics are not
    plain = json.loads(writer_feedback_text(_review(_ops({"op": "delete", "id": "m7"}))))
    assert plain["tokens_free"] == 195 and "mechanics" not in plain
    # an unreadable reply states the room of the memory as shown
    unreadable = json.loads(writer_feedback_text(_review("not json", budget=12)))
    assert unreadable["memory_tokens"] == 5 and unreadable["tokens_free"] == 7


def test_update_overwrites_so_a_shortening_update_always_applies_and_frees_tokens():
    # 2026-10-13: m1 "Ana works as a nurse" (5 tokens) -> "Ana is a nurse" (4): applies even
    # with the memory over budget, the old text no longer counts, and the freed token is reported.
    shorter = {"op": "update", "id": "m1", "text": "Ana is a nurse", "source_span_ids": ["s4:1"]}
    review = _review(_ops(shorter), budget=3)
    assert review["ok"] and review["memory_tokens"] == 4 and review["tokens_free"] == 0
    ops = [attach_provenance(dict(shorter), [SESSION])]
    bank, _next, stats = apply_ops_locally(list(ENTRIES), ops, 3, 1, count_tokens=_count)
    assert stats["applied"] == 1 and stats["skipped_budget"] == 0 and stats["freed_tokens"] == 1
    assert bank[0]["fact"] == "Ana is a nurse"
    assert [h["fact"] for h in bank[0]["history"]] == ["Ana works as a nurse"]  # provenance only
    # a lengthening update costs only the difference (5 -> 7 needs 2) and a delete frees it all
    longer = {"op": "update", "id": "m1", "text": "Ana works as a nurse in Lisbon", "source_span_ids": ["s4:1"]}
    tight = _review(_ops(longer), budget=6)
    assert tight["not_applied"][0]["tokens_needed"] == 2 and tight["tokens_free"] == 1
    _bank, _next, stats = apply_ops_locally(
        list(ENTRIES), [attach_provenance({"op": "delete", "id": "m1"}, [SESSION])], 6, 1, count_tokens=_count,
    )
    assert stats["freed_tokens"] == 5 and _bank == []


def test_an_unapplied_add_consumes_no_id_and_the_store_never_rejects_a_whole_transaction():
    ops = [attach_provenance(dict(op), [SESSION]) for op in (ADD_LONG, ADD_CAT)]
    bank, next_id, stats = apply_ops_locally(list(ENTRIES), ops, 12, 1, count_tokens=_count)
    assert stats["transaction_rejected"] == 0 and stats["skipped_budget"] == 2 and stats["applied"] == 0
    assert [entry["id"] for entry in bank] == ["m1"] and next_id == 1
    bank, next_id, stats = apply_ops_locally(list(ENTRIES), ops[::-1], 12, 1, count_tokens=_count)
    assert [entry["id"] for entry in bank] == ["m1", "m2"] and next_id == 2
    assert [(r["applied"], r.get("reason")) for r in stats["op_results"]] == [(True, None), (False, "budget")]


def _apply(text, budget, entries=ENTRIES):
    ops, _diagnostics = parse_ops(text, return_diagnostics=True)
    staged = [attach_provenance(dict(op), [SESSION]) for op in ops if op.get("source_span_ids") != ["s9:3"]]
    return apply_ops_locally([dict(e) for e in entries], staged, budget, 1, count_tokens=_count)[0]


def test_a_reply_with_a_follow_up_is_one_equivalent_transaction():
    """The write's memory (what the credit reads) is that of the transactions applied in turn."""
    first = _ops(ADD_CAT, ADD_LONG, ADD_ROWING)
    review = _review(first, budget=12)
    follow_up = _ops({"op": "delete", "id": "m1"}, ADD_ROWING)
    reply = "<think>write</think>" + first + _answer(review) + "<think>free space</think>" + follow_up
    merged = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=12,
                                       count_tokens=_count)
    assert json.loads(merged) == {"operations": [ADD_CAT, {"op": "delete", "id": "m1"}, ADD_ROWING]}
    # applied in turn: the first transaction, then the follow-up on the memory it left
    after_first = _apply(first, 12)
    in_turn = _apply(follow_up, 12, entries=after_first)
    at_once = _apply(merged, 12)
    assert [(e["id"], e["fact"]) for e in at_once] == [(e["id"], e["fact"]) for e in in_turn]
    assert [e["fact"] for e in at_once] == ["Ana adopted a cat named Miso", "Ben started rowing classes"]
    _ops_read, diagnostics = parse_ops(merged, return_diagnostics=True)
    assert diagnostics["contract_valid"]            # what the first transaction got wrong is not counted again


def test_a_follow_up_that_re_sends_applied_operations_does_not_apply_them_twice():
    """Live runs (2026-10-13): the follow-up usually re-sent the ADDs the store had already
    applied, so the merged write held them twice. A re-sent applied operation is in effect
    already: once in the merged transaction, once in the rollout store's answer."""
    first = _ops(ADD_CAT, ADD_LONG, ADD_ROWING)          # budget 12: cat fits, long does not,
    review = _review(first, budget=12)                   # rowing after it is not applied either
    assert review["applied_ops"] == [ADD_CAT]
    new = {"op": "add", "text": "Ben rows", "source_span_ids": ["s4:2"]}
    follow_up = _ops(ADD_CAT, ADD_LONG, ADD_ROWING, new)
    reply = "<think>w</think>" + first + _answer(review) + "<think>again</think>" + follow_up
    merged = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=12,
                                       count_tokens=_count, feedback_texts=[writer_feedback_text(review)])
    # exactly the applied ADD once, the two not-applied ADDs as written, and the new one
    assert json.loads(merged) == {"operations": [ADD_CAT, ADD_LONG, ADD_ROWING, new]}
    assert [e["fact"] for e in _apply(merged, 30)] == [
        "Ana works as a nurse", ADD_CAT["text"], ADD_LONG["text"], ADD_ROWING["text"], "Ben rows",
    ]
    # the trainer's two-fit case from the task: 3 ADDs of which 2 fit, re-sent whole plus a new one
    three = _ops(ADD_CAT, ADD_ROWING, ADD_LONG)
    two_fit = _review(three, budget=17)
    assert two_fit["applied_ops"] == [ADD_CAT, ADD_ROWING]
    resent = "<think>w</think>" + three + _answer(two_fit) + _ops(ADD_CAT, ADD_ROWING, ADD_LONG, new)
    merged = merged_writer_transaction(resent, entries=ENTRIES, sessions=[SESSION], budget_tokens=17,
                                       count_tokens=_count)
    assert json.loads(merged) == {"operations": [ADD_CAT, ADD_ROWING, ADD_LONG, new]}
    # the rollout's store judges the follow-up the same way: the re-sent applied operations count
    # as applied, are not carried twice, and do not consume the budget again
    again = review_writer_transaction(_ops(ADD_CAT, ADD_ROWING, new), entries=ENTRIES, sessions=[SESSION],
                                      budget_tokens=20, count_tokens=_count, carried_ops=two_fit["applied_ops"])
    assert again["ok"] and again["applied"] == 3 and again["applied_ops"] == [ADD_CAT, ADD_ROWING, new]
    assert again["memory_tokens"] == 5 + 6 + 4 + 2
    # an item that differs in any field is a new operation, as written
    reworded = {"op": "add", "text": "Ana adopted a cat named Miso.", "source_span_ids": ["s4:1"]}
    kept = merged_writer_transaction("<think>w</think>" + three + _answer(two_fit) + _ops(reworded),
                                     entries=ENTRIES, sessions=[SESSION], budget_tokens=17, count_tokens=_count)
    assert json.loads(kept) == {"operations": [ADD_CAT, ADD_ROWING, reworded]}


def test_merging_keeps_a_reply_without_feedback_and_marks_an_unreadable_follow_up():
    plain = "<think>x</think>" + _ops(ADD_CAT)
    assert merged_writer_transaction(plain, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
                                     count_tokens=_count) == _ops(ADD_CAT)
    first = _ops(ADD_CAT, {"op": "delete", "id": "m7"})
    reply = first + _answer(_review(first)) + "I think that is everything."
    merged = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
                                       count_tokens=_count)
    ops, diagnostics = parse_ops(merged, return_diagnostics=True)
    assert ops == [ADD_CAT] and not diagnostics["contract_valid"] and diagnostics["invalid_operations"] == 1
    # the writer stopped after the answer: its one transaction stands as written
    stopped = first + _answer(_review(first))
    assert merged_writer_transaction(stopped, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
                                     count_tokens=_count) == first


def test_credit_touches_depend_only_on_the_memory_before_and_after_the_write():
    """Two transactions in one reply are one write for the credit: same touched questions as the
    single transaction that leaves the same memory, and nothing for what was not applied."""
    from quarl.memsp.writer_critic import question_affected_by_write

    first = _ops({"op": "update", "id": "m1", "text": "Ana works as a nurse at night", "source_span_ids": ["s4:1"]},
                 ADD_LONG)
    review = _review(first, budget=12)
    reply = first + _answer(review) + _ops(ADD_ROWING)
    merged = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=12,
                                       count_tokens=_count)
    after = _apply(merged, 12)
    single = _apply(_ops({"op": "update", "id": "m1", "text": "Ana works as a nurse at night",
                          "source_span_ids": ["s4:1"]}, ADD_ROWING), 12)
    assert [(e["id"], e["fact"]) for e in after] == [(e["id"], e["fact"]) for e in single]
    old_fact = {"evidence_ids": ["s1:1"]}      # cited by m1, which the write edited
    untouched = {"evidence_ids": ["s2:9"]}     # cited by nothing
    for memory in (after, single):
        assert question_affected_by_write(old_fact, session_span_ids={"s4:1", "s4:2"},
                                          pre_memory=ENTRIES, post_memory=memory)
        assert not question_affected_by_write(untouched, session_span_ids={"s4:1", "s4:2"},
                                              pre_memory=ENTRIES, post_memory=memory)


def _rollout(response_length=400):
    from quarl.worker.rollout.sglang_rollout import QuarkSGLangRollout

    rollout = object.__new__(QuarkSGLangRollout)
    rollout.config = SimpleNamespace(response_length=response_length)
    rollout.processing_class = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: str(text).split()
    )
    return rollout


def _request(env, used=10):
    return SimpleNamespace(
        writer_env=env, writer_env_log=[],
        input_ids=torch.zeros((1, 50 + used)), prompt_ids=torch.zeros((1, 50)),
    )


def _env(retries=1, budget=200, min_retry=20):
    return {"entries": ENTRIES, "sessions": [SESSION], "budget_tokens": budget, "next_id": 0,
            "entry_token_limit": None, "dense_tokenizer_path": None, "retries": retries,
            "min_retry_tokens": min_retry}


def test_rollout_answers_once_within_the_remaining_budget_and_carries_what_was_applied():
    rollout = _rollout(response_length=400)
    request = _request(_env(retries=1), used=100)
    first = _ops(ADD_CAT, {"op": "delete", "id": "m9"})
    feedback, remaining = rollout._writer_env_feedback(request, first, {"max_new_tokens": 300})
    answer = json.loads(feedback)
    assert answer["result"] == "applied 1 of 2 operations" and "no entry m9" in answer["not_applied"][0]["reason"]
    assert 0 < remaining < 300 - 100                    # the cap minus the response so far minus the answer
    assert request.writer_env["carried_ops"] == [ADD_CAT]
    assert writer_feedback_was_sent(request.writer_env_log)
    first_event = request.writer_env_log[0]
    assert first_event["feedback_sent"] and first_event["applied"] == 1
    assert first_event["not_applied"] == 1 and first_event["readable"]
    assert first_event["not_applied_items"][0]["id"] == "m9"
    # the follow-up is judged on top of the applied operation; the store does not answer twice
    feedback, _ = rollout._writer_env_feedback(request, _ops({"op": "delete", "id": "m9"}), {"max_new_tokens": 300})
    assert feedback is None and len(request.writer_env_log) == 2
    assert not request.writer_env_log[-1]["feedback_sent"]
    assert request.writer_env["carried_ops"] == [ADD_CAT]


def test_rollout_gives_no_feedback_for_an_applied_transaction_or_without_room():
    rollout = _rollout()
    request = _request(_env())
    assert rollout._writer_env_feedback(request, _ops(ADD_ROWING), {}) == (None, 0)
    tight = _request(_env(min_retry=200), used=150)
    feedback, _ = rollout._writer_env_feedback(tight, _ops({"op": "delete", "id": "m9"}), {"max_new_tokens": 300})
    assert feedback is None and tight.writer_env_log[-1]["no_room_for_retry"]
    assert not tight.writer_env_log[-1]["feedback_sent"]
    off = _request(_env(retries=0))
    assert rollout._writer_env_feedback(off, _ops({"op": "delete", "id": "m9"}), {})[0] is None


def test_multiple_feedback_rounds_use_the_original_response_cap():
    rollout = _rollout(response_length=400)
    request = _request(_env(retries=2, min_retry=1), used=80)
    bad = _ops({"op": "delete", "id": "m9"})

    first_feedback, first_remaining = rollout._writer_env_feedback(
        request, bad, {"max_new_tokens": 300}
    )
    assert first_feedback is not None

    # Simulate the first feedback plus follow-up occupying more of the same
    # response. The sampling parameter is now the previous remainder, but the
    # second allowance must still be measured from the original 300-token cap.
    request.input_ids = torch.zeros((1, 50 + 160))
    second_feedback, second_remaining = rollout._writer_env_feedback(
        request, bad, {"max_new_tokens": first_remaining}
    )
    assert second_feedback is not None
    second_event = request.writer_env_log[-1]
    assert second_remaining == 300 - 160 - second_event["feedback_token_allowance"]
    assert second_event["feedback_sent"]


def test_feedback_tokens_are_masked_and_the_follow_up_is_trained(monkeypatch):
    """Same inherited path as the solver's search results: the store's answer is environment text."""
    from verl.workers.rollout.schemas import BASE_CHAT_HISTORY, Message
    from quarl.utils.chat_template import QuarkChatTemplate as Q
    from quarl.worker.rollout.schema import QuarkAsyncRolloutRequest

    class CharTokenizer:
        def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False):
            rendered = Q.apply_chat_template(messages, tools=tools, add_generation_prompt=add_generation_prompt)
            return [ord(c) for c in rendered] if tokenize else rendered

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[ord(c) for c in text[0]]], dtype=torch.long)}

    def fake_apply(processing_class, messages, multi_modal_data, tools=None,
                   add_generation_prompt=False, tokenize=False, return_dict=False):
        rendered = processing_class.apply_chat_template(messages, tools=tools,
                                                        add_generation_prompt=add_generation_prompt)
        if not tokenize:
            return rendered
        ids = torch.tensor([[ord(c) for c in rendered]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)} if return_dict else ids

    monkeypatch.setattr(QuarkAsyncRolloutRequest, "_handle_apply_chat_template", staticmethod(fake_apply))
    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        tokenizer = CharTokenizer()
        first = "<think>add it</think>" + _ops({"op": "delete", "id": "m9"})
        request = QuarkAsyncRolloutRequest.model_construct(
            messages=[Message(role="assistant", content=first)],
            input_ids=torch.tensor([[7]]), prompt_ids=torch.tensor([[7]]),
            attention_mask=torch.ones((1, 1), dtype=torch.long),
            prompt_attention_mask=torch.ones((1, 1), dtype=torch.long),
            position_ids=torch.zeros((1, 1), dtype=torch.long),
            prompt_position_ids=torch.zeros((1, 1), dtype=torch.long),
            loss_mask=torch.zeros((1, 1), dtype=torch.bool),
            prompt_loss_mask=torch.zeros((1, 1), dtype=torch.bool),
            tool_schemas=None, multi_modal_keys=[], multi_modal_data={}, multi_modal_inputs={},
            base_conv_wo_gen_prompt_end_pos=len(Q.apply_chat_template(BASE_CHAT_HISTORY)),
            max_model_len=8192, max_response_len=8191,
        )
        feedback = writer_feedback_text(_review(_ops({"op": "delete", "id": "m9"})))
        request.add_tool_response_messages(tokenizer, [feedback])
        end_feedback = request.input_ids.shape[-1]
        rendered_feedback = "".join(chr(t) for t in request.input_ids[0, 1:end_feedback].tolist())
        assert rendered_feedback == f"\n<information>\n{feedback}</information>\n\n"
        assert not request.loss_mask[0, 1:end_feedback].any()          # never trained on
        second = "<think>m9 does not exist</think>" + _ops({"op": "delete", "id": "m1"})
        request.add_assistant_message(tokenizer, second)
        assert request.loss_mask[0, end_feedback:].all()                # the follow-up is trained on
        decoded = "".join(chr(t) for t in request.input_ids[0].tolist())
        assert writer_attempts(decoded)[-1] == _ops({"op": "delete", "id": "m1"})
    finally:
        Q.set_template(previous)


def test_trainer_spec_and_contract_follow_the_setting():
    import quarl.memsp.stage2_prompts as sp
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.writer_feedback_retries = 0
    assert trainer._writer_env_spec(ENTRIES, [SESSION], 300) is None
    trainer.writer_feedback_retries = 1
    trainer.dense_entry_max_tokens = 512
    trainer._dense_entry_tokenizer = SimpleNamespace(name_or_path="/models/bge")
    spec = json.loads(trainer._writer_env_spec(
        ENTRIES, [SESSION], 300, addressable_ids=["m1"]
    ))
    assert spec["budget_tokens"] == 300 and spec["retries"] == 1 and spec["entries"] == ENTRIES
    assert spec["addressable_ids"] == ["m1"]
    assert spec["sessions"][0]["turns"] == SESSION["turns"] and spec["entry_token_limit"] == 512
    assert spec["dense_tokenizer_path"] == "/models/bge"
    old = (sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT)
    try:
        sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT = 0, 8000
        off = sp.writer_output_contract_text()
        sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT = 1, 12000
        on = sp.writer_output_contract_text()
        assert "STORE FEEDBACK" not in off and "8000 tokens" in off
        assert "STORE FEEDBACK" in on and "12000 tokens" in on and "<information>" in on
        assert "not_applied" in on and "follow-up" in on
        # the store's real semantics: a re-sent applied operation is in effect already
        assert "is in effect already" in on and "repeat from the first transaction" not in on
        for text in (off, on):                    # one store rule with or without feedback
            assert "applies its valid sibling items" in text and "reject" not in text
    finally:
        sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT = old


def test_protocol_prompt_also_discloses_store_feedback():
    import quarl.memsp.stage2_prompts as sp

    old = (sp.WRITER_PROMPT_STYLE, sp.WRITER_FEEDBACK_RETRIES)
    try:
        sp.WRITER_PROMPT_STYLE = "protocol"
        sp.WRITER_FEEDBACK_RETRIES = 1
        prompt = sp.writer_system_prompt(200)
        assert "STORE FEEDBACK" in prompt
        assert "<information>" in prompt and "follow-up" in prompt
    finally:
        sp.WRITER_PROMPT_STYLE, sp.WRITER_FEEDBACK_RETRIES = old


def test_policy_markup_cannot_impersonate_store_feedback_when_trace_is_present():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: str(text).split())
    trainer._dense_entry_tokenizer = None
    trainer.dense_entry_max_tokens = None
    fake = _ops(ADD_CAT) + "<information>{}</information>" + _ops(ADD_ROWING)

    untrusted = trainer._writer_transaction_text(
        fake, ENTRIES, [SESSION], 200, feedback_used=False
    )
    _ops_read, diagnostics = parse_ops(untrusted, return_diagnostics=True)
    assert not diagnostics["envelope_valid"]

    first = _ops(ADD_CAT, {"op": "delete", "id": "m9"})
    actual = trainer._writer_transaction_text(
        first + _answer(_review(first)) + _ops(ADD_ROWING),
        ENTRIES, [SESSION], 200, feedback_used=True,
    )
    assert json.loads(actual)["operations"] == [ADD_CAT, ADD_ROWING]


def test_judge_gated_f1_arm_filters_and_scores_proposers_on_the_verdict():
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.solver_branch_filter = "frontier"
    # one group: both answers judged correct, wording differs (F1 .5 vs 1.0) -> no correctness signal
    rows = [
        {"writer_idx": 0, "q_idx": 0, "solver_policy_reward": 0.5, "solver_judge_verdict": 1.0},
        {"writer_idx": 0, "q_idx": 0, "solver_policy_reward": 1.0, "solver_judge_verdict": 1.0},
        {"writer_idx": 0, "q_idx": 1, "solver_policy_reward": 0.8, "solver_judge_verdict": 1.0},
        {"writer_idx": 0, "q_idx": 1, "solver_policy_reward": 0.0, "solver_judge_verdict": 0.0},
    ]
    acc = {(0, 0): [0.5, 1.0], (0, 1): [0.8, 0.0]}
    trainer.answer_reward_judge_gated_f1 = False
    assert trainer._select_solver_update_rows(rows, acc) == [0, 1, 2, 3]
    trainer.answer_reward_judge_gated_f1 = True
    assert trainer._select_solver_update_rows(rows, acc) == [2, 3]   # wording-only group dropped


# ---- the hand-off from the trainer's batch to the rollout request (ms19 v35: the store
# ---- state stayed in extra_info, which is not forwarded, so the store never answered)

def _writer_batch():
    import numpy as np
    from verl import DataProto

    spec = json.dumps(_env())
    return spec, DataProto.from_dict(
        tensors={
            "input_ids": torch.tensor([[0, 5, 6], [7, 8, 9]]),
            "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
            "position_ids": torch.tensor([[0, 0, 1], [0, 1, 2]]),
        },
        non_tensors={
            "raw_prompt_ids": np.array([[5, 6], [7, 8, 9]], dtype=object),
            "raw_prompt": np.array([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]], dtype=object),
            "extra_info": np.array([{"index": 0, "writer_env": spec}, {"index": 1}], dtype=object),
        },
    )


def test_trainer_sends_the_store_state_to_the_rollout():
    from verl import DataProto
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    spec, batch = _writer_batch()
    seen = {}

    def generate_sequences(gen_batch):
        seen["batch"] = gen_batch
        rows = len(gen_batch.batch["input_ids"])
        return DataProto.from_dict(tensors={
            "responses": torch.ones((rows, 2), dtype=torch.long),
            "response_mask": torch.ones((rows, 2), dtype=torch.long),
        })

    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps, trainer.writer_max_new_tokens, trainer.async_rollout_mode = 3, 64, False
    trainer.actor_rollout_wg = SimpleNamespace(generate_sequences=generate_sequences)
    out = trainer._generate_role_trajectories(batch, {}, phase="writer", n=2, temperature=0.8)

    sent = seen["batch"].non_tensor_batch
    assert list(sent["writer_env"]) == [spec, spec, None, None]      # one per sampled response
    assert "extra_info" not in sent                                   # still not forwarded as a whole
    assert [info.get("writer_env") for info in out.non_tensor_batch["extra_info"]] == [spec, spec, None, None]


def test_rollout_request_carries_the_store_state(monkeypatch):
    import quarl.worker.rollout.sglang_rollout as module

    spec, batch = _writer_batch()
    batch.non_tensor_batch["writer_env"] = __import__("numpy").array([spec, None], dtype=object)
    built = []

    def request(**fields):
        built.append(fields)
        return SimpleNamespace(request_id="r", loss_mask=fields["input_ids"], **{
            k: fields[k] for k in ("input_ids", "attention_mask", "position_ids")
        })

    monkeypatch.setattr(module, "QuarkAsyncRolloutRequest", request)
    rollout = object.__new__(module.QuarkSGLangRollout)
    rollout._tool_schemas, rollout._tool_map, rollout.interaction_map, rollout.pad_token_id = None, {}, {}, 0
    rollout.processing_class = None
    rollout.config = SimpleNamespace(
        prompt_length=16, response_length=8, max_model_len=64,
        multi_turn=SimpleNamespace(use_inference_chat_template=False, tokenization_sanity_check_mode="off"),
    )
    rollout._preprocess_prompt_to_async_rollout_requests(batch)

    assert built[0]["writer_env"] == _env() and built[0]["writer_env_log"] == []
    assert built[1]["writer_env"] is None and built[1]["writer_env_log"] is None


def test_trainer_commits_a_reply_with_a_follow_up_as_one_write():
    """End to end through the trainer and the real memory server: one record, one memory."""
    import numpy as np
    from fastapi.testclient import TestClient
    from verl import DataProto

    import quarl.tool.memory_server as memory_server
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    first = _ops(ADD_CAT, ADD_LONG, ADD_ROWING)
    replies = [
        # the store answered: free m1, then add what did not fit
        "<think>write</think>" + first + _answer(_review(first, budget=12))
        + "<think>free space</think>" + _ops({"op": "delete", "id": "m1"}, ADD_ROWING),
        # no answer (as with feedback off): what fits is applied, the rest is not
        "<think>write</think>" + _ops(ADD_CAT, ADD_LONG),
    ]
    memory_server._stores.clear()
    client = TestClient(memory_server.app)
    trainer = object.__new__(MemSPRayTrainer)
    trainer.tokenizer = SimpleNamespace(
        batch_decode=lambda ids, skip_special_tokens=True: list(replies),
        encode=lambda text, add_special_tokens=False: str(text).split(),
    )
    trainer.run_namespace, trainer.global_steps, trainer.memory_budget = "unit", 1, 12
    trainer.stream_sessions = {"conv": [SESSION]}
    trainer._dense_entry_tokenizer, trainer.dense_entry_max_tokens = None, None
    trainer._mem = lambda op, payload: client.post(f"/{op}", json=payload).json()
    extra = [
        {"window_id": f"w{i}", "mk_entries": json.dumps(ENTRIES), "budget_words": 12,
         "memory_target_tokens": 12, "stream_id": "conv", "k": 0, "j": 1}
        for i in range(2)
    ]
    batch = DataProto.from_dict(
        tensors={"responses": torch.zeros((2, 1), dtype=torch.long)},
        non_tensors={"extra_info": np.array(extra, dtype=object)},
    )
    with_follow_up, plain = trainer._commit_memories_stage2(batch)

    assert [e["fact"] for e in with_follow_up["entries"]] == [
        "Ana adopted a cat named Miso", "Ben started rowing classes",
    ]
    assert with_follow_up["writer_feedback"] and not with_follow_up["transaction_rejected"]
    assert with_follow_up["n_ops"] == 3 and with_follow_up["n_ops_applied"] == 3
    assert not with_follow_up["overflow"]

    assert [e["fact"] for e in plain["entries"]] == ["Ana works as a nurse", "Ana adopted a cat named Miso"]
    assert not plain["writer_feedback"] and not plain["transaction_rejected"]
    assert plain["n_ops"] == 2 and plain["n_ops_applied"] == 1 and plain["overflow"]


def test_validation_and_prefix_writes_apply_an_answered_reply_the_same_way():
    """Validation builds its memory through the prefix-refresh writer path: same store rule,
    same merged transaction as training (no train/validation mismatch)."""
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    session = {"session_id": "s1", "turns": [{"speaker": "Alice", "text": "I like green tea a lot"},
                                               {"speaker": "Bob", "text": "I play chess every Sunday"}]}
    tea = {"op": "add", "text": "Alice likes green tea a lot", "source_span_ids": ["s1:1"]}
    chess_long = {"op": "add", "text": "Bob plays chess every single Sunday morning", "source_span_ids": ["s1:2"]}
    chess = {"op": "add", "text": "Bob plays chess", "source_span_ids": ["s1:2"]}
    first = _ops(tea, chess_long)
    review = review_writer_transaction(first, entries=[], sessions=[session], budget_tokens=10,
                                       count_tokens=_count)
    assert review["applied_ops"] == [tea] and review["not_applied"][0]["tokens_needed"] == 7
    reply = "<think>write</think>" + first + _answer(review) + "<think>shorter</think>" + _ops(chess)

    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: str(text).split(),
        batch_decode=lambda responses, skip_special_tokens=True: responses,
    )
    trainer = SimpleNamespace(
        stream_sessions={"stream": [session]},
        actor_rollout_wg=SimpleNamespace(world_size=1),
        tokenizer=tokenizer,
        writer_retrieval_topk=10,
        _writer_dense_retriever=None,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 10,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=lambda *_args, **_kwargs: SimpleNamespace(batch={"responses": [reply]}),
    )
    trainer._writer_messages = MemSPRayTrainer._writer_messages.__get__(trainer)
    trainer._writer_transaction_text = MemSPRayTrainer._writer_transaction_text.__get__(trainer)
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    snapshots, _totals, records, _stats = run(0.6, 1)[0]

    assert [entry["fact"] for entry in snapshots["stream"][0]] == ["Alice likes green tea a lot", "Bob plays chess"]
    assert records[0]["parse_diagnostics"]["contract_valid"] is True
    assert records[0]["apply_stats"]["skipped_budget"] == 0 and records[0]["apply_stats"]["applied"] == 2
    assert "<information>" in records[0]["raw_response"]          # the dump keeps the whole reply


def test_prefix_writer_cannot_apply_an_edit_to_an_unshown_bank_id():
    """Prefix/validation must use the rendered memory slice as its action space.

    The full chronological bank is environment state, not privileged policy
    input.  An id omitted by retrieval remains unaddressable even if the model
    happens to guess it.
    """
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    sessions = [
        {"session_id": "s1", "turns": [
            {"speaker": "Alice", "text": "I like tea"},
            {"speaker": "Bob", "text": "I play chess"},
        ]},
        {"session_id": "s2", "turns": [
            {"speaker": "Alice", "text": "I bought coffee"},
        ]},
    ]
    replies = iter([
        _ops(
            {"op": "add", "text": "Alice likes tea", "source_span_ids": ["s1:1"]},
            {"op": "add", "text": "Bob plays chess", "source_span_ids": ["s1:2"]},
        ),
        # m1 exists in the hidden full bank but the second prompt exposes only m0.
        _ops({
            "op": "update", "id": "m1", "text": "Bob plays chess and poker",
            "source_span_ids": ["s2:1"],
        }),
    ])
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: str(text).split(),
        batch_decode=lambda responses, skip_special_tokens=True: responses,
    )
    trainer = SimpleNamespace(
        stream_sessions={"stream": sessions},
        actor_rollout_wg=SimpleNamespace(world_size=1),
        tokenizer=tokenizer,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 100,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=lambda *_args, **_kwargs: SimpleNamespace(
            batch={"responses": [next(replies)]}
        ),
    )

    def writer_messages(entries, _sessions, _budget, *, return_addressable_ids=False):
        shown_ids = ["m0"] if entries else []
        result = ([{"role": "user", "content": "write"}], len(shown_ids), False)
        return (*result, shown_ids) if return_addressable_ids else result

    trainer._writer_messages = writer_messages
    trainer._writer_transaction_text = MemSPRayTrainer._writer_transaction_text.__get__(trainer)
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    snapshots, _totals, records, _stats = run(0.6, 1)[0]

    final = snapshots["stream"][1]
    assert [entry["fact"] for entry in final] == ["Alice likes tea", "Bob plays chess"]
    assert records[1]["parse_diagnostics"]["contract_valid"] is False
    assert records[1]["parse_diagnostics"]["error"] == "unknown_target_id:m1"
    assert records[1]["apply_stats"]["applied"] == 0


def test_prefix_writer_checks_each_stream_against_its_own_memory():
    """2026-10-15: the target check used the last row's ids (another stream's memory), so a
    stream's DELETE of its own entry was dropped while the store had said it was applied."""
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    def session(sid, *texts):
        return {"session_id": sid, "turns": [{"speaker": "Ana", "text": text} for text in texts]}

    streams = {
        "a": [session("s1", "I like tea", "I play chess", "I run"), session("s2", "I stopped running")],
        "b": [session("s1", "I like coffee"), session("s2", "Hello")],
    }
    add = lambda text, span: {"op": "add", "text": text, "source_span_ids": [span]}  # noqa: E731
    batches = iter([
        [_ops(add("Ana likes tea", "s1:1"), add("Ana plays chess", "s1:2"), add("Ana runs", "s1:3")),
         _ops(add("Ana likes coffee", "s1:1"))],
        [_ops({"op": "delete", "id": "m3"}), _ops()],     # m3 exists in a's memory only
    ])
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: str(text).split(),
        batch_decode=lambda responses, skip_special_tokens=True: responses,
    )
    trainer = SimpleNamespace(
        stream_sessions=streams,
        actor_rollout_wg=SimpleNamespace(world_size=1),
        tokenizer=tokenizer,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 100,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=lambda *_args, **_kwargs: SimpleNamespace(
            batch={"responses": next(batches)}
        ),
    )

    def writer_messages(entries, _sessions, _budget, *, return_addressable_ids=False):
        shown_ids = [entry["id"] for entry in entries]
        result = ([{"role": "user", "content": "write"}], len(shown_ids), True)
        return (*result, shown_ids) if return_addressable_ids else result

    trainer._writer_messages = writer_messages
    trainer._writer_transaction_text = MemSPRayTrainer._writer_transaction_text.__get__(trainer)
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    snapshots, _totals, records, _stats = run(0.6, 1)[0]

    assert [entry["fact"] for entry in snapshots["a"][1]] == ["Ana likes tea", "Ana plays chess"]
    delete_record = next(r for r in records if r["stream_id"] == "a" and r["session_id"] == "s2")
    assert delete_record["parse_diagnostics"]["contract_valid"] is True
    assert delete_record["apply_stats"]["applied"] == 1


def test_an_information_block_the_writer_wrote_is_not_taken_for_the_store_answer():
    """The prompt names the tag, so the writer's reasoning can contain it: the reply is split at
    exactly the answers the rollout sent, never at the writer's own text."""
    first = _ops(ADD_CAT, ADD_LONG, ADD_ROWING)
    review = _review(first, budget=12)
    answer = writer_feedback_text(review)
    reply = (
        "<think>if something does not fit, the store answers inside <information>...</information></think>"
        + first + _answer(review)
        + "<think>the <information> said two were not applied</information> so free m1</think>"
        + _ops({"op": "delete", "id": "m1"}, ADD_ROWING)
    )
    exact = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=12,
                                      count_tokens=_count, feedback_texts=[answer])
    assert json.loads(exact) == {"operations": [ADD_CAT, {"op": "delete", "id": "m1"}, ADD_ROWING]}
    # splitting on the tag alone (archived batches without the rollout's log) loses the first transaction
    by_tag = merged_writer_transaction(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=12,
                                       count_tokens=_count)
    assert json.loads(by_tag) != json.loads(exact)
    with pytest.raises(ValueError, match="not in the decoded writer reply"):
        writer_attempts(reply, ["an answer the store never sent"])
    assert writer_attempts("<think>a</think>" + first, []) == [first]       # no answer sent: one transaction


def test_per_row_sampling_reaches_the_rollout_request(monkeypatch):
    """extra_info["row_sampling"] travels as its own column, like the store state."""
    import numpy as np
    from verl import DataProto

    import quarl.worker.rollout.sglang_rollout as module
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    _spec, batch = _writer_batch()
    batch.non_tensor_batch["extra_info"] = np.array(
        [{"index": 0, "row_sampling": json.dumps({"temperature": 0.6})}, {"index": 1}], dtype=object
    )
    seen = {}

    def generate_sequences(gen_batch):
        seen["batch"] = gen_batch
        rows = len(gen_batch.batch["input_ids"])
        return DataProto.from_dict(tensors={
            "responses": torch.ones((rows, 2), dtype=torch.long),
            "response_mask": torch.ones((rows, 2), dtype=torch.long),
        })

    trainer = object.__new__(MemSPRayTrainer)
    trainer.global_steps, trainer.writer_max_new_tokens, trainer.async_rollout_mode = 3, 64, False
    trainer.actor_rollout_wg = SimpleNamespace(generate_sequences=generate_sequences)
    trainer._generate_role_trajectories(batch, {}, phase="prefix_refresh", n=1, temperature=0.8)
    sent = seen["batch"]
    assert list(sent.non_tensor_batch["row_sampling"]) == [json.dumps({"temperature": 0.6}), None]
    assert "writer_env" not in sent.non_tensor_batch            # no row had a store state

    built = []

    def request(**fields):
        built.append(fields)
        return SimpleNamespace(request_id="r", loss_mask=fields["input_ids"], **{
            k: fields[k] for k in ("input_ids", "attention_mask", "position_ids")
        })

    monkeypatch.setattr(module, "QuarkAsyncRolloutRequest", request)
    rollout = object.__new__(module.QuarkSGLangRollout)
    rollout._tool_schemas, rollout._tool_map, rollout.interaction_map, rollout.pad_token_id = None, {}, {}, 0
    rollout.processing_class = None
    rollout.config = SimpleNamespace(
        prompt_length=16, response_length=8, max_model_len=64,
        multi_turn=SimpleNamespace(use_inference_chat_template=False, tokenization_sanity_check_mode="off"),
    )
    rollout._preprocess_prompt_to_async_rollout_requests(sent)
    assert built[0]["row_sampling"] == {"temperature": 0.6} and built[1]["row_sampling"] is None


# 2026-10-15: memsp.writer_prompt_style=budget (stage2_prompts.WRITER_BUDGET_*).
_QWEN3_TOKENIZER = (
    os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/hf_home/hub/"
    "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)


def _budget_example_blocks():
    import re

    import quarl.memsp.stage2_prompts as sp

    blocks = re.split(r"\nEXAMPLE \d+ — [^\n]*\n", sp.WRITER_BUDGET_EXAMPLES)[1:]
    assert len(blocks) == 3
    parsed = []
    for block in blocks:
        task = block.split("Input:\n", 1)[1].split("\nOutput", 1)[0]
        output = block.split("\nOutput", 1)[1].split(":\n", 1)[1]
        transactions = re.findall(r'^\{"operations":.*\}$', output, re.M)
        answers = re.findall(r"<information>\n(.*?)</information>", output, re.S)
        parsed.append({"task": task, "output": output, "transactions": transactions, "answers": answers})
    return parsed


def test_budget_writer_prompt_describes_the_environment_and_drops_the_atomic_rules(monkeypatch):
    import quarl.memsp.stage2_prompts as sp

    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "budget")
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_RETRIES", 1)
    monkeypatch.setattr(sp, "WRITER_REPLY_TOKEN_LIMIT", 12000)
    monkeypatch.setattr(sp, "WRITER_ENTRY_TOKEN_LIMIT", 512)
    system = sp.writer_ops_messages("TASK", system_prompt=sp.writer_system_prompt(2500))[0]["content"]
    for kept in ('"op":"add"', '"op":"update"', '"op":"delete"', "2500 tokens", "12000 tokens", "512",
                 "[recorded:", "<information>", "follow-up", "frees all its tokens",
                 "one event, plan or topic with all its details", "no other turn",
                 "Only the store writes <information>", "(3 June 2023)", "EXAMPLE 3"):
        assert kept in system, kept
    for dropped in ("LOSSLESS ATOMICITY", "Never bundle", "Exhaustively", "intended to hold many items",
                    "coverage check", "INDUCTION", "must cite all", "/no_think", "{budget}", "{{"):
        assert dropped not in system, dropped
    assert system.count("FICTIONAL WRITER EXAMPLES") == 1
    # the store sentence follows the retries setting; the data message is the MEMORY header
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_RETRIES", 0)
    assert "<information>" not in sp.writer_system_prompt(2500)
    task = sp.writer_task_prompt(budget=300, bank_tokens=120, bank_entries=4, shown_entries=4,
                                 memory="- [m1] CURRENT: x", sessions="S")
    assert task.startswith("MEMORY (4 entries, 120 of 300 tokens used, 40% full; room for this write: 180 tokens):")


def test_budget_writer_examples_render_like_the_live_environment():
    import quarl.memsp.stage2_prompts as sp

    blocks = _budget_example_blocks()
    for block in blocks:
        for transaction in block["transactions"]:
            ops, diagnostics = parse_ops(transaction, return_diagnostics=True)
            assert diagnostics["contract_valid"] and ops
        for answer in block["answers"]:                    # the store's own JSON shape
            assert set(json.loads(answer)) == {
                "result", "not_applied", "memory_tokens", "budget_tokens", "tokens_free", "mechanics",
            }
    # session headers carry the weekday exactly as render_sessions writes it
    assert "[Session s900 — Friday, 4:00 pm on 3 March, 2023]" in blocks[0]["task"]
    assert sp.session_date_with_weekday("11:00 am on 7 May, 2023").startswith("Sunday")
    assert sp.session_date_with_weekday("7:30 pm on 11 August, 2023").startswith("Friday")
    # the refusal example: one store answer, then a follow-up with its own reasoning
    assert len(blocks[2]["answers"]) == 1 and len(blocks[2]["transactions"]) == 2
    follow_up = blocks[2]["output"].split("</information>", 1)[1]
    assert follow_up.lstrip().startswith("<think>\n") and len(follow_up.split("</think>")[0].split()) > 30


def test_budget_writer_example_token_arithmetic_is_real():
    import os
    import re

    import quarl.memsp.stage2_prompts as sp

    if not os.path.isdir(_QWEN3_TOKENIZER):
        pytest.skip("Qwen3-8B tokenizer not on this machine")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_QWEN3_TOKENIZER)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    def memory_of(task):
        entries = []
        for line in task.split("\nNEW SESSION:")[0].splitlines()[1:]:
            match = re.match(r"- \[(m\d+)\] CURRENT: (.*) \[recorded: (.*)\]$", line)
            if match:
                entries.append({"id": match.group(1), "fact": match.group(2),
                                "source_sessions": [{"session_id": "s0", "timestamp": match.group(3)}],
                                "source_span_ids": ["s0:1"], "history": []})
        return entries

    def session_of(task):
        lines = task.split("NEW SESSION:\n", 1)[1].strip().splitlines()
        sid, timestamp = re.match(r"\[Session (s\d+) — \w+, (.*)\]$", lines[0]).groups()
        turns = [dict(zip(("speaker", "text"), re.match(r"\[span_id=s\d+:\d+\] (\w+): (.*)$", line).groups()))
                 for line in lines[1:]]
        return {"session_id": sid, "timestamp": timestamp, "turns": turns}

    old_style = sp.WRITER_PROMPT_STYLE
    try:
        sp.WRITER_PROMPT_STYLE = "budget"
        for block in _budget_example_blocks():
            entries, session = memory_of(block["task"]), session_of(block["task"])
            budget = int(re.search(r"of (\d+) tokens used", block["task"]).group(1))
            used = sum(count(entry["fact"]) for entry in entries)
            rendered = sp.writer_task_prompt(
                budget=budget, bank_tokens=used, bank_entries=len(entries), shown_entries=len(entries),
                memory=sp.render_memory(entries), sessions=sp.render_sessions([session]),
            )
            assert rendered.strip() == block["task"].strip()      # header numbers, memory, session
            carried, answers = [], []
            for transaction in block["transactions"]:
                review = review_writer_transaction(
                    transaction, entries=entries, sessions=[session], budget_tokens=budget,
                    count_tokens=count, carried_ops=carried,
                )
                carried = review["applied_ops"]
                if not review["ok"]:
                    answers.append(writer_feedback_text(review))
            assert answers == block["answers"]                    # byte-identical store answers
            final = sum(count(str(op.get("text", ""))) for op in carried if op["op"] != "delete")
            assert review["ok"] and final >= 0
            stated = re.search(r"memory (?:now )?holds (\d+) of (\d+) tokens", block["output"])
            if stated:
                assert (int(stated.group(1)), int(stated.group(2))) == (review["memory_tokens"], budget)
    finally:
        sp.WRITER_PROMPT_STYLE = old_style


# 2026-10-15: memsp.writer_prompt_style=full_v2 = the full rulebook with only the refusal guidance
# replaced, the "only the store writes <information>" sentence, Example 10, and one bullet dropped.
def _render_writer_system(style, retries=1):
    import quarl.memsp.stage2_prompts as sp

    old = (sp.WRITER_PROMPT_STYLE, sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT,
           sp.WRITER_ENTRY_TOKEN_LIMIT)
    try:
        sp.WRITER_PROMPT_STYLE, sp.WRITER_FEEDBACK_RETRIES = style, retries
        sp.WRITER_REPLY_TOKEN_LIMIT, sp.WRITER_ENTRY_TOKEN_LIMIT = 12000, 512
        messages = sp.writer_ops_messages("TASK", system_prompt=sp.writer_system_prompt(2500))
        task = sp.writer_task_prompt(budget=300, bank_tokens=120, bank_entries=4, shown_entries=4,
                                     memory="- [m1] CURRENT: x", sessions="S")
        return messages[0]["content"], task
    finally:
        (sp.WRITER_PROMPT_STYLE, sp.WRITER_FEEDBACK_RETRIES, sp.WRITER_REPLY_TOKEN_LIMIT,
         sp.WRITER_ENTRY_TOKEN_LIMIT) = old


def test_full_v2_changes_only_the_refusal_guidance_the_store_sentence_one_bullet_and_example_10():
    import quarl.memsp.stage2_prompts as sp

    full, full_task = _render_writer_system("full")
    v2, v2_task = _render_writer_system("full_v2")
    assert full_task == v2_task                                       # same data message
    old_refusal = ("An operation that was not applied stays unapplied unless the follow-up\n"
                   "  contains it again. ")
    assert old_refusal in full and old_refusal not in v2
    assert sp._FULL_V2_DROPPED_BULLET in full and sp._FULL_V2_DROPPED_BULLET not in v2
    for added in ("The follow-up needs only the operations that are not applied yet",
                  "DELETE an entry that is no longer worth its", "fold the refused fact into the entry it belongs to",
                  "sent again unchanged, without making room, is refused again",
                  "The room needed is the refused operations' `tokens_needed` minus the",
                  "Only the store writes <information> blocks; never write one yourself",
                  "EXAMPLE 10 — A REFUSED OPERATION"):
        assert added in v2 and added not in full, added
    # nothing else differs: undo the three changes and the texts are identical
    start = v2.index("  applied a second time. The follow-up needs")
    end = v2.index("Its UPDATE and DELETE ids are ids of the displayed memory.")
    undone = v2[:start] + "  applied a second time. " + old_refusal + v2[end:]
    undone = undone.replace(sp.WRITER_FULL_V2_REFUSAL_EXAMPLE + "\n\n", "")
    # 2026-10-16: the bullet's id rule is kept (stated nowhere else)
    assert sp._FULL_V2_KEPT_ID_RULE in v2
    restored = full.replace(sp._FULL_V2_DROPPED_BULLET, sp._FULL_V2_KEPT_ID_RULE)
    assert undone == restored
    # no store answers -> no refusal example and no feedback text, exactly like full
    full_off, _ = _render_writer_system("full", retries=0)
    v2_off, _ = _render_writer_system("full_v2", retries=0)
    assert "EXAMPLE 10" not in v2_off and v2_off == full_off.replace(
        sp._FULL_V2_DROPPED_BULLET, sp._FULL_V2_KEPT_ID_RULE
    )
    assert "/no_think" not in v2


def test_full_v2_refusal_example_renders_like_the_live_store_with_real_token_counts():
    import os
    import re

    import quarl.memsp.stage2_prompts as sp

    example = sp.WRITER_FULL_V2_REFUSAL_EXAMPLE
    task = example.split("Input:\n", 1)[1].split("\nOutput", 1)[0]
    memory_block = task.split("RETRIEVED EXISTING MEMORY WORKING SET:\n", 1)[1].split("\nNEW SESSION(S):", 1)[0]
    entries = []
    for line in memory_block.splitlines():
        ident, fact, when = re.match(r"- \[(m\d+)\] CURRENT: (.*) \[recorded: (.*)\]$", line).groups()
        entries.append({"id": ident, "fact": fact, "source_sessions": [{"session_id": "s880", "timestamp": when}],
                        "source_span_ids": ["s880:1"], "history": []})
    assert sp.render_memory(entries) == memory_block                  # live memory rendering
    lines = task.split("NEW SESSION(S):\n", 1)[1].strip().splitlines()
    sid, timestamp = re.match(r"\[Session (s\d+) — \w+, (.*)\]$", lines[0]).groups()
    session = {"session_id": sid, "timestamp": timestamp, "turns": [
        dict(zip(("speaker", "text"), re.match(r"\[span_id=s\d+:\d+\] (\w+): (.*)$", line).groups()))
        for line in lines[1:]]}
    assert sp.render_sessions([session]) == "\n".join(lines)          # live session rendering (weekday)
    output = example.split("\nOutput", 1)[1].split(":\n", 1)[1]
    transactions = re.findall(r'^\{"operations":.*\}$', output, re.M)
    answers = re.findall(r"<information>\n(.*?)</information>", output, re.S)
    assert len(transactions) == 2 and len(answers) == 1
    # rollout insertion; the follow-up transaction comes right after the answer, as in live replies
    assert "\n<information>\n" in output and '</information>\n\n{"operations":' in output
    assert "<think>" not in example
    if not os.path.isdir(_QWEN3_TOKENIZER):
        pytest.skip("Qwen3-8B tokenizer not on this machine")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_QWEN3_TOKENIZER)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    used = sum(count(entry["fact"]) for entry in entries)
    budget = int(re.search(r"of (\d+) tokens already used", task).group(1))
    room, pct = sp.writer_room_for_write(budget, used)
    assert task.startswith(
        f"CURRENT BANK STATUS: {used} of {budget} tokens already used ({pct}% full); "
        f"room for this write: {room} tokens ({len(entries)} entries total; {len(entries)} shown)."
    )
    carried, sent = [], []
    for transaction in transactions:
        review = review_writer_transaction(transaction, entries=entries, sessions=[session],
                                           budget_tokens=budget, count_tokens=count, carried_ops=carried)
        carried = review["applied_ops"]
        if not review["ok"]:
            sent.append(writer_feedback_text(review))
    assert sent == answers and review["ok"]
    assert f"the memory holds {review['memory_tokens']} of {budget} tokens" in output
    # the follow-up needed the fold: the refused ADD alone would not fit even after the delete
    refused = json.loads(transactions[0])["operations"][1]
    freed = count(next(e["fact"] for e in entries if e["id"] == "m6"))
    assert count(refused["text"]) > json.loads(answers[0])["tokens_free"] + freed


# 2026-10-16: full_v3 = full_v2 minus the two rule sentences that prescribed conversation-style entries;
# full_v3_dated = full_v3 whose examples follow the rulebook's own TIME rule (date added next to time words).
def test_full_v3_replaces_only_the_conversation_style_sentences():
    import quarl.memsp.stage2_prompts as sp

    v2, task_v2 = _render_writer_system("full_v2")
    v3, task_v3 = _render_writer_system("full_v3")
    assert task_v2 == task_v3
    for old, new in sp._FULL_V3_RULE_EDITS:
        assert old in v2 and old not in v3 and new in v3
    undone = v3
    for old, new in sp._FULL_V3_RULE_EDITS:
        undone = undone.replace(new, old)
    assert undone == v2                                              # nothing else changed
    for gone in ("Store those", "only pure greetings", "almost never stored", "support,\n  intention"):
        assert gone not in v3
    assert "shared a photo is not content" in v3 and "on their own are not content" in v3
    # the date rules, the JSON contract and full_v2's refusal guidance are all still there
    for kept in ("TIME IS ANSWER-BEARING", "DATES IN AN UPDATE", "OUTPUT CONTRACT", "EXAMPLE 10",
                 "The room needed is the refused operations' `tokens_needed` minus the"):
        assert kept in v3


def test_full_v3_dated_examples_add_the_date_next_to_every_relative_time():
    import datetime as dt
    import re

    import quarl.memsp.stage2_prompts as sp

    v3, _ = _render_writer_system("full_v3")
    dated, _ = _render_writer_system("full_v3_dated")
    undone = dated
    for old, new in sp._FULL_V3_DATED_EXAMPLE_EDITS:
        assert dated.count(new) == 1
        undone = undone.replace(new, old)
    assert undone == v3                                              # only the example edits
    examples = dated.split("FICTIONAL WRITER EXAMPLES", 1)[1]
    relative = re.compile(r"\b(yesterday|last (week|month|sunday|friday|saturday)|this week|ten years ago)\b", re.I)
    entries = re.findall(r'"text":"([^"]*)"', examples) + re.findall(r"CURRENT: (.*?) \[recorded", examples)
    timed = [text for text in entries if relative.search(text)]
    assert len(timed) >= 10
    assert all(re.search(r"\((the week of |around )?(\d{1,2} )?[A-Z][a-z]+ ?\d{4}\)|\(around \d{4}\)", text)
               for text in timed), [text for text in timed if "(" not in text]
    # every example session header carries the weekday exactly as the live render_sessions does
    for header in re.findall(r"\[Session s9\d\d — ([^\]]*)\]", examples):
        weekday, stamp = header.split(", ", 1)
        assert sp.session_date_with_weekday(stamp) == header, header
    # the resolved dates are the dates the time words name, counted from each session's date
    expected = {"last Sunday (9 May 2021)": ("10 May 2021", -1), "yesterday (2 March 2023)": ("3 March 2023", -1),
                "yesterday (8 August 2023)": ("9 August 2023", -1), "last Friday (4 August 2023)": ("9 August 2023", -5),
                "last Sunday (24 September 2023)": ("30 September 2023", -6),
                "last Sunday (25 February 2024)": ("3 March 2024", -7),
                "yesterday (20 March 2024)": ("21 March 2024", -1)}
    for phrase, (session, offset) in expected.items():
        assert phrase in examples
        said = dt.datetime.strptime(session, "%d %B %Y")
        named = dt.datetime.strptime(phrase.split("(")[1].rstrip(")"), "%d %B %Y")
        assert (named - said).days == offset, phrase


def test_full_v3_all_also_stops_demonstrating_the_shared_a_photo_phrase():
    import quarl.memsp.stage2_prompts as sp

    dated, _ = _render_writer_system("full_v3_dated")
    every, _ = _render_writer_system("full_v3_all")
    undone = every
    for old, new in sp._FULL_V3_PHOTO_RULE_EDITS + sp._FULL_V3_PHOTO_EXAMPLE_EDITS:
        assert old in dated and every.count(new) == 1
        undone = undone.replace(new, old)
    assert undone == dated                                           # only the photo phrasing changed
    # the rule statements stay; no demonstration writes "shared a photo" / "photo ... was shared" any more
    assert 'Never write an entry whose whole content is "X shared a photo of ..."' in every
    assert "; she shared a photo of\n  Pim" not in every and "gym equipment was shared" not in every
    assert "her shared photo shows" not in every


# ---- 2026-10-17: memsp.writer_feedback_turn=new_turn. The assistant turn ends after the
# ---- transaction, the store's answer (the same text) is a new loss-masked user message, and the
# ---- follow-up is a new assistant turn opened by the ordinary generation prompt. Inline unchanged.

def _quark_qwen3_tokenizer():
    import os

    if not os.path.isdir(_QWEN3_TOKENIZER):
        pytest.skip("Qwen3-8B tokenizer not on this machine")
    from transformers import AutoTokenizer

    from quarl.utils.chat_template import QuarkChatTemplate as Q
    from quarl.utils.patch.chat_template import switch_apply_chat_template

    return switch_apply_chat_template(AutoTokenizer.from_pretrained(_QWEN3_TOKENIZER), Q.apply_chat_template)


def _drive_writer_rollout(env, replies, response_length=3000):
    """The rollout loop with a scripted engine and a real request (Qwen3 tokenizer, qwen3_think)."""
    import asyncio

    from verl.workers.rollout.schemas import AsyncRolloutRequestStateEnum

    from quarl.worker.rollout.schema import QuarkAsyncRolloutRequest
    from quarl.worker.rollout.sglang_rollout import QuarkSGLangRollout

    tokenizer = _quark_qwen3_tokenizer()
    seen = []

    async def engine_call(req, sampling_params, image_data=None):
        prompt_ids = req.get_generation_prompt_ids(tokenizer)          # what the engine is given
        seen.append((tokenizer.decode(prompt_ids), int(sampling_params["max_new_tokens"])))
        return {"text": replies[len(seen) - 1], "meta_info": {"finish_reason": {"type": "stop"}}}

    async def pending(_req):
        return None

    rollout = object.__new__(QuarkSGLangRollout)
    rollout._tp_rank = 0
    rollout.sampling_params = {"temperature": 1.0, "max_new_tokens": response_length}
    rollout.config = SimpleNamespace(
        response_length=response_length, max_model_len=8192,
        multi_turn=SimpleNamespace(max_assistant_turns=4, max_user_turns=0),
    )
    rollout._function_call_parser, rollout.interaction_map, rollout._tool_map = None, {}, {}
    rollout.processing_class = tokenizer
    rollout._handle_pending_state, rollout._handle_engine_call = pending, engine_call
    request = QuarkAsyncRolloutRequest(
        batch_data_id=0, rollout_offset=0, request_id="r", state=AsyncRolloutRequestStateEnum.PENDING,
        messages=[{"role": "system", "content": "You keep a memory."}, {"role": "user", "content": "TASK"}],
        tool_schemas=None, tools_kwargs={}, interaction_kwargs={}, input_ids=None, prompt_ids=None,
        response_ids=None, attention_mask=None, prompt_attention_mask=None, position_ids=None,
        prompt_position_ids=None, response_attention_mask=None, response_position_ids=None,
        response_loss_mask=None, reward_scores={}, max_prompt_len=4096, max_response_len=response_length,
        max_model_len=8192, use_inference_chat_template=False, tokenization_sanity_check_mode="disable",
        processing_class=tokenizer, writer_env=env, writer_env_log=[],
    )
    done = asyncio.run(rollout._async_rollout_a_request(request, do_sample=True))
    return tokenizer, done, seen


def _qwen3_env(feedback_turn=None):
    env = _env(retries=1, budget=200, min_retry=20)
    if feedback_turn:
        env["feedback_turn"] = feedback_turn
    return env


FIRST_REPLY = "<think>\nAdd the cat; m9 is old.\n</think>\n\n" + _ops(ADD_CAT, {"op": "delete", "id": "m9"})
SECOND_REPLY = "<think>\nThere is no m9; nothing else to do.\n</think>\n\n" + _ops({"op": "delete", "id": "m1"})


def test_new_turn_answer_is_a_new_masked_user_turn_and_the_follow_up_a_new_assistant_turn():
    from quarl.utils.chat_template import QuarkChatTemplate as Q
    from quarl.memsp.writer_env import writer_feedback_texts

    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        tokenizer, done, seen = _drive_writer_rollout(_qwen3_env("new_turn"), [FIRST_REPLY, SECOND_REPLY])
        event = done.writer_env_log[0]
        feedback = writer_feedback_texts(done.writer_env_log)[0]
        assert event["feedback_sent"] and event["feedback_turn"] == "new_turn" and len(seen) == 2
        frame = (f"<|im_end|>\n<|im_start|>user\n<information>\n{feedback}</information><|im_end|>\n"
                 "<|im_start|>assistant\n")
        # the follow-up is generated after a fresh assistant header; nothing is prefilled
        assert seen[1][0].endswith(FIRST_REPLY + frame)
        assert [m.role for m in done.messages] == ["system", "user", "assistant", "user", "assistant"]
        assert done.messages[3].content == f"<information>\n{feedback}</information>"
        # the tokens are exactly the full rendering of the messages (log-probs see what generation saw)
        full = tokenizer(text=[Q.apply_chat_template([m.model_dump() for m in done.messages])],
                         return_tensors="pt")["input_ids"]
        assert torch.equal(done.input_ids.cpu(), full)
        response, mask = done.response_ids[0], done.response_loss_mask[0].bool()
        assert tokenizer.decode(response[mask]) == FIRST_REPLY + SECOND_REPLY     # trained: the two turns
        assert tokenizer.decode(response[~mask]) == frame                          # masked: the environment
        # the allowance is exact: the follow-up's cap ends the response at the row's cap
        assert event["feedback_token_allowance"] == int((~mask).sum())
        used = len(tokenizer.encode(FIRST_REPLY, add_special_tokens=False))
        assert seen[1][1] == event["response_tokens_remaining"] == 3000 - used - int((~mask).sum())
        # the trainer's decode splits back into the two transactions, with or without the log
        for decoded in (tokenizer.decode(response, skip_special_tokens=True), tokenizer.decode(response)):
            expected = [_ops(ADD_CAT, {"op": "delete", "id": "m9"}), _ops({"op": "delete", "id": "m1"})]
            assert writer_attempts(decoded, [feedback]) == expected
            assert writer_attempts(decoded) == expected
            merged = merged_writer_transaction(decoded, entries=ENTRIES, sessions=[SESSION], budget_tokens=200,
                                               count_tokens=_count, feedback_texts=[feedback])
            assert json.loads(merged)["operations"] == [ADD_CAT, {"op": "delete", "id": "m1"}]
    finally:
        Q.set_template(previous)


def test_inline_answer_is_unchanged_by_the_switch():
    from quarl.utils.chat_template import QuarkChatTemplate as Q
    from quarl.memsp.writer_env import writer_feedback_texts

    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        for env in (_qwen3_env(), _qwen3_env("inline")):
            tokenizer, done, seen = _drive_writer_rollout(env, [FIRST_REPLY, SECOND_REPLY])
            feedback = writer_feedback_texts(done.writer_env_log)[0]
            assert "feedback_turn" not in done.writer_env_log[0]
            # as in the live trajectories ("}]}<information>"): the template's leading newline merges
            # into the base conversation's last token and is sliced off with it
            inline = f"<information>\n{feedback}</information>\n\n"
            assert seen[1][0].endswith(FIRST_REPLY + inline)
            assert [m.role for m in done.messages] == ["system", "user", "assistant", "tool", "assistant"]
            response, mask = done.response_ids[0], done.response_loss_mask[0].bool()
            assert tokenizer.decode(response[~mask]) == inline
            used = len(tokenizer.encode(FIRST_REPLY, add_special_tokens=False))
            allowance = len(tokenizer.encode(feedback, add_special_tokens=False)) + 16
            assert seen[1][1] == 3000 - used - allowance                      # the old allowance
    finally:
        Q.set_template(previous)


def test_new_turn_frames_are_removed_only_around_a_store_answer():
    answer = "{\"result\": \"applied 0 of 1 operations\"}"
    first, second = _ops(ADD_CAT), _ops({"op": "delete", "id": "m1"})
    skipped = f"<think>a</think>{first}\nuser\n<information>\n{answer}</information>\nassistant\n<think>b</think>{second}"
    assert writer_attempts(skipped) == [first, second]
    assert writer_attempts(skipped, [answer]) == [first, second]
    # a writer that stopped right after the answer: no follow-up transaction
    assert writer_attempts(f"{first}\nuser\n<information>\n{answer}</information>\nassistant\n", [answer]) == [first]
    # inline: the answer is followed by a blank line, never by an assistant header; nothing is stripped
    inline = f"{first}\nuser\n<information>\n{answer}</information>\n\nassistant\n{second}"
    assert writer_attempts(inline, [answer])[1] == f"assistant\n{second}"


def test_environment_turn_needs_a_template_that_closes_turns():
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        assert Q.environment_turn("X") == "<|im_end|>\n<|im_start|>user\nX<|im_end|>\n"
        Q.set_template("default")
        with pytest.raises(ValueError, match="does not close turns"):
            Q.environment_turn("X")
    finally:
        Q.set_template(previous)


def test_trainer_sends_the_feedback_form_only_when_it_is_not_inline():
    from quarl.memsp.writer_env import writer_feedback_turn
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

    trainer = object.__new__(MemSPRayTrainer)
    trainer.writer_feedback_retries = 1
    trainer.dense_entry_max_tokens, trainer._dense_entry_tokenizer = None, None
    inline = json.loads(trainer._writer_env_spec(ENTRIES, [SESSION], 300))
    trainer.writer_feedback_turn = "inline"
    assert json.loads(trainer._writer_env_spec(ENTRIES, [SESSION], 300)) == inline
    assert "feedback_turn" not in inline and writer_feedback_turn(inline) == "inline"
    trainer.writer_feedback_turn = "new_turn"
    spec = json.loads(trainer._writer_env_spec(ENTRIES, [SESSION], 300))
    assert writer_feedback_turn(spec) == "new_turn" and {**spec, "feedback_turn": None} == {**inline, "feedback_turn": None}
    with pytest.raises(ValueError, match="feedback_turn"):
        writer_feedback_turn({"feedback_turn": "user"})


def test_new_turn_prompt_states_the_new_turn_and_changes_nothing_else(monkeypatch):
    import quarl.memsp.stage2_prompts as sp

    for style in ("full_v3_all", "full", "protocol", "budget"):
        inline, task = _render_writer_system(style)
        monkeypatch.setattr(sp, "WRITER_FEEDBACK_TURN", "new_turn")
        new, new_task = _render_writer_system(style)
        monkeypatch.setattr(sp, "WRITER_FEEDBACK_TURN", "inline")
        assert task == new_task and inline != new
        undone = new
        if style in ("full_v3_all", "budget"):                         # the refusal example
            source = sp.WRITER_FULL_V2_REFUSAL_EXAMPLE if style == "full_v3_all" else sp.WRITER_BUDGET_EXAMPLES
            converted = sp._apply_edits(source, sp._NEW_TURN_EXAMPLE_EDITS, "test")
            assert undone.count(converted) == 1
            undone = undone.replace(converted, source)
        edits = (sp._NEW_TURN_BUDGET_ANSWER_EDITS if style == "budget" else sp._NEW_TURN_CONTRACT_EDITS)
        for old, replacement in edits:
            assert new.count(replacement) == 1, (style, replacement)
            undone = undone.replace(replacement, old)
        assert undone.replace("once per write", "once per reply") == inline, style
        assert "continue your reply" not in new and "/no_think" not in new
    # Example 10 under new_turn: the same two transactions and the same store answer, the answer as
    # its own message and the follow-up as the next reply's output
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_TURN", "new_turn")
    example = sp.writer_refusal_example()
    assert "The store's answer, a new message:\n<information>\n" in example
    assert '</information>\nOutput (the reply to the store\'s message):\n{"operations":' in example
    import re

    inline_example = sp.WRITER_FULL_V2_REFUSAL_EXAMPLE
    for pattern, flags in ((r'^\{"operations":.*\}$', re.M), (r"<information>\n.*?</information>", re.S)):
        found = re.findall(pattern, example, flags)
        assert found == re.findall(pattern, inline_example, flags) and len(found) in (1, 2)
