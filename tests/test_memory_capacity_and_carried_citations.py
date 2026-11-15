"""Fixed capacity (E1) and memory-id citations (E2), deep_dive_20261018.

E1: the budget ``base + ratio x intake`` gave every session its own room, so consolidation never
paid; ``PREFIX_BUDGET_CAP`` turns it into a fixed capacity, min(base + ratio x intake, cap).
E2: every ADD/UPDATE had to cite a turn of the session being written, so merging or shortening
OLD entries could not be expressed and an UPDATE re-dated what it kept. With memory citations an
ADD/UPDATE may cite the id of a shown entry; the store resolves it to that entry's turns and dates.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import quarl.memsp.stage2_prompts as sp
from quarl.memsp.memory_budget import memory_budget_tokens
from quarl.memsp.stage2_prompts import (
    apply_ops_locally,
    attach_provenance,
    carried_memory_ids,
    drop_invalid_provenance_ops,
    parse_ops,
    solver_view,
)
from quarl.memsp.writer_critic import question_affected_by_write
from quarl.memsp.writer_env import merged_writer_transaction, review_writer_transaction

ROOT = Path(__file__).resolve().parents[1]


def words(text):
    return len(str(text).split())


OLD_A = {
    "id": "m3", "fact": "Noor hikes Larkspur Trail every Sunday morning",
    "source_span_ids": ["s2:4"],
    "source_sessions": [{"session_id": "s2", "timestamp": "9:00 am on 2 July, 2023"}],
}
OLD_B = {
    "id": "m7", "fact": "Noor enjoys going hiking on Sunday mornings and goes almost every week",
    "source_span_ids": ["s5:1"],
    "source_sessions": [{"session_id": "s5", "timestamp": "6:00 pm on 14 July, 2023"}],
}
SESSION = {
    "session_id": "s9", "timestamp": "7:30 pm on 11 August, 2023",
    "turns": [{"speaker": "Noor", "text": "I adopted a kitten named Fig."}, {"speaker": "Dana", "text": "Nice!"}],
}


# ---- E1: fixed capacity -------------------------------------------------------------------

def test_cap_bounds_the_ratio_budget():
    sessions = [{"session_id": f"s{i}", "timestamp": "t", "turns": [{"speaker": "A", "text": "word " * 200}]}
                for i in range(1, 11)]
    uncapped = [memory_budget_tokens(sessions, n, ratio=0.4, base=150, count_tokens=words) for n in range(1, 11)]
    capped = [memory_budget_tokens(sessions, n, ratio=0.4, base=150, count_tokens=words, cap=500)
              for n in range(1, 11)]
    assert uncapped == sorted(uncapped) and uncapped[-1] > 500
    assert capped == [min(500, value) for value in uncapped]
    assert capped[-1] == 500


def test_cap_knob_reaches_the_trainer_and_defaults_off():
    train = (ROOT / "examples/memsp/train_s4_scratch.sh").read_text()
    recipe = (ROOT / "examples/memsp/recipe_multisession.env").read_text()
    assert "PREFIX_BUDGET_CAP=${PREFIX_BUDGET_CAP:-0}" in train
    assert "memsp.prefix_refresh.budget_cap=${PREFIX_BUDGET_CAP} \\" in train
    assert "export PREFIX_BUDGET_CAP=${PREFIX_BUDGET_CAP:-0}" in recipe
    config = (ROOT / "quarl/config/rl_config.yaml").read_text()
    assert re.search(r"^\s*budget_cap:\s*0\b", config, re.M)
    trainer = (ROOT / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    # the code default agrees with the config (it was 4096, a silent cap for a config without the key)
    assert 'self.prefix_budget_cap = int(refresh_cfg.get("budget_cap", 0))' in trainer


# ---- E2: parsing and provenance ------------------------------------------------------------

def test_memory_ids_are_citations_only_when_enabled():
    text = json.dumps({"operations": [
        {"op": "update", "id": "m3", "text": "Noor hikes Larkspur Trail almost every Sunday morning",
         "source_span_ids": ["m3", "m7"]},
        {"op": "delete", "id": "m7"},
    ]})
    off, off_diag = parse_ops(text, return_diagnostics=True)
    assert [op["op"] for op in off] == ["delete"] and not off_diag["contract_valid"]
    on, on_diag = parse_ops(text, return_diagnostics=True, memory_citations=True)
    assert [op["op"] for op in on] == ["update", "delete"] and on_diag["contract_valid"]
    assert carried_memory_ids(on[0]) == ["m3", "m7"]


def test_unknown_or_unshown_memory_ids_are_dropped():
    ops = [
        {"op": "add", "text": "a", "source_span_ids": ["m3"]},
        {"op": "add", "text": "b", "source_span_ids": ["m99"]},
        {"op": "add", "text": "c", "source_span_ids": ["s9:1", "m7"]},
    ]
    kept, dropped = drop_invalid_provenance_ops(ops, [SESSION])
    assert kept == [] and len(dropped) == 3  # without the memory no memory id is a citation
    kept, dropped = drop_invalid_provenance_ops(ops, [SESSION], [OLD_A, OLD_B])
    assert [op["text"] for op in kept] == ["a", "c"] and [op["text"] for op in dropped] == ["b"]


def test_a_carried_id_keeps_the_turns_and_dates_it_was_said_at():
    op = attach_provenance(
        {"op": "update", "id": "m3", "text": "Noor hikes Larkspur Trail almost every Sunday morning; "
         "she adopted a kitten named Fig", "source_span_ids": ["m7", "s9:1", "m3"]},
        [SESSION], [OLD_A, OLD_B],
    )
    assert op["source_span_ids"] == ["s9:1", "s5:1", "s2:4"]
    assert [s["session_id"] for s in op["source_sessions"]] == ["s2", "s5", "s9"]  # earlier first
    assert not any(re.fullmatch(r"m\d+", span) for span in op["source_span_ids"])  # turns only
    with pytest.raises(ValueError):
        attach_provenance({"op": "add", "text": "x", "source_span_ids": ["m7"]}, [SESSION])


def test_merge_of_old_entries_frees_room_under_a_binding_cap_and_keeps_both_dates():
    """The consolidation the rulebook asked for, expressible at last: no NEW SESSION span needed."""
    entries = [dict(OLD_A), dict(OLD_B)]
    bank_words = sum(words(e["fact"]) for e in entries)
    ops = [
        {"op": "update", "id": "m3", "text": "Noor hikes Larkspur Trail almost every Sunday morning",
         "source_span_ids": ["m3", "m7"]},
        {"op": "delete", "id": "m7"},
        {"op": "add", "text": "Noor adopted a kitten named Fig", "source_span_ids": ["s9:1"]},
    ]
    kept, dropped = drop_invalid_provenance_ops(ops, [SESSION], entries)
    assert not dropped
    staged = [attach_provenance(op, [SESSION], entries) for op in kept]
    # the cap binds: the ADD alone would not fit on top of the two old entries
    budget = bank_words + 2
    assert words(ops[2]["text"]) > budget - bank_words
    bank, _next, stats = apply_ops_locally(entries, staged, budget, 7, count_tokens=words)
    assert stats["applied"] == 3 and stats["skipped_budget"] == 0 and stats["freed_tokens"] > 0
    merged = next(e for e in bank if e["id"] == "m3")
    assert set(merged["source_span_ids"]) == {"s2:4", "s5:1"}
    view = solver_view(merged, view="last")
    assert "2 July, 2023" in view and "14 July, 2023" in view
    # question_delta still sees the merge as touching both facts' questions
    for evidence in (["s2:4"], ["s5:1"]):
        assert question_affected_by_write(
            {"evidence_ids": evidence}, session_span_ids={"s9:1", "s9:2"},
            pre_memory=entries, post_memory=bank,
        )


# ---- E2: the store the rollout worker runs ---------------------------------------------------

def _review(attempt, **kwargs):
    return review_writer_transaction(
        attempt, entries=[dict(OLD_A), dict(OLD_B)], sessions=[SESSION], budget_tokens=1000,
        count_tokens=words, next_id=7, **kwargs,
    )


def test_store_review_applies_carried_ids_only_with_the_switch_and_explains_refusals():
    attempt = json.dumps({"operations": [
        {"op": "update", "id": "m3", "text": "Noor hikes Larkspur Trail almost every Sunday morning",
         "source_span_ids": ["m3", "m7"]},
        {"op": "delete", "id": "m7"},
    ]})
    off = _review(attempt)
    assert off["applied"] == 1 and len(off["not_applied"]) == 1  # the update is an invalid item
    on = _review(attempt, memory_citations=True, addressable_ids=["m3", "m7"])
    assert on["ok"] and on["applied"] == 2
    hidden = _review(attempt, memory_citations=True, addressable_ids=["m3"])
    reasons = " ".join(item["reason"] for item in hidden["not_applied"])
    assert "memory entry shown for this write" in reasons


def test_merged_transaction_keeps_carried_ids_for_the_trainer_parse():
    first = json.dumps({"operations": [
        {"op": "update", "id": "m3", "text": "Noor hikes Larkspur Trail almost every Sunday morning",
         "source_span_ids": ["m3", "m7"]},
        {"op": "add", "text": "word " * 2000, "source_span_ids": ["s9:1"]},
    ]})
    follow = json.dumps({"operations": [{"op": "delete", "id": "m7"}]})
    review = _review(first, memory_citations=True, addressable_ids=["m3", "m7"])
    from quarl.memsp.writer_env import writer_feedback_text, writer_store_message
    reply = first + writer_store_message(writer_feedback_text(review)) + follow
    text = merged_writer_transaction(
        reply, entries=[dict(OLD_A), dict(OLD_B)], sessions=[SESSION], budget_tokens=1000,
        count_tokens=words, next_id=7, addressable_ids=["m3", "m7"],
        feedback_texts=[writer_feedback_text(review)], memory_citations=True,
    )
    ops = parse_ops(text, memory_citations=True)
    assert ops[0]["source_span_ids"] == ["m3", "m7"] and ops[-1] == {"op": "delete", "id": "m7"}


def test_rollout_worker_and_trainer_carry_the_switch_explicitly():
    """Module flags set in the trainer do not reach the rollout worker process: the switch
    travels in the request's writer_env payload (ms19's writer feedback was inert that way)."""
    rollout = (ROOT / "quarl/worker/rollout/sglang_rollout.py").read_text()
    assert 'memory_citations=bool(env.get("memory_citations", False))' in rollout
    from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer
    stub = SimpleNamespace(writer_feedback_retries=1, writer_feedback_turn="inline", writer_memory_citations=True)
    spec = json.loads(MemSPRayTrainer._writer_env_spec(stub, [dict(OLD_A)], [SESSION], 100, addressable_ids=["m3"]))
    assert spec["memory_citations"] is True
    stub.writer_memory_citations = False
    spec = json.loads(MemSPRayTrainer._writer_env_spec(stub, [dict(OLD_A)], [SESSION], 100, addressable_ids=["m3"]))
    assert "memory_citations" not in spec  # rows without the switch carry exactly what they did before
    train = (ROOT / "examples/memsp/train_s4_scratch.sh").read_text()
    assert "memsp.writer_memory_citations=${WRITER_MEMORY_CITATIONS:-false} \\" in train


def test_parse_and_validate_accepts_addressable_ids_with_the_switch():
    from quarl.trainer.ppo.memsp_ray_trainer import parse_and_validate_writer_operations
    text = json.dumps({"operations": [
        {"op": "update", "id": "m3", "text": "merged", "source_span_ids": ["m3", "m7"]},
    ]})
    _ops, off = parse_and_validate_writer_operations(
        text, allowed_source_span_ids=["s9:1"], addressable_memory_ids=["m3", "m7"],
    )
    assert not off["contract_valid"]
    ops, on = parse_and_validate_writer_operations(
        text, allowed_source_span_ids=["s9:1"], addressable_memory_ids=["m3", "m7"], memory_citations=True,
    )
    assert on["contract_valid"] and len(ops) == 1
    _ops, hidden = parse_and_validate_writer_operations(
        text, allowed_source_span_ids=["s9:1"], addressable_memory_ids=["m3"], memory_citations=True,
    )
    assert not hidden["contract_valid"]


# ---- E2: the rulebook says what the store does -----------------------------------------------

@pytest.mark.parametrize("style", ["full", "full_v2", "full_v3", "full_v3_dated", "full_v3_all"])
def test_rulebook_wording_follows_the_switch(style, monkeypatch):
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", style)
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_RETRIES", 1)
    monkeypatch.setattr(sp, "WRITER_MEMORY_CITATIONS", False)
    off = sp.writer_ops_messages("x", system_prompt=sp.writer_system_prompt(500))[0]["content"]
    assert "can never be citations" in off and '"m8","s903:4"' not in off
    monkeypatch.setattr(sp, "WRITER_MEMORY_CITATIONS", True)
    on = sp.writer_ops_messages("x", system_prompt=sp.writer_system_prompt(500))[0]["content"]
    assert "can never be citations" not in on
    assert "citing its own id and the" in on and "neither a NEW SESSION span_id nor a displayed memory id" in on
    if style != "full":  # the refusal example (full_v2 styles with store feedback) demonstrates it
        assert '"source_span_ids":["m8","s903:4"]' in on and '"source_span_ids":["m2","s903:1","s903:3"]' in on


@pytest.mark.parametrize("style", ["protocol", "budget"])
def test_switch_refuses_rulebooks_it_has_no_wording_for(style, monkeypatch):
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", style)
    monkeypatch.setattr(sp, "WRITER_MEMORY_CITATIONS", True)
    with pytest.raises(ValueError):
        sp.writer_ops_messages("x", system_prompt="s")


def test_frozen_bank_is_seeded_without_the_solver_runs_budget():
    """A frozen bank (VALIDATION_FIXED_MEMORY_PATH) was built under its own run's budget and is only
    read; seeding it under the solver run's smaller budget refused it (n3's 0.40 bank in n1's 0.25 run)."""
    trainer = (ROOT / "quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    seed = trainer.index('seed_entries = [entry_to_add_seed_op(entry) for entry in entries]')
    window = trainer[seed - 1200:seed]
    assert 'elif getattr(self, "validation_fixed_memory_path", None):' in window
    assert window.rstrip().endswith("budget = max(budget, 10_000_000)")


@pytest.mark.parametrize("env, writer, solver", [
    ({}, "0.8", "1.0"),                                             # training temperatures by default
    ({"WRITER_TEMPERATURE": "null"}, "0.8", "1.0"),                 # null writer temperature = proposer's
    ({"QPROP_TEMPERATURE": "0.7", "SOLVER_TEMPERATURE": "0.9"}, "0.7", "0.9"),
    ({"WRITER_TEMPERATURE": "0.5"}, "0.5", "1.0"),
    ({"VALIDATION_WRITER_TEMPERATURE": "0.6", "VALIDATION_SOLVER_TEMPERATURE": "0.6"}, "0.6", "0.6"),  # opt-out
])
def test_validation_samples_each_role_at_its_training_temperature(env, writer, solver):
    """E5 (ledger 162-163): validation at 0.6 ran the policy in a regime it was never trained in (writer
    id-enumeration loops under a binding cap, solver answers cut off); same F1 at the training temperature."""
    import subprocess
    recipe = ROOT / "examples/memsp/recipe_multisession.env"
    out = subprocess.run(
        ["bash", "-c", f'source "{recipe}"; echo "$VALIDATION_WRITER_TEMPERATURE $VALIDATION_SOLVER_TEMPERATURE"'],
        env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == [writer, solver]


@pytest.mark.parametrize("citations", [False, True])
def test_followup_think_first_puts_example_10s_reasoning_before_its_transaction(citations, monkeypatch):
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "full_v3_all")
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_RETRIES", 1)
    monkeypatch.setattr(sp, "WRITER_MEMORY_CITATIONS", citations)
    monkeypatch.setattr(sp, "WRITER_FOLLOWUP_THINK_FIRST", False)
    off = sp.writer_ops_messages("x", system_prompt=sp.writer_system_prompt(500))[0]["content"]
    monkeypatch.setattr(sp, "WRITER_FOLLOWUP_THINK_FIRST", True)
    on = sp.writer_ops_messages("x", system_prompt=sp.writer_system_prompt(500))[0]["content"]
    reasoning = "The training entry needs 26 tokens and 6 are free."
    follow = '{"operations":[{"op":"delete","id":"m6"}'
    assert off.index(follow) < off.index(reasoning)                       # today: JSON, then reasoning
    think = on.index("</information>\n\n<think>\n" + reasoning)
    assert think < on.index("</think>", think) < on.index(follow, think)   # reasoning first, inside <think>
    assert on.count(reasoning) == 1 and "Both are applied and the store says nothing more" in on


def test_store_reads_a_followup_that_opens_with_its_own_think():
    attempt = "<think>\nm7 repeats m3, so I delete it.\n</think>\n\n" + json.dumps(
        {"operations": [{"op": "delete", "id": "m7"}]})
    review = _review(attempt)
    assert review["readable"] and review["ok"] and review["applied"] == 1


def test_followup_think_first_refuses_the_new_turn_form(monkeypatch):
    monkeypatch.setattr(sp, "WRITER_PROMPT_STYLE", "full_v3_all")
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_RETRIES", 1)
    monkeypatch.setattr(sp, "WRITER_FOLLOWUP_THINK_FIRST", True)
    monkeypatch.setattr(sp, "WRITER_FEEDBACK_TURN", "new_turn")
    with pytest.raises(ValueError):
        sp.writer_ops_messages("x", system_prompt=sp.writer_system_prompt(500))
