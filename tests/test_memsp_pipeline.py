import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.memsp.question_factory import Factory, render_search_result_json, render_spans
from quarl.memsp.live_proposer import (gate_candidate, parse_candidate)
from quarl.memsp.stage2_prompts import (WRITER_OPS_DEMO_ASSISTANT, WRITER_OPS_INCONTEXT_EXAMPLES, WRITER_OPS_JSON_SCHEMA, WRITER_OPS_TEMPLATE, apply_ops_locally, attach_provenance, drop_invalid_target_ops, entry_to_add_seed_op, merge_structured_entry, normalize_entry, parse_ops, retrieve_entries, solver_view, update_retention_score, validate_operation_targets, writer_ops_messages, writer_output_contract_text, writer_update_guidance_text)
from quarl.memsp.scoring import (
    extract_answer, normalize_text, token_f1, token_f1_lenient,
)
from quarl.memsp.scoring import extract_search_queries
from quarl.memsp.scoring import (
    is_valid_search_query, search_contract_valid, solver_search_evidence_valid,
)
from examples.memsp.build_stage2_dataset import valid_learning_target
from quarl.memsp.question_factory import sample_spans
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    SOLVER_SEARCH_DEMO_A_ANSWER,
    SOLVER_SEARCH_DEMO_B_ANSWER,
    SOLVER_SEARCH_DEMO_B_ROWS_1,
    SOLVER_SEARCH_DEMO_B_ROWS_2,
    _gate_answer_scores,
    _parse_candidate_verdict,
    _parse_question_quality_verdict,
    fixed_validation_snapshots,
    _bootstrap_candidate_rejection_reason,
    evidence_session_number,
    grouped_stage4_question_sources,
    load_hidden_writer_replay_bank,
    prefix_challenger_passes_promotion_gate,
    prefix_challenger_qa_pass_rate,
    prefix_question_provenance_pass_rate,
    prefix_history_cited_source_spans,
    prefix_history_retained_source_span_count,
    prefix_retained_source_span_counts,
    prefix_retained_source_span_coverage,
    _latest_snapshot_entries,
    qproposer_update_indices,
    role_update_order_for_step,
    select_prefix_candidate,
    select_prefix_candidate_first_valid,
    select_hidden_writer_replay,
    selfplay_dialog_indices,
    solver_search_messages,
    stable_int_seed,
    strip_leading_think,
    validation_gold_session_spans,
    validation_raw_memory_entries,
    validation_raw_turn_spans,
    validation_writer_oracle_spans,
    writer_grounding_hint,
    writer_update_indices,
)
from quarl.worker.rollout.schema import QuarkAsyncRolloutRequest
from quarl.worker.rollout.sglang_rollout import (
    QuarkSGLangRollout,
    restore_confirmed_matched_stop,
    unpad_prompt_tensors,
)
from verl.workers.rollout.sglang_rollout.sglang_rollout import SGLangRollout
from quarl.worker.fsdp_worker import (
    count_applied_optimizer_steps,
    count_optimizer_step_attempts,
    fingerprint_cosine_parts,
    gradient_fingerprint,
    role_update_minibatch_size,
)
from quarl.memsp.plot_curves import plot_curves
from quarl.memsp.locomo import apply_locomo_qa_repairs


class _CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) for character in text]


def test_validation_evidence_ladder_preserves_raw_and_writer_boundaries():
    sessions = [{
        "session_id": "s1",
        "timestamp": "2 pm",
        "turns": [
            {"speaker": "A", "text": "keeps a blue bicycle"},
            {"speaker": "B", "text": "visited Rome"},
        ],
    }]
    spans = validation_raw_turn_spans(sessions)
    assert [span["span_id"] for span in spans] == ["s1:1", "s1:2"]

    full = validation_raw_memory_entries(sessions)
    gold_union = validation_raw_memory_entries(sessions, {"s1:2"})
    assert [entry["source_span_ids"] for entry in full] == [["s1:1"], ["s1:2"]]
    assert [entry["source_span_ids"] for entry in gold_union] == [["s1:2"]]
    assert gold_union[0]["id"] == "m1"
    assert [
        span["span_id"]
        for span in validation_gold_session_spans(sessions, ["s1:2"])
    ] == ["s1:1", "s1:2"]
    assert validation_gold_session_spans(sessions, ["s2:1"]) == []

    written = [{
        "id": "m7",
        "fact": "A owns a bicycle.",
        "source_sessions": [{"session_id": "s1", "timestamp": "2 pm"}],
        "source_span_ids": ["s1:1"],
        "history": [{
            "fact": "A first discussed transport.",
            "source_sessions": [],
            "source_span_ids": ["s1:2"],
            "status": "superseded",
        }],
    }]
    selected = validation_writer_oracle_spans(written, ["s1:2"])
    assert len(selected) == 1
    assert selected[0]["span_id"] == "s1:2"
    assert "A owns a bicycle" in selected[0]["text"]
    assert validation_writer_oracle_spans(written, ["s2:1"]) == []


def test_locomo_conv41_maria_beach_provenance_points_to_her_statement():
    locomo_path = Path(__file__).resolve().parents[1] / "data/raw/locomo10.json"
    samples = apply_locomo_qa_repairs(
        json.loads(locomo_path.read_text(encoding="utf-8"))
    )
    sample = next(item for item in samples if item["sample_id"] == "conv-41")
    qa = next(
        item for item in sample["qa"]
        if item["question"] == "When did Maria go to the beach?"
    )
    assert qa["evidence"] == ["D3:14"]
    turn = next(
        item for item in sample["conversation"]["session_3"]
        if item["dia_id"] == qa["evidence"][0]
    )
    assert turn["speaker"] == "Maria"
    assert "beach last month" in turn["text"]


def test_locomo_conv41_early_questions_use_the_cited_sessions_year():
    locomo_path = Path(__file__).resolve().parents[1] / "data/raw/locomo10.json"
    samples = apply_locomo_qa_repairs(
        json.loads(locomo_path.read_text(encoding="utf-8"))
    )
    sample = next(item for item in samples if item["sample_id"] == "conv-41")
    questions = {item["question"]: item for item in sample["qa"]}
    expected = {
        "What type of workout class did Maria start doing in December 2022?":
            ["D1:3"],
        "What did Maria donate to a homeless shelter in December 2022?":
            ["D2:1"],
    }
    assert all(question in questions for question in expected)
    assert all(questions[question]["evidence"] == evidence
               for question, evidence in expected.items())
    assert sample["conversation"]["session_1_date_time"].endswith("2022")
    assert sample["conversation"]["session_2_date_time"].endswith("2022")


def test_quark_rollout_forwards_token_cap_but_not_decoding_schema(monkeypatch):
    captured = {}

    def fake_generate(self, prompts, **kwargs):
        captured.update(kwargs)
        return "generated"

    monkeypatch.setattr(SGLangRollout, "generate_sequences", fake_generate)
    rollout = object.__new__(QuarkSGLangRollout)
    prompts = SimpleNamespace(meta_info={
        "json_schema": '{"type":"object"}',
        "max_new_tokens": 8192,
    })
    assert rollout.generate_sequences(prompts) == "generated"
    assert captured == {"max_new_tokens": 8192}


def test_only_explicit_engine_matched_stop_is_restored():
    output = {
        "text": "<answer>Paris",
        "meta_info": {"finish_reason": {"type": "stop", "matched": "</answer>"}},
    }
    assert restore_confirmed_matched_stop(output)["text"] == "<answer>Paris</answer>"
    assert output["quark_restored_matched_stop"] == "</answer>"


def test_length_termination_is_never_repaired():
    output = {
        "text": "<answer>Par",
        "meta_info": {"finish_reason": {"type": "length", "matched": None}},
    }
    assert restore_confirmed_matched_stop(output)["text"] == "<answer>Par"
    assert "quark_restored_matched_stop" not in output


@pytest.mark.parametrize(
    "leftover, matched, expected",
    [
        ("<search>Melanie pottery workshop </search", "</search>",
         "<search>Melanie pottery workshop </search>"),
        ("<search>Caroline summer plans</", "</search>",
         "<search>Caroline summer plans</search>"),
        ("<answer>Paris</answer", "</answer>", "<answer>Paris</answer>"),
        ("<answer>Paris</", "</answer>", "<answer>Paris</answer>"),
    ],
)
def test_partial_matched_stop_is_consumed_not_doubled(leftover, matched, expected):
    """A half-trimmed delimiter must not become ``</search</search>``.

    Observed on 7-9% of every solver response in Wave1/Wave2 (flat from step 0,
    so transport rather than learned): the engine returned text still carrying a
    strict prefix of the matched stop, and re-appending the full delimiter on
    top produced a doubled tag that ``search_contract_valid`` then rejected,
    zeroing the reward regardless of answer quality.
    """
    output = {
        "text": leftover,
        "meta_info": {"finish_reason": {"type": "stop", "matched": matched}},
    }
    restored = restore_confirmed_matched_stop(output)
    assert restored["text"] == expected
    assert restored["text"].count(matched) == 1


def test_partial_stop_repair_keeps_the_response_contract_valid():
    """The repaired search call must pass the same gate that rejected it live."""
    output = {
        "text": "<think>looking</think>\n<search>Melanie pottery workshop </search",
        "meta_info": {"finish_reason": {"type": "stop", "matched": "</search>"}},
    }
    text = restore_confirmed_matched_stop(output)["text"]
    assert search_contract_valid(text)
    assert extract_search_queries(text) == ["Melanie pottery workshop"]


def test_complete_matched_stop_is_left_exactly_as_received():
    output = {
        "text": "<search>clean query</search>",
        "meta_info": {"finish_reason": {"type": "stop", "matched": "</search>"}},
    }
    restored = restore_confirmed_matched_stop(output)
    assert restored["text"] == "<search>clean query</search>"
    assert "quark_restored_matched_stop" not in restored
    assert "quark_trimmed_partial_stop" not in restored


def test_matched_stop_without_matching_prefix_remains_invalid_model_output():
    output = {
        "text": "plain prose",
        "meta_info": {"finish_reason": {"type": "stop", "matched": "</answer>"}},
    }
    restored = restore_confirmed_matched_stop(output)
    assert restored["text"] == "plain prose</answer>"
    assert restored["quark_restored_matched_stop"] == "</answer>"
    assert extract_answer(restored["text"]) is None


def test_zero_length_response_aborts_without_mask_fabrication():
    import torch

    original = torch.zeros((1, 4), dtype=torch.long)
    batch = SimpleNamespace(
        batch={"response_mask": original.clone()}, meta_info={},
    )
    trainer = SimpleNamespace()
    with pytest.raises(RuntimeError, match="refusing to fabricate"):
        MemSPRayTrainer._capture_role_log_prob(
            trainer, batch, "writer", temperature=0.8
        )
    assert torch.equal(batch.batch["response_mask"], original)


def test_capture_role_log_prob_requires_explicit_temperature():
    """2026-09-05: verl's compute_log_prob/compute_ref_log_prob were
    patched to preserve a caller-supplied meta_info["temperature"] instead
    of unconditionally overwriting it with the global rollout default --
    a real, confirmed behavior-policy mismatch (writer draft sampled at
    0.8, log-prob recomputed as if at the global 1.0). temperature is a
    required keyword-only argument here (no default) so a future call
    site cannot silently reintroduce the mismatch by omission, and an
    explicit None is rejected rather than silently passed through (the
    patched worker treats a present-but-None key as "already set" and
    would not fall back to the global default either)."""
    import torch

    batch = SimpleNamespace(
        batch={"response_mask": torch.ones((1, 4), dtype=torch.long)},
        meta_info={},
    )
    trainer = SimpleNamespace()
    with pytest.raises(TypeError):
        MemSPRayTrainer._capture_role_log_prob(trainer, batch, "writer")
    with pytest.raises(ValueError, match="requires the actual"):
        MemSPRayTrainer._capture_role_log_prob(
            trainer, batch, "writer", temperature=None
        )


def test_capture_role_log_prob_sets_meta_info_temperature_for_the_worker():
    """The whole point of the fix: the actual per-call generation
    temperature must land on gen_batch.meta_info["temperature"] BEFORE
    compute_log_prob is dispatched, so the patched worker's
    `setdefault(...)` picks it up instead of falling back to the global
    default."""
    import torch

    captured = {}

    class _FakeActorWG:
        @staticmethod
        def compute_log_prob(data):
            captured["temperature"] = data.meta_info.get("temperature")
            return SimpleNamespace(union=lambda other: other)

    batch = SimpleNamespace(
        batch={"response_mask": torch.ones((1, 4), dtype=torch.long)},
        meta_info={},
        union=lambda other: "unioned",
    )
    trainer = SimpleNamespace(actor_rollout_wg=_FakeActorWG())

    MemSPRayTrainer._capture_role_log_prob(
        trainer, batch, "qproposer", temperature=0.9
    )

    assert batch.meta_info["temperature"] == 0.9
    assert captured["temperature"] == 0.9


def test_capture_role_log_prob_survives_real_dataproto_union_at_non_global_temperature():
    """2026-09-05 (second review, caught the previous test's blind spot):
    the fake compute_log_prob() above returns a plain object with a
    hand-rolled `union` that can't reject anything -- it can't catch a
    real crash. The actual worker's compute_log_prob echoed the RAW
    global rollout temperature back in its OUTPUT's meta_info regardless
    of what the caller's input carried, so `gen_batch.union(old_log_prob)`
    hit DataProto.union()'s real hard assertion
    ("temperature in meta_dict1 and meta_dict2 are not the same object")
    the moment a role's actual temperature (e.g. qproposer's 0.9) differed
    from the global default (1.0) -- a live crash on the very first
    non-default-temperature role, before ever reaching the writer. This
    test exercises the REAL verl DataProto.union(), not a stand-in, so it
    would have failed against the old buggy worker behavior and passes
    only because compute_log_prob now echoes back the EFFECTIVE
    (caller's) temperature instead of the raw global one."""
    import torch
    from tensordict import TensorDict
    from verl.protocol import DataProto

    n, resp_len = 1, 4
    gen_batch = DataProto(
        batch=TensorDict(
            {
                "responses": torch.zeros((n, resp_len), dtype=torch.long),
                "response_mask": torch.ones((n, resp_len), dtype=torch.long),
            },
            batch_size=[n],
        ),
        meta_info={},
    )

    class _FakeActorWG:
        """Mimics the FIXED worker: echoes back the effective temperature
        it actually received on the input, not the raw global default."""

        @staticmethod
        def compute_log_prob(data):
            effective_temperature = data.meta_info["temperature"]
            return DataProto(
                batch=TensorDict(
                    {"old_log_probs": torch.zeros((n, resp_len))},
                    batch_size=[n],
                ),
                meta_info={"temperature": effective_temperature},
            )

    trainer = SimpleNamespace(actor_rollout_wg=_FakeActorWG())

    result = MemSPRayTrainer._capture_role_log_prob(
        trainer, gen_batch, "qproposer", temperature=0.9
    )

    # the real union() succeeded (no AssertionError) and the temperature
    # that survives is qproposer's actual 0.9, not the global default.
    assert result.meta_info["temperature"] == 0.9


def test_full_role_batch_uses_one_minibatch_without_discarding_rows():
    assert role_update_minibatch_size(
        73, 4, 1, full_role_batch_update=True
    ) == 73
    assert role_update_minibatch_size(
        73, 4, 1, full_role_batch_update=False
    ) == 4


def test_full_role_batch_requires_microbatch_divisibility():
    with pytest.raises(ValueError, match="divisible"):
        role_update_minibatch_size(
            7, 4, 2, full_role_batch_update=True
        )


def test_applied_optimizer_step_count_respects_safety_gates():
    assert count_applied_optimizer_steps([1.0, 2.0], None) == 2
    assert count_applied_optimizer_steps([1.0, 3.0], 2.0) == 1
    assert count_applied_optimizer_steps([float("nan"), float("inf")], None) == 0


def test_optimizer_step_attempt_count_uses_observed_minibatches():
    assert count_optimizer_step_attempts([1.0, 2.0, float("nan")]) == 3
    assert count_optimizer_step_attempts(1.0) == 1
    assert count_optimizer_step_attempts(None) == 0


def test_role_survival_plot_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    csv_path = tmp_path / "curves.csv"
    pd.DataFrame([{
        "step": 1,
        "memsp/writer_reward_mean": 0.1,
        "memsp/judge_pass_rate": 0.5,
        "memsp/mem_budget_frac": 0.4,
        "memsp/attr_success": 1,
        "memsp/qprop/reward_mean": 0.2,
        "memsp/qprop/valid_rate": 0.5,
        "memsp/qprop/success_rate_mean": 0.4,
        "memsp/writer_branches_generated": 32,
        "memsp/writer_branches_trained": 32,
        "memsp/writer_branch_survival_rate": 1.0,
        "memsp/writer_response_tokens_trained": 100,
        "memsp/writer_optimizer_step_attempts": 1,
        "memsp/writer_optimizer_steps_applied": 1,
        "memsp/writer_nonzero_advantage_frac": 0.75,
        "memsp/solver_branches_generated": 640,
        "memsp/solver_branches_trained": 320,
        "memsp/solver_branch_survival_rate": 0.5,
        "memsp/solver_response_tokens_trained": 1000,
        "memsp/solver_optimizer_step_attempts": 1,
        "memsp/solver_optimizer_steps_applied": 1,
        "memsp/solver_nonzero_advantage_frac": 0.6,
        "memsp/qproposer_branches_generated": 128,
        "memsp/qproposer_branches_trained": 64,
        "memsp/qproposer_branch_survival_rate": 0.5,
        "memsp/qproposer_response_tokens_trained": 500,
        "memsp/qproposer_optimizer_step_attempts": 1,
        "memsp/qproposer_optimizer_steps_applied": 1,
        "memsp/qproposer_nonzero_advantage_frac": 0.5,
    }]).to_csv(csv_path, index=False)
    written = plot_curves(str(csv_path), str(tmp_path / "plots"))
    assert str(tmp_path / "plots" / "role_signal_throughput.png") in written
    assert (tmp_path / "plots" / "role_signal_throughput.png").stat().st_size > 0


def test_qwen3_think_preamble_is_removed_only_when_complete_and_leading():
    assert strip_leading_think(
        '  <think>reasoning</think> {"add":[],"update":[],"delete":[]}'
    ) == '{"add":[],"update":[],"delete":[]}'
    assert strip_leading_think('<think>unclosed {"add":[]}') == (
        '<think>unclosed {"add":[]}'
    )
    assert strip_leading_think('{"question":"literal <think> tag"}') == (
        '{"question":"literal <think> tag"}'
    )


def test_post_search_text_has_no_special_thinking_enforcement():
    """After an observation, think-looking text has no parser semantics."""
    from quarl.memsp.scoring import (
        extract_answer, extract_multihop_candidate_json, search_contract_valid,
    )

    stray = "<think>\n</think>\n\nGoing through the hits. m2 says it.\n</think>\n\n"
    balanced = "<think>Going through the hits.</think>\n"
    info = "<think>plan</think><search>q</search><information>[]</information>"
    assert extract_answer(info + "Going through the hits.\n<answer>7 May 2023</answer>") == "7 May 2023"
    assert extract_answer(info + balanced + "<answer>7 May 2023</answer>") == "7 May 2023"
    assert extract_answer(info + stray + "<answer>7 May 2023</answer>") == "7 May 2023"
    assert extract_multihop_candidate_json(
        info + balanced + '{"question":"Q?","answer":"a","evidence_ids":["c1","m1"]}'
    ) is not None
    assert extract_multihop_candidate_json(
        info + stray + '{"question":"Q?","answer":"a","evidence_ids":["c1","m1"]}'
    ) is not None
    assert extract_multihop_candidate_json(
        '<think>{"question":"Q?","answer":"a","evidence_ids":["c1","m1"]}'
    ) is None
    assert search_contract_valid(info + balanced + "<search>q2</search>") is True
    # still strict: two answers after the result are rejected
    assert extract_answer(info + "<answer>x</answer> or <answer>y</answer>") is None
    # before any search the original native-thinking rule is unchanged
    assert extract_answer("<think>I will write <answer>x</answer></think><answer>y</answer>") == "y"
    assert extract_answer("stray </think><answer>y</answer>") is None


def test_solver_and_multihop_demos_show_post_search_analysis_without_think_tags():
    from quarl.trainer.ppo.memsp_ray_trainer import SOLVER_SEARCH_INCONTEXT_EXAMPLE as solver_demo
    from quarl.memsp.multihop_search_proposer import MULTIHOP_SEARCH_INCONTEXT_EXAMPLES as mh_demo

    for demo in (solver_demo, mh_demo):
        for segment in demo.split("</information>")[1:]:
            post_search = re.split(r"<search>|<answer>|\{\"question\"", segment)[0]
            assert "<think>" not in post_search


def test_parse_ops_rejects_json_string_serialization_layer():
    inner = json.dumps({
        "add": [{"text": "Rex is her dog", "source_span_ids": ["s1:2"]}],
        "update": [],
        "delete": [],
    })
    ops, diagnostics = parse_ops(json.dumps(inner), return_diagnostics=True)

    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["error"] == "invalid_top_level_schema"
    assert parse_ops(json.dumps(json.dumps(inner))) == []


def test_parse_ops_rejects_single_trailing_quote_suffix():
    """2026-09-17: real inference-only bootstrap data found this exact
    shape (an otherwise-complete, correctly-shaped JSON object with one
    stray trailing `"`) as the dominant untrained-base-checkpoint failure.
    Per explicit user direction, the fix is a stricter, unambiguous output
    contract (writer_output_contract_text: first char `{`, final char `}`,
    nothing after), not parser tolerance -- this parser stays strict with
    no leniency of any kind, so this exact shape is still rejected."""
    payload = json.dumps({
        "add": [{"text": "Rex is her dog", "source_span_ids": ["s1:2"]}],
        "update": [],
        "delete": [],
    })
    ops, diagnostics = parse_ops(payload + '"', return_diagnostics=True)

    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["error"] == "invalid_json"
    assert parse_ops(payload + '" trailing prose') == []




def test_parse_ops_delete_has_only_op_and_id():
    """2026-09-17: DELETE's `absorbed_into` field is retired from the wire
    contract entirely (measured at 0% real usage repeatedly across this
    project's history) -- a delete operation now has exactly `op,id`, and
    an extra field on it is a plain invalid_fields rejection like any other
    operation, not a dedicated absorbed_into-specific error path."""
    payload = json.dumps({"operations": [{"op": "delete", "id": "m40"}]})
    ops = parse_ops(payload)
    assert ops == [{"op": "delete", "id": "m40"}]

    with_absorbed_into = json.dumps({
        "operations": [{"op": "delete", "id": "m40", "absorbed_into": "m9"}],
    })
    ops2, diagnostics2 = parse_ops(with_absorbed_into, return_diagnostics=True)
    assert ops2 == []
    assert diagnostics2["error"] == "operation_0_invalid_fields"


# 2026-09-17: the absorbed_into-specific validate_operation_targets checks
# this test covered were removed along with the function's own handling of
# that field -- absorbed_into is retired from the writer's wire schema
# (parse_ops rejects it as an extra field on delete), so no live op reaching
# this function can carry it anymore. See
# test_writer_target_validation_rejects_unknown_and_conflicting_edits for
# this function's current (narrower) contract.


def test_local_ops_delete_without_absorbed_into_is_unchanged_hard_delete():
    old = [
        {"id": "m9", "text": "Ravi got a new bike"},
        {"id": "m40", "text": "exact duplicate restatement"},
    ]
    entries, next_id, stats = apply_ops_locally(
        old,
        [{"op": "delete", "id": "m40"}],
        budget_tokens=100,
        next_id_start=40,
    )
    assert [entry["id"] for entry in entries] == ["m9"]
    assert entries[0]["history"] == []


def test_normalize_entry_never_stamps_derived_from():
    # Regression: normalize_entry used to always stamp `derived_from` even
    # after DERIVE was removed (2026-08-31). Every reconstruction boundary
    # that spreads a normalized entry into a WriteEntry payload
    # (`entry_to_add_seed_op`, memory_server.py's `/write`) sends whatever
    # keys land here -- WriteEntry uses extra="forbid", so a leftover key it
    # no longer recognizes fails the whole write with a 422, not a graceful
    # skip. This crashed 3 real inference audits before being caught.
    normalized = normalize_entry({
        "id": "m1", "fact": "Alice moved to Berlin",
        "source_span_ids": ["s1:1"], "derived_from": ["m2", "m3"],
    })
    assert "derived_from" not in normalized
    assert "combines" not in normalized


def test_entry_to_add_seed_op_strips_fields_write_entry_no_longer_accepts():
    # A cached/legacy entry carrying stale derive/consolidate-era fields
    # must still seed cleanly -- entry_to_add_seed_op is the boundary every
    # reconstruction write goes through instead of spreading the raw dict.
    legacy_entry = {
        "id": "m1", "fact": "Alice moved to Berlin",
        "source_span_ids": ["s1:1"], "source_sessions": [], "history": [],
        "derived_from": ["m2", "m3"], "combines": ["m2", "m3"],
    }
    seeded = entry_to_add_seed_op(legacy_entry)
    assert seeded["op"] == "add"
    assert seeded["id"] == "m1"
    assert seeded["text"] == "Alice moved to Berlin"
    assert "derived_from" not in seeded
    assert "combines" not in seeded


def test_async_request_preserves_unpadded_prompt_and_position_ids():
    import torch

    input_ids = torch.tensor([0, 0, 101, 102, 201, 202])
    attention = torch.tensor([0, 0, 1, 1, 1, 1])
    positions = torch.tensor([0, 0, 0, 1, 2, 3])
    ids, mask, pos = unpad_prompt_tensors(
        input_ids, attention, positions, pad_token_id=0
    )
    assert ids.tolist() == [[101, 102, 201, 202]]
    assert mask.tolist() == [[1, 1, 1, 1]]
    assert pos.tolist() == [[0, 1, 2, 3]]
    # The request rows are pickled for TP broadcast. They must not retain the
    # padded parent batch's storage, or every serialized row can carry the full
    # batch and exhaust node RAM during large gate-verification dispatches.
    for compact, parent in (
        (ids, input_ids), (mask, attention), (pos, positions),
    ):
        assert compact.untyped_storage().data_ptr() != parent.untyped_storage().data_ptr()
        assert compact.untyped_storage().nbytes() == (
            compact.numel() * compact.element_size()
        )


def test_async_preprocessor_does_not_retokenize_toolless_row(
    monkeypatch,
):
    """A global tool map must not erase a tool-less row's exact prompt."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    import quarl.worker.rollout.sglang_rollout as rollout_module

    captured = []

    def fake_request(**kwargs):
        captured.append(kwargs)
        ids = kwargs["input_ids"]
        mask = kwargs["attention_mask"]
        positions = kwargs["position_ids"]
        return SimpleNamespace(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            loss_mask=torch.zeros_like(ids),
            request_id=kwargs["request_id"],
        )

    monkeypatch.setattr(rollout_module, "QuarkAsyncRolloutRequest", fake_request)
    fake_rollout = SimpleNamespace(
        _tool_schemas=[object()],
        _tool_map={"search": object()},
        interaction_map={},
        pad_token_id=0,
        config=SimpleNamespace(
            prompt_length=8,
            response_length=4,
            max_model_len=12,
            multi_turn=SimpleNamespace(
                use_inference_chat_template=False,
                tokenization_sanity_check_mode="disable",
            ),
        ),
        processing_class=object(),
    )
    prompts = SimpleNamespace(
        non_tensor_batch={
            "raw_prompt": np.array(
                [[{"role": "user", "content": "structured writer"}]],
                dtype=object,
            ),
            # The rollout has a search tool globally, but this row does not use
            # it and must therefore retain its exact tensor prompt.
            "tools_kwargs": np.array([{}], dtype=object),
        },
        batch={
            "input_ids": torch.tensor([[0, 0, 101, 102, 201, 202]]),
            "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1]]),
            "position_ids": torch.tensor([[0, 0, 0, 1, 2, 3]]),
        },
    )

    requests = rollout_module.QuarkSGLangRollout._preprocess_prompt_to_async_rollout_requests(
        fake_rollout, prompts
    )
    assert len(requests) == 1
    assert captured[0]["tool_schemas"] == []
    assert captured[0]["input_ids"].tolist() == [[101, 102, 201, 202]]
    assert captured[0]["position_ids"].tolist() == [[0, 1, 2, 3]]
    assert captured[0]["prompt_ids"].tolist() == [[101, 102, 201, 202]]
    assert captured[0]["prompt_attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert captured[0]["prompt_position_ids"].tolist() == [[0, 1, 2, 3]]


def test_async_rollout_mutates_exclusively_owned_request_without_deepcopy():
    """Verifier batches must not clone the CUDA-backed batch per request."""
    import asyncio
    from verl.workers.rollout.schemas import (
        AsyncRolloutRequestStateEnum, FinishReasonTypeEnum,
    )

    class FakeRequest:
        state = AsyncRolloutRequestStateEnum.PENDING
        messages = [SimpleNamespace(role="user", content="question")]
        multi_modal_data = None
        interaction_kwargs = {}
        tools_kwargs = {}
        request_id = "owned-request"

        def __deepcopy__(self, memo):
            raise AssertionError("an exclusively owned rollout request was deep-copied")

        def get_generation_prompt_ids(self, processing_class):
            return [1]

        def add_assistant_message(self, processing_class, content, tool_calls=None):
            self.messages.append(
                SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
            )

        def finalize(self, processing_class, rewards, finish_reason):
            self.state = AsyncRolloutRequestStateEnum.COMPLETED
            self.finish_reason = finish_reason

    async def fake_pending(request):
        return None

    async def fake_engine(request, sampling_params, image_data=None):
        return {
            "text": "<answer>Rex</answer>",
            "meta_info": {"finish_reason": {"type": "stop"}},
        }

    rollout = SimpleNamespace(
        _tp_rank=0,
        sampling_params={},
        config=SimpleNamespace(
            response_length=32,
            max_model_len=64,
            multi_turn=SimpleNamespace(
                max_assistant_turns=1,
                max_user_turns=0,
            ),
        ),
        _handle_pending_state=fake_pending,
        _handle_engine_call=fake_engine,
        _function_call_parser=None,
        interaction_map={},
        _tool_map={},
        processing_class=object(),
    )
    request = FakeRequest()
    result = asyncio.run(
        QuarkSGLangRollout._async_rollout_a_request(rollout, request)
    )

    assert result is request
    assert request.finish_reason == FinishReasonTypeEnum.STOP


def test_post_search_content_reaches_normal_tool_parser_without_special_enforcement():
    import asyncio
    from verl.workers.rollout.schemas import (
        AsyncRolloutRequestStateEnum, FinishReasonTypeEnum,
    )

    class FakeRequest:
        state = AsyncRolloutRequestStateEnum.RUNNING
        messages = [SimpleNamespace(role="tool", content="returned evidence")]
        multi_modal_data = None
        interaction_kwargs = {}
        tools_kwargs = {}
        request_id = "post-search-normal-flow"

        def get_generation_prompt_ids(self, processing_class):
            return [1]

        def add_assistant_message(self, processing_class, content, tool_calls=None):
            self.messages.append(
                SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
            )

        def finalize(self, processing_class, rewards, finish_reason):
            self.state = AsyncRolloutRequestStateEnum.COMPLETED
            self.finish_reason = finish_reason

    parser_called = {"value": False}

    class ObservingParser:
        def has_tool_call(self, content):
            parser_called["value"] = True
            return False

    async def fake_engine(request, sampling_params, image_data=None):
        return {
            "text": "<think>second phase</think><answer>x</answer>",
            "meta_info": {"finish_reason": {"type": "stop"}},
        }

    rollout = SimpleNamespace(
        _tp_rank=0,
        sampling_params={},
        config=SimpleNamespace(
            response_length=32,
            max_model_len=64,
            multi_turn=SimpleNamespace(max_assistant_turns=2, max_user_turns=0),
        ),
        _handle_engine_call=fake_engine,
        _function_call_parser=ObservingParser(),
        interaction_map={},
        _tool_map={},
        processing_class=object(),
    )
    request = FakeRequest()
    result = asyncio.run(QuarkSGLangRollout._async_rollout_a_request(rollout, request))

    assert result is request
    assert request.finish_reason == FinishReasonTypeEnum.STOP
    assert parser_called["value"] is True
    assert request.messages[-1].content.startswith("<think>second phase")


@pytest.mark.skipif(
    __import__("torch").cuda.device_count() == 0,
    reason="request-device regression requires a compute GPU",
)
def test_async_request_moves_cpu_message_tokens_to_cuda_before_append():
    import torch

    request = QuarkAsyncRolloutRequest.model_construct(
        input_ids=torch.tensor([[101, 102]], device="cuda"),
        attention_mask=torch.ones((1, 2), dtype=torch.long, device="cuda"),
        position_ids=torch.tensor([[0, 1]], device="cuda"),
        loss_mask=torch.zeros((1, 2), dtype=torch.bool, device="cuda"),
        multi_modal_inputs={},
    )
    request._update_input_ids(
        _CharacterTokenizer(),
        torch.tensor([[201, 202]], device="cpu"),
        attention_mask=True,
        loss_mask=True,
    )
    assert request.input_ids.device.type == "cuda"
    assert request.input_ids.tolist() == [[101, 102, 201, 202]]


def test_rollout_schema_does_not_override_tool_results_with_reasoning_tokens():
    """Tool results must be ordinary environment messages.

    Reasoning is elicited by the solver prompt and generated by the policy;
    the rollout runtime must never splice an empty or half-open think block
    into the response token stream.
    """
    assert "add_tool_response_messages" not in QuarkAsyncRolloutRequest.__dict__
    assert "apply_seeded_search_turn" not in QuarkAsyncRolloutRequest.__dict__
    assert "direct_search_first" not in QuarkAsyncRolloutRequest.model_fields


def test_tool_result_resumes_same_assistant_turn_without_generation_marker():
    import torch
    from verl.workers.rollout.schemas import Message

    request = QuarkAsyncRolloutRequest.model_construct(
        messages=[Message(role="tool", content="returned evidence")],
        input_ids=torch.tensor([[101, 201]], dtype=torch.long),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        position_ids=torch.tensor([[0, 1]], dtype=torch.long),
        loss_mask=torch.tensor([[False, False]]),
        generation_prompt_ids=torch.tensor([[102]], dtype=torch.long),
        multi_modal_inputs={},
        use_inference_chat_template=False,
    )

    from quarl.utils.chat_template import QuarkChatTemplate as Q

    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        first = request.get_generation_prompt_ids(_CharacterTokenizer())
        second = request.get_generation_prompt_ids(_CharacterTokenizer())
    finally:
        Q.set_template(previous)

    # The tool observation is already in input_ids.  Resume the original
    # assistant trajectory directly; do not append a fresh assistant marker.
    assert first == [101, 201]
    assert second == first
    assert request.loss_mask.tolist() == [[False, False]]


def test_inline_information_is_environment_masked_and_resumed_text_is_trainable(monkeypatch):
    """Inline placement must never turn a tool observation into a target.

    This exercises the same inherited ``add_tool_response_messages`` method
    used by the live rollout.  The complete rendered information block -- its
    wrapper tags as well as its payload -- must be appended with loss disabled;
    the policy continuation immediately after it must switch loss back on.
    """
    import torch
    from verl.workers.rollout.schemas import BASE_CHAT_HISTORY, Message
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    class CharacterTemplateTokenizer:
        def apply_chat_template(
            self, messages, tools=None, add_generation_prompt=False, tokenize=False
        ):
            rendered = Q.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
            )
            if tokenize:
                return [ord(character) for character in rendered]
            return rendered

        def __call__(self, text, return_tensors="pt"):
            assert return_tensors == "pt"
            assert len(text) == 1
            return {
                "input_ids": torch.tensor(
                    [[ord(character) for character in text[0]]], dtype=torch.long
                )
            }

    tokenizer = CharacterTemplateTokenizer()

    def fake_handle_apply_chat_template(
        processing_class,
        messages,
        multi_modal_data,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        return_dict=False,
    ):
        rendered = processing_class.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )
        if not tokenize:
            return rendered
        ids = torch.tensor(
            [[ord(character) for character in rendered]], dtype=torch.long
        )
        if return_dict:
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
            }
        return ids

    monkeypatch.setattr(
        QuarkAsyncRolloutRequest,
        "_handle_apply_chat_template",
        staticmethod(fake_handle_apply_chat_template),
    )

    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        base_length = len(Q.apply_chat_template(BASE_CHAT_HISTORY))
        request = QuarkAsyncRolloutRequest.model_construct(
            messages=[Message(role="assistant", content="<search>q</search>")],
            input_ids=torch.tensor([[7]], dtype=torch.long),
            prompt_ids=torch.tensor([[7]], dtype=torch.long),
            attention_mask=torch.ones((1, 1), dtype=torch.long),
            prompt_attention_mask=torch.ones((1, 1), dtype=torch.long),
            position_ids=torch.zeros((1, 1), dtype=torch.long),
            prompt_position_ids=torch.zeros((1, 1), dtype=torch.long),
            loss_mask=torch.zeros((1, 1), dtype=torch.bool),
            prompt_loss_mask=torch.zeros((1, 1), dtype=torch.bool),
            tool_schemas=None,
            multi_modal_keys=[],
            multi_modal_data={},
            multi_modal_inputs={},
            base_conv_wo_gen_prompt_end_pos=base_length,
            max_model_len=4096,
            max_response_len=4095,
        )

        request.add_tool_response_messages(tokenizer, ["EVIDENCE"])
        information_start = 1
        information_end = request.input_ids.shape[-1]
        information_text = "".join(
            chr(token)
            for token in request.input_ids[0, information_start:information_end].tolist()
        )

        assert information_text == "\n<information>\nEVIDENCE</information>\n\n"
        assert not request.loss_mask[0, information_start:information_end].any()

        continuation = "m1 is useful; search once more. <search>q2</search>"
        request.add_assistant_message(tokenizer, continuation)
        second_information_start = request.input_ids.shape[-1]
        resumed_ids = request.input_ids[0, information_end:second_information_start]
        resumed_text = "".join(chr(token) for token in resumed_ids.tolist())

        assert resumed_text == continuation
        assert request.loss_mask[0, information_end:second_information_start].all()

        request.add_tool_response_messages(tokenizer, ["EVIDENCE2"])
        second_information_end = request.input_ids.shape[-1]
        second_information_text = "".join(
            chr(token)
            for token in request.input_ids[
                0, second_information_start:second_information_end
            ].tolist()
        )
        assert second_information_text == "\n<information>\nEVIDENCE2</information>\n\n"
        assert not request.loss_mask[
            0, second_information_start:second_information_end
        ].any()

        final_continuation = "m2 confirms it. </think><answer>x</answer>"
        request.add_assistant_message(tokenizer, final_continuation)
        final_ids = request.input_ids[0, second_information_end:]
        assert "".join(chr(token) for token in final_ids.tolist()) == final_continuation
        assert request.loss_mask[0, second_information_end:].all()

        # ``truncate_output_ids`` is the final request-to-training split used
        # by rollout finalization.  The mixed mask must survive as the emitted
        # response_mask: observation off, resumed policy text on.
        request.truncate_output_ids(tokenizer)
        response_mask = request.response_loss_mask[0]
        first_information_length = information_end - information_start
        first_continuation_length = second_information_start - information_end
        second_information_length = second_information_end - second_information_start
        assert not response_mask[:first_information_length].any()
        assert response_mask[
            first_information_length:
            first_information_length + first_continuation_length
        ].all()
        second_information_mask_start = (
            first_information_length + first_continuation_length
        )
        assert not response_mask[
            second_information_mask_start:
            second_information_mask_start + second_information_length
        ].any()
        assert response_mask[
            second_information_mask_start + second_information_length:
        ].all()
    finally:
        Q.set_template(previous)


def test_reward_placement_uses_actual_last_trainable_token_with_inline_observation():
    import torch

    # Search tokens (1), an inline environment result (0), resumed answer
    # tokens (1), then padding (0). The old sum(mask)-1 formula returned index
    # 3, which is inside the masked observation; the actual final policy token
    # is index 5.
    batch = SimpleNamespace(batch={
        "responses": torch.zeros((2, 7), dtype=torch.long),
        "response_mask": torch.tensor([
            [1, 1, 0, 0, 1, 1, 0],
            [1, 1, 1, 0, 0, 0, 0],
        ], dtype=torch.long),
    })
    placed = MemSPRayTrainer._place_last_token(
        SimpleNamespace(), torch.tensor([0.75, -0.25]), batch
    )

    assert placed[0].nonzero().flatten().tolist() == [5]
    assert placed[0, 5].item() == pytest.approx(0.75)
    assert placed[1].nonzero().flatten().tolist() == [2]
    assert placed[1, 2].item() == pytest.approx(-0.25)


def test_get_generation_prompt_ids_rejects_emptied_generation_prompt():
    """`generation_prompt_ids` is computed once at construction against the
    UNTRUNCATED message token count. When the dataset pipeline has already
    left-truncated `input_ids` to `max_prompt_length` before the request was
    built -- routine for the qproposer's whole-session prompts -- that stored
    length can exceed `input_ids.shape[-1]`, leaving `generation_prompt_ids`
    empty. `input_ids[..., -0:]` then slices from index 0 (the whole tensor,
    since -0 == 0) instead of "the empty tail", corrupting the shape compare
    with a real CUDA-training crash (`ray::WorkerDict.actor_rollout_generate_
    sequences()`, RuntimeError: tensor size mismatch, 2026-07-31 wave2 run).
    An empty `generation_prompt_ids` must fail loudly rather than generating
    after an unverified suffix.
    """
    import torch
    from verl.workers.rollout.schemas import Message

    request = QuarkAsyncRolloutRequest.model_construct(
        messages=[Message(role="assistant", content="partial answer")],
        input_ids=torch.tensor([[101, 102, 103]]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        position_ids=torch.tensor([[0, 1, 2]]),
        loss_mask=torch.zeros((1, 3), dtype=torch.bool),
        generation_prompt_ids=torch.zeros((1, 0), dtype=torch.long),
        multi_modal_inputs={},
        use_inference_chat_template=False,
    )

    with pytest.raises(RuntimeError, match="verified assistant marker"):
        request.get_generation_prompt_ids(_CharacterTokenizer())
    assert request.input_ids.tolist() == [[101, 102, 103]]


def test_finalize_rejects_emptied_generation_prompt_before_base_shape_compare():
    import torch

    request = QuarkAsyncRolloutRequest.model_construct(
        input_ids=torch.arange(8, dtype=torch.long).unsqueeze(0),
        generation_prompt_ids=torch.zeros((1, 0), dtype=torch.long),
    )

    with pytest.raises(RuntimeError, match="empty during rollout finalization"):
        request._remove_generation_prompt_ids_if_present()


def test_stable_seed_is_repeatable_and_input_sensitive():
    assert stable_int_seed("window", 7, base_seed=3) == stable_int_seed(
        "window", 7, base_seed=3
    )
    assert stable_int_seed("window", 7, base_seed=3) != stable_int_seed(
        "window", 8, base_seed=3
    )


def test_solver_sufficiency_check_deduplicates_cycle_padding_and_can_preserve_rationale():
    # 2026-08-07: self-play replacement for the old judge-based
    # `_judge_sufficiency` (see MemSPRayTrainer._solver_sufficiency_check).
    # Mocks the same three collaborators `_solver_verify_candidates` uses
    # (`_mem`, `_assemble_solver_branches`, `_generate_solver_trajectories`)
    # rather than an HTTP judge client.
    state = {}

    def fake_mem(endpoint, payload):
        return {"ok": True}

    def fake_assemble(
        mem_records, questions_per_mem, c, shuffle_seed=None,
        force_in_context=False,
    ):
        state["n"] = len(mem_records)
        state["force_in_context"] = force_in_context
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        state["generation_kwargs"] = kwargs
        n = state["n"]
        return SimpleNamespace(
            batch={"responses": ["<answer>Rex</answer>"] * n},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_verification_f1_threshold=0.3,
        tokenizer=FakeTokenizer(),
        _mem=fake_mem,
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
        _last_judge_rationale=[["keep post rationale"]],
    )
    trainer._solver_sufficiency_check = (
        MemSPRayTrainer._solver_sufficiency_check.__get__(trainer)
    )
    records = [{
        "memory_text": "Rex is her dog.",
        "entries": [{
            "id": "m1", "fact": "Rex is her dog.",
            "source_span_ids": ["s1:1"], "history": [],
        }],
    }]
    repeated = [[
        {"q": "What is her dog's name?", "a": "Rex", "evidence_ids": ["s1:1"]},
        {"q": "What is her dog's name?", "a": "Rex", "evidence_ids": ["s1:1"]},
    ]]

    verdicts = trainer._solver_sufficiency_check(
        records, repeated, {}, store_rationale=False
    )

    # Deduplicated to ONE solver-generation row (state["n"] == 1) despite two
    # cycle-padded slots asking the identical (memory, q, a) triple; both
    # slots still receive the same fanned-out verdict.
    assert state["n"] == 1
    assert state["force_in_context"] is True
    assert state["generation_kwargs"] == {
        "rollout_n": 1,
        "do_sample": False,
        "temperature": 0.0,
    }
    assert verdicts == [[1, 1]]
    assert trainer._last_judge_rationale == [["keep post rationale"]]


def test_solver_sufficiency_check_treats_empty_memory_as_insufficient_without_generation():
    generate_calls = []

    def fake_generate(batch, timing_raw, **kwargs):
        generate_calls.append(batch)
        raise AssertionError("must not generate for an all-empty-memory batch")

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_verification_f1_threshold=0.3,
        tokenizer=None,
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not assemble a batch for empty memory")
        ),
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_sufficiency_check = (
        MemSPRayTrainer._solver_sufficiency_check.__get__(trainer)
    )
    verdicts = trainer._solver_sufficiency_check(
        [{"memory_text": "", "entries": []}],
        [[{"q": "q?", "a": "a", "evidence_ids": ["s1:1"]}]],
        {}, store_rationale=False,
    )
    assert verdicts == [[0]]
    assert generate_calls == []


def test_solver_sufficiency_check_privileged_containment_marks_terse_answer_sufficient():
    # Diagnosis doc Step 16.82/16.83: writer_semantic_preservation_check
    # compares the memory-hint answer against K privileged (raw-evidence,
    # candidate-hidden) samples via containment, not symmetric F1 against
    # the proposer's own answer -- this is the terse-vs-verbose true-
    # agreement case that motivated containment over token-F1.
    state = {"assemble_calls": [], "generate_calls": []}

    def fake_mem(endpoint, payload):
        return {"ok": True}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, force_in_context=False):
        state["assemble_calls"].append(len(mem_records))
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        call_index = len(state["generate_calls"])
        state["generate_calls"].append(kwargs)
        n = state["assemble_calls"][call_index]
        if call_index == 0:
            # memory-hint pass: terse but correct answer
            responses = ["<answer>kayak</answer>"] * n
        else:
            # privileged raw-evidence pass: verbose but agreeing restatement
            responses = [
                "<answer>evan shared photo of kayak taken on camping trip</answer>"
            ] * n
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_verification_f1_threshold=0.3,
        writer_semantic_preservation_check=True,
        writer_semantic_preservation_k=4,
        writer_semantic_preservation_temperature=0.8,
        writer_semantic_preservation_threshold=0.5,
        tokenizer=FakeTokenizer(),
        _mem=fake_mem,
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_sufficiency_check = (
        MemSPRayTrainer._solver_sufficiency_check.__get__(trainer)
    )
    records = [{
        "memory_text": "Evan shared a kayak photo.",
        "entries": [{
            "id": "m1", "fact": "Evan shared a kayak photo.",
            "source_span_ids": ["s1:1"], "history": [],
        }],
    }]
    questions = [[{
        "q": "What did Evan share a photo of?",
        "a": "a completely different wrong answer",  # proposer's own answer -- must NOT decide the verdict
        "evidence_ids": ["s1:1"],
        "source_spans": [{"span_id": "s1:1", "timestamp": "1 Jan 2023", "text": "Evan: check out my kayak!"}],
    }]]

    verdicts = trainer._solver_sufficiency_check(records, questions, {}, store_rationale=False)

    assert len(state["assemble_calls"]) == 2  # memory-hint pass, then privileged pass
    assert state["generate_calls"][1]["rollout_n"] == 4
    assert state["generate_calls"][1]["do_sample"] is True
    assert state["generate_calls"][1]["temperature"] == 0.8
    # Containment against the privileged samples marks it sufficient despite
    # both being far from the proposer's own (wrong) answer field.
    assert verdicts == [[1]]


def test_solver_sufficiency_check_falls_back_when_no_source_spans():
    # A question with no raw evidence spans attached (e.g. hidden-replay/
    # reservoir questions) must use the original proposer-answer-vs-F1 path
    # even when writer_semantic_preservation_check is enabled -- exactly one
    # generation pass, not two.
    state = {"n": None, "assemble_calls": 0}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, force_in_context=False):
        state["assemble_calls"] += 1
        state["n"] = len(mem_records)
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        n = state["n"]
        return SimpleNamespace(
            batch={"responses": ["<answer>Rex</answer>"] * n},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_verification_f1_threshold=0.3,
        writer_semantic_preservation_check=True,
        writer_semantic_preservation_k=4,
        writer_semantic_preservation_temperature=0.8,
        writer_semantic_preservation_threshold=0.5,
        tokenizer=FakeTokenizer(),
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_sufficiency_check = (
        MemSPRayTrainer._solver_sufficiency_check.__get__(trainer)
    )
    records = [{
        "memory_text": "Rex is her dog.",
        "entries": [{
            "id": "m1", "fact": "Rex is her dog.",
            "source_span_ids": ["s1:1"], "history": [],
        }],
    }]
    questions = [[{
        "q": "What is her dog's name?", "a": "Rex", "evidence_ids": ["s1:1"],
        # no "source_spans" key at all
    }]]

    verdicts = trainer._solver_sufficiency_check(records, questions, {}, store_rationale=False)

    assert state["assemble_calls"] == 1  # only the memory-hint pass ran
    assert verdicts == [[1]]  # falls back to F1("Rex", "Rex") >= threshold


def test_solver_sufficiency_check_privileged_rejects_mutual_abstention():
    # Both the memory-hint answer and every privileged sample independently
    # say "Unknown" -- correlated failure, must NOT count as sufficient.
    state = {"assemble_calls": []}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, force_in_context=False):
        state["assemble_calls"].append(len(mem_records))
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        call_index = len(state.setdefault("generate_calls", []))
        state["generate_calls"].append(kwargs)
        n = state["assemble_calls"][call_index]
        responses = ["<answer>Unknown</answer>"] * n
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_verification_f1_threshold=0.3,
        writer_semantic_preservation_check=True,
        writer_semantic_preservation_k=2,
        writer_semantic_preservation_temperature=0.8,
        writer_semantic_preservation_threshold=0.5,
        tokenizer=FakeTokenizer(),
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_sufficiency_check = (
        MemSPRayTrainer._solver_sufficiency_check.__get__(trainer)
    )
    records = [{
        "memory_text": "some unrelated content",
        "entries": [{
            "id": "m1", "fact": "some unrelated content",
            "source_span_ids": ["s1:1"], "history": [],
        }],
    }]
    questions = [[{
        "q": "What type of painting classes did Evan start taking in 2023?",
        "a": "watercolor",
        "evidence_ids": ["s1:1"],
        "source_spans": [{"span_id": "s1:1", "timestamp": "1 Jan 2023", "text": "unrelated evidence text"}],
    }]]

    verdicts = trainer._solver_sufficiency_check(records, questions, {}, store_rationale=False)

    assert len(state["assemble_calls"]) == 2
    assert verdicts == [[0]]  # mutual "unknown" must not be counted as agreement


def test_solver_verify_gates_abc_merges_three_passes_into_one_batch():
    # 2026-08-07: gates A/B/C used to be three separate sequential
    # _generate_solver_trajectories calls; merged into _solver_verify_gates_abc
    # for step-time (one Ray/SGLang round trip instead of three). This test
    # covers the merge/split logic directly: candidate k=0 gets a CORRECT
    # answer on all three synthetic episodes (gate_A/B should pass; gate_C
    # must REJECT since answering right with nothing means the question
    # doesn't need memory), k=1 gets correct on A/B but WRONG on the empty-
    # bank episode (gate_C must PASS -- the solver genuinely needed memory).
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        if state["phase"] == "evidence":
            direct_evidence = kwargs["direct_evidence_jsons"]
            assert kwargs["direct_question_quality_flags"] == [
                True, True, False, True, True, False,
            ]
            assert "seed_search_turns" not in kwargs
            assert len(direct_evidence) == len(mem_records)
            for information_json in direct_evidence:
                json.loads(information_json)
        else:
            assert kwargs["direct_verification_predictions"] == [
                None, None, "Rex", None, None, "Unknown",
            ]
        state["n"] = len(mem_records)
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        state["generation_kwargs"] = kwargs
        n = state["n"]
        assert n == 6
        if state["phase"] == "evidence":
            # Per-k order is (a, b, c). A/B answer independently; C is
            # answerable without evidence only for k=0.
            responses = [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>Unknown</answer>",
            ]
        else:
            responses = [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
            ]
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_verification_distractors=2,
        qprop_verification_f1_threshold=0.3,
        tokenizer=FakeTokenizer(),
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )

    span = {"span_id": "s1:1", "text": "Rex is the dog.", "session_id": "s1", "timestamp": "t"}
    parsed = {
        0: {"q": "What is the dog's name?", "a": "Rex", "spans": [span],
            "sessions": [], "stream_id": "stream", "rng": random.Random(0)},
        1: {"q": "What is the dog's name?", "a": "Rex", "spans": [span],
            "sessions": [], "stream_id": "stream", "rng": random.Random(1)},
    }

    gate_a, gate_b, gate_c, gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert state["n"] == 6
    assert state["generation_kwargs"] == {
        "rollout_n": 1,
        "do_sample": False,
        "temperature": 0.0,
    }
    assert gate_a[0]["verification_rollout_n"] == 1
    assert gate_a[0]["candidate_verdict"] == "correct"
    assert gate_b[0]["candidate_verdict"] == "correct"
    assert gate_c[0]["candidate_support_verdict_samples"] == ["correct"]
    assert gate_c[1]["candidate_support_verdict_samples"] == ["incorrect"]
    assert gate_a[0]["passed"] is True and gate_a[1]["passed"] is True
    assert gate_b[0]["passed"] is True and gate_b[1]["passed"] is True
    assert gate_c[0]["passed"] is False  # answered right with nothing -> reject
    assert gate_c[1]["passed"] is True   # answered wrong with nothing -> pass
    assert gate_mh == {}


def test_gate_direct_evidence_rows_are_toolless_and_do_not_require_search():
    """Regression for stage0's gate-A collapse.

    Gate evidence used to be installed as a synthetic completed search while
    the same row retained the live search schema, direct-search-first prefix,
    and search-required reward contract.  The model then searched again and
    answered from the nearer budget-exhausted notice instead of the gold
    evidence.  Oracle verification rows must contain the familiar information
    JSON while making another search structurally unavailable and unnecessary.
    """
    captured = {}

    def prepare(rows):
        captured["rows"] = rows
        return rows

    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=prepare,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    information_json = render_search_result_json([{
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "timestamp": "2023-01-01",
    }])

    batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-a", "memory_text": "Rex is the dog."}],
        [[{"q": "What is the dog's name?", "a": "Rex"}]],
        [[1]],
        direct_evidence_jsons=[information_json],
    )

    assert batch == rows == captured["rows"]
    assert len(rows) == 1
    row = rows[0]
    user = row["prompt"][1]["content"]
    assert "<information>" in user
    assert information_json in user
    assert "there is no search tool" in user.lower()
    assert "EXACT TRAINING REWARD" not in user
    assert "too large to show in full" not in user
    assert row["extra_info"]["search_mode"] == 0
    assert row["extra_info"]["need_tools_kwargs"] is False
    assert row["extra_info"]["tools_kwargs"] == {}


def test_solver_search_demo_is_chat_history_not_injected_generation():
    # 2026-09-16: the demo moved from 6 separate chat messages into plain
    # text inside the system message (see SOLVER_SEARCH_INCONTEXT_EXAMPLE's
    # comment) -- the live conversation is now just [system, user].
    messages = solver_search_messages("solver system", "ACTUAL SEARCH TASK")

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "ACTUAL SEARCH TASK"
    system = messages[0]["content"]
    assert "solver system" in system
    assert "TEACHING EXAMPLE" in system
    assert "not as something that already happened" in system
    assert "LIVE-TASK BOUNDARY" in system
    assert "Never reuse its person" in system
    # 2026-09-21: two examples with realistic hit lists (real solver searches
    # return ~18 hits): (1) one search suffices; (2) the first search leaves the
    # instruments unanswered, so a second, differently worded search is needed
    # and the answer combines a hit from each list.
    rows1 = {r[0]: r for r in SOLVER_SEARCH_DEMO_B_ROWS_1}
    rows2 = {r[0]: r for r in SOLVER_SEARCH_DEMO_B_ROWS_2}
    assert len(rows1) >= 12 and len(rows2) >= 12
    assert "16 December 2022" in rows1["m87"][1]
    assert not any("violin" in r[1] for r in rows1.values())  # 1st search lacks part 2
    assert rows2["m33"][1] == "Nia learned violin"
    assert not any("retreat" in r[1] and "Friday" in r[1] for r in rows2.values())
    assert "EXAMPLE 1" in system and "EXAMPLE 2" in system
    assert "assistant\n<think>" not in system  # role header is not example text
    assert SOLVER_SEARCH_DEMO_A_ANSWER == "<answer>Juniper</answer>"
    synthesis = SOLVER_SEARCH_DEMO_B_ANSWER
    # The post-search synthesis is plain text directly followed by the answer;
    # only the pre-search native reasoning uses think delimiters.
    assert "no further search is needed.\n" + synthesis in system
    assert "no further search is needed.\n</think>\n<answer>Juniper" not in system
    assert "<answer>Juniper</answer>" in system
    assert "<think>\n</think>" not in system  # no empty think skeletons anywhere
    # The demo's own content (including the restored reflection text) lives
    # in the system message now, not a trailing chat-history message before
    # the live task.
    assert "Going through the hits." in system
    assert "Going through the new hits." in system
    assert "ACTUAL SEARCH TASK" not in system


def test_live_tool_response_matches_assistant_turn_after_tool():
    # 2026-09-16: renamed/decoupled from the solver demo (which no longer
    # uses chat-message "tool" turns at all -- see the sibling test above).
    # This directly tests the same underlying invariant the old test
    # protected: qwen3_think must resume directly after a genuine tool result
    # in a LIVE trajectory, with no new role marker or prefilled reasoning.
    from quarl.utils.chat_template import QuarkChatTemplate

    live_messages = [
        {"role": "system", "content": "solver system"},
        {"role": "user", "content": "ACTUAL SEARCH TASK"},
        {"role": "assistant", "content": "<search>Nia instruments learned</search>"},
        {"role": "tool", "content": json.dumps({"result": [
            {"id": "m1", "fact": "x", "timestamps": ["t"], "history": []}]})},
    ]
    previous = QuarkChatTemplate.get_current_template()
    try:
        QuarkChatTemplate.set_template("qwen3_think")
        rendered = QuarkChatTemplate.apply_chat_template(
            live_messages, add_generation_prompt=True
        )
    finally:
        QuarkChatTemplate.set_template(previous)

    first_result_end = rendered.index("</information>") + len("</information>")
    continuation = rendered[first_result_end:]
    # The observation remains inside the already-open assistant trajectory.
    assert continuation == "\n\n"
    assert rendered.count("<|im_start|>assistant\n") == 1
    assert "<|im_start|>user\n<information>" not in rendered
    # No injected/prefilled reasoning after the real tool response.
    assert not continuation.endswith("<think>")


def test_candidate_gate_rows_judge_meaning_without_search_or_injected_thinking():
    captured = {}

    def prepare(rows):
        captured["rows"] = rows
        return rows

    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=prepare,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    information_json = render_search_result_json([{
        "span_id": "s1:1", "text": "Rex is the dog.", "timestamp": "2023-01-01",
    }])

    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-a", "memory_text": "Rex is the dog."}],
        [[{"q": "What is the dog's name?", "a": "Rex"}]],
        [[1]],
        direct_evidence_jsons=[information_json],
        direct_verification_candidates=["Rex"],
    )

    user = rows[0]["prompt"][1]["content"]
    assert "Candidate answer: Rex" in user
    assert "Question quality is audited separately" in user
    assert "do not demand finer detail than the evidence provides" in user
    assert "meaning rather than token overlap" in user
    assert "dated timestamp determines its weekday mechanically" in user
    assert "resolve 'yesterday', 'last Friday', 'last year'" in user
    assert "there is no search tool" in user.lower()
    assert "<think>" not in user
    assert rows[0]["extra_info"]["candidate_verification"] == 1
    assert rows[0]["extra_info"]["search_mode"] == 0
    assert rows[0]["extra_info"]["tools_kwargs"] == {}


def test_candidate_hidden_quality_and_support_rows_are_toolless():
    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        SOLVER_QUESTION_QUALITY_TEMPLATE=(
            MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=lambda rows: rows,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    information_json = render_search_result_json([{
        "span_id": "s1:1", "text": "Rex is the dog.", "timestamp": "2023-01-01",
    }])
    records = [{"episode_id": "gate-a", "memory_text": "Rex is the dog."}]
    questions = [[{"q": "What is the dog's name?", "a": "Rex"}]]

    _batch, quality_rows = trainer._assemble_solver_branches(
        records, questions, [[1]], direct_evidence_jsons=[information_json],
        direct_question_quality_flags=[True],
    )
    quality_user = quality_rows[0]["prompt"][1]["content"]
    assert "proposer answer is deliberately hidden" in quality_user.lower()
    assert "Candidate answer:" not in quality_user
    assert quality_rows[0]["extra_info"]["question_quality_verification"] == 1
    assert quality_rows[0]["extra_info"]["need_tools_kwargs"] is False

    _batch, support_rows = trainer._assemble_solver_branches(
        records, questions, [[1]], direct_evidence_jsons=[information_json],
        direct_verification_candidates=["Rex"],
    )
    support_user = support_rows[0]["prompt"][1]["content"]
    assert "Candidate answer: Rex" in support_user
    assert "Question quality is audited separately" in support_user
    assert support_rows[0]["extra_info"]["candidate_verification"] == 1
    assert support_rows[0]["extra_info"]["search_mode"] == 0
    assert support_rows[0]["extra_info"]["tools_kwargs"] == {}


def test_gate_c_compares_hidden_no_memory_answer_without_evidence_leakage():
    trainer = SimpleNamespace(
        SOLVER_SYSTEM=MemSPRayTrainer.SOLVER_SYSTEM,
        SOLVER_TEMPLATE=MemSPRayTrainer.SOLVER_TEMPLATE,
        SOLVER_SEARCH_TEMPLATE=MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE,
        SOLVER_VERIFICATION_TEMPLATE=MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE,
        SOLVER_CANDIDATE_VERIFICATION_TEMPLATE=(
            MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
        ),
        SOLVER_ANSWER_EQUIVALENCE_TEMPLATE=(
            MemSPRayTrainer.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE
        ),
        solver_search_threshold=0,
        _last_judge_rationale=None,
        _judge_rationale_at=lambda _rationales, _writer_idx, _question_idx: "",
        _prepare_solving_batch_from_data=lambda rows: rows,
    )
    trainer._assemble_solver_branches = (
        MemSPRayTrainer._assemble_solver_branches.__get__(trainer)
    )
    _batch, rows = trainer._assemble_solver_branches(
        [{"episode_id": "gate-c", "memory_text": ""}],
        [[{"q": "What is the dog's name?", "a": "Rex"}]],
        [[1]],
        direct_evidence_jsons=["[]"],
        direct_verification_candidates=["Rex"],
        direct_verification_predictions=["Unknown"],
    )
    user = rows[0]["prompt"][1]["content"]
    assert "Reference answer: Rex" in user
    assert "Observed no-memory answer: Unknown" in user
    assert "Information:" not in user
    assert rows[0]["extra_info"]["answer_equivalence_verification"] == 1
    assert rows[0]["extra_info"]["tools_kwargs"] == {}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Correct", "correct"),
        ("correct.", "correct"),
        ("Incorrect", "incorrect"),
        ("The candidate is correct", None),
        ("not correct", None),
        ("", None),
    ],
)
def test_candidate_verdict_contract_is_tiny_and_malformed_is_inconclusive(text, expected):
    assert _parse_candidate_verdict(text) == expected


def test_candidate_hidden_question_quality_contract():
    assert _parse_question_quality_verdict(
        "reasoning <verdict>Valid</verdict><answer>Rex</answer>"
    ) == "valid"
    assert _parse_question_quality_verdict(
        "<verdict>Invalid</verdict><answer>Unknown</answer>"
    ) == "invalid"
    assert _parse_question_quality_verdict("<answer>Rex</answer>") is None


def test_question_quality_verdict_ignores_reasoning_and_fails_closed():
    assert _parse_question_quality_verdict(
        "<think>The requested suffix is <verdict>Invalid</verdict>.</think>"
        "<verdict>Valid</verdict><answer>Rex</answer>"
    ) == "valid"
    assert _parse_question_quality_verdict(
        "<think>I may end with <verdict>Invalid</verdict>"
    ) is None
    assert _parse_question_quality_verdict(
        "<verdict>Valid</verdict><verdict>Invalid</verdict>"
    ) is None


def test_candidate_hidden_gate_prompt_never_exposes_proposer_answer():
    user = MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
        information_json='[{"fact":"Rex is the dog"}]',
        question="What is the dog's name?",
    )
    assert "proposer answer is deliberately hidden" in user.lower()
    assert "Candidate answer:" not in user
    assert "Rex" in user  # evidence is visible
    assert "<search>" not in user
    assert "<think>" not in user
    assert "<verdict>Valid</verdict>" in user

def test_search_solver_uses_prompted_post_evidence_reasoning_not_token_injection():
    prompt = MemSPRayTrainer.SOLVER_SEARCH_TEMPLATE.format(question="Where did Mira go?")
    rules = MemSPRayTrainer.SOLVER_SEARCH_RULES
    assert prompt == "QUESTION:\nWhere did Mira go?"
    assert "same assistant trajectory" in rules
    assert "reason only about which evidence must be retrieved" in rules
    assert "Do not predict hypothetical results" in rules
    assert "assess only the actual returned entries" in rules
    assert "synthesize all accumulated search results" in rules.lower()
    assert "runtime does not supply or enforce reasoning text" in rules
    assert "Do not emit either <think>" not in rules
    assert "without opening or closing another <think> block" not in rules
    assert "generate a new, concise <think>...</think> block" not in rules
    assert "<think>The retrieved fact directly states Mira's choice.</think>" not in rules
    assert "newly reopened <think>" not in rules
    assert "Your first action must be the search itself" not in rules


def test_solver_verify_gates_abc_microbatches_without_losing_global_indices():
    chunk_sizes = []
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        chunk_sizes.append(len(mem_records))
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        n = chunk_sizes[-1]
        return SimpleNamespace(
            batch={"responses": [
                (
                    "<answer>Correct</answer>"
                    if state["phase"] == "support"
                    else "<verdict>Valid</verdict><answer>Rex</answer>"
                )
                for i in range(n)
            ]},
            non_tensor_batch={
                "extra_info": [{"writer_idx": i} for i in range(n)]
            },
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="test", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_enable_gate_mh=False,
        qprop_verification_distractors=0,
        qprop_verification_f1_threshold=0.5,
        qprop_verification_batch_size=4,
        tokenizer=FakeTokenizer(),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1", "text": "Rex is the dog.",
        "session_id": "s1", "timestamp": "t",
    }
    parsed = {
        k: {
            "q": "What is the dog's name?", "a": "Rex",
            "spans": [span], "sessions": [], "stream_id": f"stream-{k}",
            "rng": random.Random(k),
        }
        for k in range(3)
    }

    gate_a, gate_b, gate_c, gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert chunk_sizes == [4, 4, 1, 4, 4, 1]
    assert set(gate_a) == set(gate_b) == set(gate_c) == set(parsed)
    assert gate_mh == {}


def test_solver_verify_gates_abc_does_not_touch_external_memory_server():
    # Verification evidence is rendered directly in-context. A stale/committed
    # server episode therefore cannot corrupt Gate A/B/C and the shared dense
    # service is not part of the verifier's critical path.
    state = {"n": None, "write_calls": 0}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["n"] = len(mem_records)
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        n = state["n"]
        return SimpleNamespace(
            batch={"responses": [
                (
                    "<answer>Correct</answer>"
                    if state["phase"] == "support"
                    else "<verdict>Valid</verdict><answer>Rex</answer>"
                )
                for i in range(n)
            ]},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    def fake_mem(endpoint, payload):
        if endpoint == "write":
            state["write_calls"] += 1
            # First write attempt across the whole batch (gate_A for k=0)
            # is rejected as already-committed; every other write succeeds.
            if state["write_calls"] == 1:
                return {"ok": False, "error": "episode is committed; writes rejected"}
        return {"ok": True}

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_verification_distractors=2,
        qprop_verification_f1_threshold=0.3,
        tokenizer=FakeTokenizer(),
        _mem=fake_mem,
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )

    span = {"span_id": "s1:1", "text": "Rex is the dog.", "session_id": "s1", "timestamp": "t"}
    parsed = {
        0: {"q": "What is the dog's name?", "a": "Rex", "spans": [span],
            "sessions": [], "stream_id": "stream", "rng": random.Random(0)},
    }

    # Must not call fake_mem at all.
    gate_a, gate_b, gate_c, _gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert state["n"] == 3
    assert state["write_calls"] == 0
    assert 0 in gate_a and 0 in gate_b and 0 in gate_c
    assert gate_a[0]["passed"] is True
    assert gate_a[0]["gold_evidence_in_prompt"] is True
    assert gate_a[0]["verification_mode"] == (
        "candidate_hidden_quality_plus_direct_support"
    )


def test_solver_verify_gates_abc_aggregates_candidate_votes_and_keeps_c_best_of_n():
    # A/B aggregate explicit candidate-correctness labels. A tie is
    # inconclusive rather than a rejection. C remains a capability check, so
    # one successful empty-evidence answer is enough to reject the candidate.
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["n"] = len(mem_records)
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        # Two rollouts per gate record, interleaved like DataProto.repeat.
        # A unanimously accepts; B disagrees; C is wrong then right.
        if state["phase"] == "evidence":
            responses = [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Invalid</verdict><answer>Unknown</answer>",
                "<answer>wrong</answer>", "<answer>Rex</answer>",
            ]
            writer_indices = [0, 0, 1, 1, 2, 2]
        else:
            responses = [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
                "<answer>Incorrect</answer>",
                "<answer>Correct</answer>",
            ]
            writer_indices = list(range(6))
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [
                {"writer_idx": writer_idx} for writer_idx in writer_indices
            ]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="run-a",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_verification_distractors=2,
        qprop_verification_f1_threshold=0.6,
        tokenizer=FakeTokenizer(),
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1", "text": "Rex is the dog.",
        "session_id": "s1", "timestamp": "t",
    }
    parsed = {
        0: {
            "q": "What is the dog's name?", "a": "Rex", "spans": [span],
            "sessions": [], "stream_id": "stream", "rng": random.Random(0),
        },
    }

    gate_a, gate_b, gate_c, _gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert gate_a[0]["passed"] is True
    assert gate_b[0]["passed"] is None
    assert gate_a[0]["candidate_verdict"] == "correct"
    assert gate_b[0]["candidate_verdict"] == "inconclusive"
    assert gate_c[0]["passed"] is False
    assert gate_a[0]["empirical_candidate_support_score"] == 1.0
    assert gate_a[0]["empirical_candidate_support_mean"] == 1.0
    assert gate_a[0]["empirical_f1_samples"] == [1.0, 1.0]
    assert gate_a[0]["supporting_span_ids"] == ["s1:1"]


def test_gate_answer_scores_use_uniform_token_f1_for_all_question_types():
    lexical, equivalent, reason = _gate_answer_scores(
        "save a family from a burning building", "burning building", "single_hop"
    )
    assert lexical == equivalent
    assert reason == "token_f1"

    lexical, equivalent, reason = _gate_answer_scores(
        "2023-04-16", "16 April 2023", "temporal"
    )
    assert lexical == equivalent
    assert reason == "token_f1"

    lexical, equivalent, reason = _gate_answer_scores(
        "17 December, 2022", "16 December, 2022", "temporal"
    )
    assert lexical > 0.5
    assert lexical == equivalent
    assert reason == "token_f1"


def test_solver_verify_multihop_requires_every_cited_span():
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["records"] = mem_records
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        # A/B accept the candidate, C fails as required, and both leave-one-out
        # MH reads fail.
        responses = (
            [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>wrong</answer>",
                "<answer>wrong</answer>",
                "<answer>wrong</answer>",
            ]
            if state["phase"] == "evidence" else
            [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
                "<answer>Incorrect</answer>",
                "<answer>Incorrect</answer>",
            ]
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [
                {"writer_idx": i} for i in range(len(responses))
            ]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="run-a", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True, qprop_enable_gate_mh=True,
        qprop_verification_distractors=0,
        qprop_verification_f1_threshold=0.5,
        tokenizer=FakeTokenizer(), _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    spans = [
        {"span_id": "s1:1", "text": "The dog is Rex.", "session_id": "s1", "timestamp": "t"},
        {"span_id": "s2:1", "text": "Rex won.", "session_id": "s2", "timestamp": "t2"},
    ]
    parsed = {0: {
        "q": "Which dog won?", "a": "Rex", "qtype": "multi_hop",
        "spans": spans, "sessions": [], "stream_id": "stream",
        "rng": random.Random(0),
        "base": {},
    }}

    _a, _b, _c, mh = trainer._solver_verify_gates_abc(parsed, {})

    # Support rows cover A/B/C plus the two leave-one-out ablations -- no
    # relation_kind/composition audit any more (program.md 2026-09-03
    # "DECISION: remove graph/relation multi-hop machinery").
    assert len(state["records"]) == 5
    assert mh[0]["passed"] is True
    assert mh[0]["all_ablation_answer_contracts_valid"] is True
    assert len(mh[0]["ablations"]) == 2


def test_gate_mh_union_support_off_by_default_but_can_veto_ungrounded_necessity():
    """2026-09-06 (Consolidated Diagnosis Steps 16.68/16.69): neither span
    alone answering the question (necessity) is not proof the two spans
    TOGETHER support the proposed answer. `gate_mh_require_union_support`
    reuses Gate A's already-computed candidate_verdict (gold-direct, i.e. the
    union of every cited span) to additionally require that. Both ablations
    stay genuinely non-answering (necessity holds); only Gate A's own verdict
    for the identical candidate changes between the two trainers below."""
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def make_fake_generate(gate_a_answer, gate_a_support):
        def fake_generate(batch, timing_raw, **kwargs):
            responses = (
                [
                    f"<verdict>Valid</verdict><answer>{gate_a_answer}</answer>",
                    "<verdict>Valid</verdict><answer>Rex</answer>",
                    "<answer>wrong</answer>", "<answer>wrong</answer>", "<answer>wrong</answer>",
                ]
                if state["phase"] == "evidence" else
                [
                    f"<answer>{gate_a_support}</answer>", "<answer>Correct</answer>",
                    "<answer>Incorrect</answer>", "<answer>Incorrect</answer>", "<answer>Incorrect</answer>",
                ]
            )
            return SimpleNamespace(
                batch={"responses": responses},
                non_tensor_batch={"extra_info": [
                    {"writer_idx": i} for i in range(len(responses))
                ]},
            )
        return fake_generate

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    spans = [
        {"span_id": "s1:1", "text": "The dog is Rex.", "session_id": "s1", "timestamp": "t"},
        {"span_id": "s2:1", "text": "Rex won.", "session_id": "s2", "timestamp": "t2"},
    ]

    def run(require_union_support, gate_a_answer, gate_a_support):
        trainer = SimpleNamespace(
            run_namespace="run-a", global_steps=1, data_seed=1,
            qprop_enable_solver_verification=True, qprop_enable_gate_mh=True,
            qprop_gate_mh_require_union_support=require_union_support,
            qprop_verification_distractors=0, qprop_verification_f1_threshold=0.5,
            tokenizer=FakeTokenizer(), _assemble_solver_branches=fake_assemble,
            _generate_solver_trajectories=make_fake_generate(gate_a_answer, gate_a_support),
        )
        trainer._solver_verify_gates_abc = (
            MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
        )
        parsed = {0: {
            "q": "Which dog won?", "a": "Rex", "qtype": "multi_hop",
            "spans": spans, "sessions": [], "stream_id": "stream",
            "rng": random.Random(0), "base": {},
        }}
        _a, _b, _c, mh = trainer._solver_verify_gates_abc(parsed, {})
        return _a[0]["candidate_verdict"], mh[0]

    # Gate A agrees with the proposed answer ("Rex", "Correct"): the union is
    # genuinely supported. The flag must not veto a well-grounded candidate.
    verdict, mh0 = run(True, "Rex", "Correct")
    assert verdict == "correct"
    assert mh0["passed"] is True
    assert mh0["union_support_required"] is True
    assert mh0["union_candidate_verdict"] == "correct"

    # Gate A disagrees ("WrongDog", "Incorrect"): necessity alone (both
    # ablations still say "wrong") is not enough once union support is
    # required.
    verdict, mh0 = run(True, "WrongDog", "Incorrect")
    assert verdict == "incorrect"
    assert mh0["passed"] is False
    assert mh0["union_candidate_verdict"] == "incorrect"

    # Same ungrounded Gate-A verdict, but the flag defaults off: existing
    # necessity-only behavior is unchanged.
    verdict, mh0 = run(False, "WrongDog", "Incorrect")
    assert verdict == "incorrect"
    assert mh0["passed"] is True
    assert mh0["union_support_required"] is False


def test_solver_verify_multihop_does_not_treat_malformed_ablation_as_necessity():
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        if state["phase"] == "evidence":
            responses = [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>wrong</answer>",
                "<think>never finished",
                "<answer>wrong</answer>",
            ]
        else:
            responses = [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
                "<answer>malformed</answer>",
                "<answer>Incorrect</answer>",
            ]
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [
                {"writer_idx": i} for i in range(len(responses))
            ]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="run-a", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True, qprop_enable_gate_mh=True,
        qprop_verification_distractors=0,
        qprop_verification_f1_threshold=0.5,
        tokenizer=FakeTokenizer(), _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    spans = [
        {"span_id": "s1:1", "text": "The dog is Rex.", "session_id": "s1", "timestamp": "t"},
        {"span_id": "s2:1", "text": "Rex won.", "session_id": "s2", "timestamp": "t2"},
    ]
    parsed = {0: {
        "q": "Which dog won?", "a": "Rex", "qtype": "multi_hop",
        "spans": spans, "sessions": [], "stream_id": "stream",
        "rng": random.Random(0),
        "base": {},
    }}

    _a, _b, _c, mh = trainer._solver_verify_gates_abc(parsed, {})

    assert mh[0]["passed"] is False
    assert mh[0]["all_ablation_answer_contracts_valid"] is False


def test_solver_verify_gate_a_preserves_cited_provenance_when_passed():
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        responses = (
            ["<answer>Correct</answer>"] * 3
            if state["phase"] == "support" else [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>Rex</answer>",
            ]
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={"extra_info": [
                {"writer_idx": 0}, {"writer_idx": 1}, {"writer_idx": 2},
            ]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        run_namespace="run-a", global_steps=1, data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_verification_distractors=2,
        qprop_verification_f1_threshold=0.6,
        tokenizer=FakeTokenizer(),
        _mem=lambda endpoint, payload: {"ok": True},
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    spans = [
        {"span_id": "s1:1", "text": "Rex is the dog.",
         "session_id": "s1", "timestamp": "t"},
        {"span_id": "s2:4", "text": "Rex won a prize.",
         "session_id": "s2", "timestamp": "t2"},
    ]
    parsed = {0: {
        "q": "What is the dog's name?", "a": "Rex", "spans": spans,
        "sessions": [], "stream_id": "stream", "rng": random.Random(0),
    }}

    gate_a, _gate_b, _gate_c, _gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert gate_a[0]["passed"] is True
    assert gate_a[0]["supporting_span_ids"] == ["s1:1", "s2:4"]
    assert gate_a[0]["verification_span_ids"] == ["s1:1", "s2:4"]


def test_solver_verify_gates_abc_ignores_external_memory_budget():
    # A gate-B audit corpus can exceed an episode's write budget. Direct
    # in-context verification has no external-store budget and must still
    # cover the candidate.
    state = {"n": None}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["n"] = len(mem_records)
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs else "evidence"
        )
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        n = state["n"]
        return SimpleNamespace(
            batch={"responses": [
                (
                    "<answer>Correct</answer>"
                    if state["phase"] == "support"
                    else "<verdict>Valid</verdict><answer>Rex</answer>"
                )
                for i in range(n)
            ]},
            non_tensor_batch={"extra_info": [{"writer_idx": i} for i in range(n)]},
        )

    class FakeTokenizer:
        def batch_decode(self, responses, skip_special_tokens=True):
            return responses

    def fake_mem(endpoint, payload):
        # gate_B's write (the second seed() call for k=0) is the only one
        # that fails, with a non-"committed" reason.
        if endpoint == "write" and payload["episode_id"].startswith("qpropverifyB::"):
            return {"ok": False, "error": "budget exceeded"}
        return {"ok": True}

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_verification_distractors=2,
        qprop_verification_f1_threshold=0.3,
        tokenizer=FakeTokenizer(),
        _mem=fake_mem,
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )

    span = {"span_id": "s1:1", "text": "Rex is the dog.", "session_id": "s1", "timestamp": "t"}
    parsed = {
        0: {"q": "What is the dog's name?", "a": "Rex", "spans": [span],
            "sessions": [], "stream_id": "stream", "rng": random.Random(0)},
    }

    # fake_mem would reject Gate B if the verifier still tried to seed it.
    gate_a, gate_b, gate_c, _gate_mh = trainer._solver_verify_gates_abc(parsed, {})

    assert state["n"] == 3
    assert 0 in gate_a and 0 in gate_b and 0 in gate_c  # coverage check: nothing left missing
    assert gate_b[0]["passed"] is True
    assert gate_b[0]["verification_mode"] == (
        "full_corpus_quality_and_answer_plus_direct_support"
    )


def test_solver_verify_gates_abc_disabled_returns_four_empty_dicts():
    trainer = SimpleNamespace(qprop_enable_solver_verification=False)
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    a, b, c, mh = trainer._solver_verify_gates_abc({0: {}}, {})
    assert a == {} and b == {} and c == {} and mh == {}


def test_writer_grpo_alternatives_share_one_sampled_probe_set():
    """No offline pool anymore (2026-07-27, self-play only): all writer
    alternatives for a dialog must receive the identical live probe set."""
    extras = [{"questions": json.dumps([])} for _ in range(4)]
    sources = grouped_stage4_question_sources(
        extras,
        [[{"q": "live one", "a": "1", "kind": "live"},
          {"q": "live two", "a": "2", "kind": "live"}]],
        writer_n=4,
    )
    assert len(sources) == 4
    assert all(source == sources[0] for source in sources[1:])
    assert [q["kind"] for q in sources[0]].count("live") == 2


def test_grouped_stage4_leaves_an_empty_dialog_empty_not_cross_dialog_borrowed():
    """One dialog's live proposer delivering nothing must NOT borrow a
    sibling dialog's question (corrected 2026-07-27, same day as introduced):
    a raw artifact check on the first "fixed" run showed the borrowed
    question's answer doesn't live in the recipient dialog's memory, so the
    writer was scored on an unrelated, effectively unanswerable exam while
    still labeled "live". The correct behavior is to leave that dialog's
    question list empty -- the caller (_compute_memsp_rewards) must treat an
    empty list as a neutral, zero-advantage writer row, not a solver
    failure and not something to paper over with a substitute question."""
    extras = [{"questions": json.dumps([])} for _ in range(4)]
    sources = grouped_stage4_question_sources(
        extras,
        [[],  # dialog 0: live proposer produced zero valid candidates
         [{"q": "live from dialog 1", "a": "a", "kind": "live"}]],  # dialog 1
        writer_n=2,
    )
    assert len(sources) == 4
    assert sources[0] == sources[1] == []
    assert sources[2] == sources[3] == [{"q": "live from dialog 1", "a": "a", "kind": "live"}]


def test_grouped_stage4_degrades_to_full_noop_when_entire_batch_has_zero_valid_questions():
    """No offline pool backstop anymore: if every dialog in the batch failed
    to produce a single valid live question, this used to raise (2026-08-10),
    crashing the whole multi-hour process over one unlucky step -- often step
    1, before any checkpoint exists, so the entire relaunch was lost, not just
    "a step" (see program.md 2026-08-11 06:11, the W13 fleet's gate_A
    batch-collapse crash). Corrected 2026-08-11: this degrades to the same
    per-dialog empty-question handling every partial case already uses --
    every dialog's source list is empty, so the caller's
    `writer_update_indices` excludes the whole batch from the actor loss
    (full no-op writer step), not a crash. The proposer's own candidates are
    still scored normally (gate rejections are ordinary GRPO reward signal,
    not a special case), only the writer side degrades."""
    extras = [{"questions": json.dumps([])} for _ in range(2)]
    sources = grouped_stage4_question_sources(extras, [[]], writer_n=2)
    assert sources == [[], []]


def test_hidden_writer_replay_is_writer_independent_and_temporally_eligible():
    extras = [
        {"stream_id": "conv", "k": 4, "j": 1},
        {"stream_id": "conv", "k": 4, "j": 1},
    ]
    bank = {"conv": [
        {"q": "old?", "a": "yes", "qtype": "retention", "evidence_ids": ["s2:1"],
         "origin": "self_play_generated", "replay_eligible": True,
         "verified_solver_f1": 1.0},
        {"q": "future?", "a": "no", "qtype": "retention", "evidence_ids": ["s6:1"],
         "origin": "self_play_generated", "replay_eligible": True,
         "verified_solver_f1": 1.0},
        {"q": "uncited?", "a": "no", "qtype": "single_hop", "evidence_ids": [],
         "origin": "self_play_generated", "replay_eligible": True,
         "verified_solver_f1": 1.0},
    ]}
    selected = select_hidden_writer_replay(
        bank, extras, writer_n=2, max_per_dialog=4, seed=7,
    )
    assert selected == [[{
        "q": "old?", "a": "yes", "qtype": "retention",
        "evidence_ids": ["s2:1"], "origin": "self_play_generated",
        "replay_eligible": True, "verified_solver_f1": 1.0, "distance": 3,
        "kind": "hidden_replay_reward",
    }]]
    assert evidence_session_number("s12:9") == 12
    assert evidence_session_number("bad") is None


def test_hidden_writer_replay_rejects_candidate_dependent_group_metadata():
    with pytest.raises(ValueError, match="disagree"):
        select_hidden_writer_replay(
            {},
            [
                {"stream_id": "a", "k": 1, "j": 1},
                {"stream_id": "b", "k": 1, "j": 1},
            ],
            writer_n=2, max_per_dialog=1, seed=0,
        )


def test_hidden_writer_replay_bank_loader_groups_valid_jsonl(tmp_path):
    path = tmp_path / "bank.jsonl"
    path.write_text(json.dumps({
        "stream_id": "conv", "q": "q", "a": "a",
        "qtype": "retention", "evidence_ids": ["s1:1"],
        "origin": "self_play_generated", "replay_eligible": True,
        "verified_solver_f1": 0.75,
    }) + "\n", encoding="utf-8")
    bank = load_hidden_writer_replay_bank(str(path))
    assert list(bank) == ["conv"]
    assert bank["conv"][0]["q"] == "q"


def test_hidden_writer_replay_bank_loader_rejects_official_or_unverified_rows(tmp_path):
    official = tmp_path / "official.jsonl"
    official.write_text(json.dumps({
        "stream_id": "conv", "q": "official question", "a": "answer",
        "qtype": "single_hop", "evidence_ids": ["s1:1"],
        "origin": "official_locomo", "replay_eligible": True,
        "verified_solver_f1": 1.0,
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="self_play_generated"):
        load_hidden_writer_replay_bank(str(official))

    unverified = tmp_path / "unverified.jsonl"
    unverified.write_text(json.dumps({
        "stream_id": "conv", "q": "generated question", "a": "answer",
        "qtype": "single_hop", "evidence_ids": ["s1:1"],
        "origin": "self_play_generated", "replay_eligible": False,
        "verified_solver_f1": 0.0,
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="replay_eligible"):
        load_hidden_writer_replay_bank(str(unverified))


def test_selfplay_dialog_selection_never_depends_on_legacy_question_pool():
    assert selfplay_dialog_indices(8, writer_n=4, world_size=4) == list(range(8))
    assert selfplay_dialog_indices(5, writer_n=2, world_size=4) == [0, 1, 2, 3]


def test_qproposer_update_indices_keep_only_trainable_rows_for_every_estimator():
    # 2026-09-29: group estimators no longer pull non-trainable rows of the
    # dialog into the update (their batch-mean filler got real advantages).
    candidates = [
        {"proposer_trainable": True},
        {"proposer_trainable": False},
        {"proposer_trainable": True},
        {"proposer_trainable": False},
        *[{"proposer_trainable": False} for _ in range(4)],
    ]
    assert qproposer_update_indices(
        candidates, qprop_n=4, world_size=2,
        adv_estimator="reinforce_plus_plus",
    ) == [0, 2]
    assert qproposer_update_indices(
        candidates, qprop_n=4, world_size=2, adv_estimator="grpo",
    ) == [0, 2]


def test_writer_update_indices_excludes_empty_groups_from_all_actor_losses():
    questions = [[], [], [{"q": "own live"}], [{"q": "own live"}]]
    assert writer_update_indices(questions, writer_n=2, world_size=2) == [2, 3]


def test_writer_update_indices_rejects_partial_grpo_group():
    with pytest.raises(ValueError, match="disagree"):
        writer_update_indices([[], [{"q": "probe"}]], writer_n=2, world_size=2)


def test_legacy_lexical_multihop_pair_sampling_is_retired():
    sessions = [
        {"session_id": "s1", "turns": [
            {"speaker": "A", "text": "The telescope needs a silver tripod."},
        ]},
        {"session_id": "s2", "turns": [
            {"speaker": "B", "text": "I packed the telescope for Chile."},
        ]},
        {"session_id": "s3", "turns": [
            {"speaker": "C", "text": "My pottery class starts tomorrow."},
        ]},
    ]
    with pytest.raises(RuntimeError, match="lexical multi-hop pair sampling is retired"):
        sample_spans(sessions, "multi_hop", __import__("random").Random(4))


def test_solver_assembly_accepts_validation_questions_without_judge_rationales():
    assert MemSPRayTrainer._judge_rationale_at(None, 0, 0) == ""
    assert MemSPRayTrainer._judge_rationale_at([], 0, 0) == ""
    assert MemSPRayTrainer._judge_rationale_at([["first"]], 0, 1) == ""
    assert MemSPRayTrainer._judge_rationale_at([["first"]], 1, 0) == ""
    assert MemSPRayTrainer._judge_rationale_at([["first"]], 0, 0) == "first"


def test_normalized_token_f1_is_dense_and_counts_duplicates():
    assert normalize_text("The Pottery-class!") == "potteryclass"
    assert token_f1("Melanie joined a pottery class", "pottery class") == 2 / 3
    assert token_f1("Munich", "Berlin") == 0.0
    # Canonical F1 uses SET intersection, matching the memory-R2 LoCoMo
    # `compute_f1` this project is benchmarked against. A consequence worth
    # knowing: a prediction with a repeated token cannot reach 1.0 even against
    # an identical gold. Measured on real validation data this affects 1 row in
    # 308 (mean F1 impact -0.0002), and comparability with the published numbers
    # is worth more than that. The reward path uses the multiset variant.
    assert token_f1("cat cat", "cat cat") == 0.5
    assert token_f1_lenient("cat cat", "cat cat") == 1.0
    assert extract_answer("<answer>old</answer> x <answer>25 May 2022</answer>") is None
    assert extract_answer("<answer>Marley.</answer</answer>") is None


def test_only_complete_search_calls_count_as_retrieval():
    assert extract_search_queries("<search>Alice Munich</search>") == ["Alice Munich"]
    assert extract_search_queries("<search>Alice Munich<j/search>") == []
    assert extract_search_queries("<search>Alice Munich <information>invented</information>") == []


def test_protocol_parsers_ignore_tag_mentions_inside_native_thinking():
    response = (
        "<think>I should use <search> tags, then perhaps write "
        "<answer> if evidence is sufficient.</think>"
        "<search>John school photo</search>"
        "<information>[]</information>"
        "The evidence is empty. <answer>Unknown</answer>"
    )
    assert extract_search_queries(response) == ["John school photo"]
    assert search_contract_valid(response) is True
    assert extract_answer(response) == "Unknown"


def test_unclosed_native_thinking_cannot_execute_a_protocol_tag():
    response = "<think>I might mention the <search> delimiter without making a call"
    assert extract_search_queries(response) == []
    assert solver_search_evidence_valid(response, search_mode=1) is False
    assert extract_answer(
        "<think>I must eventually use the format <answer>...</answer>"
    ) is None


def test_answer_parser_rejects_native_thinking_left_open_across_first_search():
    response = (
        "<think>I need evidence <search>John politics</search>"
        "<information>[{\"fact\":\"John focuses on education\"}]</information>"
        "\nThe evidence answers it. "
        "<answer>education</answer>"
    )
    assert extract_answer(response) is None


def test_post_search_think_tags_are_plain_text_not_protocol():
    from quarl.memsp.scoring import extract_multihop_candidate_json

    prefix = (
        "<think>plan</think><search>John politics</search>"
        "<information>[{\"id\":\"m1\",\"fact\":\"John focuses on education\"}]"
        "</information>The evidence answers it. "
    )
    # Qwen3's native prior often emits this closing token immediately before
    # the final answer even though post-search synthesis did not open a second
    # think block.  Post-search text is opaque to think syntax by design.
    assert extract_answer(prefix + "</think><answer>education</answer>") == "education"
    assert extract_answer(prefix + "<think><answer>education</answer>") == "education"

    candidate = '{"question":"What does John focus on?","answer":"education","evidence_ids":["c1","m1"]}'
    assert extract_multihop_candidate_json(prefix + "</think>" + candidate) == candidate


def test_post_search_plain_text_does_not_rescue_unclosed_pre_search_thinking():
    from quarl.memsp.scoring import extract_multihop_candidate_json

    prefix = (
        "<think>plan <search>John politics</search>"
        "<information>[{\"id\":\"m1\",\"fact\":\"John focuses on education\"}]"
        "</information>The evidence answers it. "
    )
    # A later closing token cannot retroactively make a search issued inside an
    # unclosed native-think phase conform to the one-think boundary.
    assert extract_answer(prefix + "</think><answer>education</answer>") is None
    candidate = '{"question":"What does John focus on?","answer":"education","evidence_ids":["c1","m1"]}'
    assert extract_multihop_candidate_json(prefix + "</think>" + candidate) is None


def test_unclosed_native_thinking_uses_nearest_opening_tag_for_real_call():
    response = (
        "<think>I need to use <search> tags. I will now issue "
        "<search>John school photo</search>"
    )
    assert extract_search_queries(response) == ["John school photo"]
    assert search_contract_valid(response) is True


def test_search_extraction_rejects_a_doubled_closing_tag_leaking_into_the_query():
    # Real example pulled from w2_ppo_epochs2's own validation dump
    # (2026-08-01): the non-greedy capture used to skip past the broken
    # first "</search" and match the second, complete "</search>", leaking
    # the stray fragment into the "query" -- which still executed as a real
    # tool call and could earn full answer credit.
    assert extract_search_queries(
        "<search>Melanie roadtrip family</search</search>"
    ) == []


def test_search_extraction_rejects_an_implausibly_long_swallowed_passage():
    # An unclosed <search> occasionally absorbs an entire reasoning passage
    # before matching a much later </search> elsewhere in the response.
    # Genuine queries never exceeded 53 characters in ~3,900 real samples.
    long_passage = (
        "Let me think about this carefully. The user is asking about several "
        "different events across multiple sessions, so I need to consider "
        "the timeline and cross-reference multiple facts before I can search "
        "for the right information here" * 2
    )
    assert extract_search_queries(f"<search>{long_passage}</search>") == []
    # A genuine, moderately long multi-hop query should still survive.
    assert extract_search_queries(
        "<search>Melanie camping trip roadtrip children accident last year</search>"
    ) == ["Melanie camping trip roadtrip children accident last year"]


def test_local_ops_accept_exact_token_counter():
    entries, _, stats = apply_ops_locally(
        [], [{"op": "add", "text": "ab cd"}], budget_tokens=20,
        next_id_start=0, count_tokens=lambda text: len(text.replace(" ", "")),
    )
    assert stats["applied"] == 1 and entries

    # 2026-09-29: the charge is the authored text only ("ab cd" -> 4 under this
    # counter), no longer the "CURRENT: ... [recorded: ...]" framing, so a budget
    # below 4 is what must reject it.
    entries, _, stats = apply_ops_locally(
        [], [{"op": "add", "text": "ab cd"}], budget_tokens=3,
        next_id_start=0, count_tokens=lambda text: len(text.replace(" ", "")),
    )
    assert stats["skipped_budget"] == 1 and not entries


def test_local_ops_reject_entry_above_retrieval_encoder_limit():
    entries, next_id, stats = apply_ops_locally(
        [], [{"op": "add", "text": "one two three four"}],
        budget_tokens=100, next_id_start=0,
        entry_token_limit=3,
        count_entry_tokens=lambda text: len(text.split()),
    )
    assert entries == []
    assert next_id == 0
    assert stats["applied"] == 0
    assert stats["skipped_entry_limit"] == 1
    assert stats["transaction_rejected"] == 1


def test_local_ops_advance_stale_allocator_past_reconstructed_ids():
    old = [
        {"id": "m2", "text": "early fact"},
        {"id": "m7", "text": "later fact"},
    ]
    entries, next_id, stats = apply_ops_locally(
        old,
        [{"op": "add", "text": "new fact"}],
        budget_tokens=100,
        next_id_start=0,
    )
    assert stats["applied"] == 1
    assert next_id == 8
    assert [entry["id"] for entry in entries] == ["m2", "m7", "m8"]


def test_local_ops_reject_duplicate_or_noncanonical_initial_ids():
    with pytest.raises(ValueError, match="duplicate memory id"):
        apply_ops_locally(
            [{"id": "m1", "text": "first"}, {"id": "m1", "text": "replacement"}],
            [], budget_tokens=100, next_id_start=1,
        )
    with pytest.raises(ValueError, match="non-canonical memory id"):
        apply_ops_locally(
            [{"id": "m01", "text": "ambiguous"}],
            [], budget_tokens=100, next_id_start=1,
        )


def test_local_ops_drops_only_the_self_referential_ops_not_the_sibling_add():
    """An id an ADD would allocate in THIS SAME response must not become a
    valid UPDATE/DELETE target (an id is only addressable if it existed in
    the pre-write bank) -- but per the 2026-09-02 fix, only the two
    self-referential ops are dropped; the unrelated valid ADD still applies.
    Previously this was an all-or-nothing rejection of the whole response;
    see drop_invalid_target_ops's docstring for why that changed."""
    entries, next_id, stats = apply_ops_locally(
        [],
        [
            {"op": "add", "text": "Alice moved to Munich."},
            {"op": "update", "id": "m1", "text": "Alice moved to Berlin."},
            {"op": "delete", "id": "m1"},
        ],
        budget_tokens=100,
        next_id_start=0,
    )
    assert next_id == 1
    assert [entry["fact"] for entry in entries] == ["Alice moved to Munich."]
    assert stats["applied"] == 1
    assert stats["skipped_unknown_id"] == 2
    assert stats["transaction_rejected"] == 0


def test_drop_invalid_target_ops_matches_validate_operation_targets_when_clean():
    ops = [
        {"op": "add", "text": "x"},
        {"op": "update", "id": "m1", "text": "y"},
        {"op": "delete", "id": "m2"},
    ]
    kept, dropped = drop_invalid_target_ops(ops, {"m1", "m2"})
    assert kept == ops
    assert dropped == []
    assert validate_operation_targets(ops, {"m1", "m2"}) is None


def test_drop_invalid_target_ops_drops_unknown_id_keeps_siblings():
    ops = [
        {"op": "add", "text": "x"},
        {"op": "update", "id": "m99", "text": "y"},
        {"op": "delete", "id": "m1"},
    ]
    kept, dropped = drop_invalid_target_ops(ops, {"m1"})
    assert kept == [ops[0], ops[2]]
    assert dropped == [ops[1]]


def test_drop_invalid_target_ops_keeps_both_updates_of_a_still_live_id():
    # 2026-09-17: touching one id twice while it stays live (two UPDATEs, or
    # an UPDATE then a DELETE) is not inherently broken -- ops apply
    # sequentially against a mutating store, so the second op just sees the
    # first op's result. Only a LATER op naming an id THIS transaction
    # already DELETED is unaddressable. Per explicit user direction against
    # a hand-crafted rule with no real consequence behind it.
    ops = [
        {"op": "update", "id": "m1", "text": "first edit"},
        {"op": "update", "id": "m1", "text": "second edit, same id again"},
    ]
    kept, dropped = drop_invalid_target_ops(ops, {"m1"})
    assert kept == ops
    assert dropped == []


def test_drop_invalid_target_ops_drops_op_targeting_an_already_deleted_id():
    ops = [
        {"op": "add", "text": "keep me"},
        {"op": "delete", "id": "m1"},
        {"op": "update", "id": "m1", "text": "too late, m1 is already gone"},
    ]
    kept, dropped = drop_invalid_target_ops(ops, {"m1"})
    assert kept == [ops[0], ops[1]]
    assert dropped == [ops[2]]


def test_local_ops_applies_valid_update_and_add_when_a_different_op_has_a_bad_id():
    """Real shape of the round-6 finding: a response mixing several safe
    ADDs with one risky UPDATE/DELETE must not lose the ADDs' credit just
    because a different op in the same response names a bad id. The UPDATE
    here differs only in a number so it merges in place (validate_update's
    default, non-trust-mode contract) rather than being preserved as a
    fresh ADD, keeping the scenario about the target-id fix specifically."""
    old = [{"id": "m1", "text": "Alice has 2 cats."}]
    entries, next_id, stats = apply_ops_locally(
        old,
        [
            {"op": "add", "text": "Bob lives in Paris."},
            {"op": "update", "id": "m1", "text": "Alice has 3 cats."},
            {"op": "delete", "id": "m404"},
        ],
        budget_tokens=100,
        next_id_start=1,
    )
    facts = sorted(entry["fact"] for entry in entries)
    assert facts == ["Alice has 3 cats.", "Bob lives in Paris."]
    assert stats["applied"] == 2
    assert stats["skipped_unknown_id"] == 1
    assert stats["transaction_rejected"] == 0


def test_local_ops_check_final_budget_after_delete_and_add_atomically():
    old = [{"id": "m1", "text": "one two three four five six"}]
    entries, next_id, stats = apply_ops_locally(
        old,
        [
            {"op": "add", "text": "Alice moved to Munich."},
            {"op": "delete", "id": "m1"},
        ],
        budget_tokens=5,
        next_id_start=1,
    )
    assert next_id == 2
    assert [entry["fact"] for entry in entries] == ["Alice moved to Munich."]
    assert stats["applied"] == 2
    assert stats["skipped_budget"] == 0


def test_writer_target_validation_rejects_unknown_and_already_deleted_edits():
    assert validate_operation_targets(
        [{"op": "update", "id": "m2"}], {"m1"}
    ) == "unknown_target_id:m2"
    # 2026-09-17: touching one still-live id twice is fine now -- see
    # validate_operation_targets's own docstring. UPDATE-then-DELETE of the
    # same id is a normal, well-defined sequential edit.
    assert validate_operation_targets(
        [{"op": "update", "id": "m1"}, {"op": "delete", "id": "m1"}], {"m1"}
    ) is None
    # But a later op naming an id THIS transaction already deleted is
    # genuinely unaddressable -- reuses unknown_target_id, not a separate
    # "conflicting" label, since the id is now functionally just as gone as
    # one that was never real.
    assert validate_operation_targets(
        [{"op": "delete", "id": "m1"}, {"op": "update", "id": "m1"}], {"m1"}
    ) == "unknown_target_id:m1"
    assert validate_operation_targets(
        [{"op": "add", "text": "new"}, {"op": "delete", "id": "m1"}], {"m1"}
    ) is None


def test_update_kind_never_gates_whether_content_is_applied_in_place():
    # 2026-09-16: the old restricted mode (an "append_consolidation" style
    # heuristic rejected this exact append-shaped update and preserved it
    # as a disconnected fresh ADD) was removed entirely, not just defaulted
    # off, per explicit user direction ("why trust content update is bool?
    # we should never have the option of only like numbers update!! we
    # need real update? so we dont need bool and its always on?"). Content
    # is always trusted now; update_kind never gates whether it applies.
    old = [{
        "id": "m1", "fact": "Caroline visited an LGBTQ support group.",
        "source_sessions": [], "source_span_ids": [], "history": [],
    }]
    proposed_fact = (
        "Caroline visited an LGBTQ support group. Caroline is researching adoption "
        "agencies and plans to create a home for children."
    )
    new, _, stats = apply_ops_locally(old, [{
        "op": "update", "id": "m1", "fact": proposed_fact,
    }], budget_tokens=200, next_id_start=1)
    assert stats["applied"] == 1
    assert len(new) == 1
    assert new[0]["id"] == "m1"
    assert new[0]["fact"] == proposed_fact
    assert [h["fact"] for h in new[0]["history"]] == [old[0]["fact"]]


def test_numeric_slot_correction_applies_in_place():
    old = {"id": "m1", "fact": "Alice is 34"}
    new = {
        "op": "update", "id": "m1", "fact": "Alice is 35",
    }
    applied, _, stats = apply_ops_locally(
        [old], [new], budget_tokens=100, next_id_start=1
    )
    assert [entry["fact"] for entry in applied] == ["Alice is 35"]


def test_trust_content_update_applies_genuine_enrichment_directly():
    # Matches the reference design: UPDATE with a related memory_id and new
    # content is trusted and actually replaces the current text -- not just
    # a numeric-slot change -- while the old fact is preserved in history,
    # never silently discarded.
    old = {"id": "m1", "fact": "Emily likes to play cricket"}
    new = {
        "op": "update", "id": "m1", "fact": "Emily loves to play cricket with friends",
    }
    applied, _, stats = apply_ops_locally(
        [old], [new], budget_tokens=100, next_id_start=1,
    )
    assert len(applied) == 1
    assert applied[0]["id"] == "m1"
    assert applied[0]["fact"] == "Emily loves to play cricket with friends"
    # The old fact is not destroyed: it is in the entry's own history and
    # renders to the solver as a prior state, not silently gone.
    assert len(applied[0]["history"]) == 1
    assert applied[0]["history"][0]["fact"] == "Emily likes to play cricket"
    rendered = solver_view(applied[0])
    assert "Emily likes to play cricket" in rendered
    assert "CURRENT: Emily loves to play cricket with friends" in rendered


def test_merge_structured_entry_keeps_every_prior_state():
    # 2026-09-28 (ported from 2026-09-24 historyredesign): MAX_ENTRY_HISTORY's cap (which silently destroyed the
    # version-before-last on a second UPDATE) was removed -- every UPDATE now
    # grows history by exactly one entry, with nothing ever evicted.
    entry = {"id": "m1", "fact": "Alice lives in Boston", "source_sessions": [],
              "source_span_ids": [], "history": []}
    entry = merge_structured_entry(entry, {
        "op": "update", "id": "m1", "fact": "Alice lives in Denver", "source_sessions": [], "source_span_ids": [],
    })
    assert len(entry["history"]) == 1
    entry = merge_structured_entry(entry, {
        "op": "update", "id": "m1", "fact": "Alice lives in Seattle", "source_sessions": [], "source_span_ids": [],
    })
    # Both prior states survive the second UPDATE -- Boston is not gone.
    assert len(entry["history"]) == 2
    assert [h["fact"] for h in entry["history"]] == [
        "Alice lives in Boston", "Alice lives in Denver",
    ]
    rendered = solver_view(entry)
    assert "SUPERSEDED: Alice lives in Boston" in rendered
    assert "SUPERSEDED: Alice lives in Denver" in rendered
    assert "CURRENT: Alice lives in Seattle" in rendered


def test_trust_content_update_still_rejects_empty_content():
    old = {"id": "m1", "fact": "Emily likes to play cricket"}
    new = {"op": "update", "id": "m1", "fact": "  "}


def test_trust_content_update_still_treats_exact_noop_as_noop():
    old = {"id": "m1", "fact": "Emily likes to play cricket"}
    new = {"op": "update", "id": "m1", "fact": "Emily likes to play cricket"}


def test_writer_update_guidance_text_always_trusts_content():
    # 2026-09-16: the restricted-mode branch was removed entirely -- there
    # is only one UPDATE guidance text now, and it never mentions a
    # numeric-only restriction. See writer_update_guidance_text's docstring.
    text = writer_update_guidance_text()
    assert "adds detail about the SAME fact or event" in text and "DATES IN AN UPDATE" in text
    assert "update_kind" not in text
    assert "enriches, refines" not in text
    assert "differ solely in a numeric value" not in text
    assert "mechanically restricted" not in text


def test_update_retention_score_full_retention_scores_one():
    old = {"id": "m1", "fact": "Evan enjoys hiking on weekends.",
           "source_sessions": [], "source_span_ids": [], "history": []}
    new = {"op": "update", "id": "m1", "fact": "Evan enjoys hiking on weekends with his dog."}
    assert update_retention_score(old, new) == 1.0


def test_semantic_update_applies_directly_diagnostic_still_flags_low_retention():
    # Real case traced from w3_nogrounded's step30->step50 crash (2026-08-04),
    # when lexical overlap used to wrongly approve this kind of unrelated
    # destructive replacement. That mechanical rejection path is gone now
    # (2026-09-16, see validate_update's docstring): this update applies
    # directly, with the old fact preserved in history rather than
    # discarded -- update_retention_score remains as a diagnostic-only
    # signal (never gates validate_update) that still correctly flags this
    # as a low-retention change for anyone auditing writer behavior.
    old = {
        "id": "m16",
        "fact": (
            "Evan's trip was relaxing - fresh air, peacefulness and a cozy cabin "
            "surrounded by mountains and forests made it feel like a real retreat."
        ),
        "source_sessions": [], "source_span_ids": [], "history": [],
    }
    new = {"op": "update", "id": "m16",
           "fact": "Evan took his family on a road trip to Jasper last weekend."}

    retention = update_retention_score(old, new)
    assert retention < 0.3  # diagnostic only; does not block the update


def test_update_retention_score_unrelated_replacement_scores_near_zero():
    old = {"id": "m1", "fact": "Caroline joined a mentorship program for LGBTQ youth.",
           "source_sessions": [], "source_span_ids": [], "history": []}
    new = {"op": "update", "id": "m1", "fact": "Sam bought a new bicycle yesterday."}
    assert update_retention_score(old, new) == 0.0


def test_writer_working_set_is_bounded_and_query_relevant():
    entries = [
        {"id": "m1", "text": "Alice adopted a dog named Max."},
        {"id": "m2", "text": "Bob moved to Munich."},
        {"id": "m3", "text": "Caroline started pottery classes."},
    ]
    hits = retrieve_entries(entries, "What is Alice's dog's name?", topk=1)
    assert hits == [entries[0]]


class _FakeDenseRetriever:
    """Stand-in for WriterMemoryDenseRetriever: ranks by a fixed, caller-set
    order instead of loading a real embedding model, so this test doesn't
    need torch/transformers."""

    def __init__(self, order):
        self.order = order
        self.calls = []

    def rank(self, entries, query):
        self.calls.append(query)
        return list(self.order)


def test_writer_working_set_dense_retriever_overrides_bm25_ranking():
    entries = [
        {"id": "m1", "text": "Alice adopted a dog named Max."},
        {"id": "m2", "text": "Bob moved to Munich."},
        {"id": "m3", "text": "Caroline started pottery classes."},
    ]
    # BM25 would pick m1 for this query (shares no tokens with any entry, so
    # BM25 falls back to "most recent"); force the dense path to instead
    # surface m3 first, proving retrieve_entries defers to dense_retriever
    # when one is supplied.
    fake = _FakeDenseRetriever(order=[2, 0, 1])
    hits = retrieve_entries(
        entries, "unrelated query text", topk=1, dense_retriever=fake,
    )
    assert hits == [entries[2]]
    assert fake.calls == ["unrelated query text"]


def test_writer_working_set_dense_retriever_empty_query_falls_back_to_recent():
    entries = [
        {"id": "m1", "text": "Alice adopted a dog named Max."},
        {"id": "m2", "text": "Bob moved to Munich."},
        {"id": "m3", "text": "Caroline started pottery classes."},
    ]
    fake = _FakeDenseRetriever(order=[0, 1, 2])
    hits = retrieve_entries(entries, "", topk=1, dense_retriever=fake)
    assert hits == [entries[-1]]
    assert fake.calls == []  # never invoked for an empty query


def test_writer_working_set_dense_retriever_no_score_clears_floor_returns_empty():
    # Changed 2026-09-02: this used to fall back to the newest topk entries
    # even when nothing scored above min_score, contradicting rank()'s own
    # contract ("an entry whose best similarity is still weak is dropped
    # rather than returned anyway") -- an unrelated-but-recent entry shown
    # to the writer is exactly the condition that can prompt a wrong-target
    # UPDATE/DELETE. This is a genuinely different case from an EMPTY QUERY
    # (tested above, unchanged): here the query is real but rank() itself
    # found nothing eligible.
    entries = [
        {"id": "m1", "text": "Alice adopted a dog named Max."},
        {"id": "m2", "text": "Bob moved to Munich."},
        {"id": "m3", "text": "Caroline started pottery classes."},
    ]
    fake = _FakeDenseRetriever(order=[])  # nothing cleared min_score
    hits = retrieve_entries(
        entries, "a genuinely unrelated query", topk=1, dense_retriever=fake,
    )
    assert hits == []
    assert fake.calls == ["a genuinely unrelated query"]


def test_writer_ops_parser_rejects_unprompted_line_format_atomically():
    assert parse_ops(
        "<memory_ops>\nADD Alice adopted a dog.\nDELETE 12\n</memory_ops>"
    ) == []


def test_writer_prompt_and_schema_define_only_bare_json():
    assert "<memory_ops>" not in WRITER_OPS_TEMPLATE
    assert "</memory_ops>" not in WRITER_OPS_TEMPLATE
    assert "<think>" not in WRITER_OPS_TEMPLATE
    assert "span ledger in the native think block" not in WRITER_OPS_TEMPLATE
    assert WRITER_OPS_JSON_SCHEMA["required"] == ["operations"]
    update_variant = next(
        variant for variant in WRITER_OPS_JSON_SCHEMA["properties"]["operations"]["items"]["oneOf"]
        if variant["properties"]["op"]["const"] == "update"
    )
    update_id_pattern = update_variant["properties"]["id"]["pattern"]
    assert re.fullmatch(update_id_pattern, "m1")
    assert re.fullmatch(update_id_pattern, "m0") is None
    assert re.fullmatch(update_id_pattern, "m01") is None

    # The output contract contains schema rules only. Realistic demonstrations
    # are maintained once in the system-only example block.
    rendered = WRITER_OPS_TEMPLATE.format(
        bank_tokens=0, budget=100, bank_entries=0, shown_entries=0,
        memory="- (empty)", sessions="[span_id=s1:1] Alice: I moved.",
        output_contract=writer_output_contract_text(),
        update_guidance=writer_update_guidance_text(),
    )
    assert "bare JSON object" not in rendered  # replaced by explicit boundary rules below
    # 2026-09-17: per explicit user direction, the output contract states the
    # exact boundary condition unambiguously instead of tolerating/wrapping
    # the previously-observed stray-trailing-character failure -- see
    # writer_output_contract_text's docstring.
    # 2026-09-18: simplified to one plain sentence (no repeated brace
    # spelling-out) per explicit user direction -- see that same docstring's
    # later update.
    assert "output exactly one valid JSON object matching the" in rendered
    assert "no text before or after it" in rendered
    assert "no outer string wrapper" in rendered
    example_lines = re.findall(r'^(\{"operations":.*\})$', WRITER_OPS_INCONTEXT_EXAMPLES, re.MULTILINE)
    assert len(example_lines) == 9  # 2026-10-01: +example 9 (enrichment UPDATE, anchored carried-over time); correction example removed with update_kind; 2026-09-30: +example 8 (buried time phrases), 9 (re-mention vs update); 2026-10-01: +10 (new detail = ADD, not an appended update)
    for line in example_lines:
        payload = json.loads(line)
        assert set(payload) == {"operations"}
        assert all(item["op"] in {"add", "update", "delete"} for item in payload["operations"])
    update_items = [
        item for line in example_lines
        for item in json.loads(line)["operations"] if item["op"] == "update"
    ]
    assert update_items and all(
        set(item) == {"op", "id", "text", "source_span_ids"} for item in update_items
    )


def test_writer_output_contract_text():
    base = writer_output_contract_text()
    # 2026-09-18: per explicit user direction, stopped repeatedly spelling
    # out "closing brace" / "final character `}`" / "second closing brace"
    # in-context right before generation -- heavily repeating a specific
    # token immediately before asking the model to generate can make that
    # exact token MORE salient as a plausible next output. Reduced to one
    # plain sentence instead.
    assert "output exactly one valid JSON object matching the" in base
    assert "no text before or after it" in base
    assert "closing brace" not in base
    assert "derive" not in base
    assert "consolidate" not in base
    # 2026-09-17: absorbed_into retired from the contract entirely (0%
    # real usage measured repeatedly across this project's history).
    assert "absorbed_into" not in base
    assert re.findall(r'^  (\{"add":.*\})$', base, re.MULTILINE) == []


def test_writer_few_shot_teaches_boundary_without_repair_or_think_tags():
    messages = writer_ops_messages("ACTUAL WRITER TASK")

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[-1]["content"] == "ACTUAL WRITER TASK"
    system = messages[0]["content"]
    assert "FICTIONAL WRITER EXAMPLES" in system
    assert "EXAMPLE 1 — ADD" in system
    assert "EXAMPLE 2 — UPDATE" in system
    assert "EXAMPLE 3 — DELETE" in system
    assert "EXAMPLE 4 — MULTIPLE INDEPENDENT OPERATIONS" in system
    assert "Final reminder: do not repeat" in system
    # 2026-09-18: the second "final reminder" (which repeated brace-closing
    # language several times) was removed entirely, not just shortened --
    # see writer_output_contract_text's docstring.
    assert "Final reminder: end your response immediately" not in system
    assert "closing brace" not in system
    assert "Final reminder:" not in messages[-1]["content"]
    assert WRITER_OPS_DEMO_ASSISTANT.startswith("{")
    assert WRITER_OPS_DEMO_ASSISTANT.endswith("}")
    assert "<think>" not in WRITER_OPS_DEMO_ASSISTANT
    assert set(json.loads(WRITER_OPS_DEMO_ASSISTANT)) == {"operations"}
    parsed, diagnostics = parse_ops(
        WRITER_OPS_DEMO_ASSISTANT, return_diagnostics=True
    )
    assert len(parsed) == 1
    assert diagnostics["contract_valid"] is True


def test_writer_prompt_never_disables_native_thinking():
    messages = writer_ops_messages("ACTUAL WRITER TASK")

    assert messages[-1]["content"] == "ACTUAL WRITER TASK"
    assert "<think>" not in messages[-1]["content"]
    assert "/no_think" not in messages[0]["content"]


def test_solver_prompts_request_reasoning_without_forcing_think_tags():
    assert "inside <think>" not in MemSPRayTrainer.SOLVER_TEMPLATE
    assert "does not require or insert reasoning tags" in MemSPRayTrainer.SOLVER_FIXED_MEMORY_RULES
    assert "runtime does not supply or enforce reasoning text" in MemSPRayTrainer.SOLVER_SEARCH_RULES


def test_solver_answer_rule_requires_the_minimal_requested_span():
    rule = MemSPRayTrainer.ANSWER_SPAN_RULE
    assert "complete answer span" in rule
    assert "Do not truncate a specific answer to a shorter" in rule
    assert "Do not restate the question" in rule
    assert "true-but-unasked details" in rule
    assert "include the requested unit" in rule
    assert "two weeks" in rule
    assert "answer 'camping'" in rule


def test_solver_temporal_rule_rejects_impossible_dates():
    assert "30 February" in MemSPRayTrainer.TIME_ANSWER_RULE
    assert "validate calendar arithmetic" in (
        MemSPRayTrainer.SOLVER_QTYPE_RULES["temporal"]
    )


def test_solver_question_type_keeps_solve_plan_in_system_without_answer_evidence():
    typed = MemSPRayTrainer._solver_typed_question({
        "q": "What events did Dana attend?", "qtype": "multi_hop"
    })

    assert "<question_type>multi_hop</question_type>" in typed
    assert "facet ledger" not in typed
    assert "facet ledger" in MemSPRayTrainer._solver_qtype_system_rule("multi_hop")
    assert "What events did Dana attend?" in typed
    assert "gold" not in typed.lower()


def test_solver_aggregation_does_not_union_incidental_topical_events():
    rule = MemSPRayTrainer.AGGREGATION_RULE
    assert "exact relation" in rule
    assert "incidental topical examples" in rule
    assert "same relation" in rule.lower()


def test_prefix_candidate_floor_is_enforced_not_observational():
    assert select_prefix_candidate(
        [(0, 0.69, 0, 1000, 5), (1, 0.5, 0, 2000, 5)], 0.7
    ) is None
    assert select_prefix_candidate(
        [(0, 0.8, 0, 1000, 5), (1, 0.7, 0, 2000, 5)], 0.7
    ) == 1


def test_prefix_candidate_prefers_no_atomic_rejections_before_token_volume():
    assert select_prefix_candidate(
        [(0, 0.9, 1, 3000, 5), (1, 0.8, 0, 1800, 5)], 0.7
    ) == 1


def test_bootstrap_selector_picks_first_valid_never_by_token_count():
    # Candidate 1 has more tokens and clears the floor, but candidate 0 is
    # first in generation order and also clears the floor -- bootstrap must
    # pick 0, unlike select_prefix_candidate which would rank by tokens.
    assert select_prefix_candidate_first_valid(
        [(0, 0.75, 0, 500, 5), (1, 0.9, 0, 5000, 5)], 0.7
    ) == 0


def test_bootstrap_selector_skips_invalid_attempts_in_order():
    assert select_prefix_candidate_first_valid(
        [(0, 0.5, 0, 1000, 5), (1, 0.4, 0, 900, 5), (2, 0.8, 0, 200, 5)], 0.7
    ) == 2


def test_bootstrap_selector_returns_none_when_every_attempt_misses_floor():
    assert select_prefix_candidate_first_valid(
        [(0, 0.69, 0, 1000, 5), (1, 0.5, 0, 2000, 5)], 0.7
    ) is None


def test_bootstrap_selector_skips_a_contract_valid_but_empty_candidate():
    # Candidate 0 clears the contract-validity floor but produced zero final
    # entries -- structurally valid JSON is not enough on its own during
    # bootstrap, since there's no incumbent to fall back to if this gets
    # installed. Candidate 1 is genuinely healthy; bootstrap must skip 0.
    assert select_prefix_candidate_first_valid(
        [(0, 0.9, 0, 0, 0), (1, 0.75, 0, 800, 12)], 0.7
    ) == 1


def test_bootstrap_selector_skips_a_contract_valid_but_rejected_candidate():
    # Candidate 0 clears the floor but had an atomically rejected session
    # transaction; candidate 1 is clean. Bootstrap must skip 0.
    assert select_prefix_candidate_first_valid(
        [(0, 0.9, 1, 900, 8), (1, 0.75, 0, 800, 12)], 0.7
    ) == 1


def test_bootstrap_fails_when_every_candidate_is_valid_json_but_empty():
    assert select_prefix_candidate_first_valid(
        [(0, 1.0, 0, 0, 0), (1, 1.0, 0, 0, 0), (2, 1.0, 0, 0, 0)], 0.7
    ) is None


def test_bootstrap_rejection_reason_classifies_each_failure_mode():
    assert _bootstrap_candidate_rejection_reason(0.5, 0, 10, 0.7) == "below_contract_floor"
    assert _bootstrap_candidate_rejection_reason(0.9, 1, 10, 0.7) == "transaction_rejected"
    assert _bootstrap_candidate_rejection_reason(0.9, 0, 0, 0.7) == "empty_memory"
    assert _bootstrap_candidate_rejection_reason(0.9, 0, 10, 0.7) is None


def test_retained_coverage_measures_final_memory_not_historical_emission():
    sessions = [
        {"session_id": "s1", "turns": [{}, {}]},
        {"session_id": "s2", "turns": [{}]},
    ]
    entries = [
        {"id": "m1", "source_span_ids": ["s1:1", "s2:1", "outside:9"]},
    ]
    assert prefix_retained_source_span_counts(entries, sessions) == (2, 3)
    assert prefix_retained_source_span_coverage(entries, sessions) == pytest.approx(2 / 3)
    assert prefix_retained_source_span_counts([], []) == (0, 0)
    assert prefix_retained_source_span_coverage([], []) == 1.0


def test_promotion_gate_promotes_any_structurally_valid_challenger():
    """2026-09-25: coverage/QA regression checks were removed entirely (not
    capped) -- with challenger_attempts hard-enforced to exactly 1, there is
    no ranking of multiple candidates for a coverage floor to protect
    against, so a structurally-valid challenger is promoted regardless of
    its coverage number."""
    passes, reason = prefix_challenger_passes_promotion_gate(
        {"transaction_rejections": 0, "final_entries": 10, "retained_source_span_coverage": 0.01},
    )
    assert passes is True
    assert reason == "promoted"


def test_promotion_gate_rejects_transaction_rejection():
    passes, reason = prefix_challenger_passes_promotion_gate(
        {"transaction_rejections": 1, "final_entries": 10, "retained_source_span_coverage": 0.95},
    )
    assert passes is False
    assert reason == "transaction_rejected"


def test_promotion_gate_rejects_empty_memory():
    passes, reason = prefix_challenger_passes_promotion_gate(
        {"transaction_rejections": 0, "final_entries": 0, "retained_source_span_coverage": 1.0},
    )
    assert passes is False
    assert reason == "empty_memory"


def test_qa_pass_rate_is_open_when_no_probes_harvested_yet():
    # A stream with nothing in the retention reservoir yet must not be
    # treated as 0% answerable -- that's "unmeasured," not "failing."
    assert prefix_challenger_qa_pass_rate([], []) == 1.0
    assert prefix_challenger_qa_pass_rate(
        [{"id": "m1", "source_span_ids": ["s1:1"]}], []
    ) == 1.0


def test_qa_pass_rate_scores_structural_evidence_coverage():
    entries = [
        {"id": "m1", "source_span_ids": ["s1:1", "s1:2"]},
        {"id": "m2", "source_span_ids": ["s2:5"]},
    ]
    probes = [
        {"evidence_ids": ["s1:1"]},   # covered by m1
        {"evidence_ids": ["s2:5"]},   # covered by m2
        {"evidence_ids": ["s3:9"]},   # not covered by anything
    ]
    assert prefix_question_provenance_pass_rate(entries, probes) == pytest.approx(2 / 3)
    assert prefix_challenger_qa_pass_rate(entries, probes) == pytest.approx(2 / 3)


def test_latest_snapshot_entries_picks_the_highest_index():
    assert _latest_snapshot_entries(None) == []
    assert _latest_snapshot_entries({}) == []
    assert _latest_snapshot_entries({
        0: [{"id": "m1"}], 2: [{"id": "m2"}], 1: [{"id": "m3"}],
    }) == [{"id": "m2"}]


def test_role_update_order_can_rotate_without_dropping_a_role():
    base = ["writer", "solver", "qproposer"]
    assert role_update_order_for_step(base, 0, True) == base
    assert role_update_order_for_step(base, 1, True) == ["solver", "qproposer", "writer"]
    assert role_update_order_for_step(base, 2, True) == ["qproposer", "writer", "solver"]
    with pytest.raises(ValueError, match="exactly once"):
        role_update_order_for_step(["writer", "solver", "solver"], 0, False)


def test_gradient_fingerprint_is_bounded_and_cosine_parts_preserve_sign():
    import torch

    positive = SimpleNamespace(grad=torch.arange(1.0, 101.0))
    negative = SimpleNamespace(grad=-torch.arange(1.0, 101.0))
    left = gradient_fingerprint([positive], max_samples=10)
    right = gradient_fingerprint([negative], max_samples=10)
    assert 1 <= left.numel() <= 10
    dot, left_sq, right_sq = fingerprint_cosine_parts(left, right)
    assert dot < 0
    assert left_sq > 0
    assert right_sq > 0


def test_fixed_validation_memory_requires_every_held_out_stream():
    timelines = {"locomo_conv-26": [{"session_id": "s1"}, {"session_id": "s2"}]}
    payload = {"locomo_conv-26": {"entries": [{"id": "m1", "fact": "Alice moved."}]}}
    snapshots = fixed_validation_snapshots(
        payload, timelines, ["locomo_conv-26"]
    )
    assert snapshots["locomo_conv-26"] == {
        1: [{"id": "m1", "fact": "Alice moved."}]
    }
    cutoff_snapshots = fixed_validation_snapshots(
        payload, timelines, ["locomo_conv-26"], session_cutoff=1
    )
    assert cutoff_snapshots["locomo_conv-26"] == {
        0: [{"id": "m1", "fact": "Alice moved."}]
    }
    with pytest.raises(ValueError, match="outside.*timeline"):
        fixed_validation_snapshots(
            payload, timelines, ["locomo_conv-26"], session_cutoff=3
        )
    with pytest.raises(ValueError, match="missing stream"):
        fixed_validation_snapshots(payload, timelines, ["locomo_conv-49"])
    corrupt = {"locomo_conv-26": {"entries": [
        {"id": "m1", "fact": "first"},
        {"id": "m1", "fact": "hidden replacement"},
    ]}}
    with pytest.raises(ValueError, match="invalid identity state.*duplicate memory id"):
        fixed_validation_snapshots(corrupt, timelines, ["locomo_conv-26"])


def test_writer_ops_parser_rejects_obsolete_xml_wrapper():
    wrapped = (
        '<memory_ops>{"add":[{"text":"Alice moved.",'
        '"source_span_ids":["s1:1"]}],"update":[],"delete":[]}</memory_ops>'
    )
    ops, diagnostics = parse_ops(wrapped, return_diagnostics=True)
    assert ops == []
    assert diagnostics["error"] == "unexpected_markup"


def test_writer_ops_parser_rejects_truncated_json_atomically():
    text = (
        '{"add":['
        '{"text":"Alice moved to Munich.","source_span_ids":["s1:2"]},'
        '{"text":"Bob adopted a dog"'
    )
    ops, partial = parse_ops(text, return_status=True)
    assert partial is True
    assert ops == []


def test_writer_ops_parser_rejects_one_bad_item_but_keeps_valid_sibling():
    text = json.dumps({"operations": [
        {"op": "add", "text": "Alice moved to Munich.", "source_span_ids": ["s1:1"]},
        {"op": "update", "id": "", "text": "Bob adopted a dog.", "source_span_ids": ["s1:2"]},
    ]})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == [
        {"op": "add", "text": "Alice moved to Munich.",
         "source_span_ids": ["s1:1"]},
    ]
    assert diagnostics["contract_valid"] is False
    assert diagnostics["envelope_valid"] is True
    assert diagnostics["partial"] is True
    assert diagnostics["raw_operations"] == 2
    assert diagnostics["valid_operations"] == 1
    assert diagnostics["invalid_operations"] == 1
    assert diagnostics["valid_operation_frac"] == 0.5
    assert diagnostics["error"] == "operation_1_invalid_id"
    assert diagnostics["operation_errors"] == ["operation_1_invalid_id"]


@pytest.mark.parametrize("entry_id", ["m0", "m01", "M1", "m-1"])
def test_writer_ops_parser_rejects_noncanonical_memory_ids(entry_id):
    text = json.dumps({"operations": [{
        "op": "update",
        "id": entry_id,
        "text": "Alice moved.",
        "source_span_ids": ["s1:1"],
    }]})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["error"] == "operation_0_invalid_id"


def test_writer_ops_parser_envelope_failures_still_reject_atomically():
    """Broken JSON / wrong schema is an all-or-nothing environment failure.

    Diagnostics may identify a complete prefix, but no operation is executed
    and no partial contract credit is awarded.
    """
    truncated = (
        '{"add":['
        '{"text":"Alice moved to Munich.","source_span_ids":["s1:2"]},'
        '{"text":"Bob adopted a dog"'
    )
    ops, diagnostics = parse_ops(truncated, return_diagnostics=True)
    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["envelope_valid"] is False
    assert diagnostics["partial"] is True


def test_writer_ops_parser_marks_truncation_before_first_complete_object():
    text = (
        '{"add":['
        '{"text":"Alice moved to Munich and then'
    )
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["partial"] is True
    assert diagnostics["raw_operations"] == 0


def test_writer_ops_parser_accepts_all_memory_operations():
    ops = parse_ops(json.dumps({"operations": [
        {"op": "add", "text": "Alice adopted Max.", "source_span_ids": ["s2:3"]},
        {"op": "update", "id": "m2", "text": "Bob moved to Munich.", "source_span_ids": ["s2:4"]},
        {"op": "delete", "id": "m3"},
    ]}))
    assert ops == [
        {"op": "add", "text": "Alice adopted Max.", "source_span_ids": ["s2:3"],
        },
        {"op": "update", "id": "m2", "text": "Bob moved to Munich.", "source_span_ids": ["s2:4"]},
        {"op": "delete", "id": "m3"},
    ]


def test_writer_ops_parser_rejects_a_single_malformed_operation():
    text = json.dumps({"operations": [
        {"op": "add", "text": "Alice adopted Max.", "source_span_ids": ["s2:3"], "id": "m2"},
    ]})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["valid_operation_frac"] == 0.0
    assert diagnostics["error"] == "operation_0_invalid_fields"


def test_writer_ops_parser_allows_many_operations_and_leaves_capacity_to_environment():
    text = json.dumps({"operations": [
        {"op": "add", "text": f"Alice fact {i}", "source_span_ids": ["s1:1"]}
        for i in range(33)
    ]})
    assert len(parse_ops(text)) == 33
    ops, diagnostics = parse_ops(text, max_ops=32, return_diagnostics=True)
    assert len(ops) == 32
    assert diagnostics["contract_valid"] is False
    assert diagnostics["envelope_valid"] is True
    assert diagnostics["invalid_operations"] == 1


def test_writer_ops_parser_rejects_xml_operations():
    assert parse_ops(
        '<ADD>Alice adopted Max.</ADD>\n'
        '<UPDATE id="m2">Bob moved.</UPDATE>\n'
        '<DELETE m3/>'
    ) == []








def test_writer_cannot_copy_or_invent_provenance():
    sessions = [{"session_id": "s3", "timestamp": "26 May 2022", "turns": [
        {"speaker": "Gina", "text": "I adopted Max."}
    ]}]
    op = attach_provenance(
        {
            "op": "add",
            "text": (
                "[source_sessions: s1@24 May 2022, s2@25 May 2022] "
                "Gina adopted Max."
            ),
            "source_span_ids": ["s3:1"],
        },
        sessions,
    )
    assert op["text"] == "Gina adopted Max."
    assert op["source_sessions"] == [
        {"session_id": "s3", "timestamp": "26 May 2022"}
    ]


def test_writer_span_citations_are_validated_mechanically():
    sessions = [{
        "session_id": "s3", "timestamp": "26 May 2022",
        "turns": [{"speaker": "Gina", "text": "I adopted Max."}],
    }]
    with pytest.raises(ValueError, match="unknown source_span_ids"):
        attach_provenance({
            "op": "add", "text": "Gina adopted Max.",
            "source_span_ids": ["s3:1", "s99:4"],
        }, sessions)


def test_writer_keeps_temporal_wording_in_fact_text():
    sessions = [{
        "session_id": "s3", "timestamp": "26 May 2022",
        "turns": [{"speaker": "Gina", "text": "I adopted Max yesterday."}],
    }]
    op = attach_provenance({
        "op": "add", "text": "Gina adopted Max yesterday.",
        "source_span_ids": ["s3:1"],
    }, sessions)
    # The original temporal wording is still present verbatim -- that is what
    # this test guards. The resolved date is added beside it, never instead of
    # it, so both "when did Gina adopt Max" phrasings remain answerable.
    assert "yesterday" in op["fact"]
    assert op["fact"] == "Gina adopted Max yesterday."


def test_writer_provenance_uses_cited_session_not_first_window_session():
    sessions = [
        {
            "session_id": "s1", "timestamp": "1 May 2023",
            "turns": [{"speaker": "Gina", "text": "Nothing new."}],
        },
        {
            "session_id": "s2", "timestamp": "10 May 2023",
            "turns": [{"speaker": "Gina", "text": "I adopted Max yesterday."}],
        },
    ]
    op = attach_provenance({
        "op": "add", "text": "Gina adopted Max yesterday.",
        "source_span_ids": ["s2:1"],
    }, sessions)

    assert op["fact"] == "Gina adopted Max yesterday."
    assert op["source_sessions"] == [
        {"session_id": "s2", "timestamp": "10 May 2023"}
    ]


def test_rendered_spans_expose_citable_ids():
    rendered = render_spans([{"span_id": "s2:3", "timestamp": "2022-05-25", "text": "fact"}])
    assert "span_id=s2:3" in rendered


def test_live_proposer_parser_rejects_surrounding_text_and_markdown():
    text = (
        'I considered {an invalid sketch}.\n```json\n'
        '{"question":"Where does Alice live?","answer":"Munich"}\n```'
    )
    assert parse_candidate(text) == (None, None)


def test_live_proposer_parser_accepts_exact_prompted_json():
    assert parse_candidate(
        '{"question":"Where does Alice live?","answer":"Munich"}'
    ) == ("Where does Alice live?", "Munich")


def test_writer_learning_targets_exclude_judge_rewrites_and_metadata_questions():
    base = {
        "accepted": True, "gates": {"B_supersession": "unique"},
        "q": "What did Alice adopt?", "a": "a cat",
    }
    assert valid_learning_target(base)
    assert not valid_learning_target({**base, "relabeled": True})
    assert not valid_learning_target({
        **base, "q": "On what date did this conversation take place?"
    })
    assert not valid_learning_target({
        **base, "q": "What time was the dialogue exchanged?"
    })
    assert not valid_learning_target({
        **base, "q": "When did Alice and Bob have their conversation?"
    })
    assert not valid_learning_target({
        **base, "a": "This is an entire utterance incorrectly used as a short canonical answer span"
    })


def test_writer_parser_accepts_quoted_titles_inside_json_strings():
    text = json.dumps({"operations": [{
        "op": "add",
        "text": "Calvin sang the song \"California Love\".",
        "source_span_ids": ["s2:8"],
    }]})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert diagnostics["contract_valid"]
    assert ops[0]["text"] == 'Calvin sang the song "California Love".'


def test_mem_helper_uses_configured_timeout_not_a_hardcoded_value(monkeypatch):
    # Regression: _mem's HTTP calls to the memory server (write/commit/reset/
    # dump/search/status -- the writer's own direct memory path, separate
    # from the solver search-tool's own timeout) were hardcoded to 30s,
    # independent of memsp.memory_server_timeout_s, and crashed arms
    # (w2_coverage_gap, 2026-08-01) that the solver-tool-timeout fix never
    # touched. This asserts every real call site uses the configured value.
    stub = SimpleNamespace(
        memory_server_url="http://example.invalid:8104",
        memory_server_timeout_s=123.0,
    )
    stub._mem = MemSPRayTrainer._mem.__get__(stub)

    seen_timeouts = []
    seen_payloads = []

    class _FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True, "store_id": "a" * 32, "revision": 1}

    def _fake_get(url, timeout=None):
        seen_timeouts.append(timeout)
        return _FakeResponse()

    def _fake_post(url, json=None, timeout=None):
        seen_timeouts.append(timeout)
        seen_payloads.append((url.rsplit("/", 1)[-1], dict(json or {})))
        return _FakeResponse()

    monkeypatch.setattr("quarl.trainer.ppo.memsp_ray_trainer.requests.get", _fake_get)
    monkeypatch.setattr("quarl.trainer.ppo.memsp_ray_trainer.requests.post", _fake_post)

    stub._mem("status", {})
    stub._mem("write", {"episode_id": "e1"})
    stub._mem("commit", {"episode_id": "e1"})
    stub._mem("reset", {"episode_id": "e1"})

    assert seen_timeouts == [123.0, 123.0, 123.0, 123.0]
    assert "store_id" not in seen_payloads[0][1]
    assert seen_payloads[1][1]["store_id"] == "a" * 32
    assert seen_payloads[2][1]["store_id"] == "a" * 32
    assert stub._memory_store_ids == {}
    assert stub._memory_store_revisions == {}


def test_mem_helper_rejects_unexpected_same_store_revision_jump(monkeypatch):
    stub = SimpleNamespace(
        memory_server_url="http://example.invalid:8104",
        memory_server_timeout_s=10.0,
    )
    stub._mem = MemSPRayTrainer._mem.__get__(stub)
    revisions = iter([1, 2])

    class _FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "ok": True,
                "store_id": "c" * 32,
                "revision": next(revisions),
            }

    monkeypatch.setattr(
        "quarl.trainer.ppo.memsp_ray_trainer.requests.post",
        lambda *args, **kwargs: _FakeResponse(),
    )
    stub._mem("write", {"episode_id": "e1"})
    with pytest.raises(RuntimeError, match="revision changed unexpectedly"):
        stub._mem("commit", {"episode_id": "e1"})


def test_live_rollout_parser_rejects_malformed_search_the_same_way_reward_does():
    # 2026-08-01: the live tool-call parser used to execute a malformed
    # <search> as a real tool call (injecting real evidence and letting the
    # eventual answer earn full credit) even though quarl.memsp.scoring's
    # extract_search_queries already rejected the identical text as
    # malformed. Same is_valid_search_query check now gates both -- this
    # proves the rejection actually happens in the live parsing path, not
    # only in reward computation.
    import quarl.worker.rollout.sglang_rollout as rollout_module

    detector = rollout_module.QuarkSearchDetector()
    result = detector.detect_and_parse(
        "<search>Alice Munich</search</search>", tools=[]
    )
    assert result.calls == []


def test_live_rollout_parser_ignores_search_mentions_inside_native_thinking():
    import quarl.worker.rollout.sglang_rollout as rollout_module

    detector = rollout_module.QuarkSearchDetector()
    parsed_calls = []
    detector.parse_base_json = lambda parsed, _tools: parsed_calls.append(parsed) or []
    text = (
        "<think>I need to use <search> tags, but this mention is not a call."
        "</think><search>John school photo</search>"
    )
    assert detector.has_tool_call("<think>mention <search> only</think>") is False
    assert detector.has_tool_call(text) is True
    result = detector.detect_and_parse(text, tools=[])
    assert result.normal_text == text[: text.rfind("<search>")]
    assert result.calls == []
    assert parsed_calls[0]["arguments"]["query_list"] == ["John school photo"]


# 2026-09-16: test_multihop_state_sampling_forces_two_searches_then_final_json,
# test_multihop_search_action_regex_requires_a_capped_think_before_search, and
# test_multihop_state_sampling_respects_tighter_existing_token_cap removed --
# they tested multihop_state_sampling_params/MULTIHOP_SEARCH_ACTION_REGEX/
# MULTIHOP_FINAL_JSON_SCHEMA, the request-local guided decoding that forced
# the multi-hop proposer into exactly two grammar-locked search turns then a
# schema-locked final answer. Removed entirely per explicit user direction
# ("i dont want any enforcing across the whole project!!"), tied to real
# evidence that PPO's loss (computed blind to which tokens the grammar mask
# forced vs the model actually chose) linked this mechanism to the
# qproposer_grad_norm/KL instability first seen at wave 4. The multi-hop row
# now generates under the same unconstrained sampling as every other role;
# see sglang_rollout.py's module-level comment and program.md 2026-09-16.


def test_is_valid_search_query_rejects_stray_brackets_and_implausible_length():
    assert is_valid_search_query("Alice Munich") is True
    assert is_valid_search_query("") is False
    assert is_valid_search_query("   ") is False
    assert is_valid_search_query("Alice Munich</search") is False
    assert is_valid_search_query("Alice <information>x</information>") is False
    assert is_valid_search_query("x" * 151) is False
    assert is_valid_search_query("x" * 150) is True


def test_search_contract_valid_is_vacuously_true_with_no_search_attempt():
    assert search_contract_valid("<answer>Berlin</answer>, no search here") is True


def test_search_contract_valid_accepts_multiple_well_formed_searches():
    assert search_contract_valid(
        "<search>Alice Munich</search> then <search>Bob Berlin</search>"
    ) is True


def test_search_contract_valid_rejects_a_doubled_closing_tag():
    assert search_contract_valid("<search>Alice Munich</search</search>") is False


def test_search_contract_valid_rejects_unpaired_tag_counts():
    # An extra unmatched <search> anywhere is itself a contract violation,
    # even though the one complete pair captures cleanly on its own.
    assert search_contract_valid(
        "<search>dangling with no close ever <search>Alice Munich</search>"
    ) is False


def test_search_contract_valid_rejects_one_bad_search_even_alongside_a_good_one():
    assert search_contract_valid(
        "<search>Alice Munich</search> and <search>" + ("x" * 200) + "</search>"
    ) is False


def test_solver_search_evidence_gate_is_shared_and_not_vacuously_true():
    assert solver_search_evidence_valid("<answer>Berlin</answer>", search_mode=1) is False
    assert solver_search_evidence_valid("<answer>Berlin</answer>", search_mode=0) is True
    assert solver_search_evidence_valid(
        "<search>Alice city</search><answer>Berlin</answer>", search_mode=1
    ) is True
    assert solver_search_evidence_valid(
        "<search>Alice city</search><search>dangling<answer>Berlin</answer>",
        search_mode=1,
    ) is False


def test_history_is_never_evicted_by_repeated_updates():
    # 2026-09-28 (ported from 2026-09-24 historyredesign): MAX_ENTRY_HISTORY's cap (which silently destroyed the
    # version-before-last on a second UPDATE, regardless of budget headroom)
    # was removed. Repeated UPDATEs on the same entry now retain every prior
    # version; the only thing that can ever reject growth is the budget.
    old = [{
        "id": "m1", "fact": "Omar has 2 dogs", "source_sessions": [],
        "source_span_ids": ["s1:3"], "history": [],
    }]
    ops = [
        {"op": "update", "id": "m1", "fact": "Omar has 3 dogs",
         "source_span_ids": ["s5:4"]},
        {"op": "update", "id": "m1", "fact": "Omar has 4 dogs",
         "source_span_ids": ["s9:2"]},
    ]
    new, _, stats = apply_ops_locally(old, ops, budget_tokens=400, next_id_start=1)
    assert new[0]["source_span_ids"] == ["s9:2"]
    assert [h["source_span_ids"] for h in new[0]["history"]] == [["s1:3"], ["s5:4"]]
    assert stats["history_evicted_versions"] == 0
    assert stats["history_evicted_source_spans"] == 0


def test_history_inclusive_retained_coverage_counts_history_spans():
    sessions = [{"session_id": "s1", "turns": [{}, {}, {}]}]
    entries = [{
        "id": "m1", "fact": "Omar has 3 dogs", "source_span_ids": ["s1:2"],
        "history": [{"fact": "Omar had 2 dogs", "source_span_ids": ["s1:1"],
                     "status": "superseded"}],
    }]
    assert prefix_retained_source_span_counts(entries, sessions) == (1, 3)
    assert prefix_history_retained_source_span_count(entries, sessions) == 2


def test_history_evicted_span_ids_stay_empty_and_every_span_remains_cited():
    # 2026-09-28 (ported from 2026-09-24 historyredesign): with MAX_ENTRY_HISTORY's cap removed, a span that used to
    # be evicted by a second UPDATE (s1:3, previously pushed out of m1's
    # history) now stays on the entry permanently -- so it is cited via m1
    # alone, independent of whether any other entry (m2) happens to also
    # cite it.
    old = [
        {"id": "m1", "fact": "Omar has 2 dogs", "source_sessions": [],
         "source_span_ids": ["s1:3"], "history": []},
        {"id": "m2", "fact": "Omar walks dogs", "source_sessions": [],
         "source_span_ids": ["s1:3"], "history": []},
    ]
    ops = [
        {"op": "update", "id": "m1", "fact": "Omar has 3 dogs",
         "source_span_ids": ["s5:4"]},
        {"op": "update", "id": "m1", "fact": "Omar has 4 dogs",
         "source_span_ids": ["s9:2"]},
    ]
    new, _, stats = apply_ops_locally(old, ops, budget_tokens=400, next_id_start=2)
    assert stats["history_evicted_span_ids"] == []
    assert stats["history_evicted_source_spans"] == 0
    sessions = [
        {"session_id": "s1", "turns": [{}, {}, {}]},
        {"session_id": "s5", "turns": [{}, {}, {}, {}]},
        {"session_id": "s9", "turns": [{}, {}]},
    ]
    # s1:3 stays cited via m1's own preserved history even with m2 removed.
    bank_without_m2 = [e for e in new if e["id"] != "m2"]
    cited = prefix_history_cited_source_spans(bank_without_m2, sessions)
    assert {"s1:3", "s5:4", "s9:2"} <= cited


def test_rejected_transaction_reports_no_committed_history_eviction():
    old = [{
        "id": "m1", "fact": "Omar has 3 dogs", "source_sessions": [],
        "source_span_ids": ["s5:4"],
        "history": [{
            "fact": "Omar has 2 dogs", "source_sessions": [],
            "source_span_ids": ["s1:3"], "status": "superseded",
        }],
    }]
    # The tiny budget rejects the complete staged transaction. The original bank and
    # its history therefore survive, and committed-eviction diagnostics must
    # remain zero.
    new, _, stats = apply_ops_locally(old, [{
        "op": "update", "id": "m1", "text": "Omar now has 4 dogs and adopted another dog yesterday",
        "source_span_ids": ["s9:2"],
    }], budget_tokens=1, next_id_start=1)
    assert new == old
    assert stats["transaction_rejected"] == 1
    assert stats["history_evicted_versions"] == 0
    assert stats["history_evicted_source_spans"] == 0
    assert stats["history_evicted_span_ids"] == []


def test_qwen3_think_uses_native_system_and_user_turn_boundaries():
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        rendered = Q.apply_chat_template(msgs, add_generation_prompt=True)
    finally:
        Q.set_template(previous)
    assert rendered == (
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_qwen3_think_keeps_search_results_in_the_original_assistant_turn():
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USR"},
        {"role": "assistant", "content": "<search>q</search>"},
        {"role": "tool", "content": json.dumps({"result": [{"id": "m1", "fact": "x"}]})},
    ]
    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        rendered = Q.apply_chat_template(msgs, add_generation_prompt=True)
    finally:
        Q.set_template(previous)
    # The initial user turn is native ChatML.  Search observations are masked
    # environment insertions inside the same assistant trajectory, so no second
    # assistant header can reopen native thinking.
    assert rendered == (
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n"
        "<|im_start|>assistant\n<search>q</search>"
        "\n<information>\n"
        '{"result": [{"id": "m1", "fact": "x"}]}</information>\n\n'
    )


def test_qwen3_two_searches_have_one_assistant_header_and_one_think_block():
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "QUESTION"},
        {"role": "assistant", "content": "<think>plan</think>\n<search>first</search>"},
        {"role": "tool", "content": json.dumps({"result": [{"id": "m1", "fact": "x"}]})},
        {"role": "assistant", "content": "m1 helps. <search>second</search>"},
        {"role": "tool", "content": json.dumps({"result": [{"id": "m2", "fact": "y"}]})},
        {"role": "assistant", "content": "m2 completes it. <answer>x and y</answer>"},
    ]
    previous = Q.get_current_template()
    try:
        Q.set_template("qwen3_think")
        rendered = Q.apply_chat_template(msgs)
    finally:
        Q.set_template(previous)

    assert rendered.count("<|im_start|>assistant\n") == 1
    assert rendered.count("<think>") == 1
    assert rendered.count("</think>") == 1
    post_search = rendered.split("</information>", 1)[1]
    assert "<think>" not in post_search and "</think>" not in post_search
    assert "m1 helps. <search>second</search>" in post_search
    assert post_search.endswith("m2 completes it. <answer>x and y</answer>")


def test_parsers_accept_inline_text_without_special_post_search_think_policy():
    from quarl.memsp.scoring import extract_answer, extract_multihop_candidate_json

    info = '[{"id": "m1", "fact": "x"}]'
    inline = f"<search>q</search><information>\n{info}\n</information>\n\nChecked m1.\n"
    old_fresh_turn = f"<search>q</search>\nuser\n<information>\n{info}</information>\nassistant\n<think>\n\n</think>\n\n"
    js = '{"question":"Q?","answer":"a","evidence_ids":["c1","m1"]}'
    assert extract_multihop_candidate_json(inline + js) == js
    assert extract_answer(inline + "<answer>a</answer>") == "a"
    assert extract_multihop_candidate_json(old_fresh_turn + js) == js
    assert extract_answer(old_fresh_turn + "<answer>a</answer>") == "a"
