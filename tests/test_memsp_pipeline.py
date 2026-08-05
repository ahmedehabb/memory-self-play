import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.memsp.question_factory import Factory, render_spans
from quarl.memsp.live_proposer import gate_candidate, parse_candidate
from quarl.memsp.stage2_prompts import (
    WRITER_OPS_JSON_SCHEMA, WRITER_OPS_TEMPLATE, apply_ops_locally,
    attach_provenance, canonicalize_relative_date, parse_ops, retrieve_entries,
    update_retention_score, validate_operation_targets, validate_update,
)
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
    fixed_validation_snapshots,
    grouped_stage4_question_sources,
    qproposer_update_indices,
    role_update_order_for_step,
    select_prefix_candidate,
    selfplay_dialog_indices,
    stable_int_seed,
    strip_leading_think,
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
    fingerprint_cosine_parts,
    gradient_fingerprint,
    role_update_minibatch_size,
)
from quarl.memsp.plot_curves import plot_curves


class _CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) for character in text]


def test_quark_rollout_forwards_request_scoped_schema_and_token_cap(monkeypatch):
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
    assert captured == {
        "json_schema": '{"type":"object"}',
        "max_new_tokens": 8192,
    }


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
    batch = SimpleNamespace(batch={"response_mask": original.clone()})
    trainer = SimpleNamespace()
    with pytest.raises(RuntimeError, match="refusing to fabricate"):
        MemSPRayTrainer._capture_role_log_prob(trainer, batch, "writer")
    assert torch.equal(batch.batch["response_mask"], original)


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


def test_role_survival_plot_is_written(tmp_path):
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


def test_sufficiency_judge_deduplicates_cycle_padding_and_can_preserve_rationale():
    calls = []

    class Judge:
        def sufficiency_check(self, memory, question, answer, **kwargs):
            calls.append((memory, question, answer))
            return {"sufficient": True, "details": ["post-write evidence"]}

    trainer = SimpleNamespace(
        judge=Judge(),
        judge_n_votes=3,
        judge_method="direct",
        judge_workers=2,
        _last_judge_rationale=[["keep post rationale"]],
    )
    trainer._judge_sufficiency = MemSPRayTrainer._judge_sufficiency.__get__(trainer)
    records = [{"memory_text": "Rex is her dog."}]
    repeated = [[
        {"q": "What is her dog's name?", "a": "Rex"},
        {"q": "What is her dog's name?", "a": "Rex"},
    ]]

    verdicts = trainer._judge_sufficiency(
        records, repeated, store_rationale=False
    )

    assert verdicts == [[1, 1]]
    assert calls == [("Rex is her dog.", "What is her dog's name?", "Rex")]
    assert trainer._last_judge_rationale == [["keep post rationale"]]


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


def test_grouped_stage4_raises_when_entire_batch_has_zero_valid_questions():
    """No offline pool backstop anymore: if every dialog in the batch failed
    to produce a single valid live question, fail loudly (proposer collapse)
    rather than silently padding from a static pool."""
    extras = [{"questions": json.dumps([])} for _ in range(2)]
    with pytest.raises(RuntimeError, match="zero valid questions"):
        grouped_stage4_question_sources(extras, [[]], writer_n=2)


def test_selfplay_dialog_selection_never_depends_on_legacy_question_pool():
    assert selfplay_dialog_indices(8, writer_n=4, world_size=4) == list(range(8))
    assert selfplay_dialog_indices(5, writer_n=2, world_size=4) == [0, 1, 2, 3]


def test_qproposer_reinforce_filters_rows_but_grpo_keeps_complete_groups():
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
    ) == [0, 1, 2, 3]


def test_writer_update_indices_excludes_empty_groups_from_all_actor_losses():
    questions = [[], [], [{"q": "own live"}], [{"q": "own live"}]]
    assert writer_update_indices(questions, writer_n=2, world_size=2) == [2, 3]


def test_writer_update_indices_rejects_partial_grpo_group():
    with pytest.raises(ValueError, match="disagree"):
        writer_update_indices([[], [{"q": "probe"}]], writer_n=2, world_size=2)


def test_multihop_sampling_prefers_related_cross_session_excerpts():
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
    spans = sample_spans(sessions, "multi_hop", __import__("random").Random(4))
    assert {span["session_id"] for span in spans} == {"s1", "s2"}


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

    entries, _, stats = apply_ops_locally(
        [], [{"op": "add", "text": "ab cd"}], budget_tokens=10,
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


def test_local_ops_reject_complete_transaction_targeting_its_own_add():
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
    assert next_id == 0
    assert entries == []
    assert stats["applied"] == 0
    assert stats["skipped_unknown_id"] == 1
    assert stats["transaction_rejected"] == 1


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


def test_writer_target_validation_rejects_unknown_and_conflicting_edits():
    assert validate_operation_targets(
        [{"op": "update", "id": "m2"}], {"m1"}
    ) == "unknown_target_id:m2"
    assert validate_operation_targets(
        [{"op": "update", "id": "m1"}, {"op": "delete", "id": "m1"}], {"m1"}
    ) == "conflicting_target_id:m1"
    assert validate_operation_targets(
        [{"op": "add", "text": "new"}, {"op": "delete", "id": "m1"}], {"m1"}
    ) is None


def test_semantically_bad_but_valid_update_executes_for_downstream_reward():
    old = [{
        "id": "m1", "fact": "Caroline visited an LGBTQ support group.",
        "source_sessions": [], "source_span_ids": [], "history": [],
    }]
    new, _, stats = apply_ops_locally(old, [{
        "op": "update", "id": "m1", "update_kind": "progression",
        "fact": (
            "Caroline visited an LGBTQ support group. Caroline is researching adoption "
            "agencies and plans to create a home for children."
        ),
    }], budget_tokens=200, next_id_start=1)
    assert stats["applied"] == 1
    assert new[0]["fact"] != old[0]["fact"]
    assert "adoption agencies" in new[0]["fact"]

    # The semantic heuristic is deliberately shadow-only: it flags the risky
    # append/consolidation, but the environment still executes it so real
    # delta-F1 and retention probes—not a lexical veto—decide its reward.
    valid, reason = validate_update(old[0], {
        "op": "update", "id": "m1", "update_kind": "progression",
        "fact": new[0]["fact"],
    })
    assert valid is False
    assert reason == "append_consolidation"


def test_update_retention_score_full_retention_scores_one():
    old = {"id": "m1", "fact": "Evan enjoys hiking on weekends.",
           "source_sessions": [], "source_span_ids": [], "history": []}
    new = {"op": "update", "id": "m1", "fact": "Evan enjoys hiking on weekends with his dog."}
    assert update_retention_score(old, new) == 1.0


def test_update_retention_score_catches_detail_stripping_validate_update_misses():
    # Real case traced from w3_nogrounded's step30->step50 crash (2026-08-04):
    # a detailed fact compressed down to a bare event mention. validate_update's
    # min(old,new)-normalized overlap scores this near-perfectly (the surviving
    # words are all shared), which is exactly the blind spot this function
    # exists to close.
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

    valid, reason = validate_update(old, new)
    assert valid is True  # confirms the blind spot: the existing gate sees nothing wrong

    retention = update_retention_score(old, new)
    assert retention < 0.3  # the new function does catch it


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


def test_writer_ops_parser_rejects_unprompted_line_format_atomically():
    assert parse_ops(
        "<memory_ops>\nADD Alice adopted a dog.\nDELETE 12\n</memory_ops>"
    ) == []


def test_writer_prompt_and_schema_define_only_bare_json():
    assert "<memory_ops>" not in WRITER_OPS_TEMPLATE
    assert "</memory_ops>" not in WRITER_OPS_TEMPLATE
    assert "bare JSON object" in WRITER_OPS_TEMPLATE
    assert WRITER_OPS_JSON_SCHEMA["required"] == ["add", "update", "delete"]

    # Validate the examples after Python formatting, exactly as the model sees
    # them. A malformed in-context example would teach the failure mode while
    # the standalone schema test above still passed.
    rendered = WRITER_OPS_TEMPLATE.format(
        bank_tokens=0, budget=100, bank_entries=0, shown_entries=0,
        memory="- (empty)", sessions="[span_id=s1:1] Alice: I moved.",
    )
    examples = re.findall(r"^  (\{\"add\":.*\})$", rendered, re.MULTILINE)
    assert len(examples) == 2
    for example in examples:
        payload = json.loads(example)
        assert set(payload) == {"add", "update", "delete"}
    assert r'escape it as `\"`' in rendered


def test_prefix_candidate_floor_is_enforced_not_observational():
    assert select_prefix_candidate([(0, 0.69, 1000), (1, 0.5, 2000)], 0.7) is None
    assert select_prefix_candidate([(0, 0.8, 1000), (1, 0.7, 2000)], 0.7) == 1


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
    with pytest.raises(ValueError, match="missing stream"):
        fixed_validation_snapshots(payload, timelines, ["locomo_conv-49"])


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


def test_writer_ops_parser_rejects_one_bad_operation_atomically():
    text = (
        '{"add":[{"text":"Alice moved to Munich.","source_span_ids":["s1:1"]}],'
        '"update":[{"id":"","update_kind":"progression","text":"Bob adopted a dog.","source_span_ids":["s1:2"]}],'
        '"delete":[]}'
    )
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["partial"] is True
    assert diagnostics["raw_operations"] == 2
    assert diagnostics["valid_operations"] == 0
    assert diagnostics["invalid_operations"] == 1
    assert diagnostics["valid_operation_frac"] == 0.0
    assert diagnostics["error"] == "operation_1_invalid_id"
    assert diagnostics["operation_errors"] == ["operation_1_invalid_id"]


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
    ops = parse_ops(
        '{"add":[{"text":"Alice adopted Max.","source_span_ids":["s2:3"]}],'
        '"update":[{"id":"m2","update_kind":"progression","text":"Bob moved to Munich.","source_span_ids":["s2:4"]}],'
        '"delete":[{"id":"m3"}]}'
    )
    assert ops == [
        {"op": "add", "text": "Alice adopted Max.", "source_span_ids": ["s2:3"],
        },
        {"op": "update", "id": "m2", "update_kind": "progression",
         "text": "Bob moved to Munich.", "source_span_ids": ["s2:4"]},
        {"op": "delete", "id": "m3"},
    ]


def test_writer_ops_parser_rejects_a_single_malformed_operation_atomically():
    text = json.dumps({
        "add": [{"text": "Alice adopted Max.", "source_span_ids": ["s2:3"], "id": "m2"}],
        "update": [], "delete": [],
    })
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert ops == []
    assert diagnostics["contract_valid"] is False
    assert diagnostics["valid_operation_frac"] == 0.0
    assert diagnostics["error"] == "operation_0_invalid_fields"


def test_writer_ops_parser_allows_many_operations_and_leaves_capacity_to_environment():
    text = json.dumps({"add": [
        {"text": f"Alice fact {i}", "source_span_ids": ["s1:1"]} for i in range(33)
    ], "update": [], "delete": []})
    assert len(parse_ops(text)) == 33
    assert parse_ops(text, max_ops=32) == []


def test_writer_ops_parser_rejects_xml_operations():
    assert parse_ops(
        '<ADD>Alice adopted Max.</ADD>\n'
        '<UPDATE id="m2">Bob moved.</UPDATE>\n'
        '<DELETE m3/>'
    ) == []


def test_provenance_and_relative_date_are_mechanical():
    sessions = [{"session_id": "s2", "timestamp": "25 May 2022", "turns": [
        {"speaker": "Gina", "text": "I heard back today."}
    ]}]
    op = attach_provenance({"op": "add", "text": "Gina heard back today.",
                            "source_span_ids": ["s2:1"]}, sessions)
    # Since 2026-08-03 the original wording is KEPT and the resolved absolute
    # date is appended, so no downstream role has to do the arithmetic. Storing
    # bare relative wording made temporal the worst question type in the bank
    # (57.1% of temporal answers were unrecoverable). See ANTIPATTERNS.md #7.
    assert op["fact"] == "Gina heard back today (25 May 2022)."
    assert op["source_sessions"] == [
        {"session_id": "s2", "timestamp": "25 May 2022"}
    ]
    assert canonicalize_relative_date("today", "25 May 2022") == "2022-05-25"
    assert canonicalize_relative_date("yesterday", "25 May 2022") == "2022-05-24"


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
    assert op["fact"] == "Gina adopted Max yesterday (25 May 2022)."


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
    text = json.dumps({"add": [{
        "text": "Calvin sang the song \"California Love\".",
        "source_span_ids": ["s2:8"],
    }], "update": [], "delete": []})
    ops, diagnostics = parse_ops(text, return_diagnostics=True)
    assert diagnostics["contract_valid"]
    assert ops[0]["text"] == 'Calvin sang the song "California Love".'


class _AuditFactory(Factory):
    def __init__(self, response):
        self.response = response

    def chat(self, messages, temperature=0.7, max_tokens=200):
        return self.response

    def match(self, question, gold, answer):
        return gold.lower() == answer.lower()

    def gate_a(self, q, a, spans, distractor_spans, rng):
        self.revalidated = (q, a, [s["span_id"] for s in spans])
        return True


class _GateQRejectingFactory(Factory):
    """Always fails gate_q, always passes gate_a -- isolates the toggle."""

    def __init__(self):
        self.distractors = 0

    def gate_q(self, q, a, spans, qtype=None):
        return False

    def gate_a_details(self, q, a, spans, distractor_spans, rng):
        return {"passed": True, "supporting_span_ids": [s["span_id"] for s in spans]}

    def gate_b_details(self, q, a, spans, sessions, rng):
        return {
            "verdict": "unique",
            "question": q,
            "answer": a,
            "reason": "supported",
        }

    def gate_c_details(self, q, a):
        return {"passed": True}


def test_gate_q_toggle_bypasses_the_subjective_audit_when_disabled():
    """Regression for the 2026-07-27 gate_Q experiment. enable_gate_q defaults
    to False as of 2026-08-04 (dropped -- LLM-taste audit, not a sufficiency/
    correctness check, per gate_candidate's own docstring): a candidate
    gate_q would reject must reach the functional gates (gate_A etc.)
    instead, unaffected, under the new default. enable_gate_q=True still
    restores the old behavior for anyone reproducing a pre-2026-08-04 recipe."""
    factory = _GateQRejectingFactory()
    sessions = [{"session_id": "s1", "timestamp": "", "turns": [
        {"speaker": "Alice", "text": "I live in Berlin."}]}]
    spans = [{"session_id": "s1", "timestamp": "", "span_id": "s1:0", "text": "irrelevant"}]
    rng = random.Random(1)

    default_rec = gate_candidate(
        factory, sessions, "stream", "Where does Alice live?", "Berlin",
        spans, "single_hop", rng, skip_dedup=True,
    )
    assert default_rec["reject_stage"] != "gate_Q"

    restored_rec = gate_candidate(
        factory, sessions, "stream", "Where does Alice live?", "Berlin",
        spans, "single_hop", rng, skip_dedup=True, enable_gate_q=True,
    )
    assert restored_rec["valid"] is False
    assert restored_rec["reject_stage"] == "gate_Q"


def test_full_dialog_audit_revalidates_correction():
    factory = _AuditFactory(
        '{"verdict":"corrected","canonical_answer":"Munich",'
        '"corrected_question":"Where does Alice currently live?",'
        '"supporting_span_ids":["s2:0"]}'
    )
    sessions = [
        {"session_id": "s1", "timestamp": "2024-01-01", "turns": [
            {"speaker": "Alice", "text": "I live in Berlin."}]},
        {"session_id": "s2", "timestamp": "2024-02-01", "turns": [
            {"speaker": "Alice", "text": "I moved to Munich."}]},
    ]
    verdict, question, answer = factory.gate_b(
        "Where does Alice live?", "Berlin", [], sessions, None
    )
    assert (verdict, question, answer) == (
        "relabeled", "Where does Alice currently live?", "Munich"
    )
    assert factory.revalidated[2] == ["s1:0", "s2:0"]


def test_full_dialog_audit_rejects_unknown_support_span():
    factory = _AuditFactory(
        '{"verdict":"supported","canonical_answer":"Berlin",'
        '"supporting_span_ids":["invented:0"]}'
    )
    sessions = [{"session_id": "s1", "timestamp": "", "turns": [
        {"speaker": "Alice", "text": "I live in Berlin."}]}]
    verdict, _, _ = factory.gate_b("Where does Alice live?", "Berlin", [], sessions, None)
    assert verdict == "reject"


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

    class _FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True}

    def _fake_get(url, timeout=None):
        seen_timeouts.append(timeout)
        return _FakeResponse()

    def _fake_post(url, json=None, timeout=None):
        seen_timeouts.append(timeout)
        return _FakeResponse()

    monkeypatch.setattr("quarl.trainer.ppo.memsp_ray_trainer.requests.get", _fake_get)
    monkeypatch.setattr("quarl.trainer.ppo.memsp_ray_trainer.requests.post", _fake_post)

    stub._mem("status", {})
    stub._mem("write", {"episode_id": "e1"})

    assert seen_timeouts == [123.0, 123.0]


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
