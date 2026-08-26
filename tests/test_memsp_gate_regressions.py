import json
import random
from types import SimpleNamespace

import pytest

from quarl.memsp.live_proposer import (
    build_proposer_row,
    gate_candidate,
    proposer_format_contract_violation,
    question_requests_time,
    temporal_answer_contract_violation,
    temporal_answer_is_bare_relative,
)
from quarl.memsp.question_factory import Factory
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _combine_gate_a_verdict,
)


@pytest.mark.parametrize(
    "answer",
    [
        "a few years ago",
        "two months ago",
        "last Friday",
        "the other day",
        "this morning",
    ],
)
def test_temporal_gate_rejects_unanchored_relative_answers(answer):
    assert temporal_answer_is_bare_relative(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "25 May 2022",
        "Friday, 25 May 2022",
        "summer 2019",
        "growing up",
        "during childhood",
        "when he was growing up",
        "last weekend of April 2023",
        "last Friday (7 April 2023)",
    ],
)
def test_temporal_gate_accepts_anchored_answers(answer):
    assert not temporal_answer_is_bare_relative(answer)


def test_temporal_gate_rejects_invented_day_for_bare_week_evidence():
    spans = [{
        "text": "John: Last week I visited the veterans' hospital.",
        "timestamp": "3:34 pm on 17 July, 2023",
    }]
    assert temporal_answer_contract_violation("10 July 2023", spans) == (
        "unsupported_day_precision_from_week_period"
    )
    assert temporal_answer_contract_violation(
        "the week before 17 July 2023", spans
    ) is None


def test_temporal_gate_preserves_mechanical_and_coarse_granularity():
    assert temporal_answer_contract_violation(
        "28 July 2023",
        [{"text": "Maria: I got a puppy two weeks ago."}],
    ) is None
    assert temporal_answer_contract_violation(
        "March 2023",
        [{"text": "John: I attended the convention last month."}],
    ) is None
    assert temporal_answer_contract_violation(
        "the weekend of 15 July 2023",
        [{"text": "Maria: I went hiking last weekend."}],
    ) is None


def test_temporal_gate_checks_exact_relative_date_arithmetic():
    spans = [{
        "text": "Maria: I got a puppy two weeks ago.",
        "timestamp": "12:10 am on 11 August, 2023",
    }]
    assert temporal_answer_contract_violation("28 July 2023", spans) is None
    assert temporal_answer_contract_violation("29 July 2023", spans) == (
        "incorrect_mechanical_relative_date"
    )


@pytest.mark.parametrize(
    "question",
    [
        "When did Maria start aerial yoga?",
        "What activity does Maria use for peace, and when did she start it?",
        "What year did John graduate?",
        "How long ago did Maria move?",
    ],
)
def test_temporal_clause_detection_is_independent_of_qtype(question):
    assert question_requests_time(question)


def test_multihop_temporal_clause_cannot_bypass_gate_t():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "source_kind": "current",
            "timestamp": "12 June 2023", "text": "Maria: Aerial yoga helps me switch off.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "source_kind": "historical",
            "timestamp": "17 December 2022", "text": "Maria: I just started aerial yoga.",
        },
    ]
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="What activity helps Maria relax, and when did she start it?",
        a="aerial yoga, recently", spans=spans, qtype="multi_hop",
        rng=random.Random(0), skip_dedup=True,
        gate_t_hard_reject=False,
        precomputed_gate_a={"passed": True},
        precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
    )
    assert rec["gates"]["T_absolute_answer"]["reason"] == "relative_answer"
    assert rec["gate_t_shadow_failed"] is True
    assert rec["eligible_for_role_training"] is False


def test_temporal_proposer_receives_objective_granularity_hints():
    spans = [{
        "span_id": "s30:1",
        "session_id": "s30",
        "source_kind": "current",
        "timestamp": "12:10 am on 11 August, 2023",
        "text": "Maria: I got a puppy two weeks ago.",
    }]
    prompt = build_proposer_row(
        "w", "stream", "temporal", spans, 0, context_spans=spans
    )["prompt"][1]["content"]
    assert "'two weeks ago' = 28 July 2023" in prompt

    week_span = [{
        **spans[0],
        "span_id": "s24:1",
        "timestamp": "3:34 pm on 17 July, 2023",
        "text": "John: Last week I visited the veterans' hospital.",
    }]
    prompt = build_proposer_row(
        "w", "stream", "temporal", week_span, 0, context_spans=week_span
    )["prompt"][1]["content"]
    assert "the week before 17 July 2023" in prompt
    assert "no invented event day" in prompt


def test_format_gate_rejects_unresolved_template_placeholder():
    assert proposer_format_contract_violation(
        "What did [Name] do earlier and later?", "aerial yoga; volunteering"
    ) == "unresolved_template_placeholder"


def test_multihop_prompt_does_not_teach_generic_change_wrappers():
    spans = [
        {
            "span_id": "s2:1", "session_id": "s2", "source_kind": "current",
            "timestamp": "2 February 2023", "text": "Jo: I now visit the yoga studio often.",
        },
        {
            "span_id": "s1:1", "session_id": "s1", "source_kind": "historical",
            "timestamp": "1 January 2023", "text": "Jo: A colleague invited me to beginner yoga.",
        },
    ]
    prompt = build_proposer_row(
        "w", "stream", "multi_hop", spans, 0, context_spans=[spans[0]],
        composition_mode="evidence_driven",
    )["prompt"][1]["content"]

    assert 'wording such as "earlier ... and later ..."' not in prompt
    assert 'Do NOT use "changed", "shifted", "transitioned"' in prompt
    assert "Two different projects, trips, events, activities, or people" in prompt
    assert "Shared vocabulary alone is not coreference" in prompt


def test_gate_a_calibrates_event_identity_and_unresolved_coreference():
    template = MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE
    assert "two projects, not one project whose focus changed" in template
    assert "same person and concrete activity" in template
    assert "cannot be resolved to the earlier project" in template
    assert "Repeated generic words such as project, event, support, care" in template


def test_gate_a_rescues_only_temporal_protocol_inconclusive_with_support():
    assert _combine_gate_a_verdict(
        quality_verdict=None,
        support_verdict="correct",
        hidden_exact=False,
        qtype="temporal",
        temporal_contract_ok=True,
    ) == "correct"
    assert _combine_gate_a_verdict(
        quality_verdict=None,
        support_verdict="correct",
        hidden_exact=False,
        qtype="multi_hop",
        temporal_contract_ok=True,
    ) == "inconclusive"
    assert _combine_gate_a_verdict(
        quality_verdict="invalid",
        support_verdict="correct",
        hidden_exact=True,
        qtype="temporal",
        temporal_contract_ok=True,
    ) == "incorrect"


def test_candidate_support_prompt_resolves_calendar_relations():
    prompt = MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE.format(
        information_json="[]",
        question="When did it happen?",
        candidate_answer="20 July 2023",
    )
    assert "dated timestamp determines its weekday mechanically" in prompt
    assert "resolve 'yesterday', 'last Friday', 'last year'" in prompt


def test_temporal_proposer_prompt_allows_supported_life_stage_granularity():
    from quarl.memsp.live_proposer import WHOLE_SESSION_INSTRUCTIONS

    prompt = WHOLE_SESSION_INSTRUCTIONS["temporal"]
    assert "coarse life stage" in prompt
    assert "do not invent a calendar date" in prompt


def test_relative_temporal_gate_can_be_preserved_as_shadow_review():
    span = {
        "span_id": "s1:1",
        "session_id": "s1",
        "timestamp": "2023-01-01",
        "text": "Alice: I went there last year.",
    }
    rec = gate_candidate(
        Factory(), sessions=[], stream_id="stream",
        q="When did Alice go there?", a="last year", spans=[span],
        qtype="temporal", rng=random.Random(0), skip_dedup=True,
        gate_t_hard_reject=False,
        precomputed_gate_a={"passed": True},
        precomputed_gate_b={"passed": True},
        precomputed_gate_c={"passed": True},
    )
    assert rec["valid"] is True
    assert rec["gate_t_shadow_failed"] is True
    assert rec["gate_t_hard_reject_enabled"] is False
    assert rec["gates"]["T_absolute_answer"]["reason"] == "relative_answer"
    assert rec["review_required"] is True
    assert rec["eligible_for_role_training"] is False


def test_prefix_validation_refuses_near_duplicate_gate_without_parity():
    trainer = SimpleNamespace(disable_near_duplicate_gate=False)
    trainer._run_prefix_refresh_candidates = (
        MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)
    )
    run = MemSPRayTrainer._run_one_prefix_refresh_candidate.__get__(trainer)

    with pytest.raises(RuntimeError, match="Refusing mismatched train/validation"):
        run(0.0)


def test_prefix_candidates_share_padded_dispatch_but_keep_independent_state():
    dispatches = []

    class FakeTokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return str(text).split()

        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    def prepare(rows):
        dispatches.append(rows)
        return rows

    def generate(rows, _timing, **kwargs):
        assert kwargs == {
            "phase": "prefix_refresh", "n": 1, "temperature": 0.7,
        }
        session_index = len(dispatches)
        responses = []
        for row_index, _row in enumerate(rows):
            candidate_index = min(row_index, 2)
            responses.append(json.dumps({
                "add": [{
                    "text": f"Alice candidate {candidate_index} session {session_index}",
                    "source_span_ids": [f"s{session_index}:1"],
                }],
                "update": [],
                "delete": [],
            }))
        return SimpleNamespace(batch={"responses": responses})

    trainer = SimpleNamespace(
        disable_near_duplicate_gate=True,
        stream_sessions={"stream": [
            {"session_id": "s1", "turns": [{"speaker": "A", "text": "Alice one"}]},
            {"session_id": "s2", "turns": [{"speaker": "A", "text": "Alice two"}]},
        ]},
        actor_rollout_wg=SimpleNamespace(world_size=4),
        tokenizer=FakeTokenizer(),
        writer_retrieval_topk=10,
        writer_native_thinking=False,
        dense_entry_max_tokens=1000,
        global_steps=0,
        _prefix_budget=lambda _session, _stream: 1000,
        _writer_reward_contract=lambda: "",
        _dense_entry_token_count=lambda text: len(text.split()),
        _prepare_solving_batch_from_data=prepare,
        _generate_role_trajectories=generate,
    )
    run = MemSPRayTrainer._run_prefix_refresh_candidates.__get__(trainer)

    candidates = run(0.7, 3)

    # One 3-real + 1-padding dispatch per session.  The previous sequential
    # implementation made three 1-real + 3-padding dispatches per session.
    assert len(dispatches) == 2
    assert [len(rows) for rows in dispatches] == [4, 4]
    assert [row["extra_info"]["index"] for row in dispatches[0][:3]] == [0, 1, 2]
    assert dispatches[0][3]["extra_info"]["refresh_stream_id"] == "__padding__"

    assert len(candidates) == 3
    for candidate_index, (snapshots, _totals, records, stats) in enumerate(candidates):
        final_facts = [entry["fact"] for entry in snapshots["stream"][1]]
        assert final_facts == [
            f"Alice candidate {candidate_index} session 1",
            f"Alice candidate {candidate_index} session 2",
        ]
        assert len(records) == 2
        assert stats["stream"]["contract_valid_rate"] == 1.0


def test_trajectory_dump_preserves_per_row_reward_values(tmp_path):
    import torch

    class FakeTokenizer:
        @staticmethod
        def batch_decode(responses, skip_special_tokens=True):
            return responses

    trainer = SimpleNamespace(
        config=SimpleNamespace(
            trainer=SimpleNamespace(default_local_dir=str(tmp_path / "checkpoints"))
        ),
        tokenizer=FakeTokenizer(),
        global_steps=3,
        run_namespace="dump-test",
        memory_budget=100,
        answer_reward_metric="token_f1",
    )
    writer_batch = SimpleNamespace(batch={
        "responses": ["writer zero", "writer one"],
        "token_level_scores": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    })
    solver_batch = SimpleNamespace(
        batch={
            "responses": ["<answer>zero</answer>", "<answer>one</answer>"],
            "token_level_scores": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        },
        non_tensor_batch={"extra_info": [
            {"writer_idx": 0, "q_idx": 0, "question": "q0", "answer": "zero"},
            {"writer_idx": 1, "q_idx": 0, "question": "q1", "answer": "one"},
        ]},
    )
    mem_records = [
        {"episode_id": "e0", "memory_text": "m0", "n_tokens": 1},
        {"episode_id": "e1", "memory_text": "m1", "n_tokens": 2},
    ]
    dump = MemSPRayTrainer._dump_memsp_step.__get__(trainer)

    dump(
        writer_batch, solver_batch, mem_records,
        [[{"kind": "single_hop"}], [{"kind": "temporal"}]],
        [[1], [0]],
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trajectories" / "step_0003.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["writer_reward"] for record in records] == [3.0, 7.0]
    assert [record["solver_reward"] for record in records] == [11.0, 15.0]


def test_gate_c_equivalence_row_contains_answers_but_no_evidence():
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


def test_gate_b_does_not_repeat_quality_vote_and_gate_c_compares_hidden_answer():
    calls = []
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        phase = (
            "support" if "direct_verification_candidates" in kwargs
            else "evidence"
        )
        state["phase"] = phase
        state["n"] = len(mem_records)
        calls.append((phase, kwargs))
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        assert state["n"] == 3
        responses = (
            [
                "<verdict>Valid</verdict><answer>Rex</answer>",
                "<answer>Rex</answer>",
                "<answer>Unknown</answer>",
            ]
            if state["phase"] == "evidence"
            else [
                "<answer>Correct</answer>",
                "<answer>Correct</answer>",
                "<answer>Incorrect</answer>",
            ]
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={
                "extra_info": [{"writer_idx": i} for i in range(3)]
            },
        )

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5,
        qprop_verification_batch_size=8,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    parsed = {0: {
        "q": "What is the dog's name?",
        "a": "Rex",
        "spans": [span],
        "sessions": [],
        "stream_id": "stream",
        "rng": random.Random(0),
    }}

    gate_a, gate_b, gate_c, gate_mh = trainer._solver_verify_gates_abc(
        parsed, {}
    )

    evidence_kwargs = calls[0][1]
    support_kwargs = calls[1][1]
    assert evidence_kwargs["direct_question_quality_flags"] == [
        True, False, False,
    ]
    assert support_kwargs["direct_verification_predictions"] == [
        None, None, "Unknown",
    ]
    assert gate_a[0]["verification_mode"] == (
        "candidate_hidden_quality_plus_direct_support"
    )
    assert gate_b[0]["verification_mode"] == (
        "candidate_hidden_answer_plus_direct_support"
    )
    assert "question_quality_verdict_samples" not in gate_b[0]
    assert gate_c[0]["verification_mode"] == (
        "candidate_hidden_public_prior_answer_equivalence"
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["passed"] is True
    assert gate_mh == {}


def _run_single_candidate_gate_verification(
    evidence_responses, support_responses,
):
    """Exercise the exact two-pass gate aggregation without a GPU worker."""
    state = {}

    def fake_assemble(mem_records, questions_per_mem, c, shuffle_seed=None, **kwargs):
        state["phase"] = (
            "support" if "direct_verification_candidates" in kwargs
            else "evidence"
        )
        assert len(mem_records) == 3
        return object(), []

    def fake_generate(batch, timing_raw, **kwargs):
        responses = (
            support_responses
            if state["phase"] == "support"
            else evidence_responses
        )
        return SimpleNamespace(
            batch={"responses": responses},
            non_tensor_batch={
                "extra_info": [{"writer_idx": i} for i in range(3)]
            },
        )

    trainer = SimpleNamespace(
        run_namespace="test",
        global_steps=1,
        data_seed=1,
        qprop_enable_solver_verification=True,
        qprop_enable_gate_mh=False,
        qprop_verification_f1_threshold=0.5,
        qprop_verification_batch_size=8,
        tokenizer=SimpleNamespace(
            batch_decode=lambda responses, skip_special_tokens=True: responses
        ),
        _assemble_solver_branches=fake_assemble,
        _generate_solver_trajectories=fake_generate,
    )
    trainer._solver_verify_gates_abc = (
        MemSPRayTrainer._solver_verify_gates_abc.__get__(trainer)
    )
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    return trainer._solver_verify_gates_abc({0: {
        "q": "What is the dog's name?",
        "a": "Rex",
        "spans": [span],
        "sessions": [],
        "stream_id": "stream",
        "rng": random.Random(0),
    }}, {})


def test_gate_a_missing_quality_verdict_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<answer>Rex</answer>",  # Missing the required quality verdict.
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["candidate_verdict"] == "inconclusive"
    assert gate_a[0]["passed"] is None
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["passed"] is True


def test_gate_a_exact_hidden_answer_rescues_wrong_support_verdict():
    gate_a, _gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>wrong</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            # Mirrors the observed temporal failure: independent answer was
            # exact, but the disclosed-candidate verifier misread a timestamp.
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["empirical_f1"] == pytest.approx(1.0)
    assert gate_a[0]["candidate_support_verdict_samples"] == ["incorrect"]
    assert gate_a[0]["candidate_verdict"] == "correct"
    assert gate_a[0]["passed"] is True


def test_gate_a_partial_hidden_date_overlap_cannot_rescue_rejection():
    gate_a, _gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            # Partial overlap with the reference answer "Rex".
            "<verdict>Valid</verdict><answer>Rex dog</answer>",
            "<answer>wrong</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    # Different dates likewise share most tokens; only exact hidden agreement
    # is a rescue signal. Candidate-support Incorrect remains a rejection.
    assert 0.5 < gate_a[0]["empirical_f1"] < 1.0
    assert gate_a[0]["candidate_verdict"] == "incorrect"
    assert gate_a[0]["passed"] is False


def test_gate_b_exact_hidden_answer_rescues_wrong_support_verdict():
    _gate_a, gate_b, _gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_b[0]["empirical_f1"] == pytest.approx(1.0)
    assert gate_b[0]["candidate_support_verdict_samples"] == ["incorrect"]
    assert gate_b[0]["candidate_verdict"] == "correct"
    assert gate_b[0]["passed"] is True


def test_gate_b_malformed_support_verdict_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "<answer>Unknown</answer>",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Maybe</answer>",  # Outside the tiny verdict contract.
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["candidate_verdict"] == "inconclusive"
    assert gate_b[0]["passed"] is None
    assert gate_c[0]["passed"] is True


def test_gate_c_malformed_no_memory_answer_is_inconclusive_not_a_pass():
    gate_a, gate_b, gate_c, _ = _run_single_candidate_gate_verification(
        evidence_responses=[
            "<verdict>Valid</verdict><answer>Rex</answer>",
            "<answer>Rex</answer>",
            "malformed response without an answer contract",
        ],
        support_responses=[
            "<answer>Correct</answer>",
            "<answer>Correct</answer>",
            "<answer>Incorrect</answer>",
        ],
    )
    assert gate_a[0]["passed"] is True
    assert gate_b[0]["passed"] is True
    assert gate_c[0]["solver_answer_contract_valid_samples"] == [False]
    assert gate_c[0]["passed"] is None


@pytest.mark.parametrize("stage", ["A", "B", "C"])
def test_gate_candidate_excludes_inconclusive_verification_neutrally(stage):
    span = {
        "span_id": "s1:1",
        "text": "Rex is the dog.",
        "session_id": "s1",
        "timestamp": "2023-01-01",
    }
    gate_a = {"passed": True, "candidate_verdict": "correct"}
    gate_b = {"passed": True, "candidate_verdict": "correct"}
    gate_c = {"passed": True}
    target = {"A": gate_a, "B": gate_b, "C": gate_c}[stage]
    target.update({
        "passed": None,
        "verification_inconclusive": True,
        "verification_inconclusive_reasons": ["contract_invalid"],
    })
    rec = gate_candidate(
        Factory(),
        sessions=[],
        stream_id="stream",
        q="What is the dog's name?",
        a="Rex",
        spans=[span],
        qtype="single_hop",
        rng=random.Random(0),
        skip_dedup=True,
        precomputed_gate_a=gate_a,
        precomputed_gate_b=gate_b,
        precomputed_gate_c=gate_c,
    )
    assert rec["valid"] is False
    assert rec["reject_stage"] is None
    assert rec["verification_inconclusive"] is True
    assert rec["verification_inconclusive_stage"] == f"gate_{stage}"
    assert rec["selection_stage"] == (
        f"gate_{stage}_verification_inconclusive"
    )
