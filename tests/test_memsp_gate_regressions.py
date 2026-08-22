import random
from types import SimpleNamespace

import pytest

from quarl.memsp.live_proposer import gate_candidate, temporal_answer_is_bare_relative
from quarl.memsp.question_factory import Factory
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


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


def test_prefix_validation_refuses_near_duplicate_gate_without_parity():
    trainer = SimpleNamespace(disable_near_duplicate_gate=False)
    run = MemSPRayTrainer._run_one_prefix_refresh_candidate.__get__(trainer)

    with pytest.raises(RuntimeError, match="Refusing mismatched train/validation"):
        run(0.0)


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
        "candidate_hidden_no_memory_answer_equivalence"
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
