"""Checkpoint-exam construction: proposer sessions, gate T context, credit groups."""

import random

import pytest

from quarl.memsp.multisession import (
    proposer_context_indices,
    type_balanced_terminal_content,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def _indices(n, start, qtype="single_hop", anchor=False, seed=0, fraction=0.5, size=4):
    return proposer_context_indices(
        n, context_size=size, writer_start=start, in_episode_min_fraction=fraction,
        qtype=qtype, anchor_final_for_multihop=anchor, rng=random.Random(seed),
    )


def test_suffix_slots_always_include_written_sessions():
    for seed in range(200):
        chosen = _indices(21, 19, seed=seed)  # two-session suffix ending at 20
        assert len(chosen) == 4
        assert {19, 20} <= set(chosen)
        chosen = _indices(21, 13, seed=seed)  # eight-session suffix
        assert sum(i >= 13 for i in chosen) >= 2


def test_full_prefix_episode_samples_uniformly():
    counts = [0] * 10
    for seed in range(2000):
        for index in _indices(10, 0, seed=seed):
            counts[index] += 1
    assert min(counts) > 0.6 * max(counts)


def test_multihop_is_not_forced_onto_the_final_session_unless_anchored():
    unanchored = [_indices(21, 0, "multi_hop", seed=s) for s in range(300)]
    assert any(20 not in chosen for chosen in unanchored)
    assert all(len(chosen) >= 2 for chosen in unanchored)
    anchored = [_indices(21, 15, "multi_hop", anchor=True, seed=s) for s in range(300)]
    assert all(20 in chosen for chosen in anchored)
    assert all(sum(i >= 15 for i in chosen) >= 2 for chosen in anchored)


def test_qtype_groups_pool_exams_by_default():
    questions = [
        {"qtype": "single_hop", "first_evidence_session_index": 0,
         "evaluation_session_index": 2, "terminal_session_index": 2},
        {"qtype": "single_hop", "first_evidence_session_index": 0,
         "evaluation_session_index": 4, "terminal_session_index": 4},
        {"qtype": "single_hop", "first_evidence_session_index": 0,
         "evaluation_session_index": 4, "terminal_session_index": 4},
        {"qtype": "temporal", "first_evidence_session_index": 0,
         "evaluation_session_index": 4, "terminal_session_index": 4},
    ]
    scores = [1.0, 0.0, 0.0, 0.5]
    pooled = type_balanced_terminal_content(questions, scores, 1)
    assert pooled == pytest.approx(((1.0 + 0.0 + 0.0) / 3 + 0.5) / 2)
    split = type_balanced_terminal_content(questions, scores, 1, by_checkpoint=True)
    assert split == pytest.approx((1.0 + 0.0 + 0.5) / 3)


def _turns(session_id, texts):
    return {
        "session_id": session_id, "timestamp": f"t-{session_id}",
        "turns": [{"speaker": "A", "text": text} for text in texts],
    }


def test_gate_t_adds_relevant_unseen_later_turns_in_order():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.terminal_gate_unseen_topk = 1
    trainer._writer_dense_retriever = None  # BM25
    base = [{"session_id": "s1", "span_id": "s1:1", "text": "A: I live in Paris",
             "timestamp": "t-s1", "source_kind": "historical"}]
    spec = {
        "q": "Where does Mia live", "a": "Paris",
        "spans": base,
        "terminal_full_history_spans": list(base),
        "terminal_unseen_sessions": [
            {"position": 0, "session": _turns("s0", ["Mia lives in Lyon"])},
            {"position": 2, "session": _turns("s2", ["Mia moved to live in Rome", "I like tea"])},
            {"position": 3, "session": _turns("s3", ["The weather was nice"])},
        ],
        "terminal_session_positions": {"s0": 0, "s1": 1, "s2": 2, "s3": 3},
        "terminal_final_index": 3,
    }
    spans = trainer._terminal_gate_spans(spec)
    ids = [span["span_id"] for span in spans]
    # The earlier unseen session cannot change the answer and is ignored; the
    # later correction is added after the cited evidence.
    assert ids == ["s1:1", "s2:1"]
    trainer.terminal_gate_unseen_topk = 0
    assert trainer._terminal_gate_spans(spec) == base


def test_full_in_episode_fraction_shows_only_the_episodes_own_sessions():
    for seed in range(200):
        chosen = _indices(21, 13, seed=seed, fraction=1.0)
        assert chosen and all(i >= 13 for i in chosen)
        assert len(_indices(21, 19, seed=seed, fraction=1.0)) == 2  # a 2-session suffix shows both
    # full-prefix episodes are unaffected
    counts = [0] * 10
    for seed in range(2000):
        for index in _indices(10, 0, seed=seed, fraction=1.0):
            counts[index] += 1
    assert min(counts) > 0.6 * max(counts)


def test_credit_grouping_none_is_the_plain_mean_over_questions(monkeypatch):
    import quarl.memsp.writer_critic as wc
    questions = [
        {"qtype": "single_hop", "first_evidence_session_index": 0, "evaluation_session_index": 4,
         "terminal_session_index": 4},
        {"qtype": "single_hop", "first_evidence_session_index": 0, "evaluation_session_index": 4,
         "terminal_session_index": 4},
        {"qtype": "temporal", "first_evidence_session_index": 0, "evaluation_session_index": 4,
         "terminal_session_index": 4},
    ]
    scores = [1.0, 1.0, 0.0]
    monkeypatch.setattr(wc, "CREDIT_GROUPING", "qtype")
    assert type_balanced_terminal_content(questions, scores, 1) == pytest.approx(0.5)
    monkeypatch.setattr(wc, "CREDIT_GROUPING", "none")
    assert type_balanced_terminal_content(questions, scores, 1) == pytest.approx(2 / 3)


def test_late_endpoints_become_full_conversation_episodes():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.multi_session_horizons = [0, 4, 8]
    trainer.stream_sessions = {"a": [None] * 21, "b": [None] * 11}
    extras = [{"stream_id": "a", "k": 20}, {"stream_id": "a", "k": 12},
              {"stream_id": "a", "k": 5}, {"stream_id": "b", "k": 6}, {"stream_id": "b", "k": 2}]
    trainer.multi_session_full_prefix_from_depth = 0.0
    assert trainer._episode_horizons(extras, 0) == [0, 4, 8, 0, 4]  # old round-robin
    trainer.multi_session_full_prefix_from_depth = 0.6
    # a: k >= 12 -> full; b: k >= 6 -> full; the others rotate the bounded horizons
    assert trainer._episode_horizons(extras, 0) == [0, 0, 4, 0, 4]


def test_credit_grouping_evidence_counts_paraphrases_of_one_fact_once(monkeypatch):
    import quarl.memsp.writer_critic as wc
    base = {"first_evidence_session_index": 0, "evaluation_session_index": 4, "terminal_session_index": 4}
    questions = [
        {**base, "qtype": "multi_hop", "evidence_ids": ["s7:1", "s5:1"]},
        {**base, "qtype": "multi_hop", "evidence_ids": ["s5:1", "s7:1"]},  # paraphrase
        {**base, "qtype": "multi_hop", "evidence_ids": ["s5:1", "s7:1"]},  # paraphrase
        {**base, "qtype": "single_hop", "evidence_ids": ["s6:6"]},
    ]
    scores = [1.0, 1.0, 1.0, 0.0]
    monkeypatch.setattr(wc, "CREDIT_GROUPING", "none")
    assert type_balanced_terminal_content(questions, scores, 1) == pytest.approx(0.75)
    monkeypatch.setattr(wc, "CREDIT_GROUPING", "evidence")
    assert type_balanced_terminal_content(questions, scores, 1) == pytest.approx(0.5)
