import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from quarl.memsp.batching import (
    align_question_groups,
    last_active_role,
    select_diverse_questions,
    select_unique_questions,
    shuffle_solver_prompt_rows,
    solver_metrics_by_qtype,
)
from quarl.memsp.stage2_prompts import retrieve_entries_multiquery


def test_post_gate_selection_balances_qtypes_and_evidence_before_refill():
    questions = [
        {"q": "Single one?", "qtype": "single_hop", "evidence_ids": ["s1:1"], "_prop_k": 0},
        {"q": "Single two?", "qtype": "single_hop", "evidence_ids": ["s1:1"], "_prop_k": 1},
        {"q": "Single three?", "qtype": "single_hop", "evidence_ids": ["s1:2"], "_prop_k": 2},
        {"q": "When event?", "qtype": "temporal", "evidence_ids": ["s2:1"], "_prop_k": 3},
        {"q": "Retained fact?", "qtype": "retention", "evidence_ids": ["s0:1"], "_prop_k": 4},
    ]
    selected = select_diverse_questions(
        questions, limit=4,
        qtype_order=["single_hop", "multi_hop", "temporal", "retention"],
        similarity_threshold=1.0,
    )
    # First cycle takes one survivor from every available type; only then can
    # the dominant single-hop bucket receive another slot.
    assert [question["_prop_k"] for question in selected] == [0, 3, 4, 2]
    assert len({tuple(question["evidence_ids"]) for question in selected}) == 4


def test_lr_scheduler_advances_after_last_nonempty_role_only():
    order = ["writer", "solver", "qproposer"]
    assert last_active_role(order, {
        "writer": object(), "solver": object(), "qproposer": object(),
    }) == "qproposer"
    assert last_active_role(order, {
        "writer": object(), "solver": object(), "qproposer": None,
    }) == "solver"
    assert last_active_role(order, {
        "writer": None, "solver": None, "qproposer": None,
    }) is None


def test_writer_working_set_rank_interleaves_turn_queries():
    entries = [
        {"id": "m1", "fact": "Alice runs marathons."},
        {"id": "m2", "fact": "Bob cooks ramen."},
        {"id": "m3", "fact": "Alice adopted a dog."},
    ]
    selected = retrieve_entries_multiquery(
        entries, ["Alice dog", "Bob ramen"], topk=2, per_query_topk=1
    )
    assert [entry["id"] for entry in selected] == ["m3", "m2"]


def test_writer_working_set_multiquery_forwards_dense_retriever():
    entries = [
        {"id": "m1", "fact": "Alice runs marathons."},
        {"id": "m2", "fact": "Bob cooks ramen."},
        {"id": "m3", "fact": "Alice adopted a dog."},
    ]

    class _FakeDenseRetriever:
        def __init__(self):
            self.calls = []

        def rank(self, ranked_entries, query):
            self.calls.append(query)
            # Always prefer m2 regardless of query, to prove the multiquery
            # wrapper is actually deferring to this retriever's ranking
            # rather than falling back to BM25.
            ids = [e["id"] for e in ranked_entries]
            return sorted(range(len(ranked_entries)), key=lambda i: ids[i] != "m2")

    fake = _FakeDenseRetriever()
    selected = retrieve_entries_multiquery(
        entries, ["Alice dog", "Bob ramen"], topk=2, per_query_topk=1,
        dense_retriever=fake,
    )
    assert [entry["id"] for entry in selected] == ["m2"]
    assert fake.calls == ["Alice dog", "Bob ramen"]


def test_unique_question_selection_never_cycle_pads_or_rewrites():
    questions = [
        {"q": "Where does Alice live?", "a": "Berlin", "_prop_k": 0},
        {"q": "Where   does Alice live?", "a": "Berlin", "_prop_k": 1},
        {"q": "What is Alice's job?", "a": "designer", "_prop_k": 2},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert selected == [questions[0], questions[2]]
    assert [question["_prop_k"] for question in selected] == [0, 2]
    assert select_unique_questions(questions, limit=1) == [questions[0]]
    assert select_unique_questions(questions, limit=0) == []


def test_unique_question_selection_drops_same_batch_paraphrases():
    """Gate D defers same-batch redundancy to slot selection; it must act on it.

    Real accepted set from ``w2_qprop32``: four variants of one question all
    reached the solver because only exact strings were compared (86.6% of
    dialog-steps carried at least one such pair).
    """
    questions = [
        {"q": "When did Maria donate her old car to the homeless shelter?", "_prop_k": 0},
        {"q": "On what date did Maria donate her old car to the homeless shelter?", "_prop_k": 1},
        {"q": "When did Maria donate her old car to a homeless shelter?", "_prop_k": 2},
        {"q": "What is Maria's job?", "_prop_k": 3},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 3]
    # first-seen wins, so selection stays independent of rollout order effects
    assert selected[0] is questions[0]


def test_unique_question_selection_keeps_genuinely_distinct_questions():
    questions = [
        {"q": "Where does Alice live?", "_prop_k": 0},
        {"q": "What is Alice's job?", "_prop_k": 1},
        {"q": "Which dog breed did Bob adopt?", "_prop_k": 2},
    ]
    assert len(select_unique_questions(questions, limit=8)) == 3
    # threshold of 1.0 restores exact-match-only behaviour
    near = [
        {"q": "When did Maria donate her car?", "_prop_k": 0},
        {"q": "When did Maria donate her old car?", "_prop_k": 1},
    ]
    assert len(select_unique_questions(near, limit=8, similarity_threshold=1.0)) == 2
    with pytest.raises(ValueError):
        select_unique_questions(near, limit=8, similarity_threshold=0.0)


def test_solver_prompt_shuffle_preserves_pair_rows_and_attribution():
    rows = [
        {"extra_info": {
            "index": index,
            "writer_idx": index // 3,
            "q_idx": index % 3,
            "question": f"q{index}",
        }}
        for index in range(12)
    ]
    shuffled = shuffle_solver_prompt_rows(rows, seed=17)
    assert [row["extra_info"]["question"] for row in shuffled] != [
        f"q{index}" for index in range(12)
    ]
    assert {
        (
            row["extra_info"]["writer_idx"],
            row["extra_info"]["q_idx"],
            row["extra_info"]["question"],
        )
        for row in shuffled
    } == {
        (index // 3, index % 3, f"q{index}") for index in range(12)
    }
    assert [row["extra_info"]["index"] for row in shuffled] == list(range(12))
    assert [row["extra_info"]["index"] for row in rows] == list(range(12))
    assert [
        row["extra_info"]["question"]
        for row in shuffle_solver_prompt_rows(rows, seed=17)
    ] == [row["extra_info"]["question"] for row in shuffled]


def test_question_alignment_never_duplicates_and_keeps_delta_pairs_symmetric():
    groups = [
        [{"q": "q0"}, {"q": "q1"}, {"q": "q2"}],
        [{"q": "q3"}, {"q": "q4"}],
    ]
    aligned, dropped = align_question_groups(
        groups,
        writer_n=4,
        rollout_n=2,
        world_size=4,
        include_shared_baseline=True,
        seed=9,
    )
    retained = [question["q"] for group in aligned for question in group]
    assert dropped == 1
    assert len(retained) == 4
    assert len(set(retained)) == 4
    assert set(retained) < {f"q{index}" for index in range(5)}
    assert (len(retained) * 4 * 2) % 4 == 0  # post-write trajectories
    assert (len(retained) * 2) % 4 == 0  # shared pre-write trajectories


def test_question_alignment_is_noop_when_batches_already_split_evenly():
    groups = [[{"q": "q0"}], [{"q": "q1"}], [{"q": "q2"}]]
    aligned, dropped = align_question_groups(
        groups,
        writer_n=4,
        rollout_n=2,
        world_size=4,
        include_shared_baseline=False,
        seed=9,
    )
    assert aligned == groups
    assert dropped == 0


def test_solver_metrics_by_qtype_does_not_let_a_dominant_qtype_hide_a_collapsed_one():
    # 4 single_hop rows (all nonzero-advantage, reward 1.0) drown out a global
    # mean even though the 1 multi_hop row is fully collapsed (zero advantage).
    qtypes = ["single_hop", "single_hop", "single_hop", "single_hop", "multi_hop"]
    nonzero_advantage = [True, True, True, True, False]
    reward_sums = [1.0, 1.0, 1.0, 1.0, 0.5]
    metrics = solver_metrics_by_qtype(qtypes, nonzero_advantage, reward_sums)
    assert metrics["solver_nonzero_advantage_frac_by_type_single_hop"] == 1.0
    assert metrics["solver_nonzero_advantage_frac_by_type_multi_hop"] == 0.0
    assert metrics["solver_reward_mean_by_type_single_hop"] == 1.0
    assert metrics["solver_reward_mean_by_type_multi_hop"] == 0.5


def test_solver_metrics_by_qtype_computes_per_bucket_mean_not_global_mean():
    qtypes = ["temporal", "temporal", "retention"]
    nonzero_advantage = [True, False, True]
    reward_sums = [0.2, 0.8, 1.0]
    metrics = solver_metrics_by_qtype(qtypes, nonzero_advantage, reward_sums)
    assert metrics["solver_nonzero_advantage_frac_by_type_temporal"] == pytest.approx(0.5)
    assert metrics["solver_reward_mean_by_type_temporal"] == pytest.approx(0.5)
    assert metrics["solver_nonzero_advantage_frac_by_type_retention"] == 1.0
    assert metrics["solver_reward_mean_by_type_retention"] == 1.0


def test_solver_metrics_by_qtype_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        solver_metrics_by_qtype(["single_hop", "multi_hop"], [True], [1.0, 0.0])
