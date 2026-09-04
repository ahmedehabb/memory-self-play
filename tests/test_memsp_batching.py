import sys
from collections import Counter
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


def test_temporal_evidence_reuse_exempt_from_first_pass_rejection():
    """2026-09-03: temporal's evidence pool is the current session shown
    identically on every sampling attempt, so real batches routinely had
    5-6 temporal candidates citing the same one turn while asking
    genuinely different, differently-answered questions -- the blunt
    evidence-overlap rejection below discarded all but ~1 per dialog,
    starving temporal to ~16% of the live batch against its configured
    20% quota share (program.md 2026-09-03 retention-vs-temporal entry).
    Genuinely distinct temporal questions sharing one evidence turn must
    all survive the first pass now; a same-evidence+same-answer duplicate
    and a near-identical paraphrase must still be rejected -- this is not
    a blanket removal of dedup, only of the qtype-blind evidence check.
    """
    questions = [
        {"q": "What did they do right after the trip?", "a": "went to the beach",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "How long before the trip did they plan it?", "a": "two weeks",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "Did the trip happen before or after the festival?", "a": "after",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "What activity followed the trip?", "a": "went to the beach",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},  # same evidence+answer -> reject
        {"q": "What did they do right after the trip started?", "a": "went to the beach area",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},  # near-identical text -> reject
    ]
    selected = select_diverse_questions(
        questions, limit=16, qtype_order=["single_hop", "multi_hop", "temporal", "retention"],
    )
    assert [q["q"] for q in selected] == [
        "What did they do right after the trip?",
        "How long before the trip did they plan it?",
        "Did the trip happen before or after the festival?",
    ]


def test_single_hop_evidence_reuse_still_rejected_in_first_pass():
    """The temporal exemption must not leak to other qtypes: single_hop
    candidates sharing one evidence span still lose the first pass."""
    questions = [
        {"q": "What color was the car?", "a": "red",
         "qtype": "single_hop", "evidence_ids": ["s1:1"]},
        {"q": "What make was the car?", "a": "toyota",
         "qtype": "single_hop", "evidence_ids": ["s1:1"]},
    ]
    selected = select_diverse_questions(
        questions, limit=1, qtype_order=["single_hop", "multi_hop", "temporal", "retention"],
    )
    assert len(selected) == 1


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


def test_writer_dense_retriever_similarity_floor_drops_weak_matches():
    """A weak-similarity dense match must be dropped, not force-returned --
    matching BM25's "no lexical overlap -> not eligible" property instead of
    dense's always-a-top-k-exists default. See WriterMemoryDenseRetriever's
    DEFAULT_MIN_SCORE docstring for the calibration behind 0.42."""
    from quarl.memsp.stage2_prompts import WriterMemoryDenseRetriever
    import quarl.memsp.stage2_prompts as stage2_prompts

    retriever = WriterMemoryDenseRetriever.__new__(WriterMemoryDenseRetriever)
    retriever.min_score = 0.42
    retriever.QUERY_PREFIX = ""
    retriever._lock = __import__("threading").Lock()
    # dot(query, strong match)=1.0 (above floor), dot(query, weak match)=0.30 (below floor)
    fixed_vectors = {
        "query": [1.0, 0.0],
        "strong match": [1.0, 0.0],
        "weak match": [0.3, 0.9539392],
    }
    retriever._encode_cached = lambda texts: [fixed_vectors[t] for t in texts]

    entries = [{"id": "m1", "fact": "weak match"}, {"id": "m2", "fact": "strong match"}]
    orig_solver_view = stage2_prompts.solver_view
    stage2_prompts.solver_view = lambda e: e["fact"]
    try:
        ranked = retriever.rank(entries, "query")
    finally:
        stage2_prompts.solver_view = orig_solver_view
    assert [entries[i]["id"] for i in ranked] == ["m2"]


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


def test_unique_question_selection_catches_same_evidence_paraphrase_jaccard_misses():
    """Real pair from round-6 generated data: text Jaccard is only 0.5 (below
    the 0.7 default), so the plain text check alone would let both through --
    same evidence span, same answer, genuinely the same fact reworded."""
    questions = [
        {"q": "When did Andrew and Toby play board games?", "a": "10 October 2023",
         "evidence_ids": ["s23:1"], "_prop_k": 0},
        {"q": "When did Andrew and Toby have their board game night?", "a": "10 October 2023",
         "evidence_ids": ["s23:1"], "_prop_k": 1},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0]


def test_unique_question_selection_keeps_distinct_questions_sharing_one_evidence_span():
    """Real pair from round-6 generated data: same evidence span, but genuinely
    different questions with different answers (who wrote it vs what it's
    called) -- must NOT be merged just because they cite the same span."""
    questions = [
        {"q": "What is the author of the fantasy book Tim is reading?",
         "a": "Patrick Rothfuss", "evidence_ids": ["s5:15"], "_prop_k": 0},
        {"q": "What fantasy book is Tim currently reading?",
         "a": "The Name of the Wind", "evidence_ids": ["s5:15"], "_prop_k": 1},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 1]


def test_diverse_question_selection_also_catches_answer_evidence_duplicates():
    questions = [
        {"q": "When did Andrew and Toby play board games?", "a": "10 October 2023",
         "qtype": "temporal", "evidence_ids": ["s23:1"]},
        {"q": "When did Andrew and Toby have their board game night?", "a": "10 October 2023",
         "qtype": "temporal", "evidence_ids": ["s23:1"]},
    ]
    selected = select_diverse_questions(questions, limit=8, qtype_order=["temporal"])
    assert len(selected) == 1


def test_unique_question_selection_catches_cross_anchor_multihop_duplicate():
    """Real triple from a 2026-09-02 open-category multi-hop probe (400 real
    LoCoMo candidate sets): three DIFFERENT candidate sets in one
    conversation -- different current-turn anchors, so different
    evidence_ids -- each independently composed the identical question with
    the identical answer set. `_is_answer_evidence_duplicate` cannot catch
    this (evidence never matches); this is exactly the gap
    `_is_pure_answer_content_duplicate` closes."""
    questions = [
        {"q": "What are the four things Caroline has reported about the recent event attendance?",
         "a": "Last week I went to an LGBTQ+ pride parade; I went to a LGBTQ support group "
              "yesterday; I'm going to a transgender conference this month; I went to an "
              "LGBTQ conference two days ago",
         "qtype": "multi_hop",
         "evidence_ids": ["s1:3", "s2:5", "s3:1", "s4:2", "s7:9"], "_prop_k": 0},
        {"q": "What are the four things Caroline reported about the recent event attendance?",
         "a": "Last week I went to an LGBTQ+ pride parade; I went to a LGBTQ support group "
              "yesterday; I'm going to a transgender conference this month; I went to an "
              "LGBTQ conference two days ago",
         "qtype": "multi_hop",
         "evidence_ids": ["s1:3", "s2:5", "s3:1", "s4:2", "s9:4"], "_prop_k": 1},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0]


def test_unique_question_selection_answer_only_dedup_is_scoped_to_multihop():
    """The pure-answer-content check must never fire for single_hop/temporal/
    retention: their answers are often one short span (a name, a date,
    "yes") where two genuinely UNRELATED questions can share full token
    overlap with nothing distinguishing them semantically -- e.g. two
    different people who both happen to live in Paris. It was only
    validated against multi-hop's own semicolon-joined multi-value answers
    (see _is_pure_answer_content_duplicate's docstring)."""
    questions = [
        {"q": "Where is Alice originally from?", "a": "Paris", "qtype": "single_hop",
         "evidence_ids": ["s1:1"], "_prop_k": 0},
        {"q": "Where did Maria go on her honeymoon?", "a": "Paris", "qtype": "single_hop",
         "evidence_ids": ["s9:4"], "_prop_k": 1},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 1]


def test_unique_question_selection_keeps_distinct_cross_anchor_multihop_questions():
    """Real pair from the same probe run: different current-turn anchors,
    genuinely different underlying facts (career goal vs favorite song) --
    must not be merged just because both are Caroline multi-hop aggregations
    with no evidence overlap at all."""
    questions = [
        {"q": "What are the two things Caroline has reported about her favorite song?",
         "a": '"Becoming Nicole" by Amy Ellis Nutt; "Brave" by Sara Bareilles',
         "qtype": "multi_hop",
         "evidence_ids": ["s2:4", "s6:1"], "_prop_k": 0},
        {"q": "What are the three things Caroline has reported about her career goal?",
         "a": "counseling or working in mental health; working with trans people, helping "
              "them accept themselves and supporting their mental health; counseling and "
              "mental health career options",
         "qtype": "multi_hop",
         "evidence_ids": ["s3:2", "s5:7", "s8:1"], "_prop_k": 1},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 1]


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


def test_question_alignment_pads_by_duplication_and_never_drops_a_real_question():
    groups = [
        [{"q": "q0"}, {"q": "q1"}, {"q": "q2"}],
        [{"q": "q3"}, {"q": "q4"}],
    ]
    aligned, padded = align_question_groups(
        groups,
        writer_n=4,
        rollout_n=3,
        world_size=8,
        seed=9,
    )
    retained = [question["q"] for group in aligned for question in group]
    counts = Counter(retained)
    assert padded == 1
    assert len(retained) == 6
    # Every original question survives; exactly one is duplicated to pad.
    assert set(counts) == {f"q{index}" for index in range(5)}
    assert sorted(counts.values()) == [1, 1, 1, 1, 2]
    assert (len(retained) * 4 * 3) % 8 == 0  # post-write trajectories split evenly


def test_question_alignment_is_noop_when_batches_already_split_evenly():
    groups = [[{"q": "q0"}], [{"q": "q1"}], [{"q": "q2"}]]
    aligned, padded = align_question_groups(
        groups,
        writer_n=4,
        rollout_n=2,
        world_size=4,
        seed=9,
    )
    assert aligned == groups
    assert padded == 0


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
