import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from quarl.memsp.batching import (
    align_question_groups,
    cluster_duplicate_pairs,
    last_active_role,
    select_diverse_questions,
    select_unique_questions,
    shuffle_solver_prompt_rows,
    solver_metrics_by_qtype,
)
from quarl.memsp.stage2_prompts import retrieve_entries_multiquery


def test_cluster_duplicate_pairs_merges_transitive_chains_order_independently():
    # i-j and j-k flagged separately must still merge into one 3-way cluster
    # (the real case: three paraphrases of the same fact, each pair judged
    # SAME independently, not necessarily every pair explicitly checked).
    forward = cluster_duplicate_pairs([(0, 1), (1, 2), (5, 6)])
    backward = cluster_duplicate_pairs([(5, 6), (1, 2), (0, 1)])
    assert sorted(forward) == sorted(backward) == [[0, 1, 2], [5, 6]]


def test_cluster_duplicate_pairs_empty_input_returns_no_clusters():
    assert cluster_duplicate_pairs([]) == []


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
    all survive the first pass; the evidence-reuse exemption is unrelated
    to text dedup (see 2026-09-08: fuzzy dedup itself is gone, only exact
    text identity is checked now), so a same-evidence-but-differently-
    worded pair also survives -- there is no longer a "too similar" gate
    on any of these, by design.
    """
    questions = [
        {"q": "What did they do right after the trip?", "a": "went to the beach",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "How long before the trip did they plan it?", "a": "two weeks",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "Did the trip happen before or after the festival?", "a": "after",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "What activity followed the trip?", "a": "went to the beach",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
        {"q": "What did they do right after the trip started?", "a": "went to the beach area",
         "qtype": "temporal", "evidence_ids": ["s1:5"]},
    ]
    selected = select_diverse_questions(
        questions, limit=16, qtype_order=["single_hop", "multi_hop", "temporal", "retention"],
    )
    assert [q["q"] for q in selected] == [q["q"] for q in questions]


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
    retriever._encode_cached = lambda texts: [[fixed_vectors[t]] for t in texts]

    entries = [{"id": "m1", "fact": "weak match"}, {"id": "m2", "fact": "strong match"}]
    orig_solver_view = stage2_prompts.solver_view
    stage2_prompts.solver_view = lambda e: e["fact"]
    try:
        ranked = retriever.rank(entries, "query")
    finally:
        stage2_prompts.solver_view = orig_solver_view
    assert [entries[i]["id"] for i in ranked] == ["m2"]


def test_writer_dense_retriever_uses_best_chunk_for_long_entries():
    """A relevant passage must not be diluted by an unrelated passage.

    The former implementation averaged every chunk of an entry into one
    vector.  Besides mixing unrelated regions, that average was not
    normalized, so a perfectly matching passage could fall below the fixed
    similarity floor solely because the entry was long.
    """
    from quarl.memsp.stage2_prompts import WriterMemoryDenseRetriever
    import quarl.memsp.stage2_prompts as stage2_prompts

    retriever = WriterMemoryDenseRetriever.__new__(WriterMemoryDenseRetriever)
    retriever.min_score = 0.42
    retriever.QUERY_PREFIX = ""
    retriever._lock = __import__("threading").Lock()
    fixed_chunks = {
        "query": [[1.0, 0.0]],
        # Averaging these chunks produces [0, 0] and loses the exact match.
        "long local match": [[1.0, 0.0], [-1.0, 0.0]],
        "unrelated": [[0.0, 1.0]],
    }
    retriever._encode_cached = lambda texts: [fixed_chunks[t] for t in texts]

    entries = [
        {"id": "m1", "fact": "long local match"},
        {"id": "m2", "fact": "unrelated"},
    ]
    orig_solver_view = stage2_prompts.solver_view
    stage2_prompts.solver_view = lambda e: e["fact"]
    try:
        ranked = retriever.rank(entries, "query")
    finally:
        stage2_prompts.solver_view = orig_solver_view
    assert [entries[i]["id"] for i in ranked] == ["m1"]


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


def test_unique_question_selection_no_longer_drops_paraphrases():
    """2026-09-08: the fuzzy (Jaccard/answer-content) dedup that used to fire
    here is removed entirely -- see batching.py's module comment. It had a
    measured false-positive rate on real memory-bank data (subject-blind:
    same predicate, different person, flagged as duplicate) and there is no
    accuracy threshold that makes a heuristic like that trustworthy enough
    to permanently deny a valid, gate-passed candidate a solver slot. A
    same-question paraphrase reaching the solver batch is redundant signal,
    never a wrong one (see align_question_groups's docstring: an
    independent duplicate GRPO group on the same content is exactly as safe
    as one group with more rollouts). Only whitespace-normalized exact
    identity is still deduplicated.
    """
    questions = [
        {"q": "When did Maria donate her old car to the homeless shelter?", "_prop_k": 0},
        {"q": "On what date did Maria donate her old car to the homeless shelter?", "_prop_k": 1},
        {"q": "When did Maria donate her old car to a homeless shelter?", "_prop_k": 2},
        {"q": "What is Maria's job?", "_prop_k": 3},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 1, 2, 3]


def test_unique_question_selection_still_drops_exact_text_duplicates():
    questions = [
        {"q": "Where does Alice live?", "_prop_k": 0},
        {"q": "Where   does Alice live?", "_prop_k": 1},  # whitespace-normalizes to the same key
        {"q": "What is Alice's job?", "_prop_k": 2},
        {"q": "Which dog breed did Bob adopt?", "_prop_k": 3},
    ]
    selected = select_unique_questions(questions, limit=8)
    assert [q["_prop_k"] for q in selected] == [0, 2, 3]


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


def test_unique_question_selection_keeps_distinct_cross_anchor_multihop_questions():
    """Real pair from a 2026-09-02 open-category multi-hop probe: different
    current-turn anchors, genuinely different underlying facts (career goal
    vs favorite song) -- must not be merged just because both are Caroline
    multi-hop aggregations with no evidence overlap at all."""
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
