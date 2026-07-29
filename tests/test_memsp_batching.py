import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.memsp.batching import (
    align_question_groups,
    select_unique_questions,
    shuffle_solver_prompt_rows,
)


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
