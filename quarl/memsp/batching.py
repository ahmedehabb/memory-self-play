"""Pure batching helpers for MemSP role construction."""

import random
from math import gcd, lcm
from typing import List


def select_unique_questions(questions: List[dict], limit: int) -> List[dict]:
    """Keep the first candidate for each exact question, without semantic rewriting.

    Same-batch proposer siblings may remain valid for proposer credit, but they
    must not create repeated solver prompt groups. Whitespace normalization is
    used only to identify exact render variants; question text is not modified.
    """
    if limit < 0:
        raise ValueError("question limit must be nonnegative")
    if limit == 0:
        return []
    selected: List[dict] = []
    seen = set()
    for question in questions:
        key = " ".join(str(question.get("q", "")).split())
        if not key or key in seen:
            continue
        seen.add(key)
        selected.append(question)
        if len(selected) >= limit:
            break
    return selected


def shuffle_solver_prompt_rows(rows: List[dict], seed: int) -> List[dict]:
    """Return a deterministic global shuffle of complete solver prompt rows.

    Each row is the base prompt for one ``(memory, question)`` GRPO group. The
    caller repeats rows by ``rollout.n`` only after this shuffle.
    """
    shuffled = [
        {**row, "extra_info": dict(row["extra_info"])}
        for row in rows
    ]
    random.Random(seed).shuffle(shuffled)
    for index, row in enumerate(shuffled):
        row["extra_info"]["index"] = index
    return shuffled


def align_question_groups(
    question_groups: List[List[dict]],
    *,
    writer_n: int,
    rollout_n: int,
    world_size: int,
    include_shared_baseline: bool,
    seed: int,
) -> tuple[List[List[dict]], int]:
    """Randomly remove the minimal complete question units needed for dispatch.

    A selected question creates ``writer_n * rollout_n`` post-write
    trajectories. Delta-F1 additionally creates ``rollout_n`` trajectories for
    the one shared pre-write memory. Both generated batches must split evenly
    over ``world_size``. No prompt or rollout is duplicated; when alignment is
    necessary, the same question is removed before both post and baseline
    assembly so causal reward pairs remain symmetric.
    """
    if writer_n <= 0 or rollout_n <= 0 or world_size <= 0:
        raise ValueError("writer_n, rollout_n, and world_size must be positive")

    post_multiple = world_size // gcd(world_size, writer_n * rollout_n)
    baseline_multiple = (
        world_size // gcd(world_size, rollout_n)
        if include_shared_baseline else 1
    )
    required_multiple = lcm(post_multiple, baseline_multiple)
    total = sum(len(group) for group in question_groups)
    remove_count = total % required_multiple
    if remove_count == 0:
        return [list(group) for group in question_groups], 0

    locations = [
        (group_index, question_index)
        for group_index, group in enumerate(question_groups)
        for question_index in range(len(group))
    ]
    random.Random(seed).shuffle(locations)
    removed = set(locations[:remove_count])
    aligned = [
        [
            question for question_index, question in enumerate(group)
            if (group_index, question_index) not in removed
        ]
        for group_index, group in enumerate(question_groups)
    ]
    return aligned, remove_count
