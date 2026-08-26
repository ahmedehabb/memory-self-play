"""Pure batching helpers for MemSP role construction."""

import random
import re
from math import gcd, lcm
from typing import Dict, List, Sequence


def select_unique_questions(
    questions: List[dict], limit: int, similarity_threshold: float = 0.7
) -> List[dict]:
    """Fill the solver slots with distinct questions, without semantic rewriting.

    Same-batch proposer siblings may remain valid for proposer credit, but they
    must not create repeated solver prompt groups. Gate D deliberately declines
    to reject same-batch paraphrases -- doing so would make validity depend on
    rollout order and corrupt GRPO credit -- and states that same-batch
    redundancy is instead "handled by live-slot selection", i.e. here.

    2026-08-02: it was not being handled. This function only ever compared
    whitespace-normalized *exact* strings, so paraphrases sailed through: in
    ``w2_qprop32``, 86.6% of dialog-steps put at least one near-duplicate pair
    into the solver batch, e.g. four accepted variants of "When did Maria donate
    her old car to the homeless shelter?" (pairwise Jaccard 0.60-1.00). Repeated
    prompt groups make the curriculum easier than it looks and drive solver GRPO
    groups toward all-correct ties, which is the measured shape of the solver's
    decaying nonzero-advantage fraction.

    Selection now uses the same token-Jaccard rule and default threshold as gate
    D's historical novelty check, keeping the first candidate seen. This changes
    only which questions occupy the limited solver slots -- never a candidate's
    ``valid`` flag, and therefore never proposer credit or update order.
    """
    if limit < 0:
        raise ValueError("question limit must be nonnegative")
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be in (0, 1]")
    if limit == 0:
        return []
    selected: List[dict] = []
    seen_tokens: List[set] = []
    seen_exact = set()
    for question in questions:
        key = " ".join(str(question.get("q", "")).split())
        if not key or key in seen_exact:
            continue
        tokens = set(re.findall(r"\w+", key.lower()))
        if any(
            len(tokens & prev) / max(1, len(tokens | prev)) >= similarity_threshold
            for prev in seen_tokens
        ):
            continue
        seen_exact.add(key)
        seen_tokens.append(tokens)
        selected.append(question)
        if len(selected) >= limit:
            break
    return selected


def select_diverse_questions(
    questions: List[dict], limit: int, qtype_order: Sequence[str],
    similarity_threshold: float = 0.7,
) -> List[dict]:
    """Select post-gate solver probes round-robin by type and evidence.

    Pre-gate balanced sampling does not imply a balanced accepted curriculum:
    type-specific parse/gate rates previously left a dialog with 4--7 usable
    questions, often concentrated on one type or one evidence span. This
    selector operates *after* all gates. Its first pass takes at most one copy
    of an exact evidence set while cycling over qtypes; a second pass may reuse
    evidence only when doing so is necessary to fill otherwise-empty slots.
    Question-level exact/Jaccard dedup remains global in both passes.

    More candidates are still needed to refill rejected slots; this function
    controls which survivors occupy them rather than pretending selection can
    manufacture candidates that failed upstream.
    """
    if limit < 0:
        raise ValueError("question limit must be nonnegative")
    if not 0.0 < similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be in (0, 1]")
    if limit == 0:
        return []

    ordered_types = list(dict.fromkeys(qtype_order))
    for qtype in (str(q.get("qtype", "")) for q in questions):
        if qtype not in ordered_types:
            ordered_types.append(qtype)
    by_type = {
        qtype: [(index, question) for index, question in enumerate(questions)
                if str(question.get("qtype", "")) == qtype]
        for qtype in ordered_types
    }
    selected: List[dict] = []
    selected_indices = set()
    seen_exact, seen_tokens, seen_evidence = set(), [], set()

    def evidence_key(question: dict) -> tuple:
        return tuple(sorted(map(str, question.get("evidence_ids") or [])))

    def maybe_take(index: int, question: dict, *, allow_evidence_reuse: bool) -> bool:
        key = " ".join(str(question.get("q", "")).split())
        if not key or key in seen_exact:
            return False
        tokens = set(re.findall(r"\w+", key.lower()))
        if any(
            len(tokens & previous) / max(1, len(tokens | previous))
            >= similarity_threshold
            for previous in seen_tokens
        ):
            return False
        evidence = evidence_key(question)
        if evidence and evidence in seen_evidence and not allow_evidence_reuse:
            return False
        selected_indices.add(index)
        seen_exact.add(key)
        seen_tokens.append(tokens)
        if evidence:
            seen_evidence.add(evidence)
        selected.append(question)
        return True

    for allow_evidence_reuse in (False, True):
        while len(selected) < limit:
            made_progress = False
            for qtype in ordered_types:
                for index, question in by_type[qtype]:
                    if index in selected_indices:
                        continue
                    if maybe_take(
                        index, question,
                        allow_evidence_reuse=allow_evidence_reuse,
                    ):
                        made_progress = True
                        break
                if len(selected) >= limit:
                    break
            if not made_progress:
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


def solver_metrics_by_qtype(
    qtypes: Sequence[str],
    nonzero_advantage: Sequence[bool],
    reward_sums: Sequence[float],
) -> Dict[str, float]:
    """Per-qtype breakdown of solver's nonzero-advantage rate and mean reward.

    A global ``solver_nonzero_advantage_frac`` can look healthy while a
    small-share qtype (e.g. multi_hop, ~1-2% of the solver batch in this
    project) is fully collapsed -- the global mean is dominated by whichever
    qtype has the most samples. This exists so that dominance can't hide a
    qtype-specific collapse; see program.md's curriculum-mismatch finding.
    """
    if not (len(qtypes) == len(nonzero_advantage) == len(reward_sums)):
        raise ValueError("qtypes, nonzero_advantage, and reward_sums must be the same length")
    buckets: Dict[str, List[int]] = {}
    for index, qtype in enumerate(qtypes):
        buckets.setdefault(str(qtype), []).append(index)
    metrics: Dict[str, float] = {}
    for qtype, indices in buckets.items():
        metrics[f"solver_nonzero_advantage_frac_by_type_{qtype}"] = sum(
            1 for i in indices if nonzero_advantage[i]
        ) / len(indices)
        metrics[f"solver_reward_mean_by_type_{qtype}"] = sum(
            reward_sums[i] for i in indices
        ) / len(indices)
    return metrics


def resolve_role_optimizer_steps(
    role_optimizer_steps_by_role: Dict[str, int] | None,
    role_optimizer_steps: int,
    role: str,
) -> int:
    """Per-role optimizer-step count, falling back to the uniform default.

    Lets a role (e.g. solver, per Skill-Self-Play arXiv 2607.22529's ~3x
    solver:proposer ratio) take more optimizer steps per PPO epoch than the
    others without changing behavior for any config that doesn't set an
    override -- an absent or role-missing dict is indistinguishable from the
    old single-value behavior.
    """
    if role_optimizer_steps_by_role and role in role_optimizer_steps_by_role:
        return int(role_optimizer_steps_by_role[role])
    return int(role_optimizer_steps)


def last_active_role(
    update_order: Sequence[str], role_batches: Dict[str, object | None]
) -> str | None:
    """Return the final role that will actually update in one outer iteration.

    The shared actor's learning-rate scheduler must advance once per complete
    self-play iteration, after every non-empty role batch has trained.  Advancing
    inside every role-level ``update_actor`` call gives roles in the same
    iteration different learning rates and turns a five-step warmup into fewer
    than two three-role iterations.
    """

    active = [role for role in update_order if role_batches.get(role) is not None]
    return active[-1] if active else None
