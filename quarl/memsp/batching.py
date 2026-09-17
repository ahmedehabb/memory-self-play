"""Pure batching helpers for MemSP role construction."""

import random
from math import gcd
from typing import Callable, Dict, List, Optional, Sequence, Tuple


def cluster_duplicate_pairs(flagged_pairs: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """Union-find over SAME-flagged (i, j) index pairs -> disjoint clusters.

    Pure and order-independent: the same set of pairs always yields the same
    clusters regardless of what order they're supplied in, which is exactly
    the property the same-step semantic dedup block in memsp_ray_trainer.py
    needs (the full pairwise duplicate graph is computed before any
    exclusion decision, so results cannot depend on rollout/processing
    order). Each returned cluster is sorted ascending; only indices that
    appear in at least one flagged pair are returned (singletons are not
    represented since a lone index has nothing to be deduplicated against).
    """
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent.setdefault(parent[x], parent[x])
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i, j in flagged_pairs:
        union(i, j)
    clusters: Dict[int, List[int]] = {}
    for i, j in flagged_pairs:
        clusters.setdefault(find(i), []).extend([i, j])
    return [sorted(set(members)) for members in clusters.values()]

# 2026-09-08: was ANSWER_DUPLICATE_JACCARD-gated exact-evidence and
# pure-answer-content duplicate rejection, plus a question-text Jaccard
# check in both selectors below. Removed entirely: none of these are
# accuracy metrics with a knowable false-positive rate of zero, and this
# project already established the standing alternative for exactly this
# situation -- see align_question_groups's docstring below, where dropping
# real gate-passed questions to satisfy a shape constraint was replaced by
# duplicating them instead, because "two independent groups testing the
# same pair are exactly as safe as one group with twice the rollout_n. No
# masking/exclusion machinery needed." A same-question duplicate reaching
# the solver batch is a wasted rollout on redundant signal, never a wrong
# or corrupted one -- unlike the removed memory near-duplicate ADD gate,
# which could silently and permanently drop a real, distinct fact (see
# memory_server.py's history). Only whitespace-normalized exact-string
# identity is still deduplicated below: that has no false-positive rate to
# be wrong about.
EVIDENCE_REUSE_EXEMPT_QTYPES = frozenset({"temporal"})


def select_unique_questions(questions: List[dict], limit: int) -> List[dict]:
    """Fill the solver slots with distinct questions, without semantic rewriting.

    Same-batch proposer siblings may remain valid for proposer credit, but they
    must not create repeated solver prompt groups. Gate D deliberately declines
    to reject same-batch paraphrases -- doing so would make validity depend on
    rollout order and corrupt GRPO credit -- and states that same-batch
    redundancy is instead "handled by live-slot selection", i.e. here.

    Only whitespace-normalized exact-string identity is deduplicated -- see
    the module-level 2026-09-08 comment above for why the earlier fuzzy
    (Jaccard/answer-content) rejection was removed rather than tuned.
    """
    if limit < 0:
        raise ValueError("question limit must be nonnegative")
    if limit == 0:
        return []
    selected: List[dict] = []
    seen_exact = set()
    for question in questions:
        key = " ".join(str(question.get("q", "")).split())
        if not key or key in seen_exact:
            continue
        seen_exact.add(key)
        selected.append(question)
        if len(selected) >= limit:
            break
    return selected


def select_diverse_questions(
    questions: List[dict], limit: int, qtype_order: Sequence[str],
) -> List[dict]:
    """Select post-gate solver probes round-robin by type and evidence.

    Pre-gate balanced sampling does not imply a balanced accepted curriculum:
    type-specific parse/gate rates previously left a dialog with 4--7 usable
    questions, often concentrated on one type or one evidence span. This
    selector operates *after* all gates. Its first pass takes at most one copy
    of an exact evidence set while cycling over qtypes; a second pass may reuse
    evidence only when doing so is necessary to fill otherwise-empty slots.
    Only whitespace-normalized exact-string identity is deduplicated -- see
    the module-level 2026-09-08 comment for why the earlier fuzzy
    (Jaccard/answer-content) rejection was removed rather than tuned; it
    still correctly keeps two genuinely distinct questions that happen to
    share one evidence span (different answers) as separate, since exact
    identity can never conflate them.

    More candidates are still needed to refill rejected slots; this function
    controls which survivors occupy them rather than pretending selection can
    manufacture candidates that failed upstream.
    """
    if limit < 0:
        raise ValueError("question limit must be nonnegative")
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
    seen_exact, seen_evidence = set(), set()

    def evidence_key(question: dict) -> tuple:
        return tuple(sorted(map(str, question.get("evidence_ids") or [])))

    def maybe_take(index: int, question: dict, *, allow_evidence_reuse: bool) -> bool:
        key = " ".join(str(question.get("q", "")).split())
        if not key or key in seen_exact:
            return False
        evidence = evidence_key(question)
        qtype_exempt = str(question.get("qtype", "")) in EVIDENCE_REUSE_EXEMPT_QTYPES
        if evidence and evidence in seen_evidence and not (
            allow_evidence_reuse or qtype_exempt
        ):
            return False
        selected_indices.add(index)
        seen_exact.add(key)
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
    seed: int,
) -> tuple[List[List[dict]], int]:
    """Pad, never drop, to the minimal complete question units dispatch needs.

    A selected question creates ``writer_n * rollout_n`` post-write
    trajectories, which must split evenly over ``world_size``. 2026-09-04:
    was random removal of real, already-gate-passed questions to hit that
    multiple -- pure lost signal for a shape constraint that has nothing to
    do with question quality (user objection: "why do we even set a
    constraint on it, I don't want it"). Now pads up to the next multiple by
    duplicating existing (memory, question) units instead: a duplicate
    creates its own independent GRPO group over the SAME content, which is
    valid, unbiased extra signal on a question already judged worth
    testing -- not double-counted advantage, since GRPO's group-relative
    normalization is computed per-uid, and two independent groups testing
    the same pair are exactly as safe as one group with twice the
    rollout_n. No masking/exclusion machinery needed. Same bounded cost as
    the old removal (at most ``required_multiple - 1`` extra units), just
    spent generating real signal instead of discarding it.
    """
    if writer_n <= 0 or rollout_n <= 0 or world_size <= 0:
        raise ValueError("writer_n, rollout_n, and world_size must be positive")

    required_multiple = world_size // gcd(world_size, writer_n * rollout_n)
    total = sum(len(group) for group in question_groups)
    pad_count = (-total) % required_multiple
    if pad_count == 0:
        return [list(group) for group in question_groups], 0

    # total > 0 here (pad_count == 0 already returned for total == 0), so
    # locations is always nonempty -- there is always something to duplicate.
    locations = [
        (group_index, question_index)
        for group_index, group in enumerate(question_groups)
        for question_index in range(len(group))
    ]
    rng = random.Random(seed)
    padded = [list(group) for group in question_groups]
    for _ in range(pad_count):
        group_index, question_index = rng.choice(locations)
        padded[group_index].append(dict(padded[group_index][question_index]))
    return padded, pad_count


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
