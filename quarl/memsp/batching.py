"""Pure batching helpers for MemSP role construction."""

import random
import re
from math import gcd
from typing import Callable, Dict, List, Optional, Sequence

# 2026-09-01: question-text Jaccard (below) only catches a duplicate when the
# two paraphrases still share >=70% of their words -- it structurally misses
# a same-fact pair phrased in different words ("When did Andrew and Toby
# play board games?" vs "...have their board game night?", Jaccard 0.5,
# both survived into a real solver batch). Empirically checked against real
# generated candidates (16 files, ~2300 valid single_hop/temporal/retention
# questions): matching on (same evidence_ids, answer token-Jaccard >= this
# threshold) catches that pair and every other real near-duplicate found,
# while correctly keeping genuinely distinct questions that happen to share
# one evidence span (e.g. "who is the author" vs "what book is it", from the
# same span, different answers) as two separate, valid questions -- verified
# both directions on real data before adopting this, not just proposed.
# This is an exact match against a provenance field the system already
# tracks (evidence_ids) plus a lenient answer check, not a new hand-tuned
# heuristic threshold on free-text question wording.
ANSWER_DUPLICATE_JACCARD = 0.5

# 2026-09-03: temporal's raw evidence pool is the current session's turns,
# shown identically and in full on every independent sampling attempt (see
# stage4_evidence_pool in live_proposer.py) -- unlike retention/multi_hop,
# which each draw a different bundle per attempt. Real generated batches
# showed 5-6 temporal candidates per dialog routinely citing the SAME one
# turn (measured: 6 candidates, 1 distinct evidence-id set, in 3 of 4
# sampled dialogs -- program.md 2026-09-03 retention-vs-temporal entry).
# The blunt `evidence in seen_evidence` check below then rejected all but
# ~1 of those per dialog as "duplicates" purely for evidence overlap, even
# when they asked genuinely different, differently-answered questions
# (e.g. "what happened right after X" vs "how long before Y was X") --
# starving temporal to ~16% of the live batch against its configured 20%
# quota share while retention (which never collides) absorbed the rest.
# Real redundancy (same fact, reworded) is still caught unchanged by
# `_is_answer_evidence_duplicate` just below, which requires evidence
# match AND a similar answer -- this only removes the cruder, evidence-
# overlap-alone rejection for qtypes where evidence reuse is structurally
# expected and does not imply the question is redundant. Not extended to
# single_hop/retention/multi_hop: unlike temporal, evidence overlap there
# has not been shown to be structurally routine rather than a sign of an
# actually-redundant candidate.
EVIDENCE_REUSE_EXEMPT_QTYPES = frozenset({"temporal"})


def _answer_tokens(question: dict) -> set:
    return set(re.findall(r"\w+", str(question.get("a", "")).lower()))


def _is_answer_evidence_duplicate(
    question: dict, seen: List[tuple], threshold: float = ANSWER_DUPLICATE_JACCARD,
) -> bool:
    """True when some earlier-selected question shares this one's evidence
    AND a similar answer -- the same underlying fact, differently worded."""
    evidence = tuple(sorted(map(str, question.get("evidence_ids") or [])))
    if not evidence:
        return False
    tokens = _answer_tokens(question)
    if not tokens:
        return False
    return any(
        evidence == seen_evidence
        and len(tokens & seen_tokens) / max(1, len(tokens | seen_tokens)) >= threshold
        for seen_evidence, seen_tokens in seen
    )


def _is_pure_answer_content_duplicate(
    question: dict, seen_answer_tokens: List[set], threshold: float = ANSWER_DUPLICATE_JACCARD,
) -> bool:
    """True when some earlier-selected MULTI-HOP question in this SAME
    dialog's pool has near-identical answer content, with NO evidence-match
    precondition.

    2026-09-02: a live probe of the open-category multi-hop redesign
    (multihop_open_category.py) found `_is_answer_evidence_duplicate` misses
    a real, common case for multi-hop specifically: two DIFFERENT candidate
    sets (different current-turn anchors) in one conversation independently
    rediscover and compose a question about the same underlying facts, so
    their `evidence_ids` sets differ (each cites its own current-anchor
    turn) even though the content is redundant -- e.g. three separate
    candidate sets in one real LoCoMo conversation each composing "What are
    the four things Caroline has reported about the recent event
    attendance?" with the identical answer set, none of which the
    evidence-exact-match check could catch. Checked on 400 real generated
    MULTI-HOP candidates: same-dialog answer-token Jaccard >= 0.5 caught 103
    same-conversation pairs and only 1 cross-conversation pair reached that
    threshold at all (0.40, below this function's own floor) -- so this is
    safe WITHOUT an evidence or stream check, but only because every caller
    (`select_unique_questions`, `select_diverse_questions`) is already
    invoked on one dialog's own candidate pool
    (`memsp_ray_trainer.py`'s per-dialog `live_per_dialog.append(...)` call
    site) -- never apply this across dialogs.

    Deliberately restricted to multi_hop: that 400-candidate validation was
    entirely multi-hop, whose answers are semicolon-joined multi-value
    strings with real lexical mass. single_hop/temporal/retention answers
    are often one short span -- a name, a date, "yes" -- where two
    genuinely UNRELATED questions ("Where is Alice from?" / "Where did
    Maria move?", both answered "Paris") can trivially share full token
    overlap with nothing distinguishing them semantically. Extending this
    check to those qtypes was never validated and risks exactly that: a
    real false-positive collision, not the redundancy this was built to
    catch. `_is_answer_evidence_duplicate` (which still requires an exact
    evidence match) remains active for every qtype, unchanged.
    """
    if str(question.get("qtype", "")) != "multi_hop":
        return False
    tokens = _answer_tokens(question)
    if not tokens:
        return False
    return any(
        len(tokens & seen_tokens) / max(1, len(tokens | seen_tokens)) >= threshold
        for seen_tokens in seen_answer_tokens
    )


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
    D's historical novelty check, keeping the first candidate seen, PLUS the
    answer+evidence duplicate check above (catches a same-fact paraphrase the
    question-text check alone misses -- see that check's own docstring) AND
    the pure answer-content duplicate check (catches the same underlying
    facts recomposed from a *different* evidence anchor within this dialog --
    see `_is_pure_answer_content_duplicate`'s own docstring). This changes
    only which questions occupy the limited solver slots -- never a
    candidate's ``valid`` flag, and therefore never proposer credit or update
    order.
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
    seen_answer_evidence: List[tuple] = []
    seen_answer_tokens: List[set] = []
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
        if _is_answer_evidence_duplicate(question, seen_answer_evidence):
            continue
        if _is_pure_answer_content_duplicate(question, seen_answer_tokens):
            continue
        seen_exact.add(key)
        seen_tokens.append(tokens)
        seen_answer_evidence.append((
            tuple(sorted(map(str, question.get("evidence_ids") or []))),
            _answer_tokens(question),
        ))
        seen_answer_tokens.append(_answer_tokens(question))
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
    Question-level exact/Jaccard dedup remains global in both passes, plus the
    answer+evidence duplicate check (see its own docstring) -- catches a
    same-fact paraphrase the text-Jaccard check alone misses, while still
    correctly keeping two genuinely distinct questions that happen to share
    one evidence span (different answers) as separate.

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
    seen_answer_evidence: List[tuple] = []
    seen_answer_tokens: List[set] = []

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
        if _is_answer_evidence_duplicate(question, seen_answer_evidence):
            return False
        if _is_pure_answer_content_duplicate(question, seen_answer_tokens):
            return False
        evidence = evidence_key(question)
        qtype_exempt = str(question.get("qtype", "")) in EVIDENCE_REUSE_EXEMPT_QTYPES
        if evidence and evidence in seen_evidence and not (
            allow_evidence_reuse or qtype_exempt
        ):
            return False
        selected_indices.add(index)
        seen_exact.add(key)
        seen_tokens.append(tokens)
        seen_answer_evidence.append((evidence, _answer_tokens(question)))
        seen_answer_tokens.append(_answer_tokens(question))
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
