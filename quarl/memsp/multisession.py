"""Temporal contracts for end-of-episode memory self-play.

The writer still consumes exactly one real session per action.  A training
episode chains those actions and grades a question only against the final
memory.  Questions are generated from the complete raw episode, so their
answers are already correct at the terminal horizon; no stale, cross-step
question replay is needed.

This module is deliberately model-free.  It owns the invariants that are easy
to get subtly wrong in the trainer: evidence-to-session attribution, causal
writer masks, and terminal-return placement across a writer trajectory.
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Iterable, Mapping, Sequence

import numpy as np

from quarl.memsp.writer_critic import credit_group_key, question_affected_by_write


def exam_session_indices(
    n_sessions: int, *, intermediate_exams: int, seed: int
) -> list[int]:
    """Choose in-episode evaluation checkpoints and include the terminal one.

    At checkpoint ``t`` the proposer sees raw history only through ``t`` and
    the solver is evaluated against exactly ``M_t``.  A checkpoint question
    can cite older evidence, but the question itself is never replayed across
    a future state where its meaning or answer may have changed.  Session zero
    is not an intermediate checkpoint because that would recreate the retired
    one-session objective. Sampling is without replacement and deterministic.

    2026-10-08: a one-session episode (horizon 1, a single write on a seeded
    memory) gets its terminal exam at checkpoint 0; it has no intermediate ones.
    """
    if intermediate_exams < 0:
        raise ValueError("intermediate_exams must be non-negative")
    if n_sessions < 1:
        return []
    if n_sessions == 1:
        return [0]
    terminal = n_sessions - 1
    candidates = list(range(1, terminal))
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(intermediate_exams, len(candidates)))
    return sorted(chosen + [terminal])


def span_session_id(span_id: object) -> str:
    """Return the exact session id from ``<session-id>:<turn>`` provenance."""
    value = str(span_id or "").strip()
    if ":" not in value:
        return ""
    session_id, turn = value.rsplit(":", 1)
    return session_id if session_id and turn.isdigit() else ""


def terminal_question_interval(
    question: Mapping[str, object], session_ids: Sequence[str]
) -> tuple[int, int]:
    """Return the first/last evidence positions for a terminal question.

    Every cited span must belong to the raw conversation represented by
    ``session_ids``.  Failing loudly is important: silently dropping an
    unknown citation would assign terminal reward to the wrong writer action.
    """
    positions = {str(session_id): i for i, session_id in enumerate(session_ids)}
    evidence = list(question.get("evidence_ids") or [])
    if not evidence:
        raise ValueError("terminal question has no evidence_ids")
    resolved = []
    for span_id in evidence:
        session_id = span_session_id(span_id)
        if session_id not in positions:
            raise ValueError(
                f"terminal question cites unknown evidence span {span_id!r}"
            )
        resolved.append(positions[session_id])
    return min(resolved), max(resolved)


def annotate_terminal_question(
    question: Mapping[str, object], session_ids: Sequence[str]
) -> dict:
    """Attach auditable evidence positions to one final-horizon question."""
    first, last = terminal_question_interval(question, session_ids)
    return {
        **dict(question),
        "kind": "terminal",
        "first_evidence_session_index": first,
        "last_evidence_session_index": last,
        "terminal_session_index": len(session_ids) - 1,
        "evaluation_session_index": len(session_ids) - 1,
    }


def causal_question_indices(
    questions: Sequence[Mapping[str, object]], action_session_index: int
) -> list[int]:
    """Questions whose evidence exists by, or before, this writer action.

    The mask begins at the *earliest* cited session and ends at the memory
    snapshot on which the question was evaluated. For a multi-hop question
    citing sessions t and t+2, action t must preserve its component until t+2,
    while every intervening action can damage it.  A latest-state question
    citing only t+2 correctly gives no reward to t or t+1. An exam evaluated
    at t+1 never rewards or penalizes the later t+2 writer action.
    """
    return [
        i
        for i, question in enumerate(questions)
        if (
            int(question["first_evidence_session_index"])
            <= action_session_index
            <= int(question.get(
                "evaluation_session_index",
                question["terminal_session_index"],
            ))
        )
    ]


def type_balanced_terminal_content(
    questions: Sequence[Mapping[str, object]],
    terminal_scores: Sequence[float],
    action_session_index: int,
    *,
    by_checkpoint: bool = False,
    only_indices: set[int] | None = None,
) -> float | None:
    """Terminal content return for one action, balanced across qtypes.

    ``only_indices`` restricts the return to those questions (2026-10-10:
    the questions on which the writer branches differ, see
    ``writer_action_terminal_rewards``).

    ``None`` means no terminal question can causally score this action.  The
    trainer excludes such a row from the writer actor loss instead of letting
    KL/entropy create a hidden update with no task reward.

    Groups are qtypes pooled over the episode's exams by default.  Keying by
    (checkpoint, qtype) left 19% of groups with one question, so one noisy
    answer could carry a quarter of a write's reward; ``by_checkpoint=True``
    restores that older grouping.
    """
    if len(questions) != len(terminal_scores):
        raise ValueError("terminal question/score lengths differ")
    by_type: dict[tuple, list[float]] = defaultdict(list)
    for q_index in causal_question_indices(questions, action_session_index):
        if only_indices is not None and q_index not in only_indices:
            continue
        question = questions[q_index]
        by_type[credit_group_key(question, by_checkpoint=by_checkpoint)].append(
            float(terminal_scores[q_index])
        )
    if not by_type:
        return None
    return sum(sum(values) / len(values) for values in by_type.values()) / len(by_type)


def writer_action_terminal_rewards(
    *,
    questions: Sequence[Mapping[str, object]],
    terminal_scores_by_branch: Sequence[Sequence[float]],
    action_session_indices: Sequence[int],
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    size_penalty_coefficient: float,
    invalid_penalty: float,
    transaction_rejected_penalty: float,
    by_checkpoint: bool = False,
    apply_overrides: bool = True,
    informative_only: bool = False,
) -> tuple[list[list[float]], list[list[bool]], list[list[dict]]]:
    """Place final-memory returns on every causally eligible writer action.

    ``informative_only`` (2026-10-10): score each action over the causal
    questions on which the branches' scores differ. A question every branch
    scores the same (41% of late ms11 b exams) moves no branch relative to
    another, but it shrank the real differences, and with batch-std
    normalization episodes with many such questions got smaller updates. When
    no causal question differs, the action falls back to all of them (today's
    return: equal content, so only the action-local terms can separate the
    branches).

    A branch's final question scores are Monte-Carlo returns for its complete
    memory trajectory.  Action-local syntax, transaction, and memory-growth
    costs remain local.  The function does not invent credit for actions before
    a question's earliest evidence session.

    ``apply_overrides=False`` (2026-10-05 default): an unreadable, partly
    invalid or budget-rejected transaction gets no fixed penalty. What it
    failed to apply is already missing from the memory the exams read, so it
    earns the same causal return as any other write (its validity stays in
    the components). The fixed -0.5 had carried 10-58% of the writer's squared
    advantage while being 1.5-6% of rows, mostly truncated outputs.
    """
    if len(records_by_action) != len(action_session_indices):
        raise ValueError("writer records do not align with action sessions")
    n_branches = len(terminal_scores_by_branch)
    differing = {
        q_index for q_index in range(len(questions))
        if len({round(float(scores[q_index]), 9) for scores in terminal_scores_by_branch}) > 1
    } if informative_only and n_branches > 1 else None
    rewards: list[list[float]] = []
    trainable: list[list[bool]] = []
    components: list[list[dict]] = []
    for action_index, (session_index, records) in enumerate(
        zip(action_session_indices, records_by_action)
    ):
        if len(records) != n_branches:
            raise ValueError(
                f"action {action_index} has {len(records)} records for "
                f"{n_branches} terminal branches"
            )
        action_rewards, action_trainable, action_components = [], [], []
        only = None
        if differing is not None:
            causal = set(causal_question_indices(questions, session_index))
            only = (causal & differing) or None  # none differs -> all causal questions
        for branch_index, record in enumerate(records):
            content = type_balanced_terminal_content(
                questions,
                terminal_scores_by_branch[branch_index],
                session_index,
                by_checkpoint=by_checkpoint,
                only_indices=only,
            )
            if content is None:
                action_rewards.append(0.0)
                action_trainable.append(False)
                action_components.append({
                    "trainable": False,
                    "reason": "no_causally_eligible_terminal_question",
                    "action_session_index": int(session_index),
                    "final_reward": 0.0,
                })
                continue
            charged_tokens = int(record.get("n_tokens", 0)) - int(
                record.get("pre_memory_n_tokens", 0)
            )
            budget = max(1, int(record.get("budget", 1)))
            size_penalty = size_penalty_coefficient * charged_tokens / budget
            if not apply_overrides:
                reward = content - size_penalty
                reason = "terminal_causal_return"
            elif (
                not bool(record.get("contract_valid", True))
                and not bool(record.get("envelope_valid", False))
            ):
                reward = float(invalid_penalty)
                reason = "invalid_contract_override"
            elif not bool(record.get("contract_valid", True)):
                invalid_fraction = 1.0 - float(record.get("valid_op_frac", 0.0))
                reward = max(
                    float(invalid_penalty),
                    content - size_penalty
                    - abs(float(invalid_penalty)) * invalid_fraction,
                )
                reason = "partial_invalid_proportional"
            elif bool(record.get("transaction_rejected", False)):
                reward = float(transaction_rejected_penalty)
                reason = "transaction_rejected_override"
            else:
                reward = content - size_penalty
                reason = "terminal_causal_return"
            action_rewards.append(float(reward))
            action_trainable.append(True)
            action_components.append({
                "trainable": True,
                "reason": reason,
                "action_session_index": int(session_index),
                "terminal_content_reward": float(content),
                "informative_questions": None if only is None else len(only),
                "contract_valid": bool(record.get("contract_valid", True)),
                "transaction_rejected": bool(record.get("transaction_rejected", False)),
                "invalid_fraction": float(
                    1.0 - float(record.get("valid_op_frac", 0.0))
                    if not bool(record.get("contract_valid", True)) else 0.0
                ),
                "charged_memory_token_change": charged_tokens,
                "memory_budget": budget,
                "size_penalty": float(size_penalty),
                "final_reward": float(reward),
            })
        rewards.append(action_rewards)
        trainable.append(action_trainable)
        components.append(action_components)
    return rewards, trainable, components


def written_session_coverage(
    questions: Sequence[Mapping[str, object]], written_session_ids: Sequence[str]
) -> dict[str, float]:
    """How many exam questions examine each write (2026-10-10 metrics).

    A question examines a written session when one of its evidence spans is
    from it. Run b's fixed 16-slot exam left up to 81% of writes with no question
    about their own session; run d's capped exam 21% past 12 writes. Logged per
    episode: written sessions, mean questions citing each, and the share of
    writes no question examines.
    """
    written = [str(session_id) for session_id in written_session_ids]
    counts = {session_id: 0 for session_id in written}
    for question in questions:
        cited = {span_session_id(span) for span in (question.get("evidence_ids") or [])}
        for session_id in cited & set(counts):
            counts[session_id] += 1
    if not counts:
        return {}
    values = list(counts.values())
    return {
        "memsp/coverage/written_sessions": float(len(values)),
        "memsp/coverage/questions_per_written_session": float(sum(values)) / len(values),
        "memsp/coverage/unexamined_write_share": float(sum(v == 0 for v in values)) / len(values),
    }


def write_overflowed(record: Mapping[str, object]) -> bool:
    """The write's last transaction still had operations the store refused for lack of room.

    ``overflow`` is set by the trainer's commit of the merged equivalent
    transaction (the applied operations of the earlier attempts plus the last
    attempt as written), so it is True exactly when the writer's final answer to
    the store's refusal did not fit either.
    """
    return bool(record.get("overflow", False))


def write_is_invalid(record: Mapping[str, object], *, overflow_invalid: bool = True) -> bool:
    """Unreadable, partly invalid, rejected, or (by default) still over budget at the end.

    2026-10-21 (ms24 root cause, deep_dive_20261020/q4b_failure.md and
    code_review_v50.md): a refused growth operation earned nothing and cost
    nothing, while every operation that landed could earn, so under a binding
    budget the exam-optimal writer emitted every turn and let the store refuse
    half of them (first-attempt refusals 25% -> 75%, validation sessions 11-25
    unstored). The budget is part of the write contract: a write whose final
    transaction does not fit is invalid like a malformed one, so its advantage
    is capped at its siblings' mean and no operation token of it carries a
    residual. A write that makes room (DELETE / shortening UPDATE) and then
    fits is valid and keeps its storage credit, which is the payoff for making
    room that the exam alone never measured.
    """
    if not bool(record.get("contract_valid", True)) or bool(record.get("transaction_rejected", False)):
        return True
    return bool(overflow_invalid) and write_overflowed(record)


def cap_invalid_writes(
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    action_rewards: list[list[float]],
    action_components: list[list[dict]],
    *,
    overflow_invalid: bool = True,
) -> int:
    """An unreadable, partly invalid, budget-rejected or still-overflowing write is never reinforced (2026-10-11).

    Per-write credit measures what such a write actually stored, so its shortfall
    is a real negative signal (q1: mean -0.29 below its action's mean) and is
    kept. But 34% of them still scored above the mean of the other branches
    (partly invalid outputs that stored their facts): their positive advantage
    reinforced malformed output. Cap their reward at the mean of the other
    branches of the action (advantage <= 0 under the group baseline). Neutralizing
    them (``neutralize_invalid_writes``, terminal credit) would also erase the
    correct negative signal. The ceiling uses the final group baseline: capping
    several branches against their original siblings can otherwise leave an
    invalid branch above the new mean. Returns the number of capped writes. With
    ``overflow_invalid`` (default) a write whose last transaction still did not
    fit the budget is treated the same way (``write_is_invalid``).
    """
    capped = 0
    for action_index, records in enumerate(records_by_action):
        rewards = action_rewards[action_index]
        if len(rewards) < 2:
            continue
        original = list(rewards)
        invalid = {
            b for b, record in enumerate(records)
            if write_is_invalid(record, overflow_invalid=overflow_invalid)
        }
        if not invalid:
            continue
        # Solve baseline = mean(valid returns, min(invalid returns, baseline)).
        # Removing an above-mean invalid return only lowers the baseline, so
        # the active set grows monotonically and terminates within group size.
        capped_indices = set()
        while True:
            remaining = [r for b, r in enumerate(original) if b not in capped_indices]
            # Rounding must not put the mean below every remaining return.
            ceiling = max(min(remaining), sum(remaining) / len(remaining))
            newly_capped = capped_indices | {b for b in invalid if original[b] > ceiling}
            if newly_capped == capped_indices:
                break
            capped_indices = newly_capped
        for branch_index, record in enumerate(records):
            if branch_index not in capped_indices:
                continue
            if rewards[branch_index] > ceiling:
                rewards[branch_index] = ceiling
                component = action_components[action_index][branch_index]
                component["final_reward"] = ceiling
                malformed = not bool(record.get("contract_valid", True)) or bool(record.get("transaction_rejected", False))
                component["reason"] = "invalid_capped_at_branch_mean" if malformed else "overflow_capped_at_branch_mean"
                capped += 1
    return capped


def neutralize_invalid_writes(
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    action_rewards: list[list[float]],
    action_components: list[list[dict]],
    *,
    overflow_invalid: bool = True,
) -> int:
    """Give every unreadable, partly invalid or budget-rejected write no credit of its own.

    2026-10-10: such a write earned its branch's terminal return (apply_overrides
    off), so an output that applied nothing was reinforced whenever its branch did
    well (42% of them got positive advantages in run d). It now gets its action's
    mean over valid branches: zero advantage under group centering, while the group
    keeps its size (writer rows must stay world-size aligned) and the valid
    branches are still compared with each other. Returns the number of writes
    neutralized; an action with no valid branch is left as it is.
    """
    neutralized = 0
    for action_index, records in enumerate(records_by_action):
        invalid = [
            write_is_invalid(record, overflow_invalid=overflow_invalid)
            for record in records
        ]
        valid_rewards = [r for r, bad in zip(action_rewards[action_index], invalid) if not bad]
        if not any(invalid) or not valid_rewards:
            continue
        fill = sum(valid_rewards) / len(valid_rewards)
        for branch_index, bad in enumerate(invalid):
            if bad:
                action_rewards[action_index][branch_index] = fill
                component = action_components[action_index][branch_index]
                component["final_reward"] = fill
                component["reason"] = "invalid_no_credit"
                neutralized += 1
    return neutralized


WRITER_CREDIT_MODES = (
    "question_delta",
    "memory_value",
    "terminal",
    "potential_delta",
    "potential_return",
)
# 2026-10-11: the only learned-critic mode is memory_value (question_delta's
# measured credit + a memory-value critic on untouched facts). actor_critic,
# critic_difference and critic_td were removed (wrong value objects).
WRITER_CRITIC_MODES = ("memory_value",)


def question_window(question: Mapping[str, object], start_index: int) -> tuple[int, int]:
    """Absolute writer-action interval in which ``question`` is answerable.

    Starts at the earliest cited session (or the episode start when the
    evidence predates a bounded suffix) and ends at the memory snapshot the
    question was written for.  Outside this interval the question either
    cannot be answered yet or may no longer mean the same thing.
    """
    first = int(question["first_evidence_session_index"])
    last = int(question.get(
        "evaluation_session_index", question["terminal_session_index"]
    ))
    return max(first, int(start_index)), last


def potential_probe_plan(
    questions: Sequence[Mapping[str, object]],
    action_session_indices: Sequence[int],
) -> list[list[int]]:
    """For each writer action, the question indices to probe on its memory."""
    if not action_session_indices:
        return []
    start = int(action_session_indices[0])
    plan: list[list[int]] = []
    for session_index in action_session_indices:
        plan.append([
            q_index for q_index, question in enumerate(questions)
            if question_window(question, start)[0]
            <= int(session_index)
            <= question_window(question, start)[1]
        ])
    return plan


def _action_local_reward(
    content: float,
    record: Mapping[str, object],
    *,
    size_penalty_coefficient: float,
    invalid_penalty: float,
    transaction_rejected_penalty: float,
    apply_overrides: bool = True,
) -> tuple[float, str, int, int, float]:
    """Apply the action-local syntax/transaction/growth terms to ``content``."""
    charged_tokens = int(record.get("n_tokens", 0)) - int(
        record.get("pre_memory_n_tokens", 0)
    )
    budget = max(1, int(record.get("budget", 1)))
    size_penalty = size_penalty_coefficient * charged_tokens / budget
    if not apply_overrides:
        return content - size_penalty, "", charged_tokens, budget, size_penalty
    if (
        not bool(record.get("contract_valid", True))
        and not bool(record.get("envelope_valid", False))
    ):
        return float(invalid_penalty), "invalid_contract_override", charged_tokens, budget, size_penalty
    if not bool(record.get("contract_valid", True)):
        invalid_fraction = 1.0 - float(record.get("valid_op_frac", 0.0))
        reward = max(
            float(invalid_penalty),
            content - size_penalty - abs(float(invalid_penalty)) * invalid_fraction,
        )
        return reward, "partial_invalid_proportional", charged_tokens, budget, size_penalty
    if bool(record.get("transaction_rejected", False)):
        return float(transaction_rejected_penalty), "transaction_rejected_override", charged_tokens, budget, size_penalty
    return content - size_penalty, "", charged_tokens, budget, size_penalty


def writer_action_potential_rewards(
    *,
    questions: Sequence[Mapping[str, object]],
    potentials: Sequence[Sequence[Mapping[int, float]]],
    action_session_indices: Sequence[int],
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    mode: str,
    size_penalty_coefficient: float,
    invalid_penalty: float,
    transaction_rejected_penalty: float,
    by_checkpoint: bool = False,
    apply_overrides: bool = True,
) -> tuple[list[list[float]], list[list[bool]], list[list[dict]]]:
    """Per-write credit from a fixed exam probed on every memory snapshot.

    ``potentials[a][b][q]`` is the answer score for question ``q`` when the
    solver reads branch ``b``'s memory right after writer action ``a``. Only
    actions inside the question's window are probed.  The exam is fixed for the
    whole episode, so a difference in a question's score between two
    consecutive snapshots of one branch is caused by that branch's write.

    For a question with window ``[lo, hi]`` and action ``t`` in the window, the
    pre-write score ``prev`` is the score after ``t - 1``; at ``t == lo`` it is
    0 when the evidence first appears in session ``t`` (the earlier memory
    could not contain it).  When the evidence predates a bounded episode, the
    first action's ``prev`` is the unprobed seeded memory.  It is shared by all
    branches of that action, so it is a constant inside its comparison group
    and is omitted.

    * ``potential_delta``  (lambda=0): credit = score(t) - prev(t)
    * ``potential_return`` (lambda=1): credit = score(hi) - prev(t)

    Both use the same qtype macro-average as the terminal mode, so a
    plentiful question type cannot drown out a rarer one.  The deltas
    telescope: summed over a question's window they equal its final score
    (minus the shared seed offset), so the outcome is redistributed across
    writes rather than copied onto every one of them.
    """
    if mode not in ("potential_delta", "potential_return"):
        raise ValueError(f"unknown potential credit mode {mode!r}")
    if len(records_by_action) != len(action_session_indices) or len(
        potentials
    ) != len(action_session_indices):
        raise ValueError("potentials/records do not align with action sessions")
    if not action_session_indices:
        return [], [], []
    start = int(action_session_indices[0])
    position = {int(s): a for a, s in enumerate(action_session_indices)}
    n_branches = len(records_by_action[0])
    windows = [question_window(q, start) for q in questions]

    def score(action: int, branch: int, q_index: int) -> float:
        try:
            return float(potentials[action][branch][q_index])
        except KeyError as exc:
            raise ValueError(
                f"missing probe for question {q_index} at action {action}, branch {branch}"
            ) from exc

    rewards: list[list[float]] = []
    trainable: list[list[bool]] = []
    components: list[list[dict]] = []
    for action, session_index in enumerate(action_session_indices):
        records = records_by_action[action]
        if len(records) != n_branches or len(potentials[action]) != n_branches:
            raise ValueError(f"action {action} branch count mismatch")
        active = [
            q for q, (lo, hi) in enumerate(windows)
            if lo <= int(session_index) <= hi and int(hi) in position
        ]
        action_rewards, action_trainable, action_components = [], [], []
        for branch, record in enumerate(records):
            if not active:
                action_rewards.append(0.0)
                action_trainable.append(False)
                action_components.append({
                    "trainable": False,
                    "reason": "no_causally_eligible_terminal_question",
                    "action_session_index": int(session_index),
                    "final_reward": 0.0,
                })
                continue
            by_type: dict[tuple[int, str], list[float]] = {}
            deltas, prevs, nows = [], [], []
            for q in active:
                lo, hi = windows[q]
                now = score(action, branch, q)
                question = questions[q]
                first = int(question["first_evidence_session_index"])
                # At the window start the earlier memory either cannot hold
                # the evidence (first cited session) or is the seeded prefix,
                # which every branch of this action shares: 0 either way.
                prev = score(action - 1, branch, q) if int(session_index) > lo else 0.0
                end = score(position[int(hi)], branch, q)
                value = (now - prev) if mode == "potential_delta" else (end - prev)
                deltas.append(now - prev)
                prevs.append(prev)
                nows.append(now)
                key = credit_group_key(question, by_checkpoint=by_checkpoint)
                by_type.setdefault(key, []).append(value)
            content = sum(sum(v) / len(v) for v in by_type.values()) / len(by_type)
            reward, override, charged, budget, size_penalty = _action_local_reward(
                content, record,
                size_penalty_coefficient=size_penalty_coefficient,
                invalid_penalty=invalid_penalty,
                transaction_rejected_penalty=transaction_rejected_penalty,
                apply_overrides=apply_overrides,
            )
            action_rewards.append(float(reward))
            action_trainable.append(True)
            action_components.append({
                "trainable": True,
                "reason": override or f"{mode}_credit",
                "action_session_index": int(session_index),
                "potential_content_reward": float(content),
                "potential_questions": len(active),
                "potential_mean_before": float(sum(prevs) / len(prevs)),
                "potential_mean_after": float(sum(nows) / len(nows)),
                "potential_mean_delta": float(sum(deltas) / len(deltas)),
                "potential_positive_delta_frac": float(
                    sum(d > 0 for d in deltas) / len(deltas)
                ),
                "potential_negative_delta_frac": float(
                    sum(d < 0 for d in deltas) / len(deltas)
                ),
                "charged_memory_token_change": charged,
                "memory_budget": budget,
                "size_penalty": float(size_penalty),
                "final_reward": float(reward),
            })
        rewards.append(action_rewards)
        trainable.append(action_trainable)
        components.append(action_components)
    return rewards, trainable, components


def question_touches(
    questions: Sequence[Mapping[str, object]],
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    action_session_ids: Sequence[str],
    initial_entries: Sequence[Mapping[str, object]],
) -> list[list[set[int]]]:
    """``touches[a][b]``: the questions write ``a`` of branch ``b`` could change.

    A write touches a question when its session holds some of the question's
    evidence turns, or when it changed an entry citing that evidence (UPDATE or
    DELETE; see ``question_affected_by_write``). Branch ``b`` of action ``a``
    continues branch ``b`` of action ``a - 1``, so its pre-write memory is that
    record's entries (the seeded memory at action 0).
    """
    touches: list[list[set[int]]] = []
    for action, (session_id, records) in enumerate(zip(action_session_ids, records_by_action)):
        session_spans = {
            str(span) for question in questions
            for span in (question.get("evidence_ids") or [])
            if span_session_id(span) == str(session_id)
        }
        row = []
        for branch, record in enumerate(records):
            pre = (
                records_by_action[action - 1][branch].get("entries")
                if action > 0 else initial_entries
            ) or []
            row.append({
                q for q, question in enumerate(questions)
                if question_affected_by_write(
                    question, session_span_ids=session_spans,
                    pre_memory=pre, post_memory=record.get("entries") or [],
                )
            })
        touches.append(row)
    return touches


def _question_chains(
    questions: Sequence[Mapping[str, object]],
    touches: Sequence[Sequence[set]],
    start_index: int,
) -> list[list[dict]]:
    """Per question and branch: which writes it credits and which values that needs.

    Positions are writer actions (0 = the episode's first write). For a question
    with answerable point ``a`` (its last evidence session) and checkpoint ``hi``:

    * ``pre``: writes at or before ``a`` that touch it (the writes of its
      evidence, and edits of a cited entry before it is answerable). Before
      ``a`` the question cannot be answered, so these writes share the value at
      ``a`` equally: a multi-hop question credits both of its evidence writes.
    * ``post``: later writes that touch it (edits of an entry citing it); each
      gets the change of the value across it.
    * Seed questions (all evidence before the episode) have no ``pre``; their
      first touch is measured against the value just before it.

    A write that does not touch a question cannot change its answer except
    through search crowding: on ms3 c1, questions no write touched rose at 8.6%
    and fell at 9.5% of writes, i.e. solver noise (drift -0.9% per write).
    So a value is carried from one touch to the next, the last one is the
    exam's own score at ``hi``, and only values in the middle of a chain are
    probed.
    """
    n_branches = len(touches[0]) if touches else 0
    chains: list[list[dict]] = []
    for q, question in enumerate(questions):
        first = int(question["first_evidence_session_index"]) - int(start_index)
        last = int(question.get(
            "last_evidence_session_index", question["first_evidence_session_index"]
        )) - int(start_index)
        hi = int(question.get(
            "evaluation_session_index", question["terminal_session_index"]
        )) - int(start_index)
        if hi < 0 or hi >= len(touches):
            raise ValueError(f"question {q} checkpoint {hi} is outside the episode")
        seed = last < 0
        answerable = max(last, 0)
        row = []
        for b in range(n_branches):
            touched = [p for p in range(max(first, 0), hi + 1) if q in touches[p][b]]
            if not seed and answerable not in touched:
                touched = sorted(set(touched) | {answerable})
            pre = [] if seed else [p for p in touched if p <= answerable]
            post = [p for p in touched if p > answerable] if not seed else touched
            points = ([] if seed else [answerable]) + post
            row.append({
                "seed": seed, "answerable": answerable, "hi": hi,
                "pre": pre, "post": post, "points": points,
                # value before a seed question's first touch, when that touch is
                # not the first write (at the first write every branch shares it)
                "before": post[0] - 1 if seed and post and post[0] > 0 else None,
            })
        chains.append(row)
    return chains


def question_delta_probe_plan(
    questions: Sequence[Mapping[str, object]],
    touches: Sequence[Sequence[set]],
    start_index: int,
    local_edits: bool = False,
) -> dict[tuple[int, int], list[int]]:
    """``{(action, branch): question indices}`` whose value must be probed there.

    ``local_edits`` (2026-11-02, see writer_action_question_delta_rewards): every later edit ``p`` of a cited
    entry is also probed just before it (``p - 1``) and just after it (``p``, also when it is the chain's last
    point), so its term is the change across the edit alone.
    """
    plan: dict[tuple[int, int], set[int]] = defaultdict(set)
    for q, row in enumerate(_question_chains(questions, touches, start_index)):
        for b, chain in enumerate(row):
            for p in chain["points"][:-1]:
                plan[(p, b)].add(q)
            if chain["before"] is not None:
                plan[(chain["before"], b)].add(q)
            if local_edits:
                for p in chain["post"]:
                    if p > 0:
                        plan[(p - 1, b)].add(q)
                        plan[(p, b)].add(q)
    return {key: sorted(value) for key, value in sorted(plan.items())}


def question_delta_drift_sample(
    questions: Sequence[Mapping[str, object]],
    touches: Sequence[Sequence[set]],
    start_index: int,
    fraction: float,
    rng: random.Random,
) -> list[tuple[int, int, int]]:
    """``(action, branch, q)`` cells to probe for the untouched-drift check (diagnostic).

    question_delta carries a stored question's value from its answerable point
    to the exam when no later write touches it. The one-sample ms3 c1 probes
    could only bound the mean drift (-0.9% per write); this samples a fraction
    of such carried values and probes them at the answerable point with the
    exam's sample count, so drift = exam - probe is measured from step 1. The
    probe never enters the credit.
    """
    if fraction <= 0:
        return []
    cells = []
    for q, row in enumerate(_question_chains(questions, touches, start_index)):
        for b, chain in enumerate(row):
            carried = not chain["seed"] and chain["points"] == [chain["answerable"]]
            if carried and chain["answerable"] < chain["hi"] and rng.random() < fraction:
                cells.append((chain["answerable"], b, q))
    return cells


def question_delta_diagnostics(
    questions: Sequence[Mapping[str, object]],
    exam_scores_by_branch: Sequence[Sequence[float]],
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    start_index: int,
    drift_cells: Sequence[tuple[int, int, int]],
    probe_values: Mapping[tuple[int, int, int], float],
) -> dict[str, float]:
    """Checks of question_delta's two assumptions (2026-10-10, metrics only).

    * ``drift_*``: exam score minus the probed value at the answerable point,
      for sampled questions no later write touched; ``drift_per_write`` divides
      by the writes in between.
    * ``correct_cited_share``: of the exam cells answered correctly (score
      >= 0.5), the share whose exam memory has an entry citing one of the
      question's evidence turns (text or history). Edits are attributed through
      those citations, so a correct answer from an uncited entry is a fact whose
      later edits question_delta cannot see.
    """
    out: dict[str, float] = {}
    drifts, distances = [], []
    for action, branch, q in drift_cells:
        if (action, branch, q) not in probe_values:
            continue
        hi = int(questions[q].get(
            "evaluation_session_index", questions[q]["terminal_session_index"]
        )) - int(start_index)
        drifts.append(float(exam_scores_by_branch[branch][q]) - float(probe_values[(action, branch, q)]))
        distances.append(hi - action)
    prefix = "memsp/writer_question_delta"
    if drifts:
        out[f"{prefix}/drift_n"] = float(len(drifts))
        out[f"{prefix}/drift_mean"] = sum(drifts) / len(drifts)
        out[f"{prefix}/drift_abs_mean"] = sum(abs(d) for d in drifts) / len(drifts)
        out[f"{prefix}/drift_writes_mean"] = sum(distances) / len(distances)
        out[f"{prefix}/drift_per_write"] = sum(drifts) / max(1, sum(distances))
    cited = correct = 0
    for q, question in enumerate(questions):
        evidence = {str(e) for e in (question.get("evidence_ids") or [])}
        hi = int(question.get("evaluation_session_index", question["terminal_session_index"])) - int(start_index)
        for branch, scores in enumerate(exam_scores_by_branch):
            if float(scores[q]) < 0.5:
                continue
            correct += 1
            for entry in records_by_action[hi][branch].get("entries") or []:
                spans = set(entry.get("source_span_ids") or [])
                for version in entry.get("history") or []:
                    spans |= set(version.get("source_span_ids") or [])
                if spans & evidence:
                    cited += 1
                    break
    if correct:
        out[f"{prefix}/correct_cells"] = float(correct)
        out[f"{prefix}/correct_cited_share"] = cited / correct
    return out


# ---- writer room credit: counterfactual replay of the budget (2026-10-15) ----
#
# question_delta charges a write that frees room (DELETE, shortening UPDATE)
# the value it loses at its own write, exactly, while the room it makes pays
# off only through later writes of the branch, which the discounted return
# (gamma 0.5) hands back diluted and discounted. ms22 (ledger 109): the
# training metric delete_write_credit_mean was negative at almost every step
# of all three runs and validation ADDs/session rose while UPDATE fell and
# DELETE stayed 0. The room credit measures, instead of guessing, which later
# operations the freed tokens made possible: the branch's later writes are
# replayed with the store's own rules against the token state "as if this
# write had freed nothing"; an operation the store applied in reality that
# the replay refuses was ENABLED by the freeing write, which then receives
# the measured question_delta terms of the questions that operation's entry
# answers. No new signal and no hand-made term: the same exam values, moved
# to the write that caused them.


def writer_reply_op_trace(
    reply: str,
    *,
    entries: Sequence[Mapping[str, object]],
    sessions: Sequence[Mapping[str, object]],
    budget_tokens: int,
    count_tokens,
    entry_token_limit=None,
    count_entry_tokens=None,
    addressable_ids=None,
    feedback_texts=None,
    feedback_used=None,
    memory_citations: bool = False,
) -> dict:
    """Every operation of one writer reply, in the store's order, with its decision and size.

    The reply is split into its transactions exactly like
    ``merged_writer_transaction`` (``writer_attempts``); each transaction is
    judged by ``review_writer_transaction`` on top of the operations the
    store already applied from the earlier ones, so the decisions are the
    store's own (in-order apply; the first ADD or lengthening UPDATE that
    does not fit is refused and so is every later one in that transaction,
    "an earlier operation did not fit"; a DELETE and a non-lengthening
    UPDATE always apply). An item of a follow-up that repeats an applied
    operation is ``in_effect`` (the store does not apply it again) and keeps
    ``dup_of``, the trace index of the operation it repeats: in a
    counterfactual where that operation was refused, the repeat is where the
    store would have applied it.

    Returns ``{"budget", "pre_total", "ops", "final_total", "final_ids"}``;
    each op is ``{"attempt", "kind", "status", "cause", "id", "tokens"
    (ADD/UPDATE: charged tokens of the text written), "target_tokens"
    (UPDATE/DELETE: the target's charged tokens right before the op),
    "spans" (the resulting entry's source_span_ids plus, for UPDATE/DELETE,
    every span the target cited before, history included), "new_spans" (the
    op's own citations), "target_spans"? (UPDATE/DELETE: the target's), "dup_of"?}``.
    ``final_total``/``final_ids`` are the memory after the write, for the
    caller to check against the store.
    """
    from functools import lru_cache

    from quarl.memsp.stage2_prompts import charged_text
    from quarl.memsp.writer_env import review_writer_transaction, writer_attempts

    @lru_cache(maxsize=None)
    def count(text: str) -> int:
        return int(count_tokens(text))

    text = str(reply or "")
    if feedback_used is None:
        feedback_used = "</information>" in text
    attempts = writer_attempts(text, feedback_texts if feedback_used else [])
    real_size: dict[str, int] = {}
    real_spans: dict[str, set] = {}
    for entry in entries or []:
        entry_id = str(entry.get("id"))
        real_size[entry_id] = count(charged_text(dict(entry)))
        spans = {str(s) for s in entry.get("source_span_ids") or []}
        for version in entry.get("history") or []:
            spans |= {str(s) for s in version.get("source_span_ids") or []}
        real_spans[entry_id] = spans
    pre_total = sum(real_size.values())
    ops: list[dict] = []
    carried: list = []
    carried_trace: list[int] = []
    for attempt_index, attempt in enumerate(attempts):
        review = review_writer_transaction(
            attempt, entries=entries, sessions=sessions, budget_tokens=int(budget_tokens),
            count_tokens=count, entry_token_limit=entry_token_limit,
            count_entry_tokens=count_entry_tokens, carried_ops=carried,
            addressable_ids=addressable_ids, memory_citations=memory_citations,
        )
        applied_here: list[int] = []
        for item in review.get("items") or []:
            staged = item.get("op") if isinstance(item.get("op"), Mapping) else None
            kind = str(staged.get("op")) if staged is not None else None
            status = str(item["status"])
            op: dict = {"attempt": attempt_index, "kind": kind, "status": status, "cause": item.get("cause")}
            if status == "in_effect":
                original = ops[carried_trace[int(item["dup_of"])]]
                op.update(dup_of=carried_trace[int(item["dup_of"])], id=original.get("id"))
                for key in ("tokens", "target_tokens", "spans", "new_spans", "target_spans"):
                    if key in original:
                        op[key] = original[key]
                ops.append(op)
                continue
            if staged is None:
                ops.append(op)  # unparsable / uncitable / not addressable: refused whatever the room
                continue
            entry_id = str(item["id"]) if item.get("id") is not None else None
            op["id"] = entry_id
            spans = {str(s) for s in staged.get("source_span_ids") or []}
            # 2026-10-18 (per-op credit): the op's own citations and its target's, kept apart
            op["new_spans"] = sorted(spans) if kind in ("add", "update") else []
            if kind in ("add", "update"):
                op["tokens"] = count(charged_text(dict(staged)))
            if kind in ("update", "delete") and entry_id in real_size:
                op["target_tokens"] = real_size[entry_id]
                op["target_spans"] = sorted(real_spans.get(entry_id, set()))
                spans |= real_spans.get(entry_id, set())
            op["spans"] = sorted(spans)
            if status == "applied":
                if kind == "delete":
                    real_size.pop(entry_id, None)
                    real_spans.pop(entry_id, None)
                else:
                    real_size[entry_id] = op["tokens"]
                    real_spans[entry_id] = spans
                applied_here.append(len(ops))
            ops.append(op)
        carried = list(review["applied_ops"])
        carried_trace = carried_trace + applied_here
    return {
        "budget": int(budget_tokens),
        "pre_total": int(pre_total),
        "ops": ops,
        "final_total": int(sum(real_size.values())),
        "final_ids": sorted(real_size),
    }


def op_frees_room(op: Mapping[str, object]) -> int:
    """Tokens an applied trace op freed (DELETE: the entry; UPDATE: the shortening), else 0."""
    if op.get("status") != "applied" or "target_tokens" not in op:
        return 0
    if op.get("kind") == "delete":
        return int(op["target_tokens"])
    if op.get("kind") == "update":
        return max(0, int(op["target_tokens"]) - int(op["tokens"]))
    return 0


def room_counterfactual(traces: Sequence[Mapping[str, object]], hold) -> dict:
    """Replay one branch's writes with the freeing ops in ``hold`` freeing nothing.

    ``traces[w]`` is write ``w``'s ``writer_reply_op_trace``; ``hold`` a set
    of ``(write, op index)`` of applied DELETEs / shortening UPDATEs. From the
    first held write on, every op is judged again, in the same order, by the
    store's rules against the counterfactual token state: a held op leaves
    its entry at its earlier size (the DELETE is not applied, the UPDATE frees
    nothing); an ADD or lengthening UPDATE applies when the counterfactual
    memory stays within that write's budget, and after the first refusal no
    later growth op of the same transaction applies (budget_full, reset at
    each follow-up transaction because the store judges a follow-up on top of
    what it applied); an UPDATE/DELETE of an entry that does not exist in the
    counterfactual (its ADD was refused there) is not applied; a repeat
    (``in_effect``) is applied where its original was refused. Ops refused in
    reality for reasons that do not depend on room (unparsable, uncited,
    unknown id, entry too long) are refused in both.

    Returns ``{"enabled": [(w, i)], "displaced": [(w, i)], "complete": bool}``:
    ``enabled`` = applied in reality, not applied in the counterfactual (nor
    recovered by a repeat), not held; ``displaced`` = refused in reality for
    room but applied in the counterfactual (the freed room went to an earlier
    op that then crowded this one out; its entry never existed, so its value
    is not measurable). The replay stops early once the counterfactual equals
    reality again.
    """
    hold = {(int(w), int(i)) for w, i in hold}
    out = {"enabled": [], "displaced": [], "complete": True}
    if not hold:
        return out
    override: dict[str, object] = {}  # id -> counterfactual tokens (None = absent) where they differ
    d = 0  # counterfactual total - real total
    for w in range(min(w for w, _ in hold), len(traces)):
        trace = traces[w]
        if not isinstance(trace, Mapping):
            out["complete"] = False
            return out
        budget = int(trace["budget"])
        real_total = int(trace["pre_total"])
        trace_ops = list(trace["ops"])
        cf_done: dict[int, bool] = {}
        recovered: set[int] = set()
        full, attempt = False, None
        for i, op in enumerate(trace_ops):
            if op.get("attempt") != attempt:
                attempt, full = op.get("attempt"), False
            kind, status = op.get("kind"), op.get("status")
            if kind not in ("add", "update", "delete"):
                continue
            if status == "not_applied" and op.get("cause") != "budget":
                continue
            entry_id = op.get("id")
            if (w, i) in hold:
                cf_size = override.get(entry_id, op["target_tokens"]) if entry_id in override else op["target_tokens"]
                real_new = None if kind == "delete" else int(op["tokens"])
                real_growth = (-int(op["target_tokens"])) if kind == "delete" else int(op["tokens"]) - int(op["target_tokens"])
                if cf_size == real_new:
                    override.pop(entry_id, None)
                else:
                    override[entry_id] = cf_size
                d -= real_growth
                real_total += real_growth
                cf_done[i] = True  # held: a repeat of it is held too
                continue
            if status == "in_effect":
                original = int(op["dup_of"])
                if cf_done.get(original, False) or original in recovered:
                    continue
                source = trace_ops[original]
                real_applied, real_growth = False, 0
            else:
                source = op
                real_applied = status == "applied"
                if not real_applied:
                    real_growth = 0
                elif kind == "add":
                    real_growth = int(op["tokens"])
                elif kind == "update":
                    real_growth = int(op["tokens"]) - int(op["target_tokens"])
                else:
                    real_growth = -int(op["target_tokens"])
            # the counterfactual store's decision
            cf_ok, cf_growth = False, 0
            if kind == "add":
                growth = int(source["tokens"])
                if growth > 0 and (full or real_total + d + growth > budget):
                    full = True
                else:
                    cf_ok, cf_growth = True, growth
                real_new = int(source["tokens"]) if (real_applied or status == "in_effect") else None
                cf_new = int(source["tokens"]) if cf_ok else None
                key = source.get("id")
            else:
                real_before = source.get("target_tokens")
                if status == "in_effect":
                    real_before = int(source["tokens"]) if kind == "update" else None
                cf_before = override[entry_id] if entry_id in override else real_before
                if cf_before is not None:
                    if kind == "delete":
                        cf_ok, cf_growth = True, -int(cf_before)
                    else:
                        growth = int(source["tokens"]) - int(cf_before)
                        if growth > 0 and (full or real_total + d + growth > budget):
                            full = True
                        else:
                            cf_ok, cf_growth = True, growth
                if kind == "delete":
                    real_new = None if (real_applied or status == "in_effect") else real_before
                    cf_new = None if cf_ok else cf_before
                else:
                    real_new = int(source["tokens"]) if (real_applied or status == "in_effect") else real_before
                    cf_new = int(source["tokens"]) if cf_ok else cf_before
                key = entry_id
            if key is not None:
                if cf_new == real_new:
                    override.pop(key, None)
                else:
                    override[key] = cf_new
            d += cf_growth - real_growth
            real_total += real_growth
            if status == "in_effect":
                if cf_ok:
                    recovered.add(original)
                continue
            cf_done[i] = cf_ok
            if not real_applied and cf_ok:
                out["displaced"].append((w, i))
        for i, op in enumerate(trace_ops):
            if (w, i) in hold or op.get("status") != "applied":
                continue
            if not cf_done.get(i, True) and i not in recovered:
                out["enabled"].append((w, i))
        if d == 0 and not override and w >= max(w for w, _ in hold):
            break  # the counterfactual is reality again: nothing later differs
    return out


def writer_room_attribution(
    traces: Sequence[Mapping[str, object] | None],
    weighted_terms: Sequence[Mapping[int, float]],
    evidence: Sequence[set],
) -> list[dict]:
    """Room credit of one branch's writes (2026-10-15).

    ``traces[w]``: write ``w``'s op trace (None when unknown);
    ``weighted_terms[w]``: ``{q: weight x measured question_delta term}`` of
    write ``w`` (the exact terms its own credit is the sum of);
    ``evidence[q]``: question ``q``'s evidence turn ids.

    For each write with a freeing op, ONE individual counterfactual: only
    that write's freeing ops are held, every other write (including other
    freeing writes) as in reality. A later op it enabled hands the write a
    share of the measured, non-zero terms of the questions whose evidence the
    op's entry cites (the term is the whole later write's effect on the
    question; nothing measures one op alone). The share is citation
    PRECISION, so it cannot be grown by citing more (2026-10-15, ms22 m1
    went from 1.2 to 5.3 cited turns per op at steps 17-20): an op's claim on
    a question is the fraction of its cited turns that are the question's
    evidence, and the claims of the later write's applied ops on one question
    are scaled down only when they sum above 1. An op citing exactly a
    question's evidence claims it whole (two such ops half each); an op
    citing 27 turns claims 1/27 per evidence turn, and the rest of that term
    goes to no one. An op's total claim is therefore at most the average
    question value of the turns it cites: citing more turns raises it only if
    the added turns' questions are worth more than those it already cites.
    Undiscounted: the room is a cause, not a later event. Ops the freeing write enabled inside itself
    are already its own credit (``own_enabled``, not added again). An op is
    credited whole whenever the freed tokens were necessary for it, however
    few (partial frees: the value is per entry, not per token); two freeing
    writes that were each necessary are each credited (each is a but-for
    cause), room that either alone would have provided is credited to
    neither (``joint_only`` counts the ops only the joint counterfactual
    finds; reported on the branch's first freeing write). A freeing write
    that enabled nothing gets exactly today's credit (so a needless delete
    stays negative). ``displaced`` ops (applied only in the counterfactual)
    are counted, never valued: their entry never existed.
    """
    n = len(traces)
    rows = [{
        "frees_room": False, "room_credit": 0.0, "freed_tokens": 0, "enabled_ops": 0,
        "own_enabled_ops": 0, "displaced_ops": 0, "joint_only_ops": 0, "room_questions": 0,
        "trace_ok": isinstance(traces[w], Mapping),
    } for w in range(n)]
    if not all(isinstance(trace, Mapping) for trace in traces):
        return rows
    freeing = {
        w: [i for i, op in enumerate(trace["ops"]) if op_frees_room(op) > 0]
        for w, trace in enumerate(traces)
    }

    def claim(op: Mapping[str, object], q: int) -> float:
        """Fraction of the op's cited turns that are question q's evidence."""
        spans = set(op.get("spans") or [])
        return len(spans & evidence[q]) / len(spans) if spans else 0.0

    claims_cache: dict[tuple[int, int], float] = {}

    def claims(w: int, q: int) -> float:
        """Sum of the claims on q of write w's applied ops (the denominator, floored at 1)."""
        if (w, q) not in claims_cache:
            claims_cache[(w, q)] = max(1.0, sum(
                claim(op, q) for op in traces[w]["ops"] if op.get("status") == "applied"
            ))
        return claims_cache[(w, q)]

    found: set[tuple[int, int]] = set()
    for t, indices in freeing.items():
        if not indices:
            continue
        result = room_counterfactual(traces, {(t, i) for i in indices})
        row = rows[t]
        row["frees_room"] = True
        row["freed_tokens"] = int(sum(op_frees_room(traces[t]["ops"][i]) for i in indices))
        row["displaced_ops"] = len(result["displaced"])
        found.update(result["enabled"])
        credit = 0.0
        for w, i in result["enabled"]:
            if w == t:
                row["own_enabled_ops"] += 1
                continue
            row["enabled_ops"] += 1
            op = traces[w]["ops"][i]
            for q, term in weighted_terms[w].items():
                share = claim(op, q)
                if share > 0.0 and float(term) != 0.0:
                    credit += float(term) * share / claims(w, q)
                    row["room_questions"] += 1
        row["room_credit"] = credit
    first = [t for t, indices in freeing.items() if indices]
    if len(first) >= 2:
        joint = room_counterfactual(
            traces, {(t, i) for t, indices in freeing.items() for i in indices}
        )
        rows[first[0]]["joint_only_ops"] = len(set(joint["enabled"]) - found)
    return rows


def writer_action_question_delta_rewards(
    *,
    questions: Sequence[Mapping[str, object]],
    exam_scores_by_branch: Sequence[Sequence[float]],
    probe_values: Mapping[tuple[int, int, int], float],
    touches: Sequence[Sequence[set]],
    action_session_indices: Sequence[int],
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    size_penalty_coefficient: float,
    invalid_penalty: float,
    transaction_rejected_penalty: float,
    by_checkpoint: bool = False,
    apply_overrides: bool = False,
    terms_out: dict | None = None,
    return_gamma: float = 0.0,
    room_credit: bool = False,
    weighted_terms_out: dict | None = None,
    local_edits: bool = False,
    size_cost_lambda: float = 0.0,
    size_cost_free_fill: float = 0.0,
    size_cost_no_refund: bool = False,
) -> tuple[list[list[float]], list[list[bool]], list[list[dict]]]:
    """Per-write credit: the exam value each write added to the questions it touched.

    ``size_cost_free_fill`` (2026-11-22, memsp.writer_size_cost_free_fill): the share of the cumulative budget the
    store may hold free of the size cost; only tokens above ``free_fill x budget`` are charged (and refunded).
    0 charges every token (the 2026-11-19 behaviour). With the cost on every token from step 0 the 4B writer
    ended at half the r15 store (134k vs 250k characters over the six test conversations) and test F1 0.480 vs
    0.529; over all trained 4B test runs F1 falls with store size.

    ``size_cost_lambda`` (2026-11-19, memsp.writer_size_cost_lambda): a cost on the tokens a write adds, in the
    reward's own unit. ``cost = lambda x Q x tokens_added / allowance``: ``Q`` is the total weight of the questions
    credited to the write (their number when each weighs 1; the largest among its sibling branches, so siblings
    are charged at one rate) and
    ``allowance`` is the room the write's session brought (this write's budget minus the previous write's; for an
    episode's first write, the median allowance of its later writes). A question's term runs 0..1, so per question
    the cost runs 0..lambda as the write goes from adding nothing to using its whole allowance; a write that
    frees tokens gets the same amount back. r10b steps 21-23 (672 writes): Q median 11, tokens added / allowance
    median 0.91, reward median 6.7, sibling spread 2.11; lambda 0.10 costs a median 0.97 with sibling spread 0.48.
    ``size_penalty_coefficient`` (tokens added / cumulative budget) is under 1% of the reward at coefficient 1.
    Tokens are the store's count (actor tokenizer). Rows with a validity override are not charged.

    ``local_edits`` (2026-11-02, ledger 401/402): a later edit ``p`` (UPDATE/DELETE of an entry citing the
    question) is credited ``probe(p) - probe(p - 1)``, the change across the edit itself. Without it the edit got
    ``value(p) - value(previous point)``, where the previous point can be many writes earlier and the value at the
    chain's last point is the exam: every untouched-fact loss in between (search crowding by the growing memory,
    0.10-0.14 per question on c63/r63/m4PR) was charged to the edit, which made UPDATE -0.10..-0.15 and DELETE
    -0.07..-0.10 per op against ADD +0.02..+0.03 (deep_dive_20261102_opcredit). Storage terms are unchanged.

    ``room_credit`` (2026-10-15): a write that frees room (applied DELETE,
    shortening UPDATE) also receives the measured terms of the later ops of
    its branch that the freed tokens enabled (``writer_room_attribution``,
    from each record's ``op_trace``; a branch with a missing trace gets none).
    Added to the content credit like the future term (so centred by the same
    group baseline and batch normalization), undiscounted, and kept out of
    the return recursion. A freeing write that enabled nothing is credited
    exactly as without it. Components gain ``question_delta_room_credit`` and
    ``room_*`` counts. ``weighted_terms_out`` (optional, filled in place):
    ``{(action, branch): {q: weight x term}}``, the exact summands of each
    write's own credit.

    ``return_gamma`` (2026-10-13): discounted return over the branch's later
    measured credits, ``G_t = credit_t + sum_{k>=1} gamma^k credit_{t+k}`` in
    write order (action index) within the branch; the last write of the
    episode gets no future term. Under a binding memory budget a write that
    frees room (DELETE, shortening UPDATE) is measured only as the value it
    loses now while the room it made is credited to the branch's later writes
    (ms20 ac3: writes that deleted anything got centred credit -1.47; DELETE
    share 0-0.05%). The return hands the earlier write a discounted share of
    those later credits; every term is the measured credit, so the sum is
    still centred per position across branches by the group baseline. 0 is
    today's per-write credit exactly. The future term is added to the content
    credit before the action-local overrides, the invalid cap and the batch
    normalization, which therefore treat every write as before; the component
    records ``question_delta_own_credit`` and ``question_delta_future_return``.

    ``terms_out`` (optional, filled in place): ``{(action, branch): {q: (term,
    branch_baseline)}}``, the questions each write touched with their
    unweighted measured term, and whether the question is about the written
    session (or a seed question at the first write) or an edited older fact.
    The memory_value critic uses it to split touched facts (measured credit)
    from untouched ones (critic value change).

    2026-10-10 default for multi-session episodes. Terminal credit gave every
    write of a branch that branch's final exam: a later write's credit was
    ~95% the earlier writes' work and 70-80% of a branch's writes got the same
    sign. potential_delta probed every question on every snapshot with one
    solver sample: a later write averaged 10.9 questions of which 1.3 were about
    its own session and 8.2 were untouched questions whose score moved only by
    solver noise (ms3 c1).

    Here a write is credited only for the questions it touched (see
    ``_question_chains``), with the change it made to their value: the value
    after its evidence writes for storage (shared equally when several sessions
    are needed), and the change across each later edit of a cited entry. The
    values are the exam's scores (``solver_n`` samples) where no later write
    touched the question, and probes (``probe_values[(action, branch, q)]``)
    in the middle of a chain. Each question is weighted ``1 / N`` with ``N``
    the episode's questions in its credit group (``credit_group_key``; the
    recipe groups questions citing the same evidence turns, so paraphrases of
    one fact count once), so summed over a branch's writes the credit equals
    the sum over groups of the group's mean exam score.

    Every branch of the first write starts from the seeded memory; a seed
    question touched there by any branch is counted for all of them (the
    shared seed value cancels in the group comparison). A branch that touched
    nothing at an action gets 0: its write changed no measured answer.
    """
    n_actions = len(action_session_indices)
    if len(records_by_action) != n_actions or len(touches) != n_actions:
        raise ValueError("touches/records do not align with action sessions")
    if not n_actions:
        return [], [], []
    n_branches = len(records_by_action[0])
    if len(exam_scores_by_branch) != n_branches:
        raise ValueError("exam scores do not align with writer branches")
    return_gamma = float(return_gamma)
    if not 0.0 <= return_gamma <= 1.0:
        raise ValueError(f"return_gamma must be in [0, 1], got {return_gamma}")
    start = int(action_session_indices[0])
    chains = _question_chains(questions, touches, start)
    group_sizes: dict = defaultdict(int)
    for question in questions:
        group_sizes[credit_group_key(question, by_checkpoint=by_checkpoint)] += 1

    def value(p: int, b: int, q: int, chain: dict) -> float:
        if chain["points"] and p == chain["points"][-1]:
            return float(exam_scores_by_branch[b][q])
        if (p, b, q) not in probe_values:
            raise ValueError(f"missing probe for question {q} at action {p}, branch {b}")
        return float(probe_values[(p, b, q)])

    def probed(p: int, b: int, q: int) -> float:
        if (p, b, q) not in probe_values:
            raise ValueError(f"missing probe for question {q} at action {p}, branch {b}")
        return float(probe_values[(p, b, q)])

    def edit_term(p: int, b: int, q: int, chain: dict, previous: float, previous_point) -> tuple[float, float]:
        """(term, value after) of later edit ``p``."""
        if not local_edits:
            now = value(p, b, q, chain)
            return now - previous, now
        before = previous if previous_point == p - 1 else probed(p - 1, b, q)
        now = probed(p, b, q)
        return now - before, now

    credit = [[0.0] * n_branches for _ in range(n_actions)]
    terms = [[defaultdict(int) for _ in range(n_branches)] for _ in range(n_actions)]
    # weight x term per (write, branch, question): exactly what credit[p][b] sums
    weighted = [[defaultdict(float) for _ in range(n_branches)] for _ in range(n_actions)]

    def record(p: int, b: int, q: int, term: float, branch_baseline: bool, weight: float) -> None:
        weighted[p][b][q] += weight * float(term)
        if terms_out is not None:
            terms_out.setdefault((p, b), {})[q] = (float(term), bool(branch_baseline))
    for q, row in enumerate(chains):
        weight = 1.0 / group_sizes[credit_group_key(questions[q], by_checkpoint=by_checkpoint)]
        seed_at_first = row[0]["seed"] and any(0 in chain["post"] for chain in row)
        for b, chain in enumerate(row):
            if chain["seed"]:
                previous = None
                if seed_at_first:
                    # every branch's first write is compared on this question
                    # a branch that did not touch it there keeps the seed
                    # value until its first touch (or to the exam)
                    v0 = (
                        value(0, b, q, chain) if 0 in chain["post"]
                        else value(chain["before"], b, q, chain) if chain["before"] is not None
                        else float(exam_scores_by_branch[b][q])
                    )
                    credit[0][b] += weight * v0
                    terms[0][b]["retention"] += 1
                    record(0, b, q, v0, True, weight)
                    previous = v0
                previous_point = 0 if previous is not None else None
                for p in chain["post"]:
                    if p == 0:
                        continue
                    if previous is None:
                        previous, previous_point = value(chain["before"], b, q, chain), chain["before"]
                    term, now = edit_term(p, b, q, chain, previous, previous_point)
                    credit[p][b] += weight * term
                    terms[p][b]["retention"] += 1
                    record(p, b, q, term, False, weight)
                    previous, previous_point = now, p
                continue
            v_answerable = value(chain["answerable"], b, q, chain)
            for p in chain["pre"]:
                credit[p][b] += weight * v_answerable / len(chain["pre"])
                terms[p][b]["storage"] += 1
                record(p, b, q, v_answerable / len(chain["pre"]), True, weight)
            previous, previous_point = v_answerable, chain["answerable"]
            for p in chain["post"]:
                term, now = edit_term(p, b, q, chain, previous, previous_point)
                credit[p][b] += weight * term
                terms[p][b]["retention"] += 1
                record(p, b, q, term, False, weight)
                previous, previous_point = now, p
    if weighted_terms_out is not None:
        for p in range(n_actions):
            for b in range(n_branches):
                if weighted[p][b]:
                    weighted_terms_out[(p, b)] = dict(weighted[p][b])

    # Room credit (2026-10-15): the measured terms of the later ops each
    # freeing write enabled (writer_room_attribution). Kept out of the
    # discounted return below, which already is a (diluted) share of later
    # credit; the room credit is the write's own causal effect.
    room = [[None] * n_branches for _ in range(n_actions)]
    if room_credit:
        evidence = [{str(e) for e in (question.get("evidence_ids") or [])} for question in questions]
        for b in range(n_branches):
            rows = writer_room_attribution(
                [records_by_action[p][b].get("op_trace") for p in range(n_actions)],
                [weighted[p][b] for p in range(n_actions)],
                evidence,
            )
            for p in range(n_actions):
                room[p][b] = rows[p]

    # Discounted return over the branch's later measured credits, in write
    # order; the last write has no future (G_t = credit_t + gamma * G_{t+1}).
    future = [[0.0] * n_branches for _ in range(n_actions)]
    if return_gamma > 0.0:
        for b in range(n_branches):
            next_return = 0.0
            for p in range(n_actions - 1, -1, -1):
                future[p][b] = return_gamma * next_return
                next_return = credit[p][b] + future[p][b]

    # size cost (size_cost_lambda): each write's allowance and its questions
    size_cost_lambda = float(size_cost_lambda)
    size_cost_free_fill = float(size_cost_free_fill)
    allowance = [[0] * n_branches for _ in range(n_actions)]
    if size_cost_lambda > 0.0:
        for b in range(n_branches):
            budgets = [int(records_by_action[p][b].get("budget", 0) or 0) for p in range(n_actions)]
            steps = [budgets[p] - budgets[p - 1] for p in range(1, n_actions)]
            positive = sorted(step for step in steps if step > 0)
            first = positive[len(positive) // 2] if positive else 0
            for p in range(n_actions):
                step = steps[p - 1] if p > 0 else first
                allowance[p][b] = step if step > 0 else first

    rewards: list[list[float]] = []
    trainable: list[list[bool]] = []
    components: list[list[dict]] = []
    for p, session_index in enumerate(action_session_indices):
        # the credited questions' total weight (1 per question, or 1/N under a macro-averaged grouping), so the
        # cost stays in the reward's unit; the largest among the sibling branches
        size_cost_questions = max(
            sum(
                1.0 / group_sizes[credit_group_key(questions[q], by_checkpoint=by_checkpoint)]
                for q in weighted[p][b]
            )
            for b in range(n_branches)
        ) if (n_branches and size_cost_lambda > 0.0) else 0.0
        active = any(terms[p][b] for b in range(n_branches)) or any(
            room[p][b] is not None and room[p][b]["room_credit"] != 0.0 for b in range(n_branches)
        )
        action_rewards, action_trainable, action_components = [], [], []
        for b, record in enumerate(records_by_action[p]):
            if not active:
                action_rewards.append(0.0)
                action_trainable.append(False)
                action_components.append({
                    "trainable": False,
                    "reason": "no_causally_eligible_terminal_question",
                    "action_session_index": int(session_index),
                    "final_reward": 0.0,
                })
                continue
            room_row = room[p][b]
            room_value = float(room_row["room_credit"]) if room_row is not None else 0.0
            content = credit[p][b] + future[p][b] + room_value
            reward, override, charged, budget, size_penalty = _action_local_reward(
                content, record,
                size_penalty_coefficient=size_penalty_coefficient,
                invalid_penalty=invalid_penalty,
                transaction_rejected_penalty=transaction_rejected_penalty,
                apply_overrides=apply_overrides,
            )
            size_cost = 0.0
            if size_cost_lambda > 0.0 and not override and allowance[p][b] > 0:
                if size_cost_free_fill > 0.0:
                    free = size_cost_free_fill * int(record.get("budget", 0) or 0)
                    charged = max(0.0, int(record.get("n_tokens", 0)) - free) - max(
                        0.0, int(record.get("pre_memory_n_tokens", 0)) - free
                    )
                if size_cost_no_refund:
                    charged = max(0.0, float(charged))
                size_cost = size_cost_lambda * size_cost_questions * charged / allowance[p][b]
                reward -= size_cost
            action_rewards.append(float(reward))
            action_trainable.append(True)
            action_components.append({
                "trainable": True,
                "reason": override or "question_delta_credit",
                **({
                    "size_cost": float(size_cost),
                    "size_cost_lambda": size_cost_lambda,
                    "size_cost_free_fill": size_cost_free_fill,
                    "size_cost_charged_tokens": float(charged),
                    "size_cost_question_weight": float(size_cost_questions),
                    "size_cost_allowance": int(allowance[p][b]),
                } if size_cost_lambda > 0.0 else {}),
                "action_session_index": int(session_index),
                "question_delta_content_reward": float(content),
                "question_delta_own_credit": float(credit[p][b]),
                "question_delta_future_return": float(future[p][b]),
                "writer_return_gamma": return_gamma,
                "question_delta_storage_questions": int(terms[p][b]["storage"]),
                "question_delta_retention_questions": int(terms[p][b]["retention"]),
                "contract_valid": bool(record.get("contract_valid", True)),
                "transaction_rejected": bool(record.get("transaction_rejected", False)),
                "charged_memory_token_change": charged,
                "memory_budget": budget,
                "size_penalty": float(size_penalty),
                "final_reward": float(reward),
                **({
                    "question_delta_room_credit": room_value,
                    "room_frees": bool(room_row["frees_room"]),
                    "room_freed_tokens": int(room_row["freed_tokens"]),
                    "room_enabled_ops": int(room_row["enabled_ops"]),
                    "room_own_enabled_ops": int(room_row["own_enabled_ops"]),
                    "room_displaced_ops": int(room_row["displaced_ops"]),
                    "room_joint_only_ops": int(room_row["joint_only_ops"]),
                    "room_questions": int(room_row["room_questions"]),
                    "room_trace_ok": bool(room_row["trace_ok"]),
                } if room_row is not None else {}),
            })
        rewards.append(action_rewards)
        trainable.append(action_trainable)
        components.append(action_components)
    return rewards, trainable, components


def writer_credit_metrics(
    action_rewards: Sequence[Sequence[float]],
    action_trainable: Sequence[Sequence[bool]],
    action_components: Sequence[Sequence[Mapping[str, object]]],
) -> dict:
    """Episode metrics for the reward that actually trains the writer.

    ``branch_spread`` is the max-min of the trainable branches' reward at one
    action, i.e. the contrast the writer's group comparison sees; it is
    reported for the first action (shared starting memory) and for later
    actions (diverged branches) separately.
    """
    values = [
        float(r) for row_r, row_t in zip(action_rewards, action_trainable)
        for r, t in zip(row_r, row_t) if t
    ]
    total = sum(len(row) for row in action_trainable)
    out = {
        "memsp/writer_credit/trainable_frac": (len(values) / total) if total else 0.0,
    }
    if values:
        mean = sum(values) / len(values)
        out["memsp/writer_credit/reward_mean"] = mean
        out["memsp/writer_credit/reward_std"] = (
            sum((v - mean) ** 2 for v in values) / len(values)
        ) ** 0.5
        out["memsp/writer_credit/reward_min"] = min(values)
        out["memsp/writer_credit/reward_max"] = max(values)
    first, later = [], []
    for action, (row_r, row_t) in enumerate(zip(action_rewards, action_trainable)):
        kept = [float(r) for r, t in zip(row_r, row_t) if t]
        if len(kept) >= 2:
            (first if action == 0 else later).append(max(kept) - min(kept))
    if first:
        out["memsp/writer_credit/branch_spread_first_action"] = sum(first) / len(first)
    if later:
        out["memsp/writer_credit/branch_spread_later_actions"] = sum(later) / len(later)
    for key in (
        "terminal_content_reward", "potential_content_reward",
        "potential_mean_after", "potential_mean_delta",
        "potential_positive_delta_frac", "potential_negative_delta_frac",
    ):
        vals = [
            float(c[key]) for row in action_components for c in row
            if c.get("trainable") and key in c
        ]
        if vals:
            out[f"memsp/writer_credit/{key}"] = sum(vals) / len(vals)
    # 2026-10-15 (ms22 m1 over-citing: 1.2 -> 5.3 cited turns per op at steps
    # 17-20): questions a write touched, i.e. is credited on. Storage touches
    # follow the written session; retention touches follow the citations of
    # the entries the write edited, so they grow when edited entries cite more.
    touched = [
        (int(c["question_delta_storage_questions"]), int(c["question_delta_retention_questions"]))
        for row in action_components for c in row
        if c.get("trainable") and "question_delta_storage_questions" in c
    ]
    if touched:
        out["memsp/writer_credit/touched_questions_per_write"] = sum(s + r for s, r in touched) / len(touched)
        out["memsp/writer_credit/retention_questions_per_write"] = sum(r for _s, r in touched) / len(touched)
    # question_delta return (2026-10-13): own measured credit vs the discounted
    # future term, both centred across the position's trainable branches (what
    # the group baseline leaves). abs_share = |future| / (|own| + |future|);
    # corr = Pearson correlation of own and future across the rows.
    own_c, future_c = [], []
    for row_c, row_t in zip(action_components, action_trainable):
        kept = [c for c, t in zip(row_c, row_t) if t and "question_delta_future_return" in c]
        if len(kept) < 2:
            continue
        owns = [float(c["question_delta_own_credit"]) for c in kept]
        futures = [float(c["question_delta_future_return"]) for c in kept]
        own_c.extend(o - sum(owns) / len(owns) for o in owns)
        future_c.extend(f - sum(futures) / len(futures) for f in futures)
    if own_c:
        mass = sum(abs(o) for o in own_c) + sum(abs(f) for f in future_c)
        out["memsp/writer_credit/future_return_abs_share"] = (
            sum(abs(f) for f in future_c) / mass if mass > 0 else 0.0
        )
        o_arr, f_arr = np.asarray(own_c), np.asarray(future_c)
        if len(own_c) >= 2 and o_arr.std() > 1e-9 and f_arr.std() > 1e-9:
            out["memsp/writer_credit/future_return_corr"] = float(np.corrcoef(o_arr, f_arr)[0, 1])
    out.update(writer_room_credit_metrics(action_trainable, action_components))
    return out


def writer_room_credit_metrics(
    action_trainable: Sequence[Sequence[bool]],
    action_components: Sequence[Sequence[Mapping[str, object]]],
) -> dict:
    """Room-credit metrics of one episode (2026-10-15; empty when the room credit is off).

    Counts over trainable writes: ``room_freeing_writes`` (an applied DELETE
    or shortening UPDATE), ``room_credited_writes`` (room credit != 0),
    ``room_enabled_ops`` (later ops the freed tokens enabled),
    ``room_own_enabled_ops`` (enabled inside the freeing write itself, already
    its own credit), ``room_displaced_ops`` (refused in reality, applied in the
    counterfactual: never valued), ``room_questions`` ((enabled op, question)
    pairs credited: grows if enabled entries cite more), ``room_joint_only_ops`` and
    ``room_trace_missing_rows`` (no exact op trace: no room credit). Centred
    across the position's trainable branches like the group baseline:
    ``room_credit_abs_share`` = |room| / (|own| + |future| + |room|), and the
    freeing writes' content credit without (``room_freeing_credit_before_mean``)
    and with (``..._after_mean``) the room term, plus ``room_freeing_sign_flips_up``
    (centred credit <= 0 without, > 0 with).
    """
    rows = [
        [c for c, t in zip(row_c, row_t) if t and "question_delta_room_credit" in c]
        for row_c, row_t in zip(action_components, action_trainable)
    ]
    if not any(rows):
        return {}
    prefix = "memsp/writer_credit/"
    out = {
        f"{prefix}room_freeing_writes": float(sum(bool(c["room_frees"]) for row in rows for c in row)),
        f"{prefix}room_credited_writes": float(sum(
            float(c["question_delta_room_credit"]) != 0.0 for row in rows for c in row
        )),
        f"{prefix}room_trace_missing_rows": float(sum(not c["room_trace_ok"] for row in rows for c in row)),
    }
    for key in ("enabled_ops", "own_enabled_ops", "displaced_ops", "joint_only_ops", "questions"):
        out[f"{prefix}room_{key}"] = float(sum(int(c[f"room_{key}"]) for row in rows for c in row))
    mass = {"own": 0.0, "future": 0.0, "room": 0.0}
    before, after = [], []
    flips = 0
    for kept in rows:
        if len(kept) < 2:
            continue

        def centred(values):
            mean = sum(values) / len(values)
            return [v - mean for v in values]
        room = [float(c["question_delta_room_credit"]) for c in kept]
        with_room = [float(c["question_delta_content_reward"]) for c in kept]
        without = [w - r for w, r in zip(with_room, room)]
        for name, values in (
            ("own", [float(c["question_delta_own_credit"]) for c in kept]),
            ("future", [float(c["question_delta_future_return"]) for c in kept]),
            ("room", room),
        ):
            mass[name] += sum(abs(v) for v in centred(values))
        for c, b, a in zip(kept, centred(without), centred(with_room)):
            if c["room_frees"]:
                before.append(b)
                after.append(a)
                flips += int(b <= 0.0 < a)
    total = sum(mass.values())
    out[f"{prefix}room_credit_abs_share"] = mass["room"] / total if total > 0 else 0.0
    if before:
        out[f"{prefix}room_freeing_credit_before_mean"] = sum(before) / len(before)
        out[f"{prefix}room_freeing_credit_after_mean"] = sum(after) / len(after)
        out[f"{prefix}room_freeing_sign_flips_up"] = float(flips)
    return out


def _entry_text(entry: Mapping[str, object]) -> str:
    return str(entry.get("fact") or entry.get("text") or "")


def write_frees_room(
    record: Mapping[str, object],
    pre_entries: Sequence[Mapping[str, object]],
) -> bool:
    """Whether a write deleted an entry or shortened one it updated (2026-10-13).

    Uses the applied ``op_kinds`` when the record carries them (DELETE), and
    the entries before/after the write: an id present before and missing after
    is a delete; the same id whose text has fewer whitespace tokens after the
    write is a shortening UPDATE.
    """
    kinds = record.get("op_kinds") or {}
    if int(kinds.get("delete", 0) or 0) > 0:
        return True
    before = {str(e.get("id")): _entry_text(e) for e in pre_entries or [] if isinstance(e, Mapping)}
    after = {str(e.get("id")): _entry_text(e) for e in record.get("entries") or [] if isinstance(e, Mapping)}
    if set(before) - set(after):
        return True
    return any(
        len(after[i].split()) < len(before[i].split()) for i in set(before) & set(after)
    )


WRITER_ADV_NORMS = ("batch_std", "group_std", "none")
WRITER_ADV_METRIC_PREFIX = "memsp/writer_credit/"


def robust_writer_advantages(
    raw: Sequence[float],
    *,
    norm: str,
    clip: float,
    winsor_fraction: float = 0.01,
) -> tuple[list[float], dict[str, float]]:
    """Scale and bound one writer batch's per-row advantages.

    2026-10-13 (ac3, budget 0.18): ``question_delta`` credit is a sum over the
    exam questions a write touched, so one write that deleted many cited
    entries scored -22.75 while the rest of the batch sat within +-1. Under
    ``batch_std`` that single row set the std and shrank every other write's
    advantage toward 0 for the step; the normalized advantage itself had no
    bound. This keeps what is rewarded and makes the normalization robust:

    * ``batch_std``: divide by the std of the rewards after winsorizing at the
      1st/99th percentiles (rank-based, at least one value per tail, so one
      outlier never sets the scale). Batches with fewer than four rows use
      the plain std (nothing to winsorize).
    * ``group_std`` / ``none``: no scaling here (GRPO's per-group std or the
      raw centred value is already in ``raw``).
    * every mode: clip to ``[-clip, clip]``; ``clip <= 0`` disables the clip.

    A row with zero raw value stays exactly zero. Returns the advantages and
    the ``memsp/writer_credit/`` metrics (``scale_robust`` is the divisor
    actually used under ``batch_std``; ``scale_plain`` the std that
    ``batch_std`` used before).
    """
    if norm not in WRITER_ADV_NORMS:
        raise ValueError(f"writer_adv_norm must be one of {WRITER_ADV_NORMS}, got {norm!r}")
    values = np.asarray([float(v) for v in raw], dtype=np.float64)
    n = int(values.size)
    scale_plain = float(values.std()) if n > 1 else 0.0
    scale_robust = scale_plain
    if n >= 4:
        ordered = np.sort(values)
        tail = max(1, int(winsor_fraction * n))
        low, high = ordered[tail], ordered[n - 1 - tail]
        scale_robust = float(np.clip(values, low, high).std())
    out = values.copy()
    if norm == "batch_std" and scale_robust > 1e-6:
        out = out / scale_robust
    clipped = 0
    if clip > 0:
        clipped = int((np.abs(out) > clip).sum())
        out = np.clip(out, -clip, clip)
    metrics = {
        f"{WRITER_ADV_METRIC_PREFIX}adv_clipped_frac": (clipped / n) if n else 0.0,
        f"{WRITER_ADV_METRIC_PREFIX}raw_abs_max": float(np.abs(values).max()) if n else 0.0,
        f"{WRITER_ADV_METRIC_PREFIX}scale_robust": scale_robust,
        f"{WRITER_ADV_METRIC_PREFIX}scale_plain": scale_plain,
    }
    return out.tolist(), metrics


def writer_op_token_advantages(rows, residual, mask, *, norm: str, scale: float, clip: float):
    """Per-token writer advantages under per-operation credit (2026-10-18, memsp.writer_op_credit).

    ``rows``: each row's raw centred sequence advantage (the masked token mean of the GRPO
    advantage, as ``robust_writer_advantages`` gets it); ``residual``: the per-token op residual
    (``writer_op_credit.writer_op_residual_rows``, raw units, 0 off op tokens); ``scale``: the
    divisor ``robust_writer_advantages`` used for the rows (``scale_robust``), applied under
    ``batch_std`` exactly as there, so the sequence part of every token is the row's advantage of
    today; then the per-token clip. Returns the advantages and ``memsp/writer_credit/op_*`` metrics
    (the share of op tokens whose final advantage sign differs from their row's).
    """
    import torch

    mask = mask.to(residual.dtype)
    total = rows.to(residual.dtype).unsqueeze(-1) + residual
    if norm == "batch_std" and scale > 1e-6:
        total = total / scale
        sequence = rows.to(residual.dtype) / scale
    else:
        sequence = rows.to(residual.dtype)
    if clip > 0:
        total = total.clamp(-clip, clip)
        sequence = sequence.clamp(-clip, clip)
    out = total * mask
    op_tokens = (residual != 0) & (mask > 0)
    seq = sequence.unsqueeze(-1).expand_as(out)
    flipped = op_tokens & (torch.sign(out) != torch.sign(seq))
    n_op = int(op_tokens.sum().item())
    metrics = {
        f"{WRITER_ADV_METRIC_PREFIX}op_update_tokens": float(n_op),
        f"{WRITER_ADV_METRIC_PREFIX}op_update_sign_differs_share": (
            float(flipped.sum().item()) / n_op if n_op else 0.0
        ),
    }
    return out, metrics


WRITER_MEMORY_BUCKETS = (("lt25", 0, 24), ("25_74", 25, 74), ("75_124", 75, 124), ("125p", 125, 10**9))


def writer_only_exam_metrics(
    questions: Sequence[Mapping[str, object]],
    final_entries_by_branch: Sequence[Sequence[Mapping[str, object]]],
    start_index: int,
) -> dict:
    """Solver-independent writer metric on the training exam (2026-10-11).

    For the questions about sessions written in this episode, whether each
    branch's final memory still holds the gold answer: the best-window token F1
    of any entry (validation's ``span_oracle_bank_f1``) and the gold-token recall
    (``gold_token_recall_bank``). Hundreds of questions per step, where
    validation has two conversations (+-0.05): the most direct "is the writer
    learning" curve, and unaffected by solver errors (gold present in memory
    ~80% while ~52% are answered).
    """
    from quarl.memsp.scoring import best_span_token_f1, token_recall_in_texts

    span = recall = 0.0
    n = 0
    for entries in final_entries_by_branch:
        texts = [str(entry.get("fact") or entry.get("text") or "") for entry in entries or []]
        for question in questions:
            if int(question.get("first_evidence_session_index", -1)) < int(start_index):
                continue
            gold = str(question.get("a") or "")
            span += best_span_token_f1(texts, gold)
            recall += token_recall_in_texts(texts, gold)
            n += 1
    if not n:
        return {}
    return {
        "memsp/writer_only/exam_gold_span_f1": span / n,
        "memsp/writer_only/exam_gold_recall": recall / n,
        "memsp/writer_only/exam_questions": float(n),
    }


def writer_credit_placement_metrics(
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    action_rewards: Sequence[Sequence[float]],
    action_trainable: Sequence[Sequence[bool]],
    initial_entries: Sequence[object],
) -> dict:
    """Where the writer's group-centred credit lands, and whether it is per write (2026-10-10).

    Run d put 37% of the writer gradient on the first 20% of episode positions
    (memories of ~15 entries) and 12% on the last 20% (~137 entries), and 79% of
    a branch's writes shared one advantage sign. ``abs_share_mem_*`` is the
    share of |credit - action mean| by entries in the memory before the write;
    ``branch_sign_majority`` the mean share of a branch's non-zero centred
    credits that have its majority sign (0.5-0.6 when writes are judged on
    their own, near 1 when a branch's fate is copied onto all of them).
    """
    mass = {name: 0.0 for name, _lo, _hi in WRITER_MEMORY_BUCKETS}
    signs: dict[int, list[int]] = defaultdict(list)
    freeing: list[float] = []  # centred credit of writes with a DELETE or a shortening UPDATE
    for action, (records, row_r, row_t) in enumerate(zip(records_by_action, action_rewards, action_trainable)):
        kept = [float(r) for r, t in zip(row_r, row_t) if t]
        if len(kept) < 2:
            continue
        mean = sum(kept) / len(kept)
        for branch, (record, r, t) in enumerate(zip(records, row_r, row_t)):
            if not t:
                continue
            centred = float(r) - mean
            pre_entries = (
                records_by_action[action - 1][branch].get("entries") if action > 0 else initial_entries
            ) or []
            before = len(pre_entries)
            for name, lo, hi in WRITER_MEMORY_BUCKETS:
                if lo <= before <= hi:
                    mass[name] += abs(centred)
            if abs(centred) > 1e-9:
                signs[branch].append(1 if centred > 0 else -1)
            if write_frees_room(record, pre_entries):
                freeing.append(centred)
    out = {}
    total = sum(mass.values())
    if total > 0:
        out.update({f"memsp/writer_credit/abs_share_mem_{name}": value / total for name, value in mass.items()})
    majorities = [
        max(s.count(1), s.count(-1)) / len(s) for s in signs.values() if len(s) >= 2
    ]
    if majorities:
        out["memsp/writer_credit/branch_sign_majority"] = sum(majorities) / len(majorities)
    if freeing:
        # 2026-10-13: consolidation credit (ms20 ac3 measured -1.47 before the return)
        out["memsp/writer_credit/delete_write_credit_mean"] = sum(freeing) / len(freeing)
        out["memsp/writer_credit/delete_write_rows"] = float(len(freeing))
    out.update(written_entry_citation_metrics(records_by_action, initial_entries))
    return out


def written_entry_citation_metrics(
    records_by_action: Sequence[Sequence[Mapping[str, object]]],
    initial_entries: Sequence[object],
) -> dict:
    """Turns cited per entry a write added or rewrote, over every write (2026-10-15).

    An entry is written by a write when its id is new or its text or cited
    turns changed. ms22 m1 went from 1.2 to 5.3 cited turns per op at steps
    17-20 (one validation UPDATE cited 27 turns, some holding facts no entry
    has), while m2/m3 stayed at ~1.2. Question touches, and so the credit,
    follow those citations: this makes the drift visible.
    """
    spans_per_entry: list[int] = []
    for action, records in enumerate(records_by_action):
        for branch, record in enumerate(records):
            pre_entries = (
                records_by_action[action - 1][branch].get("entries") if action > 0 else initial_entries
            ) or []
            before = {
                str(e.get("id")): (_entry_text(e), tuple(e.get("source_span_ids") or []))
                for e in pre_entries if isinstance(e, Mapping)
            }
            for entry in record.get("entries") or []:
                if not isinstance(entry, Mapping):
                    continue
                spans = tuple(entry.get("source_span_ids") or [])
                if before.get(str(entry.get("id"))) != (_entry_text(entry), spans):
                    spans_per_entry.append(len(spans))
    if not spans_per_entry:
        return {}
    return {
        "memsp/writer_data/cited_turns_per_written_entry": sum(spans_per_entry) / len(spans_per_entry),
        "memsp/writer_data/written_entries_citing_3plus_share": (
            sum(n >= 3 for n in spans_per_entry) / len(spans_per_entry)
        ),
        "memsp/writer_data/written_entries": float(len(spans_per_entry)),
    }


def flatten_action_major(rows: Iterable[Iterable[object]]) -> list:
    """Flatten ``[action][branch]`` while preserving trainer row order."""
    return [value for action in rows for value in action]


EXAM_AGE_BUCKETS = (
    ("d0", 0, 0),
    ("d1_2", 1, 2),
    ("d3_5", 3, 5),
    ("d6_10", 6, 10),
    ("d11p", 11, 10**9),
)
EXAM_AGE_PREFIXES = ("memsp/exam_age", "memsp/exam_horizon")


def exam_age_bucket(question: Mapping[str, object]) -> str:
    """Bucket of the oldest cited evidence's age at the exam (in sessions)."""
    age = int(question["evaluation_session_index"]) - int(
        question["first_evidence_session_index"]
    )
    if age < 0:
        raise ValueError(f"question evaluated before its first evidence: age {age}")
    for name, lo, hi in EXAM_AGE_BUCKETS:
        if lo <= age <= hi:
            return name
    raise AssertionError("unreachable")


def exam_age_metrics(
    questions: Sequence[Mapping[str, object]],
    answer_scores_by_branch: Sequence[Sequence[float]],
    credit_scores_by_branch: Sequence[Sequence[float]],
    horizon: int,
) -> dict:
    """Additive (count, sum) exam metrics by evidence age, qtype and horizon.

    The training analogue of validation's evidence-age breakdown (validation is
    64% about facts 10+ sessions old). ``answer`` is the solver's exam answer
    reward; ``credit`` the writer's grounding-blended exam score. Means are
    formed once per step from the summed counts (see
    ``finalize_exam_age_metrics``), so episodes are population-weighted.
    """
    sums: dict = {}

    def add(prefix: str, answer: float, credit: float) -> None:
        sums[f"{prefix}/n"] = sums.get(f"{prefix}/n", 0.0) + 1.0
        sums[f"{prefix}/answer_sum"] = sums.get(f"{prefix}/answer_sum", 0.0) + answer
        sums[f"{prefix}/credit_sum"] = sums.get(f"{prefix}/credit_sum", 0.0) + credit

    if len(answer_scores_by_branch) != len(credit_scores_by_branch):
        raise ValueError("answer/credit branch counts differ")
    for answers, credits in zip(answer_scores_by_branch, credit_scores_by_branch):
        if not (len(answers) == len(credits) == len(questions)):
            raise ValueError("exam scores do not align with questions")
        for question, answer, credit in zip(questions, answers, credits):
            bucket = exam_age_bucket(question)
            qtype = str(question.get("qtype") or "unknown")
            add(f"memsp/exam_age/{bucket}", float(answer), float(credit))
            add(f"memsp/exam_age_{qtype}/{bucket}", float(answer), float(credit))
            add(f"memsp/exam_horizon/h{int(horizon)}", float(answer), float(credit))
    return sums


def finalize_exam_age_metrics(result: dict) -> dict:
    """Turn summed (n, *_sum) pairs into ``answer_mean``/``credit_mean``."""
    out = dict(result)
    for key, n in result.items():
        if not (key.startswith(EXAM_AGE_PREFIXES) and key.endswith("/n")):
            continue
        prefix = key[: -len("/n")]
        if n > 0:
            for name in ("answer", "credit"):
                total = result.get(f"{prefix}/{name}_sum")
                if total is not None:
                    out[f"{prefix}/{name}_mean"] = total / n
    return out


def proposer_context_indices(
    n_sessions: int,
    *,
    context_size: int,
    writer_start: int,
    in_episode_min_fraction: float,
    qtype: str,
    anchor_final_for_multihop: bool,
    rng: random.Random,
) -> list[int]:
    """Complete sessions shown to one checkpoint-exam proposer slot.

    ``n_sessions`` raw sessions (0..checkpoint) exist; the episode's writer
    processed ``writer_start..checkpoint``. For a bounded suffix at least
    ``ceil(in_episode_min_fraction * context_size)`` slots are sessions the
    writer actually processed, so most questions can be acquired or damaged
    by a write that is credited for them; the rest are drawn uniformly from
    every remaining session. ``in_episode_min_fraction >= 1`` shows only the
    episode's own sessions: the exam examines this episode's writes. A
    full-prefix episode (``writer_start == 0``) samples uniformly.

    Multi-hop slots always hold at least two sessions and are anchored to the
    checkpoint's final session only when ``anchor_final_for_multihop``.
    """
    import math

    if n_sessions < 1:
        raise ValueError("proposer context needs at least one session")
    size = max(1, min(int(n_sessions), int(context_size)))
    writer_start = max(0, min(int(writer_start), n_sessions - 1))
    in_episode = list(range(writer_start, n_sessions))
    prefix = list(range(0, writer_start))
    rng.shuffle(in_episode)
    rng.shuffle(prefix)
    if writer_start == 0:
        selected = in_episode[:size]
    elif float(in_episode_min_fraction) >= 1.0:
        # The exam examines this episode's own writes only.
        selected = in_episode[:size]
    else:
        need = min(len(in_episode), int(math.ceil(float(in_episode_min_fraction) * size)))
        selected = in_episode[:need]
        rest = in_episode[need:] + prefix
        rng.shuffle(rest)
        selected += rest[: size - len(selected)]
    final = n_sessions - 1
    if qtype == "multi_hop":
        if anchor_final_for_multihop and final not in selected:
            replaceable = [i for i in selected if i < writer_start] or selected
            selected[selected.index(replaceable[-1])] = final
        if len(set(selected)) < 2 and n_sessions >= 2:
            selected.append(next(i for i in range(n_sessions) if i not in selected))
    return sorted(set(selected))
