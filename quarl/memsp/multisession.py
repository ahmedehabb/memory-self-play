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


def exam_session_indices(
    n_sessions: int, *, intermediate_exams: int, seed: int
) -> list[int]:
    """Choose delayed evaluation checkpoints and always include the terminal one.

    Session zero is not an intermediate checkpoint because that would recreate
    the retired one-session objective.  Sampling is without replacement and is
    deterministic for the episode seed.  For short episodes the available
    checkpoints are used rather than duplicating an exam.
    """
    if n_sessions < 2:
        return []
    if intermediate_exams < 0:
        raise ValueError("intermediate_exams must be non-negative")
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
) -> float | None:
    """Terminal content return for one action, balanced across qtypes.

    ``None`` means no terminal question can causally score this action.  The
    trainer excludes such a row from the writer actor loss instead of letting
    KL/entropy create a hidden update with no task reward.
    """
    if len(questions) != len(terminal_scores):
        raise ValueError("terminal question/score lengths differ")
    by_type: dict[tuple[int, str], list[float]] = defaultdict(list)
    for q_index in causal_question_indices(questions, action_session_index):
        question = questions[q_index]
        qtype = str(question.get("qtype") or "unknown")
        checkpoint = int(question.get(
            "evaluation_session_index", question["terminal_session_index"]
        ))
        by_type[(checkpoint, qtype)].append(float(terminal_scores[q_index]))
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
) -> tuple[list[list[float]], list[list[bool]], list[list[dict]]]:
    """Place final-memory returns on every causally eligible writer action.

    A branch's final question scores are Monte-Carlo returns for its complete
    memory trajectory.  Action-local syntax, transaction, and memory-growth
    costs remain local.  The function does not invent credit for actions before
    a question's earliest evidence session.
    """
    if len(records_by_action) != len(action_session_indices):
        raise ValueError("writer records do not align with action sessions")
    n_branches = len(terminal_scores_by_branch)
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
        for branch_index, record in enumerate(records):
            content = type_balanced_terminal_content(
                questions,
                terminal_scores_by_branch[branch_index],
                session_index,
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
            if (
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
                "charged_memory_token_change": charged_tokens,
                "memory_budget": budget,
                "size_penalty": float(size_penalty),
                "final_reward": float(reward),
            })
        rewards.append(action_rewards)
        trainable.append(action_trainable)
        components.append(action_components)
    return rewards, trainable, components


def flatten_action_major(rows: Iterable[Iterable[object]]) -> list:
    """Flatten ``[action][branch]`` while preserving trainer row order."""
    return [value for action in rows for value in action]
