"""Split self-judge votes make an exam question ungradable (2026-11-02, ledger 410-411).

The proposer's reward is 4s(1-s), s = share of the solver's answers the self-judge marks correct. On
essay-length golds the self-judge is near chance, so s ~ .5 and the proposer is paid near the maximum: on c63
the accepted single-hop gold answers grew from a median 4 words to 65 by step 17, and the solver and writer then
trained on those noisy labels. Averaging the votes or requiring them to agree (``self_judge_aggregate``) does not
fix it: a coin-flip judge still gives s ~ .25 under unanimity, reward .75.

``memsp.self_judge_ungradable_split`` (needs ``self_judge_votes >= 2``): a judged answer whose votes disagree
is UNGRADABLE, and an exam question with any ungradable answer (in any writer branch) is UNGRADABLE. Such a
question is

* for the proposer, a question rejected by a gate (``reject_stage = "judge_ungradable"``: the invalid-candidate
  value, trainable, as every gate rejection);
* for the solver, a question whose rows take no update (dropped from the solver's update rows, as the
  trainer's other excluded groups are);
* for the writer, a question that never existed: it is removed from the exam before any writer credit (probe
  plan, question_delta / terminal / potential credit, critic targets) is built.

No prompt of any role changes. These helpers are model-free so the rules are unit-tested without Ray/verl.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import numpy as np

UNGRADABLE_STAGE = "judge_ungradable"
METRIC_PREFIX = "memsp/judge_split"


def require_split_config(enabled: bool, votes: int, answer_reward_metric: str) -> None:
    """Refuse a configuration under which the split could never fire (it would be silently inert)."""
    if not enabled:
        return
    if int(votes) < 2:
        raise ValueError(
            "memsp.self_judge_ungradable_split needs memsp.self_judge_votes >= 2 "
            f"(got {int(votes)}): one vote can never disagree with itself"
        )
    if str(answer_reward_metric) != "self_judge":
        raise ValueError(
            "memsp.self_judge_ungradable_split needs memsp.answer_reward_metric=self_judge "
            f"(got {answer_reward_metric!r}): only the self-judge samples several votes"
        )


def votes_disagree(votes: Optional[Sequence[float]]) -> bool:
    """True when an answer's sampled self-judge votes are not all the same verdict."""
    if not votes or len(votes) < 2:
        return False
    values = [float(v) for v in votes]
    return max(values) - min(values) > 1e-9


UNGRADABLE_RULES = ("any", "majority")


def ungradable_question_indices(
    solver_extras: Iterable[Mapping[str, object]], rule: str = "any",
) -> Set[int]:
    """Exam question indices (``q_idx``) that are ungradable.

    ``any`` (v66): at least one ungradable answer in any writer branch.
    ``majority`` (2026-11-06, ledger 432-433): more than half of the question's judged answers (all branches) are
    ungradable. Under ``any`` 12-21% of qg67 questions went although only ~4% of answers split: a question has ~12
    answers, and one split in twelve is judge noise on that answer, not an ungradable question. An essay gold that
    the judge grades at chance still splits most of its answers and stays ungradable.
    """
    if rule not in UNGRADABLE_RULES:
        raise ValueError(f"ungradable rule must be one of {UNGRADABLE_RULES}, got {rule!r}")
    split: Dict[int, int] = defaultdict(int)
    judged: Dict[int, int] = defaultdict(int)
    for extra in solver_extras:
        q = int(extra["q_idx"])
        if extra.get("solver_judge_votes"):
            judged[q] += 1
        if bool(extra.get("solver_judge_ungradable", False)):
            split[q] += 1
    if rule == "any":
        return {q for q, n in split.items() if n > 0}
    return {q for q, n in split.items() if 2 * n > max(judged[q], n)}


def split_answer_rows(solver_extras: Sequence[Mapping[str, object]]) -> Set[int]:
    """Row indices of the answers whose own votes split (ungradable answers, any question)."""
    return {k for k, extra in enumerate(solver_extras) if bool(extra.get("solver_judge_ungradable", False))}


def drop_split_answer_rows(rows: Sequence[int], solver_extras: Sequence[Mapping[str, object]]) -> List[int]:
    """The solver update rows left after removing every answer whose votes split (rule ``majority``)."""
    split = split_answer_rows(solver_extras)
    return [k for k in rows if k not in split]


def mark_ungradable_candidates(
    candidates: Sequence[MutableMapping[str, object]],
    questions: Sequence[MutableMapping[str, object]],
    ungradable: Iterable[int],
) -> List[int]:
    """Turn the proposer candidates behind ungradable questions into gate rejections.

    The candidate becomes ``valid = False`` with ``reject_stage = "judge_ungradable"``, so the proposer reward
    gives it the invalid-candidate value and the funnel counts it as ``reject_judge_ungradable``.
    ``judge_ungradable`` marks the candidate (and its exam question) for artifacts. Returns the candidate
    indices changed.
    """
    marked: List[int] = []
    for q_index in sorted(set(int(q) for q in ungradable)):
        if not 0 <= q_index < len(questions):
            raise IndexError(f"ungradable question {q_index} outside the exam's {len(questions)} questions")
        question = questions[q_index]
        question["judge_ungradable"] = True
        k = question.get("_prop_k")
        if k is None:
            continue
        k = int(k)
        rec = candidates[k]
        rec["judge_ungradable"] = True
        rec["gate_valid_before_judge"] = bool(rec.get("valid", False))
        rec["valid"] = False
        rec["reject_stage"] = UNGRADABLE_STAGE
        marked.append(k)
    return marked


def drop_ungradable_solver_rows(
    rows: Sequence[int], solver_extras: Sequence[Mapping[str, object]], ungradable: Iterable[int],
) -> List[int]:
    """The solver update rows left after removing every row of an ungradable question (all branches)."""
    ungradable = set(int(q) for q in ungradable)
    if not ungradable:
        return list(rows)
    return [k for k in rows if int(solver_extras[k]["q_idx"]) not in ungradable]


def gradable_question_indices(n_questions: int, ungradable: Iterable[int]) -> List[int]:
    """Indices of an exam's questions that may enter writer credit, in exam order."""
    ungradable = set(int(q) for q in ungradable)
    return [j for j in range(int(n_questions)) if j not in ungradable]


def drop_ungradable_exam_questions(
    questions: Sequence[dict],
    scores_by_branch: Sequence[Sequence[float]],
    ungradable: Iterable[int],
) -> Tuple[List[dict], List[List[float]]]:
    """One exam's questions and per-branch writer scores without its ungradable questions.

    The writer credit (``question_touches`` / ``question_delta_probe_plan`` / the ``writer_action_*_rewards``)
    is built from the filtered lists, so an ungradable question contributes to no write's credit.
    """
    keep = gradable_question_indices(len(questions), ungradable)
    return (
        [questions[j] for j in keep],
        [[float(branch[j]) for j in keep] for branch in scores_by_branch],
    )


class JudgeSplitStats:
    """Per-step pooled self-judge split statistics, split by question kind (metrics only).

    ``add_exam`` takes one exam's gate-accepted questions, its judged solver rows and the ungradable
    question indices. Counts are pooled over every exam of every episode of the step (a median of
    medians would not be the step's median).
    """

    def __init__(self) -> None:
        self.answers: Dict[str, int] = defaultdict(int)
        self.answers_ungradable: Dict[str, int] = defaultdict(int)
        self.questions: Dict[str, int] = defaultdict(int)
        self.questions_ungradable: Dict[str, int] = defaultdict(int)
        self.gold_words: Dict[str, List[int]] = defaultdict(list)

    def add_exam(
        self,
        questions: Sequence[Mapping[str, object]],
        solver_extras: Sequence[Mapping[str, object]],
        ungradable: Iterable[int],
    ) -> None:
        ungradable = set(int(q) for q in ungradable)

        def kind(j: int) -> str:
            return str(questions[j].get("qtype") or "unknown") if 0 <= j < len(questions) else "unknown"

        judged_questions: Set[int] = set()
        for extra in solver_extras:
            if not extra.get("solver_judge_votes"):
                continue  # no verdict was sampled (no parsable answer)
            j = int(extra["q_idx"])
            judged_questions.add(j)
            self.answers[kind(j)] += 1
            if bool(extra.get("solver_judge_ungradable", False)):
                self.answers_ungradable[kind(j)] += 1
        for j in judged_questions:
            self.questions[kind(j)] += 1
            if j in ungradable:
                self.questions_ungradable[kind(j)] += 1
        for question in questions:
            self.gold_words[str(question.get("qtype") or "unknown")].append(len(str(question.get("a") or "").split()))

    def merge(self, other: "JudgeSplitStats") -> None:
        for mine, theirs in (
            (self.answers, other.answers), (self.answers_ungradable, other.answers_ungradable),
            (self.questions, other.questions), (self.questions_ungradable, other.questions_ungradable),
        ):
            for key, value in theirs.items():
                mine[key] += value
        for key, values in other.gold_words.items():
            self.gold_words[key].extend(values)

    def metrics(self, prefix: str = METRIC_PREFIX) -> Dict[str, float]:
        out: Dict[str, float] = {}
        kinds = sorted(set(self.answers) | set(self.questions) | set(self.gold_words))
        scopes: List[Tuple[str, Iterable[str]]] = [("", kinds)] + [(f"_{kind}", [kind]) for kind in kinds]
        for suffix, members in scopes:
            members = list(members)
            answers = sum(self.answers.get(m, 0) for m in members)
            questions = sum(self.questions.get(m, 0) for m in members)
            words = [w for m in members for w in self.gold_words.get(m, [])]
            out[f"{prefix}/judged_answer_count{suffix}"] = float(answers)
            out[f"{prefix}/judged_question_count{suffix}"] = float(questions)
            if answers:
                out[f"{prefix}/answer_ungradable_share{suffix}"] = float(
                    sum(self.answers_ungradable.get(m, 0) for m in members) / answers
                )
            if questions:
                out[f"{prefix}/question_ungradable_share{suffix}"] = float(
                    sum(self.questions_ungradable.get(m, 0) for m in members) / questions
                )
            if words:
                out[f"{prefix}/accepted_gold_words_median{suffix}"] = float(np.median(words))
        return out
