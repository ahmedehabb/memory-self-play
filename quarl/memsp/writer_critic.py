"""Memory-value critic for the multi-session writer (2026-10-11).

The writer's state is the memory before a write ``M_{t-1}`` plus the session
it writes ``S_t`` (and the remaining writes / budget use); its action is the
memory operations. The critic learns the VALUE OF THE MEMORY: for every exam
question q of the episode (all of them, also those about sessions not written
yet), the final exam score q will get from this state on:

    V_q(s_t) ~= E[score_q at the exam | s_t]

The exam is privileged critic input (sampled from the raw conversation before
any write, never shown to the writer); its questions only measure the memory,
fact by fact, and their sum is the memory's value. The question blocks are laid
out after the prompt in veRL's "response" region; the scalar value head is read
at the last token of each block and trained there on the branch's realized
exam score (rows at every write, plus the memory at the exam).

Writer credit (``memory_value_advantages``): measured credit plus one-step
memory-value differences. The facts a write touched get their measured
question_delta credit; every other fact gets the critic's one-step change
V_q(after) - V_q(before), the only estimate of what a write did to facts it did
not touch (crowding, interference, room for future sessions). This is a hybrid,
not a TD(lambda) recurrence: consecutive critic-only steps of a fact telescope
exactly (a predicted loss is attributed once); a touched step replaces the
learned difference by the measurement, so the hybrid sum along a branch is not
the critic's endpoint difference.

Is the critic term informative? ``memory_value_check_metrics`` (2026-10-11
review): correlation and slope of the final centred outcome on the centred
one-step change. Neither shares a term with the change (corr(TD, y - V(before))
was 0.5 for a useless critic; a paired MSE gain rewards a noisy V(before) next
to a flat V(after)).

Removed 2026-10-11 (wrong value objects): per-question GAE from the value BEFORE
a write (actor_critic / critic_difference: blind to the write, ranked branches
at chance) and critic_td's future-change target (zero once a fact is stored, so
it never learned memory quality).

This module is model-free apart from tensor assembly; the trainer owns
tokenization and the worker calls.
"""

from __future__ import annotations

from collections import defaultdict, deque
import re
import random
from typing import Iterable, Mapping, Sequence

import numpy as np


_OVERRIDE_REASONS = ("invalid_contract_override", "transaction_rejected_override")


def critic_question_sort_key(question: Mapping[str, object]) -> tuple:
    """Stable block order: exam checkpoint, first evidence, question index.

    The same question keeps its relative position in consecutive rows of a
    branch, which keeps ``V_q(s_{t+1}) - V_q(s_t)`` about the write rather
    than about a reshuffled context.
    """
    return (
        int(question["evaluation_session_index"]),
        int(question["first_evidence_session_index"]),
        int(question["question_index"]),
    )


def question_value_block(
    question: Mapping[str, object],
    *,
    action_session_index: int,
    include_answer: bool = True,
) -> str:
    """Render one question block of the critic's value region."""
    checkpoint = int(question["evaluation_session_index"])
    first = int(question["first_evidence_session_index"])
    later = checkpoint - int(action_session_index)
    lines = [
        f"[{question.get('qtype') or 'unknown'}] exam after session {checkpoint}; "
        f"evidence first appears in session {first}; "
        f"{later} later write(s) before this exam",
        f"Q: {question.get('q') or ''}",
    ]
    if include_answer:
        lines.append(f"Reference answer: {question.get('a')}")
    return "\n".join(lines)


def writer_critic_user_prompt(
    record: Mapping[str, object],
    *,
    include_session: bool,
    render_memory,
    render_sessions,
) -> str:
    """The PRE-write state as plain data; the value head needs no instructions.

    A ``terminal`` record is the memory right after the last write before an
    exam: its value is V(after) of that write for the exam's facts
    (memory_value, 2026-10-11), and it trains the critic on exam-time
    memories. When the record carries
    them, the memory's token use and budget are shown (budget pressure is part
    of the state: early writes that fill the budget cost later facts).
    """
    pre_memory = list(record["pre_memory"])
    usage = ""
    if record.get("memory_tokens") is not None and record.get("budget"):
        usage = f", {int(record['memory_tokens'])} of {int(record['budget'])} tokens used"
    if record.get("terminal"):
        return "\n\n".join([
            f"EPISODE SESSIONS: {record['start_session_index']}.."
            f"{record['end_session_index']}\n"
            f"EXAM AFTER SESSION: {record['absolute_session_index']} (no writes left)",
            f"MEMORY AT THE EXAM ({len(pre_memory)} entries{usage}):\n"
            f"{render_memory(pre_memory)}",
        ])
    sections = [
        f"EPISODE SESSIONS: {record['start_session_index']}.."
        f"{record['end_session_index']}\n"
        f"WRITE AT SESSION: {record['absolute_session_index']} "
        f"(writes left including this one: {record['remaining_writes']})",
        f"MEMORY BEFORE WRITE ({len(pre_memory)} entries{usage}):\n"
        f"{render_memory(pre_memory)}",
    ]
    if include_session and record.get("session") is not None:
        sections.append(
            f"SESSION TO WRITE:\n{render_sessions([record['session']])}"
        )
    return "\n\n".join(sections)


def build_value_response(
    block_token_ids: Sequence[Sequence[int]], marker_id: int
) -> tuple[list[int], list[int]]:
    """Concatenate question blocks, each followed by one marker token.

    veRL reads the value for response token ``j`` from the hidden state of
    the token before it, so marking the marker position reads the value at
    the last token of its block: after the whole question was seen.
    """
    response: list[int] = []
    positions: list[int] = []
    for ids in block_token_ids:
        if not ids:
            raise ValueError("empty critic question block")
        response.extend(int(x) for x in ids)
        positions.append(len(response))
        response.append(int(marker_id))
    return response, positions


def tensorize_value_rows(specs: Sequence[Mapping[str, object]], pad_token_id: int):
    """Left-pad prompts and right-pad value regions into veRL critic tensors.

    Returns a dict of tensors: prompts, responses, input_ids, attention_mask,
    position_ids, response_mask (1 only at question value positions) and
    returns (the per-question target at those positions).
    """
    import torch

    if not specs:
        raise ValueError("no critic rows to tensorize")
    prompt_width = max(len(spec["prompt_ids"]) for spec in specs)
    response_width = max(max(1, len(spec["response_ids"])) for spec in specs)
    n = len(specs)
    prompts = torch.full((n, prompt_width), int(pad_token_id), dtype=torch.long)
    responses = torch.full((n, response_width), int(pad_token_id), dtype=torch.long)
    prompt_mask = torch.zeros((n, prompt_width), dtype=torch.long)
    response_attention = torch.zeros((n, response_width), dtype=torch.long)
    response_mask = torch.zeros((n, response_width), dtype=torch.long)
    returns = torch.zeros((n, response_width), dtype=torch.float32)
    for i, spec in enumerate(specs):
        prompt_ids = np.asarray(spec["prompt_ids"], dtype=np.int64)
        response_ids = np.asarray(spec["response_ids"], dtype=np.int64)
        positions = list(spec["value_positions"])
        targets = list(spec["targets"])
        if len(positions) != len(targets):
            raise ValueError("critic value positions and targets differ in length")
        if len(prompt_ids) == 0:
            raise ValueError("critic row has an empty prompt")
        prompts[i, prompt_width - len(prompt_ids):] = torch.from_numpy(prompt_ids)
        prompt_mask[i, prompt_width - len(prompt_ids):] = 1
        if len(response_ids):
            responses[i, : len(response_ids)] = torch.from_numpy(response_ids)
            response_attention[i, : len(response_ids)] = 1
        for position, target in zip(positions, targets):
            if not 0 <= int(position) < len(response_ids):
                raise ValueError("critic value position outside its response")
            response_mask[i, int(position)] = 1
            returns[i, int(position)] = float(target)
    attention_mask = torch.cat([prompt_mask, response_attention], dim=-1)
    position_ids = torch.clip(torch.cumsum(attention_mask, dim=-1) - 1, min=0)
    return {
        "prompts": prompts,
        "responses": responses,
        "input_ids": torch.cat([prompts, responses], dim=-1),
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
        "returns": returns,
    }


def gather_question_values(values, specs: Sequence[Mapping[str, object]]) -> list[list[float]]:
    """Per-row list of predicted question values, in block order."""
    out = []
    for i, spec in enumerate(specs):
        out.append([float(values[i, int(p)]) for p in spec["value_positions"]])
    return out


# ``qtype``: a write's return is the mean over question types of each type's
# mean (each type weighs 1/n_types whatever its count). ``none`` (set by the
# trainer from memsp.multi_session.credit_grouping): the plain mean over the
# eligible questions, as validation scores; with 4-7 questions per write a
# lone-type question had carried 39-48% of a reward. ``evidence`` (2026-10-06):
# the mean over distinct cited evidence sets, so the paraphrases of one fact
# (up to 6 in one exam) count once.
# ``fact`` (2026-10-10 default): one group per (cited turns, normalized gold):
# the same fact asked twice counts once, distinct facts from one turn count
# fully. On ms15's exams evidence grouping merged 178 pairs of questions with
# different answers (what vs when, two facts of one turn) for 80 true repeats.
CREDIT_GROUPING = "qtype"


def normalized_answer(answer: object) -> str:
    """Lower-cased alphanumeric tokens of a gold answer; equal strings = the same answer."""
    return " ".join(re.findall(r"[a-z0-9]+", str(answer or "").lower()))


def fact_key(evidence_ids, answer: object) -> tuple:
    """(sorted cited turns, normalized gold): two questions with this key ask for the same fact."""
    return (tuple(sorted(str(e) for e in (evidence_ids or []))), normalized_answer(answer))


def credit_group_key(question: Mapping[str, object], *, by_checkpoint: bool) -> tuple:
    """Macro-average group of one question (shared with the writer reward)."""
    if CREDIT_GROUPING == "none":
        return ()
    if CREDIT_GROUPING == "fact":
        evidence, answer = fact_key(question.get("evidence_ids"), question.get("a"))
        if not evidence:
            return ("fact", str(question.get("q") or ""))
        return ("fact", evidence, answer)
    if CREDIT_GROUPING == "evidence":
        evidence = tuple(sorted(str(e) for e in (question.get("evidence_ids") or [])))
        return ("evidence",) + (evidence or (str(question.get("q") or ""),))
    qtype = str(question.get("qtype") or "unknown")
    if by_checkpoint:
        return (int(question.get(
            "evaluation_session_index", question.get("terminal_session_index", -1)
        )), qtype)
    return (qtype,)


def _macro(values_by_group: Mapping[tuple, Sequence[float]]) -> float:
    return sum(sum(v) / len(v) for v in values_by_group.values()) / len(values_by_group)


def memory_value_advantages(
    rows: Sequence[Mapping[str, object]],
    terminal_value_of: Mapping[tuple, float],
    *,
    critic_weight: float = 1.0,
) -> dict:
    """Writer advantages from measured credit plus a memory-value critic (2026-10-11).

    The critic ``V_q(s)`` is the value of the memory for fact ``q``: q's final
    exam score expected from state ``s`` (memory before a write + the session
    it writes + remaining writes), learned for every exam question.

    For write t of branch b (row), with ``reward`` its measured question_delta
    credit (storage of its session's facts, edits of cited entries):

      critic term c = sum over the questions it did NOT touch of
                      w_q * (V_q(after) - V_q(before))

    ``after`` is the branch's next pre-write state, or, when q's exam follows
    this write (``exam_after``: the last write of the episode, or of an earlier
    checkpoint's questions), the memory at the exam
    (``terminal_value_of[(episode, branch, key)]``); a missing value (next
    action untrainable, terminal row trimmed) skips the term (counted). For
    touched facts the measured outcome is used (noise ~0.018 per fact vs the
    critic's ~0.11-0.14 error); for untouched facts nothing measures what the
    write did (crowding, interference, room left for future sessions), so the
    critic's one-step change is used.

    Both terms are centred within the write position's branches (``group``),
    so the comparison is between the alternative writes at that position:

      advantage = (reward - mean_group reward) + critic_weight * (c - mean_group c)

    Each row: ``row_id``, ``next_row_id``, ``group``, ``episode_id``,
    ``branch_index``, ``reward``, ``questions`` [{``key``, ``value``,
    ``target``, ``touched``, ``weight``, ``exam_after``}]. Returns per row the advantage (not yet
    batch-scaled), its parts, the weighted untouched change ``untouched_td``
    and ``after_values`` {key: V(after)} of the untouched facts (checks, dump).
    """
    by_id = {str(row["row_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate memory-value critic row ids")
    values_of = {
        row_id: {str(q["key"]): float(q["value"]) for q in row["questions"]}
        for row_id, row in by_id.items()
    }
    terms: dict[str, dict] = {}
    for row_id, row in by_id.items():
        nxt = str(row.get("next_row_id") or "")
        after_row = values_of.get(nxt) if nxt in by_id else None
        critic = 0.0
        n_untouched = n_missing = 0
        after_values: dict[str, float] = {}
        for question in row["questions"]:
            if question.get("touched"):
                continue
            key = str(question["key"])
            if question.get("exam_after"):
                after = terminal_value_of.get(
                    (str(row.get("episode_id")), int(row.get("branch_index", -1)), key)
                )
            elif after_row is not None and key in after_row:
                after = after_row[key]
            else:
                after = None  # the next position has no critic row (untrainable)
            if after is None:
                n_missing += 1
                continue
            weight = float(question.get("weight", 1.0))
            critic += weight * (float(after) - float(question["value"]))
            after_values[key] = float(after)
            n_untouched += 1
        terms[row_id] = {
            "reward": float(row.get("reward", 0.0) or 0.0),
            "critic": critic, "after": after_values,
            "untouched": n_untouched, "missing": n_missing,
        }
    groups: dict = defaultdict(list)
    for row_id, row in by_id.items():
        groups[row.get("group")].append(row_id)
    out = {}
    for members in groups.values():
        mean_r = sum(terms[m]["reward"] for m in members) / len(members)
        mean_c = sum(terms[m]["critic"] for m in members) / len(members)
        for m in members:
            t = terms[m]
            measured = t["reward"] - mean_r
            critic = t["critic"] - mean_c
            out[m] = {
                "advantage": measured + float(critic_weight) * critic,
                "measured_advantage": measured,
                "critic_advantage": critic,
                "untouched_td": t["critic"],
                "after_values": t["after"],
                "untouched_questions": t["untouched"],
                "missing_after_values": t["missing"],
                "group_size": len(members),
            }
    return out


CHECK_CATEGORIES = ("old", "future", "exam")


def memory_value_category(question: Mapping[str, object], action_session_index: int) -> str:
    """Which untouched facts a critic check is about.

    ``exam``: the write right before the fact's exam (V(after) = the exam
    memory). ``future``: evidence still to come after this session (the room
    a write leaves for it). ``old``: all evidence already seen (interference,
    retrieval competition; edits of its cited entries are touches).
    """
    if question.get("exam_after"):
        return "exam"
    last = int(question.get(
        "last_evidence_session_index", question.get("first_evidence_session_index", -1)
    ))
    return "future" if last > int(action_session_index) else "old"


def _pairs_concordance(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, int]:
    hits = 0.0
    pairs = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dy = ys[i] - ys[j]
            if abs(dy) < 1e-9:
                continue
            dx = xs[i] - xs[j]
            pairs += 1
            hits += 0.5 if abs(dx) < 1e-12 else float((dx > 0) == (dy > 0))
    return hits, pairs


def memory_value_check_metrics(
    rows: Sequence[Mapping[str, object]],
    results: Mapping[str, Mapping[str, object]],
    terminal_value_of: Mapping[tuple, float],
) -> dict[str, float]:
    """Is the memory-value critic term informative? (shadow checks, 2026-10-11)

    Cells: untouched facts with a V(after), per write position ``group`` and
    question. Within each (group, question) the final outcome ``y`` (the
    centred target), V(before) and V(after) are centred across the branches,
    as the credit is. Per category (``memory_value_category``) and ``all``:

    * ``td_outcome_corr``: corr(V(after) - V(before), y). 0 for any critic
      whose change carries no outcome information; no shared term.
    * ``td_outcome_slope``: regression slope of y on the change; 1 = the
      critic term has the right size (a perfect critic gives 1: later noise
      averages out), below 1 over-credits, above 1 under-credits.
    * ``after_rank_acc``: pairwise branch ranking of V(after) vs y (0.5 = chance).
    * ``after_mse_ratio``: mean (y - V(after))^2 / mean y^2; below 1 = the
      post-write value beats the branch baseline.

    Direct check on old facts (``drift_*``): where a probe measured a carried
    fact right after its storage (question_delta drift probe), the measured
    drift (exam - probe) against the critic's change over the same untouched
    writes (V(exam memory) - V(state after storage)). Underpowered (solver
    noise); never negative for a useful critic.
    """
    cells: dict[tuple, list] = defaultdict(list)  # (group, key) -> [(category, y, before, after)]
    drift_measured, drift_critic = [], []
    for row in rows:
        after_values = (results.get(str(row["row_id"])) or {}).get("after_values") or {}
        for question in row["questions"]:
            key = str(question["key"])
            if question.get("measured_drift") is not None:
                term = terminal_value_of.get(
                    (str(row.get("episode_id")), int(row.get("branch_index", -1)), key)
                )
                if term is not None:
                    drift_measured.append(float(question["measured_drift"]))
                    drift_critic.append(float(term) - float(question["value"]))
            if question.get("touched") or key not in after_values:
                continue
            cells[(row.get("group"), key)].append((
                str(question.get("category") or "old"), float(question["target"]),
                float(question["value"]), float(after_values[key]),
            ))
    pooled = {
        name: {"td": [], "y": [], "after": [], "hits": 0.0, "pairs": 0}
        for name in (*CHECK_CATEGORIES, "all")
    }
    for members in cells.values():
        if len(members) < 2:
            continue
        n = len(members)
        mean_y = sum(m[1] for m in members) / n
        mean_b = sum(m[2] for m in members) / n
        mean_a = sum(m[3] for m in members) / n
        ys = [m[1] - mean_y for m in members]
        afters = [m[3] - mean_a for m in members]
        tds = [a - (m[2] - mean_b) for m, a in zip(members, afters)]
        hits, pairs = _pairs_concordance(afters, ys)
        # a fact's category is the same in every branch of a position
        for name in {members[0][0], "all"}:
            bucket = pooled[name]
            bucket["td"].extend(tds)
            bucket["y"].extend(ys)
            bucket["after"].extend(afters)
            bucket["hits"] += hits
            bucket["pairs"] += pairs
    out: dict[str, float] = {}
    for name, bucket in pooled.items():
        td = np.asarray(bucket["td"], dtype=float)
        y = np.asarray(bucket["y"], dtype=float)
        after = np.asarray(bucket["after"], dtype=float)
        prefix = f"critic/check/{name}"
        out[f"{prefix}/cells"] = float(len(y))
        if len(y) < 3:
            continue
        if td.std() > 1e-9 and y.std() > 1e-9:
            out[f"{prefix}/td_outcome_corr"] = float(np.corrcoef(td, y)[0, 1])
            out[f"{prefix}/td_outcome_slope"] = float(np.mean(td * y) / np.mean(td * td))
        if np.mean(y * y) > 1e-12:
            out[f"{prefix}/after_mse_ratio"] = float(np.mean((y - after) ** 2) / np.mean(y * y))
        if bucket["pairs"]:
            out[f"{prefix}/after_rank_acc"] = bucket["hits"] / bucket["pairs"]
    out["critic/check/drift_cells"] = float(len(drift_measured))
    if len(drift_measured) >= 3 and np.std(drift_measured) > 1e-9 and np.std(drift_critic) > 1e-9:
        out["critic/check/drift_corr"] = float(np.corrcoef(drift_measured, drift_critic)[0, 1])
    return out


def question_affected_by_write(
    question: Mapping[str, object],
    *,
    session_span_ids: set,
    pre_memory: Sequence[Mapping[str, object]],
    post_memory,
) -> bool:
    """Can this write change the question's outcome?

    True when the written session holds any of the question's evidence turns,
    or when an entry citing that evidence (current text or history) differs
    between the memory before and after the write (UPDATE/DELETE of it).
    ``post_memory`` is None when the next state is unknown; then only the
    session test applies.
    """
    evidence = set(str(e) for e in (question.get("evidence_ids") or []))
    if not evidence:
        return False
    if evidence & session_span_ids:
        return True
    if post_memory is None:
        return False

    def citing(entries):
        found = {}
        for entry in entries or []:
            spans = set(entry.get("source_span_ids") or [])
            for version in entry.get("history") or []:
                spans |= set(version.get("source_span_ids") or [])
            if spans & evidence:
                found[str(entry.get("id"))] = str(entry.get("fact") or "")
        return found

    return citing(pre_memory) != citing(post_memory)


def explained_variance(targets: Sequence[float], predictions: Sequence[float]) -> float:
    """1 - Var(target - prediction) / Var(target); 0 when targets are constant."""
    t = np.asarray(list(targets), dtype=np.float64)
    p = np.asarray(list(predictions), dtype=np.float64)
    if t.size == 0 or t.shape != p.shape:
        return 0.0
    variance = float(np.var(t))
    if variance <= 1e-12:
        return 0.0
    return float(1.0 - np.var(t - p) / variance)


class WriterCriticReplay:
    """Bounded replay of tokenized critic rows from recent training steps.

    Fresh rows alone give the critic only four episodes per step. Rows from
    the last ``max_age_steps`` steps were produced by a slowly moving writer
    (per-step writer KL ~0.005), so their Monte-Carlo targets remain usable
    supervision; anything older is evicted.
    """

    def __init__(self, max_age_steps: int, seed: int = 0):
        if max_age_steps < 0:
            raise ValueError("replay max_age_steps must be >= 0")
        self.max_age_steps = int(max_age_steps)
        self._rows: deque = deque()
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._rows)

    def evict(self, step: int) -> None:
        while self._rows and int(self._rows[0]["step"]) < int(step) - self.max_age_steps:
            self._rows.popleft()

    def add(self, step: int, specs: Iterable[Mapping[str, object]]) -> None:
        for spec in specs:
            row = dict(spec)
            row["step"] = int(step)
            self._rows.append(row)
        self.evict(step)

    def sample(self, step: int, n: int) -> list:
        """Up to ``n`` rows from steps strictly before ``step``."""
        self.evict(step)
        pool = [row for row in self._rows if int(row["step"]) < int(step)]
        if n <= 0 or not pool:
            return []
        return self._rng.sample(pool, min(int(n), len(pool)))
