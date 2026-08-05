"""MemSP stage-1 trainer: writer in the proposer slot, two-channel rewards (plan M4).

Fork of ssp_ray_trainer.py — do not edit that file in place. One policy, two
reward-attributed phases per step:

  writer phase   read dialog window -> emit memory entries under budget B
                 (questions absent from context: temporal firewall)
  commit         entries are written to the memory server per trajectory
                 (episode_id namespacing; commit freezes the store mechanically)
  judge hook     frozen sufficiency judge scores every (M, q_i) -> c_i in {0,1}
  solver phase   N gated questions per dialog from the live self-play proposer;
                 solver answers from M alone
  rewards        writer: causal post-minus-pre support/F1 and memory-size change
                 solver: EM score, judge-passing (c_i=1) branches only
  updates        separate GRPO passes per role; groups fall out of `uid`:
                 writer group = rollouts of one dialog, solver group = one (M, q)

Attribution logging per question: {judge_pass, solver_correct} ->
write-failure / read-failure / success counts (the diagnosis dashboard).
"""

import copy
import hashlib
import json
import os
import random
import re
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ray
import requests
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_response_mask, marked_timer
from quarl.memsp.batching import (
    align_question_groups,
    select_unique_questions,
    shuffle_solver_prompt_rows,
)
from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer
from quarl.utils.llm_as_a_judge import create_sync_llm_judge
from quarl.memsp.scoring import (
    best_token_bleu,
    best_token_f1,
    best_token_f1_canonical,
    extract_answer,
    extract_search_queries,
    search_contract_valid,
    solver_search_evidence_valid,
)
from quarl.memsp.stage2_prompts import charged_text

import logging

logger = logging.getLogger(__name__)

OBSERVATION_RE = re.compile(r"<information>(.*?)</information>", re.DOTALL | re.IGNORECASE)

# An observation that carries no memory entry the solver had not already seen.
# The memory tool answers a repeated or already-covered query with one of these
# notices instead of entries, so the call consumed a generation turn and part of
# the search budget for nothing.
_EMPTY_OBSERVATION_MARKERS = (
    "no new results",
    "already searched",
    "near-duplicate",
    "budget exhausted",
    "no results",
    "invalid search query",
)


def _mean_or_zero(values: List[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _observation_is_empty(observation: str) -> bool:
    text = observation.strip().lower()
    if not text or text == "[]":
        return True
    return any(marker in text for marker in _EMPTY_OBSERVATION_MARKERS)


def unalias_repeated_dicts(batch, key: str) -> None:
    """Give every repeated row its own dict after ``DataProto.repeat``.

    ``DataProto.repeat`` uses ``np.repeat`` on object-dtype arrays, which copies
    *references*: all ``rollout_n`` copies of a prompt end up pointing at ONE
    dict. Any later per-rollout write (``extra[k]["solver_raw_f1_reward"] = ...``)
    then clobbers its siblings and the last write wins, so every per-rollout
    field silently collapses to one rollout's value.

    This corrupted `trajectories/*.jsonl` and `proposer_candidates/*.jsonl` for
    the entire pre-2026-08-03 ledger -- a rollout that answered the gold exactly
    was logged with a *different* rollout's F1. Training rewards were unaffected
    (they come from the numpy score arrays and ``acc``), but every offline
    analysis computed from those dumps was reading fabricated per-rollout values.

    See ANTIPATTERNS.md #5.
    """
    values = batch.non_tensor_batch.get(key)
    if values is None:
        return
    batch.non_tensor_batch[key] = np.array(
        [copy.deepcopy(v) if isinstance(v, dict) else v for v in values],
        dtype=object,
    )


def _useful_search_calls(response: str) -> int:
    """Search calls that actually returned at least one memory entry."""
    return sum(
        0 if _observation_is_empty(observation) else 1
        for observation in OBSERVATION_RE.findall(str(response))
    )


def _wasted_search_calls(response: str) -> int:
    """Search calls that cost a generation turn and returned no new entry."""
    return sum(
        1 if _observation_is_empty(observation) else 0
        for observation in OBSERVATION_RE.findall(str(response))
    )


def _has_near_duplicate_query(response: str, threshold: float = 0.6) -> bool:
    """Did the solver spend a follow-up search on a reformulation of an earlier one?

    The solver prompt explicitly forbids this ("must be a genuinely different
    reformulation, not a near-duplicate"), so the rate is a direct read on
    whether that instruction is being followed. Measured at 54.5% on real
    ``w2_qprop32`` rollouts, with only 64.4% of second calls returning entries.
    """
    queries = [set(re.findall(r"\w+", q.lower())) for q in extract_search_queries(response)]
    for i in range(1, len(queries)):
        for j in range(i):
            union = queries[i] | queries[j]
            if union and len(queries[i] & queries[j]) / len(union) >= threshold:
                return True
    return False


def _answer_tokens_in_observations(response: str, gold: str) -> float:
    """Fraction of gold answer tokens present in what retrieval actually returned.

    Separates "never saw the evidence" from "saw it and answered wrong" -- the
    single most predictive split found in offline analysis (F1 0.58 when the
    evidence was retrieved versus 0.08 when it was not), and previously not
    logged at all.
    """
    from quarl.memsp.scoring import normalize_text

    gold_tokens = normalize_text(gold).split()
    if not gold_tokens:
        return 0.0
    seen = set(normalize_text(" ".join(OBSERVATION_RE.findall(str(response)))).split())
    return sum(1 for token in gold_tokens if token in seen) / len(gold_tokens)


LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_leading_think(text: str) -> str:
    """Remove one leading <think>...</think> block, if present.

    Qwen3's <think>/</think> are ordinary vocabulary tokens (not registered
    special tokens), so they survive tokenizer.batch_decode(...,
    skip_special_tokens=True) as literal text. The writer's parse_ops() and
    the proposer's parse_candidate() both require their entire response to be
    a single JSON payload with no surrounding markup -- a thinking preamble
    would make every response fail regardless of the JSON that follows it.
    Only a single leading block is stripped; a malformed/unclosed <think> or
    one embedded mid-response is left as-is and still rejected downstream,
    since that reflects a genuine formatting failure, not a reasoning
    preamble to discard.
    """
    return LEADING_THINK_RE.sub("", text, count=1)


def stable_int_seed(*parts: object, base_seed: int = 0) -> int:
    """Return a process-independent 31-bit seed for reproducible sampling."""
    payload = json.dumps(
        [base_seed, *parts], ensure_ascii=False, sort_keys=True, default=str
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") & 0x7FFFFFFF


def grouped_stage4_question_sources(
    writer_extras: List[dict],
    live_per_dialog: List[List[dict]],
    *,
    writer_n: int,
) -> List[List[dict]]:
    """Choose one probe set per dialog and reuse it for all writer rollouts.

    GRPO alternatives must be compared on the same questions. Sampling an
    independent subset for every writer response makes reward variance partly
    measure question difficulty instead of memory quality.

    Self-play only, episode-grounded (2026-07-27, corrected same day): every
    question comes from THIS dialog's own live proposer output -- no offline
    pool, and no cross-dialog borrowing either. An earlier version of this fix
    borrowed a question from a sibling dialog when one dialog's proposer
    produced nothing, reasoning "still self-play, not pool" -- but that missed
    that the borrowed question's answer generally does not live in the
    recipient dialog's memory, so the writer was scored on an unrelated,
    effectively unanswerable exam while still labeled "live" (caught via a raw
    artifact check: real trajectories showed kind="emergency_pool_fallback"-
    style contamination even under the "fixed" code). A dialog with zero valid
    live questions this step now contributes an EMPTY question list -- the
    caller records a neutral diagnostic reward, then `writer_update_indices`
    excludes that complete GRPO group from every actor loss (including KL and
    entropy), since it isn't the writer's fault the proposer produced nothing
    to test it with.
    """
    if writer_n <= 0 or len(writer_extras) % writer_n:
        raise ValueError("writer extras must contain complete writer groups")
    n_dialogs = len(writer_extras) // writer_n
    if len(live_per_dialog) != n_dialogs:
        raise ValueError("live question groups do not align with writer groups")

    # If EVERY dialog in the batch failed to produce a single valid live
    # question, there is nothing to train on at all -- this is a genuine
    # proposer-collapse signal, not something to silently step through with
    # an all-empty batch. Fail loudly rather than waste a GPU step.
    if n_dialogs and not any(live_per_dialog):
        raise RuntimeError(
            "live proposer produced zero valid questions across the entire "
            "batch; no offline pool fallback exists anymore (self-play only) "
            "-- check qprop/valid_rate"
        )

    sources: List[List[dict]] = []
    for dialog_idx in range(n_dialogs):
        selected = list(live_per_dialog[dialog_idx])
        sources.extend([list(selected) for _ in range(writer_n)])
    return sources


def writer_update_indices(
    questions_per_mem: List[List[dict]], *, writer_n: int, world_size: int
) -> List[int]:
    """Select non-empty complete writer groups for the actor update.

    Reward zero is not a true no-op because entropy and KL regularizers still
    create gradients. Rows from a dialog with no live probes must therefore be
    absent from the writer optimizer batch altogether.
    """
    if writer_n <= 0 or world_size <= 0 or len(questions_per_mem) % writer_n:
        raise ValueError("writer rows must contain complete positive-sized groups")
    selected: List[int] = []
    for start in range(0, len(questions_per_mem), writer_n):
        group = questions_per_mem[start:start + writer_n]
        nonempty = [bool(questions) for questions in group]
        if any(nonempty) and not all(nonempty):
            raise ValueError("writer alternatives in one GRPO group disagree on probe availability")
        if all(nonempty):
            selected.extend(range(start, start + writer_n))
    while selected and len(selected) % world_size:
        del selected[-writer_n:]
    return selected


def selfplay_dialog_indices(
    n_dialogs: int, *, writer_n: int, world_size: int
) -> List[int]:
    """Keep live-self-play dialogs independent of legacy dataset questions.

    Only distributed writer-batch divisibility may trim a tail. Dataset-side
    `extra_info["questions"]` is deliberately irrelevant: consulting it would
    let removed static/pool questions silently decide whether the live
    proposer is allowed to generate training signal at all.
    """
    if n_dialogs < 0 or writer_n <= 0 or world_size <= 0:
        raise ValueError("dialog count must be nonnegative and sizes positive")
    keep = list(range(n_dialogs))
    while keep and (len(keep) * writer_n) % world_size:
        keep.pop()
    return keep


def qproposer_update_indices(
    candidates: List[dict],
    *,
    qprop_n: int,
    world_size: int,
    adv_estimator: str,
) -> List[int]:
    """Select proposer rows without corrupting estimator group semantics."""
    if qprop_n <= 0 or world_size <= 0 or len(candidates) % qprop_n:
        raise ValueError("proposer rows must contain complete positive-sized groups")
    if adv_estimator == "grpo":
        selected: List[int] = []
        for start in range(0, len(candidates), qprop_n):
            group = candidates[start:start + qprop_n]
            # Rewards for excluded valid candidates were already filled with
            # the scored mean. Include the whole group whenever it contains
            # any genuinely trainable row so GRPO never sees a partial UID.
            if any(rec.get("proposer_trainable", False) for rec in group):
                selected.extend(range(start, start + qprop_n))
    else:
        selected = [
            index for index, rec in enumerate(candidates)
            if rec.get("proposer_trainable", False)
        ]
    while selected and len(selected) % world_size:
        if adv_estimator == "grpo":
            del selected[-qprop_n:]
        else:
            selected.pop()
    return selected


def select_prefix_candidate(scored: List[Tuple[int, float, int]], floor: float) -> Optional[int]:
    """Return the richest candidate that clears the contract-validity floor.

    ``None`` is an intentional safety result: callers with an installed cache
    retain it, while bootstrap callers fail loudly. Selecting a below-floor
    candidate would make the configured floor observational only.
    """
    survivors = [candidate for candidate in scored if candidate[1] >= floor]
    return max(survivors, key=lambda candidate: candidate[2])[0] if survivors else None


def role_update_order_for_step(
    configured: List[str], step: int, rotate: bool
) -> List[str]:
    """Resolve the three shared-policy role updates for one outer step."""
    expected = {"writer", "solver", "qproposer"}
    if len(configured) != 3 or set(configured) != expected:
        raise ValueError(
            "memsp.role_update_order must contain writer, solver, qproposer exactly once"
        )
    order = list(configured)
    if rotate:
        offset = max(0, int(step)) % len(order)
        order = order[offset:] + order[:offset]
    return order


def fixed_validation_snapshots(
    payload: Dict[str, dict], stream_sessions: Dict[str, List[dict]], required_sids: List[str]
) -> Dict[str, dict]:
    """Convert a saved ``step_*_memory.json`` into validation snapshots."""
    snapshots = {}
    for sid in required_sids:
        if sid not in payload:
            raise ValueError(f"fixed validation memory is missing stream {sid}")
        entries = payload[sid].get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"fixed validation memory stream {sid} has no entries list")
        if sid not in stream_sessions or not stream_sessions[sid]:
            raise ValueError(f"fixed validation stream {sid} has no session timeline")
        snapshots[sid] = {
            len(stream_sessions[sid]) - 1: [dict(entry) for entry in entries]
        }
    return snapshots


class MemSPRayTrainer(SSPRayPPOTrainer):
    """SSP-style shared policy, conditioned into proposer/writer/solver roles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mcfg = self.config.get("memsp", OmegaConf.create({}))
        self.memory_budget = int(mcfg.get("memory_budget_tokens", 512))
        # Valid writer reward is downstream solver F1 minus memory size.  An
        # invalid contract must override that reward: cached prefix memory can
        # answer old/retention questions even though the current operation was
        # malformed, which previously gave some invalid writers reward 1.0.
        # The response is never repaired or coerced.
        self.mu = float(mcfg.get("mu_size_penalty", 0.05))
        self.writer_invalid_penalty = float(mcfg.get("writer_invalid_penalty", -1.0))
        self.writer_grounded_credit = float(mcfg.get("writer_grounded_credit", 0.3))
        if not 0.0 <= self.writer_grounded_credit <= 1.0:
            raise ValueError("memsp.writer_grounded_credit must be in [0, 1]")
        # Experimental, arm-scoped control added 2026-08-04 to disentangle the
        # near-duplicate write gate's own causal contribution from the
        # antipattern-4 fix it was bundled with -- see memory_server.py's
        # near_duplicate_gate_disabled field. Defaults to False (gate active,
        # matching every arm run before this control existed).
        self.disable_near_duplicate_gate = bool(
            mcfg.get("disable_near_duplicate_gate", False)
        )
        self.writer_type_balanced_reward = bool(
            mcfg.get("writer_type_balanced_reward", True)
        )
        self.solver_search_efficiency_penalty = float(
            mcfg.get("solver_search_efficiency_penalty", 0.05)
        )
        if not 0.0 <= self.solver_search_efficiency_penalty <= 1.0:
            raise ValueError("memsp.solver_search_efficiency_penalty must be in [0, 1]")
        # Give each active role one full-batch, gradient-accumulated optimizer
        # step instead of one step per fixed-size mini-batch. Otherwise the
        # solver's much larger retained trajectory set silently gives it many
        # more shared-policy updates than writer/qproposer.
        self.equal_role_updates = bool(mcfg.get("equal_role_updates", True))
        # How many optimizer steps each role takes per PPO epoch under
        # equal_role_updates. Historically hardcoded to 1, which capped a whole
        # 60-step run at 60 updates per role. See ANTIPATTERNS.md #1.
        self.role_optimizer_steps = int(mcfg.get("role_optimizer_steps", 4))
        if self.role_optimizer_steps < 1:
            raise ValueError("memsp.role_optimizer_steps must be >= 1")
        # Optional per-role overrides on top of the uniform role_optimizer_steps
        # above -- e.g. Skill-Self-Play (arXiv 2607.22529) gives its solver ~3x
        # its proposer's optimizer steps (15 vs 5 for tool-calling). Each
        # defaults to the uniform value, so an unset override changes nothing.
        self.role_optimizer_steps_by_role = {
            role: int(mcfg.get(f"role_optimizer_steps_{role}", self.role_optimizer_steps))
            for role in ("writer", "solver", "qproposer")
        }
        for role, steps in self.role_optimizer_steps_by_role.items():
            if steps < 1:
                raise ValueError(f"memsp.role_optimizer_steps_{role} must be >= 1")
        configured_order = mcfg.get(
            "role_update_order", ["writer", "solver", "qproposer"]
        )
        self.role_update_order = [str(role) for role in configured_order]
        # Validate at construction rather than discovering a typo after the
        # first expensive rollout/gating pass.
        role_update_order_for_step(self.role_update_order, 0, False)
        self.rotate_role_update_order = bool(
            mcfg.get("rotate_role_update_order", False)
        )
        self.gradient_alignment_probe = bool(
            mcfg.get("gradient_alignment_probe", False)
        )
        self.gradient_alignment_samples = int(
            mcfg.get("gradient_alignment_samples", 8192)
        )
        if self.gradient_alignment_samples < 1:
            raise ValueError("memsp.gradient_alignment_samples must be positive")
        # Isolates each write's causal F1 contribution from facts the memory
        # already had (e.g. retention-question F1, unaffected by this turn's
        # ops, would otherwise inflate the reward with credit the write didn't
        # earn). Adds one extra solver rollout pass per dialog when enabled.
        self.writer_delta_f1 = bool(mcfg.get("writer_delta_f1", True))
        # Do not silently drop or truncate source rows. Prompt observability
        # below is passive and never changes a row or its training outcome.
        if bool(self.config.data.get("filter_overlong_prompts", True)):
            raise ValueError(
                "MemSP requires data.filter_overlong_prompts=false; "
                "silently dropping long rows would change the training distribution"
            )
        if str(self.config.data.get("truncation", "error")) != "error":
            raise ValueError(
                "MemSP requires data.truncation=error; refusing "
                "implicit token truncation"
            )
        self._prompt_length_metrics_enabled = True
        self._prompt_length_records: list = []
        self.validation_max_batches = int(mcfg.get("validation_max_batches", 1))
        self.validation_fixed_memory_path = mcfg.get(
            "validation_fixed_memory_path", None
        )
        self._validation_batch_cursor = 0
        self.writer_adv_estimator = str(mcfg.get("writer_adv_estimator", "grpo"))
        refresh_cfg = mcfg.get("prefix_refresh", OmegaConf.create({}))
        self.prefix_refresh_enabled = bool(refresh_cfg.get("enable", True))
        self.prefix_json_schema_constraint = bool(
            refresh_cfg.get("json_schema_constraint", True)
        )
        rollout_response_length = int(self.config.actor_rollout_ref.rollout.response_length)
        self.trainable_max_new_tokens = int(
            mcfg.get("trainable_max_new_tokens", 0) or rollout_response_length
        )
        self.prefix_max_new_tokens = int(
            refresh_cfg.get("max_new_tokens", 0) or rollout_response_length
        )
        if not 1 <= self.trainable_max_new_tokens <= rollout_response_length:
            raise ValueError("memsp.trainable_max_new_tokens must fit rollout response_length")
        if not 1 <= self.prefix_max_new_tokens <= rollout_response_length:
            raise ValueError("memsp.prefix_refresh.max_new_tokens must fit rollout response_length")
        self.prefix_refresh_max_age = int(refresh_cfg.get("max_age_steps", 5))
        self.prefix_refresh_kl_threshold = float(refresh_cfg.get("kl_threshold", 0.02))
        # Best-of-N refresh (2026-07-20): a single temperature=0 refresh rollout
        # is one dice roll standing in for "current policy behavior" for up to
        # max_age_steps training steps; an unlucky sparse sample gets locked in
        # with no recovery path (verified: dense-only ablation's cached entries
        # dropped 116->27 at one refresh and never recovered, while a healthier
        # arm dipped as low but kept bouncing back). Sampling N independent full
        # rollouts and keeping the richest one that stays contract-valid does
        # not change refresh cadence/staleness at all -- same on/off-policy
        # trade-off as before -- it only reduces the chance that cadence is
        # spent caching a degenerate single draw. n_candidates=1 reproduces the
        # exact prior behavior (temperature forced to 0.0 in that case).
        self.prefix_refresh_n_candidates = int(refresh_cfg.get("n_candidates", 1))
        if self.prefix_refresh_n_candidates < 1:
            raise ValueError("memsp.prefix_refresh.n_candidates must be at least 1")
        self.prefix_refresh_temperature = float(refresh_cfg.get("temperature", 0.7))
        self.prefix_refresh_contract_valid_floor = float(
            refresh_cfg.get("contract_valid_floor", 0.7)
        )
        self.prefix_budget_base = int(refresh_cfg.get("budget_base", 128))
        self.prefix_budget_per_session = int(refresh_cfg.get("budget_per_session", 100))
        self.prefix_budget_cap = int(refresh_cfg.get("budget_cap", 4096))
        self.prefix_budget_ratio = float(refresh_cfg.get("budget_ratio", 0.0))
        # One number, not two: the mechanical write-rejection ceiling is now
        # exactly the announced budget the writer is told about in-prompt --
        # no separate "capacity" with slack above it. A prior version used a
        # 1.25x (or, before that, an effectively unbounded intake-based)
        # ceiling above the shown target, which meant the writer was never
        # told the number that actually determined whether its ops got
        # rejected. Any gap between what's shown, what's enforced, and what's
        # rewarded is a hidden relationship the policy can't condition on.
        self.writer_retrieval_topk = int(mcfg.get("writer_retrieval_topk", 24))
        self.judge_retrieval_topk = int(mcfg.get("judge_retrieval_topk", 8))
        self.proposer_retrieval_topk = int(mcfg.get("proposer_retrieval_topk", 24))
        self._online_prefixes: Dict[str, Dict[int, List[dict]]] = {}
        self._prefix_refresh_step = -1
        self._prefix_refresh_requested = False
        self.questions_per_dialog = int(mcfg.get("questions_per_dialog", 4))
        self.writer_n = int(self.sp_config.get("proposer", {}).get("n", 4))
        self.data_seed = int(self.config.data.get("seed", 1))
        self.memory_server_url = mcfg.get("memory_server_url", "http://localhost:8100").rstrip("/")
        self.memory_server_timeout_s = float(mcfg.get("memory_server_timeout_s", 90.0))
        self._dense_entry_tokenizer = None
        self.dense_entry_max_tokens = None
        self._load_dense_entry_constraint()
        self.run_namespace = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", str(self.config.trainer.experiment_name)
        )
        self.require_memory_tokenizer = bool(mcfg.get("require_memory_tokenizer", True))
        self.judge_n_votes = int(mcfg.get("judge", {}).get("n_votes", 3))
        self.judge_method = mcfg.get("judge", {}).get("method", "direct")
        self.judge_workers = int(mcfg.get("judge", {}).get("workers", 24))
        # M6.4: memories above this word count are searched. Zero means every
        # solver branch searches, including branches backed by an empty memory.
        self.solver_search_threshold = int(mcfg.get("solver_search_threshold_words", 2500))

        self.stage = int(mcfg.get("stage", 4))
        # Keep one streaming pipeline and expose its scientific controls as
        # switches. This avoids maintaining divergent trainers while preserving
        # frozen-proposer/offline-only ablations.
        assert self.stage == 4, (
            f"memsp.stage={self.stage} is unsupported by this trainer; use stage 4 "
            "and its ablation switches."
        )

        # ---- M7: live gated proposer (self-play, mandatory) ----
        # No offline question pool anymore (removed 2026-07-27, user directive:
        # mixing in questions generated by an old, static, non-self-play pool
        # contradicted the whole self-play premise). Every stage-4 question
        # comes from the live proposer -- see grouped_stage4_question_sources.
        if self.stage == 4:
            import pandas as pd

            m7 = mcfg.get("m7", OmegaConf.create({}))
            self.live_proposer_enabled = bool(m7.get("enable", True))
            assert self.live_proposer_enabled, (
                "memsp.m7.enable=false is unsupported: there is no offline "
                "pool fallback anymore (self-play only)"
            )
            self.live_proposer_train_updates = bool(m7.get("train_updates", True))
            self.qprop_temperature = float(m7.get("temperature", 0.9))
            # One flat penalty for every invalid candidate (unparseable or any
            # gate rejection) -- no per-gate severity ranking, no actionability
            # floor on scored (judge-passing, c=1) candidates: reward there is
            # the raw difficulty measure directly, so a trivially-easy-but-
            # supported question correctly lands near 0 (didn't test the
            # solver's boundary). A judge-UNSUPPORTED (c=0) candidate is now a
            # separate case entirely -- see qprop_coverage_gap_reward below.
            self.qprop_invalid_penalty = float(m7.get("invalid_penalty", -1.0))
            # Coverage-gap credit is experimental, not part of the original
            # solver-F1 proposer objective. Keep it behind an explicit switch
            # so it can be tested as one lever against an F1-only baseline.
            self.qprop_coverage_gap_enable = bool(m7.get("coverage_gap_enable", False))
            self.qprop_coverage_gap_reward = float(m7.get("coverage_gap_reward", 0.5))
            self.qprop_dedup_buffer = int(m7.get("dedup_buffer", 32))
            # See gate_candidate's own docstring (live_proposer.py) for the
            # full rationale. Default False as of 2026-08-04 (LLM-taste/
            # labeling audits, not sufficiency or correctness checks --
            # dropped per user direction and the Skill-Self-Play precedent,
            # which uses zero LLM-judge gates).
            self.qprop_enable_gate_q = bool(m7.get("enable_gate_q", False))
            self.qprop_enable_gate_mh = bool(m7.get("enable_gate_mh", False))
            # Empirical alternative to gate_A's LLM-judge call (2026-08-04):
            # have the CURRENT SOLVER POLICY actually attempt each candidate
            # given only its own evidence spans + sampled distractor noise,
            # matching Search Self-Play's real RAG-verification mechanism
            # (arXiv 2510.18821) instead of asking a frozen judge for its
            # opinion. Default False -- unlike the gate_Q/gate_MH drop, this
            # trades judge cost for an extra batched solver-generation pass
            # and needs live-run validation, not just an offline judge-call
            # test, before it's safe as a default.
            self.qprop_enable_solver_verification = bool(
                m7.get("enable_solver_verification", False)
            )
            self.qprop_verification_distractors = int(
                m7.get("verification_distractors", 4)
            )
            self.qprop_verification_f1_threshold = float(
                m7.get("verification_f1_threshold", 0.3)
            )
            # Which solver branches reach the update. See
            # `solver_branch_filter` in rl_config.yaml for the measured
            # behaviour of each mode. Default "judge" = no behavior change.
            self.solver_branch_filter = str(
                mcfg.get("solver_branch_filter", "frontier")
            ).lower()
            if self.solver_branch_filter not in (
                "judge", "solvable", "none", "frontier"
            ):
                raise ValueError(
                    "memsp.solver_branch_filter must be one of "
                    "'judge', 'solvable', 'frontier', 'none'; got "
                    f"{self.solver_branch_filter!r}"
                )
            self.frontier_lo = float(mcfg.get("frontier_lo", 0.05))
            self.frontier_hi = float(mcfg.get("frontier_hi", 0.95))
            if not 0.0 <= self.frontier_lo <= self.frontier_hi <= 1.0:
                raise ValueError(
                    "memsp.frontier_lo/frontier_hi must satisfy 0 <= lo <= hi <= 1"
                )
            # SSP paper: proposer = REINFORCE (global baseline), solver = GRPO
            self.qprop_adv_estimator = str(m7.get("adv_estimator", "reinforce_plus_plus"))
            self.qprop_reward_type = str(m7.get("reward_type", "one_minus_acc"))
            # Candidate sampling and writer alternatives serve different purposes.
            # Keep them independent: low gate pass rates need more proposal attempts,
            # while writer GRPO only needs enough alternatives for within-group signal.
            self.qprop_n = int(m7.get("n_candidates", self.writer_n))
            if self.qprop_n < 2:
                raise ValueError("memsp.m7.n_candidates must be >= 2")
            gates = mcfg.get("gates", OmegaConf.create({}))
            self._gate_cfg = {
                "distractors": int(gates.get("distractor_spans", 4)),
                "necessity_samples": int(gates.get("necessity_samples", 4)),
                "dedup_threshold": float(gates.get("dedup_sim_threshold", 0.7)),
                "n_votes": self.judge_n_votes,
            }
        if self.stage == 4:
            import pandas as pd

            sessions_path = m7.get("sessions_parquet", None) or os.path.join(
                os.environ.get("REPO_DIR", "."), "data/streams/locomo_sessions.parquet"
            )
            sdf = pd.read_parquet(sessions_path)
            # stream_id -> ordered list of session dicts (each row = one session window)
            self.stream_sessions: Dict[str, List[dict]] = {}
            for r in sdf.sort_values("session_idx").itertuples():
                sess = json.loads(r.sessions)
                self.stream_sessions.setdefault(r.stream_id, []).extend(sess)
            # Scope on-policy prefix reconstruction to the streams and maximum
            # chronological depth actually referenced by this run. Previously
            # even a one-conversation overfit rebuilt all 10 LoCoMo streams and
            # all 272 session states at every refresh.
            self._prefix_depths: Dict[str, int] = {}
            data_files = list(self.config.data.train_files) + list(self.config.data.val_files)
            for data_path in dict.fromkeys(map(str, data_files)):
                infos = pd.read_parquet(data_path, columns=["extra_info"])["extra_info"]
                for info in infos:
                    sid = str(info["stream_id"])
                    depth = int(info.get("k", 0)) + int(info.get("j", 1))
                    self._prefix_depths[sid] = max(self._prefix_depths.get(sid, 0), depth)
            self.stream_sessions = {
                sid: sessions[: self._prefix_depths[sid]]
                for sid, sessions in self.stream_sessions.items()
                if sid in self._prefix_depths
            }
            # multi_hop's generation instructions are fully implemented
            # (question_factory.GEN_INSTRUCTIONS) but were never a key in this
            # default quota, so the live proposer never sampled it -- verified
            # zero multi_hop questions across every training run's trajectories
            # regardless of config, while it's 69/308 (22%) of official
            # validation questions and stuck at F1 0.22-0.28 there (vs
            # 0.41-0.47 for single_hop/temporal, which the proposer does
            # sample). open_domain has no implemented generation instruction
            # at all (inherently harder to auto-verify; left as a known,
            # architectural gap, not a quota bug).
            self.stage4_quota = dict(m7.get(
                "stage4_quota",
                {"single_hop": 0.25, "multi_hop": 0.25, "temporal": 0.25, "retention": 0.25},
            ))
            # Multi-hop proposer retrieval has its own explicit top-k settings:
            # solver-topk experiments must not also multiply the proposer's
            # evidence pool. Keep the backend aligned with the resolved solver
            # tool, but never inherit its top-k.
            mh_cfg = m7.get("multi_hop", OmegaConf.create({}))
            search_topk = int(mh_cfg.get("retrieval_topk", 8))
            global_search_topk = int(mh_cfg.get("global_retrieval_topk", 24))
            search_backend = str(mh_cfg.get("retrieval_backend", "bm25"))
            if search_topk < 1 or global_search_topk < 1:
                raise ValueError(
                    "memsp.m7.multi_hop retrieval_topk and "
                    "global_retrieval_topk must both be at least 1"
                )
            tool_path = OmegaConf.select(
                self.config,
                "actor_rollout_ref.rollout.multi_turn.tool_config_path",
                default=None,
            )
            if tool_path and os.path.exists(str(tool_path)):
                resolved_tools = OmegaConf.load(str(tool_path)).get("tools", [])
                for tool in resolved_tools:
                    if str(tool.get("class_name", "")).endswith("MemorySearchTool"):
                        tool_cfg = tool.get("config", {})
                        search_backend = str(tool_cfg.get("backend", search_backend))
                        break
            self.multi_hop_cfg = {
                "retrieval_topk": search_topk,
                "global_retrieval_topk": global_search_topk,
                "retrieval_backend": search_backend,
            }
            # At most this many unique solver questions per episode come from
            # the live proposer; a shorter accepted set remains shorter, while
            # dialogs with no valid candidates are excluded from writer losses.
            # No offline-probe reservation anymore: removing the independent-probe collusion-insurance
            # safeguard (writer and proposer share one policy, so an
            # incorruptible non-self-play check has real value in theory) was
            # a deliberate, user-directed tradeoff -- self-play must carry the
            # full load, not be topped up by an old static pool.
            # Defaults to the full ceiling, not half of it: the halving existed
            # only to reserve the other half of the slots for offline-pool
            # questions, and that pool is gone. A valid candidate denied a
            # solver slot is excluded from the proposer optimizer entirely, so
            # capping below qprop_n discards accepted signal for nothing.
            requested_live_max = int(m7.get(
                "live_questions_max", self.questions_per_dialog
            ))
            if requested_live_max > self.questions_per_dialog:
                raise ValueError(
                    "memsp.m7.live_questions_max cannot exceed questions_per_dialog: "
                    f"{requested_live_max} > {self.questions_per_dialog}"
                )
            self.live_questions_max = requested_live_max
            # Official end-to-end validation is conversation-level, not a mean
            # over independently seeded episode windows.  Keep the validation
            # stream ids and grounded LoCoMo questions here; _validate_memsp
            # rebuilds one cumulative policy-written memory per stream and asks
            # every official category 1/2/4 question only after the final session.
            val_files = list(map(str, self.config.data.val_files))
            self._validation_stream_ids = []
            for data_path in val_files:
                infos = pd.read_parquet(data_path, columns=["extra_info"])["extra_info"]
                for info in infos:
                    sid = str(info["stream_id"])
                    if sid not in self._validation_stream_ids:
                        self._validation_stream_ids.append(sid)
            locomo_path = os.path.join(
                os.environ.get("REPO_DIR", "."), "data/raw/locomo10.json"
            )
            category_names = {
                1: "multi_hop",
                2: "temporal",
                3: "open_domain",
                4: "single_hop",
                5: "adversarial",
            }
            self._streaming_validation_questions = {}
            if os.path.exists(locomo_path):
                with open(locomo_path, encoding="utf-8") as handle:
                    samples = json.load(handle)
                for sample in samples:
                    sid = f"locomo_{sample['sample_id']}"
                    if sid not in self._validation_stream_ids:
                        continue
                    questions = []
                    n_sessions = len(self.stream_sessions.get(sid, []))
                    for qa in sample.get("qa", []):
                        category = qa.get("category")
                        answer = qa.get("answer")
                        # Evaluate all answer-bearing categories except adversarial.
                        # Open-domain is both reported separately and included in
                        # the primary category-1/2/3/4 overall F1.
                        if category not in (1, 2, 3, 4) or answer is None:
                            continue
                        evidence_sessions = []
                        for evidence_id in qa.get("evidence", []):
                            match = re.match(r"[DS](\d+):", str(evidence_id), re.I)
                            if match:
                                evidence_sessions.append(int(match.group(1)))
                        distance = (
                            n_sessions - min(evidence_sessions)
                            if evidence_sessions else 0
                        )
                        questions.append({
                            "q": str(qa["question"]),
                            "a": str(answer),
                            "qtype": category_names[category],
                            "kind": "final",
                            "distance": max(0, distance),
                        })
                    self._streaming_validation_questions[sid] = questions
            missing_questions = set(self._validation_stream_ids) - set(
                self._streaming_validation_questions
            )
            if missing_questions:
                raise RuntimeError(
                    "missing official streaming validation questions for "
                    f"{sorted(missing_questions)} in {locomo_path}"
                )

            print(f"[MemSP] stage 4: live proposer enabled={self.live_proposer_enabled}; "
                  f"train updates={self.live_proposer_train_updates}; "
                  f"estimators=qproposer:{self.qprop_adv_estimator},"
                  f"writer:{self.writer_adv_estimator},"
                  f"solver:{self.config.algorithm.adv_estimator}; "
                  f"{len(self.stream_sessions)} streams, qprop_n={self.qprop_n}, "
                  f"unique live questions <= {self.live_questions_max}; "
                  f"streaming val={self._validation_stream_ids}")

        self._factory = None  # lazily constructed gate runner (needs env QUARK_BASE_URL)
        self._judge = None  # lazily constructed (needs env QUARK_BASE_URL/QUARK_MODEL)

        status = self._mem("status", {})
        if self.require_memory_tokenizer and not status.get("tokenizer_enabled"):
            raise RuntimeError(
                "Memory server is using whitespace counts. Restart it with "
                "--tokenizer equal to actor_rollout_ref.model.path."
            )
        actor_tokenizer = os.path.realpath(str(self.config.actor_rollout_ref.model.path))
        server_tokenizer = os.path.realpath(str(status.get("tokenizer_name") or ""))
        if self.require_memory_tokenizer and server_tokenizer != actor_tokenizer:
            raise RuntimeError(
                "Memory server tokenizer does not match the actor snapshot: "
                f"server={server_tokenizer!r}, actor={actor_tokenizer!r}"
            )
        print(f"[MemSP] memory budget counter: {status.get('tokenizer_name') or 'whitespace'}")

    @property
    def judge(self):
        if self._judge is None:
            self._judge = create_sync_llm_judge(
                base_url=os.environ.get(
                    "QUARK_BASE_URLS", os.environ["QUARK_BASE_URL"]
                ),
                api_key=os.environ.get("QUARK_API_KEY", "none"),
                model=os.environ.get("QUARK_MODEL", "judge"),
            )
        return self._judge

    @property
    def factory(self):
        """Gate runner against the frozen judge endpoint (never the learner)."""
        if self._factory is None:
            from quarl.memsp.question_factory import Factory

            self._factory = Factory(
                base_url=os.environ.get(
                    "QUARK_BASE_URLS", os.environ["QUARK_BASE_URL"]
                ),
                model=os.environ.get("QUARK_MODEL", "judge"),
                api_key=os.environ.get("QUARK_API_KEY", "none"),
                n_votes=self._gate_cfg["n_votes"],
                distractors=self._gate_cfg["distractors"],
                necessity_samples=self._gate_cfg["necessity_samples"],
                dedup_threshold=self._gate_cfg["dedup_threshold"],
            )
        return self._factory

    def _judge_pool_metrics(self) -> Dict[str, float]:
        """Cumulative per-endpoint load/latency/token counters for auditing."""
        metrics = {}
        for role, owner in (("sufficiency", self._judge), ("gates", self._factory)):
            pool = getattr(owner, "client_pool", None)
            if pool is None:
                continue
            for index, stats in enumerate(pool.snapshot_metrics()):
                prefix = f"judge_pool/{role}/endpoint_{index}"
                metrics[f"{prefix}/requests_total"] = float(stats["requests"])
                metrics[f"{prefix}/errors_total"] = float(stats["errors"])
                metrics[f"{prefix}/latency_seconds_total"] = float(
                    stats["latency_seconds"]
                )
                metrics[f"{prefix}/prompt_tokens_total"] = float(
                    stats["prompt_tokens"]
                )
                metrics[f"{prefix}/completion_tokens_total"] = float(
                    stats["completion_tokens"]
                )
                metrics[f"{prefix}/mean_latency_seconds"] = (
                    float(stats["latency_seconds"]) / max(1, stats["requests"])
                )
        return metrics

    # ------------------------------------------------------------- memory ops

    def _mem(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.memory_server_url}/{endpoint}"
        r = requests.get(url, timeout=self.memory_server_timeout_s) if endpoint == "status" else requests.post(
            url, json=payload, timeout=self.memory_server_timeout_s
        )
        r.raise_for_status()
        return r.json()

    def _load_dense_entry_constraint(self) -> None:
        """Load the retrieval encoder's exact per-entry token boundary.

        Prefix refresh writes locally, so without this it bypasses the memory
        server's write-time guard and can cache a bank that later crashes when
        seeded for multi-hop retrieval. Refuse a silently approximate counter.
        """
        status = self._mem("status", {})
        if not status.get("dense_retrieval_enabled"):
            return
        if status.get("dense_document_chunking_enabled"):
            return
        limit = status.get("dense_max_position_tokens")
        model_path = status.get("dense_encoder_model_path")
        if not (isinstance(limit, (int, float)) and limit > 0):
            return  # API encoders need not expose a fixed architectural limit.
        if not model_path:
            raise RuntimeError(
                "memory server reports a fixed dense entry limit without its tokenizer path"
            )
        from transformers import AutoTokenizer
        try:
            self._dense_entry_tokenizer = AutoTokenizer.from_pretrained(
                model_path, use_fast=True, trust_remote_code=True
            )
        except Exception as exc:
            raise RuntimeError(
                "could not load the memory server's dense tokenizer; refusing to "
                "build prefix memories with an unenforced entry limit"
            ) from exc
        self.dense_entry_max_tokens = int(limit)

    def _dense_entry_token_count(self, text: str) -> int:
        if self._dense_entry_tokenizer is None:
            return 0
        return len(self._dense_entry_tokenizer(text, truncation=False)["input_ids"])

    def _retrieve_multihop_memory_ids(
        self,
        window_id: str,
        memory_entries: list,
        current_turns: list,
        budget_tokens: int,
    ) -> tuple[list, int]:
        """Retrieve a globally bounded historical pool for the multi-hop proposer.

        Every exact current turn is one query. Results are interleaved by rank
        across queries, deduplicated only by exact memory ID, and capped once
        globally. No semantic merging, score fusion, query rewriting, or
        token-length selection is performed. Returns (selected IDs, unique
        candidate count before the global cap).
        """
        if not memory_entries or not current_turns:
            return [], 0
        episode_id = (
            f"{self.run_namespace}::{window_id}::multihop_retrieval::s{self.global_steps}"
        )
        self._mem("reset", {"episode_id": episode_id})
        try:
            seeded = []
            for entry in memory_entries:
                item = {"op": "add", **entry}
                item["text"] = str(entry.get("fact", entry.get("text", "")))
                seeded.append(item)
            written = self._mem("write", {
                "episode_id": episode_id,
                "entries": seeded,
                "budget_tokens": int(budget_tokens),
                # Reconstructing an already-existing memory state for read-only search,
                # not new writer content -- see memory_server.py's near-duplicate ADD gate.
                "skip_near_duplicate_check": True,
            })
            if not written.get("ok"):
                raise RuntimeError(
                    f"Could not seed multi-hop retrieval store for {window_id}: "
                    f"{written.get('error')}"
                )
            self._mem("commit", {"episode_id": episode_id})
            searched = self._mem("search", {
                "episode_id": episode_id,
                "queries": [span["text"] for span in current_turns],
                "topk": self.multi_hop_cfg["retrieval_topk"],
                "backend": self.multi_hop_cfg["retrieval_backend"],
            })
            from quarl.memsp.live_proposer import deduplicate_retrieved_memory_ids

            candidate_ids = deduplicate_retrieved_memory_ids(searched.get("result", []))
            return (
                candidate_ids[: self.multi_hop_cfg["global_retrieval_topk"]],
                len(candidate_ids),
            )
        finally:
            self._mem("reset", {"episode_id": episode_id})

    def _prefix_budget(self, n_ingested: int, stream_id: Optional[str] = None) -> int:
        """Storage target, distinct from every agent's bounded working context."""
        if self.prefix_budget_ratio > 0 and stream_id in self.stream_sessions:
            from quarl.memsp.stage2_prompts import render_sessions
            intake = render_sessions(self.stream_sessions[stream_id][:n_ingested])
            intake_tokens = len(self.tokenizer.encode(intake, add_special_tokens=False))
            budget = max(self.prefix_budget_base, int(np.ceil(
                self.prefix_budget_ratio * intake_tokens
            )))
        else:
            budget = self.prefix_budget_base + self.prefix_budget_per_session * n_ingested
        return min(self.prefix_budget_cap, budget) if self.prefix_budget_cap > 0 else budget

    def _prompt_length_metrics_for_step(self, step: int) -> Dict[str, float]:
        """Aggregate observational prompt lengths recorded during this step."""
        rows = [length for s, length in self._prompt_length_records if s == step]
        self._prompt_length_records = [
            (s, length) for s, length in self._prompt_length_records if s != step
        ]
        if not rows:
            return {}
        n = float(len(rows))
        max_prompt_length = int(self.config.data.max_prompt_length)
        return {
            "prompt/tokens_mean": sum(rows) / n,
            "prompt/tokens_max": float(max(rows)),
            "prompt/max_length_utilization": max(rows) / max_prompt_length,
            "prompt/rows_checked": n,
        }

    def _refresh_online_prefixes(self) -> Dict[str, float]:
        """Chronologically rebuild canonical prefix states with the current policy.

        Draws `prefix_refresh_n_candidates` independent full-stream rollouts (a
        single deterministic one when n_candidates==1, matching prior behavior
        exactly) and, per stream, keeps the richest candidate whose own writer
        contract-valid rate clears `prefix_refresh_contract_valid_floor` -- see
        the n_candidates comment in __init__ for why. Each candidate is a
        complete, independently-generated trajectory; per-stream selection never
        mixes entries across candidates, so the cached state always remains
        something one coherent writer rollout actually produced.
        """
        n_candidates = self.prefix_refresh_n_candidates
        temperature = 0.0 if n_candidates == 1 else self.prefix_refresh_temperature
        candidates = [
            self._run_one_prefix_refresh_candidate(temperature)
            for _ in range(n_candidates)
        ]

        snapshots: Dict[str, dict] = {}
        totals = Counter()
        refresh_records = []
        retained_streams = 0
        bootstrap_failures = []
        for sid in self.stream_sessions:
            scored = []
            for cand_idx, (cand_snapshots, cand_totals, cand_records, cand_stream_stats) in enumerate(candidates):
                stats = cand_stream_stats.get(sid)
                if stats is None:
                    continue
                scored.append((cand_idx, stats["contract_valid_rate"], stats["final_tokens"]))
            if not scored:
                raise RuntimeError(f"prefix refresh produced no candidate at all for stream={sid}")
            winner_idx = select_prefix_candidate(
                scored, self.prefix_refresh_contract_valid_floor
            )
            if winner_idx is None:
                # Keep the best failed attempt in the raw audit artifact, but
                # never install it as state. At bootstrap there is no safe
                # state to retain, so finish collecting diagnostics and abort.
                audit_idx = max(scored, key=lambda value: (value[1], value[2]))[0]
                _, _, candidate_records, _ = candidates[audit_idx]
                refresh_records.extend({
                    **record,
                    "selected_for_cache": False,
                    "cache_retained": sid in self._online_prefixes,
                } for record in candidate_records if record["stream_id"] == sid)
                if sid in self._online_prefixes:
                    snapshots[sid] = {
                        int(index): [dict(entry) for entry in entries]
                        for index, entries in self._online_prefixes[sid].items()
                    }
                    retained_streams += 1
                    logger.warning(
                        "prefix refresh stream=%s: no candidate cleared floor=%s; "
                        "retaining the previously installed cache",
                        sid, self.prefix_refresh_contract_valid_floor,
                    )
                else:
                    bootstrap_failures.append((sid, max(score[1] for score in scored)))
                continue
            cand_snapshots, cand_totals, cand_records, _ = candidates[winner_idx]
            snapshots[sid] = cand_snapshots[sid]
            totals.update({k: cand_totals.get(f"{sid}::{k}", 0) for k in
                           ("emitted", "invalid", "partial", "zero_op_responses",
                            "applied", "skipped_unknown_id", "skipped_budget")})
            refresh_records.extend({
                **record, "selected_for_cache": True, "cache_retained": False,
            } for record in cand_records if record["stream_id"] == sid)

        if bootstrap_failures:
            refresh_dir = os.path.join(
                os.path.dirname(self.config.trainer.default_local_dir),
                "prefix_refresh_trajectories",
            )
            os.makedirs(refresh_dir, exist_ok=True)
            failed_path = os.path.join(
                refresh_dir, f"step_{self.global_steps:04d}_bootstrap_failed.jsonl"
            )
            with open(failed_path, "w", encoding="utf-8") as handle:
                for record in refresh_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            details = ", ".join(
                f"{sid}={rate:.3f}" for sid, rate in bootstrap_failures
            )
            raise RuntimeError(
                "prefix bootstrap failed the contract-validity floor "
                f"{self.prefix_refresh_contract_valid_floor}: {details}; "
                f"raw attempts saved to {failed_path}"
            )

        self._online_prefixes = snapshots
        self._prefix_refresh_step = self.global_steps
        self._prefix_refresh_requested = False
        n_states = sum(len(v) for v in snapshots.values())
        refresh_dir = os.path.join(
            os.path.dirname(self.config.trainer.default_local_dir),
            "prefix_refresh_trajectories",
        )
        os.makedirs(refresh_dir, exist_ok=True)
        refresh_path = os.path.join(
            refresh_dir, f"step_{self.global_steps:04d}.jsonl"
        )
        with open(refresh_path, "w", encoding="utf-8") as handle:
            for record in refresh_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[MemSP] on-policy prefix refresh at step {self.global_steps}: "
            f"{len(snapshots)} streams, {n_states} states, "
            f"n_candidates={n_candidates}, "
            f"ops={dict(totals)}"
        )
        return {
            "memsp/prefix_refresh": 1.0,
            "memsp/prefix_cache_age": 0.0,
            "memsp/prefix_streams": float(len(snapshots)),
            "memsp/prefix_sessions": float(n_states),
            "memsp/prefix_states": float(n_states),
            "memsp/prefix_ops_applied": float(totals.get("applied", 0)),
            "memsp/prefix_ops_emitted": float(totals.get("emitted", 0)),
            "memsp/prefix_invalid_ops": float(totals.get("invalid", 0)),
            "memsp/prefix_partial_parse_rate": float(
                totals.get("partial", 0) / max(1, n_states)
            ),
            "memsp/prefix_zero_op_rate": float(
                totals.get("zero_op_responses", 0) / max(1, n_states)
            ),
            "memsp/prefix_ops_failed": float(
                totals.get("skipped_unknown_id", 0)
                + totals.get("skipped_budget", 0)
                + totals.get("skipped_entry_limit", 0)
            ),
            "memsp/prefix_refresh_candidates": float(n_candidates),
            "memsp/prefix_refresh_streams_retained": float(retained_streams),
        }

    def _build_validation_prefixes(self) -> Dict[str, dict]:
        """Build a deterministic, validation-only memory snapshot.

        Unlike `_refresh_online_prefixes`, this never reads or writes
        `self._online_prefixes` -- the shared cache training reads from via
        `_replace_with_online_prefixes`. Validation was previously calling
        `_refresh_online_prefixes()` directly whenever the shared cache
        hadn't already been refreshed this exact step, which rebuilds and
        overwrites the ENTIRE shared cache (training streams included, since
        both share one `self.stream_sessions`/`_online_prefixes` keyspace)
        using the training-time refresh settings (e.g. n_candidates=4,
        temperature=0.7 for best-of-4 arms). That meant validation was not
        read-only: whenever it happened to trigger the rebuild, the result
        became the persistent prefix state the NEXT training batch trained
        against, injecting an extra out-of-schedule refresh purely as a side
        effect of `test_freq` timing, and evaluating "how good is a best-of-N
        stochastic pick" rather than "what does this exact checkpoint
        deterministically produce". Fixed 2026-07-21: scope the rebuild to
        only the validation streams, always at temperature=0/n_candidates=1
        (independent of the training-time refresh config), and never assign
        into `self._online_prefixes`.
        """
        original_stream_sessions = self.stream_sessions
        try:
            self.stream_sessions = {
                sid: original_stream_sessions[sid] for sid in self._validation_stream_ids
            }
            snapshots, _totals, _records, _stats = self._run_one_prefix_refresh_candidate(0.0)
        finally:
            self.stream_sessions = original_stream_sessions
        return snapshots

    def _run_one_prefix_refresh_candidate(
        self, temperature: float
    ) -> Tuple[Dict[str, dict], Dict[str, float], List[dict], Dict[str, dict]]:
        """Chronologically rebuild one independent candidate prefix state.

        Returns (snapshots, totals-keyed-by-'stream::field', refresh_records,
        per_stream_stats) where per_stream_stats[sid] holds this candidate's own
        contract_valid_rate and final token count for that stream, used by the
        caller to select the best candidate per stream.
        """
        from quarl.memsp.stage2_prompts import (
            WRITER_OPS_SYSTEM, WRITER_OPS_TEMPLATE, apply_ops_locally,
            attach_provenance, parse_ops, render_memory, render_sessions, retrieve_entries,
            validate_operation_targets,
        )

        states = {sid: [] for sid in self.stream_sessions}
        next_ids = {sid: 0 for sid in self.stream_sessions}
        snapshots = {sid: {} for sid in self.stream_sessions}
        totals = Counter()
        stream_contract_counts = {sid: [0, 0] for sid in self.stream_sessions}  # [valid, total]
        refresh_records = []
        world_size = self.actor_rollout_wg.world_size
        max_sessions = max(len(v) for v in self.stream_sessions.values())
        timing: Dict[str, float] = {}

        for t in range(max_sessions):
            active = [sid for sid, sessions in self.stream_sessions.items() if t < len(sessions)]
            if not active:
                break
            rows = []
            for slot, sid in enumerate(active):
                session = self.stream_sessions[sid][t]
                budget = self._prefix_budget(t + 1, sid)
                # The writer only ever sees a retrieval-relevant SLICE of the
                # bank (`working`, below) -- without an explicit bank-wide
                # token count it has no way to tell "plenty of room" from
                # "already near budget" and can only guess blindly at whether
                # to add freely or consolidate first.
                bank_tokens = sum(
                    len(self.tokenizer.encode(charged_text(e), add_special_tokens=False))
                    for e in states[sid]
                )
                working = retrieve_entries(
                    states[sid], render_sessions([session]), self.writer_retrieval_topk
                )
                session_text = render_sessions([session])
                prompt = WRITER_OPS_TEMPLATE.format(
                    budget=budget,
                    bank_tokens=bank_tokens,
                    bank_entries=len(states[sid]),
                    shown_entries=len(working),
                    memory=render_memory(working),
                    sessions=session_text,
                ) + self._writer_reward_contract()
                messages = [
                    {"role": "system", "content": WRITER_OPS_SYSTEM},
                    {"role": "user", "content": prompt},
                ]
                rows.append({
                    "data_source": "memsp_prefix_refresh",
                    "prompt": messages,
                    "ability": "memory-maintenance",
                    "reward_model": {"style": "rule", "ground_truth": {"target": ["<refresh>"]}},
                    "extra_info": {
                        "index": slot, "refresh_stream_id": sid,
                        "need_tools_kwargs": False,
                    },
                })
            # Worker dispatch requires a world-size multiple. Padding duplicates
            # generation only; padded responses are ignored below.
            real_count = len(rows)
            while len(rows) % world_size:
                padded = dict(rows[-1])
                padded["extra_info"] = dict(rows[-1]["extra_info"])
                padded["extra_info"]["index"] = len(rows)
                padded["extra_info"]["refresh_stream_id"] = "__padding__"
                rows.append(padded)
            refresh_batch = self._prepare_solving_batch_from_data(rows)
            generated = self._generate_role_trajectories(
                refresh_batch, timing, phase="prefix_refresh", n=1, temperature=temperature
            )
            raw_responses = self.tokenizer.batch_decode(
                generated.batch["responses"], skip_special_tokens=True
            )
            responses = [strip_leading_think(r) for r in raw_responses]
            for idx, sid in enumerate(active[:real_count]):
                session = self.stream_sessions[sid][t]
                parsed_ops, diagnostics = parse_ops(
                    responses[idx], return_diagnostics=True
                )
                try:
                    ops = [attach_provenance(op, [session]) for op in parsed_ops]
                except (TypeError, ValueError) as exc:
                    ops = []
                    diagnostics.update({
                        "partial": True, "contract_valid": False,
                        "invalid_operations": max(1, len(parsed_ops)),
                        "error": f"invalid_provenance:{exc}",
                    })
                target_error = validate_operation_targets(
                    ops, (entry.get("id") for entry in states[sid])
                )
                if target_error:
                    ops = []
                    diagnostics.update({
                        "partial": True, "contract_valid": False,
                        "invalid_operations": max(1, len(parsed_ops)),
                        "valid_operations": 0, "valid_operation_frac": 0.0,
                        "error": target_error,
                    })
                totals[f"{sid}::emitted"] += len(ops)
                totals[f"{sid}::invalid"] += int(diagnostics.get("invalid_operations", 0))
                totals[f"{sid}::partial"] += int(bool(diagnostics.get("partial", False)))
                totals[f"{sid}::zero_op_responses"] += int(not ops)
                stream_contract_counts[sid][0] += int(bool(diagnostics.get("contract_valid", False)))
                stream_contract_counts[sid][1] += 1
                states[sid], next_ids[sid], stats = apply_ops_locally(
                    states[sid], ops, self._prefix_budget(t + 1, sid), next_ids[sid],
                    count_tokens=lambda text: len(
                        self.tokenizer.encode(text, add_special_tokens=False)
                    ),
                    entry_token_limit=self.dense_entry_max_tokens,
                    count_entry_tokens=self._dense_entry_token_count,
                )
                snapshots[sid][t] = [dict(entry) for entry in states[sid]]
                for k, v in stats.items():
                    totals[f"{sid}::{k}"] += v
                refresh_records.append({
                    "step": self.global_steps,
                    "stream_id": sid,
                    "session_index": t,
                    "session_id": session.get("session_id"),
                    "raw_response": raw_responses[idx],
                    "response": responses[idx],
                    "leading_think_present": raw_responses[idx].lstrip().startswith("<think>"),
                    "leading_think_closed": "</think>" in raw_responses[idx],
                    "operations_emitted": len(ops),
                    "parse_diagnostics": diagnostics,
                    "apply_stats": stats,
                    "memory_entries": len(states[sid]),
                    "memory_tokens": sum(
                        len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
                        for entry in states[sid]
                    ),
                })

        per_stream_stats = {}
        for sid in self.stream_sessions:
            valid, total = stream_contract_counts[sid]
            final_tokens = 0
            if snapshots[sid]:
                last_t = max(snapshots[sid])
                final_tokens = sum(
                    len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
                    for entry in snapshots[sid][last_t]
                )
            per_stream_stats[sid] = {
                "contract_valid_rate": valid / max(1, total),
                "final_tokens": final_tokens,
            }
        return snapshots, totals, refresh_records, per_stream_stats

    def _replace_with_online_prefixes(self, batch: DataProto) -> DataProto:
        """Retokenize episode prompts using the latest refreshed prefix states."""
        if not self.prefix_refresh_enabled or not self._online_prefixes:
            return batch
        from quarl.memsp.stage2_prompts import (
            WRITER_OPS_SYSTEM, WRITER_OPS_TEMPLATE, render_memory, render_sessions,
            retrieve_entries,
        )

        rows = []
        for ei in batch.non_tensor_batch["extra_info"]:
            ei = dict(ei)
            sid, k, j = ei["stream_id"], int(ei["k"]), int(ei["j"])
            prefix = self._online_prefixes.get(sid, {}).get(k - 1, []) if k > 0 else []
            ei["mk_entries"] = json.dumps(prefix, ensure_ascii=False)
            # One number for everything: shown to the writer in-prompt,
            # mechanically enforced by the memory server, and used as the
            # reward's size-penalty denominator. No separate capacity/slack.
            target_tokens = self._prefix_budget(k + j, sid)
            ei["memory_target_tokens"] = target_tokens
            ei["budget_words"] = target_tokens
            new_sessions = self.stream_sessions[sid][k : k + j]
            working = retrieve_entries(
                prefix, render_sessions(new_sessions), self.writer_retrieval_topk
            )
            bank_tokens = sum(
                len(self.tokenizer.encode(charged_text(e), add_special_tokens=False))
                for e in prefix
            )
            prompt = WRITER_OPS_TEMPLATE.format(
                budget=ei["memory_target_tokens"],
                bank_tokens=bank_tokens,
                bank_entries=len(prefix),
                shown_entries=len(working),
                memory=render_memory(working),
                sessions=render_sessions(new_sessions),
            ) + self._writer_reward_contract()
            rows.append({
                "data_source": "memsp_stage4_online",
                "prompt": [
                    {"role": "system", "content": WRITER_OPS_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "ability": "memory-maintenance",
                "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
                "extra_info": ei,
            })
        return self._prepare_solving_batch_from_data(rows)

    def _writer_reward_contract(self) -> str:
        """Tell the policy the exact causal signal assigned to its own output."""
        delta = "post-write minus pre-write" if self.writer_delta_f1 else "post-write"
        balance = (
            "averaged within question type and then equally across represented types"
            if self.writer_type_balanced_reward else
            "averaged across all probe questions"
        )
        entry_limit_rule = (
            f"- Every individual rendered memory entry must fit the retrieval encoder's hard "
            f"limit of {self.dense_entry_max_tokens} tokens. An ADD/UPDATE exceeding it rejects "
            "the complete transaction; keep answer-bearing facts atomic instead of consolidating "
            "many facts into one long entry.\n"
            if self.dense_entry_max_tokens else ""
        )
        return (
            "\n\nEXACT TRAINING REWARD FOR THIS RUN:\n"
            f"- The exact emitted transaction is scored; there is no JSON repair or judge-authored rewrite.\n"
            f"- If the transaction contract is invalid, reward = {self.writer_invalid_penalty:g}.\n"
            f"- Otherwise, per-probe content reward = "
            f"{1.0 - self.writer_grounded_credit:g} * ({delta} solver token-F1) + "
            f"{self.writer_grounded_credit:g} * ({delta} grounded-memory sufficiency), {balance}.\n"
            f"- Final reward subtracts {self.mu:g} * "
            f"({delta} memory tokens) / the stated memory-token budget. A true no-op has zero "
            "causal content and size credit in delta mode.\n" + entry_limit_rule +
            "Therefore preserve exact answer-bearing facts, avoid duplicate growth, and do not trade "
            "correctness for a superficially smaller bank.\n"
        )

    def _commit_memories_stage2(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Stage 2: seed the episode store with cached M_k, apply the writer's
        ADD/UPDATE/DELETE ops as one atomic server transaction, then commit."""
        from quarl.memsp.stage2_prompts import (
            attach_provenance, parse_ops, update_retention_score,
            validate_operation_targets, validate_update,
        )

        responses = self.tokenizer.batch_decode(writer_batch.batch["responses"], skip_special_tokens=True)
        responses = [strip_leading_think(r) for r in responses]
        extras = writer_batch.non_tensor_batch["extra_info"]

        records = []
        for i, (resp, ei) in enumerate(zip(responses, extras)):
            eid = f"{self.run_namespace}::{ei['window_id']}::r{i}::s{self.global_steps}"
            # Episode stores are disposable trajectory scratch state.  A resumed
            # checkpoint legitimately replays the same global step and therefore
            # the same deterministic episode id; clear any committed residue
            # from an interrupted attempt before seeding it again.
            self._mem("reset", {"episode_id": eid})
            mk = json.loads(ei["mk_entries"])
            # per-episode budget schedule (grows with sessions ingested); fall back
            # to the flat config budget for pre-schedule datasets
            budget = int(ei.get("budget_words", self.memory_budget))
            target = int(ei.get("memory_target_tokens", budget))
            if mk:
                # The memory service accepts the common write transport (`text`),
                # while refreshed prefix caches persist the leak-safe structured
                # schema (`fact`). Preserve all structured fields but adapt the
                # answer-bearing field at this boundary.
                seed_entries = []
                for entry in mk:
                    seeded = {"op": "add", **entry}
                    seeded["text"] = str(entry.get("fact", entry.get("text", "")))
                    seed_entries.append(seeded)
                seed_out = self._mem("write", {
                    "episode_id": eid,
                    "entries": seed_entries,
                    "budget_tokens": budget,
                    # Reconstructing an already-existing cached prefix state, not new
                    # writer content -- see memory_server.py's near-duplicate ADD gate.
                    "skip_near_duplicate_check": True,
                })
            else:
                # touch the store so budget is registered even for empty prefixes
                seed_out = self._mem(
                    "write", {"episode_id": eid, "entries": [], "budget_tokens": budget}
                )
            if not seed_out.get("ok") and "committed" in str(seed_out.get("error", "")):
                # Observed race: this exact episode id was left committed by a
                # zombie/duplicate process from a crash-restart cycle (the
                # reset above should have cleared it, but didn't win the
                # race). Reset and retry once before giving up -- crashing
                # all of distributed training over one contended episode id
                # is worse than a single retried write.
                logger.warning(
                    f"episode {eid} was already committed after reset; retrying once"
                )
                self._mem("reset", {"episode_id": eid})
                retry_payload = {
                    "episode_id": eid,
                    "entries": seed_entries if mk else [],
                    "budget_tokens": budget,
                    "skip_near_duplicate_check": True,
                }
                seed_out = self._mem("write", retry_payload)
            if not seed_out.get("ok"):
                raise RuntimeError(
                    f"Could not seed cached memory for {eid}: {seed_out.get('error')} "
                    f"(rebuild the prefix cache with the policy tokenizer)"
                )
            sid, k, j = ei.get("stream_id"), int(ei.get("k", 0)), int(ei.get("j", 1))
            source_sessions = self.stream_sessions.get(sid, [])[k : k + j]
            parsed_ops, parse_diagnostics = parse_ops(resp, return_diagnostics=True)
            partial_parse = bool(parse_diagnostics.get("partial", False))
            invalid_ops = int(parse_diagnostics.get("invalid_operations", 0))
            valid_op_frac = float(parse_diagnostics.get("valid_operation_frac", 1.0))
            try:
                ops = [attach_provenance(op, source_sessions) for op in parsed_ops]
            except (TypeError, ValueError) as exc:
                ops = []
                parse_diagnostics.update({
                    "partial": True, "contract_valid": False,
                    "invalid_operations": max(1, len(parsed_ops)),
                    "error": f"invalid_provenance:{exc}",
                })
                partial_parse = True
                invalid_ops = max(1, len(parsed_ops))
                valid_op_frac = 0.0
            # Shadow-only semantic audit. Do not veto the action here: a
            # lexical or LLM semantic gate would bias UPDATE behavior and hide
            # its real downstream consequences. Provenance/target integrity is
            # hard-validated below; suspicious same-entry merges execute and
            # must win or lose through delta-F1 and retention probes.
            # update_retention_score is the recall-oriented complement to the
            # overlap check above: validate_update's min(old,new)-normalized
            # ratio can score 1.0 on an update that drops most of the old
            # fact's detail (a short new text that's a pure subset of the old
            # one's words trivially maximizes that ratio). Retention divides
            # by the OLD content-word count instead, so silent compression
            # shows up directly. Diagnostic only, same shadow status as the
            # warnings above -- logged per this cycle's writer-reward
            # investigation (2026-08-04), not yet gated or reward-weighted.
            semantic_update_warnings = []
            update_retention_scores = []
            old_by_id = {
                str(entry.get("id")): entry for entry in mk
                if entry.get("id") is not None
            }
            for op in ops:
                if op.get("op") != "update" or op.get("id") not in old_by_id:
                    continue
                valid_update, reason = validate_update(old_by_id[op["id"]], op)
                if not valid_update:
                    semantic_update_warnings.append({"id": op["id"], "reason": reason})
                update_retention_scores.append(
                    update_retention_score(old_by_id[op["id"]], op)
                )
            # Only ids exposed in the pre-write bank are addressable. Otherwise
            # an invented id can mutate/delete an ADD allocated earlier in this
            # same response when operations are sent sequentially.
            addressable_ids = {
                str(entry.get("id")) for entry in mk if entry.get("id") is not None
            }
            target_error = validate_operation_targets(ops, addressable_ids)
            if target_error:
                ops = []
                parse_diagnostics.update({
                    "partial": True, "contract_valid": False,
                    "invalid_operations": max(1, len(parsed_ops)),
                    "valid_operations": 0, "valid_operation_frac": 0.0,
                    "error": target_error,
                })
                partial_parse = True
                invalid_ops = max(1, len(parsed_ops))
                valid_op_frac = 0.0
            overflow, applied = False, 0
            op_failures = Counter()
            if ops:
                out = self._mem("write", {
                    "episode_id": eid, "entries": ops,
                    "near_duplicate_gate_disabled": self.disable_near_duplicate_gate,
                })
                if out.get("ok"):
                    skipped = out.get("near_duplicates_skipped") or []
                    applied = len(ops) - len(skipped)
                    if skipped:
                        # Partial credit, not a contract failure: every op that
                        # wasn't a near-duplicate still applied (server-side
                        # change 2026-08-04). This is a content-quality signal
                        # on the specific skipped facts, not a format
                        # violation -- contract_valid/partial_parse are left
                        # alone so the writer isn't penalized as if the whole
                        # response were malformed.
                        op_failures["near_duplicate"] = len(skipped)
                else:
                    error = str(out.get("error", ""))
                    if "budget" in error:
                        overflow = True
                        op_failures["budget"] = 1
                    elif "entry too large for dense encoder" in error:
                        op_failures["dense_entry_limit"] = 1
                        parse_diagnostics.update({
                            "partial": True,
                            "contract_valid": False,
                            "error": "dense_entry_token_limit",
                        })
                        partial_parse, invalid_ops, valid_op_frac = (
                            True, max(1, len(ops)), 0.0
                        )
                    elif "unknown id" in error:
                        # Prevalidation should make this unreachable. Treat it
                        # as a response contract failure, never partial credit.
                        op_failures["unknown_id"] = 1
                        parse_diagnostics.update({
                            "partial": True, "contract_valid": False,
                            "error": "server_unknown_target_id",
                        })
                        partial_parse, invalid_ops, valid_op_frac = True, max(1, len(ops)), 0.0
                    elif "near-duplicate of existing entry" in error:
                        op_failures["near_duplicate"] = 1
                        parse_diagnostics.update({
                            "partial": True, "contract_valid": False,
                            "error": "server_near_duplicate_add",
                        })
                        partial_parse, invalid_ops, valid_op_frac = True, max(1, len(ops)), 0.0
                    else:
                        op_failures["other"] = 1
            self._mem("commit", {"episode_id": eid})
            dump = self._mem("dump", {"episode_id": eid})
            from quarl.memsp.stage2_prompts import solver_view
            mem_entries = dump.get("entries", [])
            records.append({
                "episode_id": eid,
                "window_id": ei["window_id"],
                "entries": mem_entries,
                "n_tokens": dump.get("total_tokens", 0),
                "capacity": budget,
                "budget": target,
                "overflow": overflow,
                "n_ops": len(ops),
                "n_ops_applied": applied,
                # Operation mix, so consolidation behaviour is visible rather
                # than inferred. Real w2_qprop32 writes were 541 add / 24 update
                # / 0 delete: memory is effectively append-only, which no
                # existing metric would have revealed.
                "op_kinds": Counter(str(o.get("op", "add")) for o in ops),
                "partial_parse": partial_parse,
                "invalid_ops": invalid_ops,
                "valid_op_frac": valid_op_frac,
                "parse_error": parse_diagnostics.get("error"),
                "contract_valid": bool(parse_diagnostics.get("contract_valid", False)),
                "op_failures": dict(op_failures),
                "semantic_update_warnings": semantic_update_warnings,
                "update_retention_scores": update_retention_scores,
                "memory_text": "\n".join(f"- {solver_view(e)}" for e in mem_entries),
            })
        return records

    def _commit_baseline_memories_stage2(
        self, writer_batch: DataProto
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Seed-only (no ops applied) commit of the PRE-write memory state, once
        per unique dialog rather than once per writer candidate.

        All writer_n candidates for one dialog share the same starting
        mk_entries (the batch is expanded by repeating each dialog row
        writer_n times before generation), so this only needs to run once per
        dialog. Used to compute delta-F1 (`writer_delta_f1`): the solver's F1
        against this baseline is the counterfactual "what could already be
        answered before this turn's write" that gets subtracted from
        post-write F1, isolating each write's own causal contribution.

        Returns (baseline_records, group_index) where group_index[i] is the
        index into baseline_records for writer candidate i's dialog -- i.e.
        the mapping needed to look up the right baseline F1 for every
        candidate sharing that dialog.
        """
        from quarl.memsp.stage2_prompts import solver_view

        extras = writer_batch.non_tensor_batch["extra_info"]
        window_to_baseline_idx: Dict[str, int] = {}
        records: List[Dict[str, Any]] = []
        group_index: List[int] = []
        for i, ei in enumerate(extras):
            wid = ei["window_id"]
            if wid in window_to_baseline_idx:
                group_index.append(window_to_baseline_idx[wid])
                continue
            eid = f"{self.run_namespace}::{wid}::baseline::s{self.global_steps}"
            self._mem("reset", {"episode_id": eid})
            mk = json.loads(ei["mk_entries"])
            budget = int(ei.get("budget_words", self.memory_budget))
            target = int(ei.get("memory_target_tokens", budget))
            if mk:
                seed_entries = []
                for entry in mk:
                    seeded = {"op": "add", **entry}
                    seeded["text"] = str(entry.get("fact", entry.get("text", "")))
                    seed_entries.append(seeded)
                seed_out = self._mem("write", {
                    "episode_id": eid, "entries": seed_entries, "budget_tokens": budget,
                    # Reconstructing an already-existing memory state for a baseline
                    # comparison, not new writer content -- see memory_server.py's
                    # near-duplicate ADD gate.
                    "skip_near_duplicate_check": True,
                })
            else:
                seed_out = self._mem(
                    "write", {"episode_id": eid, "entries": [], "budget_tokens": budget}
                )
            if not seed_out.get("ok") and "committed" in str(seed_out.get("error", "")):
                self._mem("reset", {"episode_id": eid})
                seed_out = self._mem("write", {
                    "episode_id": eid, "entries": seed_entries if mk else [],
                    "budget_tokens": budget,
                    "skip_near_duplicate_check": True,
                })
            if not seed_out.get("ok"):
                raise RuntimeError(
                    f"Could not seed baseline memory for {eid}: {seed_out.get('error')}"
                )
            self._mem("commit", {"episode_id": eid})
            dump = self._mem("dump", {"episode_id": eid})
            mem_entries = dump.get("entries", [])
            idx = len(records)
            records.append({
                "episode_id": eid,
                "window_id": wid,
                "entries": mem_entries,
                "n_tokens": dump.get("total_tokens", 0),
                "capacity": budget,
                "budget": target,
                "memory_text": "\n".join(f"- {solver_view(e)}" for e in mem_entries),
            })
            window_to_baseline_idx[wid] = idx
            group_index.append(idx)
        return records, group_index

    def _commit_memories(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Parse writer responses, write entry-by-entry (prefix kept on overflow), commit.

        Returns one record per writer trajectory:
          {episode_id, window_id, entries, n_tokens, overflow, memory_text}
        """
        return self._commit_memories_stage2(writer_batch)

    # ------------------------------------------------------------- judge hook

    def _judge_sufficiency(
        self,
        mem_records: List[dict],
        questions_per_mem: List[List[dict]],
        *,
        store_rationale: bool = True,
    ) -> List[List[int]]:
        """Judge whether the complete post-operation memory contains the answer.

        This is deliberately retrieval-independent: retrieval/query formulation is
        part of the solver's job and must not create false negative writer rewards.
        Current memory targets fit the frozen judge context; oversized production
        banks require a separate chunked evaluator rather than silent top-k gating.
        """
        # Cycle-padding can place the same question into several slots. Judge
        # each unique (memory, question, answer) once and fan the verdict back
        # out: duplicate slots must not receive inconsistent stochastic votes
        # or multiply judge cost.
        task_locations: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = {}
        for i, (rec, qs) in enumerate(zip(mem_records, questions_per_mem)):
            for j, q in enumerate(qs):
                key = (rec["memory_text"], q["q"], q["a"])
                task_locations.setdefault(key, []).append((i, j))
        tasks = list(task_locations)
        c = [[0] * len(qs) for qs in questions_per_mem]
        # Rationale is stored on self (keyed by the same (i,j) shape as c)
        # rather than threaded through every call site's return type, so the
        # dump step can log WHY a judge call failed, not just its 0/1 verdict
        # -- distinguishing real writer gaps from judge false negatives has
        # otherwise only been possible via manual exact-match cross-checks.
        rationale = [[""] * len(qs) for qs in questions_per_mem]

        def run(t):
            mem, q, a = t
            if not mem.strip():
                return t, 0, "empty memory"
            # sufficiency_check deliberately raises when a majority of its own
            # votes fail (never turn a dead judge into a silent writer-learning
            # signal -- see its docstring). But a momentary overload spike
            # (e.g. several runs' val_before_train hitting the judge at once
            # right after a synchronized restart) looks identical to a truly
            # broken judge on a single attempt. Retry a couple times with a
            # short backoff before treating it as the real thing; if it's
            # STILL failing after that, let it propagate and abort -- that
            # case (e.g. wrong JUDGE_MODEL) really should crash loudly rather
            # than silently teach the writer everything is insufficient.
            last_exc = None
            n_attempts = 4
            for attempt in range(n_attempts):
                try:
                    out = self.judge.sufficiency_check(
                        mem, q, a, n_votes=self.judge_n_votes, method=self.judge_method
                    )
                    detail = str((out.get("details") or [""])[0])[:200]
                    return t, int(out["sufficient"]), detail
                except RuntimeError as e:
                    last_exc = e
                    if attempt < n_attempts - 1:
                        backoff = 10 * (attempt + 1)
                        logger.warning(
                            f"judge sufficiency check failed (attempt {attempt + 1}/{n_attempts}): "
                            f"{e} -- retrying in {backoff}s"
                        )
                        time.sleep(backoff)
            raise last_exc

        with ThreadPoolExecutor(max_workers=self.judge_workers) as ex:
            for key, v, d in ex.map(run, tasks):
                for i, j in task_locations[key]:
                    c[i][j] = v
                    rationale[i][j] = d
        if store_rationale:
            self._last_judge_rationale = rationale
        return c

    # ------------------------------------------------------------- solver data

    SOLVER_SYSTEM = (
        "You are an accurate personal-memory assistant. Answer only from memory evidence, "
        "reason carefully about speaker identity and time, and never invent missing facts."
    )
    # LoCoMo resolves mechanically precise relative times against the recording
    # timestamp ("yesterday" recorded 8 May -> gold 7 May), but retains anchored
    # wording for genuinely imprecise relations ("a few days before 19 August").
    # Copying the recording date is the dominant observed temporal error.
    TIME_ANSWER_RULE = (
        "For a question about when something happened, return only the event time. If the evidence "
        "states an explicit date, use it. Resolve mechanically precise relative expressions against "
        "the entry's recorded timestamp: 'yesterday' recorded on 8 May 2023 means 7 May 2023, and "
        "'last year' recorded in 2023 means 2022. Do not copy the recording date as the event date. "
        "For an imprecise relation that has no unique day, keep the shortest anchored form, such as "
        "'a few days before 19 August 2023' or 'the weekend before 17 October 2023'. Never answer "
        "with a bare relative expression such as 'yesterday' or 'last year'."
    )
    ANSWER_SPAN_RULE = (
        "Return the MINIMUM answer span that directly fills the question, not a sentence. Usually "
        "this is 1-5 words, although a requested list may be longer. Do not repeat the person's name, "
        "the question's wording, supporting details, reasons, or an unrequested date. For yes/no and "
        "counts, answer only 'Yes'/'No' or the number. For a title, activity, place, object, ailment, "
        "or field, output only that value. Before closing <answer>, delete every word that is not "
        "needed to identify the requested value."
    )
    SOLVER_TEMPLATE = (
        "Your long-term memory about past conversations:\n{memory}\n\n"
        "Answer using ONLY this memory. Identify who each fact is about; do not confuse a "
        "mentioned person with the speaker. For mutable states, prefer the latest evidence "
        "that is valid for the date asked, while preserving older historical facts. "
        + TIME_ANSWER_RULE +
        " If the "
        "memory is insufficient, do not guess. Reason briefly inside <think> and </think>, "
        "then follow this final-answer rule: " + ANSWER_SPAN_RULE + " Give the final answer "
        "inside <answer> and </answer>.\n\nQuestion: {question}"
    )
    # M6.4: retrieval mode for memories too large to show in full — the model
    # searches with <search>query</search>; top entries return in <information>
    SOLVER_SEARCH_TEMPLATE = (
        "You have a long-term memory store about past conversations. It is too large to "
        "show in full, so you must SEARCH it: emit a query inside <search> and </search> "
        "and the top matching memory entries will be returned inside <information> and "
        "</information>. Search for EVIDENCE using person names plus distinctive event, object, "
        "place, or time keywords. Avoid generic metadata-only queries when the question provides "
        "an entity or event; for a session-date question, include any available people or event "
        "terms. Never fabricate a date in a query and never emit an empty query. "
        "Every search result reports the remaining search-call budget. When it reaches zero or "
        "reports that the budget is exhausted, stop searching and answer from the evidence already "
        "returned; do not issue another search. "
        "If the question asks about TWO separate facts (e.g. comparing two things, or combining "
        "an earlier fact with a later one), search for each fact SEPARATELY with its own query "
        "rather than one query trying to cover both -- a single search rarely retrieves two "
        "unrelated facts at once. "
        "If results are poor, your next query must be a genuinely different reformulation, not a "
        "near-duplicate: try a synonym or paraphrase of the key terms (e.g. \"camping trip\" for "
        "\"camped\"), drop a term that may not match the memory's exact wording, or search a "
        "different entity/event mentioned in the question. A second query that only drops or "
        "reorders a couple of words from the first (e.g. \"Sam first second doctor appointment "
        "months lapsed\" -> \"Sam doctor appointment months lapsed\") is not a real reformulation "
        "and will likely return the same results. "
        "Identify who "
        "each fact is about; do not confuse mentioned people with speakers. For mutable states, "
        "use evidence valid for the date asked. "
        + TIME_ANSWER_RULE +
        " Use ONLY "
        "retrieved memory evidence and do not guess when it is insufficient. Then reason briefly "
        "inside <think> and </think>, then follow this final-answer rule: "
        + ANSWER_SPAN_RULE + " Give the final answer "
        "inside <answer> and </answer>.\n\n"
        "Question: {question}"
    )

    def _solver_reward_contract(self, search_mode: bool) -> str:
        search_rule = (
            "Because this row is in search mode, reward is forced to 0 unless you make at least "
            "one complete, well-formed <search>...</search> call and every attempted search tag is "
            "well formed. "
            if search_mode else
            "This row has memory in context, so a search call is not required. "
        )
        return (
            "\n\nEXACT TRAINING REWARD FOR THIS RUN: Only the text inside exactly one complete "
            "<answer>...</answer> pair is scored; malformed, missing, or multiple answer pairs score "
            "0. Answer token-F1 lowercases and ignores punctuation and the articles a/an/the, but every "
            "other extra word inside <answer> lowers precision. Text outside <answer> is not part of "
            "answer F1. Temporal answers that parse to the same calendar day receive equivalent date "
            "credit; no relative-date expression or answer text is rewritten for you. "
            + search_rule +
            f"Your solver-policy reward is max(0, raw answer F1 - "
            f"{self.solver_search_efficiency_penalty:g} * wasted search calls). A search is wasted "
            "when it returns no new memory entry, including no-results, already-searched, near-duplicate, "
            "invalid-query, or exhausted-budget notices. The raw unshaped F1 is what credits the writer "
            "and proposer, so your generated answer and tool behavior remain separately auditable."
        )

    def _select_solver_update_rows(self, extra, acc) -> List[int]:
        """Choose which solver branches reach the optimizer.

        The requirement is two-sided: never train on a question the memory
        cannot answer, and never reject one it can. The three modes differ only
        in how "can be answered" is decided.

        ``judge`` (default, historical): trust the frozen sufficiency judge's
        prediction. It fails both halves. It admits 928 all-zero groups -- no
        rollout scored anything, so there is no evidence the question was
        answerable at all -- while rejecting 1,201 groups that carried genuine
        within-group reward variance, and 6.7% of the branches it rejects were
        answered at F1>=0.8 from the very memory it called insufficient.

        ``solvable``: decide from what actually happened. A group is admitted
        when at least one of its rollouts scored above zero, which is direct
        evidence the memory supported an answer; an all-zero group is dropped
        outright. Dropping matters beyond the advantage being zero: this
        project already established for the writer that "assigning zero reward
        is insufficient because entropy/KL gradients could still update the
        policy", and the same reasoning applies here. This mode is the one that
        matches the stated requirement, and it removes the frozen judge from the
        solver's training-data decision entirely, along with its qtype skew
        (retention passes at 0.801 versus temporal at 0.490) and its 28.5x
        per-step swing in trained rows.

        ``frontier`` (default): Skill-Self-Play's curriculum rule. Admit a group
        only when its empirical solver success rate lies inside
        ``[frontier_lo, frontier_hi]``. This drops both ends for different
        reasons: an all-zero group is no evidence the question was answerable at
        all (37.9% of measured groups), and an all-correct group has nothing left
        to teach. Neither is safe to merely zero out, because entropy/KL
        gradients still move the policy on any retained row.

        ``none``: admit everything, relying only on GRPO's group centering.
        Kept as the explicit no-filter control.
        """
        n = len(extra)
        if self.solver_branch_filter == "none":
            return list(range(n))
        if self.solver_branch_filter == "judge":
            return [k for k in range(n) if extra[k]["judge_pass"] == 1]
        if self.solver_branch_filter == "frontier":
            keep = {
                key for key, scores in (acc or {}).items()
                if scores
                and self.frontier_lo <= (sum(scores) / len(scores)) <= self.frontier_hi
            }
        else:
            keep = {
                key for key, scores in (acc or {}).items()
                if scores and max(scores) > 0.0
            }
        return [
            k for k in range(n)
            if (int(extra[k]["writer_idx"]), int(extra[k]["q_idx"])) in keep
        ]

    @staticmethod
    def _judge_rationale_at(rationales, writer_idx: int, question_idx: int) -> str:
        """Return an optional judge rationale without coupling solver assembly to judging.

        Training questions normally pass through the sufficiency judge, whereas official
        streaming-validation questions deliberately do not.  The solver input contract is
        otherwise identical, so missing or shorter rationale grids are expected here.
        """
        if not isinstance(rationales, list) or writer_idx >= len(rationales):
            return ""
        row = rationales[writer_idx]
        if not isinstance(row, list) or question_idx >= len(row):
            return ""
        return str(row[question_idx] or "")

    def _assemble_solver_branches(
        self,
        mem_records: List[dict],
        questions_per_mem: List[List[dict]],
        c: List[List[int]],
        *,
        shuffle_seed: Optional[int] = None,
    ) -> Tuple[Optional[DataProto], List[dict]]:
        rows = []
        for i, (rec, qs) in enumerate(zip(mem_records, questions_per_mem)):
            # M6.4 hybrid: small memories are read in-context (attention beats
            # retrieval when it fits); large ones must be searched via the tool
            memory_words = len(rec["memory_text"].split())
            search_mode = self.solver_search_threshold == 0 or memory_words > self.solver_search_threshold
            for j, q in enumerate(qs):
                if search_mode:
                    user = self.SOLVER_SEARCH_TEMPLATE.format(question=q["q"])
                else:
                    user = self.SOLVER_TEMPLATE.format(
                        memory=rec["memory_text"] or "- (empty)", question=q["q"])
                user += self._solver_reward_contract(search_mode)
                rows.append({
                    "data_source": "memsp_solver",
                    "prompt": [
                        {"role": "system", "content": self.SOLVER_SYSTEM},
                        {"role": "user", "content": user},
                    ],
                    "ability": "memory-qa",
                    "reward_model": {"style": "rule", "ground_truth": {"target": [q["a"]]}},
                    "extra_info": {
                        "index": len(rows),
                        "episode_id": rec["episode_id"],
                        "writer_idx": i,
                        "q_idx": j,
                        "question": q["q"],
                        "answer": q["a"],
                        "qtype": q.get("qtype", ""),
                        "proposer_candidate_idx": q.get("_prop_k"),
                        "judge_pass": int(c[i][j]),
                        "judge_rationale": self._judge_rationale_at(
                            getattr(self, "_last_judge_rationale", None), i, j
                        ),
                        "search_mode": int(search_mode),
                        "need_tools_kwargs": bool(search_mode),
                        # tool MUST be named "search": the quark-search detector
                        # (sglang_rollout.py) hardcodes {"name": "search"} for every
                        # <search> tag — any other tool name is silently dropped
                        # Always include the column. Dataset collation otherwise
                        # represents missing dictionaries as None in mixed batches.
                        "tools_kwargs": ({"search": {
                            "create_kwargs": {"episode_id": rec["episode_id"]}}}
                           if search_mode else {}),
                    },
                })
        if not rows:
            return None, rows
        if shuffle_seed is not None:
            rows = shuffle_solver_prompt_rows(rows, shuffle_seed)
        return self._prepare_solving_batch_from_data(rows), rows

    # ------------------------------------------------------------- rewards

    def _place_last_token(self, vals: torch.Tensor, batch: DataProto) -> torch.Tensor:
        """Token-level placement: reward at last response token (SSP convention)."""
        resp_len = batch.batch["responses"].size(1)
        out = torch.zeros((len(vals), resp_len), dtype=torch.float32)
        mask = batch.batch["response_mask"]
        last = mask.sum(-1) - 1
        for i in range(len(vals)):
            p = int(last[i].item())
            if 0 <= p < resp_len:
                out[i, p] = float(vals[i])
        return out

    def _compute_memsp_rewards(
        self, writer_batch: DataProto, solver_batch: DataProto,
        mem_records: List[dict], c: List[List[int]],
        questions_per_mem: Optional[List[List[dict]]] = None,
        baseline_gen: Optional[DataProto] = None,
        writer_group_index: Optional[List[int]] = None,
        baseline_c: Optional[List[List[int]]] = None,
        baseline_records: Optional[List[dict]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Dict[Tuple[int, int], List[float]]]:
        n_writers = len(mem_records)
        n_solver = len(solver_batch.batch)

        # Dense normalized token-F1 on the final <answer> span. Exact match was
        # too sparse for policy learning; F1 gives partial credit without an LLM
        # judge in the inner reward loop.
        responses = self.tokenizer.batch_decode(solver_batch.batch["responses"], skip_special_tokens=True)
        extra = solver_batch.non_tensor_batch["extra_info"]
        raw_solver_scores = np.zeros(n_solver, dtype=np.float32)
        lexical_solver_scores = np.zeros(n_solver, dtype=np.float32)
        temporal_date_equivalence = np.zeros(n_solver, dtype=bool)
        search_evidence_valid_flags = np.zeros(n_solver, dtype=bool)
        for k in range(n_solver):
            prediction = extract_answer(responses[k])
            base_score = best_token_f1(prediction, [extra[k]["answer"]]) if prediction is not None else 0.0
            lexical_solver_scores[k] = base_score
            # Date formatting variants (ISO vs "20 July 2022") should not create
            # false negative credit when they denote the same calendar day.
            if base_score == 0 and extra[k].get("qtype") == "temporal":
                from dateutil import parser as date_parser
                try:
                    pred_date = date_parser.parse(prediction, fuzzy=True).date()
                    gold_date = date_parser.parse(str(extra[k]["answer"]), fuzzy=True).date()
                    base_score = float(pred_date == gold_date)
                    temporal_date_equivalence[k] = bool(base_score)
                except (ValueError, TypeError, OverflowError):
                    pass
            # In search mode the solver has no memory in-context: no completed,
            # well-formed tool call means its answer is unsupported, so it must
            # score 0. In-context rows legitimately answer without searching,
            # so the rule must not apply there. Two independent requirements,
            # both enforced: (1) at least one search actually occurred
            # (extract_search_queries non-empty -- search_contract_valid alone
            # is vacuously True when nothing was attempted at all, which is
            # right for the metric but wrong here); (2) every attempted search
            # was well-formed (search_contract_valid) -- a response with one
            # clean search AND a separate malformed/dangling one elsewhere is
            # still a contract violation, matching extract_answer's own
            # fail-the-whole-response-on-any-malformation precedent. 2026-08-01:
            # using only the looser (1) under-corrected the original
            # malformed-search bug fix (qprop32 step30: 0.3473 loose vs 0.3386
            # requiring both).
            search_evidence_valid_flags[k] = solver_search_evidence_valid(
                responses[k], extra[k].get("search_mode", 1)
            )
            if not search_evidence_valid_flags[k]:
                base_score = 0.0
            raw_solver_scores[k] = base_score

        # Preserve raw F1 for writer/proposer credit and answerability tests.
        # Apply search-efficiency shaping only to the solver policy update, so
        # memory quality is never blamed for a solver's redundant tool use.
        wasted_search_counts = np.asarray([
            _wasted_search_calls(response) for response in responses
        ], dtype=np.float32)
        solver_policy_scores = np.maximum(
            0.0,
            raw_solver_scores
            - self.solver_search_efficiency_penalty * wasted_search_counts,
        )
        for k in range(n_solver):
            # Keep the exact scalar path beside the generated output. Aggregate
            # metrics cannot reveal a high-reward malformed or wasteful sample.
            extra[k]["solver_lexical_token_f1"] = float(lexical_solver_scores[k])
            extra[k]["solver_temporal_date_equivalence_credit"] = bool(
                temporal_date_equivalence[k]
            )
            extra[k]["solver_search_evidence_valid"] = bool(
                search_evidence_valid_flags[k]
            )
            extra[k]["solver_raw_f1_reward"] = float(raw_solver_scores[k])
            extra[k]["solver_wasted_search_calls"] = int(wasted_search_counts[k])
            extra[k]["solver_search_efficiency_penalty"] = float(
                self.solver_search_efficiency_penalty * wasted_search_counts[k]
            )
            extra[k]["solver_policy_reward"] = float(solver_policy_scores[k])

        # aggregate per (writer i, question j): mean over rollout_n branches
        acc = {}  # (i, j) -> [scores]
        for k in range(n_solver):
            key = (int(extra[k]["writer_idx"]), int(extra[k]["q_idx"]))
            acc.setdefault(key, []).append(raw_solver_scores[k])

        # Optional pre-write baseline (delta-F1): same aggregation, but keyed
        # by dialog group index (shared across a dialog's writer_n
        # candidates, since they share one pre-write memory state) rather
        # than writer candidate index.
        baseline_acc = None
        if baseline_gen is not None:
            baseline_responses = self.tokenizer.batch_decode(
                baseline_gen.batch["responses"], skip_special_tokens=True
            )
            baseline_extra = baseline_gen.non_tensor_batch["extra_info"]
            baseline_acc = {}  # (group_idx, q_idx) -> [scores]
            for k in range(len(baseline_gen.batch)):
                prediction = extract_answer(baseline_responses[k])
                score = best_token_f1(
                    prediction, [baseline_extra[k]["answer"]]
                ) if prediction is not None else 0.0
                if score == 0 and baseline_extra[k].get("qtype") == "temporal":
                    from dateutil import parser as date_parser
                    try:
                        pred_date = date_parser.parse(prediction, fuzzy=True).date()
                        gold_date = date_parser.parse(
                            str(baseline_extra[k]["answer"]), fuzzy=True
                        ).date()
                        score = float(pred_date == gold_date)
                    except (ValueError, TypeError, OverflowError):
                        pass
                if not solver_search_evidence_valid(
                    baseline_responses[k], baseline_extra[k].get("search_mode", 1)
                ):
                    score = 0.0
                key = (int(baseline_extra[k]["writer_idx"]), int(baseline_extra[k]["q_idx"]))
                baseline_acc.setdefault(key, []).append(score)

        def memory_unchanged(i: int) -> bool:
            if (
                not self.writer_delta_f1
                or baseline_records is None
                or writer_group_index is None
            ):
                return False
            post_text = mem_records[i].get("memory_text")
            pre_text = baseline_records[writer_group_index[i]].get("memory_text")
            return post_text is not None and pre_text is not None and post_text == pre_text

        def f1_for(i: int, j: int) -> float:
            """Post-write F1, or (post - pre) when writer_delta_f1 is on."""
            post = float(np.mean(acc.get((i, j), [0.0])))
            if not self.writer_delta_f1 or baseline_acc is None or writer_group_index is None:
                return post
            g = writer_group_index[i]
            if memory_unchanged(i):
                # A true no-op must have exactly zero causal credit. Independent
                # solver samples can otherwise create a fake post-pre delta
                # even though the environment state did not change.
                return 0.0
            pre = float(np.mean(baseline_acc.get((g, j), [0.0])))
            return post - pre

        def grounded_for(i: int, j: int) -> float:
            """Post support, or its causal change in delta mode."""
            post = float(c[i][j])
            if (
                not self.writer_delta_f1
                or baseline_c is None
                or writer_group_index is None
            ):
                return post
            g = writer_group_index[i]
            if memory_unchanged(i):
                return 0.0
            return post - float(baseline_c[g][j])

        writer_vals = torch.zeros(n_writers, dtype=torch.float32)
        writer_f1_components = []
        writer_baseline_f1_components = []
        writer_grounded_components = []
        writer_exact_duplicate_changes = []

        def exact_duplicate_count(record: dict) -> int:
            facts = [
                " ".join(str(entry.get("fact", entry.get("text", ""))).lower().split())
                for entry in record.get("entries", [])
                if isinstance(entry, dict)
                and str(entry.get("fact", entry.get("text", ""))).strip()
            ]
            return len(facts) - len(set(facts))

        for i in range(n_writers):
            kinds = questions_per_mem[i] if questions_per_mem else [{} for _ in c[i]]
            if not kinds:
                # This dialog's live proposer produced zero valid questions
                # this step (2026-07-27: no cross-dialog/pool substitute
                # anymore -- see grouped_stage4_question_sources). Every
                # writer_n alternative for this dialog shares this same empty
                # question set. Keep a neutral diagnostic value here;
                # writer_update_indices excludes the complete group from the
                # actor update so KL/entropy cannot create hidden gradients.
                writer_vals[i] = 0.0
                writer_f1_components.append(0.0)
                writer_baseline_f1_components.append(0.0)
                writer_grounded_components.append(0.0)
                writer_exact_duplicate_changes.append(0)
                mem_records[i]["writer_reward_components"] = {
                    "trainable": False,
                    "reason": "no_live_probe_questions",
                    "final_reward": 0.0,
                }
                continue
            # Keep end-task solver F1 dominant, but add independent credit when
            # the frozen sufficiency judge can answer from the memory. This
            # prevents a useful memory from receiving zero merely because the
            # trainable solver searched/read it poorly. Average represented
            # qtypes uniformly so a plentiful easy type cannot drown out a rare
            # multi-hop/temporal probe. Invalid contracts still override below.
            mean_f1 = float(np.mean([f1_for(i, j) for j in range(len(kinds))]))
            mean_baseline_f1 = float(np.mean(
                [np.mean(baseline_acc.get((writer_group_index[i], j), [0.0]))
                 for j in range(len(kinds))]
            )) if (baseline_acc is not None and writer_group_index is not None) else 0.0
            mean_grounded = float(np.mean([
                grounded_for(i, j) for j in range(len(kinds))
            ]))
            per_question_reward = [
                (1.0 - self.writer_grounded_credit)
                * f1_for(i, j)
                + self.writer_grounded_credit * grounded_for(i, j)
                for j in range(len(kinds))
            ]
            if self.writer_type_balanced_reward:
                by_type = {}
                for question, reward in zip(kinds, per_question_reward):
                    by_type.setdefault(question.get("qtype", "unknown"), []).append(reward)
                writer_content_reward = float(np.mean([
                    np.mean(rewards) for rewards in by_type.values()
                ]))
            else:
                writer_content_reward = float(np.mean(per_question_reward))
            charged_tokens = mem_records[i]["n_tokens"]
            post_duplicate_count = exact_duplicate_count(mem_records[i])
            pre_duplicate_count = 0
            if (
                self.writer_delta_f1
                and baseline_records is not None
                and writer_group_index is not None
            ):
                charged_tokens -= baseline_records[writer_group_index[i]]["n_tokens"]
                pre_duplicate_count = exact_duplicate_count(
                    baseline_records[writer_group_index[i]]
                )
            duplicate_change = post_duplicate_count - pre_duplicate_count
            size_pen = self.mu * charged_tokens / max(
                1, mem_records[i].get("budget", self.memory_budget)
            )
            if mem_records[i].get("contract_valid", True):
                writer_vals[i] = writer_content_reward - size_pen
                reward_reason = "valid_causal_reward"
            else:
                # Override rather than add: no solver credit inherited from an
                # unchanged cached memory may offset a malformed current write.
                writer_vals[i] = self.writer_invalid_penalty
                reward_reason = "invalid_contract_override"
            writer_f1_components.append(mean_f1)
            writer_baseline_f1_components.append(mean_baseline_f1)
            writer_grounded_components.append(mean_grounded)
            writer_exact_duplicate_changes.append(duplicate_change)
            mem_records[i]["writer_reward_components"] = {
                "trainable": True,
                "reason": reward_reason,
                "delta_mode": bool(self.writer_delta_f1),
                "type_balanced": bool(self.writer_type_balanced_reward),
                "solver_f1_component_mean": mean_f1,
                "baseline_solver_f1_mean": mean_baseline_f1,
                "grounded_support_component_mean": mean_grounded,
                "grounded_credit_weight": float(self.writer_grounded_credit),
                "content_reward": writer_content_reward,
                "charged_memory_token_change": int(charged_tokens),
                "memory_budget": int(mem_records[i].get("budget", self.memory_budget)),
                "mu_size_penalty": float(self.mu),
                "size_penalty": float(size_pen),
                "post_memory_exact_duplicate_count": int(post_duplicate_count),
                "pre_memory_exact_duplicate_count": int(pre_duplicate_count),
                "exact_duplicate_count_change": int(duplicate_change),
                "invalid_contract_penalty": float(self.writer_invalid_penalty),
                "final_reward": float(writer_vals[i]),
            }

        # Direct F1, no judge-gating here: only judge-passing branches are ever
        # selected for the actual solver update (`passing` filter in fit()),
        # so multiplying by the judge verdict here was a no-op for every
        # branch that reaches training (c=1) and irrelevant for every branch
        # that doesn't (excluded before its reward value is ever used).
        solver_vals = torch.tensor(solver_policy_scores)

        # attribution: write-failure (judge 0) / read-failure (judge 1, solver 0) / success
        attr = Counter()
        for (i, j), scores in acc.items():
            if c[i][j] == 0:
                attr["write_failure"] += 1
            elif np.mean(scores) == 0:
                attr["read_failure"] += 1
            else:
                attr["success"] += 1

        metrics = {
            "memsp/judge_pass_rate": float(np.mean([v for ci in c for v in ci])) if any(c) else 0.0,
            "memsp/solver_f1_on_passing": float(
                np.mean([np.mean(s) for (i, j), s in acc.items() if c[i][j] == 1]) or 0.0
            ) if any(c[i][j] for (i, j) in acc) else 0.0,
            "memsp/solver_f1_all": float(np.mean(raw_solver_scores)) if n_solver else 0.0,
            "memsp/solver_policy_reward_mean": (
                float(np.mean(solver_policy_scores)) if n_solver else 0.0
            ),
            "memsp/solver_answer_contract_valid_rate": float(np.mean([
                extract_answer(response) is not None for response in responses
            ])) if responses else 0.0,
            "memsp/solver_search_contract_valid_rate": float(np.mean([
                search_contract_valid(response) for response in responses
            ])) if responses else 0.0,
            "memsp/solver_search_count_mean": float(np.mean([
                len(extract_search_queries(response)) for response in responses
            ])) if responses else 0.0,
            # --- retrieval/search efficiency diagnostics (2026-08-02) ---
            # Aggregate F1 hides where a step's loss came from. These separate
            # "the solver never saw the evidence" from "it saw it and misread
            # it", and expose search calls that cost a generation turn but
            # returned nothing. Measured once offline on qprop32 step30: only
            # 36.7% of questions had their gold evidence retrieved (F1 0.58
            # when they did, 0.08 when they did not), effective useful search
            # calls averaged 1.45 of a nominal budget of 2, and 54.5% of second
            # queries were near-duplicates of the first.
            "memsp/solver_evidence_hit_rate": _mean_or_zero([
                _answer_tokens_in_observations(responses[k], str(extra[k].get("answer", "")))
                for k in range(n_solver)
            ]),
            "memsp/solver_useful_search_calls_mean": _mean_or_zero([
                _useful_search_calls(response) for response in responses
            ]),
            "memsp/solver_wasted_search_call_rate": _mean_or_zero([
                _wasted_search_calls(response) for response in responses
            ]),
            "memsp/solver_near_duplicate_query_rate": _mean_or_zero([
                _has_near_duplicate_query(response) for response in responses
            ]),
            "memsp/solver_no_search_result_rate": float(np.mean([
                '"result": "no results"' in response or "<information>no results</information>" in response
                for response in responses
            ])) if responses else 0.0,
            "memsp/solver_high_raw_f1_wasted_search_rate": _mean_or_zero([
                float(wasted_search_counts[k] > 0)
                for k in range(n_solver) if raw_solver_scores[k] >= 0.8
            ]),
            "memsp/solver_high_raw_f1_judge_reject_rate": _mean_or_zero([
                float(extra[k].get("judge_pass", 0) == 0)
                for k in range(n_solver) if raw_solver_scores[k] >= 0.8
            ]),
            "memsp/search_invalid_rate": float(np.mean([
                any(not [t for t in re.findall(r"\w+", q.lower())
                         if t not in {"a", "an", "and", "or", "the", "when", "where", "what", "who"}]
                    for q in re.findall(r"<search>(.*?)</search>", response, re.S | re.I))
                for response in responses
            ])) if responses else 0.0,
            "memsp/mem_tokens_mean": float(np.mean([r["n_tokens"] for r in mem_records])),
            # capacity and budget are the same number now (no separate slack --
            # see the prefix_refresh config comment), so this is the only
            # fullness fraction; a prior "mem_capacity_frac" duplicating it
            # exactly was removed.
            "memsp/mem_budget_frac": float(np.mean([
                r["n_tokens"] / max(1, r.get("budget", self.memory_budget)) for r in mem_records
            ])),
            "memsp/overflow_rate": float(np.mean([r["overflow"] for r in mem_records])),
            "memsp/empty_memory_rate": float(np.mean([not r["entries"] for r in mem_records])),
            "memsp/mem_entries_mean": float(np.mean([len(r["entries"]) for r in mem_records])),
            "memsp/max_entry_tokens_mean": float(np.mean([
                max((len(self.tokenizer.encode(
                    charged_text(e) if isinstance(e, dict) else str(e),
                    add_special_tokens=False,
                )) for e in r["entries"]), default=0)
                for r in mem_records
            ])),
            "memsp/writer_reward_mean": float(writer_vals.mean()),
            "memsp/writer_reward_f1_component_mean": float(np.mean(writer_f1_components)),
            "memsp/writer_reward_baseline_f1_component_mean": float(
                np.mean(writer_baseline_f1_components)
            ),
            "memsp/writer_reward_grounded_component_mean": float(
                np.mean(writer_grounded_components)
            ),
            "memsp/writer_exact_duplicate_change_mean": float(
                np.mean(writer_exact_duplicate_changes)
            ),
            "memsp/writer_positive_reward_duplicate_increase_rate": _mean_or_zero([
                float(writer_exact_duplicate_changes[i] > 0)
                for i in range(n_writers) if float(writer_vals[i]) > 0
            ]),
            "memsp/writer_invalid_reward_override_rate": float(np.mean([
                not record.get("contract_valid", True) for record in mem_records
            ])),
            "memsp/attr_write_failure": attr["write_failure"],
            "memsp/attr_read_failure": attr["read_failure"],
            "memsp/attr_success": attr["success"],
        }
        n_attributed = sum(attr.values())
        metrics.update({
            # Counts are retained for backward-compatible plots.  Rates make
            # comparisons valid when question count or batch composition changes.
            "memsp/attr_write_failure_rate": attr["write_failure"] / max(1, n_attributed),
            "memsp/attr_read_failure_rate": attr["read_failure"] / max(1, n_attributed),
            "memsp/attr_success_rate": attr["success"] / max(1, n_attributed),
        })

        # stage-2/4: retention vs new breakdown + judge-pass by probe distance (M6 acceptance curve)
        if questions_per_mem is not None:
            by_kind: Dict[str, List[int]] = {}
            by_dist: Dict[str, List[int]] = {}
            for i, qs in enumerate(questions_per_mem):
                for j, q in enumerate(qs):
                    kind = q.get("kind", "new")
                    by_kind.setdefault(kind, []).append(c[i][j])
                    if kind == "retention":
                        d = int(q.get("distance", 0))
                        bucket = "d1_4" if d <= 4 else ("d5_9" if d <= 9 else "d10p")
                        by_dist.setdefault(bucket, []).append(c[i][j])
            for kind, vals in by_kind.items():
                metrics[f"memsp/judge_pass_{kind}"] = float(np.mean(vals))
            for bucket, vals in by_dist.items():
                metrics[f"memsp/judge_pass_dist_{bucket}"] = float(np.mean(vals))
            metrics["memsp/ops_emitted_mean"] = float(np.mean([r.get("n_ops", 0) for r in mem_records]))
            metrics["memsp/ops_applied_frac"] = float(np.mean([
                r.get("n_ops_applied", 0) / max(1, r.get("n_ops", 1)) for r in mem_records
            ]))
            metrics["memsp/writer_partial_parse_rate"] = float(np.mean([
                r.get("partial_parse", False) for r in mem_records
            ]))
            metrics["memsp/writer_contract_valid_rate"] = float(np.mean([
                r.get("contract_valid", False) for r in mem_records
            ]))
            parse_errors = Counter(r.get("parse_error") or "none" for r in mem_records)
            for error in (
                "invalid_json", "unexpected_markup", "too_many_operations",
                "invalid_provenance",
            ):
                metrics[f"memsp/writer_reject_{error}_rate"] = sum(
                    count for name, count in parse_errors.items()
                    if name == error or (error == "invalid_provenance" and name.startswith("invalid_provenance:"))
                ) / max(1, len(mem_records))
            metrics["memsp/writer_invalid_ops_mean"] = float(np.mean([
                r.get("invalid_ops", 0) for r in mem_records
            ]))
            metrics["memsp/writer_semantic_update_warning_rate"] = float(np.mean([
                bool(r.get("semantic_update_warnings")) for r in mem_records
            ]))
            metrics["memsp/writer_semantic_update_warnings_mean"] = float(np.mean([
                len(r.get("semantic_update_warnings") or []) for r in mem_records
            ]))
            # Shadow diagnostics added 2026-08-04 alongside update_retention_score:
            # separates the writer_reward_mean trend into its two conflated
            # drivers (contract-format compliance vs actual content quality),
            # and surfaces per-op retention directly -- both were previously
            # only recoverable by hand from raw trajectory dumps. See
            # program.md's writer-reward-investigation section for why.
            all_retention_scores = [
                score for r in mem_records
                for score in (r.get("update_retention_scores") or [])
            ]
            if all_retention_scores:
                metrics["memsp/writer_update_retention_mean"] = float(
                    np.mean(all_retention_scores)
                )
            valid_content_rewards = [
                r["writer_reward_components"]["content_reward"]
                for r in mem_records
                if r.get("contract_valid", False)
                and isinstance(r.get("writer_reward_components"), dict)
                and "content_reward" in r["writer_reward_components"]
            ]
            if valid_content_rewards:
                metrics["memsp/writer_content_reward_valid_only_mean"] = float(
                    np.mean(valid_content_rewards)
                )
            metrics["memsp/writer_mean_ops_per_write"] = float(np.mean([
                r.get("n_ops", 0) for r in mem_records
            ]))
            for reason in ("budget", "dense_entry_limit", "unknown_id", "near_duplicate", "other"):
                metrics[f"memsp/ops_failed_{reason}"] = sum(
                    r.get("op_failures", {}).get(reason, 0) for r in mem_records
                )
            op_kinds = Counter()
            for r in mem_records:
                op_kinds.update(r.get("op_kinds") or {})
            total_ops = max(1, sum(op_kinds.values()))
            for kind in ("add", "update", "delete"):
                metrics[f"memsp/writer_op_share_{kind}"] = op_kinds.get(kind, 0) / total_ops

        return (
            self._place_last_token(writer_vals, writer_batch),
            self._place_last_token(solver_vals, solver_batch),
            metrics,
            acc,
        )

    def _dump_memsp_step(
        self, writer_batch, solver_batch, mem_records, questions_per_mem, c,
        *, split: str = "train", batch_idx: Optional[int] = None,
    ):
        """Persist every branch needed for post-hoc write/read failure analysis."""
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        out_dir = os.path.join(
            run_dir, "trajectories" if split == "train" else "validation_trajectories"
        )
        os.makedirs(out_dir, exist_ok=True)
        writer_text = self.tokenizer.batch_decode(
            writer_batch.batch["responses"], skip_special_tokens=True
        )
        solver_text = self.tokenizer.batch_decode(
            solver_batch.batch["responses"], skip_special_tokens=True
        )
        solver_extra = solver_batch.non_tensor_batch["extra_info"]
        suffix = "" if batch_idx is None else f"_batch_{batch_idx:02d}"
        path = os.path.join(out_dir, f"step_{self.global_steps:04d}{suffix}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for k, response in enumerate(solver_text):
                ex = solver_extra[k]
                i, j = int(ex["writer_idx"]), int(ex["q_idx"])
                prediction = extract_answer(response)
                writer_reward = float(
                    writer_batch.batch["token_level_scores"][i].sum().item()
                )
                record = {
                    "step": self.global_steps,
                    "run": self.run_namespace,
                    "episode_id": mem_records[i]["episode_id"],
                    "writer_idx": i,
                    "writer_response": writer_text[i],
                    "memory": mem_records[i]["memory_text"],
                    "memory_tokens": mem_records[i]["n_tokens"],
                    "memory_budget": mem_records[i].get("budget", self.memory_budget),
                    "writer_reward": writer_reward,
                    "writer_reward_components": mem_records[i].get(
                        "writer_reward_components", {}
                    ),
                    "question_idx": j,
                    "operations_emitted": mem_records[i].get("n_ops"),
                    "writer_contract_valid": mem_records[i].get("contract_valid", False),
                    "writer_parse_error": mem_records[i].get("parse_error"),
                    "writer_invalid_ops": mem_records[i].get("invalid_ops", 0),
                    "operation_failures": mem_records[i].get("op_failures", {}),
                    "semantic_update_warnings": mem_records[i].get(
                        "semantic_update_warnings", []
                    ),
                    "update_retention_scores": mem_records[i].get(
                        "update_retention_scores", []
                    ),
                    "question": ex["question"],
                    "gold": ex["answer"],
                    "qtype": ex.get("qtype", ""),
                    "proposer_candidate_idx": ex.get("proposer_candidate_idx"),
                    "kind": questions_per_mem[i][j].get("kind", ""),
                    "distance": questions_per_mem[i][j].get("distance", 0),
                    "judge_pass": int(c[i][j]),
                    "judge_rationale": ex.get("judge_rationale", ""),
                    "search_queries": extract_search_queries(response),
                    "solver_response": response,
                    "solver_answer_contract_valid": prediction is not None,
                    "prediction": prediction,
                    "solver_lexical_token_f1": ex.get("solver_lexical_token_f1"),
                    "solver_temporal_date_equivalence_credit": ex.get(
                        "solver_temporal_date_equivalence_credit", False
                    ),
                    "solver_search_evidence_valid": ex.get(
                        "solver_search_evidence_valid"
                    ),
                    "solver_raw_f1_reward": ex.get("solver_raw_f1_reward"),
                    "solver_wasted_search_calls": ex.get(
                        "solver_wasted_search_calls", 0
                    ),
                    "solver_search_efficiency_penalty": ex.get(
                        "solver_search_efficiency_penalty", 0.0
                    ),
                    "solver_reward": float(
                        solver_batch.batch["token_level_scores"][k].sum().item()
                    ),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _dump_proposer_step(
        self,
        prop_gen: DataProto,
        prop_cands: List[dict],
        prop_tasks: List[dict],
        solver_gen: DataProto,
    ):
        """Persist every proposer candidate, gate decision, and downstream use.

        This intentionally includes rejected candidates. Aggregate rejection
        counters cannot reveal whether a gate rejected a valid question.
        """
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        out_dir = os.path.join(run_dir, "proposer_candidates")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"step_{self.global_steps:04d}.jsonl")

        solver_responses = self.tokenizer.batch_decode(
            solver_gen.batch["responses"], skip_special_tokens=True
        )
        solver_extras = solver_gen.non_tensor_batch["extra_info"]
        downstream: Dict[int, List[dict]] = {}
        for response, extra in zip(solver_responses, solver_extras):
            candidate_idx = extra.get("proposer_candidate_idx")
            if candidate_idx is None:
                continue
            prediction = extract_answer(response)
            lexical_token_f1 = (
                best_token_f1(prediction, [extra["answer"]])
                if prediction is not None else 0.0
            )
            raw_f1_reward = float(
                extra.get("solver_raw_f1_reward", lexical_token_f1)
            )
            downstream.setdefault(int(candidate_idx), []).append({
                "writer_idx": int(extra["writer_idx"]),
                "question_idx": int(extra["q_idx"]),
                "judge_memory_sufficient": int(extra["judge_pass"]),
                "judge_rationale": extra.get("judge_rationale", ""),
                "search_queries": extract_search_queries(response),
                "prediction": prediction,
                "answer_contract_valid": prediction is not None,
                # token_f1 stays as the exact raw score consumed by proposer
                # reward; lexical_token_f1 exposes any search/date adjustment.
                "token_f1": raw_f1_reward,
                "lexical_token_f1": lexical_token_f1,
                "temporal_date_equivalence_credit": extra.get(
                    "solver_temporal_date_equivalence_credit", False
                ),
                "search_evidence_valid": extra.get("solver_search_evidence_valid"),
                "wasted_search_calls": extra.get("solver_wasted_search_calls", 0),
                "solver_policy_reward": extra.get("solver_policy_reward"),
                "solver_response": response,
            })

        with open(path, "w", encoding="utf-8") as f:
            for k, rec in enumerate(prop_cands):
                task = prop_tasks[k]
                branches = downstream.get(k, [])
                record = {
                    "step": self.global_steps,
                    "run": self.run_namespace,
                    "candidate_idx": k,
                    "dialog_idx": k // self.qprop_n,
                    "stream_id": task["stream_id"],
                    "window_id": task["window_id"],
                    "qtype": rec.get("qtype"),
                    "infeasible_qtypes": rec.get("infeasible_qtypes", []),
                    # Per-candidate, derived from the turns this candidate cited
                    # rather than from its dialog's pool -- the artifact has to
                    # carry it for that to be auditable at all.
                    "distance": rec.get("distance"),
                    "retrieved_memory_ids": rec.get("retrieved_memory_ids", []),
                    "retrieved_memory_candidate_count": rec.get(
                        "retrieved_memory_candidate_count", 0
                    ),
                    "retrieved_memory_global_limit": rec.get(
                        "retrieved_memory_global_limit", 0
                    ),
                    "selected_evidence_ids": rec.get("selected_evidence_ids", []),
                    "candidate_evidence_pool": rec.get("candidate_evidence_pool", []),
                    "raw_response": rec.get("raw_response", ""),
                    "parsed_response": rec.get("parsed_response", ""),
                    "question": rec.get("q"),
                    "proposed_answer": rec.get("a"),
                    "source_spans": rec.get(
                        "source_spans",
                        [dict(span) for span in task.get("spans", [])],
                    ),
                    "evidence_span_ids": rec.get("evidence_span_ids", []),
                    "evidence_source": rec.get("evidence_source"),
                    "valid": bool(rec.get("valid")),
                    "reject_stage": rec.get("reject_stage"),
                    "gates": rec.get("gates", {}),
                    "relabeled": bool(rec.get("relabeled")),
                    "selected_for_solver": bool(branches),
                    "selection_count": len(branches),
                    "proposer_trainable": rec.get("proposer_trainable"),
                    "proposer_reward": rec.get("proposer_reward"),
                    "proposer_reward_reason": rec.get("proposer_reward_reason"),
                    "proposer_reward_components": rec.get(
                        "proposer_reward_components", {}
                    ),
                    "coverage_gap": bool(rec.get("coverage_gap", False)),
                    "downstream_branches": branches,
                }
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------- fit

    def fit(self):
        from verl.trainer.ppo.metric_utils import compute_timing_metrics
        from verl.utils.tracking import Tracking

        tracking_logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name + "_memsp",
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self.rollout_n = self.config.actor_rollout_ref.rollout.n

        # per-step curve log (one reward curve per player) + periodic plots
        import pandas as pd

        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        self._curves_path = os.path.join(run_dir, "curves.csv")
        self._plots_dir = os.path.join(run_dir, "plots")
        self._curve_rows: List[dict] = []
        if self.global_steps > 0 and os.path.exists(self._curves_path):
            prev = pd.read_csv(self._curves_path)
            self._curve_rows = prev[prev["step"] <= self.global_steps].to_dict("records")

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="MemSP Training")
        if self.prefix_refresh_enabled:
            refresh_metrics = self._refresh_online_prefixes()
            refresh_metrics["training/global_step"] = self.global_steps
            tracking_logger.log(data=refresh_metrics, step=self.global_steps)
        if self.global_steps == 0 and self.config.trainer.get("val_before_train", True):
            initial_val = self._validate_memsp()
            initial_val["training/global_step"] = 0
            tracking_logger.log(data=initial_val, step=0)
            print(f"[MemSP] initial held-out validation: {initial_val}")
            # Preserve the actual pre-training baseline in the same artifact as
            # later checkpoints.  Previously it existed only in TensorBoard and
            # stdout, so curves.csv could not answer whether validation improved
            # relative to initialization.
            initial_row = {"step": 0}
            initial_row.update({k: v for k, v in initial_val.items() if k.startswith("val/")})
            self._curve_rows.append(initial_row)
            pd.DataFrame(self._curve_rows).to_csv(self._curves_path, index=False)
        if self.config.trainer.get("val_only", False):
            # Pretrained-model comparisons need the deterministic streaming
            # validation without any RL updates; the generic trainer honors
            # this flag but this fit loop previously ignored it and trained.
            print("[MemSP] trainer.val_only=True: stopping after initial validation")
            return
        self.global_steps += 1

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                timing_raw: Dict[str, float] = {}
                metrics: Dict[str, Any] = {}
                is_last_step = self.global_steps >= self.total_training_steps

                cache_age = self.global_steps - self._prefix_refresh_step
                if self.prefix_refresh_enabled and (
                    self._prefix_refresh_requested or cache_age >= self.prefix_refresh_max_age
                ):
                    metrics.update(self._refresh_online_prefixes())
                    cache_age = 0
                metrics["memsp/prefix_cache_age"] = float(max(0, cache_age))

                batch = DataProto.from_single_dict(batch_dict)
                batch = self._replace_with_online_prefixes(batch)

                # Every dialog is eligible for the LIVE proposer. Legacy
                # dataset-side questions must not gate a self-play step.
                # Worker dispatch splits batches across DP ranks; writer batch
                # size (n_dialogs * writer_n) must divide the actor world size.
                ws = self.actor_rollout_wg.world_size
                keep = selfplay_dialog_indices(
                    len(batch.batch), writer_n=self.writer_n, world_size=ws
                )
                if not keep:
                    print("[MemSP] no world-size-aligned dialogs in batch; skipping")
                    continue
                if len(keep) < len(batch.batch):
                    batch = batch.select_idxs(keep)

                with marked_timer("memsp_step", timing_raw):
                    # ---- M7 proposer phase (stage 3): policy proposes, gates verify ----
                    # runs BEFORE the writer phase (reads batch extra_info only, so the
                    # writer pop below is safe); questions never reach the writer prompt
                    prop_gen, prop_cands, prop_tasks = None, None, None
                    if self.live_proposer_enabled:
                        with marked_timer("qproposer_generation", timing_raw):
                            prop_gen, prop_tasks = self._propose_questions(batch, timing_raw)
                        if self.live_proposer_train_updates:
                            # Only worth capturing if the proposer actually gets
                            # updated this run (frozen-proposer diagnostics still
                            # generate live questions but never train on them).
                            prop_gen = self._capture_role_log_prob(prop_gen, "qproposer")
                        with marked_timer("qproposer_gates", timing_raw):
                            prop_cands = self._gate_proposals(prop_gen, prop_tasks, timing_raw)

                    # ---- writer phase (proposer slot) ----
                    with marked_timer("writer_generation", timing_raw):
                        writer_batch = self._generate_writer_trajectories(batch, timing_raw)
                        writer_batch = self._capture_role_log_prob(writer_batch, "writer")

                    with marked_timer("memory_commit", timing_raw):
                        mem_records = self._commit_memories(writer_batch)

                    # Keep each exact live question at most once per dialog.
                    # Every writer alternative still receives the identical
                    # question set, but the solver batch is the global union of
                    # the resulting unique (memory, question) prompt groups. It
                    # does not need a fixed question count per memory: rollout.n
                    # completes each solver GRPO group independently.
                    questions_per_mem = []
                    writer_extras = writer_batch.non_tensor_batch["extra_info"]
                    n_dialogs = len(mem_records) // self.writer_n
                    live_per_dialog = []
                    for d in range(n_dialogs):
                        live = []
                        for kk in range(d * self.qprop_n, (d + 1) * self.qprop_n):
                            rec = prop_cands[kk]
                            if rec["valid"]:
                                # distance comes off the candidate, not its
                                # dialog: sibling slots draw different qtypes,
                                # and within multi_hop it depends on which turns
                                # the candidate actually cited.
                                live.append({"q": rec["q"], "a": rec["a"], "qtype": rec["qtype"],
                                             "kind": "live", "distance": rec["distance"],
                                             "_prop_k": kk})
                        live_per_dialog.append(select_unique_questions(
                            live, self.live_questions_max
                        ))
                    # Variable question counts already align the post-write
                    # solver batch under the default 4 writers x 2 rollouts.
                    # The shared pre-write delta-F1 baseline has only one
                    # memory per dialog, so an odd total question count would
                    # not split over four actor workers. Remove the minimum
                    # randomly selected COMPLETE question units symmetrically
                    # before both paths; never duplicate prompts or split
                    # rollout groups merely for distributed dispatch.
                    live_per_dialog, alignment_dropped = align_question_groups(
                        live_per_dialog,
                        writer_n=self.writer_n,
                        rollout_n=self.rollout_n,
                        world_size=ws,
                        include_shared_baseline=self.writer_delta_f1,
                        seed=stable_int_seed(
                            self.run_namespace,
                            self.global_steps,
                            "solver_question_alignment",
                            base_seed=self.data_seed,
                        ),
                    )
                    # Select once per dialog—not once per writer alternative.
                    # All GRPO alternatives receive the identical live probe
                    # set (apples-to-apples writer credit).
                    q_sources = grouped_stage4_question_sources(
                        list(writer_extras), live_per_dialog, writer_n=self.writer_n,
                    )
                    for qs in q_sources:
                        if not qs:
                            # This dialog's live proposer produced nothing --
                            # no cross-dialog/pool substitute anymore (see
                            # grouped_stage4_question_sources). Leave it empty;
                            # _compute_memsp_rewards treats an empty question
                            # list as a neutral, zero-advantage writer row.
                            questions_per_mem.append([])
                            continue
                        questions_per_mem.append(list(qs))

                    # Log the actual unique probe count and how many dialogs had
                    # to be skipped outright. ``questions_per_dialog`` remains a
                    # compatibility cap, never a padding target.
                    all_q = [q for qs in questions_per_mem for q in qs]
                    n_total = max(1, len(all_q))
                    denom = max(1, self.questions_per_dialog)
                    unique_counts = [len(qs) for qs in live_per_dialog]
                    question_mix_metrics = {
                        "memsp/questions_requested_live_frac": self.live_questions_max / denom,
                        "memsp/questions_realized_live_frac": sum(
                            1 for q in all_q if q.get("kind") == "live"
                        ) / n_total,
                        "memsp/questions_unique_total": float(sum(unique_counts)),
                        "memsp/questions_unique_per_dialog_mean": float(
                            np.mean(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_unique_per_dialog_min": float(
                            min(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_unique_per_dialog_max": float(
                            max(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_dropped_for_alignment": float(
                            alignment_dropped
                        ),
                        "memsp/dialogs_skipped_no_live_frac": sum(
                            1 for qs in live_per_dialog if not qs
                        ) / max(1, len(live_per_dialog)),
                    }

                    # The post-write and no-write baseline memories are both
                    # determined once writer operations are committed. Their
                    # sufficiency audits are independent, so prepare both and
                    # submit them together instead of serially occupying the
                    # external judge pool.
                    baseline_gen, writer_group_index = None, None
                    baseline_records, baseline_c = None, None
                    questions_per_baseline = None
                    if self.writer_delta_f1:
                        with marked_timer("solver_baseline_memory_assembly", timing_raw):
                            baseline_records, writer_group_index = self._commit_baseline_memories_stage2(
                                writer_batch
                            )
                            baseline_questions: List[Optional[List[dict]]] = (
                                [None] * len(baseline_records)
                            )
                            for i, g in enumerate(writer_group_index):
                                if baseline_questions[g] is None:
                                    baseline_questions[g] = questions_per_mem[i]
                            questions_per_baseline = [
                                questions or [] for questions in baseline_questions
                            ]

                    with marked_timer("judge_hook", timing_raw):
                        if baseline_records is None:
                            c = self._judge_sufficiency(
                                mem_records, questions_per_mem
                            )
                        else:
                            # Each inner call still applies judge_workers and
                            # the endpoint pool round-robins individual requests
                            # over replicas. Wall time is now max(post, baseline)
                            # rather than their sum.
                            with ThreadPoolExecutor(max_workers=2) as judge_paths:
                                post_future = judge_paths.submit(
                                    self._judge_sufficiency,
                                    mem_records,
                                    questions_per_mem,
                                )
                                baseline_future = judge_paths.submit(
                                    self._judge_sufficiency,
                                    baseline_records,
                                    questions_per_baseline,
                                    store_rationale=False,
                                )
                                c = post_future.result()
                                baseline_c = baseline_future.result()

                    # ---- solver phase ----
                    with marked_timer("solver_assembly", timing_raw):
                        solver_batch, _rows = self._assemble_solver_branches(
                            mem_records,
                            questions_per_mem,
                            c,
                            shuffle_seed=stable_int_seed(
                                self.run_namespace,
                                self.global_steps,
                                "post_write_solver_groups",
                                base_seed=self.data_seed,
                            ),
                        )
                        question_mix_metrics["memsp/solver_prompt_groups_generated"] = float(
                            len(_rows)
                        )
                    if solver_batch is None:
                        print("[MemSP] empty solver batch; skipping step")
                        continue

                    with marked_timer("solver_generation", timing_raw):
                        solver_gen = self._generate_solver_trajectories(solver_batch, timing_raw)
                        solver_gen = self._capture_role_log_prob(solver_gen, "solver")

                    # ---- optional pre-write baseline solver pass (delta-F1) ----
                    if self.writer_delta_f1:
                        with marked_timer("solver_baseline_assembly", timing_raw):
                            dummy_c = [[0] * len(qs) for qs in questions_per_baseline]
                            baseline_solver_batch, _ = self._assemble_solver_branches(
                                baseline_records,
                                questions_per_baseline,
                                dummy_c,
                                shuffle_seed=stable_int_seed(
                                    self.run_namespace,
                                    self.global_steps,
                                    "baseline_solver_groups",
                                    base_seed=self.data_seed,
                                ),
                            )
                        if baseline_solver_batch is not None:
                            with marked_timer("solver_baseline_generation", timing_raw):
                                baseline_gen = self._generate_solver_trajectories(
                                    baseline_solver_batch, timing_raw
                                )

                    # ---- rewards ----
                    with marked_timer("reward_calculation", timing_raw):
                        writer_rewards, solver_rewards, memsp_metrics, acc = self._compute_memsp_rewards(
                            writer_batch, solver_gen, mem_records, c, questions_per_mem,
                            baseline_gen=baseline_gen, writer_group_index=writer_group_index,
                            baseline_c=baseline_c, baseline_records=baseline_records,
                        )
                        memsp_metrics.update(question_mix_metrics)
                        if self.live_proposer_enabled:
                            # Compute proposer diagnostics in frozen-update controls too.
                            # The optimizer gate below, not missing reward metadata, is
                            # what must make a proposer control genuinely frozen.
                            prop_rewards, qprop_metrics = self._compute_qproposer_rewards(
                                prop_gen, prop_cands, questions_per_mem, c, acc
                            )
                            prop_gen.batch["token_level_scores"] = prop_rewards
                            memsp_metrics.update(qprop_metrics)
                            memsp_metrics["qprop/live_slot_frac"] = float(np.mean([
                                "_prop_k" in q for qs in questions_per_mem for q in qs
                            ]))
                        memsp_metrics.update(self._judge_pool_metrics())
                    writer_batch.batch["token_level_scores"] = writer_rewards
                    solver_gen.batch["token_level_scores"] = solver_rewards
                    metrics.update(memsp_metrics)

                    self._dump_memsp_step(
                        writer_batch, solver_gen, mem_records, questions_per_mem, c
                    )
                    if (
                        self.live_proposer_enabled
                        and prop_gen is not None
                    ):
                        self._dump_proposer_step(
                            prop_gen, prop_cands, prop_tasks, solver_gen
                        )

                    # ---- updates: solver branch selection ----
                    # The judge filter's stated job is to keep unanswerable
                    # questions out of the solver update. GRPO already does that
                    # on its own: an unanswerable question scores ~0 across its
                    # whole group, so the centered advantage is 0 and it
                    # contributes no gradient. Measured over qprop32's 9,712
                    # solver groups, 55.4% of the groups this filter discards
                    # were all-zero (self-neutralising anyway) -- but 1,201 of
                    # them had genuine within-group reward variance, i.e. +55%
                    # more gradient-carrying data than the 2,196 groups it kept.
                    # It also skews what survives: retention passes at 0.801 and
                    # grows 25.2% -> 34.4% of the trained mix while temporal
                    # passes at 0.490 and shrinks 28.8% -> 24.1%, i.e. it
                    # amplifies the one qtype validation never asks and
                    # suppresses one worth 22.7% of it. Kept branches average
                    # 0.557 solver reward against 0.163 for discarded ones, so
                    # it is also an easy-curriculum bias, and 6.7% of discarded
                    # branches were answered at F1>=0.8 from the very memory the
                    # judge called insufficient. Per-step trained rows swing 28.5x
                    # (12 to 342) purely on frozen-judge behaviour.
                    extra = solver_gen.non_tensor_batch["extra_info"]
                    passing = self._select_solver_update_rows(extra, acc)
                    metrics["memsp/solver_rows_admitted_frac"] = (
                        len(passing) / max(1, len(solver_gen.batch))
                    )
                    # trim to a multiple of world size for DP dispatch; a trimmed
                    # GRPO group degrades to zero advantage, which is harmless
                    while passing and len(passing) % ws != 0:
                        passing.pop()

                    with marked_timer("model_updates", timing_raw):
                        def record_role_update(
                            role: str, generated: int, trained: int,
                            update_batch=None, update_metrics=None,
                        ):
                            metrics[f"memsp/{role}_branches_generated"] = generated
                            metrics[f"memsp/{role}_branches_trained"] = trained
                            metrics[f"memsp/{role}_branch_survival_rate"] = (
                                trained / max(1, generated)
                            )
                            metrics[f"memsp/{role}_response_tokens_trained"] = (
                                int(update_batch.batch["response_mask"].sum().item())
                                if update_batch is not None else 0
                            )
                            if update_metrics:
                                for suffix, canonical in (
                                    ("actor/optimizer_step_attempts", "optimizer_step_attempts"),
                                    ("actor/optimizer_steps_applied", "optimizer_steps_applied"),
                                    ("actor/grad_norm", "grad_norm"),
                                    ("actor/ppo_kl", "ppo_kl"),
                                    ("nonzero_advantage_frac", "nonzero_advantage_frac"),
                                ):
                                    matched = [
                                        value for key, value in update_metrics.items()
                                        if key.endswith(suffix)
                                    ]
                                    if matched:
                                        metrics[f"memsp/{role}_{canonical}"] = float(matched[-1])
                                for key, value in update_metrics.items():
                                    marker = "actor/gradient_cosine_with_"
                                    if marker in key:
                                        previous_role = key.rsplit(marker, 1)[1]
                                        metrics[
                                            f"memsp/gradient_cosine_{role}_vs_{previous_role}"
                                        ] = float(value)

                        # Build every role's retained batch before applying any
                        # update. This makes update order a declared/testable
                        # axis rather than control flow hidden in three calls.
                        writer_trainable = writer_update_indices(
                            questions_per_mem, writer_n=self.writer_n, world_size=ws
                        )
                        writer_update = (
                            writer_batch.select_idxs(writer_trainable)
                            if writer_trainable else None
                        )
                        metrics["memsp/writer_branches_skipped_no_questions"] = (
                            len(writer_batch.batch) - len(writer_trainable)
                        )
                        solver_update = solver_gen.select_idxs(passing) if passing else None

                        trainable_prop = []
                        qprop_batch = None
                        if self.live_proposer_train_updates:
                            trainable_prop = qproposer_update_indices(
                                prop_cands,
                                qprop_n=self.qprop_n,
                                world_size=ws,
                                adv_estimator=self.qprop_adv_estimator,
                            )
                            if trainable_prop:
                                qprop_batch = prop_gen.select_idxs(trainable_prop)
                            metrics["qprop/branches_trained"] = len(trainable_prop)
                        else:
                            # frozen-proposer control: still generated and
                            # scored above, just never optimized.
                            metrics["qprop/branches_trained"] = 0

                        role_batches = {
                            "writer": writer_update,
                            "solver": solver_update,
                            "qproposer": qprop_batch,
                        }
                        update_order = role_update_order_for_step(
                            self.role_update_order,
                            self.global_steps,
                            self.rotate_role_update_order,
                        )
                        update_results = {}
                        for position, role in enumerate(update_order):
                            metrics[f"memsp/role_update_position_{role}"] = float(position)
                            update_batch = role_batches[role]
                            if update_batch is None:
                                continue
                            role_metrics = self._update_on_trajectories(
                                update_batch, role, timing_raw
                            )
                            update_results[role] = role_metrics
                            metrics.update({
                                f"{role}/{key}": value
                                for key, value in role_metrics.items()
                            })

                        record_role_update(
                            "writer", len(writer_batch.batch), len(writer_trainable),
                            writer_update, update_results.get("writer"),
                        )
                        record_role_update(
                            "solver", len(solver_gen.batch), len(passing),
                            solver_update, update_results.get("solver"),
                        )
                        if self.live_proposer_enabled:
                            record_role_update(
                                "qproposer", len(prop_gen.batch), len(trainable_prop),
                                qprop_batch, update_results.get("qproposer"),
                            )

                    role_kls = [
                        abs(float(value)) for key, value in metrics.items()
                        if key.endswith("ppo_kl") and np.isscalar(value)
                    ]
                    max_role_kl = max(role_kls, default=0.0)
                    metrics["memsp/max_role_policy_kl"] = max_role_kl
                    if max_role_kl >= self.prefix_refresh_kl_threshold:
                        self._prefix_refresh_requested = True
                    metrics["memsp/prefix_refresh_requested"] = float(
                        self._prefix_refresh_requested
                    )

                    # cleanup episode stores
                    for r in mem_records + (baseline_records or []):
                        try:
                            self._mem("reset", {"episode_id": r["episode_id"]})
                        except Exception:
                            pass

                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("memsp_validation", timing_raw):
                        metrics.update(self._validate_memsp())
                metrics.update(compute_timing_metrics(batch=solver_gen, timing_raw=timing_raw))
                metrics.update(self._prompt_length_metrics_for_step(self.global_steps))
                tracking_logger.log(data=metrics, step=self.global_steps)

                # append per-player curves (including held-out val/* metrics,
                # logged only on test_freq steps -- NaN elsewhere, which is the
                # correct representation of "not measured this step") and
                # refresh plots every step so the anchor plot (train vs
                # held-out) is never more than one step stale.
                row = {"step": self.global_steps}
                row.update({k: v for k, v in metrics.items() if k.startswith(("memsp/", "qprop/", "val/"))})
                self._curve_rows.append(row)
                pd.DataFrame(self._curve_rows).to_csv(self._curves_path, index=False)
                try:
                    from quarl.memsp.plot_curves import plot_curves
                    written_plots = plot_curves(self._curves_path, self._plots_dir)
                    for f in written_plots:
                        print(f"[MemSP] plot -> {f}")
                except Exception as e:
                    written_plots = []
                    logger.warning(f"curve plotting failed (training unaffected): {e}")

                # Mirror the same panels as native, interactive wandb charts
                # (not just the raw flat metric list) plus push the PNGs as
                # media, so wandb shows the same curated grouped view already
                # trusted from plot_curves.py. Best-effort: never break
                # training over a dashboard-cosmetics failure.
                if "wandb" in tracking_logger.logger:
                    try:
                        from quarl.memsp.plot_curves import log_wandb_panels
                        log_wandb_panels(
                            pd.DataFrame(self._curve_rows),
                            tracking_logger.logger["wandb"],
                            plot_paths=written_plots,
                        )
                    except Exception as e:
                        logger.warning(f"wandb panel logging failed (training unaffected): {e}")

                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    progress_bar.close()
                    print("[MemSP] training complete")
                    return

    def _validate_memsp(self) -> Dict[str, float]:
        """Chronological final-memory validation with no parameter updates.

        Rebuild each held-out conversation from an empty bank with the current
        writer, retain one cumulative memory through all sessions, then answer
        every official grounded LoCoMo question from the final committed bank.
        No sufficiency-judge gate is used: final F1 must measure the complete
        writer→retriever→solver system rather than judge recall.
        """
        # Validation must reflect the exact current checkpoint, not a prefix
        # cache that may be up to max_age_steps old, so it always rebuilds its
        # own view. This uses `_build_validation_prefixes`, NOT
        # `_refresh_online_prefixes` -- the latter overwrites the shared
        # `self._online_prefixes` cache that subsequent TRAINING batches read
        # from, which made validation silently perturb training state
        # whenever it happened to run at a step the training schedule hadn't
        # already refreshed at (see `_build_validation_prefixes` docstring).
        fixed_memory_mode = bool(self.validation_fixed_memory_path)
        if fixed_memory_mode:
            fixed_path = os.path.abspath(str(self.validation_fixed_memory_path))
            with open(fixed_path, encoding="utf-8") as handle:
                fixed_payload = json.load(handle)
            val_snapshots = fixed_validation_snapshots(
                fixed_payload, self.stream_sessions, self._validation_stream_ids
            )
        else:
            val_snapshots = self._build_validation_prefixes()

        from quarl.memsp.stage2_prompts import solver_view
        from dateutil import parser as date_parser

        old_namespace = self.run_namespace
        self.run_namespace = f"{old_namespace}.streaming_val"
        conversation_scores: Dict[str, List[float]] = {}
        conversation_all_non_adversarial_scores: Dict[str, List[float]] = {}
        type_scores: Dict[str, List[float]] = {}
        distance_scores: Dict[str, List[float]] = {}
        contract_valid: List[float] = []
        search_contract_valid_list: List[float] = []
        search_counts: List[float] = []
        no_search_results: List[float] = []
        final_budget_fracs: List[float] = []
        final_entries: List[float] = []
        final_tokens: List[float] = []
        episode_ids: List[str] = []
        timing: Dict[str, float] = {}
        # Post-hoc error analysis needs the raw validation evidence, not just
        # aggregates: every prediction with its retrieval transcript, and the
        # exact final memory each conversation was answered from.
        val_records: List[dict] = []
        val_memories: Dict[str, dict] = {}

        try:
            for conv_idx, sid in enumerate(self._validation_stream_ids):
                snapshots = val_snapshots.get(sid, {})
                if not snapshots:
                    raise RuntimeError(f"streaming validation has no rebuilt memory for {sid}")
                last_session = max(snapshots)
                entries = [dict(entry) for entry in snapshots[last_session]]
                eid = f"{self.run_namespace}::{sid}::s{self.global_steps}"
                episode_ids.append(eid)
                self._mem("reset", {"episode_id": eid})
                budget = self._prefix_budget(len(self.stream_sessions[sid]), sid)
                seed_entries = []
                for entry in entries:
                    seeded = {"op": "add", **entry}
                    seeded["text"] = str(entry.get("fact", entry.get("text", "")))
                    seed_entries.append(seeded)
                out = self._mem("write", {
                    "episode_id": eid,
                    "entries": seed_entries,
                    "budget_tokens": budget,
                    # Reconstructing a memory state the writer already legitimately built
                    # and committed elsewhere -- not new content that needs the live
                    # near-duplicate-ADD gate applied to it (see memory_server.py).
                    "skip_near_duplicate_check": True,
                })
                if not out.get("ok"):
                    raise RuntimeError(
                        f"could not seed final streaming memory for {sid}: {out.get('error')}"
                    )
                self._mem("commit", {"episode_id": eid})
                dump = self._mem("dump", {"episode_id": eid})
                stored = dump.get("entries", [])
                n_tokens = float(dump.get("total_tokens", 0))
                final_tokens.append(n_tokens)
                final_entries.append(float(len(stored)))
                final_budget_fracs.append(n_tokens / max(1, budget))
                record = {
                    "episode_id": eid,
                    "window_id": f"{sid}::final",
                    "entries": stored,
                    "n_tokens": n_tokens,
                    "capacity": budget,
                    "budget": budget,
                    "overflow": False,
                    "memory_text": "\n".join(f"- {solver_view(e)}" for e in stored),
                }
                val_memories[sid] = {
                    "entries": stored,
                    "n_tokens": n_tokens,
                    "n_entries": len(stored),
                    "budget": budget,
                }

                questions = self._streaming_validation_questions[sid]
                conversation_scores[sid] = []
                conversation_all_non_adversarial_scores[sid] = []
                # Bound each generation request while preserving one committed
                # final-memory episode for retrieval across every chunk.
                chunk_size = 32
                for start in range(0, len(questions), chunk_size):
                    chunk = questions[start : start + chunk_size]
                    passing = [[1] * len(chunk)]
                    solver_batch, _ = self._assemble_solver_branches(
                        [record], [chunk], passing
                    )
                    if solver_batch is None:
                        continue
                    # Validation is inference, not an RL sampling estimate.  The
                    # inherited solver generator otherwise uses the training
                    # temperature and rollout_n, which made identical base
                    # checkpoints report different step-0 F1 across runs.
                    old_rollout_n = self.config.actor_rollout_ref.rollout.n
                    solver_cfg = self.sp_config.setdefault("solver", {})
                    old_do_sample = solver_cfg.get("do_sample", True)
                    old_temperature = solver_cfg.get("temperature", 0.7)
                    try:
                        self.config.actor_rollout_ref.rollout.n = 1
                        solver_cfg["do_sample"] = False
                        solver_cfg["temperature"] = 0.0
                        solver_gen = self._generate_solver_trajectories(
                            solver_batch, timing
                        )
                    finally:
                        self.config.actor_rollout_ref.rollout.n = old_rollout_n
                        solver_cfg["do_sample"] = old_do_sample
                        solver_cfg["temperature"] = old_temperature
                    responses = self.tokenizer.batch_decode(
                        solver_gen.batch["responses"], skip_special_tokens=True
                    )
                    extras = solver_gen.non_tensor_batch["extra_info"]
                    per_question: Dict[int, List[float]] = {}
                    per_contract: Dict[int, List[float]] = {}
                    for response, extra in zip(responses, extras):
                        prediction = extract_answer(response)
                        # REPORTED metric: canonical SQuAD F1, identical to the
                        # memory-R2 / LoCoMo published definition. The lenient
                        # variant used for rewards is recorded beside it as a
                        # diagnostic, never substituted for it.
                        score = (
                            best_token_f1_canonical(prediction, [extra["answer"]])
                            if prediction is not None else 0.0
                        )
                        lenient_score = (
                            best_token_f1(prediction, [extra["answer"]])
                            if prediction is not None else 0.0
                        )
                        bleu_score = (
                            best_token_bleu(prediction, [extra["answer"]])
                            if prediction is not None else 0.0
                        )
                        if score == 0 and extra.get("qtype") == "temporal":
                            try:
                                pred_date = date_parser.parse(prediction, fuzzy=True).date()
                                gold_date = date_parser.parse(
                                    str(extra["answer"]), fuzzy=True
                                ).date()
                                score = float(pred_date == gold_date)
                            except (ValueError, TypeError, OverflowError):
                                pass
                        # Same two-part gate as training (see comment there):
                        # at least one search occurred AND every attempted
                        # search was well-formed.
                        if not solver_search_evidence_valid(
                            response, extra.get("search_mode", 1)
                        ):
                            score = 0.0
                        local_idx = int(extra["q_idx"])
                        per_question.setdefault(local_idx, []).append(float(score))
                        per_contract.setdefault(local_idx, []).append(
                            float(prediction is not None)
                        )
                        search_counts.append(float(len(extract_search_queries(response))))
                        search_contract_valid_list.append(float(search_contract_valid(response)))
                        no_search_results.append(float(
                            '"result": "no results"' in response
                            or "<information>no results</information>" in response
                        ))
                        chunk_q = chunk[local_idx] if local_idx < len(chunk) else {}
                        val_records.append({
                            "step": self.global_steps,
                            "conversation": sid,
                            "question": extra.get("question", ""),
                            "gold": extra.get("answer", ""),
                            "prediction": prediction,
                            "score": float(score),
                            "score_lenient": float(lenient_score),
                            "score_bleu": float(bleu_score),
                            "qtype": extra.get("qtype", ""),
                            "distance": int(chunk_q.get("distance", 0)),
                            "search_mode": int(extra.get("search_mode", 1)),
                            "search_queries": extract_search_queries(response),
                            "response": response,
                        })
                    for local_idx, question in enumerate(chunk):
                        score = float(np.mean(per_question.get(local_idx, [0.0])))
                        conversation_all_non_adversarial_scores[sid].append(score)
                        conversation_scores[sid].append(score)
                        type_scores.setdefault(question["qtype"], []).append(score)
                        distance = int(question.get("distance", 0))
                        bucket = "d1_4" if distance <= 4 else (
                            "d5_9" if distance <= 9 else "d10p"
                        )
                        distance_scores.setdefault(bucket, []).append(score)
                        contract_valid.extend(per_contract.get(local_idx, [0.0]))
        finally:
            for eid in episode_ids:
                try:
                    self._mem("reset", {"episode_id": eid})
                except Exception:
                    pass
            self.run_namespace = old_namespace

        # Persist raw validation evidence for post-hoc error analysis: without
        # this, only aggregates survive and per-question failures (fact absent
        # vs retrieval miss vs bad answer) cannot be diagnosed offline.
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        val_dir = os.path.join(run_dir, "val")
        os.makedirs(val_dir, exist_ok=True)
        with open(
            os.path.join(val_dir, f"step_{self.global_steps:04d}.jsonl"),
            "w", encoding="utf-8",
        ) as f:
            for rec in val_records:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        with open(
            os.path.join(val_dir, f"step_{self.global_steps:04d}_memory.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(val_memories, f, ensure_ascii=False, indent=1, default=str)

        per_conv = {
            sid: float(np.mean(scores)) if scores else 0.0
            for sid, scores in conversation_scores.items()
        }
        result = {
            "val/fixed_memory_mode": float(fixed_memory_mode),
            # Diagnostics beside the reported metric: the lenient F1 the reward
            # path actually optimises, and BLEU as reported alongside F1 on
            # LoCoMo. A widening f1 -> f1_lenient gap means measurement artifact,
            # not capability loss.
            "val/question_micro_f1_lenient": float(np.mean(
                [r["score_lenient"] for r in val_records]
            )) if val_records else 0.0,
            "val/question_micro_bleu": float(np.mean(
                [r["score_bleu"] for r in val_records]
            )) if val_records else 0.0,
            "val/solver_f1_all": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/streaming_final_f1": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/conversation_macro_f1": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/question_micro_f1": float(np.mean([
                score for scores in conversation_scores.values() for score in scores
            ])) if conversation_scores else 0.0,
            "val/all_non_adversarial_micro_f1": float(np.mean([
                score for scores in conversation_all_non_adversarial_scores.values()
                for score in scores
            ])) if conversation_all_non_adversarial_scores else 0.0,
            "val/solver_answer_contract_valid_rate": float(np.mean(contract_valid)) if contract_valid else 0.0,
            "val/solver_search_contract_valid_rate": float(
                np.mean(search_contract_valid_list)
            ) if search_contract_valid_list else 0.0,
            "val/solver_search_count_mean": float(np.mean(search_counts)) if search_counts else 0.0,
            "val/solver_no_search_result_rate": float(np.mean(no_search_results)) if no_search_results else 0.0,
            "val/mem_tokens_mean": float(np.mean(final_tokens)) if final_tokens else 0.0,
            "val/mem_budget_frac": float(np.mean(final_budget_fracs)) if final_budget_fracs else 0.0,
            "val/mem_entries_mean": float(np.mean(final_entries)) if final_entries else 0.0,
            "val/conversations": float(len(per_conv)),
            "val/questions": float(sum(len(v) for v in conversation_scores.values())),
            "val/questions_all_non_adversarial": float(sum(
                len(v) for v in conversation_all_non_adversarial_scores.values()
            )),
        }
        for sid, score in per_conv.items():
            result[f"val/f1_{sid.removeprefix('locomo_').replace('-', '_')}"] = score
            result[f"val/n_{sid.removeprefix('locomo_').replace('-', '_')}"] = float(
                len(conversation_scores[sid])
            )
        for qtype, scores in type_scores.items():
            result[f"val/f1_{qtype}"] = float(np.mean(scores))
            result[f"val/n_{qtype}"] = float(len(scores))
        for bucket, scores in distance_scores.items():
            # These buckets cover every final-memory question, not a qtype named
            # "retention". Use an evidence-distance name going forward. Keep the
            # old keys temporarily so existing dashboards remain comparable.
            score = float(np.mean(scores))
            count = float(len(scores))
            result[f"val/f1_evidence_distance_{bucket}"] = score
            result[f"val/n_evidence_distance_{bucket}"] = count
            result[f"val/f1_retention_{bucket}"] = score
            result[f"val/n_retention_{bucket}"] = count
        return result

    # ------------------------------------------------------------- writer gen

    def _generate_role_trajectories(
        self, batch: DataProto, timing_raw: Dict, phase: str, n: int, temperature: float
    ) -> DataProto:
        """Single-policy rollouts for one role; GRPO groups fall out of `uid` (one per prompt)."""
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_keys_to_pop = ["raw_prompt_ids"]
        for k in ("multi_modal_data", "raw_prompt", "tools_kwargs", "interaction_kwargs", "index", "agent_name"):
            if k in batch.non_tensor_batch:
                non_tensor_keys_to_pop.append(k)

        gen_batch = batch.pop(batch_keys=batch_keys_to_pop, non_tensor_batch_keys=non_tensor_keys_to_pop)
        gen_batch.meta_info["global_steps"] = self.global_steps
        gen_batch.meta_info["phase"] = phase
        gen_batch.meta_info["do_sample"] = temperature > 0
        gen_batch.meta_info["temperature"] = temperature
        gen_batch.meta_info["max_new_tokens"] = (
            self.prefix_max_new_tokens
            if phase == "prefix_refresh"
            else self.trainable_max_new_tokens
        )
        if phase == "prefix_refresh" and self.prefix_json_schema_constraint:
            # This path is inference-only: it builds the canonical cache but is
            # never used in a PPO loss. Constraining trainable writer rollouts
            # here would be incorrect until actor log-prob computation can
            # replay the same grammar mask used by SGLang.
            from quarl.memsp.stage2_prompts import WRITER_OPS_JSON_SCHEMA
            gen_batch.meta_info["json_schema"] = json.dumps(
                WRITER_OPS_JSON_SCHEMA, separators=(",", ":")
            )

        gen_batch = gen_batch.repeat(repeat_times=n, interleave=True)

        if not self.async_rollout_mode:
            gen_out = self.actor_rollout_wg.generate_sequences(gen_batch)
        else:
            gen_out = self.async_rollout_manager.generate_sequences(gen_batch)
        timing_raw.update(gen_out.meta_info.get("timing", {}))
        gen_out.meta_info.pop("timing", None)

        batch.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
        )
        batch = batch.repeat(repeat_times=n, interleave=True)
        unalias_repeated_dicts(batch, "extra_info")
        batch = batch.union(gen_out)

        for key in batch.batch.keys():
            if key not in ["old_log_probs", "ref_log_prob"]:
                batch.batch[key] = batch.batch[key].long()
        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)

        print(f"[MemSP] generated {len(batch.batch)} {phase} trajectories")
        return batch

    def _capture_role_log_prob(self, gen_batch: DataProto, role: str) -> DataProto:
        """Capture old_log_probs/entropys for one role immediately after its own
        generation, before ANY role's update this step has run.

        Root cause this fixes: writer, solver, and qproposer share one policy and
        update it sequentially within a single step (writer, then solver, then
        proposer). _update_on_trajectories previously computed each role's
        old_log_prob lazily, right before that role's own update -- so the
        second and third roles updated each step had their "old" reference
        computed AFTER an earlier role's gradient step had already moved the
        shared parameters. That silently measures drift from an
        already-updated policy instead of the one that actually produced the
        rollout, corrupting the PPO/GRPO ratio with cross-role drift unrelated
        to that role's own reward signal -- worse the later a role updates
        (proposer, updated third, is most exposed).

        Calling this right after each role's own generation call (writer/
        solver/proposer all generate before any of the three update) captures
        old_log_probs/entropys once, from the true pre-any-update policy. The
        result stays correctly row-aligned through any later filtering
        (DataProto.select_idxs preserves whatever is already unioned into
        .batch), so _update_on_trajectories only needs to skip recomputing
        when it finds old_log_probs already present.
        """
        resp_mask = gen_batch.batch["response_mask"]
        empty_rows = resp_mask.sum(-1) == 0
        if bool(empty_rows.any()):
            n_empty = int(empty_rows.sum().item())
            raise RuntimeError(
                f"{role}: {n_empty} zero-length response(s); refusing to fabricate "
                "a valid response token for log-prob computation"
            )
        try:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(gen_batch)
        except Exception as e:
            # A failed FSDP forward is not recoverable by retrying lazily: the
            # handle may already be left in HandleTrainingState.FORWARD. Abort at
            # the original failure so the checkpoint/restart path is used rather
            # than continuing until a misleading later assertion.
            raise RuntimeError(
                f"{role}: actor compute_log_prob failed; refusing to continue with "
                "possibly corrupted FSDP state"
            ) from e
        # entropys stays in the batch (not popped here) so _update_on_trajectories
        # can compute the entropy metric from whatever subset actually survives
        # to that role's update, after judge-passing/trainable filtering.
        return gen_batch.union(old_log_prob)

    def _generate_writer_trajectories(self, batch: DataProto, timing_raw: Dict) -> DataProto:
        """Writer rollouts: same plumbing as the proposer slot, phase tag 'writer'."""
        return self._generate_role_trajectories(
            batch, timing_raw, phase="writer", n=self.writer_n,
            temperature=self.sp_config.get("proposer", {}).get("temperature", 0.8),
        )

    # ------------------------------------------------------------- M7 proposer

    def _qproposer_reward_contract(self) -> str:
        if self.qprop_reward_type == "one_minus_acc":
            formula = "reward = 1 - s"
        else:
            formula = "reward = 4 * s * (1 - s)"
        gap_rule = (
            f"A valid slotted question that no post-write memory supports is instead trainable with "
            f"coverage-gap reward {self.qprop_coverage_gap_reward:g}."
            if self.qprop_coverage_gap_enable else
            "A valid question that no post-write memory supports is excluded from proposer learning; "
            "it cannot earn difficulty reward from solver failure."
        )
        return (
            "\n\nEXACT TRAINING REWARD FOR THIS RUN:\n"
            "- Your exact emitted JSON question and answer are graded. They are never repaired, "
            "canonicalized, or replaced with a judge-authored correction; a candidate that needs a "
            "correction is rejected.\n"
            f"- Unparseable output or rejection by the format, solver-view quality, grounding, "
            f"multi-hop necessity, temporal-answer, uniqueness, memory-necessity, or novelty gate gets "
            f"reward {self.qprop_invalid_penalty:g}.\n"
            f"- For a valid selected question supported by post-write memory, let s be mean raw solver "
            f"token-F1 over memory-supported solver branches; {formula}.\n"
            f"- {gap_rule} A valid candidate that receives no solver slot is excluded from the proposer "
            "optimizer rather than blamed for capacity.\n"
            "Generate one grounded, unambiguous, searchable question whose difficulty comes from the "
            "memory reasoning task, not vagueness, conversational wording, or an unsupported answer."
        )

    def _propose_questions(self, batch: DataProto, timing_raw: Dict) -> Tuple[DataProto, List[dict]]:
        """``qprop_n`` INDEPENDENTLY drawn proposer prompts per dialog, one rollout each.

        Every qtype's evidence view is the whole session (multi-hop: the whole
        current session plus exact historical turns from batched
        solver-equivalent memory search), with the proposer citing the turns it
        used. Reads extra_info only (must run BEFORE the writer phase pops the
        batch). Returns proposer trajectories and one task per row, carrying the
        raw sessions used by the gates.

        2026-08-05, both halves of one defect. Each dialog used to build ONE row
        -- one qtype, one 3-turn excerpt, drawn from an RNG seeded only by
        (window, step) -- and then draw ``qprop_n`` rollouts from it. Nothing
        varied inside that multiplicity, so a window's whole candidate set was
        N samples of a single narrow task and collapsed onto paraphrases of one
        fact (measured: every valid candidate in a checked window shared qtype
        single_hop and evidence span s5:11). `select_unique_questions` was left
        deleting the duplicates downstream, which costs solver slots without
        recovering the lost coverage.

        Now the qtype is redrawn from `stage4_quota` per candidate and the
        evidence is the session itself, so one window's ``qprop_n`` candidates
        span the quota's types and the whole conversation. Two invariants that
        motivated the old shape are untouched: the probe set is still built once
        per dialog, upstream of and independent from the writer, so every writer
        alternative is still scored on the identical questions
        (`grouped_stage4_question_sources`); and seeding stays deterministic in
        (window, step, slot), so a run is still reproducible. There is no GRPO
        group to preserve here either -- the proposer is REINFORCE++, whose
        baseline is the batch, not a per-prompt group.
        """
        from quarl.memsp.live_proposer import (
            WHOLE_SESSION_QTYPES, build_proposer_row, exact_turn_spans,
            feasible_stage4_qtypes, historical_spans_from_retrieved_ids,
            sample_stage4_qtype, stage4_evidence_pool,
        )
        from quarl.memsp.stage2_prompts import render_memory, retrieve_entries

        rows, tasks = [], []
        for ei in batch.non_tensor_batch["extra_info"]:
            wid = ei["window_id"]
            stream_id = ei["stream_id"]
            k, j = int(ei["k"]), int(ei["j"])
            sessions = self.stream_sessions[stream_id]
            prefix, new = sessions[:k], sessions[k : k + j]
            mk = json.loads(ei["mk_entries"])

            # Multi-hop's evidence pool is identical for every slot of this
            # dialog (same current turns, same pre-write bank), so the retrieval
            # round-trip runs once per dialog. It runs unconditionally because
            # whether multi_hop is FEASIBLE (>= 2 evidence turns) has to be known
            # before the qtype is drawn -- see below.
            current_turns = exact_turn_spans(new, "current")
            retrieved_ids, retrieved_count = self._retrieve_multihop_memory_ids(
                wid, mk, current_turns,
                int(ei.get("budget_words", self.memory_budget)),
            )
            historical_turns = historical_spans_from_retrieved_ids(
                prefix, mk, retrieved_ids
            )
            multihop_spans = current_turns + historical_turns
            # Sessions between a span's own session and the current ingestion
            # point. Per-span, so a candidate's distance can be derived from the
            # turns it actually cited rather than from the whole pool.
            prefix_index = {
                session["session_id"]: idx for idx, session in enumerate(prefix)
            }
            newest = k + len(new) - 1
            distance_by_span = {span["span_id"]: 0 for span in current_turns}
            for span in historical_turns:
                distance_by_span[span["span_id"]] = (
                    newest - prefix_index[span["session_id"]]
                )
            # Two citable units is the real condition: the pair may be two
            # current turns, or a current turn joined to retrieved history --
            # memory is one available source, not a required one. In practice this
            # never binds (current_turns is the whole session, ~20 turns, so it
            # held for 1,504/1,504 real candidates and can only fail on a
            # single-turn session), but it is the correct condition rather than a
            # vacuous stand-in for one.
            feasible = feasible_stage4_qtypes(
                prefix, new, mk,
                multi_hop_available=len(multihop_spans) >= 2,
            )

            for slot in range(self.qprop_n):
                rng = random.Random(stable_int_seed(
                    wid, self.global_steps, slot, base_seed=self.data_seed
                ))
                # Drawn from the quota RESTRICTED to feasible types, never
                # substituted afterwards. An infeasible type used to degrade to
                # single_hop, which silently biased the realized curriculum
                # toward single_hop; renormalizing the draw spreads that weight
                # across the remaining types in their configured proportions
                # instead. Every pool builder below raises on an infeasible
                # type, so there is no path where the realized qtype differs
                # from the drawn one.
                qtype = sample_stage4_qtype(self.stage4_quota, rng, feasible)
                retrieved_memory_ids = []
                retrieved_memory_candidate_count = 0
                context_spans = None
                if qtype == "multi_hop":
                    # Copy: sibling slots must not share one list object, or a
                    # later in-place edit anywhere downstream would silently
                    # rewrite another candidate's recorded evidence.
                    spans = list(multihop_spans)
                    retrieved_memory_ids = list(retrieved_ids)
                    retrieved_memory_candidate_count = retrieved_count
                elif qtype in WHOLE_SESSION_QTYPES:
                    spans, context_spans, pool_distance = stage4_evidence_pool(
                        prefix, new, qtype, rng, memory_entries=mk
                    )
                    # retention draws ONE prefix session, so every citable turn in
                    # its pool shares that session's distance.
                    span_distance = {
                        span["span_id"]: pool_distance for span in spans
                    }
                else:
                    raise ValueError(
                        f"stage4_quota contains qtype {qtype!r}, which has no "
                        "evidence pool; expected multi_hop or one of "
                        f"{WHOLE_SESSION_QTYPES}"
                    )
                # No empty-pool fallback: an empty citable set would render an
                # evidence section of "(empty)" and burn a rollout on a prompt
                # nothing can answer. Every pool builder raises instead, so this
                # is an assertion, not a recovery path.
                query = "\n".join(str(span.get("text", "")) for span in spans)
                if not query.strip():
                    raise ValueError(
                        f"empty evidence pool for window {wid} qtype {qtype}"
                    )
                working = retrieve_entries(mk, query, self.proposer_retrieval_topk)
                # Multi-hop receives only exact raw evidence turns. Showing a
                # second, summarized memory view would undermine provenance and
                # make it unclear which evidence_ids the proposal actually used.
                memory_text = None if qtype == "multi_hop" else render_memory(working)
                row = build_proposer_row(
                    wid, stream_id, qtype, spans, index=len(rows),
                    memory_text=memory_text, context_spans=context_spans,
                )
                row["prompt"][1]["content"] += self._qproposer_reward_contract()
                rows.append(row)
                tasks.append({"window_id": wid, "stream_id": stream_id, "qtype": qtype,
                              "spans": spans, "sessions": prefix + new,
                              "distance_by_span": (
                                  distance_by_span if qtype == "multi_hop" else span_distance
                              ),
                              "cited_evidence": context_spans is not None,
                              # Per-dialog, identical for every slot: which types
                              # this episode could support at all. Reported as
                              # qprop/infeasible_frac_* so a qtype the curriculum
                              # asked for but the data cannot carry is visible,
                              # rather than showing up as another type's share.
                              "infeasible_qtypes": sorted(
                                  set(self.stage4_quota) - feasible
                              ),
                              "retrieved_memory_ids": retrieved_memory_ids,
                              "retrieved_memory_candidate_count": retrieved_memory_candidate_count,
                              "retrieved_memory_global_limit": self.multi_hop_cfg["global_retrieval_topk"],
                              "seed": rng.randrange(1 << 30)})

        prop_batch = self._prepare_solving_batch_from_data(rows)
        prop_gen = self._generate_role_trajectories(
            prop_batch, timing_raw, phase="qproposer", n=1,
            temperature=self.qprop_temperature,
        )
        return prop_gen, tasks

    def _solver_verify_candidates(
        self, parsed: Dict[int, dict], timing_raw: Dict
    ) -> Dict[int, dict]:
        """Empirical alternative to gate_A's LLM-judge call (2026-08-04).

        Have the CURRENT solver policy actually attempt each candidate given
        only its own evidence spans plus sampled distractor noise -- Search
        Self-Play's real RAG-verification mechanism (arXiv 2510.18821, the
        paper this repo is built on): "collect the search results from the
        proposer's trajectory as the RAG documents... mix in some unrelated
        documents from other trajectories... let the solver answer." Our
        domain has no search trajectory to reuse (the qproposer picks spans
        directly, it doesn't search), so the direct analogue is the
        candidate's own selected evidence spans playing the role of "the
        proposer's retrieved documents," with sampled distractor spans as
        the noise. The writer hasn't run yet at this point in the step, so
        this is also the only evidence available -- there is no memory bank
        to check against yet regardless.

        `parsed` maps candidate index -> {"q", "a", "spans", "sessions",
        "stream_id", "rng"} for every candidate that passed cheap parse-level
        checks. Returns {k: gate_a_compatible dict} for EVERY key in `parsed`.

        Fails LOUD, on purpose (2026-08-05, user directive). This used to
        swallow any error and return {}, which fell every candidate back to the
        judge-based gate_A -- silently replacing the empirical mechanism being
        evaluated with the frozen-judge opinion it exists to get away from, and
        producing a step whose metrics are indistinguishable from a healthy one.
        A verification-infra problem is now a crash to be fixed, not a quiet
        change of method. The only non-verifying path left is the explicit
        `enable_solver_verification=false` config switch.
        """
        from quarl.memsp.question_factory import render_spans, sample_distractors

        if not parsed or not self.qprop_enable_solver_verification:
            return {}

        ks = sorted(parsed.keys())
        mem_records: List[dict] = []
        questions_per_mem: List[List[dict]] = []
        record_to_k: List[int] = []
        episode_ids: List[str] = []
        for k in ks:
            spec = parsed[k]
            evidence_ids = [sp["span_id"] for sp in spec["spans"]]
            distractors = sample_distractors(
                spec["sessions"], evidence_ids, spec["rng"],
                self.qprop_verification_distractors,
            )
            combined = list(spec["spans"]) + list(distractors)
            spec["rng"].shuffle(combined)
            episode_id = (
                f"qpropverify::{spec['stream_id']}::s{self.global_steps}::k{k}"
            )
            episode_ids.append(episode_id)
            entries = [
                {"op": "add", "text": sp["text"],
                 "source_sessions": [{"session_id": sp.get("session_id", ""),
                                       "timestamp": sp.get("timestamp", "")}],
                 "source_span_ids": [sp["span_id"]]}
                for sp in combined
            ]
            self._mem("reset", {"episode_id": episode_id})
            seed_out = self._mem("write", {
                "episode_id": episode_id, "entries": entries,
                "skip_near_duplicate_check": True,
            })
            if not seed_out.get("ok"):
                raise RuntimeError(
                    "qproposer verification could not seed its evidence "
                    f"episode {episode_id}: {seed_out.get('error')}"
                )
            self._mem("commit", {"episode_id": episode_id})
            mem_records.append({
                "episode_id": episode_id,
                "memory_text": render_spans(combined),
            })
            questions_per_mem.append([{"q": spec["q"], "a": spec["a"]}])
            record_to_k.append(k)

        results: Dict[int, dict] = {}
        dummy_c = [[1] for _ in mem_records]
        batch, _rows = self._assemble_solver_branches(
            mem_records, questions_per_mem, dummy_c,
            shuffle_seed=stable_int_seed(
                self.run_namespace, self.global_steps,
                "qprop_verification", base_seed=self.data_seed,
            ),
        )
        if batch is None:
            raise RuntimeError(
                "qproposer verification assembled no solver batch for "
                f"{len(mem_records)} candidate evidence episodes"
            )
        gen = self._generate_solver_trajectories(batch, timing_raw)
        responses = self.tokenizer.batch_decode(
            gen.batch["responses"], skip_special_tokens=True
        )
        extra = gen.non_tensor_batch["extra_info"]
        for i in range(len(responses)):
            record_idx = extra[i].get("writer_idx")
            if record_idx is None or record_idx >= len(record_to_k):
                raise RuntimeError(
                    "qproposer verification got solver row "
                    f"{i} with writer_idx {record_idx!r}, outside "
                    f"the {len(record_to_k)} evidence episodes"
                )
            k = record_to_k[record_idx]
            pred = extract_answer(responses[i]) or ""
            f1 = best_token_f1(pred, [parsed[k]["a"]])
            results[k] = {
                "passed": f1 >= self.qprop_verification_f1_threshold,
                "supporting_span_ids": [],
                "empirical_f1": f1,
                "solver_prediction": pred,
            }

        for episode_id in episode_ids:
            self._mem("reset", {"episode_id": episode_id})
        # Coverage is the whole point: a candidate missing from `results`
        # would be gated by the judge instead, which is exactly the silent
        # method switch this raise exists to prevent.
        missing = sorted(set(parsed) - set(results))
        if missing:
            raise RuntimeError(
                f"qproposer verification covered {len(results)}/"
                f"{len(parsed)} candidates; {missing[:8]} unverified. "
                "Refusing to gate them with the judge instead."
            )
        return results

    def _gate_proposals(
        self, prop_gen: DataProto, tasks: List[dict], timing_raw: Optional[Dict] = None
    ) -> List[dict]:
        """Parse + gate every proposer rollout. Gates A-C run threaded against the
        frozen judge endpoint (unless solver-verification replaces gate_A, see
        below); gate D (shared dedup buffer) runs serially after.

        Returns one candidate record per rollout, aligned with prop_gen rows.
        """
        from quarl.memsp.live_proposer import (
            evidence_label_map,
            gate_candidate,
            parse_candidate_details,
        )

        raw_responses = self.tokenizer.batch_decode(
            prop_gen.batch["responses"], skip_special_tokens=True
        )
        responses = [strip_leading_think(r) for r in raw_responses]
        n = len(responses)
        cands: List[Optional[dict]] = [None] * n

        def parse(k):
            t = tasks[k]
            span_by_id = {span["span_id"]: span for span in t["spans"]}
            # Every whole-session prompt prints dense E# labels; resolve them
            # back to span IDs here so gating, provenance, and artifacts are
            # unchanged. `cites` is the whole-session contract: the proposer
            # chose its own evidence out of the session, so the gates must run
            # against exactly the turns it cited, not the pool it was offered.
            cites = t["qtype"] == "multi_hop" or t.get("cited_evidence", False)
            labels = evidence_label_map(t["spans"]) if cites else None
            q, a, evidence_ids = parse_candidate_details(
                responses[k],
                qtype=t["qtype"],
                allowed_evidence_ids=set(span_by_id),
                evidence_label_map=labels,
                require_evidence=cites,
            )
            selected_spans = (
                [span_by_id[span_id] for span_id in evidence_ids]
                if cites and q else t["spans"]
            )
            selected_current = any(
                span.get("source_kind") == "current" for span in selected_spans
            )
            # Distance is a property of what the candidate CITED, not of the pool
            # it was offered. Taking it from the pool gave a same-session
            # composition the pool's nonzero distance, i.e. labelled it a
            # long-range retention probe in every distance-bucketed metric.
            distance_by_span = t["distance_by_span"]
            cited_distance = max(
                (distance_by_span.get(span["span_id"], 0) for span in selected_spans),
                default=0,
            )
            base = {
                "distance": cited_distance,
                "infeasible_qtypes": t["infeasible_qtypes"],
                "raw_response": raw_responses[k],
                "parsed_response": responses[k],
                "stream_id": t["stream_id"],
                "window_id": t["window_id"],
                "selected_evidence_ids": evidence_ids,
                "source_spans": [dict(span) for span in selected_spans],
                "candidate_evidence_pool": [dict(span) for span in t["spans"]],
                "retrieved_memory_ids": list(t["retrieved_memory_ids"]),
                "retrieved_memory_candidate_count": t["retrieved_memory_candidate_count"],
                "retrieved_memory_global_limit": t["retrieved_memory_global_limit"],
            }
            if not q or (t["qtype"] == "multi_hop" and not selected_current):
                return k, None, {
                    "valid": False, "q": None, "a": None, "qtype": t["qtype"],
                    "reject_stage": "parse", "relabeled": False, "gates": {}, **base,
                }
            rng = random.Random((t["seed"] + k) & 0x7FFFFFFF)
            spec = {
                "q": q, "a": a, "spans": selected_spans, "sessions": t["sessions"],
                "stream_id": t["stream_id"], "rng": rng, "qtype": t["qtype"], "base": base,
            }
            return k, spec, None

        parsed: Dict[int, dict] = {}
        invalid: Dict[int, dict] = {}
        for k in range(n):
            k2, spec, invalid_rec = parse(k)
            if spec is not None:
                parsed[k2] = spec
            else:
                invalid[k2] = invalid_rec

        # Batched, empirical alternative to gate_A's per-candidate judge call
        # (2026-08-04): one solver-generation pass covering every parse-valid
        # candidate this step, instead of a threaded per-candidate judge HTTP
        # call. Empty dict (verification disabled, or every candidate failed
        # verification infra) means every candidate falls back to gate_A.
        precomputed_gate_a = self._solver_verify_candidates(
            parsed, timing_raw if timing_raw is not None else {}
        )

        def finish(k):
            spec = parsed[k]
            t_sessions = spec["sessions"]
            rec = gate_candidate(
                self.factory, t_sessions, spec["stream_id"], spec["q"], spec["a"],
                spec["spans"], spec["qtype"], spec["rng"], skip_dedup=True,
                enable_gate_q=self.qprop_enable_gate_q,
                enable_gate_mh=self.qprop_enable_gate_mh,
                precomputed_gate_a=precomputed_gate_a.get(k),
            )
            rec["qtype"] = spec["qtype"]
            rec.update(spec["base"])
            return k, rec

        for k, rec in invalid.items():
            cands[k] = rec
        with ThreadPoolExecutor(max_workers=self.judge_workers) as ex:
            for k, rec in ex.map(finish, list(parsed.keys())):
                cands[k] = rec

        # Gate D compares this PPO batch only with questions accepted before the
        # batch. Mutating the buffer after every sibling made acceptance depend
        # on rollout order: the first paraphrase passed and equally valid later
        # siblings received -1. That corrupts GRPO credit. Same-batch redundancy
        # is handled by live-slot selection; it is not a question-validity error.
        historical = {
            sid: list(buf) for sid, buf in self.factory.dedup_buffers.items()
        }
        accepted_tokens = []
        for k in range(n):
            rec = cands[k]
            if rec["valid"]:
                sid = tasks[k]["stream_id"]
                toks = set(re.findall(r"\w+", rec["q"].lower()))
                duplicate = any(
                    len(toks & prev) / max(1, len(toks | prev))
                    >= self.factory.dedup_threshold
                    for prev in historical.get(sid, [])
                )
                if duplicate:
                    rec["valid"] = False
                    rec["reject_stage"] = "gate_D"
                    rec.setdefault("gates", {})["D_novelty"] = {
                        "passed": False,
                        "reason": "historical_jaccard_duplicate",
                        "threshold": self.factory.dedup_threshold,
                    }
                else:
                    rec.setdefault("gates", {})["D_novelty"] = {
                        "passed": True,
                        "threshold": self.factory.dedup_threshold,
                    }
                    accepted_tokens.append((sid, toks))
        for sid, toks in accepted_tokens:
            self.factory.dedup_buffers.setdefault(sid, []).append(toks)
        # bound the novelty window so late-run proposals aren't rejected wholesale
        for buf in self.factory.dedup_buffers.values():
            del buf[:-self.qprop_dedup_buffer]
        return cands

    def _compute_qproposer_rewards(
        self, prop_gen: DataProto, cands: List[dict],
        questions_per_mem: List[List[dict]], c: List[List[int]],
        acc: Dict[Tuple[int, int], List[float]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Reward valid, actionable questions for exposing solver difficulty.

        A proposal first has to be parseable and pass the raw-session gates.  If
        the updated memory also supports it, it receives a small actionability
        bonus plus the SSP difficulty objective.  This prevents the overwhelmingly
        common rejection penalty from being the only proposer learning signal and
        prevents unanswerable questions from farming minimax reward.

        The reference behavior remains solver-F1-only: a valid question with
        no memory-supported branch is excluded because it has no solver F1
        target. Optional coverage-gap credit is an explicit, disabled-by-
        default ablation rather than silently changing that objective.
        """
        n = len(cands)
        # gather solver scores per live candidate (judge-passing branches
        # only); separately track candidates that reached a slot where the
        # judge said the current memory is insufficient (c=0) -- a real
        # coverage gap, not an unevaluated candidate.
        per_cand: Dict[int, List[float]] = {}
        gap_ks: set = set()
        for i, qs in enumerate(questions_per_mem):
            for j, q in enumerate(qs):
                k = q.get("_prop_k")
                if k is None:
                    continue
                if c[i][j] == 1:
                    per_cand.setdefault(k, []).extend(acc.get((i, j), []))
                else:
                    gap_ks.add(k)

        vals = torch.zeros(n, dtype=torch.float32)
        s_used, scored_vals, unused_valid, gap_used = [], [], [], []
        for k, rec in enumerate(cands):
            if not rec["valid"]:
                # One flat penalty for any invalid reason (parse failure or any
                # gate) -- no per-gate severity ranking to hand-pick.
                vals[k] = self.qprop_invalid_penalty
                rec["proposer_trainable"] = True
                rec["proposer_reward_reason"] = (
                    f"invalid_or_rejected:{rec.get('reject_stage') or 'unknown'}"
                )
                rec["solver_success_rate"] = None
                continue
            scores = per_cand.get(k, [])
            if not scores:
                if k in gap_ks and getattr(self, "qprop_coverage_gap_enable", False):
                    # Experimental arm only: reached a slot, but the judge says
                    # memory is insufficient. The reference F1-only path below
                    # excludes this candidate.
                    vals[k] = self.qprop_coverage_gap_reward
                    rec["proposer_trainable"] = True
                    rec["coverage_gap"] = True
                    rec["proposer_reward_reason"] = "coverage_gap_ablation"
                    rec["solver_success_rate"] = None
                    gap_used.append(k)
                    continue
                # Never reached a slot at all -- unevaluated, not the
                # candidate's fault. Exclude from the proposer optimizer so
                # neither -1 nor a baseline-relative 0 leaks another role's
                # outcome.
                unused_valid.append(k)
                rec["proposer_trainable"] = False
                rec["solver_success_rate"] = None
                continue
            s = float(np.mean(scores))
            rec["solver_success_rate"] = s
            s_used.append(s)
            if self.qprop_reward_type == "one_minus_acc":
                # SSP's minimax reward vs the solver — well-posed here only over
                # judge-passing branches (never-passing questions earn 0, else
                # unstorable questions would farm maximum reward)
                difficulty = 1.0 - s
            else:
                difficulty = 4.0 * s * (1.0 - s)
            # Raw difficulty, no actionability floor: a trivially-easy-but-
            # supported question (s->1, difficulty->0) and a judge-unsupported
            # one (0.0 below) both correctly land near 0 -- neither tested the
            # solver's boundary, so they shouldn't be pulled apart by an
            # arbitrary bonus.
            scored_vals.append(difficulty)
            vals[k] = difficulty
            rec["proposer_trainable"] = True
            rec["proposer_reward_reason"] = "solver_difficulty"
        # valid candidates that never reached a solver slot did nothing wrong —
        # park them at the mean of scored candidates (≈ zero advantage) rather
        # than at 0, which would punish them below the REINFORCE++ baseline.
        # This neutral value is logging-only: these trajectories are excluded from
        # the proposer update, avoiding both cross-role blame and reward hacking.
        slotted = {q.get("_prop_k") for qs in questions_per_mem for q in qs}
        fill = float(np.mean(scored_vals)) if scored_vals else 0.0
        for k in unused_valid:
            vals[k] = fill
            cands[k]["proposer_reward_reason"] = (
                "excluded_memory_unsupported"
                if k in slotted else "excluded_no_solver_slot"
            )

        reward_formula = (
            "1-s" if self.qprop_reward_type == "one_minus_acc" else "4*s*(1-s)"
        )
        for k, rec in enumerate(cands):
            rec["proposer_reward"] = float(vals[k])
            rec["proposer_reward_components"] = {
                "trainable": bool(rec.get("proposer_trainable", False)),
                "reason": rec.get("proposer_reward_reason", "unknown"),
                "valid": bool(rec.get("valid", False)),
                "reject_stage": rec.get("reject_stage"),
                "reward_formula": reward_formula,
                "solver_success_rate": rec.get("solver_success_rate"),
                "invalid_penalty": float(self.qprop_invalid_penalty),
                "coverage_gap_enabled": bool(self.qprop_coverage_gap_enable),
                "coverage_gap_reward": float(self.qprop_coverage_gap_reward),
                "assigned_reward": float(vals[k]),
            }

        rejects = Counter(rec["reject_stage"] for rec in cands if not rec["valid"])
        metrics = {
            "qprop/valid_rate": float(np.mean([rec["valid"] for rec in cands])),
            "qprop/reward_mean": float(vals.mean()),
            "qprop/memory_unsupported": sum(k in slotted for k in unused_valid),
            "qprop/valid_unslotted": sum(k not in slotted for k in unused_valid),
            "qprop/coverage_gap_count": len(gap_used),
            "qprop/coverage_gap_frac": len(gap_used) / max(1, n),
            "qprop/coverage_gap_reward_mean": self.qprop_coverage_gap_reward if gap_used else 0.0,
            "qprop/reject_parse": rejects.get("parse", 0),
            "qprop/reject_gate_A": rejects.get("gate_A", 0),
            "qprop/reject_gate_Q": rejects.get("gate_Q", 0),
            "qprop/reject_gate_B": rejects.get("gate_B", 0),
            "qprop/reject_gate_MH": rejects.get("gate_MH", 0),
            "qprop/reject_gate_T": rejects.get("gate_T", 0),
            "qprop/reject_gate_C": rejects.get("gate_C", 0),
            "qprop/reject_gate_D": rejects.get("gate_D", 0),
            "qprop/reject_gate_error": rejects.get("gate_error", 0),
            "qprop/reject_gate_format": rejects.get("gate_format", 0),
            "qprop/relabeled": sum(1 for rec in cands if rec.get("relabeled")),
            "qprop/multihop_retrieved_candidates_mean": float(np.mean([
                rec.get("retrieved_memory_candidate_count", 0) for rec in cands
                if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/multihop_retrieved_selected_mean": float(np.mean([
                len(rec.get("retrieved_memory_ids", [])) for rec in cands
                if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/multihop_global_cap_hit_frac": float(np.mean([
                rec.get("retrieved_memory_candidate_count", 0)
                > rec.get("retrieved_memory_global_limit", 24)
                for rec in cands if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/success_rate_mean": float(np.mean(s_used)) if s_used else 0.0,
            "qprop/success_rate_std": float(np.std(s_used)) if s_used else 0.0,
            "qprop/solver_zero_on_scored_frac": float(np.mean([
                s <= 0.0 for s in s_used
            ])) if s_used else 0.0,
            "qprop/reward_ge_0_8_on_scored_frac": float(np.mean([
                reward >= 0.8 for reward in scored_vals
            ])) if scored_vals else 0.0,
            "qprop/speech_act_wording_on_scored_frac": float(np.mean([
                bool(re.search(
                    r"\bwhat\b.{0,100}\b(?:said|mention(?:ed)?|shared|discuss(?:ed)?|told|asked|promised)\b",
                    str(cands[k].get("q", "")), re.I,
                ))
                for k, rec in enumerate(cands)
                if rec.get("proposer_reward_reason") == "solver_difficulty"
            ])) if s_used else 0.0,
            "qprop/n_scored": len(s_used),
            "qprop/scored_frac": len(s_used) / max(1, n),
            "qprop/reward_on_scored": float(np.mean(scored_vals)) if scored_vals else 0.0,
            "qprop/actionable_valid_frac": len(s_used) / max(
                1, sum(bool(rec["valid"]) for rec in cands)
            ),
        }
        for stage in (
            "parse", "gate_Q", "gate_A", "gate_MH", "gate_B", "gate_T",
            "gate_C", "gate_D", "gate_error", "gate_format",
        ):
            metrics[f"qprop/reject_{stage}_rate"] = rejects.get(stage, 0) / max(1, n)
        # Verification coverage. gate_A is either the CURRENT solver policy
        # empirically attempting the question or a frozen judge's opinion, and
        # the switch between them happens silently on any infra hiccup. Anything
        # below 1.0 here (with solver verification enabled) means part of the
        # step was gated by opinion instead of measurement.
        reached_gate_a = [rec for rec in cands if rec.get("gate_a_source")]
        metrics["qprop/reached_gate_a"] = len(reached_gate_a)
        metrics["qprop/solver_verified_frac"] = float(np.mean([
            rec["gate_a_source"] == "solver_verification" for rec in reached_gate_a
        ])) if reached_gate_a else 0.0

        # Curriculum realization. The qtype draw is renormalized over the types
        # an episode can actually support, so the realized type always equals the
        # drawn one -- there is no degrade to count. What CAN silently distort the
        # curriculum is infeasibility: a window with no event-time turn cannot
        # carry temporal at all, and temporal's quota weight is redistributed
        # over the other types. Without this pair of metrics that shows up only
        # as another type's inflated share.
        for qtype in sorted(self.stage4_quota):
            metrics[f"qprop/realized_frac_{qtype}"] = float(np.mean([
                rec.get("qtype") == qtype for rec in cands
            ])) if cands else 0.0
            metrics[f"qprop/infeasible_frac_{qtype}"] = float(np.mean([
                qtype in (rec.get("infeasible_qtypes") or []) for rec in cands
            ])) if cands else 0.0
        for qtype in sorted({rec.get("qtype", "unknown") for rec in cands}):
            subset = [rec for rec in cands if rec.get("qtype", "unknown") == qtype]
            metrics[f"qprop/valid_rate_{qtype}"] = float(np.mean([
                rec["valid"] for rec in subset
            ]))
            # gate_Q is the dominant rejection reason overall; break it down by
            # qtype specifically to test whether it's disproportionately
            # rejecting multi_hop's "genuine composition vs two
            # questions stapled together" distinction (a subtle 3-vote LLM
            # judgment call) versus rejecting uniformly across qtypes for a
            # more generic vagueness/lexical-anchor reason. Not previously
            # visible -- reject_gate_Q_rate was only logged in aggregate.
            metrics[f"qprop/reject_gate_Q_rate_{qtype}"] = float(np.mean([
                rec.get("reject_stage") == "gate_Q" for rec in subset
            ]))
        return self._place_last_token(vals, prop_gen), metrics
