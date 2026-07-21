"""MemSP stage-1 trainer: writer in the proposer slot, two-channel rewards (plan M4).

Fork of ssp_ray_trainer.py — do not edit that file in place. One policy, two
reward-attributed phases per step:

  writer phase   read dialog window -> emit memory entries under budget B
                 (questions absent from context: temporal firewall)
  commit         entries are written to the memory server per trajectory
                 (episode_id namespacing; commit freezes the store mechanically)
  judge hook     frozen sufficiency judge scores every (M, q_i) -> c_i in {0,1}
  solver phase   N gated questions per dialog from the OFFLINE question pool
                 (M3 factory); solver answers from M alone (M in context, stage 1)
  rewards        writer: alpha*mean(c_i) + (1-alpha)*mean(solver acc) - mu*|M|/B
                 solver: EM score, judge-passing (c_i=1) branches only
  updates        separate GRPO passes per role; groups fall out of `uid`:
                 writer group = rollouts of one dialog, solver group = one (M, q)

Attribution logging per question: {judge_pass, solver_correct} ->
write-failure / read-failure / success counts (the diagnosis dashboard).
"""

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
from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer
from quarl.utils.llm_as_a_judge import create_sync_llm_judge
from quarl.memsp.scoring import best_token_f1, extract_answer, extract_search_queries
from quarl.memsp.stage2_prompts import charged_text

import logging

logger = logging.getLogger(__name__)

MEMORY_BLOCK_RE = re.compile(r"<memory>(.*?)</memory>", re.DOTALL | re.IGNORECASE)
ENTRY_RE = re.compile(r"^\s*[-*]\s+(.+)$", re.MULTILINE)


def parse_memory_entries(text: str, max_entries: int = 64) -> List[str]:
    """Extract memory entries from the writer's response."""
    m = MEMORY_BLOCK_RE.search(text)
    scope = m.group(1) if m else text
    entries = [e.strip() for e in ENTRY_RE.findall(scope) if e.strip()]
    return entries[:max_entries]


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
        self.validation_max_batches = int(mcfg.get("validation_max_batches", 1))
        self._validation_batch_cursor = 0
        self.writer_adv_estimator = str(mcfg.get("writer_adv_estimator", "reinforce_plus_plus"))
        refresh_cfg = mcfg.get("prefix_refresh", OmegaConf.create({}))
        self.prefix_refresh_enabled = bool(refresh_cfg.get("enable", True))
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
        self.offline_new_questions = int(mcfg.get("offline_new_questions", 1))
        self.offline_retention_questions = int(mcfg.get("offline_retention_questions", 1))
        self.writer_n = int(self.sp_config.get("proposer", {}).get("n", 4))
        self.memory_server_url = mcfg.get("memory_server_url", "http://localhost:8100").rstrip("/")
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

        pool_path = mcfg.get("question_pool", None)
        self.question_pool: Dict[str, List[dict]] = {}
        if self.stage in (2, 4):
            # stage-2/4 episodes carry their questions in extra_info (M6.3 ingestion-time pool)
            print(f"[MemSP] stage {self.stage}: questions ride in episode extra_info; pool not loaded")
        else:
            assert pool_path, "memsp.question_pool must point to the M3 factory output jsonl"
            with open(pool_path) as f:
                for line in f:
                    row = json.loads(line)
                    self.question_pool.setdefault(row["window_id"], []).append(row)
            n_q = sum(len(v) for v in self.question_pool.values())
            print(f"[MemSP] question pool: {len(self.question_pool)} windows, {n_q} gated questions")

        # ---- M7: live gated proposer (stage 3 = fresh windows, stage 4 = ops episodes) ----
        if self.stage in (3, 4):
            import pandas as pd

            m7 = mcfg.get("m7", OmegaConf.create({}))
            self.live_proposer_enabled = bool(m7.get("enable", True))
            self.live_proposer_train_updates = bool(m7.get("train_updates", True))
            self.qprop_temperature = float(m7.get("temperature", 0.9))
            # One flat penalty for every invalid candidate (unparseable or any
            # gate rejection) -- no per-gate severity ranking, no actionability
            # floor on scored candidates: reward is the raw difficulty measure
            # directly, so a trivially-easy-but-supported question and a
            # judge-unsupported one are both correctly ~0 (neither tested the
            # solver's boundary), rather than being propped apart by an
            # arbitrary bonus.
            self.qprop_invalid_penalty = float(m7.get("invalid_penalty", -1.0))
            self.qprop_dedup_buffer = int(m7.get("dedup_buffer", 32))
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

        if self.stage == 3:
            import pandas as pd

            windows_path = m7.get("windows_parquet", None) or os.path.join(
                os.environ.get("REPO_DIR", "."), "data/streams/stage1_windows.parquet"
            )
            wdf = pd.read_parquet(windows_path)
            wdf = wdf[wdf.window_id.isin(self.question_pool.keys())]
            self.window_meta = {
                r.window_id: {
                    "sessions": r.sessions,
                    "n_sessions": int(r.n_sessions),
                    "has_update_signal": bool(r.has_update_signal),
                    "stream_id": r.stream_id,
                }
                for r in wdf.itertuples()
            }
            self.qtype_quota = dict(mcfg.get(
                "qtype_quota", {"single_hop": 0.4, "multi_hop": 0.2, "temporal": 0.2, "update": 0.2}
            ))
            print(f"[MemSP] stage 3: live proposer over {len(self.window_meta)} windows "
                  f"(pool = fallback), qprop_n={self.qprop_n}")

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
                {"cross_time": 0.25, "single_hop": 0.2, "temporal": 0.15,
                 "retention": 0.15, "multi_hop": 0.25},
            ))
            # collusion insurance: at most this many solver slots per episode come
            # from the live proposer; the rest stay independent offline probes
            requested_live_max = int(m7.get(
                "live_questions_max", self.questions_per_dialog // 2
            ))
            reserved_offline = self.offline_new_questions + self.offline_retention_questions
            self.live_questions_max = min(
                requested_live_max,
                max(0, self.questions_per_dialog - reserved_offline),
            )
            if self.live_questions_max != requested_live_max:
                logger.warning(
                    "memsp.m7.live_questions_max=%s exceeds the slots left after "
                    "reserving %s offline questions; clamped to %s",
                    requested_live_max, reserved_offline, self.live_questions_max,
                )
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
                  f"{len(self.stream_sessions)} streams, qprop_n={self.qprop_n}, "
                  f"live slots <= {self.live_questions_max}/{self.questions_per_dialog}; "
                  f"streaming val={self._validation_stream_ids}")

        self._factory = None  # lazily constructed gate runner (needs env QUARK_BASE_URL)
        self._judge = None  # lazily constructed (needs env QUARK_BASE_URL/QUARK_MODEL)

        status = self._mem("status", {})
        if self.require_memory_tokenizer and not status.get("tokenizer_enabled"):
            raise RuntimeError(
                "Memory server is using whitespace counts. Restart it with "
                "--tokenizer equal to actor_rollout_ref.model.path."
            )
        print(f"[MemSP] memory budget counter: {status.get('tokenizer_name') or 'whitespace'}")

    @property
    def judge(self):
        if self._judge is None:
            self._judge = create_sync_llm_judge(
                base_url=os.environ["QUARK_BASE_URL"],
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
                base_url=os.environ["QUARK_BASE_URL"],
                model=os.environ.get("QUARK_MODEL", "judge"),
                api_key=os.environ.get("QUARK_API_KEY", "none"),
                n_votes=self._gate_cfg["n_votes"],
                distractors=self._gate_cfg["distractors"],
                necessity_samples=self._gate_cfg["necessity_samples"],
                dedup_threshold=self._gate_cfg["dedup_threshold"],
            )
        return self._factory

    # ------------------------------------------------------------- memory ops

    def _mem(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.memory_server_url}/{endpoint}"
        r = requests.get(url, timeout=30) if endpoint == "status" else requests.post(
            url, json=payload, timeout=30
        )
        r.raise_for_status()
        return r.json()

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
        n_candidates = max(1, self.prefix_refresh_n_candidates)
        temperature = 0.0 if n_candidates == 1 else self.prefix_refresh_temperature
        candidates = [
            self._run_one_prefix_refresh_candidate(temperature)
            for _ in range(n_candidates)
        ]

        snapshots: Dict[str, dict] = {}
        totals = Counter()
        refresh_records = []
        all_degenerate_streams = 0
        for sid in self.stream_sessions:
            scored = []
            for cand_idx, (cand_snapshots, cand_totals, cand_records, cand_stream_stats) in enumerate(candidates):
                stats = cand_stream_stats.get(sid)
                if stats is None:
                    continue
                scored.append((cand_idx, stats["contract_valid_rate"], stats["final_tokens"]))
            survivors = [s for s in scored if s[1] >= self.prefix_refresh_contract_valid_floor]
            if not survivors and self._online_prefixes.get(sid):
                # Every independent candidate agreed this stream came out
                # degenerate -- much stronger evidence of real policy collapse
                # than one bad sample, so keep the previous cache another
                # window rather than accepting a rebuild every candidate
                # itself flagged as broken.
                all_degenerate_streams += 1
                snapshots[sid] = self._online_prefixes[sid]
                continue
            pool = survivors if survivors else scored
            winner_idx = max(pool, key=lambda s: s[2])[0]
            cand_snapshots, cand_totals, cand_records, _ = candidates[winner_idx]
            snapshots[sid] = cand_snapshots[sid]
            totals.update({k: cand_totals.get(f"{sid}::{k}", 0) for k in
                           ("emitted", "invalid", "partial", "zero_op_responses",
                            "applied", "skipped_unknown_id", "skipped_budget")})
            refresh_records.extend(
                r for r in cand_records if r["stream_id"] == sid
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
            f"n_candidates={n_candidates}, all_degenerate_streams={all_degenerate_streams}, "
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
                totals.get("skipped_unknown_id", 0) + totals.get("skipped_budget", 0)
            ),
            "memsp/prefix_refresh_candidates": float(n_candidates),
            "memsp/prefix_refresh_all_degenerate_rate": float(
                all_degenerate_streams / max(1, len(self.stream_sessions))
            ),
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
                max_prompt = int(self.config.data.max_prompt_length)
                # The async multi-turn rollout re-applies the chat template to
                # raw messages. Bound the optional retrieved-memory context at
                # the source, preserving the system instructions and complete
                # current session instead of relying on destructive left
                # truncation inside RLHFDataset.
                #
                # SAFETY_MARGIN: the rollout-time async request check
                # (verl/workers/rollout/schemas.py, AsyncRolloutRequest) has
                # been observed to measure a prompt as ~200 tokens LONGER than
                # this local re-encoding of the same messages (e.g. 8408 vs
                # 8192) -- root cause not fully pinned down (candidates:
                # tokenize=True direct chat-template tokenization vs.
                # tokenize=False+re-encode of the rendered string taking
                # slightly different special-token paths), but the mismatch is
                # consistent enough that an oversized prompt slipping past this
                # guard corrupts the actor's batch shapes downstream and
                # crashes the writer policy update. Reserve headroom and,
                # as a last resort, truncate rather than raise -- crashing
                # the whole training run over one oversized prefix-refresh
                # prompt is worse than losing some of that prompt's oldest
                # session content.
                SAFETY_MARGIN = 256
                budget_limit = max_prompt - SAFETY_MARGIN
                truncated_session = False
                while True:
                    prompt = WRITER_OPS_TEMPLATE.format(
                        budget=budget,
                        bank_tokens=bank_tokens,
                        bank_entries=len(states[sid]),
                        shown_entries=len(working),
                        memory=render_memory(working),
                        sessions=session_text,
                    )
                    messages = [
                        {"role": "system", "content": WRITER_OPS_SYSTEM},
                        {"role": "user", "content": prompt},
                    ]
                    rendered = self.tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                    n_tokens = len(self.tokenizer.encode(rendered, add_special_tokens=False))
                    if n_tokens <= budget_limit:
                        break
                    if working:
                        working = working[:-1]
                        continue
                    if truncated_session:
                        # Already truncated the raw session text once and it
                        # still doesn't fit; accept the oversized prompt
                        # rather than loop forever -- RLHFDataset's own
                        # truncation=left is the last line of defense.
                        logger.warning(
                            f"prefix refresh: session for stream={sid} session={t} "
                            f"still exceeds max_prompt_length={max_prompt} after "
                            "truncation; leaving it for downstream left-truncation"
                        )
                        break
                    overhead = n_tokens - len(
                        self.tokenizer.encode(session_text, add_special_tokens=False)
                    )
                    keep = max(64, budget_limit - overhead)
                    session_ids = self.tokenizer.encode(session_text, add_special_tokens=False)
                    session_text = self.tokenizer.decode(session_ids[-keep:])
                    truncated_session = True
                    logger.warning(
                        f"prefix refresh: session text for stream={sid} session={t} "
                        f"exceeds max_prompt_length={max_prompt} even with no "
                        "retrieved memory; left-truncated it instead of crashing training"
                    )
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
            responses = self.tokenizer.batch_decode(
                generated.batch["responses"], skip_special_tokens=True
            )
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
                )
                snapshots[sid][t] = [dict(entry) for entry in states[sid]]
                for k, v in stats.items():
                    totals[f"{sid}::{k}"] += v
                refresh_records.append({
                    "step": self.global_steps,
                    "stream_id": sid,
                    "session_index": t,
                    "session_id": session.get("session_id"),
                    "response": responses[idx],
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
            )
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

    def _commit_memories_stage2(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Stage 2: seed the episode store with cached M_k, apply the writer's
        ADD/UPDATE/DELETE ops through the server (budget enforced per op), commit."""
        from quarl.memsp.stage2_prompts import attach_provenance, parse_ops

        responses = self.tokenizer.batch_decode(writer_batch.batch["responses"], skip_special_tokens=True)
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
            # Only ids exposed in the pre-write bank are addressable. Otherwise
            # an invented id can mutate/delete an ADD allocated earlier in this
            # same response when operations are sent sequentially.
            addressable_ids = {
                str(entry.get("id")) for entry in mk if entry.get("id") is not None
            }
            overflow, applied = False, 0
            op_failures = Counter()
            for op in ops:
                if op.get("op") in ("update", "delete") and op.get("id") not in addressable_ids:
                    op_failures["unknown_id"] += 1
                    continue
                out = self._mem("write", {"episode_id": eid, "entries": [op]})
                if out.get("ok"):
                    applied += 1
                else:
                    error = str(out.get("error", ""))
                    if "budget" in error:
                        overflow = True
                        op_failures["budget"] += 1
                    elif "unknown id" in error:
                        op_failures["unknown_id"] += 1
                    else:
                        op_failures["other"] += 1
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
                "partial_parse": partial_parse,
                "invalid_ops": invalid_ops,
                "parse_error": parse_diagnostics.get("error"),
                "contract_valid": bool(parse_diagnostics.get("contract_valid", False)),
                "op_failures": dict(op_failures),
                "memory_text": "\n".join(f"- {solver_view(e)}" for e in mem_entries),
            })
        return records

    def _commit_memories(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Parse writer responses, write entry-by-entry (prefix kept on overflow), commit.

        Returns one record per writer trajectory:
          {episode_id, window_id, entries, n_tokens, overflow, memory_text}
        """
        if self.stage in (2, 4):
            return self._commit_memories_stage2(writer_batch)
        responses = self.tokenizer.batch_decode(writer_batch.batch["responses"], skip_special_tokens=True)
        window_ids = [ei["window_id"] for ei in writer_batch.non_tensor_batch["extra_info"]]

        records = []
        for i, (resp, wid) in enumerate(zip(responses, window_ids)):
            eid = f"{self.run_namespace}::{wid}::r{i}::s{self.global_steps}"
            self._mem("reset", {"episode_id": eid})
            entries = parse_memory_entries(resp)
            overflow = False
            for e in entries:
                out = self._mem("write", {"episode_id": eid, "entries": [e], "budget_tokens": self.memory_budget})
                if not out.get("ok"):
                    overflow = "budget" in str(out.get("error", ""))
                    break
            self._mem("commit", {"episode_id": eid})
            dump = self._mem("dump", {"episode_id": eid})
            mem_entries = dump.get("entries", [])
            records.append({
                "episode_id": eid,
                "window_id": wid,
                "entries": mem_entries,
                "n_tokens": dump.get("total_tokens", 0),
                "overflow": overflow,
                "memory_text": "\n".join(
                    f"- {d.get('fact', d.get('text', ''))}" for d in mem_entries
                ),
            })
        return records

    # ------------------------------------------------------------- judge hook

    def _judge_sufficiency(self, mem_records: List[dict], questions_per_mem: List[List[dict]]) -> List[List[int]]:
        """Judge whether the complete post-operation memory contains the answer.

        This is deliberately retrieval-independent: retrieval/query formulation is
        part of the solver's job and must not create false negative writer rewards.
        Current memory targets fit the frozen judge context; oversized production
        banks require a separate chunked evaluator rather than silent top-k gating.
        """
        tasks = []
        for i, (rec, qs) in enumerate(zip(mem_records, questions_per_mem)):
            for j, q in enumerate(qs):
                tasks.append((i, j, rec["memory_text"], q["q"], q["a"]))
        c = [[0] * len(qs) for qs in questions_per_mem]
        # Rationale is stored on self (keyed by the same (i,j) shape as c)
        # rather than threaded through every call site's return type, so the
        # dump step can log WHY a judge call failed, not just its 0/1 verdict
        # -- distinguishing real writer gaps from judge false negatives has
        # otherwise only been possible via manual exact-match cross-checks.
        rationale = [[""] * len(qs) for qs in questions_per_mem]

        def run(t):
            i, j, mem, q, a = t
            if not mem.strip():
                return i, j, 0, "empty memory"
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
                    return i, j, int(out["sufficient"]), detail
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
            for i, j, v, d in ex.map(run, tasks):
                c[i][j] = v
                rationale[i][j] = d
        self._last_judge_rationale = rationale
        return c

    # ------------------------------------------------------------- solver data

    SOLVER_SYSTEM = (
        "You are an accurate personal-memory assistant. Answer only from memory evidence, "
        "reason carefully about speaker identity and time, and never invent missing facts."
    )
    SOLVER_TEMPLATE = (
        "Your long-term memory about past conversations:\n{memory}\n\n"
        "Answer using ONLY this memory. Identify who each fact is about; do not confuse a "
        "mentioned person with the speaker. For mutable states, prefer the latest evidence "
        "that is valid for the date asked, while preserving older historical facts. Resolve "
        "relative time expressions by calculating from that entry's source timestamp and "
        "return an absolute date/month/year rather than 'yesterday' or 'last year'. If the "
        "memory is insufficient, do not guess. Reason briefly inside <think> and </think>, "
        "then give a concise final answer (normally at most 12 words) "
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
        "use evidence valid for the date asked. Resolve relative time by calculating from the "
        "retrieved entry's source timestamp and return an absolute date/month/year. Use ONLY "
        "retrieved memory evidence and do not guess when it is insufficient. Then reason briefly "
        "inside <think> and </think> and give a concise final answer (normally at most 12 words) "
        "inside <answer> and </answer>.\n\n"
        "Question: {question}"
    )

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
        self, mem_records: List[dict], questions_per_mem: List[List[dict]], c: List[List[int]]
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
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Dict[Tuple[int, int], List[float]]]:
        n_writers = len(mem_records)
        n_solver = len(solver_batch.batch)

        # Dense normalized token-F1 on the final <answer> span. Exact match was
        # too sparse for policy learning; F1 gives partial credit without an LLM
        # judge in the inner reward loop.
        responses = self.tokenizer.batch_decode(solver_batch.batch["responses"], skip_special_tokens=True)
        extra = solver_batch.non_tensor_batch["extra_info"]
        raw_solver_scores = np.zeros(n_solver, dtype=np.float32)
        for k in range(n_solver):
            prediction = extract_answer(responses[k])
            base_score = best_token_f1(prediction, [extra[k]["answer"]]) if prediction is not None else 0.0
            # Date formatting variants (ISO vs "20 July 2022") should not create
            # false negative credit when they denote the same calendar day.
            if base_score == 0 and extra[k].get("qtype") == "temporal":
                from dateutil import parser as date_parser
                try:
                    pred_date = date_parser.parse(prediction, fuzzy=True).date()
                    gold_date = date_parser.parse(str(extra[k]["answer"]), fuzzy=True).date()
                    base_score = float(pred_date == gold_date)
                except (ValueError, TypeError, OverflowError):
                    pass
            # In search mode the solver has no memory in-context: no completed
            # tool call means its answer is unsupported, so it must score 0.
            # In-context rows legitimately answer without searching, so the
            # rule must not apply there.
            if int(extra[k].get("search_mode", 1)) and not extract_search_queries(responses[k]):
                base_score = 0.0
            raw_solver_scores[k] = base_score

        # aggregate per (writer i, question j): mean over rollout_n branches
        acc = {}  # (i, j) -> [scores]
        for k in range(n_solver):
            key = (int(extra[k]["writer_idx"]), int(extra[k]["q_idx"]))
            acc.setdefault(key, []).append(raw_solver_scores[k])

        writer_vals = torch.zeros(n_writers, dtype=torch.float32)
        for i in range(n_writers):
            kinds = questions_per_mem[i] if questions_per_mem else [{} for _ in c[i]]
            # Direct signal: how well the solver actually answers from this
            # memory, averaged unweighted over its own questions -- every
            # question kind counts equally. No judge gating and no separate
            # format/overflow/op-failure penalty terms: a malformed, empty, or
            # overflowed memory already collapses this average toward 0 on its
            # own (the solver simply can't answer from nothing), and a constant
            # penalty applied uniformly across an entire GRPO group is invisible
            # to its advantage anyway (reward - group_mean cancels any constant),
            # so those terms never did anything a genuine content failure
            # didn't already do -- they only helped in the (also currently
            # rare) case of a partially-good, partially-malformed group.
            mean_f1 = float(np.mean(
                [np.mean(acc.get((i, j), [0.0])) for j in range(len(kinds))]
            )) if len(kinds) else 0.0
            size_pen = self.mu * mem_records[i]["n_tokens"] / max(1, mem_records[i].get("budget", self.memory_budget))
            if mem_records[i].get("contract_valid", True):
                writer_vals[i] = mean_f1 - size_pen
            else:
                # Override rather than add: no solver credit inherited from an
                # unchanged cached memory may offset a malformed current write.
                writer_vals[i] = self.writer_invalid_penalty

        # Direct F1, no judge-gating here: only judge-passing branches are ever
        # selected for the actual solver update (`passing` filter in fit()),
        # so multiplying by the judge verdict here was a no-op for every
        # branch that reaches training (c=1) and irrelevant for every branch
        # that doesn't (excluded before its reward value is ever used).
        solver_vals = torch.tensor(raw_solver_scores)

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
            "memsp/solver_answer_contract_valid_rate": float(np.mean([
                extract_answer(response) is not None for response in responses
            ])) if responses else 0.0,
            "memsp/solver_search_count_mean": float(np.mean([
                len(extract_search_queries(response)) for response in responses
            ])) if responses else 0.0,
            "memsp/solver_no_search_result_rate": float(np.mean([
                '"result": "no results"' in response or "<information>no results</information>" in response
                for response in responses
            ])) if responses else 0.0,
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
        if self.stage in (2, 4) and questions_per_mem is not None:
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
                "invalid_json", "unclosed_memory_ops", "too_many_operations",
                "invalid_provenance",
            ):
                metrics[f"memsp/writer_reject_{error}_rate"] = sum(
                    count for name, count in parse_errors.items()
                    if name == error or (error == "invalid_provenance" and name.startswith("invalid_provenance:"))
                ) / max(1, len(mem_records))
            metrics["memsp/writer_invalid_ops_mean"] = float(np.mean([
                r.get("invalid_ops", 0) for r in mem_records
            ]))
            for reason in ("budget", "unknown_id", "other"):
                metrics[f"memsp/ops_failed_{reason}"] = sum(
                    r.get("op_failures", {}).get(reason, 0) for r in mem_records
                )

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
                record = {
                    "step": self.global_steps,
                    "run": self.run_namespace,
                    "episode_id": mem_records[i]["episode_id"],
                    "writer_idx": i,
                    "writer_response": writer_text[i],
                    "memory": mem_records[i]["memory_text"],
                    "memory_tokens": mem_records[i]["n_tokens"],
                    "operations_emitted": mem_records[i].get("n_ops"),
                    "writer_contract_valid": mem_records[i].get("contract_valid", False),
                    "writer_parse_error": mem_records[i].get("parse_error"),
                    "writer_invalid_ops": mem_records[i].get("invalid_ops", 0),
                    "operation_failures": mem_records[i].get("op_failures", {}),
                    "question": ex["question"],
                    "gold": ex["answer"],
                    "qtype": ex.get("qtype", ""),
                    "kind": questions_per_mem[i][j].get("kind", ""),
                    "distance": questions_per_mem[i][j].get("distance", 0),
                    "judge_pass": int(c[i][j]),
                    "judge_rationale": ex.get("judge_rationale", ""),
                    "search_queries": extract_search_queries(response),
                    "solver_response": response,
                    "solver_answer_contract_valid": prediction is not None,
                    "prediction": prediction,
                    "solver_reward": float(
                        solver_batch.batch["token_level_scores"][k].sum().item()
                    ),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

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

                # keep only dialogs that have gated questions
                if self.stage in (2, 4):
                    keep = [
                        i for i, ei in enumerate(batch.non_tensor_batch["extra_info"])
                        if json.loads(ei["questions"])
                    ]
                else:
                    keep = [
                        i for i, ei in enumerate(batch.non_tensor_batch["extra_info"])
                        if self.question_pool.get(ei["window_id"])
                    ]
                # worker dispatch splits batches across DP ranks; writer batch size
                # (n_dialogs * writer_n) must divide the actor world size
                ws = self.actor_rollout_wg.world_size
                while keep and (len(keep) * self.writer_n) % ws != 0:
                    keep.pop()
                if not keep:
                    print("[MemSP] no usable dialogs in batch (pool/world-size); skipping")
                    continue
                if len(keep) < len(batch.batch):
                    batch = batch.select_idxs(keep)

                with marked_timer("memsp_step", timing_raw):
                    # ---- M7 proposer phase (stage 3): policy proposes, gates verify ----
                    # runs BEFORE the writer phase (reads batch extra_info only, so the
                    # writer pop below is safe); questions never reach the writer prompt
                    prop_gen, prop_cands, prop_tasks = None, None, None
                    if self.stage in (3, 4) and self.live_proposer_enabled:
                        with marked_timer("qproposer_generation", timing_raw):
                            prop_gen, prop_tasks = self._propose_questions(batch, timing_raw)
                        if self.live_proposer_train_updates:
                            # Only worth capturing if the proposer actually gets
                            # updated this run (frozen-proposer diagnostics still
                            # generate live questions but never train on them).
                            prop_gen = self._capture_role_log_prob(prop_gen, "qproposer")
                        with marked_timer("qproposer_gates", timing_raw):
                            prop_cands = self._gate_proposals(prop_gen, prop_tasks)

                    # ---- writer phase (proposer slot) ----
                    with marked_timer("writer_generation", timing_raw):
                        writer_batch = self._generate_writer_trajectories(batch, timing_raw)
                        writer_batch = self._capture_role_log_prob(writer_batch, "writer")

                    with marked_timer("memory_commit", timing_raw):
                        mem_records = self._commit_memories(writer_batch)

                    # exactly N questions per memory (cycle-pad short pools) so the
                    # solver batch stays rectangular and DP-divisible
                    questions_per_mem = []
                    if self.stage == 2 or (self.stage == 4 and not self.live_proposer_enabled):
                        writer_extras = writer_batch.non_tensor_batch["extra_info"]
                        q_sources = [json.loads(ei["questions"]) for ei in writer_extras]
                    elif self.stage == 4 and self.live_proposer_enabled:
                        # live cross-time questions (capped) + independent offline
                        # probes fill the rest — collusion insurance (see __init__)
                        writer_extras = writer_batch.non_tensor_batch["extra_info"]
                        n_dialogs = len(mem_records) // self.writer_n
                        live_per_dialog = []
                        for d in range(n_dialogs):
                            live = []
                            for kk in range(d * self.qprop_n, (d + 1) * self.qprop_n):
                                rec = prop_cands[kk]
                                if rec["valid"]:
                                    live.append({"q": rec["q"], "a": rec["a"], "qtype": rec["qtype"],
                                                 "kind": "live", "distance": prop_tasks[d]["distance"],
                                                 "_prop_k": kk})
                            live_per_dialog.append(live[: self.live_questions_max])
                        q_sources = []
                        for i, ei in enumerate(writer_extras):
                            eq = json.loads(ei["questions"])
                            # Reserve explicit independent anchor quotas.  Appending
                            # the whole pool and truncating used to leave only one
                            # retention question behind six live questions, which
                            # allowed a writer to delete most old facts cheaply.
                            new_q = [q for q in eq if q.get("kind") != "retention"]
                            ret_q = [q for q in eq if q.get("kind") == "retention"]
                            # Random subset, not a fixed prefix slice: the dataset
                            # now stores more offline candidates per row than are
                            # used per visit (build_stage2_dataset.py's
                            # --n-new-pool/--n-retention-pool) specifically so a
                            # dialog row revisited across epochs sees a different
                            # offline question mix each time rather than the
                            # identical --n-new/--n-retention questions every
                            # single epoch (confirmed real on datasets built
                            # before this fix -- the stored pool WAS exactly
                            # offline_new/retention_questions long, so this was a
                            # no-op there; it only helps on datasets rebuilt with
                            # the deeper pool).
                            fill = (
                                random.sample(new_q, min(len(new_q), self.offline_new_questions))
                                + random.sample(ret_q, min(len(ret_q), self.offline_retention_questions))
                            )
                            # Rare early windows have fewer retention probes. Fill
                            # remaining independent slots from unused offline probes,
                            # never from additional live questions.
                            anchor_target = self.questions_per_dialog - self.live_questions_max
                            used = {id(q) for q in fill}
                            fill += [q for q in eq if id(q) not in used][
                                : max(0, anchor_target - len(fill))
                            ]
                            q_sources.append(live_per_dialog[i // self.writer_n] + fill)
                    elif self.stage == 3 and self.live_proposer_enabled:
                        # live gated questions first (tagged with their proposer rollout
                        # index for credit assignment), pool questions as fallback fill
                        n_dialogs = len(mem_records) // self.writer_n
                        live_per_dialog = []
                        for d in range(n_dialogs):
                            live = []
                            for k in range(d * self.qprop_n, (d + 1) * self.qprop_n):
                                rec = prop_cands[k]
                                if rec["valid"]:
                                    live.append({"q": rec["q"], "a": rec["a"],
                                                 "qtype": rec["qtype"], "_prop_k": k})
                            live_per_dialog.append(live[: self.questions_per_dialog])
                        q_sources = [
                            live_per_dialog[i // self.writer_n] + self.question_pool[r["window_id"]]
                            for i, r in enumerate(mem_records)
                        ]
                    else:
                        q_sources = [self.question_pool[r["window_id"]] for r in mem_records]
                    for qs in q_sources:
                        reps = -(-self.questions_per_dialog // len(qs))
                        questions_per_mem.append((qs * reps)[: self.questions_per_dialog])

                    # Log requested vs realized live/new/retention mix. Cycle-padding
                    # a short pool up to questions_per_dialog (above) silently
                    # repeats whatever few valid questions exist rather than filling
                    # the intended live/new/retention split, so "requested" (the
                    # config targets) and "realized" (what's actually in
                    # questions_per_mem after padding) can diverge substantially --
                    # this makes that divergence visible instead of assumed.
                    question_mix_metrics = {}
                    if self.stage == 4 and self.live_proposer_enabled:
                        all_q = [q for qs in questions_per_mem for q in qs]
                        n_total = max(1, len(all_q))
                        denom = max(1, self.questions_per_dialog)
                        question_mix_metrics = {
                            "memsp/questions_requested_live_frac": self.live_questions_max / denom,
                            "memsp/questions_requested_new_frac": self.offline_new_questions / denom,
                            "memsp/questions_requested_retention_frac": self.offline_retention_questions / denom,
                            "memsp/questions_realized_live_frac": sum(
                                1 for q in all_q if q.get("kind") == "live"
                            ) / n_total,
                            "memsp/questions_realized_new_frac": sum(
                                1 for q in all_q if q.get("kind") == "new"
                            ) / n_total,
                            "memsp/questions_realized_retention_frac": sum(
                                1 for q in all_q if q.get("kind") == "retention"
                            ) / n_total,
                        }

                    with marked_timer("judge_hook", timing_raw):
                        c = self._judge_sufficiency(mem_records, questions_per_mem)

                    # ---- solver phase ----
                    with marked_timer("solver_assembly", timing_raw):
                        solver_batch, _rows = self._assemble_solver_branches(mem_records, questions_per_mem, c)
                    if solver_batch is None:
                        print("[MemSP] empty solver batch; skipping step")
                        continue

                    with marked_timer("solver_generation", timing_raw):
                        solver_gen = self._generate_solver_trajectories(solver_batch, timing_raw)
                        solver_gen = self._capture_role_log_prob(solver_gen, "solver")

                    # ---- rewards ----
                    with marked_timer("reward_calculation", timing_raw):
                        writer_rewards, solver_rewards, memsp_metrics, acc = self._compute_memsp_rewards(
                            writer_batch, solver_gen, mem_records, c, questions_per_mem
                        )
                        memsp_metrics.update(question_mix_metrics)
                        if (self.stage in (3, 4) and self.live_proposer_enabled
                                and self.live_proposer_train_updates):
                            prop_rewards, qprop_metrics = self._compute_qproposer_rewards(
                                prop_gen, prop_cands, questions_per_mem, c, acc
                            )
                            prop_gen.batch["token_level_scores"] = prop_rewards
                            memsp_metrics.update(qprop_metrics)
                            memsp_metrics["qprop/live_slot_frac"] = float(np.mean([
                                "_prop_k" in q for qs in questions_per_mem for q in qs
                            ]))
                    writer_batch.batch["token_level_scores"] = writer_rewards
                    solver_gen.batch["token_level_scores"] = solver_rewards
                    metrics.update(memsp_metrics)

                    self._dump_memsp_step(
                        writer_batch, solver_gen, mem_records, questions_per_mem, c
                    )

                    # ---- updates: solver only on judge-passing branches ----
                    extra = solver_gen.non_tensor_batch["extra_info"]
                    passing = [k for k in range(len(solver_gen.batch)) if extra[k]["judge_pass"] == 1]
                    # trim to a multiple of world size for DP dispatch; a trimmed
                    # GRPO group degrades to zero advantage, which is harmless
                    while passing and len(passing) % ws != 0:
                        passing.pop()

                    with marked_timer("model_updates", timing_raw):
                        writer_metrics = self._update_on_trajectories(writer_batch, "writer", timing_raw)
                        metrics.update({f"writer/{k}": v for k, v in writer_metrics.items()})

                        if passing:
                            solver_update = solver_gen.select_idxs(passing)
                            solver_metrics = self._update_on_trajectories(solver_update, "solver", timing_raw)
                            metrics.update({f"solver/{k}": v for k, v in solver_metrics.items()})
                            metrics["memsp/solver_branches_trained"] = len(passing)
                        else:
                            metrics["memsp/solver_branches_trained"] = 0

                        # stages 3/4: third role update — the question proposer
                        if self.stage in (3, 4) and self.live_proposer_enabled:
                            trainable_prop = [
                                k for k, rec in enumerate(prop_cands)
                                if rec.get("proposer_trainable", False)
                            ]
                            while trainable_prop and len(trainable_prop) % ws != 0:
                                trainable_prop.pop()
                            if trainable_prop:
                                qprop_batch = prop_gen.select_idxs(trainable_prop)
                                qprop_update = self._update_on_trajectories(
                                    qprop_batch, "qproposer", timing_raw
                                )
                                metrics.update({f"qproposer/{k}": v for k, v in qprop_update.items()})
                            metrics["qprop/branches_trained"] = len(trainable_prop)
                        elif self.stage in (3, 4) and self.live_proposer_enabled:
                            # Control arm: use the same live-question curriculum
                            # and compute proposer diagnostics, but apply no
                            # proposer gradients to the shared policy.
                            metrics["qprop/branches_trained"] = 0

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
                    for r in mem_records:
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
                    for f in plot_curves(self._curves_path, self._plots_dir):
                        print(f"[MemSP] plot -> {f}")
                except Exception as e:
                    logger.warning(f"curve plotting failed (training unaffected): {e}")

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
                        score = (
                            best_token_f1(prediction, [extra["answer"]])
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
                        if int(extra.get("search_mode", 1)) and not extract_search_queries(response):
                            score = 0.0
                        local_idx = int(extra["q_idx"])
                        per_question.setdefault(local_idx, []).append(float(score))
                        per_contract.setdefault(local_idx, []).append(
                            float(prediction is not None)
                        )
                        search_counts.append(float(len(extract_search_queries(response))))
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
            result[f"val/f1_retention_{bucket}"] = float(np.mean(scores))
            result[f"val/n_retention_{bucket}"] = float(len(scores))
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
            logger.warning(
                f"{role}: {n_empty} degenerate zero-length response(s) this step "
                f"(immediate EOS) -- forcing 1 valid token to avoid an empty-tensor "
                f"crash in compute_log_prob"
            )
            resp_len = resp_mask.size(1)
            resp_mask[empty_rows, 0] = 1
            gen_batch.batch["response_mask"] = resp_mask
            full_mask = gen_batch.batch["attention_mask"]
            full_mask[empty_rows, -resp_len] = 1
            gen_batch.batch["attention_mask"] = full_mask
            if "position_ids" in gen_batch.batch.keys():
                gen_batch.batch["position_ids"] = torch.clip(
                    torch.cumsum(full_mask, dim=-1) - 1, min=0
                ).to(gen_batch.batch["position_ids"].dtype)
        try:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(gen_batch)
        except Exception as e:
            if "numel() == 0" not in str(e) and "cu_seq_lens" not in str(e):
                raise
            logger.warning(
                f"{role}: compute_log_prob hit the empty-packed-sequence error "
                f"despite the response_mask/position_ids guard -- leaving "
                f"old_log_probs uncaptured; this role's update falls back to "
                f"lazy (potentially cross-role-contaminated) capture this step: {e}"
            )
            return gen_batch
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

    def _propose_questions(self, batch: DataProto, timing_raw: Dict) -> Tuple[DataProto, List[dict]]:
        """One span-conditioned proposer prompt per dialog/episode, qprop_n rollouts each.

        Stage 3: spans from the fresh window. Stage 4: cross-time spans from raw
        prefix + new sessions, with M_k shown as context (evidence stays raw).
        Reads extra_info only (must run BEFORE the writer phase pops the batch).
        Returns (proposer trajectories, per-dialog task list); each task carries the
        parsed `sessions` scope the gates verify against.
        """
        from quarl.memsp.live_proposer import (
            build_proposer_row, cross_time_span_candidates, sample_proposer_task,
            sample_stage4_task,
        )
        from quarl.memsp.stage2_prompts import retrieve_entries, render_sessions

        rows, tasks = [], []
        for ei in batch.non_tensor_batch["extra_info"]:
            wid = ei["window_id"]
            rng = random.Random(hash((wid, self.global_steps)) & 0x7FFFFFFF)
            if self.stage == 4:
                stream_id = ei["stream_id"]
                k, j = int(ei["k"]), int(ei["j"])
                sessions = self.stream_sessions[stream_id]
                prefix, new = sessions[:k], sessions[k : k + j]
                mk = json.loads(ei["mk_entries"])
                qtype, spans, distance = sample_stage4_task(
                    prefix, new, self.stage4_quota, rng, memory_entries=mk
                )
                bridge_plan = None
                if qtype == "cross_time":
                    # Lexical overlap proposes eligibility; the frozen planner
                    # verifies semantics. Try several distinct pairs rather
                    # than forcing or discarding a window from one bad pair.
                    for candidate_spans, src in cross_time_span_candidates(
                        prefix, new, mk, rng, limit=6
                    ):
                        candidate_plan = self.factory.plan_cross_time_bridge(candidate_spans)
                        if candidate_plan is not None:
                            spans, bridge_plan = candidate_spans, candidate_plan
                            distance = (k + len(new) - 1) - src
                            break
                    if bridge_plan is None:
                        qtype, spans, distance = sample_stage4_task(
                            prefix, new, {"retention": 1.0}, rng, memory_entries=mk
                        )
                query = "\n".join(str(span.get("text", "")) for span in spans)
                if not query:
                    query = render_sessions(new)
                working = retrieve_entries(mk, query, self.proposer_retrieval_topk)
                from quarl.memsp.stage2_prompts import render_memory
                memory_text = render_memory(working)
                rows.append(build_proposer_row(wid, stream_id, qtype, spans, index=len(rows),
                                               memory_text=memory_text, bridge_plan=bridge_plan))
                tasks.append({"window_id": wid, "stream_id": stream_id, "qtype": qtype,
                              "spans": spans, "distance": distance, "sessions": prefix + new,
                              "seed": rng.randrange(1 << 30)})
            else:
                meta = self.window_meta[wid]
                raw = meta["sessions"]
                sessions = json.loads(raw) if isinstance(raw, str) else raw
                qtype, spans = sample_proposer_task(meta, self.qtype_quota, rng)
                rows.append(build_proposer_row(wid, meta["stream_id"], qtype, spans, index=len(rows)))
                tasks.append({"window_id": wid, "stream_id": meta["stream_id"], "qtype": qtype,
                              "spans": spans, "distance": 0, "sessions": sessions,
                              "seed": rng.randrange(1 << 30)})

        prop_batch = self._prepare_solving_batch_from_data(rows)
        prop_gen = self._generate_role_trajectories(
            prop_batch, timing_raw, phase="qproposer", n=self.qprop_n,
            temperature=self.qprop_temperature,
        )
        return prop_gen, tasks

    def _gate_proposals(self, prop_gen: DataProto, tasks: List[dict]) -> List[dict]:
        """Parse + gate every proposer rollout. Gates A-C run threaded against the
        frozen judge endpoint; gate D (shared dedup buffer) runs serially after.

        Returns one candidate record per rollout, aligned with prop_gen rows.
        """
        from quarl.memsp.live_proposer import gate_candidate, parse_candidate

        responses = self.tokenizer.batch_decode(prop_gen.batch["responses"], skip_special_tokens=True)
        n = len(responses)
        cands: List[Optional[dict]] = [None] * n

        def run(k):
            t = tasks[k // self.qprop_n]
            q, a = parse_candidate(responses[k], qtype=t["qtype"])
            if not q:
                return k, {"valid": False, "q": None, "a": None, "qtype": t["qtype"],
                           "reject_stage": "parse", "relabeled": False}
            sessions = t["sessions"]
            rng = random.Random((t["seed"] + k) & 0x7FFFFFFF)
            try:
                rec = gate_candidate(self.factory, sessions, t["stream_id"], q, a,
                                     t["spans"], t["qtype"], rng, skip_dedup=True)
            except Exception as e:
                logger.warning(f"gate failure ({e}); rejecting candidate")
                rec = {"valid": False, "q": q, "a": a, "qtype": t["qtype"],
                       "reject_stage": "gate_error", "relabeled": False}
            return k, rec

        with ThreadPoolExecutor(max_workers=self.judge_workers) as ex:
            for k, rec in ex.map(run, range(n)):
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
                sid = tasks[k // self.qprop_n]["stream_id"]
                toks = set(re.findall(r"\w+", rec["q"].lower()))
                duplicate = any(
                    len(toks & prev) / max(1, len(toks | prev))
                    >= self.factory.dedup_threshold
                    for prev in historical.get(sid, [])
                )
                if duplicate:
                    rec["valid"] = False
                    rec["reject_stage"] = "gate_D"
                else:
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
        """
        n = len(cands)
        # gather solver scores per live candidate (judge-passing branches only)
        per_cand: Dict[int, List[float]] = {}
        for i, qs in enumerate(questions_per_mem):
            for j, q in enumerate(qs):
                k = q.get("_prop_k")
                if k is None or c[i][j] != 1:
                    continue
                per_cand.setdefault(k, []).extend(acc.get((i, j), []))

        vals = torch.zeros(n, dtype=torch.float32)
        s_used, scored_vals, unused_valid = [], [], []
        for k, rec in enumerate(cands):
            if not rec["valid"]:
                # One flat penalty for any invalid reason (parse failure or any
                # gate) -- no per-gate severity ranking to hand-pick.
                vals[k] = self.qprop_invalid_penalty
                rec["proposer_trainable"] = True
                continue
            scores = per_cand.get(k, [])
            if not scores:
                # There is no observable proposer-difficulty target here. If the
                # candidate had a slot, this is a writer failure; otherwise it was
                # unevaluated. Exclude both from the proposer optimizer so neither
                # -1 nor a baseline-relative 0 leaks another role's outcome.
                unused_valid.append(k)
                rec["proposer_trainable"] = False
                continue
            s = float(np.mean(scores))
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
        # valid candidates that never reached a solver slot did nothing wrong —
        # park them at the mean of scored candidates (≈ zero advantage) rather
        # than at 0, which would punish them below the REINFORCE++ baseline.
        # This neutral value is logging-only: these trajectories are excluded from
        # the proposer update, avoiding both cross-role blame and reward hacking.
        slotted = {q.get("_prop_k") for qs in questions_per_mem for q in qs}
        fill = float(np.mean(scored_vals)) if scored_vals else 0.0
        for k in unused_valid:
            vals[k] = fill

        rejects = Counter(rec["reject_stage"] for rec in cands if not rec["valid"])
        metrics = {
            "qprop/valid_rate": float(np.mean([rec["valid"] for rec in cands])),
            "qprop/reward_mean": float(vals.mean()),
            "qprop/memory_unsupported": sum(k in slotted for k in unused_valid),
            "qprop/valid_unslotted": sum(k not in slotted for k in unused_valid),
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
            "qprop/multihop_downgraded": sum(1 for rec in cands if rec.get("mh_downgraded")),
            "qprop/success_rate_mean": float(np.mean(s_used)) if s_used else 0.0,
            "qprop/success_rate_std": float(np.std(s_used)) if s_used else 0.0,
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
        for qtype in sorted({rec.get("qtype", "unknown") for rec in cands}):
            subset = [rec for rec in cands if rec.get("qtype", "unknown") == qtype]
            metrics[f"qprop/valid_rate_{qtype}"] = float(np.mean([
                rec["valid"] for rec in subset
            ]))
        return self._place_last_token(vals, prop_gen), metrics
