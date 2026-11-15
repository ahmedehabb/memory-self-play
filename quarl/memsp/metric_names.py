"""Dashboard names for the trainer's metrics (2026-10-12).

The trainer logs ~1,650 series per run. Nearly all of them sat under ``memsp/``
(1,246, of which ``exam_all`` and ``exam_terminal`` are two copies of the same
419) and ``val/`` (164, half of them the ``ref_budget`` copy), so a role's few
headline curves were buried under its diagnostics: searching "f1" returned 93
series.

This module maps every canonical key to a dashboard key with one rule: a
category's own section (``val/``, ``writer/``, ``solver/``, ``proposer/``,
``critic/``, ``train/``) holds only its headline series, and everything else
goes to a separate ``<category>_diag/`` section (or its own diagnostic section,
e.g. ``exam_terminal_diag/``, ``prefix_diag/``).

Only the dashboard backends (W&B, TensorBoard, ...) get these names. The
console log and ``curves.csv`` keep the canonical keys, which the audit, plot
and monitoring scripts read; ``dashboard_metric_names.json`` in the run
directory maps one to the other.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Mapping, Optional

QTYPES = ("single_hop", "multi_hop", "temporal", "open_domain")
# canonical role prefix -> dashboard category
ROLES = {"writer": "writer", "solver": "solver", "qproposer": "proposer"}
EXAM = "memsp/exam_all/"

# Headline validation series (canonical leaf -> dashboard leaf), shared by
# val/, val/ref_budget/ and test/.
_EVAL_HEADLINE = {
    "question_micro_f1": "f1",
    "conversation_macro_f1": "f1_conversation_macro",
    # writer-only: do not involve the solver
    "span_oracle_bank_f1": "writer_oracle_bank_f1",
    "gold_token_recall_bank": "writer_gold_in_memory",
    "mem_budget_frac": "memory_fill",
    "mem_entries_mean": "memory_entries",
    **{f"f1_{qtype}": f"f1_{qtype}" for qtype in QTYPES},
}
_EVAL_SECTIONS = {"val/": "val", "val/ref_budget/": "val_ref_budget", "test/": "test"}


def _headline() -> Dict[str, str]:
    names: Dict[str, str] = {}
    for prefix, section in _EVAL_SECTIONS.items():
        for leaf, shown in _EVAL_HEADLINE.items():
            names[prefix + leaf] = f"{section}/{shown}"
    names.update({
        # ---- writer
        EXAM + "writer_reward_mean": "writer/reward",
        "memsp/writer_only/exam_gold_recall": "writer/train_gold_in_memory",
        "memsp/writer_only/exam_gold_span_f1": "writer/train_gold_span_f1",
        EXAM + "writer_op_share_add": "writer/op_share_add",
        EXAM + "writer_op_share_update": "writer/op_share_update",
        EXAM + "writer_op_share_delete": "writer/op_share_delete",
        EXAM + "writer_contract_valid_rate": "writer/contract_valid_rate",
        EXAM + "ops_failed_budget": "writer/ops_not_applied_for_budget",
        EXAM + "writer_feedback/share": "writer/store_answered_share",
        EXAM + "mem_budget_frac": "writer/memory_fill",
        EXAM + "mem_entries_mean": "writer/memory_entries",
        "memsp/coverage/unexamined_write_share": "writer/unexamined_write_share",
        "memsp/coverage/questions_per_written_session": "writer/questions_per_written_session",
        "memsp/writer_credit/branch_sign_majority": "writer/credit_branch_sign_share",
        # ---- solver
        EXAM + "solver_answer_reward_all": "solver/answer_reward",
        EXAM + "solver_f1_all": "solver/f1",
        EXAM + "solver_search_count_mean": "solver/search_count",
        EXAM + "solver_evidence_hit_rate": "solver/evidence_hit_rate",
        EXAM + "solver_answer_contract_valid_rate": "solver/answer_contract_valid_rate",
        "memsp/solver_branch_train_rate": "solver/trained_row_share",
        # ---- proposer
        EXAM + "qprop/valid_rate": "proposer/valid_rate",
        EXAM + "qprop/reward_mean": "proposer/reward",
        EXAM + "qprop/success_rate_mean": "proposer/solver_success_rate",
        EXAM + "question_count": "proposer/accepted_questions",
        EXAM + "proposer_candidate_count": "proposer/candidates",
        "memsp/qproposer_branch_train_rate": "proposer/trained_row_share",
        # ---- critic
        "writer/critic/explained_variance": "critic/explained_variance",
        "writer/critic/question_explained_variance": "critic/question_explained_variance",
        "writer/critic/vf_loss": "critic/value_loss",
        "writer/critic/critic_share": "critic/share_of_writer_credit",
        "writer/critic/check/all/after_rank_acc": "critic/after_write_rank_acc",
        "writer/critic/check/all/td_outcome_corr": "critic/td_outcome_corr",
        # ---- run
        "memsp/episodes_realized": "train/episodes",
        "memsp/unique_streams_per_step": "train/unique_conversations",
        "memsp/multisession_actions": "train/writes",
        "memsp/multisession_realized_horizon": "train/horizon",
        "memsp/terminal_questions": "train/exam_questions",
    })
    for qtype in QTYPES:
        names[EXAM + f"solver_answer_reward_{qtype}"] = f"solver/answer_reward_{qtype}"
        names[EXAM + f"qprop/valid_rate_{qtype}"] = f"proposer/valid_rate_{qtype}"
        names[EXAM + f"qprop/reward_mean_{qtype}"] = f"proposer/reward_{qtype}"
    # the role update itself (same four series for every role)
    for role, shown in ROLES.items():
        names[f"{role}/{role}_nonzero_advantage_frac"] = f"{shown}/nonzero_advantage_frac"
        names[f"{role}/{role}_actor_actor/post_update_kl_k1"] = f"{shown}/update_kl"
        names[f"{role}/{role}_actor_actor/grad_norm"] = f"{shown}/grad_norm"
        names[f"{role}/{role}/actor/entropy"] = f"{shown}/entropy"
    return names


HEADLINE: Dict[str, str] = _headline()

# Leaves of one exam view that belong to a role's diagnostics.
_EXAM_LEAF_SECTIONS = (
    (("solver_", "search_", "judge_"), "solver_diag"),
    (("writer_", "ops_", "mem_", "attr_", "max_entry_", "empty_memory_", "overflow_"), "writer_diag"),
    (("proposer_", "question_"), "proposer_diag"),
)

# Canonical prefix -> dashboard prefix, first match wins.
_PREFIX_RULES = (
    ("val/ref_budget/", "val_ref_budget_diag/"),
    ("val/", "val_diag/"),
    ("test/", "test_diag/"),
    # the terminal-exam view repeats every exam_all series
    ("memsp/exam_terminal/", "exam_terminal_diag/"),
    ("memsp/question_data/", "proposer_diag/question_data/"),
    ("memsp/writer_data/", "writer_diag/data/"),
    ("memsp/writer_credit/", "writer_diag/credit/"),
    ("memsp/writer_question_delta/", "writer_diag/question_delta/"),
    ("memsp/writer_only/", "writer_diag/writer_only/"),
    ("memsp/coverage/", "writer_diag/coverage/"),
    ("memsp/exam_age", "exam_age_diag/exam_age"),
    ("memsp/exam_horizon/", "exam_age_diag/exam_horizon/"),
    ("memsp/batching/", "train_diag/batching/"),
    ("memsp/judge_anchor/", "judge_diag/anchor/"),
    # 2026-11-02 (ledger 410-411): split self-judge votes -> ungradable answers/questions, gold length drift
    ("memsp/judge_split/", "judge_diag/split/"),
    ("memsp/prefix_", "prefix_diag/prefix_"),
    ("memsp/", "train_diag/"),
    ("qprop/", "proposer_diag/"),
    ("writer/critic/", "critic_diag/"),
    ("prompt/", "train_diag/prompt/"),
)


def _exam_name(leaf: str) -> str:
    if leaf.startswith("qprop/"):
        return "proposer_diag/" + leaf[len("qprop/"):]
    if leaf.startswith("memory_funnel/"):
        return "memory_diag/funnel/" + leaf[len("memory_funnel/"):]
    for stems, section in _EXAM_LEAF_SECTIONS:
        if leaf.startswith(stems):
            return f"{section}/{leaf}"
    return "train_diag/exam/" + leaf


def _role_name(role: str, shown: str, rest: str) -> str:
    for prefix, target in (
        (f"{role}_actor_actor/", f"{shown}_diag/update/"),
        (f"{role}_actor_perf/", f"perf/{shown}/"),
        ("global_seqlen/", f"{shown}_diag/seqlen/"),
        (f"{role}/", f"{shown}_diag/"),
        (f"{role}_", f"{shown}_diag/"),
    ):
        if rest.startswith(prefix):
            return target + rest[len(prefix):]
    return f"{shown}_diag/{rest}"


def dashboard_name(key: str) -> str:
    """Dashboard key of one canonical metric key (unknown keys are unchanged)."""
    key = str(key)
    if key in HEADLINE:
        return HEADLINE[key]
    if key.startswith(EXAM):
        return _exam_name(key[len(EXAM):])
    for prefix, target in _PREFIX_RULES:
        if key.startswith(prefix):
            return target + key[len(prefix):]
    role, _, rest = key.partition("/")
    if rest and role in ROLES:
        return _role_name(role, ROLES[role], rest)
    return key


def dashboard_metrics(metrics: Mapping[str, object]) -> Dict[str, object]:
    """``metrics`` under dashboard names.

    A key whose dashboard name would collide with another key's keeps its
    canonical name, so no series can overwrite another.
    """
    renamed: Dict[str, object] = {}
    owner: Dict[str, str] = {}
    for key, value in metrics.items():
        shown = dashboard_name(key)
        if shown in owner and owner[shown] != key:
            shown = str(key)
        owner[shown] = str(key)
        renamed[shown] = value
    return renamed


def log_metrics(
    tracker,
    data: Mapping[str, object],
    step: int,
    *,
    dashboard_names: bool = True,
    map_path: Optional[str] = None,
) -> None:
    """Log ``data``: dashboard names to the dashboards, canonical keys to the console.

    ``map_path`` (the run's ``dashboard_metric_names.json``) accumulates
    ``dashboard name -> canonical key`` for every series logged so far.
    """
    backends = list(getattr(tracker, "logger", None) or {})
    dashboards = [backend for backend in backends if backend != "console"]
    if not dashboard_names or not dashboards:
        tracker.log(data=data, step=step)
        return
    tracker.log(data=dashboard_metrics(data), step=step, backend=dashboards)
    if "console" in backends:
        tracker.log(data=data, step=step, backend=["console"])
    if map_path:
        try:
            known: Dict[str, str] = {}
            if os.path.exists(map_path):
                with open(map_path, encoding="utf-8") as handle:
                    known = json.load(handle)
            shown = {name: key for key, name in ((k, dashboard_name(k)) for k in data)}
            if not set(shown) <= set(known):
                known.update(shown)
                with open(map_path, "w", encoding="utf-8") as handle:
                    json.dump(dict(sorted(known.items())), handle, indent=1)
        except (OSError, ValueError):
            pass  # the name map is a convenience; never fail a training step for it
