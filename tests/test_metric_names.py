"""Dashboard metric hierarchy (quarl/memsp/metric_names.py)."""

import json

import pytest

from quarl.memsp.metric_names import (
    HEADLINE,
    dashboard_metrics,
    dashboard_name,
    log_metrics,
)

HEADLINE_SECTIONS = {
    "val", "val_ref_budget", "test", "writer", "solver", "proposer", "critic", "train",
}


@pytest.mark.parametrize("key, shown", [
    ("val/question_micro_f1", "val/f1"),
    ("val/f1_temporal", "val/f1_temporal"),
    ("val/span_oracle_bank_f1", "val/writer_oracle_bank_f1"),
    ("val/ref_budget/question_micro_f1", "val_ref_budget/f1"),
    ("test/question_micro_f1", "test/f1"),
    ("memsp/exam_all/writer_reward_mean", "writer/reward"),
    ("memsp/exam_all/writer_op_share_delete", "writer/op_share_delete"),
    ("memsp/exam_all/ops_failed_budget", "writer/ops_not_applied_for_budget"),
    ("memsp/exam_all/writer_feedback/share", "writer/store_answered_share"),
    ("memsp/writer_only/exam_gold_recall", "writer/train_gold_in_memory"),
    ("memsp/exam_all/solver_answer_reward_all", "solver/answer_reward"),
    ("memsp/exam_all/solver_answer_reward_temporal", "solver/answer_reward_temporal"),
    ("memsp/exam_all/qprop/valid_rate_multi_hop", "proposer/valid_rate_multi_hop"),
    ("qproposer/qproposer_actor_actor/post_update_kl_k1", "proposer/update_kl"),
    ("writer/writer_nonzero_advantage_frac", "writer/nonzero_advantage_frac"),
    ("writer/critic/explained_variance", "critic/explained_variance"),
    ("memsp/episodes_realized", "train/episodes"),
])
def test_headline_series_sit_in_their_category(key, shown):
    assert dashboard_name(key) == shown


@pytest.mark.parametrize("key, shown", [
    # validation diagnostics leave val/
    ("val/f1_conv_26", "val_diag/f1_conv_26"),
    ("val/span_oracle_retrieved_f1", "val_diag/span_oracle_retrieved_f1"),
    ("val/ref_budget/f1_conv_26", "val_ref_budget_diag/f1_conv_26"),
    # the terminal view repeats exam_all: all of it is diagnostic
    ("memsp/exam_terminal/writer_reward_mean", "exam_terminal_diag/writer_reward_mean"),
    ("memsp/exam_terminal/qprop/valid_rate", "exam_terminal_diag/qprop/valid_rate"),
    # exam_all diagnostics go to their role
    ("memsp/exam_all/solver_wasted_search_call_rate", "solver_diag/solver_wasted_search_call_rate"),
    ("memsp/exam_all/ops_failed_unknown_id", "writer_diag/ops_failed_unknown_id"),
    ("memsp/exam_all/writer_transaction_rejected_rate", "writer_diag/writer_transaction_rejected_rate"),
    ("memsp/exam_all/qprop/funnel/accepted_quota_met", "proposer_diag/funnel/accepted_quota_met"),
    ("memsp/exam_all/memory_funnel/question_support_rate", "memory_diag/funnel/question_support_rate"),
    ("memsp/exam_all/exam_count", "train_diag/exam/exam_count"),
    ("memsp/question_data/exam_count", "proposer_diag/question_data/exam_count"),
    ("memsp/writer_credit/reward_std", "writer_diag/credit/reward_std"),
    ("memsp/exam_age_temporal/d0_answer", "exam_age_diag/exam_age_temporal/d0_answer"),
    ("memsp/prefix_cache_age", "prefix_diag/prefix_cache_age"),
    ("memsp/role_update_position_writer", "train_diag/role_update_position_writer"),
    ("writer/critic/vf_clipfrac", "critic_diag/vf_clipfrac"),
    ("solver/solver_actor_actor/ppo_kl_first", "solver_diag/update/ppo_kl_first"),
    ("qproposer/qproposer_reward_mean", "proposer_diag/reward_mean"),
    ("writer/global_seqlen/max", "writer_diag/seqlen/max"),
    ("writer/writer_actor_perf/max_memory_reserved_gb", "perf/writer/max_memory_reserved_gb"),
])
def test_diagnostics_leave_the_category_section(key, shown):
    assert dashboard_name(key) == shown


def test_unknown_keys_are_unchanged():
    for key in ("timing_s/memsp_step", "training/global_step", "perf/throughput", "step"):
        assert dashboard_name(key) == key


def test_headline_sections_hold_only_declared_series():
    assert {shown.split("/")[0] for shown in HEADLINE.values()} <= HEADLINE_SECTIONS
    assert len(set(HEADLINE.values())) == len(HEADLINE)
    # nothing reaches a headline section through a prefix rule
    for key in ("val/anything_new", "memsp/exam_all/writer_new", "memsp/new_metric",
                "writer/new_metric", "writer/critic/new_metric"):
        assert dashboard_name(key).split("/")[0] not in HEADLINE_SECTIONS


def test_a_name_collision_keeps_the_canonical_key():
    metrics = {"train/episodes": 1.0, "memsp/episodes_realized": 8.0}
    assert dashboard_metrics(metrics) == {"train/episodes": 1.0, "memsp/episodes_realized": 8.0}


class _Backend:
    def __init__(self):
        self.calls = []

    def log(self, data, step):
        self.calls.append((dict(data), step))


class _Tracker:
    def __init__(self, backends):
        self.logger = {name: _Backend() for name in backends}

    def log(self, data, step, backend=None):
        for name, instance in self.logger.items():
            if backend is None or name in backend:
                instance.log(data=data, step=step)


def test_dashboards_get_the_hierarchy_and_the_console_keeps_canonical_keys(tmp_path):
    tracker = _Tracker(["console", "wandb"])
    data = {"val/question_micro_f1": 0.4, "val/f1_conv_26": 0.3, "timing_s/memsp_step": 9.0}
    map_path = tmp_path / "dashboard_metric_names.json"
    log_metrics(tracker, data, 5, map_path=str(map_path))
    assert tracker.logger["wandb"].calls == [(
        {"val/f1": 0.4, "val_diag/f1_conv_26": 0.3, "timing_s/memsp_step": 9.0}, 5,
    )]
    assert tracker.logger["console"].calls == [(data, 5)]
    assert json.loads(map_path.read_text()) == {
        "timing_s/memsp_step": "timing_s/memsp_step",
        "val/f1": "val/question_micro_f1",
        "val_diag/f1_conv_26": "val/f1_conv_26",
    }


def test_dashboard_names_can_be_switched_off():
    tracker = _Tracker(["console", "wandb"])
    data = {"val/question_micro_f1": 0.4}
    log_metrics(tracker, data, 1, dashboard_names=False)
    assert tracker.logger["wandb"].calls == [(data, 1)]
    assert tracker.logger["console"].calls == [(data, 1)]


def test_console_only_runs_log_once():
    tracker = _Tracker(["console"])
    log_metrics(tracker, {"val/question_micro_f1": 0.4}, 1)
    assert tracker.logger["console"].calls == [({"val/question_micro_f1": 0.4}, 1)]
