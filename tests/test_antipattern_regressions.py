"""Regression tests for the 2026-08-03 root-cause audit.

Each test pins one defect documented in ANTIPATTERNS.md. These are contract
tests: they exist so a future refactor cannot silently reintroduce a failure
mode that already cost this project an entire experiment generation.
"""

import copy

import numpy as np
import pytest

from quarl.memsp.scoring import (
    answer_reward_score,
    best_exact_match,
    best_token_f1,
    best_token_f1_canonical,
    token_bleu,
    token_f1,
    token_f1_lenient,
    strict_text_equal,
)
from quarl.memsp.batching import resolve_role_optimizer_steps
from quarl.memsp.stage2_prompts import resolve_relative_dates_in_fact
from quarl.worker.fsdp_worker import maybe_pause_scheduler_step, role_update_minibatch_size


# --------------------------------------------------------------------------
# #1 optimizer-step starvation
# --------------------------------------------------------------------------

def test_equal_role_update_takes_more_than_one_optimizer_step():
    """The historical bug: a whole role batch collapsed to ONE optimizer step.

    256 rows at micro-batch 1 with role_optimizer_steps=4 must yield a
    mini-batch of 64, i.e. 4 steps -- not 256 (1 step).
    """
    assert role_update_minibatch_size(
        256, 8, 1, full_role_batch_update=True, role_optimizer_steps=4
    ) == 64


def test_equal_role_optimizer_steps_still_equal_across_uneven_roles():
    """The property worth keeping: more rows must not buy more optimizer steps."""
    writer = role_update_minibatch_size(
        32, 8, 1, full_role_batch_update=True, role_optimizer_steps=4
    )
    solver = role_update_minibatch_size(
        256, 8, 1, full_role_batch_update=True, role_optimizer_steps=4
    )
    assert 32 // writer == 256 // solver == 4


def test_role_optimizer_steps_degrades_instead_of_raising_on_small_batch():
    """Retained row counts vary per step; a small batch must never abort a run."""
    assert role_update_minibatch_size(
        2, 8, 1, full_role_batch_update=True, role_optimizer_steps=4
    ) == 1


def test_role_optimizer_steps_is_a_ceiling_for_indivisible_batch():
    """An indivisible batch must never overshoot its optimizer-step budget."""
    mini = role_update_minibatch_size(
        21, 8, 1, full_role_batch_update=True, role_optimizer_steps=4
    )
    assert mini == 6
    assert (21 + mini - 1) // mini == 4


def test_role_optimizer_steps_one_preserves_historical_behavior():
    assert role_update_minibatch_size(
        256, 8, 1, full_role_batch_update=True, role_optimizer_steps=1
    ) == 256


def test_non_full_role_update_ignores_role_optimizer_steps():
    assert role_update_minibatch_size(
        256, 8, 1, full_role_batch_update=False, role_optimizer_steps=4
    ) == 8


def test_role_level_updates_can_share_one_outer_iteration_scheduler_step():
    class Scheduler:
        def __init__(self):
            self.calls = 0

        def step(self):
            self.calls += 1

    scheduler = Scheduler()
    with maybe_pause_scheduler_step(scheduler, advance=False):
        scheduler.step()
    assert scheduler.calls == 0
    # The original bound method must be restored after the context exits.
    scheduler.step()
    assert scheduler.calls == 1
    with maybe_pause_scheduler_step(scheduler, advance=True):
        scheduler.step()
    assert scheduler.calls == 2


# --------------------------------------------------------------------------
# Per-role optimizer-step override (2026-08-05, Skill-Self-Play-motivated:
# arXiv 2607.22529 gives its solver ~3x its proposer's optimizer steps).
# The earlier w3_equal_role_updates_false result that looked like it
# supported an asymmetric ratio was confounded by defect #1 above (the
# baseline it beat was stuck at 1 step/role, not a clean equal-vs-unequal
# comparison) -- this is the first genuinely clean version of that test.
# --------------------------------------------------------------------------

def test_resolve_role_optimizer_steps_defaults_uniformly_when_no_override():
    """No per-role dict at all -- every role must fall back to the uniform value,
    identical to the pre-existing single-value behavior."""
    for role in ("writer", "solver", "qproposer"):
        assert resolve_role_optimizer_steps(None, 4, role) == 4


def test_resolve_role_optimizer_steps_uses_override_only_for_its_own_role():
    by_role = {"writer": 4, "solver": 12, "qproposer": 4}
    assert resolve_role_optimizer_steps(by_role, 4, "solver") == 12
    assert resolve_role_optimizer_steps(by_role, 4, "writer") == 4
    assert resolve_role_optimizer_steps(by_role, 4, "qproposer") == 4


def test_resolve_role_optimizer_steps_falls_back_for_role_missing_from_dict():
    """A partial dict (e.g. built by hand in a test) must not KeyError --
    a role absent from the override dict gets the uniform default."""
    assert resolve_role_optimizer_steps({"solver": 12}, 4, "writer") == 4


# --------------------------------------------------------------------------
# #5 extra_info dict aliasing after DataProto.repeat
# --------------------------------------------------------------------------

def test_np_repeat_on_object_array_aliases_dicts():
    """Pin the upstream footgun itself, so the fix is never assumed unnecessary."""
    original = np.array([{"a": 0}], dtype=object)
    repeated = np.repeat(original, 3, axis=0)
    repeated[0]["a"] = 99
    assert repeated[1]["a"] == 99, "np.repeat shares references (this is the bug)"


def test_unalias_repeated_dicts_gives_each_rollout_its_own_dict():
    from quarl.trainer.ppo.memsp_ray_trainer import unalias_repeated_dicts

    class _Batch:
        def __init__(self, values):
            self.non_tensor_batch = {"extra_info": values}

    batch = _Batch(np.repeat(np.array([{"a": 0}], dtype=object), 3, axis=0))
    unalias_repeated_dicts(batch, "extra_info")
    values = batch.non_tensor_batch["extra_info"]
    values[0]["a"] = 99
    assert [v["a"] for v in values] == [99, 0, 0]


def test_base_solver_unalias_helper_gives_each_rollout_its_own_dict():
    from quarl.trainer.ppo.ssp_ray_trainer import unalias_repeated_dicts

    class _Batch:
        def __init__(self, values):
            self.non_tensor_batch = {"extra_info": values}

    batch = _Batch(np.repeat(np.array([{"a": 0}], dtype=object), 3, axis=0))
    unalias_repeated_dicts(batch, "extra_info")
    values = batch.non_tensor_batch["extra_info"]
    values[0]["a"] = 99
    assert [v["a"] for v in values] == [99, 0, 0]


def test_unalias_repeated_dicts_is_a_noop_for_missing_key():
    from quarl.trainer.ppo.memsp_ray_trainer import unalias_repeated_dicts

    class _Batch:
        def __init__(self):
            self.non_tensor_batch = {}

    batch = _Batch()
    unalias_repeated_dicts(batch, "extra_info")  # must not raise
    assert batch.non_tensor_batch == {}


# --------------------------------------------------------------------------
# #6 reported metric must stay paper-comparable
# --------------------------------------------------------------------------

def test_canonical_token_f1_matches_published_squad_definition():
    """Byte-compatible with memory-R2's compute_f1: set intersection, no stemming."""
    # Correct answer the canonical metric is *supposed* to score 0 -- keeping
    # this exact behaviour is what makes our numbers comparable to the paper.
    assert token_f1("three", "3") == 0.0
    assert token_f1("painting", "paint") == 0.0
    # Standard behaviour.
    assert token_f1("the cat", "a cat") == 1.0
    assert token_f1("", "") == 1.0
    assert token_f1("cat", "") == 0.0


def test_canonical_token_f1_uses_set_not_multiset_intersection():
    # pred repeats a token that also repeats in gold: set counts it once.
    assert token_f1("cat cat", "cat cat") == 0.5


def test_gate_rescue_exactness_does_not_strip_articles_or_punctuation():
    assert token_f1("The Who", "Who") == 1.0
    assert not strict_text_equal("The Who", "Who")
    assert not strict_text_equal("A Little Life", "Little Life")
    assert not strict_text_equal("Unknown", "Unknown.")
    assert strict_text_equal("an  MRI", "an MRI")


def test_lenient_f1_recovers_number_words_and_morphology():
    assert token_f1_lenient("three", "3") == 1.0
    assert token_f1_lenient("3", "three") == 1.0
    assert token_f1_lenient("running in the mornings", "running in the morning") == 1.0


def test_lenient_stemming_does_not_collapse_short_words():
    """Over-eager stemming would make 'bed'/'bad' or 'is'/'i' collide."""
    assert token_f1_lenient("bed", "bad") == 0.0
    assert token_f1_lenient("aged", "age") == 0.0


def test_reward_path_is_lenient_and_report_path_is_canonical():
    assert best_token_f1("three", ["3"]) == 1.0
    assert best_token_f1_canonical("three", ["3"]) == 0.0


def test_exact_match_reward_axis_is_standard_normalized_and_sparse():
    assert best_exact_match("The Paris.", ["paris"]) == 1.0
    assert best_exact_match("Paris, France", ["Paris"]) == 0.0
    assert answer_reward_score("Paris, France", ["Paris"], "token_f1") > 0.0
    assert answer_reward_score("Paris, France", ["Paris"], "exact_match") == 0.0


def test_token_bleu_applies_brevity_penalty():
    assert token_bleu("a b c", "a b c") == 1.0
    assert 0.0 < token_bleu("cat", "cat sat on mat") < 1.0
    assert token_bleu("", "cat") == 0.0


# --------------------------------------------------------------------------
# #7 writer must not store unresolved relative time
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "fact,timestamp,expected",
    [
        (
            "Caroline attended an LGBTQ support group yesterday",
            "1:56 pm on 8 May, 2023",
            "Caroline attended an LGBTQ support group yesterday (7 May 2023)",
        ),
        (
            "Melanie made a plate today",
            "1:33 pm on 25 August, 2023",
            "Melanie made a plate today (25 August 2023)",
        ),
        (
            "Sam ran a race 3 days ago",
            "4:33 pm on 12 July, 2023",
            "Sam ran a race 3 days ago (9 July 2023)",
        ),
    ],
)
def test_relative_dates_are_resolved_against_the_session(fact, timestamp, expected):
    assert resolve_relative_dates_in_fact(fact, timestamp) == expected


def test_last_weekday_resolves_to_the_most_recent_earlier_occurrence():
    # 27 June 2023 is a Tuesday; "last Friday" is 23 June 2023.
    out = resolve_relative_dates_in_fact("Caroline went last Friday", "27 June, 2023")
    assert out == "Caroline went last Friday (23 June 2023)"


def test_last_weekday_on_the_same_weekday_goes_back_a_full_week():
    # 27 June 2023 is a Tuesday; "last Tuesday" must be 20 June, not 27 June.
    out = resolve_relative_dates_in_fact("Sam went last Tuesday", "27 June, 2023")
    assert out == "Sam went last Tuesday (20 June 2023)"


@pytest.mark.parametrize(
    ("fact", "expected"),
    [
        (
            "Melanie shared a painting she painted last year",
            "Melanie shared a painting she painted last year (in 2022)",
        ),
        (
            "Evan started lifting weights last month",
            "Evan started lifting weights last month (in April 2023)",
        ),
        (
            "Deborah took her last photo with Karlie last summer",
            "Deborah took her last photo with Karlie last summer (in summer 2022)",
        ),
        (
            "Deborah's mother passed away a few years ago",
            "Deborah's mother passed away a few years ago (a few years before 2023)",
        ),
    ],
)
def test_coarse_relative_periods_are_anchored_without_inventing_a_day(fact, expected):
    assert resolve_relative_dates_in_fact(fact, "8 May, 2023") == expected


def test_unresolvable_recently_is_left_alone():
    fact = "Sam went hiking recently"
    assert resolve_relative_dates_in_fact(fact, "8 May, 2023") == fact


def test_relative_resolution_is_safe_without_a_timestamp():
    assert resolve_relative_dates_in_fact("Sam went yesterday", "") == "Sam went yesterday"
    assert resolve_relative_dates_in_fact("", "8 May, 2023") == ""
    assert (
        resolve_relative_dates_in_fact("Sam went yesterday", "not a date")
        == "Sam went yesterday"
    )


# --------------------------------------------------------------------------
# #2 frontier filtering of solver groups
# --------------------------------------------------------------------------

class _FilterHarness:
    """Minimal stand-in exercising the real selector logic."""

    from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
        MemSPRayTrainer as _T,
    )
    _select = _T._select_solver_update_rows

    def __init__(self, mode, lo=0.05, hi=0.95):
        self.solver_branch_filter = mode
        self.frontier_lo = lo
        self.frontier_hi = hi

    def select(self, extra, acc):
        return _FilterHarness._select(self, extra, acc)


def _extra(n_groups, per_group=2):
    return [
        {"writer_idx": g, "q_idx": 0, "judge_pass": 1}
        for g in range(n_groups)
        for _ in range(per_group)
    ]


def test_frontier_filter_drops_all_zero_and_all_correct_groups():
    extra = _extra(3)
    acc = {
        (0, 0): [0.0, 0.0],   # unanswerable -> drop
        (1, 0): [0.0, 1.0],   # frontier     -> keep
        (2, 0): [1.0, 1.0],   # saturated    -> drop
    }
    kept = _FilterHarness("frontier").select(extra, acc)
    assert {extra[k]["writer_idx"] for k in kept} == {1}


def test_solvable_filter_keeps_saturated_groups_that_frontier_drops():
    extra = _extra(2)
    acc = {(0, 0): [0.0, 0.0], (1, 0): [1.0, 1.0]}
    assert {extra[k]["writer_idx"] for k in _FilterHarness("solvable").select(extra, acc)} == {1}
    assert _FilterHarness("frontier").select(extra, acc) == []


def test_none_filter_admits_everything():
    extra = _extra(2)
    acc = {(0, 0): [0.0, 0.0], (1, 0): [1.0, 1.0]}
    assert _FilterHarness("none").select(extra, acc) == list(range(len(extra)))


def test_frontier_band_is_configurable():
    extra = _extra(1)
    acc = {(0, 0): [1.0, 1.0]}
    # A band that includes 1.0 must keep the saturated group.
    assert _FilterHarness("frontier", lo=0.0, hi=1.0).select(extra, acc) == [0, 1]
