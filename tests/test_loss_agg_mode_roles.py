"""2026-10-23: per-role loss aggregation (verl policy_loss.loss_agg_mode_roles, ledger 189).

m4's writer think length grew ~4x (median 4-6k -> 20k chars, s14 -> s20) while its within-group
advantage fell with length: the 1/|o| weighting of seq-mean-token-mean shrinks the push-down on long,
negative-advantage writes (Dr. GRPO). The writer arm uses a constant normalizer instead.
"""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

VERL_ROOT = Path(os.environ.get("MEMSP_CANONICAL_VERL",
                                Path(__file__).resolve().parents[2] / "verl"))
sys.path.insert(0, str(VERL_ROOT))
core_algos = pytest.importorskip("verl.trainer.ppo.core_algos")

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "memsp" / "train_s4_scratch.sh"


def _token_grads(mode, lengths, width=8):
    loss_mat = torch.ones(len(lengths), width, requires_grad=True)
    mask = torch.zeros(len(lengths), width)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1.0
    core_algos.agg_loss(loss_mat, mask, mode).backward()
    return [loss_mat.grad[i, :n].tolist() for i, n in enumerate(lengths)]


def test_const_norm_weighs_every_token_the_same_whatever_the_length():
    grads = _token_grads("seq-mean-token-sum-norm-const:4", [2, 8])
    assert all(g == pytest.approx(1 / (4 * 2)) for row in grads for g in row)


def test_seq_mean_token_mean_weighs_long_sequences_less_per_token():
    short, long = _token_grads("seq-mean-token-mean", [2, 8])
    assert short[0] == pytest.approx(4 * long[0])


def test_const_norm_value_is_the_mean_over_sequences():
    mat = torch.tensor([[1.0, 1.0, 0.0], [2.0, 2.0, 2.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    assert core_algos.agg_loss(mat, mask, "seq-mean-token-sum-norm-const:2").item() == pytest.approx((2 / 2 + 6 / 2) / 2)


def test_parse_roles():
    assert core_algos.parse_loss_agg_mode_roles("") == {}
    assert core_algos.parse_loss_agg_mode_roles(" writer=seq-mean-token-sum-norm-const:4096 , qproposer=token-mean ") == {
        "writer": "seq-mean-token-sum-norm-const:4096", "qproposer": "token-mean"}


@pytest.mark.parametrize("spec", ["writer", "=token-mean", "writer=bogus", "writer=seq-mean-token-sum-norm-const:0",
                                  "writer=seq-mean-token-sum-norm-const:x"])
def test_parse_rejects_bad_entries(spec):
    with pytest.raises(ValueError):
        core_algos.parse_loss_agg_mode_roles(spec)


def test_actor_uses_the_role_mode():
    src = (VERL_ROOT / "verl" / "workers" / "actor" / "dp_actor.py").read_text()
    assert "loss_agg_mode = effective_loss_agg_mode" in src
    assert "parse_loss_agg_mode_roles(" in src


def test_launcher_passes_the_knob():
    text = SCRIPT.read_text()
    # 2026-10-25: the writer constant-norm is the default; an explicitly empty LOSS_AGG_MODE_ROLES opts out
    assert "LOSS_AGG_MODE_ROLES=${LOSS_AGG_MODE_ROLES-writer=seq-mean-token-sum-norm-const:2048}" in text
    assert "\"actor_rollout_ref.actor.policy_loss.loss_agg_mode_roles='${LOSS_AGG_MODE_ROLES}'\"" in text


@pytest.mark.parametrize("value", ["", "writer=seq-mean-token-sum-norm-const:2048"])
def test_hydra_parses_the_quoted_override(value):
    # unquoted, Hydra rejects the '=' inside the value ("mismatched input '='"); quoted, it is one string
    parser = pytest.importorskip("hydra.core.override_parser.overrides_parser").OverridesParser.create()
    override = parser.parse_override(f"actor_rollout_ref.actor.policy_loss.loss_agg_mode_roles='{value}'")
    assert override.value() == value
