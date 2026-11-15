"""2026-10-24: under Ulysses SP the fused-kernel log-prob must score every token against its GLOBAL next token (ledger 204).

verl's fused forward scores torch.roll(labels, -1); dp_actor passed no labels, so it rolled the local SP slice of
input_ids and each rank's last token was scored against that rank's first token. Where that position falls moves with
micro-batch packing, so old_log_prob and the update disagreed on one response token per micro-batch and GSPO clipped
the whole sequence (solver clipfrac_first .94 in SP=2 runs, exactly 0 with SP=1).
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
VERL_ROOT = Path(os.environ.get("MEMSP_CANONICAL_VERL", Path(__file__).resolve().parents[2] / "verl"))
sys.path.insert(0, str(VERL_ROOT))
dp_actor = pytest.importorskip("verl.workers.actor.dp_actor")
from verl.utils import ulysses  # noqa: E402


class _Captured(Exception):
    pass


def _scored_labels(monkeypatch, input_ids, attention_mask, sp_size, rank):
    """The labels the fused forward of SP rank ``rank`` would score (roll(labels, -1), as in dense_common)."""

    def slice_for_rank(x, position_ids_rmpad=None, sp_size=1):
        x, position_ids_rmpad, pad = ulysses.ulysses_pad(x, position_ids_rmpad, sp_size)
        n = x.size(-1) // sp_size
        sl = slice(rank * n, (rank + 1) * n)
        return x[..., sl], (None if position_ids_rmpad is None else position_ids_rmpad[..., sl]), pad

    monkeypatch.setattr(dp_actor, "ulysses_pad_and_slice_inputs", slice_for_rank)
    # flash_attn's bert_padding helpers do not import without a GPU; the same contract in plain torch
    einops = pytest.importorskip("einops")

    def unpad_input(hidden, mask):
        indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
        return hidden.flatten(0, 1)[indices], indices, None, None

    monkeypatch.setattr(dp_actor, "unpad_input", unpad_input, raising=False)
    monkeypatch.setattr(dp_actor, "index_first_axis", lambda x, indices: x[indices], raising=False)
    monkeypatch.setattr(dp_actor, "rearrange", einops.rearrange, raising=False)
    seen = {}

    def module(input_ids, labels=None, **_):
        seen["scored"] = torch.roll(labels if labels is not None else input_ids, shifts=-1, dims=-1).squeeze(0)
        raise _Captured

    actor = object.__new__(dp_actor.DataParallelPPOActor)
    actor.use_remove_padding = True
    actor.use_ulysses_sp = sp_size > 1
    actor.ulysses_sequence_parallel_size = sp_size
    actor.use_fused_kernels = True
    actor.device_name = "cpu"
    actor.actor_module = module
    actor.config = SimpleNamespace(entropy_checkpointing=False)
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
             "responses": input_ids[:, -4:]}
    with pytest.raises(_Captured):
        actor._forward_micro_batch(batch, temperature=1.0)
    return seen["scored"]


@pytest.mark.parametrize("sp_size", [1, 2, 4])
@pytest.mark.parametrize("lengths", [(7, 5, 9), (3, 12), (11,)])
def test_every_token_is_scored_against_its_global_next_token(monkeypatch, sp_size, lengths):
    width = max(lengths) + 2
    input_ids = torch.zeros(len(lengths), width, dtype=torch.long)
    attention_mask = torch.zeros(len(lengths), width, dtype=torch.long)
    token = 100
    for row, n in enumerate(lengths):
        input_ids[row, width - n:] = torch.arange(token, token + n)  # left padding, distinct token ids
        attention_mask[row, width - n:] = 1
        token += 1000
    flat = input_ids[attention_mask.bool()]
    pad = (sp_size - flat.numel() % sp_size) % sp_size
    expected = torch.roll(torch.cat([flat, torch.zeros(pad, dtype=torch.long)]), shifts=-1)
    got = torch.cat([_scored_labels(monkeypatch, input_ids, attention_mask, sp_size, r) for r in range(sp_size)])
    # the packed sequence's very last position has no next token (it wraps in every setting and is never a response
    # position that is kept); every other position must be scored against the true next token
    assert torch.equal(got[: flat.numel() - 1], expected[: flat.numel() - 1])
