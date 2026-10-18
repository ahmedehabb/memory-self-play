"""One memory budget and one token counter for training, validation and the offline tools (2026-10-16).

The memory store charges the CURRENT text of each entry (``stage2_prompts.charged_text``),
counted with the actor's tokenizer (the memory server runs with ``--tokenizer <actor>``). The
budget a write is held to is ``base + ceil(ratio x intake)``, where the intake is the tokens of
every session ingested so far -- the session being written included -- rendered exactly as the
writer reads them (``render_sessions``: session headers with weekday and date, span ids, speaker
names). The trainer's ``_prefix_budget`` (training writes, prefix refresh, validation and its
aliases) and the offline tools (eval_zero_shot, build_prefix_cache, diagnose_writer_outputs) all
call ``memory_budget_tokens`` so the number cannot drift between them again: before this the
offline tools used ``max(base, ratio x intake)``, a whole-conversation budget fixed up front, a
Qwen2.5 tokenizer by default, or word counts.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

# The recipe's budget (examples/memsp/recipe_multisession.env: PREFIX_BUDGET_BASE,
# PREFIX_BUDGET_RATIO); the offline tools default to it (pinned by a test).
RECIPE_BUDGET_BASE = 150
RECIPE_BUDGET_RATIO = 0.18
# launch_real_training.sh: ACTOR_PATH=$SSP_HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/$QWEN_REVISION
QWEN3_8B_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def default_actor_tokenizer_path() -> str:
    """The actor checkpoint whose tokenizer counts memory tokens, resolved like the launcher."""
    if os.environ.get("ACTOR_PATH"):
        return os.environ["ACTOR_PATH"]
    workspace = os.environ.get("SSP_WORKSPACE_ROOT") or str(Path(__file__).resolve().parents[3])
    hf_home = os.environ.get("SSP_HF_HOME") or os.path.join(workspace, "hf_home")
    revision = os.environ.get("QWEN_REVISION") or QWEN3_8B_REVISION
    return os.path.join(hf_home, "hub", "models--Qwen--Qwen3-8B", "snapshots", revision)


def token_counter(tokenizer) -> Callable[[str], int]:
    """The memory store's count: the tokenizer's ids for the text, no special tokens."""
    if tokenizer is None:
        raise ValueError("memory token counting needs the actor's tokenizer (no word-count fallback)")
    return lambda text: len(tokenizer.encode(str(text), add_special_tokens=False))


def load_actor_tokenizer(path: Optional[str] = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        path or default_actor_tokenizer_path(), use_fast=True, trust_remote_code=True,
    )


def memory_budget_tokens(
    sessions: Optional[Sequence[dict]],
    n_ingested: int,
    *,
    ratio: float,
    base: int,
    count_tokens: Optional[Callable[[str], int]] = None,
    per_session: int = 0,
    cap: int = 0,
) -> int:
    """The budget of the write of session ``n_ingested`` (1-based: the session being written counts).

    ``ratio > 0``: ``base + ceil(ratio x count_tokens(render_sessions(sessions[:n_ingested])))``
    (ADDITIVE since 2026-10-14; a max() floor made a cliff). ``ratio == 0``: the legacy
    ``base + per_session x n_ingested``. ``cap > 0`` caps either.
    """
    if float(ratio) > 0:
        if sessions is None or count_tokens is None:
            raise ValueError("a ratio budget needs the sessions and the actor's token counter")
        from quarl.memsp.stage2_prompts import render_sessions

        intake = int(count_tokens(render_sessions(list(sessions)[: int(n_ingested)])))
        budget = int(base) + int(math.ceil(float(ratio) * intake))
    else:
        budget = int(base) + int(per_session) * int(n_ingested)
    return min(int(cap), budget) if int(cap) > 0 else budget
