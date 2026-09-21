"""The one canonical train / validation / test split for every MemSP arm.

Validation must be identical across arms so validation numbers stay comparable,
and the locked test conversations must never contribute a gradient.  Both were
previously only conventions in launcher comments; this module makes them a
checkable contract (see examples/memsp/check_split_contract.py, run by
train_s4_scratch.sh before any worker starts).

Decided 2026-09-20:
* validation: conv-26, conv-49 (unchanged since the first baselines);
* train, official: conv-30, conv-43 (the two-conversation split of 2026-08-30);
* train, unlabeled: every ``locomo_hist-*`` stream built by
  examples/memsp/build_historical_locomo_raw.py (no QA, disjoint from the
  benchmark);
* locked test: conv-41, 42, 44, 47, 48, 50 (never trained on by any arm that
  follows this contract).
"""

from __future__ import annotations

from typing import Iterable

VALIDATION_STREAMS = frozenset({"locomo_conv-26", "locomo_conv-49"})
TRAIN_OFFICIAL_STREAMS = frozenset({"locomo_conv-30", "locomo_conv-43"})
LOCKED_TEST_STREAMS = frozenset({
    "locomo_conv-41", "locomo_conv-42", "locomo_conv-44",
    "locomo_conv-47", "locomo_conv-48", "locomo_conv-50",
})
HISTORICAL_STREAM_PREFIX = "locomo_hist-"

# "strict" is the default and the only profile a real arm may use.
# "diagnostic" is for smoke gates and overfit ladders, which deliberately train
# on a single conversation; it keeps only the train/val disjointness check and
# such runs must never be used for model selection or reported as an arm.
PROFILES = ("strict", "diagnostic")


def split_violations(
    train_ids: Iterable[str], val_ids: Iterable[str], profile: str = "strict",
) -> list[str]:
    """Return human-readable contract violations (empty list means compliant)."""
    if profile not in PROFILES:
        raise ValueError(f"unknown split contract profile {profile!r}; use {PROFILES}")
    train, val = set(map(str, train_ids)), set(map(str, val_ids))
    problems = []
    if not train:
        problems.append("training file contains no streams")
    if train & val:
        problems.append(f"train/validation overlap: {sorted(train & val)}")
    if profile == "diagnostic":
        return problems
    if val != VALIDATION_STREAMS:
        problems.append(
            f"validation streams must be exactly {sorted(VALIDATION_STREAMS)}, "
            f"got {sorted(val)}"
        )
    locked = train & LOCKED_TEST_STREAMS
    if locked:
        problems.append(f"training touches locked test streams: {sorted(locked)}")
    unknown = sorted(
        sid for sid in train
        if sid not in TRAIN_OFFICIAL_STREAMS
        and not sid.startswith(HISTORICAL_STREAM_PREFIX)
        and sid not in LOCKED_TEST_STREAMS
        and sid not in VALIDATION_STREAMS
    )
    if unknown:
        problems.append(f"training streams outside the allowed corpus: {unknown}")
    return problems
