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

Added 2026-11-02 (open-data mixture, examples/memsp/open_memory_datasets.py,
splits in data/streams/open_mix_splits_20261102.json). Validation and the
LoCoMo locked test above are unchanged. Chat text of these open corpora may be
trained on; their QA is evaluation-only and never enters a training row:
* train, open: REALTALK chats 1, 2, 3, 4, 8, 9, 10 (OPEN_TRAIN_STREAMS) and
  every stream id starting with an OPEN_TRAIN_PREFIXES prefix (MSC train split,
  Conversation Chronicles train split, LongMemEval-S haystacks sharing no
  session with a test question's evidence, MemOps files of the 80 train topics);
* open test, never trained on (both profiles): REALTALK chats 5, 6, 7
  (OPEN_TEST_STREAMS; no participant appears in a train chat) and every id
  starting with an OPEN_TEST_PREFIXES prefix.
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

OPEN_TRAIN_STREAMS = frozenset({
    "realtalk_chat-1", "realtalk_chat-2", "realtalk_chat-3", "realtalk_chat-4",
    "realtalk_chat-8", "realtalk_chat-9", "realtalk_chat-10",
})
OPEN_TEST_STREAMS = frozenset({"realtalk_chat-5", "realtalk_chat-6", "realtalk_chat-7"})
OPEN_TRAIN_PREFIXES = ("msc_train-", "cchron_train-", "lme_train-", "memops_train-")
OPEN_TEST_PREFIXES = ("msc_test-", "cchron_test-", "lme_test-", "memops_test-")


def is_open_test_stream(stream_id: str) -> bool:
    """An open-corpus test stream (REALTALK test chat or a ``*_test-`` id)."""
    sid = str(stream_id)
    return sid in OPEN_TEST_STREAMS or sid.startswith(OPEN_TEST_PREFIXES)


def is_open_train_stream(stream_id: str) -> bool:
    """An open-corpus stream training may use (never also an open test stream)."""
    sid = str(stream_id)
    return not is_open_test_stream(sid) and (
        sid in OPEN_TRAIN_STREAMS or sid.startswith(OPEN_TRAIN_PREFIXES)
    )


# "strict" is the default and the only profile a real arm may use.
# "diagnostic" is for smoke gates and overfit ladders, which deliberately train
# on a single conversation; it keeps only the train/val disjointness check (and
# the open-test refusal) and such runs must never be used for model selection or reported as an arm.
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
    # Open-corpus test streams are refused in every profile: no smoke gate or
    # overfit ladder needs them, and their QA is the open evaluation set.
    open_test = sorted(sid for sid in train if is_open_test_stream(sid))
    if open_test:
        problems.append(f"training touches open test streams: {open_test[:20]}"
                        + (f" (+{len(open_test) - 20} more)" if len(open_test) > 20 else ""))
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
        and not is_open_train_stream(sid)
        and not is_open_test_stream(sid)
        and sid not in LOCKED_TEST_STREAMS
        and sid not in VALIDATION_STREAMS
    )
    if unknown:
        problems.append(f"training streams outside the allowed corpus: {unknown}")
    return problems
