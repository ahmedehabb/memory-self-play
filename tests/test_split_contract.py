import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from quarl.memsp.split_contract import (
    LOCKED_TEST_STREAMS,
    TRAIN_OFFICIAL_STREAMS,
    VALIDATION_STREAMS,
    split_violations,
)

REPO = Path(__file__).resolve().parents[1]
HIST = {"locomo_hist-9", "locomo_hist-10"}


def test_canonical_split_is_a_partition_of_the_benchmark():
    groups = [VALIDATION_STREAMS, TRAIN_OFFICIAL_STREAMS, LOCKED_TEST_STREAMS]
    union = set().union(*groups)
    assert sum(map(len, groups)) == len(union) == 10
    assert union == {f"locomo_conv-{n}" for n in (26, 30, 41, 42, 43, 44, 47, 48, 49, 50)}


def test_canonical_train_and_val_pass():
    assert split_violations(TRAIN_OFFICIAL_STREAMS | HIST, VALIDATION_STREAMS) == []
    assert split_violations(HIST, VALIDATION_STREAMS) == []


@pytest.mark.parametrize("locked", sorted(LOCKED_TEST_STREAMS))
def test_every_locked_test_stream_is_refused_in_training(locked):
    problems = split_violations({"locomo_conv-30", locked}, VALIDATION_STREAMS)
    assert any("locked test" in p for p in problems)


def test_validation_must_be_exactly_the_canonical_pair():
    assert split_violations(HIST, {"locomo_conv-26"})
    assert split_violations(HIST, VALIDATION_STREAMS | {"locomo_conv-30"})
    assert split_violations(HIST, {"locomo_conv-30", "locomo_conv-49"})


def test_unknown_training_corpus_and_validation_overlap_are_refused():
    assert any("outside the allowed" in p for p in split_violations(
        {"longmemeval_1"}, VALIDATION_STREAMS))
    assert any("overlap" in p for p in split_violations(
        {"locomo_conv-26"}, VALIDATION_STREAMS))


def test_diagnostic_profile_relaxes_everything_but_train_val_overlap():
    assert split_violations({"locomo_conv-50"}, {"locomo_conv-49"}, "diagnostic") == []
    assert split_violations({"locomo_conv-49"}, {"locomo_conv-49"}, "diagnostic")
    with pytest.raises(ValueError):
        split_violations(HIST, VALIDATION_STREAMS, "off")


def _parquet(tmp_path, name, stream_ids):
    path = tmp_path / name
    pd.DataFrame({"extra_info": [{"stream_id": s} for s in stream_ids]}).to_parquet(path)
    return path


def _run(train, val, *extra):
    return subprocess.run(
        [sys.executable, str(REPO / "examples/memsp/check_split_contract.py"),
         "--train", str(train), "--val", str(val), *extra],
        capture_output=True, text=True,
    )


def test_cli_rejects_locked_stream_and_accepts_canonical(tmp_path):
    val = _parquet(tmp_path, "val.parquet", sorted(VALIDATION_STREAMS))
    good = _parquet(tmp_path, "good.parquet", sorted(TRAIN_OFFICIAL_STREAMS | HIST))
    bad = _parquet(tmp_path, "bad.parquet", ["locomo_conv-30", "locomo_conv-41"])
    assert _run(good, val).returncode == 0
    refused = _run(bad, val)
    assert refused.returncode == 2 and "locked test" in refused.stderr
    assert _run(bad, val, "--profile", "diagnostic").returncode == 0
