"""Open-data mixture (2026-11-02): split contract, converters, and the built artifacts.

The artifact tests read data/streams/open_mix_*_20261102.* and skip when they have not
been built (examples/memsp/open_memory_datasets.py --build-all).
"""

import json
import sys
from pathlib import Path

import pytest

from quarl.memsp.split_contract import (
    LOCKED_TEST_STREAMS,
    OPEN_TEST_PREFIXES,
    OPEN_TEST_STREAMS,
    OPEN_TRAIN_PREFIXES,
    OPEN_TRAIN_STREAMS,
    TRAIN_OFFICIAL_STREAMS,
    VALIDATION_STREAMS,
    is_open_test_stream,
    is_open_train_stream,
    split_violations,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples/memsp"))  # the eval env ships a site-packages "examples"
import open_memory_datasets as omd  # noqa: E402

STREAMS = REPO / "data/streams"
TAG = "20261102"
HIST = {"locomo_hist-9", "locomo_hist-10"}
OPEN_TRAIN_EXAMPLES = {
    "realtalk_chat-1", "msc_train-17", "cchron_train-episode-3", "lme_train-e47becba",
    "memops_train-A01_update",
}


# ---- contract -------------------------------------------------------------

def test_locomo_contract_is_unchanged():
    assert VALIDATION_STREAMS == {"locomo_conv-26", "locomo_conv-49"}
    assert TRAIN_OFFICIAL_STREAMS == {"locomo_conv-30", "locomo_conv-43"}
    assert LOCKED_TEST_STREAMS == {f"locomo_conv-{n}" for n in (41, 42, 44, 47, 48, 50)}


def test_realtalk_split_partitions_the_ten_chats():
    assert not OPEN_TRAIN_STREAMS & OPEN_TEST_STREAMS
    assert OPEN_TRAIN_STREAMS | OPEN_TEST_STREAMS == {f"realtalk_chat-{n}" for n in range(1, 11)}
    assert len(OPEN_TEST_STREAMS) == 3


def test_open_prefixes_are_split_disjoint():
    for train_prefix in OPEN_TRAIN_PREFIXES:
        assert train_prefix.endswith("_train-")
        assert not any(train_prefix.startswith(t) or t.startswith(train_prefix) for t in OPEN_TEST_PREFIXES)


def test_open_train_streams_pass_with_locomo_train():
    train = TRAIN_OFFICIAL_STREAMS | HIST | OPEN_TRAIN_EXAMPLES
    assert split_violations(train, VALIDATION_STREAMS) == []
    assert all(is_open_train_stream(s) for s in OPEN_TRAIN_EXAMPLES)


@pytest.mark.parametrize("profile", ["strict", "diagnostic"])
@pytest.mark.parametrize("test_id", sorted(OPEN_TEST_STREAMS) + [
    "msc_test-3", "cchron_test-episode-15761", "lme_test-e47becba", "memops_test-B05_forget",
])
def test_every_open_test_stream_is_refused_in_every_profile(test_id, profile):
    assert is_open_test_stream(test_id) and not is_open_train_stream(test_id)
    val = VALIDATION_STREAMS if profile == "strict" else {"locomo_conv-49"}
    problems = split_violations({"locomo_conv-30", test_id}, val, profile)
    assert any("open test" in p for p in problems)


@pytest.mark.parametrize("unknown", ["realtalk_chat-11", "lme_e47becba", "msc_valid-1", "cchron_valid-x", "memops_A01_update"])
def test_unlisted_open_ids_are_outside_the_allowed_corpus(unknown):
    problems = split_violations({"locomo_conv-30", unknown}, VALIDATION_STREAMS)
    assert any("outside the allowed" in p for p in problems)


def test_validation_cannot_be_replaced_by_open_eval_streams():
    assert split_violations(HIST, {"lme_test-e47becba", "realtalk_chat-5"})


# ---- converters (no raw data needed) ----------------------------------------

def test_locomo_timestamp_is_parsed_by_the_trainer():
    import datetime as dt

    from quarl.memsp.search_proposer import _session_date

    stamp = omd.locomo_timestamp(dt.datetime(2023, 12, 29, 22, 42, 4))
    assert stamp == "10:42 pm on 29 December, 2023"
    assert _session_date(stamp) == dt.date(2023, 12, 29)
    assert omd.locomo_timestamp(dt.datetime(2023, 5, 20, 0, 5)) == "12:05 am on 20 May, 2023"
    assert omd.realtalk_datetime("29.12.2023, 22:42:04") == dt.datetime(2023, 12, 29, 22, 42, 4)
    assert omd.lme_datetime("2023/05/20 (Sat) 02:21") == dt.datetime(2023, 5, 20, 2, 21)
    assert omd.lme_datetime("not a date") is None


def test_cchron_gap_keeps_the_source_label_only():
    assert omd.cchron_gap_timestamp("Start", 0) == ""
    assert omd.cchron_gap_timestamp("A few weeks after", 2) == "A few weeks after the previous session"
    assert omd.cchron_gap_timestamp("A couple of years", 1) == "A couple of years after the previous session"
    with pytest.raises(ValueError):
        omd.cchron_gap_timestamp("Next Tuesday", 1)


def test_endpoint_rule():
    assert omd.endpoint_ks(25) == list(range(7, 25))
    assert omd.endpoint_ks(8) == [7]
    assert omd.endpoint_ks(7) == [6] and omd.endpoint_ks(5) == [4] and omd.endpoint_ks(3) == [2]
    assert omd.endpoint_ks(50, stride=8) == [7, 15, 23, 31, 39, 47]
    assert omd.endpoint_ks(0) == []


def test_realtalk_evidence_parser_handles_source_quirks():
    parse = omd._parse_realtalk_evidence
    assert parse(["D12:3-D12:5"]) == [(12, 3), (12, 4), (12, 5)]
    assert parse(["D11:17; D16:1"]) == [(11, 17), (16, 1)]
    assert parse(["D 2:18", "D5:3."]) == [(2, 18), (5, 3)]
    assert parse(["D:56", "D58", ""]) == []


def test_lme_test_is_stratified_and_deterministic():
    items = [{"question_id": f"{t}{i}", "question_type": t} for t, n in (("a", 50), ("b", 30), ("c", 20)) for i in range(n)]
    chosen, alloc = omd.choose_lme_test(items, 10)
    assert alloc == {"a": 5, "b": 3, "c": 2} and len(chosen) == 10
    assert chosen == omd.choose_lme_test(list(reversed(items)), 10)[0]


# ---- built artifacts -------------------------------------------------------

def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path.name} not built")
    return path


def _splits() -> dict:
    return json.load(open(_need(STREAMS / f"open_mix_splits_{TAG}.json")))


def test_splits_file_matches_the_contract():
    splits = _splits()
    assert set(splits["realtalk"]["train"]) == OPEN_TRAIN_STREAMS
    assert set(splits["realtalk"]["test"]) == OPEN_TEST_STREAMS
    assert splits["realtalk"]["n_shared"] == 0


def test_lme_train_shares_no_session_with_test_evidence():
    lme = _splits()["longmemeval_s"]
    evidence = set(lme["test_evidence_session_ids"])
    maps = lme["session_id_maps"]
    assert len(lme["test_question_ids"]) == 100
    assert sum(lme["test_by_type"].values()) == 100
    for sid in lme["train"]:
        assert not set(maps[sid]) & evidence, sid
    assert {f"lme_test-{q}" for q in lme["test_question_ids"]} <= set(maps)
    assert not {s[len("lme_train-"):] for s in lme["train"]} & set(lme["test_question_ids"])


def test_memops_topics_are_disjoint():
    memops = _splits()["memops"]
    assert not set(memops["train_topics"]) & set(memops["test_topics"])
    assert len(memops["test_topics"]) == 20
    assert all(omd.memops_topic(s.split("-", 1)[1]) in memops["train_topics"] for s in memops["train"])
    assert all(omd.memops_topic(s.split("-", 1)[1]) in memops["test_topics"] for s in memops["test"])


def test_training_mixture_obeys_the_contract_and_carries_no_questions():
    import pandas as pd

    mix = pd.read_parquet(_need(STREAMS / f"open_mix_train_{TAG}.parquet"))
    kge7 = pd.read_parquet(STREAMS / "locomo_train_conv30_43_hist25_kge7.parquet")
    ids = set(mix["extra_info"].apply(lambda e: str(e["stream_id"])))
    locomo = set(kge7["extra_info"].apply(lambda e: str(e["stream_id"])))
    assert len(locomo) == 26 and locomo <= ids
    assert split_violations(ids, VALIDATION_STREAMS) == []
    assert not any(is_open_test_stream(s) for s in ids)
    assert (mix["extra_info"].apply(lambda e: e["questions"]) == "[]").all()
    assert mix["extra_info"].apply(lambda e: int(e["index"])).tolist() == list(range(len(mix)))
    windows = mix["extra_info"].apply(lambda e: e["window_id"])
    assert windows.is_unique


def test_sessions_parquet_keeps_locomo_rows_and_covers_every_stream():
    import pandas as pd

    sessions = pd.read_parquet(_need(STREAMS / f"open_mix_sessions_{TAG}.parquet"))
    base = pd.read_parquet(STREAMS / "locomo_sessions_with_hist25.parquet")
    kept = sessions[sessions["stream_id"].isin(set(base["stream_id"]))].reset_index(drop=True)
    base = base.sort_values(["stream_id", "session_idx"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(kept[base.columns], base)
    have = set(sessions["stream_id"])
    for name in [f"open_mix_train_{TAG}.parquet"] + [f"open_mix_eval_{s}_test_{TAG}.parquet" for s in ("realtalk", "lme", "memops")]:
        frame = pd.read_parquet(STREAMS / name, columns=["extra_info"])
        assert set(frame["extra_info"].apply(lambda e: str(e["stream_id"]))) <= have, name
    for sid, group in sessions.groupby("stream_id"):
        assert group["session_idx"].tolist() == list(range(len(group))), sid
        if not sid.startswith("locomo_"):
            ids = [json.loads(s)[0]["session_id"] for s in group.sort_values("session_idx")["sessions"]]
            assert ids == [f"s{i}" for i in range(1, len(ids) + 1)], sid


@pytest.mark.parametrize("source", ["realtalk", "lme", "memops"])
def test_eval_files_have_questions_only_on_the_last_row(source):
    import pandas as pd

    frame = pd.read_parquet(_need(STREAMS / f"open_mix_eval_{source}_test_{TAG}.parquet"))
    val = pd.read_parquet(STREAMS / "stage4_small_writer_val.parquet")
    assert list(frame.columns) == list(val.columns)
    assert set(frame["extra_info"].iloc[0]) == set(val["extra_info"].iloc[0])
    for sid, rows in frame.groupby(frame["extra_info"].apply(lambda e: str(e["stream_id"]))):
        assert is_open_test_stream(sid)
        ks = rows["extra_info"].apply(lambda e: int(e["k"])).tolist()
        assert sorted(ks) == list(range(len(ks)))
        last = max(ks)
        for info in rows["extra_info"]:
            questions = json.loads(info["questions"])
            if int(info["k"]) == last:
                assert questions and all(q["qtype"] in {"single_hop", "multi_hop", "temporal", "open_domain"} for q in questions)
                assert all("category" in q and q["kind"] == "final" for q in questions)
                for q in questions:
                    for span in q["evidence_ids"]:
                        session, turn = span[1:].split(":")
                        assert 1 <= int(session) <= len(ks) and int(turn) >= 1
            else:
                assert questions == []
