import random

from examples.memsp.build_stage2_dataset import stage4_window_schedule


def test_stage4_window_schedule_starts_at_every_session_including_last():
    schedule = stage4_window_schedule(7, random.Random(17))

    assert [k for k, _j in schedule] == list(range(7))
    assert schedule[-1] == (6, 1)
    assert all(j in {1, 2} and k + j <= 7 for k, j in schedule)


def test_stage4_window_schedule_handles_empty_conversation():
    assert stage4_window_schedule(0, random.Random(17)) == []
