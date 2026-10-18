"""The multi-hop one-hop check never builds a prompt over the limit (2026-10-12, o1 crash)."""
from omegaconf import OmegaConf

from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    one_hop_readers,
    one_hop_unchecked,
    one_hop_verdict,
)


class _WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return str(text).split()


def _span(session, turn, words=3):
    return {"span_id": f"s{session}:{turn}", "session_id": f"s{session}", "timestamp": "1 May 2021",
            "speaker": "Ana", "text": " ".join(["word"] * words)}


def test_an_overlong_reader_is_marked_unchecked_and_never_generated(monkeypatch):
    trainer = object.__new__(MemSPRayTrainer)
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": 4000}})
    trainer.tokenizer = _WordTokenizer()
    trainer.run_namespace = "t"
    trainer.global_steps = 16
    trainer.data_seed = 1
    calls = []
    monkeypatch.setattr(trainer, "_assemble_solver_branches",
                        lambda *a, **k: calls.append(a) or (None, None), raising=False)
    long_session = [_span(2, turn, 900) for turn in range(6)]
    specs = {0: {"qtype": "multi_hop", "q": "Which came first?", "a": "x", "stream_id": "c",
                 "shown_spans": [], "other_session_spans": long_session,
                 "spans": [long_session[0], long_session[5]]}}
    # the two hops' readers each see 5 turns of 900 words: over 4000 tokens
    results = {0: {"passed": True}}
    trainer._multihop_one_hop_check(specs, results, {})
    hops = results[0]["one_hop"]
    assert all(h["unchecked"] == "prompt_too_long" and h["prompt_tokens"] > 4000 for h in hops)
    assert calls == []                                   # nothing was assembled or generated
    assert one_hop_unchecked(hops) and one_hop_verdict(hops) is None


def test_v31_other_sessions_are_now_read_one_at_a_time():
    """v31 read all other cited sessions in one reader (23,339 tokens killed ms18 o1 at step 16), and
    two other sessions answering together demoted a real multi-hop question."""
    shown = [_span(9, 1)]
    other = [_span(2, 1), _span(2, 2), _span(4, 1)]
    readers = one_hop_readers({"shown_spans": shown, "other_session_spans": other,
                               "spans": [other[0], other[2], shown[0]]})
    assert [r["hop"] for r in readers] == ["s9:1", "s2:1", "s4:1"]          # shown-session hops first
    assert [[t["span_id"] for t in r["spans"]] for r in readers] == [["s9:1"], ["s2:1", "s2:2"], ["s4:1"]]


def test_a_cited_turn_missing_from_the_turn_universe_is_still_read():
    readers = one_hop_readers({"shown_spans": [_span(9, 1)], "other_session_spans": [],
                               "spans": [_span(9, 1), _span(3, 7)]})
    assert [[t["span_id"] for t in r["spans"]] for r in readers] == [["s9:1"], ["s3:7"]]


def test_verdict_order_and_unchecked():
    assert one_hop_verdict([]) is None and not one_hop_unchecked([])
    hops = [{"hop": "s9:1", "answerable": False}, {"hop": "s2:1", "answerable": True},
            {"hop": "s4:1", "answerable": True}]
    assert one_hop_verdict(hops)["hop"] == "s2:1"  # no scores recorded: the flag decides
    assert one_hop_unchecked(hops + [{"hop": "s5:1", "unchecked": "prompt_too_long"}])


def test_verdict_needs_a_majority_of_correct_readers():
    """2026-10-13 (ms20 steps 10-13): ONE correct reader of 3 relabelled 17% of the exam as one-sided
    "Which came first" questions (a guess hits ~87% with 3 tries). The verdict is counted from the
    per-reader scores: >= ``min_correct`` (default 2) CORRECT answers, whatever ``answerable`` says."""
    from quarl.trainer.ppo.memsp_ray_trainer import one_hop_correct_count

    one_of_three = {"hop": "s9:1", "answerable": True, "scores": [1.0, 0.0, 0.0]}
    two_of_three = {"hop": "s2:1", "answerable": True, "scores": [1.0, 0.0, 1.0]}
    assert one_hop_correct_count(one_of_three) == 1 and one_hop_correct_count(two_of_three) == 2
    assert one_hop_verdict([one_of_three]) is None                       # 1 of 3 no longer relabels
    assert one_hop_verdict([one_of_three, two_of_three])["hop"] == "s2:1"  # 2 of 3 does
    assert one_hop_verdict([one_of_three], min_correct=1)["hop"] == "s9:1"
    assert one_hop_verdict([two_of_three], min_correct=3) is None
    assert one_hop_verdict([{"hop": "s1:1", "answerable": True, "scores": [0.5, 0.5, 0.5]}]) is None  # PARTIAL is not CORRECT
