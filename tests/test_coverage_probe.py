"""2026-09-30: coverage probes -- policy-written recall questions over sampled new-session turns."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quarl.memsp.coverage_probe import (  # noqa: E402
    COVERAGE_PROBE_SYSTEM, coverage_probe_messages, parse_coverage_probe,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer  # noqa: E402


def test_parse_takes_last_tags_and_rejects_none_long_multi_question_or_untyped():
    assert parse_coverage_probe(
        "<think>x</think><type>temporal</type><question>When did Ivo run?</question>"
        "<answer>the Sunday before 12 June 2023</answer>"
    ) == ("When did Ivo run?", "the Sunday before 12 June 2023", "temporal")
    assert parse_coverage_probe(
        "<type>none</type><question>none</question><answer>none</answer>") is None
    assert parse_coverage_probe("no tags at all") is None
    assert parse_coverage_probe("<question>q</question><answer>x</answer>") is None  # no type
    assert parse_coverage_probe(
        "<type>multi_hop</type><question>q</question><answer>x</answer>") is None
    assert parse_coverage_probe("<type>single_hop</type><question>a? b?</question><answer>x</answer>") is None
    assert parse_coverage_probe(
        "<type>single_hop</type><question>q</question><answer>" + "w " * 20 + "</answer>") is None
    assert parse_coverage_probe("<type>single_hop</type><question>q</question><answer>why?</answer>") is None
    # last tags win when the model restates the format first
    assert parse_coverage_probe(
        "<type>...</type><question>...</question><answer>...</answer> then <type>single_hop</type>"
        "<question>Where did Nell move?</question><answer>Sweden</answer>"
    ) == ("Where did Nell move?", "Sweden", "single_hop")


def test_probe_prompt_teaches_anchored_time_answers():
    assert "the Sunday before 12 June 2023" in COVERAGE_PROBE_SYSTEM
    assert "<answer>last Sunday</answer>" not in COVERAGE_PROBE_SYSTEM


def test_prompt_carries_turn_and_date_and_only_invented_names():
    msgs = coverage_probe_messages("Ivo: I ran last Sunday", "3:00 pm on 12 June, 2023")
    assert msgs[0]["content"] == COVERAGE_PROBE_SYSTEM
    assert "Ivo: I ran last Sunday" in msgs[1]["content"] and "12 June, 2023" in msgs[1]["content"]
    for real in ("Caroline", "Melanie", "Tara", "Amy", "George", "Kyle"):
        assert real not in COVERAGE_PROBE_SYSTEM


def test_coverage_probes_sample_new_session_turns_and_join_as_live_shaped_questions():
    sessions = [
        {"session_id": "s1", "timestamp": "1 May, 2023", "turns": [{"speaker": "A", "text": "old"}]},
        {"session_id": "s2", "timestamp": "12 June, 2023", "turns": [
            {"speaker": "Ivo", "text": f"fact {i}"} for i in range(6)]},
    ]
    calls = {}

    def fake_generate(batch, timing, phase, n, temperature):
        calls["phase"] = phase
        rows = batch  # _prepare_solving_batch_from_data is stubbed to identity
        responses, extra = [], []
        for row in rows:
            idx = row["extra_info"]["probe_index"]
            text = row["prompt"][1]["content"]
            responses.append(
                "<type>none</type><question>none</question><answer>none</answer>" if "fact 0" in text
                else f"<type>temporal</type><question>When was {text[-6:]}?</question><answer>{text[-6:]}</answer>"
            )
            extra.append({"probe_index": idx})
        return SimpleNamespace(batch={"responses": responses},
                               non_tensor_batch={"extra_info": extra})

    stub = SimpleNamespace(
        coverage_probes_per_dialog=3, writer_n=2, stream_sessions={"st": sessions},
        run_namespace="t", global_steps=1, data_seed=0,
        actor_rollout_wg=SimpleNamespace(world_size=4),
        verification_temperature=0.6,
        _prepare_solving_batch_from_data=lambda rows: rows,
        _generate_role_trajectories=fake_generate,
        tokenizer=SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: r),
    )
    extras = [{"stream_id": "st", "k": 1, "j": 1}] * 2  # one dialog, writer_n=2
    probes = MemSPRayTrainer._coverage_probes.__get__(stub)(extras)
    assert calls["phase"] == "coverage_probe"
    assert len(probes) == 1 and 2 <= len(probes[0]) <= 3
    for p in probes[0]:
        assert p["kind"] == "coverage" and p["qtype"] == "temporal"  # the probe's declared type
        assert p["evidence_ids"][0].startswith("s2:") and p["source_spans"][0]["span_id"] == p["evidence_ids"][0]
        assert p["q"].endswith("?") and p["a"]
    assert stub._coverage_probe_counts["requested"] == 3
    # off by default
    stub.coverage_probes_per_dialog = 0
    assert MemSPRayTrainer._coverage_probes.__get__(stub)(extras) == [[]]
