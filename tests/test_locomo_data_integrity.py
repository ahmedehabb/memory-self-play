"""Regression checks for canonical LoCoMo QA annotations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from quarl.memsp.locomo import (
    apply_locomo_qa_repairs,
    canonical_locomo_evidence_id,
)


LOCOMO_PATH = Path(__file__).resolve().parents[1] / "data/raw/locomo10.json"
EVIDENCE_ID = re.compile(r"D\d+:\d+")


def _samples() -> dict[str, dict]:
    return {
        sample["sample_id"]: sample
        for sample in apply_locomo_qa_repairs(
            json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
        )
    }


def test_locomo_repair_overlay_is_idempotent():
    samples = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    once = apply_locomo_qa_repairs(samples)
    twice = apply_locomo_qa_repairs(once)
    assert twice is once


def test_official_evidence_ids_have_one_canonical_ssp_provenance_form():
    assert canonical_locomo_evidence_id("D3:05") == "s3:5"
    assert canonical_locomo_evidence_id("s12:9") == "s12:9"

    for malformed in ("D:3", "D3", "D3:4 D3:5", "", None):
        with pytest.raises(ValueError, match="invalid LoCoMo evidence id"):
            canonical_locomo_evidence_id(malformed)


def _question(sample: dict, text: str) -> dict:
    return next(qa for qa in sample["qa"] if qa["question"] == text)


def _turns(sample: dict) -> dict[str, dict]:
    return {
        turn["dia_id"]: turn
        for key, value in sample["conversation"].items()
        if re.fullmatch(r"session_\d+", key) and isinstance(value, list)
        for turn in value
    }


def test_every_nonempty_answer_bearing_official_evidence_id_resolves_to_one_turn():
    evidence_free_open_domain = set()
    for sample_id, sample in _samples().items():
        turns = _turns(sample)
        for qa in sample["qa"]:
            if qa.get("category") not in {1, 2, 3, 4} or qa.get("answer") is None:
                continue
            evidence = qa.get("evidence")
            assert isinstance(evidence, list), (sample_id, qa["question"])
            if not evidence:
                assert qa["category"] == 3, (sample_id, qa["question"], qa["category"])
                evidence_free_open_domain.add((sample_id, qa["question"]))
                continue
            for evidence_id in evidence:
                assert isinstance(evidence_id, str)
                assert EVIDENCE_ID.fullmatch(evidence_id), (
                    sample_id,
                    qa["question"],
                    evidence_id,
                )
                assert evidence_id in turns, (sample_id, qa["question"], evidence_id)
    assert evidence_free_open_domain == {
        ("conv-26", "Would Melanie be considered a member of the LGBTQ community?"),
        ("conv-26", "Would Melanie be considered an ally to the transgender community?"),
        ("conv-50", "Would Dave prefer working on a Dodge Charger or a Subaru Forester?"),
        (
            "conv-50",
            "Based on the conversation, did Calvin and Dave have a meeting in Boston between August and November 2023? Answer in yes or no.",
        ),
    }


def test_repaired_evidence_annotations_point_to_the_unique_supporting_turns():
    samples = _samples()
    expected = {
        ("conv-26", "What did Melanie paint recently?"): ["D8:6", "D9:17"],
        ("conv-42", "What things has Nate reccomended to Joanna?"): [
            "D2:14", "D9:12", "D9:14", "D10:11", "D19:17", "D27:23", "D20:15"
        ],
        ("conv-42", "What is one of Joanna's favorite movies?"): ["D1:18", "D1:20"],
        ("conv-43", "What authors has Tim read books from?"): [
            "D1:14", "D2:7", "D4:7", "D5:15", "D11:26", "D20:21", "D26:36"
        ],
        ("conv-47", "What happened to John's job situation in 2022?"): [
            "D13:3", "D18:1", "D18:7"
        ],
        ("conv-49", "How might Evan and Sam's experiences with health and lifestyle changes influence their approach to stress and challenges?"): [
            "D9:1", "D4:4", "D4:6"
        ],
        ("conv-49", "What role does nature and the outdoors play in Evan and Sam's mental well-being?"): [
            "D22:1", "D22:2", "D9:10", "D9:11"
        ],
        ("conv-49", "How do Evan and Sam use creative outlets to cope with life's challenges?"): [
            "D21:18", "D21:22", "D11:15", "D11:19"
        ],
        ("conv-50", "When did Dave buy a vintage camera?"): ["D30:5"],
        ("conv-41", "When did John get his degree?"): ["D9:4"],
        (
            "conv-41",
            "What food item did Maria drop off at the homeless shelter?",
        ): ["D26:1", "D25:20"],
        (
            "conv-41",
            "Why did Maria need to help her cousin find a new place to live?",
        ): ["D21:7"],
    }
    for (sample_id, question), evidence in expected.items():
        assert _question(samples[sample_id], question)["evidence"] == evidence

    assert "dairy-free margarine or coconut oil" in _turns(samples["conv-42"])["D20:15"]["text"]
    assert "The Alchemist" in _turns(samples["conv-43"])["D11:26"]["text"]
    assert "dream job" in _turns(samples["conv-47"])["D13:3"]["text"]
    assert "vintage camera" in _turns(samples["conv-50"])["D30:5"]["text"]
    assert "graduated last week" in _turns(samples["conv-41"])["D9:4"]["text"]
    assert "bake some cakes" in _turns(samples["conv-41"])["D25:20"]["text"]
    assert "find a new place in a hurry" in _turns(samples["conv-41"])["D21:7"]["text"]


def test_repaired_text_annotations_preserve_words_and_source_years():
    samples = _samples()
    assert _question(
        samples["conv-42"], "Is it likely that Nate has friends besides Joanna?"
    )["answer"] == "Yes, teammates on his video game team."
    assert _question(
        samples["conv-42"], "What is one of Joanna's favorite movies?"
    )["answer"] == '"Eternal Sunshine of the Spotless Mind"'
    assert _question(
        samples["conv-43"], "Would Tim enjoy reading books by C. S. Lewis or John Greene?"
    )["answer"] == "C. S. Lewis"

    temporal = _question(
        samples["conv-47"], "What was James' big moment with Samantha in October 2022?"
    )
    assert temporal["evidence"] == ["D29:8", "D29:10"]
    assert samples["conv-47"]["conversation"]["session_29_date_time"].endswith("2022")

    # The official annotation attributes Maria's statement in D25:14 to John.
    # Repair the speaker in the question while preserving the original answer.
    maria_classes = _question(
        samples["conv-41"],
        "What does Maria think about trying new classes at the yoga studio?",
    )
    assert maria_classes["evidence"] == ["D25:14"]
    assert maria_classes["answer"] == (
        "Trying new classes is a fun way to switch up the exercise routine."
    )
    assert not any(
        qa["question"] == "What does John think about trying new classes at the yoga studio?"
        for qa in samples["conv-41"]["qa"]
    )
