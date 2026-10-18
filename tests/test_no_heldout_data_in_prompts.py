"""No validation or locked-test content in anything the model can see (2026-10-10).

The solver demo and temporal rule worked conv-26's and conv-49's validation answers ("two days
ago" recorded 12 July 2023 = 10 July 2023; "one year ago" recorded 8 October 2023 = October 2022),
the self-judge rule conv-26's ("the day before 8 May 2023" = 7 May 2023), and the LLM-judge prompt
copied conv-26's session timestamp. Guard: no source line pairs a held-out question's evidence
session date with its answer date, no held-out session timestamp appears verbatim, and no held-out
speaker name appears outside comments (quarl/memsp/locomo.py, the official-question correction
table, is data handling and never shown to a model).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = {"conv-26", "conv-49", "conv-41", "conv-42", "conv-44", "conv-47", "conv-48", "conv-50"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def _dates(text):
    out = {f"{int(d)} {m} {y}" for d, m, y in re.findall(rf"\b(\d{{1,2}}) ({MONTHS}),? (\d{{4}})\b", text)}
    out |= {f"{int(d)} {m} {y}" for m, d, y in re.findall(rf"\b({MONTHS}) (\d{{1,2}}),? (\d{{4}})\b", text)}
    out |= {f"{m} {y}" for m, y in re.findall(rf"(?<!\d )\b({MONTHS}),? (\d{{4}})\b", text)}
    return out


def _held_out():
    data = json.load(open(ROOT / "data" / "raw" / "locomo10.json"))
    pairs, stamps, names = set(), set(), set()
    for conv in data:
        if conv["sample_id"] not in HELD_OUT:
            continue
        c = conv["conversation"]
        names |= {c["speaker_a"], c["speaker_b"]}
        session_dates = {}
        for key, value in c.items():
            if key.endswith("_date_time"):
                stamps.add(" ".join(str(value).split()))
                session_dates[int(key.split("_")[1])] = _dates(str(value))
        for qa in conv["qa"]:
            answer_dates = _dates(str(qa.get("answer", "")))
            for evidence in qa.get("evidence") or []:
                match = re.match(r"D(\d+):", str(evidence))
                for said in session_dates.get(int(match.group(1)), set()) if match else ():
                    for answer in answer_dates:
                        if answer != said:
                            pairs.add((said, answer))
    return pairs, stamps, names


def _sources():
    for path in sorted((ROOT / "quarl").rglob("*.py")):
        if path.name == "locomo.py":
            continue
        yield path, path.read_text(errors="ignore").split("\n")


def test_no_prompt_source_works_a_held_out_answer_or_copies_a_held_out_timestamp():
    pairs, stamps, _ = _held_out()
    found = []
    for path, lines in _sources():
        for i in range(len(lines)):
            window = " ".join(lines[max(0, i - 3): i + 4])
            here = _dates(window)
            for said, answer in pairs:
                if said in here and answer in here and said in _dates(lines[i]):
                    found.append((str(path.relative_to(ROOT)), i + 1, said, answer))
            flat = " ".join(lines[i].split())
            for stamp in stamps:
                if stamp and stamp in flat:
                    found.append((str(path.relative_to(ROOT)), i + 1, "timestamp", stamp))
    assert not found, found[:10]


def test_no_held_out_speaker_name_outside_comments():
    _, _, names = _held_out()
    found = []
    for path, lines in _sources():
        for i, line in enumerate(lines):
            code = line.split("#", 1)[0]
            for name in names:
                if re.search(rf"\b{re.escape(name)}\b", code):
                    found.append((str(path.relative_to(ROOT)), i + 1, name, line.strip()[:80]))
    assert not found, found[:10]
