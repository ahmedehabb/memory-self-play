"""Versioned repairs for known defects in the official LoCoMo annotations.

The upstream JSON is intentionally kept under ``data/raw`` and ignored by git.
Applying corrections only to that file therefore makes experiments depend on
one workstation's local copy.  Keep the small, audited QA overlay here and
apply it whenever answer-bearing LoCoMo annotations are loaded.

Each repair accepts either the upstream value or the corrected value, making
the operation idempotent, and rejects an unexpected third value.  That guard is
important: if upstream changes, we should review the new annotation instead of
silently patching the wrong question.
"""

from __future__ import annotations

import copy
import re
from typing import Any, MutableMapping, Sequence


# (sample id, accepted question text(s), field, upstream value, corrected value)
_QA_REPAIRS = (
    ("conv-26", ("What did Melanie paint recently?",), "evidence",
     ["D8:6; D9:17"], ["D8:6", "D9:17"]),
    ("conv-41", ("When did Maria go to the beach?",), "evidence",
     ["D3:15"], ["D3:14"]),
    ("conv-41", ("When did John get his degree?",), "evidence",
     ["D9:2"], ["D9:4"]),
    ("conv-41", ("What food item did Maria drop off at the homeless shelter?",),
     "evidence", ["D26:1", "D25:19"], ["D26:1", "D25:20"]),
    ("conv-41", (
        "What type of workout class did Maria start doing in December 2023?",
        "What type of workout class did Maria start doing in December 2022?",
    ), "question",
     "What type of workout class did Maria start doing in December 2023?",
     "What type of workout class did Maria start doing in December 2022?"),
    ("conv-41", (
        "What did Maria donate to a homeless shelter in December 2023?",
        "What did Maria donate to a homeless shelter in December 2022?",
    ), "question",
     "What did Maria donate to a homeless shelter in December 2023?",
     "What did Maria donate to a homeless shelter in December 2022?"),
    ("conv-41", ("Why did Maria need to help her cousin find a new place to live?",),
     "evidence", ["D21:5"], ["D21:7"]),
    ("conv-41", (
        "What does John think about trying new classes at the yoga studio?",
        "What does Maria think about trying new classes at the yoga studio?",
    ), "question",
     "What does John think about trying new classes at the yoga studio?",
     "What does Maria think about trying new classes at the yoga studio?"),
    ("conv-42", ("Is it likely that Nate has friends besides Joanna?",), "answer",
     "Yesteammates on hisvideo game team.",
     "Yes, teammates on his video game team."),
    ("conv-42", ("What things has Nate reccomended to Joanna?",), "evidence",
     ["D2:14", "D9:12", "D9:14", "D10:11", "D19:17", "D27:23", "D10:19"],
     ["D2:14", "D9:12", "D9:14", "D10:11", "D19:17", "D27:23", "D20:15"]),
    ("conv-42", ("What is one of Joanna's favorite movies?",), "answer",
     '"Eternal Sunshineof the Spotless Mind"',
     '"Eternal Sunshine of the Spotless Mind"'),
    ("conv-42", ("What is one of Joanna's favorite movies?",), "evidence",
     ["D1:18", "D", "D1:20"], ["D1:18", "D1:20"]),
    ("conv-43", ("Would Tim enjoy reading books by C. S. Lewis or John Greene?",),
     "answer", "C. S.Lewis", "C. S. Lewis"),
    ("conv-43", ("What authors has Tim read books from?",), "evidence",
     ["D1:14", "D2:7", "D4:7", "D5:15", "D:11:26", "D20:21", "D26:36"],
     ["D1:14", "D2:7", "D4:7", "D5:15", "D11:26", "D20:21", "D26:36"]),
    ("conv-47", ("What happened to John's job situation in 2022?",), "evidence",
     ["D4:36", "D18:1", "D18:7"], ["D13:3", "D18:1", "D18:7"]),
    ("conv-47", (
        "What was James' big moment with Samantha in October 2023?",
        "What was James' big moment with Samantha in October 2022?",
    ), "question",
     "What was James' big moment with Samantha in October 2023?",
     "What was James' big moment with Samantha in October 2022?"),
    ("conv-49", (
        "How might Evan and Sam's experiences with health and lifestyle changes influence their approach to stress and challenges?",
    ), "evidence", ["D9:1 D4:4 D4:6"], ["D9:1", "D4:4", "D4:6"]),
    ("conv-49", (
        "What role does nature and the outdoors play in Evan and Sam's mental well-being?",
    ), "evidence", ["D22:1 D22:2 D9:10 D9:11"],
     ["D22:1", "D22:2", "D9:10", "D9:11"]),
    ("conv-49", (
        "How do Evan and Sam use creative outlets to cope with life's challenges?",
    ), "evidence", ["D21:18 D21:22 D11:15 D11:19"],
     ["D21:18", "D21:22", "D11:15", "D11:19"]),
    ("conv-50", ("When did Dave buy a vintage camera?",), "evidence",
     ["D30:05"], ["D30:5"]),
)


def canonical_locomo_evidence_id(value: object) -> str:
    """Map an official LoCoMo turn id (``D3:05``) to SSP provenance (``s3:5``).

    Keep this conversion strict.  The repair overlay is responsible for fixing
    known malformed upstream annotations; silently accepting any remaining
    malformed id would make evidence-ladder results look valid while testing
    the wrong turn.
    """
    match = re.fullmatch(r"[DS](\d+):(\d+)", str(value).strip(), re.IGNORECASE)
    if match is None:
        raise ValueError(f"invalid LoCoMo evidence id: {value!r}")
    return f"s{int(match.group(1))}:{int(match.group(2))}"


def apply_locomo_qa_repairs(
    samples: Sequence[MutableMapping[str, Any]],
) -> Sequence[MutableMapping[str, Any]]:
    """Apply the audited QA overlay in place and return ``samples``.

    Conversation turns and gold answers are not rewritten except for the three
    upstream answer-typography defects explicitly listed above.
    """

    by_id = {sample.get("sample_id"): sample for sample in samples}
    for sample_id, questions, field, upstream, corrected in _QA_REPAIRS:
        sample = by_id.get(sample_id)
        if sample is None:
            continue
        matches = [qa for qa in sample.get("qa", []) if qa.get("question") in questions]
        if len(matches) != 1:
            raise ValueError(
                f"LoCoMo repair expected one {sample_id} QA matching {questions!r}, "
                f"found {len(matches)}"
            )
        qa = matches[0]
        current = qa.get(field)
        if current != upstream and current != corrected:
            raise ValueError(
                f"LoCoMo repair found unexpected {sample_id} {field}: {current!r}; "
                f"expected {upstream!r} or {corrected!r}"
            )
        qa[field] = copy.deepcopy(corrected)
    return samples
