import importlib.util
import json
from pathlib import Path


_PATH = Path(__file__).resolve().parents[1] / "examples/memsp/build_locomo_writer_hidden_bank.py"
_SPEC = importlib.util.spec_from_file_location("build_locomo_writer_hidden_bank", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def test_builds_only_grounded_memory_categories_with_streaming_evidence(tmp_path):
    source = tmp_path / "locomo.json"
    source.write_text(json.dumps([{
        "sample_id": "conv-x",
        "conversation": {},
        "qa": [
            {"question": "multi", "answer": "a", "evidence": ["D2:3"], "category": 1},
            {"question": "temporal", "answer": "b", "evidence": ["S4:5"], "category": 2},
            {"question": "open", "answer": "c", "evidence": ["D1:1"], "category": 3},
            {"question": "single", "answer": "d", "evidence": ["D3:2"], "category": 4},
            {"question": "ungrounded", "answer": "e", "evidence": [], "category": 4},
        ],
    }]), encoding="utf-8")

    rows, summary = _MODULE.build(str(source), {"locomo_conv-x"})

    assert sorted(row["qtype"] for row in rows) == sorted(
        ["multi_hop", "single_hop", "temporal"]
    )
    assert {tuple(row["evidence_ids"]) for row in rows} == {
        ("s2:3",), ("s4:5",), ("s3:2",)
    }
    assert summary["streams"] == 1
    assert summary["rejected"] == {
        "non_memory_category": 1,
        "missing_question_answer_or_evidence": 1,
    }
    assert {row["split"] for row in rows} <= {"reward", "evaluation"}
