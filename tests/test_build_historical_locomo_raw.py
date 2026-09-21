import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "examples/memsp/build_historical_locomo_raw.py"
_SPEC = importlib.util.spec_from_file_location("build_historical_locomo_raw", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def _conv(*, blank_turn=False):
    turns = [
        {"speaker": "A", "dia_id": "D1:1", "text": "Hi B!"},
        {"speaker": "B", "dia_id": "D1:2", "text": "\n" if blank_turn else "Hey A."},
        {"speaker": "A", "text": "Look at this", "img_url": ["x"]},  # missing dia_id
    ]
    return {
        "speaker_a": "A", "speaker_b": "B",
        "session_1_date_time": "1:00 pm on 1 May, 2023", "session_1": turns,
        "session_2_date_time": "1:00 pm on 8 May, 2023", "session_2": [],
    }


def _archive(tmp_path, members):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, payload in members.items():
            z.writestr(f"locomo/{name}.json", json.dumps(payload))
    return path


def _benchmark(tmp_path, ids):
    path = tmp_path / "bench.json"
    path.write_text(json.dumps([{"sample_id": f"conv-{i}"} for i in ids]), encoding="utf-8")
    return path


def test_excludes_benchmark_drops_textless_turns_and_renumbers(tmp_path):
    archive = _archive(tmp_path, {"1": _conv(), "2": _conv(blank_turn=True)})
    samples, summary = _MODULE.convert(archive, _benchmark(tmp_path, ["1"]))

    assert [s["sample_id"] for s in samples] == ["hist-2"]
    assert all("qa" not in s for s in samples)
    conv = samples[0]["conversation"]
    assert [t["dia_id"] for t in conv["session_1"]] == ["D1:1", "D1:2"]
    assert "session_2" not in conv and "session_2_date_time" not in conv
    assert summary["dropped_textless_turns"] == {"2": 1}


def test_rejects_labeled_archive_conversations(tmp_path):
    labeled = {**_conv(), "qa": [{"question": "x"}]}
    archive = _archive(tmp_path, {"1": _conv(), "2": labeled})
    with pytest.raises(ValueError, match="unexpectedly carries labels"):
        _MODULE.convert(archive, _benchmark(tmp_path, ["1"]))


def test_requires_every_benchmark_id_present(tmp_path):
    archive = _archive(tmp_path, {"2": _conv()})
    with pytest.raises(ValueError, match="lacks benchmark ids"):
        _MODULE.convert(archive, _benchmark(tmp_path, ["1"]))
