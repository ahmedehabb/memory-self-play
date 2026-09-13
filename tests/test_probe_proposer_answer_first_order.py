import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/probe_proposer_answer_first_order.py"
SPEC = importlib.util.spec_from_file_location("answer_first_probe", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_answer_first_changes_only_terminal_schema_example():
    original = (
        "all instructions remain byte-identical\n"
        '{"evidence_ids":["E1"],"question":"replace with one natural question",'
        '"answer":"replace with its shortest complete answer"}'
    )
    changed = MODULE.answer_first_prompt(original)
    assert changed.rsplit("\n", 1)[0] == original.rsplit("\n", 1)[0]
    assert list(json.loads(original.rsplit("\n", 1)[1])) == [
        "evidence_ids", "question", "answer"
    ]
    assert list(json.loads(changed.rsplit("\n", 1)[1])) == [
        "evidence_ids", "answer", "question"
    ]


def test_strip_leading_think_fails_open_only_when_block_is_complete():
    assert MODULE._strip_leading_think(
        "<think>plan question</think>\n{\"answer\":\"camera\"}"
    ) == '{"answer":"camera"}'
    malformed = "<think>unfinished {\"answer\":\"camera\"}"
    assert MODULE._strip_leading_think(malformed) == malformed


def test_prepare_includes_known_temporal_trap(tmp_path):
    source = tmp_path / "candidates.jsonl"
    output = tmp_path / "pools.jsonl"
    rows = []
    for qtype in ("single_hop", "temporal", "multi_hop"):
        pool = [
            {
                "span_id": f"{qtype}:1", "session_id": "s1", "timestamp": "11 May 2023",
                "text": "Audrey: I signed up for a workshop next month.",
                "source_kind": "current",
            }
        ]
        if qtype == "multi_hop":
            pool.append({
                "span_id": "multi_hop:2", "session_id": "s0", "timestamp": "1 May 2023",
                "text": "Audrey: I wanted a workshop.", "source_kind": "historical",
            })
        rows.append({
            "qtype": qtype, "candidate_evidence_pool": pool,
            "stream_id": "x", "window_id": qtype,
            "question": (
                "When did Audrey sign up for the workshop?"
                if qtype == "temporal" else "What?"
            ),
            "proposed_answer": "June 2023",
        })
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    MODULE.prepare(argparse.Namespace(
        inputs=[str(source)], output=str(output), per_type=1,
    ))
    prepared = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(prepared) == 3
    assert any(row["known_trap_pool"] for row in prepared)
    for row in prepared:
        assert list(json.loads(row["question_first_prompt"].rsplit("\n", 1)[1])) == [
            "evidence_ids", "question", "answer"
        ]
        assert list(json.loads(row["answer_first_prompt"].rsplit("\n", 1)[1])) == [
            "evidence_ids", "answer", "question"
        ]
