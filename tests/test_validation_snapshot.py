import pytest

from scripts.summarize_validation_snapshot import summarize


def reference():
    return [{"conversation": "a", "question": "q1", "gold": "g1"},
            {"conversation": "b", "question": "q2", "gold": "g2"}]


def test_partial_snapshot_does_not_publish_a_score():
    result = summarize([{**reference()[0], "score": 1.}], reference())
    assert result["status"] == "partial"
    assert result["missing_questions"] == 1
    assert "f1" not in result


def test_complete_snapshot_reports_primary_metric_without_claiming_run_finished():
    result = summarize([{**r, "score": score} for r, score in zip(reference(), [.25, .75])], reference())
    assert result["status"] == "primary_complete"
    assert result["f1"] == .5
    assert result["by_conversation"] == {"a": .25, "b": .75}


@pytest.mark.parametrize("fault", ["duplicate", "wrong_question", "gold", "nan"])
def test_count_alone_cannot_make_invalid_results_look_complete(fault):
    rows = [{**r, "score": .5} for r in reference()]
    if fault == "duplicate":
        rows[1] = dict(rows[0])
    elif fault == "wrong_question":
        rows[1]["question"] = "unexpected"
    elif fault == "gold":
        rows[1]["gold"] = "different annotation"
    else:
        rows[1]["score"] = float("nan")
    result = summarize(rows, reference())
    assert result["status"] == "invalid"
    assert "f1" not in result
