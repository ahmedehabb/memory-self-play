from types import SimpleNamespace

import pytest

from quarl.utils.llm_as_a_judge import SyncLLMAsAJudge


class _Completions:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def create(self, **kwargs):
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))]
        )


def _judge(outcomes):
    judge = object.__new__(SyncLLMAsAJudge)
    judge.model = "openai/gpt-oss-120b"
    judge.client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions(outcomes)),
        close=lambda: None,
    )
    return judge


def test_sufficiency_majority_api_failure_raises_instead_of_scoring_no():
    judge = _judge([RuntimeError("404 model missing")] * 3)
    with pytest.raises(RuntimeError, match="failed on 3/3 votes"):
        judge.sufficiency_check("fact", "question", "answer", method="direct")


def test_sufficiency_single_api_failure_can_be_outvoted():
    judge = _judge([RuntimeError("temporary timeout"), "Yes: present", "Yes: present"])
    result = judge.sufficiency_check("fact", "question", "answer", method="direct")
    assert result["sufficient"] is True
    assert len(result["errors"]) == 1


def test_sufficiency_empty_responses_are_failures_not_negative_votes():
    judge = _judge(["", "", "Yes: present"])
    with pytest.raises(RuntimeError, match="empty response"):
        judge.sufficiency_check("fact", "question", "answer", method="direct")


def test_sufficiency_tolerates_preamble_and_case_around_verdict():
    judge = _judge([
        "Sure, let me audit the memory.\nyes: the fact is stored verbatim",
        "**No** - the memory never mentions it",
        "No: memory lacks the detail",
    ])
    result = judge.sufficiency_check("fact", "question", "answer", method="direct")
    assert result["sufficient"] is False
    assert result["votes"] == [True, False, False]
    assert result["errors"] == []


def test_sufficiency_ambiguous_rambling_is_still_a_contract_violation():
    rambling = "Yes it mentions a puppy.\nNo, wait, the name is missing."
    judge = _judge([rambling, rambling, "No: name absent"])
    with pytest.raises(RuntimeError, match="violated output contract"):
        judge.sufficiency_check("fact", "question", "answer", method="direct")
