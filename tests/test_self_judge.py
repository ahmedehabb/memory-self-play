"""memsp.answer_reward_metric=self_judge: the policy grades the solver's own answer."""
import types

import numpy as np
import pytest

from quarl.memsp.self_judge import (
    SELF_JUDGE_SYSTEM,
    parse_self_judge_verdict,
    self_judge_messages,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def test_self_judge_verdict_parser_is_mechanical_and_last_label_wins():
    assert parse_self_judge_verdict("CORRECT") == 1.0
    assert parse_self_judge_verdict("partial") == 0.5
    assert parse_self_judge_verdict("INCORRECT") == 0.0
    # INCORRECT contains CORRECT: whole-word matching, last label wins
    assert parse_self_judge_verdict("options are CORRECT, PARTIAL, INCORRECT. Verdict: INCORRECT") == 0.0
    assert parse_self_judge_verdict("") is None
    assert parse_self_judge_verdict(None) is None
    assert parse_self_judge_verdict("maybe") is None


def test_self_judge_prompt_is_self_contained_and_never_disables_thinking():
    msgs = self_judge_messages("When did Ilse start?", "12 March 2022", "13 March 2022")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SELF_JUDGE_SYSTEM
    assert "/no_think" not in SELF_JUDGE_SYSTEM and "<think>" not in SELF_JUDGE_SYSTEM
    assert "<answer>CORRECT</answer>" in SELF_JUDGE_SYSTEM
    assert "13 March 2022" in msgs[1]["content"] and "12 March 2022" in msgs[1]["content"]
    assert self_judge_messages("q", "g", "")[1]["content"].endswith("Model answer: (empty)\n\nGrade the model answer.")


def test_self_judge_scores_dedups_pads_and_falls_back_on_unparseable():
    """Batches go through the policy (stubbed), rows are padded to the world size,
    duplicates are graded once, and an unparseable verdict returns None."""
    calls = []

    class _Tok:
        def batch_decode(self, responses, skip_special_tokens=True):
            return list(responses)

    def prepare(rows):
        return types.SimpleNamespace(rows=rows)

    def generate(batch, timing, phase, n, temperature):
        assert phase == "self_judge" and n == stub.self_judge_votes
        assert len(batch.rows) % 4 == 0
        calls.append(len(batch.rows))
        out = []
        extra = []
        for row in batch.rows * n:
            idx = row["extra_info"]["judge_index"]
            pred = row["prompt"][1]["content"]
            if "Model answer: 13 March" in pred:
                out.append("<think>x</think><answer>INCORRECT</answer>")
            elif "Model answer: garbled" in pred:
                out.append("<think>x</think>no tag here")
            else:
                out.append("<think>x</think><answer>CORRECT</answer>")
            extra.append({"judge_index": idx})
        return types.SimpleNamespace(
            batch={"responses": out}, non_tensor_batch={"extra_info": np.array(extra, dtype=object)},
        )

    stub = types.SimpleNamespace(
        verification_temperature=0.6, qprop_verification_batch_size=64, self_judge_votes=1,
        actor_rollout_wg=types.SimpleNamespace(world_size=4), tokenizer=_Tok(),
        _prepare_solving_batch_from_data=prepare, _generate_role_trajectories=generate,
    )
    items = [
        ("When?", "12 March 2022", "12 March 2022"),
        ("When?", "12 March 2022", "13 March 2022"),
        ("Where?", "Sweden", "garbled"),
        ("When?", "12 March 2022", "12 March 2022"),  # duplicate of the first
    ]
    scores = MemSPRayTrainer._self_judge_scores(stub, items)
    assert scores == [1.0, 0.0, None, 1.0]
    assert calls == [4]  # 3 unique triples padded to a world-size multiple
    assert MemSPRayTrainer._self_judge_scores(stub, []) == []
    # several votes: ballots are averaged, unparseable ballots are dropped, all-unparseable -> None
    stub.self_judge_votes = 3
    scores = MemSPRayTrainer._self_judge_scores(stub, items)
    assert scores == [1.0, 0.0, None, 1.0]


def test_partial_verdict_score_is_configurable():
    from quarl.memsp.self_judge import parse_self_judge_verdict

    assert parse_self_judge_verdict("PARTIAL") == 0.5
    assert parse_self_judge_verdict("PARTIAL", partial_score=0.25) == 0.25
    assert parse_self_judge_verdict("CORRECT", partial_score=0.25) == 1.0
    assert parse_self_judge_verdict("INCORRECT", partial_score=0.25) == 0.0
