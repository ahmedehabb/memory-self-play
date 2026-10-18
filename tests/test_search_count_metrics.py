"""Search-count metrics count executed calls (2026-10-16).

m3 wrote its search inside an unclosed <think> in 77-87% of validation answers
("<think>... <search>q</search><information>...</information> ... </think>
<answer>"). The rollout parses each turn on its own, so the call is executed,
but the metrics re-parsed the whole decoded response with native thinking
masked, which blanks the later-closed block and the call in it:
val/solver_search_count_mean read 0.35 for a real 1.19. The metrics now read the
rollout's own record (executed_tool_calls), and a new rate measures the form.
A second bug summed exam means/rates over the ~8 exams of a step
(memsp/exam_all/solver_search_count_mean ~9).
"""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from quarl.memsp.scoring import (
    answered_search_calls,
    extract_search_queries,
    search_inside_open_thinking,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _ExamMetricAccumulator,
    _is_additive_exam_metric,
    aggregate_validation_samples,
    rollout_search_calls,
)
from quarl.worker.rollout.sglang_rollout import (
    QuarkSearchDetector,
    QuarkSGLangRollout,
    executed_tool_calls_column,
    record_executed_tool_calls,
)
from test_memsp_reward_sanity import _StubTokenizer, _dp, _trainer_stub

INFO = (
    '<information>{"result": [{"id": "m2", "fact": "Caroline went to an LGBTQ support '
    'group yesterday"}]}</information>'
)
QUERY = "Caroline LGBTQ support group"
# m3 s30 validation form: the call sits in the open think, which closes after the result.
TURN_ONE = f"<think>\nThe user asks when Caroline went. Let me start by searching.\n\n<search>{QUERY}</search>"
TURN_TWO = "\n\nThe entry says yesterday, recorded on 8 May 2023.\n</think>\n\n<answer>7 May 2023</answer>"
IN_THINK = TURN_ONE + INFO + TURN_TWO
CLOSED = f"<think>\nI should search.\n</think>\n\n<search>{QUERY}</search>{INFO}\n\n<answer>7 May 2023</answer>"


# ---------------------------------------------------------------- text helpers
def test_a_call_inside_an_open_think_is_answered_but_the_masked_parse_drops_it():
    assert extract_search_queries(IN_THINK) == []            # the old metric's blind spot
    assert answered_search_calls(IN_THINK) == 1
    assert search_inside_open_thinking(IN_THINK) is True
    assert extract_search_queries(CLOSED) == [QUERY]
    assert answered_search_calls(CLOSED) == 1
    assert search_inside_open_thinking(CLOSED) is False


def test_mentions_unanswered_and_malformed_calls_are_not_counted():
    mention = "<think>I could use <search>x</search> tags.</think><answer>Paris</answer>"
    assert answered_search_calls(mention) == 0 and not search_inside_open_thinking(mention)
    malformed = f"<search>Alice</search</search>{INFO}<answer>Paris</answer>"
    assert answered_search_calls(malformed) == 0
    assert answered_search_calls("<answer>Paris</answer>") == 0
    both = TURN_ONE + INFO + "\n</think>\n<search>Caroline counseling</search>" + INFO + "<answer>x</answer>"
    assert answered_search_calls(both) == 2 and search_inside_open_thinking(both)


def test_the_live_parser_executes_a_call_written_inside_an_open_think():
    detector = QuarkSearchDetector()
    parsed = []
    detector.parse_base_json = lambda call, _tools: parsed.append(call) or []
    assert detector.has_tool_call(TURN_ONE) is True
    detector.detect_and_parse(TURN_ONE, tools=[])
    assert parsed[0]["arguments"]["query_list"] == [QUERY]


# ---------------------------------------------------------------- rollout record
class _Parser:
    """The real QuarkSearchDetector behind the parser interface the rollout loop uses."""

    def __init__(self):
        from sglang.srt.function_call.core_types import ToolCallItem

        self.detector = QuarkSearchDetector()
        self.detector.parse_base_json = lambda call, _tools: [ToolCallItem(
            name=call["name"], parameters=json.dumps(call["arguments"]), tool_index=0)]

    def has_tool_call(self, text):
        return self.detector.has_tool_call(text)

    def parse_non_stream(self, text):
        result = self.detector.detect_and_parse(text, tools=[])
        return result.normal_text, result.calls


class _SearchTool:
    def __init__(self):
        self.queries = []

    async def execute(self, _request_id, arguments, **_kwargs):
        self.queries.extend(arguments["query_list"])
        return SimpleNamespace(text=INFO), 0.0, {}

    async def calc_reward(self, _request_id, **_kwargs):
        return 0.0

    async def release(self, _request_id, **_kwargs):
        return None


def _run_rollout(turns, tools_kwargs):
    from verl.workers.rollout.schemas import AsyncRolloutRequestStateEnum

    outputs = iter(turns)

    async def engine_call(_req, _sampling_params, image_data=None):
        return {"text": next(outputs), "meta_info": {"finish_reason": {"type": "stop"}}}

    async def pending(_req):
        return None

    tool = _SearchTool()
    rollout = object.__new__(QuarkSGLangRollout)
    rollout._tp_rank = 0
    rollout.sampling_params = {"temperature": 1.0, "max_new_tokens": 4096}
    rollout.config = SimpleNamespace(
        response_length=4096, max_model_len=32768,
        multi_turn=SimpleNamespace(max_assistant_turns=4, max_user_turns=1),
    )
    rollout._function_call_parser = _Parser()
    rollout.interaction_map, rollout._tool_map = {}, {"search": tool}
    rollout.processing_class = None
    rollout._handle_pending_state, rollout._handle_engine_call = pending, engine_call
    messages = []
    request = SimpleNamespace(
        state=AsyncRolloutRequestStateEnum.PENDING, tools_kwargs=tools_kwargs, interaction_kwargs={},
        multi_modal_data=None, writer_env=None, row_sampling=None, messages=messages,
        request_id="r1", input_ids=[0] * 8, executed_tool_calls=None,
        get_generation_prompt_ids=lambda _processing_class: [1, 2, 3],
        add_assistant_message=lambda _pc, content, tool_calls=None: messages.append(
            SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)),
        add_tool_response_messages=lambda _pc, contents: messages.extend(
            SimpleNamespace(role="tool", content=c.text, tool_calls=None) for c in contents),
        update_metrics=lambda *_args: None,
        finalize=lambda *_args, **_kwargs: None,
    )
    asyncio.run(rollout._async_rollout_a_request(request, do_sample=True))
    return request, tool


def test_the_rollout_records_the_call_it_executed_inside_an_open_think():
    request, tool = _run_rollout(
        [TURN_ONE, TURN_TWO],
        {"search": {"create_kwargs": {"data_source": "memory"}, "execute_kwargs": {}}},
    )
    assert tool.queries == [QUERY]
    assert request.executed_tool_calls == {"search": 1}
    column = executed_tool_calls_column([request, SimpleNamespace(executed_tool_calls=None)])
    assert column.dtype == object and list(column) == [{"search": 1}, {}]


def test_a_call_to_a_tool_the_row_does_not_bind_is_not_counted():
    request = SimpleNamespace(tools_kwargs={"search": {}}, executed_tool_calls={"search": 2})
    calls = [SimpleNamespace(function=SimpleNamespace(name=name)) for name in ("search", "lookup")]
    record_executed_tool_calls(request, calls)
    assert request.executed_tool_calls == {"search": 3}
    unbound, _ = _run_rollout([TURN_ONE, TURN_TWO], {})     # e.g. a fixed-memory solver row
    assert unbound.executed_tool_calls == {}


# ---------------------------------------------------------------- trainer metrics
def test_rollout_search_calls_prefers_the_rollout_record_over_the_text():
    texts = [IN_THINK, CLOSED, "<answer>x</answer>"]
    batch = SimpleNamespace(non_tensor_batch={"executed_tool_calls": np.array(
        [{"search": 2}, {"search": 1}, {}], dtype=object)})
    assert rollout_search_calls(batch, texts) == [2, 1, 0]
    assert rollout_search_calls(SimpleNamespace(non_tensor_batch={}), texts) == [1, 1, 0]
    assert rollout_search_calls(None, texts) == [1, 1, 0]


def _training_metrics(texts, column=None):
    stub = _trainer_stub()
    stub.tokenizer = _StubTokenizer(texts)
    non_tensors = {"extra_info": np.array(
        [{"answer": "7 May 2023", "qtype": "temporal", "writer_idx": 0, "q_idx": k}
         for k in range(len(texts))], dtype=object)}
    if column is not None:
        non_tensors["executed_tool_calls"] = np.array(column, dtype=object)
    solver_batch = _dp((len(texts), 4), non_tensor_batch=non_tensors)
    rec = {"n_tokens": 10, "budget": 512, "entries": [{"fact": "x"}], "overflow": False}
    _, _, metrics, _ = MemSPRayTrainer._compute_memsp_rewards(
        stub, _dp((1, 4)), solver_batch, [rec], [[1] * len(texts)],
        [[{"kind": "new", "qtype": "temporal"} for _ in texts]],
    )
    return metrics, solver_batch.non_tensor_batch["extra_info"]


def test_training_search_count_reads_executed_calls_and_logs_the_open_think_rate():
    metrics, extras = _training_metrics([IN_THINK, CLOSED], column=[{"search": 1}, {"search": 2}])
    assert metrics["memsp/solver_search_count_mean"] == pytest.approx(1.5)
    assert metrics["memsp/solver_search_in_open_think_rate"] == pytest.approx(0.5)
    assert [e["solver_executed_search_calls"] for e in extras] == [1, 2]
    assert [e["solver_search_in_open_think"] for e in extras] == [True, False]
    # the answer after an in-think call is scored like any other (unchanged)
    assert [e["solver_raw_answer_reward"] for e in extras] == [1.0, 1.0]
    fallback, _ = _training_metrics([IN_THINK, CLOSED])
    assert fallback["memsp/solver_search_count_mean"] == pytest.approx(1.0)


def test_exam_means_and_rates_are_population_weighted_not_summed():
    for key in ("memsp/solver_search_count_mean", "qprop/multihop_search_count_mean",
                "qprop/reject_gate_U_rate", "qprop/funnel/reject_gate_U_rate_multi_hop",
                "qprop/selection_excluded_coverage_target_rate", "memsp/attr_success_rate"):
        assert not _is_additive_exam_metric(key), key
    for key in ("qprop/reject_gate_U", "qprop/funnel/reject_gate_U_count_multi_hop",
                "memsp/solver_n_temporal", "qprop/funnel/valid_count_temporal",
                "memsp/ops_failed_budget", "qprop/selection_excluded_coverage_target"):
        assert _is_additive_exam_metric(key), key
    total = _ExamMetricAccumulator()
    for rows, mean, rate, rejected in ((2, 1.0, 0.25, 1), (6, 2.0, 0.5, 2)):
        exam = _ExamMetricAccumulator()
        exam.add_exam(
            "checkpoint",
            reward_metrics={"memsp/solver_search_count_mean": mean},
            qprop_metrics={"qprop/reject_gate_U_rate": rate, "qprop/reject_gate_U": rejected},
            solver_rows=rows, writer_rows=1, questions=[{}] * rows,
            candidates=[{"qtype": "temporal"}] * 4,
        )
        total.merge(exam)
    metrics = total.metrics()
    assert metrics["memsp/exam_all/solver_search_count_mean"] == pytest.approx((2 * 1.0 + 6 * 2.0) / 8)
    assert metrics["memsp/exam_all/qprop/reject_gate_U_rate"] == pytest.approx(0.375)
    assert metrics["memsp/exam_all/qprop/reject_gate_U"] == 3


# ---------------------------------------------------------------- validation
def test_validation_counts_executed_searches_and_reports_the_open_think_share(tmp_path):
    from test_validation_merged_passes import _fake_trainer

    trainer = _fake_trainer(tmp_path, merged=True)
    plain_generate = trainer._generate_solver_trajectories

    def generate(batch, timing, rollout_n=1, do_sample=False, temperature=0.0):
        out = plain_generate(batch, timing, rollout_n=rollout_n, do_sample=do_sample,
                             temperature=temperature)
        responses, column = [], []
        for k, extra in enumerate(out.non_tensor_batch["extra_info"]):
            answer = f"<answer>{extra['answer']}</answer>"
            if k % 2 == 0:   # m3 form: one call inside the open think
                responses.append(TURN_ONE + INFO + "\n</think>\n" + answer)
                column.append({"search": 1})
            else:            # two calls after a closed think
                responses.append("<think>ok</think><search>a b</search>" + INFO
                                 + "<search>c d</search>" + INFO + answer)
                column.append({"search": 2})
        out.batch["responses"] = responses
        out.non_tensor_batch["executed_tool_calls"] = np.array(column, dtype=object)
        return out

    trainer._generate_solver_trajectories = generate
    result = trainer._validation_round(train_monitor=False, reference_budget=False)
    assert result["val/solver_search_count_mean"] == pytest.approx(1.5)
    assert result["val/solver_search_in_open_think_rate"] == pytest.approx(0.5)
    records = [json.loads(line) for line in
               (tmp_path / "run" / "val" / "step_0010.jsonl").read_text().splitlines()]
    # two samples per question (validation_solver_samples=2): one of each form
    assert {r["executed_search_calls"] for r in records} == {1.5}
    assert {r["search_in_open_think"] for r in records} == {0.5}


def test_sample_aggregation_averages_the_new_per_sample_fields():
    samples = [
        {"score_canonical": 1.0, "prediction": "a", "executed_search_calls": 1.0, "search_in_open_think": 1.0},
        {"score_canonical": 0.0, "prediction": "b", "executed_search_calls": 2.0, "search_in_open_think": 0.0},
    ]
    record = aggregate_validation_samples(samples)
    assert record["executed_search_calls"] == pytest.approx(1.5)
    assert record["search_in_open_think"] == pytest.approx(0.5)
