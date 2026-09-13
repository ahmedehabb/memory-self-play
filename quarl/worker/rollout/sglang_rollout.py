import asyncio
import json
import logging
import os
import random
import re
import time
from contextlib import contextmanager
from functools import partial
from json import JSONDecodeError
from types import MethodType
from typing import Any, Dict, List, Optional, Type
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    StructureInfo,
    _GetInfoFunc,
)
from sglang.srt.function_call.ebnf_composer import EBNFComposer
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.qwen25_detector import Qwen25Detector
try:
    from sglang.srt.openai_api.protocol import Tool  # sglang <= 0.4.6
except ModuleNotFoundError:
    from sglang.srt.entrypoints.openai.protocol import Tool  # sglang >= 0.4.7
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin
from verl import DataProto
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import (
    OpenAIFunctionCallSchema,
    OpenAIFunctionParsedSchema,
    OpenAIFunctionToolCall,
)
from verl.utils.debug import GPUMemoryLogger
from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
from verl.workers.rollout.schemas import (
    AsyncRolloutRequest,
    AsyncRolloutRequestStateEnum,
    FinishReasonTypeEnum,
    Message,
)
from verl.workers.rollout.sglang_rollout.sglang_rollout import SGLangRollout
from verl.workers.rollout.sglang_rollout.utils import broadcast_pyobj

from quarl.memsp.multihop_search_proposer import (
    MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH,
    MULTIHOP_COMPOSE_FINAL,
)
from quarl.memsp.scoring import is_valid_search_query, mask_native_thinking
from quarl.utils.chat_template import QuarkChatTemplate as QSCT
from quarl.worker.rollout.schema import QuarkAsyncRolloutRequest

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


QUARK_SEARCH_DETECTOR_NAME = "quark-search"

# A multi-hop proposer remains one continuous, single-reward trajectory, but
# each turn has one legal surface form.  Guided decoding prevents an EOS after
# prose such as "I will search again" from silently ending the trajectory.
#
# 2026-09-12: the original bare-tag-only version of this regex (no <think>
# allowed at all before the forced <search>) had a real, measured cost: real
# v30a+v30b data showed 28/38 cross_time_source_contract failures (11.7% of
# ALL candidates) cited zero current-session ids -- a clean pair of two
# historical facts, current side never chosen. Added a mandatory <think>
# block before the search tag on the theory that the model needed somewhere
# to record which current fact it was choosing, or it would forget by
# COMPOSE time.
#
# 2026-09-12 (later): that specific theory is FALSIFIED by real v32a+v32b
# data. With a 20-300 char cap, 83.6% of think blocks (107/128 sampled)
# hit the length limit and got cut off mid-sentence in generic boilerplate
# ("Okay, let's tackle this step by step...") before ever naming a current
# id -- yet 100% of those same cases (107/107) still correctly cited a
# valid current id in the final answer anyway. The current session stays
# visible in the prompt for the whole trajectory, so the model can (and
# evidently does) just re-derive a fitting current fact at COMPOSE time
# regardless of whether it "committed" to one early -- the intended
# recall mechanism was never actually load-bearing. What IS real: pooled
# missing-current failures fell to 1/240 (0.4%) with this change in place,
# REAL YIELD kept climbing across v30->v31->v32 (13.8%->20.4%->25.0%, the
# best of the session), and v31 (unmodified code) also happened to show
# 0% missing-current by chance -- so causal attribution to THIS specific
# mechanism remains unproven, but the aggregate outcome with it in place
# has not regressed and REAL YIELD specifically has kept improving. Kept
# rather than reverted on that basis (removing a change coincident with
# the best results of the session, on the strength of disproving one
# specific hypothesized mechanism alone, would be overcorrecting) --  but
# fixed the one unambiguous, mechanism-independent bug: the 300-char cap
# was truncating the vast majority of think blocks mid-sentence, which is
# objectively wasteful regardless of whether the content matters. Raised
# to 20-600 so a genuine thought (even a boilerplate one) can complete.
# See program.md 2026-09-12.
MULTIHOP_SEARCH_ACTION_REGEX = (
    r"<think>[^<>]{20,600}</think><search>[^<>\r\n]{1,150}</search>"
)
MULTIHOP_FINAL_JSON_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
            "uniqueItems": True,
        },
    },
    "required": ["question", "answer", "evidence_ids"],
    "additionalProperties": False,
})


def multihop_state_sampling_params(base: dict, search_count: int) -> dict:
    """Return request-local guided decoding for one multi-hop state.

    States zero and one emit search calls; state two emits the final JSON.
    The shared sampling dictionary is never mutated, so solver and all other
    proposer rows retain their existing behavior and search budget.
    """
    params = dict(base)
    for grammar_key in ("regex", "json_schema", "ebnf", "structural_tag"):
        params.pop(grammar_key, None)
    requested = int(params.get("max_new_tokens", 1024))
    if search_count < 2:
        params["regex"] = MULTIHOP_SEARCH_ACTION_REGEX
        # 2026-09-12: was 192 (bare search tag alone), then 448 (a 300-char
        # think cap) -- real v32a+v32b data showed even 448 wasn't enough:
        # 83.6% of think blocks hit the 300-char regex ceiling and were cut
        # off mid-sentence before saying anything substantive, purely
        # because the CAP was reached, not because 448 tokens ran out (the
        # regex, not this budget, was the binding constraint at 300 chars).
        # Raised the regex's own cap to 600 chars; sized this budget with
        # matching headroom.
        params["max_new_tokens"] = min(requested, 768)
    else:
        params["json_schema"] = MULTIHOP_FINAL_JSON_SCHEMA
        params["max_new_tokens"] = min(requested, 1024)
    return params


def restore_confirmed_matched_stop(output: dict) -> dict:
    """Restore only a stop string SGLang explicitly reports it removed.

    This is transport reconstruction, not content repair: no suffix is added
    for LENGTH/EOS termination or an unknown matched stop.  In particular, do
    not require the model to have emitted the matching opening delimiter here;
    malformed model output belongs to downstream contract scoring and must not
    crash the rollout worker.

    2026-08-02: the engine does not always hand back the text with the *whole*
    matched stop string removed -- a strict prefix of it (``</`` or
    ``</search``) is sometimes left on the tail.  Appending the full delimiter
    on top of that leftover produced ``<search>q</search</search>``, which
    ``is_valid_search_query``/``search_contract_valid`` then correctly rejected:
    7-9% of every solver response across all Wave1/Wave2 arms, flat from step 0
    (transport, never learned).  Those rollouts scored zero regardless of answer
    quality, so the noise also entered the solver's GRPO advantages.  Consume a
    trailing partial prefix before re-appending so the delimiter appears exactly
    once.  This never touches well-formed output (nothing to consume) and can
    only remove characters that are themselves an incomplete copy of the
    delimiter we are about to write.
    """
    finish_reason = output.get("meta_info", {}).get("finish_reason", {}) or {}
    if finish_reason.get("type") != "stop":
        return output
    matched = finish_reason.get("matched")
    if matched not in {QSCT.search_suffix, QSCT.answer_suffix}:
        return output
    content = output.get("text", "")
    if content.endswith(matched):
        return output
    for size in range(len(matched) - 1, 0, -1):
        if content.endswith(matched[:size]):
            content = content[:-size]
            output["quark_trimmed_partial_stop"] = matched[:size]
            break
    output["text"] = content + matched
    output["quark_restored_matched_stop"] = matched
    return output


def unpad_prompt_tensors(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove left padding while preserving all three request tensors.

    AsyncRolloutRequest re-tokenizes from messages whenever *any* of these
    tensors is missing. Keep the trainer-built prompt and truncation identical
    through generation and log-prob computation. Keep a batch dimension because
    subsequent request updates concatenate 2-D token blocks.

    Each row must also own compact storage. A slice alone remains a view backed
    by the full distributed prompt batch. The async TP path pickles completed
    request objects for broadcast, and PyTorch's standard pickle reduction can
    serialize that full backing storage once per row view. A 256-record gate
    chunk therefore expanded to 728--741 GiB of host RAM in w9. ``clone``
    preserves the exact row values while severing the parent storage.
    """
    non_pad = torch.nonzero(input_ids != pad_token_id, as_tuple=False)
    if not len(non_pad):
        raise ValueError("rollout prompt contains only padding")
    start = int(non_pad[0, 0].item())
    return (
        input_ids[start:].clone().unsqueeze(0),
        attention_mask[start:].clone().unsqueeze(0),
        position_ids[..., start:].clone().unsqueeze(0),
    )


class QuarkSearchDetector(Qwen25Detector):

    def __init__(self):
        """
        Initializes the detector with necessary state variables.
        """
        super().__init__()

        print("[QuarkSearchDetector] QuarkChatTemplate._current_template =", QSCT._current_template)

        self.bosch_token = QSCT.search_prefix
        self.eosch_token = QSCT.search_suffix

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the text contains a Quark format tool call.
        """
        # print(f"[Debug SearchDetector]: check text = {text}")
        # print(f"[Debug SearchDetector]: check has_tool_call = {self.bot_token in text or self.bosch_token in text}")
        protocol_text = mask_native_thinking(text)
        return self.bot_token in protocol_text or self.bosch_token in protocol_text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        protocol_text = mask_native_thinking(text)
        non_search_results = super().detect_and_parse(text=protocol_text, tools=tools)
        # print(f"[Debug SearchDetector.detect_and_parse]: check non_search_results = {non_search_results}")

        normal_text, calls = non_search_results.normal_text, non_search_results.calls

        pattern = rf"{re.escape(self.bosch_token)}((?:(?!{re.escape(self.bosch_token)}).)*?){re.escape(self.eosch_token)}"
        match_result_list = list(re.finditer(pattern, protocol_text, re.DOTALL))
        idx = match_result_list[0].start() if match_result_list else -1
        # `protocol_text` preserves length, so the external call begins at the
        # same index in the original response. Keep native reasoning in the
        # assistant message while excluding it from tool-call detection.
        normal_text = text[:idx] if idx != -1 else text
        if self.bosch_token not in protocol_text:
            return non_search_results

        # Pair each closing tag with the nearest opening tag. This prevents a
        # literal delimiter mention in native reasoning from swallowing the
        # actual query that follows it.
        # print(f"[Debug SearchDetector.detect_and_parse]: check regex match = {match_result_list}")
        for match in match_result_list:
            match_result = match.group(1)
            # 2026-08-01: the non-greedy capture above can leak a stray
            # </search fragment (a doubled/nested closing tag) or swallow a
            # whole reasoning passage as the "query" when <search> is left
            # unclosed for a long stretch -- confirmed on ~6-11% of real
            # validation responses, present at step0, not learned. Both used
            # to still execute as a real tool call and inject real evidence.
            # Same validity rule as reward/logging (quarl.memsp.scoring) --
            # a malformed attempt must fail closed here too, not just fail
            # to earn credit later.
            if not is_valid_search_query(match_result):
                logger.warning(
                    f"[QuarkSearchDetector] rejecting malformed search query "
                    f"(stray tag fragment or implausible length): "
                    f"{match_result.strip()[:200]!r}"
                )
                continue
            try:
                match_result_jsons = json.dumps({"name": "search", "arguments": {"query_list": [match_result.strip()]}})
                parsed_call = json.loads(match_result_jsons)
                calls.extend(self.parse_base_json(parsed_call, tools))
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse JSON part: {match_result_jsons}, JSON parse error: {str(e)}")
                continue
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing for Qwen 2.5 tool calls.
        Uses base class implementation with buffering to handle partial end tokens.
        """
        # result = super().parse_streaming_increment(new_text, tools)
        result = BaseFormatDetector.parse_streaming_increment(self, new_text, tools)

        # Handle partial end tokens that are streamed character by character
        if result.normal_text:
            self._normal_text_buffer += result.normal_text

            # Check if buffer contains complete end token (without leading newline)
            end_token_without_newline = self.eot_token[1:]  # "</tool_call>"
            end_sch_token_without_newline = self.eosch_token[1:]
            if (
                end_token_without_newline in self._normal_text_buffer
                or end_sch_token_without_newline in self._normal_text_buffer
            ):
                cleaned_text = self._normal_text_buffer.replace(end_token_without_newline, "").replace(
                    end_sch_token_without_newline, ""
                )
                self._normal_text_buffer = ""
                result.normal_text = cleaned_text
            else:
                # Check if buffer might contain partial end token at the end
                partial_match_len = self._ends_with_partial_token(self._normal_text_buffer, end_token_without_newline)
                partial_sch_match_len = self._ends_with_partial_token(
                    self._normal_text_buffer, end_sch_token_without_newline
                )

                partial_match_len = max(partial_match_len, partial_sch_match_len)

                if partial_match_len:
                    # Keep potential partial match in buffer, return the rest
                    result.normal_text = self._normal_text_buffer[:-partial_match_len]
                    self._normal_text_buffer = self._normal_text_buffer[-partial_match_len:]
                else:
                    # No partial match, return all buffered text
                    result.normal_text = self._normal_text_buffer
                    self._normal_text_buffer = ""

        return result


class QuarkFunctionCallParser(FunctionCallParser):
    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        **FunctionCallParser.ToolCallParserEnum,
        QUARK_SEARCH_DETECTOR_NAME: QuarkSearchDetector,
    }


class QuarkSGLangRollout(SGLangRollout):
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Forward an optional trainer-selected grammar to SGLang.

        The upstream worker API does not accept per-call rollout kwargs, but
        DataProto metadata survives dispatch.  Reading the schema here keeps
        the constraint request-scoped instead of mutating shared sampling
        parameters that would leak into solver/qproposer generation.
        """
        json_schema = prompts.meta_info.get("json_schema")
        if json_schema is not None:
            kwargs = {**kwargs, "json_schema": json_schema}
        max_new_tokens = prompts.meta_info.get("max_new_tokens")
        if max_new_tokens is not None:
            kwargs = {**kwargs, "max_new_tokens": int(max_new_tokens)}
        return super().generate_sequences(prompts, **kwargs)

    async def _handle_engine_generate(self, generation_prompt_ids, sampling_params, image_data=None):
        """Honor trainer-selected per-role caps in the upstream multi-turn path.

        Upstream ``_handle_engine_generate`` unconditionally replaces
        ``sampling_params['max_new_tokens']`` with the rollout-wide response
        length. That made MemSP's writer/trainable/prefix caps no-ops whenever
        multi-turn mode was enabled (which is every production run). Preserve
        the requested cap while still enforcing both tensor and context limits.
        """
        available = self.config.max_model_len - len(generation_prompt_ids) - 1
        requested = int(
            sampling_params.get("max_new_tokens", self.config.response_length)
        )
        max_new_tokens = min(requested, self.config.response_length, available)
        if max_new_tokens < 1:
            raise ValueError(
                "no generation capacity remains: "
                f"requested={requested}, response_length={self.config.response_length}, "
                f"available={available}"
            )
        kwargs = sampling_params.copy()
        kwargs["max_new_tokens"] = max_new_tokens
        kwargs["n"] = 1
        return await self._engine.async_generate(
            input_ids=generation_prompt_ids,
            sampling_params=kwargs,
            return_logprob=False,
            image_data=image_data,
        )

    def _init_sampling_params(self, **kwargs):
        super()._init_sampling_params(**kwargs)

        deepsearch_stopwords = [QSCT.search_suffix, QSCT.answer_suffix, QSCT.user_prefix, QSCT.eos, "<|im_end|>"]

        if "stop" in self.sampling_params:
            if isinstance(self.sampling_params["stop"], list):
                self.sampling_params["stop"].extend(deepsearch_stopwords)
            elif isinstance(self.sampling_params["stop"], str):
                deepsearch_stopwords.append(self.sampling_params["stop"])
                self.sampling_params["stop"] = deepsearch_stopwords
            else:
                raise ValueError(f"""Unsupported type of stop params {self.sampling_params["stop"]}""")
        else:
            self.sampling_params["stop"] = deepsearch_stopwords

        print(f"[QuarkSGLangRollout]: check init sampling params {self.sampling_params}")

    def _initialize_tools(self, config, processing_class):
        """Initialize tools from configuration.

        Args:
            config: Configuration object containing tool-related settings,
                    specifically `config.multi_turn.tool_config_path`.
            tokenizer: The tokenizer instance used for parsing tool calls from
                       the model's generated text.

        Returns:
            tuple: A tuple containing:
                - tool_schemas (list[dict]): OpenAI-formatted JSON schemas
                  defining each tool's capabilities.
                - tool_map (dict[str, BaseTool]): A dictionary mapping tool
                  names to their executable `BaseTool` objects.
                - tool_call_parser_type (str): The identifier for the specific
                  parser type (e.g., 'json_mode', 'tool_code') used to extract
                  tool calls.
                - sgl_tools (list[sglang.srt.openai_api.protocol.Tool]): Tool
                  definitions optimized for SGLang's internal engine.
                - function_call_parser (sglang.srt.function_call_parser.FunctionCallParser):
                  The active parser instance responsible for extracting
                  structured tool calls from model outputs.
        """
        tool_schemas, tool_map, tool_call_parser_type, sgl_tools, _ = super()._initialize_tools(
            config=config, processing_class=processing_class
        )

        # quark tool call parser
        print(
            f"[QuarkSGLangRollout]: switch tool_call_parser from `{tool_call_parser_type}` to `{QUARK_SEARCH_DETECTOR_NAME}`."
        )
        tool_call_parser_type = QUARK_SEARCH_DETECTOR_NAME

        function_call_parser = QuarkFunctionCallParser(
            sgl_tools,
            tool_call_parser_type,
        )

        return (
            tool_schemas,
            tool_map,
            tool_call_parser_type,
            sgl_tools,
            function_call_parser,
        )

    async def _handle_engine_call(
        self, _req: AsyncRolloutRequest, sampling_params: dict, image_data: Optional[list[Any]] = None
    ) -> dict:
        output = await super()._handle_engine_call(_req, sampling_params, image_data=image_data)

        return restore_confirmed_matched_stop(output)

    def _preprocess_prompt_to_async_rollout_requests(self, prompts: DataProto, n: int = 1) -> list[AsyncRolloutRequest]:
        assert (
            "raw_prompt" in prompts.non_tensor_batch
        ), "need data.return_raw_chat=True, due to no official way do parse_messages"
        logger.info(
            "n is deprecated for SGLang rollout since ray ppo trainer will repeat the prompts for rollout.n times"
        )
        req_list = []
        multi_modal_data_list = prompts.non_tensor_batch.get(
            "multi_modal_data", [None] * len(prompts.non_tensor_batch["raw_prompt"])
        )

        for data_idx, (raw_prompt, multi_modal_data) in enumerate(
            zip(prompts.non_tensor_batch["raw_prompt"], multi_modal_data_list)
        ):
            if self._tool_schemas:
                # HuggingFace datasets materialize a missing dict-valued column as
                # None.  Mixed tool/no-tool batches are valid (for example an
                # empty memory next to searchable memories), so normalize every
                # row before looking up its schemas.
                tools_column = prompts.non_tensor_batch.get("tools_kwargs")
                _tools_kwargs = (tools_column[data_idx] if tools_column is not None else None) or {}
                unknown = set(_tools_kwargs) - set(self._tool_map)
                if unknown:
                    raise ValueError(f"Unknown rollout tools for row {data_idx}: {sorted(unknown)}")
                _tool_schemas = [self._tool_map[k].get_openai_tool_schema() for k in _tools_kwargs]
            else:
                _tools_kwargs = {}
                _tool_schemas = None

            if _tool_schemas:
                # Actual tool-using rows are reconstructed from messages so
                # tool schemas participate in chat-template rendering. Callers
                # must bound message content before dispatch.
                _input_ids = None
                _attention_mask = None
                _position_ids = None
            else:
                # A globally configured tool map does not mean every row uses a
                # tool. Tool-less rows must retain their exact trainer-built
                # tensor prompt and truncation.
                # Supplying position_ids is essential: the request validator
                # re-tokenizes from raw messages if any one tensor is absent.
                _input_ids, _attention_mask, _position_ids = unpad_prompt_tensors(
                    prompts.batch["input_ids"][data_idx],
                    prompts.batch["attention_mask"][data_idx],
                    prompts.batch["position_ids"][data_idx],
                    self.pad_token_id,
                )

            if self.interaction_map:
                _interaction_kwargs = prompts.non_tensor_batch["interaction_kwargs"][data_idx]
            else:
                _interaction_kwargs = {}

            if _tools_kwargs:
                ground_truth = (
                    _tools_kwargs
                    .get("search", {})
                    .get("create_kwargs", {})
                    .get("ground_truth", None)
                )
            else:
                ground_truth = None
            req = QuarkAsyncRolloutRequest(
                batch_data_id=data_idx,
                rollout_offset=0,
                request_id=str(uuid4()),
                state=AsyncRolloutRequestStateEnum.PENDING,
                messages=raw_prompt.tolist() if not isinstance(raw_prompt, list) else raw_prompt,
                multi_modal_data=multi_modal_data,
                tool_schemas=_tool_schemas,
                tools_kwargs=_tools_kwargs,
                interaction_kwargs=_interaction_kwargs,
                input_ids=_input_ids,
                prompt_ids=_input_ids,
                response_ids=None,
                attention_mask=_attention_mask,
                prompt_attention_mask=_attention_mask,
                position_ids=_position_ids,
                prompt_position_ids=_position_ids,
                response_attention_mask=None,
                response_position_ids=None,
                response_loss_mask=None,
                reward_scores={},
                max_prompt_len=self.config.prompt_length,
                max_response_len=self.config.response_length,
                max_model_len=min(self.config.max_model_len, self.config.prompt_length + self.config.response_length),
                use_inference_chat_template=self.config.multi_turn.use_inference_chat_template,
                tokenization_sanity_check_mode=self.config.multi_turn.tokenization_sanity_check_mode,
                processing_class=self.processing_class,
                ground_truth=ground_truth,
                last_generation_output=None,
            )
            error_message = f"""Request {req.request_id} has mismatched lengths:
            input_ids={req.input_ids.shape[-1]},
            attention_mask={req.attention_mask.shape[-1]},
            position_ids={req.position_ids.shape[-1]},
            loss_mask={req.loss_mask.shape[-1]}"""
            assert (
                req.input_ids.shape[-1]
                == req.attention_mask.shape[-1]
                == req.position_ids.shape[-1]
                == req.loss_mask.shape[-1]
            ), error_message
            req_list.append(req)

        return req_list

    async def _async_rollout_a_request(
        self,
        req: AsyncRolloutRequest,
        do_sample: bool = True,
        is_validate: bool = False,
        **kwargs,
    ) -> AsyncRolloutRequest:
        assert self._tp_rank == 0, "only the master process can call this function"
        # Every item in ``req_list`` is constructed independently and dispatched
        # to exactly one coroutine below.  Deep-copying it here is both
        # unnecessary and dangerous: its prompt tensors are CUDA views backed by
        # the full generation batch, so Tensor.__deepcopy__ clones that entire
        # backing storage once per in-flight request.  Gate verification can
        # contain hundreds of requests, making a nominal 250--500 MiB batch grow
        # until the GPU OOMs before generation.  Mutate the coroutine-owned
        # request in place; no other coroutine or caller reuses it.
        _req = req
        finish_reason_type = None
        output = None

        # Add timing tracking
        vllm_time = 0.0
        tool_time = 0.0
        start_time = time.time()

        current_turns = 0
        user_turns = 0
        user_turn_rewards = []
        # 2026-09-11: replaced the two corrective-retry mechanisms this
        # block used to implement (inject-and-retry when no search
        # happened; inject-and-retry when the final answer cited nothing a
        # search returned) with a genuine two-STATE rollout instead. Per
        # external review, verified against real data before acting: the
        # corrective-retry approach "bloats trajectories, lets the model
        # rehearse unsupported answers, obscures which action earned the
        # reward, teaches recovery from protocol violations instead of
        # following the protocol initially." The replacement is a control-
        # flow change, not another correction: after each real tool
        # response for a multi_hop row, inject a short, state-specific
        # instruction (MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH, then
        # MULTIHOP_COMPOSE_FINAL) UNCONDITIONALLY -- not only when
        # something went wrong -- so the model is told what to do next at
        # the moment it needs to know, rather than holding every possible
        # instruction in mind from the start. Request-local guided decoding
        # makes the two search actions and final JSON structural state
        # transitions rather than optional prompt compliance.
        #
        # 2026-09-13 CORRECTION: this used to key off bound_qtype=="multi_hop"
        # alone, on the stated assumption that solver rows never set that
        # key -- FALSE. memsp_ray_trainer.py sets bound_qtype=q["qtype"] for
        # every solver row too, so a solver row answering a multi_hop-labeled
        # gold question (training or validation) also matched, and got
        # hijacked into this proposer-only compose flow: the solver would
        # receive MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH/MULTIHOP_COMPOSE_FINAL
        # as injected user turns and get forced into MULTIHOP_FINAL_JSON_
        # SCHEMA's {"question","answer","evidence_ids"} shape on its last
        # turn instead of its own <answer>...</answer> contract -- 100%
        # contract-invalid, which is why val_f1_multi_hop has been pinned at
        # 0.0 (and val/solver_answer_contract_valid_rate correspondingly
        # depressed) in every run since this mechanism was introduced on
        # 2026-09-11. Real data: step_0000.jsonl validation rows showed all
        # 69/69 multi_hop questions with prediction=None, raw response
        # literally echoing MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH's text
        # followed by a proposer-shaped JSON object. Fixed by requiring the
        # dedicated multihop_proposer_search marker (set ONLY in
        # multihop_search_proposer.py's own row construction, never by the
        # solver's) instead of the qtype-derived, role-ambiguous bound_qtype.
        # See program.md 2026-09-13.
        _mh_create_kwargs = (
            req.tools_kwargs.get("search", {}).get("create_kwargs", {})
            if getattr(req, "tools_kwargs", None) else {}
        )
        _mh_is_multihop = bool(_mh_create_kwargs.get("multihop_proposer_search"))
        _mh_search_count = 0

        # Create request-level sampling parameters
        request_sampling_params = self.sampling_params.copy()
        if not do_sample:
            request_sampling_params.update(
                {
                    "n": 1,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    # Greedy decoding has no randomness to break a token-repeat loop
                    # (observed: writer validation rebuild looping inside an
                    # unclosed <think> block until the budget ran out, 0 ops emitted).
                    "repetition_penalty": 1.1,
                    "temperature": 0,
                    "top_p": 1,
                    "top_k": -1,
                    "ignore_eos": False,
                    "min_new_tokens": 0,
                    "max_new_tokens": self.config.response_length,
                    "skip_special_tokens": True,
                    "spaces_between_special_tokens": True,
                }
            )
        elif is_validate:
            request_sampling_params.update(
                {
                    "top_k": self.config.val_kwargs.top_k,
                    "top_p": self.config.val_kwargs.top_p,
                    "temperature": self.config.val_kwargs.temperature,
                    "n": 1,  # if validate, already repeat in ray_trainer
                }
            )

        # Update with any additional kwargs
        request_sampling_params.update(kwargs)

        while current_turns < self.config.multi_turn.max_assistant_turns:
            if _req.state == AsyncRolloutRequestStateEnum.PENDING:
                await self._handle_pending_state(_req)
                _req.state = AsyncRolloutRequestStateEnum.RUNNING
            elif _req.state == AsyncRolloutRequestStateEnum.TOOL_CALLING:
                if _req.messages[-1].tool_calls is not None:
                    parsed_tool_calls = _req.messages[-1].tool_calls

                    for tool_call in parsed_tool_calls:
                        if tool_call.function.name == "search":
                            data_source = (
                                _req.tools_kwargs.get("search", {}).get("create_kwargs", {}).get("data_source")
                            )
                            # print("[DebugSearchDataSource] data_source:", data_source)
                            tool_call.function.arguments["data_source"] = data_source
                    # Track tool execution time
                    tool_start = time.time()
                    tool_call_results = await asyncio.gather(
                        *[
                            self._tool_map[tool_call.function.name].execute(
                                _req.request_id,
                                tool_call.function.arguments,
                                **_req.tools_kwargs[tool_call.function.name].get("execute_kwargs", {}),
                            )
                            for tool_call in parsed_tool_calls
                        ]
                    )
                    tool_time += time.time() - tool_start

                    _req.add_tool_response_messages(self.processing_class, [resp for resp, _, _ in tool_call_results])
                    for tool_call, (resp, reward, metrics) in zip(parsed_tool_calls, tool_call_results):
                        _req.update_metrics(metrics, tool_call.function.name)
                    if _mh_is_multihop:
                        # 2026-09-11: unconditionally enter the COMPOSE state
                        # after a real search response -- not a correction,
                        # a normal state transition every multi_hop
                        # trajectory takes. First search -> one required
                        # coverage search; second search -> final JSON.
                        # See the module-level comment above and program.md
                        # 2026-09-11.
                        _mh_search_count += 1
                        _mh_compose_message = (
                            MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH
                            if _mh_search_count == 1
                            else MULTIHOP_COMPOSE_FINAL
                        )
                        _req.add_user_message(self.processing_class, _mh_compose_message)
                    if len(_req.input_ids) >= self.config.max_model_len:
                        finish_reason_type = FinishReasonTypeEnum.STOP
                        break
                    _req.state = AsyncRolloutRequestStateEnum.RUNNING
                else:
                    raise ValueError(f"Unexpected tool calling last message state: {_req.messages[-1]}")
            elif _req.state == AsyncRolloutRequestStateEnum.RUNNING:
                # Only continue the conversation if the prompt length is not greater than max_model_len - 1,
                # since SGLang raises an error when max_new_tokens + 1 is greater to max_model_len (the extra
                # token accounts for the EOS token).
                if len(_req.get_generation_prompt_ids(self.processing_class)) + 1 >= self.config.max_model_len:
                    finish_reason_type = FinishReasonTypeEnum.LENGTH
                    break

                # Video support is not implemented yet
                image_data = (
                    _req.multi_modal_data["image"]
                    if _req.multi_modal_data and "image" in _req.multi_modal_data
                    else None
                )
                video_data = (
                    _req.multi_modal_data["video"]
                    if _req.multi_modal_data and "video" in _req.multi_modal_data
                    else None
                )
                if video_data:
                    logger.warning(
                        "video support is not implemented yet, current length of video data is %d", len(video_data)
                    )
                # Track vLLM generation time
                vllm_start = time.time()
                turn_sampling_params = (
                    multihop_state_sampling_params(
                        request_sampling_params, _mh_search_count
                    )
                    if _mh_is_multihop
                    else request_sampling_params
                )
                output = await self._handle_engine_call(
                    _req, turn_sampling_params, image_data=image_data
                )
                vllm_time += time.time() - vllm_start

                content = output["text"]
                finish_reason_type = FinishReasonTypeEnum.from_str(output["meta_info"]["finish_reason"]["type"])
                current_turns += 1
                if finish_reason_type == FinishReasonTypeEnum.LENGTH:
                    _req.add_assistant_message(self.processing_class, content)
                    break
                else:
                    if self._function_call_parser and self._function_call_parser.has_tool_call(content):
                        finish_reason_type = FinishReasonTypeEnum.TOOL_CALL
                        _req.state = AsyncRolloutRequestStateEnum.TOOL_CALLING
                        try:
                            normed_content, tool_calls = self._function_call_parser.parse_non_stream(content)
                        except JSONDecodeError:
                            normed_content = content
                            tool_calls = []
                        except AttributeError:
                            normed_content = content
                            tool_calls = []
                        parsed_tool_calls = []
                        for tool_call in tool_calls:
                            function, has_decode_error = OpenAIFunctionCallSchema.from_openai_function_parsed_schema(
                                OpenAIFunctionParsedSchema(
                                    name=tool_call.name,
                                    arguments=tool_call.parameters,
                                )
                            )
                            # Drop the tool call if its arguments has decode error
                            if has_decode_error:
                                continue
                            parsed_tool_calls.append(
                                OpenAIFunctionToolCall(
                                    id=str(tool_call.tool_index),
                                    function=function,
                                )
                            )
                        if len(parsed_tool_calls) > 0:
                            _req.add_assistant_message(
                                self.processing_class, normed_content, tool_calls=parsed_tool_calls
                            )

                        else:
                            _req.add_assistant_message(self.processing_class, content)
                            finish_reason_type = FinishReasonTypeEnum.STOP
                            _req.state = AsyncRolloutRequestStateEnum.COMPLETED
                            break
                    else:
                        _req.add_assistant_message(
                            self.processing_class,
                            content,
                        )

                        # Multi-hop reaches this branch only in its guided
                        # final-JSON state; both preceding states are forced
                        # search calls. No corrective retry is needed.
                        if (
                            _req.interaction_kwargs
                            and self.interaction_map
                            and user_turns < self.config.multi_turn.max_user_turns
                            and current_turns < self.config.multi_turn.max_assistant_turns
                        ):
                            _req.state = AsyncRolloutRequestStateEnum.INTERACTING
                        else:
                            break
            elif _req.state == AsyncRolloutRequestStateEnum.INTERACTING:
                user_turns += 1
                messages = [{"role": x.role, "content": x.content} for x in _req.messages]

                # Get interaction by name from interaction_kwargs
                interaction_name = _req.interaction_kwargs.get(
                    "name", "gsm8k"
                )  # Default to gsm8k for backward compatibility
                if interaction_name not in self.interaction_map:
                    raise ValueError(
                        f"Interaction '{interaction_name}' not found in interaction_map. Available interactions: "
                        f"{list(self.interaction_map.keys())}"
                    )

                interaction = self.interaction_map[interaction_name]
                should_terminate_sequence, content, reward, metrics = await interaction.generate_response(
                    _req.request_id, messages, **_req.interaction_kwargs
                )
                user_turn_rewards.append(reward)
                if should_terminate_sequence:
                    finish_reason_type = FinishReasonTypeEnum.STOP
                    _req.state = AsyncRolloutRequestStateEnum.COMPLETED
                    break
                else:
                    _req.add_user_message(self.processing_class, content)
                    if len(_req.input_ids) >= self.config.max_model_len:
                        finish_reason_type = FinishReasonTypeEnum.STOP
                    else:
                        _req.state = AsyncRolloutRequestStateEnum.RUNNING

        if current_turns >= self.config.multi_turn.max_assistant_turns:
            finish_reason_type = FinishReasonTypeEnum.STOP

        # Calculate the reward for each tool
        async def calc_reward_and_release_fn(name: str, tool: BaseTool):
            reward = await tool.calc_reward(_req.request_id, **_req.tools_kwargs[name].get("calc_reward_kwargs", {}))
            await tool.release(_req.request_id, **_req.tools_kwargs[name].get("release_kwargs", {}))
            return name, reward

        tool_reward_tasks = []
        for name in _req.tools_kwargs.keys():
            tool = self._tool_map[name]
            tool_reward_tasks.append(calc_reward_and_release_fn(name, tool))
        tool_reward_scores = await asyncio.gather(*tool_reward_tasks)
        tool_reward_scores = dict(tool_reward_scores)
        all_rewards = {**tool_reward_scores, **{"user_turn_rewards": user_turn_rewards}}
        _req.finalize(self.processing_class, all_rewards, finish_reason_type)
        # Add timing information to request
        total_time = time.time() - start_time
        timing_info = {
            "vllm_time": vllm_time,
            "tool_time": tool_time,
            "total_time": total_time,
            "other_time": total_time - vllm_time - tool_time,
            "turns": current_turns,
            "tool_time_per_turn": tool_time / current_turns if current_turns > 0 else 1,
        }
        _req.timing_info = timing_info

        return _req

    @GPUMemoryLogger(role="sglang rollout", logger=logger)
    @torch.no_grad()
    def _req_level_generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generates multi-turn sequences for a batch of prompts.
        For multi-turn generation, each prompt is processed separately via
        `_req_level_generate_sequences` for better tool calling control.
        Note that in multi-turn generation, we repeat the prompts for rollout.n times in ray_trainer.
        Thus we do not need to repeat the prompts here and set the sampling parameter n to 1.
        """
        # Async rollout with tools support
        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)
        tgt_device = prompts.batch["input_ids"].device
        if self._tp_rank == 0:
            req_list = self._preprocess_prompt_to_async_rollout_requests(
                prompts,
            )
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            output_req_list = loop.run_until_complete(
                asyncio.gather(
                    *[self._async_rollout_a_request(req, do_sample, is_validate, **kwargs) for req in req_list],
                )
            )
            sorted_output_req_list = sorted(output_req_list, key=lambda x: (x.batch_data_id, x.rollout_offset))
        else:
            sorted_output_req_list = None

        dist.barrier()
        [sorted_output_req_list] = broadcast_pyobj(
            data=[sorted_output_req_list],
            rank=self._rank,
            dist_group=self._device_mesh_cpu["tp"].get_group(),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )

        # Collect timing information from all requests
        timing_info = {
            "total_vllm_time": 0.0,
            "total_tool_time": 0.0,
            "total_generation_time": 0.0,
            "avg_vllm_time": 0.0,
            "avg_tool_time": 0.0,
            "max_vllm_time": 0.0,
            "max_tool_time": 0.0,
            "avg_turns": 0.0,
            "max_turns": 0,
            "min_turns": 0,
            "num_requests": len(sorted_output_req_list) if sorted_output_req_list else 0,
        }

        if sorted_output_req_list:
            vllm_times = []
            tool_times = []
            total_times = []
            turns_list = []
            tool_time_per_turn_list = []

            print(f"length of sorted_output_req_list: {len(sorted_output_req_list)}")

            for req in sorted_output_req_list:
                if hasattr(req, "timing_info") and req.timing_info is not None:
                    vllm_times.append(req.timing_info["vllm_time"])
                    tool_times.append(req.timing_info["tool_time"])
                    total_times.append(req.timing_info["total_time"])
                    turns_list.append(req.timing_info["turns"])
                    tool_time_per_turn_list.append(req.timing_info["tool_time_per_turn"])
            if vllm_times:
                timing_info.update(
                    {
                        "total_vllm_time": sum(vllm_times),
                        "total_tool_time": sum(tool_times),
                        "total_generation_time": sum(total_times),
                        "avg_vllm_time": sum(vllm_times) / len(vllm_times),
                        "avg_tool_time": sum(tool_times) / len(tool_times),
                        "avg_tool_time_per_turn": sum(tool_time_per_turn_list) / len(tool_time_per_turn_list),
                        "max_vllm_time": max(vllm_times),
                        "max_tool_time": max(tool_times),
                    }
                )

            if turns_list:
                timing_info.update(
                    {
                        "avg_turns": sum(turns_list) / len(turns_list),
                        "max_turns": max(turns_list),
                        "min_turns": min(turns_list),
                    }
                )

        # Construct the batch data
        prompt_ids, response_ids = [], []
        prompt_attention_mask, response_attention_mask = [], []
        prompt_position_ids, response_position_ids = [], []
        prompt_loss_mask, response_loss_mask = [], []
        messages = []
        reward_scores = []
        multi_modal_inputs = []
        request_ids = []

        for req in sorted_output_req_list:
            assert req.state == AsyncRolloutRequestStateEnum.COMPLETED, f"Request {req.request_id} is not completed"
            assert (
                req.input_ids.shape[-1]
                == req.attention_mask.shape[-1]
                == req.position_ids.shape[-1]
                == req.loss_mask.shape[-1]
            ), f"""Request {req.request_id} has different length of
                {req.input_ids.shape[-1]=}, {req.attention_mask.shape[-1]=},
                {req.position_ids.shape[-1]=}, {req.loss_mask.shape[-1]=}"""
            error_message_lines = [
                f"""Request {req.request_id} has input_ids length {req.input_ids.shape[-1]}
                    greater than max_model_len {self.config.max_model_len}""",
                f"Decoded input_ids: {self.processing_class.decode(req.input_ids.squeeze(0).long())}",
                f"Decoded prompt_ids: {self.processing_class.decode(req.prompt_ids.squeeze(0).long())}",
                f"Decoded response_ids: {self.processing_class.decode(req.response_ids.squeeze(0).long())}",
                f"Messages: {req.messages}",
                f"Max model length: {req.max_model_len}",
            ]
            error_message = "\n".join(error_message_lines)
            assert req.input_ids.shape[-1] <= self.config.max_model_len, error_message

            if req.prompt_ids.shape[-1] > self.config.prompt_length:
                logger.warning(
                    f"{req.request_id=} has prompt_ids length {req.prompt_ids.shape[-1]} "
                    f"greater than max_prompt_len {self.config.prompt_length}; left truncating "
                    "the rollout tensors to the configured distributed shape"
                )
                max_prompt = self.config.prompt_length
                req.prompt_ids = req.prompt_ids[..., -max_prompt:]
                req.prompt_attention_mask = req.prompt_attention_mask[..., -max_prompt:]
                req.prompt_position_ids = req.prompt_position_ids[..., -max_prompt:]
                req.prompt_loss_mask = req.prompt_loss_mask[..., -max_prompt:]

            prompt_ids.append(req.prompt_ids.to(tgt_device).squeeze(0))
            response_ids.append(req.response_ids.to(tgt_device).squeeze(0))
            if req.response_ids.shape[-1] > self.config.response_length:
                logger.warning(
                    f"""{req.request_id=} has response_ids length {req.response_ids.shape[-1]}
                    greater than max_response_len {self.config.response_length}; truncating
                    the rollout tensors to the configured distributed shape"""
                )
                max_response = self.config.response_length
                req.response_ids = req.response_ids[..., :max_response]
                req.response_attention_mask = req.response_attention_mask[..., :max_response]
                req.response_position_ids = req.response_position_ids[..., :max_response]
                req.response_loss_mask = req.response_loss_mask[..., :max_response]
            prompt_attention_mask.append(req.prompt_attention_mask.to(tgt_device).squeeze(0))
            response_attention_mask.append(req.response_attention_mask.to(tgt_device).squeeze(0))
            prompt_position_ids.append(req.prompt_position_ids.to(tgt_device).squeeze(0))
            response_position_ids.append(req.response_position_ids.to(tgt_device).squeeze(0))
            prompt_loss_mask.append(req.prompt_loss_mask.to(tgt_device).squeeze(0))
            response_loss_mask.append(req.response_loss_mask.to(tgt_device).squeeze(0))
            messages.append({"messages": req.messages})
            reward_scores.append(req.reward_scores)
            multi_modal_inputs.append(req.multi_modal_inputs)
            request_ids.append(req.request_id)

        prompt_ids = pad_sequence(
            prompt_ids,
            batch_first=True,
            padding_value=self.pad_token_id,
            padding_side="left",
        )
        if prompt_ids.shape[-1] < self.config.prompt_length:
            prompt_ids = pad_sequence_to_length(prompt_ids, self.config.prompt_length, self.pad_token_id, left_pad=True)
        response_ids = pad_sequence(response_ids, batch_first=True, padding_value=self.pad_token_id)
        if response_ids.shape[-1] < self.config.response_length:
            response_ids = pad_sequence_to_length(response_ids, self.config.response_length, self.pad_token_id)
        prompt_attention_mask = pad_sequence(
            prompt_attention_mask,
            batch_first=True,
            padding_value=0,
            padding_side="left",
        )
        if prompt_attention_mask.shape[-1] < self.config.prompt_length:
            prompt_attention_mask = pad_sequence_to_length(
                prompt_attention_mask, self.config.prompt_length, 0, left_pad=True
            )
        response_attention_mask = pad_sequence(response_attention_mask, batch_first=True, padding_value=0)
        if response_attention_mask.shape[-1] < self.config.response_length:
            response_attention_mask = pad_sequence_to_length(response_attention_mask, self.config.response_length, 0)

        # padding prompt_position_ids
        if prompt_position_ids[0].dim() == 2:
            # if prompt_position_ids is a 2D tensor
            # e.g. from qwen2vl, prompt_position_ids.shape = (3, seq_len)
            transposed_prompt_position_ids = [p.transpose(0, 1) for p in prompt_position_ids]
            prompt_position_ids = pad_sequence(
                transposed_prompt_position_ids, batch_first=True, padding_value=0, padding_side="left"
            )
            prompt_position_ids = prompt_position_ids.transpose(1, 2)
        else:
            prompt_position_ids = pad_sequence(
                prompt_position_ids, batch_first=True, padding_value=0, padding_side="left"
            )
        if prompt_position_ids.shape[-1] < self.config.prompt_length:
            prompt_position_ids = pad_sequence_to_length(
                prompt_position_ids, self.config.prompt_length, 0, left_pad=True
            )

        # padding response_position_ids
        if response_position_ids[0].dim() == 2:
            # if response_position_ids is a 2D tensor
            # e.g. from qwen2vl, response_position_ids.shape = (3, seq_len)
            transposed_response_position_ids = [p.transpose(0, 1) for p in response_position_ids]
            response_position_ids = pad_sequence(
                transposed_response_position_ids, batch_first=True, padding_value=0, padding_side="left"
            )
            response_position_ids = response_position_ids.transpose(1, 2)
        else:
            response_position_ids = pad_sequence(response_position_ids, batch_first=True, padding_value=0)
        if response_position_ids.shape[-1] < self.config.response_length:
            response_position_ids = pad_sequence_to_length(response_position_ids, self.config.response_length, 0)

        prompt_loss_mask = pad_sequence(prompt_loss_mask, batch_first=True, padding_value=0, padding_side="left")
        if prompt_loss_mask.shape[1] < self.config.prompt_length:
            prompt_loss_mask = pad_sequence_to_length(prompt_loss_mask, self.config.prompt_length, 0, left_pad=True)
        response_loss_mask = pad_sequence(response_loss_mask, batch_first=True, padding_value=0)
        if response_loss_mask.shape[1] < self.config.response_length:
            response_loss_mask = pad_sequence_to_length(response_loss_mask, self.config.response_length, 0)

        input_ids = torch.cat((prompt_ids, response_ids), dim=-1)
        attention_mask = torch.cat((prompt_attention_mask, response_attention_mask), dim=-1)
        position_ids = torch.cat((prompt_position_ids, response_position_ids), dim=-1)

        # Construct the batch data
        batch = TensorDict(
            {
                "prompts": prompt_ids,
                "responses": response_ids,
                "response_mask": response_loss_mask,
                "input_ids": input_ids,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=len(sorted_output_req_list),
        )

        # free cache engine
        if self._engine is not None and self._tp_rank == 0:
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            loop.run_until_complete(self._engine.flush_cache())

        non_tensor_batch = {
            "messages": np.array(messages),
            "reward_scores": np.array(reward_scores),
            "request_id": np.array(request_ids),
        }

        is_multimodal = isinstance(self.processing_class, ProcessorMixin) and (
            hasattr(self.processing_class, "image_processor") or hasattr(self.model_hf_config, "vision_config")
        )

        if is_multimodal:
            non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs, dtype=object)

        result = DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
        )

        # Add timing information to meta_info
        result.meta_info.update(timing_info)

        return result
