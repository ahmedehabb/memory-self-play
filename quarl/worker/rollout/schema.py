import json
import random
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
from pydantic import BaseModel
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin
from verl.tools.schemas import OpenAIFunctionToolCall, OpenAIFunctionToolSchema
from verl.utils.model import compute_position_id_with_mask
from verl.workers.rollout.schemas import BASE_CHAT_HISTORY, AsyncRolloutRequest, Message

from quarl.utils.chat_template import QuarkChatTemplate as QSCT
from quarl.utils.data_utils import remove_prefix


class QuarkAsyncRolloutRequest(AsyncRolloutRequest):
    ground_truth: Optional[dict] = None
    timing_info: Optional[Dict[str, float]] = None
    last_generation_output: Optional[Dict[str, Any]] = None
    # 2026-10-12: writer rows carry the memory store's state (quarl.memsp.writer_env);
    # a rejected transaction is answered with loss-masked feedback and one retry.
    writer_env: Optional[Dict[str, Any]] = None
    writer_env_log: Optional[list] = None
    # 2026-10-12: per-row sampling overrides ({"temperature": t}), so rows that must be
    # sampled differently (validation and training streams of one writer pass) share a call.
    row_sampling: Optional[Dict[str, Any]] = None
    # 2026-10-16: tool calls the rollout executed for this row, by tool name (calls to a
    # tool the row does not bind are answered with an error and not counted). Metrics read
    # this instead of re-parsing the decoded text.
    executed_tool_calls: Optional[Dict[str, int]] = None

    def _update_input_ids(
        self,
        processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin],
        new_input_ids: torch.Tensor,
        attention_mask: bool,
        loss_mask: bool,
        new_multi_modal_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Append tokens on the request tensor's device.

        Message-tokenization APIs return CPU tensors.  Tool-less structured
        rows now intentionally retain trainer tensors on CUDA, so every later
        assistant/user append must normalize devices before concatenation.
        """
        new_input_ids = new_input_ids.to(self.input_ids.device)
        if new_multi_modal_inputs and "token_type_ids" in new_multi_modal_inputs:
            # Gemma3Processor emits per-turn text `token_type_ids` of shape
            # (1, turn_len) in multi_modal_inputs; upstream verl cats
            # multi_modal_inputs along dim=0 (for image patches), crashing on
            # 2+ tool turns. Drop text-only token_type_ids here.
            new_multi_modal_inputs = {k: v for k, v in new_multi_modal_inputs.items() if k != "token_type_ids"}
        super()._update_input_ids(
            processing_class,
            new_input_ids,
            attention_mask,
            loss_mask,
            new_multi_modal_inputs,
        )

    def get_generation_prompt(self, tokenizer: PreTrainedTokenizer) -> list[int]:
        return self.input_ids

    def _remove_generation_prompt_ids_if_present(self) -> None:
        """Reject an empty marker before the upstream ``-0`` slice."""
        if self.generation_prompt_ids.shape[-1] == 0:
            raise RuntimeError(
                "generation_prompt_ids is empty during rollout finalization; "
                "refusing to finalize without a verified assistant marker"
            )
        super()._remove_generation_prompt_ids_if_present()

    def get_generation_prompt_ids(
        self, processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin]
    ) -> List[int]:
        """
        Get the generation prompt ids for rollout engine.

        Because rollout engine(SGLang) requires the ids to be a list, we need to convert the tensor to a list.
        """

        # `generation_prompt_ids` is computed once at request construction as
        # `full_with_prompt_ids[len(full_without_prompt_ids):]` against the
        # UNTRUNCATED message token count (verl AsyncRolloutRequest model
        # validator). When the dataset pipeline has already left-truncated
        # `input_ids` to `max_prompt_length` before this request was built --
        # routine for the qproposer's whole-session prompts, and possible for
        # any role once memory grows large enough -- that stored length can
        # exceed `input_ids.shape[-1]`, making `generation_prompt_ids` empty.
        # `input_ids[..., -0:]` then slices from index 0 (the whole tensor,
        # since -0 == 0), not "the empty tail", corrupting the shape compare
        # below with a `torch.Tensor` size mismatch. There is no reliable
        # assistant-generation marker in this state, so abort rather than
        # generate after raw user content.
        has_generation_prompt_ids = self.generation_prompt_ids.shape[-1] > 0
        if not has_generation_prompt_ids:
            raise RuntimeError(
                "generation_prompt_ids is empty; refusing to generate without "
                "a verified assistant marker"
            )

        if has_generation_prompt_ids and self.messages[-1].role == "assistant":
            # Continuing an already-open assistant message must not create a
            # second assistant turn.
            if self.input_ids[..., -self.generation_prompt_ids.shape[-1] :].eq(self.generation_prompt_ids).all():
                self.input_ids = self.input_ids[..., : -self.generation_prompt_ids.shape[-1]]

        generation_prompt_ids = (
            None
            if self.input_ids[..., -self.generation_prompt_ids.shape[-1] :].eq(self.generation_prompt_ids).all()
            else self.generation_prompt_ids
        )
        # qwen3_think keeps search observations inside the original assistant
        # trajectory.  Starting a fresh assistant turn after every observation
        # re-opened Qwen's native thinking protocol and caused a second think
        # block.  Inline continuations resume immediately after </information>.
        continuing_after_tool = (
            self.messages[-1].role in {"tool", "function"}
            and QSCT.continue_after_tool
        )
        if (
            generation_prompt_ids is not None
            and self.messages[-1].role != "assistant"
            and not continuing_after_tool
        ):
            self._update_input_ids(processing_class, generation_prompt_ids, attention_mask=True, loss_mask=False)

        if self.use_inference_chat_template:
            messages = [msg.model_dump() for msg in self.messages]
            tools = [tool.model_dump() for tool in self.tool_schemas] if self.tool_schemas else None
            generation_prompt_ids = self._handle_apply_chat_template(
                processing_class,
                messages,
                multi_modal_data=self.multi_modal_data,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
            )
            return generation_prompt_ids.squeeze(0).tolist()
        else:
            return self.input_ids.squeeze(0).tolist()

    def add_assistant_message(
        self,
        processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin],
        content: str,
        tool_calls: Optional[List[OpenAIFunctionToolCall]] = None,
    ) -> None:

        tools = [tool.model_dump() for tool in self.tool_schemas] if self.tool_schemas else None

        if self.messages[-1].role in ["tool", "assistant"]:
            content = remove_prefix(content, QSCT.assist_prefix)
            if not QSCT.add_think_after_tool and not QSCT.continue_after_tool:
                content = remove_prefix(content, QSCT.think_prefix)
            # add tool return to base_messages
            base_messages = [*BASE_CHAT_HISTORY, {"role": "tool", "content": json.dumps({"result": ""})}]
        else:
            base_messages = BASE_CHAT_HISTORY

        self.messages.append(Message(role="assistant", content=content, tool_calls=tool_calls))

        messages = [*base_messages, self.messages[-1]]

        try:
            base_prompt = processing_class.apply_chat_template(
                base_messages, tools=tools, add_generation_prompt=True, tokenize=False
            )
            raw_prompt = processing_class.apply_chat_template(
                messages, tools=tools, add_generation_prompt=False, tokenize=False
            )
        except Exception as exc:
            if "TemplateError" not in type(exc).__name__ and "alternate" not in str(exc):
                raise
            # Gemma-3's chat template rejects `role="tool"` and requires strict
            # user/assistant alternation; compute the assistant turn delta from
            # BASE_CHAT_HISTORY ([system, user] -> [system, user, assistant]).
            fallback_base = BASE_CHAT_HISTORY
            fallback_msgs = [*fallback_base, self.messages[-1]]
            base_prompt = processing_class.apply_chat_template(
                fallback_base, tools=tools, add_generation_prompt=True, tokenize=False
            )
            raw_prompt = processing_class.apply_chat_template(
                fallback_msgs, tools=tools, add_generation_prompt=False, tokenize=False
            )

        content_prompt = raw_prompt[len(base_prompt) :]

        # We don't need to pass multi_modal_data here because we don't have any multi-modal data from Engine
        # Inference, it is pure text.
        content_ids = processing_class(text=[content_prompt], return_tensors="pt")["input_ids"]

        # self._handle_apply_chat_template(
        #     processing_class, messages, multi_modal_data={}, tools=tools, add_generation_prompt=False, tokenize=True
        # )[..., base_conv_with_gen_prompt_end_pos:]

        self._update_input_ids(processing_class, content_ids, attention_mask=True, loss_mask=True)

    def add_tool_response_messages(
        self,
        processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin],
        contents: List[Union[str, Dict[str, Any]]],
    ) -> None:
        if not contents:
            return
        # Quark's Qwen/Llama chat templates wrap role="tool" messages in
        # <information>\n...</information>; templates without <information>
        # (e.g. Gemma-3) emit raw tool text, which fails writer_attempts().
        # Wrap plain tool text in <information>\n...</information> only when
        # the active chat template does not already provide <information>.
        tmpl = getattr(processing_class, "chat_template", None)
        if tmpl is None and hasattr(processing_class, "tokenizer"):
            tmpl = getattr(processing_class.tokenizer, "chat_template", None)
        if "<information>" not in str(tmpl or ""):
            wrapped = []
            for c in contents:
                if isinstance(c, dict) and "text" in c and not str(c["text"]).lstrip().startswith("<information>"):
                    nc = dict(c)
                    nc["text"] = f"<information>\n{c['text']}</information>"
                    wrapped.append(nc)
                elif hasattr(c, "text") and not str(c.text).lstrip().startswith("<information>"):
                    wrapped.append(type(c)(text=f"<information>\n{c.text}</information>"))
                elif isinstance(c, str) and not c.lstrip().startswith("<information>"):
                    wrapped.append(f"<information>\n{c}</information>")
                else:
                    wrapped.append(c)
            contents = wrapped
        super().add_tool_response_messages(processing_class, contents)

    def add_environment_turn(
        self,
        processing_class: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin],
        content: str,
    ) -> None:
        """Close the open assistant turn and add ``content`` as a new user message (loss-masked).

        2026-10-17 (memsp.writer_feedback_turn=new_turn): the memory store's answer to a
        writer transaction. The next generation opens a fresh assistant turn through the
        ordinary generation prompt (``get_generation_prompt_ids``, as after any user
        message), so the model starts its follow-up the way the template starts every
        reply; nothing is prefilled. The tokens equal the full rendering of the messages.
        """
        if not self.messages or self.messages[-1].role != "assistant":
            raise ValueError("an environment turn follows an assistant message")
        text = QSCT.environment_turn(content)
        self.messages.append(Message(role="user", content=content))
        content_ids = processing_class(text=[text], return_tensors="pt")["input_ids"]
        self._update_input_ids(processing_class, content_ids, attention_mask=True, loss_mask=False)
