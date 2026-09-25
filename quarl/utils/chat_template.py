import json
import os

from pydantic import BaseModel


class QuarkChatTemplate:

    TEMPLATES = {
        "default": {
            "system_prefix": "<|im_start|>system\n",
            "assist_prefix": "<|im_start|>assistant\n",
            "user_prefix": "<|im_start|>user\n",
            "tool_prefix": "<|im_start|>function\n",
            "bos": "",
            "eos": "<|im_end|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": True,  # whether to add think_prefix after tool call
        },
        "qwen2p5": {
            "system_prefix": "<|im_start|>system\n",
            "assist_prefix": "<|im_start|>assistant\n",
            "user_prefix": "<|im_start|>user\n",
            "tool_prefix": "<|im_start|>function\n",
            "bos": "",
            "eos": "<|im_end|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": True,  
        },
        "qwen3_nothink": {
            # Restored 2026-07-22 to resume the pre-existing qwen3_8b run,
            # which was launched against this key before it was replaced by
            # "qwen3_think" below. Do not use for new launches -- the
            # empty-think-prefix-injection approach was deliberately replaced
            # by native thinking + strip_leading_think() (see "qwen3_think"'s
            # own comment and program.md's mixedthinkfix history for why).
            # Kept only so a checkpoint already trained against this exact
            # template's assist_prefix distribution can resume without a
            # sudden distribution shift.
            "system_prefix": "<|im_start|>system\n",
            "assist_prefix": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "user_prefix": "<|im_start|>user\n",
            "tool_prefix": "<|im_start|>function\n",
            "bos": "",
            "eos": "<|im_end|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": True,
        },
        "qwen3_think": {
            # Qwen3 native thinking mode and native ChatML turn boundaries.
            # Search still uses this project's <search>/<information>
            # protocol, but the assistant search turn is closed, the masked
            # search result is a user turn, and generation resumes in a fresh
            # assistant turn, exactly like Qwen3's native tool-response flow.
            # The resulting
            # <think>...reasoning...</think> preamble
            # would break parse_ops()/parse_candidate()'s strict single-JSON-
            # payload contract; callers must strip it before parsing (see
            # strip_leading_think() in quarl/trainer/ppo/memsp_ray_trainer.py,
            # added 2026-07-21 specifically to unblock this template). The
            # solver's <answer>/<search> regex extraction does not need this
            # -- it already tolerates arbitrary surrounding text.
            "system_prefix": "<|im_start|>system\n",
            "assist_prefix": "<|im_start|>assistant\n",
            "user_prefix": "<|im_start|>user\n",
            "tool_prefix": "<|im_start|>function\n",
            "bos": "",
            "eos": "<|im_end|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "<|im_end|>\n<|im_start|>user\n<information>\n",
            "search_result_suffix": "</information><|im_end|>\n",
            "add_think_after_tool": True,
            "turn_end": "<|im_end|>\n",
        },
        "R-Search": {
            "system_prefix": "<|im_start|>system\n",
            "assist_prefix": "<|im_start|>assistant\n",
            "user_prefix": "<|im_start|>user\n",
            "tool_prefix": "<|im_start|>function\n",
            "bos": "",
            "eos": "<|im_end|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<observation>",
            "search_result_suffix": "</observation>\n",
            "add_think_after_tool": True,  
        },
        "llama3p1": {
            "system_prefix": "<|start_header_id|>system<|end_header_id|>\n\n",
            "assist_prefix": "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "user_prefix": "<|start_header_id|>user<|end_header_id|>\n\n",
            "tool_prefix": "<|start_header_id|>tool<|end_header_id|>\n\n",
            "bos": "<|begin_of_text|>",
            "eos": "<|eot_id|>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": True,  
        },
    }

    # The current template type is obtained from the environment variable CHAT_TEMPLATE
    _current_template = os.getenv("QUARK_SEARCH_CHAT_TEMPLATE", "default")

    @classmethod
    def set_template(cls, template_type="default"):
        if template_type in cls.TEMPLATES:
            cls._current_template = template_type
            cls._update_class_attributes()
            print(f"[QuarkChatTemplate] Switched to template: {template_type}")
            return True
        else:
            print(
                f"[QuarkChatTemplate] Template '{template_type}' not found. Available templates: {list(cls.TEMPLATES.keys())}"
            )
            return False

    @classmethod
    def _update_class_attributes(cls):
        config = cls.TEMPLATES[cls._current_template]
        cls.system_prefix = config["system_prefix"]
        cls.assist_prefix = config["assist_prefix"]
        cls.user_prefix = config["user_prefix"]
        cls.tool_prefix = config["tool_prefix"]
        cls.bos = config["bos"]
        cls.eos = config["eos"]
        cls.think_prefix = config["think_prefix"]
        cls.think_suffix = config["think_suffix"]
        cls.search_prefix = config["search_prefix"]
        cls.search_suffix = config["search_suffix"]
        cls.answer_prefix = config["answer_prefix"]
        cls.answer_suffix = config["answer_suffix"]
        cls.search_result_prefix = config["search_result_prefix"]
        cls.search_result_suffix = config["search_result_suffix"]
        cls.add_think_after_tool = config["add_think_after_tool"]
        # Optional turn terminator appended after system/user content. Empty for
        # every historical template (they never closed those turns); the
        # "_closed" variants use Qwen3's native "<|im_end|>\n".
        cls.turn_end = config.get("turn_end", "")

    @classmethod
    def get_available_templates(cls):
        return list(cls.TEMPLATES.keys())

    @classmethod
    def get_current_template(cls):
        return cls._current_template

    @classmethod
    def apply_chat_template(cls, messages, tools=None, add_generation_prompt=False, **kwargs):
        prompt = cls.bos
        messages = [message.model_dump() if isinstance(message, BaseModel) else message for message in messages]

        for i, msg in enumerate(messages):

            if msg["role"] == "system":
                prompt += cls.system_prefix + msg["content"] + cls.turn_end

            elif msg["role"] == "function":
                prompt += cls.tool_prefix + msg["content"]

            elif msg["role"] == "user":
                prompt += cls.user_prefix + msg["content"] + cls.turn_end

            elif msg["role"] == "assistant":
                # A tool response closes its turn. Runtime continuation starts
                # a fresh assistant turn via generation_prompt_ids, so static
                # histories (notably solver ICL demonstrations) must serialize
                # the same assistant marker after a tool. Omitting it made the
                # demonstration structurally different from live search and
                # failed to teach post-retrieval synthesis.
                if i == 0 or messages[i - 1]["role"] in {"user", "tool", "function"}:
                    prompt += cls.assist_prefix + msg["content"]
                else:
                    prompt += msg["content"]

                if isinstance(msg.get("tool_calls", None), list) and len(msg["tool_calls"]) > 0:
                    search_calls = [
                        tool_call
                        for tool_call in msg["tool_calls"]
                        if tool_call["function"].get("name", None) == "search"
                    ]
                    # non_search_calls = [
                    #     tool_call for tool_call in msg["tool_calls"] if not tool_call['function'].get("name", None) == "search"
                    # ]
                    for search_call in search_calls:
                        search_query = search_call["function"]["arguments"].get("query_list", "")
                        if isinstance(search_query, list):
                            search_query = "\n".join(search_query)

                        prompt += cls.search_prefix + str(search_query) + cls.search_suffix
                    # ToDO: non_search_calls not implemented

            elif msg["role"] == "tool":
                content = msg["content"]
                # verl >= 0.4.9 builds tool message content as a list of parts
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
                    )
                try:
                    result = json.loads(content)
                    if isinstance(result, dict):
                        payload = result.get("result", "")
                        # 2026-09-09: `required_next_action` (MemorySearchTool's
                        # multi_hop "issue one more search" hint) and
                        # `instruction` (its "budget exhausted, answer now"
                        # nudge after a successful last search) were computed
                        # in memory_tool.py's response dict but silently
                        # dropped here -- only the bare "result" key ever
                        # reached the model. Confirmed by direct code read this
                        # made the bound_qtype="multi_hop" second-search
                        # "force" a dead no-op: the model never saw the
                        # instruction telling it to search again. Surface both
                        # control fields, when present, appended after the
                        # result payload so they stay inside this same tool
                        # turn (extract_multihop_candidate_json/
                        # mask_native_thinking key off </information>
                        # boundaries, not internal content, so this is safe).
                        extra_notes = [
                            str(result[key])
                            for key in ("required_next_action", "instruction")
                            if result.get(key)
                        ]
                    else:
                        payload = result
                        extra_notes = []
                    # Memory search returns structured lists of hits. Preserve
                    # that structure as JSON text for the solver rather than
                    # attempting list + string concatenation.
                    result_text = (payload if isinstance(payload, str) else
                                   json.dumps(payload, ensure_ascii=False))
                    if extra_notes:
                        result_text += "\n" + "\n".join(extra_notes)
                except (TypeError, ValueError):
                    result_text = str(content)
                prompt += cls.search_result_prefix + result_text + cls.search_result_suffix

            else:
                raise ValueError("no such role!!!", msg["role"])
        if add_generation_prompt and messages[-1]["role"] in {"user", "tool", "function"}:
            prompt = prompt + cls.assist_prefix

        return prompt

QuarkChatTemplate._update_class_attributes()


class QwenChatTemplate(QuarkChatTemplate):
    system_prefix = "<｜System｜>"
    assist_prefix = "<｜Assistant｜>"
    user_prefix = "<｜User｜>"
    tool_prefix = "<｜Function｜>"
    bos = "<｜begin▁of▁sentence｜>"
    eos = "<｜end▁of▁sentence｜>"
    think_prefix = "<think>"
    think_suffix = "</think>"
    search_prefix = "<search>"
    search_suffix = "</search>"
    answer_prefix = "<answer>"
    answer_suffix = "</answer>"
    search_result_prefix = "\n<information>\n"
    search_result_suffix = "</information>\n\n"
