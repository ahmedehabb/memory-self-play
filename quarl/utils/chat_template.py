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
            # Qwen3 thinks natively once, before the first search.  A search
            # result is an environment insertion inside that SAME assistant
            # trajectory, not a fresh assistant turn: opening another native
            # turn invites a second <think> state and produced the measured
            # empty-think + orphan-</think> failures at validation step 0.
            # After </information> the model therefore continues directly in
            # plain text, then emits another <search> or its final answer.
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
            "add_think_after_tool": False,
            "continue_after_tool": True,
            "turn_end": "<|im_end|>\n",
        },
        "gemma3_think": {
            # 2026-11-22 (model-family rows): Gemma-3's own format. It has no system role: its template
            # puts the system text at the top of the first user turn, separated by a blank line
            # ("<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"), which
            # ``system_in_first_user`` reproduces. <bos> is left to the tokenizer (it adds one).
            # <think>/<search>/<answer> are plain text for Gemma, as for every non-Qwen3 template here.
            "system_prefix": "<start_of_turn>user\n",
            "assist_prefix": "<start_of_turn>model\n",
            "user_prefix": "<start_of_turn>user\n",
            "tool_prefix": "<start_of_turn>user\n",
            "bos": "",
            "eos": "<end_of_turn>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": False,
            "continue_after_tool": True,
            "turn_end": "<end_of_turn>\n",
            "system_in_first_user": True,
        },
        "ministral3_think": {
            # Ministral-3-3B-Instruct-2512 native format:
            # [SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][INST]{user}[/INST]{assistant}</s>...
            # <s> is left to the tokenizer (add_special_tokens=True prepends it).
            "system_prefix": "[SYSTEM_PROMPT]",
            "assist_prefix": "",
            "user_prefix": "[INST]",
            "tool_prefix": "[INST]",
            "bos": "",
            "eos": "</s>",
            "think_prefix": "<think>",
            "think_suffix": "</think>",
            "search_prefix": "<search>",
            "search_suffix": "</search>",
            "answer_prefix": "<answer>",
            "answer_suffix": "</answer>",
            "search_result_prefix": "\n<information>\n",
            "search_result_suffix": "</information>\n\n",
            "add_think_after_tool": False,
            "continue_after_tool": True,
            "turn_end": "</s>",
            "system_turn_end": "[/SYSTEM_PROMPT]",
            "user_turn_end": "[/INST]",
            "assist_turn_end": "</s>",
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
        # When true, a tool observation is masked environment text inside the
        # current assistant trajectory.  No new assistant header (and hence no
        # new native thinking phase) is opened after it.
        cls.continue_after_tool = config.get("continue_after_tool", False)
        # Optional turn terminator appended after system/user content. Empty for
        # every historical template (they never closed those turns); the
        # "_closed" variants use Qwen3's native "<|im_end|>\n".
        cls.turn_end = config.get("turn_end", "")
        cls.system_turn_end = config.get("system_turn_end", cls.turn_end)
        cls.user_turn_end = config.get("user_turn_end", cls.turn_end)
        cls.assist_turn_end = config.get("assist_turn_end", cls.turn_end)
        # Gemma-3: no system role; the system text opens the user turn that follows it.
        cls.system_in_first_user = config.get("system_in_first_user", False)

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
                if cls.system_in_first_user and i + 1 < len(messages) and messages[i + 1]["role"] == "user":
                    prompt += cls.user_prefix + msg["content"] + "\n\n"
                else:
                    prompt += cls.system_prefix + msg["content"] + cls.system_turn_end

            elif msg["role"] == "function":
                prompt += cls.tool_prefix + msg["content"]

            elif msg["role"] == "user":
                if cls.system_in_first_user and i > 0 and messages[i - 1]["role"] == "system":
                    prompt += msg["content"] + cls.user_turn_end
                else:
                    prompt += cls.user_prefix + msg["content"] + cls.user_turn_end

            elif msg["role"] == "assistant":
                # Most templates open a fresh assistant turn after a tool. The
                # Qwen3 one-think template instead resumes the original
                # assistant trajectory inline after the observation.
                continues_after_tool = (
                    i > 0
                    and messages[i - 1]["role"] in {"tool", "function"}
                    and cls.continue_after_tool
                )
                if not continues_after_tool and (
                    i == 0 or messages[i - 1]["role"] in {"user", "tool", "function"}
                ):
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
                # 2026-10-09: an assistant turn that a new user/system turn follows is closed like
                # Qwen3's own template does ("...<|im_end|>\n<|im_start|>user"); before, a
                # demonstration's answer ran straight into "<|im_start|>user". Only templates with
                # a turn terminator (qwen3_think) change; a tool observation still continues the
                # same assistant trajectory, and the last message (the one generated) stays open.
                if (
                    cls.assist_turn_end
                    and i + 1 < len(messages)
                    and messages[i + 1]["role"] in {"user", "system"}
                ):
                    prompt += cls.assist_turn_end

            elif msg["role"] == "tool":
                content = msg["content"]
                # verl >= 0.4.9 builds tool message content as a list of parts
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
                    )
                # 2026-10-01: the WHOLE tool object reaches the model. Before, only
                # "result" (+ two control notes) was kept and every other key the tool
                # returns -- queries_executed, queries_rejected (the report of queries it
                # did not run), previously_returned_ids_omitted, search_calls_remaining --
                # was silently dropped here. Each key is defined in the reading role's
                # system prompt. Non-JSON content is passed through unchanged.
                try:
                    result = json.loads(content)
                    result_text = (result if isinstance(result, str)
                                   else json.dumps(result, ensure_ascii=False))
                except (TypeError, ValueError):
                    result_text = str(content)
                prompt += cls.search_result_prefix + result_text + cls.search_result_suffix

            else:
                raise ValueError("no such role!!!", msg["role"])
        if (
            add_generation_prompt
            and messages[-1]["role"] in {"user", "tool", "function"}
            and not (
                messages[-1]["role"] in {"tool", "function"}
                and cls.continue_after_tool
            )
        ):
            prompt = prompt + cls.assist_prefix

        return prompt

    @classmethod
    def environment_turn(cls, content):
        """The text that closes an open assistant turn and adds ``content`` as a new user message.

        2026-10-17 (memsp.writer_feedback_turn=new_turn): the memory store's answer to a
        writer transaction becomes its own input message, as Qwen3's native multi-turn tool
        use renders a tool result (a user turn), and the follow-up is a new assistant turn.
        Derived from ``apply_chat_template`` itself, so the incremental rollout tokens equal
        the full rendering of [..., assistant, user]; the next assistant header is the
        generation prompt (added by the rollout like for any user message). Every character
        is environment text. A template without a turn terminator cannot close the turn.
        """
        if not cls.turn_end:
            raise ValueError(
                f"chat template {cls._current_template!r} does not close turns; "
                "an environment message cannot start a new turn"
            )
        head = [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]
        rendered = cls.apply_chat_template([*head, {"role": "user", "content": content}])
        return rendered[len(cls.apply_chat_template(head)):]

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
