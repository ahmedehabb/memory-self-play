from quarl.utils.chat_template import QuarkChatTemplate


def test_tool_continuation_has_exactly_one_assistant_marker():
    previous = QuarkChatTemplate.get_current_template()
    try:
        QuarkChatTemplate.set_template("qwen3_think")
        history = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "<search>query</search>"},
            {"role": "tool", "content": '{"result": "evidence"}'},
        ]
        open_turn = QuarkChatTemplate.apply_chat_template(
            history, add_generation_prompt=True
        )
        completed = QuarkChatTemplate.apply_chat_template(
            [*history, {"role": "assistant", "content": "Evidence check."}]
        )
        marker = QuarkChatTemplate.assist_prefix
        assert open_turn.endswith("</information>\n\n")
        assert completed == open_turn + "Evidence check."
        assert completed.count(marker) == 1
        assert "<|im_start|>user\n<information>" not in completed
        assert "<think>" not in open_turn.split("</information>", 1)[1]
    finally:
        QuarkChatTemplate.set_template(previous)


def test_qwen3_think_closes_earlier_assistant_turns_like_qwen3():
    """2026-10-09: an assistant turn that a new user turn follows is closed with <|im_end|>\\n exactly as Qwen3's own
    chat template does (a demonstration's answer used to run straight into <|im_start|>user); the generation prompt
    opens the assistant turn with nothing pre-filled; a tool observation still continues the same assistant turn."""
    import os

    os.environ["QUARK_SEARCH_CHAT_TEMPLATE"] = "qwen3_think"
    from quarl.utils.chat_template import QuarkChatTemplate as Q

    assert Q.set_template("qwen3_think")
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "DEMO"},
        {"role": "assistant", "content": 'reading\n{"question": "Q"}'},
        {"role": "user", "content": "REAL"},
    ]
    text = Q.apply_chat_template(msgs, tools=None, add_generation_prompt=True)
    assert text == (
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nDEMO<|im_end|>\n<|im_start|>assistant\n"
        'reading\n{"question": "Q"}<|im_end|>\n<|im_start|>user\nREAL<|im_end|>\n<|im_start|>assistant\n'
    )
    # the last assistant message (being generated / continued) stays open
    assert not Q.apply_chat_template(msgs[:3], tools=None, add_generation_prompt=False).endswith("<|im_end|>\n")
