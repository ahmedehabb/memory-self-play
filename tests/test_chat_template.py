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
        assert open_turn.endswith(marker)
        assert completed == open_turn + "Evidence check."
        assert not completed.endswith(marker + marker + "Evidence check.")
        assert "<think>" not in open_turn[len(open_turn) - len(marker):]
    finally:
        QuarkChatTemplate.set_template(previous)
