import os
import pytest
from quarl.utils.chat_template import QuarkChatTemplate


MINISTRAL_SNAPSHOT = (
    os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/"
    "hf_home/hub/models--mistralai--Ministral-3-3B-Instruct-2512/snapshots/"
    "b35d4dfe56c142746f54dbd64f579faab2744308"
)


def test_ministral3_think_rendering_single_and_multiturn():
    prev = QuarkChatTemplate.get_current_template()
    try:
        assert QuarkChatTemplate.set_template("ministral3_think")
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Demo Q"},
            {"role": "assistant", "content": "Demo A"},
            {"role": "user", "content": "Real Q"},
        ]
        rendered = QuarkChatTemplate.apply_chat_template(
            msgs, add_generation_prompt=True
        )
        expected = (
            "[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
            "[INST]Demo Q[/INST]Demo A</s>"
            "[INST]Real Q[/INST]"
        )
        assert rendered == expected
    finally:
        QuarkChatTemplate.set_template(prev)


@pytest.mark.skipif(
    not os.path.isdir(MINISTRAL_SNAPSHOT),
    reason="Local Ministral-3-3B snapshot not present",
)
def test_ministral3_matches_hf_jinja_template():
    from jinja2 import Template

    jinja_path = os.path.join(MINISTRAL_SNAPSHOT, "chat_template.jinja")
    tmpl = Template(open(jinja_path).read())

    prev = QuarkChatTemplate.get_current_template()
    try:
        assert QuarkChatTemplate.set_template("ministral3_think")
        msgs = [
            {"role": "system", "content": "System instructions."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]
        ours = "<s>" + QuarkChatTemplate.apply_chat_template(
            msgs, add_generation_prompt=True
        )
        hf = tmpl.render(
            messages=msgs,
            bos_token="<s>",
            eos_token="</s>",
            add_generation_prompt=True,
        )
        assert ours == hf
    finally:
        QuarkChatTemplate.set_template(prev)
