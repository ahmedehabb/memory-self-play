"""Multi-hop aggregation proposer (MXA) and the item-level gate VI (2026-10-15).

quarl/memsp/aggregate_proposer.py: stage A asks for all the things of one kind from the shown session, the
environment searches with exactly that question and session readers answer it per session, stage B composes the
list/count. quarl/memsp/list_item_gate.py: model-judged item-level verification (support, all-cited recovery,
per-hop strict part) for multi-hop gold answers. Both are bench-gated (qgen_bench_v10) and the trainer refuses
their switches until the port.
"""
import json
import re
from pathlib import Path

import pytest

from quarl.memsp import aggregate_proposer as ap
from quarl.memsp import list_item_gate as li
from quarl.memsp.live_proposer import candidate_is_explicit_abstention, parse_candidate_details
from quarl.memsp.scoring import extract_multihop_candidate_json

ROOT = Path(__file__).resolve().parents[1]


def _render(messages):
    from quarl.utils.chat_template import QuarkChatTemplate

    previous = QuarkChatTemplate.get_current_template()
    try:
        assert QuarkChatTemplate.set_template("qwen3_think")
        return QuarkChatTemplate.apply_chat_template(messages, tools=None, add_generation_prompt=True)
    finally:
        QuarkChatTemplate.set_template(previous)


def _session_spans(session="s4", n=3, ts="10:00 am on 3 May, 2023"):
    return [{"span_id": f"{session}:{k}", "session_id": session, "timestamp": ts, "text": f"Nia: turn {k}"}
            for k in range(1, n + 1)]


# ------------------------------------------------------------------------------------------------ prompts
def test_system_prompts_are_complete_and_name_the_empty_json():
    for text in (ap.aggregate_question_system(), ap.aggregate_compose_system(True), ap.aggregate_compose_system(False)):
        assert "{task}" not in text and "{{" not in text
        assert '{"question": "...", "answer": "...", "evidence_ids": ["..."]}' in text
        assert ap.NONE_JSON in text
        assert "/no_think" not in text
    assert "Reader's answer" not in ap.aggregate_compose_system(False)
    assert "reader" in ap.aggregate_compose_system(True)


def test_question_demonstrations_parse_like_live_candidates():
    """Each stage-A demonstration is a reading line and the JSON the trainer's parser accepts, citing only c-ids of
    its own shown session; no think block (the model thinks on its own, search_proposer v31)."""
    demo = ap.aggregate_question_demonstration()
    assert [m["role"] for m in demo] == ["user", "assistant"] * 2
    for user, reply in zip(demo[0::2], demo[1::2]):
        assert user["content"].endswith(ap.REMINDER)
        assert "<think>" not in reply["content"] and "<search>" not in reply["content"]
        labels = {f"c{k}": f"x:{k}" for k in range(1, 10) if f"[c{k}]" in user["content"]}
        body = extract_multihop_candidate_json(reply["content"])
        q, a, ev = parse_candidate_details(body, qtype="multi_hop", evidence_label_map=labels,
                                           require_evidence=True, min_evidence=1)
        assert q and a and ev
        assert not re.search(r"\b(19|20)\d\d\b", q), "the question is about the whole conversation, without a date"


@pytest.mark.parametrize("readers", [True, False])
def test_compose_demonstrations_obey_the_citation_contract(readers):
    demo = ap.aggregate_compose_demonstration(readers)
    assert [m["role"] for m in demo] == ["user", "assistant"] * 3
    n_abstain = 0
    for user, reply in zip(demo[0::2], demo[1::2]):
        text = user["content"]
        assert ("Reader's answer:" in text) is readers
        own = re.findall(r"\[(c\d+)\]", text)
        shown = re.findall(r"\[(m\d+)\]", text)
        body = extract_multihop_candidate_json(reply["content"])
        obj = json.loads(body)
        if not obj["question"]:
            assert candidate_is_explicit_abstention(body)
            n_abstain += 1
            continue
        assert ap.compose_contract(obj["evidence_ids"], own_labels=own, shown_labels=shown) is None
    assert n_abstain == 1


def test_demonstrations_use_only_invented_people():
    names = set()
    for message in ap.aggregate_question_demonstration() + ap.aggregate_compose_demonstration(True) \
            + ap.aggregate_compose_demonstration(False):
        names |= set(re.findall(r"\] ([A-Z][a-z]+):", message["content"]))
    assert names == {"Ilse", "Teodor"}
    raw = (ROOT / "data" / "raw" / "locomo10.json")
    if raw.exists():
        data = json.loads(raw.read_text())
        speakers = {c["conversation"][k] for c in data for k in ("speaker_a", "speaker_b")}
        assert not names & speakers


def test_question_row_layout_and_live_rendering():
    text, labels = ap.render_proposer_session(
        _session_spans(), position=4, n_sessions=6, timestamp="10:00 am on 3 May, 2023",
        previous_timestamp="10:00 am on 1 May, 2023", asking_timestamp="10:00 am on 9 May, 2023")
    header = ap.proposer_context_line(6, "10:00 am on 9 May, 2023")
    row = ap.build_aggregate_question_row(window_id="w", stream_id="c", index=3, focus_text=text, focus_header=header,
                                          focus_window=(2, 3))
    prompt = row["prompt"]
    assert [m["role"] for m in prompt] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert prompt[-1]["content"].startswith(header) and "Ask about something in turns c2 to c3" in prompt[-1]["content"]
    assert prompt[-1]["content"].endswith(ap.REMINDER)
    assert row["extra_info"]["composition_mode"] == "aggregate_question"
    assert "tools_kwargs" not in row["extra_info"], "stage A has no search tool: the environment searches"
    rendered = _render(prompt)
    assert rendered.endswith("<|im_start|>assistant\n") and "<think>" not in rendered
    assert set(labels) == {"c1", "c2", "c3"}


@pytest.mark.parametrize("readers", [True, False])
def test_compose_row_shows_own_answer_and_findings(readers):
    spans = _session_spans()
    findings = [{"timestamp": "9:00 am on 2 April, 2023", "answer": "a kite",
                 "turns": [("m7", {"text": "Nia: I flew my new kite on the hill."})]}]
    row = ap.build_aggregate_compose_row(
        window_id="w", stream_id="c", index=0, focus_header=ap.proposer_context_line(6, "10:00 am on 9 May, 2023"),
        question="What has Nia bought?", answer="a bike", cited=[("c2", spans[1])], findings=findings,
        asking_timestamp="10:00 am on 9 May, 2023", readers=readers)
    user = row["prompt"][-1]["content"]
    assert "Your question: What has Nia bought?" in user and "[c2] Nia: turn 2" in user
    assert "[m7] Nia: I flew my new kite on the hill." in user
    assert ("Reader's answer: a kite" in user) is readers
    assert "[Session of Sunday, 2 April 2023; 37 days before the asking date]" in user
    assert row["extra_info"]["composition_mode"] == ("aggregate_compose" if readers else "search_compose")
    assert _render(row["prompt"]).endswith("<|im_start|>assistant\n")


# ------------------------------------------------------------------------------------------------ env steps
def test_finding_sessions_skip_the_shown_session_and_keep_hit_order():
    hits = [{"session_id": s} for s in ("s4", "s2", "s2", "s7", "s1", "s9", "s3", "s5", "s6", "s8")]
    assert ap.finding_sessions(hits, shown_session="s4") == ["s2", "s7", "s1", "s9", "s3", "s5"]
    assert ap.finding_sessions(hits, shown_session="s4", top_hits=4) == ["s2", "s7"]
    assert ap.finding_sessions(hits, shown_session="s4", max_sessions=2) == ["s2", "s7"]
    assert ap.finding_sessions([], shown_session="s4") == []


def test_reader_commitment_and_session_finding():
    for none in (None, "", "Unknown", "unknown.", "None", "Not mentioned", "The information is insufficient"):
        assert not ap.reader_found_answer(none), none
    assert ap.reader_found_answer("a red kite") and ap.reader_found_answer("the none-stop ferry")
    assert not ap.reader_found_answer("Unknown - the session does not say")  # the template's word leads the answer
    assert ap.session_finding(["a kite", "a kite"]) == "a kite"
    assert ap.session_finding(["a kite", "Unknown"]) is None  # both samples must commit (READER_SAMPLES = 2)
    assert ap.session_finding(["a kite", "Unknown"], min_found=1) == "a kite"
    assert ap.session_finding([]) is None


def test_compose_contract():
    own, shown = ["c1", "c2", "c3"], ["m5", "m9"]
    assert ap.compose_contract(["c2", "m5"], own_labels=own, shown_labels=shown) is None
    assert ap.compose_contract(["c2", "m5", "m9"], own_labels=own, shown_labels=shown) is None
    assert ap.compose_contract(["c2", "m6"], own_labels=own, shown_labels=shown) == "unshown_citation"
    assert ap.compose_contract(["c7", "m5"], own_labels=own, shown_labels=shown) == "unknown_citation"
    assert ap.compose_contract(["x1", "m5"], own_labels=own, shown_labels=shown) == "unknown_citation"
    assert ap.compose_contract(["m5", "m9"], own_labels=own, shown_labels=shown) == "not_about_shown_session"
    assert ap.compose_contract(["c1", "c2"], own_labels=own, shown_labels=shown) == "shown_session_only"


# ------------------------------------------------------------------------------------------------ gate VI
def test_item_judge_and_support_parsing():
    assert li.parse_item_counts("<think>\n<answer>items=9 found=9 extra=0</answer>\n</think>\nok "
                                "<answer>items=3 found=2 extra=1</answer>") == (3, 2, 1)
    assert li.parse_item_counts("<answer>items=2, found=5, extra=0</answer>") == (2, 2, 0)  # found clipped
    assert li.parse_item_counts("<answer>items=0 found=0 extra=0</answer>") is None
    assert li.parse_item_counts("no verdict") is None
    assert li.parse_support_counts("<answer>items=2 supported=1</answer>") == (2, 1)
    assert li.parse_support_counts("<answer>CORRECT</answer>") is None


def test_item_gate_decision():
    full, part = (3, 3, 0), (3, 1, 0)
    ok = li.item_gate_decision((3, 3), [full, full, part], {"s1:2": [part, part, part], "s4:7": [part, full, part]})
    assert ok["passed"] is True and ok["answered_by"] is None
    assert ok["hop_recall"]["s1:2"] == pytest.approx(1 / 3)
    assert li.item_gate_decision((3, 2), [full, full, full], {})["passed"] is False  # an unsupported item
    assert li.item_gate_decision((3, 3), [full, part, part], {})["passed"] is False  # all-cited reader misses items
    assert li.item_gate_decision(None, [full, full], {})["passed"] is None  # no support verdict: inconclusive
    assert li.item_gate_decision((3, 3), [None, None], {})["passed"] is None
    alone = li.item_gate_decision((2, 2), [(2, 2, 0)] * 3, {"s1:2": [(2, 1, 0)] * 3, "s4:7": [(2, 2, 0)] * 2 + [None]})
    assert alone["passed"] is True and alone["answered_by"] == "s4:7"  # one hop recovers every item alone


def test_item_judge_messages_carry_the_case():
    msgs = li.item_judge_messages("What has Nia bought?", "a bike, a kite", "")
    assert msgs[0]["content"] == li.ITEM_JUDGE_SYSTEM
    assert "Reference answer: a bike, a kite" in msgs[1]["content"] and "Model answer: (empty)" in msgs[1]["content"]
    msgs = li.support_judge_messages("10:00 am on 9 May, 2023", "What has Nia bought?", "a bike",
                                     [("9:00 am on 2 April, 2023", "Nia: I bought a bike.")])
    assert "1. [said on Sunday, 2 April 2023] Nia: I bought a bike." in msgs[1]["content"]
    assert "Asking date: Tuesday, 9 May 2023" in msgs[1]["content"]
    assert "Ilse" in li.SUPPORT_JUDGE_SYSTEM and "Teodor" in li.ITEM_JUDGE_SYSTEM  # invented examples only


# ------------------------------------------------------------------------------------------------ switches
def test_list_share_switch_replaces_the_bench_gate_and_leaves_the_solver_reward_alone():
    """2026-10-15 port: memsp.multi_session.multihop_list_share (code default 0.0) replaced the refused
    proposer_multihop_aggregate / multihop_item_gate keys; the solver's self-judge reward is unchanged."""
    config = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert re.search(r"^\s*multihop_list_share: 0\.0\b", config, re.M)
    assert "proposer_multihop_aggregate" not in config and "multihop_item_gate" not in config
    trainer = (ROOT / "quarl" / "trainer" / "ppo" / "memsp_ray_trainer.py").read_text()
    assert "proposer_multihop_aggregate" not in trainer and 'get("multihop_item_gate"' not in trainer
    from quarl.memsp import self_judge

    assert self_judge.SELF_JUDGE_SCORES == {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


# ------------------------------------------------------------------------------------------------ round 3 (run11)
def test_round3_judge_parsers():
    assert li.parse_kind("<think>\n<answer>OPEN</answer>\n</think>\n<answer>CLOSED</answer>") is True
    assert li.parse_kind("<answer>OPEN: two kinds joined</answer>") is False
    assert li.parse_kind("no verdict") is None
    assert li.parse_completeness("<answer>COMPLETE</answer>") == (True, [])
    assert li.parse_completeness("<answer>MISSING: m12 (a tart), m40 (a pie), m12 (again)</answer>") == (False, ["m12", "m40"])
    assert li.parse_completeness("<answer>maybe</answer>") == (None, [])
    assert li.majority([True, True, False]) is True and li.majority([True, False, None]) is False
    assert li.majority([None, None]) is None


def test_round3_judge_messages_show_context_and_found_turns():
    msgs = li.support_v2_messages("10:00 am on 9 May, 2023", "What has Nia bought?", "a kite",
                                  [("9:00 am on 2 April, 2023", "Nia: I got them yesterday.", "Teo: Nice kites!")])
    user = msgs[1]["content"]
    assert msgs[0]["content"] == li.SUPPORT_JUDGE_SYSTEM_V2
    assert "1. [said on Sunday, 2 April 2023] Nia: I got them yesterday. (replying to: Teo: Nice kites!)" in user
    msgs = li.completeness_messages("10:00 am on 9 May, 2023", "What has Nia bought?", "a kite",
                                    [("9:00 am on 2 April, 2023", "Nia: I bought a kite.")],
                                    [("m7", "9:00 am on 2 May, 2023", "Nia: New bike today!")])
    assert "[m7] [said on Tuesday, 2 May 2023] Nia: New bike today!" in msgs[1]["content"]
    assert "Question: What has Nia bought?" in li.kind_judge_messages("What has Nia bought?")[1]["content"]
    for text in (li.SUPPORT_JUDGE_SYSTEM_V2, li.KIND_JUDGE_SYSTEM, li.COMPLETENESS_JUDGE_SYSTEM):
        assert set(re.findall(r"\b(Ilse|Teodor)\b", text)) <= {"Ilse", "Teodor"}


def test_extend_demonstrations_and_row():
    demo = ap.aggregate_extend_demonstration()
    assert [m["role"] for m in demo] == ["user", "assistant"] * 2
    for user, reply in zip(demo[0::2], demo[1::2]):
        own = re.findall(r"\[([cm]\d+)\]", user["content"].split(ap.EXTEND_TITLE)[0])
        found = re.findall(r"\[(m\d+)\]", user["content"].split(ap.EXTEND_TITLE)[1])
        obj = json.loads(extract_multihop_candidate_json(reply["content"]))
        assert set(own) <= set(obj["evidence_ids"])  # the cited ids are kept
        assert ap.compose_contract(obj["evidence_ids"], own_labels=[x for x in own if x.startswith("c")],
                                   shown_labels=[x for x in own + found if x.startswith("m")]) is None
    spans = _session_spans()
    row = ap.build_aggregate_extend_row(
        window_id="w", stream_id="c", index=0, focus_header=ap.proposer_context_line(6, "10:00 am on 9 May, 2023"),
        question="What has Nia bought?", answer="a bike", cited=[("c2", spans[1])],
        found_blocks=[{"timestamp": "9:00 am on 2 April, 2023", "answer": None,
                       "turns": [("m7", {"text": "Nia: I bought a kite."})]}], asking_timestamp="10:00 am on 9 May, 2023")
    user = row["prompt"][-1]["content"]
    assert ap.EXTEND_TITLE in user and "[m7] Nia: I bought a kite." in user and "Reader's answer" not in user
    assert row["extra_info"]["composition_mode"] == "aggregate_extend" and "tools_kwargs" not in row["extra_info"]
    assert _render(row["prompt"]).endswith("<|im_start|>assistant\n")
