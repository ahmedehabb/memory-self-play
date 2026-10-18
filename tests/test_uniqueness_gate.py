"""Gate U (2026-10-13): the policy, searching the whole conversation, checks a question has one right answer."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from quarl.memsp.gate_adjudicator import build_adjudicator_row
from quarl.memsp.uniqueness_gate import (
    GATE_KEY,
    REJECT_STAGE,
    UNIQUENESS_SYSTEM,
    apply_uniqueness_verdict,
    build_uniqueness_row,
    parse_uniqueness,
    uniqueness_decision,
    uniqueness_demonstration,
    uniqueness_messages,
    uniqueness_reason,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer

ROOT = Path(__file__).resolve().parents[1]
STORE = {"episode_id": "ns::qprop_raw::ep", "store_id": "a" * 32, "revision": 2}
CITED = [("2:36 pm on 21 February, 2023", "Tara: I went surfing last Friday!")]


def test_prompt_renders_the_live_search_result_format():
    messages = uniqueness_messages("6:00 pm on 28 February, 2023", "When did Tara go surfing?",
                                   "the Friday before 21 February 2023", CITED)
    assert messages[0]["content"] == UNIQUENESS_SYSTEM
    assert "between <search> and </search>" in UNIQUENESS_SYSTEM and "up to three times" in UNIQUENESS_SYSTEM
    assert "<answer>UNIQUE</answer>" in UNIQUENESS_SYSTEM and "<answer>AMBIGUOUS: the reason</answer>" in UNIQUENESS_SYSTEM
    user = messages[-1]["content"]
    assert user.startswith("Asking date: Tuesday, 28 February 2023\nQUESTION: When did Tara go surfing?\n"
                           "REFERENCE ANSWER: the Friday before 21 February 2023\nTurns the writer cited:\n"
                           "- said on Tuesday, 21 February 2023: Tara: I went surfing last Friday!")
    assert user.endswith("Search the conversation before you decide.")
    # one demonstration exchange: the renderer's search tag, then the result as the rollout inserts it
    demo = uniqueness_demonstration()
    assert [m["role"] for m in demo] == ["user", "assistant"] and len(messages) == 4
    assistant = demo[1]["content"]
    assert assistant.startswith("<search>") and "<tool_call>" not in assistant
    block = re.search(r"\n<information>\n(.*?)</information>\n\n", assistant, re.S)
    payload = json.loads(block.group(1))
    assert set(payload) == {"result", "search_calls_remaining", "queries_executed"}
    assert payload["search_calls_remaining"] == 2 and payload["queries_executed"] == ["Ilse surfing"]
    assert len(payload["result"]) == 32  # PROPOSER_SEARCH_TOPK rows, as the raw store returns
    for row in payload["result"]:
        assert set(row) == {"id", "fact", "recorded_at", "history"} and row["history"] == []
        assert re.fullmatch(r"m[1-9]\d*", row["id"]) and len(row["recorded_at"]) == 1
    assert len({row["id"] for row in payload["result"]}) == 32
    assert assistant.rstrip().endswith("</answer>") and parse_uniqueness(assistant) is False
    assert "m83" in uniqueness_reason(assistant)


def test_prompt_uses_invented_names_only():
    data = json.load(open(ROOT / "data" / "raw" / "locomo10.json"))
    names = {c["conversation"]["speaker_a"] for c in data} | {c["conversation"]["speaker_b"] for c in data}
    text = UNIQUENESS_SYSTEM + " ".join(m["content"] for m in uniqueness_demonstration())
    assert not [n for n in names if re.search(rf"\b{re.escape(n)}\b", text)]


def test_verdicts():
    assert parse_uniqueness("<think>maybe <answer>AMBIGUOUS</answer></think>\n<answer>UNIQUE</answer>") is True
    assert parse_uniqueness("<think>x</think>\n<answer>AMBIGUOUS: m9 gives another trip</answer>") is False
    assert parse_uniqueness("<think>x</think>\nIt is fine.") is None
    assert uniqueness_reason("<answer>AMBIGUOUS: m9 gives another trip</answer>") == "m9 gives another trip"
    assert uniqueness_reason("<answer>UNIQUE</answer>") == ""
    assert uniqueness_decision([True])["passed"] is True
    assert uniqueness_decision([False, True, False], ["", "", "twice"]) == {
        "passed": False, "votes": [False, True, False], "reason": "twice"}
    assert uniqueness_decision([None, True])["passed"] is True  # unparsed votes do not count
    assert uniqueness_decision([None])["passed"] is None  # inconclusive, never a proposer failure


def test_row_reuses_the_adjudicator_search_binding():
    row = build_uniqueness_row(index=3, qtype="temporal", asked_on="6:00 pm on 28 February, 2023",
                               question="When did Tara go surfing?", answer="the Friday before 21 February 2023",
                               cited_turns=CITED, store=STORE)
    adj = build_adjudicator_row(index=3, qtype="temporal", asked_on="6:00 pm on 28 February, 2023",
                                question="When did Tara go surfing?", gold="x", gold_turns=CITED,
                                reader_answer="y", store=STORE)
    assert row["data_source"] == "memsp_gate_uniqueness" and row["ability"] == adj["ability"]
    assert row["extra_info"] == {**adj["extra_info"], "index": 3}  # same tools_kwargs, raw store, budget
    kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
    assert kwargs["episode_id"] == STORE["episode_id"] and kwargs["multihop_proposer_search"] is True
    assert row["prompt"][0]["content"] == UNIQUENESS_SYSTEM


def test_apply_verdict_rejects_ambiguous_keeps_unique_flags_missing():
    rec = {"valid": True, "gates": {}}
    apply_uniqueness_verdict(rec, {"passed": True, "votes": [True], "reason": ""})
    assert rec["valid"] and "reject_stage" not in rec and rec["gates"][GATE_KEY]["passed"] is True

    rec = {"valid": True, "gates": {}}
    verdict = {"passed": False, "votes": [False], "reason": "m83 tells of a second trip"}
    apply_uniqueness_verdict(rec, verdict)
    assert rec["valid"] is False and rec["reject_stage"] == REJECT_STAGE == "gate_U"
    assert rec["quality_rejected"] is True and rec["gates"]["U_uniqueness"]["reason"] == "m83 tells of a second trip"

    rec = {"valid": True, "gates": {}}
    apply_uniqueness_verdict(rec, {"passed": None, "votes": [None], "reason": ""})
    assert rec["valid"] is True and "reject_stage" not in rec  # the verifier failed, not the proposer
    assert rec["verification_inconclusive"] and rec["verification_inconclusive_stage"] == "gate_U"
    assert rec["selection_stage"] == "gate_U_verification_inconclusive"

    rec = {"valid": False, "reject_stage": "gate_C", "gates": {}}
    apply_uniqueness_verdict(rec, {"passed": False, "votes": [False], "reason": "x"})
    assert rec["reject_stage"] == "gate_C"  # an earlier rejection stands


def test_trainer_judges_each_accepted_candidate_once_with_search_and_pads_to_world_size():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.uniqueness_gate_votes = 1
    trainer.verification_temperature = 0.6
    trainer.qprop_verification_batch_size = 64
    trainer.actor_rollout_wg = SimpleNamespace(world_size=4)
    span = {"timestamp": "2:36 pm on 21 February, 2023", "text": "Tara: I went surfing last Friday!"}
    specs = {
        5: {"q": "When did Tara go surfing?", "a": "17 February 2023", "qtype": "temporal",
            "spans": [span], "asked_on": "6:00 pm on 28 February, 2023", "search_store": STORE},
        9: {"q": "What did Tara do last Friday?", "a": "surfing", "qtype": "single_hop",
            "spans": [span], "asked_on": "6:00 pm on 28 February, 2023", "search_store": STORE},
        11: {"q": "Which came first, surfing or the move?", "a": "the move", "qtype": "multi_hop",
             "spans": [span], "asked_on": "6:00 pm on 28 February, 2023", "search_store": STORE},
    }
    verdicts = {0: "<answer>AMBIGUOUS: m83 (15 September) tells of a second trip</answer>",
                1: "<answer>UNIQUE</answer>", 2: "no verdict"}
    seen = {}

    def generate(batch, timing, phase, n, temperature):
        seen.update(phase=phase, n=n, temperature=temperature, rows=len(batch), prompt=batch[0]["prompt"],
                    tools=batch[0]["extra_info"]["tools_kwargs"])
        extras = [row["extra_info"] for row in batch for _ in range(n)]
        texts = [verdicts.get(e["index"], "<answer>UNIQUE</answer>") for e in extras]
        return SimpleNamespace(batch={"responses": texts},
                               non_tensor_batch={"extra_info": np.asarray(extras, dtype=object)})

    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = generate
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: list(r))
    timing = {}
    out = trainer._judge_uniqueness(specs, timing)
    assert seen["phase"] == "gate_uniqueness" and seen["n"] == 1 and seen["temperature"] == 0.6
    assert seen["rows"] == 4  # 3 padded to 4; the padding row is ignored
    assert seen["prompt"][0]["content"] == UNIQUENESS_SYSTEM
    assert seen["tools"]["search"]["create_kwargs"]["episode_id"] == STORE["episode_id"]
    assert "gate_uniqueness" in timing
    assert out[5]["passed"] is False and "m83" in out[5]["reason"]
    assert out[9] == {"passed": True, "votes": [True], "reason": ""}
    assert out[11]["passed"] is None

    # the gate's effect on the candidate records, as _gate_proposals applies it
    recs = {k: {"valid": True, "gates": {}} for k in specs}
    for k in specs:
        apply_uniqueness_verdict(recs[k], out.get(k))
    assert recs[5]["valid"] is False and recs[5]["reject_stage"] == "gate_U" and recs[5]["quality_rejected"]
    assert recs[9]["valid"] is True and "reject_stage" not in recs[9]
    assert recs[11]["valid"] is True and recs[11]["verification_inconclusive_stage"] == "gate_U"


def test_gate_flow_runs_u_after_c_on_accepted_candidates_only():
    import inspect
    src = inspect.getsource(MemSPRayTrainer)
    flow = src[src.index("precomputed_correctness = ("):src.index("def finish(k):")]
    assert 'spec.get("qtype") in uniqueness_kinds' in flow
    assert '(precomputed_correctness.get(k) or {}).get("passed") is True' in flow  # gate C accepted
    assert '(precomputed_full_history.get(k) or {}).get("passed") is True' in flow  # gate V (multi-hop) accepted
    finish = src[src.index("def finish(k):"):src.index("def _verify_full_history")]
    assert finish.index('rec["reject_stage"] = "gate_C"') < finish.index("apply_uniqueness_verdict(rec, precomputed_uniqueness.get(k))")
    assert '"U_uniqueness": precomputed_uniqueness.get(k)' in finish
    assert '"qprop/reject_gate_U": rejects.get("gate_U", 0)' in src
    # the adjudicator and gate U share one generation path
    assert src.count("def _search_verification_responses") == 1
    adjudicate = src[src.index("def _adjudicate_gate_v"):src.index("def _search_verification_responses")]
    assert 'phase="gate_adjudication"' in adjudicate and "_prepare_solving_batch_from_data" not in adjudicate


def test_funnel_counts_gate_u_per_qtype():
    from quarl.trainer.ppo.memsp_ray_trainer import question_funnel_metrics
    cands = [
        {"q": "a", "a": "b", "qtype": "temporal", "valid": False, "reject_stage": "gate_U", "gates": {GATE_KEY: {}}},
        {"q": "c", "a": "d", "qtype": "temporal", "valid": True, "gates": {GATE_KEY: {}}},
        {"q": "e", "a": "f", "qtype": "single_hop", "valid": True, "gates": {GATE_KEY: {}}},
    ]
    metrics = question_funnel_metrics(cands)
    assert metrics["qprop/funnel/reject_gate_U_count"] == 1.0 and metrics["qprop/funnel/reject_gate_U_rate"] == 1 / 3
    assert metrics["qprop/funnel/reject_gate_U_count_temporal"] == 1.0
    assert metrics["qprop/funnel/reject_gate_U_rate_temporal"] == 0.5
    assert "qprop/funnel/reject_gate_U_count_single_hop" not in metrics


def test_recipe_config_and_launcher_pins():
    config = (ROOT / "quarl" / "config" / "rl_config.yaml").read_text()
    assert "uniqueness_gate_qtypes: [single_hop, temporal, multi_hop]" in config
    assert "uniqueness_gate_votes: 1" in config
    train = (ROOT / "examples" / "memsp" / "train_s4_scratch.sh").read_text()
    assert ("memsp.multi_session.uniqueness_gate_qtypes="
            "${MULTI_SESSION_UNIQUENESS_GATE_QTYPES:-[single_hop,temporal,multi_hop]}") in train
    assert "memsp.multi_session.uniqueness_gate_votes=${MULTI_SESSION_UNIQUENESS_GATE_VOTES:-1}" in train
    recipe = (ROOT / "examples" / "memsp" / "recipe_multisession.env").read_text()
    assert "MULTI_SESSION_UNIQUENESS_GATE_QTYPES=${MULTI_SESSION_UNIQUENESS_GATE_QTYPES:-[single_hop,temporal,multi_hop]}" in recipe
    assert "MULTI_SESSION_UNIQUENESS_GATE_VOTES=${MULTI_SESSION_UNIQUENESS_GATE_VOTES:-1}" in recipe
    assert "20% of hand-checked accepted questions ambiguous" in recipe  # the measured reason
