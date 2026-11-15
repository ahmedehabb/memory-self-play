"""Environment-composed order questions (2026-10-31, ledger 344; memsp.multi_session.order_task_env)."""
from collections import Counter

from quarl.memsp import search_proposer as sp
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer, order_env_metrics


def _row():
    return sp.build_search_proposer_row(
        window_id="w", stream_id="s", index=0, qtype="multi_hop", focus_text="[c1] Mia: hi",
        focus_header="Asking date: x", episode_id="e",
    )


def test_prompt_asks_for_two_events_not_a_question():
    msgs = sp.order_env_messages(_row()["prompt"])
    text = "".join(m["content"] for m in msgs)
    assert sp.ORDER_ENV_JSON in msgs[0]["content"]
    assert "Then write the two events." in msgs[0]["content"]
    assert '"question"' not in text
    demos = [m["content"] for m in msgs if m["role"] == "assistant"]
    assert demos[0].endswith('{"earlier": "Teodor\'s trip to Japan", "later": "his first half marathon", '
                             '"evidence_ids": ["c1", "m18"]}')
    # the searches and reasoning of the demonstrations are kept
    assert "the trip came first" in demos[0]


def test_parse_is_exact():
    assert sp.parse_order_env_json('{"earlier": "a", "later": "b", "evidence_ids": ["c1"]}') == ("ok", "a", "b", ["c1"])
    assert sp.parse_order_env_json(sp.ORDER_ENV_ABSTAIN)[0] == "abstain"
    assert sp.parse_order_env_json('{"question": "q", "answer": "a", "evidence_ids": []}')[0] == "parse"
    assert sp.parse_order_env_json('{"earlier": "a", "later": "", "evidence_ids": []}')[0] == "parse"
    assert sp.parse_order_env_json('{"earlier": "a", "later": "b", "evidence_ids": ["c1"], "x": 1}')[0] == "parse"


def test_coin_is_fair_and_gold_is_the_earlier_event():
    counts = Counter(sp.order_env_gold_index(seed) for seed in range(20000))
    assert abs(counts[0] / 20000 - 0.5) < 0.02
    for gold_index in (0, 1):
        r = sp.render_order_question("Teodor's trip to Japan", "his first half marathon", gold_index, ["Teodor"])
        assert r["options"][gold_index] == r["a"] and "trip to Japan" in r["a"]
        assert r["q"].startswith("Which came first, Teodor's")   # the name is moved to the first option
    swapped = sp.render_order_question("Teodor's trip to Japan", "his first half marathon", 1, ["Teodor"])
    assert swapped["q"] == "Which came first, Teodor's first half marathon or his trip to Japan?"
    assert swapped["a"] == "his trip to Japan" and swapped["moved_name"]


def _gate_trainer(verdicts):
    trainer = object.__new__(MemSPRayTrainer)

    def fake(specs, timing_raw):
        out = {}
        for k, spec in specs.items():
            passed = verdicts[spec["q"]]
            scores = [1.0, 1.0] if passed else ([1.0, 0.0] if passed is None else [0.0, 0.0])
            out[k] = {"passed": passed, "score": sum(scores) / 2, "samples": 2,
                      "predictions": [spec["q"][-5:]] * 2, "scores": scores}
        return out

    trainer._verify_full_history = fake
    return trainer


def test_gate_v_needs_both_orders():
    specs = {
        0: {"q": "A first?", "a": "x", "order_env": {"swapped_q": "B first?", "swapped_a": "x"}},
        1: {"q": "C first?", "a": "y", "order_env": {"swapped_q": "D first?", "swapped_a": "y"}},
        2: {"q": "E first?", "a": "z", "order_env": {"swapped_q": "F first?", "swapped_a": "z"}},
        3: {"q": "plain?", "a": "w"},
    }
    verdicts = {"A first?": True, "B first?": True, "C first?": True, "D first?": False,
                "E first?": None, "F first?": True, "plain?": True}
    out = _gate_trainer(verdicts)._verify_full_history_both_orders(specs, {})
    assert sorted(out) == [0, 1, 2, 3]
    # both orders right -> pass; an order with no right answer -> reject; a split order + a right order -> 3/4 -> pass
    assert out[0]["passed"] is True and out[1]["passed"] is False and out[2]["passed"] is True
    assert out[3]["passed"] is True and "order_permutations" not in out[3]
    assert out[1]["order_permutations"]["swapped"]["passed"] is False
    assert len(out[1]["predictions"]) == 4 and out[1]["samples"] == 4


def test_metrics_report_gold_first_rates():
    def cand(status, gold_index=None, valid=False, v=None):
        c = {"order_env": {"status": status}, "valid": valid}
        if gold_index is not None:
            c["order_env"]["gold_index"] = gold_index
        if v is not None:
            c["gates"] = {"V_full_history": {"order_permutations": v}}
        return c

    both = {"as_rendered": {"passed": True}, "swapped": {"passed": True}}
    split = {"as_rendered": {"passed": True}, "swapped": {"passed": False}}
    cands = [cand("ok", 0, True, both), cand("ok", 1, True, both), cand("ok", 0, False, split),
             cand("ok", 1, False), cand("parse"), cand("abstain"), {"qtype": "single_hop"}]
    m = order_env_metrics(cands)
    p = "memsp/question_data/order_env_"
    assert m[p + "slots"] == 6 and m[p + "rendered"] == 4 and m[p + "accepted"] == 2
    assert m[p + "gold_first_rate_attempted"] == 0.5 and m[p + "gold_first_rate_accepted"] == 0.5
    assert m[p + "parse_rate"] == 1 / 6 and m[p + "abstain_rate"] == 1 / 6
    assert m[p + "gate_v_both_orders"] == 3 and abs(m[p + "gate_v_order_disagree_rate"] - 1 / 3) < 1e-9
    assert order_env_metrics([{"qtype": "single_hop"}]) == {}


def test_adjudication_cannot_accept_an_order_question_one_order_failed():
    """Hourly review 10-31: gate V's dual-order verdict is final; adjudication still settles other multi-hop items."""
    specs = {
        0: {"q": "A first?", "a": "x", "qtype": "multi_hop", "asked_on": "d", "spans": [],
            "search_store": {"episode_id": "e"},
            "order_env": {"swapped_q": "B first?", "swapped_a": "x"}},
        1: {"q": "plain multi?", "a": "y", "qtype": "multi_hop", "asked_on": "d", "spans": [],
            "search_store": {"episode_id": "e"}},
    }
    trainer = _gate_trainer({"A first?": True, "B first?": False, "plain multi?": False})
    trainer.gate_adjudication_qtypes = ("multi_hop",)
    trainer.gate_adjudication_votes = 3
    # worst case: every adjudicator vote accepts the proposer's answer
    trainer._search_verification_responses = lambda rows, **kw: [
        (row["extra_info"]["index"], "<answer>A</answer>") for row in rows for _ in range(3)
    ]
    results = trainer._verify_full_history_both_orders(specs, {})
    trainer._adjudicate_gate_v(specs, results, {})
    assert results[0]["passed"] is False and "adjudication" not in results[0]
    assert results[1]["passed"] is True and results[1]["adjudication"]["accepted"]


def test_a_first_option_reader_is_rejected_and_an_informed_one_passes():
    """Ledger 357: the verdict pools both orders symmetrically."""
    specs = {0: {"q": "P first?", "a": "x", "order_env": {"swapped_q": "Q first?", "swapped_a": "x"}},
             1: {"q": "R first?", "a": "y", "order_env": {"swapped_q": "S first?", "swapped_a": "y"}}}
    trainer = object.__new__(MemSPRayTrainer)
    table = {"P first?": [1.0, 1.0, 1.0], "Q first?": [0.0, 0.0, 0.0],      # always picks the first option
             "R first?": [1.0, 1.0, 1.0], "S first?": [1.0, 0.0, 1.0]}      # knows the order, some position bias
    trainer._verify_full_history = lambda specs, t: {
        k: {"passed": None, "score": 0.0, "samples": 3, "predictions": ["p"] * 3, "scores": table[s["q"]]}
        for k, s in specs.items()}
    out = trainer._verify_full_history_both_orders(specs, {})
    assert out[0]["passed"] is False and out[1]["passed"] is True
