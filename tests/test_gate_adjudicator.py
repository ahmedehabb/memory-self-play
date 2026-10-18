"""v29 gate-V adjudication: the policy settles gate-V failures of selected question kinds."""
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto

from quarl.memsp.gate_adjudicator import (
    ADJUDICATOR_SYSTEM,
    NOT_SAID,
    accepts,
    adjudicator_demonstration,
    build_adjudicator_row,
    parse_verdict,
    pick_reader_answer,
)
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer


def test_verdicts_majority_and_reader_answer():
    assert parse_verdict("<think>maybe <answer>B</answer></think>\nok <answer>SAME</answer>") == "SAME"
    assert parse_verdict("<answer>answer a</answer>") == "A"
    assert parse_verdict("no tags") is None and parse_verdict("<answer>maybe</answer>") is None
    assert accepts(["A", "SAME", "B"]) and not accepts(["A", "BOTH", None])
    assert pick_reader_answer(["6 March 2023", "the Friday before 7 March", "6 March 2023"], [0.0, 1.0, 0.0]) == "6 March 2023"
    assert pick_reader_answer(["", None, ""], [0.0, 0.0, 0.0]) == NOT_SAID


def test_adjudicator_row_compares_both_answers_with_search_over_the_raw_store():
    row = build_adjudicator_row(
        index=3, qtype="temporal", asked_on="6:00 pm on 28 February, 2023",
        question="When did Tara go surfing?", gold="the Friday before 21 February 2023",
        gold_turns=[("2:36 pm on 21 February, 2023", "Tara: I went surfing last Friday!")],
        reader_answer="21 February 2023",
        store={"episode_id": "ns::qprop_raw::ep", "store_id": "a" * 32, "revision": 2},
    )
    roles = [m["role"] for m in row["prompt"]]
    assert roles[0] == "system" and roles[-1] == "user" and len(roles) == 1 + 2 * 4 + 1
    assert row["prompt"][0]["content"] == ADJUDICATOR_SYSTEM
    user = row["prompt"][-1]["content"]
    assert user.startswith("Asking date: Tuesday, 28 February 2023")
    assert "ANSWER A (the writer's): the Friday before 21 February 2023" in user
    assert "- said on Tuesday, 21 February 2023: Tara: I went surfing last Friday!" in user
    assert "ANSWER B (the reader's): 21 February 2023" in user
    kwargs = row["extra_info"]["tools_kwargs"]["search"]["create_kwargs"]
    assert kwargs["episode_id"] == "ns::qprop_raw::ep" and kwargs["store_id"] == "a" * 32
    outcomes = [m["content"].rsplit("<answer>", 1)[1] for m in adjudicator_demonstration()[1::2]]
    assert sorted(outcomes) == sorted(["B</answer>", "A</answer>", "BOTH</answer>", "SAME</answer>"])
    # v31: the renderer's own search tag (the live prompt has no tool block to define <tool_call>)
    assert all("<search>" in m["content"] and "<tool_call>" not in m["content"]
               for m in adjudicator_demonstration()[1::2])
    assert "between <search> and </search>" in ADJUDICATOR_SYSTEM and "<search>a short query" not in ADJUDICATOR_SYSTEM


def test_trainer_adjudicates_only_failures_of_the_configured_kinds():
    trainer = object.__new__(MemSPRayTrainer)
    trainer.gate_adjudication_qtypes = ("temporal",)
    trainer.gate_adjudication_votes = 3
    trainer.verification_temperature = 0.6
    trainer.qprop_verification_batch_size = 64
    store = {"episode_id": "store", "store_id": "b" * 32, "revision": 1}
    span = {"timestamp": "2:36 pm on 21 February, 2023", "text": "Tara: surfed last Friday"}
    specs = {
        1: {"q": "When did Tara surf?", "a": "the Friday before 21 February 2023", "qtype": "temporal",
            "spans": [span], "asked_on": "28 February, 2023", "search_store": store},
        2: {"q": "When did Tara bake?", "a": "May 2023", "qtype": "temporal",
            "spans": [span], "asked_on": "28 February, 2023", "search_store": store},
        3: {"q": "What did Tara surf on?", "a": "a longboard", "qtype": "single_hop",
            "spans": [span], "asked_on": "28 February, 2023", "search_store": store},
        4: {"q": "When did Tara swim?", "a": "2021", "qtype": "temporal",
            "spans": [span], "asked_on": "28 February, 2023", "search_store": store},
    }
    results = {
        1: {"passed": False, "predictions": ["21 February 2023"] * 3, "scores": [0.0] * 3},
        2: {"passed": None, "predictions": ["June 2023", "May 2023", "June 2023"], "scores": [0.0, 1.0, 0.0]},
        3: {"passed": False, "predictions": ["a surfboard"] * 3, "scores": [0.0] * 3},
        4: {"passed": True, "predictions": ["2021"] * 3, "scores": [1.0] * 3},
    }
    votes = {0: ["A", "SAME", "B"], 1: ["B", "BOTH", "A"]}
    seen = {}

    def generate(batch, timing, phase, n, temperature):
        seen["phase"], seen["n"] = phase, n
        extras = [row["extra_info"] for row in batch for _ in range(n)]
        texts = [f"<answer>{votes[e['index']][i % n]}</answer>" for i, e in enumerate(extras)]
        seen["texts"] = texts
        return SimpleNamespace(
            batch={"responses": texts},
            non_tensor_batch={"extra_info": np.asarray(extras, dtype=object)},
        )

    trainer._prepare_solving_batch_from_data = lambda rows: rows
    trainer._generate_role_trajectories = generate
    trainer.tokenizer = SimpleNamespace(batch_decode=lambda r, skip_special_tokens=True: list(r))
    trainer._adjudicate_gate_v(specs, results, {})
    assert seen["phase"] == "gate_adjudication" and seen["n"] == 3
    assert results[1]["passed"] is True and results[1]["adjudication"]["accepted"]
    assert results[1]["adjudication"]["reader_answer"] == "21 February 2023"
    assert results[2]["passed"] is None and not results[2]["adjudication"]["accepted"]
    assert results[2]["adjudication"]["reader_answer"] == "June 2023"
    assert "adjudication" not in results[3] and results[3]["passed"] is False  # single-hop not adjudicated
    assert "adjudication" not in results[4]  # gate V passed


def test_multihop_one_hop_check_runs_a_reader_per_hop(monkeypatch):
    """v31, per hop 2026-10-12 (user: "a hop is a span"): for each accepted multi-hop question, one
    tool-less reader per cited turn sees that turn's session without the other cited turns, 3 answers
    each; one CORRECT answer marks that hop. Two cited turns of one session get two readers."""
    import quarl.trainer.ppo.memsp_ray_trainer as module

    trainer = object.__new__(MemSPRayTrainer)
    trainer.run_namespace = trainer.memory_namespace = "ns"
    trainer.global_steps, trainer.data_seed = 3, 1
    trainer.verification_temperature = 0.6
    trainer.qprop_verification_batch_size = 64
    shown = [
        {"span_id": "s5:1", "session_id": "s5", "timestamp": "1 May, 2023", "text": "Nia: I bought my bike in Lyon."},
        {"span_id": "s5:2", "session_id": "s5", "timestamp": "1 May, 2023", "text": "Tom: Nice, what colour?"},
        {"span_id": "s5:9", "session_id": "s5", "timestamp": "1 May, 2023", "text": "Nia: I also adopted a cat, Miso."},
    ]
    other = [{"span_id": "s2:4", "session_id": "s2", "timestamp": "1 March, 2023", "text": "Nia: I crashed my bike."}]
    specs = {
        0: {"q": "Where did Nia buy the bike she crashed?", "a": "Lyon", "qtype": "multi_hop",
            "stream_id": "c", "shown_spans": shown, "other_session_spans": other,
            "spans": [other[0], shown[0]]},
        # the user's case: two turns of ONE session (its start and its end) are two hops
        1: {"q": "What did Nia get in May besides the bike?", "a": "a cat, Miso", "qtype": "multi_hop",
            "stream_id": "c", "shown_spans": shown, "other_session_spans": [],
            "spans": [shown[0], shown[2]]},
        2: {"q": "x", "a": "y", "qtype": "single_hop", "stream_id": "c", "shown_spans": shown, "spans": shown[:1]},
    }
    results = {0: {"passed": True}, 1: {"passed": True}, 2: {"passed": True}}
    seen = {}

    def assemble(records, questions, c, **kwargs):
        seen["evidence"] = kwargs.get("direct_evidence_jsons")
        extras = [{"writer_idx": i} for i in range(len(records))]
        return SimpleNamespace(extras=extras), extras

    def generate(batch, timing, rollout_n=1, **kwargs):
        rows = [e for e in batch.extras for _ in range(rollout_n)]
        return DataProto(
            batch=TensorDict({"responses": torch.zeros((len(rows), 2))}, batch_size=[len(rows)]),
            non_tensor_batch={"extra_info": np.asarray(rows, dtype=object)},
        )

    trainer._assemble_solver_branches = assemble
    trainer._generate_solver_trajectories = generate
    # readers in order (shown-session hops first): (0, s5:1), (0, s2:4), (1, s5:1), (1, s5:9); 3 answers each.
    # 2026-10-13: a hop answers alone only on a MAJORITY (2 of 3) of CORRECT answers; (1, s5:1) gets one.
    trainer._precompute_solver_answer_judges = lambda gen: (
        [1.0, 1.0, 0.0] + [0.0, 0.0, 0.0] + [0.0, 1.0, 0.0] + [0.0, 0.0, 0.0], 0)
    trainer.tokenizer = SimpleNamespace(
        batch_decode=lambda r, skip_special_tokens=True: ["a"] * len(r),
        encode=lambda text, add_special_tokens=False: str(text).split(),  # prompt-length guard (10-12)
    )
    trainer.config = OmegaConf.create({"data": {"max_prompt_length": 16384}})
    monkeypatch.setattr(module, "extract_answer", lambda text: "x")
    trainer._multihop_one_hop_check(specs, results, {})
    evidence = seen["evidence"]
    assert len(evidence) == 4
    # question 0: the shown hop's reader sees the whole shown session, the other hop's reader only s2
    assert all(t in evidence[0] for t in ("bought my bike in Lyon", "what colour", "adopted a cat"))
    assert "I crashed my bike" in evidence[1] and "Lyon" not in evidence[1]
    # question 1: each hop's reader keeps the uncited turn and drops the other hop
    assert "bought my bike in Lyon" in evidence[2] and "what colour" in evidence[2] and "adopted a cat" not in evidence[2]
    assert "adopted a cat" in evidence[3] and "what colour" in evidence[3] and "bought my bike" not in evidence[3]
    hops = results[0]["one_hop"]
    assert [(h["hop"], h["shown"]) for h in hops] == [("s5:1", True), ("s2:4", False)]
    assert hops[0]["answerable"] is True and hops[0]["scores"] == [1.0, 1.0, 0.0]
    assert hops[0]["correct"] == 2 and hops[0]["min_correct"] == 2
    assert hops[1]["answerable"] is False
    assert [h["hop"] for h in results[1]["one_hop"]] == ["s5:1", "s5:9"]
    # one CORRECT of 3 is a guess (binary order questions: ~87% with 3 tries), not an answer
    assert results[1]["one_hop"][0]["scores"] == [0.0, 1.0, 0.0] and results[1]["one_hop"][0]["correct"] == 1
    assert not any(h["answerable"] for h in results[1]["one_hop"])
    assert module.one_hop_verdict(results[0]["one_hop"])["hop"] == "s5:1"
    assert module.one_hop_verdict(results[1]["one_hop"]) is None  # two hops of one session: multi-hop
    assert module.one_hop_verdict(results[1]["one_hop"], min_correct=1)["hop"] == "s5:1"  # the old rule
    assert "one_hop" not in results[2]
