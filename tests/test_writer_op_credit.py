"""Per-operation writer credit (2026-10-18, deep_dive_20261018 agent C; memsp.writer_op_credit).

Each measured question_delta term is routed to the operation that caused it (the applied op whose
touch spans hold the question's evidence, by citation precision), and that op's tokens get the
sequence advantage plus a residual built from its own credit with baselines from the OTHER branches.
Off by default; with the flag off the writer's advantages are bit-identical to before.
"""
import os
import inspect
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from quarl.memsp.multisession import (
    robust_writer_advantages,
    writer_op_token_advantages,
    writer_reply_op_trace,
)
from quarl.memsp.writer_env import review_writer_transaction, writer_feedback_text
from quarl.memsp.writer_op_credit import (
    attribute_op_credit,
    op_credit_residuals,
    residual_row,
    writer_op_residual_rows,
    writer_op_token_spans,
    writer_reply_item_spans,
)

_QWEN3 = Path(
    os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/hf_home/hub/"
    "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
)

SESSION = {"session_id": "s4", "timestamp": "10:00 am on 3 May, 2021",
           "turns": [{"speaker": "Ana", "text": "I adopted a cat named Miso yesterday."},
                     {"speaker": "Ben", "text": "Congrats! I started rowing classes."},
                     {"speaker": "Ana", "text": "I quit my nursing job, by the way."}]}
ENTRIES = [
    {"id": "m1", "fact": "Ana works as a nurse", "source_span_ids": ["s1:1"],
     "source_sessions": [{"session_id": "s1", "timestamp": "9:00 am on 1 April, 2021"}], "history": []},
    {"id": "m2", "fact": "Ben likes jazz music a lot", "source_span_ids": ["s2:3"],
     "source_sessions": [{"session_id": "s2", "timestamp": "9:00 am on 8 April, 2021"}], "history": []},
]
ADD_CAT = {"op": "add", "text": "Ana adopted a cat named Miso", "source_span_ids": ["s4:1"]}
ADD_ROWING = {"op": "add", "text": "Ben started rowing classes", "source_span_ids": ["s4:2"]}
UPDATE_JOB = {"op": "update", "id": "m1", "text": "Ana quit her nursing job", "source_span_ids": ["s4:3"]}
DELETE_JAZZ = {"op": "delete", "id": "m2"}


def _count(text):
    return len(str(text).split())


def _ops(*ops, indent=None):
    return json.dumps({"operations": list(ops)}, indent=indent)


def _op(kind, status="applied", id=None, tokens=None, target=None, spans=(), attempt=0, cause=None):
    op = {"attempt": attempt, "kind": kind, "status": status, "cause": cause, "id": id, "spans": list(spans)}
    if tokens is not None:
        op["tokens"] = tokens
    if target is not None:
        op["target_tokens"] = target
    return op


# ---------------------------------------------------------------- attribution


def test_storage_term_goes_to_the_add_citing_the_evidence_and_an_edit_term_to_the_edit():
    trace = {"budget": 100, "pre_total": 10, "ops": [
        _op("add", id="m3", tokens=6, spans=["s4:1"]),
        _op("add", id="m4", tokens=4, spans=["s4:2"]),
        _op("delete", id="m2", target=6, spans=["s2:3"]),
    ]}
    evidence = [{"s4:1"}, {"s2:3"}, {"s9:9"}]
    out = attribute_op_credit(trace, {0: 0.5, 1: -0.25, 2: 0.125}, evidence)
    assert out["own"] == [0.5, 0.0, -0.25]
    assert out["unattributed"] == pytest.approx(0.125)  # no op touches question 2
    assert sum(out["own"]) + out["unattributed"] == pytest.approx(0.5 - 0.25 + 0.125)


def test_claims_are_citation_precision_and_cannot_be_grown_by_citing_more():
    # an op citing 4 turns of which 1 is the evidence claims 1/4; an exact citer claims it whole;
    # the two claims (1.25) are scaled to sum to 1
    trace = {"budget": 100, "pre_total": 0, "ops": [
        _op("add", id="m1", tokens=3, spans=["s4:1", "s4:2", "s4:3", "s4:4"]),
        _op("add", id="m2", tokens=3, spans=["s4:1"]),
    ]}
    out = attribute_op_credit(trace, {0: 1.0}, [{"s4:1"}])
    assert out["own"] == pytest.approx([0.2, 0.8])
    alone = attribute_op_credit({**trace, "ops": trace["ops"][:1]}, {0: 1.0}, [{"s4:1"}])
    assert alone["own"] == pytest.approx([0.25]) and alone["unattributed"] == pytest.approx(0.75)


def test_refused_invalid_and_repeated_items_cause_nothing():
    trace = {"budget": 100, "pre_total": 0, "ops": [
        _op("add", status="not_applied", cause="budget", tokens=3, spans=["s4:1"]),
        {"attempt": 0, "kind": None, "status": "not_applied", "cause": "invalid"},
        _op("add", status="in_effect", id="m1", tokens=3, spans=["s4:1"], attempt=1),
    ]}
    out = attribute_op_credit(trace, {0: 0.7}, [{"s4:1"}])
    assert out["own"] == [0.0, 0.0, 0.0] and out["unattributed"] == pytest.approx(0.7)


def test_a_freeing_op_also_gets_the_credit_of_the_later_ops_it_made_fit():
    # budget 12, memory 10: the 6-token ADD fits only after the 6-token DELETE (in-order store rule)
    trace = {"budget": 12, "pre_total": 10, "ops": [
        _op("delete", id="m2", target=6, spans=["s2:3"]),
        _op("add", id="m3", tokens=6, spans=["s4:1"]),
    ]}
    out = attribute_op_credit(trace, {0: 1.0, 1: -0.5}, [{"s4:1"}, {"s2:3"}])
    assert out["own"] == [-0.5, 1.0]
    assert out["credit"] == [0.5, 1.0] and out["room_from"][0] == [(1, 1.0)]
    # room that was not needed enables nothing
    loose = attribute_op_credit({**trace, "budget": 100}, {0: 1.0, 1: -0.5}, [{"s4:1"}, {"s2:3"}])
    assert loose["credit"] == [-0.5, 1.0]


def test_an_edit_of_an_entry_citing_the_evidence_takes_the_whole_term_whatever_the_target_cited():
    # the deleted entry cited 4 turns (its history included); the delete is the only cause of the change
    trace = {"budget": 100, "pre_total": 10, "ops": [
        {**_op("delete", id="m2", target=6, spans=["s1:1", "s1:2", "s2:3", "s2:4"]),
         "new_spans": [], "target_spans": ["s1:1", "s1:2", "s2:3", "s2:4"]},
        {**_op("update", id="m1", tokens=4, target=5, spans=["s4:3", "s1:1"]),
         "new_spans": ["s4:3"], "target_spans": ["s1:1"]},
    ]}
    out = attribute_op_credit(trace, {0: -0.5, 1: 0.25}, [{"s2:3"}, {"s1:1"}])
    assert out["own"] == pytest.approx([-0.5 + 0.125, 0.125])  # q1: both edited an entry citing s1:1
    assert out["unattributed"] == pytest.approx(0.0)


# ---------------------------------------------------------------- residuals


def test_causal_scope_removes_only_the_earlier_ops_credit_with_a_prefix_baseline():
    credits = [[0.5, 0.25, -1.0], [0.25, 0.25], [0.0], [0.5, 0.5, 0.0, 0.0]]
    res = op_credit_residuals(credits, 1.0, "causal")
    # the other branches' credit of their first 1 / 2 ops: (0.25 + 0 + 0.5) / 3, (0.5 + 0 + 1.0) / 3
    assert res[0] == pytest.approx([0.0, -0.75 * (0.5 - 0.25), -0.75 * (0.75 - 0.5)])
    assert res[2] == [0.0]  # a first op is never changed
    with pytest.raises(ValueError):
        op_credit_residuals(credits, 1.0, "global")


def test_residual_formula_and_baselines_from_the_other_branches_only():
    credits = [[0.5, 0.0, -0.25], [0.25, 0.25], [0.0], [0.5, 0.5, 0.0, 0.0]]
    res = op_credit_residuals(credits, 1.0, "local")
    kappa = 3 / 4
    for b, row in enumerate(credits):
        others = [o for o in range(4) if o != b]
        n_ops = sum(len(credits[o]) for o in others)
        mu = sum(sum(credits[o]) for o in others) / n_ops
        ctilde = sum(len(credits[o]) * sum(credits[o]) for o in others) / n_ops
        for c, r in zip(row, res[b]):
            assert r == pytest.approx(kappa * ((c - mu) - (sum(row) - ctilde)))
    # the baselines of branch 0 do not move when branch 0's own ops change
    changed = [[-1.0, 0.0, -0.25]] + credits[1:]
    res2 = op_credit_residuals(changed, 1.0, "local")
    base = lambda rs, cs: [r - 0.75 * (c - sum(cs[0])) for r, c in zip(rs[0], cs[0])]
    assert base(res, credits) == pytest.approx(base(res2, changed))
    # rows without data keep the sequence advantage only and are not anyone's baseline
    with_none = op_credit_residuals([credits[0], None, credits[2], credits[3]], 1.0, "local")
    assert with_none[1] is None
    assert op_credit_residuals([[0.5], None], 1.0, "local") == [[0.0], None]
    assert op_credit_residuals(credits, 0.0, "local")[0] == [0.0, 0.0, 0.0]


def test_at_weight_one_an_op_gets_the_unattributed_centred_part_plus_its_own_centred_credit():
    """A_b + rho = (U_b - mean U) + kappa (c_bo - mu_-b) + a constant that does not depend on branch b
    (kappa (Ctilde_-b - Cbar_-b)); other ops' credit has left the op's advantage."""
    credits = [[1.0, -0.5], [0.25], [0.0, 0.0, 0.5], [0.5]]
    unattributed = [0.2, -0.1, 0.4, 0.0]
    rewards = [u + sum(c) for u, c in zip(unattributed, credits)]
    mean_r, mean_u = np.mean(rewards), np.mean(unattributed)
    res = op_credit_residuals(credits, 1.0, "local")
    for b in range(4):
        others = [o for o in range(4) if o != b]
        n_ops = sum(len(credits[o]) for o in others)
        mu = sum(sum(credits[o]) for o in others) / n_ops
        offset = 0.75 * (sum(len(credits[o]) * sum(credits[o]) for o in others) / n_ops
                         - sum(sum(credits[o]) for o in others) / 3)
        for c, r in zip(credits[b], res[b]):
            assert (rewards[b] - mean_r) + r == pytest.approx((unattributed[b] - mean_u) + 0.75 * (c - mu) + offset)


def test_op_weighted_baselines_nearly_centre_the_residual_a_row_mean_would_not():
    """Monte Carlo over i.i.d. branches: with a plain row-mean baseline the op-weighted mean residual is
    -kappa Cov(K, C) / E[K] (writes with more ops carry more credit); the op-weighted baselines leave
    only the small leave-one-out ratio bias. (Baseline choices never move the expected gradient.)"""
    rng = random.Random(7)
    groups = []
    for _ in range(4000):
        groups.append([[rng.choice([0.0, 0.0, 0.0, 0.5, 1.0, -0.5]) for _ in range(rng.randint(1, 8))]
                       for _b in range(4)])

    def mean_residual(fn):
        total = n_ops = 0
        for credits in groups:
            res = fn(credits)
            total += sum(sum(r) for r in res)
            n_ops += sum(len(r) for r in res)
        return total / n_ops

    def row_mean_version(credits):
        out = []
        for b, row in enumerate(credits):
            others = [o for o in range(4) if o != b]
            mu = sum(sum(credits[o]) for o in others) / sum(len(credits[o]) for o in others)
            cbar = sum(sum(credits[o]) for o in others) / 3
            out.append([0.75 * ((c - mu) - (sum(row) - cbar)) for c in row])
        return out

    plain = mean_residual(row_mean_version)
    weighted = mean_residual(lambda credits: op_credit_residuals(credits, 1.0, "local"))
    assert plain < -0.1
    assert abs(weighted) < 0.35 * abs(plain)


def test_gradient_is_unbiased_and_lower_variance_when_ops_are_independent():
    """Toy writer: K independent ops, each 'good' (credit +1, else -1) with p = sigmoid(theta), plus an
    unattributed noise term. True dE[R]/dtheta = 2 K p (1 - p). Sequence credit and per-op credit both
    estimate it without bias; per-op credit with lower variance (the other ops' credit is noise)."""
    rng = np.random.default_rng(3)
    theta, K, n, groups = 0.3, 6, 4, 20000
    p = 1 / (1 + np.exp(-theta))
    true = 2 * K * p * (1 - p)
    seq_g, op_g, causal_g = [], [], []
    for _ in range(groups):
        a = (rng.random((n, K)) < p).astype(float)
        c = 2 * a - 1
        u = rng.normal(0, 1.0, n)
        R = u + c.sum(1)
        A = R - R.mean()
        score = a - p  # d log pi / d theta per op
        local = np.asarray(op_credit_residuals([list(row) for row in c], 1.0, "local"))
        causal = np.asarray(op_credit_residuals([list(row) for row in c], 1.0, "causal"))
        seq_g.append(float((score * A[:, None]).sum()))
        op_g.append(float((score * (A[:, None] + local)).sum()))
        causal_g.append(float((score * (A[:, None] + causal)).sum()))
    # GRPO's self-inclusive mean scales the estimate by kappa = (n-1)/n
    for g in (seq_g, op_g, causal_g):
        est = np.mean(g) / n / 0.75
        assert abs(est - true) < 4 * np.std(g) / np.sqrt(groups) / n / 0.75
    assert np.var(op_g) < 0.6 * np.var(seq_g)
    assert np.var(causal_g) < np.var(seq_g)


# ---------------------------------------------------------------- per-token advantages


def test_zero_residual_reproduces_the_sequence_advantages_and_ops_carry_their_residual():
    rows = torch.tensor([0.3, -0.6, 0.0, 1.2, -0.9])
    mask = torch.ones(5, 4)
    mask[:, 3] = 0
    scaled, metrics = robust_writer_advantages(rows.tolist(), norm="batch_std", clip=5.0)
    zero, _ = writer_op_token_advantages(rows, torch.zeros(5, 4), mask, norm="batch_std",
                                         scale=metrics["memsp/writer_credit/scale_robust"], clip=5.0)
    reference = torch.tensor(scaled, dtype=torch.float32).unsqueeze(-1) * mask
    assert torch.allclose(zero, reference, atol=1e-6)
    residual = torch.zeros(5, 4)
    residual[0, 1] = -1.0   # flips row 0's op token
    residual[3, 0] = 100.0  # clipped per token
    out, op_metrics = writer_op_token_advantages(rows, residual, mask, norm="batch_std",
                                                 scale=metrics["memsp/writer_credit/scale_robust"], clip=5.0)
    scale = metrics["memsp/writer_credit/scale_robust"]
    assert float(out[0, 1]) == pytest.approx((0.3 - 1.0) / scale)
    assert float(out[0, 0]) == pytest.approx(0.3 / scale)
    assert float(out[3, 0]) == 5.0 and float(out[0, 3]) == 0.0
    assert op_metrics["memsp/writer_credit/op_update_tokens"] == 2.0
    assert op_metrics["memsp/writer_credit/op_update_sign_differs_share"] == pytest.approx(0.5)


def _stub_trainer():
    from omegaconf import OmegaConf

    from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer

    trainer = object.__new__(SSPRayPPOTrainer)
    trainer.config = OmegaConf.create({
        "trainer": {"balance_batch": False, "critic_warmup": 0},
        "actor_rollout_ref": {"actor": {"loss_agg_mode": "seq-mean-token-mean"},
                              "rollout": {"multi_turn": {"enable": False}}},
        "algorithm": {"use_kl_in_reward": False, "adv_estimator": "grpo", "gamma": 1.0, "lam": 1.0,
                      "norm_adv_by_std_in_grpo": True},
    })
    trainer.use_reference_policy = False
    trainer.use_critic = False
    trainer.global_steps = 1
    trainer.sp_config = SimpleNamespace(proposer=SimpleNamespace(n=4, adv_estimator="grpo"))
    trainer.writer_adv_estimator = "grpo"
    trainer.writer_n = 4
    trainer.writer_adv_norm = "batch_std"
    trainer.writer_adv_clip = 5.0
    captured = {}

    class Worker:
        def update_actor(self, batch):
            captured["advantages"] = batch.batch["advantages"].clone()
            captured["keys"] = set(batch.batch.keys())
            from verl import DataProto
            return DataProto(meta_info={"metrics": {}})

    trainer.actor_rollout_wg = Worker()
    return trainer, captured


def _writer_batch(residual=None, seed=0):
    from verl import DataProto

    gen = torch.Generator().manual_seed(seed)
    n, p, r = 8, 3, 6
    responses = torch.randint(10, 1000, (n, r), generator=gen)
    response_mask = torch.ones(n, r, dtype=torch.long)
    response_mask[:, -1] = 0
    response_mask[1, 2] = 0  # a masked store answer in the middle
    prompts = torch.randint(10, 1000, (n, p), generator=gen)
    scores = torch.zeros(n, r)
    rewards = torch.tensor([0.5, -0.25, 1.0, 0.0, 0.75, 0.75, -1.5, 0.125])
    scores[:, r - 2] = rewards
    tensors = {
        "prompts": prompts, "responses": responses,
        "input_ids": torch.cat([prompts, responses], -1),
        "attention_mask": torch.cat([torch.ones(n, p, dtype=torch.long), response_mask], -1),
        "position_ids": torch.arange(p + r).expand(n, -1).clone(),
        "response_mask": response_mask,
        "old_log_probs": torch.zeros(n, r), "entropys": torch.zeros(n, r),
        "token_level_scores": scores,
    }
    if residual is not None:
        tensors["writer_op_residual"] = residual
    uids = np.asarray(["e::writer_action::0"] * 4 + ["e::writer_action::1"] * 4, dtype=object)
    return DataProto.from_dict(tensors=tensors, non_tensors={"uid": uids}), rewards, response_mask


def test_flag_off_writer_advantages_are_bit_identical_to_the_sequence_path():
    trainer, captured = _stub_trainer()
    batch, rewards, mask = _writer_batch()
    trainer._update_on_trajectories(batch, "writer", {})
    # the pre-op-credit arithmetic: GRPO centring per uid, robust batch std, clip, broadcast
    centred = torch.cat([rewards[:4] - rewards[:4].mean(), rewards[4:] - rewards[4:].mean()])
    adv = centred.unsqueeze(-1) * mask.float()
    m = mask.float()
    rows = (adv * m).sum(-1) / m.sum(-1).clamp(min=1.0)
    scaled, _ = robust_writer_advantages(rows.tolist(), norm="batch_std", clip=5.0)
    expected = torch.tensor(scaled, dtype=adv.dtype).unsqueeze(-1) * m
    assert torch.equal(captured["advantages"], expected)
    assert "writer_op_residual" not in captured["keys"]


def test_flag_on_op_tokens_get_sequence_plus_residual_on_the_same_scale():
    trainer, captured = _stub_trainer()
    residual = torch.zeros(8, 6)
    residual[0, 1:3] = -2.0
    residual[6, 0] = 0.75
    batch, rewards, mask = _writer_batch(residual)
    trainer._update_on_trajectories(batch, "writer", {})
    off_trainer, off = _stub_trainer()
    off_batch, _, _ = _writer_batch()
    off_trainer._update_on_trajectories(off_batch, "writer", {})
    on, base = captured["advantages"], off["advantages"]
    untouched = residual == 0
    assert torch.allclose(on[untouched], base[untouched], atol=1e-6)
    centred = torch.cat([rewards[:4] - rewards[:4].mean(), rewards[4:] - rewards[4:].mean()])
    m = mask.float()
    rows = (centred.unsqueeze(-1) * m * m).sum(-1) / m.sum(-1)
    _, metrics = robust_writer_advantages(rows.tolist(), norm="batch_std", clip=5.0)
    scale = metrics["memsp/writer_credit/scale_robust"]
    assert float(on[0, 1]) == pytest.approx(max(-5.0, (float(rows[0]) - 2.0) / scale), rel=1e-5)
    assert float(on[6, 0]) == pytest.approx((float(rows[6]) + 0.75) / scale, rel=1e-5)
    assert "writer_op_residual" not in captured["keys"]  # never sent to the workers


def test_residual_is_rejected_for_non_writer_roles():
    trainer, _ = _stub_trainer()
    batch, _, _ = _writer_batch(torch.zeros(8, 6))
    with pytest.raises(ValueError, match="only for writer"):
        trainer._update_on_trajectories(batch, "solver", {})


# ---------------------------------------------------------------- token mapping (real tokenizer)


@pytest.fixture(scope="module")
def tokenizer():
    if not _QWEN3.exists():
        pytest.skip("Qwen3-8B tokenizer not available")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(_QWEN3))


def test_item_spans_of_a_reply_with_a_follow_up(tokenizer):
    first = _ops(ADD_CAT, ADD_ROWING, indent=2)
    answer = writer_feedback_text(review_writer_transaction(
        first, entries=ENTRIES, sessions=[SESSION], budget_tokens=14, count_tokens=_count,
    ))
    follow = _ops(ADD_CAT, DELETE_JAZZ, ADD_ROWING, indent=2)
    reply = ("<think>\nI will add {\"op\": \"add\"} items.\n</think>\n\n" + first
             + "\n<information>\n" + answer + "</information>\n\n" + follow)
    spans = writer_reply_item_spans(reply, [answer], True)
    assert len(spans) == 2 and [len(s) for s in spans] == [2, 3]
    assert json.loads(reply[slice(*spans[0][0])]) == ADD_CAT
    assert json.loads(reply[slice(*spans[1][1])]) == DELETE_JAZZ
    assert all(s[0] > reply.index("</information>") for s in spans[1])


def test_op_tokens_cover_each_item_and_never_the_reasoning_or_the_store_answer(tokenizer):
    first = _ops(ADD_CAT, ADD_ROWING, UPDATE_JOB, indent=2)
    answer = writer_feedback_text(review_writer_transaction(
        first, entries=ENTRIES, sessions=[SESSION], budget_tokens=17, count_tokens=_count,
    ))
    follow = _ops(ADD_CAT, DELETE_JAZZ, ADD_ROWING, indent=2)
    reply = ("<think>\nMiso is a cat — café ☕ notes; then " + json.dumps(ADD_CAT) + "\n</think>\n\n"
             + first + "\n<information>\n" + answer + "</information>\n\n" + follow)
    trace = writer_reply_op_trace(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=17,
                                  count_tokens=_count, feedback_texts=[answer], feedback_used=True)
    assert [(o["attempt"], o["kind"], o["status"]) for o in trace["ops"]] == [
        (0, "add", "applied"), (0, "add", "not_applied"), (0, "update", "applied"),
        (1, "add", "in_effect"), (1, "delete", "applied"), (1, "add", "applied"),
    ]
    ids = tokenizer.encode(reply, add_special_tokens=False)
    ids = ids + [tokenizer.convert_tokens_to_ids("<|im_end|>")] + [tokenizer.pad_token_id] * 5
    tokens = writer_op_token_spans(ids, tokenizer, trace, feedback_texts=[answer], feedback_used=True)
    assert tokens is not None and all(tokens)
    text = tokenizer.decode(ids, skip_special_tokens=True)
    think_end = text.index("</think>")
    info = (text.index("<information>"), text.index("</information>") + len("</information>"))
    from quarl.memsp.writer_op_credit import token_char_offsets

    _text, starts, ends = token_char_offsets(ids, tokenizer)
    for op_tokens, item in zip(tokens, [ADD_CAT, ADD_ROWING, UPDATE_JOB, ADD_CAT, DELETE_JAZZ, ADD_ROWING]):
        assert all(starts[t] > think_end for t in op_tokens)
        assert all(not (info[0] <= starts[t] < info[1]) for t in op_tokens)
        piece = tokenizer.decode([ids[t] for t in op_tokens])
        assert json.dumps(item["op"]) in piece and piece.strip().startswith("{")
    owned = {t for op_tokens in tokens for t in op_tokens}
    assert len(owned) == sum(len(t) for t in tokens)  # no token in two ops
    row = residual_row(len(ids), tokens, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert row[tokens[4][0]] == 5.0 and row[len(ids) - 1] == 0.0


def test_a_decode_mismatch_or_an_item_count_mismatch_maps_nothing(tokenizer):
    reply = _ops(ADD_CAT, ADD_ROWING)
    trace = writer_reply_op_trace(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=100,
                                  count_tokens=_count)
    ids = tokenizer.encode(reply, add_special_tokens=False)
    assert writer_op_token_spans(ids, tokenizer, trace) is not None
    short = {**trace, "ops": trace["ops"][:1]}
    assert writer_op_token_spans(ids, tokenizer, short) is None


def test_trainer_entry_point_builds_rows_and_diag_metrics(tokenizer):
    def row(reply, reward, terms, bad=False):
        trace = writer_reply_op_trace(reply, entries=ENTRIES, sessions=[SESSION], budget_tokens=100,
                                      count_tokens=_count)
        ids = tokenizer.encode(reply, add_special_tokens=False)
        return {"token_ids": ids + [tokenizer.pad_token_id] * 3, "length": len(ids) + 3, "trace": trace,
                "feedback_log": None, "bad": bad, "terms": terms, "reward": reward, "trainable": True}

    questions = [{"evidence_ids": ["s4:1"]}, {"evidence_ids": ["s2:3"]}]
    good = "<think>ok</think>" + _ops(ADD_CAT, DELETE_JAZZ)
    plain = "<think>ok</think>" + _ops(ADD_CAT)
    rows, metrics = writer_op_residual_rows(
        [[row(good, 0.5, {0: 1.0, 1: -0.5}), row(plain, 1.0, {0: 1.0}),
          row(plain, 1.0, {0: 1.0}), row(plain, 0.0, {0: 0.0}, bad=True)]],
        tokenizer, questions, scope="local",
    )
    assert len(rows) == 1 and len(rows[0]) == 4
    assert all(v == 0.0 for v in rows[0][3])  # a bad write keeps the sequence advantage only
    assert any(v < 0 for v in rows[0][0]) and any(v != 0 for v in rows[0][1])
    p = "memsp/writer_credit/op_"
    assert metrics[p + "mapped_row_share"] == pytest.approx(0.75)
    assert metrics[p + "edit_tokens"] > 0
    # the delete's tokens: sequence advantage of row 0 is 0.5 - 0.625 < 0; its op advantage is lower still
    assert metrics[p + "edit_adv_mean_op"] < metrics[p + "edit_adv_mean_sequence"] < 0
    assert 0.0 <= metrics[p + "sign_flip_token_share"] <= 1.0


# ---------------------------------------------------------------- wiring


def test_writer_op_credit_is_wired_and_off_by_default():
    root = Path(__file__).resolve().parents[1]
    config = (root / "quarl/config/rl_config.yaml").read_text()
    launcher = (root / "examples/memsp/train_s4_scratch.sh").read_text()
    recipe = (root / "examples/memsp/recipe_multisession.env").read_text()
    import re

    assert re.search(r"^\s*writer_op_credit:\s*false\b", config, re.M)
    assert re.search(r"^\s*writer_op_credit_weight:\s*1\.0\b", config, re.M)
    assert "memsp.writer_op_credit=${WRITER_OP_CREDIT:-false}" in launcher
    assert "memsp.writer_op_credit_weight=${WRITER_OP_CREDIT_WEIGHT:-1.0}" in launcher
    assert "memsp.writer_op_credit_scope=${WRITER_OP_CREDIT_SCOPE:-causal}" in launcher
    assert re.search(r"^\s*writer_op_credit_scope:\s*causal\b", config, re.M)
    assert "export WRITER_OP_CREDIT=${WRITER_OP_CREDIT:-false}" in recipe
    from quarl.trainer.ppo import memsp_ray_trainer as T

    src = inspect.getsource(T)
    assert 'mcfg.get("writer_op_credit", False)' in src
    assert 'action_batch.batch["writer_op_residual"]' in src
    assert "memsp.writer_op_credit needs writer_adv_norm batch_std or none" in src
