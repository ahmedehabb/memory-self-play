"""Per-operation writer credit (2026-10-18, deep_dive_20261018 agent C; memsp.writer_op_credit).

A writer action is one reply: reasoning, a JSON transaction of ADD/UPDATE/DELETE items and, when
the store answered (loss-masked ``<information>``), a follow-up transaction. question_delta gives it
ONE scalar (the weighted measured terms of the questions it touched + the discounted future return),
centred over the branches at the same write position, so a harmful DELETE among good ADDs is
reinforced with them (17-19% of deleting writes carry terms of both signs, RCA.md section 2).

This module routes each measured term to the operation that caused it and gives that operation's
tokens an advantage built from its own terms (DESIGN.md in
outputs/hourly_monitor/system_review/deep_dive_20261018/agent_C_opcredit/ has the math):

* attribution (``attribute_op_credit``): only APPLIED ops cause anything (refused, invalid and
  already-in-effect re-sent items get 0). A question whose evidence a target cited before the write
  (UPDATE/DELETE of an entry citing it, current text or history: the touch test of
  ``question_affected_by_write``) is split equally over those edits and the ops whose own citations
  hold its evidence; any other question goes to the ops citing its evidence by citation PRECISION
  (cited evidence turns / cited turns, scaled down only above 1; the rest stays unattributed, so
  citing more turns cannot grow a claim). A freeing op (DELETE, shortening UPDATE) also gets the
  credit of the later ops of the same write that fit only because of it (``room_counterfactual``).
* advantage (``op_credit_residuals``, scope ``causal`` by default): every token keeps the sequence
  advantage A_b (GRPO, unchanged); the tokens of op k of branch b add
  ``rho = -w * kappa * (P_bk - Pbar_-b(k))``: minus the credit of the ops written before it, plus the
  other branches' mean credit of their first k ops (a prefix baseline, exactly unbiased). Scope
  ``local`` instead adds ``rho = w * kappa * [(c_bo - mu_-b) - (C_b - Ctilde_-b)]`` (C_b the row's
  attributed credit, Ctilde_-b the other branches' op-weighted mean of it, mu_-b their credit per
  op): the op keeps only its own credit (lower variance, biased by its influence on later ops).
  No baseline depends on branch b, so nothing about the op (its kind included) enters its own.
* tokens (``writer_op_token_spans``): each item's JSON object is located in the decoded reply (first
  transaction and follow-ups; the store answer is masked anyway) and mapped to response token
  positions through the tokenizer's byte-level pieces, checked against ``tokenizer.decode``.
"""

from __future__ import annotations

import bisect
import json
import re
from typing import Mapping, Optional, Sequence

from quarl.memsp.multisession import op_frees_room, room_counterfactual

_WS = re.compile(r"\s*")


# ---------------------------------------------------------------------------------- token offsets


def _byte_decoder() -> dict:
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    return {v: k for k, v in bytes_to_unicode().items()}


def token_char_offsets(token_ids: Sequence[int], tokenizer) -> Optional[tuple]:
    """``(text, starts, ends)``: the reply decoded without special tokens and each token's char span.

    Byte-level BPE (Qwen2/3): a token's string maps back to its bytes; added non-special tokens
    (``<think>``) are their content; special tokens (pad, ``<|im_end|>``) decode to nothing. Returns
    None when the concatenation does not equal ``tokenizer.decode(ids, skip_special_tokens=True)``
    (the trainer's own decode), so a mismatch never mislabels a token.
    """
    ids = [int(i) for i in token_ids]
    special = set(int(i) for i in getattr(tokenizer, "all_special_ids", []) or [])
    added = {int(i): tok.content for i, tok in (getattr(tokenizer, "added_tokens_decoder", {}) or {}).items()}
    decoder = getattr(tokenizer, "_memsp_byte_decoder", None)
    if decoder is None:
        decoder = _byte_decoder()
        try:
            tokenizer._memsp_byte_decoder = decoder
        except Exception:
            pass
    pieces = tokenizer.convert_ids_to_tokens(ids)
    chunks, byte_starts, position = [], [], 0
    for token_id, piece in zip(ids, pieces):
        if token_id in special:
            data = b""
        elif token_id in added:
            data = added[token_id].encode("utf-8")
        else:
            try:
                data = bytes(decoder[ch] for ch in str(piece))
            except KeyError:
                return None
        byte_starts.append(position)
        chunks.append(data)
        position += len(data)
    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text != tokenizer.decode(ids, skip_special_tokens=True):
        return None
    char_byte = [0]
    for ch in text:
        char_byte.append(char_byte[-1] + len(ch.encode("utf-8")))
    starts, ends = [], []
    for start, data in zip(byte_starts, chunks):
        s = bisect.bisect_right(char_byte, start) - 1
        e = bisect.bisect_left(char_byte, start + len(data))
        starts.append(s)
        ends.append(max(s, e))
    return text, starts, ends


# ------------------------------------------------------------------------------- item char spans


def _transaction_item_spans(attempt: str) -> Optional[list]:
    """Char spans (within ``attempt``) of each item of ``{"operations": [...]}``; None when unreadable."""
    text = attempt
    try:
        payload = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"operations"} or not isinstance(payload["operations"], list):
        return None
    decoder = json.JSONDecoder()
    pos = _WS.match(text, 0).end()
    if text[pos:pos + 1] != "{":
        return None
    pos = _WS.match(text, pos + 1).end()
    _key, pos = decoder.raw_decode(text, pos)
    pos = _WS.match(text, pos).end()
    if text[pos:pos + 1] != ":":
        return None
    pos = _WS.match(text, pos + 1).end()
    if text[pos:pos + 1] != "[":
        return None
    pos = _WS.match(text, pos + 1).end()
    spans = []
    if text[pos:pos + 1] == "]":
        return spans
    while True:
        _item, end = decoder.raw_decode(text, pos)
        spans.append((pos, end))
        pos = _WS.match(text, end).end()
        if text[pos:pos + 1] == ",":
            pos = _WS.match(text, pos + 1).end()
            continue
        break
    return spans if len(spans) == len(payload["operations"]) else None


def writer_reply_item_spans(reply: str, feedback_texts=None, feedback_used=None) -> list:
    """Per transaction of the reply (``writer_attempts`` order), the char spans of its items in ``reply``.

    An unreadable transaction has ``None`` (its items are not operations; its tokens keep the
    sequence advantage). Splitting follows ``writer_reply_op_trace`` exactly.
    """
    from quarl.memsp.writer_env import writer_attempts, writer_store_message

    text = str(reply or "")
    if feedback_used is None:
        feedback_used = "</information>" in text
    feedback = feedback_texts if feedback_used else []
    attempts = writer_attempts(text, feedback)
    # the parts the attempts were cut from, with their offsets
    parts: list[tuple[int, int]] = []
    if feedback is None:
        from quarl.memsp.writer_env import INFORMATION_RE

        position = 0
        for match in INFORMATION_RE.finditer(text):
            parts.append((position, match.start()))
            position = match.end()
        parts.append((position, len(text)))
    else:
        position = 0
        for answer in feedback:
            marker = writer_store_message(answer)
            found = text.find(marker, position)
            parts.append((position, found))
            position = found + len(marker)
        parts.append((position, len(text)))
    out = []
    for index, attempt in enumerate(attempts):
        if index >= len(parts) or not attempt:
            out.append(None)
            continue
        lo, hi = parts[index]
        where = text.rfind(attempt, lo, hi)
        spans = _transaction_item_spans(attempt) if where >= 0 else None
        out.append(None if spans is None else [(where + s, where + e) for s, e in spans])
    return out


def writer_op_token_spans(
    token_ids: Sequence[int],
    tokenizer,
    trace: Mapping[str, object],
    *,
    feedback_texts=None,
    feedback_used=None,
) -> Optional[list]:
    """Response token positions of each op of ``trace`` (``writer_reply_op_trace``), or None.

    A token belongs to the item whose JSON object holds most of its characters; tokens outside every
    item (reasoning, the envelope, the masked store answer) belong to no op. None when the decode
    check fails or a transaction's item count differs from the trace's ops for it.
    """
    offsets = token_char_offsets(token_ids, tokenizer)
    if offsets is None:
        return None
    text, starts, ends = offsets
    spans = writer_reply_item_spans(text, feedback_texts, feedback_used)
    ops = list(trace.get("ops") or [])
    per_attempt: dict[int, list[int]] = {}
    for index, op in enumerate(ops):
        per_attempt.setdefault(int(op.get("attempt", 0)), []).append(index)
    char_spans: list[Optional[tuple[int, int]]] = [None] * len(ops)
    for attempt, indices in per_attempt.items():
        item_spans = spans[attempt] if attempt < len(spans) else None
        if item_spans is None or len(item_spans) != len(indices):
            return None
        for op_index, span in zip(indices, item_spans):
            char_spans[op_index] = span
    for attempt, item_spans in enumerate(spans):
        if item_spans and attempt not in per_attempt:
            return None
    order = sorted(range(len(ops)), key=lambda i: char_spans[i][0])
    lows = [char_spans[i][0] for i in order]
    tokens: list[list[int]] = [[] for _ in ops]
    for position, (s, e) in enumerate(zip(starts, ends)):
        if e <= s:
            continue
        k = bisect.bisect_right(lows, e - 1) - 1
        best, best_overlap = None, 0
        for j in (k - 1, k):
            if 0 <= j < len(order):
                lo, hi = char_spans[order[j]]
                overlap = min(e, hi) - max(s, lo)
                if overlap > best_overlap:
                    best, best_overlap = order[j], overlap
        if best is not None and 2 * best_overlap >= (e - s):
            tokens[best].append(position)
    return tokens


# ------------------------------------------------------------------------------------ attribution


def attribute_op_credit(
    trace: Mapping[str, object],
    weighted_terms: Mapping[int, float],
    evidence: Sequence[set],
    *,
    room: bool = True,
) -> dict:
    """Route one write's weighted question terms to its operations.

    ``weighted_terms``: ``{q: weight x measured term}`` (``weighted_terms_out``); ``evidence[q]`` the
    question's evidence turn ids. Only APPLIED ops can cause anything. For question q:

    * edit ops ``T_e(q)``: UPDATE/DELETE whose target cited q's evidence before the write (current text
      or history; ``target_spans``) - they changed an entry citing q, the touch test of
      ``question_affected_by_write``. The target's citations are not the op's choice, so when
      ``T_e(q)`` is not empty the term is split EQUALLY over ``T_e(q)`` and the ops whose own
      citations hold q's evidence (each is a cause of the change).
    * otherwise (a stored fact): the ops whose own citations (``new_spans``) hold q's evidence claim
      the PRECISION of their citation (evidence turns cited / turns cited); claims are scaled down only
      when they sum above 1, the rest stays unattributed, so citing more turns cannot grow a claim.

    Refused, invalid and already-in-effect (re-sent) items cause nothing (credit 0). A freeing op
    (DELETE, shortening UPDATE) additionally receives the own credit of the later ops of the same write
    that fit only because of it (``room_counterfactual`` on this write, the store's own rules; both
    are but-for causes). Returns ``{"credit", "own", "unattributed", "shares", "room_from"}``;
    ``sum(own) + unattributed == sum(weighted_terms)``.
    """
    ops = list(trace.get("ops") or [])
    applied = [i for i, op in enumerate(ops) if op.get("status") == "applied"]

    def own_spans(op):
        if "new_spans" in op:
            return set(op.get("new_spans") or [])
        return set(op.get("spans") or []) if op.get("kind") == "add" else set()

    def target_spans(op):
        if "target_spans" in op:
            return set(op.get("target_spans") or [])
        return set(op.get("spans") or []) if op.get("kind") == "delete" else set()

    shares: list[dict] = [{} for _ in ops]
    unattributed = 0.0
    for q, term in weighted_terms.items():
        term = float(term)
        ev = evidence[int(q)]
        given = 0.0
        if ev:
            edits = [i for i in applied if ops[i].get("kind") in ("update", "delete") and target_spans(ops[i]) & ev]
            citing = {i: own_spans(ops[i]) for i in applied}
            citing = {i: spans for i, spans in citing.items() if spans & ev}
            if edits:
                causes = sorted(set(edits) | set(citing))
                for i in causes:
                    shares[i][int(q)] = 1.0 / len(causes)
                given = 1.0
            elif citing:
                claims = {i: len(spans & ev) / len(spans) for i, spans in citing.items()}
                total = sum(claims.values())
                scale = 1.0 / total if total > 1.0 else 1.0
                for i, claim in claims.items():
                    shares[i][int(q)] = claim * scale
                    given += claim * scale
        unattributed += term * (1.0 - given)
    own = [sum(float(weighted_terms[q]) * s for q, s in shares[i].items()) for i in range(len(ops))]
    credit = list(own)
    room_from: list[list] = [[] for _ in ops]
    if room:
        one = [dict(trace)]
        for i in applied:
            if op_frees_room(ops[i]) <= 0:
                continue
            enabled = room_counterfactual(one, {(0, i)})["enabled"]
            for w, j in enabled:
                if w == 0 and j != i and own[j] != 0.0:
                    credit[i] += own[j]
                    room_from[i].append((j, own[j]))
    return {"credit": credit, "own": own, "unattributed": unattributed, "shares": shares, "room_from": room_from}


# ---------------------------------------------------------------------------------------- residuals


OP_CREDIT_SCOPES = ("causal", "local")


def op_credit_residuals(
    op_credits: Sequence[Optional[Sequence[float]]], weight: float = 1.0, scope: str = "causal",
) -> list:
    """Per branch, the residual of each op at one write position (None where the branch has no ops data).

    ``op_credits[b]``: branch b's per-op attributed credits, every item of the write in the store's
    order (applied or not), or None (trace unavailable, token mapping failed, or an invalid/rejected
    write: those rows keep the sequence advantage only, as the invalid cap requires). ``kappa =
    (n-1)/n`` (GRPO's self-inclusive mean is kappa times the leave-one-out one); ``mu_-b`` is the
    other branches' credit per op. Nothing in a baseline comes from branch b's own later tokens.

    * ``causal`` (default): ``rho_bk = -w * kappa * (P_bk - Pbar_-b(k))``, ``P_bk`` the credit of the
      ops before op k and ``Pbar_-b(k)`` the other branches' mean credit of their first k ops. It
      removes the earlier ops' credit from op k's tokens; ``P_bk`` is fixed before op k is written and
      ``Pbar_-b(k)`` depends only on k (also fixed) and the other branches, so the residual is a
      baseline: the expected gradient is the sequence estimator's exactly, and E[rho] = 0 at every k.
    * ``local``: ``rho_bk = w * kappa * [(c_bk - mu_-b) - (C_b - Ctilde_-b)]`` (``Ctilde_-b`` the
      other branches' op-weighted mean row credit): the op keeps only its own credit. Lower variance;
      the later ops' credit it drops is biased by op k's influence on them.
    """
    if scope not in OP_CREDIT_SCOPES:
        raise ValueError(f"writer_op_credit_scope must be one of {OP_CREDIT_SCOPES}, got {scope!r}")
    n = len(op_credits)
    kappa = (n - 1) / n if n > 1 else 0.0
    totals = [None if c is None else float(sum(c)) for c in op_credits]
    counts = [None if c is None else len(c) for c in op_credits]
    out: list = []
    for b, credits in enumerate(op_credits):
        others = [o for o in range(n) if o != b and totals[o] is not None]
        n_ops = sum(counts[o] for o in others)
        if credits is None:
            out.append(None)
            continue
        if not others or weight == 0.0 or not n_ops:
            out.append([0.0] * len(credits))
            continue
        mu = sum(totals[o] for o in others) / n_ops
        if scope == "causal":
            row, prefix = [], 0.0
            for k, c in enumerate(credits):
                baseline = sum(sum(op_credits[o][:k]) for o in others) / len(others)
                row.append(-float(weight) * kappa * (prefix - baseline))
                prefix += float(c)
            out.append(row)
            continue
        ctilde = sum(counts[o] * totals[o] for o in others) / n_ops
        row_term = totals[b] - ctilde
        out.append([float(weight) * kappa * ((float(c) - mu) - row_term) for c in credits])
    return out


def residual_row(length: int, op_tokens: Sequence[Sequence[int]], residuals: Sequence[float]):
    """A response-length list holding each op's residual on its tokens (0 elsewhere)."""
    row = [0.0] * int(length)
    for tokens, value in zip(op_tokens, residuals):
        for t in tokens:
            if 0 <= t < length:
                row[t] = float(value)
    return row


# ------------------------------------------------------------------------------ trainer entry point

OP_CREDIT_METRIC_PREFIX = "memsp/writer_credit/op_"


def writer_op_residual_rows(
    action_rows: Sequence[Sequence[Mapping[str, object]]],
    tokenizer,
    questions: Sequence[Mapping[str, object]],
    *,
    weight: float = 1.0,
    scope: str = "causal",
) -> tuple[list, dict]:
    """Per-token residual rows for every writer row of one episode, and ``memsp/writer_credit/op_*`` metrics.

    ``action_rows[p][b]``: ``{"token_ids", "length" (response width), "trace" (op trace or None),
    "feedback_log", "bad" (contract-invalid or rejected), "terms" ({q: weighted term}), "reward"
    (the final, capped reward placed on the row), "trainable"}``. Rows that are not trainable, bad,
    without a trace or whose tokens cannot be mapped get an all-zero residual (the sequence advantage
    only). Metrics compare each op token's advantage ``A_b + rho`` with the row's sequence advantage
    ``A_b = R_b - mean R`` (raw units; the batch scale is positive and the clip keeps signs).
    """
    from quarl.memsp.writer_env import writer_feedback_texts, writer_feedback_was_sent

    evidence = [{str(e) for e in (q.get("evidence_ids") or [])} for q in questions]
    out: list = []
    stats = {"rows": 0, "mapped": 0, "op_tokens": 0, "flip": 0, "new": 0, "edit_tokens": 0,
             "edit_seq": 0.0, "edit_op": 0.0, "terms_abs": 0.0, "attributed_abs": 0.0, "residual_sum": 0.0,
             "ops": 0, "edit_flip": 0, "room_ops": 0}
    for rows in action_rows:
        trainable = [b for b, row in enumerate(rows) if row.get("trainable")]
        mean_reward = (
            sum(float(rows[b]["reward"]) for b in trainable) / len(trainable) if trainable else 0.0
        )
        credits: list = [None] * len(rows)
        token_sets: list = [None] * len(rows)
        kinds: list = [None] * len(rows)
        for b, row in enumerate(rows):
            if not row.get("trainable"):
                continue
            stats["rows"] += 1
            trace = row.get("trace")
            if not isinstance(trace, Mapping) or row.get("bad"):
                continue
            log = row.get("feedback_log")
            tokens = writer_op_token_spans(
                list(row["token_ids"]), tokenizer, trace,
                feedback_texts=writer_feedback_texts(log),
                feedback_used=writer_feedback_was_sent(log) if log is not None else None,
            )
            if tokens is None:
                continue
            terms = {int(q): float(t) for q, t in (row.get("terms") or {}).items()}
            attribution = attribute_op_credit(trace, terms, evidence)
            stats["mapped"] += 1
            stats["terms_abs"] += sum(abs(t) for t in terms.values())
            stats["attributed_abs"] += sum(abs(c) for c in attribution["own"])
            stats["room_ops"] += sum(1 for r in attribution["room_from"] if r)
            # causal: op k's tokens already keep every later op's credit, the room it made included;
            # local: the in-write room routing restores the credit of the ops a freeing op enabled
            credits[b] = attribution["own"] if scope == "causal" else attribution["credit"]
            token_sets[b] = tokens
            kinds[b] = [op.get("kind") for op in trace["ops"]]
        residuals = op_credit_residuals(credits, weight, scope)
        action_out = []
        for b, row in enumerate(rows):
            length = int(row["length"])
            if residuals[b] is None or token_sets[b] is None:
                action_out.append([0.0] * length)
                continue
            action_out.append(residual_row(length, token_sets[b], residuals[b]))
            seq = float(row["reward"]) - mean_reward
            for tokens, value, kind in zip(token_sets[b], residuals[b], kinds[b]):
                stats["ops"] += 1
                n_tok = len(tokens)
                total = seq + value
                stats["op_tokens"] += n_tok
                stats["residual_sum"] += value * n_tok
                flipped = (seq > 0 > total) or (seq < 0 < total)
                stats["flip"] += n_tok if flipped else 0
                stats["new"] += n_tok if (seq == 0.0 and total != 0.0) else 0
                if kind in ("update", "delete"):
                    stats["edit_tokens"] += n_tok
                    stats["edit_seq"] += seq * n_tok
                    stats["edit_op"] += total * n_tok
                    stats["edit_flip"] += n_tok if flipped else 0
        out.append(action_out)
    p = OP_CREDIT_METRIC_PREFIX
    metrics = {
        f"{p}mapped_row_share": stats["mapped"] / stats["rows"] if stats["rows"] else 0.0,
        f"{p}tokens": float(stats["op_tokens"]),
        f"{p}sign_flip_token_share": stats["flip"] / stats["op_tokens"] if stats["op_tokens"] else 0.0,
        f"{p}new_signal_token_share": stats["new"] / stats["op_tokens"] if stats["op_tokens"] else 0.0,
        f"{p}residual_token_mean": stats["residual_sum"] / stats["op_tokens"] if stats["op_tokens"] else 0.0,
        f"{p}attributed_term_share": (
            stats["attributed_abs"] / stats["terms_abs"] if stats["terms_abs"] else 0.0
        ),
        f"{p}room_enabled_ops": float(stats["room_ops"]),
    }
    if stats["edit_tokens"]:
        metrics.update({
            f"{p}edit_tokens": float(stats["edit_tokens"]),
            f"{p}edit_adv_mean_sequence": stats["edit_seq"] / stats["edit_tokens"],
            f"{p}edit_adv_mean_op": stats["edit_op"] / stats["edit_tokens"],
            f"{p}edit_sign_flip_token_share": stats["edit_flip"] / stats["edit_tokens"],
        })
    return out, metrics
