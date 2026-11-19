"""The memory store's answer to a writer transaction (2026-10-12).

User: "if we reject something it must be returned to the writer as feedback,
but don't train on the feedback tokens"; "a free system", no hand-made rules;
"take all ops first ... the post feedback needs to be on what was cancelled
only, and we need to tell which exactly".

The store applies a transaction operation by operation (``apply_ops_locally``:
invalid items, turns that are not in the session, ids that are not in the
memory, an entry too long for the search index and an ADD/UPDATE that does not
fit the budget are not applied; everything else is). When something was not
applied it answers with an ``<information>`` block (inserted by the rollout
like a search result, so it is loss-masked and never trained on) naming each
such operation and why, with the memory's token use, the tokens free and, when
something did not fit, the store's mechanics (a delete frees an entry's tokens,
an update replaces its text; 2026-10-13). The writer then continues
the same reply with a follow-up transaction holding only what it still wants;
the store applies it on top. When everything was applied the store says
nothing. The store reports facts only; it never decides what to keep.

2026-10-17 (``memsp.writer_feedback_turn``): ``inline`` (above, the default) puts the
answer inside the open assistant turn; ``new_turn`` ends the assistant turn after
the transaction, sends the answer (the same ``<information>`` text) as a new
user-role message, as Qwen3's native multi-turn tool use returns a tool result,
and the follow-up is a new assistant turn opened by the chat template like every
reply. Everything else is the same: the store, the answer, the retry count, the
merge and the credit; the environment text stays loss-masked. Ledger 117/127/
131/136: inline follow-ups never opened a <think> (0 of 341) and some degenerated
into countdown DELETE loops right after the answer (the live 4B run: growing).

A reply's transactions are therefore one write: ``merged_writer_transaction``
turns them into the single equivalent transaction (the operations the store
applied from the earlier ones, then the last one as written), which the
trainer parses, applies and credits exactly like a reply without feedback.

An operation of a follow-up that is identical, as written, to one the store
already applied from this reply is already in effect: the store does not apply
it a second time (``_already_in_effect``, used by the store's review and by the
merge alike). 2026-10-13 (live runs): follow-ups usually re-sent the ADDs the
first transaction had already applied, so the merged write held them twice
(+0.34 to +1.70 duplicate facts per answered write; 15 of 44 validation
follow-ups re-sent the same ADDs with no recovery).
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

INFORMATION_RE = re.compile(r"<information>.*?</information>", re.DOTALL)
# 2026-11-19: orphan closers right after the leading block are consumed with it. r4-long step 27: 89% of proposer
# replies were "<think>\n</think>\n\n</think>\n\n{valid JSON}"; the stray second closer made 81% of the step's
# proposals unreadable (reward 0) and the next two proposer updates had 4-8x the usual gradient norm.
LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*(?:</think>\s*)*", re.DOTALL | re.IGNORECASE)
_ITEM_ERROR_RE = re.compile(r"^operation_(\d+)_(.+)$")
_ITEM_PROBLEMS = {
    "not_object": "is not a JSON object",
    "invalid_kind": "has no valid \"op\" (add, update or delete)",
    "invalid_fields": "does not have exactly the fields of its kind",
    "invalid_id": "has an id that is not a memory id (m<number>)",
    "invalid_text": "has no text",
    "invalid_spans": "has no valid source_span_ids",
    "too_many_operations": "is past the operation limit",
}


def strip_leading_think(text: str) -> str:
    """Remove one leading <think>...</think> block, if present.

    Single-turn roles (writer, session proposer, verifiers) have exactly one native
    reasoning block before their JSON/verdict. Qwen3's <think>/</think> are ordinary
    vocabulary tokens, so they survive decoding as literal text and must be removed
    before the strict JSON parse. Stray extra closers directly after the block go
    with it. A malformed/unclosed <think> or one embedded mid-response is left
    as-is and still rejected downstream.
    """
    return LEADING_THINK_RE.sub("", text, count=1)


def writer_feedback_texts(events: Any) -> Optional[List[str]]:
    """The exact store answers of one reply, in order, from the rollout's event log (None without a log)."""
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return None
    return [
        str(event["feedback_text"]) for event in events
        if isinstance(event, Mapping) and event.get("feedback_sent") and event.get("feedback_text") is not None
    ]


FEEDBACK_TURNS = ("inline", "new_turn")


def writer_store_message(feedback: str) -> str:
    """The store's answer as the content of its own message (``new_turn``): the inline block's text."""
    return f"<information>\n{feedback}</information>"


def writer_feedback_turn(env: Optional[Mapping[str, Any]]) -> str:
    """How a row's store answers are rendered (``feedback_turn`` of its store state; default inline)."""
    form = str((env or {}).get("feedback_turn") or "inline")
    if form not in FEEDBACK_TURNS:
        raise ValueError(f"writer_env feedback_turn must be one of {FEEDBACK_TURNS}, got {form!r}")
    return form


def _turn_frames(prefix_key: str) -> List[str]:
    """How the turn boundary before a ``prefix_key`` turn decodes, special tokens kept or skipped.

    Every chat template that closes turns (only those can render ``new_turn``), independent
    of the template this process selected.
    """
    from quarl.utils.chat_template import QuarkChatTemplate

    frames = []
    for config in QuarkChatTemplate.TEMPLATES.values():
        if not config.get("turn_end"):
            continue
        frame = config["turn_end"] + config[prefix_key]
        frames += [frame, re.sub(r"<\|[^|<>]*\|>", "", frame)]
    return sorted(dict.fromkeys(frames), key=len, reverse=True)


def _strip_new_turn_frames(parts: List[str]) -> List[str]:
    """Remove the turn boundaries around each store answer that was its own message.

    A new-turn answer decodes as "<transaction>" + "\\nuser\\n" | answer | "\\nassistant\\n"
    + "<follow-up>" (special tokens skipped, as the trainer decodes) or with the
    "<|im_end|>"/"<|im_start|>" tokens kept. Both boundaries must be present; an
    inline answer is followed by a blank line, never by an assistant header.
    """
    before, after = _turn_frames("user_prefix"), _turn_frames("assist_prefix")
    parts = list(parts)
    for index in range(len(parts) - 1):
        head = next((frame for frame in before if parts[index].endswith(frame)), None)
        tail = next((frame for frame in after if parts[index + 1].startswith(frame)), None)
        if head is not None and tail is not None:
            parts[index] = parts[index][: -len(head)]
            parts[index + 1] = parts[index + 1][len(tail):]
    return parts


def writer_attempts(text: str, feedback_texts: Optional[Sequence[str]] = None) -> List[str]:
    """The transactions of one writer reply, in order (reasoning removed).

    The store's answers split the reply. A reply that ends right after an answer
    (no room left, or the writer stopped) has no follow-up transaction.

    With ``feedback_texts`` (the answers the rollout actually sent) the reply is
    split at exactly those answers, so an ``<information>`` block the writer
    wrote itself (its prompt names the tag) is never taken for the store's.
    Without them every ``<information>`` block splits (archived batches).
    An answer sent as its own message (``new_turn``) is split the same way and
    the turn boundaries around it are removed, so each follow-up turn's own
    leading reasoning is removed like the first's.
    """
    text = str(text or "")
    if feedback_texts is None:
        parts = INFORMATION_RE.split(text)
    else:
        parts, rest = [], text
        for feedback in feedback_texts:
            marker = writer_store_message(feedback)
            head, found, rest = rest.partition(marker)
            if not found:
                raise ValueError("a store answer the rollout sent is not in the decoded writer reply")
            parts.append(head)
        parts.append(rest)
    attempts = [strip_leading_think(part).strip() for part in _strip_new_turn_frames(parts)]
    if len(attempts) > 1 and not attempts[-1]:
        attempts.pop()
    return attempts


def _token_total(entries: Sequence[Mapping[str, Any]], count_tokens: Callable[[str], int]) -> int:
    from quarl.memsp.stage2_prompts import charged_text

    return sum(count_tokens(charged_text(dict(entry))) for entry in entries)


def _unreadable_detail(text: str, code: str) -> str:
    """Why a transaction could not be read, with the JSON parser's own message and position.

    2026-10-13 (ms20 step-5 validation): told only "invalid_json", the writer sent the
    same transaction again with the same missing final brace.
    """
    if code != "invalid_json":
        return code
    text = text.strip()
    if not text:
        return "invalid_json: the transaction is empty"
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return f"invalid_json: {error.msg} at character {error.pos} of {len(text)}"
    except (TypeError, ValueError):
        pass
    return code


def _already_in_effect(item: Any, carried: Sequence[Mapping[str, Any]]) -> bool:
    """Whether ``item`` is, as written, an operation the store already applied from this reply.

    Applied operations are kept exactly as written (``parse_ops`` copies the item), so
    equality is the comparison: same ``op`` and text/source_span_ids for an add, same
    id/text/spans for an update, same id for a delete. Such an operation is in effect
    already; applying it again would duplicate an entry or address a deleted id.
    """
    return isinstance(item, Mapping) and any(item == op for op in carried)


def _citation_problem(cited, sessions: Sequence[Mapping[str, Any]], memory_ids: Optional[Sequence[str]] = None) -> str:
    """Which cited ids are not turns of the written session(s), and which turns exist.

    2026-10-13 (ms20 step-5 validation): told only that its list was "not all turns of the
    session", the writer sent the same list again.
    """
    turns = {
        f"{session['session_id']}:{index}"
        for session in sessions for index in range(1, len(session.get("turns", [])) + 1)
    }
    if not isinstance(cited, list) or not cited:
        return "it cites no source_span_ids"
    # 2026-10-18 (memory citations): an id of a displayed entry is a valid citation too
    citable = turns | {str(value) for value in (memory_ids or [])}
    unknown = [str(value) for value in cited if str(value).strip() not in citable]
    ranges = ", ".join(
        f"{session['session_id']}:1 to {session['session_id']}:{len(session.get('turns', []))}"
        for session in sessions
    )
    if memory_ids is not None:
        return (
            f"it cites {unknown}, which {'is' if len(unknown) == 1 else 'are'} neither "
            f"{'a turn' if len(unknown) == 1 else 'turns'} of the session being written (its turns are {ranges}) "
            f"nor {'the id' if len(unknown) == 1 else 'ids'} of a memory entry shown for this write"
        )
    return (
        f"it cites {unknown}, which {'is' if len(unknown) == 1 else 'are'} not {'a turn' if len(unknown) == 1 else 'turns'} "
        f"of the session being written (its turns are {ranges})"
    )


def review_writer_transaction(
    attempt: str,
    *,
    entries: Sequence[Mapping[str, Any]],
    sessions: Sequence[Mapping[str, Any]],
    budget_tokens: int,
    count_tokens: Callable[[str], int],
    next_id: int = 0,
    entry_token_limit: Optional[int] = None,
    count_entry_tokens: Optional[Callable[[str], int]] = None,
    carried_ops: Sequence[Mapping[str, Any]] = (),
    addressable_ids: Optional[Sequence[str]] = None,
    memory_citations: bool = False,
) -> Dict[str, Any]:
    """What the store does with this transaction, operation by operation.

    ``memory_citations`` (2026-10-18, stage2_prompts.WRITER_MEMORY_CITATIONS): an ADD/UPDATE may
    cite the id of an addressable shown entry, resolved to that entry's turns and dates.

    ``entries`` is the memory the writer was shown; ``carried_ops`` are the
    operations the store already applied from this reply's earlier
    transactions (as written), so this one is judged on top of them. An item
    identical to one of them is already in effect: it counts as applied and
    is not applied again (nor carried twice).

    Returns ``ok`` (everything was applied as written), ``readable``,
    ``operations`` (items written), ``applied``, ``not_applied``
    ``[{"operation" (1-based), "op", "id"?, "reason", "tokens_needed"?}]``,
    ``applied_ops`` (``carried_ops`` plus this transaction's applied operations,
    as written), ``memory_tokens`` after it, ``budget_tokens`` and
    ``tokens_free`` (``budget_tokens - memory_tokens``, never negative: the
    room an ADD or lengthening UPDATE has after the applied operations).

    ``items`` (2026-10-15, for the writer room credit's counterfactual replay):
    one record per item written, in order, ``{"operation" (1-based), "status"
    ("applied" | "in_effect" | "not_applied"), "cause" (for not_applied:
    "invalid" | "provenance" | "not_addressable" | "unknown_id" |
    "entry_limit" | "budget"), "op" (the staged operation with provenance;
    absent for unparsable items), "id" (an applied ADD's new id, or the
    target), "dup_of" (in_effect: index into ``carried_ops``)}``. It restates
    the decisions above; nothing here changes what the store applies.
    """
    from quarl.memsp.stage2_prompts import (
        apply_ops_locally,
        attach_provenance,
        drop_invalid_provenance_ops,
        parse_ops,
    )

    carried = [dict(op) for op in carried_ops]
    # entries an ADD/UPDATE may cite by id (memory_citations): the addressable shown memory
    citable = None
    if memory_citations:
        allowed = {str(value) for value in addressable_ids} if addressable_ids is not None else None
        citable = [
            dict(entry) for entry in entries
            if entry.get("id") and (allowed is None or str(entry.get("id")) in allowed)
        ]
    carried_staged = [attach_provenance(dict(op), list(sessions), citable) for op in carried]

    def apply(staged):
        return apply_ops_locally(
            [dict(entry) for entry in entries], carried_staged + staged, int(budget_tokens), int(next_id),
            count_tokens=count_tokens,
            entry_token_limit=entry_token_limit,
            count_entry_tokens=count_entry_tokens,
        )

    result: Dict[str, Any] = {
        "ok": False, "readable": False, "operations": 0, "applied": 0, "not_applied": [],
        "applied_ops": carried, "budget_tokens": int(budget_tokens), "items": [],
    }
    items_at: Dict[int, Dict[str, Any]] = {}
    ops, diagnostics = parse_ops(
        strip_leading_think(str(attempt or "")), return_diagnostics=True, memory_citations=memory_citations,
    )
    if not diagnostics.get("envelope_valid"):
        bank, _next, _stats = apply([])
        result["memory_tokens"] = _token_total(bank, count_tokens)
        result["tokens_free"] = max(0, int(budget_tokens) - int(result["memory_tokens"]))
        result["unreadable"] = _unreadable_detail(
            strip_leading_think(str(attempt or "")), str(diagnostics.get("error") or "unreadable")
        )
        return result
    result["readable"] = True
    raw_count = int(diagnostics.get("raw_operations", len(ops)))
    result["operations"] = raw_count
    not_applied: List[Dict[str, Any]] = result["not_applied"]

    invalid_at: Dict[int, str] = {}
    for error in diagnostics.get("operation_errors") or []:
        match = _ITEM_ERROR_RE.match(str(error))
        if match:
            invalid_at[int(match.group(1))] = _ITEM_PROBLEMS.get(match.group(2), match.group(2))
    for position, problem in invalid_at.items():
        not_applied.append({"operation": position + 1, "reason": f"this item {problem}"})
        items_at[position] = {"operation": position + 1, "status": "not_applied", "cause": "invalid"}
    positions = [position for position in range(raw_count) if position not in invalid_at]
    if len(positions) != len(ops):  # the parser and its error list always agree; never guess
        raise ValueError("parse_ops returned operations that do not match its error list")

    kept, dropped_provenance = drop_invalid_provenance_ops(list(ops), list(sessions), citable)
    dropped_identities = {id(op) for op in dropped_provenance}
    allowed_targets = (
        {str(value) for value in addressable_ids}
        if addressable_ids is not None else None
    )
    staged, staged_positions, staged_ops = [], [], []
    for position, op in zip(positions, ops):
        if _already_in_effect(op, carried):
            result["applied"] += 1
            dup_of = next(index for index, done in enumerate(carried) if done == op)
            items_at[position] = {
                "operation": position + 1, "status": "in_effect", "dup_of": dup_of,
                "op": carried_staged[dup_of],
                **({"id": op["id"]} if op.get("id") else {}),
            }
            continue
        if id(op) in dropped_identities:
            not_applied.append({
                "operation": position + 1, "op": op["op"],
                "reason": _citation_problem(
                    op.get("source_span_ids"), sessions,
                    [str(entry.get("id")) for entry in citable] if citable is not None else None,
                ),
                **({"id": op["id"]} if op.get("id") else {}),
            })
            items_at[position] = {"operation": position + 1, "status": "not_applied", "cause": "provenance"}
            continue
        if (
            allowed_targets is not None
            and op.get("op") in {"update", "delete"}
            and str(op.get("id")) not in allowed_targets
        ):
            not_applied.append({
                "operation": position + 1, "op": op["op"], "id": op.get("id"),
                "reason": (
                    f"{op.get('id')} is not an addressable id from the memory "
                    "shown for this write"
                ),
            })
            items_at[position] = {
                "operation": position + 1, "status": "not_applied", "cause": "not_addressable",
            }
            continue
        staged.append(attach_provenance(dict(op), list(sessions), citable))
        staged_positions.append(position)
        staged_ops.append(op)

    bank, _next, stats = apply(staged)
    memory_tokens = _token_total(bank, count_tokens)
    tokens_free = max(0, int(budget_tokens) - int(memory_tokens))
    first_over_budget = True
    for outcome, position, op, staged_op in zip(
        stats["op_results"][len(carried_staged):], staged_positions, staged_ops, staged,
    ):
        items_at[position] = {
            "operation": position + 1,
            "status": "applied" if outcome["applied"] else "not_applied",
            "cause": None if outcome["applied"] else outcome["reason"],
            "op": staged_op,
            **({"id": outcome["id"]} if outcome.get("id") else {}),
        }
        if outcome["applied"]:
            result["applied"] += 1
            result["applied_ops"].append(dict(op))
            continue
        item: Dict[str, Any] = {"operation": position + 1, "op": op["op"]}
        if op.get("id"):
            item["id"] = op["id"]
        if outcome["reason"] == "unknown_id":
            item["reason"] = f"there is no entry {op.get('id')} in the memory at this point"
        elif outcome["reason"] == "entry_limit":
            item["reason"] = (
                f"its entry would be longer than the search index accepts ({entry_token_limit} tokens)"
            )
        else:
            # 2026-10-13: the exact situation, as facts: what this operation needs and
            # what is free after the applied operations (the state a follow-up faces).
            # 2026-10-16 (memory store audit): a DELETE or shortening UPDATE written AFTER
            # the first refused operation frees room that came too late for it, so "it does
            # not fit (needs X; Y free)" could read X <= Y (2 of 838 live first refusals).
            # The answer then says why: the room came after it. tokens_free keeps its one
            # meaning everywhere (free after the applied operations).
            needed = int(outcome["tokens"])
            if not first_over_budget:
                why = "an earlier operation did not fit the memory budget (operations apply in order; "
            elif needed <= tokens_free:
                why = (
                    "it did not fit the memory budget when it was applied; the room later operations of "
                    "this transaction freed came after it (operations apply in order; "
                )
            else:
                why = "it does not fit the memory budget ("
            item["reason"] = f"{why}needs {needed} tokens; {tokens_free} free)"
            item["tokens_needed"] = needed
            item["tokens_free"] = tokens_free
            first_over_budget = False
        not_applied.append(item)
    not_applied.sort(key=lambda item: item["operation"])
    result["items"] = [items_at[position] for position in sorted(items_at)]
    result["memory_tokens"] = memory_tokens
    result["tokens_free"] = tokens_free
    result["ok"] = not not_applied
    return result


MEMORY_MECHANICS = (
    "memory tokens count only the current text of each entry (ids and dates are not counted); "
    "a delete frees its entry's tokens; an update replaces its entry's text with the new text, "
    "and the old text no longer counts"
)


def writer_env_column(extra_info) -> Optional[list]:
    """Per-row store state for the rollout (``extra_info["writer_env"]``), or None when no row has one.

    The trainer hands the rollout a trimmed batch and ``extra_info`` stays
    behind, so the store state must travel as its own column. ms19 v35 did not
    send it: the store answered 0 of 37 rejected writes in a step.
    """
    if extra_info is None:
        return None
    column = [info.get("writer_env") if isinstance(info, Mapping) else None for info in extra_info]
    return column if any(column) else None


def writer_feedback_was_sent(events: Any) -> bool:
    """Whether the rollout, rather than the policy text, emitted store feedback."""
    return bool(
        isinstance(events, Sequence)
        and not isinstance(events, (str, bytes))
        and any(
            isinstance(event, Mapping) and bool(event.get("feedback_sent"))
            for event in events
        )
    )


def writer_feedback_text(review: Mapping[str, Any]) -> str:
    """The store's answer when something was not applied (rendered inside <information>).

    Facts only, never advice: the memory's token use after the applied operations,
    the budget, the tokens free, and -- once per answer, when an operation did not
    fit -- how the store's tokens work (``mechanics``: a delete frees an entry's
    tokens, an update replaces its text and the old text no longer counts).
    2026-10-13: before this the answer never said that room can be made; DELETE
    was never used and the writer learned to UPDATE less.
    """
    if not review.get("readable"):
        payload: Dict[str, Any] = {
            "result": "nothing applied: the reply is not one JSON object {\"operations\": [...]} "
                      f"after your reasoning ({review.get('unreadable')})",
        }
    else:
        payload = {
            "result": f"applied {int(review['applied'])} of {int(review['operations'])} operations",
            "not_applied": list(review.get("not_applied") or []),
        }
    memory_tokens = int(review["memory_tokens"])
    budget_tokens = int(review["budget_tokens"])
    payload["memory_tokens"] = memory_tokens
    payload["budget_tokens"] = budget_tokens
    payload["tokens_free"] = int(review.get("tokens_free", max(0, budget_tokens - memory_tokens)))
    if any("tokens_needed" in item for item in (review.get("not_applied") or [])):
        payload["mechanics"] = MEMORY_MECHANICS
    return json.dumps(payload, ensure_ascii=False)


def merged_writer_transaction(
    reply: str,
    *,
    entries: Sequence[Mapping[str, Any]],
    sessions: Sequence[Mapping[str, Any]],
    budget_tokens: int,
    count_tokens: Callable[[str], int],
    next_id: int = 0,
    entry_token_limit: Optional[int] = None,
    count_entry_tokens: Optional[Callable[[str], int]] = None,
    addressable_ids: Optional[Sequence[str]] = None,
    feedback_texts: Optional[Sequence[str]] = None,
    memory_citations: bool = False,
) -> str:
    """The single transaction equivalent to a writer reply (JSON text for ``parse_ops``).

    A reply without a store answer is returned as written (reasoning removed).
    Otherwise: the operations the store applied from every transaction but the
    last, in order, followed by the last transaction's items exactly as
    written, minus those identical to an applied operation (already in effect;
    the store does not apply them again). Applying it in order from the shown
    memory gives the same memory as applying the reply's transactions one
    after another, because the operations the store did not apply changed
    nothing. An unreadable last transaction counts as one invalid item, so the
    write is not contract-valid.
    """
    attempts = writer_attempts(reply, feedback_texts)
    if len(attempts) == 1:
        return attempts[0]
    carried: List[Dict[str, Any]] = []
    for attempt in attempts[:-1]:
        carried = review_writer_transaction(
            attempt, entries=entries, sessions=sessions, budget_tokens=budget_tokens,
            count_tokens=count_tokens, next_id=next_id, entry_token_limit=entry_token_limit,
            count_entry_tokens=count_entry_tokens, carried_ops=carried,
            addressable_ids=addressable_ids, memory_citations=memory_citations,
        )["applied_ops"]
    last = attempts[-1].strip()
    try:
        payload = json.loads(last)
        items = payload["operations"] if isinstance(payload, dict) and set(payload) == {"operations"} else None
    except (json.JSONDecodeError, TypeError):
        items = None
    if not isinstance(items, list):
        items = [last]
    items = [item for item in items if not _already_in_effect(item, carried)]
    return json.dumps({"operations": carried + items}, ensure_ascii=False)
