"""Stage-2 (M6) shared writer-ops prompt and op parsing.

The writer maintains an EXISTING memory store across sessions: it reads the store
(entries with ids) plus the newly ingested session(s), and emits ADD/UPDATE/DELETE
ops. Shared by the prefix-cache builder, the stage-2 dataset builder, and the
trainer so prompts and parsing never drift apart.
"""

import json
import re
import threading
from datetime import timedelta
from dateutil import parser as date_parser
from typing import Dict, List, Tuple

WRITER_OPS_SYSTEM = (
    "You are a careful long-term memory maintainer. Preserve atomic factual evidence "
    "across an ongoing conversation while staying within the memory budget."
)

# These are anti-degeneration ceilings, not content targets. Across 704 saved
# validation-writer sessions from Stage-4 V68/V93, the largest contract-valid
# transaction contained 31 ADDs, 11 UPDATEs, and 1 DELETE. The failing sessions
# instead repeated the same item or target until the generation envelope ended.
# Keeping a margin above every observed valid response lets the JSON grammar
# force arrays closed before a repetition loop can consume the whole response.
WRITER_MAX_ADD_OPS = 40
WRITER_MAX_UPDATE_OPS = 24
WRITER_MAX_DELETE_OPS = 8

# One authoritative machine-readable form of the writer contract. The prompt
# below describes this exact bare JSON object: no XML/Markdown envelope and no
# second serialization layer. SGLang's native reasoning-parser integration
# leaves the reasoning prefix unconstrained and applies this schema only after
# the tokenizer's </think> token; no custom token masks or log-prob handling.
WRITER_OPS_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["add", "update", "delete"],
    "properties": {
        "add": {
            "type": "array", "maxItems": WRITER_MAX_ADD_OPS,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["text", "source_span_ids"],
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "source_span_ids": {
                        "type": "array", "minItems": 1,
                        "items": {"type": "string", "pattern": r"^s\d+:\d+$"},
                    },
                },
            },
        },
        "update": {
            "type": "array", "maxItems": WRITER_MAX_UPDATE_OPS,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["id", "update_kind", "text", "source_span_ids"],
                "properties": {
                    "id": {"type": "string", "pattern": r"^m[1-9]\d*$"},
                    "update_kind": {
                        "type": "string",
                        "enum": ["progression", "correction", "refinement"],
                    },
                    "text": {"type": "string", "minLength": 1},
                    "source_span_ids": {
                        "type": "array", "minItems": 1,
                        "items": {"type": "string", "pattern": r"^s\d+:\d+$"},
                    },
                },
            },
        },
        "delete": {
            "type": "array", "maxItems": WRITER_MAX_DELETE_OPS,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["id"],
                "properties": {
                    "id": {"type": "string", "pattern": r"^m[1-9]\d*$"},
                    # Optional. Names a surviving id whose content now fully
                    # covers this deleted entry's -- typically because a
                    # sibling UPDATE in the same transaction just rewrote
                    # that entry's text to include it (manual, ops-only
                    # consolidation: UPDATE the survivor + DELETE the
                    # redundant one, no dedicated CONSOLIDATE op needed).
                    # When present, the environment appends this entry's own
                    # content into the survivor's history before removing it,
                    # so nothing is silently lost even if the writer's
                    # judgment turns out wrong.
                    "absorbed_into": {"type": "string", "pattern": r"^m[1-9]\d*$"},
                },
            },
        },
    },
}

# A real chat-history demonstration teaches the response boundary more directly
# than another prose warning inside the task.  It is deliberately unrelated to
# LoCoMo and contains no hidden/reasoning tags: the model may reason natively on
# the actual task, but the demonstrated assistant turn itself starts with `{`
# and ends with `}`.  Parsing remains strict; this never repairs a rollout.
WRITER_OPS_DEMO_USER = """Format demonstration for an unrelated memory bank.
RETRIEVED EXISTING MEMORY WORKING SET:
(empty)

NEW SESSION(S):
[Session s900 — 10:00 am on 8 May, 2023]
[span_id=s900:1] Ava: I started a pottery class last Sunday.

Emit the memory transaction as one bare JSON object."""

WRITER_OPS_DEMO_ASSISTANT = (
    '{"add":[{"text":"Ava started a pottery class last Sunday",'
    '"source_span_ids":["s900:1"]}],"update":[],"delete":[]}'
)


def writer_ops_messages(task_prompt: str, *, native_thinking: bool = True) -> List[dict]:
    """Build one native few-shot writer chat without fabricating output tokens.

    ``/no_think`` is Qwen3's own user-prompt mode switch, not a fabricated
    reasoning prefix or output repair.  It is opt-in so a matched full-self-play
    arm can test whether native monologues are causing JSON truncation while the
    solver keeps its normal native reasoning and search behavior.
    """
    if not native_thinking:
        task_prompt = f"{task_prompt.rstrip()}\n\n/no_think"
    return [
        {"role": "system", "content": WRITER_OPS_SYSTEM},
        {"role": "user", "content": WRITER_OPS_DEMO_USER},
        {"role": "assistant", "content": WRITER_OPS_DEMO_ASSISTANT},
        {"role": "user", "content": task_prompt},
    ]


WRITER_REVIEW_TEMPLATE = """Review the draft memory transaction against the evidence below and emit one COMPLETE REPLACEMENT transaction. The draft is untrusted: it may be truncated, malformed, omit durable facts, lose exact answer-bearing details, use a wrong operation, or cite a wrong span.

Do a literal span-by-span coverage audit before responding. In particular, recover durable facts hidden in short follow-ups (for example, an answer such as "They were awestruck and humbled" must be resolved against the adjacent question), pronouns and demonstratives, question premises, exact list members, names, relationships, reasons, beliefs, quantities, places, and temporal wording. Preserve every truth-conditional qualifier and modality: `most reptiles` must not become `reptiles`; `might`, `considering`, `plans to`, `used to`, and `cannot` must not become completed or unconditional facts. Preserve distinct facts that could answer different questions as distinct atomic operations. A span may be left uncited only when it contains no new durable fact or when its full fact is already represented by the draft or retrieved bank. Do not invent information merely to cite every span.

Keep any correct draft operation. Fix or remove unsupported, duplicate, destructive, wrong-target, or lossy operations. ADD only facts absent from the retrieved bank. UPDATE only a displayed id when the old and new complete facts share the identical wording frame and differ solely in a numeric value; record every other progression/correction/refinement as a new ADD so the old dated fact remains independently retrievable. DELETE only a duplicate (exact wording or clear paraphrase) whose complete content survives elsewhere, an explicit retraction, or a redundant entry just folded into a sibling UPDATE via `absorbed_into`. Every ADD/UPDATE must cite only displayed NEW SESSION span ids that directly support it.

CURRENT BANK STATUS: {bank_tokens} of {budget} tokens already used ({bank_entries} entries total). The complete transaction is atomic: if its resulting bank exceeds {budget} tokens, every operation is rejected. Stay within the remaining budget by avoiding redundant facts and omitting facts already completely represented; never sacrifice answer-bearing detail merely to shorten text.

Return the `add`/`update`/`delete` arrays, even when empty. Emit only one compact bare JSON object with exactly the writer schema fields; this is a full replacement, not a patch, critique, ledger, Markdown block, or explanation.

PARSER DIAGNOSTIC FOR THE DRAFT:
{diagnostic}

RETRIEVED EXISTING MEMORY WORKING SET:
{memory}

NEW SESSION(S):
{sessions}

UNREFERENCED SPANS IN THE DRAFT (audit these; citation is not mandatory when non-durable/already covered):
{unreferenced_spans}

DRAFT TRANSACTION:
{draft}
"""


def writer_review_messages(
    *,
    memory: str,
    sessions: str,
    draft: str,
    diagnostic: str,
    unreferenced_spans: List[str],
    native_thinking: bool = False,
    budget: int | str = "unknown",
    bank_tokens: int | str = "unknown",
    bank_entries: int | str = "unknown",
) -> List[dict]:
    """Build the compact second-pass writer coverage/contract review chat.

    The reviewer sees literal raw evidence and the bounded edit working set, but
    not downstream questions or gold answers.  It therefore cannot leak the
    evaluation target into memory.  Its output is a complete replacement
    transaction and remains subject to the exact same fail-closed parser and
    provenance validation as a first-pass writer output.
    """
    task = WRITER_REVIEW_TEMPLATE.format(
        memory=memory,
        sessions=sessions,
        draft=str(draft).strip() or "(empty or truncated)",
        diagnostic=str(diagnostic).strip() or "unknown",
        unreferenced_spans=(", ".join(map(str, unreferenced_spans)) or "(none)"),
        budget=budget,
        bank_tokens=bank_tokens,
        bank_entries=bank_entries,
    )
    return writer_ops_messages(task, native_thinking=native_thinking)


def writer_output_contract_text(trust_content_update: bool = False) -> str:
    """Render the OUTPUT CONTRACT bullet: worked JSON examples, seen before
    the memory bank/session text -- the model's strongest anchor.

    2026-08-31: DERIVE/CONSOLIDATE (split from a single MERGE op earlier the
    same session) were removed after landing at 0 usage twice -- val
    preflight and a full 32-branch self-play run, both zero, even with a
    front-loaded populated worked example in this exact anchor. Manual
    consolidation via UPDATE (rewrite the survivor) + DELETE (retire the
    redundant entry, `absorbed_into` capturing its content into the
    survivor's history) covers the one case CONSOLIDATE was for, using ops
    that already have real, validated usage -- see `writer_update_guidance_
    text` and the DELETE guidance in `WRITER_OPS_TEMPLATE`.

    Also always shows a third example, INDUCTION: a real memory system connects
    evidence, not just files it -- when >=2 RETRIEVED entries jointly imply a fact
    none states alone and NEW evidence confirms the connection, ADD the implied
    fact (see the INDUCTION rule in ``WRITER_OPS_TEMPLATE``). This needs no schema
    change and no flag: it is an ordinary ADD citing a NEW SESSION span, exactly
    like any other, so it is safe to demonstrate unconditionally.

    ``trust_content_update`` (default False) adds a fourth worked example
    demonstrating manual consolidation directly in this anchor -- but only
    when the run can actually make good on it: a genuine content rewrite of
    the survivor (not just a numeric-slot edit) needs UPDATE's trust mode to
    actually land as an in-place update rather than being preserved as a
    disconnected ADD (see ``validate_update``'s docstring). Showing this
    pattern here when the run cannot honor it would anchor a behavior that
    silently doesn't achieve what the example implies.
    """
    base = (
        "- OUTPUT CONTRACT: after any native reasoning, emit exactly one bare JSON object and end the response\n"
        "  immediately after its closing brace. Do not add XML, Markdown, prose, a span ledger, or a second\n"
        "  serialization around it. ALWAYS include all three keys `add`, `update`, `delete`; use `[]` when a\n"
        "  key has no operations. Do not put an `op` field inside an item:\n"
        '  {"add":[{"text":"one atomic fact stated yesterday","source_span_ids":["s2:3"]}],"update":[{"id":"m2","update_kind":"progression","text":"one atomic new state last Sunday","source_span_ids":["s2:5"]}],"delete":[{"id":"m3"}]}\n'
        "  When a turn genuinely introduces only new facts, still emit all three keys, with `update`/`delete`\n"
        "  as empty arrays, exactly like this:\n"
        '  {"add":[{"text":"another atomic fact stated two days ago","source_span_ids":["s3:1"]}],"update":[],"delete":[]}\n'
        "  A real memory system also connects evidence, not just files it: when RETRIEVED entries m19\n"
        "  (\"Caroline discussed her transgender journey\") and m222 (\"Melanie admired Caroline's courage as a\n"
        "  transgender person\") jointly imply something neither states outright, and new evidence confirms it,\n"
        "  ADD the implied fact -- both sources stay in the bank untouched, this is purely additive:\n"
        '  {"add":[{"text":"Caroline is a transgender woman","source_span_ids":["s9:3"]}],"update":[],"delete":[]}'
    )
    if not trust_content_update:
        return base
    return (
        base + "\n"
        "  A real memory system also cleans up after itself, not just appends: when two RETRIEVED entries turn\n"
        "  out to describe the same evolving fact and one is now genuinely redundant, UPDATE the one you keep\n"
        "  with the fuller/current text, and DELETE the other with `absorbed_into` pointing at the kept id --\n"
        "  this is the same manual consolidation shown in the DELETE rule below, and it looks like this:\n"
        '  {"add":[],"update":[{"id":"m9","update_kind":"refinement","text":"Ravi has been riding his new mountain bike to work most days","source_span_ids":["s5:2"]}],"delete":[{"id":"m40","absorbed_into":"m9"}]}'
    )


def writer_update_guidance_text(trust_content_update: bool = False) -> str:
    """Render the UPDATE bullet, matching whether content trust is enabled.

    Default text keeps UPDATE restricted to a proven-safe pure numeric-slot
    change; anything else (a genuine progression, correction, or refinement)
    is told to use ADD instead, since destructive replacement otherwise
    cannot be proven safe from the id/update_kind alone (see
    ``validate_update``'s docstring for why an external judge and trusting
    the writer's own ``update_kind`` label were both ruled out).

    When ``trust_content_update`` is set, that restriction is lifted: UPDATE
    enriches, refines, or corrects an existing entry -- its new text is
    trusted directly, without needing to differ only in a numeric value.
    The old fact is never actually discarded even here: the environment
    preserves it in the entry's own history (visible to the solver as a
    prior state), so a wrong or overly bold update still keeps the old
    answer-bearing fact retrievable.
    """
    if not trust_content_update:
        return (
            "- UPDATE is mechanically restricted because a model-selected id and `update_kind` cannot prove\n"
            "  that destructive replacement is safe. Use it only when the complete old and new facts have the\n"
            "  same wording frame and differ solely in a numeric value (for example, `has 2 dogs` -> `has 3\n"
            "  dogs`). An item in the `update` array has exactly `id,update_kind,text,source_span_ids`; it\n"
            "  never has `op`. For any other progression, correction, or refinement, ADD the complete new\n"
            "  dated fact instead; the old fact remains independently retrievable. An unsafe UPDATE is also\n"
            "  preserved as an ADD by the environment, but counts as a wrong-target warning, so emit the\n"
            "  truthful ADD directly."
        )
    return (
        "- UPDATE enriches, refines, or corrects an existing entry: the fact refers to the SAME entity or\n"
        "  event as the targeted id and its new text supersedes the old one, without needing to differ only\n"
        "  in a number. An item in the `update` array has exactly `id,update_kind,text,source_span_ids`; it\n"
        "  never has `op`. Target the id whose CURRENT state this genuinely continues, corrects, or adds\n"
        "  detail to -- never a different person's or a different event's entry. The environment preserves\n"
        "  the old fact in the entry's own history rather than discarding it, so use UPDATE whenever the new\n"
        "  text is really about the same evolving state; use ADD only for a genuinely new, independent fact."
    )


WRITER_OPS_TEMPLATE = """Below is a RETRIEVED WORKING SET from a larger long-term memory bank, followed by NEW session(s) you have just observed. Exhaustively extract durable facts from the new sessions, compare each fact with relevant retrieved entries, and emit safe memory operations. Later, questions about BOTH old and new sessions must be answered from the bank through retrieval.

CURRENT BANK STATUS: {bank_tokens} of {budget} tokens already used ({bank_entries} entries total
in the bank -- only the {shown_entries} most relevant to the new session(s) are shown below as your
retrieved working set). Use this to decide whether you have room to add freely or must consolidate
before adding.

Rules:
- LOSSLESS ATOMICITY: each entry represents exactly one durable fact, event, preference,
  intention, personal attribute, or one coherent state progression. Never bundle unrelated
  facts. Be concise only after preserving every answer-bearing detail: exact people, places,
  organizations, activities, quantities, relationships, reasons, and temporal expressions.
  Never replace a specific detail with a broader category (for example, do not rewrite
  "psychology and a counseling certificate" as "mental-health studies"). A fact may exceed
  40 words when that is necessary to remain faithful to its cited spans.
- Do NOT write one summary of the session. Account for every independent durable fact in the new
  evidence: emit exactly one ADD/UPDATE when it is not already fully represented, or deliberately
  emit no operation when a retrieved entry already states the complete unchanged fact. The typed
  arrays are intended to hold many items. Choose that operation by
  checking the RETRIEVED EXISTING MEMORY WORKING SET first: ADD only when no retrieved entry covers
  the fact, UPDATE when one covers the same person and the exact same state/event, and DELETE only
  under the narrow retraction/duplicate rule below. Do not ADD a fact a retrieved entry already states.
- STATE/IDENTITY KEY: before UPDATE, name the exact key being changed (for example `Andrew.pet_count`,
  `Dave.Mustang_restoration_status`, or `Maria.shelter_volunteering_status`). Sharing a broad theme,
  person, charity, job, hobby, or photo is not the same key. Concurrent roles and activities coexist:
  joining a fire brigade does not replace a job; a new community project does not replace an older
  project; a new photo/event does not refine an older photo/event. ADD those distinct facts.
- SELF-CONTAINED: explicitly name the person the fact is ABOUT and avoid unresolved pronouns
  such as he, she, they, it, this, or that. Ignore a turn only when it contains no durable
  information after resolving it against adjacent turns. Short wording, a question mark,
  acknowledgement, encouragement, emotion, advice, or abstract language does NOT by itself make a
  turn disposable: preserve any durable event, relationship, preference, reason, belief, support,
  intention, or state that it introduces, presupposes, confirms, or clarifies. A question may carry
  a durable premise even when its surface form asks rather than states.
- PHOTO CAPTIONS ARE NOT IDENTITY EVIDENCE: a `[shared photo: ...]` caption describes only the
  visible image content (an automated description of pixels, nothing more). It does NOT establish
  that the speaker performed the pictured activity, is the person shown, owns/took the photo, or was
  even present. Extract only what the caption visibly describes (for example, "a photo depicting a
  person doing a squat on gym equipment was shared"); never rewrite it as a fact about the speaker
  ("Evan did a squat at the gym") unless the surrounding dialogue text itself states that.
- RESOLVE SHORT FOLLOW-UPS: audit adjacent turns together. Replies such as "They were awestruck and
  humbled", "last week", "the Pacific Northwest", or "charades and a scavenger hunt" are often the
  exact answer-bearing detail. Rewrite them as self-contained facts with the speaker/entity/event
  supplied by the neighboring turn, and cite every span directly needed for that resolution.
- CONFIRMED QUESTION PREMISES: a direct "yes", "yeah", "yep", "exactly", or equivalent answer
  confirms the concrete premise of the immediately preceding question. Preserve that premise as a
  self-contained fact and cite the question AND confirmation, plus the preceding assertion when the
  question refers to it. Example pattern: "another rejection" -> "Was it the screenplay sent to a
  film contest?" -> "Yeah" becomes one rejection fact citing all three spans. Never treat an
  unanswered question, speculation, or advice as confirmed.
- PRESERVE COMPLETE ENUMERATIONS: when a turn names several answer-bearing items, activities,
  causes, people, places, or reasons, retain every named member. Do not keep only the first or the
  broad category. Use separate operations when the members are independent facts; use one coherent
  atomic list only when they are values of the same exact relation.
- PRESERVE QUALIFIERS AND MODALITY: retain truth-conditional words such as `most`, `some`, `only`,
  `at least`, `about`, `maybe`, `might`, `considering`, `plans to`, `used to`, `cannot`, and explicit
  negation. For example, "allergic to most reptiles" must not become "allergic to reptiles", and a
  contemplated or scheduled event must not become a completed event. Concision never licenses a
  stronger claim than the cited span.
- TIME IS ANSWER-BEARING: when time is needed to interpret a fact, retain the exact time wording
  in that fact (for example, "yesterday", "last Sunday", or "two months ago"). The environment
  mechanically attaches the trusted session timestamp; do not invent or separately list dates.
- Separate a past event, a current state, and a future intention into different entries.
- ADD a genuinely new durable fact. An item in the `add` array has exactly
  `text,source_span_ids`; it never has `op`, `id`, or `update_kind`. Never ADD a restatement or
  paraphrase of a retrieved entry: the bank already carries entries that are word-for-word
  duplicates of each other, and each one wastes budget and displaces a distinct fact from the
  solver's bounded retrieval results. If the fact is already present and unchanged, emit no
  operation for it; if it is present but has moved on, record the new state as a new fact. The environment does not
  semantically deduplicate the bank for you: assume every ADD consumes memory budget and competes
  with distinct answer-bearing facts. Omit an unchanged fact whenever it is already covered.
- INDUCTION: a real memory system also connects evidence, not just files it. When >=2 RETRIEVED
  entries are each about a different specific episode but jointly imply one fact that no single
  entry states outright, and the NEW evidence confirms or triggers that connection, ADD the implied
  fact as its own new entry -- cite the NEW SESSION span(s) that confirm it (never a retrieved
  entry's `m` id; those stay in the bank on their own). Keep every source entry untouched: this is
  additive, never a reason to UPDATE or DELETE the sources, since each remains independently
  answer-bearing about its own episode. Only add the induced fact when the entries genuinely
  jointly imply it -- sharing a broad topic or person is not enough on its own.
{update_guidance}
  Only displayed ids are valid. A repeated unchanged fact needs no operation.
- When RETRIEVED EXISTING MEMORY WORKING SET is `(empty)`, there are no addressable ids:
  `update` and `delete` must both be empty arrays. Never guess that an id such as `m0` exists.
- A real long-term memory does not just grow: it also retires what has become redundant, so the
  budget keeps holding distinct facts instead of restatements. DELETE only (a) a duplicate entry --
  exact wording or a clear paraphrase -- whose complete answer-bearing content survives in another
  bank entry, (b) a claim the speaker explicitly retracts as false/never having happened, or (c) a
  redundant entry you have just folded into a sibling UPDATE in this same response: set
  `absorbed_into` to that UPDATE's id and the environment records this entry's content in the
  survivor's own history before removing it, so nothing is lost even if the judgment turns out
  wrong. Case (c) is how you manually consolidate two partial, overlapping bank entries into one
  enriched entry using only UPDATE+DELETE: UPDATE the entry you are keeping so its text now covers
  both, then DELETE the other with `absorbed_into` pointing at the kept id -- do not do this for two
  entries that are each independently answer-bearing about a different specific episode. A normal
  state change or contradiction still uses a new ADD so the old dated state survives. "Same broad
  topic," "old," and "less detailed" are never sufficient on their own -- the complete content must
  actually survive elsewhere. Never mass-delete. An item in the `delete` array has `id`, and
  optionally `absorbed_into` for case (c); it never has `op`. Example case (c): m9 says
  "Ravi got a new bike" and m40 says "Ravi has been riding his new mountain bike to work most days" --
  `{{"id":"m9","update_kind":"refinement","text":"Ravi has been riding his new mountain bike to work most days","source_span_ids":[...]}}`
  in `update`, plus `{{"id":"m40","absorbed_into":"m9"}}` in `delete`.
- Keep the final memory state under {budget} model tokens. The complete response is one atomic
  transaction: either every operation applies and the final state fits, or none apply. Array
  order does not create temporary capacity. Never target one id more than once in a response.
- ANTI-REPETITION CEILINGS: `add` may contain at most 40 items, `update` at most 24, and `delete`
  at most 8. These are safety ceilings, never goals. A repeated ADD or a second UPDATE/DELETE of
  an id is fatal because the complete transaction is rejected. Once an operation is drafted,
  do not revisit it later in the array; merge any missing same-fact detail into that one item.
- Before output, perform a turn-by-turn coverage check over NEW SESSION(S): (1) every durable
  event/state/detail has an operation, (2) its exact names, numbers, relations, reasons, and
  time expressions survive, (3) every entry has an explicit subject, (4) every UPDATE targets the
  same state/event, (5) every DELETE meets the strict rule, and (6) no id was invented.
- Then perform an operation-level check: (1) split any entry containing independent facts that
  could answer different questions, (2) remove paraphrase duplicates, both among your own new
  operations and against the retrieved working set -- for every remaining ADD, confirm no retrieved
  entry already states that fact, and convert it to an UPDATE of that id or drop it if one does,
  (3) separately scan the displayed RETRIEVED entries themselves (not just your new operations)
  for a pair that already say the same evolving fact -- a real memory system consolidates what it
  finds redundant, not just what it is about to add: when you find one, UPDATE the entry you are
  keeping and DELETE the other with `absorbed_into` set, exactly as shown above, (4) separately
  check whether the RETRIEVED entries, read together with what the NEW evidence just confirmed,
  jointly imply a fact that no single entry states outright -- if so, ADD that induced fact citing
  the confirming NEW SESSION span, exactly as shown above, (5) every cited
  value starts
  with `s` and comes verbatim from a displayed NEW SESSION span_id (memory ids start with `m` and
  can never be citations), and (6) every operation has exactly the fields required by its schema.
- Check coverage and operation choice once, then emit the transaction without drafting it repeatedly.
{output_contract}
- Emit compact single-line JSON. The JSON syntax uses double quotes; avoid decorative quotation
  marks inside `text`. If a literal quote is answer-bearing, escape it as `\\\"` in the string.
- The typed arrays may contain as many operations as needed. Do not write ids or source_sessions
  inside `text`; ids for ADD and all provenance metadata are assigned by the environment. The hard
  memory-token budget determines which valid growth can apply within the anti-repetition ceilings.
- Every ADD/UPDATE must cite all NEW SESSION span_id values that directly support its atomic
  fact. Never invent a span_id and never cite a retrieved-memory span as new evidence.
- TRAINING-FEEDBACK ALIGNMENT: when this response is used for writer learning, the exact JSON
  transaction you emit is parsed and applied; it is never repaired into a different transaction.
  Valid outputs are rewarded for improving downstream answer F1 and grounded answer support, and
  charged for memory-token growth. An invalid transaction receives the configured invalid-output
  penalty instead of inheriting credit from facts that were already in memory. The trainer appends
  the exact numeric weights and penalties used by the current run below this task prompt.
RETRIEVED EXISTING MEMORY WORKING SET:
{memory}

NEW SESSION(S):
{sessions}
"""


def provenance_prefix(sessions: List[dict]) -> str:
    refs = [f"{s['session_id']}@{s.get('timestamp', 'unknown')}" for s in sessions]
    return f"[source_sessions: {', '.join(refs)}]"


def drop_invalid_provenance_ops(
    ops: List[dict], sessions: List[dict],
) -> Tuple[List[dict], List[dict]]:
    """Remove only the ADD/UPDATE operations citing a missing or invented
    source_span_id, keeping every other operation -- including sibling
    ADDs/UPDATEs with valid citations and every DELETE -- intact.

    2026-09-08: mirrors drop_invalid_target_ops exactly (same root cause,
    same fix, same precedent -- see that function's docstring for the full
    round-6 measurement). Before this, a caller wrapped
    `[attach_provenance(op, sessions) for op in ops]` in a bare
    try/except that set `ops = []` on the FIRST invalid citation, discarding
    every sibling op regardless of how many were fine. One inspected writer8
    case: 16 of 17 ADDs correctly cited real spans; the 17th invented a fact
    ("Tim mentioned exploring more Harry Potter-related places in the
    future") and a matching nonexistent span id -- a genuine model
    hallucination, not a rendering bug (a sibling branch on the identical two
    sessions produced all 16 real facts with zero errors). That one bad op
    zeroed the whole transaction's memory and scored reward -1.0, identical
    to a completely empty response. This does not fix the hallucination
    itself -- that is a policy behavior, not a parsing bug -- it only stops
    16 good facts from being punished as hard as 0 good facts.

    Call this BEFORE attach_provenance so the mutation-and-raise inside it
    never has to run on an op this function would have dropped anyway;
    attach_provenance's own raise stays as a defensive fallback for any
    caller that skips this step.
    """
    valid_spans = {
        f"{session['session_id']}:{turn_idx}"
        for session in sessions
        for turn_idx, _turn in enumerate(session.get("turns", []), 1)
    }
    kept: List[dict] = []
    dropped: List[dict] = []
    for op in ops:
        if op.get("op") not in ("add", "update") or not op.get("text"):
            kept.append(op)
            continue
        requested = op.get("source_span_ids", [])
        if not isinstance(requested, list) or not requested:
            dropped.append(op)
            continue
        if any(str(value).strip() not in valid_spans for value in requested):
            dropped.append(op)
            continue
        kept.append(op)
    return kept, dropped


def attach_provenance(op: dict, sessions: List[dict]) -> dict:
    """Attach trusted ingestion provenance mechanically.

    Provenance shown in CURRENT MEMORY is context, not policy-writable data.  Strip
    any copied or invented provenance fields before attaching the exact sessions
    that produced this operation.
    """
    op = dict(op)
    if op.get("op") in ("add", "update") and op.get("text"):
        # Exact evidence is environment-owned. Remove any model-authored copy so
        # it cannot fabricate quotations or stale evidence.
        clean_text = re.sub(
            r"\[(?:source_sessions|source_spans)\s*:[^\]]*\]\s*", "", op["text"],
            flags=re.IGNORECASE,
        ).strip()
        clean_text = re.sub(
            r"<source_evidence\b[^>]*>.*?</source_evidence>\s*", "", clean_text,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        clean_text = re.sub(r"\[recorded\s*:[^\]]*\]\s*", "", clean_text,
                            flags=re.IGNORECASE).strip()
        clean_text = re.sub(r"^(?:CURRENT|SUPERSEDED|RETRACTED)\s*:\s*", "", clean_text,
                            flags=re.IGNORECASE).strip()
        valid_spans = {
            f"{session['session_id']}:{turn_idx}": (turn, session)
            for session in sessions
            for turn_idx, turn in enumerate(session.get("turns", []), 1)
        }
        requested = op.get("source_span_ids", [])
        if not isinstance(requested, list) or not requested:
            raise ValueError("missing source_span_ids")
        invalid_spans = [str(value) for value in requested if str(value).strip() not in valid_spans]
        if invalid_spans:
            raise ValueError(f"unknown source_span_ids: {invalid_spans}")
        cited = []
        for span_id in requested:
            span_id = str(span_id).strip()
            if span_id in valid_spans and span_id not in cited:
                cited.append(span_id)
        cited_text = "\n".join(
            str(valid_spans[span_id][0].get("text", "")) for span_id in cited
        )
        span_prefix = f"[source_spans: {', '.join(cited)}] " if cited else ""
        # Raw turns remain in the audit corpus and are never copied into the
        # deployable memory bank. The validated span ids are sufficient to pair
        # a compact fact with its source during offline fidelity evaluation.
        # Resolve day-precise relative wording against the session that produced
        # it, before the fact is committed. Doing it here (rather than trusting
        # the solver to subtract) is what makes the attached timestamp actually
        # usable -- see resolve_relative_dates_in_fact.
        cited_session_ids = {span_id.split(":", 1)[0] for span_id in cited}
        cited_sessions = [
            session for session in sessions
            if str(session.get("session_id")) in cited_session_ids
        ]
        # A multi-session ingestion window used to resolve every relative date
        # against sessions[0] and attach every ingested session to every op.
        # That silently wrote incorrect dates for facts cited from later
        # sessions and polluted provenance. Resolve only when the operation's
        # own citations identify one unambiguous source session.
        if len(cited_sessions) == 1:
            clean_text = resolve_relative_dates_in_fact(
                clean_text, cited_sessions[0].get("timestamp", "")
            )
        op["fact"] = clean_text
        op["text"] = clean_text  # legacy transport compatibility
        op["source_sessions"] = [
            {"session_id": s["session_id"], "timestamp": s.get("timestamp", "unknown")}
            for s in cited_sessions
        ]
        op["source_span_ids"] = cited
    return op


def canonicalize_relative_date(answer: str, session_timestamp: str) -> str:
    """Resolve simple conversational relative dates against the source session."""
    if not answer or not session_timestamp:
        return answer
    try:
        base = date_parser.parse(session_timestamp, fuzzy=True)
    except (ValueError, TypeError, OverflowError):
        return answer
    low = answer.strip().lower()
    offsets = {"today": 0, "yesterday": -1, "tomorrow": 1, "last week": -7, "next week": 7}
    days = offsets.get(low)
    if days is None:
        m = re.fullmatch(r"(\d+)\s+days?\s+ago", low)
        if m:
            days = -int(m.group(1))
    if days is None:
        return answer
    return (base + timedelta(days=days)).date().isoformat()


_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

# Only expressions with an unambiguous day-offset from the session date. "last
# month"/"last year"/"recently" are deliberately absent: they do not denote a
# specific day, and inventing one would be worse than leaving the phrase alone.
_RELATIVE_DAY_RE = re.compile(
    r"\b(?:(yesterday|today|tomorrow)"
    r"|(?:the\s+day\s+before\s+yesterday)"
    r"|(?:(\d+)\s+days?\s+ago)"
    r"|(?:last\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)))\b(?!\s*\()",
    re.IGNORECASE,
)

_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:(last\s+(?:month|year|spring|summer|autumn|fall))"
    r"|(a\s+few\s+years\s+ago))\b(?!\s*\()",
    re.IGNORECASE,
)


def resolve_relative_dates_in_fact(fact: str, session_timestamp: str) -> str:
    """Append the absolute date to day-precise relative wording inside a fact.

    The writer contract intentionally tells the model to keep the original time
    wording ("yesterday", "last Friday") and relies on the session timestamp
    being attached alongside. Measured on a real validation bank, that is not
    sufficient: 13.9% of entries (48/345) carried an unresolved relative
    expression, the solver retrieved them correctly, and then answered with the
    SESSION date rather than doing the offset arithmetic. Example: entry
    "Caroline attended an LGBTQ support group yesterday" recorded at 8 May 2023,
    gold answer 7 May 2023, model answered "8 May 2023". Temporal questions had
    the worst writer-side loss of any type (57.1% of them unanswerable from the
    bank).

    This keeps the original wording -- which is genuinely answer-bearing -- and
    adds the resolved time next to it, so no arithmetic is required downstream.
    Coarse periods remain coarse: ``last month`` receives a month/year and
    ``last summer`` a season/year, never an invented day.

    See ANTIPATTERNS.md #7.
    """
    if not fact or not session_timestamp:
        return fact
    try:
        base = date_parser.parse(str(session_timestamp), fuzzy=True)
    except (ValueError, TypeError, OverflowError):
        return fact

    def _replace(match: "re.Match") -> str:
        whole = match.group(0)
        simple, n_days, weekday = match.group(1), match.group(2), match.group(3)
        if simple:
            days = {"yesterday": -1, "today": 0, "tomorrow": 1}[simple.lower()]
        elif n_days:
            days = -int(n_days)
        elif weekday:
            # "last <weekday>" = the most recent strictly-earlier occurrence.
            delta = (base.weekday() - _WEEKDAYS[weekday.lower()]) % 7
            days = -(delta or 7)
        elif "day before yesterday" in whole.lower():
            days = -2
        else:
            return whole
        resolved = (base + timedelta(days=days)).date()
        return f"{whole} ({resolved.strftime('%-d %B %Y')})"

    resolved_fact = _RELATIVE_DAY_RE.sub(_replace, fact)

    def _replace_period(match: "re.Match") -> str:
        period, few_years = match.group(1), match.group(2)
        if few_years:
            return f"{few_years} (a few years before {base.year})"
        label = str(period).lower().removeprefix("last ")
        if label == "year":
            anchor = f"in {base.year - 1}"
        elif label == "month":
            prior = base.replace(day=1) - timedelta(days=1)
            anchor = f"in {prior.strftime('%B %Y')}"
        else:
            end_month = {"spring": 5, "summer": 8, "autumn": 11, "fall": 11}[label]
            period_year = base.year if base.month > end_month else base.year - 1
            canonical_label = "autumn" if label == "fall" else label
            anchor = f"in {canonical_label} {period_year}"
        return f"{period} ({anchor})"

    return _RELATIVE_PERIOD_RE.sub(_replace_period, resolved_fact)

OP_RE = re.compile(
    r"^\s*(?:(ADD)\s*:?\s+(.+)|(UPDATE)\s+(\S+)\s*:\s*(.+)|(DELETE)\s+(\S+)\s*)$",
    re.IGNORECASE,
)
def normalize_entry(entry: dict) -> dict:
    """Normalize legacy serialized entries into the leak-safe structured schema."""
    entry = dict(entry)
    storage_kind = entry.get("storage_kind")
    if storage_kind not in (None, "semantic", "lossless_source_ledger"):
        raise ValueError(f"unsupported memory storage_kind: {storage_kind!r}")

    def with_storage_kind(normalized: dict) -> dict:
        # Ordinary learned writer entries keep the historical schema exactly.
        # Only the deterministic omission ledger carries this routing marker;
        # it is never rendered to the writer or solver and consumes no tokens.
        if storage_kind is not None:
            normalized["storage_kind"] = storage_kind
        return normalized

    if (
        entry.get("fact") is not None
        or entry.get("source_sessions")
        or entry.get("source_span_ids")
        or entry.get("history")
    ):
        return with_storage_kind({
            "id": entry.get("id"),
            "fact": str(entry.get("fact") or entry.get("text") or "").strip(),
            "source_sessions": list(entry.get("source_sessions") or []),
            "source_span_ids": list(entry.get("source_span_ids") or []),
            "history": list(entry.get("history") or []),
        })
    text = str(entry.get("text", ""))
    sessions = []
    for block in re.findall(r"\[source_sessions\s*:\s*([^\]]*)\]", text, re.I):
        # Legacy timestamps may contain commas, so only split at a new sN@ marker.
        for ref in re.split(r",\s*(?=s\d+@)", block):
            sid, sep, timestamp = ref.strip().partition("@")
            if sep:
                sessions.append({"session_id": sid, "timestamp": timestamp})
    spans = []
    for block in re.findall(r"\[source_spans\s*:\s*([^\]]*)\]", text, re.I):
        spans.extend(v.strip() for v in block.split(",") if v.strip())
    fact = re.sub(r"\[(?:source_sessions|source_spans)\s*:[^\]]*\]\s*", "", text,
                  flags=re.I)
    fact = re.sub(r"<source_evidence\b[^>]*>.*?</source_evidence>\s*", "", fact,
                  flags=re.I | re.S).strip()
    return with_storage_kind({
        "id": entry.get("id"), "fact": fact, "source_sessions": sessions,
        "source_span_ids": list(dict.fromkeys(spans)), "history": [],
    })


def entry_to_add_seed_op(entry: dict) -> dict:
    """Build a reconstruction-only ADD op from an already-built/cached entry.

    Every boundary that reseeds the memory service from a state it already
    built elsewhere (val reconstruction, prefix-cache seeding, read-only
    search snapshots) must not spread the raw entry dict into the op:
    ``WriteEntry`` uses ``extra="forbid"``, so a field the current schema no
    longer accepts (like the now-removed ``derived_from``, still present on
    entries serialized by an older run/cache) fails the whole write with a
    422, not a graceful skip. ``normalize_entry`` already produces exactly
    the field set ``WriteEntry`` accepts for a reconstruction ADD.
    """
    normalized = normalize_entry(entry)
    return {"op": "add", **normalized, "text": normalized["fact"]}


def validate_memory_state(entries: List[dict]) -> Tuple[Dict[str, dict], int]:
    """Validate and normalize a serialized memory bank without losing IDs.

    Dict comprehensions previously made duplicate IDs look valid by retaining
    only the final value.  Every cache/dataset/local-replay boundary should use
    this helper so malformed state fails before it can influence a prompt or
    an allocator cursor.  Returns the insertion-ordered normalized store and
    the largest observed numeric ID.
    """
    if not isinstance(entries, list):
        raise ValueError("memory state must be a list")
    store: Dict[str, dict] = {}
    max_observed_id = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("memory state entries must be objects")
        raw_fact = str(entry.get("fact") or "").strip()
        raw_text = str(entry.get("text") or "").strip()
        if raw_fact and raw_text and raw_fact != raw_text:
            raise ValueError("memory entry has conflicting fact and text fields")
        entry_id = entry.get("id")
        match = re.fullmatch(r"m([1-9]\d*)", str(entry_id or ""))
        if not match:
            raise ValueError(f"non-canonical memory id in local store: {entry_id!r}")
        if entry_id in store:
            raise ValueError(f"duplicate memory id in local store: {entry_id!r}")
        normalized = normalize_entry(entry)
        if normalized.get("id") != entry_id:
            raise ValueError(
                f"local memory key/id mismatch for {entry_id!r}: "
                f"{normalized.get('id')!r}"
            )
        if not normalized["fact"].strip():
            raise ValueError(f"memory entry {entry_id!r} has empty fact text")
        if any(not isinstance(source, dict) for source in normalized["source_sessions"]):
            raise ValueError(f"memory entry {entry_id!r} has malformed source sessions")
        if any(
            not isinstance(span_id, str)
            or re.fullmatch(r".+:\d+", span_id) is None
            for span_id in normalized["source_span_ids"]
        ):
            raise ValueError(f"memory entry {entry_id!r} has malformed source span ids")
        for version in normalized["history"]:
            if not isinstance(version, dict) or not str(version.get("fact") or "").strip():
                raise ValueError(f"memory entry {entry_id!r} has malformed history")
            if version.get("status", "superseded") not in {
                "superseded", "retracted", "merged_source",
            }:
                raise ValueError(f"memory entry {entry_id!r} has invalid history status")
            if not isinstance(version.get("source_sessions", []), list) or any(
                not isinstance(source, dict)
                for source in version.get("source_sessions", [])
            ):
                raise ValueError(f"memory entry {entry_id!r} has malformed history sources")
            if not isinstance(version.get("source_span_ids", []), list) or any(
                not isinstance(span_id, str)
                or re.fullmatch(r".+:\d+", span_id) is None
                for span_id in version.get("source_span_ids", [])
            ):
                raise ValueError(f"memory entry {entry_id!r} has malformed history spans")
        store[entry_id] = normalized
        max_observed_id = max(max_observed_id, int(match.group(1)))
    return store, max_observed_id


def solver_view(entry: dict) -> str:
    """Only this answer-bearing representation is exposed to solver/judge."""
    e = normalize_entry(entry)
    times = [str(s.get("timestamp", "unknown")) for s in e["source_sessions"]]
    suffix = f" [recorded: {'; '.join(dict.fromkeys(times))}]" if times else ""
    current_fact = e["fact"]
    if len(times) == 1:
        current_fact = resolve_relative_dates_in_fact(current_fact, times[0])
    current = f"CURRENT: {current_fact}{suffix}".strip()
    history = []
    for version in e.get("history", []):
        status = str(version.get("status", "superseded")).upper()
        times = [str(s.get("timestamp", "unknown"))
                 for s in version.get("source_sessions", [])]
        time_text = f" [recorded: {'; '.join(dict.fromkeys(times))}]" if times else ""
        history_fact = str(version.get("fact", ""))
        if len(times) == 1:
            history_fact = resolve_relative_dates_in_fact(history_fact, times[0])
        history.append(f"{status}: {history_fact}{time_text}")
    return " | ".join(history + [current])


def writer_view(entry: dict) -> str:
    e = normalize_entry(entry)
    return f"[{e['id']}] {solver_view(e)}"


def charged_text(entry: dict) -> str:
    """Exact tokenizer charge: everything answer-bearing plus fixed entry framing."""
    return solver_view(entry)


def render_memory(entries: List[dict]) -> str:
    if not entries:
        return "(empty)"
    return "\n".join(f"- {writer_view(e)}" for e in entries)


def render_writer_review_memory(entries: List[dict]) -> str:
    """Compact current-state edit view for the writer's second pass.

    The first pass has already inspected full provenance/history. Repeating it
    beside raw sessions and a draft can exceed the strict 8192-token prompt
    ceiling, especially after many updates. The reviewer only needs valid ids
    and current facts to avoid duplicate ADDs and wrong-target UPDATEs; it never
    performs historical QA from this compact view.
    """
    if not entries:
        return "(empty)"
    return "\n".join(
        f"- [{normalize_entry(entry)['id']}] {normalize_entry(entry)['fact']}"
        for entry in entries
    )


def render_sessions(sessions: List[dict]) -> str:
    parts = []
    for s in sessions:
        parts.append(f"[Session {s['session_id']} — {s.get('timestamp', 'unknown time')}]")
        for turn_idx, t in enumerate(s["turns"], 1):
            parts.append(
                f"[span_id={s['session_id']}:{turn_idx}] {t['speaker']}: {t['text']}"
            )
    return "\n".join(parts)


def merge_entry_lineage(old_text: str, new_text: str) -> str:
    """Replace an entry's claim while retaining old and new trusted lineage."""
    block_re = re.compile(r"\[source_sessions\s*:[^\]]*\]", re.I)
    span_re = re.compile(r"\[source_spans\s*:\s*([^\]]*)\]", re.I)
    evidence_re = re.compile(
        r"<source_evidence\b[^>]*span_id=[\"']([^\"']+)[\"'][^>]*>.*?</source_evidence>",
        re.I | re.S,
    )

    session_blocks = []
    for value in block_re.findall(old_text) + block_re.findall(new_text):
        if value not in session_blocks:
            session_blocks.append(value)
    spans = []
    for text in (old_text, new_text):
        for match in span_re.finditer(text):
            for value in match.group(1).split(","):
                value = value.strip()
                if value and value not in spans:
                    spans.append(value)
    evidence = {}
    for text in (old_text, new_text):
        for match in evidence_re.finditer(text):
            evidence[match.group(1)] = match.group(0)

    semantic = block_re.sub("", new_text)
    semantic = span_re.sub("", semantic)
    semantic = evidence_re.sub("", semantic).strip()
    pieces = session_blocks
    if spans:
        pieces.append(f"[source_spans: {', '.join(spans)}]")
    if semantic:
        pieces.append(semantic)
    pieces.extend(evidence.values())
    return " ".join(pieces)


MAX_ENTRY_HISTORY = 1
# 2026-09-01: history used to append unboundedly -- every UPDATE on the same
# entry added another version, so an entry updated N times carried N+1
# renderable states. charged_text == solver_view(entry) (both need full
# history for correctness on "what was true before" questions), so this
# directly charged the writer's own budget MORE for UPDATE than the ADD it
# was meant to replace grew, removing UPDATE's whole incentive to exist.
# Capping to the single most recent prior state keeps genuine "before the
# most recent change" answerability (the common case for a temporal/
# retention question) while making UPDATE's charged cost bounded instead of
# growing with the entry's own update count -- a real, not just nominal,
# token saving over repeated ADDs.
def merge_structured_entry(old_entry: dict, new_op: dict) -> dict:
    old, new = normalize_entry(old_entry), normalize_entry(new_op)
    kind = str(new_op.get("update_kind", "progression")).lower()
    if kind not in ("progression", "correction", "refinement"):
        kind = "progression"
    status = "retracted" if kind == "correction" else "superseded"
    old_version = {
        "fact": old["fact"], "source_sessions": old["source_sessions"],
        "source_span_ids": old["source_span_ids"], "status": status,
    }
    history = list(old.get("history", []))
    if not history or history[-1] != old_version:
        history.append(old_version)
    history = history[-MAX_ENTRY_HISTORY:]
    return {"id": old["id"], "fact": new["fact"],
            "source_sessions": new["source_sessions"],
            "source_span_ids": new["source_span_ids"], "history": history}


_UPDATE_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "in", "is", "it", "of",
    "on", "or", "she", "that", "the", "their", "they", "to", "was", "were",
    "with", "now", "new",
}

def validate_update(
    old_entry: dict, new_op: dict, *, trust_content_update: bool = False,
) -> Tuple[bool, str]:
    """Allow only mechanically provable updates before semantic verification.

    Token overlap, stopword tables, and hand-written relation aliases cannot
    prove that two facts describe the same state/event. A rejected UPDATE is
    not lost: every caller preserves the proposed fact as a fresh ADD while
    retaining the old entry. Until a frozen relation-hidden writer audit is
    wired in, by default only an exact no-op or a number replacement in an
    otherwise identical syntactic frame is safe to merge automatically.

    ``trust_content_update`` (default False, so existing callers/behavior
    are unchanged) is the explicit, self-play-consistent alternative to the
    two options ruled out for this project: an external judge model, and
    trusting the writer's own ``update_kind`` label (tried before this
    function existed -- a destructive write could relabel itself
    "progression" to bypass the safeguard; see the call sites' own history
    for why ``update_kind`` is never consulted here even now). Instead of
    adding a second model to verify the writer's own claim, this trusts the
    ``id`` the writer already had to get right (it must be an addressable,
    existing entry -- validated by the caller before this function ever
    runs) plus the writer's own new content, exactly as in the reference
    "UPDATE enriches/refines/corrects an existing memory_id without
    removing prior factual information" design this project's own writer
    prompt already asks for. The "without removing prior information" half
    of that contract is enforced by every caller: an accepted update is
    applied via ``merge_structured_entry``, which appends the OLD fact into
    the entry's own ``history`` (rendered to the solver, never silently
    dropped) rather than discarding it -- so trusting the content here does
    not reopen a destructive-overwrite risk, it only changes which updates
    ever reach that always-preserving apply step instead of being routed to
    a disconnected fresh ADD.
    """
    old, new = normalize_entry(old_entry), normalize_entry(new_op)
    old_fact, new_fact = old["fact"].strip(), new["fact"].strip()
    old_norm = re.sub(r"\W+", " ", old_fact.lower()).strip()
    new_norm = re.sub(r"\W+", " ", new_fact.lower()).strip()
    old_words, new_words = old_norm.split(), new_norm.split()
    if old_norm == new_norm:
        return True, "exact_noop"
    if trust_content_update:
        if not new_norm:
            return False, "empty_update_content"
        return True, "trusted_content_update"
    if old_norm and old_norm in new_norm and len(new_words) > len(old_words) + 5:
        return False, "append_consolidation"
    old_frame = ["<NUM>" if word.isdigit() else word for word in old_words]
    new_frame = ["<NUM>" if word.isdigit() else word for word in new_words]
    old_numbers = [word for word in old_words if word.isdigit()]
    new_numbers = [word for word in new_words if word.isdigit()]
    if (
        old_frame == new_frame
        and old_numbers
        and new_numbers
        and old_numbers != new_numbers
    ):
        return True, "exact_numeric_slot_update"
    return False, "semantic_update_requires_audit"


def update_retention_score(old_entry: dict, new_op: dict) -> float:
    """Fraction of the OLD entry's content words that survive into the new text.

    ``validate_update`` no longer uses lexical overlap to approve semantic
    replacement. This remains a recall-oriented diagnostic for the future
    frozen semantic audit: it divides shared content by the OLD content-word
    count, so a short new fact that keeps only a fraction of the old fact's
    specifics scores low. 1.0 means every old content word remains somewhere in
    the new text; 0.0 means none survived.

    Diagnostic only -- correction-kind updates legitimately replace wrong
    information and are expected to score low; this function does not know
    the update_kind and callers should interpret the score in that context
    rather than gate on it directly.
    """
    old, new = normalize_entry(old_entry), normalize_entry(new_op)
    old_norm = re.sub(r"\W+", " ", old["fact"].strip().lower()).strip()
    new_norm = re.sub(r"\W+", " ", new["fact"].strip().lower()).strip()
    content = lambda words: {
        w for w in words if (w.isdigit() or len(w) > 2) and w not in _UPDATE_STOP
    }
    old_content = content(old_norm.split())
    if not old_content:
        return 1.0
    new_content = content(new_norm.split())
    return len(old_content & new_content) / len(old_content)


class WriterMemoryDenseRetriever:
    """Cached dense retrieval over the writer's own memory bank entries.

    2026-09-01: the writer's working-set retrieval was BM25-only (lexical),
    while the solver's own /search endpoint and the multi-hop raw-session
    retriever (`RawSessionDenseRetriever` in multihop_literal.py) both
    already support dense embeddings -- and the multi-hop one has never
    used anything else. Direct user feedback, from prior trial: dense
    retrieval outperforms BM25 here. BM25 can only ever surface an
    existing entry that shares literal tokens with the new session text;
    it structurally cannot surface a paraphrase or a semantically related
    but differently-worded entry, which is exactly the visibility a
    redundancy scan (DELETE `absorbed_into`) or an inductive synthesis
    (the ADD-based INDUCTION rule) needs. Mirrors RawSessionDenseRetriever's
    caching approach (keyed by rendered text, not by mutable entry id,
    since an UPDATE changes an entry's rendered text and must not reuse a
    stale cached vector for it).
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    # 2026-09-01: BM25 (the previous default) returns nothing when the query
    # shares zero tokens with any entry -- "no eligible match" is a real,
    # informative signal that keeps the writer from being handed unrelated
    # entries it might then wrongly UPDATE/DELETE against. Dense cosine
    # similarity has no such floor by construction: it always has *a* best
    # match, even when every candidate is unrelated. Without a minimum score
    # this is a real regression versus BM25's "empty is safer" property, not
    # just a missing nice-to-have. 0.30 is a conservative floor for
    # normalized BGE-small-en-v1.5 embeddings. Empirically calibrated against
    # this exact model (2026-09-01): unrelated short-factual-sentence pairs
    # on this model land in a 0.24-0.41 baseline-similarity band (BGE's
    # generic sentence structure/vocabulary alone gives nonzero cosine
    # similarity even for unrelated content -- an initial 0.30 guess still
    # let a "quantum physics" query match a support-group entry at 0.339),
    # while genuinely related short facts scored 0.50-0.82 in the same test.
    # 0.42 sits cleanly above the observed unrelated ceiling with margin
    # below the observed related floor -- configurable per instance since
    # the right floor is embedding-model-dependent; recalibrate if the
    # embedding model changes.
    DEFAULT_MIN_SCORE = 0.42

    def __init__(self, model_path: str, device: str = "cpu", min_score: float = DEFAULT_MIN_SCORE):
        from quarl.tool.memory_server import DenseEncoder
        if not str(model_path or "").strip():
            raise ValueError("writer dense retrieval needs an embedding model")
        self.model_path = str(model_path)
        self.device = str(device)
        self.min_score = float(min_score)
        self.encoder = DenseEncoder(self.model_path, self.device)
        self._cache: dict[str, list] = {}
        self._lock = threading.Lock()

    def _encode_cached(self, texts: List[str]) -> List[list]:
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        for start in range(0, len(missing), 128):
            chunk = missing[start : start + 128]
            encoded_groups = self.encoder.encode_documents(chunk)
            for text, embeddings in zip(chunk, encoded_groups):
                # solver_view renders one bounded entry; a single chunk is
                # expected, but average multiple chunks defensively rather
                # than silently dropping tail content on an unusually long
                # entry.
                if len(embeddings) == 1:
                    vector = list(map(float, embeddings[0]))
                else:
                    dims = len(embeddings[0])
                    vector = [
                        sum(chunk_vec[d] for chunk_vec in embeddings) / len(embeddings)
                        for d in range(dims)
                    ]
                self._cache[text] = vector
        return [self._cache[text] for text in texts]

    def rank(self, entries: List[dict], query: str) -> List[int]:
        """Return entry indices scoring at or above ``min_score``, best match first.

        Unlike a plain top-k sort, an entry whose best similarity is still
        weak is dropped rather than returned anyway -- matching BM25's
        "no lexical overlap -> not eligible" property instead of always
        forcing out *some* answer.
        """
        if not entries:
            return []
        texts = [solver_view(e) for e in entries]
        with self._lock:
            doc_vectors = self._encode_cached(texts)
            query_vector = self._encode_cached([f"{self.QUERY_PREFIX}{query}"])[0]
        scores = [
            sum(left * right for left, right in zip(query_vector, doc_vector))
            for doc_vector in doc_vectors
        ]
        eligible = [i for i in range(len(entries)) if scores[i] >= self.min_score]
        return sorted(eligible, key=lambda i: scores[i], reverse=True)


_WRITER_DENSE_RETRIEVER: WriterMemoryDenseRetriever | None = None


def configure_writer_dense_retrieval(
    model_path: str, device: str = "cpu",
) -> WriterMemoryDenseRetriever:
    """Configure the process-wide writer-memory encoder exactly once per model."""
    global _WRITER_DENSE_RETRIEVER
    wanted = (str(model_path), str(device))
    current = _WRITER_DENSE_RETRIEVER
    if current is None or (current.model_path, current.device) != wanted:
        _WRITER_DENSE_RETRIEVER = WriterMemoryDenseRetriever(*wanted)
    return _WRITER_DENSE_RETRIEVER


def retrieve_entries(
    entries: List[dict], query: str, topk: int = 24,
    dense_retriever: "WriterMemoryDenseRetriever | None" = None,
) -> List[dict]:
    """Return a bounded working set while keeping the full bank external.

    Lexical (BM25) by default; deterministic and uses the same tokenization
    family as the memory server. Empty/non-lexical queries return the newest
    entries so the writer can still inspect recent state without rendering
    the whole bank.

    ``dense_retriever`` (default None, so existing callers/behavior are
    unchanged), when supplied, replaces BM25 with dense cosine-similarity
    ranking over the same rendered entry text -- see
    ``WriterMemoryDenseRetriever``'s docstring for why.
    """
    if not entries:
        return []
    validate_memory_state(entries)
    if topk <= 0:
        return []
    if len(entries) <= topk:
        return [dict(e) for e in entries]
    if dense_retriever is not None:
        if not query.strip():
            return [dict(e) for e in entries[-topk:]]
        ranked = dense_retriever.rank(entries, query)[:topk]
        if not ranked:
            # 2026-09-02: this used to fall back to the newest topk entries,
            # which directly contradicted rank()'s own contract ("an entry
            # whose best similarity is still weak is dropped rather than
            # returned anyway") and the comment that used to sit here --
            # it argued for "empty is safer than an unrelated forced
            # match" and then returned a forced match anyway. An
            # unrelated-but-recent entry shown to the writer for a query
            # that matched nothing is exactly the condition that can prompt
            # a wrong-target UPDATE/DELETE (see drop_invalid_target_ops's
            # docstring for the round-6 measurement of how costly that used
            # to be). This is also called per new-session-turn query and
            # interleaved across turns (retrieve_entries_multiquery), so an
            # empty result for one turn's query does not mean the writer
            # sees nothing overall -- other turns whose queries DO clear
            # the floor still populate the working set.
            return []
        return [dict(entries[i]) for i in ranked]
    from rank_bm25 import BM25Okapi

    tokenize = lambda value: re.findall(r"\w+", value.lower())
    docs = [tokenize(solver_view(e)) for e in entries]
    q_tokens = tokenize(query)
    if not q_tokens:
        return [dict(e) for e in entries[-topk:]]
    q_set = set(q_tokens)
    scores = BM25Okapi(docs).get_scores(q_tokens)
    eligible = [i for i, tokens in enumerate(docs) if q_set.intersection(tokens)]
    ranked = sorted(eligible, key=lambda i: (float(scores[i]), i), reverse=True)[:topk]
    # No overlap is safer as an empty working set than unrelated memories that
    # encourage destructive UPDATE/DELETE operations. (BM25 path only --
    # dense similarity has no natural "zero overlap" analog, so the dense
    # path above always returns its top-k by score.)
    return [dict(entries[i]) for i in ranked]


def retrieve_entries_multiquery(
    entries: List[dict], queries: List[str], topk: int = 24,
    per_query_topk: int = 4,
    dense_retriever: "WriterMemoryDenseRetriever | None" = None,
) -> List[dict]:
    """Rank-interleave a bounded working set across individual new turns.

    Concatenating a two-session ingestion window into one giant query lets
    frequent names/common words dominate and can hide the one old entry
    that a specific new turn should UPDATE. The global near-duplicate gate then
    sees the hidden match only after generation and can merely skip the ADD;
    the writer never had its id and therefore could not choose UPDATE.

    Retrieve a short list per turn, take every rank-1 hit before rank-2 hits,
    and deduplicate ids under the same global cap. This is deterministic and
    changes only which existing entries the writer is allowed to address; the
    complete bank remains external.

    ``dense_retriever`` (default None) is forwarded to ``retrieve_entries``
    unchanged -- see its docstring.
    """
    if not entries:
        return []
    validate_memory_state(entries)
    if topk <= 0 or per_query_topk <= 0:
        return []
    if len(entries) <= topk:
        return [dict(entry) for entry in entries]
    ranked_per_query = [
        retrieve_entries(entries, str(query), per_query_topk, dense_retriever=dense_retriever)
        for query in queries if str(query).strip()
    ]
    selected, seen = [], set()
    max_rank = max((len(items) for items in ranked_per_query), default=0)
    for rank in range(max_rank):
        for items in ranked_per_query:
            if rank >= len(items):
                continue
            entry = items[rank]
            entry_id = str(entry.get("id", ""))
            if not entry_id or entry_id in seen:
                continue
            seen.add(entry_id)
            selected.append(dict(entry))
            if len(selected) >= topk:
                return selected
    return selected


def session_turn_queries(sessions: List[dict]) -> List[str]:
    """One lexical writer-retrieval query per raw new-session turn."""
    return [
        f"{turn.get('speaker', '')}: {turn.get('text', '')}"
        for session in sessions
        for turn in session.get("turns", [])
        if str(turn.get("text", "")).strip()
    ]


def parse_ops(text: str, max_ops: int = 0, return_status: bool = False,
              return_diagnostics: bool = False):
    """Parse the prompted writer protocol exactly and atomically.

    The prompt defines one JSON schema. A response outside that schema (not
    valid JSON, wrong top-level shape, truncation, Markdown, XML, line
    commands, or double serialization) is a contract failure and executes zero
    operations. One malformed operation invalidates the complete response;
    valid siblings are never extracted from an invalid model output.

    2026-08-31: this used to also gate two additional arrays, ``derive`` and
    ``consolidate`` (a MERGE op combining >=2 existing entries into one,
    later split into these two single-purpose ops). Removed after landing at
    0 usage twice -- val preflight and a full 32-branch self-play run, both
    zero, even with a front-loaded populated worked example. Manual
    consolidation via UPDATE + DELETE's optional ``absorbed_into`` (see
    below) covers the one real case CONSOLIDATE was for, using ops that
    already have real, validated usage.
    """
    diagnostics = {
        "partial": False,
        "contract_valid": False,
        "raw_operations": 0,
        "invalid_operations": 0,
        "error": None,
    }

    def reject(error: str, raw_count: int = 0, invalid_count: int = 1):
        diagnostics.update({
            "partial": True,
            "raw_operations": raw_count,
            "invalid_operations": invalid_count,
            "valid_operations": 0,
            "valid_operation_frac": 0.0 if raw_count else 1.0,
            "error": error,
        })
        if return_diagnostics:
            return [], diagnostics
        return ([], True) if return_status else []

    scope = text.strip()
    # There is exactly one wire grammar: a bare JSON object. XML/Markdown
    # envelopes were removed because the old prompt simultaneously pre-opened
    # <memory_ops>, showed bare-object examples, and asked the model to close
    # the tag. Do not normalize that obsolete envelope here.
    if "<" in scope or ">" in scope:
        return reject("unexpected_markup")

    try:
        payload = json.loads(scope)
    except (json.JSONDecodeError, TypeError):
        return reject("invalid_json")
    kinds = ("add", "update", "delete")
    if not isinstance(payload, dict):
        return reject("invalid_top_level_schema")
    if set(payload) != set(kinds):
        return reject("invalid_top_level_schema")
    if any(not isinstance(payload[kind], list) for kind in kinds):
        return reject("operations_not_list")
    raw_operations = [
        {"op": kind, **raw}
        for kind in kinds
        for raw in payload[kind]
        if isinstance(raw, dict)
    ]
    raw_count = sum(len(payload[kind]) for kind in kinds)
    if len(raw_operations) != raw_count:
        return reject("operation_not_object", raw_count)
    diagnostics["raw_operations"] = len(raw_operations)
    per_kind_limits = {
        "add": WRITER_MAX_ADD_OPS,
        "update": WRITER_MAX_UPDATE_OPS,
        "delete": WRITER_MAX_DELETE_OPS,
    }
    for kind, limit in per_kind_limits.items():
        if len(payload[kind]) > limit:
            return reject(
                f"too_many_{kind}_operations",
                raw_count,
                len(payload[kind]) - limit,
            )
    # Optional caller-owned guard for hostile external inputs in addition to
    # the authoritative per-kind contract above.
    if max_ops > 0 and len(raw_operations) > max_ops:
        return reject("too_many_operations", len(raw_operations), len(raw_operations) - max_ops)

    parsed = []
    op_errors = []
    span_re = re.compile(r"^s\d+:\d+$")
    for index, raw in enumerate(raw_operations):
        kind = raw.get("op")
        error = None
        required = None
        if kind == "add":
            required = {"op", "text", "source_span_ids"}
        elif kind == "update":
            required = {"op", "id", "update_kind", "text", "source_span_ids"}
        elif kind == "delete":
            required = {"op", "id"}
        else:
            error = f"operation_{index}_invalid_kind"
        # delete's `absorbed_into` is optional (manual UPDATE+DELETE
        # consolidation, see WRITER_OPS_JSON_SCHEMA) -- everything else keeps
        # the exact-match contract.
        if error is None and kind == "delete":
            if set(raw) - required - {"absorbed_into"} or required - set(raw):
                error = f"operation_{index}_invalid_fields"
        elif error is None and set(raw) != required:
            error = f"operation_{index}_invalid_fields"
        if error is None and kind in ("update", "delete") and (
            not isinstance(raw["id"], str)
            or not re.fullmatch(r"m[1-9]\d*", raw["id"])
        ):
            error = f"operation_{index}_invalid_id"
        if error is None and kind == "delete" and "absorbed_into" in raw:
            absorbed_into = raw["absorbed_into"]
            if (
                not isinstance(absorbed_into, str)
                or not re.fullmatch(r"m[1-9]\d*", absorbed_into)
            ):
                error = f"operation_{index}_invalid_absorbed_into"
            elif absorbed_into == raw["id"]:
                error = f"operation_{index}_self_absorbed_into"
        if error is None and kind in ("add", "update"):
            if not isinstance(raw["text"], str) or not raw["text"].strip():
                error = f"operation_{index}_invalid_text"
            else:
                spans = raw["source_span_ids"]
                if not isinstance(spans, list) or not spans or any(
                    not isinstance(value, str) or not span_re.fullmatch(value)
                    for value in spans
                ):
                    error = f"operation_{index}_invalid_spans"
                elif kind == "update" and raw["update_kind"] not in {
                    "progression", "correction", "refinement"
                }:
                    error = f"operation_{index}_invalid_update_kind"
        if error is not None:
            op_errors.append(error)
        else:
            parsed.append(dict(raw))

    if op_errors:
        diagnostics["operation_errors"] = op_errors
        return reject(op_errors[0], len(raw_operations), len(op_errors))

    diagnostics["contract_valid"] = True
    diagnostics["valid_operations"] = len(parsed)
    diagnostics["invalid_operations"] = len(op_errors)
    diagnostics["valid_operation_frac"] = (
        len(parsed) / len(raw_operations) if raw_operations else 1.0
    )
    diagnostics["partial"] = False
    if return_diagnostics:
        return parsed, diagnostics
    return (parsed, diagnostics["partial"]) if return_status else parsed


def drop_invalid_target_ops(
    ops: List[dict], addressable_ids,
) -> Tuple[List[dict], List[dict]]:
    """Remove only the UPDATE/DELETE operations with a bad target id, keeping
    every other operation -- including sibling ADDs -- intact.

    2026-09-02 root cause: this codebase used to gate the WHOLE response's
    fate on `validate_operation_targets` finding zero bad ids anywhere in it
    -- one wrong UPDATE/DELETE id (a plausible RL-policy mistake: correctly
    recalling an existing memory id, not a formatting failure) discarded
    every sibling ADD too, and downstream reward applied
    `writer_invalid_penalty` (-1.0, by far the largest-magnitude term in the
    writer reward) to the ENTIRE transaction. Round 6 (R1-R4) measured
    writer op-kind share at 98-100% ADD / ~0% DELETE / 0-2% UPDATE at every
    single validation step of every arm, including step 0 -- the untrained
    base checkpoint -- proving this was a structural incentive asymmetry the
    policy avoided from the start, not something RL training caused or
    could self-correct: ADD cannot trigger this failure mode at all, so a
    transaction that mixes several safe ADDs with one risky UPDATE/DELETE
    put its ENTIRE reward at risk on the single riskiest op, and there was
    no offsetting reward for a successful one. The writer's own review pass
    (`WRITER_REVIEW_TEMPLATE`) already shows the model this exact diagnostic
    and explicitly sanctions "fix or remove" -- so the model was never
    uninformed, it was rationally avoiding a catastrophic, uncapped
    downside with no matching upside.

    This mirrors a precedent already established elsewhere in this same
    file: a near-duplicate ADD is already skipped individually ("partial
    credit, not a contract failure ... this is a content-quality signal on
    the specific skipped facts, not a format violation", see the write-path
    callers) rather than voiding the whole response. Bad target ids get the
    identical treatment here for the same reason. Malformed JSON/schema
    failures are UNCHANGED and still void the whole response via
    `parse_ops` -- there is no way to partially salvage a response that
    does not even parse, which is a different failure class from a single
    wrong id inside an otherwise well-formed transaction.

    Returns (kept_ops, dropped_ops). `dropped_ops` is empty exactly when
    `validate_operation_targets(ops, addressable_ids)` would have returned
    None; every op class/order and the conflicting/absorbed-target rules
    match that function exactly, so behavior is identical for a fully valid
    transaction and it stays the single source of truth for what makes one
    target id valid.
    """
    addressable = {str(value) for value in addressable_ids}
    kept: List[dict] = []
    dropped: List[dict] = []
    targeted: set = set()
    deleted_ids = {str(op["id"]) for op in ops if op.get("op") == "delete"}
    for op in ops:
        if op.get("op") not in ("update", "delete"):
            kept.append(op)
            continue
        target = str(op.get("id", ""))
        bad = target not in addressable or target in targeted
        if not bad and op.get("op") == "delete" and op.get("absorbed_into"):
            absorbed_into = str(op["absorbed_into"])
            bad = absorbed_into not in addressable or absorbed_into in deleted_ids
        if bad:
            dropped.append(op)
            continue
        targeted.add(target)
        kept.append(op)
    return kept, dropped


def validate_operation_targets(ops: List[dict], addressable_ids) -> str | None:
    """Validate edit targets against the bank shown before this transaction.

    A response cannot address an ADD it creates itself, invent an unseen id, or
    apply multiple order-dependent edits to one id. Returns a stable error code
    so callers can reject the complete response before changing memory.
    """
    addressable = {str(value) for value in addressable_ids}
    targeted = set()
    # A delete's optional absorbed_into must name a ready survivor: shown in
    # the pre-write bank, and not itself being deleted in this same
    # transaction (that would silently drop the absorbed content -- nothing
    # would remain to hold it).
    deleted_ids = {str(op["id"]) for op in ops if op.get("op") == "delete"}
    for op in ops:
        if op.get("op") not in ("update", "delete"):
            continue
        target = str(op.get("id", ""))
        if target not in addressable:
            return f"unknown_target_id:{target}"
        if target in targeted:
            return f"conflicting_target_id:{target}"
        targeted.add(target)
        if op["op"] == "delete" and op.get("absorbed_into"):
            absorbed_into = str(op["absorbed_into"])
            if absorbed_into not in addressable:
                return f"unknown_target_id:{absorbed_into}"
            if absorbed_into in deleted_ids:
                return f"conflicting_target_id:{absorbed_into}"
    return None


def apply_ops_locally(entries: List[dict], ops: List[dict], budget_tokens: int,
                      next_id_start: int, count_tokens=None,
                      entry_token_limit=None, count_entry_tokens=None,
                      trust_content_update: bool = False,
                      ) -> Tuple[List[dict], int, Dict[str, int]]:
    """Apply ops to a python-side store with the same semantics as memory_server.

    Returns (new_entries, next_id, stats). A final-state budget violation
    still rejects the complete transaction. A per-op bad UPDATE/DELETE
    target id no longer does (2026-09-02, see drop_invalid_target_ops's
    docstring): only that one op is dropped, tracked in
    stats["skipped_unknown_id"]/["skipped_conflicting_id"], and every other
    op in the response -- including sibling ADDs -- still applies.
    """
    if not isinstance(next_id_start, int) or next_id_start < 0:
        raise ValueError("next_id_start must be a nonnegative integer")
    store, max_observed_id = validate_memory_state(entries)
    # UPDATE/DELETE ids refer to the working set shown to the writer. An id
    # invented by the model must not accidentally become valid because an ADD
    # earlier in this same response happened to allocate it.
    addressable_ids = frozenset(store)
    # Cached/reconstructed callers occasionally supply a stale allocator
    # cursor. Derive a collision-free floor from the actual bank rather than
    # trusting it and overwriting m1/m2 again in the Python-side path.
    next_id = max(next_id_start, max_observed_id)
    stats = {
        "applied": 0, "skipped_unknown_id": 0, "skipped_conflicting_id": 0,
        "skipped_budget": 0, "skipped_entry_limit": 0, "transaction_rejected": 0,
        "updates_preserved_as_adds": 0, "absorbed_via_delete": 0,
    }

    if count_tokens is None:
        count_tokens = lambda text: len(text.split())

    def total_tokens(d):
        return sum(count_tokens(charged_text(e)) for e in d.values())

    # 2026-09-02: was a single all-or-nothing check that discarded every op
    # in the response -- including unrelated valid ADDs -- for one bad
    # UPDATE/DELETE target id. See drop_invalid_target_ops's own docstring
    # for the measured impact (round 6: ADD 98-100%, DELETE ~0%, UPDATE
    # 0-2% at every step of every arm, including the untrained step-0 base
    # checkpoint) and why only the offending op is dropped now, matching
    # this same function's existing near-duplicate-skip precedent.
    ops, dropped_target_ops = drop_invalid_target_ops(ops, addressable_ids)
    for op in dropped_target_ops:
        target = str(op.get("id", ""))
        key = "skipped_conflicting_id" if target in addressable_ids else "skipped_unknown_id"
        stats[key] += 1

    staged = dict(store)
    staged_next_id = next_id
    touched_ids = set()
    for op in ops:
        if op["op"] == "add":
            while True:
                staged_next_id += 1
                new_id = f"m{staged_next_id}"
                if new_id not in staged:
                    break
            staged[new_id] = normalize_entry({**op, "id": new_id})
            touched_ids.add(new_id)
        elif op["op"] in ("update", "delete"):
            if op["op"] == "update":
                valid_update, update_reason = validate_update(
                    staged[op["id"]], op, trust_content_update=trust_content_update,
                )
                # update_kind is proposer-controlled metadata, not proof that
                # two facts describe the same state/event.  Applying this only
                # to "correction" let an identical destructive write bypass the
                # safeguard by relabeling itself "progression" or "refinement".
                preserve_as_add = not valid_update
                if not preserve_as_add:
                    staged[op["id"]] = merge_structured_entry(staged[op["id"]], op)
                    touched_ids.add(op["id"])
                else:
                    # Preserve both claims instead of destructively replacing
                    # an unrelated event. This is not an information veto: the
                    # proposed new fact is stored under a fresh id and the old
                    # answer-bearing fact remains independently retrievable.
                    while True:
                        staged_next_id += 1
                        new_id = f"m{staged_next_id}"
                        if new_id not in staged:
                            break
                    staged[new_id] = normalize_entry({**op, "id": new_id})
                    touched_ids.add(new_id)
                    stats["updates_preserved_as_adds"] += 1
                    # Keep values numeric so trainer aggregation remains valid,
                    # while making the local replay as attributable as the
                    # server response's preserved_from_update_id record.
                    stats[
                        f"preserved_update::{op['id']}->{new_id}::{update_reason}"
                    ] = 1
            else:
                absorbed_into = op.get("absorbed_into")
                if absorbed_into:
                    # Manual consolidation via UPDATE + DELETE, the two ops
                    # that already have real, validated usage (a dedicated
                    # CONSOLIDATE op was removed after landing at 0 usage
                    # twice, see parse_ops's docstring): this content is
                    # judged fully redundant with (or just folded into, by a
                    # sibling UPDATE) the survivor, so capture it into the
                    # survivor's own history before removing the id -- never
                    # a bare, unrecoverable delete.
                    # Trusting the writer's own id-targeting for the same
                    # reason UPDATE's trust_content_update does: no external
                    # judge, no frame-matching. If the judgment is wrong the
                    # content still survives, just retitled "absorbed"
                    # rather than independently retrievable under its own id.
                    source = normalize_entry(staged[op["id"]])
                    survivor = normalize_entry(staged[absorbed_into])
                    survivor["history"] = survivor["history"] + [{
                        "fact": source["fact"],
                        "source_sessions": source["source_sessions"],
                        "source_span_ids": source["source_span_ids"],
                        "status": "merged_source",
                    }]
                    staged[absorbed_into] = survivor
                    touched_ids.add(absorbed_into)
                    stats["absorbed_via_delete"] += 1
                del staged[op["id"]]

    # Prefix refresh applies transactions locally instead of through the
    # memory server. Mirror the server's dense-encoder entry limit here; the
    # whole-bank budget uses the policy tokenizer and cannot imply that an
    # individual rendered entry fits a different retrieval tokenizer.
    if entry_token_limit and count_entry_tokens is not None:
        for entry_id in touched_ids:
            if entry_id not in staged:
                continue
            if count_entry_tokens(solver_view(staged[entry_id])) > entry_token_limit:
                stats["skipped_entry_limit"] = 1
                stats["transaction_rejected"] = 1
                return [dict(v, id=k) for k, v in store.items()], next_id, stats

    staged_tokens = total_tokens(staged)
    current_tokens = total_tokens(store)
    if staged_tokens > budget_tokens and staged_tokens >= current_tokens:
        # Reject the whole growth transaction; a shrinking transaction is
        # allowed even when inherited state already exceeds today's budget.
        stats["skipped_budget"] = 1
        stats["transaction_rejected"] = 1
        stats["budget_tokens"] = budget_tokens
        stats["would_be_tokens"] = staged_tokens
        stats["current_tokens"] = current_tokens
        stats["overage_tokens"] = staged_tokens - budget_tokens
        return [dict(v, id=k) for k, v in store.items()], next_id, stats

    store = staged
    next_id = staged_next_id
    stats["applied"] = len(ops)

    return [dict(v, id=k) for k, v in store.items()], next_id, stats
