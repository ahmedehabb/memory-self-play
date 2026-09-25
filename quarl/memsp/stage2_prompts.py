"""Stage-2 (M6) shared writer-ops prompt and op parsing.

The writer maintains an EXISTING memory store across sessions: it reads the store
(entries with ids) plus the newly ingested session(s), and emits ADD/UPDATE/DELETE
ops. Shared by the prefix-cache builder, the stage-2 dataset builder, and the
trainer so prompts and parsing never drift apart.
"""

import json
import re
import threading
from collections import Counter
from datetime import timedelta
from dateutil import parser as date_parser
from typing import Dict, List, Tuple

WRITER_OPS_SYSTEM = (
    "You are the writer: a careful long-term memory maintainer for a specific person's "
    "conversations. Your only output mechanism is one complete JSON memory transaction "
    "(add/update/delete operations) per turn -- there is no search tool in this role. "
    "Preserve atomic factual evidence across an ongoing conversation while staying within "
    "the memory budget."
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
# 2026-09-17: switched from three separately-bucketed arrays (add/update/
# delete) to one flat, order-preserving `operations` array, each item self-
# tagged with `op`. Per explicit user direction/design: the bucketed shape
# had no way to express the writer's own intended cross-kind sequencing at
# all (parse_ops used to always flatten add-then-update-then-delete,
# regardless of what order the model actually listed operations in,
# because bucket membership carries no ordering information across
# buckets) -- a flat array's order IS the execution order, which is also
# the more natural shape for incremental single-pass LLM generation (one
# homogeneous list to grow, not three lists to partition items into
# upfront). DELETE's optional `absorbed_into` field is retired from this
# contract in the same change: repeatedly measured at 0% real usage across
# this project's history (see program.md), it added a whole extra
# consolidation code path the writer essentially never actually used.
# apply_ops_locally/memory_server.py's absorption-handling code is left in
# place (harmless dead code, not exercised by this contract) rather than
# torn out in the same change as the wire-schema migration.
WRITER_OPS_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["operations"],
    "properties": {
        "operations": {
            "type": "array",
            "maxItems": WRITER_MAX_ADD_OPS + WRITER_MAX_UPDATE_OPS + WRITER_MAX_DELETE_OPS,
            "items": {
                "oneOf": [
                    {
                        "type": "object", "additionalProperties": False,
                        "required": ["op", "text", "source_span_ids"],
                        "properties": {
                            "op": {"const": "add"},
                            "text": {"type": "string", "minLength": 1},
                            "source_span_ids": {
                                "type": "array", "minItems": 1,
                                "items": {"type": "string", "pattern": r"^s\d+:\d+$"},
                            },
                        },
                    },
                    {
                        "type": "object", "additionalProperties": False,
                        "required": ["op", "id", "update_kind", "text", "source_span_ids"],
                        "properties": {
                            "op": {"const": "update"},
                            "id": {"type": "string", "pattern": r"^m[1-9]\d*$"},
                            "update_kind": {
                                "type": "string",
                                "enum": ["progression", "correction"],
                            },
                            "text": {"type": "string", "minLength": 1},
                            "source_span_ids": {
                                "type": "array", "minItems": 1,
                                "items": {"type": "string", "pattern": r"^s\d+:\d+$"},
                            },
                        },
                    },
                    {
                        "type": "object", "additionalProperties": False,
                        "required": ["op", "id"],
                        "properties": {
                            "op": {"const": "delete"},
                            "id": {"type": "string", "pattern": r"^m[1-9]\d*$"},
                        },
                    },
                ],
            },
        },
    },
}

# Fictional demonstrations are instructional text inside the system prompt, not
# fabricated chat turns. They cover every operation independently and together,
# using the exact input/output shapes seen by the live writer.
WRITER_OPS_INCONTEXT_EXAMPLES = r"""FICTIONAL WRITER EXAMPLES
These examples demonstrate the transaction format only. Their people, facts, ids, and spans do not belong to the live task.

EXAMPLE 1 — ADD
Input:
CURRENT BANK STATUS: 0 of 500 tokens already used (0 entries total; 0 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
(empty)
NEW SESSION(S):
[Session s900 — 10:00 am on 8 May, 2023]
[span_id=s900:1] Ava: I started a pottery class last Sunday.
Output:
{"operations":[{"op":"add","text":"Ava started a pottery class last Sunday","source_span_ids":["s900:1"]}]}

EXAMPLE 2 — UPDATE
Input:
CURRENT BANK STATUS: 8 of 500 tokens already used (1 entry total; 1 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
[m7] Omar has 2 dogs.
NEW SESSION(S):
[Session s901 — 6:00 pm on 2 June, 2023]
[span_id=s901:1] Omar: I have 3 dogs now.
Output:
{"operations":[{"op":"update","id":"m7","update_kind":"progression","text":"Omar has 3 dogs","source_span_ids":["s901:1"]}]}

EXAMPLE 3 — DELETE A RETRIEVED DUPLICATE
Input:
CURRENT BANK STATUS: 18 of 500 tokens already used (2 entries total; 2 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
[m11] Lina's favorite walking route is Cedar Loop.
[m14] Lina's favorite walking route is Cedar Loop.
NEW SESSION(S):
[Session s902 — 9:00 am on 4 July, 2023]
[span_id=s902:1] Lina: Good morning!
Output:
{"operations":[{"op":"delete","id":"m14"}]}

EXAMPLE 4 — MULTIPLE INDEPENDENT OPERATIONS
Input:
CURRENT BANK STATUS: 26 of 500 tokens already used (3 entries total; 3 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
[m20] Noor has 2 cats.
[m21] Noor's favorite trail is Pine Ridge.
[m25] Noor's favorite trail is Pine Ridge.
NEW SESSION(S):
[Session s903 — 7:30 pm on 9 August, 2023]
[span_id=s903:1] Noor: I have 3 cats now.
[span_id=s903:2] Noor: I started volunteering at the food bank last month.
Output:
{"operations":[{"op":"update","id":"m20","update_kind":"progression","text":"Noor has 3 cats","source_span_ids":["s903:1"]},{"op":"delete","id":"m25"},{"op":"add","text":"Noor started volunteering at the food bank last month","source_span_ids":["s903:2"]}]}

EXAMPLE 5 — CORRECTION (the old fact was WRONG, not just outdated)
Input:
CURRENT BANK STATUS: 34 of 500 tokens already used (4 entries total; 4 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
[m30] Dana's flight leaves on Thursday.
NEW SESSION(S):
[Session s904 — 8:00 am on 12 September, 2023]
[span_id=s904:1] Dana: Actually I got the day wrong earlier -- my flight is Friday, not Thursday.
Output:
{"operations":[{"op":"update","id":"m30","update_kind":"correction","text":"Dana's flight leaves on Friday","source_span_ids":["s904:1"]}]}
Use `update_kind:"correction"` only for this exact shape: the speaker states the OLD fact was never
true (a mistake, misremembering, or false premise), never for a state that was genuinely true and
has since changed -- that is `update_kind:"progression"`, shown in the earlier examples.

End of fictional examples. Use only the live task data in the user message below."""

# Keep these short recency reminders in the system message.  They address two
# observed base-checkpoint failure modes without mixing instructions into the
# live user payload, whose only job is to carry bank/session data.
_WRITER_ANTI_REPETITION_REMINDER = (
    "Final reminder: do not repeat an ADD/UPDATE/DELETE once drafted -- each distinct fact "
    "appears in the transaction exactly once."
)
# 2026-09-18: this used to be a second, separate "final reminder" that
# repeated "closing brace" / "second closing brace" / "final brace" several
# times right before generation starts -- explicit user direction against
# that: heavily repeating a specific character/token in-context immediately
# before asking the model to generate can make that exact token MORE
# salient as a plausible next output, the opposite of the intended effect.
# The single-sentence contract in writer_output_contract_text() now carries
# the same "nothing before or after the object" requirement without the
# repeated brace-callouts; nothing else needs to say it again here.

# Compatibility exports for utilities that inspect the original one-example
# assets. They are no longer emitted as user/assistant messages.
WRITER_OPS_DEMO_USER = """RETRIEVED EXISTING MEMORY WORKING SET:
(empty)

NEW SESSION(S):
[Session s900 — 10:00 am on 8 May, 2023]
[span_id=s900:1] Ava: I started a pottery class last Sunday."""
WRITER_OPS_DEMO_ASSISTANT = (
    '{"operations":[{"op":"add","text":"Ava started a pottery class last Sunday",'
    '"source_span_ids":["s900:1"]}]}'
)


def writer_ops_messages(
    task_prompt: str, *, native_thinking: bool = True, system_prompt: str = WRITER_OPS_SYSTEM,
) -> List[dict]:
    """Build one writer chat with examples embedded in the system message.

    ``/no_think`` is Qwen3's own user-prompt mode switch, not a fabricated
    reasoning prefix or output repair.  It is opt-in so a matched full-self-play
    arm can test whether native monologues are causing JSON truncation while the
    solver keeps its normal native reasoning and search behavior.

    ``system_prompt`` defaults to the bare WRITER_OPS_SYSTEM (used by
    writer_review_messages's second-pass review task, which has its own
    separate WRITER_REVIEW_TEMPLATE). The main write-ops call site
    (memsp_ray_trainer.py) passes the fuller WRITER_OPS_SYSTEM + static
    rules instead. Reward details are never model-visible.
    """
    full_system = (
        system_prompt
        + "\n\n" + WRITER_OPS_INCONTEXT_EXAMPLES
        + "\n\n" + _WRITER_ANTI_REPETITION_REMINDER
    )
    if not native_thinking:
        full_system += "\n\n/no_think"
    return [
        {"role": "system", "content": full_system},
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

# 2026-09-16: previously hardcoded the numeric-only UPDATE restriction --
# a real inconsistency with the main writer path once that restriction was
# lifted there. That restriction has since been removed entirely, not just
# defaulted off (see writer_update_guidance_text's docstring), so this
# legacy review utility now shares the exact same UPDATE guidance text as the
# main writer path via writer_update_guidance_text. Production training,
# validation, prefix refresh, and standalone inference do not call this
# utility; they all use the ordinary one-pass writer distribution.
WRITER_REVIEW_RULES_TEMPLATE = """Review a draft memory transaction against the live evidence and emit one COMPLETE REPLACEMENT transaction. The draft is untrusted: it may be truncated, malformed, omit durable facts, lose exact answer-bearing details, use a wrong operation, or cite a wrong span.

Perform a literal span-by-span coverage audit. Resolve short follow-ups, pronouns, demonstratives, confirmed question premises, exact list members, names, relationships, reasons, quantities, places, and temporal wording. Preserve qualifiers, modality, negation, and distinct independently answerable facts. Do not invent information merely to cite every span.

Keep correct draft operations. Remove or fix unsupported, duplicate, destructive, wrong-target, or lossy operations. ADD only facts absent from the retrieved bank.
{update_guidance}
DELETE only a true duplicate whose content survives elsewhere or an explicit retraction; to consolidate two redundant entries, list an UPDATE of the survivor followed by a DELETE of the other. Every ADD/UPDATE must cite only displayed NEW SESSION span ids that directly support it.

Use the live bank status to remain within budget. Return the `operations` array, even when empty. Every operation must be independently valid against the displayed pre-write bank; never make one operation depend on a sibling. Emit only one compact bare JSON object with exactly the writer schema fields; this is a full replacement, not a patch, critique, ledger, Markdown block, or explanation."""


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
    task = (
        f"CURRENT BANK STATUS: {bank_tokens} of {budget} tokens already used "
        f"({bank_entries} entries total). The complete transaction is atomic: "
        f"if its resulting bank exceeds {budget} tokens, every operation is "
        "rejected.\n\n"
        f"PARSER DIAGNOSTIC FOR THE DRAFT:\n{str(diagnostic).strip() or 'unknown'}\n\n"
        f"RETRIEVED EXISTING MEMORY WORKING SET:\n{memory}\n\n"
        f"NEW SESSION(S):\n{sessions}\n\n"
        "UNREFERENCED SPANS IN THE DRAFT:\n"
        f"{', '.join(map(str, unreferenced_spans)) or '(none)'}\n\n"
        "DRAFT TRANSACTION:\n"
        f"{str(draft).strip() or '(empty or truncated)'}\n"
    )
    review_rules = WRITER_REVIEW_RULES_TEMPLATE.format(
        update_guidance=writer_update_guidance_text()
    )
    return writer_ops_messages(
        task,
        native_thinking=native_thinking,
        system_prompt=WRITER_OPS_SYSTEM + "\n\n" + review_rules,
    )


def writer_output_contract_text() -> str:
    """Render schema/output rules; demonstrations live in the system examples.

    2026-09-17: real inference-only data (three independent runs, 660+
    generations on the untrained base checkpoint) found the dominant
    failure was one stray character appended right after an otherwise-
    complete, correctly-shaped bare JSON object -- a `"` in 86% of cases
    (this project's own eval_zero_shot.py used to suppress it with
    grammar-constrained decoding, removed project-wide per explicit user
    direction against any enforcing). Two alternatives were tried and
    explicitly rejected by the user as papering over the behavior instead
    of fixing it: (1) a post-hoc parser that tolerated and stripped the
    stray character, (2) asking the model to wrap the object in an actual
    JSON string literal to match what it seemed to already be reaching
    for. The boundary condition is stated with no parser tolerance at all.

    2026-09-18: an earlier version of this text (and a second "final
    reminder" elsewhere in the system message) stated the boundary rule by
    repeatedly spelling out "closing brace" / "final character `}`" /
    "second closing brace" several times, on the theory that spelling it
    out precisely would help. Per explicit user direction: repeating a
    specific character/token heavily in-context, immediately before asking
    the model to generate, can make that exact token MORE salient as a
    plausible next output -- the opposite of the intended effect. Reduced
    to one plain sentence ("output exactly one valid JSON object... with no
    text before or after it") and the schema/example do the rest; the
    second reminder was removed entirely rather than shortened.

    Separately, per explicit user direction/design discussion, the wire
    schema itself switched from three separately-bucketed arrays (add/
    update/delete) to one flat, order-preserving `operations` array: the
    bucketed shape had no way to express the writer's own intended cross-
    kind sequencing (parse_ops always flattened add-then-update-then-
    delete regardless of the model's real intent), and a flat array is
    also the more natural shape for incremental single-pass generation.
    DELETE's `absorbed_into` field is retired in the same change --
    measured at 0% real usage repeatedly across this project's history.
    """
    return (
        "- OUTPUT CONTRACT: after any native reasoning, output exactly one valid JSON object matching the\n"
        "  schema below, with no text before or after it -- no Markdown fences, no outer string wrapper,\n"
        "  nothing else. Use standard JSON syntax: double quotes for every key and string value, never single\n"
        "  quotes. The object has exactly one key, `operations`, whose value is a single flat array of\n"
        "  operation items -- never separate arrays per kind. Each item has its own `op` field (`add`,\n"
        "  `update`, or `delete`). Every item must be independently valid against the displayed pre-write\n"
        "  bank: never make one operation depend on another operation in the same response. The environment\n"
        "  rejects an invalid item while retaining valid sibling items. ADD items contain exactly\n"
        "  `op,text,source_span_ids`; UPDATE items contain exactly `op,id,update_kind,text,source_span_ids`;\n"
        "  DELETE items contain exactly `op,id`. Use `[]` for `operations` when there is nothing to record.\n"
        "  Follow the realistic fictional examples in this system prompt."
    )


def writer_update_guidance_text() -> str:
    """Render the UPDATE bullet.

    2026-09-16: the old restricted mode (UPDATE mechanically limited to a
    pure numeric-slot change, everything else forced through ADD) was
    removed entirely, not just defaulted off -- per explicit user direction
    ("why trust content update is bool? we should never have the option of
    only like numbers update!! we need real update? so we dont need bool
    and its always on?"). Keeping it as a togglable flag left exactly the
    kind of dead hard-restriction branch this project avoids on principle:
    a live path back to the behavior that was found to make UPDATE nearly
    useless for any real state change. UPDATE now always enriches, refines,
    or corrects an existing entry directly; the old fact is never actually
    discarded even so -- the environment preserves it in the entry's own
    history (visible to the solver as a prior state), so a wrong or overly
    bold update still keeps the old answer-bearing fact retrievable.
    """
    return (
        "- UPDATE enriches, refines, or corrects an existing entry: the fact refers to the SAME entity or\n"
        "  event as the targeted id and its new text supersedes the old one, without needing to differ only\n"
        "  in a number. An `update` operation has exactly `op,id,update_kind,text,source_span_ids`. Target the\n"
        "  id whose CURRENT state this genuinely continues, corrects, or adds detail to -- never a different\n"
        "  person's or a different event's entry. The environment preserves the old fact in the entry's own\n"
        "  history rather than discarding it, so use UPDATE whenever the new text is really about the same\n"
        "  evolving state; use ADD only for a genuinely new, independent fact. When two retrieved entries are\n"
        "  partial versions of the same evolving fact, UPDATE the survivor with the complete fact and DELETE\n"
        "  the redundant entry. Both operations must independently target ids from the displayed pre-write bank.\n"
        "  Never consolidate independently answer-bearing episodes.\n"
        "- CHOOSING update_kind: use `progression` when the OLD fact was genuinely true and has since\n"
        "  changed, advanced, or gained detail -- the normal case for any evolving state. Use `correction`\n"
        "  only when the speaker states the OLD fact was never true at all: a mistake, misremembering, or a\n"
        "  premise now stated as false -- not merely outdated. When unsure which applies, use `progression`;\n"
        "  it is the default and the far more common real case."
    )


# 2026-09-16: split from one WRITER_OPS_TEMPLATE (mixing this huge, never-
# varying rules block with per-call bank-status numbers and the actual
# memory/session data) into a static rules block (WRITER_STATIC_RULES,
# composed into the SYSTEM message) and a data-only task template
# (WRITER_TASK_TEMPLATE, further down). No wording changed anywhere below,
# only which message role carries it. Per explicit user direction: "i want
# all the prompt rules for all roles to be system !! and then task or user
# prompt only contains like the new data or session or example to take and
# generate". See program.md 2026-09-16.
WRITER_STATIC_RULES = """Below is a RETRIEVED WORKING SET from a larger long-term memory bank, followed by NEW session(s) you have just observed. Exhaustively extract durable facts from the new sessions, compare each fact with relevant retrieved entries, and emit safe memory operations. Later, questions about BOTH old and new sessions must be answered from the bank through retrieval.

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
  emit no operation when a retrieved entry already states the complete unchanged fact. The
  `operations` list is intended to hold many items. Choose that operation by
  checking the RETRIEVED EXISTING MEMORY WORKING SET first: ADD only when no retrieved entry covers
  the fact, UPDATE when one covers the same person and the exact same state/event, and DELETE only
  under the narrow retraction/duplicate rule below. Do not ADD a fact a retrieved entry already states.
- STATE/IDENTITY KEY: before UPDATE, name the exact key being changed (for example `Soren.pet_count`,
  `Wren.sailboat_restoration_status`, or `Odile.shelter_volunteering_status`). Sharing a broad theme,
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
  ("Marek did a squat at the gym") unless the surrounding dialogue text itself states that.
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
- ADD a genuinely new durable fact. An `add` operation has exactly `op,text,source_span_ids`;
  it never has `id` or `update_kind`. Never ADD a restatement or
  paraphrase of a retrieved entry: the bank already carries entries that are word-for-word
  duplicates of each other, and each one wastes budget and displaces a distinct fact from the
  solver's bounded retrieval results. If the fact is already present and unchanged, emit no
  operation for it; if it is present but has moved on, that is an UPDATE of that entry, not a new
  ADD -- see the UPDATE guidance below. The environment does not semantically deduplicate the bank
  for you: assume every ADD consumes memory budget and competes with distinct answer-bearing facts.
  Omit an unchanged fact whenever it is already covered.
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
- When RETRIEVED EXISTING MEMORY WORKING SET is `(empty)`, there are no addressable ids: emit no
  `update` or `delete` operation. Never guess that an id such as `m0` exists.
- A real long-term memory does not just grow: it also retires what has become redundant, so the
  budget keeps holding distinct facts instead of restatements. DELETE an exact duplicate or clear
  paraphrase whenever both are visible in the retrieved working set, even when the NEW SESSION does
  not mention that duplicated fact; keep one complete survivor and delete the redundant id. DELETE
  also when the speaker explicitly retracts a claim as false or never having happened. A normal state
  change or contradiction is an UPDATE (which preserves the old dated state in history), never a
  DELETE and never a new ADD. "Same broad topic," "old," and "less detailed" are never sufficient on
  their own. Never mass-delete. A `delete` operation has exactly `op,id`.
- Keep the final memory state under {budget} model tokens. The outer JSON object must be complete
  and parseable or no operation can be read. Once it parses, each operation is checked independently:
  a valid operation remains usable when a sibling operation is invalid. Every operation must target
  only the displayed pre-write bank and must not depend on another operation in the same response.
- ANTI-REPETITION CEILINGS: at most 40 `add` operations, 24 `update` operations, and 8 `delete`
  operations in one response. These are safety ceilings, never goals. Once an operation is drafted,
  do not revisit it later in the list; merge any missing same-fact detail into that one item instead
  of drafting a second operation for the same id.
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
  finds redundant, not just what it is about to add: when you find one, list an UPDATE of the
  entry you are keeping followed by a DELETE of the other, exactly as shown above, (4) separately
  check whether the RETRIEVED entries, read together with what the NEW evidence just confirmed,
  jointly imply a fact that no single entry states outright -- if so, ADD that induced fact citing
  the confirming NEW SESSION span, exactly as shown above, (5) every cited
  value starts
  with `s` and comes verbatim from a displayed NEW SESSION span_id (memory ids start with `m` and
  can never be citations), and (6) every operation has exactly the fields required by its kind.
- Check coverage and operation choice once, then emit the transaction without drafting it repeatedly.
{output_contract}
- Emit compact single-line JSON. The JSON syntax uses double quotes; avoid decorative quotation
  marks inside `text`. If a literal quote is answer-bearing, escape it as `\\\"` in the string.
- The `operations` list may contain as many items as needed. Do not write ids or source_sessions
  inside `text`; ids for ADD and all provenance metadata are assigned by the environment. The hard
  memory-token budget determines which valid growth can apply within the anti-repetition ceilings.
- Every ADD/UPDATE must cite all NEW SESSION span_id values that directly support its atomic
  fact. Never invent a span_id and never cite a retrieved-memory span as new evidence.
"""

WRITER_TASK_TEMPLATE = """CURRENT BANK STATUS: {bank_tokens} of {budget} tokens already used ({bank_entries} entries total
in the bank -- only the {shown_entries} most relevant to the new session(s) are shown below as your
retrieved working set).

RETRIEVED EXISTING MEMORY WORKING SET:
{memory}

NEW SESSION(S):
{sessions}
"""

# Backward-compatible reconstruction of the pre-2026-09-16 combined template
# for tests and external callers. All in-repository writer call sites use the
# system/data split above.
WRITER_OPS_TEMPLATE = WRITER_STATIC_RULES + "\n\n" + WRITER_TASK_TEMPLATE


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
    if kind not in ("progression", "correction"):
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


def history_evicted_span_ids(old_entry: dict, merged_entry: dict) -> set:
    """Source span ids permanently dropped from one entry by a merge.

    A span is counted only if it no longer appears anywhere on that entry
    (current version or remaining history): re-citing it in the new version
    is not a loss. This is entry-local; whether the span survives on
    ANOTHER live entry is decided by the caller against the final bank.
    """
    pre = list(old_entry.get("history") or [])
    post = list(merged_entry.get("history") or [])
    evicted = [v for v in pre if v not in post]
    if not evicted:
        return set()
    still_cited = {str(s) for s in merged_entry.get("source_span_ids") or []}
    for version in post:
        still_cited.update(str(s) for s in version.get("source_span_ids") or [])
    return {
        str(s) for version in evicted
        for s in version.get("source_span_ids") or []
    } - still_cited


def history_evicted_by_merge(old_entry: dict, merged_entry: dict) -> Tuple[int, int]:
    """(versions, entry-local source_spans) permanently dropped by a merge.

    merge_structured_entry only appends the just-superseded version then
    slices from the end, so any pre-merge history version absent afterwards
    was pushed out by MAX_ENTRY_HISTORY. The span count is an UPPER BOUND on
    real loss (see history_evicted_span_ids).
    """
    pre = list(old_entry.get("history") or [])
    post = list(merged_entry.get("history") or [])
    versions = len([v for v in pre if v not in post])
    return versions, len(history_evicted_span_ids(old_entry, merged_entry))


_UPDATE_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "in", "is", "it", "of",
    "on", "or", "she", "that", "the", "their", "they", "to", "was", "were",
    "with", "now", "new",
}

def validate_update(old_entry: dict, new_op: dict) -> Tuple[bool, str]:
    """Trust any genuinely new, non-empty UPDATE content.

    2026-09-16: the old restricted mode (only an exact no-op or a pure
    numeric-slot change was mechanically provable enough to merge; anything
    else -- a genuine progression, correction, or refinement -- was
    rejected and preserved as a disconnected fresh ADD instead) was removed
    entirely, not just defaulted off, per explicit user direction ("why
    trust content update is bool? we should never have the option of only
    like numbers update!! we need real update? so we dont need bool and its
    always on?"). That restriction made UPDATE nearly useless for any real
    state change (a job change, a status change, etc all had to go through
    ADD alongside the now-stale old fact), and keeping it as a togglable
    flag left a live path back to that behavior.

    This trusts the ``id`` the writer already had to get right (it must be
    an addressable, existing entry -- validated by the caller before this
    function ever runs) plus the writer's own new content, exactly as in
    the reference "UPDATE enriches/refines/corrects an existing memory_id
    without removing prior factual information" design this project's own
    writer prompt already asks for. The "without removing prior
    information" half of that contract is enforced by every caller: an
    accepted update is applied via ``merge_structured_entry``, which
    appends the OLD fact into the entry's own ``history`` (rendered to the
    solver, never silently dropped) rather than discarding it -- so
    trusting the content here does not reopen a destructive-overwrite risk.

    An external judge model and trusting the writer's own ``update_kind``
    label (tried before this function existed -- a destructive write could
    relabel itself "progression" to bypass the safeguard) were both ruled
    out for this project; ``update_kind`` is still never consulted here.
    """
    old, new = normalize_entry(old_entry), normalize_entry(new_op)
    old_fact, new_fact = old["fact"].strip(), new["fact"].strip()
    old_norm = re.sub(r"\W+", " ", old_fact.lower()).strip()
    new_norm = re.sub(r"\W+", " ", new_fact.lower()).strip()
    if old_norm == new_norm:
        return True, "exact_noop"
    if not new_norm:
        return False, "empty_update_content"
    return True, "trusted_content_update"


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
        self._cache: dict[str, list[list[float]]] = {}
        self._lock = threading.Lock()

    def _encode_cached(self, texts: List[str]) -> List[list[list[float]]]:
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        for start in range(0, len(missing), 128):
            chunk = missing[start : start + 128]
            encoded_groups = self.encoder.encode_documents(chunk)
            for text, embeddings in zip(chunk, encoded_groups):
                # Retain every normalized passage vector. Averaging chunks
                # dilutes a locally relevant fact with unrelated history and,
                # without re-normalization, makes the fixed similarity floor
                # depend on document length/content diversity. The query must
                # be allowed to select the matching region, exactly as in the
                # solver and raw-session retrievers.
                self._cache[text] = [
                    list(map(float, embedding)) for embedding in embeddings
                ]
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
            document_chunks = self._encode_cached(texts)
            query_chunks = self._encode_cached([
                f"{self.QUERY_PREFIX}{query}"
            ])[0]
        scores = [
            max(
                sum(left * right for left, right in zip(query_vector, document_vector))
                for query_vector in query_chunks
                for document_vector in chunks
            )
            for chunks in document_chunks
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
    """Parse the strict outer envelope and validate each operation independently.

    A response whose outer envelope is not valid JSON with exactly one
    ``operations`` list (including truncation, Markdown/XML wrappers, or double
    serialization) is unreadable and executes zero operations. Once that
    envelope parses, list items are independent: malformed items are reported
    and omitted while schema-valid siblings are returned in their original
    order. ``contract_valid`` remains false when any item is malformed so the
    sampled writer trajectory receives the existing invalid-contract training
    signal; ``envelope_valid`` distinguishes that case from an unreadable outer
    response so the environment can still apply the valid siblings.

    2026-08-31: this used to also gate two additional arrays, ``derive`` and
    ``consolidate`` (a MERGE op combining >=2 existing entries into one,
    later split into these two single-purpose ops). Removed after landing at
    0 usage twice -- val preflight and a full 32-branch self-play run, both
    zero, even with a front-loaded populated worked example.

    2026-09-17: the wire schema itself switched from three separately-
    bucketed arrays (``add``/``update``/``delete``) to one flat, order-
    preserving ``operations`` array, each item self-tagged with ``op`` --
    see WRITER_OPS_JSON_SCHEMA's own comment. DELETE's ``absorbed_into``
    field (manual UPDATE+DELETE consolidation) is retired in the same
    change: measured at 0% real usage repeatedly across this project's
    history. Everything downstream of this parse step (``apply_ops_locally``,
    reward computation, provenance attachment) already operated on a flat,
    ordered ``[{"op": ..., ...}, ...]`` list regardless of wire shape, so
    only this function's own wire-reading section changed.
    """
    diagnostics = {
        "partial": False,
        "contract_valid": False,
        "envelope_valid": False,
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
    #
    # 2026-09-17: real inference-only bootstrap data (three independent
    # runs, 660+ combined attempts on the untrained base checkpoint) found
    # one dominant failure shape: an otherwise-complete, correctly-shaped
    # JSON object with one stray character (86% of cases a `"`) appended
    # right after the final closing brace. Two mitigations were tried --
    # a parser that tolerated and stripped the stray character, and asking
    # the model to wrap the object in an actual JSON string literal to
    # match what it seemed to be reaching for -- and both were explicitly
    # rejected by the user as papering over the behavior rather than
    # fixing it. This parser stays strict with no tolerance of any kind:
    # writer_output_contract_text's boundary rules (first char `{`, final
    # char `}`, nothing at all after it) are the actual fix under test; if
    # they alone do not resolve it on real data, that is real information
    # about the base checkpoint, not something to route around here.
    if "<" in scope or ">" in scope:
        return reject("unexpected_markup")

    try:
        payload = json.loads(scope)
    except (json.JSONDecodeError, TypeError):
        return reject("invalid_json")
    if not isinstance(payload, dict):
        return reject("invalid_top_level_schema")
    if set(payload) != {"operations"}:
        return reject("invalid_top_level_schema")
    if not isinstance(payload["operations"], list):
        return reject("operations_not_list")
    diagnostics["envelope_valid"] = True
    raw_count = len(payload["operations"])
    raw_operations = payload["operations"]
    diagnostics["raw_operations"] = raw_count
    per_kind_limits = {
        "add": WRITER_MAX_ADD_OPS,
        "update": WRITER_MAX_UPDATE_OPS,
        "delete": WRITER_MAX_DELETE_OPS,
    }

    parsed = []
    op_errors = []
    accepted_kind_counts = Counter()
    span_re = re.compile(r"^s\d+:\d+$")
    for index, raw in enumerate(raw_operations):
        if not isinstance(raw, dict):
            op_errors.append(f"operation_{index}_not_object")
            continue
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
        if error is None and set(raw) != required:
            error = f"operation_{index}_invalid_fields"
        if error is None and kind in ("update", "delete") and (
            not isinstance(raw["id"], str)
            or not re.fullmatch(r"m[1-9]\d*", raw["id"])
        ):
            error = f"operation_{index}_invalid_id"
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
                    "progression", "correction"
                }:
                    error = f"operation_{index}_invalid_update_kind"
        if error is None:
            accepted_kind_counts[kind] += 1
            if accepted_kind_counts[kind] > per_kind_limits[kind]:
                error = f"operation_{index}_too_many_{kind}_operations"
        # Optional caller-owned guard for hostile external inputs. Like the
        # prompted per-kind ceilings, it rejects only excess items after a
        # readable envelope rather than discarding valid earlier siblings.
        if error is None and max_ops > 0 and len(parsed) >= max_ops:
            error = f"operation_{index}_too_many_operations"
        if error is not None:
            op_errors.append(error)
        else:
            parsed.append(dict(raw))

    if op_errors:
        diagnostics.update({
            "partial": True,
            "contract_valid": False,
            "valid_operations": len(parsed),
            "invalid_operations": len(op_errors),
            "valid_operation_frac": (
                len(parsed) / raw_count if raw_count else 1.0
            ),
            "error": op_errors[0],
            "operation_errors": op_errors,
        })
        if return_diagnostics:
            return parsed, diagnostics
        return (parsed, True) if return_status else parsed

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
    # 2026-09-17: only track ids this same response has already DELETED, not
    # every id any op has touched. Touching one id twice (two UPDATEs, or an
    # UPDATE then a DELETE, of the same still-live id) is not inherently
    # broken -- ops apply sequentially against a mutating store, so the
    # second op just sees the first op's result, same as any other
    # sequential edit. The only genuinely unaddressable case is a LATER op
    # naming an id an EARLIER op in this same response already deleted --
    # that id is truly gone, functionally identical to an invented id the
    # model never saw, so it gets the same treatment.
    deleted_so_far: set = set()
    for op in ops:
        if op.get("op") not in ("update", "delete"):
            kept.append(op)
            continue
        target = str(op.get("id", ""))
        if target not in addressable or target in deleted_so_far:
            dropped.append(op)
            continue
        if op["op"] == "delete":
            deleted_so_far.add(target)
        kept.append(op)
    return kept, dropped


def validate_operation_targets(ops: List[dict], addressable_ids) -> str | None:
    """Validate edit targets against the bank shown before this transaction.

    A response cannot address an ADD it creates itself, invent an unseen id,
    or act on an id it already deleted earlier in this same response (that
    id is now truly gone, functionally identical to one it never saw --
    reuses the same unknown_target_id error rather than a separate label).
    Returns a stable error code so callers can reject the complete response
    before changing memory.

    2026-09-17: this used to also reject a transaction for touching the
    same STILL-LIVE id twice (two UPDATEs, or an UPDATE then a DELETE, of
    one id) via a separate "conflicting_target_id" error -- a hand-crafted
    rule with no technical grounding: apply_ops_locally already applies ops
    strictly in list order against a mutable staged dict, so a second op
    touching an id an earlier op edited (but did not delete) is not
    ambiguous or unsafe, it just sees that id's post-first-op state, same
    as any other sequential edit. Real bootstrap data showed this rule
    rejecting otherwise-good, fully-grounded transactions outright (4 of 28
    invalid windows in one 264-window sample). Removed per explicit user
    direction against hand-crafted rejection rules with no real
    consequence behind them -- but a delete really does make an id
    unaddressable, so a later op naming it is a genuine, visible contract
    violation, not a silently absorbed one.
    """
    addressable = {str(value) for value in addressable_ids}
    deleted_so_far: set = set()
    for op in ops:
        if op.get("op") not in ("update", "delete"):
            continue
        target = str(op.get("id", ""))
        if target not in addressable or target in deleted_so_far:
            return f"unknown_target_id:{target}"
        if op["op"] == "delete":
            deleted_so_far.add(target)
    return None


def apply_ops_locally(entries: List[dict], ops: List[dict], budget_tokens: int,
                      next_id_start: int, count_tokens=None,
                      entry_token_limit=None, count_entry_tokens=None,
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
        # 2026-09-19: distinct from every metric above -- these count real,
        # permanent provenance loss caused by MAX_ENTRY_HISTORY's cap
        # (stage2_prompts.py), not a measurement gap. A version pushed out
        # of an entry's own `history` list is gone from that entry for
        # good; no downstream metric can recover it after the fact, so it
        # must be counted at the moment it happens.
        "history_evicted_versions": 0, "history_evicted_source_spans": 0,
        # Entry-local evicted span ids, so a caller holding the FINAL bank can
        # separate genuinely lost spans from ones still cited elsewhere.
        "history_evicted_span_ids": [],
    }
    # Stage history-eviction diagnostics alongside the staged memory state.
    # A later whole-transaction budget/entry-limit rejection returns the
    # original bank, so it must also return zero committed evictions.
    staged_history_evicted_versions = 0
    staged_history_evicted_source_spans = 0
    staged_history_evicted_span_ids = []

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
            # drop_invalid_target_ops already removed any op naming an id
            # this same transaction deleted earlier (or an id that was never
            # addressable), so every op reaching this loop has a real,
            # currently-live target -- no existence guard needed here.
            if op["op"] == "update":
                valid_update, update_reason = validate_update(staged[op["id"]], op)
                # update_kind is proposer-controlled metadata, not proof that
                # two facts describe the same state/event.  Applying this only
                # to "correction" let an identical destructive write bypass the
                # safeguard by relabeling itself "progression" or "refinement".
                preserve_as_add = not valid_update
                if not preserve_as_add:
                    merged = merge_structured_entry(staged[op["id"]], op)
                    n_versions, n_spans = history_evicted_by_merge(
                        staged[op["id"]], merged,
                    )
                    staged_history_evicted_versions += n_versions
                    staged_history_evicted_source_spans += n_spans
                    staged_history_evicted_span_ids.extend(sorted(
                        history_evicted_span_ids(staged[op["id"]], merged)
                    ))
                    staged[op["id"]] = merged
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
    stats["history_evicted_versions"] = staged_history_evicted_versions
    stats["history_evicted_source_spans"] = staged_history_evicted_source_spans
    stats["history_evicted_span_ids"] = staged_history_evicted_span_ids

    return [dict(v, id=k) for k, v in store.items()], next_id, stats
