"""Stage-2 (M6) shared writer-ops prompt and op parsing.

The writer maintains an EXISTING memory store across sessions: it reads the store
(entries with ids) plus the newly ingested session(s), and emits ADD/UPDATE/DELETE
ops. Shared by the prefix-cache builder, the stage-2 dataset builder, and the
trainer so prompts and parsing never drift apart.
"""

import json
import re
import threading
from typing import Dict, List, Optional, Tuple

WRITER_OPS_SYSTEM = (
    "You are the writer: a careful long-term memory maintainer for a specific person's "
    "conversations. Your only output mechanism is one complete JSON memory transaction "
    "(add/update/delete operations) per turn -- there is no search tool in this role. "
    "Preserve atomic factual evidence across an ongoing conversation while staying within "
    "the memory budget."
)

# 2026-10-01: the per-kind operation ceilings (40 ADD / 24 UPDATE / 8 DELETE per response)
# were deleted as a hand-set limit: they fired once in 1,628 validation writer transactions.
# The response-length cap and the memory budget already bound a transaction.

# 2026-09-30: the optional per-entry `event_time` field (2026-09-29) is gone.
# The writer filled it on 1-8% of entries and training never raised that, so
# it was schema, cleaning, merge and rendering code for a field the model did
# not use. WHEN an event happened now belongs inside the fact text itself
# (WRITER_TIME_RULE below); the environment still attaches the recording date.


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
                        "required": ["op", "id", "text", "source_span_ids"],
                        "properties": {
                            "op": {"const": "update"},
                            "id": {"type": "string", "pattern": r"^m[1-9]\d*$"},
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
CURRENT BANK STATUS: 0 of 500 tokens already used (0% full); room for this write: 500 tokens (0 entries total; 0 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
(empty)
NEW SESSION(S):
[Session s900 — 10:00 am on 10 May, 2021]
[span_id=s900:1] Ava: I started a pottery class last Sunday.
Output:
{"operations":[{"op":"add","text":"Ava started a pottery class last Sunday","source_span_ids":["s900:1"]}]}
After this transaction the bank holds a new entry with an id the environment assigns:
- [m1] CURRENT: Ava started a pottery class last Sunday [recorded: 10:00 am on 10 May, 2021]

EXAMPLE 2 — UPDATE
Input:
CURRENT BANK STATUS: 4 of 500 tokens already used (1% full); room for this write: 496 tokens (1 entry total; 1 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m7] CURRENT: Omar has 2 dogs [recorded: 5:30 pm on 3 April, 2023]
NEW SESSION(S):
[Session s901 — 6:00 pm on 2 June, 2023]
[span_id=s901:1] Omar: I have 3 dogs now.
Output:
{"operations":[{"op":"update","id":"m7","text":"Omar has 3 dogs","source_span_ids":["s901:1"]}]}
The new text replaces the old one: "Omar has 2 dogs" is no longer in the memory. After this transaction m7 reads:
- [m7] CURRENT: Omar has 3 dogs [recorded: 6:00 pm on 2 June, 2023]

EXAMPLE 3 — DELETE A RETRIEVED DUPLICATE
Input:
CURRENT BANK STATUS: 18 of 500 tokens already used (4% full); room for this write: 482 tokens (2 entries total; 2 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m11] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 8:15 am on 2 May, 2023]
- [m14] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 7:40 pm on 19 June, 2023]
NEW SESSION(S):
[Session s902 — 9:00 am on 4 July, 2023]
[span_id=s902:1] Lina: Good morning!
Output:
{"operations":[{"op":"delete","id":"m14"}]}
m14 states the same fact as m11, so it is deleted. After this transaction only m11 remains; m14 is gone and the tokens its text used are free again:
- [m11] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 8:15 am on 2 May, 2023]

EXAMPLE 4 — MULTIPLE INDEPENDENT OPERATIONS
Input:
CURRENT BANK STATUS: 26 of 500 tokens already used (5% full); room for this write: 474 tokens (3 entries total; 3 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m20] CURRENT: Noor has 2 cats [recorded: 6:00 pm on 11 March, 2023]
- [m21] CURRENT: Noor's favorite trail is Pine Ridge [recorded: 6:00 pm on 11 March, 2023]
- [m25] CURRENT: Noor's favorite trail is Pine Ridge [recorded: 1:20 pm on 30 May, 2023]
NEW SESSION(S):
[Session s903 — 7:30 pm on 9 August, 2023]
[span_id=s903:1] Noor: I have 3 cats now.
[span_id=s903:2] Noor: I started volunteering at the food bank last month.
Output:
{"operations":[{"op":"update","id":"m20","text":"Noor has 3 cats","source_span_ids":["s903:1"]},{"op":"delete","id":"m25"},{"op":"add","text":"Noor started volunteering at the food bank last month","source_span_ids":["s903:2"]}]}

EXAMPLE 5 — CONTENT, NOT CONVERSATION
Input:
CURRENT BANK STATUS: 0 of 500 tokens already used (0% full); room for this write: 500 tokens (0 entries total; 0 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
(empty)
NEW SESSION(S):
[Session s905 — 4:00 pm on 3 March, 2023]
[span_id=s905:1] Rhea: I went to the harbor lantern festival yesterday. The banners all said "Light the Way Home".
[span_id=s905:2] Ivo: Wow, that sounds amazing! What was the best part?
[span_id=s905:3] Rhea: Releasing a paper lantern with my sister Mira.
[span_id=s905:4] Ivo: Thanks for sharing, that's lovely.
Output:
{"operations":[{"op":"add","text":"Rhea went to the harbor lantern festival yesterday","source_span_ids":["s905:1"]},{"op":"add","text":"The banners at the harbor lantern festival Rhea attended said 'Light the Way Home'","source_span_ids":["s905:1"]},{"op":"add","text":"The best part of the harbor lantern festival for Rhea was releasing a paper lantern with her sister Mira","source_span_ids":["s905:2","s905:3"]}]}
Ivo's question and thanks add no entry of their own; the quoted banner text is kept word for word.

EXAMPLE 6 — LONG CHATTY TURN: EVERY TIME PHRASE SURVIVES
Input:
CURRENT BANK STATUS: 0 of 500 tokens already used (0% full); room for this write: 500 tokens (0 entries total; 0 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
(empty)
NEW SESSION(S):
[Session s907 — 2:10 pm on 9 August, 2023]
[span_id=s907:1] Sanne: Hey Oswin! Guess what I did this week - I applied to three nursing programs! Big step. Also, my brother Teun made me this ceramic mug for my 21st birthday ten years ago and I still use it every morning, it reminds me of home. Oh and yesterday I finally ran 10 km without stopping. [shared photo: a photography of a white mug with a blue rim]
Output:
{"operations":[{"op":"add","text":"Sanne applied to three nursing programs this week","source_span_ids":["s907:1"]},{"op":"add","text":"Sanne's brother Teun made her a ceramic mug for her 21st birthday ten years ago; she still uses it every morning and it reminds her of home; her shared photo shows it as a white mug with a blue rim","source_span_ids":["s907:1"]},{"op":"add","text":"Sanne ran 10 km without stopping yesterday","source_span_ids":["s907:1"]}]}
"this week", "ten years ago" and "yesterday" are answer-bearing and stay in the facts exactly as said; a later question "How long ago was Sanne's 21st birthday?" is answerable only because "ten years ago" was kept. Never replace them with the session date. The photo shows the mug she is talking about, so its visible detail goes into the mug fact instead of a separate caption entry.

EXAMPLE 7 — A REPEATED MENTION IS NOT AN UPDATE; NEW INFORMATION WITH ITS OWN TIME IS
Input:
CURRENT BANK STATUS: 60 of 500 tokens already used (12% full); room for this write: 440 tokens (2 entries total; 2 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m40] CURRENT: Oswin took his kids to a climbing gym last Friday [recorded: 2:10 pm on 9 August, 2023]
- [m41] CURRENT: Oswin is training for a half-marathon in October [recorded: 2:10 pm on 9 August, 2023]
NEW SESSION(S):
[Session s908 — 11:00 am on 30 September, 2023]
[span_id=s908:1] Oswin: Remember that climbing gym trip with the kids? Still talking about it. Anyway, I finished the half-marathon last Sunday, 1h58!
Output:
{"operations":[{"op":"update","id":"m41","text":"Oswin finished the half-marathon last Sunday in 1h58","source_span_ids":["s908:1"]}]}
The climbing trip is only mentioned again, so m40 keeps its original date and gets no operation (re-emitting it as an update would wrongly move "last Friday" to 30 September). The half-marathon result is new information with its own time, so it updates m41 and carries "last Sunday" from this session.

EXAMPLE 8 — A DIFFERENT EVENT ON A KNOWN TOPIC IS A NEW ENTRY, NOT AN APPENDED ONE
Input:
CURRENT BANK STATUS: 40 of 500 tokens already used (8% full); room for this write: 460 tokens (1 entry total; 1 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m12] CURRENT: Wren adopted a greyhound named Pip last Sunday [recorded: 4:00 pm on 3 March, 2024]
NEW SESSION(S):
[Session s909 — 6:30 pm on 21 March, 2024]
[span_id=s909:1] Wren: Pip had her first vet visit yesterday, all healthy. She is terrified of the stairs though, we carry her up every night.
Output:
{"operations":[{"op":"add","text":"Wren's greyhound Pip had her first vet visit yesterday and is healthy","source_span_ids":["s909:1"]},{"op":"add","text":"Wren's greyhound Pip is terrified of the stairs; Wren carries her up every night","source_span_ids":["s909:1"]}]}
The vet visit and the fear of stairs are different events and states from the adoption m12 records, so each is its own entry with this session's date and m12 is left alone. Appending them to m12 would merge different events into one entry. (If Wren later says Pip is no longer afraid of the stairs, that UPDATEs the stairs entry.)

EXAMPLE 9 — MORE DETAIL ABOUT THE SAME FACT IS AN UPDATE; THE OLD RELATIVE TIME IS NOT COPIED, ITS DATE IS
Input:
CURRENT BANK STATUS: 12 of 500 tokens already used (2% full); room for this write: 488 tokens (1 entry total; 1 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m30] CURRENT: Lena moved to Porto last month (April 2023) [recorded: 9:00 am on 10 May, 2023]
NEW SESSION(S):
[Session s910 — 5:15 pm on 2 July, 2023]
[span_id=s910:1] Lena: The move to Porto was for a job at a design studio, and my partner Joao came with me.
Output:
{"operations":[{"op":"update","id":"m30","text":"Lena moved to Porto in April 2023 for a job at a design studio, together with her partner Joao","source_span_ids":["s910:1"]}]}
This session adds detail about the same move, so m30 is rewritten. The new text replaces the old one and is recorded on 2 July 2023, so "last month" is not copied into it (it would then read as June 2023); the old text is gone from the memory, so the date it resolved to, April 2023, is carried into the new text. After this transaction m30 reads:
- [m30] CURRENT: Lena moved to Porto in April 2023 for a job at a design studio, together with her partner Joao [recorded: 5:15 pm on 2 July, 2023]

End of fictional examples. Use only the live task data in the user message below."""

# 2026-10-15 (memsp.writer_prompt_style=full_v2): the one example added to the ``full`` examples,
# shown only when the store answers (WRITER_FEEDBACK_RETRIES > 0). Real shape: live follow-ups that
# made room after a refusal (ms22 m1 s4 hist-32 s17: DELETE an entry another one covers + write the
# refused fact; m1 s14 hist-46 s4: fold into an UPDATE + DELETE). The fold is a detail of the SAME
# event the entry holds, as the full UPDATE rules require, and its date is already written in the
# text. Task message in the live full rendering (session header with weekday); the store's answer
# exactly as writer_env renders it; token counts real (Qwen3 tokenizer, charged_text; checked by
# tests/test_writer_env_feedback.py). Names invented, absent from LoCoMo and hist25.
# The follow-up transaction comes right after the store's answer, as in live replies (0 of 341 live
# follow-ups opened a <think>; after </information> the qwen3_think template continues in plain
# text). A first version showed a <think> block there: at budget 0.18, 5 of 6 refused replies then
# continued with plain prose about what was applied and no transaction (full: 2 of 17).
WRITER_FULL_V2_REFUSAL_EXAMPLE = r"""EXAMPLE 10 — A REFUSED OPERATION, AND A FOLLOW-UP THAT MAKES ROOM
Input:
CURRENT BANK STATUS: 111 of 150 tokens already used (74% full); room for this write: 39 tokens (6 entries total; 6 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m2] CURRENT: Noor has 2 cats, Quill and Sorrel [recorded: 6:00 pm on 14 July, 2023]
- [m5] CURRENT: Noor works night shifts as a pharmacist and is saving for a trip to Japan next spring (spring 2024) [recorded: 6:00 pm on 14 July, 2023]
- [m6] CURRENT: Noor enjoys going hiking on Sunday mornings and goes almost every week [recorded: 6:00 pm on 14 July, 2023]
- [m7] CURRENT: Noor's favorite trail is Larkspur Trail; she hikes it every Sunday morning [recorded: 6:00 pm on 14 July, 2023]
- [m8] CURRENT: Noor signed up for the Larkspur 10K on 30 September 2023, her first race ever [recorded: 6:00 pm on 14 July, 2023]
- [m9] CURRENT: Noor thinks hiking alone helps her clear her head after night shifts [recorded: 6:00 pm on 14 July, 2023]
NEW SESSION(S):
[Session s903 — Friday, 7:30 pm on 11 August, 2023]
[span_id=s903:1] Noor: Big news: last Saturday I adopted a third cat, a grey kitten named Fig!
[span_id=s903:2] Dana: Congrats! How are Quill and Sorrel taking it?
[span_id=s903:3] Noor: Sorrel hisses at her, but Quill already sleeps next to her.
[span_id=s903:4] Noor: And training for the 10K is going well: I run four mornings a week with my running club, the Dawn Striders.
[span_id=s903:5] Dana: You'll crush it.
Output (the store's answer is shown where the store inserts it):
{"operations":[{"op":"update","id":"m2","text":"Noor has 3 cats: Quill, Sorrel and Fig, a grey kitten she adopted last Saturday (5 August 2023); Sorrel hisses at Fig, Quill already sleeps next to her","source_span_ids":["s903:1","s903:3"]},{"op":"add","text":"Noor trains for the Larkspur 10K four mornings a week with her running club, the Dawn Striders","source_span_ids":["s903:4"]}]}
<information>
{"result": "applied 1 of 2 operations", "not_applied": [{"operation": 2, "op": "add", "reason": "it does not fit the memory budget (needs 26 tokens; 6 free)", "tokens_needed": 26, "tokens_free": 6}], "memory_tokens": 144, "budget_tokens": 150, "tokens_free": 6, "mechanics": "memory tokens count only the current text of each entry (ids and dates are not counted); a delete frees its entry's tokens; an update replaces its entry's text with the new text, and the old text no longer counts"}</information>

{"operations":[{"op":"delete","id":"m6"},{"op":"update","id":"m8","text":"Noor signed up for the Larkspur 10K on 30 September 2023, her first race ever, and trains for it four mornings a week with her running club, the Dawn Striders","source_span_ids":["s903:4"]}]}
The training entry needs 26 tokens and 6 are free. m6 only says that Noor hikes on Sunday mornings, which m7 already says, so the follow-up deletes it: its 13 tokens are free again and nothing is lost. That makes 19 free, still less than 26, but the training is a detail of the 10K that m8 holds, so it goes into m8 with an UPDATE, which adds only 18 tokens; m8's date, 30 September 2023, is written in its text, so it survives the UPDATE. The cats update is already applied, so it is not sent again. The delete comes first, so its tokens are free when the update is applied. Both are applied and the store says nothing more; the memory holds 149 of 150 tokens. Sending the refused ADD again unchanged would have been refused again: even after the delete only 19 tokens are free."""

# 2026-11-02 (ledger 399): the same example 10 with a follow-up that DELETES a duplicate and then SENDS THE REFUSED
# ADD AGAIN, shortened to fit. The fold-only example above was the only refusal demonstration and ended with "sending
# the refused ADD again unchanged would have been refused again": trained 4B follow-ups made room in ~60% of refusals
# but re-sent the refused operation in 3.8% (34/900, writer_protocol_probe), so the refused fact landed in 2-3%.
# Everything stays visible: the model reads the refusal and re-adds itself. "fold" keeps the old example (default
# until the inference probe decides).
WRITER_REFUSAL_EXAMPLE = "fold"

WRITER_FULL_V2_REFUSAL_EXAMPLE_READD = r"""EXAMPLE 10 — A REFUSED OPERATION, AND A FOLLOW-UP THAT MAKES ROOM
Input:
CURRENT BANK STATUS: 111 of 150 tokens already used (74% full); room for this write: 39 tokens (6 entries total; 6 shown).
RETRIEVED EXISTING MEMORY WORKING SET:
- [m2] CURRENT: Noor has 2 cats, Quill and Sorrel [recorded: 6:00 pm on 14 July, 2023]
- [m5] CURRENT: Noor works night shifts as a pharmacist and is saving for a trip to Japan next spring (spring 2024) [recorded: 6:00 pm on 14 July, 2023]
- [m6] CURRENT: Noor enjoys going hiking on Sunday mornings and goes almost every week [recorded: 6:00 pm on 14 July, 2023]
- [m7] CURRENT: Noor's favorite trail is Larkspur Trail; she hikes it every Sunday morning [recorded: 6:00 pm on 14 July, 2023]
- [m8] CURRENT: Noor signed up for the Larkspur 10K on 30 September 2023, her first race ever [recorded: 6:00 pm on 14 July, 2023]
- [m9] CURRENT: Noor thinks hiking alone helps her clear her head after night shifts [recorded: 6:00 pm on 14 July, 2023]
NEW SESSION(S):
[Session s903 — Friday, 7:30 pm on 11 August, 2023]
[span_id=s903:1] Noor: Big news: last Saturday I adopted a third cat, a grey kitten named Fig!
[span_id=s903:2] Dana: Congrats! How are Quill and Sorrel taking it?
[span_id=s903:3] Noor: Sorrel hisses at her, but Quill already sleeps next to her.
[span_id=s903:4] Noor: And training for the 10K is going well: I run four mornings a week with my running club, the Dawn Striders.
[span_id=s903:5] Dana: You'll crush it.
Output (the store's answer is shown where the store inserts it):
{"operations":[{"op":"update","id":"m2","text":"Noor has 3 cats: Quill, Sorrel and Fig, a grey kitten she adopted last Saturday (5 August 2023); Sorrel hisses at Fig, Quill already sleeps next to her","source_span_ids":["s903:1","s903:3"]},{"op":"add","text":"Noor trains for the Larkspur 10K four mornings a week with her running club, the Dawn Striders","source_span_ids":["s903:4"]}]}
<information>
{"result": "applied 1 of 2 operations", "not_applied": [{"operation": 2, "op": "add", "reason": "it does not fit the memory budget (needs 26 tokens; 6 free)", "tokens_needed": 26, "tokens_free": 6}], "memory_tokens": 144, "budget_tokens": 150, "tokens_free": 6, "mechanics": "memory tokens count only the current text of each entry (ids and dates are not counted); a delete frees its entry's tokens; an update replaces its entry's text with the new text, and the old text no longer counts"}</information>

{"operations":[{"op":"delete","id":"m6"},{"op":"add","text":"Noor trains for the 10K four mornings a week with the Dawn Striders","source_span_ids":["s903:4"]}]}
The training entry needs 26 tokens and 6 are free. The refused ADD is not in the memory: only the follow-up can store it, so the follow-up makes room and then sends it again. m6 only says that Noor hikes on Sunday mornings, which m7 already says, so the follow-up deletes it: its 13 tokens are free again and nothing is lost. That makes 19 free, still less than 26, so the ADD is sent again shortened to 18 tokens; the race is the Larkspur 10K that m8 already names, so nothing is lost by the shorter text. The delete comes first, so its tokens are free when the ADD is applied. The cats update is already applied, so it is not sent again. Both are applied and the store says nothing more; the memory holds 149 of 150 tokens. The same ADD sent again unchanged would have been refused again (26 needed, 19 free); folding the training into m8 with an UPDATE would also have fit."""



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
[Session s900 — 10:00 am on 10 May, 2021]
[span_id=s900:1] Ava: I started a pottery class last Sunday."""
WRITER_OPS_DEMO_ASSISTANT = (
    '{"operations":[{"op":"add","text":"Ava started a pottery class last Sunday",'
    '"source_span_ids":["s900:1"]}]}'
)


def writer_ops_messages(
    task_prompt: str, *, system_prompt: str = WRITER_OPS_SYSTEM,
) -> List[dict]:
    """Build one writer chat with examples embedded in the system message.

    Native thinking is always on (standing user rule): no ``/no_think`` switch exists.

    ``system_prompt`` defaults to the bare WRITER_OPS_SYSTEM. The main
    write-ops call site (memsp_ray_trainer.py) passes the fuller
    WRITER_OPS_SYSTEM + static rules instead. Reward details are never
    model-visible.
    """
    if WRITER_MEMORY_CITATIONS and WRITER_PROMPT_STYLE in ("protocol", "budget"):
        raise ValueError(f"memory citations are worded for the full rulebook styles, not {WRITER_PROMPT_STYLE}")
    if WRITER_PROMPT_STYLE == "protocol":
        full_system = system_prompt + "\n\n" + WRITER_PROTOCOL_EXAMPLES
    elif WRITER_PROMPT_STYLE == "budget":
        full_system = (
            system_prompt
            + "\n\n" + _in_feedback_turn_form(WRITER_BUDGET_EXAMPLES, _NEW_TURN_EXAMPLE_EDITS, "budget examples")
            + "\n\n" + _WRITER_ANTI_REPETITION_REMINDER
        )
    else:
        examples = WRITER_OPS_INCONTEXT_EXAMPLES
        if WRITER_PROMPT_STYLE in FULL_V3_DATED_STYLES:
            examples = _apply_edits(examples, _FULL_V3_DATED_EXAMPLE_EDITS, WRITER_PROMPT_STYLE)
        if WRITER_PROMPT_STYLE == "full_v3_all":
            examples = _apply_edits(examples, _FULL_V3_PHOTO_EXAMPLE_EDITS, WRITER_PROMPT_STYLE)
        if WRITER_PROMPT_STYLE in FULL_V2_STYLES and WRITER_FEEDBACK_RETRIES:
            end = "End of fictional examples. Use only the live task data in the user message below."
            examples = examples.replace(end, writer_refusal_example() + "\n\n" + end)
            if WRITER_MEMORY_CITATIONS:
                examples = _apply_edits(
                    examples, _MEMORY_CITATION_EXAMPLE_EDITS, f"{WRITER_PROMPT_STYLE}+memory_citations",
                )
            if WRITER_FOLLOWUP_THINK_FIRST:
                examples = _followup_think_first(examples)
        full_system = (
            system_prompt
            + "\n\n" + examples
            + "\n\n" + _WRITER_ANTI_REPETITION_REMINDER
        )
    return [
        {"role": "system", "content": full_system},
        {"role": "user", "content": task_prompt},
    ]


# 2026-10-01: the retrieval encoder's per-entry limit, set by the trainer from the memory
# server's status (the same value its write-time check enforces). Stated in the writer
# contract so an enforced limit is never hidden from the writer; None = no fixed limit.
WRITER_ENTRY_TOKEN_LIMIT: Optional[int] = None
# 2026-10-12: set by the trainer from memsp.writer_max_new_tokens / writer_feedback_retries so the
# output contract states the real environment (reply limit; the store's answer when something is not applied).
WRITER_REPLY_TOKEN_LIMIT = 8000
WRITER_FEEDBACK_RETRIES = 0
# 2026-10-18 (memsp.writer_memory_citations, deep_dive_20261018 E2): an ADD/UPDATE may also list
# the ids of displayed memory entries whose content its text carries over; the store resolves each
# id to that entry's recorded turns and session dates. Without it every ADD/UPDATE had to cite a
# turn of the session being written, so merging or shortening OLD entries could not be expressed
# (the only room-making for old memory was DELETE) and an UPDATE re-dated what it kept. This
# switch only selects the rulebook wording (the trainer builds the prompts); the store rule itself
# is the explicit ``memory_citations`` / ``memory_entries`` argument of the functions below, which
# the trainer passes to every validator, including the rollout worker's (writer_env dict).
WRITER_MEMORY_CITATIONS = False
# 2026-10-18 (memsp.writer_followup_think_first, deep_dive_20261018 ledger 166): Example 10 showed the follow-up
# after a refusal as JSON first and its reasoning AFTER the transaction, where it cannot guide it. Every one of
# 190 bench follow-ups started straight with JSON (0 with any reasoning), and the id-enumeration loops (DELETE
# m1, m2, ... m139) start exactly there. With this switch the example's reasoning comes first, inside the
# <think>...</think> the contract already allows for a follow-up, and the outcome stays after it. Prompt only.
WRITER_FOLLOWUP_THINK_FIRST = False
MEMORY_ID_RE = re.compile(r"^m[1-9]\d*$")
# 2026-10-17: set by the trainer from memsp.writer_feedback_turn. "inline": the store's answer is
# inserted in the open reply and the follow-up continues it; "new_turn": the reply ends, the answer
# is a new message and the follow-up is a new reply. The prompt states whichever is real; under
# new_turn only the phrases below change (every other word is the inline text).
WRITER_FEEDBACK_TURN = "inline"
_NEW_TURN_CONTRACT_EDITS = (
    ("it says nothing and your reply is finished", "it says nothing and the write is finished"),
    ("the store answers inside\n  <information>...</information> with a JSON object",
     "the store answers in a new\n  message, inside <information>...</information>, with a JSON object"),
    ("You then\n  continue your reply: you may reason", "You then\n  reply to that message: you may reason"),
    ("it already applied from this reply is in effect", "it already applied from this write is in effect"),
)
_NEW_TURN_BUDGET_ANSWER_EDITS = (
    ("the store says nothing and your reply is finished", "the store says nothing and the write is finished"),
    ("Otherwise it answers inside <information>", "Otherwise it answers in a new message, inside <information>"),
    ("You may then reason inside", "You may then reply to that message: reason inside"),
)
# The refusal examples show the transaction, the store's answer and the follow-up where the
# environment puts them: inline, the answer inside the one output; new_turn, the answer as its
# own message and the follow-up as the output of the next reply.
_NEW_TURN_EXAMPLE_EDITS = (
    ("Output (the store's answer is shown where the store inserts it):\n", "Output:\n"),
    ("}]}\n<information>\n", "}]}\nThe store's answer, a new message:\n<information>\n"),
    ("</information>\n\n", "</information>\nOutput (the reply to the store's message):\n"),
)


def _feedback_answer_count() -> str:
    unit = "write" if WRITER_FEEDBACK_TURN == "new_turn" else "reply"
    return (
        f"The store answers once per {unit}."
        if WRITER_FEEDBACK_RETRIES == 1
        else f"The store answers at most {WRITER_FEEDBACK_RETRIES} times per {unit}."
    )


def _in_feedback_turn_form(text: str, edits, what: str) -> str:
    """``text`` as the configured feedback form renders it (unchanged for inline)."""
    if WRITER_FEEDBACK_TURN == "inline":
        return text
    if WRITER_FEEDBACK_TURN != "new_turn":
        raise ValueError(f"WRITER_FEEDBACK_TURN must be inline or new_turn, got {WRITER_FEEDBACK_TURN!r}")
    return _apply_edits(text, edits, f"new_turn {what}")


def writer_refusal_example() -> str:
    """Example 10 of the full-family prompts in the configured feedback form."""
    if WRITER_REFUSAL_EXAMPLE not in ("fold", "readd"):
        raise ValueError(f"WRITER_REFUSAL_EXAMPLE must be fold or readd, got {WRITER_REFUSAL_EXAMPLE!r}")
    example = WRITER_FULL_V2_REFUSAL_EXAMPLE_READD if WRITER_REFUSAL_EXAMPLE == "readd" else WRITER_FULL_V2_REFUSAL_EXAMPLE
    return _in_feedback_turn_form(example, _NEW_TURN_EXAMPLE_EDITS, "example 10")


def writer_feedback_contract_text() -> str:
    """Describe the real store interaction in every writer prompt style."""
    if not WRITER_FEEDBACK_RETRIES:
        return ""
    answer_limit = _feedback_answer_count()
    # 2026-10-15 (full_v2): the ``full`` sentence on refused operations ("stays unapplied unless
    # the follow-up contains it again") was the only guidance on a refusal, and live follow-ups
    # re-sent: m2 s20-22, 3,490 of 3,616 follow-up items identical re-sends, 0 deletes. full_v2
    # replaces it with what a budget refusal means and what makes room, and states that only the
    # store writes <information> (2-4% of answered replies held a self-written one, which makes
    # the follow-up unreadable). Every other word is the ``full`` text. The sentence on how much
    # room is needed was added after a follow-up probe (160 real refused ms22 replies x 2 samples,
    # untrained 8B): without it, 36 of 320 follow-ups deleted >= 10 entries (mostly countdown loops
    # m185, m184, ...; full: 14), with it 25.
    refused = (
        "  applied a second time. An operation that was not applied stays unapplied unless the follow-up\n"
        "  contains it again. "
    )
    if WRITER_PROMPT_STYLE in FULL_V2_STYLES:
        refused = (
            "  applied a second time. The follow-up needs only the operations that are not applied yet. An\n"
            "  operation refused for the budget did not fit: the memory would have gone over its budget, and\n"
            "  every later ADD or lengthening UPDATE of the same transaction was refused with it. It fits only\n"
            "  once room is made earlier in the same follow-up: DELETE an entry that is no longer worth its\n"
            "  tokens, fold the refused fact into the entry it belongs to with an UPDATE, or shorten an entry or\n"
            "  the refused text. The room needed is the refused operations' `tokens_needed` minus the\n"
            "  `tokens_free`; an entry deleted beyond that frees room nothing uses, and its content is gone.\n"
            "  The same operation sent again unchanged, without making room, is refused again.\n"
            + (
                "  A refused operation is not in the memory: only a follow-up that sends it again, after the\n"
                "  operations that make room, stores it.\n"
                if WRITER_REFUSAL_EXAMPLE == "readd" else ""
            ) +
            "  An operation not applied for another reason stays unapplied unless the follow-up contains it\n"
            "  again, corrected. Only the store writes <information> blocks; never write one yourself: it would\n"
            "  become part of your transaction and make it unreadable. "
        )
    return _in_feedback_turn_form(
        "\n- STORE FEEDBACK: the memory store applies your transaction operation by operation. When every\n"
        "  operation was applied it says nothing and your reply is finished. When something was not applied\n"
        "  (an invalid item, a cited span that is not a turn of the session, an UPDATE or DELETE of an id that\n"
        "  is not in the memory, an entry too long for the search index, an operation that did not fit the\n"
        "  budget, or a transaction that is not one valid JSON object), the store answers inside\n"
        "  <information>...</information> with a JSON object: `result`; `not_applied`, one item per operation\n"
        "  that was not applied, with its number in your transaction (counted from 1), its `reason` and, when\n"
        "  it did not fit the budget, its `tokens_needed` and the `tokens_free`; `memory_tokens`, the memory\n"
        "  after the applied operations; `budget_tokens`; `tokens_free`, the room left for an ADD or a\n"
        "  lengthening UPDATE; and, when something did not fit, `mechanics`: how memory tokens are counted (a\n"
        "  DELETE frees its entry's tokens; an UPDATE replaces its entry's text and the old text no longer\n"
        "  counts). The applied operations are in the memory from then on. You then\n"
        "  continue your reply: you may reason inside <think>...</think>, then output one follow-up\n"
        "  transaction under this same contract. The store applies it on top of the memory, in order; an\n"
        "  operation identical to one it already applied from this reply is in effect already and is not\n"
        + refused
        + f"Its UPDATE and DELETE ids are ids of the displayed memory. {answer_limit}",
        _NEW_TURN_CONTRACT_EDITS, "store feedback contract",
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
        "  does not apply an invalid item and applies its valid sibling items. ADD items contain exactly\n"
        "  `op,text,source_span_ids`; UPDATE items contain exactly `op,id,text,source_span_ids`;\n"
        "  DELETE items contain exactly `op,id`. Use `[]` for `operations` when there is nothing to record.\n"
        f"  The whole reply, reasoning included, must fit in {WRITER_REPLY_TOKEN_LIMIT} tokens; a transaction cut off by that\n"
        "  limit cannot be read and applies nothing, so do not add entries one caption at a time. Inside\n"
        "  strings use only standard JSON escapes.\n"
        "  Follow the realistic fictional examples in this system prompt."
        + writer_feedback_contract_text()
        + (
            "\n- ENTRY SIZE: one entry's text must stay under "
            f"{WRITER_ENTRY_TOKEN_LIMIT} retrieval-encoder tokens (roughly "
            f"{int(WRITER_ENTRY_TOKEN_LIMIT * 0.7)} words); an ADD or UPDATE that would exceed it is "
            "not applied."
            if WRITER_ENTRY_TOKEN_LIMIT else ""
        )
    )


def writer_update_guidance_text() -> str:
    """Render the UPDATE bullets.

    2026-10-01 (canon_v30): UPDATE = (a) a changed state value or correction, or (b) more detail
    about the SAME fact/event; a different event is an ADD. The measured harm of earlier
    "enrich" updates was dates, not enrichment: on validation banks 53% of updates whose old
    text held a relative time copied it into the new text, which is recorded at the new
    session's time (e.g. "attended an adoption meeting last Friday" carried into a version
    recorded 22 October -> arms answered "the Friday before 22 October" for a July event).
    The writer was never told the new version is re-dated; it now is (DATES IN AN UPDATE,
    Example 9: an old relative time is never copied into the new text; the date it resolved to is).
    update_kind stays deleted. 2026-10-13: UPDATE overwrites the entry's text (no history is
    kept), so the guidance states that the old text is gone and that the new text must carry
    any date from it that still matters.
    """
    return (
        "- UPDATE rewrites ONE existing entry when the new session (a) changes the value of its state key\n"
        "  (see STATE/IDENTITY KEY): the same person's same attribute or status now has a new value, or the\n"
        "  speaker corrects it; or (b) adds detail about the SAME fact or event the entry already states. The\n"
        "  new text replaces the old text, which is then no longer in the memory, so the new text states the\n"
        "  complete fact. An `update` operation has exactly\n"
        "  `op,id,text,source_span_ids`. Target the id that holds this fact -- never a different person's,\n"
        "  event's, or key's entry. A DIFFERENT event, activity, item, trip, photo, or project on a known topic\n"
        "  is a NEW fact: ADD it, even when an entry about the same hobby or theme exists (Wren's first\n"
        "  glassblowing class is an ADD next to her entry about bookbinding; Wren's sailboat going from 'being\n"
        "  repaired' to 'back on the water' is an UPDATE).\n"
        "- DATES IN AN UPDATE: the new text is recorded at the NEW session's time, so every relative time\n"
        "  in it ('yesterday', 'last week', 'next month') means relative to the new session. Use only\n"
        "  time words said in the new session. Never copy a relative time from the old text into the new\n"
        "  text: the old text is gone once the UPDATE applies, so when it held a date or period that still\n"
        "  matters, the new text carries that date or period itself (see Example 9).\n"
        "- When two retrieved entries are partial versions of the same fact, UPDATE the survivor with the\n"
        "  complete fact and DELETE the redundant entry. Both operations must independently target ids from\n"
        "  the displayed pre-write bank."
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
# 2026-10-29 (ledger 303): the MEMORY FORMAT rule also says the memory adds [recorded: ...] itself; the writer had copied
# the tag into entry texts (m4PR s15 val bank 31/471 entries, m4LR s25 16/435; 0 at s0), giving an entry two dates.
WRITER_STATIC_RULES = """Below is a RETRIEVED WORKING SET from a larger long-term memory bank, followed by NEW session(s) you have just observed. Exhaustively extract durable facts from the new sessions, compare each fact with relevant retrieved entries, and emit safe memory operations. Later, questions about BOTH old and new sessions must be answered from the bank through retrieval.

Rules:
- MEMORY FORMAT: each retrieved entry is shown as `- [id] CURRENT: <fact> [recorded: <when it was
  said>]`. [recorded: ...] is when that text was said, not automatically when the event happened.
  The memory adds [recorded: ...] to every entry itself; it is not part of the fact, so never write it
  into a text.
- WHAT EACH OPERATION DOES TO THE BANK (the environment applies your operations exactly as written):
  ADD creates a new entry; the environment assigns its id and records it at this session's time.
  UPDATE replaces the entry's text: the entry keeps its id, your text is recorded at this session's
  time, and the old text is removed from the memory -- it is no longer shown to you or to the solver
  and no longer counts toward the memory budget. DELETE removes the entry and frees the tokens its
  text used.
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
  the fact, UPDATE when one covers the same person and the exact same state/event, and DELETE when
  an entry should no longer take up room in the memory (see the budget below). Do not ADD a fact a
  retrieved entry already states.
- STATE/IDENTITY KEY: before UPDATE, name exactly what the entry holds: the state key whose value
  changes (for example `Soren.pet_count`, `Wren.sailboat_restoration_status`, or
  `Odile.shelter_volunteering_status`) or the one fact or event being detailed (for example
  `Lena.move_to_Porto`). Sharing a broad theme,
  person, charity, job, hobby, or photo is not the same key. Concurrent roles and activities coexist:
  joining a fire brigade does not replace a job; a new community project does not replace an older
  project; a new photo/event does not refine an older photo/event. ADD those distinct facts.
- WRITE THE CONTENT, NOT THE CONVERSATION: an entry states what is true in the person's life, in the
  speaker's own specific words. Never write that a turn happened: not "Odile mentioned knitting",
  "Tomas described the banners", "Odile asked about the fair", or "Tomas thanked Odile". Write
  "Odile knits and bakes to stay busy while her wrist heals" and "the banners at the harbor fair
  Tomas attended said 'Light the Way Home'". Keep the exact names, titles, quoted words,
  numbers, and phrases a later question would ask for; do not replace them with a summary such as
  "energetic atmosphere" or "prideful posters". A reply turn is a fact about its speaker too: an
  opinion, a preference, advice given, how often something happens, or a reaction to a specific
  thing ("Odile thinks the harbor fair needs more music"; "Tomas checks his blood pressure every
  month"; "Odile advised Tomas to rest his knee for a week"). Store those; only pure greetings,
  thanks and agreement with no content add nothing. (2026-10-06: reply turns held the answer to
  10-18% of validation questions and were almost never stored.)
- SELF-CONTAINED: explicitly name the person the fact is ABOUT and avoid unresolved pronouns
  such as he, she, they, it, this, or that. Ignore a turn only when it contains no durable
  information after resolving it against adjacent turns. Short wording, a question mark,
  acknowledgement, encouragement, emotion, advice, or abstract language does NOT by itself make a
  turn disposable: preserve any durable event, relationship, preference, reason, belief, support,
  intention, or state that it introduces, presupposes, confirms, or clarifies. A feeling, reaction,
  realization, or piece of advice about a specific event is answer-bearing too: keep it with its
  event and the speaker's words ("Ilse carved the heron sculpture with a sense of calm and pride";
  "after the relay swim Tomas realized pacing matters more than speed"). A question may carry
  a durable premise even when its surface form asks rather than states.
- PHOTO CAPTIONS NEVER REPLACE THE SPEAKER'S WORDS: a `[shared photo: ...]` caption is only a
  description of pixels. The fact of a photo turn is what the speaker SAID in it (what the thing is,
  where or when it came from, why it matters, what they did or felt); store that, and mention the
  photo inside that fact if useful ("Odile's dog Pim hid a bone in her slipper; she shared a photo of
  Pim"). Never write an entry whose whole content is "X shared a photo of ..." when the turn also
  says something: such entries answered no question and crowded out the spoken facts (21-36% of
  entries in 2026-10-06 validation banks).
- PHOTO CAPTIONS ARE NOT IDENTITY EVIDENCE: a `[shared photo: ...]` caption describes only the
  visible image content (an automated description of pixels, nothing more). It does NOT establish
  that the speaker performed the pictured activity, is the person shown, owns/took the photo, or was
  even present. Extract only what the caption visibly describes (for example, "a photo depicting a
  person doing a squat on gym equipment was shared"); never rewrite it as a fact about the speaker
  ("Marek did a squat at the gym") unless the surrounding dialogue text itself states that.
- RESOLVE SHORT FOLLOW-UPS: audit adjacent turns together. Replies such as "They were thrilled and a
  bit nervous", "last week", "the Scottish Highlands", or "charades and a scavenger hunt" are often the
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
- TIME IS ANSWER-BEARING: when a fact has a time, keep the speaker's exact time wording AND add the
  calendar date or period it refers to, worked out from this session's date and weekday, in
  parentheses: "Odile ran the charity race last Saturday (3 June 2023)"; "Tomas moved to Porto two
  months ago (around March 2023)"; "next month (July 2023)". Questions are asked long after the
  session, when "last Saturday" alone can no longer be resolved. Never attach a date to a fact that
  has no time wording. In an UPDATE, keep only time words said in the new session (see DATES IN AN
  UPDATE).
- Separate a past event, a current state, and a future intention into different entries.
- ADD a genuinely new durable fact. An `add` operation has exactly `op,text,source_span_ids`;
  it never has `id`. Never ADD a restatement or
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
- The memory is bounded: it holds at most {budget} tokens of current text, and when it is full
  nothing new fits until room is made. A DELETE, or an UPDATE that shortens its entry, makes room.
  You decide what to keep, merge, shorten or drop; later questions are answered only from what the
  memory then holds. DELETE an exact duplicate or clear paraphrase whenever both are visible in the
  retrieved working set, even when the NEW SESSION does not mention that duplicated fact; keep one
  complete survivor and delete the redundant id. A state change, contradiction or correction is an
  UPDATE of the entry that holds the fact, not a new ADD. A `delete` operation has exactly `op,id`.
- Keep the final memory state under {budget} model tokens. The budget counts only the current text
  of every entry -- never ids or recording dates, and never text an UPDATE replaced or a DELETE
  removed. Operations are applied
  one by one in the order you write them. A `delete`, and an `update` that does not make its entry
  longer, is always applied. An `add`, or an `update` that makes its entry longer, is applied when the
  memory stays within the budget after it; the first one that does not fit is not applied, and neither
  is any later `add` or lengthening `update`. The
  outer JSON object must be complete and parseable or no operation can be read. Once it parses, each
  operation is checked independently: an invalid operation (wrong fields, an id that is not displayed,
  a span_id that is not in the NEW SESSION) is dropped and makes the response count as partly invalid,
  while its valid siblings are still applied. Every operation must target only the displayed pre-write
  bank and must not depend on another operation in the same response.
- NO REPEATED OPERATIONS: once an operation is drafted, do not revisit it later in the list; merge any
  missing same-fact detail into that one item instead of drafting a second operation for the same id.
  Operations on the same id are all applied, in order: a second UPDATE replaces the text the first one
  wrote, and an UPDATE followed by a DELETE removes the entry.
- Before output, perform a turn-by-turn coverage check over NEW SESSION(S): (1) every durable
  event/state/detail has an operation, (2) its exact names, numbers, relations, reasons, and
  time expressions survive, (3) every entry has an explicit subject, (4) every UPDATE targets the
  same state/event, and (5) no id was invented.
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
  memory-token budget determines how much valid growth can apply.
- Every ADD/UPDATE must cite all NEW SESSION span_id values that directly support its atomic
  fact. Never invent a span_id and never cite a retrieved-memory span as new evidence.
"""

# 2026-10-29 (ledger 306): the status line says which entries are shown (the fallback now also shows the most recent
# others that fit, see MemSPRayTrainer._writer_messages).
WRITER_TASK_TEMPLATE = """CURRENT BANK STATUS: {bank_tokens} of {budget} tokens already used ({pct_full}% full); room for this write: {room} tokens ({bank_entries} entries total
in the bank -- {shown_entries} of them are shown below as your retrieved working set: all of them when they fit,
otherwise the ones most relevant to the new session(s) and then the most recent others that fit).

RETRIEVED EXISTING MEMORY WORKING SET:
{memory}

NEW SESSION(S):
{sessions}
"""

# Backward-compatible reconstruction of the pre-2026-09-16 combined template
# for tests and external callers. All in-repository writer call sites use the
# system/data split above.
WRITER_OPS_TEMPLATE = WRITER_STATIC_RULES + "\n\n" + WRITER_TASK_TEMPLATE


# 2026-10-05: protocol-only writer prompt (memsp.writer_prompt_style=protocol,
# set by the trainer). It states the situation, the memory format, what each
# operation does, the budget and the output contract, with the four mechanics
# examples (ADD, UPDATE, DELETE, several operations). No content rules (what to
# extract, atomicity, photo captions, time wording, induction, coverage
# checks); the downstream answer reward teaches those.
WRITER_PROMPT_STYLE = "full"

WRITER_PROTOCOL_SYSTEM = (
    "You maintain the long-term memory of a conversation. After each new session you "
    "write one JSON transaction of memory operations; there is no search tool in this role."
)

WRITER_PROTOCOL_RULES = """Below is the memory of the conversation so far (every entry, or, when it is too large to show, the entries most related to the new session), followed by the new session. Later, questions about the whole conversation are answered by someone who can only search this memory.

- MEMORY FORMAT: each entry is shown as `- [id] CURRENT: <fact> [recorded: <when it was said>]`. [recorded: ...] is when that text was said, not automatically when the event happened. The memory adds [recorded: ...] to every entry itself; it is not part of the fact, so never write it into a text.
- OPERATIONS, applied in order exactly as written:
  {{"op":"add","text":"...","source_span_ids":["..."]}} creates a new entry recorded at this session's time; the environment assigns its id.
  {{"op":"update","id":"...","text":"...","source_span_ids":["..."]}} replaces the entry's text: the entry keeps its id, the new text is recorded at this session's time, and the old text is removed from the memory and no longer counts toward the budget. A relative time in the new text is relative to this session; a date the old text held is kept only if the new text carries it.
  {{"op":"delete","id":"..."}} removes the entry and frees the tokens its text used.
  source_span_ids are the span_ids of the new session (for example s3:4) that the text comes from. update and delete take the id of an existing entry.
- BUDGET: the memory holds at most {budget} tokens of text (the current text of every entry; ids and dates are not counted). When it is full nothing new fits until room is made; a delete or a shortening update makes room. What to keep, merge, shorten or drop is your decision. Operations are applied in the order written: a delete, or an update that does not lengthen its entry, always applies; an add or lengthening update applies when the memory stays within the budget after it, and once one does not fit, it and every later add or lengthening update are not applied.{entry_limit}
- OUTPUT: after any reasoning, exactly one JSON object {{"operations":[...]}} with nothing before or after it (an empty list when there is nothing to write). An operation with wrong fields, an unknown id or an unknown span_id is dropped and the others are applied; output that is not one complete JSON object applies nothing."""

WRITER_PROTOCOL_EXAMPLES = r"""FICTIONAL WRITER EXAMPLES
These examples demonstrate the transaction format only. Their people, facts, ids, and spans do not belong to the live task.

EXAMPLE 1 — ADD
Input:
MEMORY (0 entries, 0 of 500 tokens used, 0% full; room for this write: 500 tokens):
(empty)
NEW SESSION:
[Session s900 — 10:00 am on 10 May, 2021]
[span_id=s900:1] Ava: I started a pottery class last Sunday.
Output:
{"operations":[{"op":"add","text":"Ava started a pottery class last Sunday","source_span_ids":["s900:1"]}]}
After this transaction the bank holds a new entry with an id the environment assigns:
- [m1] CURRENT: Ava started a pottery class last Sunday [recorded: 10:00 am on 10 May, 2021]

EXAMPLE 2 — UPDATE
Input:
MEMORY (1 entry, 4 of 500 tokens used, 1% full; room for this write: 496 tokens):
- [m7] CURRENT: Omar has 2 dogs [recorded: 5:30 pm on 3 April, 2023]
NEW SESSION:
[Session s901 — 6:00 pm on 2 June, 2023]
[span_id=s901:1] Omar: I have 3 dogs now.
Output:
{"operations":[{"op":"update","id":"m7","text":"Omar has 3 dogs","source_span_ids":["s901:1"]}]}
The new text replaces the old one: "Omar has 2 dogs" is no longer in the memory. After this transaction m7 reads:
- [m7] CURRENT: Omar has 3 dogs [recorded: 6:00 pm on 2 June, 2023]

EXAMPLE 3 — DELETE
Input:
MEMORY (2 entries, 18 of 500 tokens used, 4% full; room for this write: 482 tokens):
- [m11] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 8:15 am on 2 May, 2023]
- [m14] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 7:40 pm on 19 June, 2023]
NEW SESSION:
[Session s902 — 9:00 am on 4 July, 2023]
[span_id=s902:1] Lina: Good morning!
Output:
{"operations":[{"op":"delete","id":"m14"}]}
After this transaction only m11 remains; m14 is gone and the tokens its text used are free again:
- [m11] CURRENT: Lina's favorite walking route is Cedar Loop [recorded: 8:15 am on 2 May, 2023]

EXAMPLE 4 — MULTIPLE INDEPENDENT OPERATIONS
Input:
MEMORY (3 entries, 26 of 500 tokens used, 5% full; room for this write: 474 tokens):
- [m20] CURRENT: Noor has 2 cats [recorded: 6:00 pm on 11 March, 2023]
- [m21] CURRENT: Noor's favorite trail is Pine Ridge [recorded: 6:00 pm on 11 March, 2023]
- [m25] CURRENT: Noor's favorite trail is Pine Ridge [recorded: 1:20 pm on 30 May, 2023]
NEW SESSION:
[Session s903 — 7:30 pm on 9 August, 2023]
[span_id=s903:1] Noor: I have 3 cats now.
[span_id=s903:2] Noor: I started volunteering at the food bank last month.
Output:
{"operations":[{"op":"update","id":"m20","text":"Noor has 3 cats","source_span_ids":["s903:1"]},{"op":"delete","id":"m25"},{"op":"add","text":"Noor started volunteering at the food bank last month","source_span_ids":["s903:2"]}]}
"""


WRITER_PROTOCOL_TASK_TEMPLATE = """MEMORY ({bank_entries} {entry_word}, {bank_tokens} of {budget} tokens used, {pct_full}% full; room for this write: {room} tokens{shown_note}):
{memory}

NEW SESSION:
{sessions}
"""


# 2026-10-15: budget writer prompt (memsp.writer_prompt_style=budget; the default stays
# ``full`` until the step-0 bench decides). Why: the ``full`` rulebook predates tight budgets
# and prescribes the behaviour measured in ms22 (ledger 109/111/112): "Exhaustively extract",
# "LOSSLESS ATOMICITY ... Never bundle", "Do NOT write one summary", "The `operations` list is
# intended to hold many items", a turn-by-turn coverage check, "split any entry containing
# independent facts", "a DIFFERENT event ... is a NEW fact: ADD it", "cite all ... span_id
# values", "the hard budget determines how much valid growth can apply"; its nine examples
# are 0-12% full, write >= one entry per content turn (one turn -> 3 ADDs) and DELETE only
# verbatim duplicates. Live writers became add-only (m2 val 13.9 ADD / 0.14 UPDATE / 0 DELETE
# per session, 16 entries for one jazz chat), and 0 of 285 budget-refused follow-ups deleted.
# This style describes the environment instead: who reads the memory and how (search over
# the entries only), what each operation does to the budget, that one entry may hold one
# event or topic with all its details, citations = the turns the text states, what a refusal
# means and what can make room. It keeps the content guidance that is still right (content
# not conversation, named subjects, qualifiers, photo captions, time words + resolved date,
# UPDATE dates) and the full output/store contract; no token or count is imposed on the
# output. Unlike ``protocol`` (10-06: copied turns verbatim, overran the budget), it states
# the whole task. The examples are fictional (invented names, checked absent from LoCoMo and
# hist25) in the live shapes: the task message exactly as writer_task_prompt renders it, the
# store's answer exactly as writer_env renders it, real token counts (Qwen3 tokenizer,
# charged_text). Example 3's follow-up (DELETE a paraphrase + fold the refused content into
# the entry it belongs to) copies the shape of real live follow-ups (ms22 m1 s4 hist-32 s17,
# m1 s14 hist-46 s4); 0 of 341 live follow-ups reasoned before writing, so its follow-up
# shows a short <think> with real reasoning.
# v2 (same day, after the v1 step-0 bench at budget 0.25: F1 .319 vs .389 for ``full``,
# temporal .297 vs .454, 37 vs 22 "no evidence" answers; staged_repo_20261015_writerbench_revised
# keeps v1): v1 halved the entries (3.5 ADD/session, 35 words each) by bundling a person's
# unrelated facts into one entry, anchored entries on photos, replaced time words with wrong
# dates ("last week (9 June 2023)" said on 9 June) and folded later events into earlier
# entries, which re-dates them. v2 states the environment facts behind those failures: a
# search scores each entry as a whole (mixed entries match each topic worse), an entry has one
# recorded time and an UPDATE moves all of it, what a write does not store is gone; a
# different event is a different entry; time words stay and the date is added next to them.
WRITER_BUDGET_SYSTEM = (
    "You are the writer: you keep the long-term memory of an ongoing conversation between two "
    "people. After each new session you write one JSON transaction of memory operations; there "
    "is no search tool in this role."
)

WRITER_BUDGET_RULES = """Below is the memory of the conversation so far (every entry, or, when it is too large to show, the entries most related to the new session), followed by the new session.

WHO READS THE MEMORY: later, someone who never sees the conversation answers questions about any part of it using only this memory: what each person did, has, likes, thinks, feels or plans, with the names, places, titles, numbers, lists, reasons and dates involved. They search the memory: a search compares the query with each entry as a whole and returns a limited number of the most similar entries, with their recorded dates. An entry about one thing is found by a question about that thing; an entry that mixes several things is a weaker match for each of them. A question can be answered only when an entry states the answer clearly, under the person's name. What this write does not store is gone for that reader: the session is not shown again.

THE MEMORY AND ITS BUDGET
- Each entry is shown as `- [id] CURRENT: <text> [recorded: <time of the session that last wrote this entry>]`. [recorded: ...] is when the text was written, not automatically when the event happened. An entry has one recorded time: an UPDATE moves the whole entry to this session's time.
- The memory holds at most {budget} tokens: the current text of every entry counts (a token is about three quarters of a word); ids and dates do not. The budget grows with every session in proportion to the session's length. The line above the memory shows the tokens used and the room this write has.
- ADD creates an entry; its text costs its tokens. UPDATE replaces an entry's text: the entry keeps its id, the new text is recorded at this session, the old text is gone, and the memory changes by the difference in length (a shorter text frees tokens). DELETE removes an entry and frees all its tokens; its content is gone unless another entry states it.
- When the memory is full, nothing more fits until room is made. What to keep, merge, shorten or drop is your decision; later questions are answered only from what the memory then holds.

WHAT AN ENTRY HOLDS
- An entry holds one thing: one fact, or one event, plan or topic with all its details (who, what, where, when, why, how it went, what each person said about it). A different event, even of the same person or hobby, is a different entry with its own time. Entries that state the same thing in other words each cost tokens and each take a place in the search results, and add nothing.
- UPDATE an entry when the new session changes or adds to the very thing it holds: a new value (3 cats instead of 2), the outcome of a plan it records, more details of the same event. The whole entry is then recorded at this session, so a time from the old text survives only as a written date.
- Every turn that tells something about a person (what they did, have, like, plan, think or feel, with names, numbers and times) is content a question can ask about. Keep every such detail, in the speaker's specific words: names of people, pets, places, books, songs, groups and events; numbers; every item of a list; reasons; opinions and advice about specific things. A general summary ("they talked about music", "the atmosphere was great") answers no question.
- Write the content, not the conversation: "Odile thinks the harbor fair needs more music", not "Odile and Tomas discussed the fair". That someone asked, greeted, thanked, agreed, encouraged or shared a photo is not content; what a reply says can be (an opinion, advice, how often something happens, a reaction to something specific).
- Name the person each entry is about; no unresolved he, she, they or it. A short reply ("yes", "last week", "my sister") gets its meaning from the turn before it: write the complete fact.
- State only what the turns say, with no mood or meaning they do not state. Keep the words that change the meaning (most, some, about, maybe, plans to, used to, not): a plan or a wish is not a done event. A `[shared photo: ...]` caption is an automatic description of the picture; it does not show that the speaker is the person pictured or did what is pictured. What the speaker says is the content; a visible detail of the photo belongs inside the entry about the thing it shows.
- TIME: when a fact has a time, keep the speaker's time words exactly and add, in parentheses, the calendar date or period they refer to, worked out from the session's date and weekday: "Odile ran the charity race last Saturday (3 June 2023)"; "Tomas moved to Porto two months ago (around March 2023)"; "last week" said on 14 March 2024 is "(the week before 14 March 2024)", not 14 March 2024. The date goes next to the time words, never instead of them; when the exact day is unclear, give the period. The questions come long after the session, when "last Saturday" alone can no longer be resolved. Do not attach a date to a fact that has no time words. An UPDATE's text is recorded at the new session, so a relative time copied from the old text would change its meaning: write the date it resolved to instead.
- CITATIONS: `source_span_ids` lists the turns of the new session (span ids such as s3:4) whose content the text states: every turn the text was written from, and no other turn. An UPDATE cites the turns of the new session that its new text adds, at least one. Memory ids are never citations.

OPERATIONS AND OUTPUT
- {{"op":"add","text":"...","source_span_ids":["..."]}}  {{"op":"update","id":"m12","text":"...","source_span_ids":["..."]}}  {{"op":"delete","id":"m12"}}. update and delete take the id of an entry shown in the memory.
- Operations are applied one by one, in the order written. A delete, and an update that does not lengthen its entry, always applies. An add, or an update that lengthens its entry, applies when the memory stays within the budget after it; the first one that does not fit is not applied, and neither is any later add or lengthening update of the same transaction. A delete or shortening update that makes room therefore comes before the operations that need the room.
- After your reasoning, output exactly one JSON object {{"operations":[...]}} with nothing before or after it, in standard JSON (double quotes around keys and strings; inside a text, quote words with single quotes or escape double quotes as \\"); an empty list when nothing needs to change. An item with wrong fields, an id that is not in the memory, or a span id that is not a turn of the new session is not applied; the other items are. Output that is not one complete JSON object applies nothing. The whole reply, reasoning included, must fit in {reply_limit} tokens.{entry_limit}{store_answer}"""

WRITER_BUDGET_EXAMPLES = r"""FICTIONAL WRITER EXAMPLES
These examples show the operations and what they do to the memory. Their people, facts, ids and spans do not belong to the live task. Each Output is what follows the reasoning.

EXAMPLE 1 — ONE EVENT IN ONE ENTRY
Input:
MEMORY (0 entries, 0 of 400 tokens used, 0% full; room for this write: 400 tokens):
(empty)

NEW SESSION:
[Session s900 — Friday, 4:00 pm on 3 March, 2023]
[span_id=s900:1] Rhea: Guess what, I went to the harbor lantern festival yesterday!
[span_id=s900:2] Ivo: No way! How was it?
[span_id=s900:3] Rhea: Magical. Every banner said "Light the Way Home", and I released a paper lantern with my sister Mira. [shared photo: a photo of paper lanterns floating over a harbor at night]
[span_id=s900:4] Ivo: That sounds lovely.
[span_id=s900:5] Rhea: We stayed for the fireworks until midnight. Mira cried, she loved it so much.
[span_id=s900:6] Ivo: Ha! Me, I finally started a bookbinding course, Tuesday evenings.
[span_id=s900:7] Rhea: Nice! What are you making?
[span_id=s900:8] Ivo: My first project is a leather-bound recipe journal for my mom's 60th birthday next month.
[span_id=s900:9] Rhea: She'll love it. Talk soon!
Output:
{"operations":[{"op":"add","text":"Rhea went to the harbor lantern festival yesterday (2 March 2023) with her sister Mira: every banner said 'Light the Way Home', she released a paper lantern with Mira (her photo shows paper lanterns floating over the harbor at night), and they stayed for the fireworks until midnight; Mira cried because she loved it so much","source_span_ids":["s900:1","s900:3","s900:5"]},{"op":"add","text":"Ivo started a bookbinding course on Tuesday evenings; his first project is a leather-bound recipe journal for his mom's 60th birthday next month (April 2023)","source_span_ids":["s900:6","s900:8"]}]}
The festival is one event, so one entry holds all of it (when, with whom, the banner words, what they did, how Mira felt) and cites the three turns it states; the photo's visible detail sits inside that entry, not in an entry of its own. Ivo's course is a different thing, so it is a second entry. The questions and replies such as "That sounds lovely" state nothing of their own and are not cited. The memory now holds 112 of 400 tokens.

EXAMPLE 2 — AN UPDATE FOR THE SAME THING, AN ADD FOR A NEW ONE
Input:
MEMORY (2 entries, 112 of 400 tokens used, 28% full; room for this write: 288 tokens):
- [m3] CURRENT: Rhea went to the harbor lantern festival yesterday (2 March 2023) with her sister Mira: every banner said 'Light the Way Home', she released a paper lantern with Mira (her photo shows paper lanterns floating over the harbor at night), and they stayed for the fireworks until midnight; Mira cried because she loved it so much [recorded: 4:00 pm on 3 March, 2023]
- [m4] CURRENT: Ivo started a bookbinding course on Tuesday evenings; his first project is a leather-bound recipe journal for his mom's 60th birthday next month (April 2023) [recorded: 4:00 pm on 3 March, 2023]

NEW SESSION:
[Session s901 — Sunday, 11:00 am on 7 May, 2023]
[span_id=s901:1] Ivo: My mom loved the recipe journal! She already copied her grandmother's soup recipe into it.
[span_id=s901:2] Rhea: Aww. Are you still doing the course?
[span_id=s901:3] Ivo: I finished it last Thursday and got my certificate. Next I want to bind a photo album for my brother's wedding.
[span_id=s901:4] Rhea: You're on a roll!
Output:
{"operations":[{"op":"update","id":"m4","text":"Ivo took a bookbinding course on Tuesday evenings and finished it last Thursday (4 May 2023) with a certificate; his first project, a leather-bound recipe journal for his mom's 60th birthday in April 2023, was a hit: she already copied her grandmother's soup recipe into it","source_span_ids":["s901:1","s901:3"]},{"op":"add","text":"Ivo wants to bind a photo album for his brother's wedding as his next bookbinding project","source_span_ids":["s901:3"]}]}
The finished course and the journal's reception continue what m4 holds, so m4 is rewritten with its old details and the new ones; this costs only the added words. The old text is gone after the UPDATE and the whole entry is now recorded on 7 May, so "next month" is not copied (it would now mean June); the date it resolved to, April 2023, is written instead. The photo album is a new plan, so it is a new entry rather than a clause appended to m4.

EXAMPLE 3 — A REFUSED OPERATION, AND A FOLLOW-UP THAT MAKES ROOM
Input:
MEMORY (5 entries, 82 of 130 tokens used, 63% full; room for this write: 48 tokens):
- [m2] CURRENT: Noor has 2 cats, Quill and Sorrel [recorded: 6:00 pm on 14 July, 2023]
- [m5] CURRENT: Noor works night shifts as a pharmacist and is saving for a trip to Japan next spring (spring 2024) [recorded: 6:00 pm on 14 July, 2023]
- [m6] CURRENT: Noor enjoys going hiking on Sunday mornings and goes almost every week [recorded: 6:00 pm on 14 July, 2023]
- [m7] CURRENT: Noor's favorite trail is Larkspur Trail; she hikes it every Sunday morning [recorded: 6:00 pm on 14 July, 2023]
- [m9] CURRENT: Noor thinks hiking alone helps her clear her head after night shifts [recorded: 6:00 pm on 14 July, 2023]

NEW SESSION:
[Session s903 — Friday, 7:30 pm on 11 August, 2023]
[span_id=s903:1] Noor: Big news: last Saturday I adopted a third cat, a grey kitten named Fig!
[span_id=s903:2] Dana: Congrats! How are Quill and Sorrel taking it?
[span_id=s903:3] Noor: Sorrel hisses at her, but Quill already sleeps next to her.
[span_id=s903:4] Noor: And I signed up for the Larkspur 10K next month, my first race ever.
[span_id=s903:5] Dana: You'll crush it.
Output (the store's answer is shown where the store inserts it):
{"operations":[{"op":"update","id":"m2","text":"Noor has 3 cats: Quill, Sorrel and Fig, a grey kitten she adopted last Saturday (5 August 2023); Sorrel hisses at Fig, Quill already sleeps next to her","source_span_ids":["s903:1","s903:3"]},{"op":"add","text":"Noor signed up for the Larkspur 10K next month (September 2023), her first race ever","source_span_ids":["s903:4"]}]}
<information>
{"result": "applied 1 of 2 operations", "not_applied": [{"operation": 2, "op": "add", "reason": "it does not fit the memory budget (needs 28 tokens; 15 free)", "tokens_needed": 28, "tokens_free": 15}], "memory_tokens": 115, "budget_tokens": 130, "tokens_free": 15, "mechanics": "memory tokens count only the current text of each entry (ids and dates are not counted); a delete frees its entry's tokens; an update replaces its entry's text with the new text, and the old text no longer counts"}</information>

<think>
The race entry needs 28 tokens and 15 are free. m6 only says that Noor hikes on Sunday mornings, which m7 already says, so deleting it frees its 13 tokens and loses nothing. The race is on Larkspur Trail, the trail m7 is about, so I put it into m7 with an UPDATE instead of a new entry: that adds 27 tokens, which fits once m6 is gone (15 + 13 = 28 free). The cats update is already applied, so I do not send it again.
</think>

{"operations":[{"op":"delete","id":"m6"},{"op":"update","id":"m7","text":"Noor's favorite trail is Larkspur Trail; she hikes it every Sunday morning and signed up for the Larkspur 10K next month (September 2023), her first race ever","source_span_ids":["s903:4"]}]}
The delete comes first, so its tokens are free when the update is applied. Both are applied and the store says nothing more; the memory holds 129 of 130 tokens, with the race in m7 and m9 unchanged.

End of fictional examples. Use only the live task data in the user message below."""


def writer_budget_store_answer_text() -> str:
    """The budget style's description of the store's answer (empty when the store never answers)."""
    if not WRITER_FEEDBACK_RETRIES:
        return ""
    answers = _feedback_answer_count()
    return _in_feedback_turn_form(
        "\n- THE STORE'S ANSWER: when every operation was applied, the store says nothing and your reply is "
        "finished. Otherwise it answers inside <information>...</information>: how many operations it applied, "
        "each operation it did not apply (its number in your transaction, counted from 1) with the reason, and, "
        "for an operation that did not fit the budget, the tokens it needs and the tokens free. The applied "
        "operations are in the memory from then on. You may then reason inside <think>...</think> and write one "
        "follow-up transaction, applied on top of the memory as it now is. It needs only operations that are not "
        "applied yet; an operation identical to one already applied is not applied again. A refused operation "
        "fits only once room is made, earlier in the same follow-up: a DELETE of an entry whose content another "
        "entry states or that you decide to give up, an UPDATE that puts the new content into the entry it "
        "belongs to or rewrites an entry shorter, or a shorter text for the refused content. Sending a refused "
        "operation again unchanged, without making room, is refused again. "
        f"{answers} Only the store writes <information> blocks; one you write yourself becomes part of your "
        "transaction and makes it unreadable.",
        _NEW_TURN_BUDGET_ANSWER_EDITS, "budget store answer",
    )


def writer_room_for_write(budget, bank_tokens) -> Tuple[int, int]:
    """(room, percent full) for the writer's task header (2026-10-13).

    The budget handed to a write already includes the session being written
    (trainer ``_prefix_budget(t + 1)``), so ``budget - bank_tokens`` is exactly
    the number of tokens this transaction's ADDs and lengthening UPDATEs may
    add on top of the memory as shown. Never negative: an inherited memory
    over today's budget has no room until something is deleted or shortened.
    State, not instruction.
    """
    budget, bank_tokens = int(budget), int(bank_tokens)
    room = max(0, budget - bank_tokens)
    pct_full = int(round(100.0 * bank_tokens / budget)) if budget > 0 else 0
    return room, pct_full


def writer_task_prompt(*, budget, bank_tokens, bank_entries, shown_entries, memory, sessions) -> str:
    """The writer's data message in the configured style."""
    room, pct_full = writer_room_for_write(budget, bank_tokens)
    if WRITER_PROMPT_STYLE in ("protocol", "budget"):
        return WRITER_PROTOCOL_TASK_TEMPLATE.format(
            bank_entries=bank_entries,
            entry_word="entry" if bank_entries == 1 else "entries",
            bank_tokens=bank_tokens,
            budget=budget,
            pct_full=pct_full,
            room=room,
            shown_note=(
                "" if shown_entries >= bank_entries
                else f"; the {shown_entries} most related to the new session are shown"
            ),
            memory=memory,
            sessions=sessions,
        )
    return WRITER_TASK_TEMPLATE.format(
        budget=budget, bank_tokens=bank_tokens, bank_entries=bank_entries,
        shown_entries=shown_entries, memory=memory, sessions=sessions,
        pct_full=pct_full, room=room,
    )


def writer_system_prompt(budget) -> str:
    """The writer's system message (before the examples) in the configured style."""
    if WRITER_PROMPT_STYLE == "protocol":
        entry_limit = (
            f" One entry's text must stay under "
            f"{WRITER_ENTRY_TOKEN_LIMIT} retrieval-encoder tokens, or that operation is not applied."
            if WRITER_ENTRY_TOKEN_LIMIT else ""
        )
        return WRITER_PROTOCOL_SYSTEM + "\n\n" + WRITER_PROTOCOL_RULES.format(
            budget=budget, entry_limit=entry_limit,
        ) + writer_feedback_contract_text()
    if WRITER_PROMPT_STYLE == "budget":
        entry_limit = (
            f" One entry's text must stay under {WRITER_ENTRY_TOKEN_LIMIT} retrieval-encoder tokens "
            f"(roughly {int(WRITER_ENTRY_TOKEN_LIMIT * 0.7)} words), or that operation is not applied."
            if WRITER_ENTRY_TOKEN_LIMIT else ""
        )
        return WRITER_BUDGET_SYSTEM + "\n\n" + WRITER_BUDGET_RULES.format(
            budget=budget,
            reply_limit=WRITER_REPLY_TOKEN_LIMIT,
            entry_limit=entry_limit,
            store_answer=writer_budget_store_answer_text(),
        )
    rules = WRITER_STATIC_RULES
    if WRITER_PROMPT_STYLE in FULL_V3_STYLES:
        rules = _apply_edits(rules, _FULL_V3_RULE_EDITS, WRITER_PROMPT_STYLE)
    if WRITER_PROMPT_STYLE == "full_v3_all":
        rules = _apply_edits(rules, _FULL_V3_PHOTO_RULE_EDITS, WRITER_PROMPT_STYLE)
    if WRITER_PROMPT_STYLE in FULL_V2_STYLES:
        # 2026-10-15: full_v2 drops this one bullet ("as many items as needed ... the hard budget
        # determines how much valid growth can apply"): it presents the budget as a cut-off applied
        # to an unbounded write list instead of room the writer manages.
        # 2026-10-16: the bullet's middle sentence (no ids/source_sessions inside `text`) is stated
        # nowhere else, so it is kept; only the unbounded-list and budget-as-cut-off sentences go.
        if _FULL_V2_DROPPED_BULLET not in rules:
            raise ValueError("full_v2: the dropped bullet is no longer in WRITER_STATIC_RULES")
        rules = rules.replace(_FULL_V2_DROPPED_BULLET, _FULL_V2_KEPT_ID_RULE)
    text = WRITER_OPS_SYSTEM + "\n\n" + rules.format(
        budget=budget,
        output_contract=writer_output_contract_text(),
        update_guidance=writer_update_guidance_text(),
    )
    if WRITER_MEMORY_CITATIONS:
        text = _apply_edits(text, _MEMORY_CITATION_RULE_EDITS, f"{WRITER_PROMPT_STYLE}+memory_citations")
    return text


# 2026-10-18 (WRITER_MEMORY_CITATIONS, deep_dive_20261018 E2): the five places of the full rulebook
# that said a citation can only be a turn of the new session. The rulebook already asked for
# consolidation of redundant pairs "even when the NEW SESSION does not mention that duplicated
# fact" while requiring every UPDATE to cite a NEW SESSION span, so the consolidation it asked for
# could not be written. Applied to the formatted prompt (two anchors come from {output_contract}).
_MEMORY_CITATION_RULE_EDITS = (
    (
        "(5) every cited\n  value starts\n  with `s` and comes verbatim from a displayed NEW SESSION span_id "
        "(memory ids start with `m` and\n  can never be citations), and (6)",
        "(5) every cited\n  value is either a NEW SESSION span_id copied verbatim (it starts with `s`) or the id of a\n"
        "  displayed memory entry whose content the text carries over (it starts with `m`), and (6)",
    ),
    (
        "- Every ADD/UPDATE must cite all NEW SESSION span_id values that directly support its atomic\n"
        "  fact. Never invent a span_id and never cite a retrieved-memory span as new evidence.",
        "- Every ADD/UPDATE must cite all NEW SESSION span_id values that directly support its atomic\n"
        "  fact. Never invent a span_id. When its text carries over content of displayed memory entries,\n"
        "  it also lists those entries' ids (for example \"m7\") in `source_span_ids`: the store keeps\n"
        "  their recorded turns and dates with the new text, so what they said keeps the date it was said.\n"
        "  An ADD/UPDATE needs at least one citation, a span_id or a memory id; merging or shortening\n"
        "  entries therefore needs no NEW SESSION span: UPDATE the entry you keep, citing its own id and the\n"
        "  ids of the entries it absorbs, and DELETE the absorbed entries.",
    ),
    (
        "a span_id that is not in the NEW SESSION) is dropped",
        "a citation that is neither a NEW SESSION span_id nor a displayed memory id) is dropped",
    ),
    (
        "(never a retrieved\n  entry's `m` id; those stay in the bank on their own)",
        "(and the `m` ids of the\n  entries it is induced from; those stay in the bank on their own)",
    ),
    (
        "- When two retrieved entries are partial versions of the same fact, UPDATE the survivor with the\n"
        "  complete fact and DELETE the redundant entry.",
        "- When two retrieved entries are partial versions of the same fact, UPDATE the survivor with the\n"
        "  complete fact, citing both ids, and DELETE the redundant entry.",
    ),
)
def _followup_think_first(examples: str) -> str:
    """Example 10's follow-up with its reasoning first (WRITER_FOLLOWUP_THINK_FIRST).

    Applied last, to the final examples text, so the memory-citation edits (which anchor on the old
    order) have already run. The inline feedback form only: in the new-turn form the follow-up opens its
    own assistant turn and thinks natively.
    """
    if WRITER_FEEDBACK_TURN != "inline":
        raise ValueError("writer_followup_think_first is worded for the inline store answer")
    match = re.search(
        r'(</information>\n\n)(\{"operations":\[\{"op":"delete","id":"m6"\}[^\n]*\}\]\})\n'
        r'(The training entry needs 26 tokens and 6 are free\..*?)( Both are applied and the store says nothing more;[^\n]*)',
        examples, flags=re.S,
    )
    if match is None or examples.count("The training entry needs 26 tokens and 6 are free.") != 1:
        raise ValueError("writer_followup_think_first: example 10's follow-up is no longer where expected")
    head, transaction, reasoning, outcome = match.groups()
    replacement = f"{head}<think>\n{reasoning}\n</think>\n\n{transaction}\n{outcome.strip()}"
    return examples[: match.start()] + replacement + examples[match.end():]


# The refusal example (full_v2 styles with store feedback) keeps old content of m2 and m8 in its UPDATEs.
_MEMORY_CITATION_EXAMPLE_EDITS = (
    (
        '"text":"Noor has 3 cats: Quill, Sorrel and Fig, a grey kitten she adopted last Saturday (5 August 2023); '
        'Sorrel hisses at Fig, Quill already sleeps next to her","source_span_ids":["s903:1","s903:3"]}',
        '"text":"Noor has 3 cats: Quill, Sorrel and Fig, a grey kitten she adopted last Saturday (5 August 2023); '
        'Sorrel hisses at Fig, Quill already sleeps next to her","source_span_ids":["m2","s903:1","s903:3"]}',
    ),
    (
        'the Dawn Striders","source_span_ids":["s903:4"]}]}\nThe training entry',
        'the Dawn Striders","source_span_ids":["m8","s903:4"]}]}\nThe training entry',
    ),
    (
        "m8's date, 30 September 2023, is written in its text, so it survives the UPDATE.",
        "m8's date, 30 September 2023, is written in its text, and the update cites m8 as well as s903:4, "
        "so the turns and the recorded date of what m8 said stay with the new text.",
    ),
)


_FULL_V2_DROPPED_BULLET = (
    "- The `operations` list may contain as many items as needed. Do not write ids or source_sessions\n"
    "  inside `text`; ids for ADD and all provenance metadata are assigned by the environment. The hard\n"
    "  memory-token budget determines how much valid growth can apply.\n"
)
_FULL_V2_KEPT_ID_RULE = (
    "- Do not write ids or source_sessions inside `text`; ids for ADD and all provenance metadata are\n"
    "  assigned by the environment.\n"
)

# 2026-10-16 (memsp.writer_prompt_style=full_v3): full_v2 with only the two rule sentences that
# PRESCRIBE conversation-style entries replaced. Ledger 120 (m2 s30 regression): chat-style entries
# ("X mentioned/asked/shared/thanked ...") rose .22 -> .59 and val F1 followed the style at every
# checkpoint. The full rulebook told the writer "A reply turn is a fact about its speaker too ...
# Store those; only pure greetings, thanks and agreement with no content add nothing" and that
# "acknowledgement, encouragement, emotion, advice ... does NOT by itself make a turn disposable:
# preserve any ... support". full_v3 states instead that asking, greeting, thanking, agreeing,
# praising, encouraging or sharing a photo is not content, and that a stated preference, plan,
# opinion, advice or feeling about something specific, or a fact about a person, is. Every other
# word, the JSON contract, the date rules and full_v2's refusal guidance are unchanged. The nine
# examples demonstrate no conversation-style entry, so they are unchanged in full_v3.
_FULL_V3_RULE_EDITS = (
    (
        '  "energetic atmosphere" or "prideful posters". A reply turn is a fact about its speaker too: an\n'
        "  opinion, a preference, advice given, how often something happens, or a reaction to a specific\n"
        '  thing ("Odile thinks the harbor fair needs more music"; "Tomas checks his blood pressure every\n'
        '  month"; "Odile advised Tomas to rest his knee for a week"). Store those; only pure greetings,\n'
        "  thanks and agreement with no content add nothing. (2026-10-06: reply turns held the answer to\n"
        "  10-18% of validation questions and were almost never stored.)\n",
        '  "energetic atmosphere" or "prideful posters". That someone asked, greeted, thanked, agreed,\n'
        "  praised, encouraged, or shared a photo is not content. What a turn says can be: a stated\n"
        "  preference, plan, opinion, piece of advice, or feeling about something specific, or a fact about\n"
        '  a person ("Odile thinks the harbor fair needs more music"; "Tomas checks his blood pressure every\n'
        '  month"; "Odile advised Tomas to rest his knee for a week").\n',
    ),
    (
        "  information after resolving it against adjacent turns. Short wording, a question mark,\n"
        "  acknowledgement, encouragement, emotion, advice, or abstract language does NOT by itself make a\n"
        "  turn disposable: preserve any durable event, relationship, preference, reason, belief, support,\n"
        "  intention, or state that it introduces, presupposes, confirms, or clarifies. A feeling, reaction,\n",
        "  information after resolving it against adjacent turns. Short wording or a question mark does\n"
        "  NOT by itself make a turn disposable: preserve any durable event, relationship, preference,\n"
        "  reason, belief, intention, or state that it introduces, presupposes, confirms, or clarifies;\n"
        "  acknowledgement, encouragement, thanks, or praise on their own are not content. A feeling, reaction,\n",
    ),
)

# 2026-10-16 (memsp.writer_prompt_style=full_v3_dated): full_v3 whose examples follow the rulebook's
# own TIME rule. The rule (2026-10-06) keeps the speaker's time words AND adds the calendar date or
# period in parentheses, but 8 of the 14 example entries written before it keep a bare relative time
# ("Ava started a pottery class last Sunday"; Example 6 even says the time words "stay in the facts
# exactly as said"), and the example session headers lack the weekday the live sessions carry. m2's
# resolved-relative-date rate fell .77 -> .07 (ledger 120) toward the examples' undated form. Only
# those entries, their memory lines, Example 6's note and the session headers change.
_FULL_V3_DATED_EXAMPLE_EDITS = (
    ("[Session s900 — 10:00 am on 10 May, 2021]", "[Session s900 — Monday, 10:00 am on 10 May, 2021]"),
    ('"text":"Ava started a pottery class last Sunday"', '"text":"Ava started a pottery class last Sunday (9 May 2021)"'),
    ("- [m1] CURRENT: Ava started a pottery class last Sunday [recorded:",
     "- [m1] CURRENT: Ava started a pottery class last Sunday (9 May 2021) [recorded:"),
    ("[Session s901 — 6:00 pm on 2 June, 2023]", "[Session s901 — Friday, 6:00 pm on 2 June, 2023]"),
    ("[Session s902 — 9:00 am on 4 July, 2023]", "[Session s902 — Tuesday, 9:00 am on 4 July, 2023]"),
    ("[Session s903 — 7:30 pm on 9 August, 2023]", "[Session s903 — Wednesday, 7:30 pm on 9 August, 2023]"),
    ('"text":"Noor started volunteering at the food bank last month"',
     '"text":"Noor started volunteering at the food bank last month (July 2023)"'),
    ("[Session s905 — 4:00 pm on 3 March, 2023]", "[Session s905 — Friday, 4:00 pm on 3 March, 2023]"),
    ('"text":"Rhea went to the harbor lantern festival yesterday"',
     '"text":"Rhea went to the harbor lantern festival yesterday (2 March 2023)"'),
    ("[Session s907 — 2:10 pm on 9 August, 2023]", "[Session s907 — Wednesday, 2:10 pm on 9 August, 2023]"),
    ('"text":"Sanne applied to three nursing programs this week"',
     '"text":"Sanne applied to three nursing programs this week (the week of 7 August 2023)"'),
    ("for her 21st birthday ten years ago; she still uses it",
     "for her 21st birthday ten years ago (around 2013); she still uses it"),
    ('"text":"Sanne ran 10 km without stopping yesterday"',
     '"text":"Sanne ran 10 km without stopping yesterday (8 August 2023)"'),
    ('"this week", "ten years ago" and "yesterday" are answer-bearing and stay in the facts exactly as said; '
     'a later question "How long ago was Sanne\'s 21st birthday?" is answerable only because "ten years ago" was kept.',
     '"this week", "ten years ago" and "yesterday" are answer-bearing and stay in the facts exactly as said, each '
     'with the date or period it refers to added in parentheses; a later question "How long ago was Sanne\'s 21st '
     'birthday?" is answerable only because "ten years ago" was kept, and "When did Sanne run 10 km?" because '
     '8 August 2023 was added.'),
    ("- [m40] CURRENT: Oswin took his kids to a climbing gym last Friday [recorded:",
     "- [m40] CURRENT: Oswin took his kids to a climbing gym last Friday (4 August 2023) [recorded:"),
    ("[Session s908 — 11:00 am on 30 September, 2023]", "[Session s908 — Saturday, 11:00 am on 30 September, 2023]"),
    ('"text":"Oswin finished the half-marathon last Sunday in 1h58"',
     '"text":"Oswin finished the half-marathon last Sunday (24 September 2023) in 1h58"'),
    ("- [m12] CURRENT: Wren adopted a greyhound named Pip last Sunday [recorded:",
     "- [m12] CURRENT: Wren adopted a greyhound named Pip last Sunday (25 February 2024) [recorded:"),
    ("[Session s909 — 6:30 pm on 21 March, 2024]", "[Session s909 — Thursday, 6:30 pm on 21 March, 2024]"),
    ('"text":"Wren\'s greyhound Pip had her first vet visit yesterday and is healthy"',
     '"text":"Wren\'s greyhound Pip had her first vet visit yesterday (20 March 2024) and is healthy"'),
    ("[Session s910 — 5:15 pm on 2 July, 2023]", "[Session s910 — Sunday, 5:15 pm on 2 July, 2023]"),
)
# 2026-10-16 (memsp.writer_prompt_style=full_v3_all): full_v3_dated plus the three places that
# demonstrate the phrase "shared a photo": the PHOTO CAPTIONS rule's example suffix "; she shared a
# photo of Pim", the identity rule's example entry "a photo depicting ... was shared", and Example
# 6's "her shared photo shows it". On m2's validation writes "shared a photo" entries were the
# largest part of the chat-style rate (.11 at s25 -> .30 at s30; training .12 -> .24), ahead of
# "<Name> asked/thanked/expressed ..." leads (.16 -> .24). The rule statements themselves stay.
_FULL_V3_PHOTO_RULE_EDITS = (
    ('  photo inside that fact if useful ("Odile\'s dog Pim hid a bone in her slipper; she shared a photo of\n'
     '  Pim"). Never write',
     '  photo inside that fact if useful ("Odile\'s dog Pim hid a bone in her slipper; her photo shows Pim\n'
     '  with the bone"). Never write'),
    ('  even present. Extract only what the caption visibly describes (for example, "a photo depicting a\n'
     '  person doing a squat on gym equipment was shared"); never rewrite',
     '  even present. Extract only what the caption visibly describes (for example, "Marek\'s photo shows a\n'
     '  person doing a squat on gym equipment"); never rewrite'),
)
_FULL_V3_PHOTO_EXAMPLE_EDITS = (
    ("her shared photo shows it as a white mug with a blue rim", "her photo shows it as a white mug with a blue rim"),
)
FULL_V2_STYLES = ("full_v2", "full_v3", "full_v3_dated", "full_v3_all")
FULL_V3_STYLES = ("full_v3", "full_v3_dated", "full_v3_all")
FULL_V3_DATED_STYLES = ("full_v3_dated", "full_v3_all")


def _apply_edits(text: str, edits, style: str) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"{style}: expected exactly one {old[:60]!r} in the full writer prompt")
        text = text.replace(old, new)
    return text


def provenance_prefix(sessions: List[dict]) -> str:
    refs = [f"{s['session_id']}@{s.get('timestamp', 'unknown')}" for s in sessions]
    return f"[source_sessions: {', '.join(refs)}]"


def drop_invalid_provenance_ops(
    ops: List[dict], sessions: List[dict],
    memory_entries: Optional[List[dict]] = None,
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
    # 2026-10-18 (WRITER_MEMORY_CITATIONS): with ``memory_entries`` (the displayed memory), the id
    # of one of its entries is a valid citation too (attach_provenance resolves it).
    if memory_entries is not None:
        valid_spans |= {str(entry.get("id")) for entry in memory_entries if entry.get("id")}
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


def attach_provenance(op: dict, sessions: List[dict],
                      memory_entries: Optional[List[dict]] = None) -> dict:
    """Attach trusted ingestion provenance mechanically.

    Provenance is environment-owned: the exact sessions the cited spans come
    from are attached to the op. The fact text is stored exactly as the writer
    wrote it (2026-10-05: no stripping of copied "[recorded: ...]",
    "CURRENT:" or provenance-looking text; it fired in 0.2% of ops and the
    reward, not a filter, decides whether such text helps).

    ``memory_entries`` (2026-10-18, WRITER_MEMORY_CITATIONS): the displayed memory. A cited memory
    id carries that entry's recorded turns and session dates over to the new text (its current
    version, as the store shows it), so a merge or a shortening of old entries keeps the turns and
    the dates its content was said at; the stored ``source_span_ids`` hold turns only.
    """
    op = dict(op)
    if op.get("op") in ("add", "update") and op.get("text"):
        clean_text = str(op["text"]).strip()
        valid_spans = {
            f"{session['session_id']}:{turn_idx}": (turn, session)
            for session in sessions
            for turn_idx, turn in enumerate(session.get("turns", []), 1)
        }
        memory_by_id = {
            str(entry.get("id")): normalize_entry(entry)
            for entry in (memory_entries or []) if entry.get("id")
        }
        requested = op.get("source_span_ids", [])
        if not isinstance(requested, list) or not requested:
            raise ValueError("missing source_span_ids")
        invalid_spans = [
            str(value) for value in requested
            if str(value).strip() not in valid_spans and str(value).strip() not in memory_by_id
        ]
        if invalid_spans:
            raise ValueError(f"unknown source_span_ids: {invalid_spans}")
        cited = []
        carried_sessions: List[dict] = []
        for span_id in requested:
            span_id = str(span_id).strip()
            if span_id in valid_spans and span_id not in cited:
                cited.append(span_id)
        for span_id in requested:
            entry = memory_by_id.get(str(span_id).strip())
            if entry is None:
                continue
            for carried in entry.get("source_span_ids") or []:
                if str(carried) not in cited:
                    cited.append(str(carried))
            for source in entry.get("source_sessions") or []:
                if all(str(s.get("session_id")) != str(source.get("session_id")) for s in carried_sessions):
                    carried_sessions.append(dict(source))
        # Raw turns remain in the audit corpus and are never copied into the
        # deployable memory bank. The validated span ids are sufficient to pair
        # a compact fact with its source during offline fidelity evaluation.
        cited_session_ids = {span_id.split(":", 1)[0] for span_id in cited}
        cited_sessions = [
            session for session in sessions
            if str(session.get("session_id")) in cited_session_ids
        ]
        # The fact is stored exactly as the writer wrote it (2026-09-27: no
        # post-processing of relative dates); its source session timestamp is
        # attached and shown to readers as [recorded: ...].
        op["fact"] = clean_text
        op["text"] = clean_text  # legacy transport compatibility
        op["source_sessions"] = [
            {"session_id": s["session_id"], "timestamp": s.get("timestamp", "unknown")}
            for s in cited_sessions
        ]
        written = {str(s["session_id"]) for s in op["source_sessions"]}
        carried_only = [
            {"session_id": s.get("session_id"), "timestamp": s.get("timestamp", "unknown")}
            for s in carried_sessions if str(s.get("session_id")) not in written
        ]
        if carried_only:
            # earlier sessions first, as said (session ids are s<number>)
            op["source_sessions"] = sorted(
                carried_only + op["source_sessions"], key=lambda s: _session_number(s.get("session_id")),
            )
        op["source_span_ids"] = cited
    return op


def _session_number(session_id) -> int:
    match = re.fullmatch(r"s(\d+)", str(session_id or ""))
    return int(match.group(1)) if match else 10**9


def carried_memory_ids(op: dict) -> List[str]:
    """Memory ids an ADD/UPDATE cites (WRITER_MEMORY_CITATIONS), as written."""
    return [
        str(value).strip() for value in (op.get("source_span_ids") or [])
        if MEMORY_ID_RE.fullmatch(str(value).strip())
    ]


_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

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
        normalized = {
            "id": entry.get("id"),
            "fact": str(entry.get("fact") or entry.get("text") or "").strip(),
            "source_sessions": list(entry.get("source_sessions") or []),
            "source_span_ids": list(entry.get("source_span_ids") or []),
            "history": list(entry.get("history") or []),
        }
        return with_storage_kind(normalized)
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
                "superseded",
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


# 2026-10-16 (memsp.entry_date_view, memory_server --entry_date_view; both must agree, the
# trainer checks /status): which dates an entry is shown with.
#   last        (default, unchanged) the session that last wrote the entry; an UPDATE moves
#               the whole entry to its session's date.
#   provenance  an entry an UPDATE rewrote also keeps the date it was first recorded:
#               "[recorded: <first>; updated: <each later rewrite>]" in the text view,
#               recorded_at=[first] plus updated_at=[later] in search results.
#   last_with_first  recorded_at stays the last write; a rewritten entry adds the date it was
#               first recorded: "[recorded: <last>; first recorded: <first>]",
#               first_recorded_at=[first] in search results.
# Dates come from the server-side history (no history text is shown, nothing is charged).
# Measured before this (ms22 validation banks, 2026-10-16): the writer copies a relative time
# from the old text into 61% of UPDATEs whose old text had one (171/282), so an UPDATE re-dates
# "yesterday"; relative times in rewritten texts split ~45/55 between old and new sessions.
# Solver-facing only for now: the writer view stays "last" (its rulebook and examples describe
# one recorded time per entry).
ENTRY_DATE_VIEWS = ("last", "provenance", "last_with_first")
ENTRY_DATE_VIEW = "last"
# The solver's memory-format definition gains one of these sentences (the trainer inserts it
# after "Shown as text, an entry reads 'CURRENT: <fact> [recorded: ...]'. ").
ENTRY_PROVENANCE_DATES_DEFINITION = (
    "An entry that a later session rewrote also has updated_at: its recorded_at is then when the "
    "entry was first recorded and updated_at when its text was rewritten; the text can hold what "
    "was said at either time, and a relative time in it is read against the date it was said. "
    "Shown as text, such an entry reads 'CURRENT: <fact> [recorded: ...; updated: ...]'. "
)
ENTRY_FIRST_RECORDED_DEFINITION = (
    "An entry that a later session rewrote also has first_recorded_at: its recorded_at is then "
    "when its current text was written and first_recorded_at when the entry was first recorded; "
    "the text can still hold what was said at first_recorded_at, and a relative time in it is read "
    "against the date it was said. Shown as text, such an entry reads "
    "'CURRENT: <fact> [recorded: ...; first recorded: ...]'. "
)
ENTRY_DATE_VIEW_DEFINITIONS = {
    "provenance": ENTRY_PROVENANCE_DATES_DEFINITION,
    "last_with_first": ENTRY_FIRST_RECORDED_DEFINITION,
}


def _version_stamps(version: dict) -> List[str]:
    return list(dict.fromkeys(
        str(s.get("timestamp", "unknown")) for s in version.get("source_sessions") or []
    ))


def entry_dates(entry: dict, view: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """(first, later) timestamps of an entry's versions; ``last`` view: (current, []).

    ``first`` is the first version's session timestamps; ``later`` lists every later
    version's timestamps not already listed, in order (empty for an entry never rewritten,
    or rewritten only within its own session).
    """
    view = ENTRY_DATE_VIEW if view is None else view
    if view not in ENTRY_DATE_VIEWS:
        raise ValueError(f"unknown entry date view {view!r}; expected one of {ENTRY_DATE_VIEWS}")
    e = normalize_entry(entry)
    current = _version_stamps(e)
    if view == "last" or not e["history"]:
        return current, []
    versions = [*e["history"], e]
    first = _version_stamps(versions[0]) or current
    later: List[str] = []
    for version in versions[1:]:
        for stamp in _version_stamps(version):
            if stamp not in first and stamp not in later:
                later.append(stamp)
    return first, later


def entry_date_groups(entry: dict, view: Optional[str] = None) -> List[Tuple[str, str, List[str]]]:
    """(text label, /search field, timestamps) groups an entry is shown with, in display order."""
    view = ENTRY_DATE_VIEW if view is None else view
    first, later = entry_dates(entry, view)
    if view == "last" or not later:
        return [("recorded", "timestamps", _version_stamps(normalize_entry(entry)))]
    if view == "provenance":
        return [("recorded", "timestamps", first), ("updated", "updated_timestamps", later)]
    current = _version_stamps(normalize_entry(entry))
    return [("recorded", "timestamps", current), ("first recorded", "first_timestamps", first)]


def search_hit_dates(entry: dict) -> dict:
    """The date fields of one /search hit: ``timestamps`` (shown as recorded_at) and, for a
    rewritten entry, ``updated_timestamps`` (provenance view; shown as updated_at) or
    ``first_timestamps`` (last_with_first view; shown as first_recorded_at)."""
    return {key: stamps for _label, key, stamps in entry_date_groups(entry)}


def solver_view(entry: dict, view: Optional[str] = None) -> str:
    """The entry as every role sees it: the CURRENT text with its recorded date.

    2026-10-13 (user: the memory is a real bounded store; UPDATE overwrites,
    DELETE frees space): an entry's earlier versions are no longer rendered
    anywhere -- not to the writer (``render_memory``), not to the solver's
    search results, not to the dense index, which embeds this string. The
    ``history`` list stays on the entry as server-side provenance for the
    writer_history_* / retained_*_with_history / history_evicted_* metrics
    only. Before this, old UPDATE versions were 12-17% of the charged text
    and the writer learned to UPDATE less.

    2026-10-16: the dates follow ``ENTRY_DATE_VIEW`` (see ``entry_date_groups``); the default
    ``last`` renders exactly as before.
    """
    e = normalize_entry(entry)
    groups = [(label, stamps) for label, _key, stamps in entry_date_groups(e, view) if stamps]
    suffix = ""
    if groups:
        suffix = " [" + "; ".join(f"{label}: {'; '.join(stamps)}" for label, stamps in groups) + "]"
    return f"CURRENT: {e['fact']}{suffix}".strip()


def writer_view(entry: dict) -> str:
    # 2026-10-16: always the last-write date (see ENTRY_DATE_VIEW): the writer rulebook and its
    # examples describe one recorded time per entry.
    e = normalize_entry(entry)
    return f"[{e['id']}] {solver_view(e, view='last')}"


def charged_text(entry: dict) -> str:
    """Budget charge: only the CURRENT text the WRITER authored. Never the
    environment's metadata, never an earlier version.

    2026-09-29: this used to be the full ``solver_view`` ("CURRENT: <fact>
    [recorded: 3:20 pm on 19 April, 2021]" plus "SUPERSEDED: ..." labels). On the
    best checkpoint's validation banks that framing was 55-59% of the charged
    tokens, ~23 tokens per entry: the writer paid a fixed tax for every new
    atomic fact (pushing it toward fewer, bundled entries) and half the budget
    held boilerplate it never wrote. Status labels and recording dates are
    provenance attached by the environment (like Memory-R2's timestamp and
    source-turn ids); they stay in ``solver_view`` for search and reading --
    dates measurably help retrieval -- but are not charged.

    2026-10-13: earlier versions are not charged either. UPDATE overwrites: the
    new text replaces the old one and the old text no longer counts, so an
    UPDATE that shortens an entry frees tokens and a DELETE frees the entry's
    whole charge. Measured before this: at budget ratio 0.18 the memory was full
    by session 10-13 of a 19-25-session conversation, old UPDATE versions were
    12-17% of the charged text, and the writer learned to UPDATE less and never
    to DELETE. The ``history`` list is server-side provenance for metrics only.
    """
    return str(normalize_entry(entry)["fact"])


# 2026-11-02 (ledger 405/406): show each entry's budget size in the writer's memory list. The store's refusal says
# "needs 26 tokens; 6 free" but no entry's size was shown, so what a DELETE or a shortening UPDATE frees could only
# be guessed (the refusal example quoted "its 13 tokens", a number the live list never showed). Off by default until
# the inference probe (writer_protocol_probe/build_sizes.py) decides.
WRITER_MEMORY_ENTRY_SIZES = False
MEMORY_ENTRY_SIZES_NOTE = (
    "(each entry ends with its size in memory tokens, the tokens it counts against the budget: a DELETE frees all of "
    "them; an UPDATE frees them minus the tokens of its new text)"
)


def render_memory(entries: List[dict], count_tokens=None) -> str:
    if not entries:
        return "(empty)"
    if WRITER_MEMORY_ENTRY_SIZES:
        if count_tokens is None:
            raise ValueError("WRITER_MEMORY_ENTRY_SIZES needs count_tokens (the store's token counter)")
        return MEMORY_ENTRY_SIZES_NOTE + "\n" + "\n".join(
            f"- {writer_view(e)} ({count_tokens(charged_text(e))} tokens)" for e in entries
        )
    return "\n".join(f"- {writer_view(e)}" for e in entries)


def session_date_with_weekday(timestamp: str) -> str:
    """"1:36 pm on 5 July, 2021" -> "Monday, 1:36 pm on 5 July, 2021" (2026-10-06).

    The weekday lets the writer resolve "last Saturday" to a date; unknown
    formats are returned unchanged.
    """
    import datetime as _dt
    import re as _re

    match = _re.search(r"(\d{1,2}) (\w+),? (\d{4})", str(timestamp or ""))
    if not match:
        return str(timestamp or "unknown time")
    try:
        day = _dt.datetime.strptime(" ".join(match.groups()), "%d %B %Y")
    except ValueError:
        return str(timestamp)
    return f"{day.strftime('%A')}, {timestamp}"


def render_sessions(sessions: List[dict]) -> str:
    parts = []
    for s in sessions:
        parts.append(f"[Session {s['session_id']} — {session_date_with_weekday(s.get('timestamp', 'unknown time'))}]")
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


# 2026-09-01 capped history to one prior state (MAX_ENTRY_HISTORY = 1) to bound
# UPDATE's charged cost. Removed 2026-09-28 (ported from
# staged_repo_20260924_historyredesign): the cap silently and budget-
# independently destroyed older versions (N+Y evicted 397 versions / 568 spans).
# 2026-10-13: history is provenance only (never rendered, never charged; see
# charged_text / solver_view). The superseded version is still appended here so
# the writer_history_* / history_evicted_* metrics keep working.
def merge_structured_entry(old_entry: dict, new_op: dict) -> dict:
    old, new = normalize_entry(old_entry), normalize_entry(new_op)
    # 2026-10-01: applied exactly as written, including an UPDATE that repeats the old
    # text (the old version and its date stay in history). The 2026-09-30 re-assertion
    # guard that silently turned such an UPDATE into a date-keeping no-op was deleted.
    old_version = {
        "fact": old["fact"], "source_sessions": old["source_sessions"],
        "source_span_ids": old["source_span_ids"], "status": "superseded",
    }
    history = list(old.get("history", []))
    if not history or history[-1] != old_version:
        history.append(old_version)
    merged = {"id": old["id"], "fact": new["fact"],
              "source_sessions": new["source_sessions"],
              "source_span_ids": new["source_span_ids"], "history": history}
    return merged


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

def update_retention_score(old_entry: dict, new_op: dict) -> float:
    """Fraction of the OLD entry's content words that survive into the new text.

    A recall-oriented diagnostic for the future
    frozen semantic audit: it divides shared content by the OLD content-word
    count, so a short new fact that keeps only a fraction of the old fact's
    specifics scores low. 1.0 means every old content word remains somewhere in
    the new text; 0.0 means none survived.

    Diagnostic only -- an update that corrects wrong information is expected
    to score low; never gate on it.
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


def writer_retrieval_threads(requested: int) -> int:
    """CPU threads for the writer encoder: ``requested``, at most half the CPUs this process may use."""
    import os

    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    return max(1, min(int(requested), available // 2 or 1))


def configure_writer_dense_retrieval(
    model_path: str, device: str = "cpu", cpu_threads: int = 0,
) -> WriterMemoryDenseRetriever:
    """Configure the process-wide writer-memory encoder exactly once per model.

    ``cpu_threads`` (2026-10-11): torch intra-op threads for a CPU encoder.
    The trainer's driver (Ray TaskRunner, num_cpus=1) gets OMP_NUM_THREADS=1,
    so bge-small ran single-threaded: 3.3 s per 128 entries on cn37 and 43 s
    on cn18, where the first prefix refresh had not finished after 2h45m with
    idle GPUs. 16 threads: 3.0 s on cn18. The driver cannot use a GPU (Ray
    hides them from it). Process-wide; 0 keeps torch's setting.
    """
    if str(device).startswith("cpu") and int(cpu_threads) > 0:
        import torch

        torch.set_num_threads(writer_retrieval_threads(cpu_threads))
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
              return_diagnostics: bool = False, memory_citations: bool = False):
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
    ``memory_citations`` (2026-10-18, see WRITER_MEMORY_CITATIONS): ``source_span_ids`` may
    also hold memory ids (``m7``); whether each names a displayed entry is checked with the
    memory (``drop_invalid_provenance_ops``).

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
    # 2026-10-05: no separate angle-bracket rejection; a wrapper or tag makes
    # the text invalid JSON, and a "<3" inside a fact string is just text.
    try:
        payload = json.loads(scope)
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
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

    parsed = []
    op_errors = []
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
            required = {"op", "id", "text", "source_span_ids"}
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
                    not isinstance(value, str) or not (
                        span_re.fullmatch(value)
                        or (memory_citations and MEMORY_ID_RE.fullmatch(value))
                    )
                    for value in spans
                ):
                    error = f"operation_{index}_invalid_spans"
        # Optional caller-owned guard for hostile external inputs (no MemSP caller passes it):
        # it rejects only excess items after a readable envelope.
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
    no offsetting reward for a successful one -- the model was rationally
    avoiding a catastrophic, uncapped downside with no matching upside.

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

    Returns (new_entries, next_id, stats). Operations are applied one by one in
    the order written (2026-10-12; a growth transaction over the budget used to
    apply nothing, which lost a whole session for an overage of a few tokens):

    - an UPDATE/DELETE of an id that is not addressable is not applied
      (``skipped_unknown_id`` / ``skipped_conflicting_id``, see
      drop_invalid_target_ops); its siblings are;
    - an ADD/UPDATE whose entry would be longer than the search index accepts
      is not applied (``skipped_entry_limit``);
    - a DELETE, and an UPDATE that does not make its entry longer, always
      applies, also when the inherited memory is over today's budget;
    - an ADD, or an UPDATE that makes its entry longer, applies when the memory
      stays within the budget after it. The first one that would not fit is
      not applied, and neither is any later ADD or lengthening UPDATE
      (``skipped_budget``): the written order is the priority order.

    An UPDATE's growth is ``new current tokens - old current tokens``
    (2026-10-13: ``charged_text`` is the current text only, so the old text no
    longer counts once replaced and a shortening UPDATE really frees tokens; a
    DELETE frees the entry's whole charge). ``stats["freed_tokens"]`` is the
    sum of what applied DELETEs and shortening UPDATEs freed.

    ``stats["op_results"]`` has one item per given op, in order:
    ``{"index", "op", "applied", "id"?, "reason"?, "tokens"?}`` with reason
    ``unknown_id`` / ``entry_limit`` / ``budget`` and, for ``budget``, the tokens
    the op would have added. ``transaction_rejected`` stays 0.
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
        # 2026-10-13: tokens freed by applied DELETEs and shortening UPDATEs.
        "freed_tokens": 0,
        "op_results": [],
    }

    if count_tokens is None:
        # 2026-10-16 (memory store audit): no silent word-count default. The store charges the
        # actor tokenizer's count (quarl/memsp/memory_budget.py token_counter); a word count
        # under a token budget applied a different store (offline diagnose_writer_outputs).
        raise ValueError(
            "apply_ops_locally needs count_tokens: the actor tokenizer's counter "
            "(quarl.memsp.memory_budget.token_counter), or an explicit stand-in in tests"
        )

    # 2026-09-02: one bad UPDATE/DELETE target id used to discard every op in
    # the response. See drop_invalid_target_ops's own docstring for the measured
    # impact; only the offending op is dropped.
    _kept_ops, dropped_target_ops = drop_invalid_target_ops(ops, addressable_ids)
    dropped_identities = {id(op) for op in dropped_target_ops}
    for op in dropped_target_ops:
        target = str(op.get("id", ""))
        key = "skipped_conflicting_id" if target in addressable_ids else "skipped_unknown_id"
        stats[key] += 1

    tokens_of = {key: count_tokens(charged_text(entry)) for key, entry in store.items()}
    current_tokens = sum(tokens_of.values())
    total = current_tokens
    refused_tokens = 0
    budget_full = False
    for index, op in enumerate(ops):
        kind = op["op"]
        result = {"index": index, "op": kind, "applied": False}
        if kind != "add":
            result["id"] = str(op.get("id", ""))
        stats["op_results"].append(result)
        if id(op) in dropped_identities:
            result["reason"] = "unknown_id"
            continue
        if kind == "delete":
            # drop_invalid_target_ops removed any op naming an id this same
            # transaction deleted earlier (or one that was never addressable),
            # so the target is live here.
            freed = tokens_of.pop(op["id"])
            total -= freed
            stats["freed_tokens"] += freed
            del store[op["id"]]
        else:
            if kind == "add":
                new_id = next_id
                while True:
                    new_id += 1
                    entry_id = f"m{new_id}"
                    if entry_id not in store:
                        break
                entry = normalize_entry({**op, "id": entry_id})
                old_tokens = 0
            else:
                # 2026-10-01: applied as written (see memory_server: the silent
                # person-name UPDATE->ADD conversion was deleted).
                entry_id = op["id"]
                entry = merge_structured_entry(store[entry_id], op)
                old_tokens = tokens_of[entry_id]
            # Mirror the server's dense-encoder entry limit; the whole-bank
            # budget uses the policy tokenizer and cannot imply that one
            # rendered entry fits a different retrieval tokenizer.
            if (
                entry_token_limit and count_entry_tokens is not None
                and count_entry_tokens(solver_view(entry)) > entry_token_limit
            ):
                stats["skipped_entry_limit"] += 1
                result["reason"] = "entry_limit"
                continue
            new_tokens = count_tokens(charged_text(entry))
            growth = new_tokens - old_tokens
            if growth > 0 and (budget_full or total + growth > budget_tokens):
                budget_full = True
                stats["skipped_budget"] += 1
                refused_tokens += growth
                result["reason"] = "budget"
                result["tokens"] = growth
                continue
            if kind == "add":
                next_id = new_id
                result["id"] = entry_id
            else:
                n_versions, n_spans = history_evicted_by_merge(store[entry_id], entry)
                stats["history_evicted_versions"] += n_versions
                stats["history_evicted_source_spans"] += n_spans
                stats["history_evicted_span_ids"].extend(sorted(
                    history_evicted_span_ids(store[entry_id], entry)
                ))
            store[entry_id] = entry
            tokens_of[entry_id] = new_tokens
            total += growth
            if growth < 0:
                stats["freed_tokens"] -= growth
        result["applied"] = True
        stats["applied"] += 1

    if stats["skipped_budget"]:
        stats["budget_tokens"] = budget_tokens
        stats["would_be_tokens"] = total + refused_tokens
        stats["current_tokens"] = current_tokens
        stats["overage_tokens"] = total + refused_tokens - budget_tokens

    return [dict(v, id=k) for k, v in store.items()], next_id, stats
