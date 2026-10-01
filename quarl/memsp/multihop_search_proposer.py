"""2026-09-08: multi-hop proposer generation as one multi-turn tool rollout.

Replaces the old two-phase pipeline (a deterministic search-plan JSON call,
greedy and untrained by default, followed by a separate free-synthesis
composition call over a pre-assembled evidence bundle -- both formerly in
quarl/memsp/multihop_literal.py, now removed) with a single trajectory: the
model searches raw historical sessions live via the same "search" tool the
solver already uses (quarl/tool/memory_tool.py's MemorySearchTool, bound to
a dialog-scoped read-only episode instead of the writer's memory bank), then
emits its question directly -- structurally identical to the solver's own
<search>...<information>...<answer> pattern
(memsp_ray_trainer.py's SOLVER_SEARCH_TEMPLATE/solver_search_messages).

There is no separate search-plan generation, no separate credit-assignment
step, and no pre-assembled evidence bundle: the trainer seeds one raw-history
episode per multi-hop-eligible dialog per step (see
memsp_ray_trainer.py's _propose_questions), and this module owns everything
downstream of that -- the prompt, the few-shot demo, and rendering the
current-session pool the model reads directly (never searched; only earlier
sessions are searched).

2026-09-11: restructured into a tight two-STATE rollout after real data and
external review converged on the same diagnosis. The architecture up to
this point asked one continuous free-form generation to do everything at
once every time: pick among a 3-wide anchor slate, decide AGGREGATE vs
BRIDGE, plan a query, judge a result, decide on coverage, apply count
discipline, and compose -- all governed by one ~5800-word upfront prompt.
Real data showed the cost of this directly: 58.8% of candidates guessed a
plausible-sounding answer from world knowledge BEFORE ever issuing a
search (explicitly forbidden, repeatedly, in the old prompt -- the
instruction was there, the model just didn't reliably follow it under that
much simultaneous load), median response length was ~7000 characters, and
real training yield (proposer_reward_reason=="solver_difficulty") stayed
flat at 4/240 (1.7%) across four consecutive rounds of prompt-only patches.

The fix is a genuine control-flow change, not another prompt patch: give
the model exactly ONE thing to decide at a time, and only reveal the next
instruction once the model has actually reached that state --

  SEARCH state: the raw current session, one short instruction to choose a
  concrete answer-bearing fact and search it (without drafting a question
  or guessing an answer). The model's only legal next action is a <search>
  call.

  COMPOSE state: entered only after a real <information> result comes
  back. quarl/worker/rollout/sglang_rollout.py injects a short, separate
  instruction at this point (MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH /
  MULTIHOP_COMPOSE_FINAL below) -- the model never has to hold PHASE-2
  reasoning in mind while still deciding what to search for, because it
  simply isn't shown yet.

This keeps the one thing that mattered from the 2026-09-08 redesign: it is
still ONE continuous, single-reward rollout (confirmed via
verl/workers/rollout/schemas.py's add_assistant_message: every assistant
turn's tokens get loss_mask=True, so the search-query tokens and the
composition tokens both receive real gradient signal, unlike the old
system's greedy/untrained search-plan phase). What changed is only how
much the model has to juggle in its own head at any one instant.

This build is AGGREGATE-only (the dominant real multi-hop shape per
data/raw/locomo10.json, confirmed 2026-09-11) -- BRIDGE is not offered as
a choice in this version. Per external review and standing user
direction: "the model should not decide among... aggregate versus
bridge... that branching is consuming most of its reasoning capacity...
run separate batches, do not mix them in one prompt until both work
independently." A BRIDGE-only variant can be built the same way later if
needed; this file does not attempt to support both shapes at once. See
program.md 2026-09-11 for the full trace (three independent external
reviews, each verified against real data before acting, converged on this
same diagnosis and design).

The rollout-level corrective-retry mechanisms added earlier in the session
(inject a message, retry, cap at one correction) are REMOVED from
sglang_rollout.py as part of this change, not kept alongside it -- per
review: "do not respond to an invalid early answer with another long user
correction... bloats trajectories, lets the model rehearse unsupported
answers, obscures which action earned the reward." The controller now uses
request-local guided decoding instead: two search-action turns followed by
one final-JSON turn. This is not a retry and does not manufacture content;
it narrows each turn to the action legal in that state while keeping all
model-generated action tokens in the same rewarded trajectory.

2026-09-12 (later): real v30a+v30b data (n=240) showed 28/38
cross_time_source_contract failures -- 11.7% of ALL candidates -- cited
ZERO cN ids: a clean pair of two historical (mN) facts, with the "current"
side of the pair simply never chosen (e.g. "What two dance-related
projects has Jon been working on, one involving choreography and the
other a competition?" cites m46+m171, no cN at all).

First response was to bring back a harness-assigned anchor -- the user
explicitly rejected this ("dont want extra rules that dont make sense",
"revert to free-choice") and pointed at the real root cause directly:
"thats not the root cause its not using current session". Checked the
actual raw_response bytes to confirm: `MULTIHOP_SEARCH_ACTION_REGEX`
(sglang_rollout.py) is a bare `<search>...</search>` pattern with NO
`<think>` allowed before it, because guided decoding constrains the
ENTIRE first turn to match that regex alone. So the model never gets to
articulate, even to itself, which current fact grounds its search --
whatever it "chose" is an invisible, unrecorded act, easy to lose track
of by the time COMPOSE happens many search-result tokens later. That is
the real mechanism gap: not "which id should be cited" but "the model
has nowhere to write down which current fact it is even working from."
Fixed by extending the search-turn grammar to allow one short, capped
`<think>` block before the search tag (see MULTIHOP_SEARCH_ACTION_REGEX
in sglang_rollout.py) so the current-fact choice becomes a real,
recorded token sequence the model can refer back to, instead of adding
back external assignment. Free choice of which current turn to use is
kept. See program.md 2026-09-12.
"""

import json
from typing import Dict, List, Tuple

from quarl.memsp.live_proposer import (
    MULTIHOP_LIVE_SEARCH_TYPE_RULES,
    PROPOSER_OUTPUT_RULES_LIVE_SEARCH,
)


def render_current_pool(current_turns: list) -> Tuple[str, Dict[str, dict]]:
    """Render current-session turns with source-typed ids c1..cJ.

    Historical turns retain the memory server's required m1..mK ids. Keeping
    current ``cN`` and historical ``mN`` in visibly different namespaces makes
    source identity explicit at the interface instead of asking the model to
    remember which positions in one undifferentiated mN sequence came from
    which side of time.
    """
    id_map: Dict[str, dict] = {}
    lines = []
    for index, span in enumerate(current_turns, 1):
        cid = f"c{index}"
        id_map[cid] = span
        lines.append(
            f"[{cid} | timestamp={span.get('timestamp', '')}] {span.get('text', '')}"
        )
    return "\n".join(lines), id_map


# 2026-09-16: was missing a role-identity opener entirely (unlike
# SOLVER_SYSTEM/WRITER_OPS_SYSTEM, both "You are the X..."), jumping
# straight into task instructions instead -- a real, confirmed
# inconsistency the user caught directly. Real data on this exact role (see
# MULTIHOP_SEARCH_STATIC_RULES's comment) showed real search behavior
# collapse from 80% to 3% once the search-tool instructions moved into this
# system message; establishing this is a role WITH a search tool, not just
# background task description, is a second, complementary fix alongside
# that comment's reminder-in-task-message fix -- system-prompt content is
# generally read as background/persona framing, and a clear "you are X,
# you have access to a search tool" opener is what makes the tool-use
# requirement that follows read as this role's actual identity rather than
# an optional style note. See program.md 2026-09-16.
MULTIHOP_SEARCH_SYSTEM = (
    "You are a multi-hop question proposer with access to a search tool over this person's "
    "historical conversations. Your job is to construct one genuinely cross-time question by "
    "actually searching for real evidence, never by guessing. "
    "You choose ONE concrete fact from this person's current conversation "
    "and find a distinct, matching fact from their earlier history. Search "
    "first; never guess what a search will find."
)

# 2026-09-11: this is now the SEARCH-state instruction only. The old
# PHASE-2/decide/compose logic, the four numbered final-JSON checks, and
# the citation-count rules all moved OUT of this upfront prompt into
# MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH / MULTIHOP_COMPOSE_FINAL below,
# injected by sglang_rollout.py only once the model has actually reached
# that state. What stays here is deliberately narrow: which one fact to
# investigate, and the single highest-cost failure mode real data found
# (guessing an answer before searching, confirmed in 58.8% of real
# candidates under the old prompt) gets the most prominent, most repeated
# treatment of anything in this block, since it is the single most
# expensive thing to get wrong.
#
# 2026-09-11 (later): an external review caught that this docstring's own
# claim ("moved OUT of this upfront prompt") was false in practice --
# {qtype_rules} (MULTIHOP_LIVE_SEARCH_TYPE_RULES, real answer-formatting
# and citation-counting content) was still being spliced in here
# verbatim, pushing the real rendered SEARCH-state prompt to ~3100+ words
# before the model has even issued its first search. Removed it, on the
# theory that none of that content is about how to search.
#
# 2026-09-11 (later still): reverted the removal. v27a/v27b (which had
# this removal plus the question-anchor exclusion, minus the by-then-
# already-reverted brevity sentence) showed TOTAL zero-search count
# climbing further past v26's already-elevated level on both seeds
# (seed 226: v25a 25 -> v26a 31 -> v27a 47; seed 225: v25b 33 -> v26b 45
# -> v27b 49) even though removing brevity should have pulled it back
# down, not up -- and REAL YIELD fell to this session's lowest point
# (2.15% average across both seeds) despite parse failures recovering
# to near-v25 levels. Real abstained-without-searching examples showed
# the model reasoning from the CURRENT SESSION content alone ("there's
# no earlier mention... in the current session") and skipping the
# search call entirely on anchors it does not even claim are bare
# ("m15 is not bare; it's about reading" -- then abstains anyway,
# without ever searching) -- a direct violation of "your first action,
# right now, is the search call and nothing else," a few lines above
# this in the very same prompt. Could not cleanly separate this from
# the question-anchor exclusion (also part of this same batch and
# genuinely proven beneficial elsewhere: 2.9% vs 11.1% valid rate,
# independently confirmed against external review) as the more likely
# cause given the recency argument -- removing intervening content
# should if anything make the immediately-preceding "search first"
# instruction MORE salient, not less, so shrinking this block does not
# obviously explain more skipped searches. Reverted the less-proven of
# the two candidate causes first (this one had only a theoretical
# consistency argument, no measured benefit of its own) to isolate
# whether it alone accounts for the regression before considering
# touching the anchor filter, which has independent, verified upside.
# See program.md 2026-09-11.
# 2026-09-16: split from one MULTIHOP_SEARCH_TEMPLATE into a static,
# never-varying rules block (below, now composed into the SYSTEM message by
# build_multihop_search_row) and a data-only task template (
# MULTIHOP_SEARCH_TASK_TEMPLATE, further down) holding just this dialog's
# current-session text and any same-round retry feedback. Per explicit user
# direction: "i want all the prompt rules for all roles to be system !! and
# then task or user prompt only contains like the new data or session or
# example to take and generate". No wording changed, only which message
# role carries it -- this is a structural move, not a reword, to avoid
# reopening any of the (extensively, empirically tuned -- see this file's
# dated history above) instruction phrasing. See program.md 2026-09-16.
MULTIHOP_SEARCH_STATIC_RULES = (
    "The task message names an ASSIGNED CURRENT TURN (2026-09-30): start from the "
    "specific fact that turn states about its speaker and search for ONE "
    "genuinely distinct earlier instance in the same narrow category about that "
    "same person. If the assigned turn states no such fact (a greeting, question, "
    "encouragement, or vague reaction is context, not an answer-bearing fact), use "
    "the nearest current turn that does; if it says `(any)`, choose freely. The "
    "other current turns are context for reading it (who is speaking, what \"it\" "
    "refers to). Name the exact current id you are using in your thinking; this is "
    "the ONLY fact your final pair's current side may cite. Commit to it before the "
    "first search and cite that same id later, not a different one you notice "
    "afterward.\n\n"
    "A date difference between two turns inside the CURRENT SESSION block "
    "is never a real historical connection -- that whole block is handed "
    "to you at once, not searched, no matter what timestamps its own turns "
    "carry. The ONLY source of a genuine earlier fact is a real "
    "<information> result you get back after actually searching.\n\n"
    "A search returns one JSON object inside <information>: 'result' (the hits, each "
    "with id, fact, recorded_at -- when it was said -- and history, or a short message "
    "when nothing new could be returned), 'queries_executed' (the queries run exactly as "
    "you wrote them), 'queries_rejected' (any query not run, with its reason), "
    "'previously_returned_ids_omitted' (hits an earlier search already returned, not "
    "repeated), 'search_calls_remaining' (or 'search_calls_used'/'search_calls_limit' "
    "once the budget is spent), 'queries_already_searched' (when none of your queries "
    "could run) and 'instruction' (when no searches remain). Each query returns only a "
    "limited number of the best-matching hits, not every relevant one, and every search call "
    "uses one of your searches even when all of its queries are rejected.\n\n"
    "Think briefly first (a few short lines): which current id you are using and "
    "which CATEGORY you will search for. Then your first action is one "
    "<search>query</search> call. "
    "Write the query in your own words, naming the CATEGORY rather than today's specific "
    "detail -- for example <search>Dana camping trip location</search>, "
    "not <search>Dana lake trip</search>. Never write a sentence like "
    "\"if the search finds...\", \"let's say the search returns...\", or "
    "name a specific plausible-sounding answer before you have read a "
    "real result back -- that is guessing, not finding, and makes the "
    "whole attempt invalid no matter how confident it sounds or how "
    "well-known the guess is. In your thinking before the search, do not list "
    "hypothetical results or possible earlier facts, and do not draft a question "
    "or decide an answer yet.\n\n"
    "{qtype_rules}\n\n"
    + PROPOSER_OUTPUT_RULES_LIVE_SEARCH
)

# 2026-09-17: this reminder existed in an earlier session (fixed a real,
# measured 80% -> 3% search-collapse regression -- the model, seeing the
# "search first" instruction only in the system message far from
# generation, started guessing/drafting instead of actually searching)
# but was lost when the 2026-09-16 system/task split rewrote this template
# from scratch. Restored here for the same recency/framing-effect reason.
_MULTIHOP_SEARCH_FIRST_REMINDER = (
    "Reminder: after a brief think, your first action is one <search>query</search> call -- do not "
    "draft a question or guess an answer before a real result comes back."
)
MULTIHOP_SEARCH_TASK_TEMPLATE = (
    "CURRENT SESSION:\n{current_pool}\n\nASSIGNED CURRENT TURN: {anchor}"
)

# 2026-09-11: injected by sglang_rollout.py as a fresh user turn immediately
# after the FIRST real <information> result for a multi_hop row -- the
# COMPOSE state's opening instruction. The model sees this only once it has
# an actual result in front of it, never earlier.
#
# 2026-09-11 (later): the first version of this message let the model skip
# straight to a final answer as soon as ANY connection was found on the
# first search ("if yes: respond now"). Real v24c/v24d data showed the
# consequence directly: search_calls per candidate had max()==1 across
# 224 real candidates -- not a single trajectory ever used the second,
# coverage-checking search this whole redesign was built to require, and
# REAL YIELD fell back to 1.8%, erasing the 3.3% gain the mandatory-
# coverage-search fix had already proven on the old architecture (v23c/
# v23d). The compression from that proven wording ("one search result is
# a sample, never proof... do not stop after one search unless that
# result ITSELF explicitly states the complete set") down to a plain
# "if yes, answer" branch had silently dropped the actual requirement
# while keeping its name. Rewritten to restore it explicitly: finding a
# connection on the first search is NOT, by itself, a reason to stop --
# a second search is required unless the first result itself states
# completeness. See program.md 2026-09-11.
#
# 2026-09-11 (later still): briefly added "Decide quickly -- two or three
# sentences of reasoning is enough" to the front of this message, aiming
# to fix a real truncation pattern (long indecisive <think> blocks
# occasionally ran past the turn's token budget before ever emitting the
# tag/JSON). Real v26b data (n=128, seed 225) showed this made things
# much worse, not better: no-brace parse failures roughly QUADRUPLED
# (10/128 -> 43/128) and valid_rate/REAL YIELD both dropped versus the
# v25b predecessor that lacked this sentence (8.6%->5.5%, 3.1%->2.3%).
# Reading the real failures explained why: responses were the SAME
# length as before (still 4000-5300+ characters -- the instruction did
# not actually shorten anything), but now routinely ended with the model
# narrating its decision in completed/past tense as if reporting what it
# had already done ("A second search is conducted to ensure coverage.",
# "The answer is 'dancing, dance class, festival performance'.") and
# then simply stopping -- never emitting the actual <search> tag or JSON
# the narration described. "Decide quickly" was read as "describe your
# decision briefly", with the description itself apparently satisfying
# the model's sense of having completed the turn, rather than as a cue
# to still take the real action afterward. Reverted entirely rather than
# attempting an untested reword before the next launch. See program.md
# 2026-09-11 for the full comparison.
#
# 2026-09-12: briefly reworded from "a different angle" to explicitly
# demand a different EVENT/TIME, targeting the diagnosed N=3+ failure mode
# (second search re-surfacing the same conversational moment as the first).
# REVERTED after real v36a/b/c data (3 seeds, pooled n=368) showed a clear,
# consistent REGRESSION, not an improvement: REAL YIELD fell to 5.5%/7.0%/
# 12.5% per seed (8.2% pooled) vs the prior 14.2% five-seed baseline, and
# N=3 success collapsed further to 7.0% pooled (13/186) vs the 21-35% range
# under this exact wording ("a different angle"). Root-cause read from full
# raw transcripts: forcing a temporal split did not stop citations drawing
# from the same narrow topic -- deep transcript audit showed cited pairs
# were still failing gate_MH's necessity ablation at the same or higher
# rate (one item's content still recoverable from the other's context after
# ablation, per `max_ablation_candidate_support_score >= 0.5` in
# MH_necessity), because two facts from the same person's recurring
# interest/theme remain mutually inferable via narrative continuity
# regardless of how far apart in time they are -- pushing the model toward
# temporally-distant-but-still-thematically-linked facts, if anything, may
# have made this WORSE, not better. This suggests the N=3+ collapse may be
# closer to a structural property of Gate MH's necessity check (or its
# calibration) than a fixable prompt-wording problem -- see program.md
# 2026-09-12 for the full writeup and the resulting shift in investigation
# from "reword the search/compose prompt" to "audit Gate MH's necessity
# ablation methodology itself" (do NOT attempt a third reword of this
# specific instruction without new evidence pointing at wording, not gate
# calibration, as the bottleneck).
# 2026-09-16: MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH and MULTIHOP_COMPOSE_FINAL
# used to be two separate messages, selected by sglang_rollout.py based on a
# hard search-turn count (first search -> this one, forcing exactly one more
# search; second search -> the other, forbidding any further search) and
# backed by request-local guided decoding that made each choice the only
# legal completion. Both the count-based branching and the grammar are
# removed per explicit user direction ("i dont want any enforcing across the
# whole project!!") -- see sglang_rollout.py's module-level comment for the
# training-stability evidence this was tied to. Replaced with ONE message,
# injected after every real search result regardless of how many the model
# has already made, that presents search-again vs finalize as a genuine
# choice the model makes for itself -- the same way the solver already
# decides this every turn. See program.md 2026-09-16.
MULTIHOP_COMPOSE_AFTER_SEARCH = (
    "You now have a real search result, usually a dozen or more hits of which few "
    "qualify. THINK it through before you act: go through the hits one by one, note "
    "which ids state a genuinely DIFFERENT, SPECIFIC instance of your category "
    "(id -> the short item it gives), and why each of the others does not qualify "
    "(another speaker, a plan, gear, a photo caption, the same instance restated, "
    "topic only). Then decide for yourself what to do next -- nothing forces "
    "either choice:\n"
    "(a) If you genuinely think there could be another distinct instance "
    "in the same narrow category, issue one more <search>query</search> "
    "using a genuinely different angle from your last query (broaden or "
    "narrow the category, or search a different aspect). Only do this if "
    "you actually expect it to find something new, not as a formality.\n"
    "(b) If you already have what you need -- or two real searches have "
    "already turned up nothing further -- finalize now instead.\n\n"
    "To finalize, after your thinking respond with ONLY the final JSON object -- exactly the "
    "three fields question, answer, and evidence_ids, no other text. Cite "
    "YOUR CURRENT-SESSION cN id (the same one you silently chose and committed to "
    "before your first search -- never a different current id, never "
    "omitted) PLUS every historical mN id actually returned by search that "
    "states a genuinely DIFFERENT, SPECIFIC instance of the same narrow "
    "category about the same person -- at least one historical id, with NO "
    "fixed maximum: if your searches turned up two distinct instances, cite "
    "two; if they turned up four or five genuinely distinct instances, cite "
    "all of them. Never cite two ids for the same instance restated in "
    "different words, and never cite an id whose content only shares the "
    "general topic without being its own distinct occurrence. Each cited id "
    "must be independently necessary -- removing any single one of them "
    "must make its own specific item unknowable from the rest. Write "
    "the question the way a person would naturally ask about the category "
    "(for example \"Where has Dana gone camping?\"), in the person's world "
    "only: never mention that some facts are from the current or an earlier "
    "session or conversation, never count or enumerate the cited instances "
    "in the question, and never describe the retrieval path. The answer is "
    "still bounded to what your searches actually found -- never a claim "
    "that no further instance exists anywhere in their full history. If no "
    "such connection exists, use empty strings for question and answer and "
    "an empty list for evidence_ids. The answer must contain exactly one "
    "distinct item per cited id, in the same order as the ids. The answer "
    "field itself is always ONE string -- join multiple items with commas "
    "inside that one string, never a JSON array/list of strings, and never "
    "mix in an item from a different category just because it happened to "
    "come up in the same result. State each item as a fact about the "
    "person, not by pasting their own first-person wording verbatim. Each "
    "item must be the SPECIFIC literal detail the cited span states -- a "
    "topic label like \"dance studio\" or \"online store\" is not itself an "
    "answer item unless that exact phrase is the specific value (for "
    "example, the cited turn's real content is \"still searching for a "
    "place to open my dance studio\": the item is that search, not the bare "
    "words \"dance studio\"). Each item is a SHORT name of one instance "
    "(usually 1-4 words: a place, activity, event, person or thing), never a "
    "sentence and never a description of a photo; do not turn a "
    "\"[shared photo: ...]\" caption into items, and never repeat an item. The "
    "list is finished as soon as every cited id has its one item -- close the "
    "JSON right there. Every item in your answer must come from "
    "either your chosen current fact or a historical result actually "
    "returned by search -- do not add a detail that neither of those "
    "literally contains. If you search again instead, your only action in "
    "this turn is the <search>query</search> call -- do not draft the "
    "question or answer yet."
)

# 2026-09-11: injected after the SECOND real <information> result (i.e.
# the model used its one allowed follow-up search). No further search is
# offered -- this is a hard stop, communicated directly rather than left
# to the model to infer from a turn budget it cannot see.
#
# 2026-09-12: relaxed from a hardcoded "exactly two ids" pair to "at least
# one historical id, no fixed maximum" per explicit user direction ("i dont
# want Citation count!! ... what if we need 4,5 evidence for one
# question!!"). This is a citation-COUNT change only, independent of the
# separate 2-search cap (MULTIHOP_SEARCH_ACTION_REGEX in sglang_rollout.py,
# unchanged) -- a single search can already return several genuinely
# distinct instances at once (topk=8), so this alone can realize richer
# aggregation without touching search count. Structurally unblocked before
# this change too: min_evidence_ids("multi_hop")==2 was always a FLOOR, and
# MULTIHOP_FINAL_JSON_SCHEMA has no maxItems on evidence_ids -- "exactly
# two" was only ever a prompt instruction the model reliably followed, so
# relaxing it is a pure prompt change. The one property kept unchanged is
# the reason this whole family of fixes verifies cleanly under Gate A: the
# claim stays "these are the distinct instances my searches actually
# found," never "this is the complete set that exists" -- that is what
# lets Gate A's evidence-scoped solver-reproduction check stay valid at
# N=4-5 exactly as it did at N=2 (see program.md 2026-09-12 for the full
# explanation of why an EXHAUSTIVENESS claim, unlike this one, breaks Gate
# A structurally). See program.md 2026-09-12.
#
# 2026-09-12 (later): a "one turn = one instance" clause was added here
# targeting the same-utterance-splitting pattern, then REMOVED after real
# v35a/b/c data (3 seeds, pooled n=368) showed zero measurable effect on
# the targeted pattern and flat REAL YIELD (13.9% pooled, matching the
# pre-fix baseline). Judgment call: a clearly-worded, correctly-targeted
# rule with no measured effect on an already-522-word message is dilution,
# not a rule to keep "just in case" -- removed rather than stacked on. The
# replacement fix targets the search step instead, see
# MULTIHOP_COMPOSE_AFTER_SEARCH above.
#
# 2026-09-16: this used to be a separate MULTIHOP_COMPOSE_FINAL message,
# selected only once a hard search-count reached its cap. Merged into
# MULTIHOP_COMPOSE_AFTER_SEARCH above (offered as the finalize option
# every time, not a forced final state) -- see that constant's own
# 2026-09-16 comment and sglang_rollout.py's module-level comment.


def multihop_search_interface_contract() -> str:
    """Return only the tool/output protocol; never expose training rewards."""
    return (
        "\n\nInterface contract: use at least one complete, well-formed "
        "<search>...</search> call before finalizing -- a question answerable "
        "from the current session alone is not multi-hop and should be "
        "abstained on. Respond with exactly one final JSON object and no "
        "other fields once ready."
    )


# 2026-09-11: replaces the old Nia/violin BRIDGE demo (removed along with
# the rest of the BRIDGE apparatus in this AGGREGATE-only build). Reading
# the real LoCoMo reference dataset (data/raw/locomo10.json, category 1)
# showed the actual dominant multi-hop shape is aggregation across several
# distinct historical mentions of one recurring category ("Where has
# Melanie camped? -> beach, mountains, forest", 3 spans), not a bridge --
# which was ~1/29 of the real examples inspected. This demo shows: (a) a
# single, short SEARCH-state turn (no drafted question, no guessed
# answer), (b) a discovery search returning TWO usable results at once,
# (c) a genuine second, differently-phrased coverage search (confirming
# nothing further exists) before finalizing, matching the mandatory-
# coverage discipline in MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH above, (d)
# citing every genuinely distinct instance actually found (2026-09-12:
# citation count relaxed from a hardcoded pair to "at least one, no fixed
# maximum" per explicit user direction -- this demo now cites all three
# real, distinct instances found across both searches, matching the real
# LoCoMo aggregation shape noted above instead of artificially discarding
# a genuine third instance).
# 2026-09-21: the examples below are rebuilt to match LIVE transcripts. The old
# ones (2026-09-09..16) differed from reality in ways measured on 768 real
# multi-hop rollouts: (1) they showed TWO searches, the second returning
# "no results" -- real rollouts make one search in 757/768 and dense retrieval
# always returns the top-k, so "no results" never occurs; (2) each search
# returned 1-2 results and the example cited ALL of them, while a real search
# returns 12-16 results (mean 15.7) of which few qualify -- consistent with real
# outputs that cite 15-16 ids or repeat ids in `evidence_ids`; (3) thinking: the
# prompt ended with /no_think, so 98.7% of real trajectories had EMPTY think
# blocks -- no reasoning about which of ~16 hits qualify before writing the
# JSON. Thinking is now ON (user direction 2026-09-21: never /no_think); nothing
# enforces it (no grammar, no reward term) -- the examples and the post-search
# message invite it. The transcript shape is copied from a real raw_response
# (think, search, <information> list, assistant turn, think, JSON).
# The "assistant" word that appears in decoded logs after </information> is the
# role header <|im_start|>assistant (a special token stripped at decode time); the
# model is fed that header, but it is not text, so the example must not show it.
_DEMO_AFTER_INFORMATION = "\n\n"


def _demo_think(text: str) -> str:
    return "<think>\n" + text.strip() + "\n</think>\n\n"


def _demo_results(rows, query: str) -> str:
    """Render a demo search exactly like a live <information> block (the whole tool object)."""
    payload = {
        "result": [
            {"id": i, "fact": fact, "recorded_at": [ts], "history": []}
            for i, fact, ts in rows
        ],
        "search_calls_remaining": 2,
        "queries_executed": [query],
    }
    return "<information>\n" + json.dumps(payload) + "</information>"


def _demo_transcript(
    session: str, think_before: str, query: str, rows, think_after: str,
    final_json: str,
) -> str:
    return (
        session + "\n\n"
        + _demo_think(think_before)
        + "<search>" + query + "</search>"
        + _demo_results(rows, query)
        + _DEMO_AFTER_INFORMATION
        + _demo_think(think_after)
        + final_json
    )


MULTIHOP_SEARCH_DEMO_USER = (
    "CURRENT SESSION (choose one concrete current fact to investigate):\n"
    "[c1 | timestamp=19 February 2024] Dana: Just got back from another "
    "camping trip -- pitched our tent right by the lake this time, so "
    "peaceful.\n"
    "[c2 | timestamp=19 February 2024] Dana: Can't wait to plan the next "
    "one already.\n\n"
    "Choose one answer-bearing current fact, then search for a distinct "
    "earlier instance in the same narrow category."
)
# Twelve hits, ranked by similarity: only m58 and m61 each state a DIFFERENT
# camping trip. The rest are the usual near-misses (same topic but no trip,
# another speaker, gear, a plan, a photo caption of a hike, unrelated chatter).
MULTIHOP_SEARCH_DEMO_ROWS = [
    ("m92", "Dana: Tried a new recipe for campfire chili at home, turned out great.", "20 January 2024"),
    ("m58", "Dana: We hiked up into the mountains this weekend and camped near the summit -- incredible views.", "3 September 2023"),
    ("m14", "Odile: We should plan a camping weekend soon, Dana!", "2 December 2023"),
    ("m21", "Dana: Picked up a new sleeping bag online, hoping to use it this spring.", "15 January 2024"),
    ("m85", "Dana: Can't decide between a kayak and a canoe for the lake next summer.", "30 January 2024"),
    ("m61", "Dana: Set up camp in the forest behind my cousin's place, way more bugs than I expected!", "11 November 2023"),
    ("m33", "Dana: Sharing a pic from the trail. [shared photo: a wooden sign that says Riverside Trail]", "6 October 2023"),
    ("m70", "Dana: Started a book about survival skills, super interesting so far.", "12 December 2023"),
    ("m77", "Odile: Thanks for the trail recommendation, Dana, I'll check it out.", "7 October 2023"),
    ("m9", "Dana: Work has been slammed this quarter, barely any time to breathe.", "8 January 2024"),
    ("m44", "Dana: Weekend was all errands and laundry, nothing exciting.", "25 November 2023"),
    ("m52", "Dana: My cousin's birthday dinner was so fun, the whole family came over.", "10 November 2023"),
]
MULTIHOP_SEARCH_DEMO_THINK_BEFORE = (
    "I will use c1 (Dana camped by the lake). The category is the places Dana has "
    "gone camping, so I will search for other camping trips."
)
MULTIHOP_SEARCH_DEMO_THINK_AFTER = (
    "Going through the hits. m92: campfire chili made at home, not a trip. m58: "
    "camped near a mountain summit, a different trip -> mountains. m14: Odile "
    "suggesting a trip, not Dana's trip. m21: a sleeping bag, gear. m85: a kayak "
    "vs canoe plan, not a trip. m61: camped in the forest behind her cousin's "
    "place, a different trip -> forest. m33: a photo caption of a hiking sign, "
    "hiking not camping. m70, m77, m9, m44, m52: unrelated. Only m58 and m61 are "
    "distinct camping trips besides c1 (lake). I will cite c1, m58 and m61 once "
    "each and stop there."
)
MULTIHOP_SEARCH_DEMO_ASSISTANT_QUERY = "<search>Dana camping trip location</search>"
MULTIHOP_SEARCH_DEMO_ASSISTANT_ANSWER = (
    '{"question":"Where has Dana gone camping?","answer":"lake, mountains, forest",'
    '"evidence_ids":["c1","m58","m61"]}'
)

MULTIHOP_SEARCH_DEMO2_USER = (
    "CURRENT SESSION (choose one concrete current fact to investigate):\n"
    "[c1 | timestamp=2 June 2023] Priya: I made a new vase this week -- "
    "really getting into pottery lately.\n"
    "[c2 | timestamp=2 June 2023] Priya: It's been such a relaxing way to "
    "spend my evenings.\n\n"
    "Choose one answer-bearing current fact, then search for a distinct "
    "earlier instance in the same narrow category."
)
# Twelve hits and NONE is an earlier instance of making pottery: interest,
# someone else's suggestion, a documentary, unrelated chatter. Abstaining is right.
MULTIHOP_SEARCH_DEMO2_ROWS = [
    ("m17", "Priya: Work's been slow this month, could use a change of pace.", "14 August 2022"),
    ("m30", "Priya: I love the look of hand-thrown mugs, saw some beautiful ones at the market.", "3 September 2022"),
    ("m41", "Marek: Priya, you should try a pottery class sometime!", "20 October 2022"),
    ("m52", "Priya: Watched a documentary about ceramics last night, fascinating history.", "5 November 2022"),
    ("m63", "Priya: Been trying to find a hobby that helps me unwind after work.", "12 December 2022"),
    ("m74", "Priya: My sister just started painting classes, she loves them.", "9 January 2023"),
    ("m85", "Priya: Bought a new lamp for the living room, it looks great.", "2 February 2023"),
    ("m96", "Priya: Not much going on, just work and errands this week.", "14 March 2023"),
    ("m108", "Priya: The garden is finally blooming, so relaxing to sit out there.", "1 April 2023"),
    ("m119", "Marek: Sounds like you'd enjoy a craft fair, Priya.", "18 April 2023"),
    ("m130", "Priya: Thinking about signing up for a yoga class soon.", "2 May 2023"),
    ("m141", "Priya: Made dinner with my mom, it was a lovely evening.", "21 May 2023"),
]
MULTIHOP_SEARCH_DEMO2_THINK_BEFORE = (
    "I will use c1 (Priya made a vase). The category is earlier times Priya made "
    "pottery, so I will search for that."
)
MULTIHOP_SEARCH_DEMO2_THINK_AFTER = (
    "Going through the hits. m30: she admires hand-thrown mugs, an interest and "
    "not a time she made pottery. m41: Marek suggests a class, not her own instance. "
    "m52: a documentary about ceramics, topic only. m74: her sister's painting. "
    "The rest are unrelated chatter. None is a distinct earlier instance of "
    "Priya making pottery, so there is no genuine connection and I will abstain."
)
MULTIHOP_SEARCH_DEMO2_ASSISTANT_QUERY = "<search>Priya pottery ceramics hobby</search>"
MULTIHOP_SEARCH_DEMO2_ASSISTANT_ABSTAIN = (
    '{"question":"","answer":"","evidence_ids":[]}'
)

MULTIHOP_SEARCH_INCONTEXT_EXAMPLES = (
    "TEACHING EXAMPLES -- read this section as instructional material, not as "
    "something that already happened in this conversation or as a record you "
    "are continuing. These two fictional, unrelated example transcripts show "
    "exactly what a real attempt looks like: you receive the current session, "
    "you think briefly and make ONE search, the search returns about a dozen or "
    "more results, you think through which of them qualify, and you then write "
    "the final JSON. Most returned results do NOT qualify "
    "-- they share the topic but are not a distinct instance of it (another "
    "speaker, a plan, gear, a photo caption, unrelated chatter) -- so you cite "
    "only the few that genuinely qualify, each id once, never everything "
    "returned. Both examples end successfully and both demonstrate CORRECT "
    "behavior -- Example 1 (a real connection found) and Example 2 (honest "
    "abstention because no result is a distinct earlier instance) are equally "
    "good outcomes. Your own live task below requires you to actually call the "
    "search tool yourself; reading these examples is not a substitute for "
    "searching. Never reuse their person names, events, query text, or ids in "
    "your own answer; those belong only to these fictional examples.\n\n"
    "EXAMPLE 1 -- 12 results returned, 2 qualify:\n"
    + _demo_transcript(
        MULTIHOP_SEARCH_DEMO_USER, MULTIHOP_SEARCH_DEMO_THINK_BEFORE,
        "Dana camping trip location", MULTIHOP_SEARCH_DEMO_ROWS,
        MULTIHOP_SEARCH_DEMO_THINK_AFTER, MULTIHOP_SEARCH_DEMO_ASSISTANT_ANSWER,
    ) + "\n\n"
    "EXAMPLE 2 -- 12 results returned, none qualifies, so abstain:\n"
    + _demo_transcript(
        MULTIHOP_SEARCH_DEMO2_USER, MULTIHOP_SEARCH_DEMO2_THINK_BEFORE,
        "Priya pottery ceramics hobby", MULTIHOP_SEARCH_DEMO2_ROWS,
        MULTIHOP_SEARCH_DEMO2_THINK_AFTER, MULTIHOP_SEARCH_DEMO2_ASSISTANT_ABSTAIN,
    )
    + "\n\nEnd of teaching examples -- those were illustrations, not real prior "
    "turns. Everything below is your own real, live task: search first, the "
    "same way the examples above did."
)


def multihop_search_messages(system_prompt: str, task_prompt: str) -> List[dict]:
    """Search-task chat: system (rules + in-context text examples) + one live task turn.

    See MULTIHOP_SEARCH_INCONTEXT_EXAMPLES's 2026-09-16 comment for why this
    is 2 messages now, not 18. Two example endings remain, as plain text:
    demo 1 (Dana, AGGREGATE) shows the success path including a genuine
    second coverage search; demo 2 (Priya) shows honest abstention after
    two real searches connect to nothing.
    """
    live_rules = (
        "LIVE-TASK BOUNDARY: the examples are unrelated. Never reuse their "
        "people, events, query text, or ids. Every live id must come from the "
        "current-session data or a real <information> result for that task. "
        "Form queries only from live data and live search results. A grounded "
        "connection and an honest abstention are both valid outcomes."
    )
    return [
        {
            "role": "system",
            "content": system_prompt
            + "\n\nPOST-SEARCH RULES (apply only after a real search result):\n"
            + MULTIHOP_COMPOSE_AFTER_SEARCH
            + "\n\n" + MULTIHOP_SEARCH_INCONTEXT_EXAMPLES
            + "\n\n" + live_rules
            + "\n\n" + _MULTIHOP_SEARCH_FIRST_REMINDER,
        },
        {"role": "user", "content": task_prompt},
    ]


def build_multihop_search_row(
    window_id: str, stream_id: str, index: int,
    current_pool_text: str, episode_id: str,
    anchor_label: "str | None" = None,
) -> dict:
    """RLHFDataset-compatible row for one multi-turn multi-hop proposer prompt.

    Sibling to live_proposer.build_proposer_row, which multi-hop no longer
    uses: that function hard-requires spans/context_spans up front, which do
    not exist for multi-hop until AFTER generation now (evidence is
    discovered live via search, then reconstructed post-hoc -- see
    memsp_ray_trainer.py's _propose_questions).

    2026-09-30: ``anchor_label`` names the slot's ASSIGNED CURRENT TURN (cN),
    dealt by live_proposer.assign_focus_windows so a dialog's slots start from
    different current facts. It is a preference stated in the task message
    (the model may move to the nearest fact-bearing turn), never a contract:
    nothing is rejected for citing a different current id.

    2026-09-12: real v30a+v30b data showed free choice let the model skip
    committing to any current fact at all (28/38 cross_time_source_contract
    failures cited zero cN ids), not just occasionally pick a bad one. A
    harness-assigned-anchor fix was tried and explicitly rejected by the
    user for reintroducing an unnecessary hard rule; the real root cause,
    per direct inspection of the raw response bytes, is that
    MULTIHOP_SEARCH_ACTION_REGEX (sglang_rollout.py) gave the model no room
    for a <think> block before its forced first <search> call, so whichever
    current fact it silently picked was never written down anywhere it
    could refer back to. Fixed at that root: the regex now allows one short
    capped <think> before the search tag, and MULTIHOP_SEARCH_TEMPLATE asks
    the model to explicitly name its chosen current id there. Free choice of
    WHICH current turn to use is kept -- only the choice's visibility
    changed. See program.md 2026-09-12.

    Training rewards are deliberately absent from every model-visible message.
    """
    # Everything constant (never varies row to row) lives in the system
    # message; the task message carries only this dialog's actual data --
    # see MULTIHOP_SEARCH_STATIC_RULES's 2026-09-16 comment above.
    system_prompt = (
        MULTIHOP_SEARCH_SYSTEM + "\n\n"
        + MULTIHOP_SEARCH_STATIC_RULES.format(qtype_rules=MULTIHOP_LIVE_SEARCH_TYPE_RULES)
        + "\n\n" + multihop_search_interface_contract()
    )
    prompt = MULTIHOP_SEARCH_TASK_TEMPLATE.format(
        current_pool=current_pool_text,
        anchor=f"[{anchor_label}]" if anchor_label else "(any)",
    )
    return {
        "data_source": "memsp_proposer",
        "prompt": multihop_search_messages(system_prompt, prompt),
        "ability": "question-proposing",
        "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
        "extra_info": {
            "index": index,
            "window_id": window_id,
            "stream_id": stream_id,
            "qtype": "multi_hop",
            "composition_mode": "evidence_driven",
            "required_evidence_ids": [],
            "need_tools_kwargs": True,
            "tools_kwargs": {"search": {"create_kwargs": {
                "episode_id": episode_id,
                "bound_qtype": "multi_hop",
                # 2026-09-13: role-specific marker, distinct from bound_qtype.
                # bound_qtype=="multi_hop" is NOT proposer-exclusive -- a
                # solver row answering a multi_hop-labeled gold question sets
                # the same value (memsp_ray_trainer.py, bound_qtype=q["qtype"])
                # for its own per-qtype retrieval sizing. sglang_rollout.py's
                # unconditional-compose-message state machine used to key off
                # bound_qtype alone, so every solver validation/training row
                # for a multi_hop gold question was silently hijacked into
                # this proposer's own MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH /
                # MULTIHOP_COMPOSE_FINAL flow, producing a proposer-shaped
                # {"question":...,"answer":...,"evidence_ids":[...]} JSON
                # instead of the solver's own <answer>...</answer> contract --
                # 100% contract-invalid, hence val_f1_multi_hop pinned at 0.0
                # in every run since this mechanism was introduced 2026-09-11.
                # This flag is set ONLY here (never by the solver's own row
                # construction) so sglang_rollout.py can check it instead.
                # See program.md 2026-09-13.
                "multihop_proposer_search": True,
            }}},
        },
    }
