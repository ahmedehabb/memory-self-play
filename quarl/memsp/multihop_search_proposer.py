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


MULTIHOP_SEARCH_SYSTEM = (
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
MULTIHOP_SEARCH_TEMPLATE = (
    "CURRENT SESSION (every labeled turn is available; choose exactly ONE "
    "concrete, answer-bearing fact as the current side of your pair):\n"
    "{current_pool}\n\n"
    "Choose a turn that states a specific fact about its speaker, then search "
    "for ONE genuinely distinct earlier instance in the same narrow category "
    "about that same person. A greeting, question, encouragement, or vague "
    "reaction is context rather than an answer-bearing fact. Your final pair "
    "may use any ONE suitable current id above; no id is pre-assigned. "
    "Before searching, think briefly and name the exact current id you are "
    "using and its content in one short sentence -- this is the ONLY fact "
    "your final pair's current side may cite; you commit to it now and cite "
    "that same id later, not a different one you notice afterward.\n\n"
    "A date difference between two turns inside the CURRENT SESSION block "
    "above is never a real historical connection -- that whole block was "
    "handed to you at once, not searched, no matter what timestamps its "
    "own turns carry. The ONLY source of a genuine earlier fact is a real "
    "<information> result you get back after actually searching.\n\n"
    "Your ONLY next action is one <search>query</search> call, "
    "in your own words, naming the CATEGORY rather than today's specific "
    "detail -- for example <search>Dana camping trip location</search>, "
    "not <search>Dana lake trip</search>. Never write a sentence like "
    "\"if the search finds...\", \"let's say the search returns...\", or "
    "name a specific plausible-sounding answer before you have read a "
    "real result back -- that is guessing, not finding, and makes the "
    "whole attempt invalid no matter how confident it sounds or how "
    "well-known the guess is. Do not draft a question yet. Do not decide "
    "an answer yet. Your first action, right now, is the search call and "
    "nothing else.\n\n"
    "{qtype_rules}\n\n"
    + PROPOSER_OUTPUT_RULES_LIVE_SEARCH
    + "\n\n{prior_attempts}"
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
MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH = (
    "Issue exactly ONE more search now. Use a genuinely different query "
    "from the first: broaden or narrow the recurring category, or search "
    "a different angle that could reveal an additional instance. Do not "
    "draft the question or answer yet. Your only action in this turn is "
    "the second <search>query</search> call."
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
# MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH above.
MULTIHOP_COMPOSE_FINAL = (
    "This was your last search -- do not search again. Respond now with "
    "ONLY the final JSON object -- exactly the three fields question, "
    "answer, and evidence_ids, no other text. Cite YOUR CURRENT-SESSION cN "
    "id (the same one you named and committed to before your first search "
    "-- never a different current id, never omitted) PLUS every historical "
    "mN id actually returned by search that states a genuinely DIFFERENT, "
    "SPECIFIC instance of the same narrow category about the same person "
    "-- at least one historical id, with NO fixed maximum: if your "
    "searches turned up two distinct instances, cite two; if they turned "
    "up four or five genuinely distinct instances, cite all of them. Never "
    "cite two ids for the same instance restated in different words, and "
    "never cite an id whose content only shares the general topic without "
    "being its own distinct occurrence. Each cited id must be "
    "independently necessary -- removing any single one of them must make "
    "its own specific item unknowable from the rest. Ask specifically for "
    "the instances you are actually citing, not broadly for everything the "
    "person has ever done or mentioned -- this is still a bounded claim "
    "(what your searches actually found), never a claim that no further "
    "instance exists anywhere in their full history. If no such connection "
    "exists, use empty strings for question and answer and an empty list "
    "for evidence_ids. The answer must contain exactly one distinct item "
    "per cited id, in the same order as the ids. "
    "The answer field itself is always ONE "
    "string -- join multiple items with commas inside that one string, "
    "never a JSON array/list of strings, and never mix in an item from "
    "a different category just because it happened to come up in the "
    "same result. State each item as a fact about the person, not by "
    "pasting their own first-person wording verbatim. Each item must be "
    "the SPECIFIC literal detail the cited span states -- a topic label "
    "like \"dance studio\" or \"online store\" is not itself an answer "
    "item unless that exact phrase is the specific value (for example, "
    "the cited turn's real content is \"still searching for a place to "
    "open my dance studio\": the item is that search, not the bare words "
    "\"dance studio\"). Every item in your answer must come from either "
    "your chosen current fact or a historical result actually returned by "
    "search -- "
    "do not add a detail that neither of those literally contains."
)


def multihop_search_reward_contract() -> str:
    """Mirrors _solver_reward_contract's shape for the new search-integrated prompt."""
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
MULTIHOP_SEARCH_DEMO_ASSISTANT_QUERY = (
    "<think>Using [c1] -- Dana's lake camping trip -- as my current fact; "
    "this names a specific instance of something people usually do more "
    "than once. Worth searching for the category, not today's specific "
    "detail.</think>"
    "<search>Dana camping trip location</search>"
)
# 2026-09-09: the demo's tool-result ids were originally "demo-m4"/"demo-m5"
# -- prefixed so they could never collide with a real per-dialog id. This
# backfired: real trajectories showed the model copying "demo-mN" LITERALLY
# into its own evidence_ids as if that prefix were part of the citation
# syntax, not an artifact of this one unrelated example -- 24/176 real
# multi_hop candidates across three concurrent runs (13.6%) cited a
# "demo-"-prefixed id. Real per-dialog ids are always freshly assigned
# every dialog (m1..mJ, then mJ+1..) with no relationship to this demo's
# own numbering, so an ordinary large mN (m58/m61) is exactly as
# collision-safe and does not look like a reusable template.
MULTIHOP_SEARCH_DEMO_TOOL = json.dumps({
    "result": [
        {
            "id": "m58",
            "fact": "Dana: We hiked up into the mountains this weekend and camped near the summit -- incredible views.",
            "timestamps": ["3 September 2023"],
            "history": [],
        },
        {
            "id": "m61",
            "fact": "Dana: Set up camp in the forest behind my cousin's place, way more bugs than I expected!",
            "timestamps": ["11 November 2023"],
            "history": [],
        },
    ]
})
MULTIHOP_SEARCH_DEMO_ASSISTANT_FOLLOWUP = (
    "<think>Two real camping locations so far, but one search result is "
    "never proof there isn't a third -- searching once more, differently "
    "phrased, to check coverage before finalizing.</think>"
    "<search>Dana outdoor trip weekend getaway</search>"
)
MULTIHOP_SEARCH_DEMO_TOOL_2 = json.dumps({"result": "no results"})
MULTIHOP_SEARCH_DEMO_ASSISTANT_ANSWER = (
    "<think>The current lake trip (c1), the mountain trip (m58), and the "
    "forest trip (m61) are three genuinely distinct locations in the same "
    "narrow category about Dana -- each id uniquely supplies one answer "
    "item, none restates another. All three are cited; there is no fixed "
    "maximum, only what the searches actually found.</think>"
    '{"question":"Which camping locations did Dana describe in her current '
    'trip and two earlier getaways?","answer":"lake, mountains, forest",'
    '"evidence_ids":["c1","m58","m61"]}'
)

# 2026-09-09: this whole demo, until now, showed exactly one trajectory
# shape -- search, refine, find something good, cite it -- and NEVER once
# showed abstention as a legitimate outcome. Written instructions describe
# abstention repeatedly, but the model had never been SHOWN it; an
# in-context example the model can imitate carries more behavioral weight
# than a written rule. Real data showed the model fabricating plausible-
# but-never-returned ids rather than abstaining after two genuinely
# unhelpful searches -- exactly the gap a success-only demo would produce.
# This second demo scenario shows the other legitimate ending: two real
# searches, neither connects, so it abstains.
MULTIHOP_SEARCH_DEMO2_USER = (
    "CURRENT SESSION (choose one concrete current fact to investigate):\n"
    "[c1 | timestamp=2 June 2023] Priya: I made a new vase this week -- "
    "really getting into pottery lately.\n"
    "[c2 | timestamp=2 June 2023] Priya: It's been such a relaxing way to "
    "spend my evenings.\n\n"
    "Choose one answer-bearing current fact, then search for a distinct "
    "earlier instance in the same narrow category."
)
MULTIHOP_SEARCH_DEMO2_ASSISTANT_QUERY = (
    "<think>Using [c1] -- Priya's new pottery interest -- as my current "
    "fact; worth checking whether she had any earlier hobby or craft "
    "interest this connects to.</think>"
    "<search>Priya hobby craft interest</search>"
)
MULTIHOP_SEARCH_DEMO2_TOOL = json.dumps({
    "result": [{
        "id": "m17",
        "fact": "Priya: Work's been slow this month, could use a change of pace.",
        "timestamps": ["14 August 2022"],
        "history": [],
    }]
})
MULTIHOP_SEARCH_DEMO2_ASSISTANT_FOLLOWUP = (
    "<think>That result is about her work pace, not a hobby or craft -- no "
    "connection to pottery here. Trying a more specific angle: did she "
    "mention a past creative outlet by name.</think>"
    "<search>Priya painting drawing craft hobby</search>"
)
MULTIHOP_SEARCH_DEMO2_TOOL_2 = json.dumps({"result": "no results"})
MULTIHOP_SEARCH_DEMO2_ASSISTANT_ABSTAIN = (
    "<think>Two genuinely different searches, neither returned anything "
    "about a hobby, craft, or creative outlet -- the first result was "
    "about work, the second found nothing at all. I do not have a real "
    "connection, only the current-session fact itself. Inventing an id "
    "that was never returned would be worse than saying so honestly, so I "
    "abstain.</think>"
    '{"question":"","answer":"","evidence_ids":[]}'
)


def multihop_search_messages(system_prompt: str, task_prompt: str) -> List[dict]:
    """Search-task chat history with two demonstrated trajectory endings.

    2026-09-11: AGGREGATE-only build -- the earlier third (Marcus/
    motorcycle, BRIDGE-shaped) demo is removed along with the rest of the
    BRIDGE apparatus; see the module docstring. Two demos remain: demo 1
    (Dana, AGGREGATE) shows the success path including a genuine second
    coverage search; demo 2 (Priya) shows the other legitimate ending,
    honest abstention after two real searches connect to nothing. Ordinary
    in-context learning: nothing here is appended to a generated
    trajectory, and neither the parser nor reward requires the
    demonstrated reasoning text. The live task remains the final user
    turn.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": MULTIHOP_SEARCH_DEMO_USER},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO_ASSISTANT_QUERY},
        {"role": "tool", "content": MULTIHOP_SEARCH_DEMO_TOOL},
        {"role": "user", "content": MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO_ASSISTANT_FOLLOWUP},
        {"role": "tool", "content": MULTIHOP_SEARCH_DEMO_TOOL_2},
        {"role": "user", "content": MULTIHOP_COMPOSE_FINAL},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO_ASSISTANT_ANSWER},
        {"role": "user", "content": MULTIHOP_SEARCH_DEMO2_USER},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO2_ASSISTANT_QUERY},
        {"role": "tool", "content": MULTIHOP_SEARCH_DEMO2_TOOL},
        {"role": "user", "content": MULTIHOP_COMPOSE_AFTER_FIRST_SEARCH},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO2_ASSISTANT_FOLLOWUP},
        {"role": "tool", "content": MULTIHOP_SEARCH_DEMO2_TOOL_2},
        {"role": "user", "content": MULTIHOP_COMPOSE_FINAL},
        {"role": "assistant", "content": MULTIHOP_SEARCH_DEMO2_ASSISTANT_ABSTAIN},
        {
            "role": "user",
            "content": (
                "LIVE TASK — the preceding demonstrations are unrelated. Never "
                "reuse their person names, events, query text, or ids (c1, c2, "
                "m58, m61, m17, ...) -- those ids belong only to those other "
                "conversations and citing any of them here is always wrong, "
                "never a valid placeholder. Every id you cite must be one "
                "you were actually shown below or actually returned inside "
                "an <information> block for THIS task. Form every live "
                "query only from the current session shown below or from "
                "evidence returned for this task. Both endings shown above "
                "are equally legitimate outcomes here too -- a real "
                "connection found by search, or genuine abstention when "
                "nothing connects -- decide which this task actually is; do "
                "not treat a populated answer as the only acceptable "
                "outcome.\n\n"
                + task_prompt
            ),
        },
    ]


def build_multihop_search_row(
    window_id: str, stream_id: str, index: int,
    current_pool_text: str, episode_id: str,
    reward_contract_text: str = "",
    prior_attempt_questions: "list[str] | None" = None,
) -> dict:
    """RLHFDataset-compatible row for one multi-turn multi-hop proposer prompt.

    Sibling to live_proposer.build_proposer_row, which multi-hop no longer
    uses: that function hard-requires spans/context_spans up front, which do
    not exist for multi-hop until AFTER generation now (evidence is
    discovered live via search, then reconstructed post-hoc -- see
    memsp_ray_trainer.py's _propose_questions).

    No current turn is pre-assigned. The model sees the raw current session
    and chooses one answer-bearing current fact as part of its first search
    action. This avoids forcing greetings, encouragement, or vague replies
    into the answer while keeping question generation grounded in raw
    session truth rather than writer memory.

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

    ``reward_contract_text`` is the trainer's generic, qtype-agnostic
    ``_qproposer_reward_contract()`` text. Every other qtype's row appends it
    to ``row["prompt"][1]["content"]`` after the fact (a plain 2-message
    prompt, so index 1 is the live task). This row's message list carries a
    few-shot demo first, so the live task sits at the END, not index 1 --
    appending is done here, inside the live task content, instead of via
    index-1 string concatenation at the call site.
    """
    prior_attempts = (
        "QUESTIONS ALREADY PROPOSED THIS ROUND (from independent earlier "
        "attempts against this same conversation): every turn and search "
        "result is still fully usable, but choose a genuinely different "
        "question from the ones below -- ask about a different fact, time, "
        "or relation, in your own words:\n"
        + "\n".join(f"- {q}" for q in prior_attempt_questions)
        if prior_attempt_questions else ""
    )
    prompt = MULTIHOP_SEARCH_TEMPLATE.format(
        qtype_rules=MULTIHOP_LIVE_SEARCH_TYPE_RULES,
        current_pool=current_pool_text,
        prior_attempts=prior_attempts,
    )
    prompt += multihop_search_reward_contract()
    prompt += reward_contract_text
    return {
        "data_source": "memsp_proposer",
        "prompt": multihop_search_messages(MULTIHOP_SEARCH_SYSTEM, prompt),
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
