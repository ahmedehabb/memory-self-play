"""MemSP stage-1 trainer: writer in the proposer slot, two-channel rewards (plan M4).

Fork of ssp_ray_trainer.py — do not edit that file in place. One policy, two
reward-attributed phases per step:

  writer phase   read dialog window -> emit memory entries under budget B
                 (questions absent from context: temporal firewall)
  commit         entries are written to the memory server per trajectory
                 (episode_id namespacing; commit freezes the store mechanically)
  sufficiency    current solver scores each provenance-selected (M, q_i)
                 in-context and thresholds mean answer reward -> c_i in {0,1}
  solver phase   N gated questions per dialog from the live self-play proposer;
                 solver answers from M alone
  rewards        writer: post-write answer/sufficiency utility and action-relative
                 memory-size change; solver: configured answer score on
                 sufficiency-passing (c_i=1) branches only
  updates        separate GRPO passes per role; groups fall out of `uid`:
                 writer group = rollouts of one dialog, solver group = one (M, q)

Attribution logging per question: {judge_pass, solver_correct} ->
write-failure / read-failure / success counts (the diagnosis dashboard).
"""

import copy
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import ray
import requests
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_response_mask, marked_timer
from quarl.memsp.batching import (
    align_question_groups,
    cluster_duplicate_pairs,
    last_active_role,
    select_diverse_questions,
    shuffle_solver_prompt_rows,
)
from quarl.memsp.locomo import (
    apply_locomo_qa_repairs,
    canonical_locomo_evidence_id,
)
from quarl.trainer.ppo.ssp_ray_trainer import SSPRayPPOTrainer
from quarl.memsp.scoring import (
    answer_reward_score,
    best_token_bleu,
    best_token_f1,
    best_span_token_f1,
    best_token_f1_canonical,
    containment_score,
    extract_answer,
    extract_returned_information_ids,
    extract_search_queries,
    mask_native_thinking,
    mutual_abstention,
    normalize_text,
    search_contract_valid,
    solver_search_evidence_valid,
    strict_text_equal,
    token_recall_in_texts,
)
from quarl.memsp.stage2_prompts import charged_text, validate_memory_state

import logging

logger = logging.getLogger(__name__)

OBSERVATION_RE = re.compile(r"<information>(.*?)</information>", re.DOTALL | re.IGNORECASE)

# An observation that carries no memory entry the solver had not already seen.
# The memory tool answers a repeated or already-covered query with one of these
# notices instead of entries, so the call consumed a generation turn and part of
# the search budget for nothing.
_EMPTY_OBSERVATION_MARKERS = (
    "no new results",
    "already searched",
    "near-duplicate",
    "budget exhausted",
    "no results",
    "invalid search query",
)


def _mean_or_zero(values: List[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _observation_is_empty(observation: str) -> bool:
    text = observation.strip().lower()
    if not text or text == "[]":
        return True
    return any(marker in text for marker in _EMPTY_OBSERVATION_MARKERS)


def accumulated_information_entries(response: str) -> List[dict]:
    """Collect unique memory entries from every successful search turn.

    This is intentionally a transport parser, not a retriever or answer
    heuristic.  It lets a clean, tool-less synthesis turn see exactly the
    evidence that the search trajectory already obtained, even when the
    search policy stopped with an empty native reasoning block.
    """
    entries: List[dict] = []
    seen_ids = set()
    for observation in OBSERVATION_RE.findall(response or ""):
        try:
            payload = json.loads(observation.strip())
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            entry_id = item.get("id")
            dedup_key = ("id", entry_id) if entry_id else (
                "content", json.dumps(item, ensure_ascii=False, sort_keys=True)
            )
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)
            entries.append(item)
    return entries


# 2026-09-15: Gate D's cross-step novelty check used to reject on token-
# Jaccard similarity, removed project-wide per explicit user direction ("I
# dont want any jaccard in the project ?? bec it has a lot of false
# positives") -- see that date's Gate D block. It has been exact-text-only
# since, which catches literal repeats but misses paraphrased near-
# duplicates (real data: "What event is depicted in the photo shared by
# Jon?" / "What event was the photo from?" / "What event was the photo Jon
# shared about?" -- four differently-worded questions about one photo, none
# byte-identical, all four counted as "distinct" questions). Per explicit
# user direction to use a genuine semantic check instead of a similarity
# THRESHOLD: this reuses the SAME solver-as-judge mechanism every other
# gate in this file already uses (writer_semantic_preservation_check is the
# closest existing template -- seed a synthetic single-fact episode, ask a
# classification question, read the raw response) rather than an embedding/
# token-overlap score. Deliberately a plain SAME/DIFFERENT classification,
# not a numeric similarity -- there is no threshold to misconfigure.
SEMANTIC_DUPLICATE_JUDGE_QUESTION = (
    "Does the SECOND question below ask for the exact same specific piece of "
    "information as the FIRST question (even if worded differently, such "
    "that answering it would just restate the same fact) -- or does it ask "
    "about a genuinely different event, detail, person, or time?\n\n"
    "FIRST question (already asked): {historical_question}\n"
    "FIRST question's answer: {historical_answer}\n\n"
    "SECOND question (proposed): {candidate_question}\n\n"
    "Answer with exactly one word: SAME if the second question asks for the "
    "same specific fact as the first, or DIFFERENT if it asks about "
    "something else. Give ONLY that one word, nothing else."
)


# 2026-09-21: rebuilt to match LIVE solver transcripts. Measured on 3423 real
# solver search trajectories: 89% make ONE search (the old example made two),
# the first search returns 18 hits on average (9-26; the old example returned 1
# and 2), and ~93% of <think> blocks -- before the search and before the answer
# -- were EMPTY, always in the skeleton "<think>\n</think>" that the old
# example used. The model copied the skeleton but not the content. Thinking is
# ON (user direction; nothing enforces it -- no grammar, no reward term); the
# example now shows real reasoning over a realistic hit list where only a few
# hits qualify. The people and facts are INVENTED and appear in no dataset.
SOLVER_SEARCH_DEMO_A_USER = (
    "Demonstration question: What is the name of Soren's dog? Search the memory "
    "store before answering."
)
SOLVER_SEARCH_DEMO_A_THINK_BEFORE = (
    "I need the name of Soren's dog, so I will search for it."
)
SOLVER_SEARCH_DEMO_A_QUERY = "<search>Soren dog name</search>"
SOLVER_SEARCH_DEMO_A_ROWS = [
    ("m190", "Soren bought a new leash for the dog", "19 June 2023", []),
    ("m301", "Soren took his dog Juniper to the park on Saturday", "12 May 2023", []),
    ("m212", "Soren's cousin has a dog named Bramble", "21 March 2023", []),
    ("m45", "Soren says the vet visit went fine", "3 July 2023", []),
    ("m77", "Soren wants to build a fence around the garden", "8 April 2023", []),
    ("m88", "Soren's dog Juniper chewed through a slipper", "2 June 2023", []),
    ("m130", "Soren is reading a book about trail running", "17 April 2023", []),
    ("m9", "Soren is thinking about getting a second dog someday", "30 August 2023", []),
    ("m204", "Soren's neighbour walks a large brown dog every morning", "6 May 2023", []),
    ("m52", "Soren repainted the garden shed", "27 September 2022", []),
    ("m19", "Soren watched a documentary about wolves", "14 November 2022", []),
    ("m141", "Soren's sister adopted a cat", "5 March 2023", []),
]
SOLVER_SEARCH_DEMO_A_THINK_AFTER = (
    "Going through the hits. m301 and m88 both name Soren's dog: Juniper. m212 is his "
    "cousin's dog Bramble, not his; m9 is only a thought about a second dog; m204 is a "
    "neighbour's dog. The rest are unrelated. One name is enough, so I can answer now."
)
SOLVER_SEARCH_DEMO_A_ANSWER = "<answer>Juniper</answer>"

# Example B: the FIRST search leaves a requested part unanswered, so a second,
# differently-worded search is genuinely needed (real solver trajectories: 11%
# make 2-4 searches). The return date is in the first hit list; the instruments
# are only in the second.
SOLVER_SEARCH_DEMO_B_USER = (
    "Demonstration question: When did Nia return from her retreat, and which "
    "instruments has she learned? Search the memory store before answering."
)
SOLVER_SEARCH_DEMO_B_THINK_BEFORE = (
    "The question has two parts: the retreat return date and Nia's instruments. I will "
    "start with the retreat return and then check what the hits cover."
)
SOLVER_SEARCH_DEMO_B_QUERY_1 = "<search>Nia retreat return</search>"
SOLVER_SEARCH_DEMO_B_ROWS_1 = [
    ("m212", "Nia is considering volunteering for local politics", "4 March 2024", []),
    ("m64", "Nia found a quiet cafe near the retreat centre", "17 December 2022", []),
    ("m18", "Nia booked a place at a retreat for December", "2 November 2022", []),
    ("m140", "Nia's sister Ilse started a pottery class", "9 February 2023", []),
    ("m87", "Nia returned from her retreat last Friday (16 December 2022)", "17 December 2022", []),
    ("m9", "Nia is planning a weekend hike with friends", "11 June 2023", []),
    ("m176", "Nia's laptop needs a new battery", "20 January 2024", []),
    ("m21", "Nia signed up for a cooking workshop in the spring", "2 March 2023", []),
    ("m118", "Nia enjoys listening to jazz on Sunday mornings", "13 August 2023", []),
    ("m52", "Nia repainted the spare room a light green", "27 September 2022", []),
    ("m195", "Nia is thinking about adopting a cat", "8 February 2024", []),
    ("m103", "Nia booked a dentist appointment for next month", "22 November 2023", []),
]
SOLVER_SEARCH_DEMO_B_THINK_MID = (
    "Going through the hits. m87 answers the first part: the original event-time "
    "expression is 'last Friday'; the parenthetical date is only its calendar aid and "
    "17 December 2022 is the recording time, so the anchored answer is 'the Friday before "
    "17 December 2022'. m18 is only the booking and m64 a cafe. None of the hits says "
    "which instruments Nia has learned (m118 is just listening to jazz). The second part "
    "is still unanswered, so I search for it specifically instead of answering from what "
    "I have."
)
SOLVER_SEARCH_DEMO_B_QUERY_2 = "<search>Nia instruments learned</search>"
SOLVER_SEARCH_DEMO_B_ROWS_2 = [
    ("m41", "Nia attended her niece's piano recital", "10 May 2023", []),
    ("m204", "Nia bought new headphones", "3 October 2023", []),
    ("m160", "Nia is thinking about learning guitar someday", "18 January 2024", []),
    ("m77", "Nia's cousin plays the drums in a band", "6 April 2023", []),
    ("m33", "Nia learned violin", "4 March 2024", [{
        "fact": "Nia learned piano", "status": "superseded", "recorded_at": ["2 January 2023"],
    }]),
    ("m118", "Nia enjoys listening to jazz on Sunday mornings", "13 August 2023", []),
    ("m150", "Nia went to a concert with her sister", "21 July 2023", []),
    ("m91", "Nia is tidying the bookshelf this weekend", "15 February 2024", []),
    ("m126", "Nia's phone screen cracked", "28 June 2023", []),
    ("m58", "Nia joined a neighbourhood book club", "9 October 2022", []),
    ("m12", "Nia is learning to bake sourdough", "23 January 2023", []),
    ("m184", "Nia thanked her teacher after class", "14 March 2023", []),
]
SOLVER_SEARCH_DEMO_B_THINK_AFTER = (
    "Going through the new hits. m33 answers the second part: current fact violin plus "
    "superseded history piano, both instruments she has learned. m160 is only a plan to "
    "learn guitar, m41 is watching a recital, m77 is her cousin's drums, so they are "
    "excluded; the rest are unrelated. Both parts are now covered -- the return date "
    "from the first search and the instruments from the second -- no further search is "
    "needed."
)
SOLVER_SEARCH_DEMO_B_ANSWER = (
    "<answer>the Friday before 17 December 2022; piano and violin</answer>"
)


# Example C (2026-10-01): relative-time ARITHMETIC and the later-restatement trap.
# Measured on c18 s10 validation: 51% of temporal misses had the fact in hand and
# still answered wrong ("two days ago" recorded 12 July -> "the day before 12 July";
# a merged restatement's recording date used as the event date).
SOLVER_SEARCH_DEMO_C_USER = (
    "Demonstration question: When did Tomas start lifting weights? Search the memory "
    "store before answering."
)
SOLVER_SEARCH_DEMO_C_THINK_BEFORE = (
    "One event, one date to find. I will search for Tomas starting weightlifting."
)
SOLVER_SEARCH_DEMO_C_QUERY = "<search>Tomas started lifting weights</search>"
SOLVER_SEARCH_DEMO_C_ROWS = [
    ("m77", "Tomas has been lifting weights and swimming for a while now", "4:10 pm on 21 November, 2023", []),
    ("m45", "Tomas started lifting weights two days ago", "9:00 am on 12 July, 2023", []),
    ("m102", "Tomas's brother Ivo runs a small gym", "3 March 2023", []),
    ("m13", "Tomas bought running shoes last Sunday", "20 May 2023", []),
    ("m88", "Tomas plans to try rock climbing next month", "2 September 2023", []),
    ("m61", "Tomas's knee hurt after a long hike", "17 August 2023", []),
    ("m29", "Tomas prefers morning workouts", "9 October 2023", []),
    ("m150", "Tomas's cousin started a yoga course", "1 February 2023", []),
]
SOLVER_SEARCH_DEMO_C_THINK_AFTER = (
    "Going through the hits. m45 states the event time: 'two days ago', recorded 12 July "
    "2023, so the start date is 12 July minus two days = 10 July 2023 -- a precise day, so I "
    "give the date, not 'the day before'. m77 restates that he lifts weights but gives no time; "
    "its recording date, 21 November, is when it was said, not when he started, so it does not "
    "change the answer. m102, m13, m88, m61, m29, m150 are about other things or other people."
)
SOLVER_SEARCH_DEMO_C_ANSWER = "<answer>10 July 2023</answer>"


def _solver_demo_information_block(rows) -> str:
    payload = [
        {"id": i, "fact": fact, "recorded_at": [ts], "history": hist}
        for i, fact, ts, hist in rows
    ]
    return "<information>\n" + json.dumps(payload) + "\n</information>"


def _solver_demo_think(text: str) -> str:
    return "<think>\n" + text.strip() + "\n</think>\n"


SOLVER_SEARCH_INCONTEXT_EXAMPLE = (
    "TEACHING EXAMPLES -- read this as instructional material, not as something "
    "that already happened in this conversation or as a record you are "
    "continuing. These three fictional demonstrations show what a real attempt "
    "looks like: you think briefly, make a search, the search returns many hits "
    "(often twenty or so) of which only a few bear on the question, you think "
    "through which hits answer which part and which do not, and then you answer. "
    "Usually one search is enough (Example 1). When the hits leave a requested "
    "part unanswered, search again with a differently worded query for that "
    "part, then combine what both searches found (Example 2). Your own live task "
    "below requires you to actually call the search tool yourself; reading these "
    "examples is not a substitute for searching. Never reuse their person names, "
    "events, or query text; they belong only to these fictional examples.\n\n"
    "EXAMPLE 1 -- one search covers the question:\n"
    + SOLVER_SEARCH_DEMO_A_USER + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_A_THINK_BEFORE)
    + SOLVER_SEARCH_DEMO_A_QUERY + "\n"
    + _solver_demo_information_block(SOLVER_SEARCH_DEMO_A_ROWS) + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_A_THINK_AFTER)
    + SOLVER_SEARCH_DEMO_A_ANSWER + "\n\n"
    "EXAMPLE 2 -- the first search leaves a part unanswered, so a second search is needed:\n"
    + SOLVER_SEARCH_DEMO_B_USER + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_B_THINK_BEFORE)
    + SOLVER_SEARCH_DEMO_B_QUERY_1 + "\n"
    + _solver_demo_information_block(SOLVER_SEARCH_DEMO_B_ROWS_1) + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_B_THINK_MID)
    + SOLVER_SEARCH_DEMO_B_QUERY_2 + "\n"
    + _solver_demo_information_block(SOLVER_SEARCH_DEMO_B_ROWS_2) + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_B_THINK_AFTER)
    + SOLVER_SEARCH_DEMO_B_ANSWER + "\n\n"
    "EXAMPLE 3 -- resolve a relative time by arithmetic from the version that states it:\n"
    + SOLVER_SEARCH_DEMO_C_USER + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_C_THINK_BEFORE)
    + SOLVER_SEARCH_DEMO_C_QUERY + "\n"
    + _solver_demo_information_block(SOLVER_SEARCH_DEMO_C_ROWS) + "\n"
    + _solver_demo_think(SOLVER_SEARCH_DEMO_C_THINK_AFTER)
    + SOLVER_SEARCH_DEMO_C_ANSWER
    + "\n\nEnd of teaching examples -- those were illustrations, not real "
    "prior turns. Everything below is your own real, live task: search "
    "first, the same way the examples above did."
)


SOLVER_FIXED_INCONTEXT_EXAMPLE = """FICTIONAL FIXED-MEMORY EXAMPLE
Input memory:
[demo-m1] Kira returned from a conference last Friday (16 December 2022) [recorded: 17 December 2022].
Input question:
<question_type>temporal</question_type>
When did Kira return from the conference?
Output:
<answer>the Friday before 17 December 2022</answer>
This example is unrelated to the live task. Never reuse its person, event, or memory id."""


def solver_search_messages(system_prompt: str, task_prompt: str) -> List[dict]:
    """Search-task chat: system (rules + in-context text example) + one live task turn.

    See SOLVER_SEARCH_INCONTEXT_EXAMPLE's 2026-09-16 comment for why this is
    2 messages now, not 7. Nothing here is appended to a generated
    trajectory, and neither the parser nor reward requires the demonstrated
    reasoning text.
    """
    live_boundary = (
        "LIVE-TASK BOUNDARY: the example is unrelated. Never reuse its person, "
        "events, or query text. Form every live query only from the live question "
        "or evidence returned for that question."
    )
    return [
        {
            "role": "system",
            "content": system_prompt + "\n\n" + SOLVER_SEARCH_INCONTEXT_EXAMPLE
            + "\n\n" + live_boundary,
        },
        {"role": "user", "content": task_prompt},
    ]


def unalias_repeated_dicts(batch, key: str) -> None:
    """Give every repeated row its own dict after ``DataProto.repeat``.

    ``DataProto.repeat`` uses ``np.repeat`` on object-dtype arrays, which copies
    *references*: all ``rollout_n`` copies of a prompt end up pointing at ONE
    dict. Any later per-rollout write (``extra[k]["solver_raw_f1_reward"] = ...``)
    then clobbers its siblings and the last write wins, so every per-rollout
    field silently collapses to one rollout's value.

    This corrupted `trajectories/*.jsonl` and `proposer_candidates/*.jsonl` for
    the entire pre-2026-08-03 ledger -- a rollout that answered the gold exactly
    was logged with a *different* rollout's F1. Training rewards were unaffected
    (they come from the numpy score arrays and ``acc``), but every offline
    analysis computed from those dumps was reading fabricated per-rollout values.

    See ANTIPATTERNS.md #5.
    """
    values = batch.non_tensor_batch.get(key)
    if values is None:
        return
    batch.non_tensor_batch[key] = np.array(
        [copy.deepcopy(v) if isinstance(v, dict) else v for v in values],
        dtype=object,
    )


def _useful_search_calls(response: str) -> int:
    """Search calls that actually returned at least one memory entry."""
    return sum(
        0 if _observation_is_empty(observation) else 1
        for observation in OBSERVATION_RE.findall(str(response))
    )


def _wasted_search_calls(response: str) -> int:
    """Search calls that cost a generation turn and returned no new entry."""
    return sum(
        1 if _observation_is_empty(observation) else 0
        for observation in OBSERVATION_RE.findall(str(response))
    )


def _hit_length_cap(
    token_count: int, max_new_tokens: int, margin: int = 2
) -> bool:
    """Flag responses that consumed essentially their full generation budget."""
    return int(token_count) >= max(0, int(max_new_tokens) - int(margin))


def _has_repetition_loop(
    text: str, max_period: int = 12, min_repeats: int = 4
) -> bool:
    """Detect an exact word-cycle repeated at the end of a response."""
    words = str(text).split()
    for period in range(1, max_period + 1):
        span = period * min_repeats
        if len(words) < span:
            continue
        tail = words[-span:]
        window = tail[:period]
        if all(
            tail[rep * period : (rep + 1) * period] == window
            for rep in range(min_repeats)
        ):
            return True
    return False


def _has_near_duplicate_query(response: str, threshold: float = 0.6) -> bool:
    """Did the solver spend a follow-up search on a reformulation of an earlier one?

    The solver prompt explicitly forbids this ("must be a genuinely different
    reformulation, not a near-duplicate"), so the rate is a direct read on
    whether that instruction is being followed. Measured at 54.5% on real
    ``w2_qprop32`` rollouts, with only 64.4% of second calls returning entries.
    """
    queries = [set(re.findall(r"\w+", q.lower())) for q in extract_search_queries(response)]
    for i in range(1, len(queries)):
        for j in range(i):
            union = queries[i] | queries[j]
            if union and len(queries[i] & queries[j]) / len(union) >= threshold:
                return True
    return False


def _answer_tokens_in_observations(response: str, gold: str) -> float:
    """Fraction of gold answer tokens present in what retrieval actually returned.

    Separates "never saw the evidence" from "saw it and answered wrong" -- the
    single most predictive split found in offline analysis (F1 0.58 when the
    evidence was retrieved versus 0.08 when it was not), and previously not
    logged at all.
    """
    from quarl.memsp.scoring import normalize_text

    gold_tokens = normalize_text(gold).split()
    if not gold_tokens:
        return 0.0
    seen = set(normalize_text(" ".join(OBSERVATION_RE.findall(str(response)))).split())
    return sum(1 for token in gold_tokens if token in seen) / len(gold_tokens)


def _is_well_formed_abstention(raw) -> bool:
    """True when the final JSON is a deliberate empty abstention (allowed).

    2026-09-29: only the LAST JSON object counts. The old whole-text search
    exempted hedged outputs -- an empty abstention object followed by a real
    question object (20 of 139 multi-hop parse failures in norules7ctl) --
    from the parse-failure penalty, so emitting two objects cost nothing.
    Proposer JSON objects are flat, so the last ``{`` starts the final one.
    """
    text = str(raw or "")
    start = text.rfind("{")
    final_object = text[start:] if start >= 0 else text
    return bool(re.search(r'"question"\s*:\s*""', final_object))


def _gate_answer_scores(prediction: str, gold: str, qtype: str) -> Tuple[float, float, str]:
    """Use the same dense token-F1 gate score for every question type.

    ``qtype`` remains in the signature because gate call sites carry it, but it
    intentionally does not select a date parser or any other type-specific
    equivalence rule. The second value is a compatibility alias consumed by
    existing gate records.
    """
    del qtype
    prediction = str(prediction or "").strip()
    gold = str(gold or "").strip()
    score = best_token_f1(prediction, [gold]) if prediction and gold else 0.0
    return score, score, "token_f1"


_CANDIDATE_VERDICT_RE = re.compile(r"^\s*(correct|incorrect)[.!]?\s*$", re.I)
_QUESTION_QUALITY_RE = re.compile(
    r"<verdict>\s*(valid|invalid)\s*</verdict>", re.I
)
_COMPOSITION_SCOPE_LINK_RE = re.compile(
    r"<scope_link>\s*(linked|not_linked)\s*</scope_link>", re.I
)
_COMPOSITION_RELATION_RE = re.compile(
    r"<relation>\s*(none|plan_to_outcome|state_progression|"
    r"explicit_same_event_update|explicit_causal_chain|"
    r"semantic_category_aggregation|explicit_entity_refinement|"
    r"semantic_relation)\s*</relation>",
    re.I,
)


def _parse_candidate_verdict(answer: Optional[str]) -> Optional[str]:
    """Parse the deliberately tiny candidate-verification answer contract.

    This parser does no semantic normalization.  Meaning is judged by the
    current solver policy from the supplied evidence; the only mechanical
    contract here is a single ``Correct``/``Incorrect`` label.  A malformed or
    missing label is inconclusive and must never become an automatic reject.
    """
    match = _CANDIDATE_VERDICT_RE.fullmatch(str(answer or ""))
    return match.group(1).lower() if match else None


def _parse_question_quality_verdict(response: Optional[str]) -> Optional[str]:
    """Read one external audit label, never a label copied inside reasoning.

    Completed native-thinking blocks are masked exactly as they are for the
    answer/search protocol. An unmatched thinking delimiter or more than one
    external verdict is a malformed verifier response, hence inconclusive.
    Historical V68/V93 artifacts contain 34 cases where the old first-match
    parser harvested ``Valid``/``Invalid`` from malformed reasoning.
    """
    protocol_text = mask_native_thinking(str(response or ""))
    if re.search(r"</?think>", protocol_text, re.I):
        return None
    matches = list(_QUESTION_QUALITY_RE.finditer(protocol_text))
    if len(matches) != 1:
        return None
    return matches[0].group(1).lower()


def _parse_composition_verdict(response: Optional[str]) -> Optional[dict]:
    """Parse the question-hidden multi-hop relation audit.

    The semantic decision belongs to the current policy. Code checks only
    that exactly one external scope-link label and one external relation label
    were emitted after native reasoning; it contains no entity, activity, or
    benchmark-specific classifier.
    """
    protocol_text = mask_native_thinking(str(response or ""))
    if re.search(r"</?think>", protocol_text, re.I):
        return None
    scope_matches = list(_COMPOSITION_SCOPE_LINK_RE.finditer(protocol_text))
    relation_matches = list(_COMPOSITION_RELATION_RE.finditer(protocol_text))
    if len(scope_matches) != 1 or len(relation_matches) != 1:
        return None
    return {
        "scope_link": scope_matches[0].group(1).lower(),
        "relation": relation_matches[0].group(1).lower(),
    }


def _combine_gate_a_verdict(
    *,
    quality_verdict: Optional[str],
    support_verdict: Optional[str],
    hidden_exact: bool,
) -> str:
    """Combine Gate A's independent quality read and disclosed support read.

    An explicit Invalid quality verdict is never rescued, for any qtype.
    (2026-09-26: the temporal-only rescue added 2026-09-16 -- a Correct
    support verdict or a mechanical date proof overriding an explicit
    Invalid -- was deleted after a hand audit of every temporal question it
    admitted: ~9 of 11 were wrong -- a session timestamp used as the date
    of an undated or ongoing event, invented day precision from "3 years
    ago", a bare "a couple years ago", a date attached to the wrong event.
    The hidden quality pass was right ~80% of the times it was overruled.)

    A missing quality verdict is inconclusive for every qtype. (2026-09-27:
    the temporal path that admitted such a question on a regex answer
    contract was deleted with every other hand-made rule.)
    """
    if quality_verdict == "invalid":
        return "incorrect"
    if quality_verdict == "valid" and (
        support_verdict == "correct" or hidden_exact
    ):
        return "correct"
    if quality_verdict == "valid" and support_verdict == "incorrect":
        return "incorrect"
    return "inconclusive"


LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_leading_think(text: str) -> str:
    """Remove one leading <think>...</think> block, if present.

    Qwen3's <think>/</think> are ordinary vocabulary tokens (not registered
    special tokens), so they survive tokenizer.batch_decode(...,
    skip_special_tokens=True) as literal text. The writer's parse_ops() and
    the proposer's parse_candidate() both require their entire response to be
    a single JSON payload with no surrounding markup -- a thinking preamble
    would make every response fail regardless of the JSON that follows it.
    Only a single leading block is stripped; a malformed/unclosed <think> or
    one embedded mid-response is left as-is and still rejected downstream,
    since that reflects a genuine formatting failure, not a reasoning
    preamble to discard.
    """
    return LEADING_THINK_RE.sub("", text, count=1)


def stable_int_seed(*parts: object, base_seed: int = 0) -> int:
    """Return a process-independent 31-bit seed for reproducible sampling."""
    payload = json.dumps(
        [base_seed, *parts], ensure_ascii=False, sort_keys=True, default=str
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") & 0x7FFFFFFF


def grouped_stage4_question_sources(
    writer_extras: List[dict],
    live_per_dialog: List[List[dict]],
    *,
    writer_n: int,
) -> List[List[dict]]:
    """Choose one probe set per dialog and reuse it for all writer rollouts.

    GRPO alternatives must be compared on the same questions. Sampling an
    independent subset for every writer response makes reward variance partly
    measure question difficulty instead of memory quality.

    Self-play only, episode-grounded (2026-07-27, corrected same day): every
    question comes from THIS dialog's own live proposer output -- no offline
    pool, and no cross-dialog borrowing either. An earlier version of this fix
    borrowed a question from a sibling dialog when one dialog's proposer
    produced nothing, reasoning "still self-play, not pool" -- but that missed
    that the borrowed question's answer generally does not live in the
    recipient dialog's memory, so the writer was scored on an unrelated,
    effectively unanswerable exam while still labeled "live" (caught via a raw
    artifact check: real trajectories showed kind="emergency_pool_fallback"-
    style contamination even under the "fixed" code). A dialog with zero valid
    live questions this step now contributes an EMPTY question list -- the
    caller records a neutral diagnostic reward, then `writer_update_indices`
    excludes that complete GRPO group from every actor loss (including KL and
    entropy), since it isn't the writer's fault the proposer produced nothing
    to test it with.
    """
    if writer_n <= 0 or len(writer_extras) % writer_n:
        raise ValueError("writer extras must contain complete writer groups")
    n_dialogs = len(writer_extras) // writer_n
    if len(live_per_dialog) != n_dialogs:
        raise ValueError("live question groups do not align with writer groups")

    # If EVERY dialog in the batch failed to produce a single valid live
    # question, there is nothing to train the writer on this step. This used
    # to raise here ("fail loudly rather than waste a GPU step"), but that
    # crashed the whole multi-hour process over a single unlucky step -- often
    # step 1, before any checkpoint exists, so the entire relaunch was lost,
    # not just "a step" (see program.md 2026-08-11 06:11, the W13 fleet's
    # gate_A batch-collapse crash). The per-dialog empty-question path just
    # below already handles this correctly (writer_update_indices excludes
    # every empty GRPO group from the actor loss; _compute_memsp_rewards
    # treats an empty question list as a neutral, zero-advantage writer row),
    # so an all-dialogs-empty batch is not actually unsafe to fall through --
    # it degrades to a full-batch no-op writer step, not silent training on
    # garbage. Log loudly and continue instead of crashing; the caller already
    # dumps a `zero_valid_diag_step<N>.json` reject-stage breakdown for this
    # exact case immediately before calling this function.
    if n_dialogs and not any(live_per_dialog):
        print(
            "[MemSP][WARN] live proposer produced zero valid questions across "
            "the entire batch; this step's writer update is a full no-op "
            "(every dialog excluded from the actor loss) -- check "
            "qprop/valid_rate and zero_valid_diag_step<N>.json, not a crash",
            flush=True,
        )

    sources: List[List[dict]] = []
    for dialog_idx in range(n_dialogs):
        selected = list(live_per_dialog[dialog_idx])
        sources.extend([list(selected) for _ in range(writer_n)])
    return sources


def evidence_session_number(source_id: object) -> Optional[int]:
    """Return the one-based LoCoMo session number from an exact span id."""
    match = re.fullmatch(r"s(\d+):\d+", str(source_id), re.IGNORECASE)
    return int(match.group(1)) if match else None


def validation_raw_turn_spans(sessions: List[dict]) -> List[dict]:
    """Flatten a LoCoMo timeline into exact, independently citable turns."""
    spans = []
    for session in sessions:
        session_id = str(session.get("session_id", ""))
        timestamp = str(session.get("timestamp", ""))
        for turn_index, turn in enumerate(session.get("turns", []), 1):
            spans.append({
                "span_id": f"{session_id}:{turn_index}",
                "timestamp": timestamp,
                "text": f"{turn.get('speaker', '')}: {turn.get('text', '')}",
            })
    return spans


def bank_answer_texts(entries: List[dict]) -> List[str]:
    """Every answer-bearing text in a bank: current facts plus history versions.

    Feeds ``best_span_token_f1`` for the validation loss decomposition. The
    solver sees history versions too (``solver_view``), so they count.
    """
    texts: List[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fact = str(entry.get("fact", entry.get("text", "")) or "")
        if fact.strip():
            texts.append(fact)
        for version in entry.get("history") or []:
            if isinstance(version, dict):
                old = str(version.get("fact", "") or "")
                if old.strip():
                    texts.append(old)
    return texts


def bank_cited_span_ids(entries: List[dict]) -> set:
    """All source span ids cited by a bank, current or history."""
    cited: set = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cited.update(str(s) for s in (entry.get("source_span_ids") or []))
        for version in entry.get("history") or []:
            if isinstance(version, dict):
                cited.update(str(s) for s in (version.get("source_span_ids") or []))
    return cited


def entry_novel_token_rate(entries: List[dict], sessions: List[dict]) -> float:
    """Mean fraction of an entry's tokens that do not occur in its cited raw turns.

    2026-09-29 writer-fidelity diagnostic. On the best checkpoint's validation
    bank 58% of entry tokens were absent from the cited turn and 72% of
    entries were reported speech ("Evan attributed his interest to ..."),
    while LoCoMo single-hop golds are near-verbatim spans of the turn (81%
    of gold tokens occur in the evidence turn). Falls to ~0 for an extractive
    writer. Entries citing no known span are skipped.
    """
    raw_by_id = {
        span["span_id"]: span["text"]
        for span in validation_raw_turn_spans(sessions)
    }
    rates: List[float] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fact_tokens = set(normalize_text(
            str(entry.get("fact", entry.get("text", "")) or "")
        ).split())
        cited = [
            raw_by_id[str(s)] for s in (entry.get("source_span_ids") or [])
            if str(s) in raw_by_id
        ]
        if not fact_tokens or not cited:
            continue
        raw_tokens = set(normalize_text(" ".join(cited)).split())
        rates.append(len(fact_tokens - raw_tokens) / len(fact_tokens))
    return float(np.mean(rates)) if rates else 0.0


def validation_raw_memory_entries(
    sessions: List[dict], evidence_ids: Optional[set[str]] = None,
) -> List[dict]:
    """Build an eval-only, lossless raw-turn bank for an evidence-ladder rung.

    ``evidence_ids=None`` retains the complete conversation.  A set retains
    the conversation-level union of official answer-bearing turns.  Neither
    mode is a deployable memory policy; both are target-aware diagnostics used
    to locate a bottleneck without changing training behavior.
    """
    entries = []
    for span in validation_raw_turn_spans(sessions):
        if evidence_ids is not None and span["span_id"] not in evidence_ids:
            continue
        entries.append({
            "id": f"m{len(entries) + 1}",
            "fact": span["text"],
            "source_sessions": [{
                "session_id": span["span_id"].split(":", 1)[0],
                "timestamp": span["timestamp"],
            }],
            "source_span_ids": [span["span_id"]],
            "history": [],
        })
    return entries


def validation_writer_oracle_spans(
    entries: List[dict], evidence_ids: List[str],
) -> List[dict]:
    """Select writer content by official provenance, without lexical retrieval.

    All entries that overlap at least one required turn are returned.  Missing
    turns stay missing rather than being backfilled from raw conversation, so
    this rung measures what the writer retained while removing only retrieval.
    """
    required = {str(value) for value in evidence_ids if str(value).strip()}
    selected = []
    from quarl.memsp.stage2_prompts import normalize_entry, solver_view

    for entry in entries:
        normalized = normalize_entry(entry)
        provenance = set(map(str, normalized.get("source_span_ids") or []))
        for version in normalized.get("history") or []:
            provenance.update(map(str, version.get("source_span_ids") or []))
        matched = sorted(required & provenance)
        if not matched:
            continue
        selected.append({
            "span_id": ",".join(matched),
            "timestamp": "; ".join(
                str(source.get("timestamp", ""))
                for source in normalized.get("source_sessions") or []
            ),
            "text": solver_view(normalized),
        })
    return selected


def validation_gold_session_spans(
    sessions: List[dict], evidence_ids: List[str],
) -> List[dict]:
    """Return complete sessions containing the official evidence pointers.

    LoCoMo turn-level evidence is sometimes only an anaphoric pointer (for
    example, "I'll give it a try") whose answer-bearing antecedent is another
    turn in the same session. This evaluation-only rung separates that
    annotation incompleteness from answering ability without hand-repairing
    individual questions.
    """
    evidence_sessions = {
        str(evidence_id).split(":", 1)[0]
        for evidence_id in evidence_ids
        if ":" in str(evidence_id)
    }
    return [
        span for span in validation_raw_turn_spans(sessions)
        if span["span_id"].split(":", 1)[0] in evidence_sessions
    ]


def load_hidden_writer_replay_bank(path: Optional[str]) -> Dict[str, List[dict]]:
    """Load a self-play-only, empirically verified JSONL replay bank.

    Replay is part of the training distribution, so provenance is a hard
    contract rather than an informational label.  In particular, benchmark
    questions (including official LoCoMo QA) must never become writer reward
    probes.  Requiring the builder's explicit self-play/verification fields
    also prevents an old or hand-authored JSONL file from being accepted just
    because it happens to have the same five surface fields.
    """
    if path in (None, "", "null"):
        return {}
    bank = defaultdict(list)
    with open(str(path), encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = ("stream_id", "q", "a", "qtype", "evidence_ids")
            if not isinstance(row, dict) or any(not row.get(key) for key in required):
                raise ValueError(f"invalid writer replay row {line_number} in {path}")
            if not isinstance(row["evidence_ids"], list):
                raise ValueError(f"writer replay evidence_ids must be a list at row {line_number}")
            if row.get("origin") != "self_play_generated":
                raise ValueError(
                    "writer replay accepts only origin='self_play_generated'; "
                    f"row {line_number} in {path} has {row.get('origin')!r}"
                )
            if row.get("replay_eligible") is not True:
                raise ValueError(
                    "writer replay row was not empirically marked replay_eligible "
                    f"at row {line_number} in {path}"
                )
            verified_f1 = row.get("verified_solver_f1")
            if (
                isinstance(verified_f1, bool)
                or not isinstance(verified_f1, (int, float))
                or not math.isfinite(float(verified_f1))
                or float(verified_f1) < 0.0
                or float(verified_f1) > 1.0
            ):
                raise ValueError(
                    "writer replay verified_solver_f1 must be a finite value in "
                    f"[0, 1] at row {line_number} in {path}"
                )
            bank[str(row["stream_id"])].append(dict(row))
    return dict(bank)


def select_hidden_writer_replay(
    bank: Dict[str, List[dict]], writer_extras: List[dict], *, writer_n: int,
    max_per_dialog: int, seed: int,
) -> List[List[dict]]:
    """Select identical, temporally eligible hidden probes per writer group.

    Selection never consults candidate memory content. A writer therefore
    cannot remove a fact from its own exam by omitting it from memory.
    """
    if writer_n <= 0 or len(writer_extras) % writer_n:
        raise ValueError("writer extras must contain complete writer groups")
    if max_per_dialog < 0:
        raise ValueError("max_per_dialog must be non-negative")
    selected = []
    for start in range(0, len(writer_extras), writer_n):
        extras = writer_extras[start:start + writer_n]
        stream_ids = {str(extra.get("stream_id", "")) for extra in extras}
        cutoffs = {int(extra.get("k", 0)) + int(extra.get("j", 1)) for extra in extras}
        if len(stream_ids) != 1 or len(cutoffs) != 1:
            raise ValueError("writer alternatives disagree on stream or session cutoff")
        stream_id, cutoff = next(iter(stream_ids)), next(iter(cutoffs))
        eligible, seen = [], set()
        for question in bank.get(stream_id, []):
            if (
                question.get("origin") != "self_play_generated"
                or question.get("replay_eligible") is not True
            ):
                raise ValueError(
                    "writer replay selection received a question without the "
                    "self-play verified replay contract"
                )
            evidence = [
                value for value in (
                    question.get("evidence_ids")
                    or question.get("selected_evidence_ids")
                    or []
                ) if evidence_session_number(value) is not None
            ]
            if not evidence or max(evidence_session_number(value) for value in evidence) > cutoff:
                continue
            key = (
                " ".join(str(question.get("q", "")).lower().split()),
                " ".join(str(question.get("a", "")).lower().split()),
            )
            if not all(key) or key in seen:
                continue
            seen.add(key)
            eligible.append(dict(question))
        rng = random.Random(stable_int_seed(stream_id, cutoff, seed, "writer_hidden_replay"))
        rng.shuffle(eligible)
        reward_limit = (max_per_dialog + 1) // 2
        evaluation_limit = max_per_dialog // 2
        chosen = []
        for split, limit in (("reward", reward_limit), ("evaluation", evaluation_limit)):
            split_questions = [
                question for question in eligible
                if str(question.get("split", "reward")) == split
            ]
            chosen.extend(select_diverse_questions(
                split_questions, limit,
                qtype_order=["single_hop", "multi_hop", "temporal", "retention"],
            ))
        selected.append([
            {
                **question,
                # Distance must be recomputed at replay time. The harvested
                # question's original distance is zero for same-window live
                # generation, but grows as later sessions arrive.
                "distance": max(
                    cutoff - min(
                        evidence_session_number(value)
                        for value in (
                            question.get("evidence_ids")
                            or question.get("selected_evidence_ids")
                            or []
                        )
                        if evidence_session_number(value) is not None
                    ),
                    0,
                ),
                "kind": f"hidden_replay_{question.get('split', 'reward')}",
            }
            for question in chosen
        ])
    return selected


def writer_grounding_hint(
    entries: List[dict], evidence_ids: List[str],
) -> Tuple[str, List[str]]:
    """Select writer evidence by immutable raw provenance, never lexical rank.

    The live proposer supplies the exact raw spans needed by each question.
    Writer sufficiency should therefore test the memory entries that claim to
    preserve those spans, instead of running another question-to-memory
    retrieval heuristic. Requiring every cited span before the answer check
    makes a partial multi-hop write insufficient, while the downstream solver
    read prevents a writer from earning credit by attaching provenance IDs to
    content that omitted the answer-bearing fact.
    """
    from quarl.memsp.stage2_prompts import solver_view

    required = {str(value) for value in evidence_ids if str(value).strip()}
    if not required:
        return "", ["<question_has_no_evidence_ids>"]
    selected = []
    covered: set[str] = set()
    for entry in entries:
        provenance = {
            str(value) for value in (entry.get("source_span_ids") or [])
            if str(value).strip()
        }
        for version in entry.get("history") or []:
            if isinstance(version, dict):
                provenance.update(
                    str(value) for value in (version.get("source_span_ids") or [])
                    if str(value).strip()
                )
        matched = provenance & required
        if not matched:
            continue
        covered.update(matched)
        selected.append(f"- {solver_view(entry)}")
    return "\n".join(selected), sorted(required - covered)


def privileged_evidence_hint(source_spans: List[dict]) -> str:
    """Render raw cited evidence spans as a hint, bypassing written memory.

    Unlike ``writer_grounding_hint`` (which reads what the writer already
    wrote), this hands the CURRENT SOLVER POLICY the question's raw cited
    text directly -- an unanchored, privileged-evidence answerer, never shown
    a candidate answer. Used only to generate independent semantic-
    preservation reference samples (diagnosis doc Steps 16.82/16.83); not a
    judge, not an external model, not the writer's own memory content.
    """
    lines = []
    for span in source_spans or []:
        if not isinstance(span, dict):
            continue
        text = str(span.get("text") or "").strip()
        if not text:
            continue
        timestamp = str(span.get("timestamp") or "").strip()
        span_id = str(span.get("span_id") or "").strip()
        prefix = f"[{span_id} | {timestamp}] " if timestamp else (
            f"[{span_id}] " if span_id else ""
        )
        lines.append(prefix + text)
    return "\n".join(lines)


def writer_update_indices(
    questions_per_mem: List[List[dict]], *, writer_n: int, world_size: int
) -> List[int]:
    """Select non-empty complete writer groups for the actor update.

    Reward zero is not a true no-op because entropy and KL regularizers still
    create gradients. Rows from a dialog with no live probes must therefore be
    absent from the writer optimizer batch altogether.
    """
    if writer_n <= 0 or world_size <= 0 or len(questions_per_mem) % writer_n:
        raise ValueError("writer rows must contain complete positive-sized groups")
    selected: List[int] = []
    for start in range(0, len(questions_per_mem), writer_n):
        group = questions_per_mem[start:start + writer_n]
        nonempty = [bool(questions) for questions in group]
        if any(nonempty) and not all(nonempty):
            raise ValueError("writer alternatives in one GRPO group disagree on probe availability")
        if all(nonempty):
            selected.extend(range(start, start + writer_n))
    while selected and len(selected) % world_size:
        del selected[-writer_n:]
    return selected


def selfplay_dialog_indices(
    n_dialogs: int, *, writer_n: int, world_size: int
) -> List[int]:
    """Keep live-self-play dialogs independent of legacy dataset questions.

    Only distributed writer-batch divisibility may trim a tail. Dataset-side
    `extra_info["questions"]` is deliberately irrelevant: consulting it would
    let removed static/pool questions silently decide whether the live
    proposer is allowed to generate training signal at all.
    """
    if n_dialogs < 0 or writer_n <= 0 or world_size <= 0:
        raise ValueError("dialog count must be nonnegative and sizes positive")
    keep = list(range(n_dialogs))
    while keep and (len(keep) * writer_n) % world_size:
        keep.pop()
    return keep


# Advantage estimators that need a real group index (verl groups by
# ``uid``). REINFORCE++ whitens over the whole batch and ignores ``uid``.
GROUP_BASELINE_ESTIMATORS = frozenset({
    "grpo", "rloo", "reinforce_plus_plus_baseline", "opo", "grpo_passk",
})


def proposer_group_uids(
    candidates: List[dict], qprop_n: int, tag: str
) -> np.ndarray:
    """One ``uid`` per (dialog, qtype) for the proposer batch.

    Rows are contiguous blocks of ``qprop_n`` candidates per dialog, aligned
    with ``candidates``.

    2026-09-29: `_generate_role_trajectories` assigns a fresh uuid per
    PROMPT row. The proposer draws ``qprop_n`` independent prompts per
    dialog with one rollout each, so every proposer row was its own group
    of size one and group-baseline estimators silently produced no real
    baseline. A first fix grouped by dialog, but a dialog's 16 candidates
    mix 8 multi-hop, 4 temporal and 4 single-hop slots whose rewards differ
    systematically (multi-hop ~0.0-0.3 vs 0.4-0.9): in the live c8_qpropgrpo
    arm 52/59 and 60/61 trainable multi-hop rows got a negative advantage
    purely for their type. Grouping by (dialog, qtype) compares an attempt
    only with attempts of the same type on the same evidence. Applied
    unconditionally: REINFORCE++ never reads ``uid``.
    """
    if qprop_n <= 0 or len(candidates) % qprop_n:
        raise ValueError("proposer rows must contain complete positive-sized groups")
    return np.array(
        [
            f"{tag}::dialog{row // qprop_n}::{rec.get('qtype') or 'unknown'}"
            for row, rec in enumerate(candidates)
        ],
        dtype=object,
    )


def apply_answer_form_hard_reject(
    gate_a: Optional[dict], qtype: str, hard_reject_qtypes
) -> Optional[dict]:
    """Turn the policy-run answer-form verdict into a gate-A reject.

    2026-09-29: one focused policy check per gate-A candidate of a listed
    qtype (bare relative time, recording date as event date, duplicated
    list items, first-person paste). Late
    temporal training labels still include ``last year`` / ``Next month`` /
    ``Last Halloween`` / ``last Tuesday`` (11/30 anchored validation golds
    are lost to exactly this form). For the qtypes listed in
    ``memsp.m7.answer_form_hard_reject_qtypes`` an ``incorrect`` verdict now
    fails gate A; ``None``/inconclusive verdicts never reject. Same policy
    model, no lexical rule.
    """
    if not gate_a or qtype not in set(hard_reject_qtypes or ()):
        return gate_a
    if gate_a.get("answer_form_shadow_verdict") != "incorrect":
        return gate_a
    rejected = dict(gate_a)
    rejected["passed"] = False
    rejected["answer_form_rejected"] = True
    return rejected


def qproposer_update_indices(
    candidates: List[dict],
    *,
    qprop_n: int,
    world_size: int,
    adv_estimator: str,
) -> List[int]:
    """Select proposer rows without corrupting estimator group semantics."""
    if qprop_n <= 0 or world_size <= 0 or len(candidates) % qprop_n:
        raise ValueError("proposer rows must contain complete positive-sized groups")
    if adv_estimator in GROUP_BASELINE_ESTIMATORS:
        # 2026-09-29: trainable rows only, grouped exactly like
        # proposer_group_uids (dialog, qtype). The old code included every
        # row of a dialog, relying on excluded rows being "filled with the
        # scored mean" -- but that fill is the BATCH mean, not the group
        # mean, so excluded rows (duplicates, unslotted, shadow-quarantined)
        # received real advantages (c8_qpropgrpo: 23/23 and 17/17 with
        # |adv| > 0.25). GRPO computes its statistics over whatever rows
        # share a uid, so a partial group is exact. A group left with ONE
        # row is dropped: verl gives a singleton mean 0 / std 1, i.e. its raw
        # uncentered reward as advantage.
        groups: Dict[Tuple[int, str], List[int]] = {}
        for index, rec in enumerate(candidates):
            if rec.get("proposer_trainable", False):
                key = (index // qprop_n, str(rec.get("qtype") or "unknown"))
                groups.setdefault(key, []).append(index)
        ordered = [rows for _, rows in sorted(groups.items()) if len(rows) >= 2]
        while ordered and sum(len(rows) for rows in ordered) % world_size:
            ordered[-1].pop()
            if len(ordered[-1]) < 2:
                ordered.pop()
        return [index for rows in ordered for index in rows]
    selected = [
        index for index, rec in enumerate(candidates)
        if rec.get("proposer_trainable", False)
    ]
    while selected and len(selected) % world_size:
        selected.pop()
    return selected


def select_prefix_candidate(
    scored: List[Tuple[int, float, int, int, int]], floor: float
) -> Optional[int]:
    """Return the safest STEADY-STATE REFRESH candidate (an incumbent exists).

    Used only once bootstrap has installed a cache for every stream -- see
    `select_prefix_candidate_first_valid` for the bootstrap-only selector.
    ``None`` means the single challenger (`challenger_attempts` is currently
    enforced to be exactly 1 -- see its __init__ validation) didn't clear
    the floor; the caller retains the incumbent cache rather than treating
    this as fatal, since one already exists.

    Within the floor, minimize atomically rejected session transactions before
    maximizing final tokens. This ranking key is legacy and, with exactly one
    challenger, unreachable in practice: `prefix_challenger_passes_
    promotion_gate` -- not this ranking -- is what protects the incumbent's
    coverage from a hoarding-biased challenger. Kept only as the historical
    record of the bias this mechanism replaced; `challenger_attempts != 1`
    is rejected at config-validation time specifically because ranking
    multiple challengers this way would silently reintroduce it.
    """
    survivors = [candidate for candidate in scored if candidate[1] >= floor]
    return min(
        survivors, key=lambda candidate: (candidate[2], -candidate[3])
    )[0] if survivors else None


def _bootstrap_candidate_rejection_reason(
    contract_valid_rate: float, rejections: int, final_entries: int, floor: float,
) -> Optional[str]:
    """Classify why a bootstrap candidate is/isn't installable.

    ``None`` means the candidate is healthy enough to install: structurally
    valid is necessary but not sufficient here either -- a candidate can be
    100% contract-valid JSON while every session emitted zero applicable
    ops (final_entries == 0) or had an atomically rejected transaction, and
    bootstrap has no incumbent to fall back to if that gets installed.
    Shared between `select_prefix_candidate_first_valid` (to decide) and the
    refresh loop (to log a reason for every non-selected attempt, not just
    the chosen one), so the two can't drift apart.
    """
    if contract_valid_rate < floor:
        return "below_contract_floor"
    if rejections > 0:
        return "transaction_rejected"
    if final_entries <= 0:
        return "empty_memory"
    return None


def select_prefix_candidate_first_valid(
    scored: List[Tuple[int, float, int, int, int]], floor: float
) -> Optional[int]:
    """Return the first BOOTSTRAP candidate (by generation order) that is
    contract-valid, has zero rejected transactions, and has a nonempty final
    memory -- first-valid-of-N, never best-of-N.

    Used only while no incumbent cache exists yet for a stream. Unlike
    `select_prefix_candidate`, this never ranks by final token count: during
    bootstrap there is no incumbent to protect from a hoarding-biased
    ranking, but there's also no reason to introduce one, since a later
    refresh will already have a real promotion gate. Checking only contract-
    validity (an earlier version of this function did) is not enough on its
    own -- a candidate can be 100% contract-valid JSON with a rejected
    transaction or zero final entries, which the steady-state promotion gate
    would reject but bootstrap has no incumbent to fall back to if installed
    unchecked. ``None`` means every `bootstrap_max_attempts` draw failed one
    of these checks; the caller treats this as fatal (no cache exists yet
    for this stream to fall back to).
    """
    for candidate_idx, contract_valid_rate, rejections, _tokens, final_entries in scored:
        if _bootstrap_candidate_rejection_reason(
            contract_valid_rate, rejections, final_entries, floor
        ) is None:
            return candidate_idx
    return None


def _latest_snapshot_entries(
    snapshot: Optional[Dict[int, List[dict]]],
) -> List[dict]:
    """The most-recently-built memory entries in a stream's index->entries
    snapshot (the shape both `self._online_prefixes[sid]` and a refresh
    candidate's `cand_snapshots[sid]` use) -- the full state after every
    session processed so far, which is what a probe question should be
    checked against."""
    if not snapshot:
        return []
    return snapshot[max(snapshot)]


def prefix_retained_source_span_counts(
    entries: List[dict], sessions: List[dict],
) -> Tuple[int, int]:
    """Return (retained, available) raw-turn provenance counts.

    Exposing the counts as well as their ratio lets validation report a true
    cross-conversation micro average. Averaging per-conversation ratios is a
    different (macro) estimand when conversations contain different numbers
    of turns.
    """
    source_spans = {
        f"{session['session_id']}:{turn_index}"
        for session in sessions
        for turn_index, _turn in enumerate(session.get("turns", []), 1)
    }
    retained = {
        str(span_id)
        for entry in entries
        for span_id in (entry.get("source_span_ids") or [])
        if str(span_id) in source_spans
    }
    return len(retained), len(source_spans)


def prefix_history_cited_source_spans(
    entries: List[dict], sessions: List[dict],
) -> set:
    """Raw-turn spans cited by any entry's current version OR any retained
    history version, restricted to the spans that exist in `sessions`.

    prefix_retained_source_span_counts deliberately counts only the current
    version: top-level source_span_ids describe what supports the CURRENT
    fact, and the promotion gate compares that stricter quantity. A span that
    survives only inside `history` is still retrievable (the rendered entry
    and solver search include history). Diagnostic only -- never used as a
    reward or gate input.
    """
    source_spans = {
        f"{session['session_id']}:{turn_index}"
        for session in sessions
        for turn_index, _turn in enumerate(session.get("turns", []), 1)
    }
    cited = set()
    for entry in entries:
        cited.update(str(s) for s in entry.get("source_span_ids") or [])
        for version in entry.get("history") or []:
            cited.update(str(s) for s in version.get("source_span_ids") or [])
    return cited & source_spans


def prefix_history_retained_source_span_count(
    entries: List[dict], sessions: List[dict],
) -> int:
    """Count of spans still cited by current versions or retained history."""
    return len(prefix_history_cited_source_spans(entries, sessions))


def prefix_retained_source_span_coverage(
    entries: List[dict], sessions: List[dict],
) -> float:
    """Fraction of a stream's raw turn provenance retained in final memory.

    This measures the state that will actually be installed and consumed by
    training. Counting spans that appeared in an operation at an earlier
    reconstruction step is insufficient: a later DELETE/UPDATE, a malformed
    final-session response, or budget pressure can remove those spans before
    the rebuilt prefix is installed.
    """
    retained, available = prefix_retained_source_span_counts(entries, sessions)
    if not available:
        return 1.0
    return retained / available


def prefix_question_provenance_pass_rate(
    entries: List[dict], probes: List[dict],
) -> float:
    """Fraction of `probes` whose cited evidence is structurally covered by
    `entries` -- the same deterministic, no-model-call provenance scan
    (`writer_grounding_hint`) already used for c[i][j] and the retention
    reservoir's own pre-write filter, just applied to a full memory snapshot
    instead of one window's mk_entries. `probes` empty means nothing to
    check (a stream with no harvested reservoir questions yet); callers
    should treat that as "not measured," not "0% coverage."

    This is deliberately named provenance pass rate, not QA accuracy: it
    never reads the memory fact text or attempts to answer the question.
    """
    if not probes:
        return 1.0
    hits = sum(
        1 for probe in probes
        if not writer_grounding_hint(
            entries, probe.get("evidence_ids") or []
        )[1]
    )
    return hits / len(probes)


def prefix_challenger_qa_pass_rate(
    entries: List[dict], probes: List[dict],
) -> float:
    """Backward-compatible name for question-weighted provenance coverage.

    Historical tests and artifacts call this "QA pass rate", but the
    implementation has always checked evidence-ID presence only. Keep the
    callable stable while new code and metrics use the honest name.
    """
    return prefix_question_provenance_pass_rate(entries, probes)


def prefix_challenger_passes_promotion_gate(challenger_stats: dict) -> Tuple[bool, str]:
    """Decide whether a steady-state refresh challenger replaces its incumbent.

    2026-09-25: previously also rejected a structurally-valid challenger
    whose coverage (or reservoir-probe question-provenance rate) regressed
    by more than a tolerance versus the incumbent. Removed entirely, not
    capped -- see the analysis below -- rather than kept as a
    staleness-bounded `force_promotion` override (this file's own prior
    version of this docstring/mechanism). That check was a one-way ratchet
    by construction (`_online_prefix_coverage[sid]` only ever updated on
    promotion, never on rejection), causing 25-40 step cache staleness
    versus the nominal 5-step refresh cadence in 5/17 runs this session.
    The original justification for the check (program.md 2026-09-02) was
    that RANKING multiple challengers by token count recreated a hoarding
    incentive -- but `challenger_attempts` has been hard-enforced to
    exactly 1 since that same fix (see this function's caller's own
    `__init__` validation), so no ranking of any kind happens anymore: an
    unconditional refresh from the current policy cannot select for
    verbosity when there is only ever one candidate to accept or reject.
    The coverage check was therefore protecting nothing except an
    ever-drifting floor set by whichever sample got lucky enough to
    install first, not real coverage quality. Only structural validity
    (never a rejected transaction, never an empty memory) still gates
    promotion.

    Returns ``(passes, reason)``; `reason` is always populated (even on
    pass) so every promotion decision is logged, not just failures.
    """
    if challenger_stats["transaction_rejections"] > 0:
        return False, "transaction_rejected"
    if challenger_stats["final_entries"] <= 0:
        return False, "empty_memory"
    return True, "promoted"


def deduplicate_exact_writer_operations(
    operations: List[dict],
) -> Tuple[List[dict], int]:
    """Collapse exact same-action ops for inference bank rebuilds.

    This intentionally does not perform semantic or near-duplicate matching.
    ADDs must have identical text; UPDATEs identical target, kind, and text;
    DELETEs identical targets. Repeated ADD/UPDATE provenance is unioned in
    first-seen order. An ADD whose exact text is already produced by exactly one
    UPDATE in the same transaction is folded into that UPDATE with provenance
    unioned. Thus no evidence or temporal source can be lost. The sampled model
    response remains available in artifacts and PPO trajectories are untouched.
    """
    unique: List[dict] = []
    seen: Dict[str, int] = {}
    for operation in operations:
        operation = dict(operation)
        source_span_ids = list(operation.pop("source_span_ids", []) or [])
        key = json.dumps(
            operation, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        if key in seen:
            prior = unique[seen[key]]
            prior_spans = list(prior.get("source_span_ids", []) or [])
            prior["source_span_ids"] = list(dict.fromkeys(
                [*prior_spans, *source_span_ids]
            ))
            continue
        if source_span_ids:
            operation["source_span_ids"] = source_span_ids
        seen[key] = len(unique)
        unique.append(operation)
    update_by_text: Dict[str, List[int]] = {}
    for index, operation in enumerate(unique):
        if operation.get("op") == "update":
            update_by_text.setdefault(str(operation.get("text", "")), []).append(index)
    collapsed: List[dict] = []
    for operation in unique:
        matching_updates = update_by_text.get(str(operation.get("text", "")), [])
        if operation.get("op") == "add" and len(matching_updates) == 1:
            update = unique[matching_updates[0]]
            update["source_span_ids"] = list(dict.fromkeys([
                *(update.get("source_span_ids", []) or []),
                *(operation.get("source_span_ids", []) or []),
            ]))
            continue
        collapsed.append(operation)
    return collapsed, len(operations) - len(collapsed)


def parse_and_validate_writer_operations(
    response: str,
    *,
    allowed_source_span_ids: Iterable[str],
    addressable_memory_ids: Iterable[str],
) -> Tuple[List[dict], dict]:
    """Validate the complete writer contract before candidate selection.

    ``parse_ops`` validates JSON/schema shape, whereas provenance and edit
    targets depend on the evidence and memory slice for this particular row.
    Those checks must happen before choosing review over first pass: otherwise
    a schema-valid reviewer with one invented span/id suppresses a fully valid
    draft and is only rejected later while attaching provenance, losing the
    entire session.  This helper is deliberately token-independent and is used
    only to select inference-time prefix/validation transactions.
    """
    from quarl.memsp.stage2_prompts import parse_ops, validate_operation_targets

    operations, diagnostics = parse_ops(response, return_diagnostics=True)
    diagnostics = dict(diagnostics)
    allowed_spans = set(map(str, allowed_source_span_ids))
    cited_spans = {
        str(span_id)
        for operation in operations
        for span_id in (operation.get("source_span_ids") or [])
    }
    unknown_spans = sorted(cited_spans - allowed_spans)
    if unknown_spans:
        diagnostics.update({
            "contract_valid": False,
            "partial": True,
            "error": f"unknown_source_span_ids:{unknown_spans}",
        })
    target_error = validate_operation_targets(
        operations, map(str, addressable_memory_ids)
    )
    if target_error:
        diagnostics.update({
            "contract_valid": False,
            "partial": True,
            "error": target_error,
        })
    return operations, diagnostics


def deduplicate_exact_memory_entries(entries: List[dict]) -> Tuple[List[dict], int]:
    """Merge exact current-fact duplicates while preserving all provenance/history.

    The earliest identity wins so later writer prompts never see an arbitrary id
    swap. This is exact-string identity only; paraphrases remain independent.
    """
    unique: List[dict] = []
    by_fact: Dict[str, int] = {}
    for raw_entry in entries:
        entry = copy.deepcopy(raw_entry)
        fact = str(entry.get("fact", ""))
        if fact not in by_fact:
            by_fact[fact] = len(unique)
            unique.append(entry)
            continue
        winner = unique[by_fact[fact]]
        winner["source_span_ids"] = list(dict.fromkeys([
            *(winner.get("source_span_ids", []) or []),
            *(entry.get("source_span_ids", []) or []),
        ]))
        winner["source_sessions"] = list({
            json.dumps(source, ensure_ascii=False, sort_keys=True): source
            for source in [
                *(winner.get("source_sessions", []) or []),
                *(entry.get("source_sessions", []) or []),
            ]
        }.values())
        winner["history"] = list({
            json.dumps(item, ensure_ascii=False, sort_keys=True): item
            for item in [
                *(winner.get("history", []) or []),
                *(entry.get("history", []) or []),
            ]
        }.values())
    return unique, len(entries) - len(unique)


def role_update_order_for_step(
    configured: List[str], step: int, rotate: bool
) -> List[str]:
    """Resolve the three shared-policy role updates for one outer step."""
    expected = {"writer", "solver", "qproposer"}
    if len(configured) != 3 or set(configured) != expected:
        raise ValueError(
            "memsp.role_update_order must contain writer, solver, qproposer exactly once"
        )
    order = list(configured)
    if rotate:
        offset = max(0, int(step)) % len(order)
        order = order[offset:] + order[:offset]
    return order


def fixed_validation_snapshots(
    payload: Dict[str, dict],
    stream_sessions: Dict[str, List[dict]],
    required_sids: List[str],
    session_cutoff: Optional[int] = None,
) -> Dict[str, dict]:
    """Convert a saved ``step_*_memory.json`` into validation snapshots."""
    snapshots = {}
    for sid in required_sids:
        if sid not in payload:
            raise ValueError(f"fixed validation memory is missing stream {sid}")
        entries = payload[sid].get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"fixed validation memory stream {sid} has no entries list")
        try:
            validate_memory_state(entries)
        except ValueError as exc:
            raise ValueError(
                f"fixed validation memory stream {sid} has invalid identity state: {exc}"
            ) from exc
        if sid not in stream_sessions or not stream_sessions[sid]:
            raise ValueError(f"fixed validation stream {sid} has no session timeline")
        snapshot_index = len(stream_sessions[sid]) - 1
        if session_cutoff is not None:
            if not 1 <= int(session_cutoff) <= len(stream_sessions[sid]):
                raise ValueError(
                    f"fixed validation session cutoff {session_cutoff} is outside "
                    f"stream {sid}'s 1..{len(stream_sessions[sid])} timeline"
                )
            snapshot_index = int(session_cutoff) - 1
        snapshots[sid] = {
            snapshot_index: [dict(entry) for entry in entries]
        }
    return snapshots


class MemSPRayTrainer(SSPRayPPOTrainer):
    """SSP-style shared policy, conditioned into proposer/writer/solver roles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mcfg = self.config.get("memsp", OmegaConf.create({}))
        self.memory_budget = int(mcfg.get("memory_budget_tokens", 512))
        # Valid writer reward is downstream solver F1 minus memory size.  An
        # invalid contract must override that reward: cached prefix memory can
        # answer old/retention questions even though the current operation was
        # malformed, which previously gave some invalid writers reward 1.0.
        # The response is never repaired or coerced.
        self.mu = float(mcfg.get("mu_size_penalty", 0.05))
        # R1's writer_content_reward_valid_only_mean stayed flat/noisy (0.31-0.38)
        # across steps 1-8 while writer_reward_mean climbed steadily in lockstep
        # with writer_contract_valid_rate (0.72 -> 0.97): the reward signal was
        # tracking format compliance, not content quality. In GRPO, a few -1.0
        # outliers per rollout group drag the group mean down enough that
        # advantage for the VALID transactions in that group ends up dominated
        # by the valid/invalid split rather than by differences in their
        # content. -0.5 is still clearly worse than any plausible valid
        # outcome (worst valid ~= -0.15, since writer_quality_penalty_cap=0.1)
        # but no longer so many multiples larger that it swamps the content
        # signal within a group.
        self.writer_invalid_penalty = float(mcfg.get("writer_invalid_penalty", -0.5))
        self.writer_transaction_rejected_penalty = float(
            mcfg.get("writer_transaction_rejected_penalty", -0.5)
        )
        self.writer_grounded_credit = float(mcfg.get("writer_grounded_credit", 0.3))
        if not 0.0 <= self.writer_grounded_credit <= 1.0:
            raise ValueError("memsp.writer_grounded_credit must be in [0, 1]")
        # Experimental correction for a measured reward inconsistency.  The
        # legacy additive formula pays (1-w)*F1 even when provenance-selected
        # memory cannot support the proposed answer (c=0).  When enabled,
        # c gates the whole utility: c * [w + (1-w)*F1].  This preserves every
        # c=1 reward exactly and prevents unsupported guesses from generating
        # writer advantage.  Default false until the offline counterfactual is
        # confirmed by a matched live arm.
        self.writer_grounding_gated_f1 = bool(
            mcfg.get("writer_grounding_gated_f1", False)
        )
        self.writer_exact_duplicate_penalty = float(
            mcfg.get("writer_exact_duplicate_penalty", 0.1)
        )
        # One response can contain many redundant operations.  Bound their
        # combined exact-duplicate and semantic-warning charge once per
        # response so a mechanical quality signal cannot dominate the
        # downstream task reward merely because the writer emitted a long
        # operation list.
        self.writer_quality_penalty_cap = float(
            mcfg.get("writer_quality_penalty_cap", 0.1)
        )
        # 2026-09-08: drop_invalid_provenance_ops/drop_invalid_target_ops
        # already salvage a transaction instead of zeroing it for one
        # invented citation or wrong-target id, applying every other op
        # normally -- but without this charge the salvaged op is completely
        # invisible to the reward, identical to one never attempted. This is
        # a small, capped, real consequence so the writer has a gradient
        # against hallucinating a reference at all, not just protection from
        # the old catastrophic whole-transaction penalty for doing it.
        from quarl.memsp import stage2_prompts as _stage2_prompts
        _stage2_prompts.UPDATE_GUIDANCE_STATE_KEY = bool(
            mcfg.get("writer_update_state_key", False)
        )
        if not bool(mcfg.get("solver_commit_rule", False)):
            self.SOLVER_SYSTEM = self.SOLVER_SYSTEM.replace(" " + self.SOLVER_COMMIT_RULE, "")
            assert self.SOLVER_COMMIT_RULE not in self.SOLVER_SYSTEM
        self.writer_bad_reference_penalty = float(
            mcfg.get("writer_bad_reference_penalty", 0.05)
        )
        if min(
            self.writer_exact_duplicate_penalty,
            self.writer_quality_penalty_cap,
            self.writer_bad_reference_penalty,
        ) < 0.0:
            raise ValueError("memsp writer quality penalties must be non-negative")
        # 2026-09-16: writer_trust_update_content removed as a config knob
        # entirely (was a bool toggling content-trusted UPDATE vs. a
        # restricted numeric-slot-only mode) per explicit user direction
        # ("why trust content update is bool? we should never have the
        # option of only like numbers update!! we need real update? so we
        # dont need bool and its always on?"). Numeric-only UPDATE blocked
        # UPDATE from ever firing on a genuine state change (job change,
        # status change, etc), only a bare-number edit ("2 dogs -> 3
        # dogs"), forcing every real update through ADD alongside the
        # now-stale old fact -- content-trusted UPDATE is applied via
        # merge_structured_entry, which always preserves the OLD fact in
        # the entry's own history rather than discarding it, so there is no
        # destructive-replacement risk from always trusting content.
        self.writer_type_balanced_reward = bool(
            mcfg.get("writer_type_balanced_reward", True)
        )
        self.solver_search_efficiency_penalty = float(
            mcfg.get("solver_search_efficiency_penalty", 0.05)
        )
        if not 0.0 <= self.solver_search_efficiency_penalty <= 1.0:
            raise ValueError("memsp.solver_search_efficiency_penalty must be in [0, 1]")
        # Give each active role the SAME NUMBER of optimizer steps
        # (role_optimizer_steps below) instead of one step per fixed-size
        # mini-batch. Otherwise the solver's much larger retained trajectory
        # set silently gives it many more shared-policy updates than
        # writer/qproposer. Renamed 2026-08-07 from equal_role_updates,
        # which read as "one accumulated update per role" -- true only
        # pre-2026-08-03, when role_optimizer_steps was hardcoded to 1; see
        # ANTIPATTERNS.md #1 and this flag's own comment in rl_config.yaml.
        self.equal_role_optimizer_steps = bool(
            mcfg.get("equal_role_optimizer_steps", True)
        )
        # How many optimizer steps each role takes per PPO epoch under
        # equal_role_optimizer_steps. Historically hardcoded to 1, which
        # capped a whole 60-step run at 60 updates per role. See
        # ANTIPATTERNS.md #1.
        self.role_optimizer_steps = int(mcfg.get("role_optimizer_steps", 4))
        if self.role_optimizer_steps < 1:
            raise ValueError("memsp.role_optimizer_steps must be >= 1")
        # Per-role overrides on top of the uniform role_optimizer_steps. The
        # solver defaults to 2x because it is the final task policy and recent
        # fixed validation has not tracked the changing self-play training F1.
        # Explicit config values remain authoritative for ablations.
        role_step_defaults = {
            "writer": self.role_optimizer_steps,
            "solver": 2 * self.role_optimizer_steps,
            "qproposer": self.role_optimizer_steps,
        }
        self.role_optimizer_steps_by_role = {
            role: int(mcfg.get(f"role_optimizer_steps_{role}", role_step_defaults[role]))
            for role in ("writer", "solver", "qproposer")
        }
        for role, steps in self.role_optimizer_steps_by_role.items():
            if steps < 1:
                raise ValueError(f"memsp.role_optimizer_steps_{role} must be >= 1")
        configured_order = mcfg.get(
            "role_update_order", ["writer", "qproposer", "solver"]
        )
        self.role_update_order = [str(role) for role in configured_order]
        # Validate at construction rather than discovering a typo after the
        # first expensive rollout/gating pass.
        role_update_order_for_step(self.role_update_order, 0, False)
        self.rotate_role_update_order = bool(
            mcfg.get("rotate_role_update_order", False)
        )
        self.gradient_alignment_probe = bool(
            mcfg.get("gradient_alignment_probe", False)
        )
        self.gradient_alignment_samples = int(
            mcfg.get("gradient_alignment_samples", 8192)
        )
        if self.gradient_alignment_samples < 1:
            raise ValueError("memsp.gradient_alignment_samples must be positive")
        # Do not silently drop or truncate source rows. Prompt observability
        # below is passive and never changes a row or its training outcome.
        if bool(self.config.data.get("filter_overlong_prompts", True)):
            raise ValueError(
                "MemSP requires data.filter_overlong_prompts=false; "
                "silently dropping long rows would change the training distribution"
            )
        if str(self.config.data.get("truncation", "error")) != "error":
            raise ValueError(
                "MemSP requires data.truncation=error; refusing "
                "implicit token truncation"
            )
        self._prompt_length_metrics_enabled = True
        self._prompt_length_records: list = []
        self.validation_max_batches = int(mcfg.get("validation_max_batches", 1))
        if self.validation_max_batches < 1:
            raise ValueError("memsp.validation_max_batches must be >= 1")
        self.validation_fixed_memory_path = mcfg.get(
            "validation_fixed_memory_path", None
        )
        self.validation_evidence_mode = str(
            mcfg.get("validation_evidence_mode", "writer_search")
        )
        valid_evidence_modes = {
            "writer_search",
            "writer_oracle",
            "gold_direct",
            "gold_session_direct",
            "gold_memory_search",
            "full_raw_search",
        }
        if self.validation_evidence_mode not in valid_evidence_modes:
            raise ValueError(
                "memsp.validation_evidence_mode must be one of "
                f"{sorted(valid_evidence_modes)}, got "
                f"{self.validation_evidence_mode!r}"
            )
        self.validation_post_retrieval_synthesis = bool(
            mcfg.get("validation_post_retrieval_synthesis", False)
        )
        # 2026-08-11 overfit-ladder support: official end-to-end validation is
        # deliberately conversation-level (see the comment at
        # `_validation_stream_ids` below) -- it always rebuilds memory through
        # the FULL conversation and asks every official question, regardless
        # of which k/j training windows are in scope. That is correct for the
        # real LoCoMo benchmark, but makes it impossible to validate a
        # deliberately truncated conversation (e.g. "just session 0") in
        # isolation: without this cutoff, memory gets seeded through the last
        # available session snapshot and official questions whose evidence
        # lies beyond the intended cutoff either get asked unanswerably or
        # (worse) trip the invalid_evidence_sessions RuntimeError below. When
        # set, this caps both the seeded memory snapshot and which official
        # questions are asked to sessions 1..cutoff; unset (None), the default
        # full-conversation behavior is unchanged.
        self.validation_session_cutoff = mcfg.get("validation_session_cutoff", None)
        # Training prefix refresh and validation are independent scopes.  A
        # ladder stage may train only on sessions 1..N while deliberately
        # validating on the complete conversation.  Reusing the validation
        # cutoff here used to make that experiment impossible; removing it
        # outright would instead leak future sessions into training prefixes.
        self.training_session_cutoff = mcfg.get("training_session_cutoff", None)
        # Prefix construction samples the same one-pass writer policy used by
        # training and inference. Reliability comes only from independent
        # unconstrained candidates selected by the outer prefix bootstrap;
        # there is no review/rewrite/no-think recovery distribution here.
        if self.validation_session_cutoff is not None:
            self.validation_session_cutoff = int(self.validation_session_cutoff)
            if self.validation_session_cutoff < 1:
                raise ValueError(
                    "memsp.validation_session_cutoff must be >= 1 when set"
                )
        if self.training_session_cutoff is not None:
            self.training_session_cutoff = int(self.training_session_cutoff)
            if self.training_session_cutoff < 1:
                raise ValueError(
                    "memsp.training_session_cutoff must be >= 1 when set"
                )
        self.answer_reward_metric = str(
            mcfg.get("answer_reward_metric", "token_f1")
        ).lower()
        if self.answer_reward_metric not in (
            "token_f1", "exact_match", "llm_judge", "self_judge"
        ):
            raise ValueError(
                "memsp.answer_reward_metric must be 'token_f1', 'exact_match', "
                f"'llm_judge' or 'self_judge'; got {self.answer_reward_metric!r}"
            )
        # 2026-09-30: optional blend of the judged score with token F1 for llm_judge /
        # self_judge rewards: reward = (1 - w) * judge + w * token_f1. Pure judge rewards
        # (w = 0) raise correctness (J 0.70 -> 0.80) but leave token F1 flat (~0.44) since
        # a correct-but-wordy answer is CORRECT; a small F1 term keeps gold-like wording.
        self.answer_reward_f1_blend = float(mcfg.get("answer_reward_f1_blend", 0.0))
        # self_judge only: number of sampled verdicts averaged per answer (sampling at the
        # verification temperature makes single list/multi-hop verdicts noisy: 52% agreement
        # with an external grader vs 87% for single-hop at 1 vote).
        self.self_judge_votes = max(1, int(mcfg.get("self_judge_votes", 1)))
        # Writer grounding probe scored by the policy judge (see _solver_sufficiency_check).
        self.writer_grounding_self_judge = bool(mcfg.get("writer_grounding_self_judge", False))
        if self.writer_grounding_self_judge and self.answer_reward_metric != "self_judge":
            raise ValueError("memsp.writer_grounding_self_judge requires answer_reward_metric=self_judge")
        if not 0.0 <= self.answer_reward_f1_blend <= 1.0:
            raise ValueError("memsp.answer_reward_f1_blend must be in [0, 1]")
        if self.answer_reward_metric == "llm_judge" and not os.environ.get(
            "OPENAI_API_KEY"
        ):
            raise ValueError(
                "answer_reward_metric=llm_judge requires OPENAI_API_KEY"
            )
        self._validation_batch_cursor = 0
        # Full-pipeline evaluation mode. trainer.val_only exits immediately
        # after official validation and therefore cannot measure the live
        # proposer/graph/gates or downstream self-play acceptance. This mode
        # runs those inference paths but never constructs optimizer state.
        self.inference_only = bool(mcfg.get("inference_only", False))
        self.writer_adv_estimator = str(mcfg.get("writer_adv_estimator", "grpo"))
        refresh_cfg = mcfg.get("prefix_refresh", OmegaConf.create({}))
        self.prefix_refresh_enabled = bool(refresh_cfg.get("enable", True))
        rollout_response_length = int(self.config.actor_rollout_ref.rollout.response_length)
        self.trainable_max_new_tokens = int(
            mcfg.get("trainable_max_new_tokens", 0) or rollout_response_length
        )
        self.writer_max_new_tokens = int(
            mcfg.get("writer_max_new_tokens", 0) or rollout_response_length
        )
        configured_writer_temperature = mcfg.get("writer_temperature", None)
        self.writer_temperature = float(
            self.sp_config.get("proposer", {}).get("temperature", 0.8)
            if configured_writer_temperature is None
            else configured_writer_temperature
        )
        if not 1 <= self.trainable_max_new_tokens <= rollout_response_length:
            raise ValueError("memsp.trainable_max_new_tokens must fit rollout response_length")
        if not 1 <= self.writer_max_new_tokens <= rollout_response_length:
            raise ValueError("memsp.writer_max_new_tokens must fit rollout response_length")
        if not 0.0 <= self.writer_temperature <= 2.0:
            raise ValueError("memsp.writer_temperature must be in [0, 2]")
        # 2026-09-29: validation rebuilt memory with ONE greedy writer draw.
        # Qwen3 in thinking mode degenerates under greedy decoding: the writer
        # wrote its JSON ops inside an unclosed <think> and the whole session
        # was dropped (val: up to 16/44 sessions at one eval, 1-3 typically;
        # training samples at writer_temperature: 0-2/32). Those lost sessions
        # cost 0.01-0.14 F1 per eval and drove most eval-to-eval swings.
        # memsp.validation_writer_temperature (default 0.0 = greedy, unchanged)
        # evaluates the writer under its own sampling distribution instead.
        self.validation_writer_temperature = float(
            mcfg.get("validation_writer_temperature", 0.0)
        )
        if not 0.0 <= self.validation_writer_temperature <= 2.0:
            raise ValueError("memsp.validation_writer_temperature must be in [0, 2]")
        # 2026-09-29: the validation SOLVER was hard-coded greedy. Greedy
        # Qwen3 thinking loops (7 of 308 step-35 validation answers ran past
        # 20k characters; 1.9% produced no answer). 0.0 keeps the old greedy
        # behaviour; >0 samples with the rollout config's top_p/top_k.
        self.validation_solver_temperature = float(
            mcfg.get("validation_solver_temperature", 0.0)
        )
        if not 0.0 <= self.validation_solver_temperature <= 2.0:
            raise ValueError("memsp.validation_solver_temperature must be in [0, 2]")
        self.prefix_refresh_max_age = int(refresh_cfg.get("max_age_steps", 5))
        self.prefix_refresh_kl_threshold = float(refresh_cfg.get("kl_threshold", 0.02))
        # 2026-09-02: was a single `n_candidates` used identically for both
        # bootstrap (no incumbent cache exists yet for any stream) and every
        # later refresh, selected by (fewest rejections, then most final
        # tokens). That tiebreak is exactly why per-stream LoCoMo source-span
        # coverage measurably fell 6-16 points from step 0 to step 20 across
        # every completed round-6/7 arm (program.md 2026-09-02): with writer
        # behavior already ~98-100% ADD / ~0% DELETE / 0-2% UPDATE, "most
        # tokens" rewards whichever rollout hoarded the most text, not the
        # most correct memory. But n_candidates=1 everywhere isn't safe
        # either -- a single temperature=0 bootstrap rollout is one dice roll
        # standing in for "current policy behavior" with no recovery path if
        # it's unlucky (verified: dense-only ablation's cached entries
        # dropped 116->27 at one refresh and never recovered; K6 crashed
        # outright with contract_valid=0.000 across all 4 bootstrap
        # conversations from a single bad draw -- see program.md's
        # "n_candidates=1 is fragile for bootstrap" lesson, 2026-08-31/
        # 2026-09-02). These two failure modes need different fixes because
        # bootstrap and steady-state refresh are different problems:
        # bootstrap has no incumbent to protect, so it needs retries, not
        # ranking; steady-state refresh has an incumbent worth protecting,
        # so it needs a promotion gate, not more candidates.
        #
        # bootstrap_max_attempts: only used while self._online_prefixes is
        # still empty (i.e. every stream, on the very first successful
        # refresh only). Generates this many independent candidates and
        # selects the FIRST one (by generation order, never by token count)
        # that clears contract_valid_floor -- first-valid-of-N, not
        # best-of-N. Matches the historical fix's generation count (3) so
        # bootstrap reliability is unchanged; only the selection rule
        # within that budget changes.
        self.prefix_refresh_bootstrap_max_attempts = int(
            refresh_cfg.get("bootstrap_max_attempts", 3)
        )
        if self.prefix_refresh_bootstrap_max_attempts < 1:
            raise ValueError(
                "memsp.prefix_refresh.bootstrap_max_attempts must be at least 1"
            )
        # challenger_attempts: used for every refresh after bootstrap, where
        # every stream already has an incumbent cache. One challenger per
        # stream, gated against that stream's own incumbent (see
        # prefix_challenger_passes_promotion_gate) rather than ranked
        # against siblings -- promotion, not selection. Enforced to exactly
        # 1 (2026-09-02, external review): select_prefix_candidate's
        # (rejections, -tokens) ranking is still there for >1 challengers,
        # and it would silently reintroduce the exact token-hoarding bias
        # this whole mechanism exists to remove. There's no principled
        # reason yet to support multiple steady-state challengers -- revisit
        # this constraint only alongside a real reason to want >1 (e.g.
        # sequential retry-after-gate-failure, which would need its own,
        # not-token-ranked, selection rule).
        self.prefix_refresh_challenger_attempts = int(
            refresh_cfg.get("challenger_attempts", 1)
        )
        if self.prefix_refresh_challenger_attempts != 1:
            raise ValueError(
                "memsp.prefix_refresh.challenger_attempts must currently be "
                "exactly 1 -- see this field's __init__ comment for why"
            )
        # 2026-09-25: the non-regression promotion gate that used to live
        # here (program.md 2026-09-02: reject a structurally-valid
        # challenger if its coverage regressed by more than a tolerance
        # versus the incumbent) was removed entirely, not just capped --
        # see prefix_challenger_passes_promotion_gate's own docstring. It
        # was a one-way ratchet by construction (measured 25-40 step cache
        # staleness vs the nominal 5-step cadence), and its original
        # justification (avoiding a token-count hoarding incentive from
        # ranking multiple challengers) no longer applies now that
        # `challenger_attempts` is hard-enforced to exactly 1 above -- there
        # is nothing left to rank. `coverage_tolerance`/`force_promotion_age`
        # config knobs removed along with it (no longer read anywhere).
        self.prefix_refresh_contract_valid_floor = float(
            refresh_cfg.get("contract_valid_floor", 0.7)
        )
        self.prefix_budget_base = int(refresh_cfg.get("budget_base", 128))
        self.prefix_budget_per_session = int(refresh_cfg.get("budget_per_session", 100))
        self.prefix_budget_cap = int(refresh_cfg.get("budget_cap", 4096))
        self.prefix_budget_ratio = float(refresh_cfg.get("budget_ratio", 0.0))
        # One number, not two: the mechanical write-rejection ceiling is now
        # exactly the announced budget the writer is told about in-prompt --
        # no separate "capacity" with slack above it. A prior version used a
        # 1.25x (or, before that, an effectively unbounded intake-based)
        # ceiling above the shown target, which meant the writer was never
        # told the number that actually determined whether its ops got
        # rejected. Any gap between what's shown, what's enforced, and what's
        # rewarded is a hidden relationship the policy can't condition on.
        self.writer_retrieval_topk = int(mcfg.get("writer_retrieval_topk", 24))
        self.judge_retrieval_topk = int(mcfg.get("judge_retrieval_topk", 8))
        self.proposer_retrieval_topk = int(mcfg.get("proposer_retrieval_topk", 24))
        # 2026-09-01: writer working-set retrieval was BM25-only (lexical),
        # unlike the solver's /search endpoint and the multi-hop raw-session
        # retriever, which both already use dense embeddings. Direct user
        # feedback from prior trial: dense outperforms BM25 here. BM25 can
        # only surface entries sharing literal tokens with the new session
        # text, so it structurally can't surface a paraphrase or semantically
        # related entry -- exactly the visibility INDUCTION and DELETE's
        # redundancy-scan need. Independent of multi_hop_cfg (below) since
        # this must work whether or not m7/multi-hop is enabled.
        self.writer_retrieval_dense = bool(mcfg.get("writer_retrieval_dense", True))
        self.writer_retrieval_embedding_model = str(
            mcfg.get("writer_retrieval_embedding_model", "BAAI/bge-small-en-v1.5")
        )
        self.writer_retrieval_embedding_device = str(
            mcfg.get("writer_retrieval_embedding_device", "cpu")
        )
        self._writer_dense_retriever = None
        if self.writer_retrieval_dense:
            from quarl.memsp.stage2_prompts import configure_writer_dense_retrieval

            self._writer_dense_retriever = configure_writer_dense_retrieval(
                self.writer_retrieval_embedding_model,
                self.writer_retrieval_embedding_device,
            )
        self._online_prefixes: Dict[str, Dict[int, List[dict]]] = {}
        # Per-stream LoCoMo source-span provenance retained in the FINAL state
        # of the currently-installed cache. The promotion gate compares this
        # actual training input rather than spans merely emitted at some point
        # during reconstruction. Populated whenever a stream's cache is set
        # (bootstrap or promoted challenger); a retained-incumbent stream
        # keeps its prior value untouched, matching the fact the cache
        # itself didn't change.
        self._online_prefix_coverage: Dict[str, float] = {}
        # Per-stream age of the state that is actually installed. The global
        # `_prefix_refresh_step` tracks the latest ATTEMPT; resetting it when a
        # challenger is rejected must not make a stale incumbent look fresh.
        self._online_prefix_last_promoted_step: Dict[str, int] = {}
        self._prefix_refresh_step = -1
        self._prefix_refresh_requested = False
        self.questions_per_dialog = int(mcfg.get("questions_per_dialog", 4))
        self.writer_hidden_replay_path = mcfg.get("writer_hidden_replay_path")
        self.writer_hidden_replay_max_per_dialog = int(
            mcfg.get("writer_hidden_replay_max_per_dialog", 0)
        )
        if self.writer_hidden_replay_max_per_dialog < 0:
            raise ValueError("memsp.writer_hidden_replay_max_per_dialog must be non-negative")
        # 2026-09-30: coverage probes -- one policy-written recall question per
        # sampled NEW-session turn, joined to the writer's question set so the
        # writer is scored on what it kept, not only on the proposer's few
        # difficulty-picked questions (quarl/memsp/coverage_probe.py). 0 = off.
        self.coverage_probes_per_dialog = int(mcfg.get("coverage_probes_per_dialog", 0))
        if self.coverage_probes_per_dialog < 0:
            raise ValueError("memsp.coverage_probes_per_dialog must be non-negative")
        self.writer_hidden_replay_bank = load_hidden_writer_replay_bank(
            self.writer_hidden_replay_path
        )
        # 2026-09-04: retention is no longer live-generated (see
        # feasible_stage4_qtypes) -- its quota share is instead filled by
        # resampling previously-accepted, solver-verified live proposer
        # questions from this run's own growing reservoir. Keyed by
        # stream_id, same shape as writer_hidden_replay_bank, so it reuses
        # select_hidden_writer_replay's temporal-eligibility/diversity
        # selection unchanged. Proposer-generated only -- never seeded from
        # LoCoMo or any external source (explicit user directive). No
        # fallback: a dialog with nothing eligible this step (reservoir
        # thin, or every candidate's evidence already fell out of the
        # pre-write memory) just tests fewer retention questions that step.
        self._proposer_reservoir: Dict[str, List[dict]] = defaultdict(list)
        if self.writer_hidden_replay_max_per_dialog and not self.writer_hidden_replay_bank:
            raise ValueError(
                "writer hidden replay was requested but writer_hidden_replay_path "
                "did not load any questions"
            )
        self.writer_n = int(self.sp_config.get("proposer", {}).get("n", 4))
        self.data_seed = int(self.config.data.get("seed", 1))
        self.memory_server_url = mcfg.get("memory_server_url", "http://localhost:8100").rstrip("/")
        self.memory_server_timeout_s = float(mcfg.get("memory_server_timeout_s", 90.0))
        self._memory_store_ids: Dict[str, str] = {}
        self._memory_store_revisions: Dict[str, int] = {}
        self._memory_store_ids_lock = threading.Lock()
        self._dense_entry_tokenizer = None
        self.dense_entry_max_tokens = None
        self._load_dense_entry_constraint()
        self.run_namespace = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", str(self.config.trainer.experiment_name)
        )
        # Episode stores are disposable process-local scratch state. A prior
        # trainer used only experiment_name here, so a zombie process and its
        # replacement could reset/commit the same episode ids. The observed
        # "committed after reset" retry then risked erasing whichever process
        # had won the race. Keep deterministic run_namespace for seeds and
        # artifacts, but make the external memory namespace launch-unique.
        self.memory_namespace = f"{self.run_namespace}.{uuid.uuid4().hex}"
        self.require_memory_tokenizer = bool(mcfg.get("require_memory_tokenizer", True))
        # Repurposed as a general gate-concurrency knob (2026-08-07): with
        # gates A/B/C/writer-sufficiency all self-play now, this threads
        # local dict/Python work in _gate_proposals's `finish()`, not judge
        # HTTP calls. Kept under the `judge` config key to avoid a launcher
        # churn for a rename with no behavioral effect.
        self.judge_workers = int(mcfg.get("judge", {}).get("workers", 24))
        # M6.4: memories above this word count are searched. Zero means every
        # solver branch searches, including branches backed by an empty memory.
        self.solver_search_threshold = int(mcfg.get("solver_search_threshold_words", 2500))

        self.stage = int(mcfg.get("stage", 4))
        # Keep one streaming pipeline and expose its scientific controls as
        # switches. This avoids maintaining divergent trainers while preserving
        # frozen-proposer/offline-only ablations.
        assert self.stage == 4, (
            f"memsp.stage={self.stage} is unsupported by this trainer; use stage 4 "
            "and its ablation switches."
        )

        # ---- M7: live gated proposer (self-play, mandatory) ----
        # No offline question pool anymore (removed 2026-07-27, user directive:
        # mixing in questions generated by an old, static, non-self-play pool
        # contradicted the whole self-play premise). Every stage-4 question
        # comes from the live proposer -- see grouped_stage4_question_sources.
        if self.stage == 4:
            import pandas as pd

            m7 = mcfg.get("m7", OmegaConf.create({}))
            self.live_proposer_enabled = bool(m7.get("enable", True))
            assert self.live_proposer_enabled, (
                "memsp.m7.enable=false is unsupported: there is no offline "
                "pool fallback anymore (self-play only)"
            )
            self.live_proposer_train_updates = bool(m7.get("train_updates", True))
            self.qprop_temperature = float(m7.get("temperature", 0.9))
            # One flat penalty for every invalid candidate (unparseable or any
            # gate rejection) -- no per-gate severity ranking, no actionability
            # floor on scored (judge-passing, c=1) candidates: reward there is
            # the raw difficulty measure directly, so a trivially-easy-but-
            # supported question correctly lands near 0 (didn't test the
            # solver's boundary). A judge-UNSUPPORTED (c=0) candidate is now a
            # separate case entirely -- see qprop_coverage_gap_reward below.
            self.qprop_invalid_penalty = float(m7.get("invalid_penalty", -1.0))
            # Extra penalty for a multi-hop/any proposer output that never
            # closes its JSON (non-terminating list loops) and is not a
            # well-formed abstention. 0.0 = historical behaviour.
            self.qprop_parse_failure_penalty = float(
                m7.get("parse_failure_penalty", 0.0)
            )
            # 2026-09-30: ~60% of multi-hop search-proposer trajectories never call
            # search and then abstain or emit an unsupported question; an abstention
            # earned the same 0.0 as a real attempt, so a group of four no-search
            # abstentions carried no gradient toward searching. This penalizes an
            # INVALID multi-hop candidate whose trajectory received no real
            # <information> result (a mechanical trajectory fact, not a semantic
            # rule; abstaining after a real search keeps invalid_penalty).
            # 0.0 = historical behaviour.
            self.qprop_no_search_penalty = float(m7.get("no_search_penalty", 0.0))
            # Coverage-gap credit is experimental, not part of the original
            # solver-F1 proposer objective. Keep it behind an explicit switch
            # so it can be tested as one lever against an F1-only baseline.
            self.qprop_coverage_gap_enable = bool(m7.get("coverage_gap_enable", False))
            self.qprop_coverage_gap_reward = float(m7.get("coverage_gap_reward", 0.5))
            # 2026-09-25: exact-text-duplicate proposals within one dialog
            # now unconditionally share their reward instead of the losers
            # being neutrally excluded -- see the full rationale where this
            # runs, in _compute_qproposer_rewards. No config flag: the
            # duplicate collapse this fixes (93%->49% unique proposal text
            # per run, confirmed via direct log measurement) is not a
            # hypothesis, so there is deliberately no switch that could
            # silently reintroduce it.
            # Writer-gap credit (2026-09-04, behind an explicit flag): an
            # additive, bounded correction so a question with SOME but not
            # all valid writers supporting it isn't either fully excluded
            # (current default) or penalized below the current solver-
            # frontier reward. R = d + lambda*(1-z)*(1-d), where d is the
            # existing solver-difficulty reward (computed only from
            # supporting branches, unchanged) and z is the fraction of
            # CONTRACT-VALID, non-transaction-rejected writer alternatives
            # that supported the question. z=1 -> R=d exactly (unchanged);
            # z=0 -> R=0.5 (was previously fully excluded from the
            # gradient); d=1 -> R=1 regardless of z (a trivially-easy
            # question that every writer nailed isn't worth more just
            # because some writer alternative failed). Computed only when
            # >=2 valid writer alternatives exist for the question --
            # otherwise the comparison is inconclusive and this candidate
            # falls back to the current (non-gap-credit) behavior entirely.
            self.qprop_writer_gap_credit_enable = bool(
                m7.get("writer_gap_credit_enable", False)
            )
            self.qprop_writer_gap_lambda = float(m7.get("writer_gap_lambda", 0.5))
            # 2026-09-08: search-plan credit removed along with the 2-phase
            # multi-hop generation it existed to compensate -- multi-hop is
            # now one trajectory (search + question, live tool calls) that
            # already receives ordinary proposer_reward like every other
            # qtype, so crediting a separate search-plan generation no
            # longer applies. See quarl/memsp/multihop_search_proposer.py.
            # See gate_candidate's own docstring (live_proposer.py) for the
            # full rationale. Default False as of 2026-08-04 (LLM-taste/
            # labeling audits, not sufficiency or correctness checks --
            # dropped per user direction and the Skill-Self-Play precedent,
            # which uses zero LLM-judge gates).
            self.qprop_enable_gate_mh = bool(m7.get("enable_gate_mh", False))
            # Opt-in per-qtype minimum agreement between the candidate-hidden
            # solver's answer and the proposed answer for gate A (0 = off).
            self.qprop_gate_a_agreement_f1 = {
                str(k): float(v)
                for k, v in dict(m7.get("gate_a_agreement_f1", {}) or {}).items()
            }
            self.qprop_gate_mh_require_union_support = bool(
                m7.get("gate_mh_require_union_support", False)
            )
            # Empirical, self-play alternative to gates A/B/C's LLM-judge
            # calls: have the CURRENT SOLVER POLICY actually attempt each
            # candidate (against its own cited evidence for gate_A, the
            # dense question-only closed-corpus audit for gate_B, and an
            # empty bank for gate_C), matching Search Self-Play's real
            # RAG-verification mechanism (arXiv 2510.18821) instead of
            # asking a frozen external judge for its opinion. Was
            # default-False through 2026-08-06 while only gate_A had a
            # verified self-play equivalent; default flipped to True
            # 2026-08-07 once gates B/C did too (see
            # `_solver_verify_gates_abc`, one batched call for all three) --
            # self-play is now the standard, external-judge fallback is
            # opt-in only for whoever still configures a judge
            # endpoint explicitly.
            self.qprop_enable_solver_verification = bool(
                m7.get("enable_solver_verification", True)
            )
            self.qprop_verification_distractors = int(
                m7.get("verification_distractors", 4)
            )
            self.qprop_verification_f1_threshold = float(
                m7.get("verification_f1_threshold", 0.5)
            )
            # 2026-09-04: hard-reject is the proven default. A live multi-hop
            # review found real circular/ungrounded answers (near-zero
            # empirical F1 against an independent solver read) that only
            # Gate A catches; the earlier soft default traced to a since-
            # fixed verification-format bug, and later re-testing found the
            # soft-Gate-A "win" it was based on did not replicate on a newer
            # base (program.md 2026-09-04 gate_a_hard_reject decision).
            self.qprop_gate_a_hard_reject = bool(
                m7.get("gate_a_hard_reject", True)
            )
            self.qprop_gate_b_hard_reject = bool(
                m7.get("gate_b_hard_reject", False)
            )
            # Bare relative time is a precise diagnostic, but its semantic
            # acceptability depends on whether the cited timestamp anchors it
            # and on the desired answer granularity. Preserve the disagreement
            # without assigning an automatic validity label by default.
            # V68/V93: Gate C produced no conclusive rejection across 5,120
            # proposals; every conclusive no-memory prediction was Unknown.
            # Keep generating and persisting the diagnostic, but do not let
            # that tautological path veto a candidate unless an experiment
            # explicitly requests the historical behavior.
            self.qprop_gate_c_hard_reject = bool(
                m7.get("gate_c_hard_reject", False)
            )
            self.qprop_gate_ab_joint_contradiction_hard_reject = bool(
                m7.get("gate_ab_joint_contradiction_hard_reject", False)
            )
            # Gates A/B/C/MH expand each parse-valid candidate into several
            # synthetic solver episodes. Bound each SGLang dispatch while
            # preserving complete candidate/ablation coverage; the independent
            # per-episode rollout count is configured immediately below.
            self.qprop_verification_batch_size = int(
                m7.get("verification_batch_size", 64)
            )
            if self.qprop_verification_batch_size < 1:
                raise ValueError("memsp.m7.verification_batch_size must be >= 1")
            # Verification is inference, not a GRPO estimate. It must not
            # inherit actor_rollout_ref.rollout.n (the solver's training group
            # size), otherwise every A/B/C/MH and writer-sufficiency episode is
            # sampled four times by the current recipe. One deterministic
            # current-policy answer is the explicit default and is separately
            # visible in metrics/config.
            self.verification_rollout_n = int(
                m7.get("verification_rollout_n", 1)
            )
            self.verification_temperature = float(
                m7.get("verification_temperature", 0.0)
            )
            if self.verification_rollout_n < 1:
                raise ValueError("memsp.m7.verification_rollout_n must be >= 1")
            if self.verification_temperature < 0.0:
                raise ValueError("memsp.m7.verification_temperature must be >= 0")
            # Judge-free writer semantic-preservation check (diagnosis doc
            # Steps 16.82/16.83): compares the writer-memory-based answer
            # against K independent, candidate-hidden, privileged-evidence
            # (raw cited spans, not memory) samples from the SAME policy,
            # scored by containment rather than symmetric F1 and excluding
            # mutual-abstention pairs -- not a judge, not an external model.
            # Default false: offline-validated (writer-side +27.7pt
            # discrimination gap, proposer-side +3.9pt) but not yet live-
            # tested. Falls back to the existing proposer-answer-vs-F1 check
            # for any task whose question carries no raw evidence spans.
            self.writer_semantic_preservation_check = bool(
                m7.get("writer_semantic_preservation_check", False)
            )
            self.writer_semantic_preservation_k = int(
                m7.get("writer_semantic_preservation_k", 8)
            )
            self.writer_semantic_preservation_temperature = float(
                m7.get("writer_semantic_preservation_temperature", 0.8)
            )
            self.writer_semantic_preservation_threshold = float(
                m7.get("writer_semantic_preservation_threshold", 0.5)
            )
            if self.writer_semantic_preservation_k < 1:
                raise ValueError(
                    "memsp.m7.writer_semantic_preservation_k must be >= 1"
                )
            if not 0.0 <= self.writer_semantic_preservation_threshold <= 1.0:
                raise ValueError(
                    "memsp.m7.writer_semantic_preservation_threshold must be "
                    "in [0, 1]"
                )
            # Which solver branches reach the update. See
            # `solver_branch_filter` in rl_config.yaml for the measured
            # behaviour of each mode. Default "judge" = no behavior change.
            self.solver_branch_filter = str(
                mcfg.get("solver_branch_filter", "frontier")
            ).lower()
            if self.solver_branch_filter not in (
                "judge", "solvable", "none", "frontier"
            ):
                raise ValueError(
                    "memsp.solver_branch_filter must be one of "
                    "'judge', 'solvable', 'frontier', 'none'; got "
                    f"{self.solver_branch_filter!r}"
                )
            self.frontier_lo = float(mcfg.get("frontier_lo", 0.05))
            self.frontier_hi = float(mcfg.get("frontier_hi", 0.95))
            if not 0.0 <= self.frontier_lo <= self.frontier_hi <= 1.0:
                raise ValueError(
                    "memsp.frontier_lo/frontier_hi must satisfy 0 <= lo <= hi <= 1"
                )
            # SSP paper: proposer = REINFORCE (global baseline), solver = GRPO
            self.qprop_adv_estimator = str(m7.get("adv_estimator", "reinforce_plus_plus"))
            self.qprop_reward_type = str(m7.get("reward_type", "one_minus_acc"))
            # 2026-09-29: per-branch success threshold for the difficulty
            # reward's `s` (see rl_config.yaml m7.difficulty_success_threshold
            # for the measurement behind it). 0 = legacy mean lenient F1.
            self.qprop_difficulty_success_threshold = float(
                m7.get("difficulty_success_threshold", 0.0) or 0.0
            )
            if not 0.0 <= self.qprop_difficulty_success_threshold <= 1.0:
                raise ValueError(
                    "memsp.m7.difficulty_success_threshold must be in [0, 1]; got "
                    f"{self.qprop_difficulty_success_threshold!r}"
                )
            # Candidate sampling and writer alternatives serve different purposes.
            # Keep them independent: low gate pass rates need more proposal attempts,
            # while writer GRPO only needs enough alternatives for within-group signal.
            self.qprop_n = int(m7.get("n_candidates", self.writer_n))
            if self.qprop_n < 2:
                raise ValueError("memsp.m7.n_candidates must be >= 2")
            # distractor_spans/necessity_samples used to size the judge-based
            # gate_A/gate_C calls; both gates are self-play now (see
            # `_solver_verify_gates_abc`, which uses
            # qprop_verification_distractors and an empty bank respectively)
            # so only the optional gate-D ablation's lexical threshold remains
            # here. Cross-step novelty (Gate D as it originally existed --
            # comparing this step's candidates against a growing buffer of
            # every prior step's accepted questions) was removed entirely on
            # 2026-09-15 per explicit user direction: over-engineered, and
            # the 4*s*(1-s) proposer reward already decays a repeated EXACT
            # question toward the global REINFORCE++ baseline as the solver
            # masters it, so a hand-rolled cross-step blocker was solving a
            # problem the reward already self-corrects (see this date's
            # program.md entry). What real audit data (a step's own output
            # padded with paraphrases like "what event is in the photo Jon
            # shared" worded 4 different ways) actually showed was a
            # same-step problem, which cross-step novelty wouldn't even have
            # caught -- see qprop_same_step_semantic_dedup below.
            gates = mcfg.get("gates", OmegaConf.create({}))
            # Same-step paraphrase dedup: computes the FULL pairwise
            # duplicate graph for one step's own candidates (scoped to pairs
            # sharing evidence_ids -- a mechanical, zero-false-positive
            # pre-filter, not a text-similarity heuristic) via one batched
            # solver-as-judge SAME/DIFFERENT pass, before any exclusion
            # decision is made -- see the same-step block in
            # _gate_proposals and cluster_duplicate_pairs (batching.py) for
            # why this is safe despite same-batch dedup's usual
            # rollout-order-dependence risk (see select_diverse_questions's
            # own docstring): the decision here never depends on which
            # candidate happens to be checked first, because the graph is
            # complete before anything is excluded.
            # 2026-09-29: qtypes for which an `incorrect` answer-form verdict
            # fails gate A (see apply_answer_form_hard_reject). 2026-09-30: the
            # check runs only for these qtypes -- a verdict nothing reads is
            # not computed (was `answer_form_shadow`, one policy call per
            # gate-A candidate, recorded only).
            self.qprop_answer_form_hard_reject_qtypes = frozenset(
                str(q) for q in (m7.get("answer_form_hard_reject_qtypes") or [])
            )
            # 2026-09-29: flag-gated single-hop prompt variant asking for
            # clause-shaped answers in the speaker's own words (see
            # live_proposer.SINGLE_HOP_CLAUSE_ANSWERS).
            from quarl.memsp import live_proposer as _live_proposer
            _live_proposer.SINGLE_HOP_CLAUSE_ANSWERS = bool(
                m7.get("single_hop_clause_answers", False)
            )
            self.qprop_same_step_semantic_dedup = bool(
                gates.get("same_step_semantic_dedup", False)
            )
            self._gate_cfg = {
                "dedup_threshold": float(gates.get("dedup_sim_threshold", 0.7)),
            }
        if self.stage == 4:
            import pandas as pd

            sessions_path = m7.get("sessions_parquet", None) or os.path.join(
                os.environ.get("REPO_DIR", "."), "data/streams/locomo_sessions.parquet"
            )
            sdf = pd.read_parquet(sessions_path)
            # Resolve stream membership from the configured datasets, but never
            # use their deepest existing window to shorten a conversation.  Final
            # validation asks questions about the complete conversation, and a
            # stage-4 training row may start at every session.  The old max(k+j)
            # scope made absent dataset rows silently erase late raw evidence.
            train_infos: Dict[str, List[dict]] = {}
            validation_infos: Dict[str, List[dict]] = {}
            # Held-out test files (memsp.final_test_files), evaluated once on the
            # final in-memory model. Only the paths are recorded here; their
            # windows, sessions and questions are read inside _final_test_memsp.
            self._final_test_files = list(mcfg.get("final_test_files", None) or [])
            self._sessions_path = sessions_path
            for split, data_files, destination in (
                ("training", list(self.config.data.train_files), train_infos),
                ("validation", list(self.config.data.val_files), validation_infos),
            ):
                stale_j_rows = 0
                for data_path in dict.fromkeys(map(str, data_files)):
                    infos = pd.read_parquet(data_path, columns=["extra_info"])["extra_info"]
                    for info in infos:
                        sid = str(info["stream_id"])
                        k, j = int(info.get("k", 0)), int(info.get("j", 1))
                        if k < 0 or j < 1:
                            raise ValueError(
                                f"invalid {split} window for {sid}: k={k}, j={j}"
                            )
                        # 2026-09-09: every training/validation row is exactly
                        # one real session -- never allowed past this point,
                        # regardless of what an already-built dataset file's
                        # own `j` column says (stage4_window_schedule used to
                        # draw j in {1,2}; it now always emits 1, but an
                        # existing parquet built before that fix can still
                        # carry old j=2 rows). Normalizing here, once, at
                        # load time -- rather than trusting every downstream
                        # reader to independently re-derive/re-clamp it -- is
                        # what "not allowed anywhere" actually means: nothing
                        # past this line can ever observe j!=1. See
                        # program.md 2026-09-09 for the real trajectory this
                        # was fixed in response to.
                        info = dict(info)
                        if j != 1:
                            stale_j_rows += 1
                            info["j"] = 1
                        destination.setdefault(sid, []).append(info)
                if stale_j_rows:
                    logger.warning(
                        "%s dataset carries %d row(s) with a stale j!=1 window "
                        "(pre-2026-09-09 stage4_window_schedule); normalized to "
                        "j=1 at load time. Rebuild the dataset to drop this "
                        "warning.", split, stale_j_rows,
                    )
            requested_streams = set(train_infos) | set(validation_infos)

            # stream_id -> complete ordered raw conversation
            self.stream_sessions: Dict[str, List[dict]] = {}
            self._train_val_stream_ids = set(requested_streams)
            for r in sdf.sort_values("session_idx").itertuples():
                sess = json.loads(r.sessions)
                sid = str(r.stream_id)
                if sid in requested_streams:
                    self.stream_sessions.setdefault(sid, []).extend(sess)

            missing_streams = requested_streams - set(self.stream_sessions)
            if missing_streams:
                raise RuntimeError(
                    f"configured streams missing from {sessions_path}: {sorted(missing_streams)}"
                )
            for split, split_infos in (
                ("training", train_infos), ("validation", validation_infos)
            ):
                for sid, infos in split_infos.items():
                    n_sessions = len(self.stream_sessions[sid])
                    out_of_range = sorted({
                        (int(info.get("k", 0)), int(info.get("j", 1)))
                        for info in infos
                        if int(info.get("k", 0)) + int(info.get("j", 1)) > n_sessions
                    })
                    if out_of_range:
                        raise RuntimeError(
                            f"{split} windows exceed the complete {sid} timeline "
                            f"({n_sessions} sessions): {out_of_range}"
                        )
            # Validation-only runs never optimize on the configured training
            # dataset.  It is still loaded above to satisfy the common RL data
            # interface and its windows are range-checked, but requiring every
            # possible training-session start here made a pure evaluation fail
            # on an otherwise harmless placeholder split.  Keep the strict
            # completeness invariant for actual Stage-4 training only.
            val_only = bool(self.config.trainer.get("val_only", False))
            if (
                not val_only
                and bool(mcfg.get("require_full_training_windows", True))
            ):
                for sid, sessions in self.stream_sessions.items():
                    if sid not in train_infos:
                        continue
                    starts = {int(info.get("k", 0)) for info in train_infos[sid]}
                    missing_starts = sorted(set(range(len(sessions))) - starts)
                    if missing_starts:
                        raise RuntimeError(
                            f"training data omits session-start windows for {sid}: "
                            f"{missing_starts}. Rebuild the stage-4 dataset without "
                            "--require-stored-probes; raw conversations are never truncated."
                        )
            # multi_hop's generation instructions are fully implemented
            # (question_factory.GEN_INSTRUCTIONS) and IS a key in this quota,
            # but real-training/audit data (2026-09-01) shows the equal-weight
            # quota above massively under-realizes it in practice: audit-041
            # measured candidate_share=6.25% against a 25% target -- multi_hop
            # bundles (a genuine query-linked cross-time pair, see
            # feasible_stage4_qtypes) are simply far rarer to find than a
            # same-session single_hop/temporal/retention opportunity, so most
            # windows renormalize multi_hop's weight away entirely. Validation
            # is ~22-29% multi_hop, so the realized training exposure and the
            # scored exposure badly mismatch -- likely the single biggest
            # uncorrected explanation for multi_hop staying the weakest qtype
            # (F1 0.16-0.38) across every arm this session, independent of the
            # retrieval/prompt fixes already made. Boosted multi_hop's target
            # weight well above parity (0.25->0.40, others rebalanced down) to
            # bias whichever windows DO have a feasible multi_hop bundle
            # toward actually using it, partially compensating for the much
            # lower feasibility rate rather than pretending equal nominal
            # weight produces equal realized exposure.
            #
            # open_domain has no implemented generation instruction at all.
            # Its LoCoMo solver contract (SOLVER_QTYPE_RULES["open_domain"])
            # is public-knowledge inference from a retrieved personal fact
            # (e.g. a stored city maps to its country) -- NOT enumeration --
            # so building real generation+verification for it is a genuine
            # new feature (extracting facts with a well-known public mapping,
            # then verifying the inferred label), not a quota tweak.
            # Deliberately deferred rather than rushed: a wrong first attempt
            # would inject bad/unanswerable training questions, which is
            # worse than the current known gap. Left as a documented,
            # intentional gap, matching this comment's own prior verdict.
            self.stage4_quota = dict(m7.get(
                "stage4_quota",
                {"single_hop": 0.20, "multi_hop": 0.40, "temporal": 0.20, "retention": 0.20},
            ))
            # Multi-hop proposer retrieval has its own explicit top-k settings:
            # solver-topk experiments must not also multiply the proposer's
            # evidence bundle. Keep the backend aligned with the resolved solver
            # tool, but never inherit its top-k. The global cap is retained only
            # for backward-compatible audit metadata; generation consumes the
            # per-query result lists and never flattens them into that union.
            mh_cfg = m7.get("multi_hop", OmegaConf.create({}))
            search_topk = int(mh_cfg.get("retrieval_topk", 8))
            global_search_topk = int(mh_cfg.get("global_retrieval_topk", 24))
            search_backend = str(mh_cfg.get("retrieval_backend", "dense"))
            raw_session_embedding_model = str(
                mh_cfg.get("raw_session_embedding_model", "BAAI/bge-small-en-v1.5")
            )
            raw_session_embedding_device = str(
                mh_cfg.get("raw_session_embedding_device", "cpu")
            )
            search_min_score = float(mh_cfg.get("min_score", 0.0))
            search_dense_query_prefix = str(
                mh_cfg.get("dense_query_prefix", "")
            )
            search_dense_weight = float(mh_cfg.get("dense_weight", 0.5))
            if search_topk < 1 or global_search_topk < 1:
                raise ValueError(
                    "memsp.m7.multi_hop retrieval_topk and "
                    "global_retrieval_topk must both be at least 1"
                )
            tool_path = OmegaConf.select(
                self.config,
                "actor_rollout_ref.rollout.multi_turn.tool_config_path",
                default=None,
            )
            if tool_path and os.path.exists(str(tool_path)):
                resolved_tools = OmegaConf.load(str(tool_path)).get("tools", [])
                for tool in resolved_tools:
                    if str(tool.get("class_name", "")).endswith("MemorySearchTool"):
                        tool_cfg = tool.get("config", {})
                        search_backend = str(tool_cfg.get("backend", search_backend))
                        search_min_score = float(
                            tool_cfg.get("min_score", search_min_score)
                        )
                        search_dense_query_prefix = str(
                            tool_cfg.get(
                                "dense_query_prefix", search_dense_query_prefix
                            )
                        )
                        search_dense_weight = float(
                            tool_cfg.get("dense_weight", search_dense_weight)
                        )
                        break
            if search_backend != "dense":
                raise ValueError(
                    "MemSP forbids BM25 and hybrid retrieval; "
                    f"multi-hop backend must be dense, got {search_backend!r}"
                )
            if not raw_session_embedding_model.strip():
                raise ValueError(
                    "memsp.m7.multi_hop.raw_session_embedding_model is required"
                )
            if search_min_score < 0.0:
                raise ValueError("memsp.m7.multi_hop min_score must be nonnegative")
            if not 0.0 <= search_dense_weight <= 1.0:
                raise ValueError(
                    "memsp.m7.multi_hop dense_weight must be in [0, 1]"
                )
            self.multi_hop_cfg = {
                "retrieval_topk": search_topk,
                "global_retrieval_topk": global_search_topk,
                "retrieval_backend": search_backend,
                "min_score": search_min_score,
                "dense_query_prefix": search_dense_query_prefix,
                "dense_weight": search_dense_weight,
                "raw_session_embedding_model": raw_session_embedding_model,
                "raw_session_embedding_device": raw_session_embedding_device,
                # The active proposer searches immutable raw prefix turns.  The
                # legacy retrieval fields above remain for solver parity and
                # frozen-run replay, but no writer summary selects the
                # generation evidence. Three operator-focused searches each expose up to
                # three exact hits to one semantic selection pass. Retrieval
                # therefore supplies alternatives rather than silently choosing
                # a current--historical pair or multiplying rationalization
                # attempts over each merely topical hit.
                "generation_architecture": str(
                    mh_cfg.get(
                        "generation_architecture",
                        "raw_session_literal_plan_then_format",
                    )
                ),
                # Variable-arity extract-then-independently-link graph
                # architecture (quarl/memsp/multihop_graph.py), added
                # 2026-08-29. Node/edge stages are generation-only (temperature
                # 0.0, no PPO credit) exactly like the literal pipeline's plan
                # stage; only the shared formatter call is PPO-trainable.
                "graph_node_max_tokens": int(mh_cfg.get("graph_node_max_tokens", 8192)),
                "graph_edge_max_tokens": int(mh_cfg.get("graph_edge_max_tokens", 6144)),
                "graph_node_retries": int(mh_cfg.get("graph_node_retries", 1)),
                "graph_edge_retries": int(mh_cfg.get("graph_edge_retries", 1)),
                "graph_require_relation_kind_compatibility": bool(mh_cfg.get(
                    "graph_require_relation_kind_compatibility", False
                )),
                # Open-vocabulary category grouping architecture
                # (quarl/memsp/multihop_open_category.py), added 2026-09-02.
                # Same node-extraction discipline as the graph architecture,
                # but the relation between nodes is discovered by pure-code
                # dense-embedding grouping on a model-authored category
                # label instead of 3 LLM calls (discover/challenge/
                # necessity) -- see that module's own docstring for why.
                # Validated standalone against 400 real LoCoMo candidate
                # sets (program.md, 2026-09-02) before this wiring; node
                # extraction is generation-only (temperature 0.0, no PPO
                # credit), exactly like the graph architecture's own node
                # stage -- only the shared formatter call is PPO-trainable.
                "open_category_similarity_threshold": float(
                    mh_cfg.get("open_category_similarity_threshold", 0.78)
                ),
                "open_category_max_group_size": int(
                    mh_cfg.get("open_category_max_group_size", 3)
                ),
                "open_category_node_max_tokens": int(
                    mh_cfg.get("open_category_node_max_tokens", 8192)
                ),
                "open_category_node_retries": int(
                    mh_cfg.get("open_category_node_retries", 1)
                ),
            }
            if self.multi_hop_cfg["generation_architecture"] not in (
                "raw_session_free_synthesis",
                # 2026-09-03: the plan/relation-taxonomy architectures below
                # are disabled completely (program.md 2026-09-03 "DECISION:
                # remove graph/relation multi-hop machinery") -- multi_hop
                # tasks are hardcoded to raw_session_free_synthesis
                # regardless of this config value (see the
                # "generation_architecture" hardcoding note in
                # _propose_questions). Kept accepted here only so an old
                # launch script's config value doesn't hard-crash startup;
                # it has no effect on what actually runs.
                "raw_session_literal_plan_then_format",
                "raw_session_graph_discovery",
                "raw_session_open_category",
            ):
                raise ValueError(
                    "only raw_session_free_synthesis is supported for multi-hop "
                    "generation; writer-summary one-shot generation failed the "
                    "acceptance audit"
                )
            if self.multi_hop_cfg["graph_node_retries"] < 0:
                raise ValueError("multi-hop graph_node_retries must be >= 0")
            if self.multi_hop_cfg["graph_edge_retries"] < 0:
                raise ValueError("multi-hop graph_edge_retries must be >= 0")
            if self.multi_hop_cfg["graph_node_max_tokens"] < 1:
                raise ValueError("multi-hop graph_node_max_tokens must be >= 1")
            if self.multi_hop_cfg["graph_edge_max_tokens"] < 1:
                raise ValueError("multi-hop graph_edge_max_tokens must be >= 1")
            # 2026-09-08: was a `live_questions_max` cap (default
            # questions_per_dialog) enforced in select_diverse_questions.
            # Removed: measured on writer8's real proposer_candidates, valid
            # candidates per (dialog, window) unit never exceeded 16 across
            # 160 real units (mean 8.96, max 16) -- the cap never actually
            # bound on volume. The entire valid-vs-selected gap (1434 vs 948)
            # came from the fuzzy dedup logic in select_diverse_questions,
            # which is also removed (see batching.py's 2026-09-08 comment).
            # Every valid candidate now gets a solver slot; a dialog with no
            # valid candidates is still excluded from writer losses, and a
            # dialog whose valid count exceeds questions_per_dialog is no
            # longer truncated to it.
            # Official end-to-end validation is conversation-level, not a mean
            # over independently seeded episode windows.  Keep the validation
            # stream ids and grounded LoCoMo questions here; _validate_memsp
            # rebuilds one cumulative policy-written memory per stream and asks
            # every official category 1/2/4 question only after the final session.
            self._validation_stream_ids = list(validation_infos)

            locomo_path = os.path.join(
                os.environ.get("REPO_DIR", "."), "data/raw/locomo10.json"
            )
            self._streaming_validation_questions = self._official_locomo_questions(
                self._validation_stream_ids, self.stream_sessions
            )
            missing_questions = set(self._validation_stream_ids) - set(
                self._streaming_validation_questions
            )
            if missing_questions:
                raise RuntimeError(
                    "missing official streaming validation questions for "
                    f"{sorted(missing_questions)} in {locomo_path}"
                )

            print(f"[MemSP] stage 4: live proposer enabled={self.live_proposer_enabled}; "
                  f"train updates={self.live_proposer_train_updates}; "
                  f"estimators=qproposer:{self.qprop_adv_estimator},"
                  f"writer:{self.writer_adv_estimator},"
                  f"solver:{self.config.algorithm.adv_estimator}; "
                  f"{len(self.stream_sessions)} streams, qprop_n={self.qprop_n}, "
                  f"unique live questions uncapped; "
                  f"streaming val={self._validation_stream_ids}")

        self._factory = None  # lazily constructed; gate_D dedup state only (see `factory` property)

        status = self._mem("status", {})
        if self.require_memory_tokenizer and not status.get("tokenizer_enabled"):
            raise RuntimeError(
                "Memory server is using whitespace counts. Restart it with "
                "--tokenizer equal to actor_rollout_ref.model.path."
            )
        actor_tokenizer = os.path.realpath(str(self.config.actor_rollout_ref.model.path))
        server_tokenizer = os.path.realpath(str(status.get("tokenizer_name") or ""))
        if self.require_memory_tokenizer and server_tokenizer != actor_tokenizer:
            raise RuntimeError(
                "Memory server tokenizer does not match the actor snapshot: "
                f"server={server_tokenizer!r}, actor={actor_tokenizer!r}"
            )
        print(f"[MemSP] memory budget counter: {status.get('tokenizer_name') or 'whitespace'}")

    @property
    def factory(self):
        """Gate_D (exact-text novelty dedup) state holder only.

        Gates A/B/C used to route through this Factory's judge-calling
        methods against a frozen external judge endpoint; as of 2026-08-07
        all three are empirical self-play checks against the CURRENT solver
        policy instead (`_solver_verify_gates_abc` below, one batched call
        for all three), so this property no longer needs a judge
        base_url/model at all -- see Factory.__init__'s own docstring in
        question_factory.py.
        """
        if self._factory is None:
            from quarl.memsp.question_factory import Factory

            self._factory = Factory(dedup_threshold=self._gate_cfg["dedup_threshold"])
        return self._factory

    def _memsp_checkpoint_state_path(self) -> str:
        return os.path.join(
            self.config.trainer.default_local_dir,
            f"global_step_{self.global_steps}",
            "memsp_state.json",
        )

    def _save_checkpoint(self):
        """Save base PPO state plus the stateful Gate-D novelty window,
        the retention reservoir, and the installed prefix caches.

        version 1->2 (2026-09-04): the reservoir and online prefixes were
        silently dropped on every resume -- a resumed trainer restarted its
        entire self-generated retention curriculum and had to re-bootstrap
        every stream's prefix cache from scratch. Neither is exercised by
        any run so far (all launches use resume_mode=disable), so this is a
        latent-but-real gap being closed, not a fix for an observed failure.

        version 2->3 (2026-09-04, independent review caught two more real
        gaps in the same area): (a) `_online_prefix_coverage`,
        `_prefix_refresh_step`, and `_prefix_refresh_requested` were still
        never saved, so a resumed trainer's first post-resume refresh had
        no incumbent coverage to compare a challenger against -- the
        coverage-regression check silently no-ops the first time. (b)
        `_online_prefixes[sid]` is `Dict[int, List[dict]]` (session index ->
        entries), but JSON always stringifies dict keys; on load `max(snapshot)`
        (`_latest_snapshot_entries`) became a LEXICOGRAPHIC string max, wrong
        for any stream with >=10 sessions (`max(["9","10"])=="9"`). Keys are
        now explicitly round-tripped back to int on load.

        version 3->4 (2026-09-05): the promotion gate now persists final
        retained-provenance coverage rather than emitted-operation coverage.
        Version-3 checkpoints are migrated from their restored snapshots so
        incomparable measurements are never silently mixed.

        version 4->5 (2026-09-06): persist each stream's last accepted-prefix
        step separately from the last refresh-attempt step. A rejected
        challenger does not make the incumbent policy state younger.
        """
        result = super()._save_checkpoint()
        reservoir = getattr(self, "_proposer_reservoir", {})
        prefixes = getattr(self, "_online_prefixes", {})
        payload = {
            # 2026-09-15: version 6 drops gate_d_dedup_buffers -- cross-step
            # Gate D (the mechanism that buffer served) was removed
            # entirely per explicit user direction; same-step semantic
            # dedup keeps no cross-step state to persist.
            "version": 6,
            "proposer_reservoir": {
                str(stream_id): list(entries)
                for stream_id, entries in reservoir.items()
            },
            "online_prefixes": {
                str(sid): {str(k): v for k, v in snapshot.items()}
                for sid, snapshot in prefixes.items()
            },
            "online_prefix_retained_coverage": dict(
                getattr(self, "_online_prefix_coverage", {})
            ),
            "online_prefix_last_promoted_step": dict(
                getattr(self, "_online_prefix_last_promoted_step", {})
            ),
            "prefix_refresh_step": int(getattr(self, "_prefix_refresh_step", -1)),
            "prefix_refresh_requested": bool(
                getattr(self, "_prefix_refresh_requested", False)
            ),
        }
        path = self._memsp_checkpoint_state_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary_path = f"{path}.tmp-{os.getpid()}"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
        os.replace(temporary_path, path)
        return result

    def _load_checkpoint(self):
        """Restore PPO state and the Gate-D novelty window together."""
        result = super()._load_checkpoint()
        if self.config.trainer.resume_mode == "disable" or self.global_steps <= 0:
            return result
        path = self._memsp_checkpoint_state_path()
        if not os.path.exists(path):
            logger.warning(
                "MemSP checkpoint has no memsp_state.json; proposer "
                f"reservoir/prefix history cannot be restored from {path}"
            )
            return result
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        version = payload.get("version")
        if version not in (1, 2, 3, 4, 5, 6):
            raise RuntimeError(
                "unsupported MemSP checkpoint state version: "
                f"{payload.get('version')!r}"
            )
        if version >= 2:
            reservoir = payload.get("proposer_reservoir")
            if not isinstance(reservoir, dict):
                raise RuntimeError("invalid proposer_reservoir checkpoint payload")
            self._proposer_reservoir = defaultdict(list, {
                str(stream_id): list(entries)
                for stream_id, entries in reservoir.items()
            })
            prefixes = payload.get("online_prefixes")
            if not isinstance(prefixes, dict):
                raise RuntimeError("invalid online_prefixes checkpoint payload")
            if version >= 3:
                # Round-trip session-index keys back to int -- JSON forced
                # them to strings on save (see _save_checkpoint's own
                # version 2->3 note); _latest_snapshot_entries's
                # `snapshot[max(snapshot)]` needs a real numeric max.
                self._online_prefixes = {
                    str(sid): {int(k): v for k, v in snapshot.items()}
                    for sid, snapshot in prefixes.items()
                }
                if version >= 4:
                    self._online_prefix_coverage = dict(
                        payload.get("online_prefix_retained_coverage") or {}
                    )
                else:
                    # Version 3 stored emitted-operation coverage. It is not
                    # comparable with final retained provenance, so migrate it
                    # exactly from the restored prefix snapshots and sessions.
                    self._online_prefix_coverage = {
                        sid: prefix_retained_source_span_coverage(
                            _latest_snapshot_entries(snapshot),
                            self.stream_sessions.get(sid, []),
                        )
                        for sid, snapshot in self._online_prefixes.items()
                    }
                self._prefix_refresh_step = int(
                    payload.get("prefix_refresh_step", -1)
                )
                if version >= 5:
                    self._online_prefix_last_promoted_step = {
                        str(sid): int(step)
                        for sid, step in (
                            payload.get("online_prefix_last_promoted_step") or {}
                        ).items()
                    }
                else:
                    # Version 4 cannot distinguish promotion from attempt age.
                    # Preserve the best available bound rather than fabricate
                    # per-stream history that was never stored.
                    self._online_prefix_last_promoted_step = {
                        sid: self._prefix_refresh_step
                        for sid in self._online_prefixes
                    }
                self._prefix_refresh_requested = bool(
                    payload.get("prefix_refresh_requested", False)
                )
            else:
                # version 2: keys are known-broken (string session indices,
                # never fixed on the writer side either) -- restoring them
                # as-is would just carry the bug forward silently. No
                # version-2 checkpoint has ever been produced by a real
                # multi-session run (checkpointing has never been exercised
                # outside today's own testing), so there is nothing real to
                # preserve; start these three fresh instead of restoring a
                # value we know is wrong.
                self._online_prefixes = {}
        # version <= 5 checkpoints may still carry gate_d_dedup_buffers from
        # the now-removed cross-step Gate D. Nothing reads
        # factory.dedup_buffers live anymore, so it is intentionally not
        # restored -- just accepted and ignored for old-checkpoint
        # compatibility rather than erroring.
        return result

    # ------------------------------------------------------------- memory ops

    def _mem(self, endpoint: str, payload: dict) -> dict:
        # Bind every lifecycle operation after the first successful write to
        # the server-issued store identity. If another process resets and
        # recreates the same episode name, stale commit/reset/search calls now
        # fail with HTTP 409 instead of mutating or reading the replacement.
        if not hasattr(self, "_memory_store_ids"):
            self._memory_store_ids = {}
            self._memory_store_revisions = {}
            self._memory_store_ids_lock = threading.Lock()
        elif not hasattr(self, "_memory_store_revisions"):
            self._memory_store_revisions = {}
        payload = dict(payload)
        episode_id = payload.get("episode_id")
        if episode_id and endpoint in {"write", "commit", "dump", "search", "reset"}:
            with self._memory_store_ids_lock:
                expected_store_id = self._memory_store_ids.get(episode_id)
                expected_revision = self._memory_store_revisions.get(episode_id)
            if expected_store_id is not None:
                payload["store_id"] = expected_store_id
        else:
            expected_store_id = None
            expected_revision = None
        url = f"{self.memory_server_url}/{endpoint}"
        r = requests.get(url, timeout=self.memory_server_timeout_s) if endpoint == "status" else requests.post(
            url, json=payload, timeout=self.memory_server_timeout_s
        )
        r.raise_for_status()
        result = r.json()
        if not isinstance(result, dict):
            raise RuntimeError(f"memory {endpoint} returned a non-object response")
        if endpoint != "write" and result.get("ok") is not True:
            raise RuntimeError(
                f"memory {endpoint} returned unsuccessful response: {result}"
            )
        if endpoint in {"commit", "dump", "search"} or (
            endpoint == "write" and result.get("ok") is True
        ):
            if (
                not isinstance(result.get("store_id"), str)
                or re.fullmatch(r"[0-9a-f]{32}", result["store_id"]) is None
                or type(result.get("revision")) is not int
                or result["revision"] < 0
            ):
                raise RuntimeError(
                    f"memory {endpoint} response lacks lifecycle metadata"
                )
        if episode_id:
            if endpoint == "reset" and result.get("ok"):
                with self._memory_store_ids_lock:
                    self._memory_store_ids.pop(episode_id, None)
                    self._memory_store_revisions.pop(episode_id, None)
            else:
                observed_store_id = result.get("store_id")
                observed_revision = result.get("revision")
                if observed_store_id is not None:
                    with self._memory_store_ids_lock:
                        expected_store_id = self._memory_store_ids.get(episode_id)
                        expected_revision = self._memory_store_revisions.get(episode_id)
                        if (
                            expected_store_id is not None
                            and observed_store_id != expected_store_id
                        ):
                            raise RuntimeError(
                                "memory store identity changed for "
                                f"{episode_id}: expected {expected_store_id}, "
                                f"got {observed_store_id}"
                            )
                        if expected_revision is not None and observed_revision is not None:
                            allowed_revisions = (
                                {expected_revision, expected_revision + 1}
                                if endpoint == "write" and result.get("ok") is True
                                else {expected_revision}
                            )
                            if observed_revision not in allowed_revisions:
                                raise RuntimeError(
                                    "memory revision changed unexpectedly for "
                                    f"{episode_id}: expected {sorted(allowed_revisions)}, "
                                    f"got {observed_revision}"
                                )
                        self._memory_store_ids[episode_id] = observed_store_id
                        if observed_revision is not None:
                            self._memory_store_revisions[episode_id] = observed_revision
        return result

    def _load_dense_entry_constraint(self) -> None:
        """Load the retrieval encoder's exact per-entry token boundary.

        Prefix refresh writes locally, so without this it bypasses the memory
        server's write-time guard and can cache a bank that later crashes when
        seeded for multi-hop retrieval. Refuse a silently approximate counter.
        """
        status = self._mem("status", {})
        if not status.get("dense_retrieval_enabled"):
            return
        if status.get("dense_document_chunking_enabled"):
            return
        limit = status.get("dense_max_position_tokens")
        model_path = status.get("dense_encoder_model_path")
        if not (isinstance(limit, (int, float)) and limit > 0):
            return  # API encoders need not expose a fixed architectural limit.
        if not model_path:
            raise RuntimeError(
                "memory server reports a fixed dense entry limit without its tokenizer path"
            )
        from transformers import AutoTokenizer
        try:
            self._dense_entry_tokenizer = AutoTokenizer.from_pretrained(
                model_path, use_fast=True, trust_remote_code=True
            )
        except Exception as exc:
            raise RuntimeError(
                "could not load the memory server's dense tokenizer; refusing to "
                "build prefix memories with an unenforced entry limit"
            ) from exc
        self.dense_entry_max_tokens = int(limit)

    def _dense_entry_token_count(self, text: str) -> int:
        if self._dense_entry_tokenizer is None:
            return 0
        return len(self._dense_entry_tokenizer(text, truncation=False)["input_ids"])

    def _retrieve_multihop_memory_ids(
        self,
        window_id: str,
        memory_entries: list,
        current_turns: list,
        budget_tokens: int,
    ) -> tuple[list, int, list]:
        """Retrieve history while preserving which current query found it.

        Every exact current turn is one query. Results are interleaved by rank
        across queries, deduplicated only by exact memory ID, and capped once
        globally. No semantic merging, score fusion, query rewriting, or
        token-length selection is performed. Returns (globally selected IDs,
        unique candidate count before the global cap, per-current-turn search
        results).  The first two values preserve artifact compatibility; the
        aligned result lists build the actual query-linked evidence bundles.
        """
        if not memory_entries or not current_turns:
            return [], 0, []
        episode_id = (
            f"{getattr(self, 'memory_namespace', self.run_namespace)}::"
            f"{window_id}::multihop_retrieval::s{self.global_steps}"
        )
        self._mem("reset", {"episode_id": episode_id})
        try:
            from quarl.memsp.stage2_prompts import entry_to_add_seed_op
            seeded = [entry_to_add_seed_op(entry) for entry in memory_entries]
            written = self._mem("write", {
                "episode_id": episode_id,
                "entries": seeded,
                "budget_tokens": int(budget_tokens),
                # Reconstructing an already-existing memory state for read-only search,
                # not new writer content requiring the reconstruction-only id/history fields.
                "reconstruction_write": True,
            })
            if not written.get("ok"):
                raise RuntimeError(
                    f"Could not seed multi-hop retrieval store for {window_id}: "
                    f"{written.get('error')}"
                )
            self._mem("commit", {"episode_id": episode_id})
            from quarl.memsp.live_proposer import (
                filter_multihop_search_results,
                multihop_search_queries,
            )
            searched = self._mem("search", {
                "episode_id": episode_id,
                "queries": multihop_search_queries(current_turns),
                "topk": self.multi_hop_cfg["retrieval_topk"],
                "backend": self.multi_hop_cfg["retrieval_backend"],
                "min_score": self.multi_hop_cfg["min_score"],
                "dense_query_prefix": self.multi_hop_cfg["dense_query_prefix"],
                "dense_weight": self.multi_hop_cfg["dense_weight"],
            })
            from quarl.memsp.live_proposer import deduplicate_retrieved_memory_ids

            search_results = searched.get("result", [])
            if (
                not isinstance(search_results, list)
                or len(search_results) != len(current_turns)
                or any(not isinstance(hits, list) for hits in search_results)
            ):
                raise RuntimeError(
                    "multi-hop retrieval did not return one result list per current turn"
                )
            search_results = filter_multihop_search_results(
                current_turns,
                search_results,
                backend=self.multi_hop_cfg["retrieval_backend"],
            )
            candidate_ids = deduplicate_retrieved_memory_ids(search_results)
            return (
                candidate_ids[: self.multi_hop_cfg["global_retrieval_topk"]],
                len(candidate_ids),
                search_results,
            )
        finally:
            self._mem("reset", {"episode_id": episode_id})

    def _prefix_budget(self, n_ingested: int, stream_id: Optional[str] = None) -> int:
        """Storage target, distinct from every agent's bounded working context."""
        if self.prefix_budget_ratio > 0 and stream_id in self.stream_sessions:
            from quarl.memsp.stage2_prompts import render_sessions
            intake = render_sessions(self.stream_sessions[stream_id][:n_ingested])
            intake_tokens = len(self.tokenizer.encode(intake, add_special_tokens=False))
            budget = max(self.prefix_budget_base, int(np.ceil(
                self.prefix_budget_ratio * intake_tokens
            )))
        else:
            budget = self.prefix_budget_base + self.prefix_budget_per_session * n_ingested
        return min(self.prefix_budget_cap, budget) if self.prefix_budget_cap > 0 else budget

    def _prompt_length_metrics_for_step(self, step: int) -> Dict[str, float]:
        """Aggregate observational prompt lengths recorded during this step."""
        rows = [length for s, length in self._prompt_length_records if s == step]
        self._prompt_length_records = [
            (s, length) for s, length in self._prompt_length_records if s != step
        ]
        if not rows:
            return {}
        n = float(len(rows))
        max_prompt_length = int(self.config.data.max_prompt_length)
        return {
            "prompt/tokens_mean": sum(rows) / n,
            "prompt/tokens_max": float(max(rows)),
            "prompt/max_length_utilization": max(rows) / max_prompt_length,
            "prompt/rows_checked": n,
        }

    def _refresh_online_prefixes(self) -> Dict[str, float]:
        """Chronologically rebuild canonical prefix states with the current policy.

        Bootstrap (no stream has an installed cache yet) and steady-state
        refresh (every stream already does) use different candidate counts
        and different selection rules -- see the `bootstrap_max_attempts`/
        `challenger_attempts` comment in __init__ for why. Bootstrap draws
        `bootstrap_max_attempts` independent full-stream rollouts per stream
        and keeps the first one (by generation order, never by token count)
        whose own writer contract-valid rate clears
        `prefix_refresh_contract_valid_floor`. Steady-state refresh draws
        `challenger_attempts` (default 1, deterministic) and only replaces
        the incumbent cache if the challenger also passes
        `prefix_challenger_passes_promotion_gate` -- structurally valid is
        necessary but no longer sufficient. Each candidate is a complete,
        independently-generated trajectory; per-stream selection never mixes
        entries across candidates, so the cached state always remains
        something one coherent writer rollout actually produced.

        2026-09-04: the promotion gate also checks question-weighted
        provenance, not just global raw span coverage -- reusing the retention
        reservoir (this stream's own harvested, solver-verified questions) as
        a probe set. This does NOT re-answer those questions or inspect entry
        semantics; it rejects a challenger that drops their cited source IDs.
        It fails open for a stream with no harvested probes yet.
        """
        if not hasattr(self, "_online_prefix_last_promoted_step"):
            self._online_prefix_last_promoted_step = {}
        bootstrapping = not self._online_prefixes
        n_candidates = (
            self.prefix_refresh_bootstrap_max_attempts if bootstrapping
            else self.prefix_refresh_challenger_attempts
        )
        # Candidate count changes reliability, not the behavior policy each
        # candidate is drawn from. Prefix samples use the same temperature as
        # trainable writer samples even for a single challenger.
        temperature = self.writer_temperature
        # Training-only ladder cutoff: do not expose a truncated stage's online
        # prefixes to later sessions merely because validation intentionally
        # evaluates the full conversation. Applied to all streams, so leave it
        # unset for datasets whose streams have different training depths.
        original_stream_sessions = self.stream_sessions
        if self.training_session_cutoff is not None:
            self.stream_sessions = {
                sid: sessions[: self.training_session_cutoff]
                for sid, sessions in self.stream_sessions.items()
            }
        try:
            candidates = self._run_prefix_refresh_candidates(
                temperature, n_candidates
            )
        finally:
            self.stream_sessions = original_stream_sessions

        snapshots: Dict[str, dict] = {}
        totals = Counter()
        refresh_records = []
        retained_streams = 0
        promoted_streams = 0
        promotion_reasons: Counter = Counter()
        accepted_cache_actions: Dict[str, dict] = {}
        bootstrap_failures = []
        # Coverage of the currently-installed cache BEFORE this refresh, for
        # the incumbent/accepted-cache/delta metrics below. Snapshotted here
        # (not read from self._online_prefix_coverage after the loop) since
        # the loop mutates that dict in place as streams get promoted.
        incumbent_coverage_before = dict(self._online_prefix_coverage)
        # Steady-state only (bootstrap has no "challenger vs incumbent"
        # framing -- there's no incumbent yet): coverage of whatever this
        # refresh actually generated, regardless of promotion outcome. Lets
        # a run of all-retained streams still show what the writer produced
        # instead of a metrics dict that looks like the writer did nothing.
        challenger_coverage_values: List[float] = []
        bootstrap_attempts_generated = 0
        bootstrap_first_attempt_pass_streams = 0
        bootstrap_retry_success_streams = 0
        for sid in self.stream_sessions:
            scored = []
            for cand_idx, (cand_snapshots, cand_totals, cand_records, cand_stream_stats) in enumerate(candidates):
                stats = cand_stream_stats.get(sid)
                if stats is None:
                    continue
                scored.append((
                    cand_idx,
                    stats["contract_valid_rate"],
                    stats["transaction_rejections"],
                    stats["final_tokens"],
                    stats["final_entries"],
                ))
            if not scored:
                raise RuntimeError(f"prefix refresh produced no candidate at all for stream={sid}")
            if bootstrapping:
                bootstrap_attempts_generated += len(scored)
            selector = (
                select_prefix_candidate_first_valid if bootstrapping
                else select_prefix_candidate
            )
            winner_idx = selector(scored, self.prefix_refresh_contract_valid_floor)
            gate_reason = None
            if winner_idx is not None and not bootstrapping:
                # 2026-09-25: only structural validity gates promotion now
                # (transaction-rejected, empty-memory) -- the coverage/QA
                # regression checks that used to run here were removed
                # entirely, not capped. See
                # prefix_challenger_passes_promotion_gate's own docstring
                # for why: with challenger_attempts hard-enforced to
                # exactly 1, there is no ranking of multiple candidates
                # happening, so an unconditional refresh cannot reopen the
                # token-count-hoarding regression those checks were
                # originally built to prevent -- they were only protecting
                # an ever-drifting floor set by whichever sample got lucky
                # enough to install first.
                challenger_stats = candidates[winner_idx][3][sid]
                passes, gate_reason = prefix_challenger_passes_promotion_gate(
                    challenger_stats
                )
                promotion_reasons[gate_reason] += 1
                if not passes:
                    winner_idx = None
            if not bootstrapping:
                # Exactly one candidate is ever scored here
                # (challenger_attempts is enforced to 1) -- record what it
                # generated regardless of whether it gets promoted.
                challenger_coverage_values.append(
                    candidates[scored[0][0]][3][sid]["retained_source_span_coverage"]
                )
            elif winner_idx is not None:
                if winner_idx == scored[0][0]:
                    bootstrap_first_attempt_pass_streams += 1
                else:
                    bootstrap_retry_success_streams += 1

            # Write EVERY generated candidate's records, tagged with its own
            # index/selection/rejection-reason -- not just the winner or one
            # "best failed" pick (external review, 2026-09-02: the previous
            # version only ever wrote one candidate per stream, so the audit
            # artifact couldn't answer "which attempt succeeded" or "why did
            # attempt N fail" during a multi-attempt bootstrap).
            for cand_idx, contract_valid_rate, rejections, _tokens, final_entries in scored:
                if cand_idx == winner_idx:
                    reason = None
                elif bootstrapping:
                    reason = _bootstrap_candidate_rejection_reason(
                        contract_valid_rate, rejections, final_entries,
                        self.prefix_refresh_contract_valid_floor,
                    ) or "not_needed_earlier_candidate_selected"
                else:
                    reason = gate_reason or "below_contract_floor"
                candidate_snapshots, _, candidate_records, candidate_stats_all = (
                    candidates[cand_idx]
                )
                candidate_entries = _latest_snapshot_entries(
                    candidate_snapshots.get(sid)
                )
                incumbent_entries = _latest_snapshot_entries(
                    self._online_prefixes.get(sid)
                )
                reservoir_probes = self._proposer_reservoir.get(sid, [])
                incumbent_probe_rate = (
                    prefix_question_provenance_pass_rate(
                        incumbent_entries, reservoir_probes
                    ) if reservoir_probes and incumbent_entries else None
                )
                candidate_probe_rate = (
                    prefix_question_provenance_pass_rate(
                        candidate_entries, reservoir_probes
                    ) if reservoir_probes else None
                )
                refresh_records.extend({
                    **record,
                    "candidate_index": cand_idx,
                    "candidate_selected": cand_idx == winner_idx,
                    "candidate_rejection_reason": reason,
                    # Legacy names, kept for any existing artifact reader:
                    # describe what happened to the STREAM this refresh, so
                    # they're identical across every candidate row for a
                    # given stream (unlike the candidate_* fields above).
                    "selected_for_cache": cand_idx == winner_idx,
                    "cache_retained": (
                        winner_idx is None and sid in self._online_prefixes
                    ),
                    "candidate_retained_source_span_coverage": float(
                        candidate_stats_all[sid]["retained_source_span_coverage"]
                    ),
                    "incumbent_retained_source_span_coverage": (
                        float(incumbent_coverage_before[sid])
                        if sid in incumbent_coverage_before else None
                    ),
                    "reservoir_probe_count": len(reservoir_probes),
                    "candidate_question_provenance_pass_rate": candidate_probe_rate,
                    "incumbent_question_provenance_pass_rate": incumbent_probe_rate,
                } for record in candidate_records if record["stream_id"] == sid)

            if winner_idx is None:
                if sid in self._online_prefixes:
                    snapshots[sid] = {
                        int(index): [dict(entry) for entry in entries]
                        for index, entries in self._online_prefixes[sid].items()
                    }
                    retained_streams += 1
                    accepted_cache_actions[sid] = {
                        "action": "incumbent_retained",
                        "reason": gate_reason or "no_candidate_cleared_floor",
                    }
                    logger.warning(
                        "prefix refresh stream=%s: retaining previously installed "
                        "cache (%s)", sid,
                        gate_reason or "no_candidate_cleared_floor",
                    )
                else:
                    bootstrap_failures.append((sid, max(score[1] for score in scored)))
                continue
            cand_snapshots, cand_totals, cand_records, cand_stream_stats_all = candidates[winner_idx]
            snapshots[sid] = cand_snapshots[sid]
            self._online_prefix_coverage[sid] = (
                cand_stream_stats_all[sid]["retained_source_span_coverage"]
            )
            self._online_prefix_last_promoted_step[sid] = self.global_steps
            promoted_streams += 1
            accepted_cache_actions[sid] = {
                "action": (
                    "bootstrap_selected" if bootstrapping
                    else "challenger_promoted"
                ),
                "reason": None if bootstrapping else (gate_reason or "promoted"),
                "candidate_index": int(winner_idx),
            }
            totals.update({k: cand_totals.get(f"{sid}::{k}", 0) for k in
                           ("emitted", "invalid", "partial", "zero_op_responses",
                            "applied", "skipped_unknown_id", "skipped_budget",
                            "skipped_entry_limit", "source_spans",
                            "source_spans_emitted")})

        if bootstrap_failures:
            refresh_dir = os.path.join(
                os.path.dirname(self.config.trainer.default_local_dir),
                "prefix_refresh_trajectories",
            )
            os.makedirs(refresh_dir, exist_ok=True)
            failed_path = os.path.join(
                refresh_dir, f"step_{self.global_steps:04d}_bootstrap_failed.jsonl"
            )
            with open(failed_path, "w", encoding="utf-8") as handle:
                for record in refresh_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            details = ", ".join(
                f"{sid}={rate:.3f}" for sid, rate in bootstrap_failures
            )
            raise RuntimeError(
                "prefix bootstrap failed the contract-validity floor "
                f"{self.prefix_refresh_contract_valid_floor}: {details}; "
                f"raw attempts saved to {failed_path}"
            )

        self._online_prefixes = snapshots
        self._prefix_refresh_step = self.global_steps
        self._prefix_refresh_requested = False
        n_states = sum(len(v) for v in snapshots.values())
        # Installed-cache metrics: what training will actually read from
        # next, regardless of whether it came from a promotion this refresh
        # or a retained incumbent. Computed from the final `snapshots`
        # (== the new self._online_prefixes) so a refresh where every
        # challenger was rejected still reports real, nonzero numbers
        # instead of the promoted-only `totals` Counter's zeros.
        accepted_cache_entries = 0
        accepted_cache_tokens = 0
        for session_map in snapshots.values():
            if not session_map:
                continue
            last_t = max(session_map)
            entries = session_map[last_t]
            accepted_cache_entries += len(entries)
            accepted_cache_tokens += sum(
                len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
                for entry in entries
            )
        mean_incumbent_coverage = (
            sum(incumbent_coverage_before.values()) / len(incumbent_coverage_before)
            if incumbent_coverage_before else 0.0
        )
        mean_accepted_coverage = (
            sum(self._online_prefix_coverage.values())
            / len(self._online_prefix_coverage)
            if self._online_prefix_coverage else 0.0
        )
        mean_challenger_coverage = (
            sum(challenger_coverage_values) / len(challenger_coverage_values)
            if challenger_coverage_values else 0.0
        )
        accepted_cache_policy_ages = [
            max(0, self.global_steps - self._online_prefix_last_promoted_step[sid])
            for sid in snapshots
            if sid in self._online_prefix_last_promoted_step
        ]
        refresh_dir = os.path.join(
            os.path.dirname(self.config.trainer.default_local_dir),
            "prefix_refresh_trajectories",
        )
        os.makedirs(refresh_dir, exist_ok=True)
        refresh_path = os.path.join(
            refresh_dir, f"step_{self.global_steps:04d}.jsonl"
        )
        with open(refresh_path, "w", encoding="utf-8") as handle:
            for record in refresh_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Persist the actual accepted state at every refresh. Raw operation
        # trajectories and final entry counts are not sufficient to audit
        # which propositions/provenance were reacquired or lost, especially
        # when a challenger is rejected and the incumbent survives.
        refresh_memory_path = os.path.join(
            refresh_dir, f"step_{self.global_steps:04d}_memory.json"
        )
        refresh_memory_payload = {}
        for sid, session_map in snapshots.items():
            entries = _latest_snapshot_entries(session_map)
            snapshot_horizon = max(session_map) + 1 if session_map else 0
            coverage_sessions = self.stream_sessions[sid][:snapshot_horizon]
            retained, available = prefix_retained_source_span_counts(
                entries, coverage_sessions
            )
            refresh_memory_payload[sid] = {
                "entries": entries,
                "n_entries": len(entries),
                "n_tokens": sum(
                    len(self.tokenizer.encode(
                        charged_text(entry), add_special_tokens=False
                    )) for entry in entries
                ),
                "retained_source_spans": retained,
                "available_source_spans": available,
                "retained_source_span_coverage": (
                    retained / available if available else 1.0
                ),
                **accepted_cache_actions.get(sid, {"action": "unknown"}),
            }
        with open(refresh_memory_path, "w", encoding="utf-8") as handle:
            json.dump(
                refresh_memory_payload, handle,
                ensure_ascii=False, indent=1, default=str,
            )
        print(
            f"[MemSP] on-policy prefix refresh at step {self.global_steps}: "
            f"{len(snapshots)} streams, {n_states} states, "
            f"bootstrapping={bootstrapping}, n_candidates={n_candidates}, "
            f"promoted={promoted_streams}, retained={retained_streams}, "
            f"promotion_reasons={dict(promotion_reasons)}, "
            f"incumbent_coverage={mean_incumbent_coverage:.4f}, "
            f"challenger_coverage={mean_challenger_coverage:.4f}, "
            f"accepted_cache_coverage={mean_accepted_coverage:.4f}, "
            f"ops={dict(totals)}"
        )
        return {
            "memsp/prefix_refresh": 1.0,
            "memsp/prefix_cache_age": 0.0,
            "memsp/prefix_streams": float(len(snapshots)),
            "memsp/prefix_sessions": float(n_states),
            "memsp/prefix_states": float(n_states),
            "memsp/prefix_ops_applied": float(totals.get("applied", 0)),
            "memsp/prefix_ops_emitted": float(totals.get("emitted", 0)),
            "memsp/prefix_invalid_ops": float(totals.get("invalid", 0)),
            "memsp/prefix_partial_parse_rate": float(
                totals.get("partial", 0) / max(1, n_states)
            ),
            "memsp/prefix_zero_op_rate": float(
                totals.get("zero_op_responses", 0) / max(1, n_states)
            ),
            "memsp/prefix_ops_failed": float(
                totals.get("skipped_unknown_id", 0)
                + totals.get("skipped_budget", 0)
                + totals.get("skipped_entry_limit", 0)
            ),
            # Legacy name/definition, kept unchanged: emitted-operation
            # coverage of only the candidates PROMOTED this refresh (0 if
            # every stream was retained, which reads as "the writer emitted
            # nothing," not "nothing changed" -- see the accepted_cache_*
            # metrics below for what's actually installed and about to be
            # trained/validated against).
            "memsp/prefix_emitted_source_span_coverage": float(
                totals.get("source_spans_emitted", 0)
                / max(1, totals.get("source_spans", 0))
            ),
            "memsp/prefix_refresh_candidates": float(n_candidates),
            "memsp/prefix_refresh_bootstrapping": float(bootstrapping),
            "memsp/prefix_refresh_streams_retained": float(retained_streams),
            "memsp/prefix_refresh_streams_promoted": float(promoted_streams),
            "memsp/prefix_refresh_coverage_regressions": float(
                promotion_reasons.get("coverage_regression", 0)
            ),
            "memsp/prefix_refresh_transaction_rejected_gate": float(
                promotion_reasons.get("transaction_rejected", 0)
            ),
            "memsp/prefix_refresh_empty_memory_gate": float(
                promotion_reasons.get("empty_memory", 0)
            ),
            "memsp/prefix_refresh_qa_regressions": float(
                promotion_reasons.get("qa_regression", 0)
            ),
            "memsp/prefix_refresh_question_provenance_regressions": float(
                promotion_reasons.get("qa_regression", 0)
            ),
            # Three separate views (external review, 2026-09-02): what the
            # writer just generated this refresh (challenger, steady-state
            # only -- 0.0 during bootstrap, where there's no incumbent to
            # compare against), what was installed before this refresh
            # (incumbent), and what's installed now regardless of source
            # (accepted_cache). A run where every challenger is rejected
            # must still show a real, nonzero accepted_cache_coverage.
            "memsp/prefix_challenger_coverage": float(mean_challenger_coverage),
            "memsp/prefix_incumbent_coverage": float(mean_incumbent_coverage),
            "memsp/prefix_accepted_cache_coverage": float(mean_accepted_coverage),
            "memsp/prefix_coverage_delta": float(
                mean_accepted_coverage - mean_incumbent_coverage
            ),
            "memsp/prefix_accepted_cache_entries": float(accepted_cache_entries),
            "memsp/prefix_accepted_cache_tokens": float(accepted_cache_tokens),
            "memsp/prefix_accepted_cache_policy_age_mean": float(
                np.mean(accepted_cache_policy_ages)
            ) if accepted_cache_policy_ages else 0.0,
            "memsp/prefix_accepted_cache_policy_age_max": float(
                max(accepted_cache_policy_ages)
            ) if accepted_cache_policy_ages else 0.0,
            "memsp/prefix_bootstrap_attempts_generated": float(
                bootstrap_attempts_generated
            ),
            "memsp/prefix_bootstrap_first_attempt_pass_streams": float(
                bootstrap_first_attempt_pass_streams
            ),
            "memsp/prefix_bootstrap_retry_success_streams": float(
                bootstrap_retry_success_streams
            ),
            "memsp/prefix_bootstrap_all_attempts_failed_streams": float(
                len(bootstrap_failures)
            ),
        }

    def _build_validation_prefixes(
        self,
    ) -> Tuple[Dict[str, dict], Dict[str, float], List[dict], Dict[str, dict]]:
        """Build a deterministic, validation-only memory snapshot.

        Unlike `_refresh_online_prefixes`, this never reads or writes
        `self._online_prefixes` -- the shared cache training reads from via
        `_replace_with_online_prefixes`. Validation was previously calling
        `_refresh_online_prefixes()` directly whenever the shared cache
        hadn't already been refreshed this exact step, which rebuilds and
        overwrites the ENTIRE shared cache (training streams included, since
        both share one `self.stream_sessions`/`_online_prefixes` keyspace)
        using the training-time refresh settings (e.g. n_candidates=4 for
        first-valid-of-4 bootstrap). That meant validation was not
        read-only: whenever it happened to trigger the rebuild, the result
        became the persistent prefix state the NEXT training batch trained
        against, injecting an extra out-of-schedule refresh purely as a side
        effect of `test_freq` timing, and evaluating "how good is a best-of-N
        stochastic pick" rather than "what does this exact checkpoint
        deterministically produce". Fixed 2026-07-21: scope the rebuild to
        only the validation streams with n_candidates=1, and never assign
        into `self._online_prefixes`.

        2026-09-18: sampling that single candidate at the training-time
        writer temperature (as a later change here did) still leaves this a
        single stochastic draw, not the deterministic reconstruction this
        function exists to provide -- re-running validation against the
        IDENTICAL checkpoint could and did produce different writer coverage
        and different F1 purely from sampling noise, confounding every
        before/after comparison that assumed "same config, same result".
        Greedy (temperature=0.0) by default here, independent of whatever
        temperature training itself samples at -- training should stay
        stochastic for exploration, but validation's whole purpose is a
        stable, comparable signal across runs.

        2026-09-29: the temperature is `memsp.validation_writer_temperature`
        (default 0.0 = the greedy behaviour above). Greedy Qwen3 in thinking
        mode degenerates into unclosed reasoning on some checkpoints (whole
        sessions emit zero operations: 16/44 at norules10 step 30, F1 .355),
        so a run may opt into the sampled policy it actually trains. That
        trades the determinism argued above for representativeness; judge a
        sampled validation by repeated rebuilds, never by one draw.
        """
        original_stream_sessions = self.stream_sessions
        try:
            self.stream_sessions = {
                sid: original_stream_sessions[sid] for sid in self._validation_stream_ids
            }
            # Overfit-ladder cutoff: `_run_one_prefix_refresh_candidate`
            # iterates every session in `self.stream_sessions[sid]`
            # regardless of which snapshot ends up selected -- without this,
            # a stage0 (1-session) run still pays to rebuild memory across
            # the entire underlying conversation (all 32 sessions for
            # conv-41), only to discard everything past the cutoff snapshot.
            # Truncating the session list itself here is safe: sessions
            # before the cutoff are processed identically either way (later
            # sessions never retroactively change an earlier snapshot), so
            # this only removes wasted work, it does not change the
            # snapshot at or below the cutoff.
            if self.validation_session_cutoff is not None:
                self.stream_sessions = {
                    sid: sessions[: self.validation_session_cutoff]
                    for sid, sessions in self.stream_sessions.items()
                }
            snapshots, totals, records, stats = self._run_one_prefix_refresh_candidate(
                getattr(self, "validation_writer_temperature", 0.0)
            )
        finally:
            self.stream_sessions = original_stream_sessions
        return snapshots, totals, records, stats

    def _run_one_prefix_refresh_candidate(
        self, temperature: float
    ) -> Tuple[Dict[str, dict], Dict[str, float], List[dict], Dict[str, dict]]:
        """Chronologically rebuild one independent candidate prefix state.

        Returns (snapshots, totals-keyed-by-'stream::field', refresh_records,
        per_stream_stats) where per_stream_stats[sid] holds this candidate's own
        contract_valid_rate and final token count for that stream, used by the
        caller to select the best candidate per stream.
        """
        return self._run_prefix_refresh_candidates(temperature, 1)[0]

    def _run_prefix_refresh_candidates(
        self, temperature: float, n_candidates: int
    ) -> List[
        Tuple[Dict[str, dict], Dict[str, float], List[dict], Dict[str, dict]]
    ]:
        """Rebuild independent prefix candidates in shared generation batches.

        Every candidate retains its own chronological memory state.  At each
        session, their independent prompts are co-batched before the existing
        world-size padding is applied.  This keeps the number of real samples,
        candidate scoring, and selection semantics unchanged while avoiding a
        mostly-padding dispatch for every candidate.
        """
        if n_candidates < 1:
            raise ValueError("prefix refresh requires at least one candidate")

        from quarl.memsp.stage2_prompts import (
            WRITER_OPS_SYSTEM, WRITER_STATIC_RULES, WRITER_TASK_TEMPLATE, apply_ops_locally,
            attach_provenance, drop_invalid_provenance_ops, drop_invalid_target_ops,
            render_memory,
            render_sessions, retrieve_entries_multiquery,
            session_turn_queries,
            validate_operation_targets, writer_ops_messages,
            writer_output_contract_text, writer_update_guidance_text,
        )

        states = [
            {sid: [] for sid in self.stream_sessions}
            for _ in range(n_candidates)
        ]
        next_ids = [
            {sid: 0 for sid in self.stream_sessions}
            for _ in range(n_candidates)
        ]
        snapshots = [
            {sid: {} for sid in self.stream_sessions}
            for _ in range(n_candidates)
        ]
        totals = [Counter() for _ in range(n_candidates)]
        stream_contract_counts = [
            {sid: [0, 0] for sid in self.stream_sessions}
            for _ in range(n_candidates)
        ]
        refresh_records = [[] for _ in range(n_candidates)]
        world_size = self.actor_rollout_wg.world_size
        max_sessions = max(len(v) for v in self.stream_sessions.values())
        timing: Dict[str, float] = {}

        for t in range(max_sessions):
            active = [sid for sid, sessions in self.stream_sessions.items() if t < len(sessions)]
            if not active:
                break
            rows = []
            row_owners = []
            row_validation_contexts = []
            for candidate_idx in range(n_candidates):
                for sid in active:
                    session = self.stream_sessions[sid][t]
                    budget = self._prefix_budget(t + 1, sid)
                    # The writer only ever sees a retrieval-relevant SLICE of
                    # the bank (`working`, below) -- without an explicit
                    # bank-wide token count it has no way to tell "plenty of
                    # room" from "already near budget" and can only guess
                    # blindly at whether to add freely or consolidate first.
                    bank_tokens = sum(
                        len(self.tokenizer.encode(charged_text(e), add_special_tokens=False))
                        for e in states[candidate_idx][sid]
                    )
                    working = retrieve_entries_multiquery(
                        states[candidate_idx][sid], session_turn_queries([session]),
                        self.writer_retrieval_topk,
                        dense_retriever=self._writer_dense_retriever,
                    )
                    session_text = render_sessions([session])
                    # 2026-09-16: static rules (never vary row to row) live
                    # in the system message now; the task message carries
                    # only this call's actual bank-status numbers and data.
                    # See WRITER_STATIC_RULES's comment in stage2_prompts.py.
                    system_prompt = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
                        budget=budget,
                        output_contract=writer_output_contract_text(),
                        update_guidance=writer_update_guidance_text(),
                    )
                    prompt = WRITER_TASK_TEMPLATE.format(
                        budget=budget,
                        bank_tokens=bank_tokens,
                        bank_entries=len(states[candidate_idx][sid]),
                        shown_entries=len(working),
                        memory=render_memory(working),
                        sessions=session_text,
                    )
                    messages = writer_ops_messages(
                        prompt,
                        system_prompt=system_prompt,
                    )
                    row_index = len(rows)
                    rows.append({
                        "data_source": "memsp_prefix_refresh",
                        "prompt": messages,
                        "ability": "memory-maintenance",
                        "reward_model": {
                            "style": "rule",
                            "ground_truth": {"target": ["<refresh>"]},
                        },
                        "extra_info": {
                            "index": row_index,
                            "refresh_stream_id": sid,
                            "need_tools_kwargs": False,
                        },
                    })
                    row_owners.append((candidate_idx, sid))
                    row_validation_contexts.append({
                        "source_span_ids": [
                            f"{session['session_id']}:{turn_index}"
                            for turn_index, _turn in enumerate(
                                session.get("turns", []), 1
                            )
                        ],
                        "addressable_ids": [
                            str(entry["id"])
                            for entry in working if entry.get("id") is not None
                        ],
                    })
            # Worker dispatch requires a world-size multiple. Padding duplicates
            # generation only; padded responses are ignored below.
            while len(rows) % world_size:
                padded = dict(rows[-1])
                padded["extra_info"] = dict(rows[-1]["extra_info"])
                padded["extra_info"]["index"] = len(rows)
                padded["extra_info"]["refresh_stream_id"] = "__padding__"
                rows.append(padded)
                row_validation_contexts.append(dict(row_validation_contexts[-1]))
            refresh_batch = self._prepare_solving_batch_from_data(rows)
            generated = self._generate_role_trajectories(
                refresh_batch, timing, phase="prefix_refresh", n=1, temperature=temperature
            )
            raw_responses = self.tokenizer.batch_decode(
                generated.batch["responses"], skip_special_tokens=True
            )
            responses = [strip_leading_think(r) for r in raw_responses]
            # These are untouched samples from the ordinary one-pass writer.
            # Validate them as generated; do not review, rewrite, switch off
            # thinking, or launch a special recovery distribution.
            normal_candidates = []
            for idx, (_candidate_idx, _sid) in enumerate(row_owners):
                context = row_validation_contexts[idx]
                parsed_ops, diagnostics = (
                    parse_and_validate_writer_operations(
                        responses[idx],
                        allowed_source_span_ids=context["source_span_ids"],
                        addressable_memory_ids=context["addressable_ids"],
                    )
                )
                normal_candidates.append((parsed_ops, diagnostics))
            for idx, (candidate_idx, sid) in enumerate(row_owners):
                session = self.stream_sessions[sid][t]
                selected_raw_response = raw_responses[idx]
                selected_response = responses[idx]
                parsed_ops, diagnostics = normal_candidates[idx]
                diagnostics = dict(diagnostics)
                selected_response_source = "normal_policy"
                raw_operation_count = int(
                    diagnostics.get("raw_operations", len(parsed_ops))
                )
                parsed_ops, exact_duplicate_operations_dropped = (
                    deduplicate_exact_writer_operations(parsed_ops)
                )
                # A malformed/truncated outer response has no readable action.
                # Once the envelope parses, parse_ops returns only individually
                # valid items; keep those siblings even when another item made
                # the overall sampled contract invalid.
                if not diagnostics.get("envelope_valid", False):
                    ops = []
                else:
                    # 2026-09-08: drop only the op(s) citing an invented span
                    # id, same fix and precedent as drop_invalid_target_ops
                    # just below -- see drop_invalid_provenance_ops's
                    # docstring.
                    parsed_ops, _dropped_provenance_ops = drop_invalid_provenance_ops(
                        parsed_ops, [session],
                    )
                    if _dropped_provenance_ops:
                        prior_invalid = int(
                            diagnostics.get("invalid_operations", 0)
                        )
                        total_raw = int(
                            diagnostics.get("raw_operations", len(parsed_ops))
                        )
                        diagnostics.update({
                            "partial": True,
                            "contract_valid": False,
                            "invalid_operations": (
                                prior_invalid + len(_dropped_provenance_ops)
                            ),
                            "valid_operations": len(parsed_ops),
                            "valid_operation_frac": (
                                len(parsed_ops) / max(1, total_raw)
                            ),
                            "error": diagnostics.get("error")
                            or "invalid_provenance",
                        })
                    try:
                        ops = [attach_provenance(op, [session]) for op in parsed_ops]
                    except (TypeError, ValueError) as exc:
                        ops = []
                        diagnostics.update({
                            "partial": True, "contract_valid": False,
                            "invalid_operations": max(1, len(parsed_ops)),
                            "error": f"invalid_provenance:{exc}",
                        })
                target_error = validate_operation_targets(
                    ops,
                    (entry.get("id") for entry in states[candidate_idx][sid]),
                )
                if target_error:
                    # Keep independently valid siblings in this candidate's
                    # environment state. Candidate-level prefix admission still
                    # sees contract_valid=False and can select a clean sibling
                    # candidate generated by the ordinary policy instead.
                    ops, _dropped_target_ops = drop_invalid_target_ops(
                        ops,
                        (entry.get("id") for entry in states[candidate_idx][sid]),
                    )
                    prior_invalid = int(diagnostics.get("invalid_operations", 0))
                    total_raw = int(diagnostics.get("raw_operations", len(parsed_ops)))
                    diagnostics.update({
                        "partial": True, "contract_valid": False,
                        "invalid_operations": prior_invalid + len(_dropped_target_ops),
                        "valid_operations": len(ops),
                        "valid_operation_frac": len(ops) / max(1, total_raw),
                        "error": diagnostics.get("error") or target_error,
                    })
                candidate_state = states[candidate_idx]
                candidate_next_ids = next_ids[candidate_idx]
                apply_budget = self._prefix_budget(t + 1, sid)
                next_state, next_id, stats = apply_ops_locally(
                    candidate_state[sid], ops, apply_budget,
                    candidate_next_ids[sid],
                    count_tokens=lambda text: len(
                        self.tokenizer.encode(text, add_special_tokens=False)
                    ),
                    entry_token_limit=self.dense_entry_max_tokens,
                    count_entry_tokens=self._dense_entry_token_count,
                )
                candidate_state[sid] = next_state
                candidate_next_ids[sid] = next_id
                candidate_state[sid], exact_memory_entries_merged = (
                    deduplicate_exact_memory_entries(candidate_state[sid])
                )
                session_span_ids = [
                    f"{session['session_id']}:{turn_index}"
                    for turn_index, _turn in enumerate(session.get("turns", []), 1)
                ]
                session_span_id_set = set(session_span_ids)
                emitted_source_span_ids = sorted({
                    str(span_id)
                    for op in ops
                    for span_id in (op.get("source_span_ids") or [])
                    if str(span_id) in session_span_id_set
                })
                candidate_totals = totals[candidate_idx]
                candidate_totals[f"{sid}::emitted"] += len(ops)
                candidate_totals[
                    f"{sid}::exact_duplicate_operations_dropped"
                ] += exact_duplicate_operations_dropped
                candidate_totals[
                    f"{sid}::exact_duplicate_memory_entries_merged"
                ] += exact_memory_entries_merged
                candidate_totals[f"{sid}::source_spans"] += len(session_span_ids)
                candidate_totals[f"{sid}::source_spans_emitted"] += len(
                    emitted_source_span_ids
                )
                candidate_totals[f"{sid}::invalid"] += int(
                    diagnostics.get("invalid_operations", 0)
                )
                candidate_totals[f"{sid}::partial"] += int(
                    bool(diagnostics.get("partial", False))
                )
                candidate_totals[f"{sid}::zero_op_responses"] += int(not ops)
                candidate_counts = stream_contract_counts[candidate_idx][sid]
                candidate_counts[0] += int(
                    bool(diagnostics.get("contract_valid", False))
                )
                candidate_counts[1] += 1
                snapshots[candidate_idx][sid][t] = [
                    dict(entry) for entry in candidate_state[sid]
                ]
                for k, v in stats.items():
                    # Counters only: list-valued stats (e.g.
                    # history_evicted_span_ids) are kept on the per-record
                    # apply_stats below and cannot be summed.
                    if isinstance(v, (int, float)):
                        candidate_totals[f"{sid}::{k}"] += v
                refresh_records[candidate_idx].append({
                    "step": self.global_steps,
                    "stream_id": sid,
                    "session_index": t,
                    "session_id": session.get("session_id"),
                    "raw_response": selected_raw_response,
                    "response": selected_response,
                    "selected_response_source": selected_response_source,
                    "review_raw_response": None,
                    "review_parse_diagnostics": None,
                    "review_apply_stats": None,
                    "contract_recovery_raw_response": None,
                    "contract_recovery_parse_diagnostics": None,
                    "review_passes": 0,
                    "first_pass_raw_response": selected_raw_response,
                    "first_pass_parse_diagnostics": diagnostics,
                    "leading_think_present": selected_raw_response.lstrip().startswith("<think>"),
                    "leading_think_closed": "</think>" in selected_raw_response,
                    "operations_emitted": len(ops),
                    "operations_emitted_raw": raw_operation_count,
                    "exact_duplicate_operations_dropped": (
                        exact_duplicate_operations_dropped
                    ),
                    "exact_duplicate_memory_entries_merged": (
                        exact_memory_entries_merged
                    ),
                    "new_source_span_ids": session_span_ids,
                    "emitted_source_span_ids": emitted_source_span_ids,
                    "unreferenced_source_span_ids": sorted(
                        session_span_id_set - set(emitted_source_span_ids)
                    ),
                    "emitted_source_span_coverage": (
                        len(emitted_source_span_ids) / max(1, len(session_span_ids))
                    ),
                    "parse_diagnostics": diagnostics,
                    "apply_stats": stats,
                    "memory_entries": len(candidate_state[sid]),
                    "memory_tokens": sum(
                        len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
                        for entry in candidate_state[sid]
                    ),
                })

        candidates = []
        for candidate_idx in range(n_candidates):
            per_stream_stats = {}
            for sid in self.stream_sessions:
                valid, total = stream_contract_counts[candidate_idx][sid]
                final_tokens = 0
                final_entries = 0
                if snapshots[candidate_idx][sid]:
                    last_t = max(snapshots[candidate_idx][sid])
                    final_entries = len(snapshots[candidate_idx][sid][last_t])
                    final_tokens = sum(
                        len(self.tokenizer.encode(charged_text(entry), add_special_tokens=False))
                        for entry in snapshots[candidate_idx][sid][last_t]
                    )
                stream_spans = totals[candidate_idx].get(f"{sid}::source_spans", 0)
                stream_spans_emitted = totals[candidate_idx].get(
                    f"{sid}::source_spans_emitted", 0
                )
                per_stream_stats[sid] = {
                    "contract_valid_rate": valid / max(1, total),
                    "transaction_rejections": sum(
                        int(record.get("apply_stats", {}).get("transaction_rejected", 0))
                        for record in refresh_records[candidate_idx]
                        if record.get("stream_id") == sid
                    ),
                    "final_tokens": final_tokens,
                    "final_entries": final_entries,
                    # Used only by the promotion gate (prefix_challenger_
                    # passes_promotion_gate) to compare a challenger against
                    # its incumbent's own last-recorded coverage -- NOT
                    # exposed as a candidate-selection ranking key, since
                    # maximizing this directly would recreate the hoarding
                    # incentive the token-count tiebreak used to have.
                    "emitted_source_span_coverage": (
                        stream_spans_emitted / max(1, stream_spans)
                    ),
                    "retained_source_span_coverage": (
                        prefix_retained_source_span_coverage(
                            _latest_snapshot_entries(
                                snapshots[candidate_idx][sid]
                            ),
                            self.stream_sessions[sid],
                        )
                    ),
                }
            candidates.append((
                snapshots[candidate_idx], totals[candidate_idx],
                refresh_records[candidate_idx], per_stream_stats,
            ))
        return candidates

    def _replace_with_online_prefixes(self, batch: DataProto) -> DataProto:
        """Retokenize episode prompts using the latest refreshed prefix states."""
        if not self.prefix_refresh_enabled or not self._online_prefixes:
            return batch
        from quarl.memsp.stage2_prompts import (
            WRITER_OPS_SYSTEM, WRITER_STATIC_RULES, WRITER_TASK_TEMPLATE,
            render_memory, render_sessions,
            retrieve_entries_multiquery, session_turn_queries, writer_ops_messages,
            writer_output_contract_text, writer_update_guidance_text,
        )

        rows = []
        for ei in batch.non_tensor_batch["extra_info"]:
            ei = dict(ei)
            # 2026-09-09: force exactly one new session per training row,
            # regardless of what the dataset's own `j` column says --
            # stage4_window_schedule (examples/memsp/build_stage2_dataset.py)
            # used to draw j in {1,2}, bundling two real sessions into one
            # writer transaction on ~half of all windows. That made the
            # writer's own reward causally ambiguous (which of the two
            # sessions' content earned/lost the reward?) and, for multi_hop
            # specifically, let a same-window date difference masquerade as
            # a real historical citation without ever searching. See
            # program.md 2026-09-09 for the real trajectory that surfaced
            # this. The schedule itself no longer draws >1 for newly built
            # datasets; this override also covers any already-built dataset
            # file still carrying old j=2 rows.
            j = 1
            sid, k = ei["stream_id"], int(ei["k"])
            ei["j"] = j
            prefix = self._online_prefixes.get(sid, {}).get(k - 1, []) if k > 0 else []
            ei["mk_entries"] = json.dumps(prefix, ensure_ascii=False)
            # One number for everything: shown to the writer in-prompt,
            # mechanically enforced by the memory server, and used as the
            # reward's size-penalty denominator. No separate capacity/slack.
            target_tokens = self._prefix_budget(k + j, sid)
            ei["memory_target_tokens"] = target_tokens
            ei["budget_words"] = target_tokens
            new_sessions = self.stream_sessions[sid][k : k + j]
            working = retrieve_entries_multiquery(
                prefix, session_turn_queries(new_sessions),
                self.writer_retrieval_topk,
                dense_retriever=self._writer_dense_retriever,
            )
            bank_tokens = sum(
                len(self.tokenizer.encode(charged_text(e), add_special_tokens=False))
                for e in prefix
            )
            # 2026-09-16: see the sibling call site's comment above (same
            # split, static rules -> system, data -> task).
            system_prompt = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
                budget=ei["memory_target_tokens"],
                output_contract=writer_output_contract_text(),
                update_guidance=writer_update_guidance_text(),
            )
            prompt = WRITER_TASK_TEMPLATE.format(
                budget=ei["memory_target_tokens"],
                bank_tokens=bank_tokens,
                bank_entries=len(prefix),
                shown_entries=len(working),
                memory=render_memory(working),
                sessions=render_sessions(new_sessions),
            )
            rows.append({
                "data_source": "memsp_stage4_online",
                "prompt": writer_ops_messages(
                    prompt,
                    system_prompt=system_prompt,
                ),
                "ability": "memory-maintenance",
                "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
                "extra_info": ei,
            })
        return self._prepare_solving_batch_from_data(rows)

    def _writer_reward_contract(self) -> str:
        """Compatibility shim: reward internals are never model-visible."""
        return ""

    def _commit_memories_stage2(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Stage 2: seed the episode store with cached M_k, apply the writer's
        ADD/UPDATE/DELETE ops as one atomic server transaction, then commit."""
        from quarl.memsp.stage2_prompts import (
            attach_provenance, drop_invalid_provenance_ops, drop_invalid_target_ops,
            entry_to_add_seed_op, parse_ops, update_retention_score,
            validate_operation_targets, validate_update,
        )

        responses = self.tokenizer.batch_decode(writer_batch.batch["responses"], skip_special_tokens=True)
        responses = [strip_leading_think(r) for r in responses]
        extras = writer_batch.non_tensor_batch["extra_info"]

        records = []
        for i, (resp, ei) in enumerate(zip(responses, extras)):
            eid = (
                f"{getattr(self, 'memory_namespace', self.run_namespace)}::"
                f"{ei['window_id']}::r{i}::s{self.global_steps}"
            )
            # Episode stores are disposable trajectory scratch state.  A resumed
            # checkpoint legitimately replays the same global step and therefore
            # the same deterministic episode id; clear any committed residue
            # from an interrupted attempt before seeding it again.
            self._mem("reset", {"episode_id": eid})
            mk = json.loads(ei["mk_entries"])
            # per-episode budget schedule (grows with sessions ingested); fall back
            # to the flat config budget for pre-schedule datasets
            budget = int(ei.get("budget_words", self.memory_budget))
            target = int(ei.get("memory_target_tokens", budget))
            if mk:
                # The memory service accepts the common write transport (`text`),
                # while refreshed prefix caches persist the leak-safe structured
                # schema (`fact`). Preserve all structured fields but adapt the
                # answer-bearing field at this boundary.
                seed_entries = [entry_to_add_seed_op(entry) for entry in mk]
                seed_out = self._mem("write", {
                    "episode_id": eid,
                    "entries": seed_entries,
                    "budget_tokens": budget,
                    # Reconstructing an already-existing cached prefix state, not new
                    # writer content requiring the reconstruction-only id/history fields.
                    "reconstruction_write": True,
                })
            else:
                # touch the store so budget is registered even for empty prefixes
                seed_out = self._mem(
                    "write", {"episode_id": eid, "entries": [], "budget_tokens": budget}
                )
            if not seed_out.get("ok") and "committed" in str(seed_out.get("error", "")):
                # Observed race: this exact episode id was left committed by a
                # zombie/duplicate process from a crash-restart cycle (the
                # reset above should have cleared it, but didn't win the
                # race). Reset and retry once before giving up -- crashing
                # all of distributed training over one contended episode id
                # is worse than a single retried write.
                logger.warning(
                    f"episode {eid} was already committed after reset; retrying once"
                )
                self._mem("reset", {"episode_id": eid})
                retry_payload = {
                    "episode_id": eid,
                    "entries": seed_entries if mk else [],
                    "budget_tokens": budget,
                    "reconstruction_write": True,
                }
                seed_out = self._mem("write", retry_payload)
            if not seed_out.get("ok"):
                raise RuntimeError(
                    f"Could not seed cached memory for {eid}: {seed_out.get('error')} "
                    f"(rebuild the prefix cache with the policy tokenizer)"
                )
            # 2026-09-09: trusts ei["j"] as-is rather than forcing 1 here --
            # _replace_with_online_prefixes (called once, upstream of writer
            # generation) already rewrites both the actual rendered prompt
            # AND ei["j"] to 1 whenever it runs (i.e. whenever a prefix
            # already exists). On the rare step where it doesn't run yet
            # (no online prefix at all -- very first bootstrap), the writer's
            # prompt is still whatever the dataset file itself rendered, so
            # provenance validation must match THAT, not an independently
            # forced value that could disagree with what was actually shown.
            sid, k, j = ei.get("stream_id"), int(ei.get("k", 0)), int(ei.get("j", 1))
            source_sessions = self.stream_sessions.get(sid, [])[k : k + j]
            parsed_ops, parse_diagnostics = parse_ops(
                resp, return_diagnostics=True,
            )
            partial_parse = bool(parse_diagnostics.get("partial", False))
            invalid_ops = int(parse_diagnostics.get("invalid_operations", 0))
            valid_op_frac = float(parse_diagnostics.get("valid_operation_frac", 1.0))
            # 2026-09-08: was `try: ops = [attach_provenance(op, sessions) for
            # op in parsed_ops] except: ops = []` -- one op citing an
            # invented span_id (a genuine model hallucination, not a
            # rendering bug -- see drop_invalid_provenance_ops's docstring
            # for one inspected writer8 case) discarded every sibling op and
            # scored reward -1.0, identical to a fully empty response. Same
            # root cause and same fix as drop_invalid_target_ops just above
            # this method's neighbors: drop only the offending op.
            parsed_ops, dropped_provenance_ops = drop_invalid_provenance_ops(
                parsed_ops, source_sessions,
            )
            bad_provenance_op_count = len(dropped_provenance_ops)
            try:
                ops = [attach_provenance(op, source_sessions) for op in parsed_ops]
            except (TypeError, ValueError) as exc:
                # Defensive fallback only: drop_invalid_provenance_ops above
                # already filters every case attach_provenance itself checks,
                # so this should be unreachable for a schema-valid response.
                ops = []
                parse_diagnostics.update({
                    "partial": True, "contract_valid": False,
                    "invalid_operations": max(1, len(parsed_ops)),
                    "error": f"invalid_provenance:{exc}",
                })
                partial_parse = True
                invalid_ops = max(1, len(parsed_ops))
                valid_op_frac = 0.0
            # Shadow diagnostic for credit assignment.  The actual store path
            # independently prevents a structurally unrelated UPDATE from
            # destructively replacing its target: it preserves the proposed
            # fact as a separate ADD for every update_kind.  This diagnostic is
            # still logged here rather than changing the parsed action.
            # update_retention_score is a recall-oriented diagnostic for the
            # future frozen semantic update audit. It divides by the OLD
            # content-word count, so silent compression shows up directly.
            # Diagnostic only, same shadow status as the
            # warnings above -- logged per this cycle's writer-reward
            # investigation (2026-08-04), not yet gated or reward-weighted.
            semantic_update_warnings = []
            update_retention_scores = []
            old_by_id = {
                str(entry.get("id")): entry for entry in mk
                if entry.get("id") is not None
            }
            for op in ops:
                if op.get("op") != "update" or op.get("id") not in old_by_id:
                    continue
                valid_update, reason = validate_update(old_by_id[op["id"]], op)
                if not valid_update:
                    semantic_update_warnings.append({"id": op["id"], "reason": reason})
                update_retention_scores.append(
                    update_retention_score(old_by_id[op["id"]], op)
                )
            # Only ids exposed in the pre-write bank are addressable. Otherwise
            # an invented id can mutate/delete an ADD allocated earlier in this
            # same response when operations are sent sequentially.
            addressable_ids = {
                str(entry.get("id")) for entry in mk if entry.get("id") is not None
            }
            # 2026-09-02: was `target_error = validate_operation_targets(...)
            # if target_error: ops = []` -- one bad UPDATE/DELETE target id
            # discarded every sibling ADD too, and downstream reward applied
            # `writer_invalid_penalty` (-1.0, the largest-magnitude reward
            # term) to the ENTIRE transaction. Measured impact: round 6
            # (R1-R4) writer op-kind share was 98-100% ADD / ~0% DELETE /
            # 0-2% UPDATE at every validation step of every arm, including
            # step 0 (the untrained base checkpoint) -- a structural
            # incentive asymmetry ADD cannot trigger, not something RL
            # training caused. Now only the offending op is dropped, exactly
            # like a near-duplicate ADD is already skipped individually a
            # few lines below ("partial credit, not a contract failure").
            # See drop_invalid_target_ops's own docstring for the full
            # analysis.
            # 2026-09-02: capture the op-kind mix BEFORE dropping, not just
            # after. op_kinds below (used for memsp/writer_op_share_*) only
            # ever reflected SURVIVING ops -- an attempted UPDATE/DELETE
            # that got dropped for a bad target id silently vanished from
            # that metric entirely, undercounting real attempt rate exactly
            # when it matters most (measuring whether this session's
            # drop_invalid_target_ops fix changed how often UPDATE/DELETE
            # is even attempted, not just how often it survives).
            attempted_op_kinds = Counter(str(o.get("op", "add")) for o in ops)
            ops, dropped_target_ops = drop_invalid_target_ops(ops, addressable_ids)
            bad_target_op_count = len(dropped_target_ops)
            new_source_span_ids = [
                f"{session['session_id']}:{turn_index}"
                for session in source_sessions
                for turn_index, _turn in enumerate(session.get("turns", []), 1)
            ]
            new_source_span_id_set = set(new_source_span_ids)
            emitted_source_span_ids = sorted({
                str(span_id)
                for op in ops
                for span_id in (op.get("source_span_ids") or [])
                if str(span_id) in new_source_span_id_set
            })
            unreferenced_source_span_ids = sorted(
                new_source_span_id_set - set(emitted_source_span_ids)
            )
            overflow, applied = False, 0
            history_evicted_versions = 0
            history_evicted_source_spans = 0
            op_failures = Counter()
            if invalid_ops:
                # Schema-invalid items were rejected by parse_ops while their
                # valid siblings remained available to the environment. This
                # diagnostic makes that consequence visible without adding a
                # new reward term; contract_valid=False still uses the existing
                # invalid-contract reward path.
                op_failures["invalid_operation"] = invalid_ops
            if bad_target_op_count:
                op_failures["bad_target_id"] = bad_target_op_count
            if bad_provenance_op_count:
                op_failures["bad_provenance"] = bad_provenance_op_count
            transaction_rejection = None
            if ops:
                out = self._mem("write", {
                    "episode_id": eid, "entries": ops,
                })
                if out.get("ok"):
                    # Prevalidation (drop_invalid_target_ops, above) already
                    # strips bad-target ops before this call, so this should
                    # normally be empty; still accounted for defensively in
                    # case the addressable set changed between generation
                    # and write, or another caller skips prevalidation.
                    server_skipped_targets = out.get("bad_target_ids_skipped") or []
                    if server_skipped_targets:
                        op_failures["bad_target_id"] += len(server_skipped_targets)
                    applied = len(ops) - len(server_skipped_targets)
                    history_evicted_versions = int(
                        out.get("history_evicted_versions", 0) or 0
                    )
                    history_evicted_source_spans = int(
                        out.get("history_evicted_source_spans", 0) or 0
                    )
                else:
                    error = str(out.get("error", ""))
                    if "budget" in error:
                        overflow = True
                        op_failures["budget"] = 1
                        transaction_rejection = {
                            "reason": "budget_exceeded",
                            "budget_tokens": out.get("budget_tokens", budget),
                            "would_be_tokens": out.get("would_be_tokens"),
                            "current_tokens": out.get("current_tokens"),
                        }
                        if (
                            isinstance(transaction_rejection["would_be_tokens"], int)
                            and isinstance(transaction_rejection["budget_tokens"], int)
                        ):
                            transaction_rejection["overage_tokens"] = (
                                transaction_rejection["would_be_tokens"]
                                - transaction_rejection["budget_tokens"]
                            )
                    elif "entry too large for dense encoder" in error:
                        op_failures["dense_entry_limit"] = 1
                        transaction_rejection = {
                            "reason": "dense_entry_token_limit",
                            "entry_id": out.get("entry_id"),
                            "entry_tokens": out.get("entry_tokens"),
                            "encoder_max_tokens": out.get("encoder_max_tokens"),
                        }
                        parse_diagnostics.update({
                            "partial": True,
                            "contract_valid": False,
                            "error": "dense_entry_token_limit",
                        })
                        partial_parse, invalid_ops, valid_op_frac = (
                            True, max(1, len(ops)), 0.0
                        )
                    elif "unknown id" in error:
                        # Prevalidation should make this unreachable. Treat it
                        # as a response contract failure, never partial credit.
                        op_failures["unknown_id"] = 1
                        parse_diagnostics.update({
                            "partial": True, "contract_valid": False,
                            "error": "server_unknown_target_id",
                        })
                        partial_parse, invalid_ops, valid_op_frac = True, max(1, len(ops)), 0.0
                    else:
                        op_failures["other"] = 1
            self._mem("commit", {"episode_id": eid})
            dump = self._mem("dump", {"episode_id": eid})
            from quarl.memsp.stage2_prompts import solver_view
            mem_entries = dump.get("entries", [])
            pre_facts = [
                " ".join(str(entry.get("fact", entry.get("text", ""))).lower().split())
                for entry in mk
                if isinstance(entry, dict)
                and str(entry.get("fact", entry.get("text", ""))).strip()
            ]
            records.append({
                "pre_entry_ids": [
                    str(entry.get("id")) for entry in mk
                    if isinstance(entry, dict) and entry.get("id") is not None
                ],
                "episode_id": eid,
                "store_id": dump.get("store_id"),
                "revision": dump.get("revision"),
                "window_id": ei["window_id"],
                "entries": mem_entries,
                "n_tokens": dump.get("total_tokens", 0),
                # Reward-side resource/duplicate charges are properties of
                # THIS action even though content reward uses raw post-write
                # F1. Keep the pre-write state on every record so those
                # charges are always action-relative, never inherited memory.
                "pre_memory_n_tokens": int(seed_out.get("total_tokens", 0)),
                "pre_memory_exact_duplicate_count": (
                    len(pre_facts) - len(set(pre_facts))
                ),
                "capacity": budget,
                "budget": target,
                "overflow": overflow,
                "n_ops": len(ops),
                "n_ops_applied": applied,
                # Raw-turn coverage is diagnostic, not a reward: some turns
                # are genuinely non-durable. Keeping the exact uncovered IDs
                # makes omission patterns auditable without another bespoke
                # reconstruction from model text.
                "new_source_span_ids": new_source_span_ids,
                "emitted_source_span_ids": emitted_source_span_ids,
                "unreferenced_source_span_ids": unreferenced_source_span_ids,
                "emitted_source_span_coverage": (
                    len(emitted_source_span_ids) / max(1, len(new_source_span_ids))
                ),
                # Operation mix, so consolidation behaviour is visible rather
                # than inferred. Real w2_qprop32 writes were 541 add / 24 update
                # / 0 delete: memory is effectively append-only, which no
                # existing metric would have revealed.
                "op_kinds": Counter(str(o.get("op", "add")) for o in ops),
                "attempted_op_kinds": attempted_op_kinds,
                "partial_parse": partial_parse,
                "invalid_ops": invalid_ops,
                "valid_op_frac": valid_op_frac,
                "parse_error": parse_diagnostics.get("error"),
                "envelope_valid": bool(
                    parse_diagnostics.get("envelope_valid", False)
                ),
                "contract_valid": bool(parse_diagnostics.get("contract_valid", False)),
                "op_failures": dict(op_failures),
                "transaction_rejected": transaction_rejection is not None,
                "transaction_rejection": transaction_rejection,
                # Server-reported committed evictions only. Rejected staged
                # transactions return zero because they never changed memory.
                "history_evicted_versions": history_evicted_versions,
                "history_evicted_source_spans": history_evicted_source_spans,
                "semantic_update_warnings": semantic_update_warnings,
                "update_retention_scores": update_retention_scores,
                "memory_text": "\n".join(f"- {solver_view(e)}" for e in mem_entries),
            })
        return records

    def _commit_memories(self, writer_batch: DataProto) -> List[Dict[str, Any]]:
        """Parse writer responses, write entry-by-entry (prefix kept on overflow), commit.

        Returns one record per writer trajectory:
          {episode_id, window_id, entries, n_tokens, overflow, memory_text}
        """
        return self._commit_memories_stage2(writer_batch)

    # ------------------------------------------------------------- judge hook

    def _solver_sufficiency_check(
        self,
        mem_records: List[dict],
        questions_per_mem: List[List[dict]],
        timing_raw: Dict,
        *,
        store_rationale: bool = True,
    ) -> List[List[int]]:
        """Self-play alternative to the judge-based writer sufficiency check
        (2026-08-07; was `_judge_sufficiency`, an external gpt-oss-120b call).

        This signal must be independent of learned solver retrieval and must
        not reintroduce BM25/lexical ranking. Each live question already owns
        immutable raw evidence IDs. Select only memory entries whose current
        or historical provenance covers those IDs, require complete coverage,
        then hand that bounded hint to the CURRENT SOLVER POLICY in-context.
        Its answer score verifies that the selected entries preserved the
        answer-bearing content rather than merely attaching provenance IDs.

        Same (provenance-selected hint, q, a) dedup-by-key contract as the method this
        replaces, so duplicate slots (cycle-padding) don't multiply solver
        cost or receive inconsistent verdicts. Fails loud on any coverage
        gap, matching `_solver_verify_candidates`'s contract -- a silent
        fallback would defeat the point of removing the judge.

        NOT safe to call concurrently with itself or with any other solver-
        generation call (unlike the judge version's independent HTTP calls,
        this runs real batched generation against the shared rollout
        engine) -- callers with a baseline-vs-post-write pair must call
        this sequentially, not via ThreadPoolExecutor.
        """
        task_locations: Dict[
            Tuple[str, str, str, Tuple[str, ...]], List[Tuple[int, int]]
        ] = {}
        source_spans_by_key: Dict[
            Tuple[str, str, str, Tuple[str, ...]], list
        ] = {}
        for i, (rec, qs) in enumerate(zip(mem_records, questions_per_mem)):
            for j, q in enumerate(qs):
                hint, missing = writer_grounding_hint(
                    rec.get("entries") or [], q.get("evidence_ids") or []
                )
                key = (hint, q["q"], q["a"], tuple(missing))
                task_locations.setdefault(key, []).append((i, j))
                source_spans_by_key.setdefault(key, q.get("source_spans") or [])
        tasks = list(task_locations)
        c = [[0] * len(qs) for qs in questions_per_mem]
        rationale = [[""] * len(qs) for qs in questions_per_mem]
        f1_grid = [[0.0] * len(qs) for qs in questions_per_mem]

        live_tasks = [t for t in tasks if t[0].strip() and not t[3]]
        for t in tasks:
            if t[3] or not t[0].strip():
                for i, j in task_locations[t]:
                    c[i][j] = 0
                    rationale[i][j] = (
                        f"missing required provenance: {list(t[3])!r}"
                        if t[3] else "empty provenance-selected memory"
                    )

        if live_tasks:
            mem_records_v: List[dict] = []
            questions_per_mem_v: List[List[dict]] = []
            episode_ids: List[str] = []
            for idx, (mem, q, a, _missing) in enumerate(live_tasks):
                episode_id = (
                    f"writersuff::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                    f"s{self.global_steps}::t{idx}"
                )
                episode_ids.append(episode_id)
                hint = mem
                self._mem("reset", {"episode_id": episode_id})
                seed_out = self._mem("write", {
                    "episode_id": episode_id,
                    "entries": [hint] if hint.strip() else [],
                    "reconstruction_write": True,
                })
                if not seed_out.get("ok"):
                    raise RuntimeError(
                        "writer sufficiency check could not seed its hint "
                        f"episode {episode_id}: {seed_out.get('error')}"
                    )
                committed = self._mem("commit", {"episode_id": episode_id})
                mem_records_v.append({
                    "episode_id": episode_id,
                    "store_id": committed.get("store_id"),
                    "revision": committed.get("revision"),
                    "memory_text": hint,
                })
                questions_per_mem_v.append([{"q": q, "a": a}])

            dummy_c = [[1] for _ in mem_records_v]
            batch, _rows = self._assemble_solver_branches(
                mem_records_v, questions_per_mem_v, dummy_c,
                shuffle_seed=stable_int_seed(
                    self.run_namespace, self.global_steps,
                    "writer_sufficiency", base_seed=self.data_seed,
                ),
                force_in_context=True,
            )
            if batch is None:
                raise RuntimeError(
                    "writer sufficiency check assembled no solver batch for "
                    f"{len(mem_records_v)} hint episodes"
                )
            verification_temperature = float(
                getattr(self, "verification_temperature", 0.0)
            )
            gen = self._generate_solver_trajectories(
                batch,
                timing_raw,
                rollout_n=int(getattr(self, "verification_rollout_n", 1)),
                do_sample=verification_temperature > 0.0,
                temperature=verification_temperature,
            )
            responses = self.tokenizer.batch_decode(
                gen.batch["responses"], skip_special_tokens=True
            )
            extra = gen.non_tensor_batch["extra_info"]
            sample_results: Dict[int, List[Tuple[str, float]]] = {}
            scored_rows: List[Tuple[int, str, str, str, float]] = []
            for i in range(len(responses)):
                record_idx = extra[i].get("writer_idx")
                if record_idx is None or record_idx >= len(mem_records_v):
                    raise RuntimeError(
                        "writer sufficiency check got solver row "
                        f"{i} with writer_idx {record_idx!r}, outside "
                        f"the {len(mem_records_v)} hint episodes"
                    )
                pred = extract_answer(responses[i]) or ""
                _mem, q_text_i, a, _missing = live_tasks[record_idx]
                f1 = answer_reward_score(
                    pred, [a], getattr(self, "answer_reward_metric", "token_f1")
                )
                scored_rows.append((record_idx, str(q_text_i), str(a), pred, float(f1)))
            # 2026-09-30: memsp.writer_grounding_self_judge -- the writer's grounding
            # factor was still token F1 even under a self_judge solver reward, so the
            # writer never saw the correctness signal directly (dropped time words /
            # details scored 0.67-0.75). Grade the probe answers with the same policy
            # judge; an unparseable verdict keeps the token-F1 score for that row.
            if getattr(self, "writer_grounding_self_judge", False) and scored_rows:
                judged = self._self_judge_scores([
                    (q, a, pred) for _, q, a, pred, _ in scored_rows
                ])
                scored_rows = [
                    (idx, q, a, pred, (score if score is not None else f1))
                    for (idx, q, a, pred, f1), score in zip(scored_rows, judged)
                ]
            for record_idx, _q, _a, pred, f1 in scored_rows:
                sample_results.setdefault(record_idx, []).append((pred, f1))

            for episode_id in episode_ids:
                self._mem("reset", {"episode_id": episode_id})

            missing = sorted(set(range(len(live_tasks))) - set(sample_results))
            if missing:
                raise RuntimeError(
                    f"writer sufficiency check covered {len(sample_results)}/"
                    f"{len(live_tasks)} tasks; {missing[:8]} unverified."
                )

            privileged_samples: Dict[int, List[str]] = {}
            if getattr(self, "writer_semantic_preservation_check", False):
                priv_indices = [
                    idx for idx, t in enumerate(live_tasks)
                    if privileged_evidence_hint(
                        source_spans_by_key.get(t, [])
                    ).strip()
                ]
                if priv_indices:
                    priv_mem_records: List[dict] = []
                    priv_questions_per_mem: List[List[dict]] = []
                    priv_episode_ids: List[str] = []
                    for pidx, idx in enumerate(priv_indices):
                        t = live_tasks[idx]
                        _mem, q_text, a, _missing = t
                        hint = privileged_evidence_hint(
                            source_spans_by_key.get(t, [])
                        )
                        episode_id = (
                            f"writerpreserve::"
                            f"{getattr(self, 'memory_namespace', self.run_namespace)}::"
                            f"s{self.global_steps}::t{pidx}"
                        )
                        priv_episode_ids.append(episode_id)
                        self._mem("reset", {"episode_id": episode_id})
                        seed_out = self._mem("write", {
                            "episode_id": episode_id,
                            "entries": [hint] if hint.strip() else [],
                            "reconstruction_write": True,
                        })
                        if not seed_out.get("ok"):
                            raise RuntimeError(
                                "writer semantic-preservation check could not "
                                f"seed privileged episode {episode_id}: "
                                f"{seed_out.get('error')}"
                            )
                        committed = self._mem("commit", {"episode_id": episode_id})
                        priv_mem_records.append({
                            "episode_id": episode_id,
                            "store_id": committed.get("store_id"),
                            "revision": committed.get("revision"),
                            "memory_text": hint,
                        })
                        priv_questions_per_mem.append([{"q": q_text, "a": a}])

                    priv_dummy_c = [[1] for _ in priv_mem_records]
                    priv_batch, _priv_rows = self._assemble_solver_branches(
                        priv_mem_records, priv_questions_per_mem, priv_dummy_c,
                        shuffle_seed=stable_int_seed(
                            self.run_namespace, self.global_steps,
                            "writer_semantic_preservation", base_seed=self.data_seed,
                        ),
                        force_in_context=True,
                    )
                    if priv_batch is None:
                        raise RuntimeError(
                            "writer semantic-preservation check assembled no "
                            f"solver batch for {len(priv_mem_records)} "
                            "privileged episodes"
                        )
                    priv_gen = self._generate_solver_trajectories(
                        priv_batch,
                        timing_raw,
                        rollout_n=self.writer_semantic_preservation_k,
                        do_sample=True,
                        temperature=self.writer_semantic_preservation_temperature,
                    )
                    priv_responses = self.tokenizer.batch_decode(
                        priv_gen.batch["responses"], skip_special_tokens=True
                    )
                    priv_extra = priv_gen.non_tensor_batch["extra_info"]
                    for i in range(len(priv_responses)):
                        priv_record_idx = priv_extra[i].get("writer_idx")
                        if (
                            priv_record_idx is None
                            or priv_record_idx >= len(priv_mem_records)
                        ):
                            raise RuntimeError(
                                "writer semantic-preservation check got solver "
                                f"row {i} with writer_idx {priv_record_idx!r}, "
                                f"outside the {len(priv_mem_records)} "
                                "privileged episodes"
                            )
                        orig_idx = priv_indices[priv_record_idx]
                        priv_pred = extract_answer(priv_responses[i]) or ""
                        privileged_samples.setdefault(orig_idx, []).append(
                            priv_pred
                        )

                    for episode_id in priv_episode_ids:
                        self._mem("reset", {"episode_id": episode_id})

                    priv_missing = sorted(
                        set(priv_indices) - set(privileged_samples)
                    )
                    if priv_missing:
                        raise RuntimeError(
                            "writer semantic-preservation check covered "
                            f"{len(privileged_samples)}/{len(priv_indices)} "
                            f"tasks; {priv_missing[:8]} unverified."
                        )

            for idx, t in enumerate(live_tasks):
                samples = sample_results[idx]
                mean_f1 = float(np.mean([f1 for _pred, f1 in samples]))
                predictions = [pred for pred, _f1 in samples]
                priv = privileged_samples.get(idx)
                rationale_extra = ""
                if priv:
                    best_containment = 0.0
                    counted = 0
                    for pred in predictions:
                        for priv_pred in priv:
                            if mutual_abstention(pred, priv_pred):
                                continue
                            counted += 1
                            best_containment = max(
                                best_containment,
                                containment_score(pred, priv_pred),
                            )
                    sufficient = int(
                        counted > 0
                        and best_containment
                        >= self.writer_semantic_preservation_threshold
                    )
                    rationale_extra = (
                        f" privileged_n={len(priv)} "
                        f"best_containment={best_containment:.3f}"
                    )
                else:
                    sufficient = int(
                        mean_f1 >= self.qprop_verification_f1_threshold
                    )
                for i, j in task_locations[t]:
                    c[i][j] = sufficient
                    rationale[i][j] = (
                        f"solver_preds={predictions!r} mean_f1={mean_f1:.3f} "
                        f"n={len(samples)}{rationale_extra}"
                    )
                    f1_grid[i][j] = mean_f1

        if store_rationale:
            self._last_judge_rationale = rationale
            # Aggregated into memsp/writer_sufficiency_f1_mean -- the "how is
            # the solver actually doing on this read" signal a bare 0/1
            # judge_pass_rate can't show (see program.md's "External LLM
            # judge removed" entry).
            self._last_sufficiency_f1 = f1_grid
        return c

    # ------------------------------------------------------------- solver data

    # 2026-09-16: SOLVER_SYSTEM is reassigned once more below (after
    # INFERENCE_RULE, the last rule constant this class body defines) to
    # append AGGREGATION_RULE/INFERENCE_RULE/TIME_ANSWER_RULE/
    # ANSWER_SPAN_RULE and a unified search-requirement statement -- these
    # were previously re-spliced into every one of the four SOLVER_*_
    # TEMPLATE strings below (identically, every call), which belongs in
    # the constant SYSTEM message, not repeated in each per-call task
    # template. Per explicit user direction: "i want all the prompt rules
    # for all roles to be system !! and then task or user prompt only
    # contains like the new data or session or example to take and
    # generate". No wording changed, only which message role carries it.
    # See program.md 2026-09-16.
    SOLVER_SYSTEM = (
        "You are the solver: an accurate personal-memory assistant that answers questions about a "
        "specific person's life. When no memory evidence is shown to you directly, you have access "
        "to a search tool over that person's long-term memory and must use it before answering. "
        "Ground every private fact in retrieved memory evidence, reason carefully about speaker "
        "identity and time, and never invent missing personal facts. For an explicitly labeled "
        "open_domain question, you may combine the retrieved personal evidence with stable public "
        "knowledge only to perform the exact classification or category mapping requested by the "
        "question."
    )
    # LoCoMo resolves day offsets such as "yesterday" against the recording
    # timestamp, but its official answers overwhelmingly retain anchored wording
    # for week/weekday relations ("the Friday/week before <recording date>").
    # Copying the recording date or inventing a boundary day are the dominant
    # observed temporal errors.
    TIME_ANSWER_RULE = (
        "For a question about when something happened, return only the event time. If the event "
        "was stated as an explicit calendar date, use it. An entry's recorded_at ([recorded: ...]) is the "
        "date the fact was said, not automatically the event date; a superseded version's own "
        "recorded_at dates its facts. Preserve the ORIGINAL expression's granularity: 'yesterday' resolves "
        "to a calendar day; for 'last Friday', 'last week', or 'the weekend after' keep the anchored form below. "
        "Resolve precise relative expressions against the recorded timestamp at the SAME granularity: "
        "'yesterday' recorded 3 February 2021 = 2 February 2021; 'last month' recorded February 2021 = January 2021, never an "
        "invented day in December; 'N units ago' subtracts N units at that unit's precision ('two days "
        "ago' recorded 12 July 2023 = 10 July 2023; 'one year ago' recorded 8 October 2023 = October 2022). "
        "Take the time from the version that STATES it; a later restatement without a time expression "
        "carries only its recording date. Named weekdays and week periods keep the anchored form: 'last "
        "Friday' recorded 17 March 2021 = 'the Friday before 17 March 2021', not 12 March; 'last week' = "
        "'the week before 5 October 2021', never an invented boundary day. Never copy the recording "
        "date as the event date. An imprecise relation keeps the shortest anchored form ('a few days "
        "before 11 August 2021'). Never answer with a bare relative expression such as 'yesterday' or "
        "'last year', even with a date in parentheses."
        " Calendar arithmetic must yield a real date (month lengths, leap years; never 30 February). For "
        "an elapsed duration, compute the requested unit and keep it in the answer."
    )
    ANSWER_SPAN_RULE = (
        "Return only the complete answer span that directly fills the question: a person's name, "
        "an activity, a place, a date, a count, or the requested short list/reason. Do not restate "
        "the question, turn the answer into a sentence, or add dates, explanations, related events, "
        "or other true-but-unasked details. Do not truncate a specific answer to a shorter "
        "fragment: keep full dates ('14 November 2021', not 'November 2021'), full anchored periods "
        "('the week before 3 December 2021', not 'December 2021'). Match the noun-level granularity requested: for example, "
        "if asked for the activity, answer 'camping', not an inventory of things done while camping. "
        "Include every item, cause, consequence, or qualifier the "
        "question actually requests, while omitting everything else. Use the entry's own words, not "
        "a synonym ('cycling after dinner', not 'evening rides'). "
        "Yes/no: 'Yes' or 'No'; a would/likely yes/no inference: 'Likely yes' or 'Likely no' "
        "plus at most eight words of reason. A which/what question gets only the option. For a count, include the requested unit when the "
        "question names one ('two weeks', 'three dogs'); use a bare number only when no unit/category "
        "is requested. For 'How many times', prefer 'once' or 'twice' for one or two, then 'N times'; "
        "never return a bare digit. Preserve each evidence category label instead of mechanically "
        "pluralizing it: a list of venue types should be 'craft fair, art market', not 'craft "
        "fairs and art markets'. Match plural wording only when the answer itself is naturally "
        "a plural species/category, such as 'snow leopards'."
    )
    AGGREGATION_RULE = (
        "First classify the requested answer shape. Retrieved evidence may contain several relevant "
        "entries, paraphrases of the same answer, and true distractors. For a SINGULAR question, "
        "select only the one requested value: repeated support is corroboration, not extra answer "
        "content, and other retrieved facts must not be appended. If the question asks for multiple items, "
        "activities, events, people, symbols, or a total/count, first identify the exact relation and "
        "scope being enumerated. Prefer one entry that explicitly defines the requested set. Combine "
        "facts across entries only when each entry directly asserts another value of that SAME relation "
        "and the question asks across episodes/time; do not turn incidental topical examples into list "
        "members. Then collect all in-scope matching facts; do not stop at the first match. Normalize singular/plural "
        "and number-word variants, deduplicate equivalent items, then return the complete list or "
        "count. Only aggregate when the wording explicitly requests multiple items or components. "
        "If it asks for two named components, verify both components are represented. "
        "Match ordinary acquisition paraphrases by meaning: in a question about what someone "
        "bought, got, acquired, or obtained, evidence that they 'have a new' item or 'own a new' "
        "item supports that acquisition unless another entry contradicts it. Do not abstain merely "
        "because the question and evidence use different verbs. Preserve the answer category and "
        "granularity requested (person versus object, city versus country, date versus duration). "
    )
    SOLVER_QTYPE_RULES = {
        "single_hop": (
            "SINGLE_HOP SOLVE PLAN: find the one entry or tightly linked adjacent facts that directly "
            "state the requested relation. Select its answer span; do not union other topical events."
        ),
        "retention": (
            "RETENTION SOLVE PLAN: retrieve the earlier durable fact named by the question and answer "
            "that historical fact, not a newer same-topic event unless the question asks for the latest state."
        ),
        "temporal": (
            "TEMPORAL SOLVE PLAN: bind the exact event, distinguish event time from recording time, "
            "resolve only supported relative-time precision, validate calendar arithmetic, and include "
            "the requested duration unit for interval questions. If an entry recorded in June says an "
            "event is planned for 'next month', the event time is July, not the June recording date. "
            "When the fact itself says a named weekday or week period, keep that relational form "
            "in the final answer (for example, 'the Friday before <recording date>'); a parenthetical "
            "calendar date is a checking aid, not permission to replace the requested granularity. "
            "An ordinal such as first, second, third, fourth, earliest, or last is part of event "
            "identity: inspect both CURRENT and HISTORY and use the timestamp/relative expression "
            "attached to that exact ordinal event. A later entry that merely mentions the old event "
            "does not move its event date. When the question asks when a future plan was to happen, "
            "prefer the historical plan's own relative-time statement over the timestamp of a later "
            "entry saying that the event eventually succeeded. "
            "Likewise, never finish with a bare 'last week', 'last year', or 'next month': anchor it to "
            "the entry timestamp at the supported granularity before answering."
        ),
        "multi_hop": (
            "MULTI_HOP SOLVE PLAN: make a facet ledger from the question. Retrieve each missing facet "
            "with a distinct query when one result set does not cover it, retain evidence accumulated "
            "across searches, and merge only values that instantiate the exact shared relation. Return "
            "every requested component but no broader same-topic facts. A plural, list, count, or "
            "across-time request is a completeness obligation: unless one returned entry explicitly "
            "states the complete requested set, use a second distinct query aimed at the missing "
            "facet, episode, or relation instead of stopping after the first matching value. "
            "STOP-AND-CHECK before every <answer>: reread the question and list its requested facets; "
            "for each one, point to the specific returned result that states it. Deciding in your "
            "reasoning that you should search again is not the same as actually doing it -- if any "
            "facet has no such result yet, you are not done: emit one more <search> for exactly that "
            "facet before answering, even if the first search already returned some plausible text. "
            "Do this check inside your reasoning turn and always close it with </think> before "
            "writing <answer> -- an <answer> that is not preceded by a closed </think> on this final "
            "turn is discarded as malformed and scores zero regardless of whether the reasoning or "
            "search behavior was correct, exactly like giving no answer at all."
        ),
        "open_domain": (
            "OPEN_DOMAIN SOLVE PLAN: retrieve the concrete personal indicator described by the "
            "question, then make only the narrowest requested inference. Stable public knowledge "
            "may identify a country from a retrieved city, a widely known game from its retrieved "
            "rules, or a common category from retrieved symptoms; it must never supply an absent "
            "private event, preference, relationship, or location. Answer with the inferred label "
            "and, for a yes/no personal inference, one short evidence-based reason rather than an essay. "
            "For a hypothetical preference such as whether someone would enjoy a venue or activity, "
            "ignore the unseen hypothetical proper name when searching and search their demonstrated "
            "reactions to the relevant features (performing, crowds, stages, travel, and so on). "
            "Absence of a direct mention is not evidence for 'No'. For a description-identification "
            "question, search the distinctive rules or attributes, not merely the missing label. "
            "Preserve the category requested; if the evidence names an unambiguous city but the "
            "question asks for its country, return the country rather than the city. If asked for "
            "compatible examples under a retrieved constraint, use stable property/category knowledge "
            "to name examples satisfying it (for example, a peanut allergy licenses peanut-free snacks); do "
            "not answer None merely because the example names were not literally stored. Likewise, "
            "when the question asks for an underlying condition, map the retrieved symptom/allergy "
            "pattern to that condition rather than echoing one surface allergy as the condition."
        ),
    }

    @classmethod
    def _solver_typed_question(cls, question: dict) -> str:
        """Attach only the known question type as live metadata, never instructions."""
        qtype = str(question.get("qtype") or "single_hop")
        return (
            f"<question_type>{qtype}</question_type>\n"
            f"{question['q']}"
        )

    @classmethod
    def _solver_qtype_system_rule(cls, qtype: str) -> str:
        return cls.SOLVER_QTYPE_RULES.get(
            str(qtype or "single_hop"),
            "GENERAL SOLVE PLAN: retrieve direct evidence and return the complete answer.",
        )

    INFERENCE_RULE = (
        "For ordinary personal-memory questions, infer beyond explicit evidence only when the "
        "question asks what 'might', 'may', 'likely', or 'probably' be true. For a question "
        "explicitly labeled open_domain, the requested classification itself authorizes the "
        "narrowest inference licensed by retrieved evidence plus stable public knowledge: for "
        "example Krakow maps to Poland, Lisbon maps to Portugal, and the standard "
        "tile-set rules of pungs, chows and kongs identify Mahjong. Public knowledge may transform retrieved "
        "evidence into the requested label, but may not fill in an unobserved private fact. If the "
        "question is yes/no, give Yes/No plus one short evidence-based reason when needed to match "
        "the inferred claim. For every other question, do not infer beyond explicit evidence. "
    )
    # Unifies the old per-call `_solver_reward_contract(search_mode)` (which
    # selected one of two sentences and was appended to the task message
    # every call) into one statement that is true regardless of mode: which
    # branch applies is decided by what the model actually sees in its own
    # task prompt, not by which sentence got selected server-side. Verified
    # correct for all four solver templates: SOLVER_TEMPLATE and
    # SOLVER_VERIFICATION_TEMPLATE/SOLVER_POST_RETRIEVAL_SYNTHESIS_TEMPLATE
    # always show evidence directly (memory/information_json), so the "no
    # search required" branch applies -- consistent with (not contradicting)
    # those templates' own "do not emit <search>" lines; SOLVER_SEARCH_
    # TEMPLATE shows no evidence up front, so the "must search" branch
    # applies. See program.md 2026-09-16.
    SEARCH_CONTRACT_STATEMENT = (
        "\n\nInterface contract: if no memory evidence is visible anywhere in this prompt, "
        "you must use at least one complete, well-formed <search>...</search> call before "
        "answering; if memory evidence is already shown directly, no search call is required "
        "or permitted. Return exactly one non-empty final answer inside <answer> and </answer>. "
    )
    # norules9 (2026-09-28): targets post-reading indecision loops (empty answers).
    # memsp.solver_commit_rule (default false since 2026-09-29) adds it when true; see handoff
    # "norules9 (solver commit rule) vs norules7".
    SOLVER_COMMIT_RULE = (
        "Weigh the evidence once: when two answers or wordings seem possible, choose the one the "
        "entries state most directly and write it; do not re-debate completeness or wording."
    )
    SEARCH_CONTRACT_STATEMENT = SEARCH_CONTRACT_STATEMENT + SOLVER_COMMIT_RULE
    SOLVER_SYSTEM = (
        SOLVER_SYSTEM + "\n\n" + AGGREGATION_RULE + INFERENCE_RULE + TIME_ANSWER_RULE
        + ANSWER_SPAN_RULE + SEARCH_CONTRACT_STATEMENT
    )
    # 2026-09-17: added the same unconditional "no search tool, do not emit
    # <search>" statement SOLVER_VERIFICATION_TEMPLATE already uses for its
    # own tool-less rows (see that template's own comment on why a
    # conditional rule alone creates a contradictory task). This row never
    # has "search" bound in tools_kwargs at all -- a real crash (KeyError
    # on the unbound tool, now fixed at the infra level too -- see
    # sglang_rollout.py) was traced to the model emitting <search> anyway
    # despite SOLVER_SYSTEM's shared, conditional SEARCH_CONTRACT_STATEMENT
    # ("if evidence is shown, no search is required or permitted"). An
    # unconditional statement in this task's own rules removes the need to
    # reason through a conditional at all.
    SOLVER_FIXED_MEMORY_RULES = (
        "There is no search tool in this task: the complete evidence for this question is the "
        "memory shown below, and nothing else exists to search for. Do not emit <search>. "
        "Answer using ONLY this memory. Identify who each fact is about; do not confuse a "
        "mentioned person with the speaker. For mutable states, prefer the latest evidence "
        "that is valid for the date asked, while preserving older historical facts. If the "
        "memory is insufficient, do not guess. Reason from the visible evidence before answering; "
        "the runtime does not require or insert reasoning tags."
    )
    SOLVER_TEMPLATE = (
        "LONG-TERM MEMORY:\n{memory}\n\n"
        "QUESTION:\n{question}"
    )
    # Gate A/B/C/MH are evidence-oracle checks, not retrieval-policy checks.
    # Their evidence is already selected by the gate construction, so putting
    # these rows through SOLVER_SEARCH_TEMPLATE creates a contradictory task:
    # the gold evidence is present, but both the prompt and reward contract
    # still require a search.  Keep the familiar memory-tool result shape so
    # the learner does not pay a format-novelty penalty, but present it as
    # ordinary, tool-less context that must be consumed immediately.
    SOLVER_VERIFICATION_TEMPLATE = (
        "Memory evidence for this verification question has already been returned below. "
        "It uses the same JSON shape as a memory-search result, but this is an evidence "
        "verification task: there is no search tool and you must not emit <search>.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "Use ONLY the information above. Identify who each fact is about; do not confuse a "
        "mentioned person with the speaker. For mutable states, use evidence valid for the "
        "date asked. If the information is insufficient, do not guess; answer Unknown. Reason "
        "from the supplied evidence before answering."
        "\n\nQuestion: {question}"
    )
    # Gates A/B show the candidate only after a separate candidate-hidden
    # question-quality pass.  This second pass therefore judges answer support
    # and completeness only.  Asking it to re-audit question quality caused
    # confirmation bias on some bad questions and false negatives when the
    # evidence supported only coarse granularity (for example a month but not
    # a day).  No lexical comparator or qtype-specific rule is applied in code.
    # The prompt inserts no <think> tokens and exposes no search tool: native
    # reasoning remains model-owned.
    SOLVER_ANSWER_FORM_TEMPLATE = (
        "Check only the FORM and TIME GROUNDING of a proposed answer; its general support is "
        "checked elsewhere. Evidence (each turn shows the date it was recorded):\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "Question type: {qtype}\nQuestion: {question}\nProposed answer: {candidate_answer}\n\n"
        "Answer each check with yes or no, in order:\n"
        "1. Does the answer paste the speaker's own first-person wording (I, my, me, we, near "
        "me) instead of stating the fact about the person?\n"
        "2. Does the answer list the same item twice, exactly or reworded?\n"
        "3. Does the answer contain an unresolved relative time ('last Friday', 'next month', "
        "'last week', 'recently', 'August last year', a weekday cut down from 'last Friday')? "
        "A date anchored to a recording date ('the week before 2 September 2023') is resolved.\n"
        "4. Does the answer give a more precise time than the evidence determines, such as an "
        "exact day for 'last week', or a weekday or date that does not match the calendar?\n"
        "5. Does the answer use a turn's recording date as the date of an event that the turn "
        "does not place on that same day?\n"
        "6. Does the answer time a different event than the one the question asks about?\n"
        "If every check is no, end with <answer>Correct</answer>; if any check is yes, end with "
        "<answer>Incorrect</answer>. Check once and do not repeat yourself."
    )
    SOLVER_CANDIDATE_VERIFICATION_TEMPLATE = (
        "Memory evidence for this verification task has already been returned below. "
        "There is no search tool and you must judge using ONLY this evidence.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "Question: {question}\n"
        "Candidate answer: {candidate_answer}\n\n"
        "Question quality is audited separately without showing the candidate. Here judge ONLY "
        "whether the candidate naturally and completely answers the question from this exact "
        "evidence. Correct means every answer component requested by the question is supported, "
        "people and times are identified correctly, and the candidate adds no unsupported or "
        "contradictory claim. Do not require the candidate to repeat context already stated in "
        "the question, and do not demand finer detail than the evidence provides. "
        "If the question asks for MULTIPLE distinct instances of a category (an enumeration/list "
        "answer, e.g. 'what activities did X mention'), the candidate does not have to name every "
        "instance the evidence happens to support -- judge each LISTED item on its own: Correct "
        "requires only that every item the candidate actually lists is real, distinct, and "
        "genuinely supported, and that the candidate does not claim or imply its list is "
        "exhaustive when it is not. An evidence-supported instance the candidate simply did not "
        "mention is not a 'missing component' and is not by itself grounds for Incorrect -- only "
        "mark such a list Incorrect when a listed item is unsupported, misidentified, "
        "misattributed, or duplicates another listed item, or when the candidate lists nothing "
        "despite the evidence clearly supporting at least one genuine instance. Harmless "
        "paraphrases, concise answers, extra non-changing explanation, and equivalent date "
        "formats remain Correct. Two independently true facts do not support an asserted cause, "
        "motivation, influence, connection, shared theme, or other relation: that relation must "
        "be explicit in the evidence, or the verdict is Incorrect. A question's unsupported "
        "premise is not evidence and cannot make the candidate correct. For a question asking for "
        "ONE specific answer (not an enumeration), Incorrect means a requested answer component is "
        "missing, the "
        "candidate changes an entity, time, count, or relation, adds an unsupported claim, or the "
        "evidence does not support the candidate. Examine meaning rather than token overlap. "
        "For temporal questions, perform the same calendar resolution required of the answerer: "
        "a dated timestamp determines its weekday mechanically even when the weekday is not "
        "written, so resolve 'yesterday', 'last Friday', 'last year', and similarly precise "
        "relations against that timestamp. Accept equivalent written date formats and do not "
        "reject a correct resolved date merely because the evidence used a relative expression. "
        "For EVERY question type, also Incorrect: a bare relative time ('last Friday', 'next month', "
        "'August last year', or a weekday cut down from 'last Friday') anywhere in the candidate, "
        "because the answer is read "
        "later and must be anchored to its recording date; the speaker's first-person wording "
        "pasted as the answer instead of a fact stated about them; a recording date given as the date of an event the evidence does not "
        "place on that day; a claim about who is pictured, where, or what someone did that rests "
        "only on a [shared photo: ...] caption. For a list answer, check every item on its own: "
        "if any item is unsupported, is said about or by the other speaker, or repeats another "
        "item (the same word twice, or the same thing reworded), the whole answer is Incorrect. "
        "Perform one concise support check and then stop. Do not repeat, reconsider, or restate the "
        "same analysis; a correct judgment without the required final tag is unusable. "
        "End with exactly <answer>Correct</answer> or "
        "<answer>Incorrect</answer>."
    )
    SOLVER_ABLATION_VERIFICATION_TEMPLATE = (
        "This is a LEAVE-ONE-SEMANTIC-NODE-OUT necessity audit for a multi-hop question. There is "
        "no search tool and you must judge using ONLY the evidence below. One "
        "answer-bearing evidence node has been removed, including all of its bounded provenance "
        "spans when it needed local coreference context. The question and candidate answer are "
        "claims to test, "
        "never evidence.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "Question: {question}\n"
        "Candidate answer: {candidate_answer}\n\n"
        "Return Correct only if the reduced evidence still entails every requested private answer "
        "slot and the asserted cross-time relation at the same specificity. Preserve entity "
        "identity, assertion strength, modality, negation, time, and integral qualifiers. "
        "Similarity, plausibility, chronology, or shared topic is not entailment. However, if the "
        "remaining evidence logically entails a removed prerequisite or paraphrased core value, "
        "that citation was not necessary and the reduced view is Correct. If any requested value "
        "or relation remains unknown, return Incorrect. Do not recover a removed episodic fact "
        "from the question, candidate, likelihood, stereotypes, or neighboring context. When the "
        "candidate answer lists multiple distinct items, check each one independently against the "
        "reduced evidence: a broader or generic mention of the same general topic elsewhere in the "
        "remaining evidence is NOT entailment of a specific removed item -- for example, if the "
        "removed node stated 'my online store is officially open' and the remaining evidence only "
        "says 'I've been working hard on my online store', that generic remark does not restate the "
        "specific opening event, so that item's requested value is unknown. Only an explicit, "
        "equally specific restatement of that exact item in the remaining evidence counts. If even "
        "one listed item loses its specific support this way, return Incorrect for the whole "
        "candidate. Check "
        "once and end exactly with <answer>Correct</answer> or <answer>Incorrect</answer>."
    )
    # Citation necessity alone is gameable: two independent answer slots
    # mechanically need two citations even when they have no compositional
    # relation. Hide the proposer question, answer, and relation so the current
    # policy must recover a relation from raw evidence instead of rationalizing
    # proposer wording. The parser checks only the two output tags.
    SOLVER_COMPOSITION_VERIFICATION_TEMPLATE = (
        "This is a QUESTION-HIDDEN AND ANSWER-HIDDEN multi-hop composition audit. There is no "
        "search tool and you must judge using ONLY the evidence below. "
        "Judge only the two exact extractive support clauses below.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "First test the null: separate instances or one unchanged state are not_linked. A "
        "shared person, topic, place, or category label alone is not a scope link. For semantic "
        "aggregation, require distinct asserted values in one precise answer category without "
        "inventing an event or transition. Do not import neighbouring claims. Preserve modifiers "
        "that change identity; do not resolve a pronoun from absent context.\n\n"
        "Allowed relations:\n"
        "- plan_to_outcome: an earlier plan/attempt and a result that has already happened and "
        "realizes the same action/goal. A different action or unfinished intention is not it.\n"
        "- state_progression: a different observable value or stage of the same entity/goal. "
        "Added detail, continued resolve, or repeated activity is unchanged.\n"
        "- explicit_same_event_update: both identify the exact same event/project/object through "
        "a bilateral identifier or explicit back-reference.\n"
        "- explicit_causal_chain: one endpoint explicitly caused or referred to the other.\n"
        "- semantic_category_aggregation: distinct values of one specific semantic category; "
        "surface-word overlap is unnecessary and this does not imply event identity or change.\n"
        "- explicit_entity_refinement: broader/narrower identity or containment supported by "
        "explicit context or reliable semantics (for example, country and city), not a guess.\n\n"
        "- semantic_relation: another precise relation directly recoverable from both clauses; "
        "never use it for topical similarity or to avoid a more specific relation above.\n\n"
        "For linked, name directly from the clauses the completed result, changed value/stage, "
        "event identity, category, refinement, or causal phrase. Otherwise choose not_linked. "
        "End exactly with "
        "<scope_link>linked</scope_link><relation>RELATION</relation> or "
        "<scope_link>not_linked</scope_link><relation>none</relation>."
    )
    # Gate C asks a different question from evidence support: did the solver
    # produce the proposed answer when it had NO memory?  Showing the candidate
    # beside an empty evidence block made the verifier occasionally treat the
    # candidate itself as evidence, while a compliant evidence-only verifier
    # would always return Incorrect and make Gate C vacuous.  Compare the
    # candidate-hidden no-memory prediction with the proposal directly instead.
    SOLVER_ANSWER_EQUIVALENCE_TEMPLATE = (
        "Decide whether two answers to the same question are semantically equivalent. "
        "This is answer comparison, not an evidence task -- there is no search tool and none is "
        "needed or permitted here; no memory evidence is shown because none is relevant to this "
        "comparison. Do not assume either answer is true, "
        "and do not use one answer as evidence for the other.\n\n"
        "Question: {question}\n"
        "Reference answer: {candidate_answer}\n"
        "Observed no-memory answer: {observed_answer}\n\n"
        "Correct means the observed answer conveys the same complete answer, allowing harmless "
        "paraphrases and equivalent date formats. Incorrect means it is Unknown/insufficient, "
        "contradicts the reference, changes an entity/time/count/relation, or omits a requested "
        "component. Check once, do not repeat the comparison, and immediately end with exactly "
        "<answer>Correct</answer> or "
        "<answer>Incorrect</answer>."
    )
    # Gate C must not reuse the evidence-only verifier with an empty evidence
    # block. That contract explicitly commands Unknown when evidence is absent,
    # which made every conclusive V68/V93 Gate-C prediction Unknown and the gate
    # tautological. This probe instead permits generally known public facts while
    # requiring Unknown for private episodic facts. A match can therefore expose
    # a public-knowledge question or answer leakage; Unknown remains an expected
    # pass for a real personal-memory question.
    SOLVER_NO_MEMORY_PRIOR_TEMPLATE = (
        "This is a NO-MEMORY prior-knowledge probe. You have no conversation, profile, memory "
        "entries, search results, or search tool. Answer only if the question is determined by "
        "generally known public knowledge or by information leaked directly in its wording. A "
        "plausible guess about a private person's name, preference, possession, activity, plan, "
        "relationship, location, or past event is not knowledge. For such private episodic facts, "
        "answer Unknown. Do not infer from stereotypes. Return the complete answer inside "
        "exactly one <answer>...</answer> pair. Analyze once and do not repeat or reconsider the "
        "same conclusion.\n\nQuestion: {question}"
    )
    QUESTION_QUALITY_TYPE_RULES = {
        "single_hop": (
            "SINGLE_HOP: one explicit durable information need, not a time: a when/what-day "
            "question is temporal and Invalid here. Multiple citations may resolve "
            "one referent/fact, but unrelated facts or unrequested extra answer content are invalid."
        ),
        "temporal": (
            "TEMPORAL: ask for the underlying event time, not the recording/session date. Resolve "
            "precise relative time against its timestamp, preserve supported coarse life stages, "
            "and never invent finer calendar precision."
        ),
        "multi_hop": (
            "MULTI_HOP: require at least one current and one historical fact in one connected "
            "evidence graph. Every edge must instantiate an evidence-supported operator: "
            "plan/attempt to outcome, state progression of the same identifiable entity, a "
            "factual update about the same event/project/object, an explicit causal chain, an "
            "explicit broader/narrower entity refinement, or distinct values in one precise "
            "semantic category. Category aggregation does not require lexical overlap, but it "
            "must not invent event identity, change, or causality. Every semantic node must add "
            "one necessary requested value, and the bounded corpus must determine completeness."
        ),
    }
    # Candidate-hidden Gate A/B audit.  The current shared policy must first
    # decide whether the question itself is a useful evidence-grounded memory
    # task and answer it independently.  Showing the proposer answer before
    # this decision caused measured confirmation bias: the solver explicitly
    # noticed tautologies and unsupported relations in its reasoning, then
    # nevertheless emitted Correct.  These demonstrations calibrate semantic
    # principles; no lexical rejection rule is applied in code.
    SOLVER_QUESTION_QUALITY_TEMPLATE = (
        "Audit the actual QUESTION as a long-term-memory task. The proposer answer is deliberately hidden. "
        "Use only the displayed evidence; there is no search tool.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "Apply one general falsification pass. Treat the relation words in the question as claims, "
        "not evidence; the raw evidence itself must establish them.\n"
        "0. User-facing interface: the question must stand alone in the person's world. It is Invalid "
        "if it mentions sessions, conversations, chats, turns, evidence labels, source spans, memory "
        "entries, internal identifiers, or where a fact appeared, or asks when something was said or "
        "shared rather than when it happened; asking what a named person's shared photo shows is valid. "
        "A supported real-world time contrast "
        "such as 'before she moved' versus 'after she moved', or 'previously' versus 'now', is valid; "
        "the retrieval path used to discover that contrast is not part of the question.\n"
        "1. Determinacy: every requested slot must have a specific answer fixed by the evidence. "
        "Reject vague placeholders, unresolved references, answer-shaped restatements, and "
        "questions requiring an unstated name, interpretation, or visual fact. This check never "
        "overrides an answer form the TYPE_CONTRACT below explicitly permits -- for example, "
        "temporal's contract allows a coarse, evidence-supported life-stage phrase ('growing up', "
        "'when he was younger') or a calculated relative-time resolution ('about seven weeks "
        "before 9 March 2021') as a specific, valid answer; do not reject either as a vague "
        "placeholder just because it names a stage or a computed span rather than a bare date. "
        "Actively try to "
        "construct a second different slot assignment from the displayed corpus; if two distinct "
        "answers fit the wording, the question is Invalid even when one pair matches citations.\n"
        "2. Assertion fidelity: preserve subject, entity identity, negation, modality, time, and "
        "granularity. A plan is not an outcome; an emotion is not a project update; a recording "
        "date is not automatically the event date; dating an untimed event by it is Invalid.\n"
        "3. Scope: modifiers may apply only to citations that state them. A common person, broad "
        "topic, place, category, or verb does not identify the same event or object.\n"
        "4. Composition: identify every graph-edge operator independently before answering. "
        "Plan-to-outcome "
        "requires literal earlier intent and a literal accomplished result. State progression "
        "requires two answer components that each state a different status/action of the same "
        "identifiable entity or goal; an object description alone is not an earlier state, and continued "
        "participation, a new location, a reaction, a related project, or a record/photo is not "
        "by itself a changed state. Same-event update requires a unique shared event/object or an "
        "explicit reference back to it. Causality must be stated. Each citation must contribute a "
        "necessary nonredundant value. Chronology, repetition, and independent answerable facts "
        "sharing nothing but incidental topical overlap are not graph edges, and a question built "
        "on that alone is Invalid -- but a genuine category aggregation is a valid composition, "
        "not a disconnected list: if the question asks for every instance of one specific, named "
        "category (an activity, a place, a person, an item), and each citation independently "
        "states one distinct instance of that exact category, that is semantic_category_"
        "aggregation, a real graph edge, not a defect. Reject one only when its citations do not "
        "establish the requested set (rule 5) or share only an incidental topic.\n"
        "5. Completeness: plural, list, count, comparison, or aggregation wording is valid only "
        "when the evidence establishes the requested set or bound. Sampled examples do not prove "
        "completeness.\n"
        "6. Type contract: binding; violating it is Invalid even if the evidence could answer.\n"
        "7. Photos: name the sharer and a distinctive event or time ('What does the shared "
        "photo depict?' is Invalid); captions never show who is pictured, where, or what "
        "someone did.\n\n"
        "If any concrete defect exists, end exactly with "
        "<verdict>Invalid</verdict><answer>Unknown</answer>. Otherwise answer every requested "
        "part independently and concisely from the evidence. "
        + AGGREGATION_RULE
        + TIME_ANSWER_RULE
        + " Follow this final-answer rule: "
        + ANSWER_SPAN_RULE
        + " End exactly with <verdict>Valid</verdict><answer>your concise answer</answer>. "
        "Analyze once, do not repeat or reconsider, and always emit the required final tags.\n\n"
        "Question: {question}"
    )
    # M6.4: retrieval mode for memories too large to show in full — the model
    # searches with <search>query</search>; top entries return in <information>
    SOLVER_SEARCH_RULES = (
        "You have a searchable long-term memory about past conversations. Work in two phases.\n\n"
        "PHASE 1 -- RETRIEVE. On the first assistant turn, choose one concise evidence query and "
        "immediately emit it inside <search> and </search>. Do not answer yet and do not rehearse "
        "the instructions. Before searching, reason only about which evidence must be retrieved. Do not "
        "predict hypothetical results. Use a person's name plus distinctive event, object, place, or time words "
        "from the live question. Never invent a date or emit an empty query. For open_domain or "
        "inference questions, retrieve the concrete personal evidence that licenses the mapping: "
        "allergies or symptoms rather than the unknown condition; game rules rather than the game "
        "name; the trip or city rather than the requested country; demonstrated reactions rather "
        "than an unseen hypothetical venue name.\n\n"
        "PHASE 2 -- READ. After <information> is returned, continue in a fresh native assistant turn "
        "and assess only the actual returned entries; synthesize all accumulated search results before "
        "the final answer. Native reasoning is model-owned and not a required reasoning tag; the runtime "
        "does not supply or enforce reasoning text. Decide whether to search again or answer now based "
        "on whether the accumulated entries actually establish every part the question requests -- not "
        "on the question's type. Stop and answer once they genuinely do. A plural/list/count/"
        "comparison/two-person/across-time question typically needs evidence from more than one "
        "distinct source to be genuinely complete: check carefully whether a single top-ranked result "
        "really covers every requested part before treating it as sufficient, and if it does not, use "
        "one genuinely different follow-up query aimed at the still-missing person, episode, list "
        "member, or event. A singular question is often genuinely answered by one result -- do not "
        "search again just because the question happens to be multi-part in shape once you actually "
        "have everything it requests. Never repeat a "
        "query. When the budget is exhausted, answer from accumulated evidence. Identify who each "
        "fact is about and distinguish event time from recording time. For every temporal question, "
        "make an event-time ledger before answering: bind the exact event clause to the recorded_at date of the "
        "VERSION that states it (a superseded history version has its own recorded_at; do not use the "
        "current version's date for it); resolve expressions such as yesterday/last week/the Friday before, and return "
        "the event time at the expression's granularity—not the recorded_at date itself. "
        "Ground private facts in retrieved evidence; do not guess an absent private fact."
    )
    SOLVER_SEARCH_TEMPLATE = (
        "QUESTION:\n{question}"
    )
    SOLVER_POST_RETRIEVAL_SYNTHESIS_TEMPLATE = (
        "The retrieval phase is complete. Below are all unique memory entries returned by its "
        "search calls. Audit the BASE ANSWER against these actual entries in a clean synthesis "
        "turn. The base answer is a draft, not evidence: preserve it when it is supported and "
        "complete; revise only the unsupported, missing, or wrongly categorized part. There is no "
        "search tool in this turn: do not emit <search>, do not discuss a "
        "hypothetical search, and do not assume that a missing literal verb means the relation is "
        "unsupported. Check entity identity, requested answer category, time versus recording "
        "time, list completeness, and distractors before answering.\n\n"
        "<information>\n{information_json}\n</information>\n\n"
        "BASE ANSWER:\n{base_answer}\n\n"
        "Question: {question}"
    )

    def _select_solver_update_rows(self, extra, acc) -> List[int]:
        """Choose which solver branches reach the optimizer.

        The requirement is two-sided: never train on a question the memory
        cannot answer, and never reject one it can. The three modes differ only
        in how "can be answered" is decided.

        ``judge`` (default, historical): trust the frozen sufficiency judge's
        prediction. It fails both halves. It admits 928 all-zero groups -- no
        rollout scored anything, so there is no evidence the question was
        answerable at all -- while rejecting 1,201 groups that carried genuine
        within-group reward variance, and 6.7% of the branches it rejects were
        answered at F1>=0.8 from the very memory it called insufficient.

        ``solvable``: decide from what actually happened. A group is admitted
        when at least one of its rollouts scored above zero, which is direct
        evidence the memory supported an answer; an all-zero group is dropped
        outright. Dropping matters beyond the advantage being zero: this
        project already established for the writer that "assigning zero reward
        is insufficient because entropy/KL gradients could still update the
        policy", and the same reasoning applies here. This mode is the one that
        matches the stated requirement, and it removes the frozen judge from the
        solver's training-data decision entirely, along with its qtype skew
        (retention passes at 0.801 versus temporal at 0.490) and its 28.5x
        per-step swing in trained rows.

        ``frontier`` (default): Skill-Self-Play's curriculum rule. Admit a group
        only when its empirical solver success rate lies inside
        ``[frontier_lo, frontier_hi]``. This drops both ends for different
        reasons: an all-zero group is no evidence the question was answerable at
        all (37.9% of measured groups), and an all-correct group has nothing left
        to teach. Neither is safe to merely zero out, because entropy/KL
        gradients still move the policy on any retained row.

        ``none``: admit everything, relying only on GRPO's group centering.
        Kept as the explicit no-filter control.
        """
        n = len(extra)
        if self.solver_branch_filter == "none":
            return list(range(n))
        if self.solver_branch_filter == "judge":
            return [k for k in range(n) if extra[k]["judge_pass"] == 1]
        if self.solver_branch_filter == "frontier":
            keep = {
                key for key, scores in (acc or {}).items()
                if scores
                and self.frontier_lo <= (sum(scores) / len(scores)) <= self.frontier_hi
            }
        else:
            keep = {
                key for key, scores in (acc or {}).items()
                if scores and max(scores) > 0.0
            }
        return [
            k for k in range(n)
            if (int(extra[k]["writer_idx"]), int(extra[k]["q_idx"])) in keep
        ]

    @staticmethod
    def _judge_rationale_at(rationales, writer_idx: int, question_idx: int) -> str:
        """Return an optional judge rationale without coupling solver assembly to judging.

        Training questions normally pass through the sufficiency judge, whereas official
        streaming-validation questions deliberately do not.  The solver input contract is
        otherwise identical, so missing or shorter rationale grids are expected here.
        """
        if not isinstance(rationales, list) or writer_idx >= len(rationales):
            return ""
        row = rationales[writer_idx]
        if not isinstance(row, list) or question_idx >= len(row):
            return ""
        return str(row[question_idx] or "")

    def _assemble_solver_branches(
        self,
        mem_records: List[dict],
        questions_per_mem: List[List[dict]],
        c: List[List[int]],
        *,
        shuffle_seed: Optional[int] = None,
        force_in_context: bool = False,
        direct_evidence_jsons: Optional[List[Optional[str]]] = None,
        direct_verification_candidates: Optional[List[Optional[str]]] = None,
        direct_verification_predictions: Optional[List[Optional[str]]] = None,
        direct_question_quality_flags: Optional[List[bool]] = None,
        direct_ablation_flags: Optional[List[bool]] = None,
        direct_composition_flags: Optional[List[bool]] = None,
        direct_answer_form_flags: Optional[List[bool]] = None,
    ) -> Tuple[Optional[DataProto], List[dict]]:
        if direct_evidence_jsons is not None and len(direct_evidence_jsons) != len(mem_records):
            raise ValueError(
                "direct_evidence_jsons must align one-to-one with mem_records"
            )
        if (
            direct_verification_candidates is not None
            and len(direct_verification_candidates) != len(mem_records)
        ):
            raise ValueError(
                "direct_verification_candidates must align one-to-one with mem_records"
            )
        if direct_verification_candidates is not None and direct_evidence_jsons is None:
            raise ValueError(
                "direct_verification_candidates require direct_evidence_jsons"
            )
        if (
            direct_verification_predictions is not None
            and len(direct_verification_predictions) != len(mem_records)
        ):
            raise ValueError(
                "direct_verification_predictions must align one-to-one with mem_records"
            )
        if (
            direct_verification_predictions is not None
            and direct_verification_candidates is None
        ):
            raise ValueError(
                "direct_verification_predictions require direct_verification_candidates"
            )
        if (
            direct_question_quality_flags is not None
            and len(direct_question_quality_flags) != len(mem_records)
        ):
            raise ValueError(
                "direct_question_quality_flags must align one-to-one with mem_records"
            )
        if direct_question_quality_flags is not None and direct_evidence_jsons is None:
            raise ValueError(
                "direct_question_quality_flags require direct_evidence_jsons"
            )
        if (
            direct_ablation_flags is not None
            and len(direct_ablation_flags) != len(mem_records)
        ):
            raise ValueError(
                "direct_ablation_flags must align one-to-one with mem_records"
            )
        if direct_ablation_flags is not None and (
            direct_evidence_jsons is None or direct_verification_candidates is None
        ):
            raise ValueError(
                "direct_ablation_flags require direct evidence and candidates"
            )
        if (
            direct_composition_flags is not None
            and len(direct_composition_flags) != len(mem_records)
        ):
            raise ValueError(
                "direct_composition_flags must align one-to-one with mem_records"
            )
        if direct_composition_flags is not None and direct_evidence_jsons is None:
            raise ValueError(
                "direct_composition_flags require direct_evidence_jsons"
            )
        rows = []
        for i, (rec, qs) in enumerate(zip(mem_records, questions_per_mem)):
            direct_evidence_json = (
                direct_evidence_jsons[i] if direct_evidence_jsons is not None else None
            )
            verification_candidate = (
                direct_verification_candidates[i]
                if direct_verification_candidates is not None else None
            )
            verification_prediction = (
                direct_verification_predictions[i]
                if direct_verification_predictions is not None else None
            )
            question_quality = bool(
                direct_question_quality_flags[i]
                if direct_question_quality_flags is not None else False
            )
            ablation_verification = bool(
                direct_ablation_flags[i]
                if direct_ablation_flags is not None else False
            )
            composition_verification = bool(
                direct_composition_flags[i]
                if direct_composition_flags is not None else False
            )
            answer_form_verification = bool(
                direct_answer_form_flags[i]
                if direct_answer_form_flags is not None else False
            )
            # M6.4 hybrid: small memories are read in-context (attention beats
            # retrieval when it fits); large ones must be searched via the tool.
            # Gate verification bypasses this choice below: its evidence is
            # already selected and rendered as direct, tool-less context.
            memory_words = len(rec["memory_text"].split())
            search_mode = (
                not force_in_context
                and (
                    self.solver_search_threshold == 0
                    or memory_words > self.solver_search_threshold
                )
            )
            tool_create_kwargs = {"episode_id": rec["episode_id"]}
            if rec.get("store_id"):
                revision = rec.get("revision")
                if type(revision) is not int or revision < 0:
                    raise RuntimeError(
                        "solver memory record has a store_id without a valid revision"
                    )
                tool_create_kwargs["store_id"] = rec["store_id"]
                tool_create_kwargs["revision"] = revision
            for j, q in enumerate(qs):
                solver_typed_question = MemSPRayTrainer._solver_typed_question(q)
                normal_solver_mode = False
                if direct_evidence_json is not None and composition_verification:
                    user = self.SOLVER_COMPOSITION_VERIFICATION_TEMPLATE.format(
                        information_json=direct_evidence_json,
                    )
                    effective_search_mode = False
                elif direct_evidence_json is not None and question_quality:
                    quality_qtype = str(
                        q.get("qtype") or rec.get("qtype") or "unspecified"
                    )
                    quality_rules = getattr(
                        self,
                        "QUESTION_QUALITY_TYPE_RULES",
                        MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES,
                    )
                    quality_rule = quality_rules.get(
                        quality_qtype,
                        "UNSPECIFIED: apply the general evidence-grounding and question-quality contract.",
                    )
                    typed_question = (
                        f"<question_type>{quality_qtype}</question_type>\n"
                        f"<type_contract>{quality_rule}</type_contract>\n"
                        f"{q['q']}"
                    )
                    user = self.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
                        information_json=direct_evidence_json,
                        question=typed_question,
                    )
                    effective_search_mode = False
                elif verification_candidate is not None and verification_prediction is not None:
                    user = self.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE.format(
                        question=q["q"],
                        candidate_answer=verification_candidate,
                        observed_answer=verification_prediction,
                    )
                    effective_search_mode = False
                elif rec.get("no_memory_prior_probe"):
                    no_memory_template = getattr(
                        self,
                        "SOLVER_NO_MEMORY_PRIOR_TEMPLATE",
                        MemSPRayTrainer.SOLVER_NO_MEMORY_PRIOR_TEMPLATE,
                    )
                    user = no_memory_template.format(
                        question=q["q"],
                    )
                    effective_search_mode = False
                elif (
                    direct_evidence_json is not None
                    and verification_candidate is not None
                    and answer_form_verification
                ):
                    user = self.SOLVER_ANSWER_FORM_TEMPLATE.format(
                        information_json=direct_evidence_json,
                        qtype=str(q.get("qtype") or rec.get("qtype") or "unspecified"),
                        question=q["q"],
                        candidate_answer=verification_candidate,
                    )
                    effective_search_mode = False
                elif direct_evidence_json is not None and verification_candidate is not None:
                    candidate_template = (
                        self.SOLVER_ABLATION_VERIFICATION_TEMPLATE
                        if ablation_verification
                        else self.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
                    )
                    user = candidate_template.format(
                        information_json=direct_evidence_json,
                        question=q["q"],
                        candidate_answer=verification_candidate,
                    )
                    effective_search_mode = False
                elif direct_evidence_json is not None:
                    # Verification is deliberately tool-less; SOLVER_SYSTEM's
                    # SEARCH_CONTRACT_STATEMENT (2026-09-16) already covers
                    # this correctly without a per-call append -- it states
                    # "if evidence is already shown, no search call is
                    # required or permitted", which is unconditionally true
                    # here since this template always shows evidence
                    # directly. See that constant's own comment.
                    user = self.SOLVER_VERIFICATION_TEMPLATE.format(
                        information_json=direct_evidence_json,
                        question=solver_typed_question,
                    )
                    effective_search_mode = False
                elif search_mode:
                    user = self.SOLVER_SEARCH_TEMPLATE.format(
                        question=solver_typed_question
                    )
                    effective_search_mode = True
                    normal_solver_mode = True
                else:
                    user = self.SOLVER_TEMPLATE.format(
                        memory=rec["memory_text"] or "- (empty)",
                        question=solver_typed_question,
                    )
                    effective_search_mode = False
                    normal_solver_mode = True
                row_has_live_tool = effective_search_mode
                solver_system = self.SOLVER_SYSTEM
                if normal_solver_mode:
                    solver_system += "\n\n" + self._solver_qtype_system_rule(
                        q.get("qtype") or "single_hop"
                    )
                    solver_system += "\n\n" + (
                        self.SOLVER_SEARCH_RULES
                        if effective_search_mode else (
                            self.SOLVER_FIXED_MEMORY_RULES
                            + "\n\n" + SOLVER_FIXED_INCONTEXT_EXAMPLE
                        )
                    )
                prompt_messages = (
                    solver_search_messages(solver_system, user)
                    if effective_search_mode else [
                        {"role": "system", "content": solver_system},
                        {"role": "user", "content": user},
                    ]
                )
                rows.append({
                    "data_source": "memsp_solver",
                    "prompt": prompt_messages,
                    "ability": "memory-qa",
                    "reward_model": {"style": "rule", "ground_truth": {"target": [q["a"]]}},
                    "extra_info": {
                        "index": len(rows),
                        "episode_id": rec["episode_id"],
                        "writer_idx": i,
                        "q_idx": j,
                        "question": q["q"],
                        "answer": q["a"],
                        "qtype": q.get("qtype", ""),
                        "candidate_verification": int(
                            direct_evidence_json is not None
                            and verification_candidate is not None
                        ),
                        "answer_equivalence_verification": int(
                            verification_candidate is not None
                            and verification_prediction is not None
                        ),
                        "question_quality_verification": int(question_quality),
                        "ablation_verification": int(ablation_verification),
                        "composition_verification": int(composition_verification),
                        "proposer_candidate_idx": q.get("_prop_k"),
                        "judge_pass": int(c[i][j]),
                        "judge_rationale": self._judge_rationale_at(
                            getattr(self, "_last_judge_rationale", None), i, j
                        ),
                        "search_mode": int(effective_search_mode),
                        "need_tools_kwargs": bool(row_has_live_tool),
                        # tool MUST be named "search": the quark-search detector
                        # (sglang_rollout.py) hardcodes {"name": "search"} for every
                        # <search> tag — any other tool name is silently dropped
                        # Always include the column. Dataset collation otherwise
                        # represents missing dictionaries as None in mixed batches.
                        "tools_kwargs": ({"search": {
                            "create_kwargs": {
                                **tool_create_kwargs,
                                "bound_question": q["q"],
                                "bound_qtype": q.get("qtype", ""),
                            }}}
                           if row_has_live_tool else {}),
                    },
                })
        if not rows:
            return None, rows
        if shuffle_seed is not None:
            rows = shuffle_solver_prompt_rows(rows, shuffle_seed)
        return self._prepare_solving_batch_from_data(rows), rows

    # ------------------------------------------------------------- rewards

    def _place_last_token(self, vals: torch.Tensor, batch: DataProto) -> torch.Tensor:
        """Token-level placement: reward at last response token (SSP convention)."""
        resp_len = batch.batch["responses"].size(1)
        out = torch.zeros((len(vals), resp_len), dtype=torch.float32)
        mask = batch.batch["response_mask"]
        last = mask.sum(-1) - 1
        for i in range(len(vals)):
            p = int(last[i].item())
            if 0 <= p < resp_len:
                out[i, p] = float(vals[i])
        return out

    def _coverage_probes(self, writer_extras: List[dict]) -> List[List[dict]]:
        """One recall question per sampled NEW-session turn, per dialog (writer reward).

        Turns are sampled deterministically in (run, step, stream); the CURRENT policy
        writes the question and its short answer (coverage_probe.py); unparseable
        outputs are dropped. Returned dicts have the live-question shape so every
        downstream consumer (grounding hint by evidence id, solver slot, self-judge,
        artifacts) treats them like any other question; ``kind="coverage"`` keeps them
        out of the proposer reservoir and gives them their own writer-reward bucket.
        """
        from quarl.memsp.coverage_probe import (
            classify_coverage_probe, coverage_probe_messages, parse_coverage_probe,
        )
        from quarl.memsp.live_proposer import FOCUS_MIN_WORDS, exact_turn_spans

        n_probes = int(getattr(self, "coverage_probes_per_dialog", 0))
        n_dialogs = len(writer_extras) // max(1, self.writer_n)
        if n_probes <= 0 or n_dialogs <= 0:
            return [[] for _ in range(n_dialogs)]
        rows, meta = [], []  # meta: (dialog index, span)
        for d in range(n_dialogs):
            ei = writer_extras[d * self.writer_n]
            sessions = self.stream_sessions[ei["stream_id"]]
            k, j = int(ei["k"]), int(ei["j"])
            new = sessions[k:k + j][-1:]
            spans = exact_turn_spans(new, "current")
            # 2026-10-01: sample fact-bearing turns (same mechanical length
            # filter as the focus windows); c23 s1 declared "none" on 22/32
            # probes when one-line reactions were sampled like any other turn.
            long_spans = [sp for sp in spans if len(str(sp.get("text", "")).split()) >= FOCUS_MIN_WORDS]
            spans = long_spans or spans
            rng = random.Random(stable_int_seed(
                self.run_namespace, self.global_steps, "coverage_probes",
                str(ei["stream_id"]), base_seed=self.data_seed,
            ))
            for span in rng.sample(spans, min(n_probes, len(spans))):
                rows.append({
                    "data_source": "memsp_coverage_probe",
                    "prompt": coverage_probe_messages(span["text"], span["timestamp"]),
                    "ability": "question-writing",
                    "reward_model": {"style": "rule", "ground_truth": {"target": ["<coverage probe>"]}},
                    "extra_info": {"probe_index": len(meta), "search_mode": 0},
                })
                meta.append((d, span))
        probes: List[List[dict]] = [[] for _ in range(n_dialogs)]
        if not rows:
            return probes
        world_size = int(self.actor_rollout_wg.world_size)
        while len(rows) % world_size:
            padded = dict(rows[-1])
            padded["extra_info"] = {"probe_index": -1, "search_mode": 0}
            rows.append(padded)
        gen = self._generate_role_trajectories(
            self._prepare_solving_batch_from_data(rows), {}, "coverage_probe", 1,
            float(getattr(self, "verification_temperature", 0.0)),
        )
        responses = self.tokenizer.batch_decode(gen.batch["responses"], skip_special_tokens=True)
        gen_extra = gen.non_tensor_batch["extra_info"]
        self._coverage_probe_counts = {"requested": len(meta), "valid": 0, "none": 0, "unparsed": 0}
        for i, response in enumerate(responses):
            idx = int(gen_extra[i]["probe_index"])
            if idx < 0:
                continue
            parsed = parse_coverage_probe(response)
            if parsed is None:
                self._coverage_probe_counts[classify_coverage_probe(response)] += 1
                continue
            d, span = meta[idx]
            self._coverage_probe_counts["valid"] += 1
            probes[d].append({
                "q": parsed[0], "a": parsed[1], "qtype": "single_hop", "kind": "coverage",
                "distance": 0, "evidence_ids": [span["span_id"]], "source_spans": [dict(span)],
            })
        return probes

    def _self_judge_scores(self, items: List[Tuple[str, str, str]]) -> List[Optional[float]]:
        """Grade (question, reference, prediction) triples with the CURRENT policy.

        Self-play counterpart of quarl/memsp/llm_judge.py (memsp.answer_reward_metric=
        self_judge): one focused grading prompt per solver answer, generated by the same
        policy with native thinking, verdict inside <answer>. A verdict that does not
        parse returns None and the caller falls back to token F1 for that row (counted in
        memsp/solver_llm_judge_fallbacks, exactly like the external judge). Identical
        triples are graded once. Judge rows are never added to any role's update.
        """
        from quarl.memsp.self_judge import parse_self_judge_verdict, self_judge_messages

        if not items:
            return []
        unique: Dict[Tuple[str, str, str], Optional[float]] = {}
        order: List[Tuple[str, str, str]] = []
        for it in items:
            if it not in unique:
                unique[it] = None
                order.append(it)
        _vt = float(getattr(self, "verification_temperature", 0.0))
        chunk_size = max(1, int(getattr(self, "qprop_verification_batch_size", 64)))
        for start in range(0, len(order), chunk_size):
            chunk = order[start:start + chunk_size]
            rows = [{
                "data_source": "memsp_self_judge",
                "prompt": self_judge_messages(q, g, pred),
                "ability": "answer-grading",
                "reward_model": {"style": "rule", "ground_truth": {"target": ["<self judge>"]}},
                "extra_info": {"judge_index": start + j, "search_mode": 0},
            } for j, (q, g, pred) in enumerate(chunk)]
            # Worker dispatch requires a world-size multiple; padded rows repeat the
            # last item and are ignored on read-back (judge_index=-1).
            world_size = int(self.actor_rollout_wg.world_size)
            while len(rows) % world_size:
                padded = dict(rows[-1])
                padded["extra_info"] = {"judge_index": -1, "search_mode": 0}
                rows.append(padded)
            batch = self._prepare_solving_batch_from_data(rows)
            votes = max(1, int(getattr(self, "self_judge_votes", 1)))
            gen = self._generate_role_trajectories(
                batch, {}, "self_judge", votes, _vt,
            )
            responses = self.tokenizer.batch_decode(gen.batch["responses"], skip_special_tokens=True)
            gen_extra = gen.non_tensor_batch["extra_info"]
            ballots: Dict[int, List[float]] = {}
            for i, response in enumerate(responses):
                idx = int(gen_extra[i]["judge_index"])
                if idx < 0:
                    continue
                v = parse_self_judge_verdict(extract_answer(response))
                if v is not None:
                    ballots.setdefault(idx, []).append(v)
            for idx, vs in ballots.items():
                unique[order[idx]] = float(sum(vs) / len(vs))
        return [unique[it] for it in items]

    def _compute_memsp_rewards(
        self, writer_batch: DataProto, solver_batch: DataProto,
        mem_records: List[dict], c: List[List[int]],
        questions_per_mem: Optional[List[List[dict]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Dict[Tuple[int, int], List[float]]]:
        n_writers = len(mem_records)
        n_solver = len(solver_batch.batch)

        # Training-only answer reward on the final <answer> span. Token-F1 is
        # the established dense default; normalized exact match is an explicit
        # ablation. Canonical validation F1 and gate comparators do not change.
        responses = self.tokenizer.batch_decode(solver_batch.batch["responses"], skip_special_tokens=True)
        extra = solver_batch.non_tensor_batch["extra_info"]
        raw_solver_scores = np.zeros(n_solver, dtype=np.float32)
        lexical_solver_scores = np.zeros(n_solver, dtype=np.float32)
        raw_lexical_solver_scores = np.zeros(n_solver, dtype=np.float32)
        search_evidence_valid_flags = np.zeros(n_solver, dtype=bool)
        judge_by_row: Dict[int, float] = {}
        judge_fallbacks = 0
        _metric = getattr(self, "answer_reward_metric", "token_f1")
        if _metric in ("llm_judge", "self_judge"):
            rows = [
                k for k in range(n_solver)
                if extract_answer(responses[k]) is not None
            ]
            items = [
                (
                    str(extra[k].get("question", "")),
                    str(extra[k]["answer"]),
                    str(extract_answer(responses[k])),
                )
                for k in rows
            ]
            if _metric == "self_judge":
                judged = self._self_judge_scores(items)
            else:
                from quarl.memsp.llm_judge import judge_scores
                judged = judge_scores(items)
            for k, score in zip(rows, judged):
                if score is None:
                    judge_fallbacks += 1
                else:
                    judge_by_row[k] = float(score)
        for k in range(n_solver):
            prediction = extract_answer(responses[k])
            lexical_solver_scores[k] = (
                best_token_f1(prediction, [extra[k]["answer"]])
                if prediction is not None else 0.0
            )
            base_score = answer_reward_score(
                prediction,
                [extra[k]["answer"]],
                getattr(self, "answer_reward_metric", "token_f1"),
            ) if prediction is not None else 0.0
            if k in judge_by_row:
                _w = float(getattr(self, "answer_reward_f1_blend", 0.0))
                base_score = (1.0 - _w) * judge_by_row[k] + _w * float(lexical_solver_scores[k])
            # In search mode the solver has no memory in-context: no completed,
            # well-formed tool call means its answer is unsupported, so it must
            # score 0. In-context rows legitimately answer without searching,
            # so the rule must not apply there. Two independent requirements,
            # both enforced: (1) at least one search actually occurred
            # (extract_search_queries non-empty -- search_contract_valid alone
            # is vacuously True when nothing was attempted at all, which is
            # right for the metric but wrong here); (2) every attempted search
            # was well-formed (search_contract_valid) -- a response with one
            # clean search AND a separate malformed/dangling one elsewhere is
            # still a contract violation, matching extract_answer's own
            # fail-the-whole-response-on-any-malformation precedent. 2026-08-01:
            # using only the looser (1) under-corrected the original
            # malformed-search bug fix (qprop32 step30: 0.3473 loose vs 0.3386
            # requiring both).
            search_evidence_valid_flags[k] = solver_search_evidence_valid(
                responses[k], extra[k].get("search_mode", 1)
            )
            if not search_evidence_valid_flags[k]:
                base_score = 0.0
            raw_solver_scores[k] = base_score
            raw_lexical_solver_scores[k] = (
                lexical_solver_scores[k] if search_evidence_valid_flags[k] else 0.0
            )

        # Preserve raw F1 for writer/proposer credit and answerability tests.
        # Apply search-efficiency shaping only to the solver policy update, so
        # memory quality is never blamed for a solver's redundant tool use.
        wasted_search_counts = np.asarray([
            _wasted_search_calls(response) for response in responses
        ], dtype=np.float32)
        useful_search_counts = np.asarray([
            _useful_search_calls(response) for response in responses
        ], dtype=np.float32)
        solver_policy_scores = np.maximum(
            0.0,
            raw_solver_scores
            - self.solver_search_efficiency_penalty * wasted_search_counts,
        )
        for k in range(n_solver):
            # Keep the exact scalar path beside the generated output. Aggregate
            # metrics cannot reveal a high-reward malformed or wasteful sample.
            extra[k]["solver_lexical_token_f1"] = float(lexical_solver_scores[k])
            extra[k]["solver_search_evidence_valid"] = bool(
                search_evidence_valid_flags[k]
            )
            # Keep the historical F1 diagnostic truthful even when the policy
            # reward is exact match. New consumers use the metric-labelled
            # generic fields below.
            extra[k]["solver_raw_f1_reward"] = float(
                raw_lexical_solver_scores[k]
            )
            extra[k]["solver_raw_answer_reward"] = float(raw_solver_scores[k])
            # pure judge verdict (before any F1 blend) so the self-judge bias audit stays valid
            extra[k]["solver_judge_score"] = float(judge_by_row[k]) if k in judge_by_row else None
            extra[k]["solver_answer_reward_metric"] = getattr(
                self, "answer_reward_metric", "token_f1"
            )
            extra[k]["solver_wasted_search_calls"] = int(wasted_search_counts[k])
            extra[k]["solver_search_efficiency_penalty"] = float(
                self.solver_search_efficiency_penalty * wasted_search_counts[k]
            )
            extra[k]["solver_policy_reward"] = float(solver_policy_scores[k])

        # aggregate per (writer i, question j): mean over rollout_n branches
        acc = {}  # (i, j) -> [scores]
        lexical_acc = {}  # same grouping, independent token-F1 diagnostic
        for k in range(n_solver):
            key = (int(extra[k]["writer_idx"]), int(extra[k]["q_idx"]))
            acc.setdefault(key, []).append(raw_solver_scores[k])
            lexical_acc.setdefault(key, []).append(raw_lexical_solver_scores[k])

        def f1_for(i: int, j: int) -> float:
            return float(np.mean(acc.get((i, j), [0.0])))

        def grounded_for(i: int, j: int) -> float:
            # 2026-09-25: `c[i][j]` is `int(mean_f1 >= verification_f1_threshold)`
            # (_solver_sufficiency_check) -- a hard 0.5 binary gate on a
            # continuous in-context probe score. With writer_grounding_gated_f1
            # (every real launcher's actual default is true, not the
            # __init__ default of false) the per-question writer reward
            # multiplies by this gate, so c=0 zeroes the WHOLE reward for
            # that question regardless of how well the downstream, full
            # live-search solver actually did. Measured this session:
            # ~30% of temporal/multi-hop questions land at c=0 by step 30-50,
            # and per the sufficiency check's own rationale text, over 90%
            # of those have the evidence present in the writer's hint (the
            # underlying probe just missed the F1 threshold -- exactly the
            # kind of wrong-date/paraphrase brittleness this session already
            # confirmed token_f1 is prone to). Use the continuous score the
            # same check already computes (`_last_sufficiency_f1`, set by
            # _solver_sufficiency_check right before this function runs)
            # instead of the threshold's binary verdict -- no magic cutoff
            # silently discarding partial credit. Falls back to the binary
            # `c[i][j]` only when the continuous grid isn't available (e.g.
            # a direct unit-test call that bypasses _solver_sufficiency_check).
            f1_grid = getattr(self, "_last_sufficiency_f1", None)
            if f1_grid is not None and i < len(f1_grid) and j < len(f1_grid[i]):
                return float(f1_grid[i][j])
            return float(c[i][j])

        writer_vals = torch.zeros(n_writers, dtype=torch.float32)
        writer_f1_components = []
        writer_grounded_components = []
        writer_exact_duplicate_changes = []
        writer_quality_penalties = []
        writer_quality_penalties_uncapped = []

        def exact_duplicate_count(record: dict) -> int:
            facts = [
                " ".join(str(entry.get("fact", entry.get("text", ""))).lower().split())
                for entry in record.get("entries", [])
                if isinstance(entry, dict)
                and str(entry.get("fact", entry.get("text", ""))).strip()
            ]
            return len(facts) - len(set(facts))

        for i in range(n_writers):
            kinds = questions_per_mem[i] if questions_per_mem else [{} for _ in c[i]]
            if not kinds:
                # This dialog's live proposer produced zero valid questions
                # this step (2026-07-27: no cross-dialog/pool substitute
                # anymore -- see grouped_stage4_question_sources). Every
                # writer_n alternative for this dialog shares this same empty
                # question set. Keep a neutral diagnostic value here;
                # writer_update_indices excludes the complete group from the
                # actor update so KL/entropy cannot create hidden gradients.
                writer_vals[i] = 0.0
                writer_f1_components.append(0.0)
                writer_grounded_components.append(0.0)
                writer_exact_duplicate_changes.append(0)
                writer_quality_penalties.append(0.0)
                writer_quality_penalties_uncapped.append(0.0)
                mem_records[i]["writer_reward_components"] = {
                    "trainable": False,
                    "reason": "no_live_probe_questions",
                    "final_reward": 0.0,
                }
                continue
            # Keep end-task solver F1 dominant, but add retrieval-independent
            # credit when the current solver can answer directly from
            # provenance-selected memory. This is not a frozen judge and does
            # not remove solver-competence/co-adaptation effects; it isolates
            # the live-search stage only. Average represented
            # qtypes uniformly so a plentiful easy type cannot drown out a rare
            # multi-hop/temporal probe. Invalid contracts still override below.
            mean_f1 = float(np.mean([f1_for(i, j) for j in range(len(kinds))]))
            mean_grounded = float(np.mean([
                grounded_for(i, j) for j in range(len(kinds))
            ]))
            if self.writer_grounding_gated_f1:
                per_question_reward = [
                    grounded_for(i, j) * (
                        self.writer_grounded_credit
                        + (1.0 - self.writer_grounded_credit) * f1_for(i, j)
                    )
                    for j in range(len(kinds))
                ]
            else:
                per_question_reward = [
                    (1.0 - self.writer_grounded_credit)
                    * f1_for(i, j)
                    + self.writer_grounded_credit * grounded_for(i, j)
                    for j in range(len(kinds))
                ]
            if self.writer_type_balanced_reward:
                by_type = {}
                for question, reward in zip(kinds, per_question_reward):
                    # coverage probes are their own bucket (2026-09-30): one
                    # more represented type, weighted equally with the rest.
                    bucket = (
                        "coverage" if question.get("kind") == "coverage"
                        else question.get("qtype", "unknown")
                    )
                    by_type.setdefault(bucket, []).append(reward)
                writer_content_reward = float(np.mean([
                    np.mean(rewards) for rewards in by_type.values()
                ]))
            else:
                writer_content_reward = float(np.mean(per_question_reward))
            charged_tokens = mem_records[i]["n_tokens"] - int(
                mem_records[i].get("pre_memory_n_tokens", 0)
            )
            post_duplicate_count = exact_duplicate_count(mem_records[i])
            pre_duplicate_count = int(
                mem_records[i].get("pre_memory_exact_duplicate_count", 0)
            )
            duplicate_change = post_duplicate_count - pre_duplicate_count
            exact_duplicate_penalty_uncapped = (
                getattr(self, "writer_exact_duplicate_penalty", 0.0)
                * max(0, duplicate_change)
            )
            # 2026-09-08: drop_invalid_provenance_ops/drop_invalid_target_ops
            # (stage2_prompts.py) already salvage the transaction instead of
            # zeroing it for one invented citation or wrong-target id -- but
            # a salvaged op is otherwise indistinguishable in the reward from
            # one that was never attempted (op_failures is diagnostics-only
            # everywhere else in this file, never read by any reward path).
            # That is the same silent-signal gap the salvage itself was
            # built to fix on the OTHER side (an all-or-nothing -1.0): the
            # writer must see some real, capped consequence for citing a
            # fact/target that does not exist, or it has no gradient telling
            # it the hallucination was bad rather than merely unnecessary.
            bad_reference_op_count = sum(
                (mem_records[i].get("op_failures") or {}).get(reason, 0)
                for reason in ("bad_target_id", "bad_provenance")
            )
            bad_reference_penalty_uncapped = (
                getattr(self, "writer_bad_reference_penalty", 0.0)
                * bad_reference_op_count
            )
            quality_penalty_uncapped = (
                exact_duplicate_penalty_uncapped + bad_reference_penalty_uncapped
            )
            writer_quality_penalty = min(
                getattr(
                    self,
                    "writer_quality_penalty_cap",
                    quality_penalty_uncapped,
                ),
                quality_penalty_uncapped,
            )
            quality_scale = (
                writer_quality_penalty / quality_penalty_uncapped
                if quality_penalty_uncapped > 0.0 else 0.0
            )
            exact_duplicate_penalty = exact_duplicate_penalty_uncapped * quality_scale
            bad_reference_penalty = bad_reference_penalty_uncapped * quality_scale
            size_pen = self.mu * charged_tokens / max(
                1, mem_records[i].get("budget", self.memory_budget)
            )
            if (
                not mem_records[i].get("contract_valid", True)
                and not mem_records[i].get("envelope_valid", False)
            ):
                # Unreadable envelope: nothing was applied, so no partial credit.
                writer_vals[i] = self.writer_invalid_penalty
                reward_reason = "invalid_contract_override"
            elif not mem_records[i].get("contract_valid", True):
                # 2026-09-28 (ported from staged_repo_20260924_historyredesign):
                # a readable envelope with some invalid items still applied its
                # valid siblings; charge in proportion to the invalid fraction,
                # floored at the fully-invalid penalty.
                invalid_op_frac = 1.0 - float(mem_records[i].get("valid_op_frac", 0.0))
                writer_vals[i] = max(
                    self.writer_invalid_penalty,
                    writer_content_reward - size_pen - writer_quality_penalty
                    - abs(self.writer_invalid_penalty) * invalid_op_frac,
                )
                reward_reason = "partial_invalid_proportional"
            elif mem_records[i].get("transaction_rejected", False):
                # The syntax can be perfect while the environment applies none
                # of it. A neutral no-op reward taught no distinction between a
                # deliberate no-op and a 62-operation transaction that exceeded
                # the announced budget; make that outcome explicit and causal.
                writer_vals[i] = self.writer_transaction_rejected_penalty
                reward_reason = "transaction_rejected_override"
            else:
                writer_vals[i] = (
                    writer_content_reward - size_pen - writer_quality_penalty
                )
                reward_reason = "valid_causal_reward"
            writer_f1_components.append(mean_f1)
            writer_grounded_components.append(mean_grounded)
            writer_exact_duplicate_changes.append(duplicate_change)
            writer_quality_penalties.append(writer_quality_penalty)
            writer_quality_penalties_uncapped.append(quality_penalty_uncapped)
            mem_records[i]["writer_reward_components"] = {
                "trainable": True,
                "reason": reward_reason,
                "type_balanced": bool(self.writer_type_balanced_reward),
                "solver_f1_component_mean": mean_f1,
                "solver_answer_reward_component_mean": mean_f1,
                "answer_reward_metric": getattr(
                    self, "answer_reward_metric", "token_f1"
                ),
                "grounded_support_component_mean": mean_grounded,
                "grounded_credit_weight": float(self.writer_grounded_credit),
                "grounding_gated_f1": bool(self.writer_grounding_gated_f1),
                "content_reward": writer_content_reward,
                "charged_memory_token_change": int(charged_tokens),
                "memory_budget": int(mem_records[i].get("budget", self.memory_budget)),
                "mu_size_penalty": float(self.mu),
                "size_penalty": float(size_pen),
                "post_memory_exact_duplicate_count": int(post_duplicate_count),
                "pre_memory_exact_duplicate_count": int(pre_duplicate_count),
                "exact_duplicate_count_change": int(duplicate_change),
                "exact_duplicate_penalty": float(exact_duplicate_penalty),
                "exact_duplicate_penalty_uncapped": float(
                    exact_duplicate_penalty_uncapped
                ),
                "bad_reference_penalty": float(bad_reference_penalty),
                "bad_reference_penalty_uncapped": float(
                    bad_reference_penalty_uncapped
                ),
                "bad_reference_op_count": int(bad_reference_op_count),
                "writer_quality_penalty_uncapped": float(
                    quality_penalty_uncapped
                ),
                "writer_quality_penalty_cap": float(getattr(
                    self, "writer_quality_penalty_cap", quality_penalty_uncapped
                )),
                "writer_quality_penalty": float(writer_quality_penalty),
                "invalid_contract_penalty": float(self.writer_invalid_penalty),
                "transaction_rejected_penalty": float(
                    self.writer_transaction_rejected_penalty
                ),
                "transaction_rejection": mem_records[i].get("transaction_rejection"),
                "final_reward": float(writer_vals[i]),
            }

        # Direct F1, no judge-gating here: only judge-passing branches are ever
        # selected for the actual solver update (`passing` filter in fit()),
        # so multiplying by the judge verdict here was a no-op for every
        # branch that reaches training (c=1) and irrelevant for every branch
        # that doesn't (excluded before its reward value is ever used).
        solver_vals = torch.tensor(solver_policy_scores)

        # attribution: write-failure (judge 0) / read-failure (judge 1, solver 0) / success
        attr = Counter()
        for (i, j), scores in acc.items():
            if c[i][j] == 0:
                attr["write_failure"] += 1
            elif np.mean(scores) == 0:
                attr["read_failure"] += 1
            else:
                attr["success"] += 1

        metrics = {
            "memsp/solver_llm_judge_fallbacks": float(judge_fallbacks),
            "memsp/solver_llm_judge_scored": float(len(judge_by_row)),
            "memsp/judge_pass_rate": float(np.mean([v for ci in c for v in ci])) if any(c) else 0.0,
            # 2026-08-07: self-play now (_solver_sufficiency_check) -- mean
            # solver F1 on the writer's own hint-narrowed read, not just the
            # thresholded pass/fail above. Field name kept as
            # `_last_sufficiency_f1` (not `_last_judge_*`) since it's new.
            "memsp/writer_sufficiency_f1_mean": (
                float(np.mean([f for row in getattr(self, "_last_sufficiency_f1", []) for f in row]))
                if getattr(self, "_last_sufficiency_f1", None) else 0.0
            ),
            "memsp/solver_f1_on_passing": float(
                np.mean([
                    np.mean(s) for (i, j), s in lexical_acc.items()
                    if c[i][j] == 1
                ]) or 0.0
            ) if any(c[i][j] for (i, j) in lexical_acc) else 0.0,
            "memsp/solver_f1_all": (
                float(np.mean(raw_lexical_solver_scores)) if n_solver else 0.0
            ),
            "memsp/solver_answer_reward_on_passing": float(
                np.mean([np.mean(s) for (i, j), s in acc.items() if c[i][j] == 1]) or 0.0
            ) if any(c[i][j] for (i, j) in acc) else 0.0,
            "memsp/solver_answer_reward_all": (
                float(np.mean(raw_solver_scores)) if n_solver else 0.0
            ),
            "memsp/solver_policy_reward_mean": (
                float(np.mean(solver_policy_scores)) if n_solver else 0.0
            ),
            "memsp/solver_answer_contract_valid_rate": float(np.mean([
                extract_answer(response) is not None for response in responses
            ])) if responses else 0.0,
            "memsp/solver_search_contract_valid_rate": float(np.mean([
                search_contract_valid(response) for response in responses
            ])) if responses else 0.0,
            "memsp/solver_search_count_mean": float(np.mean([
                len(extract_search_queries(response)) for response in responses
            ])) if responses else 0.0,
            # --- retrieval/search efficiency diagnostics (2026-08-02) ---
            # Aggregate F1 hides where a step's loss came from. These separate
            # "the solver never saw the evidence" from "it saw it and misread
            # it", and expose search calls that cost a generation turn but
            # returned nothing. Measured once offline on qprop32 step30: only
            # 36.7% of questions had their gold evidence retrieved (F1 0.58
            # when they did, 0.08 when they did not), effective useful search
            # calls averaged 1.45 of a nominal budget of 2, and 54.5% of second
            # queries were near-duplicates of the first.
            "memsp/solver_evidence_hit_rate": _mean_or_zero([
                _answer_tokens_in_observations(responses[k], str(extra[k].get("answer", "")))
                for k in range(n_solver)
            ]),
            "memsp/solver_useful_search_calls_mean": _mean_or_zero([
                _useful_search_calls(response) for response in responses
            ]),
            # Before 2026-08-08 this field was incorrectly the mean NUMBER of
            # wasted calls per response, despite its ``_rate`` name. Values
            # above 1.0 were therefore possible and were misread as 80-98% in
            # experiment notes. Keep that useful count under an honest name;
            # the rate is now the call-weighted fraction and is bounded [0,1].
            "memsp/solver_wasted_search_calls_mean": float(
                np.mean(wasted_search_counts)
            ) if n_solver else 0.0,
            "memsp/solver_wasted_search_call_rate": float(
                np.sum(wasted_search_counts)
                / max(1.0, float(np.sum(wasted_search_counts + useful_search_counts)))
            ),
            "memsp/solver_near_duplicate_query_rate": _mean_or_zero([
                _has_near_duplicate_query(response) for response in responses
            ]),
            "memsp/solver_no_search_result_rate": float(np.mean([
                '"result": "no results"' in response or "<information>no results</information>" in response
                for response in responses
            ])) if responses else 0.0,
            "memsp/solver_high_raw_f1_wasted_search_rate": _mean_or_zero([
                float(wasted_search_counts[k] > 0)
                for k in range(n_solver) if raw_lexical_solver_scores[k] >= 0.8
            ]),
            "memsp/solver_high_raw_f1_judge_reject_rate": _mean_or_zero([
                float(extra[k].get("judge_pass", 0) == 0)
                for k in range(n_solver) if raw_lexical_solver_scores[k] >= 0.8
            ]),
            "memsp/search_invalid_rate": float(np.mean([
                any(not [t for t in re.findall(r"\w+", q.lower())
                         if t not in {"a", "an", "and", "or", "the", "when", "where", "what", "who"}]
                    for q in re.findall(r"<search>(.*?)</search>", response, re.S | re.I))
                for response in responses
            ])) if responses else 0.0,
            "memsp/mem_tokens_mean": float(np.mean([r["n_tokens"] for r in mem_records])),
            # capacity and budget are the same number now (no separate slack --
            # see the prefix_refresh config comment), so this is the only
            # fullness fraction; a prior "mem_capacity_frac" duplicating it
            # exactly was removed.
            "memsp/mem_budget_frac": float(np.mean([
                r["n_tokens"] / max(1, r.get("budget", self.memory_budget)) for r in mem_records
            ])),
            "memsp/overflow_rate": float(np.mean([r["overflow"] for r in mem_records])),
            "memsp/empty_memory_rate": float(np.mean([not r["entries"] for r in mem_records])),
            "memsp/mem_entries_mean": float(np.mean([len(r["entries"]) for r in mem_records])),
            "memsp/max_entry_tokens_mean": float(np.mean([
                max((len(self.tokenizer.encode(
                    charged_text(e) if isinstance(e, dict) else str(e),
                    add_special_tokens=False,
                )) for e in r["entries"]), default=0)
                for r in mem_records
            ])),
            "memsp/writer_reward_mean": float(writer_vals.mean()),
            "memsp/writer_reward_f1_component_mean": float(np.mean(writer_f1_components)),
            "memsp/writer_reward_grounded_component_mean": float(
                np.mean(writer_grounded_components)
            ),
            "memsp/writer_exact_duplicate_change_mean": float(
                np.mean(writer_exact_duplicate_changes)
            ),
            "memsp/writer_quality_penalty_mean": float(
                np.mean(writer_quality_penalties)
            ),
            "memsp/writer_quality_penalty_uncapped_mean": float(
                np.mean(writer_quality_penalties_uncapped)
            ),
            "memsp/writer_quality_penalty_cap_hit_rate": _mean_or_zero([
                float(uncapped > applied + 1e-12)
                for uncapped, applied in zip(
                    writer_quality_penalties_uncapped, writer_quality_penalties
                )
            ]),
            "memsp/writer_positive_reward_duplicate_increase_rate": _mean_or_zero([
                float(writer_exact_duplicate_changes[i] > 0)
                for i in range(n_writers) if float(writer_vals[i]) > 0
            ]),
            "memsp/writer_invalid_reward_override_rate": float(np.mean([
                not record.get("contract_valid", True) for record in mem_records
            ])),
            "memsp/writer_transaction_rejected_rate": float(np.mean([
                record.get("transaction_rejected", False) for record in mem_records
            ])),
            "memsp/writer_emitted_source_span_coverage_mean": float(np.mean([
                record.get("emitted_source_span_coverage", 0.0)
                for record in mem_records
            ])),
            "memsp/attr_write_failure": attr["write_failure"],
            "memsp/attr_read_failure": attr["read_failure"],
            "memsp/attr_success": attr["success"],
        }
        n_attributed = sum(attr.values())
        metrics.update({
            # Counts are retained for backward-compatible plots.  Rates make
            # comparisons valid when question count or batch composition changes.
            "memsp/attr_write_failure_rate": attr["write_failure"] / max(1, n_attributed),
            "memsp/attr_read_failure_rate": attr["read_failure"] / max(1, n_attributed),
            "memsp/attr_success_rate": attr["success"] / max(1, n_attributed),
        })

        # Per-qtype training-time solver F1 / reward (same definitions as the
        # aggregates above), so each qtype's in-training learning curve is
        # visible before validation reports it.
        solver_qtypes = [str(extra[k].get("qtype") or "unknown") for k in range(n_solver)]
        for qtype in sorted(set(solver_qtypes)):
            rows_q = [k for k in range(n_solver) if solver_qtypes[k] == qtype]
            metrics[f"memsp/solver_f1_{qtype}"] = float(np.mean(raw_lexical_solver_scores[rows_q]))
            metrics[f"memsp/solver_answer_reward_{qtype}"] = float(np.mean(raw_solver_scores[rows_q]))
            metrics[f"memsp/solver_policy_reward_{qtype}"] = float(np.mean(solver_policy_scores[rows_q]))
            metrics[f"memsp/solver_n_{qtype}"] = float(len(rows_q))

        # stage-2/4: retention vs new breakdown + judge-pass by probe distance (M6 acceptance curve)
        if questions_per_mem is not None:
            by_kind: Dict[str, List[int]] = {}
            by_dist: Dict[str, List[int]] = {}
            for i, qs in enumerate(questions_per_mem):
                for j, q in enumerate(qs):
                    kind = q.get("kind", "new")
                    by_kind.setdefault(kind, []).append(c[i][j])
                    if kind in {"retention", "reservoir_retention"}:
                        d = int(q.get("distance", 0))
                        bucket = "d1_4" if d <= 4 else ("d5_9" if d <= 9 else "d10p")
                        by_dist.setdefault(bucket, []).append(c[i][j])
            for kind, vals in by_kind.items():
                metrics[f"memsp/judge_pass_{kind}"] = float(np.mean(vals))
            for bucket, vals in by_dist.items():
                metrics[f"memsp/judge_pass_dist_{bucket}"] = float(np.mean(vals))
            metrics["memsp/ops_emitted_mean"] = float(np.mean([r.get("n_ops", 0) for r in mem_records]))
            metrics["memsp/ops_applied_frac"] = float(np.mean([
                r.get("n_ops_applied", 0) / max(1, r.get("n_ops", 1)) for r in mem_records
            ]))
            metrics["memsp/writer_partial_parse_rate"] = float(np.mean([
                r.get("partial_parse", False) for r in mem_records
            ]))
            metrics["memsp/writer_contract_valid_rate"] = float(np.mean([
                r.get("contract_valid", False) for r in mem_records
            ]))
            metrics["memsp/writer_envelope_valid_rate"] = float(np.mean([
                r.get("envelope_valid", False) for r in mem_records
            ]))
            parse_errors = Counter(r.get("parse_error") or "none" for r in mem_records)
            for error in (
                "invalid_json", "unexpected_markup", "too_many_operations",
                "invalid_provenance",
            ):
                metrics[f"memsp/writer_reject_{error}_rate"] = sum(
                    count for name, count in parse_errors.items()
                    if name == error or (error == "invalid_provenance" and name.startswith("invalid_provenance:"))
                ) / max(1, len(mem_records))
            metrics["memsp/writer_invalid_ops_mean"] = float(np.mean([
                r.get("invalid_ops", 0) for r in mem_records
            ]))
            metrics["memsp/writer_semantic_update_warning_rate"] = float(np.mean([
                bool(r.get("semantic_update_warnings")) for r in mem_records
            ]))
            metrics["memsp/writer_semantic_update_warnings_mean"] = float(np.mean([
                len(r.get("semantic_update_warnings") or []) for r in mem_records
            ]))
            # Shadow diagnostics added 2026-08-04 alongside update_retention_score:
            # separates the writer_reward_mean trend into its two conflated
            # drivers (contract-format compliance vs actual content quality),
            # and surfaces per-op retention directly -- both were previously
            # only recoverable by hand from raw trajectory dumps. See
            # program.md's writer-reward-investigation section for why.
            all_retention_scores = [
                score for r in mem_records
                for score in (r.get("update_retention_scores") or [])
            ]
            if all_retention_scores:
                metrics["memsp/writer_update_retention_mean"] = float(
                    np.mean(all_retention_scores)
                )
            valid_content_rewards = [
                r["writer_reward_components"]["content_reward"]
                for r in mem_records
                if r.get("contract_valid", False)
                and isinstance(r.get("writer_reward_components"), dict)
                and "content_reward" in r["writer_reward_components"]
            ]
            if valid_content_rewards:
                metrics["memsp/writer_content_reward_valid_only_mean"] = float(
                    np.mean(valid_content_rewards)
                )
            valid_reward_components = [
                r["writer_reward_components"]
                for r in mem_records
                if r.get("contract_valid", False)
                and isinstance(r.get("writer_reward_components"), dict)
                and "size_penalty" in r["writer_reward_components"]
            ]
            if valid_reward_components:
                signed_size_terms = np.asarray([
                    float(c["size_penalty"]) for c in valid_reward_components
                ])
                abs_content_terms = np.asarray([
                    abs(float(c.get("content_reward", 0.0)))
                    for c in valid_reward_components
                ])
                metrics["memsp/writer_size_penalty_valid_only_mean"] = float(
                    np.mean(signed_size_terms)
                )
                metrics["memsp/writer_size_term_abs_valid_only_mean"] = float(
                    np.mean(np.abs(signed_size_terms))
                )
                metrics["memsp/writer_size_to_abs_content_ratio"] = float(
                    np.mean(np.abs(signed_size_terms))
                    / max(1e-12, float(np.mean(abs_content_terms)))
                )
                metrics["memsp/writer_charged_token_change_valid_only_mean"] = float(
                    np.mean([
                        float(c.get("charged_memory_token_change", 0.0))
                        for c in valid_reward_components
                    ])
                )
            metrics["memsp/writer_mu_size_penalty"] = float(self.mu)
            metrics["memsp/writer_mean_ops_per_write"] = float(np.mean([
                r.get("n_ops", 0) for r in mem_records
            ]))
            metrics["memsp/writer_history_evicted_versions"] = float(sum(
                int(r.get("history_evicted_versions", 0) or 0)
                for r in mem_records
            ))
            metrics["memsp/writer_history_evicted_source_spans"] = float(sum(
                int(r.get("history_evicted_source_spans", 0) or 0)
                for r in mem_records
            ))
            for reason in (
                "budget", "dense_entry_limit", "unknown_id",
                "invalid_operation", "bad_target_id", "bad_provenance", "other",
            ):
                metrics[f"memsp/ops_failed_{reason}"] = sum(
                    r.get("op_failures", {}).get(reason, 0) for r in mem_records
                )
            op_kinds = Counter()
            attempted_op_kinds = Counter()
            for r in mem_records:
                op_kinds.update(r.get("op_kinds") or {})
                attempted_op_kinds.update(r.get("attempted_op_kinds") or {})
            total_ops = max(1, sum(op_kinds.values()))
            # 2026-09-02: attempted_* counts UPDATE/DELETE before
            # drop_invalid_target_ops removes a bad-target-id op, so a
            # widening gap between attempted and applied here -- not just a
            # low applied share on its own -- is the real signal that the
            # policy is trying UPDATE/DELETE more but still getting ids
            # wrong, versus genuinely not attempting them at all.
            total_attempted_ops = max(1, sum(attempted_op_kinds.values()))
            for kind in ("add", "update", "delete"):
                metrics[f"memsp/writer_op_share_{kind}"] = op_kinds.get(kind, 0) / total_ops
                metrics[f"memsp/writer_op_share_attempted_{kind}"] = (
                    attempted_op_kinds.get(kind, 0) / total_attempted_ops
                )

        return (
            self._place_last_token(writer_vals, writer_batch),
            self._place_last_token(solver_vals, solver_batch),
            metrics,
            acc,
        )

    def _dump_memsp_step(
        self, writer_batch, solver_batch, mem_records, questions_per_mem, c,
        *, split: str = "train", batch_idx: Optional[int] = None,
    ):
        """Persist every branch needed for post-hoc write/read failure analysis."""
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        out_dir = os.path.join(
            run_dir, "trajectories" if split == "train" else "validation_trajectories"
        )
        os.makedirs(out_dir, exist_ok=True)
        writer_text = self.tokenizer.batch_decode(
            writer_batch.batch["responses"], skip_special_tokens=True
        )
        solver_text = self.tokenizer.batch_decode(
            solver_batch.batch["responses"], skip_special_tokens=True
        )
        # Reduce each row once.  Calling ``sum().item()`` inside the solver-row
        # loop repeated the same writer reduction for every question branch
        # and forced hundreds of tiny device/host synchronizations while
        # writing a typical full-self-play artifact.
        writer_rewards = (
            writer_batch.batch["token_level_scores"]
            .sum(dim=-1)
            .detach()
            .cpu()
            .tolist()
        )
        solver_rewards = (
            solver_batch.batch["token_level_scores"]
            .sum(dim=-1)
            .detach()
            .cpu()
            .tolist()
        )
        writer_response_tokens = (
            writer_batch.batch["response_mask"]
            .sum(dim=-1)
            .detach()
            .cpu()
            .tolist()
            if "response_mask" in writer_batch.batch
            else [0 for _ in writer_text]
        )
        writer_non_tensor = getattr(writer_batch, "non_tensor_batch", {}) or {}
        writer_extra = writer_non_tensor.get(
            "extra_info", np.array([{} for _ in writer_text], dtype=object)
        )

        writer_review_diagnostics = [{
            "writer_architecture": "one_pass",
            "writer_generation_temperature": getattr(self, "writer_temperature", None),
        } for _ in writer_extra]
        solver_extra = solver_batch.non_tensor_batch["extra_info"]
        suffix = "" if batch_idx is None else f"_batch_{batch_idx:02d}"
        path = os.path.join(out_dir, f"step_{self.global_steps:04d}{suffix}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for k, response in enumerate(solver_text):
                ex = solver_extra[k]
                i, j = int(ex["writer_idx"]), int(ex["q_idx"])
                prediction = extract_answer(response)
                writer_reward = float(writer_rewards[i])
                review_diagnostics = writer_review_diagnostics[i]
                record = {
                    "step": self.global_steps,
                    "run": self.run_namespace,
                    "episode_id": mem_records[i]["episode_id"],
                    "writer_idx": i,
                    "writer_response": writer_text[i],
                    "writer_response_chars": len(writer_text[i]),
                    "writer_response_tokens": int(writer_response_tokens[i]),
                    **review_diagnostics,
                    "memory": mem_records[i]["memory_text"],
                    "memory_tokens": mem_records[i]["n_tokens"],
                    "memory_budget": mem_records[i].get("budget", self.memory_budget),
                    "writer_reward": writer_reward,
                    "writer_reward_components": mem_records[i].get(
                        "writer_reward_components", {}
                    ),
                    "question_idx": j,
                    "operations_emitted": mem_records[i].get("n_ops"),
                    "writer_contract_valid": mem_records[i].get("contract_valid", False),
                    "writer_parse_error": mem_records[i].get("parse_error"),
                    "writer_invalid_ops": mem_records[i].get("invalid_ops", 0),
                    "operation_failures": mem_records[i].get("op_failures", {}),
                    "semantic_update_warnings": mem_records[i].get(
                        "semantic_update_warnings", []
                    ),
                    "update_retention_scores": mem_records[i].get(
                        "update_retention_scores", []
                    ),
                    "question": ex["question"],
                    "gold": ex["answer"],
                    "qtype": ex.get("qtype", ""),
                    "proposer_candidate_idx": ex.get("proposer_candidate_idx"),
                    "kind": questions_per_mem[i][j].get("kind", ""),
                    "distance": questions_per_mem[i][j].get("distance", 0),
                    "judge_pass": int(c[i][j]),
                    "judge_rationale": ex.get("judge_rationale", ""),
                    "search_queries": extract_search_queries(response),
                    "solver_response": response,
                    "solver_answer_contract_valid": prediction is not None,
                    "prediction": prediction,
                    "solver_lexical_token_f1": ex.get("solver_lexical_token_f1"),
                    "solver_search_evidence_valid": ex.get(
                        "solver_search_evidence_valid"
                    ),
                    "solver_raw_f1_reward": ex.get("solver_raw_f1_reward"),
                    "solver_judge_score": ex.get("solver_judge_score"),
                    "solver_raw_answer_reward": ex.get(
                        "solver_raw_answer_reward"
                    ),
                    "solver_answer_reward_metric": ex.get(
                        "solver_answer_reward_metric",
                        getattr(self, "answer_reward_metric", "token_f1"),
                    ),
                    "solver_policy_reward": ex.get("solver_policy_reward"),
                    "solver_wasted_search_calls": ex.get(
                        "solver_wasted_search_calls", 0
                    ),
                    "solver_search_efficiency_penalty": ex.get(
                        "solver_search_efficiency_penalty", 0.0
                    ),
                    "solver_reward": float(solver_rewards[k]),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _dump_proposer_step(
        self,
        prop_gen: DataProto,
        prop_cands: List[dict],
        prop_tasks: List[dict],
        solver_gen: DataProto,
    ):
        """Persist every proposer candidate, gate decision, and downstream use.

        This intentionally includes rejected candidates. Aggregate rejection
        counters cannot reveal whether a gate rejected a valid question.
        """
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        out_dir = os.path.join(run_dir, "proposer_candidates")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"step_{self.global_steps:04d}.jsonl")

        solver_responses = self.tokenizer.batch_decode(
            solver_gen.batch["responses"], skip_special_tokens=True
        )
        solver_extras = solver_gen.non_tensor_batch["extra_info"]
        downstream: Dict[int, List[dict]] = {}
        for response, extra in zip(solver_responses, solver_extras):
            candidate_idx = extra.get("proposer_candidate_idx")
            if candidate_idx is None:
                continue
            prediction = extract_answer(response)
            lexical_token_f1 = (
                best_token_f1(prediction, [extra["answer"]])
                if prediction is not None else 0.0
            )
            raw_answer_reward = float(
                extra.get(
                    "solver_raw_answer_reward",
                    extra.get("solver_raw_f1_reward", lexical_token_f1),
                )
            )
            downstream.setdefault(int(candidate_idx), []).append({
                "writer_idx": int(extra["writer_idx"]),
                "question_idx": int(extra["q_idx"]),
                "judge_memory_sufficient": int(extra["judge_pass"]),
                "judge_rationale": extra.get("judge_rationale", ""),
                "search_queries": extract_search_queries(response),
                "prediction": prediction,
                "answer_contract_valid": prediction is not None,
                "token_f1": lexical_token_f1,
                "lexical_token_f1": lexical_token_f1,
                "answer_reward": raw_answer_reward,
                "answer_reward_metric": extra.get(
                    "solver_answer_reward_metric",
                    getattr(self, "answer_reward_metric", "token_f1"),
                ),
                "search_evidence_valid": extra.get("solver_search_evidence_valid"),
                "wasted_search_calls": extra.get("solver_wasted_search_calls", 0),
                "solver_policy_reward": extra.get("solver_policy_reward"),
                "solver_response": response,
            })

        with open(path, "w", encoding="utf-8") as f:
            for k, rec in enumerate(prop_cands):
                task = prop_tasks[k]
                branches = downstream.get(k, [])
                record = {
                    "step": self.global_steps,
                    "run": self.run_namespace,
                    "candidate_idx": k,
                    "dialog_idx": k // self.qprop_n,
                    "stream_id": task["stream_id"],
                    "window_id": task["window_id"],
                    "qtype": rec.get("qtype"),
                    "infeasible_qtypes": rec.get("infeasible_qtypes", []),
                    # Per-candidate, derived from the turns this candidate cited
                    # rather than from its dialog's pool -- the artifact has to
                    # carry it for that to be auditable at all.
                    "distance": rec.get("distance"),
                    "retrieved_memory_ids": rec.get("retrieved_memory_ids", []),
                    "retrieved_memory_candidate_count": rec.get(
                        "retrieved_memory_candidate_count", 0
                    ),
                    "retrieved_memory_global_limit": rec.get(
                        "retrieved_memory_global_limit", 0
                    ),
                    "selected_evidence_ids": rec.get("selected_evidence_ids", []),
                    "candidate_evidence_pool": rec.get("candidate_evidence_pool", []),
                    "evidence_bundle_id": rec.get("evidence_bundle_id"),
                    "evidence_bundle_metadata": rec.get(
                        "evidence_bundle_metadata", {}
                    ),
                    "raw_response": rec.get("raw_response", ""),
                    "parsed_response": rec.get("parsed_response", ""),
                    "generation_architecture": rec.get(
                        "generation_architecture", "one_shot"
                    ),
                    # Legacy diagnostic retained for artifact-schema
                    # stability. It is None for the free-choice current-fact
                    # architecture because no anchor is assigned.
                    "assigned_anchor_ids": (
                        [f"c{task['multihop_anchor_index'] + 1}"]
                        if task.get("multihop_anchor_index") is not None
                        else None
                    ),
                    "focus_span_ids": rec.get("focus_span_ids"),
                    "focus_adhered": rec.get("focus_adhered"),
                    "literal_plan_status": rec.get("literal_plan_status"),
                    "literal_plan_response": rec.get(
                        "literal_plan_response"
                    ),
                    "literal_plan": rec.get("literal_plan", {}),
                    "literal_composition_preflight": rec.get(
                        "literal_composition_preflight", {}
                    ),
                    "literal_formatter_status": rec.get(
                        "literal_formatter_status"
                    ),
                    "question": rec.get("q"),
                    "proposed_answer": rec.get("a"),
                    "source_spans": rec.get(
                        "source_spans",
                        [dict(span) for span in task.get("spans", [])],
                    ),
                    "evidence_span_ids": rec.get("evidence_span_ids", []),
                    "evidence_source": rec.get("evidence_source"),
                    "valid": bool(rec.get("valid")),
                    "reject_stage": rec.get("reject_stage"),
                    "selection_stage": rec.get("selection_stage"),
                    "verification_inconclusive": bool(
                        rec.get("verification_inconclusive", False)
                    ),
                    "verification_inconclusive_stage": rec.get(
                        "verification_inconclusive_stage"
                    ),
                    "review_required": bool(rec.get("review_required", False)),
                    "shadow_review_reasons": rec.get(
                        "shadow_review_reasons", []
                    ),
                    "eligible_for_role_training": bool(
                        rec.get("eligible_for_role_training", False)
                    ),
                    "gates": rec.get("gates", {}),
                    "precomputed_verifier_outputs": rec.get(
                        "precomputed_verifier_outputs", {}
                    ),
                    "relabeled": bool(rec.get("relabeled")),
                    "selected_for_solver": bool(branches),
                    "selection_count": len(branches),
                    "proposer_trainable": rec.get("proposer_trainable"),
                    "proposer_reward": rec.get("proposer_reward"),
                    "proposer_reward_reason": rec.get("proposer_reward_reason"),
                    "proposer_reward_components": rec.get(
                        "proposer_reward_components", {}
                    ),
                    "coverage_gap": bool(rec.get("coverage_gap", False)),
                    "downstream_branches": branches,
                }
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------- fit

    def fit(self):
        from verl.trainer.ppo.metric_utils import compute_timing_metrics
        from verl.utils.tracking import Tracking

        tracking_logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name + "_memsp",
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self.rollout_n = self.config.actor_rollout_ref.rollout.n

        # per-step curve log (one reward curve per player) + periodic plots
        import pandas as pd

        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        self._curves_path = os.path.join(run_dir, "curves.csv")
        self._plots_dir = os.path.join(run_dir, "plots")
        self._curve_rows: List[dict] = []
        if self.global_steps > 0 and os.path.exists(self._curves_path):
            prev = pd.read_csv(self._curves_path)
            self._curve_rows = prev[prev["step"] <= self.global_steps].to_dict("records")

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="MemSP Training")
        val_only = bool(self.config.trainer.get("val_only", False))
        # Fixed-memory checkpoint evaluation neither consumes nor trains from
        # the online prefix cache. Avoid an unrelated stochastic bootstrap
        # before the requested read-only validation.
        if self.prefix_refresh_enabled and not val_only:
            refresh_metrics = self._refresh_online_prefixes()
            refresh_metrics["training/global_step"] = self.global_steps
            tracking_logger.log(data=refresh_metrics, step=self.global_steps)
        # A resumed val-only job is an evaluation of that checkpoint, not a
        # continuation.  The old `global_steps == 0` guard skipped validation
        # after `_load_checkpoint()` restored a nonzero step, then the
        # `val_only` branch returned immediately: a successful no-op with no
        # metrics.  Always run the requested pre-train validation in val-only
        # mode, while preserving the original step-0-only behavior for normal
        # training runs.
        if (
            self.config.trainer.get("val_before_train", True)
            and (self.global_steps == 0 or val_only)
        ):
            initial_val = self._validate_memsp()
            initial_val["training/global_step"] = self.global_steps
            tracking_logger.log(data=initial_val, step=self.global_steps)
            print(f"[MemSP] pre-train/val-only validation: {initial_val}")
            # Preserve the actual pre-training baseline in the same artifact as
            # later checkpoints.  Previously it existed only in TensorBoard and
            # stdout, so curves.csv could not answer whether validation improved
            # relative to initialization.
            initial_row = {"step": self.global_steps}
            initial_row.update({k: v for k, v in initial_val.items() if k.startswith("val/")})
            self._curve_rows.append(initial_row)
            pd.DataFrame(self._curve_rows).to_csv(self._curves_path, index=False)
        if val_only:
            # Pretrained-model comparisons need the deterministic streaming
            # validation without any RL updates; the generic trainer honors
            # this flag but this fit loop previously ignored it and trained.
            print("[MemSP] trainer.val_only=True: stopping after initial validation")
            progress_bar.close()
            return
        self.global_steps += 1

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                timing_raw: Dict[str, float] = {}
                metrics: Dict[str, Any] = {}
                is_last_step = self.global_steps >= self.total_training_steps

                cache_age = self.global_steps - self._prefix_refresh_step
                if self.prefix_refresh_enabled and (
                    self._prefix_refresh_requested or cache_age >= self.prefix_refresh_max_age
                ):
                    metrics.update(self._refresh_online_prefixes())
                    cache_age = 0
                # Historical `prefix_cache_age` is the time since the latest
                # refresh ATTEMPT, not necessarily the age of an installed
                # cache whose challenger was rejected. Keep it for dashboard
                # compatibility and expose the honest name beside it.
                metrics["memsp/prefix_cache_age"] = float(max(0, cache_age))
                metrics["memsp/prefix_refresh_attempt_age"] = float(
                    max(0, cache_age)
                )
                last_promoted_steps = getattr(
                    self, "_online_prefix_last_promoted_step", {}
                )
                installed_ages = [
                    max(
                        0,
                        self.global_steps
                        - last_promoted_steps[sid],
                    )
                    for sid in self._online_prefixes
                    if sid in last_promoted_steps
                ]
                metrics["memsp/prefix_accepted_cache_policy_age_mean"] = (
                    float(np.mean(installed_ages)) if installed_ages else 0.0
                )
                metrics["memsp/prefix_accepted_cache_policy_age_max"] = (
                    float(max(installed_ages)) if installed_ages else 0.0
                )

                batch = DataProto.from_single_dict(batch_dict)
                batch = self._replace_with_online_prefixes(batch)

                # Every dialog is eligible for the LIVE proposer. Legacy
                # dataset-side questions must not gate a self-play step.
                # Worker dispatch splits batches across DP ranks; writer batch
                # size (n_dialogs * writer_n) must divide the actor world size.
                ws = self.actor_rollout_wg.world_size
                keep = selfplay_dialog_indices(
                    len(batch.batch), writer_n=self.writer_n, world_size=ws
                )
                if not keep:
                    print("[MemSP] no world-size-aligned dialogs in batch; skipping")
                    continue
                if len(keep) < len(batch.batch):
                    batch = batch.select_idxs(keep)

                with marked_timer("memsp_step", timing_raw):
                    # ---- M7 proposer phase (stage 3): policy proposes, gates verify ----
                    # runs BEFORE the writer phase (reads batch extra_info only, so the
                    # writer pop below is safe); questions never reach the writer prompt
                    prop_gen, prop_cands, prop_tasks = None, None, None
                    if self.live_proposer_enabled:
                        with marked_timer("qproposer_generation", timing_raw):
                            prop_gen, prop_tasks = (
                                self._propose_questions(batch, timing_raw)
                            )
                        if self.live_proposer_train_updates and not self.inference_only:
                            # Only worth capturing if the proposer actually gets
                            # updated this run (frozen-proposer diagnostics still
                            # generate live questions but never train on them).
                            prop_gen = self._capture_role_log_prob(
                                prop_gen, "qproposer", temperature=self.qprop_temperature,
                            )
                        with marked_timer("qproposer_gates", timing_raw):
                            prop_cands = self._gate_proposals(prop_gen, prop_tasks, timing_raw)

                    # ---- writer phase (proposer slot) ----
                    with marked_timer("writer_generation", timing_raw):
                        writer_batch = self._generate_writer_trajectories(batch, timing_raw)
                        if not self.inference_only:
                            writer_batch = self._capture_role_log_prob(
                                writer_batch, "writer", temperature=self.writer_temperature,
                            )
                    metrics["memsp/writer_temperature"] = self.writer_temperature

                    with marked_timer("memory_commit", timing_raw):
                        mem_records = self._commit_memories(writer_batch)

                    # Keep each exact live question at most once per dialog.
                    # Every writer alternative still receives the identical
                    # question set, but the solver batch is the global union of
                    # the resulting unique (memory, question) prompt groups. It
                    # does not need a fixed question count per memory: rollout.n
                    # completes each solver GRPO group independently.
                    questions_per_mem = []
                    writer_extras = writer_batch.non_tensor_batch["extra_info"]
                    n_dialogs = len(mem_records) // self.writer_n
                    live_per_dialog = []
                    for d in range(n_dialogs):
                        live = []
                        for kk in range(d * self.qprop_n, (d + 1) * self.qprop_n):
                            rec = prop_cands[kk]
                            if rec["valid"] and rec.get(
                                "eligible_for_role_training", True
                            ):
                                # distance comes off the candidate, not its
                                # dialog: sibling slots draw different qtypes,
                                # and within multi_hop it depends on which turns
                                # the candidate actually cited.
                                live.append({"q": rec["q"], "a": rec["a"], "qtype": rec["qtype"],
                                             "kind": "live", "distance": rec["distance"],
                                             "evidence_ids": rec.get("selected_evidence_ids", []),
                                             "source_spans": rec.get("source_spans", []),
                                             "_prop_k": kk})
                        # 2026-09-08: was self.live_questions_max. Every
                        # valid candidate this dialog/window produced now
                        # gets a solver slot -- no cap, so no candidate is
                        # ever denied a rollout because of a scarce-slot
                        # decision (dedup or otherwise). Measured before
                        # removing: valid candidates per (dialog, window)
                        # unit never exceeded 16 across 160 real units (mean
                        # 8.96, max 16) -- the entire valid-vs-selected gap
                        # (1434 vs 948 on writer8) came from the now-removed
                        # fuzzy dedup logic, not this cap, so removing it
                        # costs no extra solver compute in practice; it only
                        # protects the rare/future round that does exceed 16.
                        live_per_dialog.append(select_diverse_questions(
                            live, len(live),
                            qtype_order=list(self.stage4_quota),
                        ))
                    hidden_replay_per_dialog = select_hidden_writer_replay(
                        self.writer_hidden_replay_bank,
                        list(writer_extras),
                        writer_n=self.writer_n,
                        max_per_dialog=self.writer_hidden_replay_max_per_dialog,
                        seed=self.data_seed,
                    )
                    # Retention's quota share: sample from this run's own
                    # reservoir of previously-verified live questions
                    # (temporal-eligibility/diversity selection reused
                    # unchanged from select_hidden_writer_replay), then keep
                    # only the ones whose evidence is still structurally
                    # present in THIS window's pre-write memory -- a
                    # deterministic, no-model-call check
                    # (writer_grounding_hint's Stage-1 provenance scan,
                    # already used for c[i][j]). A question whose evidence
                    # already fell out of mk_entries tests a fact none of
                    # this step's writer candidates could possibly restore
                    # or preserve; grading them on it would be exactly the
                    # causal-credit problem this replaces. No fallback to
                    # live retention generation if nothing is eligible.
                    retention_target = max(0, round(
                        self.stage4_quota.get("retention", 0.0)
                        * self.questions_per_dialog
                    ))
                    reservoir_replay_per_dialog = select_hidden_writer_replay(
                        self._proposer_reservoir,
                        list(writer_extras),
                        writer_n=self.writer_n,
                        max_per_dialog=retention_target,
                        seed=self.data_seed,
                    )
                    reservoir_replay_per_dialog = [
                        [
                            # kind="reservoir_retention" marks this as a
                            # replay for reward/metric bookkeeping; qtype
                            # stays whatever the question actually was
                            # (single_hop/multi_hop/temporal) so the solver
                            # gets that qtype's real instructions instead of
                            # the generic RETENTION SOLVE PLAN -- overwriting
                            # qtype here was a real bug (2026-09-04): 100% of
                            # replayed multi-hop/temporal questions in v15
                            # were solved under the wrong instruction.
                            {**q, "kind": "reservoir_retention"}
                            for q in candidates
                            if not writer_grounding_hint(
                                json.loads(writer_extras[d * self.writer_n]["mk_entries"]),
                                q.get("evidence_ids") or q.get("selected_evidence_ids") or [],
                            )[1]
                        ]
                        for d, candidates in enumerate(reservoir_replay_per_dialog)
                    ]
                    with marked_timer("coverage_probes", timing_raw):
                        coverage_per_dialog = self._coverage_probes(list(writer_extras))
                    reward_questions_per_dialog = [
                        list(live) + list(hidden) + list(reservoir) + list(coverage)
                        for live, hidden, reservoir, coverage in zip(
                            live_per_dialog, hidden_replay_per_dialog,
                            reservoir_replay_per_dialog, coverage_per_dialog,
                        )
                    ]
                    # Variable question counts already align the post-write
                    # solver batch under the default 4 writers x 2 rollouts.
                    # Pad (never drop) the minimum randomly duplicated
                    # COMPLETE question units needed for distributed dispatch
                    # -- a duplicate forms its own independent GRPO group
                    # over the same (memory, question) pair, valid extra
                    # signal rather than lost real supply (2026-09-04, user
                    # objection to discarding gate-passed candidates for a
                    # pure batch-shape constraint).
                    # Preserve the pre-alignment selection for metrics.  The
                    # alignment helper may duplicate a complete question unit
                    # for distributed divisibility; those are realized solver
                    # instances, not additional unique questions selected by
                    # either replay system.
                    selected_questions_per_dialog = [
                        list(qs) for qs in reward_questions_per_dialog
                    ]
                    reward_questions_per_dialog, alignment_padded = align_question_groups(
                        reward_questions_per_dialog,
                        writer_n=self.writer_n,
                        rollout_n=self.rollout_n,
                        world_size=ws,
                        seed=stable_int_seed(
                            self.run_namespace,
                            self.global_steps,
                            "solver_question_alignment",
                            base_seed=self.data_seed,
                        ),
                    )
                    # Select once per dialog—not once per writer alternative.
                    # All GRPO alternatives receive the identical live probe
                    # set (apples-to-apples writer credit).
                    q_sources = grouped_stage4_question_sources(
                        list(writer_extras), reward_questions_per_dialog,
                        writer_n=self.writer_n,
                    )
                    for qs in q_sources:
                        if not qs:
                            # This dialog's live proposer produced nothing --
                            # no cross-dialog/pool substitute anymore (see
                            # grouped_stage4_question_sources). Leave it empty;
                            # _compute_memsp_rewards treats an empty question
                            # list as a neutral, zero-advantage writer row.
                            questions_per_mem.append([])
                            continue
                        questions_per_mem.append(list(qs))

                    # Log selection and realized instances separately.  Live
                    # question selection is uncapped (2026-09-08), so there is
                    # no live "requested vs ceiling" ratio; replay does have
                    # configured targets and may also acquire alignment-only
                    # duplicate instances.
                    all_q = [q for qs in questions_per_mem for q in qs]
                    n_total = max(1, len(all_q))
                    unique_counts = [
                        len(qs) for qs in selected_questions_per_dialog
                    ]
                    realized_counts = [
                        len(qs) for qs in reward_questions_per_dialog
                    ]
                    hidden_selected = sum(
                        len(qs) for qs in hidden_replay_per_dialog
                    )
                    hidden_realized = sum(
                        str(q.get("kind", "")).startswith("hidden_replay_")
                        for qs in reward_questions_per_dialog for q in qs
                    )
                    reservoir_selected = sum(
                        len(qs) for qs in reservoir_replay_per_dialog
                    )
                    reservoir_realized = sum(
                        q.get("kind") == "reservoir_retention"
                        for qs in reward_questions_per_dialog for q in qs
                    )
                    question_mix_metrics = {
                        "memsp/questions_realized_live_frac": sum(
                            1 for q in all_q if q.get("kind") == "live"
                        ) / n_total,
                        "memsp/questions_unique_total": float(sum(unique_counts)),
                        "memsp/questions_unique_per_dialog_mean": float(
                            np.mean(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_unique_per_dialog_min": float(
                            min(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_unique_per_dialog_max": float(
                            max(unique_counts)
                        ) if unique_counts else 0.0,
                        "memsp/questions_realized_total": float(
                            sum(realized_counts)
                        ),
                        "memsp/questions_padded_for_alignment": float(
                            alignment_padded
                        ),
                        "memsp/writer_hidden_replay_requested": float(
                            self.writer_hidden_replay_max_per_dialog
                            * len(hidden_replay_per_dialog)
                        ),
                        "memsp/writer_hidden_replay_selected": float(
                            hidden_selected
                        ),
                        "memsp/writer_hidden_replay_realized": float(
                            hidden_realized
                        ),
                        "memsp/writer_hidden_replay_alignment_duplicates": float(
                            hidden_realized - hidden_selected
                        ),
                        "memsp/retention_reservoir_size": float(
                            sum(len(qs) for qs in self._proposer_reservoir.values())
                        ),
                        "memsp/retention_reservoir_target": float(
                            retention_target * len(reservoir_replay_per_dialog)
                        ),
                        "memsp/retention_reservoir_selected": float(
                            reservoir_selected
                        ),
                        "memsp/retention_reservoir_realized": float(
                            reservoir_realized
                        ),
                        "memsp/retention_reservoir_alignment_duplicates": float(
                            reservoir_realized - reservoir_selected
                        ),
                        "memsp/retention_reservoir_realized_frac": (
                            reservoir_selected
                            / max(1, retention_target * len(reservoir_replay_per_dialog))
                        ),
                        "memsp/coverage_probes_requested": float(
                            getattr(self, "_coverage_probe_counts", {}).get("requested", 0)
                        ),
                        "memsp/coverage_probes_valid": float(
                            getattr(self, "_coverage_probe_counts", {}).get("valid", 0)
                        ),
                        "memsp/coverage_probes_none": float(
                            getattr(self, "_coverage_probe_counts", {}).get("none", 0)
                        ),
                        "memsp/coverage_probes_unparsed": float(
                            getattr(self, "_coverage_probe_counts", {}).get("unparsed", 0)
                        ),
                        "memsp/dialogs_skipped_no_live_frac": sum(
                            1 for qs in reward_questions_per_dialog if not qs
                        ) / max(1, len(reward_questions_per_dialog)),
                    }
                    selected_once = [
                        q for qs in selected_questions_per_dialog for q in qs
                    ]
                    for qtype in self.stage4_quota:
                        question_mix_metrics[
                            f"memsp/questions_selected_frac_{qtype}"
                        ] = sum(
                            q.get("qtype") == qtype for q in selected_once
                        ) / max(1, len(selected_once))
                    evidence_keys = [
                        tuple(sorted(map(str, q.get("evidence_ids") or [])))
                        for q in selected_once if q.get("evidence_ids")
                    ]
                    question_mix_metrics[
                        "memsp/questions_selected_unique_evidence_frac"
                    ] = len(set(evidence_keys)) / max(1, len(evidence_keys))

                    with marked_timer("judge_hook", timing_raw):
                        c = self._solver_sufficiency_check(
                            mem_records, questions_per_mem, timing_raw
                        )

                    # ---- solver phase ----
                    with marked_timer("solver_assembly", timing_raw):
                        solver_batch, _rows = self._assemble_solver_branches(
                            mem_records,
                            questions_per_mem,
                            c,
                            shuffle_seed=stable_int_seed(
                                self.run_namespace,
                                self.global_steps,
                                "post_write_solver_groups",
                                base_seed=self.data_seed,
                            ),
                        )
                        question_mix_metrics["memsp/solver_prompt_groups_generated"] = float(
                            len(_rows)
                        )
                    if solver_batch is None:
                        print("[MemSP] empty solver batch; skipping step")
                        continue

                    with marked_timer("solver_generation", timing_raw):
                        solver_gen = self._generate_solver_trajectories(solver_batch, timing_raw)
                        if not self.inference_only:
                            # No explicit temperature override is passed to
                            # _generate_solver_trajectories above, so it
                            # resolves to this same default -- kept in sync
                            # manually since the two calls don't share a
                            # single source of truth for it.
                            solver_gen = self._capture_role_log_prob(
                                solver_gen, "solver",
                                temperature=float(
                                    self.sp_config.get("solver", {}).get(
                                        "temperature", 0.7
                                    )
                                ),
                            )

                    # ---- rewards ----
                    with marked_timer("reward_calculation", timing_raw):
                        writer_rewards, solver_rewards, memsp_metrics, acc = self._compute_memsp_rewards(
                            writer_batch, solver_gen, mem_records, c, questions_per_mem,
                        )
                        memsp_metrics.update(question_mix_metrics)
                        # Harvest into the retention reservoir: only freshly-
                        # generated ("live") questions this step's memory
                        # both grounds (c[i][j]==1) and the solver actually
                        # answers correctly -- "previously verified
                        # questions that worked," matching the sample-time
                        # filter's bar. Never re-harvest already-recycled
                        # hidden_replay_*/reservoir_retention content.
                        # Proposer-generated only (explicit user directive):
                        # this is the sole write path into the reservoir,
                        # and it only ever sees this step's own live output.
                        harvested_this_step = 0
                        reservoir_live_observations = 0
                        reservoir_grounded_observations = 0
                        reservoir_verified_observations = 0
                        reservoir_support_bumps = 0
                        reservoir_live_identities = set()
                        reservoir_grounded_identities = set()
                        reservoir_verified_identities = set()
                        for wi, kinds in enumerate(questions_per_mem):
                            stream_id = str(writer_extras[wi].get("stream_id", ""))
                            if not stream_id:
                                continue
                            for qj, q in enumerate(kinds):
                                if q.get("kind") != "live":
                                    continue
                                key = (
                                    q.get("q", ""),
                                    q.get("a", ""),
                                    tuple(q.get("evidence_ids") or []),
                                )
                                identity = (stream_id, *key)
                                reservoir_live_observations += 1
                                reservoir_live_identities.add(identity)
                                if c[wi][qj] != 1:
                                    continue
                                reservoir_grounded_observations += 1
                                reservoir_grounded_identities.add(identity)
                                verified_solver_f1 = float(np.mean(
                                    acc.get((wi, qj), [0.0])
                                ))
                                if verified_solver_f1 < (
                                    self.qprop_verification_f1_threshold
                                ):
                                    continue
                                reservoir_verified_observations += 1
                                reservoir_verified_identities.add(identity)
                                # Dedup by (question, answer, evidence) identity
                                # rather than appending once per supporting
                                # writer candidate -- up to writer_n duplicates
                                # of the same fact were previously piling into
                                # the reservoir every step it kept passing
                                # (2026-09-04, confirmed up to 160x for one
                                # pair over a 12-step run), which both skewed
                                # sampling and, worse, duplicate-weighted the
                                # QA promotion gate's pass-rate average toward
                                # over-represented facts. bump support_count
                                # on the existing entry instead.
                                existing = next(
                                    (
                                        e for e in self._proposer_reservoir[stream_id]
                                        if (e["q"], e["a"], tuple(e["evidence_ids"])) == key
                                    ),
                                    None,
                                )
                                if existing is not None:
                                    existing["support_count"] = existing.get(
                                        "support_count", 1
                                    ) + 1
                                    existing["verified_solver_f1"] = max(
                                        float(existing.get("verified_solver_f1", 0.0)),
                                        verified_solver_f1,
                                    )
                                    reservoir_support_bumps += 1
                                    continue
                                self._proposer_reservoir[stream_id].append({
                                    "q": q.get("q", ""),
                                    "a": q.get("a", ""),
                                    "qtype": q.get("qtype", "unknown"),
                                    "evidence_ids": list(q.get("evidence_ids") or []),
                                    "origin": "self_play_generated",
                                    "replay_eligible": True,
                                    "verification_stage": (
                                        "post_write_memory_solver_success"
                                    ),
                                    "verified_solver_f1": verified_solver_f1,
                                    "support_count": 1,
                                })
                                harvested_this_step += 1
                        memsp_metrics["memsp/retention_reservoir_harvested_this_step"] = float(
                            harvested_this_step
                        )
                        # `harvested_this_step` historically counted only new
                        # unique inserts.  Once the reservoir is warm it can be
                        # zero even while many existing questions are grounded
                        # and solved again.  Keep it for compatibility, but log
                        # the full funnel and distinguish repeated writer-memory
                        # observations from unique proposer-question identities.
                        memsp_metrics.update({
                            "memsp/retention_reservoir_live_observations": float(
                                reservoir_live_observations
                            ),
                            "memsp/retention_reservoir_grounded_observations": float(
                                reservoir_grounded_observations
                            ),
                            "memsp/retention_reservoir_verified_observations": float(
                                reservoir_verified_observations
                            ),
                            "memsp/retention_reservoir_live_unique": float(
                                len(reservoir_live_identities)
                            ),
                            "memsp/retention_reservoir_grounded_unique": float(
                                len(reservoir_grounded_identities)
                            ),
                            "memsp/retention_reservoir_verified_unique": float(
                                len(reservoir_verified_identities)
                            ),
                            "memsp/retention_reservoir_verified_unique_frac": (
                                len(reservoir_verified_identities)
                                / max(1, len(reservoir_live_identities))
                            ),
                            "memsp/retention_reservoir_support_bumps": float(
                                reservoir_support_bumps
                            ),
                            "memsp/retention_reservoir_new_unique": float(
                                harvested_this_step
                            ),
                        })
                        if self.live_proposer_enabled:
                            # Compute proposer diagnostics in frozen-update controls too.
                            # The optimizer gate below, not missing reward metadata, is
                            # what must make a proposer control genuinely frozen.
                            prop_rewards, qprop_metrics = self._compute_qproposer_rewards(
                                prop_gen, prop_cands, questions_per_mem, c, acc,
                                mem_records=mem_records, writer_extras=writer_extras,
                            )
                            prop_gen.batch["token_level_scores"] = prop_rewards
                            memsp_metrics.update(qprop_metrics)
                            memsp_metrics["qprop/live_slot_frac"] = float(np.mean([
                                "_prop_k" in q for qs in questions_per_mem for q in qs
                            ]))
                    writer_batch.batch["token_level_scores"] = writer_rewards
                    solver_gen.batch["token_level_scores"] = solver_rewards
                    metrics.update(memsp_metrics)

                    with marked_timer("artifact_dump", timing_raw):
                        self._dump_memsp_step(
                            writer_batch, solver_gen, mem_records, questions_per_mem, c
                        )
                        if (
                            self.live_proposer_enabled
                            and prop_gen is not None
                        ):
                            self._dump_proposer_step(
                                prop_gen, prop_cands, prop_tasks, solver_gen
                            )

                    # ---- updates: solver branch selection ----
                    # The judge filter's stated job is to keep unanswerable
                    # questions out of the solver update. GRPO already does that
                    # on its own: an unanswerable question scores ~0 across its
                    # whole group, so the centered advantage is 0 and it
                    # contributes no gradient. Measured over qprop32's 9,712
                    # solver groups, 55.4% of the groups this filter discards
                    # were all-zero (self-neutralising anyway) -- but 1,201 of
                    # them had genuine within-group reward variance, i.e. +55%
                    # more gradient-carrying data than the 2,196 groups it kept.
                    # It also skews what survives: retention passes at 0.801 and
                    # grows 25.2% -> 34.4% of the trained mix while temporal
                    # passes at 0.490 and shrinks 28.8% -> 24.1%, i.e. it
                    # amplifies the one qtype validation never asks and
                    # suppresses one worth 22.7% of it. Kept branches average
                    # 0.557 solver reward against 0.163 for discarded ones, so
                    # it is also an easy-curriculum bias, and 6.7% of discarded
                    # branches were answered at F1>=0.8 from the very memory the
                    # judge called insufficient. Per-step trained rows swing 28.5x
                    # (12 to 342) purely on frozen-judge behaviour.
                    extra = solver_gen.non_tensor_batch["extra_info"]
                    passing = self._select_solver_update_rows(extra, acc)
                    metrics["memsp/solver_rows_admitted_frac"] = (
                        len(passing) / max(1, len(solver_gen.batch))
                    )
                    # trim to a multiple of world size for DP dispatch; a trimmed
                    # GRPO group degrades to zero advantage, which is harmless
                    while passing and len(passing) % ws != 0:
                        passing.pop()

                    with marked_timer("model_updates", timing_raw):
                        def record_role_update(
                            role: str, generated: int, trained: int,
                            update_batch=None, update_metrics=None,
                        ):
                            metrics[f"memsp/{role}_branches_generated"] = generated
                            metrics[f"memsp/{role}_branches_trained"] = trained
                            metrics[f"memsp/{role}_branch_survival_rate"] = (
                                trained / max(1, generated)
                            )
                            metrics[f"memsp/{role}_response_tokens_trained"] = (
                                int(update_batch.batch["response_mask"].sum().item())
                                if update_batch is not None else 0
                            )
                            if update_metrics:
                                for suffix, canonical in (
                                    ("actor/optimizer_step_attempts", "optimizer_step_attempts"),
                                    ("actor/optimizer_steps_applied", "optimizer_steps_applied"),
                                    ("actor/grad_norm", "grad_norm"),
                                    ("actor/ppo_kl", "ppo_kl"),
                                    ("nonzero_advantage_frac", "nonzero_advantage_frac"),
                                ):
                                    matched = [
                                        value for key, value in update_metrics.items()
                                        if key.endswith(suffix)
                                    ]
                                    if matched:
                                        metrics[f"memsp/{role}_{canonical}"] = float(matched[-1])
                                for key, value in update_metrics.items():
                                    marker = "actor/gradient_cosine_with_"
                                    if marker in key:
                                        previous_role = key.rsplit(marker, 1)[1]
                                        metrics[
                                            f"memsp/gradient_cosine_{role}_vs_{previous_role}"
                                        ] = float(value)

                        # Compute retention for every role before applying any
                        # update. In inference-only mode these indices are the
                        # counterfactual production batches: report them, but
                        # do not copy the tensors or enter any policy/ref/
                        # optimizer path.
                        writer_trainable = writer_update_indices(
                            questions_per_mem, writer_n=self.writer_n, world_size=ws
                        )
                        metrics["memsp/writer_branches_skipped_no_questions"] = (
                            len(writer_batch.batch) - len(writer_trainable)
                        )

                        trainable_prop = []
                        if self.live_proposer_train_updates:
                            trainable_prop = qproposer_update_indices(
                                prop_cands,
                                qprop_n=self.qprop_n,
                                world_size=ws,
                                adv_estimator=self.qprop_adv_estimator,
                            )
                            # Group proposer rows by (dialog, qtype) so
                            # group-baseline estimators get real, like-for-
                            # like groups (see proposer_group_uids).
                            if len(prop_gen.batch):
                                prop_gen.non_tensor_batch["uid"] = proposer_group_uids(
                                    prop_cands, self.qprop_n,
                                    f"{self.run_namespace}::s{self.global_steps}",
                                )
                        metrics["memsp/inference_only"] = float(self.inference_only)
                        if self.inference_only:
                            counterfactual = {
                                "writer": (len(writer_batch.batch), len(writer_trainable)),
                                "solver": (len(solver_gen.batch), len(passing)),
                                "qproposer": (len(prop_gen.batch), len(trainable_prop)),
                            }
                            for role, (generated, would_train) in counterfactual.items():
                                metrics[f"memsp/{role}_branches_would_train"] = would_train
                                metrics[f"memsp/{role}_would_survive_rate"] = (
                                    would_train / max(1, generated)
                                )
                                record_role_update(role, generated, 0)
                            metrics["qprop/branches_would_train"] = len(trainable_prop)
                            metrics["qprop/branches_trained"] = 0
                        else:
                            # Build every role's retained batch before applying
                            # any update. This makes update order a declared/
                            # testable axis rather than control flow hidden in
                            # three calls.
                            writer_update = (
                                writer_batch.select_idxs(writer_trainable)
                                if writer_trainable else None
                            )
                            solver_update = (
                                solver_gen.select_idxs(passing) if passing else None
                            )
                            qprop_batch = (
                                prop_gen.select_idxs(trainable_prop)
                                if trainable_prop else None
                            )
                            metrics["qprop/branches_trained"] = len(trainable_prop)
                            role_batches = {
                                "writer": writer_update,
                                "solver": solver_update,
                                "qproposer": qprop_batch,
                            }
                            update_order = role_update_order_for_step(
                                self.role_update_order,
                                self.global_steps,
                                self.rotate_role_update_order,
                            )
                            scheduler_role = last_active_role(update_order, role_batches)
                            update_results = {}
                            for position, role in enumerate(update_order):
                                metrics[f"memsp/role_update_position_{role}"] = float(position)
                                update_batch = role_batches[role]
                                if update_batch is None:
                                    continue
                                # All shared-policy roles in this outer iteration
                                # train at the same LR. The worker advances the
                                # scheduler only after the final non-empty role.
                                update_batch.meta_info["advance_lr_scheduler"] = (
                                    role == scheduler_role
                                )
                                role_metrics = self._update_on_trajectories(
                                    update_batch, role, timing_raw
                                )
                                update_results[role] = role_metrics
                                metrics.update({
                                    f"{role}/{key}": value
                                    for key, value in role_metrics.items()
                                })

                            record_role_update(
                                "writer", len(writer_batch.batch), len(writer_trainable),
                                writer_update, update_results.get("writer"),
                            )
                            record_role_update(
                                "solver", len(solver_gen.batch), len(passing),
                                solver_update, update_results.get("solver"),
                            )
                            if self.live_proposer_enabled:
                                record_role_update(
                                    "qproposer", len(prop_gen.batch), len(trainable_prop),
                                    qprop_batch, update_results.get("qproposer"),
                                )

                    role_kls = [
                        abs(float(value)) for key, value in metrics.items()
                        if key.endswith("ppo_kl") and np.isscalar(value)
                    ]
                    max_role_kl = max(role_kls, default=0.0)
                    metrics["memsp/max_role_policy_kl"] = max_role_kl
                    if max_role_kl >= self.prefix_refresh_kl_threshold:
                        self._prefix_refresh_requested = True
                    metrics["memsp/prefix_refresh_requested"] = float(
                        self._prefix_refresh_requested
                    )

                    # cleanup episode stores
                    for r in mem_records:
                        try:
                            self._mem("reset", {"episode_id": r["episode_id"]})
                        except Exception:
                            pass

                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("memsp_validation", timing_raw):
                        metrics.update(self._validate_memsp())
                if is_last_step and getattr(self, "_final_test_files", None):
                    with marked_timer("memsp_final_test", timing_raw):
                        metrics.update(self._final_test_memsp())
                metrics.update(compute_timing_metrics(batch=solver_gen, timing_raw=timing_raw))
                metrics.update(self._prompt_length_metrics_for_step(self.global_steps))
                tracking_logger.log(data=metrics, step=self.global_steps)

                # append per-player curves (including held-out val/* metrics,
                # logged only on test_freq steps -- NaN elsewhere, which is the
                # correct representation of "not measured this step") and
                # refresh plots every step so the anchor plot (train vs
                # held-out) is never more than one step stale.
                row = {"step": self.global_steps}
                row.update({k: v for k, v in metrics.items() if k.startswith(("memsp/", "qprop/", "val/", "test/"))})
                self._curve_rows.append(row)
                pd.DataFrame(self._curve_rows).to_csv(self._curves_path, index=False)
                try:
                    from quarl.memsp.plot_curves import plot_curves
                    written_plots = plot_curves(self._curves_path, self._plots_dir)
                    for f in written_plots:
                        print(f"[MemSP] plot -> {f}")
                except Exception as e:
                    written_plots = []
                    logger.warning(f"curve plotting failed (training unaffected): {e}")

                # Mirror the same panels as native, interactive wandb charts
                # (not just the raw flat metric list) plus push the PNGs as
                # media, so wandb shows the same curated grouped view already
                # trusted from plot_curves.py. Best-effort: never break
                # training over a dashboard-cosmetics failure.
                if "wandb" in tracking_logger.logger:
                    try:
                        from quarl.memsp.plot_curves import log_wandb_panels
                        log_wandb_panels(
                            pd.DataFrame(self._curve_rows),
                            tracking_logger.logger["wandb"],
                            plot_paths=written_plots,
                        )
                    except Exception as e:
                        logger.warning(f"wandb panel logging failed (training unaffected): {e}")

                if not self.inference_only and self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    progress_bar.close()
                    print(
                        "[MemSP] inference-only audit complete"
                        if self.inference_only else "[MemSP] training complete"
                    )
                    return

    def _official_locomo_questions(self, stream_ids, stream_sessions):
        """Official LoCoMo category 1-4 questions for the given streams."""
        locomo_path = os.path.join(
            os.environ.get("REPO_DIR", "."), "data/raw/locomo10.json"
        )
        category_names = {
            1: "multi_hop",
            2: "temporal",
            3: "open_domain",
            4: "single_hop",
            5: "adversarial",
        }
        out = {}
        if os.path.exists(locomo_path):
            with open(locomo_path, encoding="utf-8") as handle:
                samples = apply_locomo_qa_repairs(json.load(handle))
            for sample in samples:
                sid = f"locomo_{sample['sample_id']}"
                if sid not in stream_ids:
                    continue
                questions = []
                n_sessions = len(stream_sessions.get(sid, []))
                for qa in sample.get("qa", []):
                    category = qa.get("category")
                    answer = qa.get("answer")
                    # Evaluate all answer-bearing categories except adversarial.
                    # Open-domain is both reported separately and included in
                    # the primary category-1/2/3/4 overall F1.
                    if category not in (1, 2, 3, 4) or answer is None:
                        continue
                    evidence_ids = [
                        canonical_locomo_evidence_id(evidence_id)
                        for evidence_id in qa.get("evidence", [])
                    ]
                    evidence_sessions = [
                        evidence_session_number(evidence_id)
                        for evidence_id in evidence_ids
                    ]
                    invalid_evidence_sessions = sorted({
                        index for index in evidence_sessions
                        if not 1 <= index <= n_sessions
                    })
                    if invalid_evidence_sessions:
                        raise RuntimeError(
                            f"official validation question for {sid} references "
                            f"sessions outside its complete {n_sessions}-session "
                            f"timeline: {invalid_evidence_sessions}"
                        )
                    # Overfit-ladder cutoff: a question whose evidence lies
                    # beyond the intended session cutoff is out of scope
                    # for this run, not invalid data -- skip it rather
                    # than ask something unanswerable from the memory
                    # this run is actually seeded with.
                    if (
                        self.validation_session_cutoff is not None
                        and evidence_sessions
                        and max(evidence_sessions) > self.validation_session_cutoff
                    ):
                        continue
                    distance = (
                        n_sessions - min(evidence_sessions)
                        if evidence_sessions else 0
                    )
                    questions.append({
                        "q": str(qa["question"]),
                        "a": str(answer),
                        "qtype": category_names[category],
                        "kind": "final",
                        "distance": max(0, distance),
                        # Preserve exact official provenance for the
                        # evidence ladder and stage-conditioned metrics.
                        # Open-domain questions may legitimately be empty.
                        "evidence_ids": evidence_ids,
                    })
                out[sid] = questions
        return out


    def _final_test_memsp(self) -> Dict[str, float]:
        """Run _validate_memsp once on the held-out test streams (final model).

        Reads the test windows, sessions and official questions only now,
        swaps them in, writes results to <run>/test/, and returns the metrics
        renamed val/* -> test/*.
        """
        import pandas as pd

        test_ids: List[str] = []
        for data_path in dict.fromkeys(map(str, self._final_test_files)):
            infos = pd.read_parquet(data_path, columns=["extra_info"])["extra_info"]
            for info in infos:
                sid = str(info["stream_id"])
                if sid not in test_ids:
                    test_ids.append(sid)
        overlap = set(test_ids) & self._train_val_stream_ids
        if overlap:
            raise RuntimeError(
                f"final_test_files streams overlap training/validation: {sorted(overlap)}"
            )
        test_sessions: Dict[str, List[dict]] = {}
        sdf = pd.read_parquet(self._sessions_path)
        for r in sdf.sort_values("session_idx").itertuples():
            if str(r.stream_id) in test_ids:
                test_sessions.setdefault(str(r.stream_id), []).extend(json.loads(r.sessions))
        missing = set(test_ids) - set(test_sessions)
        if missing:
            raise RuntimeError(f"test streams missing from {self._sessions_path}: {sorted(missing)}")
        self._test_stream_ids = test_ids
        self._test_stream_sessions = test_sessions
        self._streaming_test_questions = self._official_locomo_questions(test_ids, test_sessions)
        missing_q = set(test_ids) - set(self._streaming_test_questions)
        if missing_q:
            raise RuntimeError(f"missing official test questions for {sorted(missing_q)}")
        saved = (
            self._validation_stream_ids,
            self._streaming_validation_questions,
            self.stream_sessions,
        )
        self._validation_stream_ids = list(self._test_stream_ids)
        self._streaming_validation_questions = self._streaming_test_questions
        self.stream_sessions = {**self.stream_sessions, **self._test_stream_sessions}
        self._eval_split_dir = "test"
        try:
            result = self._validate_memsp()
        finally:
            (
                self._validation_stream_ids,
                self._streaming_validation_questions,
                self.stream_sessions,
            ) = saved
            self._eval_split_dir = "val"
        return {
            ("test/" + k[len("val/"):] if k.startswith("val/") else "test/" + k): v
            for k, v in result.items()
        }

    def _validate_memsp(self) -> Dict[str, float]:
        """Chronological final-memory validation with no parameter updates.

        Rebuild each held-out conversation from an empty bank with the current
        writer, retain one cumulative memory through all sessions, then answer
        every official grounded LoCoMo question from the final committed bank.
        No sufficiency-judge gate is used: final F1 must measure the complete
        writer→retriever→solver system rather than judge recall.
        """
        # Validation must reflect the exact current checkpoint, not a prefix
        # cache that may be up to max_age_steps old, so it always rebuilds its
        # own view. This uses `_build_validation_prefixes`, NOT
        # `_refresh_online_prefixes` -- the latter overwrites the shared
        # `self._online_prefixes` cache that subsequent TRAINING batches read
        # from, which made validation silently perturb training state
        # whenever it happened to run at a step the training schedule hadn't
        # already refreshed at (see `_build_validation_prefixes` docstring).
        fixed_memory_mode = bool(self.validation_fixed_memory_path)
        validation_writer_records: List[dict] = []
        validation_writer_totals: Dict[str, float] = {}
        validation_writer_stats: Dict[str, dict] = {}
        if fixed_memory_mode:
            fixed_path = os.path.abspath(str(self.validation_fixed_memory_path))
            with open(fixed_path, encoding="utf-8") as handle:
                fixed_payload = json.load(handle)
            val_snapshots = fixed_validation_snapshots(
                fixed_payload,
                self.stream_sessions,
                self._validation_stream_ids,
                session_cutoff=self.validation_session_cutoff,
            )
        else:
            (
                val_snapshots,
                validation_writer_totals,
                validation_writer_records,
                validation_writer_stats,
            ) = self._build_validation_prefixes()

        # Persist the completed chronological writer rebuild before starting
        # solver generation.  Writer construction is the expensive serial
        # phase of validation; previously these diagnostics were written only
        # after every solver batch completed, so a scheduler time limit or a
        # solver-side failure erased an otherwise complete writer audit.  The
        # records and summary are immutable from this point onward, therefore
        # writing them here preserves exactly the same final artifacts while
        # also making partial validation runs diagnostically useful.
        run_dir = os.path.dirname(self.config.trainer.default_local_dir)
        val_dir = os.path.join(run_dir, getattr(self, "_eval_split_dir", "val"))
        os.makedirs(val_dir, exist_ok=True)
        with open(
            os.path.join(val_dir, f"step_{self.global_steps:04d}_writer.jsonl"),
            "w", encoding="utf-8",
        ) as f:
            for record in validation_writer_records:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        with open(
            os.path.join(
                val_dir,
                f"step_{self.global_steps:04d}_writer_summary.json",
            ),
            "w", encoding="utf-8",
        ) as f:
            json.dump({
                "fixed_memory_mode": fixed_memory_mode,
                "validation_evidence_mode": self.validation_evidence_mode,
                "records": len(validation_writer_records),
                "totals": dict(validation_writer_totals),
                "per_stream_stats": validation_writer_stats,
            }, f, ensure_ascii=False, indent=1, default=str)

        from quarl.memsp.question_factory import render_search_result_json
        from quarl.memsp.stage2_prompts import entry_to_add_seed_op, solver_view

        old_namespace = self.run_namespace
        old_memory_namespace = getattr(self, "memory_namespace", self.run_namespace)
        self.run_namespace = f"{old_namespace}.streaming_val"
        self.memory_namespace = f"{old_memory_namespace}.streaming_val"
        conversation_scores: Dict[str, List[float]] = {}
        conversation_all_non_adversarial_scores: Dict[str, List[float]] = {}
        type_scores: Dict[str, List[float]] = {}
        distance_scores: Dict[str, List[float]] = {}
        contract_valid: List[float] = []
        search_contract_valid_list: List[float] = []
        search_counts: List[float] = []
        no_search_results: List[float] = []
        final_budget_fracs: List[float] = []
        final_entries: List[float] = []
        final_tokens: List[float] = []
        writer_retained_span_counts: Dict[str, Tuple[int, int]] = {}
        writer_history_retained_span_counts: Dict[str, int] = {}
        writer_history_cited_spans: Dict[str, set] = {}
        # 2026-09-29 loss decomposition (see best_span_token_f1): per-bank
        # answer texts and cited span ids, built once per conversation.
        bank_texts_by_sid: Dict[str, List[str]] = {}
        cited_spans_by_sid: Dict[str, set] = {}
        writer_entry_novel_token_rate_by_conv: Dict[str, float] = {}
        episode_ids: List[str] = []
        timing: Dict[str, float] = {}
        # Post-hoc error analysis needs the raw validation evidence, not just
        # aggregates: every prediction with its retrieval transcript, and the
        # exact final memory each conversation was answered from.
        val_records: List[dict] = []
        val_memories: Dict[str, dict] = {}

        try:
            # Phase 1: seed every conversation's final rebuilt memory --
            # cheap memory-server writes, not generation -- and collect all
            # conversations' full question lists before any solver
            # generation happens.
            conv_records: Dict[str, dict] = {}
            conv_questions: Dict[str, list] = {}
            for conv_idx, sid in enumerate(self._validation_stream_ids):
                snapshots = val_snapshots.get(sid, {})
                if not snapshots:
                    raise RuntimeError(f"streaming validation has no rebuilt memory for {sid}")
                if self.validation_session_cutoff is not None:
                    # `validation_session_cutoff` is 1-indexed (matching
                    # official-question `evidence_sessions`), but snapshot
                    # keys are 0-indexed session positions (`t` in
                    # `_run_one_prefix_refresh_candidate`'s `for t in
                    # range(max_sessions)`) -- cutoff=1 (session 1 only)
                    # must select snapshot key t=0, not t=1.
                    eligible = [
                        k for k in snapshots
                        if k <= self.validation_session_cutoff - 1
                    ]
                    if not eligible:
                        raise RuntimeError(
                            f"no rebuilt memory snapshot for {sid} at or below "
                            f"validation_session_cutoff={self.validation_session_cutoff} "
                            f"(available: {sorted(snapshots)})"
                        )
                    last_session = max(eligible)
                else:
                    last_session = max(snapshots)
                entries = [dict(entry) for entry in snapshots[last_session]]
                # Measure the actual final WRITER state before diagnostic
                # evidence modes replace `entries` with gold/raw banks. The
                # denominator must match the snapshot horizon: a cutoff at
                # session k must not count future turns the writer never saw.
                writer_sessions = self.stream_sessions[sid][: last_session + 1]
                writer_retained_span_counts[sid] = (
                    prefix_retained_source_span_counts(entries, writer_sessions)
                )
                writer_history_cited_spans[sid] = prefix_history_cited_source_spans(
                    entries, writer_sessions,
                )
                writer_history_retained_span_counts[sid] = len(
                    writer_history_cited_spans[sid]
                )
                writer_entry_novel_token_rate_by_conv[sid] = entry_novel_token_rate(
                    entries, writer_sessions
                )
                questions = self._streaming_validation_questions[sid]
                if self.validation_evidence_mode in {
                    "gold_direct", "gold_session_direct", "writer_oracle",
                }:
                    # Exact-evidence rungs are undefined for the small number
                    # of official open-domain questions with no evidence
                    # annotation. Do not turn "not applicable" into a model
                    # failure; full_raw_search remains their usable ceiling.
                    questions = [
                        question for question in questions
                        if question.get("evidence_ids")
                    ]
                if self.validation_evidence_mode in {
                    "gold_memory_search", "full_raw_search",
                }:
                    evidence_union = None
                    if self.validation_evidence_mode == "gold_memory_search":
                        evidence_union = {
                            str(evidence_id)
                            for question in questions
                            for evidence_id in question.get("evidence_ids") or []
                        }
                    entries = validation_raw_memory_entries(
                        self.stream_sessions[sid], evidence_union
                    )
                eid = f"{self.memory_namespace}::{sid}::s{self.global_steps}"
                episode_ids.append(eid)
                self._mem("reset", {"episode_id": eid})
                budget = self._prefix_budget(len(self.stream_sessions[sid]), sid)
                if self.validation_evidence_mode in {
                    "gold_memory_search", "full_raw_search",
                }:
                    # These two diagnostic banks intentionally exceed the
                    # learned writer's deployment budget. Their purpose is to
                    # isolate retrieval/solver capacity when information is
                    # known to be present, not to imitate a deployable writer.
                    budget = max(budget, 10_000_000)
                seed_entries = [entry_to_add_seed_op(entry) for entry in entries]
                out = self._mem("write", {
                    "episode_id": eid,
                    "entries": seed_entries,
                    "budget_tokens": budget,
                    # Reconstructing a memory state the writer already legitimately built
                    # and committed elsewhere -- not new content requiring the
                    # reconstruction-only id/history fields.
                    "reconstruction_write": True,
                })
                if not out.get("ok"):
                    raise RuntimeError(
                        f"could not seed final streaming memory for {sid}: {out.get('error')}"
                    )
                self._mem("commit", {"episode_id": eid})
                dump = self._mem("dump", {"episode_id": eid})
                stored = dump.get("entries", [])
                n_tokens = float(dump.get("total_tokens", 0))
                final_tokens.append(n_tokens)
                final_entries.append(float(len(stored)))
                final_budget_fracs.append(n_tokens / max(1, budget))
                conv_records[sid] = {
                    "episode_id": eid,
                    "store_id": dump.get("store_id"),
                    "revision": dump.get("revision"),
                    "window_id": f"{sid}::final",
                    "entries": stored,
                    "n_tokens": n_tokens,
                    "capacity": budget,
                    "budget": budget,
                    "overflow": False,
                    "memory_text": "\n".join(f"- {solver_view(e)}" for e in stored),
                }
                val_memories[sid] = {
                    "entries": stored,
                    "n_tokens": n_tokens,
                    "n_entries": len(stored),
                    "budget": budget,
                }
                conv_questions[sid] = questions
                conversation_scores[sid] = []
                conversation_all_non_adversarial_scores[sid] = []

            # The exact final committed banks are sufficient for cheap
            # fixed-memory solver replays.  Flush them before solver inference
            # so an interrupted answer batch never forces another serial
            # writer rebuild.
            with open(
                os.path.join(
                    val_dir,
                    f"step_{self.global_steps:04d}_memory.json",
                ),
                "w", encoding="utf-8",
            ) as f:
                json.dump(
                    val_memories, f, ensure_ascii=False, indent=1, default=str
                )

            # Phase 2: answer every conversation's questions. Chunked per
            # conversation (bounds request size, preserves one committed
            # final-memory episode per conversation for retrieval) but
            # MERGED ACROSS conversations within one chunk round instead of
            # finishing one conversation's questions entirely before
            # starting the next -- e.g. round 0 combines conv-26's
            # questions [0:32] and conv-49's questions [0:32] into a single
            # batched generation call. Same fix as gates A/B/C (2026-08-07):
            # independent work does not need to serialize just because it
            # was written as a nested loop. Roughly halves the number of
            # solver-generation round trips for this project's 2-conversation
            # validation set.
            chunk_size = 32
            max_chunks = max(
                (-(-len(qs) // chunk_size) for qs in conv_questions.values()),
                default=0,
            )
            for round_idx in range(max_chunks):
                # `validation_max_batches` is an inference-only smoke-test
                # bound.  It was previously parsed from config but never
                # applied, so VALIDATION_MAX_BATCHES=1 still answered every
                # official question after the (correctly complete) writer
                # rebuild.  Limit merged solver chunk rounds here: each round
                # contains at most `chunk_size` questions per conversation,
                # while memory construction remains chronological and complete.
                if round_idx >= self.validation_max_batches:
                    break
                start = round_idx * chunk_size
                mem_records = []
                questions_per_mem = []
                # (conversation id, question-index base), one per memory row.
                # Direct-evidence modes use one row per question because each
                # official question owns a different evidence subset.
                record_locations: List[Tuple[str, int]] = []
                direct_evidence_jsons: Optional[List[Optional[str]]] = None
                direct_mode = self.validation_evidence_mode in {
                    "gold_direct", "gold_session_direct", "writer_oracle",
                }
                if direct_mode:
                    direct_evidence_jsons = []
                for sid in self._validation_stream_ids:
                    chunk = conv_questions[sid][start : start + chunk_size]
                    if not chunk:
                        continue
                    if direct_mode:
                        raw_by_id = {
                            span["span_id"]: span
                            for span in validation_raw_turn_spans(
                                self.stream_sessions[sid]
                            )
                        }
                        for offset, question in enumerate(chunk):
                            if self.validation_evidence_mode == "gold_direct":
                                spans = [
                                    raw_by_id[evidence_id]
                                    for evidence_id in question.get("evidence_ids") or []
                                ]
                            elif self.validation_evidence_mode == "gold_session_direct":
                                spans = validation_gold_session_spans(
                                    self.stream_sessions[sid],
                                    question.get("evidence_ids") or [],
                                )
                            else:
                                spans = validation_writer_oracle_spans(
                                    conv_records[sid]["entries"],
                                    question.get("evidence_ids") or [],
                                )
                            mem_records.append(conv_records[sid])
                            questions_per_mem.append([question])
                            record_locations.append((sid, start + offset))
                            direct_evidence_jsons.append(
                                render_search_result_json(spans)
                            )
                    else:
                        mem_records.append(conv_records[sid])
                        questions_per_mem.append(chunk)
                        record_locations.append((sid, start))
                if not mem_records:
                    continue
                passing = [[1] * len(qs) for qs in questions_per_mem]
                solver_batch, _ = self._assemble_solver_branches(
                    mem_records,
                    questions_per_mem,
                    passing,
                    direct_evidence_jsons=direct_evidence_jsons,
                )
                if solver_batch is None:
                    continue
                # Validation is inference, not an RL sampling estimate.  The
                # inherited solver generator otherwise uses the training
                # temperature and rollout_n, which made identical base
                # checkpoints report different step-0 F1 across runs.
                _val_t = float(getattr(self, "validation_solver_temperature", 0.0))
                solver_gen = self._generate_solver_trajectories(
                    solver_batch,
                    timing,
                    rollout_n=1,
                    do_sample=_val_t > 0.0,
                    temperature=_val_t,
                )
                responses = self.tokenizer.batch_decode(
                    solver_gen.batch["responses"], skip_special_tokens=True
                )
                extras = solver_gen.non_tensor_batch["extra_info"]
                search_responses = list(responses)
                synthesis_responses: List[Optional[str]] = [
                    None for _ in search_responses
                ]
                if self.validation_post_retrieval_synthesis and not direct_mode:
                    synthesis_rows = []
                    for row_index, (search_response, extra) in enumerate(zip(
                        search_responses, extras
                    )):
                        # The measured clean pass improved open-domain (+0.268
                        # F1) and multi-hop (+0.015) but harmed temporal
                        # (-0.029): it replaced anchored relative dates with
                        # recording timestamps. Preserve the original temporal
                        # trajectory rather than routing it through a second
                        # generative answerer.
                        if extra.get("qtype") not in {"multi_hop", "open_domain"}:
                            continue
                        information = accumulated_information_entries(
                            search_response
                        )
                        typed_question = self._solver_typed_question({
                            "q": extra.get("question", ""),
                            "qtype": extra.get("qtype", "single_hop"),
                        })
                        synthesis_user = (
                            self.SOLVER_POST_RETRIEVAL_SYNTHESIS_TEMPLATE.format(
                                information_json=json.dumps(
                                    information, ensure_ascii=False
                                ),
                                base_answer=(
                                    extract_answer(search_response) or "Unknown"
                                ),
                                question=typed_question,
                            )
                        )
                        synthesis_rows.append({
                            "data_source": "memsp_solver_post_retrieval_synthesis",
                            "prompt": [
                                {"role": "system", "content": self.SOLVER_SYSTEM},
                                {"role": "user", "content": synthesis_user},
                            ],
                            "ability": "memory-qa",
                            "reward_model": {
                                "style": "rule",
                                "ground_truth": {
                                    "target": [extra.get("answer", "")]
                                },
                            },
                            "extra_info": {
                                "index": row_index,
                                "episode_id": extra.get("episode_id", ""),
                                "writer_idx": int(extra["writer_idx"]),
                                "q_idx": int(extra["q_idx"]),
                                "question": extra.get("question", ""),
                                "answer": extra.get("answer", ""),
                                "qtype": extra.get("qtype", ""),
                                "search_mode": 0,
                                "need_tools_kwargs": False,
                                "tools_kwargs": {},
                            },
                        })
                    if synthesis_rows:
                        synthesis_batch = self._prepare_solving_batch_from_data(
                            synthesis_rows
                        )
                        synthesis_gen = self._generate_solver_trajectories(
                            synthesis_batch,
                            timing,
                            rollout_n=1,
                            do_sample=_val_t > 0.0,
                            temperature=_val_t,
                        )
                        generated_synthesis = self.tokenizer.batch_decode(
                            synthesis_gen.batch["responses"],
                            skip_special_tokens=True,
                        )
                        if len(generated_synthesis) != len(synthesis_rows):
                            raise RuntimeError(
                                "post-retrieval synthesis lost eligible-row alignment: "
                                f"{len(generated_synthesis)} responses for "
                                f"{len(synthesis_rows)} eligible search trajectories"
                            )
                        for row, generated in zip(
                            synthesis_rows, generated_synthesis
                        ):
                            synthesis_responses[
                                int(row["extra_info"]["index"])
                            ] = generated
                    responses = [
                        synthesis if synthesis is not None else search
                        for search, synthesis in zip(
                            search_responses, synthesis_responses
                        )
                    ]
                per_question: Dict[Tuple[str, int], List[float]] = {}
                per_contract: Dict[Tuple[str, int], List[float]] = {}
                for response, search_response, synthesis_response, extra in zip(
                    responses, search_responses, synthesis_responses, extras
                ):
                    writer_idx = int(extra["writer_idx"])
                    sid, question_index_base = record_locations[writer_idx]
                    local_idx = int(extra["q_idx"])
                    chunk = questions_per_mem[writer_idx]
                    prediction = extract_answer(response)
                    base_prediction = extract_answer(search_response)
                    # REPORTED metric: pure canonical SQuAD F1, identical to
                    # the memory-R2 / LoCoMo definition. Do not mutate this
                    # value with task-specific date equivalence or a tool-use
                    # contract. Those are useful system diagnostics, recorded
                    # separately as `system_contract_score` below.
                    canonical_score = (
                        best_token_f1_canonical(prediction, [extra["answer"]])
                        if prediction is not None else 0.0
                    )
                    base_canonical_score = (
                        best_token_f1_canonical(
                            base_prediction, [extra["answer"]]
                        )
                        if base_prediction is not None else 0.0
                    )
                    lenient_score = (
                        best_token_f1(prediction, [extra["answer"]])
                        if prediction is not None else 0.0
                    )
                    bleu_score = (
                        best_token_bleu(prediction, [extra["answer"]])
                        if prediction is not None else 0.0
                    )
                    # 2026-09-14: diagnostic only, alongside lenient/bleu above --
                    # canonical_score (symmetric token-F1) is measurably biased
                    # against a correct answer that merely differs in verbosity
                    # from gold (see containment_score's own docstring: a
                    # controlled 215-question test found symmetric F1 scored
                    # known-wrong answers as MORE similar to gold than known-
                    # correct ones in some cases -- an inverted result this
                    # asymmetric form corrects). User raised this directly while
                    # reviewing real wave4 validation regressions where a
                    # paraphrased-but-substantively-correct prediction scored as
                    # a regression under canonical_score alone. Never substitutes
                    # for canonical_score in the reported headline metric --
                    # paper-comparability is preserved -- purely an additional
                    # lens for judging whether a "regression" is real content
                    # loss or a wording/length mismatch artifact.
                    containment_f1_score = (
                        containment_score(prediction, extra["answer"])
                        if prediction is not None else 0.0
                    )
                    system_contract_score = canonical_score
                    # Same two-part gate as training (see comment there):
                    # at least one search occurred AND every attempted
                    # search was well-formed.
                    search_evidence_valid = solver_search_evidence_valid(
                        search_response, extra.get("search_mode", 1)
                    )
                    if not search_evidence_valid:
                        system_contract_score = 0.0
                    key = (sid, question_index_base + local_idx)
                    per_question.setdefault(key, []).append(float(canonical_score))
                    per_contract.setdefault(key, []).append(
                        float(prediction is not None)
                    )
                    search_counts.append(float(len(extract_search_queries(search_response))))
                    search_contract_valid_list.append(float(search_contract_valid(search_response)))
                    no_search_results.append(float(
                        '"result": "no results"' in search_response
                        or "<information>no results</information>" in search_response
                    ))
                    chunk_q = chunk[local_idx] if local_idx < len(chunk) else {}
                    # 2026-09-29 loss decomposition. Gold-aware oracles, never
                    # rewards: what an extractive answerer could at best score
                    # from (a) what this trajectory retrieved and (b) the
                    # whole final bank, plus whether the writer cited the
                    # official evidence turns at all.
                    if sid not in bank_texts_by_sid:
                        bank_entries = conv_records[sid].get("entries") or []
                        bank_texts_by_sid[sid] = bank_answer_texts(bank_entries)
                        cited_spans_by_sid[sid] = bank_cited_span_ids(bank_entries)
                    retrieved_texts = [
                        str(item.get("fact") or item.get("text") or "")
                        for item in accumulated_information_entries(search_response)
                    ]
                    span_oracle_retrieved = (
                        best_span_token_f1(retrieved_texts, extra["answer"])
                        if retrieved_texts else 0.0
                    )
                    span_oracle_bank = best_span_token_f1(
                        bank_texts_by_sid[sid], extra["answer"]
                    )
                    gold_token_recall_bank = token_recall_in_texts(
                        bank_texts_by_sid[sid], extra["answer"]
                    )
                    gold_evidence_ids = [
                        str(evidence_id)
                        for evidence_id in (chunk_q.get("evidence_ids") or [])
                    ]
                    gold_evidence_cited = (
                        all(
                            evidence_id in cited_spans_by_sid[sid]
                            for evidence_id in gold_evidence_ids
                        )
                        if gold_evidence_ids else None
                    )
                    val_records.append({
                        "step": self.global_steps,
                        "validation_evidence_mode": self.validation_evidence_mode,
                        "conversation": sid,
                        "question": extra.get("question", ""),
                        "gold": extra.get("answer", ""),
                        "prediction": prediction,
                        "base_search_prediction": base_prediction,
                        "base_search_score_canonical": float(
                            base_canonical_score
                        ),
                        "post_retrieval_synthesis_used": bool(
                            synthesis_response is not None
                        ),
                        # `score` stays as a compatibility alias for the pure
                        # canonical result used by every headline aggregate.
                        "score": float(canonical_score),
                        "score_canonical": float(canonical_score),
                        "score_system_contract": float(system_contract_score),
                        "score_lenient": float(lenient_score),
                        "score_bleu": float(bleu_score),
                        "score_containment": float(containment_f1_score),
                        "span_oracle_retrieved_f1": float(span_oracle_retrieved),
                        "span_oracle_bank_f1": float(span_oracle_bank),
                        "gold_token_recall_bank": float(gold_token_recall_bank),
                        "gold_evidence_cited": gold_evidence_cited,
                        "search_evidence_valid": bool(search_evidence_valid),
                        "qtype": extra.get("qtype", ""),
                        "distance": int(chunk_q.get("distance", 0)),
                        "evidence_ids": list(chunk_q.get("evidence_ids") or []),
                        "search_mode": int(extra.get("search_mode", 1)),
                        "search_queries": extract_search_queries(search_response),
                        # Keep the evidence-bearing search trajectory in the
                        # established field so provenance audits remain exact.
                        "response": search_response,
                        "synthesis_response": synthesis_response,
                    })
                for writer_idx, (sid, question_index_base) in enumerate(
                    record_locations
                ):
                    chunk = questions_per_mem[writer_idx]
                    for local_idx, question in enumerate(chunk):
                        key = (sid, question_index_base + local_idx)
                        score = float(np.mean(per_question.get(key, [0.0])))
                        conversation_all_non_adversarial_scores[sid].append(score)
                        conversation_scores[sid].append(score)
                        type_scores.setdefault(question["qtype"], []).append(score)
                        distance = int(question.get("distance", 0))
                        bucket = "d1_4" if distance <= 4 else (
                            "d5_9" if distance <= 9 else "d10p"
                        )
                        distance_scores.setdefault(bucket, []).append(score)
                        contract_valid.extend(per_contract.get(key, [0.0]))

                # Preserve every completed solver round as well.  The next
                # round only appends records, so rewriting this bounded JSONL
                # is deterministic and leaves a useful partial audit if a
                # later round hits a tool/server/scheduler failure.
                with open(
                    os.path.join(val_dir, f"step_{self.global_steps:04d}.jsonl"),
                    "w", encoding="utf-8",
                ) as f:
                    for record in val_records:
                        f.write(
                            json.dumps(
                                record, ensure_ascii=False, default=str
                            ) + "\n"
                        )
        finally:
            for eid in episode_ids:
                try:
                    self._mem("reset", {"episode_id": eid})
                except Exception:
                    pass
            self.run_namespace = old_namespace
            self.memory_namespace = old_memory_namespace

        # Persist raw validation evidence for post-hoc error analysis: without
        # this, only aggregates survive and per-question failures (fact absent
        # vs retrieval miss vs bad answer) cannot be diagnosed offline.
        with open(
            os.path.join(val_dir, f"step_{self.global_steps:04d}.jsonl"),
            "w", encoding="utf-8",
        ) as f:
            for rec in val_records:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        with open(
            os.path.join(val_dir, f"step_{self.global_steps:04d}_memory.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(val_memories, f, ensure_ascii=False, indent=1, default=str)
        per_conv = {
            sid: float(np.mean(scores)) if scores else 0.0
            for sid, scores in conversation_scores.items()
        }
        system_scores_by_conv: Dict[str, List[float]] = {
            sid: [] for sid in self._validation_stream_ids
        }
        for record in val_records:
            system_scores_by_conv.setdefault(record["conversation"], []).append(
                float(record["score_system_contract"])
            )
        per_conv_system = {
            sid: float(np.mean(scores)) if scores else 0.0
            for sid, scores in system_scores_by_conv.items()
        }
        # Canonical LoCoMo aggregation: the official evaluator sums the
        # per-question F1 values across all conversations and divides by the
        # total question count.  Keep the conversation macro for uncertainty
        # analysis, but do not use it as the headline model-selection metric.
        question_micro_f1 = float(np.mean([
            score for scores in conversation_scores.values() for score in scores
        ])) if conversation_scores else 0.0
        retained_span_total = sum(
            retained for retained, _available in writer_retained_span_counts.values()
        )
        available_span_total = sum(
            available for _retained, available in writer_retained_span_counts.values()
        )
        history_retained_span_total = sum(
            writer_history_retained_span_counts.values()
        )
        history_evicted_versions_total = sum(
            int(record.get("apply_stats", {}).get("history_evicted_versions", 0))
            for record in validation_writer_records
        )
        # Genuinely lost to MAX_ENTRY_HISTORY: spans evicted from an entry at
        # some merge AND cited nowhere (current or history, any entry) in the
        # final writer bank. history_evicted_source_spans above is only the
        # entry-local upper bound.
        history_cap_lost_span_total = 0
        for _sid, _cited in writer_history_cited_spans.items():
            _evicted_ids = {
                str(span_id)
                for record in validation_writer_records
                if record.get("stream_id") == _sid
                for span_id in (
                    record.get("apply_stats", {}).get("history_evicted_span_ids") or []
                )
            }
            history_cap_lost_span_total += len(_evicted_ids - _cited)
        history_evicted_spans_total = sum(
            int(record.get("apply_stats", {}).get("history_evicted_source_spans", 0))
            for record in validation_writer_records
        )
        writer_retained_span_coverage_by_conv = {
            sid: (retained / available if available else 1.0)
            for sid, (retained, available) in writer_retained_span_counts.items()
        }
        emitted_source_span_coverage_session_macro = _mean_or_zero([
            float(record.get("emitted_source_span_coverage", 0.0))
            for record in validation_writer_records
        ])
        result = {
            "val/fixed_memory_mode": float(fixed_memory_mode),
            "val/post_retrieval_synthesis_mode": float(
                self.validation_post_retrieval_synthesis
            ),
            "val/base_search_question_micro_f1": float(np.mean([
                r["base_search_score_canonical"] for r in val_records
            ])) if val_records else 0.0,
            "val/post_retrieval_synthesis_f1_delta": float(np.mean([
                r["score_canonical"] - r["base_search_score_canonical"]
                for r in val_records
            ])) if val_records else 0.0,
            "val/writer_rebuild_attempted": float(not fixed_memory_mode),
            "val/writer_rebuild_contract_valid_rate": _mean_or_zero([
                float(record.get("parse_diagnostics", {}).get("contract_valid", False))
                for record in validation_writer_records
            ]),
            "val/writer_rebuild_zero_op_rate": _mean_or_zero([
                float(int(record.get("operations_emitted", 0)) == 0)
                for record in validation_writer_records
            ]),
            "val/writer_rebuild_transaction_rejected_rate": _mean_or_zero([
                float(bool(record.get("apply_stats", {}).get("transaction_rejected", 0)))
                for record in validation_writer_records
            ]),
            "val/writer_delete_absorbed_rate": _mean_or_zero([
                float(int(record.get("apply_stats", {}).get("absorbed_via_delete", 0)) > 0)
                for record in validation_writer_records
            ]),
            # Backward-compatible alias for the historical statistic. This
            # is transaction/session-macro EMITTED provenance, not coverage
            # surviving in the final memory.
            "val/writer_rebuild_source_span_coverage": (
                emitted_source_span_coverage_session_macro
            ),
            "val/writer_rebuild_emitted_source_span_coverage_session_macro": (
                emitted_source_span_coverage_session_macro
            ),
            # These are the deployed writer-memory estimands. They are
            # measured even in fixed-memory and gold-evidence diagnostic modes
            # and therefore do not accidentally describe a substituted bank.
            "val/writer_memory_retained_source_span_coverage": (
                retained_span_total / available_span_total
                if available_span_total else 1.0
            ),
            # Current-version-only coverage above undercounts evidence that
            # survives inside an entry's history. This counts current +
            # history; the gap between the two is evidence UPDATE moved into
            # history (still retrievable), not evidence lost.
            "val/writer_memory_retained_source_span_coverage_with_history": (
                history_retained_span_total / available_span_total
                if available_span_total else 1.0
            ),
            "val/writer_memory_history_only_source_spans": float(
                history_retained_span_total - retained_span_total
            ),
            # Real, permanent loss: versions/spans pushed out of an entry's
            # history by MAX_ENTRY_HISTORY, summed over all rebuild ops.
            "val/writer_history_evicted_versions": float(
                history_evicted_versions_total
            ),
            "val/writer_history_cap_genuinely_lost_source_spans": float(
                history_cap_lost_span_total
            ),
            "val/writer_history_cap_genuinely_lost_source_span_rate": (
                history_cap_lost_span_total / available_span_total
                if available_span_total else 0.0
            ),
            "val/writer_history_evicted_source_spans": float(
                history_evicted_spans_total
            ),
            "val/writer_memory_retained_source_span_coverage_macro": (
                float(np.mean(list(writer_retained_span_coverage_by_conv.values())))
                if writer_retained_span_coverage_by_conv else 1.0
            ),
            # Diagnostics beside the reported metric: the lenient F1 the reward
            # path actually optimises, and BLEU as reported alongside F1 on
            # LoCoMo. A widening f1 -> f1_lenient gap means measurement artifact,
            # not capability loss.
            "val/question_micro_f1_lenient": float(np.mean(
                [r["score_lenient"] for r in val_records]
            )) if val_records else 0.0,
            "val/question_micro_bleu": float(np.mean(
                [r["score_bleu"] for r in val_records]
            )) if val_records else 0.0,
            "val/question_micro_f1_containment": float(np.mean(
                [r["score_containment"] for r in val_records]
            )) if val_records else 0.0,
            # 2026-09-29 loss decomposition (gold-aware oracles, diagnostics
            # only). headroom_bank is loss no retriever/solver can recover
            # (writer paraphrase/omission); headroom_retrieval is answer
            # wording in the bank that the trajectory never retrieved;
            # headroom_answer_selection is retrieved wording the solver did
            # not return. The three sum to at most 1 - canonical F1.
            "val/span_oracle_retrieved_f1": _mean_or_zero(
                [r["span_oracle_retrieved_f1"] for r in val_records]
            ),
            "val/span_oracle_bank_f1": _mean_or_zero(
                [r["span_oracle_bank_f1"] for r in val_records]
            ),
            "val/gold_token_recall_bank": _mean_or_zero(
                [r["gold_token_recall_bank"] for r in val_records]
            ),
            "val/headroom_answer_selection_f1": _mean_or_zero([
                max(0.0, r["span_oracle_retrieved_f1"] - r["score_canonical"])
                for r in val_records
            ]),
            "val/headroom_retrieval_f1": _mean_or_zero([
                max(0.0, r["span_oracle_bank_f1"] - r["span_oracle_retrieved_f1"])
                for r in val_records
            ]),
            "val/headroom_bank_f1": _mean_or_zero(
                [1.0 - r["span_oracle_bank_f1"] for r in val_records]
            ),
            "val/gold_evidence_cited_rate": _mean_or_zero([
                float(r["gold_evidence_cited"]) for r in val_records
                if r["gold_evidence_cited"] is not None
            ]),
            "val/f1_gold_evidence_cited": _mean_or_zero([
                r["score_canonical"] for r in val_records
                if r["gold_evidence_cited"] is True
            ]),
            "val/f1_gold_evidence_uncited": _mean_or_zero([
                r["score_canonical"] for r in val_records
                if r["gold_evidence_cited"] is False
            ]),
            "val/writer_entry_novel_token_rate": _mean_or_zero(
                list(writer_entry_novel_token_rate_by_conv.values())
            ),
            "val/question_micro_f1_system_contract": float(np.mean(
                [r["score_system_contract"] for r in val_records]
            )) if val_records else 0.0,
            "val/conversation_macro_f1_system_contract": float(np.mean(
                list(per_conv_system.values())
            )) if per_conv_system else 0.0,
            "val/search_evidence_valid_rate": float(np.mean(
                [float(r["search_evidence_valid"]) for r in val_records]
            )) if val_records else 0.0,
            # Backward-compatible historical aliases.  These are
            # conversation-macro metrics despite their old generic names.
            "val/solver_f1_all": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/streaming_final_f1": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/conversation_macro_f1": float(np.mean(list(per_conv.values()))) if per_conv else 0.0,
            "val/question_micro_f1": question_micro_f1,
            "val/canonical_f1": question_micro_f1,
            "val/all_non_adversarial_micro_f1": float(np.mean([
                score for scores in conversation_all_non_adversarial_scores.values()
                for score in scores
            ])) if conversation_all_non_adversarial_scores else 0.0,
            "val/solver_answer_contract_valid_rate": float(np.mean(contract_valid)) if contract_valid else 0.0,
            "val/solver_search_contract_valid_rate": float(
                np.mean(search_contract_valid_list)
            ) if search_contract_valid_list else 0.0,
            "val/solver_search_count_mean": float(np.mean(search_counts)) if search_counts else 0.0,
            "val/solver_no_search_result_rate": float(np.mean(no_search_results)) if no_search_results else 0.0,
            "val/mem_tokens_mean": float(np.mean(final_tokens)) if final_tokens else 0.0,
            "val/mem_budget_frac": float(np.mean(final_budget_fracs)) if final_budget_fracs else 0.0,
            "val/mem_entries_mean": float(np.mean(final_entries)) if final_entries else 0.0,
            "val/conversations": float(len(per_conv)),
            "val/questions": float(sum(len(v) for v in conversation_scores.values())),
            "val/questions_all_non_adversarial": float(sum(
                len(v) for v in conversation_all_non_adversarial_scores.values()
            )),
        }
        for sid, score in per_conv.items():
            result[f"val/f1_{sid.removeprefix('locomo_').replace('-', '_')}"] = score
            result[f"val/n_{sid.removeprefix('locomo_').replace('-', '_')}"] = float(
                len(conversation_scores[sid])
            )
        for sid, coverage in writer_retained_span_coverage_by_conv.items():
            metric_sid = sid.removeprefix("locomo_").replace("-", "_")
            retained, available = writer_retained_span_counts[sid]
            result[f"val/writer_memory_retained_source_span_coverage_{metric_sid}"] = coverage
            result[f"val/writer_memory_retained_source_spans_{metric_sid}"] = float(retained)
            result[f"val/writer_memory_available_source_spans_{metric_sid}"] = float(available)
        for qtype, scores in type_scores.items():
            result[f"val/f1_{qtype}"] = float(np.mean(scores))
            result[f"val/n_{qtype}"] = float(len(scores))
        oracle_by_qtype: Dict[str, List[dict]] = {}
        for record in val_records:
            oracle_by_qtype.setdefault(str(record.get("qtype") or ""), []).append(record)
        for qtype, records in oracle_by_qtype.items():
            result[f"val/span_oracle_bank_f1_{qtype}"] = _mean_or_zero(
                [r["span_oracle_bank_f1"] for r in records]
            )
            result[f"val/span_oracle_retrieved_f1_{qtype}"] = _mean_or_zero(
                [r["span_oracle_retrieved_f1"] for r in records]
            )
        for bucket, scores in distance_scores.items():
            # These buckets cover every final-memory question, not a qtype named
            # "retention". Use an evidence-distance name going forward. Keep the
            # old keys temporarily so existing dashboards remain comparable.
            score = float(np.mean(scores))
            count = float(len(scores))
            result[f"val/f1_evidence_distance_{bucket}"] = score
            result[f"val/n_evidence_distance_{bucket}"] = count
            result[f"val/f1_retention_{bucket}"] = score
            result[f"val/n_retention_{bucket}"] = count
        return result

    # ------------------------------------------------------------- writer gen

    def _generate_role_trajectories(
        self, batch: DataProto, timing_raw: Dict, phase: str, n: int, temperature: float
    ) -> DataProto:
        """Single-policy rollouts for one role; GRPO groups fall out of `uid` (one per prompt)."""
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_keys_to_pop = ["raw_prompt_ids"]
        for k in ("multi_modal_data", "raw_prompt", "tools_kwargs", "interaction_kwargs", "index", "agent_name"):
            if k in batch.non_tensor_batch:
                non_tensor_keys_to_pop.append(k)

        gen_batch = batch.pop(batch_keys=batch_keys_to_pop, non_tensor_batch_keys=non_tensor_keys_to_pop)
        gen_batch.meta_info["global_steps"] = self.global_steps
        gen_batch.meta_info["phase"] = phase
        gen_batch.meta_info["do_sample"] = temperature > 0
        gen_batch.meta_info["temperature"] = temperature
        if phase.startswith("prefix_refresh") or phase.startswith("writer"):
            phase_max_new_tokens = self.writer_max_new_tokens
        elif phase.startswith("qproposer_graph_node"):
            phase_max_new_tokens = self.multi_hop_cfg["graph_node_max_tokens"]
        elif phase.startswith("qproposer_graph_edge"):
            phase_max_new_tokens = self.multi_hop_cfg["graph_edge_max_tokens"]
        else:
            phase_max_new_tokens = self.trainable_max_new_tokens
        gen_batch.meta_info["max_new_tokens"] = phase_max_new_tokens
        # 2026-09-16: grammar-constrained (json_schema) generation for the
        # prefix-refresh contract-recovery path removed per explicit,
        # project-wide user direction ("i dont want any enforcing across
        # the whole project!!") -- this path was the last guided-decoding
        # use left after the multi-hop proposer's removal (see
        # sglang_rollout.py's 2026-09-16 module comment); being
        # inference-only rather than PPO-trained did not exempt it. The
        # unconstrained recovery call (native reasoning + the fail-closed
        # parser/gate below) is unchanged; only the SGLang grammar mask is
        # gone. WRITER_OPS_JSON_SCHEMA itself stays defined (stage2_prompts.py)
        # since it is still the schema tests assert against and the prose
        # the writer's own contract text describes -- only its use AS A
        # DECODING GRAMMAR is removed.
        gen_batch = gen_batch.repeat(repeat_times=n, interleave=True)

        if not self.async_rollout_mode:
            gen_out = self.actor_rollout_wg.generate_sequences(gen_batch)
        else:
            gen_out = self.async_rollout_manager.generate_sequences(gen_batch)
        timing_raw.update(gen_out.meta_info.get("timing", {}))
        gen_out.meta_info.pop("timing", None)

        batch.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
        )
        batch = batch.repeat(repeat_times=n, interleave=True)
        unalias_repeated_dicts(batch, "extra_info")
        batch = batch.union(gen_out)

        for key in batch.batch.keys():
            if key not in ["old_log_probs", "ref_log_prob"]:
                batch.batch[key] = batch.batch[key].long()
        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)

        print(f"[MemSP] generated {len(batch.batch)} {phase} trajectories")
        return batch

    def _capture_role_log_prob(
        self, gen_batch: DataProto, role: str, *, temperature: float,
    ) -> DataProto:
        """Capture old_log_probs/entropys for one role immediately after its own
        generation, before ANY role's update this step has run.

        Root cause this fixes: writer, solver, and qproposer share one policy and
        update it sequentially within a single step (writer, then solver, then
        proposer). _update_on_trajectories previously computed each role's
        old_log_prob lazily, right before that role's own update -- so the
        second and third roles updated each step had their "old" reference
        computed AFTER an earlier role's gradient step had already moved the
        shared parameters. That silently measures drift from an
        already-updated policy instead of the one that actually produced the
        rollout, corrupting the PPO/GRPO ratio with cross-role drift unrelated
        to that role's own reward signal -- worse the later a role updates
        (proposer, updated third, is most exposed).

        Calling this right after each role's own generation call (writer/
        solver/proposer all generate before any of the three update) captures
        old_log_probs/entropys once, from the true pre-any-update policy. The
        result stays correctly row-aligned through any later filtering
        (DataProto.select_idxs preserves whatever is already unioned into
        .batch), so _update_on_trajectories only needs to skip recomputing
        when it finds old_log_probs already present.

        ``temperature``: 2026-09-05 fix -- verl's shared
        compute_log_prob/compute_ref_log_prob used to unconditionally
        overwrite meta_info["temperature"] with the single global
        actor_rollout_ref.rollout.temperature (patched in the local verl
        checkout to data.meta_info.setdefault(...) instead), regardless of
        the temperature that actually generated this specific batch (e.g.
        writer draft at 0.8 vs a global default of 1.0) -- a genuine
        behavior-policy mismatch corrupting the PPO ratio/entropy for any
        role not sampled at exactly the global value. Pass the caller's
        actual generation temperature here so the now-patched worker uses
        it instead of falling back to the global default. Required (no
        default fallback to a guessed value) so a future call site can't
        silently reintroduce the mismatch by omission.
        """
        if temperature is None:
            raise ValueError(
                f"{role}: _capture_role_log_prob requires the actual "
                "generation temperature, not None -- the patched worker "
                "treats an explicitly-set None as 'already provided' and "
                "will not fall back to the global rollout temperature"
            )
        gen_batch.meta_info["temperature"] = temperature
        resp_mask = gen_batch.batch["response_mask"]
        empty_rows = resp_mask.sum(-1) == 0
        if bool(empty_rows.any()):
            n_empty = int(empty_rows.sum().item())
            raise RuntimeError(
                f"{role}: {n_empty} zero-length response(s); refusing to fabricate "
                "a valid response token for log-prob computation"
            )
        try:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(gen_batch)
        except Exception as e:
            # A failed FSDP forward is not recoverable by retrying lazily: the
            # handle may already be left in HandleTrainingState.FORWARD. Abort at
            # the original failure so the checkpoint/restart path is used rather
            # than continuing until a misleading later assertion.
            raise RuntimeError(
                f"{role}: actor compute_log_prob failed; refusing to continue with "
                "possibly corrupted FSDP state"
            ) from e
        # entropys stays in the batch (not popped here) so _update_on_trajectories
        # can compute the entropy metric from whatever subset actually survives
        # to that role's update, after judge-passing/trainable filtering.
        return gen_batch.union(old_log_prob)

    def _generate_writer_trajectories(self, batch: DataProto, timing_raw: Dict) -> DataProto:
        """Generate and train directly on the sampled writer draft.

        2026-09-05: the review-then-train step (`_review_writer_trajectories`)
        was removed from this path entirely, not just defaulted off. It
        discarded the sampled draft's own tokens/log-probs and trained PPO
        only on a GREEDY (temperature=0.0) reviewed rewrite. A live 4-arm
        real-training comparison found this ASSOCIATED with writer policy
        entropy collapsing in every arm (0.06-0.07 -> 0.025-0.042), writer
        op-count/source-span coverage declining in most arms alongside
        rising contract-validity -- consistent with the reviewer learning a
        cheap, bounded fix (repair JSON/schema given a diagnostic that
        spells out the error) rather than better memory-writing judgment.
        But all 4 arms used review, so this is a plausible mechanism, not a
        causal proof -- a dedicated no-review arm is the actual causal test
        (not yet run as of this comment).
        Separately, `old_log_probs`/entropy for PPO are recomputed using
        the shared verl framework's single global `rollout.temperature`
        (verl/workers/fsdp_workers.py) regardless of the actual per-call
        generation temperature -- a genuine, pre-existing behavior-policy
        mismatch affecting every role, worst for a temperature=0.0 step
        against whatever the global value is. Removing review only REDUCES
        this for the writer (from a 0.0-vs-global gap down to the draft's
        own 0.8-vs-global gap) -- it does not eliminate it; the actual fix
        (make log-prob computation use each trajectory's real generation
        temperature) is a separate, not-yet-made change to shared verl code.
        Prefix refresh and standalone inference now use this same ordinary
        one-pass writer distribution too. Prefix reliability is provided by
        independent normal-policy candidates and first-valid selection, never
        by `_review_writer_trajectories`, a special recovery prompt, or
        `/no_think` rewriting.
        If review is later found to earn its keep, the principled version is
        a single continuous multi-turn rollout (draft -> environment
        feedback -> final revision, feedback tokens masked from the loss),
        matching the solver's own already-proven tool-use pattern -- not
        this two-call hybrid.
        """
        return self._generate_role_trajectories(
            batch, timing_raw, phase="writer", n=self.writer_n,
            temperature=self.writer_temperature,
        )

    # ------------------------------------------------------------- M7 proposer

    def _qproposer_reward_contract(self) -> str:
        """Compatibility shim: reward internals are never model-visible."""
        return ""

    def _propose_questions(
        self, batch: DataProto, timing_raw: Dict
    ) -> Tuple[DataProto, List[dict]]:
        """``qprop_n`` INDEPENDENTLY drawn proposer prompts per dialog, one rollout each.

        Evidence views are qtype-native: single-hop/temporal see the complete
        current session, and multi-hop chooses a current fact from that raw
        session and searches earlier raw history live. Retention is not
        live-generated (2026-09-04);
        its quota share is filled by resampling previously-verified live
        questions from the proposer reservoir instead.
        Question formation never reads writer-produced memory. The proposer
        cites the turns it used. Reads extra_info only (must run BEFORE the writer phase
        pops the batch). Returns proposer trajectories and one task per row,
        carrying the raw sessions used by the gates.

        2026-08-05, both halves of one defect. Each dialog used to build ONE row
        -- one qtype, one 3-turn excerpt, drawn from an RNG seeded only by
        (window, step) -- and then draw ``qprop_n`` rollouts from it. Nothing
        varied inside that multiplicity, so a window's whole candidate set was
        N samples of a single narrow task and collapsed onto paraphrases of one
        fact (measured: every valid candidate in a checked window shared qtype
        single_hop and evidence span s5:11). `select_unique_questions` was left
        deleting the duplicates downstream, which costs solver slots without
        recovering the lost coverage.

        Now qtypes are allocated from `stage4_quota` per dialog with exact
        largest-remainder counts, then shuffled across candidate slots. Atomic and
        temporal tasks see the current session, and multi-hop sees one
        query-linked current/history bundle -- retention is excluded from
        this live allocation entirely and its quota weight renormalizes over
        the remaining feasible types (see feasible_stage4_qtypes). Thus one
        window's ``qprop_n`` candidates span the quota without forcing
        arbitrary evidence. Two invariants that
        motivated the old shape are untouched: the probe set is still built once
        per dialog, upstream of and independent from the writer, so every writer
        alternative is still scored on the identical questions
        (`grouped_stage4_question_sources`); and seeding stays deterministic in
        (window, step, slot), so a run is still reproducible. There is no GRPO
        group to preserve here either -- the proposer is REINFORCE++, whose
        baseline is the batch, not a per-prompt group.
        """
        self._last_graph_prepass_metrics = {}
        from quarl.memsp.live_proposer import (
            WHOLE_SESSION_QTYPES, allocate_stage4_qtypes, assign_focus_windows,
            build_proposer_row, coverage_target_for_qtype, exact_turn_spans,
            feasible_stage4_qtypes,
            stage4_evidence_pool, temporal_capacity,
        )
        from quarl.memsp.multihop_search_proposer import (
            build_multihop_search_row,
            render_current_pool,
        )

        # 2026-09-08: multi-hop generation is now one live multi-turn
        # trajectory (search raw history, then emit the question) instead of
        # a separate deterministic search-plan call followed by a separate
        # composition call. Raw historical turns are seeded into a
        # dialog-scoped, read-only memory_server episode -- the SAME
        # reset/write(reconstruction_write=True)/commit lifecycle writer
        # prefix-restoration already uses -- so the proposer searches it
        # live via the ordinary "search" tool (MemorySearchTool), bound to
        # this episode_id via tools_kwargs, exactly like the solver's own
        # multi-hop search rows -- no separate per-row topk/max_search_calls
        # override plumbing is needed here.
        #
        # 2026-09-09 correction: this comment previously claimed
        # bound_qtype="multi_hop" "already forces a second search before
        # the tool lets the model answer." That was wrong -- MemorySearchTool
        # only RETURNS a `required_next_action` hint in that case; nothing
        # rejects or continues the trajectory if the model ignores it and
        # answers anyway after one search (confirmed: sglang_rollout.py's
        # multi-turn loop treats any non-tool-call assistant turn as final
        # and simply stops). Worse, until the chat_template.py fix landed
        # the same day, that hint never even reached the model --
        # QuarkChatTemplate.apply_chat_template only surfaced the tool
        # response's bare "result" field, silently dropping
        # `required_next_action` and `instruction`. Nothing here was ever a
        # hard requirement; it is prompt-level encouragement only, same as
        # everything else asking the model to search before answering.
        # Writer summaries are never indexed into this episode; the
        # proposer never reads writer memory.
        dialog_inputs = []
        for ei in batch.non_tensor_batch["extra_info"]:
            wid = ei["window_id"]
            stream_id = ei["stream_id"]
            k, j = int(ei["k"]), int(ei["j"])
            sessions = self.stream_sessions[stream_id]
            # 2026-09-09: exactly one new session per proposer window, for
            # every qtype -- never j>1 sessions bundled together, regardless
            # of what the dataset's own `j` column says. stage4_window_
            # schedule (examples/memsp/build_stage2_dataset.py) used to draw
            # j in {1,2}; a j=2 window genuinely spans two different real
            # dates, and showing both as one undifferentiated "current
            # session" let a real multi_hop trajectory treat the earlier-
            # dated one as if it were a historical citation -- it wasn't
            # found by searching, just handed over up front -- without ever
            # needing to search. Any extra session in the raw window moves
            # into the historical pool (multi_hop's only consumer of it, via
            # live search) instead of being silently dropped. See
            # program.md 2026-09-09. Single_hop/temporal automatically get
            # the same one-session guarantee since they read `new` from
            # this same dict entry (stage4_evidence_pool below).
            full_new = sessions[k : k + j]
            prefix, new = sessions[:k], full_new[-1:]
            mk = json.loads(ei["mk_entries"])
            current_turns = exact_turn_spans(new, "current")
            historical_turns = (
                exact_turn_spans(prefix, "historical")
                + exact_turn_spans(full_new[:-1], "historical")
            )
            dialog_inputs.append({
                "ei": ei,
                "window_id": wid,
                "stream_id": stream_id,
                "k": k,
                "j": j,
                "sessions": sessions,
                "prefix": prefix,
                "new": new,
                "memory_entries": mk,
                "current_turns": current_turns,
                "historical_turns": historical_turns,
            })

        for dialog in dialog_inputs:
            current_pool_text, id_map = render_current_pool(dialog["current_turns"])
            # Historical entries must use the memory server's canonical mN
            # ids. Current turns use a separate cN prompt namespace, so the
            # historical sequence can start at m1 without collision.
            next_id = 1
            seed_ops = []
            for span in dialog["historical_turns"]:
                mid = f"m{next_id}"
                next_id += 1
                id_map[mid] = span
                # 2026-09-10: previously only {"op","id","fact"} -- every
                # returned <information> hit's "timestamps" field came back
                # as [] (memory_server.py's search() derives it from
                # entry["source_sessions"], which was never populated here).
                # Confirmed 1257/1257 real returned entries had empty
                # timestamps across a full v17 run. The model is asked to
                # reason about cross-time relationships while given zero
                # timing information on the historical side; source_sessions
                # passes through normalize_entry unchanged whenever `fact`
                # is set (stage2_prompts.normalize_entry).
                seed_ops.append({
                    "op": "add", "id": mid, "fact": span["text"],
                    "source_sessions": [{"timestamp": span.get("timestamp", "")}],
                })
            dialog["multihop_current_pool_text"] = current_pool_text
            dialog["multihop_id_map"] = id_map
            # {cN|mN: real span_id} -- reused as parse_candidate_details's
            # evidence_label_map so the model's source-typed citations translate
            # straight back to real span provenance, the same translation
            # mechanism every other qtype's dense E# labels already use.
            dialog["multihop_label_map"] = {
                mid: span["span_id"] for mid, span in id_map.items()
            }
            dialog["multihop_pool_spans"] = list(id_map.values())
            if not seed_ops:
                dialog["multihop_episode_id"] = None
                continue
            episode_id = (
                f"{getattr(self, 'memory_namespace', self.run_namespace)}::"
                f"qprop_hist::{dialog['window_id']}::s{self.global_steps}"
            )
            self._mem("reset", {"episode_id": episode_id})
            # Generous overestimate from the actual seeded raw-turn text --
            # NOT the writer's own memory_budget_tokens, which is sized for
            # a compact learned summary, not every raw historical turn in
            # the dialog; /write hard-rejects growth past budget.
            total_chars = sum(len(op["fact"]) for op in seed_ops)
            budget_tokens = max(2048, (4 * total_chars) // 3 + 512)
            written = self._mem("write", {
                "episode_id": episode_id,
                "entries": seed_ops,
                "budget_tokens": budget_tokens,
                "reconstruction_write": True,
            })
            if not written.get("ok"):
                raise RuntimeError(
                    "could not seed multi-hop proposer raw-history episode "
                    f"for {dialog['window_id']}: {written.get('error')}"
                )
            self._mem("commit", {"episode_id": episode_id})
            dialog["multihop_episode_id"] = episode_id

        rows, tasks = [], []
        for dialog in dialog_inputs:
            ei = dialog["ei"]
            wid = dialog["window_id"]
            stream_id = dialog["stream_id"]
            k, j = dialog["k"], dialog["j"]
            sessions = dialog["sessions"]
            prefix, new = dialog["prefix"], dialog["new"]
            mk = dialog["memory_entries"]

            # Sessions between a span's own session and the current ingestion
            # point. This is computed per actual bundle/citation rather than
            # inherited from one globally flattened retrieval pool.
            prefix_index = {
                session["session_id"]: idx for idx, session in enumerate(prefix)
            }
            newest = k + len(new) - 1
            # Multi-hop now means a cross-time composition: the proposer
            # searches this dialog's raw prefix history live via the search
            # tool. A current-only question is handled by the current-session
            # qtypes and must not consume retrieval just to take the easier
            # shortcut -- so multi_hop is feasible only when there is any
            # historical turn to search at all.
            feasible = feasible_stage4_qtypes(
                prefix, new, mk,
                multi_hop_available=bool(dialog["historical_turns"]),
            )
            # 2026-09-03: no cap for multi_hop (nor for anything else --
            # retention's cap was removed 2026-09-04 along with its live
            # generation entirely, see feasible_stage4_qtypes). See
            # program.md 2026-09-03 "v12 result" for the measured supply-
            # starvation regression a per-dialog cap previously caused.
            qtype_schedule = allocate_stage4_qtypes(
                self.stage4_quota,
                feasible,
                self.qprop_n,
                random.Random(stable_int_seed(
                    wid, self.global_steps, "qtype_schedule",
                    base_seed=self.data_seed,
                )),
                # 2026-10-01: never more temporal slots than the session has
                # time-bearing turns (median 2) -- see temporal_capacity. One
                # slot always stays open: relational time ("before I moved")
                # is not regex-visible and feasible_stage4_qtypes keeps the
                # regex out of the admission decision on purpose.
                capacities={"temporal": max(1, temporal_capacity(dialog["current_turns"]))},
            )

            # 2026-09-30: per-slot focus windows over the current session (see
            # live_proposer.assign_focus_windows): different current turns per
            # sibling slot, random cut offset per step, full session still shown.
            focus_per_slot = assign_focus_windows(
                dialog["current_turns"], list(qtype_schedule),
                random.Random(stable_int_seed(
                    wid, self.global_steps, "focus_windows", base_seed=self.data_seed,
                )),
            )
            current_label_by_span = {
                span["span_id"]: cid for cid, span in dialog["multihop_id_map"].items()
                if span.get("source_kind") == "current"
            }

            for slot in range(self.qprop_n):
                rng = random.Random(stable_int_seed(
                    wid, self.global_steps, slot, base_seed=self.data_seed
                ))
                focus_span_ids = list(focus_per_slot[slot])
                # Allocated from the quota RESTRICTED to feasible types, never
                # substituted afterwards. An infeasible type used to degrade to
                # single_hop, which silently biased the realized curriculum
                # toward single_hop; renormalizing the draw spreads that weight
                # across the remaining types in their configured proportions
                # instead. Every pool builder below raises on an infeasible
                # type, so there is no path where the realized qtype differs
                # from the drawn one.
                qtype = qtype_schedule[slot]
                retrieved_memory_ids = []
                retrieved_memory_candidate_count = 0
                context_spans = None
                composition_mode = "evidence_driven"
                if qtype == "multi_hop":
                    # 2026-09-08: one live multi-turn trajectory (search this
                    # dialog's seeded raw-history episode, then emit the
                    # question) instead of a separate deterministic search-
                    # plan call. `spans` is the FULL candidate universe the
                    # model could possibly cite -- every current turn plus
                    # every seeded historical turn -- not just what one
                    # trajectory's search happened to return: it must be
                    # fixed before generation so parse_candidate_details's
                    # evidence_label_map/allowed_evidence_ids can validate
                    # whatever the model actually cites afterward (see
                    # _gate_proposals). The search itself, its evaluation,
                    # and the final composition/abstention decision are all
                    # still fully free generation; only the current-session
                    # ANCHOR (below) is pre-assigned, not the outcome.
                    spans = dialog["multihop_pool_spans"]
                    span_distance = {
                        span["span_id"]: (
                            0 if span.get("source_kind") == "current"
                            else newest - prefix_index[span["session_id"]]
                        )
                        for span in spans
                    }
                    # How many historical turns were seeded and therefore
                    # actually searchable this dialog -- the direct analog of
                    # the old raw_multihop_bundles count, now that retrieval
                    # is a live tool call rather than an upfront pool build.
                    retrieved_memory_candidate_count = len(dialog["historical_turns"])
                elif qtype in WHOLE_SESSION_QTYPES:
                    spans, context_spans, pool_distance = stage4_evidence_pool(
                        prefix, new, qtype, rng, memory_entries=mk
                    )
                    # Single-hop and temporal draw from the current session, so
                    # all citable spans have distance zero.
                    span_distance = {
                        span["span_id"]: pool_distance for span in spans
                    }
                else:
                    raise ValueError(
                        f"stage4_quota contains qtype {qtype!r}, which has no "
                        "evidence pool; expected multi_hop or one of "
                        f"{WHOLE_SESSION_QTYPES}"
                    )
                # No empty-pool fallback: an empty citable set would render an
                # evidence section of "(empty)" and burn a rollout on a prompt
                # nothing can answer. Every pool builder raises instead, so this
                # is an assertion, not a recovery path.
                query = "\n".join(str(span.get("text", "")) for span in spans)
                if not query.strip():
                    raise ValueError(
                        f"empty evidence pool for window {wid} qtype {qtype}"
                    )
                # Historical V68/V93 discarded 898 outputs across all qtypes
                # solely for missing a randomly assigned turn. Qtype-native
                # evidence views now define the opportunity; no span is forced.
                required_evidence_ids = coverage_target_for_qtype(
                    qtype, spans, {}, rng,
                )
                if qtype == "multi_hop":
                    # 2026-09-08: one live multi-turn trajectory -- searches
                    # this dialog's raw-history episode via the ordinary
                    # search tool, then emits the question. See
                    # quarl/memsp/multihop_search_proposer.py.
                    row = build_multihop_search_row(
                        wid, stream_id, index=len(rows),
                        current_pool_text=dialog["multihop_current_pool_text"],
                        episode_id=dialog["multihop_episode_id"],
                        anchor_label=current_label_by_span.get(
                            focus_span_ids[0] if focus_span_ids else None
                        ),
                    )
                else:
                    row = build_proposer_row(
                        wid, stream_id, qtype, spans, index=len(rows),
                        memory_text=None, context_spans=context_spans,
                        composition_mode=composition_mode,
                        required_evidence_ids=required_evidence_ids,
                        focus_span_ids=focus_span_ids,
                    )
                rows.append(row)
                tasks.append({"window_id": wid, "stream_id": stream_id, "qtype": qtype,
                              "focus_span_ids": focus_span_ids,
                              "spans": spans, "sessions": prefix + new,
                              "distance_by_span": span_distance,
                              "cited_evidence": context_spans is not None,
                              "context_spans": context_spans,
                              "required_evidence_ids": list(required_evidence_ids),
                              "composition_mode": composition_mode,
                              # 2026-09-08: {mN: real span_id}, built once per
                              # dialog at raw-history seeding time (see the
                              # dialog_inputs seeding loop above) -- used by
                              # _gate_proposals in place of the generic
                              # evidence_label_map(spans) helper, since the
                              # model cites the SAME mN ids memory_server
                              # returned live, not fresh E# labels re-derived
                              # from `spans`.
                              "multihop_label_map": (
                                  dialog["multihop_label_map"]
                                  if qtype == "multi_hop" else None
                              ),
                              # Legacy diagnostic retained for artifact-schema
                              # stability. It is None for the free-choice
                              # current-fact architecture because no anchor is
                              # assigned -- see multihop_search_proposer.py's
                              # module docstring for why (root-caused and
                              # fixed at the grammar level instead: see
                              # sglang_rollout.py's MULTIHOP_SEARCH_ACTION_
                              # REGEX and program.md 2026-09-12).
                              "multihop_anchor_index": None,
                              "generation_architecture": (
                                  "raw_session_multiturn_search"
                                  if qtype == "multi_hop" else "one_shot"
                              ),
                              "required_evidence_ids": required_evidence_ids,
                              # Per-dialog, identical for every slot: which types
                              # this episode could support at all. Reported as
                              # qprop/infeasible_frac_* so a qtype the curriculum
                              # asked for but the data cannot carry is visible,
                              # rather than showing up as another type's share.
                              "infeasible_qtypes": sorted(
                                  set(self.stage4_quota) - feasible
                              ),
                              "retrieved_memory_ids": retrieved_memory_ids,
                              "retrieved_memory_candidate_count": retrieved_memory_candidate_count,
                              "retrieved_memory_global_limit": self.multi_hop_cfg["global_retrieval_topk"],
                              "retrieved_memory_global_ids": [],
                              "retrieved_memory_global_candidate_count": (
                                  len(dialog["historical_turns"])
                                  if qtype == "multi_hop" else 0
                              ),
                              "seed": rng.randrange(1 << 30)})

        prop_batch = self._prepare_solving_batch_from_data(rows)
        first_gen = self._generate_role_trajectories(
            prop_batch, timing_raw, phase="qproposer", n=1,
            temperature=self.qprop_temperature,
        )
        final_rows = [
            first_gen.select_idxs([candidate_index])
            for candidate_index in range(len(tasks))
        ]
        # 2026-09-04: the plan-based formatter-retry step (which restored a
        # semantic plan's hidden answer/citations into a question-only
        # formatter response) is removed completely along with the rest of
        # the plan-based architectures -- free-synthesis candidates use the
        # same generic parse_candidate_details path as every other qtype,
        # with no separate formatter pass. See program.md 2026-09-03
        # "DECISION: remove graph/relation multi-hop machinery" and
        # 2026-09-04 "code review" entries.

        # 2026-09-30: the sequential "diversity retry" (up to 3 extra small
        # generation passes regenerating exact-duplicate siblings) is gone.
        # Siblings now start from different FOCUS TURNS (assign_focus_windows),
        # which removes the cause; gate D still rejects a residual duplicate.
        # One parallel proposer pass per step, nothing serial after it.
        # Every multi_hop slot for this
        # dialog has now consumed its raw-history episode; release it so
        # memory_server's _stores dict does not grow unbounded across steps.
        for dialog in dialog_inputs:
            episode_id = dialog.get("multihop_episode_id")
            if episode_id:
                self._mem("reset", {"episode_id": episode_id})
        return DataProto.concat(final_rows), tasks

    def _solver_verify_gates_abc(
        self, parsed: Dict[int, dict], timing_raw: Dict,
        labels: Optional[frozenset] = None,
        prior_a: Optional[Dict[int, dict]] = None,
    ) -> Tuple[Dict[int, dict], Dict[int, dict], Dict[int, dict], Dict[int, dict]]:
        """Empirical self-verification for gates A/B/C and multi-hop necessity.

        ``labels`` (default None = all of a/b/c/mh) restricts which gates' episodes
        are built, and ``prior_a`` supplies gate A's already-computed results, so
        `_solver_verify_gates_staged` can run A, then MH, then B/C on survivors.

        Originally three separate methods (`_solver_verify_candidates`
        2026-08-04; `_solver_verify_gate_b_candidates`/
        `_solver_verify_gate_c_candidates` 2026-08-07), each doing its own
        sequential `_assemble_solver_branches`/`_generate_solver_trajectories`
        round trip. Merged into one evidence-reading workload (2026-08-07,
        same day --
        user-reported step-time regression once all three ran per step)
        since nothing about them requires separate generation passes: each
        is "seed a synthetic episode and have the CURRENT solver policy answer
        one question against it" with only the
        episode's contents and the pass condition differing. One combined
        bounded `_generate_solver_trajectories` chunks cut the old per-gate
        round trips while avoiding the 650--1300-episode all-at-once dispatch
        that exhausted H100 memory at the first w9 training step.

        - Gate_A: exactly the candidate's own cited evidence, rendered
          directly. The current policy audits the question and answers it
          without seeing the proposer answer. A second batched pass sees the
          same evidence and directly checks whether the proposed answer is
          supported and complete.
        - Gate_B: dense question-only retrieval over the full closed dialog
          corpus, aligned with the deployed solver backend. Its
          candidate-hidden quality/answer read plus
          direct support audit tests whether the candidate stays unique,
          complete, and correct against possible supersession. This is not a
          duplicate of Gate A: A sees only proposer-cited evidence, while B's
          corpus view can expose other category members and ambiguity.
        - Gate_C: a dedicated no-memory prior probe may answer generally known
          public facts or wording leaks, but must return Unknown for private
          episodic facts. A second pass compares that hidden prediction with
          the proposed answer. This replaces the old empty-evidence verifier,
          whose own contract forced Unknown for every question and was vacuous.
        - Gate_MH: for multi-hop only, every leave-one-semantic-node-out prompt
          must FAIL. A node may own multiple bounded coreference-provenance
          spans; this verifies that every answer-bearing fact is necessary.

        Token F1 from the candidate-hidden answer remains logged for diagnosis,
        but pass/fail uses the current policy's evidence-conditioned candidate
        support verdict for every qtype; there is no date-specific,
        exact-string, or pairwise-answer comparator.

        `parsed` maps candidate index -> {"q", "a", "spans", "sessions",
        "stream_id", "rng"} for every candidate that passed cheap parse-level
        checks. Returns (gate_a_results, gate_b_results, gate_c_results,
        gate_mh_results),
        each {k: {"passed", "empirical_f1", "solver_prediction", ...}} for
        EVERY key in `parsed`.

        Verification corpora are rendered directly into a tool-less solver
        prompt in the real memory-search JSON shape. They are intentionally not
        written to the external memory server and searched back out: doing that
        makes Gate A partly a retrieval-policy test, filters out the hard
        retrieval examples the solver needs to learn, and overloads the shared
        embedding service. Direct rendering guarantees every proposer-cited
        golden span is actually visible. It also avoids the contradictory old
        pre-completed-search path, where the gold result was already in history
        but the search-mode prompt/reward contract still pushed the solver to
        search again before answering.
        There is no silent fallback to a judge. The only non-verifying path is
        the explicit `enable_solver_verification=false` config switch.
        """
        from quarl.memsp.question_factory import (
            chronological_spans, render_search_result_json, render_spans,
        )
        from quarl.memsp.multihop_literal import (
            configure_raw_session_dense_retriever,
            search_raw_turns,
        )

        empty: Dict[int, dict] = {}
        if not parsed or not self.qprop_enable_solver_verification:
            return empty, empty, empty, empty

        if any(spec.get("sessions") for spec in parsed.values()):
            configure_raw_session_dense_retriever(
                self.multi_hop_cfg["raw_session_embedding_model"],
                self.multi_hop_cfg["raw_session_embedding_device"],
            )

        def dense_audit_spans(spec: dict, limit: int = 20) -> list[dict]:
            corpus = chronological_spans(spec["sessions"])
            if not corpus:
                return list(spec["spans"])
            retrieved, _raw = search_raw_turns(
                corpus, [spec["q"]], topk=limit, limit=limit,
            )
            wanted = {
                str(span["span_id"]): span
                for span in list(spec["spans"]) + retrieved
            }
            position = {
                str(span["span_id"]): index
                for index, span in enumerate(corpus)
            }
            return sorted(
                wanted.values(),
                key=lambda span: position.get(str(span["span_id"]), 10**9),
            )

        ks = sorted(parsed.keys())
        mem_records: List[dict] = []
        questions_per_mem: List[List[dict]] = []
        # (gate_label, candidate k, removed span for MH), aligned to records.
        record_meta: List[Tuple[str, int, Optional[str]]] = []
        record_span_ids: List[List[str]] = []
        direct_evidence_jsons: List[str] = []
        direct_question_quality_flags: List[bool] = []
        direct_composition_flags: List[bool] = []
        results: Dict[str, Dict[int, dict]] = {"a": {}, "b": {}, "c": {}, "mh": {}}

        def add_record(
            label: str, k: int, episode_id: str, spans: list, question: list,
            removed_span_id: Optional[str] = None,
        ) -> None:
            mem_records.append({
                "episode_id": episode_id,
                "memory_text": render_spans(spans),
                "qtype": parsed[k].get("qtype", ""),
                "no_memory_prior_probe": label == "c",
            })
            questions_per_mem.append(question)
            record_meta.append((label, k, removed_span_id))
            record_span_ids.append([sp["span_id"] for sp in spans])
            direct_evidence_jsons.append(render_search_result_json(
                spans, include_provenance=(label == "comp")
            ))
            # Gate A audits citation-local quality; Gate B repeats the same
            # candidate-hidden falsification over its bounded full-dialog
            # corpus so arbitrary partial aggregations and ambiguous
            # earlier/later pairs cannot pass merely because both proposed
            # answer clauses occur somewhere in the conversation.
            direct_question_quality_flags.append(label in {"a", "b"})
            direct_composition_flags.append(label == "comp")

        for k in ks:
            spec = parsed[k]
            question = [{
                "q": spec["q"],
                "a": spec["a"],
                "qtype": spec.get("qtype", ""),
            }]

            # Gate A is an attribution check over the PROPOSER-CITED spans.
            # Adding random dialog turns can accidentally add the missing
            # answer itself, allowing a candidate that cited only a question
            # or acknowledgement to pass and then falsely attributing support
            # back to those citations. Robustness to the rest of the dialog is
            # Gate B's job; A must remain citation-exact.
            combined_a = list(spec["spans"])
            eid_a = (
                f"qpropverifyA::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                f"{spec['stream_id']}::"
                f"s{self.global_steps}::k{k}"
            )
            if labels is None or "a" in labels:
                add_record("a", k, eid_a, combined_a, question)

            corpus_b = dense_audit_spans(spec) if (labels is None or "b" in labels) else []
            eid_b = (
                f"qpropverifyB::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                f"{spec['stream_id']}::"
                f"s{self.global_steps}::k{k}"
            )
            if labels is None or "b" in labels:
                add_record("b", k, eid_b, corpus_b, question)

            eid_c = (
                f"qpropverifyC::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                f"{spec['stream_id']}::"
                f"s{self.global_steps}::k{k}"
            )
            if labels is None or "c" in labels:
                add_record("c", k, eid_c, [], question)

            if (
                (labels is None or "mh" in labels)
                and getattr(self, "qprop_enable_gate_mh", False)
                and spec.get("qtype") == "multi_hop"
            ):
                # 2026-09-04: the per-edge relation_kind/composition-
                # preflight check (which only applied to the now-removed
                # plan-based architectures) is gone -- see program.md
                # 2026-09-03 "DECISION: remove graph/relation multi-hop
                # machinery" and 2026-09-04 "code review" entries. The
                # leave-one-out "mh" ablation below (remove each cited
                # span, verify the answer is no longer supported) already
                # provides real per-span necessity verification for every
                # multi_hop candidate, and never depended on relation_kind.
                for removed in spec["spans"]:
                    remaining = [
                        span for span in spec["spans"]
                        if span["span_id"] != removed["span_id"]
                    ]
                    eid_mh = (
                        f"qpropverifyMH::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                        f"{spec['stream_id']}::"
                        f"s{self.global_steps}::k{k}::without-{removed['span_id']}"
                    )
                    add_record(
                        "mh", k, eid_mh, remaining, question,
                        removed_span_id=removed["span_id"],
                    )

        # Per-gate episode counts for this step (accumulated across the staged
        # passes), surfaced as qprop/verify_episodes_<gate> metrics.
        _episode_counts = getattr(self, "_verify_episode_counts", None)
        if _episode_counts is None:
            _episode_counts = {}
            self._verify_episode_counts = _episode_counts
        for _label, _k, _removed in record_meta:
            _episode_counts[_label] = _episode_counts.get(_label, 0) + 1

        sample_results: Dict[
            Tuple[str, int, Optional[str]], List[dict]
        ] = {}
        verification_batch_size = int(
            getattr(self, "qprop_verification_batch_size", 64)
        )
        for chunk_start in range(0, len(mem_records), verification_batch_size):
            chunk_end = min(
                chunk_start + verification_batch_size, len(mem_records)
            )
            chunk_records = mem_records[chunk_start:chunk_end]
            chunk_questions = questions_per_mem[chunk_start:chunk_end]
            chunk_direct_evidence = direct_evidence_jsons[chunk_start:chunk_end]
            chunk_question_quality = direct_question_quality_flags[
                chunk_start:chunk_end
            ]
            chunk_composition = direct_composition_flags[
                chunk_start:chunk_end
            ]
            dummy_c = [[1] for _ in chunk_records]
            batch, _rows = self._assemble_solver_branches(
                chunk_records, chunk_questions, dummy_c,
                shuffle_seed=stable_int_seed(
                    self.run_namespace, self.global_steps,
                    "qprop_verification_abcmh", chunk_start,
                    base_seed=self.data_seed,
                ),
                direct_evidence_jsons=chunk_direct_evidence,
                direct_question_quality_flags=chunk_question_quality,
                direct_composition_flags=chunk_composition,
            )
            if batch is None:
                raise RuntimeError(
                    "gate ABC verification assembled no solver batch for "
                    f"episodes [{chunk_start}:{chunk_end}] of "
                    f"{len(mem_records)}"
                )
            verification_temperature = float(
                getattr(self, "verification_temperature", 0.0)
            )
            gen = self._generate_solver_trajectories(
                batch,
                timing_raw,
                rollout_n=int(getattr(self, "verification_rollout_n", 1)),
                do_sample=verification_temperature > 0.0,
                temperature=verification_temperature,
            )
            responses = self.tokenizer.batch_decode(
                gen.batch["responses"], skip_special_tokens=True
            )
            extra = gen.non_tensor_batch["extra_info"]
            for i in range(len(responses)):
                local_record_idx = extra[i].get("writer_idx")
                if (
                    local_record_idx is None
                    or local_record_idx < 0
                    or local_record_idx >= len(chunk_records)
                ):
                    raise RuntimeError(
                        "gate ABC verification got solver row "
                        f"{i} with writer_idx {local_record_idx!r}, outside "
                        f"chunk [{chunk_start}:{chunk_end}]"
                    )
                record_idx = chunk_start + local_record_idx
                label, k, removed_span_id = record_meta[record_idx]
                pred_or_none = extract_answer(responses[i])
                pred = pred_or_none or ""
                lexical, _old_equivalent, _old_reason = _gate_answer_scores(
                    pred, parsed[k]["a"], parsed[k].get("qtype", "")
                )
                sample_results.setdefault((label, k, removed_span_id), []).append({
                    "prediction": pred,
                    "lexical_f1": lexical,
                    "answer_contract_valid": pred_or_none is not None,
                    "raw_response": responses[i],
                    "question_quality_verdict": (
                        _parse_question_quality_verdict(responses[i])
                        if label in {"a", "b"} else None
                    ),
                    "composition_verdict": (
                        _parse_composition_verdict(responses[i])
                        if label == "comp" else None
                    ),
                    "candidate_support_verdict": None,
                    "candidate_support_raw_response": None,
                })

        # Show the proposer answer only after the independent evidence read has
        # finished.  This second pass judges the candidate directly against the
        # exact gate evidence.  It avoids both token-overlap rules and the
        # measured failure mode of comparing one stochastic solver answer with
        # another semantically equivalent answer at a different granularity.
        record_index_by_meta = {
            meta: idx for idx, meta in enumerate(record_meta)
        }
        support_records: List[dict] = []
        support_questions: List[List[dict]] = []
        support_evidence_jsons: List[str] = []
        support_candidates: List[str] = []
        support_predictions: List[Optional[str]] = []
        support_ablation_flags: List[bool] = []
        support_meta: List[Tuple[str, int, Optional[str], int]] = []
        for (label, k, removed_span_id), samples in sample_results.items():
            if label == "comp":
                continue
            for sample_idx, sample in enumerate(samples):
                support_records.append({
                    "episode_id": (
                        f"qpropsupport::{getattr(self, 'memory_namespace', self.run_namespace)}::"
                        f"{parsed[k]['stream_id']}::s{self.global_steps}::"
                        f"{label}::k{k}::sample{sample_idx}"
                    ),
                    "memory_text": "",
                })
                support_questions.append([{
                    "q": parsed[k]["q"], "a": parsed[k]["a"],
                }])
                record_idx = record_index_by_meta[(label, k, removed_span_id)]
                support_evidence_jsons.append(direct_evidence_jsons[record_idx])
                support_candidates.append(str(parsed[k]["a"]))
                support_predictions.append(
                    sample["prediction"] if label == "c" else None
                )
                support_ablation_flags.append(label == "mh")
                support_meta.append((label, k, removed_span_id, sample_idx))

        for chunk_start in range(0, len(support_records), verification_batch_size):
            chunk_end = min(
                chunk_start + verification_batch_size, len(support_records)
            )
            chunk_records = support_records[chunk_start:chunk_end]
            chunk_questions = support_questions[chunk_start:chunk_end]
            chunk_evidence = support_evidence_jsons[chunk_start:chunk_end]
            chunk_candidates = support_candidates[chunk_start:chunk_end]
            chunk_predictions = support_predictions[chunk_start:chunk_end]
            chunk_ablation_flags = support_ablation_flags[
                chunk_start:chunk_end
            ]
            dummy_c = [[1] for _ in chunk_records]
            batch, _rows = self._assemble_solver_branches(
                chunk_records, chunk_questions, dummy_c,
                shuffle_seed=stable_int_seed(
                    self.run_namespace, self.global_steps,
                    "qprop_candidate_support", chunk_start,
                    base_seed=self.data_seed,
                ),
                direct_evidence_jsons=chunk_evidence,
                direct_verification_candidates=chunk_candidates,
                direct_verification_predictions=chunk_predictions,
                direct_ablation_flags=chunk_ablation_flags,
            )
            if batch is None:
                raise RuntimeError(
                    "gate candidate-support check assembled no solver batch for "
                    f"episodes [{chunk_start}:{chunk_end}] of "
                    f"{len(support_records)}"
                )
            # 2026-09-29: follows memsp.m7.verification_temperature like
            # every other gate episode (was hard-coded greedy; greedy Qwen3
            # thinking loops to the length cap -> inconclusive verdicts).
            _vt = float(getattr(self, "verification_temperature", 0.0))
            gen = self._generate_solver_trajectories(
                batch, timing_raw, rollout_n=1,
                do_sample=_vt > 0.0, temperature=_vt,
            )
            responses = self.tokenizer.batch_decode(
                gen.batch["responses"], skip_special_tokens=True
            )
            extra = gen.non_tensor_batch["extra_info"]
            for i, response in enumerate(responses):
                local_record_idx = extra[i].get("writer_idx")
                if (
                    local_record_idx is None
                    or local_record_idx < 0
                    or local_record_idx >= len(chunk_records)
                ):
                    raise RuntimeError(
                        "gate candidate-support check got solver row "
                        f"{i} with writer_idx {local_record_idx!r}, outside "
                        f"chunk [{chunk_start}:{chunk_end}]"
                    )
                support_idx = chunk_start + local_record_idx
                label, k, removed_span_id, sample_idx = support_meta[support_idx]
                sample = sample_results[(label, k, removed_span_id)][sample_idx]
                sample["candidate_support_verdict"] = (
                    _parse_candidate_verdict(extract_answer(response))
                )
                sample["candidate_support_raw_response"] = response

        # Answer-form check: one focused call per Gate-A candidate of a qtype in
        # memsp.m7.answer_form_hard_reject_qtypes (apply_answer_form_hard_reject
        # reads the verdict). Other qtypes never get one.
        form_qtypes = getattr(self, "qprop_answer_form_hard_reject_qtypes", frozenset())
        if form_qtypes:
            form_idx = [
                idx for idx, meta in enumerate(support_meta)
                if meta[0] == "a" and meta[3] == 0
                and str(parsed[meta[1]].get("qtype", "")) in form_qtypes
            ]
            for chunk_start in range(0, len(form_idx), verification_batch_size):
                chunk = form_idx[chunk_start:chunk_start + verification_batch_size]
                chunk_records = [support_records[idx] for idx in chunk]
                batch, _rows = self._assemble_solver_branches(
                    chunk_records,
                    [
                        [{**support_questions[idx][0],
                          "qtype": parsed[support_meta[idx][1]].get("qtype", "")}]
                        for idx in chunk
                    ],
                    [[1] for _ in chunk],
                    shuffle_seed=stable_int_seed(
                        self.run_namespace, self.global_steps,
                        "qprop_answer_form", chunk_start,
                        base_seed=self.data_seed,
                    ),
                    direct_evidence_jsons=[support_evidence_jsons[idx] for idx in chunk],
                    direct_verification_candidates=[support_candidates[idx] for idx in chunk],
                    direct_answer_form_flags=[True for _ in chunk],
                )
                if batch is None:
                    raise RuntimeError("answer-form shadow check assembled no solver batch")
                _vt = float(getattr(self, "verification_temperature", 0.0))
                gen = self._generate_solver_trajectories(
                    batch, timing_raw, rollout_n=1,
                    do_sample=_vt > 0.0, temperature=_vt,
                )
                responses = self.tokenizer.batch_decode(
                    gen.batch["responses"], skip_special_tokens=True
                )
                extra = gen.non_tensor_batch["extra_info"]
                for i, response in enumerate(responses):
                    local = extra[i].get("writer_idx")
                    if local is None or not 0 <= local < len(chunk):
                        raise RuntimeError(
                            f"answer-form shadow row {i} has writer_idx {local!r}"
                        )
                    label, k, removed_span_id, sample_idx = support_meta[chunk[local]]
                    sample = sample_results[(label, k, removed_span_id)][sample_idx]
                    sample["answer_form_verdict"] = _parse_candidate_verdict(
                        extract_answer(response)
                    )
                    sample["answer_form_raw_response"] = response

        mh_ablations: Dict[int, List[dict]] = {}
        composition_checks: Dict[int, dict] = {}
        for (label, k, removed_span_id), samples in sample_results.items():
            if label == "comp":
                verdicts = [sample["composition_verdict"] for sample in samples]
                contract_valid = all(verdict is not None for verdict in verdicts)
                # relation_kind is not solver-facing (see the preflight checks
                # above), so a vote only needs a confirmed link, not category
                # agreement with the proposer's internal label.
                matches = [
                    bool(verdict and verdict["scope_link"] == "linked")
                    for verdict in verdicts
                ]
                edge_passed = bool(contract_valid and matches and all(matches))
                # A graph candidate emits one "comp" record per edge
                # (removed_span_id is an edge marker here, e.g. "__edge0" --
                # see the multi-hop block above), so this loop revisits the
                # same k once per edge. Every edge must independently pass;
                # accumulate rather than overwrite so a later edge's result
                # can't silently paper over an earlier edge's failure.
                aggregate = composition_checks.setdefault(
                    k, {"passed": True, "edges": []}
                )
                aggregate["passed"] = aggregate["passed"] and edge_passed
                aggregate["verification_mode"] = (
                    "question_relation_hidden_exact_endpoint_relation"
                )
                aggregate["edges"].append({
                    "edge": removed_span_id,
                    "passed": edge_passed,
                    "verdicts": verdicts,
                    "contract_valid": contract_valid,
                    "raw_responses": [
                        sample["raw_response"] for sample in samples
                    ],
                })
                continue
            f1s = [float(sample["lexical_f1"]) for sample in samples]
            support_verdicts = [
                sample["candidate_support_verdict"] for sample in samples
            ]
            support_scores = [
                float(verdict == "correct")
                for verdict in support_verdicts
            ]
            # 2026-08-10 audit correction: verification_rollout_n>1 was
            # documented as best-of-N, but thresholding the MEAN of N
            # support scores usually needs roughly N/2 successes at
            # threshold .5 -- not the advertised reliability mitigation, and
            # it weakens gate_C/MH's capability test (an intermittently
            # answerable no-memory or leave-one-out case could pass on its
            # mean). Use maximum capability for the pass/fail decision; the
            # mean stays logged for diagnostics only.
            mean_f1 = float(np.mean(f1s))
            mean_support = float(np.mean(support_scores))
            best_idx = max(
                range(len(samples)),
                key=lambda idx: (support_scores[idx], f1s[idx]),
            )
            best_f1 = float(f1s[best_idx])
            best_support = float(support_scores[best_idx])
            candidate_verdicts: List[Optional[str]] = []
            if label == "a":
                for sample in samples:
                    quality = sample["question_quality_verdict"]
                    support = sample["candidate_support_verdict"]
                    # The first pass answered without seeing the proposer
                    # answer. A whitespace-only exact text match is therefore
                    # independent positive support and may rescue a mistaken
                    # second-pass verdict (observed on correctly resolved
                    # relative dates). SQuAD-normalized F1 is diagnostic only:
                    # it strips articles/punctuation and can equal 1.0 for
                    # distinct title/name values.
                    hidden_exact = strict_text_equal(
                        sample["prediction"], parsed[k]["a"]
                    )
                    candidate_verdicts.append(_combine_gate_a_verdict(
                        quality_verdict=quality,
                        support_verdict=support,
                        hidden_exact=hidden_exact,
                    ))
            elif label == "b":
                for sample in samples:
                    quality = sample["question_quality_verdict"]
                    support = sample["candidate_support_verdict"]
                    hidden_exact = strict_text_equal(
                        sample["prediction"], parsed[k]["a"]
                    )
                    if quality == "invalid":
                        candidate_verdicts.append("incorrect")
                    elif support == "correct":
                        candidate_verdicts.append("correct")
                    elif support == "incorrect" and hidden_exact:
                        # B's candidate-hidden answer reads the same bounded
                        # full-dialog corpus. Exact independent agreement is
                        # stronger evidence than a disclosed-candidate pass
                        # that mistakes the recording timestamp for a relative
                        # event date. Partial token overlap never rescues.
                        candidate_verdicts.append("correct")
                    elif support == "incorrect":
                        candidate_verdicts.append("incorrect")
                    else:
                        candidate_verdicts.append("inconclusive")
            candidate_verdict: Optional[str] = None
            if label in {"a", "b"}:
                n_correct = candidate_verdicts.count("correct")
                n_incorrect = candidate_verdicts.count("incorrect")
                if n_correct > n_incorrect:
                    candidate_verdict = "correct"
                elif n_incorrect > n_correct:
                    candidate_verdict = "incorrect"
                else:
                    candidate_verdict = "inconclusive"
            agreement_threshold = 0.0
            agreement_rejected = False
            if label == "a":
                # Optional independent-agreement requirement (opt-in, per qtype):
                # the candidate-hidden solver's own answer must reproduce the
                # proposed answer at least this well, in addition to the
                # disclosed-candidate support verdict. GPT-4o audits (2026-09-21,
                # 3 runs) found accepted multi-hop with agreement F1 < 0.6 were
                # flagged 14/16 times and >= 0.6 only 1/5; single-hop 50% vs 7%.
                agreement_threshold = float(
                    getattr(self, "qprop_gate_a_agreement_f1", {}).get(
                        str(parsed[k].get("qtype", "")), 0.0
                    )
                )
                if (
                    agreement_threshold > 0.0
                    and candidate_verdict == "correct"
                    and mean_f1 < agreement_threshold
                ):
                    candidate_verdict = "incorrect"
                    agreement_rejected = True
            support_reasons = [
                (
                    f"candidate_support_{verdict}"
                    if verdict in {"correct", "incorrect"}
                    else "candidate_support_inconclusive"
                )
                for verdict in support_verdicts
            ]
            common = {
                "answer_form_shadow_verdict": samples[0].get("answer_form_verdict"),
                "answer_form_shadow_raw_response": samples[0].get("answer_form_raw_response"),
                "gate_a_agreement_f1_threshold": agreement_threshold,
                "gate_a_agreement_rejected": agreement_rejected,
                "empirical_f1": mean_f1,
                "empirical_candidate_support_score": best_support,
                "empirical_f1_best": best_f1,
                "empirical_candidate_support_mean": mean_support,
                "solver_prediction": samples[best_idx]["prediction"],
                "empirical_f1_samples": f1s,
                "empirical_canonical_f1_samples": [
                    best_token_f1_canonical(
                        sample["prediction"], [parsed[k]["a"]]
                    )
                    for sample in samples
                ],
                "strict_text_exact_samples": [
                    strict_text_equal(sample["prediction"], parsed[k]["a"])
                    for sample in samples
                ],
                "empirical_candidate_support_samples": support_scores,
                "candidate_support_reasons": support_reasons,
                "solver_predictions": [
                    sample["prediction"] for sample in samples
                ],
                "solver_answer_contract_valid_samples": [
                    sample["answer_contract_valid"] for sample in samples
                ],
                "solver_raw_responses": [
                    sample["raw_response"] for sample in samples
                ],
                "candidate_support_verdict_samples": support_verdicts,
                "candidate_support_contract_valid_samples": [
                    verdict in {"correct", "incorrect"}
                    for verdict in support_verdicts
                ],
                "candidate_support_raw_responses": [
                    sample["candidate_support_raw_response"]
                    for sample in samples
                ],
                "verification_mode": (
                    "candidate_hidden_quality_plus_direct_support"
                    if label == "a"
                    else "full_corpus_quality_and_answer_plus_direct_support"
                    if label == "b"
                    else "candidate_hidden_public_prior_answer_equivalence"
                    if label == "c"
                    else "direct_information_candidate_support"
                ),
                "verification_aggregation": (
                    "majority_quality_and_support_verdicts"
                    if label == "a"
                    else "majority_candidate_support_verdicts"
                    if label == "b"
                    else "best_of_n"
                ),
                "verification_rollout_n": int(
                    getattr(self, "verification_rollout_n", 1)
                ),
                "verification_temperature": float(
                    getattr(self, "verification_temperature", 0.0)
                ),
            }
            if label in {"a", "b"}:
                common.update({
                    "candidate_verdict": candidate_verdict,
                    "candidate_verdict_samples": candidate_verdicts,
                    "candidate_verdict_contract_valid_rate": float(np.mean([
                        verdict in {"correct", "incorrect"}
                        for verdict in candidate_verdicts
                    ])),
                    "proposed_answer": parsed[k]["a"],
                })
                if label in {"a", "b"}:
                    common["question_quality_verdict_samples"] = [
                        sample["question_quality_verdict"] for sample in samples
                    ]
            if label == "mh":
                record_idx = record_meta.index((label, k, removed_span_id))
                mh_ablations.setdefault(k, []).append({
                    **common,
                    "removed_span_id": removed_span_id,
                    "remaining_span_ids": record_span_ids[record_idx],
                })
                continue
            inconclusive_reasons: List[str] = []
            if label in {"a", "b"}:
                # A verifier protocol failure is neither evidence for nor
                # against the proposer.  Historical V26-V33 traces contained
                # accepted candidates whose every combined verdict was
                # inconclusive, so keep the third state explicit instead of
                # converting it into a pass.
                passed = (
                    True if candidate_verdict == "correct"
                    else False if candidate_verdict == "incorrect"
                    else None
                )
                if passed is None:
                    inconclusive_reasons.append(
                        "candidate_verdict_inconclusive"
                    )
            elif best_support >= self.qprop_verification_f1_threshold:
                # Gate C/MH are best-of-N capability checks: one explicit
                # success is enough to establish that the ablated view can
                # answer, regardless of failures in sibling samples.
                passed = False
            else:
                invalid_answers = sum(
                    not sample["answer_contract_valid"] for sample in samples
                )
                invalid_support = sum(
                    verdict not in {"correct", "incorrect"}
                    for verdict in support_verdicts
                )
                if invalid_answers or invalid_support:
                    passed = None
                    if invalid_answers:
                        inconclusive_reasons.append(
                            "solver_answer_contract_invalid"
                        )
                    if invalid_support:
                        inconclusive_reasons.append(
                            "candidate_support_contract_invalid"
                        )
                else:
                    passed = True
            entry = {
                "passed": passed,
                **common,
            }
            if passed is None:
                entry["verification_inconclusive"] = True
                entry["verification_inconclusive_reasons"] = (
                    inconclusive_reasons
                )
            if label == "a":
                # The empirical verifier establishes that the answer is
                # recoverable from the candidate's cited evidence plus
                # distractors; it cannot attribute a smaller supporting
                # subset. Preserve all proposer-cited IDs as the auditable
                # support set instead of dropping provenance to an empty list.
                entry["supporting_span_ids"] = (
                    [sp["span_id"] for sp in parsed[k]["spans"]]
                    if candidate_verdict == "correct" else []
                )
                entry["proposer_evidence_span_ids"] = [
                    sp["span_id"] for sp in parsed[k]["spans"]
                ]
                entry["verification_span_ids"] = record_span_ids[
                    record_meta.index((label, k, removed_span_id))
                ]
                entry["gold_evidence_in_prompt"] = True
            results[label][k] = entry

        if getattr(self, "qprop_enable_gate_mh", False) and (
            labels is None or "mh" in labels
        ):
            for k in ks:
                if parsed[k].get("qtype") != "multi_hop":
                    continue
                ablations = mh_ablations.get(k, [])
                expected = len(parsed[k]["spans"])
                if len(ablations) != expected:
                    raise RuntimeError(
                        f"gate_MH verification covered {len(ablations)}/{expected} "
                        f"leave-one-out ablations for candidate {k}"
                    )
                maximum = max(
                    (item["empirical_candidate_support_score"] for item in ablations),
                    default=1.0,
                )
                # A truncated/malformed candidate-support verdict is not
                # evidence that the removed span was necessary. Necessity is
                # verified only when every leave-one-out support check
                # completes its tiny Correct/Incorrect contract. The earlier
                # candidate-hidden answer is diagnostic and is not part of
                # this decision.
                all_contract_valid = all(
                    all(item["candidate_support_contract_valid_samples"])
                    for item in ablations
                )
                # 2026-09-04: the "comp" relation_kind/endpoint audit (which
                # only ever applied to the now-removed plan-based
                # architectures) is gone -- see program.md 2026-09-03
                # "DECISION: remove graph/relation multi-hop machinery" and
                # 2026-09-04 "code review" entries. The leave-one-out "mh"
                # ablation above already verifies every cited span is
                # necessary, without depending on relation_kind.
                #
                # 2026-09-06 (Consolidated Diagnosis Steps 16.68/16.69):
                # necessity (neither span alone answers it) is not proof the
                # two spans TOGETHER support the proposed answer -- a corpus
                # replay found most necessity-passing candidates also fail
                # this union check, most often because the privileged
                # evidence-grounded read returns "Unknown" rather than a
                # plausible wrong answer. Gate A already runs this exact
                # check (all of this candidate's cited spans, gold-direct)
                # as part of ordinary verification above, so this reuses its
                # verdict rather than issuing a new judge/model call.
                require_union_support = getattr(
                    self, "qprop_gate_mh_require_union_support", False
                )
                union_verdict = (
                    results["a"].get(k) or (prior_a or {}).get(k) or {}
                ).get("candidate_verdict")
                union_supported = union_verdict == "correct"
                results["mh"][k] = {
                    "passed": (
                        all_contract_valid
                        and maximum < self.qprop_verification_f1_threshold
                        and (not require_union_support or union_supported)
                    ),
                    "union_support_required": require_union_support,
                    "union_candidate_verdict": union_verdict,
                    "max_ablation_candidate_support_score": maximum,
                    "all_ablation_answer_contracts_valid": all_contract_valid,
                    "threshold": self.qprop_verification_f1_threshold,
                    "ablations": ablations,
                    "verification_mode": "context_leave_one_out_only",
                }
        # A/B audit the question and answer it before the candidate is
        # disclosed. Partial answer-token similarity remains deliberately
        # inert. Gate A alone may use an exact hidden-answer match as positive
        # rescue evidence; Gate B is a shadow capability diagnostic and keeps
        # malformed support verdicts inconclusive. Direct support handles
        # paraphrases without turning shared date tokens into a pass.
        for k in ks:
            gate_a = results["a"].get(k) or (prior_a or {}).get(k)
            gate_b = results["b"].get(k)
            if gate_a is None or gate_b is None:
                continue  # staged run: B exists only for candidates that reached it
            agreement = float(
                gate_a.get("candidate_verdict") == gate_b.get("candidate_verdict")
                and gate_a.get("candidate_verdict") != "inconclusive"
            )
            for gate in (gate_a, gate_b):
                gate["gate_ab_prediction_f1"] = agreement
                gate["gate_ab_joint_contradiction"] = False
        # Coverage is the whole point: a candidate missing from a results
        # dict would be gated by the judge instead, which is exactly the
        # silent method switch this raise exists to prevent.
        for label in ("a", "b", "c"):
            if labels is not None and label not in labels:
                continue
            missing = sorted(set(parsed) - set(results[label]))
            if missing:
                raise RuntimeError(
                    f"gate_{label.upper()} verification covered "
                    f"{len(results[label])}/{len(parsed)} candidates; "
                    f"{missing[:8]} unverified. Refusing to gate them with "
                    "the judge instead."
                )
        return results["a"], results["b"], results["c"], results["mh"]

    def _solver_verify_gates_staged(
        self, parsed: Dict[int, dict], timing_raw: Dict
    ) -> Tuple[Dict[int, dict], Dict[int, dict], Dict[int, dict], Dict[int, dict]]:
        """Run the verification gates in the order `gate_candidate` reads them.

        `gate_candidate` returns as soon as gate A (hard-reject) or gate MH
        rejects, without ever reading B, C or MH for that candidate, yet
        `_solver_verify_gates_abc` computes all four for every candidate.
        Measured on W/X/Y steps 1-5: 46% of all evidence-verification episodes
        (mostly leave-one-out MH episodes of many-span multi-hop candidates)
        had results that were never read. This runs A on everything, MH only on
        multi-hop A-survivors, and B/C only on survivors of both. Accept/reject
        outcomes are identical; candidates that never reach a gate simply have
        no entry for it, which `gate_candidate` never requests.
        """
        empty: Dict[int, dict] = {}
        if not parsed or not self.qprop_enable_solver_verification:
            return empty, empty, empty, empty
        a_hard = bool(getattr(self, "qprop_gate_a_hard_reject", True))
        mh_on = bool(getattr(self, "qprop_enable_gate_mh", False))

        gate_a, _, _, _ = self._solver_verify_gates_abc(
            parsed, timing_raw, labels=frozenset({"a"})
        )
        # gate_candidate continues past A unless a hard-reject A is False/None.
        after_a = {
            k: spec for k, spec in parsed.items()
            if (gate_a[k].get("passed") is True) or not a_hard
        }

        gate_mh: Dict[int, dict] = {}
        if mh_on:
            mh_subset = {
                k: spec for k, spec in after_a.items()
                if spec.get("qtype") == "multi_hop"
            }
            if mh_subset:
                _, _, _, gate_mh = self._solver_verify_gates_abc(
                    mh_subset, timing_raw, labels=frozenset({"mh"}),
                    prior_a=gate_a,
                )

        def clears_mh(k: int) -> bool:
            spec = parsed[k]
            applicable = (
                mh_on and spec.get("qtype") == "multi_hop"
                and len(spec["spans"]) >= 2
            )
            return (not applicable) or (gate_mh.get(k, {}).get("passed") is True)

        after_mh = {k: spec for k, spec in after_a.items() if clears_mh(k)}
        self._verify_candidate_counts = {
            **getattr(self, "_verify_candidate_counts", {}),
            "after_a": len(after_a), "after_mh": len(after_mh),
        }
        # 2026-09-30: a gate is computed only when it can reject. B and C were
        # shadow-only in every arm (gate_b/c_hard_reject false): one full solver
        # rollout per surviving candidate each, ~20% of step time, and no
        # candidate or reward ever depended on the result (C passed 100%).
        bc_labels = frozenset(
            label for label, on in (
                ("b", getattr(self, "qprop_gate_b_hard_reject", False)),
                ("c", getattr(self, "qprop_gate_c_hard_reject", False)),
            ) if on
        )
        gate_b: Dict[int, dict] = {}
        gate_c: Dict[int, dict] = {}
        if after_mh and bc_labels:
            _, gate_b, gate_c, _ = self._solver_verify_gates_abc(
                after_mh, timing_raw, labels=bc_labels, prior_a=gate_a,
            )
        return gate_a, gate_b, gate_c, gate_mh

    def _gate_d_semantic_duplicate_check(
        self,
        checks: List[Tuple[int, str, str, str]],
        timing_raw: Optional[Dict],
    ) -> set:
        """SAME/DIFFERENT solver-as-judge classification, one pair per check.

        `checks` is a list of (candidate_key, candidate_question,
        historical_question, historical_answer) tuples -- ALREADY narrowed
        by the caller to the small number of comparisons actually needed
        (recent history only, exact-text survivors only). Mirrors
        `writer_semantic_preservation_check`'s own seed-one-fact/ask-one-
        question/read-raw-response shape (the closest existing template for
        "compare two pieces of text via the solver model"), batched through
        the same `_assemble_solver_branches`/`_generate_solver_trajectories`
        pair every other gate in this file uses -- never a separate judge
        API, never a standalone round trip per pair (see
        `_solver_verify_gates_abc`'s own docstring for why a per-check round
        trip was previously a real H100 memory regression).

        Returns the set of candidate_keys flagged SAME (semantic duplicate).
        A malformed, empty, or ambiguous response does not flag -- this
        check can only REJECT on an explicit SAME verdict, matching the
        fail-open handling every other gate in this file uses for
        inconclusive judge output.
        """
        if not checks:
            return set()
        mem_records: List[dict] = []
        questions_per_mem: List[List[dict]] = []
        for i, (_key, candidate_q, hist_q, hist_a) in enumerate(checks):
            episode_id = (
                f"gatedsem::{self.memory_namespace}::"
                f"s{self.global_steps}::c{i}"
            )
            self._mem("reset", {"episode_id": episode_id})
            seed_out = self._mem("write", {
                "episode_id": episode_id,
                "entries": [f"{hist_q} {hist_a}"],
                "reconstruction_write": True,
            })
            if not seed_out.get("ok"):
                raise RuntimeError(
                    "gate_D semantic check could not seed episode "
                    f"{episode_id}: {seed_out.get('error')}"
                )
            committed = self._mem("commit", {"episode_id": episode_id})
            mem_records.append({
                "episode_id": episode_id,
                "store_id": committed.get("store_id"),
                "revision": committed.get("revision"),
                "memory_text": f"{hist_q} {hist_a}",
            })
            judge_q = SEMANTIC_DUPLICATE_JUDGE_QUESTION.format(
                historical_question=hist_q,
                historical_answer=hist_a,
                candidate_question=candidate_q,
            )
            questions_per_mem.append([{"q": judge_q, "a": ""}])
        dummy_c = [[1] for _ in mem_records]
        batch, _rows = self._assemble_solver_branches(
            mem_records, questions_per_mem, dummy_c,
            shuffle_seed=stable_int_seed(
                self.run_namespace, self.global_steps,
                "gate_d_semantic_check", base_seed=self.data_seed,
            ),
            force_in_context=True,
        )
        if batch is None:
            raise RuntimeError(
                "gate_D semantic check assembled no solver batch for "
                f"{len(mem_records)} comparisons"
            )
        _vt = float(getattr(self, "verification_temperature", 0.0))
        gen = self._generate_solver_trajectories(
            batch, timing_raw or {}, rollout_n=1, do_sample=_vt > 0.0,
            temperature=_vt,
        )
        responses = self.tokenizer.batch_decode(
            gen.batch["responses"], skip_special_tokens=True
        )
        extra = gen.non_tensor_batch["extra_info"]
        flagged: set = set()
        for i in range(len(responses)):
            local_idx = extra[i].get("writer_idx")
            if local_idx is None or local_idx < 0 or local_idx >= len(checks):
                continue
            verdict = strip_leading_think(responses[i]).strip().upper()
            if verdict.startswith("SAME"):
                flagged.add(checks[local_idx][0])
        return flagged

    def _gate_proposals(
        self, prop_gen: DataProto, tasks: List[dict], timing_raw: Optional[Dict] = None
    ) -> List[dict]:
        """Parse + gate every proposer rollout.

        Gates A-C are precomputed in one batched current-solver verification
        pass. The cheap record assembly below may be threaded; gate D (shared
        dedup state) runs serially afterward. No external-judge fallback is
        used by the active self-verification configuration.

        Returns one candidate record per rollout, aligned with prop_gen rows.
        """
        from quarl.memsp.live_proposer import (
            candidate_is_explicit_abstention, focus_adherence,
            evidence_label_map,
            gate_candidate,
            parse_candidate_details,
        )
        from quarl.memsp.scoring import (
            extract_multihop_candidate_json,
            extract_returned_information_ids,
        )

        raw_responses = self.tokenizer.batch_decode(
            prop_gen.batch["responses"], skip_special_tokens=True
        )
        responses = [strip_leading_think(r) for r in raw_responses]
        n = len(responses)
        cands: List[Optional[dict]] = [None] * n

        def parse(k):
            t = tasks[k]
            span_by_id = {span["span_id"]: span for span in t["spans"]}
            # Every whole-session prompt prints dense E# labels; resolve them
            # back to span IDs here so gating, provenance, and artifacts are
            # unchanged. `cites` is the whole-session contract: the proposer
            # chose its own evidence out of the session, so the gates must run
            # against exactly the turns it cited, not the pool it was offered.
            cites = t["qtype"] == "multi_hop" or t.get("cited_evidence", False)
            if t["qtype"] == "multi_hop":
                # 2026-09-08: multi_hop's trajectory is multi-turn (search,
                # then a final JSON) rather than one JSON-only response, and
                # its citation alphabet is the SAME mN ids memory_server
                # returned live during that trajectory's own search calls --
                # not fresh E# labels re-derived from `t["spans"]` here,
                # which would have no relationship to what the model actually
                # cited. Both the JSON-tail isolation and the label map come
                # from what was fixed at raw-history seeding time (see
                # _propose_questions), not from re-deriving anything here.
                response_text = extract_multihop_candidate_json(responses[k]) or ""
                labels = t["multihop_label_map"]
            else:
                response_text = responses[k]
                labels = evidence_label_map(t["spans"]) if cites else None
            q, a, evidence_ids = parse_candidate_details(
                response_text,
                qtype=t["qtype"],
                allowed_evidence_ids=set(span_by_id),
                evidence_label_map=labels,
                require_evidence=cites,
            )
            # 2026-09-11: briefly auto-appended the assigned anchor id here
            # when the model's own JSON omitted it (see program.md same
            # date) -- reverted. An external review caught a real
            # contradiction: the strict parser/output contract requires the
            # exact emitted JSON and never repairs, canonicalizes, or replaces
            # it with a judge-authored correction; the same "never repaired or
            # coerced" principle applies to the writer role -- this file-wide
            # invariant does not carve out an exception for evidence_ids.
            # Verified the real yield directly against v25a+v25b (n=240):
            # of ~29-50 candidates whose own JSON omitted the anchor label,
            # exactly ONE ever became valid after the append. That is not
            # enough benefit to justify training a policy that can learn
            # "the harness fixes my citation list for me" instead of
            # learning to actually cite it -- a real degenerate shortcut
            # risk once this runs under real RL updates, not just inference
            # auditing. Left reverted; the anchor-omission failure mode is
            # now simply an ordinary, correctly-rejected model failure
            # again, exactly as untouched historical-side-missing failures
            # already are.
            selected_spans = (
                [span_by_id[span_id] for span_id in evidence_ids]
                if cites and q else t["spans"]
            )
            selected_current = any(
                span.get("source_kind") == "current" for span in selected_spans
            )
            selected_historical = any(
                span.get("source_kind") == "historical" for span in selected_spans
            )
            # 2026-09-09: `selected_historical` above only checks the cited
            # span's real source_kind -- it does NOT verify this trajectory's
            # own search calls actually returned that id. `allowed_evidence_
            # ids` (parse_candidate_details, above) only checks the id exists
            # SOMEWHERE in the dialog's full historical universe, which a
            # model can satisfy by guessing a plausible mN number without
            # ever searching (confirmed: 35 real zero-search candidates in
            # one batch passed this far on a guessed id, all still caught
            # downstream by gate_A/gate_MH once their claimed content didn't
            # match reality -- a real but wasteful rollout drain, not a
            # correctness hole, since nothing bad was reaching `valid`).
            # Require genuine search provenance directly instead of relying
            # on gate_A to catch it after the fact: at least one cited
            # historical span's own mN label must appear inside a real
            # <information> result this trajectory actually received.
            selected_historical_searched = selected_historical
            if t["qtype"] == "multi_hop" and selected_historical:
                span_to_label = {span_id: mid for mid, span_id in labels.items()}
                returned_ids = extract_returned_information_ids(raw_responses[k])
                selected_historical_searched = any(
                    span.get("source_kind") == "historical"
                    and span_to_label.get(span["span_id"]) in returned_ids
                    for span in selected_spans
                )
            # Distance is a property of what the candidate CITED, not of the pool
            # it was offered. Taking it from the pool gave a same-session
            # composition the pool's nonzero distance, i.e. labelled it a
            # long-range retention probe in every distance-bucketed metric.
            distance_by_span = t["distance_by_span"]
            cited_distance = max(
                (distance_by_span.get(span["span_id"], 0) for span in selected_spans),
                default=0,
            )
            base = {
                "distance": cited_distance,
                "infeasible_qtypes": t["infeasible_qtypes"],
                "raw_response": raw_responses[k],
                "parsed_response": responses[k],
                "literal_plan_response": t.get("literal_plan_response"),
                "literal_plan_status": t.get("literal_plan_status"),
                "literal_formatter_status": t.get("literal_formatter_status"),
                "literal_plan": dict(t.get("literal_plan") or {}),
                "literal_composition_preflight": dict(
                    t.get("literal_composition_preflight") or {}
                ),
                "generation_architecture": t.get(
                    "generation_architecture", "one_shot"
                ),
                "stream_id": t["stream_id"],
                "window_id": t["window_id"],
                "composition_mode": t.get("composition_mode"),
                "evidence_bundle_id": t.get("evidence_bundle_id"),
                "evidence_bundle_metadata": dict(
                    t.get("evidence_bundle_metadata", {})
                ),
                "required_evidence_ids": list(t.get("required_evidence_ids", [])),
                "focus_span_ids": list(t.get("focus_span_ids") or []),
                "focus_adhered": focus_adherence(evidence_ids, t.get("focus_span_ids") or []),
                "selected_evidence_ids": evidence_ids,
                "source_spans": [dict(span) for span in selected_spans],
                "candidate_evidence_pool": [dict(span) for span in t["spans"]],
                "retrieved_memory_ids": list(t["retrieved_memory_ids"]),
                "retrieved_memory_candidate_count": t["retrieved_memory_candidate_count"],
                "retrieved_memory_global_limit": t["retrieved_memory_global_limit"],
                "retrieved_memory_global_ids": list(
                    t.get("retrieved_memory_global_ids", [])
                ),
                "retrieved_memory_global_candidate_count": int(
                    t.get("retrieved_memory_global_candidate_count", 0)
                ),
            }
            covers_required = set(t.get("required_evidence_ids", [])) <= set(evidence_ids)
            abstained = candidate_is_explicit_abstention(response_text)
            if (
                not q
                or not covers_required
                or (
                    t["qtype"] == "multi_hop"
                    and (not selected_current or not selected_historical_searched)
                )
            ):
                selection_stage = None
                if abstained:
                    selection_stage = "abstained_no_valid_question"
                elif q and not covers_required:
                    selection_stage = "coverage_target"
                elif q and t["qtype"] == "multi_hop" and not selected_current:
                    selection_stage = "cross_time_source_contract"
                elif q and t["qtype"] == "multi_hop" and not selected_historical:
                    selection_stage = "cross_time_source_contract"
                elif q and t["qtype"] == "multi_hop" and not selected_historical_searched:
                    # A cited id genuinely resolves to a historical span, but
                    # this trajectory's own <information> results never
                    # actually returned it -- a guessed/unsearched citation.
                    selection_stage = "unsearched_historical_citation"
                return k, None, {
                    # 2026-08-11: was hardcoded None/None regardless of
                    # whether a real question was actually parsed --
                    # Preserve real parsed text for curriculum-selection
                    # misses. They are not gate-quality rejections, so they
                    # use selection_stage rather than reject_stage.
                    "valid": False, "q": q, "a": a, "qtype": t["qtype"],
                    "reject_stage": "parse" if selection_stage is None else None,
                    "selection_stage": selection_stage,
                    "quality_rejected": selection_stage is None,
                    "relabeled": False, "gates": {}, **base,
                }
            rng = random.Random((t["seed"] + k) & 0x7FFFFFFF)
            spec = {
                "q": q, "a": a, "spans": selected_spans, "sessions": t["sessions"],
                "stream_id": t["stream_id"], "rng": rng, "qtype": t["qtype"],
                # Preserve the exact temporary label namespace that appeared
                # in the proposer prompt. The selected evidence subset has a
                # different salted map, so recomputing at gate time cannot
                # reliably detect labels leaked into the user-facing question.
                "candidate_labels": list(labels or []),
                "composition_mode": t.get("composition_mode"),
                "relation_kind": (
                    ",".join(
                        str(edge_plan.get("relation_kind", ""))
                        for edge_plan in (
                            (t.get("literal_plan") or {}).get("edge_literal_plans")
                            or [t.get("literal_plan") or {}]
                        )
                    )
                    if t["qtype"] == "multi_hop" else ""
                ),
                # Diagnostic only (e.g. the "comp" gate's proposed_relation
                # field) -- the actual gate_mh contract check in
                # _solver_verify_gates_abc validates each edge in
                # literal_plan["edge_literal_plans"] independently against
                # LITERAL_RELATION_KINDS, not this joined string.
                "base": base,
            }
            return k, spec, None

        parsed: Dict[int, dict] = {}
        invalid: Dict[int, dict] = {}
        for k in range(n):
            k2, spec, invalid_rec = parse(k)
            if spec is not None:
                parsed[k2] = spec
            else:
                invalid[k2] = invalid_rec

        # Batched, empirical, self-play alternative to gates A/B/C/MH's
        # per-candidate judge calls: ONE solver-generation pass covering
        # every parse-valid candidate's gate_A/B/C episode this step
        # (_solver_verify_gates_abc merges what were three sequential
        # passes into one batched Ray/SGLang round trip, 2026-08-07).
        # The active configuration requires self-verification. Per-candidate
        # memory failures are explicit reject records, and a generation
        # coverage gap raises in `_solver_verify_gates_abc`; neither condition
        # silently changes verification methods.
        _verify_timing = timing_raw if timing_raw is not None else {}
        self._verify_episode_counts = {}
        self._verify_candidate_counts = {"parsed": len(parsed)}
        _to_verify = dict(parsed)
        self._verify_candidate_counts["verified"] = len(_to_verify)
        (
            precomputed_gate_a,
            precomputed_gate_b,
            precomputed_gate_c,
            precomputed_gate_mh,
        ) = self._solver_verify_gates_staged(_to_verify, _verify_timing)

        def finish(k):
            spec = parsed[k]
            t_sessions = spec["sessions"]
            rec = gate_candidate(
                self.factory, t_sessions, spec["stream_id"], spec["q"], spec["a"],
                spec["spans"], spec["qtype"], spec["rng"], skip_dedup=True,
                enable_gate_mh=self.qprop_enable_gate_mh,
                gate_a_hard_reject=self.qprop_gate_a_hard_reject,
                gate_b_hard_reject=self.qprop_gate_b_hard_reject,
                gate_ab_joint_contradiction_hard_reject=(
                    self.qprop_gate_ab_joint_contradiction_hard_reject
                ),
                precomputed_gate_a=apply_answer_form_hard_reject(
                    precomputed_gate_a.get(k), spec["qtype"],
                    getattr(self, "qprop_answer_form_hard_reject_qtypes", ()),
                ),
                precomputed_gate_b=precomputed_gate_b.get(k),
                precomputed_gate_c=precomputed_gate_c.get(k),
                precomputed_gate_mh=precomputed_gate_mh.get(k),
                gate_c_hard_reject=getattr(
                    self, "qprop_gate_c_hard_reject", False
                ),
                candidate_labels=spec.get("candidate_labels"),
            )
            # The verifier batch is computed before sequential policy
            # decisions. Persist the complete counterfactual evidence even if
            # gate_candidate returns early at A/MH/B/C; otherwise an audit
            # cannot tell "not run" from "run and then discarded".
            rec["precomputed_verifier_outputs"] = {
                "A_grounding": precomputed_gate_a.get(k),
                "B_full_corpus_consistency": precomputed_gate_b.get(k),
                "C_no_memory_necessity": precomputed_gate_c.get(k),
                "MH_leave_one_out": precomputed_gate_mh.get(k),
            }
            rec["qtype"] = spec["qtype"]
            rec.update(spec["base"])
            return k, rec

        for k, rec in invalid.items():
            cands[k] = rec
        with ThreadPoolExecutor(max_workers=self.judge_workers) as ex:
            for k, rec in ex.map(finish, list(parsed.keys())):
                cands[k] = rec

        # 2026-09-15: cross-step novelty (comparing this step's candidates
        # against a buffer of every prior step's accepted questions) was
        # removed entirely here per explicit user direction -- over-
        # engineered, and the 4*s*(1-s) proposer reward already decays a
        # repeated EXACT question toward the global REINFORCE++ baseline as
        # the solver masters it. What real audit data actually showed was a
        # same-step problem (see the block below); every candidate gets a
        # neutral "not evaluated" D_novelty marker instead.
        for rec in cands:
            if rec["valid"]:
                rec.setdefault("gates", {})["D_novelty"] = {
                    "passed": True,
                    "disabled": True,
                    "reason": "cross_step_check_removed",
                }

        # Same-step paraphrase dedup. Deliberately safe despite same-batch
        # dedup's usual "corrupts GRPO credit via rollout order" risk (see
        # the removed cross-step block's own former docstring, which is why
        # that mechanism only ever compared against a FROZEN pre-batch
        # snapshot): the full pairwise duplicate graph here is computed in
        # one batched judge pass BEFORE any exclusion decision is made;
        # nothing depends on which candidate happens to be checked first.
        # Scoped to same-(dialog, evidence_ids) pairs only -- a mechanical,
        # zero-false-positive pre-filter (true
        # paraphrase duplicates cite the same underlying fact) that also
        # bounds the O(n^2) judge-call cost to the rare groups that actually
        # share evidence, instead of comparing every candidate in a dialog
        # against every other one.
        if self.qprop_same_step_semantic_dedup:
            by_evidence_group: Dict[Tuple[str, Tuple[str, ...]], List[int]] = (
                defaultdict(list)
            )
            for k in range(n):
                rec = cands[k]
                if not rec["valid"]:
                    continue
                sid = tasks[k]["stream_id"]
                ev = tuple(sorted(map(str, rec.get("selected_evidence_ids")
                                      or rec.get("evidence_ids") or [])))
                if not ev:
                    continue
                by_evidence_group[(sid, ev)].append(k)
            pair_checks: List[Tuple[Tuple[int, int], str, str, str]] = []
            for ks in by_evidence_group.values():
                if len(ks) < 2:
                    continue
                for a_idx in range(len(ks)):
                    for b_idx in range(a_idx + 1, len(ks)):
                        i, j = ks[a_idx], ks[b_idx]
                        pair_checks.append((
                            (i, j), cands[i]["q"], cands[j]["q"], cands[j]["a"],
                        ))
            # 2026-09-16: added after a real run showed zero gate_D
            # same-step rejections despite 226 real evidence-sharing groups
            # (including exact 4x-repeated questions) existing in its own
            # candidate pool -- this makes the mechanism's actual behavior
            # observable in every future run's logs instead of only being
            # inferable (unreliably) from JSONL absence after the fact.
            logger.info(
                "[same_step_semantic_dedup] evidence_groups_multi=%d "
                "pair_checks=%d",
                sum(1 for ks in by_evidence_group.values() if len(ks) >= 2),
                len(pair_checks),
            )
            if pair_checks:
                flagged_pairs = self._gate_d_semantic_duplicate_check(
                    pair_checks, timing_raw
                )
                logger.info(
                    "[same_step_semantic_dedup] flagged_pairs=%d",
                    len(flagged_pairs),
                )
                if flagged_pairs:
                    for members in cluster_duplicate_pairs(sorted(flagged_pairs)):
                        for k in members[1:]:
                            rec = cands[k]
                            rec["valid"] = False
                            rec["reject_stage"] = "gate_D"
                            rec.setdefault("gates", {})["D_novelty"] = {
                                "passed": False,
                                "reason": "same_step_semantic_duplicate",
                            }

        for rec in cands:
            rec.setdefault("selection_stage", None)
            rec["quality_rejected"] = bool(
                not rec["valid"] and rec.get("reject_stage") is not None
            )
        return cands

    def _compute_qproposer_rewards(
        self, prop_gen: DataProto, cands: List[dict],
        questions_per_mem: List[List[dict]], c: List[List[int]],
        acc: Dict[Tuple[int, int], List[float]],
        mem_records: Optional[List[dict]] = None,
        writer_extras: Optional[List[dict]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Reward valid, actionable questions for exposing solver difficulty.

        A proposal first has to be parseable and pass the configured gates. Only
        post-write memory-supported downstream branches define difficulty. Gate
        A remains diagnostic evidence: recycling its partial token F1 as reward
        would amplify the same wrong-date and incomplete-reference exploits
        observed in V68/V93, and would silently replace the deployed memory task
        with an oracle-evidence task.

        ``mem_records``/``writer_extras`` (optional, needed only when
        ``qprop_writer_gap_credit_enable``) unlock writer-gap credit: a
        question a MAJORITY of contract-valid writers dropped is currently
        fully excluded from the proposer gradient (see the flag's own
        comment at init for the full rationale and formula).
        """
        n = len(cands)
        # gather solver scores per live candidate (judge-passing branches
        # only); separately track candidates that reached a slot where the
        # judge said the current memory is insufficient (c=0) -- a real
        # coverage gap, not an unevaluated candidate.
        per_cand: Dict[int, List[float]] = {}
        gap_ks: set = set()
        # writer-gap credit bookkeeping: for every (writer, question) pair
        # that shares this candidate's _prop_k, record whether that writer
        # alternative was contract-valid/non-rejected and whether it
        # supported the question -- across ALL writer alternatives the
        # question was assigned to, not just the supporting ones (per_cand
        # above only sees the supporting subset).
        writer_occurrences: Dict[int, List[Tuple[bool, bool]]] = defaultdict(list)
        for i, qs in enumerate(questions_per_mem):
            writer_valid = None
            if mem_records is not None and i < len(mem_records):
                writer_valid = (
                    bool(mem_records[i].get("contract_valid", False))
                    and not bool(mem_records[i].get("transaction_rejected", False))
                )
            for j, q in enumerate(qs):
                k = q.get("_prop_k")
                if k is None:
                    continue
                if c[i][j] == 1:
                    per_cand.setdefault(k, []).extend(acc.get((i, j), []))
                else:
                    gap_ks.add(k)
                if writer_valid is not None:
                    writer_occurrences[k].append((c[i][j] == 1, writer_valid))

        def _writer_gap_stats(k: int) -> Tuple[Optional[float], str]:
            """(z, status) for candidate k. z is the supported fraction
            among contract-valid, non-transaction-rejected writer
            alternatives, or None if fewer than 2 such alternatives exist
            (inconclusive -- no gap credit paid either way)."""
            occ = writer_occurrences.get(k, [])
            valid_occ = [supported for supported, valid in occ if valid]
            if len(valid_occ) < 2:
                return None, "writer_comparison_inconclusive"
            return sum(valid_occ) / len(valid_occ), "computed"

        def _writer_gap_actionable(k: int, rec: dict) -> bool:
            """Whether this question's evidence was writer-visible before
            this step, so a support failure is attributable to the writer
            rather than an already-lost fact no writer this step could
            have repaired. single_hop AND temporal questions are grounded
            entirely in the current session's new turns (both "see the
            current session" per _propose_questions' own docstring) --
            always writer-visible, always actionable. Only multi_hop
            candidates can cite evidence from EARLIER sessions that Gate-A
            grounded against the raw session pool at proposal time, but
            which the writer itself only ever sees through its carried-
            forward pre-write MEMORY, never the raw historical transcript
            again -- if that evidence already fell out of the shared
            pre-write memory before this step, no writer alternative this
            step could have preserved or re-surfaced it, and a support
            failure isn't a writer failure. Fails closed (not actionable)
            whenever this can't be verified, per the user's explicit "the
            proposer can farm holes caused by the prefix" concern --
            under-granting credit is the safe direction, over-granting is
            the exploit.

            2026-09-04 bug fix: this used to test `grounded` (the first,
            rendered-TEXT return of writer_grounding_hint) for truthiness --
            truthy as soon as ANY one cited span matched anywhere, so a
            multi-hop question missing some but not all required evidence
            was wrongly treated as fully actionable. The real signal is the
            SECOND return, `missing` -- empty iff every required span is
            covered. Also previously only single_hop got the always-
            actionable fast path; temporal wrongly fell through to this
            check and was almost always misclassified as an inherited gap,
            since current-session evidence isn't yet IN the pre-write
            memory being checked against."""
            if rec.get("qtype") in ("single_hop", "temporal"):
                return True
            if writer_extras is None or self.qprop_n <= 0:
                return False
            dialog_idx = k // self.qprop_n
            base = dialog_idx * self.writer_n
            if base >= len(writer_extras):
                return False
            try:
                pre_write_entries = json.loads(writer_extras[base]["mk_entries"])
            except (KeyError, ValueError, TypeError):
                return False
            _, missing = writer_grounding_hint(
                pre_write_entries,
                rec.get("selected_evidence_ids") or [],
            )
            return not missing

        vals = torch.zeros(n, dtype=torch.float32)
        s_used, scored_vals, unused_valid, gap_used = [], [], [], []
        downstream_scored = []
        excluded_unverified, excluded_shadow_review = [], []
        excluded_curriculum = []
        abstained_scheduled = []
        multihop_no_search = []
        excluded_multistage = []
        excluded_gate_d_duplicate = []
        consistent_partial = []
        gap_credit_actionable, gap_credit_inherited, gap_credit_inconclusive = [], [], []
        support_fractions_valid_writers = []

        for k, rec in enumerate(cands):
            if rec.get("generation_architecture") == (
                "raw_session_literal_plan_then_format"
            ):
                # The final returned trajectory contains only the formatter
                # response, while the immutable answer/citations came from a
                # separate semantic-plan trajectory. Assigning the end-to-end
                # gate reward to either one alone would be false causal credit.
                # Multi-hop remains fully usable by writer and solver branches,
                # but is generation-only until a multi-trajectory objective is
                # explicitly implemented.
                scores = per_cand.get(k, [])
                rec["solver_success_rate"] = (
                    float(np.mean(scores)) if scores else None
                )
                if scores:
                    rec["solver_success_rate_source"] = (
                        "downstream_memory_diagnostic"
                    )
                rec["proposer_trainable"] = False
                rec["proposer_reward_reason"] = (
                    "excluded_multistage_credit_assignment"
                )
                excluded_multistage.append(k)
                continue
            if (
                not rec["valid"]
                and rec.get("qtype") == "multi_hop"
                and rec.get("generation_architecture") == "raw_session_multiturn_search"
                and getattr(self, "qprop_no_search_penalty", 0.0) != 0.0
                and not extract_returned_information_ids(str(rec.get("raw_response") or ""))
            ):
                vals[k] = self.qprop_no_search_penalty
                rec["proposer_trainable"] = True
                rec["proposer_reward_reason"] = "multihop_no_search"
                rec["solver_success_rate"] = None
                multihop_no_search.append(k)
                continue
            if not rec["valid"]:
                if rec.get("selection_stage") == "abstained_no_valid_question":
                    # 2026-09-19: every abstention reaching this branch was
                    # drawn from feasible_stage4_qtypes -- allocate_stage4_
                    # qtypes restricts the schedule to feasible types and is
                    # never substituted afterwards (see its own docstring:
                    # "there is no path where the realized qtype differs
                    # from the drawn one"), so an EARLIER version of this
                    # code that branched on `rec["qtype"] in
                    # rec["infeasible_qtypes"]` was dead: that condition
                    # cannot be true for a real candidate. Removed rather
                    # than kept as a defensive no-op, since "feasible" here
                    # is only a structural check (current/historical turns
                    # exist) and is deliberately NOT a claim that a real
                    # fact exists to ask about -- test_whole_session_
                    # proposer.py's test_temporal_without_an_obvious_time_
                    # phrase_remains_semantically_audited documents a
                    # feasible pool where abstaining is the semantically
                    # correct answer. So this is honestly "every scheduled
                    # abstention is trainable at the invalid-candidate
                    # floor" (see below), not a feasible/infeasible
                    # distinction.
                    #
                    # Previously excluded from every estimator -- earning
                    # nothing but ALSO costing nothing, which let an
                    # "abstain whenever unsure" strategy drift in for free
                    # (confirmed: Arm H's multi-hop share of these reached
                    # 64/64 candidates by step 20, i.e. complete collapse).
                    # Trainable puts it on equal footing with every other
                    # candidate in its group/batch: whenever even one real
                    # attempt in that group succeeds, this sits below the
                    # mean and receives a real negative advantage -- a
                    # downward gradient on abstention that crowds out real
                    # attempts.
                    #
                    # Reward is qprop_invalid_penalty, not a hardcoded 0.0:
                    # abstaining is prompt-sanctioned (not a rule violation
                    # the way malformed JSON or a hallucinated fact is), so
                    # it must never be punished HARDER than a genuine
                    # mistake -- but tying it to the same knob, rather than
                    # an independently hardcoded literal that merely
                    # happens to equal the current invalid_penalty default
                    # (0.0, see rl_config.yaml's m7.invalid_penalty), keeps
                    # that guarantee true even if invalid_penalty is later
                    # retuned away from 0.0. It can still over-punish a
                    # genuinely correct abstention in the same batch (no
                    # cheap way to tell those apart from here); accepted as
                    # the better failure mode against the collapse it
                    # fixes.
                    vals[k] = self.qprop_invalid_penalty
                    rec["proposer_trainable"] = True
                    rec["proposer_reward_reason"] = "abstained_scheduled"
                    rec["solver_success_rate"] = None
                    abstained_scheduled.append(k)
                    continue
                if rec.get("selection_stage") in {
                    "coverage_target", "coverage_current"
                }:
                    # Failure to satisfy a sampled curriculum allocation is not
                    # evidence that the emitted question is semantically bad.
                    # Quarantine it from the actor instead of turning an
                    # arbitrary target/slot choice into negative validity
                    # supervision.
                    rec["proposer_trainable"] = False
                    rec["proposer_reward_reason"] = (
                        "excluded_curriculum_allocation_miss:"
                        f"{rec['selection_stage']}"
                    )
                    rec["solver_success_rate"] = None
                    excluded_curriculum.append(k)
                    continue
                if rec.get("verification_inconclusive"):
                    # The verifier, not the proposer, violated its contract.
                    # Exclude this row from REINFORCE++; for GRPO it receives
                    # the scored group mean below so its advantage is neutral.
                    excluded_unverified.append(k)
                    rec["proposer_trainable"] = False
                    rec["proposer_reward_reason"] = (
                        "excluded_verification_inconclusive:"
                        f"{rec.get('verification_inconclusive_stage', 'unknown')}"
                    )
                    rec["solver_success_rate"] = None
                    continue
                if rec.get("reject_stage") == "gate_D":
                    # 2026-09-15: was the same flat qprop_invalid_penalty as
                    # every other gate rejection, per "no per-gate severity
                    # ranking to hand-pick" below -- corrected after explicit
                    # user challenge. That principle holds for gates testing
                    # something THIS generation could have controlled
                    # (malformed JSON, an unsupported answer, a wrong fact):
                    # reasoning harder on that one rollout could have avoided
                    # the mistake, so a flat penalty teaches something real.
                    # Gate D (cross-step novelty, exact-text or the semantic
                    # extension) is not that kind of gate: confirmed by
                    # reading every proposer prompt this session, no rollout
                    # ever sees what OTHER windows/prior steps already asked
                    # (prior_attempt_questions is explicitly same-round-retry
                    # only, see its own docstring). Four independent rollouts
                    # that happen to recognize the same good fact are not
                    # four decisions of differing quality -- whichever gets
                    # processed first passes purely by chance of ordering,
                    # and flatly punishing the other three with -1.0 teaches
                    # "recognizing this fact is bad" 3 times out of 4 for a
                    # judgment that was, in each individual rollout, exactly
                    # as sound as the one that got rewarded +1.0. That is
                    # noise, not a learnable lesson -- neutral exclusion
                    # (like verification_inconclusive above) is the
                    # principled treatment, not a punishment.
                    rec["proposer_trainable"] = False
                    rec["proposer_reward_reason"] = (
                        "excluded_gate_d_duplicate:"
                        f"{rec.get('gates', {}).get('D_novelty', {}).get('reason', 'unknown')}"
                    )
                    rec["solver_success_rate"] = None
                    excluded_gate_d_duplicate.append(k)
                    continue
                # One flat penalty for any invalid reason (parse failure or any
                # gate) -- no per-gate severity ranking to hand-pick.
                vals[k] = self.qprop_invalid_penalty
                rec["proposer_trainable"] = True
                _pf_penalty = getattr(self, "qprop_parse_failure_penalty", 0.0)
                if (
                    _pf_penalty != 0.0
                    and rec.get("reject_stage") == "parse"
                    and not _is_well_formed_abstention(rec.get("raw_response"))
                ):
                    # S2 (2026-09-21): multi-hop proposer collapsed to endless
                    # list loops -- 0/64 parse failures at step 1, 46/56 at step
                    # 30, 63/64 at step 50 -- at the SAME 0.0 reward as an honest
                    # gate rejection, so the collapse cost nothing. Any
                    # non-abstaining output that fails the strict output contract
                    # is a format violation, not an attempted-and-rejected
                    # question. In the first W/X/Y steps (2026-09-21) 84% of these
                    # were well-formed JSON with a broken citation list
                    # (duplicate ids, several current ids, ids search never
                    # returned); only ~8% were unterminated loops.
                    vals[k] = min(vals[k], _pf_penalty)
                    rec["proposer_reward_reason"] = "parse_failure_contract"
                    rec["solver_success_rate"] = None
                    continue
                if rec.get("selection_stage"):
                    rec["proposer_reward_reason"] = (
                        f"selection_excluded:{rec['selection_stage']}"
                    )
                else:
                    rec["proposer_reward_reason"] = (
                        f"invalid_or_rejected:{rec.get('reject_stage') or 'unknown'}"
                    )
                rec["solver_success_rate"] = None
                continue
            shadow_reasons = list(rec.get("shadow_review_reasons") or [])
            # 2026-09-29: recompute only for legacy records that never carried
            # the field. gate_candidate always sets it (possibly empty), and
            # re-deriving from the raw gate_b_shadow_failed flag here silently
            # re-quarantined every B verdict gate_candidate had released.
            if "shadow_review_reasons" not in rec:
                shadow_reasons = [
                    label for label, failed in (
                        ("A_grounding", rec.get("gate_a_shadow_failed", False)),
                        ("B_full_corpus", rec.get(
                            "gate_b_content_disagreement",
                            rec.get("gate_b_shadow_failed", False),
                        )),
                        ("C_no_memory", rec.get("gate_c_shadow_failed", False)),
                    )
                    if failed
                ]
            if shadow_reasons:
                # A soft verifier disagreement is neither an invalid candidate
                # nor safe proposer supervision. Keep any downstream outcome
                # as diagnostic evidence, but give this generation no actor
                # gradient until the disagreement is resolved.
                scores = per_cand.get(k, [])
                rec["solver_success_rate"] = (
                    float(np.mean(scores)) if scores else None
                )
                if scores:
                    rec["solver_success_rate_source"] = "downstream_memory_diagnostic"
                rec["proposer_trainable"] = False
                rec["proposer_reward_reason"] = (
                    "excluded_shadow_review:" + ",".join(shadow_reasons)
                )
                rec["shadow_review_reasons"] = shadow_reasons
                excluded_shadow_review.append(k)
                continue
            scores = per_cand.get(k, [])
            if not scores:
                if k in gap_ks and getattr(
                    self, "qprop_writer_gap_credit_enable", False
                ):
                    z, status = _writer_gap_stats(k)
                    if z is not None and _writer_gap_actionable(k, rec):
                        # d=0 here (no supporting branch to measure
                        # difficulty from); R = lambda*(1-z)*(1-0) = lambda
                        # when z=0 (all valid writers missed it), which is
                        # the only value z can take in this branch by
                        # construction (scores is empty).
                        lam = self.qprop_writer_gap_lambda
                        vals[k] = lam * (1.0 - z)
                        rec["proposer_trainable"] = True
                        rec["writer_gap_credit"] = True
                        rec["writer_support_fraction"] = z
                        rec["proposer_reward_reason"] = "writer_gap_credit_unsupported"
                        rec["solver_success_rate"] = None
                        gap_used.append(k)
                        gap_credit_actionable.append(k)
                        support_fractions_valid_writers.append(z)
                        continue
                    rec["writer_comparison_status"] = (
                        status if z is None else "inherited_prefix_gap"
                    )
                    if z is None:
                        gap_credit_inconclusive.append(k)
                    else:
                        gap_credit_inherited.append(k)
                elif k in gap_ks and getattr(self, "qprop_coverage_gap_enable", False):
                    # Experimental arm only: reached a slot, but the judge says
                    # memory is insufficient. The reference F1-only path below
                    # excludes this candidate.
                    vals[k] = self.qprop_coverage_gap_reward
                    rec["proposer_trainable"] = True
                    rec["coverage_gap"] = True
                    rec["proposer_reward_reason"] = "coverage_gap_ablation"
                    rec["solver_success_rate"] = None
                    gap_used.append(k)
                    continue
                # No empirical downstream solver score exists, and no gap
                # credit applies. Exclude rather than switching to a
                # different oracle-evidence task.
                unused_valid.append(k)
                rec["proposer_trainable"] = False
                rec["solver_success_rate"] = None
                continue
            else:
                rec["solver_success_rate_source"] = "downstream_memory"
                downstream_scored.append(k)
            # 2026-09-29: `s` used to be the mean lenient token-F1 over the
            # branches, which rewards a question every rollout gets HALF
            # right (form mismatch, a consistently wrong date, an incomplete
            # list) exactly like a genuinely 50/50 question. With
            # difficulty_success_threshold > 0 each branch is first judged
            # success/failure at that threshold, so only real disagreement
            # among rollouts/writers earns difficulty credit. The raw mean is
            # kept beside it for the dumps and for the consistent-partial
            # diagnostic (measured at the verification comparator regardless
            # of the configured mode, so a legacy run still reports how much
            # of its reward is the artifact).
            s_raw = float(np.mean(scores))
            success_threshold = float(
                getattr(self, "qprop_difficulty_success_threshold", 0.0) or 0.0
            )
            diagnostic_threshold = float(
                getattr(self, "qprop_verification_f1_threshold", 0.5) or 0.5
            )
            s_binarized_diag = float(np.mean([
                1.0 if float(score) >= diagnostic_threshold else 0.0
                for score in scores
            ]))
            if success_threshold > 0.0:
                s = float(np.mean([
                    1.0 if float(score) >= success_threshold else 0.0
                    for score in scores
                ]))
            else:
                s = s_raw
            rec["solver_success_rate"] = s
            rec["solver_success_rate_raw_f1"] = s_raw
            rec["solver_success_rate_binarized_diagnostic"] = s_binarized_diag
            rec["consistent_partial_match"] = bool(
                0.3 <= s_raw <= 0.7
                and (s_binarized_diag <= 0.05 or s_binarized_diag >= 0.95)
            )
            if rec["consistent_partial_match"]:
                consistent_partial.append(k)
            s_used.append(s)
            if self.qprop_reward_type == "one_minus_acc":
                # SSP's minimax reward vs the solver — well-posed here only over
                # judge-passing branches (never-passing questions earn 0, else
                # unstorable questions would farm maximum reward)
                difficulty = 1.0 - s
            else:
                difficulty = 4.0 * s * (1.0 - s)
            # Raw difficulty, no actionability floor: a trivially-easy-but-
            # supported question (s->1, difficulty->0) and a judge-unsupported
            # one (0.0 below) both correctly land near 0 -- neither tested the
            # solver's boundary, so they shouldn't be pulled apart by an
            # arbitrary bonus.
            scored_vals.append(difficulty)
            vals[k] = difficulty
            rec["proposer_trainable"] = True
            rec["proposer_reward_reason"] = "solver_difficulty"
            if getattr(self, "qprop_writer_gap_credit_enable", False):
                z, status = _writer_gap_stats(k)
                if z is not None and z < 1.0 and _writer_gap_actionable(k, rec):
                    # z=1 (all valid writers supported) leaves vals[k]==
                    # difficulty unchanged, so only compute/log when it can
                    # actually move the reward -- z<1 means at least one
                    # valid writer alternative missed a question this
                    # candidate's OWN best branch did support.
                    lam = self.qprop_writer_gap_lambda
                    vals[k] = difficulty + lam * (1.0 - z) * (1.0 - difficulty)
                    rec["writer_gap_credit"] = True
                    rec["writer_support_fraction"] = z
                    rec["proposer_reward_reason"] = "solver_difficulty_writer_gap_adjusted"
                    gap_credit_actionable.append(k)
                    support_fractions_valid_writers.append(z)
                elif z is None:
                    rec["writer_comparison_status"] = status
                    gap_credit_inconclusive.append(k)
                elif z < 1.0:
                    rec["writer_comparison_status"] = "inherited_prefix_gap"
                    gap_credit_inherited.append(k)
                else:
                    rec["writer_support_fraction"] = z
                    support_fractions_valid_writers.append(z)
        # valid candidates that never reached a solver slot did nothing wrong —
        # park them at the mean of scored candidates (≈ zero advantage) rather
        # than at 0, which would punish them below the REINFORCE++ baseline.
        # This neutral value is logging-only: these trajectories are excluded from
        # the proposer update, avoiding both cross-role blame and reward hacking.
        slotted = {q.get("_prop_k") for qs in questions_per_mem for q in qs}
        fill = float(np.mean(scored_vals)) if scored_vals else 0.0
        neutral_excluded = (
            excluded_unverified + excluded_shadow_review
            + excluded_curriculum + excluded_multistage
            + excluded_gate_d_duplicate
        )
        for k in unused_valid + neutral_excluded:
            vals[k] = fill
            if k in unused_valid:
                cands[k]["proposer_reward_reason"] = (
                    "excluded_memory_unsupported"
                    if k in slotted else "excluded_no_solver_slot"
                )

        # 2026-09-25: exact-duplicate reward split. This build's
        # reinforce_plus_plus (verl core_algos.py, confirmed by direct read)
        # whitens returns across the WHOLE batch with no index/uid grouping
        # at all, unlike reinforce_plus_plus_baseline or GRPO -- so N exact
        # copies of one dialog's question compete for exactly one solver
        # slot (select_unique_questions/select_diverse_questions dedup by
        # exact whitespace-normalized text only, no cap since 2026-09-08),
        # and the N-1 that lose the slot land here as
        # "excluded_no_solver_slot": proposer_trainable=False, zero
        # gradient, not negative. Nothing disincentivizes resampling an
        # already-good question instead of a new one. Measured this
        # session: unique proposal text among valid candidates fell from
        # 93% (step 1) to 49% (step 50) on the completed GSPO+sizepen run.
        # This is NOT the previously-rejected fuzzy-similarity gate
        # (2026-09-08/09-13 -- user: "i dont want jaccard or another as i
        # said"): it reuses the SAME exact-string match selection already
        # computes, the "genuinely mechanical/provable" carve-out that
        # decision itself allows. It is also NOT the previously-corrected
        # gate_D flat penalty (2026-09-15, reverted after "no per-gate
        # severity ranking to hand-pick"): every exact-text copy in a
        # dialog receives the IDENTICAL value (their shared reward divided
        # by copy count), so no single rollout is penalized below its
        # siblings -- it only removes the incentive to make the same good
        # choice 4 times instead of ranging once. Unconditional: the
        # collapse this fixes is confirmed, not a hypothesis, and this
        # project's standing practice (2026-09-25 user direction) is to
        # remove a confirmed-bad mechanism outright rather than leave it
        # reachable behind a flag that a future launch could silently
        # re-enable the old behavior through.
        qprop_n = getattr(self, "qprop_n", None) or 0
        if qprop_n > 0:
            dup_clusters: Dict[Tuple[int, str], List[int]] = {}
            for k, rec in enumerate(cands):
                if not rec.get("valid"):
                    continue
                key_text = " ".join(str(rec.get("question", "")).split())
                if not key_text:
                    continue
                dialog_idx = k // qprop_n
                dup_clusters.setdefault((dialog_idx, key_text), []).append(k)
            for members in dup_clusters.values():
                if len(members) < 2:
                    continue
                winners = [
                    k for k in members
                    if cands[k].get("proposer_trainable")
                    and cands[k].get("proposer_reward_reason")
                    != "excluded_no_solver_slot"
                ]
                losers = [
                    k for k in members
                    if cands[k].get("proposer_reward_reason")
                    == "excluded_no_solver_slot"
                ]
                if not winners or not losers:
                    continue
                total = float(sum(float(vals[k]) for k in winners))
                split_val = total / len(members)
                for k in members:
                    vals[k] = split_val
                    reason = cands[k].get("proposer_reward_reason", "")
                    cands[k]["proposer_reward_reason"] = (
                        f"{reason}+duplicate_reward_split:{len(members)}"
                    )
                    cands[k]["proposer_trainable"] = True

        reward_formula = (
            "1-s" if self.qprop_reward_type == "one_minus_acc" else "4*s*(1-s)"
        )
        for k, rec in enumerate(cands):
            rec["proposer_reward"] = float(vals[k])
            rec["proposer_reward_components"] = {
                "trainable": bool(rec.get("proposer_trainable", False)),
                "reason": rec.get("proposer_reward_reason", "unknown"),
                "valid": bool(rec.get("valid", False)),
                "reject_stage": rec.get("reject_stage"),
                "selection_stage": rec.get("selection_stage"),
                "quality_rejected": bool(rec.get("quality_rejected", False)),
                "reward_formula": reward_formula,
                "solver_success_rate": rec.get("solver_success_rate"),
                "solver_success_rate_raw_f1": rec.get("solver_success_rate_raw_f1"),
                "solver_success_rate_binarized_diagnostic": rec.get(
                    "solver_success_rate_binarized_diagnostic"
                ),
                "consistent_partial_match": bool(
                    rec.get("consistent_partial_match", False)
                ),
                "difficulty_success_threshold": float(
                    getattr(self, "qprop_difficulty_success_threshold", 0.0) or 0.0
                ),
                "solver_success_rate_source": rec.get("solver_success_rate_source"),
                "shadow_review_reasons": rec.get("shadow_review_reasons", []),
                "invalid_penalty": float(self.qprop_invalid_penalty),
                "coverage_gap_enabled": bool(self.qprop_coverage_gap_enable),
                "coverage_gap_reward": float(self.qprop_coverage_gap_reward),
                "writer_gap_credit_enabled": bool(
                    getattr(self, "qprop_writer_gap_credit_enable", False)
                ),
                "writer_gap_lambda": float(
                    getattr(self, "qprop_writer_gap_lambda", 0.5)
                ),
                "writer_support_fraction": rec.get("writer_support_fraction"),
                "writer_comparison_status": rec.get("writer_comparison_status"),
                "assigned_reward": float(vals[k]),
            }

        rejects = Counter(
            rec["reject_stage"] for rec in cands
            if not rec["valid"] and rec.get("reject_stage") is not None
        )
        selections = Counter(
            rec.get("selection_stage") for rec in cands
            if rec.get("selection_stage") is not None
        )
        metrics = {
            "qprop/valid_rate": float(np.mean([rec["valid"] for rec in cands])),
            "qprop/role_training_eligible_rate": float(np.mean([
                bool(rec.get("valid"))
                and bool(rec.get("eligible_for_role_training", False))
                for rec in cands
            ])),
            "qprop/review_required_count": sum(
                bool(rec.get("review_required", False)) for rec in cands
            ),
            "qprop/reward_mean": float(vals.mean()),
            # 2026-09-19: qprop/reward_mean above includes rows that never
            # got a real outcome (neutral-filled at the scored-candidate
            # mean, see `fill` below) and can read substantially higher than
            # what the actor actually experiences. This one restricts to
            # rows eligible for the update (proposer_trainable=True); note
            # qproposer_update_indices can still tail-trim a few of these
            # off the final batch for world_size divisibility, so "eligible"
            # is the accurate word, not "entered." A rising gap between the
            # two reward_mean variants is the honest signal that exclusions/
            # fills are doing the work, not real improvement.
            "qprop/reward_mean_trainable": (
                float(np.mean([
                    float(vals[k]) for k, rec in enumerate(cands)
                    if rec.get("proposer_trainable", False)
                ]))
                if any(rec.get("proposer_trainable", False) for rec in cands)
                else 0.0
            ),
            "qprop/abstained_scheduled_count": len(abstained_scheduled),
            "qprop/multihop_no_search_count": len(multihop_no_search),
            # 2026-09-29: the `s` the difficulty reward actually used, the raw
            # mean-F1 it used to use, and the share of scored questions that
            # are "consistently half-right" (every branch F1 in the middle,
            # none crossing the verification comparator) -- the artifact
            # difficulty_success_threshold removes from the reward.
            "qprop/difficulty_success_threshold": float(
                getattr(self, "qprop_difficulty_success_threshold", 0.0) or 0.0
            ),
            "qprop/success_rate_raw_f1_mean": _mean_or_zero([
                float(cands[k]["solver_success_rate_raw_f1"])
                for k in downstream_scored
            ]),
            "qprop/consistent_partial_share": (
                len(consistent_partial) / len(downstream_scored)
                if downstream_scored else 0.0
            ),
            "qprop/selection_excluded_coverage_target": selections.get(
                "coverage_target", 0
            ),
            "qprop/selection_excluded_coverage_current": selections.get(
                "coverage_current", 0
            ),
            "qprop/verification_rollout_n": float(
                getattr(self, "verification_rollout_n", 1)
            ),
            "qprop/verification_temperature": float(
                getattr(self, "verification_temperature", 0.0)
            ),
            "qprop/memory_unsupported": sum(k in slotted for k in unused_valid),
            "qprop/valid_unslotted": sum(k not in slotted for k in unused_valid),
            "qprop/coverage_gap_count": len(gap_used),
            "qprop/verification_inconclusive_count": len(
                excluded_unverified
            ),
            "qprop/shadow_review_excluded_count": len(excluded_shadow_review),
            "qprop/curriculum_allocation_excluded_count": len(
                excluded_curriculum
            ),
            "qprop/multistage_credit_excluded_count": len(excluded_multistage),
            "qprop/coverage_gap_frac": len(gap_used) / max(1, n),
            "qprop/coverage_gap_reward_mean": self.qprop_coverage_gap_reward if gap_used else 0.0,
            "qprop/reject_parse": rejects.get("parse", 0),
            "qprop/reject_gate_A": rejects.get("gate_A", 0),
            "qprop/reject_gate_Q": rejects.get("gate_Q", 0),
            "qprop/reject_gate_B": rejects.get("gate_B", 0),
            "qprop/reject_gate_MH": rejects.get("gate_MH", 0),
            "qprop/reject_gate_T": rejects.get("gate_T", 0),
            "qprop/reject_gate_C": rejects.get("gate_C", 0),
            "qprop/reject_gate_D": rejects.get("gate_D", 0),
            "qprop/reject_gate_AB_contradiction": rejects.get(
                "gate_AB_contradiction", 0
            ),
            "qprop/reject_gate_error": rejects.get("gate_error", 0),
            "qprop/reject_gate_format": rejects.get("gate_format", 0),
            "qprop/relabeled": sum(1 for rec in cands if rec.get("relabeled")),
            # 2026-09-09: replaces three metrics left over from the deleted
            # search-plan-then-format architecture that no longer measure
            # anything real under the live multi-turn search unification --
            # multihop_retrieved_selected_mean read `retrieved_memory_ids`,
            # which nothing populates anymore (always 0); multihop_global_
            # cap_hit_frac compared the ever-growing raw historical-turn pool
            # against `global_retrieval_topk` (a static legacy dense-retriever
            # audit constant, rl_config.yaml's own comment: "does not enlarge
            # a generation bundle"), so it saturated near 1 as soon as any
            # stream was a couple of sessions deep and never meant anything.
            # `multihop_historical_pool_size_mean` (kept, renamed from
            # multihop_retrieved_candidates_mean) is the one real quantity
            # here: how many historical turns were actually searchable this
            # dialog. `multihop_search_count_mean`/`multihop_search_zero_frac`
            # mirror `solver_search_count_mean` -- counting real `<information>`
            # tool round-trips in the raw trajectory, not a config constant --
            # and `multihop_cited_historical_frac`/`multihop_cited_both_frac`
            # read the candidate's actually-selected spans (`source_spans`,
            # populated for every candidate via evidence_ids resolved through
            # multihop_label_map) to report whether a genuine cross-time
            # citation was made, independent of whether the candidate later
            # passed the gates.
            "qprop/multihop_historical_pool_size_mean": float(np.mean([
                rec.get("retrieved_memory_candidate_count", 0) for rec in cands
                if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            # 2026-09-11: was counting the literal substring "<information>"
            # anywhere in the decoded raw_response -- an external review
            # caught that the model's own <think> reasoning routinely
            # discusses the word/tag "<information>" even on trajectories
            # that never actually called the tool, inflating this count and
            # deflating the reported zero-search fraction versus reality
            # (verified directly: independently recomputing via real
            # <search>...</search> tag-PAIR matching on v25a+v25b, n=240,
            # gave 58/150/32 for 0/1/2 real search calls -- exactly matching
            # the review's own from-scratch count). Counting matched
            # `<search>...</search>` pairs instead is immune to this: a
            # genuine tool round-trip is the only thing that produces a
            # complete pair, whereas prose mentioning either tag by name
            # essentially never happens to close it. See program.md
            # 2026-09-11.
            "qprop/multihop_search_count_mean": float(np.mean([
                len(re.findall(r"<search>.*?</search>", str(rec.get("raw_response", "")), re.S))
                for rec in cands if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/multihop_search_zero_frac": float(np.mean([
                len(re.findall(r"<search>.*?</search>", str(rec.get("raw_response", "")), re.S)) == 0
                for rec in cands if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/multihop_cited_historical_frac": float(np.mean([
                any(
                    span.get("source_kind") == "historical"
                    for span in rec.get("source_spans", [])
                )
                for rec in cands if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/multihop_cited_both_frac": float(np.mean([
                any(
                    span.get("source_kind") == "current"
                    for span in rec.get("source_spans", [])
                )
                and any(
                    span.get("source_kind") == "historical"
                    for span in rec.get("source_spans", [])
                )
                for rec in cands if rec.get("qtype") == "multi_hop"
            ])) if any(rec.get("qtype") == "multi_hop" for rec in cands) else 0.0,
            "qprop/success_rate_mean": float(np.mean(s_used)) if s_used else 0.0,
            "qprop/success_rate_std": float(np.std(s_used)) if s_used else 0.0,
            "qprop/solver_zero_on_scored_frac": float(np.mean([
                s <= 0.0 for s in s_used
            ])) if s_used else 0.0,
            "qprop/reward_ge_0_8_on_scored_frac": float(np.mean([
                reward >= 0.8 for reward in scored_vals
            ])) if scored_vals else 0.0,
            "qprop/speech_act_wording_on_scored_frac": _mean_or_zero([
                bool(re.search(
                    r"\bwhat\b.{0,100}\b(?:said|mention(?:ed)?|shared|discuss(?:ed)?|told|asked|promised)\b",
                    str(cands[k].get("q", "")), re.I,
                ))
                for k, rec in enumerate(cands)
                if rec.get("proposer_reward_reason") == "solver_difficulty"
            ]),
            "qprop/n_scored": len(s_used),
            "qprop/n_scored_downstream_memory": len(downstream_scored),
            "qprop/scored_frac": len(s_used) / max(1, n),
            "qprop/reward_on_scored": float(np.mean(scored_vals)) if scored_vals else 0.0,
            "qprop/actionable_valid_frac": len(s_used) / max(
                1, sum(bool(rec["valid"]) for rec in cands)
            ),
        }
        # 2026-09-09: replaces the multihop_literal_* block, which filtered on
        # generation_architecture == "raw_session_literal_plan_then_format" --
        # the tag the deleted 2-phase search-plan-then-format path used. Every
        # multi_hop row is tagged "raw_session_multiturn_search" now (see
        # _propose_questions), so that filter could never match and the whole
        # block always reported zeros. `multihop_gated` uses a non-empty
        # `gates` dict instead, which gate_candidate populates for any
        # candidate that reached real gate evaluation (parse/cross-time-
        # source-contract rejects get `"gates": {}` explicitly) -- an
        # architecture-agnostic way to ask "did this one actually get judged,"
        # and `multihop_active_gate_clean_rate` reports the same "clean
        # through every currently-hard-reject-enabled gate" signal the old
        # block intended, just against real current candidates.
        multihop_gated = [
            rec for rec in cands
            if rec.get("qtype") == "multi_hop" and rec.get("gates")
        ]
        multihop_active_gate_clean = []
        for rec in multihop_gated:
            gates = rec.get("gates", {})
            gate_mh = gates.get("MH_necessity", {})
            mh_clean = (
                gate_mh.get("passed") is True
                if getattr(self, "qprop_enable_gate_mh", False)
                else True
            )
            multihop_active_gate_clean.append(bool(
                rec.get("valid")
                and gates.get("A_grounding", {}).get("passed") is True
                and gates.get("B_uniqueness", {}).get("passed") is True
                and gates.get("C_memory_necessity", {}).get("passed") is True
                and mh_clean
            ))
        metrics["qprop/multihop_reached_gates_count"] = len(multihop_gated)
        metrics["qprop/multihop_active_gate_clean_rate"] = (
            float(np.mean(multihop_active_gate_clean))
            if multihop_active_gate_clean else 0.0
        )
        metrics["qprop/multihop_gate_mh_enabled"] = float(
            getattr(self, "qprop_enable_gate_mh", False)
        )
        for stage in (
            "parse", "gate_Q", "gate_A", "gate_MH", "gate_B", "gate_T",
            "gate_C", "gate_D", "gate_AB_contradiction", "gate_error", "gate_format",
        ):
            metrics[f"qprop/reject_{stage}_rate"] = rejects.get(stage, 0) / max(1, n)
        for stage in ("coverage_target", "coverage_current"):
            metrics[f"qprop/selection_excluded_{stage}_rate"] = (
                selections.get(stage, 0) / max(1, n)
            )
        # Verification coverage. gate_A is either the CURRENT solver policy
        # empirically attempting the question or a frozen judge's opinion, and
        # the switch between them happens silently on any infra hiccup. Anything
        # below 1.0 here (with solver verification enabled) means part of the
        # step was gated by opinion instead of measurement.
        reached_gate_a = [rec for rec in cands if rec.get("gate_a_source")]
        metrics["qprop/reached_gate_a"] = len(reached_gate_a)
        for _label, _n in sorted(getattr(self, "_verify_episode_counts", {}).items()):
            metrics[f"qprop/verify_episodes_{_label}"] = float(_n)
        for _name, _n in sorted(getattr(self, "_verify_candidate_counts", {}).items()):
            metrics[f"qprop/verify_candidates_{_name}"] = float(_n)
        metrics["qprop/solver_verified_frac"] = float(np.mean([
            rec["gate_a_source"] == "solver_verification" for rec in reached_gate_a
        ])) if reached_gate_a else 0.0
        verified_gate_a = [
            rec for rec in reached_gate_a if rec["gate_a_source"] == "solver_verification"
        ]
        gate_a_f1s = [
            rec["gates"]["A_grounding"]["empirical_f1"] for rec in verified_gate_a
            if "empirical_f1" in rec["gates"]["A_grounding"]
        ]
        metrics["qprop/gate_a_empirical_f1_mean"] = (
            float(np.mean(gate_a_f1s)) if gate_a_f1s else 0.0
        )
        gate_a_support = [
            rec["gates"]["A_grounding"]["empirical_candidate_support_score"]
            for rec in verified_gate_a
            if "empirical_candidate_support_score" in rec["gates"]["A_grounding"]
        ]
        metrics["qprop/gate_a_candidate_support_mean"] = (
            float(np.mean(gate_a_support)) if gate_a_support else 0.0
        )
        metrics["qprop/gate_a_hard_reject_enabled"] = float(
            getattr(self, "qprop_gate_a_hard_reject", False)
        )
        gate_a_passed = [
            rec["gates"]["A_grounding"].get("passed")
            for rec in reached_gate_a
            if rec["gates"]["A_grounding"].get("passed") is not None
        ]
        metrics["qprop/gate_a_conclusive_frac_at_gate"] = (
            float(len(gate_a_passed) / len(reached_gate_a))
            if reached_gate_a else 0.0
        )
        metrics["qprop/gate_a_shadow_fail_rate_at_gate"] = (
            float(np.mean([not passed for passed in gate_a_passed]))
            if gate_a_passed else 0.0
        )
        metrics["qprop/gate_a_pass_rate_at_gate"] = (
            float(np.mean(gate_a_passed)) if gate_a_passed else 0.0
        )
        reached_gate_b = [rec for rec in cands if rec.get("gate_b_source")]
        metrics["qprop/gate_b_hard_reject_enabled"] = float(
            getattr(self, "qprop_gate_b_hard_reject", False)
        )
        metrics["qprop/gate_b_shadow_fail_rate_at_gate"] = float(np.mean([
            bool(rec.get("gate_b_shadow_failed")) for rec in reached_gate_b
        ])) if reached_gate_b else 0.0
        for gate_name, records, gate_key in (
            ("a", reached_gate_a, "A_grounding"),
            ("b", reached_gate_b, "B_uniqueness"),
        ):
            verdicts = [
                rec.get("gates", {}).get(gate_key, {}).get("candidate_verdict")
                for rec in records
                if rec.get("gates", {}).get(gate_key, {}).get("verification_mode")
                in {
                    "candidate_correctness_direct_information",
                    "candidate_hidden_quality_plus_semantic_equivalence",
                    "candidate_hidden_quality_plus_direct_support",
                    "candidate_hidden_answer_plus_direct_support",
                }
            ]
            for verdict in ("correct", "incorrect", "inconclusive"):
                metrics[f"qprop/gate_{gate_name}_candidate_{verdict}_rate"] = (
                    float(np.mean([value == verdict for value in verdicts]))
                    if verdicts else 0.0
                )
        metrics["qprop/gate_ab_joint_contradiction_hard_reject_enabled"] = float(
            getattr(self, "qprop_gate_ab_joint_contradiction_hard_reject", False)
        )
        metrics["qprop/gate_ab_joint_contradiction_rate_at_gate"] = float(np.mean([
            bool(rec.get("gate_ab_joint_contradiction")) for rec in reached_gate_b
        ])) if reached_gate_b else 0.0

        reached_mh = [rec for rec in cands if rec.get("gate_mh_source")]
        metrics["qprop/reached_gate_mh"] = len(reached_mh)
        metrics["qprop/gate_mh_verified_frac"] = float(np.mean([
            rec["gate_mh_source"] == "solver_verification" for rec in reached_mh
        ])) if reached_mh else 0.0
        gate_mh_passed = [
            rec.get("gates", {}).get("MH_necessity", {}).get("passed")
            for rec in reached_mh
            if rec.get("gates", {}).get("MH_necessity", {}).get("passed")
            is not None
        ]
        metrics["qprop/gate_mh_conclusive_frac_at_gate"] = (
            float(len(gate_mh_passed) / len(reached_mh)) if reached_mh else 0.0
        )
        metrics["qprop/gate_mh_pass_rate_at_gate"] = (
            float(np.mean(gate_mh_passed)) if gate_mh_passed else 0.0
        )

        # Same coverage + empirical-behavior visibility for gates B/C
        # (2026-08-07, self-play as of this cycle -- see program.md's
        # "External LLM judge removed" entry). *_verified_frac tracks
        # whether the empirical mechanism actually ran (vs a configured
        # judge, or nothing if the candidate never reached that gate);
        # *_empirical_f1_mean and *_pass_rate_at_gate show HOW the solver
        # is actually doing on each check, not just the aggregate
        # reject_gate_*_rate (which is diluted by candidates that never
        # reached that gate at all) -- the concrete "does it really work"
        # signal a binary pass rate alone can't show.
        for label, key, gate_key in (
            ("b", "gate_b_source", "B_uniqueness"),
            ("c", "gate_c_source", "C_memory_necessity"),
        ):
            reached = [rec for rec in cands if rec.get(key)]
            verified = [rec for rec in reached if rec[key] == "solver_verification"]
            metrics[f"qprop/reached_gate_{label}"] = len(reached)
            metrics[f"qprop/gate_{label}_verified_frac"] = (
                float(len(verified) / len(reached)) if reached else 0.0
            )
            f1s = [
                rec["gates"][gate_key]["empirical_f1"] for rec in verified
                if "empirical_f1" in rec["gates"][gate_key]
            ]
            metrics[f"qprop/gate_{label}_empirical_f1_mean"] = (
                float(np.mean(f1s)) if f1s else 0.0
            )
            passed = [
                rec["gates"][gate_key].get("passed") for rec in verified
                if rec["gates"][gate_key].get("passed") is not None
            ]
            metrics[f"qprop/gate_{label}_conclusive_frac_at_gate"] = (
                float(len(passed) / len(verified)) if verified else 0.0
            )
            metrics[f"qprop/gate_{label}_pass_rate_at_gate"] = (
                float(np.mean(passed)) if passed else 0.0
            )

        # Curriculum realization. The qtype draw is renormalized over the types
        # an episode can actually support, so the realized type always equals the
        # drawn one -- there is no degrade to count. What CAN silently distort the
        # curriculum is infeasibility: a window with no event-time turn cannot
        # carry temporal at all, and temporal's quota weight is redistributed
        # over the other types. Without this pair of metrics that shows up only
        # as another type's inflated share.
        for qtype in sorted(self.stage4_quota):
            metrics[f"qprop/realized_frac_{qtype}"] = float(np.mean([
                rec.get("qtype") == qtype for rec in cands
            ])) if cands else 0.0
            metrics[f"qprop/infeasible_frac_{qtype}"] = float(np.mean([
                qtype in (rec.get("infeasible_qtypes") or []) for rec in cands
            ])) if cands else 0.0
        metrics.update(getattr(self, "_last_graph_prepass_metrics", {}))
        for qtype in sorted({rec.get("qtype", "unknown") for rec in cands}):
            subset = [rec for rec in cands if rec.get("qtype", "unknown") == qtype]
            metrics[f"qprop/valid_rate_{qtype}"] = float(np.mean([
                rec["valid"] for rec in subset
            ]))
            # Per-qtype proposer reward, same two views as the aggregate
            # qprop/reward_mean(_trainable) above, so a weak qtype's learning
            # signal is visible on its own.
            qtype_vals = [
                float(vals[k]) for k, rec in enumerate(cands)
                if rec.get("qtype", "unknown") == qtype
            ]
            qtype_trainable_vals = [
                float(vals[k]) for k, rec in enumerate(cands)
                if rec.get("qtype", "unknown") == qtype
                and rec.get("proposer_trainable", False)
            ]
            metrics[f"qprop/reward_mean_{qtype}"] = float(np.mean(qtype_vals))
            metrics[f"qprop/reward_mean_trainable_{qtype}"] = (
                float(np.mean(qtype_trainable_vals)) if qtype_trainable_vals else 0.0
            )
            metrics[f"qprop/n_{qtype}"] = float(len(subset))
            # gate_Q is the dominant rejection reason overall; break it down by
            # qtype specifically to test whether it's disproportionately
            # rejecting multi_hop's "genuine composition vs two
            # questions stapled together" distinction (a subtle 3-vote LLM
            # judgment call) versus rejecting uniformly across qtypes for a
            # more generic vagueness/lexical-anchor reason. Not previously
            # visible -- reject_gate_Q_rate was only logged in aggregate.
            metrics[f"qprop/reject_gate_Q_rate_{qtype}"] = float(np.mean([
                rec.get("reject_stage") == "gate_Q" for rec in subset
            ]))

        metrics["qprop/writer_gap_credit_enabled"] = float(
            getattr(self, "qprop_writer_gap_credit_enable", False)
        )
        metrics["qprop/actionable_writer_gap"] = len(gap_credit_actionable)
        metrics["qprop/inherited_prefix_gap"] = len(gap_credit_inherited)
        metrics["qprop/writer_comparison_inconclusive"] = len(
            gap_credit_inconclusive
        )
        metrics["qprop/support_fraction_valid_writers"] = (
            float(np.mean(support_fractions_valid_writers))
            if support_fractions_valid_writers else 0.0
        )
        # 0..writer_n support histogram: among candidates with >=1
        # contract-valid, non-rejected writer alternative, how many of
        # those valid alternatives supported the question. Diagnostic
        # only -- logged regardless of qprop_writer_gap_credit_enable.
        writer_n = getattr(self, "writer_n", 0)
        support_histogram: Dict[int, int] = defaultdict(int)
        for k in range(n):
            valid_occ = [
                supported for supported, valid in writer_occurrences.get(k, [])
                if valid
            ]
            if valid_occ:
                support_histogram[sum(valid_occ)] += 1
        n_with_support_data = sum(support_histogram.values())
        for level in range(0, writer_n + 1):
            metrics[f"qprop/support_histogram_{level}_of_{writer_n}"] = (
                support_histogram.get(level, 0) / max(1, n_with_support_data)
            )
        return self._place_last_token(vals, prop_gen), metrics
