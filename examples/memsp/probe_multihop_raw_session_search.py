#!/usr/bin/env python3
"""Inference-only dual-store multi-hop proposer experiment.

Question generation searches an immutable, leakage-safe index of exact raw
historical turns.  It never searches writer-produced memory summaries.  After
generation, the saved V93 prefix-refresh states are used only to diagnose
whether each cited raw fact survived into learned memory.  No Ray worker,
optimizer, PPO update, writer generation, or memory-server mutation is run.

The proposer interaction is deliberately multi-stage:

1. inspect the current raw session and emit targeted historical queries;
2. inspect exact raw search hits and either compose, refine once, or abstain;
3. after one refinement, compose or abstain.

Native model reasoning may occur inside each request, but only the final JSON
contract is parsed and passed between stages.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.audit_stage4_generation_architecture import (  # noqa: E402
    DEFAULT_PREFIX,
    DEFAULT_SESSIONS,
    bm25_search_results,
    load_sessions,
    reconstruct_prefix_states,
)
from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    apply_gate_a,
    apply_gate_mh,
    call_chat,
    quality_prompt,
    stable_seed,
    support_prompt,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
)
from quarl.memsp.scoring import extract_answer  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    _parse_candidate_verdict,
    strip_leading_think,
)


SEARCH_SYSTEM = (
    "You are an evidence-search planner. Inspect only literal facts in the "
    "current raw session and formulate focused searches over earlier raw sessions."
)

SEARCH_TEMPLATE = """Inspect the CURRENT SESSION below. Select up to three concrete, answer-bearing
current facts that might have a meaningful earlier counterpart: the same named person plus the same
specific activity, event, object, place, role, project, or attribute. For each fact, write one short
historical search query using the person's name and distinctive literal keywords.

You are NOT being asked to inspect or predict the earlier results in this stage. A separate search
tool will execute your query after you return JSON. Your only job now is to select current anchors
and serialize search queries. Do not propose a final question yet. Do not search for generic themes such as support, positivity,
kindness, impact, or memories. A greeting, question, acknowledgement, generic praise, and a photo
caption with no stated participant action are not answer-bearing facts. It is valid to return no
searches when this current session has no useful anchor.

CURRENT SESSION:
{current}

Valid current labels: {valid_labels}

Return exactly one JSON object:
{{"searches":[{{"current_evidence_ids":["C1"],"current_fact":"short literal fact",
"query":"person plus distinctive event keywords"}}]}}

Use only valid C-labels. Emit at most three searches and no other fields."""


DECIDE_SYSTEM = (
    "You construct grounded cross-time questions from exact raw evidence. "
    "Abstain when retrieval did not find one coherent information need."
)

DECIDE_TEMPLATE = """Inspect the exact CURRENT and HISTORICAL raw turns below. They came from a
search over earlier raw sessions, not from learned memory summaries.

A valid cross-time multi-hop question must request at least one literal answer component supplied
only by current evidence and at least one supplied only by historical evidence. Both components
must form one natural information need about the same named subject and the same concrete activity,
event, object, place, role, project, attribute, or explicitly stated category.

Do not staple independent facts together. Do not invent change, cause, inspiration, influence,
motivation, or coreference. A shared broad word or emotional theme is insufficient. A photo caption
states only visible content. Each cited turn must directly state part of the answer. Repetition of
the same complete fact is single-hop corroboration, not multi-hop.

CURRENT RAW EVIDENCE:
{current}

RETRIEVED HISTORICAL RAW EVIDENCE:
{historical}

Valid evidence labels: {valid_labels}

{decision_options}

For composition, return exactly:
{{"decision":"compose","question":"...","answer":"short complete answer",
"evidence_ids":["E...","E..."]}}

For abstention, return exactly:
{{"decision":"abstain","reason":"short evidence-specific reason"}}

The answer must be under 120 characters and answer every requested slot. Never mention evidence,
labels, sessions, turns, retrieval, or conversations in the question or answer."""


INITIAL_OPTIONS = """Choose exactly one action:
- COMPOSE when the shown evidence already supports a valid question;
- SEARCH_AGAIN only when you can name a concrete missing earlier fact and issue a genuinely
  different focused query likely to retrieve it; or
- ABSTAIN when no coherent relationship exists.

For refinement, return exactly:
{"decision":"search_again","query":"person plus distinctive event keywords",
"missing_fact":"the concrete earlier fact needed","reason":"why the current hits are insufficient"}"""

FINAL_OPTIONS = """Choose exactly one action: COMPOSE or ABSTAIN. The single refinement budget has
already been used; do not request another search."""


def render_current_for_search(current: list[dict]) -> tuple[str, dict[str, str]]:
    label_map = {
        f"C{index}": str(span["span_id"])
        for index, span in enumerate(current, 1)
    }
    by_id = {span_id: label for label, span_id in label_map.items()}
    lines = [
        f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}] "
        f"{span.get('text', '')}"
        for span in current
    ]
    return "\n".join(lines), label_map


def search_prompt(current: list[dict]) -> list[dict]:
    rendered, labels = render_current_for_search(current)
    return [
        {"role": "system", "content": SEARCH_SYSTEM},
        {"role": "user", "content": SEARCH_TEMPLATE.format(
            current=rendered,
            valid_labels=", ".join(labels),
        )},
    ]


def parse_search_plan(raw: str, current: list[dict]) -> tuple[str, list[dict]]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_search_json", []
    if not isinstance(obj, dict) or set(obj) != {"searches"}:
        return "invalid_search_schema", []
    searches = obj.get("searches")
    if not isinstance(searches, list) or len(searches) > 3:
        return "invalid_search_schema", []
    _, labels = render_current_for_search(current)
    cleaned = []
    for item in searches:
        if not isinstance(item, dict) or set(item) != {
            "current_evidence_ids", "current_fact", "query"
        }:
            return "invalid_search_schema", []
        cited = item.get("current_evidence_ids")
        fact = item.get("current_fact")
        query = item.get("query")
        if (
            not isinstance(cited, list) or not cited
            or any(not isinstance(label, str) for label in cited)
            or not set(cited) <= set(labels)
            or not isinstance(fact, str) or not fact.strip()
            or not isinstance(query, str) or len(query.split()) < 2
        ):
            return "invalid_search_content", []
        cleaned.append({
            "current_evidence_ids": cited,
            "current_span_ids": [labels[label] for label in cited],
            "current_fact": fact.strip(),
            "query": query.strip(),
        })
    return ("no_searches" if not cleaned else "search_planned"), cleaned


def raw_turn_entries(historical: list[dict]) -> list[dict]:
    """Adapt exact raw turns to the existing deterministic BM25 audit helper."""
    return [
        {
            "id": str(span["span_id"]),
            "fact": str(span.get("text", "")),
            "source_sessions": [],
            "source_span_ids": [str(span["span_id"])],
            "history": [],
        }
        for span in historical
    ]


def search_raw_turns(
    historical: list[dict], queries: list[str], *, topk: int, limit: int,
) -> tuple[list[dict], list[list[dict]]]:
    """Rank-interleave per-query raw-turn hits and preserve exact provenance."""
    if not historical or not queries:
        return [], [[] for _ in queries]
    entries = raw_turn_entries(historical)
    results = bm25_search_results(entries, queries, topk)
    by_id = {str(span["span_id"]): span for span in historical}
    selected, seen = [], set()
    max_rank = max((len(hits) for hits in results), default=0)
    for rank in range(max_rank):
        for hits in results:
            if rank >= len(hits):
                continue
            span_id = str(hits[rank]["document"]["id"])
            if span_id in seen or span_id not in by_id:
                continue
            seen.add(span_id)
            selected.append(dict(by_id[span_id]))
            if len(selected) >= limit:
                return selected, results
    return selected, results


def render_decision_evidence(
    current: list[dict], historical: list[dict], *, allow_refinement: bool,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    spans = [dict(span) for span in current] + [dict(span) for span in historical]
    labels = evidence_label_map(spans)
    by_id = {span_id: label for label, span_id in labels.items()}

    def render(source: str) -> str:
        lines = []
        for span in spans:
            if span.get("source_kind") != source:
                continue
            lines.append(
                f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}] "
                f"{span.get('text', '')}"
            )
        return "\n".join(lines) or "(none)"

    prompt = [
        {"role": "system", "content": DECIDE_SYSTEM},
        {"role": "user", "content": DECIDE_TEMPLATE.format(
            current=render("current"),
            historical=render("historical"),
            valid_labels=", ".join(labels),
            decision_options=INITIAL_OPTIONS if allow_refinement else FINAL_OPTIONS,
        )},
    ]
    return prompt, spans, labels


def parse_decision(
    raw: str,
    spans: list[dict],
    labels: dict[str, str],
    *,
    allow_refinement: bool,
) -> tuple[str, dict[str, Any]]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "invalid_decision_json", {}
    if not isinstance(obj, dict):
        return "invalid_decision_schema", {}
    decision = obj.get("decision")
    if decision == "abstain":
        if set(obj) != {"decision", "reason"} or not isinstance(obj.get("reason"), str):
            return "invalid_abstention_schema", {}
        return "abstained", obj
    if decision == "search_again":
        if not allow_refinement or set(obj) != {
            "decision", "query", "missing_fact", "reason"
        }:
            return "invalid_refinement_schema", {}
        if any(
            not isinstance(obj.get(key), str) or not obj[key].strip()
            for key in ("query", "missing_fact", "reason")
        ) or len(obj["query"].split()) < 2:
            return "invalid_refinement_content", {}
        return "search_again", obj
    if decision != "compose" or set(obj) != {
        "decision", "question", "answer", "evidence_ids"
    }:
        return "invalid_decision_schema", {}
    candidate = json.dumps({
        "question": obj.get("question"),
        "answer": obj.get("answer"),
        "evidence_ids": obj.get("evidence_ids"),
    })
    q, a, evidence_ids = parse_candidate_details(
        candidate,
        qtype="multi_hop",
        allowed_evidence_ids={str(span["span_id"]) for span in spans},
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None:
        return "invalid_candidate_contract", {}
    by_id = {str(span["span_id"]): span for span in spans}
    selected = [by_id[span_id] for span_id in evidence_ids]
    if not any(span.get("source_kind") == "current" for span in selected):
        return "no_current_citation", {}
    if not any(span.get("source_kind") == "historical" for span in selected):
        return "no_historical_citation", {}
    violation = proposer_format_contract_violation(q, a)
    if violation is not None:
        return violation, {}
    return "parsed", {
        **obj,
        "question": q,
        "answer": a,
        "selected_evidence_ids": evidence_ids,
        "selected_spans": selected,
    }


def represented_source_ids(entries: list[dict]) -> set[str]:
    return {
        str(span_id)
        for entry in entries
        for span_id in (entry.get("source_span_ids") or [])
    }


def memory_coverage_diagnostics(
    selected_spans: list[dict], pre_entries: list[dict], post_entries: list[dict],
) -> dict[str, Any]:
    """Attribute exact learned-memory provenance gaps without semantic guessing."""
    pre_ids = represented_source_ids(pre_entries)
    post_ids = represented_source_ids(post_entries)
    historical = {
        str(span["span_id"])
        for span in selected_spans if span.get("source_kind") == "historical"
    }
    current = {
        str(span["span_id"])
        for span in selected_spans if span.get("source_kind") == "current"
    }
    missing_historical_pre = sorted(historical - pre_ids)
    missing_historical_post = sorted(historical - post_ids)
    missing_current_post = sorted(current - post_ids)
    return {
        "historical_cited_ids": sorted(historical),
        "current_cited_ids": sorted(current),
        "missing_historical_prewrite_ids": missing_historical_pre,
        "missing_historical_postwrite_ids": missing_historical_post,
        "missing_current_postwrite_ids": missing_current_post,
        "historical_prewrite_provenance_complete": not missing_historical_pre,
        "historical_postwrite_provenance_complete": not missing_historical_post,
        "current_postwrite_provenance_complete": not missing_current_post,
        # A historical citation that existed before ingesting the current
        # session but disappears afterwards is causally attributable to this
        # writer transaction (destructive update/delete), not to the old
        # prefix writer and certainly not to the solver.
        "historical_provenance_regressed_during_current_write": bool(
            not missing_historical_pre and missing_historical_post
        ),
        "historical_missing_before_current_write": bool(
            missing_historical_pre
        ),
        "all_postwrite_provenance_complete": not (
            missing_historical_post or missing_current_post
        ),
    }


def memory_spans(entries: list[dict]) -> list[dict]:
    return [
        {
            "span_id": f"memory:{entry.get('id', index)}",
            "session_id": "learned_memory",
            "timestamp": "",
            "text": str(entry.get("fact", "")),
            "source_kind": "memory",
        }
        for index, entry in enumerate(entries)
        if str(entry.get("fact", "")).strip()
    ]


def choose_windows(total_sessions: int, samples: int, seed: int) -> list[int]:
    eligible = list(range(1, total_sessions))
    if samples <= 0 or samples >= len(eligible):
        return eligible
    rng = random.Random(seed)
    return sorted(rng.sample(eligible, samples))


def invoke_many(
    requests: list[tuple[int, str, list[dict]]],
    *,
    base_url: str,
    model: str,
    workers: int,
    max_tokens: int,
    timeout: float,
    seed: int,
    enable_thinking: bool | None = None,
    temperature: float = 0.0,
) -> list[tuple[int, str, dict]]:
    def invoke(item: tuple[int, str, list[dict]]):
        index, label, messages = item
        result = call_chat(
            base_url, model, messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=stable_seed("raw_session_probe", index, label, base=seed),
            timeout=timeout,
            enable_thinking=enable_thinking,
        )
        return index, label, result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(invoke, requests))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max-historical-hits", type=int, default=12)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_multihop_raw_session_search"),
    )
    args = parser.parse_args()
    if args.topk < 1 or args.max_historical_hits < 1:
        parser.error("--topk and --max-historical-hits must be positive")

    stream_id, states, replay = reconstruct_prefix_states(args.prefix)
    sessions = load_sessions(args.sessions, stream_id)
    if len(states) != len(sessions) + 1:
        raise RuntimeError("learned-memory states do not align with raw sessions")
    windows = choose_windows(len(sessions), args.samples, args.seed)
    tasks = []
    for pair_idx, k in enumerate(windows):
        current = exact_turn_spans([sessions[k]], "current")
        historical = exact_turn_spans(sessions[:k], "historical")
        tasks.append({
            "pair_idx": pair_idx,
            "arm": "repaired",
            "qtype": "multi_hop",
            "step": 20,
            "window_id": f"{stream_id}::k{k}j1",
            "stream_id": stream_id,
            "session_index": k,
            "current_spans": current,
            "raw_historical_span_count": len(historical),
            "search_prompt": search_prompt(current),
        })

    print(
        f"loaded {len(sessions)} raw sessions and {len(states)} aligned memory states; "
        f"probing {len(tasks)} windows",
        flush=True,
    )
    search_requests = [
        (index, "search_plan", task["search_prompt"])
        for index, task in enumerate(tasks)
    ]
    for index, label, result in invoke_many(
        search_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed,
        enable_thinking=False,
    ):
        tasks[index][label] = result

    decision_requests = []
    for index, task in enumerate(tasks):
        k = task["session_index"]
        status, searches = parse_search_plan(
            task["search_plan"].get("raw", ""), task["current_spans"]
        ) if task["search_plan"].get("ok") else ("search_request_error", [])
        task["search_status"] = status
        task["searches"] = searches
        historical_all = exact_turn_spans(sessions[:k], "historical")
        hits, raw_results = search_raw_turns(
            historical_all,
            [item["query"] for item in searches],
            topk=args.topk,
            limit=args.max_historical_hits,
        )
        task["initial_historical_hits"] = hits
        task["initial_search_hit_counts"] = [len(group) for group in raw_results]
        if status != "search_planned" or not hits:
            task["decision_status"] = (
                "no_raw_search_hits" if status == "search_planned" else "not_attempted"
            )
            continue
        prompt, spans, labels = render_decision_evidence(
            task["current_spans"], hits, allow_refinement=True
        )
        task["decision_spans"] = spans
        task["decision_labels"] = labels
        decision_requests.append((index, "initial_decision", prompt))

    for index, label, result in invoke_many(
        decision_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed,
    ):
        tasks[index][label] = result

    refinement_requests = []
    for index, task in enumerate(tasks):
        result = task.get("initial_decision")
        if not result:
            continue
        status, parsed = parse_decision(
            result.get("raw", ""), task["decision_spans"], task["decision_labels"],
            allow_refinement=True,
        ) if result.get("ok") else ("decision_request_error", {})
        task["initial_decision_status"] = status
        task["initial_decision_parsed"] = parsed
        if status == "parsed":
            task["decision_status"] = "parsed"
            task.update(parsed)
            continue
        if status == "abstained":
            task["decision_status"] = "abstained"
            continue
        if status != "search_again":
            task["decision_status"] = status
            continue
        k = task["session_index"]
        historical_all = exact_turn_spans(sessions[:k], "historical")
        refined, raw_results = search_raw_turns(
            historical_all, [parsed["query"]],
            topk=args.topk,
            limit=args.topk,
        )
        existing = {str(span["span_id"]) for span in task["initial_historical_hits"]}
        combined = task["initial_historical_hits"] + [
            span for span in refined if str(span["span_id"]) not in existing
        ]
        task["refinement_query"] = parsed["query"]
        task["refinement_missing_fact"] = parsed["missing_fact"]
        task["refinement_new_hits"] = len(combined) - len(task["initial_historical_hits"])
        task["refinement_search_hit_count"] = len(raw_results[0]) if raw_results else 0
        prompt, spans, labels = render_decision_evidence(
            task["current_spans"], combined, allow_refinement=False
        )
        task["refined_decision_spans"] = spans
        task["refined_decision_labels"] = labels
        refinement_requests.append((index, "refined_decision", prompt))

    for index, label, result in invoke_many(
        refinement_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed,
    ):
        tasks[index][label] = result

    for task in tasks:
        result = task.get("refined_decision")
        if not result:
            continue
        status, parsed = parse_decision(
            result.get("raw", ""),
            task["refined_decision_spans"],
            task["refined_decision_labels"],
            allow_refinement=False,
        ) if result.get("ok") else ("refined_request_error", {})
        task["refined_decision_status"] = status
        task["refined_decision_parsed"] = parsed
        task["decision_status"] = status
        if status == "parsed":
            task.update(parsed)

    parsed_tasks = [task for task in tasks if task.get("decision_status") == "parsed"]
    gate_requests = []
    for index, task in enumerate(tasks):
        if task.get("decision_status") != "parsed":
            continue
        gate_requests.extend([
            (index, "gate_a_quality", quality_prompt(task)),
            (index, "gate_a_support", support_prompt(task, task["selected_spans"])),
            (index, "postwrite_memory_support", support_prompt(
                task, memory_spans(states[task["session_index"] + 1])
            )),
        ])
        task["memory_coverage"] = memory_coverage_diagnostics(
            task["selected_spans"],
            states[task["session_index"]],
            states[task["session_index"] + 1],
        )

    for index, label, result in invoke_many(
        gate_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed,
    ):
        tasks[index][label] = result

    for task in parsed_tasks:
        apply_gate_a(task)
        support = task.get("postwrite_memory_support", {})
        verdict = (
            _parse_candidate_verdict(extract_answer(support.get("raw", "")))
            if support.get("ok") else None
        )
        task["postwrite_memory_support_verdict"] = verdict
        task["postwrite_memory_semantically_sufficient"] = verdict == "correct"

    mh_requests = []
    for index, task in enumerate(tasks):
        if task.get("decision_status") != "parsed" or task.get("gate_a") != "pass":
            continue
        task["gate_mh_ablations"] = []
        for removed in task["selected_spans"]:
            remaining = [
                span for span in task["selected_spans"]
                if span["span_id"] != removed["span_id"]
            ]
            ablation = {"removed_span_id": removed["span_id"]}
            task["gate_mh_ablations"].append(ablation)
            mh_requests.append((
                index,
                f"gate_mh::{removed['span_id']}",
                support_prompt(task, remaining, ablation=True),
            ))

    for index, label, result in invoke_many(
        mh_requests, base_url=args.base_url, model=args.model,
        workers=args.workers, max_tokens=args.max_tokens,
        timeout=args.timeout, seed=args.seed,
    ):
        removed_id = label.split("::", 1)[1]
        ablation = next(
            item for item in tasks[index]["gate_mh_ablations"]
            if str(item["removed_span_id"]) == removed_id
        )
        ablation["result"] = result
    for task in parsed_tasks:
        if task.get("gate_a") == "pass":
            apply_gate_mh(task)

    accepted = [
        task for task in parsed_tasks
        if task.get("gate_a") == "pass" and task.get("gate_mh") == "pass"
    ]
    summary = {
        "scope": {
            "stream_id": stream_id,
            "windows": windows,
            "pairs": len(tasks),
            "raw_generation_source": "exact_prefix_sessions_only",
            "learned_memory_used_for_generation": False,
            "learned_memory_use": "post_generation_sufficiency_diagnostic_only",
            "checkpoint": str(args.prefix),
            "optimizer_or_training": False,
        },
        "search_status": dict(Counter(task.get("search_status") for task in tasks)),
        "initial_decision_status": dict(Counter(
            task.get("initial_decision_status", "not_attempted") for task in tasks
        )),
        "final_decision_status": dict(Counter(
            task.get("decision_status", "not_attempted") for task in tasks
        )),
        "refinement_requested": sum(
            task.get("initial_decision_status") == "search_again" for task in tasks
        ),
        "refinement_added_new_hits": sum(
            int(task.get("refinement_new_hits", 0) > 0) for task in tasks
        ),
        "parsed": len(parsed_tasks),
        "gate_a": dict(Counter(task.get("gate_a") for task in parsed_tasks)),
        "gate_mh_after_a": dict(Counter(
            task.get("gate_mh") for task in parsed_tasks
            if task.get("gate_a") == "pass"
        )),
        "gate_a_and_mh_pass": len(accepted),
        "postwrite_provenance_complete": sum(
            task["memory_coverage"]["all_postwrite_provenance_complete"]
            for task in parsed_tasks
        ),
        "historical_prewrite_provenance_complete": sum(
            task["memory_coverage"]["historical_prewrite_provenance_complete"]
            for task in parsed_tasks
        ),
        "current_postwrite_provenance_complete": sum(
            task["memory_coverage"]["current_postwrite_provenance_complete"]
            for task in parsed_tasks
        ),
        "postwrite_memory_semantically_sufficient": sum(
            task.get("postwrite_memory_semantically_sufficient", False)
            for task in parsed_tasks
        ),
        "accepted_postwrite_memory_semantically_sufficient": sum(
            task.get("postwrite_memory_semantically_sufficient", False)
            for task in accepted
        ),
        "prefix_replay_sessions": len(replay),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"records_n{len(tasks)}.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            clean = {
                key: value for key, value in task.items()
                if key not in {
                    "search_prompt", "decision_spans", "decision_labels",
                    "refined_decision_spans", "refined_decision_labels",
                }
            }
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / f"summary_n{len(tasks)}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
