#!/usr/bin/env python3
"""Inference-only semantic plan-first probe for cross-time multi-hop questions.

This isolates the architectural question raised by the Stage-4 ledger: can the
current checkpoint first reject incompatible raw current/history pairs and only
then verbalize a literal two-source question?  It does not initialize Ray, PPO,
the writer, the memory server, or any optimizer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    DEFAULT_PREFIX,
    DEFAULT_SESSIONS,
    apply_gate_a,
    apply_gate_mh,
    call_chat,
    load_query_linked_multi_hop_pools,
    quality_prompt,
    stable_seed,
    stratified_sample,
    support_prompt,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    evidence_label_map,
    proposer_format_contract_violation,
)
from quarl.trainer.ppo.memsp_ray_trainer import strip_leading_think  # noqa: E402


PLANNER_SYSTEM = (
    "You inspect exact raw conversation evidence and decide whether it supports "
    "one useful cross-time memory question. Reject incompatible pairs instead of "
    "inventing a story."
)

PLANNER_TEMPLATE = """Decide whether the CURRENT and HISTORICAL raw evidence below contain two
distinct, literal facts that form one coherent cross-time information need.

COMPOSE only when:
1. both sides state answer-bearing facts, not merely a question, greeting, acknowledgement, praise,
   or generic encouragement;
2. both facts concern the same named subject and the same concrete event, activity, object, place,
   role, or explicitly stated category;
3. each side adds one requested answer component that the other side does not supply; and
4. the question can ask for those literal components without inventing a cause, influence, shift,
   motivation, or unifying emotional theme.

A photo caption establishes only the visible object. A repeated fact with no distinct new component
is single-hop corroboration, not multi-hop. If any condition is missing, ABSTAIN.

Calibrations:
- Earlier: Maria says she just started aerial yoga. Later: Maria says aerial yoga brings freedom and
  connection. COMPOSE: the earlier side supplies what she started; the later side supplies what she
  values about it.
- Earlier: Maria took a road trip to Oregon. Later: Maria praises John for standing up for his
  beliefs. ABSTAIN: same speaker, but no shared concrete topic.
- Earlier: Maria prepared a shelter fundraiser. Later: Maria says she volunteers at that shelter.
  COMPOSE: both are literal shelter activities in one stated category.
- Earlier: Maria served meals. Later: Maria says only "What a kind gesture." ABSTAIN: the later side
  does not state the gesture.
- Earlier: John camped with Max. Later: John asks Maria for her puppy's name. ABSTAIN: a question is
  not evidence of the puppy's name.

CURRENT:
{current}

HISTORICAL:
{historical}

Valid labels: {valid_labels}

Return exactly one JSON object. For abstention:
{{"decision":"abstain","reason":"one short evidence-specific reason"}}

For composition:
{{"decision":"compose","current_evidence_ids":["E..."],"historical_evidence_ids":["E..."],
"shared_scope":"one concrete shared subject/topic","historical_answer_component":"short literal fact",
"current_answer_component":"short literal fact"}}

Use only valid labels. Keep each answer component under 50 characters. Do not write the final
question in this planning step."""

WRITER_TEMPLATE = """Write one natural cross-time memory question from this APPROVED literal plan.

Shared subject/topic: {shared_scope}
Earlier historical answer component: {historical_component}
Later current answer component: {current_component}

The final answer will be exactly: {answer}

Ask explicitly for BOTH components, distinguishing the earlier and later facts. Use a complete
shared-category aggregation or literal comparison. Do not add a cause, influence, shift, motivation,
or relation absent from the plan. Do not turn two events into one singular event. Name the person and
concrete topic so the question is self-contained. Do not mention evidence, labels, turns, messages,
or conversations, and do not include the complete answer verbatim.

Return exactly {{"question":"..."}}."""


def render_planner_prompt(spans: list[dict]) -> list[dict]:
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

    return [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": PLANNER_TEMPLATE.format(
            current=render("current"),
            historical=render("historical"),
            valid_labels=", ".join(labels),
        )},
    ]


def parse_plan(raw: str, spans: list[dict]) -> tuple[str, dict | None, str | None]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError):
        return "invalid_plan_json", None, None
    if not isinstance(obj, dict) or obj.get("decision") not in {"compose", "abstain"}:
        return "invalid_plan_schema", None, None
    if obj["decision"] == "abstain":
        if set(obj) != {"decision", "reason"} or not isinstance(obj.get("reason"), str):
            return "invalid_abstention_schema", None, None
        return "planned_abstention", obj, None
    required = {
        "decision", "current_evidence_ids", "historical_evidence_ids", "shared_scope",
        "historical_answer_component", "current_answer_component",
    }
    if set(obj) != required:
        return "invalid_plan_schema", None, None
    labels = evidence_label_map(spans)
    current_labels = {
        label for label, span_id in labels.items()
        if next(span for span in spans if str(span["span_id"]) == span_id).get("source_kind") == "current"
    }
    historical_labels = set(labels) - current_labels
    current_ids = obj.get("current_evidence_ids")
    historical_ids = obj.get("historical_evidence_ids")
    if (
        not isinstance(current_ids, list) or not current_ids
        or not isinstance(historical_ids, list) or not historical_ids
        or not set(current_ids) <= current_labels
        or not set(historical_ids) <= historical_labels
        or any(not isinstance(value, str) for value in current_ids + historical_ids)
    ):
        return "invalid_plan_labels", None, None
    for key in (
        "shared_scope", "historical_answer_component", "current_answer_component"
    ):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            return "invalid_plan_text", None, None
    historical = obj["historical_answer_component"].strip()
    current = obj["current_answer_component"].strip()
    if len(historical) >= 50 or len(current) >= 50:
        return "plan_component_too_long", None, None
    answer = f"{historical}; {current}"
    if len(answer) >= 120:
        return "planned_answer_too_long", None, None
    return "planned", obj, answer


def writer_prompt(plan: dict, answer: str) -> list[dict]:
    return [
        {"role": "system", "content": "You verbalize an approved literal evidence plan without adding facts."},
        {"role": "user", "content": WRITER_TEMPLATE.format(
            shared_scope=plan["shared_scope"],
            historical_component=plan["historical_answer_component"],
            current_component=plan["current_answer_component"],
            answer=answer,
        )},
    ]


def parse_written_question(raw: str, answer: str) -> tuple[str, str | None]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError):
        return "invalid_writer_json", None
    if set(obj) != {"question"} or not isinstance(obj.get("question"), str):
        return "invalid_writer_schema", None
    question = obj["question"].strip()
    if not question or answer.lower() in question.lower():
        return "invalid_written_question", None
    if proposer_format_contract_violation(question, answer) is not None:
        return "written_format_violation", None
    return "parsed", question


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_multihop_plan_then_write"),
    )
    args = parser.parse_args()

    pools = load_query_linked_multi_hop_pools(args.prefix, args.sessions, args.topk)
    specs = stratified_sample(pools, args.samples, args.seed)
    tasks = []
    for pair_idx, spec in enumerate(specs):
        spans = spec["repaired_spans"]
        tasks.append({
            "arm": "repaired",
            "pair_idx": pair_idx,
            "qtype": "multi_hop",
            "step": spec["step"],
            "window_id": spec["window_id"],
            "stream_id": spec["stream_id"],
            "composition_mode": "semantic_plan_first",
            "spans": spans,
            "offered_span_count": len(spans),
            "planner_prompt": render_planner_prompt(spans),
        })
    print(f"built {len(pools)} raw-linked bundles; planning {len(tasks)}", flush=True)

    def plan(task: dict) -> dict:
        return call_chat(
            args.base_url, args.model, task["planner_prompt"], temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("pair_plan", task["pair_idx"], base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(plan, tasks))
    for task, result in zip(tasks, results):
        task["generation"] = result
        if not result.get("ok"):
            task["parse_status"] = "request_error"
            continue
        status, obj, answer = parse_plan(result["raw"], task["spans"])
        task["parse_status"] = status
        task["plan"] = obj
        if status != "planned":
            continue
        labels = evidence_label_map(task["spans"])
        selected_labels = obj["current_evidence_ids"] + obj["historical_evidence_ids"]
        selected_ids = [labels[label] for label in selected_labels]
        by_id = {str(span["span_id"]): span for span in task["spans"]}
        task.update({
            "answer": answer,
            "selected_evidence_ids": selected_ids,
            "selected_spans": [by_id[span_id] for span_id in selected_ids],
            "citation_count": len(selected_ids),
            "answer_words": len(answer.split()),
        })
    planned = [task for task in tasks if task.get("parse_status") == "planned"]
    writer_requests = [
        (task, writer_prompt(task["plan"], task["answer"])) for task in planned
    ]

    def write(item):
        task, messages = item
        return call_chat(
            args.base_url, args.model, messages, temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("pair_write", task["pair_idx"], base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        written = list(executor.map(write, writer_requests))
    for (task, _), result in zip(writer_requests, written):
        task["writer_generation"] = result
        if not result.get("ok"):
            task["parse_status"] = "writer_request_error"
            continue
        status, question = parse_written_question(result["raw"], task["answer"])
        task["parse_status"] = status
        if question is not None:
            task["question"] = question
    parsed = [task for task in tasks if task.get("parse_status") == "parsed"]
    print("planning:", Counter(task["parse_status"] for task in tasks), flush=True)

    gate_requests = []
    for task in parsed:
        gate_requests.extend([
            (task, "gate_a_quality", quality_prompt(task)),
            (task, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])

    def gate(item):
        task, label, messages = item
        return call_chat(
            args.base_url, args.model, messages, temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("plan_gate_a", label, task["pair_idx"], base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        gate_results = list(executor.map(gate, gate_requests))
    for (task, label, _), result in zip(gate_requests, gate_results):
        task[label] = result
    for task in parsed:
        apply_gate_a(task)

    mh_requests = []
    for task in parsed:
        if task.get("gate_a") != "pass":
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
                task, ablation, support_prompt(task, remaining, ablation=True)
            ))

    def mh(item):
        task, ablation, messages = item
        return call_chat(
            args.base_url, args.model, messages, temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed(
                "plan_gate_mh", task["pair_idx"], ablation["removed_span_id"],
                base=args.seed,
            ),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        mh_results = list(executor.map(mh, mh_requests))
    for (_, ablation, _), result in zip(mh_requests, mh_results):
        ablation["result"] = result
    for task in parsed:
        if task.get("gate_a") == "pass":
            apply_gate_mh(task)

    final = [
        task for task in parsed
        if task.get("gate_a") == "pass" and task.get("gate_mh") == "pass"
    ]
    summary = {
        "model": args.model,
        "pairs": len(tasks),
        "available_raw_linked_bundles": len(pools),
        "planning": dict(Counter(task["parse_status"] for task in tasks)),
        "gate_a_on_composed": dict(Counter(task.get("gate_a") for task in parsed)),
        "gate_mh_after_a": dict(Counter(
            task.get("gate_mh") for task in parsed if task.get("gate_a") == "pass"
        )),
        "gate_a_and_mh_pass": len(final),
        "gate_a_and_mh_pass_per_all_pair": len(final) / max(1, len(tasks)),
        "gate_a_and_mh_pass_per_composed": len(final) / max(1, len(parsed)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = args.output_dir / f"records_n{len(tasks)}.jsonl"
    with records.open("w") as handle:
        for task in tasks:
            clean = {key: value for key, value in task.items() if key != "planner_prompt"}
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
    (args.output_dir / f"summary_n{len(tasks)}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records}", flush=True)


if __name__ == "__main__":
    main()
