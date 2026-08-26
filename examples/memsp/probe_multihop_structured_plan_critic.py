#!/usr/bin/env python3
"""Inference-only critic over saved raw-session multi-hop plans.

The critic cannot rewrite a plan or question.  It independently checks exact
component entailment, shared-scope entailment, and information-need coherence.
This tests whether a controlled extra reasoning turn removes the semantic false
passes left by Gate A+MH without regenerating or training anything.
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

from examples.memsp.probe_proposer_prompt_ab import call_chat, stable_seed  # noqa: E402
from quarl.memsp.live_proposer import (  # noqa: E402
    evidence_label_map,
    question_requests_time,
    temporal_answer_contract_violation,
)
from quarl.trainer.ppo.memsp_ray_trainer import strip_leading_think  # noqa: E402


CRITIC_SYSTEM = (
    "You are an independent evidence critic. Verify the submitted plan as-is. "
    "Never repair, reinterpret, or propose replacement content."
)

CRITIC_TEMPLATE = """Audit this submitted cross-time question plan against the TWO exact raw turns.

CURRENT RAW TURN:
{current}

HISTORICAL RAW TURN:
{historical}

SUBMITTED PLAN:
- shared scope: {shared_scope}
- historical answer component: {historical_component}
- current answer component: {current_component}
- information need: {information_need}
- final question: {question}
- final answer: {answer}

Return SUPPORTED only if every statement below is true:
1. the historical turn literally entails the complete historical component;
2. the current turn literally entails the complete current component;
3. the raw turns literally support the submitted specific shared scope; no activity is attached to
   a location/event merely because both appear in one turn;
4. both turns concern one coherent information need rather than independent facts, wordplay, generic
   themes, visual similarity, or two unrelated objects/groups;
5. every requested slot is answered completely, without invented precision, cause, change,
   symbolism, or coreference;
6. neither citation is only a greeting, acknowledgement, question, generic praise, or unsupported
   presupposition.

Do not excuse a defect because the question sounds natural. Do not correct the plan.

Return exactly one JSON object and no other fields:
{{"verdict":"supported","reason":"short evidence-specific justification"}}
or
{{"verdict":"unsupported","reason":"first concrete failure"}}"""


def render_spans(spans: list[dict]) -> tuple[str, str]:
    labels = evidence_label_map(spans)
    by_id = {span_id: label for label, span_id in labels.items()}

    def render(source: str) -> str:
        return "\n".join(
            f"[{by_id[str(span['span_id'])]} | timestamp={span.get('timestamp', '')}] "
            f"{span.get('text', '')}"
            for span in spans if span.get("source_kind") == source
        )

    return render("current"), render("historical")


def critic_prompt(task: dict) -> list[dict]:
    current, historical = render_spans(task["selected_spans"])
    plan = task["plan"]
    return [
        {"role": "system", "content": CRITIC_SYSTEM},
        {"role": "user", "content": CRITIC_TEMPLATE.format(
            current=current,
            historical=historical,
            shared_scope=plan["shared_scope"],
            historical_component=plan["historical_answer_component"],
            current_component=plan["current_answer_component"],
            information_need=plan["information_need"],
            question=task["question"],
            answer=task["answer"],
        )},
    ]


def parse_critic(raw: str) -> tuple[str, str]:
    try:
        obj = json.loads(strip_leading_think(str(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        return "inconclusive", "invalid_json"
    if (
        not isinstance(obj, dict) or set(obj) != {"verdict", "reason"}
        or obj.get("verdict") not in {"supported", "unsupported"}
        or not isinstance(obj.get("reason"), str)
    ):
        return "inconclusive", "invalid_schema"
    return str(obj["verdict"]), obj["reason"].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_multihop_structured_critic"),
    )
    args = parser.parse_args()
    all_rows = [
        json.loads(line) for line in args.records.read_text().splitlines() if line.strip()
    ]
    tasks = [
        row for row in all_rows
        if row.get("parse_status") == "parsed"
        and row.get("gate_a") == "pass"
        and row.get("gate_mh") == "pass"
    ]
    requests = [
        (index, critic_prompt(task)) for index, task in enumerate(tasks)
    ]

    def invoke(item):
        index, messages = item
        return index, call_chat(
            args.base_url, args.model, messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("raw_session_structured_critic", index, base=args.seed),
            timeout=args.timeout,
            enable_thinking=True,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, requests))
    for index, result in results:
        task = tasks[index]
        task["structured_critic_generation"] = result
        if result.get("ok"):
            verdict, reason = parse_critic(result.get("raw", ""))
        else:
            verdict, reason = "inconclusive", "request_error"
        task["structured_critic"] = verdict
        task["structured_critic_reason"] = reason
        temporal_violation = (
            temporal_answer_contract_violation(
                task["answer"], task["selected_spans"]
            )
            if question_requests_time(task["question"])
            else None
        )
        task["gate_t"] = "fail" if temporal_violation else "pass"
        task["gate_t_reason"] = temporal_violation
        task["final_structured_accept"] = (
            verdict == "supported" and temporal_violation is None
        )

    summary = {
        "scope": {
            "source_records": str(args.records),
            "input_gate_a_and_mh_survivors": len(tasks),
            "generation_or_training": False,
            "critic_can_rewrite": False,
        },
        "structured_critic": dict(Counter(
            task["structured_critic"] for task in tasks
        )),
        "gate_t": dict(Counter(task["gate_t"] for task in tasks)),
        "final_structured_accept": sum(
            task["final_structured_accept"] for task in tasks
        ),
        "final_memory_semantically_sufficient": sum(
            task["final_structured_accept"]
            and task.get("postwrite_memory_semantically_sufficient", False)
            for task in tasks
        ),
        "final_postwrite_provenance_complete": sum(
            task["final_structured_accept"]
            and task.get("memory_coverage", {}).get(
                "all_postwrite_provenance_complete", False
            )
            for task in tasks
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
