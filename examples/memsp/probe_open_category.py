#!/usr/bin/env python3
"""Standalone inference probe for the open-category multi-hop redesign.

Validates `quarl.memsp.multihop_open_category` end to end against REAL
already-retrieved LoCoMo candidate sets (from an earlier probe run, reused
here rather than re-running retrieval), using a live base-policy sglang
server and the same bge-small-en-v1.5 DenseEncoder already used elsewhere in
this codebase for retrieval/memory ranking. This is a standalone module test
(no trainer wiring, no gates, no reward) -- see multihop_open_category.py's
module docstring for why grouping replaces relation-discovery for this
subset of questions instead of adding a new gate on top of it.

Usage:
  python -m examples.memsp.probe_open_category \
    --base-url http://172.33.1.1:30000/v1 --model trained \
    --input-records outputs/inference_probe_20260828/*/candidate_sets.jsonl \
    --embedding-model /path/to/bge-small-en-v1.5 \
    --output-dir outputs/open_category_probe_TIMESTAMP --limit 60
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

from openai import OpenAI

from quarl.memsp import multihop_graph as graph
from quarl.memsp.multihop_open_category import (
    build_category_aggregation_plan,
    graph_open_category_node_prompt,
    group_by_category,
    parse_open_category_node_candidates,
)
from quarl.memsp.question_factory import render_search_result_json
from quarl.memsp.scoring import extract_answer
from quarl.tool.memory_server import DenseEncoder
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer, _gate_answer_scores


def call_chat(base_url: str, model: str, messages: list[dict], *, max_tokens: int, seed: int) -> dict:
    client = OpenAI(base_url=base_url, api_key="none", timeout=180.0, max_retries=2)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=0.7, top_p=1.0,
            max_tokens=max_tokens, seed=seed,
            extra_body={
                "top_k": -1, "repetition_penalty": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        content = str(response.choices[0].message.content or "")
        return {"ok": True, "raw": content, "latency_s": time.monotonic() - started}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "latency_s": time.monotonic() - started}
    finally:
        client.close()


def solver_hidden_f1(
    base_url: str, model: str, question: str, answer: str, selected_spans: list[dict],
    *, seed: int, max_tokens: int,
) -> dict:
    """Same Gate-A hidden-answer check the old discovery-architecture probe
    uses (examples/memsp/selfplay_gate_utils.py's apply_gate_a): show the
    solver ONLY the question and the plan's own selected evidence spans --
    never the true answer -- and score its prediction against the real
    answer with the same token-F1 the live gate/reward path uses
    (`_gate_answer_scores`). This is the actual "does the question make
    sense and is it answerable from its own evidence" test, not just a
    phrasing/naturalness read.
    """
    typed_question = (
        f"<question_type>multi_hop</question_type>\n"
        f"<type_contract>{MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES['multi_hop']}</type_contract>\n"
        f"{question}"
    )
    messages = [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
                information_json=render_search_result_json(selected_spans),
                question=typed_question,
            ),
        },
    ]
    resp = call_chat(base_url, model, messages, max_tokens=max_tokens, seed=seed)
    if not resp["ok"]:
        return {"ok": False, "error": resp.get("error")}
    prediction = extract_answer(resp["raw"]) or ""
    f1, _canon, _method = _gate_answer_scores(prediction, answer, "multi_hop")
    return {"ok": True, "prediction": prediction, "f1": f1, "raw": resp["raw"][:1500]}


def _load_records(patterns: list[str], limit: int) -> list[dict]:
    paths = []
    for pattern in patterns:
        paths.extend(sorted(glob.glob(pattern)))
    records, seen = [], set()
    for path in paths:
        for line in Path(path).open():
            rec = json.loads(line)
            spans = rec.get("spans") or []
            if not spans:
                continue
            current = tuple(
                str(s.get("span_id", "")) for s in spans if s.get("source_kind") == "current"
            )
            historical = tuple(
                str(s.get("span_id", "")) for s in spans if s.get("source_kind") != "current"
            )
            key = (current, historical)
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)
            if len(records) >= limit:
                return records
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-records", nargs="+", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--similarity-threshold", type=float, default=0.72)
    parser.add_argument("--max-group-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--node-max-tokens", type=int, default=8192)
    parser.add_argument("--formatter-max-tokens", type=int, default=2048)
    parser.add_argument("--solver-max-tokens", type=int, default=2048)
    parser.add_argument("--eval-f1", action="store_true")
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = DenseEncoder(args.embedding_model, device="cpu")
    records = _load_records(args.input_records, args.limit)
    print(f"loaded {len(records)} real candidate sets")

    stats = {
        "total": len(records), "node_parse_fail": 0, "no_group": 0,
        "plan_fail": 0, "format_fail": 0, "composed": 0,
    }
    results = []
    for idx, rec in enumerate(records):
        spans = rec["spans"]
        messages = graph_open_category_node_prompt(spans)
        node_resp = call_chat(
            args.base_url, args.model, messages,
            max_tokens=args.node_max_tokens, seed=args.seed + idx,
        )
        if not node_resp["ok"]:
            stats["node_parse_fail"] += 1
            results.append({"idx": idx, "stage": "node_call_error", "error": node_resp.get("error")})
            continue
        status, node_result = parse_open_category_node_candidates(node_resp["raw"], spans)
        if status != "graph_nodes_extracted":
            stats["node_parse_fail"] += 1
            results.append({
                "idx": idx, "stage": "node_parse", "status": status,
                "raw": node_resp["raw"][:2000],
            })
            continue
        current_node = node_result["current_node"]
        historical_nodes = [c["historical_node"] for c in node_result["candidates"]]
        matched = group_by_category(
            current_node["category"], historical_nodes, encoder,
            similarity_threshold=args.similarity_threshold,
            max_group_size=args.max_group_size,
        )
        if not matched:
            stats["no_group"] += 1
            results.append({
                "idx": idx, "stage": "no_group",
                "current_category": current_node["category"],
                "historical_categories": [n["category"] for n in historical_nodes],
            })
            continue
        plan_status, plan = build_category_aggregation_plan(current_node, matched, spans)
        if plan_status != "planned":
            stats["plan_fail"] += 1
            results.append({
                "idx": idx, "stage": "plan", "status": plan_status,
                "current_category": current_node["category"],
                "matched_categories": [n["category"] for n in matched],
            })
            continue
        format_messages = graph.graph_format_prompt(plan, spans)
        format_resp = call_chat(
            args.base_url, args.model, format_messages,
            max_tokens=args.formatter_max_tokens, seed=args.seed + idx,
        )
        if not format_resp["ok"]:
            stats["format_fail"] += 1
            results.append({"idx": idx, "stage": "format_call_error", "error": format_resp.get("error")})
            continue
        format_status, question = graph.parse_graph_formatted_question(format_resp["raw"], plan)
        if format_status != "parsed":
            stats["format_fail"] += 1
            results.append({
                "idx": idx, "stage": "format_parse", "status": format_status,
                "raw": format_resp["raw"][:1000],
            })
            continue
        stats["composed"] += 1
        record = {
            "idx": idx, "stage": "composed",
            "question": question,
            "answer": plan["answer"],
            "current_category": current_node["category"],
            "matched": [
                {
                    "subject": n["subject"], "category": n["category"],
                    "support_quote": n["support_quote"],
                    "answer_component": n["answer_component"],
                }
                for n in matched
            ],
            "current_support_quote": current_node["support_quote"],
            "current_subject": current_node["subject"],
            "same_subject_as_current": [
                n["subject"] == current_node["subject"] for n in matched
            ],
        }
        if args.eval_f1:
            f1_result = solver_hidden_f1(
                args.base_url, args.model, question, plan["answer"], plan["selected_spans"],
                seed=args.seed + idx, max_tokens=args.solver_max_tokens,
            )
            record["gate_a_hidden"] = f1_result
            if f1_result.get("ok"):
                stats["f1_sum"] = stats.get("f1_sum", 0.0) + f1_result["f1"]
                stats["f1_n"] = stats.get("f1_n", 0) + 1
        results.append(record)
        if (idx + 1) % 10 == 0:
            mean_f1 = (
                stats["f1_sum"] / stats["f1_n"] if stats.get("f1_n") else None
            )
            print(f"...{idx + 1}/{len(records)} stats={stats} mean_f1={mean_f1}")

    if stats.get("f1_n"):
        stats["mean_hidden_f1"] = stats["f1_sum"] / stats["f1_n"]
    (args.output_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    )
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print("FINAL STATS:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
