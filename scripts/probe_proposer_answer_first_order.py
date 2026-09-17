#!/usr/bin/env python3
"""Inference-only A/B of proposer JSON generation order.

The live prompt says to decide the answer shape before the question, but its
schema demonstration autoregressively emits question before answer. This probe
holds model, evidence, prompt text, sampling, and parser constant, changing
only the terminal JSON field order to answer-before-question.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

from quarl.memsp.live_proposer import (
    PROPOSER_SYSTEM,
    _response_example,
    build_proposer_row,
    candidate_is_explicit_abstention,
    evidence_label_map,
    parse_candidate_details,
    proposer_format_contract_violation,
    temporal_answer_contract_violation,
)
from quarl.memsp.scoring import normalize_text, token_f1_lenient


PROMPT_VERSION = "proposer-answer-first-order-v1"


def _strip_leading_think(text: str) -> str:
    text = str(text or "").strip()
    if re.match(r"^\s*<think>", text, re.I) and re.search(r"</think>", text, re.I):
        return re.split(r"</think>", text, flags=re.I)[-1].strip()
    return text


def answer_first_prompt(prompt: str) -> str:
    """Reorder only the terminal schema example, preserving all other bytes."""
    head, separator, tail = prompt.rpartition("\n")
    if not separator:
        raise ValueError("proposer prompt has no terminal schema example")
    example = json.loads(tail)
    if set(example) != {"evidence_ids", "question", "answer"}:
        raise ValueError("unexpected proposer schema example")
    reordered = {
        "evidence_ids": example["evidence_ids"],
        "answer": "replace with the shortest complete evidence-grounded answer first",
        "question": "then replace with one natural question answered by that exact value",
    }
    return head + separator + json.dumps(reordered, separators=(",", ":"))


def _pool_id(qtype: str, pool: list[dict[str, Any]]) -> str:
    payload = [PROMPT_VERSION, qtype, pool]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prepare(args: argparse.Namespace) -> None:
    paths = sorted({path for pattern in args.inputs for path in glob.glob(pattern)})
    pools: dict[str, dict[str, Any]] = {}
    trap_pool_id = None
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                qtype = str(record.get("qtype") or "")
                pool = list(record.get("candidate_evidence_pool") or [])
                if qtype not in {"single_hop", "temporal", "multi_hop"} or not pool:
                    continue
                pool_id = _pool_id(qtype, pool)
                pools.setdefault(pool_id, {
                    "pool_id": pool_id,
                    "qtype": qtype,
                    "stream_id": record.get("stream_id"),
                    "window_id": record.get("window_id"),
                    "evidence_pool": pool,
                    "first_source": path,
                    "historical_question": record.get("question"),
                    "historical_answer": record.get("proposed_answer"),
                    "known_trap_pool": False,
                })
                question = str(record.get("question") or "").casefold()
                if "when did audrey sign up" in question and "workshop" in question:
                    trap_pool_id = pool_id
                    pools[pool_id]["known_trap_pool"] = True
    selected = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pools.values():
        by_type[row["qtype"]].append(row)
    for qtype, rows in sorted(by_type.items()):
        ordered = sorted(rows, key=lambda row: row["pool_id"])
        chosen = ordered[: args.per_type]
        if qtype == "temporal" and trap_pool_id is not None:
            trap = pools[trap_pool_id]
            if all(row["pool_id"] != trap_pool_id for row in chosen):
                chosen[-1:] = [trap]
        selected.extend(chosen)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in selected:
            proposer = build_proposer_row(
                str(row["window_id"] or row["pool_id"]),
                str(row["stream_id"] or "offline"),
                row["qtype"],
                row["evidence_pool"],
                index=0,
                context_spans=row["evidence_pool"],
            )
            # 2026-09-16: the JSON schema example used to be the literal
            # last line of the live task prompt (the position this probe's
            # answer_first_prompt reorders); it now lives only in the
            # system message's in-context examples (see live_proposer.py's
            # SESSION_STATIC_RULES 2026-09-16 comment), no longer abutting
            # generation. Append a row-accurate schema example (same
            # helper the live system-prompt examples are built from) back
            # onto the task text so this probe's technique -- testing the
            # effect of field order in the model's immediate pre-
            # generation context -- still has a real terminal example to
            # reorder, matching what the live prompt used to end with.
            labels = evidence_label_map(row["evidence_pool"])
            current_prompt = (
                proposer["prompt"][1]["content"] + "\n"
                + _response_example(labels, row["qtype"], row["evidence_pool"])
            )
            output = {
                **row,
                "system_prompt": PROPOSER_SYSTEM,
                "question_first_prompt": current_prompt,
                "answer_first_prompt": answer_first_prompt(current_prompt),
                "prompt_version": PROMPT_VERSION,
            }
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(path), "source_files": len(paths), "unique_pools": len(pools),
        "selected": len(selected), "by_qtype": dict(Counter(row["qtype"] for row in selected)),
        "known_trap_included": any(row["known_trap_pool"] for row in selected),
    }, sort_keys=True))


def _call(
    urls: list[str], model: str, row: dict[str, Any], variant: str,
    sample_idx: int, temperature: float, top_p: float, max_tokens: int,
    timeout: float, enable_thinking: bool,
) -> dict[str, Any]:
    sample_id = f"{row['pool_id']}:{variant}:{sample_idx}"
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    endpoint = urls[int(digest[:8], 16) % len(urls)]
    seed = int(hashlib.sha256(f"{row['pool_id']}:{sample_idx}".encode()).hexdigest()[:8], 16)
    client = OpenAI(base_url=endpoint, api_key="none", timeout=timeout, max_retries=2)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row[f"{variant}_prompt"]},
            ],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            extra_body={
                "top_k": -1,
                "repetition_penalty": 1.0,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            },
        )
        raw = str(response.choices[0].message.content or "")
        return {
            "sample_id": sample_id, "pool_id": row["pool_id"], "variant": variant,
            "sample_idx": sample_idx, "raw_response": raw,
            "parsed_response": _strip_leading_think(raw),
            "finish_reason": response.choices[0].finish_reason,
            "endpoint": endpoint, "seed": seed,
            "latency_s": time.monotonic() - started, "model": model,
        }
    except Exception as exc:
        return {
            "sample_id": sample_id, "pool_id": row["pool_id"], "variant": variant,
            "sample_idx": sample_idx, "raw_response": "", "parsed_response": "",
            "error": f"{type(exc).__name__}: {exc}",
            "endpoint": endpoint, "seed": seed,
            "latency_s": time.monotonic() - started, "model": model,
        }
    finally:
        client.close()


def generate(args: argparse.Namespace) -> None:
    urls = [part.strip().rstrip("/") for part in args.base_urls.split(",") if part.strip()]
    with open(args.input, encoding="utf-8") as handle:
        pools = [json.loads(line) for line in handle if line.strip()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            completed = {
                str(json.loads(line).get("sample_id")) for line in handle if line.strip()
            }
    work = [
        (row, variant, sample_idx)
        for row in pools
        for variant in ("question_first", "answer_first")
        for sample_idx in range(args.samples)
        if f"{row['pool_id']}:{variant}:{sample_idx}" not in completed
    ]
    counts = Counter()
    with output.open("a" if output.exists() else "w", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _call, urls, args.model, row, variant, sample_idx,
                    args.temperature, args.top_p, args.max_tokens, args.timeout,
                    args.enable_thinking,
                )
                for row, variant, sample_idx in work
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                counts["error" if result.get("error") else "completed"] += 1
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
    print(json.dumps({
        "output": str(output), "pools": len(pools), "new": len(work),
        "prior": len(completed), "result": dict(counts),
    }, sort_keys=True))


def summarize(args: argparse.Namespace) -> None:
    with open(args.pools, encoding="utf-8") as handle:
        pools = {
            row["pool_id"]: row for row in (json.loads(line) for line in handle if line.strip())
        }
    with open(args.generations, encoding="utf-8") as handle:
        generations = [json.loads(line) for line in handle if line.strip()]
    details = []
    for generation in generations:
        pool = pools[generation["pool_id"]]
        evidence = pool["evidence_pool"]
        label_map = evidence_label_map(evidence)
        parsed = generation.get("parsed_response") or ""
        question, answer, cited_ids = parse_candidate_details(
            parsed,
            qtype=pool["qtype"],
            allowed_evidence_ids={str(span["span_id"]) for span in evidence},
            evidence_label_map=label_map,
            require_evidence=True,
        )
        span_by_id = {str(span["span_id"]): span for span in evidence}
        cited = [span_by_id[span_id] for span_id in cited_ids if span_id in span_by_id]
        temporal_violation = (
            temporal_answer_contract_violation(answer, cited)
            if question and pool["qtype"] == "temporal" else None
        )
        format_violation = (
            proposer_format_contract_violation(question, answer)
            if question else None
        )
        evidence_text = " ".join(str(span.get("text") or "") for span in cited)
        details.append({
            **{key: generation.get(key) for key in (
                "sample_id", "pool_id", "variant", "sample_idx", "finish_reason",
                "raw_response", "parsed_response", "error",
            )},
            "qtype": pool["qtype"],
            "known_trap_pool": pool.get("known_trap_pool", False),
            "historical_question": pool.get("historical_question"),
            "historical_answer": pool.get("historical_answer"),
            "parse_valid": bool(question),
            "explicit_abstention": candidate_is_explicit_abstention(parsed, pool["qtype"]),
            "question": question,
            "answer": answer,
            "cited_evidence_ids": cited_ids,
            "format_violation": format_violation,
            "temporal_violation": temporal_violation,
            "answer_to_cited_evidence_lenient_f1": (
                token_f1_lenient(answer, evidence_text) if answer and evidence_text else None
            ),
            "answer_normalized": normalize_text(answer) if answer else None,
        })
    aggregates = {}
    for variant in ("question_first", "answer_first"):
        rows = [row for row in details if row["variant"] == variant]
        valid = [row for row in rows if row["parse_valid"]]
        temporal_valid = [row for row in valid if row["qtype"] == "temporal"]
        support_values = [
            row["answer_to_cited_evidence_lenient_f1"] for row in valid
            if row["answer_to_cited_evidence_lenient_f1"] is not None
        ]
        aggregates[variant] = {
            "rows": len(rows),
            "parse_valid_rate": statistics.mean(row["parse_valid"] for row in rows) if rows else None,
            "explicit_abstention_rate": statistics.mean(row["explicit_abstention"] for row in rows) if rows else None,
            "format_violation_rate_among_valid": (
                statistics.mean(row["format_violation"] is not None for row in valid) if valid else None
            ),
            "temporal_violation_rate_among_valid_temporal": (
                statistics.mean(row["temporal_violation"] is not None for row in temporal_valid)
                if temporal_valid else None
            ),
            "mean_answer_to_cited_evidence_lenient_f1": (
                statistics.mean(support_values) if support_values else None
            ),
            "by_qtype_valid_rate": {
                qtype: statistics.mean(row["parse_valid"] for row in rows if row["qtype"] == qtype)
                for qtype in sorted({row["qtype"] for row in rows})
            },
        }
    report = {"prompt_version": PROMPT_VERSION, "aggregates": aggregates, "details": details}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prompt_version": PROMPT_VERSION, "aggregates": aggregates}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--inputs", nargs="+", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--per-type", type=int, default=10)
    command.set_defaults(func=prepare)
    command = commands.add_parser("generate")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--base-urls", required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--samples", type=int, default=4)
    command.add_argument("--workers", type=int, default=16)
    command.add_argument("--temperature", type=float, default=0.8)
    command.add_argument("--top-p", type=float, default=0.95)
    command.add_argument("--max-tokens", type=int, default=2048)
    command.add_argument("--timeout", type=float, default=180.0)
    command.add_argument("--enable-thinking", action="store_true")
    command.set_defaults(func=generate)
    command = commands.add_parser("summarize")
    command.add_argument("--pools", required=True)
    command.add_argument("--generations", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
