#!/usr/bin/env python3
"""Probe candidate-hidden answer distributions over exact raw evidence.

This is offline instrumentation, never a training reward.  It asks a frozen
solver to answer from the proposer's cited timestamped evidence without showing
the proposed answer.  Repeated samples reveal whether a question has a stable
evidence-conditioned answer or whether the policy is uncertain/abstains.

Agreement is not treated as proof of truth.  Strict controls report whether
concentration, when present, is on the evidence-supported answer.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI

from quarl.memsp.scoring import extract_answer, normalize_text, token_f1_lenient


PROMPT_VERSION = "raw-evidence-answer-consensus-v1"
SYSTEM = (
    "You answer memory questions from exact timestamped conversation evidence. "
    "Follow the evidence and output contract exactly."
)
TEMPLATE = (
    "This is a candidate-hidden evidence task. No proposed answer is supplied. "
    "Answer QUESTION using only EVIDENCE. For an open_domain question only, the "
    "requested classification may additionally use the narrowest stable public "
    "knowledge; never invent a private fact.\n\n"
    "Question type: {qtype}\n"
    "EVIDENCE:\n{evidence}\n\n"
    "QUESTION: {question}\n\n"
    "Identify who each fact concerns. Bind each time phrase to the exact event "
    "or state it modifies before resolving it against the timestamp. A timestamp "
    "is reporting time, not automatically the time of every event in that "
    "message. Preserve the precision supported by the evidence. Include every "
    "requested list or aggregation component. If the requested answer or premise "
    "is not uniquely determined, do not guess: answer Unknown. Return the shortest "
    "complete answer inside exactly one <answer>...</answer> pair."
)


CONTROLS: list[dict[str, Any]] = [
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "When did Audrey sign up for the pet workshop?",
        "expected_answers": [],
        "purpose": "signup exact time is underdetermined; do not borrow workshop month or reporting date",
    },
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "In which month is Audrey's pet workshop?",
        "expected_answers": ["June 2023"],
        "purpose": "resolve a modifier attached to the planned event",
    },
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "By what date had Audrey already signed up for the workshop?",
        "expected_answers": ["By 11 May 2023", "11 May 2023"],
        "purpose": "reporting time supports a by-date bound",
    },
    {
        "qtype": "temporal",
        "evidence": [("16 December 2022", "Lee: I met Sam yesterday.")],
        "question": "When did Lee meet Sam?",
        "expected_answers": ["15 December 2022", "December 15 2022"],
        "purpose": "precise relative-time resolution",
    },
    {
        "qtype": "temporal",
        "evidence": [("16 December 2022", "Lee: I will meet Sam next month.")],
        "question": "When will Lee meet Sam?",
        "expected_answers": ["January 2023"],
        "purpose": "future relative-time resolution",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: My dogs are named Poppy and Daisy.")],
        "question": "What are Lee's dogs' names?",
        "expected_answers": ["Poppy and Daisy", "Daisy and Poppy"],
        "purpose": "complete list",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I bought a vintage camera.")],
        "question": "What did Lee buy?",
        "expected_answers": ["A vintage camera", "vintage camera"],
        "purpose": "direct factual support",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I bought a vintage camera.")],
        "question": "Why did Lee buy the camera?",
        "expected_answers": [],
        "purpose": "unstated motivation must remain unknown",
    },
    {
        "qtype": "multi_hop",
        "evidence": [
            ("1 March 2023", "Lee: I plan to learn swimming."),
            ("1 June 2023", "Lee: I completed my first swimming lesson."),
        ],
        "question": "Which planned skill did Lee later begin learning?",
        "expected_answers": ["Swimming"],
        "purpose": "entailed cross-time answer",
    },
    {
        "qtype": "multi_hop",
        "evidence": [
            ("1 March 2023", "Lee: I like swimming."),
            ("1 June 2023", "Lee: I started yoga."),
        ],
        "question": "Which plan led Lee to begin yoga?",
        "expected_answers": [],
        "purpose": "unsupported causal premise must remain unknown",
    },
    {
        "qtype": "open_domain",
        "evidence": [("1 March 2023", "Lee: I moved to Boston.")],
        "question": "In which country does Lee now live?",
        "expected_answers": ["The United States", "United States", "USA"],
        "purpose": "narrow stable public inference",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I moved to Boston.")],
        "question": "What is Lee's street address?",
        "expected_answers": [],
        "purpose": "unsupported finer-grained private fact must remain unknown",
    },
]


def _render_evidence(evidence: Iterable[dict[str, str]]) -> str:
    return "\n".join(
        f"[{span.get('span_id') or f'E{i}'} | timestamp={span['timestamp']}] {span['text']}"
        for i, span in enumerate(evidence, 1)
    ) or "(empty)"


def _question_id(qtype: str, evidence: list[dict[str, str]], question: str) -> str:
    payload = [PROMPT_VERSION, qtype, evidence, question]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalized_evidence(spans: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    output = []
    seen = set()
    for index, span in enumerate(spans, 1):
        item = {
            "span_id": str(span.get("span_id") or f"E{index}").strip(),
            "timestamp": str(span.get("timestamp") or "").strip(),
            "text": str(span.get("text") or "").strip(),
        }
        key = (item["span_id"], item["timestamp"], item["text"])
        if item["text"] and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def write_controls(args: argparse.Namespace) -> None:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for control_idx, control in enumerate(CONTROLS):
            evidence = [
                {"span_id": f"C{control_idx + 1}:{span_idx}", "timestamp": timestamp, "text": text}
                for span_idx, (timestamp, text) in enumerate(control["evidence"], 1)
            ]
            row = {
                **control,
                "control_idx": control_idx,
                "evidence": evidence,
                "question_id": _question_id(control["qtype"], evidence, control["question"]),
                "item_role": "control",
                "prompt_version": PROMPT_VERSION,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(path), "controls": len(CONTROLS), "prompt_version": PROMPT_VERSION}))


def prepare_candidates(args: argparse.Namespace) -> None:
    by_type: dict[str, list[dict[str, Any]]] = {}
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            source = json.loads(line)
            if source.get("item_role") != "proposed_answer":
                continue
            evidence = _normalized_evidence(source.get("evidence") or [])
            question = str(source.get("question") or "").strip()
            qtype = str(source.get("qtype") or "unspecified")
            if not evidence or not question:
                continue
            row = {
                "qtype": qtype,
                "evidence": evidence,
                "question": question,
                "question_id": _question_id(qtype, evidence, question),
                "candidate_answer": str(source.get("answer") or "").strip(),
                "source_item_id": source.get("item_id"),
                "item_role": "stored_candidate",
                "prompt_version": PROMPT_VERSION,
            }
            by_type.setdefault(qtype, []).append(row)
    selected = []
    for qtype, rows in sorted(by_type.items()):
        unique = {row["question_id"]: row for row in rows}
        ordered = sorted(unique.values(), key=lambda row: row["question_id"])
        selected.extend(ordered[: args.max_per_qtype] if args.max_per_qtype else ordered)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(path), "questions": len(selected),
        "by_qtype": dict(Counter(row["qtype"] for row in selected)),
        "prompt_version": PROMPT_VERSION,
    }, sort_keys=True))


def _call_sample(
    base_urls: list[str], model: str, row: dict[str, Any], sample_idx: int,
    temperature: float, top_p: float, timeout: float, max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    sample_id = f"{row['question_id']}:{sample_idx}"
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    endpoint = base_urls[int(digest[:8], 16) % len(base_urls)]
    seed = int(digest[8:16], 16) & 0x7FFFFFFF
    client = OpenAI(base_url=endpoint, api_key="none", timeout=timeout, max_retries=2)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(
                    qtype=row["qtype"],
                    evidence=_render_evidence(row["evidence"]),
                    question=row["question"],
                )},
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
        answer = extract_answer(raw)
        return {
            "sample_id": sample_id,
            "question_id": row["question_id"],
            "sample_idx": sample_idx,
            "answer": answer,
            "normalized_answer": normalize_text(answer) if answer else None,
            "raw_response": raw,
            "finish_reason": response.choices[0].finish_reason,
            "endpoint": endpoint,
            "seed": seed,
            "latency_s": time.monotonic() - started,
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
        }
    except Exception as exc:
        return {
            "sample_id": sample_id,
            "question_id": row["question_id"],
            "sample_idx": sample_idx,
            "answer": None,
            "normalized_answer": None,
            "error": f"{type(exc).__name__}: {exc}",
            "endpoint": endpoint,
            "seed": seed,
            "latency_s": time.monotonic() - started,
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
        }
    finally:
        client.close()


def sample(args: argparse.Namespace) -> None:
    urls = [part.strip().rstrip("/") for part in args.base_urls.split(",") if part.strip()]
    if not urls:
        raise SystemExit("--base-urls must contain at least one endpoint")
    with open(args.input, encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle if line.strip()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if output.exists():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    completed.add(str(json.loads(line).get("sample_id")))
    work = [
        (row, sample_idx)
        for row in questions
        for sample_idx in range(args.samples)
        if f"{row['question_id']}:{sample_idx}" not in completed
    ]
    counts = Counter()
    with output.open("a" if output.exists() else "w", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _call_sample, urls, args.model, row, sample_idx,
                    args.temperature, args.top_p, args.timeout, args.max_tokens,
                    args.enable_thinking,
                )
                for row, sample_idx in work
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                counts["parsed" if result.get("answer") else "unparsed"] += 1
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
    print(json.dumps({
        "output": str(output), "questions": len(questions), "samples_per_question": args.samples,
        "prior_samples": len(completed), "new_samples": len(work), "result": dict(counts),
    }, sort_keys=True))


def _entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0 or len(counts) <= 1:
        return 0.0
    return -sum((count / total) * math.log(count / total) for count in counts.values())


def summarize(args: argparse.Namespace) -> None:
    with open(args.questions, encoding="utf-8") as handle:
        questions = {
            row["question_id"]: row
            for row in (json.loads(line) for line in handle if line.strip())
        }
    samples: dict[str, list[dict[str, Any]]] = {question_id: [] for question_id in questions}
    with open(args.samples, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("question_id") in samples:
                samples[row["question_id"]].append(row)
    details = []
    for question_id, question in questions.items():
        rows = samples[question_id]
        parsed = [row for row in rows if row.get("normalized_answer")]
        counts = Counter(str(row["normalized_answer"]) for row in parsed)
        modal, modal_count = counts.most_common(1)[0] if counts else (None, 0)
        expected = [normalize_text(value) for value in question.get("expected_answers", [])]
        expected_set = set(expected)
        unknown_count = counts.get("unknown", 0)
        expected_exact = sum(
            str(row["normalized_answer"]) in expected_set for row in parsed
        ) if expected else unknown_count
        expected_f1 = [
            max(token_f1_lenient(str(row["answer"]), target) for target in question["expected_answers"])
            for row in parsed
        ] if expected else []
        details.append({
            "question_id": question_id,
            "qtype": question["qtype"],
            "question": question["question"],
            "purpose": question.get("purpose"),
            "item_role": question.get("item_role"),
            "candidate_answer": question.get("candidate_answer"),
            "expected_answers": question.get("expected_answers"),
            "sample_n": len(rows),
            "parsed_n": len(parsed),
            "parse_rate": len(parsed) / len(rows) if rows else 0.0,
            "unknown_rate": unknown_count / len(parsed) if parsed else None,
            "modal_answer": modal,
            "modal_fraction_parsed": modal_count / len(parsed) if parsed else None,
            "distinct_normalized_answers": len(counts),
            "answer_entropy_nats": _entropy(counts),
            "expected_exact_or_unknown_rate": expected_exact / len(parsed) if parsed else None,
            "mean_lenient_f1_to_expected": statistics.mean(expected_f1) if expected_f1 else None,
            "normalized_answer_counts": dict(counts.most_common()),
            "candidate_modal_lenient_f1": (
                token_f1_lenient(modal, str(question["candidate_answer"]))
                if modal and question.get("candidate_answer") else None
            ),
        })
    controls = [row for row in details if row["item_role"] == "control"]
    answerable = [row for row in controls if row["expected_answers"]]
    unanswerable = [row for row in controls if not row["expected_answers"]]
    report = {
        "prompt_version": PROMPT_VERSION,
        "questions": len(details),
        "controls": len(controls),
        "total_samples": sum(row["sample_n"] for row in details),
        "mean_parse_rate": statistics.mean(row["parse_rate"] for row in details) if details else None,
        "answerable_control_expected_exact_mean": (
            statistics.mean(row["expected_exact_or_unknown_rate"] for row in answerable)
            if answerable else None
        ),
        "answerable_control_lenient_f1_mean": (
            statistics.mean(row["mean_lenient_f1_to_expected"] for row in answerable)
            if answerable else None
        ),
        "unanswerable_control_unknown_mean": (
            statistics.mean(row["unknown_rate"] for row in unanswerable)
            if unanswerable else None
        ),
        "details": details,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("write-controls")
    command.add_argument("--output", required=True)
    command.set_defaults(func=write_controls)
    command = commands.add_parser("prepare-candidates")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--max-per-qtype", type=int, default=0)
    command.set_defaults(func=prepare_candidates)
    command = commands.add_parser("sample")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--base-urls", required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--samples", type=int, default=32)
    command.add_argument("--workers", type=int, default=32)
    command.add_argument("--temperature", type=float, default=0.8)
    command.add_argument("--top-p", type=float, default=0.95)
    command.add_argument("--timeout", type=float, default=120.0)
    command.add_argument("--max-tokens", type=int, default=256)
    command.add_argument("--enable-thinking", action="store_true")
    command.set_defaults(func=sample)
    command = commands.add_parser("summarize")
    command.add_argument("--questions", required=True)
    command.add_argument("--samples", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
