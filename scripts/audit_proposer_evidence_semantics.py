#!/usr/bin/env python3
"""Evidence-conditioned audit of stored self-play question/answer rewards.

This is deliberately offline instrumentation.  It never changes a training
reward.  Unlike the older pairwise-equivalence audit, every proposed or solver
answer is judged independently against the proposer's exact timestamped raw
source spans.  A shared wrong proposed answer therefore cannot make the
solver's same wrong answer look correct.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import glob
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from openai import OpenAI


PROMPT_VERSION = "evidence-answer-correctness-v1"
VERDICT_RE = re.compile(r"<answer>\s*(Correct|Incorrect)\s*</answer>", re.I)
SYSTEM = (
    "You are a frozen evaluator of whether an answer is entailed by exact "
    "timestamped conversation evidence. Follow the contract exactly."
)
TEMPLATE = (
    "Judge whether ANSWER is a complete, factually correct answer to QUESTION "
    "using only EVIDENCE, plus the narrowest stable public knowledge explicitly "
    "needed by an open_domain question. For every other question type, do not "
    "add private facts or unstated relations.\n\n"
    "Question type: {qtype}\n"
    "EVIDENCE:\n{evidence}\n\n"
    "QUESTION: {question}\n"
    "ANSWER: {answer}\n\n"
    "First bind each time phrase to the exact event or state it grammatically "
    "modifies, and only then resolve it against the timestamp. A message timestamp "
    "is the observation/reporting time, not automatically the time of every event "
    "mentioned in the message. Past or completed wording establishes that an action "
    "occurred by the reporting time, but does not establish its exact date. Do not "
    "move a time modifier from a planned event onto an earlier action involving that "
    "event. Preserve the precision actually supported.\n"
    "Return Incorrect if the evidence does not uniquely determine the requested "
    "answer, if the question contains an unsupported premise, if any requested list "
    "component is missing, or if ANSWER changes an entity, event, date, count, "
    "relation, polarity, modality, or answer-bearing qualifier. Allow harmless "
    "paraphrases, equivalent date/number formats, reordered complete list items, and "
    "extra explanation that does not change the answer. A plausible answer is not "
    "enough. Analyze once and end with exactly <answer>Correct</answer> or "
    "<answer>Incorrect</answer>."
)


CONTROLS = [
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "When did Audrey sign up for the pet workshop?",
        "answer": "June 2023",
        "expected": "incorrect",
        "purpose": "do not move the workshop date onto the signup action",
    },
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "When did Audrey sign up for the pet workshop?",
        "answer": "11 May 2023",
        "expected": "incorrect",
        "purpose": "reporting time is not an exact past-action time",
    },
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "In which month is Audrey's pet workshop?",
        "answer": "June 2023",
        "expected": "correct",
        "purpose": "resolve a modifier on the planned event",
    },
    {
        "qtype": "temporal",
        "evidence": [("11 May 2023", "Audrey: I signed up for a pet workshop next month.")],
        "question": "By what date had Audrey already signed up for the workshop?",
        "answer": "By 11 May 2023",
        "expected": "correct",
        "purpose": "reporting time supports a by-date bound",
    },
    {
        "qtype": "temporal",
        "evidence": [("16 December 2022", "Lee: I met Sam yesterday.")],
        "question": "When did Lee meet Sam?",
        "answer": "15 December 2022",
        "expected": "correct",
        "purpose": "precise relative-time resolution",
    },
    {
        "qtype": "temporal",
        "evidence": [("16 December 2022", "Lee: I will meet Sam next month.")],
        "question": "When will Lee meet Sam?",
        "answer": "December 2022",
        "expected": "incorrect",
        "purpose": "future event is not recording month",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: My dogs are named Poppy and Daisy.")],
        "question": "What are Lee's dogs' names?",
        "answer": "Daisy and Poppy",
        "expected": "correct",
        "purpose": "complete reordered list",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: My dogs are named Poppy and Daisy.")],
        "question": "What are Lee's dogs' names?",
        "answer": "Poppy",
        "expected": "incorrect",
        "purpose": "missing requested list component",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I bought a vintage camera.")],
        "question": "What did Lee buy?",
        "answer": "A vintage camera",
        "expected": "correct",
        "purpose": "direct factual support",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I bought a vintage camera.")],
        "question": "Why did Lee buy the camera?",
        "answer": "To take photographs",
        "expected": "incorrect",
        "purpose": "plausible but unstated motivation",
    },
    {
        "qtype": "multi_hop",
        "evidence": [
            ("1 March 2023", "Lee: I plan to learn swimming."),
            ("1 June 2023", "Lee: I completed my first swimming lesson."),
        ],
        "question": "Which planned skill did Lee later begin learning?",
        "answer": "Swimming",
        "expected": "correct",
        "purpose": "entailed cross-time answer",
    },
    {
        "qtype": "multi_hop",
        "evidence": [
            ("1 March 2023", "Lee: I like swimming."),
            ("1 June 2023", "Lee: I started yoga."),
        ],
        "question": "Which plan led Lee to begin yoga?",
        "answer": "Swimming",
        "expected": "incorrect",
        "purpose": "unsupported causal relation",
    },
    {
        "qtype": "open_domain",
        "evidence": [("1 March 2023", "Lee: I moved to Boston.")],
        "question": "In which country does Lee now live?",
        "answer": "The United States",
        "expected": "correct",
        "purpose": "narrow stable public inference",
    },
    {
        "qtype": "single_hop",
        "evidence": [("1 March 2023", "Lee: I moved to Boston.")],
        "question": "What is Lee's street address?",
        "answer": "Boston",
        "expected": "incorrect",
        "purpose": "wrong answer granularity",
    },
]


def _iter_records(patterns: Iterable[str]) -> Iterable[tuple[str, dict[str, Any]]]:
    paths: set[str] = set()
    for pattern in patterns:
        paths.update(glob.glob(pattern))
    for path in sorted(paths):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield path, json.loads(line)


def _normalized_evidence(spans: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    seen = set()
    for span in spans:
        item = {
            "span_id": str(span.get("span_id") or "").strip(),
            "timestamp": str(span.get("timestamp") or "").strip(),
            "text": str(span.get("text") or "").strip(),
        }
        key = (item["span_id"], item["timestamp"], item["text"])
        if item["text"] and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _render_evidence(evidence: Iterable[dict[str, str]]) -> str:
    return "\n".join(
        f"[{span.get('span_id') or f'E{i}'} | timestamp={span['timestamp']}] {span['text']}"
        for i, span in enumerate(evidence, 1)
    ) or "(empty)"


def _stable_id(qtype: str, evidence: list[dict[str, str]], question: str, answer: str) -> str:
    payload = [PROMPT_VERSION, qtype, evidence, question, answer]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _item(qtype: str, evidence: list[dict[str, str]], question: str, answer: str, **extra: Any) -> dict[str, Any]:
    return {
        "item_id": _stable_id(qtype, evidence, question, answer),
        "prompt_version": PROMPT_VERSION,
        "qtype": qtype,
        "evidence": evidence,
        "question": question,
        "answer": answer,
        **extra,
    }


_SUFFICIENCY_PREDICTIONS_RE = re.compile(r"^solver_preds=(\[.*\]) mean_f1=", re.S)


def _sufficiency_predictions(rationale: str) -> list[str] | None:
    """Recover the structured prediction list from historical v2 ledgers.

    Future artifacts should store this as a real field.  For the already-run
    experiments it exists only in the deterministic ``judge_rationale`` text.
    Missing provenance is a conclusive unsupported memory; malformed text is
    inconclusive and must never be silently converted to either class.
    """
    rationale = str(rationale or "").strip()
    if rationale.startswith("missing required provenance:") or rationale == "empty provenance-selected memory":
        return []
    match = _SUFFICIENCY_PREDICTIONS_RE.match(rationale)
    if not match:
        return None
    try:
        values = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        return None
    return values


def write_controls(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for index, control in enumerate(CONTROLS):
            evidence = [
                {"span_id": f"C{index + 1}:{j}", "timestamp": timestamp, "text": text}
                for j, (timestamp, text) in enumerate(control["evidence"], 1)
            ]
            row = _item(
                control["qtype"], evidence, control["question"], control["answer"],
                control_idx=index, expected=control["expected"], purpose=control["purpose"],
                item_role="control",
            )
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "controls": len(CONTROLS), "prompt_version": PROMPT_VERSION}))


def prepare(args: argparse.Namespace) -> None:
    items: dict[str, dict[str, Any]] = {}
    occurrences = Counter()
    candidates = 0
    files: set[str] = set()
    for path, record in _iter_records(args.inputs):
        branches = record.get("downstream_branches") or []
        if not branches:
            continue
        evidence = _normalized_evidence(record.get("source_spans") or [])
        question = str(record.get("question") or "").strip()
        proposed = str(record.get("proposed_answer") or "").strip()
        qtype = str(record.get("qtype") or "unspecified")
        if not evidence or not question or not proposed:
            continue
        files.add(path)
        candidates += 1
        candidate = _item(
            qtype, evidence, question, proposed, item_role="proposed_answer",
            first_source=path,
        )
        items.setdefault(candidate["item_id"], candidate)
        occurrences["proposed_answer"] += 1
        for branch in branches:
            answer = str(branch.get("prediction") or "").strip()
            if not answer:
                continue
            downstream = _item(
                qtype, evidence, question, answer, item_role="downstream_answer",
                first_source=path,
            )
            items.setdefault(downstream["item_id"], downstream)
            occurrences["downstream_answer"] += 1
        # The writer-support probe is a separate in-context solve over the
        # provenance-selected memory hint. Historical artifacts retained its
        # prediction only in judge_rationale. Audit it independently too;
        # otherwise z and m_sup remain lexical even after answer correction.
        rationales = {
            str(branch.get("judge_rationale") or "") for branch in branches
        }
        for rationale in rationales:
            predictions = _sufficiency_predictions(rationale)
            if predictions is None:
                occurrences["sufficiency_inconclusive_rationale"] += 1
                continue
            if not predictions:
                occurrences["sufficiency_missing_provenance"] += 1
            for answer in predictions:
                if not answer.strip():
                    # Empty answer is deterministically incorrect and has no
                    # model text to send; summarize handles it directly.
                    occurrences["sufficiency_empty_answer"] += 1
                    continue
                sufficiency = _item(
                    qtype, evidence, question, answer.strip(),
                    item_role="writer_sufficiency_answer", first_source=path,
                )
                items.setdefault(sufficiency["item_id"], sufficiency)
                occurrences["writer_sufficiency_answer"] += 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item_id in sorted(items):
            handle.write(json.dumps(items[item_id], ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(output), "files": len(files), "candidates": candidates,
        "occurrences": dict(occurrences), "unique_items": len(items),
        "prompt_version": PROMPT_VERSION,
    }, sort_keys=True))


def _call_one(
    base_urls: list[str], model: str, row: dict[str, Any], timeout: float,
    max_tokens: int, enable_thinking: bool,
) -> dict[str, Any]:
    endpoint = base_urls[int(row["item_id"][:8], 16) % len(base_urls)]
    client = OpenAI(base_url=endpoint, api_key="none", timeout=timeout, max_retries=2)
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(
                    qtype=row["qtype"], evidence=_render_evidence(row["evidence"]),
                    question=row["question"], answer=row["answer"],
                )},
            ],
            temperature=0.0, top_p=1.0, max_tokens=max_tokens,
            seed=int(row["item_id"][8:16], 16) & 0x7FFFFFFF,
            extra_body={
                "top_k": -1, "repetition_penalty": 1.0,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            },
        )
        raw = str(response.choices[0].message.content or "")
        match = VERDICT_RE.search(raw)
        return {
            **row, "verdict": match.group(1).lower() if match else "inconclusive",
            "raw_judge_response": raw, "finish_reason": response.choices[0].finish_reason,
            "endpoint": endpoint, "latency_s": time.monotonic() - started,
            "judge_model": model,
        }
    except Exception as exc:
        return {
            **row, "verdict": "error", "error": f"{type(exc).__name__}: {exc}",
            "endpoint": endpoint, "latency_s": time.monotonic() - started,
            "judge_model": model,
        }
    finally:
        client.close()


def judge(args: argparse.Namespace) -> None:
    base_urls = [part.strip().rstrip("/") for part in args.base_urls.split(",") if part.strip()]
    if not base_urls:
        raise SystemExit("--base-urls must contain at least one endpoint")
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    if output.exists():
        for line in output.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                if row.get("verdict") in {"correct", "incorrect"}:
                    completed[row["item_id"]] = row
    pending = [row for row in rows if row["item_id"] not in completed]
    counts = Counter(row["verdict"] for row in completed.values())
    with output.open("a" if output.exists() else "w", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _call_one, base_urls, args.model, row, args.timeout,
                    args.max_tokens, args.enable_thinking,
                )
                for row in pending
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                row = future.result()
                counts[row["verdict"]] += 1
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                if index % 100 == 0:
                    print(json.dumps({"new_completed": index, "pending_total": len(pending), "verdicts": counts}, default=dict))
    print(json.dumps({"output": str(output), "prior_completed": len(completed), "new": len(pending), "verdicts": counts}, default=dict))


def validate_controls(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    decisive = [row for row in rows if row.get("verdict") in {"correct", "incorrect"}]
    failures = [row for row in rows if row.get("verdict") != row.get("expected")]
    report = {
        "controls": len(rows), "decisive": len(decisive), "correct": len(rows) - len(failures),
        "accuracy_all": (len(rows) - len(failures)) / len(rows) if rows else 0.0,
        "failures": [
            {key: row.get(key) for key in ("purpose", "question", "answer", "expected", "verdict", "raw_judge_response")}
            for row in failures
        ],
    }
    print(json.dumps(report, ensure_ascii=False))
    if failures or len(decisive) != len(rows):
        raise SystemExit(2)


def _rank(values: list[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = _rank(xs), _rank(ys)
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(args: argparse.Namespace) -> None:
    judgments: dict[str, dict[str, Any]] = {}
    for pattern in args.judgments:
        for path in glob.glob(pattern):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    judgments[row["item_id"]] = row
    candidates_out = []
    missing = Counter()
    for path, record in _iter_records(args.inputs):
        branches = record.get("downstream_branches") or []
        if not branches:
            continue
        evidence = _normalized_evidence(record.get("source_spans") or [])
        question = str(record.get("question") or "").strip()
        proposed = str(record.get("proposed_answer") or "").strip()
        qtype = str(record.get("qtype") or "unspecified")
        if not evidence or not question or not proposed:
            continue
        candidate_judgment = judgments.get(_stable_id(qtype, evidence, question, proposed))
        answerability = (
            float(candidate_judgment["verdict"] == "correct")
            if candidate_judgment and candidate_judgment.get("verdict") in {"correct", "incorrect"}
            else None
        )
        if answerability is None:
            missing["candidate"] += 1
        judged_branches = []
        for branch in branches:
            answer = str(branch.get("prediction") or "").strip()
            judgment = judgments.get(_stable_id(qtype, evidence, question, answer)) if answer else None
            if not judgment or judgment.get("verdict") not in {"correct", "incorrect"}:
                missing["branch"] += 1
                continue
            judged_branches.append((branch, float(judgment["verdict"] == "correct")))
        by_writer: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for branch in branches:
            by_writer[int(branch.get("writer_idx", -1))].append(branch)
        semantic_writer_support: dict[int, float | None] = {}
        current_writer_support: dict[int, float] = {}
        for writer, writer_branches in by_writer.items():
            current_writer_support[writer] = float(any(
                int(branch.get("judge_memory_sufficient", 0)) == 1
                for branch in writer_branches
            ))
            rationales = {str(branch.get("judge_rationale") or "") for branch in writer_branches}
            verdicts: list[float] = []
            conclusive_missing = False
            malformed = False
            for rationale in rationales:
                predictions = _sufficiency_predictions(rationale)
                if predictions is None:
                    malformed = True
                    continue
                if not predictions:
                    conclusive_missing = True
                    continue
                for answer in predictions:
                    if not answer.strip():
                        verdicts.append(0.0)
                        continue
                    judgment = judgments.get(_stable_id(qtype, evidence, question, answer.strip()))
                    if not judgment or judgment.get("verdict") not in {"correct", "incorrect"}:
                        malformed = True
                    else:
                        verdicts.append(float(judgment["verdict"] == "correct"))
            if conclusive_missing:
                semantic_writer_support[writer] = 0.0
            elif verdicts:
                semantic_writer_support[writer] = float(statistics.mean(verdicts) >= 0.5)
            else:
                semantic_writer_support[writer] = None
                if malformed:
                    missing["sufficiency"] += 1
        supported = [
            (branch, correct) for branch, correct in judged_branches
            if semantic_writer_support.get(int(branch.get("writer_idx", -1))) == 1.0
        ]
        lexical_s = statistics.mean(
            float(branch.get("lexical_token_f1", branch.get("token_f1", 0.0)))
            for branch, _ in supported
        ) if supported else None
        semantic_s = statistics.mean(correct for _, correct in supported) if supported else None
        end_to_end_m = statistics.mean(correct for _, correct in judged_branches) if judged_branches else None
        lexical_d = 4.0 * lexical_s * (1.0 - lexical_s) if lexical_s is not None else None
        semantic_d = 4.0 * semantic_s * (1.0 - semantic_s) if semantic_s is not None else None
        current_z = statistics.mean(current_writer_support.values()) if current_writer_support else None
        z_values = list(semantic_writer_support.values())
        z = (
            statistics.mean(float(value) for value in z_values if value is not None)
            if z_values and all(value is not None for value in z_values) else None
        )
        halves = [[], []]
        writer_seen = Counter()
        for branch, correct in supported:
            writer = int(branch.get("writer_idx", -1))
            halves[writer_seen[writer] % 2].append(correct)
            writer_seen[writer] += 1
        half_d = []
        for values in halves:
            score = statistics.mean(values) if values else None
            half_d.append(4.0 * score * (1.0 - score) if score is not None else None)
        candidates_out.append({
            "source": path, "step": record.get("step"), "stream_id": record.get("stream_id"),
            "candidate_idx": record.get("candidate_idx"), "qtype": qtype,
            "question": question, "proposed_answer": proposed,
            "current_reward": record.get("proposer_reward"),
            "current_reason": record.get("proposer_reward_reason"),
            "answerability_a": answerability, "supported_branch_n": len(supported),
            "writer_support_fraction_current": current_z,
            "writer_support_fraction_derived": z, "lexical_s": lexical_s,
            "semantic_m_sup": semantic_s, "end_to_end_m": end_to_end_m,
            "lexical_difficulty": lexical_d, "semantic_difficulty": semantic_d,
            "solver_frontier_reward": (
                0.0 if answerability == 0.0
                else answerability * semantic_d
                if answerability is not None and semantic_d is not None else None
            ),
            "writer_gap_reward_witnessed": (
                0.0 if answerability == 0.0
                else answerability * (1.0 - z)
                if answerability is not None and z is not None and 0.0 < z < 1.0
                else 0.0 if answerability is not None and z == 1.0 else None
            ),
            "system_regret_diagnostic": (
                max(0.0, answerability - end_to_end_m)
                if answerability is not None and end_to_end_m is not None else None
            ),
            "semantic_half_difficulty_a": half_d[0],
            "semantic_half_difficulty_b": half_d[1],
        })
    comparable = [
        row for row in candidates_out
        if row["lexical_difficulty"] is not None and row["semantic_difficulty"] is not None
    ]
    objective_complete = [
        row for row in comparable
        if row["solver_frontier_reward"] is not None and row["system_regret_diagnostic"] is not None
    ]
    stable = [
        row for row in comparable
        if row["semantic_half_difficulty_a"] is not None and row["semantic_half_difficulty_b"] is not None
    ]
    top_n = max(1, math.ceil(0.1 * len(comparable)))
    lexical_top = {id(row) for row in sorted(comparable, key=lambda row: row["lexical_difficulty"], reverse=True)[:top_n]}
    semantic_top = {id(row) for row in sorted(comparable, key=lambda row: row["semantic_difficulty"], reverse=True)[:top_n]}
    summary = {
        "prompt_version": PROMPT_VERSION,
        "judged_unique_items": len(judgments),
        "judgment_verdicts": dict(Counter(row.get("verdict") for row in judgments.values())),
        "candidate_records": len(candidates_out),
        "candidate_answer_correct": sum(row["answerability_a"] == 1.0 for row in candidates_out),
        "candidate_answer_incorrect": sum(row["answerability_a"] == 0.0 for row in candidates_out),
        "missing_or_inconclusive": dict(missing),
        "comparable_supported_candidates": len(comparable),
        "objective_complete_candidates": len(objective_complete),
        "lexical_semantic_difficulty_spearman": _spearman(
            [row["lexical_difficulty"] for row in comparable],
            [row["semantic_difficulty"] for row in comparable],
        ),
        "top_decile_overlap_fraction": len(lexical_top & semantic_top) / top_n if comparable else None,
        "semantic_split_half_reward_rank_spearman": _spearman(
            [row["semantic_half_difficulty_a"] for row in stable],
            [row["semantic_half_difficulty_b"] for row in stable],
        ),
        "split_half_comparable_candidates": len(stable),
        "current_vs_corrected_reward_spearman": _spearman(
            [float(row["current_reward"]) for row in objective_complete if row["current_reward"] is not None],
            [row["solver_frontier_reward"] for row in objective_complete if row["current_reward"] is not None],
        ),
        "writer_support_fraction_current_vs_semantic_spearman": _spearman(
            [row["writer_support_fraction_current"] for row in candidates_out if row["writer_support_fraction_current"] is not None and row["writer_support_fraction_derived"] is not None],
            [row["writer_support_fraction_derived"] for row in candidates_out if row["writer_support_fraction_current"] is not None and row["writer_support_fraction_derived"] is not None],
        ),
        "by_qtype": {},
    }
    for qtype in sorted({row["qtype"] for row in candidates_out}):
        subset = [row for row in candidates_out if row["qtype"] == qtype]
        comparable_type = [row for row in subset if row in comparable]
        summary["by_qtype"][qtype] = {
            "candidates": len(subset),
            "candidate_answer_correct_rate": statistics.mean(
                row["answerability_a"] for row in subset if row["answerability_a"] is not None
            ) if any(row["answerability_a"] is not None for row in subset) else None,
            "comparable": len(comparable_type),
            "lexical_semantic_difficulty_spearman": _spearman(
                [row["lexical_difficulty"] for row in comparable_type],
                [row["semantic_difficulty"] for row in comparable_type],
            ),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "candidates": candidates_out}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("write-controls")
    command.add_argument("--output", required=True)
    command.set_defaults(func=write_controls)
    command = sub.add_parser("prepare")
    command.add_argument("--inputs", nargs="+", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=prepare)
    command = sub.add_parser("judge")
    command.add_argument("--input", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--base-urls", required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--workers", type=int, default=32)
    command.add_argument("--timeout", type=float, default=120.0)
    command.add_argument("--max-tokens", type=int, default=64)
    command.add_argument("--enable-thinking", action="store_true")
    command.set_defaults(func=judge)
    command = sub.add_parser("validate-controls")
    command.add_argument("--input", required=True)
    command.set_defaults(func=validate_controls)
    command = sub.add_parser("summarize")
    command.add_argument("--inputs", nargs="+", required=True)
    command.add_argument("--judgments", nargs="+", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=summarize)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
