#!/usr/bin/env python3
"""Paired inference-only A/B probe for the Stage-4 multi-hop proposer.

This deliberately does not initialize Ray, PPO, a memory server, or a writer.
It reconstructs V93's selected prefix memories and builds the current production
query-linked BM25 bundles, then generates once with
the pre-repair proposer contract and once with the current contract, and then
preserves current-policy Gate-A and leave-one-out Gate-MH diagnostics.

The two generation arms use the same trained checkpoint, evidence pool,
composition mode, sampling temperature, and request seed.  The intended A/B
difference is exactly the repair under test:

* old: the v51 multi-hop wording plus one mandatory random current turn;
* repaired: the current evidence-driven wording, no arbitrary target, and the
  compact current+historical raw bundle produced from a real per-turn search.

Gate B/C/D are intentionally outside this probe.  They test closed-corpus
supersession, no-memory answerability, and buffer novelty, not whether the
provided evidence can support the generated multi-hop question.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.live_proposer import (  # noqa: E402
    candidate_is_explicit_abstention,
    evidence_label_map,
    min_evidence_ids,
    parse_candidate_details,
    proposer_format_contract_violation,
)
from examples.memsp.audit_stage4_generation_architecture import (  # noqa: E402
    bm25_search_results,
    load_sessions,
    reconstruct_prefix_states,
)
from quarl.memsp.question_factory import render_search_result_json  # noqa: E402
from quarl.memsp.multihop_literal import (  # noqa: E402
    composition_endpoint_spans,
    relation_kinds_compatible,
)
from quarl.memsp.scoring import extract_answer, strict_text_equal  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    _combine_gate_a_verdict,
    _gate_answer_scores,
    _parse_candidate_verdict,
    _parse_composition_verdict,
    _parse_question_quality_verdict,
    strip_leading_think,
)


DEFAULT_ARTIFACT_GLOB = (
    "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
    "refresh2_replicate5_r1/proposer_candidates/step_*.jsonl"
)
DEFAULT_PREFIX = Path(
    "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
    "refresh2_replicate5_r1/prefix_refresh_trajectories/step_0020.jsonl"
)
DEFAULT_SESSIONS = Path("data/streams/locomo_sessions.parquet")
DEFAULT_OLD_MODULE = (
    REPO.parent
    / "SSP_staging.v51_fixed_full_20260823/quarl/memsp/live_proposer.py"
)

# V93's recorded reward fields show invalid_penalty=0, minimax 4s(1-s),
# token-F1, and coverage-gap disabled.  Appending the contract matters because
# the trained actor saw it during proposer rollouts.
V93_REWARD_CONTRACT = (
    "\n\nEXACT TRAINING REWARD FOR THIS RUN:\n"
    "- Your exact emitted JSON question and answer are graded. They are never repaired, "
    "canonicalized, or replaced with a judge-authored correction; a candidate that needs a "
    "correction is rejected.\n"
    "- Unparseable output or rejection by the format, solver-view quality, grounding, "
    "multi-hop necessity, temporal-answer, uniqueness, memory-necessity, or novelty gate gets "
    "reward 0.\n"
    "- For a valid selected question supported by post-write memory, let s be mean raw solver "
    "lenient token-F1 over memory-supported solver branches; reward = 4 * s * (1 - s).\n"
    "- A valid question that no post-write memory supports is excluded from proposer learning; "
    "it cannot earn difficulty reward from solver failure. A valid candidate that receives no "
    "solver slot is excluded from the proposer optimizer rather than blamed for capacity.\n"
    "Generate one grounded, unambiguous, searchable question whose difficulty comes from the "
    "memory reasoning task, not vagueness, conversational wording, or an unsupported answer."
)


def repaired_reward_contract() -> str:
    """Reconstruct the active default contract without initializing a trainer."""
    trainer = object.__new__(MemSPRayTrainer)
    trainer.qprop_reward_type = "intermediate_difficulty"
    trainer.qprop_invalid_penalty = 0.0
    trainer.qprop_coverage_gap_enable = False
    trainer.qprop_enable_gate_q = False
    trainer.qprop_enable_gate_mh = False
    trainer.qprop_gate_t_hard_reject = False
    trainer.qprop_gate_a_hard_reject = False
    trainer.qprop_gate_b_hard_reject = False
    trainer.qprop_gate_c_hard_reject = False
    trainer.qprop_gate_ab_joint_contradiction_hard_reject = False
    trainer.qprop_enable_gate_d = False
    return trainer._qproposer_reward_contract()


def stable_seed(*parts: Any, base: int) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return (int.from_bytes(digest, "big") ^ int(base)) & 0x7FFFFFFF


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_multi_hop_pools(pattern: str) -> list[dict]:
    paths = sorted(REPO.glob(pattern) if not Path(pattern).is_absolute() else Path("/").glob(pattern[1:]))
    if not paths:
        raise FileNotFoundError(f"artifact glob matched no files: {pattern}")
    rows = []
    seen = set()
    for path in paths:
        with path.open() as handle:
            for line in handle:
                rec = json.loads(line)
                if rec.get("qtype") != "multi_hop" or not rec.get("valid"):
                    continue
                old_spans = rec.get("candidate_evidence_pool") or []
                repaired_spans = rec.get("source_spans") or []
                repaired_kinds = {
                    span.get("source_kind") for span in repaired_spans
                }
                if (
                    len(old_spans) < 2
                    or len(repaired_spans) < 2
                    or not {"current", "historical"} <= repaired_kinds
                ):
                    continue
                mode = "aggregation" if int(rec.get("candidate_idx", 0)) % 2 else "bridge"
                pool_key = json.dumps(repaired_spans, sort_keys=True, ensure_ascii=False)
                key = (int(rec.get("step", 0)), rec.get("window_id"), mode, pool_key)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "artifact": str(path),
                    "step": int(rec.get("step", 0)),
                    "window_id": rec.get("window_id"),
                    "stream_id": rec.get("stream_id"),
                    "candidate_idx": int(rec.get("candidate_idx", 0)),
                    "composition_mode": mode,
                    "old_spans": old_spans,
                    "repaired_spans": repaired_spans,
                })
    return rows


def load_query_linked_multi_hop_pools(
    prefix_path: Path,
    sessions_path: Path,
    topk: int,
) -> list[dict]:
    """Construct fresh production bundles without survivor-selection bias."""
    from quarl.memsp.live_proposer import (
        exact_turn_spans,
        filter_multihop_bundles_by_raw_bridge,
        filter_multihop_search_results,
        frontier_multihop_bundles,
        multihop_evidence_bundles,
        multihop_search_queries,
    )

    stream_id, states, _replay = reconstruct_prefix_states(prefix_path)
    sessions = load_sessions(sessions_path, stream_id)
    if len(states) != len(sessions) + 1:
        raise RuntimeError("prefix-memory replay does not align with the raw sessions")
    rows = []
    for k, session in enumerate(sessions):
        entries = states[k]
        current = exact_turn_spans([session], "current")
        search_results = filter_multihop_search_results(
            current,
            bm25_search_results(
                entries, multihop_search_queries(current), topk
            ),
        )
        bundles = frontier_multihop_bundles(
            filter_multihop_bundles_by_raw_bridge(multihop_evidence_bundles(
                sessions[:k], entries, current, search_results,
                per_query_memory_limit=topk,
            ), backend="bm25")
        )
        for bundle_index, bundle in enumerate(bundles):
            spans = bundle["spans"]
            rows.append({
                "artifact": str(prefix_path),
                "step": 20,
                "window_id": f"{stream_id}::k{k}j1",
                "stream_id": stream_id,
                "candidate_idx": bundle_index,
                "composition_mode": (
                    "bridge" if bundle_index % 2 == 0 else "aggregation"
                ),
                # Keep evidence identical across arms. This isolates the old
                # forced-mode/random-target contract from the repaired prompt;
                # absolute repaired yield still measures the full new bundle.
                "old_spans": spans,
                "repaired_spans": spans,
                "evidence_bundle_id": bundle["bundle_id"],
                "current_context_spans": bundle["current_context_spans"],
            })
    return rows


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    by_step: dict[int, list[dict]] = defaultdict(list)
    rng = random.Random(seed)
    for row in rows:
        by_step[row["step"]].append(row)
    for group in by_step.values():
        rng.shuffle(group)
    chosen = []
    steps = sorted(by_step)
    while len(chosen) < min(n, len(rows)):
        made_progress = False
        for step in steps:
            if by_step[step] and len(chosen) < n:
                chosen.append(by_step[step].pop())
                made_progress = True
        if not made_progress:
            break
    return chosen


def choose_old_target(spec: dict, seed: int) -> str:
    current = [
        str(span["span_id"])
        for span in spec["old_spans"]
        if span.get("source_kind") == "current" and span.get("span_id")
    ]
    if not current:
        raise ValueError(f"multi-hop pool has no current turns: {spec['window_id']}")
    rng = random.Random(stable_seed(spec["step"], spec["window_id"], spec["candidate_idx"], base=seed))
    return rng.choice(sorted(current))


def message_text(message: Any) -> tuple[str, str]:
    content = str(getattr(message, "content", "") or "")
    reasoning = str(getattr(message, "reasoning_content", "") or "")
    if not reasoning:
        extra = getattr(message, "model_extra", None) or {}
        reasoning = str(extra.get("reasoning_content", "") or "")
    return content, reasoning


def call_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: float,
    enable_thinking: bool | None = None,
) -> dict:
    base_urls = [value.strip().rstrip("/") for value in base_url.split(",") if value.strip()]
    if not base_urls:
        raise ValueError("at least one base URL is required")
    selected_base_url = base_urls[int(seed) % len(base_urls)]
    client = OpenAI(base_url=selected_base_url, api_key="none", timeout=timeout, max_retries=2)
    started = time.monotonic()
    try:
        extra_body = {"top_k": -1, "repetition_penalty": 1.0}
        if enable_thinking is not None:
            # Query planning is a tiny serialization task and some Qwen3
            # checkpoints can spend the whole completion budget recursively
            # debating whether unseen search results exist. Semantic evidence
            # decisions keep native thinking enabled; only callers that opt in
            # here disable it for a bounded structural stage.
            extra_body["chat_template_kwargs"] = {
                "enable_thinking": bool(enable_thinking)
            }
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            seed=seed,
            extra_body=extra_body,
        )
        content, reasoning = message_text(response.choices[0].message)
        usage = response.usage
        return {
            "ok": True,
            "raw": content,
            "reasoning_content": reasoning,
            "latency_s": time.monotonic() - started,
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "finish_reason": response.choices[0].finish_reason,
            "base_url": selected_base_url,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "latency_s": time.monotonic() - started,
            "base_url": selected_base_url,
        }
    finally:
        client.close()


def parse_failure_reason(text: str, qtype: str, labels: dict[str, str]) -> str:
    stripped = strip_leading_think(text)
    if candidate_is_explicit_abstention(stripped):
        return "explicit_abstention"
    if "<think>" in text.lower() and "</think>" not in text.lower():
        return "unclosed_think"
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return "invalid_json"
    if not isinstance(obj, dict):
        return "not_object"
    if set(obj) != {"evidence_ids", "question", "answer"}:
        return "schema_fields"
    ids = obj.get("evidence_ids")
    if not isinstance(ids, list) or len(ids) < min_evidence_ids(qtype):
        return "too_few_evidence_ids"
    if any(not isinstance(value, str) or value not in labels for value in ids):
        return "unknown_evidence_id"
    if len(ids) != len(set(ids)):
        return "duplicate_evidence_id"
    q, a = obj.get("question"), obj.get("answer")
    if not isinstance(q, str) or not isinstance(a, str):
        return "question_answer_type"
    if not q.strip() or not a.strip():
        return "partial_empty_content"
    if a.strip().lower() in q.strip().lower():
        return "answer_leaked_in_question"
    return "other_contract_failure"


def build_generation_tasks(specs: list[dict], old_module: Any, seed: int) -> list[dict]:
    from quarl.memsp import live_proposer as repaired

    tasks = []
    for pair_idx, spec in enumerate(specs):
        old_target = choose_old_target(spec, seed)
        generation_seed = stable_seed("generation", pair_idx, spec["step"], spec["window_id"], base=seed)
        for arm, module, required, spans, composition_mode in (
            ("old_v51", old_module, [old_target], spec["old_spans"], spec["composition_mode"]),
            ("repaired", repaired, [], spec["repaired_spans"], "evidence_driven"),
        ):
            row = module.build_proposer_row(
                spec["window_id"],
                spec["stream_id"],
                "multi_hop",
                spans,
                index=pair_idx,
                composition_mode=composition_mode,
                required_evidence_ids=required,
                context_spans=spec.get("current_context_spans"),
            )
            row["prompt"][1]["content"] += (
                V93_REWARD_CONTRACT
                if arm == "old_v51" else repaired_reward_contract()
            )
            tasks.append({
                "pair_idx": pair_idx,
                "arm": arm,
                "qtype": "multi_hop",
                "step": spec["step"],
                "window_id": spec["window_id"],
                "stream_id": spec["stream_id"],
                "candidate_idx": spec["candidate_idx"],
                "composition_mode": composition_mode,
                "required_evidence_ids": required,
                "old_target": old_target,
                "spans": spans,
                "offered_span_count": len(spans),
                "prompt": row["prompt"],
                "generation_seed": generation_seed,
            })
    return tasks


def parse_generation(task: dict) -> None:
    result = task["generation"]
    if not result.get("ok"):
        task["parse_status"] = "request_error"
        return
    stripped = strip_leading_think(result["raw"])
    labels = evidence_label_map(task["spans"])
    q, a, evidence_ids = parse_candidate_details(
        stripped,
        qtype="multi_hop",
        allowed_evidence_ids={str(span["span_id"]) for span in task["spans"]},
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None:
        task["parse_status"] = parse_failure_reason(result["raw"], "multi_hop", labels)
        return
    by_id = {str(span["span_id"]): span for span in task["spans"]}
    cited = [by_id[evidence_id] for evidence_id in evidence_ids]
    if not any(span.get("source_kind") == "current" for span in cited):
        task["parse_status"] = "no_current_citation"
        return
    if task.get("arm") == "repaired" and not any(
        span.get("source_kind") == "historical" for span in cited
    ):
        task["parse_status"] = "no_historical_citation"
        return
    format_violation = production_format_violation(q, a)
    if format_violation is not None:
        task["parse_status"] = format_violation
        return
    task.update({
        "parse_status": "parsed",
        "question": q,
        "answer": a,
        "selected_evidence_ids": evidence_ids,
        "selected_spans": cited,
        "old_target_covered": task["old_target"] in evidence_ids,
        "citation_count": len(evidence_ids),
        "answer_words": len(re.findall(r"\w+", a)),
        "question_words": len(re.findall(r"\w+", q)),
    })


def production_format_violation(question: str, answer: str) -> str | None:
    """Mirror the deterministic proposer checks that run before Gate A.

    The live gate rejects prompt-local E-labels and references to numbered
    excerpts.  Keeping these checks in the probe prevents an LLM gate pass
    from inflating the reported production acceptance rate.
    """
    return proposer_format_contract_violation(question, answer)


def apply_production_format_contract(task: dict) -> None:
    """Apply current cheap production checks to saved probe records."""
    if task.get("parse_status") != "parsed":
        return
    violation = production_format_violation(
        str(task.get("question", "")), str(task.get("answer", ""))
    )
    if violation is not None:
        task["pre_production_format_parse_status"] = "parsed"
        task["parse_status"] = violation
        return


def quality_prompt(task: dict) -> list[dict]:
    information = render_search_result_json(task["selected_spans"])
    qtype = "multi_hop"
    typed_question = (
        f"<question_type>{qtype}</question_type>\n"
        f"<type_contract>{MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES[qtype]}</type_contract>\n"
        f"{task['question']}"
    )
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
                information_json=information,
                question=typed_question,
            ),
        },
    ]


def support_prompt(
    task: dict, spans: list[dict], *, ablation: bool = False,
) -> list[dict]:
    information = render_search_result_json(spans)
    template = (
        MemSPRayTrainer.SOLVER_ABLATION_VERIFICATION_TEMPLATE
        if ablation
        else MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
    )
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": template.format(
                information_json=information,
                question=task["question"],
                candidate_answer=task["answer"],
            ),
        },
    ]


def composition_prompt(task: dict) -> list[dict]:
    """Audit the exact selected endpoints without exposing the relation."""
    plan = task.get("plan") or task.get("literal_plan") or {}
    source_spans = task.get("selected_spans") or task.get("spans") or []
    endpoints = composition_endpoint_spans(plan, source_spans)
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": MemSPRayTrainer.SOLVER_COMPOSITION_VERIFICATION_TEMPLATE.format(
                information_json=render_search_result_json(
                    endpoints, include_provenance=True,
                ),
            ),
        },
    ]


def apply_gate_a(task: dict) -> None:
    quality = task["gate_a_quality"]
    support = task["gate_a_support"]
    if not quality.get("ok") or not support.get("ok"):
        task["gate_a"] = "request_error"
        return
    quality_verdict = _parse_question_quality_verdict(quality["raw"])
    hidden_prediction = extract_answer(quality["raw"]) or ""
    support_verdict = _parse_candidate_verdict(extract_answer(support["raw"]))
    lexical_f1, _, _ = _gate_answer_scores(
        hidden_prediction, task["answer"], task.get("qtype", "multi_hop")
    )
    hidden_exact = strict_text_equal(hidden_prediction, task["answer"])
    from quarl.memsp.live_proposer import (
        temporal_answer_contract_violation,
        temporal_answer_mechanically_supported,
    )
    temporal_contract_ok = (
        task.get("qtype") == "temporal"
        and temporal_answer_contract_violation(
            task["answer"], task.get("selected_spans", [])
        ) is None
    )
    verdict = _combine_gate_a_verdict(
        quality_verdict=quality_verdict,
        support_verdict=support_verdict,
        hidden_exact=hidden_exact,
        qtype=str(task.get("qtype", "")),
        temporal_contract_ok=temporal_contract_ok,
        temporal_mechanically_supported=(
            task.get("qtype") == "temporal"
            and temporal_answer_mechanically_supported(
                task["answer"], task.get("selected_spans", [])
            )
        ),
    )
    combined = (
        "pass" if verdict == "correct"
        else "fail" if verdict == "incorrect"
        else "inconclusive"
    )
    reason = (
        "question_quality_invalid" if quality_verdict == "invalid"
        else "support_correct" if support_verdict == "correct" and combined == "pass"
        else "hidden_exact_rescue" if hidden_exact and combined == "pass"
        else "temporal_protocol_rescue" if temporal_contract_ok and combined == "pass"
        else "candidate_support_incorrect" if combined == "fail"
        else "verifier_contract_inconclusive"
    )
    task.update({
        "gate_a": combined,
        "gate_a_reason": reason,
        "gate_a_quality_verdict": quality_verdict,
        "gate_a_support_verdict": support_verdict,
        "gate_a_hidden_prediction": hidden_prediction,
        "gate_a_hidden_f1": lexical_f1,
        "gate_a_hidden_strict_exact": hidden_exact,
    })


def apply_gate_mh(task: dict) -> None:
    composition_result = task.get("gate_mh_composition", {})
    composition_verdict = (
        _parse_composition_verdict(composition_result.get("raw", ""))
        if composition_result.get("ok") else None
    )
    plan = task.get("plan") or task.get("literal_plan") or {}
    proposed_relation = str(plan.get("relation_kind", ""))
    composition_required = proposed_relation in {
        "plan_to_outcome",
        "state_progression",
        "explicit_same_event_update",
        "explicit_causal_chain",
        "semantic_category_aggregation",
        "explicit_entity_refinement",
        "semantic_relation",
    }
    composition_pass = bool(
        not composition_required
        or (
            composition_verdict
            and composition_verdict["scope_link"] == "linked"
            and relation_kinds_compatible(
                composition_verdict["relation"], proposed_relation
            )
        )
    )
    verdicts = []
    for ablation in task.get("gate_mh_ablations", []):
        result = ablation["result"]
        verdict = (
            _parse_candidate_verdict(extract_answer(result["raw"]))
            if result.get("ok") else None
        )
        ablation["support_verdict"] = verdict
        verdicts.append(verdict)
    all_contract_valid = bool(verdicts) and all(
        verdict in {"correct", "incorrect"} for verdict in verdicts
    )
    any_answerable = any(verdict == "correct" for verdict in verdicts)
    task["gate_mh_composition_verdict"] = composition_verdict
    task["gate_mh_proposed_relation"] = proposed_relation
    task["gate_mh_composition_required"] = composition_required
    task["gate_mh"] = (
        "pass"
        if all_contract_valid and not any_answerable and composition_pass
        else "fail"
    )
    task["gate_mh_reason"] = (
        "composition_and_every_citation_necessary"
        if task["gate_mh"] == "pass"
        else "composition_relation_not_independently_recovered"
        if not composition_pass
        else "ablation_still_answerable"
        if any_answerable
        else "verifier_contract_invalid"
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def arm_summary(tasks: list[dict]) -> dict:
    generated = len(tasks)
    parse_counts = Counter(task.get("parse_status", "missing") for task in tasks)
    parsed = [task for task in tasks if task.get("parse_status") == "parsed"]
    coverage_excluded = [
        task for task in parsed
        if task.get("arm") == "old_v51" and not task.get("old_target_covered")
    ]
    gate_eligible = [task for task in parsed if task not in coverage_excluded]
    gate_a = Counter(task.get("gate_a", "not_run") for task in gate_eligible)
    a_passed = [task for task in gate_eligible if task.get("gate_a") == "pass"]
    gate_mh = Counter(task.get("gate_mh", "not_run") for task in a_passed)
    final = [task for task in a_passed if task.get("gate_mh") == "pass"]
    lo, hi = wilson(len(final), generated)
    return {
        "generated": generated,
        "parse_status": dict(parse_counts),
        "parsed": len(parsed),
        "parsed_rate": len(parsed) / max(1, generated),
        "coverage_target_excluded": len(coverage_excluded),
        "gate_eligible": len(gate_eligible),
        "gate_a": dict(gate_a),
        "gate_a_pass_generated_rate": len(a_passed) / max(1, generated),
        "gate_a_pass_parsed_rate": len(a_passed) / max(1, len(parsed)),
        "gate_mh_after_a": dict(gate_mh),
        "gate_a_and_mh_pass": len(final),
        "gate_a_and_mh_pass_rate": len(final) / max(1, generated),
        "gate_a_and_mh_pass_wilson95": [lo, hi],
        "mean_citations_parsed": (
            sum(task["citation_count"] for task in parsed) / len(parsed) if parsed else 0.0
        ),
        "mean_answer_words_parsed": (
            sum(task["answer_words"] for task in parsed) / len(parsed) if parsed else 0.0
        ),
        "mean_offered_spans": (
            sum(task.get("offered_span_count", len(task.get("spans", []))) for task in tasks)
            / max(1, generated)
        ),
        "parsed_current_plus_history": sum(
            any(span.get("source_kind") == "current" for span in task.get("selected_spans", []))
            and any(span.get("source_kind") == "historical" for span in task.get("selected_spans", []))
            for task in parsed
        ),
        "old_target_coverage_parsed": (
            sum(bool(task["old_target_covered"]) for task in parsed) / len(parsed)
            if parsed else 0.0
        ),
        "finish_reasons": dict(Counter(
            task.get("generation", {}).get("finish_reason", "error") for task in tasks
        )),
    }


def write_report(path: Path, summary: dict) -> None:
    old = summary["arms"]["old_v51"]
    new = summary["arms"]["repaired"]
    lines = [
        "# Stage-4 proposer prompt A/B probe",
        "",
        f"Checkpoint: `{summary['model']}`",
        f"Paired evidence pools: **{summary['pairs']}**",
        f"Temperature: {summary['temperature']}; generation max tokens: {summary['generation_max_tokens']}",
        "",
        "This is an inference-only proposer isolation probe. `Gate A + MH` means the fresh output "
        "passed the current candidate-hidden evidence audit and every cited span passed the "
        "leave-one-out necessity test. Gate B/C/D and memory/writer/solver-slot effects are not included.",
        "",
        "| arm | parsed | target-excluded | Gate A pass | Gate A + MH pass | 95% Wilson CI | abstain | malformed/other |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in (("old v51", old), ("repaired", new)):
        abstain = arm["parse_status"].get("explicit_abstention", 0)
        malformed = arm["generated"] - arm["parsed"] - abstain
        ci = arm["gate_a_and_mh_pass_wilson95"]
        lines.append(
            f"| {name} | {arm['parsed']}/{arm['generated']} "
            f"({arm['parsed_rate']:.1%}) | {arm['coverage_target_excluded']} | "
            f"{round(arm['gate_a_pass_generated_rate'] * arm['generated'])}/{arm['generated']} "
            f"({arm['gate_a_pass_generated_rate']:.1%}) | "
            f"{arm['gate_a_and_mh_pass']}/{arm['generated']} "
            f"({arm['gate_a_and_mh_pass_rate']:.1%}) | "
            f"[{ci[0]:.1%}, {ci[1]:.1%}] | {abstain} | {malformed} |"
        )
    lines += [
        "",
        "## Failure breakdown",
        "",
        "```json",
        json.dumps(summary["arms"], indent=2, sort_keys=True),
        "```",
        "",
        "## Paired outcome",
        "",
        "```json",
        json.dumps(summary["paired_outcomes"], indent=2, sort_keys=True),
        "```",
        "",
        "## Paired final-pass test",
        "",
        "```json",
        json.dumps(summary["paired_final_pass"], indent=2, sort_keys=True),
        "```",
    ]
    path.write_text("\n".join(lines) + "\n")


def paired_state(task: dict) -> str:
    if task.get("parse_status") != "parsed":
        return task.get("parse_status", "unknown")
    if task.get("arm") == "old_v51" and not task.get("old_target_covered"):
        return "coverage_target_fail"
    if task.get("gate_mh") == "pass":
        return "pass"
    if task.get("gate_a") == "pass" and task.get("gate_mh") == "fail":
        return "gate_mh_fail"
    if task.get("gate_a") == "fail":
        return "gate_a_fail"
    if task.get("gate_a") == "inconclusive":
        return "gate_a_inconclusive"
    return "not_gated"


def summarize_tasks(tasks: list[dict], metadata: dict) -> dict:
    arms = {
        arm: arm_summary([task for task in tasks if task["arm"] == arm])
        for arm in ("old_v51", "repaired")
    }
    paired = Counter()
    pair_ids = sorted({int(task["pair_idx"]) for task in tasks})
    for pair_idx in pair_ids:
        pair = {task["arm"]: task for task in tasks if int(task["pair_idx"]) == pair_idx}
        paired[f"{paired_state(pair['old_v51'])} -> {paired_state(pair['repaired'])}"] += 1
    paired_binary = []
    for pair_idx in pair_ids:
        pair = {task["arm"]: task for task in tasks if int(task["pair_idx"]) == pair_idx}
        paired_binary.append((
            paired_state(pair["old_v51"]) == "pass",
            paired_state(pair["repaired"]) == "pass",
        ))
    old_only = sum(old and not repaired for old, repaired in paired_binary)
    repaired_only = sum(repaired and not old for old, repaired in paired_binary)
    discordant = old_only + repaired_only
    tail = min(old_only, repaired_only)
    mcnemar_p = min(
        1.0,
        2.0 * sum(math.comb(discordant, i) for i in range(tail + 1))
        / (2 ** discordant),
    ) if discordant else 1.0
    bootstrap_rng = random.Random(int(metadata.get("seed", 0)) ^ 0x51A6E)
    bootstrap_diffs = []
    if paired_binary:
        for _ in range(20_000):
            sample = [
                paired_binary[bootstrap_rng.randrange(len(paired_binary))]
                for _ in paired_binary
            ]
            bootstrap_diffs.append(
                sum(float(repaired) - float(old) for old, repaired in sample)
                / len(sample)
            )
        bootstrap_diffs.sort()
        bootstrap_ci = [
            bootstrap_diffs[int(0.025 * len(bootstrap_diffs))],
            bootstrap_diffs[int(0.975 * len(bootstrap_diffs))],
        ]
    else:
        bootstrap_ci = [0.0, 0.0]
    return {
        **metadata,
        "pairs": len(pair_ids),
        "arms": arms,
        "paired_outcomes": dict(paired),
        "paired_final_pass": {
            "old_only": old_only,
            "repaired_only": repaired_only,
            "both_pass": sum(old and repaired for old, repaired in paired_binary),
            "neither_pass": sum(not old and not repaired for old, repaired in paired_binary),
            "repaired_minus_old_rate": (
                (repaired_only - old_only) / len(paired_binary)
                if paired_binary else 0.0
            ),
            "paired_bootstrap_diff_95": bootstrap_ci,
            "exact_mcnemar_p": mcnemar_p,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-glob", default=DEFAULT_ARTIFACT_GLOB)
    ap.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    ap.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--old-module", type=Path, default=DEFAULT_OLD_MODULE)
    ap.add_argument("--base-url", default="http://hkn0907:5005/v1")
    ap.add_argument("--model", default="v93-step20")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260825)
    ap.add_argument("--temperature", type=float, default=0.9)
    # V93's launch used TRAINABLE_MAX_NEW_TOKENS=4096 for both proposer and
    # solver verification. A legacy 400-token smoke cap truncates Qwen3 inside
    # <think> and measures the harness rather than the proposer contract.
    ap.add_argument("--generation-max-tokens", type=int, default=4096)
    ap.add_argument("--gate-max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/analysis/proposer_probe_v93"))
    ap.add_argument(
        "--summarize-records",
        type=Path,
        help="recompute funnel statistics from an existing records JSONL without inference",
    )
    args = ap.parse_args()

    if args.summarize_records:
        with args.summarize_records.open() as handle:
            tasks = [json.loads(line) for line in handle]
        for task in tasks:
            apply_production_format_contract(task)
        metadata = {
            "model": args.model,
            "base_url": args.base_url,
            "available_unique_pool_modes": None,
            "seed": args.seed,
            "temperature": args.temperature,
            "generation_max_tokens": args.generation_max_tokens,
            "gate_max_tokens": args.gate_max_tokens,
            "postprocessed_from": str(args.summarize_records),
        }
        summary = summarize_tasks(tasks, metadata)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        n_pairs = summary["pairs"]
        summary_path = args.output_dir / f"summary_n{n_pairs}.json"
        report_path = args.output_dir / f"REPORT_n{n_pairs}.md"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        write_report(report_path, summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"summary: {summary_path}\nreport: {report_path}")
        return

    old_module = load_module(args.old_module, "ssp_v51_live_proposer_probe")
    pools = load_query_linked_multi_hop_pools(
        args.prefix, args.sessions, args.topk
    )
    specs = stratified_sample(pools, args.samples, args.seed)
    tasks = build_generation_tasks(specs, old_module, args.seed)
    print(
        f"built {len(pools)} production query-linked multi-hop bundles; "
        f"probing {len(specs)} pairs",
        flush=True,
    )

    def generate(task: dict) -> dict:
        return call_chat(
            args.base_url,
            args.model,
            task["prompt"],
            temperature=args.temperature,
            max_tokens=args.generation_max_tokens,
            seed=task["generation_seed"],
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        generated = list(executor.map(generate, tasks))
    for task, result in zip(tasks, generated):
        task["generation"] = result
        parse_generation(task)
    print("generation parse:", Counter(task.get("parse_status") for task in tasks), flush=True)

    parsed = [
        task for task in tasks
        if task.get("parse_status") == "parsed"
        and not (
            task.get("arm") == "old_v51" and not task.get("old_target_covered")
        )
    ]
    gate_requests = []
    for task in parsed:
        gate_requests.extend([
            (task, "gate_a_quality", quality_prompt(task)),
            (task, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])

    def gate_call(item: tuple[dict, str, list[dict]]) -> dict:
        task, label, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.gate_max_tokens,
            seed=stable_seed("gate_a", label, task["pair_idx"], task["arm"], base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        gate_results = list(executor.map(gate_call, gate_requests))
    for (task, label, _), result in zip(gate_requests, gate_results):
        task[label] = result
    for task in parsed:
        apply_gate_a(task)
    print("gate A:", Counter(task.get("gate_a") for task in parsed), flush=True)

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

    def mh_call(item: tuple[dict, dict, list[dict]]) -> dict:
        task, ablation, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.gate_max_tokens,
            seed=stable_seed(
                "gate_mh", task["pair_idx"], task["arm"], ablation["removed_span_id"],
                base=args.seed,
            ),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        mh_results = list(executor.map(mh_call, mh_requests))
    for (_, ablation, _), result in zip(mh_requests, mh_results):
        ablation["result"] = result
    for task in parsed:
        if task.get("gate_a") == "pass":
            apply_gate_mh(task)
    print(
        "gate MH after A:",
        Counter(task.get("gate_mh") for task in parsed if task.get("gate_a") == "pass"),
        flush=True,
    )

    summary = summarize_tasks(tasks, {
        "model": args.model,
        "base_url": args.base_url,
        "available_unique_pool_modes": len(pools),
        "seed": args.seed,
        "temperature": args.temperature,
        "generation_max_tokens": args.generation_max_tokens,
        "gate_max_tokens": args.gate_max_tokens,
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"records_n{len(specs)}.jsonl"
    summary_path = args.output_dir / f"summary_n{len(specs)}.json"
    report_path = args.output_dir / f"REPORT_n{len(specs)}.md"
    with records_path.open("w") as handle:
        for task in tasks:
            serializable = {key: value for key, value in task.items() if key != "prompt"}
            handle.write(json.dumps(serializable, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_report(report_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}\nreport: {report_path}", flush=True)


if __name__ == "__main__":
    main()
