"""Retrieval-free utilities for frozen-policy self-play gate probes.

This module intentionally owns no evidence selection.  Callers must supply the
exact immutable spans they want audited.  Keeping the OpenAI-compatible client
and Gate-A/MH prompt adapters here prevents a dense-only probe from importing a
legacy candidate-builder that happens to contain lexical/BM25 replay code.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from openai import OpenAI

from quarl.memsp.multihop_literal import composition_endpoint_spans
from quarl.memsp.question_factory import render_search_result_json
from quarl.memsp.scoring import (
    best_token_f1_canonical,
    extract_answer,
    strict_text_equal,
)
from quarl.trainer.ppo.memsp_ray_trainer import (
    MemSPRayTrainer,
    _combine_gate_a_verdict,
    _gate_answer_scores,
    _parse_candidate_verdict,
    _parse_composition_verdict,
    _parse_question_quality_verdict,
)


def stable_seed(*parts: Any, base: int) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return (int.from_bytes(digest, "big") ^ int(base)) & 0x7FFFFFFF


def _message_text(message: Any) -> tuple[str, str]:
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
    """Call only the supplied frozen-policy endpoint and retain truncation data."""
    base_urls = [
        value.strip().rstrip("/") for value in base_url.split(",") if value.strip()
    ]
    if not base_urls:
        raise ValueError("at least one base URL is required")
    selected_base_url = base_urls[int(seed) % len(base_urls)]
    client = OpenAI(
        base_url=selected_base_url, api_key="none", timeout=timeout, max_retries=2,
    )
    started = time.monotonic()
    try:
        extra_body = {"top_k": -1, "repetition_penalty": 1.0}
        if enable_thinking is not None:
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
        content, reasoning = _message_text(response.choices[0].message)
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


def quality_prompt(task: dict) -> list[dict]:
    qtype = str(task.get("qtype", "multi_hop"))
    information = render_search_result_json(task["selected_spans"])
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
    template = (
        MemSPRayTrainer.SOLVER_ABLATION_VERIFICATION_TEMPLATE
        if ablation else MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE
    )
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {
            "role": "user",
            "content": template.format(
                information_json=render_search_result_json(spans),
                question=task["question"],
                candidate_answer=task["answer"],
            ),
        },
    ]


def composition_prompt(task: dict) -> list[dict]:
    """Audit exact selected endpoints without exposing the proposed relation."""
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
    """Combine candidate-hidden quality and direct-support self-play verdicts."""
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
    canonical_f1 = best_token_f1_canonical(
        hidden_prediction, [task["answer"]]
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
        "gate_a_hidden_canonical_f1": canonical_f1,
        "gate_a_hidden_strict_exact": hidden_exact,
    })
