#!/usr/bin/env python3
"""Inference-only production Gate-B/C audit over saved fresh proposer rows."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    apply_gate_a,
    apply_gate_mh,
    call_chat,
    composition_prompt,
    quality_prompt,
    stable_seed,
    support_prompt,
)
from quarl.memsp.multihop_graph import semantic_node_ablation_views  # noqa: E402
from quarl.memsp.live_proposer import (  # noqa: E402
    question_requests_time,
    temporal_answer_contract_violation,
    temporal_answer_mechanically_supported,
)
from quarl.memsp.question_factory import (  # noqa: E402
    chronological_spans,
    render_search_result_json,
)
from quarl.memsp.multihop_literal import (  # noqa: E402
    configure_raw_session_dense_retriever,
    relation_kinds_compatible,
    search_raw_turns,
)
from quarl.memsp.scoring import extract_answer, strict_text_equal  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import (  # noqa: E402
    MemSPRayTrainer,
    _gate_answer_scores,
    _parse_candidate_verdict,
    _parse_composition_verdict,
    _parse_question_quality_verdict,
)


def load_sessions(path: Path) -> dict[str, list[dict]]:
    import pandas as pd

    frame = pd.read_parquet(path)
    streams = defaultdict(list)
    for row in frame.sort_values("session_idx").itertuples():
        streams[str(row.stream_id)].extend(json.loads(row.sessions))
    return dict(streams)


def window_sessions(task: dict, streams: dict[str, list[dict]]) -> list[dict]:
    all_sessions = streams[str(task["stream_id"])]
    match = re.search(r"::k(\d+)j(\d+)$", str(task["window_id"]))
    if not match:
        raise ValueError(f"cannot parse window id {task['window_id']!r}")
    k, j = int(match.group(1)), int(match.group(2))
    return all_sessions[: k + j]


def direct_answer_prompt(question: str, spans: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_VERIFICATION_TEMPLATE.format(
            information_json=render_search_result_json(spans),
            question=question,
        )},
    ]


def retrieve_dense_audit_spans(
    question: str, evidence_spans: list[dict], sessions: list[dict], *, limit: int = 20,
) -> tuple[list[dict], list[dict]]:
    """Return oracle-augmented Gate B view and the untouched dense view."""
    # Proposer provenance identifies exact raw turns (for example ``s4:13``).
    # The old Gate-B audit indexed non-overlapping three-turn chunks whose IDs
    # were only ``s4:0``, ``s4:3``, ... .  Comparing those chunk-start IDs with
    # exact-turn gold IDs made a retrieved turn look absent unless it happened
    # to be the first turn of its chunk.  Index the same immutable raw-turn unit
    # used by proposer provenance.  The dense retriever still attaches bounded
    # preceding context for coreference, without changing the target turn ID.
    corpus = chronological_spans(sessions, span_turns=1)
    retrieved, _raw = search_raw_turns(
        corpus, [question], topk=limit, limit=limit,
    )
    dense_by_id = {}
    for span in retrieved:
        for context in span.get("retrieval_context_spans", []):
            dense_by_id[str(context["span_id"])] = context
        dense_by_id[str(span["span_id"])] = {
            key: value for key, value in span.items()
            if key != "retrieval_context_spans"
        }
    wanted = {
        str(span["span_id"]): span
        for span in evidence_spans + list(dense_by_id.values())
    }
    position = {
        str(span["span_id"]): index for index, span in enumerate(corpus)
    }
    oracle_augmented = sorted(
        wanted.values(), key=lambda span: position.get(str(span["span_id"]), 10**9)
    )
    dense_only = sorted(
        dense_by_id.values(),
        key=lambda span: position.get(str(span["span_id"]), 10**9),
    )
    return oracle_augmented, dense_only


def corpus_quality_prompt(task: dict, spans: list[dict]) -> list[dict]:
    """Audit uniqueness/completeness against the bounded full-dialog view."""
    typed_question = (
        f"<question_type>{task['qtype']}</question_type>\n"
        f"<type_contract>{MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES[task['qtype']]}</type_contract>\n"
        f"{task['question']}"
    )
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
            information_json=render_search_result_json(spans),
            question=typed_question,
        )},
    ]


def candidate_support_prompt(task: dict, spans: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_CANDIDATE_VERIFICATION_TEMPLATE.format(
            information_json=render_search_result_json(spans),
            question=task["question"],
            candidate_answer=task["answer"],
        )},
    ]


def no_memory_prompt(question: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_NO_MEMORY_PRIOR_TEMPLATE.format(
            question=question,
        )},
    ]


def answer_equivalence_prompt(task: dict, prediction: str) -> list[dict]:
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_ANSWER_EQUIVALENCE_TEMPLATE.format(
            question=task["question"],
            candidate_answer=task["answer"],
            observed_answer=prediction,
        )},
    ]


def duplicate_diagnostics(tasks: list[dict], threshold: float = 0.7) -> dict:
    seen = []
    exact = 0
    near = 0
    groups = []
    for task in tasks:
        normalized = re.sub(r"\W+", " ", task["question"].lower()).strip()
        tokens = set(normalized.split())
        exact_matches = [old for old in seen if old[0] == normalized]
        near_matches = [
            old for old in seen
            if len(tokens & old[1]) / max(1, len(tokens | old[1])) >= threshold
        ]
        exact += bool(exact_matches)
        near += bool(near_matches)
        if exact_matches or near_matches:
            groups.append({
                "question": task["question"],
                "matches": [old[2] for old in near_matches],
            })
        seen.append((normalized, tokens, task["question"]))
    return {
        "threshold": threshold,
        "exact_repeat_rows": exact,
        "near_duplicate_rows": near,
        "examples": groups[:20],
    }


def normalize_qtype(task: dict) -> None:
    """Fill the one legacy probe omission without guessing arbitrary types."""
    if task.get("qtype"):
        return
    if task.get("composition_mode") is not None:
        task["qtype"] = "multi_hop"
        return
    raise ValueError(
        "gate record has no qtype and no multi-hop composition metadata: "
        f"pair_idx={task.get('pair_idx')!r}"
    )


def build_summary(tasks: list[dict], record_sources: list[str]) -> dict:
    summary = {}
    for qtype in sorted({task["qtype"] for task in tasks}):
        rows = [task for task in tasks if task["qtype"] == qtype]
        mh_required = qtype == "multi_hop"
        summary[qtype] = {
            "parsed": len(rows),
            "gate_a": dict(Counter(task.get("gate_a", "not_run") for task in rows)),
            "gate_mh": dict(Counter(
                task.get("gate_mh", "not_run") for task in rows
            )) if mh_required else {"not_applicable": len(rows)},
            "gate_b": dict(Counter(task["gate_b"] for task in rows)),
            "gate_b_dense_full_evidence_recall": dict(Counter(
                str(bool(task.get("gate_b_dense_full_evidence_recall"))).lower()
                for task in rows
            )),
            "gate_b_dense_hidden_exact": dict(Counter(
                str(bool(task.get("gate_b_dense_hidden_exact"))).lower()
                for task in rows
            )),
            "gate_b_dense_hidden_f1_ge_0_5": dict(Counter(
                str(float(task.get("gate_b_dense_hidden_f1", 0.0)) >= 0.5).lower()
                for task in rows
            )),
            "gate_c": dict(Counter(task["gate_c"] for task in rows)),
            "gate_t": dict(Counter(task["gate_t"] for task in rows)),
            "all_a_b_c_t_pass": sum(
                task.get("gate_a") == "pass"
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                for task in rows
            ),
            "all_strict_pass": sum(
                task.get("gate_a") == "pass"
                and (not mh_required or task.get("gate_mh") == "pass")
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                for task in rows
            ),
            "all_strict_pass_with_dense_recall": sum(
                task.get("gate_a") == "pass"
                and (not mh_required or task.get("gate_mh") == "pass")
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                and task.get("gate_b_dense_full_evidence_recall") is True
                for task in rows
            ),
            "all_strict_pass_with_dense_solver_f1_ge_0_5": sum(
                task.get("gate_a") == "pass"
                and (not mh_required or task.get("gate_mh") == "pass")
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                and task.get("gate_b_dense_full_evidence_recall") is True
                and float(task.get("gate_b_dense_hidden_f1", 0.0)) >= 0.5
                for task in rows
            ),
            "all_strict_pass_with_dense_solver_exact": sum(
                task.get("gate_a") == "pass"
                and (not mh_required or task.get("gate_mh") == "pass")
                and task["gate_b"] == "pass"
                and task["gate_c"] == "pass"
                and task["gate_t"] == "pass"
                and task.get("gate_b_dense_full_evidence_recall") is True
                and task.get("gate_b_dense_hidden_exact") is True
                for task in rows
            ),
        }
    summary["duplicate_diagnostic"] = duplicate_diagnostics(tasks)
    summary["scope"] = {
        "records": record_sources,
        "repaired_parse_valid_rows": len(tasks),
        "gate_b_mode": (
            "oracle_augmented_corpus_quality_with_separate_unmodified_dense_recall"
        ),
        "gate_c_mode": "candidate_hidden_public_prior_answer_equivalence",
        "gate_d_hard_reject": False,
        "gate_mh_hard_reject": True,
    }
    return summary


def apply_gate_outcomes(task: dict) -> None:
    quality_result = task.get("gate_b_quality", {})
    corpus_quality = (
        _parse_question_quality_verdict(quality_result.get("raw", ""))
        if quality_result.get("ok") else None
    )
    b_result = task["gate_b_support"]
    b_verdict = (
        _parse_candidate_verdict(extract_answer(b_result.get("raw", "")))
        if b_result.get("ok") else None
    )
    hidden_result = task["gate_b_hidden"]
    hidden_prediction = (
        extract_answer(hidden_result.get("raw", ""))
        if hidden_result.get("ok") else None
    )
    hidden_f1, _, _ = _gate_answer_scores(
        hidden_prediction or "", task["answer"], task["qtype"]
    )
    hidden_exact = strict_text_equal(hidden_prediction or "", task["answer"])
    temporal_mechanical = (
        task.get("qtype") == "temporal"
        and temporal_answer_mechanically_supported(
            task["answer"], task.get("selected_spans", [])
        )
    )
    task["gate_b_verdict"] = b_verdict
    task["gate_b_hidden_prediction"] = hidden_prediction
    task["gate_b_hidden_f1"] = hidden_f1
    task["gate_b_hidden_strict_exact"] = hidden_exact
    task["gate_b_quality_verdict"] = corpus_quality
    task["gate_b"] = (
        "fail" if corpus_quality == "invalid"
        else "pass" if b_verdict == "correct"
        or temporal_mechanical
        or (b_verdict == "incorrect" and hidden_exact)
        else "fail" if b_verdict == "incorrect"
        else "inconclusive"
    )
    task["gate_b_reason"] = (
        "corpus_quality_invalid" if corpus_quality == "invalid"
        else "support_correct" if b_verdict == "correct"
        else "temporal_mechanical_rescue" if temporal_mechanical
        else "hidden_exact_rescue" if b_verdict == "incorrect" and hidden_exact
        else "support_incorrect" if b_verdict == "incorrect"
        else "verifier_contract_inconclusive"
    )
    dense_hidden_result = task.get("gate_b_dense_hidden", {})
    dense_hidden_prediction = (
        extract_answer(dense_hidden_result.get("raw", ""))
        if dense_hidden_result.get("ok") else None
    )
    dense_hidden_f1, _, _ = _gate_answer_scores(
        dense_hidden_prediction or "", task["answer"], task["qtype"]
    )
    task["gate_b_dense_hidden_prediction"] = dense_hidden_prediction
    task["gate_b_dense_hidden_f1"] = dense_hidden_f1
    task["gate_b_dense_hidden_exact"] = strict_text_equal(
        dense_hidden_prediction or "", task["answer"]
    )
    c_result = task.get("gate_c_equivalence", {})
    c_verdict = (
        _parse_candidate_verdict(extract_answer(c_result.get("raw", "")))
        if c_result.get("ok") else None
    )
    task["gate_c_equivalence_verdict"] = c_verdict
    # Equivalent prior answer means memory was unnecessary: Gate C fails.
    task["gate_c"] = (
        "fail" if c_verdict == "correct"
        else "pass" if c_verdict == "incorrect"
        else "inconclusive"
    )
    temporal_violation = (
        temporal_answer_contract_violation(
            task["answer"], task.get("selected_spans", [])
        )
        if task["qtype"] == "temporal"
        or question_requests_time(task.get("question", ""))
        else None
    )
    task["gate_t"] = "fail" if temporal_violation is not None else "pass"
    task["gate_t_reason"] = temporal_violation


def write_results(output_dir: Path, tasks: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


def apply_graph_gate_mh(task: dict) -> None:
    """Require every hidden graph edge and semantic node to be necessary."""
    edge_checks = task.get("gate_mh_edge_compositions", [])
    edge_pass = bool(
        len(edge_checks) == len(task["plan"]["edges"])
        and all(item.get("passed") for item in edge_checks)
    )
    verdicts = []
    for ablation in task.get("gate_mh_ablations", []):
        result = ablation.get("result", {})
        verdict = (
            _parse_candidate_verdict(extract_answer(result.get("raw", "")))
            if result.get("ok") else None
        )
        ablation["support_verdict"] = verdict
        verdicts.append(verdict)
    all_contract_valid = (
        len(verdicts) == len(task["plan"]["nodes"])
        and all(verdict in {"correct", "incorrect"} for verdict in verdicts)
    )
    any_answerable = any(verdict == "correct" for verdict in verdicts)
    task["gate_mh"] = (
        "pass" if edge_pass and all_contract_valid and not any_answerable else "fail"
    )
    task["gate_mh_reason"] = (
        "every_graph_edge_supported_and_every_node_necessary"
        if task["gate_mh"] == "pass"
        else "one_or_more_graph_edges_not_independently_recovered"
        if not edge_pass
        else "graph_remains_answerable_after_node_removal"
        if any_answerable
        else "verifier_contract_invalid"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, action="append")
    parser.add_argument("--base-url")
    parser.add_argument(
        "--summarize-records",
        type=Path,
        help="rebuild per-qtype statistics from already evaluated gate records",
    )
    parser.add_argument("--model", default="trained")
    parser.add_argument("--sessions", type=Path, default=Path("data/streams/locomo_sessions.parquet"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--embedding-model", default="",
        help="Local dense encoder for Gate-B raw-session retrieval; BM25 is forbidden.",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument(
        "--target-qtype", default="",
        help="Optional qtype whose strict full-gate sample/rate must meet the target.",
    )
    parser.add_argument("--minimum-target-rows", type=int, default=0)
    parser.add_argument("--minimum-strict-approval-rate", type=float, default=0.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis/proposer_all_gates_v93"),
    )
    args = parser.parse_args()

    if args.summarize_records is not None:
        tasks = [
            json.loads(line)
            for line in args.summarize_records.read_text().splitlines()
            if line.strip()
        ]
        for task in tasks:
            normalize_qtype(task)
            apply_gate_outcomes(task)
        summary = build_summary(tasks, [str(args.summarize_records)])
        write_results(args.output_dir, tasks, summary)
        return
    if not args.records or not args.base_url:
        parser.error("--records and --base-url are required unless --summarize-records is used")
    if not args.embedding_model:
        parser.error("--embedding-model is required for dense-only Gate-B retrieval")
    configure_raw_session_dense_retriever(
        args.embedding_model, args.embedding_device
    )

    all_rows = []
    for path in args.records:
        all_rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    # Evaluate the repaired generation arm only. Old-arm A/B numbers belong to
    # the paired prompt comparison, not the acceptance estimate of the new pipeline.
    tasks = [
        row for row in all_rows
        if row.get("arm") == "repaired" and row.get("parse_status") == "parsed"
        and row.get("distinct_formatted_question", True)
    ]
    for task in tasks:
        normalize_qtype(task)
    streams = load_sessions(args.sessions)
    requests = []
    for index, task in enumerate(tasks):
        sessions = window_sessions(task, streams)
        corpus_b, corpus_b_dense = retrieve_dense_audit_spans(
            task["question"], task["selected_spans"], sessions
        )
        task["gate_b_corpus_span_ids"] = [span["span_id"] for span in corpus_b]
        task["gate_b_dense_span_ids"] = [span["span_id"] for span in corpus_b_dense]
        required_span_ids = {str(span["span_id"]) for span in task["selected_spans"]}
        dense_span_ids = {str(span["span_id"]) for span in corpus_b_dense}
        recalled = required_span_ids & dense_span_ids
        task["gate_b_dense_required_span_ids"] = sorted(required_span_ids)
        task["gate_b_dense_recalled_required_span_ids"] = sorted(recalled)
        task["gate_b_dense_evidence_recall"] = (
            len(recalled) / len(required_span_ids) if required_span_ids else 0.0
        )
        task["gate_b_dense_full_evidence_recall"] = (
            bool(required_span_ids) and recalled == required_span_ids
        )
        if task["qtype"] == "multi_hop":
            if "nodes" in task.get("plan", {}):
                task["gate_mh_edge_compositions"] = []
                for edge_index, edge_plan in enumerate(
                    task["plan"]["edge_literal_plans"]
                ):
                    requests.append((
                        index, f"gate_mh_composition::edge{edge_index}",
                        composition_prompt({
                            "plan": edge_plan,
                            "selected_spans": edge_plan["selected_spans"],
                        }),
                    ))
            else:
                requests.append(
                    (index, "gate_mh_composition", composition_prompt(task))
                )
        requests.extend([
            (index, "gate_a_quality", quality_prompt(task)),
            (
                index, "gate_a_support",
                support_prompt(task, task["selected_spans"]),
            ),
            (index, "gate_b_quality", corpus_quality_prompt(task, corpus_b)),
            (index, "gate_b_hidden", direct_answer_prompt(task["question"], corpus_b)),
            (
                index, "gate_b_dense_hidden",
                direct_answer_prompt(task["question"], corpus_b_dense),
            ),
            (index, "gate_b_support", candidate_support_prompt(task, corpus_b)),
            (index, "gate_c_prior", no_memory_prompt(task["question"])),
        ])
        task["gate_mh_ablations"] = []
        if "nodes" in task.get("plan", {}):
            for view in semantic_node_ablation_views(
                task["plan"], task["selected_spans"]
            ):
                ablation = {
                    "removed_node_id": view["removed_node_id"],
                    "removed_span_ids": view["removed_span_ids"],
                }
                task["gate_mh_ablations"].append(ablation)
                requests.append((
                    index, f"gate_mh::node{view['removed_node_id']}",
                    support_prompt(task, view["remaining_spans"], ablation=True),
                ))
        else:
            for removed in task["selected_spans"]:
                remaining = [
                    span for span in task["selected_spans"]
                    if span["span_id"] != removed["span_id"]
                ]
                ablation = {"removed_span_id": removed["span_id"]}
                task["gate_mh_ablations"].append(ablation)
                requests.append((
                    index,
                    f"gate_mh::{removed['span_id']}",
                    support_prompt(task, remaining, ablation=True),
                ))

    def invoke(item):
        index, label, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_bc", index, label, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(invoke, requests))
    for (index, label, _messages), result in zip(requests, results):
        if label.startswith("gate_mh_composition::edge"):
            edge_index = int(label.rsplit("edge", 1)[1])
            verdict = (
                _parse_composition_verdict(result.get("raw", ""))
                if result.get("ok") else None
            )
            proposed = tasks[index]["plan"]["edges"][edge_index][
                "relation_kind"
            ]
            tasks[index][label] = result
            tasks[index]["gate_mh_edge_compositions"].append({
                "edge_index": edge_index,
                "proposed_relation": proposed,
                "verdict": verdict,
                "passed": bool(
                    verdict and verdict["scope_link"] == "linked"
                    and relation_kinds_compatible(
                        verdict["relation"], proposed
                    )
                ),
                "result": result,
            })
            continue
        if label.startswith("gate_mh::"):
            removed_id = label.split("::", 1)[1]
            if removed_id.startswith("node"):
                node_id = removed_id[len("node"):]
                ablation = next(
                    item for item in tasks[index]["gate_mh_ablations"]
                    if str(item["removed_node_id"]) == node_id
                )
            else:
                ablation = next(
                    item for item in tasks[index]["gate_mh_ablations"]
                    if str(item["removed_span_id"]) == removed_id
                )
            ablation["result"] = result
        else:
            tasks[index][label] = result

    equivalence = []
    for index, task in enumerate(tasks):
        prior = task["gate_c_prior"]
        prediction = extract_answer(prior.get("raw", "")) if prior.get("ok") else None
        task["gate_c_prior_prediction"] = prediction
        if prediction is not None:
            equivalence.append((index, answer_equivalence_prompt(task, prediction)))

    def invoke_equivalence(item):
        index, messages = item
        return call_chat(
            args.base_url,
            args.model,
            messages,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=stable_seed("gate_c_equivalence", index, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        equivalence_results = list(executor.map(invoke_equivalence, equivalence))
    for (index, _messages), result in zip(equivalence, equivalence_results):
        tasks[index]["gate_c_equivalence"] = result

    for task in tasks:
        apply_gate_a(task)
        if "nodes" in task.get("plan", {}):
            apply_graph_gate_mh(task)
        else:
            apply_gate_mh(task)
        apply_gate_outcomes(task)

    summary = build_summary(tasks, [str(path) for path in args.records])
    if args.target_qtype:
        target = summary.get(args.target_qtype, {})
        rows = int(target.get("parsed", 0))
        approved = int(target.get("all_strict_pass", 0))
        approval_rate = approved / rows if rows else 0.0
        target["acceptance_target"] = {
            "minimum_rows": args.minimum_target_rows,
            "minimum_strict_approval_rate": args.minimum_strict_approval_rate,
            "row_count_passed": rows >= args.minimum_target_rows,
            "rate_passed": approval_rate >= args.minimum_strict_approval_rate,
            "strict_approval_rate": approval_rate,
            "target_met": (
                rows >= args.minimum_target_rows
                and approval_rate >= args.minimum_strict_approval_rate
            ),
        }
    write_results(args.output_dir, tasks, summary)
    if args.target_qtype and not summary[args.target_qtype]["acceptance_target"]["target_met"]:
        target = summary[args.target_qtype]
        raise RuntimeError(
            f"strict full-gate target not met for {args.target_qtype}: "
            f"rows={target['parsed']}, approved={target['all_strict_pass']}, "
            f"rate={target['acceptance_target']['strict_approval_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
