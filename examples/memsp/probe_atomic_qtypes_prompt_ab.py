#!/usr/bin/env python3
"""Inference-only paired proposer probe for single-hop, temporal, and retention.

No Ray, PPO, writer, optimizer, or memory server is started. Evidence views are
reconstructed with the current production builders from V93's saved selected
prefix-memory transactions and the raw LoCoMo sessions. Each pair uses the same
trained checkpoint, evidence, seed, and sampling
temperature; only the old V51 versus current generation contract differs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from examples.memsp.audit_stage4_generation_architecture import (  # noqa: E402
    reconstruct_prefix_states,
)
from examples.memsp.probe_proposer_prompt_ab import (  # noqa: E402
    V93_REWARD_CONTRACT,
    apply_gate_a,
    call_chat,
    load_module,
    parse_failure_reason,
    repaired_reward_contract,
    stable_seed,
    strip_leading_think,
    support_prompt,
)
from quarl.memsp.live_proposer import (  # noqa: E402
    build_proposer_row,
    candidate_is_explicit_abstention,
    evidence_label_map,
    exact_turn_spans,
    parse_candidate_details,
    proposer_format_contract_violation,
    raw_retention_evidence_bundles,
    stage4_evidence_pool,
    temporal_answer_is_bare_relative,
)
from quarl.memsp.question_factory import render_search_result_json  # noqa: E402
from quarl.trainer.ppo.memsp_ray_trainer import MemSPRayTrainer  # noqa: E402


QTYPES = ("single_hop", "temporal", "retention")
DEFAULT_GLOB = (
    "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
    "refresh2_replicate5_r1/proposer_candidates/step_*.jsonl"
)
DEFAULT_PREFIX = Path(
    "outputs/overfit_stage4_v93_fullconv41_fixed_rawf1_costbatch_"
    "refresh2_replicate5_r1/prefix_refresh_trajectories/step_0020.jsonl"
)
DEFAULT_OLD_MODULE = (
    REPO.parent
    / "SSP_staging.v51_fixed_full_20260823/quarl/memsp/live_proposer.py"
)


def load_sessions(path: Path) -> dict[str, list[dict]]:
    frame = pd.read_parquet(path)
    streams: dict[str, list[dict]] = {}
    for row in frame.sort_values("session_idx").itertuples():
        streams.setdefault(str(row.stream_id), []).extend(json.loads(row.sessions))
    return streams


def artifact_paths(pattern: str) -> list[Path]:
    if Path(pattern).is_absolute():
        return sorted(Path("/").glob(pattern[1:]))
    return sorted(REPO.glob(pattern))


def load_specs(
    stream_ids: list[str],
    streams: dict[str, list[dict]],
    samples_per_type: int,
    seed: int,
    qtypes: tuple[str, ...] = QTYPES,
) -> list[dict]:
    """Build writer-independent qtype-native views, stratified by stream."""
    if not stream_ids:
        raise ValueError("at least one raw conversation stream is required")
    missing = sorted(set(stream_ids) - set(streams))
    if missing:
        raise ValueError(f"raw session streams not found: {missing}")
    by_stream_type = {
        stream_id: {qtype: [] for qtype in QTYPES}
        for stream_id in stream_ids
    }
    for stream_id in stream_ids:
        sessions = streams[stream_id]
        by_type = by_stream_type[stream_id]
        for k, session in enumerate(sessions):
            prefix, new = sessions[:k], [session]
            window_id = f"{stream_id}::k{k}j1"
            for qtype in ("single_hop", "temporal"):
                try:
                    spans, context, _distance = stage4_evidence_pool(
                        prefix, new, qtype, random.Random(k), memory_entries=None
                    )
                except ValueError:
                    continue
                by_type[qtype].append({
                    "qtype": qtype,
                    "step": 20,
                    "window_id": window_id,
                    "stream_id": stream_id,
                    "spans": spans,
                    "context_spans": context,
                    "learned_memory_used_for_generation": False,
                })
            for bundle in raw_retention_evidence_bundles(prefix, new):
                by_type["retention"].append({
                    "qtype": "retention",
                    "step": 20,
                    "window_id": window_id,
                    "stream_id": stream_id,
                    "spans": bundle["spans"],
                    "context_spans": bundle["context_spans"],
                    "evidence_bundle_id": bundle["bundle_id"],
                    "learned_memory_used_for_generation": False,
                })

    chosen = []
    for qtype in qtypes:
        base, remainder = divmod(samples_per_type, len(stream_ids))
        for stream_index, stream_id in enumerate(stream_ids):
            target = base + int(stream_index < remainder)
            candidates = list(by_stream_type[stream_id][qtype])
            random.Random(stable_seed(
                "atomic_view_selection", stream_id, qtype, base=seed,
            )).shuffle(candidates)
            if len(candidates) < target:
                raise RuntimeError(
                    f"only {len(candidates)} unique {qtype} views in "
                    f"{stream_id}, need {target}"
                )
            if not target:
                continue
            # Spread over the stream's complete native view set instead of
            # selecting only historically accepted examples.
            stride = len(candidates) / target
            chosen.extend(
                candidates[int(index * stride)] for index in range(target)
            )
    return chosen


def quality_prompt(task: dict) -> list[dict]:
    qtype = task["qtype"]
    rule = MemSPRayTrainer.QUESTION_QUALITY_TYPE_RULES[qtype]
    typed_question = (
        f"<question_type>{qtype}</question_type>\n"
        f"<type_contract>{rule}</type_contract>\n"
        f"{task['question']}"
    )
    return [
        {"role": "system", "content": MemSPRayTrainer.SOLVER_SYSTEM},
        {"role": "user", "content": MemSPRayTrainer.SOLVER_QUESTION_QUALITY_TEMPLATE.format(
            information_json=render_search_result_json(task["selected_spans"]),
            question=typed_question,
        )},
    ]


def build_tasks(
    specs: list[dict], old_module, seed: int, arms: tuple[str, ...]
) -> list[dict]:
    tasks = []
    for pair_idx, spec in enumerate(specs):
        old_target_rng = random.Random(stable_seed(
            "old_atomic_target", spec["qtype"], spec["step"],
            spec["window_id"], pair_idx, base=seed,
        ))
        old_required = [str(old_target_rng.choice(spec["spans"])["span_id"])]
        generation_seed = stable_seed(
            "atomic_generation", spec["qtype"], spec["step"], spec["window_id"],
            pair_idx, base=seed,
        )
        arm_inputs = {
            "old_v51": (old_module, old_required),
            "repaired": (sys.modules[build_proposer_row.__module__], []),
        }
        for arm in arms:
            module, required = arm_inputs[arm]
            row = module.build_proposer_row(
                spec["window_id"], spec["stream_id"], spec["qtype"],
                spec["spans"], index=pair_idx,
                context_spans=spec["context_spans"],
                required_evidence_ids=required,
            )
            row["prompt"][1]["content"] += (
                V93_REWARD_CONTRACT
                if arm == "old_v51" else repaired_reward_contract()
            )
            tasks.append({
                **spec,
                "pair_idx": pair_idx,
                "arm": arm,
                "required_evidence_ids": required,
                "generation_seed": generation_seed,
                "prompt": row["prompt"],
            })
    return tasks


def parse_generation(task: dict) -> None:
    result = task["generation"]
    if not result.get("ok"):
        task["parse_status"] = "request_error"
        return
    text = strip_leading_think(result["raw"])
    if candidate_is_explicit_abstention(text):
        task["parse_status"] = "explicit_abstention"
        return
    labels = evidence_label_map(task["spans"])
    q, a, evidence_ids = parse_candidate_details(
        text,
        qtype=task["qtype"],
        allowed_evidence_ids=set(labels.values()),
        evidence_label_map=labels,
        require_evidence=True,
    )
    if q is None:
        task["parse_status"] = parse_failure_reason(text, task["qtype"], labels)
        return
    violation = proposer_format_contract_violation(q, a)
    if violation:
        task["parse_status"] = violation
        return
    by_id = {str(span["span_id"]): span for span in task["spans"]}
    task.update({
        "parse_status": "parsed",
        "question": q,
        "answer": a,
        "selected_evidence_ids": evidence_ids,
        "selected_spans": [by_id[evidence_id] for evidence_id in evidence_ids],
        "old_target_covered": set(task["required_evidence_ids"]) <= set(evidence_ids),
        "temporal_contract_pass": not (
            task["qtype"] == "temporal" and temporal_answer_is_bare_relative(a)
        ),
    })


def summarize(tasks: list[dict]) -> dict:
    result = {}
    for qtype in sorted({task["qtype"] for task in tasks}):
        result[qtype] = {}
        for arm in sorted({task["arm"] for task in tasks}):
            rows = [row for row in tasks if row["qtype"] == qtype and row["arm"] == arm]
            parsed = [row for row in rows if row.get("parse_status") == "parsed"]
            coverage = [row for row in parsed if not row.get("old_target_covered", True)]
            gate_eligible = [row for row in parsed if row not in coverage]
            temporal_fail = [
                row for row in gate_eligible if not row.get("temporal_contract_pass", True)
            ]
            audited = [row for row in gate_eligible if row not in temporal_fail]
            gate_a = Counter(row.get("gate_a", "not_run") for row in audited)
            result[qtype][arm] = {
                "generated": len(rows),
                "parse_status": dict(Counter(row.get("parse_status", "missing") for row in rows)),
                "parsed": len(parsed),
                "coverage_target_excluded": len(coverage),
                "temporal_contract_fail": len(temporal_fail),
                "gate_a": dict(gate_a),
                "high_agreement_usable": gate_a.get("pass", 0),
                "high_agreement_usable_rate": gate_a.get("pass", 0) / max(1, len(rows)),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="trained")
    parser.add_argument("--artifact-glob", default=DEFAULT_GLOB)
    parser.add_argument("--prefix", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument(
        "--streams", default="",
        help=(
            "Comma-separated raw stream ids. When omitted, retain the legacy "
            "single stream identified by --prefix."
        ),
    )
    parser.add_argument("--sessions", type=Path, default=Path("data/streams/locomo_sessions.parquet"))
    parser.add_argument("--old-module", type=Path, default=DEFAULT_OLD_MODULE)
    parser.add_argument(
        "--arms", nargs="+", choices=("old_v51", "repaired"),
        default=("old_v51", "repaired"),
    )
    parser.add_argument("--samples-per-type", type=int, default=16)
    parser.add_argument("--qtypes", nargs="+", choices=QTYPES, default=list(QTYPES))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/analysis/proposer_atomic_probe_v93"),
    )
    args = parser.parse_args()

    old_module = (
        load_module(args.old_module, "ssp_v51_atomic_proposer_probe")
        if "old_v51" in args.arms else None
    )
    streams = load_sessions(args.sessions)
    stream_ids = [
        value.strip() for value in args.streams.split(",") if value.strip()
    ]
    if not stream_ids:
        stream_id, _states, _replay = reconstruct_prefix_states(args.prefix)
        stream_ids = [stream_id]
    specs = load_specs(
        stream_ids, streams,
        args.samples_per_type, args.seed, tuple(args.qtypes),
    )
    tasks = build_tasks(specs, old_module, args.seed, tuple(args.arms))

    def generate(task: dict) -> dict:
        return call_chat(
            args.base_url, args.model, task["prompt"],
            temperature=args.temperature, max_tokens=args.max_tokens,
            seed=task["generation_seed"], timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        generations = list(executor.map(generate, tasks))
    for task, generation in zip(tasks, generations):
        task["generation"] = generation
        parse_generation(task)
    print("generation:", Counter(task.get("parse_status") for task in tasks), flush=True)

    audited = [
        task for task in tasks
        if task.get("parse_status") == "parsed"
        and task.get("old_target_covered", True)
        and task.get("temporal_contract_pass", True)
    ]
    requests = []
    for task in audited:
        requests.extend([
            (task, "gate_a_quality", quality_prompt(task)),
            (task, "gate_a_support", support_prompt(task, task["selected_spans"])),
        ])

    def audit(item) -> dict:
        task, label, messages = item
        return call_chat(
            args.base_url, args.model, messages,
            temperature=0.0, max_tokens=args.max_tokens,
            seed=stable_seed("atomic_gate_a", task["pair_idx"], task["arm"], label, base=args.seed),
            timeout=args.timeout,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        audits = list(executor.map(audit, requests))
    for (task, label, _), audit_result in zip(requests, audits):
        task[label] = audit_result
    for task in audited:
        apply_gate_a(task)

    summary = summarize(tasks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    with records_path.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(
                {key: value for key, value in task.items() if key != "prompt"},
                ensure_ascii=False,
            ) + "\n")
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"records: {records_path}\nsummary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
