#!/usr/bin/env python3
"""Offline, row-level audit of completed MemSP Stage-4 artifacts.

This script performs no generation and starts no training process.  It turns
the already-persisted proposer candidates, validation writer transactions,
final memory, retrieval transcripts, and official LoCoMo provenance into:

* exact proposer survival/scoring funnels by qtype;
* Gate-A quality-versus-support matrices;
* a dedicated multi-hop generation funnel;
* one record per official validation question identifying writer, retrieval,
  solver/scoring, or success as its first failing stage; and
* every validation writer session whose transaction emitted zero operations.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Iterable, Iterator


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from quarl.memsp.live_proposer import proposer_format_contract_violation  # noqa: E402


INFORMATION_RE = re.compile(r"<information>\s*(.*?)\s*</information>", re.S)
EVIDENCE_RE = re.compile(r"^[DS](\d+):(\d+)$", re.I)
TOKEN_RE = re.compile(r"[a-z0-9]+")
ANSWER_PROXY_STOPWORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "her", "his",
    "in", "is", "it", "no", "of", "on", "or", "the", "their", "to",
    "was", "were", "with", "yes",
}
ANSWER_PROXY_ALIASES = {
    "made": "make", "making": "make", "movies": "movie",
    "screenplays": "screenplay", "writings": "writing",
}
ABSTENTION_RE = re.compile(
    r"\b(?:unknown|not (?:enough|found|provided|available)|no (?:evidence|information)|"
    r"cannot (?:answer|determine)|insufficient)\b",
    re.I,
)


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc


def candidate_stage(record: dict) -> str:
    return str(
        record.get("reject_stage")
        or record.get("selection_stage")
        or record.get("proposer_reward_reason")
        or "unknown"
    )


def candidate_is_scored(record: dict) -> bool:
    components = record.get("proposer_reward_components") or {}
    return components.get("solver_success_rate") is not None


def candidate_has_gate_a_solver_score(record: dict) -> bool:
    gate = (record.get("gates") or {}).get("A_grounding") or {}
    scores = gate.get("empirical_f1_samples")
    contracts = gate.get("solver_answer_contract_valid_samples")
    return bool(
        record.get("valid")
        and isinstance(scores, list)
        and scores
        and isinstance(contracts, list)
        and len(scores) == len(contracts)
        and all(bool(value) for value in contracts)
    )


def _first(values: Iterable, default=None):
    return next(iter(values), default)


def strip_nested_raw_responses(value):
    """Keep gate structure while pointing to, rather than copying, huge text."""
    if isinstance(value, dict):
        return {
            key: strip_nested_raw_responses(item)
            for key, item in value.items()
            if not str(key).endswith("response")
        }
    if isinstance(value, list):
        return [strip_nested_raw_responses(item) for item in value]
    return value


def proposer_audit(run_dir: Path) -> tuple[dict, list[dict]]:
    paths = sorted((run_dir / "proposer_candidates").glob("step_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no proposer candidate artifacts under {run_dir}")

    records = []
    for path in paths:
        for line_number, record in enumerate(read_jsonl(path), 1):
            record["_audit_source_path"] = str(path.resolve())
            record["_audit_source_line"] = line_number
            records.append(record)
    per_qtype: dict[str, Counter] = defaultdict(Counter)
    stages: Counter = Counter()
    gate_a: dict[str, Counter] = defaultdict(Counter)
    multi_sources: Counter = Counter()
    multi_protocol: Counter = Counter()
    details: list[dict] = []

    for record in records:
        qtype = str(record.get("qtype") or "unknown")
        counters = per_qtype[qtype]
        counters["generated"] += 1
        counters["valid"] += int(bool(record.get("valid")))
        counters["selected"] += int(bool(record.get("selected_for_solver")))
        counters["scored"] += int(candidate_is_scored(record))
        counters["gate_a_solver_score_available"] += int(
            candidate_has_gate_a_solver_score(record)
        )
        counters["trainable"] += int(bool(record.get("proposer_trainable")))
        stage = candidate_stage(record)
        stages[stage] += 1

        gate = (record.get("gates") or {}).get("A_grounding") or {}
        quality = _first(gate.get("question_quality_verdict_samples") or [], "not_reached")
        support = _first(gate.get("candidate_support_verdict_samples") or [], "not_reached")
        if record.get("reject_stage") == "gate_A":
            gate_a[qtype][f"quality={quality}|support={support}"] += 1

        source_kinds = {
            str(span.get("source_kind"))
            for span in record.get("source_spans") or []
            if span.get("source_kind")
        }
        if qtype == "multi_hop":
            source_shape = (
                "current+historical"
                if source_kinds == {"current", "historical"}
                else "current-only"
                if source_kinds == {"current"}
                else "unparsed/other"
            )
            multi_sources[source_shape] += 1
            composition_mode = str(
                record.get("composition_mode")
                or ("aggregation" if int(record.get("candidate_idx", 0)) % 2 else "bridge")
            )
            question = str(record.get("question") or "")
            answer = str(record.get("proposed_answer") or "")
            source_spans = list(record.get("source_spans") or [])
            if not question or not answer or len(source_spans) < 2:
                protocol_violation = "not_parseable_or_under_cited"
            else:
                protocol_violation = proposer_format_contract_violation(question, answer)
            multi_protocol["generated"] += 1
            if protocol_violation is None:
                multi_protocol["protocol_eligible"] += 1
                multi_protocol["protocol_eligible_existing_valid"] += int(
                    bool(record.get("valid"))
                )
                multi_protocol["protocol_eligible_existing_scored"] += int(
                    candidate_is_scored(record)
                )
            else:
                multi_protocol[f"reject:{protocol_violation}"] += 1
        else:
            composition_mode = None
            protocol_violation = None

        details.append({
            "run": run_dir.name,
            "step": record.get("step"),
            "candidate_idx": record.get("candidate_idx"),
            "raw_artifact_path": record["_audit_source_path"],
            "raw_artifact_line": record["_audit_source_line"],
            "dialog_idx": record.get("dialog_idx"),
            "qtype": qtype,
            "stage": stage,
            "valid": bool(record.get("valid")),
            "selected": bool(record.get("selected_for_solver")),
            "scored": candidate_is_scored(record),
            "gate_a_solver_score_available": candidate_has_gate_a_solver_score(record),
            "trainable": bool(record.get("proposer_trainable")),
            "question": record.get("question"),
            "answer": record.get("proposed_answer"),
            "selected_evidence_ids": record.get("selected_evidence_ids") or [],
            "source_kinds": sorted(source_kinds),
            "composition_mode": composition_mode,
            "protocol_violation": protocol_violation,
            "protocol_eligible": (
                protocol_violation is None if qtype == "multi_hop" else None
            ),
            "gate_a_quality": quality,
            "gate_a_support": support,
            "gate_a_prediction": gate.get("solver_prediction"),
            "raw_response": record.get("raw_response"),
            "parsed_response": record.get("parsed_response"),
            "source_spans": record.get("source_spans") or [],
            "gates": strip_nested_raw_responses(record.get("gates") or {}),
            "downstream_branch_count": len(record.get("downstream_branches") or []),
            "proposer_reward_components": record.get("proposer_reward_components") or {},
            "solver_success_rate": (
                (record.get("proposer_reward_components") or {}).get(
                    "solver_success_rate"
                )
            ),
        })

    summary = {
        "generated": len(records),
        "per_qtype": {key: dict(value) for key, value in sorted(per_qtype.items())},
        "outcome_stages": dict(stages.most_common()),
        "gate_a_rejection_matrix": {
            key: dict(value.most_common()) for key, value in sorted(gate_a.items())
        },
        "multi_hop_source_shape": dict(multi_sources.most_common()),
        "multi_hop_protocol_filter": dict(multi_protocol.most_common()),
    }
    return summary, details


def canonical_evidence_id(value: str) -> str | None:
    match = EVIDENCE_RE.fullmatch(str(value))
    return f"s{int(match.group(1))}:{int(match.group(2))}" if match else None


def entry_source_spans(entry: dict) -> set[str]:
    spans = {str(value).lower() for value in entry.get("source_span_ids") or []}
    for history in entry.get("history") or []:
        spans.update(str(value).lower() for value in history.get("source_span_ids") or [])
    return spans


def compact_memory_entry(entry: dict) -> dict:
    """Keep the fields needed to inspect writing/retrieval without ambiguity."""
    return {
        "id": entry.get("id"),
        "fact": entry.get("fact"),
        "timestamps": [
            source.get("timestamp")
            for source in entry.get("source_sessions") or []
            if source.get("timestamp")
        ],
        "source_span_ids": sorted(entry_source_spans(entry)),
        "history": entry.get("history") or [],
    }


def sample_source_spans(sample: dict) -> dict[str, dict]:
    """Map official evidence IDs to the original speaker/text/timestamp."""
    conversation = sample.get("conversation") or {}
    result: dict[str, dict] = {}
    for key, turns in conversation.items():
        match = re.fullmatch(r"session_(\d+)", str(key))
        if match is None or not isinstance(turns, list):
            continue
        timestamp = conversation.get(f"session_{match.group(1)}_date_time")
        for turn in turns:
            canonical = canonical_evidence_id(turn.get("dia_id", ""))
            if canonical is not None:
                result[canonical] = {
                    "speaker": turn.get("speaker"),
                    "text": turn.get("text"),
                    "timestamp": timestamp,
                }
    return result


def retrieved_memory_ids(response: str) -> tuple[set[str], list[str]]:
    identifiers: set[str] = set()
    errors: list[str] = []
    for block_index, block in enumerate(INFORMATION_RE.findall(str(response))):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as exc:
            errors.append(f"information[{block_index}]:{exc.msg}")
            continue
        if not isinstance(payload, list):
            errors.append(f"information[{block_index}]:not_a_list")
            continue
        identifiers.update(
            str(item["id"])
            for item in payload
            if isinstance(item, dict) and item.get("id")
        )
    return identifiers, errors


def _coverage_state(found: set[str], expected: set[str]) -> str:
    if not found:
        return "none"
    return "all" if found == expected else "partial"


def _first_failure(write_state: str, retrieval_state: str, score: float) -> str:
    if write_state == "none":
        return "writer_none"
    if write_state == "partial":
        return "writer_partial"
    if retrieval_state == "none":
        return "retrieval_none"
    if retrieval_state == "partial":
        return "retrieval_partial"
    if score < 0.5:
        return "solver_or_scoring"
    return "success"


def normalized_tokens(value: object) -> list[str]:
    return TOKEN_RE.findall(str(value or "").lower())


def answer_proxy_tokens(value: object) -> set[str]:
    """Conservative lexical roots for alternate-provenance coverage audits.

    Official LoCoMo evidence annotations often include acknowledgements or
    coreference turns that a correct writer need not copy. Conversely, the
    same answer fact may be stored from a later, clearer turn. Exact source-ID
    overlap therefore cannot by itself assign a failure to the writer. This
    proxy never claims synonym-level semantic equivalence; it only recognizes
    answer words (plus a few mechanical inflections) that are visibly present
    somewhere in the memory facts.
    """
    result = set()
    for raw in normalized_tokens(value):
        token = ANSWER_PROXY_ALIASES.get(raw, raw)
        if token.endswith("ing") and len(token) > 6:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 5:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if len(token) >= 2 and token not in ANSWER_PROXY_STOPWORDS:
            result.add(token)
    return result


def _answer_proxy_clauses(value: object) -> list[set[str]]:
    """Keep comma/semicolon answer items separate for evidence matching."""
    if isinstance(value, (list, tuple, set)):
        raw_clauses = [str(item) for item in value]
    else:
        raw_clauses = re.split(r"[,;\n]+", str(value or ""))
    return [tokens for raw in raw_clauses if (tokens := answer_proxy_tokens(raw))]


def _entry_fact_units(entry: dict) -> list[tuple[str, str]]:
    """Return facts separately; never build support by pooling unrelated facts."""
    identifier = str(entry.get("id") or "")
    units = []
    if entry.get("fact"):
        units.append((identifier, str(entry["fact"])))
    for index, historical in enumerate(entry.get("history") or []):
        if historical.get("fact"):
            units.append((f"{identifier}:history:{index}", str(historical["fact"])))
    return units


def answer_coverage_proxy(value: object, entries: Iterable[dict]) -> dict:
    """Return an optimistic, clause-local alternate-provenance diagnostic.

    Each comma/semicolon-delimited answer item must be found inside one memory
    fact.  We deliberately do not union the full bank first: doing that can
    fabricate coverage from unrelated facts (for example, finding ``most`` in
    one entry and ``reptiles`` in another).  Even a full lexical match remains
    a review candidate rather than semantic proof, so the exact-provenance
    first-failure metric remains authoritative in the report.
    """
    clauses = _answer_proxy_clauses(value)
    units = []
    for entry in entries:
        for identifier, fact in _entry_fact_units(entry):
            units.append((identifier, fact, answer_proxy_tokens(fact)))

    clause_results = []
    found = set()
    expected = set().union(*clauses) if clauses else set()
    for clause in clauses:
        identifier, fact, fact_tokens = max(
            units,
            key=lambda item: (
                len(clause & item[2]) / len(clause),
                len(clause & item[2]),
                -len(item[2]),
            ),
            default=("", "", set()),
        )
        clause_found = clause & fact_tokens
        found |= clause_found
        clause_results.append({
            "expected_tokens": sorted(clause),
            "found_tokens": sorted(clause_found),
            "missing_tokens": sorted(clause - fact_tokens),
            "coverage": len(clause_found) / len(clause),
            "matching_memory_id": identifier or None,
            "matching_fact": fact or None,
        })

    if clauses and all(row["coverage"] == 1.0 for row in clause_results):
        state = "all"
    elif any(row["coverage"] > 0.0 for row in clause_results):
        state = "partial"
    else:
        state = "none"
    return {
        "state": state,
        "coverage": (
            sum(row["coverage"] for row in clause_results) / len(clause_results)
            if clause_results else 0.0
        ),
        "expected_tokens": sorted(expected),
        "found_tokens": sorted(found),
        "missing_tokens": sorted(set().union(*(
            set(row["missing_tokens"]) for row in clause_results
        ))) if clause_results else [],
        "clause_matches": clause_results,
    }


def _coverage_state_with_alternate_provenance(
    exact_state: str, answer_proxy: dict,
) -> str:
    """Compute an explicitly optimistic upper bound for manual review."""
    if exact_state == "all" or answer_proxy.get("state") == "all":
        return "all"
    if exact_state == "partial" or answer_proxy.get("state") == "partial":
        return "partial"
    return "none"


def solver_subfailure(gold: object, prediction: object) -> str | None:
    """Conservatively triage evidence-complete failures for manual review.

    This is not a semantic judge. Two short, disjoint spans can be a legitimate
    alias ("mother" versus "mom") or a genuinely wrong value, so the label
    explicitly preserves both possibilities.
    """
    gold_tokens = normalized_tokens(gold)
    prediction_tokens = normalized_tokens(prediction)
    if not prediction_tokens:
        return "empty_answer"
    prediction_text = " ".join(prediction_tokens)
    gold_text = " ".join(gold_tokens)
    if ABSTENTION_RE.search(str(prediction or "")):
        return "abstained_despite_complete_evidence"
    if gold_text and gold_text in prediction_text and len(prediction_tokens) > len(gold_tokens):
        return "gold_present_but_overlong"
    if prediction_text and prediction_text in gold_text and len(prediction_tokens) < len(gold_tokens):
        return "incomplete_answer_span"
    if set(gold_tokens) & set(prediction_tokens):
        return "partial_overlap_or_wrong_aggregation"
    if len(gold_tokens) <= 4 and len(prediction_tokens) <= 4:
        return "short_alias_or_wrong_value_review"
    return "wrong_answer_no_lexical_support"


def _sample_for_stream(raw_samples: list[dict], stream_id: str) -> dict:
    sample_id = stream_id.removeprefix("locomo_")
    matches = [sample for sample in raw_samples if sample.get("sample_id") == sample_id]
    if len(matches) != 1:
        raise ValueError(f"expected one raw sample for {stream_id}, found {len(matches)}")
    return matches[0]


def validation_audit(
    run_dir: Path, step: int, raw_samples: list[dict],
) -> tuple[dict, list[dict], list[dict]]:
    val_path = run_dir / "val" / f"step_{step:04d}.jsonl"
    memory_path = run_dir / "val" / f"step_{step:04d}_memory.json"
    writer_path = run_dir / "val" / f"step_{step:04d}_writer.jsonl"
    validations = list(read_jsonl(val_path))
    memories = json.loads(memory_path.read_text(encoding="utf-8"))

    questions_by_stream: dict[str, dict[str, dict]] = {}
    source_spans_by_stream: dict[str, dict[str, dict]] = {}
    for stream_id in memories:
        sample = _sample_for_stream(raw_samples, stream_id)
        questions_by_stream[stream_id] = {
            str(qa["question"]): qa for qa in sample.get("qa") or []
        }
        source_spans_by_stream[stream_id] = sample_source_spans(sample)

    bank_by_stream: dict[str, dict[str, dict]] = {}
    stored_by_stream: dict[str, set[str]] = {}
    for stream_id, memory in memories.items():
        entries = memory.get("entries") or []
        bank_by_stream[stream_id] = {
            str(entry["id"]): entry for entry in entries if entry.get("id")
        }
        stored_by_stream[stream_id] = set().union(
            *(entry_source_spans(entry) for entry in entries)
        ) if entries else set()

    details: list[dict] = []
    stages: Counter = Counter()
    stages_by_qtype: dict[str, Counter] = defaultdict(Counter)
    proxy_stages: Counter = Counter()
    proxy_stages_by_qtype: dict[str, Counter] = defaultdict(Counter)
    solver_subfailures: Counter = Counter()
    for record in validations:
        stream_id = str(record.get("conversation"))
        question = str(record.get("question"))
        qa = questions_by_stream.get(stream_id, {}).get(question)
        if qa is None:
            raise ValueError(f"official provenance not found for {stream_id}: {question}")
        gold_spans = {
            canonical
            for value in qa.get("evidence") or []
            if (canonical := canonical_evidence_id(value)) is not None
        }
        if not gold_spans:
            raise ValueError(f"no usable official evidence IDs for: {question}")

        written = gold_spans & stored_by_stream[stream_id]
        retrieved_ids, information_errors = retrieved_memory_ids(record.get("response", ""))
        retrieved_spans = set().union(*(
            entry_source_spans(bank_by_stream[stream_id][identifier])
            for identifier in retrieved_ids
            if identifier in bank_by_stream[stream_id]
        )) if retrieved_ids else set()
        retrieved_gold = gold_spans & retrieved_spans
        write_state = _coverage_state(written, gold_spans)
        retrieval_state = _coverage_state(retrieved_gold, gold_spans)
        all_bank_entries = list(bank_by_stream[stream_id].values())
        retrieved_full_entries = [
            bank_by_stream[stream_id][identifier]
            for identifier in retrieved_ids
            if identifier in bank_by_stream[stream_id]
        ]
        writer_answer_proxy = answer_coverage_proxy(
            record.get("gold"), all_bank_entries
        )
        retrieval_answer_proxy = answer_coverage_proxy(
            record.get("gold"), retrieved_full_entries
        )
        proxy_write_state = _coverage_state_with_alternate_provenance(
            write_state, writer_answer_proxy
        )
        proxy_retrieval_state = _coverage_state_with_alternate_provenance(
            retrieval_state, retrieval_answer_proxy
        )
        score = float(record.get("score_canonical", record.get("score", 0.0)) or 0.0)
        stage = _first_failure(write_state, retrieval_state, score)
        proxy_stage = _first_failure(
            proxy_write_state, proxy_retrieval_state, score
        )
        subfailure = (
            solver_subfailure(record.get("gold"), record.get("prediction"))
            if stage == "solver_or_scoring"
            else None
        )
        qtype = str(record.get("qtype") or "unknown")
        stages[stage] += 1
        stages_by_qtype[qtype][stage] += 1
        proxy_stages[proxy_stage] += 1
        proxy_stages_by_qtype[qtype][proxy_stage] += 1
        if subfailure is not None:
            solver_subfailures[subfailure] += 1
        gold_backed_entries = [
            compact_memory_entry(entry)
            for entry in bank_by_stream[stream_id].values()
            if entry_source_spans(entry) & gold_spans
        ]
        retrieved_entries = [
            compact_memory_entry(bank_by_stream[stream_id][identifier])
            for identifier in sorted(retrieved_ids)
            if identifier in bank_by_stream[stream_id]
        ]
        gold_turns = [
            {"evidence_id": evidence_id, **source_spans_by_stream[stream_id][evidence_id]}
            for evidence_id in sorted(gold_spans)
            if evidence_id in source_spans_by_stream[stream_id]
        ]
        gold_token_count = len(normalized_tokens(record.get("gold")))
        prediction_token_count = len(normalized_tokens(record.get("prediction")))
        details.append({
            "run": run_dir.name,
            "step": step,
            "stream_id": stream_id,
            "qtype": qtype,
            "question": question,
            "gold": record.get("gold"),
            "prediction": record.get("prediction"),
            "score": score,
            "first_failure": stage,
            "first_failure_optimistic_answer_proxy": proxy_stage,
            "solver_subfailure": subfailure,
            "gold_token_count": gold_token_count,
            "prediction_token_count": prediction_token_count,
            "prediction_to_gold_token_ratio": (
                prediction_token_count / gold_token_count if gold_token_count else None
            ),
            "gold_evidence_ids": sorted(gold_spans),
            "gold_evidence_turns": gold_turns,
            "written_gold_evidence_ids": sorted(written),
            "writer_answer_coverage_proxy": writer_answer_proxy,
            "gold_backed_memory_entries": gold_backed_entries,
            "retrieved_gold_evidence_ids": sorted(retrieved_gold),
            "retrieval_answer_coverage_proxy": retrieval_answer_proxy,
            "retrieved_memory_ids": sorted(retrieved_ids),
            "retrieved_memory_entries": retrieved_entries,
            "search_queries": record.get("search_queries") or [],
            "information_parse_errors": information_errors,
        })

    invalid_writers: list[dict] = []
    for record in read_jsonl(writer_path):
        diagnostics = record.get("parse_diagnostics") or {}
        if int(record.get("operations_emitted") or 0) == 0:
            invalid_writers.append({
                "run": run_dir.name,
                "step": step,
                "stream_id": record.get("stream_id"),
                "session_id": record.get("session_id"),
                "session_index": record.get("session_index"),
                "error": diagnostics.get("error"),
                "contract_valid": diagnostics.get("contract_valid"),
                "leading_think_closed": record.get("leading_think_closed"),
                "raw_response_chars": len(str(record.get("raw_response") or "")),
                "new_source_span_ids": record.get("new_source_span_ids") or [],
                "raw_response": record.get("raw_response"),
            })

    writer_failures_summary = [
        {key: value for key, value in record.items() if key != "raw_response"}
        for record in invalid_writers
    ]
    summary = {
        "questions": len(details),
        "first_failure": dict(stages.most_common()),
        "first_failure_by_qtype": {
            key: dict(value.most_common())
            for key, value in sorted(stages_by_qtype.items())
        },
        "first_failure_optimistic_answer_proxy": dict(proxy_stages.most_common()),
        "first_failure_optimistic_answer_proxy_by_qtype": {
            key: dict(value.most_common())
            for key, value in sorted(proxy_stages_by_qtype.items())
        },
        "solver_subfailure": dict(solver_subfailures.most_common()),
        "zero_operation_writer_sessions": writer_failures_summary,
    }
    return summary, details, invalid_writers


def dump_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def proposer_index_record(record: dict) -> dict:
    """Small per-stage queue whose pointers lead to full audit/raw records."""
    keys = (
        "run", "step", "candidate_idx", "dialog_idx", "raw_artifact_path",
        "raw_artifact_line", "qtype", "stage", "valid", "selected", "scored",
        "trainable", "gate_a_solver_score_available", "question", "answer",
        "selected_evidence_ids", "source_kinds", "gate_a_quality",
        "gate_a_support", "gate_a_prediction", "solver_success_rate",
        "composition_mode", "protocol_eligible", "protocol_violation",
    )
    return {key: record.get(key) for key in keys}


def print_summary(run_dir: Path, proposer: dict, validation: dict) -> None:
    print(f"\n## {run_dir.name}")
    print("\nProposer funnel:")
    for qtype, counts in proposer["per_qtype"].items():
        generated = counts["generated"]
        print(
            f"- {qtype}: generated={generated}, "
            f"valid={counts['valid']} ({counts['valid']/generated:.1%}), "
            f"selected={counts['selected']} ({counts['selected']/generated:.1%}), "
            f"scored={counts['scored']} ({counts['scored']/generated:.1%}), "
            f"existing_gate_a_score={counts['gate_a_solver_score_available']} "
            f"({counts['gate_a_solver_score_available']/generated:.1%})"
        )
    print("Gate-A rejection matrix:")
    for qtype, matrix in proposer["gate_a_rejection_matrix"].items():
        print(f"- {qtype}: {matrix}")
    print(f"Multi-hop source shape: {proposer['multi_hop_source_shape']}")
    print(f"Multi-hop protocol filter: {proposer['multi_hop_protocol_filter']}")
    print(f"Validation first failure: {validation['first_failure']}")
    print(f"Solver/scoring subfailure: {validation['solver_subfailure']}")
    print(
        "Zero-operation writer sessions: "
        f"{validation['zero_operation_writer_sessions']}"
    )


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--raw", type=Path, default=repo / "data/raw/locomo10.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    raw_samples = json.loads(args.raw.read_text(encoding="utf-8"))
    for run_dir in args.runs:
        proposer, proposer_details = proposer_audit(run_dir)
        validation, validation_details, invalid_writers = validation_audit(
            run_dir, args.step, raw_samples
        )
        print_summary(run_dir, proposer, validation)
        if args.output_dir:
            destination = args.output_dir / run_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "summary.json").write_text(
                json.dumps({
                    "run": run_dir.name,
                    "step": args.step,
                    "proposer": proposer,
                    "validation": validation,
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            dump_jsonl(destination / "proposer_candidates.jsonl", proposer_details)
            dump_jsonl(
                destination / "multi_hop_protocol_eligible.jsonl",
                (
                    record for record in proposer_details
                    if record["qtype"] == "multi_hop"
                    and record["protocol_eligible"]
                ),
            )
            dump_jsonl(
                destination / "multi_hop_high_confidence_existing_valid.jsonl",
                (
                    record for record in proposer_details
                    if record["qtype"] == "multi_hop"
                    and record["protocol_eligible"]
                    and record["valid"]
                ),
            )
            dump_jsonl(destination / "validation_questions.jsonl", validation_details)
            dump_jsonl(destination / "invalid_writer_sessions.jsonl", invalid_writers)
            for stage in sorted({record["stage"] for record in proposer_details}):
                dump_jsonl(
                    destination / "proposer_by_stage" / f"{stage}.jsonl",
                    (
                        proposer_index_record(record)
                        for record in proposer_details if record["stage"] == stage
                    ),
                )
            for failure in sorted({record["first_failure"] for record in validation_details}):
                dump_jsonl(
                    destination / "validation_by_failure" / f"{failure}.jsonl",
                    (
                        record for record in validation_details
                        if record["first_failure"] == failure
                    ),
                )


if __name__ == "__main__":
    main()
