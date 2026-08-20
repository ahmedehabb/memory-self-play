#!/usr/bin/env python3
"""Probe a semantic proposer-gate prompt on saved self-play candidates.

This is a diagnostic only: it never writes memory or changes a checkpoint.  It
replays either the candidate-cited evidence (Gate A view) or the closed-corpus
audit evidence (Gate B view) through the same local actor model and emits one
JSON record per candidate.
"""

import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quarl.memsp.question_factory import render_search_result_json, retrieve_audit_spans


STRICT_TEMPLATE = (
    "Memory evidence for this verification task has already been returned below. "
    "There is no search tool and you must judge using ONLY this evidence.\n\n"
    "<information>\n{information_json}\n</information>\n\n"
    "Question: {question}\n"
    "Candidate answer: {candidate_answer}\n\n"
    "Question quality is audited separately without showing the candidate. Here judge ONLY "
    "whether the candidate naturally and completely answers the question from this exact "
    "evidence. Correct means every answer component requested by the question is supported, "
    "people and times are identified correctly, and the candidate adds no unsupported or "
    "contradictory claim. Do not require the candidate to repeat context already stated in "
    "the question, and do not demand finer detail than the evidence provides. Harmless "
    "paraphrases, concise answers, extra non-changing explanation, and equivalent date "
    "formats remain Correct. Incorrect means a requested answer component is missing, the "
    "candidate changes an entity, time, count, or relation, adds an unsupported claim, or the "
    "evidence does not support the candidate. Examine meaning rather than token overlap. "
    "End with exactly <answer>Correct</answer> or "
    "<answer>Incorrect</answer>."
)

INDEPENDENT_TEMPLATE = (
    "Memory evidence for this verification question has already been returned below. "
    "There is no search tool and you must not emit <search>.\n\n"
    "<information>\n{information_json}\n</information>\n\n"
    "Answer using ONLY the information above. Identify who each fact is about and do not "
    "confuse a mentioned person with the speaker. If the question asks for multiple parts, "
    "answer every part. If the information does not determine the requested answer, answer "
    "Unknown. Reason briefly from the supplied evidence, then give exactly one concise final "
    "answer inside <answer> and </answer>.\n\nQuestion: {question}"
)

INDEPENDENT_QUALITY_TEMPLATE = (
    "Memory evidence for this verification question has already been returned below. "
    "There is no search tool and you must not emit <search>. The proposer answer is "
    "deliberately hidden: make your decision independently.\n\n"
    "<information>\n{information_json}\n</information>\n\n"
    "First decide whether the QUESTION is a useful, well-posed long-term-memory task. "
    "It is Valid only when it is self-contained, asks one coherent information need, "
    "and the supplied evidence explicitly determines one factual answer. Reject a question "
    "that merely repeats or reveals its answer, asks for an unstated subjective connection, "
    "or arbitrarily bundles unrelated facts. A multi-part question is valid when its parts "
    "form a meaningful evidence-grounded relation, comparison, cause, temporal inference, "
    "or complete aggregation—not merely because two answers can be listed together.\n\n"
    "If the question is invalid, end with exactly "
    "<verdict>Invalid</verdict><answer>Unknown</answer>. If it is valid, independently "
    "answer every requested part from ONLY the supplied evidence, then end with exactly "
    "<verdict>Valid</verdict><answer>your concise answer</answer>. Do not judge wording or "
    "date format, and do not infer an abstract relation that the evidence does not state.\n\n"
    "For a question about when something happened, return the event time. Resolve a precise "
    "relative expression against the fact's recorded timestamp; do not copy the recording "
    "date when it is not the event date. Keep an imprecise relation in its shortest anchored "
    "form.\n\nQuestion: {question}"
)

QUALITY_FEWSHOT_PREAMBLE = (
    "Use these miniature examples to calibrate question quality. They illustrate semantic "
    "principles, not phrases to match.\n\n"
    "Example 1 evidence: Dana says, 'We hope to bring good changes to our town.'\n"
    "Question: What good changes does Dana hope to bring?\n"
    "Decision: Invalid. The evidence never identifies any particular change; repeating "
    "'good changes' would only echo the question.\n\n"
    "Example 2 evidence: Lee started swimming. Lee also hopes to run for city council.\n"
    "Question: What exercise did Lee start and what is Lee's political ambition?\n"
    "Decision: Invalid. Both facts exist, but the question arbitrarily staples unrelated "
    "facts into a fake multi-hop task.\n\n"
    "Example 3 evidence: Sam donated a bicycle to a shelter. Sam treasures weekend meals "
    "with family.\nQuestion: What connects the bicycle donation and family meals?\n"
    "Decision: Invalid. No connection is stated; a plausible theme invented by the reader "
    "is not memory evidence.\n\n"
    "Example 4 evidence: Lee started swimming and yoga as part of a new fitness plan.\n"
    "Question: Which two activities are in Lee's new fitness plan?\n"
    "Decision: Valid. This is a complete aggregation over one explicitly shared category.\n\n"
    "Example 5 evidence: Recorded 17 December 2022: 'I returned from the trip yesterday.'\n"
    "Question: When did the speaker return from the trip?\n"
    "Decision: Valid. The evidence determines the event date by an anchored temporal "
    "inference.\n\n"
)

INDEPENDENT_QUALITY_FEWSHOT_TEMPLATE = QUALITY_FEWSHOT_PREAMBLE + INDEPENDENT_QUALITY_TEMPLATE

INDEPENDENT_QUALITY_CHECKLIST_TEMPLATE = QUALITY_FEWSHOT_PREAMBLE + (
    "Memory evidence for the actual verification question is below. There is no search "
    "tool. The proposer answer is hidden.\n\n<information>\n{information_json}\n"
    "</information>\n\nAudit the QUESTION before answering it. Explicitly test all three conditions:\n"
    "- Specificity: the evidence determines concrete information beyond words already in "
    "the question.\n"
    "- Coherence: every requested part participates in one stated relation, comparison, "
    "cause, temporal inference, or shared category; independently answerable facts are not "
    "automatically coherent.\n"
    "- Support: the requested relation itself is stated or logically determined, rather "
    "than supplied as a plausible interpretation by you.\n"
    "Do not rescue a defective question by broadening the evidence, inventing a theme, or "
    "guessing what the proposer intended. If any condition fails, end with exactly "
    "<verdict>Invalid</verdict><answer>Unknown</answer>. If all pass, independently answer "
    "every requested part from the evidence and end with exactly "
    "<verdict>Valid</verdict><answer>your concise answer</answer>. Date wording and harmless "
    "paraphrases do not affect validity.\n\nQuestion: {question}"
)

INDEPENDENT_QUALITY_ADVERSARIAL_TEMPLATE = QUALITY_FEWSHOT_PREAMBLE + (
    "You are auditing a proposed QUESTION for a long-term-memory training set. The "
    "proposer answer is deliberately hidden. Evidence is below; there is no search tool.\n\n"
    "<information>\n{information_json}\n</information>\n\n"
    "Try first to falsify the question: is it answer-shaped restatement, an arbitrary "
    "bundle, an ambiguous reference, or a request for an unstated interpretation? Being "
    "able to write some response is not enough. A valid question must test retrieval of "
    "specific evidence and have one evidence-determined answer. A real multi-hop question "
    "must require an explicit shared relation, cause, comparison, time calculation, or "
    "complete aggregation. Do not invent a unifying theme.\n\n"
    "If a concrete defect exists, end with exactly "
    "<verdict>Invalid</verdict><answer>Unknown</answer>. Otherwise independently answer from "
    "the evidence and end with exactly <verdict>Valid</verdict><answer>your concise "
    "answer</answer>.\n\nQuestion: {question}"
)

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
QUALITY_RE = re.compile(r"<verdict>\s*(Valid|Invalid)\s*</verdict>", re.I)


def load_sessions(path: str) -> dict[str, list[dict]]:
    if Path(path).suffix.lower() == ".json":
        streams = {}
        with open(path, encoding="utf-8") as handle:
            for sample in json.load(handle):
                conv = sample["conversation"]
                sessions = []
                k = 1
                while f"session_{k}" in conv:
                    turns = []
                    for turn in conv[f"session_{k}"] or []:
                        text = turn.get("text") or ""
                        if turn.get("blip_caption"):
                            text = (
                                f"{text} [shared photo: {turn['blip_caption']}]"
                            ).strip()
                        turns.append({"speaker": turn["speaker"], "text": text})
                    if turns:
                        sessions.append({
                            "session_id": f"s{k}",
                            "timestamp": conv.get(f"session_{k}_date_time", ""),
                            "turns": turns,
                        })
                    k += 1
                streams[f"locomo_{sample['sample_id']}"] = sessions
        return streams
    frame = pd.read_parquet(path)
    if "session_idx" not in frame.columns or "sessions" not in frame.columns:
        raise ValueError(
            "session parquet must contain session_idx and sessions; pass the raw "
            "LoCoMo JSON for current overfit-ladder datasets"
        )
    streams: dict[str, list[dict]] = {}
    for row in frame.sort_values("session_idx").itertuples():
        streams.setdefault(str(row.stream_id), []).extend(json.loads(row.sessions))
    return streams


def load_candidates(pattern: str, only_valid: bool) -> list[dict]:
    records = []
    for filename in sorted(glob.glob(pattern)):
        with open(filename, encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                if not rec.get("question") or not rec.get("proposed_answer"):
                    continue
                if only_valid and not rec.get("valid"):
                    continue
                records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--sessions", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--view", choices=("a", "b"), required=True)
    parser.add_argument(
        "--task", choices=("pair", "independent", "independent_quality"),
        default="pair",
    )
    parser.add_argument(
        "--quality-style",
        choices=("base", "fewshot", "checklist", "adversarial"),
        default="base",
    )
    parser.add_argument("--session-cutoff", type=int, default=None)
    parser.add_argument("--only-valid", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    candidates = load_candidates(args.candidates, args.only_valid)
    sessions_by_stream = load_sessions(args.sessions)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()

    prompts = []
    evidence_ids = []
    for rec in candidates:
        spans = list(rec["source_spans"])
        if args.view == "b":
            sessions = sessions_by_stream[rec["stream_id"]]
            if args.session_cutoff is not None:
                sessions = sessions[: args.session_cutoff]
            spans = retrieve_audit_spans(
                rec["question"], rec["proposed_answer"], spans, sessions
            )
        evidence_ids.append([span["span_id"] for span in spans])
        if args.task == "pair":
            user = STRICT_TEMPLATE.format(
                information_json=render_search_result_json(spans),
                question=rec["question"],
                candidate_answer=rec["proposed_answer"],
            )
        elif args.task == "independent":
            user = INDEPENDENT_TEMPLATE.format(
                information_json=render_search_result_json(spans),
                question=rec["question"],
            )
        else:
            quality_templates = {
                "base": INDEPENDENT_QUALITY_TEMPLATE,
                "fewshot": INDEPENDENT_QUALITY_FEWSHOT_TEMPLATE,
                "checklist": INDEPENDENT_QUALITY_CHECKLIST_TEMPLATE,
                "adversarial": INDEPENDENT_QUALITY_ADVERSARIAL_TEMPLATE,
            }
            user = quality_templates[args.quality_style].format(
                information_json=render_search_result_json(spans),
                question=rec["question"],
            )
        prompts.append(tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an accurate personal-memory assistant. Answer only from "
                        "memory evidence, reason carefully about speaker identity and time, "
                        "and never invent missing facts."
                    ),
                },
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        ))

    outputs = []
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=8192,
        ).to("cuda:0")
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[:, encoded.input_ids.shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for rec, spans, response in zip(candidates, evidence_ids, outputs):
            low = response.lower()
            if args.task == "pair":
                if "<answer>correct</answer>" in low:
                    verdict = "correct"
                elif "<answer>incorrect</answer>" in low:
                    verdict = "incorrect"
                else:
                    verdict = "inconclusive"
                independent_answer = None
                quality_verdict = None
            elif args.task == "independent":
                match = ANSWER_RE.search(response)
                independent_answer = match.group(1).strip() if match else None
                verdict = "answered" if independent_answer is not None else "inconclusive"
                quality_verdict = None
            else:
                match = ANSWER_RE.search(response)
                quality_match = QUALITY_RE.search(response)
                independent_answer = match.group(1).strip() if match else None
                quality_verdict = (
                    quality_match.group(1).lower() if quality_match else None
                )
                verdict = (
                    quality_verdict
                    if quality_verdict is not None and independent_answer is not None
                    else "inconclusive"
                )
            json.dump({
                "step": rec.get("step"),
                "candidate_idx": rec.get("candidate_idx"),
                "qtype": rec.get("qtype"),
                "old_valid": rec.get("valid"),
                "old_reject_stage": rec.get("reject_stage"),
                "question": rec["question"],
                "candidate_answer": rec["proposed_answer"],
                "view": args.view,
                "task": args.task,
                "quality_style": args.quality_style,
                "evidence_span_ids": spans,
                "verdict": verdict,
                "quality_verdict": quality_verdict,
                "independent_answer": independent_answer,
                "response": response,
            }, handle, ensure_ascii=False)
            handle.write("\n")

    print(json.dumps({
        "output": str(output_path),
        "view": args.view,
        "task": args.task,
        "candidates": len(candidates),
        "contract_valid": sum(ANSWER_RE.search(value) is not None for value in outputs),
    }))


if __name__ == "__main__":
    main()
