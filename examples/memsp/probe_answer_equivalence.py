#!/usr/bin/env python3
"""Compare independently generated gate answers with proposer answers."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quarl.memsp.scoring import best_token_f1


TEMPLATE = (
    "Decide whether two answers to the same question have the same factual meaning. "
    "Answer A was generated independently from evidence without seeing Answer B. Neither answer "
    "is automatically authoritative. Compare them AS FILLS FOR THE QUESTION, not as standalone "
    "sentences: a concise answer such as 'pizza' or '16 December 2022' need not redundantly repeat "
    "the person, action, or event already named in the question. Equivalence does not require "
    "identical detail: if both answers supply the same complete direct answer, an extra "
    "explanation, consequence, or descriptive modifier that does not change that answer is "
    "harmless. A missing requested component means an answer slot explicitly required by the "
    "question, not merely a detail mentioned by the other answer. Treat harmless paraphrases, "
    "short-versus-sentence answers, and equivalent date formats as equivalent. Treat different "
    "entities, dates, counts, relations, an actually missing requested answer slot, a "
    "contradictory or answer-changing addition, and Unknown versus a substantive answer as not "
    "equivalent.\n\n"
    "Example: for 'What did the funding enable?', 'repairs and renovations' and 'repairs and "
    "renovations, making the school safer' are Equivalent; the second only explains the same "
    "answer. For 'Which two activities did Lee start?', 'swimming' and 'swimming and yoga' are "
    "NotEquivalent; an explicitly requested list item is missing.\n\n"
    "Question: {question}\n"
    "Answer A: {independent_answer}\n"
    "Answer B: {candidate_answer}\n\n"
    "Reason briefly, then end with exactly <answer>Equivalent</answer> or "
    "<answer>NotEquivalent</answer>."
)

VERDICT_RE = re.compile(r"<answer>\s*(Equivalent|NotEquivalent)\s*</answer>", re.I)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    records = []
    with open(args.input, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            answer = rec.get("independent_answer")
            if not answer:
                continue
            lexical_f1 = best_token_f1(answer, [rec["candidate_answer"]])
            if lexical_f1 >= args.threshold:
                continue
            rec["lexical_f1"] = lexical_f1
            records.append(rec)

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
    for rec in records:
        user = TEMPLATE.format(
            question=rec["question"],
            independent_answer=rec["independent_answer"],
            candidate_answer=rec["candidate_answer"],
        )
        prompts.append(tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You compare answers strictly by factual meaning."},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        ))

    responses = []
    for start in range(0, len(prompts), args.batch_size):
        encoded = tokenizer(
            prompts[start : start + args.batch_size],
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
        responses.extend(tokenizer.batch_decode(
            generated[:, encoded.input_ids.shape[1] :], skip_special_tokens=True
        ))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for rec, response in zip(records, responses):
            match = VERDICT_RE.search(response)
            verdict = match.group(1).lower() if match else "inconclusive"
            json.dump({
                "step": rec.get("step"),
                "candidate_idx": rec.get("candidate_idx"),
                "qtype": rec.get("qtype"),
                "question": rec["question"],
                "candidate_answer": rec["candidate_answer"],
                "independent_answer": rec["independent_answer"],
                "lexical_f1": rec["lexical_f1"],
                "view": rec["view"],
                "verdict": verdict,
                "response": response,
            }, handle, ensure_ascii=False)
            handle.write("\n")

    print(json.dumps({
        "input": args.input,
        "output": str(output),
        "compared": len(records),
        "equivalent": sum(
            VERDICT_RE.search(value) is not None
            and VERDICT_RE.search(value).group(1).lower() == "equivalent"
            for value in responses
        ),
        "not_equivalent": sum(
            VERDICT_RE.search(value) is not None
            and VERDICT_RE.search(value).group(1).lower() == "notequivalent"
            for value in responses
        ),
        "inconclusive": sum(VERDICT_RE.search(value) is None for value in responses),
    }))


if __name__ == "__main__":
    main()
