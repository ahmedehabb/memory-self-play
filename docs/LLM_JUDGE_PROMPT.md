# LLM-as-a-Judge prompt (evaluation)

Used for the LLM-as-a-Judge accuracy (J) in the paper's comparison with other memory methods (Table 2) and given as Prompt D.7 in the paper's appendix. It is the prompt of Memory-R2 (Appendix C.1, Figure 9), unchanged.

- Judge model: `gpt-4o-mini`, temperature 0, JSON output (`response_format: json_object`).
- The prompt is sent as a single user message; there is no system prompt.
- J is the percentage of answers labeled `CORRECT`.
- Implementation: [`eval_frameworks/llm_judge_locomo.py`](../eval_frameworks/llm_judge_locomo.py). Results: [PAPER_TABLES.md](PAPER_TABLES.md) (LLM-as-a-Judge section).

This judge is used only for evaluation. The answer grader used during training is a different prompt ([`quarl/memsp/self_judge.py`](../quarl/memsp/self_judge.py)).

```text
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'.
You will be given:
(1) a question, (2) a gold (ground truth) answer, (3) a generated answer.
The gold answer is usually concise; the generated answer may be longer.
Be generous: if the generated answer touches on the same topic/date as
the gold, count CORRECT. Different formats for the same date (e.g. "May 7"
vs "7 May") are CORRECT.
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}
First give a one-sentence reasoning, then finish with CORRECT or WRONG. Do
NOT include both.
Return a JSON object with key "label" whose value is exactly "CORRECT"
or "WRONG".
```

Run:

```bash
OPENAI_API_KEY=... python3 eval_frameworks/llm_judge_locomo.py preds.jsonl judged.jsonl
```
