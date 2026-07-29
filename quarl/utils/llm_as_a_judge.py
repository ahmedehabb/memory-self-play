import logging
import random
import re
from typing import Any, Dict, List

from openai import OpenAI

from quarl.utils.openai_pool import RoundRobinOpenAI

logger = logging.getLogger(__name__)


class SyncLLMAsAJudge:
    """Synchronous LLM-as-a-Judge implementation"""

    def __init__(self, base_url: str, api_key: str, model: str):
        """
        Initialize synchronous LLM judge

        Args:
            base_url: Base URL for OpenAI API
            api_key: API key
            model: Model name to use
        """
        self.client_pool = RoundRobinOpenAI(
            base_url, api_key=api_key, timeout=30.0, max_retries=3
        )
        # Retain the historical attribute for diagnostics and test doubles.
        self.client = self.client_pool.clients[0]
        self.model = model

    def _chat_completion_create(self, **kwargs):
        pool = getattr(self, "client_pool", None)
        if pool is not None:
            return pool.chat_completion_create(**kwargs)
        return self.client.chat.completions.create(**kwargs)

    def model_based_match(self, question: str, golden_answer: Any, model_answer: str) -> bool:
        """Model-based answer matching"""
        prompt = f"""
Please determine whether the model’s answer is consistent with the reference answer:

Question: {question}
Model Answer: {model_answer}
Reference Answer: {golden_answer}

Evaluation Criteria:
1. The model answer must accurately respond to the question and be consistent with the reference answer in meaning.
2. For numerical questions, the values must be equal or very close.
3. For textual questions, the core meaning must be correct.
4. Differences in wording or language are allowed as long as the core answer is the same.
5. If the model answer includes the correct answer and does not contain conflicting information, it is also considered correct.
6. If the reference answer lists multiple distinct items, the model answer must cover all of them; covering only some of the items is Wrong.

Please respond only with "Correct" or "Wrong". Do not provide any additional explanation.
"""

        try:
            is_gptoss = "gpt-oss" in self.model.lower()
            response = self._chat_completion_create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional judge who evaluates the correctness of answers based on given criteria.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=256 if is_gptoss else 10,
                extra_body={"reasoning_effort": "low"} if is_gptoss else {},
            )

            judgment = (response.choices[0].message.content or "").strip()
            logger.debug(f"LLM judgment result: {judgment}")

            normalized = judgment.casefold()
            if normalized not in {"correct", "wrong"}:
                logger.error("LLM match judge violated output contract: %r", judgment)
                return False
            return normalized == "correct"

        except Exception as e:
            logger.error(f"LLM judgment error: {e}")
            return False

    def batch_model_based_match(self, evaluations: list[dict]) -> list[bool]:
        """
        Batch evaluation of answers

        Args:
            evaluations: List of dictionaries containing question, golden_answer, model_answer

        Returns:
            list[bool]: Judgment result for each answer
        """
        results = []
        for eval_data in evaluations:
            try:
                result = self.model_based_match(
                    question=eval_data["question"],
                    golden_answer=eval_data["golden_answer"],
                    model_answer=eval_data["model_answer"],
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Batch evaluation error: {e}")
                results.append(False)
        return results

    def model_based_answer(self, materials, question, temperature: float = 0.1, max_tokens: int = 70) -> str:
        """
        Model-based answer generation
        """

        prompt = f"""
Answer the given question based on the provided materials. You should first conduct very concise reasoning within 50 words, and then directly provide your answer without detailed illustrations after saying 'Answer:'. Materials: {materials}\n Question: {question}\n
"""

        try:
            is_gptoss = "gpt-oss" in self.model.lower()
            response_result = self._chat_completion_create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max(max_tokens, 256) if is_gptoss else max_tokens,
                extra_body={"reasoning_effort": "low"} if is_gptoss else {},
            )

            answer = (response_result.choices[0].message.content or "").strip()

            return answer

        except Exception as e:
            logger.error(f"LLM answer error: {e}")
            return ""

    def sufficiency_check(
        self,
        memory: str,
        question: str,
        golden_answer: Any,
        n_votes: int = 3,
        method: str = "answer_match",
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """Judge whether `memory` alone suffices to answer `question` with `golden_answer`.

        Used as the writer's dense reward and the solver's curator (MemSP plan M4.3).

        method:
            "answer_match" - judge answers the question from the memory only, then the
                             answer is matched against the gold (reuses SSP's two calls).
            "direct"       - judge is shown memory + question + gold and asked yes/no
                             whether the memory contains sufficient information.
        Majority vote over n_votes samples; ties count as insufficient.
        """
        votes: List[bool] = []
        details: List[str] = []
        errors: List[str] = []
        temp = temperature if n_votes > 1 else 0.1
        answer_prompt = f"""
Answer the question using ONLY the memory entries below.

Rules:
- Entries may begin with a bracketed session timestamp like "[1:56 pm on 8 May, 2023]". Resolve any relative time expressions in the entries ("yesterday", "next month", "last summer") into absolute dates using that entry's timestamp, and answer with the absolute date.
- If the question asks for multiple items, list ALL items supported by the memory.
- Check every entry carefully, including descriptions of shared photos. Reasonable inference from what the entries say is allowed.
- Only if, after checking every entry, the needed fact is genuinely absent, reply exactly: insufficient information

First reason very concisely (under 50 words), then give your final answer after 'Answer:'.

MEMORY:
{memory}

Question: {question}
"""
        for _ in range(n_votes):
            extra_body = ({"reasoning_effort": "low"}
                          if "gpt-oss" in self.model.lower() else {})
            if method == "answer_match":
                try:
                    resp = self._chat_completion_create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": "You are a careful assistant that answers strictly from the provided memory."},
                            {"role": "user", "content": answer_prompt},
                        ],
                        temperature=temp,
                        max_tokens=200,
                        extra_body=extra_body,
                    )
                    ans = (resp.choices[0].message.content or "").strip()
                except Exception as e:
                    logger.error(f"LLM sufficiency answer error: {e}")
                    ans = "insufficient information"
                    errors.append(str(e))
                if "insufficient information" in ans.lower():
                    ok = False
                else:
                    ok = self.model_based_match(question, golden_answer, ans)
                votes.append(ok)
                details.append(ans)
            elif method == "direct":
                prompt = f"""
You are auditing a memory store. Decide whether the MEMORY below contains sufficient information to derive the reference answer to the question. The answer must be derivable from the memory alone, without outside knowledge.

If the reference answer is an absolute date/month/year and the memory instead states a relative time expression (e.g. "one year ago", "last month"), resolve that expression against the memory's own attached timestamp before deciding -- treat it as sufficient if the resolved date matches, do not mark it insufficient merely because the wording is relative rather than absolute.

MEMORY:
{memory}

Question: {question}
Reference Answer: {golden_answer}

Respond with "Yes" or "No", followed by a colon and a reason in at most 12 words, e.g. "No: memory never mentions the puppy's name". Do not write anything else.
"""
                call_error = None
                try:
                    resp = self._chat_completion_create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": "You are a strict auditor of memory sufficiency."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=temp,
                        # Reasoning models such as GPT-OSS spend completion
                        # tokens in a separate reasoning channel before emitting
                        # the final Yes/No. Five tokens can therefore yield an
                        # empty `content` and a systematic false negative.
                        # GPT-OSS commonly spends 130--250 tokens in hidden
                        # reasoning even for a short binary audit.  With real
                        # 1k-token memory banks, a 256-token cap can therefore
                        # finish with empty `content` despite a healthy server.
                        # Leave enough headroom for reasoning plus the required
                        # one-line verdict; the prompt still constrains visible
                        # output to 12 words. Observed 512 still hit 3/3 empty
                        # responses in production (2026-07-19) with 5 training
                        # runs sharing one judge GPU at 100% util - raised to
                        # give more headroom against both larger memory banks
                        # and load-induced reasoning-length variance.
                        max_tokens=900,
                        extra_body=extra_body,
                    )
                    text = (resp.choices[0].message.content or "").strip()
                except Exception as e:
                    logger.error(f"LLM sufficiency error: {e}")
                    text = ""
                    call_error = str(e)
                match = re.fullmatch(r"(Yes|No):\s+([^\r\n]+)", text)
                verdict = match.group(1) if match else None
                if verdict is None and text:
                    # Tolerant fallback: judges occasionally wrap the verdict in
                    # preamble, markdown, or casing variants instead of the exact
                    # "Yes:/No: reason" line (observed 2026-07-19, aborting a run
                    # at step 7). Accept the output when every verdict-looking
                    # line agrees on one reading; stay a contract violation when
                    # none or both appear.
                    hits = {
                        m.group(1).capitalize()
                        for m in re.finditer(r"(?im)^[\s>*#\"'`-]*(yes|no)\b", text)
                    }
                    if len(hits) == 1:
                        verdict = hits.pop()
                if verdict is None:
                    # Count one failed request as one failed vote. Previously
                    # an API exception was appended here a second time as a
                    # format error, so one timeout looked like a 2/3 judge
                    # outage and incorrectly aborted the entire train step.
                    if call_error is not None:
                        errors.append(call_error)
                    elif not text:
                        errors.append("empty response")
                    else:
                        errors.append(f"judge violated output contract: {text!r}")
                    votes.append(False)
                else:
                    votes.append(verdict == "Yes")
                details.append(text)
            else:
                raise ValueError(f"unknown sufficiency method: {method}")

        # Never turn a dead/misconfigured judge into a writer-learning signal.
        # A single failed vote can be outvoted, but if a majority of the calls
        # failed there is no trustworthy verdict to return.  The trainer lets
        # this exception abort the step instead of recording a false write gap.
        if len(errors) * 2 >= n_votes:
            raise RuntimeError(
                f"sufficiency judge failed on {len(errors)}/{n_votes} votes: {errors[0]}"
            )
        sufficient = sum(votes) * 2 > len(votes)
        return {"sufficient": sufficient, "votes": votes, "details": details, "errors": errors}

    def close(self):
        """Close client connection"""
        if hasattr(self, "client_pool"):
            self.client_pool.close()
        elif hasattr(self, "client"):
            self.client.close()

    def __del__(self):
        """Auto close on destruction"""
        self.close()


# Singleton pattern management
_global_judge = None


def get_global_judge(base_url: str, api_key: str, model: str = "gpt-4") -> SyncLLMAsAJudge:
    """Get global judge instance"""
    global _global_judge
    if _global_judge is None:
        _global_judge = SyncLLMAsAJudge(base_url=base_url, api_key=api_key, model=model)
    return _global_judge


def create_sync_llm_judge(base_url: str, api_key: str, model: str = "gpt-4") -> SyncLLMAsAJudge:
    """Create synchronous LLM judge instance"""
    return SyncLLMAsAJudge(base_url=base_url, api_key=api_key, model=model)


# Usage example
def example_usage():
    """Usage example"""
    import os

    base_url = os.getenv("QUARK_BASE_URL")
    model = os.getenv("QUARK_MODEL")
    judge = create_sync_llm_judge(base_url=base_url, api_key="your-api-key", model=model)

    # Single evaluation
    result = judge.model_based_match(
        question="What is the capital of France?", golden_answer="Paris", model_answer="Paris is the capital city of France"
    )
    print(f"Evaluation result: {result}")

    # Batch evaluation
    evaluations = [
        {"question": "What is 1+1?", "golden_answer": "2", "model_answer": "The answer is 2"},
        {"question": "How many moons does Earth have?", "golden_answer": "1", "model_answer": "Earth has one natural satellite, the Moon"},
    ]

    batch_results = judge.batch_model_based_match(evaluations)
    print(f"Batch evaluation results: {batch_results}")

    # Explicit close (optional)
    judge.close()


if __name__ == "__main__":
    example_usage()
