#!/usr/bin/env python3
"""Mem0 (OSS v1.0.11) LoCoMo 973-Q locked-test evaluation following Mem0's official LoCoMo protocol.

Differences from eval_mem0_locomo.py (which sent each whole session as one user message,
stored no timestamps, and answered without dates):
  * Two Mem0 stores per conversation, one per speaker (official: user_id = f"{speaker}_{idx}").
    Speaker A's store sees A's turns as `user` and B's as `assistant`; the reverse for B.
  * Turns are added in batches of 2 messages, each prefixed with the speaker name.
  * Every add carries metadata={"timestamp": session date}; retrieved memories are shown
    to the answer model as "{timestamp}: {memory}".
  * Retrieval: top-k per speaker (official default 10), and the official ANSWER_PROMPT
    (mem0 evaluation/prompts.py @ v0.1.100), with one appended line asking for only the
    short final answer so that token-level F1 is computed on the answer.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from quarl.memsp.locomo import apply_locomo_qa_repairs
from quarl.memsp.scoring import token_f1

LOCKED_TEST_CONVS = ["conv-41", "conv-42", "conv-44", "conv-47", "conv-48", "conv-50"]
CATEGORY_NAMES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}

# Official Mem0 ANSWER_PROMPT (evaluation/prompts.py, v0.1.100), verbatim except the final line.
ANSWER_PROMPT = """
    You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

    # CONTEXT:
    You have access to memories from two speakers in a conversation. These memories contain
    timestamped information that may be relevant to answering the question.

    # INSTRUCTIONS:
    1. Carefully analyze all provided memories from both speakers
    2. Pay special attention to the timestamps to determine the answer
    3. If the question asks about a specific event or fact, look for direct evidence in the memories
    4. If the memories contain contradictory information, prioritize the most recent memory
    5. If there is a question about time references (like "last year", "two months ago", etc.),
       calculate the actual date based on the memory timestamp. For example, if a memory from
       4 May 2022 mentions "went to India last year," then the trip occurred in 2021.
    6. Always convert relative time references to specific dates, months, or years. For example,
       convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory
       timestamp. Ignore the reference while answering the question.
    7. Focus only on the content of the memories from both speakers. Do not confuse character
       names mentioned in memories with the actual users who created those memories.
    8. The answer should be less than 5-6 words.

    # APPROACH (Think step by step):
    1. First, examine all memories that contain information related to the question
    2. Examine the timestamps and content of these memories carefully
    3. Look for explicit mentions of dates, times, locations, or events that answer the question
    4. If the answer requires calculation (e.g., converting relative time references), show your work
    5. Formulate a precise, concise answer based solely on the evidence in the memories
    6. Double-check that your answer directly addresses the question asked
    7. Ensure your final answer is specific and avoids vague time references

    Memories for user {speaker_1_user_id}:

    {speaker_1_memories}

    Memories for user {speaker_2_user_id}:

    {speaker_2_memories}

    Question: {question}

    Output ONLY the final short answer (less than 5-6 words), with no explanation.

    Answer:
    """


QA_THINKING = True


def clean_answer(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ans = lines[0] if lines else ""
    ans = re.sub(r"^(final\s+)?answer\s*:\s*", "", ans, flags=re.IGNORECASE)
    return ans.strip("\"' .*")


LLM_LOG_LOCK = None


def patch_mem0_llm(mem, enable_thinking, log_path):
    """Inject chat_template_kwargs into Mem0's internal LLM calls and optionally log raw outputs."""
    import threading
    global LLM_LOG_LOCK
    if LLM_LOG_LOCK is None:
        LLM_LOG_LOCK = threading.Lock()
    comp = mem.llm.client.chat.completions
    orig = comp.create

    def create(*a, **kw):
        eb = dict(kw.pop("extra_body", None) or {})
        eb["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        resp = orig(*a, extra_body=eb, **kw)
        if log_path:
            ch = resp.choices[0]
            rec = {
                "finish_reason": ch.finish_reason,
                "content": ch.message.content,
                "reasoning_len": len(getattr(ch.message, "reasoning_content", None) or ""),
                "system_head": str(kw.get("messages", [{}])[0].get("content", ""))[:200],
            }
            with LLM_LOG_LOCK:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return resp

    comp.create = create


def build_mem0(base_url, model_name, embed_model, embed_device, store_path, llm_max_tokens):
    from mem0 import Memory

    config = {
        "history_db_path": os.path.join(store_path, "history.db"),
        "llm": {
            "provider": "openai",
            "config": {
                "model": model_name,
                "api_key": "EMPTY",
                "openai_base_url": base_url,
                "temperature": 0.0,
                "max_tokens": llm_max_tokens,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": embed_model,
                "embedding_dims": 1024,
                "model_kwargs": {"device": embed_device},
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "mem0_locomo",
                "path": store_path,
                "embedding_model_dims": 1024,
            },
        },
    }
    return Memory.from_config(config)


def close_mem0(mem):
    if mem is None:
        return
    for attr in ("vector_store", "_telemetry_vector_store"):
        cl = getattr(getattr(mem, attr, None), "client", None)
        if cl is not None and hasattr(cl, "close"):
            try:
                cl.close()
            except Exception:
                pass


def session_message_lists(conv, sidx, speaker_a, speaker_b):
    """Official add.py: messages for speaker A's store and the role-reversed list for B's store."""
    messages, messages_reverse = [], []
    for chat in conv.get(f"session_{sidx}", []):
        text = chat.get("text", "")
        if chat.get("blip_caption"):
            text = f"{text} [shared image: {chat['blip_caption']}]"
        if chat["speaker"] == speaker_a:
            messages.append({"role": "user", "content": f"{speaker_a}: {text}"})
            messages_reverse.append({"role": "assistant", "content": f"{speaker_a}: {text}"})
        elif chat["speaker"] == speaker_b:
            messages.append({"role": "assistant", "content": f"{speaker_b}: {text}"})
            messages_reverse.append({"role": "user", "content": f"{speaker_b}: {text}"})
        else:
            raise ValueError(f"Unknown speaker: {chat['speaker']}")
    return messages, messages_reverse


def ingest_speaker(mem, user_id, per_session, batch_size, log_prefix):
    """per_session: list of (timestamp, messages). Adds batches of `batch_size` with timestamp metadata."""
    ops = Counter()
    for timestamp, messages in per_session:
        for i in range(0, len(messages), batch_size):
            batch = messages[i:i + batch_size]
            for attempt in range(3):
                try:
                    res = mem.add(batch, user_id=user_id, metadata={"timestamp": timestamp})
                    for r in (res.get("results", []) if isinstance(res, dict) else []):
                        ops[str(r.get("event", "UNKNOWN")).upper()] += 1
                    break
                except Exception as exc:
                    if attempt == 2:
                        ops["ERROR"] += 1
                        print(f"{log_prefix} add error: {exc}", flush=True)
                    else:
                        time.sleep(1)
    return ops


def search_formatted(mem, user_id, query, topk):
    res = mem.search(query=query, user_id=user_id, limit=topk)
    items = res.get("results", []) if isinstance(res, dict) else res
    out = []
    for it in items:
        if not it.get("memory"):
            continue
        ts = (it.get("metadata") or {}).get("timestamp") or it.get("timestamp") or ""
        out.append(f"{ts}: {it['memory']}")
    return out


def answer_question(client, model_name, mems, speakers, conv_id, qa, topk, qa_max_tokens):
    q = qa["question"]
    gold = str(qa["answer"])
    (a_name, a_uid), (b_name, b_uid) = speakers
    mem_a = search_formatted(mems[a_uid], a_uid, q, topk)
    mem_b = search_formatted(mems[b_uid], b_uid, q, topk)
    prompt = ANSWER_PROMPT.format(
        speaker_1_user_id=a_name,
        speaker_2_user_id=b_name,
        speaker_1_memories=json.dumps(mem_a, indent=4),
        speaker_2_memories=json.dumps(mem_b, indent=4),
        question=q,
    )
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": prompt}],
            temperature=0.0,
            max_tokens=qa_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": QA_THINKING}},
        )
        raw = resp.choices[0].message.content or ""
        finish = resp.choices[0].finish_reason
    except Exception as exc:
        raw, finish = f"ERROR: {exc}", "error"
    pred = clean_answer(raw)
    return {
        "conv_id": conv_id,
        "category": CATEGORY_NAMES[qa["category"]],
        "question": q,
        "gold": gold,
        "prediction": pred,
        "raw": raw,
        "finish_reason": finish,
        "f1": token_f1(pred, gold),
        "n_retrieved_a": len(mem_a),
        "n_retrieved_b": len(mem_b),
    }


def run_conversation(args, sample, client):
    conv_id = sample["sample_id"]
    conv = sample["conversation"]
    speaker_a, speaker_b = conv["speaker_a"], conv["speaker_b"]
    a_uid, b_uid = f"{speaker_a}_{conv_id}", f"{speaker_b}_{conv_id}"

    sess_nums = sorted(int(m.group(1)) for k in conv if (m := re.fullmatch(r"session_(\d+)", k)))
    if args.max_sessions:
        sess_nums = sess_nums[: args.max_sessions]
    per_a, per_b = [], []
    for sidx in sess_nums:
        ts = conv.get(f"session_{sidx}_date_time", "")
        msgs, msgs_rev = session_message_lists(conv, sidx, speaker_a, speaker_b)
        if msgs:
            per_a.append((ts, msgs))
            per_b.append((ts, msgs_rev))

    tmp_root = tempfile.mkdtemp(prefix=f"mem0off_{conv_id}_")
    mems = {}
    try:
        for uid in (a_uid, b_uid):
            path = os.path.join(tmp_root, re.sub(r"[^A-Za-z0-9_-]", "_", uid))
            os.makedirs(path, exist_ok=True)
            mems[uid] = build_mem0(args.base_url, args.model, args.embed_model, args.embed_device, path, args.llm_max_tokens)
            patch_mem0_llm(mems[uid], args.enable_thinking, args.llm_log)

        t_ing = time.time()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(ingest_speaker, mems[a_uid], a_uid, per_a, args.batch_size, f"[{conv_id}/{speaker_a}]")
            fb = pool.submit(ingest_speaker, mems[b_uid], b_uid, per_b, args.batch_size, f"[{conv_id}/{speaker_b}]")
            ops = fa.result() + fb.result()
        n_stored = {}
        for uid in (a_uid, b_uid):
            got = mems[uid].get_all(user_id=uid)
            n_stored[uid] = len(got.get("results", [])) if isinstance(got, dict) else len(got)
        print(f"[{conv_id}] ingested {len(sess_nums)} sessions in {time.time()-t_ing:.1f}s | "
              f"stored={n_stored} | ops={dict(ops)}", flush=True)

        qas = [qa for qa in sample.get("qa", [])
               if qa.get("category") in CATEGORY_NAMES and qa.get("answer") is not None]
        if args.max_questions:
            qas = qas[: args.max_questions]
        rows = []
        speakers = ((speaker_a, a_uid), (speaker_b, b_uid))
        with ThreadPoolExecutor(max_workers=args.qa_workers) as pool:
            futs = [pool.submit(answer_question, client, args.model, mems, speakers, conv_id, qa,
                                args.topk, args.qa_max_tokens) for qa in qas]
            for fut in as_completed(futs):
                rows.append(fut.result())
        conv_f1 = sum(r["f1"] for r in rows) / max(1, len(rows)) * 100.0
        print(f"[{conv_id}] QA done ({len(rows)} Qs) | F1={conv_f1:.2f}", flush=True)
        return rows, ops, n_stored
    finally:
        for m in mems.values():
            close_mem0(m)
        shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--embed-model",
                    default=os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/models/bge-large-en-v1.5")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--locomo-json", default=str(REPO_ROOT / "data/raw/locomo10.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--topk", type=int, default=10, help="memories retrieved per speaker (official default 10)")
    ap.add_argument("--batch-size", type=int, default=2, help="messages per add call (official default 2)")
    ap.add_argument("--qa-workers", type=int, default=16)
    ap.add_argument("--conv-workers", type=int, default=6)
    ap.add_argument("--llm-max-tokens", type=int, default=8192)
    ap.add_argument("--qa-max-tokens", type=int, default=8192)
    ap.add_argument("--convs", nargs="+", default=LOCKED_TEST_CONVS)
    ap.add_argument("--thinking", choices=["on", "off"], default="on",
                    help="Qwen3 thinking mode for Mem0's internal calls and the answer call")
    ap.add_argument("--llm-log", default="", help="debug: jsonl path to log Mem0's raw LLM outputs")
    ap.add_argument("--max-sessions", type=int, default=0, help="debug: limit sessions per conversation")
    ap.add_argument("--max-questions", type=int, default=0, help="debug: limit questions per conversation")
    args = ap.parse_args()
    args.enable_thinking = args.thinking == "on"
    global QA_THINKING
    QA_THINKING = args.enable_thinking

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.locomo_json, encoding="utf-8") as fh:
        samples = apply_locomo_qa_repairs(json.load(fh))
    by_id = {s["sample_id"]: s for s in samples}

    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    mem0_root_tmp = tempfile.mkdtemp(prefix="mem0off_root_")
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = mem0_root_tmp

    all_rows, op_counts, stored = [], Counter(), {}
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.conv_workers) as pool:
            futs = {pool.submit(run_conversation, args, by_id[c], client): c for c in args.convs}
            for fut in as_completed(futs):
                rows, ops, n_stored = fut.result()
                all_rows.extend(rows)
                op_counts += ops
                stored.update(n_stored)
    finally:
        shutil.rmtree(mem0_root_tmp, ignore_errors=True)

    by_cat = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r["f1"])
    summary = {
        "model": args.model,
        "protocol": "mem0-official-locomo (per-speaker stores, batch=2, timestamp metadata, official answer prompt)",
        "mem0_version": "1.0.11",
        "topk_per_speaker": args.topk,
        "thinking": args.thinking,
        "n_questions": len(all_rows),
        "overall_f1": round(sum(r["f1"] for r in all_rows) / max(1, len(all_rows)) * 100.0, 2),
        "by_category": {c: {"n": len(v), "f1": round(sum(v) / max(1, len(v)) * 100.0, 2)}
                        for c, v in sorted(by_cat.items())},
        "empty_predictions": sum(1 for r in all_rows if not r["prediction"].strip()),
        "truncated_answers": sum(1 for r in all_rows if r.get("finish_reason") == "length"),
        "op_counts": dict(op_counts),
        "stored_per_store": stored,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== MEM0 (OFFICIAL PROTOCOL) LOCOMO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
