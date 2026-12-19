#!/usr/bin/env python3
"""Inference-only Mem0 (v1.0.11, full ADD/UPDATE/DELETE/NONE ops) evaluation on LoCoMo 973-Q locked test.

Evaluates a local OpenAI-compatible SGLang server (e.g., Qwen3-8B Base vs Qwen3-8B + MemSP)
plugged directly into Mem0 1.0.11 with local bge-large-en-v1.5 embeddings and embedded Qdrant.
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
CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
}

QA_SYSTEM_PROMPT = (
    "You are a precise memory question-answering assistant. "
    "Answer the question using ONLY the retrieved memories below. "
    "Output ONLY the short direct answer (typically 1-8 words, never a full sentence or explanation). "
    "For lists, return comma-separated items."
)


def clean_answer(text: str) -> str:
    if not text:
        return ""
    # Strip any residual <think>...</think> or <answer>...</answer> tags if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    # Take first non-empty line, strip surrounding quotes
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ans = lines[0] if lines else ""
    return ans.strip("\"' .")


def build_mem0(base_url: str, model_name: str, embed_model: str, qdrant_path: str):
    from mem0 import Memory

    config = {
        "history_db_path": os.path.join(qdrant_path, "history.db"),
        "llm": {
            "provider": "openai",
            "config": {
                "model": model_name,
                "api_key": "EMPTY",
                "openai_base_url": base_url,
                "temperature": 0.0,
                "max_tokens": 4096,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": embed_model,
                "embedding_dims": 1024,
                "model_kwargs": {"device": "cpu"},
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "mem0_locomo",
                "path": qdrant_path,
                "embedding_model_dims": 1024,
            },
        },
    }
    return Memory.from_config(config)


def format_session_messages(conv_dict: dict, sess_idx: int) -> list:
    date_str = conv_dict.get(f"session_{sess_idx}_date_time", "")
    turns = conv_dict.get(f"session_{sess_idx}", [])
    if not turns:
        return []
    speaker_a = conv_dict.get("speaker_a", "Speaker A")
    lines = []
    if date_str:
        lines.append(f"[Session {sess_idx} Date: {date_str}]")
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = t.get("text", "")
        if t.get("blip_caption"):
            txt = f"{txt} [shared image: {t['blip_caption']}]"
        lines.append(f"{spk}: {txt}")
    # Send session as a single user message so Mem0 extracts & reconciles all facts for this session
    return [{"role": "user", "content": "\n".join(lines)}]


def answer_question(client: OpenAI, model_name: str, memory, conv_id: str, qa: dict, topk: int) -> dict:
    q = qa["question"]
    gold = str(qa["answer"])
    cat_id = qa["category"]
    cat_name = CATEGORY_NAMES[cat_id]

    search_res = memory.search(query=q, user_id=conv_id, limit=topk)
    items = search_res.get("results", []) if isinstance(search_res, dict) else search_res
    mem_lines = [f"- {it.get('memory', '')}" for it in items if it.get("memory")]
    context = "\n".join(mem_lines) if mem_lines else "(No memories retrieved)"

    user_msg = f"Retrieved memories:\n{context}\n\nQuestion: {q}\nShort direct answer:"
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": QA_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=2048,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as exc:
        raw = f"ERROR: {exc}"

    pred = clean_answer(raw)
    f1 = token_f1(pred, gold)
    return {
        "conv_id": conv_id,
        "category": cat_name,
        "question": q,
        "gold": gold,
        "prediction": pred,
        "raw": raw,
        "f1": f1,
        "n_retrieved": len(mem_lines),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", required=True, help="Served model name in SGLang")
    ap.add_argument(
        "--embed-model",
        default=os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/models/bge-large-en-v1.5",
    )
    ap.add_argument("--locomo-json", default=str(REPO_ROOT / "data/raw/locomo10.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--qa-workers", type=int, default=16)
    ap.add_argument("--convs", nargs="+", default=LOCKED_TEST_CONVS)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.locomo_json, encoding="utf-8") as fh:
        samples = apply_locomo_qa_repairs(json.load(fh))
    by_id = {s["sample_id"]: s for s in samples}

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    mem0_root_tmp = tempfile.mkdtemp(prefix="mem0_root_")
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = mem0_root_tmp
    all_rows = []
    op_counts = Counter()
    t0 = time.time()

    try:
      for conv_id in args.convs:
        sample = by_id[conv_id]
        conv = sample["conversation"]
        qdrant_tmp = tempfile.mkdtemp(prefix=f"mem0_{conv_id}_")
        mem = None
        try:
            mem = build_mem0(args.base_url, args.model, args.embed_model, qdrant_tmp)
            # Ingest all sessions chronologically
            sess_nums = sorted(
                int(m.group(1))
                for k in conv.keys()
                if (m := re.fullmatch(r"session_(\d+)", k))
            )
            t_ing = time.time()
            conv_ops = Counter()
            for sidx in sess_nums:
                msgs = format_session_messages(conv, sidx)
                if not msgs:
                    continue
                try:
                    res = mem.add(msgs, user_id=conv_id)
                    results = res.get("results", []) if isinstance(res, dict) else []
                    for r in results:
                        ev = str(r.get("event", "UNKNOWN")).upper()
                        conv_ops[ev] += 1
                        op_counts[ev] += 1
                except Exception as exc:
                    conv_ops["ERROR"] += 1
                    op_counts["ERROR"] += 1
                    print(f"[{conv_id}] session_{sidx} add error: {exc}", flush=True)

            all_mems = mem.get_all(user_id=conv_id)
            n_stored = len(all_mems.get("results", [])) if isinstance(all_mems, dict) else len(all_mems)
            print(
                f"[{conv_id}] ingested {len(sess_nums)} sessions in {time.time()-t_ing:.1f}s | "
                f"stored={n_stored} | ops={dict(conv_ops)}",
                flush=True,
            )

            # Evaluate official category 1-4 questions
            qas = [
                qa for qa in sample.get("qa", [])
                if qa.get("category") in CATEGORY_NAMES and qa.get("answer") is not None
            ]
            t_qa = time.time()
            conv_rows = []
            with ThreadPoolExecutor(max_workers=args.qa_workers) as pool:
                futs = [
                    pool.submit(answer_question, client, args.model, mem, conv_id, qa, args.topk)
                    for qa in qas
                ]
                for fut in as_completed(futs):
                    conv_rows.append(fut.result())

            conv_f1 = sum(r["f1"] for r in conv_rows) / max(1, len(conv_rows)) * 100.0
            print(
                f"[{conv_id}] QA done ({len(conv_rows)} Qs in {time.time()-t_qa:.1f}s) | "
                f"F1={conv_f1:.2f}",
                flush=True,
            )
            all_rows.extend(conv_rows)
        finally:
            if mem is not None:
                for attr in ("vector_store", "_telemetry_vector_store"):
                    vs = getattr(mem, attr, None)
                    cl = getattr(vs, "client", None)
                    if cl is not None and hasattr(cl, "close"):
                        try:
                            cl.close()
                        except Exception:
                            pass
            shutil.rmtree(qdrant_tmp, ignore_errors=True)
    finally:
        shutil.rmtree(mem0_root_tmp, ignore_errors=True)

    # Aggregate results
    by_cat = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r["f1"])
    summary = {
        "model": args.model,
        "mem0_version": "1.0.11",
        "n_questions": len(all_rows),
        "overall_f1": round(sum(r["f1"] for r in all_rows) / max(1, len(all_rows)) * 100.0, 2),
        "by_category": {
            cat: {
                "n": len(vals),
                "f1": round(sum(vals) / max(1, len(vals)) * 100.0, 2),
            }
            for cat, vals in sorted(by_cat.items())
        },
        "op_counts": dict(op_counts),
        "elapsed_s": round(time.time() - t0, 1),
    }

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== MEM0 LOCOMO 973-Q SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
