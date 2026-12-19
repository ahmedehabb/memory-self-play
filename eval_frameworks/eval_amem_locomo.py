#!/usr/bin/env python3
"""Inference-only A-Mem (official WujiangXu/A-mem AgenticMemorySystem) evaluation on LoCoMo 973-Q locked test.

Plugs a local OpenAI-compatible SGLang server (e.g. Qwen3-8B Base vs Qwen3-8B + MemSP s25)
into A-Mem's AgenticMemorySystem (Zettelkasten note construction + dynamic linking + memory evolution)
with local bge-large-en-v1.5 embeddings and our canonical LoCoMo Token F1 scorer.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent
AMEM_ROOT = Path(__file__).resolve().parent / "A-mem"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AMEM_ROOT))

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
    "Answer the question using ONLY the retrieved memory notes below. "
    "Output ONLY the short direct answer (typically 1-8 words, never a full sentence or explanation). "
    "For lists, return comma-separated items."
)


def clean_answer(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ans = lines[0] if lines else ""
    return ans.strip("\"' .")


class LocalOpenAIChatController:
    """Drop-in LLM controller for A-Mem that calls a local SGLang OpenAI-compatible server."""

    def __init__(self, base_url: str, model: str, max_tokens: int = 4096):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.model = model
        self.max_tokens = max_tokens

    def get_completion(self, prompt: str, response_format: dict = None, temperature: float = 0.0) -> str:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if response_format and "json_schema" in response_format:
            kwargs["response_format"] = response_format
        try:
            resp = self.client.chat.completions.create(**kwargs)
            txt = resp.choices[0].message.content or ""
        except Exception:
            # Retry without strict json_schema if server rejects schema
            kwargs.pop("response_format", None)
            try:
                resp = self.client.chat.completions.create(**kwargs)
                txt = resp.choices[0].message.content or ""
            except Exception:
                return "{}"
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        # Strip markdown fences if present
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL)
        if m:
            txt = m.group(1).strip()
        return txt or "{}"


def build_amem(base_url: str, model_name: str, embed_model: str):
    import memory_layer

    # Instantiate AgenticMemorySystem with our local bge-large-en-v1.5 retriever and OpenAI SGLang controller
    ams = memory_layer.AgenticMemorySystem.__new__(memory_layer.AgenticMemorySystem)
    ams.memories = {}
    ams.refresh_index = True
    ams.retriever = memory_layer.SimpleEmbeddingRetriever(embed_model)
    ctrl = LocalOpenAIChatController(base_url=base_url, model=model_name, max_tokens=4096)

    class _Wrapper:
        def __init__(self, llm):
            self.llm = llm

    ams.llm_controller = _Wrapper(ctrl)
    ams.evo_cnt = 0
    ams.evo_threshold = 100
    ams.evolution_system_prompt = memory_layer.AgenticMemorySystem.__init__.__code__.co_consts
    # Copy exact evolution prompt from a temporary template lookup
    ams.evolution_system_prompt = '''
                                You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
                                Analyze the new memory note according to keywords and context, also with their several nearest neighbors memory.
                                Make decisions about its evolution.

                                The new memory context:
                                {context}
                                content: {content}
                                keywords: {keywords}

                                The nearest neighbors memories:
                                {nearest_neighbors_memories}

                                Based on this information, determine:
                                1. Should this memory be evolved? Consider its relationships with other memories.
                                2. What specific actions should be taken (strengthen, update_neighbor)?
                                   2.1 If choose to strengthen the connection, which memory should it be connected to? Can you give the updated tags of this memory?
                                   2.2 If choose to update_neighbor, you can update the context and tags of these memories based on the understanding of these memories. If the context and the tags are not updated, the new context and tags should be the same as the original ones. Generate the new context and tags in the sequential order of the input neighbors.
                                Tags should be determined by the content of these characteristic of these memories, which can be used to retrieve them later and categorize them.
                                Note that the length of new_tags_neighborhood must equal the number of input neighbors, and the length of new_context_neighborhood must equal the number of input neighbors.
                                The number of neighbors is {neighbor_number}.
                                Return your decision in JSON format with the following structure:
                                {{
                                    "should_evolve": True or False,
                                    "actions": ["strengthen", "update_neighbor"],
                                    "suggested_connections": ["neighbor_memory_ids"],
                                    "tags_to_update": ["tag_1",..."tag_n"],
                                    "new_context_neighborhood": ["new context",...,"new context"],
                                    "new_tags_neighborhood": [["tag_1",...,"tag_n"],...["tag_1",...,"tag_n"]],
                                }}
                                '''
    return ams


def format_session_note(conv_dict: dict, sess_idx: int) -> tuple:
    date_str = conv_dict.get(f"session_{sess_idx}_date_time", "")
    turns = conv_dict.get(f"session_{sess_idx}", [])
    if not turns:
        return "", date_str
    lines = []
    if date_str:
        lines.append(f"[Session {sess_idx} Date: {date_str}]")
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = t.get("text", "")
        if t.get("blip_caption"):
            txt = f"{txt} [shared image: {t['blip_caption']}]"
        lines.append(f"{spk}: {txt}")
    return "\n".join(lines), date_str


def answer_question(client: OpenAI, model_name: str, ams, conv_id: str, qa: dict, topk: int) -> dict:
    q = qa["question"]
    gold = str(qa["answer"])
    cat_name = CATEGORY_NAMES[qa["category"]]

    try:
        context = ams.find_related_memories_raw(q, k=topk)
        if not isinstance(context, str):
            context = "\n".join(str(x) for x in context)
    except Exception as exc:
        context = f"(retrieval error: {exc})"

    user_msg = f"Retrieved memory notes:\n{context}\n\nQuestion: {q}\nShort direct answer:"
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
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--embed-model",
        default=os.environ.get("MEMSP_WORKSPACE", os.path.expanduser("~/memsp_workspace")) + "/models/bge-large-en-v1.5",
    )
    ap.add_argument("--locomo-json", default=str(REPO_ROOT / "data/raw/locomo10.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--qa-workers", type=int, default=16)
    ap.add_argument("--convs", nargs="+", default=LOCKED_TEST_CONVS)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.locomo_json, encoding="utf-8") as fh:
        samples = apply_locomo_qa_repairs(json.load(fh))
    by_id = {s["sample_id"]: s for s in samples}

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    all_rows = []
    total_notes = 0
    total_evolutions = 0
    t0 = time.time()

    for conv_id in args.convs:
        sample = by_id[conv_id]
        conv = sample["conversation"]
        ams = build_amem(args.base_url, args.model, args.embed_model)

        sess_nums = sorted(
            int(m.group(1))
            for k in conv.keys()
            if (m := re.fullmatch(r"session_(\d+)", k))
        )
        t_ing = time.time()
        for sidx in sess_nums:
            content, date_str = format_session_note(conv, sidx)
            if not content:
                continue
            try:
                ams.add_note(content, time=date_str or None)
            except Exception as exc:
                print(f"[{conv_id}] session_{sidx} add_note error: {exc}", flush=True)

        total_notes += len(ams.memories)
        total_evolutions += ams.evo_cnt
        print(
            f"[{conv_id}] ingested {len(sess_nums)} sessions in {time.time()-t_ing:.1f}s | "
            f"notes={len(ams.memories)} | evolutions={ams.evo_cnt}",
            flush=True,
        )

        qas = [
            qa for qa in sample.get("qa", [])
            if qa.get("category") in CATEGORY_NAMES and qa.get("answer") is not None
        ]
        t_qa = time.time()
        conv_rows = []
        with ThreadPoolExecutor(max_workers=args.qa_workers) as pool:
            futs = [
                pool.submit(answer_question, client, args.model, ams, conv_id, qa, args.topk)
                for qa in qas
            ]
            for fut in as_completed(futs):
                conv_rows.append(fut.result())

        conv_f1 = sum(r["f1"] for r in conv_rows) / max(1, len(conv_rows)) * 100.0
        print(
            f"[{conv_id}] QA done ({len(conv_rows)} Qs in {time.time()-t_qa:.1f}s) | F1={conv_f1:.2f}",
            flush=True,
        )
        all_rows.extend(conv_rows)

    by_cat = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r["f1"])
    summary = {
        "model": args.model,
        "framework": "A-Mem (WujiangXu/A-mem)",
        "n_questions": len(all_rows),
        "overall_f1": round(sum(r["f1"] for r in all_rows) / max(1, len(all_rows)) * 100.0, 2),
        "by_category": {
            cat: {
                "n": len(vals),
                "f1": round(sum(vals) / max(1, len(vals)) * 100.0, 2),
            }
            for cat, vals in sorted(by_cat.items())
        },
        "total_notes": total_notes,
        "total_evolutions": total_evolutions,
        "elapsed_s": round(time.time() - t0, 1),
    }

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== A-MEM LOCOMO 973-Q SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
