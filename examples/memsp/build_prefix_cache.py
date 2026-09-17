"""M6.2: prefix cache — roll a served policy over stream prefixes.

For each stream, feed sessions one at a time through the ops-writer and snapshot
the memory store after every session. Snapshots M_t seed stage-2 training episodes
(start states), bounding off-policyness to one refresh cycle (plan M6.2).

Usage:
  python examples/memsp/build_prefix_cache.py --base-url http://hkn0905:5003/v1 \
      --model trained --budget-words 1024 --out data/prefix_cache
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openai import OpenAI

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from quarl.memsp.stage2_prompts import (  # noqa: E402
    WRITER_OPS_SYSTEM, WRITER_STATIC_RULES, WRITER_TASK_TEMPLATE,
    apply_ops_locally, attach_provenance, parse_ops,
    charged_text, render_memory, render_sessions, retrieve_entries_multiquery,
    session_turn_queries, writer_ops_messages, writer_output_contract_text,
    writer_update_guidance_text,
)


def session_budget(k, base, per_session, cap, intake_tokens=0, ratio=0.0):
    """Budget after ingesting k sessions: constant per-session compression
    pressure, or a fraction of the exact tokenized intake seen so far."""
    scheduled = base + per_session * k
    if ratio > 0:
        scheduled = max(base, round(intake_tokens * ratio))
    return min(cap, scheduled) if cap > 0 else scheduled


def roll_stream(client, model, stream_id, sessions, budget_cfg, max_tokens, tokenizer,
                budget_ratio=0.0, capacity_ratio=1.0, writer_topk=24):
    entries, next_id = [], 0
    snapshots = {}
    session_stats = {}
    intake_tokens = 0
    stats_total = {"applied": 0, "skipped_unknown_id": 0, "skipped_budget": 0}
    for t, sess in enumerate(sessions):
        new_tokens = len(tokenizer.encode(render_sessions([sess]), add_special_tokens=False))
        intake_tokens += new_tokens
        budget_words = session_budget(
            t + 1, *budget_cfg, intake_tokens=intake_tokens, ratio=budget_ratio
        )
        capacity_tokens = max(
            budget_words, round(intake_tokens * capacity_ratio)
        ) if capacity_ratio > 0 else budget_words
        rendered_session = render_sessions([sess])
        working = retrieve_entries_multiquery(
            entries, session_turn_queries([sess]), writer_topk
        )
        bank_tokens = sum(
            len(tokenizer.encode(charged_text(e), add_special_tokens=False)) for e in entries
        )
        system_prompt = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
            budget=budget_words,
            output_contract=writer_output_contract_text(),
            update_guidance=writer_update_guidance_text(),
        )
        prompt = WRITER_TASK_TEMPLATE.format(
            budget=budget_words, bank_tokens=bank_tokens, bank_entries=len(entries),
            shown_entries=len(working), memory=render_memory(working), sessions=rendered_session,
        )
        try:
            r = client.chat.completions.create(
                model=model,
                messages=writer_ops_messages(
                    prompt, native_thinking=True, system_prompt=system_prompt,
                ),
                temperature=0.0, max_tokens=max_tokens,
            )
            raw_response = r.choices[0].message.content
            ops = [attach_provenance(op, [sess]) for op in parse_ops(raw_response)]
        except Exception as e:
            print(f"[{stream_id}] session {t}: writer call failed ({e}); carrying memory forward")
            ops = []
            raw_response = ""
        entries, next_id, stats = apply_ops_locally(
            entries, ops, capacity_tokens, next_id,
            count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
        )
        for k in stats_total:
            stats_total[k] += stats[k]
        snapshots[t] = [dict(e) for e in entries]
        entry_tokens = [
            len(tokenizer.encode(charged_text(e), add_special_tokens=False)) for e in entries
        ]
        session_stats[t] = {
            "intake_tokens": intake_tokens,
            "new_session_tokens": new_tokens,
            "budget_tokens": budget_words,
            "capacity_tokens": capacity_tokens,
            "memory_tokens": sum(entry_tokens),
            "n_entries": len(entries),
            "working_entries": len(working),
            "max_entry_tokens": max(entry_tokens, default=0),
            "n_ops": len(ops),
            "op_types": dict(__import__("collections").Counter(op["op"] for op in ops)),
            "op_stats": stats,
            "raw_response": raw_response,
        }
    return snapshots, stats_total, session_stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--sessions-parquet", default=str(REPO / "data/streams/locomo_sessions.parquet"))
    p.add_argument("--budget-base", type=int, default=128)
    p.add_argument("--budget-per-session", type=int, default=100)
    p.add_argument("--budget-cap", type=int, default=4096)
    p.add_argument("--budget-ratio", type=float, default=0.0,
                   help="If >0, budget is this fraction of exact cumulative input tokens.")
    p.add_argument("--writer-topk", type=int, default=24,
                   help="Maximum existing entries exposed to each writer decision.")
    p.add_argument("--capacity-ratio", type=float, default=1.0,
                   help="Mechanical capacity as cumulative-intake fraction; target may be exceeded.")
    p.add_argument("--stream-ids", default="",
                   help="Optional comma-separated stream ids to evaluate.")
    p.add_argument("--max-tokens", type=int, default=900)
    p.add_argument("--workers", type=int, default=10, help="streams rolled in parallel")
    p.add_argument("--out", default=str(REPO / "data/prefix_cache"))
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=180, max_retries=2)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, trust_remote_code=True)
    df = pd.read_parquet(args.sessions_parquet)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    streams = []
    keep = {s.strip() for s in args.stream_ids.split(",") if s.strip()}
    for sid, grp in df.groupby("stream_id"):
        if keep and sid not in keep:
            continue
        grp = grp.sort_values("session_idx")
        sessions = [json.loads(row.sessions)[0] for row in grp.itertuples()]
        streams.append((sid, sessions))

    budget_cfg = (args.budget_base, args.budget_per_session, args.budget_cap)

    def work(item):
        sid, sessions = item
        snaps, stats, session_stats = roll_stream(
            client, args.model, sid, sessions, budget_cfg, args.max_tokens, tokenizer,
            budget_ratio=args.budget_ratio, capacity_ratio=args.capacity_ratio,
            writer_topk=args.writer_topk,
        )
        with open(out / f"{sid}.json", "w") as f:
            json.dump({"stream_id": sid,
                       "budget_schedule": {"base": args.budget_base,
                                           "per_session": args.budget_per_session,
                                           "cap": args.budget_cap,
                                           "intake_ratio": args.budget_ratio,
                                           "capacity_ratio": args.capacity_ratio,
                                           "writer_topk": args.writer_topk},
                       "n_sessions": len(sessions), "snapshots": snaps,
                       "session_stats": session_stats}, f, ensure_ascii=False)
        final = snaps[len(sessions) - 1]
        print(f"{sid}: {len(sessions)} sessions -> final memory {len(final)} entries, "
              f"{sum(len(tokenizer.encode(charged_text(e), add_special_tokens=False)) for e in final)} tokens "
              f"| ops {stats}", flush=True)
        return sid

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, streams))
    print(f"prefix cache -> {out}")


if __name__ == "__main__":
    main()
