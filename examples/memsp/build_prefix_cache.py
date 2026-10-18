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
from quarl.memsp.memory_budget import (  # noqa: E402
    RECIPE_BUDGET_BASE, RECIPE_BUDGET_RATIO, default_actor_tokenizer_path, load_actor_tokenizer,
    memory_budget_tokens, token_counter,
)
from quarl.memsp.stage2_prompts import (  # noqa: E402
    WRITER_OPS_SYSTEM, WRITER_STATIC_RULES, writer_task_prompt,
    apply_ops_locally, attach_provenance, drop_invalid_provenance_ops, drop_invalid_target_ops,
    parse_ops, charged_text, render_memory, render_sessions, retrieve_entries_multiquery,
    session_turn_queries, writer_ops_messages, writer_output_contract_text,
    writer_update_guidance_text,
)
from quarl.memsp.writer_env import strip_leading_think  # noqa: E402


def roll_stream(client, model, stream_id, sessions, budget_cfg, max_tokens, tokenizer,
                budget_ratio=RECIPE_BUDGET_RATIO, writer_topk=24):
    """2026-10-16 (memory store audit): every write is held to the trainer's budget
    (memory_budget_tokens: base + ceil(ratio x the sessions so far as the writer reads them),
    counted with the actor tokenizer) -- one number, shown and enforced. This tool used
    max(base, ratio x intake) and enforced a separate, larger "capacity" (default: the whole
    intake); invalid citations voided a whole session and edits could target unshown ids."""
    base, per_session, cap = budget_cfg
    count = token_counter(tokenizer)
    entries, next_id = [], 0
    snapshots = {}
    session_stats = {}
    stats_total = {"applied": 0, "skipped_unknown_id": 0, "skipped_budget": 0}
    for t, sess in enumerate(sessions):
        new_tokens = count(render_sessions([sess]))
        intake_tokens = count(render_sessions(sessions[: t + 1]))
        budget_words = memory_budget_tokens(
            sessions, t + 1, ratio=budget_ratio, base=base, count_tokens=count,
            per_session=per_session, cap=cap,
        )
        rendered_session = render_sessions([sess])
        working = retrieve_entries_multiquery(
            entries, session_turn_queries([sess]), writer_topk
        )
        bank_tokens = sum(count(charged_text(e)) for e in entries)
        system_prompt = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
            budget=budget_words,
            output_contract=writer_output_contract_text(),
            update_guidance=writer_update_guidance_text(),
        )
        prompt = writer_task_prompt(
            budget=budget_words, bank_tokens=bank_tokens, bank_entries=len(entries),
            shown_entries=len(working), memory=render_memory(working), sessions=rendered_session,
        )
        try:
            r = client.chat.completions.create(
                model=model,
                messages=writer_ops_messages(
                    prompt, system_prompt=system_prompt,
                ),
                temperature=0.0, max_tokens=max_tokens,
            )
            raw_response = r.choices[0].message.content
            # thinking is always on: the JSON follows the reasoning (as the trainer parses it)
            ops, _bad_citations = drop_invalid_provenance_ops(
                parse_ops(strip_leading_think(raw_response or "")), [sess],
            )
            ops = [attach_provenance(op, [sess]) for op in ops]
            ops, _unshown = drop_invalid_target_ops(ops, [e["id"] for e in working])
        except Exception as e:
            print(f"[{stream_id}] session {t}: writer call failed ({e}); carrying memory forward")
            ops = []
            raw_response = ""
        entries, next_id, stats = apply_ops_locally(
            entries, ops, budget_words, next_id, count_tokens=count,
        )
        for k in stats_total:
            stats_total[k] += stats[k]
        snapshots[t] = [dict(e) for e in entries]
        entry_tokens = [count(charged_text(e)) for e in entries]
        session_stats[t] = {
            "intake_tokens": intake_tokens,
            "new_session_tokens": new_tokens,
            "budget_tokens": budget_words,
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
    p.add_argument("--tokenizer", default=default_actor_tokenizer_path(),
                   help="the actor checkpoint whose tokenizer the memory store counts with")
    p.add_argument("--sessions-parquet", default=str(REPO / "data/streams/locomo_sessions.parquet"))
    p.add_argument("--budget-base", type=int, default=RECIPE_BUDGET_BASE)
    p.add_argument("--budget-per-session", type=int, default=0,
                   help="only when --budget-ratio is 0 (legacy schedule)")
    p.add_argument("--budget-cap", type=int, default=0, help="0 = uncapped, as in training")
    p.add_argument("--budget-ratio", type=float, default=RECIPE_BUDGET_RATIO,
                   help="budget = base + ceil(ratio x tokens of the sessions so far as the writer "
                        "reads them), the trainer's _prefix_budget")
    p.add_argument("--writer-topk", type=int, default=24,
                   help="Maximum existing entries exposed to each writer decision.")
    p.add_argument("--stream-ids", default="",
                   help="Optional comma-separated stream ids to evaluate.")
    p.add_argument("--max-tokens", type=int, default=900)
    p.add_argument("--workers", type=int, default=10, help="streams rolled in parallel")
    p.add_argument("--out", default=str(REPO / "data/prefix_cache"))
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=180, max_retries=2)
    tokenizer = load_actor_tokenizer(args.tokenizer)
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
            budget_ratio=args.budget_ratio, writer_topk=args.writer_topk,
        )
        with open(out / f"{sid}.json", "w") as f:
            json.dump({"stream_id": sid,
                       "budget_schedule": {"base": args.budget_base,
                                           "per_session": args.budget_per_session,
                                           "cap": args.budget_cap,
                                           "intake_ratio": args.budget_ratio,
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
