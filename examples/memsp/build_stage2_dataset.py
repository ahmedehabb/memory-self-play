"""M6.1 legacy dataset builder — (cached M_k, new sessions, stored probes).

The current stage-4 self-play trainer ignores stored ``extra_info.questions``:
all training questions come from the live proposer. This builder retains the
field only for old stage-2 artifacts and offline diagnostics.

Episode = start from the cached memory M_k (prefix cache, M6.2), ingest sessions
k..k+j-1 (j in {1,2}) with ADD/UPDATE/DELETE ops, then answer:
  - NEW questions        anchored in the just-ingested sessions (write-fresh signal)
  - RETENTION questions  anchored in sessions < k (must survive in M_k + ops;
                         judge-pass vs probe distance (k - source) is the M6
                         acceptance curve)

The writer prompt contains M_k and the new sessions ONLY — never questions
(temporal firewall), and probe outcomes flow only to the loss (M6.3 firewall ext).

Output rows are RLHFDataset-compatible; extra_info carries everything the stage-2
trainer needs to seed the memory server and assemble solver branches.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from quarl.memsp.memory_budget import (  # noqa: E402
    RECIPE_BUDGET_BASE, RECIPE_BUDGET_RATIO, default_actor_tokenizer_path, load_actor_tokenizer,
    memory_budget_tokens, token_counter,
)
from quarl.memsp.stage2_prompts import (  # noqa: E402
    WRITER_OPS_SYSTEM, WRITER_STATIC_RULES, writer_task_prompt,
    charged_text,
    render_memory, render_sessions, retrieve_entries_multiquery, session_turn_queries,
    validate_memory_state, writer_ops_messages, writer_output_contract_text,
    writer_update_guidance_text,
)

WID_RE = re.compile(r"_w1_(\d+)$")


def valid_learning_target(row):
    """Keep only proposer-authored, canonical, answer-bearing probes.

    Legacy pools included Gate-B judge rewrites as accepted examples. Those are
    not proposer outputs and several rewrites became metadata questions rather
    than durable-memory questions. They must never define writer reward.
    """
    if row.get("accepted") is not True:
        return False
    if row.get("relabeled") or row.get("gates", {}).get("B_supersession") != "unique":
        return False
    question, answer = str(row.get("q", "")).strip(), str(row.get("a", "")).strip()
    if not question or not answer or len(answer.split()) > 10:
        return False
    if re.search(
        r"\blikely\b|\bconversation take place\b|\bdate of the conversation\b|"
        r"\bdate was (?:this |the )?conversation\b|\bdate mentioned in the conversation\b|"
        r"\bconversation (?:was )?recorded\b|\btime was (?:the )?dialogue\b|"
        r"\b(?:send|sent)\b.*\bmessage\b|\bwhen did\b.*\b(?:mention|discuss|"
        r"share|express|have)\b.*\b(?:conversation|dialogue|words|photo|plans?)\b",
        question, re.I,
    ):
        return False
    return True


def stage4_window_schedule(n_sessions, rng):
    """Return one writer-training window starting at every session.

    Stage 4 replaces every cached prompt/memory online and generates its probes
    with the live proposer, so an obsolete offline question pool must not decide
    which session starts exist in the training distribution.  Keeping one row
    for every ``k`` also makes the last session trainable; the old ``range(n-1)``
    silently omitted it for every conversation.

    2026-09-09: ``j`` is now always exactly 1 -- was ``rng.choice([1, 2])``
    for every non-final session, bundling two real sessions (two different
    calendar dates) into one "new" window on roughly half of all rows. A
    live multi_hop trajectory exploited this: with two real dates sitting
    in the same undifferentiated "current session" block, the model could
    treat the earlier-dated one as if it were a genuine historical
    citation without ever needing to search for it, and the writer's own
    reward became causally ambiguous between the two bundled sessions. The
    live trainer independently forces this too (both in case an
    already-built dataset file still carries old j=2 rows, and so the
    invariant holds even if this schedule regresses) -- see
    `_replace_with_online_prefixes` and `_propose_questions` in
    memsp_ray_trainer.py, and program.md's 2026-09-09 entries. ``rng`` is
    kept as a parameter for call-site compatibility even though it is no
    longer used to draw anything random here.
    """
    if n_sessions < 0:
        raise ValueError("n_sessions must be nonnegative")
    return [(k, 1) for k in range(n_sessions)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sessions-parquet", default=str(REPO / "data/streams/locomo_sessions.parquet"))
    p.add_argument("--pool", default=str(REPO / "data/question_pools/stage2_session_pool.jsonl"))
    p.add_argument("--prefix-cache", default=str(REPO / "data/prefix_cache"))
    p.add_argument("--budget-base", type=int, default=RECIPE_BUDGET_BASE)
    p.add_argument("--budget-ratio", type=float, default=RECIPE_BUDGET_RATIO,
                   help="budget = base + ceil(ratio x tokens of the sessions so far as the writer "
                        "reads them), the trainer's _prefix_budget")
    p.add_argument("--budget-per-session", type=int, default=0,
                   help="only when --budget-ratio is 0 (legacy schedule)")
    p.add_argument("--budget-cap", type=int, default=0, help="0 = uncapped, as in training")
    p.add_argument("--tokenizer", default=default_actor_tokenizer_path(),
                   help="the actor checkpoint whose tokenizer the memory store counts with")
    p.add_argument("--writer-topk", type=int, default=24)
    p.add_argument("--n-new", type=int, default=2, help="minimum new-session questions required for an episode to be included")
    p.add_argument("--n-retention", type=int, default=2, help="minimum retention questions required for an episode to be included")
    p.add_argument("--n-new-pool", type=int, default=6,
                    help="store up to this many new-session candidates per episode (>= --n-new) "
                         "so the trainer can resample a different subset each epoch instead of "
                         "seeing the identical --n-new questions on every visit")
    p.add_argument("--n-retention-pool", type=int, default=6,
                    help="store up to this many retention candidates per episode (>= --n-retention), same reason as --n-new-pool")
    p.add_argument(
        "--stream-ids", default="",
        help="optional comma-separated stream ids; empty builds every stream",
    )
    p.add_argument(
        "--require-stored-probes", action="store_true",
        help=(
            "legacy stage-2 behavior: omit a window unless the offline pool has "
            "--n-new probes. Stage-4 self-play must leave this disabled because "
            "its live proposer ignores stored probes"
        ),
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output", default=str(REPO / "data/streams/stage2_episodes.parquet"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    count_tokens = token_counter(load_actor_tokenizer(args.tokenizer))

    # per-(stream, session) question pool
    pool = {}
    rejected_targets = 0
    pool_path = Path(args.pool)
    if args.require_stored_probes and not pool_path.exists():
        raise FileNotFoundError(
            f"--require-stored-probes needs an existing pool: {pool_path}"
        )
    if pool_path.exists():
        for line in pool_path.open():
            r = json.loads(line)
            if not valid_learning_target(r):
                rejected_targets += 1
                continue
            m = WID_RE.search(r["window_id"])
            if not m:
                continue
            r["session_idx"] = int(m.group(1))
            pool.setdefault((r["stream_id"], r["session_idx"]), []).append(r)

    df = pd.read_parquet(args.sessions_parquet)
    requested_streams = {
        value.strip() for value in args.stream_ids.split(",") if value.strip()
    }
    if requested_streams:
        available_streams = set(map(str, df["stream_id"].unique()))
        missing_streams = requested_streams - available_streams
        if missing_streams:
            raise ValueError(
                f"unknown --stream-ids in {args.sessions_parquet}: {sorted(missing_streams)}"
            )
        df = df[df["stream_id"].isin(requested_streams)]
    rows = []
    for sid, grp in df.groupby("stream_id"):
        cache_file = Path(args.prefix_cache) / f"{sid}.json"
        if args.require_stored_probes and not cache_file.exists():
            print(f"skip {sid}: no prefix cache")
            continue
        # Stage 4 replaces every prefix online.  Requiring an obsolete offline
        # prefix cache here made a clean checkout unable to rebuild its own
        # training data, even though no cached entry reaches the prompt.  Keep
        # the cache mandatory only for the legacy stored-probe mode.
        cache = json.load(open(cache_file)) if cache_file.exists() else {}
        snapshots = {int(k): v for k, v in cache.get("snapshots", {}).items()}
        grp = grp.sort_values("session_idx")
        sessions = {int(r.session_idx): json.loads(r.sessions)[0] for r in grp.itertuples()}
        n = max(sessions) + 1

        for k, j in stage4_window_schedule(n, rng):
            new_idx = [k + d for d in range(j) if (k + d) in sessions]
            if not new_idx:
                continue
            new_qs = [q for i in new_idx for q in pool.get((sid, i), [])]
            if args.require_stored_probes and len(new_qs) < args.n_new:
                continue
            old_idx = [i for i in range(k) if (sid, i) in pool]
            ret_qs = []
            if old_idx and args.n_retention:
                # Store candidates from more distinct old sessions than the
                # required minimum (n_retention) so the trainer has a real
                # pool to resample from each visit, not just the exact
                # n_retention sessions picked once here.
                picks = rng.sample(old_idx, min(len(old_idx), args.n_retention_pool))
                for i in picks:
                    ret_qs.append(rng.choice(pool[(sid, i)]))

            # Stage 4 replaces this placeholder with a current-policy prefix
            # before generation. Do not bake a large stale cache into the
            # dataset prompt merely to have the dataloader tokenize and discard
            # it; legacy stored-probe rows retain their historical cache.
            mk = (
                snapshots.get(k - 1, []) if k > 0 else []
            ) if args.require_stored_probes else []
            # Validate cached identity before it reaches either the writer
            # prompt or the allocator metadata.  The old max-only scan could
            # silently accept duplicate IDs and malformed spellings.
            _, next_id_start = validate_memory_state(mk)
            # 2026-10-16 (memory store audit): the trainer's budget for this write
            # (memory_budget_tokens over the sessions so far, the written ones included)
            # and the bank status counted with the actor tokenizer, so the rows a
            # standalone tool replays (diagnose_writer_outputs) state the numbers the
            # store enforces. Was base + 100 x (k + j) capped at 4096 and word counts.
            ordered_sessions = [sessions[i] for i in sorted(sessions)]
            memory_target_tokens = memory_budget_tokens(
                ordered_sessions, k + j, ratio=args.budget_ratio, base=args.budget_base,
                count_tokens=count_tokens, per_session=args.budget_per_session,
                cap=args.budget_cap,
            )
            budget_words = memory_target_tokens
            new_sessions = [sessions[i] for i in new_idx]
            working = retrieve_entries_multiquery(
                mk, session_turn_queries(new_sessions), args.writer_topk
            )
            bank_tokens_est = sum(count_tokens(charged_text(e)) for e in mk)
            system_prompt = WRITER_OPS_SYSTEM + "\n\n" + WRITER_STATIC_RULES.format(
                budget=memory_target_tokens,
                output_contract=writer_output_contract_text(),
                update_guidance=writer_update_guidance_text(),
            )
            prompt_user = writer_task_prompt(
                budget=memory_target_tokens,
                bank_tokens=bank_tokens_est,
                bank_entries=len(mk),
                shown_entries=len(working),
                memory=render_memory(working),
                sessions=render_sessions(new_sessions),
            )

            def pack(q, kind):
                source_session = sessions[q["session_idx"]]
                answer = q["a"]
                return {"q": q["q"], "a": answer, "qtype": q.get("qtype", ""),
                        "kind": kind, "src_session": q["session_idx"],
                        "distance": (k + j - 1) - q["session_idx"]}

            # Store up to n_new_pool candidates (not just the n_new minimum)
            # so the trainer can draw a different subset each epoch instead
            # of seeing the identical offline questions on every visit to
            # this row -- see the trainer's offline-question resampling in
            # memsp_ray_trainer.py.
            questions = [pack(q, "new") for q in rng.sample(new_qs, min(len(new_qs), args.n_new_pool))] + \
                        [pack(q, "retention") for q in ret_qs]

            rows.append({
                "data_source": "memsp_stage2",
                "prompt": writer_ops_messages(
                    prompt_user,
                    system_prompt=system_prompt,
                ),
                "ability": "memory-maintenance",
                "reward_model": {"style": "rule", "ground_truth": {"target": ["<computed downstream>"]}},
                "extra_info": {
                    "index": len(rows),
                    "window_id": f"{sid}::k{k}j{j}",   # trainer pool key (unused in stage 2)
                    "stream_id": sid,
                    "k": k, "j": j,
                    "budget_words": budget_words,
                    "memory_target_tokens": memory_target_tokens,
                    "mk_entries": json.dumps(mk, ensure_ascii=False),
                    "next_id_start": next_id_start,
                    "questions": json.dumps(questions, ensure_ascii=False),
                    "need_tools_kwargs": False,
                },
            })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    starts_by_stream = {}
    for row in rows:
        info = row["extra_info"]
        starts_by_stream.setdefault(info["stream_id"], set()).add(int(info["k"]))
    if not args.require_stored_probes:
        for sid, grp in df.groupby("stream_id"):
            expected = set(range(len(grp)))
            missing = sorted(expected - starts_by_stream.get(sid, set()))
            if missing:
                raise RuntimeError(
                    f"stage-4 dataset lost session starts for {sid}: {missing}"
                )
    pd.DataFrame(rows).to_parquet(out, index=False)
    n_ret = sum(1 for r in rows for q in json.loads(r["extra_info"]["questions"]) if q["kind"] == "retention")
    print(f"stage-2 episodes: {len(rows)} ({n_ret} retention probes, "
          f"{rejected_targets} invalid targets excluded) -> {out}")


if __name__ == "__main__":
    main()
