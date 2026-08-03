---
name: memsp-hourly-check
description: Autonomous check of all running MemSP RL experiments on this cluster (name kept as memsp-hourly-check for the slash command / cron job even though the actual cadence is now every 30 min — see the scheduled cron job for the current interval, not this string). Reconciles the ledger against live process state, digs into raw metrics/logs for root causes (not just final F1 numbers), updates program.md and outputs/results.tsv, fills genuinely idle GPUs with the next evidence-grounded arm, and periodically re-examines prior "settled" conclusions rather than taking them for granted. Runs without user input.
---

# MemSP hourly check

Goal of every cycle: maximize streaming final-memory F1 on conv-26/conv-49 — this is the north star every rule below serves, not "did we follow the algorithm for its own sake."

**Fully autonomous, every cycle, no exceptions.** Never wait for user input, never ask a question, never pause for confirmation before acting. Read the live state, decide, act, record the reasoning in `results.tsv`/`program.md`, move on. There is no step in this skill that requires a human answer — if something is ambiguous, make the best-supported call yourself and note the judgment call in the ledger rather than stopping.

**Explore vs. exploit, both legitimate, in service of that one goal.** Section 5's hill-climb algorithm (one change at a time from the current best) is the default *exploit* mode and should be the majority of idle-GPU allocations — it's what makes each result causally attributable. But when evidence points at a structural/mechanism-level issue affecting the whole fleet (a code bug, a train/inference mismatch, a confound sitting under every arm), launching a perpendicular *exploration* arm to test that mechanism directly is equally legitimate — it just isn't a single-hyperparameter hill-climb, and its launcher/ledger entry should say so rather than being forced into "one change from current best" framing it doesn't fit. Judge every arm, hill-climb or exploration, by the same standard: does it move validation F1, or cleanly rule a hypothesis in/out. Don't let either mode crowd out the other over many cycles.

## 0. Launcher convention

All active experiments are Wave 2, launched through `outputs/.launch_wave2_common.sh` (never `train_s4_scratch.sh` directly). Per-arm scripts live at `outputs/.launch_w2_<name>.sh`, each a thin wrapper exporting only its one changed axis then `exec`ing the common script — copy an existing one rather than writing a launcher from scratch. The common script forces `trainer.resume_mode=disable` unconditionally, so every launch is genuinely fresh-init; do not add your own resume logic. Dry-run any new launcher with `WAVE2_DRY_RUN=true bash outputs/.launch_w2_<name>.sh` before spending a GPU on it — it prints the resolved config without starting training. Raw stdout+stderr for a live launch goes to `outputs/launch_logs/w2_<name>.log` (not `.srun_*.log`, an older pre-Wave2 convention still present on disk). To relaunch: archive the old log before redirecting a fresh one to the same path, and confirm via `srun --overlap --jobid=<id> -N1 nvidia-smi` that the GPU is actually idle first.

**Before relaunching any arm under its existing `EXPERIMENT_NAME`, check whether `outputs/train_w2_<name>/ckpt/latest_checkpointed_iteration.txt` exists.** If a prior attempt reached a checkpoint, the fresh-init safety check refuses to start (`FATAL: fresh run would reuse existing checkpoints...`, exit code 2, before touching the GPU) — intentional, not a bug. Archive the whole stale `outputs/train_w2_<name>/` directory (`mv` into `outputs/_stale_<date>_<name>_<reason>/`, never delete), then relaunch into a clean directory. A launch that failed this way looks like an idle GPU from a live-process check — check the tail of the launch log for this FATAL line before assuming a fresh crash needs new diagnosis.

**Launching a background process that must survive for hours needs to fully detach from whatever launched it.** An `srun --overlap --jobid=<id>` client connection dying (including a CLI background-task wrapper being torn down) sends SIGTERM to everything under that step. Use `setsid`/`disown` with redirected stdin/stdout/stderr on the remote side, or verify by checking the process is still alive well past the point any local wrapper could plausibly have been recycled — don't assume a launch worked just because it started cleanly.

**A job allocation this ledger tracks as "this cycle's own" can be shared with parallel work outside this cycle's tracking (e.g. a separate Wave being run concurrently), and blind relaunching into it causes real GPU-memory collisions, not a harness bug.** A 2026-08-02 incident chain (six trainers dying repeatedly with `SIGTERM received... Aborted (core dumped)`, distinct from ordinary walltime expiry's `Job step aborted... task 0: Killed`) was initially misdiagnosed as an unexplained harness limit or a polling side-effect -- both theories were tested and refuted. The actual cause: several of the job allocations being relaunched into also had a same-cluster parallel effort (a different Wave, launched outside this cycle) running its own arms on them, and the two sides' combined GPU memory usage caused genuine CUDA OOM crashes on whichever side lost the race. Checking every allocation's *actual full process list* (not just whether the expected `experiment_name` is present) revealed it immediately: `pgrep -af "python3 -m quarl.main_rl"` can show a live process with a *different* experiment name than the one this cycle launched. **Before relaunching on any node whose expected arm isn't running, check for any OTHER live `main_rl` process there too, and check the OOM error text for suspiciously large already-resident memory from other PIDs** -- don't assume the node is simply idle, and don't relaunch into a node another effort is actively using.

**If repeated relaunch attempts on the same node keep dying, check whether that node has been fully claimed by the other effort before retrying again.** In the 2026-08-02 incident, checking again after a few relaunch cycles showed the parallel Wave's footprint had grown, not shrunk -- nodes that were briefly *sharing* with this cycle's arm became *exclusively* the other Wave's, with this cycle's own arm simply gone (not crashing anymore, just displaced). Once a node shows only the other effort's process and none of this cycle's own, stop retrying there for that cycle -- reflexively relaunching into a node the other Wave has fully taken wastes compute on both sides. Re-check on the next cycle rather than fighting for it immediately.

Services (memory server + 4 judge replicas) run on one shared node, launched via their own `.launch_w2_memory_<node>.sh` / `.launch_w2_judges_<node>.sh`. Restarting the memory server wipes its in-process per-episode scratch state but not the durable cross-step prefix cache (which lives in each trainer and is reseeded every step) — a restart between steps is safe, but a live arm whose request lands during the restart window will get a connection failure with no retry, crashing that trainer. When a fix requires a restart while arms are running, prefer killing and relaunching every affected arm together rather than protecting a subset through the window. After any restart, health-check `GET /openapi.json` and `GET /status` before trusting it.

**Whether a fix needs a memory-server restart, a trainer relaunch, or both depends on where the change lives**: `quarl/tool/memory_server.py` changes need only a server restart (trainers pick it up on their next request); `quarl/tool/memory_tool.py` or `quarl/memsp/question_factory.py` changes are loaded into each trainer's own process at launch, so already-running arms must be killed and relaunched to pick them up.

**A fix or lock that's correct at N concurrently-running arms can become a throughput bottleneck at N+k, without any new bug.** If several arms time out talking to a shared service around the same moment with a healthy-looking service log, check the service process's own CPU/connection-queue state before assuming a code bug. Re-examine any lock/serialization point whenever the number of simultaneously-running arms grows meaningfully past what it was last tested at.

## 1. Inventory — live process, not stale files

For every node currently in `squeue -u $USER -t RUNNING`, check the **live process**, not `curves.csv` mtime or directory timestamps:

```bash
for j in <jobid>:<node> ...; do
  jid=${j%%:*}; node=${j##*:}
  srun --overlap --jobid=$jid -N1 bash -c 'pgrep -af "python3 -m quarl.main_rl" | head -1' 2>/dev/null | grep -o "experiment_name=[^ ]*"
done
```

A node with no matching process is genuinely idle, even if its last-launched run's directory shows recent-looking files — a stale `curves.csv` from a *finished* run and a truly *idle* GPU look identical from file timestamps alone. Always check the process, not the directory.

Cross-check `squeue ... -o "%.10i %.8N %.11L"` for remaining wall-time on every job, including the shared-services node. If a services node has under ~2h left, stand replacement memory-server + judge instances on a long-runway node *before* the old one dies, not after.

**When a services node is dying or has just been migrated, check every single running training process's actual `memsp.memory_server_url` / `JUDGE_BASE_URL`, not just the ones you remember launching against it:**
```bash
for j in <jobid>:<node> ...; do
  jid=${j%%:*}
  srun --overlap --jobid=$jid -N1 bash -c 'pgrep -af "python3 -m quarl.main_rl"' 2>/dev/null \
    | grep -oE "memsp.memory_server_url=[^ ]*|JUDGE_BASE_URL=[^ ]*"
done
```
Do this as a batch every time a services node is close to expiry or was just migrated — never rely on memory of which runs were launched against which host.

**When relaunching an arm on a *different* node than it originally ran on (its old allocation expired, was reassigned, etc.), check the new node's GPU type before reusing the same launcher unmodified.** H100 nodes (`b1_4_h100` partition) have less usable memory per GPU than H200 nodes (`b1_4_h200`) once other processes are resident, and a launcher tuned for one (`gpu_memory_utilization`/`ROLLOUT_GPU_MEM_UTIL` around 0.5) can OOM cleanly on the other — set `ROLLOUT_GPU_MEM_UTIL=0.30` for H100 targets as an infrastructure-only accommodation, not a new scientific axis. This has bitten this project more than once; don't assume "same config, different node" is always safe.

**Also confirm GPU memory usage on every "running" node, not just process existence** — heavy memory footprint on all GPUs of a node (tens of GB each) confirms a real, active trainer; momentary 0% compute utilization alone is normal (RL steps have CPU-bound phases) and is not evidence of idleness.

## 2. For every run that finished or died since the last cycle — diagnose before recording

Do not just write down the final F1. Pull the mechanism. A good final number can still hide a role barely passing its gates or a metric that recovered by luck.

**2a. Which metric is actually suffering — find it before theorizing.** Look at every tracked curve side by side (`val/conversation_macro_f1`, `memsp/writer_contract_valid_rate`, `memsp/mem_budget_frac`, per-role `grad_norm`, KL, entropy, reward components), not just F1. Trace backward from the suffering metric to its immediate upstream cause before writing any conclusion.

- `curves.csv` (inside each run's `outputs/train_w2_<name>/`): full val curve plus per-step health metrics — check it before assuming a metric wasn't logged.
- Raw log, `outputs/launch_logs/w2_<name>.log`: grep per-role `grad_norm` per step and correlate with `contract_valid_rate`/`mem_budget_frac`. `contract_valid` staying high is **not** evidence of health on its own — check whether `mem_budget_frac` recovers after a dip or drops permanently.
- `prefix_refresh_trajectories/step_*.jsonl`: trace one stream's final entry/token count across every refresh event — a single bad refresh locking in a sparse rebuild is a distinct failure mode from a gradual reward-driven decline.
- `val/step_*.jsonl` + `val/step_*_memory.json`: for any surprising result, sample wrong answers and check whether the gold content exists anywhere in the final memory bank (retrieval/ranking failure) vs is genuinely absent (writer coverage failure) vs is a dataset/annotation issue.

**2b. Read the actual generated content, not just aggregate scores.** Sample concrete examples end to end: streaming questions, memory bank state, produced answers. Classify each sampled failure into a concrete bucket (retrieval miss, writer coverage gap, malformed output, judge misgrading, dataset artifact, correct-but-scored-wrong) — name the failure mode with an example, don't stop at "F1 is low."

**2c. Check what's passing validation gates, not just the final aggregate.** A gate with a low or degrading pass rate is itself a root cause worth surfacing, even if not yet visible in the final F1.

**2d. Check each trained role individually — not just the blended outcome.** Which role(s) are actually being updated, individual grad_norm/KL/entropy/reward trends, whether a frozen-role control would isolate the effect better.

**2e. Consider the full space of root causes:**
- **Algorithm/objective**: is the reward shaping, advantage estimator, or rollout allocation producing the intended gradient signal for the suffering metric?
- **Hyperparameters**: is a currently-set value plausibly implicated, and has it already been tested (check program.md's settled-experiments history before re-blaming it)?
- **Rollouts**: pull a raw sample for the affected role/step — degenerate completions (repetition, truncation, off-distribution)?
- **Code bugs**: if behavior doesn't fit any known mechanism, treat "there's a bug" as a live hypothesis — grep the relevant code path before concluding it's purely training dynamics. Check recent diffs if the run started after a code change.
- **A whole-trainer crash from a single malformed model/tool-call output** is a recurring bug *class*, not a one-off: an unguarded `json.loads`/schema validation on external (model- or judge-generated) text, or a tool client treating one failed request as fatal to the whole trainer. Check whether a new crash fits this shape before writing it up as infra flakiness, and check whether the failure is attributable to a *different* role than the one that crashed. The fix is always the same shape: reject/score that one item with explicit, model-visible feedback, never a silent fallback, never let it kill the whole run. Add a regression test exercising the real code path before relaunching.
- If a genuinely new pattern shows up, say plainly that it's unexplained rather than force-fitting an existing theory.

## 3. Update `outputs/results.tsv`

One row per run. `final_metrics` gets the full step-by-step val curve plus best/final. `notes` gets the mechanism, not just the outcome — cite the specific grad_norm/budget_frac/refresh numbers that support the stated conclusion. Append new arms as new rows via the same launcher-diffing pattern (copy a prior `.launch_*.sh`, edit the differing env vars, rewrite the header comment to state the real hypothesis).

## 4. Update `program.md` — and re-examine prior conclusions, don't just append

Add the new finding under the relevant section (a new `###` section for a genuinely new mechanism). Before writing, re-read the existing conclusions this new evidence touches:

- If new data confirms a standing conclusion, say so briefly and move on.
- If new data is in tension with something already written as settled, do not silently patch over it. Stop, state the contradiction explicitly, and reconsider from first principles — an explicit retraction, not a quiet caveat.
- Periodically ask whether a foundational assumption (a metric, a mechanism, a config default) was set early and never re-verified. "We already tried this" is only solid if tested more than once or the mechanism was actually verified, not merely inferred from one correlation.
- Do not repeat experiments already conclusively answered unless new evidence specifically reopens the question (check program.md's "not worth repeating" list).

## 5. Fill genuinely idle GPUs — hill-climb, don't restart from scratch

**The literal algorithm, every time**: identify the current best-performing setting (by F1, per `outputs/results.tsv`), change exactly one thing on top of it, launch fresh from that combination. If the new arm does better, it becomes the new best and the next arm forks from *it*. If it does worse, revert to the prior best and try a *different* single change — the failed change must not carry into whatever's tried next.

**"One change" is relative to the immediate current-best parent, not the original reference.** The current best is typically already a multi-step stack; forking from it with one more lever is correct hill-climbing even though it differs from the *original* reference in several places. What's never allowed is one new arm introducing two *new, untested* changes relative to its immediate parent in the same launch. A single config parameter with several interdependent values counts as one axis.

**When idle capacity allows more than one new arm at once, fork several single-axis tests from the same current-best parent in parallel** — each still differs from the shared parent by exactly one new thing, and the arms don't affect each other. Verify by grepping each candidate launcher's actual export/override lines side by side — don't rely on memory of what was intended.

**Before forking, diff the candidate base recipe's entire config against the current best's, not just the one axis motivating the new test** — a recipe can share the specific lever being tested while a different, unrelated setting in it is stale and no longer the actual best choice.

Pick the next arm by reasoning about what's actually unresolved, not by mechanically running down a queue. Every new arm should be a direct consequence of section 2's diagnosis — read `results.tsv` and program.md's history before choosing, and connect the new arm to the specific finding motivating it in the launcher header and ledger row.

- Prefer decomposing an untested interaction over another isolated seed replicate once seed variance is well-characterized.
- Prefer testing a hypothesized mechanism directly over guessing at a fix for a mechanism that hasn't been confirmed.
- If diagnosis surfaced a specific root cause, the next arm should target that directly (a targeted fix, an isolating ablation, or a ruling-in/out control), not a generic next-item-in-the-queue. If a code bug is suspected, fix it and add a regression test before relaunching against it.
- Treat the ledger as a cumulative experience curve: each new arm's hypothesis should state what it keeps from the best-performing arms so far and what single thing it changes. Cite the prior arm(s) that inform the new one.
- **Before proposing "we've never tried X," search the entire history, not just the current wave** — check for an old, possibly crash-truncated or differently-architected attempt at the same lever before assuming it's genuinely novel. Cite prior attempts in the new launcher's header and ledger row, including cautions that complicate a simple "this should win" story.
- **A passing dry-run only proves the axes it happens to print — it says nothing about any axis absent from the echo list.** After launching any new axis, confirm the one specific resolved value under test in the live process's own launch log (`grep <the-actual-hydra-key>= outputs/launch_logs/w2_<name>.log`), not just that dry-run exited cleanly.
- Before spending GPU time on any new Hydra config key, dry-run verify it resolves:
  ```python
  from hydra import compose, initialize_config_dir
  with initialize_config_dir(config_dir="<config_dir>", version_base=None):
      cfg = compose(config_name="<name>", overrides=["path.to.key=value"])
  ```
  New keys must be added to the actual YAML schema (`verl/trainer/config/actor/actor.yaml` for actor-level fields, `quarl/config/rl_config.yaml` for memsp-level fields) — a bare Python dataclass field is not enough.
- Run the full test suite (`pytest tests/ -q`) after any code change, before launching against it.
- Write a launcher script with a header comment stating the actual hypothesis and what result would confirm/refute it, matching every existing launcher.
- **Before launching any arm that changes a lever which grows injected or generated content mid-trajectory** (thinking mode, larger retrieval breadth, more verbose memory entries, more search turns), **check whether response-length budgets need headroom too.** The multi-turn rollout enforces one pooled budget (prompt + response), not independent caps — tool-injected content competes against the same budget as the model's own generation. `max_prompt_length` only bounds the initial turn, not injected content.
- **Check per-role contract-valid rate at a new arm's step0 against its siblings, before trusting the launch.** A large step0 gap between arms sharing the same base checkpoint (no training-driven difference possible yet) means the config is broken, not that the lever under test is bad.

## 6. Never

- Touch the three locked test conversations for any screening run.
- Deallocate or cancel an active Slurm allocation without clear justification (reusing a finished/idle process's still-valid allocation is fine; cancelling the allocation itself is not).
- Wait for user input, ask a question, or pause for confirmation. Make the call, record the reasoning, act.
- **Launch, resume, or continue anything on Qwen2.5, for any reason, no exceptions.** Model is always Qwen3-8B, fresh init — including resuming from a Qwen2.5 checkpoint for an otherwise-legitimate scoped test.
- **Do not hardcode "the current best config" in this skill file** — it changes as arms complete and this is not the place to track it. The authoritative current-best lookup is always `outputs/results.tsv` (genuine, non-superseded rows) cross-referenced with `program.md`'s most recent section — read those fresh every cycle, never trust a memory of "what won last time."

## 7. Continue the loop

At the end of every cycle, this skill fires again automatically per the scheduled cron job. If nothing changed since the last cycle (no run finished, no idle node, no new log signal), it's fine for a cycle to be a short, low-content check — say so briefly rather than padding it out.
