# LoCoMo data provenance and split policy

Written 2026-09-20. Reproduce every number below with:

```bash
python scripts/audit_locomo_history.py --archive /tmp/locomo-initial-50.zip \
    --benchmark data/raw/locomo10.json --output outputs/data_audits/locomo_history_audit.json
python examples/memsp/build_historical_locomo_raw.py --archive /tmp/locomo-initial-50.zip
```

The archive is the authors' historical initial release, still linked from
https://github.com/snap-research/locomo (35 conversation files, dialogue only,
no QA, CC BY-NC 4.0; `/tmp/locomo-initial-50.zip` is a local download).

## 1. Replay status

Off-policy question replay was retired with the multi-session trainer.  The
former in-run proposer reservoir, cross-run writer bank, their loader and their
selection code have been deleted.  Historical supervision is now generated
on-policy as a terminal exam over each continuous causal episode.

Official LoCoMo QA and any other labeled/human-authored QA still must never
enter training. It is used only for validation/test of held-out streams
(`_streaming_validation_questions` is restricted to validation stream ids, and
training parquet rows carry no usable `questions`).

The retired replay analysis remains historically useful: among 8,992 otherwise
gate-valid unique candidates in 212 archived proposer logs, only 3,531 had any
successful post-write solver branch, and just 292 of those were multi-hop. This
selection pressure was one reason not to preserve replay as the delayed-learning
mechanism: it preferentially retained already-solvable questions. It is not an
active training contract.

## 2. Historical conversations: quality audit

Comparison is relative to the 10 released benchmark conversations (same
statistics, same script).

| Metric | 25 historical | 10 benchmark |
|---|---|---|
| Sessions / turns | 445 / 9,211 | 272 / 5,882 |
| Sessions per conversation (mean) | 17.8 (range 7-30) | 27.2 |
| Words per turn | 22.8 | 22.8 |
| Median gap between sessions (days) | 8.4 | 6.7 |
| Non-monotonic session dates | 0 | 0 |
| Named-entity carry-over across sessions | 0.222 | 0.223 |
| Distinct trigram ratio | 0.880 | 0.841 |
| Duplicate turn openings | 3.3% | 4.0% |
| Exact-turn overlap (>=8 words) with benchmark | 0 | n/a |
| Structural defects | 9 (see below) | 0 |

Structural defects: conv-22 has one turn missing `dia_id` (shifting the next 6
ids), conv-34 one id gap, conv-38 one whitespace-only turn. All are repaired by
the converter (drop text-less turns, renumber). The converter removed 1 turn.

**Is the benchmark subset "better dialogue"?** The paper's phrase is about
retaining the longest conversations with high-quality *annotations* (QA). The
archive copies of the 10 benchmark conversations match the released text on
5,805 of 5,882 turns (98.7%); the 77 edits are small (e.g. dropping "in South
America", "Aug 15th" -> "the 15th"). So the release did not rewrite dialogue,
and the unreleased conversations have the same dialogue quality apart from that
light cleanup. What they lack is QA and event annotations, which label-free
self-play does not use.

Caveats (not resolved by this audit):

* Checks are structural/statistical. Cross-session factual contradictions and
  event-graph plausibility are not verified; the archive has no event graph.
  A judge-model spot check would be the next step if this matters.
* Five conversations have only 7-13 sessions (ids 9-13), so long-distance
  retention/multi-hop signal is weaker there; conv-24 has almost no entity
  carry-over (0.04).
* Historical conversations are shorter on average, so distance buckets will skew
  short compared with validation.
* License is CC BY-NC 4.0 (non-commercial).

## 3. Split policy (decided 2026-09-20, enforced)

| Role | Streams | Notes |
|---|---|---|
| Validation | conv-26, conv-49 | unchanged since the first baselines; identical for every arm |
| Train (official) | conv-30, conv-43 | the two-conversation split of 2026-08-30 |
| Train (unlabeled) | `locomo_hist-*` (25 conversations, 445 sessions) | no QA, disjoint from the benchmark |
| Locked test | conv-41, 42, 44, 47, 48, 50 | never trained on by any arm following this contract |

This is the "2 train / 2 val / 6 test" split from the original 10, plus every
unused unlabeled conversation for training. Earlier arms trained on
conv-41/44/50 (the 5-conversation file), so their results are not comparable on
those streams; the test streams themselves have never been evaluated.

The split lives in `quarl/memsp/split_contract.py` and is checked by
`examples/memsp/check_split_contract.py`, called from `train_s4_scratch.sh`
before any worker starts, so it applies to every arm regardless of launcher or
`TRAIN_FILE`/`VAL_FILE` override. Strict mode requires: validation exactly
conv-26/49; no locked test stream in training; training streams only conv-30,
conv-43 or `locomo_hist-*`. Smoke gates and overfit ladders opt out with
`SPLIT_CONTRACT=diagnostic` (they train on single conversations by design and
must never be reported as arms).

Secondary corpora (Multi-Session Chat, GapChat, Conversation Chronicles) need
conversion to the session/date schema and are persona-only, noisy, or synthetic
and short-horizon. Do not mix them before this result is in. LongMemEval stays
evaluation-only.

## 4. Building the training file

`build_historical_locomo_raw.py` writes `hist-<n>` samples with no `qa` key and
raises if any archive conversation carries labels. It drops turns that have no
text and no image caption (one whitespace-only turn, conv-38 D14:34, between two
real turns; it carries no information and would render as a blank speaker line
the writer could cite) and renumbers `dia_id`; the drop is reported in the
converter summary.

`examples/memsp/build_hist25_training_data.py` builds
`data/streams/locomo_sessions_with_hist25.parquet` (35 streams) and
`data/streams/locomo_train_conv30_43_hist25.parquet` (493 rows, 27 streams, full
session-start window coverage, every row's `questions` empty).
`launch_real_training.sh` now defaults `TRAIN_FILE` and `SESSIONS_PARQUET` to
these; `train_s4_scratch.sh` passes the latter as `memsp.m7.sessions_parquet`.

Cost note: prefix bootstrap writes every session of every training stream, so
27 streams / 493 sessions is roughly 3.5x the writer work of the old 138-row
file. No trainer has been launched on this file yet.
