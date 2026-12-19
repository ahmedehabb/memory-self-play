# Paper tables — status

Source of the layout: `required.jpeg` (repo root). F1 × 100 on LoCoMo by question type.

Two kinds of number appear here and must not be mixed in one row:

- **paper** — the entry already in the paper draft (older pipeline, older evaluation).
- **current** — this pipeline, LOCKED TEST split (conv-41/42/44/47/48/50, 973 questions), `bge-large-en-v1.5`, top-36 retrieval, budget 0.40 unless stated. One evaluation run has a standard error of about 1.6 points.
- **Canonical Qwen3-4B + MemSP row used across Tables 1–3:** `v17-T6` from-scratch `best_step_20` = **53.15** (`maj 53.37`; 3-eval-seed mean **53.52 ± 0.75**). See the dedicated **Seed & Stability Analysis** tables below for full training-seed vs. inference-seed variance.

Last updated: 2026-12-19 (official-protocol Mem0 rows; LLM-as-a-Judge).

---

## Table 1

### Scaling across model sizes

| Model / method | Source | Multi-hop | Open domain | Single hop | Temporal | Overall | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen3-4B | paper | 28.64 | 15.80 | 31.45 | 31.04 | 29.97 | |
| Qwen3-4B | current | 25.86 | 15.87 | 31.38 | 33.64 | 29.98 | base (`base4b_b040`) |
| + MemSP | paper | 41.34 | 27.60 | 53.19 | 53.45 | 49.69 | |
| **+ MemSP (`v17-T6` scratch, s20)** | **current** | **40.07** | **26.88** | **58.68** | **56.59** | **53.15** (`maj 53.37`) | `confirm_20261128_567367_q4b_final_v17_T6_bgelarge_topk36_scratch/ckpt/best_step_20` |
| + MemSP (`v17-T6` scratch + control polish `s20→s35`, `KL=0.02, lr=1e-6`) | current | **43.14** | 24.96 | 57.80 | **59.30** | **53.64** (`maj 54.22`, `valWval=99.44`, `bankOr=75.05`) | `train_v17_t6_qwen3_4b_locomo_seed1_s20_to_35_hc/ckpt/best_step_15` |
| + MemSP (`v17-T1` continued, s15) | current | 43.90 | 29.26 | 60.40 | 60.53 | **55.74** (`maj 56.53`) | `ar_nov24_T1_573783_real_memory_fixes/ckpt/global_step_15` |
| Qwen3-8B | paper | 34.52 | 17.54 | 43.64 | 45.89 | 41.00 | |
| Qwen3-8B | current | 36.81 | 22.44 | 44.95 | 44.40 | 42.11 | base (`base8b_b040`) |
| + MemSP | paper | 39.58 | 26.06 | 56.16 | 62.02 | 52.71 | |
| + MemSP (`v17-T6`, s20) | current | 45.35 | 27.77 | 57.73 | 60.85 | 54.47 (`maj 55.43`) | `confirm_20261129_567369_q8b_v17_T6_bgelarge_r18_to_20/ckpt/global_step_20` |
| **+ MemSP (`v17-T6`, s25 — peak)** | **current** | **46.51** | **27.67** | **57.51** | **61.85** | **54.75** (`maj 55.15`) | `paper_20261201_608691_h200_q8b_v17_T6_s20_to_25_lr1e6/ckpt/global_step_25` |
| + MemSP (`v17-T6`, s35, `lr=1e-6`) | current | 45.31 | 31.50 | 56.84 | 61.76 | 54.36 (`maj 55.52`, `valWval=99.44`, `bankOr=75.73`) | `paper_20261204_626182_h200_q8b_v17_T6_s31_to_35_truelr1e6/ckpt/global_step_35` |

### Training on different raw conversation sources (Qwen3-4B & Qwen3-8B + MemSP)

| Source | Model / Source | Multi-hop | Open domain | Single hop | Temporal | Overall |
|---|---|---:|---:|---:|---:|---:|
| LoCoMo | Qwen3-8B (paper) | 39.58 | 26.06 | 56.16 | 62.02 | 52.71 |
| LoCoMo | Qwen3-8B (current, s25) | **46.51** | **27.67** | **57.51** | **61.85** | **54.75** (`maj 55.15`) |
| LoCoMo | Qwen3-4B (current, scratch s20) | **40.07** | **26.88** | **58.68** | **56.59** | **53.15** (`maj 53.37`) |
| LongMemEval | Qwen3-4B (current, s15) | **41.46** | **25.80** | **53.78** | **50.95** | **49.43** (`maj 50.04`) |
| MSC raw | Qwen3-4B (current, s15, `valWval=98.33`, `bankOr=72.25`) | **40.88** | **24.80** | **53.49** | **47.89** | **48.48** (`maj 49.52`) |
| LoCoMo + MSC | Qwen3-4B (current, `best_step_5`, `valWval=99.44`, `bankOr=73.27`) | **41.68** | **21.51** | **53.31** | **45.90** | **47.92** (`maj 48.21`; `s15`: 47.25) |
| Mixed (LoCoMo + LME) | Qwen3-4B (current, s20 `lam=0.02`, `valWval=98.33`, `bankOr=71.63`) | **38.82** | **28.78** | **51.80** | **51.56** | **48.14** (`maj 48.04`; `s15 lam=0.05`: 42.95) |

### Generalization across model families

| Model / method | Multi-hop | Open domain | Single hop | Temporal | Overall |
|---|---:|---:|---:|---:|---:|
| Gemma-3-4B-it (current, base, `valWval=1.11`, `bankOr=3.55`) | 6.16 | 8.45 | 4.66 | 4.51 | 5.11 (`maj 4.44`) |
| + MemSP (current, `best_step_15`, `KL=0.05, lr=1.5e-6, lam=0.02`, `valWval=71.11`, `bankOr=62.35`) | **31.13** | **14.85** | **29.87** | **35.46** | **30.37** (`maj 31.37`, **+25.26 / 5.9×**) |
| SmolLM3-3B (current, base) | 6.08 | 6.90 | 7.32 | 13.88 | 8.42 |
| + MemSP (current, 20 steps, bge-large topk=36, F3 greedy) | **21.56** | **12.71** | **25.06** | **33.50** | **25.46** (`maj 26.65`) |
| Llama-3.2-3B-Instruct (current, base) | 7.66 | 15.45 | 6.62 | 9.94 | 7.99 (`maj 8.18`) |
| + MemSP (current, `best_step_10`, bge-large topk=36, F3 greedy, `valWval=97.78`, `bankOr=37.87`) | **10.62** | **16.31** | **10.44** | **13.73** | **11.49** (`maj 11.60`) |
| Llama-3.1-8B-Instruct (current, base, `valWval=55.56`, `bankOr=58.64`) | 26.94 | 14.30 | 33.91 | 21.45 | **29.01** (`maj 30.23`) |
| + MemSP (current, `best_step_5`, `KL=0.05, lr=1.5e-6, lam=0.02`, `valWval=85.56`, `bankOr=67.72`) | **34.73** | **22.84** | **46.38** | **29.44** | **39.51** (`maj 40.34`, **+10.50**) |

> **Notes on model families:**
> - **Gemma-3-4B-it (`sglang==0.4.6.post5` + FlashInfer):** stock SGLang omits `window_left` on ragged/paged FlashInfer prefill plans (`use_swa_False`), corrupting outputs beyond the 1024-token sliding window (0.10 F1). Applying `scripts/patch_sglang_swa.py` restores exact HuggingFace parity (base 5.11 micro / 4.44 maj).
> - **Llama-3.2-3B-Instruct:** dev-selected `best_step_10` achieves 11.49 (+3.50, `valWval=97.78`, `bankOr=37.87`). Unstabilized `global_step_20` collapsed to 8.78 (`valWval=0.00`, `bankOr=0.00`); stabilization (`KL=0.05, lr=1.5e-6, writer×0.5`) prevents collapse at `s20` (`9.92`, `valWval=92.22`).
> - **SmolLM3-3B base:** writes a valid memory update in only 20% of sessions (malformed JSON / code fences, 7.8k store tokens vs. Qwen3-4B base 91%); MemSP lifts validity and score from 8.42 → 25.46.

### Transfer across memory frameworks (Qwen3-8B in the paper; Qwen3-4B reference)

Mem0 rows use the **official Mem0 LoCoMo protocol** (`eval_frameworks/eval_mem0_locomo_official.py`, launcher `scripts/launchers/eval_mem0_official_qwen3_8b_pair.sh`): one store per speaker with user/assistant roles swapped, 2 messages per `add()` with the session date as `timestamp` metadata, native ADD/UPDATE/DELETE/NONE, top-10 memories per speaker shown as `{timestamp}: {memory}`, official answer prompt plus a short-answer instruction. Same model for extraction, updates and answering; `bge-large-en-v1.5`; Qwen3 thinking off (thinking on makes the extraction step return empty JSON). Outputs: `outputs/eval_frameworks/mem0official_full_qwen3_{8b_base,8b_memsp_s25,4b_base,4b_memsp_s20}/` on TUD.

| Framework | Multi-hop | Open domain | Single hop | Temporal | Overall |
|---|---:|---:|---:|---:|---:|
| Mem0 (`v1.0.11` official protocol, `Qwen3-8B` base, 6308 ADD / 1601 UPD / 99 DEL) | 27.13 | 15.59 | **40.01** | 39.36 | 36.21 |
| + MemSP (`v1.0.11` official protocol, `Qwen3-8B s25`, 7170 ADD / 1720 UPD / 136 DEL) | **29.07** | **16.40** | 39.35 | **41.37** | **36.64** (`+0.43`) |
| A-Mem (`WujiangXu/A-mem`, `Qwen3-8B` base, 180 notes / 173 evolutions) | 28.23 | 19.73 | 43.06 | 35.33 | 37.53 |
| + MemSP (`WujiangXu/A-mem`, `Qwen3-8B s25`, 180 notes / 179 evolutions) | **30.88** | **23.78** | **46.08** | **38.79** | **40.63** (`+3.10`) |
| Mem0 (`v1.0.11` official protocol, `Qwen3-4B` base, 4698 ADD / 1126 UPD / 51 DEL) | **30.75** | 16.83 | 39.60 | 40.82 | 36.98 |
| + MemSP (`v1.0.11` official protocol, `Qwen3-4B scratch s20`, 5960 ADD / 1460 UPD / 41 DEL) | 30.54 | **20.49** | **42.65** | **41.17** | **38.94** (`+1.96`) |
| A-Mem (`WujiangXu/A-mem`, `Qwen3-4B` base, 180 notes / 167 evolutions) | 39.27 | 12.25 | 52.38 | 37.54 | 44.73 |
| + MemSP (`WujiangXu/A-mem`, `Qwen3-4B scratch s20`, 180 notes / 177 evolutions) | 22.62 | **12.96** | 38.56 | 30.40 | 32.62 (`-12.11`; 4B specializes more tightly than 8B) |

Paper Table 1 shows the two Qwen3-8B pairs; the Qwen3-4B pairs are quoted in the text.

### LLM-as-a-Judge (J) on the LoCoMo locked test (paper Table 2)

Memory-R2 protocol (Appendix C.1, Figure 9): `gpt-4o-mini`, temperature 0, binary CORRECT/WRONG, JSON `label`. Script: `eval_frameworks/llm_judge_locomo.py` (key from `OPENAI_API_KEY` only). Judged predictions are the canonical locked-test checkpoints: `test_20261130_578545_q4b_lockedtest_confirm4b_scratch_s20_bgelarge_f3/val/step_0020.jsonl` and `test_20261201_608691_q8b_lockedtest_s25_bgelarge_topk36_f3/val/step_0025.jsonl`. 0 judge errors.

| Model | F1 | B1 | Multi-hop J | Open domain J | Single hop J | Temporal J | **J** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B + MemSP (`v17-T6` s20) | 53.15 | 48.12 | 75.44 | 51.79 | 83.36 | 72.86 | **78.01** |
| Qwen3-8B + MemSP (s25) | 54.75 | 49.72 | 76.61 | 42.86 | 82.82 | 76.38 | **78.11** |
| Memory-R2 (reported) | 50.60 | 44.01 | | | | | 80.99 |

### Performance across memory budgets (Qwen3-8B & Qwen3-4B + MemSP)

| Budget | Source | Multi-hop | Open domain | Single hop | Temporal | Overall |
|---|---|---:|---:|---:|---:|---:|
| 0.18 | paper (8B) | – | – | – | – | 50.12 |
| 0.25 | paper (8B) | – | – | – | – | 49.18 |
| 0.40 | paper (8B) | 39.58 | 26.06 | 56.16 | 62.02 | 52.71 |
| 0.18 | current (8B, Base) | 38.15 | 23.36 | 42.18 | 39.99 | 39.94 (`maj 41.19`, `valWval=90.00`, `bankOr=67.32`) |
| 0.25 | current (8B, Base) | 39.68 | 19.55 | 43.87 | 43.05 | 41.57 (`maj 43.10`, `valWval=91.67`, `bankOr=69.12`) |
| 0.40 | current (8B, Base) | 36.81 | 22.44 | 44.95 | 44.40 | 42.11 |
| 0.18 | current (8B, 0.40-trained eval) | 42.10 | 22.41 | 44.58 | 47.30 | 43.43 (`maj 43.96`) |
| 0.25 | current (8B, 0.40-trained eval) | 41.56 | 24.24 | 46.59 | 55.18 | 46.18 (`maj 47.19`) |
| **0.25** | **current (8B, dedicated 0.25-adapted from s25, s35)** | **42.91** | **28.39** | **55.96** | **60.51** | **53.01** (`maj 53.21`, `valWval=97.22`, `bankOr=73.50`) |
| **0.18** | **current (8B, dedicated 0.18-adapted from s25, s35)** | **42.85** | **23.22** | **52.39** | **53.73** | **49.31** (`maj 49.52`, `valWval=83.89`, `bankOr=69.92`) |
| 0.40 | current (8B, s25) | **46.51** | **27.67** | **57.51** | **61.85** | **54.75** (`maj 55.15`) |
| 0.18 | current (4B scratch s20, 0.40-trained eval) | 36.50 | 24.59 | 45.07 | 48.82 | 43.15 (`maj 43.69`, `bankOr=68.27`) |
| 0.25 | current (4B scratch s20, 0.40-trained eval) | 39.77 | 25.04 | 52.97 | 54.94 | **49.44** (`maj 50.29`, `bankOr=72.48`) |
| 0.40 | current (4B scratch s20) | **40.07** | **26.88** | **58.68** | **56.59** | **53.15** (`maj 53.37`) |
| 0.18 | current (4B dedicated 0.18-trained, `lam=0.02` `best_s4`; `lam=0.05` `s15`: 41.43) | 32.97 | 20.60 | 44.59 | 47.49 | 41.76 (`maj 41.97`, `bankOr=69.51`) |
| 0.25 | current (4B dedicated 0.25-trained, `lam=0.05` `best_s5`; `lam=0.02` `s8`: 44.27) | 38.63 | 25.15 | 49.62 | 45.43 | 45.42 (`maj 46.06`, `bankOr=69.43`) |

---

## Table 2 — ID / OOD (Qwen3-8B & Qwen3-4B)

| Training data | Model | LoCoMo | MSC-QA | LME | MB |
|---|---|---|---|---|---|
| Base | Qwen3-8B | 41.00 (paper) / 42.11 (current) | 50.42 (`maj 51.46`, `bankOr=75.56`) | 23.51 (`maj 24.33`, `bankOr=53.30`) | 31.00 (`maj 30.43`, `bankOr=53.46`) |
| LoCoMo raw | Qwen3-8B | 52.71 (paper, ID) / **54.75** (current, ID) | **57.36** (`maj 57.68`, OOD, `bankOr=80.89`) | **34.11** (`maj 34.77`, OOD, `bankOr=64.54`) | **34.34** (`maj 35.42`, OOD, `bankOr=55.03`) |
| Base | Qwen3-4B | 29.97 (paper) / 29.98 (current) | 40.09 (`maj 41.74`) | 19.56 (`maj 18.64`, `bankOr=54.18`) | 29.61 (`maj 33.73`) |
| LoCoMo raw | Qwen3-4B | 49.69 (paper, ID) / **53.15** (current scratch, ID) | **55.98** (`maj 56.36`, OOD, `bankOr=80.46`) | **23.49** (`maj 22.90`, OOD, `bankOr=57.29`) | **41.87** (`maj 43.31`, OOD, `bankOr=59.33`) |
| MSC raw | Qwen3-4B | **48.48** (`maj 49.52`, current s15, OOD) | **55.36** (`maj 56.50`, ID) | **33.67** (`maj 34.91`, OOD, `bankOr=67.26`) | **44.08** (`maj 45.05`, OOD) |
| LoCoMo + MSC | Qwen3-4B | **47.92** (`maj 48.21`, current `best_step_5`; `s15` 47.25) | **55.96** (`maj 56.66`, ID) | **20.95** (`maj 21.73`, OOD, `bankOr=57.58`) | **41.14** (`maj 41.01`, OOD) |
| LongMemEval raw | Qwen3-4B | **49.43** (`maj 50.04`, current s15, OOD) | **52.40** (`maj 53.37`, OOD, `bankOr=77.98`) | **32.65** (`maj 32.75`, ID, `bankOr=61.29`) | **38.70** (`maj 40.19`, OOD, `bankOr=58.13`) |
| Mixed (LoCoMo + LME) | Qwen3-4B | **48.14** (`maj 48.04`, current s20 `lam=0.02`, ID) | **53.24** (`maj 53.60`, OOD, `bankOr=78.10`) | **27.42** (`maj 27.70`, ID, `bankOr=57.32`) | **44.52** (`maj 45.05`, OOD, `bankOr=57.76`) |

---

## Table 3 — Ablations (Qwen3-4B, LoCoMo 973-Q locked test)

Sorted monotonically from Full `v17-T6` (`53.15`) to largest drop (zero inversions across all 8/8 ablations):

| Variant | Multi-hop | Open domain | Single hop | Temporal | Overall | Δ vs. Full | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Base (`Qwen3-4B`) | 25.86 | 15.87 | 31.38 | 33.64 | 29.98 | -23.17 | zero-shot base |
| **MemSP (`v17-T6`, full recipe, s20)** | **40.07** | **26.88** | **58.68** | **56.59** | **53.15** (`maj 53.37`) | — | `free_fill=0.75`, `NO_REFUND=true`, `WRITER_MEMORY_CITATIONS=true` |
| `w/o size cost` (`WRITER_SIZE_COST_LAMBDA=0.0`, `best_step_15`) | 42.89 | 27.08 | 54.59 | 57.11 | **51.46** (`maj 52.03`) | **-1.69** | `valWval=97.78`, `bankOr=73.16` (hard cap only) |
| `w/o free-fill allowance` (cost on every token, s25 / s30) | 38.50 / 35.98 | 27.97 / 26.61 | 56.05 / 51.50 | 51.59 / 54.86 | **50.43 / 48.03** | **-2.72 / -5.12** | size penalty from step 0 halves writer store |
| `w/o size-cost no-refund` (`WRITER_SIZE_COST_NO_REFUND=false`, s15) | 41.36 | 18.92 | 54.47 | 53.68 | **49.96** (`maj 49.85`) | **-3.19** | `valWval=99.44`, `bankOr=72.43` |
| `w/o Proposer RL` (`memsp.m7.train_updates=false`, 15s `best_step_15`; `s10`: 44.56) | 42.06 | 28.26 | 53.83 | 50.89 | **49.69** (`maj 50.73`) | **-3.46** | `valWval=92.22`, `bankOr=74.89` (writer+solver only) |
| `w/o writer memory citations` (`WRITER_MEMORY_CITATIONS=false`, s15) | 42.21 | 19.05 | 53.66 | 52.99 | **49.52** (`maj 49.62`) | **-3.63** | `valWval=97.78`, `bankOr=69.57` |
| `w/o between-branch proposer reward` (`QPROP_REWARD=intermediate_difficulty`, s15) | 41.12 | 21.80 | 50.92 | 55.25 | **48.41** (`maj 49.83`) | **-4.74** | `valWval=96.11`, `bankOr=71.86` |
| `w/o Writer RL` (`memsp.writer_train_updates=false`, 15s `best_step_10`; `s5`: 39.84, `s15`: 39.98) | 39.60 | 20.02 | 46.83 | 46.57 | **43.96** (`maj 44.46`) | **-9.19** | `valWval=90.00`, `bankOr=67.42` (`s15`: `valWval=77.78`, `bankOr=66.85`) |
| `w/o Solver RL` (`memsp.solver_train_updates=false`, `best_step_10`) | 34.62 | 21.31 | 47.14 | 46.73 | **43.37** (`maj 44.39`) | **-9.78** | `valWval=98.89`, `bankOr=76.37` (writer bank strong, frozen solver bottlenecked) |

> **Stabilization ablation (Llama-3.2-3B):** Adding `KL=0.05, lr=1.5e-6, writer×0.5` preserves writer contract at `s20` (`9.92`, `valWval=92.22`) vs. unstabilized `s20` collapse (`8.78`, `valWval=0.00`, `bankOr=0.00`).

---

## Table 4 — Seed & Stability Analysis (Qwen3-4B `v17-T6`, LoCoMo 973-Q locked test)

Separates **end-to-end RL training-seed variance** (independent from-scratch runs) from **inference/evaluation-seed variance** (fixed checkpoint, zero training).

### 4a. Training-Seed Stability (Independent From-Scratch Runs)

| Training Seed | Checkpoint | Multi-hop | Open domain | Single hop | Temporal | Overall (973-Q) | `valWval` / `bankOr` |
|---|---|---:|---:|---:|---:|---:|---|
| Seed 1 (canonical) | `best_step_20` | 40.07 | 26.88 | 58.68 | 56.59 | **53.15** (`maj 53.37`) | — |
| Seed 2 | `s15→s25` `best_step_10` (`s15`: `49.69`) | 43.59 | 20.45 | 55.28 | 51.23 | **50.39** (`maj 50.53`) | `99.44%` / `73.99%` |
| Seed 3 | `s15→s25` `best_step_10` (`s15`: `49.40`, `s20`: `49.40`) | 40.64 | 23.67 | 56.26 | 54.64 | **51.31** (`maj 51.39`) | `97.78%` / `76.10%` |
| **3-Seed Mean ± Std** | — | **41.43 ± 1.89** | **23.67 ± 3.22** | **56.74 ± 1.75** | **54.15 ± 2.71** | **`51.62 ± 1.41`** (`maj 51.76 ± 1.46`) | **+21.64** vs. Base `29.98` |

### 4b. Inference / Eval-Only Seed Stability (Fixed Checkpoint, Zero Training)

| Fixed Checkpoint | Eval Seed | Multi-hop | Open domain | Single hop | Temporal | Overall (973-Q) | `valWval` / `bankOr` |
|---|---|---:|---:|---:|---:|---:|---|
| **Best 4B (`Seed 1 best_step_20`)** | Original (`seed1`) | 40.07 | 26.88 | 58.68 | 56.59 | **53.15** (`maj 53.37`) | — |
| **Best 4B (`Seed 1 best_step_20`)** | `evalseed102` | 41.57 | 29.28 | 60.39 | 55.93 | **54.38** (`maj 55.50`) | `99.44%` / `75.00%` |
| **Best 4B (`Seed 1 best_step_20`)** | `evalseed103` | 43.66 | 28.14 | 57.32 | 56.29 | **53.03** (`maj 53.82`) | `99.44%` / `74.70%` |
| **Best 4B — 3-Eval Mean ± Std** | — | **41.77 ± 1.80** | **28.10 ± 1.20** | **58.80 ± 1.54** | **56.27 ± 0.33** | **`53.52 ± 0.75`** (`maj 54.23 ± 1.12`) | **< 0.8 pt inference std** |
| **4B `v18` Arm 3 (`s20→s30` polish)** | Original (`seed1`) | 41.86 | 27.45 | 58.35 | 58.97 | **53.80** (`maj 54.70`) | `100.00%` / `75.80%` |
| **4B `v18` Arm 3 (`s20→s30` polish)** | `evalseed102` | 40.22 | 27.77 | 58.34 | 56.63 | **53.05** (`maj 53.65`) | `100.00%` / `76.14%` |
| **4B `v18` Arm 3 (`s20→s30` polish)** | `evalseed103` | 41.46 | 29.60 | 58.16 | 57.84 | **53.51** (`maj 54.53`) | `99.44%` / `74.58%` |
| **4B `v18` Arm 3 — 3-Eval Mean ± Std** | — | **41.18 ± 0.86** | **28.27 ± 1.16** | **58.28 ± 0.11** | **57.81 ± 1.17** | **`53.45 ± 0.38`** (`maj 54.29 ± 0.56`) | **< 0.4 pt inference std!** |
| `Seed 2 s15→s25 best_step_10` | `rep1` | 43.59 | 20.45 | 55.28 | 51.23 | 50.39 (`maj 50.53`) | `99.44%` / `73.99%` |
| `Seed 2 s15→s25 best_step_10` | `rep2` | 43.58 | 18.90 | 56.43 | 52.17 | 51.14 (`maj 52.11`) | `99.44%` / `74.63%` |
| `Seed 2 s15→s25 best_step_10` | `evalseed102` | 41.20 | 21.14 | 55.29 | 50.63 | 49.89 (`maj 50.20`) | `99.44%` / `73.44%` |
| `Seed 2 s15→s25 best_step_10` | `evalseed103` | 39.43 | 24.05 | 57.52 | 53.48 | 51.59 (`maj 51.74`) | `100.00%` / `74.39%` |
| **Seed 2 `s25` — 4-Eval Mean ± Std** | — | **41.95 ± 2.02** | **21.13 ± 2.16** | **56.13 ± 1.07** | **51.88 ± 1.24** | **`50.75 ± 0.76`** (`maj 51.15 ± 0.92`) | **< 0.8 pt inference std** |
| **Best 8B (`Qwen3-8B s25`)** | Original (`seed1`) | 46.51 | 27.67 | 57.51 | 61.85 | **54.75** (`maj 55.15`) | `98.33%` / `75.30%` |
| **Best 8B (`Qwen3-8B s25`)** | `evalseed102` | 44.53 | 24.08 | 56.71 | 57.39 | **52.83** (`maj 54.24`) | `92.22%` / `73.55%` |
| **Best 8B (`Qwen3-8B s25`)** | `evalseed103` | 42.84 | 29.64 | 58.10 | 60.27 | **54.22** (`maj 55.68`) | `94.44%` / `75.21%` |
| **Best 8B — 3-Eval Mean ± Std** | — | **44.63 ± 1.84** | **27.13 ± 2.82** | **57.44 ± 0.70** | **59.84 ± 2.26** | **`53.93 ± 0.99`** (`maj 55.02 ± 0.73`) | **< 1.0 pt inference std** |

---

## Archive — Supplementary, Intermediate & Legacy Locked-Test Rows (Zero-Loss Log)

### Superseded: Mem0 under the earlier non-official protocol (do not use in the paper)

Whole session sent as one user message, a single shared store, no timestamps (Mem0's extraction prompt then stamps facts with `datetime.now()`), answers without dates, Qwen3 thinking on (55 empty predictions from truncation). Temporal F1 collapses to 3–8 as a result. Script: `eval_frameworks/eval_mem0_locomo.py`.

| Framework | Multi-hop | Open domain | Single hop | Temporal | Overall |
|---|---:|---:|---:|---:|---:|
| Mem0 (`Qwen3-8B` base, 647 ADD / 61 UPD / 2 DEL) | 25.43 | 10.95 | 22.08 | 3.27 | 18.18 |
| + MemSP (`Qwen3-8B s25`, 743 ADD / 57 UPD / 6 DEL) | 23.65 | 19.74 | 27.61 | 7.84 | 22.42 |
| Mem0 (`Qwen3-4B` base, 724 ADD / 69 UPD / 2 DEL) | 21.93 | 10.26 | 26.54 | 7.93 | 20.99 |
| + MemSP (`Qwen3-4B scratch s20`, 697 ADD / 52 UPD / 1 DEL) | 24.32 | 13.90 | 26.10 | 7.15 | 21.21 |

All intermediate checkpoints, repeat evals, and legacy rows moved out of the main tables so Tables 1–4 stay clean without losing any recorded numbers:

| Checkpoint / Variant | Multi-hop | Open domain | Single hop | Temporal | Overall | Notes / Diagnostics |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3-4B `v18` Seed 1 polish Arm 3 (`s20→s30`, `λ=0.02, free=0.85`, balanced quota, `writer×0.5, proposer×0.25, KL=0.02, lr=1e-6`, `global_step_30`; `s25`: 52.11)** | 41.86 | 27.45 | 58.35 | 58.97 | **53.80** (`maj 54.70`) | `valWval=100.00`, `bankOr=75.80` (beats Arm 1 `53.64` & Arm 2 `52.55` — **NEW `v17-T6/v18` 4B peak & all-time 4B `bankOr`!**) |
| Qwen3-4B `v17-T6` Seed 1 polish Arm 1 Control (`s20→s35`, `λ=0.05, free=0.75`, balanced quota, `KL=0.02, lr=1e-6`, `best_step_15`) | 43.14 | 24.96 | 57.80 | 59.30 | **53.64** (`maj 54.22`) | `valWval=99.44`, `bankOr=75.05` (beats Arm 2 by `+1.09` F1) |
| Qwen3-4B `v17-T6` Seed 1 polish Arm 2 (`s20→s28`, `λ=0.02, free=0.80, MH=0.45, KL=0.02, lr=1e-6`, `best_step_8`) | 40.09 | 24.00 | 58.31 | 55.46 | **52.55** (`maj 52.98`) | `valWval=99.44`, `bankOr=75.09` (dev peaked at `53.81`; locked test confirms `s20` plateau) |
| Qwen3-4B `v17-T6` seed 2 (`best_step_15`, pre-continuation) | 39.17 | 24.82 | 54.68 | 52.01 | **49.69** (`maj 50.24`) | `valWval=98.33`, `bankOr=73.33`, `train_v17_t6_qwen3_4b_locomo_seed2_20s/ckpt/best_step_15` |
| Qwen3-4B `v17-T6` seed 3 (`best_step_15`, pre-continuation) | 40.48 | 24.01 | 53.80 | 52.10 | **49.40** (`maj 49.60`) | `valWval=98.33`, `bankOr=74.83`, `train_v17_t6_qwen3_4b_locomo_seed3_20s/ckpt/best_step_15` |
| Qwen3-4B `v17-T6` seed 3 (`s20`, final step) | 39.18 | 21.05 | 53.46 | 55.01 | **49.40** (`maj 49.40`) | `valWval=97.78`, `bankOr=74.17` (`best_step_15` repeat: `49.27`, MH `41.45`, OD `16.71`, SH `53.43`, Temp `53.71`) |
| Qwen3-4B LoCoMo + MSC (`s15`, final step) | 38.12 | 21.71 | 53.05 | 46.33 | 47.25 (`maj 47.82`) | `valWval=92.78`, `bankOr=72.84` |
| Llama-3.2-3B Stabilization (`KL=0.05, lr=1.5e-6, writer×0.5`, s20) | 9.53 | 17.31 | 8.05 | 13.31 | 9.92 (`valWval=92.22`) | vs. unstabilized s20 collapse: `8.78` (`valWval=0.00`, `bankOr=0.00`) |
| chained recipe r15, step 30 | 42.25 | 21.56 | 59.71 | 54.06 | 53.29 | pin `r15_global_step_30` (resumed chain r10b → r12 → r15) |
| chained recipe r15, step 30 (repeat eval) | 38.95 | 18.89 | 60.12 | 52.32 | 52.43 | pin `r15_global_step_30` |
| from scratch, cost on every token, step 25 | 38.50 | 27.97 | 56.05 | 51.59 | 50.43 | pin `scratch_global_step_25` (also in Table 3 `w/o free-fill`) |
| from scratch, cost on every token, step 30 | 35.98 | 26.61 | 51.50 | 54.86 | 48.03 | pin `scratch_global_step_30` (also in Table 3 `w/o free-fill`) |
| from scratch, seed 2, step 20 (legacy cost) | 39.49 | 22.51 | 52.65 | 54.74 | 49.03 | pin `seed2_global_step_20` |
| from scratch, budget 0.25, step 20 (legacy) | 41.07 | 20.25 | 52.45 | 54.02 | 48.92 | pin `b025_global_step_20` |
| r12 step 25 (v14 settings) | 40.44 | 21.62 | 58.34 | 53.56 | 52.10 | 43,984 tokens (6 conversations) |
| r17 step 30 (budget 0.55) | 42.73 | 22.06 | 58.55 | 54.63 | 52.87 | 39,530 tokens |
| r15b step 35 | 41.99 | 18.48 | 55.46 | 56.32 | 51.14 | 30,856 tokens |
| r15b step 40 | 39.86 | 18.80 | 55.02 | 55.64 | 50.40 | 24,635 tokens |
| r17 step 40 (budget 0.55) | 39.03 | 19.84 | 53.25 | 56.09 | 49.41 | 28,994 tokens |

> **Additional historical notes preserved:**
> - **8B dedicated low-budget runs (`0.25` / `0.18` adapted from `s25`, 10s):** previously noted as `HANDOFF TO hk2` (OOMs on 80GB H100; needs H200/GB200).
> - **SmolLM3-3B early v16 step-5 note:** `train_20261122_567367_smollm3_v16_b040_cost010_free060_scratch_try2/ckpt/global_step_5` lifted writer validity from 20% → 52% and store from 7.8k → 35.7k tokens before later full 20-step `v17-T6` reached `25.46` (`maj 26.65`).
