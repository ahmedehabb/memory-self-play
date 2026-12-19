# Curated Paper Experiment Launchers

Tracked copies of the exact Slurm launcher scripts (`outputs/.launch_*.sh`, which are gitignored under `outputs/`) used to reproduce Tables 1–4 in `docs/PAPER_TABLES.md`.

All scripts wrap `scripts/launch_real_training.sh` (or `eval_frameworks/eval_{mem0,amem}_locomo.py`). Set `MEMSP_WORKSPACE` to the directory that holds the repository, models and checkpoints (default `~/memsp_workspace`).

## Table 1 — Scaling (`Qwen3-4B` & `Qwen3-8B`)
- `train_qwen3_4b_v17_t6_scratch.sh` — Canonical `Qwen3-4B` from-scratch `v17-T6` (`53.15` locked test).
- `train_qwen3_4b_v18_polish_s20_to_30.sh` — `v18` Arm 3 polish (`λ=0.02, free=0.85, writer×0.5, proposer×0.25, KL=0.02, lr=1e-6` → `53.80` peak).
- `train_qwen3_8b_s20_to_25_lr1e6.sh` & `eval_lockedtest_qwen3_8b_s25.sh` — Flagship `Qwen3-8B s25` (`54.75` / `maj 55.15`).
- `train_qwen3_8b_s31_to_35_truelr1e6.sh` & `eval_lockedtest_qwen3_8b_s35.sh` — `Qwen3-8B s35` (`true lr=1e-6`, `54.36` / `maj 55.52`, `OD 31.50`, `bankOr 75.73%`).

## Table 1 — Raw Conversation Sources
- `train_qwen3_4b_lme_s15.sh` & `eval_lockedtest_qwen3_4b_lme_s15.sh` — `Qwen3-4B` trained on `LongMemEval` raw (`49.43`).
- `train_qwen3_4b_mixed_s15_to_20_lam002.sh` & `eval_lockedtest_qwen3_4b_mixed_s20.sh` — `Mixed (LoCoMo + LME)` gentle-cost recovery (`42.95 → 48.14`).

## Table 1 — Model Families
- `train_smollm3_3b_kl005_r18_to_20.sh` & `eval_lockedtest_smollm3_3b_s20.sh` — `SmolLM3-3B` (`8.42 → 25.46`).
- `train_llama32_3b_kl005_stabilized.sh` & `eval_lockedtest_llama32_3b_base.sh` — `Llama-3.2-3B-Instruct` base & stabilized training.

## Table 1 — Transfer Across Memory Frameworks (`Mem0 v1.0.11` & `A-Mem`)
- `eval_mem0_official_qwen3_8b_pair.sh` — **paper version.** Official Mem0 LoCoMo protocol (`eval_frameworks/eval_mem0_locomo_official.py`): `Qwen3-8B` Base (`36.21`) vs `+ MemSP s25` (`36.64`). Override `BASE_MODEL`/`MEMSP_MODEL`/`BASE_LABEL`/`MEMSP_LABEL` for `Qwen3-4B` (Base `36.98` vs `+ MemSP s20` `38.94`).
- `eval_mem0_qwen3_8b_pair.sh` — superseded (non-official protocol): `Qwen3-8B` Base (`18.18`) vs `+ MemSP s25` (`22.42`).
- `eval_amem_qwen3_8b_pair.sh` — `Qwen3-8B` Base (`37.53`) vs `+ MemSP s25` (`40.63`, `+3.10`).
- `eval_frameworks_qwen3_4b_pair.sh` — `Qwen3-4B` Base vs `+ MemSP s20` on both `Mem0` and `A-Mem`.

## Table 1 — Memory Budgets (`0.18 / 0.25 / 0.40`)
- `train_qwen3_8b_dedicated_budgets_025_018_h200.sh` — Dedicated `Qwen3-8B` `0.25` & `0.18` adaptation on 4× H200.
- `eval_lockedtest_qwen3_8b_b025_and_v18_polish.sh` — 973-Q locked tests for `8B 0.25 s35` (`53.01`) & `4B v18 polish` (`53.80`).
- `eval_lockedtest_qwen3_8b_b018_s35.sh` — 973-Q locked test for `8B 0.18 s35` (`49.31`).
- `eval_lockedtest_qwen3_8b_base_b018_b025.sh` — 973-Q locked tests for `Qwen3-8B` **Base** at `0.18` and `0.25` on 4× H100 (~40 min each).
- `eval_lockedtest_qwen3_4b_s20_b018.sh` & `eval_lockedtest_qwen3_4b_s20_b025.sh` — `4B` zero-shot `0.18` (`43.15`) & `0.25` (`49.44`).

## Table 2 — ID / OOD Generalization (`MSC-QA`, `MemBench`, `LME-S`)
- `eval_ood_qwen3_8b_pair_all3.sh` — `Qwen3-8B` Base & `+ MemSP s25` across all 3 OOD benchmarks (`MSC-QA 57.36`, `LME-S 34.11`, `MemBench 34.34`).
- `eval_ood_qwen3_4b_locomo_s20_all3.sh` — `Qwen3-4B` `LoCoMo raw s20` across all 3 OOD benchmarks.
- `eval_ood_qwen3_4b_lme_and_mixed_all3.sh` — `Qwen3-4B` `LongMemEval raw s15` & `Mixed s20` across `MSC-QA`, `MemBench`, `LME-S`.

## Table 3 & Table 4 — Ablations & Eval-Seed Stability
- `train_ablate_coevolution_wo_writer_rl.sh` — `w/o Writer RL` (`TRAIN_WRITER_UPDATES=false`) ablation template.
- `eval_seeds_qwen3_8b_s25_and_v18_scratch.sh` — `Qwen3-8B s25` Table 4b eval seeds (`53.93 ± 0.99`) + `v18` from-scratch run.
- `eval_seeds_qwen3_4b_v18_polish_s30.sh` — `Qwen3-4B v18` Arm 3 `s30` Table 4b eval seeds (`53.45 ± 0.38`).
