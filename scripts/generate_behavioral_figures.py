#!/usr/bin/env python3
"""Generate 6 focused single-panel behavioral figures directly from real curves.csv files."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REPO = Path("/hfs2/data/project/hk-project-p0022560/lmu_xjh4853/workspace_memselfplay/memory-self-play")
OUT = REPO / "outputs"
FIG_DIR = REPO / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfd",
})

def load_curves(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / run_dir / "curves.csv")
    if "step" not in df.columns:
        df["step"] = np.arange(1, len(df) + 1)
    return df

def save_fig(fig, stem: str):
    fig.tight_layout(pad=1.2)
    p = FIG_DIR / f"{stem}.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved:", p)

l32_u = load_curves("train_v17_t6_llama32_3b_locomo_20s")
l32_s = load_curves("train_v17_t6_llama32_3b_locomo_stab_kl005_lr15e6_20s")
g3_s  = load_curves("train_v17_t6_gemma3_4b_locomo_swa_stab_20s")
l31   = load_curves("train_v17_t6_llama31_8b_locomo_stab_kl005_lr15e6_lam002_20s")
q_b18 = load_curves("train_v17_t6_qwen3_4b_locomo_budget018_20s")
q_b25 = load_curves("train_v17_t6_qwen3_4b_locomo_budget025_20s")
q_nr  = load_curves("train_v17_t6_qwen3_4b_ablation_no_refund_false_15s")
q_nc  = load_curves("train_v17_t6_qwen3_4b_ablation_no_citations_15s")
q_qd  = load_curves("train_v17_t6_qwen3_4b_ablation_qprop_difficulty_15s")

# 1. KL Instability Precedes Writer Format Collapse by 3 Steps
fig, ax = plt.subplots(figsize=(7.8, 4.3))
ax.plot(l32_u["step"], l32_u["memsp/exam_all/writer_partial_parse_rate"] * 100,
        "o--", color="#dc2626", lw=2.3, label="Unstabilized: writer parse failure (%)")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/writer_partial_parse_rate"] * 100,
        "s-", color="#16a34a", lw=2.4, label="Stabilized (KL=0.05, lr=1.5e-6): parse failure (%)")
ax.axvspan(9.6, 11.4, color="#fef3c7", alpha=0.85, label="KL spike window (step 10–11: KL = -0.064)")
ax.annotate("KL spikes first (-0.064)\nwhile parse fail is still 3%", xy=(11, 6), xytext=(2.0, 74),
            arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.5),
            fontsize=8.8, fontweight="bold", color="#92400e",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#fcd34d", lw=0.9))
ax.annotate("Format collapse lags\nby 3 steps (83% -> 100%)", xy=(15, 83), xytext=(13.0, 36),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
            fontsize=8.8, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fca5a5", lw=0.9, alpha=0.95))
ax.set_xlabel("Training Step (Llama-3.2-3B-Instruct)")
ax.set_ylabel("Writer Partial/Invalid Parse Rate (%)")
ax.set_ylim(-5, 108)
ax.set_title("Writer Format Collapse Is Preceded by a Policy-KL Spike (Steps 10–11)", pad=34)
ax.legend(frameon=False, fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
save_fig(fig, "fig_b1_kl_precursor")

# 2. Coupled Co-Evolution: Solver Abandons Search When Bank Empties
fig, ax = plt.subplots(figsize=(7.8, 4.3))
ax.plot(l32_u["step"], l32_u["memsp/exam_all/solver_search_count_mean"],
        "o--", color="#dc2626", lw=2.3, label="Unstabilized (KL=0.01, lr=2e-6)")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/solver_search_count_mean"],
        "s-", color="#16a34a", lw=2.4, label="Stabilized (KL=0.05, lr=1.5e-6, writer x 0.5)")
ax.annotate("Writer destabilizes ->\nsolver abandons search\n(2.69 -> 0.21 calls/Q)", xy=(11, 0.23), xytext=(1.2, 0.28),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
            fontsize=8.8, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#fca5a5", lw=0.9, alpha=0.95))
ax.set_xlabel("Training Step (Llama-3.2-3B-Instruct)")
ax.set_ylabel("Mean Solver Search Calls / Question")
ax.set_ylim(0, 3.05)
ax.set_title("Co-Evolution Cascade: When the Bank Empties, the Solver Stops Searching", pad=26)
ax.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
save_fig(fig, "fig_b2_solver_abandonment")

# 3. Without Memory Citations, Writer Spams ADDs (16.5 ops/write) and Stops Updating
fig, ax = plt.subplots(figsize=(7.8, 4.4))
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_mean_ops_per_write"],
        "^-", color="#9333ea", lw=2.5, label="w/o Citations (7.3 -> 16.5 ops/write; 0% UPDATE)")
ax.plot(q_nr["step"], q_nr["memsp/exam_all/writer_mean_ops_per_write"],
        "D-", color="#2563eb", lw=2.1, label="w/o NO_REFUND (5.7 -> 10.6 ops/write)")
ax.plot(q_qd["step"], q_qd["memsp/exam_all/writer_mean_ops_per_write"],
        "s-", color="#16a34a", lw=2.1, label="w/o between_branch (6.6 -> 12.4 ops/write)")
ax.plot(q_b18["step"], q_b18["memsp/exam_all/writer_mean_ops_per_write"],
        "o-", color="#dc2626", lw=2.0, label="Budget 0.18 (capped at 5.9 -> 6.9 ops/write)")
ax.annotate("Append-only bloat:\n16.5 ops/write, 0.0% UPDATE\n(-3.63 locked-test F1)", xy=(15, 16.53), xytext=(15.5, 11.8),
            arrowprops=dict(arrowstyle="->", color="#9333ea", lw=1.5),
            fontsize=8.5, fontweight="bold", color="#6b21a8",
            bbox=dict(boxstyle="round,pad=0.32", fc="#faf5ff", ec="#d8b4fe", lw=0.9, alpha=0.95))
ax.set_xlabel("Training Step (Qwen3-4B)")
ax.set_ylabel("Mean Memory Operations / Session Write")
ax.set_xlim(0.5, 21.5)
ax.set_ylim(3.5, 21.0)
ax.set_title("Removing Memory Citations Triggers Blind ADD-Spamming (+2.3x Ops/Write)", pad=34)
ax.legend(frameon=False, fontsize=8.1, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
save_fig(fig, "fig_b3_citations_add_spam")

# 4. Budget Pressure Forces Active Consolidation (UPDATE Share Surges to 54%)
fig, ax = plt.subplots(figsize=(7.8, 3.8))
ax.plot(q_b25["step"], q_b25["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "s-", color="#ea580c", lw=2.4, label="Budget 0.25 (UPDATE surges to 54% mid-run)")
ax.plot(q_b18["step"], q_b18["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "o-", color="#dc2626", lw=2.0, label="Budget 0.18 (pins at 85–95% fill; 3–12% UPDATE)")
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "^--", color="#9333ea", lw=2.3, label="w/o Citations (b=0.40: collapses 9% -> 0.0%)")
ax.set_xlabel("Training Step (Qwen3-4B)")
ax.set_ylabel("Attempted UPDATE Operation Share (%)")
ax.set_ylim(-3, 62)
ax.set_title("Consolidation Dynamics: Tight Budgets Force UPDATEs; Removing Citations Kills Them")
ax.legend(frameon=False, fontsize=8.6, loc="upper right")
save_fig(fig, "fig_b4_budget_consolidation")

# 5. Emergent Misbehavior: Rewarded Duplicate-Entry Padding Late in Training
fig, ax = plt.subplots(figsize=(7.8, 4.4))
ax.plot(g3_s["step"], g3_s["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "s-", color="#db2777", lw=2.4, label="Gemma-3-4B stab (rises to 43% -> s20 dev dips)")
ax.plot(q_b25["step"], q_b25["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "o-", color="#ea580c", lw=2.2, label="Qwen3-4B budget 0.25 (late jump to 23%)")
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "^-", color="#9333ea", lw=2.2, label="Qwen3-4B w/o Citations (rises 3% -> 16%)")
ax.plot(q_nr["step"], q_nr["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "D-", color="#2563eb", lw=2.0, label="Qwen3-4B w/o NO_REFUND (3% -> 6%)")
ax.set_xlabel("Training Step")
ax.set_ylabel("Positive-Reward Duplicate Increase Rate (%)")
ax.set_ylim(-2, 56)
ax.set_title("Subtle Late-Stage Misbehavior: Rewarded Duplicate-Entry Padding", pad=34)
ax.legend(frameon=False, fontsize=8.1, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
save_fig(fig, "fig_b5_duplicate_padding")

# 6. Cross-Family Behavioral Emergence: Structured Writing + 1-Hop Search Sharpening
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
ax1.plot(g3_s["step"], g3_s["memsp/exam_all/writer_mean_ops_per_write"],
         "s-", color="#db2777", lw=2.3, label="Gemma-3-4B (0.00 -> 6.78)")
ax1.plot(l31["step"], l31["memsp/exam_all/writer_mean_ops_per_write"],
         "^-", color="#2563eb", lw=2.3, label="Llama-3.1-8B (5.19 -> 8.28)")
ax1.plot(q_qd["step"], q_qd["memsp/exam_all/writer_mean_ops_per_write"],
         "D-", color="#16a34a", lw=2.1, label="Qwen3-4B (6.59 -> 12.62)")
ax1.plot(l32_s["step"], l32_s["memsp/exam_all/writer_mean_ops_per_write"],
         "o-", color="#7c3aed", lw=2.0, label="Llama-3.2-3B stab (1.34 -> 1.84)")
ax1.set_xlabel("Training Step")
ax1.set_ylabel("Valid Ops / Session Write")
ax1.set_ylim(-0.5, 17.5)
ax1.set_title("(a) Emergent Memory Write Density", pad=32)
ax1.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2)

ax2.plot(l32_s["step"], l32_s["memsp/exam_all/solver_search_count_mean"],
         "o-", color="#7c3aed", lw=2.0, label="Llama-3.2-3B (2.64 -> 2.26)")
ax2.plot(l31["step"], l31["memsp/exam_all/solver_search_count_mean"],
         "^-", color="#2563eb", lw=2.3, label="Llama-3.1-8B (1.84 -> 1.02)")
ax2.plot(g3_s["step"], g3_s["memsp/exam_all/solver_search_count_mean"],
         "s-", color="#db2777", lw=2.3, label="Gemma-3-4B (1.53 -> 1.01)")
ax2.plot(q_b25["step"], q_b25["memsp/exam_all/solver_search_count_mean"],
         "D-", color="#16a34a", lw=2.0, label="Qwen3-4B (~1.00)")
ax2.set_xlabel("Training Step")
ax2.set_ylabel("Solver Search Calls / Q")
ax2.set_ylim(0.75, 3.05)
ax2.set_title("(b) Emergent 1-Hop Search Sharpening", pad=32)
ax2.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2)
save_fig(fig, "fig_b6_cross_family_emergence")
