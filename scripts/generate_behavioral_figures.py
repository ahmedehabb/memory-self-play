#!/usr/bin/env python3
"""Generate Figures 6 & 7: Training-Time Behavioral Dynamics from real curves.csv files."""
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
    "axes.titlesize": 11.5,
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

l32_u = load_curves("train_v17_t6_llama32_3b_locomo_20s")
l32_s = load_curves("train_v17_t6_llama32_3b_locomo_stab_kl005_lr15e6_20s")
g3_s  = load_curves("train_v17_t6_gemma3_4b_locomo_swa_stab_20s")
l31   = load_curves("train_v17_t6_llama31_8b_locomo_stab_kl005_lr15e6_lam002_20s")
q_b18 = load_curves("train_v17_t6_qwen3_4b_locomo_budget018_20s")
q_b25 = load_curves("train_v17_t6_qwen3_4b_locomo_budget025_20s")
q_nr  = load_curves("train_v17_t6_qwen3_4b_ablation_no_refund_false_15s")
q_nc  = load_curves("train_v17_t6_qwen3_4b_ablation_no_citations_15s")
q_qd  = load_curves("train_v17_t6_qwen3_4b_ablation_qprop_difficulty_15s")

# ============================================================================
# FIGURE 6: Anatomy of Co-Evolving Collapse & Cross-Family Behavioral Emergence
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))

# Panel A: Synchronized Writer + Solver Collapse in Llama-3.2-3B
ax = axes[0, 0]
ax.plot(l32_u["step"], l32_u["memsp/exam_all/writer_partial_parse_rate"] * 100,
        "o--", color="#d95f02", lw=2.3, label="Unstabilized: Writer parse failure (%)")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/writer_partial_parse_rate"] * 100,
        "s-", color="#1b9e77", lw=2.4, label="Stabilized (KL=0.05, lr=1.5e-6): parse failure (%)")
ax.set_xlabel("Training Step (Llama-3.2-3B-Instruct)")
ax.set_ylabel("Writer Partial/Invalid Parse Rate (%)", color="#b34700")
ax.set_ylim(-5, 108)
ax.set_title("(a) Writer Format Collapse vs. KL/LR Stabilization")
ax.annotate("Format collapse\n(100% invalid, 0 ops/write)", xy=(16, 98), xytext=(9.5, 72),
            arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.6),
            fontsize=9, fontweight="bold", color="#8c2d04")
ax.legend(frameon=False, fontsize=8.8, loc="center left")

# Panel B: Solver Stops Searching When Writer Collapses (Co-Evolution Coupling)
ax = axes[0, 1]
ax.plot(l32_u["step"], l32_u["memsp/exam_all/solver_search_count_mean"],
        "o--", color="#d95f02", lw=2.3, label="Unstabilized: Solver searches / Q")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/solver_search_count_mean"],
        "s-", color="#1b9e77", lw=2.4, label="Stabilized: Solver searches / Q")
ax.set_xlabel("Training Step (Llama-3.2-3B-Instruct)")
ax.set_ylabel("Mean Solver Search Calls / Question")
ax.set_ylim(0, 3.1)
ax.set_title("(b) Co-Evolution Coupling: Solver Stops Searching on Empty Bank")
ax.annotate("Bank empties -> solver\nabandons search (2.69 -> 0.21)", xy=(11, 0.25), xytext=(10.5, 1.35),
            arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.6),
            fontsize=9, fontweight="bold", color="#8c2d04")
ax.legend(frameon=False, fontsize=9, loc="upper right")

# Panel C: Emergent Memory Writing Across 4 Model Families (ops/write)
ax = axes[1, 0]
ax.plot(g3_s["step"], g3_s["memsp/exam_all/writer_mean_ops_per_write"],
        "s-", color="#e7298a", lw=2.4, label="Gemma-3-4B-it (0.00 -> 6.78 ops/write)")
ax.plot(l31["step"], l31["memsp/exam_all/writer_mean_ops_per_write"],
        "^-", color="#386cb0", lw=2.4, label="Llama-3.1-8B-Instruct (5.19 -> 8.28)")
ax.plot(q_qd["step"], q_qd["memsp/exam_all/writer_mean_ops_per_write"],
        "D-", color="#1b9e77", lw=2.2, label="Qwen3-4B (6.59 -> 12.62)")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/writer_mean_ops_per_write"],
        "o-", color="#7570b3", lw=2.0, label="Llama-3.2-3B stab (1.34 -> 1.84)")
ax.set_xlabel("Training Step")
ax.set_ylabel("Mean Valid Memory Ops / Session Write")
ax.set_title("(c) Architecture Scaling: Emergent Memory Write Density")
ax.legend(frameon=False, fontsize=8.8, loc="upper left")

# Panel D: Cross-Family Solver Search Sharpening (Searches / Question)
ax = axes[1, 1]
ax.plot(l32_s["step"], l32_s["memsp/exam_all/solver_search_count_mean"],
        "o-", color="#7570b3", lw=2.1, label="Llama-3.2-3B stab (2.64 -> 2.26)")
ax.plot(l31["step"], l31["memsp/exam_all/solver_search_count_mean"],
        "^-", color="#386cb0", lw=2.4, label="Llama-3.1-8B (1.84 -> 1.02)")
ax.plot(g3_s["step"], g3_s["memsp/exam_all/solver_search_count_mean"],
        "s-", color="#e7298a", lw=2.4, label="Gemma-3-4B-it (1.53 -> 1.01)")
ax.plot(q_b25["step"], q_b25["memsp/exam_all/solver_search_count_mean"],
        "D-", color="#1b9e77", lw=2.1, label="Qwen3-4B (~1.00 throughout)")
ax.set_xlabel("Training Step")
ax.set_ylabel("Mean Solver Search Calls / Question")
ax.set_ylim(0.75, 2.95)
ax.set_title("(d) Emergent Solver Efficiency: Sharper 1-Hop Retrieval")
ax.legend(frameon=False, fontsize=8.8, loc="upper right")

plt.tight_layout(pad=1.6)
fig6_png = FIG_DIR / "behavioral_collapse_and_families.png"
fig.savefig(fig6_png, dpi=170, bbox_inches="tight")
fig.savefig(FIG_DIR / "behavioral_collapse_and_families.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved:", fig6_png)

# ============================================================================
# FIGURE 7: Reward Shaping & Budget Pressure Effects on Writer Behavior (Qwen3-4B)
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))

# Panel A: Bank Fill Pressure Across Budgets & Ablations
ax = axes[0, 0]
ax.plot(q_b18["step"], q_b18["memsp/exam_all/mem_budget_frac"] * 100,
        "o-", color="#e41a1c", lw=2.4, label="Budget 0.18 (saturates 85% -> 95%)")
ax.plot(q_b25["step"], q_b25["memsp/exam_all/mem_budget_frac"] * 100,
        "s-", color="#ff7f00", lw=2.3, label="Budget 0.25 (68% -> 83%)")
ax.plot(q_nc["step"], q_nc["memsp/exam_all/mem_budget_frac"] * 100,
        "^-", color="#984ea3", lw=2.3, label="w/o Citations (b=0.40: swells to 83%)")
ax.plot(q_nr["step"], q_nr["memsp/exam_all/mem_budget_frac"] * 100,
        "D-", color="#377eb8", lw=2.2, label="w/o NO_REFUND (b=0.40: 47% -> 71%)")
ax.axhline(75, color="#555555", ls=":", lw=1.3, label="Free-fill threshold (75%)")
ax.set_xlabel("Training Step (Qwen3-4B)")
ax.set_ylabel("Memory Bank Fill (% of Budget)")
ax.set_ylim(30, 102)
ax.set_title("(a) Bank Fill Trajectory Under Tight Budgets vs. Reward Ablations")
ax.legend(frameon=False, fontsize=8.4, loc="lower right")

# Panel B: Without Citations, Writer Spams ADDs (16.5 ops/write) & Stops Updating
ax = axes[0, 1]
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_mean_ops_per_write"],
        "^-", color="#984ea3", lw=2.5, label="w/o Citations (spams 7.3 -> 16.5 ops/write)")
ax.plot(q_nr["step"], q_nr["memsp/exam_all/writer_mean_ops_per_write"],
        "D-", color="#377eb8", lw=2.2, label="w/o NO_REFUND (5.7 -> 10.6 ops/write)")
ax.plot(q_qd["step"], q_qd["memsp/exam_all/writer_mean_ops_per_write"],
        "s-", color="#1b9e77", lw=2.2, label="w/o between_branch (6.6 -> 12.4 ops/write)")
ax.plot(q_b18["step"], q_b18["memsp/exam_all/writer_mean_ops_per_write"],
        "o-", color="#e41a1c", lw=2.1, label="Budget 0.18 (capped at 5.9 -> 6.9 ops/write)")
ax.set_xlabel("Training Step (Qwen3-4B)")
ax.set_ylabel("Mean Memory Ops / Write")
ax.set_title("(b) Uncited Writer Over-Appends (+2.3x Ops/Write) -> -3.63 F1")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# Panel C: Active Consolidation (UPDATE Op Share) Under Tight Budget vs. Uncited
ax = axes[1, 0]
ax.plot(q_b25["step"], q_b25["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "s-", color="#ff7f00", lw=2.4, label="Budget 0.25 (UPDATE surges to 54% mid-run)")
ax.plot(q_b18["step"], q_b18["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "o-", color="#e41a1c", lw=2.1, label="Budget 0.18 (12% -> 3%)")
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "^--", color="#984ea3", lw=2.3, label="w/o Citations (collapses 9% -> 0.0% UPDATE)")
ax.plot(l32_s["step"], l32_s["memsp/exam_all/writer_op_share_attempted_update"] * 100,
        "D:", color="#7570b3", lw=2.0, label="Llama-3.2-3B stab (sustained 34-50% UPDATE)")
ax.set_xlabel("Training Step")
ax.set_ylabel("Attempted UPDATE Operation Share (%)")
ax.set_ylim(-3, 62)
ax.set_title("(c) Consolidation Behavior: Tight Budgets Force UPDATEs; No Citations Kills Them")
ax.legend(frameon=False, fontsize=8.4, loc="upper right")

# Panel D: Duplicate-Padding Misbehavior During Training
ax = axes[1, 1]
ax.plot(g3_s["step"], g3_s["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "s-", color="#e7298a", lw=2.4, label="Gemma-3-4B stab (duplicate padding rises to 43%)")
ax.plot(q_b25["step"], q_b25["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "o-", color="#ff7f00", lw=2.2, label="Qwen3-4B budget 0.25 (late jump to 23%)")
ax.plot(q_nc["step"], q_nc["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "^-", color="#984ea3", lw=2.2, label="Qwen3-4B w/o Citations (rises 3% -> 16%)")
ax.plot(q_nr["step"], q_nr["memsp/exam_all/writer_positive_reward_duplicate_increase_rate"] * 100,
        "D-", color="#377eb8", lw=2.0, label="Qwen3-4B w/o NO_REFUND (3% -> 6%)")
ax.set_xlabel("Training Step")
ax.set_ylabel("Positive-Reward Duplicate Increase Rate (%)")
ax.set_ylim(-2, 50)
ax.set_title("(d) Emergent Misbehavior: Rewarded Duplicate-Entry Padding")
ax.legend(frameon=False, fontsize=8.4, loc="upper left")

plt.tight_layout(pad=1.6)
fig7_png = FIG_DIR / "behavioral_reward_and_budget.png"
fig.savefig(fig7_png, dpi=170, bbox_inches="tight")
fig.savefig(FIG_DIR / "behavioral_reward_and_budget.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved:", fig7_png)
