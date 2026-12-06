#!/usr/bin/env python3
"""Generate fig_d5_ablation_landscape_tsv.png from outputs/autoresearch/nov24/results.tsv
and embed it into both HTML essays with deep RL takeaways."""
import base64
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/mnt/vast/home/ym56kacy/workspace_mem/memory/workspace_memoryselfplay/memory-self-play")
FIG_DIR = REPO / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfd",
})

# Exact controlled branches from T1 s15 in outputs/autoresearch/nov24/results.tsv
labels = [
    "T6: Chosen Recipe\n(sem. judge, lam=0.05, free=0.75)",
    "F4: Unanchored Synth\n(Temporal crashes -14.9!)",
    "T9: Judge-Gated F1\n(valWval drops -> 50%)",
    "T7: Hard Budget Only\n(lam=0.0: 0 deletes, spanCov 34%)",
    "T8: Multi-Hop 50% Quota\n(starves writer, srch=1.00)",
    "T12c: Mid-Run Retriever Swap\n(env shock: valWval -> 43%)",
    "T10: 0.3 Token-F1 Blend\n(Goodhart hack: valWval -> 43%)",
]
vals = [53.76, 51.91, 50.10, 49.17, 45.99, 44.17, 40.61]
deltas = [v - 53.76 for v in vals]
colors = ["#16a34a", "#f59e0b", "#ea580c", "#ea580c", "#dc2626", "#dc2626", "#991b1b"]

y = np.arange(len(labels))[::-1]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=1.0)
ax.axvline(53.76, color="#15803d", lw=1.4, ls="--", alpha=0.75)

for bar, v, d in zip(bars, vals, deltas):
    txt = f"{v:.2f} (ref)" if d == 0 else f"{v:.2f}  ({d:+.2f})"
    ax.text(v + 0.6, bar.get_y() + bar.get_height()/2, txt,
            va="center", ha="left", fontsize=8.8, fontweight="bold",
            color="#166534" if d == 0 else "#7f1d1d")

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
ax.set_xlabel("Held-Out LoCoMo Validation Micro F1 (%)  [All Branched From Identical T1 s15 Checkpoint]")
ax.set_xlim(0, 66.5)
ax.set_title("Controlled RL Failure Map (results.tsv): Six Tempting Ideas That Regress Memory RL", pad=12)
fig.tight_layout(pad=1.2)
out_png = FIG_DIR / "fig_d5_ablation_landscape_tsv.png"
fig.savefig(out_png, dpi=160, bbox_inches="tight")
fig.savefig(FIG_DIR / "fig_d5_ablation_landscape_tsv.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved:", out_png)
