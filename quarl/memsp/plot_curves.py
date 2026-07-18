"""Training-curve plots for MemSP: one reward curve per self-play player.

Reads the trainer's curves.csv (written every step by MemSPRayTrainer) and renders
PNG panels. Colors are fixed per PLAYER across every panel (writer=blue,
solver=aqua, proposer=violet; attribution uses reserved status colors), so the
same entity is always the same hue.

CLI:  python -m quarl.memsp.plot_curves outputs/train_m7/curves.csv [--out-dir DIR]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# validated categorical palette (light surface); fixed entity -> hue
C_WRITER = "#2a78d6"   # blue
C_SOLVER = "#1baf7a"   # aqua
C_QPROP = "#4a3aa7"    # violet
C_AUX = "#e87ba4"      # magenta (secondary/aux series)
# status colors (reserved for attribution outcomes)
C_GOOD = "#008300"
C_WARN = "#eb6834"
C_BAD = "#e34948"
GRID = dict(color="#e5e5e5", linewidth=0.8)
INK = "#1a1a19"
INK2 = "#6f6e66"


def _style(ax, title, ylabel=""):
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlabel("training step", fontsize=9, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(True, axis="y", **GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)


def _line(ax, x, y, color, label, ls="-"):
    ax.plot(x, y, color=color, linewidth=2, label=label, linestyle=ls)


def _val_line(ax, x, y, color, label):
    # Validation only runs every test_freq steps -- NaN elsewhere. A plain
    # line would interpolate straight through the gaps as if it were
    # continuous data; plot markers only at the steps actually measured, and
    # scatter is more honest than a line for the anti-collusion anchor
    # (compares against the dense in-loop curve on the same axes).
    mask = y.notna()
    if mask.any():
        ax.plot(x[mask], y[mask], color=color, linewidth=1.5, linestyle="--",
                 marker="o", markersize=4, label=label)


def plot_curves(csv_path: str, out_dir: str) -> list:
    df = pd.read_csv(csv_path)
    df.columns = [c.replace("memsp/", "") for c in df.columns]
    x = df["step"]
    has = lambda c: c in df.columns and df[c].notna().any()
    stage3 = has("qprop/reward_mean")
    has_val = has("val/judge_pass_rate")
    written = []

    n_panels = (7 if stage3 else 5) if has_val else (6 if stage3 else 4)
    ncols = 3 if stage3 else 2
    nrows = -(-n_panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.8 * nrows), dpi=140)
    fig.patch.set_facecolor("white")
    axes = axes.flatten()
    p = 0

    # 1. player rewards — the self-play dynamic in one panel
    ax = axes[p]; p += 1
    _line(ax, x, df["writer_reward_mean"], C_WRITER, "writer")
    if has("solver_f1_on_passing"):
        _line(ax, x, df["solver_f1_on_passing"], C_SOLVER, "solver (F1 on judge-passing)")
    if stage3:
        _line(ax, x, df["qprop/reward_mean"], C_QPROP, "proposer (4·s·(1−s))")
    if has("val/writer_reward_mean"):
        _val_line(ax, x, df["val/writer_reward_mean"], C_WRITER, "writer (held-out)")
    _style(ax, "Player rewards", "reward")
    ax.legend(fontsize=8, frameon=False)

    # 2. writer signal: judge pass rate
    ax = axes[p]; p += 1
    _line(ax, x, df["judge_pass_rate"], C_WRITER, "judge pass rate")
    if has("solver_f1_all"):
        _line(ax, x, df["solver_f1_all"], C_SOLVER, "solver F1 (all branches)")
    if has_val:
        _val_line(ax, x, df["val/judge_pass_rate"], C_WRITER, "judge pass rate (held-out)")
        if has("val/solver_f1_all"):
            _val_line(ax, x, df["val/solver_f1_all"], C_SOLVER, "solver F1, all (held-out)")
    _style(ax, "Judge pass rate & raw solver F1", "rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)

    if has_val:
        # anchor plot (plan M5): self-play reward vs held-out benchmark score
        # on the SAME axes. Divergence -- in-loop climbing while held-out is
        # flat or falling -- is the drift/collusion alarm this is meant to
        # catch, so this is deliberately its own panel, not just an overlay.
        # solver_f1_all (not on_passing) is the real zero-shot-QA number:
        # judge opinion shouldn't gate what "validation accuracy" means.
        ax = axes[p]; p += 1
        _line(ax, x, df["judge_pass_rate"], C_WRITER, "train judge pass rate")
        _val_line(ax, x, df["val/judge_pass_rate"], C_BAD, "held-out judge pass rate")
        if has("solver_f1_all"):
            _line(ax, x, df["solver_f1_all"], C_SOLVER, "train solver F1 (all)")
        if has("val/solver_f1_all"):
            _val_line(ax, x, df["val/solver_f1_all"], C_WARN, "held-out solver F1 (all)")
        _style(ax, "Anchor: train vs held-out overall F1 (divergence = drift/collusion alarm)", "rate")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

    # 3. memory budget behavior
    ax = axes[p]; p += 1
    _line(ax, x, df["mem_budget_frac"], C_WRITER, "memory size / budget")
    if has("overflow_rate"):
        _line(ax, x, df["overflow_rate"], C_BAD, "overflow rate")
    if has("empty_memory_rate"):
        _line(ax, x, df["empty_memory_rate"], C_WARN, "empty-memory rate")
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
    _style(ax, "Memory vs budget", "fraction")
    ax.legend(fontsize=8, frameon=False, loc="center left")

    # 4. attribution: who is failing (status colors)
    ax = axes[p]; p += 1
    for col, color, label in (
        ("attr_success", C_GOOD, "success"),
        ("attr_read_failure", C_WARN, "read failure"),
        ("attr_write_failure", C_BAD, "write failure"),
    ):
        if has(col):
            _line(ax, x, df[col], color, label)
    _style(ax, "Attribution per step", "questions")
    ax.legend(fontsize=8, frameon=False)

    if stage3:
        # 5. gate outcomes for live proposals
        ax = axes[p]; p += 1
        _line(ax, x, df["qprop/valid_rate"], C_QPROP, "gate-valid rate")
        if has("qprop/live_slot_frac"):
            _line(ax, x, df["qprop/live_slot_frac"], C_AUX, "live-question slot share")
        _style(ax, "Proposer gate throughput", "rate")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

        # 6. minimax equilibrium tracker: solver success on live questions
        ax = axes[p]; p += 1
        _line(ax, x, df["qprop/success_rate_mean"], C_QPROP, "mean s(q) on live questions")
        ax.axhline(0.5, color=INK2, linewidth=1, linestyle=":")
        ax.annotate("s = 0.5 (max proposer reward)", xy=(0.02, 0.52), xycoords=("axes fraction", "data"),
                    fontsize=8, color=INK2)
        _style(ax, "Question difficulty equilibrium", "solver success s")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

    for q in range(p, len(axes)):
        axes[q].set_visible(False)

    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    # stage-3 extra: per-gate rejection counts (own file; only interesting on stage 3)
    if stage3:
        fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
        fig.patch.set_facecolor("white")
        gates = [("qprop/reject_parse", "#6f6e66", "parse"),
                 ("qprop/reject_gate_A", C_WRITER, "A grounded"),
                 ("qprop/reject_gate_B", C_SOLVER, "B supersession"),
                 ("qprop/reject_gate_C", "#eda100", "C necessity"),
                 ("qprop/reject_gate_D", C_AUX, "D dedup"),
                 ("qprop/multihop_downgraded", C_QPROP, "multi-hop downgraded")]
        for col, color, label in gates:
            if has(col):
                _line(ax, x, df[col], color, label)
        _style(ax, "Proposer rejections per gate", "count / step")
        ax.legend(fontsize=8, frameon=False, ncol=3)
        fig.tight_layout()
        path = os.path.join(out_dir, "proposer_gates.png")
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    out = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.csv)), "plots")
    for f in plot_curves(args.csv, out):
        print(f)


if __name__ == "__main__":
    main()
