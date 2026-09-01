"""Training-curve plots for MemSP: one reward curve per self-play player.

Reads the trainer's curves.csv (written every step by MemSPRayTrainer) and renders
PNG panels. Colors are fixed per PLAYER across every panel (writer=blue,
solver=aqua, proposer=violet; attribution uses reserved status colors), so the
same entity is always the same hue.

CLI:  python -m quarl.memsp.plot_curves outputs/train_m7/curves.csv [--out-dir DIR]
"""

import argparse
import os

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
    # Plotting is dashboard-only and the trainer deliberately treats it as
    # best-effort.  Keep matplotlib optional at module import time so callers
    # can still use helpers such as ``log_wandb_panels`` (and the rest of the
    # MemSP package can be imported) in lean inference environments.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "plot_curves requires the optional matplotlib and pandas dependencies"
        ) from exc

    df = pd.read_csv(csv_path)
    df.columns = [c.replace("memsp/", "") for c in df.columns]
    x = df["step"]
    has = lambda c: c in df.columns and df[c].notna().any()
    stage3 = has("qprop/reward_mean")
    has_legacy_val = has("val/judge_pass_rate")
    has_streaming_val = has("val/streaming_final_f1")
    has_val = has_legacy_val or has_streaming_val
    written = []

    base_panels = 6 if stage3 else 4
    n_panels = base_panels + (2 if has_val else 0)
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
        _line(ax, x, df["qprop/reward_mean"], C_QPROP, "question proposer")
    if has("val/writer_reward_mean"):
        _val_line(ax, x, df["val/writer_reward_mean"], C_WRITER, "writer (held-out)")
    _style(ax, "Player rewards", "reward")
    ax.legend(fontsize=8, frameon=False)

    # 2. writer signal: judge pass rate
    ax = axes[p]; p += 1
    _line(ax, x, df["judge_pass_rate"], C_WRITER, "judge pass rate")
    if has("solver_f1_all"):
        _line(ax, x, df["solver_f1_all"], C_SOLVER, "solver F1 (all branches)")
    if has_legacy_val:
        _val_line(ax, x, df["val/judge_pass_rate"], C_WRITER, "judge pass rate (held-out)")
    if has("val/streaming_final_f1"):
        _val_line(ax, x, df["val/streaming_final_f1"], C_SOLVER, "streaming final-memory F1")
    elif has("val/solver_f1_all"):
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
        if has_legacy_val:
            _val_line(ax, x, df["val/judge_pass_rate"], C_BAD, "held-out judge pass rate")
        if has("solver_f1_all"):
            _line(ax, x, df["solver_f1_all"], C_SOLVER, "train solver F1 (all)")
        if has_streaming_val:
            _val_line(ax, x, df["val/streaming_final_f1"], C_WARN,
                      "streaming final-memory F1")
        elif has("val/solver_f1_all"):
            _val_line(ax, x, df["val/solver_f1_all"], C_WARN, "held-out solver F1 (all)")
        _style(ax, "Anchor: train vs held-out overall F1 (divergence = drift/collusion alarm)", "rate")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

        # Deployment-style streaming validation is reported by LoCoMo category.
        # Keeping this separate from the train-vs-validation anchor makes it
        # possible to see which category drives an overall F1 change.
        ax = axes[p]; p += 1
        for col, color, label in (
            ("val/f1_multi_hop", C_QPROP, "multi-hop"),
            ("val/f1_temporal", C_WRITER, "temporal"),
            ("val/f1_open_domain", C_AUX, "open-domain"),
            ("val/f1_single_hop", C_SOLVER, "single-hop"),
        ):
            if has(col):
                _val_line(ax, x, df[col], color, label)
        _style(ax, "Streaming final-memory F1 by category", "token F1")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False, ncol=2)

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
        _style(ax, "Question difficulty equilibrium", "solver success s")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

    for q in range(p, len(axes)):
        axes[q].set_visible(False)

    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    written.append(path)
    if has_streaming_val:
        # Trainers that started before streaming plots were added keep the old
        # plotting module cached and may overwrite training_curves.png after a
        # manual regeneration.  This explicit filename remains stable for
        # those in-flight runs and is the canonical complete figure.
        complete_path = os.path.join(out_dir, "training_curves_with_validation.png")
        fig.savefig(complete_path, facecolor="white", bbox_inches="tight")
        written.append(complete_path)
    plt.close(fig)

    # Dedicated deployment-evaluation figure.  Keeping a stable filename apart
    # from training_curves.png also lets an operator regenerate it safely while
    # an older already-running trainer process continues refreshing its cached
    # version of the general plotter.
    if has_streaming_val:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=140)
        fig.patch.set_facecolor("white")
        ax = axes[0]
        _val_line(ax, x, df["val/streaming_final_f1"], C_WARN,
                  "conversation-macro F1")
        if has("val/f1_conv_26"):
            _val_line(ax, x, df["val/f1_conv_26"], C_WRITER, "conv-26")
        if has("val/f1_conv_49"):
            _val_line(ax, x, df["val/f1_conv_49"], C_SOLVER, "conv-49")
        _style(ax, "Streaming final-memory validation", "token F1")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False)

        ax = axes[1]
        for col, color, label in (
            ("val/f1_multi_hop", C_QPROP, "multi-hop"),
            ("val/f1_temporal", C_WRITER, "temporal"),
            ("val/f1_open_domain", C_AUX, "open-domain"),
            ("val/f1_single_hop", C_SOLVER, "single-hop"),
        ):
            if has(col):
                _val_line(ax, x, df[col], color, label)
        _style(ax, "Streaming F1 by category", "token F1")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False, ncol=2)
        fig.tight_layout()
        path = os.path.join(out_dir, "streaming_validation.png")
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    # stage-3 extra: per-gate rejection counts (own file; only interesting on stage 3)
    if stage3:
        fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
        fig.patch.set_facecolor("white")
        gates = [("qprop/reject_parse", "#6f6e66", "parse"),
                 ("qprop/reject_gate_A", C_WRITER, "A grounded"),
                 ("qprop/reject_gate_Q", C_BAD, "Q quality"),
                 ("qprop/reject_gate_B", C_SOLVER, "B supersession"),
                 ("qprop/reject_gate_MH", C_QPROP, "MH necessity"),
                 ("qprop/reject_gate_T", "#8b6f47", "T temporal"),
                 ("qprop/reject_gate_C", "#eda100", "C necessity"),
                 ("qprop/reject_gate_D", C_AUX, "D dedup"),
                 ("qprop/reject_gate_error", "#9c4dcc", "gate error"),
                 ("qprop/reject_gate_format", "#7d7d7d", "gate format"),
                 ("qprop/multihop_downgraded", C_QPROP, "multi-hop downgraded")]
        plotted_gate = False
        for col, color, label in gates:
            if has(col):
                _line(ax, x, df[col], color, label)
                plotted_gate = True
        _style(ax, "Proposer rejections per gate", "count / step")
        if plotted_gate:
            ax.legend(fontsize=8, frameon=False, ncol=3)
        fig.tight_layout()
        path = os.path.join(out_dir, "proposer_gates.png")
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    # Cross-role throughput: generated data, retained learning signal, and the
    # optimizer work it actually causes. This is deliberately separate from
    # qprop/* gate diagnostics: qprop describes the question environment,
    # while qproposer here is the trainable policy role.
    roles = (
        ("writer", C_WRITER, "writer"),
        ("solver", C_SOLVER, "solver"),
        ("qproposer", C_QPROP, "question proposer"),
    )
    if any(has(f"{role}_branches_generated") for role, _, _ in roles):
        fig, axes = plt.subplots(2, 3, figsize=(16, 7.4), dpi=140)
        fig.patch.set_facecolor("white")
        panels = (
            ("branches_generated", "Generated branches", "rows"),
            ("branches_trained", "Post-filter branches retained", "rows"),
            ("branch_survival_rate", "Branch survival rate", "fraction"),
            ("response_tokens_trained", "Retained response tokens", "tokens"),
            ("optimizer_steps_applied", "Optimizer steps actually applied", "steps"),
            ("nonzero_advantage_frac", "Rows with nonzero advantage", "fraction"),
        )
        for ax, (suffix, title, ylabel) in zip(axes.flatten(), panels):
            for role, color, label in roles:
                col = f"{role}_{suffix}"
                if has(col):
                    _line(ax, x, df[col], color, label)
            _style(ax, title, ylabel)
            if suffix in {"branch_survival_rate", "nonzero_advantage_frac"}:
                ax.set_ylim(0, 1)
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        path = os.path.join(out_dir, "role_signal_throughput.png")
        fig.savefig(path, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written


def _series(df, col):
    """(xs, ys) with NaN steps dropped -- val/* columns are only measured
    every test_freq steps, so this must match plot_curves' own _val_line
    masking or the wandb chart would show misleading zero-dips."""
    if col not in df.columns:
        return [], []
    mask = df[col].notna()
    return df["step"][mask].tolist(), df[col][mask].tolist()


def log_wandb_panels(df, wandb_run, plot_paths=None):
    """Mirror plot_curves()'s exact panel groupings as native, interactive
    wandb charts (wandb.plot.line_series -- zoomable/hoverable, unlike a
    static image), plus push the actual PNGs so the trusted reference view
    is always available too. Deliberately built from the SAME df/columns as
    plot_curves() so the two stay in sync by construction -- if a panel is
    added there, add the matching block here.

    df: the same curves.csv DataFrame plot_curves() reads (memsp/ prefix
        already stripped by the caller, matching plot_curves()'s own df.columns
        rewrite -- pass the raw curves.csv frame and this function strips it).
    wandb_run: the initialized wandb module/run (tracking_logger.logger["wandb"]).
    plot_paths: optional list of PNG paths (e.g. from plot_curves()'s return
        value) to also log as wandb.Image media.
    """
    df = df.copy()
    df.columns = [c.replace("memsp/", "") for c in df.columns]
    has = lambda c: c in df.columns and df[c].notna().any()
    stage3 = has("qprop/reward_mean")
    has_streaming_val = has("val/streaming_final_f1")
    log = {}

    def line_series(title, specs):
        xs, ys, keys = [], [], []
        for col, key in specs:
            sx, sy = _series(df, col)
            if sx:
                xs.append(sx); ys.append(sy); keys.append(key)
        if keys:
            log[title] = wandb_run.plot.line_series(
                xs=xs, ys=ys, keys=keys, title=title, xname="training step"
            )

    line_series("panels/player_rewards", [
        ("writer_reward_mean", "writer"),
        ("solver_f1_on_passing", "solver (F1 on judge-passing)"),
        ("qprop/reward_mean", "question proposer") if stage3 else (None, None),
    ])
    line_series("panels/judge_pass_and_solver_f1", [
        ("judge_pass_rate", "judge pass rate"),
        ("solver_f1_all", "solver F1 (all branches)"),
    ])
    if has_streaming_val or has("val/judge_pass_rate"):
        line_series("panels/anchor_train_vs_heldout", [
            ("judge_pass_rate", "train judge pass rate"),
            ("val/judge_pass_rate", "held-out judge pass rate"),
            ("solver_f1_all", "train solver F1 (all)"),
            ("val/streaming_final_f1", "streaming final-memory F1"),
        ])
        line_series("panels/streaming_f1_by_category", [
            ("val/f1_multi_hop", "multi-hop"),
            ("val/f1_temporal", "temporal"),
            ("val/f1_open_domain", "open-domain"),
            ("val/f1_single_hop", "single-hop"),
        ])
        line_series("panels/streaming_f1_by_conversation", [
            ("val/streaming_final_f1", "conversation-macro F1"),
            ("val/f1_conv_26", "conv-26"),
            ("val/f1_conv_49", "conv-49"),
        ])
    line_series("panels/memory_vs_budget", [
        ("mem_budget_frac", "memory size / budget"),
        ("overflow_rate", "overflow rate"),
        ("empty_memory_rate", "empty-memory rate"),
    ])
    line_series("panels/attribution", [
        ("attr_success", "success"),
        ("attr_read_failure", "read failure"),
        ("attr_write_failure", "write failure"),
    ])
    if stage3:
        line_series("panels/proposer_gate_throughput", [
            ("qprop/valid_rate", "gate-valid rate"),
            ("qprop/live_slot_frac", "live-question slot share"),
        ])
        line_series("panels/question_difficulty_equilibrium", [
            ("qprop/success_rate_mean", "mean s(q) on live questions"),
        ])
        line_series("panels/proposer_gate_rejections", [
            ("qprop/reject_parse", "parse"),
            ("qprop/reject_gate_A", "A grounded"),
            ("qprop/reject_gate_Q", "Q quality"),
            ("qprop/reject_gate_B", "B supersession"),
            ("qprop/reject_gate_MH", "MH necessity"),
            ("qprop/reject_gate_T", "T temporal"),
            ("qprop/reject_gate_C", "C necessity"),
            ("qprop/reject_gate_D", "D dedup"),
            ("qprop/reject_gate_error", "gate error"),
            ("qprop/reject_gate_format", "gate format"),
            ("qprop/multihop_downgraded", "multi-hop downgraded"),
        ])
    line_series("panels/role_branches_generated", [
        ("writer_branches_generated", "writer"),
        ("solver_branches_generated", "solver"),
        ("qproposer_branches_generated", "question proposer"),
    ])
    line_series("panels/role_branches_retained", [
        ("writer_branches_trained", "writer"),
        ("solver_branches_trained", "solver"),
        ("qproposer_branches_trained", "question proposer"),
    ])
    line_series("panels/role_branch_survival", [
        ("writer_branch_survival_rate", "writer"),
        ("solver_branch_survival_rate", "solver"),
        ("qproposer_branch_survival_rate", "question proposer"),
    ])
    line_series("panels/role_response_tokens_retained", [
        ("writer_response_tokens_trained", "writer"),
        ("solver_response_tokens_trained", "solver"),
        ("qproposer_response_tokens_trained", "question proposer"),
    ])
    line_series("panels/role_optimizer_step_attempts", [
        ("writer_optimizer_step_attempts", "writer"),
        ("solver_optimizer_step_attempts", "solver"),
        ("qproposer_optimizer_step_attempts", "question proposer"),
    ])
    line_series("panels/role_optimizer_steps_applied", [
        ("writer_optimizer_steps_applied", "writer"),
        ("solver_optimizer_steps_applied", "solver"),
        ("qproposer_optimizer_steps_applied", "question proposer"),
    ])
    line_series("panels/role_nonzero_advantage", [
        ("writer_nonzero_advantage_frac", "writer"),
        ("solver_nonzero_advantage_frac", "solver"),
        ("qproposer_nonzero_advantage_frac", "question proposer"),
    ])

    if plot_paths:
        for path in plot_paths:
            name = os.path.splitext(os.path.basename(path))[0]
            log[f"plots/{name}"] = wandb_run.Image(path)

    if log:
        wandb_run.log(log)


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
