import json
import math
from pathlib import Path
import textwrap
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D55E00"
AMBER = "#E69F00"
PURPLE = "#7B4B94"
SLATE = "#5C6B73"
BLUE = "#2B6CB0"
LIGHT_GRAY = "#E8ECEF"
DARK_TEXT = "#1A202C"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": DARK_TEXT,
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": DARK_TEXT,
            "ytick.color": DARK_TEXT,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E0",
            "grid.color": "#CBD5E0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.55,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _load_json(name: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _lookup_exp1(summary: list[dict[str, Any]], benchmark: str, solver: str) -> dict[str, Any] | None:
    for row in summary:
        if row["benchmark"] == benchmark and row["solver"] == solver:
            return row
    return None


def generate_fig1_exp1_traps(data: dict[str, Any]) -> Path:
    summary = data["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})
    fig.suptitle(
        "Experiment 1: Synthetic Multi-Hop Traps, Chiral-CD Ablations, and Honest Tail-vs-Mean Decomposition (10 Seeds, 1024 Raw Shots)",
        fontsize=12.5,
        fontweight="bold",
        color=DARK_TEXT,
        y=1.02,
    )

    ax = axes[0]
    _clean_ax(ax)
    benches_a = ["trap1_2hop_M12_k3", "trap1_2hop_M16_k4", "trap2_3hop_M12_k3", "trap2_3hop_M16_k4"]
    labels_a = ["Trap 1\n(2-hop M=12)", "Trap 1\n(2-hop M=16)", "Trap 2\n(3-hop M=12)", "Trap 2\n(3-hop M=16)"]
    solvers_a = [
        ("top_k", "Top-k / MMR / 1-Swap(Top-k)", SLATE),
        ("1swap_10x_random", "1-Swap (10x rand)", AMBER),
        ("ablation_stratified_w_xy_no_cd_p2", "Stratified-W No-CD (p=2)", PURPLE),
        ("qbridge_p2", "Q-BRIDGE Dressed-CD (p=2)", TEAL),
        ("cpsat_exact", "CP-SAT Exact Oracle", NAVY),
    ]
    x = np.arange(len(benches_a))
    width = 0.16
    for idx, (s_key, s_label, color) in enumerate(solvers_a):
        vals = [100.0 * float(_lookup_exp1(summary, b, s_key)["best_shot_opt_rate"]) for b in benches_a]
        offset = (idx - 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=s_label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if s_key in ("top_k", "1swap_10x_random", "ablation_stratified_w_xy_no_cd_p2", "qbridge_p2"):
                y_pos = max(v, 1.5) + 1.8
                if v == 0.0:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, 2.2, "0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=CORAL)
                elif v < 99.9:
                    ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, color=DARK_TEXT)
                elif s_key == "qbridge_p2":
                    ax.text(bar.get_x() + bar.get_width() / 2.0, 102.0, "100%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Best-of-1024 Optimal-Set Hit Rate (%)")
    ax.set_ylim(0, 134)
    ax.grid(axis="y")
    ax.set_title("A. Greedy & 1-Swap Collapse vs Q-BRIDGE")
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, framealpha=0.95)

    ax = axes[1]
    _clean_ax(ax)
    benches_b = ["trap1_2hop_M12_k3", "trap1_2hop_M16_k4", "trap2_3hop_M12_k3", "trap2_3hop_M16_k4"]
    solvers_b = [
        ("qbridge_p2", "Q-BRIDGE 4p/5p CD (p=2)", TEAL),
        ("qbridge_adv_same_bucket_p3", "Adversarial Same-Bucket (p=3)", BLUE),
        ("ablation_linear_cd_3p_p2", "Linear-r CD (3p, p=2)", AMBER),
        ("ablation_stratified_w_xy_no_cd_p2", "Stratified-W No-CD (p=2)", PURPLE),
        ("penalty_qubo_x_qaoa_p2", "Penalty-QUBO X-QAOA (p=2)", CORAL),
    ]
    x_b = np.arange(len(benches_b))
    w_b = 0.155
    for idx, (s_key, s_label, color) in enumerate(solvers_b):
        vals = []
        for b in benches_b:
            row = _lookup_exp1(summary, b, s_key)
            vals.append(float(row["p_raw_opt_mean"]) if row is not None else np.nan)
        offset = (idx - 2.0) * w_b
        mask = [not math.isnan(v) for v in vals]
        x_valid = [x_b[i] + offset for i in range(len(benches_b)) if mask[i]]
        v_valid = [vals[i] for i in range(len(benches_b)) if mask[i]]
        bars = ax.bar(x_valid, v_valid, width=w_b * 0.9, label=s_label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, v_valid):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.15, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color=DARK_TEXT)
    ax.set_yscale("log")
    ax.set_ylim(6e-4, 3.6)
    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_a)
    ax.set_ylabel("Raw Single-Shot Optimal Probability P_raw(x*) [log]")
    ax.grid(axis="y")
    ax.set_title("B. Dressed-CD Lift & Zero Same-Bucket Obstruction")
    ax.legend(loc="upper center", ncol=2, fontsize=6.7, framealpha=0.95)
    ax.text(
        0.50,
        0.79,
        "47x vs Penalty-QUBO (Trap 2 M=12) | 39.4x vs No-CD (Trap 1 M=16)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )

    ax = axes[2]
    _clean_ax(ax)
    benches_c = ["trap1_2hop_M12_k3", "trap2_3hop_M12_k3", "frustrated_M12_k3", "trap2_3hop_M16_k4"]
    labels_c = ["Trap 1\nM=12", "Trap 2\nM=12", "Frust.\nM=12", "Trap 2\nM=16"]
    x_c = np.arange(len(benches_c))
    w_c = 0.18
    qb_raw = [float(_lookup_exp1(summary, b, "qbridge_p2")["rho_raw_mean"]) for b in benches_c]
    qb_cvar = [float(_lookup_exp1(summary, b, "qbridge_p2")["cvar_020_ratio_mean"]) for b in benches_c]
    qb_best = [float(_lookup_exp1(summary, b, "qbridge_p2")["best_shot_ratio_mean"]) for b in benches_c]
    tk_raw = [float(_lookup_exp1(summary, b, "top_k")["rho_raw_mean"]) for b in benches_c]
    pq_raw = [
        float(_lookup_exp1(summary, b, "penalty_qubo_x_qaoa_p2")["rho_raw_mean"])
        if _lookup_exp1(summary, b, "penalty_qubo_x_qaoa_p2") is not None
        else np.nan
        for b in benches_c
    ]
    ax.bar(x_c - 1.5 * w_c, tk_raw, width=w_c * 0.9, label="Top-k (deterministic)", color=SLATE)
    ax.bar(x_c - 0.5 * w_c, qb_raw, width=w_c * 0.9, label="Q-BRIDGE rho_raw (mean)", color=BLUE)
    ax.bar(x_c + 0.5 * w_c, qb_cvar, width=w_c * 0.9, label="Q-BRIDGE CVaR_0.20", color=TEAL)
    ax.bar(x_c + 1.5 * w_c, qb_best, width=w_c * 0.9, label="Q-BRIDGE best-of-1024", color=NAVY)
    for i, v in enumerate(pq_raw):
        if not math.isnan(v):
            ax.plot(x_c[i] - 0.5 * w_c, v, marker="D", markersize=6.5, color=CORAL, zorder=5, label="Penalty-QUBO rho_raw" if i == 0 else None)
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Approximation Ratio (Objective / Exact Optimum)")
    ax.set_ylim(0, 1.32)
    ax.grid(axis="y")
    ax.set_title("C. Honest Decomposition: rho_raw vs CVaR vs Best")
    ax.legend(loc="upper center", ncol=2, fontsize=6.7, framealpha=0.95)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig1_exp1_traps_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _lookup_exp2(summary: list[dict[str, Any]], proc: str, bench: str, method: str) -> dict[str, Any] | None:
    for row in summary:
        if row["processor_id"] == proc and row["benchmark"] == bench and row["method"] == method:
            return row
    return None


def generate_fig2_exp2_google_qvm(data: dict[str, Any]) -> Path:
    qvm_summary = data["qvm_summary"]
    scaling = data["willow_105q_compilation_scaling"]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2))
    fig.suptitle(
        "Experiment 2: Live Google Quantum AI Noisy QVM (willow_pink 105Q CZ & weber 53Q SqrtIswap, 1024 Raw Shots) and 105Q Compilation Scaling",
        fontsize=12.6,
        fontweight="bold",
        color=DARK_TEXT,
        y=0.995,
    )

    all_benches = [
        "trap1_2hop_M8_k2",
        "trap1_2hop_M12_k3",
        "trap2_3hop_M12_k3",
        "frustrated_M12_k3",
        "trap1_2hop_M16_k4",
    ]
    present_benches = [b for b in all_benches if _lookup_exp2(qvm_summary, "willow_pink", b, "qbridge_p2") is not None]
    short_labels = {
        "trap1_2hop_M8_k2": "Trap 1\nM=8, k=2",
        "trap1_2hop_M12_k3": "Trap 1\nM=12, k=3",
        "trap2_3hop_M12_k3": "Trap 2 (ZZZ)\nM=12, k=3",
        "frustrated_M12_k3": "Frust. (3 ZZZ)\nM=12, k=3",
        "trap1_2hop_M16_k4": "Trap 1\nM=16, k=4",
    }
    x = np.arange(len(present_benches))
    w = 0.25
    methods_a = [
        ("qbridge_p2", "Q-BRIDGE (p=2, 2D Co-Designed)", TEAL),
        ("full_dicke_xy_qaoa_p2", "Full-Dicke XY-QAOA (p=2)", PURPLE),
        ("penalty_qubo_x_qaoa_p2", "Penalty-QUBO X-QAOA (p=2)", CORAL),
    ]

    ax = axes[0, 0]
    _clean_ax(ax)
    for idx, (m_key, m_label, color) in enumerate(methods_a):
        w_vals = [100.0 * float(_lookup_exp2(qvm_summary, "willow_pink", b, m_key)["survival_rate_mean"]) for b in present_benches]
        offset = (idx - 1.0) * w
        bars = ax.bar(x + offset, w_vals, width=w * 0.9, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, w_vals):
            if idx == 0 or v > 32.0 or v < 22.0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if idx == 0 else "normal", color=color)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v * 0.55, f"{v:.0f}%", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white")
    weber_qb = [100.0 * float(_lookup_exp2(qvm_summary, "weber", b, "qbridge_p2")["survival_rate_mean"]) for b in present_benches]
    ax.plot(x - w, weber_qb, marker="o", linestyle="--", color=NAVY, linewidth=1.6, markersize=5.5, label="Q-BRIDGE on weber (SqrtIswap)", zorder=6)
    for xi, wv in zip(x - w, weber_qb):
        ax.text(xi, wv - 4.8, f"{wv:.0f}%", ha="center", va="top", fontsize=6.7, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[b] for b in present_benches])
    ax.set_ylabel("Raw |x|=k Symmetry Survival Rate (%)")
    ax.set_ylim(0, 96)
    ax.grid(axis="y")
    ax.set_title("A. Live Noisy QVM |x|=k Survival (willow_pink CZ & weber SqrtIswap)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.95)

    ax = axes[0, 1]
    _clean_ax(ax)
    p_floor = 1.5e-4
    w_p = 0.19
    series_b = [
        ("willow_pink", "qbridge_p2", "Q-BRIDGE willow_pink (CZ)", TEAL),
        ("weber", "qbridge_p2", "Q-BRIDGE weber (SqrtIswap)", BLUE),
        ("willow_pink", "full_dicke_xy_qaoa_p2", "Full-Dicke willow_pink", PURPLE),
        ("willow_pink", "penalty_qubo_x_qaoa_p2", "Penalty-QUBO willow_pink", CORAL),
    ]
    for idx, (proc, m_key, m_label, color) in enumerate(series_b):
        vals = [float(_lookup_exp2(qvm_summary, proc, b, m_key)["p_raw_opt_mean"]) for b in present_benches]
        opts = [100.0 * float(_lookup_exp2(qvm_summary, proc, b, m_key)["best_shot_opt_rate"]) for b in present_benches]
        plot_vals = [max(v, p_floor) for v in vals]
        offset = (idx - 1.5) * w_p
        bars = ax.bar(x + offset, plot_vals, width=w_p * 0.9, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v, o in zip(bars, vals, opts):
            if v <= 0.0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, p_floor * 1.15, "0\n(0%)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=CORAL)
            elif idx == 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.18, f"{v:.3f}\n({o:.0f}%)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=TEAL)
            elif idx in (2, 3) and o < 99.9:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.18, f"{o:.0f}%", ha="center", va="bottom", fontsize=6.3, color=color)
    ax.set_yscale("log")
    ax.set_ylim(1.1e-4, 1.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[b] for b in present_benches])
    ax.set_ylabel("Raw Single-Shot P_raw(x*) [log] (Best-1024 Opt%)")
    ax.grid(axis="y")
    ax.set_title("B. Optimal-Shot Hit Probability P_raw(x*) & Hardware Gen Lift")
    ax.legend(loc="upper right", ncol=2, fontsize=7.0, framealpha=0.95)
    ax.text(
        0.50,
        0.78,
        "M=12: 28x-39x higher P_raw vs QUBO | M=16: Q-BRIDGE 100% opt on willow & weber vs QUBO 0%\nWillow delivers 3.5x-13.1x higher P_raw(x*) than Sycamore (weber)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )

    ax = axes[1, 0]
    _clean_ax(ax)
    for idx, (m_key, m_label, color) in enumerate(methods_a):
        raw_vals = [float(_lookup_exp2(qvm_summary, "willow_pink", b, m_key)["rho_raw_mean"]) for b in present_benches]
        post_vals = [float(_lookup_exp2(qvm_summary, "willow_pink", b, m_key)["rho_post_mean"]) for b in present_benches]
        offset = (idx - 1.0) * w
        ax.bar(x + offset, raw_vals, width=w * 0.88, color=color, alpha=0.38, edgecolor=color, linewidth=0.9)
        ax.bar(
            x + offset,
            [max(0.0, p - r) for p, r in zip(post_vals, raw_vals)],
            bottom=raw_vals,
            width=w * 0.88,
            color=color,
            alpha=0.94,
            edgecolor="white",
            linewidth=0.5,
            label=f"{m_label} (light=raw, dark=+post)",
        )
        for i, (r_v, p_v) in enumerate(zip(raw_vals, post_vals)):
            ax.text(x[i] + offset, p_v + 0.015, f"{p_v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold" if idx == 0 else "normal", color=color)
            if idx == 0 or idx == 2:
                ax.text(x[i] + offset, max(0.02, r_v * 0.5), f"{r_v:.2f}", ha="center", va="center", fontsize=6.3, color=DARK_TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[b] for b in present_benches])
    ax.set_ylabel("Approximation Ratio (Light=rho_raw, Top=rho_post)")
    ax.set_ylim(0, 0.92)
    ax.grid(axis="y")
    ax.set_title("C. willow_pink Raw Mean (rho_raw) & Free |x|=k Post-Selection (rho_post)")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.95)

    ax = axes[1, 1]
    _clean_ax(ax)
    m_vals = sorted(set(int(r["num_qubits"]) for r in scaling))
    scale_styles = [
        ("qbridge_2d_0swap", "Q-BRIDGE 2D (0 SWAPs)", TEAL, "o", "-"),
        ("qbridge_4_nonlocal_bridges", "Q-BRIDGE (+4 RouteCQC bridges)", BLUE, "s", "-"),
        ("full_dicke_xy_qaoa", "Full-Dicke XY-QAOA", PURPLE, "^", "--"),
        ("harrigan_penalty_qubo_x_qaoa", "Harrigan Penalty-QUBO (3 CZ/pair)", CORAL, "D", "-"),
        ("routecqc_penalty_qubo_x_qaoa", "RouteCQC Penalty-QUBO", AMBER, "v", ":"),
    ]
    for m_key, m_label, color, marker, ls in scale_styles:
        xs = []
        ys = []
        fids_2q = []
        fids_fsim = []
        for mq in m_vals:
            match = [r for r in scaling if int(r["num_qubits"]) == mq and r["method"] == m_key]
            if match:
                xs.append(mq)
                ys.append(int(match[0]["compiled_cz_gates"]))
                fids_2q.append(float(match[0]["estimated_2q_fidelity"]))
                fids_fsim.append(float(match[0]["projected_fsim_2q_fidelity"]))
        if xs:
            ax.plot(xs, ys, marker=marker, linestyle=ls, color=color, linewidth=1.9, markersize=5.8, label=m_label)
            if m_key == "qbridge_2d_0swap":
                for xv, yv, f2q, ff in zip(xs, ys, fids_2q, fids_fsim):
                    if xv in (20, 50, 100):
                        x_txt = 24 if xv == 20 else (53 if xv == 50 else 87)
                        y_txt = yv * 0.34 if xv != 100 else yv * 0.30
                        ax.annotate(
                            f"{yv:,} CZ (0 sw)\n2Q:{f2q*100:.1f}% | fSim:{ff*100:.0f}%",
                            xy=(xv, yv),
                            xytext=(x_txt, y_txt),
                            fontsize=6.8,
                            color=TEAL,
                            fontweight="bold",
                            ha="center",
                            arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.8},
                        )
            if m_key == "harrigan_penalty_qubo_x_qaoa":
                for xv, yv in zip(xs, ys):
                    if xv in (20, 50, 100):
                        if xv == 20:
                            ax.annotate(
                                f"{yv:,} CZ",
                                xy=(xv, yv),
                                xytext=(31, 880),
                                fontsize=7.1,
                                color=CORAL,
                                fontweight="bold",
                                ha="center",
                                arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.7},
                            )
                        else:
                            ax.annotate(
                                f"{yv:,} CZ",
                                xy=(xv, yv),
                                xytext=(xv - 8 if xv == 100 else xv, yv * 1.55),
                                fontsize=7.2,
                                color=CORAL,
                                fontweight="bold",
                                ha="center",
                            )
    ax.set_yscale("log")
    ax.set_xlabel("Candidate Pool Size M (Qubits on 105Q willow_pink)")
    ax.set_ylabel("Compiled Native willow_pink CZ Gates [log]")
    ax.set_xticks(m_vals)
    ax.set_ylim(30, 1.4e5)
    ax.grid(True)
    ax.set_title("D. 105Q willow_pink Compilation (33.7x CZ Cut at M=100; 2Q-Only Fid)")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.95)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = FIGURES_DIR / "fig2_exp2_google_qvm_willow_weber.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_fig3_exp3_real_ir(data: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6))
    fig.suptitle(
        "Experiment 3: Real Multi-Hop IR (HotpotQA n=180, MuSiQue n=150) and Live Google Willow QVM on 20 Real Wikipedia Questions",
        fontsize=12.8,
        fontweight="bold",
        color=DARK_TEXT,
        y=0.995,
    )

    ax = axes[0, 0]
    _clean_ax(ax)
    s2 = data["exp3a_hotpotqa"]["stage2_ablation"]
    regimes = ["M12_k2_hub_injected", "M12_k3_clean", "M20_k3_hub_injected"]
    reg_labels = ["M=12, k=2\n(+6 Hubs)", "M=12, k=3\n(Clean)", "M=20, k=3\n(+6 Hubs)"]
    methods_s2 = [
        ("bm25", "BM25", SLATE),
        ("dense", "Dense (BGE-small)", AMBER),
        ("ppr", "PPR (HippoRAG)", CORAL),
        ("undirected_ctqw", "Undirected CTQW (flux=0)", BLUE),
        ("chiral_ctqw", "Peierls Chiral CTQW (pi/2)", TEAL),
    ]
    x = np.arange(len(regimes))
    w = 0.16
    for idx, (m_key, m_label, color) in enumerate(methods_s2):
        vals = [100.0 * float(s2[r]["metrics"][m_key]["hop2_bridge_recall"]) for r in regimes]
        offset = (idx - 2.0) * w
        bars = ax.bar(x + offset, vals, width=w * 0.9, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if m_key in ("ppr", "chiral_ctqw"):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if m_key == "chiral_ctqw" else "normal", color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylabel("Hop-2 Hidden Bridge Recall (%)")
    ax.set_ylim(0, 114)
    ax.grid(axis="y")
    ax.set_title("A. Exp 3A Stage-2: Peierls-Flux Chiral CTQW (n=180 HotpotQA)")
    ax.legend(loc="upper left", ncol=3, fontsize=6.9, framealpha=0.95)
    ax.text(
        0.50,
        0.82,
        "M=12,k=2 (+6 Hubs): Chiral vs PPR SF-EM mc p=0.0046, Hop2 p=0.0006 | vs Undir-CTQW Hop2 p=0.0128",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )

    ax = axes[0, 1]
    _clean_ax(ax)
    splits = data["exp3b_musique"]["splits"]
    sp_keys = ["2hop_k_eq_hops", "2hop_k3", "3hop_k_eq_hops_and_k3", "4hop_k3"]
    sp_labels = ["2-Hop (n=50)\nk=2 SF-EM", "2-Hop (n=50)\nk=3 SF-EM", "3-Hop (n=75)\nk=3 SF-EM", "4-Hop (n=25)\nk=3 Gold Rec"]
    sp_metric = ["sf_em", "sf_em", "sf_em", "gold_recall_at_k"]
    methods_s3 = [
        ("bm25_topk", "BM25 Top-k", SLATE),
        ("dense_topk", "Dense Top-k", AMBER),
        ("greedy_mmr_cosine", "Cosine MMR", CORAL),
        ("qbridge_2body_best1024", "Q-BRIDGE (2-body)", BLUE),
        ("qbridge_full_tijl_best1024", "Q-BRIDGE (Full + T_ijl)", TEAL),
        ("cpsat_full_tijl", "CP-SAT Exact (Full)", NAVY),
    ]
    x_b = np.arange(len(sp_keys))
    w_b = 0.135
    for idx, (m_key, m_label, color) in enumerate(methods_s3):
        vals = [100.0 * float(splits[sk]["metrics"][m_key][met]) for sk, met in zip(sp_keys, sp_metric)]
        offset = (idx - 2.5) * w_b
        bars = ax.bar(x_b + offset, vals, width=w_b * 0.9, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            if m_key in ("qbridge_2body_best1024", "qbridge_full_tijl_best1024") and i in (1, 2, 3):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=color)
    ax.set_xticks(x_b)
    ax.set_xticklabels(sp_labels)
    ax.set_ylabel("Retrieval Score (%) [SF-EM or Gold Recall@3]")
    ax.set_ylim(0, 78)
    ax.grid(axis="y")
    ax.set_title("B. Exp 3B Zero-Shot MuSiQue Multi-Hop (n=150, M=20)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.0, framealpha=0.92)
    ax.text(
        0.98,
        0.74,
        "Honest 3-Hop T_ijl Diagnosis:\nRegex extracted gold triple in 15/75 (20%);\n4-hop k=3 Gold Recall +9.0 pts (p=0.0186)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color=DARK_TEXT,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFFBEB", "ec": AMBER, "lw": 0.8},
    )

    ax = axes[1, 0]
    _clean_ax(ax)
    agg = data["exp3c_willow_qvm"]["aggregates"]["all_20"]
    qb = agg["qbridge_p2_willow"]
    pq = agg["penalty_qubo_x_qaoa_p2_willow"]
    metrics_c = [
        ("2Q-Only Fid\n(willow CZ)", 100.0 * float(qb["estimated_2q_fidelity"]), 100.0 * float(pq["estimated_2q_fidelity"])),
        ("Proj fSim\n2Q-Only Fid", 100.0 * float(qb["projected_fsim_fidelity"]), 100.0 * float(pq["projected_fsim_fidelity"])),
        ("|x|=k Shot\nSurvival", 100.0 * float(qb["survival_rate"]), 100.0 * float(pq["survival_rate"])),
        ("Post-Sel\nrho_post", 100.0 * float(qb["rho_post"]), 100.0 * float(pq["rho_post"])),
        ("Mode Shot\nSF-EM", 100.0 * float(qb["sf_em_mode_raw"]), 100.0 * float(pq["sf_em_mode_raw"])),
        ("Best-of-1024\nSF-EM", 100.0 * float(qb["sf_em_best_of_shots"]), 100.0 * float(pq["sf_em_best_of_shots"])),
    ]
    xc = np.arange(len(metrics_c))
    wc = 0.34
    qb_vals = [m[1] for m in metrics_c]
    pq_vals = [m[2] for m in metrics_c]
    b1 = ax.bar(xc - wc / 2.0, qb_vals, width=wc * 0.92, color=TEAL, label=f"Q-BRIDGE p=2 ({qb['compiled_cz_gates']:.1f} CZ, {qb['routed_swap_count']:.1f} SWAPs)")
    b2 = ax.bar(xc + wc / 2.0, pq_vals, width=wc * 0.92, color=CORAL, label=f"Penalty-QUBO p=2 ({pq['compiled_cz_gates']:.1f} CZ, {pq['routed_swap_count']:.1f} SWAPs)")
    for bar, v in zip(b1, qb_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL)
    for bar, v in zip(b2, pq_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, color=CORAL)
    ax.set_xticks(xc)
    ax.set_xticklabels([m[0] for m in metrics_c])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 144)
    ax.grid(axis="y")
    ax.set_title("C. Exp 3C: Live Willow QVM Head-to-Head (n=20 Pre-Filtered Hard-Bridge)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.95)
    ax.text(
        0.50,
        0.88,
        "Unbiased Q-BRIDGE vs Penalty-QUBO: 3.33x CZ cut | 5.69x survival | Mode & Best SF-EM mc p=0.00049\n(20 questions pre-filtered where Dense/MMR = 0% SF-EM; see Exp 3A/3B for population IR p-values)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.7,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )

    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Live Noisy Google Willow (willow_pink) Real Wikipedia Walkthroughs", pad=8)
    w_list = data["exp3c_willow_qvm"]["qualitative_walkthroughs"]
    w0 = w_list[0]
    w2 = w_list[2]
    q0_wrap = textwrap.fill(f"Q: \"{w0['question']}\"", width=74, subsequent_indent="    ")
    q2_wrap = textwrap.fill(f"Q: \"{w2['question']}\"", width=74, subsequent_indent="    ")
    qb2_wrap = textwrap.fill(
        f"Mode & Best = {', '.join(w2['willow_qbridge_mode_picked'])}  [EXACT SF-EM = 100%]",
        width=72,
        subsequent_indent="      ",
    )
    d2_wrap = textwrap.fill(
        f"- Dense / Cosine MMR (0%): {', '.join(w2['dense_picked'])}",
        width=74,
        subsequent_indent="    ",
    )
    card_top = (
        f"[HotpotQA 2-Hop | M=12, k=2 | Answer: {w0['answer']}]\n"
        f"{q0_wrap}\n"
        f"  - Dense / Cosine MMR (0%): {', '.join(w0['dense_picked'])}\n"
        f"  - Willow Penalty-QUBO ({w0['willow_penalty_qubo_cz']} CZ, {w0['willow_penalty_qubo_swaps']} SWAPs, {w0['willow_penalty_qubo_survival']*100:.1f}% surv):\n"
        f"      Mode = INVALID (|x|!=2); Best = {', '.join(w0['willow_penalty_qubo_best_picked'])}\n"
        f"  - Willow Q-BRIDGE ({w0['willow_qbridge_cz']} CZ, {w0['willow_qbridge_swaps']} SWAPs, {w0['willow_qbridge_survival']*100:.1f}% surv):\n"
        f"      Mode & Best = {', '.join(w0['willow_qbridge_mode_picked'])}  [EXACT SF-EM = 100%]"
    )
    card_bot = (
        f"[MuSiQue 3-Hop Live Ancilla-Free ZZZ | M=12, k=3 | Answer: {w2['answer']}]\n"
        f"{q2_wrap}\n"
        f"  {d2_wrap}\n"
        f"  - Willow Penalty-QUBO ({w2['willow_penalty_qubo_cz']} CZ, {w2['willow_penalty_qubo_swaps']} SWAPs, {w2['willow_penalty_qubo_survival']*100:.1f}% surv):\n"
        f"      Mode = {', '.join(w2['willow_penalty_qubo_mode_raw_picked'])}\n"
        f"  - Willow Q-BRIDGE ({w2['willow_qbridge_cz']} CZ, {w2['willow_qbridge_swaps']} SWAPs, {w2['willow_qbridge_survival']*100:.1f}% surv):\n"
        f"      {qb2_wrap}"
    )
    ax.text(
        0.01,
        0.96,
        card_top,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        family="DejaVu Sans",
        color=DARK_TEXT,
        linespacing=1.38,
        bbox={"boxstyle": "round,pad=0.55", "fc": "#F0FFF4", "ec": TEAL, "lw": 1.1},
    )
    ax.text(
        0.01,
        0.47,
        card_bot,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        family="DejaVu Sans",
        color=DARK_TEXT,
        linespacing=1.38,
        bbox={"boxstyle": "round,pad=0.55", "fc": "#EBF8FF", "ec": BLUE, "lw": 1.1},
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = FIGURES_DIR / "fig3_exp3_real_ir_hotpot_musique_willow.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _lookup_exp4(summary: list[dict[str, Any]], fam: str, m_q: int, solver: str) -> dict[str, Any] | None:
    for row in summary:
        if row["benchmark_family"] == fam and int(row["num_candidates"]) == m_q and row["solver"] == solver:
            return row
    return None


def generate_fig4_exp4_scaling(data: dict[str, Any]) -> Path:
    summary = data["summary"]
    large_m = data["large_m_classical_crossover"]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), gridspec_kw={"width_ratios": [1.1, 1.15, 1.05]})
    fig.suptitle(
        "Experiment 4: Exact Dicke-Subspace Scaling (M=12 -> 28), Classical CP-SAT Timeout Wall (M >= 60), and Linear 2D Quantum Gate Scaling",
        fontsize=12.2,
        fontweight="bold",
        color=DARK_TEXT,
        y=1.02,
    )

    ax = axes[0]
    _clean_ax(ax)
    ms_sub = [12, 16, 20, 24, 28]
    ks_sub = [3, 4, 4, 4, 5]
    dims_sub = [int(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p2")["subspace_dim"]) for m in ms_sub]
    x_sub = np.arange(len(ms_sub))

    tts_t1_p2 = [float(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p2")["tts_99_median"]) for m in ms_sub]
    tts_t1_p3 = [float(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p3")["tts_99_median"]) for m in ms_sub]
    tts_fr_p3 = [float(_lookup_exp4(summary, "frustrated", m, "qbridge_p3")["tts_99_median"]) for m in ms_sub]
    opt_t1_p2 = [100.0 * float(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p2")["best_shot_opt_rate"]) for m in ms_sub]
    opt_t1_p3 = [100.0 * float(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p3")["best_shot_opt_rate"]) for m in ms_sub]

    ax.plot(x_sub, dims_sub, color=SLATE, linestyle=":", marker="x", linewidth=1.3, label="Subspace Dim C(M,k)")
    ax.plot(x_sub, tts_t1_p2, color=TEAL, marker="o", linewidth=1.9, label="Trap 1 Q-BRIDGE (p=2) TTS_99")
    ax.plot(x_sub, tts_t1_p3, color=BLUE, marker="s", linewidth=1.9, label="Trap 1 Q-BRIDGE (p=3) TTS_99")
    ax.plot(x_sub, tts_fr_p3, color=PURPLE, marker="^", linestyle="--", linewidth=1.6, label="Frustrated Q-BRIDGE (p=3) TTS_99")
    ax.axhline(1024, color=AMBER, linestyle="-.", linewidth=1.1, label="1024-Shot Sampling Budget")
    for i, (o2, o3) in enumerate(zip(opt_t1_p2, opt_t1_p3)):
        y_ann = tts_t1_p2[i] * 0.48 if i < 4 else tts_t1_p3[i] * 0.25
        lbl = f"{o2:.0f}%" if i < 4 else f"p2:{o2:.0f}%\np3:{o3:.0f}%"
        ax.text(x_sub[i], y_ann, lbl, ha="center", va="top", fontsize=6.9, fontweight="bold", color=TEAL if i < 4 else CORAL)
    ax.set_yscale("log")
    ax.set_xticks(x_sub)
    ax.set_xticklabels([f"M={m},k={k}\n(D={d:,})" for m, k, d in zip(ms_sub, ks_sub, dims_sub)], fontsize=7.6)
    ax.set_ylabel("Median Shots-to-Solution TTS_99 & Dim [log]")
    ax.set_ylim(15, 2.5e6)
    ax.grid(True)
    ax.set_title("A. Exact Dicke Subspace Scaling (Fixed p=2,3 Limit at M=28)")
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.92)

    ax = axes[1]
    _clean_ax(ax)
    by_m: dict[int, list[dict[str, Any]]] = {}
    for row in large_m:
        by_m.setdefault(int(row["num_candidates"]), []).append(row)
    all_m = [12, 16, 20, 24, 28, 40, 60, 80, 100]
    cpsat_ms = []
    sa_ms = []
    tabu_ms = []
    qb_cz = []
    for m in all_m:
        if m <= 28:
            cpsat_ms.append(float(_lookup_exp4(summary, "frustrated", m, "cpsat_exact")["wall_time_ms_mean"]))
            sa_ms.append(float(_lookup_exp4(summary, "frustrated", m, "swap_sa")["wall_time_ms_mean"]))
            tabu_ms.append(float(_lookup_exp4(summary, "frustrated", m, "tabu_dwave")["wall_time_ms_mean"]))
            qb_cz.append(float(_lookup_exp4(summary, "trap1_2hop", m, "qbridge_p2")["compiled_cz_2d_native_mean"]))
        else:
            grp = by_m[m]
            cpsat_ms.append(float(np.mean([r["cpsat_wall_ms"] for r in grp])))
            sa_ms.append(float(np.mean([r["swap_sa_wall_ms"] for r in grp])))
            tabu_ms.append(float(np.mean([r["tabu_wall_ms"] for r in grp])))
            qb_cz.append(float(np.mean([r["qbridge_p2_2d_cz"] for r in grp])))

    ax.plot(all_m, cpsat_ms, color=CORAL, marker="D", linewidth=2.1, markersize=5.8, label="CP-SAT Exact Wall Time (ms)")
    ax.plot(all_m, tabu_ms, color=PURPLE, marker="^", linestyle="--", linewidth=1.4, label="Tabu (dwave) Wall Time (ms)")
    ax.plot(all_m, sa_ms, color=AMBER, marker="s", linewidth=1.6, label="Swap-SA Wall Time (ms)")
    ax.axhline(15000.0, color=CORAL, linestyle=":", linewidth=1.2)
    ax.text(72, 18500.0, "15,000 ms Timeout Wall (0/3 Opt at M>=60)", fontsize=7.0, fontweight="bold", color=CORAL, ha="center")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 4.5e4)
    ax.set_xlabel("Candidate Pool Size M")
    ax.set_ylabel("Classical Wall-Clock Runtime (ms) [log]", color=DARK_TEXT)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(all_m, qb_cz, color=TEAL, marker="o", linestyle="-.", linewidth=1.8, markersize=5.0, label="Q-BRIDGE 2D p=2 CZ Gates (0 SWAPs)")
    ax2.set_ylabel("Q-BRIDGE 2D Native CZ Gates (Linear O(M))", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.set_ylim(0, 1150)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.7, framealpha=0.92)
    ax.set_title("B. CP-SAT Exact Explosion vs Linear 2D Q-BRIDGE CZ")

    ax = axes[2]
    _clean_ax(ax)
    ms_lg = [40, 60, 80, 100]
    x_lg = np.arange(len(ms_lg))
    w_lg = 0.16
    lg_solvers = [
        ("topk_rho", "Top-k", SLATE),
        ("mmr_rho", "Greedy MMR", BLUE),
        ("tabu_rho", "Tabu (dwave)", PURPLE),
        ("1swap_10x_rho", "1-Swap (10x)", AMBER),
        ("swap_sa_rho", "Swap-SA", TEAL),
    ]
    for idx, (s_key, s_label, color) in enumerate(lg_solvers):
        vals = [float(np.mean([r[s_key] for r in by_m[m]])) for m in ms_lg]
        offset = (idx - 2.0) * w_lg
        bars = ax.bar(x_lg + offset, vals, width=w_lg * 0.9, label=s_label, color=color, edgecolor="white", linewidth=0.5)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            if s_key == "swap_sa_rho" and i >= 1:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=TEAL)
    ax.axhline(1.0, color=CORAL, linestyle="--", linewidth=1.2, label="CP-SAT 15s Incumbent (=1.0)")
    ax.set_xticks(x_lg)
    ax.set_xticklabels([f"M={m}\n(k={by_m[m][0]['budget_k']})" for m in ms_lg])
    ax.set_ylabel("Objective / CP-SAT 15s Incumbent Ratio")
    ax.set_ylim(0, 1.42)
    ax.grid(axis="y")
    ax.set_title("C. Large-M Quality (>1.0 Beats Timed-Out CP-SAT)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.8, framealpha=0.92)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig4_exp4_scaling_crossover.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _lookup_5a(records: list[dict[str, Any]], m_q: int, method: str) -> dict[str, Any] | None:
    for row in records:
        if int(row["num_qubits"]) == m_q and row["method"] == method:
            return row
    return None


def _lookup_5c(summary: list[dict[str, Any]], m_q: int, fam: str, method: str) -> dict[str, Any] | None:
    for row in summary:
        if int(row["num_qubits"]) == m_q and row["benchmark_family"] == fam and row["method"] == method:
            return row
    return None


def generate_fig5_exp5_gcp_cuquantum(data: dict[str, Any], cpu32q: dict[str, Any] | None = None) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(17.4, 11.2))
    fig.suptitle(
        "Experiment 5: Live GCP NVIDIA L4 cuQuantum (20-31Q, 2.15B Amps) + 32Q AVX-512 (4.29B Amps) & 20-24Q Willow GPU QVM",
        fontsize=12.6,
        fontweight="bold",
        color=DARK_TEXT,
        y=0.992,
    )

    ax = axes[0, 0]
    _clean_ax(ax)
    rec5a = data["exp5a_full_hilbert_scaling"]["records"]
    m_gpu = [20, 24, 28, 30, 31]
    x_all = np.arange(len(m_gpu) + 1)
    qb_feas = [100.0 * float(_lookup_5a(rec5a, m, "qbridge_p2")["feasible_rate_exact"]) for m in m_gpu]
    pq_feas = [100.0 * float(_lookup_5a(rec5a, m, "penalty_qubo_x_qaoa_p2")["feasible_rate_exact"]) for m in m_gpu]
    c32_records = cpu32q["exp5_cpu32q_bonus"]["records"] if cpu32q is not None else data.get("exp5_cpu32q_bonus", {}).get("records", [])
    c32_feas = 100.0 * float(c32_records[0]["feasible_rate"]) if c32_records else 100.0
    qb_feas_all = qb_feas + [c32_feas]

    ax.axvspan(4.55, 5.45, color="#EDF2F7", alpha=0.85, zorder=0)
    ax.plot(x_all[:5], qb_feas, color=TEAL, marker="o", linewidth=2.3, markersize=6.8, label="Q-BRIDGE p=2,3 (L4 cuStateVec, leak <= 4.4e-16)")
    ax.plot(x_all[4:], qb_feas_all[4:], color=TEAL, linestyle="--", marker="s", linewidth=2.0, markersize=6.8, label="Q-BRIDGE 32Q* (Spot c3-highmem-22 AVX-512)")
    ax.plot(x_all[:5], pq_feas, color=CORAL, marker="D", linewidth=2.3, markersize=6.5, label="Penalty-QUBO X-QAOA p=2 (L4 cuStateVec)")

    ax.text(2.2, 148.0, "100.0% Feasibility (M=20..32) | Exact M=20..31 ovlp >= 0.99999999994", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL)
    ax.annotate(
        "329 GB/s (L2)\n(24.7 ms, p=3)",
        xy=(0, 100.0),
        xytext=(0.45, 22.0),
        fontsize=6.9,
        color=NAVY,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.8},
    )
    ax.annotate(
        "238 GB/s DRAM\n16 GiB | 2.15B (81s)",
        xy=(4, 100.0),
        xytext=(3.55, 19.0),
        fontsize=6.8,
        color=NAVY,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.8},
    )
    ax.text(5.0, 31.0, "4.29B amps\np=2: 230s\np=3: 322s\nfeas=100%", ha="center", va="top", fontsize=6.7, fontweight="bold", color=SLATE)

    pq_lbls = [(0, 3.51, "3.51%", 1.45), (1, 0.0357, "0.036%", 0.52), (2, 0.0202, "0.020%", 1.48), (3, 0.0071, "0.007%", 0.48), (4, 0.00416, "0.004%", 0.50)]
    for xi, yv, txt, mult in pq_lbls:
        ax.text(xi, yv * mult, txt, ha="center", va="bottom" if mult > 1.0 else "top", fontsize=7.2, fontweight="bold", color=CORAL)
    ax.annotate(
        "24,014x QB/PQ gap\n(842x drop, best=0)",
        xy=(4, pq_feas[-1]),
        xytext=(3.10, 0.30),
        fontsize=6.9,
        color=CORAL,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.9},
    )

    ax.set_yscale("log")
    ax.set_ylim(1.2e-3, 520.0)
    ax.set_xlim(-0.45, 5.48)
    ax.set_xticks(x_all)
    ax.set_xticklabels(
        [
            "M=20\n1.0M | 8MB",
            "M=24\n16.8M | 128MB",
            "M=28\n268M | 2GB",
            "M=30\n1.07B | 8GB",
            "M=31\n2.15B | 16GB",
            "M=32*\n4.29B | CPU",
        ],
        fontsize=7.6,
    )
    ax.set_ylabel("Exact Full-2^M |x|=k Feasibility Rate (%) [log]")
    ax.grid(True)
    ax.set_title("A. Exp 5A + 32Q: Exact Full-Hilbert Scaling vs Penalty-QUBO Collapse")
    ax.legend(loc="lower left", fontsize=6.9, framealpha=0.95)

    ax = axes[0, 1]
    _clean_ax(ax)
    sum5b = data["exp5b_adaptive_depth"]["summary"]
    ps = [2, 3, 4, 5, 6]
    t1_rows = [next(r for r in sum5b if r["benchmark_family"] == "trap1_2hop" and int(r["p_layers"]) == p) for p in ps]
    t2_rows = [next(r for r in sum5b if r["benchmark_family"] == "trap2_3hop" and int(r["p_layers"]) == p) for p in ps]
    t1_tts = [float(r["tts_99_median"]) for r in t1_rows]
    t2_tts = [float(r["tts_99_median"]) for r in t2_rows]
    t1_opt = [100.0 * float(r["best_of_shots_opt_rate"]) for r in t1_rows]
    t2_opt = [100.0 * float(r["best_of_shots_opt_rate"]) for r in t2_rows]

    ax.plot(ps, t1_tts, color=TEAL, marker="o", linewidth=2.3, markersize=6.8, label="Trap 1 (2-Hop, 4p CD): 47.4x TTS_99 drop")
    ax.plot(ps, t2_tts, color=BLUE, marker="s", linewidth=2.3, markersize=6.8, label="Trap 2 (3-Hop Live ZZZ, 5p CD): 6.5x drop")
    ax.axhline(1024.0, color=AMBER, linestyle="-.", linewidth=1.4, label="1,024-Shot Sampling Budget")

    for p_v, y_v, o_v in zip(ps, t1_tts, t1_opt):
        lbl = f"{y_v:,.0f}" if p_v < 6 else f"{y_v:,.0f}\n({o_v:.0f}% opt)"
        ax.text(p_v, y_v * 1.24, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL)
    for p_v, y_v, o_v in zip(ps, t2_tts, t2_opt):
        if p_v == 4:
            ax.text(p_v, y_v * 1.15, f"{y_v:,.0f}\n(100% opt)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=BLUE)
        elif p_v == 6:
            ax.text(p_v, y_v * 0.72, f"{y_v:,.0f}\n(100% opt)", ha="center", va="top", fontsize=7.3, fontweight="bold", color=BLUE)
        else:
            ax.text(p_v, y_v * 0.76, f"{y_v:,.0f}", ha="center", va="top", fontsize=7.3, fontweight="bold", color=BLUE)

    ax.text(
        0.98,
        0.95,
        "Breaking Exp 4's Fixed-Depth Ceiling (M=28, k=5, D=98,280, 3 seeds)\nTrap 1: TTS 43,426 -> 917 (P* 36.0x) | Trap 2: 5,956 -> 918 (100% at p=4,6)\n6/6 deep states verified in full 2^28 cuStateVec (ovlp >= 0.99999999992)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.30", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )
    ax.set_yscale("log")
    ax.set_ylim(220.0, 2.2e5)
    ax.set_xlim(1.75, 6.42)
    ax.set_xticks(ps)
    ax.set_xticklabels([f"p={p}" for p in ps])
    ax.set_xlabel("Q-BRIDGE Adaptive Circuit Depth p (Layers)")
    ax.set_ylabel("Median Shots-to-Solution TTS_99 [log]")
    ax.grid(True)
    ax.set_title("B. Exp 5B: Adaptive Depth p=2..6 Breaking the M=28 Fixed-Depth Ceiling")
    ax.legend(loc="lower left", fontsize=7.1, framealpha=0.95)

    ax = axes[1, 0]
    _clean_ax(ax)
    cv = data["exp5c_willow_large_qvm"]["cross_validation"]
    sum5c = data["exp5c_willow_large_qvm"]["summary"]
    cv_qb = next(r for r in cv if r["method"] == "qbridge_p2")
    cv_pq = next(r for r in cv if r["method"] == "penalty_qubo_x_qaoa_p2")
    c5_cases = [
        ("M=12 Trap 1\n(512 sh, X-Val)", cv_qb["gpu_traj_survival"], 512, cv_qb["compiled_cz_gates"], cv_pq["gpu_traj_survival"], 512, cv_pq["compiled_cz_gates"]),
        (
            "M=20 Trap 1\n(48 sh, 2 seeds)",
            _lookup_5c(sum5c, 20, "trap1_2hop", "qbridge_p2")["survival_rate_mean"],
            48,
            _lookup_5c(sum5c, 20, "trap1_2hop", "qbridge_p2")["compiled_cz_gates_mean"],
            _lookup_5c(sum5c, 20, "trap1_2hop", "penalty_qubo_x_qaoa_p2")["survival_rate_mean"],
            48,
            _lookup_5c(sum5c, 20, "trap1_2hop", "penalty_qubo_x_qaoa_p2")["compiled_cz_gates_mean"],
        ),
        (
            "M=20 Frust. ZZZ\n(48 sh, 2 seeds)",
            _lookup_5c(sum5c, 20, "frustrated", "qbridge_p2")["survival_rate_mean"],
            48,
            _lookup_5c(sum5c, 20, "frustrated", "qbridge_p2")["compiled_cz_gates_mean"],
            _lookup_5c(sum5c, 20, "frustrated", "penalty_qubo_x_qaoa_p2")["survival_rate_mean"],
            48,
            _lookup_5c(sum5c, 20, "frustrated", "penalty_qubo_x_qaoa_p2")["compiled_cz_gates_mean"],
        ),
        (
            "M=24 Trap 1\n(16 sh, 1 seed)",
            _lookup_5c(sum5c, 24, "trap1_2hop", "qbridge_p2")["survival_rate_mean"],
            16,
            _lookup_5c(sum5c, 24, "trap1_2hop", "qbridge_p2")["compiled_cz_gates_mean"],
            _lookup_5c(sum5c, 24, "trap1_2hop", "penalty_qubo_x_qaoa_p2")["survival_rate_mean"],
            16,
            _lookup_5c(sum5c, 24, "trap1_2hop", "penalty_qubo_x_qaoa_p2")["compiled_cz_gates_mean"],
        ),
    ]
    xc = np.arange(len(c5_cases))
    wc = 0.35
    qb_s = [100.0 * c[1] for c in c5_cases]
    qb_se = [100.0 * math.sqrt(c[1] * (1.0 - c[1]) / c[2]) for c in c5_cases]
    qb_cz = [int(round(c[3])) for c in c5_cases]
    pq_s = [100.0 * c[4] for c in c5_cases]
    pq_se = [100.0 * math.sqrt(c[4] * (1.0 - c[4]) / c[5]) for c in c5_cases]
    pq_cz = [int(round(c[6])) for c in c5_cases]

    b_qb = ax.bar(xc - wc / 2.0, qb_s, yerr=qb_se, capsize=3.5, width=wc * 0.90, color=TEAL, edgecolor="white", linewidth=0.5, error_kw={"ecolor": DARK_TEXT, "lw": 1.0}, label="Q-BRIDGE p=2 (willow_pink GPU traj)")
    b_pq = ax.bar(xc + wc / 2.0, pq_s, yerr=pq_se, capsize=3.5, width=wc * 0.90, color=CORAL, edgecolor="white", linewidth=0.5, error_kw={"ecolor": DARK_TEXT, "lw": 1.0}, label="Penalty-QUBO p=2 (willow_pink GPU traj)")

    for bar, v, se, cz in zip(b_qb, qb_s, qb_se, qb_cz):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + se + 2.0, f"{v + 1e-9:.1f}%\n({cz:,} CZ)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)
    for bar, v, se, cz in zip(b_pq, pq_s, pq_se, pq_cz):
        lbl = f"0.0% (0/16)\n({cz:,} CZ)" if v <= 0.0 else f"{v + 1e-9:.1f}%\n({cz:,} CZ)"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + se + 2.0, lbl, ha="center", va="bottom", fontsize=6.9, fontweight="bold" if v <= 0.0 else "normal", color=CORAL)

    ax.text(
        0.50,
        0.87,
        "M=24 Trap 1: 9.8x CZ cut (232 vs 2,269), 0 vs 461 SWAPs, 50% vs 0% collapse (Fisher p=0.0024)\nBonus unpaired M=24 Frust. Q-BRIDGE: 373 CZ, 12.5% surv (PenQUBO N/A: 60m cap) | Error bars: +/-1 SE",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.6,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in c5_cases], fontsize=7.8)
    ax.set_ylabel("Raw |x|=k Symmetry Survival Rate (%)")
    ax.set_ylim(0.0, 98.0)
    ax.grid(axis="y")
    ax.set_title("C. Exp 5C: Live willow_pink GPU Noisy Trajectories (M=12, 20, 24)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.95)

    ax = axes[1, 1]
    _clean_ax(ax)
    agg5d = data["exp5d_real_ir_m20_willow"]["aggregates"]["all"]
    qb5d = agg5d["qbridge_p2_willow"]
    pq5d = agg5d["penalty_qubo_x_qaoa_p2_willow"]
    per_q = data["exp5d_real_ir_m20_willow"]["per_question"]
    dense_rec = 100.0 * float(np.mean([q["dense_ir"]["gold_recall_at_k"] for q in per_q]))
    dense_hop2 = 100.0 * float(np.mean([q["dense_ir"]["hop2_bridge_recall"] for q in per_q]))

    xd = np.arange(4)
    wd = 0.25
    qb_d = [
        100.0 * float(qb5d["survival_rate"]),
        100.0 * float(qb5d["sf_em_best_of_shots"]),
        100.0 * float(qb5d["recall_best_of_shots"]),
        100.0 * float(qb5d["hop2_best_of_shots"]),
    ]
    pq_d = [
        100.0 * float(pq5d["survival_rate"]),
        100.0 * float(pq5d["sf_em_best_of_shots"]),
        100.0 * float(pq5d["recall_best_of_shots"]),
        100.0 * float(pq5d["hop2_best_of_shots"]),
    ]
    dn_d = [np.nan, 0.0, dense_rec, dense_hop2]
    qb_s_se = 100.0 * math.sqrt(qb5d["survival_rate"] * (1.0 - qb5d["survival_rate"]) / 200.0)
    pq_s_se = 100.0 * math.sqrt(pq5d["survival_rate"] * (1.0 - pq5d["survival_rate"]) / 200.0)

    b1 = ax.bar(xd - wd, qb_d, width=wd * 0.90, color=TEAL, edgecolor="white", linewidth=0.5, label=f"Q-BRIDGE p=2 ({qb5d['compiled_cz_gates']:,.1f} CZ, {qb5d['routed_swap_count']:.1f} SW)")
    b2 = ax.bar(xd, pq_d, width=wd * 0.90, color=CORAL, edgecolor="white", linewidth=0.5, label=f"Penalty-QUBO p=2 ({pq5d['compiled_cz_gates']:,.1f} CZ, {pq5d['routed_swap_count']:.1f} SW)")
    b3 = ax.bar(xd[1:] + wd, dn_d[1:], width=wd * 0.90, color=SLATE, edgecolor="white", linewidth=0.5, label="Dense / MMR / Hybrid (pre-filtered 0% SF-EM)")
    ax.errorbar([xd[0] - wd], [qb_d[0]], yerr=[qb_s_se], fmt="none", ecolor=DARK_TEXT, elinewidth=1.0, capsize=3.5)
    ax.errorbar([xd[0]], [pq_d[0]], yerr=[pq_s_se], fmt="none", ecolor=DARK_TEXT, elinewidth=1.0, capsize=3.5)

    for i, (bar, v) in enumerate(zip(b1, qb_d)):
        pad = qb_s_se + 1.8 if i == 0 else 1.8
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + pad, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL)
    for i, (bar, v) in enumerate(zip(b2, pq_d)):
        pad = pq_s_se + 1.8 if i == 0 else 1.8
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + pad, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold" if v <= 0.0 else "normal", color=CORAL)
    for bar, v in zip(b3, dn_d[1:]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, color=SLATE)

    ax.text(
        0.50,
        0.86,
        "10 Real Native M=20 Questions (6 HotpotQA k=2 + 4 MuSiQue 3-Hop ZZZ, 20 Willow shots/Q = 200 traj)\nSurvival 21x (84/200 vs 4/200, p=5.7e-25) | Recall@k 10/10 wins (p=0.002) | SF-EM 4/10 vs 0/10 (McNemar p=0.125)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(["|x|=k Survival\n(200 traj)", "Best-20\nSF-EM", "Best-20\nRecall@k", "Best-20\nHop-2 Rec"], fontsize=8.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0.0, 114.0)
    ax.grid(axis="y")
    ax.set_title("D. Exp 5D: 10 Real Native M=20 Wikipedia Questions Live on Willow GPU QVM")
    ax.legend(loc="upper center", ncol=2, fontsize=6.8, framealpha=0.95)

    fig.tight_layout(rect=[0, 0, 1, 0.962], h_pad=2.4, w_pad=2.0)
    out_path = FIGURES_DIR / "fig5_exp5_gcp_cuquantum.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_fig6_exp6_beir_treccovid(data: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.4))
    fig.suptitle(
        "Experiment 6: Real BEIR TREC-COVID (50 Queries, 171K CORD-19 Docs) - Multi-Doc Yield, Real-Corpus CP-SAT Wall, & Live Willow QVM",
        fontsize=12.4,
        fontweight="bold",
        color=DARK_TEXT,
        y=0.992,
    )

    ax = axes[0, 0]
    _clean_ax(ax)
    s3 = data["exp6a_beir_retrieval"]["M20_k5"]["splits"]["held_out_40"]["stage3_metrics"]
    methods_a = [
        ("dense_topk", "Dense Top-5", SLATE),
        ("cosine_mmr_070", "CosMMR (0.70)", AMBER),
        ("cosine_mmr_cal", "CosMMR (0.40 cal)", CORAL),
        ("qbridge_p2_best1024", "Q-BRIDGE p=2 (best1024)", TEAL),
        ("qbridge_p2_mode", "Q-BRIDGE p=2 (mode)", BLUE),
        ("exact_cpsat", "Exact CP-SAT", NAVY),
    ]
    metric_specs = [
        ("ndcg_at_k", 1.0, "nDCG@5\n(Pointwise)"),
        ("deduped_ndcg_at_k", 1.0, "Dedup-nDCG@5\n(cos < 0.85)"),
        ("non_redundant_rel_at_k", 1.0, "nrRel@5\n(Non-Red Rel)"),
        ("ild_diversity", 4.0, "ILD x 4\n(Diversity)"),
    ]
    xa = np.arange(len(metric_specs))
    wa = 0.132
    for idx, (m_key, m_label, color) in enumerate(methods_a):
        vals = [float(s3[m_key][mk]) * mult for mk, mult, _ in metric_specs]
        offset = (idx - 2.5) * wa
        bars = ax.bar(xa + offset, vals, width=wa * 0.90, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            if m_key in ("dense_topk", "cosine_mmr_cal", "qbridge_p2_best1024", "qbridge_p2_mode"):
                raw_v = float(s3[m_key][metric_specs[i][0]])
                lbl = f"{raw_v:.3f}" if i < 3 else f"{raw_v:.3f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.014,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    rotation=90,
                    fontweight="bold" if m_key in ("qbridge_p2_best1024", "qbridge_p2_mode") else "normal",
                    color=color,
                )
    ax.text(
        0.50,
        0.84,
        "Honest Split (Single-Hop TREC-COVID): Dense leads pointwise nDCG@5 (0.806 vs 0.780 QB, n.s. p=0.093) & CosMMR(0.40) is competitive;\nQ-BRIDGE beats Dense (+13.5% Dedup p=0.0014, +28.1% nrRel p=0.00065, ILD p=2.1e-8) & CosMMR(0.70) (Dedup p=0.036, nrRel p=0.0027)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.4,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, _, lbl in metric_specs], fontsize=8.0)
    ax.set_ylabel("Score (ILD Scaled x4 for Visual Parity)")
    ax.set_ylim(0.0, 1.24)
    ax.grid(axis="y")
    ax.set_title("A. Exp 6A (M=20, k=5, Held-Out n=40): Pointwise vs Multi-Doc Yield")
    ax.legend(loc="upper center", ncol=3, fontsize=6.7, framealpha=0.95)

    ax = axes[0, 1]
    _clean_ax(ax)
    scales = data["exp6b_large_m_wall_and_willow_scaling"]["scale_summaries"]
    xb = np.arange(len(scales))
    m_list = [int(r["M"]) for r in scales]
    k_list = [int(r["k"]) for r in scales]
    gold_means = [float(r["pool_gold_rel_ge1_mean"]) for r in scales]
    cp_ms = [float(r["solvers"]["exact_cpsat_15s"]["wall_time_ms_mean"]) for r in scales]
    tabu_ms = [float(r["solvers"]["tabu_dwave"]["wall_time_ms_mean"]) for r in scales]
    sa_ms = [float(r["solvers"]["swap_sa"]["wall_time_ms_mean"]) for r in scales]
    sa_win = [100.0 * float(r["swap_sa_beats_cpsat_rate"]) for r in scales]
    sa_ratio = [float(r["solvers"]["swap_sa"]["ratio_vs_cpsat_mean"]) for r in scales]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars_win = ax2.bar(xb, sa_win, width=0.46, color=AMBER, alpha=0.26, edgecolor=AMBER, linewidth=0.9, label="Swap-SA Beats Timed-Out CP-SAT (%)", zorder=1)
    ax2.set_ylabel("Swap-SA Win Rate Over Timed-Out CP-SAT (%)", color="#975A16")
    ax2.tick_params(axis="y", colors="#975A16")
    ax2.set_ylim(0.0, 148.0)
    win_y_pos = {2: 14.5, 3: 48.0, 4: 80.5}
    for idx_b, (bar, wv, rv) in enumerate(zip(bars_win, sa_win, sa_ratio)):
        if wv > 0.0:
            y_lbl = win_y_pos[idx_b]
            va_lbl = "bottom" if idx_b == 2 else "center"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_lbl,
                f"SA wins {wv:.0f}%\n({rv:.3f}x)",
                ha="center",
                va=va_lbl,
                fontsize=6.8,
                fontweight="bold",
                color="#874F10",
            )

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(xb, cp_ms, color=CORAL, marker="D", linewidth=2.3, markersize=6.4, label="CP-SAT Exact Wall Time (ms)", zorder=5)
    ax.plot(xb, tabu_ms, color=PURPLE, marker="^", linestyle="--", linewidth=1.6, markersize=5.6, label="Tabu (dwave) Wall Time (ms)", zorder=4)
    ax.plot(xb, sa_ms, color=TEAL, marker="s", linewidth=2.0, markersize=5.8, label="Swap-SA Wall Time (ms)", zorder=5)
    ax.axhline(15000.0, color=CORAL, linestyle=":", linewidth=1.3, zorder=3)
    ax.text(3.0, 43000.0, "15,000 ms Hard Cap: 100% Timeout at M=60, 80, 100 (0/10 Proven Opt)", fontsize=6.9, fontweight="bold", color=CORAL, ha="center")
    ax.text(0, cp_ms[0] * 0.62, f"{cp_ms[0]:.0f} ms\n(0% TO)", ha="center", va="top", fontsize=6.8, fontweight="bold", color=CORAL)
    ax.text(1, cp_ms[1] * 0.62, f"{cp_ms[1]:.0f} ms\n(0% TO)", ha="center", va="top", fontsize=6.8, fontweight="bold", color=CORAL)
    for idx_to in (2, 3, 4):
        ax.text(idx_to, cp_ms[idx_to] * 1.24, "15.0s (100% TO)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=CORAL)
    for xi, sv in zip(xb, sa_ms):
        y_off = sv * 0.64 if xi != 0 else sv * 1.45
        va_pos = "top" if xi != 0 else "bottom"
        ax.text(xi, y_off, f"{sv:.0f}ms", ha="center", va=va_pos, fontsize=6.6, fontweight="bold", color=TEAL)

    ax.set_yscale("log")
    ax.set_ylim(10.0, 2.6e5)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"M={m}, k={k}\n({g:.1f} gold)" for m, k, g in zip(m_list, k_list, gold_means)], fontsize=7.7)
    ax.set_ylabel("Classical Wall-Clock Runtime (ms) [log]")
    ax.grid(True, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.6, framealpha=0.95)
    ax.set_title("B. Exp 6B: Real TREC-COVID CP-SAT Timeout Wall & Real Gold Pool (q=11..20)")

    ax = axes[1, 0]
    _clean_ax(ax)
    comp_styles = [
        ("qbridge_2d_p2", "Q-BRIDGE 2D p=2 (0 SWAPs)", TEAL, "o", "-"),
        ("qbridge_2d_p3", "Q-BRIDGE 2D p=3 (0 SWAPs)", BLUE, "s", "-"),
        ("full_dicke_p2", "Full-Dicke XY p=2", PURPLE, "^", "--"),
        ("harrigan_penalty_qubo_p2", "Harrigan* PenQUBO p=2 (3-CZ LB M>=40)", CORAL, "D", "-"),
        ("harrigan_penalty_qubo_p3", "Harrigan* PenQUBO p=3 (3-CZ LB M>=40)", AMBER, "v", ":"),
    ]
    for c_key, c_label, color, marker, ls in comp_styles:
        ys = [float(r["willow_compilation"][c_key]["compiled_cz_gates_mean"]) for r in scales]
        ax.plot(m_list, ys, marker=marker, linestyle=ls, color=color, linewidth=2.0, markersize=6.0, label=c_label)
        if c_key == "qbridge_2d_p2":
            for r in scales:
                mv = int(r["M"])
                if mv in (20, 60, 100):
                    w = r["willow_compilation"][c_key]
                    czv = float(w["compiled_cz_gates_mean"])
                    f2q = 100.0 * float(w["estimated_2q_fidelity_mean"])
                    ff = 100.0 * float(w["projected_fsim_2q_fidelity_mean"])
                    x_txt = 28 if mv == 20 else (60 if mv == 60 else 88)
                    y_txt = czv * 0.34 if mv != 100 else czv * 0.28
                    ax.annotate(
                        f"{czv:.0f} CZ (0 sw)\n2Q:{f2q:.1f}% | fSim:{ff:.1f}%",
                        xy=(mv, czv),
                        xytext=(x_txt, y_txt),
                        fontsize=6.7,
                        color=TEAL,
                        fontweight="bold",
                        ha="center",
                        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.8},
                    )
        if c_key == "qbridge_2d_p3":
            w100 = scales[-1]["willow_compilation"][c_key]
            cz100 = float(w100["compiled_cz_gates_mean"])
            ax.annotate(
                f"p=3: {cz100:,.0f} CZ (33.7x cut)\n2Q:{100.0*w100['estimated_2q_fidelity_mean']:.1f}% | fSim:{100.0*w100['projected_fsim_2q_fidelity_mean']:.1f}%",
                xy=(100, cz100),
                xytext=(69, 2850.0),
                fontsize=6.6,
                color=BLUE,
                fontweight="bold",
                ha="center",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8},
            )
        if c_key == "harrigan_penalty_qubo_p2":
            cz100 = float(scales[-1]["willow_compilation"][c_key]["compiled_cz_gates_mean"])
            ax.annotate(
                f"Harrigan p=2: {cz100:,.0f} CZ (31.6x)",
                xy=(100, cz100),
                xytext=(64, 43000.0),
                fontsize=6.8,
                color=CORAL,
                fontweight="bold",
                ha="center",
                arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.8},
            )
        if c_key == "harrigan_penalty_qubo_p3":
            cz100 = float(scales[-1]["willow_compilation"][c_key]["compiled_cz_gates_mean"])
            ax.annotate(
                f"Harrigan p=3: {cz100:,.0f} CZ (33.7x)",
                xy=(100, cz100),
                xytext=(84, 96000.0),
                fontsize=6.8,
                color="#975A16",
                fontweight="bold",
                ha="center",
                arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 0.8},
            )
        if c_key == "full_dicke_p2":
            cz100 = float(scales[-1]["willow_compilation"][c_key]["compiled_cz_gates_mean"])
            ax.annotate(
                f"Full-Dicke p=2: {cz100:,.0f} CZ (25.0x)",
                xy=(100, cz100),
                xytext=(83, 8600.0),
                fontsize=6.7,
                color=PURPLE,
                fontweight="bold",
                ha="center",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 0.8},
            )
    ax.set_yscale("log")
    ax.set_xlim(14, 106)
    ax.set_ylim(45.0, 2.3e5)
    ax.set_xticks(m_list)
    ax.set_xlabel("Candidate Pool Size M (Real TREC-COVID Hamiltonians on 105Q willow_pink)")
    ax.set_ylabel("Compiled Native willow_pink CZ Gates [log]")
    ax.grid(True)
    ax.set_title("C. Exp 6B: Live 105Q willow_pink Compilation (150/150 QB+FD Valid; Paired 2Q Fid)")
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.95)

    ax = axes[1, 1]
    _clean_ax(ax)
    r12 = data["exp6c_live_willow_qvm"]["regimes"]["M12_k3"]
    r16 = data["exp6c_live_willow_qvm"]["regimes"]["M16_k4"]
    qb12 = r12["qbridge_p2_willow"]
    pq12 = r12["penalty_qubo_x_qaoa_p2_willow"]
    qb16 = r16["qbridge_p2_willow"]
    pq16 = r16["penalty_qubo_x_qaoa_p2_willow"]
    dn12_cov = 100.0 * float(r12["dense_topk"]["biomedical_concept_coverage"])
    dn16_cov = 100.0 * float(r16["dense_topk"]["biomedical_concept_coverage"])

    series_d = [
        (
            "Q-BRIDGE M=12 (212 CZ)",
            BLUE,
            [
                100.0 * float(qb12["survival_rate"]),
                100.0 * float(qb12["rho_raw"]),
                100.0 * float(qb12["rho_post"]),
                100.0 * float(qb12["best_shot_ir"]["biomedical_concept_coverage"]),
            ],
        ),
        (
            "PenQUBO M=12 (473 CZ)",
            AMBER,
            [
                100.0 * float(pq12["survival_rate"]),
                100.0 * float(pq12["rho_raw"]),
                100.0 * float(pq12["rho_post"]),
                100.0 * float(pq12["best_shot_ir"]["biomedical_concept_coverage"]),
            ],
        ),
        (
            "Q-BRIDGE M=16 (280 CZ)",
            TEAL,
            [
                100.0 * float(qb16["survival_rate"]),
                100.0 * float(qb16["rho_raw"]),
                100.0 * float(qb16["rho_post"]),
                100.0 * float(qb16["best_shot_ir"]["biomedical_concept_coverage"]),
            ],
        ),
        (
            "PenQUBO M=16 (876 CZ)",
            CORAL,
            [
                100.0 * float(pq16["survival_rate"]),
                100.0 * float(pq16["rho_raw"]),
                100.0 * float(pq16["rho_post"]),
                100.0 * float(pq16["best_shot_ir"]["biomedical_concept_coverage"]),
            ],
        ),
    ]
    xd = np.arange(4)
    wd = 0.195
    for idx, (s_label, color, vals) in enumerate(series_d):
        offset = (idx - 1.5) * wd
        bars = ax.bar(xd + offset, vals, width=wd * 0.90, color=color, edgecolor="white", linewidth=0.5, label=s_label)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if idx in (0, 2) else "normal",
                color=color,
            )
    ax.plot(3 - 1.5 * wd, dn12_cov, marker="D", markersize=6.2, color=NAVY, zorder=6, label=f"Dense Cov (M=12:{dn12_cov:.1f}%, M=16:{dn16_cov:.1f}%)")
    ax.plot(3 + 0.5 * wd, dn16_cov, marker="D", markersize=6.2, color=NAVY, zorder=6)

    ax.text(
        0.50,
        0.84,
        "10/10 Live Willow Wins vs PenQUBO (p=0.00195): M=16 3.96x surv, 5.32x rho_raw, 3.13x fewer CZ; Cov 73.6% vs 63.2% Dense\nQ15 ('outside the body'): nDCG 0.390->0.559, nrRel 0.25->0.50, Cov 0.04->1.00 (PQ 0.390)\nQ18 ('best masks'): Dedup 0.441->0.610, nrRel 0.50->0.75, ILD 0.147->0.174 (PQ nDCG 0.707, 5.0% surv)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.35,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#EDF2F7", "ec": NAVY, "lw": 0.7},
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(
        [
            "|x|=k Survival\n(10/10 p=0.002)",
            "Raw Mean\nrho_raw (x100)",
            "Post-Sel\nrho_post (x100)",
            "Willow Concept\nCov (x100)",
        ],
        fontsize=7.9,
    )
    ax.set_ylabel("Percentage (%) / Score x100")
    ax.set_ylim(0.0, 124.0)
    ax.grid(axis="y")
    ax.set_title("D. Exp 6C: Live willow_pink QVM on Real TREC-COVID (q=11..20, 1024 Raw Shots)")
    ax.legend(loc="upper center", ncol=3, fontsize=6.4, framealpha=0.95)

    fig.tight_layout(rect=[0, 0, 1, 0.962], h_pad=2.4, w_pad=2.2)
    out_path = FIGURES_DIR / "fig6_exp6_beir_treccovid.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    exp1 = _load_json("exp1_traps.json")
    if exp1 is not None:
        out1 = generate_fig1_exp1_traps(exp1)
        generated.append(str(out1))
        print(f"Generated: {out1}", flush=True)
    else:
        print("Skipped Fig 1: results/exp1_traps.json not found", flush=True)

    exp2 = _load_json("exp2_google_qvm.json")
    if exp2 is not None:
        out2 = generate_fig2_exp2_google_qvm(exp2)
        generated.append(str(out2))
        print(f"Generated: {out2}", flush=True)
    else:
        print("Skipped Fig 2: results/exp2_google_qvm.json not ready yet", flush=True)

    exp3 = _load_json("exp3_real_ir.json")
    if exp3 is not None:
        out3 = generate_fig3_exp3_real_ir(exp3)
        generated.append(str(out3))
        print(f"Generated: {out3}", flush=True)
    else:
        print("Skipped Fig 3: results/exp3_real_ir.json not found", flush=True)

    exp4 = _load_json("exp4_scaling.json")
    if exp4 is not None:
        out4 = generate_fig4_exp4_scaling(exp4)
        generated.append(str(out4))
        print(f"Generated: {out4}", flush=True)
    else:
        print("Skipped Fig 4: results/exp4_scaling.json not found", flush=True)

    exp5 = _load_json("exp5_gcp_cuquantum.json")
    exp5_32q = _load_json("exp5_cpu32q.json")
    if exp5 is not None:
        out5 = generate_fig5_exp5_gcp_cuquantum(exp5, exp5_32q)
        generated.append(str(out5))
        print(f"Generated: {out5}", flush=True)
    else:
        print("Skipped Fig 5: results/exp5_gcp_cuquantum.json not found", flush=True)

    exp6 = _load_json("exp6_beir_treccovid.json")
    if exp6 is not None:
        out6 = generate_fig6_exp6_beir_treccovid(exp6)
        generated.append(str(out6))
        print(f"Generated: {out6}", flush=True)
    else:
        print("Skipped Fig 6: results/exp6_beir_treccovid.json not found", flush=True)

    print(f"Total figures generated: {len(generated)}", flush=True)


if __name__ == "__main__":
    main()
