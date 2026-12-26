"""
plotting.py — Publication-grade figure generator (300 DPI PNG + vector PDF)
for the LHC Jet Whitney Stratification & IRC Singularity experiment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CLASS_COLORS = {
    "q": "#1f77b4",
    "g": "#2ca02c",
    "w": "#ff7f0e",
    "z": "#9467bd",
    "t": "#d62728",
    "H0_smooth": "#7f7f7f",
    "H0_perm": "#8c564b",
}
CLASS_LABELS = {
    "q": "Quark ($q$, 1-prong)",
    "g": "Gluon ($g$, 1-prong+rad)",
    "w": "$W$ boson (2-prong)",
    "z": "$Z$ boson (2-prong)",
    "t": "Top quark ($t$, 3-prong)",
}


def _save(fig, out_dir: Path, stem: str):
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_calibration(calib: Dict, out_dir: Path):
    """3-panel calibration audit: Sinkhorn-vs-Exact EMD, Diffusion LID recovery, Toy Whitney ROC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: Sinkhorn vs Exact LP EMD metrics bar/summary
    ax = axes[0]
    sk = calib["sinkhorn_vs_exact"]
    metrics = ["Pearson $r$", "Spearman $\\rho$", "kNN@32\nRecall", "$1 -$ Mean\nRel Err"]
    vals = [sk["pearson_r"], sk["spearman_rho"], sk["knn32_recall"], max(0.0, 1.0 - sk["mean_rel_error"])]
    bars = ax.bar(metrics, vals, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"], alpha=0.88, edgecolor="black")
    ax.set_ylim(0.0, 1.08)
    ax.axhline(0.95, ls="--", color="gray", lw=0.9, label="0.95 benchmark")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title(f"(a) GPU Sinkhorn vs. Exact LP EMD\n({sk['n_sub']}×{sk['n_sub']} sub-block, {sk['n_pairs']:,} pairs)")
    ax.set_ylabel("Calibration Fidelity")
    ax.legend(loc="lower right", frameon=False)

    # Panel B: Diffusion FLIPD & Stanczuk SVD on known smooth manifolds d in {3,6,10,15}
    ax = axes[1]
    diff = calib["diffusion_synthetic"]
    ds = sorted([v["true_dim"] for v in diff.values()])
    flipd_m = [diff[f"d_{d}"]["flipd_mean"] for d in ds]
    flipd_s = [diff[f"d_{d}"]["flipd_std"] for d in ds]
    svd_m = [diff[f"d_{d}"]["stanczuk_soft_mean"] for d in ds]
    svd_t = [diff[f"d_{d}"]["stanczuk_thresh_mean"] for d in ds]

    ax.plot([0, max(ds) + 2], [0, max(ds) + 2], "k--", lw=1.0, label="Exact $y = d_{\\rm true}$")
    ax.errorbar(ds, flipd_m, yerr=flipd_s, fmt="o-", color="#d62728", capsize=3, lw=1.8, label="Exact-jacrev FLIPD")
    ax.plot(ds, svd_m, "s--", color="#1f77b4", lw=1.6, label="Stańczuk SVD (soft)")
    ax.plot(ds, svd_t, "^:", color="#2ca02c", lw=1.5, label="Stańczuk SVD (thresh)")
    ambient_D = next(iter(diff.values())).get("ambient_D", 34)
    ax.set_xlabel(f"True Manifold Dimension $d_{{\\rm true}}$ in $\\mathbb{{R}}^{{{ambient_D}}}$")
    ax.set_ylabel("Estimated Intrinsic Dimension")
    ax.set_title("(b) Generative LID Calibration\n(Smooth Nonlinear Manifolds)")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Punctured-Annulus Toy Whitney Singularity Calibration
    ax = axes[2]
    topo = calib["topology_toy"]
    cats = ["Composite\nSingularity Score", "Local $H_1$\n2nd Persistence", "Local $H_1$\nTotal Persistence"]
    aurocs = [topo["auroc_composite"], topo["auroc_h1_second"], topo["auroc_h1_tot"]]
    bars = ax.bar(cats, aurocs, color=["#d62728", "#ff7f0e", "#9467bd"], alpha=0.88, edgecolor="black")
    ax.axhline(0.85, ls="--", color="gray", lw=1.0, label="0.85 calibration gate")
    ax.set_ylim(0.45, 1.08)
    for b, v in zip(bars, aurocs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Singularity Detection AUROC")
    ax.set_title("(c) Local Persistent Homology\n(Intersecting Planes Toy Check)")
    ax.legend(loc="lower right", frameon=False)

    _save(fig, out_dir, "fig1_calibration_panel")


def plot_fig2_jetnet_stratification(data: Dict, out_dir: Path):
    """
    3-panel H1a stratification showcase:
      (a) Scale-resolved local GRIDE d_loc(Q) across JetNet classes (q,g,w,z,t) + nulls
      (b) Per-class LID distributions comparing Estimator 1 (EMD-GRIDE) vs Estimator 2 (FLIPD & Stanczuk)
      (c) Cross-estimator concordance scatter: EMD-GRIDE vs exact-jacrev FLIPD
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    classes = ["q", "g", "w", "z", "t"]
    labels = data["labels"]
    scales_k1 = data["scales_k1"]
    Q_med = np.array([data["median_Q"][str(k)] for k in scales_k1])
    loc_gride = data["local_gride"]  # [N, S]

    # Panel A: Running local GRIDE by class across EMD resolution scale Q
    ax = axes[0]
    for cid, c in enumerate(classes):
        m = labels == cid
        means = np.mean(loc_gride[m], axis=0)
        sems = np.std(loc_gride[m], axis=0) / np.sqrt(np.sum(m))
        ax.errorbar(Q_med, means, yerr=2.0 * sems, fmt="o-", color=CLASS_COLORS[c], lw=1.8, capsize=2, label=CLASS_LABELS[c])
    # Overlay smooth null
    if "null_smooth_gride" in data:
        ns = data["null_smooth_gride"]
        ax.plot(data["null_smooth_Q"], np.mean(ns, axis=0), "k--", lw=1.6, label="$H_{0,\\mathrm{smooth}}$ manifold")
    ax.set_xlabel("Median EMD Scale $Q_k$ (dimensionless $\\widehat{\\mathrm{EMD}}$)")
    ax.set_ylabel("Mean Local GRIDE $\\hat{d}_{\\rm loc}(Q_k)$")
    ax.set_title("(a) Scale-Resolved Local GRIDE\n(JetNet30 Prong Stratification)")
    ax.legend(frameon=False, fontsize=7.8, loc="best")

    # Panel B: Class-stratified comparison across 3 LID estimators (normalized z-shift or raw dim)
    ax = axes[1]
    s_ref = 2  # k1=8 (meso-scale)
    x_pos = np.arange(len(classes))
    w = 0.26
    m_gride = [np.mean(loc_gride[labels == i, s_ref]) for i in range(len(classes))]
    s_gride = [np.std(loc_gride[labels == i, s_ref]) / np.sqrt(np.sum(labels == i)) * 2 for i in range(len(classes))]
    m_flipd = [np.mean(data["flipd"][labels == i]) for i in range(len(classes))]
    s_flipd = [np.std(data["flipd"][labels == i]) / np.sqrt(np.sum(labels == i)) * 2 for i in range(len(classes))]
    m_svd = [np.mean(data["stanczuk_soft"][labels == i]) for i in range(len(classes))]
    s_svd = [np.std(data["stanczuk_soft"][labels == i]) / np.sqrt(np.sum(labels == i)) * 2 for i in range(len(classes))]

    ax.bar(x_pos - w, m_gride, width=w, yerr=s_gride, capsize=2, color="#1f77b4", alpha=0.88, label="Exact-LP EMD-GRIDE ($k_1=8$)")
    ax.bar(x_pos, m_flipd, width=w, yerr=s_flipd, capsize=2, color="#d62728", alpha=0.88, label="On-Shell Exact-jacrev FLIPD")
    ax.bar(x_pos + w, m_svd, width=w, yerr=s_svd, capsize=2, color="#2ca02c", alpha=0.88, label="Stańczuk SVD (thresh)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["$q$\n(1p)", "$g$\n(1p+rad)", "$W$\n(2p)", "$Z$\n(2p)", "$t$\n(3p)"])
    ax.set_ylim(0.0, max(m_gride + m_flipd + m_svd) * 1.32)
    ax.set_ylabel("Estimated Local Intrinsic Dimension")
    ax.set_title("(b) EMD vs. EFP Prong Stratification Inversion\n(Opposite Signs in OT vs. Algebraic Space)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel C: Cross-estimator scatter (EMD-GRIDE vs Exact-jacrev FLIPD)
    ax = axes[2]
    g_ref = loc_gride[:, s_ref]
    fl = data["flipd"]
    rng = np.random.default_rng(0)
    sub = rng.choice(len(fl), size=min(2500, len(fl)), replace=False)
    for cid, c in enumerate(classes):
        mm = labels[sub] == cid
        ax.scatter(g_ref[sub][mm], fl[sub][mm], s=7, alpha=0.35, color=CLASS_COLORS[c], label=c)
    rho = data["cross_estimator_spearman"]
    ax.set_xlabel("Estimator 1: EMD Local GRIDE ($k_1=8$)")
    ax.set_ylabel("Estimator 2: EFP Exact-jacrev FLIPD")
    ax.set_title(f"(c) Cross-Estimator Concordance\n(Spearman $\\rho_S = {rho:.3f}$)")
    ax.legend(frameon=False, markerscale=2.0, ncol=5, loc="upper left", fontsize=8)

    _save(fig, out_dir, "fig2_jetnet_stratification")


def plot_fig3_topology_and_irc(topo_data: Dict, out_dir: Path):
    """
    3-panel H1b local topological singularity audit:
      (a) Exact-EMD punctured-annulus singularity score across JetNet classes, CMS Real Data, & Nulls
      (b) Binned trend of singularity score vs IRC prong-splitting observables (tau21, tau32)
      (c) Unsupervised multi-prong stratification ROC curves (W/Z/t vs q/g without labels)
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Singularity score distributions across groups
    ax = axes[0]
    groups = topo_data["group_names"]
    means = [np.mean(topo_data["group_scores"][g]) for g in groups]
    sems = [np.std(topo_data["group_scores"][g]) / np.sqrt(len(topo_data["group_scores"][g])) * 1.96 for g in groups]
    colors = [CLASS_COLORS.get(g, "#17becf") for g in groups]
    x_pos = np.arange(len(groups))
    ax.bar(x_pos, means, yerr=sems, capsize=3, color=colors, alpha=0.88, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Punctured-Annulus Singularity Score $\\mathcal{S}_{\\rm topo}$")
    ax.set_title("(a) Exact-EMD Local Homology Anomaly\n(JetNet Strata, CMS Real Data, & Nulls)")

    # Panel B: Singularity score vs tau21 & tau32 (binned quantiles on JetNet landmarks)
    ax = axes[1]
    for obs_key, obs_label, col in [("tau21", "$\\tau_{21}$ (2-prong split)", "#d62728"), ("tau32", "$\\tau_{32}$ (3-prong split)", "#1f77b4")]:
        x_obs = topo_data["jetnet_lm_obs"][obs_key]
        y_sig = topo_data["jetnet_lm_sing"]
        qs = np.quantile(x_obs, np.linspace(0.05, 0.95, 10))
        bx, by, be = [], [], []
        for b0, b1 in zip(qs[:-1], qs[1:]):
            m = (x_obs >= b0) & (x_obs <= b1)
            if np.sum(m) >= 5:
                bx.append(np.median(x_obs[m]))
                by.append(np.mean(y_sig[m]))
                be.append(np.std(y_sig[m]) / np.sqrt(np.sum(m)) * 1.96)
        ax.errorbar(bx, by, yerr=be, fmt="o-", color=col, lw=1.8, capsize=2.5, label=obs_label)
    ax.set_xlabel("IRC Prong-Splitting Observable ($N$-subjettiness ratio)")
    ax.set_ylabel("Mean Local Singularity Score $\\mathcal{S}_{\\rm topo}$")
    ax.set_title("(b) Singularity Coupling to IRC\nProng-Splitting Boundaries ($H_{1b}$)")
    ax.legend(frameon=False, loc="best")

    # Panel C: Unsupervised ROC curves (W/Z/t vs q/g using ONLY geometric/topological scores — NO silent flipping!)
    ax = axes[2]
    y_bin = topo_data["unsup_y_multiprong"]
    curves = [
        ("$-$Exact-LP EMD-GRIDE", -topo_data["unsup_score_gride"], "#1f77b4", "-"),
        ("$+$On-Shell FLIPD", topo_data["unsup_score_flipd"], "#d62728", "--"),
        ("$-$Local Homology $\\mathcal{S}_{\\rm topo}$", -topo_data["unsup_score_topo"], "#ff7f0e", ":"),
        ("Pre-reg. Same-Sign Sum", topo_data["unsup_score_combined"], "#7f7f7f", "-."),
    ]
    if "unsup_score_sign_aware" in topo_data:
        curves.append(("Sign-Aware ($-$GRIDE $+$ FLIPD)", topo_data["unsup_score_sign_aware"], "#2ca02c", "-"))
    for name, scores, col, ls in curves:
        auc = roc_auc_score(y_bin, scores)
        fpr, tpr, _ = roc_curve(y_bin, scores)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.9)
    ax.set_xlabel("False Positive Rate (QCD $q/g$)")
    ax.set_ylabel("True Positive Rate (Boosted $W/Z/t$)")
    ax.set_title("(c) Unsupervised Multi-Prong Stratification\n($N=1{,}500$ Stratified Landmarks, Zero Labels)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    _save(fig, out_dir, "fig3_irc_singularities_topology")


def plot_fig4_detector_smearing(det_data: Dict, out_dir: Path):
    """
    2-panel H1c Detector-Resolution Smoothing Audit:
      (a) Real CMS 2011A Data vs. CMS Pythia6 SIM vs. CMS Pythia6 GEN (running GRIDE + FLIPD)
      (b) Controlled JetNet30 Truth vs. Calorimeter-Smeared JetNet30 (d_eta=d_phi=0.087)
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: CMS Data vs SIM vs GEN
    ax = axes[0]
    for key, label, col, mk in [
        ("cms_data", "Real CMS 2011A Data ($7$ TeV)", "#d62728", "o-"),
        ("cms_sim", "CMS 2011A Detector SIM (Geant4)", "#ff7f0e", "s--"),
        ("cms_gen", "CMS 2011A Particle Truth GEN", "#1f77b4", "^-"),
        ("cms_perm", "CMS Data $H_{0,\\rm perm}$ Null", "#7f7f7f", "x:"),
    ]:
        if key in det_data:
            d = det_data[key]
            ax.errorbar(d["Q"], d["gride_mean"], yerr=2.0 * d["gride_sem"], fmt=mk, color=col, lw=1.8, capsize=2.5, label=label)
    ax.set_xlabel("Median $\\widehat{\\mathrm{EMD}}$ Resolution Scale $Q_k$")
    ax.set_ylabel("Mean Local GRIDE $\\hat{d}_{\\rm loc}(Q_k)$")
    ax.set_title("(a) Real LHC CMS 2011A: Data vs. SIM vs. GEN\n(Detector Resolution Effect on Running LID)")
    ax.legend(frameon=False, loc="best", fontsize=8.3)

    # Panel B: JetNet Truth vs Calorimeter-Smeared JetNet (by prong class)
    ax = axes[1]
    classes = ["q", "g", "w", "z", "t"]
    x_pos = np.arange(len(classes))
    w = 0.34
    ax.bar(x_pos - w / 2, det_data["jn_truth_class_gride"], width=w, color="#1f77b4", alpha=0.88, edgecolor="black", label="JetNet30 Particle Truth")
    ax.bar(x_pos + w / 2, det_data["jn_smear_class_gride"], width=w, color="#ff7f0e", alpha=0.88, edgecolor="black", label="Calorimeter-Smeared ($0.087\\times 0.087$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["$q$", "$g$", "$W$", "$Z$", "$t$"])
    ax.set_ylim(0.0, max(det_data["jn_truth_class_gride"] + det_data["jn_smear_class_gride"]) * 1.28)
    ax.set_ylabel("Local GRIDE ($k_1=8$) Across Prong Strata")
    ax.set_title("(b) Controlled Calorimeter-Smearing Ablation\n(UV Collapse & Prong-Ordering Inversion under $H_{1c}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    _save(fig, out_dir, "fig4_cms_detector_smearing_h1c")


def plot_fig5_normal_bundle_spectra(spec_data: Dict, out_dir: Path):
    """Stanczuk Normal-Bundle SVD singular-value spectra across classes & CMS Real Data."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    D = len(next(iter(spec_data.values())))
    idx = np.arange(1, D + 1)
    for key, label, col, ls in [
        ("q", "JetNet $q$ (1-prong)", "#1f77b4", "-"),
        ("g", "JetNet $g$ (1-prong+rad)", "#2ca02c", "-"),
        ("w", "JetNet $W$ (2-prong)", "#ff7f0e", "--"),
        ("t", "JetNet $t$ (3-prong)", "#d62728", "-"),
        ("cms_data", "Real CMS 2011A Data", "#000000", "-."),
        ("H0_smooth", "$H_{0,\\rm smooth}$ (fixed $d$)", "#7f7f7f", ":"),
    ]:
        if key in spec_data:
            ax.plot(idx, spec_data[key], ls=ls, color=col, lw=1.9, label=label)
    ax.axhline(0.5, color="gray", ls="--", lw=0.9, label="Normal/Tangent threshold ($\\sigma=0.5$)")
    ax.set_xlabel(f"Singular Value Index $j$ (Sorted Descending, Ambient EFP $D={D}$)")
    ax.set_ylabel("Normalized Score Singular Value $\\sigma_j / \\sqrt{K_{\\rm probe}}$")
    ax.set_title("Stańczuk Normal-Bundle SVD Spectra ($\\text{LID} = D - \\text{Normal Rank}$)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    _save(fig, out_dir, "fig5_normal_bundle_spectra")
