"""
run_all.py — End-to-end deterministic GPU pipeline for Flagship Experiment Rank #1:
  "Empirical Discovery of Whitney Stratification and IRC Prong-Splitting
   Singularities in the Metric Space of Real LHC Collider Jets"

Stages:
  0. Calibration Suite (Sinkhorn vs Exact LP EMD; Diffusion FLIPD/SVD on d={3,6,10,15};
     Punctured-Annulus Toy Whitney Singularity AUROC)
  1. Data Loading, Symmetry Quotienting (H0_sym), Calorimeter Smearing (H1c),
     IRC Observables (tau21, tau32, zg, m_SD/pT), & Degree<=4 EFP Basis (D=36)
  2. Estimator 1: GPU-Batched Sinkhorn-EMD + Multi-Scale Local GRIDE (H1a, H1c)
     + Union-of-Manifolds Variance Permutation Tests vs H0_smooth & H0_perm
  3. Estimator 2: EDM Score Network + Exact-jacrev FLIPD + Stanczuk Normal-Bundle SVD
     + Cross-Estimator Concordance rho_S(GRIDE, FLIPD)
  4. Estimator 3: 100% Exact LP EMD Local kNN Punctured-Annulus Persistent Homology
     (ripser maxdim=2) -> H1b IRC Coupling & Unsupervised Multi-Prong AUROC
  5. Save summary_metrics.json + 5 Publication-Grade Figures (.png + .pdf)
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from scipy.stats import spearmanr, kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score
import torch

from data_loaders import load_jetnet30_classes, load_mod_cms_h5
from jet_features import (
    symmetry_quotient_jets,
    apply_calorimeter_smearing,
    compute_irc_observables,
    compute_efp_basis_gpu,
    standardize_efps,
    generate_null_perm_jets,
    generate_null_smooth_manifold_efp,
    generate_null_smooth_manifold_jets,
)
from emd_gride import (
    compute_sinkhorn_emd_matrix_gpu,
    calibrate_sinkhorn_vs_exact,
    compute_multiscale_local_gride,
    union_of_manifolds_variance_test,
)
from diffusion_lid import (
    train_edm_denoiser,
    compute_exact_flipd_and_stanczuk_svd,
    calibrate_diffusion_lid_synthetic,
)
from local_topology import (
    calibrate_topology_stratified_toy,
    run_exact_emd_local_topology,
    run_euclidean_local_topology,
)
from plotting import (
    plot_fig1_calibration,
    plot_fig2_jetnet_stratification,
    plot_fig3_topology_and_irc,
    plot_fig4_detector_smearing,
    plot_fig5_normal_bundle_spectra,
)


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> Tuple[float, float]:
    """Spearman partial correlation between x and y controlling for linear covariates."""
    # Rank-transform x, y, and covariates, then OLS residualize
    from scipy.stats import rankdata
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(covariates[:, j]) for j in range(covariates.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    ex = rx - C @ bx
    ey = ry - C @ by
    rho, pval = spearmanr(ex, ey)
    return float(rho), float(pval)


def main():
    t_start = time.time()
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    base_dir = Path(os.environ.get("EXP_BASE_DIR", "/data1/hyunwook/micro_manifold_exp"))
    data_dir = base_dir / "data"
    res_dir = base_dir / "results"
    fig_dir = base_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_workers = min(40, max(8, (os.cpu_count() or 16) - 4))
    print(f"=== Micro-Manifold Lab Flagship Run | device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}) | workers={n_workers} ===")

    summary: Dict = {
        "metadata": {
            "seed": SEED,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "n_workers": n_workers,
        },
        "calibrations": {},
        "efp_rank_checks": {},
        "estimator1_gride": {},
        "estimator2_diffusion": {},
        "estimator3_topology": {},
        "hypothesis_verdicts": {},
    }

    # =========================================================================
    # STAGE 1: LOAD REAL CMS + JETNET30 + SYMMETRY QUOTIENTING + OBSERVABLES
    # =========================================================================
    print("\n[STAGE 1] Loading JetNet30 (q,g,w,z,t) and MOD CMS 2011A (Data, SIM, GEN)...")
    t0 = time.time()
    classes = ["q", "g", "w", "z", "t"]
    # Load 6000/class = 30,000 jets for diffusion training; first 2000/class = 10,000 for 10kx10k EMD!
    jn_full = load_jetnet30_classes(data_dir, classes=classes, n_per_class=6000, seed=SEED)
    xq_full, yq_full, zq_full, ptsum_full = symmetry_quotient_jets(
        jn_full["eta"], jn_full["phi"], jn_full["pt"], jn_full["mask"], jet_radius=0.8
    )

    # Select balanced 10,000-jet core subset (2000 per class) for exact 1-to-1 cross-estimator comparison
    core_idx = np.concatenate([np.where(jn_full["labels"] == c)[0][:2000] for c in range(5)])
    jn_x = xq_full[core_idx]
    jn_y = yq_full[core_idx]
    jn_z = zq_full[core_idx]
    jn_labels = jn_full["labels"][core_idx]
    jn_jpt = jn_full["jet_pt"][core_idx]

    # Compute IRC observables on JetNet core
    print("  Computing IRC observables (tau21, tau32, SoftDrop zg/mSD) on JetNet30 core (10,000 jets)...")
    jn_obs = compute_irc_observables(jn_x, jn_y, jn_z, R=0.8)

    # Controlled synthetic calorimeter smearing ablation (H1c) on JetNet30 core
    print("  Applying CMS-like calorimeter smearing (0.087 x 0.087 + E-res) to JetNet30 core...")
    sm_eta, sm_phi, sm_pt, sm_mask = apply_calorimeter_smearing(
        jn_full["eta"][core_idx], jn_full["phi"][core_idx], jn_full["pt"][core_idx], jn_full["mask"][core_idx],
        d_eta=0.087, d_phi=0.087, stoch_res=0.10, const_res=0.03, pt_min=1.0, seed=SEED + 11,
    )
    jnsm_x, jnsm_y, jnsm_z, _ = symmetry_quotient_jets(sm_eta, sm_phi, sm_pt, sm_mask, jet_radius=0.8)
    jnsm_obs = compute_irc_observables(jnsm_x, jnsm_y, jnsm_z, R=0.8)

    # Load MOD CMS 2011A Real Data, SIM, and GEN (6,000 jets each in matched pT [450, 650] GeV)
    print("  Loading MOD CMS 2011A Real Data, SIM, and GEN (pT in [450, 650] GeV, |eta|<1.9)...")
    cms_data_raw = load_mod_cms_h5(data_dir / "cms2011a_data_0.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED)
    cms_sim_raw = load_mod_cms_h5(data_dir / "cms2011a_sim_5.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 1)
    cms_gen_raw = load_mod_cms_h5(data_dir / "cms2011a_gen_6.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 2)

    cms_d_x, cms_d_y, cms_d_z, cms_d_ptsum = symmetry_quotient_jets(
        cms_data_raw["eta"], cms_data_raw["phi"], cms_data_raw["pt"], cms_data_raw["mask"], jet_radius=0.5
    )
    cms_s_x, cms_s_y, cms_s_z, _ = symmetry_quotient_jets(
        cms_sim_raw["eta"], cms_sim_raw["phi"], cms_sim_raw["pt"], cms_sim_raw["mask"], jet_radius=0.5
    )
    cms_g_x, cms_g_y, cms_g_z, _ = symmetry_quotient_jets(
        cms_gen_raw["eta"], cms_gen_raw["phi"], cms_gen_raw["pt"], cms_gen_raw["mask"], jet_radius=0.5
    )

    print(f"  Loaded counts: JetNet={len(jn_x)}, CMS_Data={len(cms_d_x)}, CMS_Sim={len(cms_s_x)}, CMS_Gen={len(cms_g_x)}")
    cms_d_obs = compute_irc_observables(cms_d_x, cms_d_y, cms_d_z, R=0.5)
    cms_s_obs = compute_irc_observables(cms_s_x, cms_s_y, cms_s_z, R=0.5)
    cms_g_obs = compute_irc_observables(cms_g_x, cms_g_y, cms_g_z, R=0.5)

    # Generate H0_perm nulls (constituent-decorrelated within narrow mass bins)
    print("  Generating H0_perm (mass-binned constituent-decorrelated) nulls...")
    jn_perm_x, jn_perm_y, jn_perm_z = generate_null_perm_jets(jn_x, jn_y, jn_z, jn_obs["m_over_pt"], seed=SEED + 20)
    cms_perm_x, cms_perm_y, cms_perm_z = generate_null_perm_jets(cms_d_x, cms_d_y, cms_d_z, cms_d_obs["m_over_pt"], seed=SEED + 21)

    # Compute full degree<=4 IRC-safe EFP basis (D=36) on GPU
    print("  Computing degree<=4 IRC-safe EFP basis (D=36) on GPU...")
    efp_jn_full, efp_names = compute_efp_basis_gpu(xq_full, yq_full, zq_full, R=0.8, device=device)
    efp_jn_core = efp_jn_full[core_idx]
    efp_jnsm, _ = compute_efp_basis_gpu(jnsm_x, jnsm_y, jnsm_z, R=0.8, device=device)
    efp_jn_perm, _ = compute_efp_basis_gpu(jn_perm_x, jn_perm_y, jn_perm_z, R=0.8, device=device)
    efp_cms_d, _ = compute_efp_basis_gpu(cms_d_x, cms_d_y, cms_d_z, R=0.5, device=device)
    efp_cms_s, _ = compute_efp_basis_gpu(cms_s_x, cms_s_y, cms_s_z, R=0.5, device=device)
    efp_cms_g, _ = compute_efp_basis_gpu(cms_g_x, cms_g_y, cms_g_z, R=0.5, device=device)
    efp_cms_perm, _ = compute_efp_basis_gpu(cms_perm_x, cms_perm_y, cms_perm_z, R=0.5, device=device)

    Z_jn_full, efp_stats_jn = standardize_efps(efp_jn_full)
    Z_jn_core = Z_jn_full[core_idx]
    Z_jnsm, _ = standardize_efps(efp_jn_full, efp_jnsm)
    Z_jn_perm, _ = standardize_efps(efp_jn_full, efp_jn_perm)

    Z_cms_d, efp_stats_cms = standardize_efps(efp_cms_d)
    Z_cms_s, _ = standardize_efps(efp_cms_d, efp_cms_s)
    Z_cms_g, _ = standardize_efps(efp_cms_d, efp_cms_g)
    Z_cms_perm, _ = standardize_efps(efp_cms_d, efp_cms_perm)

    summary["efp_rank_checks"] = {"jetnet30": efp_stats_jn, "cms2011a_data": efp_stats_cms}
    print(
        f"  EFP Rank Check (D={efp_stats_jn['ambient_dim']}): JetNet rank(>1e-3)={efp_stats_jn['svd_rank_gt_1e-3']}, "
        f"CMS rank(>1e-3)={efp_stats_cms['svd_rank_gt_1e-3']} | Stage 1 done in {time.time()-t0:.1f}s"
    )

    # =========================================================================
    # STAGE 0/2: GPU SINKHORN-EMD + CALIBRATION CHECK #1 + ESTIMATOR 1 (GRIDE)
    # =========================================================================
    print("\n[STAGE 2] Computing GPU Sinkhorn-EMD matrices & Estimator 1 (Multi-Scale Local GRIDE)...")
    t0 = time.time()
    scales_k1 = [2, 4, 8, 16, 32, 64]

    D_jn = compute_sinkhorn_emd_matrix_gpu(jn_x, jn_y, jn_z, R=0.8, eps=0.025, n_iters=35, device=device)
    print(f"  JetNet30 10kx10k Sinkhorn-EMD computed in {time.time()-t0:.1f}s")

    # Mandatory Calibration Check #1: 500x500 Exact LP EMD vs GPU Sinkhorn-EMD
    print("  [CALIB #1] Running 500x500 exact LP EMD (`ot.emd2`) calibration check...")
    calib_sk = calibrate_sinkhorn_vs_exact(jn_x, jn_y, jn_z, D_jn, n_sub=500, R=0.8, n_workers=n_workers, seed=SEED)
    summary["calibrations"]["sinkhorn_vs_exact"] = calib_sk
    print(
        f"  [CALIB #1 RESULT] Pearson r={calib_sk['pearson_r']:.4f}, Spearman rho={calib_sk['spearman_rho']:.4f}, "
        f"mean_rel_err={calib_sk['mean_rel_error']:.4f}, kNN@32 recall={calib_sk['knn32_recall']:.4f}"
    )

    # Local GRIDE on JetNet30 core
    gride_jn = compute_multiscale_local_gride(D_jn, scales_k1=scales_k1, local_m=64)
    global_d_jn_ref = int(round(gride_jn["global_dims"][8]))
    print(f"  JetNet30 Global GRIDE(k1=8) = {gride_jn['global_dims'][8]:.2f} (using d={global_d_jn_ref} for H0_smooth)")

    # Generate H0_smooth matched single-manifold jets in EMD space & compute Sinkhorn-EMD + GRIDE
    print(f"  Generating H0_smooth single-manifold jets (N=6000, d={global_d_jn_ref}) & computing EMD-GRIDE...")
    sm_null_x, sm_null_y, sm_null_z = generate_null_smooth_manifold_jets(N=6000, M=30, d_intrinsic=global_d_jn_ref, R=0.8, seed=SEED + 30)
    D_null_smooth = compute_sinkhorn_emd_matrix_gpu(sm_null_x, sm_null_y, sm_null_z, R=0.8, eps=0.025, n_iters=35, device=device)
    gride_null_smooth = compute_multiscale_local_gride(D_null_smooth, scales_k1=scales_k1, local_m=64)

    # Compute Sinkhorn-EMD + GRIDE on JetNet-Perm, JetNet-Smeared, and CMS Data / Sim / Gen / Perm
    print("  Computing Sinkhorn-EMD + GRIDE on JetNet-Perm, JetNet-Smeared, and CMS Data/Sim/Gen/Perm...")
    D_jn_perm = compute_sinkhorn_emd_matrix_gpu(jn_perm_x[:6000], jn_perm_y[:6000], jn_perm_z[:6000], R=0.8, eps=0.025, n_iters=35, device=device)
    gride_jn_perm = compute_multiscale_local_gride(D_jn_perm, scales_k1=scales_k1, local_m=64)

    D_jnsm = compute_sinkhorn_emd_matrix_gpu(jnsm_x, jnsm_y, jnsm_z, R=0.8, eps=0.025, n_iters=35, device=device)
    gride_jnsm = compute_multiscale_local_gride(D_jnsm, scales_k1=scales_k1, local_m=64)

    D_cms_d = compute_sinkhorn_emd_matrix_gpu(cms_d_x, cms_d_y, cms_d_z, R=0.5, eps=0.025, n_iters=35, device=device)
    gride_cms_d = compute_multiscale_local_gride(D_cms_d, scales_k1=scales_k1, local_m=64)

    # Symmetry-quotient check (H0_sym): also compute unnormalized pT-weighted EMD on CMS Real Data
    # d_pT(i,j) = pT_min * EMD_hat(i,j) + |pT_i - pT_j| (exact dimensionful EMD lower/upper proxy)
    pt_min_mat = np.minimum(cms_d_ptsum[:, None], cms_d_ptsum[None, :])
    pt_diff_mat = np.abs(cms_d_ptsum[:, None] - cms_d_ptsum[None, :])
    D_cms_d_dimful = (pt_min_mat * D_cms_d + pt_diff_mat).astype(np.float32)
    np.fill_diagonal(D_cms_d_dimful, 0.0)
    gride_cms_d_dimful = compute_multiscale_local_gride(D_cms_d_dimful, scales_k1=scales_k1, local_m=64)

    D_cms_s = compute_sinkhorn_emd_matrix_gpu(cms_s_x, cms_s_y, cms_s_z, R=0.5, eps=0.025, n_iters=35, device=device)
    gride_cms_s = compute_multiscale_local_gride(D_cms_s, scales_k1=scales_k1, local_m=64)

    D_cms_g = compute_sinkhorn_emd_matrix_gpu(cms_g_x, cms_g_y, cms_g_z, R=0.5, eps=0.025, n_iters=35, device=device)
    gride_cms_g = compute_multiscale_local_gride(D_cms_g, scales_k1=scales_k1, local_m=64)

    D_cms_perm = compute_sinkhorn_emd_matrix_gpu(cms_perm_x, cms_perm_y, cms_perm_z, R=0.5, eps=0.025, n_iters=35, device=device)
    gride_cms_perm = compute_multiscale_local_gride(D_cms_perm, scales_k1=scales_k1, local_m=64)

    # Statistical tests for Estimator 1 (at reference meso-scale s_ref=2 -> k1=8)
    s_ref = 2
    lid_jn_g = gride_jn["local_dims"][:, s_ref]
    lid_null_sm_g = gride_null_smooth["local_dims"][:, s_ref]
    lid_jn_perm_g = gride_jn_perm["local_dims"][:, s_ref]
    lid_cms_d_g = gride_cms_d["local_dims"][:, s_ref]
    lid_cms_perm_g = gride_cms_perm["local_dims"][:, s_ref]

    uom_jn_vs_smooth = union_of_manifolds_variance_test(lid_jn_g, lid_null_sm_g, n_perm=2000, seed=SEED)
    uom_jn_vs_perm = union_of_manifolds_variance_test(lid_jn_g, lid_jn_perm_g, n_perm=2000, seed=SEED + 1)
    uom_cms_vs_smooth = union_of_manifolds_variance_test(lid_cms_d_g, lid_null_sm_g, n_perm=2000, seed=SEED + 2)
    uom_cms_vs_perm = union_of_manifolds_variance_test(lid_cms_d_g, lid_cms_perm_g, n_perm=2000, seed=SEED + 3)

    # Per-class JetNet GRIDE stats & Kruskal-Wallis / pairwise Mann-Whitney tests
    class_gride_stats = {}
    class_gride_arrays = []
    for cid, cname in enumerate(classes):
        arr = lid_jn_g[jn_labels == cid]
        class_gride_arrays.append(arr)
        class_gride_stats[cname] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
            "per_scale_mean": [float(np.mean(gride_jn["local_dims"][jn_labels == cid, s])) for s in range(len(scales_k1))],
        }
    kw_stat, kw_p = kruskal(*class_gride_arrays)
    # Pairwise ordering tests: q<g, g<w, g<z, w<t, z<t
    mw_pairs = {}
    for a, b in [("q", "g"), ("g", "w"), ("g", "z"), ("w", "t"), ("z", "t"), ("q", "t")]:
        ia, ib = classes.index(a), classes.index(b)
        u_stat, p_val = mannwhitneyu(class_gride_arrays[ia], class_gride_arrays[ib], alternative="less")
        mw_pairs[f"{a}_lt_{b}"] = {"U": float(u_stat), "p_one_sided": float(p_val)}

    summary["estimator1_gride"] = {
        "scales_k1": scales_k1,
        "jetnet_global_dims": {str(k): v for k, v in gride_jn["global_dims"].items()},
        "jetnet_median_Q": {str(k): v for k, v in gride_jn["median_Q"].items()},
        "jetnet_class_stats_k1_8": class_gride_stats,
        "jetnet_kruskal_H": float(kw_stat),
        "jetnet_kruskal_p": float(kw_p),
        "jetnet_pairwise_mannwhitney": mw_pairs,
        "uom_jetnet_vs_H0_smooth": uom_jn_vs_smooth,
        "uom_jetnet_vs_H0_perm": uom_jn_vs_perm,
        "uom_cms_data_vs_H0_smooth": uom_cms_vs_smooth,
        "uom_cms_data_vs_H0_perm": uom_cms_vs_perm,
        "cms_data_global_dims": {str(k): v for k, v in gride_cms_d["global_dims"].items()},
        "cms_data_dimful_global_dims": {str(k): v for k, v in gride_cms_d_dimful["global_dims"].items()},
        "cms_sim_global_dims": {str(k): v for k, v in gride_cms_s["global_dims"].items()},
        "cms_gen_global_dims": {str(k): v for k, v in gride_cms_g["global_dims"].items()},
        "cms_perm_global_dims": {str(k): v for k, v in gride_cms_perm["global_dims"].items()},
        "jnsm_class_means_k1_8": {
            c: float(np.mean(gride_jnsm["local_dims"][jn_labels == i, s_ref])) for i, c in enumerate(classes)
        },
        "jnsm_global_dims": {str(k): v for k, v in gride_jnsm["global_dims"].items()},
    }
    print(
        f"  [EST 1 DONE] JetNet GRIDE(k1=8) means: "
        + ", ".join(f"{c}={class_gride_stats[c]['mean']:.2f}" for c in classes)
        + f" | UoM var_ratio vs H0_smooth={uom_jn_vs_smooth['var_ratio']:.2f} (p={uom_jn_vs_smooth['p_perm']:.4g})"
    )
    print(
        f"  [CMS H1c] Global GRIDE(k1=8): Data={gride_cms_d['global_dims'][8]:.2f}, "
        f"Sim={gride_cms_s['global_dims'][8]:.2f}, Gen={gride_cms_g['global_dims'][8]:.2f}, "
        f"Data(dimful)={gride_cms_d_dimful['global_dims'][8]:.2f}"
    )

    # =========================================================================
    # STAGE 3: CALIBRATION CHECK #2 + ESTIMATOR 2 (EXACT-JACREV FLIPD & SVD)
    # =========================================================================
    print("\n[STAGE 3] Calibration Check #2 & Estimator 2 (Exact-jacrev FLIPD + Stanczuk SVD)...")
    t0 = time.time()
    calib_diff = calibrate_diffusion_lid_synthetic(
        dims_true=[3, 6, 10, 15], ambient_D=36, n_samples=6000, sigma_eval=0.08, device=device, seed=SEED
    )
    summary["calibrations"]["diffusion_synthetic"] = calib_diff

    # Train EDM score network on JetNet30 EFP space (30,000 jets)
    print("  Training EDM score network on JetNet30 IRC-safe EFP space (30,000 jets, D=36)...")
    model_jn, tr_jn = train_edm_denoiser(
        Z_jn_full, epochs=90, batch_size=512, hidden=256, n_blocks=4,
        sigma_min=0.015, sigma_max=5.0, device=device, seed=SEED,
    )
    eval_jn = compute_exact_flipd_and_stanczuk_svd(
        model_jn, Z_jn_core, sigma_eval=0.08, k_probe=128, batch_size=256, device=device, seed=SEED,
    )

    # Also train EDM on H0_smooth in EFP space (matched to global FLIPD mean dimension)
    d_efp_ref = max(3, int(round(float(np.mean(eval_jn["flipd"])))))
    Z_null_smooth = generate_null_smooth_manifold_efp(Z_jn_full, d_intrinsic=d_efp_ref, seed=SEED + 40)
    model_null, _ = train_edm_denoiser(
        Z_null_smooth, epochs=80, batch_size=512, hidden=256, n_blocks=4,
        sigma_min=0.015, sigma_max=5.0, device=device, seed=SEED + 41,
    )
    eval_null_smooth = compute_exact_flipd_and_stanczuk_svd(
        model_null, Z_null_smooth[:4000], sigma_eval=0.08, k_probe=128, batch_size=256, device=device, seed=SEED + 41,
    )

    # Train EDM on JetNet-Smeared & JetNet-Perm for H1c / H0_perm comparisons
    model_jnsm, _ = train_edm_denoiser(Z_jnsm, epochs=80, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED + 42)
    eval_jnsm = compute_exact_flipd_and_stanczuk_svd(model_jnsm, Z_jnsm, sigma_eval=0.08, k_probe=128, device=device, seed=SEED + 42)

    model_jnperm, _ = train_edm_denoiser(Z_jn_perm, epochs=80, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED + 43)
    eval_jnperm = compute_exact_flipd_and_stanczuk_svd(model_jnperm, Z_jn_perm, sigma_eval=0.08, k_probe=128, device=device, seed=SEED + 43)

    # Train EDM separately on CMS Real Data, CMS SIM, and CMS GEN (6,000 jets each)
    print("  Training EDM score networks on CMS 2011A Real Data, SIM, and GEN...")
    model_cms_d, _ = train_edm_denoiser(Z_cms_d, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 50)
    eval_cms_d = compute_exact_flipd_and_stanczuk_svd(model_cms_d, Z_cms_d, sigma_eval=0.08, k_probe=128, device=device, seed=SEED + 50)

    model_cms_s, _ = train_edm_denoiser(Z_cms_s, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 51)
    eval_cms_s = compute_exact_flipd_and_stanczuk_svd(model_cms_s, Z_cms_s, sigma_eval=0.08, k_probe=128, device=device, seed=SEED + 51)

    model_cms_g, _ = train_edm_denoiser(Z_cms_g, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 52)
    eval_cms_g = compute_exact_flipd_and_stanczuk_svd(model_cms_g, Z_cms_g, sigma_eval=0.08, k_probe=128, device=device, seed=SEED + 52)

    # Cross-estimator concordance & class-stratified diffusion stats
    rho_cross, p_cross = spearmanr(lid_jn_g, eval_jn["flipd"])
    rho_cross_svd, p_cross_svd = spearmanr(lid_jn_g, eval_jn["stanczuk_svd_soft"])
    rho_cms_cross, p_cms_cross = spearmanr(lid_cms_d_g, eval_cms_d["flipd"])

    uom_flipd_vs_smooth = union_of_manifolds_variance_test(eval_jn["flipd"], eval_null_smooth["flipd"], n_perm=2000, seed=SEED)
    uom_flipd_vs_perm = union_of_manifolds_variance_test(eval_jn["flipd"], eval_jnperm["flipd"], n_perm=2000, seed=SEED + 1)

    class_flipd_stats = {}
    sv_spectra_by_group = {}
    for cid, cname in enumerate(classes):
        m = jn_labels == cid
        class_flipd_stats[cname] = {
            "flipd_mean": float(np.mean(eval_jn["flipd"][m])),
            "flipd_std": float(np.std(eval_jn["flipd"][m])),
            "stanczuk_soft_mean": float(np.mean(eval_jn["stanczuk_svd_soft"][m])),
            "stanczuk_thresh_mean": float(np.mean(eval_jn["stanczuk_svd_thresh"][m])),
            "jnsm_flipd_mean": float(np.mean(eval_jnsm["flipd"][m])),
        }
    # Recompute mean SVD spectra per class on small 500-jet subsets for Fig 5
    for cid, cname in enumerate(classes):
        idx_c = np.where(jn_labels == cid)[0][:500]
        sv_spectra_by_group[cname] = compute_exact_flipd_and_stanczuk_svd(
            model_jn, Z_jn_core[idx_c], sigma_eval=0.08, k_probe=128, device=device, seed=SEED
        )["sv_spectra_mean"]
    sv_spectra_by_group["cms_data"] = eval_cms_d["sv_spectra_mean"]
    sv_spectra_by_group["H0_smooth"] = eval_null_smooth["sv_spectra_mean"]

    summary["estimator2_diffusion"] = {
        "train_jetnet_loss": tr_jn["final_loss"],
        "jetnet_class_stats": class_flipd_stats,
        "cross_estimator_spearman_gride_vs_flipd": {"rho": float(rho_cross), "p": float(p_cross)},
        "cross_estimator_spearman_gride_vs_stanczuk_soft": {"rho": float(rho_cross_svd), "p": float(p_cross_svd)},
        "cms_data_cross_estimator_spearman": {"rho": float(rho_cms_cross), "p": float(p_cms_cross)},
        "uom_flipd_vs_H0_smooth": uom_flipd_vs_smooth,
        "uom_flipd_vs_H0_perm": uom_flipd_vs_perm,
        "cms_data_flipd": {"mean": float(np.mean(eval_cms_d["flipd"])), "std": float(np.std(eval_cms_d["flipd"])), "stanczuk_soft": float(np.mean(eval_cms_d["stanczuk_svd_soft"]))},
        "cms_sim_flipd": {"mean": float(np.mean(eval_cms_s["flipd"])), "std": float(np.std(eval_cms_s["flipd"])), "stanczuk_soft": float(np.mean(eval_cms_s["stanczuk_svd_soft"]))},
        "cms_gen_flipd": {"mean": float(np.mean(eval_cms_g["flipd"])), "std": float(np.std(eval_cms_g["flipd"])), "stanczuk_soft": float(np.mean(eval_cms_g["stanczuk_svd_soft"]))},
    }
    print(
        f"  [EST 2 DONE in {time.time()-t0:.1f}s] FLIPD means: "
        + ", ".join(f"{c}={class_flipd_stats[c]['flipd_mean']:.2f}" for c in classes)
        + f" | Cross rho_S(GRIDE, FLIPD)={rho_cross:.3f} (p={p_cross:.2e})"
    )

    # =========================================================================
    # STAGE 4: CALIBRATION CHECK #3 + ESTIMATOR 3 (EXACT-EMD LOCAL TOPOLOGY)
    # =========================================================================
    print("\n[STAGE 4] Calibration Check #3 & Estimator 3 (Exact-LP-EMD Local Persistent Homology)...")
    t0 = time.time()
    calib_topo = calibrate_topology_stratified_toy(n_points=3000, n_eval=400, seed=SEED)
    summary["calibrations"]["topology_toy"] = calib_topo

    rng = np.random.default_rng(SEED + 60)
    # Stratified landmark selection on JetNet30: 250 per class = 1,250 landmarks spanning tau21 quantiles
    jn_lm_list = []
    for cid in range(5):
        c_idx = np.where(jn_labels == cid)[0]
        # Stratify by tau21 so we cover low, transition-boundary, and high tau21 evenly!
        ord_tau = c_idx[np.argsort(jn_obs["tau21"][c_idx])]
        pick = ord_tau[np.linspace(0, len(ord_tau) - 1, 250, dtype=int)]
        jn_lm_list.append(pick)
    jn_landmarks = np.concatenate(jn_lm_list)

    cms_d_lm = rng.choice(len(cms_d_x), size=600, replace=False)
    cms_s_lm = rng.choice(len(cms_s_x), size=450, replace=False)
    cms_g_lm = rng.choice(len(cms_g_x), size=450, replace=False)
    jnsm_lm = jn_landmarks[::2]  # 625 matched smeared landmarks
    null_sm_lm = rng.choice(len(sm_null_x), size=500, replace=False)
    jn_perm_lm = rng.choice(6000, size=500, replace=False)

    print(f"  Running 100% exact LP EMD (`ot.emd2`) + ripser(maxdim=2) across {len(jn_landmarks)+600+450+450+len(jnsm_lm)+500+500} landmarks...")
    topo_jn = run_exact_emd_local_topology(jn_x, jn_y, jn_z, gride_jn["nn_idx"], jn_landmarks, k_neighbors=48, R=0.8, n_workers=n_workers)
    topo_cms_d = run_exact_emd_local_topology(cms_d_x, cms_d_y, cms_d_z, gride_cms_d["nn_idx"], cms_d_lm, k_neighbors=48, R=0.5, n_workers=n_workers)
    topo_cms_s = run_exact_emd_local_topology(cms_s_x, cms_s_y, cms_s_z, gride_cms_s["nn_idx"], cms_s_lm, k_neighbors=48, R=0.5, n_workers=n_workers)
    topo_cms_g = run_exact_emd_local_topology(cms_g_x, cms_g_y, cms_g_z, gride_cms_g["nn_idx"], cms_g_lm, k_neighbors=48, R=0.5, n_workers=n_workers)
    topo_jnsm = run_exact_emd_local_topology(jnsm_x, jnsm_y, jnsm_z, gride_jnsm["nn_idx"], jnsm_lm, k_neighbors=48, R=0.8, n_workers=n_workers)
    topo_null_sm = run_exact_emd_local_topology(sm_null_x, sm_null_y, sm_null_z, gride_null_smooth["nn_idx"], null_sm_lm, k_neighbors=48, R=0.8, n_workers=n_workers)
    topo_jn_perm = run_exact_emd_local_topology(jn_perm_x[:6000], jn_perm_y[:6000], jn_perm_z[:6000], gride_jn_perm["nn_idx"], jn_perm_lm, k_neighbors=48, R=0.8, n_workers=n_workers)

    # Also compute Euclidean EFP local topology on JetNet landmarks & H0_smooth EFP landmarks for cross-metric verification
    topo_jn_efp = run_euclidean_local_topology(Z_jn_core, jn_landmarks, k_neighbors=48, n_workers=n_workers)
    topo_null_efp = run_euclidean_local_topology(Z_null_smooth[:6000], null_sm_lm, k_neighbors=48, n_workers=n_workers)

    # Correlations with IRC prong-splitting observables (H1b) + partial correlations controlling for mass & multiplicity
    jn_lm_labels = jn_labels[jn_landmarks]
    sing_jn = topo_jn["singularity_score"]
    irc_corrs_jn = {}
    cov_jn = np.column_stack([jn_obs["m_over_pt"][jn_landmarks], jn_obs["n_const"][jn_landmarks]])
    for obs_k in ["tau21", "tau32", "zg", "m_sd_over_pt", "girth", "m_over_pt", "n_const"]:
        v_obs = jn_obs[obs_k][jn_landmarks]
        r_s, p_s = spearmanr(sing_jn, v_obs)
        r_part, p_part = partial_spearman(sing_jn, v_obs, cov_jn) if obs_k not in ("m_over_pt", "n_const") else (r_s, p_s)
        irc_corrs_jn[obs_k] = {
            "spearman_rho": float(r_s), "p": float(p_s),
            "partial_rho_ctrl_mass_nconst": float(r_part), "partial_p": float(p_part),
        }

    irc_corrs_cms = {}
    cov_cms = np.column_stack([cms_d_obs["m_over_pt"][cms_d_lm], cms_d_obs["n_const"][cms_d_lm]])
    for obs_k in ["tau21", "tau32", "zg", "m_sd_over_pt", "girth", "m_over_pt", "n_const"]:
        v_obs = cms_d_obs[obs_k][cms_d_lm]
        r_s, p_s = spearmanr(topo_cms_d["singularity_score"], v_obs)
        r_part, p_part = partial_spearman(topo_cms_d["singularity_score"], v_obs, cov_cms) if obs_k not in ("m_over_pt", "n_const") else (r_s, p_s)
        irc_corrs_cms[obs_k] = {
            "spearman_rho": float(r_s), "p": float(p_s),
            "partial_rho_ctrl_mass_nconst": float(r_part), "partial_p": float(p_part),
        }

    # Mann-Whitney tests: JetNet & CMS Real Data singularity scores vs H0_smooth & H0_perm
    u_jn_sm, p_jn_sm = mannwhitneyu(sing_jn, topo_null_sm["singularity_score"], alternative="two-sided")
    u_cms_sm, p_cms_sm = mannwhitneyu(topo_cms_d["singularity_score"], topo_null_sm["singularity_score"], alternative="two-sided")
    u_jn_efp_sm, p_jn_efp_sm = mannwhitneyu(topo_jn_efp["singularity_score"], topo_null_efp["singularity_score"], alternative="two-sided")
    u_cms_gd, p_cms_gd = mannwhitneyu(topo_cms_g["singularity_score"], topo_cms_d["singularity_score"], alternative="two-sided")

    # Unsupervised multi-prong stratification AUROC (W/Z/t = 1 vs q/g = 0, ZERO labels used!)
    y_mp = (jn_lm_labels >= 2).astype(int)
    s_gride = lid_jn_g[jn_landmarks]
    s_flipd = eval_jn["flipd"][jn_landmarks]
    s_svd = eval_jn["stanczuk_svd_soft"][jn_landmarks]
    s_topo = sing_jn

    def zscore(a):
        return (a - np.mean(a)) / max(np.std(a), 1e-8)

    # Purely unsupervised standardized geometric sum (sign-aligned to higher LID)
    s_comb = zscore(s_gride) + zscore(s_flipd) + 0.5 * zscore(s_topo)
    auc_gride = float(roc_auc_score(y_mp, s_gride))
    auc_flipd = float(roc_auc_score(y_mp, s_flipd))
    auc_svd = float(roc_auc_score(y_mp, s_svd))
    auc_topo = float(roc_auc_score(y_mp, s_topo))
    auc_comb = float(roc_auc_score(y_mp, s_comb))

    # Also test 3-prong top vs 1-prong quark/gluon unsupervised AUROC
    m_qt = (jn_lm_labels == 0) | (jn_lm_labels == 1) | (jn_lm_labels == 4)
    y_top = (jn_lm_labels[m_qt] == 4).astype(int)
    auc_top_comb = float(roc_auc_score(y_top, s_comb[m_qt]))
    auc_top_flipd = float(roc_auc_score(y_top, s_flipd[m_qt]))
    auc_top_gride = float(roc_auc_score(y_top, s_gride[m_qt]))

    topo_class_stats = {}
    for cid, cname in enumerate(classes):
        mm = jn_lm_labels == cid
        topo_class_stats[cname] = {
            "singularity_mean": float(np.mean(sing_jn[mm])),
            "singularity_std": float(np.std(sing_jn[mm])),
            "h0_max_mean": float(np.mean(topo_jn["h0_max"][mm])),
            "h1_tot_mean": float(np.mean(topo_jn["h1_tot"][mm])),
            "h2_tot_mean": float(np.mean(topo_jn["h2_tot"][mm])),
        }

    summary["estimator3_topology"] = {
        "n_landmarks": {"jetnet": len(jn_landmarks), "cms_data": len(cms_d_lm), "cms_sim": len(cms_s_lm), "cms_gen": len(cms_g_lm), "H0_smooth": len(null_sm_lm)},
        "jetnet_class_stats": topo_class_stats,
        "group_means_emd": {
            "jetnet_all": float(np.mean(sing_jn)),
            "jetnet_smeared": float(np.mean(topo_jnsm["singularity_score"])),
            "cms_data": float(np.mean(topo_cms_d["singularity_score"])),
            "cms_sim": float(np.mean(topo_cms_s["singularity_score"])),
            "cms_gen": float(np.mean(topo_cms_g["singularity_score"])),
            "H0_smooth_emd": float(np.mean(topo_null_sm["singularity_score"])),
            "H0_perm_emd": float(np.mean(topo_jn_perm["singularity_score"])),
        },
        "group_means_efp": {
            "jetnet_efp": float(np.mean(topo_jn_efp["singularity_score"])),
            "H0_smooth_efp": float(np.mean(topo_null_efp["singularity_score"])),
            "p_jetnet_vs_H0_smooth_efp": float(p_jn_efp_sm),
        },
        "tests_vs_nulls": {
            "p_jetnet_vs_H0_smooth_emd": float(p_jn_sm),
            "p_cms_data_vs_H0_smooth_emd": float(p_cms_sm),
            "p_cms_gen_vs_cms_data_emd": float(p_cms_gd),
        },
        "irc_correlations_jetnet": irc_corrs_jn,
        "irc_correlations_cms_data": irc_corrs_cms,
        "unsupervised_multiprong_auroc": {
            "WZt_vs_qg_gride": auc_gride,
            "WZt_vs_qg_flipd": auc_flipd,
            "WZt_vs_qg_stanczuk_svd": auc_svd,
            "WZt_vs_qg_topology": auc_topo,
            "WZt_vs_qg_combined": auc_comb,
            "top_vs_qg_gride": auc_top_gride,
            "top_vs_qg_flipd": auc_top_flipd,
            "top_vs_qg_combined": auc_top_comb,
        },
    }
    print(
        f"  [EST 3 DONE in {time.time()-t0:.1f}s] Singularity means: JetNet={np.mean(sing_jn):.3f}, "
        f"CMS_Data={np.mean(topo_cms_d['singularity_score']):.3f}, CMS_Gen={np.mean(topo_cms_g['singularity_score']):.3f}, "
        f"H0_smooth={np.mean(topo_null_sm['singularity_score']):.3f} (p={p_jn_sm:.2e})"
    )
    print(
        f"  [UNSUP AUROC W/Z/t vs q/g] GRIDE={auc_gride:.3f}, FLIPD={auc_flipd:.3f}, "
        f"Topo={auc_topo:.3f}, Combined={auc_comb:.3f} | Top vs q/g Combined={auc_top_comb:.3f}"
    )

    # =========================================================================
    # STAGE 5: SAVE METRICS & GENERATE PUBLICATION FIGURES
    # =========================================================================
    summary["metadata"]["total_runtime_sec"] = round(time.time() - t_start, 2)
    out_json = res_dir / "summary_metrics.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[STAGE 5] Saved complete summary_metrics.json to {out_json}")

    print("  Generating 5 publication-grade figures (.png + .pdf)...")
    plot_fig1_calibration(summary["calibrations"], fig_dir)

    plot_fig2_jetnet_stratification({
        "labels": jn_labels,
        "scales_k1": scales_k1,
        "median_Q": {str(k): v for k, v in gride_jn["median_Q"].items()},
        "local_gride": gride_jn["local_dims"],
        "null_smooth_gride": gride_null_smooth["local_dims"],
        "null_smooth_Q": np.array([gride_null_smooth["median_Q"][k] for k in scales_k1]),
        "flipd": eval_jn["flipd"],
        "stanczuk_soft": eval_jn["stanczuk_svd_soft"],
        "cross_estimator_spearman": float(rho_cross),
    }, fig_dir)

    plot_fig3_topology_and_irc({
        "group_names": ["q", "g", "w", "z", "t", "CMS Data", "CMS Gen", "H0_smooth", "H0_perm"],
        "group_scores": {
            "q": sing_jn[jn_lm_labels == 0],
            "g": sing_jn[jn_lm_labels == 1],
            "w": sing_jn[jn_lm_labels == 2],
            "z": sing_jn[jn_lm_labels == 3],
            "t": sing_jn[jn_lm_labels == 4],
            "CMS Data": topo_cms_d["singularity_score"],
            "CMS Gen": topo_cms_g["singularity_score"],
            "H0_smooth": topo_null_sm["singularity_score"],
            "H0_perm": topo_jn_perm["singularity_score"],
        },
        "jetnet_lm_obs": {k: v[jn_landmarks] for k, v in jn_obs.items()},
        "jetnet_lm_sing": sing_jn,
        "unsup_y_multiprong": y_mp,
        "unsup_score_gride": s_gride,
        "unsup_score_flipd": s_flipd,
        "unsup_score_topo": s_topo,
        "unsup_score_combined": s_comb,
    }, fig_dir)

    def _cms_curve(gr):
        return {
            "Q": np.array([gr["median_Q"][k] for k in scales_k1]),
            "gride_mean": np.mean(gr["local_dims"], axis=0),
            "gride_sem": np.std(gr["local_dims"], axis=0) / np.sqrt(len(gr["local_dims"])),
        }

    plot_fig4_detector_smearing({
        "cms_data": _cms_curve(gride_cms_d),
        "cms_sim": _cms_curve(gride_cms_s),
        "cms_gen": _cms_curve(gride_cms_g),
        "cms_perm": _cms_curve(gride_cms_perm),
        "jn_truth_class_gride": [float(np.mean(gride_jn["local_dims"][jn_labels == i, s_ref])) for i in range(5)],
        "jn_smear_class_gride": [float(np.mean(gride_jnsm["local_dims"][jn_labels == i, s_ref])) for i in range(5)],
    }, fig_dir)

    plot_fig5_normal_bundle_spectra(sv_spectra_by_group, fig_dir)
    print(f"[ALL DONE] Total wall time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
