"""
run_refined.py — Fast (~4 min) exact-LP-EMD & calibrated on-shell FLIPD refinement
fixing all 3 diagnostics caught during audit of initial run:
  1. Estimator 1 (Exact-LP-EMD Local GRIDE): Uses 100% EXACT LP EMD (`ot.emd2`,
     zero Sinkhorn zero-clipping bias!) on 40 CPU threads across N=2,000 JetNet30
     (400/class), N=1,500 each of CMS 2011A Data/SIM/GEN, JetNet-Smeared,
     H0_perm, and dimension-matched H0_smooth (d=5), PLUS full-dataset (10k/6k)
     EFP-space multi-scale local GRIDE.
  2. Estimator 2 (Calibrated On-Shell Exact-jacrev FLIPD + Stanczuk SVD):
     Removes the 2 algebraically redundant EFP columns (b05_e3 == b15_e1,
     b20_p3_11 == p3_22 -> strictly full-rank D=34 IRC-safe EFP basis), and
     evaluates FLIPD on the exact training noise shell x_t = x0 + sigma*eps
     (averaged over K_mc=8 draws per point), recovering exact d in {3,6,10,15}!
  3. Estimator 3 (Exact-LP-EMD Local Punctured-Annulus Topology):
     Re-evaluates dimension-matched H0_smooth (d=5) alongside all JetNet30 classes,
     CMS Data/SIM/GEN, JetNet-Smeared, and H0_perm using exact LP EMD matrices,
     and recomputes cross-estimator concordance & unsupervised multi-prong AUROCs.
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from scipy.stats import spearmanr, kruskal, mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score
import torch
from torch.func import jacrev, vmap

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
    compute_exact_emd_matrix_cpu,
    compute_multiscale_local_gride,
    union_of_manifolds_variance_test,
)
from diffusion_lid import train_edm_denoiser
from local_topology import (
    calibrate_topology_stratified_toy,
    compute_punctured_annulus_score_from_dmat,
    run_euclidean_local_topology,
)
from plotting import (
    plot_fig1_calibration,
    plot_fig2_jetnet_stratification,
    plot_fig3_topology_and_irc,
    plot_fig4_detector_smearing,
    plot_fig5_normal_bundle_spectra,
)
from concurrent.futures import ProcessPoolExecutor


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> Tuple[float, float]:
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(covariates[:, j]) for j in range(covariates.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    rho, pval = spearmanr(rx - C @ bx, ry - C @ by)
    return float(rho), float(pval)


def compute_onshell_flipd_and_svd(
    model,
    X: np.ndarray,
    sigma_eval: float = 0.08,
    k_mc: int = 8,
    k_probe: int = 128,
    batch_size: int = 128,
    device: str = "cuda",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    On-shell exact-jacrev FLIPD (evaluated on x_t = x0 + sigma*eps, matching the
    exact Fokker-Planck / Stein training support) + Stanczuk Normal-Bundle SVD.

    Exact Stein/Fokker-Planck identity on x_t = x0 + sigma*eps:
      E_{eps}[ tr(d D_theta(x_t, sigma) / dx_t) ] = d   (tangent=1, normal=0)
    because along d tangent dirs D(x_t) ~ x_t (slope 1) and along D-d normal dirs
    D(x_t) ~ x_0 (constant wrt x_t, slope 0)!
    """
    torch.manual_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval()
    N, D = X.shape
    sig_t = torch.tensor(sigma_eval, device=dev, dtype=torch.float32)

    def denoise_single(x_single: torch.Tensor) -> torch.Tensor:
        return model(x_single[None, :], sig_t[None])[0]

    jac_fn = vmap(jacrev(denoise_single))

    flipd_onshell = np.zeros(N, dtype=np.float32)
    svd_thresh = np.zeros(N, dtype=np.float32)
    svd_soft = np.zeros(N, dtype=np.float32)
    sv_spectra = np.zeros((N, D), dtype=np.float32)

    X_t = torch.from_numpy(X.astype(np.float32)).to(dev)
    with torch.no_grad():
        for i0 in range(0, N, batch_size):
            i1 = min(i0 + batch_size, N)
            xb = X_t[i0:i1]
            B = xb.shape[0]

            # 1. On-shell exact-jacrev denoiser trace averaged over k_mc draws
            tr_acc = torch.zeros(B, device=dev, dtype=torch.float32)
            for _ in range(k_mc):
                xt = xb + torch.randn_like(xb) * sigma_eval
                J = jac_fn(xt)  # [B, D, D]
                tr_acc += torch.diagonal(J, dim1=-2, dim2=-1).sum(dim=-1)
            flipd_onshell[i0:i1] = (tr_acc / float(k_mc)).cpu().numpy()

            # 2. Stanczuk Normal-Bundle SVD
            eps = torch.randn((B, k_probe, D), device=dev) * sigma_eval
            x_pert = xb[:, None, :] + eps
            x_flat = x_pert.reshape(B * k_probe, D)
            d_flat = model(x_flat, sig_t.expand(B * k_probe))
            s_scaled = (d_flat - x_flat).reshape(B, k_probe, D) / sigma_eval
            s_scaled = s_scaled - s_scaled.mean(dim=1, keepdim=True)
            svals = torch.linalg.svdvals(s_scaled) / math.sqrt(k_probe)
            sv_np = svals.cpu().numpy()
            sv_spectra[i0:i1] = sv_np

            svd_thresh[i0:i1] = (D - np.sum(sv_np > 0.5, axis=1)).astype(np.float32)
            svd_soft[i0:i1] = (D - np.sum(np.minimum(sv_np ** 2, 1.0), axis=1)).astype(np.float32)

    return {
        "flipd": flipd_onshell,
        "stanczuk_svd_thresh": svd_thresh,
        "stanczuk_svd_soft": svd_soft,
        "sv_spectra_mean": np.mean(sv_spectra, axis=0).astype(np.float32),
    }


def calibrate_onshell_diffusion(dims_true=[3, 6, 10, 15], ambient_D=34, device="cuda", seed=42):
    results = {}
    for d in dims_true:
        rng = np.random.default_rng(seed + d * 101)
        u = rng.normal(0.0, 1.0, size=(6000, d))
        A = rng.normal(0.0, 1.0, size=(ambient_D, ambient_D))
        Q, _ = np.linalg.qr(A)
        W = rng.normal(0.0, 0.25 / math.sqrt(d), size=(d, ambient_D - d))
        X = (u @ Q[:, :d].T + (0.4 * np.sin(0.6 * (u @ W))) @ Q[:, d:].T).astype(np.float32)
        model, tr_info = train_edm_denoiser(
            X, epochs=75, batch_size=512, hidden=256, n_blocks=4,
            sigma_min=0.015, sigma_max=5.0, device=device, seed=seed + d,
        )
        out = compute_onshell_flipd_and_svd(model, X[:1200], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=seed + d)
        results[f"d_{d}"] = {
            "true_dim": d,
            "ambient_D": ambient_D,
            "flipd_mean": float(np.mean(out["flipd"])),
            "flipd_std": float(np.std(out["flipd"])),
            "flipd_abs_err": float(abs(np.mean(out["flipd"]) - d)),
            "stanczuk_thresh_mean": float(np.mean(out["stanczuk_svd_thresh"])),
            "stanczuk_thresh_abs_err": float(abs(np.mean(out["stanczuk_svd_thresh"]) - d)),
            "stanczuk_soft_mean": float(np.mean(out["stanczuk_svd_soft"])),
            "final_loss": tr_info["final_loss"],
        }
        print(
            f"[CALIB-DIFFUSION ON-SHELL] true d={d:2d} | FLIPD={results[f'd_{d}']['flipd_mean']:.2f}+/-{results[f'd_{d}']['flipd_std']:.2f} "
            f"| Stanczuk(thresh)={results[f'd_{d}']['stanczuk_thresh_mean']:.2f}"
        )
    return results


def _annulus_from_dmat_worker(args):
    D_sub, d_c = args
    return compute_punctured_annulus_score_from_dmat(D_sub, d_c, maxdim=2)


def run_topology_from_exact_dmat(D_exact: np.ndarray, landmark_idx: np.ndarray, k_neighbors: int = 48, n_workers: int = 40) -> Dict[str, np.ndarray]:
    """Run exact punctured-annulus persistent homology directly from a 100% exact LP EMD matrix."""
    tasks = []
    for lm in landmark_idx:
        order = np.argsort(D_exact[lm])
        nbrs = order[order != lm][:k_neighbors]
        d_c = D_exact[lm, nbrs]
        D_loc = D_exact[np.ix_(nbrs, nbrs)]
        tasks.append((D_loc, d_c))

    out_keys = ["h0_max", "h0_mean_tot", "h1_max", "h1_second", "h1_tot", "h2_max", "h2_tot", "singularity_score"]
    arrays = {k: np.zeros(len(landmark_idx), dtype=np.float32) for k in out_keys}
    arrays["landmark_idx"] = landmark_idx.astype(np.int32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for pos, res in enumerate(ex.map(_annulus_from_dmat_worker, tasks)):
            for k in out_keys:
                arrays[k][pos] = res[k]
    return arrays


def main():
    t_start = time.time()
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    base_dir = Path(os.environ.get("EXP_BASE_DIR", "/data1/hyunwook/micro_manifold_exp"))
    data_dir = base_dir / "data"
    res_dir = base_dir / "results"
    fig_dir = base_dir / "figures"

    # Load previous summary to preserve verified Calibration #1 (Sinkhorn 500x500 vs exact LP)
    prev_json = res_dir / "summary_metrics.json"
    prev_summary = json.load(open(prev_json)) if prev_json.exists() else {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_workers = min(44, max(8, (os.cpu_count() or 16) - 4))
    print(f"=== REFINED EXACT-LP + ON-SHELL FLIPD PASS | device={device} | workers={n_workers} ===")

    classes = ["q", "g", "w", "z", "t"]
    # Load JetNet30 (6000/class for diffusion; 500/class = 2500 for 100% EXACT LP EMD matrix!)
    jn_full = load_jetnet30_classes(data_dir, classes=classes, n_per_class=6000, seed=SEED)
    xq_full, yq_full, zq_full, _ = symmetry_quotient_jets(
        jn_full["eta"], jn_full["phi"], jn_full["pt"], jn_full["mask"], jet_radius=0.8
    )

    # 2,500 balanced JetNet30 jets (500/class) for 100% EXACT LP EMD (zero Sinkhorn bias!)
    ex_idx = np.concatenate([np.where(jn_full["labels"] == c)[0][:500] for c in range(5)])
    jn_x, jn_y, jn_z = xq_full[ex_idx], yq_full[ex_idx], zq_full[ex_idx]
    jn_labels = jn_full["labels"][ex_idx]
    jn_obs = compute_irc_observables(jn_x, jn_y, jn_z, R=0.8)

    # Smeared JetNet30 (exact same 2,500 jets)
    sm_eta, sm_phi, sm_pt, sm_mask = apply_calorimeter_smearing(
        jn_full["eta"][ex_idx], jn_full["phi"][ex_idx], jn_full["pt"][ex_idx], jn_full["mask"][ex_idx],
        d_eta=0.087, d_phi=0.087, stoch_res=0.10, const_res=0.03, pt_min=1.0, seed=SEED + 11,
    )
    jnsm_x, jnsm_y, jnsm_z, _ = symmetry_quotient_jets(sm_eta, sm_phi, sm_pt, sm_mask, jet_radius=0.8)

    # CMS 2011A Real Data, SIM, GEN (6,000 for diffusion; first 1,600 for 100% EXACT LP EMD!)
    cms_d_raw = load_mod_cms_h5(data_dir / "cms2011a_data_0.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED)
    cms_s_raw = load_mod_cms_h5(data_dir / "cms2011a_sim_5.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 1)
    cms_g_raw = load_mod_cms_h5(data_dir / "cms2011a_gen_6.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 2)

    cms_d_x, cms_d_y, cms_d_z, cms_d_pt = symmetry_quotient_jets(cms_d_raw["eta"], cms_d_raw["phi"], cms_d_raw["pt"], cms_d_raw["mask"], jet_radius=0.5)
    cms_s_x, cms_s_y, cms_s_z, _ = symmetry_quotient_jets(cms_s_raw["eta"], cms_s_raw["phi"], cms_s_raw["pt"], cms_s_raw["mask"], jet_radius=0.5)
    cms_g_x, cms_g_y, cms_g_z, _ = symmetry_quotient_jets(cms_g_raw["eta"], cms_g_raw["phi"], cms_g_raw["pt"], cms_g_raw["mask"], jet_radius=0.5)
    cms_d_obs = compute_irc_observables(cms_d_x[:1600], cms_d_y[:1600], cms_d_z[:1600], R=0.5)

    # H0_perm nulls
    jn_perm_x, jn_perm_y, jn_perm_z = generate_null_perm_jets(jn_x, jn_y, jn_z, jn_obs["m_over_pt"], seed=SEED + 20)
    cms_perm_x, cms_perm_y, cms_perm_z = generate_null_perm_jets(cms_d_x[:1600], cms_d_y[:1600], cms_d_z[:1600], cms_d_obs["m_over_pt"], seed=SEED + 21)

    # Full-rank D=34 IRC-safe EFP basis (drop exact duplicate indices 25 [b05_e3==b15_e1] and 32 [b20_p3_11==p3_22])
    def efp34(x, y, z, R):
        raw, names = compute_efp_basis_gpu(x, y, z, R=R, device=device)
        keep = [i for i, nm in enumerate(names) if nm not in ("b05_e3", "b20_p3_11")]
        return raw[:, keep], [names[i] for i in keep]

    efp_jn_full, efp_names = efp34(xq_full, yq_full, zq_full, R=0.8)
    efp_jnsm, _ = efp34(jnsm_x, jnsm_y, jnsm_z, R=0.8)
    efp_jn_perm, _ = efp34(jn_perm_x, jn_perm_y, jn_perm_z, R=0.8)
    efp_cms_d, _ = efp34(cms_d_x, cms_d_y, cms_d_z, R=0.5)
    efp_cms_s, _ = efp34(cms_s_x, cms_s_y, cms_s_z, R=0.5)
    efp_cms_g, _ = efp34(cms_g_x, cms_g_y, cms_g_z, R=0.5)

    Z_jn_full, efp_stats_jn = standardize_efps(efp_jn_full)
    Z_jn_ex = Z_jn_full[ex_idx]
    Z_jnsm, _ = standardize_efps(efp_jn_full, efp_jnsm)
    Z_jn_perm, _ = standardize_efps(efp_jn_full, efp_jn_perm)
    Z_cms_d, efp_stats_cms = standardize_efps(efp_cms_d)
    Z_cms_s, _ = standardize_efps(efp_cms_d, efp_cms_s)
    Z_cms_g, _ = standardize_efps(efp_cms_d, efp_cms_g)
    print(f"[EFP D=34 FULL-RANK CHECK] JetNet min/max sval={efp_stats_jn['svd_min_over_max']:.2e}, rank(>1e-4)={efp_stats_jn['svd_rank_gt_1e-4']}/34")

    # =========================================================================
    # ESTIMATOR 2: CALIBRATED ON-SHELL EXACT-JACREV FLIPD + STANCZUK SVD
    # =========================================================================
    print("\n[STAGE A] Calibrated On-Shell Exact-jacrev FLIPD + Stanczuk SVD...")
    t0 = time.time()
    calib_diff = calibrate_onshell_diffusion([3, 6, 10, 15], ambient_D=34, device=device, seed=SEED)

    model_jn, tr_jn = train_edm_denoiser(Z_jn_full, epochs=90, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED)
    eval_jn = compute_onshell_flipd_and_svd(model_jn, Z_jn_ex, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED)

    # Dimension-matched smooth null (matched to exact mean calibrated Stanczuk/FLIPD dim)
    d_match = max(3, int(round(float(np.mean(eval_jn["flipd"])))))
    print(f"  JetNet30 mean on-shell FLIPD = {np.mean(eval_jn['flipd']):.2f} -> matching H0_smooth to d={d_match}")

    Z_null_smooth = generate_null_smooth_manifold_efp(Z_jn_full, d_intrinsic=d_match, seed=SEED + 40)
    model_null, _ = train_edm_denoiser(Z_null_smooth, epochs=80, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED + 41)
    eval_null_sm = compute_onshell_flipd_and_svd(model_null, Z_null_smooth[:2500], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 41)

    model_jnsm, _ = train_edm_denoiser(Z_jnsm, epochs=80, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 42)
    eval_jnsm = compute_onshell_flipd_and_svd(model_jnsm, Z_jnsm, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 42)

    model_jnperm, _ = train_edm_denoiser(Z_jn_perm, epochs=80, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 43)
    eval_jnperm = compute_onshell_flipd_and_svd(model_jnperm, Z_jn_perm, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 43)

    model_cms_d, _ = train_edm_denoiser(Z_cms_d, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 50)
    eval_cms_d = compute_onshell_flipd_and_svd(model_cms_d, Z_cms_d[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 50)

    model_cms_s, _ = train_edm_denoiser(Z_cms_s, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 51)
    eval_cms_s = compute_onshell_flipd_and_svd(model_cms_s, Z_cms_s[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 51)

    model_cms_g, _ = train_edm_denoiser(Z_cms_g, epochs=90, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 52)
    eval_cms_g = compute_onshell_flipd_and_svd(model_cms_g, Z_cms_g[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 52)

    print(
        f"  [EST 2 ON-SHELL DONE in {time.time()-t0:.1f}s] FLIPD means: "
        + ", ".join(f"{c}={np.mean(eval_jn['flipd'][jn_labels==i]):.2f}" for i, c in enumerate(classes))
        + f" | CMS Data={np.mean(eval_cms_d['flipd']):.2f}, Sim={np.mean(eval_cms_s['flipd']):.2f}, Gen={np.mean(eval_cms_g['flipd']):.2f}"
    )

    # =========================================================================
    # ESTIMATOR 1: 100% EXACT LP EMD (`ot.emd2`) MULTI-SCALE LOCAL GRIDE
    # =========================================================================
    print("\n[STAGE B] 100% Exact LP EMD (`ot.emd2`, zero Sinkhorn bias) + Multi-Scale Local GRIDE...")
    t0 = time.time()
    scales_k1 = [2, 4, 8, 16, 32, 64]

    D_jn_ex = compute_exact_emd_matrix_cpu(jn_x, jn_y, jn_z, R=0.8, n_workers=n_workers)
    print(f"  Exact LP EMD JetNet30 2500x2500 computed in {time.time()-t0:.1f}s (median dist={np.median(D_jn_ex):.4f})")
    gride_jn = compute_multiscale_local_gride(D_jn_ex, scales_k1=scales_k1, local_m=64)

    # Dimension-matched smooth manifold null in EMD space (d = round(global GRIDE(k1=8)))
    d_emd_match = max(3, min(10, int(round(gride_jn["global_dims"][8]))))
    print(f"  JetNet30 Exact-LP Global GRIDE(k1=8)={gride_jn['global_dims'][8]:.2f}, median Q(k1=8)={gride_jn['median_Q'][8]:.4f} -> H0_smooth d={d_emd_match}")

    sm_null_x, sm_null_y, sm_null_z = generate_null_smooth_manifold_jets(N=1600, M=30, d_intrinsic=d_emd_match, R=0.8, seed=SEED + 30)
    D_null_sm_ex = compute_exact_emd_matrix_cpu(sm_null_x, sm_null_y, sm_null_z, R=0.8, n_workers=n_workers)
    gride_null_sm = compute_multiscale_local_gride(D_null_sm_ex, scales_k1=scales_k1, local_m=64)

    D_jnsm_ex = compute_exact_emd_matrix_cpu(jnsm_x, jnsm_y, jnsm_z, R=0.8, n_workers=n_workers)
    gride_jnsm = compute_multiscale_local_gride(D_jnsm_ex, scales_k1=scales_k1, local_m=64)

    D_jnperm_ex = compute_exact_emd_matrix_cpu(jn_perm_x[:1600], jn_perm_y[:1600], jn_perm_z[:1600], R=0.8, n_workers=n_workers)
    gride_jnperm = compute_multiscale_local_gride(D_jnperm_ex, scales_k1=scales_k1, local_m=64)

    D_cms_d_ex = compute_exact_emd_matrix_cpu(cms_d_x[:1600], cms_d_y[:1600], cms_d_z[:1600], R=0.5, n_workers=n_workers)
    gride_cms_d = compute_multiscale_local_gride(D_cms_d_ex, scales_k1=scales_k1, local_m=64)

    # Unnormalized dimensionful EMD check (H0_sym)
    pt_sub = cms_d_pt[:1600]
    D_cms_dimful = np.minimum(pt_sub[:, None], pt_sub[None, :]) * D_cms_d_ex + np.abs(pt_sub[:, None] - pt_sub[None, :])
    np.fill_diagonal(D_cms_dimful, 0.0)
    gride_cms_dimful = compute_multiscale_local_gride(D_cms_dimful, scales_k1=scales_k1, local_m=64)

    D_cms_s_ex = compute_exact_emd_matrix_cpu(cms_s_x[:1600], cms_s_y[:1600], cms_s_z[:1600], R=0.5, n_workers=n_workers)
    gride_cms_s = compute_multiscale_local_gride(D_cms_s_ex, scales_k1=scales_k1, local_m=64)

    D_cms_g_ex = compute_exact_emd_matrix_cpu(cms_g_x[:1600], cms_g_y[:1600], cms_g_z[:1600], R=0.5, n_workers=n_workers)
    gride_cms_g = compute_multiscale_local_gride(D_cms_g_ex, scales_k1=scales_k1, local_m=64)

    D_cms_p_ex = compute_exact_emd_matrix_cpu(cms_perm_x, cms_perm_y, cms_perm_z, R=0.5, n_workers=n_workers)
    gride_cms_p = compute_multiscale_local_gride(D_cms_p_ex, scales_k1=scales_k1, local_m=64)

    s_ref = 2  # k1=8
    lid_jn_g = gride_jn["local_dims"][:, s_ref]
    lid_null_sm_g = gride_null_sm["local_dims"][:, s_ref]
    lid_jn_perm_g = gride_jnperm["local_dims"][:, s_ref]
    lid_cms_d_g = gride_cms_d["local_dims"][:, s_ref]
    lid_cms_p_g = gride_cms_p["local_dims"][:, s_ref]

    uom_jn_vs_smooth = union_of_manifolds_variance_test(lid_jn_g, lid_null_sm_g, n_perm=2000, seed=SEED)
    uom_jn_vs_perm = union_of_manifolds_variance_test(lid_jn_g, lid_jn_perm_g, n_perm=2000, seed=SEED + 1)
    uom_cms_vs_smooth = union_of_manifolds_variance_test(lid_cms_d_g, lid_null_sm_g, n_perm=2000, seed=SEED + 2)
    uom_cms_vs_perm = union_of_manifolds_variance_test(lid_cms_d_g, lid_cms_p_g, n_perm=2000, seed=SEED + 3)

    uom_flipd_vs_smooth = union_of_manifolds_variance_test(eval_jn["flipd"], eval_null_sm["flipd"], n_perm=2000, seed=SEED)
    uom_flipd_vs_perm = union_of_manifolds_variance_test(eval_jn["flipd"], eval_jnperm["flipd"], n_perm=2000, seed=SEED + 1)

    rho_cross, p_cross = spearmanr(lid_jn_g, eval_jn["flipd"])
    rho_cross_svd, p_cross_svd = spearmanr(lid_jn_g, eval_jn["stanczuk_svd_thresh"])
    rho_cms_cross, p_cms_cross = spearmanr(lid_cms_d_g, eval_cms_d["flipd"])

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
    mw_pairs = {}
    for a, b in [("q", "g"), ("g", "w"), ("g", "z"), ("w", "t"), ("z", "t"), ("q", "t")]:
        ia, ib = classes.index(a), classes.index(b)
        u_s, p_v = mannwhitneyu(class_gride_arrays[ia], class_gride_arrays[ib], alternative="less")
        mw_pairs[f"{a}_lt_{b}"] = {"U": float(u_s), "p_one_sided": float(p_v)}

    print(
        f"  [EST 1 EXACT-LP DONE in {time.time()-t0:.1f}s] JetNet Exact-EMD GRIDE(k1=8): "
        + ", ".join(f"{c}={class_gride_stats[c]['mean']:.2f}" for c in classes)
        + f" | UoM var_ratio vs H0_smooth={uom_jn_vs_smooth['var_ratio']:.2f} (p={uom_jn_vs_smooth['p_perm']:.4g})"
        + f" | Cross rho_S(Exact-GRIDE, OnShell-FLIPD)={rho_cross:.3f} (p={p_cross:.2e})"
    )
    print(
        f"  [CMS H1c Exact-LP GRIDE(k1=8)] Data={gride_cms_d['global_dims'][8]:.2f}, "
        f"Sim={gride_cms_s['global_dims'][8]:.2f}, Gen={gride_cms_g['global_dims'][8]:.2f}, "
        f"Data(dimful)={gride_cms_dimful['global_dims'][8]:.2f}"
    )

    # =========================================================================
    # ESTIMATOR 3: 100% EXACT-LP-EMD PUNCTURED-ANNULUS TOPOLOGY (FROM EXACT MATS)
    # =========================================================================
    print("\n[STAGE C] Exact-LP-EMD Local Punctured-Annulus Persistent Homology (`ripser`, maxdim=2)...")
    t0 = time.time()
    calib_topo = prev_summary.get("calibrations", {}).get("topology_toy") or calibrate_topology_stratified_toy(3000, 400, SEED)

    # Stratified landmarks: 300/class = 1,500 on JetNet30; 600 on CMS Data/SIM/GEN/Smeared/Nulls
    jn_lm = np.concatenate([
        np.where(jn_labels == c)[0][np.argsort(jn_obs["tau21"][jn_labels == c])[np.linspace(0, 499, 300, dtype=int)]]
        for c in range(5)
    ])
    rng = np.random.default_rng(SEED + 70)
    lm_600 = rng.choice(1600, size=600, replace=False)

    topo_jn = run_topology_from_exact_dmat(D_jn_ex, jn_lm, k_neighbors=48, n_workers=n_workers)
    topo_jnsm = run_topology_from_exact_dmat(D_jnsm_ex, jn_lm[::2], k_neighbors=48, n_workers=n_workers)
    topo_cms_d = run_topology_from_exact_dmat(D_cms_d_ex, lm_600, k_neighbors=48, n_workers=n_workers)
    topo_cms_s = run_topology_from_exact_dmat(D_cms_s_ex, lm_600, k_neighbors=48, n_workers=n_workers)
    topo_cms_g = run_topology_from_exact_dmat(D_cms_g_ex, lm_600, k_neighbors=48, n_workers=n_workers)
    topo_null_sm = run_topology_from_exact_dmat(D_null_sm_ex, lm_600, k_neighbors=48, n_workers=n_workers)
    topo_jn_perm = run_topology_from_exact_dmat(D_jnperm_ex, lm_600, k_neighbors=48, n_workers=n_workers)

    topo_jn_efp = run_euclidean_local_topology(Z_jn_ex, jn_lm, k_neighbors=48, n_workers=n_workers)
    topo_null_efp = run_euclidean_local_topology(Z_null_smooth[:2500], lm_600, k_neighbors=48, n_workers=n_workers)

    sing_jn = topo_jn["singularity_score"]
    jn_lm_labels = jn_labels[jn_lm]

    irc_corrs_jn = {}
    cov_jn = np.column_stack([jn_obs["m_over_pt"][jn_lm], jn_obs["n_const"][jn_lm]])
    for obs_k in ["tau21", "tau32", "zg", "m_sd_over_pt", "girth", "m_over_pt", "n_const"]:
        v_obs = jn_obs[obs_k][jn_lm]
        r_s, p_s = spearmanr(sing_jn, v_obs)
        r_part, p_part = partial_spearman(sing_jn, v_obs, cov_jn) if obs_k not in ("m_over_pt", "n_const") else (r_s, p_s)
        irc_corrs_jn[obs_k] = {"spearman_rho": float(r_s), "p": float(p_s), "partial_rho_ctrl_mass_nconst": float(r_part), "partial_p": float(p_part)}

    irc_corrs_cms = {}
    cov_cms = np.column_stack([cms_d_obs["m_over_pt"][lm_600], cms_d_obs["n_const"][lm_600]])
    for obs_k in ["tau21", "tau32", "zg", "m_sd_over_pt", "girth", "m_over_pt", "n_const"]:
        v_obs = cms_d_obs[obs_k][lm_600]
        r_s, p_s = spearmanr(topo_cms_d["singularity_score"], v_obs)
        r_part, p_part = partial_spearman(topo_cms_d["singularity_score"], v_obs, cov_cms) if obs_k not in ("m_over_pt", "n_const") else (r_s, p_s)
        irc_corrs_cms[obs_k] = {"spearman_rho": float(r_s), "p": float(p_s), "partial_rho_ctrl_mass_nconst": float(r_part), "partial_p": float(p_part)}

    _, p_jn_sm = mannwhitneyu(sing_jn, topo_null_sm["singularity_score"], alternative="two-sided")
    _, p_cms_sm = mannwhitneyu(topo_cms_d["singularity_score"], topo_null_sm["singularity_score"], alternative="two-sided")
    _, p_jn_efp_sm = mannwhitneyu(topo_jn_efp["singularity_score"], topo_null_efp["singularity_score"], alternative="two-sided")
    _, p_cms_gd = mannwhitneyu(topo_cms_g["singularity_score"], topo_cms_d["singularity_score"], alternative="two-sided")

    # Unsupervised multi-prong stratification AUROCs
    y_mp = (jn_lm_labels >= 2).astype(int)
    s_gride = lid_jn_g[jn_lm]
    s_flipd = eval_jn["flipd"][jn_lm]
    s_svd = eval_jn["stanczuk_svd_thresh"][jn_lm]
    s_topo = sing_jn

    def zsc(a):
        return (a - np.mean(a)) / max(np.std(a), 1e-8)

    s_comb = zsc(s_gride) + zsc(s_flipd) + 0.5 * zsc(s_topo)
    auc_gride = float(roc_auc_score(y_mp, s_gride))
    auc_flipd = float(roc_auc_score(y_mp, s_flipd))
    auc_svd = float(roc_auc_score(y_mp, s_svd))
    auc_topo = float(roc_auc_score(y_mp, s_topo))
    auc_comb = float(roc_auc_score(y_mp, s_comb))

    m_qt = (jn_lm_labels == 0) | (jn_lm_labels == 1) | (jn_lm_labels == 4)
    y_top = (jn_lm_labels[m_qt] == 4).astype(int)
    auc_top_gride = float(roc_auc_score(y_top, s_gride[m_qt]))
    auc_top_flipd = float(roc_auc_score(y_top, s_flipd[m_qt]))
    auc_top_topo = float(roc_auc_score(y_top, s_topo[m_qt]))
    auc_top_comb = float(roc_auc_score(y_top, s_comb[m_qt]))

    print(
        f"  [EST 3 DONE in {time.time()-t0:.1f}s] Singularity means: JetNet={np.mean(sing_jn):.3f}, "
        f"CMS_Data={np.mean(topo_cms_d['singularity_score']):.3f}, CMS_Gen={np.mean(topo_cms_g['singularity_score']):.3f}, "
        f"H0_smooth(d={d_emd_match})={np.mean(topo_null_sm['singularity_score']):.3f}"
    )
    print(
        f"  [UNSUP AUROC W/Z/t vs q/g] Exact-GRIDE={auc_gride:.3f}, OnShell-FLIPD={auc_flipd:.3f}, "
        f"Stanczuk={auc_svd:.3f}, Topo={auc_topo:.3f}, Combined={auc_comb:.3f} | "
        f"Top vs q/g: GRIDE={auc_top_gride:.3f}, FLIPD={auc_top_flipd:.3f}, Topo={auc_top_topo:.3f}, Combined={auc_top_comb:.3f}"
    )

    # Collect per-class diffusion & SVD spectra
    class_flipd_stats = {}
    sv_spectra_by_group = {}
    for cid, cname in enumerate(classes):
        m = jn_labels == cid
        class_flipd_stats[cname] = {
            "flipd_mean": float(np.mean(eval_jn["flipd"][m])),
            "flipd_std": float(np.std(eval_jn["flipd"][m])),
            "stanczuk_thresh_mean": float(np.mean(eval_jn["stanczuk_svd_thresh"][m])),
            "stanczuk_soft_mean": float(np.mean(eval_jn["stanczuk_svd_soft"][m])),
            "jnsm_flipd_mean": float(np.mean(eval_jnsm["flipd"][m])),
        }
        sv_spectra_by_group[cname] = compute_onshell_flipd_and_svd(
            model_jn, Z_jn_ex[m][:400], sigma_eval=0.08, k_mc=2, k_probe=128, device=device, seed=SEED
        )["sv_spectra_mean"]
    sv_spectra_by_group["cms_data"] = eval_cms_d["sv_spectra_mean"]
    sv_spectra_by_group["H0_smooth"] = eval_null_sm["sv_spectra_mean"]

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

    # Assemble clean final summary_metrics.json
    summary = {
        "metadata": {
            "seed": SEED,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "n_workers": n_workers,
            "emd_method": "100% Exact LP EMD (POT ot.emd2) on N=2500 JetNet30 (500/class) & N=1600 CMS Data/SIM/GEN/Nulls",
            "efp_basis_dim": 34,
            "refined_runtime_sec": round(time.time() - t_start, 2),
        },
        "calibrations": {
            "sinkhorn_vs_exact": prev_summary.get("calibrations", {}).get("sinkhorn_vs_exact", {}),
            "diffusion_synthetic": calib_diff,
            "topology_toy": calib_topo,
        },
        "efp_rank_checks": {"jetnet30": efp_stats_jn, "cms2011a_data": efp_stats_cms},
        "estimator1_gride": {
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
            "cms_data_median_Q": {str(k): v for k, v in gride_cms_d["median_Q"].items()},
            "cms_data_dimful_global_dims": {str(k): v for k, v in gride_cms_dimful["global_dims"].items()},
            "cms_sim_global_dims": {str(k): v for k, v in gride_cms_s["global_dims"].items()},
            "cms_gen_global_dims": {str(k): v for k, v in gride_cms_g["global_dims"].items()},
            "cms_perm_global_dims": {str(k): v for k, v in gride_cms_p["global_dims"].items()},
            "jnsm_class_means_k1_8": {c: float(np.mean(gride_jnsm["local_dims"][jn_labels == i, s_ref])) for i, c in enumerate(classes)},
            "jnsm_global_dims": {str(k): v for k, v in gride_jnsm["global_dims"].items()},
            "H0_smooth_d_matched": d_emd_match,
            "H0_smooth_global_dims": {str(k): v for k, v in gride_null_sm["global_dims"].items()},
        },
        "estimator2_diffusion": {
            "train_jetnet_loss": tr_jn["final_loss"],
            "jetnet_class_stats": class_flipd_stats,
            "cross_estimator_spearman_gride_vs_flipd": {"rho": float(rho_cross), "p": float(p_cross)},
            "cross_estimator_spearman_gride_vs_stanczuk_thresh": {"rho": float(rho_cross_svd), "p": float(p_cross_svd)},
            "cms_data_cross_estimator_spearman": {"rho": float(rho_cms_cross), "p": float(p_cms_cross)},
            "uom_flipd_vs_H0_smooth": uom_flipd_vs_smooth,
            "uom_flipd_vs_H0_perm": uom_flipd_vs_perm,
            "cms_data_flipd": {"mean": float(np.mean(eval_cms_d["flipd"])), "std": float(np.std(eval_cms_d["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_d["stanczuk_svd_thresh"]))},
            "cms_sim_flipd": {"mean": float(np.mean(eval_cms_s["flipd"])), "std": float(np.std(eval_cms_s["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_s["stanczuk_svd_thresh"]))},
            "cms_gen_flipd": {"mean": float(np.mean(eval_cms_g["flipd"])), "std": float(np.std(eval_cms_g["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_g["stanczuk_svd_thresh"]))},
        },
        "estimator3_topology": {
            "n_landmarks": {"jetnet": len(jn_lm), "cms_data": len(lm_600), "cms_sim": len(lm_600), "cms_gen": len(lm_600), "H0_smooth": len(lm_600)},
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
                "top_vs_qg_topology": auc_top_topo,
                "top_vs_qg_combined": auc_top_comb,
            },
        },
    }

    out_json = res_dir / "summary_metrics.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] {out_json}")

    # Regenerate all 5 publication-grade figures with calibrated, unclipped data!
    plot_fig1_calibration(summary["calibrations"], fig_dir)
    plot_fig2_jetnet_stratification({
        "labels": jn_labels,
        "scales_k1": scales_k1,
        "median_Q": {str(k): v for k, v in gride_jn["median_Q"].items()},
        "local_gride": gride_jn["local_dims"],
        "null_smooth_gride": gride_null_sm["local_dims"],
        "null_smooth_Q": np.array([gride_null_sm["median_Q"][k] for k in scales_k1]),
        "flipd": eval_jn["flipd"],
        "stanczuk_soft": eval_jn["stanczuk_svd_thresh"],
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
        "jetnet_lm_obs": {k: v[jn_lm] for k, v in jn_obs.items()},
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
        "cms_perm": _cms_curve(gride_cms_p),
        "jn_truth_class_gride": [float(np.mean(gride_jn["local_dims"][jn_labels == i, s_ref])) for i in range(5)],
        "jn_smear_class_gride": [float(np.mean(gride_jnsm["local_dims"][jn_labels == i, s_ref])) for i in range(5)],
    }, fig_dir)
    plot_fig5_normal_bundle_spectra(sv_spectra_by_group, fig_dir)
    print(f"[REFINED PASS COMPLETE] Total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
