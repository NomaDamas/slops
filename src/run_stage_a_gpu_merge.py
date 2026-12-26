"""
run_stage_a_gpu_merge.py — Pure-GPU (zero fork!) Stage A (Calibrated On-Shell
Exact-jacrev FLIPD + Stanczuk Normal-Bundle SVD on full-rank D=34 EFP basis),
merged seamlessly with Stage B+C exact-LP-EMD checkpoint to produce final
`results/summary_metrics.json` and all 5 publication-grade figures (.png + .pdf).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from data_loaders import load_jetnet30_classes, load_mod_cms_h5
from jet_features import (
    symmetry_quotient_jets,
    apply_calorimeter_smearing,
    compute_efp_basis_gpu,
    standardize_efps,
    generate_null_perm_jets,
    generate_null_smooth_manifold_efp,
)
from emd_gride import (
    compute_sinkhorn_emd_matrix_gpu,
    calibrate_sinkhorn_vs_exact,
    union_of_manifolds_variance_test,
)
from diffusion_lid import train_edm_denoiser
from run_refined import compute_onshell_flipd_and_svd, calibrate_onshell_diffusion
from plotting import (
    plot_fig1_calibration,
    plot_fig2_jetnet_stratification,
    plot_fig3_topology_and_irc,
    plot_fig4_detector_smearing,
    plot_fig5_normal_bundle_spectra,
)


def _add_cv2_fields(d: dict) -> dict:
    """Ensure scale-invariant CV^2 = (std/mean)^2 ratios are explicitly present."""
    if not isinstance(d, dict) or "mean_obs" not in d:
        return d
    cv_obs = d["std_obs"] / max(abs(d["mean_obs"]), 1e-12)
    cv_null = d["std_null"] / max(abs(d["mean_null"]), 1e-12)
    d["cv_obs"] = float(cv_obs)
    d["cv_null"] = float(cv_null)
    d["cv2_ratio"] = float((cv_obs ** 2) / max(cv_null ** 2, 1e-12))
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true", help="Fast re-plot of all 5 figures & CV2 patch using saved summary_metrics.json + stage_bc_checkpoint.npz")
    args = parser.parse_args()

    t0 = time.time()
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    base_dir = Path(os.environ.get("EXP_BASE_DIR", "/data1/hyunwook/micro_manifold_exp"))
    data_dir = base_dir / "data"
    res_dir = base_dir / "results"
    fig_dir = base_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = ["q", "g", "w", "z", "t"]

    summary_path = res_dir / "summary_metrics.json"
    prev_summary = json.load(open(summary_path)) if summary_path.exists() else {}
    bc_json = json.load(open(res_dir / "stage_bc_summary.json"))
    bc_arr = np.load(res_dir / "stage_bc_checkpoint.npz")

    ex_idx = bc_arr["ex_idx"]
    jn_labels = bc_arr["jn_labels"]
    jn_lm = bc_arr["jn_lm"]
    jn_local_gride = bc_arr["jn_local_gride"]
    cms_d_local_gride = bc_arr["cms_d_local_gride"]
    sing_jn = bc_arr["sing_jn"]

    print(f"=== [STAGE A PURE GPU + MERGE] device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}) ===")
    jn_full = load_jetnet30_classes(data_dir, classes=classes, n_per_class=6000, seed=SEED)
    xq_full, yq_full, zq_full, _ = symmetry_quotient_jets(jn_full["eta"], jn_full["phi"], jn_full["pt"], jn_full["mask"], jet_radius=0.8)

    sm_eta, sm_phi, sm_pt, sm_mask = apply_calorimeter_smearing(
        jn_full["eta"][ex_idx], jn_full["phi"][ex_idx], jn_full["pt"][ex_idx], jn_full["mask"][ex_idx],
        d_eta=0.087, d_phi=0.087, stoch_res=0.10, const_res=0.03, pt_min=1.0, seed=SEED + 11,
    )
    jnsm_x, jnsm_y, jnsm_z, _ = symmetry_quotient_jets(sm_eta, sm_phi, sm_pt, sm_mask, jet_radius=0.8)

    cms_d_raw = load_mod_cms_h5(data_dir / "cms2011a_data_0.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED)
    cms_s_raw = load_mod_cms_h5(data_dir / "cms2011a_sim_5.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 1)
    cms_g_raw = load_mod_cms_h5(data_dir / "cms2011a_gen_6.h5", n_jets=6000, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 2)
    cms_d_x, cms_d_y, cms_d_z, _ = symmetry_quotient_jets(cms_d_raw["eta"], cms_d_raw["phi"], cms_d_raw["pt"], cms_d_raw["mask"], jet_radius=0.5)
    cms_s_x, cms_s_y, cms_s_z, _ = symmetry_quotient_jets(cms_s_raw["eta"], cms_s_raw["phi"], cms_s_raw["pt"], cms_s_raw["mask"], jet_radius=0.5)
    cms_g_x, cms_g_y, cms_g_z, _ = symmetry_quotient_jets(cms_g_raw["eta"], cms_g_raw["phi"], cms_g_raw["pt"], cms_g_raw["mask"], jet_radius=0.5)

    # Full-rank D=34 IRC-safe EFP basis (drop algebraically duplicate b05_e3 and b20_p3_11)
    def efp34(x, y, z, R):
        raw, names = compute_efp_basis_gpu(x, y, z, R=R, device=device)
        keep = [i for i, nm in enumerate(names) if nm not in ("b05_e3", "b20_p3_11")]
        return raw[:, keep], [names[i] for i in keep]

    efp_jn_full, _ = efp34(xq_full, yq_full, zq_full, R=0.8)
    efp_jnsm, _ = efp34(jnsm_x, jnsm_y, jnsm_z, R=0.8)
    jn_perm_x, jn_perm_y, jn_perm_z = generate_null_perm_jets(xq_full[ex_idx], yq_full[ex_idx], zq_full[ex_idx], jn_full["jet_mass"][ex_idx] / np.maximum(jn_full["jet_pt"][ex_idx], 1.0), seed=SEED + 20)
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

    # Calibration #1: reuse cached Sinkhorn-vs-Exact calibration if present, else compute inline (fresh-clone safe!)
    calib_sk = prev_summary.get("calibrations", {}).get("sinkhorn_vs_exact")
    if not calib_sk:
        print("  [CALIB #1 INLINE] Computing 500x500 GPU Sinkhorn vs. Exact LP EMD calibration...")
        sub_x, sub_y, sub_z = xq_full[ex_idx][:500], yq_full[ex_idx][:500], zq_full[ex_idx][:500]
        D_sk_sub = compute_sinkhorn_emd_matrix_gpu(sub_x, sub_y, sub_z, R=0.8, eps=0.025, n_iters=35, device=device)
        calib_sk = calibrate_sinkhorn_vs_exact(sub_x, sub_y, sub_z, D_sk_sub, n_sub=500, R=0.8, n_workers=min(32, os.cpu_count() or 8), seed=SEED)

    # Calib #2 (On-Shell Exact-jacrev FLIPD + Stanczuk SVD)
    if args.replot_only and "diffusion_synthetic" in prev_summary.get("calibrations", {}):
        calib_diff = prev_summary["calibrations"]["diffusion_synthetic"]
    else:
        calib_diff = calibrate_onshell_diffusion([3, 6, 10, 15], ambient_D=34, device=device, seed=SEED)

    # Train EDM score networks (65 epochs — crisp convergence in ~3 min!)
    model_jn, tr_jn = train_edm_denoiser(Z_jn_full, epochs=65, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED)
    eval_jn = compute_onshell_flipd_and_svd(model_jn, Z_jn_ex, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED)

    d_match = max(3, int(round(float(np.mean(eval_jn["flipd"])))))
    Z_null_sm = generate_null_smooth_manifold_efp(Z_jn_full, d_intrinsic=d_match, seed=SEED + 40)
    model_null, _ = train_edm_denoiser(Z_null_sm, epochs=65, batch_size=512, hidden=256, n_blocks=4, device=device, seed=SEED + 41)
    eval_null_sm = compute_onshell_flipd_and_svd(model_null, Z_null_sm[:2500], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 41)

    if args.replot_only and "estimator2_diffusion" in prev_summary:
        # Fast deterministic re-eval of model_jn, model_null, model_cms_d only for fig2/3/5 arrays
        eval_jnsm = eval_jnperm = eval_cms_s = eval_cms_g = None
    else:
        model_jnsm, _ = train_edm_denoiser(Z_jnsm, epochs=65, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 42)
        eval_jnsm = compute_onshell_flipd_and_svd(model_jnsm, Z_jnsm, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 42)

        model_jnperm, _ = train_edm_denoiser(Z_jn_perm, epochs=65, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 43)
        eval_jnperm = compute_onshell_flipd_and_svd(model_jnperm, Z_jn_perm, sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 43)

    model_cms_d, _ = train_edm_denoiser(Z_cms_d, epochs=65, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 50)
    eval_cms_d = compute_onshell_flipd_and_svd(model_cms_d, Z_cms_d[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 50)

    if not (args.replot_only and "estimator2_diffusion" in prev_summary):
        model_cms_s, _ = train_edm_denoiser(Z_cms_s, epochs=65, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 51)
        eval_cms_s = compute_onshell_flipd_and_svd(model_cms_s, Z_cms_s[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 51)

        model_cms_g, _ = train_edm_denoiser(Z_cms_g, epochs=65, batch_size=256, hidden=256, n_blocks=4, device=device, seed=SEED + 52)
        eval_cms_g = compute_onshell_flipd_and_svd(model_cms_g, Z_cms_g[:1600], sigma_eval=0.08, k_mc=8, k_probe=128, device=device, seed=SEED + 52)

    # Cross-estimator concordance (100% Exact-LP GRIDE vs On-Shell FLIPD & Stanczuk SVD)
    s_ref = 2
    lid_jn_g = jn_local_gride[:, s_ref]
    lid_cms_d_g = cms_d_local_gride[:, s_ref]
    rho_cross, p_cross = spearmanr(lid_jn_g, eval_jn["flipd"])
    rho_cross_svd, p_cross_svd = spearmanr(lid_jn_g, eval_jn["stanczuk_svd_thresh"])
    rho_cms_cross, p_cms_cross = spearmanr(lid_cms_d_g, eval_cms_d["flipd"])

    uom_flipd_vs_smooth = union_of_manifolds_variance_test(eval_jn["flipd"], eval_null_sm["flipd"], n_perm=2000, seed=SEED)
    uom_flipd_vs_perm = (
        _add_cv2_fields(prev_summary["estimator2_diffusion"]["uom_flipd_vs_H0_perm"])
        if args.replot_only and "estimator2_diffusion" in prev_summary
        else union_of_manifolds_variance_test(eval_jn["flipd"], eval_jnperm["flipd"], n_perm=2000, seed=SEED + 1)
    )

    # Unsupervised multi-prong stratification AUROCs
    jn_lm_labels = jn_labels[jn_lm]
    y_mp = (jn_lm_labels >= 2).astype(int)
    s_gride = lid_jn_g[jn_lm]
    s_flipd = eval_jn["flipd"][jn_lm]
    s_svd = eval_jn["stanczuk_svd_thresh"][jn_lm]
    s_topo = sing_jn

    def zsc(a):
        return (a - np.mean(a)) / max(np.std(a), 1e-8)

    s_comb = zsc(s_gride) + zsc(s_flipd) + 0.5 * zsc(s_topo)
    s_sign_aware = -zsc(s_gride) + zsc(s_flipd)
    auc_gride = float(roc_auc_score(y_mp, s_gride))
    auc_flipd = float(roc_auc_score(y_mp, s_flipd))
    auc_svd = float(roc_auc_score(y_mp, s_svd))
    auc_topo = float(roc_auc_score(y_mp, s_topo))
    auc_comb = float(roc_auc_score(y_mp, s_comb))
    auc_sign_aware = float(roc_auc_score(y_mp, s_sign_aware))

    m_qt = (jn_lm_labels == 0) | (jn_lm_labels == 1) | (jn_lm_labels == 4)
    y_top = (jn_lm_labels[m_qt] == 4).astype(int)
    auc_top_gride = float(roc_auc_score(y_top, s_gride[m_qt]))
    auc_top_flipd = float(roc_auc_score(y_top, s_flipd[m_qt]))
    auc_top_topo = float(roc_auc_score(y_top, s_topo[m_qt]))
    auc_top_comb = float(roc_auc_score(y_top, s_comb[m_qt]))
    auc_top_sign_aware = float(roc_auc_score(y_top, s_sign_aware[m_qt]))

    class_flipd_stats = {}
    sv_spectra = {}
    for cid, cname in enumerate(classes):
        m = jn_labels == cid
        jnsm_fl_m = (
            prev_summary["estimator2_diffusion"]["jetnet_class_stats"][cname]["jnsm_flipd_mean"]
            if args.replot_only and "estimator2_diffusion" in prev_summary
            else float(np.mean(eval_jnsm["flipd"][m]))
        )
        class_flipd_stats[cname] = {
            "flipd_mean": float(np.mean(eval_jn["flipd"][m])),
            "flipd_std": float(np.std(eval_jn["flipd"][m])),
            "stanczuk_thresh_mean": float(np.mean(eval_jn["stanczuk_svd_thresh"][m])),
            "stanczuk_soft_mean": float(np.mean(eval_jn["stanczuk_svd_soft"][m])),
            "jnsm_flipd_mean": jnsm_fl_m,
        }
        sv_spectra[cname] = compute_onshell_flipd_and_svd(model_jn, Z_jn_ex[m][:400], sigma_eval=0.08, k_mc=2, k_probe=128, device=device, seed=SEED)["sv_spectra_mean"]
    sv_spectra["cms_data"] = eval_cms_d["sv_spectra_mean"]
    sv_spectra["H0_smooth"] = eval_null_sm["sv_spectra_mean"]

    est1 = bc_json["estimator1_gride"]
    for ukey in ["uom_jetnet_vs_H0_smooth", "uom_jetnet_vs_H0_perm", "uom_cms_data_vs_H0_smooth", "uom_cms_data_vs_H0_perm"]:
        est1[ukey] = _add_cv2_fields(est1[ukey])

    est3 = bc_json["estimator3_topology"]
    est3["unsupervised_multiprong_auroc"] = {
        "n_landmarks_eval": int(len(jn_lm)),
        "WZt_vs_qg_gride": auc_gride, "WZt_vs_qg_neg_gride": 1.0 - auc_gride,
        "WZt_vs_qg_flipd": auc_flipd, "WZt_vs_qg_stanczuk_svd": auc_svd,
        "WZt_vs_qg_topology": auc_topo, "WZt_vs_qg_combined_prereg": auc_comb,
        "WZt_vs_qg_sign_aware": auc_sign_aware,
        "top_vs_qg_gride": auc_top_gride, "top_vs_qg_neg_gride": 1.0 - auc_top_gride,
        "top_vs_qg_flipd": auc_top_flipd, "top_vs_qg_topology": auc_top_topo,
        "top_vs_qg_combined_prereg": auc_top_comb, "top_vs_qg_sign_aware": auc_top_sign_aware,
    }

    cms_sim_dict = (
        prev_summary["estimator2_diffusion"]["cms_sim_flipd"]
        if args.replot_only and "estimator2_diffusion" in prev_summary
        else {"mean": float(np.mean(eval_cms_s["flipd"])), "std": float(np.std(eval_cms_s["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_s["stanczuk_svd_thresh"]))}
    )
    cms_gen_dict = (
        prev_summary["estimator2_diffusion"]["cms_gen_flipd"]
        if args.replot_only and "estimator2_diffusion" in prev_summary
        else {"mean": float(np.mean(eval_cms_g["flipd"])), "std": float(np.std(eval_cms_g["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_g["stanczuk_svd_thresh"]))}
    )

    summary = {
        "metadata": {
            "seed": SEED,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "emd_method": "100% Exact LP EMD (POT ot.emd2) on N=2500 JetNet30 (500/class) & N=1600 CMS Data/SIM/GEN/Nulls",
            "efp_basis_dim": 34,
            "stage_bc_runtime_sec": bc_json["stage_bc_runtime_sec"],
            "stage_a_runtime_sec": round(time.time() - t0, 2),
        },
        "calibrations": {
            "sinkhorn_vs_exact": calib_sk,
            "diffusion_synthetic": calib_diff,
            "topology_toy": bc_json["calib_topo"],
        },
        "efp_rank_checks": {"jetnet30": efp_stats_jn, "cms2011a_data": efp_stats_cms},
        "estimator1_gride": est1,
        "estimator2_diffusion": {
            "train_jetnet_loss": tr_jn["final_loss"],
            "jetnet_class_stats": class_flipd_stats,
            "cross_estimator_spearman_gride_vs_flipd": {"rho": float(rho_cross), "p": float(p_cross)},
            "cross_estimator_spearman_gride_vs_stanczuk_thresh": {"rho": float(rho_cross_svd), "p": float(p_cross_svd)},
            "cms_data_cross_estimator_spearman": {"rho": float(rho_cms_cross), "p": float(p_cms_cross)},
            "uom_flipd_vs_H0_smooth": _add_cv2_fields(uom_flipd_vs_smooth),
            "uom_flipd_vs_H0_perm": _add_cv2_fields(uom_flipd_vs_perm),
            "cms_data_flipd": {"mean": float(np.mean(eval_cms_d["flipd"])), "std": float(np.std(eval_cms_d["flipd"])), "stanczuk_thresh": float(np.mean(eval_cms_d["stanczuk_svd_thresh"]))},
            "cms_sim_flipd": cms_sim_dict,
            "cms_gen_flipd": cms_gen_dict,
        },
        "estimator3_topology": est3,
    }

    with open(res_dir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"  [CONCORDANCE] Exact-GRIDE vs On-Shell FLIPD: rho_S={rho_cross:.3f} (p={p_cross:.2e}) | "
        f"CMS Data: rho_S={rho_cms_cross:.3f} (p={p_cms_cross:.2e})"
    )
    print(
        f"  [AUROC] W/Z/t vs q/g: GRIDE={auc_gride:.3f}, FLIPD={auc_flipd:.3f}, Stanczuk={auc_svd:.3f}, Topo={auc_topo:.3f}, Comb={auc_comb:.3f} | "
        f"Top vs q/g: GRIDE={auc_top_gride:.3f}, FLIPD={auc_top_flipd:.3f}, Topo={auc_top_topo:.3f}, Comb={auc_top_comb:.3f}"
    )

    scales_k1 = bc_json["estimator1_gride"]["scales_k1"]
    plot_fig1_calibration(summary["calibrations"], fig_dir)
    plot_fig2_jetnet_stratification({
        "labels": jn_labels,
        "scales_k1": scales_k1,
        "median_Q": bc_json["estimator1_gride"]["jetnet_median_Q"],
        "local_gride": jn_local_gride,
        "null_smooth_gride": bc_arr["null_sm_local_gride"],
        "null_smooth_Q": bc_arr["null_sm_Q"],
        "flipd": eval_jn["flipd"],
        "stanczuk_soft": eval_jn["stanczuk_svd_thresh"],
        "cross_estimator_spearman": float(rho_cross),
    }, fig_dir)
    plot_fig3_topology_and_irc({
        "group_names": ["q", "g", "w", "z", "t", "CMS Data", "CMS Gen", "H0_smooth", "H0_perm"],
        "group_scores": {
            "q": sing_jn[jn_lm_labels == 0], "g": sing_jn[jn_lm_labels == 1],
            "w": sing_jn[jn_lm_labels == 2], "z": sing_jn[jn_lm_labels == 3],
            "t": sing_jn[jn_lm_labels == 4],
            "CMS Data": bc_arr["sing_cms_d"], "CMS Gen": bc_arr["sing_cms_g"],
            "H0_smooth": bc_arr["sing_null_sm"], "H0_perm": bc_arr["sing_jn_perm"],
        },
        "jetnet_lm_obs": {"tau21": bc_arr["jn_tau21"][jn_lm], "tau32": bc_arr["jn_tau32"][jn_lm]},
        "jetnet_lm_sing": sing_jn,
        "unsup_y_multiprong": y_mp,
        "unsup_score_gride": s_gride, "unsup_score_flipd": s_flipd,
        "unsup_score_topo": s_topo, "unsup_score_combined": s_comb,
        "unsup_score_sign_aware": s_sign_aware,
    }, fig_dir)

    def _c(Q, gmat):
        return {"Q": Q, "gride_mean": np.mean(gmat, axis=0), "gride_sem": np.std(gmat, axis=0) / np.sqrt(len(gmat))}

    plot_fig4_detector_smearing({
        "cms_data": _c(bc_arr["cms_d_Q"], bc_arr["cms_d_local_gride"]),
        "cms_sim": _c(bc_arr["cms_s_Q"], bc_arr["cms_s_local_gride"]),
        "cms_gen": _c(bc_arr["cms_g_Q"], bc_arr["cms_g_local_gride"]),
        "cms_perm": _c(bc_arr["cms_p_Q"], bc_arr["cms_p_local_gride"]),
        "jn_truth_class_gride": [float(np.mean(jn_local_gride[jn_labels == i, s_ref])) for i in range(5)],
        "jn_smear_class_gride": [float(np.mean(bc_arr["jnsm_local_gride"][jn_labels == i, s_ref])) for i in range(5)],
    }, fig_dir)
    plot_fig5_normal_bundle_spectra(sv_spectra, fig_dir)
    print(f"=== [ALL FINAL METRICS & 5 FIGURES READY in {time.time()-t0:.1f}s] ===")


if __name__ == "__main__":
    main()
