"""
run_stage_bc_cpu.py — Pure-CPU (zero CUDA init -> 100% fork-safe!) Stage B & C:
  - Loads JetNet30 (2,500 balanced = 500/class) + JetNet-Smeared + JetNet-Perm
    + MOD CMS 2011A Data/SIM/GEN/Perm (1,600 each) + dimension-matched H0_smooth.
  - Computes 100% EXACT LP EMD (`ot.emd2`) across 44 CPU threads (balanced stride
    chunking so every worker does identical triangular work!).
  - Computes Estimator 1 (Multi-Scale Local GRIDE + Union-of-Manifolds permutation tests)
    and Estimator 3 (Exact-LP-EMD Multi-Scale Punctured-Annulus Persistent Homology
    via `ripser` maxdim=2 + IRC correlations & partial correlations).
  - Saves checkpoint `results/stage_bc_checkpoint.npz` & `results/stage_bc_summary.json`.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
from scipy.stats import spearmanr, kruskal, mannwhitneyu, rankdata
import ot

from data_loaders import load_jetnet30_classes, load_mod_cms_h5
from jet_features import (
    symmetry_quotient_jets,
    apply_calorimeter_smearing,
    compute_irc_observables,
    generate_null_perm_jets,
    generate_null_smooth_manifold_jets,
)
from emd_gride import compute_multiscale_local_gride, union_of_manifolds_variance_test
from local_topology import calibrate_topology_stratified_toy, compute_punctured_annulus_score_from_dmat


def _exact_emd_strided_worker(args):
    """Balanced strided row assignment so all 44 workers finish simultaneously!"""
    rows, X, Y, Z, R = args
    N = X.shape[0]
    # Pre-extract valid arrays once per worker
    valid = []
    for i in range(N):
        m = Z[i] > 1e-12
        a = Z[i, m].astype(np.float64)
        a /= np.sum(a)
        valid.append((X[i, m].astype(np.float64), Y[i, m].astype(np.float64), a))
    out = []
    for i in rows:
        x1, y1, a = valid[i]
        row_vals = np.zeros(N - i - 1, dtype=np.float32)
        for off, j in enumerate(range(i + 1, N)):
            x2, y2, b = valid[j]
            C = np.sqrt((x1[:, None] - x2[None, :]) ** 2 + (y1[:, None] - y2[None, :]) ** 2) / R
            row_vals[off] = ot.emd2(a, b, C)
        out.append((i, row_vals))
    return out


def compute_exact_emd_balanced(x: np.ndarray, y: np.ndarray, z: np.ndarray, R: float, n_workers: int) -> np.ndarray:
    N = x.shape[0]
    # Round-robin / strided row allocation -> exact load balance across all workers!
    row_buckets = [list(range(w, N - 1, n_workers)) for w in range(n_workers)]
    tasks = [(b, x, y, z, R) for b in row_buckets if len(b) > 0]
    D = np.zeros((N, N), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_exact_emd_strided_worker, tasks):
            for i, vals in res:
                D[i, i + 1:] = vals
                D[i + 1:, i] = vals
    return D


def _annulus_worker(args):
    D_loc, d_c = args
    return compute_punctured_annulus_score_from_dmat(D_loc, d_c, maxdim=2)


def run_topo_from_dmat(D_ex: np.ndarray, lm_idx: np.ndarray, k_nb: int = 48, n_workers: int = 44) -> Dict[str, np.ndarray]:
    tasks = []
    for lm in lm_idx:
        order = np.argsort(D_ex[lm])
        nbrs = order[order != lm][:k_nb]
        tasks.append((D_ex[np.ix_(nbrs, nbrs)].astype(np.float64), D_ex[lm, nbrs].astype(np.float64)))
    keys = ["h0_max", "h0_mean_tot", "h1_max", "h1_second", "h1_tot", "h2_max", "h2_tot", "singularity_score"]
    arrs = {k: np.zeros(len(lm_idx), dtype=np.float32) for k in keys}
    arrs["landmark_idx"] = lm_idx.astype(np.int32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for pos, res in enumerate(ex.map(_annulus_worker, tasks)):
            for k in keys:
                arrs[k][pos] = res[k]
    return arrs


def partial_spearman(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> Tuple[float, float]:
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(cov[:, j]) for j in range(cov.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    rho, p = spearmanr(rx - C @ bx, ry - C @ by)
    return float(rho), float(p)


def main():
    t0_all = time.time()
    SEED = 42
    np.random.seed(SEED)
    base_dir = Path(os.environ.get("EXP_BASE_DIR", "/data1/hyunwook/micro_manifold_exp"))
    data_dir = base_dir / "data"
    res_dir = base_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(44, max(8, (os.cpu_count() or 16) - 4))
    scales_k1 = [2, 4, 8, 16, 32, 64]
    classes = ["q", "g", "w", "z", "t"]
    print(f"=== [STAGE B+C PURE CPU] Exact LP EMD + GRIDE + Ripser | workers={n_workers} ===")

    jn_full = load_jetnet30_classes(data_dir, classes=classes, n_per_class=6000, seed=SEED)
    xq_full, yq_full, zq_full, _ = symmetry_quotient_jets(jn_full["eta"], jn_full["phi"], jn_full["pt"], jn_full["mask"], jet_radius=0.8)
    ex_idx = np.concatenate([np.where(jn_full["labels"] == c)[0][:500] for c in range(5)])
    jn_x, jn_y, jn_z = xq_full[ex_idx], yq_full[ex_idx], zq_full[ex_idx]
    jn_labels = jn_full["labels"][ex_idx]
    jn_obs = compute_irc_observables(jn_x, jn_y, jn_z, R=0.8)

    sm_eta, sm_phi, sm_pt, sm_mask = apply_calorimeter_smearing(
        jn_full["eta"][ex_idx], jn_full["phi"][ex_idx], jn_full["pt"][ex_idx], jn_full["mask"][ex_idx],
        d_eta=0.087, d_phi=0.087, stoch_res=0.10, const_res=0.03, pt_min=1.0, seed=SEED + 11,
    )
    jnsm_x, jnsm_y, jnsm_z, _ = symmetry_quotient_jets(sm_eta, sm_phi, sm_pt, sm_mask, jet_radius=0.8)

    cms_d_raw = load_mod_cms_h5(data_dir / "cms2011a_data_0.h5", n_jets=1600, max_particles=30, pt_range=(450.0, 650.0), seed=SEED)
    cms_s_raw = load_mod_cms_h5(data_dir / "cms2011a_sim_5.h5", n_jets=1600, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 1)
    cms_g_raw = load_mod_cms_h5(data_dir / "cms2011a_gen_6.h5", n_jets=1600, max_particles=30, pt_range=(450.0, 650.0), seed=SEED + 2)
    cms_d_x, cms_d_y, cms_d_z, cms_d_pt = symmetry_quotient_jets(cms_d_raw["eta"], cms_d_raw["phi"], cms_d_raw["pt"], cms_d_raw["mask"], jet_radius=0.5)
    cms_s_x, cms_s_y, cms_s_z, _ = symmetry_quotient_jets(cms_s_raw["eta"], cms_s_raw["phi"], cms_s_raw["pt"], cms_s_raw["mask"], jet_radius=0.5)
    cms_g_x, cms_g_y, cms_g_z, _ = symmetry_quotient_jets(cms_g_raw["eta"], cms_g_raw["phi"], cms_g_raw["pt"], cms_g_raw["mask"], jet_radius=0.5)
    cms_d_obs = compute_irc_observables(cms_d_x, cms_d_y, cms_d_z, R=0.5)

    jn_perm_x, jn_perm_y, jn_perm_z = generate_null_perm_jets(jn_x[:1600], jn_y[:1600], jn_z[:1600], jn_obs["m_over_pt"][:1600], seed=SEED + 20)
    cms_perm_x, cms_perm_y, cms_perm_z = generate_null_perm_jets(cms_d_x, cms_d_y, cms_d_z, cms_d_obs["m_over_pt"], seed=SEED + 21)

    def _run_mat(name, x, y, z, R):
        t = time.time()
        D = compute_exact_emd_balanced(x, y, z, R, n_workers)
        g = compute_multiscale_local_gride(D, scales_k1=scales_k1, local_m=64)
        print(f"  [EXACT LP] {name:14s} ({len(x):4d}x{len(x):4d}) done in {time.time()-t:5.1f}s | global GRIDE(k1=8)={g['global_dims'][8]:.2f}, Q_8={g['median_Q'][8]:.4f}")
        return D, g

    D_jn, g_jn = _run_mat("JetNet30", jn_x, jn_y, jn_z, 0.8)
    d_match = max(3, min(10, int(round(g_jn["global_dims"][8]))))
    sm_null_x, sm_null_y, sm_null_z = generate_null_smooth_manifold_jets(N=1600, M=30, d_intrinsic=d_match, R=0.8, seed=SEED + 30)
    D_null_sm, g_null_sm = _run_mat(f"H0_smooth(d={d_match})", sm_null_x, sm_null_y, sm_null_z, 0.8)
    D_jnsm, g_jnsm = _run_mat("JetNet_Smear", jnsm_x, jnsm_y, jnsm_z, 0.8)
    D_jnperm, g_jnperm = _run_mat("JetNet_Perm", jn_perm_x, jn_perm_y, jn_perm_z, 0.8)
    D_cms_d, g_cms_d = _run_mat("CMS_Data", cms_d_x, cms_d_y, cms_d_z, 0.5)
    D_cms_s, g_cms_s = _run_mat("CMS_Sim", cms_s_x, cms_s_y, cms_s_z, 0.5)
    D_cms_g, g_cms_g = _run_mat("CMS_Gen", cms_g_x, cms_g_y, cms_g_z, 0.5)
    D_cms_p, g_cms_p = _run_mat("CMS_Perm", cms_perm_x, cms_perm_y, cms_perm_z, 0.5)

    # Unnormalized dimensionful EMD check (H0_sym)
    D_cms_dimful = np.minimum(cms_d_pt[:, None], cms_d_pt[None, :]) * D_cms_d + np.abs(cms_d_pt[:, None] - cms_d_pt[None, :])
    np.fill_diagonal(D_cms_dimful, 0.0)
    g_cms_dimful = compute_multiscale_local_gride(D_cms_dimful, scales_k1=scales_k1, local_m=64)

    s_ref = 2  # k1=8
    lid_jn_g = g_jn["local_dims"][:, s_ref]
    lid_null_sm_g = g_null_sm["local_dims"][:, s_ref]
    lid_jn_perm_g = g_jnperm["local_dims"][:, s_ref]
    lid_cms_d_g = g_cms_d["local_dims"][:, s_ref]
    lid_cms_p_g = g_cms_p["local_dims"][:, s_ref]

    uom_jn_vs_smooth = union_of_manifolds_variance_test(lid_jn_g, lid_null_sm_g, n_perm=2000, seed=SEED)
    uom_jn_vs_perm = union_of_manifolds_variance_test(lid_jn_g, lid_jn_perm_g, n_perm=2000, seed=SEED + 1)
    uom_cms_vs_smooth = union_of_manifolds_variance_test(lid_cms_d_g, lid_null_sm_g, n_perm=2000, seed=SEED + 2)
    uom_cms_vs_perm = union_of_manifolds_variance_test(lid_cms_d_g, lid_cms_p_g, n_perm=2000, seed=SEED + 3)

    class_gride_stats = {}
    class_arrs = []
    for cid, cname in enumerate(classes):
        arr = lid_jn_g[jn_labels == cid]
        class_arrs.append(arr)
        class_gride_stats[cname] = {
            "mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
            "per_scale_mean": [float(np.mean(g_jn["local_dims"][jn_labels == cid, s])) for s in range(len(scales_k1))],
        }
    kw_H, kw_p = kruskal(*class_arrs)
    mw_pairs = {}
    for a, b in [("q", "g"), ("g", "w"), ("g", "z"), ("w", "t"), ("z", "t"), ("q", "t")]:
        ia, ib = classes.index(a), classes.index(b)
        u_s, p_v = mannwhitneyu(class_arrs[ia], class_arrs[ib], alternative="less")
        mw_pairs[f"{a}_lt_{b}"] = {"U": float(u_s), "p_one_sided": float(p_v)}

    print(
        "  [EST 1 DONE] JetNet Exact-LP GRIDE(k1=8): "
        + ", ".join(f"{c}={class_gride_stats[c]['mean']:.2f}" for c in classes)
        + f" | UoM var_ratio vs H0_smooth={uom_jn_vs_smooth['var_ratio']:.2f} (p={uom_jn_vs_smooth['p_perm']:.4g})"
    )

    # Stage C: Exact-LP-EMD Punctured-Annulus Local Persistent Homology
    t_c = time.time()
    calib_topo = calibrate_topology_stratified_toy(3000, 400, SEED)
    jn_lm = np.concatenate([
        np.where(jn_labels == c)[0][np.argsort(jn_obs["tau21"][jn_labels == c])[np.linspace(0, 499, 300, dtype=int)]]
        for c in range(5)
    ])
    rng = np.random.default_rng(SEED + 70)
    lm_600 = rng.choice(1600, size=600, replace=False)

    topo_jn = run_topo_from_dmat(D_jn, jn_lm, k_nb=48, n_workers=n_workers)
    topo_jnsm = run_topo_from_dmat(D_jnsm, jn_lm[::2], k_nb=48, n_workers=n_workers)
    topo_cms_d = run_topo_from_dmat(D_cms_d, lm_600, k_nb=48, n_workers=n_workers)
    topo_cms_s = run_topo_from_dmat(D_cms_s, lm_600, k_nb=48, n_workers=n_workers)
    topo_cms_g = run_topo_from_dmat(D_cms_g, lm_600, k_nb=48, n_workers=n_workers)
    topo_null_sm = run_topo_from_dmat(D_null_sm, lm_600, k_nb=48, n_workers=n_workers)
    topo_jn_perm = run_topo_from_dmat(D_jnperm, lm_600, k_nb=48, n_workers=n_workers)

    sing_jn = topo_jn["singularity_score"]
    jn_lm_labels = jn_labels[jn_lm]
    irc_jn, irc_cms = {}, {}
    cov_jn = np.column_stack([jn_obs["m_over_pt"][jn_lm], jn_obs["n_const"][jn_lm]])
    cov_cms = np.column_stack([cms_d_obs["m_over_pt"][lm_600], cms_d_obs["n_const"][lm_600]])
    for k in ["tau21", "tau32", "zg", "m_sd_over_pt", "girth", "m_over_pt", "n_const"]:
        r1, p1 = spearmanr(sing_jn, jn_obs[k][jn_lm])
        rp1, pp1 = partial_spearman(sing_jn, jn_obs[k][jn_lm], cov_jn) if k not in ("m_over_pt", "n_const") else (r1, p1)
        irc_jn[k] = {"spearman_rho": float(r1), "p": float(p1), "partial_rho_ctrl_mass_nconst": float(rp1), "partial_p": float(pp1)}
        r2, p2 = spearmanr(topo_cms_d["singularity_score"], cms_d_obs[k][lm_600])
        rp2, pp2 = partial_spearman(topo_cms_d["singularity_score"], cms_d_obs[k][lm_600], cov_cms) if k not in ("m_over_pt", "n_const") else (r2, p2)
        irc_cms[k] = {"spearman_rho": float(r2), "p": float(p2), "partial_rho_ctrl_mass_nconst": float(rp2), "partial_p": float(pp2)}

    _, p_jn_sm = mannwhitneyu(sing_jn, topo_null_sm["singularity_score"], alternative="two-sided")
    _, p_cms_sm = mannwhitneyu(topo_cms_d["singularity_score"], topo_null_sm["singularity_score"], alternative="two-sided")
    _, p_cms_gd = mannwhitneyu(topo_cms_g["singularity_score"], topo_cms_d["singularity_score"], alternative="two-sided")

    topo_class_stats = {}
    for cid, cname in enumerate(classes):
        mm = jn_lm_labels == cid
        topo_class_stats[cname] = {
            "singularity_mean": float(np.mean(sing_jn[mm])), "singularity_std": float(np.std(sing_jn[mm])),
            "h0_max_mean": float(np.mean(topo_jn["h0_max"][mm])),
            "h1_tot_mean": float(np.mean(topo_jn["h1_tot"][mm])),
            "h2_tot_mean": float(np.mean(topo_jn["h2_tot"][mm])),
        }
    print(f"  [EST 3 DONE in {time.time()-t_c:.1f}s] Singularity: JetNet={np.mean(sing_jn):.3f}, t={topo_class_stats['t']['singularity_mean']:.3f}, CMS_Data={np.mean(topo_cms_d['singularity_score']):.3f}, H0_smooth={np.mean(topo_null_sm['singularity_score']):.3f}")

    # Save checkpoint arrays + JSON for Stage A GPU merge
    np.savez_compressed(
        res_dir / "stage_bc_checkpoint.npz",
        ex_idx=ex_idx, jn_labels=jn_labels, jn_lm=jn_lm, lm_600=lm_600,
        jn_local_gride=g_jn["local_dims"], jnsm_local_gride=g_jnsm["local_dims"],
        null_sm_local_gride=g_null_sm["local_dims"],
        cms_d_local_gride=g_cms_d["local_dims"], cms_s_local_gride=g_cms_s["local_dims"],
        cms_g_local_gride=g_cms_g["local_dims"], cms_p_local_gride=g_cms_p["local_dims"],
        jn_Q=np.array([g_jn["median_Q"][k] for k in scales_k1]),
        null_sm_Q=np.array([g_null_sm["median_Q"][k] for k in scales_k1]),
        cms_d_Q=np.array([g_cms_d["median_Q"][k] for k in scales_k1]),
        cms_s_Q=np.array([g_cms_s["median_Q"][k] for k in scales_k1]),
        cms_g_Q=np.array([g_cms_g["median_Q"][k] for k in scales_k1]),
        cms_p_Q=np.array([g_cms_p["median_Q"][k] for k in scales_k1]),
        sing_jn=sing_jn, sing_cms_d=topo_cms_d["singularity_score"], sing_cms_g=topo_cms_g["singularity_score"],
        sing_null_sm=topo_null_sm["singularity_score"], sing_jn_perm=topo_jn_perm["singularity_score"],
        jn_tau21=jn_obs["tau21"], jn_tau32=jn_obs["tau32"],
    )

    bc_json = {
        "calib_topo": calib_topo,
        "estimator1_gride": {
            "scales_k1": scales_k1,
            "jetnet_global_dims": {str(k): v for k, v in g_jn["global_dims"].items()},
            "jetnet_median_Q": {str(k): v for k, v in g_jn["median_Q"].items()},
            "jetnet_class_stats_k1_8": class_gride_stats,
            "jetnet_kruskal_H": float(kw_H), "jetnet_kruskal_p": float(kw_p),
            "jetnet_pairwise_mannwhitney": mw_pairs,
            "uom_jetnet_vs_H0_smooth": uom_jn_vs_smooth, "uom_jetnet_vs_H0_perm": uom_jn_vs_perm,
            "uom_cms_data_vs_H0_smooth": uom_cms_vs_smooth, "uom_cms_data_vs_H0_perm": uom_cms_vs_perm,
            "cms_data_global_dims": {str(k): v for k, v in g_cms_d["global_dims"].items()},
            "cms_data_median_Q": {str(k): v for k, v in g_cms_d["median_Q"].items()},
            "cms_data_dimful_global_dims": {str(k): v for k, v in g_cms_dimful["global_dims"].items()},
            "cms_sim_global_dims": {str(k): v for k, v in g_cms_s["global_dims"].items()},
            "cms_gen_global_dims": {str(k): v for k, v in g_cms_g["global_dims"].items()},
            "cms_perm_global_dims": {str(k): v for k, v in g_cms_p["global_dims"].items()},
            "jnsm_class_means_k1_8": {c: float(np.mean(g_jnsm["local_dims"][jn_labels == i, s_ref])) for i, c in enumerate(classes)},
            "jnsm_global_dims": {str(k): v for k, v in g_jnsm["global_dims"].items()},
            "H0_smooth_d_matched": d_match,
            "H0_smooth_global_dims": {str(k): v for k, v in g_null_sm["global_dims"].items()},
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
            "tests_vs_nulls": {
                "p_jetnet_vs_H0_smooth_emd": float(p_jn_sm),
                "p_cms_data_vs_H0_smooth_emd": float(p_cms_sm),
                "p_cms_gen_vs_cms_data_emd": float(p_cms_gd),
            },
            "irc_correlations_jetnet": irc_jn,
            "irc_correlations_cms_data": irc_cms,
        },
        "stage_bc_runtime_sec": round(time.time() - t0_all, 2),
    }
    with open(res_dir / "stage_bc_summary.json", "w") as f:
        json.dump(bc_json, f, indent=2)
    print(f"=== [STAGE B+C COMPLETE in {time.time()-t0_all:.1f}s] ===")


if __name__ == "__main__":
    main()
