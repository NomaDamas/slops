"""
local_topology.py — Estimator 3: Multi-Scale Punctured-Annulus Local Persistent
Homology / Euclidicity (Stolz et al. 2020 PNAS; von Rohrscheidt & Rieck 2023 ICML)
using 100% exact LP EMD (`ot.emd2`) inside local kNN neighborhoods + `ripser`,
PLUS Mandatory Calibration Check #3 on a synthetic ground-truth stratified space.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score
from ripser import ripser
import ot


def _diagram_summary(dgm: np.ndarray) -> Tuple[float, float, float, int]:
    """Return (max_persistence, second_persistence, total_persistence, n_features) for finite bars."""
    if dgm is None or len(dgm) == 0:
        return 0.0, 0.0, 0.0, 0
    finite = np.isfinite(dgm[:, 1])
    d = dgm[finite]
    if len(d) == 0:
        return 0.0, 0.0, 0.0, 0
    pers = np.sort(d[:, 1] - d[:, 0])[::-1]
    p1 = float(pers[0])
    p2 = float(pers[1]) if len(pers) > 1 else 0.0
    ptot = float(np.sum(pers))
    return p1, p2, ptot, int(len(pers))


def compute_punctured_annulus_score_from_dmat(
    D_local: np.ndarray,
    d_to_center: np.ndarray,
    annulus_quantiles: List[Tuple[float, float]] = [(0.15, 0.70), (0.25, 0.85), (0.35, 1.00)],
    maxdim: int = 2,
) -> Dict[str, float]:
    """
    Compute multi-scale punctured-annulus local persistent homology around a center
    point given:
      - D_local: [K, K] exact pairwise distance matrix among K nearest neighbors
      - d_to_center: [K] exact distances from center point to those K neighbors

    On a smooth d-manifold interior:
      - The punctured annulus A(r_in, r_out) is homotopy-equivalent to S^{d-1}, which
        is connected (H_0 has 1 component -> minimal excess H_0 persistence) and has a
        single sphere homology class (for d=2: single dominant H_1 loop; for d=3: H_2).
    At a Whitney singularity (e.g., stratum intersection / branching / pinch):
      - The punctured link disconnects into multiple sheets (excess H_0 persistence) or
        acquires multiple loops/cavities (elevated H_1 / H_2 persistence ratios &
        higher total persistence normalized by annulus radius r_out).

    We compute scale-invariant normalized topological anomaly metrics across all
    annulus scales:
      - h0_excess: mean normalized 2nd-largest H_0 death / r_out (sheet-splitting / disconnection)
      - h1_tot: mean normalized total H_1 persistence / r_out
      - h1_multi: mean normalized (total - max) H_1 persistence / r_out (multi-loop / branching)
      - h2_tot: mean normalized total H_2 persistence / r_out
      - singularity_score: composite scale-invariant non-Euclidicity score combining
        multi-scale link disconnection (H_0) + multi-loop / higher-homology complexity (H_1, H_2).
    """
    h0_p1_list, h0_tot_list = [], []
    h1_p1_list, h1_p2_list, h1_tot_list = [], [], []
    h2_p1_list, h2_tot_list = [], []

    for q_in, q_out in annulus_quantiles:
        r_in = float(np.quantile(d_to_center, q_in))
        r_out = float(np.quantile(d_to_center, q_out))
        if r_out <= 1e-12:
            continue
        in_ann = (d_to_center >= r_in) & (d_to_center <= r_out)
        idx = np.where(in_ann)[0]
        if len(idx) < 8:
            continue
        # Normalize annulus distances by r_out for strict scale invariance!
        sub_D = D_local[np.ix_(idx, idx)] / r_out
        dgms = ripser(sub_D, maxdim=maxdim, distance_matrix=True)["dgms"]

        # H0: finite bars represent merges of disconnected components inside the annulus!
        # On a smooth connected S^{d-1}, all points connect quickly (small max finite H0 bar);
        # on intersecting sheets / pinch singularity, separate sheets persist -> huge H0 bars!
        p1_0, _, ptot_0, _ = _diagram_summary(dgms[0])
        h0_p1_list.append(p1_0)
        h0_tot_list.append(ptot_0 / len(idx))

        p1_1, p2_1, ptot_1, _ = _diagram_summary(dgms[1]) if len(dgms) > 1 else (0.0, 0.0, 0.0, 0)
        h1_p1_list.append(p1_1)
        h1_p2_list.append(p2_1)
        h1_tot_list.append(ptot_1)

        p1_2, _, ptot_2, _ = _diagram_summary(dgms[2]) if len(dgms) > 2 else (0.0, 0.0, 0.0, 0)
        h2_p1_list.append(p1_2)
        h2_tot_list.append(ptot_2)

    if len(h0_p1_list) == 0:
        return {
            "h0_max": 0.0, "h0_mean_tot": 0.0,
            "h1_max": 0.0, "h1_second": 0.0, "h1_tot": 0.0,
            "h2_max": 0.0, "h2_tot": 0.0,
            "singularity_score": 0.0,
        }

    h0_max = float(np.mean(h0_p1_list))
    h0_mtot = float(np.mean(h0_tot_list))
    h1_max = float(np.mean(h1_p1_list))
    h1_sec = float(np.mean(h1_p2_list))
    h1_tot = float(np.mean(h1_tot_list))
    h2_max = float(np.mean(h2_p1_list))
    h2_tot = float(np.mean(h2_tot_list))

    # Composite scale-invariant non-Euclidicity / Whitney singularity score:
    # Captures both sheet disconnection (H0_max) and anomalous multi-loop / void structure (H1_second, H1_tot, H2_tot)
    sing_score = h0_max + 0.5 * h1_sec + 0.25 * h1_tot + 0.5 * h2_tot
    return {
        "h0_max": h0_max,
        "h0_mean_tot": h0_mtot,
        "h1_max": h1_max,
        "h1_second": h1_sec,
        "h1_tot": h1_tot,
        "h2_max": h2_max,
        "h2_tot": h2_tot,
        "singularity_score": float(sing_score),
    }


def calibrate_topology_stratified_toy(n_points: int = 3000, n_eval: int = 400, seed: int = 42) -> Dict[str, float]:
    """
    Mandatory Calibration Check #3:
    Ground-truth Whitney-stratified space: two intersecting 2D planes in R^5
    (Plane 1: (u, v, 0, 0, 0); Plane 2: (u, 0, v, 0, 0)) meeting along the 1D
    singular stratum (u, 0, 0, 0, 0), plus tiny isotropic jitter (sigma=0.01).
    Points near the intersection line (|v| < 0.15) are true Whitney singularities
    (local link = wedge/union of two S^1 circles intersecting at 2 points -> beta_1 = 3!),
    whereas interior points (|v| > 0.45) are smooth 2-manifold points (local link = single S^1).
    Must achieve AUROC > 0.85 before trusting collider jet topology!
    """
    rng = np.random.default_rng(seed)
    n_half = n_points // 2
    u1 = rng.uniform(-1.5, 1.5, size=n_half)
    v1 = rng.uniform(-1.5, 1.5, size=n_half)
    P1 = np.stack([u1, v1, np.zeros(n_half), np.zeros(n_half), np.zeros(n_half)], axis=1)

    u2 = rng.uniform(-1.5, 1.5, size=n_half)
    v2 = rng.uniform(-1.5, 1.5, size=n_half)
    P2 = np.stack([u2, np.zeros(n_half), v2, np.zeros(n_half), np.zeros(n_half)], axis=1)

    X = np.vstack([P1, P2]) + rng.normal(0.0, 0.01, size=(2 * n_half, 5))
    dist_to_sing = np.concatenate([np.abs(v1), np.abs(v2)])

    # Select balanced singular vs. smooth interior landmarks (avoiding outer square boundary |u|,|v|>1.1)
    inside = (np.abs(X[:, 0]) < 1.0) & (dist_to_sing < 1.0)
    sing_idx = np.where(inside & (dist_to_sing < 0.12))[0]
    smooth_idx = np.where(inside & (dist_to_sing > 0.40))[0]
    n_each = min(n_eval // 2, len(sing_idx), len(smooth_idx))
    eval_sing = rng.choice(sing_idx, size=n_each, replace=False)
    eval_smooth = rng.choice(smooth_idx, size=n_each, replace=False)
    eval_idx = np.concatenate([eval_sing, eval_smooth])
    labels = np.concatenate([np.ones(n_each, dtype=int), np.zeros(n_each, dtype=int)])

    # Pairwise Euclidean distance matrix
    D_all = np.sqrt(np.maximum(
        np.sum(X ** 2, axis=1, keepdims=True) + np.sum(X ** 2, axis=1)[None, :] - 2.0 * (X @ X.T),
        0.0,
    ))

    K = 64
    scores_sing = []
    scores_h1sec = []
    scores_h1tot = []
    for idx in eval_idx:
        nbrs = np.argsort(D_all[idx])[1:K + 1]
        d_c = D_all[idx, nbrs]
        D_loc = D_all[np.ix_(nbrs, nbrs)]
        res = compute_punctured_annulus_score_from_dmat(D_loc, d_c, maxdim=1)
        scores_sing.append(res["singularity_score"])
        scores_h1sec.append(res["h1_second"])
        scores_h1tot.append(res["h1_tot"])

    auroc_composite = float(roc_auc_score(labels, scores_sing))
    auroc_h1sec = float(roc_auc_score(labels, scores_h1sec))
    auroc_h1tot = float(roc_auc_score(labels, scores_h1tot))
    out = {
        "n_singular": int(n_each),
        "n_smooth": int(n_each),
        "auroc_composite": auroc_composite,
        "auroc_h1_second": auroc_h1sec,
        "auroc_h1_tot": auroc_h1tot,
        "mean_score_singular": float(np.mean(scores_sing[:n_each])),
        "mean_score_smooth": float(np.mean(scores_sing[n_each:])),
    }
    print(
        f"[CALIB-TOPO] Intersecting planes toy check: AUROC(composite)={auroc_composite:.4f} "
        f"| AUROC(H1_second)={auroc_h1sec:.4f} | AUROC(H1_tot)={auroc_h1tot:.4f}"
    )
    return out


def _exact_emd_landmark_worker(args):
    """
    Worker computing 100% EXACT LP EMD (`ot.emd2`) inside a single landmark's
    k-NN neighborhood, then running multi-scale punctured-annulus `ripser` (maxdim=2).
    """
    lm_id, x_lm, y_lm, z_lm, x_nb, y_nb, z_nb, R = args
    K = x_nb.shape[0]

    # Pre-extract valid arrays for speed
    valid_nb = []
    for k in range(K):
        m = z_nb[k] > 1e-12
        a = z_nb[k, m].astype(np.float64)
        a = a / np.sum(a)
        valid_nb.append((x_nb[k, m].astype(np.float64), y_nb[k, m].astype(np.float64), a))

    m0 = z_lm > 1e-12
    a0 = z_lm[m0].astype(np.float64)
    a0 = a0 / np.sum(a0)
    x0 = x_lm[m0].astype(np.float64)
    y0 = y_lm[m0].astype(np.float64)

    # Exact distances from landmark to each neighbor
    d_c = np.zeros(K, dtype=np.float64)
    for k in range(K):
        xk, yk, ak = valid_nb[k]
        C = np.sqrt((x0[:, None] - xk[None, :]) ** 2 + (y0[:, None] - yk[None, :]) ** 2) / R
        d_c[k] = ot.emd2(a0, ak, C)

    # Exact pairwise LP EMD among all K neighbors (K*(K-1)/2 pairs)
    D_loc = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        xi, yi, ai = valid_nb[i]
        for j in range(i + 1, K):
            xj, yj, aj = valid_nb[j]
            C = np.sqrt((xi[:, None] - xj[None, :]) ** 2 + (yi[:, None] - yj[None, :]) ** 2) / R
            val = ot.emd2(ai, aj, C)
            D_loc[i, j] = val
            D_loc[j, i] = val

    res = compute_punctured_annulus_score_from_dmat(D_loc, d_c, maxdim=2)
    res["landmark_idx"] = int(lm_id)
    res["exact_nn_median_emd"] = float(np.median(d_c))
    return res


def run_exact_emd_local_topology(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    nn_idx_all: np.ndarray,
    landmark_indices: np.ndarray,
    k_neighbors: int = 48,
    R: float = 0.8,
    n_workers: int = 40,
) -> Dict[str, np.ndarray]:
    """
    Estimator 3 on real/simulated jets:
    For each landmark jet i in `landmark_indices`, take its k_neighbors closest
    Sinkhorn-EMD neighbors, recompute the 100% EXACT LP EMD matrix (`ot.emd2`)
    among those neighbors + center, and compute multi-scale punctured-annulus
    local persistent homology (`ripser`, maxdim=2). Parallelized on CPU threads!
    """
    tasks = []
    for lm in landmark_indices:
        nbrs = nn_idx_all[lm, 1:k_neighbors + 1]
        tasks.append((int(lm), x[lm], y[lm], z[lm], x[nbrs], y[nbrs], z[nbrs], R))

    out_keys = [
        "h0_max", "h0_mean_tot", "h1_max", "h1_second", "h1_tot",
        "h2_max", "h2_tot", "singularity_score", "exact_nn_median_emd",
    ]
    arrays = {k: np.zeros(len(landmark_indices), dtype=np.float32) for k in out_keys}
    arrays["landmark_idx"] = landmark_indices.astype(np.int32)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for pos, res in enumerate(ex.map(_exact_emd_landmark_worker, tasks)):
            for k in out_keys:
                arrays[k][pos] = res[k]

    return arrays


def run_euclidean_local_topology(
    X: np.ndarray,
    landmark_indices: np.ndarray,
    k_neighbors: int = 48,
    n_workers: int = 32,
) -> Dict[str, np.ndarray]:
    """
    Run identical multi-scale punctured-annulus local persistent homology in
    Euclidean EFP space (or smooth manifold null H0_smooth in R^D) for direct
    cross-metric comparison.
    """
    # Compute distances from landmarks to all points cleanly
    X_lm = X[landmark_indices]
    sq_all = np.sum(X ** 2, axis=1)
    sq_lm = np.sum(X_lm ** 2, axis=1)
    D_lm = np.sqrt(np.maximum(sq_lm[:, None] + sq_all[None, :] - 2.0 * (X_lm @ X.T), 0.0))

    tasks = []
    for pos, lm in enumerate(landmark_indices):
        nbrs = np.argpartition(D_lm[pos], kth=k_neighbors + 1)[:k_neighbors + 1]
        nbrs = nbrs[nbrs != lm][:k_neighbors]
        d_c = D_lm[pos, nbrs]
        Xn = X[nbrs]
        sq_n = np.sum(Xn ** 2, axis=1)
        D_loc = np.sqrt(np.maximum(sq_n[:, None] + sq_n[None, :] - 2.0 * (Xn @ Xn.T), 0.0))
        tasks.append((D_loc, d_c))

    out_keys = ["h0_max", "h0_mean_tot", "h1_max", "h1_second", "h1_tot", "h2_max", "h2_tot", "singularity_score"]
    arrays = {k: np.zeros(len(landmark_indices), dtype=np.float32) for k in out_keys}
    arrays["landmark_idx"] = landmark_indices.astype(np.int32)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_euc_worker, tasks))
    for pos, res in enumerate(results):
        for k in out_keys:
            arrays[k][pos] = res[k]
    return arrays


def _euc_worker(args):
    D_loc, d_c = args
    return compute_punctured_annulus_score_from_dmat(D_loc, d_c, maxdim=2)
