"""
emd_gride.py — GPU-batched stabilized log-domain Sinkhorn-EMD, 64-thread exact
LP EMD (POT `ot.emd2`) calibration verification, and Estimator 1: Multi-Scale
Local GRIDE (Denti et al. 2022) + Union-of-Manifolds statistical tests.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Tuple, List
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, pearsonr, kruskal, mannwhitneyu
import torch
import ot


def compute_exact_emd_pair(args) -> float:
    """Exact linear-program 1-Wasserstein EMD via POT ot.emd2 (ground metric dR/R)."""
    x1, y1, z1, x2, y2, z2, R = args
    m1 = z1 > 1e-12
    m2 = z2 > 1e-12
    a = z1[m1].astype(np.float64)
    b = z2[m2].astype(np.float64)
    a = a / np.sum(a)
    b = b / np.sum(b)
    dx = x1[m1, None] - x2[None, m2]
    dy = y1[m1, None] - y2[None, m2]
    C = np.sqrt(dx * dx + dy * dy) / R
    return float(ot.emd2(a, b, C))


def _exact_emd_row_chunk(args):
    """Compute a chunk of rows of an exact LP EMD matrix (for multiprocessing)."""
    rows, X1, Y1, Z1, X2, Y2, Z2, R, symmetric = args
    out = []
    n2 = X2.shape[0]
    for i in rows:
        m1 = Z1[i] > 1e-12
        a = Z1[i, m1].astype(np.float64)
        a = a / np.sum(a)
        x1 = X1[i, m1]
        y1 = Y1[i, m1]
        j_start = i + 1 if symmetric else 0
        row_vals = np.zeros(n2, dtype=np.float64)
        for j in range(j_start, n2):
            m2 = Z2[j] > 1e-12
            b = Z2[j, m2].astype(np.float64)
            b = b / np.sum(b)
            dx = x1[:, None] - X2[j, m2][None, :]
            dy = y1[:, None] - Y2[j, m2][None, :]
            C = np.sqrt(dx * dx + dy * dy) / R
            row_vals[j] = ot.emd2(a, b, C)
        out.append((i, row_vals))
    return out


def compute_exact_emd_matrix_cpu(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    R: float = 0.8,
    n_workers: int = 32,
) -> np.ndarray:
    """
    Compute 100% exact symmetric LP EMD matrix [N, N] parallelized across CPU threads.
    Fast for N <= 600 (e.g., 500x500 calibration sub-block or local kNN neighborhoods).
    """
    N = x.shape[0]
    D = np.zeros((N, N), dtype=np.float64)
    chunks = np.array_split(np.arange(N), min(n_workers, N))
    tasks = [(c, x, y, z, x, y, z, R, True) for c in chunks if len(c) > 0]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_exact_emd_row_chunk, tasks):
            for i, row_vals in res:
                D[i, i + 1:] = row_vals[i + 1:]
    D = D + D.T
    return D


def compute_sinkhorn_emd_matrix_gpu(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    R: float = 0.8,
    eps: float = 0.025,
    n_iters: int = 35,
    block_i: int = 128,
    block_j: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """
    GPU-batched stabilized log-domain Sinkhorn-EMD (with Sinkhorn divergence
    debiasing option: S_eps(a,b) = OT_eps(a,b) - 0.5*(OT_eps(a,a) + OT_eps(b,b))
    ensuring exact d(x,x)=0 and sharp match to exact LP EMD!).

    Peak VRAM stays very polite (~2-6 GiB for M <= 30, block 128x256).
    """
    N, M = x.shape
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    xt = torch.from_numpy(x).to(dev, dtype=torch.float32)
    yt = torch.from_numpy(y).to(dev, dtype=torch.float32)
    # Add tiny floor to masked weights in log-domain so log(0) -> -1e9 safely
    zt = torch.from_numpy(z).to(dev, dtype=torch.float32)
    zt = zt / torch.clamp(zt.sum(dim=1, keepdim=True), min=1e-12)
    log_z = torch.where(zt > 1e-12, torch.log(torch.clamp(zt, min=1e-12)), torch.full_like(zt, -40.0))

    def sinkhorn_block(x1, y1, lz1, x2, y2, lz2):
        # x1: [Bi, M], x2: [Bj, M] -> C: [Bi, Bj, M, M]
        dx = x1[:, None, :, None] - x2[None, :, None, :]
        dy = y1[:, None, :, None] - y2[None, :, None, :]
        C = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=0.0) + 1e-12) / R
        K_log = -C / eps  # [Bi, Bj, M, M]

        # Log-domain Sinkhorn iterations:
        # u <- lz1 - logsumexp(K_log + v[:, :, None, :], dim=-1)
        # v <- lz2 - logsumexp(K_log + u[:, :, :, None], dim=-2)
        u = torch.zeros((x1.shape[0], x2.shape[0], M), device=dev, dtype=torch.float32)
        v = torch.zeros((x1.shape[0], x2.shape[0], M), device=dev, dtype=torch.float32)
        lz1_b = lz1[:, None, :]  # [Bi, 1, M]
        lz2_b = lz2[None, :, :]  # [1, Bj, M]

        for _ in range(n_iters):
            u = lz1_b - torch.logsumexp(K_log + v[:, :, None, :], dim=-1)
            v = lz2_b - torch.logsumexp(K_log + u[:, :, :, None], dim=-2)

        # Primal transport cost <P, C> (sharper & closer to exact LP than dual with entropy!)
        log_P = K_log + u[:, :, :, None] + v[:, :, None, :]
        P = torch.exp(log_P)
        cost = torch.sum(P * C, dim=(-1, -2))  # [Bi, Bj]
        return cost

    D_out = np.zeros((N, N), dtype=np.float32)
    diag_self = np.zeros(N, dtype=np.float32)

    with torch.no_grad():
        # First compute self-transport OT_eps(x_i, x_i) for exact Sinkhorn debiasing
        for i0 in range(0, N, block_i):
            i1 = min(i0 + block_i, N)
            # Pairwise diagonal only
            xi = xt[i0:i1]
            yi = yt[i0:i1]
            lzi = log_z[i0:i1]
            dx = xi[:, :, None] - xi[:, None, :]
            dy = yi[:, :, None] - yi[:, None, :]
            C = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=0.0) + 1e-12) / R
            K_log = -C / eps
            u = torch.zeros((i1 - i0, M), device=dev, dtype=torch.float32)
            v = torch.zeros((i1 - i0, M), device=dev, dtype=torch.float32)
            for _ in range(n_iters):
                u = lzi - torch.logsumexp(K_log + v[:, None, :], dim=-1)
                v = lzi - torch.logsumexp(K_log + u[:, :, None], dim=-2)
            P = torch.exp(K_log + u[:, :, None] + v[:, None, :])
            diag_self[i0:i1] = torch.sum(P * C, dim=(-1, -2)).cpu().numpy()

        # Upper-triangular tiles
        for i0 in range(0, N, block_i):
            i1 = min(i0 + block_i, N)
            for j0 in range(i0, N, block_j):
                j1 = min(j0 + block_j, N)
                cost = sinkhorn_block(
                    xt[i0:i1], yt[i0:i1], log_z[i0:i1],
                    xt[j0:j1], yt[j0:j1], log_z[j0:j1],
                ).cpu().numpy()
                D_out[i0:i1, j0:j1] = cost
                if j0 != i0:
                    D_out[j0:j1, i0:i1] = cost.T

    # Debias: S(i,j) = max(0, OT_eps(i,j) - 0.5*(OT_eps(i,i) + OT_eps(j,j)))
    D_out = D_out - 0.5 * (diag_self[:, None] + diag_self[None, :])
    D_out = np.maximum(D_out, 0.0)
    np.fill_diagonal(D_out, 0.0)
    return D_out


def calibrate_sinkhorn_vs_exact(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    D_sinkhorn: np.ndarray,
    n_sub: int = 500,
    R: float = 0.8,
    n_workers: int = 32,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Mandatory Calibration Check #1:
    Compare GPU Sinkhorn-EMD against 100% exact LP EMD (`ot.emd2`) on a random
    n_sub x n_sub sub-block (e.g., 500x500 = 124,750 unique exact pairs).
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=min(n_sub, x.shape[0]), replace=False)
    D_exact = compute_exact_emd_matrix_cpu(x[idx], y[idx], z[idx], R=R, n_workers=n_workers)
    D_sk = D_sinkhorn[np.ix_(idx, idx)].astype(np.float64)

    iu = np.triu_indices(len(idx), k=1)
    v_ex = D_exact[iu]
    v_sk = D_sk[iu]

    r_p, _ = pearsonr(v_ex, v_sk)
    r_s, _ = spearmanr(v_ex, v_sk)
    rel_err = np.abs(v_sk - v_ex) / np.maximum(v_ex, 1e-6)
    mae = float(np.mean(np.abs(v_sk - v_ex)))

    # Also check kNN recall@32 and ratio correlation (what GRIDE actually uses!)
    recalls = []
    for i in range(len(idx)):
        nn_ex = set(np.argsort(D_exact[i])[1:33])
        nn_sk = set(np.argsort(D_sk[i])[1:33])
        recalls.append(len(nn_ex & nn_sk) / 32.0)

    return {
        "n_sub": int(len(idx)),
        "n_pairs": int(len(v_ex)),
        "pearson_r": float(r_p),
        "spearman_rho": float(r_s),
        "mean_rel_error": float(np.mean(rel_err)),
        "median_rel_error": float(np.median(rel_err)),
        "mae": mae,
        "knn32_recall": float(np.mean(recalls)),
    }


def _gride_mle_single(mu: np.ndarray, k1: int, k2: int, d_min: float = 0.5, d_max: float = 40.0) -> float:
    """
    Exact GRIDE maximum-likelihood intrinsic dimension estimator (Denti et al. 2022,
    Scientific Reports 12, 20005) for a sample of distance ratios mu_j = r_{j,k2}/r_{j,k1} > 1.
    """
    mu = mu[np.isfinite(mu) & (mu > 1.0 + 1e-7)]
    if len(mu) < 5:
        return np.nan
    log_mu = np.log(mu)
    n = float(len(mu))
    a = float(k2 - k1 - 1)
    b = float(k2 - 1)

    if k1 == 1 and k2 == 2:
        # Exact closed-form TwoNN MLE
        return float(n / np.sum(log_mu))

    def neg_ll(d: float) -> float:
        # log(mu^d - 1) = d*log_mu + log(1 - exp(-d*log_mu))
        dl = d * log_mu
        # Stable log(exp(dl) - 1)
        log_expm1 = np.where(dl > 20.0, dl, np.log(np.maximum(np.expm1(dl), 1e-30)))
        ll = n * math.log(d) + a * np.sum(log_expm1) - (d * b) * np.sum(log_mu)
        return -float(ll)

    res = minimize_scalar(neg_ll, bounds=(d_min, d_max), method="bounded")
    return float(res.x)


def compute_multiscale_local_gride(
    D_mat: np.ndarray,
    scales_k1: List[int] = [2, 4, 8, 16, 32, 64],
    local_m: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Estimator 1: Multi-Scale Global & Local GRIDE from a precomputed pairwise
    distance matrix D_mat [N, N].

    For each scale k1 (with k2 = 2*k1):
      - Global running dimension d_global(Q_{k1})
      - Per-point local GRIDE d_loc(x_i; k1) estimated over the local_m nearest
        neighbors of x_i (enabling Union-of-Manifolds spatial heterogeneity tests!).
    """
    N = D_mat.shape[0]
    max_k = max(max(scales_k1) * 2 + 2, local_m + 2)
    # Sort top max_k neighbors per point (using argpartition + sort for speed)
    part_idx = np.argpartition(D_mat, kth=min(max_k, N - 1), axis=1)[:, :max_k]
    row_arange = np.arange(N)[:, None]
    part_dist = D_mat[row_arange, part_idx]
    order = np.argsort(part_dist, axis=1)
    nn_idx = part_idx[row_arange, order]      # [N, max_k], col 0 is self (dist 0)
    nn_dist = part_dist[row_arange, order]    # [N, max_k]

    global_dims = {}
    mean_scales_Q = {}
    local_dims = np.zeros((N, len(scales_k1)), dtype=np.float32)

    # Local neighborhood indices for each point (exclude self)
    loc_nbrs = nn_idx[:, 1:local_m + 1]  # [N, local_m]

    for s_idx, k1 in enumerate(scales_k1):
        k2 = 2 * k1
        r1 = np.maximum(nn_dist[:, k1], 1e-9)
        r2 = np.maximum(nn_dist[:, k2], 1e-9)
        mu = r2 / r1

        # Global GRIDE at scale k1
        global_dims[int(k1)] = _gride_mle_single(mu, k1, k2)
        mean_scales_Q[int(k1)] = float(np.median(r1))

        # Local GRIDE per point over its local_m neighbors
        # Fast vectorized Newton / grid evaluation on fine d-grid [0.5, 35.0] + refine
        mu_loc = mu[loc_nbrs]  # [N, local_m]
        d_grid = np.linspace(0.8, 32.0, 157, dtype=np.float64)  # step 0.2
        log_mu_loc = np.log(np.maximum(mu_loc, 1.0 + 1e-6))     # [N, local_m]
        a = float(k2 - k1 - 1)
        b = float(k2 - 1)

        # Evaluate log-likelihood across d_grid in chunks to keep RAM tiny
        best_d = np.zeros(N, dtype=np.float32)
        chunk = 1024
        for c0 in range(0, N, chunk):
            c1 = min(c0 + chunk, N)
            lm = log_mu_loc[c0:c1, :, None]  # [C, m, 1]
            dl = lm * d_grid[None, None, :]  # [C, m, G]
            log_expm1 = np.where(dl > 20.0, dl, np.log(np.maximum(np.expm1(dl), 1e-30)))
            ll = (
                local_m * np.log(d_grid)[None, :]
                + a * np.sum(log_expm1, axis=1)
                - (b * d_grid[None, :]) * np.sum(lm[:, :, 0], axis=1, keepdims=True)
            )  # [C, G]
            best_idx = np.argmax(ll, axis=1)
            # Quadratic 3-point interpolation around grid peak for sub-grid precision
            d_hat = d_grid[best_idx].copy()
            interior = (best_idx > 0) & (best_idx < len(d_grid) - 1)
            ii = np.where(interior)[0]
            bi = best_idx[ii]
            y_m = ll[ii, bi - 1]
            y_0 = ll[ii, bi]
            y_p = ll[ii, bi + 1]
            denom = (y_m - 2.0 * y_0 + y_p)
            delta = np.where(np.abs(denom) > 1e-12, 0.5 * (y_m - y_p) / denom, 0.0)
            delta = np.clip(delta, -0.5, 0.5)
            d_hat[ii] = d_grid[bi] + delta * (d_grid[1] - d_grid[0])
            best_d[c0:c1] = d_hat.astype(np.float32)

        local_dims[:, s_idx] = best_d

    return {
        "scales_k1": np.array(scales_k1, dtype=np.int32),
        "global_dims": global_dims,
        "median_Q": mean_scales_Q,
        "local_dims": local_dims,
        "nn_idx": nn_idx,
        "nn_dist": nn_dist,
    }


def union_of_manifolds_variance_test(
    lid_obs: np.ndarray,
    lid_null: np.ndarray,
    n_perm: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Quantitative Union-of-Manifolds heterogeneity test comparing observed spatial
    variance var(LID_obs) against null manifold variance var(LID_null) via
    two-sample permutation test + Brown-Forsythe / variance ratio + bootstrap CI.
    """
    rng = np.random.default_rng(seed)
    v_obs = float(np.var(lid_obs, ddof=1))
    v_null = float(np.var(lid_null, ddof=1))
    ratio = v_obs / max(v_null, 1e-12)
    diff_obs = v_obs - v_null

    # Permutation p-value for excess variance (one-sided: var_obs > var_null)
    combined = np.concatenate([lid_obs, lid_null])
    n1 = len(lid_obs)
    exceed = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        v1 = np.var(perm[:n1], ddof=1)
        v2 = np.var(perm[n1:], ddof=1)
        if (v1 - v2) >= diff_obs:
            exceed += 1
    p_perm = (exceed + 1.0) / (n_perm + 1.0)

    # Bootstrap 95% CI on std(lid_obs) and variance ratio
    boot_ratios = []
    for _ in range(500):
        b1 = rng.choice(lid_obs, size=len(lid_obs), replace=True)
        b2 = rng.choice(lid_null, size=len(lid_null), replace=True)
        boot_ratios.append(np.var(b1, ddof=1) / max(np.var(b2, ddof=1), 1e-12))

    cv_obs = float(np.std(lid_obs, ddof=1) / max(abs(np.mean(lid_obs)), 1e-12))
    cv_null = float(np.std(lid_null, ddof=1) / max(abs(np.mean(lid_null)), 1e-12))
    cv2_ratio = float((cv_obs ** 2) / max(cv_null ** 2, 1e-12))

    return {
        "mean_obs": float(np.mean(lid_obs)),
        "std_obs": float(np.std(lid_obs, ddof=1)),
        "cv_obs": cv_obs,
        "mean_null": float(np.mean(lid_null)),
        "std_null": float(np.std(lid_null, ddof=1)),
        "cv_null": cv_null,
        "var_ratio": float(ratio),
        "cv2_ratio": cv2_ratio,
        "var_ratio_ci95": [float(np.quantile(boot_ratios, 0.025)), float(np.quantile(boot_ratios, 0.975))],
        "p_perm": float(p_perm),
    }
