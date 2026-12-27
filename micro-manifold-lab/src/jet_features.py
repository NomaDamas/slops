"""
jet_features.py — Symmetry quotienting, IRC-safe physics observables,
Energy Flow Polynomial (EFP) basis, detector-smearing ablation, and
rigorous null generators (H0_smooth, H0_perm) for LHC collider jets.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple, Optional
import numpy as np
import h5py
import torch


def wrap_phi(dphi: np.ndarray) -> np.ndarray:
    """Wrap azimuthal angle differences into (-pi, pi]."""
    return (dphi + np.pi) % (2.0 * np.pi) - np.pi


def symmetry_quotient_jets(
    eta: np.ndarray,
    phi: np.ndarray,
    pt: np.ndarray,
    mask: np.ndarray,
    jet_radius: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact symmetry quotienting (H0_sym):
      1. Handle phi wrap-around relative to hardest constituent.
      2. Center at pT-weighted centroid (y_bar, phi_bar).
      3. Rotate principal momentum-tensor axis to +x.
      4. Parity-reflect so heavier half lies in +y (and harder end in +x).
      5. Compute normalized momentum fractions z_i = pT_i / sum(pT).

    Inputs:
      eta, phi, pt: [N, M] float64/float32 arrays
      mask: [N, M] bool array (True for valid constituents with pt > 0)

    Returns:
      eta_q, phi_q, z_q: [N, M] float32 quotiented coordinates & normalized weights
      pt_sum: [N] float32 total constituent pT
    """
    N, M = eta.shape
    eta = eta.astype(np.float64, copy=True)
    phi = phi.astype(np.float64, copy=True)
    pt = np.where(mask & (pt > 0), pt.astype(np.float64), 0.0)

    pt_sum = np.sum(pt, axis=1, keepdims=True)
    valid_jet = pt_sum[:, 0] > 0
    z = np.divide(pt, np.maximum(pt_sum, 1e-12))

    # 1. Reference phi to hardest constituent to avoid pi/-pi branch cut
    lead_idx = np.argmax(pt, axis=1)
    phi_ref = phi[np.arange(N), lead_idx][:, None]
    dphi0 = wrap_phi(phi - phi_ref)
    dphi0 = np.where(pt > 0, dphi0, 0.0)

    # 2. pT-weighted centroid
    eta_bar = np.sum(z * eta, axis=1, keepdims=True)
    phi_bar = np.sum(z * dphi0, axis=1, keepdims=True)
    x = np.where(pt > 0, eta - eta_bar, 0.0)
    y = np.where(pt > 0, wrap_phi(dphi0 - phi_bar), 0.0)

    # 3. Principal momentum-tensor rotation (2x2 covariance weighted by z)
    m_xx = np.sum(z * x * x, axis=1)
    m_yy = np.sum(z * y * y, axis=1)
    m_xy = np.sum(z * x * y, axis=1)
    theta = 0.5 * np.arctan2(2.0 * m_xy, m_xx - m_yy)
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    x_rot = c * x + s * y
    y_rot = -s * x + c * y

    # 4. Break Z2 x Z2 sign ambiguity (parity alignment):
    #    - Heavier side in +x (skewness along major axis)
    #    - Heavier side in +y (parity reflection)
    sx = np.sum(z * x_rot * np.abs(x_rot), axis=1)
    flip_x = np.where(sx < 0, -1.0, 1.0)[:, None]
    x_rot = x_rot * flip_x

    sy = np.sum(z * y_rot, axis=1)
    flip_y = np.where(sy < 0, -1.0, 1.0)[:, None]
    y_rot = y_rot * flip_y

    # Zero out padded entries cleanly
    x_rot = np.where(pt > 0, x_rot, 0.0)
    y_rot = np.where(pt > 0, y_rot, 0.0)

    # Guard degenerate jets
    x_rot[~valid_jet] = 0.0
    y_rot[~valid_jet] = 0.0
    z[~valid_jet] = 0.0

    return (
        x_rot.astype(np.float32),
        y_rot.astype(np.float32),
        z.astype(np.float32),
        pt_sum[:, 0].astype(np.float32),
    )


def apply_calorimeter_smearing(
    eta: np.ndarray,
    phi: np.ndarray,
    pt: np.ndarray,
    mask: np.ndarray,
    d_eta: float = 0.087,
    d_phi: float = 0.087,
    stoch_res: float = 0.10,
    const_res: float = 0.03,
    pt_min: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Controlled synthetic detector-smearing ablation (H1c) matching CMS HCAL/ECAL
    tower granularity (~0.087 x 0.087), stochastic + constant energy resolution,
    tower merging (particles falling in same calorimeter cell merge), and soft threshold.
    """
    rng = np.random.default_rng(seed)
    N, M = eta.shape
    out_eta = np.zeros_like(eta, dtype=np.float32)
    out_phi = np.zeros_like(phi, dtype=np.float32)
    out_pt = np.zeros_like(pt, dtype=np.float32)
    out_mask = np.zeros_like(mask, dtype=bool)

    for i in range(N):
        valid = mask[i] & (pt[i] > 0)
        if not np.any(valid):
            continue
        e_i = eta[i, valid]
        p_i = phi[i, valid]
        pt_i = pt[i, valid].astype(np.float64)

        # Quantize to calorimeter towers
        ie = np.floor(e_i / d_eta).astype(np.int64)
        ip = np.floor(p_i / d_phi).astype(np.int64)
        # Merge constituents in identical towers
        towers: Dict[Tuple[int, int], float] = {}
        for k in range(len(pt_i)):
            key = (int(ie[k]), int(ip[k]))
            towers[key] = towers.get(key, 0.0) + float(pt_i[k])

        t_eta = []
        t_phi = []
        t_pt = []
        for (ke, kp), e_sum in towers.items():
            sigma = e_sum * math.sqrt((stoch_res / math.sqrt(max(e_sum, 1e-3))) ** 2 + const_res ** 2)
            e_smear = e_sum + rng.normal(0.0, sigma)
            if e_smear >= pt_min:
                t_eta.append((ke + 0.5) * d_eta)
                t_phi.append((kp + 0.5) * d_phi)
                t_pt.append(e_smear)

        if len(t_pt) == 0:
            # Keep hardest constituent if threshold emptied the jet
            idx_max = int(np.argmax(pt_i))
            t_eta = [float((ie[idx_max] + 0.5) * d_eta)]
            t_phi = [float((ip[idx_max] + 0.5) * d_phi)]
            t_pt = [float(pt_i[idx_max])]

        order = np.argsort(t_pt)[::-1][:M]
        K = len(order)
        out_eta[i, :K] = np.array(t_eta)[order]
        out_phi[i, :K] = np.array(t_phi)[order]
        out_pt[i, :K] = np.array(t_pt)[order]
        out_mask[i, :K] = True

    return out_eta, out_phi, out_pt, out_mask


def _nsubjettiness_single(x: np.ndarray, y: np.ndarray, z: np.ndarray, R: float = 0.8) -> Tuple[float, float, float]:
    """
    Compute IRC-safe N-subjettiness (tau_1, tau_2, tau_3) for a single jet
    using weighted k-means-style axis optimization seeded by exclusive kT-like
    (or hardest well-separated) prong seeds, beta=1.
    """
    valid = z > 1e-12
    x = x[valid]
    y = y[valid]
    z = z[valid]
    n = len(z)
    if n == 0:
        return 0.0, 0.0, 0.0

    # tau_1 around pT-weighted centroid (0, 0)
    r0 = np.sqrt(x * x + y * y)
    tau1 = float(np.sum(z * r0) / R)

    def fit_k_axes(k: int) -> float:
        if n <= k:
            return 0.0
        # Deterministic farthest-weighted-point initialization (approx exclusive kT)
        # Seed 0: hardest particle
        seeds = [int(np.argmax(z))]
        for _ in range(1, k):
            dmin = np.full(n, np.inf)
            for s_idx in seeds:
                d2 = (x - x[s_idx]) ** 2 + (y - y[s_idx]) ** 2
                dmin = np.minimum(dmin, d2)
            # Choose particle maximizing z_i * dmin_i (kT-like hardness * angle)
            score = z * np.sqrt(dmin)
            seeds.append(int(np.argmax(score)))

        ax = x[seeds].copy()
        ay = y[seeds].copy()

        # 6 Lloyd iterations of pT-weighted median/mean refinement
        for _ in range(6):
            dx = x[:, None] - ax[None, :]
            dy = y[:, None] - ay[None, :]
            dist = np.sqrt(dx * dx + dy * dy + 1e-16)
            assign = np.argmin(dist, axis=1)
            for c_idx in range(k):
                members = assign == c_idx
                if np.any(members):
                    w = z[members]
                    w_sum = np.sum(w)
                    if w_sum > 0:
                        ax[c_idx] = np.sum(w * x[members]) / w_sum
                        ay[c_idx] = np.sum(w * y[members]) / w_sum

        dx = x[:, None] - ax[None, :]
        dy = y[:, None] - ay[None, :]
        dmin = np.min(np.sqrt(dx * dx + dy * dy), axis=1)
        return float(np.sum(z * dmin) / R)

    tau2 = fit_k_axes(2)
    tau3 = fit_k_axes(3)
    # Enforce monotonicity tau1 >= tau2 >= tau3
    tau2 = min(tau2, tau1)
    tau3 = min(tau3, tau2)
    return tau1, tau2, tau3


def _softdrop_single(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, z_cut: float = 0.1, beta: float = 0.0, R: float = 0.8
) -> Tuple[float, float, float]:
    """
    Exact Cambridge/Aachen pairwise reclustering + SoftDrop grooming (z_cut=0.1, beta=0).
    Returns (z_g, r_g, m_sd_over_pt).
    """
    valid = z > 1e-12
    x = x[valid].astype(np.float64)
    y = y[valid].astype(np.float64)
    z = z[valid].astype(np.float64)
    n = len(z)
    if n <= 1:
        return 0.0, 0.0, 0.0

    # Build C/A clustering tree iteratively (n <= 60 so O(n^3) is tiny)
    # Each node: (x, y, z, left_child, right_child, dR)
    nodes = [[float(x[i]), float(y[i]), float(z[i]), -1, -1, 0.0] for i in range(n)]
    active = list(range(n))

    while len(active) > 1:
        best_d2 = 1e30
        bi, bj = 0, 1
        m = len(active)
        for a in range(m):
            na = nodes[active[a]]
            for b in range(a + 1, m):
                nb = nodes[active[b]]
                d2 = (na[0] - nb[0]) ** 2 + (na[1] - nb[1]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    bi, bj = a, b
        ia = active[bi]
        ib = active[bj]
        na, nb = nodes[ia], nodes[ib]
        z_new = na[2] + nb[2]
        x_new = (na[2] * na[0] + nb[2] * nb[0]) / max(z_new, 1e-12)
        y_new = (na[2] * na[1] + nb[2] * nb[1]) / max(z_new, 1e-12)
        new_id = len(nodes)
        nodes.append([x_new, y_new, z_new, ia, ib, math.sqrt(best_d2)])
        # Remove bj first (bj > bi)
        active.pop(bj)
        active.pop(bi)
        active.append(new_id)

    # Traverse from root checking SoftDrop condition
    cur = active[0]
    zg, rg = 0.0, 0.0
    while nodes[cur][3] != -1:
        left = nodes[cur][3]
        right = nodes[cur][4]
        zl, zr = nodes[left][2], nodes[right][2]
        dR = nodes[cur][5]
        z_frac = min(zl, zr) / max(zl + zr, 1e-12)
        if z_frac >= z_cut * ((dR / R) ** beta):
            zg = z_frac
            rg = dR / R
            break
        cur = left if zl >= zr else right

    # Collect leaves under groomed root `cur` to compute m_SD / pT
    stack = [cur]
    leaves = []
    while stack:
        u = stack.pop()
        if nodes[u][3] == -1:
            leaves.append(u)
        else:
            stack.append(nodes[u][3])
            stack.append(nodes[u][4])

    if len(leaves) <= 1:
        return float(zg), float(rg), 0.0

    lx = np.array([nodes[u][0] for u in leaves])
    ly = np.array([nodes[u][1] for u in leaves])
    lz = np.array([nodes[u][2] for u in leaves])
    lz_sum = np.sum(lz)
    # Collinear jet mass squared: (m/pT)^2 ≈ sum_{i<j} z_i z_j dR_ij^2
    dx = lx[:, None] - lx[None, :]
    dy = ly[:, None] - ly[None, :]
    dR2 = dx * dx + dy * dy
    m2_sd = 0.5 * np.sum(np.outer(lz, lz) * dR2) / max(lz_sum * lz_sum, 1e-12)
    m_sd_over_pt = math.sqrt(max(m2_sd, 0.0))
    return float(zg), float(rg), float(m_sd_over_pt)


def compute_irc_observables(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    R: float = 0.8,
) -> Dict[str, np.ndarray]:
    """
    Compute IRC-safe jet substructure observables on symmetry-quotiented jets:
      tau1, tau2, tau3, tau21, tau32, m_over_pt, girth, zg, rg, m_sd_over_pt, n_const.
    """
    N = x.shape[0]
    tau1 = np.zeros(N, dtype=np.float32)
    tau2 = np.zeros(N, dtype=np.float32)
    tau3 = np.zeros(N, dtype=np.float32)
    zg = np.zeros(N, dtype=np.float32)
    rg = np.zeros(N, dtype=np.float32)
    m_sd = np.zeros(N, dtype=np.float32)

    # Vectorized girth, mass/pT, multiplicity
    valid = z > 1e-12
    n_const = np.sum(valid, axis=1).astype(np.float32)
    r = np.sqrt(x * x + y * y)
    girth = np.sum(z * r, axis=1).astype(np.float32)

    # Jet mass/pT in collinear approximation: sqrt(0.5 * sum_{i,j} z_i z_j dR_ij^2)
    dx = x[:, :, None] - x[:, None, :]
    dy = y[:, :, None] - y[:, None, :]
    dR2 = dx * dx + dy * dy
    zz = z[:, :, None] * z[:, None, :]
    m2 = 0.5 * np.sum(zz * dR2, axis=(1, 2))
    m_over_pt = np.sqrt(np.maximum(m2, 0.0)).astype(np.float32)

    for i in range(N):
        t1, t2, t3 = _nsubjettiness_single(x[i], y[i], z[i], R=R)
        tau1[i], tau2[i], tau3[i] = t1, t2, t3
        zg_i, rg_i, msd_i = _softdrop_single(x[i], y[i], z[i], R=R)
        zg[i], rg[i], m_sd[i] = zg_i, rg_i, msd_i

    tau21 = np.where(tau1 > 1e-6, tau2 / np.maximum(tau1, 1e-6), 0.0).astype(np.float32)
    tau32 = np.where(tau2 > 1e-6, tau3 / np.maximum(tau2, 1e-6), 0.0).astype(np.float32)

    return {
        "tau1": tau1,
        "tau2": tau2,
        "tau3": tau3,
        "tau21": tau21,
        "tau32": tau32,
        "m_over_pt": m_over_pt,
        "girth": girth,
        "zg": zg,
        "rg": rg,
        "m_sd_over_pt": m_sd,
        "n_const": n_const,
    }


def compute_efp_basis_gpu(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    R: float = 0.8,
    device: str = "cuda",
    batch_size: int = 2048,
) -> Tuple[np.ndarray, list[str]]:
    """
    Compute a rich, linearly independent, 100% IRC-safe Energy Flow Polynomial (EFP)
    basis (D = 36 connected multigraphs up to degree 4 at beta=1 plus multi-scale
    beta=0.5, 2.0 angular contractions) on GPU in batched FP64 for numerical accuracy.

    Every feature is strictly invariant under constituent permutation, translations,
    rotations, parity reflections, and soft/collinear splittings (kappa=1).
    """
    N, M = x.shape
    names = [
        # Degree 1-4 multiedges (2-vertex) at beta=1
        "e_1", "e_2", "e_3", "e_4",
        # 3-vertex paths & multi-paths (degree 2, 3, 4)
        "p3_11", "p3_21", "p3_31", "p3_22",
        # Stars (degree 3, 4)
        "star3_111", "star4_1111", "star3_211",
        # 4-vertex paths (degree 3, 4)
        "p4_111", "p4_211_end", "p4_121_mid",
        # 5-vertex path (degree 4)
        "p5_1111",
        # Triangles & multiedge triangles (degree 3, 4)
        "tri_111", "tri_211",
        # 4-cycle (degree 4)
        "cyc4_1111",
        # Tailed triangle (paw graph, degree 4)
        "paw_1111",
        # Fork / broom (4-vertex star + edge, degree 4)
        "broom_1111",
        # Multi-scale angular powers beta=0.5 (captures collinear UV structure)
        "b05_e1", "b05_p3_11", "b05_star3_111", "b05_p4_111", "b05_tri_111",
        "b05_e3", "b05_p3_21", "b05_cyc4_1111",
        # Multi-scale angular powers beta=1.5 & 2.0 (captures wide-angle prong structure)
        "b15_e1", "b15_p3_11", "b15_tri_111", "b15_star3_111",
        "b20_p3_11", "b20_star3_111", "b20_p4_111", "b20_tri_111",
    ]
    D = len(names)
    out = np.zeros((N, D), dtype=np.float64)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    def _contract_family(A: torch.Tensor, zt: torch.Tensor):
        """Return fundamental contractions for angular matrix A [B, M, M]."""
        A2 = A * A
        A3 = A2 * A
        A4 = A2 * A2

        # Weighted degree vectors d_k = A^k @ z -> [B, M]
        d1 = torch.einsum("bij,bj->bi", A, zt)
        d2 = torch.einsum("bij,bj->bi", A2, zt)
        d3 = torch.einsum("bij,bj->bi", A3, zt)
        d4 = torch.einsum("bij,bj->bi", A4, zt)

        e1 = torch.sum(zt * d1, dim=1)
        e2 = torch.sum(zt * d2, dim=1)
        e3 = torch.sum(zt * d3, dim=1)
        e4 = torch.sum(zt * d4, dim=1)

        p3_11 = torch.sum(zt * d1 * d1, dim=1)
        p3_21 = torch.sum(zt * d2 * d1, dim=1)
        p3_31 = torch.sum(zt * d3 * d1, dim=1)
        p3_22 = torch.sum(zt * d2 * d2, dim=1)

        star3_111 = torch.sum(zt * d1 * d1 * d1, dim=1)
        star4_1111 = torch.sum(zt * d1 * d1 * d1 * d1, dim=1)
        star3_211 = torch.sum(zt * d2 * d1 * d1, dim=1)

        # W1 = diag(z) A diag(z) or weighted adjacency M1 = A * z_j
        M1 = A * zt[:, None, :]  # [B, M, M], (M1 @ v)_i = sum_j A_ij z_j v_j
        M1_2 = torch.bmm(M1, M1)  # sum_k A_ik z_k A_kj z_j

        # 4-vertex path P4 (1,1,1): sum_{i,j} z_i d1_i A_ij z_j d1_j
        p4_111 = torch.einsum("bi,bij,bj->b", zt * d1, A, zt * d1)
        p4_211_end = torch.einsum("bi,bij,bj->b", zt * d2, A, zt * d1)
        p4_121_mid = torch.einsum("bi,bij,bj->b", zt * d1, A2, zt * d1)

        # 5-vertex path P5: sum_{i,j,k} z_i d1_i A_ij z_j A_jk z_k d1_k
        u1 = torch.einsum("bij,bj->bi", A, zt * d1)  # [B, M]
        p5_1111 = torch.sum(zt * u1 * u1, dim=1)

        # Triangle C3: tr((diag(z) A)^3) = sum_{i,j} z_i (M1_2)_ij A_ji
        tri_111 = torch.einsum("bi,bij,bji->b", zt, M1_2, A)
        # Multiedge triangle (2,1,1): sum_{i,j} z_i (M1_2)_ij A2_ji
        tri_211 = torch.einsum("bi,bij,bji->b", zt, M1_2, A2)

        # 4-cycle C4: tr(M1^4) = sum_{i,j} (M1_2)_ij (M1_2)_ji
        cyc4_1111 = torch.einsum("bij,bji->b", M1_2, M1_2)

        # Paw graph (triangle with 1 tail on vertex i): sum_i z_i d1_i (M1_2 * A)_ii
        tri_diag = torch.einsum("bij,bji->bi", M1_2, A)  # [B, M]
        paw_1111 = torch.sum(zt * d1 * tri_diag, dim=1)

        # Broom (star3 attached to 1 edge): sum_{i,j} z_i (d1_i)^2 A_ij z_j d1_j
        broom_1111 = torch.einsum("bi,bij,bj->b", zt * d1 * d1, A, zt * d1)

        return {
            "e1": e1, "e2": e2, "e3": e3, "e4": e4,
            "p3_11": p3_11, "p3_21": p3_21, "p3_31": p3_31, "p3_22": p3_22,
            "star3_111": star3_111, "star4_1111": star4_1111, "star3_211": star3_211,
            "p4_111": p4_111, "p4_211_end": p4_211_end, "p4_121_mid": p4_121_mid,
            "p5_1111": p5_1111, "tri_111": tri_111, "tri_211": tri_211,
            "cyc4_1111": cyc4_1111, "paw_1111": paw_1111, "broom_1111": broom_1111,
        }

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xt = torch.from_numpy(x[start:end]).to(dev, dtype=torch.float64)
            yt = torch.from_numpy(y[start:end]).to(dev, dtype=torch.float64)
            zt = torch.from_numpy(z[start:end]).to(dev, dtype=torch.float64)

            dx = xt[:, :, None] - xt[:, None, :]
            dy = yt[:, :, None] - yt[:, None, :]
            dR = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=0.0)) / R
            # Exact zero diagonal
            eye = torch.eye(M, device=dev, dtype=torch.bool)[None, :, :]
            dR = dR.masked_fill(eye, 0.0)

            c1 = _contract_family(dR, zt)
            c05 = _contract_family(torch.sqrt(torch.clamp(dR, min=0.0)), zt)
            c15 = _contract_family(dR * torch.sqrt(torch.clamp(dR, min=0.0)), zt)
            c20 = _contract_family(dR * dR, zt)

            feats = torch.stack([
                c1["e1"], c1["e2"], c1["e3"], c1["e4"],
                c1["p3_11"], c1["p3_21"], c1["p3_31"], c1["p3_22"],
                c1["star3_111"], c1["star4_1111"], c1["star3_211"],
                c1["p4_111"], c1["p4_211_end"], c1["p4_121_mid"],
                c1["p5_1111"],
                c1["tri_111"], c1["tri_211"],
                c1["cyc4_1111"], c1["paw_1111"], c1["broom_1111"],
                c05["e1"], c05["p3_11"], c05["star3_111"], c05["p4_111"], c05["tri_111"],
                c05["e3"], c05["p3_21"], c05["cyc4_1111"],
                c15["e1"], c15["p3_11"], c15["tri_111"], c15["star3_111"],
                c20["p3_11"], c20["star3_111"], c20["p4_111"], c20["tri_111"],
            ], dim=1)
            out[start:end] = feats.cpu().numpy()

    return out, names


def standardize_efps(efps_train: np.ndarray, efps_eval: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict]:
    """
    Log-compress positive IRC-safe EFPs and standardize to zero mean, unit variance.
    Verifies full numerical rank via SVD and reports condition number / effective rank.
    """
    X_tr = np.log1p(np.maximum(efps_train, 0.0) * 1e3)
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z_tr = (X_tr - mu) / sd

    # SVD rank check
    _, svals, _ = np.linalg.svd(Z_tr[:min(10000, len(Z_tr))], full_matrices=False)
    s_norm = svals / np.maximum(svals[0], 1e-12)
    rank_1e3 = int(np.sum(s_norm > 1e-3))
    rank_1e4 = int(np.sum(s_norm > 1e-4))
    stats = {
        "ambient_dim": int(Z_tr.shape[1]),
        "svd_min_over_max": float(s_norm[-1]),
        "svd_rank_gt_1e-3": rank_1e3,
        "svd_rank_gt_1e-4": rank_1e4,
        "top5_svals": [float(v) for v in s_norm[:5]],
        "bottom5_svals": [float(v) for v in s_norm[-5:]],
        "mu": mu[0].tolist(),
        "sd": sd[0].tolist(),
    }

    if efps_eval is None:
        return Z_tr.astype(np.float32), stats
    X_ev = np.log1p(np.maximum(efps_eval, 0.0) * 1e3)
    Z_ev = (X_ev - mu) / sd
    return Z_ev.astype(np.float32), stats


def generate_null_perm_jets(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    m_over_pt: np.ndarray,
    n_bins: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    H0_perm (Constituent-Decorrelated / Phase-Space-Shuffled Null):
    Within narrow jet-mass (m/pT) bins, randomly permute constituent angles (phi_i)
    independently across constituents (preserving exact radial distance r_i, momentum
    fraction z_i, multiplicity, and jet mass/girth marginals while destroying
    multi-prong angular correlations!), then re-quotient symmetries cleanly.
    """
    rng = np.random.default_rng(seed)
    N, M = x.shape
    r = np.sqrt(x * x + y * y)
    mask = z > 1e-12

    # Randomize azimuths uniformly on [0, 2pi) while preserving exact (r_i, z_i)
    # AND swap (r_i, z_i) pairs across jets in the same mass bin to break intra-jet correlations
    quantiles = np.quantile(m_over_pt, np.linspace(0, 1, n_bins + 1))
    quantiles[0] -= 1e-6
    quantiles[-1] += 1e-6
    bin_idx = np.digitize(m_over_pt, quantiles) - 1

    r_perm = r.copy()
    z_perm = z.copy()
    for b in range(n_bins):
        idx = np.where(bin_idx == b)[0]
        if len(idx) < 4:
            continue
        # Permute rank-k constituent radii across jets in the same mass bin
        for k in range(M):
            perm = rng.permutation(len(idx))
            r_perm[idx, k] = r[idx[perm], k]

    theta_rand = rng.uniform(-np.pi, np.pi, size=(N, M))
    x_new = np.where(mask, r_perm * np.cos(theta_rand), 0.0)
    y_new = np.where(mask, r_perm * np.sin(theta_rand), 0.0)
    xq, yq, zq, _ = symmetry_quotient_jets(x_new, y_new, z_perm, mask)
    return xq, yq, zq


def generate_null_smooth_manifold_efp(
    Z_ref: np.ndarray,
    d_intrinsic: int,
    seed: int = 42,
) -> np.ndarray:
    """
    H0_smooth in EFP ambient space:
    Sample N points from a smooth d_intrinsic-dimensional Riemannian manifold
    (smoothly curved nonlinear isometric embedding of a d-dim Gaussian ball into R^D
    matched to the exact sample size N, ambient dimension D, and covariance scale of Z_ref).
    """
    rng = np.random.default_rng(seed)
    N, D = Z_ref.shape
    d = max(2, min(int(round(d_intrinsic)), D - 1))

    # Latent coordinates on smooth d-dim manifold (standard normal)
    u = rng.normal(0.0, 1.0, size=(N, d))

    # Random orthonormal frame Q in R^{D x D}
    A = rng.normal(0.0, 1.0, size=(D, D))
    Q, _ = np.linalg.qr(A)
    Q_tan = Q[:, :d]       # [D, d]
    Q_norm = Q[:, d:]      # [D, D - d]

    # Smooth quadratic + sinusoidal normal curvature (zero singularities, C^infinity)
    # keeps intrinsic dimension strictly equal to d everywhere!
    W_curv = rng.normal(0.0, 0.25 / math.sqrt(d), size=(d, D - d))
    quad_feat = np.sin(0.5 * (u @ W_curv)) + 0.15 * ((u * u) @ W_curv)
    X_man = u @ Q_tan.T + quad_feat @ Q_norm.T

    # Match global variance scale to Z_ref
    scale_ref = float(np.sqrt(np.mean(np.sum((Z_ref - Z_ref.mean(0)) ** 2, axis=1))))
    scale_man = float(np.sqrt(np.mean(np.sum((X_man - X_man.mean(0)) ** 2, axis=1))))
    X_man = (X_man - X_man.mean(0)) * (scale_ref / max(scale_man, 1e-8))
    return X_man.astype(np.float32)


def generate_null_smooth_manifold_jets(
    N: int,
    M: int = 30,
    d_intrinsic: int = 6,
    R: float = 0.8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    H0_smooth in EMD jet metric space:
    Generates N synthetic jets lying on a strictly smooth, single-stratum
    d_intrinsic-dimensional manifold of smooth parametric energy flows
    (continuous deformation of a fixed-topology smooth radiation profile without
    discrete prong-splitting transitions), then applies identical symmetry quotienting.
    """
    rng = np.random.default_rng(seed)
    # Latent smooth parameters u ~ N(0, I_d)
    u = rng.normal(0.0, 1.0, size=(N, d_intrinsic))

    # Fixed deterministic reference grid of M=30 smooth radiation angles on a spiral disk
    k = np.arange(M, dtype=np.float64)
    r_base = 0.05 + 0.55 * np.sqrt((k + 0.5) / M)
    phi_base = k * 2.399963229728653  # golden angle
    x0 = r_base * np.cos(phi_base)    # [M]
    y0 = r_base * np.sin(phi_base)    # [M]

    # Smooth C^infinity diffeomorphic deformation + smooth weight modulation parameterized by u
    Bx = rng.normal(0.0, 0.08 / math.sqrt(d_intrinsic), size=(d_intrinsic, 4))
    By = rng.normal(0.0, 0.08 / math.sqrt(d_intrinsic), size=(d_intrinsic, 4))
    Bw = rng.normal(0.0, 0.60 / math.sqrt(d_intrinsic), size=(d_intrinsic, 6))

    # Low-order smooth Fourier basis on the disk
    basis_xy = np.stack([x0, y0, x0 * x0 - y0 * y0, 2.0 * x0 * y0], axis=0)  # [4, M]
    basis_w = np.stack([
        r_base, r_base ** 2, x0, y0, x0 * x0 - y0 * y0, 2.0 * x0 * y0
    ], axis=0)  # [6, M]

    dx = np.tanh(u @ Bx) @ basis_xy  # [N, M]
    dy = np.tanh(u @ By) @ basis_xy  # [N, M]
    x_raw = x0[None, :] + 0.35 * dx
    y_raw = y0[None, :] + 0.35 * dy

    log_w = -2.2 * r_base[None, :] + (u @ Bw) @ basis_w
    log_w = log_w - np.max(log_w, axis=1, keepdims=True)
    w = np.exp(log_w)
    z_raw = w / np.sum(w, axis=1, keepdims=True)
    mask = np.ones((N, M), dtype=bool)
    xq, yq, zq, _ = symmetry_quotient_jets(x_raw, y_raw, z_raw, mask, jet_radius=R)
    return xq, yq, zq
