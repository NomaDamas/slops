from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import ttest_rel, wilcoxon

from qbridge_v2.ifpp import (
    HardwareNativeASIFPPParams,
    TriadicCatalogInstance,
    _apply_givens_np_inplace,
    _build_dicke_givens_maps,
    build_1d_snake_flo_schedule,
    dicke_basis,
    evaluate_distribution_metrics,
    make_triadic_catalog_instance,
    train_as_ifpp,
    train_gartrell_psd_ndpp,
    train_symmetric_kdpp,
)


@dataclass(frozen=True)
class EmpiricalMarginalTarget:
    num_modes: int
    active_modes: int
    k: int
    duplicate_pairs: tuple[tuple[int, int], ...]
    triangles: tuple[tuple[int, int, int], ...]
    target_p1: np.ndarray
    target_p2: np.ndarray
    target_p3: np.ndarray
    num_baskets: int
    seed: int


@dataclass(frozen=True)
class MarginalTrainingResult:
    params: HardwareNativeASIFPPParams
    optimizer: str
    num_modes: int
    active_modes: int
    k: int
    num_shots_per_eval: int
    num_steps: int
    num_shot_evals: int
    initial_loss: float
    final_loss: float
    best_loss: float
    loss_history: tuple[float, ...]
    p1_mae: float
    p2_mae: float
    p3_mae: float
    target_triangle_mass: float
    learned_triangle_mass: float
    target_mean_r3: float
    learned_mean_r3: float
    learned_p_dup: float
    train_seconds: float
    final_eval_shots: int


def compute_triadic_witnesses_from_cell_probs(
    cell_probs: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    pr = np.asarray(cell_probs, dtype=np.float64)
    if pr.shape != (8,):
        raise ValueError(f"Expected 8 binary projection probabilities, got shape {pr.shape}")
    total = float(np.sum(pr))
    if total <= 0.0:
        raise ValueError("Cell probabilities must have positive sum")
    pr = pr / total
    q000, q001, q010, q011, q100, q101, q110, q111 = [float(x) for x in pr]
    p1 = q100 + q101 + q110 + q111
    p2 = q010 + q011 + q110 + q111
    p3 = q001 + q011 + q101 + q111
    p12 = q110 + q111
    p23 = q011 + q111
    p13 = q101 + q111
    p123 = q111

    r3 = p123 / (p1 * p2 * p3) if min(p1, p2, p3) > 1e-15 else 0.0
    r2_12 = p12 / (p1 * p2) if min(p1, p2) > 1e-15 else 0.0
    r2_23 = p23 / (p2 * p3) if min(p2, p3) > 1e-15 else 0.0
    r2_13 = p13 / (p1 * p3) if min(p1, p3) > 1e-15 else 0.0
    r2_max = max(r2_12, r2_23, r2_13)
    r2_mean = (r2_12 + r2_23 + r2_13) / 3.0
    sharp_ceiling = 9.0 / (1.0 + 8.0 * p123)

    w_sqrt_sum = (
        math.sqrt(max(0.0, q100 * q011))
        + math.sqrt(max(0.0, q010 * q101))
        + math.sqrt(max(0.0, q001 * q110))
    )
    w_denom = w_sqrt_sum * w_sqrt_sum
    w_hurwitz = (q000 * q111) / w_denom if w_denom > 1e-30 else (float("inf") if q000 * q111 > 0.0 else 0.0)

    return {
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p12": p12,
        "p23": p23,
        "p13": p13,
        "p123": p123,
        "r3": r3,
        "r2_12": r2_12,
        "r2_23": r2_23,
        "r2_13": r2_13,
        "r2_max": r2_max,
        "r2_mean": r2_mean,
        "r3_over_max1_r2": r3 / max(1.0, r2_max),
        "r3_over_mean_r2": r3 / max(1.0, r2_mean),
        "sharp_psd_ndpp_ceiling": sharp_ceiling,
        "w_hurwitz": w_hurwitz,
        "violates_universal_9x": float((r3 / max(1.0, r2_max)) > 9.0),
        "violates_sharp_max_r2": float((r3 / max(1.0, r2_max)) > sharp_ceiling),
        "violates_sharp_mean_r2": float((r3 / max(1.0, r2_mean)) > sharp_ceiling),
        "violates_w_hurwitz": float(w_hurwitz > 1.0),
    }


def build_fixed_k_sharpness_kernel(
    num_modes: int,
    c1: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if num_modes < 6:
        raise ValueError(f"Sharpness construction requires num_modes >= 6, got {num_modes}")
    m2 = num_modes - 3
    s1 = 1.0
    a1 = 1.0
    s2 = float(c1) / float(m2)
    c2 = (float(c1) ** 1.5) / 9.0
    a2 = math.sqrt((9.0 * c2) / float(m2))
    v_mat = np.zeros((num_modes, 2), dtype=np.float64)
    v_mat[:3, 0] = math.sqrt(s1)
    v_mat[3:, 1] = math.sqrt(s2)
    a_mat = np.zeros((num_modes, num_modes), dtype=np.float64)
    a_mat[0, 1] = a1
    a_mat[1, 2] = a1
    a_mat[2, 0] = a1
    for j in range(m2):
        u = 3 + j
        v = 3 + ((j + 1) % m2)
        a_mat[u, v] += a2
    a_mat = a_mat - a_mat.T
    l_mat = v_mat @ v_mat.T + a_mat
    return l_mat, v_mat, a_mat


def evaluate_fixed_k3_psd_ndpp_exact(
    v_mat: np.ndarray,
    a_mat: np.ndarray,
    target_triple: tuple[int, int, int] = (0, 1, 2),
) -> dict[str, float]:
    m = v_mat.shape[0]
    r = v_mat.shape[1]
    sub_arr = np.asarray(list(itertools.combinations(range(m), 3)), dtype=np.int64)
    v_sub = v_mat[sub_arr]
    v_vec = np.stack(
        [
            a_mat[sub_arr[:, 1], sub_arr[:, 2]],
            -a_mat[sub_arr[:, 0], sub_arr[:, 2]],
            a_mat[sub_arr[:, 0], sub_arr[:, 1]],
        ],
        axis=1,
    )
    skew_term = np.sum(np.einsum("nji,nj->ni", v_sub, v_vec) ** 2, axis=1)
    if r < 3:
        sym_term = np.zeros(sub_arr.shape[0], dtype=np.float64)
    elif r == 3:
        d = np.linalg.det(v_sub)
        sym_term = d * d
    else:
        sv = np.linalg.svd(v_sub, compute_uv=False)
        p3 = sv[:, 0] * sv[:, 1] * sv[:, 2]
        sym_term = p3 * p3
    dets = sym_term + skew_term
    z_val = float(np.sum(dets))
    if z_val <= 0.0:
        raise ValueError("Degenerate kernel with Z_3 = 0")
    probs = dets / z_val

    t0, t1, t2 = target_triple
    cell_probs = np.zeros(8, dtype=np.float64)
    d_by_cnt = np.zeros(4, dtype=np.float64)
    for idx, s in enumerate(sub_arr):
        b0 = int(t0 in s)
        b1 = int(t1 in s)
        b2 = int(t2 in s)
        cell_idx = (b0 << 2) | (b1 << 1) | b2
        cell_probs[cell_idx] += float(probs[idx])
        d_by_cnt[b0 + b1 + b2] += float(dets[idx])

    metrics = compute_triadic_witnesses_from_cell_probs(cell_probs)
    d0, d1, d2, d3 = [float(x) for x in d_by_cnt]
    metrics["d0"] = d0
    metrics["d1"] = d1
    metrics["d2"] = d2
    metrics["d3"] = d3
    metrics["d0_d3_over_d1_d2"] = (d0 * d3) / (d1 * d2) if (d1 > 0.0 and d2 > 0.0) else 0.0
    return metrics


def verify_master_lemma_sos_identity(
    n_trials: int = 500,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    max_sos_rel_err = 0.0
    min_master_ratio = float("inf")
    min_d12_over_d03 = float("inf")
    max_w_hurwitz = 0.0
    max_sharp_product = 0.0

    for trial in range(n_trials):
        m2 = (3, 4, 5, 7)[trial % 4]
        beta = rng.uniform(0.1, 10.0, size=m2)
        t_beta = float(np.sum(beta))
        rv = rng.normal(size=m2)
        rv = rv / float(np.linalg.norm(rv)) * float(rng.uniform(0.0, 1.0))
        eta = 1.0 - float(np.sum(rv * rv))
        a_skew = rng.normal(size=(m2, m2))
        a_skew = a_skew - a_skew.T

        lhs_a = sum(
            (1.0 - rv[x] * rv[x] - rv[y] * rv[y]) * (a_skew[x, y] ** 2)
            for x in range(m2)
            for y in range(x + 1, m2)
        )
        lhs_b = 0.0
        for x in range(m2):
            for y in range(m2):
                if y == x:
                    continue
                for z in range(y + 1, m2):
                    if z == x:
                        continue
                    term = (
                        math.sqrt(beta[z]) * rv[y] * a_skew[x, y]
                        - math.sqrt(beta[y]) * rv[z] * a_skew[x, z]
                    )
                    lhs_b += term * term
        rhs = sum(
            (t_beta - beta[x] - beta[y]) * (a_skew[x, y] ** 2)
            for x in range(m2)
            for y in range(x + 1, m2)
        )
        diff = t_beta * lhs_a + lhs_b - rhs
        sos = sum(
            eta * (beta[x] + beta[y]) * (a_skew[x, y] ** 2)
            for x in range(m2)
            for y in range(x + 1, m2)
        )
        for x in range(m2):
            for y in range(x + 1, m2):
                for z in range(y + 1, m2):
                    t1 = math.sqrt(beta[y]) * rv[z] * a_skew[x, y] - math.sqrt(beta[z]) * rv[y] * a_skew[x, z]
                    t2 = math.sqrt(beta[x]) * rv[z] * a_skew[x, y] + math.sqrt(beta[z]) * rv[x] * a_skew[y, z]
                    t3 = math.sqrt(beta[x]) * rv[y] * a_skew[x, z] - math.sqrt(beta[y]) * rv[x] * a_skew[y, z]
                    sos += t1 * t1 + t2 * t2 + t3 * t3
        rel_err = abs(diff - sos) / max(1.0, abs(diff), abs(sos))
        max_sos_rel_err = max(max_sos_rel_err, rel_err)

        m = 3 + m2
        r = int(rng.integers(1, m + 1))
        v_mat = rng.normal(size=(m, r)) * (10.0 ** rng.uniform(-1.5, 1.0, size=(m, 1)))
        a_full = rng.normal(scale=10.0 ** rng.uniform(-1.0, 2.0), size=(m, m))
        a_full = a_full - a_full.T
        s_mat = v_mat @ v_mat.T
        tr1 = float(np.trace(s_mat[:3, :3]))
        tr2 = float(np.trace(s_mat[3:, 3:]))
        ev = evaluate_fixed_k3_psd_ndpp_exact(v_mat, a_full, (0, 1, 2))
        if ev["d3"] > 0.0 and tr1 > 0.0:
            min_master_ratio = min(min_master_ratio, ev["d2"] / ((tr2 / tr1) * ev["d3"]))
        if ev["d0"] > 0.0 and tr2 > 0.0:
            min_master_ratio = min(min_master_ratio, ev["d1"] / ((tr1 / tr2) * ev["d0"]))
        if ev["d0"] * ev["d3"] > 0.0:
            min_d12_over_d03 = min(min_d12_over_d03, (ev["d1"] * ev["d2"]) / (ev["d0"] * ev["d3"]))
        max_w_hurwitz = max(max_w_hurwitz, ev["w_hurwitz"])
        if ev["r2_mean"] > 0.0:
            max_sharp_product = max(
                max_sharp_product, (ev["r3"] / ev["r2_mean"]) * (1.0 + 8.0 * ev["p123"])
            )

    return {
        "max_sos_rel_err": max_sos_rel_err,
        "min_master_ratio": min_master_ratio,
        "min_d12_over_d03": min_d12_over_d03,
        "max_w_hurwitz": max_w_hurwitz,
        "max_sharp_product": max_sharp_product,
    }


def evaluate_rigetti_qpu_json_witnesses(
    json_path: str | Path,
    num_bootstrap: int = 20000,
    seed: int = 20261228,
) -> list[dict[str, Any]]:
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for run in payload["physical_qpu_runs"]:
        hist = run["raw_bitstring_histogram"]
        for regime in ("raw", "postselected"):
            cell_counts = np.zeros(8, dtype=np.int64)
            for bs, cnt in hist.items():
                if regime == "postselected" and bs.count("1") != 3:
                    continue
                cell_idx = (int(bs[3]) << 2) | (int(bs[4]) << 1) | int(bs[5])
                cell_counts[cell_idx] += int(cnt)
            n_total = int(np.sum(cell_counts))
            probs = cell_counts / float(n_total)
            obs = compute_triadic_witnesses_from_cell_probs(probs)

            draws = rng.multinomial(n_total, probs, size=int(num_bootstrap)) / float(n_total)
            q000, q001, q010, q011, q100, q101, q110, q111 = [draws[:, j] for j in range(8)]
            p3 = q100 + q101 + q110 + q111
            p4 = q010 + q011 + q110 + q111
            p5 = q001 + q011 + q101 + q111
            p34 = q110 + q111
            p45 = q011 + q111
            p35 = q101 + q111
            p345 = q111
            r3 = p345 / np.maximum(p3 * p4 * p5, 1e-30)
            r2_34 = p34 / np.maximum(p3 * p4, 1e-30)
            r2_45 = p45 / np.maximum(p4 * p5, 1e-30)
            r2_35 = p35 / np.maximum(p3 * p5, 1e-30)
            r2_max = np.maximum(np.maximum(r2_34, r2_45), r2_35)
            r2_mean = (r2_34 + r2_45 + r2_35) / 3.0
            ratio_max = r3 / np.maximum(1.0, r2_max)
            ratio_mean = r3 / np.maximum(1.0, r2_mean)
            sharp_c = 9.0 / (1.0 + 8.0 * p345)
            w_den = (
                np.sqrt(q100 * q011) + np.sqrt(q010 * q101) + np.sqrt(q001 * q110)
            ) ** 2
            w_h = np.where(w_den > 1e-30, (q000 * q111) / np.maximum(w_den, 1e-30), np.inf)

            rows.append(
                {
                    "label": str(run["label"]),
                    "regime": regime,
                    "n_shots": n_total,
                    "cell_counts": cell_counts.tolist(),
                    **obs,
                    "r3_over_max1_r2_ci95": [
                        float(np.quantile(ratio_max, 0.025)),
                        float(np.quantile(ratio_max, 0.975)),
                    ],
                    "r3_over_mean_r2_ci95": [
                        float(np.quantile(ratio_mean, 0.025)),
                        float(np.quantile(ratio_mean, 0.975)),
                    ],
                    "w_hurwitz_ci95": [
                        float(np.quantile(w_h, 0.025)),
                        float(np.quantile(w_h, 0.975)),
                    ],
                    "p_boot_max_gt_9": float(np.mean(ratio_max > 9.0)),
                    "p_boot_max_gt_sharp": float(np.mean(ratio_max > sharp_c)),
                    "p_boot_mean_gt_9": float(np.mean(ratio_mean > 9.0)),
                    "p_boot_mean_gt_sharp": float(np.mean(ratio_mean > sharp_c)),
                    "p_boot_w_hurwitz_gt_1": float(np.mean(w_h > 1.0)),
                }
            )
    return rows


def extract_empirical_marginals_from_baskets(
    baskets: np.ndarray,
    triangles: Sequence[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(baskets, dtype=np.float64)
    n_baskets = float(x.shape[0])
    if n_baskets <= 0.0:
        raise ValueError("baskets must be non-empty")
    p1 = np.mean(x, axis=0)
    p2 = (x.T @ x) / n_baskets
    np.fill_diagonal(p2, 0.0)
    tri_arr = np.asarray(triangles, dtype=np.int64)
    if tri_arr.size == 0:
        p3 = np.zeros(0, dtype=np.float64)
    else:
        p3 = np.mean(
            x[:, tri_arr[:, 0]] * x[:, tri_arr[:, 1]] * x[:, tri_arr[:, 2]],
            axis=0,
        )
    return p1, p2, p3


def make_scalable_triadic_baskets(
    num_modes: int,
    k: int = 3,
    num_baskets: int = 20000,
    tri_mass_prob: float = 0.65,
    seed: int = 42,
) -> tuple[EmpiricalMarginalTarget, np.ndarray]:
    if num_modes < 8:
        raise ValueError(f"num_modes must be >= 8, got {num_modes}")
    if k < 3:
        raise ValueError(f"k must be >= 3, got {k}")
    if num_modes >= 12:
        duplicate_pairs: tuple[tuple[int, int], ...] = (
            (0, num_modes - 2),
            (num_modes - 3, num_modes - 1),
        )
    else:
        duplicate_pairs = ((0, num_modes - 1),)
    active_modes = num_modes - len(duplicate_pairs)

    tris: list[tuple[int, int, int]] = []
    for start in range(0, active_modes - 2, 3):
        tris.append((start, start + 1, start + 2))
    if active_modes >= 7:
        tris.append((1, 2, 3))
    if active_modes >= 10:
        tris.append((4, 5, 6))
    triangles = tuple(sorted({tuple(sorted(t)) for t in tris}))
    tri_set = set(triangles)

    rng = np.random.default_rng(seed)
    unary_act = rng.uniform(-0.18, 0.18, size=active_modes)
    u_max = float(np.max(unary_act))
    tri_logits = np.array([sum(unary_act[i] for i in t) for t in triangles], dtype=np.float64)
    tri_logits -= float(np.max(tri_logits))
    tri_weights = np.exp(tri_logits)
    tri_probs = tri_weights / float(np.sum(tri_weights))

    dup_active_map = {a: b for a, b in duplicate_pairs}
    baskets = np.zeros((int(num_baskets), num_modes), dtype=np.uint8)
    n_tri_draws = int(rng.binomial(int(num_baskets), float(tri_mass_prob)))

    for idx in range(int(num_baskets)):
        if idx < n_tri_draws:
            t = triangles[int(rng.choice(len(triangles), p=tri_probs))]
            if k == 3:
                chosen_act = t
            else:
                rem_pool = [m_i for m_i in range(active_modes) if m_i not in t]
                extra = rng.choice(rem_pool, size=k - 3, replace=False).tolist()
                chosen_act = tuple(sorted(list(t) + extra))
        else:
            while True:
                cand = tuple(sorted(rng.choice(active_modes, size=k, replace=False).tolist()))
                if k == 3 and cand in tri_set:
                    continue
                acc_log = float(sum(unary_act[i] - u_max for i in cand))
                if math.log(rng.random()) <= acc_log:
                    chosen_act = cand
                    break

        for a in chosen_act:
            if a in dup_active_map:
                mode_out = a if rng.random() < 0.5 else dup_active_map[a]
                baskets[idx, mode_out] = 1
            else:
                baskets[idx, a] = 1

    rng.shuffle(baskets)
    p1, p2, p3 = extract_empirical_marginals_from_baskets(baskets, triangles)
    target = EmpiricalMarginalTarget(
        num_modes=num_modes,
        active_modes=active_modes,
        k=k,
        duplicate_pairs=duplicate_pairs,
        triangles=triangles,
        target_p1=p1,
        target_p2=p2,
        target_p3=p3,
        num_baskets=int(num_baskets),
        seed=int(seed),
    )
    return target, baskets


def _unpack_hardware_params(
    x: np.ndarray,
    num_modes: int,
    active_modes: int,
    k: int,
    duplicate_pairs: tuple[tuple[int, int], ...],
    n_int_layers: int,
    mid_sublayers: int,
    w_sublayers: int,
    flo_layers: tuple[tuple[int, ...], ...],
    total_g: int,
) -> HardwareNativeASIFPPParams:
    n_z = (n_int_layers + 1) * active_modes
    thetas = x[:total_g].copy()
    phis = x[total_g : 2 * total_g].copy()
    z_phases = x[2 * total_g : 2 * total_g + n_z].reshape(n_int_layers + 1, active_modes).copy()
    hubbard_phi = x[2 * total_g + n_z :].reshape(n_int_layers, active_modes - 1).copy()
    return HardwareNativeASIFPPParams(
        num_modes=num_modes,
        active_modes=active_modes,
        k=k,
        duplicate_pairs=duplicate_pairs,
        n_int_layers=n_int_layers,
        mid_sublayers=mid_sublayers,
        w_sublayers=w_sublayers,
        flo_layers=flo_layers,
        thetas=thetas,
        phis=phis,
        z_phases=z_phases,
        hubbard_phi=hubbard_phi,
    )


def _forward_active_probs_dicke(
    x: np.ndarray,
    r: int,
    n_int: int,
    flo_layers: tuple[tuple[int, ...], ...],
    total_g: int,
    init_idx: int,
    pair_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    occ: np.ndarray,
    adj_occ: np.ndarray,
) -> np.ndarray:
    n_z = (n_int + 1) * r
    thetas = x[:total_g]
    phis = x[total_g : 2 * total_g]
    z_ph = x[2 * total_g : 2 * total_g + n_z].reshape(n_int + 1, r)
    hub = x[2 * total_g + n_z :].reshape(n_int, r - 1)

    psi = np.zeros(occ.shape[0], dtype=np.complex128)
    psi[init_idx] = 1.0 + 0.0j
    gp = 0
    for b in range(n_int + 1):
        for p in flo_layers[b]:
            i10, i01 = pair_maps[p]
            _apply_givens_np_inplace(psi, i10, i01, float(thetas[gp]), float(phis[gp]))
            gp += 1
        psi *= np.exp(-1j * (occ @ z_ph[b]))
        if b < n_int:
            psi *= np.exp(-1j * (adj_occ @ hub[b]))

    probs = np.real(np.conj(psi) * psi)
    probs = np.maximum(probs, 0.0)
    total = float(np.sum(probs))
    if total > 0.0:
        probs /= total
    return probs


def sample_as_ifpp_shots(
    x: np.ndarray,
    num_modes: int,
    active_modes: int,
    k: int,
    duplicate_pairs: Sequence[tuple[int, int]],
    n_int: int,
    flo_layers: tuple[tuple[int, ...], ...],
    total_g: int,
    init_idx: int,
    pair_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    states_arr: np.ndarray,
    occ: np.ndarray,
    adj_occ: np.ndarray,
    num_shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    p_act = _forward_active_probs_dicke(
        x, active_modes, n_int, flo_layers, total_g, init_idx, pair_maps, occ, adj_occ
    )
    cdf = np.cumsum(p_act)
    cdf[-1] = 1.0
    u = rng.random(int(num_shots))
    chosen_idx = np.searchsorted(cdf, u, side="right")
    chosen_idx = np.minimum(chosen_idx, len(p_act) - 1)

    act_samples = occ[chosen_idx].astype(np.uint8)
    full_samples = np.zeros((int(num_shots), num_modes), dtype=np.uint8)
    full_samples[:, :active_modes] = act_samples
    for a, b in duplicate_pairs:
        present = full_samples[:, a] == 1
        flip = rng.random(int(num_shots)) < 0.5
        move = present & flip
        full_samples[move, a] = 0
        full_samples[move, b] = 1
    return full_samples


def compute_marginal_matching_loss_from_shots(
    samples: np.ndarray,
    target_p1: np.ndarray,
    target_p2: np.ndarray,
    triangles: Sequence[tuple[int, int, int]],
    target_p3: np.ndarray,
    w1: float = 1.0,
    w2: float = 2.0,
    w3: float = 8.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    p1, p2, p3 = extract_empirical_marginals_from_baskets(samples, triangles)
    diff1 = p1 - target_p1
    diff2 = p2 - target_p2
    diff3 = p3 - target_p3
    loss1 = float(np.sum(diff1 * diff1))
    loss2 = 0.5 * float(np.sum(diff2 * diff2))
    loss3 = float(np.sum(diff3 * diff3)) if diff3.size > 0 else 0.0
    total = float(w1) * loss1 + float(w2) * loss2 + float(w3) * loss3
    return total, p1, p2, p3


def parameter_shift_marginal_gradient_from_shots(
    x: np.ndarray,
    param_indices: Sequence[int],
    num_modes: int,
    active_modes: int,
    k: int,
    duplicate_pairs: Sequence[tuple[int, int]],
    n_int: int,
    flo_layers: tuple[tuple[int, ...], ...],
    total_g: int,
    init_idx: int,
    pair_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    states_arr: np.ndarray,
    occ: np.ndarray,
    adj_occ: np.ndarray,
    target_p1: np.ndarray,
    target_p2: np.ndarray,
    triangles: Sequence[tuple[int, int, int]],
    target_p3: np.ndarray,
    w1: float,
    w2: float,
    w3: float,
    num_shots: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, int]:
    base_samples = sample_as_ifpp_shots(
        x,
        num_modes,
        active_modes,
        k,
        duplicate_pairs,
        n_int,
        flo_layers,
        total_g,
        init_idx,
        pair_maps,
        states_arr,
        occ,
        adj_occ,
        num_shots,
        rng,
    )
    base_loss, p1_0, p2_0, p3_0 = compute_marginal_matching_loss_from_shots(
        base_samples, target_p1, target_p2, triangles, target_p3, w1=w1, w2=w2, w3=w3
    )
    eval_count = 1
    d1 = (2.0 * float(w1)) * (p1_0 - target_p1)
    d2 = float(w2) * (p2_0 - target_p2)
    d3 = (
        (2.0 * float(w3)) * (p3_0 - target_p3)
        if len(target_p3) > 0
        else np.zeros(0, dtype=np.float64)
    )

    grad = np.zeros_like(x, dtype=np.float64)
    c_plus = (2.0 + math.sqrt(2.0)) / 4.0
    c_minus = (2.0 - math.sqrt(2.0)) / 4.0

    def _eval_margs(vec: np.ndarray, seed_val: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sh = sample_as_ifpp_shots(
            vec,
            num_modes,
            active_modes,
            k,
            duplicate_pairs,
            n_int,
            flo_layers,
            total_g,
            init_idx,
            pair_maps,
            states_arr,
            occ,
            adj_occ,
            num_shots,
            np.random.default_rng(seed_val),
        )
        return extract_empirical_marginals_from_baskets(sh, triangles)

    for idx in param_indices:
        if idx < 2 * total_g:
            crn1 = int(rng.integers(0, 2**31 - 1))
            crn3 = int(rng.integers(0, 2**31 - 1))
            xp1 = x.copy()
            xm1 = x.copy()
            xp3 = x.copy()
            xm3 = x.copy()
            xp1[idx] += 0.25 * math.pi
            xm1[idx] -= 0.25 * math.pi
            xp3[idx] += 0.75 * math.pi
            xm3[idx] -= 0.75 * math.pi
            p1_p1, p2_p1, p3_p1 = _eval_margs(xp1, crn1)
            p1_m1, p2_m1, p3_m1 = _eval_margs(xm1, crn1)
            p1_p3, p2_p3, p3_p3 = _eval_margs(xp3, crn3)
            p1_m3, p2_m3, p3_m3 = _eval_margs(xm3, crn3)
            eval_count += 4
            dp1 = c_plus * (p1_p1 - p1_m1) - c_minus * (p1_p3 - p1_m3)
            dp2 = c_plus * (p2_p1 - p2_m1) - c_minus * (p2_p3 - p2_m3)
            dp3 = c_plus * (p3_p1 - p3_m1) - c_minus * (p3_p3 - p3_m3)
        else:
            crn = int(rng.integers(0, 2**31 - 1))
            xp = x.copy()
            xm = x.copy()
            xp[idx] += 0.5 * math.pi
            xm[idx] -= 0.5 * math.pi
            p1_p, p2_p, p3_p = _eval_margs(xp, crn)
            p1_m, p2_m, p3_m = _eval_margs(xm, crn)
            eval_count += 2
            dp1 = 0.5 * (p1_p - p1_m)
            dp2 = 0.5 * (p2_p - p2_m)
            dp3 = 0.5 * (p3_p - p3_m)

        grad[idx] = float(np.sum(d1 * dp1) + np.sum(d2 * dp2) + np.sum(d3 * dp3))

    return base_loss, grad, eval_count


def _build_delocalized_init(
    r: int,
    k: int,
    n_int_layers: int,
    flo_layers: tuple[tuple[int, ...], ...],
    rng: np.random.Generator,
) -> np.ndarray:
    total_g = sum(len(layer) for layer in flo_layers)
    n_z = (n_int_layers + 1) * r
    n_h = n_int_layers * (r - 1)
    thetas = rng.normal(scale=0.30, size=total_g)
    span = r - k
    idx = 0
    for _particle in range(k - 1, -1, -1):
        for step_idx in range(span):
            rem = float(span - step_idx + 1)
            base_angle = math.acos(1.0 / math.sqrt(rem))
            thetas[idx] = base_angle + float(rng.normal(scale=0.12))
            idx += 1
    phis = rng.normal(scale=0.30, size=total_g)
    z_ph = rng.normal(scale=0.25, size=n_z)
    z_ph[n_int_layers * r :] = 0.0
    hub = rng.normal(scale=0.8, size=n_h)
    return np.concatenate([thetas, phis, z_ph, hub])


def train_as_ifpp_marginal_matching(
    target: EmpiricalMarginalTarget,
    n_int_layers: int = 2,
    mid_sublayers: int = 3,
    w_sublayers: int = 3,
    optimizer: str = "spsa",
    num_steps: int = 300,
    num_shots: int = 4096,
    eval_shots: int = 16384,
    lr: float = 0.08,
    spsa_c: float = 0.10,
    spsa_dirs: int = 6,
    param_shift_batch: int = 32,
    w1: float = 1.0,
    w2: float = 2.0,
    w3: float = 8.0,
    seed: int = 42,
) -> MarginalTrainingResult:
    t0 = time.perf_counter()
    m = target.num_modes
    r = target.active_modes
    k = target.k
    states, idx_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(r, k)
    states_arr = np.asarray(states, dtype=np.int64)
    flo_layers = build_1d_snake_flo_schedule(r, k, n_int_layers, mid_sublayers, w_sublayers)
    total_g = sum(len(layer) for layer in flo_layers)
    init_idx = idx_map[tuple(range(k))]
    n_z = (n_int_layers + 1) * r
    n_h = n_int_layers * (r - 1)
    n_params = 2 * total_g + n_z + n_h

    active_mask = np.ones(n_params, dtype=bool)
    final_z_start = 2 * total_g + n_int_layers * r
    active_mask[final_z_start : final_z_start + r] = False
    active_indices = np.flatnonzero(active_mask)

    rng = np.random.default_rng(seed)
    x = _build_delocalized_init(r, k, n_int_layers, flo_layers, rng)

    init_samples = sample_as_ifpp_shots(
        x,
        m,
        r,
        k,
        target.duplicate_pairs,
        n_int_layers,
        flo_layers,
        total_g,
        init_idx,
        pair_maps,
        states_arr,
        occ,
        adj_occ,
        eval_shots,
        rng,
    )
    init_loss, _, _, _ = compute_marginal_matching_loss_from_shots(
        init_samples,
        target.target_p1,
        target.target_p2,
        target.triangles,
        target.target_p3,
        w1=w1,
        w2=w2,
        w3=w3,
    )

    m_adam = np.zeros(n_params, dtype=np.float64)
    v_adam = np.zeros(n_params, dtype=np.float64)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    best_loss = init_loss
    best_x = x.copy()
    loss_history: list[float] = [init_loss]
    total_evals = 1

    for step in range(1, int(num_steps) + 1):
        step_lr = float(lr) * (
            0.5 * (1.0 + math.cos(math.pi * (step - 1) / float(num_steps))) * 0.85 + 0.15
        )
        if optimizer == "spsa":
            ck = float(spsa_c) / (float(step) ** 0.101)
            grad_acc = np.zeros(n_params, dtype=np.float64)
            step_losses: list[float] = []
            for _ in range(int(spsa_dirs)):
                delta = np.zeros(n_params, dtype=np.float64)
                delta[active_indices] = rng.choice(
                    np.array([-1.0, 1.0]), size=len(active_indices)
                )
                sh_seed = int(rng.integers(0, 2**31 - 1))
                sh_p = sample_as_ifpp_shots(
                    x + ck * delta,
                    m,
                    r,
                    k,
                    target.duplicate_pairs,
                    n_int_layers,
                    flo_layers,
                    total_g,
                    init_idx,
                    pair_maps,
                    states_arr,
                    occ,
                    adj_occ,
                    num_shots,
                    np.random.default_rng(sh_seed),
                )
                sh_m = sample_as_ifpp_shots(
                    x - ck * delta,
                    m,
                    r,
                    k,
                    target.duplicate_pairs,
                    n_int_layers,
                    flo_layers,
                    total_g,
                    init_idx,
                    pair_maps,
                    states_arr,
                    occ,
                    adj_occ,
                    num_shots,
                    np.random.default_rng(sh_seed),
                )
                lp, _, _, _ = compute_marginal_matching_loss_from_shots(
                    sh_p,
                    target.target_p1,
                    target.target_p2,
                    target.triangles,
                    target.target_p3,
                    w1=w1,
                    w2=w2,
                    w3=w3,
                )
                lm, _, _, _ = compute_marginal_matching_loss_from_shots(
                    sh_m,
                    target.target_p1,
                    target.target_p2,
                    target.triangles,
                    target.target_p3,
                    w1=w1,
                    w2=w2,
                    w3=w3,
                )
                total_evals += 2
                grad_acc += ((lp - lm) / (2.0 * ck)) * delta
                step_losses.append(0.5 * (lp + lm))
            grad = grad_acc / float(spsa_dirs)
            cur_loss = float(np.mean(step_losses))
        elif optimizer == "param_shift":
            bsz = min(int(param_shift_batch), len(active_indices))
            chosen_params = rng.choice(active_indices, size=bsz, replace=False)
            cur_loss, grad, n_ev = parameter_shift_marginal_gradient_from_shots(
                x,
                chosen_params,
                m,
                r,
                k,
                target.duplicate_pairs,
                n_int_layers,
                flo_layers,
                total_g,
                init_idx,
                pair_maps,
                states_arr,
                occ,
                adj_occ,
                target.target_p1,
                target.target_p2,
                target.triangles,
                target.target_p3,
                w1,
                w2,
                w3,
                num_shots,
                rng,
            )
            total_evals += n_ev
            grad *= float(len(active_indices)) / float(bsz)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}")

        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1**step)
        v_hat = v_adam / (1.0 - beta2**step)
        x = x - step_lr * m_hat / (np.sqrt(v_hat) + eps_adam)
        loss_history.append(cur_loss)

        if cur_loss < best_loss:
            best_loss = cur_loss
            best_x = x.copy()

    final_samples = sample_as_ifpp_shots(
        best_x,
        m,
        r,
        k,
        target.duplicate_pairs,
        n_int_layers,
        flo_layers,
        total_g,
        init_idx,
        pair_maps,
        states_arr,
        occ,
        adj_occ,
        eval_shots,
        rng,
    )
    total_evals += 1
    final_loss, p1_f, p2_f, p3_f = compute_marginal_matching_loss_from_shots(
        final_samples,
        target.target_p1,
        target.target_p2,
        target.triangles,
        target.target_p3,
        w1=w1,
        w2=w2,
        w3=w3,
    )

    p_dup = 0.0
    if target.duplicate_pairs:
        dup_hit = np.zeros(final_samples.shape[0], dtype=bool)
        for a, b in target.duplicate_pairs:
            dup_hit |= (final_samples[:, a] == 1) & (final_samples[:, b] == 1)
        p_dup = float(np.mean(dup_hit))

    def _mean_r3(p1_v: np.ndarray, p3_v: np.ndarray) -> float:
        vals = []
        for idx_t, (i, j, l) in enumerate(target.triangles):
            den = float(p1_v[i] * p1_v[j] * p1_v[l])
            vals.append(float(p3_v[idx_t]) / den if den > 1e-15 else 0.0)
        return float(np.mean(vals)) if vals else 0.0

    best_params = _unpack_hardware_params(
        best_x,
        m,
        r,
        k,
        target.duplicate_pairs,
        n_int_layers,
        mid_sublayers,
        w_sublayers,
        flo_layers,
        total_g,
    )

    return MarginalTrainingResult(
        params=best_params,
        optimizer=optimizer,
        num_modes=m,
        active_modes=r,
        k=k,
        num_shots_per_eval=int(num_shots),
        num_steps=int(num_steps),
        num_shot_evals=int(total_evals),
        initial_loss=float(init_loss),
        final_loss=float(final_loss),
        best_loss=float(min(best_loss, final_loss)),
        loss_history=tuple(float(v) for v in loss_history),
        p1_mae=float(np.mean(np.abs(p1_f - target.target_p1))),
        p2_mae=float(np.mean(np.abs(p2_f - target.target_p2))),
        p3_mae=float(np.mean(np.abs(p3_f - target.target_p3))) if p3_f.size > 0 else 0.0,
        target_triangle_mass=float(np.sum(target.target_p3)),
        learned_triangle_mass=float(np.sum(p3_f)),
        target_mean_r3=_mean_r3(target.target_p1, target.target_p3),
        learned_mean_r3=_mean_r3(p1_f, p3_f),
        learned_p_dup=p_dup,
        train_seconds=float(time.perf_counter() - t0),
        final_eval_shots=int(eval_shots),
    )


def train_classical_2body_ising_mle(
    instance: TriadicCatalogInstance,
    enforce_duplicate_veto: bool = True,
    l2_reg: float = 1e-8,
    max_iter: int = 500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = instance.num_modes
    sub_arr = np.asarray(instance.subsets, dtype=np.int64)
    n_sub = len(instance.subsets)
    p_t = instance.target_probs
    ent_t = float(-np.sum(p_t[p_t > 0.0] * np.log(p_t[p_t > 0.0])))

    valid = np.ones(n_sub, dtype=bool)
    if enforce_duplicate_veto and instance.duplicate_pairs:
        for idx, s in enumerate(instance.subsets):
            s_set = set(s)
            if any(a in s_set and b in s_set for a, b in instance.duplicate_pairs):
                valid[idx] = False

    pairs = list(itertools.combinations(range(m), 2))
    n_pairs = len(pairs)
    n_feats = m + n_pairs
    feat = np.zeros((n_sub, n_feats), dtype=np.float64)
    for idx, s in enumerate(instance.subsets):
        for i in s:
            feat[idx, i] = 1.0
    for p_idx, (i, j) in enumerate(pairs):
        feat[:, m + p_idx] = feat[:, i] * feat[:, j]

    feat_v = feat[valid]
    pt_v = p_t[valid]
    target_moments = pt_v @ feat_v

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = feat_v @ theta
        shift = float(np.max(logits))
        w = np.exp(logits - shift)
        z_val = float(np.sum(w))
        pv = w / z_val
        log_z = shift + math.log(z_val)
        nll = log_z - float(target_moments @ theta)
        kl = nll - ent_t
        reg = 0.5 * float(l2_reg) * float(np.dot(theta, theta))
        grad = (pv @ feat_v) - target_moments + float(l2_reg) * theta
        return float(kl + reg), grad

    res = minimize(
        _loss_and_grad,
        np.zeros(n_feats, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-14, "gtol": 1e-10},
    )
    theta_opt = res.x
    logits = feat_v @ theta_opt
    logits -= float(np.max(logits))
    w = np.exp(logits)
    probs = np.zeros(n_sub, dtype=np.float64)
    probs[valid] = w / float(np.sum(w))
    mask = p_t > 0.0
    kl_final = float(np.sum(p_t[mask] * np.log(p_t[mask] / np.maximum(probs[mask], 1e-18))))
    return {
        "probs": probs,
        "theta": theta_opt,
        "num_params": int(n_feats),
        "train_kl": kl_final,
        "train_seconds": float(time.perf_counter() - t0),
    }


def _paired_wilcoxon_and_t(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    lower_is_better: bool = True,
) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = b - a if lower_is_better else a - b
    if np.allclose(diff, 0.0):
        return {
            "n": float(len(diff)),
            "mean_improvement": 0.0,
            "wilcoxon_p_two_sided": 1.0,
            "paired_t_p_two_sided": 1.0,
        }
    w_res = wilcoxon(a, b, alternative="two-sided", method="exact")
    t_res = ttest_rel(a, b)
    return {
        "n": float(len(diff)),
        "mean_improvement": float(np.mean(diff)),
        "wilcoxon_p_two_sided": float(w_res.pvalue),
        "paired_t_p_two_sided": float(t_res.pvalue),
    }


def run_enhanced_exp1c_10seed_comparison(
    num_modes: int = 8,
    k: int = 3,
    seeds: Sequence[int] = tuple(range(10)),
    as_ifpp_restarts: int = 4,
    ndpp_restarts: int = 6,
    max_iter: int = 350,
    include_marginal_spsa: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    methods = [
        "symmetric_kdpp",
        "gartrell_psd_ndpp",
        "classical_2body_ising_mle",
        "as_ifpp_exact",
    ]
    if include_marginal_spsa:
        methods.append("as_ifpp_marginal_spsa")

    metrics_by_method: dict[str, dict[str, list[float]]] = {
        meth: {"kl": [], "tvd": [], "p_dup": [], "mean_r3": [], "cov@8": []}
        for meth in methods
    }

    for seed in seeds:
        inst = make_triadic_catalog_instance(num_modes=num_modes, k=k, seed=int(seed))
        kdpp = train_symmetric_kdpp(inst, num_restarts=as_ifpp_restarts, max_iter=max_iter, seed=int(seed) + 20)
        ndpp = train_gartrell_psd_ndpp(inst, num_restarts=ndpp_restarts, max_iter=max_iter, seed=int(seed) + 30)
        ising = train_classical_2body_ising_mle(inst, enforce_duplicate_veto=True, max_iter=max_iter)
        ifpp = train_as_ifpp(
            inst,
            n_int_layers=1 if num_modes <= 8 else 2,
            mid_sublayers=2,
            w_sublayers=3 if num_modes <= 8 else 2,
            num_restarts=as_ifpp_restarts,
            max_iter=max_iter,
            seed=int(seed) + 40,
        )

        entries: list[tuple[str, np.ndarray]] = [
            ("symmetric_kdpp", kdpp["probs"]),
            ("gartrell_psd_ndpp", ndpp["probs"]),
            ("classical_2body_ising_mle", ising["probs"]),
            ("as_ifpp_exact", ifpp["probs"]),
        ]

        if include_marginal_spsa:
            sub_arr = np.asarray(inst.subsets, dtype=np.int64)
            occ_full = np.zeros((len(inst.subsets), num_modes), dtype=np.float64)
            for idx, s in enumerate(inst.subsets):
                for x_i in s:
                    occ_full[idx, x_i] = 1.0
            p1_t = inst.target_probs @ occ_full
            p2_t = (occ_full.T * inst.target_probs[None, :]) @ occ_full
            np.fill_diagonal(p2_t, 0.0)
            p3_t = np.array(
                [
                    float(
                        inst.target_probs
                        @ (occ_full[:, t[0]] * occ_full[:, t[1]] * occ_full[:, t[2]])
                    )
                    for t in inst.triangles
                ],
                dtype=np.float64,
            )
            emp_target = EmpiricalMarginalTarget(
                num_modes=num_modes,
                active_modes=inst.active_modes,
                k=k,
                duplicate_pairs=inst.duplicate_pairs,
                triangles=inst.triangles,
                target_p1=p1_t,
                target_p2=p2_t,
                target_p3=p3_t,
                num_baskets=10000,
                seed=int(seed),
            )
            res_marg = train_as_ifpp_marginal_matching(
                emp_target,
                n_int_layers=1 if num_modes <= 8 else 2,
                mid_sublayers=2,
                w_sublayers=3 if num_modes <= 8 else 2,
                optimizer="spsa",
                num_steps=180,
                num_shots=4096,
                eval_shots=8192,
                seed=int(seed) + 50,
            )
            from qbridge_v2.ifpp import evaluate_hardware_native_as_ifpp_exact

            _, p_marg_full = evaluate_hardware_native_as_ifpp_exact(res_marg.params)
            entries.append(("as_ifpp_marginal_spsa", p_marg_full))

        for meth, probs in entries:
            ev = evaluate_distribution_metrics(probs, inst)
            for mk in ("kl", "tvd", "p_dup", "mean_r3", "cov@8"):
                metrics_by_method[meth][mk].append(float(ev[mk]))

    summary: dict[str, Any] = {}
    for meth in methods:
        summary[meth] = {
            mk: {
                "mean": float(np.mean(metrics_by_method[meth][mk])),
                "std": float(np.std(metrics_by_method[meth][mk])),
            }
            for mk in ("kl", "tvd", "p_dup", "mean_r3", "cov@8")
        }

    tests = {
        "as_ifpp_exact_vs_psd_ndpp": {
            "kl": _paired_wilcoxon_and_t(
                metrics_by_method["as_ifpp_exact"]["kl"],
                metrics_by_method["gartrell_psd_ndpp"]["kl"],
                lower_is_better=True,
            ),
            "tvd": _paired_wilcoxon_and_t(
                metrics_by_method["as_ifpp_exact"]["tvd"],
                metrics_by_method["gartrell_psd_ndpp"]["tvd"],
                lower_is_better=True,
            ),
        },
        "as_ifpp_exact_vs_2body_ising_mle": {
            "kl": _paired_wilcoxon_and_t(
                metrics_by_method["as_ifpp_exact"]["kl"],
                metrics_by_method["classical_2body_ising_mle"]["kl"],
                lower_is_better=True,
            ),
            "tvd": _paired_wilcoxon_and_t(
                metrics_by_method["as_ifpp_exact"]["tvd"],
                metrics_by_method["classical_2body_ising_mle"]["tvd"],
                lower_is_better=True,
            ),
        },
    }

    return {
        "num_modes": int(num_modes),
        "k": int(k),
        "n_seeds": len(seeds),
        "summary": summary,
        "paired_tests": tests,
        "per_seed": metrics_by_method,
        "runtime_seconds": float(time.perf_counter() - t0),
    }
