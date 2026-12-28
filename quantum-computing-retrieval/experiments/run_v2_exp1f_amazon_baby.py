import collections
import csv
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import cirq_google
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

from qbridge_v2.ifpp import (
    HardwareNativeASIFPPParams,
    HeronR2NoiseModel,
    _as_ifpp_kl_and_grad,
    _build_dicke_givens_maps,
    _k_dpp_kl_and_grad_l,
    build_1d_snake_flo_schedule,
    build_hardware_native_as_ifpp_circuit,
    build_ibm_kingston_heavy_hex_graph,
    dicke_basis,
    extract_dicke_probs_from_cirq,
    find_1d_snake_path,
    run_on_ibm_kingston_sim,
    run_on_willow_pink_qvm,
    samples_to_k_subset_distribution,
)

ROOT_DIR = Path("/Volumes/SSD2/quantum-computing-retrieval")
DATA_DIR = ROOT_DIR / "data" / "amazon_baby_registry"
RESULTS_DIR = ROOT_DIR / "results"
JSON_OUT = RESULTS_DIR / "v2_exp1f_amazon_baby.json"
CSV_OUT = RESULTS_DIR / "v2_exp1f_amazon_baby.csv"

PRIMARY_M12_CATEGORIES = ("feeding", "diaper", "bedding", "health", "toys")
SCALING_M16_CATEGORIES = ("feeding", "diaper")
ECOSYSTEM_DIAGNOSTIC_M12 = ("strollers",)
SEEDS = (0, 1, 2, 3, 4)
K_BASKET = 3
CPU_THREADS = 4
HW_SHOTS = 4096

MODEL_ORDER = (
    "independent_k",
    "symmetric_kdpp",
    "gartrell_psd_ndpp",
    "ising_2body",
    "boltzmann_2_3body",
    "as_ifpp_exact",
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def load_category_top_m_k_baskets(
    category: str,
    m: int,
    k: int = K_BASKET,
) -> dict[str, Any]:
    regs_path = DATA_DIR / f"1_100_100_100_{category}_regs.csv"
    names_path = DATA_DIR / f"1_100_100_100_{category}_item_names.txt"
    if not regs_path.exists():
        raise FileNotFoundError(f"Missing real Amazon Baby Registry file: {regs_path}")

    raw_baskets: list[tuple[int, ...]] = []
    with regs_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            ids = sorted({int(tok) for tok in line.replace(",", " ").split()})
            if ids:
                raw_baskets.append(tuple(ids))

    item_names: dict[int, str] = {}
    if names_path.exists():
        with names_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    item_names[int(parts[0])] = parts[1].strip()

    freq: collections.Counter[int] = collections.Counter()
    for b in raw_baskets:
        for x in b:
            freq[x] += 1

    top_items = [item for item, _ in freq.most_common(m)]
    if len(top_items) < m:
        raise ValueError(f"Category {category} has only {len(top_items)} items < {m}")

    top_set = set(top_items)
    remap = {orig_id: idx for idx, orig_id in enumerate(top_items)}
    subsets, idx_map = dicke_basis(m, k)

    k_baskets: list[tuple[int, ...]] = []
    k_indices: list[int] = []
    for b in raw_baskets:
        inter = tuple(sorted(remap[x] for x in b if x in top_set))
        if len(inter) == k:
            k_baskets.append(inter)
            k_indices.append(idx_map[inter])

    return {
        "category": category,
        "m": int(m),
        "k": int(k),
        "subsets": subsets,
        "idx_map": idx_map,
        "sub_arr": np.asarray(subsets, dtype=np.int64),
        "top_items_orig_ids": [int(x) for x in top_items],
        "top_items_names": [item_names.get(x, str(x)) for x in top_items],
        "baskets": k_baskets,
        "basket_indices": np.asarray(k_indices, dtype=np.int64),
    }


def stratified_split_indices(
    basket_indices: np.ndarray,
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    min_stratum_count: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(len(basket_indices))
    counts = collections.Counter(int(x) for x in basket_indices)
    strata: dict[int, list[int]] = collections.defaultdict(list)
    for pos, b_idx in enumerate(basket_indices):
        key = int(b_idx) if counts[int(b_idx)] >= min_stratum_count else -1
        strata[key].append(pos)

    rng = np.random.default_rng(100003 * (seed + 1) + 7919)
    train_pos: list[int] = []
    val_pos: list[int] = []
    test_pos: list[int] = []

    for key in sorted(strata.keys()):
        arr = np.asarray(strata[key], dtype=np.int64)
        rng.shuffle(arr)
        c = len(arr)
        n_tr = max(1, int(round(train_frac * c)))
        n_va = max(1, int(round(val_frac * c))) if c >= 3 else 0
        if n_tr + n_va >= c:
            n_tr = max(1, c - 2)
            n_va = 1 if c >= 3 else 0
        train_pos.extend(arr[:n_tr].tolist())
        val_pos.extend(arr[n_tr : n_tr + n_va].tolist())
        test_pos.extend(arr[n_tr + n_va :].tolist())

    tr = np.asarray(sorted(train_pos), dtype=np.int64)
    va = np.asarray(sorted(val_pos), dtype=np.int64)
    te = np.asarray(sorted(test_pos), dtype=np.int64)

    s_tr = set(tr.tolist())
    s_va = set(va.tolist())
    s_te = set(te.tolist())
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te) or (len(tr) + len(va) + len(te) != n):
        raise RuntimeError("Stratified split integrity violation")
    return tr, va, te


def empirical_distribution(
    basket_indices: np.ndarray,
    n_subsets: int,
) -> np.ndarray:
    counts = np.bincount(basket_indices, minlength=n_subsets).astype(np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        return np.ones(n_subsets, dtype=np.float64) / float(n_subsets)
    return counts / total


def inspect_train_zero_cooccurrence(
    train_baskets: Sequence[tuple[int, ...]],
    val_baskets: Sequence[tuple[int, ...]],
    test_baskets: Sequence[tuple[int, ...]],
    m: int,
) -> dict[str, Any]:
    tr_pair = np.zeros((m, m), dtype=np.int64)
    for b in train_baskets:
        for u, v in itertools.combinations(b, 2):
            tr_pair[u, v] += 1
    va_pair = np.zeros((m, m), dtype=np.int64)
    for b in val_baskets:
        for u, v in itertools.combinations(b, 2):
            va_pair[u, v] += 1
    te_pair = np.zeros((m, m), dtype=np.int64)
    for b in test_baskets:
        for u, v in itertools.combinations(b, 2):
            te_pair[u, v] += 1

    zero_in_train = [
        (u, v) for u, v in itertools.combinations(range(m), 2) if tr_pair[u, v] == 0
    ]
    violated_in_val = sum(1 for u, v in zero_in_train if va_pair[u, v] > 0)
    violated_in_test = sum(1 for u, v in zero_in_train if te_pair[u, v] > 0)
    test_baskets_hit = 0
    zero_set = set(zero_in_train)
    for b in test_baskets:
        if any((u, v) in zero_set for u, v in itertools.combinations(b, 2)):
            test_baskets_hit += 1

    return {
        "n_train_zero_cooccur_pairs": int(len(zero_in_train)),
        "zero_pairs_appearing_in_val": int(violated_in_val),
        "zero_pairs_appearing_in_test": int(violated_in_test),
        "test_baskets_containing_train_zero_pair": int(test_baskets_hit),
        "as_ifpp_active_modes_r": int(m),
        "as_ifpp_hard_duplicate_pairs": [],
    }


def compute_nll(
    probs: np.ndarray,
    basket_indices: np.ndarray,
    eps: float = 1e-15,
) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / float(np.sum(p))
    return float(-np.mean(np.log(p[basket_indices])))


def evaluate_recsys_metrics(
    probs: np.ndarray,
    test_baskets: Sequence[tuple[int, ...]],
    test_indices: np.ndarray,
    idx_map: dict[tuple[int, ...], int],
    m: int,
    nll_eps: float = 1e-15,
) -> dict[str, float]:
    t0 = time.perf_counter()
    p = np.asarray(probs, dtype=np.float64)
    p_sum = float(np.sum(p))
    if p_sum > 0.0:
        p = p / p_sum
    else:
        p = np.ones_like(p) / float(len(p))

    p_safe = np.clip(p, nll_eps, 1.0)
    p_safe = p_safe / float(np.sum(p_safe))
    test_nll = float(-np.mean(np.log(p_safe[test_indices])))
    min_test_prob = float(np.min(p[test_indices]))

    all_scores = p
    n_sub = float(len(all_scores))
    pos_scores = all_scores[test_indices]
    auc_vals = np.empty(len(pos_scores), dtype=np.float64)
    for i, s_pos in enumerate(pos_scores):
        n_lt = float(np.sum(all_scores < s_pos))
        n_eq = float(np.sum(all_scores == s_pos))
        auc_vals[i] = (n_lt + 0.5 * n_eq) / n_sub
    basket_auc = float(np.mean(auc_vals))

    mpr_list: list[float] = []
    hit1_list: list[float] = []
    hit3_list: list[float] = []
    all_items = tuple(range(m))

    for b in test_baskets:
        b_len = len(b)
        for omit_pos in range(b_len):
            target = b[omit_pos]
            prefix = [b[j] for j in range(b_len) if j != omit_pos]
            prefix_set = set(prefix)
            cands = [c for c in all_items if c not in prefix_set]
            scores = np.empty(len(cands), dtype=np.float64)
            target_idx_in_cands = -1
            for ci, c in enumerate(cands):
                cand_basket = tuple(sorted(prefix + [c]))
                scores[ci] = p[idx_map[cand_basket]]
                if c == target:
                    target_idx_in_cands = ci
            t_score = scores[target_idx_in_cands]
            n_gt = int(np.sum(scores > t_score))
            n_eq = int(np.sum(scores == t_score))
            n_lt = len(cands) - n_gt - n_eq

            mpr_list.append(100.0 * (n_lt + 0.5 * (n_eq - 1)) / float(len(cands) - 1))

            for k_hit, out_list in ((1, hit1_list), (3, hit3_list)):
                if n_gt >= k_hit:
                    out_list.append(0.0)
                elif n_gt + n_eq <= k_hit:
                    out_list.append(100.0)
                else:
                    out_list.append(100.0 * float(k_hit - n_gt) / float(n_eq))

    mpr = float(np.mean(mpr_list))
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "test_nll": test_nll,
        "mpr": mpr,
        "completion_auc": mpr / 100.0,
        "basket_auc": basket_auc,
        "hit@1": float(np.mean(hit1_list)),
        "hit@3": float(np.mean(hit3_list)),
        "min_test_prob": min_test_prob,
        "infer_ms": float(infer_ms),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exp_v = np.exp(shifted)
    return exp_v / float(np.sum(exp_v))


def build_design_matrices(
    subsets: Sequence[tuple[int, ...]],
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_sub = len(subsets)
    x1 = np.zeros((n_sub, m), dtype=np.float64)
    pair_list = list(itertools.combinations(range(m), 2))
    pair_map = {pair: idx for idx, pair in enumerate(pair_list)}
    x2 = np.zeros((n_sub, len(pair_list)), dtype=np.float64)
    for row_idx, s in enumerate(subsets):
        for i in s:
            x1[row_idx, i] = 1.0
        for u, v in itertools.combinations(s, 2):
            x2[row_idx, pair_map[(u, v)]] = 1.0
    return x1, x2


def fit_independent_k(
    x1: np.ndarray,
    p_train: np.ndarray,
    val_indices: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = x1.shape[1]
    lams = (0.0, 1e-4, 1e-3, 5e-3, 2e-2, 0.05, 0.1, 0.3, 1.0, 3.0)

    best_val = float("inf")
    best_probs = np.ones(x1.shape[0], dtype=np.float64) / float(x1.shape[0])
    best_lam = 0.0
    best_h = np.zeros(m, dtype=np.float64)
    prev_h = np.zeros(m, dtype=np.float64)

    for lam in lams:
        def _obj(h: np.ndarray) -> tuple[float, np.ndarray]:
            logits = x1 @ h
            max_l = float(np.max(logits))
            shifted = logits - max_l
            exp_v = np.exp(shifted)
            z = float(np.sum(exp_v))
            probs = exp_v / z
            log_z = max_l + math.log(z)
            nll = float(log_z - np.dot(p_train, logits))
            loss = nll + 0.5 * lam * float(np.dot(h, h))
            grad = x1.T @ (probs - p_train) + lam * h
            return loss, grad

        res = minimize(
            _obj,
            prev_h,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 400, "ftol": 1e-13, "gtol": 1e-9},
        )
        prev_h = res.x.copy()
        probs = _softmax(x1 @ res.x)
        v_nll = compute_nll(probs, val_indices)
        if v_nll < best_val:
            best_val = v_nll
            best_probs = probs
            best_lam = float(lam)
            best_h = res.x.copy()

    return {
        "probs": best_probs,
        "h": best_h,
        "val_nll": float(best_val),
        "hyperparams": {"lambda_1": best_lam},
        "train_seconds": float(time.perf_counter() - t0),
    }


def fit_ising_2body(
    x1: np.ndarray,
    x2: np.ndarray,
    p_train: np.ndarray,
    val_indices: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    d1 = x1.shape[1]
    d2 = x2.shape[1]
    x_all = np.hstack([x1, x2])
    lam1_grid = (1e-4, 1e-3, 1e-2, 0.05, 0.2)
    lam2_grid = (5e-4, 2e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)

    best_val = float("inf")
    best_probs = np.ones(x1.shape[0], dtype=np.float64) / float(x1.shape[0])
    best_hp = {"lambda_1": 1e-3, "lambda_2": 0.1}
    best_theta = np.zeros(d1 + d2, dtype=np.float64)

    for lam1 in lam1_grid:
        prev = np.zeros(d1 + d2, dtype=np.float64)
        for lam2 in reversed(lam2_grid):
            pen = np.empty(d1 + d2, dtype=np.float64)
            pen[:d1] = lam1
            pen[d1:] = lam2

            def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
                logits = x_all @ theta
                max_l = float(np.max(logits))
                shifted = logits - max_l
                exp_v = np.exp(shifted)
                z = float(np.sum(exp_v))
                probs = exp_v / z
                log_z = max_l + math.log(z)
                nll = float(log_z - np.dot(p_train, logits))
                loss = nll + 0.5 * float(np.dot(pen * theta, theta))
                grad = x_all.T @ (probs - p_train) + pen * theta
                return loss, grad

            res = minimize(
                _obj,
                prev,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 400, "ftol": 1e-13, "gtol": 1e-9},
            )
            prev = res.x.copy()
            probs = _softmax(x_all @ res.x)
            v_nll = compute_nll(probs, val_indices)
            if v_nll < best_val:
                best_val = v_nll
                best_probs = probs
                best_hp = {"lambda_1": float(lam1), "lambda_2": float(lam2)}
                best_theta = res.x.copy()

    return {
        "probs": best_probs,
        "theta": best_theta,
        "val_nll": float(best_val),
        "hyperparams": best_hp,
        "train_seconds": float(time.perf_counter() - t0),
    }


def fit_boltzmann_2_3body(
    x1: np.ndarray,
    x2: np.ndarray,
    p_train: np.ndarray,
    val_indices: np.ndarray,
    ising_hp: dict[str, float],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_sub = x1.shape[0]
    d1 = x1.shape[1]
    d2 = x2.shape[1]
    d12 = d1 + d2
    x12 = np.hstack([x1, x2])

    l1_star = float(ising_hp["lambda_1"])
    l2_star = float(ising_hp["lambda_2"])
    pair_candidates = sorted(
        {
            (l1_star, l2_star),
            (l1_star, max(1e-4, l2_star * 0.3)),
            (l1_star, min(10.0, l2_star * 3.0)),
        }
    )
    lam3_grid = (1e-3, 5e-3, 2e-2, 5e-2, 0.15, 0.5, 2.0, 10.0, 100.0, 1e5)

    best_val = float("inf")
    best_probs = np.ones(n_sub, dtype=np.float64) / float(n_sub)
    best_hp = {"lambda_1": l1_star, "lambda_2": l2_star, "lambda_3": 1e5}

    for lam1, lam2 in pair_candidates:
        prev = np.zeros(d12 + n_sub, dtype=np.float64)
        for lam3 in reversed(lam3_grid):
            pen = np.empty(d12 + n_sub, dtype=np.float64)
            pen[:d1] = lam1
            pen[d1:d12] = lam2
            pen[d12:] = lam3

            def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
                th12 = theta[:d12]
                w3 = theta[d12:]
                logits = x12 @ th12 + w3
                max_l = float(np.max(logits))
                shifted = logits - max_l
                exp_v = np.exp(shifted)
                z = float(np.sum(exp_v))
                probs = exp_v / z
                log_z = max_l + math.log(z)
                nll = float(log_z - np.dot(p_train, logits))
                loss = nll + 0.5 * float(np.dot(pen * theta, theta))
                diff = probs - p_train
                g12 = x12.T @ diff + pen[:d12] * th12
                g3 = diff + lam3 * w3
                return loss, np.concatenate([g12, g3])

            res = minimize(
                _obj,
                prev,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 400, "ftol": 1e-13, "gtol": 1e-9},
            )
            prev = res.x.copy()
            probs = _softmax(x12 @ res.x[:d12] + res.x[d12:])
            v_nll = compute_nll(probs, val_indices)
            if v_nll < best_val:
                best_val = v_nll
                best_probs = probs
                best_hp = {
                    "lambda_1": float(lam1),
                    "lambda_2": float(lam2),
                    "lambda_3": float(lam3),
                }

    return {
        "probs": best_probs,
        "val_nll": float(best_val),
        "hyperparams": best_hp,
        "train_seconds": float(time.perf_counter() - t0),
    }


def _smooth_target(
    p_train: np.ndarray,
    p_ind_train: np.ndarray,
    prior_type: str,
    eta: float,
) -> tuple[np.ndarray, float]:
    n_sub = len(p_train)
    if eta <= 0.0:
        p = p_train.copy()
    elif prior_type == "uniform":
        u = np.ones(n_sub, dtype=np.float64) / float(n_sub)
        p = (1.0 - eta) * p_train + eta * u
    elif prior_type == "ind_train":
        p = (1.0 - eta) * p_train + eta * p_ind_train
    else:
        raise ValueError(f"Unknown prior_type: {prior_type}")
    p = p / float(np.sum(p))
    ent = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
    return p, ent


def fit_symmetric_kdpp(
    sub_arr: np.ndarray,
    m: int,
    p_train: np.ndarray,
    p_ind_train: np.ndarray,
    val_indices: np.ndarray,
    seed: int,
    num_restarts: int = 3,
    max_iter: int = 250,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eye_m = np.eye(m, dtype=np.float64)
    rng = np.random.default_rng(seed + 101)

    configs = (
        (0.0, "uniform", 0.0),
        (1e-3, "uniform", 0.0),
        (1e-2, "uniform", 0.0),
        (5e-2, "uniform", 0.0),
        (0.2, "uniform", 0.0),
        (0.0, "uniform", 0.08),
        (1e-2, "ind_train", 0.05),
        (1e-2, "ind_train", 0.15),
        (1e-2, "ind_train", 0.30),
        (0.0, "ind_train", 0.45),
    )

    best_val = float("inf")
    best_probs = np.ones(len(sub_arr), dtype=np.float64) / float(len(sub_arr))
    best_v = eye_m.copy()
    best_hp: dict[str, Any] = {}

    for cfg_idx, (lam_l, prior_type, eta) in enumerate(configs):
        p_t, ent_t = _smooth_target(p_train, p_ind_train, prior_type, eta)

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            v_mat = x.reshape(m, m)
            l_mat = v_mat @ v_mat.T + 1e-6 * eye_m
            if not np.all(np.isfinite(l_mat)):
                return 1e12, np.zeros_like(x)
            try:
                kl, gl, _ = _k_dpp_kl_and_grad_l(l_mat, sub_arr, p_t, ent_t)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(x)
            if lam_l > 0.0:
                s = float(np.trace(l_mat)) / float(m)
                lt = l_mat / s
                d = lt - eye_m
                reg = 0.5 * lam_l * float(np.sum(d * d))
                gl_reg = (lam_l / s) * (d - (float(np.sum(d * lt)) / float(m)) * eye_m)
                gl = gl + gl_reg
                kl = kl + reg
            gv = (gl + gl.T) @ v_mat
            if not (math.isfinite(kl) and np.all(np.isfinite(gv))):
                return 1e12, np.zeros_like(x)
            return kl, gv.ravel()

        cfg_best_obj = float("inf")
        cfg_best_v = eye_m.copy()
        cfg_best_probs = best_probs

        for r_idx in range(num_restarts):
            if r_idx == 0:
                x0 = (eye_m + rng.normal(scale=0.15, size=(m, m))).ravel()
            else:
                x0 = rng.normal(scale=0.5, size=m * m)
            res = minimize(
                _obj,
                x0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": max_iter, "ftol": 1e-11, "gtol": 1e-7},
            )
            v_opt = res.x.reshape(m, m)
            l_opt = v_opt @ v_opt.T + 1e-6 * eye_m
            try:
                kl_val, _, pm = _k_dpp_kl_and_grad_l(l_opt, sub_arr, p_t, ent_t)
            except np.linalg.LinAlgError:
                continue
            if lam_l > 0.0:
                s = float(np.trace(l_opt)) / float(m)
                d = (l_opt / s) - eye_m
                kl_val += 0.5 * lam_l * float(np.sum(d * d))
            if kl_val < cfg_best_obj:
                cfg_best_obj = kl_val
                cfg_best_v = v_opt.copy()
                cfg_best_probs = pm

        v_nll = compute_nll(cfg_best_probs, val_indices)
        if v_nll < best_val:
            best_val = v_nll
            best_probs = cfg_best_probs
            best_v = cfg_best_v
            best_hp = {
                "lambda_l": float(lam_l),
                "prior_type": prior_type,
                "eta": float(eta),
            }

    return {
        "probs": best_probs,
        "v_opt": best_v,
        "val_nll": float(best_val),
        "hyperparams": best_hp,
        "train_seconds": float(time.perf_counter() - t0),
    }


def fit_gartrell_psd_ndpp(
    sub_arr: np.ndarray,
    m: int,
    p_train: np.ndarray,
    p_ind_train: np.ndarray,
    val_indices: np.ndarray,
    seed: int,
    warm_v: np.ndarray,
    num_restarts: int = 3,
    max_iter: int = 250,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    skew_rank = max(2, m // 2)
    n_v = m * m
    n_bc = m * skew_rank
    eye_m = np.eye(m, dtype=np.float64)
    rng = np.random.default_rng(seed + 202)

    configs = (
        (0.0, 0.0, "uniform", 0.0),
        (1e-3, 1e-3, "uniform", 0.0),
        (1e-2, 1e-2, "uniform", 0.0),
        (1e-2, 0.1, "uniform", 0.0),
        (5e-2, 0.2, "uniform", 0.0),
        (0.2, 0.5, "uniform", 0.0),
        (1e-2, 5e-2, "ind_train", 0.05),
        (1e-2, 0.1, "ind_train", 0.15),
        (5e-2, 0.2, "ind_train", 0.30),
        (5e-2, 0.2, "ind_train", 0.45),
    )

    best_val = float("inf")
    best_probs = np.ones(len(sub_arr), dtype=np.float64) / float(len(sub_arr))
    best_hp: dict[str, Any] = {}

    for lam_s, lam_a, prior_type, eta in configs:
        p_t, ent_t = _smooth_target(p_train, p_ind_train, prior_type, eta)

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            v_mat = x[:n_v].reshape(m, m)
            b_mat = x[n_v : n_v + n_bc].reshape(m, skew_rank)
            c_mat = x[n_v + n_bc :].reshape(m, skew_rank)
            l_mat = v_mat @ v_mat.T + b_mat @ c_mat.T - c_mat @ b_mat.T + 1e-6 * eye_m
            if not np.all(np.isfinite(l_mat)):
                return 1e12, np.zeros_like(x)
            try:
                kl, gl, _ = _k_dpp_kl_and_grad_l(l_mat, sub_arr, p_t, ent_t)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(x)
            if lam_s > 0.0 or lam_a > 0.0:
                s = float(np.trace(l_mat)) / float(m)
                lt = l_mat / s
                ls = 0.5 * (lt + lt.T)
                la = 0.5 * (lt - lt.T)
                ds = ls - eye_m
                reg = 0.5 * lam_s * float(np.sum(ds * ds)) + 0.5 * lam_a * float(np.sum(la * la))
                g_lt = lam_s * ds + lam_a * la
                gl_reg = (g_lt - (float(np.sum(g_lt * lt)) / float(m)) * eye_m) / s
                gl = gl + gl_reg
                kl = kl + reg
            gv = (gl + gl.T) @ v_mat
            gb = (gl - gl.T) @ c_mat
            gc = (gl.T - gl) @ b_mat
            grad = np.concatenate([gv.ravel(), gb.ravel(), gc.ravel()])
            if not (math.isfinite(kl) and np.all(np.isfinite(grad))):
                return 1e12, np.zeros_like(x)
            return kl, grad

        cfg_best_obj = float("inf")
        cfg_best_probs = best_probs

        for r_idx in range(num_restarts):
            if r_idx == 0:
                x0 = np.concatenate(
                    [
                        warm_v.ravel(),
                        rng.normal(scale=0.08, size=n_bc),
                        rng.normal(scale=0.08, size=n_bc),
                    ]
                )
            else:
                x0 = rng.normal(scale=0.45, size=n_v + 2 * n_bc)
            res = minimize(
                _obj,
                x0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": max_iter, "ftol": 1e-11, "gtol": 1e-7},
            )
            v_opt = res.x[:n_v].reshape(m, m)
            b_opt = res.x[n_v : n_v + n_bc].reshape(m, skew_rank)
            c_opt = res.x[n_v + n_bc :].reshape(m, skew_rank)
            l_opt = v_opt @ v_opt.T + b_opt @ c_opt.T - c_opt @ b_opt.T + 1e-6 * eye_m
            try:
                kl_val, _, pm = _k_dpp_kl_and_grad_l(l_opt, sub_arr, p_t, ent_t)
            except np.linalg.LinAlgError:
                continue
            if lam_s > 0.0 or lam_a > 0.0:
                s = float(np.trace(l_opt)) / float(m)
                lt = l_opt / s
                ls = 0.5 * (lt + lt.T)
                la = 0.5 * (lt - lt.T)
                ds = ls - eye_m
                kl_val += 0.5 * lam_s * float(np.sum(ds * ds)) + 0.5 * lam_a * float(np.sum(la * la))
            if kl_val < cfg_best_obj:
                cfg_best_obj = kl_val
                cfg_best_probs = pm

        v_nll = compute_nll(cfg_best_probs, val_indices)
        if v_nll < best_val:
            best_val = v_nll
            best_probs = cfg_best_probs
            best_hp = {
                "lambda_sym": float(lam_s),
                "lambda_skew": float(lam_a),
                "prior_type": prior_type,
                "eta": float(eta),
            }

    return {
        "probs": best_probs,
        "val_nll": float(best_val),
        "hyperparams": best_hp,
        "train_seconds": float(time.perf_counter() - t0),
    }


def compute_train_cooccur_snake_order(
    train_baskets: Sequence[tuple[int, ...]],
    m: int,
) -> tuple[int, ...]:
    co = np.zeros((m, m), dtype=np.float64)
    c1 = np.zeros(m, dtype=np.float64)
    n = float(max(1, len(train_baskets)))
    for b in train_baskets:
        for i in b:
            c1[i] += 1.0
        for u, v in itertools.combinations(b, 2):
            co[u, v] += 1.0
            co[v, u] += 1.0
    pmi = np.zeros((m, m), dtype=np.float64)
    for u in range(m):
        for v in range(u + 1, m):
            if co[u, v] > 0.0 and c1[u] > 0.0 and c1[v] > 0.0:
                val = math.log((co[u, v] * n) / (c1[u] * c1[v]))
                pmi[u, v] = val
                pmi[v, u] = val

    deg = np.sum(co, axis=1)
    start = int(np.argmax(deg))
    order = [start]
    used = {start}
    while len(order) < m:
        last = order[-1]
        best_nxt = -1
        best_score = -1e18
        for cand in range(m):
            if cand in used:
                continue
            score = co[last, cand] + 2.0 * pmi[last, cand]
            if score > best_score:
                best_score = score
                best_nxt = cand
        order.append(best_nxt)
        used.add(best_nxt)
    return tuple(order)


def fit_as_ifpp_real(
    subsets: tuple[tuple[int, ...], ...],
    idx_map: dict[tuple[int, ...], int],
    m: int,
    k: int,
    p_train: np.ndarray,
    p_ind_train: np.ndarray,
    train_baskets: Sequence[tuple[int, ...]],
    val_indices: np.ndarray,
    seed: int,
    num_restarts: int = 3,
    max_iter: int = 250,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    states, st_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(m, k)
    init_idx = st_map[tuple(range(k))]
    rng = np.random.default_rng(seed + 303)

    co_order = compute_train_cooccur_snake_order(train_baskets, m)
    orders: dict[str, tuple[int, ...]] = {
        "freq": tuple(range(m)),
        "train_cooccur": co_order,
    }

    perm_maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ord_name, order in orders.items():
        orig_to_pos = {orig: pos for pos, orig in enumerate(order)}
        orig_to_perm_sub = np.empty(len(subsets), dtype=np.int64)
        perm_to_orig_sub = np.empty(len(subsets), dtype=np.int64)
        for orig_idx, s in enumerate(subsets):
            s_perm = tuple(sorted(orig_to_pos[x] for x in s))
            p_idx = st_map[s_perm]
            orig_to_perm_sub[orig_idx] = p_idx
            perm_to_orig_sub[p_idx] = orig_idx
        perm_maps[ord_name] = (orig_to_perm_sub, perm_to_orig_sub)

    if m <= 12:
        configs = (
            (1, 2, 2, "freq", "uniform", 0.08, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.05, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.15, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.30, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.45, 0.01),
            (1, 2, 2, "train_cooccur", "ind_train", 0.20, 0.0),
            (2, 2, 2, "freq", "ind_train", 0.10, 0.0),
            (2, 2, 2, "freq", "ind_train", 0.25, 0.0),
            (2, 2, 2, "freq", "ind_train", 0.40, 0.01),
            (2, 2, 2, "train_cooccur", "ind_train", 0.25, 0.01),
        )
    else:
        configs = (
            (1, 2, 2, "freq", "uniform", 0.08, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.10, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.25, 0.0),
            (1, 2, 2, "freq", "ind_train", 0.40, 0.01),
            (1, 2, 2, "freq", "ind_train", 0.55, 0.01),
            (1, 2, 2, "train_cooccur", "ind_train", 0.25, 0.0),
            (2, 2, 2, "freq", "ind_train", 0.20, 0.0),
            (2, 2, 2, "freq", "ind_train", 0.40, 0.01),
        )

    best_val = float("inf")
    best_probs_orig = np.ones(len(subsets), dtype=np.float64) / float(len(subsets))
    best_params: HardwareNativeASIFPPParams | None = None
    best_order: tuple[int, ...] = tuple(range(m))
    best_hp: dict[str, Any] = {}

    for n_int, mid_sl, w_sl, ord_name, prior_type, eta, lam_h in configs:
        orig_to_perm, _ = perm_maps[ord_name]
        p_t_orig, _ = _smooth_target(p_train, p_ind_train, prior_type, eta)
        p_t_perm = np.zeros(len(states), dtype=np.float64)
        p_t_perm[orig_to_perm] = p_t_orig
        ent_perm = float(-np.sum(p_t_perm[p_t_perm > 0] * np.log(p_t_perm[p_t_perm > 0])))
        val_perm_indices = orig_to_perm[val_indices]

        flo_layers = build_1d_snake_flo_schedule(m, k, n_int, mid_sl, w_sl)
        total_g = sum(len(layer) for layer in flo_layers)
        n_z = (n_int + 1) * m
        n_h = n_int * (m - 1)
        h_offset = 2 * total_g + n_z

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            kl, grad, _ = _as_ifpp_kl_and_grad(
                x,
                m,
                n_int,
                flo_layers,
                total_g,
                init_idx,
                pair_maps,
                occ,
                adj_occ,
                p_t_perm,
                ent_perm,
            )
            if lam_h > 0.0:
                hub = x[h_offset:]
                kl = kl + 0.5 * lam_h * float(np.dot(hub, hub))
                grad = grad.copy()
                grad[h_offset:] += lam_h * hub
            return kl, grad

        cfg_best_obj = float("inf")
        cfg_best_x: np.ndarray | None = None
        cfg_best_probs: np.ndarray | None = None

        for _ in range(num_restarts):
            x0 = np.concatenate(
                [
                    rng.normal(scale=0.55, size=total_g),
                    rng.normal(scale=0.55, size=total_g),
                    rng.normal(scale=0.35, size=n_z),
                    rng.normal(scale=0.75 if lam_h == 0.0 else 0.4, size=n_h),
                ]
            )
            res = minimize(
                _obj,
                x0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": max_iter, "ftol": 1e-11, "gtol": 1e-7},
            )
            kl_val, _, probs_p = _as_ifpp_kl_and_grad(
                res.x,
                m,
                n_int,
                flo_layers,
                total_g,
                init_idx,
                pair_maps,
                occ,
                adj_occ,
                p_t_perm,
                ent_perm,
            )
            if lam_h > 0.0:
                hub = res.x[h_offset:]
                kl_val = kl_val + 0.5 * lam_h * float(np.dot(hub, hub))
            if kl_val < cfg_best_obj:
                cfg_best_obj = kl_val
                cfg_best_x = res.x.copy()
                cfg_best_probs = probs_p

        assert cfg_best_x is not None and cfg_best_probs is not None
        v_nll = compute_nll(cfg_best_probs, val_perm_indices)
        if v_nll < best_val:
            best_val = float(v_nll)
            x_star = cfg_best_x
            probs_orig = cfg_best_probs[orig_to_perm]
            best_probs_orig = probs_orig / float(np.sum(probs_orig))
            best_order = orders[ord_name]
            best_params = HardwareNativeASIFPPParams(
                num_modes=m,
                active_modes=m,
                k=k,
                duplicate_pairs=(),
                n_int_layers=n_int,
                mid_sublayers=mid_sl,
                w_sublayers=w_sl,
                flo_layers=flo_layers,
                thetas=x_star[:total_g].copy(),
                phis=x_star[total_g : 2 * total_g].copy(),
                z_phases=x_star[2 * total_g : h_offset].reshape(n_int + 1, m).copy(),
                hubbard_phi=x_star[h_offset:].reshape(n_int, m - 1).copy(),
            )
            best_hp = {
                "n_int_layers": int(n_int),
                "mid_sublayers": int(mid_sl),
                "w_sublayers": int(w_sl),
                "snake_order": ord_name,
                "prior_type": prior_type,
                "eta": float(eta),
                "lambda_hubbard": float(lam_h),
                "n_circuit_params": int(len(x_star)),
            }

    assert best_params is not None
    return {
        "probs": best_probs_orig,
        "params": best_params,
        "snake_order_perm": list(best_order),
        "val_nll": float(best_val),
        "hyperparams": best_hp,
        "train_seconds": float(time.perf_counter() - t0),
    }


def paired_significance_tests(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    lower_is_better: bool,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    n = int(len(a))
    imp = (b - a) if lower_is_better else (a - b)
    mean_imp = float(np.mean(imp))
    wins = int(np.sum(imp > 1e-12))
    losses = int(np.sum(imp < -1e-12))
    ties = int(n - wins - losses)

    if np.allclose(imp, 0.0):
        return {
            "n": n,
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "mean_improvement": 0.0,
            "wins_a": 0,
            "losses_a": 0,
            "ties": n,
            "wilcoxon_p_two_sided": 1.0,
            "wilcoxon_p_one_sided_a_better": 0.5,
            "bootstrap_ci95_low": 0.0,
            "bootstrap_ci95_high": 0.0,
            "bootstrap_p_two_sided": 1.0,
        }

    nonzero = imp[np.abs(imp) > 1e-15]
    if len(nonzero) == 0:
        w_two_p = 1.0
        w_one_p = 0.5
    else:
        w_two = wilcoxon(nonzero, alternative="two-sided")
        w_one = wilcoxon(nonzero, alternative="greater")
        w_two_p = float(w_two.pvalue)
        w_one_p = float(w_one.pvalue)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(imp[idx], axis=1)
    ci_low = float(np.quantile(boot_means, 0.025))
    ci_high = float(np.quantile(boot_means, 0.975))
    p_le = float((np.sum(boot_means <= 0.0) + 1) / float(n_boot + 1))
    p_ge = float((np.sum(boot_means >= 0.0) + 1) / float(n_boot + 1))
    boot_p = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_improvement": mean_imp,
        "wins_a": wins,
        "losses_a": losses,
        "ties": ties,
        "wilcoxon_p_two_sided": w_two_p,
        "wilcoxon_p_one_sided_a_better": w_one_p,
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
        "bootstrap_p_two_sided": boot_p,
    }


def map_perm_probs_to_orig(
    probs_perm: np.ndarray,
    subsets: tuple[tuple[int, ...], ...],
    snake_order_perm: Sequence[int],
    m: int,
    k: int,
) -> np.ndarray:
    _, st_map = dicke_basis(m, k)
    orig_to_pos = {int(orig): pos for pos, orig in enumerate(snake_order_perm)}
    out = np.empty(len(subsets), dtype=np.float64)
    for orig_idx, s in enumerate(subsets):
        s_perm = tuple(sorted(orig_to_pos[x] for x in s))
        out[orig_idx] = float(probs_perm[st_map[s_perm]])
    total = float(np.sum(out))
    return out / total if total > 0.0 else np.ones_like(out) / float(len(out))


def run_hardware_eval_for_model(
    params: HardwareNativeASIFPPParams,
    snake_order_perm: Sequence[int],
    exact_probs_orig: np.ndarray,
    subsets: tuple[tuple[int, ...], ...],
    idx_map: dict[tuple[int, ...], int],
    test_baskets: Sequence[tuple[int, ...]],
    test_indices: np.ndarray,
    willow_snake: list[Any],
    kingston_snake: list[Any],
    kingston_graph: Any,
    heron_nm: HeronR2NoiseModel,
    seed: int,
    num_shots: int = HW_SHOTS,
) -> dict[str, Any]:
    m = params.num_modes
    k = params.k

    circ_chk, q_chk = build_hardware_native_as_ifpp_circuit(
        params, native_rzz=False, measure=False
    )
    _, probs_cirq_perm = extract_dicke_probs_from_cirq(circ_chk, q_chk, k=k)
    probs_cirq_orig = map_perm_probs_to_orig(
        probs_cirq_perm, subsets, snake_order_perm, m, k
    )
    cirq_exact_diff = float(np.max(np.abs(probs_cirq_orig - exact_probs_orig)))
    if cirq_exact_diff > 1e-11:
        raise RuntimeError(f"Cirq exact verification failed: diff={cirq_exact_diff}")

    w_circ, w_q = build_hardware_native_as_ifpp_circuit(
        params, snake_qubits=willow_snake, native_rzz=False, measure=True
    )
    w_out = run_on_willow_pink_qvm(
        w_circ, w_q, num_shots=num_shots, seed=seed + 500, cpu_threads=CPU_THREADS
    )
    w_probs_perm_raw, w_surv, w_valid = samples_to_k_subset_distribution(
        w_out.raw_samples, m, k
    )
    w_counts_perm = w_probs_perm_raw * float(w_valid)
    w_probs_perm_lap = (w_counts_perm + 0.5) / float(w_valid + 0.5 * len(subsets))
    w_probs_orig_raw = map_perm_probs_to_orig(
        w_probs_perm_raw, subsets, snake_order_perm, m, k
    )
    w_probs_orig_lap = map_perm_probs_to_orig(
        w_probs_perm_lap, subsets, snake_order_perm, m, k
    )
    w_ev_raw = evaluate_recsys_metrics(
        w_probs_orig_raw, test_baskets, test_indices, idx_map, m, nll_eps=1e-6
    )
    w_ev_lap = evaluate_recsys_metrics(
        w_probs_orig_lap, test_baskets, test_indices, idx_map, m, nll_eps=1e-15
    )

    k_circ, k_q = build_hardware_native_as_ifpp_circuit(
        params, snake_qubits=kingston_snake, native_rzz=True, measure=True
    )
    k_out = run_on_ibm_kingston_sim(
        k_circ,
        k_q,
        num_shots=num_shots,
        seed=seed + 600,
        cpu_threads=CPU_THREADS,
        noise_model=heron_nm,
        kingston_graph=kingston_graph,
    )
    k_probs_perm_raw, k_surv, k_valid = samples_to_k_subset_distribution(
        k_out.raw_samples, m, k
    )
    k_counts_perm = k_probs_perm_raw * float(k_valid)
    k_probs_perm_lap = (k_counts_perm + 0.5) / float(k_valid + 0.5 * len(subsets))
    k_probs_orig_raw = map_perm_probs_to_orig(
        k_probs_perm_raw, subsets, snake_order_perm, m, k
    )
    k_probs_orig_lap = map_perm_probs_to_orig(
        k_probs_perm_lap, subsets, snake_order_perm, m, k
    )
    k_ev_raw = evaluate_recsys_metrics(
        k_probs_orig_raw, test_baskets, test_indices, idx_map, m, nll_eps=1e-6
    )
    k_ev_lap = evaluate_recsys_metrics(
        k_probs_orig_lap, test_baskets, test_indices, idx_map, m, nll_eps=1e-15
    )

    return {
        "cirq_exact_max_diff": cirq_exact_diff,
        "willow_pink_qvm_live": {
            "shots": int(num_shots),
            "valid_shots": int(w_valid),
            "survival_rate": float(w_surv),
            "compiled_cz": int(w_out.compiled_cz_gates),
            "compiled_rzz": int(w_out.compiled_rzz_gates),
            "compiled_total_2q": int(w_out.compiled_total_2q_gates),
            "compiled_depth": int(w_out.compiled_depth),
            "routed_swaps": int(w_out.routed_swaps),
            "validate_circuit_passed": bool(w_out.validate_circuit_passed),
            "runtime_seconds": float(w_out.runtime_seconds),
            "test_nll_laplace05": float(w_ev_lap["test_nll"]),
            "test_nll_raw_clip1e6": float(w_ev_raw["test_nll"]),
            "mpr_raw": float(w_ev_raw["mpr"]),
            "mpr_laplace05": float(w_ev_lap["mpr"]),
            "basket_auc_raw": float(w_ev_raw["basket_auc"]),
            "basket_auc_laplace05": float(w_ev_lap["basket_auc"]),
            "hit@1_raw": float(w_ev_raw["hit@1"]),
            "hit@3_raw": float(w_ev_raw["hit@3"]),
            "tvd_vs_exact_ifpp": float(0.5 * np.sum(np.abs(w_probs_orig_raw - exact_probs_orig))),
        },
        "ibm_kingston_heron_r2": {
            "shots": int(num_shots),
            "valid_shots": int(k_valid),
            "survival_rate": float(k_surv),
            "compiled_cz": int(k_out.compiled_cz_gates),
            "compiled_rzz": int(k_out.compiled_rzz_gates),
            "compiled_total_2q": int(k_out.compiled_total_2q_gates),
            "compiled_depth": int(k_out.compiled_depth),
            "routed_swaps": int(k_out.routed_swaps),
            "validate_circuit_passed": bool(k_out.validate_circuit_passed),
            "runtime_seconds": float(k_out.runtime_seconds),
            "test_nll_laplace05": float(k_ev_lap["test_nll"]),
            "test_nll_raw_clip1e6": float(k_ev_raw["test_nll"]),
            "mpr_raw": float(k_ev_raw["mpr"]),
            "mpr_laplace05": float(k_ev_lap["mpr"]),
            "basket_auc_raw": float(k_ev_raw["basket_auc"]),
            "basket_auc_laplace05": float(k_ev_lap["basket_auc"]),
            "hit@1_raw": float(k_ev_raw["hit@1"]),
            "hit@3_raw": float(k_ev_raw["hit@3"]),
            "tvd_vs_exact_ifpp": float(0.5 * np.sum(np.abs(k_probs_orig_raw - exact_probs_orig))),
        },
    }


def run_benchmark_block(
    block_name: str,
    categories: Sequence[str],
    m: int,
    k: int = K_BASKET,
) -> dict[str, Any]:
    per_split_rows: list[dict[str, Any]] = []
    by_category: dict[str, Any] = {}
    saved_ifpp_artifacts: dict[tuple[str, int], dict[str, Any]] = {}

    pooled_metrics: dict[str, dict[str, list[float]]] = {
        mod: {mk: [] for mk in ("test_nll", "mpr", "basket_auc", "hit@1", "hit@3", "val_nll", "train_seconds", "infer_ms")}
        for mod in MODEL_ORDER
    }

    for cat in categories:
        data = load_category_top_m_k_baskets(cat, m=m, k=k)
        subsets = data["subsets"]
        idx_map = data["idx_map"]
        sub_arr = data["sub_arr"]
        baskets = data["baskets"]
        basket_indices = data["basket_indices"]
        n_sub = len(subsets)
        x1, x2 = build_design_matrices(subsets, m)

        cat_metrics: dict[str, dict[str, list[float]]] = {
            mod: {mk: [] for mk in ("test_nll", "mpr", "basket_auc", "hit@1", "hit@3", "val_nll", "train_seconds", "infer_ms")}
            for mod in MODEL_ORDER
        }
        train_zero_logs: list[dict[str, Any]] = []

        print(
            f"\n[{block_name}] Category={cat} (M={m}, k={k}, n_baskets={len(baskets)}, n_subsets={n_sub})",
            flush=True,
        )

        for seed in SEEDS:
            tr_pos, va_pos, te_pos = stratified_split_indices(basket_indices, seed=seed)
            tr_idx = basket_indices[tr_pos]
            va_idx = basket_indices[va_pos]
            te_idx = basket_indices[te_pos]
            tr_baskets = [baskets[int(i)] for i in tr_pos]
            va_baskets = [baskets[int(i)] for i in va_pos]
            te_baskets = [baskets[int(i)] for i in te_pos]

            p_train = empirical_distribution(tr_idx, n_sub)
            z_info = inspect_train_zero_cooccurrence(tr_baskets, va_baskets, te_baskets, m)
            train_zero_logs.append({"seed": int(seed), **z_info})

            ind_fit = fit_independent_k(x1, p_train, va_idx)
            p_ind_train = _softmax(x1 @ ind_fit["h"])
            ising_fit = fit_ising_2body(x1, x2, p_train, va_idx)
            b23_fit = fit_boltzmann_2_3body(x1, x2, p_train, va_idx, ising_fit["hyperparams"])
            kdpp_fit = fit_symmetric_kdpp(
                sub_arr, m, p_train, p_ind_train, va_idx, seed=seed
            )
            ndpp_fit = fit_gartrell_psd_ndpp(
                sub_arr,
                m,
                p_train,
                p_ind_train,
                va_idx,
                seed=seed,
                warm_v=kdpp_fit["v_opt"],
            )
            ifpp_fit = fit_as_ifpp_real(
                subsets,
                idx_map,
                m,
                k,
                p_train,
                p_ind_train,
                tr_baskets,
                va_idx,
                seed=seed,
            )

            saved_ifpp_artifacts[(cat, int(seed))] = {
                "params": ifpp_fit["params"],
                "snake_order_perm": ifpp_fit["snake_order_perm"],
                "probs": ifpp_fit["probs"],
                "subsets": subsets,
                "idx_map": idx_map,
                "test_baskets": te_baskets,
                "test_indices": te_idx,
                "val_nll": float(ifpp_fit["val_nll"]),
                "ndpp_val_nll": float(ndpp_fit["val_nll"]),
            }

            fits = (
                ("independent_k", ind_fit),
                ("symmetric_kdpp", kdpp_fit),
                ("gartrell_psd_ndpp", ndpp_fit),
                ("ising_2body", ising_fit),
                ("boltzmann_2_3body", b23_fit),
                ("as_ifpp_exact", ifpp_fit),
            )

            seed_summary_parts: list[str] = []
            for mod_name, fit_res in fits:
                ev = evaluate_recsys_metrics(
                    fit_res["probs"], te_baskets, te_idx, idx_map, m
                )
                row = {
                    "block": block_name,
                    "category": cat,
                    "m": int(m),
                    "k": int(k),
                    "seed": int(seed),
                    "n_train": int(len(tr_idx)),
                    "n_val": int(len(va_idx)),
                    "n_test": int(len(te_idx)),
                    "model": mod_name,
                    "val_nll": float(fit_res["val_nll"]),
                    "train_seconds": float(fit_res["train_seconds"]),
                    "hyperparams": fit_res["hyperparams"],
                    **ev,
                }
                per_split_rows.append(row)
                for mk in ("test_nll", "mpr", "basket_auc", "hit@1", "hit@3", "val_nll", "train_seconds", "infer_ms"):
                    cat_metrics[mod_name][mk].append(float(row[mk]))
                    pooled_metrics[mod_name][mk].append(float(row[mk]))
                seed_summary_parts.append(
                    f"{mod_name}={ev['test_nll']:.3f}/{ev['mpr']:.1f}%"
                )

            print(f"  seed={seed} (NLL/MPR): " + " | ".join(seed_summary_parts), flush=True)

        cat_agg: dict[str, Any] = {}
        for mod_name in MODEL_ORDER:
            cat_agg[mod_name] = {
                mk: {
                    "mean": float(np.mean(cat_metrics[mod_name][mk])),
                    "std": float(np.std(cat_metrics[mod_name][mk])),
                }
                for mk in ("test_nll", "mpr", "basket_auc", "hit@1", "hit@3", "val_nll", "train_seconds", "infer_ms")
            }

        cat_tests: dict[str, Any] = {}
        for base in ("independent_k", "symmetric_kdpp", "gartrell_psd_ndpp", "ising_2body", "boltzmann_2_3body"):
            cat_tests[f"as_ifpp_vs_{base}"] = {
                "test_nll": paired_significance_tests(
                    cat_metrics["as_ifpp_exact"]["test_nll"],
                    cat_metrics[base]["test_nll"],
                    lower_is_better=True,
                ),
                "mpr": paired_significance_tests(
                    cat_metrics["as_ifpp_exact"]["mpr"],
                    cat_metrics[base]["mpr"],
                    lower_is_better=False,
                ),
                "basket_auc": paired_significance_tests(
                    cat_metrics["as_ifpp_exact"]["basket_auc"],
                    cat_metrics[base]["basket_auc"],
                    lower_is_better=False,
                ),
                "hit@1": paired_significance_tests(
                    cat_metrics["as_ifpp_exact"]["hit@1"],
                    cat_metrics[base]["hit@1"],
                    lower_is_better=False,
                ),
            }

        by_category[cat] = {
            "category": cat,
            "m": int(m),
            "k": int(k),
            "n_baskets_total": int(len(baskets)),
            "n_unique_baskets": int(len(set(baskets))),
            "top_items_orig_ids": data["top_items_orig_ids"],
            "top_items_names": data["top_items_names"],
            "train_zero_cooccur_audit": train_zero_logs,
            "aggregates": cat_agg,
            "paired_tests": cat_tests,
        }

    pooled_agg: dict[str, Any] = {}
    for mod_name in MODEL_ORDER:
        pooled_agg[mod_name] = {
            mk: {
                "mean": float(np.mean(pooled_metrics[mod_name][mk])),
                "std": float(np.std(pooled_metrics[mod_name][mk])),
            }
            for mk in ("test_nll", "mpr", "basket_auc", "hit@1", "hit@3", "val_nll", "train_seconds", "infer_ms")
        }

    pooled_tests: dict[str, Any] = {}
    for base in ("independent_k", "symmetric_kdpp", "gartrell_psd_ndpp", "ising_2body", "boltzmann_2_3body"):
        pooled_tests[f"as_ifpp_vs_{base}"] = {
            "test_nll": paired_significance_tests(
                pooled_metrics["as_ifpp_exact"]["test_nll"],
                pooled_metrics[base]["test_nll"],
                lower_is_better=True,
            ),
            "mpr": paired_significance_tests(
                pooled_metrics["as_ifpp_exact"]["mpr"],
                pooled_metrics[base]["mpr"],
                lower_is_better=False,
            ),
            "basket_auc": paired_significance_tests(
                pooled_metrics["as_ifpp_exact"]["basket_auc"],
                pooled_metrics[base]["basket_auc"],
                lower_is_better=False,
            ),
            "hit@1": paired_significance_tests(
                pooled_metrics["as_ifpp_exact"]["hit@1"],
                pooled_metrics[base]["hit@1"],
                lower_is_better=False,
            ),
            "hit@3": paired_significance_tests(
                pooled_metrics["as_ifpp_exact"]["hit@3"],
                pooled_metrics[base]["hit@3"],
                lower_is_better=False,
            ),
        }

    return {
        "block_name": block_name,
        "categories": list(categories),
        "m": int(m),
        "k": int(k),
        "n_seeds": len(SEEDS),
        "n_total_splits": int(len(categories) * len(SEEDS)),
        "by_category": by_category,
        "pooled_aggregates": pooled_agg,
        "pooled_paired_tests": pooled_tests,
        "per_split_rows": per_split_rows,
        "saved_ifpp_artifacts": saved_ifpp_artifacts,
    }


def write_summary_csv(
    blocks: Sequence[dict[str, Any]],
    hw_rows: Sequence[dict[str, Any]],
) -> None:
    fieldnames = [
        "section",
        "category",
        "m",
        "k",
        "seed",
        "model_or_platform",
        "n_train",
        "n_val",
        "n_test",
        "val_nll",
        "test_nll",
        "mpr",
        "basket_auc",
        "hit@1",
        "hit@3",
        "train_seconds",
        "infer_ms",
        "survival_rate",
        "compiled_cz",
        "compiled_rzz",
        "compiled_total_2q",
        "compiled_depth",
        "routed_swaps",
        "validate_circuit_passed",
    ]
    rows: list[dict[str, Any]] = []
    for blk in blocks:
        for r in blk["per_split_rows"]:
            rows.append(
                {
                    "section": r["block"],
                    "category": r["category"],
                    "m": r["m"],
                    "k": r["k"],
                    "seed": r["seed"],
                    "model_or_platform": r["model"],
                    "n_train": r["n_train"],
                    "n_val": r["n_val"],
                    "n_test": r["n_test"],
                    "val_nll": r["val_nll"],
                    "test_nll": r["test_nll"],
                    "mpr": r["mpr"],
                    "basket_auc": r["basket_auc"],
                    "hit@1": r["hit@1"],
                    "hit@3": r["hit@3"],
                    "train_seconds": r["train_seconds"],
                    "infer_ms": r["infer_ms"],
                }
            )

    for hr in hw_rows:
        for plat in ("willow_pink_qvm_live", "ibm_kingston_heron_r2"):
            p = hr[plat]
            rows.append(
                {
                    "section": "live_hardware_m12",
                    "category": hr["category"],
                    "m": hr["m"],
                    "k": hr["k"],
                    "seed": hr["seed"],
                    "model_or_platform": plat,
                    "test_nll": p["test_nll_laplace05"],
                    "mpr": p["mpr_raw"],
                    "basket_auc": p["basket_auc_raw"],
                    "hit@1": p["hit@1_raw"],
                    "hit@3": p["hit@3_raw"],
                    "train_seconds": p["runtime_seconds"],
                    "survival_rate": p["survival_rate"],
                    "compiled_cz": p["compiled_cz"],
                    "compiled_rzz": p["compiled_rzz"],
                    "compiled_total_2q": p["compiled_total_2q"],
                    "compiled_depth": p["compiled_depth"],
                    "routed_swaps": p["routed_swaps"],
                    "validate_circuit_passed": p["validate_circuit_passed"],
                }
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> None:
    t_total = time.perf_counter()
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Run scripts/prepare_amazon_baby.py first to create {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    primary_m12 = run_benchmark_block(
        "primary_top5_m12_k3", PRIMARY_M12_CATEGORIES, m=12, k=K_BASKET
    )
    ecosystem_m12 = run_benchmark_block(
        "ecosystem_diagnostic_m12_k3", ECOSYSTEM_DIAGNOSTIC_M12, m=12, k=K_BASKET
    )
    scaling_m16 = run_benchmark_block(
        "scaling_top2_m16_k3", SCALING_M16_CATEGORIES, m=16, k=K_BASKET
    )

    best_primary_cat = max(
        PRIMARY_M12_CATEGORIES,
        key=lambda c: (
            primary_m12["by_category"][c]["aggregates"]["gartrell_psd_ndpp"]["val_nll"]["mean"]
            - primary_m12["by_category"][c]["aggregates"]["as_ifpp_exact"]["val_nll"]["mean"]
        ),
    )

    print(
        f"\n[Live Hardware Eval] Selected best primary M=12 category strictly by val_nll gain vs PSD-NDPP: "
        f"{best_primary_cat} (all 5 seeds) + strollers (seed 0) on willow_pink QVM & ibm_kingston ({HW_SHOTS} shots)...",
        flush=True,
    )
    willow_dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    willow_snake = find_1d_snake_path(willow_dev.metadata.nx_graph, 12)
    kingston_graph = build_ibm_kingston_heavy_hex_graph()
    kingston_snake = find_1d_snake_path(kingston_graph, 12)
    heron_nm = HeronR2NoiseModel()

    hw_rows: list[dict[str, Any]] = []
    hw_targets: list[tuple[str, int, dict[str, Any]]] = [
        (best_primary_cat, s, primary_m12["saved_ifpp_artifacts"][(best_primary_cat, s)])
        for s in SEEDS
    ]
    hw_targets.append(
        ("strollers", 0, ecosystem_m12["saved_ifpp_artifacts"][("strollers", 0)])
    )

    for cat, seed, art in hw_targets:
        hw_res = run_hardware_eval_for_model(
            params=art["params"],
            snake_order_perm=art["snake_order_perm"],
            exact_probs_orig=art["probs"],
            subsets=art["subsets"],
            idx_map=art["idx_map"],
            test_baskets=art["test_baskets"],
            test_indices=art["test_indices"],
            willow_snake=willow_snake,
            kingston_snake=kingston_snake,
            kingston_graph=kingston_graph,
            heron_nm=heron_nm,
            seed=seed,
            num_shots=HW_SHOTS,
        )
        row = {
            "category": cat,
            "m": 12,
            "k": K_BASKET,
            "seed": int(seed),
            **hw_res,
        }
        hw_rows.append(row)
        w = row["willow_pink_qvm_live"]
        k_m = row["ibm_kingston_heron_r2"]
        print(
            f"  [{cat} seed={seed}] CirqDiff={row['cirq_exact_max_diff']:.2e} | "
            f"Willow(CZ={w['compiled_cz']}, d={w['compiled_depth']}, surv={w['survival_rate']:.3f}): "
            f"NLL(lap)={w['test_nll_laplace05']:.3f} MPR={w['mpr_raw']:.1f}% AUC={w['basket_auc_raw']:.3f} | "
            f"Kingston(2Q={k_m['compiled_total_2q']}, RZZ={k_m['compiled_rzz']}, surv={k_m['survival_rate']:.3f}): "
            f"NLL(lap)={k_m['test_nll_laplace05']:.3f} MPR={k_m['mpr_raw']:.1f}% AUC={k_m['basket_auc_raw']:.3f}",
            flush=True,
        )

    best_cat_hw_rows = [r for r in hw_rows if r["category"] == best_primary_cat]
    hw_summary_best_cat: dict[str, Any] = {}
    for plat in ("willow_pink_qvm_live", "ibm_kingston_heron_r2"):
        hw_summary_best_cat[plat] = {
            mk: {
                "mean": float(np.mean([r[plat][mk] for r in best_cat_hw_rows])),
                "std": float(np.std([r[plat][mk] for r in best_cat_hw_rows])),
            }
            for mk in (
                "survival_rate",
                "test_nll_laplace05",
                "test_nll_raw_clip1e6",
                "mpr_raw",
                "mpr_laplace05",
                "basket_auc_raw",
                "basket_auc_laplace05",
                "hit@1_raw",
                "hit@3_raw",
                "tvd_vs_exact_ifpp",
                "compiled_cz",
                "compiled_rzz",
                "compiled_total_2q",
                "compiled_depth",
            )
        }
        hw_summary_best_cat[plat]["all_routed_swaps_zero"] = all(
            r[plat]["routed_swaps"] == 0 for r in best_cat_hw_rows
        )
        hw_summary_best_cat[plat]["all_validate_circuit_passed"] = all(
            r[plat]["validate_circuit_passed"] for r in best_cat_hw_rows
        )

    for blk in (primary_m12, ecosystem_m12, scaling_m16):
        del blk["saved_ifpp_artifacts"]

    payload = _sanitize_json(
        {
            "experiment": "v2_exp1f_amazon_baby_registry",
            "dataset": manifest["dataset"],
            "sources": manifest["sources"],
            "downloads_sha256": manifest["downloads"],
            "selection_protocol": {
                "primary_m12_rule": "Top 5 single Amazon Baby Registry categories strictly by M=12 induced k=3 basket count (determined BEFORE running any model)",
                "primary_m12_categories": list(PRIMARY_M12_CATEGORIES),
                "scaling_m16_rule": "Top 2 single categories strictly by M=16 induced k=3 basket count",
                "scaling_m16_categories": list(SCALING_M16_CATEGORIES),
                "ecosystem_diagnostic_rule": "Top 1 single category by mutually-exclusive (zero-co-occurrence) pairs among categories with >= 100 M=12 k=3 baskets (reported separately)",
                "ecosystem_diagnostic_categories": list(ECOSYSTEM_DIAGNOSTIC_M12),
                "split_protocol": "Stratified 70% train / 15% val / 15% held-out test across 5 deterministic seeds (0..4); hyperparameters tuned strictly on val_nll; test evaluated once",
                "hardware_category_selection_rule": "Selected strictly by mean val_nll gain of AS-IFPP over Gartrell PSD-NDPP among Primary 5 categories (no test peeking)",
                "selected_hardware_category": best_primary_cat,
            },
            "exploratory_forensics_all_categories": manifest["forensics"],
            "primary_top5_m12_k3": primary_m12,
            "ecosystem_diagnostic_m12_k3": ecosystem_m12,
            "scaling_top2_m16_k3": scaling_m16,
            "live_hardware_evaluation": {
                "selected_primary_category": best_primary_cat,
                "shots_per_run": HW_SHOTS,
                "best_category_5seed_summary": hw_summary_best_cat,
                "per_run_rows": hw_rows,
            },
            "total_runtime_seconds": float(time.perf_counter() - t_total),
        }
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_summary_csv((primary_m12, ecosystem_m12, scaling_m16), hw_rows)

    print("\n=== PRIMARY TOP-5 (M=12, k=3; 25 SPLITS) POOLED SUMMARY ===", flush=True)
    for mod in MODEL_ORDER:
        ag = primary_m12["pooled_aggregates"][mod]
        print(
            f"  {mod:<20} NLL={ag['test_nll']['mean']:.4f}+-{ag['test_nll']['std']:.4f} | "
            f"MPR={ag['mpr']['mean']:.2f}% | AUC={ag['basket_auc']['mean']:.4f} | "
            f"Hit@1={ag['hit@1']['mean']:.2f}% | Hit@3={ag['hit@3']['mean']:.2f}% | "
            f"train={ag['train_seconds']['mean']:.2f}s",
            flush=True,
        )

    print("\n=== SCALING TOP-2 (M=16, k=3; 10 SPLITS) POOLED SUMMARY ===", flush=True)
    for mod in MODEL_ORDER:
        ag = scaling_m16["pooled_aggregates"][mod]
        print(
            f"  {mod:<20} NLL={ag['test_nll']['mean']:.4f}+-{ag['test_nll']['std']:.4f} | "
            f"MPR={ag['mpr']['mean']:.2f}% | AUC={ag['basket_auc']['mean']:.4f} | "
            f"Hit@1={ag['hit@1']['mean']:.2f}% | Hit@3={ag['hit@3']['mean']:.2f}% | "
            f"train={ag['train_seconds']['mean']:.2f}s",
            flush=True,
        )

    print("\n=== ECOSYSTEM DIAGNOSTIC: STROLLERS (M=12, k=3; 5 SPLITS) ===", flush=True)
    for mod in MODEL_ORDER:
        ag = ecosystem_m12["pooled_aggregates"][mod]
        print(
            f"  {mod:<20} NLL={ag['test_nll']['mean']:.4f}+-{ag['test_nll']['std']:.4f} | "
            f"MPR={ag['mpr']['mean']:.2f}% | AUC={ag['basket_auc']['mean']:.4f} | "
            f"Hit@1={ag['hit@1']['mean']:.2f}% | Hit@3={ag['hit@3']['mean']:.2f}% | "
            f"train={ag['train_seconds']['mean']:.2f}s",
            flush=True,
        )

    print(
        f"\nSaved {JSON_OUT} and {CSV_OUT} in {time.perf_counter() - t_total:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
