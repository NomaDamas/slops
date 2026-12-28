import ast
import math
from pathlib import Path
import tokenize

import numpy as np
import pytest

from qbridge_v2.ifpp import (
    _build_dicke_givens_maps,
    build_1d_snake_flo_schedule,
    build_hardware_native_as_ifpp_circuit,
    evaluate_distribution_metrics,
    make_triadic_catalog_instance,
    train_as_ifpp,
    train_gartrell_psd_ndpp,
)
from qbridge_v2.ifpp_marginal_trainer import (
    _forward_active_probs_dicke,
    build_fixed_k_sharpness_kernel,
    compute_triadic_witnesses_from_cell_probs,
    evaluate_fixed_k3_psd_ndpp_exact,
    evaluate_rigetti_qpu_json_witnesses,
    make_scalable_triadic_baskets,
    run_enhanced_exp1c_10seed_comparison,
    train_as_ifpp_marginal_matching,
    train_classical_2body_ising_mle,
    verify_master_lemma_sos_identity,
)


def _assert_zero_comments_and_docstrings(py_path: Path) -> None:
    with py_path.open("rb") as f:
        for tok in tokenize.tokenize(f.readline):
            assert tok.type != tokenize.COMMENT, f"Found comment in {py_path}: {tok.string}"
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert ast.get_docstring(node) is None, f"Found docstring in {py_path} node {node}"


def test_zero_comments_and_docstrings_in_new_theory_modules() -> None:
    root = Path(__file__).resolve().parent.parent
    for rel in (
        "src/qbridge_v2/ifpp_marginal_trainer.py",
        "tests/test_v2_ifpp_theory.py",
    ):
        _assert_zero_comments_and_docstrings(root / rel)


def test_master_lemma_sos_identity_and_fixed_k3_bounds() -> None:
    res = verify_master_lemma_sos_identity(n_trials=300, seed=2026)
    assert res["max_sos_rel_err"] < 1e-13
    assert res["min_master_ratio"] >= 1.0 - 1e-11
    assert res["min_d12_over_d03"] >= 1.0 - 1e-11
    assert res["max_w_hurwitz"] <= 1.0 + 1e-11
    assert res["max_sharp_product"] <= 9.0 + 1e-10


def test_fixed_k3_sharpness_construction_approaches_9_all_m() -> None:
    for m in (6, 7, 8, 12):
        l_mat, v_mat, a_mat = build_fixed_k_sharpness_kernel(num_modes=m, c1=10000.0)
        s_mat = 0.5 * (l_mat + l_mat.T)
        assert float(np.min(np.linalg.eigvalsh(s_mat))) >= -1e-10
        assert float(np.max(np.abs(a_mat + a_mat.T))) < 1e-14
        ev = evaluate_fixed_k3_psd_ndpp_exact(v_mat, a_mat, target_triple=(0, 1, 2))
        assert abs(ev["d0_d3_over_d1_d2"] - 1.0) < 1e-10
        assert abs(ev["w_hurwitz"] - 1.0) < 1e-10
        assert 8.80 < ev["r3_over_max1_r2"] < 9.0
        assert ev["r3_over_mean_r2"] * (1.0 + 8.0 * ev["p123"]) <= 9.0 + 1e-10


def test_unconditioned_m7_marginal_kernel_psd_and_bounds() -> None:
    rng = np.random.default_rng(314)
    m = 7
    for _ in range(150):
        v_mat = rng.normal(size=(m, m))
        a_mat = rng.normal(size=(m, m))
        a_mat = a_mat - a_mat.T
        l_mat = v_mat @ v_mat.T + a_mat
        k_mat = l_mat @ np.linalg.inv(np.eye(m) + l_mat)
        k_t = k_mat[:3, :3]
        l_tilde = k_t @ np.linalg.inv(np.eye(3) - k_t)
        assert float(np.min(np.linalg.eigvalsh(0.5 * (l_tilde + l_tilde.T)))) >= -1e-11

        z_full = float(np.linalg.det(np.eye(m) + l_mat))
        q_full = np.zeros(8, dtype=np.float64)
        for mask in range(1 << m):
            idxs = [i for i in range(m) if (mask >> i) & 1]
            d = 1.0 if len(idxs) == 0 else float(np.linalg.det(l_mat[np.ix_(idxs, idxs)]))
            q_full[mask & 7] += d / z_full

        c0 = float(np.linalg.det(np.eye(3) - k_t))
        q_lt = np.zeros(8, dtype=np.float64)
        for bmask in range(8):
            idxs = [i for i in range(3) if (bmask >> i) & 1]
            d = 1.0 if len(idxs) == 0 else float(np.linalg.det(l_tilde[np.ix_(idxs, idxs)]))
            q_lt[bmask] = c0 * d
        assert float(np.max(np.abs(q_full - q_lt))) < 1e-12

        q_ordered = np.array(
            [
                q_full[0],
                q_full[4],
                q_full[2],
                q_full[6],
                q_full[1],
                q_full[5],
                q_full[3],
                q_full[7],
            ],
            dtype=np.float64,
        )
        ev = compute_triadic_witnesses_from_cell_probs(q_ordered)
        assert ev["w_hurwitz"] <= 1.0 + 1e-10
        assert ev["r3_over_mean_r2"] <= ev["sharp_psd_ndpp_ceiling"] + 1e-10
        assert ev["r3_over_max1_r2"] < 9.0


def test_rigetti_cepheus_qpu_violates_proved_fixed_k3_and_unconditioned_bounds() -> None:
    root = Path(__file__).resolve().parent.parent
    qpu_json = root / "results" / "v2_exp1e_azure_qpu.json"
    rows = evaluate_rigetti_qpu_json_witnesses(qpu_json, num_bootstrap=5000, seed=20261228)
    by_key = {(r["label"], r["regime"]): r for r in rows}

    j3_post = by_key[("as-ifpp-7q-cepheus-job3-t1t2-th15-s2560", "postselected")]
    assert j3_post["r3_over_max1_r2"] > 12.2
    assert j3_post["r3_over_mean_r2"] > 15.8
    assert j3_post["sharp_psd_ndpp_ceiling"] < 7.15
    assert j3_post["w_hurwitz"] > 80.0
    assert j3_post["p_boot_max_gt_9"] > 0.999
    assert j3_post["p_boot_max_gt_sharp"] == 1.0
    assert j3_post["p_boot_mean_gt_9"] == 1.0
    assert j3_post["p_boot_w_hurwitz_gt_1"] == 1.0

    j3_raw = by_key[("as-ifpp-7q-cepheus-job3-t1t2-th15-s2560", "raw")]
    assert j3_raw["r3_over_max1_r2"] > j3_raw["sharp_psd_ndpp_ceiling"]
    assert j3_raw["r3_over_mean_r2"] > 11.5
    assert j3_raw["w_hurwitz"] > 34.0
    assert j3_raw["p_boot_max_gt_sharp"] > 0.995
    assert j3_raw["p_boot_mean_gt_9"] == 1.0
    assert j3_raw["p_boot_w_hurwitz_gt_1"] == 1.0

    for label in (
        "as-ifpp-7q-cepheus-job1-th15-s3072",
        "as-ifpp-7q-cepheus-job2-th20-s3072",
    ):
        assert by_key[(label, "postselected")]["w_hurwitz"] > 15.0
        assert by_key[(label, "postselected")]["p_boot_w_hurwitz_gt_1"] == 1.0
        assert by_key[(label, "raw")]["w_hurwitz"] > 2.5
        assert by_key[(label, "raw")]["p_boot_w_hurwitz_gt_1"] == 1.0


def test_parameter_shift_exactness_against_finite_differences() -> None:
    r, k, n_int = 7, 3, 1
    states, idx_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(r, k)
    flo_layers = build_1d_snake_flo_schedule(r, k, n_int, mid_sublayers=2, w_sublayers=2)
    total_g = sum(len(layer) for layer in flo_layers)
    init_idx = idx_map[tuple(range(k))]
    n_z = (n_int + 1) * r
    n_h = n_int * (r - 1)
    rng = np.random.default_rng(99)
    x = rng.normal(scale=0.6, size=2 * total_g + n_z + n_h)

    tri_mask = occ[:, 0] * occ[:, 1] * occ[:, 2]

    def _expect_tri(vec: np.ndarray) -> float:
        p = _forward_active_probs_dicke(
            vec, r, n_int, flo_layers, total_g, init_idx, pair_maps, occ, adj_occ
        )
        return float(p @ tri_mask)

    eps = 1e-6
    c_plus = (2.0 + math.sqrt(2.0)) / 4.0
    c_minus = (2.0 - math.sqrt(2.0)) / 4.0
    check_indices = (
        0,
        total_g - 1,
        total_g,
        2 * total_g - 1,
        2 * total_g + 2,
        2 * total_g + n_z + 1,
    )
    for idx in check_indices:
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd = (_expect_tri(xp) - _expect_tri(xm)) / (2.0 * eps)
        if idx < 2 * total_g:
            x1p, x1m, x3p, x3m = x.copy(), x.copy(), x.copy(), x.copy()
            x1p[idx] += 0.25 * math.pi
            x1m[idx] -= 0.25 * math.pi
            x3p[idx] += 0.75 * math.pi
            x3m[idx] -= 0.75 * math.pi
            ps = c_plus * (_expect_tri(x1p) - _expect_tri(x1m)) - c_minus * (
                _expect_tri(x3p) - _expect_tri(x3m)
            )
        else:
            x2p, x2m = x.copy(), x.copy()
            x2p[idx] += 0.5 * math.pi
            x2m[idx] -= 0.5 * math.pi
            ps = 0.5 * (_expect_tri(x2p) - _expect_tri(x2m))
        assert abs(fd - ps) < 1e-9


def test_scalable_marginal_trainer_m16_m20_m24_and_circuit_consistency() -> None:
    for m, n_steps in ((16, 260), (20, 260), (24, 260)):
        target, baskets = make_scalable_triadic_baskets(
            num_modes=m, k=3, num_baskets=12000, tri_mass_prob=0.65, seed=42
        )
        assert baskets.shape == (12000, m)
        assert np.all(np.sum(baskets, axis=1) == 3)
        for a, b in target.duplicate_pairs:
            assert int(np.sum((baskets[:, a] == 1) & (baskets[:, b] == 1))) == 0

        res = train_as_ifpp_marginal_matching(
            target,
            n_int_layers=2,
            mid_sublayers=3,
            w_sublayers=3,
            optimizer="spsa",
            num_steps=n_steps,
            num_shots=2048,
            eval_shots=8192,
            lr=0.06,
            spsa_c=0.08,
            spsa_dirs=4,
            w1=1.0,
            w2=2.0,
            w3=8.0,
            seed=42,
        )
        assert res.learned_p_dup == 0.0
        assert res.final_loss < 0.65 * res.initial_loss
        assert res.p1_mae < 0.06
        uniform_tri_mass = float(len(target.triangles)) / float(math.comb(m, 3))
        assert res.learned_triangle_mass > 10.0 * uniform_tri_mass
        assert res.learned_mean_r3 > 1.15

        circ, q_ord = build_hardware_native_as_ifpp_circuit(
            res.params, native_rzz=False, measure=True
        )
        assert len(q_ord) == m
        assert len(circ) > 0

    t16, _ = make_scalable_triadic_baskets(
        num_modes=16, k=3, num_baskets=12000, tri_mass_prob=0.65, seed=42
    )
    res_ps = train_as_ifpp_marginal_matching(
        t16,
        n_int_layers=2,
        mid_sublayers=3,
        w_sublayers=3,
        optimizer="param_shift",
        num_steps=50,
        num_shots=1024,
        eval_shots=8192,
        lr=0.07,
        param_shift_batch=24,
        w1=1.0,
        w2=2.0,
        w3=8.0,
        seed=42,
    )
    assert res_ps.learned_p_dup == 0.0
    assert res_ps.final_loss < 0.50 * res_ps.initial_loss


def test_classical_2body_ising_mle_and_10seed_exp1c_comparison() -> None:
    inst = make_triadic_catalog_instance(num_modes=8, k=3, seed=0)
    ising = train_classical_2body_ising_mle(inst, enforce_duplicate_veto=True, max_iter=400)
    ndpp = train_gartrell_psd_ndpp(inst, num_restarts=5, max_iter=300, seed=30)
    ifpp = train_as_ifpp(inst, n_int_layers=1, w_sublayers=3, num_restarts=4, max_iter=300, seed=40)

    ev_ising = evaluate_distribution_metrics(ising["probs"], inst)
    ev_ndpp = evaluate_distribution_metrics(ndpp["probs"], inst)
    ev_ifpp = evaluate_distribution_metrics(ifpp["probs"], inst)

    assert ev_ising["p_dup"] < 1e-30
    assert ev_ising["kl"] < ev_ndpp["kl"]
    assert ev_ifpp["kl"] < ev_ising["kl"]
    assert ev_ifpp["tvd"] < ev_ising["tvd"]

    cmp10 = run_enhanced_exp1c_10seed_comparison(
        num_modes=8,
        k=3,
        seeds=tuple(range(10)),
        as_ifpp_restarts=3,
        ndpp_restarts=5,
        max_iter=300,
    )
    assert cmp10["n_seeds"] == 10
    assert cmp10["paired_tests"]["as_ifpp_exact_vs_psd_ndpp"]["kl"]["wilcoxon_p_two_sided"] < 0.01
    assert cmp10["paired_tests"]["as_ifpp_exact_vs_psd_ndpp"]["tvd"]["wilcoxon_p_two_sided"] < 0.01
    assert cmp10["paired_tests"]["as_ifpp_exact_vs_2body_ising_mle"]["kl"]["wilcoxon_p_two_sided"] < 0.01
    assert cmp10["paired_tests"]["as_ifpp_exact_vs_2body_ising_mle"]["tvd"]["wilcoxon_p_two_sided"] < 0.01
