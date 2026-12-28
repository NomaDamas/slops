import ast
import math
from pathlib import Path
import tokenize

import cirq
import cirq_google
import numpy as np
import pytest

from qbridge_v2.ifpp import (
    HeronR2NoiseModel,
    benchmark_boltzmann_cpu_scaling,
    build_active_subspace_unitary,
    build_active_subspace_unitary_from_features,
    build_dual_rail_ghz_as_ifpp,
    build_hardware_native_as_ifpp_circuit,
    build_ibm_kingston_heavy_hex_graph,
    compile_as_ifpp_to_cirq,
    compile_for_ibm_kingston_native,
    compute_resource_scaling_frontier,
    decompose_unitary_givens,
    dicke_basis,
    evaluate_distribution_metrics,
    evaluate_dual_rail_samples,
    evaluate_hardware_native_as_ifpp_exact,
    exact_classical_boltzmann,
    extract_dicke_probs_from_cirq,
    find_1d_snake_path,
    find_kingston_7q_t_layout,
    find_willow_7q_t_layout,
    make_triadic_catalog_instance,
    run_on_ibm_kingston_sim,
    run_on_willow_pink_qvm,
    samples_to_k_subset_distribution,
    simulate_as_ifpp_exact,
    simulate_naive_ifpp_exact,
    train_as_ifpp,
    train_gartrell_psd_ndpp,
    train_symmetric_kdpp,
    verify_theorem1_psd_ndpp,
    verify_theorem2_separation,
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


def test_zero_comments_and_docstrings_in_ifpp_modules() -> None:
    root = Path(__file__).resolve().parent.parent
    for rel in (
        "src/qbridge_v2/__init__.py",
        "src/qbridge_v2/ifpp.py",
        "tests/test_v2_ifpp.py",
        "experiments/run_v2_exp1_ifpp.py",
    ):
        _assert_zero_comments_and_docstrings(root / rel)


def test_givens_decomposition_reconstructs_random_unitary() -> None:
    rng = np.random.default_rng(7)
    for dim in (3, 5, 7):
        g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        u, _ = np.linalg.qr(g)
        gates, phases = decompose_unitary_givens(u)
        rec = np.diag(np.exp(1j * phases))
        for p, theta, phi in gates:
            c = math.cos(theta)
            s = math.sin(theta)
            ep = complex(math.cos(phi), math.sin(phi))
            em = complex(math.cos(phi), -math.sin(phi))
            g_mat = np.eye(dim, dtype=np.complex128)
            g_mat[p : p + 2, p : p + 2] = np.array([[c, -em * s], [ep * s, c]], dtype=np.complex128)
            rec = g_mat @ rec
        assert float(np.max(np.abs(u - rec))) < 1e-13


def test_as_ifpp_exact_dicke_matches_cirq_below_1e13() -> None:
    rng = np.random.default_rng(11)
    m, k = 6, 3
    dup_pairs = ((0, 5),)
    v_mat = build_active_subspace_unitary(m, dup_pairs)
    r = 5
    q_act, _ = np.linalg.qr(rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r)))
    w_act, _ = np.linalg.qr(rng.normal(size=(r, r)) + 1j * rng.normal(size=(r, r)))
    phi_2 = {(i, j): float(rng.uniform(-2.0, 2.0)) for i in range(r) for j in range(i + 1, r)}
    psi_3 = {(0, 1, 2): 1.15, (1, 3, 4): -0.85}
    h_1 = rng.uniform(-0.7, 0.7, size=r)

    exact = simulate_as_ifpp_exact(
        v_mat,
        w_act,
        q_act,
        k,
        phi_2body=phi_2,
        psi_3body=psi_3,
        h_1body=h_1,
        duplicate_pairs=dup_pairs,
    )
    assert abs(exact.state_norm - 1.0) < 1e-13
    assert exact.duplicate_prob < 1e-30

    for native_rzz in (False, True):
        circ, q_list = compile_as_ifpp_to_cirq(
            v_mat,
            w_act,
            q_act,
            k,
            phi_2body=phi_2,
            psi_3body=psi_3,
            h_1body=h_1,
            native_rzz=native_rzz,
            measure=False,
        )
        amps_cirq, probs_cirq = extract_dicke_probs_from_cirq(circ, q_list, k)
        assert float(np.max(np.abs(exact.probabilities - probs_cirq))) < 1e-13
        overlap = abs(np.vdot(exact.amplitudes, amps_cirq))
        assert abs(overlap - 1.0) < 1e-13


def test_as_ifpp_near_duplicate_feature_subspace_suppression() -> None:
    rng = np.random.default_rng(19)
    base = rng.normal(size=(5, 8))
    eps = 1e-3
    dup_row = base[0] + eps * rng.normal(size=8)
    feats = np.vstack([base, dup_row[None, :]])
    v_mat = build_active_subspace_unitary_from_features(feats, active_rank=5)
    q_act, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    w_act, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    phi_2 = {(0, 1): 1.2, (2, 3): -0.9, (1, 4): 0.7}
    res = simulate_as_ifpp_exact(
        v_mat, w_act, q_act, k=3, phi_2body=phi_2, duplicate_pairs=((0, 5),)
    )
    assert abs(res.state_norm - 1.0) < 1e-13
    assert res.duplicate_prob < 1e-4


def test_naive_ifpp_bugs_and_theorem2_dual_rail_ghz_separation() -> None:
    th2 = verify_theorem2_separation(thetas=(0.3, 0.2, 0.1, 0.05), seed=42)
    assert th2["m6_k3_naive_wi_max_prob_diff_vs_dpp"] < 1e-14
    assert th2["m6_k3_naive_generic_w_max_dup_prob"] > 0.30
    assert th2["m6_k3_naive_generic_w_mean_dup_prob"] > 0.15
    assert th2["m6_k3_as_ifpp_max_dup_prob_50_trials"] < 1e-30
    assert th2["m6_k3_as_ifpp_dup_prob"] < 1e-30
    assert abs(th2["m6_k3_as_ifpp_unitary_norm"] - 1.0) < 1e-13
    assert th2["m6_k3_as_ifpp_cirq_vs_dicke_max_diff"] < 1e-13

    sweep = {row["theta"]: row for row in th2["dual_rail_ghz_m7_k3_sweep"]}
    for th, row in sweep.items():
        assert row["p_dup"] < 1e-30
        assert row["ratio_abs_err"] < 1e-10
        assert row["r3_over_max1_r2"] > 9.0
    assert sweep[0.05]["r3_over_max1_r2"] > 400.0


def test_theorem1_psd_ndpp_bounds_k33_and_p0_counterexample() -> None:
    th1 = verify_theorem1_psd_ndpp(
        n_random=10000,
        n_adversarial=60,
        delta_adv=0.2,
        epsilon_adv=0.0,
        seed=42,
    )
    assert th1["num_psd_violations"] == 0
    assert th1["max_psd_bound_gap"] <= 1e-9
    assert th1["max_psd_r3_over_max1_r2"] <= 9.0 + 1e-9
    assert th1["max_marginal_k_bound_gap"] <= 1e-9
    assert abs(th1["adversarial_max_det"] - 1.064) < 1e-4
    assert th1["k33_exhaustive_512_max_pfaffian"] == 4
    assert th1["k33_hafnian"] == 6

    p0_by_s = {row["s"]: row for row in th1["p0_non_psd_counterexamples"]}
    for row in p0_by_s.values():
        assert row["min_all_15_minors"] >= -1e-12
        assert abs(row["det_dup_03"]) < 1e-12
        assert abs(row["max_pairwise_r2"] - 1.0) < 1e-12
    assert p0_by_s[20.0]["min_sym_eigenvalue"] < 0.0
    assert abs(p0_by_s[20.0]["triadic_r3"] - 64001.0) < 1e-6
    assert p0_by_s[20.0]["marginal_k_r3_alpha_1e4"] > 60000.0


def test_live_willow_pink_and_ibm_kingston_break_9x_under_noise() -> None:
    willow_q = find_willow_7q_t_layout()
    circ_w, q_w = build_dual_rail_ghz_as_ifpp(0.20, qubits=willow_q, measure=True)
    out_w = run_on_willow_pink_qvm(circ_w, q_w, num_shots=4096, seed=42, cpu_threads=4)
    assert out_w.validate_circuit_passed
    assert out_w.routed_swaps == 0
    assert out_w.compiled_cz_gates == 14
    ev_w = evaluate_dual_rail_samples(out_w.raw_samples, k=3)
    assert ev_w["survival_rate"] > 0.80
    assert ev_w["raw"]["r3_over_max1_r2"] > 9.0
    assert ev_w["postselected"]["r3_over_max1_r2"] > 12.0
    assert ev_w["postselected"]["p_dup"] < 0.01

    k_graph = build_ibm_kingston_heavy_hex_graph()
    assert len(k_graph.nodes()) == 156
    assert max(dict(k_graph.degree()).values()) == 3
    kingston_q = find_kingston_7q_t_layout(k_graph)
    circ_k, q_k = build_dual_rail_ghz_as_ifpp(0.20, qubits=kingston_q, measure=True)
    out_k = run_on_ibm_kingston_sim(
        circ_k, q_k, num_shots=4096, seed=42, cpu_threads=4, kingston_graph=k_graph
    )
    assert out_k.validate_circuit_passed
    assert out_k.routed_swaps == 0
    ev_k = evaluate_dual_rail_samples(out_k.raw_samples, k=3)
    assert ev_k["survival_rate"] > 0.85
    assert ev_k["raw"]["r3_over_max1_r2"] > 9.0
    assert ev_k["postselected"]["r3_over_max1_r2"] > 15.0
    assert ev_k["postselected"]["p_dup"] < 0.01


def test_hardware_native_as_ifpp_training_and_circuit_equivalence() -> None:
    inst = make_triadic_catalog_instance(num_modes=8, k=3, seed=0)
    assert inst.max_active_overlap <= 0.200001

    boltz = exact_classical_boltzmann(inst, num_samples=500, seed=0)
    assert float(np.max(np.abs(boltz["probs"] - inst.target_probs))) < 1e-14
    assert boltz["total_ms"] >= 0.0

    kdpp = train_symmetric_kdpp(inst, num_restarts=4, max_iter=250, seed=0)
    ndpp = train_gartrell_psd_ndpp(inst, num_restarts=6, max_iter=300, seed=0)
    ifpp = train_as_ifpp(inst, n_int_layers=1, w_sublayers=3, num_restarts=4, max_iter=300, seed=0)

    ev_kdpp = evaluate_distribution_metrics(kdpp["probs"], inst)
    ev_ndpp = evaluate_distribution_metrics(ndpp["probs"], inst)
    ev_ifpp = evaluate_distribution_metrics(ifpp["probs"], inst)

    assert ev_ifpp["p_dup"] < 1e-30
    assert ev_ifpp["kl"] < ev_ndpp["kl"]
    assert ev_ifpp["kl"] < ev_kdpp["kl"]
    assert ev_ifpp["tvd"] < ev_ndpp["tvd"]
    assert ev_ifpp["mean_r3"] > ev_ndpp["mean_r3"]

    _, p_full_exact = evaluate_hardware_native_as_ifpp_exact(ifpp["params"])
    assert float(np.max(np.abs(p_full_exact - ifpp["probs"]))) < 1e-13

    for native_rzz in (False, True):
        circ, q_ord = build_hardware_native_as_ifpp_circuit(
            ifpp["params"], native_rzz=native_rzz, measure=False
        )
        _, probs_cirq = extract_dicke_probs_from_cirq(circ, q_ord, k=3)
        assert float(np.max(np.abs(probs_cirq - ifpp["probs"]))) < 1e-13

    willow_dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    w_snake = find_1d_snake_path(willow_dev.metadata.nx_graph, 8)
    w_circ, w_q = build_hardware_native_as_ifpp_circuit(
        ifpp["params"], snake_qubits=w_snake, native_rzz=False, measure=True
    )
    w_out = run_on_willow_pink_qvm(w_circ, w_q, num_shots=2048, seed=7, cpu_threads=4)
    assert w_out.validate_circuit_passed
    assert w_out.routed_swaps == 0
    w_probs, w_surv, _ = samples_to_k_subset_distribution(w_out.raw_samples, 8, 3)
    assert w_surv > 0.65
    ev_w = evaluate_distribution_metrics(w_probs, inst)
    assert ev_w["tvd"] < ev_kdpp["tvd"]

    k_graph = build_ibm_kingston_heavy_hex_graph()
    k_snake = find_1d_snake_path(k_graph, 8)
    k_circ, k_q = build_hardware_native_as_ifpp_circuit(
        ifpp["params"], snake_qubits=k_snake, native_rzz=True, measure=True
    )
    k_out = run_on_ibm_kingston_sim(
        k_circ, k_q, num_shots=2048, seed=7, cpu_threads=4, kingston_graph=k_graph
    )
    assert k_out.validate_circuit_passed
    assert k_out.routed_swaps == 0
    assert k_out.compiled_rzz_gates == 6
    k_probs, k_surv, _ = samples_to_k_subset_distribution(k_out.raw_samples, 8, 3)
    assert k_surv > 0.70
    ev_k = evaluate_distribution_metrics(k_probs, inst)
    assert ev_k["tvd"] < ev_ndpp["tvd"]


def test_resource_scaling_frontier_zero_swaps_to_m32() -> None:
    rows = compute_resource_scaling_frontier(
        configs=((8, 3, 1), (16, 4, 2), (32, 6, 2)),
        seed=42,
    )
    assert len(rows) == 3
    for row in rows:
        assert row["willow_routed_swaps"] == 0
        assert row["willow_validate_passed"] is True
        assert row["kingston_routed_swaps"] == 0
        assert row["kingston_rzz_gates"] == row["magic_rank_t"]
    assert rows[0]["classical_tractable_heo_t_lt_30"] is True
    assert rows[2]["quantum_crossover_regime"] is True


def test_analytic_adjoint_gradients_match_finite_differences() -> None:
    from qbridge_v2.ifpp import (
        _as_ifpp_kl_and_grad,
        _build_dicke_givens_maps,
        _k_dpp_kl_and_grad_l,
        build_1d_snake_flo_schedule,
    )

    inst = make_triadic_catalog_instance(num_modes=8, k=3, seed=3)
    m = inst.num_modes
    sub_arr = np.asarray(inst.subsets, dtype=np.int64)
    p_np = inst.target_probs
    ent_t = float(-np.sum(p_np[p_np > 0] * np.log(p_np[p_np > 0])))
    rng = np.random.default_rng(123)
    v_mat = rng.normal(scale=0.5, size=(m, m))
    b_mat = rng.normal(scale=0.5, size=(m, 4))
    c_mat = rng.normal(scale=0.5, size=(m, 4))
    l_mat = v_mat @ v_mat.T + b_mat @ c_mat.T - c_mat @ b_mat.T + 1e-3 * np.eye(m)
    kl0, grad_l, _ = _k_dpp_kl_and_grad_l(l_mat, sub_arr, p_np, ent_t)
    eps = 1e-6
    for i, j in ((0, 0), (0, 3), (2, 5), (4, 1)):
        lp = l_mat.copy()
        lm = l_mat.copy()
        lp[i, j] += eps
        lm[i, j] -= eps
        klp, _, _ = _k_dpp_kl_and_grad_l(lp, sub_arr, p_np, ent_t)
        klm, _, _ = _k_dpp_kl_and_grad_l(lm, sub_arr, p_np, ent_t)
        fd = (klp - klm) / (2.0 * eps)
        assert abs(fd - grad_l[i, j]) < 1e-6

    r = inst.active_modes
    states, idx_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(r, 3)
    dup_map = {b: a for a, b in inst.duplicate_pairs}
    p_act = np.zeros(len(states), dtype=np.float64)
    for idx, s in enumerate(inst.subsets):
        if any(a in s and b in s for a, b in inst.duplicate_pairs):
            continue
        canon = tuple(sorted(dup_map.get(x, x) for x in s))
        p_act[idx_map[canon]] += float(inst.target_probs[idx])
    ent_a = float(-np.sum(p_act[p_act > 0] * np.log(p_act[p_act > 0])))
    flo = build_1d_snake_flo_schedule(r, 3, 1, 2, 2)
    tg = sum(len(l) for l in flo)
    init_idx = idx_map[(0, 1, 2)]
    x = rng.normal(scale=0.5, size=2 * tg + 2 * r + (r - 1))
    _, grad_x, _ = _as_ifpp_kl_and_grad(
        x, r, 1, flo, tg, init_idx, pair_maps, occ, adj_occ, p_act, ent_a
    )
    for idx_check in (0, tg - 1, tg, 2 * tg + 2, len(x) - 1):
        xp = x.copy()
        xm = x.copy()
        xp[idx_check] += eps
        xm[idx_check] -= eps
        kp, _, _ = _as_ifpp_kl_and_grad(
            xp, r, 1, flo, tg, init_idx, pair_maps, occ, adj_occ, p_act, ent_a
        )
        km, _, _ = _as_ifpp_kl_and_grad(
            xm, r, 1, flo, tg, init_idx, pair_maps, occ, adj_occ, p_act, ent_a
        )
        fd = (kp - km) / (2.0 * eps)
        assert abs(fd - grad_x[idx_check]) < 1e-6
