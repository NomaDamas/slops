import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import cirq
import cirq_google
import numpy as np
import qsimcirq
from scipy.linalg import expm

from qbridge.baselines import (
    solve_1swap_local_search,
    solve_exact_cpsat,
    solve_greedy_mmr,
    solve_simulated_annealing,
    solve_swap_simulated_annealing,
    solve_tabu_search,
    solve_topk,
)
from qbridge.circuits import (
    QBridgeCircuitSpec,
    build_2d_grid_mixer_coloring,
    build_chiral_fsim_block,
    build_full_dicke_prep_circuit,
    build_penalty_qubo_x_qaoa_circuit,
    build_qbridge_circuit,
    build_stratified_w_prep_circuit,
    build_three_body_zzz_gadget,
    initial_adiabatic_cd_params,
    optimize_penalty_qubo_parameters,
    optimize_qbridge_parameters,
    partition_adversarial_same_bucket,
    partition_bridge_aware_buckets,
    run_dicke_falqon_schedule,
)
from qbridge.hamiltonian import (
    MHMFInstance,
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    make_bridge_trap_2hop,
    make_random_frustrated_instance,
    make_synergy_cliff_3hop,
    to_penalty_qubo,
    to_quadratized_qubo,
)
from qbridge.qvm_runner import (
    evaluate_sampled_bitstrings,
    place_bridge_aware_2d_grid,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
NUM_SHOTS = 1024
SEEDS = list(range(10))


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
    return obj


def _csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "inf" if math.isinf(val) else "nan"
    return val


def _up_to_global_phase_error(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    overlap = np.vdot(mat_a.ravel(), mat_b.ravel())
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(mat_a - mat_b))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(mat_a - phase.conjugate() * mat_b))


def _state_infidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    return float(abs(abs(complex(np.vdot(psi_a, psi_b))) - 1.0))


def run_identity_verifications() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    q0 = cirq.LineQubit(0)
    n_op = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    rng = np.random.default_rng(7)
    max_rz_err = 0.0
    for _ in range(25):
        gamma = float(rng.uniform(-2.5, 2.5))
        r_val = float(rng.uniform(-2.0, 2.0))
        u_exact = expm(1j * gamma * r_val * n_op)
        u_pos = cirq.unitary(cirq.rz(+gamma * r_val).on(q0))
        max_rz_err = max(max_rz_err, _up_to_global_phase_error(u_exact, u_pos))
    records.append(
        {
            "identity": "single_qubit_rz_positive_sign",
            "trials_or_config": "25 random (gamma, r)",
            "max_error": max_rz_err,
            "passed": max_rz_err < 1e-14,
            "notes": "exp(+i*gamma*r*n) == Rz(+gamma*r) up to global phase",
        }
    )

    q0, q1 = cirq.LineQubit.range(2)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    h_xy = 0.5 * (np.kron(sx, sx) + np.kron(sy, sy))
    h_chiral = 0.5 * (np.kron(sx, sy) - np.kron(sy, sx))
    n_nn = np.kron(n_op, n_op)
    rng_fsim = np.random.default_rng(11)
    max_fsim_err = 0.0
    for _ in range(50):
        beta = float(rng_fsim.uniform(-3.0, 3.0))
        alpha = float(rng_fsim.uniform(-3.0, 3.0))
        phi = float(rng_fsim.uniform(-3.0, 3.0))
        u_exact = expm(-1j * (beta * h_xy + alpha * h_chiral + phi * n_nn))
        u_circ = cirq.unitary(cirq.Circuit(build_chiral_fsim_block(q0, q1, beta, alpha, phi)))
        max_fsim_err = max(max_fsim_err, float(np.linalg.norm(u_exact - u_circ)))
    records.append(
        {
            "identity": "chiral_cd_fsim_fusion",
            "trials_or_config": "50 random (beta, alpha, phi)",
            "max_error": max_fsim_err,
            "passed": max_fsim_err < 1e-14,
            "notes": "Exact 1-FSim + virtual Rz fusion of XY + Chiral CD + ZZ",
        }
    )

    qs3 = cirq.LineQubit.range(3)
    n_diag3 = np.zeros(8, dtype=np.float64)
    n_diag3[7] = 1.0
    rng_3b = np.random.default_rng(19)
    max_3b_err = 0.0
    for _ in range(25):
        gamma = float(rng_3b.uniform(-2.0, 2.0))
        t_val = float(rng_3b.uniform(-2.0, 2.0))
        u_exact = np.diag(np.exp(1j * gamma * t_val * n_diag3))
        ops: list[cirq.Operation] = []
        for idx in range(3):
            ops.append(cirq.rz(+gamma * (-0.25 * t_val)).on(qs3[idx]))
        for u, v in ((0, 1), (0, 2), (1, 2)):
            ops.append(cirq.CZPowGate(exponent=(gamma * 0.5 * t_val) / math.pi).on(qs3[u], qs3[v]))
        ops.extend(build_three_body_zzz_gadget(qs3[0], qs3[1], qs3[2], gamma, t_val))
        u_circ = cirq.unitary(cirq.Circuit(ops))
        max_3b_err = max(max_3b_err, _up_to_global_phase_error(u_exact, u_circ))
    records.append(
        {
            "identity": "three_hop_folding_4cnot_zzz",
            "trials_or_config": "25 random (gamma, T)",
            "max_error": max_3b_err,
            "passed": max_3b_err < 1e-14,
            "notes": "Ancilla-free exact 3-body folding + 4-CNOT ZZZ ladder",
        }
    )

    max_fd_err = 0.0
    rng_fd = np.random.default_rng(23)
    for _ in range(10):
        t_pos = float(rng_fd.uniform(0.2, 3.0))
        inst_3 = MHMFInstance(
            instance_id="fd_check",
            num_candidates=3,
            budget_k=3,
            relevance=np.zeros(3, dtype=np.float64),
            bridge_synergy=np.zeros((3, 3), dtype=np.float64),
            redundancy=np.zeros((3, 3), dtype=np.float64),
            triples=((0, 1, 2, t_pos),),
            lambda_syn=0.0,
            lambda_red=0.0,
            lambda_3=1.0,
        )
        q_aug, pen = to_quadratized_qubo(inst_3, penalty_multiplier=1.25)
        for x0 in (0, 1):
            for x1 in (0, 1):
                for x2 in (0, 1):
                    target = -t_pos * float(x0 * x1 * x2) + pen * float((x0 + x1 + x2 - 3) ** 2)
                    best_q = min(
                        float(
                            np.array([x0, x1, x2, z], dtype=np.float64)
                            @ q_aug
                            @ np.array([x0, x1, x2, z], dtype=np.float64)
                        )
                        + pen * 9.0
                        for z in (0, 1)
                    )
                    max_fd_err = max(max_fd_err, abs(target - best_q))
    records.append(
        {
            "identity": "freedman_drineas_cubic_qubo",
            "trials_or_config": "10 random T>0 over all 8 assignments",
            "max_error": max_fd_err,
            "passed": max_fd_err < 1e-12,
            "notes": "Zero-inflation attractive cubic quadratization for classical SA/Tabu",
        }
    )

    sim_c128 = cirq.Simulator(dtype=np.complex128)
    max_w_err = 0.0
    w_gate_counts: list[str] = []
    for size in (2, 3, 4, 5, 6):
        qubits = cirq.LineQubit.range(size)
        chain_tree = {i: ([i + 1] if i + 1 < size else []) for i in range(size)}
        star_tree = {0: list(range(1, size)), **{i: [] for i in range(1, size)}}
        target = np.zeros(1 << size, dtype=np.complex128)
        for idx in range(size):
            target[1 << (size - 1 - idx)] = 1.0 / math.sqrt(float(size))
        for tree in (chain_tree, star_tree):
            circ = build_stratified_w_prep_circuit(qubits, (tuple(range(size)),), (tree,))
            two_q = sum(1 for op in circ.all_operations() if len(op.qubits) == 2)
            sv = sim_c128.simulate(circ, qubit_order=qubits).final_state_vector
            max_w_err = max(max_w_err, _state_infidelity(sv, target))
        w_gate_counts.append(f"W{size}:{two_q}FSim")
    records.append(
        {
            "identity": "spanning_tree_w_state_prep",
            "trials_or_config": "m in {2,3,4,5,6} chain+star",
            "max_error": max_w_err,
            "passed": max_w_err < 1e-14,
            "notes": ", ".join(w_gate_counts),
        }
    )

    max_dicke_err = 0.0
    for m_q, k_b in ((4, 2), (6, 3), (8, 3)):
        qubits = cirq.LineQubit.range(m_q)
        circ = build_full_dicke_prep_circuit(qubits, k_b)
        sv = sim_c128.simulate(circ, qubit_order=qubits).final_state_vector
        sub = DickeSubspaceSimulator(m_q, k_b)
        proj = sub.project_full_statevector(sv)
        max_dicke_err = max(max_dicke_err, _state_infidelity(proj, sub.initial_uniform_dicke_state()))
    records.append(
        {
            "identity": "full_dicke_bartschi_eidenbenz_prep",
            "trials_or_config": "(4,2), (6,3), (8,3)",
            "max_error": max_dicke_err,
            "passed": max_dicke_err < 1e-13,
            "notes": "Exact uniform |D_M^k> preparation verified against subspace basis",
        }
    )

    qsim = qsimcirq.QSimSimulator(qsim_options=qsimcirq.QSimOptions(cpu_threads=4))
    max_sub_cirq = 0.0
    max_sub_qsim = 0.0
    for m_q, k_b, use_triples in ((8, 2, False), (12, 3, True), (16, 4, True)):
        inst = (
            make_synergy_cliff_3hop(m_q, k_b, seed=17)
            if use_triples
            else make_bridge_trap_2hop(m_q, k_b, seed=17)
        )
        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        buckets = partition_bridge_aware_buckets(inst)
        ring_edges = [(i, (i + 1) % m_q) for i in range(m_q)]
        inter_c, intra_c = build_2d_grid_mixer_coloring(ring_edges, buckets, add_kk_quotient=True)
        long_e = tuple((u, v) for u, v, _ in folded.j_eff_edges[:2])
        pmode = "5p" if use_triples else "4p"
        spec = QBridgeCircuitSpec(
            num_qubits=m_q,
            budget_k=k_b,
            p_layers=2,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            long_range_cost_edges=long_e,
            use_chiral_cd=True,
            use_stratified_w=True,
            include_triples=use_triples,
            param_mode=pmode,
        )
        params = initial_adiabatic_cd_params(2, pmode)
        sub = DickeSubspaceSimulator(m_q, k_b)
        psi_sub = sub.simulate_qbridge(folded, params, spec)
        qubits = cirq.LineQubit.range(m_q)
        circ = build_qbridge_circuit(folded, qubits, params, spec, measure=False)
        psi_cirq = sub.project_full_statevector(
            sim_c128.simulate(circ, qubit_order=qubits).final_state_vector
        )
        psi_qsim = sub.project_full_statevector(
            qsim.simulate(circ, qubit_order=qubits).final_state_vector
        )
        max_sub_cirq = max(max_sub_cirq, _state_infidelity(psi_sub, psi_cirq))
        max_sub_qsim = max(max_sub_qsim, _state_infidelity(psi_sub, psi_qsim))
    records.append(
        {
            "identity": "dicke_subspace_vs_cirq_complex128",
            "trials_or_config": "(8,2) Trap1, (12,3) Trap2, (16,4) Trap2",
            "max_error": max_sub_cirq,
            "passed": max_sub_cirq < 1e-12,
            "notes": f"qsimcirq float32 max infidelity={max_sub_qsim:.3e}",
        }
    )

    return records


def _eval_dicke_state_metrics(
    sim: DickeSubspaceSimulator,
    state: np.ndarray,
    instance: MHMFInstance,
    opt_val: float,
    shot_seed: int,
) -> dict[str, float]:
    dist = sim.distribution_metrics(state, instance, opt_val)
    samples = sim.sample_bitstrings(state, num_shots=NUM_SHOTS, seed=shot_seed)
    shot_m = evaluate_sampled_bitstrings(samples, instance, opt_val)
    p_raw = float(dist["optimal_hit_probability"])
    return {
        "feasible_rate": 1.0,
        "rho_raw": float(dist["approx_ratio"]),
        "rho_post": float(dist["approx_ratio"]),
        "cvar_020_ratio": float(dist["cvar_020_approx_ratio"]),
        "p_raw_opt": p_raw,
        "p_post_opt": p_raw,
        "tts_99": float(dist["tts_99_shots"]),
        "best_shot_ratio": float(shot_m["best_of_shots_approx_ratio"]),
        "best_shot_is_opt": 1.0 if float(shot_m["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6 else 0.0,
    }


def _eval_penalty_qubo_exact(
    instance: MHMFInstance,
    opt_val: float,
    p_layers: int,
    seed: int,
) -> dict[str, float]:
    t0 = time.perf_counter()
    q_mat, _ = to_penalty_qubo(instance, penalty_multiplier=1.25)
    opt = optimize_penalty_qubo_parameters(
        instance=instance,
        qubo_matrix=q_mat,
        p_layers=p_layers,
        objective_mode="cvar",
        cvar_alpha=0.20,
        num_restarts=4,
        maxiter=120,
        seed=seed,
    )
    m = instance.num_candidates
    qubits = cirq.LineQubit.range(m)
    circ = build_penalty_qubo_x_qaoa_circuit(q_mat, qubits, opt.best_params, p_layers=p_layers, measure=False)
    sv = cirq.Simulator(dtype=np.complex128).simulate(circ, qubit_order=qubits).final_state_vector
    probs = np.abs(sv) ** 2
    probs = probs / float(np.sum(probs))

    dim = 1 << m
    indices = np.arange(dim, dtype=np.uint32)
    shifts = np.arange(m - 1, -1, -1, dtype=np.uint32)
    bits = ((indices[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    feas_mask = np.sum(bits, axis=1) == int(instance.budget_k)

    feasible_rate = float(np.sum(probs[feas_mask]))
    raw_obj = np.zeros(dim, dtype=np.float64)
    feas_scores = evaluate_batch_objectives(instance, bits[feas_mask])
    raw_obj[feas_mask] = feas_scores

    denom = float(opt_val) if abs(float(opt_val)) > 1e-12 else 1.0
    raw_mean = float(np.dot(probs, raw_obj))
    post_mean = (
        float(np.dot(probs[feas_mask], feas_scores)) / feasible_rate
        if feasible_rate > 1e-15
        else 0.0
    )
    opt_mask_feas = feas_scores >= float(opt_val) - 1e-9
    p_raw_opt = float(np.sum(probs[feas_mask][opt_mask_feas]))
    p_post_opt = p_raw_opt / feasible_rate if feasible_rate > 1e-15 else 0.0
    if p_raw_opt >= 1.0 - 1e-15:
        tts_99 = 1.0
    elif p_raw_opt > 0.0:
        tts_99 = float(math.ceil(math.log(0.01) / math.log(1.0 - p_raw_opt)))
    else:
        tts_99 = float("inf")

    sorted_desc = np.argsort(raw_obj)[::-1]
    p_sorted = probs[sorted_desc]
    cum = np.cumsum(p_sorted)
    alpha = 0.20
    cut = int(np.searchsorted(cum, alpha, side="left"))
    if cut >= dim:
        cvar_val = raw_mean
    else:
        prev_mass = float(cum[cut - 1]) if cut > 0 else 0.0
        head_sum = float(np.dot(p_sorted[:cut], raw_obj[sorted_desc[:cut]])) if cut > 0 else 0.0
        cvar_val = (head_sum + (alpha - prev_mass) * float(raw_obj[sorted_desc[cut]])) / alpha

    rng = np.random.default_rng(10000 + seed)
    chosen = rng.choice(dim, size=NUM_SHOTS, p=probs)
    shot_m = evaluate_sampled_bitstrings(bits[chosen], instance, opt_val)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "feasible_rate": feasible_rate,
        "rho_raw": raw_mean / denom,
        "rho_post": post_mean / denom,
        "cvar_020_ratio": cvar_val / denom,
        "p_raw_opt": p_raw_opt,
        "p_post_opt": p_post_opt,
        "tts_99": tts_99,
        "best_shot_ratio": float(shot_m["best_of_shots_approx_ratio"]),
        "best_shot_is_opt": 1.0 if float(shot_m["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6 else 0.0,
        "wall_time_ms": elapsed_ms,
    }


def _classical_row(
    benchmark: str,
    m_qubits: int,
    budget_k: int,
    seed: int,
    solver_name: str,
    opt_val: float,
    res_obj: float,
    res_ratio: float,
    res_opt: bool,
    wall_ms: float,
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "num_candidates": m_qubits,
        "budget_k": budget_k,
        "seed": seed,
        "solver": solver_name,
        "solver_type": "classical",
        "optimal_objective": opt_val,
        "feasible_rate": 1.0,
        "rho_raw": float(res_ratio),
        "rho_post": float(res_ratio),
        "cvar_020_ratio": float(res_ratio),
        "p_raw_opt": 1.0 if res_opt else 0.0,
        "p_post_opt": 1.0 if res_opt else 0.0,
        "tts_99": 1.0 if res_opt else float("inf"),
        "best_shot_ratio": float(res_ratio),
        "best_shot_is_opt": 1.0 if res_opt else 0.0,
        "wall_time_ms": float(wall_ms),
        "qubo_formulation": "freedman_drineas_quadratized" if solver_name in ("penalty_sa_dwave", "tabu_dwave") else "native_mhmf",
    }


def _quantum_row(
    benchmark: str,
    m_qubits: int,
    budget_k: int,
    seed: int,
    solver_name: str,
    opt_val: float,
    metrics: dict[str, float],
    wall_ms: float,
    qubo_formulation: str = "dicke_subspace_folded",
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "num_candidates": m_qubits,
        "budget_k": budget_k,
        "seed": seed,
        "solver": solver_name,
        "solver_type": "quantum",
        "optimal_objective": opt_val,
        "feasible_rate": float(metrics["feasible_rate"]),
        "rho_raw": float(metrics["rho_raw"]),
        "rho_post": float(metrics["rho_post"]),
        "cvar_020_ratio": float(metrics["cvar_020_ratio"]),
        "p_raw_opt": float(metrics["p_raw_opt"]),
        "p_post_opt": float(metrics["p_post_opt"]),
        "tts_99": float(metrics["tts_99"]),
        "best_shot_ratio": float(metrics["best_shot_ratio"]),
        "best_shot_is_opt": float(metrics["best_shot_is_opt"]),
        "wall_time_ms": float(wall_ms),
        "qubo_formulation": qubo_formulation,
    }


def _make_benchmark_instances() -> list[tuple[str, int, int, list[tuple[int, MHMFInstance]]]]:
    suites: list[tuple[str, int, int, list[tuple[int, MHMFInstance]]]] = []
    configs = [
        ("trap1_2hop_M8_k2", 8, 2, "trap1"),
        ("trap1_2hop_M12_k3", 12, 3, "trap1"),
        ("trap1_2hop_M16_k4", 16, 4, "trap1"),
        ("trap2_3hop_M12_k3", 12, 3, "trap2"),
        ("trap2_3hop_M16_k4", 16, 4, "trap2"),
        ("frustrated_M12_k3", 12, 3, "frust"),
        ("frustrated_M16_k4", 16, 4, "frust"),
    ]
    for name, m_q, k_b, kind in configs:
        insts: list[tuple[int, MHMFInstance]] = []
        for seed in SEEDS:
            if kind == "trap1":
                inst = make_bridge_trap_2hop(m_q, k_b, seed=seed)
            elif kind == "trap2":
                inst = make_synergy_cliff_3hop(m_q, k_b, seed=seed)
            else:
                inst = make_random_frustrated_instance(
                    num_candidates=m_q,
                    budget_k=k_b,
                    degree=4,
                    frustration_ratio=0.45,
                    num_triples=k_b,
                    seed=seed,
                )
            insts.append((seed, inst))
        suites.append((name, m_q, k_b, insts))
    return suites


def _aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        key = (str(row["benchmark"]), str(row["solver"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    summary: list[dict[str, Any]] = []
    for bench, solver in order:
        grp = grouped[(bench, solver)]
        tts_vals = [float(r["tts_99"]) for r in grp]
        finite_tts = [v for v in tts_vals if math.isfinite(v)]
        summary.append(
            {
                "benchmark": bench,
                "num_candidates": int(grp[0]["num_candidates"]),
                "budget_k": int(grp[0]["budget_k"]),
                "solver": solver,
                "solver_type": str(grp[0]["solver_type"]),
                "num_seeds": len(grp),
                "feasible_rate_mean": float(np.mean([r["feasible_rate"] for r in grp])),
                "rho_raw_mean": float(np.mean([r["rho_raw"] for r in grp])),
                "rho_raw_std": float(np.std([r["rho_raw"] for r in grp])),
                "rho_post_mean": float(np.mean([r["rho_post"] for r in grp])),
                "cvar_020_ratio_mean": float(np.mean([r["cvar_020_ratio"] for r in grp])),
                "p_raw_opt_mean": float(np.mean([r["p_raw_opt"] for r in grp])),
                "p_post_opt_mean": float(np.mean([r["p_post_opt"] for r in grp])),
                "tts_99_median": float(np.median(finite_tts)) if finite_tts else float("inf"),
                "tts_99_finite_mean": float(np.mean(finite_tts)) if finite_tts else float("inf"),
                "tts_99_finite_count": len(finite_tts),
                "best_shot_ratio_mean": float(np.mean([r["best_shot_ratio"] for r in grp])),
                "best_shot_opt_rate": float(np.mean([r["best_shot_is_opt"] for r in grp])),
                "wall_time_ms_mean": float(np.mean([r["wall_time_ms"] for r in grp])),
                "qubo_formulation": str(grp[0]["qubo_formulation"]),
            }
        )
    return summary


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Exp 1 Part A: Exact Unitary Identity Verifications...", flush=True)
    identity_table = run_identity_verifications()
    for item in identity_table:
        print(
            f"  [IDENTITY] {item['identity']}: max_err={item['max_error']:.3e} passed={item['passed']}",
            flush=True,
        )

    dev_willow = cirq_google.engine.create_device_from_processor_id("willow_pink")
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator] = {}
    all_rows: list[dict[str, Any]] = []

    suites = _make_benchmark_instances()
    for bench_name, m_q, k_b, inst_list in suites:
        t_bench = time.perf_counter()
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sim = sim_cache[(m_q, k_b)]

        restarts_q = 4 if m_q <= 12 else 3
        maxiter_q = 160 if m_q <= 12 else 120

        print(
            f"\nRunning Exp 1 Benchmark: {bench_name} (M={m_q}, k={k_b}, dim={sim.dim}, {len(inst_list)} seeds)",
            flush=True,
        )

        for seed, inst in inst_list:
            cpsat = solve_exact_cpsat(inst)
            sub_energies = evaluate_batch_objectives(inst, sim.basis_bitstrings)
            exact_sub_opt = float(np.max(sub_energies))
            opt_val = max(float(cpsat.objective_value), exact_sub_opt)

            tk = solve_topk(inst, optimal_value=opt_val)
            mmr = solve_greedy_mmr(inst, optimal_value=opt_val)
            swap1_tk = solve_1swap_local_search(
                inst,
                num_restarts=1,
                seed=seed,
                optimal_value=opt_val,
                initial_bitstring=tk.selected_bitstring,
            )
            swap1_10x = solve_1swap_local_search(
                inst,
                num_restarts=10,
                seed=seed,
                optimal_value=opt_val,
            )
            swap_sa = solve_swap_simulated_annealing(
                inst,
                num_reads=256,
                num_sweeps=1000,
                seed=seed,
                optimal_value=opt_val,
            )
            pen_sa = solve_simulated_annealing(
                inst,
                num_reads=256,
                num_sweeps=1000,
                seed=seed,
                optimal_value=opt_val,
            )
            tabu = solve_tabu_search(
                inst,
                num_reads=64,
                seed=seed,
                optimal_value=opt_val,
            )

            for s_name, s_res in (
                ("top_k", tk),
                ("greedy_mmr", mmr),
                ("1swap_topk_init", swap1_tk),
                ("1swap_10x_random", swap1_10x),
                ("swap_sa", swap_sa),
                ("penalty_sa_dwave", pen_sa),
                ("tabu_dwave", tabu),
                ("cpsat_exact", cpsat),
            ):
                all_rows.append(
                    _classical_row(
                        bench_name,
                        m_q,
                        k_b,
                        seed,
                        s_name,
                        opt_val,
                        s_res.objective_value,
                        s_res.approx_ratio,
                        s_res.is_optimal,
                        s_res.wall_time_ms,
                    )
                )

            folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
            has_triples = len(folded.triples_zzz) > 0
            pmode_full = "5p" if has_triples else "4p"

            buckets_ba = partition_bridge_aware_buckets(inst)
            _, _, pe_ba = place_bridge_aware_2d_grid(dev_willow, inst, buckets_ba)
            inter_ba, intra_ba = build_2d_grid_mixer_coloring(pe_ba, buckets_ba)
            pe_ba_set = {(min(u, v), max(u, v)) for u, v in pe_ba}
            missing_ba = tuple(
                (u, v) for u, v, _ in folded.j_eff_edges if (min(u, v), max(u, v)) not in pe_ba_set
            )

            for p_l in (1, 2, 3):
                t0 = time.perf_counter()
                spec = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=p_l,
                    buckets=buckets_ba,
                    inter_edge_colors=inter_ba,
                    intra_edge_colors=intra_ba,
                    long_range_cost_edges=missing_ba,
                    use_chiral_cd=True,
                    use_stratified_w=True,
                    include_triples=has_triples,
                    param_mode=pmode_full,
                )
                opt_res = optimize_qbridge_parameters(
                    inst,
                    folded,
                    spec,
                    objective_mode="cvar",
                    cvar_alpha=0.20,
                    num_restarts=restarts_q,
                    maxiter=maxiter_q,
                    seed=seed,
                )
                state = sim.simulate_qbridge(folded, opt_res.best_params, spec)
                metrics = _eval_dicke_state_metrics(sim, state, inst, opt_val, 1000 + 100 * p_l + seed)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                all_rows.append(
                    _quantum_row(
                        bench_name, m_q, k_b, seed, f"qbridge_p{p_l}", opt_val, metrics, wall_ms
                    )
                )

            buckets_adv = partition_adversarial_same_bucket(inst)
            _, _, pe_adv = place_bridge_aware_2d_grid(dev_willow, inst, buckets_adv)
            inter_adv, intra_adv = build_2d_grid_mixer_coloring(pe_adv, buckets_adv)
            pe_adv_set = {(min(u, v), max(u, v)) for u, v in pe_adv}
            missing_adv = tuple(
                (u, v) for u, v, _ in folded.j_eff_edges if (min(u, v), max(u, v)) not in pe_adv_set
            )
            for p_l in (2, 3):
                t0 = time.perf_counter()
                spec_adv = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=p_l,
                    buckets=buckets_adv,
                    inter_edge_colors=inter_adv,
                    intra_edge_colors=intra_adv,
                    long_range_cost_edges=missing_adv,
                    use_chiral_cd=True,
                    use_stratified_w=True,
                    include_triples=has_triples,
                    param_mode=pmode_full,
                )
                opt_adv = optimize_qbridge_parameters(
                    inst,
                    folded,
                    spec_adv,
                    objective_mode="cvar",
                    cvar_alpha=0.20,
                    num_restarts=restarts_q,
                    maxiter=maxiter_q,
                    seed=seed,
                )
                state_adv = sim.simulate_qbridge(folded, opt_adv.best_params, spec_adv)
                metrics_adv = _eval_dicke_state_metrics(
                    sim, state_adv, inst, opt_val, 2000 + 100 * p_l + seed
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                all_rows.append(
                    _quantum_row(
                        bench_name,
                        m_q,
                        k_b,
                        seed,
                        f"qbridge_adv_same_bucket_p{p_l}",
                        opt_val,
                        metrics_adv,
                        wall_ms,
                    )
                )

            t0 = time.perf_counter()
            spec_falqon = QBridgeCircuitSpec(
                num_qubits=m_q,
                budget_k=k_b,
                p_layers=4,
                buckets=buckets_ba,
                inter_edge_colors=inter_ba,
                intra_edge_colors=intra_ba,
                long_range_cost_edges=missing_ba,
                use_chiral_cd=False,
                use_stratified_w=True,
                include_triples=has_triples,
                param_mode="2p",
            )
            res_falqon = run_dicke_falqon_schedule(
                inst, folded, spec_falqon, num_layers=4, dt=0.12
            )
            state_falqon = sim.simulate_qbridge(folded, res_falqon.best_params, spec_falqon)
            metrics_falqon = _eval_dicke_state_metrics(
                sim, state_falqon, inst, opt_val, 3000 + seed
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            all_rows.append(
                _quantum_row(
                    bench_name,
                    m_q,
                    k_b,
                    seed,
                    "qbridge_dicke_falqon_p4",
                    opt_val,
                    metrics_falqon,
                    wall_ms,
                )
            )

            t0 = time.perf_counter()
            spec_lin = QBridgeCircuitSpec(
                num_qubits=m_q,
                budget_k=k_b,
                p_layers=2,
                buckets=buckets_ba,
                inter_edge_colors=inter_ba,
                intra_edge_colors=intra_ba,
                long_range_cost_edges=missing_ba,
                use_chiral_cd=True,
                use_stratified_w=True,
                include_triples=has_triples,
                param_mode="3p",
            )
            opt_lin = optimize_qbridge_parameters(
                inst,
                folded,
                spec_lin,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=restarts_q,
                maxiter=maxiter_q,
                seed=seed,
            )
            state_lin = sim.simulate_qbridge(folded, opt_lin.best_params, spec_lin)
            metrics_lin = _eval_dicke_state_metrics(sim, state_lin, inst, opt_val, 4000 + seed)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            all_rows.append(
                _quantum_row(
                    bench_name,
                    m_q,
                    k_b,
                    seed,
                    "ablation_linear_cd_3p_p2",
                    opt_val,
                    metrics_lin,
                    wall_ms,
                )
            )

            t0 = time.perf_counter()
            spec_sw = QBridgeCircuitSpec(
                num_qubits=m_q,
                budget_k=k_b,
                p_layers=2,
                buckets=buckets_ba,
                inter_edge_colors=inter_ba,
                intra_edge_colors=intra_ba,
                long_range_cost_edges=missing_ba,
                use_chiral_cd=False,
                use_stratified_w=True,
                include_triples=has_triples,
                param_mode="2p",
            )
            opt_sw = optimize_qbridge_parameters(
                inst,
                folded,
                spec_sw,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=restarts_q,
                maxiter=maxiter_q,
                seed=seed,
            )
            state_sw = sim.simulate_qbridge(folded, opt_sw.best_params, spec_sw)
            metrics_sw = _eval_dicke_state_metrics(sim, state_sw, inst, opt_val, 5000 + seed)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            all_rows.append(
                _quantum_row(
                    bench_name,
                    m_q,
                    k_b,
                    seed,
                    "ablation_stratified_w_xy_no_cd_p2",
                    opt_val,
                    metrics_sw,
                    wall_ms,
                )
            )

            t0 = time.perf_counter()
            spec_fd = QBridgeCircuitSpec(
                num_qubits=m_q,
                budget_k=k_b,
                p_layers=2,
                buckets=buckets_ba,
                inter_edge_colors=inter_ba,
                intra_edge_colors=intra_ba,
                long_range_cost_edges=(),
                use_chiral_cd=False,
                use_stratified_w=False,
                include_triples=has_triples,
                param_mode="2p",
            )
            opt_fd = optimize_qbridge_parameters(
                inst,
                folded,
                spec_fd,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=restarts_q,
                maxiter=maxiter_q,
                seed=seed,
            )
            state_fd = sim.simulate_qbridge(folded, opt_fd.best_params, spec_fd)
            metrics_fd = _eval_dicke_state_metrics(sim, state_fd, inst, opt_val, 6000 + seed)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            all_rows.append(
                _quantum_row(
                    bench_name,
                    m_q,
                    k_b,
                    seed,
                    "ablation_full_dicke_xy_no_cd_p2",
                    opt_val,
                    metrics_fd,
                    wall_ms,
                )
            )

            if m_q <= 12:
                qubo_metrics = _eval_penalty_qubo_exact(inst, opt_val, p_layers=2, seed=seed)
                all_rows.append(
                    _quantum_row(
                        bench_name,
                        m_q,
                        k_b,
                        seed,
                        "penalty_qubo_x_qaoa_p2",
                        opt_val,
                        qubo_metrics,
                        qubo_metrics["wall_time_ms"],
                        qubo_formulation="2-local_to_penalty_qubo_no_ancilla",
                    )
                )

            print(
                f"  done {bench_name} seed={seed} ({time.perf_counter() - t_bench:.1f}s elapsed)",
                flush=True,
            )

    summary_rows = _aggregate_summary(all_rows)
    total_sec = time.perf_counter() - t_all

    payload = {
        "experiment": "exp1_traps",
        "num_shots_raw_sampling": NUM_SHOTS,
        "seeds": SEEDS,
        "total_runtime_seconds": total_sec,
        "zero_polishing_enforced": True,
        "identity_verifications": identity_table,
        "summary": summary_rows,
        "per_seed_records": all_rows,
    }

    json_path = RESULTS_DIR / "exp1_traps.json"
    csv_path = RESULTS_DIR / "exp1_traps.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(payload), fh, indent=2, allow_nan=False)

    fieldnames = [
        "benchmark",
        "num_candidates",
        "budget_k",
        "solver",
        "solver_type",
        "num_seeds",
        "feasible_rate_mean",
        "rho_raw_mean",
        "rho_raw_std",
        "rho_post_mean",
        "cvar_020_ratio_mean",
        "p_raw_opt_mean",
        "p_post_opt_mean",
        "tts_99_median",
        "tts_99_finite_mean",
        "tts_99_finite_count",
        "best_shot_ratio_mean",
        "best_shot_opt_rate",
        "wall_time_ms_mean",
        "qubo_formulation",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s_row in summary_rows:
            writer.writerow({k: _csv_val(s_row[k]) for k in fieldnames})

    print(f"\nExp 1 complete in {total_sec:.1f}s -> {json_path} & {csv_path}", flush=True)


if __name__ == "__main__":
    main()
