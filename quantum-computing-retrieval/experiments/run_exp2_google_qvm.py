import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import cirq
import cirq_google
import networkx as nx
import numpy as np

from qbridge.baselines import solve_exact_cpsat
from qbridge.circuits import (
    QBridgeCircuitSpec,
    build_2d_grid_mixer_coloring,
    build_penalty_qubo_x_qaoa_circuit,
    build_qbridge_circuit,
    initial_adiabatic_cd_params,
    optimize_penalty_qubo_parameters,
    optimize_qbridge_parameters,
    partition_bridge_aware_buckets,
)
from qbridge.hamiltonian import (
    MHMFInstance,
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    make_bridge_trap_2hop,
    make_random_frustrated_instance,
    make_synergy_cliff_3hop,
    to_penalty_qubo,
)
from qbridge.qvm_runner import (
    QVMRunConfig,
    compile_for_google_processor,
    estimate_compiled_fidelity,
    place_bridge_aware_2d_grid,
    run_qvm_experiment,
    select_compact_grid_patch,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
NUM_SHOTS = 1024
CPU_THREADS = 4
SEEDS_MAIN = list(range(5))
SEEDS_M16 = list(range(3))
PROJECTED_FSIM_ERR = 0.0014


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


def _assert_processor_native_gates(compiled: cirq.Circuit, processor_id: str) -> None:
    for op in compiled.all_operations():
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate):
            if processor_id == "willow_pink":
                if not isinstance(op.gate, cirq.CZPowGate):
                    raise RuntimeError(f"Non-CZ 2Q gate on willow_pink: {op.gate}")
            elif processor_id == "weber":
                if not isinstance(op.gate, cirq.ISwapPowGate):
                    raise RuntimeError(f"Non-ISwapPowGate 2Q gate on weber: {op.gate}")


def _find_grid_snake_path(graph: nx.Graph, num_qubits: int) -> list[cirq.GridQubit] | None:
    patch = select_compact_grid_patch(graph, num_qubits)
    sub = graph.subgraph(patch)
    ordered = sorted(patch, key=lambda q: (q.row, q.col))
    rows: dict[int, list[cirq.GridQubit]] = {}
    for q in ordered:
        rows.setdefault(q.row, []).append(q)
    snake: list[cirq.GridQubit] = []
    for idx, r_key in enumerate(sorted(rows.keys())):
        row_nodes = rows[r_key]
        if idx % 2 == 1:
            row_nodes = list(reversed(row_nodes))
        snake.extend(row_nodes)
    if len(snake) == num_qubits and all(sub.has_edge(snake[i], snake[i + 1]) for i in range(num_qubits - 1)):
        return snake
    return None


def _build_harrigan_swap_network_circuit(
    qubits: list[cirq.GridQubit],
    p_layers: int,
) -> tuple[cirq.Circuit, int]:
    m = len(qubits)
    ops: list[cirq.Operation] = [cirq.H(q) for q in qubits]
    pair_count = 0
    for layer_idx in range(p_layers):
        gamma = 0.25 * (layer_idx + 1)
        beta = 0.35 / (layer_idx + 1)
        for q in qubits:
            ops.append(cirq.rz(0.3 * gamma).on(q))
        for step in range(m):
            start = step % 2
            for pos in range(start, m - 1, 2):
                ops.append(cirq.ZZPowGate(exponent=0.2 * gamma).on(qubits[pos], qubits[pos + 1]))
                ops.append(cirq.SWAP(qubits[pos], qubits[pos + 1]))
                pair_count += 1
        for q in qubits:
            ops.append(cirq.rx(2.0 * beta).on(q))
    ops.append(cirq.measure(*qubits, key="m"))
    return cirq.Circuit(ops), pair_count


def _count_logical_2q(circuit: cirq.Circuit) -> int:
    return sum(
        1
        for op in circuit.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )


def run_willow_105q_compilation_scaling() -> list[dict[str, Any]]:
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    graph = dev.metadata.nx_graph
    configs = [
        (12, 3, 2),
        (16, 4, 2),
        (20, 4, 2),
        (24, 5, 3),
        (50, 8, 3),
        (100, 10, 3),
    ]
    rows: list[dict[str, Any]] = []

    for m_q, k_b, p_l in configs:
        print(f"  [105Q Scaling] Compiling (M={m_q}, k={k_b}, p={p_l}) on willow_pink...", flush=True)
        inst = make_random_frustrated_instance(
            num_candidates=m_q,
            budget_k=k_b,
            degree=4,
            frustration_ratio=0.45,
            num_triples=0,
            seed=7,
        )
        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        buckets = partition_bridge_aware_buckets(inst)
        grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
        inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
        pe_set = {(min(u, v), max(u, v)) for u, v in phys_edges}

        non_local = [
            ((min(u, v), max(u, v)), abs(w))
            for u, v, w in folded.j_eff_edges
            if (min(u, v), max(u, v)) not in pe_set
        ]
        non_local.sort(key=lambda item: (-item[1], item[0]))
        long4 = tuple(edge for edge, _ in non_local[:4])

        params_4p = initial_adiabatic_cd_params(p_l, "4p")
        params_2p = initial_adiabatic_cd_params(p_l, "2p")

        t0 = time.perf_counter()
        spec_0 = QBridgeCircuitSpec(
            num_qubits=m_q,
            budget_k=k_b,
            p_layers=p_l,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            long_range_cost_edges=(),
            use_chiral_cd=True,
            use_stratified_w=True,
            include_triples=False,
            param_mode="4p",
        )
        circ_0 = build_qbridge_circuit(folded, grid_qubits, params_4p, spec_0, bucket_trees=trees, measure=True)
        logical_2q_0 = _count_logical_2q(circ_0)
        comp_0, sw_0 = compile_for_google_processor(circ_0, "willow_pink")
        _assert_processor_native_gates(comp_0, "willow_pink")
        proj_fsim_0 = logical_2q_0 + sw_0
        fid_0 = estimate_compiled_fidelity(comp_0, "willow_pink", projected_fsim_gates=proj_fsim_0, projected_fsim_error=PROJECTED_FSIM_ERR)
        rows.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "p_layers": p_l,
                "method": "qbridge_2d_0swap",
                "compilation_mode": "live_willow_pink_validate_circuit",
                "compiled_cz_gates": int(fid_0["compiled_2q_gates"]),
                "compiled_1q_gates": int(fid_0["compiled_1q_gates"]),
                "compiled_depth": int(fid_0["compiled_depth"]),
                "routed_swap_count": int(sw_0),
                "estimated_2q_fidelity": float(fid_0["estimated_2q_fidelity"]),
                "estimated_total_fidelity": float(fid_0["estimated_total_fidelity"]),
                "projected_fsim_gates": int(proj_fsim_0),
                "projected_fsim_2q_fidelity": float(fid_0["projected_fsim_fidelity"]),
                "compile_time_s": float(time.perf_counter() - t0),
            }
        )

        t0 = time.perf_counter()
        spec_4 = QBridgeCircuitSpec(
            num_qubits=m_q,
            budget_k=k_b,
            p_layers=p_l,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            long_range_cost_edges=long4,
            use_chiral_cd=True,
            use_stratified_w=True,
            include_triples=False,
            param_mode="4p",
        )
        circ_4 = build_qbridge_circuit(folded, grid_qubits, params_4p, spec_4, bucket_trees=trees, measure=True)
        logical_2q_4 = _count_logical_2q(circ_4)
        comp_4, sw_4 = compile_for_google_processor(circ_4, "willow_pink")
        _assert_processor_native_gates(comp_4, "willow_pink")
        proj_fsim_4 = logical_2q_4 + sw_4
        fid_4 = estimate_compiled_fidelity(comp_4, "willow_pink", projected_fsim_gates=proj_fsim_4, projected_fsim_error=PROJECTED_FSIM_ERR)
        rows.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "p_layers": p_l,
                "method": "qbridge_4_nonlocal_bridges",
                "compilation_mode": "live_willow_pink_validate_circuit",
                "compiled_cz_gates": int(fid_4["compiled_2q_gates"]),
                "compiled_1q_gates": int(fid_4["compiled_1q_gates"]),
                "compiled_depth": int(fid_4["compiled_depth"]),
                "routed_swap_count": int(sw_4),
                "estimated_2q_fidelity": float(fid_4["estimated_2q_fidelity"]),
                "estimated_total_fidelity": float(fid_4["estimated_total_fidelity"]),
                "projected_fsim_gates": int(proj_fsim_4),
                "projected_fsim_2q_fidelity": float(fid_4["projected_fsim_fidelity"]),
                "compile_time_s": float(time.perf_counter() - t0),
            }
        )

        t0 = time.perf_counter()
        spec_fd = QBridgeCircuitSpec(
            num_qubits=m_q,
            budget_k=k_b,
            p_layers=p_l,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            long_range_cost_edges=(),
            use_chiral_cd=False,
            use_stratified_w=False,
            include_triples=False,
            param_mode="2p",
        )
        circ_fd = build_qbridge_circuit(folded, grid_qubits, params_2p, spec_fd, measure=True)
        logical_2q_fd = _count_logical_2q(circ_fd)
        comp_fd, sw_fd = compile_for_google_processor(circ_fd, "willow_pink")
        _assert_processor_native_gates(comp_fd, "willow_pink")
        proj_fsim_fd = logical_2q_fd + sw_fd
        fid_fd = estimate_compiled_fidelity(comp_fd, "willow_pink", projected_fsim_gates=proj_fsim_fd, projected_fsim_error=PROJECTED_FSIM_ERR)
        rows.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "p_layers": p_l,
                "method": "full_dicke_xy_qaoa",
                "compilation_mode": "live_willow_pink_validate_circuit",
                "compiled_cz_gates": int(fid_fd["compiled_2q_gates"]),
                "compiled_1q_gates": int(fid_fd["compiled_1q_gates"]),
                "compiled_depth": int(fid_fd["compiled_depth"]),
                "routed_swap_count": int(sw_fd),
                "estimated_2q_fidelity": float(fid_fd["estimated_2q_fidelity"]),
                "estimated_total_fidelity": float(fid_fd["estimated_total_fidelity"]),
                "projected_fsim_gates": int(proj_fsim_fd),
                "projected_fsim_2q_fidelity": float(fid_fd["projected_fsim_fidelity"]),
                "compile_time_s": float(time.perf_counter() - t0),
            }
        )

        t0 = time.perf_counter()
        snake = _find_grid_snake_path(graph, m_q)
        if snake is not None:
            circ_har, pair_ops = _build_harrigan_swap_network_circuit(snake, p_l)
            comp_har, sw_extra = compile_for_google_processor(circ_har, "willow_pink")
            _assert_processor_native_gates(comp_har, "willow_pink")
            total_swaps_har = pair_ops + sw_extra
            proj_fsim_har = pair_ops + sw_extra
            fid_har = estimate_compiled_fidelity(
                comp_har, "willow_pink", projected_fsim_gates=proj_fsim_har, projected_fsim_error=PROJECTED_FSIM_ERR
            )
            har_mode = "live_willow_pink_harrigan_swap_network_validate_circuit"
            har_cz = int(fid_har["compiled_2q_gates"])
            har_1q = int(fid_har["compiled_1q_gates"])
            har_depth = int(fid_har["compiled_depth"])
            har_2q_fid = float(fid_har["estimated_2q_fidelity"])
            har_tot_fid = float(fid_har["estimated_total_fidelity"])
            har_fsim_fid = float(fid_har["projected_fsim_fidelity"])
        else:
            pair_ops = p_l * (m_q * (m_q - 1) // 2)
            har_cz = 3 * pair_ops
            har_1q = 2 * m_q * p_l + m_q
            har_depth = p_l * (3 * m_q + 2)
            total_swaps_har = pair_ops
            proj_fsim_har = pair_ops
            med_2q = float(fid_0["median_2q_pauli_error"])
            med_1q = float(fid_0["median_1q_pauli_error"])
            med_ro = float(fid_0["median_readout_error"])
            har_2q_fid = float((1.0 - med_2q) ** har_cz)
            har_tot_fid = float(har_2q_fid * ((1.0 - med_1q) ** har_1q) * ((1.0 - med_ro) ** m_q))
            har_fsim_fid = float((1.0 - PROJECTED_FSIM_ERR) ** proj_fsim_har)
            har_mode = "harrigan_swap_network_exact_lower_bound_3cz_per_pair"

        rows.append(
            {
                "num_qubits": m_q,
                "budget_k": k_b,
                "p_layers": p_l,
                "method": "harrigan_penalty_qubo_x_qaoa",
                "compilation_mode": har_mode,
                "compiled_cz_gates": har_cz,
                "compiled_1q_gates": har_1q,
                "compiled_depth": har_depth,
                "routed_swap_count": int(total_swaps_har),
                "estimated_2q_fidelity": har_2q_fid,
                "estimated_total_fidelity": har_tot_fid,
                "projected_fsim_gates": int(proj_fsim_har),
                "projected_fsim_2q_fidelity": har_fsim_fid,
                "compile_time_s": float(time.perf_counter() - t0),
            }
        )

        if m_q <= 50:
            t0 = time.perf_counter()
            q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
            circ_q = build_penalty_qubo_x_qaoa_circuit(
                q_mat, grid_qubits, np.array([0.2, 0.3] * p_l, dtype=np.float64), p_layers=p_l, measure=True
            )
            logical_2q_q = _count_logical_2q(circ_q)
            comp_q, sw_q = compile_for_google_processor(circ_q, "willow_pink")
            _assert_processor_native_gates(comp_q, "willow_pink")
            proj_fsim_q = logical_2q_q + sw_q
            fid_q = estimate_compiled_fidelity(
                comp_q, "willow_pink", projected_fsim_gates=proj_fsim_q, projected_fsim_error=PROJECTED_FSIM_ERR
            )
            rows.append(
                {
                    "num_qubits": m_q,
                    "budget_k": k_b,
                    "p_layers": p_l,
                    "method": "routecqc_penalty_qubo_x_qaoa",
                    "compilation_mode": "live_willow_pink_routecqc_validate_circuit",
                    "compiled_cz_gates": int(fid_q["compiled_2q_gates"]),
                    "compiled_1q_gates": int(fid_q["compiled_1q_gates"]),
                    "compiled_depth": int(fid_q["compiled_depth"]),
                    "routed_swap_count": int(sw_q),
                    "estimated_2q_fidelity": float(fid_q["estimated_2q_fidelity"]),
                    "estimated_total_fidelity": float(fid_q["estimated_total_fidelity"]),
                    "projected_fsim_gates": int(proj_fsim_q),
                    "projected_fsim_2q_fidelity": float(fid_q["projected_fsim_fidelity"]),
                    "compile_time_s": float(time.perf_counter() - t0),
                }
            )

        print(
            f"    QB-0swap={int(fid_0['compiled_2q_gates'])} CZ (sw={sw_0}, 2Qfid={fid_0['estimated_2q_fidelity']:.4f}) | "
            f"QB-4long={int(fid_4['compiled_2q_gates'])} CZ (sw={sw_4}) | "
            f"FullDicke={int(fid_fd['compiled_2q_gates'])} CZ (sw={sw_fd}) | "
            f"HarriganQUBO={har_cz} CZ",
            flush=True,
        )

    return rows


def _make_qvm_benchmarks() -> list[tuple[str, int, int, list[tuple[int, MHMFInstance]]]]:
    suites: list[tuple[str, int, int, list[tuple[int, MHMFInstance]]]] = []
    configs = [
        ("trap1_2hop_M8_k2", 8, 2, "trap1", SEEDS_MAIN),
        ("trap1_2hop_M12_k3", 12, 3, "trap1", SEEDS_MAIN),
        ("trap2_3hop_M12_k3", 12, 3, "trap2", SEEDS_MAIN),
        ("frustrated_M12_k3", 12, 3, "frust", SEEDS_MAIN),
        ("trap1_2hop_M16_k4", 16, 4, "trap1", SEEDS_M16),
    ]
    for name, m_q, k_b, kind, seeds in configs:
        insts: list[tuple[int, MHMFInstance]] = []
        for seed in seeds:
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


def _aggregate_qvm_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str, str]] = []
    for row in rows:
        key = (str(row["processor_id"]), str(row["benchmark"]), str(row["method"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    summary: list[dict[str, Any]] = []
    for proc, bench, method in order:
        grp = grouped[(proc, bench, method)]
        tts_finite = [float(r["tts_99"]) for r in grp if math.isfinite(float(r["tts_99"]))]
        summary.append(
            {
                "processor_id": proc,
                "target_gateset": str(grp[0]["target_gateset"]),
                "benchmark": bench,
                "num_qubits": int(grp[0]["num_qubits"]),
                "budget_k": int(grp[0]["budget_k"]),
                "method": method,
                "num_seeds": len(grp),
                "compiled_2q_gates_mean": float(np.mean([r["compiled_2q_gates"] for r in grp])),
                "routed_swap_count_mean": float(np.mean([r["routed_swap_count"] for r in grp])),
                "compiled_depth_mean": float(np.mean([r["compiled_depth"] for r in grp])),
                "projected_fsim_gates_mean": float(np.mean([r["projected_fsim_gates"] for r in grp])),
                "survival_rate_mean": float(np.mean([r["survival_rate"] for r in grp])),
                "rho_raw_mean": float(np.mean([r["rho_raw"] for r in grp])),
                "rho_post_mean": float(np.mean([r["rho_post"] for r in grp])),
                "mitigation_lift_mean": float(np.mean([r["rho_post"] - r["rho_raw"] for r in grp])),
                "p_raw_opt_mean": float(np.mean([r["p_raw_opt"] for r in grp])),
                "p_post_opt_mean": float(np.mean([r["p_post_opt"] for r in grp])),
                "tts_99_median": float(np.median(tts_finite)) if tts_finite else float("inf"),
                "best_shot_ratio_mean": float(np.mean([r["best_shot_ratio"] for r in grp])),
                "best_shot_opt_rate": float(np.mean([r["best_shot_is_opt"] for r in grp])),
                "shot_sampling_time_s_mean": float(np.mean([r["shot_sampling_time_s"] for r in grp])),
                "qubo_formulation": str(grp[0]["qubo_formulation"]),
            }
        )
    return summary


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Exp 2 Part B: 105-Qubit willow_pink Live Hardware Compilation Scaling...", flush=True)
    scaling_rows = run_willow_105q_compilation_scaling()

    print("\nRunning Exp 2 Part A: Live Google QVM Noisy Sweeps (willow_pink CZ & weber SqrtIswap)...", flush=True)
    devices = {
        "willow_pink": cirq_google.engine.create_device_from_processor_id("willow_pink"),
        "weber": cirq_google.engine.create_device_from_processor_id("weber"),
    }
    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator] = {}
    qvm_rows: list[dict[str, Any]] = []

    benchmarks = _make_qvm_benchmarks()
    for bench_name, m_q, k_b, inst_list in benchmarks:
        if (m_q, k_b) not in sim_cache:
            sim_cache[(m_q, k_b)] = DickeSubspaceSimulator(m_q, k_b)
        sim = sim_cache[(m_q, k_b)]

        restarts_d = 4 if m_q <= 12 else 3
        maxiter_d = 140 if m_q <= 12 else 100
        restarts_q = 4 if m_q <= 12 else 2
        maxiter_q = 100 if m_q <= 12 else 60

        print(
            f"\n[QVM Sweep] {bench_name} (M={m_q}, k={k_b}, {len(inst_list)} seeds x 2 processors)",
            flush=True,
        )

        for seed, inst in inst_list:
            cpsat = solve_exact_cpsat(inst)
            sub_opt = float(np.max(evaluate_batch_objectives(inst, sim.basis_bitstrings)))
            opt_val = max(float(cpsat.objective_value), sub_opt)
            folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
            has_triples = len(folded.triples_zzz) > 0
            pmode_qb = "5p" if has_triples else "4p"
            buckets = partition_bridge_aware_buckets(inst)

            q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
            opt_qubo = optimize_penalty_qubo_parameters(
                inst,
                q_mat,
                p_layers=2,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=restarts_q,
                maxiter=maxiter_q,
                seed=seed,
            )

            for proc_id in ("willow_pink", "weber"):
                dev = devices[proc_id]
                grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
                inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)

                spec_qb = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=2,
                    buckets=buckets,
                    inter_edge_colors=inter_c,
                    intra_edge_colors=intra_c,
                    long_range_cost_edges=(),
                    use_chiral_cd=True,
                    use_stratified_w=True,
                    include_triples=has_triples,
                    param_mode=pmode_qb,
                )
                opt_qb = optimize_qbridge_parameters(
                    inst,
                    folded,
                    spec_qb,
                    objective_mode="cvar",
                    cvar_alpha=0.20,
                    num_restarts=restarts_d,
                    maxiter=maxiter_d,
                    seed=seed,
                )
                circ_qb = build_qbridge_circuit(
                    folded, grid_qubits, opt_qb.best_params, spec_qb, bucket_trees=trees, measure=True
                )

                spec_fd = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=2,
                    buckets=buckets,
                    inter_edge_colors=inter_c,
                    intra_edge_colors=intra_c,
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
                    num_restarts=restarts_d,
                    maxiter=maxiter_d,
                    seed=seed,
                )
                circ_fd = build_qbridge_circuit(
                    folded, grid_qubits, opt_fd.best_params, spec_fd, measure=True
                )

                circ_qubo = build_penalty_qubo_x_qaoa_circuit(
                    q_mat, grid_qubits, opt_qubo.best_params, p_layers=2, measure=True
                )

                for method_name, circ, form_label in (
                    ("qbridge_p2", circ_qb, "dicke_subspace_2d_codesigned"),
                    ("full_dicke_xy_qaoa_p2", circ_fd, "full_dicke_unfused"),
                    ("penalty_qubo_x_qaoa_p2", circ_qubo, "2-local_to_penalty_qubo_no_ancilla"),
                ):
                    comp_chk, _ = compile_for_google_processor(circ, proc_id)
                    _assert_processor_native_gates(comp_chk, proc_id)
                    dev.validate_circuit(comp_chk)

                    cfg = QVMRunConfig(
                        backend="qvm_noisy",
                        processor_id=proc_id,
                        num_shots=NUM_SHOTS,
                        cpu_threads=CPU_THREADS,
                        seed=100 + seed,
                        compile_to_device=True,
                    )
                    res = run_qvm_experiment(
                        circuit=circ,
                        instance=inst,
                        optimal_value=opt_val,
                        config=cfg,
                        qubit_order=grid_qubits,
                    )
                    p_post = (
                        (res.optimal_hit_probability * float(res.total_shots)) / float(res.valid_shots)
                        if res.valid_shots > 0
                        else 0.0
                    )
                    qvm_rows.append(
                        {
                            "processor_id": proc_id,
                            "target_gateset": res.target_gateset_name,
                            "benchmark": bench_name,
                            "num_qubits": m_q,
                            "budget_k": k_b,
                            "seed": seed,
                            "method": method_name,
                            "optimal_objective": opt_val,
                            "compiled_2q_gates": int(res.compiled_two_qubit_gates),
                            "compiled_1q_gates": int(res.compiled_single_qubit_gates),
                            "routed_swap_count": int(res.routed_swap_count),
                            "compiled_depth": int(res.compiled_depth),
                            "projected_fsim_gates": int(res.projected_continuous_fsim_gates),
                            "total_shots": int(res.total_shots),
                            "valid_shots": int(res.valid_shots),
                            "survival_rate": float(res.postselection_survival_rate),
                            "rho_raw": float(res.raw_approx_ratio),
                            "rho_post": float(res.postselected_approx_ratio),
                            "p_raw_opt": float(res.optimal_hit_probability),
                            "p_post_opt": float(p_post),
                            "tts_99": float(res.tts_99_shots),
                            "best_shot_ratio": float(res.best_of_shots_approx_ratio),
                            "best_shot_is_opt": 1.0 if float(res.best_of_shots_approx_ratio) >= 1.0 - 1e-6 else 0.0,
                            "shot_sampling_time_s": float(res.runtime_seconds),
                            "validate_circuit_passed": True,
                            "qubo_formulation": form_label,
                        }
                    )
                    print(
                        f"  {proc_id:11s} {bench_name:18s} s={seed} {method_name:22s}: "
                        f"2Q={res.compiled_two_qubit_gates:4d} sw={res.routed_swap_count:3d} "
                        f"surv={res.postselection_survival_rate:.3f} rho_raw={res.raw_approx_ratio:.3f} "
                        f"rho_post={res.postselected_approx_ratio:.3f} P_raw={res.optimal_hit_probability:.3f} "
                        f"best={res.best_of_shots_approx_ratio:.3f} ({res.runtime_seconds:.1f}s)",
                        flush=True,
                    )

    qvm_summary = _aggregate_qvm_rows(qvm_rows)
    total_sec = time.perf_counter() - t_all

    payload = {
        "experiment": "exp2_google_qvm",
        "num_shots": NUM_SHOTS,
        "cpu_threads": CPU_THREADS,
        "seeds_main": SEEDS_MAIN,
        "seeds_m16": SEEDS_M16,
        "projected_fsim_error": PROJECTED_FSIM_ERR,
        "total_runtime_seconds": total_sec,
        "zero_polishing_enforced": True,
        "qvm_summary": qvm_summary,
        "qvm_per_seed_records": qvm_rows,
        "willow_105q_compilation_scaling": scaling_rows,
    }

    json_path = RESULTS_DIR / "exp2_google_qvm.json"
    csv_path = RESULTS_DIR / "exp2_google_qvm.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(payload), fh, indent=2, allow_nan=False)

    fieldnames = [
        "processor_id",
        "target_gateset",
        "benchmark",
        "num_qubits",
        "budget_k",
        "method",
        "num_seeds",
        "compiled_2q_gates_mean",
        "routed_swap_count_mean",
        "compiled_depth_mean",
        "projected_fsim_gates_mean",
        "survival_rate_mean",
        "rho_raw_mean",
        "rho_post_mean",
        "mitigation_lift_mean",
        "p_raw_opt_mean",
        "p_post_opt_mean",
        "tts_99_median",
        "best_shot_ratio_mean",
        "best_shot_opt_rate",
        "shot_sampling_time_s_mean",
        "qubo_formulation",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in qvm_summary:
            writer.writerow({k: _csv_val(row[k]) for k in fieldnames})

    print(f"\nExp 2 complete in {total_sec:.1f}s -> {json_path} & {csv_path}", flush=True)


if __name__ == "__main__":
    main()
