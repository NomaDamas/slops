import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import cirq
import cirq_google
import numpy as np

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
    build_qbridge_circuit,
    initial_adiabatic_cd_params,
    optimize_qbridge_parameters,
    partition_bridge_aware_buckets,
    run_dicke_falqon_schedule,
)
from qbridge.hamiltonian import (
    MHMFInstance,
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    make_bridge_trap_2hop,
    make_random_frustrated_instance,
)
from qbridge.qvm_runner import (
    compile_for_google_processor,
    evaluate_sampled_bitstrings,
    place_bridge_aware_2d_grid,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
NUM_SHOTS = 1024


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


def _count_compiled_2q(circuit: cirq.Circuit) -> int:
    return sum(
        1
        for op in circuit.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )


def _classical_large_m_crossover(dev_willow: cirq_google.GridDevice) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        (40, 6),
        (60, 8),
        (80, 8),
        (100, 10),
    ]
    for m_q, k_b in configs:
        for seed in range(3):
            inst = make_random_frustrated_instance(
                num_candidates=m_q,
                budget_k=k_b,
                degree=6,
                frustration_ratio=0.45,
                num_triples=m_q // 2,
                seed=seed,
            )
            cpsat = solve_exact_cpsat(inst, time_limit_sec=15.0)
            opt_val = float(cpsat.objective_value)
            tk = solve_topk(inst, opt_val)
            mmr = solve_greedy_mmr(inst, opt_val)
            s1 = solve_1swap_local_search(inst, num_restarts=10, seed=seed, optimal_value=opt_val)
            ssa = solve_swap_simulated_annealing(inst, num_reads=256, num_sweeps=1000, seed=seed, optimal_value=opt_val)
            tabu = solve_tabu_search(inst, num_reads=64, seed=seed, optimal_value=opt_val)

            folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
            buckets = partition_bridge_aware_buckets(inst)
            gq, trees, pe = place_bridge_aware_2d_grid(dev_willow, inst, buckets)
            ic, ac = build_2d_grid_mixer_coloring(pe, buckets)
            spec_2d = QBridgeCircuitSpec(
                num_qubits=m_q,
                budget_k=k_b,
                p_layers=2,
                buckets=buckets,
                inter_edge_colors=ic,
                intra_edge_colors=ac,
                long_range_cost_edges=(),
                use_chiral_cd=True,
                use_stratified_w=True,
                include_triples=False,
                param_mode="4p",
            )
            circ_2d = build_qbridge_circuit(
                folded, gq, initial_adiabatic_cd_params(2, "4p"), spec_2d, bucket_trees=trees, measure=True
            )
            comp_2d, sw_2d = compile_for_google_processor(circ_2d, "willow_pink")
            cz_2d = _count_compiled_2q(comp_2d)

            rows.append(
                {
                    "num_candidates": m_q,
                    "budget_k": k_b,
                    "subspace_dim": int(math.comb(m_q, k_b)),
                    "seed": seed,
                    "cpsat_is_optimal": bool(cpsat.is_optimal),
                    "cpsat_wall_ms": float(cpsat.wall_time_ms),
                    "cpsat_branches": int(cpsat.evaluations_or_reads),
                    "topk_rho": float(tk.approx_ratio),
                    "mmr_rho": float(mmr.approx_ratio),
                    "1swap_10x_rho": float(s1.approx_ratio),
                    "1swap_10x_wall_ms": float(s1.wall_time_ms),
                    "swap_sa_rho": float(ssa.approx_ratio),
                    "swap_sa_wall_ms": float(ssa.wall_time_ms),
                    "tabu_rho": float(tabu.approx_ratio),
                    "tabu_wall_ms": float(tabu.wall_time_ms),
                    "qbridge_p2_2d_cz": int(cz_2d),
                    "qbridge_p2_2d_depth": int(len(comp_2d)),
                    "qbridge_p2_2d_swaps": int(sw_2d),
                }
            )
            print(
                f"  [Large-M Crossover] M={m_q} k={k_b} s={seed}: "
                f"CP-SAT={cpsat.wall_time_ms:.1f}ms (opt={cpsat.is_optimal}) | "
                f"Swap-SA={ssa.wall_time_ms:.1f}ms (rho={ssa.approx_ratio:.3f}) | "
                f"Tabu={tabu.wall_time_ms:.1f}ms (rho={tabu.approx_ratio:.3f}) | "
                f"Q-BRIDGE-2D p=2={cz_2d} CZ (depth={len(comp_2d)}, sw={sw_2d})",
                flush=True,
            )
    return rows


def _aggregate_scaling_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, int, int, str]] = []
    for row in rows:
        key = (
            str(row["benchmark_family"]),
            int(row["num_candidates"]),
            int(row["budget_k"]),
            str(row["solver"]),
        )
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

    summary: list[dict[str, Any]] = []
    for fam, m_q, k_b, solver in order:
        grp = grouped[(fam, m_q, k_b, solver)]
        tts_finite = [float(r["tts_99"]) for r in grp if math.isfinite(float(r["tts_99"]))]
        summary.append(
            {
                "benchmark_family": fam,
                "num_candidates": m_q,
                "budget_k": k_b,
                "subspace_dim": int(grp[0]["subspace_dim"]),
                "solver": solver,
                "solver_type": str(grp[0]["solver_type"]),
                "num_seeds": len(grp),
                "feasible_rate_mean": float(np.mean([r["feasible_rate"] for r in grp])),
                "rho_raw_mean": float(np.mean([r["rho_raw"] for r in grp])),
                "rho_raw_std": float(np.std([r["rho_raw"] for r in grp])),
                "cvar_020_ratio_mean": float(np.mean([r["cvar_020_ratio"] for r in grp])),
                "p_raw_opt_mean": float(np.mean([r["p_raw_opt"] for r in grp])),
                "tts_99_median": float(np.median(tts_finite)) if tts_finite else float("inf"),
                "tts_99_finite_count": len(tts_finite),
                "best_shot_ratio_mean": float(np.mean([r["best_shot_ratio"] for r in grp])),
                "best_shot_opt_rate": float(np.mean([r["best_shot_is_opt"] for r in grp])),
                "compiled_cz_2d_native_mean": float(np.mean([r["compiled_cz_2d_native"] for r in grp])),
                "compiled_cz_full_hc_mean": float(np.mean([r["compiled_cz_full_hc"] for r in grp])),
                "compiled_depth_2d_native_mean": float(np.mean([r["compiled_depth_2d_native"] for r in grp])),
                "wall_time_ms_mean": float(np.mean([r["wall_time_ms"] for r in grp])),
            }
        )
    return summary


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dev_willow = cirq_google.engine.create_device_from_processor_id("willow_pink")

    scales = [
        (12, 3, 5, 4, 150),
        (16, 4, 5, 3, 120),
        (20, 4, 5, 3, 100),
        (24, 4, 5, 2, 90),
        (28, 5, 3, 2, 70),
    ]
    all_rows: list[dict[str, Any]] = []

    for m_q, k_b, num_seeds, restarts_q, maxiter_q in scales:
        sim = DickeSubspaceSimulator(m_q, k_b)
        sub_dim = sim.dim
        print(
            f"\n[Exp 4 Scaling] M={m_q}, k={k_b}, C(M,k)={sub_dim:,}, seeds={num_seeds}",
            flush=True,
        )

        for fam in ("trap1_2hop", "frustrated"):
            for seed in range(num_seeds):
                if fam == "trap1_2hop":
                    inst = make_bridge_trap_2hop(m_q, k_b, seed=seed)
                else:
                    inst = make_random_frustrated_instance(
                        num_candidates=m_q,
                        budget_k=k_b,
                        degree=4,
                        frustration_ratio=0.45,
                        num_triples=k_b,
                        seed=seed,
                    )

                cpsat = solve_exact_cpsat(inst, time_limit_sec=30.0)
                sub_energies = evaluate_batch_objectives(inst, sim.basis_bitstrings)
                sub_opt = float(np.max(sub_energies))
                opt_val = max(float(cpsat.objective_value), sub_opt)

                tk = solve_topk(inst, opt_val)
                mmr = solve_greedy_mmr(inst, opt_val)
                s1_tk = solve_1swap_local_search(
                    inst, num_restarts=1, seed=seed, optimal_value=opt_val, initial_bitstring=tk.selected_bitstring
                )
                s1_10 = solve_1swap_local_search(inst, num_restarts=10, seed=seed, optimal_value=opt_val)
                ssa = solve_swap_simulated_annealing(inst, num_reads=256, num_sweeps=1000, seed=seed, optimal_value=opt_val)
                tabu = solve_tabu_search(inst, num_reads=64, seed=seed, optimal_value=opt_val)

                for s_name, s_res in (
                    ("top_k", tk),
                    ("greedy_mmr", mmr),
                    ("1swap_topk_init", s1_tk),
                    ("1swap_10x_random", s1_10),
                    ("swap_sa", ssa),
                    ("tabu_dwave", tabu),
                    ("cpsat_exact", cpsat),
                ):
                    all_rows.append(
                        {
                            "benchmark_family": fam,
                            "num_candidates": m_q,
                            "budget_k": k_b,
                            "subspace_dim": sub_dim,
                            "seed": seed,
                            "solver": s_name,
                            "solver_type": "classical",
                            "optimal_objective": opt_val,
                            "feasible_rate": 1.0,
                            "rho_raw": float(s_res.approx_ratio),
                            "cvar_020_ratio": float(s_res.approx_ratio),
                            "p_raw_opt": 1.0 if s_res.is_optimal else 0.0,
                            "tts_99": 1.0 if s_res.is_optimal else float("inf"),
                            "best_shot_ratio": float(s_res.approx_ratio),
                            "best_shot_is_opt": 1.0 if s_res.is_optimal else 0.0,
                            "compiled_cz_2d_native": 0,
                            "compiled_cz_full_hc": 0,
                            "compiled_depth_2d_native": 0,
                            "wall_time_ms": float(s_res.wall_time_ms),
                        }
                    )

                folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
                has_triples = len(folded.triples_zzz) > 0
                pmode = "5p" if has_triples else "4p"
                buckets = partition_bridge_aware_buckets(inst)
                gq, trees, pe = place_bridge_aware_2d_grid(dev_willow, inst, buckets)
                ic, ac = build_2d_grid_mixer_coloring(pe, buckets)
                pe_set = {(min(u, v), max(u, v)) for u, v in pe}
                missing_j = tuple(
                    (u, v) for u, v, _ in folded.j_eff_edges if (min(u, v), max(u, v)) not in pe_set
                )

                for p_l in (2, 3):
                    t0 = time.perf_counter()
                    spec_full = QBridgeCircuitSpec(
                        num_qubits=m_q,
                        budget_k=k_b,
                        p_layers=p_l,
                        buckets=buckets,
                        inter_edge_colors=ic,
                        intra_edge_colors=ac,
                        long_range_cost_edges=missing_j,
                        use_chiral_cd=True,
                        use_stratified_w=True,
                        include_triples=has_triples,
                        param_mode=pmode,
                    )
                    opt_res = optimize_qbridge_parameters(
                        inst,
                        folded,
                        spec_full,
                        objective_mode="cvar",
                        cvar_alpha=0.20,
                        num_restarts=restarts_q,
                        maxiter=maxiter_q,
                        seed=seed,
                    )
                    state = sim.simulate_qbridge(folded, opt_res.best_params, spec_full)
                    dist = sim.distribution_metrics(state, inst, opt_val)
                    samples = sim.sample_bitstrings(state, num_shots=NUM_SHOTS, seed=7000 + 100 * p_l + seed)
                    shot_m = evaluate_sampled_bitstrings(samples, inst, opt_val)
                    wall_ms = (time.perf_counter() - t0) * 1000.0

                    spec_2d = QBridgeCircuitSpec(
                        num_qubits=m_q,
                        budget_k=k_b,
                        p_layers=p_l,
                        buckets=buckets,
                        inter_edge_colors=ic,
                        intra_edge_colors=ac,
                        long_range_cost_edges=(),
                        use_chiral_cd=True,
                        use_stratified_w=True,
                        include_triples=has_triples,
                        param_mode=pmode,
                    )
                    circ_2d = build_qbridge_circuit(
                        folded, gq, opt_res.best_params, spec_2d, bucket_trees=trees, measure=True
                    )
                    comp_2d, _ = compile_for_google_processor(circ_2d, "willow_pink")
                    cz_2d = _count_compiled_2q(comp_2d)

                    circ_full = build_qbridge_circuit(
                        folded, gq, opt_res.best_params, spec_full, bucket_trees=trees, measure=True
                    )
                    comp_full, _ = compile_for_google_processor(circ_full, "willow_pink")
                    cz_full = _count_compiled_2q(comp_full)

                    all_rows.append(
                        {
                            "benchmark_family": fam,
                            "num_candidates": m_q,
                            "budget_k": k_b,
                            "subspace_dim": sub_dim,
                            "seed": seed,
                            "solver": f"qbridge_p{p_l}",
                            "solver_type": "quantum",
                            "optimal_objective": opt_val,
                            "feasible_rate": 1.0,
                            "rho_raw": float(dist["approx_ratio"]),
                            "cvar_020_ratio": float(dist["cvar_020_approx_ratio"]),
                            "p_raw_opt": float(dist["optimal_hit_probability"]),
                            "tts_99": float(dist["tts_99_shots"]),
                            "best_shot_ratio": float(shot_m["best_of_shots_approx_ratio"]),
                            "best_shot_is_opt": 1.0 if float(shot_m["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6 else 0.0,
                            "compiled_cz_2d_native": int(cz_2d),
                            "compiled_cz_full_hc": int(cz_full),
                            "compiled_depth_2d_native": int(len(comp_2d)),
                            "wall_time_ms": float(wall_ms),
                        }
                    )
                    print(
                        f"  {fam:10s} M={m_q:2d} k={k_b} s={seed} qbridge_p{p_l}: "
                        f"rho={dist['approx_ratio']:.3f} cvar={dist['cvar_020_approx_ratio']:.3f} "
                        f"P*={dist['optimal_hit_probability']:.4f} TTS99={dist['tts_99_shots']:.0f} "
                        f"best={shot_m['best_of_shots_approx_ratio']:.3f} CZ_2d={cz_2d} CZ_full={cz_full} ({wall_ms/1000:.1f}s)",
                        flush=True,
                    )

                t0 = time.perf_counter()
                spec_fal = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=4,
                    buckets=buckets,
                    inter_edge_colors=ic,
                    intra_edge_colors=ac,
                    long_range_cost_edges=missing_j,
                    use_chiral_cd=False,
                    use_stratified_w=True,
                    include_triples=has_triples,
                    param_mode="2p",
                )
                res_fal = run_dicke_falqon_schedule(inst, folded, spec_fal, num_layers=4, dt=0.12)
                st_fal = sim.simulate_qbridge(folded, res_fal.best_params, spec_fal)
                dist_fal = sim.distribution_metrics(st_fal, inst, opt_val)
                samp_fal = sim.sample_bitstrings(st_fal, num_shots=NUM_SHOTS, seed=9000 + seed)
                shot_fal = evaluate_sampled_bitstrings(samp_fal, inst, opt_val)
                wall_fal = (time.perf_counter() - t0) * 1000.0
                spec_fal_2d = QBridgeCircuitSpec(
                    num_qubits=m_q,
                    budget_k=k_b,
                    p_layers=4,
                    buckets=buckets,
                    inter_edge_colors=ic,
                    intra_edge_colors=ac,
                    long_range_cost_edges=(),
                    use_chiral_cd=False,
                    use_stratified_w=True,
                    include_triples=has_triples,
                    param_mode="2p",
                )
                comp_fal_2d, _ = compile_for_google_processor(
                    build_qbridge_circuit(folded, gq, res_fal.best_params, spec_fal_2d, bucket_trees=trees, measure=True),
                    "willow_pink",
                )
                comp_fal_full, _ = compile_for_google_processor(
                    build_qbridge_circuit(folded, gq, res_fal.best_params, spec_fal, bucket_trees=trees, measure=True),
                    "willow_pink",
                )
                all_rows.append(
                    {
                        "benchmark_family": fam,
                        "num_candidates": m_q,
                        "budget_k": k_b,
                        "subspace_dim": sub_dim,
                        "seed": seed,
                        "solver": "qbridge_dicke_falqon_p4",
                        "solver_type": "quantum",
                        "optimal_objective": opt_val,
                        "feasible_rate": 1.0,
                        "rho_raw": float(dist_fal["approx_ratio"]),
                        "cvar_020_ratio": float(dist_fal["cvar_020_approx_ratio"]),
                        "p_raw_opt": float(dist_fal["optimal_hit_probability"]),
                        "tts_99": float(dist_fal["tts_99_shots"]),
                        "best_shot_ratio": float(shot_fal["best_of_shots_approx_ratio"]),
                        "best_shot_is_opt": 1.0 if float(shot_fal["best_of_shots_approx_ratio"]) >= 1.0 - 1e-6 else 0.0,
                        "compiled_cz_2d_native": int(_count_compiled_2q(comp_fal_2d)),
                        "compiled_cz_full_hc": int(_count_compiled_2q(comp_fal_full)),
                        "compiled_depth_2d_native": int(len(comp_fal_2d)),
                        "wall_time_ms": float(wall_fal),
                    }
                )

    print("\nRunning Exp 4 Bonus: Large-M (40..100) Classical Crossover vs Willow 2D Compilation...", flush=True)
    crossover_rows = _classical_large_m_crossover(dev_willow)

    summary_rows = _aggregate_scaling_rows(all_rows)
    total_sec = time.perf_counter() - t_all

    payload = {
        "experiment": "exp4_scaling",
        "num_shots_raw_sampling": NUM_SHOTS,
        "total_runtime_seconds": total_sec,
        "zero_polishing_enforced": True,
        "summary": summary_rows,
        "per_seed_records": all_rows,
        "large_m_classical_crossover": crossover_rows,
    }

    json_path = RESULTS_DIR / "exp4_scaling.json"
    csv_path = RESULTS_DIR / "exp4_scaling.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(payload), fh, indent=2, allow_nan=False)

    fieldnames = [
        "benchmark_family",
        "num_candidates",
        "budget_k",
        "subspace_dim",
        "solver",
        "solver_type",
        "num_seeds",
        "feasible_rate_mean",
        "rho_raw_mean",
        "rho_raw_std",
        "cvar_020_ratio_mean",
        "p_raw_opt_mean",
        "tts_99_median",
        "tts_99_finite_count",
        "best_shot_ratio_mean",
        "best_shot_opt_rate",
        "compiled_cz_2d_native_mean",
        "compiled_cz_full_hc_mean",
        "compiled_depth_2d_native_mean",
        "wall_time_ms_mean",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s_row in summary_rows:
            writer.writerow({k: _csv_val(s_row[k]) for k in fieldnames})

    print(f"\nExp 4 complete in {total_sec:.1f}s -> {json_path} & {csv_path}", flush=True)


if __name__ == "__main__":
    main()
