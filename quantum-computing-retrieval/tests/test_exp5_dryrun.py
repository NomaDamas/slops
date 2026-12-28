import ast
import csv
import json
import math
from pathlib import Path
import sys
import tokenize

import cirq
import cirq_google
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT_DIR / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_exp5_gcp_cuquantum as exp5
from qbridge.circuits import (
    QBridgeCircuitSpec,
    build_2d_grid_mixer_coloring,
    build_penalty_qubo_x_qaoa_circuit,
    build_qbridge_circuit,
    initial_adiabatic_cd_params,
    optimize_penalty_qubo_parameters,
    partition_bridge_aware_buckets,
)
from qbridge.hamiltonian import (
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    make_bridge_trap_2hop,
    make_synergy_cliff_3hop,
    to_penalty_qubo,
)
from qbridge.qvm_runner import (
    QVMRunConfig,
    compile_for_google_processor,
    evaluate_sampled_bitstrings,
    place_bridge_aware_2d_grid,
    run_qvm_experiment,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


def _infidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    return abs(abs(complex(np.vdot(psi_a, psi_b))) - 1.0)


@pytest.mark.parametrize(
    "m_q,k_b,use_triples,dtype,tol",
    [
        (8, 2, False, "complex128", 1e-12),
        (8, 2, False, "complex64", 1e-6),
        (12, 3, True, "complex128", 1e-12),
        (12, 3, True, "complex64", 1e-6),
    ],
)
def test_custatevec_engine_matches_cirq_and_subspace(
    m_q: int,
    k_b: int,
    use_triples: bool,
    dtype: str,
    tol: float,
) -> None:
    inst = (
        make_synergy_cliff_3hop(m_q, k_b, seed=5)
        if use_triples
        else make_bridge_trap_2hop(m_q, k_b, seed=5)
    )
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    spec, gq, trees = exp5._build_qbridge_spec_for_willow(
        device=dev,
        instance=inst,
        folded=folded,
        p_layers=2,
        include_full_long_edges=True,
        include_triples=use_triples,
    )
    params = initial_adiabatic_cd_params(2, spec.param_mode)
    circ = build_qbridge_circuit(folded, gq, params, spec, bucket_trees=trees, measure=False)

    engine = exp5.CuStateVecEngine(force_cpu=True)
    sv, stats = engine.simulate_circuit(circ, gq, dtype=dtype)
    sv_np = engine.to_numpy(sv).astype(np.complex128)
    assert stats["backend_used"] == "numpy_cpu"

    cirq_sv = cirq.Simulator(dtype=np.complex128).simulate(circ, qubit_order=gq).final_state_vector
    assert _infidelity(sv_np, cirq_sv) < tol

    sub = DickeSubspaceSimulator(m_q, k_b)
    psi_sub = sub.simulate_qbridge(folded, params, spec)
    proj = sub.project_full_statevector(sv_np)
    total_norm_sq = float(np.sum(np.abs(sv_np) ** 2))
    sub_mass = float(np.sum(np.abs(proj) ** 2))
    assert abs(total_norm_sq - 1.0) < (1e-5 if dtype == "complex64" else 1e-12)
    assert abs(sub_mass / total_norm_sq - 1.0) < tol
    assert _infidelity(proj / math.sqrt(sub_mass), psi_sub) < tol

    gpu_opt = exp5.GPUDickeSubspaceOptimizer(sub, inst, folded, spec, use_gpu=False)
    psi_opt = gpu_opt.simulate_state(params)
    assert _infidelity(psi_opt, psi_sub) < 1e-12

    batch_cvar = gpu_opt.simulate_batch_cvar(np.vstack([params, params * 0.8]), alpha=0.20)
    ref_cvar0 = sub.cvar_objective(psi_sub, gpu_opt.energies_cpu, alpha=0.20)
    assert abs(float(batch_cvar[0]) - ref_cvar0) < 1e-12


def test_custatevec_engine_penalty_qubo_and_sampling() -> None:
    inst = make_bridge_trap_2hop(8, 2, seed=3)
    q_mat, _ = to_penalty_qubo(inst, 1.25)
    params = exp5.analytic_penalty_qubo_params(q_mat, p_layers=2)
    qs = cirq.LineQubit.range(8)
    circ = build_penalty_qubo_x_qaoa_circuit(q_mat, qs, params, p_layers=2, measure=False)

    engine = exp5.CuStateVecEngine(force_cpu=True)
    sv, _ = engine.simulate_circuit(circ, qs, dtype="complex128")
    sv_np = engine.to_numpy(sv)
    cirq_sv = cirq.Simulator(dtype=np.complex128).simulate(circ, qubit_order=qs).final_state_vector
    assert _infidelity(sv_np, cirq_sv) < 1e-12

    samples = engine.sample_statevector(sv, num_qubits=8, num_shots=1024, seed=42, dtype="complex128")
    assert samples.shape == (1024, 8)
    assert set(np.unique(samples)).issubset({0, 1})

    sub = DickeSubspaceSimulator(8, 2)
    energies = evaluate_batch_objectives(inst, sub.basis_bitstrings)
    opt_val = float(np.max(energies))
    ev = engine.evaluate_full_statevector(
        sv=sv,
        instance=inst,
        optimal_value=opt_val,
        subspace_sim=sub,
        subspace_energies=energies,
        reference_subspace_state=None,
        num_shots=1024,
        seed=43,
        dtype="complex128",
    )
    assert abs(ev["sampled_feasible_rate"] - ev["feasible_rate_exact"]) < 0.05


def test_willow_trajectory_simulator_matches_cirq_google_qvm_m8() -> None:
    m_q, k_b = 8, 2
    inst = make_bridge_trap_2hop(m_q, k_b, seed=9)
    sub = DickeSubspaceSimulator(m_q, k_b)
    opt_val = float(np.max(evaluate_batch_objectives(inst, sub.basis_bitstrings)))
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")

    spec, gq, trees = exp5._build_qbridge_spec_for_willow(
        device=dev,
        instance=inst,
        folded=folded,
        p_layers=2,
        include_full_long_edges=False,
        include_triples=False,
    )
    params = initial_adiabatic_cd_params(2, "4p")
    circ_qb = build_qbridge_circuit(folded, gq, params, spec, bucket_trees=trees, measure=True)
    comp_qb, sw_qb = compile_for_google_processor(circ_qb, "willow_pink")
    assert sw_qb == 0
    dev.validate_circuit(comp_qb)

    q_mat, _ = to_penalty_qubo(inst, 1.25)
    opt_pq = optimize_penalty_qubo_parameters(
        inst, q_mat, p_layers=1, objective_mode="cvar", cvar_alpha=0.20, num_restarts=1, maxiter=25, seed=9
    )
    circ_pq = build_penalty_qubo_x_qaoa_circuit(q_mat, gq, opt_pq.best_params, p_layers=1, measure=True)
    comp_pq, sw_pq = compile_for_google_processor(circ_pq, "willow_pink")
    assert sw_pq > 0
    dev.validate_circuit(comp_pq)

    engine = exp5.CuStateVecEngine(force_cpu=True)
    traj = exp5.WillowTrajectorySimulator(engine)
    n_shots = 384

    for raw_c, comp_c in ((circ_qb, comp_qb), (circ_pq, comp_pq)):
        sched = exp5.compile_willow_noisy_schedule(comp_c, processor_id="willow_pink")
        assert sched.stats["thermal_moment_steps"] > 0
        assert float(np.mean(sched.readout_p10)) > 0.0
        assert float(np.mean(sched.readout_p01)) > 0.0
        cz_cnt, oneq_cnt, _ = exp5._count_compiled_gates(comp_c)
        assert sched.stats["unitary_2q_steps"] < (2 * cz_cnt + oneq_cnt)

        qvm_ref = run_qvm_experiment(
            circuit=raw_c,
            instance=inst,
            optimal_value=opt_val,
            config=QVMRunConfig(
                backend="qvm_noisy",
                processor_id="willow_pink",
                num_shots=n_shots,
                cpu_threads=4,
                seed=777,
                compile_to_device=True,
            ),
            qubit_order=gq,
        )
        samples, _ = traj.sample_noisy_circuit(
            comp_c, num_shots=n_shots, seed=778, processor_id="willow_pink"
        )
        t_res = evaluate_sampled_bitstrings(samples, inst, opt_val)
        assert abs(float(t_res["postselection_survival_rate"]) - float(qvm_ref.postselection_survival_rate)) < 0.09
        assert abs(float(t_res["raw_approx_ratio"]) - float(qvm_ref.raw_approx_ratio)) < 0.09
        if qvm_ref.valid_shots >= 20 and int(t_res["valid_shots"]) >= 20:
            assert abs(float(t_res["postselected_approx_ratio"]) - float(qvm_ref.postselected_approx_ratio)) < 0.09


def test_willow_trajectory_exact_density_matrix_marginals_4q() -> None:
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    props = cirq_google.engine.load_device_noise_properties("willow_pink")
    nm = cirq_google.NoiseModelFromGoogleNoiseProperties(props)
    patch = exp5.place_bridge_aware_2d_grid(
        dev, make_bridge_trap_2hop(4, 2, seed=1), ((0, 1), (2, 3))
    )[0]
    circ = cirq.Circuit(
        [
            cirq.H(patch[0]),
            cirq.ry(0.8).on(patch[1]),
            cirq.rx(1.1).on(patch[2]),
            cirq.ry(0.5).on(patch[3]),
            cirq.FSimGate(0.45, 0.35).on(patch[0], patch[1]),
            cirq.FSimGate(0.35, -0.25).on(patch[2], patch[3]),
            cirq.measure(*patch, key="m"),
        ]
    )
    comp, _ = compile_for_google_processor(circ, "willow_pink")
    dev.validate_circuit(comp)
    noisy = comp.with_noise(nm)
    dm_sim = cirq.DensityMatrixSimulator(dtype=np.complex128)
    meas_qs = [op for op in comp.all_operations() if isinstance(op.gate, cirq.MeasurementGate)][0].qubits
    rho = dm_sim.simulate(noisy[:-1], qubit_order=meas_qs).final_density_matrix
    exact_probs = np.real(np.diag(rho))
    shifts = np.arange(3, -1, -1)
    basis_bits = ((np.arange(16)[:, None] >> shifts[None, :]) & 1).astype(np.float64)
    exact_marginals = exact_probs @ basis_bits

    engine = exp5.CuStateVecEngine(force_cpu=True)
    traj = exp5.WillowTrajectorySimulator(engine)
    samples, _ = traj.sample_noisy_circuit(comp, num_shots=1024, seed=1234, processor_id="willow_pink")
    emp_marginals = np.mean(samples, axis=0)
    assert float(np.max(np.abs(emp_marginals - exact_marginals))) < 0.045


def test_full_dryrun_mode_produces_valid_json_and_csv(tmp_path: Path) -> None:
    payload = exp5.main(
        [
            "--mode",
            "dryrun",
            "--max-qubits",
            "auto",
            "--output-dir",
            str(tmp_path),
            "--shots",
            "128",
            "--shots-m20",
            "64",
            "--shots-m24",
            "32",
        ]
    )
    json_path = tmp_path / "exp5_dryrun.json"
    csv_path = tmp_path / "exp5_dryrun.csv"
    assert json_path.exists()
    assert csv_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["mode"] == "dryrun"
    assert loaded["zero_polishing_enforced"] is True
    assert loaded["zero_leakage_enforced"] is True

    exp5a_recs = loaded["exp5a_full_hilbert_scaling"]["records"]
    assert len(exp5a_recs) == 6
    for rec in exp5a_recs:
        if rec["method"].startswith("qbridge"):
            assert rec["conservation_leak"] < 1e-5
            assert rec["subspace_overlap"] > 1.0 - 1e-5

    exp5b_recs = loaded["exp5b_adaptive_depth"]["records"]
    assert len(exp5b_recs) > 0
    assert any(r["full_hilbert_verified"] for r in exp5b_recs)

    exp5c = loaded["exp5c_willow_large_qvm"]
    assert len(exp5c["cross_validation"]) == 2
    assert len(exp5c["records"]) == 4

    exp5d = loaded["exp5d_real_ir_m20_willow"]
    assert exp5d["zero_leakage_verified"] is True
    assert len(exp5d["per_question"]) >= 1

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 10
    assert payload["experiment"] == "exp5_dryrun"

    resumed = exp5.main(
        [
            "--mode",
            "dryrun",
            "--max-qubits",
            "auto",
            "--output-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    assert len(resumed["exp5a_full_hilbert_scaling"]["records"]) == 6


def test_zero_comments_and_zero_docstrings_in_exp5_files() -> None:
    files = [
        ROOT_DIR / "experiments" / "run_exp5_gcp_cuquantum.py",
        ROOT_DIR / "tests" / "test_exp5_dryrun.py",
    ]
    c_block_open = "/" + "*"
    c_block_close = "*" + "/"
    c_line = "/" + "/"
    for fpath in files:
        source = fpath.read_text(encoding="utf-8")
        assert c_block_open not in source and c_block_close not in source, (
            f"C block comment found in {fpath}"
        )
        with fpath.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                assert tok.type != tokenize.COMMENT, f"Comment found in {fpath}:{tok.start}"
                if tok.type == tokenize.STRING:
                    assert c_line not in tok.string, (
                        f"C++ comment in string in {fpath}:{tok.start}"
                    )
        tree = ast.parse(source, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                assert ast.get_docstring(node) is None, f"Docstring found in {fpath}"
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                assert not isinstance(node.value.value, str), (
                    f"Standalone string literal found in {fpath}:{node.lineno}"
                )
