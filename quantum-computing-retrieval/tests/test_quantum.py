import ast
import math
from pathlib import Path
import tokenize

import cirq
import cirq_google
import numpy as np
import pytest
import qsimcirq
from scipy.linalg import expm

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
)
from qbridge.qvm_runner import (
    QVMRunConfig,
    compile_for_google_processor,
    estimate_compiled_fidelity,
    evaluate_sampled_bitstrings,
    get_target_gateset_for_processor,
    place_bridge_aware_2d_grid,
    run_qvm_experiment,
)
from qbridge.subspace_sim import DickeSubspaceSimulator


def _up_to_global_phase_error(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    overlap = np.vdot(mat_a.ravel(), mat_b.ravel())
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(mat_a - mat_b))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(mat_a - phase.conjugate() * mat_b))


def _state_infidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    return abs(abs(complex(np.vdot(psi_a, psi_b))) - 1.0)


def test_single_qubit_relevance_rz_positive_sign() -> None:
    q0 = cirq.LineQubit(0)
    n_op = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    rng = np.random.default_rng(7)
    for _ in range(25):
        gamma = float(rng.uniform(-2.5, 2.5))
        r_val = float(rng.uniform(-2.0, 2.0))
        u_exact = expm(1j * gamma * r_val * n_op)
        u_pos = cirq.unitary(cirq.rz(+gamma * r_val).on(q0))
        assert _up_to_global_phase_error(u_exact, u_pos) < 1e-14


def test_chiral_fsim_fusion_identity_exact() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    n1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    h_xy = 0.5 * (np.kron(sx, sx) + np.kron(sy, sy))
    h_chiral = 0.5 * (np.kron(sx, sy) - np.kron(sy, sx))
    n_nn = np.kron(n1, n1)

    rng = np.random.default_rng(11)
    max_err = 0.0
    for _ in range(50):
        beta = float(rng.uniform(-3.0, 3.0))
        alpha = float(rng.uniform(-3.0, 3.0))
        phi = float(rng.uniform(-3.0, 3.0))
        u_exact = expm(-1j * (beta * h_xy + alpha * h_chiral + phi * n_nn))
        ops = build_chiral_fsim_block(q0, q1, beta=beta, alpha=alpha, phi=phi)
        u_circ = cirq.unitary(cirq.Circuit(ops))
        err = float(np.linalg.norm(u_exact - u_circ))
        max_err = max(max_err, err)
    assert max_err < 1e-14


def test_three_body_folding_and_4cnot_gadget_exact() -> None:
    qs = cirq.LineQubit.range(3)
    n_diag = np.zeros(8, dtype=np.float64)
    n_diag[7] = 1.0

    rng = np.random.default_rng(19)
    max_err = 0.0
    for _ in range(25):
        gamma = float(rng.uniform(-2.0, 2.0))
        t_val = float(rng.uniform(-2.0, 2.0))
        u_exact = np.diag(np.exp(1j * gamma * t_val * n_diag))
        ops: list[cirq.Operation] = []
        for idx in range(3):
            ops.append(cirq.rz(+gamma * (-0.25 * t_val)).on(qs[idx]))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            ops.append(cirq.CZPowGate(exponent=(gamma * 0.5 * t_val) / math.pi).on(qs[i], qs[j]))
        ops.extend(build_three_body_zzz_gadget(qs[0], qs[1], qs[2], gamma, t_val))
        u_circ = cirq.unitary(cirq.Circuit(ops))
        err = _up_to_global_phase_error(u_exact, u_circ)
        max_err = max(max_err, err)
    assert max_err < 1e-14


@pytest.mark.parametrize("size", [2, 3, 4, 5, 6])
def test_spanning_tree_w_state_prep_exact(size: int) -> None:
    qubits = cirq.LineQubit.range(size)
    chain_tree = {i: ([i + 1] if i + 1 < size else []) for i in range(size)}
    star_tree = {0: list(range(1, size)), **{i: [] for i in range(1, size)}}

    target = np.zeros(1 << size, dtype=np.complex128)
    for idx in range(size):
        target[1 << (size - 1 - idx)] = 1.0 / math.sqrt(float(size))

    sim = cirq.Simulator(dtype=np.complex128)
    for tree in (chain_tree, star_tree):
        circuit = build_stratified_w_prep_circuit(
            qubits=qubits,
            buckets=(tuple(range(size)),),
            bucket_trees=(tree,),
        )
        two_q = sum(1 for op in circuit.all_operations() if len(op.qubits) == 2)
        assert two_q == size - 1
        sv = sim.simulate(circuit, qubit_order=qubits).final_state_vector
        assert _state_infidelity(sv, target) < 1e-14


@pytest.mark.parametrize("m_qubits,k_budget", [(4, 1), (4, 2), (5, 2), (6, 3), (8, 3)])
def test_full_dicke_prep_exact(m_qubits: int, k_budget: int) -> None:
    qubits = cirq.LineQubit.range(m_qubits)
    circuit = build_full_dicke_prep_circuit(qubits, k_budget)
    sv = cirq.Simulator(dtype=np.complex128).simulate(circuit, qubit_order=qubits).final_state_vector
    sub = DickeSubspaceSimulator(m_qubits, k_budget)
    proj = sub.project_full_statevector(sv)
    expected = sub.initial_uniform_dicke_state()
    assert abs(float(np.sum(np.abs(proj) ** 2)) - 1.0) < 1e-13
    assert _state_infidelity(proj, expected) < 1e-13


def test_penalty_qubo_x_qaoa_cost_unitary_exact() -> None:
    inst = make_bridge_trap_2hop(num_candidates=6, budget_k=2, seed=3)
    q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
    qubits = cirq.LineQubit.range(6)
    gamma = 0.41
    params = np.array([gamma, 0.0], dtype=np.float64)
    circuit = build_penalty_qubo_x_qaoa_circuit(q_mat, qubits, params, p_layers=1)

    dim = 1 << 6
    indices = np.arange(dim, dtype=np.uint32)
    shifts = np.arange(5, -1, -1, dtype=np.uint32)
    bits = ((indices[:, None] >> shifts[None, :]) & 1).astype(np.float64)
    energies = np.sum((bits @ q_mat) * bits, axis=1)
    expected_sv = np.exp(-1j * gamma * energies) / math.sqrt(float(dim))

    sv = cirq.Simulator(dtype=np.complex128).simulate(circuit, qubit_order=qubits).final_state_vector
    assert _state_infidelity(sv, expected_sv) < 1e-13


@pytest.mark.parametrize(
    "m_qubits,k_budget,use_triples,use_stratified,use_cd,param_mode",
    [
        (6, 2, False, True, True, "4p"),
        (8, 2, False, True, True, "4p"),
        (8, 2, False, False, False, "2p"),
        (12, 3, True, True, True, "5p"),
        (12, 3, True, True, False, "5p"),
        (12, 3, True, False, False, "2p"),
        (16, 4, True, True, True, "5p"),
    ],
)
def test_subspace_simulator_matches_qsimcirq(
    m_qubits: int,
    k_budget: int,
    use_triples: bool,
    use_stratified: bool,
    use_cd: bool,
    param_mode: str,
) -> None:
    if use_triples:
        inst = make_synergy_cliff_3hop(num_candidates=m_qubits, budget_k=k_budget, seed=17)
    else:
        inst = make_bridge_trap_2hop(num_candidates=m_qubits, budget_k=k_budget, seed=17)

    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    buckets = partition_bridge_aware_buckets(inst)
    ring_edges = [(i, (i + 1) % m_qubits) for i in range(m_qubits)]
    ring_edges.extend((i, (i + 2) % m_qubits) for i in range(0, m_qubits, 2))
    inter_colors, intra_colors = build_2d_grid_mixer_coloring(
        ring_edges, buckets, add_kk_quotient=True
    )
    long_edges = tuple((u, v) for u, v, _ in folded.j_eff_edges[:2])

    spec = QBridgeCircuitSpec(
        num_qubits=m_qubits,
        budget_k=k_budget,
        p_layers=2,
        buckets=buckets,
        inter_edge_colors=inter_colors,
        intra_edge_colors=intra_colors,
        long_range_cost_edges=long_edges,
        use_chiral_cd=use_cd,
        use_stratified_w=use_stratified,
        include_triples=use_triples,
        param_mode=param_mode,
    )

    params = initial_adiabatic_cd_params(p_layers=2, param_mode=param_mode)
    if param_mode in ("4p", "5p"):
        params[1] = -0.37

    sub = DickeSubspaceSimulator(m_qubits, k_budget)
    psi_sub = sub.simulate_qbridge(folded, params, spec)

    qubits = cirq.LineQubit.range(m_qubits)
    circuit = build_qbridge_circuit(folded, qubits, params, spec, measure=False)

    cirq_f64 = cirq.Simulator(dtype=np.complex128)
    psi_f64 = cirq_f64.simulate(circuit, qubit_order=qubits).final_state_vector
    psi_proj_f64 = sub.project_full_statevector(psi_f64)
    assert abs(float(np.sum(np.abs(psi_proj_f64) ** 2)) - 1.0) < 1e-12
    assert _state_infidelity(psi_sub, psi_proj_f64) < 1e-12

    qsim = qsimcirq.QSimSimulator(qsim_options=qsimcirq.QSimOptions(cpu_threads=4))
    psi_qsim = qsim.simulate(circuit, qubit_order=qubits).final_state_vector
    psi_proj_qsim = sub.project_full_statevector(psi_qsim)
    assert abs(float(np.sum(np.abs(psi_proj_qsim) ** 2)) - 1.0) < 1e-5
    assert _state_infidelity(psi_sub, psi_proj_qsim) < 1e-5


def test_trap2_bridge_aware_and_adversarial_same_bucket_zero_obstruction() -> None:
    inst = make_synergy_cliff_3hop(num_candidates=12, budget_k=3, seed=42)
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    sub = DickeSubspaceSimulator(12, 3)
    energies = evaluate_batch_objectives(inst, sub.basis_bitstrings)
    opt_val = float(np.max(energies))
    opt_mask = sub.indices_to_mask(inst.gold_indices)

    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")

    buckets_ba = partition_bridge_aware_buckets(inst)
    gold_buckets = {
        b_idx for b_idx, b in enumerate(buckets_ba) for g in inst.gold_indices if g in b
    }
    assert len(gold_buckets) == 3

    _, _, grid_edges_ba = place_bridge_aware_2d_grid(dev, inst, buckets_ba)
    inter_ba, intra_ba = build_2d_grid_mixer_coloring(grid_edges_ba, buckets_ba)
    spec_ba = QBridgeCircuitSpec(
        num_qubits=12,
        budget_k=3,
        p_layers=2,
        buckets=buckets_ba,
        inter_edge_colors=inter_ba,
        intra_edge_colors=intra_ba,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=True,
        param_mode="5p",
    )
    opt_ba = optimize_qbridge_parameters(
        inst, folded, spec_ba, objective_mode="cvar", cvar_alpha=0.20, num_restarts=4, maxiter=160, seed=0
    )
    state_ba = sub.simulate_qbridge(folded, opt_ba.best_params, spec_ba)
    metrics_ba = sub.distribution_metrics(state_ba, inst, opt_val, optimal_mask=opt_mask)
    assert metrics_ba["optimal_hit_probability"] > 0.05

    buckets_adv = partition_adversarial_same_bucket(inst)
    assert all(g in buckets_adv[0] for g in inst.gold_indices)
    _, _, grid_edges_adv = place_bridge_aware_2d_grid(dev, inst, buckets_adv)
    inter_adv, intra_adv = build_2d_grid_mixer_coloring(grid_edges_adv, buckets_adv)
    spec_adv = QBridgeCircuitSpec(
        num_qubits=12,
        budget_k=3,
        p_layers=2,
        buckets=buckets_adv,
        inter_edge_colors=inter_adv,
        intra_edge_colors=intra_adv,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=True,
        param_mode="5p",
    )
    opt_adv = optimize_qbridge_parameters(
        inst, folded, spec_adv, objective_mode="cvar", cvar_alpha=0.20, num_restarts=4, maxiter=180, seed=0
    )
    state_adv = sub.simulate_qbridge(folded, opt_adv.best_params, spec_adv)
    metrics_adv = sub.distribution_metrics(state_adv, inst, opt_val, optimal_mask=opt_mask)
    assert metrics_adv["optimal_hit_probability"] > 0.03


def test_dicke_falqon_monotone_improvement_and_circuit_match() -> None:
    inst = make_bridge_trap_2hop(num_candidates=8, budget_k=2, seed=5)
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    buckets = partition_bridge_aware_buckets(inst)
    ring_edges = [(i, (i + 1) % 8) for i in range(8)]
    inter_c, intra_c = build_2d_grid_mixer_coloring(ring_edges, buckets, add_kk_quotient=True)
    spec = QBridgeCircuitSpec(
        num_qubits=8,
        budget_k=2,
        p_layers=4,
        buckets=buckets,
        inter_edge_colors=inter_c,
        intra_edge_colors=intra_c,
        use_chiral_cd=False,
        use_stratified_w=True,
        include_triples=False,
        param_mode="2p",
    )
    res = run_dicke_falqon_schedule(inst, folded, spec, num_layers=4, dt=0.12)
    assert res.mode == "falqon"
    assert res.best_expected_objective > res.history[0]

    sub = DickeSubspaceSimulator(8, 2)
    psi_sub = sub.simulate_qbridge(folded, res.best_params, spec)
    qubits = cirq.LineQubit.range(8)
    circ = build_qbridge_circuit(folded, qubits, res.best_params, spec, measure=False)
    psi_full = cirq.Simulator(dtype=np.complex128).simulate(circ, qubit_order=qubits).final_state_vector
    assert _state_infidelity(psi_sub, sub.project_full_statevector(psi_full)) < 1e-12


def test_live_willow_pink_and_weber_qvm_compilation_and_execution() -> None:
    inst = make_bridge_trap_2hop(num_candidates=12, budget_k=3, seed=9)
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    buckets = partition_bridge_aware_buckets(inst)
    sub = DickeSubspaceSimulator(12, 3)
    energies = evaluate_batch_objectives(inst, sub.basis_bitstrings)
    opt_val = float(np.max(energies))

    assert isinstance(
        get_target_gateset_for_processor("willow_pink"),
        cirq_google.GoogleCZTargetGateset,
    )
    assert isinstance(
        get_target_gateset_for_processor("weber"),
        cirq.SqrtIswapTargetGateset,
    )

    for processor_id, expected_gateset in (
        ("willow_pink", "GoogleCZTargetGateset"),
        ("weber", "SqrtIswapTargetGateset"),
    ):
        dev = cirq_google.engine.create_device_from_processor_id(processor_id)
        grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
        inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
        spec = QBridgeCircuitSpec(
            num_qubits=12,
            budget_k=3,
            p_layers=2,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            use_chiral_cd=True,
            use_stratified_w=True,
            include_triples=False,
            param_mode="4p",
        )
        opt = optimize_qbridge_parameters(
            inst, folded, spec, objective_mode="cvar", cvar_alpha=0.20, num_restarts=2, maxiter=80, seed=1
        )
        circuit = build_qbridge_circuit(
            folded, grid_qubits, opt.best_params, spec, bucket_trees=trees, measure=True
        )
        compiled, swap_count = compile_for_google_processor(circuit, processor_id)
        assert swap_count == 0
        dev.validate_circuit(compiled)

        if processor_id == "willow_pink":
            for op in compiled.all_operations():
                if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate):
                    assert isinstance(op.gate, cirq.CZPowGate)
        else:
            for op in compiled.all_operations():
                if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate):
                    assert isinstance(op.gate, cirq.ISwapPowGate)

        cfg_noisy = QVMRunConfig(
            backend="qvm_noisy",
            processor_id=processor_id,
            num_shots=512,
            cpu_threads=4,
            seed=42,
            compile_to_device=True,
        )
        res = run_qvm_experiment(circuit, inst, opt_val, cfg_noisy)
        assert res.target_gateset_name == expected_gateset
        assert res.routed_swap_count == 0
        assert res.compiled_two_qubit_gates > 0
        assert res.projected_continuous_fsim_gates > 0
        assert res.postselection_survival_rate > 0.25
        assert res.postselected_approx_ratio >= res.raw_approx_ratio

        cfg_noiseless = QVMRunConfig(
            backend="qsim_noiseless",
            processor_id=processor_id,
            num_shots=256,
            cpu_threads=4,
            seed=42,
            compile_to_device=True,
        )
        res_clean = run_qvm_experiment(circuit, inst, opt_val, cfg_noiseless)
        assert res_clean.postselection_survival_rate == 1.0


def test_willow_pink_large_scale_2d_placement_and_compilation() -> None:
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    for m_qubits, k_budget, p_layers in ((20, 4, 2), (50, 8, 3), (100, 10, 3)):
        inst = make_random_frustrated_instance(
            num_candidates=m_qubits,
            budget_k=k_budget,
            degree=4,
            frustration_ratio=0.4,
            num_triples=0,
            seed=7,
        )
        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        buckets = partition_bridge_aware_buckets(inst)
        grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
        assert len(set(grid_qubits)) == m_qubits
        inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
        spec = QBridgeCircuitSpec(
            num_qubits=m_qubits,
            budget_k=k_budget,
            p_layers=p_layers,
            buckets=buckets,
            inter_edge_colors=inter_c,
            intra_edge_colors=intra_c,
            use_chiral_cd=True,
            use_stratified_w=True,
            include_triples=False,
            param_mode="4p",
        )
        params = initial_adiabatic_cd_params(p_layers=p_layers, param_mode="4p")
        circuit = build_qbridge_circuit(
            folded, grid_qubits, params, spec, bucket_trees=trees, measure=True
        )
        compiled, swap_count = compile_for_google_processor(circuit, "willow_pink")
        assert swap_count == 0
        dev.validate_circuit(compiled)
        fid = estimate_compiled_fidelity(compiled, "willow_pink")
        assert fid["compiled_2q_gates"] > 0
        if m_qubits == 20:
            assert fid["compiled_2q_gates"] < 300
        if m_qubits == 50:
            assert fid["compiled_2q_gates"] < 1200


def test_subspace_simulator_scales_to_28q_dicke() -> None:
    sub = DickeSubspaceSimulator(28, 5)
    assert sub.dim == 98280
    inst = make_random_frustrated_instance(
        num_candidates=28,
        budget_k=5,
        degree=4,
        frustration_ratio=0.4,
        num_triples=4,
        seed=3,
    )
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    buckets = partition_bridge_aware_buckets(inst)
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    _, _, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
    inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
    spec = QBridgeCircuitSpec(
        num_qubits=28,
        budget_k=5,
        p_layers=1,
        buckets=buckets,
        inter_edge_colors=inter_c,
        intra_edge_colors=intra_c,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=True,
        param_mode="5p",
    )
    params = initial_adiabatic_cd_params(p_layers=1, param_mode="5p")
    psi = sub.simulate_qbridge(folded, params, spec)
    assert abs(float(np.sum(np.abs(psi) ** 2)) - 1.0) < 1e-12


def test_routecqc_preserves_logical_measurement_ordering() -> None:
    inst = make_synergy_cliff_3hop(num_candidates=8, budget_k=3, seed=21)
    folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
    buckets = partition_bridge_aware_buckets(inst)
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(dev, inst, buckets)
    inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
    spec = QBridgeCircuitSpec(
        num_qubits=8,
        budget_k=3,
        p_layers=1,
        buckets=buckets,
        inter_edge_colors=inter_c,
        intra_edge_colors=intra_c,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=True,
        param_mode="5p",
    )
    params = initial_adiabatic_cd_params(p_layers=1, param_mode="5p")
    circuit = build_qbridge_circuit(
        folded, grid_qubits, params, spec, bucket_trees=trees, measure=True
    )
    compiled, _ = compile_for_google_processor(circuit, "willow_pink")
    dev.validate_circuit(compiled)

    sub = DickeSubspaceSimulator(8, 3)
    energies = evaluate_batch_objectives(inst, sub.basis_bitstrings)
    opt_val = float(np.max(energies))
    psi_sub = sub.simulate_qbridge(folded, params, spec)
    exact_mean = sub.expected_objective(psi_sub, energies)

    cfg = QVMRunConfig(
        backend="qsim_noiseless",
        processor_id="willow_pink",
        num_shots=2048,
        cpu_threads=4,
        seed=123,
        compile_to_device=True,
    )
    res = run_qvm_experiment(circuit, inst, opt_val, cfg)
    assert res.postselection_survival_rate == 1.0
    assert abs(res.raw_mean_objective - exact_mean) < 0.08


def test_penalty_qubo_optimizer_and_unpolished_metrics() -> None:
    inst = make_bridge_trap_2hop(num_candidates=8, budget_k=2, seed=13)
    q_mat, _ = to_penalty_qubo(inst, penalty_multiplier=1.25)
    opt = optimize_penalty_qubo_parameters(
        inst, q_mat, p_layers=1, objective_mode="cvar", cvar_alpha=0.20, num_restarts=2, maxiter=40, seed=0
    )
    assert len(opt.best_params) == 2

    samples = np.array(
        [
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    sub = DickeSubspaceSimulator(8, 2)
    opt_val = float(np.max(evaluate_batch_objectives(inst, sub.basis_bitstrings)))
    m_out = evaluate_sampled_bitstrings(samples, inst, opt_val)
    assert m_out["total_shots"] == 3
    assert m_out["valid_shots"] == 1
    assert math.isclose(float(m_out["postselection_survival_rate"]), 1.0 / 3.0)
    assert float(m_out["postselected_mean_objective"]) > float(m_out["raw_mean_objective"])


def test_zero_comments_and_zero_docstrings_in_quantum_files() -> None:
    root = Path(__file__).resolve().parent.parent
    files = [
        root / "src" / "qbridge" / "circuits.py",
        root / "src" / "qbridge" / "subspace_sim.py",
        root / "src" / "qbridge" / "qvm_runner.py",
        root / "tests" / "test_quantum.py",
    ]
    for fpath in files:
        source = fpath.read_text(encoding="utf-8")
        with fpath.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                assert tok.type != tokenize.COMMENT, f"Comment found in {fpath}:{tok.start}"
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
