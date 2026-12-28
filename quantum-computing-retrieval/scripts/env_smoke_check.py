import importlib.metadata
import os
import platform
import statistics
import sys
import time
from collections import deque

import cirq
import cirq_google
import dimod
import dwave.samplers
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import qsimcirq
import rank_bm25
import scipy
import sentence_transformers
import sklearn
import torch
import datasets
from ortools.sat.python import cp_model


CORE_PACKAGES = [
    "cirq-core",
    "cirq-google",
    "qsimcirq",
    "numpy",
    "scipy",
    "ortools",
    "dimod",
    "dwave-samplers",
    "rank-bm25",
    "scikit-learn",
    "networkx",
    "matplotlib",
    "pandas",
    "datasets",
    "sentence-transformers",
    "torch",
    "pytest",
]


def collect_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in CORE_PACKAGES:
        versions[pkg] = importlib.metadata.version(pkg)
    return versions


def build_fsim_circuit(qubits: list[cirq.Qid], k_excitations: int) -> cirq.Circuit:
    ops: list[cirq.Operation] = []
    stride = max(1, len(qubits) // k_excitations)
    for idx in range(k_excitations):
        ops.append(cirq.X(qubits[idx * stride]))
    for offset in (0, 1):
        for i in range(offset, len(qubits) - 1, 2):
            ops.append(cirq.FSimGate(theta=0.35, phi=0.22)(qubits[i], qubits[i + 1]))
    return cirq.Circuit(ops)


def select_connected_chain(graph: nx.Graph, length: int) -> list[cirq.GridQubit]:
    nodes = sorted(graph.nodes())
    best_path: list[cirq.GridQubit] = []
    for start in nodes:
        visited: set[cirq.GridQubit] = {start}
        path: list[cirq.GridQubit] = [start]
        while len(path) < length:
            neighbors = sorted(n for n in graph.neighbors(path[-1]) if n not in visited)
            if not neighbors:
                break
            nxt = neighbors[0]
            visited.add(nxt)
            path.append(nxt)
        if len(path) == length:
            return path
        if len(path) > len(best_path):
            best_path = path
    return best_path


def select_bfs_subgraph(graph: nx.Graph, count: int) -> list[cirq.GridQubit]:
    start = sorted(graph.nodes())[0]
    visited: list[cirq.GridQubit] = [start]
    seen: set[cirq.GridQubit] = {start}
    queue: deque[cirq.GridQubit] = deque([start])
    while queue and len(visited) < count:
        curr = queue.popleft()
        for nbr in sorted(graph.neighbors(curr)):
            if nbr not in seen:
                seen.add(nbr)
                visited.append(nbr)
                queue.append(nbr)
                if len(visited) == count:
                    break
    return visited


def check_qsim_12q(cpu_threads: int) -> dict[str, float | int]:
    qubits = cirq.LineQubit.range(12)
    k_excitations = 3
    circuit_sv = build_fsim_circuit(qubits, k_excitations)
    simulator = qsimcirq.QSimSimulator(
        qsim_options=qsimcirq.QSimOptions(cpu_threads=cpu_threads)
    )

    t0 = time.perf_counter()
    sv_result = simulator.simulate(circuit_sv)
    sv_sec = time.perf_counter() - t0

    amplitudes = sv_result.final_state_vector
    probs = np.abs(amplitudes) ** 2
    indices = np.arange(len(probs), dtype=np.uint32)
    hamming_weights = np.bitwise_count(indices)
    subspace_prob = float(probs[hamming_weights == k_excitations].sum())
    assert abs(subspace_prob - 1.0) < 1e-6

    circuit_meas = circuit_sv + cirq.Circuit(cirq.measure(*qubits, key="m"))
    t1 = time.perf_counter()
    sample_result = simulator.run(circuit_meas, repetitions=1024)
    sample_sec = time.perf_counter() - t1

    samples = sample_result.measurements["m"]
    valid_shots = int((samples.sum(axis=1) == k_excitations).sum())
    assert valid_shots == 1024

    return {
        "qubits": 12,
        "k": k_excitations,
        "statevector_sec": sv_sec,
        "sampling_1024_sec": sample_sec,
        "subspace_prob": subspace_prob,
        "valid_shots": valid_shots,
    }


def inspect_noise_injection(processor_id: str) -> dict[str, bool]:
    props = cirq_google.engine.load_device_noise_properties(processor_id)
    noise_model = cirq_google.NoiseModelFromGoogleNoiseProperties(props)
    device = cirq_google.engine.create_device_from_processor_id(processor_id)
    q0, q1 = sorted(device.metadata.nx_graph.edges())[0]
    results: dict[str, bool] = {}
    for label, gate in (
        ("CZ", cirq.CZ),
        ("ISWAP**0.5", cirq.ISWAP**0.5),
        ("SYC", cirq_google.SYC),
    ):
        noisy_moments = noise_model.noisy_moment(
            cirq.Moment(gate(q0, q1)), system_qubits=[q0, q1]
        )
        has_2q_error = any(
            len(op.qubits) == 2 and op.gate != gate
            for moment in noisy_moments
            for op in moment.operations
        )
        results[label] = has_2q_error
    return results


def check_qvm_processor(
    processor_id: str,
    target_gateset: cirq.CompilationTargetGateset,
    cpu_threads: int,
    n_qubits: int,
    k_excitations: int,
    repetitions: int,
) -> dict[str, object]:
    t0 = time.perf_counter()
    engine = cirq_google.engine.create_default_noisy_quantum_virtual_machine(
        processor_id=processor_id,
        simulator_class=qsimcirq.QSimSimulator,
        qsim_options=qsimcirq.QSimOptions(cpu_threads=cpu_threads),
    )
    init_sec = time.perf_counter() - t0

    processor = engine.get_processor(processor_id)
    device = processor.get_device()
    graph = device.metadata.nx_graph
    props = cirq_google.engine.load_device_noise_properties(processor_id)

    chain = select_connected_chain(graph, n_qubits)
    if len(chain) < n_qubits:
        chain = select_bfs_subgraph(graph, n_qubits)

    q0, q1 = chain[0], chain[1]
    native_fsim_accepted = True
    try:
        device.validate_circuit(
            cirq.Circuit(
                cirq.FSimGate(0.35, 0.22)(q0, q1),
                cirq.measure(q0, q1, key="m"),
            )
        )
    except ValueError:
        native_fsim_accepted = False

    raw_circuit = build_fsim_circuit(chain, k_excitations) + cirq.Circuit(
        cirq.measure(*chain, key="m")
    )
    t1 = time.perf_counter()
    compiled = cirq.optimize_for_target_gateset(raw_circuit, gateset=target_gateset)
    device.validate_circuit(compiled)
    compile_sec = time.perf_counter() - t1

    two_q_ops = [
        op
        for op in compiled.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    ]

    t2 = time.perf_counter()
    result = processor.get_sampler().run(compiled, repetitions=repetitions)
    run_sec = time.perf_counter() - t2

    samples = result.measurements["m"]
    post_selected = int((samples.sum(axis=1) == k_excitations).sum())
    retention_rate = post_selected / repetitions

    pauli_medians: dict[str, float] = {}
    grouped: dict[str, list[float]] = {}
    for op_id, err in props.gate_pauli_errors.items():
        grouped.setdefault(op_id.gate_type.__name__, []).append(err)
    for gname, vals in sorted(grouped.items()):
        pauli_medians[gname] = round(statistics.median(vals), 6)

    return {
        "processor_id": processor_id,
        "total_qubits": len(device.metadata.qubit_set),
        "total_edges": graph.number_of_edges(),
        "target_gatesets": [
            type(tg).__name__ for tg in device.metadata.compilation_target_gatesets
        ],
        "selected_target_gateset": type(target_gateset).__name__,
        "native_fsim_accepted": native_fsim_accepted,
        "noise_injection_2q": inspect_noise_injection(processor_id),
        "median_t1_ns": round(statistics.median(props.t1_ns.values()), 1),
        "median_readout_p10": round(
            statistics.median(v[0] for v in props.readout_errors.values()), 5
        ),
        "median_readout_p01": round(
            statistics.median(v[1] for v in props.readout_errors.values()), 5
        ),
        "median_pauli_errors": pauli_medians,
        "test_qubits": len(chain),
        "compiled_2q_gates": len(two_q_ops),
        "compiled_depth": len(compiled),
        "init_sec": round(init_sec, 4),
        "compile_sec": round(compile_sec, 4),
        "sample_sec": round(run_sec, 4),
        "repetitions": repetitions,
        "post_selected_valid_k": post_selected,
        "post_selection_retention": round(retention_rate, 4),
    }


def check_classical_baselines() -> dict[str, object]:
    t0 = time.perf_counter()
    model = cp_model.CpModel()
    n_items = 12
    k_select = 3
    x = [model.new_bool_var(f"x_{i}") for i in range(n_items)]
    model.add(sum(x) == k_select)
    rel = [10, 9, 8, 2, 2, 2, 1, 1, 1, 1, 1, 1]
    synergy_pairs = [(3, 4, 25), (4, 5, 25), (3, 5, 25)]
    obj_terms = [rel[i] * x[i] for i in range(n_items)]
    for i, j, weight in synergy_pairs:
        y = model.new_bool_var(f"y_{i}_{j}")
        model.add(y <= x[i])
        model.add(y <= x[j])
        model.add(y >= x[i] + x[j] - 1)
        obj_terms.append(weight * y)
    model.maximize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 2
    status = solver.solve(model)
    assert status == cp_model.OPTIMAL
    chosen = [i for i in range(n_items) if solver.value(x[i]) == 1]
    assert chosen == [3, 4, 5]
    cpsat_sec = time.perf_counter() - t0

    bqm = dimod.BinaryQuadraticModel("BINARY")
    penalty = 40.0
    for i in range(n_items):
        bqm.add_linear(i, -float(rel[i]) + penalty * (1.0 - 2.0 * k_select))
    for i in range(n_items):
        for j in range(i + 1, n_items):
            bqm.add_quadratic(i, j, 2.0 * penalty)
    for i, j, weight in synergy_pairs:
        bqm.add_quadratic(i, j, -float(weight))
    bqm.offset += penalty * (k_select**2)

    t1 = time.perf_counter()
    sa_sampleset = dwave.samplers.SimulatedAnnealingSampler().sample(
        bqm, num_reads=64, seed=42
    )
    sa_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    tabu_sampleset = dwave.samplers.TabuSampler().sample(
        bqm, num_reads=16, timeout=50, seed=42
    )
    tabu_sec = time.perf_counter() - t2

    t3 = time.perf_counter()
    corpus = [
        "alpha bridge entity connects gamma theorem to quantum retrieval",
        "beta unrelated document about classical database storage",
        "gamma theorem proves multi hop evidence selection hardness",
    ]
    bm25 = rank_bm25.BM25Okapi([doc.split() for doc in corpus])
    scores = bm25.get_scores("quantum retrieval multi hop".split())
    assert int(np.argmax(scores)) in (0, 2)
    bm25_sec = time.perf_counter() - t3

    torch_val = float((torch.ones(4) * 2.0).sum().item())
    assert torch_val == 8.0

    return {
        "ortools_cpsat_sec": round(cpsat_sec, 4),
        "ortools_optimal_subset": chosen,
        "ortools_optimal_obj": int(solver.objective_value),
        "dwave_sa_sec": round(sa_sec, 4),
        "dwave_sa_best_energy": round(float(sa_sampleset.first.energy), 2),
        "dwave_tabu_sec": round(tabu_sec, 4),
        "dwave_tabu_best_energy": round(float(tabu_sampleset.first.energy), 2),
        "bm25_sec": round(bm25_sec, 5),
        "bm25_top_idx": int(np.argmax(scores)),
        "torch_mps_available": bool(torch.backends.mps.is_available()),
        "aux_imports_ok": all(
            mod is not None
            for mod in (scipy, sklearn, nx, matplotlib, pd, datasets, sentence_transformers, pytest)
        ),
    }


def main() -> None:
    cpu_threads = int(os.environ.get("QSIM_CPU_THREADS", "4"))
    print("PYTHON:", sys.version.split()[0], platform.platform(), platform.machine())
    print("VERSIONS:", collect_versions())
    print("VIRTUAL_PROCESSORS:", cirq_google.engine.list_virtual_processors())

    qsim_res = check_qsim_12q(cpu_threads=cpu_threads)
    print("QSIM_12Q:", qsim_res)

    willow_res = check_qvm_processor(
        processor_id="willow_pink",
        target_gateset=cirq_google.GoogleCZTargetGateset(),
        cpu_threads=cpu_threads,
        n_qubits=12,
        k_excitations=3,
        repetitions=512,
    )
    print("QVM_WILLOW_PINK:", willow_res)

    weber_res = check_qvm_processor(
        processor_id="weber",
        target_gateset=cirq.SqrtIswapTargetGateset(),
        cpu_threads=cpu_threads,
        n_qubits=12,
        k_excitations=3,
        repetitions=512,
    )
    print("QVM_WEBER:", weber_res)

    classical_res = check_classical_baselines()
    print("CLASSICAL_BASELINES:", classical_res)
    print("SMOKE_CHECK_STATUS: PASS")


if __name__ == "__main__":
    main()
