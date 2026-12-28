from collections import deque
from dataclasses import dataclass
import math
import statistics
import time
from typing import Sequence

import cirq
import cirq_google
import networkx as nx
import numpy as np
import qsimcirq

from qbridge.hamiltonian import MHMFInstance, evaluate_batch_objectives


@dataclass(frozen=True)
class QVMRunConfig:
    backend: str = "qsim_noiseless"
    processor_id: str = "willow_pink"
    num_shots: int = 1024
    cpu_threads: int = 4
    seed: int = 42
    compile_to_device: bool = True


@dataclass(frozen=True)
class QVMRunResult:
    backend: str
    processor_id: str
    target_gateset_name: str
    num_qubits: int
    compiled_two_qubit_gates: int
    compiled_single_qubit_gates: int
    compiled_depth: int
    projected_continuous_fsim_gates: int
    routed_swap_count: int
    total_shots: int
    valid_shots: int
    postselection_survival_rate: float
    raw_mean_objective: float
    raw_approx_ratio: float
    postselected_mean_objective: float
    postselected_approx_ratio: float
    best_of_shots_objective: float
    best_of_shots_approx_ratio: float
    best_of_shots_bitstring: tuple[int, ...]
    optimal_hit_probability: float
    tts_99_shots: float
    runtime_seconds: float


def get_target_gateset_for_processor(
    processor_id: str,
) -> cirq.CompilationTargetGateset:
    if processor_id == "willow_pink":
        return cirq_google.GoogleCZTargetGateset()
    if processor_id in ("weber", "rainbow"):
        return cirq.SqrtIswapTargetGateset()
    raise ValueError(f"Unsupported Google processor_id: {processor_id}")


def select_compact_grid_patch(
    graph: nx.Graph,
    num_qubits: int,
) -> list[cirq.GridQubit]:
    all_nodes = sorted(graph.nodes())
    if num_qubits > len(all_nodes):
        raise ValueError(
            f"Requested {num_qubits} qubits but device only has {len(all_nodes)}"
        )
    if num_qubits == len(all_nodes):
        return list(all_nodes)

    mean_r = sum(q.row for q in all_nodes) / float(len(all_nodes))
    mean_c = sum(q.col for q in all_nodes) / float(len(all_nodes))

    def dist_center(q: cirq.GridQubit) -> float:
        return (q.row - mean_r) ** 2 + (q.col - mean_c) ** 2

    start = min(all_nodes, key=lambda q: (dist_center(q), -graph.degree(q), q))
    patch: list[cirq.GridQubit] = [start]
    patch_set: set[cirq.GridQubit] = {start}

    while len(patch) < num_qubits:
        frontier: set[cirq.GridQubit] = set()
        for q in patch:
            for nbr in graph.neighbors(q):
                if nbr not in patch_set:
                    frontier.add(nbr)
        if not frontier:
            raise ValueError(
                f"Device graph disconnected before reaching {num_qubits} qubits"
            )
        nxt = min(
            frontier,
            key=lambda q: (
                -sum(1 for nbr in graph.neighbors(q) if nbr in patch_set),
                dist_center(q),
                -graph.degree(q),
                q,
            ),
        )
        patch.append(nxt)
        patch_set.add(nxt)

    return patch


def _is_connected_subset(
    graph: nx.Graph,
    nodes: set[cirq.GridQubit],
) -> bool:
    if len(nodes) <= 1:
        return True
    start = next(iter(nodes))
    visited = {start}
    queue: deque[cirq.GridQubit] = deque([start])
    while queue:
        curr = queue.popleft()
        for nbr in graph.neighbors(curr):
            if nbr in nodes and nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)
    return len(visited) == len(nodes)


def _carve_connected_tile(
    sub: nx.Graph,
    remaining: set[cirq.GridQubit],
    size: int,
) -> list[cirq.GridQubit] | None:
    if size == len(remaining):
        return sorted(remaining)

    rem_list = sorted(remaining)
    mean_r = sum(q.row for q in rem_list) / float(len(rem_list))
    mean_c = sum(q.col for q in rem_list) / float(len(rem_list))

    def rem_deg(q: cirq.GridQubit) -> int:
        return sum(1 for nbr in sub.neighbors(q) if nbr in remaining)

    def edge_dist(q: cirq.GridQubit) -> float:
        return (q.row - mean_r) ** 2 + (q.col - mean_c) ** 2

    seed_candidates = sorted(
        rem_list,
        key=lambda q: (rem_deg(q), -edge_dist(q), q),
    )

    for seed in seed_candidates:
        if not _is_connected_subset(sub, remaining - {seed}):
            continue
        tile: list[cirq.GridQubit] = [seed]
        tile_set: set[cirq.GridQubit] = {seed}
        rem_curr = remaining - {seed}

        while len(tile) < size:
            frontier = sorted(
                {
                    nbr
                    for q in tile
                    for nbr in sub.neighbors(q)
                    if nbr in rem_curr
                }
            )
            valid = [
                cand
                for cand in frontier
                if _is_connected_subset(sub, rem_curr - {cand})
            ]
            if not valid:
                break
            nxt = min(
                valid,
                key=lambda cand: (
                    -sum(1 for nbr in sub.neighbors(cand) if nbr in tile_set),
                    sum(1 for nbr in sub.neighbors(cand) if nbr in rem_curr),
                    -edge_dist(cand),
                    cand,
                ),
            )
            tile.append(nxt)
            tile_set.add(nxt)
            rem_curr.remove(nxt)

        if len(tile) == size:
            return tile
    return None


def _partition_patch_into_connected_tiles(
    graph: nx.Graph,
    patch: Sequence[cirq.GridQubit],
    target_sizes: Sequence[int],
) -> list[list[cirq.GridQubit]]:
    sub = graph.subgraph(patch)
    remaining = set(patch)
    k = len(target_sizes)
    tiles: list[list[cirq.GridQubit]] = []

    for b_idx, size in enumerate(target_sizes):
        if b_idx == k - 1:
            tile = sorted(remaining)
            if len(tile) != size or not _is_connected_subset(sub, set(tile)):
                raise ValueError("Final grid tile failed connectivity check")
            tiles.append(tile)
            remaining.clear()
            continue

        carved = _carve_connected_tile(sub, remaining, size)
        if carved is None:
            order_nodes: list[cirq.GridQubit] = []
            start = min(remaining, key=lambda q: (sub.degree(q), q))
            queue: deque[cirq.GridQubit] = deque([start])
            seen = {start}
            while queue and len(order_nodes) < size:
                curr = queue.popleft()
                order_nodes.append(curr)
                for nbr in sorted(sub.neighbors(curr)):
                    if nbr in remaining and nbr not in seen:
                        seen.add(nbr)
                        queue.append(nbr)
            carved = order_nodes[:size]
        tiles.append(carved)
        remaining -= set(carved)

    return tiles


def _build_coupling_weight_matrix(instance: MHMFInstance) -> np.ndarray:
    m = instance.num_candidates
    b_raw = np.asarray(instance.bridge_synergy, dtype=np.float64)
    r_raw = np.asarray(instance.redundancy, dtype=np.float64)
    b_sym = 0.5 * (b_raw + b_raw.T)
    r_sym = 0.5 * (r_raw + r_raw.T)
    j_eff = float(instance.lambda_syn) * b_sym - float(instance.lambda_red) * r_sym
    np.fill_diagonal(j_eff, 0.0)
    if instance.lambda_3 != 0.0:
        for ti, tj, tl, t_val in instance.triples:
            half_t = 0.5 * float(instance.lambda_3 * t_val)
            j_eff[ti, tj] += half_t
            j_eff[tj, ti] += half_t
            j_eff[ti, tl] += half_t
            j_eff[tl, ti] += half_t
            j_eff[tj, tl] += half_t
            j_eff[tl, tj] += half_t
    np.fill_diagonal(j_eff, 0.0)
    return np.abs(j_eff)


def place_bridge_aware_2d_grid(
    device: cirq_google.GridDevice,
    instance: MHMFInstance,
    buckets: Sequence[Sequence[int]],
) -> tuple[list[cirq.GridQubit], list[dict[int, list[int]]], list[tuple[int, int]]]:
    m = instance.num_candidates
    k = len(buckets)
    graph = device.metadata.nx_graph
    patch = select_compact_grid_patch(graph, m)
    bucket_sizes = [len(b) for b in buckets]
    if sum(bucket_sizes) != m:
        raise ValueError("Buckets must sum to num_candidates")

    tiles = _partition_patch_into_connected_tiles(graph, patch, bucket_sizes)

    weights = _build_coupling_weight_matrix(instance)
    bucket_coupling = np.zeros((k, k), dtype=np.float64)
    for ba in range(k):
        for bb in range(ba + 1, k):
            total_w = float(
                sum(weights[u, v] for u in buckets[ba] for v in buckets[bb])
            )
            bucket_coupling[ba, bb] = total_w
            bucket_coupling[bb, ba] = total_w

    tile_adj = np.zeros((k, k), dtype=np.float64)
    for ta in range(k):
        set_ta = set(tiles[ta])
        for tb in range(ta + 1, k):
            cnt = sum(
                1
                for qa in set_ta
                for nbr in graph.neighbors(qa)
                if nbr in tiles[tb]
            )
            tile_adj[ta, tb] = float(cnt)
            tile_adj[tb, ta] = float(cnt)

    tile_for_bucket = list(range(k))
    improved = True
    while improved:
        improved = False
        best_gain = 1e-12
        best_pair: tuple[int, int] | None = None
        for ba in range(k):
            for bb in range(ba + 1, k):
                if bucket_sizes[ba] != bucket_sizes[bb]:
                    continue
                ta = tile_for_bucket[ba]
                tb = tile_for_bucket[bb]
                before = 0.0
                after = 0.0
                for bc in range(k):
                    if bc == ba or bc == bb:
                        continue
                    tc = tile_for_bucket[bc]
                    before += (
                        bucket_coupling[ba, bc] * tile_adj[ta, tc]
                        + bucket_coupling[bb, bc] * tile_adj[tb, tc]
                    )
                    after += (
                        bucket_coupling[ba, bc] * tile_adj[tb, tc]
                        + bucket_coupling[bb, bc] * tile_adj[ta, tc]
                    )
                if after - before > best_gain:
                    best_gain = after - before
                    best_pair = (ba, bb)
        if best_pair is not None:
            ba, bb = best_pair
            tile_for_bucket[ba], tile_for_bucket[bb] = (
                tile_for_bucket[bb],
                tile_for_bucket[ba],
            )
            improved = True

    grid_qubits: list[cirq.GridQubit] = [patch[0]] * m
    node_at_qubit: dict[cirq.GridQubit, int] = {}
    bucket_tiles: list[list[cirq.GridQubit]] = []
    for b_idx in range(k):
        tile = list(tiles[tile_for_bucket[b_idx]])
        bucket_tiles.append(tile)
        b_nodes = sorted(
            [int(u) for u in buckets[b_idx]],
            key=lambda u: (-float(np.sum(weights[u])), u),
        )
        tile_sorted = sorted(
            tile,
            key=lambda q: (
                -sum(1 for nbr in graph.neighbors(q) if nbr in patch and nbr not in tile),
                -sum(1 for nbr in graph.neighbors(q) if nbr in tile),
                q,
            ),
        )
        for node, q in zip(b_nodes, tile_sorted):
            grid_qubits[node] = q
            node_at_qubit[q] = node

    patch_set = set(patch)
    patch_neighbors: dict[cirq.GridQubit, list[cirq.GridQubit]] = {
        q: [nbr for nbr in graph.neighbors(q) if nbr in patch_set]
        for q in patch
    }

    swap_improved = True
    rounds = 0
    while swap_improved and rounds < 30:
        swap_improved = False
        rounds += 1
        for b_idx in range(k):
            b_nodes = [int(u) for u in buckets[b_idx]]
            for idx_a in range(len(b_nodes)):
                u = b_nodes[idx_a]
                qu = grid_qubits[u]
                for idx_b in range(idx_a + 1, len(b_nodes)):
                    v = b_nodes[idx_b]
                    qv = grid_qubits[v]
                    before = 0.0
                    after = 0.0
                    for nbr_q in patch_neighbors[qu]:
                        other = node_at_qubit[nbr_q]
                        if other == v:
                            continue
                        before += float(weights[u, other])
                        after += float(weights[v, other])
                    for nbr_q in patch_neighbors[qv]:
                        other = node_at_qubit[nbr_q]
                        if other == u:
                            continue
                        before += float(weights[v, other])
                        after += float(weights[u, other])
                    if after - before > 1e-12:
                        grid_qubits[u], grid_qubits[v] = qv, qu
                        node_at_qubit[qu] = v
                        node_at_qubit[qv] = u
                        swap_improved = True
                        qu = grid_qubits[u]

    intra_tile_bfs_trees: list[dict[int, list[int]]] = []
    for b_idx in range(k):
        tile_set = set(bucket_tiles[b_idx])
        tile_nodes = [node_at_qubit[q] for q in bucket_tiles[b_idx]]
        root = min(
            tile_nodes,
            key=lambda u: (
                -sum(1 for nbr in graph.neighbors(grid_qubits[u]) if nbr in tile_set),
                u,
            ),
        )
        tree: dict[int, list[int]] = {u: [] for u in tile_nodes}
        visited = {root}
        queue: deque[int] = deque([root])
        while queue:
            curr = queue.popleft()
            q_curr = grid_qubits[curr]
            nbr_nodes = sorted(
                node_at_qubit[nbr_q]
                for nbr_q in graph.neighbors(q_curr)
                if nbr_q in tile_set and node_at_qubit[nbr_q] not in visited
            )
            for child in nbr_nodes:
                visited.add(child)
                tree[curr].append(child)
                queue.append(child)
        if len(visited) != len(tile_nodes):
            raise ValueError(f"Tile {b_idx} is not connected on device grid")
        intra_tile_bfs_trees.append(tree)

    physical_2d_edges: list[tuple[int, int]] = []
    for i in range(m):
        qi = grid_qubits[i]
        for nbr_q in patch_neighbors[qi]:
            j = node_at_qubit[nbr_q]
            if i < j:
                physical_2d_edges.append((i, j))
    physical_2d_edges.sort()

    return grid_qubits, intra_tile_bfs_trees, physical_2d_edges


def _circuit_is_grid_adjacent(
    circuit: cirq.Circuit,
    graph: nx.Graph,
) -> bool:
    device_nodes = set(graph.nodes())
    for q in circuit.all_qubits():
        if q not in device_nodes:
            return False
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.MeasurementGate):
            continue
        if len(op.qubits) > 2:
            return False
        if len(op.qubits) == 2:
            q0, q1 = op.qubits
            if not graph.has_edge(q0, q1):
                return False
    return True


def _count_swaps(circuit: cirq.Circuit) -> int:
    count = 0
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.SwapPowGate) and math.isclose(
            abs(float(op.gate.exponent)) % 2.0, 1.0, abs_tol=1e-9
        ):
            count += 1
    return count


def _count_logical_2q_gates(circuit: cirq.Circuit) -> int:
    return sum(
        1
        for op in circuit.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )


def compile_for_google_processor(
    circuit: cirq.Circuit,
    processor_id: str,
) -> tuple[cirq.Circuit, int]:
    device = cirq_google.engine.create_device_from_processor_id(processor_id)
    graph = device.metadata.nx_graph
    target_gateset = get_target_gateset_for_processor(processor_id)

    circuit_qubits = sorted(circuit.all_qubits())
    device_nodes = set(graph.nodes())
    if all(q in device_nodes for q in circuit_qubits):
        placed_circuit = circuit
        placed_qubits = circuit_qubits
    else:
        patch = select_compact_grid_patch(graph, len(circuit_qubits))
        qmap = {old_q: new_q for old_q, new_q in zip(circuit_qubits, patch)}
        placed_circuit = circuit.transform_qubits(lambda q: qmap[q])
        placed_qubits = patch

    if _circuit_is_grid_adjacent(placed_circuit, graph):
        routed = placed_circuit
        routed_swap_count = 0
    else:
        sub_graph = graph.subgraph(placed_qubits)
        routing_graph = sub_graph if nx.is_connected(sub_graph) else graph
        router = cirq.RouteCQC(routing_graph)
        init_mapper = cirq.HardCodedInitialMapper({q: q for q in placed_qubits})
        routed, _, _ = router.route_circuit(
            placed_circuit, initial_mapper=init_mapper
        )
        routed_swap_count = _count_swaps(routed)

    compiled = cirq.optimize_for_target_gateset(routed, gateset=target_gateset)
    device.validate_circuit(compiled)
    return compiled, routed_swap_count


def estimate_compiled_fidelity(
    compiled: cirq.Circuit,
    processor_id: str,
    projected_fsim_gates: int | None = None,
    projected_fsim_error: float = 0.0014,
) -> dict[str, float]:
    props = cirq_google.engine.load_device_noise_properties(processor_id)
    grouped: dict[str, list[float]] = {}
    for op_id, err in props.gate_pauli_errors.items():
        grouped.setdefault(op_id.gate_type.__name__, []).append(float(err))

    if processor_id == "willow_pink":
        two_q_candidates = grouped.get("CZPowGate", grouped.get("CZ", [0.00344]))
    else:
        two_q_candidates = grouped.get("ISwapPowGate", [0.02116])
    median_2q_err = float(statistics.median(two_q_candidates))

    one_q_vals = grouped.get("PhasedXZGate", [0.000405])
    median_1q_err = float(statistics.median(one_q_vals))

    n_2q = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    n_1q = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 1 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    n_qubits = len(compiled.all_qubits())

    median_p10 = float(statistics.median(v[0] for v in props.readout_errors.values()))
    median_p01 = float(statistics.median(v[1] for v in props.readout_errors.values()))
    avg_ro = 0.5 * (median_p10 + median_p01)

    gate_fid_2q = (1.0 - median_2q_err) ** n_2q
    gate_fid_all = gate_fid_2q * ((1.0 - median_1q_err) ** n_1q)
    total_fid = gate_fid_all * ((1.0 - avg_ro) ** n_qubits)

    out = {
        "compiled_2q_gates": float(n_2q),
        "compiled_1q_gates": float(n_1q),
        "compiled_depth": float(len(compiled)),
        "median_2q_pauli_error": median_2q_err,
        "median_1q_pauli_error": median_1q_err,
        "median_readout_error": avg_ro,
        "estimated_2q_fidelity": float(gate_fid_2q),
        "estimated_gate_fidelity": float(gate_fid_all),
        "estimated_total_fidelity": float(total_fid),
    }
    if projected_fsim_gates is not None:
        out["projected_fsim_gates"] = float(projected_fsim_gates)
        out["projected_fsim_fidelity"] = float(
            (1.0 - projected_fsim_error) ** int(projected_fsim_gates)
        )
    return out


def evaluate_sampled_bitstrings(
    samples: np.ndarray,
    instance: MHMFInstance,
    optimal_value: float,
) -> dict[str, object]:
    arr = np.asarray(samples, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != instance.num_candidates:
        raise ValueError(
            f"Expected samples shape (S, {instance.num_candidates}), got {arr.shape}"
        )

    total_shots = int(arr.shape[0])
    weights = np.sum(arr, axis=1)
    valid_mask = weights == int(instance.budget_k)
    valid_shots = int(np.sum(valid_mask))
    survival_rate = float(valid_shots) / float(total_shots) if total_shots > 0 else 0.0

    raw_scores = np.zeros(total_shots, dtype=np.float64)
    if valid_shots > 0:
        valid_samples = arr[valid_mask]
        valid_scores = evaluate_batch_objectives(instance, valid_samples)
        raw_scores[valid_mask] = valid_scores
        post_mean = float(np.mean(valid_scores))
        best_idx = int(np.argmax(valid_scores))
        best_obj = float(valid_scores[best_idx])
        best_bits = tuple(int(b) for b in valid_samples[best_idx])
        opt_hits = int(np.sum(valid_scores >= float(optimal_value) - 1e-9))
        opt_prob = float(opt_hits) / float(total_shots)
    else:
        post_mean = 0.0
        best_obj = 0.0
        best_bits = tuple(0 for _ in range(instance.num_candidates))
        opt_prob = 0.0

    raw_mean = float(np.mean(raw_scores)) if total_shots > 0 else 0.0
    denom = float(optimal_value) if abs(float(optimal_value)) > 1e-12 else 1.0

    if opt_prob >= 1.0 - 1e-15:
        tts_99 = 1.0
    elif opt_prob > 0.0:
        tts_99 = float(math.ceil(math.log(0.01) / math.log(1.0 - opt_prob)))
    else:
        tts_99 = float("inf")

    return {
        "total_shots": total_shots,
        "valid_shots": valid_shots,
        "postselection_survival_rate": survival_rate,
        "raw_mean_objective": raw_mean,
        "raw_approx_ratio": raw_mean / denom,
        "postselected_mean_objective": post_mean,
        "postselected_approx_ratio": post_mean / denom,
        "best_of_shots_objective": best_obj,
        "best_of_shots_approx_ratio": best_obj / denom,
        "best_of_shots_bitstring": best_bits,
        "optimal_hit_probability": opt_prob,
        "tts_99_shots": tts_99,
    }


def run_qvm_experiment(
    circuit: cirq.Circuit,
    instance: MHMFInstance,
    optimal_value: float,
    config: QVMRunConfig,
    measurement_key: str = "m",
    qubit_order: Sequence[cirq.Qid] | None = None,
) -> QVMRunResult:
    if config.backend not in ("qsim_noiseless", "qvm_noisy"):
        raise ValueError(f"Unsupported backend: {config.backend}")

    t0 = time.perf_counter()
    logical_2q = _count_logical_2q_gates(circuit)

    has_meas = any(
        isinstance(op.gate, cirq.MeasurementGate)
        and op.gate.key == measurement_key
        for op in circuit.all_operations()
    )
    run_circuit = circuit
    if not has_meas:
        ordered_qubits = (
            list(qubit_order)
            if qubit_order is not None
            else sorted(circuit.all_qubits())
        )
        run_circuit = circuit + cirq.Circuit(
            cirq.measure(*ordered_qubits, key=measurement_key)
        )

    if config.backend == "qvm_noisy" or config.compile_to_device:
        target_gateset = get_target_gateset_for_processor(config.processor_id)
        target_name = type(target_gateset).__name__
        compiled, routed_swaps = compile_for_google_processor(
            run_circuit, processor_id=config.processor_id
        )
    else:
        target_name = "Uncompiled"
        compiled = run_circuit
        routed_swaps = 0

    compiled_2q = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    compiled_1q = sum(
        1
        for op in compiled.all_operations()
        if len(op.qubits) == 1 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    compiled_depth = len(compiled)
    projected_fsim = logical_2q + routed_swaps

    qsim_opts = qsimcirq.QSimOptions(cpu_threads=int(config.cpu_threads))
    if config.backend == "qsim_noiseless":
        simulator = qsimcirq.QSimSimulator(
            qsim_options=qsim_opts,
            seed=int(config.seed),
        )
        result = simulator.run(compiled, repetitions=int(config.num_shots))
    else:
        engine = cirq_google.engine.create_default_noisy_quantum_virtual_machine(
            processor_id=config.processor_id,
            simulator_class=qsimcirq.QSimSimulator,
            qsim_options=qsim_opts,
            seed=int(config.seed),
        )
        processor = engine.get_processor(config.processor_id)
        processor.get_device().validate_circuit(compiled)
        result = processor.get_sampler().run(
            compiled, repetitions=int(config.num_shots)
        )

    samples = result.measurements[measurement_key]
    metrics = evaluate_sampled_bitstrings(
        samples=samples,
        instance=instance,
        optimal_value=optimal_value,
    )
    runtime_sec = time.perf_counter() - t0

    return QVMRunResult(
        backend=config.backend,
        processor_id=config.processor_id,
        target_gateset_name=target_name,
        num_qubits=instance.num_candidates,
        compiled_two_qubit_gates=int(compiled_2q),
        compiled_single_qubit_gates=int(compiled_1q),
        compiled_depth=int(compiled_depth),
        projected_continuous_fsim_gates=int(projected_fsim),
        routed_swap_count=int(routed_swaps),
        total_shots=int(metrics["total_shots"]),
        valid_shots=int(metrics["valid_shots"]),
        postselection_survival_rate=float(metrics["postselection_survival_rate"]),
        raw_mean_objective=float(metrics["raw_mean_objective"]),
        raw_approx_ratio=float(metrics["raw_approx_ratio"]),
        postselected_mean_objective=float(metrics["postselected_mean_objective"]),
        postselected_approx_ratio=float(metrics["postselected_approx_ratio"]),
        best_of_shots_objective=float(metrics["best_of_shots_objective"]),
        best_of_shots_approx_ratio=float(metrics["best_of_shots_approx_ratio"]),
        best_of_shots_bitstring=tuple(metrics["best_of_shots_bitstring"]),
        optimal_hit_probability=float(metrics["optimal_hit_probability"]),
        tts_99_shots=float(metrics["tts_99_shots"]),
        runtime_seconds=float(runtime_sec),
    )
