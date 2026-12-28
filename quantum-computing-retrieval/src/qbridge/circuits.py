from collections import deque
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import cirq
import numpy as np
from scipy.optimize import minimize

from qbridge.hamiltonian import (
    FoldedHamiltonian,
    MHMFInstance,
    evaluate_batch_objectives,
)


@dataclass(frozen=True)
class QBridgeCircuitSpec:
    num_qubits: int
    budget_k: int
    p_layers: int
    buckets: tuple[tuple[int, ...], ...]
    inter_edge_colors: tuple[tuple[tuple[int, int], ...], ...]
    intra_edge_colors: tuple[tuple[tuple[int, int], ...], ...]
    long_range_cost_edges: tuple[tuple[int, int], ...] = ()
    use_chiral_cd: bool = True
    use_stratified_w: bool = True
    include_triples: bool = True
    param_mode: str = "5p"
    fuse_cost_mixer: bool | None = None


@dataclass(frozen=True)
class OptimizationResult:
    best_params: np.ndarray
    best_train_score: float
    best_expected_objective: float
    best_cvar_objective: float
    num_evaluations: int
    history: tuple[float, ...]
    mode: str


def resolve_fuse_cost_mixer(spec: QBridgeCircuitSpec) -> bool:
    if spec.fuse_cost_mixer is not None:
        return bool(spec.fuse_cost_mixer)
    return bool(spec.use_stratified_w or spec.use_chiral_cd)


def params_per_layer(param_mode: str) -> int:
    mapping = {"2p": 2, "3p": 3, "4p": 4, "5p": 5}
    if param_mode not in mapping:
        raise ValueError(f"Unsupported param_mode: {param_mode}")
    return mapping[param_mode]


def unpack_layer_params(
    params: np.ndarray,
    p_layers: int,
    param_mode: str,
    use_chiral_cd: bool,
) -> list[tuple[float, float, float, float, float]]:
    arr = np.asarray(params, dtype=np.float64).ravel()
    stride = params_per_layer(param_mode)
    if len(arr) == 2 * p_layers and not use_chiral_cd:
        stride = 2
    elif len(arr) != stride * p_layers:
        raise ValueError(
            f"Expected {stride * p_layers} parameters for mode={param_mode}, p={p_layers}; got {len(arr)}"
        )

    layers: list[tuple[float, float, float, float, float]] = []
    for layer_idx in range(p_layers):
        base = layer_idx * stride
        gamma = float(arr[base])
        beta = float(arr[base + 1])
        if not use_chiral_cd or stride == 2:
            a1, a2, a3 = 0.0, 0.0, 0.0
        elif stride == 3:
            a1, a2, a3 = float(arr[base + 2]), 0.0, 0.0
        elif stride == 4:
            a1, a2, a3 = float(arr[base + 2]), float(arr[base + 3]), 0.0
        else:
            a1 = float(arr[base + 2])
            a2 = float(arr[base + 3])
            a3 = float(arr[base + 4])
        layers.append((gamma, beta, a1, a2, a3))
    return layers


def _balanced_bucket_sizes(num_candidates: int, budget_k: int) -> list[int]:
    if budget_k < 1 or budget_k > num_candidates:
        raise ValueError(f"budget_k={budget_k} out of range for M={num_candidates}")
    base = num_candidates // budget_k
    rem = num_candidates % budget_k
    return [base + (1 if b < rem else 0) for b in range(budget_k)]


def _positive_synergy_matrix(instance: MHMFInstance) -> np.ndarray:
    m = instance.num_candidates
    b_raw = np.asarray(instance.bridge_synergy, dtype=np.float64)
    b_sym = 0.5 * (b_raw + b_raw.T)
    np.fill_diagonal(b_sym, 0.0)
    weights = np.maximum(0.0, float(instance.lambda_syn) * b_sym)
    if instance.lambda_3 != 0.0:
        for i, j, l, t_val in instance.triples:
            w = float(instance.lambda_3 * t_val)
            if w > 0.0:
                weights[i, j] += w
                weights[j, i] += w
                weights[i, l] += w
                weights[l, i] += w
                weights[j, l] += w
                weights[l, j] += w
    np.fill_diagonal(weights, 0.0)
    return weights


def partition_bridge_aware_buckets(
    instance: MHMFInstance,
) -> tuple[tuple[int, ...], ...]:
    m = instance.num_candidates
    k = instance.budget_k
    target_sizes = _balanced_bucket_sizes(m, k)
    if k == 1:
        return (tuple(range(m)),)

    weights = _positive_synergy_matrix(instance)
    rel = np.asarray(instance.relevance, dtype=np.float64)
    syn_deg = np.sum(weights, axis=1)

    snake_pref: dict[int, int] = {}
    ranked_rel = sorted(range(m), key=lambda idx: (-float(rel[idx]), idx))
    for pos, node in enumerate(ranked_rel):
        block = pos // k
        offset = pos % k
        snake_pref[node] = offset if block % 2 == 0 else (k - 1 - offset)

    order = sorted(range(m), key=lambda idx: (-float(syn_deg[idx]), -float(rel[idx]), idx))
    buckets: list[list[int]] = [[] for _ in range(k)]
    bucket_of = [-1] * m

    for node in order:
        best_bucket = -1
        best_key: tuple[float, int, int, int] | None = None
        for b in range(k):
            if len(buckets[b]) >= target_sizes[b]:
                continue
            intra_w = sum(float(weights[node, other]) for other in buckets[b])
            pref_miss = 0 if b == snake_pref[node] else 1
            key = (intra_w, pref_miss, len(buckets[b]), b)
            if best_key is None or key < best_key:
                best_key = key
                best_bucket = b
        buckets[best_bucket].append(node)
        bucket_of[node] = best_bucket

    improved = True
    while improved:
        improved = False
        best_gain = 1e-12
        best_swap: tuple[int, int] | None = None
        for u in range(m):
            bu = bucket_of[u]
            w_u_in = sum(float(weights[u, x]) for x in buckets[bu] if x != u)
            for v in range(u + 1, m):
                bv = bucket_of[v]
                if bu == bv:
                    continue
                w_v_in = sum(float(weights[v, x]) for x in buckets[bv] if x != v)
                w_u_to_bv = sum(float(weights[u, x]) for x in buckets[bv] if x != v)
                w_v_to_bu = sum(float(weights[v, x]) for x in buckets[bu] if x != u)
                gain = (w_u_in + w_v_in) - (w_u_to_bv + w_v_to_bu)
                if gain > best_gain:
                    best_gain = gain
                    best_swap = (u, v)
        if best_swap is not None:
            u, v = best_swap
            bu, bv = bucket_of[u], bucket_of[v]
            buckets[bu].remove(u)
            buckets[bv].remove(v)
            buckets[bu].append(v)
            buckets[bv].append(u)
            bucket_of[u] = bv
            bucket_of[v] = bu
            improved = True

    return tuple(tuple(sorted(b)) for b in buckets)


def partition_adversarial_same_bucket(
    instance: MHMFInstance,
) -> tuple[tuple[int, ...], ...]:
    m = instance.num_candidates
    k = instance.budget_k
    target_sizes = _balanced_bucket_sizes(m, k)
    if k == 1:
        return (tuple(range(m)),)

    forced: list[int] = []
    if len(instance.gold_indices) > 0:
        forced = sorted(set(int(idx) for idx in instance.gold_indices))
    else:
        weights = _positive_synergy_matrix(instance)
        best_seed = int(np.argmax(np.sum(weights, axis=1)))
        nbrs = sorted(
            range(m),
            key=lambda idx: (-float(weights[best_seed, idx]), idx),
        )
        forced = [best_seed] + [idx for idx in nbrs if idx != best_seed][: target_sizes[0] - 1]

    cap0 = target_sizes[0]
    bucket0 = list(forced[:cap0])
    used = set(bucket0)
    remaining = [idx for idx in range(m) if idx not in used]

    buckets: list[list[int]] = [bucket0] + [[] for _ in range(k - 1)]
    cursor = 0
    for b in range(k):
        need = target_sizes[b] - len(buckets[b])
        if need > 0:
            buckets[b].extend(remaining[cursor : cursor + need])
            cursor += need

    return tuple(tuple(sorted(b)) for b in buckets)


def _greedy_edge_coloring(
    edges: Sequence[tuple[int, int]],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    if len(edges) == 0:
        return ()

    unique_edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    deg: dict[int, int] = {}
    for u, v in unique_edges:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1

    ordered = sorted(unique_edges, key=lambda e: (-(deg[e[0]] + deg[e[1]]), e[0], e[1]))
    layers: list[list[tuple[int, int]]] = []
    layer_used: list[set[int]] = []

    for u, v in ordered:
        placed = False
        for layer_idx, used in enumerate(layer_used):
            if u not in used and v not in used:
                layers[layer_idx].append((u, v))
                used.add(u)
                used.add(v)
                placed = True
                break
        if not placed:
            layers.append([(u, v)])
            layer_used.append({u, v})

    return tuple(tuple(sorted(layer)) for layer in layers)


def build_2d_grid_mixer_coloring(
    grid_edges: Sequence[tuple[int, int]],
    buckets: Sequence[Sequence[int]],
    add_kk_quotient: bool = False,
) -> tuple[
    tuple[tuple[tuple[int, int], ...], ...],
    tuple[tuple[tuple[int, int], ...], ...],
]:
    node_to_bucket: dict[int, int] = {}
    for b_idx, bucket in enumerate(buckets):
        for node in bucket:
            node_to_bucket[int(node)] = b_idx

    inter_edges: set[tuple[int, int]] = set()
    intra_edges: set[tuple[int, int]] = set()
    covered_bucket_pairs: set[tuple[int, int]] = set()

    for raw_u, raw_v in grid_edges:
        u, v = int(raw_u), int(raw_v)
        if u == v:
            continue
        edge = (min(u, v), max(u, v))
        bu = node_to_bucket[u]
        bv = node_to_bucket[v]
        if bu != bv:
            inter_edges.add(edge)
            covered_bucket_pairs.add((min(bu, bv), max(bu, bv)))
        else:
            intra_edges.add(edge)

    if add_kk_quotient:
        k = len(buckets)
        bucket_cursor = [0] * k
        for ba in range(k):
            for bb in range(ba + 1, k):
                if (ba, bb) in covered_bucket_pairs:
                    continue
                if len(buckets[ba]) == 0 or len(buckets[bb]) == 0:
                    continue
                ua = int(buckets[ba][bucket_cursor[ba] % len(buckets[ba])])
                ub = int(buckets[bb][bucket_cursor[bb] % len(buckets[bb])])
                bucket_cursor[ba] += 1
                bucket_cursor[bb] += 1
                inter_edges.add((min(ua, ub), max(ua, ub)))

    inter_colors = _greedy_edge_coloring(sorted(inter_edges))
    intra_colors = _greedy_edge_coloring(sorted(intra_edges))
    return inter_colors, intra_colors


def build_stratified_w_prep_circuit(
    qubits: Sequence[cirq.Qid],
    buckets: Sequence[Sequence[int]],
    bucket_trees: Sequence[Mapping[int, Sequence[int]]] | None = None,
) -> cirq.Circuit:
    ops: list[cirq.Operation] = []

    for b_idx, raw_bucket in enumerate(buckets):
        bucket = [int(node) for node in raw_bucket]
        if len(bucket) == 0:
            continue
        if len(bucket) == 1:
            ops.append(cirq.X(qubits[bucket[0]]))
            continue

        if bucket_trees is None:
            root = bucket[0]
            tree: dict[int, list[int]] = {
                bucket[idx]: [bucket[idx + 1]] for idx in range(len(bucket) - 1)
            }
            tree[bucket[-1]] = []
        else:
            raw_tree = bucket_trees[b_idx]
            tree = {int(k): [int(c) for c in v] for k, v in raw_tree.items()}
            children_set = {c for ch in tree.values() for c in ch}
            roots = [u for u in bucket if u not in children_set]
            if len(roots) != 1:
                raise ValueError(
                    f"Bucket {b_idx} spanning tree must have exactly 1 root, found {roots}"
                )
            root = roots[0]

        bfs_order: list[int] = []
        queue: deque[int] = deque([root])
        visited: set[int] = {root}
        while queue:
            u = queue.popleft()
            bfs_order.append(u)
            for c in tree.get(u, ()):
                if c in visited:
                    raise ValueError(f"Cycle detected in spanning tree for bucket {b_idx}")
                visited.add(c)
                queue.append(c)

        if len(visited) != len(bucket) or visited != set(bucket):
            raise ValueError(
                f"Spanning tree for bucket {b_idx} does not cover all bucket nodes"
            )

        subtree_size: dict[int, int] = {}
        for u in reversed(bfs_order):
            subtree_size[u] = 1 + sum(subtree_size[c] for c in tree.get(u, ()))

        ops.append(cirq.X(qubits[root]))
        for u in bfs_order:
            w_rem = subtree_size[u]
            for c in tree.get(u, ()):
                child_sz = subtree_size[c]
                ratio = max(0.0, min(1.0, float(w_rem - child_sz) / float(w_rem)))
                theta = math.acos(math.sqrt(ratio))
                ops.append(cirq.FSimGate(theta=theta, phi=0.0).on(qubits[u], qubits[c]))
                ops.append(cirq.rz(0.5 * math.pi).on(qubits[c]))
                w_rem -= child_sz

    return cirq.Circuit(ops)


def _controlled_ry_ops(
    ctrl: cirq.Qid,
    target: cirq.Qid,
    theta: float,
) -> list[cirq.Operation]:
    half = 0.5 * theta
    return [
        cirq.ry(half).on(target),
        cirq.CNOT(ctrl, target),
        cirq.ry(-half).on(target),
        cirq.CNOT(ctrl, target),
    ]


def _doubly_controlled_ry_ops(
    ctrl1: cirq.Qid,
    ctrl2: cirq.Qid,
    target: cirq.Qid,
    theta: float,
) -> list[cirq.Operation]:
    half = 0.5 * theta
    ops: list[cirq.Operation] = []
    ops.extend(_controlled_ry_ops(ctrl2, target, half))
    ops.append(cirq.CNOT(ctrl1, ctrl2))
    ops.extend(_controlled_ry_ops(ctrl2, target, -half))
    ops.append(cirq.CNOT(ctrl1, ctrl2))
    ops.extend(_controlled_ry_ops(ctrl1, target, half))
    return ops


def build_full_dicke_prep_circuit(
    qubits: Sequence[cirq.Qid],
    budget_k: int,
) -> cirq.Circuit:
    m = len(qubits)
    if budget_k < 0 or budget_k > m:
        raise ValueError(f"budget_k={budget_k} invalid for M={m}")
    if budget_k == 0:
        return cirq.Circuit()
    if budget_k == m:
        return cirq.Circuit(cirq.X.on_each(*qubits))

    ops: list[cirq.Operation] = [cirq.X(qubits[i]) for i in range(m - budget_k, m)]

    for n in range(m, 1, -1):
        max_l = min(budget_k, n - 1)
        for l_idx in range(1, max_l + 1):
            theta = 2.0 * math.acos(math.sqrt(float(l_idx) / float(n)))
            target = qubits[n - l_idx - 1]
            tail = qubits[n - 1]
            ops.append(cirq.CNOT(target, tail))
            if l_idx == 1:
                ops.extend(_controlled_ry_ops(tail, target, theta))
            else:
                ctrl_mid = qubits[n - l_idx]
                ops.extend(_doubly_controlled_ry_ops(ctrl_mid, tail, target, theta))
            ops.append(cirq.CNOT(target, tail))

    return cirq.Circuit(ops)


def build_chiral_fsim_block(
    q_i: cirq.Qid,
    q_j: cirq.Qid,
    beta: float,
    alpha: float,
    phi: float,
) -> list[cirq.Operation]:
    if abs(alpha) <= 1e-15:
        if abs(beta) <= 1e-15 and abs(phi) <= 1e-15:
            return []
        return [cirq.FSimGate(theta=float(beta), phi=float(phi)).on(q_i, q_j)]

    theta_eff = math.hypot(beta, alpha)
    zeta = math.atan2(alpha, beta)
    half_zeta = 0.5 * zeta
    return [
        cirq.rz(+half_zeta).on(q_i),
        cirq.rz(-half_zeta).on(q_j),
        cirq.FSimGate(theta=float(theta_eff), phi=float(phi)).on(q_i, q_j),
        cirq.rz(-half_zeta).on(q_i),
        cirq.rz(+half_zeta).on(q_j),
    ]


def build_three_body_zzz_gadget(
    q_i: cirq.Qid,
    q_j: cirq.Qid,
    q_l: cirq.Qid,
    gamma: float,
    t_val: float,
) -> list[cirq.Operation]:
    angle = 0.25 * float(gamma) * float(t_val)
    if abs(angle) <= 1e-15:
        return []
    return [
        cirq.CNOT(q_i, q_j),
        cirq.CNOT(q_j, q_l),
        cirq.rz(+angle).on(q_l),
        cirq.CNOT(q_j, q_l),
        cirq.CNOT(q_i, q_j),
    ]


def build_qbridge_circuit(
    folded: FoldedHamiltonian,
    qubits: Sequence[cirq.Qid],
    params: np.ndarray,
    spec: QBridgeCircuitSpec,
    bucket_trees: Sequence[Mapping[int, Sequence[int]]] | None = None,
    measure: bool = False,
    measurement_key: str = "m",
) -> cirq.Circuit:
    m = folded.num_qubits
    if len(qubits) != m:
        raise ValueError(f"Expected {m} qubits, got {len(qubits)}")

    if spec.use_stratified_w:
        circuit = build_stratified_w_prep_circuit(
            qubits=qubits,
            buckets=spec.buckets,
            bucket_trees=bucket_trees,
        )
    else:
        circuit = build_full_dicke_prep_circuit(
            qubits=qubits,
            budget_k=spec.budget_k,
        )

    should_fuse = resolve_fuse_cost_mixer(spec)
    j_map: dict[tuple[int, int], float] = {}
    for u, v, val in folded.j_eff_edges:
        edge = (min(int(u), int(v)), max(int(u), int(v)))
        j_map[edge] = float(val)

    mixer_edge_set: set[tuple[int, int]] = set()
    for color_layer in spec.inter_edge_colors:
        for u, v in color_layer:
            mixer_edge_set.add((min(int(u), int(v)), max(int(u), int(v))))
    for color_layer in spec.intra_edge_colors:
        for u, v in color_layer:
            mixer_edge_set.add((min(int(u), int(v)), max(int(u), int(v))))

    active_long_edges: list[tuple[int, int, float]] = []
    seen_long: set[tuple[int, int]] = set()
    for raw_u, raw_v in spec.long_range_cost_edges:
        edge = (min(int(raw_u), int(raw_v)), max(int(raw_u), int(raw_v)))
        if edge in seen_long:
            continue
        seen_long.add(edge)
        if should_fuse and edge in mixer_edge_set:
            continue
        j_val = j_map.get(edge, 0.0)
        if abs(j_val) > 1e-15:
            active_long_edges.append((edge[0], edge[1], j_val))

    layer_params = unpack_layer_params(
        params=params,
        p_layers=spec.p_layers,
        param_mode=spec.param_mode,
        use_chiral_cd=spec.use_chiral_cd,
    )

    g1 = np.asarray(folded.g1_unfolded, dtype=np.float64)
    g2 = np.asarray(folded.g2_unfolded, dtype=np.float64)
    g3 = np.asarray(folded.g3_unfolded, dtype=np.float64)
    r_eff = np.asarray(folded.r_eff, dtype=np.float64)

    ops: list[cirq.Operation] = []

    for gamma_l, beta_l, a1_l, a2_l, a3_l in layer_params:
        for idx in range(m):
            angle = float(gamma_l * r_eff[idx])
            if abs(angle) > 1e-15:
                ops.append(cirq.rz(+angle).on(qubits[idx]))

        if not should_fuse:
            for u, v, j_val in folded.j_eff_edges:
                phase = float(gamma_l * j_val)
                if abs(phase) > 1e-15:
                    ops.append(
                        cirq.CZPowGate(exponent=phase / math.pi).on(
                            qubits[u], qubits[v]
                        )
                    )

        if spec.include_triples:
            for ti, tj, tl, t_val in folded.triples_zzz:
                ops.extend(
                    build_three_body_zzz_gadget(
                        qubits[ti], qubits[tj], qubits[tl], gamma_l, t_val
                    )
                )

        fused_applied: set[tuple[int, int]] = set()
        for color_group in (spec.inter_edge_colors, spec.intra_edge_colors):
            for color_layer in color_group:
                for raw_u, raw_v in color_layer:
                    u, v = int(raw_u), int(raw_v)
                    edge = (min(u, v), max(u, v))
                    if spec.use_chiral_cd:
                        alpha_uv = (
                            a1_l * float(g1[v] - g1[u])
                            + a2_l * float(g2[v] - g2[u])
                            + a3_l * float(g3[v] - g3[u])
                        )
                    else:
                        alpha_uv = 0.0

                    if should_fuse and edge not in fused_applied:
                        phi_uv = -float(gamma_l * j_map.get(edge, 0.0))
                        fused_applied.add(edge)
                    else:
                        phi_uv = 0.0

                    ops.extend(
                        build_chiral_fsim_block(
                            qubits[u], qubits[v], beta_l, alpha_uv, phi_uv
                        )
                    )

        if should_fuse:
            for u, v, j_val in active_long_edges:
                phase = float(gamma_l * j_val)
                if abs(phase) > 1e-15:
                    ops.append(
                        cirq.CZPowGate(exponent=phase / math.pi).on(
                            qubits[u], qubits[v]
                        )
                    )

    circuit.append(ops)
    if measure:
        circuit.append(cirq.measure(*qubits, key=measurement_key))
    return circuit


def build_penalty_qubo_x_qaoa_circuit(
    qubo_matrix: np.ndarray,
    qubits: Sequence[cirq.Qid],
    params: np.ndarray,
    p_layers: int,
    measure: bool = False,
    measurement_key: str = "m",
) -> cirq.Circuit:
    q_mat = np.asarray(qubo_matrix, dtype=np.float64)
    m = len(qubits)
    if q_mat.shape != (m, m):
        raise ValueError(f"Expected QUBO matrix shape ({m}, {m}), got {q_mat.shape}")
    arr = np.asarray(params, dtype=np.float64).ravel()
    if len(arr) != 2 * p_layers:
        raise ValueError(f"Expected {2 * p_layers} parameters, got {len(arr)}")

    h_vec = np.zeros(m, dtype=np.float64)
    j_pairs: list[tuple[int, int, float]] = []
    for i in range(m):
        h_vec[i] = -0.5 * float(q_mat[i, i])
    for i in range(m):
        for j in range(i + 1, m):
            w_ij = float(q_mat[i, j] + q_mat[j, i])
            if abs(w_ij) > 1e-15:
                h_vec[i] -= 0.25 * w_ij
                h_vec[j] -= 0.25 * w_ij
                j_pairs.append((i, j, 0.25 * w_ij))

    ops: list[cirq.Operation] = [cirq.H(q) for q in qubits]
    for layer_idx in range(p_layers):
        gamma_l = float(arr[2 * layer_idx])
        beta_l = float(arr[2 * layer_idx + 1])
        for i in range(m):
            angle = 2.0 * gamma_l * float(h_vec[i])
            if abs(angle) > 1e-15:
                ops.append(cirq.rz(angle).on(qubits[i]))
        for i, j, j_ising in j_pairs:
            exp_val = 2.0 * gamma_l * j_ising / math.pi
            if abs(exp_val) > 1e-15:
                ops.append(cirq.ZZPowGate(exponent=exp_val).on(qubits[i], qubits[j]))
        for i in range(m):
            if abs(beta_l) > 1e-15:
                ops.append(cirq.rx(2.0 * beta_l).on(qubits[i]))

    if measure:
        ops.append(cirq.measure(*qubits, key=measurement_key))
    return cirq.Circuit(ops)


def initial_adiabatic_cd_params(
    p_layers: int,
    param_mode: str = "5p",
) -> np.ndarray:
    if p_layers < 1:
        raise ValueError("p_layers must be >= 1")
    stride = params_per_layer(param_mode)
    out = np.zeros(stride * p_layers, dtype=np.float64)
    for l_idx in range(p_layers):
        s_l = (float(l_idx) + 0.5) / float(p_layers)
        sin_val = math.sin(math.pi * s_l)
        base = l_idx * stride
        out[base] = 1.0 * s_l
        out[base + 1] = 0.6 * (1.0 - s_l)
        if stride >= 3:
            out[base + 2] = 0.15 * sin_val
        if stride >= 4:
            out[base + 3] = 0.40 * sin_val
        if stride >= 5:
            out[base + 4] = 0.50 * sin_val
    return out


def _pack_active_to_full(
    active: np.ndarray,
    p_layers: int,
    full_mode: str,
    active_mode: str,
) -> np.ndarray:
    if full_mode == active_mode:
        return active.astype(np.float64).copy()
    full_stride = params_per_layer(full_mode)
    act_stride = params_per_layer(active_mode)
    out = np.zeros(full_stride * p_layers, dtype=np.float64)
    for l_idx in range(p_layers):
        for k_idx in range(min(full_stride, act_stride)):
            out[l_idx * full_stride + k_idx] = active[l_idx * act_stride + k_idx]
    return out


def optimize_qbridge_parameters(
    instance: MHMFInstance,
    folded: FoldedHamiltonian,
    spec: QBridgeCircuitSpec,
    objective_mode: str = "cvar",
    cvar_alpha: float = 0.20,
    num_restarts: int = 4,
    maxiter: int = 180,
    seed: int = 0,
) -> OptimizationResult:
    from qbridge.subspace_sim import DickeSubspaceSimulator

    if objective_mode not in ("cvar", "mean"):
        raise ValueError(f"objective_mode must be 'cvar' or 'mean', got {objective_mode}")

    sim = DickeSubspaceSimulator(folded.num_qubits, folded.budget_k)
    energies = evaluate_batch_objectives(instance, sim.basis_bitstrings)
    sorted_desc = np.argsort(energies)[::-1]
    sorted_energies = energies[sorted_desc]

    active_mode = spec.param_mode if spec.use_chiral_cd else "2p"
    base_init = initial_adiabatic_cd_params(spec.p_layers, param_mode=active_mode)
    act_stride = params_per_layer(active_mode)

    starts: list[np.ndarray] = [base_init.copy()]
    if num_restarts >= 2:
        scaled = base_init.copy()
        for l_idx in range(spec.p_layers):
            b = l_idx * act_stride
            scaled[b] *= 1.6
            scaled[b + 1] *= 1.25
            for c in range(2, act_stride):
                scaled[b + c] *= 1.4
        starts.append(scaled)
    if num_restarts >= 3:
        alt = base_init.copy()
        for l_idx in range(spec.p_layers):
            b = l_idx * act_stride
            alt[b] *= 2.2
            alt[b + 1] *= 0.85
            for c in range(2, act_stride):
                alt[b + c] *= -1.0
        starts.append(alt)

    rng = np.random.default_rng(seed)
    while len(starts) < max(1, num_restarts):
        jitter = base_init + rng.normal(0.0, 0.35, size=base_init.shape)
        starts.append(jitter)

    history: list[float] = []
    best_train = -float("inf")
    best_active = base_init.copy()
    best_exp = -float("inf")
    best_cvar = -float("inf")
    num_evals = 0

    def evaluate_active(theta_active: np.ndarray) -> float:
        nonlocal num_evals, best_train, best_active, best_exp, best_cvar
        full_params = _pack_active_to_full(
            theta_active, spec.p_layers, spec.param_mode, active_mode
        )
        state = sim.simulate_qbridge(folded, full_params, spec)
        exp_val = sim.expected_objective(state, energies)
        cvar_val = sim.cvar_objective(
            state,
            energies,
            alpha=cvar_alpha,
            sorted_desc_indices=sorted_desc,
            sorted_desc_energies=sorted_energies,
        )
        score = cvar_val if objective_mode == "cvar" else exp_val
        num_evals += 1
        history.append(score)
        if score > best_train:
            best_train = score
            best_active = np.asarray(theta_active, dtype=np.float64).copy()
            best_exp = exp_val
            best_cvar = cvar_val
        return -score

    for x0 in starts[: max(1, num_restarts)]:
        minimize(
            evaluate_active,
            x0=x0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.35},
        )

    best_full = _pack_active_to_full(
        best_active, spec.p_layers, spec.param_mode, active_mode
    )
    return OptimizationResult(
        best_params=best_full,
        best_train_score=float(best_train),
        best_expected_objective=float(best_exp),
        best_cvar_objective=float(best_cvar),
        num_evaluations=num_evals,
        history=tuple(history),
        mode=objective_mode,
    )


def run_dicke_falqon_schedule(
    instance: MHMFInstance,
    folded: FoldedHamiltonian,
    spec: QBridgeCircuitSpec,
    num_layers: int,
    dt: float = 0.12,
) -> OptimizationResult:
    from qbridge.subspace_sim import DickeSubspaceSimulator

    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")

    sim = DickeSubspaceSimulator(folded.num_qubits, folded.budget_k)
    energies = evaluate_batch_objectives(instance, sim.basis_bitstrings)
    h_cost = -energies / float(folded.energy_scale)

    if spec.use_stratified_w:
        state = sim.initial_stratified_w_state(spec.buckets)
    else:
        state = sim.initial_uniform_dicke_state()

    mixer_edges: list[tuple[int, int]] = []
    for color_group in (spec.inter_edge_colors, spec.intra_edge_colors):
        for color_layer in color_group:
            for u, v in color_layer:
                mixer_edges.append((int(u), int(v)))

    edge_tables = [sim.get_edge_indices(u, v) for u, v in mixer_edges]

    stride = params_per_layer(spec.param_mode)
    params_out = np.zeros(stride * num_layers, dtype=np.float64)
    history: list[float] = []

    single_layer_spec = QBridgeCircuitSpec(
        num_qubits=spec.num_qubits,
        budget_k=spec.budget_k,
        p_layers=1,
        buckets=spec.buckets,
        inter_edge_colors=spec.inter_edge_colors,
        intra_edge_colors=spec.intra_edge_colors,
        long_range_cost_edges=spec.long_range_cost_edges,
        use_chiral_cd=False,
        use_stratified_w=spec.use_stratified_w,
        include_triples=spec.include_triples,
        param_mode="2p",
        fuse_cost_mixer=resolve_fuse_cost_mixer(spec),
    )

    best_exp = sim.expected_objective(state, energies)
    best_cvar = sim.cvar_objective(state, energies, alpha=0.20)
    history.append(best_exp)

    for l_idx in range(num_layers):
        gamma_l = float(dt)
        post_cost = state * np.exp(-1j * gamma_l * h_cost)

        comm_val = 0.0
        for idx_01, idx_10, _ in edge_tables:
            overlap_im = np.imag(np.conj(post_cost[idx_01]) * post_cost[idx_10])
            diff_hc = h_cost[idx_10] - h_cost[idx_01]
            comm_val += float(-2.0 * np.sum(overlap_im * diff_hc))

        beta_l = float(np.clip(-dt * comm_val, -0.5 * math.pi, 0.5 * math.pi))
        base = l_idx * stride
        params_out[base] = gamma_l
        params_out[base + 1] = beta_l

        state = sim.apply_layer(
            state=state,
            folded=folded,
            gamma_l=gamma_l,
            beta_l=beta_l,
            a1_l=0.0,
            a2_l=0.0,
            a3_l=0.0,
            spec=single_layer_spec,
        )
        exp_val = sim.expected_objective(state, energies)
        cvar_val = sim.cvar_objective(state, energies, alpha=0.20)
        history.append(exp_val)
        best_exp = exp_val
        best_cvar = cvar_val

    return OptimizationResult(
        best_params=params_out,
        best_train_score=float(best_exp),
        best_expected_objective=float(best_exp),
        best_cvar_objective=float(best_cvar),
        num_evaluations=num_layers,
        history=tuple(history),
        mode="falqon",
    )


def optimize_penalty_qubo_parameters(
    instance: MHMFInstance,
    qubo_matrix: np.ndarray,
    p_layers: int,
    objective_mode: str = "cvar",
    cvar_alpha: float = 0.20,
    num_restarts: int = 4,
    maxiter: int = 120,
    seed: int = 0,
) -> OptimizationResult:
    m = instance.num_candidates
    q_mat = np.asarray(qubo_matrix, dtype=np.float64)
    if q_mat.shape != (m, m):
        raise ValueError(f"Expected QUBO shape ({m}, {m}), got {q_mat.shape}")
    if m > 20:
        raise ValueError("Exact full-state Penalty-QUBO optimizer supports M <= 20")

    dim = 1 << m
    indices = np.arange(dim, dtype=np.uint32)
    shifts = np.arange(m - 1, -1, -1, dtype=np.uint32)
    bits = ((indices[:, None] >> shifts[None, :]) & 1).astype(np.float64)
    qubo_energies = np.sum((bits @ q_mat) * bits, axis=1)

    feasible_mask = np.sum(bits, axis=1) == float(instance.budget_k)
    raw_obj = np.zeros(dim, dtype=np.float64)
    if np.any(feasible_mask):
        raw_obj[feasible_mask] = evaluate_batch_objectives(
            instance, bits[feasible_mask].astype(np.uint8)
        )
    train_scores = -qubo_energies
    sorted_desc = np.argsort(train_scores)[::-1]
    sorted_train = train_scores[sorted_desc]

    scale = float(np.std(qubo_energies))
    if scale <= 1e-12:
        scale = 1.0
    base_init = np.zeros(2 * p_layers, dtype=np.float64)
    for l_idx in range(p_layers):
        s_l = (float(l_idx) + 0.5) / float(p_layers)
        base_init[2 * l_idx] = (0.8 / scale) * s_l
        base_init[2 * l_idx + 1] = 0.5 * (1.0 - s_l)

    starts: list[np.ndarray] = [base_init.copy()]
    rng = np.random.default_rng(seed)
    while len(starts) < max(1, num_restarts):
        starts.append(
            base_init
            + rng.normal(0.0, [0.4 / scale, 0.3] * p_layers, size=base_init.shape)
        )

    def simulate_qubo_state(params: np.ndarray) -> np.ndarray:
        state = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
        for l_idx in range(p_layers):
            gamma_l = float(params[2 * l_idx])
            beta_l = float(params[2 * l_idx + 1])
            state *= np.exp(-1j * gamma_l * qubo_energies)
            c = math.cos(beta_l)
            ms = -1j * math.sin(beta_l)
            tensor = state.reshape((2,) * m)
            for axis in range(m):
                sl0 = [slice(None)] * m
                sl1 = [slice(None)] * m
                sl0[axis] = 0
                sl1[axis] = 1
                a0 = tensor[tuple(sl0)].copy()
                a1 = tensor[tuple(sl1)].copy()
                tensor[tuple(sl0)] = c * a0 + ms * a1
                tensor[tuple(sl1)] = ms * a0 + c * a1
            state = tensor.reshape(dim)
        return state

    history: list[float] = []
    best_train = -float("inf")
    best_params = base_init.copy()
    best_exp = 0.0
    best_cvar = 0.0
    num_evals = 0

    def evaluate_fn(theta: np.ndarray) -> float:
        nonlocal num_evals, best_train, best_params, best_exp, best_cvar
        state = simulate_qubo_state(theta)
        probs = np.abs(state) ** 2
        if objective_mode == "cvar":
            p_sorted = probs[sorted_desc]
            cum = np.cumsum(p_sorted)
            alpha = min(1.0, max(1e-9, float(cvar_alpha)))
            cut = int(np.searchsorted(cum, alpha, side="left"))
            if cut >= dim:
                score = float(np.dot(p_sorted, sorted_train))
            else:
                prev_mass = float(cum[cut - 1]) if cut > 0 else 0.0
                head_sum = float(np.dot(p_sorted[:cut], sorted_train[:cut])) if cut > 0 else 0.0
                rem = alpha - prev_mass
                score = (head_sum + rem * float(sorted_train[cut])) / alpha
        else:
            score = float(np.dot(probs, train_scores))

        raw_exp = float(np.dot(probs, raw_obj))
        num_evals += 1
        history.append(score)
        if score > best_train:
            best_train = score
            best_params = np.asarray(theta, dtype=np.float64).copy()
            best_exp = raw_exp
            best_cvar = score
        return -score

    for x0 in starts[: max(1, num_restarts)]:
        minimize(
            evaluate_fn,
            x0=x0,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.25},
        )

    return OptimizationResult(
        best_params=best_params,
        best_train_score=float(best_train),
        best_expected_objective=float(best_exp),
        best_cvar_objective=float(best_cvar),
        num_evaluations=num_evals,
        history=tuple(history),
        mode=objective_mode,
    )
