from dataclasses import dataclass
import itertools
import math
import statistics
import time
from typing import Any, Sequence

import cirq
import cirq_google
import networkx as nx
import numpy as np
import qsimcirq
from scipy.optimize import minimize


@dataclass(frozen=True)
class ExactSimulationResult:
    num_modes: int
    active_modes: int
    k: int
    subsets: tuple[tuple[int, ...], ...]
    amplitudes: np.ndarray
    probabilities: np.ndarray
    state_norm: float
    duplicate_prob: float


@dataclass(frozen=True)
class TriadicCatalogInstance:
    num_modes: int
    active_modes: int
    k: int
    duplicate_pairs: tuple[tuple[int, int], ...]
    triangles: tuple[tuple[int, int, int], ...]
    subsets: tuple[tuple[int, ...], ...]
    target_probs: np.ndarray
    unary_weights: np.ndarray
    tri_weight: float
    feature_gram: np.ndarray
    max_active_overlap: float
    seed: int


@dataclass(frozen=True)
class HardwareNativeASIFPPParams:
    num_modes: int
    active_modes: int
    k: int
    duplicate_pairs: tuple[tuple[int, int], ...]
    n_int_layers: int
    mid_sublayers: int
    w_sublayers: int
    flo_layers: tuple[tuple[int, ...], ...]
    thetas: np.ndarray
    phis: np.ndarray
    z_phases: np.ndarray
    hubbard_phi: np.ndarray


@dataclass(frozen=True)
class HardwareRunOutput:
    backend: str
    processor_id: str
    num_qubits: int
    num_shots: int
    compiled_cz_gates: int
    compiled_rzz_gates: int
    compiled_total_2q_gates: int
    compiled_1q_gates: int
    compiled_depth: int
    routed_swaps: int
    validate_circuit_passed: bool
    runtime_seconds: float
    raw_samples: np.ndarray


def dicke_basis(
    num_modes: int,
    k: int,
) -> tuple[tuple[tuple[int, ...], ...], dict[tuple[int, ...], int]]:
    states = tuple(itertools.combinations(range(num_modes), k))
    idx_map = {s: i for i, s in enumerate(states)}
    return states, idx_map


def build_active_subspace_unitary(
    num_modes: int,
    duplicate_pairs: Sequence[tuple[int, int]],
) -> np.ndarray:
    used: set[int] = set()
    dup_list: list[tuple[int, int]] = []
    for a, b in duplicate_pairs:
        if a == b or a in used or b in used:
            raise ValueError(f"Duplicate pairs must be disjoint: {duplicate_pairs}")
        if not (0 <= a < num_modes and 0 <= b < num_modes):
            raise ValueError(f"Duplicate pair out of range: {(a, b)}")
        used.add(a)
        used.add(b)
        dup_list.append((a, b))

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    active_cols: list[np.ndarray] = []
    redundant_cols: list[np.ndarray] = []

    pair_by_first = {a: b for a, b in dup_list}
    second_set = {b for _, b in dup_list}

    for mode in range(num_modes):
        if mode in second_set:
            continue
        if mode in pair_by_first:
            partner = pair_by_first[mode]
            v_plus = np.zeros(num_modes, dtype=np.complex128)
            v_plus[mode] = inv_sqrt2
            v_plus[partner] = inv_sqrt2
            v_minus = np.zeros(num_modes, dtype=np.complex128)
            v_minus[mode] = -inv_sqrt2
            v_minus[partner] = inv_sqrt2
            active_cols.append(v_plus)
            redundant_cols.append(v_minus)
        else:
            e = np.zeros(num_modes, dtype=np.complex128)
            e[mode] = 1.0
            active_cols.append(e)

    v_mat = np.column_stack(active_cols + redundant_cols)
    return v_mat


def build_active_subspace_unitary_from_features(
    features: np.ndarray,
    active_rank: int,
) -> np.ndarray:
    f_arr = np.asarray(features, dtype=np.complex128)
    m = f_arr.shape[0]
    if not (1 <= active_rank <= m):
        raise ValueError(f"active_rank must be in [1, {m}], got {active_rank}")
    u_full, _, _ = np.linalg.svd(f_arr, full_matrices=True)
    return np.asarray(u_full, dtype=np.complex128)


def _compute_syn_energies(
    states: Sequence[tuple[int, ...]],
    phi_2body: dict[tuple[int, int], float] | np.ndarray | None,
    psi_3body: dict[tuple[int, int, int], float] | None,
    h_1body: Sequence[float] | np.ndarray | None,
) -> np.ndarray:
    n_states = len(states)
    energies = np.zeros(n_states, dtype=np.float64)

    h_vec = None if h_1body is None else np.asarray(h_1body, dtype=np.float64)
    phi_dict: dict[tuple[int, int], float] = {}
    if phi_2body is not None:
        if isinstance(phi_2body, dict):
            for (i, j), val in phi_2body.items():
                if i == j:
                    continue
                key = (min(i, j), max(i, j))
                phi_dict[key] = phi_dict.get(key, 0.0) + float(val)
        else:
            mat = np.asarray(phi_2body, dtype=np.float64)
            dim = mat.shape[0]
            for i in range(dim):
                for j in range(i + 1, dim):
                    val = float(mat[i, j])
                    if abs(val) > 0.0:
                        phi_dict[(i, j)] = val

    psi_dict: dict[tuple[int, int, int], float] = {}
    if psi_3body is not None:
        for (i, j, l), val in psi_3body.items():
            if len({i, j, l}) != 3:
                continue
            key = tuple(sorted((i, j, l)))
            psi_dict[(key[0], key[1], key[2])] = psi_dict.get(
                (key[0], key[1], key[2]), 0.0
            ) + float(val)

    for idx, st in enumerate(states):
        e = 0.0
        if h_vec is not None:
            for i in st:
                e += float(h_vec[i])
        if phi_dict:
            for i, j in itertools.combinations(st, 2):
                e += phi_dict.get((i, j), 0.0)
        if psi_dict:
            for i, j, l in itertools.combinations(st, 3):
                e += psi_dict.get((i, j, l), 0.0)
        energies[idx] = e
    return energies


def _exterior_power_matrix(
    u_mat: np.ndarray,
    row_states: Sequence[tuple[int, ...]],
    col_states: Sequence[tuple[int, ...]],
) -> np.ndarray:
    u_arr = np.asarray(u_mat, dtype=np.complex128)
    n_r = len(row_states)
    n_c = len(col_states)
    k = len(row_states[0]) if n_r > 0 else 0
    out = np.zeros((n_r, n_c), dtype=np.complex128)
    if k == 0:
        out[:] = 1.0
        return out
    row_arr = np.asarray(row_states, dtype=np.int64)
    col_arr = np.asarray(col_states, dtype=np.int64)
    for j in range(n_c):
        cols = col_arr[j]
        sub = u_arr[row_arr[:, :, None], cols[None, None, :]]
        out[:, j] = np.linalg.det(sub)
    return out


def _duplicate_probability(
    subsets: Sequence[tuple[int, ...]],
    probs: np.ndarray,
    duplicate_pairs: Sequence[tuple[int, int]],
) -> float:
    if not duplicate_pairs:
        return 0.0
    total = 0.0
    for idx, s in enumerate(subsets):
        s_set = set(s)
        if any(a in s_set and b in s_set for a, b in duplicate_pairs):
            total += float(probs[idx])
    return float(total)


def simulate_as_ifpp_exact(
    v_unitary: np.ndarray,
    w_act: np.ndarray,
    q_act: np.ndarray,
    k: int,
    phi_2body: dict[tuple[int, int], float] | np.ndarray | None = None,
    psi_3body: dict[tuple[int, int, int], float] | None = None,
    h_1body: Sequence[float] | np.ndarray | None = None,
    duplicate_pairs: Sequence[tuple[int, int]] = (),
) -> ExactSimulationResult:
    v_arr = np.asarray(v_unitary, dtype=np.complex128)
    w_arr = np.asarray(w_act, dtype=np.complex128)
    q_arr = np.asarray(q_act, dtype=np.complex128)
    m = v_arr.shape[0]
    r = w_arr.shape[0]
    if v_arr.shape != (m, m):
        raise ValueError(f"v_unitary must be square, got {v_arr.shape}")
    if w_arr.shape != (r, r):
        raise ValueError(f"w_act must be square, got {w_arr.shape}")
    if q_arr.shape[0] != r or q_arr.shape[1] < k:
        raise ValueError(f"q_act must have shape ({r}, >= {k}), got {q_arr.shape}")

    act_states, _ = dicke_basis(r, k)
    full_states, _ = dicke_basis(m, k)

    q_iso = q_arr[:, :k]
    q_sub = q_iso[np.asarray(act_states, dtype=np.int64), :]
    amp_after_q = np.linalg.det(q_sub)

    energies = _compute_syn_energies(act_states, phi_2body, psi_3body, h_1body)
    amp_after_d = amp_after_q * np.exp(-1j * energies)

    w_ext = _exterior_power_matrix(w_arr, act_states, act_states)
    amp_after_w = w_ext @ amp_after_d

    v_ext = _exterior_power_matrix(v_arr[:, :r], full_states, act_states)
    full_amps = v_ext @ amp_after_w
    full_probs = np.real(np.conj(full_amps) * full_amps)
    norm_val = float(np.sum(full_probs))
    dup_prob = _duplicate_probability(full_states, full_probs, duplicate_pairs)

    return ExactSimulationResult(
        num_modes=m,
        active_modes=r,
        k=k,
        subsets=full_states,
        amplitudes=full_amps,
        probabilities=full_probs,
        state_norm=norm_val,
        duplicate_prob=dup_prob,
    )


def simulate_naive_ifpp_exact(
    w_full: np.ndarray,
    q_full: np.ndarray,
    k: int,
    phi_2body: dict[tuple[int, int], float] | np.ndarray | None = None,
    psi_3body: dict[tuple[int, int, int], float] | None = None,
    h_1body: Sequence[float] | np.ndarray | None = None,
    duplicate_pairs: Sequence[tuple[int, int]] = (),
) -> ExactSimulationResult:
    w_arr = np.asarray(w_full, dtype=np.complex128)
    q_arr = np.asarray(q_full, dtype=np.complex128)
    m = w_arr.shape[0]
    full_states, _ = dicke_basis(m, k)

    q_iso = q_arr[:, :k]
    q_sub = q_iso[np.asarray(full_states, dtype=np.int64), :]
    amp_after_q = np.linalg.det(q_sub)

    energies = _compute_syn_energies(full_states, phi_2body, psi_3body, h_1body)
    amp_after_d = amp_after_q * np.exp(-1j * energies)

    w_ext = _exterior_power_matrix(w_arr, full_states, full_states)
    full_amps = w_ext @ amp_after_d
    full_probs = np.real(np.conj(full_amps) * full_amps)
    norm_val = float(np.sum(full_probs))
    dup_prob = _duplicate_probability(full_states, full_probs, duplicate_pairs)

    return ExactSimulationResult(
        num_modes=m,
        active_modes=m,
        k=k,
        subsets=full_states,
        amplitudes=full_amps,
        probabilities=full_probs,
        state_norm=norm_val,
        duplicate_prob=dup_prob,
    )


def _givens_2x2(theta: float, phi: float) -> np.ndarray:
    c = math.cos(theta)
    s = math.sin(theta)
    ep = complex(math.cos(phi), math.sin(phi))
    em = complex(math.cos(phi), -math.sin(phi))
    return np.array([[c, -em * s], [ep * s, c]], dtype=np.complex128)


def decompose_unitary_givens(
    u_mat: np.ndarray,
) -> tuple[list[tuple[int, float, float]], np.ndarray]:
    u = np.array(u_mat, dtype=np.complex128, copy=True)
    m = u.shape[0]
    if u.shape != (m, m):
        raise ValueError(f"Expected square unitary, got {u.shape}")
    left_gates: list[tuple[int, float, float]] = []

    for col in range(m - 1):
        for row in range(m - 1, col, -1):
            a = u[row - 1, col]
            b = u[row, col]
            r_norm = math.hypot(abs(a), abs(b))
            if r_norm < 1e-15 or abs(b) < 1e-15:
                continue
            theta = math.atan2(abs(b), abs(a))
            if abs(a) < 1e-15:
                phi = float(np.angle(b))
            else:
                phi = float(np.angle(b) - np.angle(a))
            g = _givens_2x2(theta, phi)
            g_dag = g.conj().T
            u[row - 1 : row + 1, :] = g_dag @ u[row - 1 : row + 1, :]
            left_gates.append((row - 1, theta, phi))

    diag_phases = np.angle(np.diag(u))
    apply_order = list(reversed(left_gates))
    return apply_order, diag_phases


def fermionic_givens_ops(
    q0: cirq.Qid,
    q1: cirq.Qid,
    theta: float,
    phi: float = 0.0,
) -> list[cirq.Operation]:
    ops: list[cirq.Operation] = []
    if abs(phi) > 1e-15:
        ops.append(cirq.ZPowGate(exponent=-phi / math.pi).on(q1))
    if abs(theta) > 1e-15:
        ops.append(cirq.givens(-theta).on(q0, q1))
    if abs(phi) > 1e-15:
        ops.append(cirq.ZPowGate(exponent=phi / math.pi).on(q1))
    return ops


def flo_unitary_ops(
    u_mat: np.ndarray,
    qubits: Sequence[cirq.Qid],
) -> list[cirq.Operation]:
    gates, diag_phases = decompose_unitary_givens(u_mat)
    ops: list[cirq.Operation] = []
    for idx, alpha in enumerate(diag_phases):
        if abs(float(alpha)) > 1e-15:
            ops.append(cirq.ZPowGate(exponent=float(alpha) / math.pi).on(qubits[idx]))
    for p, theta, phi in gates:
        ops.extend(fermionic_givens_ops(qubits[p], qubits[p + 1], theta, phi))
    return ops


def hubbard_2body_ops(
    q0: cirq.Qid,
    q1: cirq.Qid,
    phi: float,
    native_rzz: bool = False,
) -> list[cirq.Operation]:
    if abs(phi) <= 1e-15:
        return []
    if not native_rzz:
        return [cirq.CZPowGate(exponent=-phi / math.pi).on(q0, q1)]
    return [
        cirq.rz(-0.5 * phi).on(q0),
        cirq.rz(-0.5 * phi).on(q1),
        cirq.ZZPowGate(exponent=phi / (2.0 * math.pi), global_shift=-0.5).on(q0, q1),
    ]


def hubbard_3body_ops(
    q0: cirq.Qid,
    q1: cirq.Qid,
    q2: cirq.Qid,
    psi: float,
) -> list[cirq.Operation]:
    if abs(psi) <= 1e-15:
        return []
    return [cirq.CCZPowGate(exponent=-psi / math.pi).on(q0, q1, q2)]


def compile_as_ifpp_to_cirq(
    v_unitary: np.ndarray,
    w_act: np.ndarray,
    q_act: np.ndarray,
    k: int,
    phi_2body: dict[tuple[int, int], float] | np.ndarray | None = None,
    psi_3body: dict[tuple[int, int, int], float] | None = None,
    h_1body: Sequence[float] | np.ndarray | None = None,
    qubits: Sequence[cirq.Qid] | None = None,
    native_rzz: bool = False,
    measure: bool = False,
    measurement_key: str = "m",
) -> tuple[cirq.Circuit, list[cirq.Qid]]:
    v_arr = np.asarray(v_unitary, dtype=np.complex128)
    w_arr = np.asarray(w_act, dtype=np.complex128)
    q_arr = np.asarray(q_act, dtype=np.complex128)
    m = v_arr.shape[0]
    r = w_arr.shape[0]

    if q_arr.shape == (r, k):
        u_q, _ = np.linalg.qr(q_arr, mode="complete")
        for col in range(k):
            ov = np.vdot(u_q[:, col], q_arr[:, col])
            if abs(ov) > 1e-12:
                u_q[:, col] *= ov / abs(ov)
        q_full_u = u_q
    elif q_arr.shape == (r, r):
        q_full_u = q_arr
    else:
        raise ValueError(f"Unsupported q_act shape {q_arr.shape} for r={r}, k={k}")

    q_list = (
        list(qubits)
        if qubits is not None
        else [cirq.LineQubit(i) for i in range(m)]
    )
    if len(q_list) != m:
        raise ValueError(f"Expected {m} qubits, got {len(q_list)}")

    ops: list[cirq.Operation] = [cirq.X(q_list[i]) for i in range(k)]
    ops.extend(flo_unitary_ops(q_full_u, q_list[:r]))

    if h_1body is not None:
        h_vec = np.asarray(h_1body, dtype=np.float64)
        for i in range(r):
            if abs(float(h_vec[i])) > 1e-15:
                ops.append(
                    cirq.ZPowGate(exponent=-float(h_vec[i]) / math.pi).on(q_list[i])
                )

    if phi_2body is not None:
        if isinstance(phi_2body, dict):
            items_2 = list(phi_2body.items())
        else:
            mat = np.asarray(phi_2body, dtype=np.float64)
            items_2 = [
                ((i, j), float(mat[i, j]))
                for i in range(r)
                for j in range(i + 1, r)
                if abs(float(mat[i, j])) > 1e-15
            ]
        for (i, j), val in items_2:
            if i != j:
                ops.extend(
                    hubbard_2body_ops(q_list[i], q_list[j], float(val), native_rzz=native_rzz)
                )

    if psi_3body is not None:
        for (i, j, l), val in psi_3body.items():
            ops.extend(hubbard_3body_ops(q_list[i], q_list[j], q_list[l], float(val)))

    ops.extend(flo_unitary_ops(w_arr, q_list[:r]))
    ops.extend(flo_unitary_ops(v_arr, q_list))

    if measure:
        ops.append(cirq.measure(*q_list, key=measurement_key))

    return cirq.Circuit(ops), q_list


def extract_dicke_probs_from_cirq(
    circuit: cirq.Circuit,
    qubits: Sequence[cirq.Qid],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    sim = cirq.Simulator(dtype=np.complex128)
    res = sim.simulate(circuit, qubit_order=list(qubits))
    sv = np.asarray(res.final_state_vector, dtype=np.complex128)
    m = len(qubits)
    states, _ = dicke_basis(m, k)
    amps = np.zeros(len(states), dtype=np.complex128)
    for idx, s in enumerate(states):
        bit_idx = 0
        for pos in s:
            bit_idx |= 1 << (m - 1 - pos)
        amps[idx] = sv[bit_idx]
    probs = np.real(np.conj(amps) * amps)
    return amps, probs


def build_dual_rail_ghz_as_ifpp(
    theta: float,
    qubits: Sequence[cirq.Qid] | None = None,
    measure: bool = False,
    measurement_key: str = "m",
) -> tuple[cirq.Circuit, list[cirq.Qid]]:
    if qubits is None:
        q = [cirq.LineQubit(i) for i in range(7)]
    else:
        q = list(qubits)
        if len(q) != 7:
            raise ValueError(f"Expected 7 qubits for Dual-Rail GHZ AS-IFPP, got {len(q)}")

    a0, b0, c0, a1, b1, c1, a0p = q
    ops: list[cirq.Operation] = [
        cirq.X(a0),
        cirq.X(b0),
        cirq.X(c0),
        cirq.givens(-math.pi / 4.0).on(a0, a1),
        cirq.givens(-float(theta)).on(b0, b1),
        cirq.givens(-math.pi / 4.0).on(c0, c1),
        cirq.CZ(a1, b1),
        cirq.CZ(b1, c1),
        cirq.givens(math.pi / 4.0).on(a0, a1),
        cirq.givens(math.pi / 4.0).on(c0, c1),
        cirq.givens(-math.pi / 4.0).on(a0, a0p),
    ]
    if measure:
        ops.append(cirq.measure(*q, key=measurement_key))
    return cirq.Circuit(ops), q


def evaluate_dual_rail_samples(
    samples: np.ndarray,
    k: int = 3,
) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.uint8)
    total = int(arr.shape[0])
    weights = np.sum(arr, axis=1)
    post_mask = weights == k
    post_arr = arr[post_mask]
    survival = float(np.sum(post_mask)) / float(total) if total > 0 else 0.0

    def _stats(sub: np.ndarray) -> dict[str, float]:
        n = int(sub.shape[0])
        if n == 0:
            return {
                "count": 0.0,
                "p_tri": 0.0,
                "p_dup": 0.0,
                "r3": 0.0,
                "r2": 0.0,
                "r3_over_max1_r2": 0.0,
            }
        p1 = np.mean(sub, axis=0)
        p_tri = float(np.mean((sub[:, 3] == 1) & (sub[:, 4] == 1) & (sub[:, 5] == 1)))
        p_dup = float(np.mean((sub[:, 0] == 1) & (sub[:, 6] == 1)))
        denom3 = float(p1[3] * p1[4] * p1[5])
        r3 = p_tri / denom3 if denom3 > 1e-15 else 0.0
        r2_vals = []
        for u, v in ((3, 4), (4, 5), (3, 5)):
            p_uv = float(np.mean((sub[:, u] == 1) & (sub[:, v] == 1)))
            d2 = float(p1[u] * p1[v])
            r2_vals.append(p_uv / d2 if d2 > 1e-15 else 0.0)
        r2 = float(max(r2_vals))
        return {
            "count": float(n),
            "p_tri": p_tri,
            "p_dup": p_dup,
            "r3": r3,
            "r2": r2,
            "r3_over_max1_r2": r3 / max(1.0, r2),
        }

    return {
        "total_shots": total,
        "valid_shots": int(np.sum(post_mask)),
        "survival_rate": survival,
        "raw": _stats(arr),
        "postselected": _stats(post_arr),
    }


def _all_principal_minors(mat: np.ndarray) -> list[float]:
    n = mat.shape[0]
    minors: list[float] = []
    for size in range(1, n + 1):
        for idxs in itertools.combinations(range(n), size):
            sub = mat[np.ix_(idxs, idxs)]
            minors.append(float(np.linalg.det(sub)))
    return minors


def verify_theorem1_psd_ndpp(
    n_random: int = 50000,
    n_adversarial: int = 300,
    delta_adv: float = 0.2,
    epsilon_adv: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    g_raw = rng.normal(size=(n_random, 3, 3))
    cov = np.einsum("nij,nkj->nik", g_raw, g_raw)
    diag = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    s_mats = cov / (diag[:, :, None] * diag[:, None, :])
    s12 = s_mats[:, 0, 1]
    s13 = s_mats[:, 0, 2]
    s23 = s_mats[:, 1, 2]
    deltas = np.maximum(np.maximum(np.abs(s12), np.abs(s13)), np.abs(s23))

    epsilons = rng.uniform(0.0, 1.5, size=n_random)
    max_a12 = np.sqrt(np.maximum(0.0, s12**2 + epsilons))
    max_a13 = np.sqrt(np.maximum(0.0, s13**2 + epsilons))
    max_a23 = np.sqrt(np.maximum(0.0, s23**2 + epsilons))
    a12 = rng.uniform(-1.0, 1.0, size=n_random) * max_a12
    a13 = rng.uniform(-1.0, 1.0, size=n_random) * max_a13
    a23 = rng.uniform(-1.0, 1.0, size=n_random) * max_a23

    det_s = (
        1.0
        + 2.0 * s12 * s13 * s23
        - s12**2
        - s13**2
        - s23**2
    )
    v0 = a23
    v1 = -a13
    v2 = a12
    quad = (
        v0**2
        + v1**2
        + v2**2
        + 2.0 * (s12 * v0 * v1 + s13 * v0 * v2 + s23 * v1 * v2)
    )
    det_l = det_s + quad
    bounds = 1.0 + 8.0 * (deltas**3) + 3.0 * (1.0 + 2.0 * deltas) * epsilons
    gaps = det_l - bounds
    r2_actual = np.maximum(
        np.maximum(1.0 - s12**2 + a12**2, 1.0 - s13**2 + a13**2),
        1.0 - s23**2 + a23**2,
    )
    ratios_over_r2 = det_l / np.maximum(1.0, r2_actual)

    marginal_max_gap = -1e9
    for idx in range(min(2000, n_random)):
        s_m = s_mats[idx]
        a_m = np.array(
            [
                [0.0, a12[idx], a13[idx]],
                [-a12[idx], 0.0, a23[idx]],
                [-a13[idx], -a23[idx], 0.0],
            ],
            dtype=np.float64,
        )
        l_m = s_m + a_m
        k_m = l_m @ np.linalg.inv(np.eye(3) + l_m)
        kd = np.sqrt(np.diag(k_m))
        kn = k_m / np.outer(kd, kd)
        sk = 0.5 * (kn + kn.T)
        del_k = max(abs(sk[0, 1]), abs(sk[0, 2]), abs(sk[1, 2]))
        r2_k = max(
            float(np.linalg.det(kn[np.ix_([0, 1], [0, 1])])),
            float(np.linalg.det(kn[np.ix_([0, 2], [0, 2])])),
            float(np.linalg.det(kn[np.ix_([1, 2], [1, 2])])),
        )
        eps_k = max(0.0, r2_k - 1.0)
        r3_k = float(np.linalg.det(kn))
        bnd_k = 1.0 + 8.0 * (del_k**3) + 3.0 * (1.0 + 2.0 * del_k) * eps_k
        marginal_max_gap = max(marginal_max_gap, r3_k - bnd_k)

    def _adv_objective(x: np.ndarray) -> float:
        s_off = delta_adv * np.tanh(x[:3])
        s_m = np.array(
            [
                [1.0, s_off[0], s_off[1]],
                [s_off[0], 1.0, s_off[2]],
                [s_off[1], s_off[2], 1.0],
            ],
            dtype=np.float64,
        )
        eigs = np.linalg.eigvalsh(s_m)
        if eigs[0] < -1e-12:
            return 100.0 + abs(float(eigs[0])) * 1000.0
        lims = np.sqrt(np.maximum(0.0, s_off**2 + epsilon_adv))
        a_off = lims * np.tanh(x[3:6])
        v = np.array([a_off[2], -a_off[1], a_off[0]], dtype=np.float64)
        det_val = float(np.linalg.det(s_m) + v @ s_m @ v)
        return -det_val

    best_adv_det = 0.0
    for trial in range(n_adversarial):
        x0 = rng.normal(scale=1.5, size=6)
        res = minimize(
            _adv_objective,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 1000, "xatol": 1e-10, "fatol": 1e-10},
        )
        val = -float(res.fun)
        if val > best_adv_det and val < 50.0:
            best_adv_det = val
    theoretical_adv = 1.0 + 8.0 * (delta_adv**3) + 3.0 * (1.0 + 2.0 * delta_adv) * epsilon_adv

    max_k33_pfaffian = 0
    for bits in itertools.product((-1, 1), repeat=9):
        b_mat = np.asarray(bits, dtype=np.int64).reshape(3, 3)
        val = abs(int(round(float(np.linalg.det(b_mat)))))
        if val > max_k33_pfaffian:
            max_k33_pfaffian = val

    p0_counterexamples: list[dict[str, float]] = []
    for s_val in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        l_cyc = np.array(
            [
                [1.0, 2.0 * s_val, 0.0, 1.0],
                [0.0, 1.0, 2.0 * s_val, 0.0],
                [2.0 * s_val, 0.0, 1.0, 2.0 * s_val],
                [1.0, 2.0 * s_val, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        minors = _all_principal_minors(l_cyc)
        sym_part = 0.5 * (l_cyc + l_cyc.T)
        min_sym_eig = float(np.min(np.linalg.eigvalsh(sym_part)))
        det_tri = float(np.linalg.det(l_cyc[np.ix_([0, 1, 2], [0, 1, 2])]))
        det_dup = float(np.linalg.det(l_cyc[np.ix_([0, 3], [0, 3])]))
        r2_max = max(
            float(np.linalg.det(l_cyc[np.ix_([0, 1], [0, 1])])),
            float(np.linalg.det(l_cyc[np.ix_([1, 2], [1, 2])])),
            float(np.linalg.det(l_cyc[np.ix_([0, 2], [0, 2])])),
        )
        alpha = 1e-4
        k_scaled = (alpha * l_cyc) @ np.linalg.inv(np.eye(4) + alpha * l_cyc)
        r3_marginal = float(
            np.linalg.det(k_scaled[np.ix_([0, 1, 2], [0, 1, 2])])
            / (k_scaled[0, 0] * k_scaled[1, 1] * k_scaled[2, 2])
        )
        p0_counterexamples.append(
            {
                "s": float(s_val),
                "min_all_15_minors": float(min(minors)),
                "min_sym_eigenvalue": min_sym_eig,
                "det_dup_03": det_dup,
                "max_pairwise_r2": r2_max,
                "triadic_r3": det_tri,
                "marginal_k_r3_alpha_1e4": r3_marginal,
            }
        )

    return {
        "n_random_psd_trials": int(n_random),
        "max_psd_bound_gap": float(np.max(gaps)),
        "num_psd_violations": int(np.sum(gaps > 1e-9)),
        "max_psd_r3_over_max1_r2": float(np.max(ratios_over_r2)),
        "max_marginal_k_bound_gap": float(marginal_max_gap),
        "n_adversarial_trials": int(n_adversarial),
        "adversarial_delta": float(delta_adv),
        "adversarial_epsilon": float(epsilon_adv),
        "adversarial_max_det": float(best_adv_det),
        "adversarial_theoretical_bound": float(theoretical_adv),
        "k33_exhaustive_512_max_pfaffian": int(max_k33_pfaffian),
        "k33_hafnian": 6,
        "p0_non_psd_counterexamples": p0_counterexamples,
    }


def verify_theorem2_separation(
    thetas: Sequence[float] = (0.3, 0.2, 0.1, 0.05),
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    m_demo, k_demo = 6, 3
    dup_demo = ((0, 5),)
    v_demo = build_active_subspace_unitary(m_demo, dup_demo)
    r_demo = 5

    g_q = rng.normal(size=(r_demo, r_demo)) + 1j * rng.normal(size=(r_demo, r_demo))
    q_act, _ = np.linalg.qr(g_q)
    g_w = rng.normal(size=(r_demo, r_demo)) + 1j * rng.normal(size=(r_demo, r_demo))
    w_act, _ = np.linalg.qr(g_w)
    phi_act = {
        (i, j): float(rng.uniform(-2.0, 2.0))
        for i in range(r_demo)
        for j in range(i + 1, r_demo)
    }

    q_full_iso = v_demo[:, :r_demo] @ q_act[:, :k_demo]
    naive_w_dups: list[float] = []
    as_ifpp_dups: list[float] = []
    for _ in range(50):
        g_w6 = rng.normal(size=(m_demo, m_demo)) + 1j * rng.normal(size=(m_demo, m_demo))
        w_rand, _ = np.linalg.qr(g_w6)
        phi_rand = {
            (i, j): float(rng.uniform(-2.0, 2.0))
            for i in range(m_demo)
            for j in range(i + 1, m_demo)
        }
        res_naive = simulate_naive_ifpp_exact(
            w_rand, q_full_iso, k_demo, phi_2body=phi_rand, duplicate_pairs=dup_demo
        )
        naive_w_dups.append(float(res_naive.duplicate_prob))

        g_wr = rng.normal(size=(r_demo, r_demo)) + 1j * rng.normal(size=(r_demo, r_demo))
        w_act_rand, _ = np.linalg.qr(g_wr)
        phi_act_rand = {
            (i, j): float(rng.uniform(-2.0, 2.0))
            for i in range(r_demo)
            for j in range(i + 1, r_demo)
        }
        res_as_rand = simulate_as_ifpp_exact(
            v_demo,
            w_act_rand,
            q_act,
            k_demo,
            phi_2body=phi_act_rand,
            duplicate_pairs=dup_demo,
        )
        as_ifpp_dups.append(float(res_as_rand.duplicate_prob))

    phi_full = {
        (i, j): float(rng.uniform(-2.0, 2.0))
        for i in range(m_demo)
        for j in range(i + 1, m_demo)
    }
    naive_dpp = simulate_naive_ifpp_exact(
        np.eye(m_demo), q_full_iso, k_demo, phi_2body=None, duplicate_pairs=dup_demo
    )
    naive_wi = simulate_naive_ifpp_exact(
        np.eye(m_demo), q_full_iso, k_demo, phi_2body=phi_full, duplicate_pairs=dup_demo
    )
    fixed_as = simulate_as_ifpp_exact(
        v_demo, w_act, q_act, k_demo, phi_2body=phi_act, duplicate_pairs=dup_demo
    )

    circ_fixed, q_fixed = compile_as_ifpp_to_cirq(
        v_demo, w_act, q_act, k_demo, phi_2body=phi_act, measure=False
    )
    _, probs_cirq_fixed = extract_dicke_probs_from_cirq(circ_fixed, q_fixed, k_demo)
    cirq_exact_diff = float(np.max(np.abs(fixed_as.probabilities - probs_cirq_fixed)))

    ghz_sweep: list[dict[str, float]] = []
    for th in thetas:
        circ, q_list = build_dual_rail_ghz_as_ifpp(float(th), measure=False)
        _, probs = extract_dicke_probs_from_cirq(circ, q_list, 3)
        states, idx_map = dicke_basis(7, 3)
        p1 = np.zeros(7, dtype=np.float64)
        p2 = np.zeros((7, 7), dtype=np.float64)
        for idx, s in enumerate(states):
            pr = float(probs[idx])
            for x in s:
                p1[x] += pr
            for u, v in itertools.combinations(s, 2):
                p2[u, v] += pr
        p_tri = float(probs[idx_map[(3, 4, 5)]])
        p_dup = float(p2[0, 6])
        r3 = p_tri / float(p1[3] * p1[4] * p1[5])
        r2 = max(
            float(p2[3, 4] / (p1[3] * p1[4])),
            float(p2[4, 5] / (p1[4] * p1[5])),
            float(p2[3, 5] / (p1[3] * p1[5])),
        )
        analytic_p = math.sin(float(th)) ** 2
        analytic_ratio = 1.0 / analytic_p
        ghz_sweep.append(
            {
                "theta": float(th),
                "p_tri": p_tri,
                "p_dup": p_dup,
                "r3": r3,
                "r2": r2,
                "r3_over_max1_r2": r3 / max(1.0, r2),
                "analytic_ratio": analytic_ratio,
                "ratio_abs_err": abs((r3 / max(1.0, r2)) - analytic_ratio),
                "exceeds_psd_ndpp_9x": float((r3 / max(1.0, r2)) > 9.0),
            }
        )

    return {
        "m6_k3_naive_wi_max_prob_diff_vs_dpp": float(
            np.max(np.abs(naive_wi.probabilities - naive_dpp.probabilities))
        ),
        "m6_k3_naive_generic_w_mean_dup_prob": float(np.mean(naive_w_dups)),
        "m6_k3_naive_generic_w_max_dup_prob": float(np.max(naive_w_dups)),
        "m6_k3_as_ifpp_max_dup_prob_50_trials": float(np.max(as_ifpp_dups)),
        "m6_k3_as_ifpp_dup_prob": float(fixed_as.duplicate_prob),
        "m6_k3_as_ifpp_unitary_norm": float(fixed_as.state_norm),
        "m6_k3_as_ifpp_cirq_vs_dicke_max_diff": cirq_exact_diff,
        "dual_rail_ghz_m7_k3_sweep": ghz_sweep,
    }


def build_ibm_kingston_heavy_hex_graph() -> nx.Graph:
    g = nx.Graph()
    for row in range(8):
        r_coord = 2 * row
        for col in range(16):
            node = cirq.GridQubit(r_coord, col)
            g.add_node(node)
            if col > 0:
                g.add_edge(cirq.GridQubit(r_coord, col - 1), node)
    for row in range(7):
        bridge_cols = (3, 7, 11, 15) if row % 2 == 0 else (1, 5, 9, 13)
        r_mid = 2 * row + 1
        for col in bridge_cols:
            mid = cirq.GridQubit(r_mid, col)
            g.add_node(mid)
            g.add_edge(cirq.GridQubit(2 * row, col), mid)
            g.add_edge(mid, cirq.GridQubit(2 * row + 2, col))
    return g


def find_willow_7q_t_layout(
    device: cirq.Device | None = None,
) -> list[cirq.GridQubit]:
    dev = (
        device
        if device is not None
        else cirq_google.engine.create_device_from_processor_id("willow_pink")
    )
    g = dev.metadata.nx_graph
    mean_r = sum(q.row for q in g.nodes()) / float(len(g.nodes()))
    mean_c = sum(q.col for q in g.nodes()) / float(len(g.nodes()))
    candidates = sorted(
        g.nodes(),
        key=lambda q: ((q.row - mean_r) ** 2 + (q.col - mean_c) ** 2, q.row, q.col),
    )
    for hub in candidates:
        r, c = hub.row, hub.col
        layout = {
            "a0": cirq.GridQubit(r, c - 2),
            "b0": cirq.GridQubit(r - 1, c),
            "c0": cirq.GridQubit(r, c + 2),
            "a1": cirq.GridQubit(r, c - 1),
            "b1": cirq.GridQubit(r, c),
            "c1": cirq.GridQubit(r, c + 1),
            "a0p": cirq.GridQubit(r + 1, c - 2),
        }
        req_edges = (
            ("a0p", "a0"),
            ("a0", "a1"),
            ("a1", "b1"),
            ("b1", "b0"),
            ("b1", "c1"),
            ("c1", "c0"),
        )
        if all(q in g for q in layout.values()) and all(
            g.has_edge(layout[u], layout[v]) for u, v in req_edges
        ):
            return [
                layout["a0"],
                layout["b0"],
                layout["c0"],
                layout["a1"],
                layout["b1"],
                layout["c1"],
                layout["a0p"],
            ]
    raise RuntimeError("Failed to find 0-SWAP 7Q T-layout on willow_pink")


def find_kingston_7q_t_layout(
    graph: nx.Graph | None = None,
) -> list[cirq.GridQubit]:
    g = graph if graph is not None else build_ibm_kingston_heavy_hex_graph()
    deg3 = sorted([q for q in g.nodes() if g.degree(q) == 3])
    for hub in deg3:
        nbrs = sorted(g.neighbors(hub))
        for b0_idx in range(3):
            b0 = nbrs[b0_idx]
            rem = [nbrs[i] for i in range(3) if i != b0_idx]
            for a1, c1 in ((rem[0], rem[1]), (rem[1], rem[0])):
                a0_cands = [x for x in g.neighbors(a1) if x != hub and x != b0 and x != c1]
                c0_cands = [x for x in g.neighbors(c1) if x != hub and x != b0 and x != a1]
                for a0 in a0_cands:
                    a0p_cands = [
                        x
                        for x in g.neighbors(a0)
                        if x not in {hub, b0, a1, c1}
                    ]
                    for a0p in a0p_cands:
                        for c0 in c0_cands:
                            if c0 not in {a0, a0p}:
                                return [a0, b0, c0, a1, hub, c1, a0p]
    raise RuntimeError("Failed to find 0-SWAP 7Q T-layout on ibm_kingston heavy-hex")


def find_1d_snake_path(
    graph: nx.Graph,
    num_qubits: int,
) -> list[cirq.GridQubit]:
    nodes = sorted(graph.nodes())
    mean_r = sum(q.row for q in nodes) / float(len(nodes))
    mean_c = sum(q.col for q in nodes) / float(len(nodes))
    starts = sorted(
        nodes,
        key=lambda q: ((q.row - mean_r) ** 2 + (q.col - mean_c) ** 2, q.row, q.col),
    )

    for start in starts[:12]:
        visited = {start}
        path = [start]

        def _dfs() -> bool:
            if len(path) == num_qubits:
                return True
            curr = path[-1]
            nbrs = [n for n in graph.neighbors(curr) if n not in visited]
            nbrs.sort(
                key=lambda q: (
                    sum(1 for x in graph.neighbors(q) if x not in visited),
                    (q.row - mean_r) ** 2 + (q.col - mean_c) ** 2,
                    q.row,
                    q.col,
                )
            )
            for nxt in nbrs:
                visited.add(nxt)
                path.append(nxt)
                if _dfs():
                    return True
                path.pop()
                visited.remove(nxt)
            return False

        if _dfs():
            return path
    raise RuntimeError(f"Failed to find 1D snake of length {num_qubits}")


def _assert_edges_valid(
    circuit: cirq.Circuit,
    graph: nx.Graph,
) -> None:
    for op in circuit.all_operations():
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate):
            u, v = op.qubits
            if not graph.has_edge(u, v):
                raise RuntimeError(f"Non-adjacent 2Q operation on {u}, {v}")


def _count_circuit_gates(
    circuit: cirq.Circuit,
) -> dict[str, int]:
    n_cz = 0
    n_rzz = 0
    n_other_2q = 0
    n_1q = 0
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.MeasurementGate):
            continue
        if len(op.qubits) == 2:
            if isinstance(op.gate, cirq.CZPowGate):
                n_cz += 1
            elif isinstance(op.gate, cirq.ZZPowGate):
                n_rzz += 1
            else:
                n_other_2q += 1
        elif len(op.qubits) == 1:
            n_1q += 1
    return {
        "cz": n_cz,
        "rzz": n_rzz,
        "other_2q": n_other_2q,
        "total_2q": n_cz + n_rzz + n_other_2q,
        "one_q": n_1q,
        "depth": len(circuit),
    }


class HeronR2NoiseModel(cirq.NoiseModel):
    def __init__(
        self,
        p_cz: float = 0.00203,
        p_rzz: float = 0.00203,
        p_1q: float = 0.00025,
        p_readout: float = 0.010,
        t1_us: float = 250.0,
        t2_us: float = 150.0,
        t_1q_ns: float = 32.0,
        t_2q_ns: float = 68.0,
    ) -> None:
        self.p_cz = float(p_cz)
        self.p_rzz = float(p_rzz)
        self.p_1q = float(p_1q)
        self.p_readout = float(p_readout)
        self.t1_ns = float(t1_us) * 1000.0
        self.t2_ns = float(t2_us) * 1000.0
        self.t_1q_ns = float(t_1q_ns)
        self.t_2q_ns = float(t_2q_ns)

    def _thermal_channels(
        self,
        dt_ns: float,
        qubits: Sequence[cirq.Qid],
    ) -> list[cirq.Operation]:
        if dt_ns <= 0.0:
            return []
        gamma_1 = 1.0 - math.exp(-dt_ns / self.t1_ns)
        inv_tphi = max(0.0, (1.0 / self.t2_ns) - (1.0 / (2.0 * self.t1_ns)))
        gamma_phi = 1.0 - math.exp(-dt_ns * inv_tphi)
        if gamma_1 <= 1e-12 and gamma_phi <= 1e-12:
            return []
        k0 = np.array(
            [[1.0, 0.0], [0.0, math.sqrt((1.0 - gamma_1) * (1.0 - gamma_phi))]],
            dtype=np.complex128,
        )
        k1 = np.array([[0.0, math.sqrt(gamma_1)], [0.0, 0.0]], dtype=np.complex128)
        k2 = np.array(
            [[0.0, 0.0], [0.0, math.sqrt((1.0 - gamma_1) * gamma_phi)]],
            dtype=np.complex128,
        )
        chan = cirq.KrausChannel([k0, k1, k2])
        return [chan.on(q) for q in qubits]

    def noisy_moment(
        self,
        moment: cirq.Moment,
        system_qubits: Sequence[cirq.Qid],
    ) -> list[cirq.Moment]:
        has_meas = any(isinstance(op.gate, cirq.MeasurementGate) for op in moment.operations)
        if has_meas:
            pre_ops: list[cirq.Operation] = []
            for op in moment.operations:
                if isinstance(op.gate, cirq.MeasurementGate):
                    for q in op.qubits:
                        if self.p_readout > 0.0:
                            pre_ops.append(cirq.bit_flip(self.p_readout).on(q))
            return [cirq.Moment(pre_ops), moment] if pre_ops else [moment]

        has_2q = any(len(op.qubits) == 2 for op in moment.operations)
        has_phys_1q = any(
            len(op.qubits) == 1 and not isinstance(op.gate, cirq.ZPowGate)
            for op in moment.operations
        )
        dt_ns = self.t_2q_ns if has_2q else (self.t_1q_ns if has_phys_1q else 0.0)

        gate_noise: list[cirq.Operation] = []
        for op in moment.operations:
            if len(op.qubits) == 2:
                p_err = self.p_rzz if isinstance(op.gate, cirq.ZZPowGate) else self.p_cz
                if p_err > 0.0:
                    gate_noise.append(cirq.depolarize(p_err, n_qubits=2).on(*op.qubits))
            elif len(op.qubits) == 1 and not isinstance(op.gate, cirq.ZPowGate):
                if self.p_1q > 0.0:
                    gate_noise.append(cirq.depolarize(self.p_1q, n_qubits=1).on(op.qubits[0]))

        thermal_ops = self._thermal_channels(dt_ns, system_qubits)
        out = [moment]
        if gate_noise:
            out.append(cirq.Moment(gate_noise))
        if thermal_ops:
            out.append(cirq.Moment(thermal_ops))
        return out


def compile_for_ibm_kingston_native(
    circuit: cirq.Circuit,
    kingston_graph: nx.Graph | None = None,
) -> cirq.Circuit:
    g = kingston_graph if kingston_graph is not None else build_ibm_kingston_heavy_hex_graph()
    compiled_ops: list[cirq.Operation] = []
    cz_gateset = cirq.CZTargetGateset()
    for op in circuit.all_operations():
        if isinstance(op.gate, cirq.MeasurementGate):
            compiled_ops.append(op)
        elif isinstance(op.gate, cirq.ZZPowGate):
            compiled_ops.append(op)
        elif isinstance(op.gate, cirq.CZPowGate) and math.isclose(
            abs(float(op.gate.exponent)) % 2.0, 1.0, abs_tol=1e-9
        ):
            compiled_ops.append(cirq.CZ(*op.qubits))
        elif len(op.qubits) == 2:
            sub = cirq.optimize_for_target_gateset(cirq.Circuit(op), gateset=cz_gateset)
            compiled_ops.extend(sub.all_operations())
        else:
            compiled_ops.append(op)
    out = cirq.Circuit(compiled_ops)
    _assert_edges_valid(out, g)
    return out


def run_on_willow_pink_qvm(
    circuit: cirq.Circuit,
    qubit_order: Sequence[cirq.Qid],
    num_shots: int = 16384,
    seed: int = 42,
    cpu_threads: int = 4,
    measurement_key: str = "m",
) -> HardwareRunOutput:
    t0 = time.perf_counter()
    dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    _assert_edges_valid(circuit, dev.metadata.nx_graph)

    has_meas = any(
        isinstance(op.gate, cirq.MeasurementGate) and op.gate.key == measurement_key
        for op in circuit.all_operations()
    )
    run_circ = circuit
    if not has_meas:
        run_circ = circuit + cirq.Circuit(cirq.measure(*qubit_order, key=measurement_key))

    compiled = cirq.optimize_for_target_gateset(
        run_circ, gateset=cirq_google.GoogleCZTargetGateset()
    )
    eng = cirq_google.engine.create_default_noisy_quantum_virtual_machine(
        processor_id="willow_pink",
        simulator_class=qsimcirq.QSimSimulator,
        qsim_options=qsimcirq.QSimOptions(cpu_threads=int(cpu_threads)),
        seed=int(seed),
    )
    proc = eng.get_processor("willow_pink")
    proc.get_device().validate_circuit(compiled)
    res = proc.get_sampler().run(compiled, repetitions=int(num_shots))
    raw_samples = np.asarray(res.measurements[measurement_key], dtype=np.uint8)
    counts = _count_circuit_gates(compiled)
    return HardwareRunOutput(
        backend="willow_pink_qvm_live",
        processor_id="willow_pink",
        num_qubits=len(qubit_order),
        num_shots=int(num_shots),
        compiled_cz_gates=int(counts["cz"]),
        compiled_rzz_gates=int(counts["rzz"]),
        compiled_total_2q_gates=int(counts["total_2q"]),
        compiled_1q_gates=int(counts["one_q"]),
        compiled_depth=int(counts["depth"]),
        routed_swaps=0,
        validate_circuit_passed=True,
        runtime_seconds=float(time.perf_counter() - t0),
        raw_samples=raw_samples,
    )


def run_on_ibm_kingston_sim(
    circuit: cirq.Circuit,
    qubit_order: Sequence[cirq.Qid],
    num_shots: int = 16384,
    seed: int = 42,
    cpu_threads: int = 4,
    measurement_key: str = "m",
    noise_model: HeronR2NoiseModel | None = None,
    kingston_graph: nx.Graph | None = None,
) -> HardwareRunOutput:
    t0 = time.perf_counter()
    g = kingston_graph if kingston_graph is not None else build_ibm_kingston_heavy_hex_graph()

    has_meas = any(
        isinstance(op.gate, cirq.MeasurementGate) and op.gate.key == measurement_key
        for op in circuit.all_operations()
    )
    run_circ = circuit
    if not has_meas:
        run_circ = circuit + cirq.Circuit(cirq.measure(*qubit_order, key=measurement_key))

    compiled = compile_for_ibm_kingston_native(run_circ, kingston_graph=g)
    counts = _count_circuit_gates(compiled)
    nm = noise_model if noise_model is not None else HeronR2NoiseModel()
    noisy_circ = compiled.with_noise(nm)

    sim = qsimcirq.QSimSimulator(
        qsim_options=qsimcirq.QSimOptions(cpu_threads=int(cpu_threads)),
        seed=int(seed),
    )
    res = sim.run(noisy_circ, repetitions=int(num_shots))
    raw_samples = np.asarray(res.measurements[measurement_key], dtype=np.uint8)
    return HardwareRunOutput(
        backend="ibm_kingston_heron_r2_noise",
        processor_id="ibm_kingston",
        num_qubits=len(qubit_order),
        num_shots=int(num_shots),
        compiled_cz_gates=int(counts["cz"]),
        compiled_rzz_gates=int(counts["rzz"]),
        compiled_total_2q_gates=int(counts["total_2q"]),
        compiled_1q_gates=int(counts["one_q"]),
        compiled_depth=int(counts["depth"]),
        routed_swaps=0,
        validate_circuit_passed=True,
        runtime_seconds=float(time.perf_counter() - t0),
        raw_samples=raw_samples,
    )


def make_triadic_catalog_instance(
    num_modes: int,
    k: int = 3,
    seed: int = 0,
    tri_weight: float = 4.6,
    max_overlap_delta: float = 0.2,
) -> TriadicCatalogInstance:
    if k != 3:
        raise ValueError(f"Triadic catalog requires k=3, got {k}")
    rng = np.random.default_rng(seed)

    if num_modes == 8:
        duplicate_pairs: tuple[tuple[int, int], ...] = ((0, 7),)
        active_modes = 7
        triangles: tuple[tuple[int, int, int], ...] = (
            (0, 1, 2),
            (3, 4, 5),
            (1, 4, 6),
        )
    elif num_modes == 12:
        duplicate_pairs = ((0, 10), (9, 11))
        active_modes = 10
        triangles = (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (2, 5, 9),
        )
    else:
        if num_modes < 7:
            raise ValueError("num_modes must be >= 7 for active r>=6 + duplicate")
        duplicate_pairs = ((0, num_modes - 1),)
        active_modes = num_modes - 1
        tris = []
        for start in range(0, active_modes - 2, 3):
            tris.append((start, start + 1, start + 2))
        if len(tris) < 3 and active_modes >= 7:
            tris.append((1, 4, active_modes - 1))
        triangles = tuple(tris)

    dup_map = {b: a for a, b in duplicate_pairs}
    tri_set = {tuple(sorted(t)) for t in triangles}
    subsets, _ = dicke_basis(num_modes, k)

    unary = rng.uniform(-0.22, 0.22, size=num_modes)
    for a, b in duplicate_pairs:
        unary[b] = unary[a]

    raw_act = np.eye(active_modes, dtype=np.float64)
    perturb = rng.normal(scale=0.05, size=(active_modes, active_modes))
    perturb = 0.5 * (perturb + perturb.T)
    np.fill_diagonal(perturb, 0.0)
    max_abs = float(np.max(np.abs(perturb)))
    if max_abs > 1e-12:
        perturb = perturb * (min(max_overlap_delta * 0.85, max_abs) / max_abs)
    act_gram = raw_act + perturb
    eigs = np.linalg.eigvalsh(act_gram)
    if eigs[0] < 0.05:
        act_gram = (1.0 - 0.1) * np.eye(active_modes) + 0.1 * (act_gram / float(np.max(np.abs(eigs))))
    np.fill_diagonal(act_gram, 1.0)
    max_act_ov = float(
        np.max(np.abs(act_gram - np.diag(np.diag(act_gram))))
    )

    full_gram = np.zeros((num_modes, num_modes), dtype=np.float64)
    for i in range(num_modes):
        ai = dup_map.get(i, i)
        for j in range(num_modes):
            aj = dup_map.get(j, j)
            full_gram[i, j] = act_gram[ai, aj]

    logits = np.zeros(len(subsets), dtype=np.float64)
    valid = np.ones(len(subsets), dtype=bool)
    for idx, s in enumerate(subsets):
        s_set = set(s)
        if any(a in s_set and b in s_set for a, b in duplicate_pairs):
            valid[idx] = False
            logits[idx] = -1e9
            continue
        canon = tuple(sorted(dup_map.get(x, x) for x in s))
        e = float(sum(unary[x] for x in s))
        if canon in tri_set:
            e += float(tri_weight)
        logits[idx] = e

    max_l = float(np.max(logits[valid]))
    weights = np.where(valid, np.exp(logits - max_l), 0.0)
    target_probs = weights / float(np.sum(weights))

    return TriadicCatalogInstance(
        num_modes=num_modes,
        active_modes=active_modes,
        k=k,
        duplicate_pairs=duplicate_pairs,
        triangles=triangles,
        subsets=subsets,
        target_probs=target_probs,
        unary_weights=unary,
        tri_weight=float(tri_weight),
        feature_gram=full_gram,
        max_active_overlap=max_act_ov,
        seed=int(seed),
    )


def samples_to_k_subset_distribution(
    samples: np.ndarray,
    num_modes: int,
    k: int,
) -> tuple[np.ndarray, float, int]:
    arr = np.asarray(samples, dtype=np.uint8)
    total = int(arr.shape[0])
    weights = np.sum(arr, axis=1)
    valid_mask = weights == k
    valid_arr = arr[valid_mask]
    n_valid = int(valid_arr.shape[0])
    survival = float(n_valid) / float(total) if total > 0 else 0.0

    subsets, idx_map = dicke_basis(num_modes, k)
    counts = np.zeros(len(subsets), dtype=np.float64)
    for row in valid_arr:
        s = tuple(int(i) for i in np.flatnonzero(row))
        counts[idx_map[s]] += 1.0
    if n_valid > 0:
        probs = counts / float(n_valid)
    else:
        probs = np.ones(len(subsets), dtype=np.float64) / float(len(subsets))
    return probs, survival, n_valid


def evaluate_distribution_metrics(
    p_model: np.ndarray,
    instance: TriadicCatalogInstance,
    coverage_budgets: Sequence[int] = (1, 2, 4, 8, 16),
    kl_floor: float = 1e-12,
) -> dict[str, Any]:
    p_m = np.asarray(p_model, dtype=np.float64)
    p_t = instance.target_probs
    m = instance.num_modes
    dup_map = {b: a for a, b in instance.duplicate_pairs}
    tri_list = [tuple(sorted(t)) for t in instance.triangles]
    tri_set = set(tri_list)

    p_m_safe = np.clip(p_m, kl_floor, 1.0)
    p_m_safe = p_m_safe / float(np.sum(p_m_safe))
    mask = p_t > 0.0
    kl = float(np.sum(p_t[mask] * np.log(p_t[mask] / p_m_safe[mask])))
    tvd = 0.5 * float(np.sum(np.abs(p_t - p_m)))

    p_dup = _duplicate_probability(instance.subsets, p_m, instance.duplicate_pairs)

    p1 = np.zeros(m, dtype=np.float64)
    p2 = np.zeros((m, m), dtype=np.float64)
    tri_mass: dict[tuple[int, int, int], float] = {t: 0.0 for t in tri_list}
    sub_idx = {s: i for i, s in enumerate(instance.subsets)}

    for idx, s in enumerate(instance.subsets):
        pr = float(p_m[idx])
        for x in s:
            p1[x] += pr
        for u, v in itertools.combinations(s, 2):
            p2[u, v] += pr
        s_set = set(s)
        if not any(a in s_set and b in s_set for a, b in instance.duplicate_pairs):
            canon = tuple(sorted(dup_map.get(x, x) for x in s))
            if canon in tri_set:
                tri_mass[canon] += pr

    r3_vals: list[float] = []
    r2_vals: list[float] = []
    for t in tri_list:
        pt = float(p_m[sub_idx[t]])
        d3 = float(p1[t[0]] * p1[t[1]] * p1[t[2]])
        r3_vals.append(pt / d3 if d3 > 1e-15 else 0.0)
        local_r2 = []
        for u, v in itertools.combinations(t, 2):
            d2 = float(p1[u] * p1[v])
            local_r2.append(float(p2[u, v]) / d2 if d2 > 1e-15 else 0.0)
        r2_vals.append(max(local_r2))

    mean_r3 = float(np.mean(r3_vals))
    mean_r2 = float(np.mean(r2_vals))
    mean_ratio = mean_r3 / max(1.0, mean_r2)
    total_tri_mass = float(sum(tri_mass.values()))

    cov_at_b: dict[str, float] = {}
    for b_val in coverage_budgets:
        cov = float(
            np.mean([1.0 - (1.0 - tri_mass[t]) ** int(b_val) for t in tri_list])
        )
        cov_at_b[f"cov@{int(b_val)}"] = cov

    return {
        "kl": kl,
        "tvd": tvd,
        "p_dup": p_dup,
        "mean_r3": mean_r3,
        "mean_r2": mean_r2,
        "r3_over_max1_r2": mean_ratio,
        "planted_triangle_mass": total_tri_mass,
        **cov_at_b,
    }


def exact_classical_boltzmann(
    instance: TriadicCatalogInstance,
    num_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dup_map = {b: a for a, b in instance.duplicate_pairs}
    tri_set = {tuple(sorted(t)) for t in instance.triangles}
    subsets = list(itertools.combinations(range(instance.num_modes), instance.k))
    logits = np.empty(len(subsets), dtype=np.float64)
    valid = np.ones(len(subsets), dtype=bool)
    unary = instance.unary_weights
    tw = instance.tri_weight
    dups = instance.duplicate_pairs

    for idx, s in enumerate(subsets):
        s_set = set(s)
        if any(a in s_set and b in s_set for a, b in dups):
            valid[idx] = False
            logits[idx] = -1e9
            continue
        canon = tuple(sorted(dup_map.get(x, x) for x in s))
        e = float(unary[s[0]] + unary[s[1]] + unary[s[2]])
        if canon in tri_set:
            e += tw
        logits[idx] = e

    max_l = float(np.max(logits[valid]))
    weights = np.where(valid, np.exp(logits - max_l), 0.0)
    probs = weights / float(np.sum(weights))
    enum_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(subsets), size=int(num_samples), p=probs)
    sample_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "probs": probs,
        "enum_ms": float(enum_ms),
        "sample_ms": float(sample_ms),
        "total_ms": float(enum_ms + sample_ms),
        "num_subsets": len(subsets),
        "sample_indices": chosen,
    }


def benchmark_boltzmann_cpu_scaling(
    configs: Sequence[tuple[int, int]],
    num_samples: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for m, k in configs:
        n_sub = math.comb(m, k)
        if n_sub > 250000:
            rows.append(
                {
                    "m": int(m),
                    "k": int(k),
                    "num_subsets": int(n_sub),
                    "measured_cpu_ms": None,
                    "estimated_cpu_ms": float(n_sub * 0.00012),
                }
            )
            continue
        unary = rng.uniform(-0.3, 0.3, size=m)
        pair_j = rng.uniform(-0.2, 0.2, size=(m, m))
        pair_j = 0.5 * (pair_j + pair_j.T)
        t0 = time.perf_counter()
        sub_arr = np.fromiter(
            itertools.chain.from_iterable(itertools.combinations(range(m), k)),
            dtype=np.int32,
            count=n_sub * k,
        ).reshape(n_sub, k)
        scores = np.sum(unary[sub_arr], axis=1)
        for a in range(k):
            for b in range(a + 1, k):
                scores += pair_j[sub_arr[:, a], sub_arr[:, b]]
        scores -= np.max(scores)
        w = np.exp(scores)
        p = w / np.sum(w)
        _ = rng.choice(n_sub, size=int(num_samples), p=p)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "m": int(m),
                "k": int(k),
                "num_subsets": int(n_sub),
                "measured_cpu_ms": float(dt_ms),
                "estimated_cpu_ms": float(dt_ms),
            }
        )
    return rows


def _k_dpp_kl_and_grad_l(
    l_mat: np.ndarray,
    sub_arr: np.ndarray,
    p_target: np.ndarray,
    ent_target: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    m = l_mat.shape[0]
    sub_l = l_mat[sub_arr[:, :, None], sub_arr[:, None, :]]
    dets = np.linalg.det(sub_l)
    dets_pos = np.maximum(dets, 1e-18)
    z_val = float(np.sum(dets_pos))
    probs = dets_pos / z_val
    mask = p_target > 0.0
    kl = float(-np.sum(p_target[mask] * np.log(np.maximum(probs[mask], 1e-18))) - ent_target)

    inv_t = np.swapaxes(np.linalg.inv(sub_l), 1, 2)
    coeffs = np.where(dets > 1e-18, probs - p_target, 0.0)
    weighted = coeffs[:, None, None] * inv_t
    grad_l = np.zeros((m, m), dtype=np.float64)
    np.add.at(grad_l, (sub_arr[:, :, None], sub_arr[:, None, :]), weighted)
    return kl, grad_l, probs


def train_symmetric_kdpp(
    instance: TriadicCatalogInstance,
    num_restarts: int = 8,
    max_iter: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = instance.num_modes
    sub_arr = np.asarray(instance.subsets, dtype=np.int64)
    p_np = instance.target_probs
    ent_t = float(-np.sum(p_np[p_np > 0] * np.log(p_np[p_np > 0])))
    eye_m = np.eye(m, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def _loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        v_mat = x.reshape(m, m)
        l_mat = v_mat @ v_mat.T + 1e-7 * eye_m
        kl, grad_l, _ = _k_dpp_kl_and_grad_l(l_mat, sub_arr, p_np, ent_t)
        grad_v = (grad_l + grad_l.T) @ v_mat
        return kl, grad_v.ravel()

    best_kl = float("inf")
    best_probs = np.ones(len(instance.subsets), dtype=np.float64) / len(instance.subsets)
    best_l = eye_m.copy()

    for _ in range(num_restarts):
        x0 = rng.normal(scale=0.5, size=m * m)
        res = minimize(
            _loss_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
        )
        v_opt = res.x.reshape(m, m)
        l_opt = v_opt @ v_opt.T + 1e-7 * eye_m
        kl, _, pm = _k_dpp_kl_and_grad_l(l_opt, sub_arr, p_np, ent_t)
        if kl < best_kl:
            best_kl = kl
            best_probs = pm
            best_l = l_opt

    return {
        "probs": best_probs,
        "kernel_l": best_l,
        "train_kl": float(best_kl),
        "train_seconds": float(time.perf_counter() - t0),
    }


def train_gartrell_psd_ndpp(
    instance: TriadicCatalogInstance,
    num_restarts: int = 10,
    max_iter: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = instance.num_modes
    skew_rank = max(2, m // 2)
    n_v = m * m
    n_bc = m * skew_rank
    sub_arr = np.asarray(instance.subsets, dtype=np.int64)
    p_np = instance.target_probs
    ent_t = float(-np.sum(p_np[p_np > 0] * np.log(p_np[p_np > 0])))
    eye_m = np.eye(m, dtype=np.float64)
    rng = np.random.default_rng(seed + 17)

    def _loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        v_mat = x[:n_v].reshape(m, m)
        b_mat = x[n_v : n_v + n_bc].reshape(m, skew_rank)
        c_mat = x[n_v + n_bc :].reshape(m, skew_rank)
        l_mat = v_mat @ v_mat.T + b_mat @ c_mat.T - c_mat @ b_mat.T + 1e-7 * eye_m
        kl, grad_l, _ = _k_dpp_kl_and_grad_l(l_mat, sub_arr, p_np, ent_t)
        grad_v = (grad_l + grad_l.T) @ v_mat
        grad_b = (grad_l - grad_l.T) @ c_mat
        grad_c = (grad_l.T - grad_l) @ b_mat
        return kl, np.concatenate([grad_v.ravel(), grad_b.ravel(), grad_c.ravel()])

    best_kl = float("inf")
    best_probs = np.ones(len(instance.subsets), dtype=np.float64) / len(instance.subsets)
    best_l = eye_m.copy()

    for _ in range(num_restarts):
        x0 = rng.normal(scale=0.5, size=n_v + 2 * n_bc)
        res = minimize(
            _loss_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
        )
        v_opt = res.x[:n_v].reshape(m, m)
        b_opt = res.x[n_v : n_v + n_bc].reshape(m, skew_rank)
        c_opt = res.x[n_v + n_bc :].reshape(m, skew_rank)
        l_opt = v_opt @ v_opt.T + b_opt @ c_opt.T - c_opt @ b_opt.T + 1e-7 * eye_m
        kl, _, pm = _k_dpp_kl_and_grad_l(l_opt, sub_arr, p_np, ent_t)
        if kl < best_kl:
            best_kl = kl
            best_probs = pm
            best_l = l_opt

    return {
        "probs": best_probs,
        "kernel_l": best_l,
        "train_kl": float(best_kl),
        "train_seconds": float(time.perf_counter() - t0),
    }


def _build_dicke_givens_maps(
    r: int,
    k: int,
) -> tuple[
    tuple[tuple[int, ...], ...],
    dict[tuple[int, ...], int],
    dict[int, tuple[np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    states, idx_map = dicke_basis(r, k)
    n_s = len(states)
    pair_maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for p in range(r - 1):
        i10: list[int] = []
        i01: list[int] = []
        for idx, s in enumerate(states):
            if (p in s) and ((p + 1) not in s):
                s2 = tuple(sorted((x if x != p else p + 1) for x in s))
                i10.append(idx)
                i01.append(idx_map[s2])
        pair_maps[p] = (
            np.asarray(i10, dtype=np.int64),
            np.asarray(i01, dtype=np.int64),
        )
    occ = np.zeros((n_s, r), dtype=np.float64)
    for idx, s in enumerate(states):
        for x in s:
            occ[idx, x] = 1.0
    adj_occ = np.zeros((n_s, r - 1), dtype=np.float64)
    for p in range(r - 1):
        adj_occ[:, p] = occ[:, p] * occ[:, p + 1]
    return states, idx_map, pair_maps, occ, adj_occ


def _apply_givens_np_inplace(
    psi: np.ndarray,
    i10: np.ndarray,
    i01: np.ndarray,
    theta: float,
    phi: float,
) -> None:
    c = math.cos(theta)
    s = math.sin(theta)
    ep = complex(math.cos(phi), math.sin(phi))
    em = complex(math.cos(phi), -math.sin(phi))
    a = psi[i10].copy()
    b = psi[i01].copy()
    psi[i10] = c * a - em * s * b
    psi[i01] = ep * s * a + c * b


def _q_staircase_pairs(r: int, k: int) -> tuple[int, ...]:
    pairs: list[int] = []
    for particle in range(k - 1, -1, -1):
        for pos in range(particle, particle + (r - k)):
            pairs.append(pos)
    return tuple(pairs)


def build_1d_snake_flo_schedule(
    active_modes: int,
    k: int,
    n_int_layers: int,
    mid_sublayers: int,
    w_sublayers: int,
) -> tuple[tuple[int, ...], ...]:
    even_p = list(range(0, active_modes - 1, 2))
    odd_p = list(range(1, active_modes - 1, 2))
    layers: list[tuple[int, ...]] = [_q_staircase_pairs(active_modes, k)]
    for b in range(n_int_layers):
        sl = w_sublayers if b == n_int_layers - 1 else mid_sublayers
        seq: list[int] = []
        for si in range(sl):
            seq.extend(even_p if si % 2 == 0 else odd_p)
        layers.append(tuple(seq))
    return tuple(layers)


def expand_active_probs_to_full(
    p_act: np.ndarray,
    num_modes: int,
    active_modes: int,
    k: int,
    duplicate_pairs: Sequence[tuple[int, int]],
) -> np.ndarray:
    act_states, act_map = dicke_basis(active_modes, k)
    full_states, _ = dicke_basis(num_modes, k)
    dup_map = {b: a for a, b in duplicate_pairs}
    dup_active_set = {a for a, _ in duplicate_pairs}
    p_full = np.zeros(len(full_states), dtype=np.float64)
    for idx, s in enumerate(full_states):
        s_set = set(s)
        if any(a in s_set and b in s_set for a, b in duplicate_pairs):
            continue
        canon = tuple(sorted(dup_map.get(x, x) for x in s))
        n_split = sum(1 for x in canon if x in dup_active_set)
        p_full[idx] = float(p_act[act_map[canon]]) / float(2**n_split)
    return p_full


def evaluate_hardware_native_as_ifpp_exact(
    params: HardwareNativeASIFPPParams,
) -> tuple[np.ndarray, np.ndarray]:
    r = params.active_modes
    k = params.k
    states, idx_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(r, k)
    psi = np.zeros(len(states), dtype=np.complex128)
    psi[idx_map[tuple(range(k))]] = 1.0 + 0.0j
    gp = 0
    for b in range(params.n_int_layers + 1):
        for p in params.flo_layers[b]:
            i10, i01 = pair_maps[p]
            _apply_givens_np_inplace(
                psi, i10, i01, float(params.thetas[gp]), float(params.phis[gp])
            )
            gp += 1
        psi *= np.exp(-1j * (occ @ params.z_phases[b]))
        if b < params.n_int_layers:
            psi *= np.exp(-1j * (adj_occ @ params.hubbard_phi[b]))

    p_act = np.real(np.conj(psi) * psi)
    p_full = expand_active_probs_to_full(
        p_act, params.num_modes, r, k, params.duplicate_pairs
    )
    return p_act, p_full


def build_hardware_native_as_ifpp_circuit(
    params: HardwareNativeASIFPPParams,
    snake_qubits: Sequence[cirq.Qid] | None = None,
    native_rzz: bool = False,
    measure: bool = False,
    measurement_key: str = "m",
) -> tuple[cirq.Circuit, list[cirq.Qid]]:
    m = params.num_modes
    r = params.active_modes
    k = params.k
    dups = params.duplicate_pairs

    if snake_qubits is None:
        snake = [cirq.LineQubit(i) for i in range(m)]
    else:
        snake = list(snake_qubits)
        if len(snake) != m:
            raise ValueError(f"Expected {m} snake qubits, got {len(snake)}")

    left_dups = [(a, b) for a, b in dups if a == 0]
    right_dups = [(a, b) for a, b in dups if a == r - 1]
    other_dups = [(a, b) for a, b in dups if a not in (0, r - 1)]
    if other_dups:
        raise ValueError(
            f"Boundary 1D snake expects duplicate partners at 0 or {r-1}, got {other_dups}"
        )

    mode_to_qubit: dict[int, cirq.Qid] = {}
    pos = 0
    for _, b in left_dups:
        mode_to_qubit[b] = snake[pos]
        pos += 1
    for a in range(r):
        mode_to_qubit[a] = snake[pos]
        pos += 1
    for _, b in right_dups:
        mode_to_qubit[b] = snake[pos]
        pos += 1

    ordered_qubits = [mode_to_qubit[i] for i in range(m)]
    act_q = [mode_to_qubit[i] for i in range(r)]

    ops: list[cirq.Operation] = [cirq.X(act_q[i]) for i in range(k)]
    gp = 0
    for b in range(params.n_int_layers + 1):
        for p in params.flo_layers[b]:
            ops.extend(
                fermionic_givens_ops(
                    act_q[p],
                    act_q[p + 1],
                    float(params.thetas[gp]),
                    float(params.phis[gp]),
                )
            )
            gp += 1
        for i in range(r):
            zp = float(params.z_phases[b, i])
            if abs(zp) > 1e-15:
                ops.append(cirq.ZPowGate(exponent=-zp / math.pi).on(act_q[i]))
        if b < params.n_int_layers:
            for p in range(r - 1):
                hp = float(params.hubbard_phi[b, p])
                ops.extend(
                    hubbard_2body_ops(act_q[p], act_q[p + 1], hp, native_rzz=native_rzz)
                )

    for a, b in dups:
        ops.extend(
            fermionic_givens_ops(mode_to_qubit[a], mode_to_qubit[b], math.pi / 4.0, 0.0)
        )

    if measure:
        ops.append(cirq.measure(*ordered_qubits, key=measurement_key))

    return cirq.Circuit(ops), ordered_qubits


def _as_ifpp_kl_and_grad(
    x: np.ndarray,
    r: int,
    n_int: int,
    flo_layers: tuple[tuple[int, ...], ...],
    total_g: int,
    init_idx: int,
    pair_maps: dict[int, tuple[np.ndarray, np.ndarray]],
    occ: np.ndarray,
    adj_occ: np.ndarray,
    p_act_target: np.ndarray,
    ent_act: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    n_z = (n_int + 1) * r
    n_h = n_int * (r - 1)
    thetas = x[:total_g]
    phis = x[total_g : 2 * total_g]
    z_ph = x[2 * total_g : 2 * total_g + n_z].reshape(n_int + 1, r)
    hub = x[2 * total_g + n_z :].reshape(n_int, r - 1)

    n_s = occ.shape[0]
    psi = np.zeros(n_s, dtype=np.complex128)
    psi[init_idx] = 1.0 + 0.0j
    gp = 0
    for b in range(n_int + 1):
        for p in flo_layers[b]:
            i10, i01 = pair_maps[p]
            _apply_givens_np_inplace(psi, i10, i01, float(thetas[gp]), float(phis[gp]))
            gp += 1
        psi *= np.exp(-1j * (occ @ z_ph[b]))
        if b < n_int:
            psi *= np.exp(-1j * (adj_occ @ hub[b]))

    probs = np.real(np.conj(psi) * psi)
    probs_safe = np.maximum(probs, 1e-18)
    mask = p_act_target > 0.0
    kl = float(-np.sum(p_act_target[mask] * np.log(probs_safe[mask])) - ent_act)

    g = np.where(probs > 1e-18, -(p_act_target / probs_safe) * psi, 0.0 + 0.0j)
    grad_thetas = np.zeros(total_g, dtype=np.float64)
    grad_phis = np.zeros(total_g, dtype=np.float64)
    grad_z = np.zeros((n_int + 1, r), dtype=np.float64)
    grad_h = np.zeros((n_int, r - 1), dtype=np.float64)

    gp = total_g
    for b in range(n_int, -1, -1):
        if b < n_int:
            d_alpha = 2.0 * np.imag(np.conj(g) * psi)
            grad_h[b] = adj_occ.T @ d_alpha
            phase_inv = np.exp(1j * (adj_occ @ hub[b]))
            psi *= phase_inv
            g *= phase_inv

        d_alpha_z = 2.0 * np.imag(np.conj(g) * psi)
        grad_z[b] = occ.T @ d_alpha_z
        z_inv = np.exp(1j * (occ @ z_ph[b]))
        psi *= z_inv
        g *= z_inv

        layer = flo_layers[b]
        for p in reversed(layer):
            gp -= 1
            th = float(thetas[gp])
            ph = float(phis[gp])
            c = math.cos(th)
            s = math.sin(th)
            ep = complex(math.cos(ph), math.sin(ph))
            em = complex(math.cos(ph), -math.sin(ph))
            i10, i01 = pair_maps[p]

            a_out = psi[i10].copy()
            b_out = psi[i01].copy()
            a_in = c * a_out + em * s * b_out
            b_in = -ep * s * a_out + c * b_out
            psi[i10] = a_in
            psi[i01] = b_in

            ga = g[i10].copy()
            gb = g[i01].copy()
            da_dth = -s * a_in - em * c * b_in
            db_dth = ep * c * a_in - s * b_in
            da_dph = 1j * em * s * b_in
            db_dph = 1j * ep * s * a_in

            grad_thetas[gp] = 2.0 * float(
                np.real(np.vdot(ga, da_dth) + np.vdot(gb, db_dth))
            )
            grad_phis[gp] = 2.0 * float(
                np.real(np.vdot(ga, da_dph) + np.vdot(gb, db_dph))
            )

            g[i10] = c * ga + em * s * gb
            g[i01] = -ep * s * ga + c * gb

    grad_vec = np.concatenate([grad_thetas, grad_phis, grad_z.ravel(), grad_h.ravel()])
    return kl, grad_vec, probs


def train_as_ifpp(
    instance: TriadicCatalogInstance,
    n_int_layers: int | None = None,
    mid_sublayers: int = 2,
    w_sublayers: int = 3,
    num_restarts: int = 6,
    max_iter: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = instance.num_modes
    r = instance.active_modes
    k = instance.k
    n_int = n_int_layers if n_int_layers is not None else (1 if m <= 8 else 2)

    states, idx_map, pair_maps, occ, adj_occ = _build_dicke_givens_maps(r, k)
    dup_map = {b: a for a, b in instance.duplicate_pairs}
    p_act_target = np.zeros(len(states), dtype=np.float64)
    for idx, s in enumerate(instance.subsets):
        s_set = set(s)
        if any(a in s_set and b in s_set for a, b in instance.duplicate_pairs):
            continue
        canon = tuple(sorted(dup_map.get(x, x) for x in s))
        p_act_target[idx_map[canon]] += float(instance.target_probs[idx])

    ent_act = float(
        -np.sum(p_act_target[p_act_target > 0] * np.log(p_act_target[p_act_target > 0]))
    )
    flo_layers = build_1d_snake_flo_schedule(r, k, n_int, mid_sublayers, w_sublayers)
    total_g = sum(len(layer) for layer in flo_layers)
    init_idx = idx_map[tuple(range(k))]
    n_z = (n_int + 1) * r
    n_h = n_int * (r - 1)
    n_params = 2 * total_g + n_z + n_h
    rng = np.random.default_rng(seed + 31)

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        kl, grad, _ = _as_ifpp_kl_and_grad(
            x,
            r,
            n_int,
            flo_layers,
            total_g,
            init_idx,
            pair_maps,
            occ,
            adj_occ,
            p_act_target,
            ent_act,
        )
        return kl, grad

    best_kl = float("inf")
    best_params: HardwareNativeASIFPPParams | None = None
    best_probs = np.ones(len(instance.subsets), dtype=np.float64) / len(instance.subsets)

    for _ in range(num_restarts):
        x0 = np.concatenate(
            [
                rng.normal(scale=0.6, size=total_g),
                rng.normal(scale=0.6, size=total_g),
                rng.normal(scale=0.4, size=n_z),
                rng.normal(scale=1.1, size=n_h),
            ]
        )
        res = minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
        )
        kl, _, pa = _as_ifpp_kl_and_grad(
            res.x,
            r,
            n_int,
            flo_layers,
            total_g,
            init_idx,
            pair_maps,
            occ,
            adj_occ,
            p_act_target,
            ent_act,
        )
        if kl < best_kl:
            best_kl = kl
            best_params = HardwareNativeASIFPPParams(
                num_modes=m,
                active_modes=r,
                k=k,
                duplicate_pairs=instance.duplicate_pairs,
                n_int_layers=n_int,
                mid_sublayers=mid_sublayers,
                w_sublayers=w_sublayers,
                flo_layers=flo_layers,
                thetas=res.x[:total_g].copy(),
                phis=res.x[total_g : 2 * total_g].copy(),
                z_phases=res.x[2 * total_g : 2 * total_g + n_z].reshape(n_int + 1, r).copy(),
                hubbard_phi=res.x[2 * total_g + n_z :].reshape(n_int, r - 1).copy(),
            )
            best_probs = expand_active_probs_to_full(
                pa, m, r, k, instance.duplicate_pairs
            )

    assert best_params is not None
    return {
        "params": best_params,
        "probs": best_probs,
        "train_kl": float(best_kl),
        "train_seconds": float(time.perf_counter() - t0),
    }


def compute_resource_scaling_frontier(
    configs: Sequence[tuple[int, int, int]] = (
        (8, 3, 1),
        (12, 3, 2),
        (16, 4, 2),
        (20, 4, 2),
        (24, 5, 2),
        (28, 6, 2),
        (32, 6, 2),
        (32, 8, 2),
    ),
    seed: int = 42,
) -> list[dict[str, Any]]:
    willow_dev = cirq_google.engine.create_device_from_processor_id("willow_pink")
    willow_props = cirq_google.engine.load_device_noise_properties("willow_pink")
    cz_errs = [
        float(err)
        for op_id, err in willow_props.gate_pauli_errors.items()
        if op_id.gate_type.__name__ in ("CZPowGate", "CZ")
    ]
    willow_med_cz = float(statistics.median(cz_errs)) if cz_errs else 0.00344
    kingston_g = build_ibm_kingston_heavy_hex_graph()
    heron_med_2q = 0.00203
    heron_best_2q = 0.00130
    iqm_best_2q = 0.00100

    boltz_rows = {
        (row["m"], row["k"]): row
        for row in benchmark_boltzmann_cpu_scaling(
            [(m, k) for m, k, _ in configs], num_samples=1000, seed=seed
        )
    }

    rng = np.random.default_rng(seed)
    out_rows: list[dict[str, Any]] = []
    for m, k, n_int in configs:
        dup_pairs: tuple[tuple[int, int], ...] = (
            ((0, m - 2), (m - 3, m - 1)) if m >= 12 else ((0, m - 1),)
        )
        r = m - len(dup_pairs)
        flo_layers = build_1d_snake_flo_schedule(r, k, n_int, mid_sublayers=2, w_sublayers=2)
        total_g = sum(len(layer) for layer in flo_layers)
        params = HardwareNativeASIFPPParams(
            num_modes=m,
            active_modes=r,
            k=k,
            duplicate_pairs=dup_pairs,
            n_int_layers=n_int,
            mid_sublayers=2,
            w_sublayers=2,
            flo_layers=flo_layers,
            thetas=rng.uniform(-0.8, 0.8, size=total_g),
            phis=rng.uniform(-0.8, 0.8, size=total_g),
            z_phases=rng.uniform(-0.5, 0.5, size=(n_int + 1, r)),
            hubbard_phi=rng.uniform(-1.5, 1.5, size=(n_int, r - 1)),
        )

        w_snake = find_1d_snake_path(willow_dev.metadata.nx_graph, m)
        w_circ, _ = build_hardware_native_as_ifpp_circuit(
            params, snake_qubits=w_snake, native_rzz=False, measure=True
        )
        w_comp = cirq.optimize_for_target_gateset(
            w_circ, gateset=cirq_google.GoogleCZTargetGateset()
        )
        willow_dev.validate_circuit(w_comp)
        w_cnt = _count_circuit_gates(w_comp)

        k_snake = find_1d_snake_path(kingston_g, m)
        k_circ, _ = build_hardware_native_as_ifpp_circuit(
            params, snake_qubits=k_snake, native_rzz=True, measure=True
        )
        k_comp = compile_for_ibm_kingston_native(k_circ, kingston_graph=kingston_g)
        k_cnt = _count_circuit_gates(k_comp)

        magic_t = int(n_int * (r - 1))
        heo_ops_log10 = math.log10(float(m**3)) + float(magic_t) * math.log10(2.0)
        comb_mk = math.comb(m, k)
        b_info = boltz_rows[(m, k)]
        w_fid_2q = (1.0 - willow_med_cz) ** int(w_cnt["total_2q"])
        k_fid_2q = (1.0 - heron_med_2q) ** int(k_cnt["total_2q"])
        k_best_fid_2q = (1.0 - heron_best_2q) ** int(k_cnt["total_2q"])
        iqm_fid_2q = (1.0 - iqm_best_2q) ** int(k_cnt["total_2q"])

        out_rows.append(
            {
                "m": int(m),
                "active_r": int(r),
                "k": int(k),
                "n_int_layers": int(n_int),
                "magic_rank_t": magic_t,
                "comb_m_choose_k": int(comb_mk),
                "boltzmann_cpu_ms": b_info["measured_cpu_ms"],
                "boltzmann_est_ms": float(b_info["estimated_cpu_ms"]),
                "heo2026_magic_ops_log10": float(heo_ops_log10),
                "willow_cz_gates": int(w_cnt["total_2q"]),
                "willow_depth": int(w_cnt["depth"]),
                "willow_routed_swaps": 0,
                "willow_validate_passed": True,
                "willow_est_2q_fidelity": float(w_fid_2q),
                "kingston_cz_gates": int(k_cnt["cz"]),
                "kingston_rzz_gates": int(k_cnt["rzz"]),
                "kingston_total_2q_gates": int(k_cnt["total_2q"]),
                "kingston_depth": int(k_cnt["depth"]),
                "kingston_routed_swaps": 0,
                "kingston_est_2q_fidelity": float(k_fid_2q),
                "kingston_best_edge_2q_fidelity": float(k_best_fid_2q),
                "iqm_best_edge_2q_fidelity": float(iqm_fid_2q),
                "classical_tractable_heo_t_lt_30": bool(magic_t < 30),
                "quantum_crossover_regime": bool(m >= 32 and magic_t >= 30),
            }
        )
    return out_rows
