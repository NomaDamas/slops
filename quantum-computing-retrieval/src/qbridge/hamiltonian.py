from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class MHMFInstance:
    instance_id: str
    num_candidates: int
    budget_k: int
    relevance: np.ndarray
    bridge_synergy: np.ndarray
    redundancy: np.ndarray
    facet_sets: tuple[tuple[int, ...], ...] = ()
    facet_weights: tuple[float, ...] = ()
    triples: tuple[tuple[int, int, int, float], ...] = ()
    lambda_syn: float = 1.0
    lambda_red: float = 1.0
    lambda_cov: float = 0.0
    lambda_3: float = 1.0
    gold_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class FoldedHamiltonian:
    num_qubits: int
    budget_k: int
    r_eff: np.ndarray
    j_eff_edges: tuple[tuple[int, int, float], ...]
    triples_zzz: tuple[tuple[int, int, int, float], ...]
    g1_unfolded: np.ndarray
    g2_unfolded: np.ndarray
    g3_unfolded: np.ndarray
    energy_scale: float
    constant_offset: float


def _symmetric_zero_diag(matrix: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (size, size):
        raise ValueError(f"Expected matrix shape ({size}, {size}), got {arr.shape}")
    upper = np.triu(arr, k=1)
    lower = np.tril(arr, k=-1)
    if np.allclose(lower, 0.0) and not np.allclose(upper, 0.0):
        sym = upper + upper.T
    elif np.allclose(upper, 0.0) and not np.allclose(lower, 0.0):
        sym = lower + lower.T
    else:
        sym = 0.5 * (arr + arr.T)
    np.fill_diagonal(sym, 0.0)
    return sym


def _canonical_terms(
    instance: MHMFInstance,
    cap_facets_to_3: bool,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int, int], float]]:
    m = instance.num_candidates
    r_tilde = np.asarray(instance.relevance, dtype=np.float64).copy()
    if r_tilde.shape != (m,):
        raise ValueError(f"Expected relevance shape ({m},), got {r_tilde.shape}")
    b_sym = _symmetric_zero_diag(instance.bridge_synergy, m)
    red_sym = _symmetric_zero_diag(instance.redundancy, m)
    j_sym = instance.lambda_syn * b_sym - instance.lambda_red * red_sym
    np.fill_diagonal(j_sym, 0.0)

    t_dict: dict[tuple[int, int, int], float] = {}
    if instance.lambda_3 != 0.0:
        for i, j, l, weight in instance.triples:
            val = float(instance.lambda_3 * weight)
            if abs(val) <= 1e-15:
                continue
            a, b, c = sorted((int(i), int(j), int(l)))
            if a == b or b == c or a < 0 or c >= m:
                raise ValueError(f"Invalid triple indices ({i}, {j}, {l}) for M={m}")
            t_dict[(a, b, c)] = t_dict.get((a, b, c), 0.0) + val

    if instance.lambda_cov != 0.0 and len(instance.facet_sets) > 0:
        if len(instance.facet_sets) != len(instance.facet_weights):
            raise ValueError("facet_sets and facet_weights must have equal length")
        for facet_set, f_weight in zip(instance.facet_sets, instance.facet_weights):
            coeff = float(instance.lambda_cov * f_weight)
            if abs(coeff) <= 1e-15 or len(facet_set) == 0:
                continue
            unique_nodes = sorted(set(int(idx) for idx in facet_set))
            if cap_facets_to_3 and len(unique_nodes) > 3:
                ranked = sorted(unique_nodes, key=lambda idx: (-float(r_tilde[idx]), idx))
                unique_nodes = sorted(ranked[:3])
            if len(unique_nodes) == 1:
                i0 = unique_nodes[0]
                r_tilde[i0] += coeff
            elif len(unique_nodes) == 2:
                i0, i1 = unique_nodes
                r_tilde[i0] += coeff
                r_tilde[i1] += coeff
                j_sym[i0, i1] -= coeff
                j_sym[i1, i0] -= coeff
            elif len(unique_nodes) == 3:
                i0, i1, i2 = unique_nodes
                r_tilde[i0] += coeff
                r_tilde[i1] += coeff
                r_tilde[i2] += coeff
                j_sym[i0, i1] -= coeff
                j_sym[i1, i0] -= coeff
                j_sym[i0, i2] -= coeff
                j_sym[i2, i0] -= coeff
                j_sym[i1, i2] -= coeff
                j_sym[i2, i1] -= coeff
                t_dict[(i0, i1, i2)] = t_dict.get((i0, i1, i2), 0.0) + coeff

    cleaned_t = {k: v for k, v in t_dict.items() if abs(v) > 1e-15}
    return r_tilde, j_sym, cleaned_t


def evaluate_objective(
    instance: MHMFInstance,
    bitstring: Sequence[int] | np.ndarray,
) -> float:
    x = np.asarray(bitstring, dtype=np.float64)
    m = instance.num_candidates
    if x.shape != (m,):
        raise ValueError(f"Expected bitstring length {m}, got shape {x.shape}")
    r = np.asarray(instance.relevance, dtype=np.float64)
    b_sym = _symmetric_zero_diag(instance.bridge_synergy, m)
    red_sym = _symmetric_zero_diag(instance.redundancy, m)
    j_upper = np.triu(instance.lambda_syn * b_sym - instance.lambda_red * red_sym, k=1)

    total = float(np.dot(r, x) + np.dot(x, j_upper @ x))

    if instance.lambda_cov != 0.0 and len(instance.facet_sets) > 0:
        for facet_set, f_weight in zip(instance.facet_sets, instance.facet_weights):
            if len(facet_set) == 0 or f_weight == 0.0:
                continue
            prod_miss = 1.0
            for idx in facet_set:
                prod_miss *= 1.0 - float(x[idx])
            total += float(instance.lambda_cov * f_weight) * (1.0 - prod_miss)

    if instance.lambda_3 != 0.0 and len(instance.triples) > 0:
        for i, j, l, weight in instance.triples:
            total += float(instance.lambda_3 * weight) * float(x[i] * x[j] * x[l])

    return float(total)


def evaluate_batch_objectives(
    instance: MHMFInstance,
    bitstrings: np.ndarray,
) -> np.ndarray:
    x = np.asarray(bitstrings, dtype=np.float64)
    m = instance.num_candidates
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.shape[1] != m:
        raise ValueError(f"Expected bitstrings shape (N, {m}), got {x.shape}")
    r = np.asarray(instance.relevance, dtype=np.float64)
    b_sym = _symmetric_zero_diag(instance.bridge_synergy, m)
    red_sym = _symmetric_zero_diag(instance.redundancy, m)
    j_upper = np.triu(instance.lambda_syn * b_sym - instance.lambda_red * red_sym, k=1)

    scores = x @ r + np.sum((x @ j_upper) * x, axis=1)

    if instance.lambda_cov != 0.0 and len(instance.facet_sets) > 0:
        for facet_set, f_weight in zip(instance.facet_sets, instance.facet_weights):
            if len(facet_set) == 0 or f_weight == 0.0:
                continue
            idx_list = list(facet_set)
            covered = 1.0 - np.prod(1.0 - x[:, idx_list], axis=1)
            scores = scores + float(instance.lambda_cov * f_weight) * covered

    if instance.lambda_3 != 0.0 and len(instance.triples) > 0:
        ti = np.array([t[0] for t in instance.triples], dtype=np.intp)
        tj = np.array([t[1] for t in instance.triples], dtype=np.intp)
        tl = np.array([t[2] for t in instance.triples], dtype=np.intp)
        tw = np.array([instance.lambda_3 * t[3] for t in instance.triples], dtype=np.float64)
        scores = scores + (x[:, ti] * x[:, tj] * x[:, tl]) @ tw

    return scores.astype(np.float64)


def build_folded_hamiltonian(
    instance: MHMFInstance,
    max_degree: int = 6,
    normalize: bool = True,
) -> FoldedHamiltonian:
    m = instance.num_candidates
    k = instance.budget_k
    r_tilde, j_sym, t_dict = _canonical_terms(instance, cap_facets_to_3=True)

    mandatory_edges: set[tuple[int, int]] = set()
    for i, j, l in t_dict:
        mandatory_edges.add((i, j))
        mandatory_edges.add((i, l))
        mandatory_edges.add((j, l))

    kept_edges: set[tuple[int, int]] = set(mandatory_edges)
    if max_degree >= m - 1:
        for i in range(m):
            for j in range(i + 1, m):
                if abs(j_sym[i, j]) > 1e-15:
                    kept_edges.add((i, j))
    else:
        degrees = [0] * m
        for i, j in mandatory_edges:
            degrees[i] += 1
            degrees[j] += 1
        candidates: list[tuple[float, int, int]] = []
        for i in range(m):
            for j in range(i + 1, m):
                if (i, j) in kept_edges:
                    continue
                mag = abs(float(j_sym[i, j]))
                if mag > 1e-15:
                    candidates.append((-mag, i, j))
        candidates.sort()
        for _, i, j in candidates:
            if degrees[i] < max_degree and degrees[j] < max_degree:
                kept_edges.add((i, j))
                degrees[i] += 1
                degrees[j] += 1

    j_pruned = np.zeros((m, m), dtype=np.float64)
    for i, j in kept_edges:
        val = float(j_sym[i, j])
        j_pruned[i, j] = val
        j_pruned[j, i] = val

    g1_unfolded = r_tilde.copy()
    g2_unfolded = (float(k) / float(m)) * np.sum(j_pruned, axis=1)
    g3_unfolded = np.zeros(m, dtype=np.float64)
    for (i, j, l), t_val in t_dict.items():
        g3_unfolded[i] += t_val
        g3_unfolded[j] += t_val
        g3_unfolded[l] += t_val

    r_eff = r_tilde.copy()
    j_eff_map: dict[tuple[int, int], float] = {}
    for i, j in kept_edges:
        j_eff_map[(i, j)] = float(j_pruned[i, j])

    total_t = 0.0
    for (i, j, l), t_val in t_dict.items():
        total_t += t_val
        r_eff[i] -= 0.25 * t_val
        r_eff[j] -= 0.25 * t_val
        r_eff[l] -= 0.25 * t_val
        j_eff_map[(i, j)] = j_eff_map.get((i, j), 0.0) + 0.5 * t_val
        j_eff_map[(i, l)] = j_eff_map.get((i, l), 0.0) + 0.5 * t_val
        j_eff_map[(j, l)] = j_eff_map.get((j, l), 0.0) + 0.5 * t_val

    constant_offset = -0.125 * total_t

    raw_j_edges = [
        (i, j, val)
        for (i, j), val in sorted(j_eff_map.items())
        if abs(val) > 1e-15
    ]
    raw_triples = [
        (i, j, l, val)
        for (i, j, l), val in sorted(t_dict.items())
        if abs(val) > 1e-15
    ]

    if normalize:
        max_r_eff = float(np.max(np.abs(r_eff))) if m > 0 else 0.0
        max_r_tilde = float(np.max(np.abs(r_tilde))) if m > 0 else 0.0
        max_j_eff = max((abs(v) for _, _, v in raw_j_edges), default=0.0)
        max_t = max((abs(v) for _, _, _, v in raw_triples), default=0.0)
        energy_scale = max(max_r_eff, max_r_tilde, max_j_eff, max_t)
        if energy_scale <= 1e-12:
            energy_scale = 1.0
    else:
        energy_scale = 1.0

    inv_scale = 1.0 / energy_scale
    r_eff_scaled = r_eff * inv_scale
    j_eff_edges = tuple((i, j, float(v * inv_scale)) for i, j, v in raw_j_edges)
    triples_zzz = tuple((i, j, l, float(v * inv_scale)) for i, j, l, v in raw_triples)
    g1_scaled = g1_unfolded * inv_scale
    g2_scaled = g2_unfolded * inv_scale
    g3_scaled = g3_unfolded * inv_scale
    offset_scaled = float(constant_offset * inv_scale)

    return FoldedHamiltonian(
        num_qubits=m,
        budget_k=k,
        r_eff=r_eff_scaled,
        j_eff_edges=j_eff_edges,
        triples_zzz=triples_zzz,
        g1_unfolded=g1_scaled,
        g2_unfolded=g2_scaled,
        g3_unfolded=g3_scaled,
        energy_scale=float(energy_scale),
        constant_offset=offset_scaled,
    )


def to_penalty_qubo(
    instance: MHMFInstance,
    penalty_multiplier: float = 1.25,
) -> tuple[np.ndarray, float]:
    m = instance.num_candidates
    k = instance.budget_k
    r_quad, j_sym, _ = _canonical_terms(instance, cap_facets_to_3=True)

    node_bounds = np.abs(r_quad) + np.sum(np.abs(j_sym), axis=1)
    p_crit = float(np.max(node_bounds)) if m > 0 else 1.0
    if p_crit <= 1e-12:
        p_crit = 1.0
    penalty = float(penalty_multiplier * p_crit)

    q_mat = np.full((m, m), penalty, dtype=np.float64)
    q_mat -= 0.5 * j_sym
    diag_vals = -r_quad + penalty * (1.0 - 2.0 * float(k))
    np.fill_diagonal(q_mat, diag_vals)
    q_mat = 0.5 * (q_mat + q_mat.T)
    return q_mat, penalty


def to_quadratized_qubo(
    instance: MHMFInstance,
    penalty_multiplier: float = 1.25,
) -> tuple[np.ndarray, float]:
    m = instance.num_candidates
    k = instance.budget_k
    r_quad, j_sym, t_dict = _canonical_terms(instance, cap_facets_to_3=True)

    pos_triple_bounds = np.zeros(m, dtype=np.float64)
    neg_triple_bounds = np.zeros(m, dtype=np.float64)
    for (i, j, l), t_val in t_dict.items():
        if t_val > 0.0:
            pos_triple_bounds[i] += t_val
            pos_triple_bounds[j] += t_val
            pos_triple_bounds[l] += t_val
        else:
            neg = -t_val
            neg_triple_bounds[i] += neg
            neg_triple_bounds[j] += neg
            neg_triple_bounds[l] += neg

    add_bounds = np.zeros(m, dtype=np.float64)
    drop_bounds = np.zeros(m, dtype=np.float64)
    for i in range(m):
        pos_j = np.sort(np.maximum(j_sym[i], 0.0))[::-1]
        neg_j = np.sort(np.maximum(-j_sym[i], 0.0))[::-1]
        add_bounds[i] = max(float(r_quad[i]), 0.0) + float(np.sum(pos_j[:k])) + float(pos_triple_bounds[i])
        drop_bounds[i] = max(-float(r_quad[i]), 0.0) + float(np.sum(neg_j[: max(k - 1, 0)])) + float(neg_triple_bounds[i])

    p_crit = float(max(np.max(add_bounds, initial=0.0), np.max(drop_bounds, initial=0.0)))
    if p_crit <= 1e-12:
        p_crit = 1.0
    penalty = float(penalty_multiplier * p_crit)

    num_aux = len(t_dict)
    total_vars = m + num_aux
    q_mat = np.zeros((total_vars, total_vars), dtype=np.float64)

    q_primary = np.full((m, m), penalty, dtype=np.float64) - 0.5 * j_sym
    np.fill_diagonal(q_primary, -r_quad + penalty * (1.0 - 2.0 * float(k)))
    q_mat[:m, :m] = q_primary

    for aux_offset, ((i, j, l), t_val) in enumerate(sorted(t_dict.items())):
        z = m + aux_offset
        if t_val > 0.0:
            q_mat[z, z] += 2.0 * t_val
            half_t = 0.5 * t_val
            q_mat[i, z] -= half_t
            q_mat[z, i] -= half_t
            q_mat[j, z] -= half_t
            q_mat[z, j] -= half_t
            q_mat[l, z] -= half_t
            q_mat[z, l] -= half_t
        else:
            w = -t_val
            m_ros = 2.0 * w + 1.0
            q_mat[z, z] += 3.0 * m_ros
            q_mat[i, j] += 0.5 * m_ros
            q_mat[j, i] += 0.5 * m_ros
            q_mat[i, z] -= m_ros
            q_mat[z, i] -= m_ros
            q_mat[j, z] -= m_ros
            q_mat[z, j] -= m_ros
            q_mat[l, z] += 0.5 * w
            q_mat[z, l] += 0.5 * w

    q_mat = 0.5 * (q_mat + q_mat.T)
    return q_mat, penalty


def make_bridge_trap_2hop(
    num_candidates: int,
    budget_k: int,
    seed: int,
    barrier_strength: float = 1.0,
) -> MHMFInstance:
    if budget_k < 2:
        raise ValueError("budget_k must be >= 2 for 2-hop bridge trap")
    if num_candidates < budget_k + 2:
        raise ValueError("num_candidates must be >= budget_k + 2")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_candidates)
    gold_chain = [int(idx) for idx in perm[:budget_k]]
    gold_indices = tuple(sorted(gold_chain))

    relevance = rng.uniform(0.70, 0.74, size=num_candidates)
    relevance[gold_chain[0]] = float(rng.uniform(0.62, 0.65))
    for hidden_idx in gold_chain[1:]:
        relevance[hidden_idx] = float(rng.uniform(0.13, 0.17))

    redundancy = rng.uniform(0.045, 0.055, size=(num_candidates, num_candidates))
    redundancy = 0.5 * (redundancy + redundancy.T)
    np.fill_diagonal(redundancy, 0.0)

    bridge_synergy = np.zeros((num_candidates, num_candidates), dtype=np.float64)
    for hop in range(budget_k - 1):
        u = gold_chain[hop]
        v = gold_chain[hop + 1]
        syn = float(rng.uniform(1.18, 1.24)) * float(barrier_strength)
        bridge_synergy[u, v] = syn
        bridge_synergy[v, u] = syn

    return MHMFInstance(
        instance_id=f"trap1_2hop_M{num_candidates}_k{budget_k}_s{seed}",
        num_candidates=num_candidates,
        budget_k=budget_k,
        relevance=relevance,
        bridge_synergy=bridge_synergy,
        redundancy=redundancy,
        facet_sets=(),
        facet_weights=(),
        triples=(),
        lambda_syn=1.0,
        lambda_red=1.0,
        lambda_cov=0.0,
        lambda_3=1.0,
        gold_indices=gold_indices,
    )


def make_synergy_cliff_3hop(
    num_candidates: int,
    budget_k: int,
    seed: int,
    cliff_strength: float = 1.0,
) -> MHMFInstance:
    if budget_k < 3:
        raise ValueError("budget_k must be >= 3 for 3-hop synergy cliff trap")
    if num_candidates < budget_k + 3:
        raise ValueError("num_candidates must be >= budget_k + 3")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_candidates)
    gold_chain = [int(idx) for idx in perm[:budget_k]]
    gold_indices = tuple(sorted(gold_chain))

    relevance = rng.uniform(0.74, 0.77, size=num_candidates)
    relevance[gold_chain[0]] = float(rng.uniform(0.58, 0.61))
    relevance[gold_chain[1]] = float(rng.uniform(0.11, 0.14))
    for hidden_idx in gold_chain[2:]:
        relevance[hidden_idx] = float(rng.uniform(0.07, 0.10))

    redundancy = rng.uniform(0.045, 0.055, size=(num_candidates, num_candidates))
    redundancy = 0.5 * (redundancy + redundancy.T)
    np.fill_diagonal(redundancy, 0.0)

    bridge_synergy = np.zeros((num_candidates, num_candidates), dtype=np.float64)
    for hop in range(budget_k - 1):
        u = gold_chain[hop]
        v = gold_chain[hop + 1]
        syn = float(rng.uniform(0.34, 0.36))
        bridge_synergy[u, v] = syn
        bridge_synergy[v, u] = syn

    triples_list: list[tuple[int, int, int, float]] = []
    for start in range(budget_k - 2):
        a, b, c = sorted((gold_chain[start], gold_chain[start + 1], gold_chain[start + 2]))
        t_weight = float(rng.uniform(1.78, 1.84)) * float(cliff_strength)
        triples_list.append((a, b, c, t_weight))

    return MHMFInstance(
        instance_id=f"trap2_3hop_M{num_candidates}_k{budget_k}_s{seed}",
        num_candidates=num_candidates,
        budget_k=budget_k,
        relevance=relevance,
        bridge_synergy=bridge_synergy,
        redundancy=redundancy,
        facet_sets=(),
        facet_weights=(),
        triples=tuple(sorted(triples_list)),
        lambda_syn=1.0,
        lambda_red=1.0,
        lambda_cov=0.0,
        lambda_3=1.0,
        gold_indices=gold_indices,
    )


def make_random_frustrated_instance(
    num_candidates: int,
    budget_k: int,
    degree: int,
    frustration_ratio: float,
    num_triples: int,
    seed: int,
) -> MHMFInstance:
    if budget_k < 1 or budget_k >= num_candidates:
        raise ValueError("budget_k must satisfy 1 <= budget_k < num_candidates")
    if degree < 1 or degree >= num_candidates:
        raise ValueError("degree must satisfy 1 <= degree < num_candidates")

    rng = np.random.default_rng(seed)
    relevance = rng.uniform(0.1, 0.9, size=num_candidates)

    target_edges = (num_candidates * degree) // 2
    all_pairs = [(i, j) for i in range(num_candidates) for j in range(i + 1, num_candidates)]
    order = rng.permutation(len(all_pairs))
    degrees = [0] * num_candidates
    selected_edges: list[tuple[int, int]] = []
    for idx in order:
        i, j = all_pairs[int(idx)]
        if degrees[i] < degree and degrees[j] < degree:
            selected_edges.append((i, j))
            degrees[i] += 1
            degrees[j] += 1
            if len(selected_edges) >= target_edges:
                break

    bridge_synergy = np.zeros((num_candidates, num_candidates), dtype=np.float64)
    redundancy = np.zeros((num_candidates, num_candidates), dtype=np.float64)
    adj: list[set[int]] = [set() for _ in range(num_candidates)]
    for i, j in selected_edges:
        adj[i].add(j)
        adj[j].add(i)
        weight = float(rng.uniform(0.3, 1.0))
        if float(rng.random()) < frustration_ratio:
            redundancy[i, j] = weight
            redundancy[j, i] = weight
        else:
            bridge_synergy[i, j] = weight
            bridge_synergy[j, i] = weight

    candidate_triples: list[tuple[int, int, int]] = []
    seen_triples: set[tuple[int, int, int]] = set()
    for mid in range(num_candidates):
        nbrs = sorted(adj[mid])
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                tri = tuple(sorted((mid, nbrs[a_idx], nbrs[b_idx])))
                if tri not in seen_triples:
                    seen_triples.add(tri)
                    candidate_triples.append(tri)

    triples_list: list[tuple[int, int, int, float]] = []
    if num_triples > 0:
        chosen_keys: set[tuple[int, int, int]] = set()
        if len(candidate_triples) > 0:
            perm_t = rng.permutation(len(candidate_triples))
            for idx in perm_t[: min(num_triples, len(candidate_triples))]:
                tri = candidate_triples[int(idx)]
                chosen_keys.add(tri)
        while len(chosen_keys) < num_triples:
            nodes = rng.choice(num_candidates, size=3, replace=False)
            tri = tuple(sorted(int(v) for v in nodes))
            chosen_keys.add(tri)
        for a, b, c in sorted(chosen_keys):
            triples_list.append((a, b, c, float(rng.uniform(0.5, 1.5))))

    return MHMFInstance(
        instance_id=(
            f"rand_frust_M{num_candidates}_k{budget_k}_d{degree}"
            f"_f{frustration_ratio:.2f}_t{num_triples}_s{seed}"
        ),
        num_candidates=num_candidates,
        budget_k=budget_k,
        relevance=relevance,
        bridge_synergy=bridge_synergy,
        redundancy=redundancy,
        facet_sets=(),
        facet_weights=(),
        triples=tuple(triples_list),
        lambda_syn=1.0,
        lambda_red=1.0,
        lambda_cov=0.0,
        lambda_3=1.0,
        gold_indices=(),
    )
