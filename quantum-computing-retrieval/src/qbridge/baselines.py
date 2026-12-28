from dataclasses import dataclass
import itertools
import math
import time
from typing import Sequence

import dimod
import dwave.samplers as dwave_samplers
import numpy as np
from ortools.sat.python import cp_model

from qbridge.hamiltonian import (
    MHMFInstance,
    _symmetric_zero_diag,
    evaluate_batch_objectives,
    evaluate_objective,
    to_quadratized_qubo,
)


@dataclass(frozen=True)
class SolverResult:
    solver_name: str
    selected_bitstring: tuple[int, ...]
    objective_value: float
    approx_ratio: float
    is_optimal: bool
    wall_time_ms: float
    evaluations_or_reads: int


def _compute_approx_ratio(value: float, optimal_value: float | None) -> tuple[float, bool]:
    if optimal_value is None:
        return float("nan"), False
    tol = 1e-6
    is_opt = bool(value >= optimal_value - tol)
    if optimal_value > 1e-12:
        ratio = float(value / optimal_value)
    elif optimal_value < -1e-12:
        ratio = float(1.0 - (optimal_value - value) / abs(optimal_value))
    else:
        ratio = 1.0 if abs(value) <= 1e-12 else 0.0
    return ratio, is_opt


def annotate_solver_result(
    result: SolverResult,
    optimal_value: float,
    tol: float = 1e-6,
) -> SolverResult:
    ratio, _ = _compute_approx_ratio(result.objective_value, optimal_value)
    is_opt = bool(result.objective_value >= optimal_value - tol)
    return SolverResult(
        solver_name=result.solver_name,
        selected_bitstring=result.selected_bitstring,
        objective_value=result.objective_value,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=result.wall_time_ms,
        evaluations_or_reads=result.evaluations_or_reads,
    )


def _indices_to_bitstring(num_candidates: int, selected: Sequence[int]) -> tuple[int, ...]:
    bits = [0] * num_candidates
    for idx in selected:
        bits[int(idx)] = 1
    return tuple(bits)


def _repair_to_budget(instance: MHMFInstance, bits: np.ndarray) -> tuple[int, ...]:
    m = instance.num_candidates
    k = instance.budget_k
    x = (np.asarray(bits, dtype=np.int64) > 0).astype(np.int64)
    cur = int(np.sum(x))
    r = np.asarray(instance.relevance, dtype=np.float64)
    if cur < k:
        unselected = [i for i in range(m) if x[i] == 0]
        unselected.sort(key=lambda i: (-float(r[i]), i))
        for idx in unselected[: k - cur]:
            x[idx] = 1
    elif cur > k:
        selected = [i for i in range(m) if x[i] == 1]
        selected.sort(key=lambda i: (float(r[i]), -i))
        for idx in selected[: cur - k]:
            x[idx] = 0
    return tuple(int(v) for v in x)


def solve_topk(
    instance: MHMFInstance,
    optimal_value: float | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    ranked = sorted(range(m), key=lambda i: (-float(instance.relevance[i]), i))
    bits = _indices_to_bitstring(m, ranked[:k])
    obj = evaluate_objective(instance, bits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(obj, optimal_value)
    return SolverResult(
        solver_name="topk",
        selected_bitstring=bits,
        objective_value=obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=1,
    )


def solve_greedy_mmr(
    instance: MHMFInstance,
    optimal_value: float | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    selected: list[int] = []
    remaining = list(range(m))
    evals = 0

    for _ in range(k):
        batch = np.zeros((len(remaining), m), dtype=np.uint8)
        for s_idx in selected:
            batch[:, s_idx] = 1
        for row_idx, cand in enumerate(remaining):
            batch[row_idx, cand] = 1
        scores = evaluate_batch_objectives(instance, batch)
        evals += len(remaining)
        best_pos = int(np.argmax(scores))
        chosen = remaining.pop(best_pos)
        selected.append(chosen)

    bits = _indices_to_bitstring(m, selected)
    obj = evaluate_objective(instance, bits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(obj, optimal_value)
    return SolverResult(
        solver_name="greedy_mmr",
        selected_bitstring=bits,
        objective_value=obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=evals,
    )


def _hill_climb_1swap(
    instance: MHMFInstance,
    start_bits: Sequence[int],
) -> tuple[tuple[int, ...], float, int]:
    m = instance.num_candidates
    k = instance.budget_k
    cur_x = np.asarray(start_bits, dtype=np.uint8).copy()
    cur_val = evaluate_objective(instance, cur_x)
    evals = 1

    while True:
        sel = np.where(cur_x == 1)[0]
        unsel = np.where(cur_x == 0)[0]
        num_neighbors = len(sel) * len(unsel)
        if num_neighbors == 0:
            break
        neighbors = np.tile(cur_x, (num_neighbors, 1))
        row = 0
        for u in sel:
            for v in unsel:
                neighbors[row, u] = 0
                neighbors[row, v] = 1
                row += 1
        scores = evaluate_batch_objectives(instance, neighbors)
        evals += num_neighbors
        best_idx = int(np.argmax(scores))
        best_val = float(scores[best_idx])
        if best_val > cur_val + 1e-12:
            cur_x = neighbors[best_idx].copy()
            cur_val = best_val
        else:
            break

    return tuple(int(v) for v in cur_x), float(cur_val), evals


def solve_1swap_local_search(
    instance: MHMFInstance,
    num_restarts: int = 10,
    seed: int = 0,
    optimal_value: float | None = None,
    initial_bitstring: Sequence[int] | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    rng = np.random.default_rng(seed)

    starts: list[tuple[int, ...]] = []
    if initial_bitstring is not None:
        starts.append(tuple(int(v) for v in initial_bitstring))
    else:
        if num_restarts >= 1:
            starts.append(solve_topk(instance).selected_bitstring)
        if num_restarts >= 2:
            starts.append(solve_greedy_mmr(instance).selected_bitstring)
        while len(starts) < num_restarts:
            chosen = rng.choice(m, size=k, replace=False)
            starts.append(_indices_to_bitstring(m, chosen))

    best_bits = starts[0]
    best_obj = -float("inf")
    total_evals = 0
    for s_bits in starts:
        cand_bits, cand_obj, n_eval = _hill_climb_1swap(instance, s_bits)
        total_evals += n_eval
        if cand_obj > best_obj:
            best_obj = cand_obj
            best_bits = cand_bits

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(best_obj, optimal_value)
    return SolverResult(
        solver_name="local_search_1swap",
        selected_bitstring=best_bits,
        objective_value=best_obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=total_evals,
    )


def _extract_best_from_sampleset(
    instance: MHMFInstance,
    sampleset: dimod.SampleSet,
) -> tuple[tuple[int, ...], float]:
    m = instance.num_candidates
    k = instance.budget_k
    col_order = [sampleset.variables.index(i) for i in range(m)]
    raw_samples = np.asarray(sampleset.record.sample[:, col_order], dtype=np.uint8)
    hamming = np.sum(raw_samples, axis=1)
    feasible_mask = hamming == k

    if np.any(feasible_mask):
        feas = raw_samples[feasible_mask]
        scores = evaluate_batch_objectives(instance, feas)
        best_idx = int(np.argmax(scores))
        return tuple(int(v) for v in feas[best_idx]), float(scores[best_idx])

    distances = np.abs(hamming - k)
    closest_idx = int(np.argmin(distances))
    repaired = _repair_to_budget(instance, raw_samples[closest_idx])
    return repaired, evaluate_objective(instance, repaired)


def _dwave_safe_seed(seed: int) -> int:
    val = int(seed)
    return val + 1 if val >= 0 else abs(val) + 1


def solve_simulated_annealing(
    instance: MHMFInstance,
    num_reads: int = 256,
    num_sweeps: int = 1000,
    seed: int = 0,
    penalty_multiplier: float = 1.25,
    optimal_value: float | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    q_aug, _ = to_quadratized_qubo(instance, penalty_multiplier=penalty_multiplier)
    bqm = dimod.BinaryQuadraticModel(q_aug, "BINARY")
    sampler = dwave_samplers.SimulatedAnnealingSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=_dwave_safe_seed(seed),
    )
    best_bits, best_obj = _extract_best_from_sampleset(instance, sampleset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(best_obj, optimal_value)
    return SolverResult(
        solver_name="penalty_sa",
        selected_bitstring=best_bits,
        objective_value=best_obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=num_reads,
    )


def solve_swap_simulated_annealing(
    instance: MHMFInstance,
    num_reads: int = 256,
    num_sweeps: int = 1000,
    seed: int = 0,
    optimal_value: float | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    rng = np.random.default_rng(seed)

    r = np.asarray(instance.relevance, dtype=np.float64)
    b_sym = _symmetric_zero_diag(instance.bridge_synergy, m)
    red_sym = _symmetric_zero_diag(instance.redundancy, m)
    j_sym = instance.lambda_syn * b_sym - instance.lambda_red * red_sym
    np.fill_diagonal(j_sym, 0.0)

    has_triples = instance.lambda_3 != 0.0 and len(instance.triples) > 0
    has_facets = instance.lambda_cov != 0.0 and len(instance.facet_sets) > 0
    if has_triples:
        ti = np.array([t[0] for t in instance.triples], dtype=np.intp)
        tj = np.array([t[1] for t in instance.triples], dtype=np.intp)
        tl = np.array([t[2] for t in instance.triples], dtype=np.intp)
        tw = np.array([instance.lambda_3 * t[3] for t in instance.triples], dtype=np.float64)
    else:
        ti = tj = tl = np.empty(0, dtype=np.intp)
        tw = np.empty(0, dtype=np.float64)

    states = np.zeros((num_reads, m), dtype=np.uint8)
    selected_idx = np.empty((num_reads, k), dtype=np.intp)
    unselected_idx = np.empty((num_reads, m - k), dtype=np.intp)
    for chain in range(num_reads):
        perm = rng.permutation(m)
        sel = perm[:k]
        unsel = perm[k:]
        states[chain, sel] = 1
        selected_idx[chain] = sel
        unselected_idx[chain] = unsel

    cur_scores = evaluate_batch_objectives(instance, states)
    best_states = states.copy()
    best_scores = cur_scores.copy()
    h_field = states.astype(np.float64) @ j_sym

    if has_triples:
        cur_triple_scores = (
            states[:, ti].astype(np.float64)
            * states[:, tj].astype(np.float64)
            * states[:, tl].astype(np.float64)
        ) @ tw
    else:
        cur_triple_scores = np.zeros(num_reads, dtype=np.float64)

    energy_scale = max(
        float(np.max(np.abs(r))) if m > 0 else 1.0,
        float(np.max(np.abs(j_sym))) if m > 0 else 1.0,
        float(np.max(np.abs(tw))) if has_triples else 0.0,
        0.5,
    )
    t_max = 2.0 * energy_scale
    t_min = 0.01 * energy_scale
    temps = np.geomspace(t_max, t_min, num=max(1, num_sweeps))
    chain_ar = np.arange(num_reads, dtype=np.intp)

    if k > 0 and m - k > 0:
        for temp in temps:
            pos_out = rng.integers(0, k, size=num_reads)
            pos_in = rng.integers(0, m - k, size=num_reads)
            u = selected_idx[chain_ar, pos_out]
            v = unselected_idx[chain_ar, pos_in]

            if has_facets:
                prop = states.copy()
                prop[chain_ar, u] = 0
                prop[chain_ar, v] = 1
                prop_scores = evaluate_batch_objectives(instance, prop)
                delta = prop_scores - cur_scores
            else:
                delta = (r[v] - r[u]) + (h_field[chain_ar, v] - j_sym[u, v] - h_field[chain_ar, u])
                if has_triples:
                    states[chain_ar, u] = 0
                    states[chain_ar, v] = 1
                    new_t_scores = (
                        states[:, ti].astype(np.float64)
                        * states[:, tj].astype(np.float64)
                        * states[:, tl].astype(np.float64)
                    ) @ tw
                    delta = delta + (new_t_scores - cur_triple_scores)
                    states[chain_ar, u] = 1
                    states[chain_ar, v] = 0

            accept = delta >= 0.0
            neg_mask = ~accept
            if np.any(neg_mask):
                probs = np.exp(np.clip(delta[neg_mask] / float(temp), -700.0, 0.0))
                accept[neg_mask] = rng.random(int(np.sum(neg_mask))) < probs

            if np.any(accept):
                acc_c = chain_ar[accept]
                acc_u = u[accept]
                acc_v = v[accept]
                states[acc_c, acc_u] = 0
                states[acc_c, acc_v] = 1
                selected_idx[acc_c, pos_out[accept]] = acc_v
                unselected_idx[acc_c, pos_in[accept]] = acc_u
                cur_scores[acc_c] += delta[accept]
                if not has_facets:
                    h_field[acc_c] += j_sym[acc_v] - j_sym[acc_u]
                    if has_triples:
                        cur_triple_scores[acc_c] = new_t_scores[accept]
                improved = cur_scores[acc_c] > best_scores[acc_c]
                if np.any(improved):
                    imp_c = acc_c[improved]
                    best_scores[imp_c] = cur_scores[imp_c]
                    best_states[imp_c] = states[imp_c]

    overall_best = int(np.argmax(best_scores))
    best_bits = tuple(int(v) for v in best_states[overall_best])
    best_obj = evaluate_objective(instance, best_bits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(best_obj, optimal_value)
    return SolverResult(
        solver_name="swap_sa",
        selected_bitstring=best_bits,
        objective_value=best_obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=num_reads,
    )


def solve_tabu_search(
    instance: MHMFInstance,
    num_reads: int = 64,
    tenure: int | None = None,
    seed: int = 0,
    penalty_multiplier: float = 1.25,
    optimal_value: float | None = None,
) -> SolverResult:
    t0 = time.perf_counter()
    q_aug, _ = to_quadratized_qubo(instance, penalty_multiplier=penalty_multiplier)
    bqm = dimod.BinaryQuadraticModel(q_aug, "BINARY")
    total_vars = q_aug.shape[0]
    effective_tenure = tenure
    if effective_tenure is None and total_vars >= 4:
        effective_tenure = min(total_vars - 1, max(7, total_vars // 3))
    sampler = dwave_samplers.TabuSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        tenure=effective_tenure,
        seed=_dwave_safe_seed(seed),
    )
    best_bits, best_obj = _extract_best_from_sampleset(instance, sampleset)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ratio, is_opt = _compute_approx_ratio(best_obj, optimal_value)
    return SolverResult(
        solver_name="tabu_search",
        selected_bitstring=best_bits,
        objective_value=best_obj,
        approx_ratio=ratio,
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=num_reads,
    )


def solve_exact_cpsat(
    instance: MHMFInstance,
    time_limit_sec: float = 30.0,
) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    scale = 100_000

    model = cp_model.CpModel()
    x_vars = [model.NewBoolVar(f"x_{i}") for i in range(m)]
    model.Add(sum(x_vars) == k)

    obj_terms = []
    for i in range(m):
        coeff = int(round(float(instance.relevance[i]) * scale))
        if coeff != 0:
            obj_terms.append(coeff * x_vars[i])

    b_sym = _symmetric_zero_diag(instance.bridge_synergy, m)
    red_sym = _symmetric_zero_diag(instance.redundancy, m)
    j_sym = instance.lambda_syn * b_sym - instance.lambda_red * red_sym
    np.fill_diagonal(j_sym, 0.0)

    for i in range(m):
        for j in range(i + 1, m):
            coeff = int(round(float(j_sym[i, j]) * scale))
            if coeff == 0:
                continue
            y_ij = model.NewBoolVar(f"y_{i}_{j}")
            model.Add(y_ij <= x_vars[i])
            model.Add(y_ij <= x_vars[j])
            model.Add(y_ij >= x_vars[i] + x_vars[j] - 1)
            obj_terms.append(coeff * y_ij)

    if instance.lambda_3 != 0.0 and len(instance.triples) > 0:
        for t_idx, (i, j, l, weight) in enumerate(instance.triples):
            coeff = int(round(float(instance.lambda_3 * weight) * scale))
            if coeff == 0:
                continue
            z_t = model.NewBoolVar(f"z_{t_idx}")
            model.Add(z_t <= x_vars[i])
            model.Add(z_t <= x_vars[j])
            model.Add(z_t <= x_vars[l])
            model.Add(z_t >= x_vars[i] + x_vars[j] + x_vars[l] - 2)
            obj_terms.append(coeff * z_t)

    if instance.lambda_cov != 0.0 and len(instance.facet_sets) > 0:
        for c_idx, (facet_set, f_weight) in enumerate(zip(instance.facet_sets, instance.facet_weights)):
            unique_nodes = sorted(set(int(idx) for idx in facet_set))
            if not unique_nodes:
                continue
            coeff = int(round(float(instance.lambda_cov * f_weight) * scale))
            if coeff == 0:
                continue
            u_c = model.NewBoolVar(f"u_{c_idx}")
            model.Add(u_c <= sum(x_vars[idx] for idx in unique_nodes))
            for idx in unique_nodes:
                model.Add(u_c >= x_vars[idx])
            obj_terms.append(coeff * u_c)

    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed with status {solver.StatusName(status)}")

    bits = tuple(int(solver.Value(x_vars[i])) for i in range(m))
    obj = evaluate_objective(instance, bits)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    is_opt = status == cp_model.OPTIMAL
    return SolverResult(
        solver_name="exact_cpsat",
        selected_bitstring=bits,
        objective_value=obj,
        approx_ratio=1.0 if is_opt else float("nan"),
        is_optimal=is_opt,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=int(solver.NumBranches()),
    )


def solve_exact_bruteforce(instance: MHMFInstance) -> SolverResult:
    t0 = time.perf_counter()
    m = instance.num_candidates
    k = instance.budget_k
    total_combos = math.comb(m, k)
    if total_combos > 2_000_000:
        raise ValueError(f"Brute force C({m}, {k}) = {total_combos} exceeds limit 2,000,000")

    chunk_size = 4096
    combo_iter = itertools.combinations(range(m), k)
    best_obj = -float("inf")
    best_bits = tuple([1] * k + [0] * (m - k))

    while True:
        chunk = list(itertools.islice(combo_iter, chunk_size))
        if not chunk:
            break
        mat = np.zeros((len(chunk), m), dtype=np.uint8)
        for row_idx, combo in enumerate(chunk):
            mat[row_idx, list(combo)] = 1
        scores = evaluate_batch_objectives(instance, mat)
        local_idx = int(np.argmax(scores))
        local_val = float(scores[local_idx])
        if local_val > best_obj:
            best_obj = local_val
            best_bits = tuple(int(v) for v in mat[local_idx])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SolverResult(
        solver_name="exact_bruteforce",
        selected_bitstring=best_bits,
        objective_value=best_obj,
        approx_ratio=1.0,
        is_optimal=True,
        wall_time_ms=elapsed_ms,
        evaluations_or_reads=total_combos,
    )
