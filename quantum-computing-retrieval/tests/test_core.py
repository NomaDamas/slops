import ast
import io
import itertools
import math
from pathlib import Path
import tokenize

import numpy as np
import pytest
from rank_bm25 import BM25Okapi
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply

from qbridge import (
    ChiralWalkConfig,
    MHMFInstance,
    PassageRecord,
    annotate_solver_result,
    build_folded_hamiltonian,
    build_mhmf_from_passages,
    evaluate_batch_objectives,
    evaluate_objective,
    load_jsonl_records,
    make_bridge_trap_2hop,
    make_random_frustrated_instance,
    make_synergy_cliff_3hop,
    passages_from_record,
    run_chiral_ctqw,
    run_personalized_pagerank,
    solve_1swap_local_search,
    solve_exact_bruteforce,
    solve_exact_cpsat,
    solve_greedy_mmr,
    solve_simulated_annealing,
    solve_swap_simulated_annealing,
    solve_tabu_search,
    solve_topk,
    to_penalty_qubo,
    to_quadratized_qubo,
)
from qbridge.chiral_walk import (
    _build_bipartite_structure,
    _build_chiral_hamiltonian_entries,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_comments_and_docstrings_core_files() -> None:
    core_files = [
        REPO_ROOT / "src" / "qbridge" / "__init__.py",
        REPO_ROOT / "src" / "qbridge" / "hamiltonian.py",
        REPO_ROOT / "src" / "qbridge" / "chiral_walk.py",
        REPO_ROOT / "src" / "qbridge" / "baselines.py",
        REPO_ROOT / "tests" / "test_core.py",
    ]
    for path in core_files:
        source = path.read_text(encoding="utf-8")
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        comment_tokens = [tok for tok in tokens if tok.type == tokenize.COMMENT]
        assert not comment_tokens, f"Found comments in {path}: {comment_tokens}"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                assert ast.get_docstring(node) is None, f"Found docstring in {path}: {node}"


def test_evaluate_objective_matches_batch_and_upper_triangular() -> None:
    rng = np.random.default_rng(123)
    m = 6
    r = rng.uniform(-0.5, 1.0, size=m)
    b_upper = np.triu(rng.uniform(0.0, 1.0, size=(m, m)), k=1)
    red_upper = np.triu(rng.uniform(0.0, 0.5, size=(m, m)), k=1)
    b_sym = b_upper + b_upper.T
    red_sym = red_upper + red_upper.T

    inst_sym = MHMFInstance(
        instance_id="sym_all_terms",
        num_candidates=m,
        budget_k=3,
        relevance=r,
        bridge_synergy=b_sym,
        redundancy=red_sym,
        facet_sets=((0,), (1, 2), (2, 3, 4), (0, 1, 4, 5)),
        facet_weights=(0.4, 0.6, 0.8, 0.5),
        triples=((0, 2, 5, 1.1), (1, 3, 4, -0.35)),
        lambda_syn=1.3,
        lambda_red=0.7,
        lambda_cov=0.9,
        lambda_3=1.2,
    )
    inst_upper = MHMFInstance(
        instance_id="upper_all_terms",
        num_candidates=m,
        budget_k=3,
        relevance=r,
        bridge_synergy=b_upper,
        redundancy=red_upper,
        facet_sets=inst_sym.facet_sets,
        facet_weights=inst_sym.facet_weights,
        triples=inst_sym.triples,
        lambda_syn=1.3,
        lambda_red=0.7,
        lambda_cov=0.9,
        lambda_3=1.2,
    )

    all_x = np.array(list(itertools.product([0, 1], repeat=m)), dtype=np.uint8)
    batch_sym = evaluate_batch_objectives(inst_sym, all_x)
    batch_upper = evaluate_batch_objectives(inst_upper, all_x)
    assert np.allclose(batch_sym, batch_upper, atol=1e-13)

    for idx in range(len(all_x)):
        single = evaluate_objective(inst_sym, all_x[idx])
        assert abs(single - float(batch_sym[idx])) < 1e-13


def test_folded_hamiltonian_exact_3body_and_facet_identity() -> None:
    rng = np.random.default_rng(77)
    m = 7
    r = rng.uniform(0.0, 1.0, size=m)
    b = rng.uniform(0.0, 0.8, size=(m, m))
    b = 0.5 * (b + b.T)
    np.fill_diagonal(b, 0.0)
    red = rng.uniform(0.0, 0.4, size=(m, m))
    red = 0.5 * (red + red.T)
    np.fill_diagonal(red, 0.0)

    inst = MHMFInstance(
        instance_id="fold_exact",
        num_candidates=m,
        budget_k=3,
        relevance=r,
        bridge_synergy=b,
        redundancy=red,
        facet_sets=((0,), (1, 2), (3, 4, 5)),
        facet_weights=(0.3, 0.5, 0.7),
        triples=((0, 1, 6, 1.6), (2, 4, 5, -0.45)),
        lambda_syn=1.1,
        lambda_red=0.8,
        lambda_cov=0.6,
        lambda_3=1.0,
    )

    all_x = np.array(list(itertools.product([0, 1], repeat=m)), dtype=np.float64)
    exact_f = evaluate_batch_objectives(inst, all_x)

    for normalize in (False, True):
        folded = build_folded_hamiltonian(inst, max_degree=m, normalize=normalize)
        for idx in range(len(all_x)):
            x = all_x[idx]
            h_val = -float(np.dot(folded.r_eff, x))
            for i, j, w in folded.j_eff_edges:
                h_val -= w * float(x[i] * x[j])
            for i, j, l, tw in folded.triples_zzz:
                h_val += (tw / 8.0) * float((1.0 - 2.0 * x[i]) * (1.0 - 2.0 * x[j]) * (1.0 - 2.0 * x[l]))
            h_val += folded.constant_offset
            assert abs(folded.energy_scale * h_val - (-float(exact_f[idx]))) < 1e-12

    folded_unnorm = build_folded_hamiltonian(inst, max_degree=m, normalize=False)
    assert abs(folded_unnorm.g3_unfolded[0] - 1.6) < 1e-13
    assert abs(folded_unnorm.g1_unfolded[0] - (r[0] + 0.6 * 0.3)) < 1e-13
    assert abs(folded_unnorm.r_eff[0] - (folded_unnorm.g1_unfolded[0] - 0.25 * 1.6)) < 1e-13


def test_folded_hamiltonian_degree_pruning_preserves_triples() -> None:
    inst = make_synergy_cliff_3hop(12, 3, seed=5)
    folded = build_folded_hamiltonian(inst, max_degree=4, normalize=True)
    edge_pairs = {(i, j) for i, j, _ in folded.j_eff_edges}
    for i, j, l, _ in folded.triples_zzz:
        assert (i, j) in edge_pairs
        assert (i, l) in edge_pairs
        assert (j, l) in edge_pairs
    degrees = [0] * inst.num_candidates
    for i, j, _ in folded.j_eff_edges:
        assert i < j
        degrees[i] += 1
        degrees[j] += 1
    assert max(degrees) <= 4


def test_penalty_qubo_and_quadratized_qubo_exact_identities() -> None:
    rng = np.random.default_rng(99)
    m = 7
    k = 3
    r = rng.uniform(0.0, 1.0, size=m)
    b = rng.uniform(0.0, 0.5, size=(m, m))
    b = 0.5 * (b + b.T)
    np.fill_diagonal(b, 0.0)
    red = rng.uniform(0.0, 0.3, size=(m, m))
    red = 0.5 * (red + red.T)
    np.fill_diagonal(red, 0.0)

    inst_quad = MHMFInstance(
        instance_id="quad_only",
        num_candidates=m,
        budget_k=k,
        relevance=r,
        bridge_synergy=b,
        redundancy=red,
        triples=(),
    )
    q_pen, pen = to_penalty_qubo(inst_quad, penalty_multiplier=1.25)
    assert np.allclose(q_pen, q_pen.T, atol=1e-14)

    all_x = np.array(list(itertools.product([0, 1], repeat=m)), dtype=np.float64)
    f_quad = evaluate_batch_objectives(inst_quad, all_x)
    for idx in range(len(all_x)):
        x = all_x[idx]
        e_q = float(x @ q_pen @ x) + pen * (k ** 2)
        target = -float(f_quad[idx]) + pen * ((float(np.sum(x)) - k) ** 2)
        assert abs(e_q - target) < 1e-12

    inst_cubic = MHMFInstance(
        instance_id="cubic_mixed",
        num_candidates=m,
        budget_k=k,
        relevance=r,
        bridge_synergy=b,
        redundancy=red,
        triples=((0, 1, 2, 1.4), (3, 4, 5, -0.7)),
    )
    q_aug, pen_aug = to_quadratized_qubo(inst_cubic, penalty_multiplier=1.25)
    assert q_aug.shape == (m + 2, m + 2)
    assert np.allclose(q_aug, q_aug.T, atol=1e-14)
    f_cubic = evaluate_batch_objectives(inst_cubic, all_x)
    aux_combos = list(itertools.product([0.0, 1.0], repeat=2))

    min_energy = float("inf")
    min_hamming = -1
    for idx in range(len(all_x)):
        x = all_x[idx]
        best_e = min(
            float(np.concatenate([x, z]) @ q_aug @ np.concatenate([x, z])) + pen_aug * (k ** 2)
            for z in aux_combos
        )
        target = -float(f_cubic[idx]) + pen_aug * ((float(np.sum(x)) - k) ** 2)
        assert abs(best_e - target) < 1e-11
        if best_e < min_energy:
            min_energy = best_e
            min_hamming = int(np.sum(x))
    assert min_hamming == k


@pytest.mark.parametrize("m,k", [(8, 2), (12, 3), (16, 4)])
def test_trap1_bridge_synergy_barriers_and_solvers(m: int, k: int) -> None:
    inst = make_bridge_trap_2hop(m, k, seed=100 + m)
    opt_bf = solve_exact_bruteforce(inst)
    opt_cp = solve_exact_cpsat(inst)
    assert opt_cp.is_optimal
    assert abs(opt_bf.objective_value - opt_cp.objective_value) < 1e-5

    gold_set = set(inst.gold_indices)
    opt_set = {i for i, b in enumerate(opt_bf.selected_bitstring) if b == 1}
    assert opt_set == gold_set

    topk_res = solve_topk(inst, optimal_value=opt_bf.objective_value)
    mmr_res = solve_greedy_mmr(inst, optimal_value=opt_bf.objective_value)
    ls1_res = solve_1swap_local_search(inst, num_restarts=1, seed=0, optimal_value=opt_bf.objective_value)

    for weak in (topk_res, mmr_res, ls1_res):
        sel = {i for i, b in enumerate(weak.selected_bitstring) if b == 1}
        assert len(sel & gold_set) == 0
        assert not weak.is_optimal
        assert weak.approx_ratio < 0.78

    swap_sa = solve_swap_simulated_annealing(inst, num_reads=128, num_sweeps=500, seed=0, optimal_value=opt_bf.objective_value)
    pen_sa = solve_simulated_annealing(inst, num_reads=256, num_sweeps=1000, seed=0, optimal_value=opt_bf.objective_value)
    tabu = solve_tabu_search(inst, num_reads=16, seed=0, optimal_value=opt_bf.objective_value)
    assert swap_sa.is_optimal
    assert pen_sa.is_optimal
    assert tabu.is_optimal


@pytest.mark.parametrize("m,k", [(12, 3), (16, 4)])
def test_trap2_synergy_cliff_1swap_and_2swap_barrier(m: int, k: int) -> None:
    inst = make_synergy_cliff_3hop(m, k, seed=200 + m)
    opt_bf = solve_exact_bruteforce(inst)
    opt_cp = solve_exact_cpsat(inst)
    assert abs(opt_bf.objective_value - opt_cp.objective_value) < 1e-5

    gold_set = set(inst.gold_indices)
    opt_set = {i for i, b in enumerate(opt_bf.selected_bitstring) if b == 1}
    assert opt_set == gold_set

    topk_res = solve_topk(inst, optimal_value=opt_bf.objective_value)
    mmr_res = solve_greedy_mmr(inst, optimal_value=opt_bf.objective_value)
    ls1_res = solve_1swap_local_search(inst, num_restarts=1, seed=0, optimal_value=opt_bf.objective_value)

    for weak in (topk_res, mmr_res, ls1_res):
        sel = {i for i, b in enumerate(weak.selected_bitstring) if b == 1}
        assert len(sel & gold_set) == 0
        assert not weak.is_optimal

    topk_sel = [i for i, b in enumerate(topk_res.selected_bitstring) if b == 1]
    topk_unsel = [i for i, b in enumerate(topk_res.selected_bitstring) if b == 0]
    base_val = topk_res.objective_value

    for drop_pair in itertools.combinations(topk_sel, 2):
        for add_pair in itertools.combinations(topk_unsel, 2):
            if not (set(add_pair) & gold_set):
                continue
            cand = list(topk_res.selected_bitstring)
            for idx in drop_pair:
                cand[idx] = 0
            for idx in add_pair:
                cand[idx] = 1
            assert evaluate_objective(inst, cand) < base_val - 1e-3

    swap_sa = solve_swap_simulated_annealing(inst, num_reads=128, num_sweeps=600, seed=0, optimal_value=opt_bf.objective_value)
    tabu = solve_tabu_search(inst, num_reads=16, seed=0, optimal_value=opt_bf.objective_value)
    assert swap_sa.is_optimal
    assert tabu.is_optimal


def test_cpsat_matches_bruteforce_and_fair_baselines_on_random_frustrated() -> None:
    for seed in range(5):
        inst = make_random_frustrated_instance(
            num_candidates=14,
            budget_k=4,
            degree=5,
            frustration_ratio=0.5,
            num_triples=5,
            seed=seed,
        )
        opt_bf = solve_exact_bruteforce(inst)
        opt_cp = solve_exact_cpsat(inst)
        assert opt_cp.is_optimal
        assert sum(opt_cp.selected_bitstring) == inst.budget_k
        assert abs(opt_bf.objective_value - opt_cp.objective_value) < 1e-5

        swap_sa = solve_swap_simulated_annealing(inst, num_reads=128, num_sweeps=500, seed=seed)
        swap_sa_ann = annotate_solver_result(swap_sa, opt_bf.objective_value)
        tabu = solve_tabu_search(inst, num_reads=16, seed=seed, optimal_value=opt_bf.objective_value)
        assert sum(swap_sa.selected_bitstring) == inst.budget_k
        assert sum(tabu.selected_bitstring) == inst.budget_k
        assert swap_sa_ann.approx_ratio >= 0.98
        assert tabu.approx_ratio >= 0.95

    rng = np.random.default_rng(55)
    m = 8
    b = rng.uniform(0.0, 0.5, size=(m, m))
    b = 0.5 * (b + b.T)
    np.fill_diagonal(b, 0.0)
    red = rng.uniform(0.0, 0.4, size=(m, m))
    red = 0.5 * (red + red.T)
    np.fill_diagonal(red, 0.0)
    inst_cov = MHMFInstance(
        instance_id="facet_4node",
        num_candidates=m,
        budget_k=3,
        relevance=rng.uniform(0.1, 0.9, size=m),
        bridge_synergy=b,
        redundancy=red,
        facet_sets=((0, 1, 2, 3), (2, 4, 5), (5, 6, 7)),
        facet_weights=(0.8, 0.6, 0.9),
        triples=((0, 4, 7, 0.9),),
        lambda_cov=1.0,
    )
    opt_bf = solve_exact_bruteforce(inst_cov)
    opt_cp = solve_exact_cpsat(inst_cov)
    swap_sa = solve_swap_simulated_annealing(inst_cov, num_reads=64, num_sweeps=300, seed=0, optimal_value=opt_bf.objective_value)
    assert abs(opt_bf.objective_value - opt_cp.objective_value) < 1e-5
    assert swap_sa.approx_ratio >= 0.95


def test_chiral_ctqw_hermiticity_flux_asymmetry_and_sparse_equivalence() -> None:
    passages = [
        PassageRecord("p0", "Anchor Alpha", "Anchor Alpha links to BridgeX and HubGlobal.", ("bridge_x", "hub_global"), is_gold=True),
        PassageRecord("p1", "Target Beta", "Target Beta links BridgeX, BridgeY, and HubGlobal.", ("bridge_x", "bridge_y", "hub_global"), is_gold=True),
        PassageRecord("p2", "Tail Gamma", "Tail Gamma connects via BridgeY and HubGlobal.", ("bridge_y", "hub_global"), is_gold=True),
        PassageRecord("p3", "Distractor One", "Distractor One mentions HubGlobal.", ("hub_global",), is_gold=False),
        PassageRecord("p4", "Distractor Two", "Distractor Two mentions HubGlobal.", ("hub_global",), is_gold=False),
    ]
    base_scores = np.array([1.0, 0.15, 0.05, 0.55, 0.50], dtype=np.float64)
    query = "Anchor Alpha Tail Gamma"

    cfg_chiral = ChiralWalkConfig(peierls_flux=math.pi / 2.0)
    cfg_undir = ChiralWalkConfig(peierls_flux=0.0)

    kept, e2p, p2e, tsets, _, r_norm = _build_bipartite_structure(query, passages, base_scores, cfg_chiral)
    num_nodes, diag, rows, cols, vals = _build_chiral_hamiltonian_entries(
        len(passages), kept, e2p, p2e, tsets, r_norm, cfg_chiral
    )
    h_chiral = np.diag(diag.astype(np.complex128))
    for r_i, c_i, val in zip(rows, cols, vals):
        h_chiral[r_i, c_i] += val
    assert np.allclose(h_chiral, h_chiral.conj().T, atol=1e-14)
    assert float(np.max(np.abs(np.imag(h_chiral)))) > 1e-3

    _, diag_u, rows_u, cols_u, vals_u = _build_chiral_hamiltonian_entries(
        len(passages), kept, e2p, p2e, tsets, r_norm, cfg_undir
    )
    h_undir = np.diag(diag_u.astype(np.complex128))
    for r_i, c_i, val in zip(rows_u, cols_u, vals_u):
        h_undir[r_i, c_i] += val
    assert np.allclose(np.imag(h_undir), 0.0, atol=1e-15)

    evals, evecs = eigh(h_chiral)
    t_test = 1.2
    u_dense = (evecs * np.exp(-1j * evals * t_test)) @ evecs.conj().T
    assert abs(abs(u_dense[1, 0]) ** 2 - abs(u_dense[0, 1]) ** 2) > 1e-4

    all_rows = list(range(num_nodes)) + rows
    all_cols = list(range(num_nodes)) + cols
    all_vals = [complex(v) for v in diag] + vals
    h_sparse = csc_matrix((all_vals, (all_rows, all_cols)), shape=(num_nodes, num_nodes), dtype=np.complex128)
    basis_d = np.eye(num_nodes, len(passages), dtype=np.complex128)
    prop_sparse = expm_multiply((-1j * t_test) * h_sparse, basis_d)[: len(passages), :]
    assert np.allclose(prop_sparse, u_dense[: len(passages), : len(passages)], atol=1e-10)

    res_chiral = run_chiral_ctqw(query, passages, base_scores, cfg_chiral)
    assert res_chiral.chiral_passage_scores.shape == (5,)
    assert np.allclose(res_chiral.bridge_synergy_matrix, res_chiral.bridge_synergy_matrix.T, atol=1e-13)
    assert np.allclose(res_chiral.redundancy_matrix, res_chiral.redundancy_matrix.T, atol=1e-13)
    assert np.allclose(res_chiral.interference_matrix, res_chiral.interference_matrix.T, atol=1e-13)
    assert np.all(np.diag(res_chiral.bridge_synergy_matrix) == 0.0)
    assert np.all(np.diag(res_chiral.redundancy_matrix) == 0.0)
    assert np.all(res_chiral.redundancy_matrix >= -1e-12)
    assert np.all(res_chiral.redundancy_matrix <= 1.0 + 1e-12)
    triple_keys = {(a, b, c) for a, b, c, _ in res_chiral.triples}
    assert (0, 1, 2) in triple_keys


def test_chiral_ctqw_hub_suppression_vs_ppr() -> None:
    hubs = ("hub_0", "hub_1", "hub_2", "hub_3")
    passages = [
        PassageRecord("d0", "Anchor", "Anchor doc with unique bridge.", ("unique_bridge",) + hubs, is_gold=True),
        PassageRecord("d1", "Hidden Target", "Hidden target doc with unique bridge.", ("unique_bridge",) + hubs, is_gold=True),
    ]
    for idx in range(2, 10):
        passages.append(
            PassageRecord(f"d{idx}", f"Distractor {idx}", f"Distractor text {idx}.", hubs, is_gold=False)
        )
    base_scores = np.array([1.0, 0.05] + [0.10] * 8, dtype=np.float64)
    query = "Anchor question"

    res_chiral = run_chiral_ctqw(query, passages, base_scores, ChiralWalkConfig(hub_penalty_kappa=0.6))
    ppr_scores = run_personalized_pagerank(query, passages, base_scores)

    chiral_margin = float(res_chiral.chiral_passage_scores[1] / np.mean(res_chiral.chiral_passage_scores[2:]))
    ppr_margin = float(ppr_scores[1] / np.mean(ppr_scores[2:]))
    assert res_chiral.chiral_passage_scores[1] > float(np.max(res_chiral.chiral_passage_scores[2:]))
    assert chiral_margin > ppr_margin


def test_real_hotpotqa_and_musique_jsonl_end_to_end() -> None:
    hotpot_path = REPO_ROOT / "data" / "hotpotqa_bridge_200.jsonl"
    musique_path = REPO_ROOT / "data" / "musique_multihop_150.jsonl"
    assert hotpot_path.exists()
    assert musique_path.exists()

    hotpot_recs = load_jsonl_records(hotpot_path, limit=5)
    musique_recs = load_jsonl_records(musique_path, limit=60)
    three_hop_recs = [rec for rec in musique_recs if rec["num_hops"] == 3][:3]
    assert len(hotpot_recs) == 5
    assert len(three_hop_recs) == 3

    rng = np.random.default_rng(11)
    for rec in hotpot_recs[:3] + three_hop_recs:
        max_p = 12 if rec["dataset"] == "hotpotqa_bridge" else 20
        raw_passages = passages_from_record(rec, max_passages=max_p)
        k = len([p for p in raw_passages if p.is_gold])
        toks = [f"{p.title} {p.text}".lower().split() for p in raw_passages]
        base = np.asarray(BM25Okapi(toks).get_scores(rec["question"].lower().split()), dtype=np.float64)

        cfg = ChiralWalkConfig()
        inst, walk_res = build_mhmf_from_passages(rec["question"], raw_passages, k, cfg, base, instance_id=rec["id"])
        assert inst.num_candidates == len(raw_passages)
        assert inst.budget_k == k
        assert walk_res.bipartite_node_count >= len(raw_passages)
        assert walk_res.runtime_ms < 500.0
        assert np.all(np.isfinite(inst.relevance))
        assert np.all(np.isfinite(inst.bridge_synergy))
        assert np.all(np.isfinite(inst.redundancy))

        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        assert folded.num_qubits == inst.num_candidates
        assert folded.energy_scale > 0.0

        ppr = run_personalized_pagerank(rec["question"], raw_passages, base)
        assert ppr.shape == (len(raw_passages),)
        assert abs(float(np.sum(ppr)) - 1.0) < 1e-6

        cp_res = solve_exact_cpsat(inst)
        assert cp_res.is_optimal
        assert sum(cp_res.selected_bitstring) == k

    rec0 = hotpot_recs[0]
    emb_fake = rng.normal(size=(10, 32))
    passages_emb = passages_from_record(rec0, max_passages=10, embeddings=emb_fake)
    toks0 = [f"{p.title} {p.text}".lower().split() for p in passages_emb]
    base0 = np.asarray(BM25Okapi(toks0).get_scores(rec0["question"].lower().split()), dtype=np.float64)
    inst_emb, walk_emb = build_mhmf_from_passages(rec0["question"], passages_emb, 2, ChiralWalkConfig(), base0)
    assert inst_emb.num_candidates == 10
    assert np.all(np.isfinite(walk_emb.interference_matrix))
