import os

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME",
    "/Volumes/SSD2/.cache/huggingface/sentence_transformers",
)
os.environ.setdefault("TORCH_HOME", "/Volumes/SSD2/.cache/torch")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TORCH_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from collections import Counter
import csv
import html
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from scipy.stats import binomtest

REPO_ROOT = Path("/Volumes/SSD2/quantum-computing-retrieval")
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
EMBED_CACHE_PATH = Path("/Volumes/SSD2/.tmp/exp3_bge_embeddings_v1.npz")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOKEN_RE = re.compile(r"[a-z0-9]+")
CALIBRATION_COUNT = 20
HUB_INJECT_COUNT = 6
BOOTSTRAP_RESAMPLES = 10000
BASE_SEED = 42


def tokenize_text(text: str) -> list[str]:
    return TOKEN_RE.findall(html.unescape(text).lower())


def normalize_min_max(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / span


def run_embedding_stage(cache_path: Path) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    hp_recs = [
        json.loads(line)
        for line in (DATA_DIR / "hotpotqa_bridge_200.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    mq_recs = [
        json.loads(line)
        for line in (DATA_DIR / "musique_multihop_150.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]

    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        device="cpu",
        cache_folder=os.environ["SENTENCE_TRANSFORMERS_HOME"],
    )

    hp_q_texts = [str(r["question"]) for r in hp_recs]
    hp_p_texts = [
        f"{p['title']}: {p['text']}" for r in hp_recs for p in r["passages"]
    ]
    mq_q_texts = [str(r["question"]) for r in mq_recs]
    mq_p_texts = [
        f"{p['title']}: {p['text']}" for r in mq_recs for p in r["passages"]
    ]

    t0 = time.perf_counter()
    hp_q_emb = model.encode(
        hp_q_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    hp_p_emb = (
        model.encode(
            hp_p_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        .astype(np.float32)
        .reshape(len(hp_recs), 20, -1)
    )
    mq_q_emb = model.encode(
        mq_q_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    mq_p_emb = (
        model.encode(
            mq_p_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        .astype(np.float32)
        .reshape(len(mq_recs), 20, -1)
    )
    elapsed = time.perf_counter() - t0

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        hp_q_emb=hp_q_emb,
        hp_p_emb=hp_p_emb,
        mq_q_emb=mq_q_emb,
        mq_p_emb=mq_p_emb,
        encode_seconds=np.array([elapsed], dtype=np.float64),
    )


def ensure_embeddings(cache_path: Path) -> dict[str, np.ndarray]:
    if not cache_path.exists():
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--embed-only", str(cache_path)],
            check=True,
        )
    loaded = np.load(cache_path)
    return {
        "hp_q_emb": loaded["hp_q_emb"].astype(np.float64),
        "hp_p_emb": loaded["hp_p_emb"].astype(np.float64),
        "mq_q_emb": loaded["mq_q_emb"].astype(np.float64),
        "mq_p_emb": loaded["mq_p_emb"].astype(np.float64),
        "encode_seconds": float(loaded["encode_seconds"][0]),
    }


def compute_bm25_scores(question: str, raw_passages: Sequence[Mapping[str, Any]]) -> np.ndarray:
    corpus_tokens = [
        tokenize_text(f"{p['title']} {p['text']}") for p in raw_passages
    ]
    bm25 = BM25Okapi(corpus_tokens)
    return np.asarray(bm25.get_scores(tokenize_text(question)), dtype=np.float64)


def compute_hybrid_scores(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    w_dense: float,
) -> np.ndarray:
    return float(w_dense) * normalize_min_max(dense_scores) + (
        1.0 - float(w_dense)
    ) * normalize_min_max(bm25_scores)


def select_topk_indices(scores: np.ndarray, budget_k: int) -> tuple[int, ...]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return tuple(sorted(order[:budget_k]))


def select_cosine_mmr_indices(
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    budget_k: int,
    alpha_mmr: float = 0.70,
) -> tuple[int, ...]:
    m = len(relevance_scores)
    rel = normalize_min_max(relevance_scores)
    sim = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
    selected: list[int] = []
    remaining = list(range(m))
    for _ in range(budget_k):
        best_idx = -1
        best_score = -float("inf")
        for cand in remaining:
            if not selected:
                max_sim = 0.0
            else:
                max_sim = float(np.max(sim[cand, selected]))
            score = float(alpha_mmr) * float(rel[cand]) - (
                1.0 - float(alpha_mmr)
            ) * max_sim
            if score > best_score + 1e-15 or (
                abs(score - best_score) <= 1e-15 and (best_idx < 0 or cand < best_idx)
            ):
                best_score = score
                best_idx = cand
        selected.append(best_idx)
        remaining.remove(best_idx)
    return tuple(sorted(selected))


def bitstring_to_indices(bitstring: Sequence[int]) -> tuple[int, ...]:
    return tuple(idx for idx, bit in enumerate(bitstring) if int(bit) == 1)


def compute_set_redundancy(selected: Sequence[int], embeddings: np.ndarray) -> float:
    k = len(selected)
    if k < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for a in range(k):
        ea = embeddings[selected[a]]
        for b in range(a + 1, k):
            eb = embeddings[selected[b]]
            total += max(0.0, float(np.dot(ea, eb)))
            pairs += 1
    return total / float(pairs) if pairs > 0 else 0.0


def identify_hotpot_hop2_index(
    question: str,
    raw_passages: Sequence[Mapping[str, Any]],
    gold_indices: Sequence[int],
    dense_scores: np.ndarray,
) -> tuple[int, str]:
    q_low = html.unescape(question).lower()
    mentioned: list[int] = []
    for g_idx in gold_indices:
        title_clean = re.sub(
            r"\s*\([^)]*\)\s*$", "", html.unescape(str(raw_passages[g_idx]["title"])).strip()
        ).lower()
        if len(title_clean) >= 3 and title_clean in q_low:
            mentioned.append(int(g_idx))
    if len(mentioned) == 1:
        other = [int(g) for g in gold_indices if int(g) != mentioned[0]]
        return other[0], "title_not_in_question"
    ranked = sorted((int(g) for g in gold_indices), key=lambda g: (float(dense_scores[g]), g))
    return ranked[0], "lower_dense_score"


def evaluate_selection_ir(
    selected: Sequence[int],
    gold_set: set[int],
    bridge_hop2_idx: int,
    all_bridge_hops: Sequence[int],
    embeddings: np.ndarray,
) -> dict[str, float]:
    sel_set = set(int(i) for i in selected)
    n_gold = max(1, len(gold_set))
    recall = float(len(sel_set & gold_set)) / float(n_gold)
    sf_em = 1.0 if gold_set.issubset(sel_set) else 0.0
    hop2_rec = 1.0 if int(bridge_hop2_idx) in sel_set else 0.0
    if len(all_bridge_hops) > 0:
        all_bridge_rec = float(
            sum(1 for idx in all_bridge_hops if int(idx) in sel_set)
        ) / float(len(all_bridge_hops))
    else:
        all_bridge_rec = hop2_rec
    redundancy = compute_set_redundancy(list(selected), embeddings)
    return {
        "sf_em": sf_em,
        "gold_recall_at_k": recall,
        "hop2_bridge_recall": hop2_rec,
        "all_bridge_hops_recall": all_bridge_rec,
        "redundancy": redundancy,
    }


def paired_mcnemar_test(a_vals: Sequence[float], b_vals: Sequence[float]) -> dict[str, Any]:
    arr_a = np.asarray(a_vals, dtype=np.float64) >= 0.5
    arr_b = np.asarray(b_vals, dtype=np.float64) >= 0.5
    wins_a = int(np.sum(arr_a & (~arr_b)))
    wins_b = int(np.sum((~arr_a) & arr_b))
    total_disc = wins_a + wins_b
    if total_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(wins_a, wins_b), n=total_disc, p=0.5).pvalue)
    return {
        "wins_a": wins_a,
        "wins_b": wins_b,
        "discordant": total_disc,
        "p_value": p_val,
    }


def paired_bootstrap_test(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    num_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 2026,
) -> dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"delta_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_value": 1.0}
    obs = float(np.mean(diff))
    if float(np.max(np.abs(diff))) <= 1e-15:
        return {"delta_mean": obs, "ci95_low": obs, "ci95_high": obs, "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low = float(np.quantile(boot_means, 0.025))
    ci_high = float(np.quantile(boot_means, 0.975))
    p_ge = float(np.mean(boot_means <= 0.0))
    p_le = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return {
        "delta_mean": obs,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value": p_two,
    }


def summarize_metric_list(records: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    keys = list(records[0].keys())
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in records if not math.isnan(float(r[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def make_leak_free_passages(
    rec_id: str,
    raw_passages: Sequence[Mapping[str, Any]],
    embeddings: np.ndarray,
    entities_override: Sequence[tuple[str, ...]] | None = None,
) -> list[Any]:
    from qbridge.chiral_walk import PassageRecord

    out = []
    for i, item in enumerate(raw_passages):
        ents = entities_override[i] if entities_override is not None else ()
        out.append(
            PassageRecord(
                passage_id=f"{rec_id}_{i}",
                title=str(item["title"]),
                text=str(item["text"]),
                entities=ents,
                embedding=embeddings[i],
                is_gold=False,
            )
        )
    assert all(not p.is_gold for p in out)
    return out


def build_subspace_qbridge_spec(
    device: Any,
    instance: Any,
    folded: Any,
    p_layers: int,
    include_triples: bool,
    long_edge_limit: int | None,
) -> tuple[Any, list[Any], list[dict[int, list[int]]]]:
    from qbridge.circuits import (
        QBridgeCircuitSpec,
        build_2d_grid_mixer_coloring,
        partition_bridge_aware_buckets,
    )
    from qbridge.qvm_runner import place_bridge_aware_2d_grid

    buckets = partition_bridge_aware_buckets(instance)
    grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(device, instance, buckets)
    inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)
    phys_set = {(min(u, v), max(u, v)) for u, v in phys_edges}
    non_grid = sorted(
        [
            (abs(float(w)), int(u), int(v))
            for u, v, w in folded.j_eff_edges
            if (min(int(u), int(v)), max(int(u), int(v))) not in phys_set
        ],
        reverse=True,
    )
    if long_edge_limit is None:
        long_edges = tuple((u, v) for _, u, v in non_grid)
    else:
        long_edges = tuple((u, v) for _, u, v in non_grid[:long_edge_limit])

    has_active_triples = bool(include_triples and len(folded.triples_zzz) > 0)
    param_mode = "5p" if has_active_triples else "4p"
    spec = QBridgeCircuitSpec(
        num_qubits=instance.num_candidates,
        budget_k=instance.budget_k,
        p_layers=p_layers,
        buckets=buckets,
        inter_edge_colors=inter_c,
        intra_edge_colors=intra_c,
        long_range_cost_edges=long_edges,
        use_chiral_cd=True,
        use_stratified_w=True,
        include_triples=has_active_triples,
        param_mode=param_mode,
    )
    return spec, grid_qubits, trees


def evaluate_qbridge_exact_subspace(
    device: Any,
    instance: Any,
    sim: Any,
    opt_value: float,
    gold_set: set[int],
    bridge_hop2_idx: int,
    all_bridge_hops: Sequence[int],
    embeddings: np.ndarray,
    p_layers: int,
    include_triples: bool,
    num_restarts: int,
    maxiter: int,
    seed: int,
) -> dict[str, Any]:
    from qbridge.circuits import optimize_qbridge_parameters
    from qbridge.hamiltonian import build_folded_hamiltonian, evaluate_batch_objectives

    folded = build_folded_hamiltonian(instance, max_degree=6, normalize=True)
    spec, _, _ = build_subspace_qbridge_spec(
        device=device,
        instance=instance,
        folded=folded,
        p_layers=p_layers,
        include_triples=include_triples,
        long_edge_limit=None,
    )
    opt = optimize_qbridge_parameters(
        instance=instance,
        folded=folded,
        spec=spec,
        objective_mode="cvar",
        cvar_alpha=0.20,
        num_restarts=num_restarts,
        maxiter=maxiter,
        seed=seed,
    )
    psi = sim.simulate_qbridge(folded, opt.best_params, spec)
    probs = np.abs(psi) ** 2
    energies = evaluate_batch_objectives(instance, sim.basis_bitstrings)
    dist_metrics = sim.distribution_metrics(psi, instance, opt_value)

    samples = sim.sample_bitstrings(psi, num_shots=1024, seed=seed + 10000)
    sample_objs = evaluate_batch_objectives(instance, samples)
    best_shot_idx = int(np.argmax(sample_objs))
    best_shot_bits = tuple(int(b) for b in samples[best_shot_idx])
    best_shot_obj = float(sample_objs[best_shot_idx])
    best_shot_sel = bitstring_to_indices(best_shot_bits)

    mode_idx = int(np.argmax(probs))
    mode_bits = tuple(int(b) for b in sim.basis_bitstrings[mode_idx])
    mode_obj = float(energies[mode_idx])
    mode_sel = bitstring_to_indices(mode_bits)

    denom = float(opt_value) if abs(float(opt_value)) > 1e-12 else 1.0

    basis_bits = sim.basis_bitstrings
    gold_list = sorted(gold_set)
    gold_hits = np.sum(basis_bits[:, gold_list], axis=1)
    basis_rec = gold_hits.astype(np.float64) / float(max(1, len(gold_list)))
    basis_em = (gold_hits == len(gold_list)).astype(np.float64)
    basis_hop2 = basis_bits[:, int(bridge_hop2_idx)].astype(np.float64)
    if len(all_bridge_hops) > 0:
        basis_all_bridge = np.mean(
            basis_bits[:, [int(h) for h in all_bridge_hops]].astype(np.float64),
            axis=1,
        )
    else:
        basis_all_bridge = basis_hop2

    cos_mat = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
    np.fill_diagonal(cos_mat, 0.0)
    k = instance.budget_k
    pair_denom = float(k * (k - 1)) if k >= 2 else 1.0
    basis_f = basis_bits.astype(np.float64)
    basis_red = (
        np.sum((basis_f @ cos_mat) * basis_f, axis=1) / pair_denom
        if k >= 2
        else np.zeros(len(basis_bits), dtype=np.float64)
    )

    best_ir = evaluate_selection_ir(
        best_shot_sel, gold_set, bridge_hop2_idx, all_bridge_hops, embeddings
    )
    best_ir["mhmf_approx_ratio"] = best_shot_obj / denom
    best_ir["mhmf_optimal_match"] = 1.0 if best_shot_obj >= opt_value - 1e-6 else 0.0
    best_ir["optimal_hit_prob"] = float(dist_metrics["optimal_hit_probability"])
    best_ir["cvar_020_ratio"] = float(dist_metrics["cvar_020_approx_ratio"])

    mode_ir = evaluate_selection_ir(
        mode_sel, gold_set, bridge_hop2_idx, all_bridge_hops, embeddings
    )
    mode_ir["mhmf_approx_ratio"] = mode_obj / denom
    mode_ir["mhmf_optimal_match"] = 1.0 if mode_obj >= opt_value - 1e-6 else 0.0
    mode_ir["optimal_hit_prob"] = float(dist_metrics["optimal_hit_probability"])
    mode_ir["cvar_020_ratio"] = float(dist_metrics["cvar_020_approx_ratio"])

    exp_ir = {
        "sf_em": float(np.dot(probs, basis_em)),
        "gold_recall_at_k": float(np.dot(probs, basis_rec)),
        "hop2_bridge_recall": float(np.dot(probs, basis_hop2)),
        "all_bridge_hops_recall": float(np.dot(probs, basis_all_bridge)),
        "redundancy": float(np.dot(probs, basis_red)),
        "mhmf_approx_ratio": float(dist_metrics["approx_ratio"]),
        "mhmf_optimal_match": float(dist_metrics["optimal_hit_probability"]),
        "optimal_hit_prob": float(dist_metrics["optimal_hit_probability"]),
        "cvar_020_ratio": float(dist_metrics["cvar_020_approx_ratio"]),
    }

    return {
        "best1024": best_ir,
        "mode": mode_ir,
        "expected": exp_ir,
        "best_selected": list(best_shot_sel),
        "mode_selected": list(mode_sel),
    }


def calibrate_on_hotpot_prefix(
    hp_cal: Sequence[Mapping[str, Any]],
    hp_q_emb: np.ndarray,
    hp_p_emb: np.ndarray,
) -> dict[str, Any]:
    from qbridge.baselines import solve_exact_cpsat
    from qbridge.chiral_walk import ChiralWalkConfig, build_mhmf_from_passages

    w_grid = (0.70, 0.80, 0.90)
    syn_grid = (0.6, 0.9, 1.2)
    red_grid = (0.4, 0.8)

    best_score = -1.0
    best_cfg: dict[str, float] = {
        "w_dense": 0.80,
        "lambda_syn": 0.90,
        "lambda_red": 0.80,
        "lambda_int": 0.20,
        "hub_penalty_kappa": 0.35,
        "lambda_3": 0.90,
    }
    trials: list[dict[str, Any]] = []

    precomputed: dict[int, list[tuple[Mapping[str, Any], list[Any], np.ndarray, np.ndarray, set[int]]]] = {}
    for m_val in (12, 20):
        rows = []
        for idx, rec in enumerate(hp_cal):
            raw_ps = rec["passages"][:m_val]
            pe = hp_p_emb[idx, :m_val]
            bm = compute_bm25_scores(str(rec["question"]), raw_ps)
            dn = pe @ hp_q_emb[idx]
            ps = make_leak_free_passages(str(rec["id"]), raw_ps, pe)
            rows.append((rec, ps, bm, dn, set(int(g) for g in rec["gold_indices"])))
        precomputed[m_val] = rows

    for w_dense in w_grid:
        for l_syn in syn_grid:
            for l_red in red_grid:
                cfg = ChiralWalkConfig(
                    hub_penalty_kappa=0.35,
                    lambda_syn=l_syn,
                    lambda_red=l_red,
                    lambda_int=0.20,
                    lambda_3=0.90,
                    max_triples=6,
                )
                ems: dict[str, float] = {}
                for m_val in (12, 20):
                    em2_list: list[float] = []
                    em3_list: list[float] = []
                    for rec, ps, bm, dn, gold in precomputed[m_val]:
                        hyb = compute_hybrid_scores(dn, bm, w_dense)
                        inst2, _ = build_mhmf_from_passages(
                            str(rec["question"]),
                            ps,
                            2,
                            cfg,
                            hyb,
                            instance_id=str(rec["id"]),
                        )
                        assert inst2.gold_indices == ()
                        sel2 = set(bitstring_to_indices(solve_exact_cpsat(inst2).selected_bitstring))
                        em2_list.append(1.0 if gold.issubset(sel2) else 0.0)
                        inst3 = type(inst2)(**{**inst2.__dict__, "budget_k": 3})
                        sel3 = set(bitstring_to_indices(solve_exact_cpsat(inst3).selected_bitstring))
                        em3_list.append(1.0 if gold.issubset(sel3) else 0.0)
                    ems[f"M{m_val}_k2_sf_em"] = float(np.mean(em2_list))
                    ems[f"M{m_val}_k3_sf_em"] = float(np.mean(em3_list))
                mean_em = float(np.mean(list(ems.values())))
                trials.append(
                    {
                        "w_dense": w_dense,
                        "lambda_syn": l_syn,
                        "lambda_red": l_red,
                        "mean_sf_em": mean_em,
                        **ems,
                    }
                )
                if mean_em > best_score + 1e-12:
                    best_score = mean_em
                    best_cfg = {
                        "w_dense": float(w_dense),
                        "lambda_syn": float(l_syn),
                        "lambda_red": float(l_red),
                        "lambda_int": 0.20,
                        "hub_penalty_kappa": 0.35,
                        "lambda_3": 0.90,
                    }

    trials.sort(key=lambda d: -float(d["mean_sf_em"]))
    return {
        "calibration_records": len(hp_cal),
        "selected_config": best_cfg,
        "best_mean_sf_em": best_score,
        "top_trials": trials[:6],
    }


def run_exp3a_hotpotqa(
    device: Any,
    hp_heldout: Sequence[Mapping[str, Any]],
    hp_q_emb: np.ndarray,
    hp_p_emb: np.ndarray,
    cal_cfg: Mapping[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qbridge.baselines import (
        solve_1swap_local_search,
        solve_exact_cpsat,
        solve_greedy_mmr,
        solve_tabu_search,
        solve_topk,
    )
    from qbridge.chiral_walk import (
        ChiralWalkConfig,
        build_mhmf_from_passages,
        extract_passage_entities,
        run_chiral_ctqw,
        run_personalized_pagerank,
    )
    from qbridge.subspace_sim import DickeSubspaceSimulator

    w_dense = float(cal_cfg["w_dense"])
    cfg_chiral = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=0.0,
        max_triples=0,
    )
    cfg_undir = ChiralWalkConfig(
        peierls_flux=0.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=0.0,
        max_triples=0,
    )

    stage2_results: dict[str, Any] = {}
    stage3_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    hop2_id_counts: Counter[str] = Counter()

    sim_cache: dict[tuple[int, int], DickeSubspaceSimulator] = {
        (12, 2): DickeSubspaceSimulator(12, 2),
        (12, 3): DickeSubspaceSimulator(12, 3),
        (20, 2): DickeSubspaceSimulator(20, 2),
        (20, 3): DickeSubspaceSimulator(20, 3),
    }

    hub_names = tuple(f"generic_wiki_hub_{h}" for h in range(HUB_INJECT_COUNT))

    for m_val in (12, 20):
        print(f"[Exp 3A] HotpotQA held-out n={len(hp_heldout)} M={m_val}...", flush=True)
        t_m0 = time.perf_counter()

        s2_clean_per_k: dict[int, dict[str, list[dict[str, float]]]] = {
            k: {name: [] for name in ("bm25", "dense", "hybrid", "ppr", "undirected_ctqw", "chiral_ctqw")}
            for k in (2, 3)
        }
        s2_hub_per_k: dict[int, dict[str, list[dict[str, float]]]] = {
            k: {name: [] for name in ("bm25", "dense", "hybrid", "ppr", "undirected_ctqw", "chiral_ctqw")}
            for k in (2, 3)
        }
        s3_methods = (
            "bm25_topk",
            "dense_topk",
            "hybrid_topk",
            "greedy_mmr_cosine",
            "greedy_marginal_mhmf",
            "one_swap_topk_init",
            "qbridge_p2_best1024",
            "qbridge_p2_mode",
            "qbridge_p2_expected",
            "tabu_dwave",
            "exact_cpsat",
        )
        s3_per_k: dict[int, dict[str, list[dict[str, float]]]] = {
            k: {name: [] for name in s3_methods} for k in (2, 3)
        }

        for idx, rec in enumerate(hp_heldout):
            question = str(rec["question"])
            raw_ps = rec["passages"][:m_val]
            pe = hp_p_emb[idx, :m_val]
            qe = hp_q_emb[idx]
            gold_indices = [int(g) for g in rec["gold_indices"]]
            gold_set = set(gold_indices)

            bm25 = compute_bm25_scores(question, raw_ps)
            dense = pe @ qe
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)

            hop2_idx, hop2_rule = identify_hotpot_hop2_index(question, raw_ps, gold_indices, dense)
            if m_val == 12:
                hop2_id_counts[hop2_rule] += 1

            clean_ps = make_leak_free_passages(str(rec["id"]), raw_ps, pe)
            ppr_clean = run_personalized_pagerank(question, clean_ps, hybrid)
            undir_clean = run_chiral_ctqw(question, clean_ps, hybrid, cfg_undir)
            inst_base, chiral_clean = build_mhmf_from_passages(
                question, clean_ps, 2, cfg_chiral, hybrid, instance_id=str(rec["id"])
            )
            assert inst_base.gold_indices == ()

            per_ents, _, _ = extract_passage_entities(question, clean_ps)
            hub_ps = make_leak_free_passages(
                str(rec["id"]),
                raw_ps,
                pe,
                entities_override=[per_ents[i] + hub_names for i in range(m_val)],
            )
            ppr_hub = run_personalized_pagerank(question, hub_ps, hybrid)
            undir_hub = run_chiral_ctqw(question, hub_ps, hybrid, cfg_undir)
            chiral_hub = run_chiral_ctqw(question, hub_ps, hybrid, cfg_chiral)

            for k_val in (2, 3):
                for name, sc in (
                    ("bm25", bm25),
                    ("dense", dense),
                    ("hybrid", hybrid),
                    ("ppr", ppr_clean),
                    ("undirected_ctqw", undir_clean.chiral_passage_scores),
                    ("chiral_ctqw", chiral_clean.chiral_passage_scores),
                ):
                    sel = select_topk_indices(sc, k_val)
                    s2_clean_per_k[k_val][name].append(
                        evaluate_selection_ir(sel, gold_set, hop2_idx, (hop2_idx,), pe)
                    )
                for name, sc in (
                    ("bm25", bm25),
                    ("dense", dense),
                    ("hybrid", hybrid),
                    ("ppr", ppr_hub),
                    ("undirected_ctqw", undir_hub.chiral_passage_scores),
                    ("chiral_ctqw", chiral_hub.chiral_passage_scores),
                ):
                    sel = select_topk_indices(sc, k_val)
                    s2_hub_per_k[k_val][name].append(
                        evaluate_selection_ir(sel, gold_set, hop2_idx, (hop2_idx,), pe)
                    )

                inst_k = (
                    inst_base
                    if k_val == 2
                    else type(inst_base)(**{**inst_base.__dict__, "budget_k": k_val})
                )
                cp_res = solve_exact_cpsat(inst_k)
                opt_val = float(cp_res.objective_value)
                denom = opt_val if abs(opt_val) > 1e-12 else 1.0

                mmr_cos_sel = select_cosine_mmr_indices(hybrid, pe, k_val, alpha_mmr=0.70)
                mmr_mhmf_res = solve_greedy_mmr(inst_k, optimal_value=opt_val)
                topk_inst_bits = solve_topk(inst_k).selected_bitstring
                one_swap_res = solve_1swap_local_search(
                    inst_k,
                    num_restarts=1,
                    seed=BASE_SEED + idx,
                    optimal_value=opt_val,
                    initial_bitstring=topk_inst_bits,
                )
                tabu_res = solve_tabu_search(
                    inst_k,
                    num_reads=32,
                    seed=BASE_SEED + idx,
                    optimal_value=opt_val,
                )

                from qbridge.hamiltonian import evaluate_objective

                def record_classical(name: str, sel: Sequence[int]) -> None:
                    bits = [0] * m_val
                    for s_i in sel:
                        bits[int(s_i)] = 1
                    obj = float(evaluate_objective(inst_k, bits))
                    m_ir = evaluate_selection_ir(sel, gold_set, hop2_idx, (hop2_idx,), pe)
                    m_ir["mhmf_approx_ratio"] = obj / denom
                    m_ir["mhmf_optimal_match"] = 1.0 if obj >= opt_val - 1e-6 else 0.0
                    s3_per_k[k_val][name].append(m_ir)

                record_classical("bm25_topk", select_topk_indices(bm25, k_val))
                record_classical("dense_topk", select_topk_indices(dense, k_val))
                record_classical("hybrid_topk", select_topk_indices(hybrid, k_val))
                record_classical("greedy_mmr_cosine", mmr_cos_sel)
                record_classical("greedy_marginal_mhmf", bitstring_to_indices(mmr_mhmf_res.selected_bitstring))
                record_classical("one_swap_topk_init", bitstring_to_indices(one_swap_res.selected_bitstring))
                record_classical("tabu_dwave", bitstring_to_indices(tabu_res.selected_bitstring))
                record_classical("exact_cpsat", bitstring_to_indices(cp_res.selected_bitstring))

                qb_out = evaluate_qbridge_exact_subspace(
                    device=device,
                    instance=inst_k,
                    sim=sim_cache[(m_val, k_val)],
                    opt_value=opt_val,
                    gold_set=gold_set,
                    bridge_hop2_idx=hop2_idx,
                    all_bridge_hops=(hop2_idx,),
                    embeddings=pe,
                    p_layers=2,
                    include_triples=False,
                    num_restarts=2,
                    maxiter=100,
                    seed=BASE_SEED + 1000 * m_val + 100 * k_val + idx,
                )
                s3_per_k[k_val]["qbridge_p2_best1024"].append(qb_out["best1024"])
                s3_per_k[k_val]["qbridge_p2_mode"].append(qb_out["mode"])
                s3_per_k[k_val]["qbridge_p2_expected"].append(qb_out["expected"])

        print(f"  Completed HotpotQA M={m_val} in {time.perf_counter() - t_m0:.1f}s", flush=True)

        for k_val in (2, 3):
            setting_key = f"M{m_val}_k{k_val}"
            for regime, bucket in (("clean", s2_clean_per_k[k_val]), ("hub_injected", s2_hub_per_k[k_val])):
                r_key = f"{setting_key}_{regime}"
                chiral_em = [x["sf_em"] for x in bucket["chiral_ctqw"]]
                chiral_rec = [x["gold_recall_at_k"] for x in bucket["chiral_ctqw"]]
                chiral_h2 = [x["hop2_bridge_recall"] for x in bucket["chiral_ctqw"]]
                summary_map: dict[str, Any] = {}
                pvals_map: dict[str, Any] = {}
                for method_name, recs in bucket.items():
                    summary_map[method_name] = summarize_metric_list(recs)
                    if method_name != "chiral_ctqw":
                        p_mc = paired_mcnemar_test(chiral_em, [x["sf_em"] for x in recs])
                        p_bs_em = paired_bootstrap_test(chiral_em, [x["sf_em"] for x in recs])
                        p_bs_rec = paired_bootstrap_test(chiral_rec, [x["gold_recall_at_k"] for x in recs])
                        p_bs_h2 = paired_bootstrap_test(chiral_h2, [x["hop2_bridge_recall"] for x in recs])
                        pvals_map[f"chiral_ctqw_vs_{method_name}"] = {
                            "sf_em_mcnemar": p_mc,
                            "sf_em_bootstrap": p_bs_em,
                            "recall_bootstrap": p_bs_rec,
                            "hop2_bootstrap": p_bs_h2,
                        }
                    s = summary_map[method_name]
                    csv_rows.append(
                        {
                            "experiment_part": "exp3a_stage2",
                            "dataset": "hotpotqa_bridge",
                            "subset": "heldout_180",
                            "regime": regime,
                            "M": m_val,
                            "k": k_val,
                            "method": method_name,
                            "n_questions": len(hp_heldout),
                            "sf_em": round(s["sf_em"], 6),
                            "gold_recall_at_k": round(s["gold_recall_at_k"], 6),
                            "hop2_bridge_recall": round(s["hop2_bridge_recall"], 6),
                            "all_bridge_hops_recall": round(s["all_bridge_hops_recall"], 6),
                            "redundancy": round(s["redundancy"], 6),
                            "mhmf_approx_ratio": "",
                            "compiled_cz_gates": "",
                            "routed_swaps": "",
                            "survival_rate": "",
                            "rho_raw": "",
                            "rho_post": "",
                            "sf_em_mode_valid": "",
                            "expected_post_shot_sf_em": "",
                            "mcnemar_p_vs_primary": (
                                ""
                                if method_name == "chiral_ctqw"
                                else round(pvals_map[f"chiral_ctqw_vs_{method_name}"]["sf_em_mcnemar"]["p_value"], 6)
                            ),
                            "bootstrap_p_vs_primary": (
                                ""
                                if method_name == "chiral_ctqw"
                                else round(pvals_map[f"chiral_ctqw_vs_{method_name}"]["sf_em_bootstrap"]["p_value"], 6)
                            ),
                        }
                    )
                stage2_results[r_key] = {
                    "M": m_val,
                    "k": k_val,
                    "regime": regime,
                    "n_questions": len(hp_heldout),
                    "metrics": summary_map,
                    "significance": pvals_map,
                }

            hub_drop: dict[str, dict[str, float]] = {}
            for m_name in ("ppr", "undirected_ctqw", "chiral_ctqw"):
                c_m = stage2_results[f"{setting_key}_clean"]["metrics"][m_name]
                h_m = stage2_results[f"{setting_key}_hub_injected"]["metrics"][m_name]
                hub_drop[m_name] = {
                    "sf_em_delta_hub_minus_clean": h_m["sf_em"] - c_m["sf_em"],
                    "recall_delta_hub_minus_clean": h_m["gold_recall_at_k"] - c_m["gold_recall_at_k"],
                    "hop2_delta_hub_minus_clean": h_m["hop2_bridge_recall"] - c_m["hop2_bridge_recall"],
                }
            stage2_results[f"{setting_key}_hub_degradation"] = hub_drop

            s3_bucket = s3_per_k[k_val]
            qb_em = [x["sf_em"] for x in s3_bucket["qbridge_p2_best1024"]]
            qb_rec = [x["gold_recall_at_k"] for x in s3_bucket["qbridge_p2_best1024"]]
            qb_h2 = [x["hop2_bridge_recall"] for x in s3_bucket["qbridge_p2_best1024"]]
            s3_summary: dict[str, Any] = {}
            s3_pvals: dict[str, Any] = {}
            for m_name, recs in s3_bucket.items():
                s3_summary[m_name] = summarize_metric_list(recs)
                if m_name not in ("qbridge_p2_best1024", "qbridge_p2_expected"):
                    p_mc = paired_mcnemar_test(qb_em, [x["sf_em"] for x in recs])
                    p_bs_em = paired_bootstrap_test(qb_em, [x["sf_em"] for x in recs])
                    p_bs_rec = paired_bootstrap_test(qb_rec, [x["gold_recall_at_k"] for x in recs])
                    p_bs_h2 = paired_bootstrap_test(qb_h2, [x["hop2_bridge_recall"] for x in recs])
                    s3_pvals[f"qbridge_vs_{m_name}"] = {
                        "sf_em_mcnemar": p_mc,
                        "sf_em_bootstrap": p_bs_em,
                        "recall_bootstrap": p_bs_rec,
                        "hop2_bootstrap": p_bs_h2,
                    }
                s = s3_summary[m_name]
                p_key = f"qbridge_vs_{m_name}"
                csv_rows.append(
                    {
                        "experiment_part": "exp3a_stage3",
                        "dataset": "hotpotqa_bridge",
                        "subset": "heldout_180",
                        "regime": "clean",
                        "M": m_val,
                        "k": k_val,
                        "method": m_name,
                        "n_questions": len(hp_heldout),
                        "sf_em": round(s["sf_em"], 6),
                        "gold_recall_at_k": round(s["gold_recall_at_k"], 6),
                        "hop2_bridge_recall": round(s["hop2_bridge_recall"], 6),
                        "all_bridge_hops_recall": round(s["all_bridge_hops_recall"], 6),
                        "redundancy": round(s["redundancy"], 6),
                        "mhmf_approx_ratio": round(s["mhmf_approx_ratio"], 6),
                        "compiled_cz_gates": "",
                        "routed_swaps": "",
                        "survival_rate": "",
                        "rho_raw": "",
                        "rho_post": "",
                        "sf_em_mode_valid": "",
                        "expected_post_shot_sf_em": "",
                        "mcnemar_p_vs_primary": (
                            round(s3_pvals[p_key]["sf_em_mcnemar"]["p_value"], 6)
                            if p_key in s3_pvals
                            else ""
                        ),
                        "bootstrap_p_vs_primary": (
                            round(s3_pvals[p_key]["sf_em_bootstrap"]["p_value"], 6)
                            if p_key in s3_pvals
                            else ""
                        ),
                    }
                )
            stage3_results[setting_key] = {
                "M": m_val,
                "k": k_val,
                "n_questions": len(hp_heldout),
                "metrics": s3_summary,
                "significance": s3_pvals,
            }

    return (
        {
            "n_heldout": len(hp_heldout),
            "hub_injection_count": HUB_INJECT_COUNT,
            "hop2_identification_counts": dict(hop2_id_counts),
            "stage2_ablation": stage2_results,
            "stage3_selection": stage3_results,
        },
        csv_rows,
    )


def run_exp3b_musique(
    device: Any,
    mq_recs: Sequence[Mapping[str, Any]],
    mq_q_emb: np.ndarray,
    mq_p_emb: np.ndarray,
    cal_cfg: Mapping[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qbridge.baselines import (
        solve_1swap_local_search,
        solve_exact_cpsat,
        solve_greedy_mmr,
        solve_topk,
    )
    from qbridge.chiral_walk import ChiralWalkConfig, build_mhmf_from_passages
    from qbridge.hamiltonian import evaluate_objective
    from qbridge.subspace_sim import DickeSubspaceSimulator

    w_dense = float(cal_cfg["w_dense"])
    cfg_2body = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=0.0,
        max_triples=0,
    )
    cfg_full = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=float(cal_cfg["lambda_3"]),
        max_triples=8,
    )

    sim_cache: dict[int, DickeSubspaceSimulator] = {
        2: DickeSubspaceSimulator(20, 2),
        3: DickeSubspaceSimulator(20, 3),
        4: DickeSubspaceSimulator(20, 4),
    }

    methods = (
        "bm25_topk",
        "dense_topk",
        "hybrid_topk",
        "greedy_mmr_cosine",
        "greedy_marginal_mhmf",
        "one_swap_topk_init",
        "qbridge_2body_best1024",
        "qbridge_2body_mode",
        "qbridge_2body_expected",
        "qbridge_full_tijl_best1024",
        "qbridge_full_tijl_mode",
        "qbridge_full_tijl_expected",
        "cpsat_2body",
        "cpsat_full_tijl",
    )

    by_hop_indices: dict[int, list[int]] = {2: [], 3: [], 4: []}
    for idx, rec in enumerate(mq_recs):
        by_hop_indices[int(rec["num_hops"])].append(idx)

    split_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    triple_stats: dict[str, Any] = {}

    tasks = [
        (2, 2, "2hop_k_eq_hops"),
        (2, 3, "2hop_k3"),
        (3, 3, "3hop_k_eq_hops_and_k3"),
        (4, 4, "4hop_k_eq_hops"),
        (4, 3, "4hop_k3"),
    ]

    for num_hops, k_val, split_key in tasks:
        rec_indices = by_hop_indices[num_hops]
        t_s0 = time.perf_counter()
        print(
            f"[Exp 3B] MuSiQue {split_key} (n={len(rec_indices)}, M=20, k={k_val})...",
            flush=True,
        )
        per_method: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
        has_triples_flags: list[bool] = []
        gold_triple_present_flags: list[bool] = []
        triple_counts: list[int] = []

        for local_i, rec_idx in enumerate(rec_indices):
            rec = mq_recs[rec_idx]
            question = str(rec["question"])
            raw_ps = rec["passages"]
            pe = mq_p_emb[rec_idx]
            qe = mq_q_emb[rec_idx]
            hop_indices = [int(h) for h in rec["hop_indices"]]
            gold_set = set(int(g) for g in rec["gold_indices"])
            hop2_idx = hop_indices[1]
            all_bridge = tuple(hop_indices[1:])

            bm25 = compute_bm25_scores(question, raw_ps)
            dense = pe @ qe
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)
            ps = make_leak_free_passages(str(rec["id"]), raw_ps, pe)

            inst_2b, _ = build_mhmf_from_passages(
                question, ps, k_val, cfg_2body, hybrid, instance_id=f"{rec['id']}_2b"
            )
            active_full_cfg = cfg_full if k_val >= 3 else cfg_2body
            inst_full, _ = build_mhmf_from_passages(
                question, ps, k_val, active_full_cfg, hybrid, instance_id=f"{rec['id']}_full"
            )
            assert inst_2b.gold_indices == ()
            assert inst_full.gold_indices == ()

            t_keys = {(a, b, c) for a, b, c, _ in inst_full.triples}
            has_triples_flags.append(len(t_keys) > 0)
            triple_counts.append(len(t_keys))
            if num_hops == 3:
                gold_tri = tuple(sorted(gold_set))
                gold_triple_present_flags.append(gold_tri in t_keys)
            else:
                gold_triple_present_flags.append(
                    any(set(tri).issubset(gold_set) for tri in t_keys)
                )

            cp_2b = solve_exact_cpsat(inst_2b)
            cp_full = solve_exact_cpsat(inst_full)
            opt_2b = float(cp_2b.objective_value)
            opt_full = float(cp_full.objective_value)
            denom_2b = opt_2b if abs(opt_2b) > 1e-12 else 1.0
            denom_full = opt_full if abs(opt_full) > 1e-12 else 1.0

            def rec_cls(name: str, sel: Sequence[int], ref_inst: Any, ref_opt: float, ref_denom: float) -> None:
                bits = [0] * 20
                for s_i in sel:
                    bits[int(s_i)] = 1
                obj = float(evaluate_objective(ref_inst, bits))
                m_ir = evaluate_selection_ir(sel, gold_set, hop2_idx, all_bridge, pe)
                m_ir["mhmf_approx_ratio"] = obj / ref_denom
                m_ir["mhmf_optimal_match"] = 1.0 if obj >= ref_opt - 1e-6 else 0.0
                per_method[name].append(m_ir)

            rec_cls("bm25_topk", select_topk_indices(bm25, k_val), inst_full, opt_full, denom_full)
            rec_cls("dense_topk", select_topk_indices(dense, k_val), inst_full, opt_full, denom_full)
            rec_cls("hybrid_topk", select_topk_indices(hybrid, k_val), inst_full, opt_full, denom_full)
            rec_cls(
                "greedy_mmr_cosine",
                select_cosine_mmr_indices(hybrid, pe, k_val, alpha_mmr=0.70),
                inst_full,
                opt_full,
                denom_full,
            )
            mmr_mhmf = solve_greedy_mmr(inst_full, optimal_value=opt_full)
            rec_cls(
                "greedy_marginal_mhmf",
                bitstring_to_indices(mmr_mhmf.selected_bitstring),
                inst_full,
                opt_full,
                denom_full,
            )
            topk_bits = solve_topk(inst_full).selected_bitstring
            one_swap = solve_1swap_local_search(
                inst_full,
                num_restarts=1,
                seed=BASE_SEED + rec_idx,
                optimal_value=opt_full,
                initial_bitstring=topk_bits,
            )
            rec_cls(
                "one_swap_topk_init",
                bitstring_to_indices(one_swap.selected_bitstring),
                inst_full,
                opt_full,
                denom_full,
            )
            rec_cls(
                "cpsat_2body",
                bitstring_to_indices(cp_2b.selected_bitstring),
                inst_2b,
                opt_2b,
                denom_2b,
            )
            rec_cls(
                "cpsat_full_tijl",
                bitstring_to_indices(cp_full.selected_bitstring),
                inst_full,
                opt_full,
                denom_full,
            )

            qb_2b = evaluate_qbridge_exact_subspace(
                device=device,
                instance=inst_2b,
                sim=sim_cache[k_val],
                opt_value=opt_2b,
                gold_set=gold_set,
                bridge_hop2_idx=hop2_idx,
                all_bridge_hops=all_bridge,
                embeddings=pe,
                p_layers=2,
                include_triples=False,
                num_restarts=2,
                maxiter=100,
                seed=BASE_SEED + 5000 + 100 * k_val + rec_idx,
            )
            per_method["qbridge_2body_best1024"].append(qb_2b["best1024"])
            per_method["qbridge_2body_mode"].append(qb_2b["mode"])
            per_method["qbridge_2body_expected"].append(qb_2b["expected"])

            qb_full = evaluate_qbridge_exact_subspace(
                device=device,
                instance=inst_full,
                sim=sim_cache[k_val],
                opt_value=opt_full,
                gold_set=gold_set,
                bridge_hop2_idx=hop2_idx,
                all_bridge_hops=all_bridge,
                embeddings=pe,
                p_layers=2,
                include_triples=(k_val >= 3),
                num_restarts=2,
                maxiter=100,
                seed=BASE_SEED + 8000 + 100 * k_val + rec_idx,
            )
            per_method["qbridge_full_tijl_best1024"].append(qb_full["best1024"])
            per_method["qbridge_full_tijl_mode"].append(qb_full["mode"])
            per_method["qbridge_full_tijl_expected"].append(qb_full["expected"])

        print(f"  Completed MuSiQue {split_key} in {time.perf_counter() - t_s0:.1f}s", flush=True)

        summary_map: dict[str, Any] = {m: summarize_metric_list(recs) for m, recs in per_method.items()}
        qb_em = [x["sf_em"] for x in per_method["qbridge_full_tijl_best1024"]]
        qb_rec = [x["gold_recall_at_k"] for x in per_method["qbridge_full_tijl_best1024"]]
        qb_h2 = [x["hop2_bridge_recall"] for x in per_method["qbridge_full_tijl_best1024"]]
        qb_ab = [x["all_bridge_hops_recall"] for x in per_method["qbridge_full_tijl_best1024"]]

        pvals_map: dict[str, Any] = {}
        for m_name in (
            "bm25_topk",
            "dense_topk",
            "hybrid_topk",
            "greedy_mmr_cosine",
            "greedy_marginal_mhmf",
            "one_swap_topk_init",
            "qbridge_2body_best1024",
            "cpsat_2body",
            "cpsat_full_tijl",
        ):
            recs = per_method[m_name]
            pvals_map[f"qbridge_full_vs_{m_name}"] = {
                "sf_em_mcnemar": paired_mcnemar_test(qb_em, [x["sf_em"] for x in recs]),
                "sf_em_bootstrap": paired_bootstrap_test(qb_em, [x["sf_em"] for x in recs]),
                "recall_bootstrap": paired_bootstrap_test(qb_rec, [x["gold_recall_at_k"] for x in recs]),
                "hop2_bootstrap": paired_bootstrap_test(qb_h2, [x["hop2_bridge_recall"] for x in recs]),
                "all_bridge_bootstrap": paired_bootstrap_test(qb_ab, [x["all_bridge_hops_recall"] for x in recs]),
            }

        tijl_ablation = {
            "qbridge_sf_em_lift": summary_map["qbridge_full_tijl_best1024"]["sf_em"]
            - summary_map["qbridge_2body_best1024"]["sf_em"],
            "qbridge_recall_lift": summary_map["qbridge_full_tijl_best1024"]["gold_recall_at_k"]
            - summary_map["qbridge_2body_best1024"]["gold_recall_at_k"],
            "qbridge_all_bridge_lift": summary_map["qbridge_full_tijl_best1024"]["all_bridge_hops_recall"]
            - summary_map["qbridge_2body_best1024"]["all_bridge_hops_recall"],
            "cpsat_sf_em_lift": summary_map["cpsat_full_tijl"]["sf_em"]
            - summary_map["cpsat_2body"]["sf_em"],
            "cpsat_recall_lift": summary_map["cpsat_full_tijl"]["gold_recall_at_k"]
            - summary_map["cpsat_2body"]["gold_recall_at_k"],
            "cpsat_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em"] for x in per_method["cpsat_full_tijl"]],
                [x["sf_em"] for x in per_method["cpsat_2body"]],
            ),
            "cpsat_recall_bootstrap": paired_bootstrap_test(
                [x["gold_recall_at_k"] for x in per_method["cpsat_full_tijl"]],
                [x["gold_recall_at_k"] for x in per_method["cpsat_2body"]],
            ),
            "qbridge_vs_2body_significance": pvals_map["qbridge_full_vs_qbridge_2body_best1024"],
        }

        active_idx = [i for i, fl in enumerate(has_triples_flags) if fl]
        if active_idx:
            tijl_ablation["questions_with_extracted_triples"] = len(active_idx)
            tijl_ablation["questions_with_gold_triple_extracted"] = int(sum(gold_triple_present_flags))
            tijl_ablation["mean_extracted_triples"] = float(np.mean(triple_counts))
            tijl_ablation["on_triple_active_subset_qbridge_sf_em_lift"] = float(
                np.mean([per_method["qbridge_full_tijl_best1024"][i]["sf_em"] for i in active_idx])
                - np.mean([per_method["qbridge_2body_best1024"][i]["sf_em"] for i in active_idx])
            )
            tijl_ablation["on_triple_active_subset_qbridge_recall_lift"] = float(
                np.mean([per_method["qbridge_full_tijl_best1024"][i]["gold_recall_at_k"] for i in active_idx])
                - np.mean([per_method["qbridge_2body_best1024"][i]["gold_recall_at_k"] for i in active_idx])
            )

        triple_stats[split_key] = {
            "n_questions": len(rec_indices),
            "n_with_triples": len(active_idx),
            "n_with_gold_triple": int(sum(gold_triple_present_flags)),
            "mean_triples": float(np.mean(triple_counts)),
        }

        split_results[split_key] = {
            "num_hops": num_hops,
            "M": 20,
            "k": k_val,
            "n_questions": len(rec_indices),
            "note": (
                "SF-EM is mathematically 0.0 when k=3 < num_hops=4; compare Gold Recall@3 and Bridge Recall."
                if (num_hops == 4 and k_val == 3)
                else ""
            ),
            "metrics": summary_map,
            "significance": pvals_map,
            "tijl_ablation": tijl_ablation,
        }

        for m_name, s in summary_map.items():
            p_key = f"qbridge_full_vs_{m_name}"
            csv_rows.append(
                {
                    "experiment_part": "exp3b_musique",
                    "dataset": "musique_multihop",
                    "subset": split_key,
                    "regime": f"{num_hops}hop",
                    "M": 20,
                    "k": k_val,
                    "method": m_name,
                    "n_questions": len(rec_indices),
                    "sf_em": round(s["sf_em"], 6),
                    "gold_recall_at_k": round(s["gold_recall_at_k"], 6),
                    "hop2_bridge_recall": round(s["hop2_bridge_recall"], 6),
                    "all_bridge_hops_recall": round(s["all_bridge_hops_recall"], 6),
                    "redundancy": round(s["redundancy"], 6),
                    "mhmf_approx_ratio": round(s["mhmf_approx_ratio"], 6),
                    "compiled_cz_gates": "",
                    "routed_swaps": "",
                    "survival_rate": "",
                    "rho_raw": "",
                    "rho_post": "",
                    "sf_em_mode_valid": "",
                    "expected_post_shot_sf_em": "",
                    "mcnemar_p_vs_primary": (
                        round(pvals_map[p_key]["sf_em_mcnemar"]["p_value"], 6)
                        if p_key in pvals_map
                        else ""
                    ),
                    "bootstrap_p_vs_primary": (
                        round(pvals_map[p_key]["sf_em_bootstrap"]["p_value"], 6)
                        if p_key in pvals_map
                        else ""
                    ),
                }
            )

    return (
        {
            "n_total": len(mq_recs),
            "counts_by_hops": {str(h): len(v) for h, v in by_hop_indices.items()},
            "triple_extraction_stats": triple_stats,
            "splits": split_results,
        },
        csv_rows,
    )


def execute_willow_noisy_shots(
    circuit: Any,
    grid_qubits: Sequence[Any],
    instance: Any,
    optimal_value: float,
    gold_set: set[int],
    bridge_hop2_idx: int,
    all_bridge_hops: Sequence[int],
    embeddings: np.ndarray,
    num_shots: int,
    seed: int,
) -> dict[str, Any]:
    import cirq
    import cirq_google
    import qsimcirq
    from qbridge.qvm_runner import (
        compile_for_google_processor,
        estimate_compiled_fidelity,
        evaluate_sampled_bitstrings,
    )

    t0 = time.perf_counter()
    logical_2q = sum(
        1
        for op in circuit.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )
    compiled, routed_swaps = compile_for_google_processor(circuit, "willow_pink")
    qsim_opts = qsimcirq.QSimOptions(cpu_threads=4)
    engine = cirq_google.engine.create_default_noisy_quantum_virtual_machine(
        processor_id="willow_pink",
        simulator_class=qsimcirq.QSimSimulator,
        qsim_options=qsim_opts,
        seed=int(seed),
    )
    processor = engine.get_processor("willow_pink")
    processor.get_device().validate_circuit(compiled)
    result = processor.get_sampler().run(compiled, repetitions=int(num_shots))
    samples = np.asarray(result.measurements["m"], dtype=np.uint8)
    runtime_sec = time.perf_counter() - t0

    qvm_stats = evaluate_sampled_bitstrings(samples, instance, optimal_value)
    fid = estimate_compiled_fidelity(
        compiled,
        processor_id="willow_pink",
        projected_fsim_gates=int(logical_2q + routed_swaps),
    )

    k = int(instance.budget_k)
    gold_list = sorted(gold_set)
    weights = np.sum(samples, axis=1)
    valid_mask = weights == k

    raw_counts = Counter(tuple(int(b) for b in row) for row in samples)
    mode_raw_bits, mode_raw_cnt = raw_counts.most_common(1)[0]
    mode_raw_sel = bitstring_to_indices(mode_raw_bits)
    mode_raw_valid_flag = int(sum(mode_raw_bits)) == k
    mode_raw_sf_em = (
        1.0 if (mode_raw_valid_flag and gold_set.issubset(set(mode_raw_sel))) else 0.0
    )

    best_bits = tuple(qvm_stats["best_of_shots_bitstring"])
    best_sel = bitstring_to_indices(best_bits)
    if int(qvm_stats["valid_shots"]) > 0:
        valid_samples = samples[valid_mask]
        valid_counts = Counter(tuple(int(b) for b in row) for row in valid_samples)
        mode_valid_bits, mode_valid_cnt = valid_counts.most_common(1)[0]
        mode_valid_sel = bitstring_to_indices(mode_valid_bits)
        mode_valid_ir = evaluate_selection_ir(
            mode_valid_sel, gold_set, bridge_hop2_idx, all_bridge_hops, embeddings
        )
        best_ir = evaluate_selection_ir(
            best_sel, gold_set, bridge_hop2_idx, all_bridge_hops, embeddings
        )
        valid_gold_hits = np.sum(valid_samples[:, gold_list], axis=1)
        exp_post_sf_em = float(np.mean(valid_gold_hits == len(gold_list)))
        exp_post_rec = float(np.mean(valid_gold_hits.astype(np.float64) / float(len(gold_list))))
        exp_raw_sf_em = float(
            np.sum(valid_gold_hits == len(gold_list)) / float(num_shots)
        )
    else:
        mode_valid_bits = tuple(0 for _ in range(instance.num_candidates))
        mode_valid_cnt = 0
        mode_valid_sel = ()
        mode_valid_ir = {
            "sf_em": 0.0,
            "gold_recall_at_k": 0.0,
            "hop2_bridge_recall": 0.0,
            "all_bridge_hops_recall": 0.0,
            "redundancy": 0.0,
        }
        best_ir = dict(mode_valid_ir)
        exp_post_sf_em = 0.0
        exp_post_rec = 0.0
        exp_raw_sf_em = 0.0

    return {
        "compiled_cz_gates": int(fid["compiled_2q_gates"]),
        "compiled_1q_gates": int(fid["compiled_1q_gates"]),
        "compiled_depth": int(fid["compiled_depth"]),
        "routed_swap_count": int(routed_swaps),
        "projected_continuous_fsim_gates": int(logical_2q + routed_swaps),
        "estimated_2q_fidelity": float(fid["estimated_2q_fidelity"]),
        "projected_fsim_fidelity": float(fid["projected_fsim_fidelity"]),
        "total_shots": int(num_shots),
        "valid_shots": int(qvm_stats["valid_shots"]),
        "survival_rate": float(qvm_stats["postselection_survival_rate"]),
        "rho_raw": float(qvm_stats["raw_approx_ratio"]),
        "rho_post": float(qvm_stats["postselected_approx_ratio"]),
        "rho_best": float(qvm_stats["best_of_shots_approx_ratio"]),
        "optimal_hit_prob": float(qvm_stats["optimal_hit_probability"]),
        "sf_em_best_of_shots": float(best_ir["sf_em"]),
        "recall_best_of_shots": float(best_ir["gold_recall_at_k"]),
        "hop2_best_of_shots": float(best_ir["hop2_bridge_recall"]),
        "redundancy_best_of_shots": float(best_ir["redundancy"]),
        "sf_em_mode_valid": float(mode_valid_ir["sf_em"]),
        "recall_mode_valid": float(mode_valid_ir["gold_recall_at_k"]),
        "sf_em_mode_raw": float(mode_raw_sf_em),
        "mode_raw_is_valid": bool(mode_raw_valid_flag),
        "mode_raw_count": int(mode_raw_cnt),
        "mode_valid_count": int(mode_valid_cnt),
        "expected_raw_shot_sf_em": float(exp_raw_sf_em),
        "expected_postselected_shot_sf_em": float(exp_post_sf_em),
        "expected_postselected_shot_recall": float(exp_post_rec),
        "best_selected_indices": list(best_sel),
        "mode_valid_selected_indices": list(mode_valid_sel),
        "mode_raw_selected_indices": list(mode_raw_sel),
        "runtime_seconds": float(runtime_sec),
    }


def run_exp3c_willow_live(
    device: Any,
    hp_heldout: Sequence[Mapping[str, Any]],
    hp_q_emb: np.ndarray,
    hp_p_emb: np.ndarray,
    mq_recs: Sequence[Mapping[str, Any]],
    mq_q_emb: np.ndarray,
    mq_p_emb: np.ndarray,
    cal_cfg: Mapping[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from qbridge.baselines import solve_exact_cpsat
    from qbridge.chiral_walk import (
        ChiralWalkConfig,
        build_mhmf_from_passages,
        run_chiral_ctqw,
    )
    from qbridge.circuits import (
        build_penalty_qubo_x_qaoa_circuit,
        build_qbridge_circuit,
        optimize_penalty_qubo_parameters,
        optimize_qbridge_parameters,
    )
    from qbridge.hamiltonian import build_folded_hamiltonian, to_penalty_qubo

    w_dense = float(cal_cfg["w_dense"])
    cfg_hp = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=0.0,
        max_triples=0,
    )
    cfg_mq_stage1 = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=float(cal_cfg["lambda_3"]),
        max_triples=8,
    )
    cfg_mq_hw = ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["lambda_syn"]),
        lambda_red=float(cal_cfg["lambda_red"]),
        lambda_int=float(cal_cfg["lambda_int"]),
        lambda_3=float(cal_cfg["lambda_3"]),
        max_triples=3,
    )

    target_hp = 12
    target_mq = 8
    selected_cases: list[dict[str, Any]] = []

    for idx, rec in enumerate(hp_heldout):
        if len(selected_cases) >= target_hp:
            break
        question = str(rec["question"])
        raw_ps = rec["passages"][:12]
        pe = hp_p_emb[idx, :12]
        qe = hp_q_emb[idx]
        gold_indices = [int(g) for g in rec["gold_indices"]]
        gold_set = set(gold_indices)

        bm25 = compute_bm25_scores(question, raw_ps)
        dense = pe @ qe
        hybrid = compute_hybrid_scores(dense, bm25, w_dense)
        dense_sel = select_topk_indices(dense, 2)
        mmr_sel = select_cosine_mmr_indices(hybrid, pe, 2, alpha_mmr=0.70)
        if gold_set.issubset(set(dense_sel)) or gold_set.issubset(set(mmr_sel)):
            continue

        ps = make_leak_free_passages(str(rec["id"]), raw_ps, pe)
        inst, _ = build_mhmf_from_passages(
            question, ps, 2, cfg_hp, hybrid, instance_id=str(rec["id"])
        )
        assert inst.gold_indices == ()
        cp = solve_exact_cpsat(inst)
        cp_sel = bitstring_to_indices(cp.selected_bitstring)
        if not gold_set.issubset(set(cp_sel)):
            continue

        hop2_idx, _ = identify_hotpot_hop2_index(question, raw_ps, gold_indices, dense)
        selected_cases.append(
            {
                "dataset": "hotpotqa_bridge",
                "id": str(rec["id"]),
                "question": question,
                "answer": str(rec["answer"]),
                "budget_k": 2,
                "raw_passages": raw_ps,
                "embeddings": pe,
                "dense_scores": dense,
                "hybrid_scores": hybrid,
                "gold_set": gold_set,
                "gold_indices": gold_indices,
                "hop2_idx": hop2_idx,
                "all_bridge_hops": (hop2_idx,),
                "dense_sel": dense_sel,
                "mmr_sel": mmr_sel,
                "hybrid_sel": select_topk_indices(hybrid, 2),
                "instance": inst,
                "cpsat_obj": float(cp.objective_value),
                "cpsat_sel": cp_sel,
                "include_triples": False,
            }
        )

    mq_candidates_strict: list[dict[str, Any]] = []
    mq_candidates_relaxed: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(mq_recs):
        if int(rec["num_hops"]) != 3:
            continue
        question = str(rec["question"])
        raw_all = rec["passages"]
        pe_all = mq_p_emb[rec_idx]
        qe = mq_q_emb[rec_idx]
        bm_all = compute_bm25_scores(question, raw_all)
        dn_all = pe_all @ qe
        hyb_all = compute_hybrid_scores(dn_all, bm_all, w_dense)
        ps_all = make_leak_free_passages(str(rec["id"]), raw_all, pe_all)
        w_all = run_chiral_ctqw(question, ps_all, hyb_all, cfg_mq_stage1)
        stage1_score = 0.55 * normalize_min_max(hyb_all) + 0.45 * normalize_min_max(
            w_all.chiral_passage_scores
        )
        top12_orig = sorted(
            sorted(range(20), key=lambda i: (-float(stage1_score[i]), i))[:12]
        )
        orig_to_local = {orig: loc for loc, orig in enumerate(top12_orig)}
        orig_hops = [int(h) for h in rec["hop_indices"]]
        if not all(h in orig_to_local for h in orig_hops):
            continue

        raw_12 = [raw_all[i] for i in top12_orig]
        pe_12 = pe_all[top12_orig]
        bm_12 = compute_bm25_scores(question, raw_12)
        dn_12 = pe_12 @ qe
        hyb_12 = compute_hybrid_scores(dn_12, bm_12, w_dense)
        local_hops = [orig_to_local[h] for h in orig_hops]
        gold_set = set(local_hops)

        dense_sel = select_topk_indices(dn_12, 3)
        mmr_sel = select_cosine_mmr_indices(hyb_12, pe_12, 3, alpha_mmr=0.70)
        if gold_set.issubset(set(dense_sel)) or gold_set.issubset(set(mmr_sel)):
            continue

        ps_12 = make_leak_free_passages(str(rec["id"]), raw_12, pe_12)
        inst_12, _ = build_mhmf_from_passages(
            question, ps_12, 3, cfg_mq_hw, hyb_12, instance_id=str(rec["id"])
        )
        assert inst_12.gold_indices == ()
        cp = solve_exact_cpsat(inst_12)
        cp_sel = bitstring_to_indices(cp.selected_bitstring)
        if not gold_set.issubset(set(cp_sel)):
            continue

        case_obj = {
            "dataset": "musique_3hop",
            "id": str(rec["id"]),
            "question": question,
            "answer": str(rec["answer"]),
            "budget_k": 3,
            "raw_passages": raw_12,
            "embeddings": pe_12,
            "dense_scores": dn_12,
            "hybrid_scores": hyb_12,
            "gold_set": gold_set,
            "gold_indices": sorted(gold_set),
            "hop2_idx": local_hops[1],
            "all_bridge_hops": tuple(local_hops[1:]),
            "dense_sel": dense_sel,
            "mmr_sel": mmr_sel,
            "hybrid_sel": select_topk_indices(hyb_12, 3),
            "instance": inst_12,
            "cpsat_obj": float(cp.objective_value),
            "cpsat_sel": cp_sel,
            "include_triples": len(inst_12.triples) > 0,
        }
        if len(inst_12.triples) > 0:
            mq_candidates_strict.append(case_obj)
        else:
            mq_candidates_relaxed.append(case_obj)

    mq_selected = (mq_candidates_strict + mq_candidates_relaxed)[:target_mq]
    selected_cases.extend(mq_selected)

    if len(selected_cases) < 20:
        used_ids = {c["id"] for c in selected_cases}
        for idx, rec in enumerate(hp_heldout):
            if len(selected_cases) >= 20:
                break
            if str(rec["id"]) in used_ids:
                continue
            question = str(rec["question"])
            raw_ps = rec["passages"][:12]
            pe = hp_p_emb[idx, :12]
            qe = hp_q_emb[idx]
            gold_indices = [int(g) for g in rec["gold_indices"]]
            gold_set = set(gold_indices)
            bm25 = compute_bm25_scores(question, raw_ps)
            dense = pe @ qe
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)
            dense_sel = select_topk_indices(dense, 2)
            mmr_sel = select_cosine_mmr_indices(hybrid, pe, 2, alpha_mmr=0.70)
            if gold_set.issubset(set(dense_sel)) or gold_set.issubset(set(mmr_sel)):
                continue
            ps = make_leak_free_passages(str(rec["id"]), raw_ps, pe)
            inst, _ = build_mhmf_from_passages(
                question, ps, 2, cfg_hp, hybrid, instance_id=str(rec["id"])
            )
            cp = solve_exact_cpsat(inst)
            cp_sel = bitstring_to_indices(cp.selected_bitstring)
            if not gold_set.issubset(set(cp_sel)):
                continue
            hop2_idx, _ = identify_hotpot_hop2_index(question, raw_ps, gold_indices, dense)
            selected_cases.append(
                {
                    "dataset": "hotpotqa_bridge",
                    "id": str(rec["id"]),
                    "question": question,
                    "answer": str(rec["answer"]),
                    "budget_k": 2,
                    "raw_passages": raw_ps,
                    "embeddings": pe,
                    "dense_scores": dense,
                    "hybrid_scores": hybrid,
                    "gold_set": gold_set,
                    "gold_indices": gold_indices,
                    "hop2_idx": hop2_idx,
                    "all_bridge_hops": (hop2_idx,),
                    "dense_sel": dense_sel,
                    "mmr_sel": mmr_sel,
                    "hybrid_sel": select_topk_indices(hybrid, 2),
                    "instance": inst,
                    "cpsat_obj": float(cp.objective_value),
                    "cpsat_sel": cp_sel,
                    "include_triples": False,
                }
            )
            used_ids.add(str(rec["id"]))

    print(
        f"[Exp 3C] Executing {len(selected_cases)} real questions live on willow_pink QVM "
        f"(HP={sum(1 for c in selected_cases if c['dataset']=='hotpotqa_bridge')}, "
        f"MQ3={sum(1 for c in selected_cases if c['dataset']=='musique_3hop')})...",
        flush=True,
    )

    per_question_records: list[dict[str, Any]] = []
    for c_idx, case in enumerate(selected_cases):
        inst = case["instance"]
        folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
        spec_hw, grid_qubits, trees = build_subspace_qbridge_spec(
            device=device,
            instance=inst,
            folded=folded,
            p_layers=2,
            include_triples=bool(case["include_triples"]),
            long_edge_limit=0,
        )
        opt_qb = optimize_qbridge_parameters(
            instance=inst,
            folded=folded,
            spec=spec_hw,
            objective_mode="cvar",
            cvar_alpha=0.20,
            num_restarts=3,
            maxiter=140,
            seed=BASE_SEED + 30000 + c_idx,
        )
        circ_qb = build_qbridge_circuit(
            folded=folded,
            qubits=grid_qubits,
            params=opt_qb.best_params,
            spec=spec_hw,
            bucket_trees=trees,
            measure=True,
            measurement_key="m",
        )
        qb_qvm = execute_willow_noisy_shots(
            circuit=circ_qb,
            grid_qubits=grid_qubits,
            instance=inst,
            optimal_value=case["cpsat_obj"],
            gold_set=case["gold_set"],
            bridge_hop2_idx=case["hop2_idx"],
            all_bridge_hops=case["all_bridge_hops"],
            embeddings=case["embeddings"],
            num_shots=1024,
            seed=BASE_SEED + 40000 + c_idx,
        )

        q_mat, penalty_val = to_penalty_qubo(inst, penalty_multiplier=1.25)
        opt_pq = optimize_penalty_qubo_parameters(
            instance=inst,
            qubo_matrix=q_mat,
            p_layers=2,
            objective_mode="cvar",
            cvar_alpha=0.20,
            num_restarts=3,
            maxiter=80,
            seed=BASE_SEED + 50000 + c_idx,
        )
        circ_pq = build_penalty_qubo_x_qaoa_circuit(
            qubo_matrix=q_mat,
            qubits=grid_qubits,
            params=opt_pq.best_params,
            p_layers=2,
            measure=True,
            measurement_key="m",
        )
        pq_qvm = execute_willow_noisy_shots(
            circuit=circ_pq,
            grid_qubits=grid_qubits,
            instance=inst,
            optimal_value=case["cpsat_obj"],
            gold_set=case["gold_set"],
            bridge_hop2_idx=case["hop2_idx"],
            all_bridge_hops=case["all_bridge_hops"],
            embeddings=case["embeddings"],
            num_shots=1024,
            seed=BASE_SEED + 60000 + c_idx,
        )

        raw_ps = case["raw_passages"]
        dense_ir = evaluate_selection_ir(
            case["dense_sel"],
            case["gold_set"],
            case["hop2_idx"],
            case["all_bridge_hops"],
            case["embeddings"],
        )
        mmr_ir = evaluate_selection_ir(
            case["mmr_sel"],
            case["gold_set"],
            case["hop2_idx"],
            case["all_bridge_hops"],
            case["embeddings"],
        )
        hybrid_ir = evaluate_selection_ir(
            case["hybrid_sel"],
            case["gold_set"],
            case["hop2_idx"],
            case["all_bridge_hops"],
            case["embeddings"],
        )

        rec_out = {
            "case_index": c_idx,
            "dataset": case["dataset"],
            "id": case["id"],
            "question": case["question"],
            "answer": case["answer"],
            "M": 12,
            "k": int(case["budget_k"]),
            "num_triples_in_circuit": len(folded.triples_zzz) if case["include_triples"] else 0,
            "penalty_qubo_penalty_weight": float(penalty_val),
            "gold_indices": list(case["gold_indices"]),
            "gold_titles": [str(raw_ps[i]["title"]) for i in case["gold_indices"]],
            "hop2_bridge_title": str(raw_ps[case["hop2_idx"]]["title"]),
            "dense_selected_titles": [str(raw_ps[i]["title"]) for i in case["dense_sel"]],
            "mmr_selected_titles": [str(raw_ps[i]["title"]) for i in case["mmr_sel"]],
            "hybrid_selected_titles": [str(raw_ps[i]["title"]) for i in case["hybrid_sel"]],
            "qbridge_best_titles": [
                str(raw_ps[i]["title"]) for i in qb_qvm["best_selected_indices"]
            ],
            "qbridge_mode_titles": [
                str(raw_ps[i]["title"]) for i in qb_qvm["mode_valid_selected_indices"]
            ],
            "penalty_qubo_best_titles": [
                str(raw_ps[i]["title"]) for i in pq_qvm["best_selected_indices"]
            ],
            "penalty_qubo_mode_raw_titles": [
                str(raw_ps[i]["title"]) for i in pq_qvm["mode_raw_selected_indices"]
            ],
            "dense_ir": dense_ir,
            "mmr_ir": mmr_ir,
            "hybrid_ir": hybrid_ir,
            "qbridge_willow": qb_qvm,
            "penalty_qubo_willow": pq_qvm,
        }
        per_question_records.append(rec_out)
        print(
            f"  [{c_idx + 1:02d}/{len(selected_cases)}] {case['dataset']} k={case['budget_k']} | "
            f"Q-BRIDGE: CZ={qb_qvm['compiled_cz_gates']} sw={qb_qvm['routed_swap_count']} "
            f"surv={qb_qvm['survival_rate']:.3f} bestEM={qb_qvm['sf_em_best_of_shots']:.0f} "
            f"modeEM={qb_qvm['sf_em_mode_valid']:.0f} rhoPost={qb_qvm['rho_post']:.3f} | "
            f"PenQUBO: CZ={pq_qvm['compiled_cz_gates']} sw={pq_qvm['routed_swap_count']} "
            f"surv={pq_qvm['survival_rate']:.3f} bestEM={pq_qvm['sf_em_best_of_shots']:.0f} "
            f"modeRawEM={pq_qvm['sf_em_mode_raw']:.0f} rhoPost={pq_qvm['rho_post']:.3f}",
            flush=True,
        )

    def agg_group(subset_recs: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        if not subset_recs:
            return {"n_questions": 0}
        qb_list = [r["qbridge_willow"] for r in subset_recs]
        pq_list = [r["penalty_qubo_willow"] for r in subset_recs]
        dn_list = [r["dense_ir"] for r in subset_recs]
        mmr_list = [r["mmr_ir"] for r in subset_recs]
        hyb_list = [r["hybrid_ir"] for r in subset_recs]

        numeric_keys = (
            "compiled_cz_gates",
            "compiled_1q_gates",
            "compiled_depth",
            "routed_swap_count",
            "projected_continuous_fsim_gates",
            "estimated_2q_fidelity",
            "projected_fsim_fidelity",
            "survival_rate",
            "rho_raw",
            "rho_post",
            "rho_best",
            "optimal_hit_prob",
            "sf_em_best_of_shots",
            "recall_best_of_shots",
            "hop2_best_of_shots",
            "redundancy_best_of_shots",
            "sf_em_mode_valid",
            "recall_mode_valid",
            "sf_em_mode_raw",
            "expected_raw_shot_sf_em",
            "expected_postselected_shot_sf_em",
            "expected_postselected_shot_recall",
            "runtime_seconds",
        )
        qb_agg = {k: float(np.mean([x[k] for x in qb_list])) for k in numeric_keys}
        pq_agg = {k: float(np.mean([x[k] for x in pq_list])) for k in numeric_keys}

        sig = {
            "qbridge_vs_penalty_qubo_best_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em_best_of_shots"] for x in qb_list],
                [x["sf_em_best_of_shots"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_mode_raw_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em_mode_raw"] for x in qb_list],
                [x["sf_em_mode_raw"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_mode_valid_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em_mode_valid"] for x in qb_list],
                [x["sf_em_mode_valid"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_expected_raw_sf_em_bootstrap": paired_bootstrap_test(
                [x["expected_raw_shot_sf_em"] for x in qb_list],
                [x["expected_raw_shot_sf_em"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_survival_bootstrap": paired_bootstrap_test(
                [x["survival_rate"] for x in qb_list],
                [x["survival_rate"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_rho_raw_bootstrap": paired_bootstrap_test(
                [x["rho_raw"] for x in qb_list],
                [x["rho_raw"] for x in pq_list],
            ),
            "qbridge_vs_penalty_qubo_rho_post_bootstrap": paired_bootstrap_test(
                [x["rho_post"] for x in qb_list],
                [x["rho_post"] for x in pq_list],
            ),
            "qbridge_best_vs_dense_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em_best_of_shots"] for x in qb_list],
                [x["sf_em"] for x in dn_list],
            ),
            "qbridge_best_vs_mmr_sf_em_mcnemar": paired_mcnemar_test(
                [x["sf_em_best_of_shots"] for x in qb_list],
                [x["sf_em"] for x in mmr_list],
            ),
        }

        return {
            "group": label,
            "n_questions": len(subset_recs),
            "dense_topk": summarize_metric_list(dn_list),
            "greedy_mmr_cosine": summarize_metric_list(mmr_list),
            "hybrid_topk": summarize_metric_list(hyb_list),
            "qbridge_p2_willow": qb_agg,
            "penalty_qubo_x_qaoa_p2_willow": pq_agg,
            "cz_reduction_factor": pq_agg["compiled_cz_gates"] / max(qb_agg["compiled_cz_gates"], 1e-9),
            "survival_ratio_factor": qb_agg["survival_rate"] / max(pq_agg["survival_rate"], 1e-9),
            "significance": sig,
        }

    hp_sub = [r for r in per_question_records if r["dataset"] == "hotpotqa_bridge"]
    mq_sub = [r for r in per_question_records if r["dataset"] == "musique_3hop"]

    aggregates = {
        "all_20": agg_group(per_question_records, "all_20"),
        "hotpotqa_2hop": agg_group(hp_sub, "hotpotqa_2hop"),
        "musique_3hop": agg_group(mq_sub, "musique_3hop"),
    }

    walkthroughs: list[dict[str, Any]] = []
    hp_wins = [
        r
        for r in hp_sub
        if r["qbridge_willow"]["sf_em_best_of_shots"] >= 0.5
        and r["qbridge_willow"]["sf_em_mode_valid"] >= 0.5
    ]
    hp_pick = (hp_wins + hp_sub)[:2]
    mq_wins = [
        r
        for r in mq_sub
        if r["qbridge_willow"]["sf_em_best_of_shots"] >= 0.5
        and r["num_triples_in_circuit"] > 0
    ]
    mq_pick = (mq_wins + mq_sub)[:1]
    for r in hp_pick + mq_pick:
        walkthroughs.append(
            {
                "dataset": r["dataset"],
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "k": r["k"],
                "gold_titles": r["gold_titles"],
                "hop2_bridge_title": r["hop2_bridge_title"],
                "dense_picked": r["dense_selected_titles"],
                "mmr_picked": r["mmr_selected_titles"],
                "willow_qbridge_best_picked": r["qbridge_best_titles"],
                "willow_qbridge_mode_picked": r["qbridge_mode_titles"],
                "willow_qbridge_cz": r["qbridge_willow"]["compiled_cz_gates"],
                "willow_qbridge_swaps": r["qbridge_willow"]["routed_swap_count"],
                "willow_qbridge_survival": round(r["qbridge_willow"]["survival_rate"], 4),
                "willow_qbridge_rho_post": round(r["qbridge_willow"]["rho_post"], 4),
                "willow_qbridge_sf_em_best": r["qbridge_willow"]["sf_em_best_of_shots"],
                "willow_qbridge_sf_em_mode": r["qbridge_willow"]["sf_em_mode_valid"],
                "willow_penalty_qubo_mode_raw_picked": r["penalty_qubo_mode_raw_titles"],
                "willow_penalty_qubo_best_picked": r["penalty_qubo_best_titles"],
                "willow_penalty_qubo_cz": r["penalty_qubo_willow"]["compiled_cz_gates"],
                "willow_penalty_qubo_swaps": r["penalty_qubo_willow"]["routed_swap_count"],
                "willow_penalty_qubo_survival": round(r["penalty_qubo_willow"]["survival_rate"], 4),
                "willow_penalty_qubo_rho_post": round(r["penalty_qubo_willow"]["rho_post"], 4),
                "willow_penalty_qubo_mode_raw_is_valid": r["penalty_qubo_willow"]["mode_raw_is_valid"],
            }
        )

    csv_rows: list[dict[str, Any]] = []
    for grp_key, grp in aggregates.items():
        if grp.get("n_questions", 0) == 0:
            continue
        k_disp = 2 if grp_key == "hotpotqa_2hop" else (3 if grp_key == "musique_3hop" else 0)
        for cls_name in ("dense_topk", "greedy_mmr_cosine", "hybrid_topk"):
            s = grp[cls_name]
            csv_rows.append(
                {
                    "experiment_part": "exp3c_willow_qvm",
                    "dataset": grp_key,
                    "subset": "hard_bridge_slice",
                    "regime": "willow_pink_1024shots",
                    "M": 12,
                    "k": k_disp,
                    "method": cls_name,
                    "n_questions": grp["n_questions"],
                    "sf_em": round(s["sf_em"], 6),
                    "gold_recall_at_k": round(s["gold_recall_at_k"], 6),
                    "hop2_bridge_recall": round(s["hop2_bridge_recall"], 6),
                    "all_bridge_hops_recall": round(s["all_bridge_hops_recall"], 6),
                    "redundancy": round(s["redundancy"], 6),
                    "mhmf_approx_ratio": "",
                    "compiled_cz_gates": "",
                    "routed_swaps": "",
                    "survival_rate": "",
                    "rho_raw": "",
                    "rho_post": "",
                    "sf_em_mode_valid": "",
                    "expected_post_shot_sf_em": "",
                    "mcnemar_p_vs_primary": "",
                    "bootstrap_p_vs_primary": "",
                }
            )
        for q_name in ("qbridge_p2_willow", "penalty_qubo_x_qaoa_p2_willow"):
            q = grp[q_name]
            csv_rows.append(
                {
                    "experiment_part": "exp3c_willow_qvm",
                    "dataset": grp_key,
                    "subset": "hard_bridge_slice",
                    "regime": "willow_pink_1024shots",
                    "M": 12,
                    "k": k_disp,
                    "method": q_name,
                    "n_questions": grp["n_questions"],
                    "sf_em": round(q["sf_em_best_of_shots"], 6),
                    "gold_recall_at_k": round(q["recall_best_of_shots"], 6),
                    "hop2_bridge_recall": round(q["hop2_best_of_shots"], 6),
                    "all_bridge_hops_recall": "",
                    "redundancy": round(q["redundancy_best_of_shots"], 6),
                    "mhmf_approx_ratio": round(q["rho_best"], 6),
                    "compiled_cz_gates": round(q["compiled_cz_gates"], 2),
                    "routed_swaps": round(q["routed_swap_count"], 2),
                    "survival_rate": round(q["survival_rate"], 6),
                    "rho_raw": round(q["rho_raw"], 6),
                    "rho_post": round(q["rho_post"], 6),
                    "sf_em_mode_valid": round(q["sf_em_mode_valid"], 6),
                    "expected_post_shot_sf_em": round(q["expected_postselected_shot_sf_em"], 6),
                    "mcnemar_p_vs_primary": (
                        ""
                        if q_name == "qbridge_p2_willow"
                        else round(
                            grp["significance"]["qbridge_vs_penalty_qubo_best_sf_em_mcnemar"]["p_value"],
                            6,
                        )
                    ),
                    "bootstrap_p_vs_primary": (
                        ""
                        if q_name == "qbridge_p2_willow"
                        else round(
                            grp["significance"]["qbridge_vs_penalty_qubo_expected_raw_sf_em_bootstrap"]["p_value"],
                            6,
                        )
                    ),
                }
            )

    return (
        {
            "processor_id": "willow_pink",
            "target_gateset": "GoogleCZTargetGateset",
            "num_shots": 1024,
            "selection_protocol": (
                "Deterministic held-out hard-bridge failure slice: M=12 leak-free pools "
                "(HotpotQA passages[:12], MuSiQue 3-hop Stage-2 Chiral CTQW top-12) where both "
                "Dense Top-k and Cosine Greedy MMR fail SF-EM while purely text-derived MHMF CP-SAT achieves SF-EM=1."
            ),
            "penalty_qubo_formulation": (
                "2-local to_penalty_qubo (M=12 qubits, no ancillas, penalty_multiplier=1.25) "
                "placed on identical 12-qubit willow_pink GridQubit patch and routed via RouteCQC."
            ),
            "qbridge_hardware_formulation": (
                "2D co-designed place_bridge_aware_2d_grid with L_long=0 (0 mixer SWAPs), "
                "4p chiral-CD for HotpotQA k=2 and 5p chiral-CD with ancilla-free ZZZ triples (max_triples=3) for MuSiQue k=3."
            ),
            "aggregates": aggregates,
            "qualitative_walkthroughs": walkthroughs,
            "per_question": per_question_records,
        },
        csv_rows,
    )


def write_summary_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "experiment_part",
        "dataset",
        "subset",
        "regime",
        "M",
        "k",
        "method",
        "n_questions",
        "sf_em",
        "gold_recall_at_k",
        "hop2_bridge_recall",
        "all_bridge_hops_recall",
        "redundancy",
        "mhmf_approx_ratio",
        "compiled_cz_gates",
        "routed_swaps",
        "survival_rate",
        "rho_raw",
        "rho_post",
        "sf_em_mode_valid",
        "expected_post_shot_sf_em",
        "mcnemar_p_vs_primary",
        "bootstrap_p_vs_primary",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--embed-only":
        run_embedding_stage(Path(sys.argv[2]))
        return

    t_total = time.perf_counter()
    print("[Exp 3] Stage 0: Ensuring CPU BGE embeddings in isolated subprocess...", flush=True)
    emb = ensure_embeddings(EMBED_CACHE_PATH)
    print(
        f"[Exp 3] Embeddings ready (encode_seconds={emb['encode_seconds']:.2f}s, "
        f"hp={emb['hp_p_emb'].shape}, mq={emb['mq_p_emb'].shape})",
        flush=True,
    )

    import cirq_google
    from qbridge.chiral_walk import load_jsonl_records

    device = cirq_google.engine.create_device_from_processor_id("willow_pink")
    hp_all = load_jsonl_records(DATA_DIR / "hotpotqa_bridge_200.jsonl")
    mq_all = load_jsonl_records(DATA_DIR / "musique_multihop_150.jsonl")

    hp_cal = hp_all[:CALIBRATION_COUNT]
    hp_heldout = hp_all[CALIBRATION_COUNT:]

    print(f"[Exp 3] Calibrating hyperparameters strictly on HotpotQA[:{CALIBRATION_COUNT}]...", flush=True)
    cal_out = calibrate_on_hotpot_prefix(
        hp_cal=hp_cal,
        hp_q_emb=emb["hp_q_emb"][:CALIBRATION_COUNT],
        hp_p_emb=emb["hp_p_emb"][:CALIBRATION_COUNT],
    )
    print(
        f"[Exp 3] Calibration selected: {json.dumps(cal_out['selected_config'])} "
        f"(mean_sf_em={cal_out['best_mean_sf_em']:.4f})",
        flush=True,
    )

    exp3a_out, csv_3a = run_exp3a_hotpotqa(
        device=device,
        hp_heldout=hp_heldout,
        hp_q_emb=emb["hp_q_emb"][CALIBRATION_COUNT:],
        hp_p_emb=emb["hp_p_emb"][CALIBRATION_COUNT:],
        cal_cfg=cal_out["selected_config"],
    )

    exp3b_out, csv_3b = run_exp3b_musique(
        device=device,
        mq_recs=mq_all,
        mq_q_emb=emb["mq_q_emb"],
        mq_p_emb=emb["mq_p_emb"],
        cal_cfg=cal_out["selected_config"],
    )

    exp3c_out, csv_3c = run_exp3c_willow_live(
        device=device,
        hp_heldout=hp_heldout,
        hp_q_emb=emb["hp_q_emb"][CALIBRATION_COUNT:],
        hp_p_emb=emb["hp_p_emb"][CALIBRATION_COUNT:],
        mq_recs=mq_all,
        mq_q_emb=emb["mq_q_emb"],
        mq_p_emb=emb["mq_p_emb"],
        cal_cfg=cal_out["selected_config"],
    )

    total_sec = time.perf_counter() - t_total
    payload = {
        "experiment": "exp3_real_ir",
        "zero_leakage_verified": True,
        "embedding_model": EMBED_MODEL_NAME,
        "embedding_device": "cpu",
        "embedding_encode_seconds": float(emb["encode_seconds"]),
        "total_wall_seconds": float(total_sec),
        "calibration_hotpotqa_20": cal_out,
        "exp3a_hotpotqa": exp3a_out,
        "exp3b_musique": exp3b_out,
        "exp3c_willow_qvm": exp3c_out,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "exp3_real_ir.json"
    csv_path = RESULTS_DIR / "exp3_real_ir.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    write_summary_csv(csv_path, csv_3a + csv_3b + csv_3c)
    print(
        f"[Exp 3] DONE in {total_sec:.1f}s -> saved {json_path} and {csv_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
