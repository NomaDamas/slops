import os

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("TORCH_HOME", "/Volumes/SSD2/.cache/torch")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TORCH_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from collections import Counter
import csv
from dataclasses import replace
import html
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import cirq
import cirq_google
import networkx as nx
import numpy as np
import qsimcirq
from scipy.stats import wilcoxon

from qbridge.baselines import (
    solve_1swap_local_search,
    solve_exact_cpsat,
    solve_greedy_mmr,
    solve_swap_simulated_annealing,
    solve_tabu_search,
    solve_topk,
)
from qbridge.chiral_walk import (
    ChiralWalkConfig,
    PassageRecord,
    build_mhmf_from_passages,
    run_chiral_ctqw,
    run_personalized_pagerank,
)
from qbridge.circuits import (
    QBridgeCircuitSpec,
    build_2d_grid_mixer_coloring,
    build_penalty_qubo_x_qaoa_circuit,
    build_qbridge_circuit,
    initial_adiabatic_cd_params,
    optimize_penalty_qubo_parameters,
    optimize_qbridge_parameters,
    partition_bridge_aware_buckets,
)
from qbridge.hamiltonian import (
    MHMFInstance,
    build_folded_hamiltonian,
    evaluate_batch_objectives,
    evaluate_objective,
    to_penalty_qubo,
)
from qbridge.qvm_runner import (
    compile_for_google_processor,
    estimate_compiled_fidelity,
    evaluate_sampled_bitstrings,
    place_bridge_aware_2d_grid,
    select_compact_grid_patch,
)
from qbridge.subspace_sim import DickeSubspaceSimulator

REPO_ROOT = Path("/Volumes/SSD2/quantum-computing-retrieval")
DATA_JSONL = REPO_ROOT / "data" / "beir_trec_covid_50.jsonl"
CACHE_DIR = REPO_ROOT / "data" / "beir_trec_covid_cache"
EMBED_NPZ = CACHE_DIR / "embeddings.npz"
STATS_JSON = CACHE_DIR / "corpus_stats.json"
RESULTS_DIR = REPO_ROOT / "results"
OUT_JSON = RESULTS_DIR / "exp6_beir_treccovid.json"
OUT_CSV = RESULTS_DIR / "exp6_beir_treccovid.csv"

CALIBRATION_COUNT = 10
DEDUP_COS_THRESHOLD = 0.85
BOOTSTRAP_RESAMPLES = 10000
BASE_SEED = 42
NUM_SHOTS = 1024
CPU_THREADS = 4
PROJECTED_FSIM_ERR = 0.0014

HYPHEN_TERM_RE = re.compile(r"\b[A-Za-z0-9]+-[A-Za-z0-9\-]+\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}[0-9]*\b")
ALNUM_BIO_RE = re.compile(r"\b[A-Za-z]+[0-9]+[A-Za-z0-9]*\b")
WORD_BIO_RE = re.compile(r"\b[a-z]{5,}\b")

GENERIC_BIO_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "above",
        "abstract",
        "across",
        "after",
        "again",
        "against",
        "although",
        "among",
        "analyses",
        "analysis",
        "approach",
        "article",
        "associated",
        "available",
        "background",
        "based",
        "because",
        "before",
        "being",
        "between",
        "cases",
        "cause",
        "caused",
        "causes",
        "clinical",
        "common",
        "compared",
        "conclusion",
        "conclusions",
        "control",
        "coronavirus",
        "coronaviruses",
        "could",
        "countries",
        "covid",
        "covid-19",
        "current",
        "currently",
        "data",
        "different",
        "disease",
        "diseases",
        "during",
        "early",
        "effect",
        "effects",
        "effective",
        "evidence",
        "factors",
        "findings",
        "first",
        "following",
        "found",
        "global",
        "group",
        "groups",
        "health",
        "higher",
        "however",
        "human",
        "humans",
        "identified",
        "impact",
        "important",
        "include",
        "included",
        "including",
        "increase",
        "increased",
        "infected",
        "infection",
        "infections",
        "information",
        "known",
        "large",
        "level",
        "levels",
        "likely",
        "literature",
        "lower",
        "major",
        "management",
        "measures",
        "medical",
        "method",
        "methods",
        "model",
        "models",
        "months",
        "novel",
        "number",
        "objective",
        "observed",
        "other",
        "outbreak",
        "outcomes",
        "pandemic",
        "paper",
        "patient",
        "patients",
        "people",
        "period",
        "population",
        "positive",
        "possible",
        "potential",
        "present",
        "public",
        "published",
        "rate",
        "rates",
        "recent",
        "related",
        "report",
        "reported",
        "reports",
        "research",
        "response",
        "result",
        "results",
        "review",
        "risk",
        "sample",
        "samples",
        "sars-cov-2",
        "sars",
        "severe",
        "several",
        "should",
        "showed",
        "shown",
        "significant",
        "significantly",
        "similar",
        "since",
        "spread",
        "state",
        "states",
        "studies",
        "study",
        "summary",
        "system",
        "their",
        "there",
        "these",
        "those",
        "three",
        "through",
        "total",
        "treatment",
        "under",
        "united",
        "using",
        "various",
        "viral",
        "virus",
        "viruses",
        "where",
        "which",
        "while",
        "within",
        "without",
        "world",
        "would",
        "years",
    }
)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def csv_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "inf" if math.isinf(val) else "nan"
    return val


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


def compute_hybrid_scores(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    w_dense: float,
) -> np.ndarray:
    return float(w_dense) * normalize_min_max(dense_scores) + (
        1.0 - float(w_dense)
    ) * normalize_min_max(bm25_scores)


def extract_biomedical_concepts(title: str, text: str) -> set[str]:
    combined = html.unescape(f"{title} {text}")
    concepts: set[str] = set()
    for match in HYPHEN_TERM_RE.findall(combined):
        norm = match.lower().strip("-")
        if len(norm) >= 4 and norm not in GENERIC_BIO_STOPWORDS:
            concepts.add(norm)
    for match in ACRONYM_RE.findall(combined):
        norm = match.lower()
        if len(norm) >= 2 and norm not in GENERIC_BIO_STOPWORDS:
            concepts.add(norm)
    for match in ALNUM_BIO_RE.findall(combined):
        norm = match.lower()
        if len(norm) >= 3 and norm not in GENERIC_BIO_STOPWORDS:
            concepts.add(norm)
    for match in WORD_BIO_RE.findall(combined.lower()):
        if match not in GENERIC_BIO_STOPWORDS:
            concepts.add(match)
    return concepts


def build_query_concept_universe(
    candidates: Sequence[Mapping[str, Any]],
    max_concepts: int = 25,
) -> tuple[list[set[str]], set[str]]:
    per_doc_concepts = [
        extract_biomedical_concepts(str(c["title"]), str(c["text"])) for c in candidates
    ]
    rel_indices = [i for i, c in enumerate(candidates) if int(c["rel"]) >= 1]
    if not rel_indices:
        rel_indices = list(range(len(candidates)))

    df_rel: Counter[str] = Counter()
    for i in rel_indices:
        for term in per_doc_concepts[i]:
            df_rel[term] += 1

    max_df = max(1, int(math.floor(0.75 * len(rel_indices))))
    filtered = [
        (term, cnt)
        for term, cnt in df_rel.items()
        if cnt <= max_df or len(rel_indices) <= 2
    ]
    if len(filtered) < max_concepts:
        filtered = list(df_rel.items())

    filtered.sort(key=lambda kv: (-(1 if kv[1] >= 2 else 0), -kv[1], kv[0]))
    universe = {term for term, _ in filtered[:max_concepts]}
    return per_doc_concepts, universe


def order_selected_by_score(
    selected: Sequence[int],
    ranking_scores: np.ndarray,
) -> list[int]:
    return sorted(
        (int(i) for i in selected),
        key=lambda i: (-float(ranking_scores[i]), i),
    )


def select_topk_ordered(scores: np.ndarray, budget_k: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return order[:budget_k]


def select_cosine_mmr_ordered(
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    budget_k: int,
    alpha_mmr: float,
) -> list[int]:
    m = len(relevance_scores)
    rel = normalize_min_max(relevance_scores)
    sim = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
    selected: list[int] = []
    remaining = list(range(m))
    for _ in range(budget_k):
        best_idx = -1
        best_score = -float("inf")
        for cand in remaining:
            max_sim = 0.0 if not selected else float(np.max(sim[cand, selected]))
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
    return selected


def bitstring_to_indices(bitstring: Sequence[int]) -> list[int]:
    return [idx for idx, bit in enumerate(bitstring) if int(bit) == 1]


def evaluate_beir_selection(
    ordered_selected: Sequence[int],
    rels: Sequence[int],
    ideal_gains: Sequence[int],
    embeddings: np.ndarray,
    per_doc_concepts: Sequence[set[str]],
    concept_universe: set[str],
    budget_k: int,
    dedup_threshold: float = DEDUP_COS_THRESHOLD,
) -> dict[str, float]:
    sel = [int(i) for i in ordered_selected[:budget_k]]
    k = len(sel)
    if k == 0:
        return {
            "ndcg_at_k": 0.0,
            "ndcg_at_k_exp": 0.0,
            "deduped_ndcg_at_k": 0.0,
            "p_at_k": 0.0,
            "rel2_p_at_k": 0.0,
            "mean_rel_at_k": 0.0,
            "non_redundant_rel_at_k": 0.0,
            "non_redundant_rel2_at_k": 0.0,
            "unique_fraction_at_k": 0.0,
            "mean_pairwise_redundancy": 0.0,
            "ild_diversity": 1.0,
            "biomedical_concept_coverage": 0.0,
        }

    dcg_lin = 0.0
    dcg_exp = 0.0
    for rank, idx in enumerate(sel, start=1):
        g = int(rels[idx])
        if g > 0:
            denom = math.log2(rank + 1.0)
            dcg_lin += float(g) / denom
            dcg_exp += float((1 << g) - 1) / denom

    idcg_lin = 0.0
    idcg_exp = 0.0
    for rank, g in enumerate(ideal_gains[:budget_k], start=1):
        g_int = int(g)
        if g_int > 0:
            denom = math.log2(rank + 1.0)
            idcg_lin += float(g_int) / denom
            idcg_exp += float((1 << g_int) - 1) / denom

    ndcg_lin = dcg_lin / idcg_lin if idcg_lin > 1e-12 else 0.0
    ndcg_exp = dcg_exp / idcg_exp if idcg_exp > 1e-12 else 0.0

    kept: list[int] = []
    dedup_dcg = 0.0
    nr_rel_cnt = 0
    nr_rel2_cnt = 0
    for rank, idx in enumerate(sel, start=1):
        is_dup = any(
            float(np.dot(embeddings[idx], embeddings[prev])) >= dedup_threshold
            for prev in kept
        )
        if not is_dup:
            kept.append(idx)
            g = int(rels[idx])
            if g >= 1:
                dedup_dcg += float(g) / math.log2(rank + 1.0)
                nr_rel_cnt += 1
            if g == 2:
                nr_rel2_cnt += 1

    deduped_ndcg = dedup_dcg / idcg_lin if idcg_lin > 1e-12 else 0.0
    p_at_k = float(sum(1 for i in sel if int(rels[i]) >= 1)) / float(budget_k)
    rel2_p_at_k = float(sum(1 for i in sel if int(rels[i]) == 2)) / float(budget_k)
    mean_rel = float(sum(int(rels[i]) for i in sel)) / float(budget_k)

    if k >= 2:
        pair_sum = 0.0
        pair_cnt = 0
        for a in range(k):
            ea = embeddings[sel[a]]
            for b in range(a + 1, k):
                pair_sum += max(0.0, float(np.dot(ea, embeddings[sel[b]])))
                pair_cnt += 1
        mean_red = pair_sum / float(pair_cnt)
    else:
        mean_red = 0.0

    if concept_universe:
        covered: set[str] = set()
        for i in sel:
            covered.update(per_doc_concepts[i] & concept_universe)
        concept_cov = float(len(covered)) / float(len(concept_universe))
    else:
        concept_cov = 0.0

    return {
        "ndcg_at_k": float(ndcg_lin),
        "ndcg_at_k_exp": float(ndcg_exp),
        "deduped_ndcg_at_k": float(deduped_ndcg),
        "p_at_k": float(p_at_k),
        "rel2_p_at_k": float(rel2_p_at_k),
        "mean_rel_at_k": float(mean_rel),
        "non_redundant_rel_at_k": float(nr_rel_cnt) / float(budget_k),
        "non_redundant_rel2_at_k": float(nr_rel2_cnt) / float(budget_k),
        "unique_fraction_at_k": float(len(kept)) / float(budget_k),
        "mean_pairwise_redundancy": float(mean_red),
        "ild_diversity": float(1.0 - mean_red),
        "biomedical_concept_coverage": float(concept_cov),
    }


def paired_wilcoxon_test(a_vals: Sequence[float], b_vals: Sequence[float]) -> dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0.0}
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_nonzero": float(len(nz)),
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
    for key in keys:
        vals = [float(r[key]) for r in records if not math.isnan(float(r[key]))]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def make_leak_free_passages(
    qid: str,
    candidates: Sequence[Mapping[str, Any]],
    embeddings: np.ndarray,
) -> list[PassageRecord]:
    passages = [
        PassageRecord(
            passage_id=f"tc_{qid}_{i}",
            title=str(item["title"]),
            text=str(item["text"]),
            entities=(),
            embedding=embeddings[i],
            is_gold=False,
        )
        for i, item in enumerate(candidates)
    ]
    assert all(not p.is_gold for p in passages)
    return passages


def make_scaled_chiral_config(
    cal_cfg: Mapping[str, float],
    budget_k: int,
    max_triples_override: int | None = None,
) -> ChiralWalkConfig:
    denom = float(max(1, int(budget_k) - 1))
    alpha_3 = float(cal_cfg["alpha_3"])
    if max_triples_override is not None:
        max_tri = int(max_triples_override) if alpha_3 > 1e-12 else 0
    else:
        max_tri = 6 if alpha_3 > 1e-12 else 0
    return ChiralWalkConfig(
        peierls_flux=math.pi / 2.0,
        hub_penalty_kappa=float(cal_cfg["hub_penalty_kappa"]),
        lambda_syn=float(cal_cfg["alpha_syn"]) / denom,
        lambda_red=float(cal_cfg["alpha_red"]) / denom,
        lambda_int=float(cal_cfg["alpha_int"]) / denom,
        lambda_3=alpha_3 / denom,
        max_triples=max_tri,
    )


def compute_signed_ratio(val: float, ref: float) -> float:
    if ref > 1e-12:
        return float(val / ref)
    if ref < -1e-12:
        return float(1.0 - (ref - val) / abs(ref))
    return 1.0 if abs(val) <= 1e-12 else 0.0


def build_subspace_qbridge_spec(
    device: cirq_google.GridDevice,
    instance: MHMFInstance,
    folded: Any,
    p_layers: int,
    include_triples: bool,
    long_edge_limit: int | None,
) -> tuple[QBridgeCircuitSpec, list[cirq.GridQubit], list[dict[int, list[int]]]]:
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


def assert_willow_cz_native(compiled: cirq.Circuit) -> None:
    for op in compiled.all_operations():
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate):
            if not isinstance(op.gate, cirq.CZPowGate):
                raise RuntimeError(f"Non-CZ 2Q gate on willow_pink: {op.gate}")


def count_logical_2q(circuit: cirq.Circuit) -> int:
    return sum(
        1
        for op in circuit.all_operations()
        if len(op.qubits) == 2 and not isinstance(op.gate, cirq.MeasurementGate)
    )


def find_grid_snake_path(graph: nx.Graph, num_qubits: int) -> list[cirq.GridQubit] | None:
    patch = select_compact_grid_patch(graph, num_qubits)
    sub = graph.subgraph(patch)
    ordered = sorted(patch, key=lambda q: (q.row, q.col))
    rows: dict[int, list[cirq.GridQubit]] = {}
    for q in ordered:
        rows.setdefault(q.row, []).append(q)
    snake: list[cirq.GridQubit] = []
    for idx, r_key in enumerate(sorted(rows.keys())):
        row_nodes = rows[r_key]
        if idx % 2 == 1:
            row_nodes = list(reversed(row_nodes))
        snake.extend(row_nodes)
    if len(snake) == num_qubits and all(
        sub.has_edge(snake[i], snake[i + 1]) for i in range(num_qubits - 1)
    ):
        return snake
    return None


def build_harrigan_swap_network_circuit(
    qubits: Sequence[cirq.GridQubit],
    p_layers: int,
) -> tuple[cirq.Circuit, int]:
    m = len(qubits)
    ops: list[cirq.Operation] = [cirq.H(q) for q in qubits]
    pair_count = 0
    for layer_idx in range(p_layers):
        gamma = 0.25 * (layer_idx + 1)
        beta = 0.35 / (layer_idx + 1)
        for q in qubits:
            ops.append(cirq.rz(0.3 * gamma).on(q))
        for step in range(m):
            start = step % 2
            for pos in range(start, m - 1, 2):
                ops.append(
                    cirq.ZZPowGate(exponent=0.2 * gamma).on(qubits[pos], qubits[pos + 1])
                )
                ops.append(cirq.SWAP(qubits[pos], qubits[pos + 1]))
                pair_count += 1
        for q in qubits:
            ops.append(cirq.rx(2.0 * beta).on(q))
    ops.append(cirq.measure(*qubits, key="m"))
    return cirq.Circuit(ops), pair_count


def calibrate_on_prefix(
    cal_recs: Sequence[Mapping[str, Any]],
    cal_doc_embs: np.ndarray,
) -> dict[str, Any]:
    w_grid = (0.80, 0.90, 1.00)
    syn_grid = (0.20, 0.50)
    red_grid = (0.80, 1.20, 1.60)
    tri_grid = (0.0, 0.40)

    precomp: list[dict[str, Any]] = []
    for qi, rec in enumerate(cal_recs):
        cands = rec["candidates"][:20]
        embs = cal_doc_embs[qi, :20]
        bm = np.array([float(c["bm25_score"]) for c in cands], dtype=np.float64)
        dn = np.array([float(c["dense_score"]) for c in cands], dtype=np.float64)
        rels = [int(c["rel"]) for c in cands]
        ideal = [int(g) for g in rec["qrels_summary"]["ideal_top10_gains"]]
        per_c, univ = build_query_concept_universe(cands)
        ps = make_leak_free_passages(str(rec["query_id"]), cands, embs)
        precomp.append(
            {
                "rec": rec,
                "embs": embs,
                "bm": bm,
                "dn": dn,
                "rels": rels,
                "ideal": ideal,
                "per_c": per_c,
                "univ": univ,
                "ps": ps,
            }
        )

    best_score = -1.0
    best_cfg: dict[str, float] = {
        "w_dense": 1.0,
        "alpha_syn": 0.20,
        "alpha_red": 1.20,
        "alpha_int": 0.15,
        "alpha_3": 0.0,
        "hub_penalty_kappa": 0.35,
    }
    trials: list[dict[str, Any]] = []

    for w_dense in w_grid:
        for a_syn in syn_grid:
            for a_red in red_grid:
                for a_3 in tri_grid:
                    cand_cfg = {
                        "w_dense": float(w_dense),
                        "alpha_syn": float(a_syn),
                        "alpha_red": float(a_red),
                        "alpha_int": 0.15,
                        "alpha_3": float(a_3),
                        "hub_penalty_kappa": 0.35,
                    }
                    per_k_scores: dict[str, float] = {}
                    for k_val in (5, 10):
                        walk_cfg = make_scaled_chiral_config(cand_cfg, k_val)
                        ndcg_list: list[float] = []
                        dedup_list: list[float] = []
                        cov_list: list[float] = []
                        for item in precomp:
                            hyb = compute_hybrid_scores(item["dn"], item["bm"], w_dense)
                            inst, _ = build_mhmf_from_passages(
                                str(item["rec"]["question"]),
                                item["ps"],
                                k_val,
                                walk_cfg,
                                hyb,
                                instance_id=f"cal_{item['rec']['query_id']}_k{k_val}",
                            )
                            assert inst.gold_indices == ()
                            cp = solve_exact_cpsat(inst, time_limit_sec=5.0)
                            sel = order_selected_by_score(
                                bitstring_to_indices(cp.selected_bitstring), inst.relevance
                            )
                            m = evaluate_beir_selection(
                                sel,
                                item["rels"],
                                item["ideal"],
                                item["embs"],
                                item["per_c"],
                                item["univ"],
                                k_val,
                            )
                            ndcg_list.append(m["ndcg_at_k"])
                            dedup_list.append(m["deduped_ndcg_at_k"])
                            cov_list.append(m["biomedical_concept_coverage"])
                        per_k_scores[f"k{k_val}_ndcg"] = float(np.mean(ndcg_list))
                        per_k_scores[f"k{k_val}_dedup_ndcg"] = float(np.mean(dedup_list))
                        per_k_scores[f"k{k_val}_concept_cov"] = float(np.mean(cov_list))

                    combined = 0.25 * (
                        per_k_scores["k5_ndcg"]
                        + per_k_scores["k5_dedup_ndcg"]
                        + per_k_scores["k10_ndcg"]
                        + per_k_scores["k10_dedup_ndcg"]
                    )
                    trials.append(
                        {
                            **cand_cfg,
                            "cal_objective": float(combined),
                            **per_k_scores,
                        }
                    )
                    if combined > best_score + 1e-12:
                        best_score = combined
                        best_cfg = dict(cand_cfg)

    mmr_best_alpha = 0.70
    mmr_best_score = -1.0
    mmr_trials: list[dict[str, float]] = []
    w_d_sel = float(best_cfg["w_dense"])
    for alpha_mmr in (0.40, 0.50, 0.60, 0.70, 0.80):
        vals: list[float] = []
        for k_val in (5, 10):
            for item in precomp:
                hyb = compute_hybrid_scores(item["dn"], item["bm"], w_d_sel)
                sel = select_cosine_mmr_ordered(hyb, item["embs"], k_val, alpha_mmr)
                m = evaluate_beir_selection(
                    sel,
                    item["rels"],
                    item["ideal"],
                    item["embs"],
                    item["per_c"],
                    item["univ"],
                    k_val,
                )
                vals.append(0.5 * m["ndcg_at_k"] + 0.5 * m["deduped_ndcg_at_k"])
        mean_v = float(np.mean(vals))
        mmr_trials.append({"alpha_mmr": float(alpha_mmr), "cal_objective": mean_v})
        if mean_v > mmr_best_score + 1e-12:
            mmr_best_score = mean_v
            mmr_best_alpha = float(alpha_mmr)

    trials.sort(key=lambda d: -float(d["cal_objective"]))
    return {
        "calibration_query_ids": [str(r["query_id"]) for r in cal_recs],
        "calibration_count": len(cal_recs),
        "calibration_objective_formula": "0.5 * nDCG@k + 0.5 * Deduped-nDCG@k (cos<0.85), averaged over M=20 k=5 and k=10",
        "selected_config": best_cfg,
        "best_cal_objective": float(best_score),
        "top_trials": trials[:8],
        "calibrated_cosine_mmr_alpha": float(mmr_best_alpha),
        "cosine_mmr_trials": mmr_trials,
    }


def evaluate_qbridge_exact_subspace_beir(
    device: cirq_google.GridDevice,
    instance: MHMFInstance,
    sim: DickeSubspaceSimulator,
    opt_value: float,
    rels: Sequence[int],
    ideal_gains: Sequence[int],
    embeddings: np.ndarray,
    per_doc_concepts: Sequence[set[str]],
    concept_universe: set[str],
    p_layers: int,
    include_triples: bool,
    num_restarts: int,
    maxiter: int,
    seed: int,
) -> dict[str, Any]:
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

    samples = sim.sample_bitstrings(psi, num_shots=NUM_SHOTS, seed=seed + 10000)
    sample_objs = evaluate_batch_objectives(instance, samples)
    best_shot_idx = int(np.argmax(sample_objs))
    best_shot_bits = tuple(int(b) for b in samples[best_shot_idx])
    best_shot_obj = float(sample_objs[best_shot_idx])
    best_shot_sel = order_selected_by_score(
        bitstring_to_indices(best_shot_bits), instance.relevance
    )

    mode_idx = int(np.argmax(probs))
    mode_bits = tuple(int(b) for b in sim.basis_bitstrings[mode_idx])
    mode_obj = float(energies[mode_idx])
    mode_sel = order_selected_by_score(
        bitstring_to_indices(mode_bits), instance.relevance
    )

    best_ir = evaluate_beir_selection(
        best_shot_sel,
        rels,
        ideal_gains,
        embeddings,
        per_doc_concepts,
        concept_universe,
        instance.budget_k,
    )
    best_ir["mhmf_approx_ratio"] = compute_signed_ratio(best_shot_obj, opt_value)
    best_ir["mhmf_optimal_match"] = 1.0 if best_shot_obj >= opt_value - 1e-6 else 0.0
    best_ir["optimal_hit_prob"] = float(dist_metrics["optimal_hit_probability"])
    best_ir["cvar_020_ratio"] = float(dist_metrics["cvar_020_approx_ratio"])

    mode_ir = evaluate_beir_selection(
        mode_sel,
        rels,
        ideal_gains,
        embeddings,
        per_doc_concepts,
        concept_universe,
        instance.budget_k,
    )
    mode_ir["mhmf_approx_ratio"] = compute_signed_ratio(mode_obj, opt_value)
    mode_ir["mhmf_optimal_match"] = 1.0 if mode_obj >= opt_value - 1e-6 else 0.0
    mode_ir["optimal_hit_prob"] = float(dist_metrics["optimal_hit_probability"])
    mode_ir["cvar_020_ratio"] = float(dist_metrics["cvar_020_approx_ratio"])

    rel_arr = np.asarray(rels, dtype=np.float64)
    k = instance.budget_k
    basis_f = sim.basis_bitstrings.astype(np.float64)
    basis_p = (basis_f @ (rel_arr >= 1).astype(np.float64)) / float(k)
    basis_r2 = (basis_f @ (rel_arr == 2).astype(np.float64)) / float(k)
    basis_mean_rel = (basis_f @ rel_arr) / float(k)
    cos_mat = np.clip(embeddings @ embeddings.T, 0.0, 1.0)
    np.fill_diagonal(cos_mat, 0.0)
    pair_denom = float(k * (k - 1)) if k >= 2 else 1.0
    basis_red = (
        np.sum((basis_f @ cos_mat) * basis_f, axis=1) / pair_denom
        if k >= 2
        else np.zeros(len(basis_f), dtype=np.float64)
    )

    exp_ir = {
        "ndcg_at_k": float("nan"),
        "ndcg_at_k_exp": float("nan"),
        "deduped_ndcg_at_k": float("nan"),
        "p_at_k": float(np.dot(probs, basis_p)),
        "rel2_p_at_k": float(np.dot(probs, basis_r2)),
        "mean_rel_at_k": float(np.dot(probs, basis_mean_rel)),
        "non_redundant_rel_at_k": float("nan"),
        "non_redundant_rel2_at_k": float("nan"),
        "unique_fraction_at_k": float("nan"),
        "mean_pairwise_redundancy": float(np.dot(probs, basis_red)),
        "ild_diversity": float(1.0 - np.dot(probs, basis_red)),
        "biomedical_concept_coverage": float("nan"),
        "mhmf_approx_ratio": float(dist_metrics["approx_ratio"]),
        "mhmf_optimal_match": float(dist_metrics["optimal_hit_probability"]),
        "optimal_hit_prob": float(dist_metrics["optimal_hit_probability"]),
        "cvar_020_ratio": float(dist_metrics["cvar_020_approx_ratio"]),
    }

    return {
        "best1024": best_ir,
        "mode": mode_ir,
        "expected": exp_ir,
    }


def compute_paired_significance_bundle(
    primary_records: Sequence[Mapping[str, float]],
    baseline_map: Mapping[str, Sequence[Mapping[str, float]]],
    metrics: Sequence[str] = (
        "ndcg_at_k",
        "deduped_ndcg_at_k",
        "non_redundant_rel_at_k",
        "ild_diversity",
        "biomedical_concept_coverage",
    ),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for base_name, base_records in baseline_map.items():
        per_m: dict[str, Any] = {}
        for m_key in metrics:
            a = [float(r[m_key]) for r in primary_records]
            b = [float(r[m_key]) for r in base_records]
            per_m[m_key] = {
                "wilcoxon": paired_wilcoxon_test(a, b),
                "bootstrap": paired_bootstrap_test(a, b),
            }
        out[base_name] = per_m
    return out


def run_exp6a_standard_beir(
    device: cirq_google.GridDevice,
    all_recs: Sequence[Mapping[str, Any]],
    doc_embs: np.ndarray,
    cal_out: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cal_cfg = cal_out["selected_config"]
    w_dense = float(cal_cfg["w_dense"])
    mmr_cal_alpha = float(cal_out["calibrated_cosine_mmr_alpha"])
    include_triples = float(cal_cfg["alpha_3"]) > 1e-12

    regimes = [
        ("M16_k4", 16, 4, True, 3, 110),
        ("M20_k5", 20, 5, True, 2, 80),
        ("M20_k10", 20, 10, False, 0, 0),
    ]

    results_by_regime: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for reg_key, m_val, k_val, run_qbridge, q_restarts, q_maxiter in regimes:
        t0 = time.perf_counter()
        print(
            f"\n[Exp 6A] Running BEIR TREC-COVID {reg_key} (M={m_val}, k={k_val}, "
            f"n=50 -> held_out_40 + all_50, qbridge={run_qbridge})...",
            flush=True,
        )
        walk_cfg_chiral = make_scaled_chiral_config(cal_cfg, k_val)
        walk_cfg_undir = replace(walk_cfg_chiral, peierls_flux=0.0)
        sim = DickeSubspaceSimulator(m_val, k_val) if run_qbridge else None

        stage2_methods = (
            "bm25",
            "dense",
            "hybrid",
            "ppr",
            "undirected_ctqw",
            "chiral_ctqw",
        )
        stage3_methods = (
            "bm25_topk",
            "dense_topk",
            "hybrid_topk",
            "cosine_mmr_070",
            "cosine_mmr_cal",
            "ppr_topk",
            "undirected_ctqw_topk",
            "chiral_ctqw_topk",
            "greedy_marginal_mhmf",
            "one_swap_topk_init",
            "swap_sa",
            "tabu_dwave",
            "exact_cpsat",
        ) + (
            ("qbridge_p2_best1024", "qbridge_p2_mode", "qbridge_p2_expected")
            if run_qbridge
            else ()
        )

        s2_records: dict[str, list[dict[str, float]]] = {m: [] for m in stage2_methods}
        s3_records: dict[str, list[dict[str, float]]] = {m: [] for m in stage3_methods}

        for qi, rec in enumerate(all_recs):
            cands = rec["candidates"][:m_val]
            embs = doc_embs[qi, :m_val]
            rels = [int(c["rel"]) for c in cands]
            ideal = [int(g) for g in rec["qrels_summary"]["ideal_top10_gains"]]
            per_c, univ = build_query_concept_universe(cands)

            bm25 = np.array([float(c["bm25_score"]) for c in cands], dtype=np.float64)
            dense = np.array([float(c["dense_score"]) for c in cands], dtype=np.float64)
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)

            passages = make_leak_free_passages(str(rec["query_id"]), cands, embs)
            ppr_sc = run_personalized_pagerank(str(rec["question"]), passages, hybrid)
            undir_res = run_chiral_ctqw(
                str(rec["question"]), passages, hybrid, walk_cfg_undir
            )
            inst, chiral_res = build_mhmf_from_passages(
                str(rec["question"]),
                passages,
                k_val,
                walk_cfg_chiral,
                hybrid,
                instance_id=f"tc_q{rec['query_id']}_{reg_key}",
            )
            assert inst.gold_indices == ()

            for name, sc in (
                ("bm25", bm25),
                ("dense", dense),
                ("hybrid", hybrid),
                ("ppr", ppr_sc),
                ("undirected_ctqw", undir_res.chiral_passage_scores),
                ("chiral_ctqw", chiral_res.chiral_passage_scores),
            ):
                sel = select_topk_ordered(sc, k_val)
                s2_records[name].append(
                    evaluate_beir_selection(sel, rels, ideal, embs, per_c, univ, k_val)
                )

            cp_res = solve_exact_cpsat(inst, time_limit_sec=15.0)
            opt_val = float(cp_res.objective_value)
            mmr_mhmf_res = solve_greedy_mmr(inst, optimal_value=opt_val)
            topk_bits = solve_topk(inst).selected_bitstring
            one_swap_res = solve_1swap_local_search(
                inst,
                num_restarts=1,
                seed=BASE_SEED + qi,
                optimal_value=opt_val,
                initial_bitstring=topk_bits,
            )
            ssa_res = solve_swap_simulated_annealing(
                inst,
                num_reads=256,
                num_sweeps=800,
                seed=BASE_SEED + qi,
                optimal_value=opt_val,
            )
            tabu_res = solve_tabu_search(
                inst,
                num_reads=48,
                seed=BASE_SEED + qi,
                optimal_value=opt_val,
            )

            classical_selections: list[tuple[str, list[int], float]] = [
                ("bm25_topk", select_topk_ordered(bm25, k_val), 0.0),
                ("dense_topk", select_topk_ordered(dense, k_val), 0.0),
                ("hybrid_topk", select_topk_ordered(hybrid, k_val), 0.0),
                (
                    "cosine_mmr_070",
                    select_cosine_mmr_ordered(hybrid, embs, k_val, 0.70),
                    0.0,
                ),
                (
                    "cosine_mmr_cal",
                    select_cosine_mmr_ordered(hybrid, embs, k_val, mmr_cal_alpha),
                    0.0,
                ),
                ("ppr_topk", select_topk_ordered(ppr_sc, k_val), 0.0),
                (
                    "undirected_ctqw_topk",
                    select_topk_ordered(undir_res.chiral_passage_scores, k_val),
                    0.0,
                ),
                (
                    "chiral_ctqw_topk",
                    select_topk_ordered(chiral_res.chiral_passage_scores, k_val),
                    0.0,
                ),
                (
                    "greedy_marginal_mhmf",
                    order_selected_by_score(
                        bitstring_to_indices(mmr_mhmf_res.selected_bitstring),
                        inst.relevance,
                    ),
                    float(mmr_mhmf_res.objective_value),
                ),
                (
                    "one_swap_topk_init",
                    order_selected_by_score(
                        bitstring_to_indices(one_swap_res.selected_bitstring),
                        inst.relevance,
                    ),
                    float(one_swap_res.objective_value),
                ),
                (
                    "swap_sa",
                    order_selected_by_score(
                        bitstring_to_indices(ssa_res.selected_bitstring),
                        inst.relevance,
                    ),
                    float(ssa_res.objective_value),
                ),
                (
                    "tabu_dwave",
                    order_selected_by_score(
                        bitstring_to_indices(tabu_res.selected_bitstring),
                        inst.relevance,
                    ),
                    float(tabu_res.objective_value),
                ),
                (
                    "exact_cpsat",
                    order_selected_by_score(
                        bitstring_to_indices(cp_res.selected_bitstring),
                        inst.relevance,
                    ),
                    opt_val,
                ),
            ]

            for m_name, ordered_sel, pre_obj in classical_selections:
                bits = np.zeros(m_val, dtype=np.uint8)
                bits[ordered_sel] = 1
                obj_v = (
                    pre_obj
                    if m_name
                    in (
                        "greedy_marginal_mhmf",
                        "one_swap_topk_init",
                        "swap_sa",
                        "tabu_dwave",
                        "exact_cpsat",
                    )
                    else evaluate_objective(inst, bits)
                )
                met = evaluate_beir_selection(
                    ordered_sel, rels, ideal, embs, per_c, univ, k_val
                )
                met["mhmf_approx_ratio"] = compute_signed_ratio(obj_v, opt_val)
                met["mhmf_optimal_match"] = 1.0 if obj_v >= opt_val - 1e-6 else 0.0
                s3_records[m_name].append(met)

            if run_qbridge and sim is not None:
                qb_out = evaluate_qbridge_exact_subspace_beir(
                    device=device,
                    instance=inst,
                    sim=sim,
                    opt_value=opt_val,
                    rels=rels,
                    ideal_gains=ideal,
                    embeddings=embs,
                    per_doc_concepts=per_c,
                    concept_universe=univ,
                    p_layers=2,
                    include_triples=include_triples,
                    num_restarts=q_restarts,
                    maxiter=q_maxiter,
                    seed=BASE_SEED + 1000 * m_val + qi,
                )
                s3_records["qbridge_p2_best1024"].append(qb_out["best1024"])
                s3_records["qbridge_p2_mode"].append(qb_out["mode"])
                s3_records["qbridge_p2_expected"].append(qb_out["expected"])

            if (qi + 1) % 10 == 0 or qi == len(all_recs) - 1:
                print(
                    f"  [Exp 6A {reg_key}] {qi + 1}/50 done ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        primary_method = "qbridge_p2_best1024" if run_qbridge else "exact_cpsat"
        split_outputs: dict[str, Any] = {}
        for split_name, start_idx in (("held_out_40", CALIBRATION_COUNT), ("all_50", 0)):
            s2_summary = {
                m: summarize_metric_list(s2_records[m][start_idx:])
                for m in stage2_methods
            }
            s3_summary = {
                m: summarize_metric_list(s3_records[m][start_idx:])
                for m in stage3_methods
            }
            s2_sig = compute_paired_significance_bundle(
                s2_records["chiral_ctqw"][start_idx:],
                {
                    m: s2_records[m][start_idx:]
                    for m in ("bm25", "dense", "hybrid", "ppr", "undirected_ctqw")
                },
            )
            s3_sig_vs_primary = compute_paired_significance_bundle(
                s3_records[primary_method][start_idx:],
                {
                    m: s3_records[m][start_idx:]
                    for m in (
                        "bm25_topk",
                        "dense_topk",
                        "hybrid_topk",
                        "cosine_mmr_070",
                        "cosine_mmr_cal",
                        "greedy_marginal_mhmf",
                        "exact_cpsat",
                    )
                    if m != primary_method
                },
            )
            s3_sig_cpsat = compute_paired_significance_bundle(
                s3_records["exact_cpsat"][start_idx:],
                {
                    m: s3_records[m][start_idx:]
                    for m in (
                        "bm25_topk",
                        "dense_topk",
                        "hybrid_topk",
                        "cosine_mmr_070",
                        "cosine_mmr_cal",
                    )
                },
            )
            split_outputs[split_name] = {
                "n_queries": 50 - start_idx,
                "stage2_metrics": s2_summary,
                "stage3_metrics": s3_summary,
                "stage2_significance_chiral_vs_baselines": s2_sig,
                f"stage3_significance_{primary_method}_vs_baselines": s3_sig_vs_primary,
                "stage3_significance_exact_cpsat_vs_baselines": s3_sig_cpsat,
            }

            for m in stage2_methods:
                row = s2_summary[m]
                p_w_ndcg = (
                    ""
                    if m == "chiral_ctqw"
                    else round(s2_sig[m]["ndcg_at_k"]["wilcoxon"]["p_value"], 6)
                )
                p_b_dedup = (
                    ""
                    if m == "chiral_ctqw"
                    else round(s2_sig[m]["deduped_ndcg_at_k"]["bootstrap"]["p_value"], 6)
                )
                csv_rows.append(
                    {
                        "experiment_part": "exp6a_stage2",
                        "split": split_name,
                        "M": m_val,
                        "k": k_val,
                        "method": m,
                        "n_queries": 50 - start_idx,
                        "ndcg_at_k": round(row["ndcg_at_k"], 6),
                        "deduped_ndcg_at_k": round(row["deduped_ndcg_at_k"], 6),
                        "p_at_k": round(row["p_at_k"], 6),
                        "rel2_p_at_k": round(row["rel2_p_at_k"], 6),
                        "non_redundant_rel_at_k": round(row["non_redundant_rel_at_k"], 6),
                        "mean_pairwise_redundancy": round(row["mean_pairwise_redundancy"], 6),
                        "ild_diversity": round(row["ild_diversity"], 6),
                        "biomedical_concept_coverage": round(
                            row["biomedical_concept_coverage"], 6
                        ),
                        "mhmf_approx_ratio": "",
                        "cpsat_timeout_rate": "",
                        "wall_time_ms": "",
                        "compiled_cz_gates": "",
                        "routed_swaps": "",
                        "estimated_2q_fidelity": "",
                        "projected_fsim_2q_fidelity": "",
                        "survival_rate": "",
                        "rho_raw": "",
                        "rho_post": "",
                        "wilcoxon_p_ndcg_vs_primary": p_w_ndcg,
                        "bootstrap_p_dedup_vs_primary": p_b_dedup,
                    }
                )

            for m in stage3_methods:
                row = s3_summary[m]
                p_w_ndcg = ""
                p_b_dedup = ""
                if m in s3_sig_vs_primary:
                    p_w_ndcg = round(
                        s3_sig_vs_primary[m]["ndcg_at_k"]["wilcoxon"]["p_value"], 6
                    )
                    p_b_dedup = round(
                        s3_sig_vs_primary[m]["deduped_ndcg_at_k"]["bootstrap"]["p_value"],
                        6,
                    )
                csv_rows.append(
                    {
                        "experiment_part": "exp6a_stage3",
                        "split": split_name,
                        "M": m_val,
                        "k": k_val,
                        "method": m,
                        "n_queries": 50 - start_idx,
                        "ndcg_at_k": csv_val(round(row["ndcg_at_k"], 6))
                        if not math.isnan(row["ndcg_at_k"])
                        else "",
                        "deduped_ndcg_at_k": csv_val(round(row["deduped_ndcg_at_k"], 6))
                        if not math.isnan(row["deduped_ndcg_at_k"])
                        else "",
                        "p_at_k": round(row["p_at_k"], 6),
                        "rel2_p_at_k": round(row["rel2_p_at_k"], 6),
                        "non_redundant_rel_at_k": csv_val(
                            round(row["non_redundant_rel_at_k"], 6)
                        )
                        if not math.isnan(row["non_redundant_rel_at_k"])
                        else "",
                        "mean_pairwise_redundancy": round(row["mean_pairwise_redundancy"], 6),
                        "ild_diversity": round(row["ild_diversity"], 6),
                        "biomedical_concept_coverage": csv_val(
                            round(row["biomedical_concept_coverage"], 6)
                        )
                        if not math.isnan(row["biomedical_concept_coverage"])
                        else "",
                        "mhmf_approx_ratio": round(row["mhmf_approx_ratio"], 6),
                        "cpsat_timeout_rate": "",
                        "wall_time_ms": "",
                        "compiled_cz_gates": "",
                        "routed_swaps": "",
                        "estimated_2q_fidelity": "",
                        "projected_fsim_2q_fidelity": "",
                        "survival_rate": "",
                        "rho_raw": "",
                        "rho_post": "",
                        "wilcoxon_p_ndcg_vs_primary": p_w_ndcg,
                        "bootstrap_p_dedup_vs_primary": p_b_dedup,
                    }
                )

        results_by_regime[reg_key] = {
            "M": m_val,
            "k": k_val,
            "subspace_dim": int(math.comb(m_val, k_val)),
            "primary_method": primary_method,
            "runtime_seconds": float(time.perf_counter() - t0),
            "splits": split_outputs,
        }

        h40 = split_outputs["held_out_40"]["stage3_metrics"]
        print(
            f"  [Exp 6A {reg_key} held_out_40] "
            f"Dense: nDCG={h40['dense_topk']['ndcg_at_k']:.4f} dedup={h40['dense_topk']['deduped_ndcg_at_k']:.4f} "
            f"ILD={h40['dense_topk']['ild_diversity']:.4f} cov={h40['dense_topk']['biomedical_concept_coverage']:.4f} | "
            f"CosMMR: nDCG={h40['cosine_mmr_070']['ndcg_at_k']:.4f} dedup={h40['cosine_mmr_070']['deduped_ndcg_at_k']:.4f} | "
            f"{primary_method}: nDCG={h40[primary_method]['ndcg_at_k']:.4f} dedup={h40[primary_method]['deduped_ndcg_at_k']:.4f} "
            f"ILD={h40[primary_method]['ild_diversity']:.4f} cov={h40[primary_method]['biomedical_concept_coverage']:.4f} "
            f"rho={h40[primary_method]['mhmf_approx_ratio']:.4f}",
            flush=True,
        )

    return results_by_regime, csv_rows


def run_exp6b_large_m_wall_and_willow_scaling(
    device: cirq_google.GridDevice,
    heldout_10_recs: Sequence[Mapping[str, Any]],
    heldout_10_embs: np.ndarray,
    cal_out: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_all = time.perf_counter()
    cal_cfg = cal_out["selected_config"]
    w_dense = float(cal_cfg["w_dense"])
    graph = device.metadata.nx_graph
    configs = [
        (20, 5),
        (40, 5),
        (60, 8),
        (80, 8),
        (100, 10),
    ]

    per_query_solver_rows: list[dict[str, Any]] = []
    per_query_compile_rows: list[dict[str, Any]] = []
    scale_summaries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    print(
        f"\n[Exp 6B] Real-Corpus Large-M Combinatorial Wall & Willow 105Q Compilation "
        f"(10 held-out TREC-COVID queries x {configs})...",
        flush=True,
    )

    for m_val, k_val in configs:
        t_cfg = time.perf_counter()
        walk_cfg = make_scaled_chiral_config(
            cal_cfg,
            k_val,
            max_triples_override=min(12, m_val // 4),
        )
        solver_buckets: dict[str, list[dict[str, float]]] = {
            name: []
            for name in (
                "exact_cpsat_15s",
                "swap_sa",
                "tabu_dwave",
                "greedy_marginal_mhmf",
                "cosine_mmr_070",
                "dense_topk",
            )
        }
        compile_buckets: dict[str, list[dict[str, Any]]] = {
            name: []
            for name in (
                "qbridge_2d_p2",
                "qbridge_2d_p3",
                "full_dicke_p2",
                "harrigan_penalty_qubo_p2",
                "harrigan_penalty_qubo_p3",
            )
        }
        pool_rel_ge1_list: list[int] = []
        pool_rel_eq2_list: list[int] = []
        cpsat_opt_flags: list[int] = []
        swap_beats_cpsat_flags: list[int] = []

        for local_qi, rec in enumerate(heldout_10_recs):
            qid = str(rec["query_id"])
            cands = rec["candidates"][:m_val]
            embs = heldout_10_embs[local_qi, :m_val]
            rels = [int(c["rel"]) for c in cands]
            ideal = [int(g) for g in rec["qrels_summary"]["ideal_top10_gains"]]
            per_c, univ = build_query_concept_universe(cands)

            n_ge1 = sum(1 for r in rels if r >= 1)
            n_eq2 = sum(1 for r in rels if r == 2)
            pool_rel_ge1_list.append(n_ge1)
            pool_rel_eq2_list.append(n_eq2)

            bm25 = np.array([float(c["bm25_score"]) for c in cands], dtype=np.float64)
            dense = np.array([float(c["dense_score"]) for c in cands], dtype=np.float64)
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)
            passages = make_leak_free_passages(qid, cands, embs)
            inst, _ = build_mhmf_from_passages(
                str(rec["question"]),
                passages,
                k_val,
                walk_cfg,
                hybrid,
                instance_id=f"tc_6b_q{qid}_M{m_val}_k{k_val}",
            )
            assert inst.gold_indices == ()

            cp_res = solve_exact_cpsat(inst, time_limit_sec=15.0)
            cp_obj = float(cp_res.objective_value)
            ssa_res = solve_swap_simulated_annealing(
                inst,
                num_reads=256,
                num_sweeps=1000,
                seed=BASE_SEED + 100 * m_val + local_qi,
                optimal_value=cp_obj,
            )
            tabu_res = solve_tabu_search(
                inst,
                num_reads=64,
                seed=BASE_SEED + 100 * m_val + local_qi,
                optimal_value=cp_obj,
            )
            mmr_mhmf_res = solve_greedy_mmr(inst, optimal_value=cp_obj)

            t_cm0 = time.perf_counter()
            cos_mmr_sel = select_cosine_mmr_ordered(hybrid, embs, k_val, 0.70)
            cm_ms = (time.perf_counter() - t_cm0) * 1000.0
            cm_bits = np.zeros(m_val, dtype=np.uint8)
            cm_bits[cos_mmr_sel] = 1
            cm_obj = evaluate_objective(inst, cm_bits)

            t_dn0 = time.perf_counter()
            dn_sel = select_topk_ordered(dense, k_val)
            dn_ms = (time.perf_counter() - t_dn0) * 1000.0
            dn_bits = np.zeros(m_val, dtype=np.uint8)
            dn_bits[dn_sel] = 1
            dn_obj = evaluate_objective(inst, dn_bits)

            best_known = max(
                cp_obj,
                float(ssa_res.objective_value),
                float(tabu_res.objective_value),
                float(mmr_mhmf_res.objective_value),
                cm_obj,
                dn_obj,
            )
            cpsat_opt_flags.append(1 if cp_res.is_optimal else 0)
            swap_beats_cpsat_flags.append(
                1 if float(ssa_res.objective_value) > cp_obj + 1e-6 else 0
            )

            solver_entries = [
                (
                    "exact_cpsat_15s",
                    order_selected_by_score(
                        bitstring_to_indices(cp_res.selected_bitstring), inst.relevance
                    ),
                    cp_obj,
                    float(cp_res.wall_time_ms),
                    bool(cp_res.is_optimal),
                    int(cp_res.evaluations_or_reads),
                ),
                (
                    "swap_sa",
                    order_selected_by_score(
                        bitstring_to_indices(ssa_res.selected_bitstring), inst.relevance
                    ),
                    float(ssa_res.objective_value),
                    float(ssa_res.wall_time_ms),
                    bool(float(ssa_res.objective_value) >= best_known - 1e-6),
                    int(ssa_res.evaluations_or_reads),
                ),
                (
                    "tabu_dwave",
                    order_selected_by_score(
                        bitstring_to_indices(tabu_res.selected_bitstring), inst.relevance
                    ),
                    float(tabu_res.objective_value),
                    float(tabu_res.wall_time_ms),
                    bool(float(tabu_res.objective_value) >= best_known - 1e-6),
                    int(tabu_res.evaluations_or_reads),
                ),
                (
                    "greedy_marginal_mhmf",
                    order_selected_by_score(
                        bitstring_to_indices(mmr_mhmf_res.selected_bitstring),
                        inst.relevance,
                    ),
                    float(mmr_mhmf_res.objective_value),
                    float(mmr_mhmf_res.wall_time_ms),
                    bool(float(mmr_mhmf_res.objective_value) >= best_known - 1e-6),
                    int(mmr_mhmf_res.evaluations_or_reads),
                ),
                ("cosine_mmr_070", cos_mmr_sel, float(cm_obj), cm_ms, False, 0),
                ("dense_topk", dn_sel, float(dn_obj), dn_ms, False, 0),
            ]

            for s_name, sel_ord, obj_v, wall_ms, is_opt_f, evals_n in solver_entries:
                ir_m = evaluate_beir_selection(
                    sel_ord, rels, ideal, embs, per_c, univ, k_val
                )
                row_s = {
                    "query_id": qid,
                    "M": m_val,
                    "k": k_val,
                    "pool_rel_ge1": n_ge1,
                    "pool_rel_eq2": n_eq2,
                    "method": s_name,
                    "objective_value": float(obj_v),
                    "ratio_vs_cpsat": compute_signed_ratio(obj_v, cp_obj),
                    "ratio_vs_best_known": compute_signed_ratio(obj_v, best_known),
                    "is_optimal_or_best": 1.0 if is_opt_f else 0.0,
                    "wall_time_ms": float(wall_ms),
                    "branches_or_reads": float(evals_n),
                    **ir_m,
                }
                solver_buckets[s_name].append(row_s)
                per_query_solver_rows.append(row_s)

            folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
            buckets = partition_bridge_aware_buckets(inst)
            grid_qubits, trees, phys_edges = place_bridge_aware_2d_grid(
                device, inst, buckets
            )
            inter_c, intra_c = build_2d_grid_mixer_coloring(phys_edges, buckets)

            fid_ref_err = None
            for p_l in (2, 3):
                t_c0 = time.perf_counter()
                spec_2d = QBridgeCircuitSpec(
                    num_qubits=m_val,
                    budget_k=k_val,
                    p_layers=p_l,
                    buckets=buckets,
                    inter_edge_colors=inter_c,
                    intra_edge_colors=intra_c,
                    long_range_cost_edges=(),
                    use_chiral_cd=True,
                    use_stratified_w=True,
                    include_triples=False,
                    param_mode="4p",
                )
                circ_2d = build_qbridge_circuit(
                    folded,
                    grid_qubits,
                    initial_adiabatic_cd_params(p_l, "4p"),
                    spec_2d,
                    bucket_trees=trees,
                    measure=True,
                )
                l2q = count_logical_2q(circ_2d)
                comp_2d, sw_2d = compile_for_google_processor(circ_2d, "willow_pink")
                assert_willow_cz_native(comp_2d)
                proj_fsim = l2q + sw_2d
                fid = estimate_compiled_fidelity(
                    comp_2d,
                    "willow_pink",
                    projected_fsim_gates=proj_fsim,
                    projected_fsim_error=PROJECTED_FSIM_ERR,
                )
                if fid_ref_err is None:
                    fid_ref_err = (
                        float(fid["median_2q_pauli_error"]),
                        float(fid["median_1q_pauli_error"]),
                        float(fid["median_readout_error"]),
                    )
                c_rec = {
                    "query_id": qid,
                    "M": m_val,
                    "k": k_val,
                    "p_layers": p_l,
                    "method": f"qbridge_2d_p{p_l}",
                    "compilation_mode": "live_willow_pink_validate_circuit",
                    "compiled_cz_gates": int(fid["compiled_2q_gates"]),
                    "compiled_1q_gates": int(fid["compiled_1q_gates"]),
                    "compiled_depth": int(fid["compiled_depth"]),
                    "routed_swap_count": int(sw_2d),
                    "estimated_2q_fidelity": float(fid["estimated_2q_fidelity"]),
                    "estimated_total_fidelity": float(fid["estimated_total_fidelity"]),
                    "projected_fsim_gates": int(proj_fsim),
                    "projected_fsim_2q_fidelity": float(fid["projected_fsim_fidelity"]),
                    "compile_time_s": float(time.perf_counter() - t_c0),
                }
                compile_buckets[f"qbridge_2d_p{p_l}"].append(c_rec)
                per_query_compile_rows.append(c_rec)

            t_fd0 = time.perf_counter()
            spec_fd = QBridgeCircuitSpec(
                num_qubits=m_val,
                budget_k=k_val,
                p_layers=2,
                buckets=buckets,
                inter_edge_colors=inter_c,
                intra_edge_colors=intra_c,
                long_range_cost_edges=(),
                use_chiral_cd=False,
                use_stratified_w=False,
                include_triples=False,
                param_mode="2p",
            )
            circ_fd = build_qbridge_circuit(
                folded,
                grid_qubits,
                initial_adiabatic_cd_params(2, "2p"),
                spec_fd,
                measure=True,
            )
            l2q_fd = count_logical_2q(circ_fd)
            comp_fd, sw_fd = compile_for_google_processor(circ_fd, "willow_pink")
            assert_willow_cz_native(comp_fd)
            proj_fd = l2q_fd + sw_fd
            fid_fd = estimate_compiled_fidelity(
                comp_fd,
                "willow_pink",
                projected_fsim_gates=proj_fd,
                projected_fsim_error=PROJECTED_FSIM_ERR,
            )
            fd_rec = {
                "query_id": qid,
                "M": m_val,
                "k": k_val,
                "p_layers": 2,
                "method": "full_dicke_p2",
                "compilation_mode": "live_willow_pink_validate_circuit",
                "compiled_cz_gates": int(fid_fd["compiled_2q_gates"]),
                "compiled_1q_gates": int(fid_fd["compiled_1q_gates"]),
                "compiled_depth": int(fid_fd["compiled_depth"]),
                "routed_swap_count": int(sw_fd),
                "estimated_2q_fidelity": float(fid_fd["estimated_2q_fidelity"]),
                "estimated_total_fidelity": float(fid_fd["estimated_total_fidelity"]),
                "projected_fsim_gates": int(proj_fd),
                "projected_fsim_2q_fidelity": float(fid_fd["projected_fsim_fidelity"]),
                "compile_time_s": float(time.perf_counter() - t_fd0),
            }
            compile_buckets["full_dicke_p2"].append(fd_rec)
            per_query_compile_rows.append(fd_rec)

            snake = find_grid_snake_path(graph, m_val)
            med_2q, med_1q, med_ro = fid_ref_err
            for p_l in (2, 3):
                t_h0 = time.perf_counter()
                if snake is not None:
                    circ_har, pair_ops = build_harrigan_swap_network_circuit(snake, p_l)
                    comp_har, sw_extra = compile_for_google_processor(
                        circ_har, "willow_pink"
                    )
                    assert_willow_cz_native(comp_har)
                    tot_sw = pair_ops + sw_extra
                    proj_h = pair_ops + sw_extra
                    fid_h = estimate_compiled_fidelity(
                        comp_har,
                        "willow_pink",
                        projected_fsim_gates=proj_h,
                        projected_fsim_error=PROJECTED_FSIM_ERR,
                    )
                    h_rec = {
                        "query_id": qid,
                        "M": m_val,
                        "k": k_val,
                        "p_layers": p_l,
                        "method": f"harrigan_penalty_qubo_p{p_l}",
                        "compilation_mode": "live_willow_pink_harrigan_swap_network_validate_circuit",
                        "compiled_cz_gates": int(fid_h["compiled_2q_gates"]),
                        "compiled_1q_gates": int(fid_h["compiled_1q_gates"]),
                        "compiled_depth": int(fid_h["compiled_depth"]),
                        "routed_swap_count": int(tot_sw),
                        "estimated_2q_fidelity": float(fid_h["estimated_2q_fidelity"]),
                        "estimated_total_fidelity": float(fid_h["estimated_total_fidelity"]),
                        "projected_fsim_gates": int(proj_h),
                        "projected_fsim_2q_fidelity": float(fid_h["projected_fsim_fidelity"]),
                        "compile_time_s": float(time.perf_counter() - t_h0),
                    }
                else:
                    pair_ops = p_l * (m_val * (m_val - 1) // 2)
                    har_cz = 3 * pair_ops
                    har_1q = 2 * m_val * p_l + m_val
                    har_depth = p_l * (3 * m_val + 2)
                    har_2q_fid = float((1.0 - med_2q) ** har_cz)
                    har_tot_fid = float(
                        har_2q_fid
                        * ((1.0 - med_1q) ** har_1q)
                        * ((1.0 - med_ro) ** m_val)
                    )
                    har_fsim_fid = float((1.0 - PROJECTED_FSIM_ERR) ** pair_ops)
                    h_rec = {
                        "query_id": qid,
                        "M": m_val,
                        "k": k_val,
                        "p_layers": p_l,
                        "method": f"harrigan_penalty_qubo_p{p_l}",
                        "compilation_mode": "harrigan_swap_network_exact_lower_bound_3cz_per_pair",
                        "compiled_cz_gates": int(har_cz),
                        "compiled_1q_gates": int(har_1q),
                        "compiled_depth": int(har_depth),
                        "routed_swap_count": int(pair_ops),
                        "estimated_2q_fidelity": har_2q_fid,
                        "estimated_total_fidelity": har_tot_fid,
                        "projected_fsim_gates": int(pair_ops),
                        "projected_fsim_2q_fidelity": har_fsim_fid,
                        "compile_time_s": float(time.perf_counter() - t_h0),
                    }
                compile_buckets[f"harrigan_penalty_qubo_p{p_l}"].append(h_rec)
                per_query_compile_rows.append(h_rec)

        solver_agg: dict[str, Any] = {}
        for s_name, rows_s in solver_buckets.items():
            solver_agg[s_name] = {
                "objective_value_mean": float(np.mean([r["objective_value"] for r in rows_s])),
                "ratio_vs_cpsat_mean": float(np.mean([r["ratio_vs_cpsat"] for r in rows_s])),
                "ratio_vs_best_known_mean": float(
                    np.mean([r["ratio_vs_best_known"] for r in rows_s])
                ),
                "is_optimal_or_best_rate": float(
                    np.mean([r["is_optimal_or_best"] for r in rows_s])
                ),
                "wall_time_ms_mean": float(np.mean([r["wall_time_ms"] for r in rows_s])),
                "wall_time_ms_median": float(np.median([r["wall_time_ms"] for r in rows_s])),
                "ndcg_at_k": float(np.mean([r["ndcg_at_k"] for r in rows_s])),
                "deduped_ndcg_at_k": float(np.mean([r["deduped_ndcg_at_k"] for r in rows_s])),
                "p_at_k": float(np.mean([r["p_at_k"] for r in rows_s])),
                "rel2_p_at_k": float(np.mean([r["rel2_p_at_k"] for r in rows_s])),
                "non_redundant_rel_at_k": float(
                    np.mean([r["non_redundant_rel_at_k"] for r in rows_s])
                ),
                "mean_pairwise_redundancy": float(
                    np.mean([r["mean_pairwise_redundancy"] for r in rows_s])
                ),
                "ild_diversity": float(np.mean([r["ild_diversity"] for r in rows_s])),
                "biomedical_concept_coverage": float(
                    np.mean([r["biomedical_concept_coverage"] for r in rows_s])
                ),
            }
            csv_rows.append(
                {
                    "experiment_part": "exp6b_large_m_solvers",
                    "split": "held_out_10",
                    "M": m_val,
                    "k": k_val,
                    "method": s_name,
                    "n_queries": len(rows_s),
                    "ndcg_at_k": round(solver_agg[s_name]["ndcg_at_k"], 6),
                    "deduped_ndcg_at_k": round(solver_agg[s_name]["deduped_ndcg_at_k"], 6),
                    "p_at_k": round(solver_agg[s_name]["p_at_k"], 6),
                    "rel2_p_at_k": round(solver_agg[s_name]["rel2_p_at_k"], 6),
                    "non_redundant_rel_at_k": round(
                        solver_agg[s_name]["non_redundant_rel_at_k"], 6
                    ),
                    "mean_pairwise_redundancy": round(
                        solver_agg[s_name]["mean_pairwise_redundancy"], 6
                    ),
                    "ild_diversity": round(solver_agg[s_name]["ild_diversity"], 6),
                    "biomedical_concept_coverage": round(
                        solver_agg[s_name]["biomedical_concept_coverage"], 6
                    ),
                    "mhmf_approx_ratio": round(solver_agg[s_name]["ratio_vs_cpsat_mean"], 6),
                    "cpsat_timeout_rate": round(1.0 - float(np.mean(cpsat_opt_flags)), 6)
                    if s_name == "exact_cpsat_15s"
                    else "",
                    "wall_time_ms": round(solver_agg[s_name]["wall_time_ms_mean"], 3),
                    "compiled_cz_gates": "",
                    "routed_swaps": "",
                    "estimated_2q_fidelity": "",
                    "projected_fsim_2q_fidelity": "",
                    "survival_rate": "",
                    "rho_raw": "",
                    "rho_post": "",
                    "wilcoxon_p_ndcg_vs_primary": "",
                    "bootstrap_p_dedup_vs_primary": "",
                }
            )

        compile_agg: dict[str, Any] = {}
        for c_name, rows_c in compile_buckets.items():
            compile_agg[c_name] = {
                "compilation_mode": str(rows_c[0]["compilation_mode"]),
                "p_layers": int(rows_c[0]["p_layers"]),
                "compiled_cz_gates_mean": float(
                    np.mean([r["compiled_cz_gates"] for r in rows_c])
                ),
                "compiled_1q_gates_mean": float(
                    np.mean([r["compiled_1q_gates"] for r in rows_c])
                ),
                "compiled_depth_mean": float(
                    np.mean([r["compiled_depth"] for r in rows_c])
                ),
                "routed_swap_count_mean": float(
                    np.mean([r["routed_swap_count"] for r in rows_c])
                ),
                "estimated_2q_fidelity_mean": float(
                    np.mean([r["estimated_2q_fidelity"] for r in rows_c])
                ),
                "estimated_total_fidelity_mean": float(
                    np.mean([r["estimated_total_fidelity"] for r in rows_c])
                ),
                "projected_fsim_gates_mean": float(
                    np.mean([r["projected_fsim_gates"] for r in rows_c])
                ),
                "projected_fsim_2q_fidelity_mean": float(
                    np.mean([r["projected_fsim_2q_fidelity"] for r in rows_c])
                ),
                "compile_time_s_mean": float(
                    np.mean([r["compile_time_s"] for r in rows_c])
                ),
            }
            csv_rows.append(
                {
                    "experiment_part": "exp6b_willow_compilation",
                    "split": "held_out_10",
                    "M": m_val,
                    "k": k_val,
                    "method": c_name,
                    "n_queries": len(rows_c),
                    "ndcg_at_k": "",
                    "deduped_ndcg_at_k": "",
                    "p_at_k": "",
                    "rel2_p_at_k": "",
                    "non_redundant_rel_at_k": "",
                    "mean_pairwise_redundancy": "",
                    "ild_diversity": "",
                    "biomedical_concept_coverage": "",
                    "mhmf_approx_ratio": "",
                    "cpsat_timeout_rate": "",
                    "wall_time_ms": round(compile_agg[c_name]["compile_time_s_mean"] * 1000.0, 2),
                    "compiled_cz_gates": round(
                        compile_agg[c_name]["compiled_cz_gates_mean"], 2
                    ),
                    "routed_swaps": round(
                        compile_agg[c_name]["routed_swap_count_mean"], 2
                    ),
                    "estimated_2q_fidelity": compile_agg[c_name]["estimated_2q_fidelity_mean"],
                    "projected_fsim_2q_fidelity": compile_agg[c_name][
                        "projected_fsim_2q_fidelity_mean"
                    ],
                    "survival_rate": "",
                    "rho_raw": "",
                    "rho_post": "",
                    "wilcoxon_p_ndcg_vs_primary": "",
                    "bootstrap_p_dedup_vs_primary": "",
                }
            )

        timeout_rate = 1.0 - float(np.mean(cpsat_opt_flags))
        swap_beat_rate = float(np.mean(swap_beats_cpsat_flags))
        scale_summaries.append(
            {
                "M": m_val,
                "k": k_val,
                "subspace_dim": int(math.comb(m_val, k_val)),
                "n_queries": len(heldout_10_recs),
                "pool_gold_rel_ge1_mean": float(np.mean(pool_rel_ge1_list)),
                "pool_gold_rel_ge1_min": int(min(pool_rel_ge1_list)),
                "pool_gold_rel_ge1_max": int(max(pool_rel_ge1_list)),
                "pool_gold_rel_eq2_mean": float(np.mean(pool_rel_eq2_list)),
                "pool_gold_rel_eq2_min": int(min(pool_rel_eq2_list)),
                "pool_gold_rel_eq2_max": int(max(pool_rel_eq2_list)),
                "cpsat_optimal_rate": float(np.mean(cpsat_opt_flags)),
                "cpsat_timeout_rate": timeout_rate,
                "swap_sa_beats_cpsat_rate": swap_beat_rate,
                "cz_reduction_p2_vs_harrigan": compile_agg["harrigan_penalty_qubo_p2"][
                    "compiled_cz_gates_mean"
                ]
                / max(compile_agg["qbridge_2d_p2"]["compiled_cz_gates_mean"], 1e-9),
                "cz_reduction_p3_vs_harrigan": compile_agg["harrigan_penalty_qubo_p3"][
                    "compiled_cz_gates_mean"
                ]
                / max(compile_agg["qbridge_2d_p3"]["compiled_cz_gates_mean"], 1e-9),
                "cz_reduction_p2_vs_full_dicke": compile_agg["full_dicke_p2"][
                    "compiled_cz_gates_mean"
                ]
                / max(compile_agg["qbridge_2d_p2"]["compiled_cz_gates_mean"], 1e-9),
                "solvers": solver_agg,
                "willow_compilation": compile_agg,
                "scale_runtime_seconds": float(time.perf_counter() - t_cfg),
            }
        )
        print(
            f"  [Exp 6B M={m_val:3d} k={k_val:2d}] gold(rel>=1)={np.mean(pool_rel_ge1_list):.1f} "
            f"(rel=2:{np.mean(pool_rel_eq2_list):.1f}) | "
            f"CP-SAT timeout={timeout_rate*100:.0f}% ({solver_agg['exact_cpsat_15s']['wall_time_ms_mean']:.0f}ms) | "
            f"Swap-SA={solver_agg['swap_sa']['wall_time_ms_mean']:.1f}ms ratio_vs_cp={solver_agg['swap_sa']['ratio_vs_cpsat_mean']:.4f} "
            f"beats_cp={swap_beat_rate*100:.0f}% | "
            f"Willow p=2 CZ: QB={compile_agg['qbridge_2d_p2']['compiled_cz_gates_mean']:.0f} (sw=0, 2Qfid={compile_agg['qbridge_2d_p2']['estimated_2q_fidelity_mean']:.4f}, fSimFid={compile_agg['qbridge_2d_p2']['projected_fsim_2q_fidelity_mean']:.4f}) "
            f"vs FullDicke={compile_agg['full_dicke_p2']['compiled_cz_gates_mean']:.0f} "
            f"vs Harrigan={compile_agg['harrigan_penalty_qubo_p2']['compiled_cz_gates_mean']:.0f}",
            flush=True,
        )

    return (
        {
            "heldout_query_ids": [str(r["query_id"]) for r in heldout_10_recs],
            "cpsat_time_limit_sec": 15.0,
            "processor_id": "willow_pink",
            "target_gateset": "GoogleCZTargetGateset",
            "projected_fsim_error": PROJECTED_FSIM_ERR,
            "total_runtime_seconds": float(time.perf_counter() - t_all),
            "scale_summaries": scale_summaries,
            "per_query_solvers": per_query_solver_rows,
            "per_query_compilation": per_query_compile_rows,
        },
        csv_rows,
    )


def execute_willow_noisy_beir(
    circuit: cirq.Circuit,
    instance: MHMFInstance,
    optimal_value: float,
    rels: Sequence[int],
    ideal_gains: Sequence[int],
    embeddings: np.ndarray,
    per_doc_concepts: Sequence[set[str]],
    concept_universe: set[str],
    num_shots: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    logical_2q = count_logical_2q(circuit)
    compiled, routed_swaps = compile_for_google_processor(circuit, "willow_pink")
    assert_willow_cz_native(compiled)

    qsim_opts = qsimcirq.QSimOptions(cpu_threads=CPU_THREADS)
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
    proj_fsim = int(logical_2q + routed_swaps)
    fid = estimate_compiled_fidelity(
        compiled,
        processor_id="willow_pink",
        projected_fsim_gates=proj_fsim,
        projected_fsim_error=PROJECTED_FSIM_ERR,
    )

    k = int(instance.budget_k)
    weights = np.sum(samples, axis=1)
    valid_mask = weights == k

    raw_counts = Counter(tuple(int(b) for b in row) for row in samples)
    mode_raw_bits, mode_raw_cnt = raw_counts.most_common(1)[0]
    mode_raw_valid_flag = int(sum(mode_raw_bits)) == k

    best_bits = tuple(qvm_stats["best_of_shots_bitstring"])
    best_sel = order_selected_by_score(bitstring_to_indices(best_bits), instance.relevance)

    if int(qvm_stats["valid_shots"]) > 0:
        valid_samples = samples[valid_mask]
        valid_counts = Counter(tuple(int(b) for b in row) for row in valid_samples)
        mode_valid_bits, mode_valid_cnt = valid_counts.most_common(1)[0]
        mode_valid_sel = order_selected_by_score(
            bitstring_to_indices(mode_valid_bits), instance.relevance
        )
        best_ir = evaluate_beir_selection(
            best_sel, rels, ideal_gains, embeddings, per_doc_concepts, concept_universe, k
        )
        mode_valid_ir = evaluate_beir_selection(
            mode_valid_sel,
            rels,
            ideal_gains,
            embeddings,
            per_doc_concepts,
            concept_universe,
            k,
        )
        rel_arr = np.asarray(rels, dtype=np.float64)
        valid_f = valid_samples.astype(np.float64)
        exp_post_p = float(np.mean((valid_f @ (rel_arr >= 1).astype(np.float64)) / float(k)))
        exp_post_r2 = float(np.mean((valid_f @ (rel_arr == 2).astype(np.float64)) / float(k)))
    else:
        mode_valid_cnt = 0
        mode_valid_sel = []
        best_ir = evaluate_beir_selection(
            [], rels, ideal_gains, embeddings, per_doc_concepts, concept_universe, k
        )
        mode_valid_ir = dict(best_ir)
        exp_post_p = 0.0
        exp_post_r2 = 0.0

    return {
        "compiled_cz_gates": int(fid["compiled_2q_gates"]),
        "compiled_1q_gates": int(fid["compiled_1q_gates"]),
        "compiled_depth": int(fid["compiled_depth"]),
        "routed_swap_count": int(routed_swaps),
        "projected_continuous_fsim_gates": proj_fsim,
        "estimated_2q_fidelity": float(fid["estimated_2q_fidelity"]),
        "projected_fsim_2q_fidelity": float(fid["projected_fsim_fidelity"]),
        "total_shots": int(num_shots),
        "valid_shots": int(qvm_stats["valid_shots"]),
        "survival_rate": float(qvm_stats["postselection_survival_rate"]),
        "rho_raw": float(qvm_stats["raw_approx_ratio"]),
        "rho_post": float(qvm_stats["postselected_approx_ratio"]),
        "best_shot_ratio": float(qvm_stats["best_of_shots_approx_ratio"]),
        "optimal_hit_prob": float(qvm_stats["optimal_hit_probability"]),
        "best_shot_ir": best_ir,
        "mode_valid_ir": mode_valid_ir,
        "mode_raw_is_valid": bool(mode_raw_valid_flag),
        "mode_raw_count": int(mode_raw_cnt),
        "mode_valid_count": int(mode_valid_cnt),
        "expected_postselected_p_at_k": exp_post_p,
        "expected_postselected_rel2_p_at_k": exp_post_r2,
        "best_selected_indices": list(best_sel),
        "mode_valid_selected_indices": list(mode_valid_sel),
        "runtime_seconds": float(runtime_sec),
    }


def run_exp6c_live_willow_qvm(
    device: cirq_google.GridDevice,
    heldout_10_recs: Sequence[Mapping[str, Any]],
    heldout_10_embs: np.ndarray,
    cal_out: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_all = time.perf_counter()
    cal_cfg = cal_out["selected_config"]
    w_dense = float(cal_cfg["w_dense"])
    include_triples = float(cal_cfg["alpha_3"]) > 1e-12

    configs = [
        ("M12_k3", 12, 3, 3, 120, 3, 70),
        ("M16_k4", 16, 4, 3, 100, 2, 50),
    ]

    regimes_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    all_walkthrough_pool: list[dict[str, Any]] = []

    for reg_key, m_val, k_val, qb_restarts, qb_maxiter, pq_restarts, pq_maxiter in configs:
        t_reg = time.perf_counter()
        print(
            f"\n[Exp 6C] Live willow_pink Noisy QVM on 10 held-out BEIR TREC-COVID queries "
            f"({reg_key}, {NUM_SHOTS} un-polished shots)...",
            flush=True,
        )
        walk_cfg = make_scaled_chiral_config(
            cal_cfg,
            k_val,
            max_triples_override=3 if include_triples else 0,
        )
        per_q_rows: list[dict[str, Any]] = []

        for local_qi, rec in enumerate(heldout_10_recs):
            qid = str(rec["query_id"])
            cands = rec["candidates"][:m_val]
            embs = heldout_10_embs[local_qi, :m_val]
            rels = [int(c["rel"]) for c in cands]
            ideal = [int(g) for g in rec["qrels_summary"]["ideal_top10_gains"]]
            per_c, univ = build_query_concept_universe(cands)

            bm25 = np.array([float(c["bm25_score"]) for c in cands], dtype=np.float64)
            dense = np.array([float(c["dense_score"]) for c in cands], dtype=np.float64)
            hybrid = compute_hybrid_scores(dense, bm25, w_dense)
            passages = make_leak_free_passages(qid, cands, embs)
            inst, _ = build_mhmf_from_passages(
                str(rec["question"]),
                passages,
                k_val,
                walk_cfg,
                hybrid,
                instance_id=f"tc_6c_q{qid}_{reg_key}",
            )
            assert inst.gold_indices == ()

            cp_res = solve_exact_cpsat(inst, time_limit_sec=15.0)
            opt_val = float(cp_res.objective_value)
            cp_sel = order_selected_by_score(
                bitstring_to_indices(cp_res.selected_bitstring), inst.relevance
            )
            dense_sel = select_topk_ordered(dense, k_val)
            mmr_sel = select_cosine_mmr_ordered(hybrid, embs, k_val, 0.70)

            folded = build_folded_hamiltonian(inst, max_degree=6, normalize=True)
            spec_hw, grid_qubits, trees = build_subspace_qbridge_spec(
                device=device,
                instance=inst,
                folded=folded,
                p_layers=2,
                include_triples=include_triples,
                long_edge_limit=0,
            )
            opt_qb = optimize_qbridge_parameters(
                instance=inst,
                folded=folded,
                spec=spec_hw,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=qb_restarts,
                maxiter=qb_maxiter,
                seed=BASE_SEED + 20000 + 100 * m_val + local_qi,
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
            qb_qvm = execute_willow_noisy_beir(
                circuit=circ_qb,
                instance=inst,
                optimal_value=opt_val,
                rels=rels,
                ideal_gains=ideal,
                embeddings=embs,
                per_doc_concepts=per_c,
                concept_universe=univ,
                num_shots=NUM_SHOTS,
                seed=BASE_SEED + 30000 + 100 * m_val + local_qi,
            )

            q_mat, pen_w = to_penalty_qubo(inst, penalty_multiplier=1.25)
            opt_pq = optimize_penalty_qubo_parameters(
                instance=inst,
                qubo_matrix=q_mat,
                p_layers=2,
                objective_mode="cvar",
                cvar_alpha=0.20,
                num_restarts=pq_restarts,
                maxiter=pq_maxiter,
                seed=BASE_SEED + 40000 + 100 * m_val + local_qi,
            )
            circ_pq = build_penalty_qubo_x_qaoa_circuit(
                qubo_matrix=q_mat,
                qubits=grid_qubits,
                params=opt_pq.best_params,
                p_layers=2,
                measure=True,
                measurement_key="m",
            )
            pq_qvm = execute_willow_noisy_beir(
                circuit=circ_pq,
                instance=inst,
                optimal_value=opt_val,
                rels=rels,
                ideal_gains=ideal,
                embeddings=embs,
                per_doc_concepts=per_c,
                concept_universe=univ,
                num_shots=NUM_SHOTS,
                seed=BASE_SEED + 50000 + 100 * m_val + local_qi,
            )

            dense_ir = evaluate_beir_selection(
                dense_sel, rels, ideal, embs, per_c, univ, k_val
            )
            mmr_ir = evaluate_beir_selection(
                mmr_sel, rels, ideal, embs, per_c, univ, k_val
            )
            cp_ir = evaluate_beir_selection(
                cp_sel, rels, ideal, embs, per_c, univ, k_val
            )

            row_q = {
                "query_id": qid,
                "question": str(rec["question"]),
                "short_query": str(rec["short_query"]),
                "narrative": str(rec["narrative"]),
                "M": m_val,
                "k": k_val,
                "pool_rel_ge1": sum(1 for r in rels if r >= 1),
                "pool_rel_eq2": sum(1 for r in rels if r == 2),
                "penalty_qubo_weight": float(pen_w),
                "dense_ir": dense_ir,
                "cosine_mmr_070_ir": mmr_ir,
                "exact_cpsat_ir": cp_ir,
                "qbridge_willow": qb_qvm,
                "penalty_qubo_willow": pq_qvm,
                "dense_docs": [
                    {
                        "idx": i,
                        "doc_id": str(cands[i]["doc_id"]),
                        "title": str(cands[i]["title"]),
                        "rel": int(cands[i]["rel"]),
                    }
                    for i in dense_sel
                ],
                "mmr_docs": [
                    {
                        "idx": i,
                        "doc_id": str(cands[i]["doc_id"]),
                        "title": str(cands[i]["title"]),
                        "rel": int(cands[i]["rel"]),
                    }
                    for i in mmr_sel
                ],
                "qbridge_best_docs": [
                    {
                        "idx": i,
                        "doc_id": str(cands[i]["doc_id"]),
                        "title": str(cands[i]["title"]),
                        "rel": int(cands[i]["rel"]),
                    }
                    for i in qb_qvm["best_selected_indices"]
                ],
                "qbridge_mode_docs": [
                    {
                        "idx": i,
                        "doc_id": str(cands[i]["doc_id"]),
                        "title": str(cands[i]["title"]),
                        "rel": int(cands[i]["rel"]),
                    }
                    for i in qb_qvm["mode_valid_selected_indices"]
                ],
                "penalty_qubo_best_docs": [
                    {
                        "idx": i,
                        "doc_id": str(cands[i]["doc_id"]),
                        "title": str(cands[i]["title"]),
                        "rel": int(cands[i]["rel"]),
                    }
                    for i in pq_qvm["best_selected_indices"]
                ],
            }
            per_q_rows.append(row_q)
            if m_val == 16:
                all_walkthrough_pool.append(row_q)

            print(
                f"  [6C {reg_key} {local_qi + 1:02d}/10 q={qid}] "
                f"QB: CZ={qb_qvm['compiled_cz_gates']} sw={qb_qvm['routed_swap_count']} "
                f"surv={qb_qvm['survival_rate']:.3f} rhoRaw={qb_qvm['rho_raw']:.3f} "
                f"rhoPost={qb_qvm['rho_post']:.3f} bestR={qb_qvm['best_shot_ratio']:.3f} "
                f"nDCG={qb_qvm['best_shot_ir']['ndcg_at_k']:.3f} dedup={qb_qvm['best_shot_ir']['deduped_ndcg_at_k']:.3f} | "
                f"PenQUBO: CZ={pq_qvm['compiled_cz_gates']} sw={pq_qvm['routed_swap_count']} "
                f"surv={pq_qvm['survival_rate']:.3f} rhoRaw={pq_qvm['rho_raw']:.3f} "
                f"rhoPost={pq_qvm['rho_post']:.3f} bestR={pq_qvm['best_shot_ratio']:.3f} "
                f"nDCG={pq_qvm['best_shot_ir']['ndcg_at_k']:.3f}",
                flush=True,
            )

        def agg_qvm_method(key_name: str) -> dict[str, Any]:
            items = [r[key_name] for r in per_q_rows]
            hw_keys = (
                "compiled_cz_gates",
                "compiled_1q_gates",
                "compiled_depth",
                "routed_swap_count",
                "projected_continuous_fsim_gates",
                "estimated_2q_fidelity",
                "projected_fsim_2q_fidelity",
                "valid_shots",
                "survival_rate",
                "rho_raw",
                "rho_post",
                "best_shot_ratio",
                "optimal_hit_prob",
                "expected_postselected_p_at_k",
                "expected_postselected_rel2_p_at_k",
                "runtime_seconds",
            )
            agg_hw = {k: float(np.mean([x[k] for x in items])) for k in hw_keys}
            agg_best = summarize_metric_list([x["best_shot_ir"] for x in items])
            agg_mode = summarize_metric_list([x["mode_valid_ir"] for x in items])
            return {
                **agg_hw,
                "mode_raw_valid_rate": float(
                    np.mean([1.0 if x["mode_raw_is_valid"] else 0.0 for x in items])
                ),
                "best_shot_ir": agg_best,
                "mode_valid_ir": agg_mode,
            }

        qb_agg = agg_qvm_method("qbridge_willow")
        pq_agg = agg_qvm_method("penalty_qubo_willow")
        dn_agg = summarize_metric_list([r["dense_ir"] for r in per_q_rows])
        mmr_agg = summarize_metric_list([r["cosine_mmr_070_ir"] for r in per_q_rows])
        cp_agg = summarize_metric_list([r["exact_cpsat_ir"] for r in per_q_rows])

        sig_6c = {
            "survival_rate_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["survival_rate"] for r in per_q_rows],
                [r["penalty_qubo_willow"]["survival_rate"] for r in per_q_rows],
            ),
            "rho_raw_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["rho_raw"] for r in per_q_rows],
                [r["penalty_qubo_willow"]["rho_raw"] for r in per_q_rows],
            ),
            "rho_post_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["rho_post"] for r in per_q_rows],
                [r["penalty_qubo_willow"]["rho_post"] for r in per_q_rows],
            ),
            "best_shot_ratio_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["best_shot_ratio"] for r in per_q_rows],
                [r["penalty_qubo_willow"]["best_shot_ratio"] for r in per_q_rows],
            ),
            "qb_best_vs_dense_dedup_ndcg_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["best_shot_ir"]["deduped_ndcg_at_k"] for r in per_q_rows],
                [r["dense_ir"]["deduped_ndcg_at_k"] for r in per_q_rows],
            ),
            "qb_best_vs_dense_ild_wilcoxon": paired_wilcoxon_test(
                [r["qbridge_willow"]["best_shot_ir"]["ild_diversity"] for r in per_q_rows],
                [r["dense_ir"]["ild_diversity"] for r in per_q_rows],
            ),
        }

        regimes_out[reg_key] = {
            "M": m_val,
            "k": k_val,
            "n_queries": len(per_q_rows),
            "cz_reduction_factor": pq_agg["compiled_cz_gates"]
            / max(qb_agg["compiled_cz_gates"], 1e-9),
            "survival_ratio_factor": qb_agg["survival_rate"]
            / max(pq_agg["survival_rate"], 1e-9),
            "dense_topk": dn_agg,
            "cosine_mmr_070": mmr_agg,
            "exact_cpsat": cp_agg,
            "qbridge_p2_willow": qb_agg,
            "penalty_qubo_x_qaoa_p2_willow": pq_agg,
            "significance": sig_6c,
            "runtime_seconds": float(time.perf_counter() - t_reg),
            "per_query": per_q_rows,
        }

        for cls_name, cls_m in (
            ("dense_topk", dn_agg),
            ("cosine_mmr_070", mmr_agg),
            ("exact_cpsat", cp_agg),
        ):
            csv_rows.append(
                {
                    "experiment_part": "exp6c_willow_qvm",
                    "split": "held_out_10",
                    "M": m_val,
                    "k": k_val,
                    "method": cls_name,
                    "n_queries": len(per_q_rows),
                    "ndcg_at_k": round(cls_m["ndcg_at_k"], 6),
                    "deduped_ndcg_at_k": round(cls_m["deduped_ndcg_at_k"], 6),
                    "p_at_k": round(cls_m["p_at_k"], 6),
                    "rel2_p_at_k": round(cls_m["rel2_p_at_k"], 6),
                    "non_redundant_rel_at_k": round(cls_m["non_redundant_rel_at_k"], 6),
                    "mean_pairwise_redundancy": round(
                        cls_m["mean_pairwise_redundancy"], 6
                    ),
                    "ild_diversity": round(cls_m["ild_diversity"], 6),
                    "biomedical_concept_coverage": round(
                        cls_m["biomedical_concept_coverage"], 6
                    ),
                    "mhmf_approx_ratio": "",
                    "cpsat_timeout_rate": "",
                    "wall_time_ms": "",
                    "compiled_cz_gates": "",
                    "routed_swaps": "",
                    "estimated_2q_fidelity": "",
                    "projected_fsim_2q_fidelity": "",
                    "survival_rate": "",
                    "rho_raw": "",
                    "rho_post": "",
                    "wilcoxon_p_ndcg_vs_primary": "",
                    "bootstrap_p_dedup_vs_primary": "",
                }
            )

        for q_name, q_agg in (
            ("qbridge_p2_willow", qb_agg),
            ("penalty_qubo_x_qaoa_p2_willow", pq_agg),
        ):
            b_ir = q_agg["best_shot_ir"]
            csv_rows.append(
                {
                    "experiment_part": "exp6c_willow_qvm",
                    "split": "held_out_10",
                    "M": m_val,
                    "k": k_val,
                    "method": q_name,
                    "n_queries": len(per_q_rows),
                    "ndcg_at_k": round(b_ir["ndcg_at_k"], 6),
                    "deduped_ndcg_at_k": round(b_ir["deduped_ndcg_at_k"], 6),
                    "p_at_k": round(b_ir["p_at_k"], 6),
                    "rel2_p_at_k": round(b_ir["rel2_p_at_k"], 6),
                    "non_redundant_rel_at_k": round(b_ir["non_redundant_rel_at_k"], 6),
                    "mean_pairwise_redundancy": round(
                        b_ir["mean_pairwise_redundancy"], 6
                    ),
                    "ild_diversity": round(b_ir["ild_diversity"], 6),
                    "biomedical_concept_coverage": round(
                        b_ir["biomedical_concept_coverage"], 6
                    ),
                    "mhmf_approx_ratio": round(q_agg["best_shot_ratio"], 6),
                    "cpsat_timeout_rate": "",
                    "wall_time_ms": round(q_agg["runtime_seconds"] * 1000.0, 2),
                    "compiled_cz_gates": round(q_agg["compiled_cz_gates"], 2),
                    "routed_swaps": round(q_agg["routed_swap_count"], 2),
                    "estimated_2q_fidelity": q_agg["estimated_2q_fidelity"],
                    "projected_fsim_2q_fidelity": q_agg["projected_fsim_2q_fidelity"],
                    "survival_rate": round(q_agg["survival_rate"], 6),
                    "rho_raw": round(q_agg["rho_raw"], 6),
                    "rho_post": round(q_agg["rho_post"], 6),
                    "wilcoxon_p_ndcg_vs_primary": "",
                    "bootstrap_p_dedup_vs_primary": "",
                }
            )

    walkthrough_ranked = sorted(
        all_walkthrough_pool,
        key=lambda r: (
            -(
                r["qbridge_willow"]["best_shot_ir"]["deduped_ndcg_at_k"]
                - r["dense_ir"]["deduped_ndcg_at_k"]
            ),
            -(
                r["qbridge_willow"]["best_shot_ir"]["ild_diversity"]
                - r["dense_ir"]["ild_diversity"]
            ),
            int(r["query_id"]),
        ),
    )
    walkthroughs = []
    for r in walkthrough_ranked[:2]:
        walkthroughs.append(
            {
                "query_id": r["query_id"],
                "question": r["question"],
                "short_query": r["short_query"],
                "narrative": r["narrative"],
                "M": r["M"],
                "k": r["k"],
                "pool_rel_ge1": r["pool_rel_ge1"],
                "pool_rel_eq2": r["pool_rel_eq2"],
                "dense_topk": {
                    "docs": r["dense_docs"],
                    "metrics": r["dense_ir"],
                },
                "cosine_mmr_070": {
                    "docs": r["mmr_docs"],
                    "metrics": r["cosine_mmr_070_ir"],
                },
                "willow_qbridge_p2": {
                    "compiled_cz_gates": r["qbridge_willow"]["compiled_cz_gates"],
                    "routed_swap_count": r["qbridge_willow"]["routed_swap_count"],
                    "survival_rate": r["qbridge_willow"]["survival_rate"],
                    "rho_raw": r["qbridge_willow"]["rho_raw"],
                    "rho_post": r["qbridge_willow"]["rho_post"],
                    "best_shot_ratio": r["qbridge_willow"]["best_shot_ratio"],
                    "best_docs": r["qbridge_best_docs"],
                    "best_metrics": r["qbridge_willow"]["best_shot_ir"],
                    "mode_docs": r["qbridge_mode_docs"],
                    "mode_metrics": r["qbridge_willow"]["mode_valid_ir"],
                },
                "willow_penalty_qubo_p2": {
                    "compiled_cz_gates": r["penalty_qubo_willow"]["compiled_cz_gates"],
                    "routed_swap_count": r["penalty_qubo_willow"]["routed_swap_count"],
                    "survival_rate": r["penalty_qubo_willow"]["survival_rate"],
                    "rho_raw": r["penalty_qubo_willow"]["rho_raw"],
                    "rho_post": r["penalty_qubo_willow"]["rho_post"],
                    "best_shot_ratio": r["penalty_qubo_willow"]["best_shot_ratio"],
                    "best_docs": r["penalty_qubo_best_docs"],
                    "best_metrics": r["penalty_qubo_willow"]["best_shot_ir"],
                },
            }
        )

    return (
        {
            "processor_id": "willow_pink",
            "target_gateset": "GoogleCZTargetGateset",
            "num_shots": NUM_SHOTS,
            "zero_polishing_enforced": True,
            "heldout_query_ids": [str(r["query_id"]) for r in heldout_10_recs],
            "total_runtime_seconds": float(time.perf_counter() - t_all),
            "regimes": regimes_out,
            "qualitative_walkthroughs": walkthroughs,
        },
        csv_rows,
    )


def write_summary_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "experiment_part",
        "split",
        "M",
        "k",
        "method",
        "n_queries",
        "ndcg_at_k",
        "deduped_ndcg_at_k",
        "p_at_k",
        "rel2_p_at_k",
        "non_redundant_rel_at_k",
        "mean_pairwise_redundancy",
        "ild_diversity",
        "biomedical_concept_coverage",
        "mhmf_approx_ratio",
        "cpsat_timeout_rate",
        "wall_time_ms",
        "compiled_cz_gates",
        "routed_swaps",
        "estimated_2q_fidelity",
        "projected_fsim_2q_fidelity",
        "survival_rate",
        "rho_raw",
        "rho_post",
        "wilcoxon_p_ndcg_vs_primary",
        "bootstrap_p_dedup_vs_primary",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_val(row.get(k, "")) for k in fieldnames})


def main() -> None:
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_recs = [
        json.loads(line)
        for line in DATA_JSONL.open("r", encoding="utf-8")
        if line.strip()
    ]
    assert len(all_recs) == 50, f"Expected 50 BEIR TREC-COVID queries, got {len(all_recs)}"
    loaded_emb = np.load(EMBED_NPZ)
    doc_embs = loaded_emb["doc_embeddings"].astype(np.float64)
    assert doc_embs.shape[:2] == (50, 100)
    corpus_stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))

    device = cirq_google.engine.create_device_from_processor_id("willow_pink")

    print(
        f"[Exp 6] Loaded BEIR TREC-COVID ({len(all_recs)} queries, 100 candidates/query). "
        f"Calibrating strictly on queries[:{CALIBRATION_COUNT}]...",
        flush=True,
    )
    cal_out = calibrate_on_prefix(
        cal_recs=all_recs[:CALIBRATION_COUNT],
        cal_doc_embs=doc_embs[:CALIBRATION_COUNT],
    )
    print(
        f"[Exp 6] Calibration selected: {json.dumps(cal_out['selected_config'])} "
        f"(cal_obj={cal_out['best_cal_objective']:.4f}, mmr_cal_alpha={cal_out['calibrated_cosine_mmr_alpha']})",
        flush=True,
    )

    exp6a_out, csv_6a = run_exp6a_standard_beir(
        device=device,
        all_recs=all_recs,
        doc_embs=doc_embs,
        cal_out=cal_out,
    )

    heldout_10_recs = all_recs[CALIBRATION_COUNT : CALIBRATION_COUNT + 10]
    heldout_10_embs = doc_embs[CALIBRATION_COUNT : CALIBRATION_COUNT + 10]

    exp6b_out, csv_6b = run_exp6b_large_m_wall_and_willow_scaling(
        device=device,
        heldout_10_recs=heldout_10_recs,
        heldout_10_embs=heldout_10_embs,
        cal_out=cal_out,
    )

    exp6c_out, csv_6c = run_exp6c_live_willow_qvm(
        device=device,
        heldout_10_recs=heldout_10_recs,
        heldout_10_embs=heldout_10_embs,
        cal_out=cal_out,
    )

    total_sec = time.perf_counter() - t_total
    payload = {
        "experiment": "exp6_beir_treccovid",
        "dataset": "beir_trec_covid",
        "zero_leakage_verified": True,
        "zero_polishing_enforced": True,
        "dedup_cos_threshold": DEDUP_COS_THRESHOLD,
        "ndcg_definition": "Official BEIR / trec_eval linear gain sum(rel_i / log2(rank+1)) normalized by full-corpus qrels IDCG@k (exponential gain also logged as ndcg_at_k_exp)",
        "calibration_split": f"queries[:{CALIBRATION_COUNT}]",
        "heldout_split": f"queries[{CALIBRATION_COUNT}:] (n={50 - CALIBRATION_COUNT})",
        "total_runtime_seconds": float(total_sec),
        "corpus_stats": corpus_stats,
        "calibration": cal_out,
        "exp6a_beir_retrieval": exp6a_out,
        "exp6b_large_m_wall_and_willow_scaling": exp6b_out,
        "exp6c_live_willow_qvm": exp6c_out,
    }

    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(sanitize_json(payload), fh, indent=2, allow_nan=False)

    write_summary_csv(OUT_CSV, csv_6a + csv_6b + csv_6c)
    print(
        f"\n[Exp 6] COMPLETE in {total_sec:.1f}s -> {OUT_JSON} & {OUT_CSV}",
        flush=True,
    )


if __name__ == "__main__":
    main()
