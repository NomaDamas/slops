from dataclasses import dataclass
import html
import json
import math
from pathlib import Path
import re
import time
from typing import Mapping, Sequence

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import expm_multiply
from sklearn.feature_extraction.text import TfidfVectorizer

from qbridge.hamiltonian import MHMFInstance


@dataclass(frozen=True)
class PassageRecord:
    passage_id: str
    title: str
    text: str
    entities: tuple[str, ...]
    embedding: np.ndarray | None = None
    is_gold: bool = False


@dataclass(frozen=True)
class ChiralWalkConfig:
    evolution_times: tuple[float, ...] = (0.6, 1.2, 1.8)
    peierls_flux: float = 1.5707963267948966
    hub_penalty_kappa: float = 0.35
    relevance_potential_mu: float = 1.0
    max_degree: int = 6
    lambda_syn: float = 1.2
    lambda_red: float = 0.8
    lambda_int: float = 0.25
    lambda_3: float = 0.9
    max_triples: int = 8


@dataclass(frozen=True)
class ChiralWalkResult:
    chiral_passage_scores: np.ndarray
    bridge_synergy_matrix: np.ndarray
    redundancy_matrix: np.ndarray
    interference_matrix: np.ndarray
    triples: tuple[tuple[int, int, int, float], ...]
    bipartite_node_count: int
    runtime_ms: float


_STOP_ENTITIES: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "was",
        "were",
        "are",
        "be",
        "been",
        "it",
        "its",
        "he",
        "she",
        "they",
        "his",
        "her",
        "their",
        "this",
        "that",
        "these",
        "those",
        "who",
        "what",
        "which",
        "where",
        "when",
        "why",
        "how",
        "also",
        "however",
        "although",
        "while",
        "during",
        "after",
        "before",
        "between",
        "into",
        "over",
        "under",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "first",
        "second",
        "third",
        "new",
        "old",
        "one",
        "two",
        "three",
        "four",
        "five",
        "many",
        "most",
        "some",
        "other",
        "such",
        "both",
        "each",
        "more",
        "all",
        "there",
        "here",
        "since",
        "later",
        "early",
        "late",
        "part",
        "list",
    }
)

_ENTITY_CONNECTORS: frozenset[str] = frozenset({"of", "the", "and", "for", "in", "on", "de", "la", "du", "von", "van", "&"})

_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9'\-\.]*(?:\s+(?:(?:of|the|and|for|in|on|de|la|du|von|van|&)\s+)*[A-Z][A-Za-z0-9'\-\.]*)*\b"
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _normalize_entity(raw: str) -> str:
    cleaned = html.unescape(raw).strip()
    cleaned = re.sub(r"[\s_\u00a0]+", " ", cleaned)
    cleaned = cleaned.strip(" .,;:!?\"'()[]{}-–—")
    return cleaned.lower()


def _clean_title_variants(title: str) -> list[str]:
    unescaped = html.unescape(title).strip()
    if not unescaped:
        return []
    variants: list[str] = []
    base = re.sub(r"\s*\([^)]*\)\s*$", "", unescaped).strip()
    for candidate in (unescaped, base):
        norm = _normalize_entity(candidate)
        if len(norm) >= 3 and norm not in _STOP_ENTITIES and norm not in variants:
            variants.append(norm)
    if "," in base:
        prefix = _normalize_entity(base.split(",", 1)[0])
        if len(prefix) >= 3 and prefix not in _STOP_ENTITIES and prefix not in variants:
            variants.append(prefix)
    if "–" in base or " - " in base:
        prefix = _normalize_entity(re.split(r"\s*[–-]\s*", base, maxsplit=1)[0])
        if len(prefix) >= 4 and prefix not in _STOP_ENTITIES and prefix not in variants:
            variants.append(prefix)
    return variants


def _extract_proper_phrases(text: str) -> list[str]:
    unescaped = html.unescape(text)
    found: list[str] = []
    seen: set[str] = set()
    for match in _PROPER_PHRASE_RE.finditer(unescaped):
        phrase = match.group(0).strip()
        tokens = phrase.split()
        while tokens and tokens[0].lower() in _STOP_ENTITIES:
            tokens = tokens[1:]
        while tokens and tokens[-1].lower() in _ENTITY_CONNECTORS:
            tokens = tokens[:-1]
        if not tokens:
            continue
        is_sentence_start = match.start() == 0 or unescaped[max(0, match.start() - 2) : match.start()].rstrip().endswith((".", "!", "?", "\n"))
        if len(tokens) == 1:
            tok = tokens[0]
            if is_sentence_start and not tok.isupper() and len(tok) < 7:
                continue
            if len(tok) < 3:
                continue
        norm = _normalize_entity(" ".join(tokens))
        if len(norm) < 3 or norm in _STOP_ENTITIES:
            continue
        if norm.isdigit():
            continue
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
        if len(tokens) >= 3:
            for start in range(len(tokens) - 1):
                sub_tokens = tokens[start : start + 2]
                if any(t.lower() in _ENTITY_CONNECTORS for t in sub_tokens):
                    continue
                sub_norm = _normalize_entity(" ".join(sub_tokens))
                if len(sub_norm) >= 5 and sub_norm not in _STOP_ENTITIES and sub_norm not in seen:
                    seen.add(sub_norm)
                    found.append(sub_norm)
    return found


def extract_passage_entities(
    query: str,
    passages: Sequence[PassageRecord],
) -> tuple[list[tuple[str, ...]], tuple[str, ...], list[frozenset[str]]]:
    m = len(passages)
    title_sets: list[set[str]] = [set() for _ in range(m)]
    all_title_variants: set[str] = set()

    for idx, passage in enumerate(passages):
        for var in _clean_title_variants(passage.title):
            title_sets[idx].add(var)
            all_title_variants.add(var)

    title_patterns: list[tuple[str, re.Pattern[str]]] = []
    for var in sorted(all_title_variants, key=lambda s: (-len(s), s)):
        if len(var) < 3:
            continue
        title_patterns.append((var, re.compile(r"(?<!\w)" + re.escape(var) + r"(?!\w)")))

    query_lower = html.unescape(query).lower()
    query_entities_set: set[str] = set(_extract_proper_phrases(query))
    for var, pat in title_patterns:
        if pat.search(query_lower):
            query_entities_set.add(var)

    per_passage_sets: list[set[str]] = [set() for _ in range(m)]
    for idx, passage in enumerate(passages):
        if len(passage.entities) > 0:
            for raw_ent in passage.entities:
                norm = _normalize_entity(raw_ent)
                if len(norm) >= 2:
                    per_passage_sets[idx].add(norm)
            for var in title_sets[idx]:
                if var in query_entities_set:
                    per_passage_sets[idx].add(var)
        else:
            for var in title_sets[idx]:
                per_passage_sets[idx].add(var)
            combined_text = f"{passage.title}. {passage.text}"
            for phrase in _extract_proper_phrases(combined_text):
                per_passage_sets[idx].add(phrase)
            lower_combined = html.unescape(combined_text).lower()
            for var, pat in title_patterns:
                if pat.search(lower_combined):
                    per_passage_sets[idx].add(var)

    for idx in range(m):
        for ent in per_passage_sets[idx]:
            if ent in query_lower and len(ent) >= 3:
                query_entities_set.add(ent)

    per_passage_tuples = [tuple(sorted(s)) for s in per_passage_sets]
    title_frozensets = [frozenset(s) for s in title_sets]
    return per_passage_tuples, tuple(sorted(query_entities_set)), title_frozensets


def _normalize_scores_01(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    s_min = float(np.min(arr))
    s_max = float(np.max(arr))
    span = s_max - s_min
    if span <= 1e-12:
        if s_max > 0.0:
            return np.ones_like(arr, dtype=np.float64) * min(s_max, 1.0)
        return np.zeros_like(arr, dtype=np.float64)
    if s_min >= 0.0 and s_max <= 1.0:
        return arr.copy()
    return (arr - s_min) / span


def _build_bipartite_structure(
    query: str,
    passages: Sequence[PassageRecord],
    base_scores: np.ndarray,
    config: ChiralWalkConfig,
) -> tuple[
    list[str],
    list[list[int]],
    list[list[int]],
    list[frozenset[str]],
    set[str],
    np.ndarray,
]:
    m = len(passages)
    per_passage, query_entities, title_sets = extract_passage_entities(query, passages)
    query_ent_set = set(query_entities)

    entity_to_passages: dict[str, list[int]] = {}
    explicit_entities: set[str] = set()
    for idx, passage in enumerate(passages):
        for raw_ent in passage.entities:
            norm = _normalize_entity(raw_ent)
            if len(norm) >= 2:
                explicit_entities.add(norm)
        for ent in per_passage[idx]:
            entity_to_passages.setdefault(ent, []).append(idx)

    title_all: set[str] = set()
    for tset in title_sets:
        title_all.update(tset)

    filtered: list[tuple[float, str]] = []
    for ent, plist in entity_to_passages.items():
        deg = len(plist)
        if deg >= 2 or ent in query_ent_set:
            is_explicit = 1.0 if ent in explicit_entities else 0.0
            is_title = 1.0 if ent in title_all else 0.0
            is_query = 1.0 if ent in query_ent_set else 0.0
            specificity = 1.0 / math.log(1.5 + deg)
            priority = 4.0 * is_explicit + 2.0 * is_title + 1.5 * is_query + specificity
            filtered.append((-priority, ent))

    max_entities = max(1, 4 * m)
    filtered.sort()
    kept_entities = [ent for _, ent in filtered[:max_entities]]

    ent_to_passages: list[list[int]] = []
    passage_to_ents: list[list[int]] = [[] for _ in range(m)]
    for e_idx, ent in enumerate(kept_entities):
        plist = sorted(set(entity_to_passages[ent]))
        ent_to_passages.append(plist)
        for p_idx in plist:
            passage_to_ents[p_idx].append(e_idx)

    r_norm = _normalize_scores_01(base_scores)
    return kept_entities, ent_to_passages, passage_to_ents, title_sets, query_ent_set, r_norm


def _build_chiral_hamiltonian_entries(
    m: int,
    kept_entities: Sequence[str],
    ent_to_passages: Sequence[Sequence[int]],
    passage_to_ents: Sequence[Sequence[int]],
    title_sets: Sequence[frozenset[str]],
    r_norm: np.ndarray,
    config: ChiralWalkConfig,
) -> tuple[int, np.ndarray, list[int], list[int], list[complex]]:
    num_ent = len(kept_entities)
    num_nodes = m + num_ent
    diag = np.zeros(num_nodes, dtype=np.float64)
    for d in range(m):
        diag[d] = -0.10 * float(config.relevance_potential_mu) * float(r_norm[d])
    for e_idx in range(num_ent):
        deg_e = len(ent_to_passages[e_idx])
        diag[m + e_idx] = float(config.hub_penalty_kappa) * math.log1p(float(max(0, deg_e - 2)))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []
    phi0 = float(config.peierls_flux)
    denom_log = math.log1p(float(max(m, 2)))

    for e_idx, plist in enumerate(ent_to_passages):
        deg_e = len(plist)
        if deg_e == 0:
            continue
        ent_name = kept_entities[e_idx]
        mean_r = float(np.mean([r_norm[d] for d in plist]))
        max_dev = max((abs(float(r_norm[d]) - mean_r) for d in plist), default=0.0)
        specificity = math.log1p(float(m) / float(deg_e)) / denom_log
        parity_sign = 1.0 if (e_idx % 2 == 0) else -1.0
        e_node = m + e_idx

        for d in plist:
            deg_d = max(1, len(passage_to_ents[d]))
            is_title = ent_name in title_sets[d]
            base_w = 1.6 / math.sqrt(float(deg_d) * float(deg_e))
            weight = base_w * (1.45 if is_title else 1.0)
            if abs(phi0) <= 1e-15:
                phase = 0.0
            else:
                grad = (float(r_norm[d]) - mean_r) / (max_dev + 1e-6)
                role_bias = -0.35 if is_title else 0.35
                phase = 0.5 * phi0 * (grad * (0.55 + 0.45 * specificity) + 0.25 * role_bias * parity_sign)
            amp = complex(weight * math.cos(phase), weight * math.sin(phase))
            rows.append(d)
            cols.append(e_node)
            vals.append(amp)
            rows.append(e_node)
            cols.append(d)
            vals.append(amp.conjugate())

    return num_nodes, diag, rows, cols, vals


def _build_query_facets(query: str, query_entities: Sequence[str]) -> list[str]:
    facets: list[str] = []
    q_clean = html.unescape(query).strip()
    if q_clean:
        facets.append(q_clean)
    clauses = re.split(r"\b(?:and|or|which|that|who|where|when|while|whose)\b|[?,;]", q_clean, flags=re.IGNORECASE)
    for clause in clauses:
        c = clause.strip()
        if len(c.split()) >= 2 and c not in facets:
            facets.append(c)
    for ent in query_entities[:4]:
        if ent not in facets:
            facets.append(ent)
    return facets if facets else [q_clean or "query"]


def _compute_complex_interference(
    query: str,
    passages: Sequence[PassageRecord],
    query_entities: Sequence[str],
    r_norm: np.ndarray,
    chiral_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    m = len(passages)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    has_embeddings = all(p.embedding is not None for p in passages)
    facets = _build_query_facets(query, query_entities)

    if has_embeddings:
        emb_mat = np.vstack([np.asarray(p.embedding, dtype=np.float64).ravel() for p in passages])
        emb_norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
        emb_mat = np.divide(emb_mat, np.maximum(emb_norms, 1e-12))

        doc_texts = [f"{p.title} {p.text}".lower() for p in passages]
        facet_vecs: list[np.ndarray] = []
        for facet in facets:
            tokens = set(_WORD_RE.findall(facet.lower())) - _STOP_ENTITIES
            w = np.zeros(m, dtype=np.float64)
            for idx, dtext in enumerate(doc_texts):
                if tokens:
                    dtoks = set(_WORD_RE.findall(dtext))
                    overlap = float(len(tokens & dtoks)) / float(len(tokens))
                else:
                    overlap = 0.0
                w[idx] = max(overlap, 0.05) * (0.25 + float(r_norm[idx]))
            vec = w @ emb_mat
            vnorm = float(np.linalg.norm(vec))
            if vnorm > 1e-12:
                facet_vecs.append(vec / vnorm)
        if not facet_vecs:
            mean_v = (0.1 + r_norm) @ emb_mat
            mnorm = float(np.linalg.norm(mean_v))
            facet_vecs.append(mean_v / max(mnorm, 1e-12))
        facet_mat = np.vstack(facet_vecs)
    else:
        corpus = [f"{p.title} {p.text}".strip() or f"passage_{i}" for i, p in enumerate(passages)]
        vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", max_features=2048)
        try:
            tfidf_docs = vectorizer.fit_transform(corpus).toarray().astype(np.float64)
            tfidf_facets = vectorizer.transform(facets).toarray().astype(np.float64)
        except ValueError:
            vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
            tfidf_docs = vectorizer.fit_transform(corpus).toarray().astype(np.float64)
            tfidf_facets = vectorizer.transform(facets).toarray().astype(np.float64)
        doc_norms = np.linalg.norm(tfidf_docs, axis=1, keepdims=True)
        emb_mat = np.divide(tfidf_docs, np.maximum(doc_norms, 1e-12))
        f_norms = np.linalg.norm(tfidf_facets, axis=1, keepdims=True)
        valid_f = [tfidf_facets[i] / f_norms[i, 0] for i in range(len(facets)) if f_norms[i, 0] > 1e-12]
        if valid_f:
            facet_mat = np.vstack(valid_f)
        else:
            mean_v = (0.1 + r_norm) @ emb_mat
            facet_mat = (mean_v / max(float(np.linalg.norm(mean_v)), 1e-12)).reshape(1, -1)

    d_dim = emb_mat.shape[1]
    query_centroid = np.mean(facet_mat, axis=0)
    bridge_centroid = np.mean(emb_mat, axis=0)
    polarity = np.sign(query_centroid - bridge_centroid)
    polarity[polarity == 0.0] = 1.0

    chiral_norm = _normalize_scores_01(chiral_scores)
    novelty = np.clip(chiral_norm - r_norm, -1.0, 1.0)
    phases = (0.5 * math.pi) * np.outer(novelty, polarity)
    complex_states = emb_mat * np.exp(1j * phases)
    state_norms = np.linalg.norm(complex_states, axis=1, keepdims=True)
    complex_states = np.divide(complex_states, np.maximum(state_norms, 1e-12))

    gram = complex_states @ complex_states.conj().T
    redundancy = np.abs(gram) ** 2
    redundancy = 0.5 * (redundancy + redundancy.T)
    np.fill_diagonal(redundancy, 0.0)
    redundancy = np.clip(redundancy, 0.0, 1.0)

    num_facets = facet_mat.shape[0]
    facet_weights = np.full(num_facets, 1.0 / float(num_facets), dtype=np.float64)
    proj = complex_states @ facet_mat.astype(np.complex128).T
    rho_gram = (proj * facet_weights) @ proj.conj().T
    interference = np.real(rho_gram * gram.conj())
    interference = 0.5 * (interference + interference.T)
    np.fill_diagonal(interference, 0.0)

    if d_dim == 0:
        return np.zeros((m, m), dtype=np.float64), np.zeros((m, m), dtype=np.float64)
    return redundancy.astype(np.float64), interference.astype(np.float64)


def _extract_3hop_triples(
    m: int,
    ent_to_passages: Sequence[Sequence[int]],
    bridge_matrix: np.ndarray,
    redundancy_matrix: np.ndarray,
    max_triples: int,
) -> tuple[tuple[int, int, int, float], ...]:
    if max_triples <= 0 or m < 3:
        return ()

    pair_entities: dict[tuple[int, int], set[int]] = {}
    for e_idx, plist in enumerate(ent_to_passages):
        if len(plist) < 2:
            continue
        for idx_a in range(len(plist)):
            u = plist[idx_a]
            for idx_b in range(idx_a + 1, len(plist)):
                v = plist[idx_b]
                key = (u, v) if u < v else (v, u)
                pair_entities.setdefault(key, set()).add(e_idx)

    adj: list[list[int]] = [[] for _ in range(m)]
    for u, v in pair_entities:
        adj[u].append(v)
        adj[v].append(u)

    triple_scores: dict[tuple[int, int, int], float] = {}
    for mid in range(m):
        nbrs = adj[mid]
        if len(nbrs) < 2:
            continue
        for idx_a in range(len(nbrs)):
            u = nbrs[idx_a]
            key_um = (u, mid) if u < mid else (mid, u)
            ents_um = pair_entities[key_um]
            b_um = float(bridge_matrix[u, mid])
            if b_um <= 1e-12:
                continue
            for idx_b in range(idx_a + 1, len(nbrs)):
                w = nbrs[idx_b]
                if w == u:
                    continue
                key_mw = (mid, w) if mid < w else (w, mid)
                ents_mw = pair_entities[key_mw]
                has_distinct_entities = (
                    len(ents_um) > 1 or len(ents_mw) > 1 or ents_um != ents_mw
                )
                if not has_distinct_entities:
                    continue
                b_mw = float(bridge_matrix[mid, w])
                if b_mw <= 1e-12:
                    continue
                weight = math.sqrt(b_um * b_mw) * max(0.0, 1.0 - float(redundancy_matrix[u, w]))
                if weight <= 1e-12:
                    continue
                tri = tuple(sorted((u, mid, w)))
                if weight > triple_scores.get(tri, 0.0):
                    triple_scores[tri] = weight

    ranked = sorted(triple_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_triples]
    return tuple((a, b, c, float(w)) for (a, b, c), w in sorted(ranked, key=lambda kv: kv[0]))


def run_chiral_ctqw(
    query: str,
    passages: Sequence[PassageRecord],
    base_scores: np.ndarray,
    config: ChiralWalkConfig,
) -> ChiralWalkResult:
    t0 = time.perf_counter()
    m = len(passages)
    if m == 0:
        return ChiralWalkResult(
            chiral_passage_scores=np.zeros(0, dtype=np.float64),
            bridge_synergy_matrix=np.zeros((0, 0), dtype=np.float64),
            redundancy_matrix=np.zeros((0, 0), dtype=np.float64),
            interference_matrix=np.zeros((0, 0), dtype=np.float64),
            triples=(),
            bipartite_node_count=0,
            runtime_ms=0.0,
        )

    kept_entities, ent_to_passages, passage_to_ents, title_sets, query_ent_set, r_norm = (
        _build_bipartite_structure(query, passages, base_scores, config)
    )
    num_nodes, diag, rows, cols, vals = _build_chiral_hamiltonian_entries(
        m=m,
        kept_entities=kept_entities,
        ent_to_passages=ent_to_passages,
        passage_to_ents=passage_to_ents,
        title_sets=title_sets,
        r_norm=r_norm,
        config=config,
    )
    p0 = np.maximum(r_norm, 0.0) ** 1.5 + 1e-3
    p0 = p0 / float(np.sum(p0))

    times = tuple(float(t) for t in config.evolution_times) if config.evolution_times else (1.0,)
    p_trans = np.zeros(m, dtype=np.float64)
    bridge_raw = np.zeros((m, m), dtype=np.float64)

    if num_nodes <= 500:
        h_dense = np.diag(diag.astype(np.complex128))
        for r_idx, c_idx, val in zip(rows, cols, vals):
            h_dense[r_idx, c_idx] += val
        h_dense = 0.5 * (h_dense + h_dense.conj().T)
        evals, evecs = eigh(h_dense)
        u_d = evecs[:m, :]
        for evo_t in times:
            phases = np.exp(-1j * evals * evo_t)
            prop_dd = (u_d * phases) @ u_d.conj().T
            trans_prob = np.abs(prop_dd) ** 2
            trans_off = trans_prob.copy()
            np.fill_diagonal(trans_off, 0.0)
            p_trans += trans_off @ p0
            sym_bridge = trans_off + trans_off.T
            bridge_raw = np.maximum(bridge_raw, sym_bridge)
    else:
        all_rows = list(range(num_nodes)) + rows
        all_cols = list(range(num_nodes)) + cols
        all_vals = [complex(v) for v in diag] + vals
        h_sparse = csc_matrix((all_vals, (all_rows, all_cols)), shape=(num_nodes, num_nodes), dtype=np.complex128)
        basis_d = np.zeros((num_nodes, m), dtype=np.complex128)
        basis_d[np.arange(m), np.arange(m)] = 1.0
        for evo_t in times:
            prop_cols = expm_multiply((-1j * evo_t) * h_sparse, basis_d)
            trans_prob = np.abs(prop_cols[:m, :]) ** 2
            trans_off = trans_prob.copy()
            np.fill_diagonal(trans_off, 0.0)
            p_trans += trans_off @ p0
            sym_bridge = trans_off + trans_off.T
            bridge_raw = np.maximum(bridge_raw, sym_bridge)

    p_trans /= float(len(times))
    chiral_scores = 0.55 * p0 + 0.45 * (p_trans / max(float(np.sum(p_trans)), 0.10))
    chiral_total = float(np.sum(chiral_scores))
    if chiral_total > 1e-12:
        chiral_scores = chiral_scores / chiral_total

    anchor_gate = 0.05 + 0.95 * (np.maximum(r_norm[:, None], r_norm[None, :]) ** 1.5)
    bridge_matrix = bridge_raw * anchor_gate
    bridge_matrix = 0.5 * (bridge_matrix + bridge_matrix.T)
    np.fill_diagonal(bridge_matrix, 0.0)

    redundancy, interference = _compute_complex_interference(
        query=query,
        passages=passages,
        query_entities=sorted(query_ent_set),
        r_norm=r_norm,
        chiral_scores=chiral_scores,
    )
    triples = _extract_3hop_triples(
        m=m,
        ent_to_passages=ent_to_passages,
        bridge_matrix=bridge_matrix,
        redundancy_matrix=redundancy,
        max_triples=config.max_triples,
    )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return ChiralWalkResult(
        chiral_passage_scores=chiral_scores.astype(np.float64),
        bridge_synergy_matrix=bridge_matrix.astype(np.float64),
        redundancy_matrix=redundancy.astype(np.float64),
        interference_matrix=interference.astype(np.float64),
        triples=triples,
        bipartite_node_count=num_nodes,
        runtime_ms=float(runtime_ms),
    )


def run_personalized_pagerank(
    query: str,
    passages: Sequence[PassageRecord],
    base_scores: np.ndarray,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    m = len(passages)
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    default_cfg = ChiralWalkConfig()
    kept_entities, ent_to_passages, _, _, _, r_norm = _build_bipartite_structure(
        query, passages, base_scores, default_cfg
    )
    num_nodes = m + len(kept_entities)
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for e_idx, plist in enumerate(ent_to_passages):
        e_node = m + e_idx
        for d in plist:
            adj[d, e_node] = 1.0
            adj[e_node, d] = 1.0

    p0 = np.zeros(num_nodes, dtype=np.float64)
    seed_weights = np.maximum(r_norm, 0.0) ** 1.5 + 1e-3
    p0[:m] = seed_weights / float(np.sum(seed_weights))

    row_sums = np.sum(adj, axis=1)
    trans = np.zeros_like(adj)
    nonzero = row_sums > 0.0
    trans[nonzero] = adj[nonzero] / row_sums[nonzero, None]

    vec = p0.copy()
    dangling = ~nonzero
    for _ in range(max_iter):
        dangling_mass = float(np.sum(vec[dangling]))
        next_vec = (1.0 - damping) * p0 + damping * (trans.T @ vec + dangling_mass * p0)
        if float(np.sum(np.abs(next_vec - vec))) < tol:
            vec = next_vec
            break
        vec = next_vec

    passage_scores = vec[:m]
    total = float(np.sum(passage_scores))
    if total > 1e-15:
        passage_scores = passage_scores / total
    return passage_scores.astype(np.float64)


def build_mhmf_from_passages(
    query: str,
    passages: Sequence[PassageRecord],
    budget_k: int,
    config: ChiralWalkConfig,
    base_scores: np.ndarray,
    instance_id: str = "ir_instance",
) -> tuple[MHMFInstance, ChiralWalkResult]:
    m = len(passages)
    walk_res = run_chiral_ctqw(query, passages, base_scores, config)
    r_base = _normalize_scores_01(base_scores)
    r_chiral = _normalize_scores_01(walk_res.chiral_passage_scores)
    relevance = 0.70 * r_base + 0.30 * r_chiral

    b_mat = walk_res.bridge_synergy_matrix.copy()
    r_mat = walk_res.redundancy_matrix.copy()
    i_mat = walk_res.interference_matrix

    if config.lambda_int != 0.0:
        pos_int = np.maximum(i_mat, 0.0)
        neg_int = np.maximum(-i_mat, 0.0)
        if config.lambda_red > 1e-12:
            r_mat = r_mat + (config.lambda_int / config.lambda_red) * pos_int
        if config.lambda_syn > 1e-12:
            b_mat = b_mat + (config.lambda_int / config.lambda_syn) * neg_int

    b_mat = 0.5 * (b_mat + b_mat.T)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(b_mat, 0.0)
    np.fill_diagonal(r_mat, 0.0)

    gold_indices = tuple(i for i, p in enumerate(passages) if p.is_gold)

    instance = MHMFInstance(
        instance_id=instance_id,
        num_candidates=m,
        budget_k=budget_k,
        relevance=relevance.astype(np.float64),
        bridge_synergy=b_mat.astype(np.float64),
        redundancy=r_mat.astype(np.float64),
        facet_sets=(),
        facet_weights=(),
        triples=walk_res.triples,
        lambda_syn=float(config.lambda_syn),
        lambda_red=float(config.lambda_red),
        lambda_cov=0.0,
        lambda_3=float(config.lambda_3),
        gold_indices=gold_indices,
    )
    return instance, walk_res


def load_jsonl_records(path: str | Path, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
            if limit is not None and len(records) >= limit:
                break
    return records


def passages_from_record(
    record: Mapping,
    max_passages: int | None = None,
    embeddings: np.ndarray | None = None,
) -> list[PassageRecord]:
    raw_passages = record["passages"]
    if max_passages is not None:
        raw_passages = raw_passages[:max_passages]
    rec_id = str(record.get("id", "rec"))
    output: list[PassageRecord] = []
    for idx, item in enumerate(raw_passages):
        emb = embeddings[idx] if embeddings is not None else None
        raw_ents = item.get("entities", ())
        output.append(
            PassageRecord(
                passage_id=f"{rec_id}_{item.get('idx', idx)}",
                title=str(item.get("title", "")),
                text=str(item.get("text", "")),
                entities=tuple(str(e) for e in raw_ents),
                embedding=emb,
                is_gold=bool(item.get("is_gold", False)),
            )
        )
    return output
