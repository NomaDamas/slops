import os

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/Volumes/SSD2/.cache/huggingface/datasets")
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME", "/Volumes/SSD2/.cache/huggingface/sentence_transformers"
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
import json
import math
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import torch
from sentence_transformers import SentenceTransformer

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-covid.zip"
BEIR_CACHE_DIR = Path("/Volumes/SSD2/.cache/beir")
BEIR_ZIP_PATH = BEIR_CACHE_DIR / "trec-covid.zip"
BEIR_EXTRACTED_DIR = BEIR_CACHE_DIR / "trec-covid"

REPO_ROOT = Path("/Volumes/SSD2/quantum-computing-retrieval")
DATA_DIR = REPO_ROOT / "data"
OUTPUT_JSONL = DATA_DIR / "beir_trec_covid_50.jsonl"
CACHE_DIR = DATA_DIR / "beir_trec_covid_cache"
EMBED_NPZ = CACHE_DIR / "embeddings.npz"
STATS_JSON = CACHE_DIR / "corpus_stats.json"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BM25_TOPK = 200
HYBRID_TOPK = 100
BM25_K1 = 1.5
BM25_B = 0.75


def ensure_beir_downloaded() -> Path:
    corpus_file = BEIR_EXTRACTED_DIR / "corpus.jsonl"
    queries_file = BEIR_EXTRACTED_DIR / "queries.jsonl"
    qrels_file = BEIR_EXTRACTED_DIR / "qrels" / "test.tsv"
    if corpus_file.exists() and queries_file.exists() and qrels_file.exists():
        return BEIR_EXTRACTED_DIR
    BEIR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not BEIR_ZIP_PATH.exists():
        urllib.request.urlretrieve(BEIR_URL, BEIR_ZIP_PATH)
    with zipfile.ZipFile(BEIR_ZIP_PATH, "r") as zf:
        zf.extractall(BEIR_CACHE_DIR)
    return BEIR_EXTRACTED_DIR


def load_beir_files(beir_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, str]], dict[str, dict[str, int]], Counter[int]]:
    queries: list[dict[str, object]] = []
    with (beir_dir / "queries.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            queries.append(
                {
                    "query_id": str(row["_id"]),
                    "text": str(row["text"]).strip(),
                    "short_query": str(meta.get("query", "")).strip(),
                    "narrative": str(meta.get("narrative", "")).strip(),
                }
            )
    queries.sort(key=lambda r: (int(r["query_id"]) if str(r["query_id"]).isdigit() else 999999, str(r["query_id"])))

    corpus: list[dict[str, str]] = []
    with (beir_dir / "corpus.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            corpus.append(
                {
                    "doc_id": str(row["_id"]),
                    "title": str(row.get("title", "")).strip(),
                    "text": str(row.get("text", "")).strip(),
                }
            )

    qrels: dict[str, dict[str, int]] = {}
    raw_score_counts: Counter[int] = Counter()
    with (beir_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is not None and header[0] != "query-id":
            qid, did, sc = str(header[0]), str(header[1]), int(header[2])
            raw_score_counts[sc] += 1
            qrels.setdefault(qid, {})[did] = max(0, sc)
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, sc = str(row[0]), str(row[1]), int(row[2])
            raw_score_counts[sc] += 1
            qrels.setdefault(qid, {})[did] = max(0, sc)

    return queries, corpus, qrels, raw_score_counts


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


def run_vectorized_bm25_stage1(
    queries: list[dict[str, object]],
    corpus: list[dict[str, str]],
    topk: int,
) -> tuple[list[list[tuple[int, float]]], float]:
    t0 = time.perf_counter()
    doc_texts = [f"{doc['title']} {doc['text']}".strip() for doc in corpus]
    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"[a-z0-9]+",
        stop_words="english",
        dtype=np.float32,
    )
    tf_csr = vectorizer.fit_transform(doc_texts)
    n_docs = tf_csr.shape[0]
    doc_len = np.asarray(tf_csr.sum(axis=1), dtype=np.float64).ravel()
    avgdl = float(np.mean(doc_len)) if n_docs > 0 else 1.0
    norm_factor = BM25_K1 * (1.0 - BM25_B + BM25_B * (doc_len / max(avgdl, 1e-9)))

    tf_csc = tf_csr.tocsc()
    df = np.diff(tf_csc.indptr).astype(np.float64)
    idf = np.log((float(n_docs) - df + 0.5) / (df + 0.5) + 1.0)

    q_texts = [str(q["text"]) for q in queries]
    q_mat = vectorizer.transform(q_texts)

    top_lists: list[list[tuple[int, float]]] = []
    for q_idx in range(len(queries)):
        start_ptr = q_mat.indptr[q_idx]
        end_ptr = q_mat.indptr[q_idx + 1]
        q_cols = q_mat.indices[start_ptr:end_ptr]
        q_counts = q_mat.data[start_ptr:end_ptr]

        scores = np.zeros(n_docs, dtype=np.float64)
        for term_col, q_tf in zip(q_cols, q_counts):
            col_start = tf_csc.indptr[term_col]
            col_end = tf_csc.indptr[term_col + 1]
            if col_start == col_end:
                continue
            rows = tf_csc.indices[col_start:col_end]
            vals = tf_csc.data[col_start:col_end].astype(np.float64)
            term_score = float(idf[term_col]) * float(q_tf) * (
                (vals * (BM25_K1 + 1.0)) / (vals + norm_factor[rows])
            )
            scores[rows] += term_score

        if topk < n_docs:
            cand_idx = np.argpartition(scores, -topk)[-topk:]
            cand_order = cand_idx[np.argsort(-scores[cand_idx], kind="mergesort")]
        else:
            cand_order = np.argsort(-scores, kind="mergesort")
        top_lists.append([(int(idx), float(scores[idx])) for idx in cand_order[:topk]])

    elapsed = time.perf_counter() - t0
    return top_lists, elapsed


def embed_queries_and_candidates(
    queries: list[dict[str, object]],
    corpus: list[dict[str, str]],
    unique_corpus_indices: list[int],
) -> tuple[np.ndarray, np.ndarray, float]:
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        device="cpu",
        cache_folder=os.environ["SENTENCE_TRANSFORMERS_HOME"],
    )

    q_inputs = [f"{BGE_QUERY_PREFIX}{q['text']}" for q in queries]
    q_embs = model.encode(
        q_inputs,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    d_inputs = [
        f"{corpus[idx]['title']}. {corpus[idx]['text']}".strip()
        for idx in unique_corpus_indices
    ]
    d_embs = model.encode(
        d_inputs,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    elapsed = time.perf_counter() - t0
    return q_embs, d_embs, elapsed


def compute_ndcg_at_k_linear(rels: list[int], ideal_rels: list[int], k: int) -> float:
    dcg = 0.0
    for rank, rel in enumerate(rels[:k], start=1):
        if rel > 0:
            dcg += float(rel) / math.log2(rank + 1.0)
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels[:k], start=1):
        if rel > 0:
            idcg += float(rel) / math.log2(rank + 1.0)
    if idcg <= 1e-12:
        return 0.0
    return dcg / idcg


def main() -> None:
    t_all = time.perf_counter()
    beir_dir = ensure_beir_downloaded()
    queries, corpus, qrels, raw_score_counts = load_beir_files(beir_dir)

    assert len(queries) == 50, f"Expected 50 queries, got {len(queries)}"
    assert len(corpus) == 171332, f"Expected 171332 docs, got {len(corpus)}"

    print(
        f"[BEIR TREC-COVID] Loaded {len(queries)} queries, {len(corpus):,} docs, "
        f"raw qrel score counts={dict(sorted(raw_score_counts.items()))}",
        flush=True,
    )

    bm25_top200, bm25_sec = run_vectorized_bm25_stage1(queries, corpus, topk=BM25_TOPK)
    print(f"[BEIR TREC-COVID] Vectorized BM25 top-{BM25_TOPK} complete in {bm25_sec:.2f}s", flush=True)

    unique_indices_set: set[int] = set()
    for top_list in bm25_top200:
        for doc_idx, _ in top_list:
            unique_indices_set.add(doc_idx)
    unique_indices = sorted(unique_indices_set)
    corpus_idx_to_pool_pos = {c_idx: pos for pos, c_idx in enumerate(unique_indices)}
    print(
        f"[BEIR TREC-COVID] Unique Stage-1 pooled candidates to embed: {len(unique_indices):,}",
        flush=True,
    )

    q_embs, pooled_d_embs, embed_sec = embed_queries_and_candidates(
        queries, corpus, unique_indices
    )
    print(
        f"[BEIR TREC-COVID] Embedded 50 queries + {len(unique_indices):,} docs on CPU in {embed_sec:.2f}s",
        flush=True,
    )

    records: list[dict[str, object]] = []
    aligned_doc_embs = np.zeros((len(queries), HYBRID_TOPK, q_embs.shape[1]), dtype=np.float32)

    qrel_ge1_counts: list[int] = []
    qrel_eq2_counts: list[int] = []
    top200_ge1_counts: list[int] = []
    top200_eq2_counts: list[int] = []
    top100_ge1_counts: list[int] = []
    top100_eq2_counts: list[int] = []
    top20_ge1_counts: list[int] = []
    top20_eq2_counts: list[int] = []
    bm25_ndcg10_list: list[float] = []
    dense_ndcg10_list: list[float] = []
    hybrid_ndcg10_list: list[float] = []

    for q_idx, q_row in enumerate(queries):
        qid = str(q_row["query_id"])
        q_qrels = qrels.get(qid, {})
        ideal_sorted = sorted((sc for sc in q_qrels.values() if sc > 0), reverse=True)

        total_rel_ge1 = sum(1 for sc in q_qrels.values() if sc >= 1)
        total_rel_eq2 = sum(1 for sc in q_qrels.values() if sc == 2)
        qrel_ge1_counts.append(total_rel_ge1)
        qrel_eq2_counts.append(total_rel_eq2)

        top200 = bm25_top200[q_idx]
        c_indices = [doc_idx for doc_idx, _ in top200]
        bm25_scores = np.array([sc for _, sc in top200], dtype=np.float64)
        pool_positions = [corpus_idx_to_pool_pos[doc_idx] for doc_idx in c_indices]
        cand_embs = pooled_d_embs[pool_positions]
        dense_scores = (cand_embs.astype(np.float64) @ q_embs[q_idx].astype(np.float64)).astype(np.float64)
        hybrid_scores = 0.5 * normalize_min_max(bm25_scores) + 0.5 * normalize_min_max(dense_scores)

        rels_200 = [int(q_qrels.get(corpus[doc_idx]["doc_id"], 0)) for doc_idx in c_indices]
        top200_ge1_counts.append(sum(1 for r in rels_200 if r >= 1))
        top200_eq2_counts.append(sum(1 for r in rels_200 if r == 2))

        bm25_ndcg10_list.append(compute_ndcg_at_k_linear(rels_200, ideal_sorted, 10))
        dense_order_200 = np.argsort(-dense_scores, kind="mergesort")
        dense_ndcg10_list.append(
            compute_ndcg_at_k_linear([rels_200[i] for i in dense_order_200], ideal_sorted, 10)
        )
        hybrid_order_200 = np.argsort(-hybrid_scores, kind="mergesort")
        hybrid_ndcg10_list.append(
            compute_ndcg_at_k_linear([rels_200[i] for i in hybrid_order_200], ideal_sorted, 10)
        )

        selected_order = hybrid_order_200[:HYBRID_TOPK]
        candidates_out: list[dict[str, object]] = []
        for local_idx, pos200 in enumerate(selected_order):
            c_idx = c_indices[int(pos200)]
            doc = corpus[c_idx]
            did = doc["doc_id"]
            is_judged = did in q_qrels
            rel_grade = int(q_qrels.get(did, 0))
            aligned_doc_embs[q_idx, local_idx] = cand_embs[int(pos200)]
            candidates_out.append(
                {
                    "idx": local_idx,
                    "doc_id": did,
                    "title": doc["title"],
                    "text": doc["text"],
                    "bm25_score": float(bm25_scores[int(pos200)]),
                    "dense_score": float(dense_scores[int(pos200)]),
                    "stage1_hybrid_score": float(hybrid_scores[int(pos200)]),
                    "bm25_rank_in_200": int(pos200),
                    "rel": rel_grade,
                    "is_judged": bool(is_judged),
                }
            )

        rels_100 = [int(c["rel"]) for c in candidates_out]
        top100_ge1 = sum(1 for r in rels_100 if r >= 1)
        top100_eq2 = sum(1 for r in rels_100 if r == 2)
        top20_ge1 = sum(1 for r in rels_100[:20] if r >= 1)
        top20_eq2 = sum(1 for r in rels_100[:20] if r == 2)
        top100_ge1_counts.append(top100_ge1)
        top100_eq2_counts.append(top100_eq2)
        top20_ge1_counts.append(top20_ge1)
        top20_eq2_counts.append(top20_eq2)

        records.append(
            {
                "dataset": "beir_trec_covid",
                "query_id": qid,
                "query_index": q_idx,
                "question": str(q_row["text"]),
                "short_query": str(q_row["short_query"]),
                "narrative": str(q_row["narrative"]),
                "qrels_summary": {
                    "total_judged": len(q_qrels),
                    "total_rel_ge1": total_rel_ge1,
                    "total_rel_eq2": total_rel_eq2,
                    "total_rel_eq1": total_rel_ge1 - total_rel_eq2,
                    "top200_rel_ge1": top200_ge1_counts[-1],
                    "top200_rel_eq2": top200_eq2_counts[-1],
                    "top100_rel_ge1": top100_ge1,
                    "top100_rel_eq2": top100_eq2,
                    "top20_rel_ge1": top20_ge1,
                    "top20_rel_eq2": top20_eq2,
                    "ideal_top10_gains": ideal_sorted[:10],
                },
                "candidates": candidates_out,
            }
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSONL.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    np.savez_compressed(
        EMBED_NPZ,
        query_ids=np.array([str(q["query_id"]) for q in queries]),
        query_embeddings=q_embs,
        doc_embeddings=aligned_doc_embs,
    )

    stats = {
        "dataset": "beir_trec_covid",
        "source_url": BEIR_URL,
        "num_queries": len(queries),
        "num_corpus_docs": len(corpus),
        "raw_qrels_total_rows": int(sum(raw_score_counts.values())),
        "raw_qrels_score_counts": {str(k): int(v) for k, v in sorted(raw_score_counts.items())},
        "embedding_model": EMBED_MODEL_NAME,
        "bge_query_prefix": BGE_QUERY_PREFIX,
        "bm25_topk": BM25_TOPK,
        "saved_hybrid_topk": HYBRID_TOPK,
        "unique_pooled_docs_embedded": len(unique_indices),
        "bm25_stage1_seconds": round(bm25_sec, 3),
        "embed_cpu_seconds": round(embed_sec, 3),
        "total_seconds": round(time.perf_counter() - t_all, 3),
        "per_query_gold_full_corpus": {
            "rel_ge1_min": int(min(qrel_ge1_counts)),
            "rel_ge1_median": float(np.median(qrel_ge1_counts)),
            "rel_ge1_mean": float(np.mean(qrel_ge1_counts)),
            "rel_ge1_max": int(max(qrel_ge1_counts)),
            "rel_eq2_min": int(min(qrel_eq2_counts)),
            "rel_eq2_median": float(np.median(qrel_eq2_counts)),
            "rel_eq2_mean": float(np.mean(qrel_eq2_counts)),
            "rel_eq2_max": int(max(qrel_eq2_counts)),
        },
        "per_query_gold_in_top200_bm25": {
            "rel_ge1_min": int(min(top200_ge1_counts)),
            "rel_ge1_median": float(np.median(top200_ge1_counts)),
            "rel_ge1_mean": float(np.mean(top200_ge1_counts)),
            "rel_ge1_max": int(max(top200_ge1_counts)),
            "rel_eq2_min": int(min(top200_eq2_counts)),
            "rel_eq2_median": float(np.median(top200_eq2_counts)),
            "rel_eq2_mean": float(np.mean(top200_eq2_counts)),
            "rel_eq2_max": int(max(top200_eq2_counts)),
        },
        "per_query_gold_in_top100_hybrid": {
            "rel_ge1_min": int(min(top100_ge1_counts)),
            "rel_ge1_median": float(np.median(top100_ge1_counts)),
            "rel_ge1_mean": float(np.mean(top100_ge1_counts)),
            "rel_ge1_max": int(max(top100_ge1_counts)),
            "rel_eq2_min": int(min(top100_eq2_counts)),
            "rel_eq2_median": float(np.median(top100_eq2_counts)),
            "rel_eq2_mean": float(np.mean(top100_eq2_counts)),
            "rel_eq2_max": int(max(top100_eq2_counts)),
        },
        "per_query_gold_in_top20_hybrid": {
            "rel_ge1_min": int(min(top20_ge1_counts)),
            "rel_ge1_median": float(np.median(top20_ge1_counts)),
            "rel_ge1_mean": float(np.mean(top20_ge1_counts)),
            "rel_ge1_max": int(max(top20_ge1_counts)),
            "rel_eq2_min": int(min(top20_eq2_counts)),
            "rel_eq2_median": float(np.median(top20_eq2_counts)),
            "rel_eq2_mean": float(np.mean(top20_eq2_counts)),
            "rel_eq2_max": int(max(top20_eq2_counts)),
        },
        "stage1_sanity_ndcg10_all50": {
            "bm25_top200": float(np.mean(bm25_ndcg10_list)),
            "dense_bge_rerank200": float(np.mean(dense_ndcg10_list)),
            "hybrid_rerank200": float(np.mean(hybrid_ndcg10_list)),
        },
        "output_jsonl": str(OUTPUT_JSONL),
        "output_npz": str(EMBED_NPZ),
    }

    with STATS_JSON.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    print("BEIR_TRECCOVID_STATS:", json.dumps(stats, indent=2), flush=True)
    print("PREPARE_BEIR_TRECCOVID_STATUS: PASS", flush=True)


if __name__ == "__main__":
    main()
