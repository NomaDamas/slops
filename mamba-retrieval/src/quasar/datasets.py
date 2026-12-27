from dataclasses import dataclass
import glob
import json
import os
import random
from typing import Dict, List, Optional, Tuple
from datasets import load_dataset


@dataclass
class RetrievalBenchmark:
    name: str
    corpus: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, float]]
    max_doc_tokens: int = 512
    max_query_tokens: int = 128


@dataclass
class TrainPair:
    query: str
    document: str
    is_long: bool


def _format_beir_doc(row: Dict) -> str:
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return title or text


def load_beir_benchmark(
    dataset_name: str,
    split: str = "test",
    cache_dir: Optional[str] = None,
    max_corpus: Optional[int] = None,
    max_doc_tokens: int = 512,
    seed: int = 42,
) -> RetrievalBenchmark:
    corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus", cache_dir=cache_dir)
    queries_ds = load_dataset(f"BeIR/{dataset_name}", "queries", split="queries", cache_dir=cache_dir)
    qrels_ds = load_dataset(f"BeIR/{dataset_name}-qrels", split=split, cache_dir=cache_dir)

    qrels: Dict[str, Dict[str, float]] = {}
    needed_docs = set()
    for row in qrels_ds:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = float(row["score"])
        if score > 0:
            qrels.setdefault(qid, {})[did] = score
            needed_docs.add(did)

    queries: Dict[str, str] = {}
    for row in queries_ds:
        qid = str(row["_id"])
        if qid in qrels:
            queries[qid] = str(row["text"])

    corpus_all: Dict[str, str] = {}
    for row in corpus_ds:
        did = str(row["_id"])
        corpus_all[did] = _format_beir_doc(row)

    if max_corpus is not None and len(corpus_all) > max_corpus:
        rng = random.Random(seed)
        selected = {did: corpus_all[did] for did in needed_docs if did in corpus_all}
        extra_ids = [did for did in corpus_all.keys() if did not in selected]
        rng.shuffle(extra_ids)
        for did in extra_ids[: max(0, max_corpus - len(selected))]:
            selected[did] = corpus_all[did]
        corpus = selected
    else:
        corpus = corpus_all

    return RetrievalBenchmark(
        name=f"beir_{dataset_name}",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=max_doc_tokens,
        max_query_tokens=128,
    )


def build_mixed_train_pairs(
    cache_dir: Optional[str] = None,
    num_short: int = 4000,
    num_long: int = 4000,
    num_distractors_per_long: int = 12,
    seed: int = 42,
) -> List[TrainPair]:
    rng = random.Random(seed)
    corpus_ds = load_dataset("BeIR/hotpotqa", "corpus", split="corpus", cache_dir=cache_dir)
    queries_ds = load_dataset("BeIR/hotpotqa", "queries", split="queries", cache_dir=cache_dir)
    qrels_ds = load_dataset("BeIR/hotpotqa-qrels", split="train", cache_dir=cache_dir)

    needed_qids = set()
    needed_dids = set()
    pos_pairs: List[Tuple[str, str]] = []
    seen_q = set()
    for row in qrels_ds:
        if float(row["score"]) <= 0:
            continue
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        if qid not in seen_q:
            seen_q.add(qid)
            pos_pairs.append((qid, did))
            needed_qids.add(qid)
            needed_dids.add(did)
        if len(pos_pairs) >= (num_short + num_long) * 2:
            break

    q_ids_col = queries_ds["_id"]
    q_idx_list = [i for i, qid in enumerate(q_ids_col) if str(qid) in needed_qids]
    q_sub = queries_ds.select(q_idx_list)
    q_map: Dict[str, str] = {str(r["_id"]): str(r["text"]) for r in q_sub}

    c_ids_col = corpus_ds["_id"]
    needed_idx_list: List[int] = []
    bg_idx_list: List[int] = []
    for i, did in enumerate(c_ids_col):
        sdid = str(did)
        if sdid in needed_dids:
            needed_idx_list.append(i)
        elif len(bg_idx_list) < 25000 and i % 13 == 0:
            bg_idx_list.append(i)
        if len(needed_idx_list) == len(needed_dids) and len(bg_idx_list) >= 25000:
            break

    d_sub = corpus_ds.select(needed_idx_list)
    d_map: Dict[str, str] = {str(r["_id"]): _format_beir_doc(r) for r in d_sub}
    bg_sub = corpus_ds.select(bg_idx_list)
    bg_pool: List[str] = [t for t in (_format_beir_doc(r) for r in bg_sub) if len(t) > 120]

    valid_pairs = [(q_map[q], d_map[d]) for q, d in pos_pairs if q in q_map and d in d_map]
    rng.shuffle(valid_pairs)

    out: List[TrainPair] = []
    for q_text, d_text in valid_pairs[:num_short]:
        out.append(TrainPair(query=q_text, document=d_text, is_long=False))

    long_slice = valid_pairs[num_short : num_short + num_long]
    for q_text, d_text in long_slice:
        distractors = rng.sample(bg_pool, k=min(num_distractors_per_long, len(bg_pool)))
        insert_pos = rng.randint(0, len(distractors))
        segments = distractors[:insert_pos] + [d_text] + distractors[insert_pos:]
        long_doc = "\n\n".join(segments)
        out.append(TrainPair(query=q_text, document=long_doc, is_long=True))

    rng.shuffle(out)
    return out


def load_loco_courtlistener_cached(
    hf_gen_cache: str = "/data/home/jeffrey/hf_gen_cache",
    max_queries: int = 200,
    max_corpus: int = 500,
    max_doc_tokens: int = 4096,
    seed: int = 42,
) -> Optional[RetrievalBenchmark]:
    doc_files = glob.glob(
        os.path.join(
            hf_gen_cache,
            "hub/datasets--hazyresearch--LoCoV1-Documents/snapshots/*/documents/courtlistener_Plain_Text_test.jsonl",
        )
    )
    q_files = glob.glob(
        os.path.join(
            hf_gen_cache,
            "hub/datasets--hazyresearch--LoCoV1-Queries/snapshots/*/documents/courtlistener_Plain_Text_test.jsonl",
        )
    )
    if not doc_files or not q_files:
        return None

    corpus_all: Dict[str, str] = {}
    with open(doc_files[0], "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus_all[str(row["pid"])] = str(row["passage"])

    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, float]] = {}
    needed_docs = set()
    with open(q_files[0], "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["qid"])
            ans = [str(p) for p in row.get("answer_pids", []) if str(p) in corpus_all]
            if not ans:
                continue
            queries[qid] = str(row["query"])
            qrels[qid] = {pid: 1.0 for pid in ans}
            needed_docs.update(ans)
            if len(queries) >= max_queries:
                break

    if max_corpus > 0 and len(corpus_all) > max_corpus:
        rng = random.Random(seed)
        corpus = {pid: corpus_all[pid] for pid in needed_docs}
        extra = [pid for pid in corpus_all.keys() if pid not in corpus]
        rng.shuffle(extra)
        for pid in extra[: max(0, max_corpus - len(corpus))]:
            corpus[pid] = corpus_all[pid]
    else:
        corpus = corpus_all

    return RetrievalBenchmark(
        name="loco_courtlistener",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=max_doc_tokens,
        max_query_tokens=128,
    )


def load_longembed_task(
    hf_repo: str,
    name: str,
    cache_dir: Optional[str] = None,
    max_queries: int = 200,
    max_doc_tokens: int = 4096,
) -> Optional[RetrievalBenchmark]:
    try:
        corpus_ds = load_dataset(hf_repo, "corpus", split="test", cache_dir=cache_dir)
        queries_ds = load_dataset(hf_repo, "queries", split="test", cache_dir=cache_dir)
        qrels_ds = load_dataset(hf_repo, "qrels", split="test", cache_dir=cache_dir)
    except Exception:
        return None

    qrels_all: Dict[str, Dict[str, float]] = {}
    for row in qrels_ds:
        qid = str(row.get("query-id", row.get("qid")))
        did = str(row.get("corpus-id", row.get("doc_id")))
        score = float(row.get("score", 1.0))
        if score > 0:
            qrels_all.setdefault(qid, {})[did] = score

    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, float]] = {}
    for row in queries_ds:
        qid = str(row.get("_id", row.get("id")))
        if qid in qrels_all:
            queries[qid] = str(row["text"])
            qrels[qid] = qrels_all[qid]
            if len(queries) >= max_queries:
                break

    corpus: Dict[str, str] = {}
    for row in corpus_ds:
        did = str(row.get("_id", row.get("id")))
        corpus[did] = _format_beir_doc(row)

    return RetrievalBenchmark(
        name=name,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=max_doc_tokens,
        max_query_tokens=128,
    )


def build_positional_needle_audit(
    source_bench: RetrievalBenchmark,
    depth: float,
    num_queries: int = 100,
    num_haystack_docs: int = 150,
    distractor_chunks: int = 18,
    seed: int = 101,
) -> RetrievalBenchmark:
    rng = random.Random(seed + int(depth * 1000))
    all_dids = list(source_bench.corpus.keys())
    pos_dids = set()
    for rel in source_bench.qrels.values():
        pos_dids.update(rel.keys())
    bg_dids = [d for d in all_dids if d not in pos_dids and len(source_bench.corpus[d]) > 200]
    if len(bg_dids) < distractor_chunks * 2:
        bg_dids = all_dids

    qids = list(source_bench.queries.keys())
    rng.shuffle(qids)
    selected_qids = qids[:num_queries]

    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, float]] = {}

    insert_idx = int(round(depth * distractor_chunks))
    insert_idx = max(0, min(distractor_chunks, insert_idx))

    for i, qid in enumerate(selected_qids):
        gold_did = next(iter(source_bench.qrels[qid].keys()))
        if gold_did not in source_bench.corpus:
            continue
        needle = source_bench.corpus[gold_did]
        bg = [source_bench.corpus[d] for d in rng.sample(bg_dids, k=distractor_chunks)]
        doc_text = "\n\n".join(bg[:insert_idx] + [needle] + bg[insert_idx:])
        new_did = f"needle_{i}"
        corpus[new_did] = doc_text
        queries[qid] = source_bench.queries[qid]
        qrels[qid] = {new_did: 1.0}

    extra_needed = max(0, num_haystack_docs - len(corpus))
    for j in range(extra_needed):
        bg = [source_bench.corpus[d] for d in rng.sample(bg_dids, k=distractor_chunks + 1)]
        corpus[f"distractor_{j}"] = "\n\n".join(bg)

    return RetrievalBenchmark(
        name=f"audit_pos_depth_{int(round(depth * 100)):03d}",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=4096,
        max_query_tokens=128,
    )


def build_multifacet_limit_audit(
    source_bench: RetrievalBenchmark,
    facets_per_doc: int,
    num_composite_docs: int = 40,
    seed: int = 202,
) -> RetrievalBenchmark:
    rng = random.Random(seed + facets_per_doc * 17)
    pairs: List[Tuple[str, str, str]] = []
    used_docs = set()
    for qid, rel in source_bench.qrels.items():
        if qid not in source_bench.queries:
            continue
        for did in rel.keys():
            if did in source_bench.corpus and did not in used_docs:
                pairs.append((qid, source_bench.queries[qid], source_bench.corpus[did]))
                used_docs.add(did)
                break
    rng.shuffle(pairs)

    max_docs = min(num_composite_docs, len(pairs) // facets_per_doc)
    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, float]] = {}

    for doc_idx in range(max_docs):
        group = pairs[doc_idx * facets_per_doc : (doc_idx + 1) * facets_per_doc]
        did = f"multifacet_K{facets_per_doc}_doc_{doc_idx}"
        corpus[did] = "\n\n---\n\n".join([g[2] for g in group])
        for f_idx, (orig_qid, q_text, _) in enumerate(group):
            qid = f"{orig_qid}_f{f_idx}"
            queries[qid] = q_text
            qrels[qid] = {did: 1.0}

    return RetrievalBenchmark(
        name=f"audit_multifacet_K{facets_per_doc}",
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=2048,
        max_query_tokens=128,
    )
