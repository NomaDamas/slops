import os

os.environ.setdefault("UV_CACHE_DIR", "/Volumes/SSD2/.cache/uv")
os.environ.setdefault("HF_HOME", "/Volumes/SSD2/.cache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "/Volumes/SSD2/.cache/huggingface/datasets")
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME", "/Volumes/SSD2/.cache/huggingface/sentence_transformers"
)
os.environ.setdefault("TORCH_HOME", "/Volumes/SSD2/.cache/torch")
os.environ.setdefault("TMPDIR", "/Volumes/SSD2/.tmp")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import datasets
import numpy as np
import rank_bm25
import torch
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("/Volumes/SSD2/quantum-computing-retrieval/data")
SEED = 42
HOTPOT_COUNT = 200
HOTPOT_EXTRA_DISTRACTORS = 10
MUSIQUE_COUNTS = {2: 50, 3: 75, 4: 25}
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def prepare_hotpotqa_bridge(out_path: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    ds = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    eligible: list[dict[str, object]] = []
    for row in ds:
        if row["type"] != "bridge":
            continue
        titles: list[str] = list(row["context"]["title"])
        sents_list: list[list[str]] = list(row["context"]["sentences"])
        if len(titles) != 10:
            continue
        gold_titles_ordered: list[str] = []
        for title in row["supporting_facts"]["title"]:
            if title not in gold_titles_ordered:
                gold_titles_ordered.append(title)
        if len(gold_titles_ordered) != 2:
            continue
        title_to_idx = {t: idx for idx, t in enumerate(titles)}
        if not all(gt in title_to_idx for gt in gold_titles_ordered):
            continue
        gold_indices = sorted(title_to_idx[gt] for gt in gold_titles_ordered)
        eligible.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "level": row["level"],
                "titles": titles,
                "texts": [" ".join(s).strip() for s in sents_list],
                "gold_indices": gold_indices,
                "gold_titles": [titles[idx] for idx in gold_indices],
            }
        )

    rng = random.Random(SEED)
    indices = list(range(len(eligible)))
    rng.shuffle(indices)
    selected = [eligible[i] for i in sorted(indices[:HOTPOT_COUNT])]
    selected_ids = {item["id"] for item in selected}

    distractor_pool: list[tuple[str, str]] = []
    seen_titles: set[str] = set()
    for row in ds:
        if row["id"] in selected_ids:
            continue
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            if title in seen_titles:
                continue
            text = " ".join(sents).strip()
            if not text:
                continue
            seen_titles.add(title)
            distractor_pool.append((title, text))

    pool_tokens = [tokenize(f"{title} {text}") for title, text in distractor_pool]
    bm25 = rank_bm25.BM25Okapi(pool_tokens)

    records: list[dict[str, object]] = []
    level_counts: Counter[str] = Counter()
    for item in selected:
        native_titles: list[str] = item["titles"]
        native_texts: list[str] = item["texts"]
        gold_set = set(item["gold_indices"])
        native_title_set = set(native_titles)
        answer_lower = str(item["answer"]).strip().lower()
        check_answer = len(answer_lower) >= 4

        passages: list[dict[str, object]] = []
        for idx, (title, text) in enumerate(zip(native_titles, native_texts)):
            passages.append(
                {
                    "idx": idx,
                    "title": title,
                    "text": text,
                    "is_gold": idx in gold_set,
                    "source": "native",
                }
            )

        q_tokens = tokenize(str(item["question"]))
        scores = bm25.get_scores(q_tokens)
        top_candidates = np.argpartition(scores, -80)[-80:]
        top_candidates = top_candidates[np.argsort(scores[top_candidates])[::-1]]

        added = 0
        for cand_idx in top_candidates:
            d_title, d_text = distractor_pool[int(cand_idx)]
            if d_title in native_title_set:
                continue
            if check_answer and answer_lower in d_text.lower():
                continue
            passages.append(
                {
                    "idx": len(passages),
                    "title": d_title,
                    "text": d_text,
                    "is_gold": False,
                    "source": "hard_distractor",
                }
            )
            native_title_set.add(d_title)
            added += 1
            if added == HOTPOT_EXTRA_DISTRACTORS:
                break

        assert len(passages) == 10 + HOTPOT_EXTRA_DISTRACTORS
        level_counts[str(item["level"])] += 1
        records.append(
            {
                "dataset": "hotpotqa_bridge",
                "id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
                "question_type": "bridge",
                "level": item["level"],
                "num_hops": 2,
                "gold_indices": item["gold_indices"],
                "gold_titles": item["gold_titles"],
                "native_count": 10,
                "passages": passages,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "file": str(out_path),
        "count": len(records),
        "eligible_pool": len(eligible),
        "distractor_corpus_size": len(distractor_pool),
        "passages_per_record": len(records[0]["passages"]),
        "native_count": 10,
        "levels": dict(sorted(level_counts.items())),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def prepare_musique_multihop(out_path: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    ds = datasets.load_dataset("bdsaglam/musique", "answerable", split="validation")

    by_hops: dict[int, list[dict[str, object]]] = {2: [], 3: [], 4: []}
    for row in ds:
        if not row["answerable"]:
            continue
        paragraphs = row["paragraphs"]
        if len(paragraphs) != 20:
            continue
        decomp = row["question_decomposition"]
        n_hops = len(decomp)
        if n_hops not in by_hops:
            continue
        hop_indices = [int(step["paragraph_support_idx"]) for step in decomp]
        if len(set(hop_indices)) != n_hops:
            continue
        if not all(0 <= idx < len(paragraphs) for idx in hop_indices):
            continue
        by_hops[n_hops].append(row)

    rng = random.Random(SEED)
    records: list[dict[str, object]] = []
    hop_type_counts: Counter[str] = Counter()
    hop_counts: Counter[int] = Counter()

    for n_hops, target_n in sorted(MUSIQUE_COUNTS.items()):
        pool = by_hops[n_hops]
        order = list(range(len(pool)))
        rng.shuffle(order)
        chosen_rows = [pool[i] for i in sorted(order[:target_n])]
        for row in chosen_rows:
            decomp = row["question_decomposition"]
            hop_indices = [int(step["paragraph_support_idx"]) for step in decomp]
            gold_indices = sorted(hop_indices)
            gold_set = set(gold_indices)
            paragraphs = row["paragraphs"]
            passages = [
                {
                    "idx": int(p["idx"]),
                    "title": str(p["title"]),
                    "text": str(p["paragraph_text"]).strip(),
                    "is_gold": int(p["idx"]) in gold_set,
                    "source": "native",
                }
                for p in paragraphs
            ]
            hop_type = str(row["id"]).split("__")[0]
            hop_type_counts[hop_type] += 1
            hop_counts[n_hops] += 1
            records.append(
                {
                    "dataset": "musique_multihop",
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "question_type": hop_type,
                    "num_hops": n_hops,
                    "hop_indices": hop_indices,
                    "gold_indices": gold_indices,
                    "gold_titles": [passages[idx]["title"] for idx in gold_indices],
                    "bridge_entities": [str(step["answer"]) for step in decomp[:-1]],
                    "native_count": len(passages),
                    "passages": passages,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "file": str(out_path),
        "count": len(records),
        "eligible_by_hops": {k: len(v) for k, v in sorted(by_hops.items())},
        "selected_by_hops": dict(sorted(hop_counts.items())),
        "selected_by_hop_type": dict(sorted(hop_type_counts.items())),
        "passages_per_record": 20,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def smoke_test_embeddings(hotpot_path: Path) -> dict[str, object]:
    torch.set_num_threads(4)
    sample_texts: list[str] = []
    with hotpot_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for p in rec["passages"]:
                sample_texts.append(f"{p['title']}: {p['text']}")
                if len(sample_texts) == 100:
                    break
            if len(sample_texts) == 100:
                break

    t0 = time.perf_counter()
    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        device="cpu",
        cache_folder=os.environ["SENTENCE_TRANSFORMERS_HOME"],
    )
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    embs = model.encode(
        sample_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    encode_sec = time.perf_counter() - t1

    assert embs.shape == (100, 384)
    assert np.isfinite(embs).all()
    norms = np.linalg.norm(embs, axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-4

    return {
        "model": EMBED_MODEL_NAME,
        "device": "cpu",
        "cache_folder": os.environ["SENTENCE_TRANSFORMERS_HOME"],
        "load_sec": round(load_sec, 3),
        "encode_100_sec": round(encode_sec, 3),
        "passages_per_sec": round(100.0 / encode_sec, 1),
        "embedding_shape": list(embs.shape),
    }


def main() -> None:
    hotpot_path = DATA_DIR / "hotpotqa_bridge_200.jsonl"
    musique_path = DATA_DIR / "musique_multihop_150.jsonl"

    hotpot_summary = prepare_hotpotqa_bridge(hotpot_path)
    print("HOTPOTQA_SUMMARY:", json.dumps(hotpot_summary))

    musique_summary = prepare_musique_multihop(musique_path)
    print("MUSIQUE_SUMMARY:", json.dumps(musique_summary))

    embed_summary = smoke_test_embeddings(hotpot_path)
    print("EMBEDDING_SUMMARY:", json.dumps(embed_summary))
    print("PREPARE_DATASETS_STATUS: PASS")


if __name__ == "__main__":
    main()
