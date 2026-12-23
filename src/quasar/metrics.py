import math
from typing import Dict, List, Sequence


def compute_dcg(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0:
            total += (2.0 ** rel - 1.0) / math.log2(idx + 2.0)
    return total


def evaluate_rankings(
    rankings: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, float]],
    ks: Sequence[int] = (1, 5, 10, 100),
) -> Dict[str, float]:
    ndcg_sums = {k: 0.0 for k in ks}
    recall_sums = {k: 0.0 for k in ks}
    mrr10_sum = 0.0
    evaluated = 0

    for qid, rel_map in qrels.items():
        pos_rels = {did: r for did, r in rel_map.items() if r > 0}
        if not pos_rels or qid not in rankings:
            continue
        evaluated += 1
        ranked = rankings[qid]
        ranked_rels = [float(pos_rels.get(did, 0.0)) for did in ranked]
        ideal_rels = sorted(pos_rels.values(), reverse=True)

        for k in ks:
            idcg = compute_dcg(ideal_rels, k)
            dcg = compute_dcg(ranked_rels, k)
            ndcg_sums[k] += (dcg / idcg) if idcg > 0 else 0.0

            hits = sum(1 for did in ranked[:k] if did in pos_rels)
            recall_sums[k] += hits / float(len(pos_rels))

        rr = 0.0
        for idx, did in enumerate(ranked[:10]):
            if did in pos_rels:
                rr = 1.0 / float(idx + 1)
                break
        mrr10_sum += rr

    if evaluated == 0:
        return {"num_queries": 0}

    out: Dict[str, float] = {"num_queries": float(evaluated), "MRR@10": mrr10_sum / evaluated}
    for k in ks:
        out[f"nDCG@{k}"] = ndcg_sums[k] / evaluated
        out[f"Recall@{k}"] = recall_sums[k] / evaluated
    return out
