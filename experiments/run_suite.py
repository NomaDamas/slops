import argparse
import gc
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from quasar.bm25 import BM25Retriever
from quasar.datasets import (
    RetrievalBenchmark,
    TrainPair,
    build_mixed_train_pairs,
    build_multifacet_limit_audit,
    build_positional_needle_audit,
    load_beir_benchmark,
    load_loco_courtlistener_cached,
    load_longembed_task,
)
from quasar.metrics import evaluate_rankings
from quasar.models import DocumentRepresentation, QuaSARRetriever, QueryRepresentation, build_model
from quasar.scoring import effective_rank_metrics, orthogonal_diversity_loss, quasar_score_matrix


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pad_token_lists(
    seqs: List[List[int]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(max(len(s), 1) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s)
        if n == 0:
            ids[i, 0] = pad_id
            mask[i, 0] = 1
        else:
            ids[i, :n] = torch.tensor(s, dtype=torch.long)
            mask[i, :n] = 1
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def tokenize_texts_batched(
    tokenizer,
    texts: List[str],
    max_length: int,
    chunk_size: int = 512,
) -> List[List[int]]:
    char_limit = max_length * 8
    out: List[List[int]] = []
    for i in range(0, len(texts), chunk_size):
        batch = [t[:char_limit] if len(t) > char_limit else t for t in texts[i : i + chunk_size]]
        enc = tokenizer(batch, truncation=True, max_length=max_length, padding=False)
        out.extend(enc["input_ids"])
    return out


def build_or_load_tokenized_cache(
    tokenizer,
    train_pairs: List[TrainPair],
    benchmarks: List[RetrievalBenchmark],
    cache_path: str,
    max_short_len: int = 384,
    max_long_len: int = 1536,
) -> Dict:
    if os.path.exists(cache_path):
        print(f"Loading pre-tokenized cache from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("Pre-tokenizing train pairs and all 13 benchmarks once...", flush=True)
    t0 = time.time()
    short_pairs = [p for p in train_pairs if not p.is_long]
    long_pairs = [p for p in train_pairs if p.is_long]

    short_q = tokenize_texts_batched(tokenizer, [p.query for p in short_pairs], 96)
    short_d = tokenize_texts_batched(tokenizer, [p.document for p in short_pairs], max_short_len)
    long_q = tokenize_texts_batched(tokenizer, [p.query for p in long_pairs], 96)
    long_d = tokenize_texts_batched(tokenizer, [p.document for p in long_pairs], max_long_len)

    bench_toks: Dict[str, Dict] = {}
    for bench in benchmarks:
        doc_ids = list(bench.corpus.keys())
        q_ids = list(bench.queries.keys())
        d_seqs = tokenize_texts_batched(tokenizer, [bench.corpus[d] for d in doc_ids], bench.max_doc_tokens)
        q_seqs = tokenize_texts_batched(tokenizer, [bench.queries[q] for q in q_ids], bench.max_query_tokens)
        bench_toks[bench.name] = {
            "doc_ids": doc_ids,
            "q_ids": q_ids,
            "d_seqs": d_seqs,
            "q_seqs": q_seqs,
            "qrels": bench.qrels,
            "max_doc_tokens": bench.max_doc_tokens,
        }

    payload = {
        "short_q": short_q,
        "short_d": short_d,
        "long_q": long_q,
        "long_d": long_d,
        "benchmarks": bench_toks,
    }
    tmp_path = f"{cache_path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)
    print(f"Saved pre-tokenized cache in {time.time() - t0:.1f}s to {cache_path}", flush=True)
    return payload


def train_variant_fast(
    variant: str,
    backbone_name: str,
    pad_id: int,
    tok_cache: Dict,
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr_head: float,
    lr_backbone: float,
    num_landmarks: int,
    proj_dim: int,
    unfreeze_last_n: int,
    seed: int,
    save_path: str,
) -> Tuple[QuaSARRetriever, Dict[str, float]]:
    set_seed(seed)
    model = build_model(
        variant=variant,
        backbone_name=backbone_name,
        num_landmarks=num_landmarks,
        proj_dim=proj_dim,
        unfreeze_last_n_layers=unfreeze_last_n,
        gradient_checkpointing=False,
    ).to(device)

    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder.backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    warmup = max(10, steps // 10)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(1, steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    short_q = tok_cache["short_q"]
    short_d = tok_cache["short_d"]
    long_q = tok_cache["long_q"]
    long_d = tok_cache["long_d"]
    n_short = len(short_q)
    n_long = len(long_q)
    rng = random.Random(seed)

    model.train()
    t0 = time.time()
    loss_hist: List[float] = []
    orth_hist: List[float] = []
    chunks_per_step = max(2, grad_accum)
    half_chunks = chunks_per_step // 2

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        micro_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for c_idx in range(chunks_per_step):
            use_long = (c_idx >= half_chunks) and n_long >= batch_size
            if use_long:
                idxs = rng.sample(range(n_long), k=batch_size)
                q_ids, q_mask = pad_token_lists([long_q[i] for i in idxs], pad_id, device)
                d_ids, d_mask = pad_token_lists([long_d[i] for i in idxs], pad_id, device)
            else:
                idxs = rng.sample(range(n_short), k=batch_size)
                q_ids, q_mask = pad_token_lists([short_q[i] for i in idxs], pad_id, device)
                d_ids, d_mask = pad_token_lists([short_d[i] for i in idxs], pad_id, device)
            micro_batches.append((q_ids, q_mask, d_ids, d_mask))

        q_glob_list: List[torch.Tensor] = []
        q_tok_list: List[torch.Tensor] = []
        q_msk_list: List[torch.Tensor] = []
        d_glob_list: List[torch.Tensor] = []
        d_lm_list: List[torch.Tensor] = []
        d_msk_list: List[torch.Tensor] = []

        with torch.no_grad():
            for q_ids, q_mask, d_ids, d_mask in micro_batches:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    qr = model.encode_queries(q_ids, q_mask)
                    dr = model.encode_documents(d_ids, d_mask)
                q_glob_list.append(qr.global_vec.detach())
                q_tok_list.append(qr.token_vecs.detach())
                q_msk_list.append(qr.token_mask.detach())
                d_glob_list.append(dr.global_anchor.detach())
                d_lm_list.append(dr.landmarks.detach())
                d_msk_list.append(dr.landmark_mask.detach())

        max_ql = max(t.shape[1] for t in q_tok_list)
        q_tok_padded = []
        q_msk_padded = []
        for t, m in zip(q_tok_list, q_msk_list):
            if t.shape[1] < max_ql:
                pad_n = max_ql - t.shape[1]
                t = F.pad(t, (0, 0, 0, pad_n))
                m = F.pad(m, (0, pad_n), value=False)
            q_tok_padded.append(t)
            q_msk_padded.append(m)

        all_qg = torch.cat(q_glob_list, dim=0).detach().requires_grad_(True)
        all_qt = torch.cat(q_tok_padded, dim=0).detach().requires_grad_(True)
        all_qm = torch.cat(q_msk_padded, dim=0)
        all_dg = torch.cat(d_glob_list, dim=0).detach().requires_grad_(True)
        all_dl = torch.cat(d_lm_list, dim=0).detach().requires_grad_(True)
        all_dm = torch.cat(d_msk_list, dim=0)

        full_q = QueryRepresentation(global_vec=all_qg, token_vecs=all_qt, token_mask=all_qm)
        full_d = DocumentRepresentation(global_anchor=all_dg, landmarks=all_dl, landmark_mask=all_dm)
        scores = model.score_matrix(full_q, full_d)
        labels = torch.arange(scores.shape[0], device=device)
        loss_main = F.cross_entropy(scores / model.config.temperature, labels)

        loss_anchor = scores.new_tensor(0.0)
        loss_orth = scores.new_tensor(0.0)
        if model.doc_head is not None:
            if model.config.lambda_anchor > 0.0:
                anchor_scores = all_qg @ all_dg.T
                loss_anchor = F.cross_entropy(anchor_scores / model.config.temperature, labels)
            if model.config.lambda_orth > 0.0:
                loss_orth = orthogonal_diversity_loss(all_dl, all_dm)

        total_loss = (
            loss_main
            + model.config.lambda_anchor * loss_anchor
            + model.config.lambda_orth * loss_orth
        )
        total_loss.backward()

        grad_qg = all_qg.grad.detach()
        grad_qt = all_qt.grad.detach() if all_qt.grad is not None else torch.zeros_like(all_qt)
        grad_dg = all_dg.grad.detach()
        grad_dl = all_dl.grad.detach() if all_dl.grad is not None else torch.zeros_like(all_dl)

        offset = 0
        for c_idx, (q_ids, q_mask, d_ids, d_mask) in enumerate(micro_batches):
            bs = q_ids.shape[0]
            orig_ql = q_tok_list[c_idx].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                qr = model.encode_queries(q_ids, q_mask)
                dr = model.encode_documents(d_ids, d_mask)

            surrogate = (
                (qr.global_vec * grad_qg[offset : offset + bs]).sum()
                + (qr.token_vecs * grad_qt[offset : offset + bs, :orig_ql, :]).sum()
                + (dr.global_anchor * grad_dg[offset : offset + bs]).sum()
                + (dr.landmarks * grad_dl[offset : offset + bs]).sum()
            )
            surrogate.backward()
            offset += bs

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step_loss = float(total_loss.detach().item())
        step_orth = float(loss_orth.detach().item())
        loss_hist.append(step_loss)
        orth_hist.append(step_orth)

        if (step + 1) % max(1, steps // 10) == 0 or step == 0:
            elapsed = time.time() - t0
            print(
                f"  [{variant}] step {step+1}/{steps} loss={step_loss:.4f} main={loss_main.item():.4f} orth={step_orth:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    train_time = time.time() - t0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(
        {
            "config": model.config.to_dict(),
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if v.requires_grad},
        },
        save_path,
    )
    train_summary = {
        "train_seconds": round(train_time, 2),
        "final_loss": round(float(np.mean(loss_hist[-10:])), 4),
        "final_orth": round(float(np.mean(orth_hist[-10:])), 5),
        "trainable_params_m": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2),
        "total_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    return model, train_summary


@torch.no_grad()
def evaluate_mamba_fast(
    model: QuaSARRetriever,
    pad_id: int,
    bdata: Dict,
    device: torch.device,
    doc_batch_size: int = 32,
    query_batch_size: int = 64,
    top_k: int = 100,
    audit_rank: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, float]]]:
    model.eval()
    doc_ids = bdata["doc_ids"]
    q_ids_list = bdata["q_ids"]
    d_seqs = bdata["d_seqs"]
    q_seqs = bdata["q_seqs"]
    max_doc_tokens = bdata["max_doc_tokens"]

    order = sorted(range(len(d_seqs)), key=lambda idx: len(d_seqs[idx]))
    eff_bs = doc_batch_size if max_doc_tokens <= 1024 else 8
    if max_doc_tokens >= 4096:
        eff_bs = 6

    d_globals = [None] * len(d_seqs)
    d_landmarks = [None] * len(d_seqs)
    d_lm_masks = [None] * len(d_seqs)

    for i in range(0, len(order), eff_bs):
        batch_idxs = order[i : i + eff_bs]
        ids, mask = pad_token_lists([d_seqs[idx] for idx in batch_idxs], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_repr = model.encode_documents(ids, mask)
        ga = d_repr.global_anchor.cpu()
        lm = d_repr.landmarks.cpu()
        lmm = d_repr.landmark_mask.cpu()
        for local_i, orig_idx in enumerate(batch_idxs):
            d_globals[orig_idx] = ga[local_i]
            d_landmarks[orig_idx] = lm[local_i]
            d_lm_masks[orig_idx] = lmm[local_i]

    all_d_global = torch.stack(d_globals, dim=0)
    all_d_lm = torch.stack(d_landmarks, dim=0)
    all_d_mask = torch.stack(d_lm_masks, dim=0)

    rank_audit = None
    if audit_rank and all_d_lm.shape[1] > 1:
        sample_n = min(512, all_d_lm.shape[0])
        stats = effective_rank_metrics(all_d_lm[:sample_n].to(device), all_d_mask[:sample_n].to(device))
        rank_audit = {
            "participation_ratio": round(stats.mean_participation_ratio, 4),
            "offdiag_energy": round(stats.mean_offdiag_energy, 4),
            "max_coherence": round(stats.mean_max_coherence, 4),
            "gershgorin_dominant_rate": round(stats.gershgorin_dominant_rate, 4),
            "num_landmarks": int(all_d_lm.shape[1]),
        }

    q_globals = []
    q_tokens_list = []
    q_masks_list = []
    for i in range(0, len(q_seqs), query_batch_size):
        ids, mask = pad_token_lists(q_seqs[i : i + query_batch_size], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_repr = model.encode_queries(ids, mask)
        q_globals.append(q_repr.global_vec.cpu())
        q_tokens_list.append(q_repr.token_vecs.cpu())
        q_masks_list.append(q_repr.token_mask.cpu())

    all_q_global = torch.cat(q_globals, dim=0)
    max_q_len = max(t.shape[1] for t in q_tokens_list)
    padded_q_tok = []
    padded_q_mask = []
    for t, m in zip(q_tokens_list, q_masks_list):
        if t.shape[1] < max_q_len:
            pad_n = max_q_len - t.shape[1]
            t = F.pad(t, (0, 0, 0, pad_n))
            m = F.pad(m, (0, pad_n), value=False)
        padded_q_tok.append(t)
        padded_q_mask.append(m)
    all_q_tok = torch.cat(padded_q_tok, dim=0)
    all_q_mask = torch.cat(padded_q_mask, dim=0)

    n_q = len(q_ids_list)
    n_d = len(doc_ids)
    k_eff = min(top_k, n_d)
    rankings: Dict[str, List[str]] = {}

    d_chunk = 2048 if all_d_lm.shape[1] > 1 else 16384
    q_chunk = 32
    for qs in range(0, n_q, q_chunk):
        qe = min(n_q, qs + q_chunk)
        qg_b = all_q_global[qs:qe].to(device)
        qt_b = all_q_tok[qs:qe].to(device)
        qm_b = all_q_mask[qs:qe].to(device)

        top_scores = None
        top_indices = None
        for ds in range(0, n_d, d_chunk):
            de = min(n_d, ds + d_chunk)
            dg_b = all_d_global[ds:de].to(device)
            dl_b = all_d_lm[ds:de].to(device)
            dm_b = all_d_mask[ds:de].to(device)

            if model.doc_head is None:
                sc = qg_b @ dg_b.T
            else:
                sc = quasar_score_matrix(
                    query_global=qg_b,
                    query_tokens=qt_b,
                    query_mask=qm_b,
                    doc_global=dg_b,
                    doc_landmarks=dl_b,
                    doc_landmark_mask=dm_b,
                    alpha_global=model.config.alpha_global,
                    alpha_maxsim=model.config.alpha_maxsim,
                    alpha_qcsr=model.config.alpha_qcsr,
                    qcsr_tau=model.config.qcsr_tau,
                )
            ck = min(k_eff, de - ds)
            vals, idxs = torch.topk(sc, k=ck, dim=-1)
            idxs = idxs + ds
            if top_scores is None:
                top_scores = vals
                top_indices = idxs
            else:
                cat_s = torch.cat([top_scores, vals], dim=-1)
                cat_i = torch.cat([top_indices, idxs], dim=-1)
                top_scores, sel = torch.topk(cat_s, k=min(k_eff, cat_s.shape[-1]), dim=-1)
                top_indices = torch.gather(cat_i, dim=-1, index=sel)

        top_indices_cpu = top_indices.cpu().tolist()
        for local_i, q_idx in enumerate(range(qs, qe)):
            rankings[q_ids_list[q_idx]] = [doc_ids[d_i] for d_i in top_indices_cpu[local_i]]

    metrics = evaluate_rankings(rankings, bdata["qrels"])
    return metrics, rank_audit


@torch.no_grad()
def evaluate_hf_biencoder(
    model_name: str,
    benchmarks: List[RetrievalBenchmark],
    device: torch.device,
    cache_dir: Optional[str] = None,
    max_model_len: int = 512,
    trust_remote_code: bool = False,
    task_type: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=trust_remote_code)
    model = AutoModel.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    ).to(device)
    model.eval()

    def encode_texts(texts: List[str], max_len: int, bs: int, task_override: Optional[str] = None) -> torch.Tensor:
        eff_len = min(max_len, max_model_len)
        eff_bs = bs if eff_len <= 512 else 8
        char_limit = eff_len * 6
        clipped = [t[:char_limit] if len(t) > char_limit else t for t in texts]
        out = []
        for i in range(0, len(clipped), eff_bs):
            batch = clipped[i : i + eff_bs]
            if task_override is not None and hasattr(model, "encode"):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vecs = model.encode(batch, task=task_override, max_length=eff_len)
                out.append(F.normalize(torch.as_tensor(vecs, dtype=torch.float32), p=2, dim=-1).cpu())
                continue
            enc = tok(batch, padding=True, truncation=True, max_length=eff_len, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.to(torch.float32)
            m_f = mask.to(torch.float32).unsqueeze(-1)
            pooled = (hidden * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            out.append(F.normalize(pooled, p=2, dim=-1).cpu())
        return torch.cat(out, dim=0)

    results: Dict[str, Dict[str, float]] = {}
    for bench in benchmarks:
        doc_ids = list(bench.corpus.keys())
        q_ids = list(bench.queries.keys())
        d_task = "retrieval.passage" if task_type == "retrieval" else None
        q_task = "retrieval.query" if task_type == "retrieval" else None
        d_embs = encode_texts([bench.corpus[d] for d in doc_ids], bench.max_doc_tokens, bs=128, task_override=d_task)
        q_embs = encode_texts([bench.queries[q] for q in q_ids], bench.max_query_tokens, bs=128, task_override=q_task)
        scores = q_embs @ d_embs.T
        k_eff = min(100, len(doc_ids))
        top_idx = torch.topk(scores, k=k_eff, dim=-1).indices.tolist()
        rankings = {q_ids[i]: [doc_ids[j] for j in top_idx[i]] for i in range(len(q_ids))}
        results[bench.name] = evaluate_rankings(rankings, bench.qrels)
        print(f"  [{model_name}] {bench.name}: nDCG@10={results[bench.name].get('nDCG@10', 0):.4f} R@1={results[bench.name].get('Recall@1', 0):.4f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def save_model_result(out_dir: str, model_key: str, payload: Dict) -> None:
    per_dir = os.path.join(out_dir, "per_model")
    os.makedirs(per_dir, exist_ok=True)
    safe_key = model_key.replace("/", "_")
    p = os.path.join(per_dir, f"{safe_key}.json")
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"model_key": model_key, "data": payload}, f, indent=2)
    os.replace(tmp, p)


def merge_all_results(out_dir: str, meta: Dict) -> str:
    results_path = os.path.join(out_dir, "all_results.json")
    merged = {"meta": meta, "models": {}}
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        merged["models"].update(existing.get("models", {}))
    per_dir = os.path.join(out_dir, "per_model")
    if os.path.isdir(per_dir):
        for fname in sorted(os.listdir(per_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(per_dir, fname), "r", encoding="utf-8") as f:
                rec = json.load(f)
            merged["models"][rec["model_key"]] = rec["data"]
    tmp = f"{results_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    os.replace(tmp, results_path)
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--backbone", type=str, default="/data2/jeffrey/mamba2_130m_local")
    parser.add_argument("--hf-cache", type=str, default="/data2/jeffrey/hf_cache")
    parser.add_argument("--hf-gen-cache", type=str, default="/data/home/jeffrey/hf_gen_cache")
    parser.add_argument("--out-dir", type=str, default="/data2/jeffrey/mamba-retrieval/results")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-landmarks", type=int, default=16)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--unfreeze-last-n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", nargs="+", default=[
        "mamba_last",
        "mamba_mean",
        "bimamba_mean",
        "mamba_latechunk",
        "quasar",
    ])
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument("--build-cache-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Using device={device}, backbone={args.backbone}", flush=True)

    hub_cache = os.path.join(args.hf_cache, "hub")
    ds_cache = os.path.join(args.hf_cache, "datasets")
    gen_hub_cache = os.path.join(args.hf_gen_cache, "hub")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    tok_cache_path = os.path.join(args.out_dir, f"tokenized_mamba2_seed{args.seed}.pt")
    benchmarks: Optional[List[RetrievalBenchmark]] = None

    if os.path.exists(tok_cache_path) and args.skip_external:
        tok_cache = torch.load(tok_cache_path, map_location="cpu", weights_only=False)
        print(f"Loaded pre-tokenized cache directly ({len(tok_cache['benchmarks'])} benchmarks).", flush=True)
    else:
        pair_cache_path = os.path.join(args.out_dir, f"train_pairs_seed{args.seed}.json")
        if os.path.exists(pair_cache_path):
            with open(pair_cache_path, "r", encoding="utf-8") as f:
                raw_pairs = json.load(f)
            train_pairs = [TrainPair(**row) for row in raw_pairs]
            print(f"Loaded {len(train_pairs)} cached train pairs.", flush=True)
        else:
            train_pairs = build_mixed_train_pairs(
                cache_dir=ds_cache,
                num_short=4500,
                num_long=4500,
                num_distractors_per_long=12,
                seed=args.seed,
            )
            with open(pair_cache_path, "w", encoding="utf-8") as f:
                json.dump([{"query": p.query, "document": p.document, "is_long": p.is_long} for p in train_pairs], f)

        print("Loading real evaluation benchmarks...", flush=True)
        beir_nf = load_beir_benchmark("nfcorpus", split="test", cache_dir=ds_cache, max_doc_tokens=512)
        beir_fiqa = load_beir_benchmark("fiqa", split="test", cache_dir=ds_cache, max_corpus=5000, max_doc_tokens=512)
        beir_scifact = load_beir_benchmark("scifact", split="test", cache_dir=ds_cache, max_doc_tokens=512)
        benchmarks = [beir_nf, beir_scifact, beir_fiqa]

        loco_cl = load_loco_courtlistener_cached(
            hf_gen_cache=args.hf_gen_cache,
            max_queries=200,
            max_corpus=500,
            max_doc_tokens=4096,
            seed=args.seed,
        )
        if loco_cl is not None:
            benchmarks.append(loco_cl)

        for hf_repo, bname, max_len in [
            ("mteb/LEMBQMSumRetrieval", "longembed_qmsum", 4096),
            ("mteb/LEMBSummScreenFDRetrieval", "longembed_summscreen", 4096),
        ]:
            b = load_longembed_task(hf_repo, bname, cache_dir=ds_cache, max_queries=200, max_doc_tokens=max_len)
            if b is not None and len(b.queries) > 0:
                benchmarks.append(b)

        for depth in [0.0, 0.25, 0.50, 0.75, 1.0]:
            benchmarks.append(
                build_positional_needle_audit(
                    source_bench=beir_scifact,
                    depth=depth,
                    num_queries=100,
                    num_haystack_docs=150,
                    distractor_chunks=16,
                    seed=args.seed + 100,
                )
            )

        for k_facets in [2, 4, 8]:
            benchmarks.append(
                build_multifacet_limit_audit(
                    source_bench=beir_scifact,
                    facets_per_doc=k_facets,
                    num_composite_docs=35,
                    seed=args.seed + 200,
                )
            )

        tok_cache = build_or_load_tokenized_cache(
            tokenizer=tokenizer,
            train_pairs=train_pairs,
            benchmarks=benchmarks,
            cache_path=tok_cache_path,
            max_short_len=384,
            max_long_len=1536,
        )

    if args.build_cache_only:
        print("Cache built successfully.", flush=True)
        return

    per_dir = os.path.join(args.out_dir, "per_model")
    if not args.skip_external and benchmarks is not None:
        if not os.path.exists(os.path.join(per_dir, "all-MiniLM-L6-v2.json")):
            print("Evaluating sentence-transformers/all-MiniLM-L6-v2 baseline...", flush=True)
            minilm_res = evaluate_hf_biencoder(
                "sentence-transformers/all-MiniLM-L6-v2",
                benchmarks,
                device=device,
                cache_dir=hub_cache,
                max_model_len=512,
            )
            save_model_result(args.out_dir, "all-MiniLM-L6-v2", {"benchmarks": minilm_res})
            merge_all_results(args.out_dir, vars(args))

        if not os.path.exists(os.path.join(per_dir, "jina-embeddings-v3.json")):
            try:
                print("Evaluating jinaai/jina-embeddings-v3 (4K/8K Transformer) baseline...", flush=True)
                jina_res = evaluate_hf_biencoder(
                    "jinaai/jina-embeddings-v3",
                    benchmarks,
                    device=device,
                    cache_dir=gen_hub_cache,
                    max_model_len=4096,
                    trust_remote_code=True,
                    task_type="retrieval",
                )
                save_model_result(args.out_dir, "jina-embeddings-v3", {"benchmarks": jina_res})
                merge_all_results(args.out_dir, vars(args))
            except Exception as exc:
                print(f"Skipping jina-embeddings-v3 due to runtime incompatibility: {exc}", flush=True)

    bench_toks = tok_cache["benchmarks"]
    for variant in args.variants:
        if os.path.exists(os.path.join(per_dir, f"{variant}.json")):
            print(f"Skipping already completed variant: {variant}", flush=True)
            continue
        print(f"\n=== Training & Evaluating {variant} ===", flush=True)
        ckpt_path = os.path.join(args.out_dir, "checkpoints", f"{variant}.pt")
        model, train_summary = train_variant_fast(
            variant=variant,
            backbone_name=args.backbone,
            pad_id=pad_id,
            tok_cache=tok_cache,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr_head=6e-5,
            lr_backbone=2e-5,
            num_landmarks=args.num_landmarks,
            proj_dim=args.proj_dim,
            unfreeze_last_n=args.unfreeze_last_n,
            seed=args.seed,
            save_path=ckpt_path,
        )

        bench_results: Dict[str, Dict[str, float]] = {}
        rank_audits: Dict[str, Dict[str, float]] = {}
        t_eval0 = time.time()
        for bname, bdata in bench_toks.items():
            do_audit = bname in ("beir_scifact", "loco_courtlistener", "audit_pos_depth_050", "audit_multifacet_K8")
            metrics, r_audit = evaluate_mamba_fast(
                model=model,
                pad_id=pad_id,
                bdata=bdata,
                device=device,
                doc_batch_size=32,
                query_batch_size=64,
                top_k=100,
                audit_rank=do_audit,
            )
            bench_results[bname] = metrics
            if r_audit is not None:
                rank_audits[bname] = r_audit
            print(
                f"  [{variant}] {bname}: nDCG@10={metrics.get('nDCG@10', 0):.4f} MRR@10={metrics.get('MRR@10', 0):.4f} R@1={metrics.get('Recall@1', 0):.4f}",
                flush=True,
            )

        train_summary["eval_seconds"] = round(time.time() - t_eval0, 2)
        save_model_result(
            args.out_dir,
            variant,
            {
                "train": train_summary,
                "benchmarks": bench_results,
                "rank_audits": rank_audits,
            },
        )
        results_path = merge_all_results(args.out_dir, vars(args))
        print(f"Saved {variant} and updated {results_path}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL REQUESTED VARIANTS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
