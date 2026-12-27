import argparse
import copy
import glob
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

from quasar.bm25 import BM25Retriever
from quasar.datasets import (
    RetrievalBenchmark,
    build_multifacet_limit_audit,
    load_beir_benchmark,
)
from quasar.hybrid import HybridBertRetrievalModel, build_head_selection
from quasar.metrics import evaluate_rankings
from quasar.scoring import orthogonal_diversity_loss, quasar_score_matrix


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_cached_snapshot(hub_root: str, repo_folder: str) -> str:
    matches = sorted(glob.glob(os.path.join(hub_root, repo_folder, "snapshots", "*")))
    if not matches:
        raise FileNotFoundError(f"Could not find snapshot under {hub_root}/{repo_folder}")
    return matches[0]


def load_official_limit_benchmarks(
    hub_root: str,
    small_corpus_size: int = 1000,
    seed: int = 42,
) -> Tuple[RetrievalBenchmark, RetrievalBenchmark, RetrievalBenchmark]:
    snap = resolve_cached_snapshot(hub_root, "datasets--orionweller--LIMIT")
    corpus_all: Dict[str, str] = {}
    with open(os.path.join(snap, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus_all[str(row["_id"])] = str(row["text"])

    queries_all: Dict[str, str] = {}
    with open(os.path.join(snap, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries_all[str(row["_id"])] = str(row["text"])

    qrels_all: Dict[str, Dict[str, float]] = {}
    with open(os.path.join(snap, "qrels.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if float(row["score"]) > 0:
                qrels_all.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])

    valid_queries = {qid: txt for qid, txt in queries_all.items() if qid in qrels_all}
    limit_full = RetrievalBenchmark(
        name="limit_full_50k",
        corpus=corpus_all,
        queries=valid_queries,
        qrels=qrels_all,
        max_doc_tokens=256,
        max_query_tokens=64,
    )

    rng = random.Random(seed)
    gold_dids = set()
    for rel in qrels_all.values():
        gold_dids.update(rel.keys())
    small_corpus = {did: corpus_all[did] for did in gold_dids if did in corpus_all}
    if len(small_corpus) < small_corpus_size:
        extras = [did for did in corpus_all.keys() if did not in small_corpus]
        rng.shuffle(extras)
        for did in extras[: small_corpus_size - len(small_corpus)]:
            small_corpus[did] = corpus_all[did]
    limit_small = RetrievalBenchmark(
        name="limit_goldpool",
        corpus=small_corpus,
        queries=valid_queries,
        qrels=qrels_all,
        max_doc_tokens=256,
        max_query_tokens=64,
    )

    andor_bench = build_andor_benchmark_from_limit(corpus_all, seed=seed + 77)
    return limit_full, limit_small, andor_bench


def parse_limit_items(text: str) -> List[str]:
    marker = " likes "
    if marker not in text:
        return []
    tail = text.split(marker, 1)[1].strip()
    if tail.endswith("."):
        tail = tail[:-1]
    if " and " in tail:
        head, last = tail.rsplit(" and ", 1)
        parts = [p.strip() for p in head.split(",") if p.strip()]
        if last.strip():
            parts.append(last.strip())
        return parts
    return [p.strip() for p in tail.split(",") if p.strip()]


def build_andor_benchmark_from_limit(
    corpus_all: Dict[str, str],
    num_and_queries: int = 200,
    num_or_queries: int = 200,
    corpus_size: int = 600,
    seed: int = 119,
) -> RetrievalBenchmark:
    rng = random.Random(seed)
    all_dids = list(corpus_all.keys())
    rng.shuffle(all_dids)
    sub_dids = all_dids[:corpus_size]
    sub_corpus = {did: corpus_all[did] for did in sub_dids}

    item_to_docs: Dict[str, Set[str]] = {}
    for did, txt in sub_corpus.items():
        for item in parse_limit_items(txt):
            item_to_docs.setdefault(item, set()).add(did)

    items = [it for it, ds in item_to_docs.items() if 2 <= len(ds) <= 150]
    rng.shuffle(items)

    queries: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, float]] = {}

    and_added = 0
    seen_pairs = set()
    for i in range(len(items)):
        if and_added >= num_and_queries:
            break
        a = items[i]
        docs_a = item_to_docs[a]
        for j in range(i + 1, min(len(items), i + 200)):
            b = items[j]
            inter = docs_a.intersection(item_to_docs[b])
            if 1 <= len(inter) <= 10 and (a, b) not in seen_pairs:
                seen_pairs.add((a, b))
                qid = f"and_{and_added}"
                queries[qid] = f"Who likes both {a} and {b}?"
                qrels[qid] = {d: 1.0 for d in inter}
                and_added += 1
                if and_added >= num_and_queries:
                    break

    or_added = 0
    for idx in range(0, len(items) - 1, 2):
        if or_added >= num_or_queries:
            break
        a, b = items[idx], items[idx + 1]
        union_docs = item_to_docs[a].union(item_to_docs[b])
        if 2 <= len(union_docs) <= 60:
            qid = f"or_{or_added}"
            queries[qid] = f"Who likes {a} or {b}?"
            qrels[qid] = {d: 1.0 for d in union_docs}
            or_added += 1

    return RetrievalBenchmark(
        name="andor_bench",
        corpus=sub_corpus,
        queries=queries,
        qrels=qrels,
        max_doc_tokens=256,
        max_query_tokens=64,
    )


def build_synthetic_kv_triples(num_triples: int = 96, num_items: int = 20, seed: int = 777) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    prefixes = [
        "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Kappa",
        "Lambda", "Sigma", "Omega", "Orion", "Vega", "Nova", "Cobalt", "Quartz",
        "Helios", "Zephyr", "Boreal", "Cinder", "Vertex", "Prism", "Matrix", "Vector",
    ]
    domains = [
        "Sensor", "Module", "Circuit", "Protocol", "Cluster", "Catalyst", "Isotope",
        "Archive", "Ledger", "Conduit", "Turbine", "Relay", "Beacon", "Lattice",
    ]
    attrs = [
        "voltage", "frequency", "checksum", "altitude", "pressure", "wavelength",
        "threshold", "impedance", "capacity", "bandwidth", "viscosity", "salinity",
    ]
    triples: List[Tuple[str, str, str]] = []
    for idx in range(num_triples):
        entries = []
        used_keys = set()
        while len(entries) < num_items:
            key = f"{rng.choice(prefixes)}-{rng.choice(domains)}-{rng.randint(10, 99)}"
            if key in used_keys:
                continue
            used_keys.add(key)
            val = f"{rng.choice(attrs)} {rng.randint(100, 999)}"
            entries.append((key, val))
        target_idx = rng.randint(0, num_items - 1)
        t_key, t_val = entries[target_idx]
        pos_doc = "; ".join(f"{k} records {v}" for k, v in entries) + "."
        neg_entries = list(entries)
        neg_entries[target_idx] = (
            f"{rng.choice(prefixes)}-{rng.choice(domains)}-{rng.randint(100, 999)}",
            f"{rng.choice(attrs)} {rng.randint(100, 999)}",
        )
        neg_doc = "; ".join(f"{k} records {v}" for k, v in neg_entries) + "."
        query = f"Which technical log contains {t_key} recording {t_val}?"
        triples.append((query, pos_doc, neg_doc))
    return triples


def build_disjoint_calib_and_train_data(
    cache_dir: str,
    num_calib_hotpot: int = 96,
    num_train_pairs: int = 12000,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str]]]:
    rng = random.Random(seed)
    corpus_ds = load_dataset("BeIR/hotpotqa", "corpus", split="corpus", cache_dir=cache_dir)
    queries_ds = load_dataset("BeIR/hotpotqa", "queries", split="queries", cache_dir=cache_dir)
    qrels_ds = load_dataset("BeIR/hotpotqa-qrels", split="train", cache_dir=cache_dir)

    needed_qids = set()
    needed_dids = set()
    pos_pairs: List[Tuple[str, str]] = []
    seen_q = set()
    target_total = num_calib_hotpot + num_train_pairs + 1000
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
        if len(pos_pairs) >= target_total:
            break

    q_ids_col = queries_ds["_id"]
    q_idx = [i for i, qid in enumerate(q_ids_col) if str(qid) in needed_qids]
    q_map = {str(r["_id"]): str(r["text"]) for r in queries_ds.select(q_idx)}

    c_ids_col = corpus_ds["_id"]
    c_idx = [i for i, did in enumerate(c_ids_col) if str(did) in needed_dids]
    d_map = {}
    for r in corpus_ds.select(c_idx):
        title = (r.get("title") or "").strip()
        text = (r.get("text") or "").strip()
        d_map[str(r["_id"])] = f"{title}\n{text}" if title and text else (title or text)

    valid_pairs = [(q_map[q], d_map[d]) for q, d in pos_pairs if q in q_map and d in d_map]
    rng.shuffle(valid_pairs)

    calib_raw = valid_pairs[:num_calib_hotpot]
    calib_triples: List[Tuple[str, str, str]] = []
    for i, (q_txt, pos_txt) in enumerate(calib_raw):
        neg_txt = calib_raw[(i + 1) % len(calib_raw)][1]
        calib_triples.append((q_txt, pos_txt, neg_txt))

    train_pairs = valid_pairs[num_calib_hotpot + 200 : num_calib_hotpot + 200 + num_train_pairs]

    try:
        qasper = load_dataset("allenai/qasper", split="train", cache_dir=cache_dir)
        qasper_pairs: List[Tuple[str, str]] = []
        for row in qasper:
            qas = row.get("qas", {})
            qs = qas.get("question", [])
            answers_list = qas.get("answers", [])
            full_text = row.get("full_text", {})
            paras = [p for sec in full_text.get("paragraphs", []) for p in sec if len(p) > 80]
            if not paras:
                continue
            for q_txt, ans_group in zip(qs, answers_list):
                ev = []
                for ans in ans_group.get("answer", []):
                    ev.extend(ans.get("evidence", []))
                ev_clean = [e for e in ev if isinstance(e, str) and len(e) > 40]
                if ev_clean:
                    doc_txt = "\n".join(ev_clean[:3])
                    qasper_pairs.append((str(q_txt), doc_txt))
            if len(qasper_pairs) >= 1500:
                break
        if qasper_pairs:
            train_pairs = train_pairs[: max(0, num_train_pairs - len(qasper_pairs))] + qasper_pairs
    except Exception:
        pass

    rng.shuffle(train_pairs)
    return calib_triples, train_pairs


@torch.no_grad()
def score_ga_retrieval_heads(
    teacher_bert: nn.Module,
    tokenizer,
    calib_triples: List[Tuple[str, str, str]],
    device: torch.device,
    batch_size: int = 32,
) -> List[Tuple[int, int, float]]:
    num_layers = int(teacher_bert.config.num_hidden_layers)
    num_heads = int(teacher_bert.config.num_attention_heads)
    kept_all = {l: list(range(num_heads)) for l in range(num_layers)}
    probe_model = HybridBertRetrievalModel(teacher_bert, kept_all).to(device).eval()

    q_texts = [BGE_QUERY_PREFIX + q for q, _, _ in calib_triples]
    p_texts = [p for _, p, _ in calib_triples]
    n_texts = [n for _, _, n in calib_triples]

    def tok_batches(texts: List[str], max_len: int) -> List[Dict[str, torch.Tensor]]:
        batches = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            batches.append({k: v.to(device) for k, v in enc.items()})
        return batches

    q_batches = tok_batches(q_texts, 96)
    p_batches = tok_batches(p_texts, 256)
    n_batches = tok_batches(n_texts, 256)

    def encode_all(batches: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        outs = []
        for b in batches:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                emb, _ = probe_model.encode_single(b["input_ids"], b["attention_mask"], b.get("token_type_ids"))
            outs.append(emb.float())
        return torch.cat(outs, dim=0)

    base_q = encode_all(q_batches)
    base_p = encode_all(p_batches)
    base_n = encode_all(n_batches)
    base_margin = (base_q * base_p).sum(dim=-1) - (base_q * base_n).sum(dim=-1)

    scores: List[Tuple[int, int, float]] = []
    for l_idx in range(num_layers):
        for h_idx in range(num_heads):
            probe_model.hybrid_layers[l_idx].ablate_head_idx = h_idx
            ab_q = encode_all(q_batches)
            ab_p = encode_all(p_batches)
            ab_n = encode_all(n_batches)
            probe_model.hybrid_layers[l_idx].ablate_head_idx = None

            ab_margin = (ab_q * ab_p).sum(dim=-1) - (ab_q * ab_n).sum(dim=-1)
            margin_drop = F.relu(base_margin - ab_margin).mean().item()
            cos_dist = (
                (1.0 - (base_q * ab_q).sum(dim=-1)).mean().item()
                + (1.0 - (base_p * ab_p).sum(dim=-1)).mean().item()
            ) * 0.5
            imp = margin_drop + 0.5 * cos_dist
            scores.append((l_idx, h_idx, float(imp)))

    del probe_model
    torch.cuda.empty_cache()
    return scores


def train_stage1_layer_alignment(
    teacher_bert: nn.Module,
    student: HybridBertRetrievalModel,
    tokenizer,
    train_texts: List[str],
    device: torch.device,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> float:
    set_all_seeds(seed)
    student.set_stage1_trainable()
    student.train()
    teacher_bert.eval()

    captured_inputs: Dict[int, torch.Tensor] = {}
    captured_contexts: Dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(l_idx: int):
        def _hook(module, inp, out):
            captured_inputs[l_idx] = inp[0].detach()
            captured_contexts[l_idx] = out[0].detach()
        return _hook

    for l_idx, layer in enumerate(teacher_bert.encoder.layer):
        hooks.append(layer.attention.self.register_forward_hook(make_hook(l_idx)))

    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr * 0.05)

    n_texts = len(train_texts)
    rng = random.Random(seed)
    order = list(range(n_texts))
    rng.shuffle(order)
    cursor = 0
    last_mse = 0.0

    for step in range(1, steps + 1):
        if cursor + batch_size > n_texts:
            rng.shuffle(order)
            cursor = 0
        batch_texts = [train_texts[i] for i in order[cursor : cursor + batch_size]]
        cursor += batch_size

        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        captured_inputs.clear()
        captured_contexts.clear()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            teacher_bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        ext_mask = (1.0 - attention_mask[:, None, None, :].to(torch.float32)) * (-10000.0)
        valid_f = attention_mask.to(torch.float32).unsqueeze(-1)
        denom = valid_f.sum().clamp(min=1.0)

        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        total_mse = 0.0
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for l_idx, h_layer in enumerate(student.hybrid_layers):
                if len(h_layer.ssm_heads) == 0:
                    continue
                h_in = captured_inputs[l_idx]
                t_ctx = captured_contexts[l_idx]
                s_ctx, _ = h_layer(h_in, ext_mask.to(h_in.dtype))
                diff = (s_ctx.float() - t_ctx.float()) * valid_f
                mse = diff.pow(2).sum() / (denom * s_ctx.shape[-1])
                cos_l = (1.0 - F.cosine_similarity(s_ctx.float(), t_ctx.float(), dim=-1)) * attention_mask.float()
                cos_mean = cos_l.sum() / denom
                total_loss = total_loss + (mse + 0.5 * cos_mean)
                total_mse += float(mse.item())

        n_active = max(sum(1 for h in student.hybrid_layers if len(h.ssm_heads) > 0), 1)
        loss = total_loss / float(n_active)
        if loss.requires_grad:
            loss.backward()
            student.zero_stage1_kept_grads()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()
        last_mse = total_mse / float(n_active)
        if step in (1, 100, 200, 300, steps):
            print(f"    [stage1] step {step}/{steps} mse={last_mse:.5f}", flush=True)

    for hk in hooks:
        hk.remove()
    return last_mse


def train_stage2_e2e_distillation(
    teacher_bert: nn.Module,
    student: HybridBertRetrievalModel,
    tokenizer,
    train_pairs: List[Tuple[str, str]],
    device: torch.device,
    steps: int = 600,
    batch_size: int = 64,
    lr_ssm: float = 2e-4,
    lr_backbone: float = 4e-5,
    seed: int = 42,
) -> Dict[str, float]:
    set_all_seeds(seed + 1000)
    student.set_stage2_trainable()
    student.train()
    teacher_bert.eval()

    ssm_params = []
    backbone_params = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if "ssm_group" in name:
            ssm_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = []
    if ssm_params:
        param_groups.append({"params": ssm_params, "lr": lr_ssm})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=1e-6)

    n_pairs = len(train_pairs)
    rng = random.Random(seed + 2000)
    order = list(range(n_pairs))
    rng.shuffle(order)
    cursor = 0
    final_metrics = {"loss": 0.0, "emb_l2": 0.0, "tok_cos": 0.0, "sim_kl": 0.0}

    for step in range(1, steps + 1):
        if cursor + batch_size > n_pairs:
            rng.shuffle(order)
            cursor = 0
        batch = [train_pairs[i] for i in order[cursor : cursor + batch_size]]
        cursor += batch_size

        q_enc = tokenizer(
            [BGE_QUERY_PREFIX + q for q, _ in batch],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        d_enc = tokenizer(
            [d for _, d in batch],
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        )
        q_ids = q_enc["input_ids"].to(device)
        q_mask = q_enc["attention_mask"].to(device)
        q_tt = q_enc.get("token_type_ids")
        q_tt = q_tt.to(device) if q_tt is not None else None

        d_ids = d_enc["input_ids"].to(device)
        d_mask = d_enc["attention_mask"].to(device)
        d_tt = d_enc.get("token_type_ids")
        d_tt = d_tt.to(device) if d_tt is not None else None

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            th_q = teacher_bert(input_ids=q_ids, attention_mask=q_mask, token_type_ids=q_tt).last_hidden_state
            th_d = teacher_bert(input_ids=d_ids, attention_mask=d_mask, token_type_ids=d_tt).last_hidden_state
            tq = F.normalize(th_q[:, 0, :].float(), p=2, dim=-1)
            td = F.normalize(th_d[:, 0, :].float(), p=2, dim=-1)
            t_sim = tq @ td.T

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            sq, sh_q = student.encode_single(q_ids, q_mask, q_tt)
            sd, sh_d = student.encode_single(d_ids, d_mask, d_tt)

        sq_f = sq.float()
        sd_f = sd.float()
        s_sim = sq_f @ sd_f.T

        l_emb = (sq_f - tq).pow(2).sum(dim=-1).mean() + (sd_f - td).pow(2).sum(dim=-1).mean()

        q_cos = ((1.0 - F.cosine_similarity(sh_q.float(), th_q.float(), dim=-1)) * q_mask.float()).sum() / q_mask.float().sum().clamp(min=1.0)
        d_cos = ((1.0 - F.cosine_similarity(sh_d.float(), th_d.float(), dim=-1)) * d_mask.float()).sum() / d_mask.float().sum().clamp(min=1.0)
        l_tok = 0.5 * (q_cos + d_cos)

        tau = 0.05
        p_t = F.softmax(t_sim / tau, dim=-1)
        log_p_s = F.log_softmax(s_sim / tau, dim=-1)
        l_kl = F.kl_div(log_p_s, p_t, reduction="batchmean")
        l_sim_mse = F.mse_loss(s_sim, t_sim)

        labels = torch.arange(s_sim.shape[0], device=device)
        l_nce = F.cross_entropy(s_sim / tau, labels)

        loss = 2.0 * l_emb + 1.0 * l_tok + 2.0 * (l_kl + 5.0 * l_sim_mse) + 0.5 * l_nce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        final_metrics = {
            "loss": float(loss.item()),
            "emb_l2": float(l_emb.item()),
            "tok_cos": float(l_tok.item()),
            "sim_kl": float(l_kl.item()),
        }
        if step in (1, 150, 300, 450, steps):
            print(
                f"    [stage2] step {step}/{steps} loss={final_metrics['loss']:.4f} "
                f"emb_l2={final_metrics['emb_l2']:.4f} tok_cos={final_metrics['tok_cos']:.4f} "
                f"sim_kl={final_metrics['sim_kl']:.4f}",
                flush=True,
            )
    return final_metrics


def train_quasar_h_multivec_head(
    base_hybrid: HybridBertRetrievalModel,
    tokenizer,
    train_pairs: List[Tuple[str, str]],
    kv_triples: List[Tuple[str, str, str]],
    device: torch.device,
    num_landmarks: int = 16,
    proj_dim: int = 128,
    steps: int = 400,
    batch_size: int = 32,
    seed: int = 42,
) -> HybridBertRetrievalModel:
    set_all_seeds(seed + 5000)
    kept_map = {l: list(hl.kept_heads) for l, hl in enumerate(base_hybrid.hybrid_layers)}
    mv_model = HybridBertRetrievalModel(
        teacher_bert=base_hybrid.bert,
        kept_heads_by_layer=kept_map,
        chunk_size=64,
        multivec_landmarks=num_landmarks,
        proj_dim=proj_dim,
    )
    mv_model.bert.load_state_dict(base_hybrid.bert.state_dict())
    mv_model = mv_model.to(device)
    mv_model.train()

    head_params = []
    backbone_params = []
    for name, p in mv_model.named_parameters():
        if name.startswith("shared_proj") or name.startswith("telescoping_head"):
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 3e-4},
            {"params": backbone_params, "lr": 1.5e-5},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=1e-6)

    mixed_pairs: List[Tuple[str, str, bool]] = [(q, d, True) for q, d in train_pairs[:8000]]
    extra_kv = build_synthetic_kv_triples(num_triples=2000, num_items=24, seed=seed + 9001)
    for q, p, _ in extra_kv:
        mixed_pairs.append((q, p, False))

    rng = random.Random(seed + 6000)
    order = list(range(len(mixed_pairs)))
    rng.shuffle(order)
    cursor = 0

    for step in range(1, steps + 1):
        if cursor + batch_size > len(mixed_pairs):
            rng.shuffle(order)
            cursor = 0
        batch = [mixed_pairs[i] for i in order[cursor : cursor + batch_size]]
        cursor += batch_size

        q_enc = tokenizer(
            [(BGE_QUERY_PREFIX + q if use_p else q) for q, _, use_p in batch],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        d_enc = tokenizer(
            [d for _, d, _ in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        q_ids = q_enc["input_ids"].to(device)
        q_mask = q_enc["attention_mask"].to(device)
        d_ids = d_enc["input_ids"].to(device)
        d_mask = d_enc["attention_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            q_tok, q_valid = mv_model.encode_multivec_tokens(q_ids, q_mask)
            q_anc = q_tok[:, 0, :]
            d_out = mv_model.encode_multivec_landmarks(d_ids, d_mask)

        scores = quasar_score_matrix(
            query_global=q_anc.float(),
            query_tokens=q_tok.float(),
            query_mask=q_valid,
            doc_global=d_out["anchor_proj"].float(),
            doc_landmarks=d_out["landmarks"].float(),
            doc_landmark_mask=d_out["landmark_mask"],
            alpha_global=0.25,
            alpha_maxsim=0.55,
            alpha_qcsr=0.20,
            qcsr_tau=0.15,
        )
        labels = torch.arange(scores.shape[0], device=device)
        l_main = F.cross_entropy(scores / 0.05, labels)
        l_anc = F.cross_entropy((q_anc.float() @ d_out["anchor_proj"].float().T) / 0.05, labels)
        l_orth = orthogonal_diversity_loss(d_out["landmarks"].float(), d_out["landmark_mask"])
        loss = l_main + 0.3 * l_anc + 0.35 * l_orth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mv_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    return mv_model


@torch.no_grad()
def evaluate_single_vector_benchmark(
    model: nn.Module,
    tokenizer,
    bench: RetrievalBenchmark,
    device: torch.device,
    use_bge_prefix: bool = True,
    batch_size: int = 256,
    is_raw_bert: bool = False,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor, List[str], List[str]]:
    model.eval()
    doc_ids = list(bench.corpus.keys())
    doc_texts = [bench.corpus[d] for d in doc_ids]
    q_ids = list(bench.queries.keys())
    q_texts = [(BGE_QUERY_PREFIX + bench.queries[q]) if use_bge_prefix else bench.queries[q] for q in q_ids]

    def encode_texts(texts: List[str], max_len: int) -> torch.Tensor:
        embs = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            tt = enc.get("token_type_ids")
            tt = tt.to(device) if tt is not None else None
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if is_raw_bert:
                    h = model(input_ids=ids, attention_mask=mask, token_type_ids=tt).last_hidden_state
                    e = F.normalize(h[:, 0, :].float(), p=2, dim=-1)
                else:
                    e, _ = model.encode_single(ids, mask, tt)
                    e = e.float()
            embs.append(e)
        return torch.cat(embs, dim=0)

    q_emb = encode_texts(q_texts, bench.max_query_tokens)
    d_emb = encode_texts(doc_texts, bench.max_doc_tokens)

    rankings: Dict[str, List[str]] = {}
    top_k = min(100, len(doc_ids))
    d_emb_t = d_emb.T
    for qi in range(0, len(q_ids), 256):
        sim = q_emb[qi : qi + 256] @ d_emb_t
        _, top_idx = torch.topk(sim, k=top_k, dim=-1)
        top_idx_cpu = top_idx.cpu().tolist()
        for offset, row_idx in enumerate(top_idx_cpu):
            rankings[q_ids[qi + offset]] = [doc_ids[j] for j in row_idx]

    metrics = evaluate_rankings(rankings, bench.qrels, ks=(1, 2, 5, 10, 100))
    return metrics, q_emb.cpu(), d_emb.cpu(), q_ids, doc_ids


@torch.no_grad()
def evaluate_token_maxsim_benchmark(
    model: nn.Module,
    tokenizer,
    bench: RetrievalBenchmark,
    device: torch.device,
    batch_size: int = 128,
    is_raw_bert: bool = False,
) -> Dict[str, float]:
    model.eval()
    doc_ids = list(bench.corpus.keys())
    doc_texts = [bench.corpus[d] for d in doc_ids]
    q_ids = list(bench.queries.keys())
    q_texts = [bench.queries[q] for q in q_ids]

    q_enc_all = tokenizer(
        q_texts,
        padding=True,
        truncation=True,
        max_length=bench.max_query_tokens,
        return_tensors="pt",
    )
    q_embs_list = []
    q_masks_list = []
    for i in range(0, len(q_ids), batch_size):
        ids = q_enc_all["input_ids"][i : i + batch_size].to(device)
        mask = q_enc_all["attention_mask"][i : i + batch_size].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if is_raw_bert:
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            else:
                h = model.encode_hidden(ids, mask)
            h_n = F.normalize(h.float(), p=2, dim=-1).to(torch.float16)
        q_embs_list.append(h_n.cpu())
        q_masks_list.append(mask.bool().cpu())

    q_embs_all = torch.cat(q_embs_list, dim=0)
    q_masks_all = torch.cat(q_masks_list, dim=0)
    num_q = len(q_ids)
    num_d = len(doc_ids)
    score_mat = torch.empty(num_q, num_d, dtype=torch.float32, device="cpu")

    doc_chunk = 128
    q_chunk = 64
    for di in range(0, num_d, doc_chunk):
        enc = tokenizer(
            doc_texts[di : di + doc_chunk],
            padding=True,
            truncation=True,
            max_length=bench.max_doc_tokens,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if is_raw_bert:
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            else:
                h = model.encode_hidden(ids, mask)
            d_n = F.normalize(h.float(), p=2, dim=-1).to(torch.float16)
        d_mask = mask.bool()
        cur_nd = d_n.shape[0]
        for qi in range(0, num_q, q_chunk):
            qt = q_embs_all[qi : qi + q_chunk].to(device)
            qm = q_masks_all[qi : qi + q_chunk].to(device)
            sims = torch.einsum("qme,nle->qnml", qt, d_n)
            sims = sims.masked_fill(~d_mask.unsqueeze(0).unsqueeze(2), -1e4)
            max_tok = sims.max(dim=-1).values.float()
            q_f = qm.float().unsqueeze(1)
            score_block = (max_tok * q_f).sum(dim=-1) / q_f.sum(dim=-1).clamp(min=1.0)
            score_mat[qi : qi + qt.shape[0], di : di + cur_nd] = score_block.cpu()

    top_k = min(100, num_d)
    _, top_idx = torch.topk(score_mat, k=top_k, dim=-1)
    rankings: Dict[str, List[str]] = {}
    for qi, row in enumerate(top_idx.tolist()):
        rankings[q_ids[qi]] = [doc_ids[j] for j in row]
    return evaluate_rankings(rankings, bench.qrels, ks=(1, 2, 5, 10, 100))


@torch.no_grad()
def evaluate_quasar_h_landmarks_benchmark(
    mv_model: HybridBertRetrievalModel,
    tokenizer,
    bench: RetrievalBenchmark,
    device: torch.device,
    use_bge_prefix: bool = True,
    batch_size: int = 128,
) -> Dict[str, float]:
    mv_model.eval()
    doc_ids = list(bench.corpus.keys())
    doc_texts = [bench.corpus[d] for d in doc_ids]
    q_ids = list(bench.queries.keys())
    q_texts = [(BGE_QUERY_PREFIX + bench.queries[q]) if use_bge_prefix else bench.queries[q] for q in q_ids]

    d_anc_list, d_lm_list, d_lmask_list = [], [], []
    for i in range(0, len(doc_texts), batch_size):
        enc = tokenizer(
            doc_texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=bench.max_doc_tokens,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = mv_model.encode_multivec_landmarks(ids, mask)
        d_anc_list.append(out["anchor_proj"].to(torch.float16).cpu())
        d_lm_list.append(out["landmarks"].to(torch.float16).cpu())
        d_lmask_list.append(out["landmark_mask"].cpu())

    d_anc_all = torch.cat(d_anc_list, dim=0)
    d_lm_all = torch.cat(d_lm_list, dim=0)
    d_lmask_all = torch.cat(d_lmask_list, dim=0)

    q_anc_list, q_tok_list, q_mask_list = [], [], []
    max_q_len = bench.max_query_tokens
    for i in range(0, len(q_texts), batch_size):
        enc = tokenizer(
            q_texts[i : i + batch_size],
            padding="max_length",
            truncation=True,
            max_length=max_q_len,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            q_tok, q_valid = mv_model.encode_multivec_tokens(ids, mask)
        q_anc_list.append(q_tok[:, 0, :].float().cpu())
        q_tok_list.append(q_tok.float().cpu())
        q_mask_list.append(q_valid.cpu())

    q_anc_all = torch.cat(q_anc_list, dim=0)
    q_tok_all = torch.cat(q_tok_list, dim=0)
    q_mask_all = torch.cat(q_mask_list, dim=0)

    num_q = len(q_ids)
    num_d = len(doc_ids)
    top_k = min(100, num_d)
    rankings: Dict[str, List[str]] = {}

    doc_chunk = 1024
    q_chunk = 32
    for qi in range(0, num_q, q_chunk):
        qa = q_anc_all[qi : qi + q_chunk].to(device)
        qt = q_tok_all[qi : qi + q_chunk].to(device)
        qm = q_mask_all[qi : qi + q_chunk].to(device)
        cur_nq = qa.shape[0]
        full_scores = torch.empty(cur_nq, num_d, dtype=torch.float32, device="cpu")
        for di in range(0, num_d, doc_chunk):
            da = d_anc_all[di : di + doc_chunk].to(device=device, dtype=torch.float32)
            dl = d_lm_all[di : di + doc_chunk].to(device=device, dtype=torch.float32)
            dm = d_lmask_all[di : di + doc_chunk].to(device=device)
            sc = quasar_score_matrix(
                query_global=qa,
                query_tokens=qt,
                query_mask=qm,
                doc_global=da,
                doc_landmarks=dl,
                doc_landmark_mask=dm,
                alpha_global=0.25,
                alpha_maxsim=0.55,
                alpha_qcsr=0.20,
                qcsr_tau=0.15,
            )
            full_scores[:, di : di + da.shape[0]] = sc.cpu()
        _, top_idx = torch.topk(full_scores, k=top_k, dim=-1)
        for offset, row in enumerate(top_idx.tolist()):
            rankings[q_ids[qi + offset]] = [doc_ids[j] for j in row]

    return evaluate_rankings(rankings, bench.qrels, ks=(1, 2, 5, 10, 100))


def compute_distillation_fidelity(
    teacher_q: torch.Tensor,
    teacher_d: torch.Tensor,
    student_q: torch.Tensor,
    student_d: torch.Tensor,
) -> Dict[str, float]:
    cos_q = (teacher_q * student_q).sum(dim=-1).mean().item()
    cos_d = (teacher_d * student_d).sum(dim=-1).mean().item()
    eps_q = math.sqrt(max((teacher_q - student_q).pow(2).sum(dim=-1).mean().item(), 0.0))
    eps_d = math.sqrt(max((teacher_d - student_d).pow(2).sum(dim=-1).mean().item(), 0.0))
    t_top1 = (teacher_q @ teacher_d.T).argmax(dim=-1)
    s_top1 = (student_q @ student_d.T).argmax(dim=-1)
    top1_agree = (t_top1 == s_top1).float().mean().item()
    return {
        "cos_q": round(cos_q, 5),
        "cos_d": round(cos_d, 5),
        "mean_cos": round(0.5 * (cos_q + cos_d), 5),
        "eps_l2": round(0.5 * (eps_q + eps_d), 5),
        "teacher_top1_agreement": round(top1_agree, 5),
    }


def save_per_arm_and_merge(out_dir: str, model_key: str, data: dict, meta: dict) -> None:
    per_dir = os.path.join(out_dir, "per_arm")
    os.makedirs(per_dir, exist_ok=True)
    arm_path = os.path.join(per_dir, f"{model_key}.json")
    tmp_path = arm_path + f".tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"model_key": model_key, "data": data}, f, indent=2)
    os.replace(tmp_path, arm_path)

    merged = dict(meta)
    merged["models"] = {}
    for p in sorted(glob.glob(os.path.join(per_dir, "*.json"))):
        try:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            merged["models"][obj["model_key"]] = obj["data"]
        except Exception:
            pass
    merged_path = os.path.join(out_dir, "hybrid_results.json")
    tmp_m = merged_path + f".tmp.{os.getpid()}"
    with open(tmp_m, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    os.replace(tmp_m, merged_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--user-hub", type=str, default="/data/home/jeffrey/.cache/huggingface/hub")
    parser.add_argument("--beir-cache", type=str, default="/data2/jeffrey/hf_cache/datasets")
    parser.add_argument("--out-dir", type=str, default="/data2/jeffrey/mamba-retrieval/results/hybrid_v2")
    parser.add_argument("--stage1-steps", type=int, default=400)
    parser.add_argument("--stage2-steps", type=int, default=600)
    parser.add_argument("--multivec-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-baselines", action="store_true")
    parser.add_argument("--run-multivec", action="store_true")
    parser.add_argument("--arms", nargs="*", default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    set_all_seeds(args.seed)

    bge_snap = resolve_cached_snapshot(args.user_hub, "models--BAAI--bge-small-en-v1.5")
    print(f"Loading Teacher BAAI/bge-small-en-v1.5 from {bge_snap}")
    tokenizer = AutoTokenizer.from_pretrained(bge_snap, local_files_only=True)
    teacher_bert = AutoModel.from_pretrained(bge_snap, local_files_only=True).to(device).eval()
    for p in teacher_bert.parameters():
        p.requires_grad = False

    num_layers = int(teacher_bert.config.num_hidden_layers)
    num_heads = int(teacher_bert.config.num_attention_heads)
    total_heads = num_layers * num_heads

    print("Loading evaluation benchmarks (strictly disjoint from training)...")
    bench_nf = load_beir_benchmark("nfcorpus", split="test", cache_dir=args.beir_cache, max_doc_tokens=512)
    bench_sf = load_beir_benchmark("scifact", split="test", cache_dir=args.beir_cache, max_doc_tokens=512)
    bench_fq = load_beir_benchmark("fiqa", split="test", cache_dir=args.beir_cache, max_corpus=5000, max_doc_tokens=512)
    bench_mf8 = build_multifacet_limit_audit(bench_sf, facets_per_doc=8, num_composite_docs=32, seed=202)
    bench_mf8.max_doc_tokens = 512
    bench_limit_full, bench_limit_small, bench_andor = load_official_limit_benchmarks(args.user_hub, seed=args.seed)

    eval_benches = [
        (bench_nf, True),
        (bench_sf, True),
        (bench_fq, True),
        (bench_mf8, True),
        (bench_limit_small, False),
        (bench_limit_full, False),
        (bench_andor, False),
    ]
    print("Benchmarks ready:", [(b.name, len(b.queries), len(b.corpus)) for b, _ in eval_benches])

    print("Building strictly disjoint calibration & training corpora (HotpotQA + QASPER + synthetic KV)...")
    calib_hotpot, train_pairs = build_disjoint_calib_and_train_data(
        cache_dir=args.beir_cache,
        num_calib_hotpot=96,
        num_train_pairs=12000,
        seed=args.seed,
    )
    calib_kv = build_synthetic_kv_triples(num_triples=96, num_items=20, seed=777)
    calib_all = calib_hotpot + calib_kv
    stage1_texts = [d for _, d in train_pairs] + [BGE_QUERY_PREFIX + q for q, _ in train_pairs[:4000]]
    print(f"Calibration triples={len(calib_all)} (96 HotpotQA + 96 Synth-KV), Train pairs={len(train_pairs)}")

    scores_path = os.path.join(args.out_dir, "ga_head_scores.json")
    if os.path.exists(scores_path):
        with open(scores_path, "r", encoding="utf-8") as f:
            cached_hs = json.load(f)
        head_scores = [(int(r["layer"]), int(r["head"]), float(r["score"])) for r in cached_hs["all_heads"]]
        head_scores_sorted = sorted(head_scores, key=lambda x: (-x[2], x[0], x[1]))
        print(
            "Loaded cached G&A head scores. Top-5:",
            [(l, h, round(s, 5)) for l, h, s in head_scores_sorted[:5]],
        )
    else:
        t0 = time.time()
        print("Scoring all 144 heads for Gather-and-Aggregate (G&A) retrieval importance...")
        head_scores = score_ga_retrieval_heads(teacher_bert, tokenizer, calib_all, device=device)
        head_scores_sorted = sorted(head_scores, key=lambda x: (-x[2], x[0], x[1]))
        with open(scores_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_layers": num_layers,
                    "num_heads": num_heads,
                    "scoring_seconds": round(time.time() - t0, 2),
                    "top_24_heads": [{"layer": l, "head": h, "score": s} for l, h, s in head_scores_sorted[:24]],
                    "bottom_12_heads": [{"layer": l, "head": h, "score": s} for l, h, s in head_scores_sorted[-12:]],
                    "all_heads": [{"layer": l, "head": h, "score": s} for l, h, s in head_scores_sorted],
                },
                f,
                indent=2,
            )
        print(
            f"Head scoring done in {time.time() - t0:.1f}s. Top-5 G&A heads:",
            [(l, h, round(s, 5)) for l, h, s in head_scores_sorted[:5]],
            "Bottom-3:",
            [(l, h, round(s, 5)) for l, h, s in head_scores_sorted[-3:]],
        )

    meta = {
        "teacher": "BAAI/bge-small-en-v1.5",
        "total_heads": total_heads,
        "stage1_steps": args.stage1_steps,
        "stage2_steps": args.stage2_steps,
        "seed": args.seed,
    }

    _, teacher_sf_q, teacher_sf_d, _, _ = evaluate_single_vector_benchmark(
        teacher_bert, tokenizer, bench_sf, device=device, use_bge_prefix=True, is_raw_bert=True
    )

    if args.run_baselines or args.arms is None:
        print("\n=== Evaluating BM25 Lexical Reference ===", flush=True)
        bm25_entry = {"kept_heads": 0, "total_heads": total_heads, "kept_pct": 0.0, "benchmarks": {}}
        for b, _ in eval_benches:
            bm_idx = BM25Retriever()
            bm_idx.index(b.corpus)
            rankings = bm_idx.retrieve(b.queries, top_k=100)
            m = evaluate_rankings(rankings, b.qrels, ks=(1, 2, 5, 10, 100))
            bm25_entry["benchmarks"][b.name] = m
            print(f"  [bm25] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)
        save_per_arm_and_merge(args.out_dir, "bm25", bm25_entry, meta)

        print("\n=== Evaluating Teacher: teacher_bge_small (100% Attention, Single-Vector) ===", flush=True)
        teacher_entry = {"kept_heads": total_heads, "total_heads": total_heads, "kept_pct": 100.0, "benchmarks": {}}
        for b, use_pref in eval_benches:
            m, _, _, _, _ = evaluate_single_vector_benchmark(
                teacher_bert, tokenizer, b, device=device, use_bge_prefix=use_pref, is_raw_bert=True
            )
            teacher_entry["benchmarks"][b.name] = m
            print(f"  [teacher_bge_small] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)
        save_per_arm_and_merge(args.out_dir, "teacher_bge_small", teacher_entry, meta)

        print("\n=== Evaluating Teacher Multi-Vector Token MaxSim (100% Attention, Zero-Shot) ===", flush=True)
        teacher_mv_entry = {"kept_heads": total_heads, "total_heads": total_heads, "kept_pct": 100.0, "benchmarks": {}}
        for b in [bench_sf, bench_mf8, bench_limit_small, bench_andor]:
            m = evaluate_token_maxsim_benchmark(teacher_bert, tokenizer, b, device=device, is_raw_bert=True)
            teacher_mv_entry["benchmarks"][b.name] = m
            print(f"  [teacher_bge_tok_maxsim] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)
        save_per_arm_and_merge(args.out_dir, "teacher_bge_tok_maxsim", teacher_mv_entry, meta)

    all_arms = [
        ("hybrid_ssm_0pct", 0, "ga_top", True),
        ("hybrid_ga_4pct", 6, "ga_top", True),
        ("hybrid_rand_4pct", 6, "random", True),
        ("hybrid_ga_8pct", 12, "ga_top", True),
        ("hybrid_rand_8pct", 12, "random", True),
        ("hybrid_bottom_8pct", 12, "ga_bottom", True),
        ("hybrid_uniform_8pct", 12, "uniform_last_layer", True),
        ("hybrid_ga_8pct_no_stage1", 12, "ga_top", False),
        ("hybrid_ga_17pct", 24, "ga_top", True),
    ]
    selected_arms = all_arms if args.arms is None else [a for a in all_arms if a[0] in set(args.arms)]
    saved_ga_8pct_model: Optional[HybridBertRetrievalModel] = None

    for arm_name, budget, sel_mode, run_stage1 in selected_arms:
        t_arm = time.time()
        print(f"\n=== Running Arm: {arm_name} (budget={budget}/{total_heads}, mode={sel_mode}, stage1={run_stage1}) ===", flush=True)
        kept_map = build_head_selection(head_scores, num_layers, num_heads, budget=budget, mode=sel_mode, seed=args.seed)
        student = HybridBertRetrievalModel(teacher_bert, kept_map, chunk_size=64).to(device)
        n_params = sum(p.numel() for p in student.parameters())

        stage1_mse = None
        if run_stage1 and budget < total_heads:
            stage1_mse = train_stage1_layer_alignment(
                teacher_bert=teacher_bert,
                student=student,
                tokenizer=tokenizer,
                train_texts=stage1_texts,
                device=device,
                steps=args.stage1_steps,
                batch_size=32,
                lr=1e-3,
                seed=args.seed,
            )
            print(f"  [{arm_name}] Stage 1 layer alignment final MSE={stage1_mse:.5f}", flush=True)

        s2_stats = train_stage2_e2e_distillation(
            teacher_bert=teacher_bert,
            student=student,
            tokenizer=tokenizer,
            train_pairs=train_pairs,
            device=device,
            steps=args.stage2_steps,
            batch_size=64,
            lr_ssm=2e-4,
            lr_backbone=4e-5,
            seed=args.seed,
        )
        print(f"  [{arm_name}] Stage 2 done: {s2_stats}", flush=True)

        arm_entry = {
            "kept_heads": budget,
            "total_heads": total_heads,
            "kept_pct": round(100.0 * budget / total_heads, 2),
            "selection_mode": sel_mode,
            "run_stage1": run_stage1,
            "num_params": n_params,
            "stage1_mse": stage1_mse,
            "stage2_stats": s2_stats,
            "kept_heads_by_layer": {str(k): v for k, v in kept_map.items()},
            "benchmarks": {},
        }

        for b, use_pref in eval_benches:
            m, qe, de, _, _ = evaluate_single_vector_benchmark(
                student, tokenizer, b, device=device, use_bge_prefix=use_pref, is_raw_bert=False
            )
            arm_entry["benchmarks"][b.name] = m
            if b.name == "beir_scifact":
                arm_entry["fidelity_scifact"] = compute_distillation_fidelity(teacher_sf_q, teacher_sf_d, qe, de)
            print(f"  [{arm_name}] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)

        arm_entry["elapsed_seconds"] = round(time.time() - t_arm, 2)
        save_per_arm_and_merge(args.out_dir, arm_name, arm_entry, meta)

        if arm_name == "hybrid_ga_8pct":
            saved_ga_8pct_model = copy.deepcopy(student).cpu()
            print("  [hybrid_ga_8pct_tok_maxsim] Evaluating zero-shot token MaxSim preservation (Theorem 8c)...", flush=True)
            mv_zero = {"kept_heads": 12, "total_heads": total_heads, "kept_pct": 8.33, "benchmarks": {}}
            for b in [bench_sf, bench_mf8, bench_limit_small, bench_andor]:
                m = evaluate_token_maxsim_benchmark(student, tokenizer, b, device=device, is_raw_bert=False)
                mv_zero["benchmarks"][b.name] = m
                print(f"  [hybrid_ga_8pct_tok_maxsim] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)
            save_per_arm_and_merge(args.out_dir, "hybrid_ga_8pct_tok_maxsim", mv_zero, meta)

        del student
        torch.cuda.empty_cache()

    if saved_ga_8pct_model is not None and (args.run_multivec or args.arms is None):
        for k_lm in [16, 32]:
            name = f"quasar_h_8pct_k{k_lm}"
            print(f"\n=== Training & Evaluating {name} (8.3% G&A Hybrid + QuaSAR Telescoping Landmarks K={k_lm}) ===", flush=True)
            t_mv = time.time()
            mv_model = train_quasar_h_multivec_head(
                base_hybrid=saved_ga_8pct_model,
                tokenizer=tokenizer,
                train_pairs=train_pairs,
                kv_triples=calib_kv,
                device=device,
                num_landmarks=k_lm,
                proj_dim=128,
                steps=args.multivec_steps,
                batch_size=32,
                seed=args.seed,
            )
            mv_entry = {
                "kept_heads": 12,
                "total_heads": total_heads,
                "kept_pct": 8.33,
                "num_landmarks": k_lm,
                "proj_dim": 128,
                "index_kb_per_doc": round((k_lm + 1) * 128 * 2 / 1024.0, 2),
                "benchmarks": {},
            }
            for b, use_pref in eval_benches:
                m = evaluate_quasar_h_landmarks_benchmark(
                    mv_model, tokenizer, b, device=device, use_bge_prefix=use_pref
                )
                mv_entry["benchmarks"][b.name] = m
                print(f"  [{name}] {b.name}: nDCG@10={m['nDCG@10']:.4f} R@2={m['Recall@2']:.4f} R@10={m['Recall@10']:.4f} R@100={m['Recall@100']:.4f}", flush=True)
            mv_entry["elapsed_seconds"] = round(time.time() - t_mv, 2)
            save_per_arm_and_merge(args.out_dir, name, mv_entry, meta)
            del mv_model
            torch.cuda.empty_cache()

    print("\nALL REQUESTED HYBRID DISTILLATION & LIMIT/ANDOR ARMS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
