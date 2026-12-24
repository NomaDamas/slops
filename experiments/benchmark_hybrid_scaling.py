import argparse
import json
import os
import time
from typing import Dict, List

import torch
from transformers import BertConfig, BertModel

from quasar.hybrid import HybridBertRetrievalModel


def profile_model(
    model: HybridBertRetrievalModel,
    seq_lens: List[int],
    device: torch.device,
    repeats: int = 5,
) -> List[Dict]:
    rows = []
    model.eval()
    for seq_len in seq_lens:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ids = torch.randint(10, 20000, (1, seq_len), device=device)
        mask = torch.ones_like(ids)
        try:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model.encode_single(ids, mask)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(repeats):
                    _ = model.encode_single(ids, mask)
            torch.cuda.synchronize(device)
            lat_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            rows.append({"seq_len": seq_len, "latency_ms": round(lat_ms, 2), "peak_vram_mb": round(peak_mb, 1), "status": "ok"})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"seq_len": seq_len, "latency_ms": None, "peak_vram_mb": None, "status": "oom"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out", type=str, default="/data2/jeffrey/mamba-retrieval/results/hybrid_v2/hybrid_scaling.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    seq_lens = [512, 1024, 2048, 4096, 8192, 16384]
    cfg = BertConfig(
        vocab_size=30522,
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=1536,
        max_position_embeddings=32768,
    )
    base_bert = BertModel(cfg).eval()

    configs = [
        ("full_transformer_100pct", {l: list(range(12)) for l in range(12)}),
        ("hybrid_ga_17pct", {l: [0, 1] for l in range(12)}),
        ("hybrid_ga_8pct", {l: [0] for l in range(12)}),
        ("hybrid_ga_4pct", {l: ([0] if l % 2 == 0 else []) for l in range(12)}),
        ("pure_bimamba2_0pct", {l: [] for l in range(12)}),
    ]

    out = {"gpu": torch.cuda.get_device_name(device), "lengths": seq_lens, "models": {}}
    for name, kept in configs:
        m = HybridBertRetrievalModel(base_bert, kept, chunk_size=64).to(device)
        rows = profile_model(m, seq_lens, device)
        out["models"][name] = rows
        print(name, rows)
        del m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved hybrid scaling to", args.out)


if __name__ == "__main__":
    main()
