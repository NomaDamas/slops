import argparse
import gc
import json
import os
import sys
import time
import torch
import torch.nn as nn
from transformers import BertConfig, BertModel, Mamba2Config

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from quasar.models import build_model


class MatchedTransformerRetriever(nn.Module):
    def __init__(self, hidden_size: int = 768, num_layers: int = 12, proj_dim: int = 128, max_pos: int = 16384):
        super().__init__()
        cfg = BertConfig(
            vocab_size=50288,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=12,
            intermediate_size=hidden_size * 4,
            max_position_embeddings=max_pos + 16,
            _attn_implementation="eager",
        )
        self.encoder = BertModel(cfg)
        self.proj = nn.Linear(hidden_size, proj_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.proj(out)


@torch.no_grad()
def measure_model(
    name: str,
    fn,
    lengths,
    device: torch.device,
    index_bytes_fn,
    warmup: int = 2,
    iters: int = 5,
):
    rows = []
    for seq_len in lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ids = torch.randint(10, 5000, (1, seq_len), device=device)
        mask = torch.ones(1, seq_len, device=device, dtype=torch.long)
        try:
            for _ in range(warmup):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(ids, mask)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(ids, mask)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            rows.append({
                "seq_len": seq_len,
                "latency_ms": round(ms, 2),
                "peak_vram_mb": round(peak_mb, 1),
                "index_kb_per_doc": round(index_bytes_fn(seq_len) / 1024.0, 2),
                "status": "ok",
            })
            print(f"  [{name}] L={seq_len}: {ms:.2f} ms, VRAM={peak_mb:.1f} MB, idx={index_bytes_fn(seq_len)/1024.0:.2f} KB", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({
                "seq_len": seq_len,
                "latency_ms": None,
                "peak_vram_mb": None,
                "index_kb_per_doc": round(index_bytes_fn(seq_len) / 1024.0, 2),
                "status": "oom",
            })
            print(f"  [{name}] L={seq_len}: OOM", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-path", type=str, default="/data2/jeffrey/mamba-retrieval/results/scaling_benchmark.json")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 1024, 2048, 4096, 8192, 16384, 32768])
    args = parser.parse_args()

    device = torch.device(args.device)
    m2_cfg = Mamba2Config(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=24,
        num_heads=24,
        n_groups=1,
        head_dim=64,
        state_size=128,
        expand=2,
        chunk_size=256,
    )

    out = {"gpu": torch.cuda.get_device_name(device), "lengths": args.lengths, "models": {}}

    mamba_single = build_model(
        variant="mamba_mean",
        backbone_name="/data2/jeffrey/mamba2_130m_local",
        proj_dim=256,
        gradient_checkpointing=False,
    ).to(device).to(torch.bfloat16).eval()
    out["models"]["mamba2_single_vector_fused"] = measure_model(
        "mamba2_single_vector_fused",
        lambda ids, mask: mamba_single.encode_documents(ids, mask),
        args.lengths,
        device,
        index_bytes_fn=lambda L: 256 * 2,
    )
    del mamba_single
    gc.collect()
    torch.cuda.empty_cache()

    quasar_model = build_model(
        variant="quasar",
        backbone_name="/data2/jeffrey/mamba2_130m_local",
        num_landmarks=16,
        proj_dim=256,
        gradient_checkpointing=False,
    ).to(device).to(torch.bfloat16).eval()
    out["models"]["quasar_k16_fused"] = measure_model(
        "quasar_k16_fused",
        lambda ids, mask: quasar_model.encode_documents(ids, mask),
        args.lengths,
        device,
        index_bytes_fn=lambda L: 17 * 256 * 2,
    )
    del quasar_model
    gc.collect()
    torch.cuda.empty_cache()

    eager_cfg = BertConfig(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=max(args.lengths) + 16,
    )
    trans_eager = BertModel(eager_cfg).to(device).to(torch.bfloat16).eval()
    if hasattr(trans_eager, "set_attn_implementation"):
        trans_eager.set_attn_implementation("eager")
    out["models"]["transformer_colbert_eager"] = measure_model(
        "transformer_colbert_eager",
        lambda ids, mask: trans_eager(input_ids=ids, attention_mask=mask).last_hidden_state,
        args.lengths,
        device,
        index_bytes_fn=lambda L: L * 128 * 2,
    )
    del trans_eager
    gc.collect()
    torch.cuda.empty_cache()

    sdpa_cfg = BertConfig(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=max(args.lengths) + 16,
    )
    trans_sdpa = BertModel(sdpa_cfg).to(device).to(torch.bfloat16).eval()
    if hasattr(trans_sdpa, "set_attn_implementation"):
        trans_sdpa.set_attn_implementation("sdpa")
    out["models"]["transformer_biencoder_sdpa"] = measure_model(
        "transformer_biencoder_sdpa",
        lambda ids, mask: trans_sdpa(input_ids=ids, attention_mask=mask).last_hidden_state.mean(dim=1),
        args.lengths,
        device,
        index_bytes_fn=lambda L: 768 * 2,
    )
    out["models"]["transformer_colbert_sdpa"] = [
        {
            **row,
            "index_kb_per_doc": round(row["seq_len"] * 128 * 2 / 1024.0, 2),
        }
        for row in out["models"]["transformer_biencoder_sdpa"]
    ]
    del trans_sdpa
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Scaling benchmark saved to", args.out_path, flush=True)


if __name__ == "__main__":
    main()
