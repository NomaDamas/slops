import argparse
import json
import os
from typing import Dict, List


def fmt_pct(val: float) -> str:
    return f"{val * 100.0:.2f}"


def generate_markdown_summary(results_path: str, scaling_path: str, out_md: str) -> None:
    with open(results_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    models = res.get("models", {})
    model_order = [
        m for m in [
            "bm25",
            "all-MiniLM-L6-v2",
            "jina-embeddings-v3",
            "mamba_last",
            "mamba_mean",
            "bimamba_mean",
            "mamba_latechunk",
            "quasar",
            "quasar_no_bi",
            "quasar_no_telescoping",
            "quasar_no_adaptive",
            "quasar_no_qcsr",
            "quasar_no_orth",
            "quasar_no_skip",
        ]
        if m in models
    ]
    for m in models.keys():
        if m not in model_order:
            model_order.append(m)

    lines: List[str] = ["# QuaSAR Empirical Results Summary", ""]

    real_benches = [
        "beir_nfcorpus",
        "beir_scifact",
        "beir_fiqa",
        "loco_courtlistener",
        "longembed_qmsum",
        "longembed_summscreen",
    ]
    present_real = [
        b for b in real_benches if any(b in models[m].get("benchmarks", {}) for m in model_order)
    ]

    if present_real:
        lines.append("## 1. Real IR & Long-Context Benchmarks (nDCG@10 %)")
        lines.append("")
        header = "| Model | " + " | ".join(present_real) + " | Avg |"
        sep = "| :--- | " + " | ".join(["---:"] * (len(present_real) + 1)) + " |"
        lines.extend([header, sep])
        for m in model_order:
            bmap = models[m].get("benchmarks", {})
            vals = []
            cells = []
            for b in present_real:
                if b in bmap and "nDCG@10" in bmap[b]:
                    v = bmap[b]["nDCG@10"]
                    vals.append(v)
                    cells.append(fmt_pct(v))
                else:
                    cells.append("-")
            avg_s = fmt_pct(sum(vals) / len(vals)) if vals else "-"
            lines.append(f"| `{m}` | " + " | ".join(cells) + f" | **{avg_s}** |")
        lines.append("")

    pos_benches = [f"audit_pos_depth_{d:03d}" for d in [0, 25, 50, 75, 100]]
    present_pos = [
        b for b in pos_benches if any(b in models[m].get("benchmarks", {}) for m in model_order)
    ]
    if present_pos:
        lines.append("## 2. Theorem 1–3 & 5 Audit: Positional Needle-in-a-Haystack Decay (4,096 Tokens, nDCG@10 %)")
        lines.append("")
        header = "| Model | Depth 0% | Depth 25% | Depth 50% | Depth 75% | Depth 100% | Avg | Max-Min Spread |"
        sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        lines.extend([header, sep])
        for m in model_order:
            bmap = models[m].get("benchmarks", {})
            vals = [bmap[b]["nDCG@10"] for b in present_pos if b in bmap and "nDCG@10" in bmap[b]]
            cells = [
                fmt_pct(bmap[b]["nDCG@10"]) if b in bmap and "nDCG@10" in bmap[b] else "-"
                for b in present_pos
            ]
            avg_s = fmt_pct(sum(vals) / len(vals)) if vals else "-"
            spread_s = fmt_pct(max(vals) - min(vals)) if vals else "-"
            lines.append(f"| `{m}` | " + " | ".join(cells) + f" | **{avg_s}** | {spread_s} |")
        lines.append("")

    mf_benches = [f"audit_multifacet_K{k}" for k in [2, 4, 8]]
    present_mf = [
        b for b in mf_benches if any(b in models[m].get("benchmarks", {}) for m in model_order)
    ]
    if present_mf:
        lines.append("## 3. Theorem 4 Audit: Multi-Facet Sign-Rank Stress Test (nDCG@10 %)")
        lines.append("")
        header = "| Model | K=2 Facets | K=4 Facets | K=8 Facets | Drop (K2→K8) |"
        sep = "| :--- | ---: | ---: | ---: | ---: |"
        lines.extend([header, sep])
        for m in model_order:
            bmap = models[m].get("benchmarks", {})
            vals = [bmap[b]["nDCG@10"] if b in bmap and "nDCG@10" in bmap[b] else None for b in present_mf]
            cells = [fmt_pct(v) if v is not None else "-" for v in vals]
            drop = fmt_pct(vals[0] - vals[-1]) if vals[0] is not None and vals[-1] is not None else "-"
            lines.append(f"| `{m}` | " + " | ".join(cells) + f" | {drop} |")
        lines.append("")

    rank_models = [m for m in model_order if models[m].get("rank_audits")]
    if rank_models:
        lines.append("## 4. Theorem 6 Audit: Empirical Landmark Effective Rank & Gershgorin Dominance")
        lines.append("")
        lines.append("| Model | Benchmark | $K$ | Effective Rank $r_{\\text{eff}}$ | Off-Diag Energy $\\mathcal{E}$ | Max Coherence | Gershgorin Full-Rank Rate |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for m in rank_models:
            for bname, rstat in models[m]["rank_audits"].items():
                lines.append(
                    f"| `{m}` | `{bname}` | {rstat['num_landmarks']} | {rstat['participation_ratio']:.2f} | "
                    f"{rstat['offdiag_energy']:.2f} | {rstat['max_coherence']:.3f} | {rstat['gershgorin_dominant_rate']*100:.1f}% |"
                )
        lines.append("")

    if os.path.exists(scaling_path):
        with open(scaling_path, "r", encoding="utf-8") as f:
            sc = json.load(f)
        lines.append(f"## 5. Hardware Scaling Benchmark ({sc.get('gpu', 'GPU')})")
        lines.append("")
        lines.append("| Model | Seq Len | Latency (ms/doc) | Peak VRAM (MB) | Index Footprint (KB/doc) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for mname, rows in sc.get("models", {}).items():
            for row in rows:
                lat = f"{row['latency_ms']:.2f}" if row["latency_ms"] is not None else "OOM"
                vram = f"{row['peak_vram_mb']:.1f}" if row["peak_vram_mb"] is not None else "OOM"
                lines.append(f"| `{mname}` | {row['seq_len']} | {lat} | {vram} | {row['index_kb_per_doc']:.2f} |")
        lines.append("")

    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote summary markdown to", out_md)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--scaling", type=str, default="")
    parser.add_argument("--out-md", type=str, required=True)
    args = parser.parse_args()
    generate_markdown_summary(args.results, args.scaling, args.out_md)


if __name__ == "__main__":
    main()
