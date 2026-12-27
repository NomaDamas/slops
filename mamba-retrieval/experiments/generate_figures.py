import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


def xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def svg_header(width: int, height: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .panel { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; }",
        "  .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3,3; }",
        "  .axis { stroke: #475569; stroke-width: 1.5; }",
        "  .title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "  .subtitle { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 12px; fill: #475569; }",
        "  .label { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 12px; font-weight: 600; fill: #1e293b; }",
        "  .tick { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 11px; fill: #475569; }",
        "  .legend { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 11.5px; fill: #1e293b; }",
        "  .annot { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.5px; font-weight: 600; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="8"/>',
    ]


def get_ndcg(models: Dict[str, Any], key: str, bench: str) -> Optional[float]:
    if key not in models:
        return None
    bm = models[key].get("benchmarks", {})
    if bench not in bm or "nDCG@10" not in bm[bench]:
        return None
    return float(bm[bench]["nDCG@10"]) * 100.0


def plot_positional_needle(models: Dict[str, Any], out_path: str) -> None:
    width, height = 920, 480
    pl, pr, pt, pb = 72, 235, 76, 68
    pw = width - pl - pr
    ph = height - pt - pb

    depths = [0, 25, 50, 75, 100]
    benches = [f"audit_pos_depth_{d:03d}" for d in depths]

    series = [
        ("quasar", "QuaSAR (Ours)", "#2563eb", 3.2, ""),
        ("quasar_no_bi", "QuaSAR Causal (no-bi)", "#0ea5e9", 2.2, "6,3"),
        ("mamba_latechunk", "Mamba Late-Chunk (K=16)", "#0d9488", 2.2, "4,3"),
        ("bimamba_mean", "BiMamba-2 Mean", "#f59e0b", 2.2, ""),
        ("mamba_mean", "Mamba-2 Mean", "#ea580c", 2.0, "6,4"),
        ("mamba_last", "Mamba-2 Last (Prior)", "#dc2626", 2.2, "2,3"),
        ("all-MiniLM-L6-v2", "all-MiniLM-L6-v2 (256 cap)", "#64748b", 2.0, "8,4"),
    ]

    ymax = 24.0
    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl}" y="32">4,096-Token Needle-in-a-Haystack Positional Depth Audit (Theorems 1, 3 &amp; 5)</text>')
    out.append(f'<text class="subtitle" x="{pl}" y="52">nDCG@10 (%) across needle depths (note: all-MiniLM-L6-v2 starts at 82.3% at 0% then collapses to 3.4%–4.6% past 256 tokens)</text>')
    out.append(f'<rect class="panel" x="{pl}" y="{pt}" width="{pw}" height="{ph}"/>')

    def sx(d: int) -> float:
        return pl + (d / 100.0) * pw

    def sy(v: float) -> float:
        clamped = min(max(v, 0.0), ymax)
        return pt + ph - (clamped / ymax) * ph

    for tick in [0, 4, 8, 12, 16, 20, 24]:
        y = sy(tick)
        out.append(f'<line class="grid" x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl-10}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    for d in depths:
        x = sx(d)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{pt+ph+20}" text-anchor="middle">{d}%</text>')

    trunc_x = sx(90)
    out.append(f'<rect x="{trunc_x:.1f}" y="{pt}" width="{pl+pw-trunc_x:.1f}" height="{ph}" fill="#fef3c7" opacity="0.45"/>')
    out.append(f'<text class="annot" x="{sx(95):.1f}" y="{pt+18}" text-anchor="middle" fill="#92400e">4K cap</text>')
    out.append(f'<text class="annot" x="{sx(95):.1f}" y="{pt+32}" text-anchor="middle" fill="#92400e">trunc.</text>')

    out.append(f'<line class="axis" x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="{pl+pw/2:.1f}" y="{height-18}" text-anchor="middle">Needle Position Depth inside 4,096-Token Document</text>')
    out.append(f'<text class="label" x="22" y="{pt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {pt+ph/2:.1f})">nDCG@10 (%)</text>')

    for key, label, color, sw, dash in series:
        pts: List[Tuple[int, float]] = []
        for d, b in zip(depths, benches):
            v = get_ndcg(models, key, b)
            if v is not None:
                pts.append((d, v))
        if not pts:
            continue
        poly = " ".join(f"{sx(d):.1f},{sy(v):.1f}" for d, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')
        for d, v in pts:
            cx, cy = sx(d), sy(v)
            r = 4.5 if key == "quasar" else 3.5
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
            if key == "quasar" and d in (0, 25, 50, 75):
                dy = -10 if d != 50 else -11
                out.append(f'<text class="annot" x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" fill="{color}">{v:.1f}%</text>')
            if key == "all-MiniLM-L6-v2" and d == 0 and v > ymax:
                out.append(f'<text class="annot" x="{cx+8:.1f}" y="{pt+14:.1f}" text-anchor="start" fill="{color}">↑ 82.3% (in 256-tok window)</text>')

    lx = pl + pw + 18
    ly = pt + 12
    out.append(f'<rect x="{lx-8}" y="{ly-12}" width="212" height="{len(series)*26+20}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    for idx, (key, label, color, sw, dash) in enumerate(series):
        y = ly + idx * 26 + 8
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx}" y1="{y}" x2="{lx+24}" y2="{y}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        out.append(f'<circle cx="{lx+12}" cy="{y}" r="3.2" fill="{color}"/>')
        out.append(f'<text class="legend" x="{lx+32}" y="{y+4}">{xml_escape(label)}</text>')

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def plot_multifacet_signrank(models: Dict[str, Any], out_path: str) -> None:
    width, height = 880, 460
    pl, pr, pt, pb = 72, 230, 76, 66
    pw = width - pl - pr
    ph = height - pt - pb

    ks = [2, 4, 8]
    benches = [f"audit_multifacet_K{k}" for k in ks]
    x_pos = {2: pl + pw * 0.12, 4: pl + pw * 0.50, 8: pl + pw * 0.88}

    series = [
        ("quasar", "QuaSAR (Ours, 120 steps)", "#2563eb", 3.4, ""),
        ("all-MiniLM-L6-v2", "all-MiniLM-L6-v2 (1B pairs)", "#64748b", 2.6, "7,4"),
        ("mamba_latechunk", "Mamba Late-Chunk (K=16)", "#0d9488", 2.2, "4,3"),
        ("bimamba_mean", "BiMamba-2 Mean (Single)", "#f59e0b", 2.2, ""),
        ("mamba_mean", "Mamba-2 Mean (Single)", "#ea580c", 2.2, "5,3"),
        ("mamba_last", "Mamba-2 Last (Prior)", "#dc2626", 2.2, "2,3"),
    ]

    ymax = 85.0
    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl}" y="32">Theorem 4 Empirical Audit: Breaking the Single-Vector Sign-Rank Wall</text>')
    out.append(f'<text class="subtitle" x="{pl}" y="52">Multi-Facet Document Retrieval nDCG@10 (%) as Distinct Topics per Document Grow (K = 2 → 4 → 8)</text>')
    out.append(f'<rect class="panel" x="{pl}" y="{pt}" width="{pw}" height="{ph}"/>')

    def sy(v: float) -> float:
        return pt + ph - (min(max(v, 0.0), ymax) / ymax) * ph

    for tick in [0, 20, 40, 60, 80]:
        y = sy(tick)
        out.append(f'<line class="grid" x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl-10}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    for k in ks:
        x = x_pos[k]
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}"/>')
        out.append(f'<text class="label" x="{x:.1f}" y="{pt+ph+22}" text-anchor="middle">K = {k} Facets</text>')

    out.append(f'<line class="axis" x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="{pl+pw/2:.1f}" y="{height-16}" text-anchor="middle">Number of Distinct Semantic Facets per Document</text>')
    out.append(f'<text class="label" x="22" y="{pt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {pt+ph/2:.1f})">nDCG@10 (%)</text>')

    for key, label, color, sw, dash in series:
        pts: List[Tuple[int, float]] = []
        for k, b in zip(ks, benches):
            v = get_ndcg(models, key, b)
            if v is not None:
                pts.append((k, v))
        if not pts:
            continue
        poly = " ".join(f"{x_pos[k]:.1f},{sy(v):.1f}" for k, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')
        for k, v in pts:
            cx, cy = x_pos[k], sy(v)
            r = 5.0 if key == "quasar" else 3.8
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.3"/>')
            if key == "quasar":
                dy = -11 if k != 4 else 16
                out.append(f'<text class="annot" x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" fill="{color}">{v:.1f}%</text>')
            elif key == "all-MiniLM-L6-v2":
                dy = -10 if k != 8 else 16
                out.append(f'<text class="annot" x="{cx:.1f}" y="{cy+dy:.1f}" text-anchor="middle" fill="{color}">{v:.1f}%</text>')
            elif key == "mamba_last" and k == 8:
                out.append(f'<text class="annot" x="{cx:.1f}" y="{cy+16:.1f}" text-anchor="middle" fill="{color}">{v:.1f}%</text>')

    q8 = get_ndcg(models, "quasar", "audit_multifacet_K8")
    m8 = get_ndcg(models, "all-MiniLM-L6-v2", "audit_multifacet_K8")
    if q8 is not None and m8 is not None and q8 > m8:
        x8 = x_pos[8]
        y_top, y_bot = sy(q8), sy(m8)
        out.append(f'<line x1="{x8+18:.1f}" y1="{y_top:.1f}" x2="{x8+18:.1f}" y2="{y_bot:.1f}" stroke="#16a34a" stroke-width="2"/>')
        out.append(f'<text class="annot" x="{x8+24:.1f}" y="{(y_top+y_bot)/2+4:.1f}" fill="#15803d">+{q8-m8:.1f} pts</text>')

    lx = pl + pw + 18
    ly = pt + 14
    out.append(f'<rect x="{lx-8}" y="{ly-12}" width="206" height="{len(series)*28+16}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    for idx, (key, label, color, sw, dash) in enumerate(series):
        y = ly + idx * 28 + 8
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx}" y1="{y}" x2="{lx+24}" y2="{y}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        out.append(f'<circle cx="{lx+12}" cy="{y}" r="3.4" fill="{color}"/>')
        out.append(f'<text class="legend" x="{lx+32}" y="{y+4}">{xml_escape(label)}</text>')

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def plot_architecture_progression(models: Dict[str, Any], out_path: str) -> None:
    width, height = 960, 480
    pl, pr, pt, pb = 72, 28, 76, 118
    pw = width - pl - pr
    ph = height - pt - pb

    candidates = [
        ("mamba_last", "Mamba Last"),
        ("mamba_mean", "Mamba Mean"),
        ("bimamba_mean", "BiMamba Mean"),
        ("mamba_latechunk", "LateChunk K=16"),
        ("quasar_no_skip", "w/o Feedthrough"),
        ("quasar_no_bi", "w/o Bidir"),
        ("quasar_no_telescoping", "w/o Telescope"),
        ("quasar_no_adaptive", "w/o SIE Adapt"),
        ("quasar_no_qcsr", "w/o QCSR"),
        ("quasar_no_orth", "w/o Orth Loss"),
        ("quasar", "QuaSAR (Full)"),
    ]
    present = [(k, lbl) for k, lbl in candidates if k in models]

    def avg_of(key: str, benches: List[str]) -> float:
        vals = [get_ndcg(models, key, b) for b in benches]
        valid = [v for v in vals if v is not None]
        return sum(valid) / len(valid) if valid else 0.0

    groups = [
        ("BEIR-3 Avg", ["beir_nfcorpus", "beir_scifact", "beir_fiqa"], "#2563eb"),
        ("4K Long-Doc Avg", ["loco_courtlistener", "longembed_qmsum"], "#0d9488"),
        ("4K Needle (0–75%)", ["audit_pos_depth_000", "audit_pos_depth_025", "audit_pos_depth_050", "audit_pos_depth_075"], "#f59e0b"),
        ("Multi-Facet K=8", ["audit_multifacet_K8"], "#7c3aed"),
    ]

    ymax = 50.0
    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl}" y="32">Mamba-2 Retrieval Evolution &amp; Complete 6-Component QuaSAR Ablation Suite</text>')
    out.append(f'<text class="subtitle" x="{pl}" y="52">Controlled 120-step synchronous B=32 GradCache training on identical AntonV/mamba2-130m-hf backbone (nDCG@10 %)</text>')
    out.append(f'<rect class="panel" x="{pl}" y="{pt}" width="{pw}" height="{ph}"/>')

    def sy(v: float) -> float:
        return pt + ph - (min(max(v, 0.0), ymax) / ymax) * ph

    for tick in [0, 10, 20, 30, 40, 50]:
        y = sy(tick)
        out.append(f'<line class="grid" x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl-10}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    n = max(len(present), 1)
    slot_w = pw / n
    bar_w = min((slot_w * 0.78) / len(groups), 16.0)
    cluster_w = bar_w * len(groups)

    for i, (key, lbl) in enumerate(present):
        cx = pl + (i + 0.5) * slot_w
        if key == "quasar":
            out.append(f'<rect x="{pl + i*slot_w + 2:.1f}" y="{pt}" width="{slot_w - 4:.1f}" height="{ph}" fill="#dbeafe" opacity="0.5"/>')
        x0 = cx - cluster_w / 2.0
        for g_idx, (_, benches, color) in enumerate(groups):
            val = avg_of(key, benches)
            bx = x0 + g_idx * bar_w
            by = sy(val)
            bh = max(pt + ph - by, 0.5)
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 1.2:.1f}" height="{bh:.1f}" fill="{color}" rx="1.5"/>')
        weight = "700" if key == "quasar" else "500"
        fill = "#1d4ed8" if key == "quasar" else "#1e293b"
        out.append(
            f'<text class="tick" style="font-weight:{weight};fill:{fill}" x="{cx:.1f}" y="{pt+ph+14}" '
            f'text-anchor="end" transform="rotate(-32 {cx:.1f} {pt+ph+14})">{xml_escape(lbl)}</text>'
        )

    out.append(f'<line class="axis" x1="{pl}" y1="{pt+ph}" x2="{pl+pw}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="22" y="{pt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {pt+ph/2:.1f})">nDCG@10 (%)</text>')

    lx = pl + 16
    ly = pt + 16
    out.append(f'<rect x="{lx-8}" y="{ly-12}" width="555" height="28" rx="5" fill="#ffffff" stroke="#e2e8f0" opacity="0.92"/>')
    cur_x = lx
    for g_label, _, color in groups:
        out.append(f'<rect x="{cur_x}" y="{ly-4}" width="12" height="12" rx="2" fill="{color}"/>')
        out.append(f'<text class="legend" x="{cur_x+18}" y="{ly+6}">{xml_escape(g_label)}</text>')
        cur_x += 136

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def plot_hardware_scaling(scaling_16k: Dict[str, Any], scaling_32k: Dict[str, Any], out_path: str) -> None:
    width, height = 960, 440
    pt, pb = 76, 70
    ph = height - pt - pb
    gap = 70
    pl1 = 76
    pw = 380
    pl2 = pl1 + pw + gap

    lengths = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    log_min_x = math.log2(512)
    log_max_x = math.log2(32768)

    def sx(pl: float, seq_len: int) -> float:
        frac = (math.log2(seq_len) - log_min_x) / (log_max_x - log_min_x)
        return pl + frac * pw

    m32 = scaling_32k.get("models", {})
    m16 = scaling_16k.get("models", {})

    eager_vram: List[Tuple[int, float]] = []
    for row in m16.get("transformer_colbert_eager", []):
        if row["peak_vram_mb"] is not None:
            eager_vram.append((row["seq_len"], row["peak_vram_mb"]))

    quasar_vram = [(r["seq_len"], r["peak_vram_mb"]) for r in m32.get("quasar_k16_fused", []) if r["peak_vram_mb"] is not None]
    mamba_vram = [(r["seq_len"], r["peak_vram_mb"]) for r in m32.get("mamba2_single_vector_fused", []) if r["peak_vram_mb"] is not None]
    sdpa_vram = [(r["seq_len"], r["peak_vram_mb"]) for r in m32.get("transformer_colbert_sdpa", []) if r["peak_vram_mb"] is not None]

    quasar_idx = [(r["seq_len"], r["index_kb_per_doc"]) for r in m32.get("quasar_k16_fused", [])]
    colbert_idx = [(r["seq_len"], r["index_kb_per_doc"]) for r in m32.get("transformer_colbert_sdpa", [])]
    dense_idx = [(r["seq_len"], r["index_kb_per_doc"]) for r in m32.get("transformer_biencoder_sdpa", [])]
    mamba_idx = [(r["seq_len"], r["index_kb_per_doc"]) for r in m32.get("mamba2_single_vector_fused", [])]

    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl1}" y="32">Hardware Scaling on NVIDIA RTX PRO 6000 Blackwell (512 → 32,768 Tokens)</text>')
    out.append(f'<text class="subtitle" x="{pl1}" y="52">Left: O(L) Peak VRAM vs O(L²) Attention Explosion  |  Right: Constant 8.5 KB/doc Index vs ColBERT 8,192 KB/doc (963.8× Smaller)</text>')

    y1_min, y1_max = math.log10(200.0), math.log10(60000.0)

    def sy1(val: float) -> float:
        frac = (math.log10(max(val, 200.0)) - y1_min) / (y1_max - y1_min)
        return pt + ph - frac * ph

    out.append(f'<rect class="panel" x="{pl1}" y="{pt}" width="{pw}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl1+pw/2:.1f}" y="{pt-10}" text-anchor="middle">(a) Peak Encoding VRAM (MB, Log Scale)</text>')
    for tick, lbl in [(256, "256"), (1024, "1 GB"), (4096, "4 GB"), (16384, "16 GB"), (32768, "32 GB")]:
        y = sy1(tick)
        out.append(f'<line class="grid" x1="{pl1}" y1="{y:.1f}" x2="{pl1+pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl1-8}" y="{y+4:.1f}" text-anchor="end">{lbl}</text>')
    for l in lengths:
        x = sx(pl1, l)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}"/>')
        lbl = f"{l//1024}K" if l >= 1024 else str(l)
        out.append(f'<text class="tick" x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle">{lbl}</text>')
    out.append(f'<line class="axis" x1="{pl1}" y1="{pt+ph}" x2="{pl1+pw}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl1}" y1="{pt}" x2="{pl1}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="{pl1+pw/2:.1f}" y="{height-24}" text-anchor="middle">Document Length (Tokens)</text>')

    for pts, color, sw, dash in [
        (eager_vram, "#dc2626", 2.8, ""),
        (quasar_vram, "#2563eb", 3.2, ""),
        (mamba_vram, "#0d9488", 2.0, "5,3"),
        (sdpa_vram, "#64748b", 2.0, "3,3"),
    ]:
        if not pts:
            continue
        poly = " ".join(f"{sx(pl1, l):.1f},{sy1(v):.1f}" for l, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')
        for l, v in pts:
            out.append(f'<circle cx="{sx(pl1, l):.1f}" cy="{sy1(v):.1f}" r="3.4" fill="{color}"/>')

    if eager_vram:
        lx16, ly16 = sx(pl1, 16384), sy1(31166.5)
        out.append(f'<text class="annot" x="{lx16-6:.1f}" y="{ly16-8:.1f}" text-anchor="end" fill="#dc2626">31.2 GB (16K)</text>')
        lx32 = sx(pl1, 32768)
        out.append(f'<text class="annot" x="{lx32-4:.1f}" y="{pt+18:.1f}" text-anchor="end" fill="#dc2626">OOM @ 32K</text>')
    if quasar_vram:
        q32x, q32y = sx(pl1, 32768), sy1(quasar_vram[-1][1])
        out.append(f'<text class="annot" x="{q32x-6:.1f}" y="{q32y-10:.1f}" text-anchor="end" fill="#2563eb">QuaSAR: 5.16 GB</text>')

    lx_a, ly_a = pl1 + 10, pt + 12
    out.append(f'<rect x="{lx_a-4}" y="{ly_a-8}" width="186" height="84" rx="5" fill="#ffffff" stroke="#e2e8f0" opacity="0.93"/>')
    for idx, (lbl, color, dash) in enumerate([
        ("Transformer Eager O(L²)", "#dc2626", ""),
        ("QuaSAR K=16 O(L)", "#2563eb", ""),
        ("Mamba-2 Single O(L)", "#0d9488", "5,3"),
        ("Transformer SDPA", "#64748b", "3,3"),
    ]):
        y = ly_a + idx * 19 + 6
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx_a+2}" y1="{y}" x2="{lx_a+22}" y2="{y}" stroke="{color}" stroke-width="2.4"{da}/>')
        out.append(f'<text class="tick" x="{lx_a+28}" y="{y+4}">{xml_escape(lbl)}</text>')

    y2_min, y2_max = math.log10(0.3), math.log10(16000.0)

    def sy2(val: float) -> float:
        frac = (math.log10(max(val, 0.3)) - y2_min) / (y2_max - y2_min)
        return pt + ph - frac * ph

    out.append(f'<rect class="panel" x="{pl2}" y="{pt}" width="{pw}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl2+pw/2:.1f}" y="{pt-10}" text-anchor="middle">(b) Index Storage Footprint (KB/doc, Log Scale)</text>')
    for tick, lbl in [(0.5, "0.5 KB"), (10, "10 KB"), (100, "100 KB"), (1024, "1 MB"), (8192, "8 MB")]:
        y = sy2(tick)
        out.append(f'<line class="grid" x1="{pl2}" y1="{y:.1f}" x2="{pl2+pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl2-8}" y="{y+4:.1f}" text-anchor="end">{lbl}</text>')
    for l in lengths:
        x = sx(pl2, l)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}"/>')
        lbl = f"{l//1024}K" if l >= 1024 else str(l)
        out.append(f'<text class="tick" x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle">{lbl}</text>')
    out.append(f'<line class="axis" x1="{pl2}" y1="{pt+ph}" x2="{pl2+pw}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl2}" y1="{pt}" x2="{pl2}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="{pl2+pw/2:.1f}" y="{height-24}" text-anchor="middle">Document Length (Tokens)</text>')

    for pts, color, sw, dash in [
        (colbert_idx, "#dc2626", 2.8, ""),
        (quasar_idx, "#2563eb", 3.4, ""),
        (dense_idx, "#64748b", 2.0, "4,3"),
        (mamba_idx, "#0d9488", 2.0, "2,3"),
    ]:
        if not pts:
            continue
        poly = " ".join(f"{sx(pl2, l):.1f},{sy2(v):.1f}" for l, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')
        for l, v in pts:
            out.append(f'<circle cx="{sx(pl2, l):.1f}" cy="{sy2(v):.1f}" r="3.4" fill="{color}"/>')

    x32b = sx(pl2, 32768)
    yc32 = sy2(8192.0)
    yq32 = sy2(8.5)
    out.append(f'<line x1="{x32b-14:.1f}" y1="{yc32+6:.1f}" x2="{x32b-14:.1f}" y2="{yq32-6:.1f}" stroke="#16a34a" stroke-width="2" stroke-dasharray="3,2"/>')
    out.append(f'<text class="annot" x="{x32b-20:.1f}" y="{(yc32+yq32)/2:.1f}" text-anchor="end" fill="#15803d">963.8× smaller!</text>')
    out.append(f'<text class="annot" x="{x32b-6:.1f}" y="{yc32-8:.1f}" text-anchor="end" fill="#dc2626">ColBERT: 8,192 KB</text>')
    out.append(f'<text class="annot" x="{x32b-6:.1f}" y="{yq32-9:.1f}" text-anchor="end" fill="#2563eb">QuaSAR: 8.5 KB (O(K))</text>')

    lx_b, ly_b = pl2 + 10, pt + 12
    out.append(f'<rect x="{lx_b-4}" y="{ly_b-8}" width="160" height="84" rx="5" fill="#ffffff" stroke="#e2e8f0" opacity="0.93"/>')
    for idx, (lbl, color, dash) in enumerate([
        ("ColBERT O(L) Tokens", "#dc2626", ""),
        ("QuaSAR K=16 O(K)", "#2563eb", ""),
        ("Dense Bi-Encoder O(1)", "#64748b", "4,3"),
        ("Mamba Single O(1)", "#0d9488", "2,3"),
    ]):
        y = ly_b + idx * 19 + 6
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx_b+2}" y1="{y}" x2="{lx_b+22}" y2="{y}" stroke="{color}" stroke-width="2.4"{da}/>')
        out.append(f'<text class="tick" x="{lx_b+28}" y="{y+4}">{xml_escape(lbl)}</text>')

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--scaling-16k", type=str, required=True)
    parser.add_argument("--scaling-32k", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(args.scaling_16k, "r", encoding="utf-8") as f:
        sc16 = json.load(f)
    with open(args.scaling_32k, "r", encoding="utf-8") as f:
        sc32 = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    models = res.get("models", {})
    plot_positional_needle(models, os.path.join(args.out_dir, "fig1_positional_needle.svg"))
    plot_multifacet_signrank(models, os.path.join(args.out_dir, "fig2_multifacet_signrank.svg"))
    plot_architecture_progression(models, os.path.join(args.out_dir, "fig3_ablation_and_baselines.svg"))
    plot_hardware_scaling(sc16, sc32, os.path.join(args.out_dir, "fig4_hardware_scaling.svg"))
    print("Generated 4 SVG figures in", args.out_dir)


if __name__ == "__main__":
    main()
