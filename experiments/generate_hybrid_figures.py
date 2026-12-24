import argparse
import json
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
        "  .tick { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.5px; fill: #475569; }",
        "  .legend { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 11px; fill: #1e293b; }",
        "  .annot { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.5px; font-weight: 600; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="8"/>',
    ]


def get_metric(models: Dict[str, Any], key: str, bench: str, metric: str = "nDCG@10") -> Optional[float]:
    if key not in models:
        return None
    bm = models[key].get("benchmarks", {})
    if bench not in bm or metric not in bm[bench]:
        return None
    return float(bm[bench][metric]) * 100.0


def get_beir3(models: Dict[str, Any], key: str) -> Optional[float]:
    vals = [get_metric(models, key, b) for b in ["beir_nfcorpus", "beir_scifact", "beir_fiqa"]]
    if any(v is None for v in vals):
        return None
    return sum(v for v in vals if v is not None) / 3.0


def plot_hybrid_pareto_and_controls(
    models: Dict[str, Any],
    init_kl_map: Dict[str, float],
    out_path: str,
) -> None:
    width, height = 980, 470
    pt, pb = 78, 86
    ph = height - pt - pb
    pl1, pw1 = 68, 415
    pl2, pw2 = pl1 + pw1 + 78, 395

    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl1}" y="30">Improvement 1 (QuaSAR-H): Retrieval-Aware Hybrid Distillation &amp; Controlled Head Selection</text>')
    out.append(f'<text class="subtitle" x="{pl1}" y="50">Distilled from BAAI/bge-small-en-v1.5 (144 heads) on disjoint HotpotQA+QASPER — Identical param count across all 8.3% controls</text>')

    out.append(f'<rect class="panel" x="{pl1}" y="{pt}" width="{pw1}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl1+pw1/2:.1f}" y="{pt-10}" text-anchor="middle">(a) BEIR-3 &amp; Multi-Facet K=8 vs. Attention Budget</text>')

    bar_models = [
        ("hybrid_ssm_0pct", "0% SSM", "#64748b"),
        ("hybrid_rand_4pct", "4.2% Rand", "#94a3b8"),
        ("hybrid_ga_4pct", "4.2% G&A", "#0ea5e9"),
        ("hybrid_bottom_8pct", "8.3% Bot", "#dc2626"),
        ("hybrid_uniform_8pct", "8.3% L11", "#f59e0b"),
        ("hybrid_rand_8pct", "8.3% Rand", "#a855f7"),
        ("hybrid_ga_8pct_no_stage1", "8.3% NoS1", "#fb7185"),
        ("hybrid_ga_8pct", "8.3% G&A", "#2563eb"),
        ("hybrid_ga_17pct", "16.7% G&A", "#1d4ed8"),
        ("teacher_bge_small", "100% Tchr", "#0f172a"),
    ]
    present = [(k, lbl, col) for k, lbl, col in bar_models if k in models]

    ymax = 60.0

    def sy1(v: float) -> float:
        return pt + ph - (min(max(v, 0.0), ymax) / ymax) * ph

    for tick in [0, 15, 30, 45, 60]:
        y = sy1(tick)
        out.append(f'<line class="grid" x1="{pl1}" y1="{y:.1f}" x2="{pl1+pw1}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl1-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    bm25_b3 = get_beir3(models, "bm25")
    if bm25_b3 is not None:
        yb = sy1(bm25_b3)
        out.append(f'<line x1="{pl1}" y1="{yb:.1f}" x2="{pl1+pw1}" y2="{yb:.1f}" stroke="#16a34a" stroke-width="1.6" stroke-dasharray="5,3"/>')
        out.append(f'<text class="annot" x="{pl1+6}" y="{yb-5:.1f}" fill="#15803d">BM25 BEIR-3 ({bm25_b3:.1f}%)</text>')

    yp1 = sy1(13.97)
    out.append(f'<line x1="{pl1}" y1="{yp1:.1f}" x2="{pl1+pw1}" y2="{yp1:.1f}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="2,3"/>')
    out.append(f'<text class="annot" x="{pl1+6}" y="{yp1-5:.1f}" fill="#b91c1c">Phase 1 Raw Mamba-2 (14.0%)</text>')

    n = max(len(present), 1)
    slot = pw1 / n
    bw = min(slot * 0.36, 13.0)
    for i, (k, lbl, col) in enumerate(present):
        cx = pl1 + (i + 0.5) * slot
        b3 = get_beir3(models, k) or 0.0
        mf8 = get_metric(models, k, "audit_multifacet_K8") or 0.0
        if k == "hybrid_ga_8pct":
            out.append(f'<rect x="{pl1+i*slot+1:.1f}" y="{pt}" width="{slot-2:.1f}" height="{ph}" fill="#dbeafe" opacity="0.55"/>')
        y_b3 = sy1(b3)
        y_mf = sy1(mf8)
        out.append(f'<rect x="{cx-bw-0.6:.1f}" y="{y_b3:.1f}" width="{bw:.1f}" height="{pt+ph-y_b3:.1f}" fill="{col}" rx="1.5"/>')
        out.append(f'<rect x="{cx+0.6:.1f}" y="{y_mf:.1f}" width="{bw:.1f}" height="{pt+ph-y_mf:.1f}" fill="{col}" opacity="0.42" stroke="{col}" stroke-width="0.8" rx="1.5"/>')
        fw = "700" if k in ("hybrid_ga_8pct", "hybrid_ga_17pct") else "500"
        out.append(
            f'<text class="tick" style="font-weight:{fw}" x="{cx:.1f}" y="{pt+ph+13}" text-anchor="end" '
            f'transform="rotate(-38 {cx:.1f} {pt+ph+13})">{xml_escape(lbl)}</text>'
        )

    out.append(f'<line class="axis" x1="{pl1}" y1="{pt+ph}" x2="{pl1+pw1}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl1}" y1="{pt}" x2="{pl1}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="20" y="{pt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {pt+ph/2:.1f})">nDCG@10 (%)</text>')
    out.append(f'<rect x="{pl1+pw1-188}" y="{pt+6}" width="182" height="24" rx="4" fill="#ffffff" stroke="#e2e8f0" opacity="0.93"/>')
    out.append(f'<rect x="{pl1+pw1-180}" y="{pt+12}" width="10" height="10" fill="#2563eb"/>')
    out.append(f'<text class="tick" x="{pl1+pw1-166}" y="{pt+21}">BEIR-3 Avg</text>')
    out.append(f'<rect x="{pl1+pw1-96}" y="{pt+12}" width="10" height="10" fill="#2563eb" opacity="0.42" stroke="#2563eb"/>')
    out.append(f'<text class="tick" x="{pl1+pw1-82}" y="{pt+21}">MF-K8</text>')

    out.append(f'<rect class="panel" x="{pl2}" y="{pt}" width="{pw2}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl2+pw2/2:.1f}" y="{pt-10}" text-anchor="middle">(b) Theorem 7 Proof: Post-Stage-1 Sim KL (Lower = Better)</text>')

    kl_order = [
        ("hybrid_ga_17pct", "16.7% Top-24 G&A", "#1d4ed8"),
        ("hybrid_ga_8pct", "8.3% Top-12 G&A", "#2563eb"),
        ("hybrid_ga_4pct", "4.2% Top-6 G&A", "#0ea5e9"),
        ("hybrid_uniform_8pct", "8.3% Uniform L11", "#f59e0b"),
        ("hybrid_rand_8pct", "8.3% Random-12", "#a855f7"),
        ("hybrid_rand_4pct", "4.2% Random-6", "#94a3b8"),
        ("hybrid_bottom_8pct", "8.3% Bottom-12", "#dc2626"),
        ("hybrid_ssm_0pct", "0.0% Pure SSM", "#475569"),
    ]
    kl_present = [(k, lbl, col, init_kl_map[k]) for k, lbl, col in kl_order if k in init_kl_map]
    xmax_kl = 2.0

    def sx2(v: float) -> float:
        return pl2 + (min(max(v, 0.0), xmax_kl) / xmax_kl) * pw2

    for tick in [0.0, 0.5, 1.0, 1.5, 2.0]:
        x = sx2(tick)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle">{tick:.1f}</text>')

    row_h = ph / max(len(kl_present), 1)
    bh = min(row_h * 0.58, 22.0)
    for i, (k, lbl, col, val) in enumerate(kl_present):
        cy = pt + (i + 0.5) * row_h
        w_bar = max(sx2(val) - pl2, 2.0)
        out.append(f'<rect x="{pl2}" y="{cy-bh/2:.1f}" width="{w_bar:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        out.append(f'<text class="annot" x="{pl2+w_bar+6:.1f}" y="{cy+4:.1f}" fill="{col}">{val:.3f} ({xml_escape(lbl)})</text>')

    out.append(f'<line class="axis" x1="{pl2}" y1="{pt+ph}" x2="{pl2+pw2}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl2}" y1="{pt}" x2="{pl2}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="{pl2+pw2/2:.1f}" y="{height-26}" text-anchor="middle">Initial Similarity KL vs. Teacher (Zero Stage-2 Steps)</text>')

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def plot_limit_andor_breakthrough(models: Dict[str, Any], out_path: str) -> None:
    width, height = 960, 450
    pt, pb = 78, 86
    ph = height - pt - pb
    pl1, pw1 = 68, 430
    pl2, pw2 = pl1 + pw1 + 76, 360

    out = svg_header(width, height)
    out.append(f'<text class="title" x="{pl1}" y="30">Breaking Official orionweller/LIMIT &amp; ANDOR with 8.3% G&amp;A Hybrid (91.7% BiMamba-2)</text>')
    out.append(f'<text class="subtitle" x="{pl1}" y="50">Left: LIMIT (goldpool) &amp; ANDOR nDCG@10 (%)  |  Right: Official 50,000-Doc LIMIT K-Scaling Law (K = 1 → 16 → 32)</text>')

    out.append(f'<rect class="panel" x="{pl1}" y="{pt}" width="{pw1}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl1+pw1/2:.1f}" y="{pt-10}" text-anchor="middle">(a) LIMIT (Goldpool) &amp; ANDOR Combinatorial nDCG@10 (%)</text>')

    cands_a = [
        ("teacher_bge_small", "Teacher 100%\n(K=1 Single)"),
        ("hybrid_ga_8pct", "Hybrid 8.3%\n(K=1 Single)"),
        ("quasar_h_8pct_k16", "QuaSAR-H 8.3%\n(K=16)"),
        ("quasar_h_8pct_k32", "QuaSAR-H 8.3%\n(K=32)"),
        ("teacher_bge_tok_maxsim", "Teacher 100%\n(Multi-Vec)"),
        ("hybrid_ga_8pct_tok_maxsim", "Hybrid 8.3%\n(Multi-Vec)"),
    ]
    pres_a = [(k, lbl) for k, lbl in cands_a if k in models]
    ymax_a = 80.0

    def sya(v: float) -> float:
        return pt + ph - (min(max(v, 0.0), ymax_a) / ymax_a) * ph

    for tick in [0, 20, 40, 60, 80]:
        y = sya(tick)
        out.append(f'<line class="grid" x1="{pl1}" y1="{y:.1f}" x2="{pl1+pw1}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl1-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    slot = pw1 / max(len(pres_a), 1)
    bw = min(slot * 0.34, 22.0)
    for i, (k, lbl) in enumerate(pres_a):
        cx = pl1 + (i + 0.5) * slot
        if k == "hybrid_ga_8pct_tok_maxsim":
            out.append(f'<rect x="{pl1+i*slot+2:.1f}" y="{pt}" width="{slot-4:.1f}" height="{ph}" fill="#dbeafe" opacity="0.55"/>')
        v_lim = get_metric(models, k, "limit_goldpool") or 0.0
        v_ao = get_metric(models, k, "andor_bench") or 0.0
        yl = sya(v_lim)
        ya = sya(v_ao)
        out.append(f'<rect x="{cx-bw-1.2:.1f}" y="{yl:.1f}" width="{bw:.1f}" height="{pt+ph-yl:.1f}" fill="#2563eb" rx="2"/>')
        out.append(f'<rect x="{cx+1.2:.1f}" y="{ya:.1f}" width="{bw:.1f}" height="{pt+ph-ya:.1f}" fill="#0d9488" rx="2"/>')
        out.append(f'<text class="annot" x="{cx-bw/2-1.2:.1f}" y="{yl-5:.1f}" text-anchor="middle" fill="#1d4ed8">{v_lim:.1f}</text>')
        out.append(f'<text class="annot" x="{cx+bw/2+1.2:.1f}" y="{ya-5:.1f}" text-anchor="middle" fill="#0f766e">{v_ao:.1f}</text>')
        lines = lbl.split("\n")
        for li, part in enumerate(lines):
            fw = "700" if "Hybrid 8.3%" in lines[0] and "Multi" in lines[1] else "500"
            out.append(f'<text class="tick" style="font-weight:{fw}" x="{cx:.1f}" y="{pt+ph+16+li*13}" text-anchor="middle">{xml_escape(part)}</text>')

    out.append(f'<line class="axis" x1="{pl1}" y1="{pt+ph}" x2="{pl1+pw1}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl1}" y1="{pt}" x2="{pl1}" y2="{pt+ph}"/>')
    out.append(f'<text class="label" x="20" y="{pt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {pt+ph/2:.1f})">nDCG@10 (%)</text>')

    out.append(f'<rect x="{pl1+10}" y="{pt+8}" width="218" height="26" rx="4" fill="#ffffff" stroke="#e2e8f0" opacity="0.93"/>')
    out.append(f'<rect x="{pl1+18}" y="{pt+15}" width="11" height="11" fill="#2563eb" rx="2"/>')
    out.append(f'<text class="legend" x="{pl1+34}" y="{pt+24}">LIMIT (goldpool)</text>')
    out.append(f'<rect x="{pl1+138}" y="{pt+15}" width="11" height="11" fill="#0d9488" rx="2"/>')
    out.append(f'<text class="legend" x="{pl1+154}" y="{pt+24}">ANDOR (384q)</text>')

    out.append(f'<rect class="panel" x="{pl2}" y="{pt}" width="{pw2}" height="{ph}"/>')
    out.append(f'<text class="label" x="{pl2+pw2/2:.1f}" y="{pt-10}" text-anchor="middle">(b) Official 50,000-Doc LIMIT: K-Scaling Law</text>')

    cands_b = [
        ("teacher_bge_small", "Teacher\n100% (K=1)"),
        ("hybrid_ga_8pct", "Hybrid\n8.3% (K=1)"),
        ("quasar_h_8pct_k16", "QuaSAR-H\n8.3% (K=16)"),
        ("quasar_h_8pct_k32", "QuaSAR-H\n8.3% (K=32)"),
    ]
    pres_b = [(k, lbl) for k, lbl in cands_b if k in models]
    ymax_b = 14.0

    def syb(v: float) -> float:
        return pt + ph - (min(max(v, 0.0), ymax_b) / ymax_b) * ph

    for tick in [0, 3, 6, 9, 12]:
        y = syb(tick)
        out.append(f'<line class="grid" x1="{pl2}" y1="{y:.1f}" x2="{pl2+pw2}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pl2-8}" y="{y+4:.1f}" text-anchor="end">{tick}%</text>')

    slot_b = pw2 / max(len(pres_b), 1)
    bw_b = min(slot_b * 0.32, 24.0)
    for i, (k, lbl) in enumerate(pres_b):
        cx = pl2 + (i + 0.5) * slot_b
        v_ndcg = get_metric(models, k, "limit_full_50k", "nDCG@10") or 0.0
        v_r100 = get_metric(models, k, "limit_full_50k", "Recall@100") or 0.0
        yn = syb(v_ndcg)
        yr = syb(v_r100)
        out.append(f'<rect x="{cx-bw_b-1.5:.1f}" y="{yn:.1f}" width="{bw_b:.1f}" height="{pt+ph-yn:.1f}" fill="#7c3aed" rx="2"/>')
        out.append(f'<rect x="{cx+1.5:.1f}" y="{yr:.1f}" width="{bw_b:.1f}" height="{pt+ph-yr:.1f}" fill="#f59e0b" rx="2"/>')
        out.append(f'<text class="annot" x="{cx-bw_b/2-1.5:.1f}" y="{yn-5:.1f}" text-anchor="middle" fill="#6d28d9">{v_ndcg:.2f}</text>')
        out.append(f'<text class="annot" x="{cx+bw_b/2+1.5:.1f}" y="{yr-5:.1f}" text-anchor="middle" fill="#b45309">{v_r100:.2f}</text>')
        for li, part in enumerate(lbl.split("\n")):
            out.append(f'<text class="tick" x="{cx:.1f}" y="{pt+ph+16+li*13}" text-anchor="middle">{xml_escape(part)}</text>')

    out.append(f'<line class="axis" x1="{pl2}" y1="{pt+ph}" x2="{pl2+pw2}" y2="{pt+ph}"/>')
    out.append(f'<line class="axis" x1="{pl2}" y1="{pt}" x2="{pl2}" y2="{pt+ph}"/>')
    out.append(f'<rect x="{pl2+10}" y="{pt+8}" width="206" height="26" rx="4" fill="#ffffff" stroke="#e2e8f0" opacity="0.93"/>')
    out.append(f'<rect x="{pl2+18}" y="{pt+15}" width="11" height="11" fill="#7c3aed" rx="2"/>')
    out.append(f'<text class="legend" x="{pl2+34}" y="{pt+24}">nDCG@10</text>')
    out.append(f'<rect x="{pl2+110}" y="{pt+15}" width="11" height="11" fill="#f59e0b" rx="2"/>')
    out.append(f'<text class="legend" x="{pl2+126}" y="{pt+24}">Recall@100</text>')

    out.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--init-kl-json", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(args.init_kl_json, "r", encoding="utf-8") as f:
        init_kl = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    models = res.get("models", {})
    plot_hybrid_pareto_and_controls(models, init_kl, os.path.join(args.out_dir, "fig5_hybrid_pareto_and_controls.svg"))
    plot_limit_andor_breakthrough(models, os.path.join(args.out_dir, "fig6_limit_andor_breakthrough.svg"))
    print("Generated Phase 2 Hybrid SVG figures in", args.out_dir)


if __name__ == "__main__":
    main()
