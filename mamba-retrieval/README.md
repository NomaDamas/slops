# QuaSAR & QuaSAR-H: Quasiseparable State-Space Adaptive Retrieval

**Breaking the Five Structural Walls of State-Space and Single-Vector Information Retrieval — Formally Verified in Lean 4 (30 Theorems, 0 `sorry`) and Empirically Validated Across BEIR, 4K–32K Long-Context, Official 50K `orionweller/LIMIT`, and `ANDOR`**

[![Lean 4 Verified](https://img.shields.io/badge/Lean%204.37.1-30%20Theorems%20%7C%200%20sorry-2563eb)](#3-lean-4-formal-verification-30-theorems-0-sorry)
[![Phase 1: Pure Mamba-2](https://img.shields.io/badge/Phase%201-Mamba--2%20130M%20%7C%20963.8x%20Index%20Compression-0d9488)](#4-phase-1-empirical-results-pure-mamba-2-quasar-13-models--13-benchmarks)
[![Phase 2: Hybrid Distillation](https://img.shields.io/badge/Phase%202%20QuaSAR--H-8.3%25%20G%26A%20Attn%20%2B%2091.7%25%20BiMamba--2-7c3aed)](#5-phase-2-improvement-1-quasar-h-retrieval-aware-hybrid-distillation-15-models)

---

## Abstract

Applying State Space Models (Mamba / Mamba-2) to Information Retrieval (IR) promises $O(L)$ linear-time encoding of ultra-long documents without Transformer attention's $O(L^2)$ bottleneck. Synthesizing 28+ recent papers across SSM theory, long-context retrieval, and embedding geometry (including *LIMIT* `arXiv:2508.21038`, *Retrieval Needs Multivectors / ANDOR* `arXiv:2608.21494`, *Retrieval-Aware Distillation* ICML 2026, *Multi-Vector Index Compression / AGC* `arXiv:2602.21202`, and *MUVERA* `arXiv:2405.19504`), we identify **five fundamental barriers** blocking SSM and dense retrieval.

We present a two-phase formally verified research program:

- **Phase 1 — QuaSAR (Pure Bidirectional Mamba-2):** Bidirectional Quasiseparable Mamba-2 + Exact SSM Feedthrough Skip ($y_t = C h_t + D x_t$) + Shared Semi-Orthogonal Projection + Selective Innovation Energy (SIE) Partitioning + Exact Bidirectional Telescoping Block-Innovation Landmarks ($\Delta \overrightarrow{H}_k, \Delta \overleftarrow{H}_k$) + Hierarchical Anchor/MaxSim/QCSR + Orthogonal Effective-Rank Regularization ($\mathcal{L}_{\text{orth}}$). Across 13 models × 13 benchmarks on RTX PRO 6000 Blackwell, QuaSAR outperforms prior causal Mamba (`mamba_last`) by **`3.96×`** overall (**`12.9×`** on BEIR-3), beats 1.17B-pair `all-MiniLM-L6-v2` on Multi-Facet $K=8$ (**`39.24%` vs `31.73%`**) and 4K needles past 256 tokens (**`3.75×`**), and compresses 32K indexes by **`963.8×`** vs. ColBERT (`8.50 KB/doc` vs `8,192 KB/doc`).
- **Phase 2 — QuaSAR-H (Improvement 1: Retrieval-Aware Bidirectional SSM-Attention Hybrid Distillation):** Solves Phase 1's raw-LM absolute BEIR gap (`13.97%`) and pure-SSM copy bottleneck by inheriting 100% of a SOTA pretrained bidirectional Transformer retriever (`BAAI/bge-small-en-v1.5`, 144 heads), selecting only the top **4.2%–16.7% Gather-and-Aggregate (G&A)** retrieval heads via leakage-free mean-ablation attribution, replacing **83.3%–95.8%** of heads with exact $O(L)$ chunked Bidirectional BiMamba-2 SSD heads, and distilling via two-stage layer-wise + end-to-end margin alignment. Across **15 strictly parameter-controlled models**:
  - **BEIR-3 surges `3.57×`** from Phase 1 (`13.97%`) → **`48.68%` at 8.3% G&A Attention** and **`49.81%` at 16.7% G&A Attention** (**90.3% of full 100%-Attention Teacher `55.15%`**, beating **`BM25` (`46.48%`)** by `+3.33 pts` and beating 1.17B-pair **`all-MiniLM-L6-v2`** on both `NFCorpus` and `SciFact`!).
  - **Strict Variable Controls Confirm Theorems 7 & 10:** At identical parameter counts (`33,631,260` params at 8.3%; `33,643,590` at 4.2%), Top-$r$ G&A selection achieves a **100% monotonic 9-way KL ordering** (`G&A-24 0.362 < G&A-12 0.457 << G&A-6 0.886 < Uniform-L11 1.014 < Random-12 1.181 < Random-6 1.320 << Bottom-12 1.705 ≈ Pure-SSM-0 1.768 << No-Stage1 2.814`), sweeps `Random-6` **7/7 benchmarks** at 4.2%, beats all 8.3% controls on BEIR-3 & `MF-K8`, and proves Stage 1 layer alignment prevents a **`-6.77 pt` BEIR-3 (`-12.28 pt` FiQA)** collapse.
  - **Breaks Official `orionweller/LIMIT` & `ANDOR` — Beating Even the 100%-Attention Multi-Vector Teacher:** With only **8.3% G&A Attention + 91.7% BiMamba-2**, `hybrid_ga_8pct_tok_maxsim` achieves **`71.92%` SciFact**, **`52.78%` LIMIT goldpool (`94.60%` R@100 — `15.4×` over single-vector Teacher and `+10.16 pts` above 100%-Attention Multi-Vector Teacher `42.62%`!)**, and **`70.06%` ANDOR (`+7.81 pts` above 100%-Attention Multi-Vector Teacher `62.25%`!)**, while compressed `quasar_h_8pct_k32` (`8.25 KB/doc`) improves full **50,000-doc `orionweller/LIMIT`** by **`10.4×` nDCG@10 / `24.0×` R@2** over single-vector Teacher!

All **30 theorems** across **6 zero-dependency Lean 4.37.1 modules** are machine-checked with **0 errors, 0 warnings, 0 `sorry`, and 0 custom axioms**.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    T["Pretrained SOTA Transformer Retriever (144 Heads)"] --> GA["Leakage-Free G&A Attribution (Theorem 7)"]
    GA --> KEPT["Retained 4%–17% G&A Attention Heads (Exact Lookup & Copy)"]
    GA --> SSM["Replaced 83%–96% BiMamba-2 SSD Heads (O(L) Chunked Scan + Feedthrough D·V)"]
    KEPT --> S1["Stage 1: Frozen-FFN Parallel Layer-Wise Alignment (Theorem 10)"]
    SSM --> S1
    S1 --> S2["Stage 2: End-to-End Embedding + Token-Cosine + KL/Margin Distillation (Theorem 8)"]
    S2 --> MV["QuaSAR-H Multi-Landmark (K=16/32) or Token MaxSim → Breaks LIMIT & ANDOR"]
```

Full mathematical derivations and surveys:
- [docs/LITERATURE_SURVEY.md](docs/LITERATURE_SURVEY.md) — Survey of 24+ foundational SSM & IR papers and the 5 structural barriers.
- [docs/THEORY_AND_METHOD.md](docs/THEORY_AND_METHOD.md) — Complete mathematical formulation of Phase 1 (QuaSAR) and Phase 2 (QuaSAR-H Hybrid Distillation).
- [docs/LEAN4_VERIFICATION.md](docs/LEAN4_VERIFICATION.md) — Complete catalog of all **30 formally verified Lean 4 theorems**.
- [docs/EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md) — Phase 1 (13 models × 13 benchmarks + 32K hardware scaling).
- [docs/HYBRID_DISTILLATION_RESULTS.md](docs/HYBRID_DISTILLATION_RESULTS.md) — Phase 2 Improvement 1 (15 strictly controlled models across BEIR, 50K `orionweller/LIMIT`, and `ANDOR`).

---

## 2. Lean 4 Formal Verification (30 Theorems, 0 `sorry`)

Verified in **zero-dependency Lean 4.37.1** over exact rational arithmetic ($\mathbb{Q}$), depending strictly on `[propext, Classical.choice, Quot.sound]` ([`lean/VERIFICATION_LOG.txt`](lean/VERIFICATION_LOG.txt)):

| Module | Theorems | Core Guarantees |
| :--- | :---: | :--- |
| [`lean/QuaSAR/SSMRecurrence.lean`](lean/QuaSAR/SSMRecurrence.lean) | **T1–T2** (8) | Exponential causal prefix oblivion; associative parallel scan; exact global telescoping reconstruction; **identically zero cross-block distractor interference** |
| [`lean/QuaSAR/BidirectionalBounds.lean`](lean/QuaSAR/BidirectionalBounds.lean) | **T3** (3) | Length-independent bidirectional half-exponent retention bound strictly beating causal SSMs |
| [`lean/QuaSAR/SignRankSeparation.lean`](lean/QuaSAR/SignRankSeparation.lean) | **T4** (4) | Single-vector opposite-facet impossibility & $1/\sqrt{K}$ ceiling vs. exact $+1$ margin $K$-landmark MaxSim |
| [`lean/QuaSAR/QueryConditionedReadout.lean`](lean/QuaSAR/QueryConditionedReadout.lean) | **T5** (4) | Chebyshev monotone sum inequality; QCSR strictly dominates mean pooling with length-invariant needle SNR |
| [`lean/QuaSAR/OrthogonalCapacity.lean`](lean/QuaSAR/OrthogonalCapacity.lean) | **T6** (4) | Participation ratio monotonicity in Gram energy; Gershgorin strict positive definiteness (full rank $K$) |
| [`lean/QuaSAR/HybridDistillation.lean`](lean/QuaSAR/HybridDistillation.lean) | **T7–T10** (11) | **T7:** Exact Lagrange optimality of Top-$r$ G&A head selection; **T8:** Cauchy–Schwarz & 1-Lipschitz `MaxSim` Teacher ranking preservation ($4\varepsilon < M_T$); **T9:** Exact $N_H/r$ quadratic cost reduction & separation from pure SSM copy decay; **T10:** Sub-multiplicative layer-wise telescoping bound justifying Stage 1 alignment |

```bash
cd lean
lake build
lake env lean Verify.lean
```

---

## 3. Phase 2 (Improvement 1): QuaSAR-H Retrieval-Aware Hybrid Distillation (15 Models)

### 3.1 Controlled Distillation & Head-Selection Results (`nDCG@10 %`)

| Model | Attn % | Exact Params | BEIR-3 Avg | SciFact | FiQA | MF-$K=8$ | LIMIT (goldpool) | LIMIT 50K (nDCG / R@100) | ANDOR | S1 Init KL ($\downarrow$) | Cos Sim | Top-1 Agree |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| *Phase 1 `quasar` (raw Mamba-2)* | *0%* | *131.7M* | *13.97* | *24.30* | *11.52* | *39.24* | *—* | *—* | *—* | *—* | *—* | *—* |
| `bm25` (Lexical) | — | — | 46.48 | 66.44 | 41.91 | 83.97 | 97.28 | 93.90 / 96.45 | 99.91 | — | — | — |
| `teacher_bge_small` (Teacher) | 100.0% | 33.4M | **55.15** | 71.18 | 59.83 | 28.17 | 3.43 | 0.32 / 1.90 | 15.19 | 0.000 | 1.0000 | 100.0% |
| `hybrid_ssm_0pct` (Pure BiMamba-2) | 0.0% | 33,655,920 | 47.63 | 64.83 | 47.30 | 23.97 | 6.96 | 1.27 / 4.75 | 20.15 | 1.768 | 0.9575 | 68.7% |
| `hybrid_rand_4pct` (Random-6) | 4.2% | 33,643,590 | 48.02 | 65.22 | 47.98 | 24.11 | 6.15 | 1.12 / 4.05 | 18.89 | 1.320 | 0.9588 | 69.3% |
| **`hybrid_ga_4pct` (Top-6 G&A)** | **4.2%** | **33,643,590** | **48.23** | **65.25** | **48.18** | **25.68** | **6.40** | **1.30 / 4.15** | **19.86** | **0.886** | **0.9593** | **70.7%** |
| `hybrid_ga_8pct_no_stage1` (No S1) | 8.3% | 33,631,260 | 41.91 | 61.60 | 36.34 | 25.56 | 9.01 | 1.48 / 5.55 | 31.74 | 2.814 | 0.9131 | 59.7% |
| `hybrid_bottom_8pct` (Bottom-12) | 8.3% | 33,631,260 | 48.50 | 65.44 | 48.64 | 24.10 | 6.77 | 1.30 / 4.50 | 19.98 | 1.705 | 0.9612 | 70.0% |
| `hybrid_uniform_8pct` (Layer-11) | 8.3% | 33,631,260 | 48.44 | 65.50 | 48.69 | 25.70 | 6.61 | 1.22 / 4.30 | 20.11 | 1.014 | 0.9604 | 70.3% |
| `hybrid_rand_8pct` (Random-12) | 8.3% | 33,631,260 | 48.64 | 66.43 | 48.80 | 24.37 | 6.21 | 1.14 / 4.05 | 18.86 | 1.181 | 0.9602 | 72.7% |
| **`hybrid_ga_8pct` (Top-12 G&A)** | **8.3%** | **33,631,260** | **48.68** | **66.15** | **48.62** | **26.84** | **6.92** | **1.28 / 4.20** | **19.79** | **0.457** | **0.9616** | **71.3%** |
| **`hybrid_ga_17pct` (Top-24 G&A)** | **16.7%** | **33,606,600** | **49.81** | **67.46** | **50.43** | **26.72** | 6.16 | 0.97 / 3.60 | 18.83 | **0.362** | **0.9657** | **77.7%** |
| **`quasar_h_8pct_k32` ($K=32$)** | **8.3%** | **33.8M** | 44.22 | 60.17 | 43.79 | 27.36 | **16.77** | **3.33 / 11.75** | **34.69** | — | — | — |
| `teacher_bge_tok_maxsim` (Multi-Vec) | 100.0% | 33.4M | — | 74.64 | — | 32.49 | 42.62 | — | 62.25 | — | — | — |
| **`hybrid_ga_8pct_tok_maxsim` (Ours)** | **8.3%** | **33.6M** | — | **71.92** | — | **31.12** | **52.78** | — | **70.06** | — | — | — |

![Hybrid Distillation Pareto Curve and Head-Selection Controls](docs/figures/fig5_hybrid_pareto_and_controls.svg)

![Breaking Official LIMIT and ANDOR with 8.3% G&A Hybrid](docs/figures/fig6_limit_andor_breakthrough.svg)

---

## 4. Phase 1 Empirical Results: Pure Mamba-2 QuaSAR (13 Models × 13 Benchmarks)

Controlled 120-step synchronous $B=32$ GradCache on `AntonV/mamba2-130m-hf` ([docs/EXPERIMENTAL_RESULTS.md](docs/EXPERIMENTAL_RESULTS.md)):

| Model | BEIR-3 Avg | 4K Long-2 Avg | 4K Needle (0–75%) | 4K Needle (25–75%) | Multi-Facet $K=8$ | **All-13 Avg** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` (Lexical) | 46.48 | 87.49 | 65.36 | 64.61 | 84.48 | 69.52 |
| `all-MiniLM-L6-v2` (1.17B pairs, 256 cap) | 52.15 | 18.92 | 23.47 | 3.86 | 31.73 | 34.59 |
| `mamba_last` (Prior Causal Mamba) | 1.08 | 1.42 | 3.32 | 3.33 | 14.35 | 5.09 |
| `mamba_mean` (Causal Single + Skip) | 7.41 | 7.17 | 7.99 | 8.14 | 26.81 | 13.70 |
| `bimamba_mean` (Bidir Single + Skip) | 6.56 | 8.65 | 7.92 | 8.45 | 25.76 | 13.30 |
| `mamba_latechunk` (Bidir Uniform $K=16$) | 12.10 | 10.91 | 12.30 | 12.02 | 39.22 | 19.19 |
| **`quasar` (Full QuaSAR, 120 steps)** | **13.97** | **10.07** | **14.21** | **14.46** | **39.24** | **20.17** |

![Positional Needle-in-a-Haystack Audit](docs/figures/fig1_positional_needle.svg)

![Theorem 4 Multi-Facet Sign-Rank Stress Test](docs/figures/fig2_multifacet_signrank.svg)

![Mamba-2 Evolution and 6-Component Ablation Suite](docs/figures/fig3_ablation_and_baselines.svg)

![32K Hardware Scaling Benchmark](docs/figures/fig4_hardware_scaling.svg)

---

## 5. Repository Structure & Reproduction

```text
mamba-retrieval/
├── README.md
├── docs/
│   ├── LITERATURE_SURVEY.md          # 24+ papers & 5 structural barriers
│   ├── THEORY_AND_METHOD.md          # Phase 1 (QuaSAR) & Phase 2 (QuaSAR-H) math
│   ├── LEAN4_VERIFICATION.md         # Catalog of all 30 Lean 4 verified theorems
│   ├── EXPERIMENTAL_RESULTS.md       # Phase 1: 13×13 pure Mamba-2 & 32K scaling
│   ├── HYBRID_DISTILLATION_RESULTS.md # Phase 2: 15-model Hybrid + LIMIT/ANDOR study
│   └── figures/                      # Vector SVG figures (fig1–fig6)
├── lean/
│   ├── QuaSAR.lean & Verify.lean     # 30-theorem axiom audit (0 sorry, 0 custom axioms)
│   └── QuaSAR/                       # 6 modules (SSMRecurrence .. HybridDistillation)
├── src/quasar/
│   ├── models.py, telescoping.py, scoring.py, datasets.py, metrics.py, bm25.py
│   └── hybrid.py                     # BiMamba2SSDHeadGroup & HybridBertRetrievalModel
├── tests/
│   ├── test_quasar_math.py           # Phase 1 unit tests
│   └── test_hybrid_math.py           # Phase 2 chunked SSD & parameter-control unit tests
├── experiments/
│   ├── run_suite.py, benchmark_scaling.py, analyze_and_plot.py, generate_figures.py
│   └── run_hybrid_distill.py, benchmark_hybrid_scaling.py, generate_hybrid_figures.py
└── results/
    ├── all_results.json, scaling_benchmark*.json, per_model/*.json
    └── hybrid_v2/{hybrid_results.json, ga_head_scores.json, hybrid_scaling.json, per_arm/*.json}
```

### Quick Reproduction

```bash
cd lean && lake build && lake env lean Verify.lean
cd .. && pip install -e .
python3 tests/test_quasar_math.py
python3 tests/test_hybrid_math.py
python3 experiments/run_hybrid_distill.py --device cuda:0 --stage1-steps 400 --stage2-steps 600 --multivec-steps 400 --seed 42
```

---

## 6. Critical Conclusion & Archive Note

While this repository formally verifies **30 Lean 4 theorems** and demonstrates clean controlled gains for G&A head selection (Theorem 7), two-stage layer alignment (Theorem 10), and Multi-Vector LIMIT/ANDOR separation (Theorems 4 & 8), our honest empirical verdict is that **for $\le 16\text{K}$ text retrieval, there is currently no compelling practical reason to choose Mamba/BiMamba-2 over FlashAttention / ModernBERT-style Local+Global Attention + Multi-Vector/Sparse retrieval**:
- Full-Attention Teacher (`55.15%` BEIR-3) still beats all distilled hybrids (`47.63%–49.81%`), and Flash/SDPA outperforms pure-PyTorch BiMamba-2 in latency and VRAM through 16K tokens.
- Breaking `LIMIT`/`ANDOR` is driven by **Multi-Vector Late Interaction**, not the SSM backbone itself.
- SSM retrieval remains promising only in narrower regimes: **64K–512K+ ultra-long documents with compiled Triton/CUDA SSM kernels**, or **append-only streaming agent memory** requiring $O(\Delta L)$ constant-state incremental updates.

This repository is archived as a complete, reproducible record of the literature survey, Lean 4 formal proofs, PyTorch implementations, and controlled GPU experiments.
