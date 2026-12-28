# Phase-6 Independent Critical Audit Report: Real BEIR `TREC-COVID` Benchmark (Experiment 6)

**Auditor:** `verifier-exp6` (Independent Critical Verifier)  
**Scope Audited (Read-Only):**
- Code & Test Hygiene: All **20 Python files** repo-wide — specifically [prepare_beir_treccovid.py](../scripts/prepare_beir_treccovid.py), [run_exp6_beir_treccovid.py](../experiments/run_exp6_beir_treccovid.py), updated [generate_figures.py](../experiments/generate_figures.py) (`1,421` lines including `fig6`), core library [chiral_walk.py](../src/qbridge/chiral_walk.py) & [qvm_runner.py](../src/qbridge/qvm_runner.py), plus full unit test suite `tests/`.
- Raw Data & Result Artifacts: Raw BEIR `trec-covid` archive (`/Volumes/SSD2/.cache/beir/trec-covid/`), [beir_trec_covid_50.jsonl](../data/beir_trec_covid_50.jsonl), [corpus_stats.json](../data/beir_trec_covid_cache/corpus_stats.json), [embeddings.npz](../data/beir_trec_covid_cache/embeddings.npz), [exp6_beir_treccovid.json](../results/exp6_beir_treccovid.json), [exp6_beir_treccovid.csv](../results/exp6_beir_treccovid.csv), and visual QA of [fig6_exp6_beir_treccovid.png](../results/figures/fig6_exp6_beir_treccovid.png).
- Board Claims Verified: `#86` (from `exp6-treccovid`).

**Overall Verdict: PASS — Zero Code Comments/Docstrings (20/20 `.py` files), Zero Data Leakage, Zero Classical Shot Polishing, 191/191 Exact CSV-to-JSON Cell Matches, and All Core Experiment 6 Results Independently Verified; 7 Mandatory Reporting & Anti-Hype Guardrails (Including 1 Visual Overlap Fix in Figure 6 Panel B) Documented Below.**

---

## Executive Audit Summary

| Audit Dimension | Verdict | Independent Verification Result |
| :--- | :---: | :--- |
| **1. Zero Comments & Docstrings (Repo-Wide)** | **PASS** | **0 comments**, **0 docstrings**, **0 standalone string `ast.Expr`** across all **20 `.py` files** (including `scripts/prepare_beir_treccovid.py`, `experiments/run_exp6_beir_treccovid.py`, and updated `experiments/generate_figures.py` at 1,421 lines). Full unit suite `.venv/bin/pytest -q tests/` passes **52/52** (`34s`). Free disk space verified safe (`/` = `58.4 GiB`, `/Volumes/SSD2` = `743.1 GiB`). |
| **2. Zero Data Leakage & Zero Shot Polishing** | **PASS** | `qrels`/`rel` NEVER touch Stage-1 BM25/BGE/Hybrid retrieval, Stage-2 graph/CTQW construction (`is_gold=False`, `inst.gold_indices == ()`), or Stage-3 MHMF Hamiltonian building. Calibration strictly uses `queries[:10]` (`q=1..10`); held-out evaluation strictly uses `queries[10:]` (`n=40`, `q=11..50`); Exp 6B/6C strictly use `q=11..20` (`0` overlap). All 40 live Willow QVM runs obey `max |surv - valid/1024| = 0.0` and `max |rho_raw - surv * rho_post| = 5.55e-17` (zero classical repair). |
| **3. Corpus, Qrels & CSV-vs-JSON Integrity** | **PASS** | Verified directly against raw BEIR `trec-covid`: **50** queries, **171,332** docs, **66,336** qrels (`-1`: 2, `0`: 41,661, `1`: 10,456, `2`: 14,217), full-corpus gold `rel>=1` mean **493.46** (min 111, med 478, max 1,266) and `rel==2` mean **284.34** (min 45, med 260.5, max 689). `corpus_stats` identical to disk; **50/50** top-20 pools contain `cos >= 0.85` near-duplicates (mean `46.30` pairs/query, mean pairwise cos `0.8069`). **0 mismatches** across all **191 CSV rows**. |
| **4. Exp 6A (`M=20 k=5`, `M=16 k=4`, `M=20 k=10`)** | **PASS** | Verified verbatim on `held_out_40` and `all_50`. Confirmed honest pointwise vs multi-doc split: Dense leads pointwise `nDCG@k` and retuned `CosMMR(0.40)` is competitive on single-hop diversity, while `Q-BRIDGE` (`M=20, k=5`) lifts `Dedup-nDCG@5` (`+13.55%`, `W_p=0.0014`, `B_p=0.0004`), `nrRel@5` (`+28.13%`, `W_p=0.00065`), and `ILD` (`W_p=2.07e-8`) vs Dense, and `nrRel` (`W_p=0.0027`) / `ILD` (`W_p=2.64e-5`) vs `CosMMR(0.70)`. *(Flagged 2 tiny 4th-decimal rounding drifts on `M=16, k=4 all_50` and Wilcoxon-vs-bootstrap nuances in Guardrails 1 & 3.)* |
| **5. Exp 6B (`M=20..100` CP-SAT Wall & 105Q Willow)** | **PASS** | Verified exact pool gold counts (`13.4 -> 50.5` `rel>=1`), **100% CP-SAT 15s timeout** at `M=60, 80, 100` (`0/10` proven optimal), `Swap-SA` (`94–110 ms`) beating timed-out CP-SAT on **10% / 60% / 90%** (`1/10, 6/10, 9/10`), and **50/50** live `willow_pink` `validate_circuit` passes for `Q-BRIDGE p=2/3` and `Full-Dicke p=2` (`940.4 CZ`, `0` SWAPs vs `23,503.6 CZ` [`25.0x`] Full-Dicke & `29,700 CZ` [`31.6x`] Harrigan lower bound at `M=100`; `p=3` `33.7x`). *(Flagged Harrigan `M>=40` analytical lower-bound disclosure in Guardrail 5.)* |
| **6. Exp 6C (Live `willow_pink` QVM, `q=11..20`)** | **PASS** | Verified **10/10** paired wins (`Wilcoxon p = 0.00195`) over `Penalty-QUBO` on `survival_rate`, `rho_raw`, and `rho_post` at BOTH `M=12, k=3` (`40.3% vs 18.0%`, `2.24x`; `rho_raw 3.31x`) and `M=16, k=4` (`32.6% vs 8.2%`, `3.96x`; `rho_raw 5.32x`, `best_r 0.978 vs 0.915` `p=0.00195`). Verified Q15 and Q18 qualitative walkthroughs verbatim against raw JSON. *(Flagged `5.32x` vs `5.33x` rounding, Q15 pool-local concept-coverage mechanics, and Figure 6 Panel B overlap fix in Guardrails 1, 6, 7.)* |

---

## 1. Zero Code Comments, Docstrings & Unit Tests — **PASS**

Ran an independent `tokenize` (`tokenize.COMMENT`) + `ast` (`ast.get_docstring` and any standalone `ast.Expr(ast.Constant(str))`) scan across all **20 Python files** in `/Volumes/SSD2/quantum-computing-retrieval` (re-run after `reporter-exp6` updated `experiments/generate_figures.py` to 1,421 lines):
- `experiments/` (7 files): `generate_figures.py`, `run_exp1_traps.py`, `run_exp2_google_qvm.py`, `run_exp3_real_ir.py`, `run_exp4_scaling.py`, `run_exp5_gcp_cuquantum.py`, `run_exp6_beir_treccovid.py` — **0 violations**.
- `scripts/` (3 files): `env_smoke_check.py`, `prepare_beir_treccovid.py`, `prepare_datasets.py` — **0 violations**.
- `src/qbridge/` (7 files): `__init__.py`, `baselines.py`, `chiral_walk.py`, `circuits.py`, `hamiltonian.py`, `qvm_runner.py`, `subspace_sim.py` — **0 violations**.
- `tests/` (3 files): `test_core.py`, `test_exp5_dryrun.py`, `test_quantum.py` — **0 violations**.
- Full test suite: `.venv/bin/pytest -q tests/` — **52/52 passed** (`34s`).

---

## 2. Zero Data Leakage & Zero Classical Shot Polishing Audit — **PASS**

### 2.1 End-to-End Leakage Trace
1. **Stage-1 Preparation ([prepare_beir_treccovid.py](../scripts/prepare_beir_treccovid.py)):**
   - `run_vectorized_bm25_stage1` (L128–L185) uses only document `title` + `text` and query `text` (`CountVectorizer` + Okapi BM25 `k1=1.5, b=0.75`).
   - `embed_queries_and_candidates` (L188–L222) encodes queries and the 9,023 pooled unique Stage-1 docs with `BAAI/bge-small-en-v1.5` on CPU.
   - Top-100 candidate retention (L314–L345) ranks strictly by unsupervised `0.5 * norm(bm25) + 0.5 * norm(dense)`; `rel` and `is_judged` are attached strictly post-hoc for downstream evaluation.
2. **Strict Calibration / Held-Out Split ([run_exp6_beir_treccovid.py](../experiments/run_exp6_beir_treccovid.py)):**
   - `calibrate_on_prefix` receives `all_recs[:10]` (`query_id = ['1'..'10']`) and selects `w_dense=0.9, alpha_syn=0.5, alpha_red=0.8, alpha_int=0.15, alpha_3=0.4, hub_penalty_kappa=0.35` (`cal_obj = 0.5118`) plus `calibrated_cosine_mmr_alpha = 0.40` (`cal_obj = 0.5031`) on the identical `0.5 * nDCG@k + 0.5 * Deduped-nDCG@k` calibration objective (`M=20, k in {5, 10}`).
   - `held_out_40` strictly slices `all_recs[10:]` (`q=11..50`, **0 overlap** with calibration); Exp 6B and Exp 6C strictly slice `all_recs[10:20]` (`q=11..20`, **0 overlap** with calibration).
3. **Stage-2 & Stage-3 Graph / Hamiltonian Isolation:**
   - Every query passes through `make_leak_free_passages` (L589–L606), setting `is_gold=False` on all passages and asserting `all(not p.is_gold for p in passages)`.
   - Every MHMF instance constructed by `build_mhmf_from_passages` ([chiral_walk.py](../src/qbridge/chiral_walk.py#L780-L837)) immediately asserts `inst.gold_indices == ()` across calibration, Exp 6A, Exp 6B, and Exp 6C.
   - **Post-hoc evaluation metric note (not leakage):** `build_query_concept_universe` (L359–L388) derives the 25-term biomedical concept vocabulary from `rel >= 1` docs inside the current candidate pool of size `M`. It is used **strictly** inside `evaluate_beir_selection` for the post-hoc `biomedical_concept_coverage` metric and NEVER enters Stage 1/2/3 retrieval, graph/Hamiltonian construction, or even the calibration objective. (See Guardrail 6 for how this behaves on sparse-gold pools like Q15.)

### 2.2 Zero Classical Post-Polishing Verification (Exp 6C)
- Inspected `execute_willow_noisy_beir` ([run_exp6_beir_treccovid.py](../experiments/run_exp6_beir_treccovid.py#L2075-L2185)) and `evaluate_sampled_bitstrings` ([qvm_runner.py](../src/qbridge/qvm_runner.py#L569-L633)):
  - Every circuit passes `compile_for_google_processor(..., "willow_pink")`, `assert_willow_cz_native(compiled)`, and `processor.get_device().validate_circuit(compiled)` before `processor.get_sampler().run(compiled, repetitions=1024)`.
  - Zero bit-flip repair, zero 1-swap refinement, zero classical post-polishing are applied to sampled bitstrings.
  - Across all **40** live noisy QVM runs (`10` queries × `2` regimes × `2` methods):
    - `max |survival_rate - valid_shots / 1024| = 0.000e+00`
    - `max |rho_raw - survival_rate * rho_post| = 5.551e-17` (IEEE-754 double machine epsilon).

---

## 3. Verbatim Data Integrity Audit (`#86` vs Raw BEIR, JSON & CSV) — **PASS**

### 3.1 Corpus, Qrels, Near-Duplicates & CSV Integrity
- Direct verification against `/Volumes/SSD2/.cache/beir/trec-covid/{queries.jsonl,corpus.jsonl,qrels/test.tsv}`:
  - Queries: **50** (`id = 1..50`); Corpus: **171,332** CORD-19 documents; Raw qrels: **66,336** rows (`-1`: `2` [clamped to `0` per `max(0, sc)`], `0`: `41,661`, `1`: `10,456`, `2`: `14,217`).
  - Full-corpus gold/query: `rel >= 1` total `24,673` (min `111`, median `478.0`, mean **`493.46`**, max `1,266`); `rel == 2` total `14,217` (min `45`, median `260.5`, mean **`284.34`**, max `689`).
  - Stage-1 BM25 top-200 (`7.866s`; `9,023` unique docs embedded via CPU `BAAI/bge-small-en-v1.5` in `202.779s`): `rel >= 1` mean `82.12` (`rel=2`: `58.00`). Saved top-100 hybrid: `rel >= 1` mean `56.94` (`rel=2`: `41.90`). Top-20 hybrid: `rel >= 1` mean `13.98` (`rel=2`: `10.90`).
  - Near-duplicate density in top-20 hybrid pools (recomputed from `embeddings.npz`): **50/50** queries contain pairs with `cos >= 0.85` (mean **`46.30`** pairs/query, min `3`, max `162`; mean pairwise cosine **`0.8069`**).
- `corpus_stats` in `exp6_beir_treccovid.json` is bit-for-bit identical to `corpus_stats.json`; total runtime `2,740.59s`.
- **CSV-vs-JSON cell-by-cell check:** All **191 rows** (`36` Exp 6A Stage-2 + `90` Exp 6A Stage-3 + `30` Exp 6B solvers + `25` Exp 6B Willow compilation + `10` Exp 6C Willow QVM) match `exp6_beir_treccovid.json` with **0 mismatches**.

### 3.2 Experiment 6A — Standard BEIR `TREC-COVID` Retrieval & Multi-Doc Evidence Quality

#### `M = 20, k = 5` ($D = 15{,}504$, `held_out_40` | `all_50`)

| Method | `nDCG@5` (`h40` \| `a50`) | `Dedup-nDCG@5` (`h40` \| `a50`) | `P@5` (`h40`) | `Rel=2` (`h40`) | `nrRel@5` (`h40` \| `a50`) | `ILD` (`h40` \| `a50`) | `Cov` (`h40`) | MHMF $\rho$ (`h40`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25 Top-5` | `0.6943` \| `0.6721` | `0.4441` \| `0.4242` | `0.760` | `0.635` | `0.435` \| `0.412` | `0.1788` \| `0.1810` | `0.664` | `0.4371` |
| `Dense Top-5` | **`0.8055`** \| **`0.7798`** | `0.3968` \| `0.3973` | `0.845` | `0.725` | `0.320` \| `0.328` | `0.1322` \| `0.1371` | `0.704` | `0.9666` |
| `Hybrid Top-5` | **`0.8064`** \| `0.7763` | `0.4060` \| `0.3916` | `0.850` | `0.725` | `0.325` \| `0.316` | `0.1311` \| `0.1355` | `0.704` | `0.9661` |
| `CosMMR (0.70)` | `0.8045` \| `0.7761` | `0.4170` \| `0.4031` | `0.850` | `0.720` | `0.340` \| `0.332` | `0.1385` \| `0.1425` | `0.726` | `0.9597` |
| `CosMMR (0.40 cal)` | `0.8045` \| `0.7717` | `0.4668` \| **`0.4511`** | **`0.860`** | `0.725` | `0.410` \| **`0.400`** | `0.1544` \| `0.1576` | **`0.778`** | `0.9226` |
| `Chiral-CTQW Top-5` (Stage-2) | `0.7619` \| `0.7337` | `0.3457` \| `0.3334` | `0.825` | `0.690` | `0.290` \| `0.284` | `0.1268` \| `0.1298` | `0.736` | `0.9274` |
| `Exact CP-SAT` (`=Swap-SA=Tabu`) | `0.7925` \| `0.7722` | `0.4331` \| `0.4261` | `0.835` | `0.700` | `0.380` \| `0.372` | `0.1478` \| `0.1505` | `0.696` | `1.0000` |
| **`Q-BRIDGE p=2 (best1024)`** | `0.7798` \| `0.7591` | `0.4505` \| `0.4372` | `0.810` | `0.685` | `0.410` \| `0.392` | `0.1573` \| `0.1577` | `0.709` | `0.9761` (`opt=32.5%`) |
| **`Q-BRIDGE p=2 (mode)`** | `0.7937` \| `0.7654` | **`0.4762`** \| `0.4418` | `0.845` | `0.685` | **`0.430`** \| `0.392` | **`0.1598`** \| **`0.1584`** | `0.772` | `0.8541` (`opt=0.0%`) |

- **Verified Paired Significance (`M=20, k=5`, `held_out_40` | `all_50`, `Q-BRIDGE best1024` vs Baselines):**
  - vs `Dense Top-5`: `nDCG` `-0.0257` (`W_p=0.0931`, `B_p=0.0910`) | `-0.0207` (`W_p=0.1367`, `B_p=0.1238`); **`Dedup-nDCG`** `+0.0538` (**`+13.55%`**, `W_p=0.00141`, `B_p=0.0004`) | `+0.0400` (`W_p=0.00478`, `B_p=0.0076`); **`nrRel`** `+0.0900` (**`+28.13%`**, `W_p=0.000647`, `B_p=0.0`) | `+0.0640` (`W_p=0.00609`, `B_p=0.0030`); **`ILD`** `+0.0251` (`W_p=2.07e-8`) | `+0.0207` (`W_p=2.47e-7`).
  - vs `CosMMR(0.70)`: `nDCG` `-0.0247` (`W_p=0.0657`, `B_p=0.0892`); `Dedup-nDCG` `+0.0335` (`+8.03%`, **`B_p=0.0364`, `W_p=0.0929` n.s.**); **`nrRel`** `+0.0700` (`+20.59%`, `W_p=0.00270`, `B_p=0.0010`); **`ILD`** `+0.0187` (`W_p=2.64e-5`).
  - vs `CosMMR(0.40 cal)`: `nDCG` `-0.0248` (`W_p=0.1611`, `B_p=0.1486`); `Dedup-nDCG` `-0.0163` (`W_p=0.2224`, `B_p=0.4134`); `nrRel` `0.0000` (`W_p=0.9295`); `ILD` `+0.0029` (`W_p=0.5808`); `Cov` `-0.0690` (`W_p=0.00312`, `B_p=0.0764`).
  - vs `Exact CP-SAT`: `nDCG` `-0.0127` (`W_p=0.3953`); `Dedup-nDCG` `+0.0174` (`W_p=0.0703`, `B_p=0.0964`); **`ILD`** `+0.0095` (`W_p=0.01208`, `B_p=0.0012`) — confirming `Stratified-W` bucket-structured near-optimal sampling adds extra inter-bucket diversity beyond the exact MHMF optimum (`Exact CP-SAT` itself still beats `Dense` on `Dedup` `W_p=0.0408`, `nrRel` `W_p=0.0089`, `ILD` `W_p=7.17e-6`, `held_out_40`).
- **Verified `M=16, k=4` (`D=1,820`, `held_out_40` | `all_50`):**
  - `Q-BRIDGE best1024` (`rho=0.9963 | 0.9945`, `opt=80% | 78%`): `nDCG=0.7844 | 0.7563` (exact `0.756344`, vs `#86`'s `0.7564`) vs `Dense 0.8163 | 0.7923` (`W_p=0.1009 | 0.0388`, `B_p=0.0490 | 0.0164`); `Dedup=0.4712 | 0.4429` (exact `0.442875`, vs `#86`'s `0.4428`) vs `Dense 0.4466 | 0.4472` (`W_p=0.2358 | 0.7947`); `ILD=0.1434 | 0.1454` vs `Dense 0.1269 | 0.1326` (`W_p=0.00128 | 0.00709`); `CosMMR(0.40 cal)` reaches `Dedup=0.5032 | 0.4790`, `nDCG=0.8002 | 0.7725`.
- **Verified `M=20, k=10` (`D=184,756`, `held_out_40` | `all_50`):**
  - `Exact CP-SAT` (`=Swap-SA=Tabu`, `rho=1.0`): `nDCG=0.7461 | 0.7281` vs `Dense 0.7623 | 0.7429` (`W_p=0.1453 | 0.0956`); `Dedup=0.3286 | 0.3234` vs `Dense 0.3085 | 0.3073` (**`B_p=0.0190 | 0.0320`, `W_p=0.0524 | 0.0714`**); `nrRel=0.2675 | 0.2680` vs `Dense 0.2400 | 0.2440` (`W_p=0.0195 | 0.0135`); `ILD=0.1691 | 0.1701` vs `Dense 0.1547 | 0.1563` (`W_p=2.04e-10 | 1.08e-12`); `CosMMR(0.40 cal)` gets `nDCG=0.7420 | 0.7247`, `Dedup=0.3427 | 0.3398`, `ILD=0.1656 | 0.1672`.

### 3.3 Experiment 6B — Real-Corpus Large-$M$ Combinatorial Wall & 105Q Willow Compilation (`q = 11..20`)

| Scale $(M, k)$ | Pool Gold `rel>=1` (`rel=2`) | CP-SAT 15s Timeout & Wall | Swap-SA Wall, Ratio vs CP-SAT & Win% | Q-BRIDGE 2D `p=2` CZ (0 sw) & Paired 2Q / fSim Fid | Q-BRIDGE 2D `p=3` CZ & Paired 2Q / fSim Fid | Full-Dicke `p=2` CZ (Live) & 2Q / fSim Fid | Harrigan PenQUBO `p=2` CZ & Mode |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(20, 5)` | `13.4` (`9.1`) | `0%` (`32.5 ms`) | `125.8 ms`, `1.0000`, `0/10` | `181.6`, `0.5346` / `0.8977` | `257.4`, `0.4116` / `0.8596` | `1,913.1` (`10.5x`), `1.38e-3` / `0.171` | `1,140` (`6.28x`, Live) |
| `(40, 5)` | `24.4` (`16.6`) | `0%` (`462.4 ms`) | `145.1 ms`, `1.0000`, `0/10` | `380.0`, `0.2698` / `0.7892` | `535.0`, `0.1581` / `0.7185` | `4,952.3` (`13.0x`), `3.94e-8` / `0.015` | `4,680` (`12.3x`, 3-CZ LB) |
| **`(60, 8)`** | `34.0` (`23.1`) | **`100%`** (`15,083 ms`) | `94.0 ms`, `1.0007`, **`1/10 (10%)`** | `568.6`, `0.1408` / `0.6947` | `800.9`, `0.0632` / `0.6005` | `10,679.8` (`18.8x`), `1.47e-16` / `7.9e-5` | `10,620` (`18.7x`, 3-CZ LB) |
| **`(80, 8)`** | `43.2` (`28.3`) | **`100%`** (`15,038 ms`) | `101.3 ms`, `1.0033`, **`6/10 (60%)`** | `760.8`, `0.0726` / `0.6107` | `1,069.4`, `0.0250` / `0.5019` | `15,532.6` (`20.4x`), `9.90e-24` / `1.6e-6` | `18,960` (`24.9x`, 3-CZ LB) |
| **`(100, 10)`** | `50.5` (`32.5`) | **`100%`** (`15,061 ms`) | `109.7 ms`, **`1.0179`**, **`9/10 (90%)`** | **`940.4`**, `0.0391` / `0.5399` | `1,321.5`, `0.0105` / `0.4225` | `23,503.6` (**`25.0x`**), `2.75e-35` / `1.3e-9` | `29,700` (**`31.6x`**, 3-CZ LB; `p=3` `44,550` **`33.7x`**) |

- Verified `max |projected_fsim_2q_fidelity - (1 - 0.0014)^projected_fsim_gates| = 0.000e+00` across all **250** compilation rows.
- Verified **150/150** live `willow_pink` `validate_circuit` passes across all 50 real TREC-COVID Hamiltonians for `Q-BRIDGE p=2`, `Q-BRIDGE p=3`, and `Full-Dicke p=2`, plus `20/20` live Harrigan circuits at `M=20`. At `M >= 40`, Harrigan Penalty-QUBO uses its conservative exact analytical lower bound `3 * p * M*(M-1)/2` CZ gates (`compilation_mode = "harrigan_swap_network_exact_lower_bound_3cz_per_pair"`).
- Also verified `Tabu` (`ratio = 1.0045`, beats CP-SAT `7/10`) and `greedy_marginal_mhmf` (`9.4 ms`, `ratio = 1.0176`, beats CP-SAT `9/10`) at `M=100, k=10`.

### 3.4 Experiment 6C — Live Google Willow (`willow_pink`) Noisy QVM (`q = 11..20`, 1,024 Raw Un-Polished Shots)

| Regime & Method | CZ (`Cut`) | SWAPs | 2Q / fSim Fid | `|x|=k` Survival (`95% Wilson CI`, 10,240 sh) | $\rho_{\text{raw}}$ | $\rho_{\text{post}}$ | `Best Ratio` | Willow Best `nDCG` / `Dedup` / `nrRel` / `ILD` / `Cov` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M=12, k=3` Q-BRIDGE p=2** | **`212.1`** (`2.23x`) | `31.2` | `0.482` / `0.872` | **`40.27%`** (`[39.3%, 41.2%]`) | **`0.2333`** (`3.31x`) | **`0.5789`** | `0.9980` | `0.7969` / `0.5377` / `0.500` / `0.1396` / `0.664` |
| `M=12, k=3` Penalty-QUBO p=2 | `473.0` | `93.2` | `0.197` / `0.730` | `17.97%` (`[17.2%, 18.7%]`) | `0.0704` | `0.3861` | `0.9761` | `0.7913` / `0.5229` / `0.467` / `0.1332` / `0.620` |
| `M=12, k=3` Dense Top-3 | — | — | — | — | — | — | — | `0.7969` / `0.5112` / `0.467` / `0.1392` / `0.576` |
| **`M=16, k=4` Q-BRIDGE p=2** | **`279.6`** (`3.13x`) | `41.7` | `0.385` / `0.839` | **`32.60%`** (`[31.7%, 33.5%]`) | **`0.1859`** (`5.32x`) | **`0.5730`** | **`0.9784`** | `0.7467` / `0.4671` / `0.450` / `0.1616` / `0.736` |
| `M=16, k=4` Penalty-QUBO p=2 | `876.4` | `174.8` | `0.049` / `0.559` | `8.23%` (`[7.7%, 8.8%]`) | `0.0349` | `0.4269` | `0.9151` | `0.7496` / `0.4739` / `0.400` / `0.1718` / `0.640` |
| `M=16, k=4` Dense Top-4 | — | — | — | — | — | — | — | `0.7554` / `0.4505` / `0.400` / `0.1461` / `0.632` |

- **Exact Wilcoxon Tests (`n=10` paired, Q-BRIDGE vs Penalty-QUBO):**
  - `M=12, k=3`: **10/10 wins** (`W=0.0`, **`p = 0.001953`**) on `survival_rate`, `rho_raw`, and `rho_post`; `best_shot_ratio` is `5/10` wins / `4` ties / `1` loss (`W_p = 0.1563` n.s.).
  - `M=16, k=4`: **10/10 wins** (`W=0.0`, **`p = 0.001953`**) on **all four** quantum metrics (`survival_rate`, `rho_raw`, `rho_post`, AND `best_shot_ratio`).
- **Qualitative Walkthroughs Verified Verbatim (`M=16, k=4` Live Willow):**
  - **Q15** (*"how long can the coronavirus live outside the body"*, `pool_rel_ge1=4`, `rel=2: 2`): `Dense` selects `[0: Viral survival (rel=2), 1: Viral survival (rel=0), 4: 104 outside-Wuhan patients (rel=0), 9: duplicate 104 outside-Wuhan patients (rel=0)]` (`cos(4,9)=0.9902`, `nDCG=0.3904, Dedup=0.3904, nrRel=0.25, Cov=0.04`). Live Willow `Q-BRIDGE` (`216 CZ, 20 sw, 37.0% surv, best_r=1.000`) drops duplicate decoy `idx=9` (keeping `idx=4`) and retrieves `idx=2` (`rel=2`, *"Shell disorder analysis predicts greater resilience of the SARS-CoV-2 (COVID-19) outside the body and in body fluids"*), lifting `nDCG=0.5585, Dedup=0.5585, nrRel=0.50, Cov=1.00` (and `mode` retrieves `idx=3 rel=1`, `nDCG=0.4880, nrRel=0.50, Cov=1.00`), whereas `Penalty-QUBO` (`919 CZ, 187 sw, 10.7% surv`) stays stuck at `nDCG=0.3904, nrRel=0.25, Cov=0.04`.
  - **Q18** (*"what are the best masks for preventing infection by Covid-19?"*, `pool_rel_ge1=15`, `rel=2: 10`): `Dense` and `CosMMR(0.70)` select `[1 (rel=1), 2 (rel=2), 3 (rel=2), 11 (rel=2)]` where `idx=11` (*"The use of facemasks by the general population..."*) is a near-duplicate (`cos=0.865/0.863` with `idx=1,2`), giving `nDCG=0.8048, Dedup=0.4415, nrRel=0.50, ILD=0.1470`. Live Willow `Q-BRIDGE` (`285 CZ, 42 sw, 32.5% surv, best_r=0.9617`) swaps `idx=11` for `idx=5` (`rel=2`, *"COVID-19: emerging protective measures"*, `cos <= 0.801` with `idx=1,2,3`), preserving `nDCG=0.8048` while lifting `Dedup=0.6096`, `nrRel=0.75`, and `ILD=0.1737` (`mode` equals Dense at `Dedup=0.4415`), while `Penalty-QUBO` (`834 CZ, 156 sw, 5.0% surv, rho_raw=0.0053`) drops to `nDCG=0.7072, Dedup=0.4415, ILD=0.1334` (with `Cov=0.96` from long-abstract reviews `idx=10,15`).

---

## 4. Mandatory Reporting & Anti-Hype Guardrails (For `reporter-exp6` & Final Publication)

1. **Exact 4-Decimal Precision Fixes (`#86` vs Raw JSON):**
   - `Exp 6A M=16, k=4 all_50`: use **`nDCG@4 = 0.7563`** (`0.756344`, not `0.7564`), **`Dedup-nDCG@4 = 0.4429`** (`0.442875`, not `0.4428`), and distinguish `rho = 0.9963` (`held_out_40`) vs `0.9945` (`all_50`).
   - `Exp 6C M=16, k=4`: exact unrounded `rho_raw` lift is **`5.32x`** (`0.185892 / 0.034916 = 5.3240x`, not `5.33x` from pre-rounded ratios).
2. **Honest Single-Hop Pointwise Split & Retuned `CosMMR(0.40)` Parity (Exp 6A):**
   - State upfront that TREC-COVID is single-hop dense-dominated: `Dense`/`Hybrid` lead pointwise `nDCG@k` across all 3 regimes, Stage-2 graph walks alone trail `Dense`/`Hybrid` (unlike multi-hop HotpotQA/MuSiQue in Exp 3), and aggressively retuned `CosMMR(0.40)` (calibrated on the same `queries[:10]` split) is competitive with or slightly ahead of `Q-BRIDGE best1024` / `Exact CP-SAT` on single-hop `Dedup-nDCG` and `Cov` (`0.4668` vs `0.4505` / `0.4331`, though `Q-BRIDGE mode` reaches `0.4762`). Never omit `CosMMR(0.40)` when highlighting `Q-BRIDGE`'s gains over `Dense` and default `CosMMR(0.70)`.
3. **Report Both Wilcoxon AND Bootstrap p-Values (Zero Selective p-Value Picking):**
   - At `M=20, k=5 held_out_40` vs `CosMMR(0.70)`: `nrRel` (`W_p=0.0027, B_p=0.0010`) and `ILD` (`W_p=2.64e-5`) pass BOTH, whereas `Dedup-nDCG@5` (`+8.0%`) is **`B_p = 0.0364` (bootstrap)** but **`W_p = 0.0929` (Wilcoxon, n.s.)**.
   - At `M=20, k=10` `Exact CP-SAT` vs `Dense`: `nrRel` (`W_p=0.0195 | 0.0135`) and `ILD` (`W_p=2.04e-10 | 1.08e-12`) pass BOTH, whereas `Dedup-nDCG@10` is **`B_p = 0.019 | 0.032` (bootstrap)** but **`W_p = 0.0524 | 0.0714` (Wilcoxon, borderline n.s.)**.
   - At `M=16, k=4 all_50`, `Q-BRIDGE best1024`'s pointwise `nDCG@4` gap vs `Dense` (`-0.0359`) IS statistically significant (`W_p = 0.0388`, `B_p = 0.0164`), with `Dedup-nDCG@4` flat (`0.4429 vs 0.4472`, n.s.) and `ILD` significantly higher (`W_p = 0.0071`).
4. **Explain the `Stratified-W` Diversity Effect (`Q-BRIDGE` > `Exact CP-SAT` on `ILD`/`Dedup` at `M=20, k=5`):**
   - At `M=20, k=5 held_out_40`, `Q-BRIDGE best1024` (`rho=0.9761`, `opt=32.5%`) and `mode` (`rho=0.8541`, `opt=0%`) achieve higher `Dedup-nDCG` (`0.4505` / `0.4762`) and `ILD` (`0.1573` / `0.1598`) than `Exact CP-SAT` (`rho=1.000`, `Dedup=0.4331`, `ILD=0.1478`, `ILD` diff `W_p=0.0121`). Disclose honestly that this arises from the `Stratified-W` bucket-structured initial state acting as an extra structural diversity prior on near-optimal states rather than outperforming the exact optimizer on the MHMF objective itself.
5. **Exp 6B Harrigan Analytical Lower Bound (`M >= 40`) & Unretuned Large-$M$ IR Scope:**
   - Specify clearly that **50/50** real TREC-COVID Hamiltonians passed live `willow_pink` `validate_circuit` for `Q-BRIDGE p=2/3` and `Full-Dicke p=2` (`150/150` live validated circuits + `20/20` Harrigan at `M=20`), whereas `Harrigan Penalty-QUBO` at `M=40, 60, 80, 100` uses the conservative exact analytical 3-CZ/pair lower bound (making `31.6x–33.7x` a conservative lower bound on CZ savings). Always pair `estimated_2q_fidelity` with `projected_fsim_2q_fidelity`.
   - Disclose that Exp 6B is a **real-corpus combinatorial scaling & compilation proof**: applying `M=20`-calibrated MHMF weights unretuned to `M=60, 80, 100` pools over-diversifies (`ILD 0.200–0.219`) at the expense of pointwise `nDCG` (`0.653–0.697` vs Dense `0.729–0.741`) and slightly trails Dense on `Dedup-nDCG` (`0.356–0.400` vs `0.361–0.415`), and note that greedy `greedy_marginal_mhmf` (`9.4 ms`) also beats timed-out CP-SAT on `9/10` queries at `M=100`.
6. **Exp 6C Statistical Boundaries, Noisy Penalty-QUBO Quirk & Q15 Precision:**
   - Ground Exp 6C's `p = 0.00195` (**10/10 wins**) strictly in the quantum QVM metrics (`survival_rate`, `rho_raw`, `rho_post` at `M=12 & M=16`; `best_shot_ratio` at `M=16`, noting `M=12 best_shot_ratio` is `W_p=0.156` n.s.). On `n=10`, Exp 6C IR differences vs `Dense` are NOT statistically significant (`M=16` `Dedup W_p=0.656`, `ILD W_p=0.232`, `Cov W_p=0.469`) — cite `Exp 6A (n=40)` for IR statistical significance.
   - Disclose honestly that `Penalty-QUBO` `best_shot_ir` at `M=16` (`nDCG=0.7496, Dedup=0.4739`) slightly edges `Q-BRIDGE` (`0.7467, 0.4671`) purely via noise-induced randomization (`0/10,240` exact optimal hits, `8.2%` survival), while `Q-BRIDGE` dominates `mode_ir nDCG` (`0.7812 vs 0.7185`), `exp_post P@4` (`0.7189 vs 0.6764`), `nrRel` (`0.450 vs 0.400`), `Cov` (`0.736 vs 0.640`), and **10/10** quantum metrics.
   - On **Q15**, clarify that Q-BRIDGE dropped **one** of Dense's two duplicate `outside-Wuhan` `rel=0` decoys (keeping `idx=4`, dropping `idx=9`) to retrieve `rel=2` *"Shell disorder analysis..."*, and note that `Cov 0.04 -> 1.00` measures the pool-local 25-concept universe (where the duplicate `Shell disorder` pair dominates the 4 `rel>=1` docs in Q15's top-16 pool).
7. **Figure 6 Visual QA Fixes Required (`results/figures/fig6_exp6_beir_treccovid.png`):**
   - **Panel B text collisions (must fix):** `90% (1.018x)` directly collides with `15.0s 100% TO` at `M=100, k=10`, and `60% (1.003x)` directly overlaps the purple `Tabu (dwave)` line/triangle at `M=80, k=8`. Reposition the `15.0s 100% TO` callouts cleanly above the red diamonds (or place Swap-SA win% labels inside the amber bars / rescale secondary y-axis).
   - **Panel C label overlap & clarity:** `29,700 CZ (31.6x)` sits directly on top of the purple `Full-Dicke XY p=2` dashed curve — shift its offset clear of the curve and annotate `Harrigan* (3-CZ/pair LB M>=40)` transparently.
   - **Panel D minor precision:** Update `5.33x rho_raw` to **`5.32x rho_raw`** (exact unrounded `0.185892 / 0.034916 = 5.3240x`).
