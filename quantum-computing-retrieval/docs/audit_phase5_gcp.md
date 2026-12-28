# Phase-5 Independent Critical Audit Report: Live GCP NVIDIA L4 `cuQuantum` (20–31Q) & 32Q AVX-512 Experiment 5

**Auditor:** `verifier-exp5` (Independent Critical Verifier)  
**Scope Audited (Read-Only):**
- Code & Container Hygiene: All **18 Python files** repo-wide (including [run_exp5_gcp_cuquantum.py](../experiments/run_exp5_gcp_cuquantum.py), [test_exp5_dryrun.py](../tests/test_exp5_dryrun.py), and updated [generate_figures.py](../experiments/generate_figures.py)), plus [Dockerfile.gcp](../Dockerfile.gcp) and [.dockerignore](../.dockerignore).
- Result Artifacts: [exp5_gcp_cuquantum.json](../results/exp5_gcp_cuquantum.json), [exp5_gcp_cuquantum.csv](../results/exp5_gcp_cuquantum.csv), [exp5_cpu32q.json](../results/exp5_cpu32q.json), [exp5_cpu32q.csv](../results/exp5_cpu32q.csv), all raw GCP backups under `results/gcp_raw/`, and [fig5_exp5_gcp_cuquantum.png](../results/figures/fig5_exp5_gcp_cuquantum.png).
- Live GCP Verification: Read-only `gcloud` inspection of Compute Engine, Cloud Run Jobs, Artifact Registry, Cloud Build, Cloud Logging, and Cloud Storage in project `<gcp-project>` (`us-central1` and global).
- Board Claims Verified: `#78` (and `#75`, `#76`).

**Overall Verdict: PASS — All Headline Numbers, Raw-to-Merged Integrity, Zero-Comment Compliance, Zero Data Leakage, Zero Post-Polishing, and `$0/mo` Idle GCP Cleanup Independently Verified; 7 Mandatory Reporting & Anti-Hype Guardrails Documented Below.**

---

## Executive Audit Summary

| Audit Dimension | Verdict | Independent Verification Result |
| :--- | :---: | :--- |
| **1. Zero Comments & Docstrings (Repo-Wide)** | **PASS** | **0 violations** across all **18 `.py` files** (incl. updated `generate_figures.py`) via `tokenize` (`COMMENT`) + `ast` (`get_docstring` & standalone string `Expr`); **0 `#` lines** in `Dockerfile.gcp` (71 lines) and `.dockerignore` (15 lines). `pytest tests/test_exp5_dryrun.py` passes **9/9**. |
| **2. Raw-to-Merged & CSV Integrity** | **PASS** | All 5 result sub-trees (`5A`, `5B`, `5C`, `5D`, `32Q`) in `exp5_gcp_cuquantum.json` are **bit-for-bit identical** to `results/gcp_raw/*`; all **33 CSV rows** match JSON cell-for-cell to `< 1e-9`; `total_runtime_seconds = 8126.52s` equals the exact sum of the 4 raw runtimes. *(Harmless quirk: `exp5_cpu32q.csv` is header-only; full 32Q records reside in both JSONs.)* |
| **3. Exp 5A (`M=20..31` `cuStateVec`)** | **PASS** | Verified exact $2^{31}$ (`2.15B` amps, `16.00 GiB` VRAM) execution at `238.3 GB/s` DRAM (`329.2 GB/s` L2-cached at `M=20`), `feas = 1.0`, `leak <= 4.44e-16`, `ovlp >= 0.99999999994` vs Penalty-QUBO collapse `3.508% -> 0.00416%` (`24,014x` gap at `M=31`, `842x` drop `M=20 -> 31`). |
| **4. Exp 5B (`M=28, k=5`, `p=2..6`)** | **PASS** | Verified `47.36x` (`43,426 -> 917`) and `6.49x` (`5,956 -> 918`) median `TTS_99` collapse across 3 seeds on `trap1_2hop` & `trap2_3hop` (`100%` opt on `trap2` at `p=4, 6`), plus 6/6 full-$2^{28}$ GPU verifications (`ovlp >= 0.999999999924`, `leak <= 4.44e-16`). Honestly flagged `M=28 frustrated` & `M=30` as outside `cvtqm`'s 60m timeout. |
| **5. Exp 5C (Willow GPU Trajectories)** | **PASS** | Verified `M=12` Cross-Val (`|z| < 1.0`), 100% `validate_circuit_passed`, zero post-polishing (`rho_raw == surv * rho_post`), `M=20` 4 cases (`24` shots/seed, Fisher `p = 3.59e-4` & `0.00351`), and paired `M=24 trap1` (`16` shots, `50% vs 0%`, Fisher `p = 0.00245`). Verified unpaired `M=24 frustrated` QB bonus (`373 CZ, 12.5% surv`) directly in GCP Cloud Logging; Penalty-QUBO timed out (`N/A`). |
| **6. Exp 5D (Real Native `M=20` IR)** | **PASS** | Verified **0 calibration leakage** (`0` overlap with `HotpotQA[:20]`, `is_gold=False`), **0 post-polishing**, exact metrics (`42% vs 2%` surv, `4/10 vs 0/10` best-of-20 SF-EM, `71.7% vs 3.3%` Recall@k), and exact statistics: McNemar `4/10 vs 0/10` is **`p = 0.1250`** (NOT `< 0.05`!), whereas question-level paired tests (`10/10` wins) give Wilcoxon/sign **`p = 0.00195`** and pooled 200-shot Fisher **`p = 5.68e-25`**. |
| **7. 32Q AVX-512 Bonus (`exp5_cpu32q.json`)** | **PASS** | Verified live `c3-highmem-22` (`qsimcirq_cpu_22t`, `4.29B` amps, `1024` shots): `p=2` `230.2s` (`feas=1.0, rho=0.5053, best=0.7822`) and `p=3` `321.6s` (`feas=1.0, rho=0.5076, best=0.8851`, `p_opt=0.0`). |
| **8. GCP Zero-Leak Cleanup & Cost** | **PASS** | Live `gcloud` checks confirm **0 GCE VMs**, **0 Cloud Run jobs in `us-central1`**, **0 Artifact Registry repos in `us-central1`**, Cloud Build `0caa4470-6a44-4569-a7a5-32bf0d6ea03b` (`10m31s`, `SUCCESS`), and `14.00 MiB` (`19` objects, `< $0.001/mo`) in `gs://<gcp-bucket>`. Verified total est. cost **`$4.89`** (`$4.8589` compute + `~$0.03` storage/rounding). |

---

## 1. Zero Code Comments, Docstrings & Test Verification — **PASS**

Ran an independent `tokenize` (`COMMENT`) + `ast` (`ast.get_docstring` + standalone `ast.Expr(ast.Constant(str))`) scan across all **18 Python files** in `/Volumes/SSD2/quantum-computing-retrieval` (including `experiments/generate_figures.py` after `reporter-exp5`'s Figure 5 addition):
- `experiments/` (6 files): `generate_figures.py`, `run_exp1_traps.py`, `run_exp2_google_qvm.py`, `run_exp3_real_ir.py`, `run_exp4_scaling.py`, `run_exp5_gcp_cuquantum.py` — **0 violations**.
- `src/qbridge/` (7 files): `__init__.py`, `baselines.py`, `chiral_walk.py`, `circuits.py`, `hamiltonian.py`, `qvm_runner.py`, `subspace_sim.py` — **0 violations**.
- `tests/` (3 files): `test_core.py`, `test_exp5_dryrun.py`, `test_quantum.py` — **0 violations**.
- `scripts/` (2 files): `env_smoke_check.py`, `prepare_datasets.py` — **0 violations**.
- Container manifests: `Dockerfile.gcp` (`71` lines, **0 `#` lines**), `.dockerignore` (`15` lines, **0 `#` lines**).
- Dry-run test suite: `.venv/bin/pytest -q tests/test_exp5_dryrun.py` passed **9/9** in `23s`.

---

## 2. Verbatim Data Integrity Audit (`#78` vs JSON, CSV & Raw Backups) — **PASS**

### 2.1 Raw Backup & CSV Identity
- Bit-for-bit JSON sub-tree equality confirmed between `results/exp5_gcp_cuquantum.json` and:
  - `results/gcp_raw/exp5/exp5_gcp_cuquantum.json` (`exp5a_full_hilbert_scaling`, `exp5b_adaptive_depth`)
  - `results/gcp_raw/exp5_5c_v2/exp5_gcp_cuquantum.json` (`exp5c_willow_large_qvm`)
  - `results/gcp_raw/exp5_5d/exp5_gcp_cuquantum.json` (`exp5d_real_ir_m20_willow`)
  - `results/gcp_raw/cpu32q/exp5_cpu32q.json` (`exp5_cpu32q_bonus`, also identical to `results/exp5_cpu32q.json`)
- All **33 summary rows** (`15` Exp 5A + `10` Exp 5B + `6` Exp 5C + `2` Exp 5D) in `results/exp5_gcp_cuquantum.csv` match `results/exp5_gcp_cuquantum.json` cell-for-cell to `< 1e-9`.
- `total_runtime_seconds = 8126.52s` matches the exact sum of the 4 raw execution Python runtimes (`3522.17 + 2235.05 + 1738.79 + 630.51 = 8126.52s`).
- *Minor archival quirk:* `results/exp5_cpu32q.csv` contains only the CSV header (0 data rows) because `_build_csv_summary_rows` in [run_exp5_gcp_cuquantum.py](../experiments/run_exp5_gcp_cuquantum.py#L4719-L4833) does not emit rows for `exp5_cpu32q_bonus`. Both `results/exp5_cpu32q.json` and `results/exp5_gcp_cuquantum.json` preserve the complete 32Q records.

### 2.2 Experiment 5A (`M = 20..31` Full-$2^M$ `cuStateVec` on NVIDIA L4)
- Runtime stack verified from JSON metadata & Cloud Run logs: `NVIDIA L4` (`21.84 / 22.03 GiB` VRAM, compute capability `8.9`, `58` SMs), `backend = custatevec_bindings`, `diag = ['custatevec_ok:custatevec_bindings:batched=True:sampler=True:rawk=True']`.
- All 15 records satisfy exact $2^M$ Hilbert dimension, $\binom{M}{k}$ subspace dimension, `sv_vram_gib == 2^M * 8 / 1024^3`, `conservation_leak == |1 - feasible_rate_exact|`, and `tts_99_exact == ceil(ln(0.01) / ln(1 - p_opt_exact))`:

| Scale $(M, k)$ | VRAM (`complex64`) | Method | Wall (ms) | Eff. BW (GB/s) | Exact Feas. | Cons. Leak | Subspace Overlap | $\rho_{\text{raw}}$ | $P(x^*)$ | $\text{TTS}_{99}$ | Best/1024 |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(20, 4)` | `0.0078 GiB` | `qbridge_p2` | `17.6` | `315.5` | `1.000000` | `0.00e+00` | `0.999999999999885` | `0.5959` | `5.00e-2` | `90` | `1.0000` |
| `(20, 4)` | `0.0078 GiB` | `qbridge_p3` | `24.7` | `329.2` | `1.000000` | `2.22e-16` | `0.999999999999839` | `0.6228` | `8.04e-2` | `55` | `1.0000` |
| `(20, 4)` | `0.0078 GiB` | `penalty_qubo_p2` | `22.7` | `325.6` | `0.035081` | `0.9649` | — | `0.0181` | `5.31e-6` | `867,516` | `0.7409` |
| `(24, 4)` | `0.1250 GiB` | `qbridge_p2/p3` | `466 / 680` | `234.4 / 234.7` | `1.000000` | `<= 2.22e-16` | `>= 0.999999999999795` | `0.548 / 0.563` | `2.57e-2 / 2.89e-2` | `177 / 157` | `1.0000` |
| `(24, 4)` | `0.1250 GiB` | `penalty_qubo_p2` | `711.2` | `235.5` | `0.000357` | `0.9996` | — | `0.0002` | `3.33e-8` | `1.38e8` | `0.0000` |
| `(28, 5)` | `2.0000 GiB` | `qbridge_p2/p3` | `8,984 / 13,135` | `238.6 / 238.7` | `1.000000` | `<= 1.11e-16` | `>= 0.999999999999763` | `0.501 / 0.518` | `8.30e-5 / 3.60e-4` | `55,494 / 12,796` | `0.886 / 0.885` |
| `(28, 5)` | `2.0000 GiB` | `penalty_qubo_p2` | `15,133.6` | `238.4` | `0.000202` | `0.9998` | — | `0.0001` | `2.04e-9` | `2.26e9` | `0.5474` |
| `(30, 5)` | `8.0000 GiB` | `qbridge_p2/p3` | `37,846 / 55,650` | `238.3 / 238.3` | `1.000000` | `<= 4.44e-16` | `>= 0.999999999941732` | `0.524 / 0.564` | `9.32e-3 / 1.25e-2` | `492 / 365` | `1.0000` |
| `(30, 5)` | `8.0000 GiB` | `penalty_qubo_p2` | `69,288.3` | `238.0` | `0.000071` | `0.9999` | — | `0.000036` | `4.94e-10` | `9.31e9` | `0.0000` |
| `(31, 5)` | `16.0000 GiB` | `qbridge_p2/p3` | `80,759 / 118,111` | `238.3 / 238.3` | `1.000000` | `3.33e-16` | `>= 0.999999999999754` | `0.546 / 0.548` | `9.72e-8 / 5.63e-4` | `4.74e7 / 8,172` | `0.887 / 0.886` |
| `(31, 5)` | `16.0000 GiB` | `penalty_qubo_p2` | `147,592.2` | `238.2` | `0.000042` | `0.99996` | — | `0.000021` | `2.43e-10` | `1.89e10` | `0.0000` |

- **Verified Technical Nuances:**
  - `329.2 GB/s` at `M=20` exceeds L4's `300 GB/s` GDDR6 peak because the `8 MiB` statevector fits inside the L4's `48 MiB` L2 cache; at `M=24..31` (`128 MiB–16 GiB`), sustained DRAM throughput holds steady at **`234.4–238.7 GB/s`** (`79.4%–79.6%` of L4 peak).
  - Penalty-QUBO feasibility drops `842x` from `3.508%` (`M=20`) to `0.00416%` (`M=31`), creating a **`24,014x` feasibility ratio** relative to Q-BRIDGE's `100.0%` at `M=31`.
  - Per [run_exp5_gcp_cuquantum.py](../experiments/run_exp5_gcp_cuquantum.py#L2054-L2131), `Penalty-QUBO` was GPU-COBYLA optimized at `M=20` and used the closed-form linear-ramp `analytic_penalty_qubo_params` at `M >= 24` because variational optimization inside the full $2^M$ Hilbert space is itself exponentially intractable (`15–148s` per single evaluation at `M=28..31`).

### 2.3 Experiment 5B (`M = 28, k = 5`, $D = 98{,}280$, Adaptive Depth $p = 2..6$, 3 Seeds)
- Independently recomputed all 10 summary rows from the 30 per-seed records to `< 1e-12`:
  - **`trap1_2hop` (`4p` CD):** Median `TTS_99` collapses **`47.36x`** (`43,426` at `p=2` $\to$ `13,465` $\to$ `3,696` $\to$ `2,420` $\to$ **`917`** at `p=6`; per-seed `p=6` `TTS_99 = [2345, 757, 917]`); mean `P*` rises **`36.02x`** (`0.000121 -> 0.004348`); `best_opt_rate` rises from `33.3% (1/3)` to `66.7% (2/3)` (`mean best = 0.9633`). All 3 seeds verified in full $2^{28}$ `cuStateVec` at `p=6` (`ovlp >= 0.999999999971`, `leak <= 4.44e-16`).
  - **`trap2_3hop` (`5p` CD + live `ZZZ` 3-triples):** Median `TTS_99` collapses **`6.49x`** (`5,956` at `p=2` $\to$ `2,065` $\to$ `1,671` $\to$ `1,659` $\to$ **`918`** at `p=6`; per-seed `p=6` `TTS_99 = [2544, 804, 918]`); mean `P*` rises **`6.55x`** (`0.000638 -> 0.004179`); **`best_opt_rate = 100.0% (3/3)` at `p=4` and `p=6`** (`66.7%` at `p=5` due to 1 stochastic 1024-shot miss on seed 0 despite `P*` rising `4.23e-4 -> 4.91e-4`). All 3 seeds verified in full $2^{28}$ `cuStateVec` (`p=6` on seeds 0, 2; `p=5` on seed 1 where `P*` peaked at `0.006041`; `ovlp >= 0.999999999924`, `leak <= 2.22e-16`).
- **Honest Scope Caveat:** Execution `qbridge-exp5-l4-cvtqm` hit Cloud Run's `3600s` (`60m`) task limit right after completing `M=28 trap1_2hop` + `M=28 trap2_3hop` (logging 1 uncheckpointed `M=28 frustrated s=0 p=2` line to Cloud Logging). Thus `M=28 frustrated` and `M=30` were outside the 60m window and are absent from the dataset.

### 2.4 Experiment 5C (Live `willow_pink` GPU Noisy Trajectories at `M = 12, 20, 24`)
- **Invariants Verified (10/10 Stored Records):** `processor_id == "willow_pink"`, `target_gateset == "GoogleCZTargetGateset"`, `validate_circuit_passed == True`, exact `survival_rate == valid_shots / total_shots` (`< 1e-12`), and exact `rho_raw == survival_rate * rho_post` (`< 1e-9`, proving zero post-polishing).
- **`M = 12, k = 3` Cross-Validation (`512` shots):**
  - `qbridge_p2`: Cirq QVM `0.5488 (281/512)` vs GPU Traj `0.5762 (295/512)`, `|diff| = 0.0273`, `z_script = 0.879` (`z_pooled = 0.882`); `rho_post`: `0.597 vs 0.621`.
  - `penalty_qubo_x_qaoa_p2`: Cirq QVM `0.1016 (52/512)` vs GPU Traj `0.0840 (43/512)`, `|diff| = 0.0176`, `z_script = 0.931` (`z_pooled = 0.969`); `rho_post`: `0.558 vs 0.552`.
  - Both PASS statistical equivalence (`|z| < 1.0`, two-sided `p > 0.33`).
- **`M = 20` & `M = 24` Paired Results with Exact Binomial Uncertainty:**
  - `M=20 trap1_2hop` (`2` seeds × `24` shots = `48` shots): Q-BRIDGE `CZ=190.0, sw=0.0, surv = 37.5% (18/48, SE ±7.0%, Wilson 95% CI [25.2%, 51.6%]), rho_raw=0.195, rho_post=0.519, best=0.672` vs Penalty-QUBO `CZ=1,510.0, sw=312.0, surv = 6.25% (3/48, SE ±3.5%, CI [2.1%, 16.8%]), rho_raw=0.029, rho_post=0.454, best=0.520` — two-sided Fisher exact **`p = 3.59e-4`**. *(Independently corroborated at `512` shots by Cloud Logging of `n5gxc` on `M=20 trap1 s=0`: Q-BRIDGE `surv=40.0%, rho_post=0.542, best=1.000` in `421.3s` vs Penalty-QUBO `64` shots in `425.3s` = `8.1x` slower per shot.)*
  - `M=20 frustrated` (`2` seeds × `24` shots = `48` shots): Q-BRIDGE `CZ=276.0, sw=30.5, surv = 37.5% (18/48, ±7.0%, CI [25.2%, 51.6%]), rho_raw=0.131, rho_post=0.343, best=0.520` vs Penalty-QUBO `CZ=1,421.5, sw=280.5, surv = 10.42% (5/48, ±4.4%, CI [4.5%, 22.2%]), rho_raw=0.034, rho_post=0.336, best=0.422` — two-sided Fisher exact **`p = 0.00351`**.
  - **`M=24 trap1_2hop` (`1` seed × `16` shots — ONLY Paired `M=24` Case):** Q-BRIDGE `CZ=232, sw=0, depth=122, surv = 50.0% (8/16, SE ±12.5%, CI [28.0%, 72.0%]), rho_raw=0.260, rho_post=0.519, best=0.604 (97.6s)` vs Penalty-QUBO `CZ=2,269 (9.78x), sw=461, depth=1,669, surv = 0.0% (0/16, CI [0.0%, 19.4%]), rho_raw=0.000, rho_post=0.000, best=0.000 (1,240.2s, 12.7x slower)` — two-sided Fisher exact **`p = 0.00245`**.
  - **`M=24 frustrated` (UNPAIRED Bonus Observation):** Verified verbatim in Cloud Logging for `shwzf` at `2026-12-27T06:59:05.815Z`: `M=24 frustrated s=0 qbridge_p2: CZ=373, sw=49, surv=12.5% (2/16, CI [3.5%, 36.0%]), rho_raw=0.069, rho_post=0.549, best=0.710 (273.8s)`. Execution `shwzf` hit Cloud Run's `3600s` timeout at `07:16:38.880Z` while running `M=24 frustrated` Penalty-QUBO (`N/A — timeout`).

### 2.5 Experiment 5D (10 Real Native `M = 20` HotpotQA + MuSiQue Questions on Live Willow GPU QVM)
- **Zero Data Leakage & Zero Post-Polishing Verified:**
  - Inspected [run_exp5_gcp_cuquantum.py](../experiments/run_exp5_gcp_cuquantum.py#L4348-L4455) and cross-checked IDs against `data/hotpotqa_bridge_200.jsonl` & `data/musique_multihop_150.jsonl`: **`0` ID overlap** with the `HotpotQA[:20]` calibration split (HotpotQA indices used: `[20, 21, 26, 30, 38, 40]`; MuSiQue 3-hop indices: `[50, 54, 66, 67]`). Every passage uses `is_gold=False` with explicit `inst.gold_indices == ()` guard.
  - All 20 noisy QVM records (`10` Q-BRIDGE + `10` Penalty-QUBO, `20` shots/question) satisfy exact `survival_rate == valid_shots / 20` and `rho_raw == survival_rate * rho_post` (`< 1e-9`) with zero classical repair.
- **Verbatim Metric Verification (`n = 10`: 6 HotpotQA `k=2`, 4 MuSiQue `k=3` with live `ZZZ` triples):**
  - **Q-BRIDGE (`p=2`):** `261.1 CZ` (`0.0` SWAPs on all 6 HotpotQA 2-hop; `52.75` SWAPs on 4 MuSiQue 3-hop; overall `21.1` SWAPs), **`42.0%` survival (`84/200`, SE ±3.5%, Wilson CI `[35.4%, 48.9%]`)**, `rho_raw = 0.1688`, `rho_post = 0.4258`, `rho_best = 0.8521`, **`40.0%` (`4/10`, SE ±15.5%, CI `[16.8%, 68.7%]`) best-of-20 SF-EM** (`50.0%` [`3/6`] HotpotQA, `25.0%` [`1/4`] MuSiQue), **`71.7%` Recall@k**, `70.0%` Hop-2 Recall, **`10.0%` (`1/10`) mode-valid SF-EM**, `3.5%` expected raw-shot SF-EM, `10.2%` expected postselected-shot SF-EM.
  - **Penalty-QUBO (`p=2`):** `1,402.9 CZ` (`5.37x` more), `281.3` SWAPs (`13.3x` more), **`2.0%` survival (`4/200`, SE ±1.0%, CI `[0.8%, 5.0%]`)**, `rho_raw = 0.0048`, `rho_post = 0.0968`, `rho_best = 0.0968`, **`0.0%` (`0/10`, CI `[0.0%, 27.8%]`) SF-EM**, `3.3%` Recall@k, `0.0%` Hop-2 Recall.
  - **Classical Baselines (Dense / MMR / Hybrid):** `0.0%` SF-EM (by selection filter; see Guardrail 5), `53.3%` Recall@k, `30.0%` Hop-2 Recall.
- **Exact Hypothesis Tests (Independently Computed):**
  - **Paired `best-of-20` SF-EM (`4/10 vs 0/10`, discordant `n10=4, n01=0`):** Exact two-sided McNemar binomial **`p = 0.1250`** ($2 \times 0.5^4$, one-sided `p = 0.0625`; Fisher `2x2` two-sided `p = 0.0867`). **Does NOT cross `p < 0.05` on binary SF-EM at `n = 10`!**
  - **Paired Question-Level Tests (`n = 10`, Cluster-Safe):** Q-BRIDGE beats Penalty-QUBO on **10/10 questions** for survival rate, `Recall@k`, `rho_best`, and `rho_raw` — exact two-sided sign test AND Wilcoxon signed-rank **`p = 0.00195`** on all four metrics!
  - **Pooled 200-Shot Survival (`84/200` vs `4/200`, `21.0x`):** Two-sided Fisher exact **`p = 5.68e-25`**.

### 2.6 32-Qubit AVX-512 Bonus (`results/exp5_cpu32q.json`)
- Verified against `results/gcp_raw/cpu32q/exp5_cpu32q.json` & `run.log`: executed inside the identical container on Spot GCE `c3-highmem-22` (`us-central1-a`, 22 vCPU Xeon AVX-512, `qsimcirq_cpu_22t`, `1024` shots) at $M=32, k=5$ ($2^{32} = 4{,}294{,}967{,}296$ amps, $D = \binom{32}{5} = 201{,}376$):
  - `qbridge_p2_qsim_avx512`: `230.2s` (`230,235.8 ms`), `feasible_rate = 1.0`, `rho_raw = 0.5053`, `best_of_shots_ratio = 0.7822`, `optimal_hit_probability = 0.0`.
  - `qbridge_p3_qsim_avx512`: `321.6s` (`321,584.6 ms`), `feasible_rate = 1.0`, `rho_raw = 0.5076`, `best_of_shots_ratio = 0.8851`, `optimal_hit_probability = 0.0`.
  - Total Python runtime `630.5s` (`12.5 min` VM wall, est. `$0.098`). *(Note: `active_engine_backend: "numpy_cpu"` at the top level of `exp5_cpu32q.json` only reflects the GPU auto-probe; the 32Q statevector ran on `qsimcirq_cpu_22t`.)*

---

## 3. Live GCP Zero-Leak Cleanup & Cost Audit — **PASS**

Independently executed read-only `gcloud` verification commands against project `<gcp-project>`:
- `gcloud compute instances list --project=<gcp-project>`: **`Listed 0 items`** (`qbridge-exp5-cpu32q` confirmed deleted).
- `gcloud run jobs list --project=<gcp-project> --region=us-central1`: **`Listed 0 items`** (`qbridge-exp5-l4` confirmed deleted; globally only pre-existing Oct 2026 `<internal-job>` jobs exist in `asia-northeast1/3`).
- `gcloud artifacts repositories list --project=<gcp-project> --location=us-central1`: **`Listed 0 items`** (`qbridge-cuquantum` 4.74 GB repo confirmed deleted; globally only pre-existing Oct 2026 `<gcp-project>` repo exists in `asia-northeast3`).
- `gcloud builds list --project=<gcp-project> --region=us-central1`: confirmed Build ID `0caa4470-6a44-4569-a7a5-32bf0d6ea03b` (`SUCCESS`, `10m31s`).
- `gcloud storage du -s gs://<gcp-bucket>`: **`14,680,274` bytes (`14.00 MiB`, `19` objects)** $\implies$ `< $0.001/mo` residual storage (`$0/mo` idle compute and Artifact Registry).
- **Cost Arithmetic Verified Exact:** Cloud Build (`$0.1683`) + 7 Cloud Run L4 executions (`11,636s @ $1.4209/hr = $4.5927`, timestamps cross-checked against `cloud_run_executions.json` and Cloud Logging `shwzf` termination at `07:16:38Z`) + Spot GCE `c3-highmem-22` (`$0.0979`) = `$4.8589` compute + `~$0.03` storage/rounding = **`$4.89`** (inside `$5.00` cap).

---

## 4. Mandatory Reporting & Anti-Hype Guardrails (For `reporter-exp5` & Final Publication)

1. **Exp 5D Binary SF-EM p-Value Honesty (`p = 0.125`, NOT `< 0.05`):** Report exact two-sided McNemar `p = 0.1250` for `4/10 vs 0/10` best-of-20 SF-EM (acknowledging `n=10` lacks power for binary `p < 0.05`), and ground statistical significance in the cluster-safe paired question-level tests (**`10/10` wins**, Wilcoxon/sign **`p = 0.00195`** on survival, `Recall@k`, `rho_best`, `rho_raw`) and pooled 200-shot Fisher survival (**`p = 5.68e-25`**). Always report `mode_valid` SF-EM (`10%`, `1/10`) and single-shot expected SF-EM (`3.5%` raw / `10.2%` postselected) alongside `best-of-20` (`40%`, `4/10`).
2. **Exp 5D Selection Conditioning (Same Rule as Exp 3C):** Explicitly state that the 10 Exp 5D questions (9/10 same QIDs as Exp 3C, now evaluated at native full `M=20`) were pre-filtered where Dense & MMR failed (`0.0%` SF-EM by construction) and exact CP-SAT succeeded. `Q-BRIDGE vs Penalty-QUBO` is **100% unbiased**; never cite Exp 5D's `Dense/MMR = 0%` as population significance (cite unconditional Exp 3A `n=180` & Exp 3B `n=150`).
3. **Exp 5A Bandwidth, Single-Seed Scope & Penalty-QUBO Optimizer Disclosure:** Distinguish L2-cache-resident `329.2 GB/s` at `M=20` (`8 MiB` SV inside L4's `48 MiB` L2) from sustained GDDR6 DRAM `234.4–238.7 GB/s` at `M=24..31` (`79.4%` of L4 peak). Clarify that `24,014x` at `M=31` is the Q-BRIDGE-to-Penalty-QUBO feasibility ratio (`100% / 0.00416%`), whereas Penalty-QUBO's own drop from `M=20 -> 31` is `842x` (`3.51% -> 0.004%`). Disclose transparently that Penalty-QUBO used GPU-COBYLA at `M=20` and closed-form linear-ramp `analytic_penalty_qubo_params` at `M >= 24` (reflecting the exponential intractability of variational optimization in full $2^M$), and note that Exp 5A is single-seed (`seed=0`, where `M=31 p=2` hit a local minimum `P*=9.72e-8` before `p=3` jumped `5,800x` to `5.63e-4`).
4. **Exp 5A/32Q Overlap Distinction:** `ovlp >= 0.99999999994` applies strictly to `M=20..31` L4 `cuStateVec` (where full complex amplitudes were extracted), whereas `M=32` AVX-512 (`qsimcirq`) verified `100.0%` exact Hamming feasibility over `1,024` shots (`p_opt = 0.0` at shallow `p=2, 3`, consistent with Exp 4/5B's `D >= 10^5` depth requirement). *(Minor polish check for Figure 5 Panel A: `M=20..31` overlap vs `M=20..32` `100%` feasibility, and `24,000x` labeled as Q-BRIDGE/PenQUBO feasibility ratio at `M=31`.)*
5. **Exp 5B Honest Timeout Boundary:** Explicitly state that `cvtqm` reached Cloud Run's `60m` cap after completing all 3 seeds × `p=2..6` for `M=28 trap1_2hop` and `M=28 trap2_3hop`, leaving `M=28 frustrated` and `M=30` outside the 60m budget.
6. **Exp 5C Low-Shot Error Bars & Unpaired `M=24 frustrated`:** Always accompany `M=20` (`24` shots/seed, `48` pooled) and `M=24` (`16` shots) survival rates with binomial SEs / Wilson 95% CIs and note `p_raw_opt = 0.0` within 16–24 shots (referencing the `n5gxc` 512-shot log confirming `best = 1.000` at `M=20`). Explicitly label `M=24 trap1_2hop` as the **only paired `M=24` case** and `M=24 frustrated` Q-BRIDGE (`373 CZ, 12.5% surv`) as an **unpaired Cloud Logging observation** (Penalty-QUBO `N/A — 60m timeout`).
7. **GCP Cost & Residual Storage Precision:** State `$4.89` estimated total (`$4.59` L4 + `$0.17` Cloud Build + `$0.10` Spot 32Q + `~$0.03` storage/rounding), `$0/mo` idle compute & Artifact Registry, and `14.00 MiB` (`< $0.001/mo`) residual GCS archive in `gs://<gcp-bucket>`.
