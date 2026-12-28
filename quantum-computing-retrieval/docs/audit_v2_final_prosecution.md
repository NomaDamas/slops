# Final Hostile Prosecution & Independent Verification Audit: V2 Tracks (`AS-IFPP` & `Trop-FSA`)

**Auditor:** `v2-final-prosecutor` (Hostile Final Reviewer #2: *PRX Quantum*, *Nature Physics*, *NeurIPS*, *ICLR*, *ACL*, *ACM SIGIR*)  
**Audit Policy:** Zero mercy, zero sycophancy, read-only code/results audit + independent adversarial stress-testing and verbatim numerical cross-checking.  
**Targets Audited:**
- **Track 1 (`AS-IFPP`):** [ifpp.py](../src/qbridge_v2/ifpp.py), [test_v2_ifpp.py](../tests/test_v2_ifpp.py), [run_v2_exp1_ifpp.py](../experiments/run_v2_exp1_ifpp.py), [v2_exp1_ifpp.json](../results/v2_exp1_ifpp.json), [v2_exp1_ifpp.csv](../results/v2_exp1_ifpp.csv)
- **Track 2 (`Trop-FSA`):** [trop_fsa.py](../src/qbridge_v2/trop_fsa.py), [test_v2_tropfsa.py](../tests/test_v2_tropfsa.py), [run_v2_exp2_tropfsa.py](../experiments/run_v2_exp2_tropfsa.py), [v2_exp2_tropfsa.json](../results/v2_exp2_tropfsa.json), [v2_exp2_tropfsa.csv](../results/v2_exp2_tropfsa.csv)

---

## 0. Executive Verdict Summary (Unfiltered Truth)

**Are BOTH V2 tracks genuine scientific progress over V1 (`Q-BRIDGE`)?** **YES — night and day.** Unlike V1 (which had zero genuine novel primitives, broken math, dead features, and quantum-washing), **both V2 tracks have real, verified, reproducible technical cores, fair baseline implementations, and zero fabricated claims.**

**However, NEITHER track is an automatic "Strong Accept" at a top venue *as currently built*.** Below is the brutally honest verdict table with zero sugarcoating:

| Track | Audit Gate | Code / Stats / Repro Integrity | Strongest Venue Today (As-Built) | Venue Verdicts (Unfiltered) | Blocking Gaps Before Submission |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Track 1: `AS-IFPP`** | **CONDITIONAL PASS** | **High.** 0 comments/docstrings; 10/10 pytest PASS; PSD-NDPP 100% fair (verified via 40-restart hostile attack); exact bitwise repro of `willow_pink` & `ibm_kingston`; honest Boltzmann CPU & Heo26 accounting. Minor dead attr `t_meas_ns`. | ***PRX Quantum* / *Quantum*** | • ***PRX Quantum***: **Borderline Accept / Weak Accept**<br>• ***Quantum***: **Weak Accept / Borderline Accept**<br>• ***NeurIPS***: **Weak Reject** | 1. **Zero real QPU shots** (both QVM & Heron are classical noisy sims).<br>2. **Theorem 1 `9x` bound** is proved for unconditioned PSD-NDPPs; fixed-$k$ extension is verified numerically (`max 7.96x`), not proved algebraically.<br>3. Missing classical **2-body Ising / RBM** baseline in Exp 1C (where `willow_pink` actually loses to 2-body Ising on TVD!).<br>4. Exact Dicke trainer doesn't scale to the $M \ge 32, t \ge 30$ crossover; only synthetic $M=8,12$ catalogs ($n=5$ seeds $\implies$ two-sided Wilcoxon floor `0.0625`). |
| **Track 2: `Trop-FSA`** | **CONDITIONAL PASS (WITH RED FLAGS)** | **Mixed.** 0 comments/docstrings; 9/9 pytest PASS; **zero `NevIR` leakage**; `Signed MaxSim` & `EXCISE` fair; exact `0.0` diff on `LIMIT-small` & `TREC-COVID`. **Caught:** undisclosed `beta_veto=max(1.0, beta)` override in Exp 2B, `tau_order` tuned on Exp 2B, 2 dead symbols (`is_subword_continuation`, `order_tie_break`). | ***SIGIR* Short / *ECIR* / *EMNLP Findings*** | • ***ACM SIGIR* (Full) / *ACL* / *EMNLP* / *ICLR***: **Borderline Reject / Weak Reject**<br>• ***SIGIR* Short / *ECIR* / *EMNLP Findings***: **Borderline Accept / Weak Accept** | 1. **Not statistically significant vs `EXCISE` on `NevIR`** (`36.95%` vs `35.50%`, **`p = 0.1634`**; and `-6.51 pp` worse than `bge-reranker-v2-m3`, `p = 8.06e-5`).<br>2. **Zero real-world `ExcluIR` / `FollowIR` / `MultiConIR` evaluation**; `D3` & `SCOPED_NEAR` triggered **`0` times** on real datasets (`2A`/`2C`/`2D`).<br>3. **`Exp 2B` methodological taint**: `tau_order` tuned on 2B + silent `beta_veto` override (`0.5 -> 1.0`).<br>4. **Brittle active-voice 30-verb regex**: **`0/4 (0.0%)` inverted** on passive voice; misses `544/1,383` morphological/antonym `NevIR` pairs. |

---

## 1. Global Hygiene Audit: Comments, Docstrings, Pytest, & Dead Code

### 1.1 Zero Comments & Docstrings (`tokenize` + `ast`) — **PASS**
Ran Python `tokenize.generate_tokens` + `ast.parse` across all 7 V2 Python files:
- [\_\_init\_\_.py](../src/qbridge_v2/__init__.py)
- [ifpp.py](../src/qbridge_v2/ifpp.py)
- [trop_fsa.py](../src/qbridge_v2/trop_fsa.py)
- [test_v2_ifpp.py](../tests/test_v2_ifpp.py)
- [test_v2_tropfsa.py](../tests/test_v2_tropfsa.py)
- [run_v2_exp1_ifpp.py](../experiments/run_v2_exp1_ifpp.py)
- [run_v2_exp2_tropfsa.py](../experiments/run_v2_exp2_tropfsa.py)

**Result:** **`0` comments, `0` docstrings.**

### 1.2 Pytest Verification & Combined-Process OpenMP Crash Catch
- **Separate invocations (`.venv/bin/pytest`):**
  - `.venv/bin/pytest -v tests/test_v2_ifpp.py`: **`10/10 PASS`** (`10.42s`).
  - `.venv/bin/pytest -v tests/test_v2_tropfsa.py`: **`9/9 PASS`** (`51.77s`).
- **CRITICAL CI / PACKAGING CATCH:** Running both files in ONE process (`.venv/bin/pytest tests/test_v2_ifpp.py tests/test_v2_tropfsa.py`) **immediately aborts with exit code 134**:
  ```
  OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
  Fatal Python error: Aborted
  File ".../qsimcirq/qsim_simulator.py", line 366 in _sample_measure_results
  ```
  **Root cause:** Importing `torch` (via `test_v2_tropfsa.py`) and `qsimcirq` (via `test_v2_ifpp.py`) inside the same macOS arm64 Python process loads two conflicting copies of `libomp.dylib`. Not a scientific flaw, but a mandatory CI / README guardrail: Track 1 and Track 2 tests MUST run in separate processes.

### 1.3 Dead Code Audit (AST + Symbol-Reference Scan)
- **`src/qbridge_v2/ifpp.py` (53 top-level definitions):**
  - **Dead attribute caught:** `HeronR2NoiseModel.t_meas_ns = 1200.0` ([ifpp.py:L1255-L1265](../src/qbridge_v2/ifpp.py#L1255-L1265)) is assigned in `__init__` and **never referenced** in `noisy_moment` (no measurement-duration $T_1$ decay is applied; only symmetric `bit_flip(p_readout)`).
  - **Test-only (not used in `run_v2_exp1_ifpp.py`):** `build_active_subspace_unitary_from_features` (near-duplicate SVD), `evaluate_hardware_native_as_ifpp_exact`, and `hubbard_3body_ops` (`CCZPowGate`). These are tested API helpers rather than broken dead code, but note that `run_v2_exp1_ifpp.py` never exercises near-duplicate SVD or 3-body `CCZ` gates.
- **`src/qbridge_v2/trop_fsa.py` (31 top-level definitions):**
  - **100% Dead function caught:** `is_subword_continuation` ([trop_fsa.py:L285-L291](../src/qbridge_v2/trop_fsa.py#L285-L291)) has **zero callers** anywhere in `src/`, `tests/`, or `experiments/` (orphaned after the BPE `"Knot"` fix introduced `is_word_start_token`).
  - **100% Dead dataclass field caught:** `TropFSAConfig.order_tie_break = 1e-4` ([trop_fsa.py:L209](../src/qbridge_v2/trop_fsa.py#L209)) has **zero references** anywhere in the codebase.
  - **Unexercised mode in experiments:** `SCOPED_NEAR_RE` / `tropical_scoped_near_dp` (`"and NOT(B near C)"`) has **0 activations across all 4 experiments (`2A`, `2B`, `2C`, `2D`)** — unit-tested only on synthetic orthogonal basis vectors in [test_v2_tropfsa.py:L231-L254](../tests/test_v2_tropfsa.py#L231-L254).

---

## 2. Track 1 (`AS-IFPP`) — Ruthless Hostile Prosecution

### 2.1 Baseline Fairness Check: Did `v2-ifpp-builder` Handicap Gartrell's PSD-NDPP? — **NO (100% FAIR!)**

Inspecting `train_gartrell_psd_ndpp` ([ifpp.py:L1667-L1725](../src/qbridge_v2/ifpp.py#L1667-L1725)):
- **Parameterization:** $L = V V^\top + B C^\top - C B^\top + 10^{-7} I_M$ with $V \in \mathbb{R}^{M \times M}$ (full symmetric rank $M$) and $B, C \in \mathbb{R}^{M \times \lfloor M/2 \rfloor}$ (skew-symmetric rank $2\lfloor M/2 \rfloor = M$ for even $M=8, 12$ — **full skew rank!**).
- **Degrees of freedom vs `AS-IFPP`:** At $M=8$, PSD-NDPP has $64$ independent matrix entries vs `AS-IFPP`'s $62$ circuit parameters; at $M=12$, PSD-NDPP has $144$ independent matrix entries vs `AS-IFPP`'s $126$ circuit parameters.
- **Optimization budget:** PSD-NDPP actually got **MORE restarts** than `AS-IFPP` (`10` restarts vs `6`), same `max_iter=500`, same `L-BFGS-B` with exact analytic gradients (verified against finite differences to `< 1e-6`).
- **One subtle asymmetry checked:** `train_as_ifpp` ([ifpp.py:L1904-L1918](../src/qbridge_v2/ifpp.py#L1904-L1918)) receives `instance.duplicate_pairs` explicitly and trains in the $r$-mode active subspace, whereas `train_gartrell_psd_ndpp` trains on the full $M$-mode space.

**Independent Hostile Stress-Test (Re-optimizing PSD-NDPP + Classical 2-Body Ising MLE on `seed=0`):**

| Model / Stress-Test Variant (`seed=0`) | `M=8, k=3` KL | `M=8, k=3` TVD | `M=8` Mean $R_3$ | `M=12, k=3` KL | `M=12, k=3` TVD | `M=12` Mean $R_3$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Builder's `gartrell_psd_ndpp` (10 restarts, 500 iter) | `0.345510` | `0.335086` | `2.0141` | `0.432913` | `0.398725` | `2.7112` |
| **Hostile Supercharged PSD-NDPP** (40 restarts, 2,000 iter, full $A = U - U^\top$, multi-scale init, $10^{-11}I$) | **`0.345510`** | **`0.335086`** | `2.0141` | **`0.432997`** | **`0.398739`** | `2.7102` |
| **Duplicate-Tied Active-Subspace PSD-NDPP** (30 restarts, exact same dup oracle as `AS-IFPP`) | **`0.345510`** | — | — | **`0.432989`** | — | — |
| **NEW Hostile Baseline: Classical 2-Body Boltzmann / Ising MLE** (convex global opt, 28 / 55 params, NO 3-body terms, exact dup veto) | **`0.082193`** | **`0.068611`** | `3.2943` | **`0.187333`** | **`0.178022`** | `6.5236` |
| `AS-IFPP` Exact (2-body Hubbard gates ONLY!) | **`0.001415`** | **`0.007088`** | `3.4028` | **`0.045140`** | **`0.110231`** | `6.2977` |
| `AS-IFPP` `ibm_kingston` (noisy sim, 16,384 shots) | **`0.013928`** | **`0.045781`** | `3.2455` | **`0.081665`** | **`0.152939`** | `5.5323` |
| `AS-IFPP` LIVE `willow_pink` (noisy QVM, 8,192 / 4,096 shots) | `0.080632` | **`0.139960`** | `2.8311` | **`0.242035`** | **`0.286305`** | `4.1483` |

**Two Huge Takeaways from Our Hostile Probe:**
1. **PSD-NDPP was 100% unhandicapped** — even 40 multi-scale restarts of unconstrained $V V^\top + U - U^\top$ AND giving it the exact active-subspace duplicate oracle hit the **exact same 6-digit KL floor** (`0.345510` / `0.43299`). Its failure is a genuine structural expressivity wall.
2. **Omitted Classical 2-Body Ising Baseline Cuts Both Ways:**
   - **Genuine win for `AS-IFPP`:** Using **ONLY 2-body Hubbard `ZZ`/`CZ` gates** (no `CCZ`), `AS-IFPP Exact` beats the globally-optimal classical 2-body Ising/Boltzmann machine by **`58×` in KL (`0.0014` vs `0.0822`) at $M=8$** and **`4.15×` in KL (`0.0451` vs `0.1873`) at $M=12$** — and even noisy `ibm_kingston` beats classical 2-body Ising on BOTH KL and TVD! That proves alternating FLO + 2-body Hubbard genuinely synthesizes effective 3-body correlations via quantum interference.
   - **Honest weakness exposed:** On **LIVE `willow_pink`**, hardware noise pushes `AS-IFPP` (`TVD = 0.1400` at $M=8$, `0.2863` at $M=12$; `KL = 0.2420` at $M=12$) **worse than a trivial classical 2-body Ising model** (`TVD = 0.0686 / 0.1780`, `KL = 0.0822 / 0.1873`)! Leaving out a 2-body Ising / RBM baseline hides that fact.

### 2.2 Mathematical Scope Audit: Does the `9x` Ceiling Hold for *Fixed-$k$* PSD-NDPPs?

- **Confirmed:** Theorem 1's analytical bound $R_3 \le 1 + 8\delta^3 + 3(1+2\delta)\epsilon \implies R_3/\max(1, R_2) \le 9$ is **100% algebraically airtight** for unconditioned PSD-symmetric L-ensembles and marginal kernels $K = L(I+L)^{-1}$ (since $S_L \succeq 0 \implies K + K^\top \succeq 0$), and $L_{\text{cyc}}(s) = I + 2s C_3$ honestly proves non-PSDness is forced to escape it inside $P_0$.
- **Subtle Scope Gap Caught:** `Exp 1B` runs a **fixed-$k$** ($k=3, M=7$) quantum sampler and compares its measured $R_3/\max(1, R_2)$ against `psd_ndpp_universal_ceiling = 9.0`. Conditioning a PSD-NDPP on $|S|=k$ changes the marginals to sums of $k \times k$ minors (no longer a single $K = L(I+L)^{-1}$).
- **Independent Hostile Test:** We attacked fixed-$k$ ($M=7, k=3$) PSD-NDPP directly via **40 Powell restarts + 60 L-BFGS-B restarts** (including low-rank $V$, large skew $U$, and block-structured inits) maximizing $R_3/\max(1, R_2)$:
  - Maximum achieved by fixed-$k$ PSD-NDPP: **`7.9600x`** (`R3 = 7.9600, R2 = 1.0000`, Powell trial 0) and **`6.6282x`** (`R3 = 27.29, R2 = 4.12`, L-BFGS-B) — **STILL strictly below `9.0x`!**
  - **Reporting Guardrail:** The `9x` separation survives our numerical attack, **but** the manuscript MUST explicitly distinguish between the *proved* unconditioned PSD-NDPP bound and the *numerically verified* fixed-$k$ extension (or supply the formal proof for fixed-$k$ $k$-NDPPs).

### 2.3 Hardware Noise Realism, `validate_circuit`, & Verbatim Reproducibility (`Exp 1B` & `Exp 1D`)

- **`willow_pink` QVM (`cirq_google`):** Independently loaded processor properties confirm real Google calibration medians: **`CZ Pauli error = 0.344%` (364 edges), `1Q Pauli error = 0.040%` (105Q), `readout error = 0.730%` (105Q), `T1 = 70.18 µs` (105Q)**. Verified `validate_circuit` passes live with `0 SWAPs` across `14 CZ` (`Exp 1B`), `56 CZ` (`M=8`), `116 CZ` (`M=12`), and up to `586 CZ` (`M=32, k=8`).
- **`HeronR2NoiseModel` (`ibm_kingston`):** Includes `p_cz = p_rzz = 0.00203`, `p_1q = 0.00025` (0 on virtual-Z), `p_readout = 0.010` bit-flip, and full Kraus $T_1 = 250\,\mu\text{s}, T_2 = 150\,\mu\text{s}$ damping (`t_1q=32ns, t_2q=68ns`) — realistic depolarizing+thermal noise, **NOT** a noiseless shortcut. Caveats to disclose: (i) custom Cirq simulator (not official IBM Aer `FakeKingston` or real QPU, omits ZZ crosstalk, leakage, and asymmetric $1\to 0$ readout decay), (ii) `t_meas_ns=1200.0` is an unused dead attribute.
- **Verbatim JSON & Live Independent Re-Run + 500-Resample Bootstrap 95% CIs (`Exp 1B`, $\theta=0.15, 16,384$ shots):**
  - **`willow_pink`:** `compiled_cz = 14`, `routed_swaps = 0`, `validate_circuit_passed = True`, `n_tri_post = 367/14,778` (`survival = 90.20%`), **`raw = 20.1515x`** (95% CI **`[18.88, 21.35]`**), **`post = 27.1562x`** (95% CI **`[25.16, 29.53]`**), `post_p_dup = 0.000203`. **Exact 4-decimal match to JSON!**
  - **`ibm_kingston`:** `compiled_cz = 14`, `routed_swaps = 0`, `validate_circuit_passed = True`, `survival = 90.34%`, **`raw = 21.8795x`** (95% CI **`[20.46, 23.44]`**), **`post = 35.4242x`** (95% CI **`[32.65, 38.84]`**), `post_p_dup = 0.000405`. **Exact 4-decimal match to JSON!**
- **Honest Framing Check (`Exp 1C` & `Exp 1D`):**
  - Target distribution in `make_triadic_catalog_instance` ([ifpp.py:L1403-L1479](../src/qbridge_v2/ifpp.py#L1403-L1479)) is a clean, natural planted-triangle + duplicate-exclusion catalog (not rigged against PSD-NDPP, and its target $R_3/\max(1, R_2)$ is only `1.66` at $M=8$ and `2.86` at $M=12$).
  - Exact classical Boltzmann CPU timings (`0.136 ms` at $M=8$, `0.256 ms` at $M=12$, `6.31 ms` at $M=24, k=5$, `~1.26 s` est at $M=32, k=8$) and Heo et al. (`arXiv:2609.40187`) $O(M^3 2^t)$ tractability threshold ($t < 30$ classical; crossover at $M \ge 32, t \ge 30$) are reported with **admirable honesty**.
- **Remaining Engineering / Paper Caveats on Track 1:**
  1. **Terminology precision:** Calling `Exp 1B` *"2-CZ Dual-Rail GHZ"* when `compiled_cz = 14` (`2` non-Gaussian interaction CZs + `12` CZs from `6` FLO Givens gates) will confuse or anger referees; ALWAYS phrase as *"2 non-Gaussian interaction CZs (14 total compiled CZs)"*.
  2. **Boundary-only duplicate snake placement:** `build_hardware_native_as_ifpp_circuit` ([ifpp.py:L1801-L1805](../src/qbridge_v2/ifpp.py#L1801-L1805)) forces duplicate partners onto boundary active modes `0` and `r-1` only (at most 2 duplicate pairs on a 0-SWAP 1D snake!). Must be disclosed transparently.
  3. **Training scalability gap:** `train_as_ifpp` computes exact full-Dicke-space KL gradients ($O(\binom{r}{k})$), which cannot scale to the $M \ge 32$ crossover regime without implementing Bakó et al.'s classical local-marginal trainer.
  4. **Per-size sample size ($n=5$):** Two-sided exact Wilcoxon floor is `0.0625` (`> 0.05`) per size; only pooled $n=10$ (`p = 0.00195`) or paired $t$-test (`p <= 2.4e-5`) passes `p < 0.05`. Run $\ge 10$ seeds per size for publication.

### 2.4 Track 1 (`AS-IFPP`) Exact Novel Delta & Final Venue Verdict
- **Genuine Novel Delta vs Prior Art:**
  - vs. **Gartrell (2019–2022) & Poinas (2024/2026):** Sharp PSD-symmetric NDPP triadic impossibility ($R_3 \le 1 + 8\delta^3 + 3(1+2\delta)\epsilon$, universal $R_3/\max(1,R_2) \le 9$) + explicit non-PSD $P_0$ counterexample $L_{\text{cyc}}(s) = I + 2sC_3$ + $K_{3,3}$ Pfaffian gap ($4 < 6$).
  - vs. **Bakó et al. (`arXiv:2511.13844`, Nov 2025) & Oszmaniec–Zimborás (2022):** Active-Subspace Unitary Decomposition preserving **exact unitary Pauli duplicate exclusion ($P(\text{dup}) = 0$) under arbitrary non-Gaussian interactions**, plus the 7Q Dual-Rail GHZ separation witness surviving realistic Willow/Heron noise (`20–35x` vs `9x`) and 2-body Hubbard synthesis of 3-body correlations beating both PSD-NDPP and 2-body classical Ising.
  - vs. **Heo et al. (`arXiv:2609.40187`, Sep 2026):** Rigorous hardware/magic-rank crossover frontier mapping (`0 SWAPs` up to $M=32, t=58$).
- **Final Venue Verdicts (As-Built):**
  - ***PRX Quantum*:** **Borderline Accept / Weak Accept** *(upgrades to solid **Accept** once real `ibm_kingston` QPU shots are added for the 7Q witness + formal fixed-$k$ proof + marginal-matching trainer for $M \ge 20$ + 2-body Ising baseline).*
  - ***Quantum*:** **Weak Accept / Borderline Accept.**
  - ***NeurIPS*:** **Weak Reject** *(synthetic $M=8,12$ toys where exact Boltzmann takes `<0.3 ms` and no real basket-recommendation dataset like Instacart/Amazon Registry will not survive ML empirical reviewers).*

---

## 3. Track 2 (`Trop-FSA`) — Ruthless Hostile Prosecution

### 3.1 Data Leakage, Parser Honesty, & Baseline Fairness (`NevIR`) — **CLEAN ON LEAKAGE & FAIRNESS**

- **Zero Data Leakage Verified:** Direct inspection of cached `orionweller/NevIR` splits confirms `validation` (`n=225`) and `test` (`n=1,383`) share **`0` queries** (`3` shared passages in the upstream HF release). All word lists in [trop_fsa.py:L25-L189](../src/qbridge_v2/trop_fsa.py#L25-L189) are standard generic English grammar sets — zero NevIR-test overfitting. The BPE `"Knot"` -> `'ĠK'+'not'` bug fix (`is_word_start_token`) is a completely legitimate tokenizer fix, not leakage.
- **Zero Baseline Bug (`bge-reranker-v2-m3`):** Verbatim JSON scores **`0.4346`** on `NevIR` test (matching published **`43.5%`**) and **`0.7772`** on `TREC-COVID` top-20 (consistent with literature over Stage-1 Hybrid `0.7018`).
- **Independent Hostile Baseline Fairness Audit on `NevIR` Test (`n=1,383`):**
  We checked (i) whether `Signed MaxSim` was handicapped by omitting `program.neg_weights`, (ii) whether `EXCISE` was handicapped by its 16-point vs `Trop-FSA`'s 144-point validation grid, and (iii) why `Raw Sum-Product MPO-FSA` paradoxically beat `Trop-FSA` on `ExplicitNeg` (`42.67%` vs `41.00%`) and `XOR-Neg` (`49.24%` vs `43.98%`) in [v2_exp2_tropfsa.json](../results/v2_exp2_tropfsa.json)!

| Method on `NevIR` Test (`n=1,383`) | All Test PairAcc | ExplicitNeg (`n=839`) | McNemar `p` vs `Trop-FSA` (All / ExplNeg) | Audit Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| `Trop-FSA (Ours)` (exact repro) | **`36.95%`** | **`41.00%`** | — | Matches JSON verbatim (`0.369487 / 0.410012`) |
| `GTE-ModernColBERT-v1 (MaxSim)` | `27.62%` | `25.63%` | **`1.19e-14`** / **`1.19e-14`** | Strongly significant gain (`+9.33 pp`) |
| `UMass Signed MaxSim` (builder's unweighted) | `33.41%` | `35.16%` | **`0.00139`** / **`0.00139`** | Strongly significant gain (`+3.54 pp`) |
| *Hostile Probe:* Weighted `Signed MaxSim` ($w=0.75$) | `30.59%` | `30.51%` | `< 1e-5` | Adding `neg_weights` **hurts** `Signed MaxSim` $\implies$ builder's version was strictly stronger & fair! |
| `EXCISE` Proxy (16-pt val grid: $\tau=0.55, \beta=1.0$) | `35.50%` | `38.62%` | **`0.1634`** / **`0.1634`** | **NOT SIGNIFICANT!** (`103` vs `83` discordant pairs) |
| *Hostile Probe:* Fine-Grid `EXCISE` (88-pt val grid: $\tau=0.35, \beta=1.0$) | `35.50%` | `38.62%` | **`0.1634`** / **`0.1634`** | Identical test accuracy $\implies$ `EXCISE` was NOT grid-handicapped! |
| `Raw Sum-Product MPO-FSA` (original JSON) | `26.25%` | `42.67%` | `4.82e-10` / `0.5136` | Deceptive `42.67%` is a `D1` `sum(relu^2)` quirk (`q1` collapses to `44.97%`!) |
| *Hostile Probe:* `MaxSim-D1 + RawMPO-Neg` (fair isolation) | `30.22%` | **`29.92%`** | **`< 1e-5`** / **`< 1e-5`** | Fairly isolated, `RawMPO-Neg` gets crushed by **`-11.08 pp`**! |
| `BAAI/bge-reranker-v2-m3 (568M CE)` | **`43.46%`** | `38.86%` | **`8.06e-5`** (worse!) / **`0.3374`** (NS!) | Beats `Trop-FSA` strongly overall (`+6.51 pp`); `ExplicitNeg` `+2.15 pp` is **NOT significant!** |

### 3.2 Statistical Honesty Check (CRITICAL GUARDRAIL!)

Every single p-value in [v2_exp2_tropfsa.json](../results/v2_exp2_tropfsa.json) was verified verbatim:
1. **The single biggest empirical hole in Track 2:** On `NevIR`, `score_excise_intervention` ([trop_fsa.py:L1165-L1187](../src/qbridge_v2/trop_fsa.py#L1165-L1187)) is **algebraically identical to `score_trop_fsa` with document-side `neg_scope = 0` (`alpha_neg_match = 0`)**. Yet on the **only** real negation dataset evaluated (`NevIR`, `n=1,383`), adding `Trop-FSA`'s 1-bit document `neg_cue_mask` / `neg_scope` produces only `+1.45 pp` (`36.95%` vs `35.50%`, `103` wins vs `83` losses, **McNemar `p = 0.1634` — NOT statistically significant!**).
2. **No claim of beating `bge-reranker-v2-m3` on `NevIR` is justified:** Overall, `Trop-FSA` trails `bge-reranker-v2-m3` by **`-6.51 pp`** (`p = 8.06e-5`), and even on the filtered `ExplicitNeg` subset (`n=839`), `Trop-FSA`'s `+2.15 pp` edge (`41.00%` vs `38.86%`, `166` vs `148`) has **`p = 0.3374` (NOT significant!)**. What *is* legitimately strong is matching `bge-reranker-v2-m3` on explicit-negation pairs (`p = 0.337`) at **`31.1×` lower e2e latency (`6.61` vs `205.87 ms/q`)** and **`1,400×` lower scoring latency (`0.147 ms/q`)**, while beating frozen `ColBERT` (`+9.33 pp, p = 1.19e-14`) and `Signed MaxSim` (`+3.54 pp, p = 0.00139`).
3. **Why `544 / 1,383` (`39.3%`) `NevIR` pairs stay in `D1_POSITIVE`:** Our direct inspection of those pairs verified they consist of **morphological negation prefixes** (`unoccupied`/`occupied`, `unfamiliar`/`familiar`, `non-Czech`/`Czech`, `dissimilar`/`similar`, `inadequate`/`adequate`, `unexperienced`/`experienced`) and **lexical antonyms** (`neophyte`/`jaded`). Relying purely on standalone lexical negation cues (`not`, `never`, `without`, etc.) leaves ~40% of real negation queries completely untouched.

### 3.3 `Exp 2B` Methodological Red Flags & Natural-Language Fragility

Our line-by-line audit of [run_v2_exp2_tropfsa.py](../experiments/run_v2_exp2_tropfsa.py) caught **FOUR serious issues in `Exp 2B`**:

1. **RED FLAG #1 — `tau_order` Tuned Directly on `Exp 2B` Diagnostics (NOT Held-Out Validation):** As transparently noted in board message `#111`, `tau_order` was lowered (`0.88 -> 0.82`) *after* observing `Exp 2B` failure rates (`87%->100%`, `71%->100%`, `76.7%->100%`). Our independent sweep verified a broad plateau (`tau_order in [0.70, 0.82]` all achieve `100%` on role swaps and cross-clause traps, dropping at `0.85 -> 99%/97%` and `0.88 -> 87%/71%`), so it is not brittle knife-edge overfitting — **still**, reporting `100%` on a diagnostic set used to select `tau_order` is a test-set tuning leak and MUST be split into dev vs test.
2. **RED FLAG #2 — UNDISCLOSED Silent Override `beta_veto = max(1.0, calibrated_cfg.beta_veto)`!** Look at [run_v2_exp2_tropfsa.py:L478-L482](../experiments/run_v2_exp2_tropfsa.py#L478-L482): `NevIR validation` calibrated `Trop-FSA`'s `beta_veto = 0.5`, yet `run_exp2b_compositional` silently overwrote it to **`1.0`** (`max(1.0, 0.5)`) ONLY for `Trop-FSA`! Our independent check confirmed `beta_veto = 0.5` STILL achieves **`60/60 (100.0%)`** on `exclusion_length_bias`, so accuracy was unaffected — **but** the override silently inflated `Trop-FSA`'s reported `mean_margin` by **`+34%`** (`1.1086 -> 1.4862`)! **Mandatory fix: delete the override.**
3. **RED FLAG #3 — `Exp 2B` Templates Barely Separate `Trop-FSA` From Baselines on Accuracy:**
   - **Asymmetric Role Swaps (`n=100`):** `GTE-ModernColBERT`, `Signed MaxSim`, `EXCISE`, `Raw MPO`, and `Trop-FSA` **ALL get `100.0%` (`p = 1.0`)!** Only relative margin separates them (`97.6%` vs `0.18%`).
   - **Cross-Clause Boundary Traps (`n=100`):** `MaxSim`, `Signed MaxSim`, and `EXCISE` already get **`98.0%`** (**`p = 0.50` vs `Trop-FSA`, NOT significant!**), and `Widdows (2003)` gets **`100.0%` (`p = 1.0`)**. Only `bge-reranker-v2-m3` (`94.0%`, `p = 0.03125`) and `Raw MPO` (`22.0%`) lose significantly.
   - **Exclusion Length-Bias (`n=60`):** `Widdows`, `Signed MaxSim`, `EXCISE`, and `Trop-FSA` **ALL tie at `100.0%` (`p = 1.0`)**; vs `bge-reranker-v2-m3` (`91.7%`), `p = 0.0625` (NOT `< 0.05`).
   - **Centroid Spike Attack (`n=60`):** `Trop-FSA` beats `MaxSim/SM/EXCISE` (`100%` vs `68.3%`, `p = 3.81e-6`), **but `Widdows (2003)` ALSO gets `100.0%` (`p = 1.0`)**, and injecting raw `eq.pooled` into token matrices is an artificial vector-index probe, not natural language.
4. **RED FLAG #4 — KILLER NATURAL-LANGUAGE BREAKAGE (`0%` ON PASSIVE VOICE + ZERO REAL-WORLD `D3` TRIGGERS!):**
   - `ASYMMETRIC_VERB_RE` ([trop_fsa.py:L184-L189](../src/qbridge_v2/trop_fsa.py#L184-L189)) matches ONLY exact active-voice triples using **30 hardcoded verbs** and triggered **`0 / 3,816` real queries** across `NevIR` (`0/2,766`), `LIMIT-small` (`0/1,000`), and `TREC-COVID` (`0/50`).
   - **Hostile Passive-Voice Stress-Test:** On 4 standard passive-voice pairs (e.g., Query `"Apple acquired Beats"` vs Pos `"Beats was acquired by Apple in 2014."` vs Neg `"Apple was acquired by Beats in 2014."`), **`Trop-FSA` scored `0 / 4 (0.0%)` — 100% INVERTED** (`0.0000` vs `0.1972`, `0.0000` vs `0.1432`, `0.0124` vs `0.2487`, `0.0320` vs `0.0981`), because left-to-right token order reverses under passivization!

### 3.4 `Exp 2C` (`LIMIT-small`) & `Exp 2D` (`TREC-COVID`) Control Verification — **PASS (With 1 Timing Note)**
- **Verbatim JSON verification:**
  - `LIMIT-small` (`1,000` queries, `46` docs): `1000/1000 D1_POSITIVE`, **`max_abs_score_diff_trop_vs_maxsim = 0.0`**, `R@2 = 0.9975`, `R@10 = 1.0000`, `nDCG@10 = 0.9993` (vs `bge-small` `0.1105` and `Raw Sum-Product MPO` `0.0600`).
  - `TREC-COVID` (`50` queries, top-20): `50/50 D1_POSITIVE`, **`max_abs_score_diff_trop_vs_maxsim = 0.0`**, `nDCG@10 = 0.7582`, `P@10 = 0.8080` (vs Stage-1 Hybrid `0.7018`, `bge-reranker-v2-m3` `0.7772` at `3,789 ms/q` — **`365.9×` speedup** e2e for `Trop-FSA`'s `10.36 ms/q`).
- **Benign Timing Artifact Guardrail:** In `Exp 2D`, `Trop-FSA` logged `0.435 ms/q` scoring vs `MaxSim` `1.261 ms/q` despite calling identical `compute_maxsim` — purely a first-loop CPU cache/frequency warmup artifact. Do NOT claim `Trop-FSA` scores faster than `MaxSim`.

### 3.5 Track 2 (`Trop-FSA`) Exact Novel Delta & Final Venue Verdict
- **Genuine Novel Delta vs Prior Art:**
  - vs. **Miller–Rabusseau–Terilla (*AISTATS* 2021) / Mohri (2002):** Tropical/max-product WFAs over sequences are established; the delta here is specializing them as a frozen-backbone multi-vector late-interaction operator atop ColBERT embeddings.
  - vs. **UMass `Signed MaxSim` (`arXiv:2607.05803`) & `EXCISE` (`arXiv:2608.05497`):** Unifies (i) exact `D=1` MaxSim identity (`0.0` BEIR/`LIMIT` degradation), (ii) `+2 bits/token` document-side clause-delimiter + lexical negation-scope tracking, and (iii) $O(LD)$ tropical ordered/clause-bounded automaton scoring without re-indexing.
  - **Honest Reality Check:** Because `Trop-FSA` was NOT evaluated on real **`ExcluIR`**, **`FollowIR`**, **`MultiConIR`**, or official trained `EXCISE`, and its sole real negation gain over proxy `EXCISE` on `NevIR` is **not statistically significant (`p = 0.163`)**, the current empirical evidence does **not yet** carry a full *SIGIR* / *ACL* / *EMNLP* / *ICLR* paper.
- **Final Venue Verdicts (As-Built):**
  - ***ACM SIGIR* (Full) / *ACL* / *EMNLP* / *ICLR*:** **Borderline Reject / Weak Reject** *(missing real `ExcluIR`/`FollowIR`/`MultiConIR` benchmarks, `p=0.163` vs `EXCISE` on `NevIR`, `0` real-world `D3`/`SCOPED_NEAR` activations, `0%` passive-voice inversion, and `Exp 2B` tuning/override blemishes).*
  - ***ACM SIGIR* Short Paper / *ECIR* / *EMNLP Findings*:** **Borderline Accept / Weak Accept** *(ONLY after fixing the `Exp 2B` override/tuning/dead-code items and transparently reporting all non-significant p-values and passive-voice/morphological limits).*

---

## 4. Mandatory Pre-Publication Fixes & Reporting Guardrails

### Track 1 (`AS-IFPP`)
1. **Code cleanup:** Remove or wire `HeronR2NoiseModel.t_meas_ns` ([ifpp.py:L1255](../src/qbridge_v2/ifpp.py#L1255)).
2. **To convert *PRX Quantum* Borderline $\to$ Solid Accept:**
   - Run the 7-qubit, 14-CZ `Exp 1B` witness on **real IBM Quantum `ibm_kingston` hardware** (0 SWAPs, depth 18, easily within free-tier budget!).
   - Supply a formal proof (or explicit disclaimer) for **fixed-$k$** conditioning of Theorem 1's `9x` ceiling.
   - Add **classical 2-body Ising/Boltzmann** and **RBM/autoregressive** baselines to `Exp 1C`, increase to $\ge 10$ seeds/size, and add a Bakó-style classical marginal trainer for $M \ge 20$.
3. **Reporting guardrails:** Say *"2 non-Gaussian interaction CZs (`14` total compiled CZs)"* (never imply 2 total CZs); disclose the boundary-only duplicate snake restriction (`0` and `r-1`); disclose that `willow_pink` `AS-IFPP` trails 2-body classical Ising on TVD while exact & `ibm_kingston` beat it.

### Track 2 (`Trop-FSA`)
1. **Mandatory immediate code fixes:**
   - Delete the silent `beta_veto = max(1.0, calibrated_cfg.beta_veto)` override in [run_v2_exp2_tropfsa.py:L480](../experiments/run_v2_exp2_tropfsa.py#L480).
   - Delete dead code `is_subword_continuation` ([trop_fsa.py:L285](../src/qbridge_v2/trop_fsa.py#L285)) and dead field `TropFSAConfig.order_tie_break` ([trop_fsa.py:L209](../src/qbridge_v2/trop_fsa.py#L209)).
   - Calibrate `tau_order` on a separate held-out dev set (never on the reported `Exp 2B` diagnostic set).
2. **To convert *SIGIR* / *EMNLP* / *ICLR* Weak Reject $\to$ Solid Accept:**
   - Evaluate on **real `ExcluIR`, `FollowIR`, and `MultiConIR`** against official `EXCISE` (`arXiv:2608.05497`) and `Signed MaxSim` (`arXiv:2607.05803`).
   - Replace the brittle 30-verb active-voice regex with a lightweight dependency/neural syntactic-role & morphological-negation parser that handles passive voice (`"B was acquired by A"`) and `un-/non-/dis-/in-` prefixes.
3. **Reporting guardrails:** Explicitly report `p = 0.163` (NS) vs `EXCISE` and `p = 0.337` (NS) vs `bge-reranker-v2-m3` on `ExplicitNeg`; never claim `Trop-FSA` beats `bge-reranker-v2-m3` on `NevIR` overall (`-6.51 pp, p = 8.06e-5`) or scores faster than `MaxSim` on `TREC-COVID` (warmup artifact); document the combined-pytest macOS `libomp.dylib` separation requirement.
