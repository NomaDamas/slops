# Independent Final Audit: Track 1 (`AS-IFPP`) Fixed-$k$ Theory, Scalable Marginal Trainer, & Real Amazon Baby Registry Benchmark (V2-Exp 1F)

**Auditor:** `verifier-track1-final` (Independent Read-Only Final Auditor for Track 1)  
**Targets Audited (Read-Only — Zero Code/Result Files Modified):**
- **Theory & Scalable Trainer (`#132`):** [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md), [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py), [test_v2_ifpp_theory.py](../tests/test_v2_ifpp_theory.py), [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json)
- **Amazon Baby Registry Benchmark (`#131`):** [prepare_amazon_baby.py](../scripts/prepare_amazon_baby.py), [run_v2_exp1f_amazon_baby.py](../experiments/run_v2_exp1f_amazon_baby.py), [v2_exp1f_amazon_baby.json](../results/v2_exp1f_amazon_baby.json), [v2_exp1f_amazon_baby.csv](../results/v2_exp1f_amazon_baby.csv), [manifest.json](../data/amazon_baby_registry/manifest.json)
- **Baseline Reference & Regressions:** [ifpp.py](../src/qbridge_v2/ifpp.py), [test_v2_ifpp.py](../tests/test_v2_ifpp.py), [test_v2_tropfsa.py](../tests/test_v2_tropfsa.py)

---

## 0. Executive Summary & Section-by-Section Gate Verdict

**Overall Track 1 Final Audit Gate:** **`PASS (WITH MINOR TEXTUAL ERRATA & REPORTING GUARDRAILS — ZERO FATAL FLAWS)`**

Every mathematical proof step, QPU witness recomputation, scalable marginal-trainer claim, 10-seed Ising comparison, real Amazon Baby Registry SHA-256 provenance check, train/val/test split, statistical test, and hardware circuit validation was **independently audited and recomputed from first principles**. No fabricated numbers, no test leakage, no baseline handicapping, and zero comment/docstring violations exist anywhere in the repository.

| Audit Section | Gate | Headline Independently Verified Result | Exact Issues / Mandatory Guardrails Caught |
| :--- | :---: | :--- | :--- |
| **1. No-Comments & Repo Hygiene** | **PASS** | `0` comments (`tokenize.COMMENT`) and `0` docstrings (`ast.get_docstring`) across **all 33 `.py` files** in `src/`, `scripts/`, `experiments/`, `tests/`. Zero edits to pre-existing files; `data/amazon_baby_registry/` is a clean `2.5M` (36 files). | Decide before commit whether to track `data/amazon_baby_registry/` (`2.5M`) in git or gitignore it (fully reproducible via [prepare_amazon_baby.py](../scripts/prepare_amazon_baby.py)). |
| **2. Mathematical Proof & Rigetti QPU Survival** | **PASS (2 minor text errata)** | **Master Lemma (SOS identity `2.83e-15`), Theorems 1 & 2, Corollary 1, and Proposition 3 are 100% algebraically airtight** across all signs, rank-deficient $S$, $q_i=0$, $p_{123}=0$, and $M \in \{3..8\}$. All 6 Rigetti `Cepheus-1-108Q` `(job, regime)` rows verified verbatim (`200k` independent bootstrap): **even RAW un-post-selected Job #3 violates every single-kernel unconditioned PSD-NDPP (`W_Hurwitz = 34.80x`, `R3/mean(R2) = 11.61x`, `P_boot = 1.000000`)**. | **Erratum 1:** Prop. 3 calls $L(c_1)$ *"rank-2"*; only $\operatorname{rank}(S)=2$ (`rank(L) = 6,6,8,8,12` for $M=6,7,8,9,12$).<br>**Erratum 2:** Line 255 says `8.994+` at $c_1=10^6$; exact value at $c_1=10^6$ is **`8.981982`** (`8.9943` occurs at $c_1=10^7$).<br>**Rounding:** Job #3 Post exact ceiling `9/(1+8*62/1874) = 7.1165` (`7.116`, doc writes `7.117`).<br>**Scope:** Theorems 1 & 2 exclude single-kernel PSD-NDPPs, not arbitrary convex mixtures of distinct PSD-NDPPs. |
| **3. Scalable Marginal Trainer & 10-Seed Exp 1C** | **PASS (with simulator note)** | `tests/test_v2_ifpp.py` + `tests/test_v2_ifpp_theory.py`: **`18/18 PASS`** (`25.51s`); `tests/test_v2_tropfsa.py` (separate proc): **`9/9 PASS`** (`6.19s`). AST confirms **0 $\binom{M}{k}$ calls** in target/loss/gradient; exact Cirq equivalence (`1.11e-16`), unbiased 4-pt/2-pt parameter-shift, `P(dup)=0.0`, `30–34×` triangle enrichment at $M=16,20,24$ in `5–9.5s`; verbatim reproduction of 10-seed Exp 1C beating globally-optimal Classical 2-Body Ising MLE (`KL 0.0047 vs 0.0767`, Wilcoxon `p=0.00195`). | **Clarification:** While the *loss/gradient algorithm* is strictly shot-based and $\binom{M}{k}$-free, the classical CPU shot simulator `sample_as_ifpp_shots` calls `_forward_active_probs_dicke` ($O(\binom{r}{k})$) and uses CRN seeds (not available on physical QPU). Minor pre/post-step `best_x` tracking quirk (harmless; final eval uses fresh `eval_shots`). |
| **4. Amazon Baby Registry Benchmark (V2-Exp 1F)** | **PASS (3 reporting guardrails)** | **35/35 files SHA-256 verified** from official `cgartrel` repos; confirmed `0/31,218` cross-category baskets in `apparel-diaper-feeding`; zero cherry-picking; zero train/val/test leakage; `0.0e+00` diff CSV vs JSON and `<1e-12` diff on all Wilcoxon/bootstrap p-values; `100%` `validate_circuit` PASS with `0 SWAPs` (`CirqDiff <= 1.11e-16`). Honest finding confirmed: `ising_2body` (`0.05–0.09s` CPU) wins every real category. | **Guardrail 1 (`toys` Kingston NLL paradox):** `ibm_kingston` `NLL(lap)=4.6738` beats noiseless `AS-IFPP` (`4.6826`) and `PSD-NDPP` (`4.7078`) **only via depolarizing + `+0.5` Laplace smoothing**; on raw NLL (`4.7486`), MPR (`74.59%`), AUC (`0.7989`), and Hit@1 (`36.24%`), it trails `PSD-NDPP` (`4.7078 / 74.76% / 0.7998 / 38.02%`) while beating `Sym k-DPP`.<br>**Guardrail 2 (`n=5` bootstrap):** `strollers` (`3/5` wins, Wilcoxon `p=0.3125` NS) & `toys` (`4/5` wins, `p=0.1250` NS) have anti-conservative `boot p` (`0.0222`, `0.0004`).<br>**Guardrail 3:** Disclose `M=16` `0/10` Hit@1 loss vs `PSD-NDPP` (`-1.44pp, wp=0.0078`). |
| **5. Final Track 1 Venue Verdict** | **READY FOR QUANTUM PHYSICS VENUES** | ***PRX Quantum*:** **Accept / Weak Accept–to–Accept** (major upgrade from `#114` Borderline & `#125` Weak Accept).<br>***Quantum*:** **Solid Accept**.<br>***NeurIPS*:** **Borderline Reject / Weak Reject** (wrong venue: convex Ising beats quantum on real baskets).<br>***ACM SIGIR*:** **Reject**. | Fix the 2 minor errata in [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) and apply the 3 Exp 1F reporting guardrails before drafting the *PRX Quantum* / *Quantum* manuscript. |

---

## 1. No-Comments & Repository Hygiene Audit — **PASS**

### 1.1 Exhaustive `tokenize` + `ast` Verification (All 33 Repo `.py` Files)
Scanned all **`33` Python files** across `src/`, `scripts/`, `experiments/`, and `tests/` (including all new files: [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py), [test_v2_ifpp_theory.py](../tests/test_v2_ifpp_theory.py), [prepare_amazon_baby.py](../scripts/prepare_amazon_baby.py), and [run_v2_exp1f_amazon_baby.py](../experiments/run_v2_exp1f_amazon_baby.py)):
- `tokenize.COMMENT` tokens found: **`0`**
- `ast.get_docstring` non-`None` across every `Module`, `ClassDef`, `FunctionDef`, and `AsyncFunctionDef`: **`0`**

### 1.2 `git status` & Dataset Disk Footprint Check
- `git status --short` shows **zero modifications to any previously tracked files** (`ifpp.py`, `results/v2_exp1*.json`, `trop_fsa.py`, etc. are 100% untouched). Only the 8 expected untracked paths exist:
  - `data/amazon_baby_registry/`
  - `docs/as_ifpp_fixed_k_theory.md`
  - `experiments/run_v2_exp1f_amazon_baby.py`
  - `results/v2_exp1f_amazon_baby.csv` & `results/v2_exp1f_amazon_baby.json`
  - `scripts/prepare_amazon_baby.py`
  - `src/qbridge_v2/ifpp_marginal_trainer.py`
  - `tests/test_v2_ifpp_theory.py`
- `du -sh data/amazon_baby_registry/`: **`2.5M` total** across 36 files (35 official CSV/TXT data files totaling `~1.6M`, largest raw file `1_100_100_100_apparel-diaper-feeding_regs.csv` at `428K`, plus `manifest.json` at `840K`). This is lightweight and clean for git (no large binaries), though adding `data/amazon_baby_registry/` to `.gitignore` is also a clean option since [prepare_amazon_baby.py](../scripts/prepare_amazon_baby.py) deterministically fetches and SHA-256-verifies all 35 files.

---

## 2. Mathematical Proof Hostile Audit & Rigetti QPU Survival Recomputation — **PASS (2 Minor Errata)**

### 2.1 Line-by-Line Proof Audit of [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md)

Every proposition, lemma, theorem, corollary, sign, index re-mapping, and degenerate boundary case was independently re-derived by hand and tested numerically from scratch (without importing the author's verifier):

1. **Proposition 1 (Exact $3 \times 3$ Minor Formula):** **EXACT.** Expanding $\det(S_B + A_B)$ directly confirms $\operatorname{adj}(A_B) = v_B v_B^\top$ for $v_B = (a_{23}, -a_{13}, a_{12})^\top$, all odd-degree terms in $A_B$ cancel identically, and $\det(B) = \det(S_B) + v_B^\top S_B v_B \ge 0$ for all $S_B \succeq 0$.
2. **Proposition 2 (Block-Orthogonal Invariance):** **EXACT.** Since $Q = \operatorname{diag}(Q_U, Q_V)$ commutes with $t P_U + P_V$ and preserves PSD-symmetry, $F_{\tilde{L}}(\lambda, t) = \det(\lambda I_M + (t P_U + P_V) Q^\top L Q) = F_L(\lambda, t)$ identically as a bivariate polynomial, proving invariance of every slice sum $D_{j, U, V}^{(k)}(L)$.
3. **Master Lemma (Steps 1–4):** **EXACT (100% AIRTIGHT).**
   - **Step 1:** Regularization $S_\epsilon = S + \epsilon I_M \succ 0$ handles all rank-deficient $S \succeq 0$ (including $S_{UU} = 0$, $S_{VV} = 0$, or $S = 0$) by polynomial continuity as $\epsilon \downarrow 0$. Schur complement $I_m - R^\top R \succ 0$ guarantees $\eta_v = 1 - \sum_{x=1}^n r_{xv}^2 > 0$.
   - **Step 2:** Manually verified every sign of $w^\top S_{\{v,x,y\}} w = \alpha_v a_{xy}^2 + \beta_x a_{vy}^2 + \beta_y a_{vx}^2 - 2 c_{xv} a_{xy} a_{vy} + 2 c_{yv} a_{xy} a_{vx}$ with $w = (a_{xy}, -a_{vy}, a_{vx})^\top$, the square completion in $u_x, u_y$, and the skew-symmetry sign flip $a_{yx} = -a_{xy}$ unifying the $x < y$ and $y < x$ sums into $\sum_{x=1}^n \sum_{y \ne x} \beta_y (u_x + \frac{r_y}{\sqrt{\beta_y}} a_{xy})^2$. **Independent numerical check across 1,500 random trials ($n \in \{3..7\}, m \in \{1..4\}$):** `max_step2_rel_err = 4.030e-15`.
   - **Step 3:** Since $1 - r_x^2 - r_y^2 \ge \eta_v > 0$ and $3 - 2(r_x^2 + r_y^2 + r_z^2) > 1$ for every triple, $T_\beta \Phi_{\text{sym}} \ge E_3^{\text{sym}}$ holds with zero slack gaps.
   - **Step 4:** Exact weighted-variance minimization over $u_x$, dropping $T_\beta/(T_\beta - \beta_x) > 1$, and expanding diagonal + cross terms confirm every sign of all three triple-grouped squares in the **exact algebraic SOS identity** (line 161). **Independent numerical check across 1,500 random trials:** `max_sos_rel_err = 2.833e-15`, `min_master_rel_slack = +0.861`.
4. **Theorem 1 (Fixed-$k=3$ Hurwitz Stability & $\mathcal{W}_{\text{Hurwitz}} \le 1$):** **EXACT.**
   - Checked all degenerate cubic cases for $P_{L,T,3}(t) = D_0 + D_1 t + D_2 t^2 + D_3 t^3$ with $D_i \ge 0$ and $D_1 D_2 \ge D_0 D_3$: whenever $D_1 = 0$ or $D_2 = 0$ (with $D_3 > 0$), $D_0 = 0$ is forced, so all roots stay on the imaginary axis or negative real axis ($\operatorname{Re}(t) \le 0$ without exception).
   - Checked the $\delta \downarrow 0$ boundary limit in Part 2 ($\alpha_i = \sqrt{(q_{T\setminus\{i\}} + \delta)/(q_i + \delta)}$): if $q_i = 0$ and $q_{T\setminus\{i\}} > 0$, then $\alpha_i q_i = 0$ identically and $q_{T\setminus\{i\}}/\alpha_i = O(\sqrt{\delta}) \to 0$; if $q_{T\setminus\{i\}} = 0$ and $q_i > 0$, both terms $\to 0$. Thus $q_\emptyset q_{123} \le (\sum \sqrt{q_i q_{T\setminus\{i\}}})^2$ holds unconditionally even when any subset of $q_i, q_{jk}$ is zero. (If the denominator vanishes, the inequality forces $q_\emptyset q_{123} = 0$, matching code convention `0/0 -> 0.0`.)
5. **Theorem 2 (Unconditioned PSD-NDPP $\mathcal{W}_{\text{Hurwitz}} \le 1$):** **EXACT.**
   - Confirmed $(I_M+L)+(I_M+L)^\top = 2(I_M+S) \succ 0 \implies M_0 = (I_M+L)^{-1}$ exists; $K + K^\top - 2K^\top K = 2 M_0^\top S M_0 \succeq 0$; principal submatrix $(I_3 - K_T)+(I_3 - K_T)^\top \succ 0 \implies I_3 - K_T$ is invertible with $\det(I_3 - K_T) > 0$ (all eigenvalues have $\operatorname{Re}(\lambda) > 0$, and complex pairs multiply positively); $(K^\top K)_{TT} = K_T^\top K_T + K_{T^c,T}^\top K_{T^c,T} \succeq K_T^\top K_T \implies K_T + K_T^\top - 2K_T^\top K_T \succeq 0 \implies \tilde{L}_T = K_T(I_3 - K_T)^{-1}$ is PSD-symmetric; and $e_3(B) \le e_1(B) e_2(B)$ for every $3 \times 3$ PSD-symmetric $B$.
   - **Independent check across 1,500 random & extreme-scale unconditioned trials ($M=3..8$):** `min_eig(I-K_T+h.c.) >= 1.27e-5 > 0`, `min_eig(K_T+K_T^T-2K_T^TK_T) >= -3.26e-13`, `min_eig(S_tilde) >= -5.57e-10`, `max_q_err <= 7.09e-13`, `max_W = 1.00000000`, `max_sharp9 = 8.999167` (`0` violations).
6. **Corollary 1 ($M=3,4,5$ & $M \ge 6$ Sharpened Ceilings):** **EXACT.**
   - Verified expansion of $3(A_1 + A_2 + A_3)$ and Cauchy–Schwarz $z \le (\sum \sqrt{x_i y_i})^2 \le 3\sum x_i y_i \implies R_3 / \bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$ (and trivial $R_3 = 0$ when $p_{123} = 0$).
   - **Independent check across 4,800 extreme-scale & rank-deficient fixed-$k=3$ trials ($M=3..8$, SVD/Cauchy–Binet exact, including 30%-zero-row rank-deficient $V$ and $10^{\pm 4}$ scale spreads):**
     - $M=3, 4$: `max R3/mean(R2) = 1.000000` (`<= 1.0`).
     - $M=5$: `max R3/mean(R2) = 2.996657 < 3.0`, `max (R3/mean(R2))*(1+2*p123) = 3.000000`.
     - $M=6, 7, 8$: `max D0*D3/(D1*D2) <= 0.2477`, `max W_Hurwitz <= 0.7210`, `max (R3/mean(R2))*(1+8*p123) = 8.999732 <= 9.0` (`0` violations).
   - *Minor code observation:* [ifpp_marginal_trainer.py:L111](../src/qbridge_v2/ifpp_marginal_trainer.py#L111) computes `"r3_over_mean_r2": r3 / max(1.0, r2_mean)` (conservative floor at `1.0`), whereas Corollary 1 proves the strictly stronger bound without `max(1, ·)`. On all Rigetti QPU data $\bar{R}_2 \ge 2.767 > 1$, so both formulas are numerically identical.
7. **Proposition 3 (Asymptotic Sharpness $\sup = 9$ for All $M \ge 6$):** **ALGEBRAICALLY SOUND — TWO MINOR TEXTUAL ERRATA CAUGHT.**
   - Independently verified the zero-row-sum identity $\sum_{x<y<z} (a_{xy} + a_{yz} + a_{zx})^2 = m_2 \sum_{u<v} a_{uv}^2$ for directed $m_2$-cycles ($m_2 \ge 3$), giving $D_0 D_3 / (D_1 D_2) = 1.0000000000$ and $\mathcal{W}_{\text{Hurwitz}} = 1.0000000000$ identically for all $M \in \{6, 7, 8, 9, 12\}$, with $R_3/\max(1, R_2) = 8.818189$ at $c_1 = 10^4$ and $\to 9^-$ as $c_1 \to \infty$.
   - > [!WARNING]
     > **Minor Erratum #1 ([as_ifpp_fixed_k_theory.md:L19,L246](as_ifpp_fixed_k_theory.md#L19)):** Describes $L(c_1) = \operatorname{diag}(B_1, B_2)$ as a *"rank-2 PSD-symmetric matrix"*. In fact, only its **symmetric part $S = V V^\top$ has rank 2** (`rank(S) = 2`), whereas `rank(L(c_1))` equals **`6, 6, 8, 8, 12`** for $M = 6, 7, 8, 9, 12$ (a matrix of rank 2 has every $3\times 3$ minor identically zero and cannot define a $k=3$ DPP!). Fix wording to *"symmetric-rank-2 ($\operatorname{rank}(S)=2$) block-diagonal PSD-symmetric matrix"*.
     >
     > **Minor Erratum #2 ([as_ifpp_fixed_k_theory.md:L255](as_ifpp_fixed_k_theory.md#L255)):** States *"rising monotonically to `8.994+` at $c_1 = 10^6$"*. Exact evaluation at $c_1 = 10^6$ gives **`8.981982`** ($\approx 9/(1 + 2 c_1^{-1/2})$); `8.9943` (`8.994+`) is reached at **$c_1 = 10^7$**.

### 2.2 Independent Recomputation of Rigetti `Cepheus-1-108Q` Survival Table

Directly parsed `raw_bitstring_histogram` from [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json) from scratch and ran an independent **`200,000`-resample** multinomial bootstrap (`seed = 77777`):

| Job (`rigetti.qpu.cepheus-1-108q`) | Regime | $N$ | $p_{345}$ | Exact $\frac{9}{1+8p_{345}}$ | $R_3/\max(1,R_2)$ `[200k 95% CI]` | $R_3/\bar{R}_2$ `[200k 95% CI]` | $\mathcal{W}_{\text{Hurwitz}}$ `[200k 95% CI]` | Independent 200k `P_boot` (`>9` / `>sharp` / `mean>9` / `mean>sharp` / `W>1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Job #1** (`7cz`, $\theta=0.15$) | Post `\|x\|=3` | `1,882` | `0.03613` | `6.982×` | `7.94×` `[6.93, 9.11]` | `9.78×` `[8.69, 11.08]` | `15.42×` `[10.17, 25.68]` | `0.0366` / `0.9682` / `0.9127` / **`1.000000`** / **`1.000000`** |
| **Job #2** (`7cz`, $\theta=0.20$) | Post `\|x\|=3` | `1,985` | `0.04584` | `6.585×` | `7.00×` `[6.22, 7.92]` | `8.46×` `[7.59, 9.49]` | `15.44×` `[10.70, 23.96]` | `0.0000` / `0.8529` / `0.1418` / **`1.000000`** / **`1.000000`** |
| **Job #3** (`7cz_t1t2`, $\theta=0.15$) | **Post `\|x\|=3`** | **`1,874`** | `0.03308` | **`7.116×`** | **`12.23×`** `[10.52, 14.44]` | **`15.85×`** `[13.71, 18.64]` | **`81.09×`** `[45.85, 240.17]` | **`0.999985`** / **`1.000000`** / **`1.000000`** / **`1.000000`** / **`1.000000`** |
| **Job #1** (`7cz`, $\theta=0.15$) | RAW | `3,072` | `0.03678` | `6.954×` | `3.98×` `[3.55, 4.43]` | `4.93×` `[4.51, 5.38]` | `2.55×` `[1.96, 3.33]` | `0.0000` / `0.0000` / `0.0000` / `0.0000` / **`1.000000`** |
| **Job #2** (`7cz`, $\theta=0.20$) | RAW | `3,072` | `0.04329` | `6.685×` | `3.77×` `[3.41, 4.17]` | `4.71×` `[4.33, 5.11]` | `2.86×` `[2.23, 3.69]` | `0.0000` / `0.0000` / `0.0000` / `0.0000` / **`1.000000`** |
| **Job #3** (`7cz_t1t2`, $\theta=0.15$) | **RAW** | **`2,560`** | `0.03555` | **`7.007×`** | **`8.38×`** `[7.49, 9.46]` | **`11.61×`** `[10.42, 13.02]` | **`34.80×`** `[22.62, 62.86]` | `0.1207` / **`0.999375`** / **`1.000000`** / **`1.000000`** / **`1.000000`** |

- **Exact agreement:** Every point estimate, 95% CI, and `P_boot` in [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) §4 and `#132` is **100% verified**. (One `0.001` rounding nit: exact `9/(1 + 8*(62/1874)) = 7.11646` rounds to `7.116`, whereas the doc prints `7.117` from rounded `p_345 = 0.03308`.)
- **Scope guardrail:** As honestly noted on line 284 of the theory doc, Theorems 1 & 2 rule out **every single-kernel** PSD-NDPP (unconditioned or fixed-$k=3$); an arbitrary *convex mixture* of distinct PSD-NDPPs (e.g., $\frac{1}{2}\delta_{000} + \frac{1}{2}\delta_{111}$) lies outside the single-kernel family and can exceed $\mathcal{W}_{\text{Hurwitz}} = 1$. Keep this scope explicit in the paper.

---

## 3. Scalable Marginal Trainer & 10-Seed Exp 1C Audit — **PASS**

### 3.1 Separate-Process Pytest Verification (Zero Regressions)
- `OMP_NUM_THREADS=4 nice -n 10 .venv/bin/pytest -v tests/test_v2_ifpp.py tests/test_v2_ifpp_theory.py`: **`18/18 PASS`** (`25.51s`).
- `OMP_NUM_THREADS=4 nice -n 10 .venv/bin/pytest -v tests/test_v2_tropfsa.py` (separate process, respecting the macOS `libomp.dylib` isolation rule): **`9/9 PASS`** (`6.19s`, zero regressions).

### 3.2 Architecture, AST, Shot-Sampling, & Parameter-Shift Audit ([ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py))
1. **Zero $\binom{M}{k}$ enumeration in target, loss, or gradient (AST verified):**
   - `make_scalable_triadic_baskets`, `extract_empirical_marginals_from_baskets`, `compute_marginal_matching_loss_from_shots`, and `parameter_shift_marginal_gradient_from_shots` make **zero** calls to `dicke_basis`, `combinations`, or full-subset enumeration (`suspicious_calls = []`).
   - **Transparent Simulator/Trainer Distinction:** `train_as_ifpp_marginal_matching` calls `_build_dicke_givens_maps` and `sample_as_ifpp_shots` calls `_forward_active_probs_dicke` **solely as the classical CPU shot simulator** ($O(\binom{r}{k})$ Dicke-sector statevector, `1,540` amplitudes at $M=24, k=3$). The optimization algorithm itself consumes only `(num_shots, M)` binary measurement samples and is drop-in ready for real QPU or MPS shot backends.
2. **Exact Cirq Equivalence & Duplicate Exclusion (`P(dup) = 0.0`):**
   - Verified `evaluate_hardware_native_as_ifpp_exact` vs Cirq exact statevector at $M=8, r=7, k=3$: `max_abs_diff = 1.11e-16`.
   - Verified `sample_as_ifpp_shots` (200,000 shots, including passive 50/50 duplicate-pair beam-splitter) matches exact Cirq probabilities (`TVD = 0.00402`, **`P(dup) = 0.0`**).
3. **Exactness & Unbiasedness of 4-Point / 2-Point Parameter-Shift Gradients:**
   - Analytically verified frequency spectra: Givens $(\theta, \phi)$ gates have frequencies strictly in $\{0, 1, 2\}$, so the 4-point Wierichs rule ($\pm\pi/4, \pm 3\pi/4$, $c_\pm = (2 \pm \sqrt{2})/4$) is exact; $(z, \phi_{\text{Hubbard}})$ gates have frequencies in $\{0, 1\}$, so the 2-point $\pm\pi/2$ rule is exact; and `d2 = w2 * (p2_0 - target_p2)` matches the `0.5 * sum((p2 - t2)^2)` symmetry factor exactly.
   - Independently compared `parameter_shift_marginal_gradient_from_shots` (100k shots) against exact finite differences of $\mathcal{L}_{\text{marg}}$ across all 4 parameter types: `exact_fd = +3.6105 vs +3.6238`, `+1.3726 vs +1.3756`, `-0.0970 vs -0.0966`, `+0.00136 vs +0.00131` (exact unbiased match within Monte Carlo error).
   - *Two minor implementation notes:* (i) Common Random Numbers (`crn`) across shifted evaluations is unbiased on a classical simulator, whereas real QPU shots are independent (higher variance); (ii) in [ifpp_marginal_trainer.py:L885-L895](../src/qbridge_v2/ifpp_marginal_trainer.py#L885-L895), `best_x` is copied post-Adam-step using pre-step `cur_loss` (harmless because final metrics are evaluated on fresh `eval_shots = 16,384` at `best_x`).
4. **Independent Reproduction of Table 5.1 ($M=16, 20, 24$):**
   - **SPSA (400 steps, 4,096 shots):** $M=16$: `1.7002 -> 0.2266` (`7.5×`, tri enrichment `32.4×`, `R3=2.60×`, `P(dup)=0.0`, `4.97s`); $M=20$: `1.1108 -> 0.3308` (`3.4×`, `30.0×` enrichment, `R3=1.69×`, `P(dup)=0.0`, `5.36s`); $M=24$: `0.9253 -> 0.4038` (`2.3×`, `33.8×` enrichment, `R3=1.63×`, `P(dup)=0.0`, `9.46s`).
   - **Param-Shift (80 steps, batch 36):** $M=16$: `1.7002 -> 0.3628` (`4.7×`, `21.6×` enrichment, `P(dup)=0.0`, `9.55s`); $M=20$: `1.1108 -> 0.4179` (`2.7×`, `19.0×` enrichment, `P(dup)=0.0`, `11.64s`).

### 3.3 Enhanced 10-Seed Exp 1C Comparison & Ising Fairness Audit
- **Fairness check (`classical_2body_ising_mle` vs `as_ifpp_exact` at $M=8, k=3$):**
  - Both receive exact `instance.duplicate_pairs` veto (`enforce_duplicate_veto=True` for Ising; active subspace $r=7$ for `AS-IFPP`) and train on exact `instance.target_probs` by KL minimization (`L-BFGS-B`).
  - `classical_2body_ising_mle` optimizes over **all 36** unary + all-to-all pairwise Ising sufficient statistics; independently verified `l2=1e-8` vs `l2=0.0` KL differs by **`1.91e-13`** (`0.08219272` on seed 0), proving it hits the **exact global convex optimum** of the entire classical 2-body exponential family.
  - `as_ifpp_exact` uses **62 raw / 55 active parameters** (only **6** nearest-neighbor 2-body Hubbard phases + Gaussian FLO, **0** 3-body `CCZ` gates) — zero unfair advantage or hidden 3-body gate!
- **Verbatim 10-Seed Reproduction (Exact 4-Decimal Match to Table 5.2 & `#132`):**
  - `symmetric_kdpp`: `KL = 0.8879 ± 0.0432`, `TVD = 0.5914 ± 0.0307`, `R3 = 0.97×`, `cov@8 = 0.5105`, `P(dup) = 1.08e-5`.
  - `gartrell_psd_ndpp`: `KL = 0.3303 ± 0.0250`, `TVD = 0.3140 ± 0.0301`, `R3 = 2.09×`, `cov@8 = 0.7429`, `P(dup) = 9.58e-9`.
  - `classical_2body_ising_mle`: `KL = 0.0767 ± 0.0073`, `TVD = 0.0653 ± 0.0053`, `R3 = 3.87×`, `cov@8 = 0.8884`, `P(dup) = 0.0`.
  - **`as_ifpp_exact`**: **`KL = 0.0047 ± 0.0072`**, **`TVD = 0.0162 ± 0.0174`**, `R3 = 3.99×`, `cov@8 = 0.8953`, `P(dup) = 0.0`.
  - **Paired tests (`n=10`):** vs `gartrell_psd_ndpp` (`KL wp = 0.00195, tp = 1.94e-11`; `TVD wp = 0.00195, tp = 3.52e-10`); vs `classical_2body_ising_mle` (`KL wp = 0.00195, tp = 1.86e-8`; `TVD wp = 0.00391, tp = 3.12e-5`).

---

## 4. Real Amazon Baby Registry Benchmark Audit (V2-Exp 1F) — **PASS (3 Guardrails)**

### 4.1 Data Provenance, Authentic Data Forensics, & Zero Cherry-Picking
- **SHA-256 & File Integrity:** Independently hashed all **`35/35`** files listed in [manifest.json](../data/amazon_baby_registry/manifest.json) downloaded from official `cgartrel/LowRankDPP.jl` and `cgartrel/scalable-nonsymmetric-DPPs`: **`missing = 0`, `size_mismatches = 0`, `sha_mismatches = 0`**. Authentic product strings (e.g., Britax/BOB/UPPAbaby strollers, Pampers/OsoCozy diapers, Fisher-Price/Lamaze toys, plus genuine legacy non-UTF-8 bytes in `feeding_item_names.txt`) confirm 100% authentic real data.
- **`apparel-diaper-feeding` Cross-Category Check:** Independently verified **`0 / 31,218`** baskets contain items from more than one category block (`1..100` / `101..200` / `201..300`), fully validating the decision to benchmark authentic single categories.
- **Deterministic Category Selection (Zero Cherry-Picking):** Independently re-parsed all 17 single categories from raw CSVs and verified exact agreement with the pre-registered rules:
  - **Primary Top-5 (`M=12` induced $k=3$ count):** `feeding` (`972, Z0=0, R3/R2=0.99`), `diaper` (`785, Z0=1, R3/R2=1.70`), `bedding` (`747, Z0=0, R3/R2=1.07`), `health` (`612, Z0=0, R3/R2=1.30`), `toys` (`534, Z0=0, R3/R2=0.99`) — strictly above #6 `apparel` (`507`) and #7 `gear` (`447`).
  - **Scaling Top-2 (`M=16`):** `feeding` (`1,248, R3/R2=1.84`), `diaper` (`1,008, Z0=3, R3/R2=2.06`) — strictly above #3 `bedding` (`911`).
  - **High-Exclusivity Diagnostic (`#1` by `Z0` with $n \ge 100$):** `strollers` (`147, Z0=23, R3/R2=3.77` at $M=12$ / `4.52` at $M=16$) — strictly above #2 `carseats` (`159, Z0=13`).
  - Confirmed **zero** real categories exceed the `9.0×` PSD-NDPP ceiling (global max across all 17 categories is `3.77×` at $M=12$, `4.52×` at $M=16$).

### 4.2 Zero Leakage, Evaluation Parity, & Fairness Audit ([run_v2_exp1f_amazon_baby.py](../experiments/run_v2_exp1f_amazon_baby.py))
- **Zero Train/Val/Test Leakage:** Verified `stratified_split_indices` creates disjoint 70/15/15 splits (`feeding` `678/145/149`, `diaper` `551/120/114`, `bedding` `523/114/110`, `health` `429/91/92`, `toys` `375/78/81`, `strollers` `103/21/23`). All hyperparameters — including `p_ind_train` (shared identically across `Sym k-DPP`, `PSD-NDPP`, `AS-IFPP`), `warm_v` for `PSD-NDPP`, `ising_hp` for `Boltz-2+3B`, and `toys` hardware selection (`val_nll` gain vs `PSD-NDPP`: `toys +0.0453` > `diaper +0.0391` > `health -0.0006` > `bedding -0.0016` > `feeding -0.0180`) — are selected **strictly on validation NLL**, with test evaluated once.
- **Exact Evaluation Metric Parity:** All 6 models pass through identical `evaluate_recsys_metrics`: unbiased random-tie-breaking `MPR`, `Hit@1`, `Hit@3`, and deterministic full-support `basket_auc` (percentile rank over all $\binom{M}{k}$ subsets; note this is deterministic full-support subset AUC rather than single-negative-sample ROC-AUC — cleaner and zero-variance, just define explicitly in the paper).
- **Parameter & Budget Fairness:** At $M=12$: `independent_k` (`12` params, convex), `ising_2body` (`78` params, convex, 40-pt grid), `boltzmann_2_3body` (`298` params, convex, 30-pt grid), `symmetric_kdpp` (`144` raw / `78` dof, 10 configs $\times$ 3 restarts, `max_iter=250`), `gartrell_psd_ndpp` (`288` raw / `210` dof, 10 configs $\times$ 3 restarts, `max_iter=250`), `as_ifpp_exact` (`111` or `156` circuit params, 10 configs $\times$ 3 restarts at $M=12$, 8 configs at $M=16$, `max_iter=250`). Note that `as_ifpp_exact` relies on target smoothing $\eta \in [0.05, 0.45]$ on `40/40` splits (`0.0` not in grid to prevent zero-probability NLL blow-up), whereas `PSD-NDPP` chose $\eta=0.0$ on `31/35` primary+scaling splits via Frobenius penalty.

### 4.3 Verbatim Numerical Recomputation (`0.0e+00` Diff) & Mandatory Guardrails
Independently recomputed all `252` rows of [v2_exp1f_amazon_baby.csv](../results/v2_exp1f_amazon_baby.csv) against [v2_exp1f_amazon_baby.json](../results/v2_exp1f_amazon_baby.json) and board post `#131`:
- **CSV vs. JSON pooled & per-category means:** **`max_abs_diff = 0.0e+00`** across all 3 blocks (`primary_top5_m12_k3` $n=25$, `ecosystem_diagnostic_m12_k3` $n=5$, `scaling_top2_m16_k3` $n=10$).
- **Wilcoxon & bootstrap p-values:** Exact match (`< 1e-12`) across all 60 paired comparisons.
- **Live Hardware `validate_circuit` & `0 SWAPs`:** Independently validated `M=12` 1D-snake compilation on live `willow_pink` (`validate_circuit` PASS, `0 SWAPs`, depth `118`) and `ibm_kingston` (`0 SWAPs`, depth `111`, realistic `HeronR2NoiseModel`: `p_cz=p_rzz=0.00203`, `p_1q=0.00025`, `p_ro=0.01`, `T1=250µs`, `T2=150µs`). Max `CirqDiff` across all 6 saved hardware runs is `1.11e-16`.

> [!WARNING]
> **Three Mandatory Reporting Guardrails Caught on V2-Exp 1F (`#131`):**
> 1. **Do NOT Overclaim `ibm_kingston` Beating `PSD-NDPP` on `toys`:** On `toys` (5-seed mean), `ibm_kingston` achieves `NLL(lap) = 4.6738`, which is actually *lower* (better) than **noiseless `as_ifpp_exact` (`4.6826`)** and `PSD-NDPP` (`4.7078`). This occurs strictly because depolarizing noise + `+0.5` Laplace pseudocounts over 220 subsets smooth overconfident low probabilities! On **raw unsmoothed shots** (`NLL = 4.7486` vs `4.7078`), **MPR** (`74.59%` vs `74.76%`), **AUC** (`0.7989` vs `0.7998`), and **Hit@1** (`36.24%` vs `38.02%`), noisy `ibm_kingston` **trails `PSD-NDPP` slightly** (while cleanly beating `Sym k-DPP`: `4.7869 / 72.67% / 0.7719 / 29.38%` across all metrics, and preserving MPR within `-0.07pp` of noiseless `AS-IFPP`!). Report both raw and Laplace-smoothed NLL and never frame Laplace-smoothed noise regularization as a quantum noise advantage over `PSD-NDPP`.
> 2. **Anti-Conservative `n=5` Bootstrap p-Values & Within-Category Split Correlation:** On `strollers` ($n=5$), `as_ifpp_exact` wins only **`3/5`** splits on NLL (`3.3670` vs `3.5607`, exact Wilcoxon **`p = 0.3125` NS**; `MPR wp = 0.4375` NS) yet `boot p = 0.0222`; on `toys` ($n=5$), it wins `4/5` on NLL (Wilcoxon **`p = 0.1250` NS**; `MPR -0.10pp`, `Hit@1 -1.48pp`) yet `boot p = 0.0004`. Always pair bootstrap p-values with exact Wilcoxon p-values and disclose that repeated 70/15/15 splits within a category are correlated (Nadeau–Bengio caveat).
> 3. **Disclose the `M=16` Hit@1 Loss vs `PSD-NDPP`:** At $M=16$ ($n=10$), `as_ifpp_exact` ties `PSD-NDPP` on NLL (`-0.0261, wp=0.322`) and MPR (`-0.75pp, wp=0.322`), but loses **`0/10` on Hit@1 (`-1.44pp, wp = 0.0078`)**.

---

## 5. Final Publication-Grade Venue Verdict for Track 1 (`AS-IFPP`)

Combining all verified Track 1 evidence — **V2-Exp 1A–1D** (exact theoretical separation, noisy Willow/Heron sims, magic-rank crossover frontier), **V2-Exp 1E** (real physical 108Q `Rigetti Cepheus-1-108Q` QPU execution), **Proved Fixed-$k=3$ & Unconditioned Theorems** (`Master Lemma` SOS proof, `W_Hurwitz <= 1`, `9/(1+8 p_123)`, sharp $\sup=9$ for all $M \ge 6$, upgrading even RAW un-post-selected Rigetti QPU shots to `P_boot = 1.0000` separation), **Scalable Shot-Based Marginal Trainer** ($M=16, 20, 24$, `P(dup)=0.0`, 10-seed Exp 1C `16.3×` KL win over globally-optimal Classical 2-Body Ising MLE at `p = 0.00195`), and **V2-Exp 1F** (honest real Amazon Baby Registry benchmark showing real baskets are 2-body dominated where convex `ising_2body` wins every category):

| Target Venue | Final Verdict | Unfiltered Referee Rationale |
| :--- | :---: | :--- |
| ***PRX Quantum*** | **Accept / Weak Accept–to–Accept** *(upgraded from Borderline `#114` & Weak Accept `#125`)* | **All 4 major blockers from `#114`/`#125` are now closed.** The paper has a genuine, publication-worthy algebraic theorem (Master Lemma SOS + fixed-$k=3$ & unconditioned Hurwitz stability), real physical QPU separation on **both** post-selected AND raw shots, a working shot-based marginal trainer scaling to $M=24$, a 10-seed win over globally optimal 2-body classical Ising on triadic catalogs, AND rare scientific maturity in showing honestly on real Amazon Baby Registry data where classical 2-body Ising suffices. Only minor polish remains (fix the 2 text errata in §2.1, apply §4.3 reporting guardrails, and—if QPU credits permit—add a pinned-qubit replication of Rigetti Job #3). |
| ***Quantum*** | **Solid Accept** | Ideal venue fit: mathematically clean, fully reproducible open-source code, rigorous NISQ hardware validation, and zero quantum hype. |
| ***NeurIPS*** | **Borderline Reject / Weak Reject** | Wrong venue for main empirical track: real Amazon Baby Registry confirms convex 2-body Ising (`0.05–0.09s` CPU) beats `AS-IFPP` on `25/25` primary splits and `10/10` $M=16$ splits, and real baskets stay well below the `9×` triadic barrier (`max 4.52×`). Only viable at a *NeurIPS* Quantum-ML workshop or pure theory track, not main ML RecSys. |
| ***ACM SIGIR*** | **Reject** | Zero practical search/recommendation deployment advantage over sub-100ms convex classical models at $M \le 16$. |

### Checklist of Minimal Polish Items Before Manuscript Freeze
1. In [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md): change *"rank-2 PSD-symmetric matrix"* to *"symmetric-rank-2 ($\operatorname{rank}(S)=2$) PSD-symmetric matrix"* (lines 19, 246), fix `8.994+` at $c_1=10^6$ $\to$ `8.982` at $c_1=10^6$ / `8.994+` at $c_1=10^7$ (line 255), and update rounded `7.117` $\to$ `7.116` (line 272).
2. In manuscript reporting of V2-Exp 1F: explicitly apply all three §4.3 guardrails (clarify `ibm_kingston` `toys` Laplace-NLL regularization effect vs raw NLL/MPR/AUC/Hit@1; report exact Wilcoxon alongside `n=5` bootstrap p-values; report `M=16` Hit@1 vs `PSD-NDPP`).
3. In manuscript reporting of V2-Exp 1E & marginal trainer: explicitly state single-kernel PSD-NDPP scope (vs convex mixtures) and distinguish shot-based $\binom{M}{k}$-free optimization from the classical $O(\binom{r}{k})$ Dicke shot simulator.
