# Hostile Mathematical Novelty Prosecution: Track 1 (`AS-IFPP`) PSD-NDPP & Fixed-$k$ Hurwitz Theory

**Prosecutor:** `prosecutor-math-ndpp` (Hostile Peer-Review Prosecutor: *PRX Quantum*, *Quantum*, *Annals of Applied Probability*, *STOC/FOCS*, *NeurIPS*)  
**Mandate:** Zero hype, zero self-defense, citation-backed prior-art destruction of EVERY mathematical novelty claim in [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) and [ifpp.py](../src/qbridge_v2/ifpp.py) (with cross-check against [audit_v2_final_prosecution.md](audit_v2_final_prosecution.md) and [audit_v2_exp1f_and_theory.md](audit_v2_exp1f_and_theory.md)).  
**Verification Standard:** Every primary prior-art claim below was verified directly against verbatim arXiv LaTeX sources (`arXiv:2102.02708`, `arXiv:2102.05347`, `arXiv:2406.03360`, `arXiv:1905.12962`, `arXiv:math/0202034`, `arXiv:0911.3569`, `arXiv:0809.3087`, `arXiv:2201.08417`, `arXiv:1811.00465`, `arXiv:2411.00611`) and independent numerical/algebraic checks.

---

## 0. Executive Verdict (Zero Sugarcoating)

> [!CAUTION]
> **THE CORE MATHEMATICAL NOVELTY CLAIM OF [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) DOES NOT SURVIVE HOSTILE PEER REVIEW AS WRITTEN.**
>
> **Roughly 75–80% of the mathematical core is ALREADY KNOWN or an immediate 3-line corollary of a 2021 STOC paper that the draft completely missed** — **Alimohammadi, Anari, Shiragur, & Vuong (STOC 2021, `arXiv:2102.02708`)** — combined with **Poinas (*EJP* 2026, `arXiv:2406.03360`)**, **Borcea–Brändén–Liggett (*JAMS* 2009)**, **Routh–Hurwitz (1877/1895)**, and **Ostrowski–Taussky (1951)**.
>
> Only **~20–25%** is literally unprinted — and half of that (the 2-page $k=3$ Master Lemma SOS proof) is **completely unnecessary** for proving Theorem 1, because AASV (2021) proves **not only Theorem 1 ($k=3$), but also the draft's entire §3 "Open Conjecture for $k \ge 4$" for ALL $1 \le k \le M$ and ALL subsets $T \subseteq [M]$ in 3 lines!**

### Three Fatal Prosecution Bombshells

1. **BOMBSHELL #1 — Theorem 1 (Fixed-$k=3$ Hurwitz Stability) AND the §3 "$k \ge 4$ Open Conjecture" Are BOTH Immediate 3-Line Corollaries of Alimohammadi–Anari–Shiragur–Vuong (STOC 2021, `arXiv:2102.02708`, Never Cited Anywhere in the Repo!):**
   - `grep` confirms `Alimohammadi`, `2102.02708`, and `sector-stable` appear **zero times** anywhere in `docs/`.
   - Yet **AASV (STOC 2021, Section 5, `Corollary cor:p0Constrained`)** ALREADY proved that for every real $L$ with $L + L^\top \succeq 0$ and **every** $1 \le k \le M$, the fixed-$k$ generating polynomial $f_k^*(z_1, \dots, z_M) = \sum_{|S|=k} \det(L_S) z^S$ is **$\Gamma_{1/2}$-sector-stable** (no zeros when $|\arg(z_i)| < \pi/4$ for all $i$).
   - Factoring any right-half-plane complex number $t \in \Gamma_1$ ($\operatorname{Re}(t) > 0$, $|\arg(t)| < \pi/2$) as $t = u/v$ with $u = t^{1/2} \in \Gamma_{1/2}$ and $v = t^{-1/2} \in \Gamma_{1/2}$ — literally the exact $x/y \in \Gamma_1$ trick already used in AASV's own `Lemma lem:hom`! — immediately yields in **3 lines**:
     $$f_k^*(\alpha_T u, \alpha_{T^c} v) = v^k P_{L, T, k, \alpha}(t) \neq 0 \qquad \forall\, \operatorname{Re}(t) > 0$$
     for **EVERY $M$, EVERY $1 \le k \le M$, EVERY $T \subseteq [M]$, and EVERY $\alpha \in \mathbb{R}_{>0}^M$!**
   - Consequently: (i) the 2-page $k=3$ Master Lemma + SOS proof of Theorem 1 is completely bypassed by a 3-line citation of a 5-year-old STOC paper; (ii) the §3 *"Open Conjecture for $k \ge 4$"* is **not open at all** — it was already implied by AASV (2021); and (iii) $\mathcal{W}_{\text{Hurwitz}}(P_k) \le 1$ and $R_3 / \bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$ hold for **ALL $k \ge 3$**, not just $k = 3$! Submitting the current draft claiming a "novel fixed-$k=3$ Hurwitz proof" and an "open $k \ge 4$ conjecture" without citing AASV (2021) invites an **instant, humiliating rejection** from any referee in stable polynomials, combinatorics, TCS, or probability.

2. **BOMBSHELL #2 — Theorem 2 (Unconditioned PSD-NDPP Marginalization & $\mathcal{W}_{\text{Hurwitz}} \le 1$) Is 95% Classical / Already Published in AASV (2021) and Poinas (2024/2026):**
   - `K + K^T - 2K^T K >= 0` is literally $I - M^\top M \succeq 0 \iff \|M\|_2 \le 1$ for the Cayley transform / parity kernel $M = I - 2K = (I - L)(I + L)^{-1}$, which is **classical operator & passive $n$-port network theory** (von Neumann 1929; Belevitch 1968; Anderson & Vongpanitlerd 1973; Zhang 2005 *The Schur Complement*) AND **explicitly published for nonsymmetric DPPs by Arnaud Poinas (`arXiv:2406.03360`, *Electronic Journal of Probability* 2026, Propositions 1.5(a), 2.4, and 3.1)**!
   - Multivariate Hurwitz stability ($\Gamma_1$-stability) of $\det(I + Z L)$ for real $L + L^\top \succeq 0$ is **explicitly proved in AASV (STOC 2021, Section 2, `Lemma lemma:p0MatrixHurwitz` + Section 5, `Prop. prop:ssProperties`)** via **Borcea–Brändén–Liggett (*JAMS* 2009, Prop. 3.2)**.
   - $e_3(B) \le e_1(B) e_2(B)$ for $3 \times 3$ real accretive $B$ is a **1-line 19th-century corollary** of **Lyapunov (1892) / Bendixson (1902)** ($\operatorname{Re}(\lambda(B)) \ge 0$) + **Routh (1877) / Hurwitz (1895)** ($a_1 a_2 \ge a_0 a_3$).

3. **BOMBSHELL #3 — The Rigetti QPU Witness (`Dual-Rail GHZ`, $\mathcal{W}_{\text{Hurwitz}} = 81\times$, `12.23×`) Is Trivialized by Both a 1-Bit Classical Coin Flip AND a Classical 2-Body Ising Model (`KL = 4.4e-8` Ideal, `KL = 0.00199` on Real QPU Shots!):**
   - For a trivial 3-spin **classical 2-body ferromagnetic Ising model** $P(x) \propto \exp(h\sum x_i + J\sum_{i<j} x_i x_j)$, we derive the exact closed-form identity:
     $$\mathcal{W}_{\text{Hurwitz}}(\text{Ising}_{2\text{-body}}) = \frac{e^{2J}}{9},$$
     which violates $\mathcal{W}_{\text{Hurwitz}} \le 1$ for **every** $J > \ln 3 \approx 1.0986$, and hits `R3/max(1,R2) = 25.62×`, `W_Hurwitz = 2,447×` at $J = 5.0$ (and `21.44× / 244.7×` with exact `P(dup) = 0.0` at fixed-$k=3, M=7$).
   - A trivial 2-component classical mixture $(1-\epsilon)\delta_{\{0,1,2\}} + \epsilon\delta_{\{3,4,5\}}$ hits **`W_Hurwitz = +∞`** and **`R3/R2 = 1/ε → +∞`**.
   - **Kill-shot on `Exp 1B / 1E` (`Dual-Rail GHZ`):** The ideal noiseless `build_dual_rail_ghz_as_ifpp(theta=0.15)` circuit outputs **only 3 bitstrings**: $\{0,1,2\}$ (`0.48883`), $\{1,2,6\}$ (`0.48883`), $\{3,4,5\}$ (`0.02233`). A **purely classical 2-body Ising model** (0 quantum gates, 0 three-body couplings!) reproduces the ideal Dual-Rail GHZ distribution to **`KL = 4.40e-08`, `TVD = 4.17e-06`**, and fits the **actual noisy physical Rigetti `Cepheus-1-108Q` Job #3 shots** to **`KL = 0.00199`, `TVD = 0.00384`** (`11.99× / 15.55× / 67.35×` vs QPU's `12.23× / 15.85× / 81.09×`) post-selected and **`KL = 0.0437`, `TVD = 0.0497`** raw!
   - Thus, violating $\mathcal{W}_{\text{Hurwitz}} \le 1$ or `9×` on a physical QPU proves **NOTHING** about quantum-vs-classical expressivity, **NOTHING** about 3-body-vs-2-body interactions, and **NOTHING** about quantum advantage — it only proves that the QPU did not output a single-kernel PSD-NDPP (a property shared with a biased coin flip and a 3-spin classical magnet!).

### Unfiltered Peer-Review Survival Table

| Target Venue | As Currently Written (`as_ifpp_fixed_k_theory.md`) | After Honest Reframing (Citing AASV 2021 + Poinas 2026, Dropping Redundant Proof & Overclaims) |
| :--- | :---: | :---: |
| ***Annals of Applied Probability*** | **Strong Reject (Desk-Reject Risk)** | **Strong Reject** *(3-line corollary of AASV 2021 + 10-line Cauchy–Schwarz is far below AAP novelty bar)* |
| ***PRX Quantum*** | **Reject** *(missed 2021 STOC scoop + Dual-Rail GHZ = 2-body Ising kills quantum witness framing)* | **Weak Reject / Borderline** *(prior auditor `verifier-track1-final`'s "Accept" verdict suffered severe grade inflation / missed-prior-art blindness; requires genuine QPU separation beyond classical 2-body models or real-data win)* |
| ***Quantum*** | **Reject** *(missed AASV 2021 scoop + false "Open Conjecture")* | **Borderline / Weak Reject** *(salvageable only if radically scoped down to a structural study of interacting-fermion vs determinantal point processes with honest Ising framing, or redirected to PRA / Quantum Machine Intelligence)* |

---

## 1. Claim-by-Claim Prior-Art Destruction Matrix

| Claim in [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) / [ifpp.py](../src/qbridge_v2/ifpp.py) | Status | Exact Prior Art & Verbatim Citations | Honest Novelty Rating |
| :--- | :---: | :--- | :---: |
| **Prop. 1:** $\det(S_B + A_B) = \det(S_B) + v_B^\top S_B v_B \ge 0$ ($3 \times 3$) | **100% Classical** | Ostrowski & Taussky (*Indag. Math.* 1951); Gartrell et al. (*NeurIPS* 2019, `arXiv:1905.12962`, Lemma 1); Johnson–Smith–Tsatsomeros (*Matrix Positivity*, CUP 2020, Prop. 4.5.2). | **0%** |
| **Original `ifpp.py` Thm. 1:** $R_3 \le 1 + 8\delta^3 + 3(1+2\delta)\epsilon$ | **Elementary / Superseded** | 4-line triangle inequality on Prop. 1; strictly dominated by Corollary 1 ($9/(1+8p_{123})$). | **~5%** |
| **Prop. 2:** Block-orthogonal invariance of $D_{j,U,V}^{(k)}(L)$ | **100% Classical** | Similarity invariance of $\det(\lambda I + (tP_U + P_V)L)$. Textbook linear algebra. | **0%** |
| **Thm. 2 (Part A):** $K + K^\top - 2K^\top K \succeq 0 \implies \tilde{L}_T = K_T(I-K_T)^{-1}$ is PSD-symmetric | **100% Already Published** | **Classical:** Cayley transform $M = I - 2K = (I-L)(I+L)^{-1}$ maps accretive matrices to contractions ($\|M\|_2 \le 1$, von Neumann 1929; Belevitch 1968; Anderson & Vongpanitlerd 1973; Zhang 2005 *Schur Complement*).<br>**Explicitly in NDPP literature:** **Poinas (`arXiv:2406.03360`, *EJP* 2026)**, Prop. 1.5(a) (marginal submatrix $K_T$), Prop. 2.4 ($\|M\|_2 \le 1 \iff \langle Kx, (I-K)x\rangle = \frac{1}{4}(\|x\|^2 - \|Mx\|^2) \ge 0$), Prop. 3.1 (Cayley transform $L = (I-M)(I+M)^{-1}$). | **0%** |
| **Thm. 2 (Part B):** Multivariate Hurwitz stability of $\det(I + ZL)$ for $L + L^\top \succeq 0$ | **100% Already Published** | **Alimohammadi, Anari, Shiragur, & Vuong (*STOC* 2021, `arXiv:2102.02708`, Section 2 `Lemma lemma:p0MatrixHurwitz` + Section 5 `Prop. prop:ssProperties`)**, proved in 6 lines from **Borcea, Brändén, & Liggett (*JAMS* 2009, Prop. 3.2)**; roots in passive RLC+gyrator networks (Brune 1931; Bott–Duffin 1949; Duffin 1955; Ozaki–Kasami 1960; Choe–Oxley–Sokal–Wagner 2004, `arXiv:math/0202034`). | **0%** |
| **Thm. 2 (Part C):** $e_3(B) \le e_1(B) e_2(B)$ for $3 \times 3$ accretive $B$ | **100% Classical (19th c.)** | **Lyapunov (1892) / Bendixson (1902)** ($\operatorname{Re}(\lambda(B)) \ge 0$) + **Routh (1877) / Hurwitz (1895)** ($a_1 a_2 \ge a_0 a_3$ for cubic Hurwitz polynomials). | **0%** |
| **Thm. 2 (Part D):** $\mathcal{W}_{\text{Hurwitz}}(P_{\text{uncond}}) \le 1$ | **2-Line Corollary of Prior Art** | Direct specialization $z_i = \alpha_i t$ of AASV (2021) `lemma:p0MatrixHurwitz` + 1877 Routh–Hurwitz + AM-GM/Cauchy–Schwarz minimization over $\alpha_i > 0$. Explicit 8-probability witness formula was not previously printed in NDPP papers. | **~15%** *(packaging only)* |
| **Thm. 1 (Fixed-$k=3$):** $D_1 D_2 \ge D_0 D_3$ and $\mathcal{W}_{\text{Hurwitz}}(P_3) \le 1$ | **SCOOPED / 3-Line Corollary of AASV (2021)** | **Alimohammadi, Anari, Shiragur, & Vuong (*STOC* 2021, `arXiv:2102.02708`, Section 5 `Corollary cor:p0Constrained` + `Lemma lem:hom`)** proves $f_k^*(z)$ is $\Gamma_{1/2}$-stable for **ALL $k$**; setting $z_T = \alpha_T t^{1/2}, z_{T^c} = \alpha_{T^c} t^{-1/2}$ immediately yields Hurwitz stability of $P_{L,T,k,\alpha}(t)$ in **3 lines**! | **~5%** *(redundant specialization)* |
| **§3 "Open Conjecture ($k \ge 4$)":** $P_{L,T,k}(t)$ Hurwitz-stable for all $k, T$ | **ALREADY SOLVED IN 3 LINES BY AASV (2021)!** | Exact same 3-line deduction from AASV (2021) `Corollary cor:p0Constrained` proves Hurwitz stability of $P_{L,T,k,\alpha}(t)$ for **ALL $1 \le k \le M$ and ALL $T \subseteq [M]$** (and for block-diagonal $L = \operatorname{diag}(B_1, B_2)$, it is also **Garloff & Wagner, *JMAA* 1996**, Hadamard products of Hurwitz polynomials). Calling this an "open conjecture" is a **major literature miss**. | **0%** *(negative credit in review)* |
| **Master Lemma:** $\operatorname{tr}(S_{UU}) D_{2,U,V} \ge \operatorname{tr}(S_{VV}) D_{3,U}$ + SOS identity | **Genuinely Unprinted, But Obsolete for Thm. 1** | No exact match found in *Matrix Positivity* (Johnson–Smith–Tsatsomeros 2020), Ostrowski–Taussky (1951), Carlson (1967), Fan (1975), Holtz–Tyaglov (2012), Lin (2013–2015), or NDPP literature. Does NOT follow from AASV (2021) (mixes $k=1$ traces with $k=3$ minors). However, completely unneeded once AASV (2021) is cited. | **~100% unprinted, ~20% significance** *(minor LAA note)* |
| **Corollary 1 & Prop. 3:** $R_3 / \bar{R}_2 \le \frac{9}{1+8p_{123}} < 9$, small-$M$ bounds ($\le 1, < 3$), and $\sup = 9$ sharpness ($M \ge 6$) | **Genuinely Unprinted in NDPP Literature** | Confirmed absent from Gartrell (2019, 2021), Brunel (2018), AASV (2021), Anari–Vuong (2021), Han (2022a, 2022b), Poinas (2024/2026), Bardenet et al. (2024), BBL (2009), Lyons (2003), Pemantle (2000), Kulesza–Taskar (2012). Elementary 10-line Cauchy–Schwarz corollary of $\mathcal{W}_{\text{Hurwitz}} \le 1$ + neat cycle sharpness construction; via AASV (2021) extends immediately to **all $k \ge 3$**. | **~100% unprinted, ~35% significance** *(useful NDPP bound)* |

---

## 2. Detailed Prosecution of Claim Group 1: Unconditioned PSD-NDPP Hurwitz Stability (Theorem 2)

### 2.1 Why Theorem 2's Proof Reinvented Two Classical Results Already in the NDPP Literature

In [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md#L186-L209), Theorem 2 proves $\mathcal{W}_{\text{Hurwitz}}(P_{\text{uncond}}) \le 1$ in three steps:
1. Show $K + K^\top - 2K^\top K = 2 M_0^\top S M_0 \succeq 0$ for $K = L(I + L)^{-1}$, restrict to $K_T$, deduce $K_T + K_T^\top - 2K_T^\top K_T \succeq 0$, and invert to get a PSD-symmetric $3 \times 3$ kernel $\tilde{L}_T = K_T(I_3 - K_T)^{-1}$.
2. Orthogonally diagonalize $\tilde{S}_T$ to prove $e_3(B) \le e_1(B) e_2(B)$ for any $3 \times 3$ PSD-symmetric $B$.
3. Apply diagonal congruence $\Delta(\alpha) \tilde{L}_T \Delta(\alpha)$ and minimize over $\alpha_1, \alpha_2, \alpha_3 > 0$.

**Every single step is already classical or explicitly printed in the NDPP literature:**

1. **Step 1 is literally the Cayley Transform / Contraction Characterization — Already in Poinas (*EJP* 2026, `arXiv:2406.03360`) & Classical Passive Network Theory:**
   - Let $M := I_M - 2K = (I_M - L)(I_M + L)^{-1}$ be the **Cayley transform** of $L$ (in electrical engineering, the **scattering matrix** of a passive $M$-port network with impedance/admittance matrix $L = S + A$, where $S \succeq 0$ are resistors and $A = -A^\top$ are Tellegen gyrators; **Belevitch 1968**, **Anderson & Vongpanitlerd 1973**).
   - Observe the trivial identity:
     $$I_M - M^\top M = I_M - (I_M - 2K^\top)(I_M - 2K) = 2\bigl(K + K^\top - 2K^\top K\bigr).$$
     Thus $K + K^\top - 2K^\top K \succeq 0 \iff \|M\|_2 \le 1$ ($M$ is a contraction)!
   - **Verbatim hit in Poinas (`arXiv:2406.03360`, *Electronic Journal of Probability*, 2026):**
     - **Proposition 3.1 (`prop: Cayley`):** Defines the *parity kernel* $M = I_n - 2K$ and states verbatim: *"Then $L$ is the Cayley transform of $M$: $L = (I_n - M)(I_n + M)^{-1}$."*
     - **Proposition 2.4 (`prop: perturb_half_identity`):** Directly adapting $L + L^\top \succeq 0$ (citing Johnson–Smith–Tsatsomeros 2020, Prop. 4.5.2 and Gartrell et al. 2021), proves that $\|M\|_2 \le 1$ defines a valid DPP kernel $K = \frac{1}{2}(I_n - M)$ via equation `(2.2)`:
       $$\langle K x, (I_n - K) x \rangle = \frac{1}{4}\bigl(\|x\|^2 - \langle x, M^\top M x \rangle\bigr) \ge 0,$$
       which is **algebraically identical** to $K + K^\top - 2K^\top K \succeq 0$!
     - **Proposition 1.5(a) (`prop: Already_proved`):** Marginalizing $X \cap T$ restricts $K$ to the principal submatrix $K_T$ (hence $M$ to $M_T$). Since every principal submatrix of a contraction is trivially a contraction ($\|M_T\|_2 \le \|M\|_2 \le 1$), $I_3 - M_T^\top M_T \succeq 0$, so its inverse Cayley transform $\tilde{L}_T = (I_3 - M_T)(I_3 + M_T)^{-1} = K_T(I_3 - K_T)^{-1}$ is immediately PSD-symmetric! (Equivalently, $\tilde{L}_T = L_{TT} - L_{TT^c}(I + L_{T^cT^c})^{-1}L_{T^cT}$ is the Schur complement of an accretive block matrix, whose accretivity closure is standard in **Zhang, *The Schur Complement and Its Applications*, Springer 2005**, and **Ikramov**.)

2. **Step 1 + Step 2 are ALSO bypassed in 2 lines by Multivariate Hurwitz Stability — Already Proved in Alimohammadi–Anari–Shiragur–Vuong (*STOC* 2021, `arXiv:2102.02708`):**
   - **Verbatim hit in AASV (`arXiv:2102.02708`, Section 2, `Lemma lemma:p0MatrixHurwitz`):**
     > *"Consider $A \in \mathbb{R}^{n \times n}$ satisfying $A + A^\top$ is positive semi-definite. Let $f(z_1, \dots, z_n) = \sum_{S \subseteq [n]} z^{[n] \setminus S} \det(A_{S,S})$. Then $f$ has non-negative coefficients, and is either identically $0$ or **Hurwitz-stable**."*
   - AASV prove this in 6 lines directly from **Borcea, Brändén, & Liggett (*JAMS* 2009, Proposition 3.2)** by noting $D = (A+A^\top)/2 \succeq 0$ and $i X = i(A-A^\top)/2$ is Hermitian, so $\det(\sum_j z_j E_{jj} + z_{n+1} D + iX)$ is real-stable; setting $z_j = i w_j, z_{n+1} = i$ yields Hurwitz stability ($\Gamma_1$-stability) of $\det(W + A)$.
   - (Even more elementarily, the passive-network energy proof of **Brune 1931 / Bott–Duffin 1949 / Duffin 1955 / Choe–Oxley–Sokal–Wagner 2004** takes 3 lines: if $(I + ZL)v = 0$ with $v \neq 0$ and $\operatorname{Re}(z_j) > 0$, then $0 = \operatorname{Re}(v^* Z^{-1} v + v^* L v) = \sum_j |v_j|^2 \frac{\operatorname{Re}(z_j)}{|z_j|^2} + v^* S v > 0$, contradiction!)
   - By **AASV (`arXiv:2102.02708`, Section 5, `Proposition prop:ssProperties`)**, dualization ($f^*(z) = \det(I + ZL)$), specialization ($z_j = 1$ for $j \notin T$), and positive scaling ($z_i \mapsto \alpha_i t$) ALL preserve Hurwitz stability! Thus $g_T(\alpha_1 t, \alpha_2 t, \alpha_3 t)$ is automatically a univariate Hurwitz-stable cubic for all $\alpha_1, \alpha_2, \alpha_3 > 0$.

3. **Step 2 (`e_3(B) <= e_1(B) e_2(B)`) is 19th-Century Textbook Algebra:**
   - For any real $3 \times 3$ accretive matrix $B$ ($B + B^\top \succeq 0$), every eigenvalue satisfies $\operatorname{Re}(\lambda) = \frac{v^*(B+B^\top)v}{2 v^* v} \ge 0$ (**Lyapunov 1892; Bendixson 1902**). Hence $\det(t I_3 + B) = t^3 + e_1(B) t^2 + e_2(B) t + e_3(B)$ has all roots in $\{\operatorname{Re}(t) \le 0\}$.
   - By the **Routh–Hurwitz Criterion (Routh 1877; Hurwitz 1895)**, a real cubic with nonnegative coefficients has all roots in $\{\operatorname{Re}(t) \le 0\}$ **if and only if** $e_1(B) e_2(B) \ge e_3(B)$.

### 2.2 What Even Theorem 2 Missed About Unconditioned PSD-NDPPs (Exact Quadrilateral Characterization)

For a 3-variable multiaffine polynomial $g_T(z_1, z_2, z_3) = \sum_{S \subseteq \{1,2,3\}} q_S z^S$ ($q_S \ge 0$), testing zeros on the distinguished imaginary-axis boundary $(i y_1, i y_2, i y_3)$ ($y_i \in \mathbb{R} \setminus \{0\}$) across all four sign octants of $(y_1, y_2, y_3)$ immediately gives **four** symmetric inequalities on the four paired-complement products
$$A := \sqrt{q_\emptyset q_{123}}, \qquad B := \sqrt{q_1 q_{23}}, \qquad C := \sqrt{q_2 q_{13}}, \qquad D := \sqrt{q_3 q_{12}},$$
namely the **Euclidean quadrilateral inequalities**:
$$A \le B + C + D, \qquad B \le A + C + D, \qquad C \le A + B + D, \qquad D \le A + B + C.$$
Because unconditioned PSD-NDPPs are closed under the **particle-hole involution** $x_i \mapsto 1 - x_i$ (which left-multiplies the parity kernel $M = I - 2K$ by the diagonal orthogonal reflection $I - 2 e_i e_i^\top$, preserving $\|M\|_2 \le 1$; **Poinas `arXiv:2406.03360`, Prop. 1.6 & Prop. 3.8**), **all four** quadrilateral inequalities hold for every unconditioned PSD-NDPP (independently verified across 5,000 random unconditioned PSD-NDPPs: $\max_i X_i / \sum_{j \ne i} X_j = 0.7883 \le 1.0$). Theorem 2's $\mathcal{W}_{\text{Hurwitz}} \le 1$ is simply the first of these four inequalities ($A \le B + C + D$).

*(Crucially, as we show in §3.2 below, for **fixed-$k=3$ PSD-$k$-NDPPs**, the other three quadrilateral inequalities **FAIL** — we found $B/(A+C+D) = 9.1495 > 1$! — proving that $g_T(z_1, z_2, z_3)$ is NOT multivariate Hurwitz-stable under fixed-$k$ conditioning, even though $A \le B+C+D$ still holds for all $k$!)*

---

## 3. Detailed Prosecution of Claim Group 2: Fixed-$k=3$ Hurwitz Stability, Master Lemma, & The "$k \ge 4$ Open Conjecture"

### 3.1 THE NUCLEAR SCOOP: 3-Line Proof of BOTH Theorem 1 AND the Entire "$k \ge 4$ Open Conjecture" Directly From AASV (STOC 2021)

In [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md#L10-L22), the headline theoretical achievement is:
- Proving **Theorem 1** ($D_1 D_2 \ge D_0 D_3$ and $\mathcal{W}_{\text{Hurwitz}}(P_3) \le 1$) for fixed-$k=3$ PSD-$k$-NDPPs via a 2-page **Master Lemma** and SOS identity (§2.2–2.3).
- Explicitly declaring fixed-$k$ Hurwitz stability for **$k \ge 4$** to be an **"Open Conjecture"** supported only by 5,200+ numerical trials (§0, §3, lines 21 and 269–271):
  > *"Open Conjecture for $k \ge 4$: ... Numerical evidence across 5,200+ tests strongly supports the broader conjecture that $P_{L, T, k}(t) = \sum_{|I|=k} \det(L_I) t^{|I \cap T|}$ is Hurwitz stable for all $1 \le k \le M$ and all subsets $T \subseteq [M]$ whenever $L + L^\top \succeq 0$ is real."*

**PROSECUTION HIT:** Both Theorem 1 **AND** the entire §3 "Open Conjecture" for ALL $1 \le k \le M$ and ALL $T \subseteq [M]$ are **immediate 3-line corollaries of Alimohammadi, Anari, Shiragur, & Vuong (*STOC* 2021, `arXiv:2102.02708`, Section 5, `Corollary cor:p0Constrained` + `Lemma lem:hom`)**:

> **Verbatim Theorem (`arXiv:2102.02708`, Section 5, `Corollary cor:p0Constrained`):**  
> *Consider $A \in \mathbb{R}^{n \times n}$ where $A + A^\top$ is positive semi-definite, then $f_k^*(z_1, \dots, z_n) = \sum_{S \in \binom{[n]}{k}} \det(A_{S,S}) z^S$ is either identically $0$ or $\Gamma_{1/2}$-stable, and has nonnegative real coefficients.*  
> *(Here $\Gamma_\alpha := \{\exp(x + iy) : x \in \mathbb{R},\; |y| < \alpha\pi/2\}$, so $\Gamma_1 = \{\operatorname{Re}(z) > 0\}$ is the open right half-plane and $\Gamma_{1/2} = \{|\arg(z)| < \pi/4\}$ is the open sector of aperture $\pi/2$.)*

**3-Line Proof of the Full All-$k$, All-$T$ Slice Hurwitz Theorem (Subsuming Theorem 1 AND §3 Conjecture):**

Let $L \in \mathbb{R}^{M \times M}$ satisfy $L + L^\top \succeq 0$, let $1 \le k \le M$ with $Z_k = \sum_{|S|=k} \det(L_S) > 0$ (so $f_k^* \not\equiv 0$), let $T \subseteq [M]$ be **any** subset, and let $\alpha_1, \dots, \alpha_M > 0$ be **any** positive real weights. Take any $t = r e^{i\theta} \in \Gamma_1$ ($\operatorname{Re}(t) > 0$, i.e. $r > 0$ and $|\theta| < \pi/2$).
1. Factor $t = u / v$ by setting $u := r^{1/2} e^{+i\theta/2}$ and $v := r^{-1/2} e^{-i\theta/2}$ (literally the $x/y \in \Gamma_1$ factorization already used by AASV in `arXiv:2102.02708`, `Lemma lem:hom`!). Since $|\arg(u)| = |\arg(v)| = |\theta|/2 < \pi/4$, both $u, v \in \Gamma_{1/2}$.
2. Set $z_i := \alpha_i u \in \Gamma_{1/2}$ for $i \in T$ and $z_j := \alpha_j v \in \Gamma_{1/2}$ for $j \in T^c$ (positive scaling preserves $\Gamma_{1/2}$).
3. By **AASV (`Corollary cor:p0Constrained`)**,
   $$0 \;\neq\; f_k^*(z_1, \dots, z_M) \;=\; \sum_{S \in \binom{[M]}{k}} \det(L_S)\!\left(\prod_{i \in S} \alpha_i\right) u^{|S \cap T|} v^{k - |S \cap T|} \;=\; v^k \sum_{S \in \binom{[M]}{k}} \det(L_S)\!\left(\prod_{i \in S} \alpha_i\right) t^{|S \cap T|} \;=\; v^k \, P_{L, T, k, \alpha}(t).$$
Since $v \neq 0$, $P_{L, T, k, \alpha}(t) \neq 0$ for every $\operatorname{Re}(t) > 0$. $\blacksquare$

**Immediate devastating consequences of these 3 lines:**
1. **Theorem 1 ($k = 3$):** Specializing to $k = 3, |T| = 3$ gives $P_{L,T,3,\alpha}(t)$ Hurwitz-stable $\implies D_1 D_2 \ge D_0 D_3$ and $\mathcal{W}_{\text{Hurwitz}}(P_3) \le 1$ by 1877 Routh–Hurwitz — **zero Master Lemma, zero SOS expansion, zero regularization!**
2. **All-$k$ Generalization ($k \ge 3$):** Taking **any** $3 \le k \le M$ and $|T| = 3$ ($\alpha_j = 1$ for $j \notin T$) STILL produces a degree-3 polynomial in $t$! Thus $\mathcal{W}_{\text{Hurwitz}}(P_k) \le 1$ and Corollary 1 ($R_3 / \bar{R}_2 \le \frac{9}{1 + 8 p_{123}} < 9$) hold rigorously for **EVERY fixed-$k$ PSD-$k$-NDPP ($3 \le k \le M$)**, not merely $k = 3$!
3. **The §3 "$k \ge 4$ Open Conjecture" Was Never Open:** For any $k \ge 4$ and any $|T| \ge 4$ (e.g., $M = 8, k = 4, |T| = 4$), $P_{L,T,k}(t)$ is Hurwitz-stable (hence satisfies the degree-4 Routh–Hurwitz inequality $D_1 D_2 D_3 \ge D_0 D_3^2 + D_4 D_1^2$ and all higher Hurwitz determinant inequalities) immediately by the same 3 lines from AASV (2021). *(And for block-diagonal $L = \operatorname{diag}(B_1, B_2)$, $P_{L,T,k}(t)$ is the coefficientwise Hadamard product of two Hurwitz polynomials, whose Hurwitz stability was already proved by **Garloff & Wagner, *J. Math. Anal. Appl.* 202 (1996), 797–809**!)*
4. **Why Complex Accretive Matrices Failed in §3:** AASV's `Theorem thm:hurwitzSameParityPart` (from **Borcea & Brändén 2009, Lemma 1.8(2)**) explicitly requires **real** coefficients of $g(z) = \det(Z + L)$ to split into Hurwitz-stable even and odd parts $g_e, g_o$ — explaining in one sentence the complex counterexample observed numerically in §3!

### 3.2 Sharp Structural Nuance: Why $A \le B + C + D$ Holds for Fixed-$k$ While $B \le A + C + D$ Fails

To be mathematically rigorous (and explain why $\Gamma_{1/2}$-stability of $f_k^*$ is *strictly weaker* than multivariate $\Gamma_1$-stability of $g_T(z_1, z_2, z_3)$):
- To test $A \le B + C + D$ ($\mathcal{W}_{\text{Hurwitz}} \le 1$), all 3 variables in $T$ share $u = t^{1/2}$ while $T^c$ shares $v = t^{-1/2}$; only **two** distinct phases ($\pm \theta/2$) occur, so $|\theta| < \pi/2$ fits inside $\Gamma_{1/2}$ ($|\arg| < \pi/4$).
- To test $B \le A + C + D$ (particle-hole flip on item $1$), we need $z_1 = \alpha_1 t^{-1}$, $z_2, z_3 \propto t$, and $z_{T^c} = 1$, which involves **three** distinct phases ($-\theta, 0, +\theta$) spanning total angle $2|\theta|$ — fitting inside $\Gamma_{1/2}$ only for $|\theta| < \pi/4$, NOT $|\theta| < \pi/2$!
- **Independent Numerical Confirmation:** Across 15,000 random fixed-$k=3$ PSD-$k$-NDPPs ($M \in \{5, 6, 7\}$), we explicitly found **$B / (A + C + D) = 9.1495 > 1$** (at $M = 6$). Hence the 3-variable marginal generating polynomial $g_T(z_1, z_2, z_3)$ of a fixed-$k=3$ PSD-$k$-NDPP is **NOT** multivariate Hurwitz-stable; only its 2-block bipartition slices $P_{L, T, k, \alpha}(t)$ are Hurwitz-stable (and this exact distinction is completely explained by AASV's $\Gamma_{1/2}$-stability!).

### 3.3 Honest Evaluation of the Master Lemma (Trace-Ratio Minor Inequality + SOS Identity)

Is the **Master Lemma** of [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md#L73-L165),
$$\operatorname{tr}(S_{UU}) \sum_{v \in V} \sum_{\substack{I \subset U \\ |I|=2}} \det(L_{I \cup \{v\}}) \;\ge\; \operatorname{tr}(S_{VV}) \sum_{\substack{J \subseteq U \\ |J|=3}} \det(L_J),$$
already in the literature?
- **No.** Exhaustive searches across *Matrix Positivity* (Johnson–Smith–Tsatsomeros 2020), Ostrowski–Taussky (1951), Carlson (1967), Fan (1975), Holtz–Tyaglov (2012), Lin (2013–2015), Drury, Horn–Johnson, and all NDPP papers found **no exact prior print** of this trace-weighted $2+1$ vs $3$ minor inequality or its explicit SOS proof.
- **Does it follow from AASV (2021)?** **No.** AASV's $\Gamma_{1/2}$-stability constrains only homogeneous $k=3$ minor sums ($D_0, D_1, D_2, D_3$), whereas the Master Lemma couples $k=1$ block traces ($\operatorname{tr}(S_{UU}), \operatorname{tr}(S_{VV})$) with $k=3$ minors — it is strictly stronger than $D_1 D_2 \ge D_0 D_3$ (multiplying the two trace-ratio inequalities cancels $\operatorname{tr}(S_{UU})\operatorname{tr}(S_{VV})$).
- **Brutally Honest Significance Verdict:** While genuinely unprinted and algebraically clean, it is a **specialized $k=3$ matrix inequality** whose **entire advertised motivation** in the paper (proving fixed-$k=3$ Hurwitz stability) is now superseded by a 3-line citation of AASV (2021) that works for **all $k$**. In a *PRX Quantum* or *Quantum* paper, featuring a 2-page SOS proof of a $k=3$ special case while missing AASV's 3-line all-$k$ proof is a liability, not an asset. At best it belongs in an appendix remark or a short note in *Linear Algebra and its Applications*.

---

## 4. Detailed Prosecution of Claim Group 3: 3-Body Correlation / Lift Ratio Bounds ($R_3 / \bar{R}_2 < 9$, $\mathcal{W}_{\text{Hurwitz}} \le 1$)

We searched exhaustively across the DPP and NDPP literature — including verbatim inspection of the LaTeX sources of **Gartrell et al.** (*NeurIPS* 2019 `arXiv:1905.12962`; *ICLR* 2021 `arXiv:2006.09862`), **Brunel** (*NeurIPS* 2018 `arXiv:1811.00465`), **Alimohammadi–Anari–Shiragur–Vuong** (*STOC* 2021 `arXiv:2102.02708`), **Anari–Vuong** (*COLT* 2022 `arXiv:2102.05347`), **Han et al.** (*ICLR* 2022 `arXiv:2201.08417`; *ICML* 2022), **Poinas** (*EJP* 2026 `arXiv:2406.03360`), **Bardenet et al.** (*NeurIPS* 2024 `arXiv:2411.00611`), **Borcea–Brändén–Liggett** (*JAMS* 2009), **Lyons** (*IHÉS* 2003), **Pemantle** (2000), **Kulesza–Taskar** (2012), and **Mariet–Sra** (2015).

### Findings (Strictly Fair, Zero Exaggeration):
1. **What prior NDPP papers DO prove about correlations:**
   - **Symmetric DPPs:** Strongly Rayleigh / negative association (**Lyons 2003; Borcea–Brändén–Liggett 2009**), giving $p_{ij} \le p_i p_j$ ($R_2 \le 1$) and $p_{123} \le p_1 p_2 p_3$ ($R_3 \le 1$).
   - **Unconditioned & fixed-$k$ PSD-NDPPs (`L + L^T >= 0`):** **AASV (*STOC* 2021, `arXiv:2102.02708`, Section 4, `Theorem thm:sectorStableRowNormBound`)** already proves a **universal additive pairwise correlation bound** via Schwarz's Lemma:
     $$\sum_{j \ne i} \bigl|\mathbb{P}(j \in S \mid i \in S) - \mathbb{P}(j \in S \mid i \notin S)\bigr| \;\le\; \frac{2}{\alpha} - 1,$$
     giving **$\le 1$** for unconditioned PSD-NDPPs ($\alpha = 1$) and **$\le 3$** for fixed-$k$ PSD-$k$-NDPPs ($\alpha = 1/2$). *(Note: this also bounds the signed influence matrix spectral norm and yields $\frac{1}{2}$- / $\frac{1}{4}$-fractional log-concavity, i.e., concavity of $\log g_\mu(z^{\alpha/2})$.)*
   - **Gartrell et al. (2019, 2021), Brunel (2018), Han et al. (2022), Poinas (2024/2026), Bardenet et al. (2024):** None of these derive an explicit upper bound on 3-body-to-2-body **multiplicative lift ratios** $R_3 / R_2$ or $R_3 / \bar{R}_2$.
2. **What IS genuinely unprinted here:**
   - **Corollary 1** ($R_3 / \max(1, R_2) \le R_3 / R_2 \le R_3 / \bar{R}_2 \le \frac{9}{1 + 8 p_{123}} < 9$, plus $M \in \{3,4\} \implies \le 1$ and $M = 5 \implies < 3$) and **Proposition 3** (explicit directed-cycle sharpness construction attaining $\sup = 9$ for all $M \ge 6$) are **genuinely new** in the NDPP literature.
   - **Honest assessment of mathematical depth:** Given $\mathcal{W}_{\text{Hurwitz}} \le 1$ (which is a 3-line corollary of AASV 2021), Corollary 1 is a **10-line elementary Cauchy–Schwarz calculation** ($z \le (\sum \sqrt{x_i y_i})^2 \le 3 \sum x_i y_i$ substituted into $3(A_1 + A_2 + A_3)$), and Proposition 3 is a clean 10-line sharpness example. By citing AASV (2021), Corollary 1 also upgrades cleanly from $k = 3$ to **every fixed $k \ge 3$**!
   - **Bottom line:** This is a **real, clean, publishable corollary** (the single most genuinely useful mathematical contribution of [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md)), **NOT** a deep standalone theorem capable of carrying a top probability or quantum-physics paper on its own.

---

## 5. Referee-Kill Significance Prosecution: The Classical Ising & Mixture Collapse

This is the hardest question a *PRX Quantum*, *Quantum*, or *Annals of Applied Probability* referee will ask — and the numbers are **brutal**.

### 5.1 Trivial Classical Distributions Shatter Both $\mathcal{W}_{\text{Hurwitz}} \le 1$ and $R_3 / \bar{R}_2 < 9$ Without Limit

1. **A 1-Bit Classical Coin Flip (2-Component Classical Mixture):**
   Take $P = (1 - \epsilon)\,\delta_{\{0,1,2\}} + \epsilon\,\delta_{\{3,4,5\}}$ on $M = 7, k = 3$ (or $(1-\epsilon)\delta_{000} + \epsilon\delta_{111}$ unconditioned). On $T = \{3, 4, 5\}$, $q_\emptyset = 1-\epsilon$, $q_{123} = \epsilon$, and $q_1 = q_2 = q_3 = q_{12} = q_{13} = q_{23} = 0$. Therefore:
   $$\mathcal{W}_{\text{Hurwitz}} = +\infty \gg 1, \qquad R_2 = \bar{R}_2 = \frac{1}{\epsilon}, \qquad R_3 = \frac{1}{\epsilon^2}, \qquad \frac{R_3}{\max(1, R_2)} = \frac{1}{\epsilon} \xrightarrow{\epsilon \downarrow 0} +\infty.$$
   Even a single Bernoulli coin flip trivially defeats every single-kernel PSD-NDPP by an infinite factor on $\mathcal{W}_{\text{Hurwitz}}$ and an arbitrarily large factor on $R_3 / R_2$.

2. **A Trivial 3-Spin Classical 2-Body Ferromagnetic Ising Model (Zero 3-Body Couplings, Zero Mixtures, Zero Quantum Gates):**
   Consider the symmetric 3-spin classical 2-body Ising distribution $P(x_1, x_2, x_3) \propto \exp\bigl(h(x_1+x_2+x_3) + J(x_1 x_2 + x_1 x_3 + x_2 x_3)\bigr)$. Computing the Hurwitz witness analytically:
   $$\mathcal{W}_{\text{Hurwitz}}(\text{Ising}_{2\text{-body}}) \;=\; \frac{q_{000}\, q_{111}}{\bigl(3\sqrt{q_{100}\, q_{011}}\bigr)^2} \;=\; \frac{1 \cdot e^{3h + 3J}}{9 \cdot e^h \cdot e^{2h + J}} \;=\; \frac{e^{2J}}{9}.$$
   - **Exact violation threshold:** **Every** classical 2-body ferromagnetic Ising model with **$J > \ln 3 \approx 1.09861$** violates $\mathcal{W}_{\text{Hurwitz}} \le 1$!
   - **Quantitative sweep** (tuning $h = -J + \frac{1}{3}\ln(0.035/0.965)$ to match Rigetti Job #3's $p_{345} \approx 0.033\text{–}0.035$):

| Classical 2-Body Ising Model | Coupling $J$ | $p_{123}$ | $R_2$ | $R_3$ | $R_3 / \max(1, R_2)$ (PSD-NDPP `< 9×`) | $\mathcal{W}_{\text{Hurwitz}}$ (PSD-NDPP `<= 1×`) | $P(\text{dup})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconditioned 3-spin Ising | `2.0` | `0.0298` | `5.06` | `39.45` | `7.79×` *(> sharp `7.27×`)* | **`6.07×`** | — |
| Unconditioned 3-spin Ising | `3.0` | `0.0329` | `11.35` | `170.75` | **`15.05×`** | **`44.83×`** | — |
| Unconditioned 3-spin Ising | `5.0` | `0.0347` | `24.20` | `620.17` | **`25.62×`** | **`2,447.39×`** | — |
| Fixed-$k=3, M=7$ Ising (exact dup veto `0,6`) | `4.0` | `0.0315` | `10.41` | `147.95` | **`14.22×`** | **`33.12×`** | **`0.0`** |
| Fixed-$k=3, M=7$ Ising (exact dup veto `0,6`) | `5.0` | `0.0329` | `18.31` | `392.61` | **`21.44×`** | **`244.74×`** | **`0.0`** |

### 5.2 DIRECT KILL-SHOT: Classical 2-Body Ising Reproduces BOTH the Ideal Dual-Rail GHZ Circuit AND the Real Rigetti `Cepheus-1-108Q` Job #3 Distribution!

We directly evaluated `build_dual_rail_ghz_as_ifpp(theta=0.15)` ([ifpp.py](../src/qbridge_v2/ifpp.py#L604-L629)) and the actual physical QPU histogram of Rigetti `Cepheus-1-108Q` Job #3 ([v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json), `N_raw = 2,560`, `N_post = 1,874`) against a globally-optimal **28-parameter classical 2-body Ising MLE** ($P(x) \propto \exp(\sum_i h_i x_i + \sum_{i<j} J_{ij} x_i x_j)$, zero 3-body terms, zero quantum gates):

1. **Ideal Noiseless `Dual-Rail GHZ AS-IFPP` ($\theta = 0.15$):**
   - Its exact probability distribution has **only 3 nonzero bitstrings** out of $\binom{7}{3} = 35$:
     $$P(\{0,1,2\}) = \frac{\cos^2(0.15)}{2} = 0.488834, \quad P(\{1,2,6\}) = \frac{\cos^2(0.15)}{2} = 0.488834, \quad P(\{3,4,5\}) = \sin^2(0.15) = 0.022332.$$
   - **Classical 2-Body Ising MLE fit:** **`KL = 4.40e-08`, `TVD = 4.17e-06`** (exact zero KL in the $J \to \infty$ limit!). Why? Because $\{0,1,2\}, \{1,2,6\}, \{3,4,5\}$ is trivially the ground-state manifold of a 2-body ferromagnetic Ising cut between $\{0,1,2,6\}$ and $\{3,4,5\}$ with $J_{06} = -\infty$! **Zero genuine 3-body interaction is even present in the ideal `Dual-Rail GHZ` output distribution!**

2. **Real Physical `Rigetti Cepheus-1-108Q` Job #3 Shots:**

| Distribution (`M=7`, Target $T=\{3,4,5\}$) | Fit vs QPU (`KL` / `TVD`) | $p_{345}$ | $R_3/\max(1,R_2)$ | $R_3/\bar{R}_2$ | $\mathcal{W}_{\text{Hurwitz}}$ | $P(\text{dup})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rigetti Job #3 Post `\|x\|=3`** ($N=1,874$) | — | `0.03308` | `12.225×` | `15.850×` | `81.093×` | `0.00694` |
| **Classical 2-Body Ising MLE (Post `\|x\|=3`)** | **`KL = 0.00199` / `TVD = 0.00384`** | `0.03246` | **`11.994×`** | **`15.551×`** | **`67.350×`** | `0.00694` |
| **Rigetti Job #3 RAW** ($N=2,560$) | — | `0.03555` | `8.380×` | `11.606×` | `34.796×` | `0.06914` |
| **Classical 2-Body Ising MLE (RAW)** | **`KL = 0.04369` / `TVD = 0.04968`** | `0.03515` | **`8.287×`** | **`11.478×`** | **`32.330×`** | `0.06915` |

Read those numbers again. A **28-parameter convex classical 2-body Ising model** (trained in `< 5 ms` on a laptop CPU) matches the post-selected physical Rigetti `Cepheus-1-108Q` QPU distribution to **`TVD = 0.0038` (`KL = 0.0020`)** and reproduces virtually the exact same PSD-NDPP witness violations (`11.99× / 15.55× / 67.35×`). And on **real Amazon Baby Registry baskets** (V2-Exp 1F), that very same convex classical 2-body Ising model beats `AS-IFPP` on **25/25 primary splits and 10/10 $M=16$ splits** in `0.05–0.09s`!

### 5.3 What Does Beating PSD-NDPPs Actually Prove Mathematically vs. Physically?

- **What it DOES prove (narrow, mathematically valid claim):**
  Within the **fermionic / determinantal point-process hierarchy**, single-kernel PSD-NDPPs ($L + L^\top \succeq 0$) — both unconditioned and fixed-$k$ for all $k \ge 3$ — inherit an exact Hurwitz / $\Gamma_{1/2}$-sector stability bottleneck (AASV 2021) that caps triadic complementarity at $\mathcal{W}_{\text{Hurwitz}} \le 1$ and $R_3 / \bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$. Turning on 2-body fermionic Hubbard (`CZ`) interactions breaks out of the single-kernel determinantal/Hurwitz manifold while preserving exact unitary Pauli exclusion on duplicate pairs.
- **What it DOES NOT prove (fatal overclaim if left uncorrected):**
  - It is **NOT** a quantum-vs-classical expressivity separation (a 2-line coin flip or 2-body classical Ising model breaks every PSD-NDPP bound by $\infty$ and matches the Rigetti QPU state to `KL = 4.4e-8` ideal / `0.002` noisy).
  - It is **NOT** a witness of irreducible 3-body correlations (2-body Ising violates $\mathcal{W}_{\text{Hurwitz}} \le 1$ for every $J > \ln 3$).
  - The *only* experiment in the repo that actually separates 2-body Hubbard `AS-IFPP` from classical 2-body Ising is **Exp 1C** (`M=8, k=3` synthetic multi-triangle catalog: `KL 0.0047 vs 0.0767`, `p = 0.00195`), which (i) operates at a regime where $R_3/\max(1,R_2) = 1.66 < 9$ (never even touching the `9×` / $\mathcal{W}_{\text{Hurwitz}}$ theorem!), (ii) was never run on a physical QPU, and (iii) is trivially solved to `KL = 0.0` in `< 0.14 ms` by a classical 3-body Boltzmann machine at $M = 8$.

---

## 6. Final Verdict & What (If Anything) Is Salvageable

### Honest Novelty Accounting for [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md)
- **~75–80% Already Known / Immediate 3-Line Corollary of Prior Art:**
  - Unconditioned Hurwitz stability of $\det(I + ZL)$ (`AASV STOC 2021`, `Lemma lemma:p0MatrixHurwitz` via `BBL09` Prop. 3.2; passive RLC+gyrator networks 1931–2004).
  - Cayley-transform / contraction marginalization $K + K^\top - 2K^\top K \succeq 0 \iff \|I-2K\|_2 \le 1$ (`Poinas EJP 2026`, `arXiv:2406.03360`, Props. 1.5(a), 2.4, 3.1; classical operator/Schur-complement theory).
  - $e_3(B) \le e_1(B) e_2(B)$ (`Routh 1877 / Hurwitz 1895 + Lyapunov 1892 / Bendixson 1902`).
  - Fixed-$k$ slice Hurwitz stability $P_{L,T,k,\alpha}(t)$ for **all $k \ge 1$** — including BOTH Theorem 1 ($k=3$) AND the draft's §3 "Open Conjecture ($k \ge 4$)" — as a **3-line corollary of `AASV STOC 2021` (`Corollary cor:p0Constrained` + `Lemma lem:hom`)**.
- **~20–25% Genuinely Unprinted:**
  - **~10–15%:** Explicit multiplicative triadic lift ceiling $R_3 / \bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$ (plus $M \in \{3,4,5\}$ ceilings), the explicit closed-form 8-probability diagnostic $\mathcal{W}_{\text{Hurwitz}}(P) \le 1$, and the directed-cycle asymptotic sharpness construction $\sup = 9$ for all $M \ge 6$ (and via AASV 2021, this cleanly extends to **all $k \ge 3$**!).
  - **~10%:** The $k=3$ **Master Lemma** trace-ratio minor inequality & SOS identity (genuinely new in matrix analysis, though strategically redundant once AASV 2021 is cited).

### Does the Math Claim Survive Hostile Peer Review?
- **At *Annals of Applied Probability*:** **NO — Strong Reject.** The main probability theorem is a 3-line corollary of AASV (2021) plus a 10-line Cauchy–Schwarz inequality.
- **At *PRX Quantum* / *Quantum* (as currently written):** **NO — Reject.** Two fatal referee kills hit simultaneously: (1) missing the 2021 STOC scoop (`arXiv:2102.02708`) that proves the entire fixed-$k$ Hurwitz claim (and the "open $k \ge 4$ conjecture") in 3 lines, and (2) pitching a 7-qubit Dual-Rail GHZ QPU witness against single-kernel PSD-NDPPs when a 28-parameter **classical 2-body Ising model** reproduces the ideal QPU state to `KL = 4.4e-8` and the noisy Rigetti Job #3 distribution to `KL = 0.0020` (`TVD = 0.0038`). Our prior internal audit ([audit_v2_exp1f_and_theory.md](audit_v2_exp1f_and_theory.md)) missed both AASV (2021) and the Ising equivalence of Dual-Rail GHZ, inflating the venue verdict to "Accept / Solid Accept."
- **How to Salvage Honestly (If the User Still Wants to Publish):**
  1. **Cite AASV (STOC 2021) and Poinas (EJP 2026) prominently**; replace the 2-page $k=3$ proof of Theorem 1 and the "Open Conjecture" with the **3-line all-$k$ proof** from AASV `Corollary cor:p0Constrained`, upgrading Corollary 1 ($R_3/\bar{R}_2 < 9$, $\mathcal{W}_{\text{Hurwitz}} \le 1$) rigorously to **all $k \ge 3$**!
  2. **Move the Master Lemma SOS proof** to a short technical remark (noting it provides a strictly stronger trace-weighted $k=3$ matrix inequality not implied by sector stability) or spin it out as a brief note in *Linear Algebra and its Applications*.
  3. **Kill all "quantum-vs-classical witness" framing around `Dual-Rail GHZ` / PSD-NDPP separation.** State plainly that classical 2-body Ising models and 2-component mixtures also beat PSD-NDPPs (and that 2-body Ising matches Dual-Rail GHZ to `KL = 4.4e-8`). If targeting *PRX Quantum* or *Quantum*, you would need a **new witness / physical QPU experiment separating 2-body-gate `AS-IFPP` from classical 2-body Ising/Boltzmann models** (e.g., running an Exp 1C-style multi-triangle interference witness on hardware, not Dual-Rail GHZ) — otherwise re-scope realistically to a modest structural/pedagogical paper (*Physical Review A* / *Quantum Machine Intelligence* / workshop).

---

## References (Directly Verified)

1. **Alimohammadi, Y., Anari, N., Shiragur, K., & Vuong, T.-D.** (2021). *Fractionally Log-Concave and Sector-Stable Polynomials: Counting Planar Matchings and More*. STOC 2021 (`arXiv:2102.02708`). *(Section 1.2; Section 2 `Lemma lemma:p0MatrixHurwitz`, `Theorem thm:hurwitzSameParityPart`; Section 4 `Theorem thm:sectorStableRowNormBound`; Section 5 `Proposition prop:ssProperties`, `Theorem thm:hurwitzPartition`, `Corollary cor:hurwitzConstrained`, `Corollary cor:p0Constrained`, `Lemma lem:hom`.)*
2. **Poinas, A.** (2026). *On determinantal point processes with nonsymmetric kernels*. Electronic Journal of Probability (`arXiv:2406.03360`). *(Propositions 1.5(a), 1.6, 2.4, 3.1, 3.8.)*
3. **Borcea, J., Brändén, P., & Liggett, T. M.** (2009). *Negative dependence and the geometry of polynomials*. J. Amer. Math. Soc. 22, 521–567 (`arXiv:0809.3087` companion Lee–Yang / Pólya–Schur I).
4. **Choe, Y.-B., Oxley, J. G., Sokal, A. D., & Wagner, D. G.** (2004). *Homogeneous multivariate polynomials with the half-plane property*. Adv. Appl. Math. 32(1–2), 88–187 (`arXiv:math/0202034`).
5. **Garloff, J., & Wagner, D. G.** (1996). *Hadamard products of stable polynomials are stable*. J. Math. Anal. Appl. 202, 797–809.
6. **Gartrell, M., Brunel, V.-E., Dohmatob, E., & Krichene, S.** (2019). *Learning Nonsymmetric Determinantal Point Processes*. NeurIPS 2019 (`arXiv:1905.12962`, Lemma 1).
7. **Gartrell, M., Han, I., Dohmatob, E., Gillenwater, J., & Brunel, V.-E.** (2021). *Scalable Learning and MAP Inference for Nonsymmetric Determinantal Point Processes*. ICLR 2021 (`arXiv:2006.09862`).
8. **Anari, N., & Vuong, T.-D.** (2022). *From Sampling to Optimization on Discrete Domains with Applications to Determinant Maximization*. COLT 2022 (`arXiv:2102.05347`).
9. **Han, I., Gartrell, M., Gillenwater, J., Dohmatob, E., & Karbasi, A.** (2022). *Scalable Sampling for Nonsymmetric Determinantal Point Processes*. ICLR 2022 (`arXiv:2201.08417`); and *Scalable MCMC Sampling for Nonsymmetric DPPs*, ICML 2022.
10. **Brunel, V.-E.** (2018). *Learning Signed Determinantal Point Processes through the Principal Minor Assignment Problem*. NeurIPS 2018 (`arXiv:1811.00465`).
11. **Bardenet, R., Ghosh, S., Simon-Onfroy, H., & Tran, H.-S.** (2024). *Small coresets via negative dependence: DPPs, linear statistics, and concentration*. NeurIPS 2024 (`arXiv:2411.00611`).
12. **Johnson, C. R., Smith, R. L., & Tsatsomeros, M. J.** (2020). *Matrix Positivity*. Cambridge University Press (Chapter 4, Prop. 4.5.2).
13. **Zhang, F. (Ed.)** (2005). *The Schur Complement and Its Applications*. Springer; **Ostrowski, A. M., & Taussky, O.** (1951). *On the variation of the determinant of a positive definite matrix*. Indag. Math. 13, 383–385; **Routh (1877) / Hurwitz (1895) / Lyapunov (1892) / Bendixson (1902)**; **Anderson, B. D. O., & Vongpanitlerd, S.** (1973). *Network Analysis and Synthesis*. Prentice-Hall.
