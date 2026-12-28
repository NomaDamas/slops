# Phase-1 Independent Critical Audit Report

**Auditor:** `verifier` (Independent Critical Verifier)  
**Targets Audited:**
- [literature_survey.md](literature_survey.md) (Board `#7`, authored by `lit-survey`)
- [novelty_candidates.md](novelty_candidates.md) (Board `#5`, authored by `novelty-designer`)

**Verification Environment:** Live web search verification (`search_web`), exact linear-algebra / Dicke-subspace numerical verification (`numpy`/`scipy`/`dimod`/`dwave-samplers`), and live `cirq-google` 1.8.0 QVM inspection (`willow_pink`, `weber`, `rainbow`) on `/Volumes/SSD2/quantum-computing-retrieval/.venv`.

---

## Executive Verdict Summary

| Audit Domain | Overall Verdict | Critical Findings Summary |
| :--- | :---: | :--- |
| **1. Literature & Citation Integrity** (`docs/literature_survey.md`) | **NEEDS-FIX** | **0 hallucinated papers** (all 2025–2026 arXiv IDs & sampled classics verified real!), **but 4 FAILs + 3 NEEDS-FIXes**: `QMMR-pure` misstated as `2+1` qubits instead of `2m+1`, CNM wrong venue (`ACL` vs `NAACL`), Lorenz wrong pages (`135–176` vs `1305–1342`), Thanasilp wrong article number (`5155` vs `5200`), Uprety wrong article number, `QuPID` mischaracterized as classical, minor title/ID omissions. |
| **2a. Chiral `fSim` Fusion & Layer 3–4 Math** (`docs/novelty_candidates.md`) | **FAIL (Sign Bug)** | **Theorem 3 algebra PASSES** to $1.17 \times 10^{-15}$ matching `cirq.FSimGate` & `cirq.rz` conventions, **but Line 198 has an exact sign bug**: $\exp(+i\gamma r_i\hat{n}_i) = R_z(+\gamma r_i)$, **NOT** $R_z(-\gamma r_i)$ (`err = 0.829` — inverts relevance!). Also $3p$ vs $4p$ parameter count contradiction; dressed $J$-CD ($\alpha_2$) is empirically mandatory on traps. |
| **2b. Stratified Clustered-$W$ Reachability & Bias** | **FAIL** | **Exact symmetry obstruction + severe bucket-boundary bias proven:** intra-bucket XY leaves $|W_{|B_b|}\rangle$ excitation counts invariant; ring-only `even->odd` leaves interior same-bucket pairs at **exact zero** at $p=1$. On Trap 1 ($M=8,k=2$), same-bucket interior `(1,2)` gets **`P(x*) = 0.000`** at $p=1,2$ (`>2x` worse than cross-bucket at $p=3$). On Trap 2 ($M=12,k=3,p=2$), same-bucket `(0,1,2)` gets **`P(x*) = 0.0000`**. |
| **2c. Theorems 1 & 2 (Hardness & Trap Arithmetic)** | **NEEDS-FIX** | **Theorem 2 arithmetic PASSES 100%** (every Trap 1 & Trap 2 score and 1/2-swap barrier verified). **Theorem 1 NEEDS-FIX**: Manurangsi (STOC 2017) proves $M^{1/(\log\log M)^c}$-hardness under standard **ETH** (not arbitrary $M^{o(1)}$ under Gap-ETH; Gap-ETH/Almost-ETH refinements must be stated accurately). |
| **2d. Willow 2Q Gate Counts, Gateset & 2D Routing** | **FAIL** | **Wildly optimistic on 3 compounding counts:** (i) live `cirq-google` `willow_pink` QVM supports **`CZ` ONLY** (rejects arbitrary `FSimGate(theta, phi)` with `ValueError`; compiles `FSim` $\to$ `3 CZ`, median parallel CZ XEB error `0.344%`); (ii) real `cirq.RouteCQC` 2D routing overhead on `willow_pink` is **$3.2\text{–}3.4\times$** (1-gate SWAP) or **$7.6\text{–}8.2\times$** (3-gate SWAP), NOT `1.8x` — driving $(50,8,p=3)$ to **4,581 `CZ`** (fid $9.6 \times 10^{-8}$ vs claimed `21.7%`) and making un-embedded $(20,4,p=2)$ **1,130 `CZ`**, essentially tied with Harrigan Penalty-QUBO (`1,140 CZ`)!; (iii) 3-hop $T_{ij\ell}$ gates (~15 `CZ`/triple/layer) are omitted from the table. |
| **2e. Hidden Vulnerabilities (3-Body, CTQW, Classical Solvers)** | **FAIL** | (i) Line 163 falsely claims `exp(-i theta ZZZ)` compiles in `2 CZ` (proven impossible, `min err = 2.21`; requires **4 CNOT/CZ** + 2D SWAPs); (ii) Line 136 overstates QUBO 3-hop quadratization — positive synergy $-T x_i x_j x_\ell$ ($T>0$) admits exact **Freedman–Drineas** linearization with **0 penalty inflation** (`err = 0.0`); (iii) **`dwave.samplers.TabuSampler` crushes shallow `Q-BRIDGE` ($p=2$) on Trap 2** (`P(x*) = 0.86–0.92` vs `0.0268` cross / `0.0000` same), and noiseless Penalty-QUBO (`P*=0.968`) beats sparse fused `Q-BRIDGE` (`P*=0.526`) on $M=8, p=2$ Trap 1; (iv) Stage-2 pairwise Chiral CTQW costs $O(M|E|T)$, not $O(|E|T)$ (`<2 ms`). |

---

## Part 1: Citation & Literature Integrity Audit (`docs/literature_survey.md`)

### 1.1 Verification of All 2025–2026 & Key Foundational Citations

**Good News First:** Every single 2025–2026 arXiv identifier and paper title flagged as high-risk was verified via live web search and **actually exists** — there are **zero fabricated/hallucinated papers** in [literature_survey.md](literature_survey.md):

| Citation & Location | Claimed Metadata | Verification Result | Verdict |
| :--- | :--- | :--- | :---: |
| Hashemian (2026), [L81](literature_survey.md#L81), [L333](literature_survey.md#L333) | `arXiv:2602.19259`, *"Quantum Sketches, Hashing, and Approximate Nearest Neighbors"* | **Verified real:** Sajjad Hashemian, `arXiv:2602.19259`; $\Omega(n)$-qubit QRAC lower bound via Nayak's bound + QLSH quadratic bucket-scan query speedup confirmed. | **PASS** |
| Singh & Vadlamani (2026), [L174](literature_survey.md#L174), [L383](literature_survey.md#L383) | `arXiv:2607.12334`, *"QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers"* | **Verified real:** Rahul Singh (UCSB) & Madhav Vadlamani (Georgia Tech), `arXiv:2607.12334`; 6-term HotpotQA QUBO energy formulation confirmed. | **PASS** |
| Mai, Gauch, & Nkhata (2026), [L176](literature_survey.md#L176), [L384](literature_survey.md#L384) | `arXiv:2610.38683`, *"Quantum-Inspired Pairwise Ranking Aggregation via Active LLM Feedback"* | **Verified real:** Q. Mai, Susan Gauch, Gibson Nkhata, `arXiv:2610.38683`; LLM-IRA on BEIR/TREC DL confirmed. | **PASS** |
| Sánchez-Bellido et al. (2026), [L175](literature_survey.md#L175), [L207](literature_survey.md#L207), [L385](literature_survey.md#L385) | `arXiv:2612.28510`, *"QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation"* | Paper, authors, arXiv ID, and 35.9%/46.5% redundancy numbers **verified real**, **HOWEVER** technical claim `$2+1$-qubit SWAP test` is **FALSE** (see Issue 1.2.1 below). | **FAIL** |
| Zhan et al. (2026), [L105](literature_survey.md#L105), [L344](literature_survey.md#L344) | *"Continuous-Time Quantum Walks based Graph Neural Network"* | **Verified real:** Yuliang Zhan, Zefeng Gao, Jian Li, Yang Liu, Hao Sun, `arXiv:2608.20738`, accepted at **ACM CIKM 2026** (missing arXiv ID & venue). | **NEEDS-FIX** |
| Makarov & Glybovets (2026), [L105](literature_survey.md#L105), [L345](literature_survey.md#L345) | *"Query-Aware Spreading Activation for Multi-Hop Retrieval over Knowledge Graphs"* | **Verified real:** Illia Makarov & Mykola Glybovets, `arXiv:2606.30133` (June 2026; missing arXiv ID). | **NEEDS-FIX** |
| Pasin & Ferro (2025) KIMERA, [L122](literature_survey.md#L122), [L363](literature_survey.md#L363) | *"KIMERA: From Evaluation-as-a-Service to Evaluation-in-the-Cloud"*, SIGIR 2025 | **Verified real:** Andrea Pasin & Nicola Ferro, ACM SIGIR 2025 (Padua). | **PASS** |
| QuantumCLEF (2024–2026), [L122](literature_survey.md#L122), [L362–364](literature_survey.md#L362-L364) | 2024, 2025 (Madrid), 2026 (Jena, 3rd ed.) with Pasin, Ferro, Ferrari Dacrema, Cremonesi, Cunha, Gonçalves | **Verified real:** All 3 editions and tasks (Feature Selection, Instance Selection, Clustering on D-Wave/CINECA) confirmed. | **PASS** |
| Stapleton et al. (2026), [L183](literature_survey.md#L183), [L382](literature_survey.md#L382) | *"Quantum-RAG: Retrieval-Augmented Generation Framework for Quantum Circuit Code Generation"*, IEEE DCAS 2026 | **Verified real:** Nicholas Stapleton, Sharmin Afrose, Ethan Seefried, Vicente Leyton Ortega, Travis S. Humble, Tirthankar Ghosal (ORNL), IEEE DCAS 2026. | **PASS** |
| Jaques & Rattew (2025), [L59](literature_survey.md#L59), [L322](literature_survey.md#L322) | *"QRAM: A Survey and Critique"*, *Quantum* 9, 1922 (2025) | **Verified real:** *Quantum* 9, 1922 (Dec 2, 2025), DOI `10.22331/q-2025-12-02-1922`, preprint `arXiv:2305.10310`. | **PASS** |
| Larocca, Cerezo et al. (2025), [L161](literature_survey.md#L161), [L377](literature_survey.md#L377) | *Nature Reviews Physics* 7, 174–189 (2025) | **Verified real:** Vol. 7, Issue 4, pp. 174–189, DOI `10.1038/s42254-025-00813-9` (`arXiv:2405.00781`). | **PASS** |
| Cerezo, Larocca et al. (2025), [L163](literature_survey.md#L163), [L378](literature_survey.md#L378) | *Nature Communications* 16, 7907 (2025) | **Verified real:** Vol. 16, Article 7907 (Aug 2025), `arXiv:2312.09121`. | **PASS** |
| Classic Sample: Dürr et al. (2006), Babbush et al. (2021), Niroula et al. (2022), Shaydulin et al. (2024), Kerenidis & Prakash (2022), Ferrari Dacrema (2021/2022), Nembrini (2021/2022), Apers (2022), Dernbach (2019), Chandarana (2022), Zardini (2022/2024), Basheer (2020), Hartnett (2024), Zhang (2018 AAAI/CIKM), Wang (2019 WWW) | Foundational & 2018–2024 papers | **All verified real** with matching authors, venues, arXiv IDs, and main claims (including Dürr et al. 2006 $\Theta(\sqrt{kN})$ $k$-minima bounds, Babbush et al. *PRX Quantum* 2, 010103, Niroula et al. *Sci. Rep.* 12, 17171, Shaydulin et al. *Sci. Adv.* May 2024, Kerenidis & Prakash `arXiv:2202.00054`). | **PASS** |

### 1.2 Flagged Errors Requiring Remediation in `docs/literature_survey.md`

1. **[FAIL — Technical Misstatement] `QMMR-pure` Qubit Count ([L175](literature_survey.md#L175), [L207](literature_survey.md#L207)):**
   - *Current text:* `` `QMMR-pure` (using a $2+1$-qubit SWAP test...) `` and `2+1 qubit SWAP tests trivial in simulation`.
   - *Verified fact:* `arXiv:2612.28510` uses amplitude encoding ($m = \lceil \log_2 d \rceil$ qubits per vector) with a **$(2m + 1)$-qubit** SWAP test (e.g., 21 qubits for 1024-dim BGE embeddings, not 3 qubits!). The variable $m$ was dropped.
   - *Fix:* Replace `$2+1$-qubit` with `$(2m+1)$-qubit` (where $m = \lceil \log_2 d \rceil$) in both L175 and L207.

2. **[FAIL — Wrong Conference Venue] `Li, Wang, & Melucci (2019)` CNM ([L41](literature_survey.md#L41), [L308](literature_survey.md#L308)):**
   - *Current text:* `*ACL*` / `*Proceedings of ACL 2019*`.
   - *Verified fact:* Published at **NAACL-HLT 2019** (*Proceedings of NAACL 2019*), not ACL 2019.
   - *Fix:* Change `ACL` to `NAACL` on L41 and L308.

3. **[FAIL — Wrong Page Range] `Lorenz et al. (2023)` ([L156](literature_survey.md#L156), [L375](literature_survey.md#L375)):**
   - *Current text:* `*JAIR* 76, 135–176`.
   - *Verified fact:* Actual page range is ***JAIR* 76, 1305–1342** (DOI `10.1613/jair.1.14329`).
   - *Fix:* Replace `135–176` with `1305–1342` on L156 and L375.

4. **[FAIL — Wrong Article Number] `Thanasilp et al. (2024)` ([L162](literature_survey.md#L162), [L376](literature_survey.md#L376)):**
   - *Current text:* `*Nature Communications* 15, 5155` (DOI `10.1038/s41467-024-49287-w`).
   - *Verified fact:* Actual article number is **`5200`**, not `5155`.
   - *Fix:* Replace `5155` with `5200` on L162 and L376.

5. **[NEEDS-FIX — Article Number Confused with DOI Suffix] `Uprety, Gkoumas, & Song (2020)` ([L309](literature_survey.md#L309)):**
   - *Current text:* `*ACM Computing Surveys*, 53(5), Article 3402179`.
   - *Verified fact:* Actual citation is **Article 98** (`3402179` is the DOI suffix `10.1145/3402179`).
   - *Fix:* Replace `Article 3402179` with `Article 98`.

6. **[NEEDS-FIX — Mischaracterization & Uncited Acronym Drop] `QLAM`, `QuPID`, `Q-FSRU` ([L177](literature_survey.md#L177)):**
   - *Current text:* Claims these three "predominantly operate as classical quantum-inspired neural layers rather than gate-model quantum algorithms" and omits all three from Section 6.
   - *Verified fact:* `QuPID` (*Quantum Parameter-Efficient Input-Dependent Retrieval Adaptation for Medical RAG*, Ahn et al., `arXiv:2609.33351`, 2026) explicitly uses **data re-uploading parameterized quantum circuits** with local Pauli expectation readouts (classically simulated in training), not merely a classical quantum-inspired layer.
   - *Fix:* Accurately distinguish `QuPID` (data-reuploading PQC simulated classically) from quantum-inspired neural layers, and add complete bibliographic entries to Section 6.

7. **[NEEDS-FIX — Minor Title & Missing Identifier Cleanups]:**
   - `Magann et al. (2022)` ([L356](literature_survey.md#L356)): Exact published *PRL* 129, 250502 title is *"Feedback-Based Quantum Optimization"* (not *"Feedback-Based Algorithm for Quantum Optimization"*).
   - `Zhan et al. (2026)` ([L344](literature_survey.md#L344)): Add `arXiv:2608.20738` and venue **ACM CIKM 2026**.
   - `Makarov & Glybovets (2026)` ([L345](literature_survey.md#L345)): Add `arXiv:2606.30133`.

---

## Part 2: Independent Mathematical & Algorithmic Audit (`docs/novelty_candidates.md`)

### 2(a). Exact Chiral `fSim` Fusion Theorem & Layer 3–4 Sign Audit

**Independent Python Verification (`numpy` + `cirq`):**
- Tested `U_exact = exp(-i * [beta/2*(XX+YY) + alpha/2*(XY-YX) + phi*(n_i n_j)])` vs `U_claimed = (Rz(-zeta/2) x Rz(+zeta/2)) @ FSimGate(sqrt(beta^2+alpha^2), phi) @ (Rz(+zeta/2) x Rz(-zeta/2))` with `zeta = atan2(alpha, beta)` across 50 random $(\beta, \alpha, \phi) \in [-3, 3]^3$:
  - **Max Frobenius error (claimed sign, NO global phase needed): `1.174e-15`** (`< 1e-14`) — **PASS!**
  - Verified `||cirq.unitary(cirq.FSimGate(th, phi)) - FSim(th, phi)|| = 0.0` and `||cirq.unitary(cirq.rz(a)) - Rz(a)|| = 0.0`.
  - Verified exact 1st-order commutator: `|| i[H_XY, H_1] - 0.5*(r_j - r_i)*(XY - YX) || = 0.0`, `(XY - YX)|01> = -2i|10>`, `(XY - YX)|10> = +2i|01>`, and `[XY - YX, n_i n_j] = [XX + YY, n_i n_j] = 0`.
  - Verified exact 2-body commutator: `|| i[H_XY, H_2] - 0.5*(J_jm - J_im)*(XY - YX)_ij n_m || = 0.0` and `|| [N, i[H_XY, H_2]] || = 0.0`.

**CRITICAL DEFECTS FOUND IN LAYER 3–4:**

1. **[FAIL — CRITICAL SIGN BUG!] Single-Qubit Virtual Relevance Phase ([L198](novelty_candidates.md#L198)):**
   - *Document claims:* $\exp(+i\gamma_\ell r_i \hat{n}_i) = R_z^{(i)}(-\gamma_\ell r_i)$.
   - *Mathematical proof & numerical check:* Since $\hat{n}_i = (I - Z_i)/2$,
     $$\exp(+i\gamma_\ell r_i \hat{n}_i) = e^{+i\gamma_\ell r_i / 2}\exp\!\left(-i\frac{\gamma_\ell r_i}{2} Z_i\right) = e^{+i\gamma_\ell r_i / 2}\, R_z^{(i)}(+\gamma_\ell r_i).$$
     - At $\gamma=0.7, r=0.85$: `||exp(+i g r n) - Rz(-g r)||` (up to global phase) = **`0.8291`** (**FAIL**); `||exp(+i g r n) - Rz(+g r)||` = **`1.31e-16`** (**EXACT**).
   - *Consequence:* Implementing `cirq.rz(-gamma * r_i)` while keeping $\phi_{ij} = -\gamma J_{ij}$ **flips the sign of all relevance terms $r_i$ relative to pairwise interactions $J_{ij}$**, causing the circuit to minimize relevance while maximizing $J_{ij}$!
   - *Remediation:* Fix L198 to $R_z^{(i)}(+\gamma_\ell r_i)$ and enforce a unit test in `circuits.py` checking `exp(-i gamma H_C)` against diagonal energies `F(x)`.

2. **[NEEDS-FIX — Mathematical Wording Error] Theorem 3 Prose ([L190](novelty_candidates.md#L190)):**
   - Claims the three generators $(XX+YY)$, $(XY-YX)$, and $\hat{n}_i\hat{n}_j$ "mutually commute between the $\{|00\rangle,|11\rangle\}$ and $\{|01\rangle,|10\rangle\}$ sectors".
   - *Fact:* $\|[X_i X_j + Y_i Y_j,\; X_i Y_j - Y_i X_j]\| = 11.31 \neq 0$! They do **not** commute with each other; rather, both commute with $\hat{n}_i\hat{n}_j$ and preserve the block decomposition $\{|00\rangle,|11\rangle\} \oplus \{|01\rangle,|10\rangle\}$ (acting as $\sigma_x, \sigma_y$ inside the 2D single-excitation block, where any $\beta \sigma_x + \alpha \sigma_y$ rotates to $\tilde{\theta}\sigma_x$ by $\sigma_z$ conjugation).
   - *Fix:* Correct Theorem 3 prose to state block-diagonality + commutation with $\hat{n}_i\hat{n}_j$ and $SU(2)$ azimuthal rotation in the $\{|01\rangle,|10\rangle\}$ subspace.

3. **[NEEDS-FIX — Parameter Count Contradiction & Empirical Necessity of Dressed-$J$ CD] ([L185](novelty_candidates.md#L185) vs [L199](novelty_candidates.md#L199), [L230](novelty_candidates.md#L230), [L339](novelty_candidates.md#L339), [L358](novelty_candidates.md#L358)):**
   - L185 defines **two** CD scalars per layer ($\alpha_{1,\ell}$ and $\alpha_{2,\ell}$), yielding **$4p$** global parameters $(\gamma_\ell, \beta_\ell, \alpha_{1,\ell}, \alpha_{2,\ell})$, yet L199/L230/L339/L358 repeatedly claim **$3p$** global scalars.
   - **Empirical Verification on Trap 1 ($M=8, k=2$, Clustered-$W$):**
     - `no_CD`: $p=1 \implies P(x^*) = 0.009\ (\rho=0.666)$; $p=2 \implies P(x^*) = 0.383\ (\rho=0.761)$.
     - `linear_r_CD` ($\alpha_1$ only, $3p$): $p=1 \implies P(x^*) = 0.011\ (\rho=0.679)$; $p=2 \implies P(x^*) = 0.471\ (\rho=0.816)$.
     - **`dressed_rJ_CD` ($\alpha_1, \alpha_2$, $4p$):** $p=1 \implies \mathbf{P(x^*) = 0.171}\ (\rho=0.706$, **19× over `no_CD`**); $p=2 \implies \mathbf{P(x^*) = 0.526}\ (\rho=0.838)$!
   - *Physical reason:* On Bridge-Synergy traps, gold bridge passages have **lower** standalone $r_i$ than distractors ($r_b = 0.15 < 0.70$), so linear $\alpha_1(r_j - r_i)$ actually pushes amplitude *away* from bridge passages! Only the $J$-dressed term $\alpha_2 \sum_m (J_{jm}-J_{im})\bar{n}_m$ (and analogously a 3-body mean-field term $\alpha_3 \sum_{m<q}(T_{jmq}-T_{imq})\bar{n}_m\bar{n}_q$ for Trap 2!) drives amplitude toward hidden bridges.
   - *Also clarify CCD-QAOA citation ([L179](novelty_candidates.md#L179)):* Explicitly cite Falla & Safro (2026, `arXiv:2605.06858`) and note that by the Jacobi identity, *exact* nested commutators of $H_{XY}$ and diagonal $H_C$ strictly conserve $\hat{N}$; leakage in CCD-QAOA arises only when truncating to non-conserving Pauli operator pools.

---

### 2(b). Stratified Clustered-$W$ Reachability, Symmetry Obstruction & Bucket-Boundary Bias

**Verdict: FAIL — Critical Reachability & Bias Vulnerability at Shallow Depth ($p = 1, 2$)**

We tested Stratified Clustered-$W$ initialization $|\psi_0\rangle = \bigotimes_{b=1}^k |W_{|B_b|}\rangle$ against Full-Dicke $|D_M^k\rangle$ when optimal gold passages land in the **same bucket** vs **different buckets**.

1. **Exact Intra-Bucket Symmetry Obstruction:**
   - Every intra-bucket uniform $|W_m\rangle$ satisfies $\|(H_{\text{clique}}^{(b)} - (m-1)I)|W_m\rangle\| = 0.0$, and any individual intra-bucket partial-iSWAP preserves the exact excitation count (`1`) inside bucket $B_b$.
   - On $M=8, k=2$ with buckets $B_0 = \{0,1,2,3\}, B_1 = \{4,5,6,7\}$ and an 8-ring mixer decomposed into two matchings (`even`: `(0,1),(2,3),(4,5),(6,7)` intra-bucket; `odd`: `(1,2),(3,4),(5,6),(7,0)` containing boundary edges `(3,4),(7,0)`):
     - **`even -> odd` at $p=1$:** `P(1,2) = 0.000000` (**EXACT ZERO**; 2 unreachable interior same-bucket states `(1,2)` and `(5,6)`!) because `even` leaves bucket occupancy frozen at $(1,1)$ and `odd` only crosses boundaries `(3,4)` and `(7,0)` into boundary nodes `{0,3,4,7}`.
     - **`odd -> even` at $p=1$:** Reaches all states (`min_prob = 0.001806`) **ONLY** because $|B_b|=4$ (interior distance from boundary is 1). For $|B_b| = m \ge 6$ (e.g., $M=50, k=8$ where $m \in \{6,7\}$), reaching interior same-bucket pairs on a ring requires at least **$p \ge \lceil (m-2)/2 \rceil$ layers**, and gathering $k$ excitations into a single bucket requires $\Omega(M/2)$ sequential boundary hops!

2. **Measured Bucket-Boundary Bias on Trap 1 ($M=8, k=2$) & Trap 2 ($M=12, k=3$):**

| Benchmark & Gold Placement | Init State | $p=1$ ($E[F]$, $P(x^*)$) | $p=2$ ($E[F]$, $P(x^*)$) | $p=3$ ($E[F]$, $P(x^*)$) |
| :--- | :--- | :---: | :---: | :---: |
| **Trap 1** Cross-bucket `(0,4)` | Clustered-$W$ | `1.339`, `0.045` | `1.487`, `0.297` | `1.624`, **`0.511`** |
| **Trap 1** Cross-bucket `(0,4)` | Full-Dicke | `1.336`, `0.002` | `1.499`, `0.335` | `1.690`, `0.643` |
| **Trap 1** Same-bucket boundary `(0,1)` | Clustered-$W$ | `1.330`, **`0.000`** | `1.399`, `0.141` | `1.458`, **`0.230`** |
| **Trap 1** Same-bucket interior `(1,2)` | Clustered-$W$ | `1.336`, **`0.000`** | `1.350`, **`0.000`** | `1.456`, **`0.223`** |
| **Trap 1** Same-bucket interior `(1,2)` | Full-Dicke | `1.336`, `0.006` | `1.399`, `0.110` | `1.401`, `0.103` |
| **Trap 2** Cross-bucket `(0,4,8)` | Clustered-$W$ (CD) | — | `2.084`, **`0.0268`** | — |
| **Trap 2** Same-bucket `(0,1,2)` | Clustered-$W$ (CD) | — | `2.056`, **`0.0000`** | — |
| **Trap 2** Same-bucket `(0,1,2)` | Full-Dicke (CD) | — | `2.043`, `0.0065` | — |

   - **Impact:** Round-robin stratification by $r_i$ provides **no guarantee** that gold bridge passages land in distinct buckets (e.g., if rank($d_a$) $\equiv$ rank($d_b$) $\pmod k$, they collide in the same bucket, slashing $P(x^*)$ to **exact zero** at $p=1,2$!).

3. **Concrete Remediation for `qbridge_spec.md` & `circuits.py`:**
   - **Fix 1 (Bridge-Aware Max-Cut Bucket Partitioning):** Partition the $M$ passages into $k$ balanced buckets by greedy/spectral **Max-$k$-Cut on the positive-synergy graph $B_{ij}$** (and 3-hop triples $T_{ij\ell}$), explicitly placing bridge-connected passages into **distinct buckets** rather than blind round-robin on $r_i$.
   - **Fix 2 (Inter-Bucket Expander Mixer + Inter-Before-Intra Ordering):** Add a compact $K_k$ quotient / expander matching directly linking every bucket pair ($\binom{k}{2}$ edges; only 6 edges for $k=4$, 28 for $k=8$) AND apply **inter-bucket edges BEFORE intra-bucket edges** in every layer so the initial $|W\rangle^{\otimes k}$ symmetry is immediately broken at $p=1$.
   - **Fix 3 (Adversarial Same-Bucket Stress Test):** Require Phase 1 experiments to report BOTH bridge-aware AND worst-case same-bucket placement metrics!

---

### 2(c). Audit of Theorem 1 (D$k$S & Gap-ETH) and Theorem 2 (Trap Numbers)

1. **Theorem 1 ([L17](novelty_candidates.md#L17), [L42](novelty_candidates.md#L42), [L94–L98](novelty_candidates.md#L94-L98)) — NEEDS-FIX:**
   - Reduction of quadratic MHMF-ES ($r_i=0, R_{ij}=0, B_{ij}\in\{0,1\}$) to Densest $k$-Subgraph (D$k$S) and Bhaskara et al. (STOC 2010) $O(M^{1/4+\epsilon})$ upper bound: **PASS**.
   - **Citation/Bound Error:** L17, L42, L94, L97 state *"under the Gap Exponential Time Hypothesis (Gap-ETH), no polynomial-time algorithm can achieve an $M^{o(1)}$ approximation ratio (Manurangsi, STOC 2017)."*
   - *Verified fact:* Manurangsi's STOC 2017 main published theorem assumes the **standard deterministic Exponential Time Hypothesis (ETH)** — NOT Gap-ETH — and proves no polynomial-time algorithm achieves an **$M^{1/(\log\log M)^c}$**-approximation for some constant $c > 0$. (Saying "no $M^{o(1)}$ approximation" universally overquantifies all $o(1)$ exponents, e.g., $M^{1/\log\log\log M}$; under the stronger **Gap-ETH**, Manurangsi rules out $M^{f(M)}$ for *any* $f(M)\to 0$, and under **Almost-ETH**, $2^{(\log M)^{1-\epsilon}}$ for any $\epsilon>0$.)
   - *Fix:* State the exact STOC 2017 theorem: under **ETH**, no polynomial-time algorithm achieves an $M^{1/(\log\log M)^c}$-approximation for a constant $c>0$ (and under **Gap-ETH**, no $M^{f(M)}$-approximation for any $f(M)\to 0$).

2. **Theorem 2 ([L99–L126](novelty_candidates.md#L99-L126)) — PASS:**
   - All Trap 1 values verified exact: $F_{\text{dist}} = 1.35$, $F_{\text{gold}} = 1.95$; 1-swaps from $\{d_1, d_2\}$ yield $1.30$ and $0.80 < 1.35$.
   - All Trap 2 values verified exact: $F_{\text{dist}} = 2.10$, $F_{\text{gold}} = 3.15$; 1-swaps yield $1.95, 1.47, 1.43 < 2.10$; all 2-swaps yield $1.67, 1.15, 1.28 < 2.10$.

---

### 2(d). Willow 2Q Gate Counts, Live `cirq-google` Gateset & 2D-Grid Routing Audit

**Verdict: FAIL — Resource Table ([L206–L218](novelty_candidates.md#L206-L218)) & Headline Claims ([L27](novelty_candidates.md#L27), [L340–L341](novelty_candidates.md#L340-L341)) Are Severely Optimistic**

1. **Live `cirq-google` 1.8.0 Hardware-Twin Inspection:**
   - **`willow_pink` (105Q):** Native 2-qubit gate is **`CZ` ONLY** (`FSimGateFamily` matching `[CZ]`). Executing `dev.validate_circuit` on `cirq.FSimGate(0.7, 1.1)` **fails with `ValueError: gate not supported`**. Live calibration medians: parallel `CZ` Pauli XEB error = **`0.344%`** (mean `0.409%`), readout `p00 = 0.37%`, `p11 = 1.06%`, `T1 = 70.2 us`.
   - **`weber` (53Q) & `rainbow` (23Q):** Neither supports arbitrary continuous `FSimGate(theta, phi)` (`weber` accepts `CZ`/`SYC`/`ISWAP**0.5`; `rainbow` accepts `[CZ, ISWAP**0.5, ISWAP**-0.5, SYC]`, rejecting `FSimGate(0.7, 1.1)` with `ValueError`).
   - **Native Compilation Costs (`cirq.optimize_for_target_gateset`):**
     - `FSimGate(theta, phi)` $\to$ **`3 CZ`** (`CZTargetGateset`), `3 sqrt(iSWAP)`, `6 SYC`.
     - `FSimGate(theta, 0)` (Clustered-$W$ prep) $\to$ **`2 CZ`**.
     - `ZZPowGate(t)` $\to$ `2 CZ`, and fused `SWAP + ZZPowGate(t)` (Harrigan Penalty-QUBO network) $\to$ **`3 CZ`**.
     - *(Note: On `CZ`-native `willow_pink`, Theorem 3 STILL provides a real savings — compiling fused XY+CD+ZZ in `3 CZ` instead of `4 CZ` for unfused XY+ZZ, with 0 extra `CZ` for CD — but it is **NOT** "1 two-qubit gate per edge" on `willow_pink`!)*
   - Also note: the doc's `0.14%` error rate is Google Willow **Chip 2's** fixed iSWAP-like random-circuit-sampling gate (Dec 2024), NOT arbitrary continuous $(\theta,\phi)$ `FSimGate` and NOT `willow_pink`'s `CZ` calibration (`0.344%`).

2. **Real 2D-Grid SWAP Routing Benchmark (`cirq.RouteCQC` on `willow_pink` 105Q grid, $\Delta$-regular sparse IR graphs):**

| Scale $(M, k, p, \Delta)$ | Doc Claim: Ideal `fSim` / Fid | Doc Claim: 2D `fSim` ($1.8\times$) / Fid | **Actual `RouteCQC`:** Logical + SWAPs | **Idealized Continuous `fSim`** (1-gate SWAP, $0.14\%$) | **Fixed-2Q `fSim`** (3-gate SWAP, $0.14\%$) | **Actual `willow_pink` `CZ` Compiled** (Gates, Depth, Fid @ $0.344\%$) | **Harrigan Penalty-QUBO** (`3 CZ`/pair/layer) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(12, 3, 2, 4)** | 57 / 85.2% | 95 / 80.8% | 57 + **87 SWAP** | 144 (`2.53x`) / **75.4%** | 318 (`5.58x`) / 59.1% | **384 `CZ`** (d=567) / **24.4%** | 396 `CZ` |
| **(16, 4, 2, 4)** | 76 / 80.7% | 127 / 75.2% | 76 + **153 SWAP** | 229 (`3.01x`) / **65.2%** | 535 (`7.04x`) / 42.4% | **635 `CZ`** (d=623) / **10.0%** | 720 `CZ` |
| **(20, 4, 2, 5)** | 116 / 74.3% | 196 / **66.4%** | 116 + **278 SWAP** | 394 (`3.40x`) / **50.3%** | 950 (`8.19x`) / 23.1% | **1,130 `CZ`** (d=1281) / **1.8%** | **1,140 `CZ`** |
| **(24, 5, 3, 5)** | 199 / 64.4% | 343 / **52.6%** | 199 + **366 SWAP** | 565 (`2.84x`) / **38.6%** | 1,297 (`6.52x`) / 13.8% | **1,577 `CZ`** (d=1839) / **0.37%** | 2,484 `CZ` |
| **(50, 8, 3, 6)** | 492 / 35.9% | 852 / **21.7%** | 492 + **1,089 SWAP** | 1,581 (`3.21x`) / **7.8%** | 3,759 (`7.64x`) / 0.4% | **4,581 `CZ`** (d=3239) / **$9.6 \times 10^{-8}$** | 11,025 `CZ` |

   - **CRITICAL ENGINEERING REALIZATION:**
     1. Claiming **21.7% raw 2D Willow fidelity at $(M=50, k=8, p=3)$** is **falsified** even under idealized continuous `fSim` with 1-gate SWAP (`FSim(pi/2, pi) == SWAP`, verified to `3.57e-16`), where real routing yields **7.8%** — and collapses to **$9.6 \times 10^{-8}$** on actual `CZ`-native `willow_pink`!
     2. Worse yet, at $(M=20, k=4, p=2)$, **un-embedded random-layout `Q-BRIDGE` takes 1,130 `CZ` gates on `willow_pink` — virtually TIED with Harrigan SWAP-network Penalty-QUBO (`1,140 CZ`)!**
     3. **Table omits ALL 3-hop $T_{ij\ell}$ gates:** On `willow_pink` ($M=20$), routing just 10 random 3-hop `ZZZ` gadgets adds **150 `CZ` gates per layer (`15.0 CZ`/triple/layer)**!
   - **Mandatory Remediation for `qbridge_spec.md` & `qvm_runner.py`:**
     - **Use 2D-Grid-Aware Layout & Planar/Grid-Native `E_mix`:** Place strongly coupled bridge/redundancy pairs onto **adjacent 2D grid qubits** (via spectral/force-directed grid embedding) and make the mixer `E_mix` **strictly 2D-grid nearest-neighbor** (0 SWAPs for mixing!), routing ONLY the very few ($O(k)$) non-adjacent high-synergy bridge/3-hop edges! That preserves a genuine $3\times\text{–}6\times$ `CZ`-gate advantage over Penalty-QUBO on `willow_pink` at $M = 12\text{--}24$.
     - Report **both** (a) actual compiled `willow_pink` `CZ` gate counts & QVM noisy fidelity (the honest primary metric), and (b) clearly labeled *projected continuous-`fSim` hardware* estimates using real `RouteCQC` SWAP counts (never hardcoded `1.8x`).

---

### 2(e). Hidden Vulnerabilities & Algorithmic Falsification Checks

1. **[FAIL — Impossible 2-CZ Claim for `ZZZ` Phase Gadget] ([L163](novelty_candidates.md#L163)):**
   - *Document claims:* $\exp(-i\theta Z_i Z_j Z_\ell)$ compiles into `4 CNOTs (or 2 CZ + single-qubit ladders) and 1 Rz gate`.
   - *Refutation:* 4-CNOT ladder achieves `err = 2.22e-16`, whereas optimizing arbitrary `SU(2)` 1Q layers around **2 `CZ` gates** yields minimum achievable Frobenius error **`2.209`** (mathematically impossible with 2 `CZ`s!). The true minimum is **4 `CNOT` / 4 `CZ` gates** (plus up to 3 pairwise $ZZ$ terms from expanding $\hat{n}_i\hat{n}_j\hat{n}_\ell$, plus 2D-grid SWAPs since a 3-cycle cannot exist on a bipartite square grid: measured **15.0 `CZ`/triple/layer** on `willow_pink` at $M=20$).
   - *Fix:* Remove `(or 2 CZ + single-qubit ladders)` and account explicitly for 4 `CZ` + 2D routing cost per 3-hop triple.

2. **[FAIL — Overstated Classical QUBO Quadratization Penalty] ([L136](novelty_candidates.md#L136)):**
   - *Document claims:* Quadratizing $T_{ij\ell} x_i x_j x_\ell$ requires "extra ancilla qubits and even larger Rosenberg penalties".
   - *Refutation:* Because 3-hop chain closure is **attractive** (maximizing $+T_{ij\ell} x_i x_j x_\ell \iff$ minimizing $-T_{ij\ell} x_i x_j x_\ell$ with $T_{ij\ell} > 0$), the **Freedman–Drineas (2005) exact gadget**
     $$\min_{z \in \{0,1\}} -T_{ij\ell}\,z\,(x_i + x_j + x_\ell - 2) = -T_{ij\ell}\,x_i x_j x_\ell$$
     is **exact across all 8 bitstrings (`max err = 0.0`)** with 1 auxiliary variable and **ZERO penalty multiplier inflation**! (Rosenberg penalties are needed only for repulsive/positive cubics in minimization.)
   - *Fix:* Acknowledge Freedman–Drineas exact linearization for attractive 3-hop terms; note that `Q-BRIDGE`'s true advantage is avoiding auxiliary qubits on qubit-constrained QPUs (0 ancillas vs $|\mathcal{T}|$ ancillas).

3. **[FAIL — Classical Tabu Search Easily Beats Shallow `Q-BRIDGE` on Trap 2; Noiseless Penalty-QUBO Beats Sparse `Q-BRIDGE` on Tiny $M=8$ Trap 1]:**
   - **Trap 2 ($M=12, k=3$, max $F=3.15$, distractor plateau $F=2.10$) Head-to-Head:**

| Solver | Cross-Bucket `(0,4,8)` $P(x^*)$ | Same-Bucket `(0,1,2)` $P(x^*)$ | Notes / Wall Time |
| :--- | :---: | :---: | :--- |
| **`Q-BRIDGE` (Clust-$W$, linear CD, $p=2$)** | `0.0268` ($\rho_{\text{raw}}=0.662$) | **`0.0000`** ($\rho_{\text{raw}}=0.653$) | $\rho_{\text{raw}} < 0.667$ (below distractor plateau!); hits $x^*$ only via multi-shot sampling (`TTS_99 ~ 170` cross, $\infty$ same) |
| **Full-Dicke XY-QAOA (CD, $p=2$)** | `0.0142` ($\rho_{\text{raw}}=0.658$) | `0.0065` ($\rho_{\text{raw}}=0.648$) | No zero-reachability failure |
| **1-Swap Metropolis SA (100 reads $\times$ 200 steps)** | `0.090` | `0.030` | Pure Python, 130–700 ms |
| **`dwave` SimulatedAnnealing (100 reads, Freedman–Drineas)** | `0.030` (100% feas) | `0.030` (100% feas) | C++ backend, **3–9 ms** |
| **`dwave` TabuSampler (50 reads, Freedman–Drineas)** | **`0.860`** (100% feas) | **`0.920`** (100% feas) | C++ backend, ~300 ms (**32× higher $P(x^*)$ than `Q-BRIDGE`!**) |

   - **Noiseless Trap 1 ($M=8, k=2, p=2$) Warning:** Exact un-Trotterized Penalty-QUBO X-QAOA achieves **`P(x*) = 0.968` (`E[F|feas] = 1.950`)** vs `Q-BRIDGE`'s **`P(x*) = 0.526` (`E[F] = 1.634`)** because Penalty-QUBO applies the exact all-to-all $K_8$ cost Hamiltonian and exact alternating mixer, whereas sparse fused `Q-BRIDGE` drops non-$E_{\text{mix}}$ couplings and uses 1st-order fused Trotterization.
   - **Strategic Remediation:**
     1. **Never frame Phase 1/2 as "beating Tabu/CP-SAT on $M \le 24$ wall-clock speed or hit rate"!** Frame $M \le 24$ honestly as exact prototype verification + **noisy hardware-twin separation over Penalty-QUBO and Full-Dicke QAOA** (at equal 2Q gate budget on `willow_pink`/`weber`) + **retrieval accuracy separation over classical polynomial IR heuristics (BM25/Dense/Top-$k$/Greedy MMR)**.
     2. In `qbridge_spec.md` Phase 1 Go/No-Go ([L380](novelty_candidates.md#L380)), clarify whether the Penalty-QUBO comparison is at **equal 2Q gate count / noisy QVM** (where `Q-BRIDGE` wins) vs equal $p$ noiseless (where all-to-all Penalty-QUBO can win at tiny $M=8$!), and add **3-body mean-field CD dressing** $\alpha_3 \sum (T_{jmq}-T_{imq})\bar{n}_m\bar{n}_q$ so CD actually sees 3-hop Trap 2!

4. **[NEEDS-FIX — Stage-2 Chiral CTQW Classical Complexity Off by $M\times$] ([L21](novelty_candidates.md#L21), [L262](novelty_candidates.md#L262), [L363](novelty_candidates.md#L363)):**
   - Single-vector `scipy.sparse.linalg.expm_multiply(-1j * H * t, v0)` on $V=500, |E|=2000$ runs in **`2.78 ms`** ($O(|E| \cdot \|H\| T)$).
   - However, computing the full pairwise matrix $B_{ij}^{\text{chiral}} = \max_{t \in \mathcal{T}} |\langle d_j | e^{-i H t} | d_i \rangle|^2$ ([L262](novelty_candidates.md#L262)) requires propagating **$M$ separate basis vectors $|d_i\rangle$** across $|\mathcal{T}|$ time points: true complexity is **$O(M \cdot |E_{\text{bip}}| \cdot \|H\| T)$** (~50–150 ms for $M=20\text{--}50$, or $O(V^3)$ via one dense eigendecomposition for $V \le 500$), NOT $O(|E|\cdot T) < 2\text{ ms}$.
   - *Fix:* Correct complexity to $O(M \cdot |E_{\text{bip}}| \cdot \|H\| T)$ (or $O(V^3)$ eigendecomposition) and update wall-time estimate to ~10–100 ms.

5. **[NEEDS-FIX — Unverified Citation in `novelty_candidates.md`] ([L261](novelty_candidates.md#L261)):**
   - Cites `Frigerio et al. 2022; Phys. Rev. A 2026` for Swift Chiral Quantum Walks.
   - *Verified fact:* Frigerio & Paris's *"Swift chiral quantum walks"* was published in ***Linear Algebra and its Applications* 673, 28–45 (2023)** (`arXiv:2207.05168`, July 2022), **not** *Phys. Rev. A 2026*.
   - *Fix:* Replace `Frigerio et al. 2022; Phys. Rev. A 2026` with `Frigerio & Paris (2023, Linear Algebra Appl. 673, 28–45; arXiv:2207.05168)`.

---

## Mandatory Pre-Implementation Remediation Checklist

Before implementing `src/qbridge/` or citing Phase-1 numbers in any downstream spec/paper, owners must apply these exact fixes:

- **`lit-survey` (`docs/literature_survey.md`):**
  1. Fix `QMMR-pure` from `$2+1$-qubit` to `$(2m+1)$-qubit` (L175, L207).
  2. Fix CNM venue `ACL 2019` $\to$ `NAACL 2019` (L41, L308).
  3. Fix Lorenz et al. JAIR pages `135–176` $\to$ `1305–1342` (L156, L375).
  4. Fix Thanasilp et al. Nat. Comm. article `5155` $\to$ `5200` (L162, L376), Uprety article `3402179` $\to$ `98` (L309), Magann title (L356), `QuPID` characterization + citations (L177), and add missing arXiv IDs for Zhan (`arXiv:2608.20738`, CIKM 2026) and Makarov (`arXiv:2606.30133`).
- **`novelty-designer` (`docs/novelty_candidates.md` & `docs/qbridge_spec.md`):**
  1. **CRITICAL:** Fix virtual relevance gate sign $R_z^{(i)}(-\gamma_\ell r_i) \to R_z^{(i)}(+\gamma_\ell r_i)$ (L198).
  2. **CRITICAL:** Fix Stratified Clustered-$W$ same-bucket reachability failure via **bridge-aware Max-$k$-Cut bucket assignment** + **$K_k$/expander inter-bucket mixer applied BEFORE intra-bucket edges**; keep Full-Dicke as ablation and test same-bucket traps explicitly.
  3. **CRITICAL:** Recompute hardware gate/fidelity table for **actual `willow_pink` `CZ`-native gateset (`3 CZ`/`FSim`, `0.344%` error) + real `cirq.RouteCQC` SWAP counts + 3-hop `ZZZ` (`4 CZ` + routing)**, and enforce **2D-grid-aware qubit layout + grid-nearest-neighbor mixer** so `Q-BRIDGE` genuinely beats Harrigan Penalty-QUBO (`1,140 CZ`) at $M=20$ on `willow_pink`.
  4. Standardize to **$4p$ (or $5p$ with 3-body mean-field) dressed CD parameters** ($\alpha_1, \alpha_2[, \alpha_3]$), fix `2 CZ` `ZZZ` claim $\to$ `4 CZ`, acknowledge Freedman–Drineas exact attractive-cubic quadratization, tighten Theorem 1 (ETH vs Gap-ETH), fix Stage-2 pairwise CTQW complexity to $O(M|E|T)$, fix Frigerio & Paris (2023) citation, and set honest anti-hype claims relative to `dwave.samplers.TabuSampler`.
