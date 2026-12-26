# Publishable Novelty Research, 2020–2026 Prior-Art Audit, and Experimental Blueprint
## Empirically Testing the Single Manifold Hypothesis vs. Stratified / Singular Geometry on Real Microscopic Data

---

## Executive Summary & Verdict

A ruthless audit of the **2020–2026** literature at the intersection of microscopic physics datasets (LHC collider jets, real quantum hardware bitstrings, quantum tomography) and modern geometric/topological manifold diagnostics reveals **two critical findings**:

1. **Where We Would Have Been Scooped (Avoided via Prior-Art Audit):**
   * *Global intrinsic dimension of collider events* was already measured by **Komiske, Metodiev, & Thaler (2019 *PRL*, 2020 *PRD/JHEP*)** via global Energy Mover's Distance (EMD) correlation dimension $\dim(Q)$, and extended to simulated 100D single-particle BSM searches by **D'Agnolo, Glioti, Rigo, & Valenti (Nov 2025, `arXiv:2511.20760`)**.
   * *Global Hamming intrinsic dimension on real Google Sycamore and cold-atom bitstrings* was already published/accepted by **Golubev, Iakovlev, & Mazurenko (2026 *Phys. Rev. A*, `arXiv:2606.04558`)**, while nonequilibrium **Binary Intrinsic Dimension (BID)** was studied by **Verdel, Bhakuni, & Acevedo (2025 *Phys. Rev. E*, `arXiv:2505.01119`)**.
   * *Global Vietoris–Rips persistent homology on individual jets* for supervised tagging was already studied by **Beuria (2023 *PLB*)** and **Mittal (2026)**.
   * *Purely mathematical proof of Whitney $(b)$-regularity for mixed density matrices $\mathcal{D}(\mathcal{H})$* just appeared in **Jordan, Pflaum, & Rudolph (Oct 2026, `arXiv:2610.02773`)**.

2. **The 100% Unoccupied, Highest-Impact Publishable Frontier (Recommended Flagship Experiment):**
   > **Flagship Proposal (Rank #1): *Empirical Discovery of Whitney Stratification and IRC Prong-Splitting Singularities in the Metric Space of Real LHC Collider Jets***
   >
   > **Target Venues:** *Physical Review Letters* / *Physical Review D* / *SciPost Physics* / *Machine Learning: Science and Technology (MLST)* / *NeurIPS AI4Science*

   **Core Novelty:** Prior collider studies computed only a *single global average dimension* (which averages away stratification) or *global per-jet constituent TDA* (ignoring the geometry of the *space of jets itself*). Conversely, modern geometric-ML singularity and local-dimension breakthroughs—**punctured-annulus local persistent homology / Euclidicity** (Stolz et al. 2020 *PNAS*; von Rohrscheidt & Rieck 2023 *ICML*), **Union-of-Manifolds heterogeneity tests** (Brown et al. 2023 *ICLR*), **multi-scale local GRIDE** (Denti et al. 2022 *Sci. Rep.*), and **diffusion/score-based Local Intrinsic Dimension (FLIPD / Normal-Bundle SVD)** (Kamkari et al. 2024 *NeurIPS Spotlight*; Stańczuk et al. 2024 *ICML*)—have **NEVER** been applied to the **Energy Mover's Distance (EMD) metric space or IRC-safe kinematic space of real LHC collider jets (CMS 2011A Open Data + JetNet $g,q,W,Z,t$)**.

   **Deep Link to Report 02 ($H_3$):** Perturbative QCD predicts that the space of particle jets is **not** a smooth single manifold, but a **Whitney-stratified space** indexed by resolved parton prongs ($\mathcal{M}_{1\text{-prong}} \subset \mathcal{M}_{2\text{-prong}} \subset \mathcal{M}_{3\text{-prong}} \subset \dots$), glued along **infrared-and-collinear (IRC) singular boundaries** ($p_{T,\text{soft}} \to 0$ or $\Delta R_{ij} \to 0$). Executing a 3-estimator convergent geometric–topological battery on a single 96GB `NVIDIA RTX PRO 6000 Blackwell` GPU (~25–40 min wall clock, < 2 GB disk) provides the **first rigorous empirical test of the Single Smooth Manifold Hypothesis vs. Stratified Space Hypothesis at the $10^{-18}\text{–}10^{-19}\text{ m}$ collider scale**, cleanly isolating true QCD stratification from finite-sample noise and detector smearing (real CMS Data vs. CMS Sim vs. CMS Gen vs. JetNet).

   *Epistemic Hygiene (Unified 4-Level Taxonomy from Reports 01–04):* This experiment rigorously tests **Layer C** (empirical collider data manifold) as a direct geometric readout of **Layer B2 / QCD multi-parton phase-space stratification**—explicitly making **zero** conflated claims about **Layer A** (Planck-scale Lorentzian spacetime smoothness).

---

## 1. Exhaustive 2020–2026 Prior-Art Gap Matrix

Every paper below was independently verified via web search for exact authors, year, venue, arXiv ID, methodology, and scope.

| Track | Reference (Verified) | Dataset / Domain | Geometric / Topological Tool Used | Exact Gap / What Remains UNOCCUPIED |
| :--- | :--- | :--- | :--- | :--- |
| **A (LHC Jets)** | **Komiske, Metodiev, & Thaler** (2019 *PRL* 123, 041801; 2020 *PRD* 101, 034009; 2020 *JHEP*, `arXiv:2004.04159`) | Real CMS 2011A Open Data + simulated jets | **Global** Grassberger–Procaccia correlation dimension $\dim(Q)$ in EMD metric space | Computed only a *single global ensemble average* $\dim(Q)$; never measured *per-jet* local intrinsic dimension (LID) heterogeneity, Union-of-Manifolds multimodality, or *local topological singularities* at IRC prong boundaries. |
| **A (LHC Events)** | **D'Agnolo, Glioti, Rigo, & Valenti** (Nov 2025, `arXiv:2511.20760`) | Simulated 100D single-particle collider events (BSM benchmarks) | **Global** nearest-neighbor intrinsic dimension shift for model-independent BSM searches | Simulated data only (no real CMS Open Data detector-vs-truth audit); global ID shift only; no EMD metric space, no diffusion-score LID (FLIPD), no punctured-annulus singularity / Euclidicity detection. |
| **A (LHC TDA)** | **Beuria** (2023 *PLB* & follow-ups); **Mittal** (2026) | Simulated LHC multi-lepton events / quark-gluon jets | **Global** Vietoris–Rips persistent homology ($H_0, H_1$) & Forman–Ricci curvature *inside individual jets/events* for classification | Computed topology of *particles inside one jet* (feature engineering for tagging), NOT the local neighborhood topology / Whitney stratification of the *ambient space of jets* itself. |
| **A / ML Theory** | **Stolz, Tanner, Harrington, & Nanda** (2020 *PNAS* 117, 19664, `arXiv:1908.09397`); **von Rohrscheidt & Rieck** (2023 *ICML*, PMLR 202, 35175, `arXiv:2210.00069`) | Synthetic pinched/intersecting manifolds, cyclo-octane molecular conformations, images | **Local persistent (co)homology** on punctured balls/annuli; **Euclidicity** & Persistent Intrinsic Dimension (PID) | **Zero applications** to LHC collider jet spaces (EMD or IRC-safe kinematic manifolds) or real quantum hardware state/bitstring ensembles. |
| **A / ML Theory** | **Brown et al.** (2023 *ICLR*); **Kamkari et al.** (2024 *NeurIPS Spotlight*, FLIPD); **Stańczuk et al.** (2024 *ICML*) | Image datasets (MNIST, CIFAR, ImageNet, Stable Diffusion); conceptual mention of calorimeter showers | Union-of-Manifolds LID variance; **FLIPD** (Fokker–Planck diffusion LID); **Diffusion Normal-Bundle SVD** | Motivated by physics/calorimeters, but **never applied** to real CMS Open Data or JetNet jets to measure prong-stratified LID or cross-validate diffusion LID against exact optimal-transport EMD local GRIDE & Euclidicity. |
| **B (Quantum Hardware)** | **Mendes-Santos et al.** (2021 *PRX* 11, 011040; *PRX Quantum* 2, 030332); **Verdel, Bhakuni, & Acevedo** (2025 *PRE*, `arXiv:2505.01119`) | Simulated QMC/MC spin models & nonequilibrium classical/quantum spin dynamics | Global TwoNN ID & **Binary Intrinsic Dimension (BID)** | Primarily *simulated* spin configurations; global average ID without local manifold breakdown / Euclidicity or QEC syndrome comparison. |
| **B (Quantum Hardware)** | **Golubev, Iakovlev, & Mazurenko** (2026 *Phys. Rev. A*, `arXiv:2606.04558`) | **Real Google Sycamore** bitstrings, cold-atom simulators, NQS | Global expected nearest-neighbor **Hamming distance scaling** $\to$ effective global ID | **Directly covers global Hamming ID on Sycamore & cold atoms!** Leaves open: Willow/Sycamore QEC syndromes, Rydberg $\mathbb{Z}_2$ spin-liquid phase stratification, and local non-manifold singularity tests (though discrete Hamming ties are noisy). |
| **C (Density Matrices $\mathcal{D}(\mathcal{H})$)** | **Grabowski, Kuś, & Marmo** (2005 *J. Phys. A* 38, 10217); **Jordan, Pflaum, & Rudolph** (Oct 2026, `arXiv:2610.02773`) | Pure mathematical physics (finite-$n$ Hermitian / density operator algebras) | Analytic rank stratification $\dim_{\mathbb{R}} \mathcal{D}^k = 2nk - k^2 - 1$ & rigorous proof of **Whitney $(b)$-regularity** | **100% theoretical to date.** Zero empirical/computational papers testing whether real quantum hardware tomography / reduced density matrices recover $2nk - k^2 - 1$ or exhibit empirical Euclidicity collapse at $\partial\mathcal{D}(\mathcal{H})$ under decoherence vs. finite-shot noise. |

---

## 2. Ranked Top 3 Candidate Publishable Experiments

We rank the three strongest genuinely novel experiments by **(i) Unoccupied Novelty Strength**, **(ii) Signal-to-Noise & Mathematical Cleanliness**, **(iii) Genuine Leverage of the 96GB RTX PRO 6000 Blackwell GPU**, and **(iv) Reproducible Execution Within 30–60 Minutes**.

### Rank #1 (RECOMMENDED FLAGSHIP): *Empirical Discovery of Whitney Stratification and IRC Prong-Splitting Singularities in the Metric Space of Real LHC Collider Jets*
* **Track / Layer Tested:** Track A — **Layer C** (empirical jet data space) directly diagnosing **Layer B2 / perturbative QCD multi-parton phase-space stratification**.
* **Datasets (100% Public, Real + Benchmark Truth/Sim):**
  1. **MOD CMS 2011A Open Data Jets** (`doi:10.5281/zenodo.3340205`, real LHC $\sqrt{s}=7\text{ TeV}$ proton–proton detector jets + paired CMS Monte Carlo `Sim` detector-simulated and `Gen` truth-level jets!).
  2. **JetNet** (`doi:10.5281/zenodo.6975118`, standardized 5-class high-$p_T$ jets: gluon $g$, light quark $q$, 2-prong $W$, 2-prong $Z$, and 3-prong top $t$ jets — providing controlled multi-prong strata!).
* **Why Rank #1:**
  * **Zero prior-art overlap** across 2020–2026 (verified above).
  * **Continuous, tie-free metric space:** Unlike discrete binary bitstrings $\{0,1\}^N$ (where integer Hamming distance ties degrade ratio-based LID and local persistent homology), both the **EMD metric space** and **IRC-safe Energy Flow Polynomial (EFP) / Lund-plane coordinates** are continuous, physically invariant, and tailor-made for **GRIDE**, **FLIPD / Diffusion Normal-Bundle SVD**, and **punctured-annulus Euclidicity**.
  * **Built-in real-vs-truth confounder killer:** Having *real CMS 2011A Data* alongside *CMS Sim (detector)*, *CMS Gen (truth)*, and *JetNet ($g,q,W,Z,t$)* lets us directly test whether detector resolution smears away UV singularities while preserving meso-scale QCD/resonance stratification—turning a potential confounder into a publishable physics measurement!
  * **True 96GB GPU showcase:** Exact/Sinkhorn batched pairwise EMD matrices ($20\text{k} \times 20\text{k}$), GPU-accelerated diffusion model training for FLIPD + Stańczuk score-Jacobian SVD, and parallelized local persistent homology over thousands of EMD annuli finish cleanly in **~25–40 minutes** on an RTX PRO 6000 Blackwell.

---

### Rank #2 (HIGH-VALUE COMPLEMENT / SECOND PAPER): *First Empirical Detection of Whitney Rank Stratification ($\dim_{\mathbb{R}} \mathcal{D}^k(\mathcal{H}) = 2nk - k^2 - 1$) and Decoherence Boundary Singularities in Quantum Hardware State Spaces*
* **Track / Layer Tested:** Track C — Direct empirical test of **Layer B2** (quantum state-space stratification) via **Layer C** tomography ensembles.
* **Datasets:**
  1. **Innsbruck 10-/20-qubit Trapped-Ion Randomized Measurements** (Brydges et al. 2019, `doi:10.5281/zenodo.2527010`) — reconstructing thousands of empirical 1-, 2-, and 3-qubit reduced density matrices $\rho_A(t)$ across all $\binom{N}{m}$ subsystems and quench evolution times $t$, tracing physical entanglement/decoherence trajectories from near-pure ($k\approx 1$, $\dim = 2n-2$) into higher-rank strata ($k > 1$, $\dim = 2nk - k^2 - 1$).
  2. **Barreto & Lidar (2026 *PRA*) Shadow Tomography** (`doi:10.5281/zenodo.18625394`) + controlled **GPU-simulated Lindblad open-system twin** (matching experimental shot budgets to separate physical decoherence stratum-crossing from finite-shot eigenvalue broadening).
* **Why Rank #2 (Honest Trade-Off):**
  * Extraordinary timeliness right after **Jordan, Pflaum, & Rudolph (Oct 2026, `arXiv:2610.02773`)** proved Whitney $(b)$-regularity mathematically.
  * *Primary Risk:* Real experimental tomography datasets have finite shot noise ($N_{\text{shots}} \sim 10^2\text{–}10^4$ per setting), which perturbs zero eigenvalues of rank-$k$ boundary states by $O(1/\sqrt{N_{\text{shots}}})$—requiring ultra-careful shot-noise deconvolution / MLE boundary-projection controls to avoid mistaking MLE projection artifacts for true Whitney boundary singularities. (Still an awesome optional follow-up or companion study!)

---

### Rank #3 (CONDITIONAL / HIGHEST PRIOR-ART CROWDING): *Cross-Regime Manifold Breakdown vs. Porter–Thomas Dissolution Across Real Quantum Hardware Bitstrings (Rydberg $\mathbb{Z}_2$ Spin Liquid vs. Sycamore RCS vs. Willow/Sycamore QEC Syndromes)*
* **Track / Layer Tested:** Track B — **Layer C** measurement bitstrings probing **Layer B2** area-law compression vs. chaotic scrambling vs. topological error correction.
* **Datasets:** Harvard 219-atom Rydberg (`doi:10.7910/DVN/BDCTRX`), Google Sycamore RCS (`doi:10.5061/dryad.k6t1rj8`), Google Sycamore/Willow surface-code syndromes (`zenodo.6804040` / `13273331`).
* **Why Rank #3 (Honest Risk Assessment):**
  * **Golubev, Iakovlev, & Mazurenko (2026 *PRA*, `arXiv:2606.04558`)** already took the low-hanging fruit of nearest-neighbor Hamming ID on Sycamore + cold-atom data, and **Verdel, Bhakuni, & Acevedo (2025 *PRE*)** already studied BID.
  * Discrete Hamming distances $\{0, 1, \dots, N\}$ suffer from massive **distance ties** ($r_2 / r_1 = 1$), breaking continuous ratio estimators (TwoNN/GRIDE) and making punctured-annulus local persistent homology highly sensitive to arbitrary tie-breaking jitter.
  * *Verdict:* Only worth pursuing if specifically focused on **Willow/Sycamore QEC syndrome homology vs. logical error rates**, NOT as the primary manifold-hypothesis breakdown paper.

---

## 3. Complete Mathematical & Experimental Blueprint for Flagship Experiment (Rank #1)

### 3.1 Theoretical Foundation: Why QCD Jet Space Must Be a Whitney-Stratified Space, Not a Smooth Manifold

Consider a collider jet represented as an energy flow $\mathcal{E} = \sum_{i=1}^{M} p_{T,i}\,\delta_{(y_i,\phi_i)}$ on the detector rapidity–azimuth cylinder $(y, \phi)$, equipped with the **Energy Mover's Distance** (Komiske, Metodiev, & Thaler 2019 *PRL*):
$$\text{EMD}_{\beta, R}(\mathcal{E}, \mathcal{E}') = \min_{\{f_{ij} \ge 0\}} \sum_{i,j} f_{ij} \left(\frac{\Delta R_{ij}}{R}\right)^\beta + \left|\sum_i p_{T,i} - \sum_j p'_{T,j}\right|,$$
with standard transport constraints $\sum_j f_{ij} \le p_{T,i}$, $\sum_i f_{ij} \le p'_{T,j}$, $\sum_{i,j} f_{ij} = \min(p_T, p'_T)$ (and normalized dimensionless variant $\widehat{\text{EMD}}$ using momentum fractions $z_i = p_{T,i}/p_{T,\text{jet}}$ to quotient out trivial $p_T$-scaling fibers!).

In perturbative QCD, an idealized $N$-parton hard configuration inside a jet of fixed total $p_T$ and centered axis $(y_J, \phi_J)$ spans a manifold stratum $\mathcal{M}_N$ of dimension $3N - 4$ (or $2N - 2$ in collinear limit). Crucially, **$\mathcal{M}_{N-1}$ lies in the singular boundary $\partial \overline{\mathcal{M}}_N$** via two IRC limits:
1. **Soft emission boundary:** $z_N \to 0$ collapses a 3-prong configuration smoothly onto the 2-prong stratum;
2. **Collinear splitting boundary:** $\Delta R_{ab} \to 0$ merges two prongs into one.

Therefore, the physical space of resolved energy flows is a **nested Whitney-stratified space**:
$$\mathcal{M}_1 \;\subset\; \overline{\mathcal{M}}_2 \;\subset\; \overline{\mathcal{M}}_3 \;\subset\; \cdots \;\subset\; \mathcal{X}_{\text{jets}},$$
where boosted heavy Standard Model resonances ($W/Z \to q\bar{q}'$ populating $\mathcal{M}_2$; $t \to bq\bar{q}'$ populating $\mathcal{M}_3$) concentrate on **higher-dimensional multi-prong strata** intersecting the steeply falling QCD continuum ($\mathcal{M}_1 \to \mathcal{M}_2 \to \dots$ governed by Sudakov soft-collinear radiation).

---

### 3.2 Sharp Main Hypotheses ($H_1$) & Quantitative Null Hypotheses ($H_0$)

#### Main Hypotheses (Predicting Stratified / Singular Manifold Breakdown)
* **$H_{1a}$ (Union-of-Manifolds Local Dimension Stratification):**
  Real LHC jets (CMS 2011A Open Data) and multi-topology jets (JetNet $g,q,W,Z,t$) **reject the Single Smooth Manifold Hypothesis**: per-jet Local Intrinsic Dimension $\text{LID}(x)$—measured independently via (i) GPU-exact/Sinkhorn EMD **local GRIDE** and (ii) **diffusion-score FLIPD / Stańczuk normal-bundle SVD** in IRC-safe EFP space—exhibits strongly non-trivial spatial heterogeneity (excess variance $\sigma^2_{\text{LID}} \gg \sigma^2_{\text{null}}$, $p < 10^{-6}$) that **monotonically tracks physical prong stratification** at matched jet $p_T$:
  $$\mathbb{E}[\text{LID}(q)] \;<\; \mathbb{E}[\text{LID}(g)] \;<\; \mathbb{E}[\text{LID}(W, Z)] \;<\; \mathbb{E}[\text{LID}(t)]$$
  (or at fixed energy-resolution scale $Q$, cleanly separates 1-, 2-, and 3-prong strata, with **positive cross-estimator rank correlation** $\rho_S(\text{LID}_{\text{EMD-GRIDE}}, \text{LID}_{\text{FLIPD}}) > 0.6$).
* **$H_{1b}$ (Local Topological Singularity Concentration at IRC Prong-Splitting Boundaries):**
  Computing the multi-scale **punctured-annulus local persistent homology (*Euclidicity* score $\mathcal{E}(x) \in [0,1]$, von Rohrscheidt & Rieck 2023; local cohomology excess, Stolz et al. 2020)** on exact pairwise EMD neighborhoods reveals **statistically significant non-manifold singularities** (depressed Euclidicity / anomalous annulus homology) that are **not randomly scattered**, but **concentrate specifically at IRC prong-splitting transition boundaries**—quantified by non-trivial Spearman/mutual-information coupling with $N$-subjettiness ratios ($\tau_{21}, \tau_{32}$), SoftDrop momentum sharing $z_g$, and the overlap zone between $W/Z/t$ resonance strata and the QCD continuum.
* **$H_{1c}$ (Scale-Dependent Detector-Resolution Restoration of Smoothness):**
  Comparing **CMS 2011A Real Detector Data**, **CMS 2011A Sim (detector-simulated)**, and **CMS 2011A Gen (particle-level truth)** quantifies how finite calorimeter/tracking resolution modifies manifold breakdown: detector smearing acts as a short-distance Gaussian convolution at $Q \lesssim Q_{\text{det}}$ that *inflates micro-scale LID and blurs ultra-fine IRC singularities*, while **preserving physical prong stratification and meso-scale Euclidicity dips at $Q \in [10, 150]\text{ GeV}$** (with Real CMS Data agreeing closely with CMS Sim and diverging systematically from CMS Gen below $Q_{\text{det}}$).

#### Four Rigorous Quantitative Null Hypotheses ($H_0$) — Confounder Elimination
1. **$H_{0,\text{smooth}}$ (Dimension- & Density-Matched Single Smooth Manifold Null):**
   Generate synthetic point clouds of identical sample size $N$ sampled from a smooth single $d$-dimensional manifold (matched to the empirical global GRIDE dimension $d$ and radial density profile of the jets) embedded isometrically into the same ambient space. *Controls for:* finite-sample Poisson variance in local GRIDE/FLIPD and finite-sample boundary/curvature bias in punctured-annulus Euclidicity.
2. **$H_{0,\text{sym}}$ (Symmetry-Quotient Control):**
   Explicitly quotient out exact trivial symmetries **before** computing distances and diffusion scores: center jet axis $(\Delta y, \Delta\phi) = (0,0)$, rotate principal momentum-tensor axis to $\theta = 0$, reflect parity so the harder half lies at $\Delta\phi > 0$, and test *both* dimensionful EMD (including $p_T$) and dimensionless normalized $\widehat{\text{EMD}}$ (fixing $\sum z_i = 1$). *Controls for:* trivial $SO(2) \times \mathbb{R}_+$ symmetry-fiber dimensions inflating LID.
3. **$H_{0,\text{perm}}$ (Constituent-Decorrelated / Phase-Space-Shuffled Null):**
   Shuffle constituent $(\Delta y_i, \Delta\phi_i)$ relative to $z_i$ across jets within narrow $(p_T, M)$ bins, preserving 1-body marginal spectra and multiplicity while destroying collinear/prong correlations. *Controls for:* trivial multiplicity-driven dimension growth vs. true QCD soft-collinear prong structure.
4. **$H_{0,\text{det}}$ (Detector-Noise-Only Null via CMS Data vs. Sim vs. Gen):**
   If Euclidicity singularities and LID heterogeneity appear *only* in CMS Data/Sim and vanish in CMS Gen (truth), then they are detector-granularity artifacts; if they are *stronger* in CMS Gen and survive in CMS Data/Sim at meso-scales $Q > Q_{\text{det}}$, they are genuine physical QCD stratification!

---

### 3.3 Exact Mathematical Observables (Three Convergent, Independent Estimators)

Using **three mathematically distinct estimators** (metric-space $k$NN ratios, generative score-function differential geometry, and algebraic local topology) makes our findings immune to single-estimator artifacts:

1. **Estimator 1 — Scale-Resolved Local GRIDE in Exact/Sinkhorn EMD Space (Denti et al. 2022):**
   For each jet $x_i$ and scale pair $(k_1, k_2)$ (e.g., $k_2 = 2 k_1$ across $k_1 \in \{2, 4, 8, 16, 32, 64, 128\}$), let $\mu_{i, k_1, k_2} = r_{i, k_2} / r_{i, k_1}$ be the ratio of the $k_2$-th to $k_1$-th nearest-neighbor EMD distance. The local maximum-likelihood GRIDE dimension $\hat{d}_{\text{loc}}(x_i; k_1, k_2)$ is computed over a local neighborhood $B_m(x_i)$ (e.g., $m = 64\text{–}128$ nearest EMD neighbors) via the exact Pareto/Pareto-generalized likelihood:
   $$\mathcal{L}(d) = \sum_{j \in B_m(x_i)} \log\left[\frac{d (\mu_j^d - 1)^{k_2 - k_1 - 1}}{B(k_2 - k_1, k_1)\,\mu_j^{d(k_2 - 1) + 1}}\right].$$
   *What it tests:* Plotting $\hat{d}_{\text{loc}}(x_i; k)$ vs. physical EMD resolution scale $Q_k = \mathbb{E}[r_{i,k}]$ gives the **first per-jet running local dimension spectrum** (generalizing Komiske's global $\dim(Q)$ into a spatially resolved field on jet space!).

2. **Estimator 2 — Neural Diffusion-Score Local Intrinsic Dimension: FLIPD & Stańczuk Normal-Bundle SVD (Kamkari et al. 2024; Stańczuk et al. 2024):**
   Represent each symmetry-quotiented jet in an **IRC-safe continuous coordinate basis**—specifically the first $D = 32\text{–}54$ normalized **Energy Flow Polynomials (EFPs)** (degree $\le 4$, spanning all linear IRC-safe multi-prong jet observables, Komiske, Metodiev, & Thaler 2018) *and* separately in fixed-size top-$K$ constituent $(z_i, \Delta y_i, \Delta\phi_i)$ space ($D = 90$ for $K=30$). Train a variance-preserving/exploding score network $s_\theta(x, t) \approx \nabla_x \log p_t(x)$ on GPU. For each jet $x$:
   * **FLIPD (Kamkari et al. 2024 *NeurIPS*):** Evaluates local intrinsic dimension at noise scale $t_0$ directly from the score divergence (Hutchinson trace estimator) and score norm:
     $$\widehat{\text{LID}}_{\text{FLIPD}}(x; t_0) = D + \sigma(t_0)^2 \left(\operatorname{tr}\nabla_x s_\theta(x, t_0) + \|s_\theta(x, t_0)\|_2^2\right).$$
   * **Stańczuk Normal-Bundle Rank (Stańczuk et al. 2024 *ICML*):** Perturb $x$ with $K_{\text{probe}}$ small isotropic noise vectors $\epsilon_m \sim \mathcal{N}(0, \sigma_0^2 I_D)$ and form the $D \times K_{\text{probe}}$ score matrix $S(x) = [s_\theta(x + \epsilon_1, t_0), \dots, s_\theta(x + \epsilon_{K_{\text{probe}}}, t_0)]$. As $\sigma_0 \to 0$, $s_\theta$ concentrates in the normal space $N_x \mathcal{M}$ of dimension $D - d(x)$; the singular-value spectral gap of $S(x)$ directly yields $\widehat{\text{LID}}_{\text{SVD}}(x) = D - \operatorname{rank}_{\text{eff}}(S(x))$.
   *Why this is killer:* Completely free of discrete $k$NN finite-sample curse-of-dimensionality bias, directly exploits the 96GB Blackwell GPU, and provides an *independent generative-differential-geometric cross-check* of EMD-based GRIDE!

3. **Estimator 3 — Multi-Scale Punctured-Annulus Local Persistent Homology: *Euclidicity* (von Rohrscheidt & Rieck 2023 *ICML*; Stolz et al. 2020 *PNAS*):**
   Around a landmark jet $x_i$ in exact EMD metric space (and in EFP space), extract an intrinsic punctured annulus $A(x_i; r_{\text{in}}, r_{\text{out}}) = \{x_j : r_{\text{in}} \le d_{\text{EMD}}(x_i, x_j) \le r_{\text{out}}\}$ across multiple radii $(r_{\text{in}}, r_{\text{out}})$.
   * If $x_i$ is a **smooth interior point** of a $d$-dimensional manifold, the punctured annulus is homotopy-equivalent to a $(d-1)$-sphere $S^{d-1}$ (having reduced homology $\tilde{H}_{d-1} \cong \mathbb{Z}$ and $\tilde{H}_q = 0$ for $q \ne d-1$).
   * If $x_i$ lies on a **boundary** ($\partial\mathcal{M}$), $A(x_i)$ is contractible ($\tilde{H}_q = 0$ for all $q$); if $x_i$ lies on a **Whitney singularity / stratum intersection** (e.g., where 2-prong and 1-prong/3-prong strata meet or self-intersect), the local link has **anomalous Betti numbers / multi-feature persistence** deviating from a single sphere!
   * Following von Rohrscheidt & Rieck (2023), compute the **Euclidicity score** $\mathcal{E}(x_i)$ via bottleneck/Wasserstein distance between the local annulus persistence diagram of $x_i$ and the reference spherical/Euclidean null diagram at matched local dimension $\hat{d}_{\text{loc}}(x_i)$ and local point density. Correlate $\mathcal{E}(x_i)$ with physical IRC observables ($\tau_{21}, \tau_{32}, z_g, m_{\text{SD}}/p_T$) and test unsupervised stratification/resonance separation (AUROC of $\text{LID}(x)$ + $\mathcal{E}(x)$ for distinguishing boosted $W/Z/t$ strata from QCD without labels!).

---

### 3.4 Falsification & Outcome Matrix (Guaranteeing Scientific Value Regardless of Outcome)

| Observed Experimental Pattern | Scientific Verdict | Publishable Conclusion |
| :--- | :--- | :--- |
| **Outcome 1 (Full Confirmation of $H_{1a} + H_{1b} + H_{1c}$):** Excess LID heterogeneity ($p < 10^{-6}$ vs. $H_{0,\text{smooth}}$), monotonic $q < g < W/Z < t$ LID stratification across BOTH EMD-GRIDE and FLIPD, AND Euclidicity singularity spikes localized at IRC $\tau_{21}/\tau_{32}$ transitions surviving in CMS Real Data at $Q > Q_{\text{det}}$. | **Rejects Single Manifold Hypothesis; Confirms Whitney-Stratified QCD Jet Space** | Landmark *PRL* / *PRD* / *MLST* paper establishing empirical stratified geometry of real LHC jets and unsupervised topological detection of IRC prong transitions & multi-prong resonance strata. |
| **Outcome 2 (Detector-Restored Smoothness — $H_{1a}/H_{1b}$ hold in CMS Gen & JetNet, but singularities wash out in CMS Real Data/Sim below $Q_{\text{det}}$):** | **Confirms Stratified Truth + Quantitative Smoothness Emergence via Measurement Coarse-Graining** | Directly validates Report 02's **Emergent Effective Manifold Hypothesis ($H_3$)**! Shows quantitatively how finite detector resolution dynamically converts singular microscopic strata into an apparent smooth IR manifold below $Q_{\text{det}}$. |
| **Outcome 3 (LID Stratification Holds, Euclidicity Flat / Null):** Strong Union-of-Manifolds LID separation ($H_{1a}$) between $q/g/W/Z/t$, but local punctured-annulus homology shows no excess singularity concentration over $H_{0,\text{smooth}}$ at finite $N$. | **Confirms Union of Manifolds; Sets Quantitative Sample-Complexity Limit on Local Homology** | High-value methodological & physics paper proving jets inhabit a multi-dimensional Union of Manifolds while deriving exact finite-sample bounds on when local persistent homology can resolve IRC cusps in high-$d$ collider data. |
| **Outcome 4 (Clean Null — No excess LID heterogeneity or Euclidicity anomalies over $H_{0,\text{smooth}}$ & $H_{0,\text{perm}}$):** | **Falsifies Stratified Breakdown Claim; Validates Single Effective Manifold Hypothesis** | Honest, rigorous negative result demonstrating that Sudakov showering + hadronization completely smooths discrete parton-prong strata into a single effective manifold across all scales. |

---

### 3.5 GPU Execution Plan & Resource Budget (`NVIDIA RTX PRO 6000 Blackwell`, 96 GB VRAM)

Designed to stay well within tight disk limits (`< 2 GB` total disk usage for downloaded subsets + outputs) and finish end-to-end in **~25–40 minutes** with 100% deterministic seeds:

| Stage | Computation | Hardware Utilization | Est. Wall Time | Est. Disk / VRAM |
| :--- | :--- | :--- | :---: | :---: |
| **1. Data Ingest & Symmetry Quotienting** | Fetch JetNet (`g, q, W, Z, t`, e.g., $10\text{k}$ jets/class = $50\text{k}$ total) + MOD CMS 2011A Open Data (`Data`, `Sim`, `Gen`, $20\text{k}$ jets each). Center, rotate, parity-align, compute exact $N$-subjettiness ($\tau_1, \tau_2, \tau_3$), SoftDrop ($z_g, m_{\text{SD}}$), and degree $\le 4$ IRC-safe EFPs ($D \approx 54$). | CPU multiprocessing + GPU tensor ops | ~4–6 min | ~0.5–1.5 GB disk / 2 GB VRAM |
| **2. GPU-Batched Pairwise EMD / Sinkhorn Matrices** | Compute $20\text{k} \times 20\text{k}$ pairwise regularized Sinkhorn-EMD matrices (plus exact LP EMD validation on $4\text{k} \times 4\text{k}$ sub-blocks to verify $\epsilon$-Sinkhorn bias $< 1\%$) on CMS Data/Sim/Gen & mixed JetNet ensembles in FP32/FP64 tiles. | Custom batched PyTorch/CUDA Sinkhorn in 96GB VRAM | ~6–10 min | 0.2 GB disk / ~24 GB VRAM |
| **3. Multi-Scale Local GRIDE & Null Controls** | Compute local GRIDE $\hat{d}_{\text{loc}}(x_i; k_1, k_2)$ across 7 resolution scales $Q_k$ for all jets + $H_{0,\text{smooth}}$ & $H_{0,\text{perm}}$ nulls (bootstrap $B = 200$ replicates for exact $p$-values). | GPU batched top-$k$ & vectorized MLE | ~2–3 min | <0.1 GB disk / 8 GB VRAM |
| **4. Diffusion-Score FLIPD & Normal-Bundle SVD** | Train score-based diffusion MLPs/ResNets (VP-SDE) on symmetry-quotiented EFP space ($D=54$) for JetNet & CMS Data/Sim/Gen; evaluate **FLIPD** (exact Jacobian trace via `torch.func.jacrev` — feasible in $D=54$ with ZERO Hutchinson variance!) + **Stańczuk SVD** ($K_{\text{probe}}=128$) per jet. | RTX PRO 6000 Blackwell (FP32 / BF16) | ~6–8 min | 0.1 GB disk / ~12 GB VRAM |
| **5. Local Persistent Homology (Euclidicity)** | For $M = 2{,}000\text{–}3{,}000$ stratified landmark jets per dataset (spanning low/mid/high $\tau_{21}, \tau_{32}$ and all 5 JetNet classes) + matched $H_{0,\text{smooth}}$ landmarks, compute multi-scale punctured-annulus persistence diagrams ($H_0, H_1, H_2$) via `ripser`/`giotto-tda`/`ripser++` on exact EMD & EFP annuli and extract Euclidicity $\mathcal{E}(x_i)$. | GPU kNN extraction + parallel `ripser` / `ripser++` | ~8–12 min | 0.1 GB disk / 8 GB VRAM |
| **6. Statistical Tests & Publication Figures** | Compute permutation $p$-values, cross-estimator rank correlations, unsupervised stratification AUROCs, and publication-grade figures (`.pdf`/`.png`) + JSON audit logs. | CPU / Matplotlib | ~2 min | 0.05 GB disk |
| **TOTAL** | **End-to-End 100% Reproducible Pipeline** | **Single RTX PRO 6000 Blackwell** | **~28–41 min** | **< 2 GB disk / $\le 24$ GB peak VRAM** |

*Bonus Note on Exact `jacrev` FLIPD:* Because our symmetry-quotiented IRC-safe EFP manifold has ambient dimension $D \approx 54$, the 96GB Blackwell GPU allows computing the **exact full Jacobian trace** $\operatorname{tr}\nabla_x s_\theta(x, t_0)$ via `torch.func.vmap(torch.func.jacrev(...))` in seconds—completely eliminating Monte Carlo Hutchinson trace noise in FLIPD!

*Alignment with Live GPU & Dataset Audit (`06_env_and_data_audit.md`, #17):* `@data-empiricist`'s live probe independently reinforces our ranking:
* **Rank #1 (Flagship)** datasets are **zero-auth `200 OK` directly from `gpu`**: **JetNet30** (`zenodo.6975118`, 416 MB total across `g,q,t,w,z.hdf5`) and **MOD CMS 2011A Real LHC Jets** (`zenodo.3340205`, 106 MB per HDF5 shard; 1–2 shards suffice for 50k–100k real jets), fitting effortlessly inside `/data1/hyunwook/` (67 GB free) and GPU 2 (~89.7 GiB free VRAM).
* **Rank #2 (Quantum Complement)** datasets are also **zero-auth `200 OK`**: Brydges 2019 Trapped-Ion (`zenodo.2527010`, **2.18 MB**) and Barreto & Lidar CSST Shadows (`zenodo.18625394`, 914 MB).
* **Rank #3 (Bitstrings)** suffers *both* prior-art crowding (Golubev et al. 2026 *PRA*) *and* live access blockers (Dryad Sycamore RCS `HTTP 401`, Harvard Dataverse 219-atom Rydberg `403`/WAF), decisively confirming Rank #1 as the optimal publishable experiment.

---

## 4. Verified Reference Bibliography (Prior-Art Audit, 2017–2026)

1. **Beuria, J. (2023).** Topological Data Analysis and Forman–Ricci curvature applications to LHC collider event topologies and BSM searches (*Phys. Lett. B* & follow-up collider TDA literature).
2. **Brown, B. C. A., Caterini, A. L., Ross, B. L., Cresswell, J. C., & Loaiza-Ganem, G. (2023).** "Verifying the Union of Manifolds Hypothesis for Image Data." *ICLR 2023*.
3. **D'Agnolo, R. T., Glioti, A., Rigo, G., & Valenti, A. (2025).** "The Intrinsic Dimension of Collider Events and Model-Independent Searches in 100 Dimensions." `arXiv:2511.20760`.
4. **Denti, F., Doimo, D., Laio, A., & Mira, A. (2022).** "The generalized ratios intrinsic dimension estimator." *Scientific Reports*, **12**, 20005. `doi:10.1038/s41598-022-20991-1`.
5. **Facco, E., d'Errico, M., Rodriguez, A., & Laio, A. (2017).** "Estimating the intrinsic dimension of datasets by a minimal neighborhood information." *Scientific Reports*, **7**, 12140.
6. **Golubev, P. S., Iakovlev, I. A., & Mazurenko, V. V. (2026).** "Intrinsic dimension of quantum sampling data from nearest-neighbor Hamming distances." *Physical Review A* (accepted 2026), `arXiv:2606.04558`.
7. **Grabowski, J., Kuś, M., & Marmo, G. (2005).** "Geometry of quantum systems: density states and entanglement." *Journal of Physics A: Mathematical and General*, **38**(47), 10217–10244. `arXiv:math-ph/0507045`.
8. **Jordan, H., Pflaum, M. J., & Rudolph, G. (2026).** "Stratification of the space of density matrices via invariant theory and Uhlmann's connection." `arXiv:2610.02773`.
9. **Kamkari, H., Ross, B. L., Hosseinzadeh, R., Cresswell, J. C., & Loaiza-Ganem, G. (2024).** "A Geometric View of Data Complexity: Efficient Local Intrinsic Dimension Estimation with Diffusion Models" (FLIPD). *NeurIPS 2024 (Spotlight)*.
10. **Komiske, P. T., Metodiev, E. M., & Thaler, J. (2019).** "The Metric Space of Collider Events." *Physical Review Letters*, **123**, 041801.
11. **Komiske, P. T., Mastandrea, R., Metodiev, E. M., Naik, P., & Thaler, J. (2020).** "Exploring the Space of Jets with CMS Open Data." *Physical Review D*, **101**, 034009.
12. **Komiske, P. T., Metodiev, E. M., & Thaler, J. (2020).** "The Hidden Geometry of Particle Collisions." *Journal of High Energy Physics (JHEP)*, **2020**(07), 006. `arXiv:2004.04159`.
13. **Mendes-Santos, T., Turkeshi, X., Dalmonte, M., & Rodriguez, A. (2021).** "Unsupervised Learning Universal Critical Behavior via the Intrinsic Dimension." *Physical Review X*, **11**, 011040.
14. **Mittal, S. (2026).** "Topology-Informed Jet Tagging using Persistent Homology." Preprint (2026).
15. **Stańczuk, J., Batzolis, G., Deveney, T., & Schönlieb, C.-B. (2024).** "Diffusion Models Encode the Intrinsic Dimension of Data Manifolds." *ICML 2024*.
16. **Stolz, B. J., Tanner, J., Harrington, H. A., & Nanda, V. (2020).** "Geometric anomaly detection in data." *Proceedings of the National Academy of Sciences (PNAS)*, **117**(33), 19664–19669. `arXiv:1908.09397`.
17. **Verdel, R., Bhakuni, D. S., & Acevedo, S. (2025).** "Family-Vicsek universality of the binary intrinsic dimension of nonequilibrium data." *Physical Review E* (2025), `arXiv:2505.01119`.
18. **von Rohrscheidt, J., & Rieck, B. (2023).** "Topological Singularity Detection at Multiple Scales." *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR **202**, 35175–35197. `arXiv:2210.00069`.
