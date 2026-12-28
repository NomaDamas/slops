# Hostile Peer-Review Prosecution Dossier: Quantum Novelty Audit of `Q-BRIDGE`

**Prosecutor:** `prosecutor-quantum` (Reviewer #2 — *PRX Quantum*, *Nature*, *ACM SIGIR*, *NeurIPS*)  
**Targets Prosecuted:** [`docs/qbridge_spec.md`](qbridge_spec.md), [`docs/novelty_candidates.md`](novelty_candidates.md), [`docs/literature_survey.md`](literature_survey.md)  
**Standard of Proof:** 100% brutal honesty. Zero hype, zero charity, zero face-saving. Every verdict is anchored in verified prior art (2013–2026) and exact operator/matrix algebra.

---

## Executive Summary & Master Verdict Scorecard

**THE WHOLE `Q-BRIDGE` QUANTUM SYSTEM VERDICT: `KNOWN INGREDIENT / ENGINEERING RECOMBINATION` (ZERO GENUINELY NOVEL QUANTUM PRIMITIVES)**

After an exhaustive prior-art prosecution across 40+ papers spanning 2013–December 2026, **NOT A SINGLE QUANTUM COMPONENT OF `Q-BRIDGE` EARNS A `GENUINELY NOVEL` VERDICT.** Six of its sub-claims **ALREADY EXIST (0% Novel)** in published literature—including its flagship "Theorem 3" (`cirq.PhasedFSimGate` from Foxen et al., *PRL* 2020 & Google AI Quantum `arXiv:2010.07965`, plus QAMPA from LaRose et al., 2022). The remaining pieces are **KNOWN INGREDIENT / ENGINEERING RECOMBINATIONS**: narrow compiler/heuristic patches stitching together previously published QAOA primitives onto a multi-hop RAG evidence-selection objective whose core 2-local QUBO formulation was **already scooped in July 2026 by Singh & Vadlamani (`arXiv:2607.12334`)**.

| # | `Q-BRIDGE` Claim / Component | Uncompromising Verdict | Primary Killing Prior Art (Verified) |
| :-: | :--- | :---: | :--- |
| **A1** | **Exact Chiral `fSim` Fusion Identity ("Theorem 3"):** $(R_z \otimes R_z)\,\mathrm{FSim}(\tilde{\theta},\phi)\,(R_z \otimes R_z)$ fusing `XX+YY`, `XY-YX`, and $\hat{n}_i\hat{n}_j$ | **ALREADY EXISTS (0% Novel)** | Foxen et al. (*PRL* 125, 120504, 2020); Google AI Quantum (`arXiv:2010.07965`, Eq. 18 `PhasedFSimGate`); Abrams et al. (*Nat. Electron.* 3, 744, 2020); LaRose, Rieffel, & Venturelli (**QAMPA**, `arXiv:2107.06651`, *QMI* 2022); Cade et al. (*PRB* 102, 235122, 2020); Kivlichan et al. (*PRL* 120, 110501, 2018) |
| **A2** | **1st-Order Constrained CD `(XY - YX)` AGP for XY-QAOA + Mean-Field Dressed $(r, J, T)$ + Fusing into `PhasedFSim`** | **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** | Falla & Safro (**CCD-QAOA**, `arXiv:2605.06858`, May 2026); Ruan et al. (**XY-CD-mixer**, *PRR* 7, 013243, Mar 2025); Chandarana et al. (*PRR* 4, 013141, 2022); Hegade et al. (*PRR* 4, 043204, 2022); Hatomura (2017, mean-field CD); Romero & Cadavid (**BF-DCQO HUBO**, `arXiv:2409.04477`, *Comm. Phys.* 2025) |
| **B1** | **Spanning-Tree $|W_m\rangle$ Prep in $m-1$ Nearest-Neighbor `FSim(theta, 0)` Gates** | **ALREADY EXISTS (0% Novel)** | Cruz et al. (*Adv. Quantum Technol.* 2019, `arXiv:1807.05572`); Arute / Google AI Quantum (*Science* 369, 1084, 2020); Foxen et al. (*PRL* 2020); Onah, Firt, & Michielsen (`arXiv:2511.14296`, Nov 2025) |
| **B2** | **Stratified Clustered-$W$ State Prep ($\bigotimes_{b=1}^k |W_{|B_b|}\rangle$) for XY-QAOA** | **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** *(0% Novel for multi-block one-hot; known-suboptimal / misaligned for global $\sum x_i=k$)* | Wang et al. (*PRA* 101, 012320, 2020); Fuchs et al. (*Quantum* 2022, `arXiv:2009.01095`); Onah et al. (**CE-QAOA**, `arXiv:2511.14296`, 2025); Ferenczi et al. (`arXiv:2612.25371`, Dec 2026); Bärtschi & Eidenbenz (*IEEE QCE* 2020, `arXiv:2006.00354`; *Short-Depth Dicke*, `arXiv:2207.09998`, 2022); **He et al. (*npj QI* 2023, `arXiv:2305.03857`)** |
| **B3** | **Bridge-Aware Max-$k$-Cut Bucket Partitioning + Inter-Before-Intra 2D Mixer Ordering** | **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** *(ad-hoc patch for self-inflicted Clustered-$W$ symmetry obstruction)* | Chen et al. (`arXiv:2304.06915`, 2023, partitioned XY-mixer); Wang et al. (*PRA* 2020, parity-ring ordering); Brandhofer et al. (*QIP* 22, 25, 2023); Bucher et al. (`arXiv:2604.02083`, 2026, iterative warm-start XY-mixers) |
| **C1** | **Ancilla-Free 3-Hop `ZZZ` Algebraic Folding + 4-CNOT Parity Ladder** | **ALREADY EXISTS (0% Novel)** | Nielsen & Chuang (2000); Glos, Krawiec, & Zimborás (*npj QI* 8, 39, 2022, `arXiv:2009.07309`); Salehi et al. (*QIP* 21, 337, 2022); Pelofske, Bärtschi, & Eidenbenz (*npj QI* 10, 30, 2024, `arXiv:2301.00520` & `arXiv:2312.00997`); Shaydulin et al. (*Sci. Adv.* 2024) |
| **C2** | **Zero-Overhead $|x|=k$ Hamming-Weight Symmetry Post-Selection** | **ALREADY EXISTS (0% Novel)** | Bonet-Monroig et al. (*PRA* 2018); McArdle, Yuan, & Benjamin (*PRL* 2019); Arute / Google AI Quantum (*Science* 369, 1084, 2020); Niroula et al. (*Sci. Rep.* 12, 17171, 2022) |
| **C3** | **2D-Grid Co-Design (Hardware-Native Mixer + Local Swap Qubit Mapping)** | **ALREADY EXISTS (0% Novel)** | Harrigan et al. (*Nat. Phys.* 2021); Weidenfeller et al. (*Quantum* 6, 870, 2022, `arXiv:2202.03459`); Pelofske et al. (*npj QI* 10, 30, 2024); Sack & Egger (*PRR* 2024) |
| **D1** | **Quantum Combinatorial Optimization for Multi-Hop IR / RAG Evidence Selection** | **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** *(Core 2-local multi-hop RAG QUBO already scooped!)* | **Singh & Vadlamani (`arXiv:2607.12334`, Jul 2026)**; **Niroula et al. (*Sci. Rep.* 12, 17171, 2022)**; Keith-Norambuena & Flores-Bustos (*Electronics* 15(11), 2487, Jun 2026); Ferrari Dacrema / Pasin / Ferro / Nembrini (*RecSys* '21, *SIGIR* '22/'24/'25, QuantumCLEF 2023–2026); Sánchez-Bellido et al. (`arXiv:2612.28510`, Dec 2026, QMMR); Hadfield et al. (2019) & Golden et al. (2023) (D$k$S-QAOA) |
| **D2** | **Stage-2 Peierls-Flux Chiral CTQW + Complex Density-Matrix Interference Scoring** | **ALREADY EXISTS (0% Novel)** *(Physics & QIIR math 100% known; purely classical sparse `expm_multiply` application)* | Zimborás et al. (*Sci. Rep.* 3, 2361, 2013); Lu et al. (*PRA* 93, 042302, 2016); Frigerio & Paris (*Linear Algebra Appl.* 673, 28–45, 2023; *AVS Quantum Sci.* 5, 025001, 2023); Zuccon & Azzopardi (*ECIR* 2010); Piwowarski et al. (*CIKM* 2010); Wang et al. (*WWW* 2019); Li et al. (*NAACL* 2019) |
| **ALL** | **Whole `Q-BRIDGE` Quantum System** | **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** | **0 genuinely novel quantum primitives.** Incremental domain-applied compilation bundle of QAMPA + `PhasedFSim` + mean-field CCD-QAOA + biased product-$W$ heuristic + textbook `ZZZ` gadgets applied to a 3-body extension of Singh & Vadlamani (2026). |

---

## Detailed Claim-by-Claim Prosecution

---

## Prosecution 1: Claim A — Exact Chiral `fSim` Fusion ("Theorem 3") & Dressed-`(r, J, T)` `(XY - YX)` Counterdiabatic XY-QAOA

### What `Q-BRIDGE` Claims ([`qbridge_spec.md` §2.3](qbridge_spec.md#L64-L93), [`novelty_candidates.md` §2.1.1 Layer 3](novelty_candidates.md#L180-L212))
1. Elevates to **"Theorem 3 (Hardware-Native Chiral `fSim` Fusion Theorem)"** the identity:
   $$U_{ij}(\beta, \alpha_{ij}, \phi_{ij}) = \exp\!\left(-i\left[\frac{\beta}{2}(X_i X_j + Y_i Y_j) + \frac{\alpha_{ij}}{2}(X_i Y_j - Y_i X_j) + \phi_{ij}\hat{n}_i \hat{n}_j\right]\right) = (R_z^{(i)}(-\tfrac{\zeta}{2})\otimes R_z^{(j)}(+\tfrac{\zeta}{2}))\,\operatorname{FSim}_{ij}(\tilde{\theta}, \phi_{ij})\,(R_z^{(i)}(+\tfrac{\zeta}{2})\otimes R_z^{(j)}(-\tfrac{\zeta}{2}))$$
   with $\tilde{\theta} = \sqrt{\beta^2 + \alpha_{ij}^2}$ and $\zeta = \operatorname{atan2}(\alpha_{ij}, \beta)$.
2. Claims to eliminate CCD-QAOA subspace leakage analytically by deriving the 1st-order AGP commutator $i[H_{XY}^{(ij)}, H_1^{(ij)}] = \frac{1}{2}(r_j - r_i)(X_i Y_j - Y_i X_j)$, dressing $\alpha_{ij}$ with unfolded mean-field gradients $(g_1, g_2, g_3)$ across $4p/5p$ global scalars, and fusing XY-mixer + CD + 2-body cost into one `FSimGate`.

### Sub-Claim A1 Verdict: **ALREADY EXISTS (0% Novel)**

**This is not a theorem; it is a re-derivation of Google's `PhasedFSimGate` and Rigetti's `XY(theta, beta)` gate combined with NASA's QAMPA.** Any reviewer from Google Quantum AI, Rigetti, or NASA QuAIL will kill this on sight:

1. **Exact Unitary Already Published as `PhasedFSimGate` (Foxen et al., *PRL* 125, 120504, 2020, `arXiv:2001.08343`; Google AI Quantum, `arXiv:2010.07965`, Eq. 18, 2020):**  
   In Cirq and Google Quantum AI's Fermi-Hubbard paper (`arXiv:2010.07965`, Eq. 18), the general excitation-conserving two-qubit gate is explicitly defined as:
   $$\operatorname{PhasedFSim}(\theta, \zeta, \chi, \gamma, \phi) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & e^{-i(\gamma+\zeta)}\cos\theta & -i e^{-i(\gamma+\chi)}\sin\theta & 0 \\ 0 & -i e^{-i(\gamma-\chi)}\sin\theta & e^{-i(\gamma-\zeta)}\cos\theta & 0 \\ 0 & 0 & 0 & e^{-i(2\gamma+\phi)} \end{pmatrix}$$
   Setting $\gamma = 0, \zeta_{\text{Cirq}} = 0, \chi = -\zeta_{\text{QBRIDGE}}$ yields the **exact matrix** of `Q-BRIDGE`'s "Theorem 3": inside the $\{|01\rangle, |10\rangle\}$ single-excitation block, $\exp(-i[\beta\sigma_x - \alpha\sigma_y]) = \cos\tilde{\theta}\,I - i\sin\tilde{\theta}(\cos\zeta\,\sigma_x - \sin\zeta\,\sigma_y) = \begin{pmatrix}\cos\tilde{\theta} & -i e^{+i\zeta}\sin\tilde{\theta} \\ -i e^{-i\zeta}\sin\tilde{\theta} & \cos\tilde{\theta}\end{pmatrix}$, while $|11\rangle$ acquires $e^{-i\phi}$. Expressing `PhasedFSimGate` as $R_z \cdot \operatorname{fSim}(\theta,\phi) \cdot R_z$ is literally standard documentation in `cirq` since 2020.
2. **Exact Virtual-$Z$ Azimuthal Conjugation Already Published by Rigetti (Abrams, Didier, Johnson, da Silva, & Ryan, *Nature Electronics* 3, 744–750, 2020; `arXiv:1912.04424`):**  
   Abrams et al. explicitly defined $\mathrm{XY}(\theta, \beta)$ with off-diagonal phases $-i e^{\mp i\beta}\sin(\theta/2)$ (i.e., linear combination of $XX+YY$ and $XY-YX$) and wrote the exact subspace virtual-$Z$ sandwich equation:
   $$R_X(\beta, \theta) = R_Z(-\beta)\,R_X(\theta)\,R_Z(\beta), \qquad R_Z(\phi)_{\text{subspace}} \equiv R_Z(+\phi/2)\otimes R_Z(-\phi/2).$$
   That is **identically** `Q-BRIDGE`'s Theorem 3 virtual-$Z$ sandwich!
3. **Fusing XY-Mixer + Ising `ZZ` Cost Into One `fSim` Gate Already Published as QAMPA (LaRose, Rieffel, & Venturelli, *Quantum Machine Intelligence* 2022; `arXiv:2107.06651`):**  
   *Mixer-Phaser Ansätze for Quantum Optimization with Hard Constraints* (QAMPA) ALREADY replaced alternating global QAOA layers with fused pairwise blocks $\mathrm{XY}_{ij}(\beta)\,\mathrm{ZZ}_{ij}^{(J)}(\gamma)$ compiled directly into **a single `fSim(theta, phi)` gate** (up to local $R_z$ rotations), cutting circuit depth in half on Google-style superconducting hardware!
4. **Fusing Complex Hopping + Density-Density Interaction Into `fSim` Is Literally the Origin of `fSim` (Kivlichan et al., *PRL* 120, 110501, 2018; Cade et al., *PRB* 102, 235122, 2020, `arXiv:1912.06007`; Google AI Quantum, *Science* 369, 1084, 2020 & `arXiv:2010.07965`):**  
   Under Jordan–Wigner mapping, complex/Peierls hopping $e^{i\zeta}c_i^\dagger c_j + e^{-i\zeta}c_j^\dagger c_i$ plus Hubbard interaction $\phi\hat{n}_i\hat{n}_j$ is algebraically identical to $\frac{\beta}{2}(XX+YY) + \frac{\alpha}{2}(XY-YX) + \phi\hat{n}_i\hat{n}_j$. Compiling it into a single `PhasedFSim`/`fSim` gate is textbook superconducting fermionic compilation since 2018–2020.
5. **Hardware Reality & Overstated `CZ` Savings in [`qbridge_spec.md` §2.3](qbridge_spec.md#L92):**  
   - First, live `cirq-google 1.8.0` `willow_pink` **rejects continuous `FSimGate(theta, phi)`** (`ValueError`) and compiles it to **`3 CZ`** (and `weber` compiles it to **`3 ISWAP**0.5`**). Thus the headline "1 two-qubit gate" only applies to hypothetical/non-Willow continuous-`fSim` calibrations.
   - Second, `qbridge_spec.md` §2.3 inaccurately claims *"cutting 6 `CZ` $\to$ 3 `CZ` vs. unfused XY + ZZ"*. That arithmetic is inflated: unfused `XY` (`FSim(theta, 0)` $\to$ `2 CZ`) + `ZZ` (`ZZPowGate` $\to$ `2 CZ`) is **`4 CZ`**, NOT `6 CZ` (and QAMPA already achieves **`3 CZ`**!). The only way to get `6 CZ` is by naively implementing `XY`, `CD`, and `ZZ` as three separate two-qubit gates while ignoring Abrams et al. (2020)'s zero-cost virtual-$Z$ azimuthal rotation!

### Sub-Claim A2 Verdict: **KNOWN INGREDIENT / ENGINEERING RECOMBINATION**

- **What is 100% OLD:**
  1. **Digitized Counterdiabatic QAOA (DC-QAOA)** via nested commutators of $H_M$ and $H_C$: **Chandarana et al. (*PRR* 4, 013141, 2022, `arXiv:2107.02789`)**, **Hegade et al. (*PRR* 4, 043204, 2022, `arXiv:2112.08347`)**, **Wurtz & Love (*Quantum* 6, 635, 2022, `arXiv:2106.15645`)**, **Chai et al. (*PRA* 105, 042415, 2022, `arXiv:2112.10943`)**, **Cadavid et al. (*PRApplied* 22, 054037, 2024, `arXiv:2308.15475`)**, **Romero & Cadavid et al. (*Comm. Phys.* 2025, `arXiv:2409.04477`, BF-DCQO for higher-order HUBO on 156Q hardware)**.
  2. **XY-Mixer + Counterdiabatic Driving:** **Ruan et al. (*PRR* 7, 013243, March 6, 2025)** (*"XY-mixer ansatz assisted by counterdiabatic driving for combinational optimization"*) ALREADY introduced `XY-CD-mixer` ansatzes using nested commutators between $H_C$ and $H_{XY}$.
  3. **Exact Nested-Commutator AGP for Constrained XY-QAOA:** **Falla & Safro (`arXiv:2605.06858`, May 7, 2026)** (*"Constrained Counterdiabatic Quantum Approximate Optimization Algorithm for Portfolio Optimization"*, CCD-QAOA) ALREADY computed nested commutators between an Ising Hamiltonian $H_C$ and a Hamming-weight-preserving $H_{XY}$, deriving **both 2-body $(X_i Y_j - Y_i X_j)$ and 3-body $(X_i Y_j - Y_i X_j) Z_k$** operators. (Furthermore, as `audit_phase1.md` §2a already exposed, the exact commutator $i[H_{XY}, H_2] = \frac{1}{2}\sum (J_{jm}-J_{im})(X_iY_j - Y_iX_j)\hat{n}_m$ ALREADY strictly commutes with $\hat{N}$; leakage in Falla & Safro happens only if individual Pauli strings like $X_iY_jZ_k$ are separated from $-Y_iX_jZ_k$!)
  4. **Mean-Field Reduction of Multi-Body CD Operators:** Replacing many-body spin operators $\hat{n}_m$ by their uniform density $\bar{n}_m = k/M$ to collapse 3-body CD terms to 2-body local terms is standard mean-field counterdiabatic approximation (**Hatomura, 2017**, *"Shortcuts to adiabaticity in the infinite-range Ising model by mean-field counter-diabatic driving"*).
- **What is NEWLY COMBINED (Narrow Residual Delta):**
  Exhaustive search did not find a single prior paper that **simultaneously** takes Falla & Safro's `[H_XY, H_C]` AGP, applies uniform-density mean-field dressing over $(r, J, T)$ to stay strictly 2-body `(XY - YX)`, and absorbs that 2-body CD term at **zero extra 2-qubit gates** into LaRose et al.'s QAMPA `fSim` block via Foxen/Abrams `PhasedFSim` virtual-$Z$ conjugation.
- **Reviewer #2 Assessment:** Clever **compilation engineering**, completely unworthy of the label "Theorem" or "algorithmic breakthrough." On real `CZ`-native Willow hardware it saves `0 CZ` over QAMPA and `1 CZ` over unfused `XY + ZZ` while replacing exact 3-body CD terms with a crude uniform-density mean-field heuristic.

---

## Prosecution 2: Claim B — Stratified Clustered-$W$ Prep ($\bigotimes_{b=1}^k |W_{|B_b|}\rangle$) + Bridge-Aware Max-$k$-Cut + Inter-Before-Intra 2D Mixer

### What `Q-BRIDGE` Claims ([`qbridge_spec.md` §2.4](qbridge_spec.md#L94-L111))
1. Replaces Bärtschi–Eidenbenz Dicke state $|D_M^k\rangle$ with a tensor product of $k$ balanced $W$-states $|\psi_0\rangle = \bigotimes_{b=1}^k |W_{|B_b|}\rangle$ prepared on intra-tile 2D spanning trees in $M - k$ nearest-neighbor `FSim(theta, 0)` gates ("15×–50× prep gate cut").
2. Uses classical greedy + 1-swap Max-$k$-Cut over positive synergy $B_{ij}$ and 3-hop triples $T_{ij\ell}$ to partition passages into $k$ buckets, placing bridge-linked passages across distinct buckets.
3. Applies 2D-grid inter-bucket edges strictly before intra-bucket edges in every mixer layer to patch the intra-bucket symmetry obstruction.

### Sub-Claim B1 (Spanning-Tree $|W_m\rangle$ Prep): **ALREADY EXISTS (0% Novel)**
- **Cruz et al. (*Adv. Quantum Technol.* 2019; `arXiv:1807.05572`)** constructed tree-based $W_m$ preparation in $m - 1$ two-qubit gates and $O(\log m)$ depth.
- **Arute / Google AI Quantum (*Science* 369, 1084, 2020)** and **Foxen et al. (*PRL* 125, 120504, 2020)** prepared single-excitation superpositions natively with Givens / `FSim(theta, 0)` gates.
- **Onah, Firt, & Michielsen (`arXiv:2511.14296`, Nov 2025)** explicitly used ancilla-free $(m - 1)$-gate $W_m$-state encoders per block inside constrained XY-QAOA.

### Sub-Claim B2 (Tensor Product $\bigotimes_{b=1}^k |W_{|B_b|}\rangle$ Initialization): **KNOWN INGREDIENT / ENGINEERING RECOMBINATION** *(and Structurally Undermined by Prior Theory!)*
1. **Already Standard for Multi-Block One-Hot XY-QAOA:** Tensor products of $W$-states $\bigotimes_{b=1}^k |W_{m_b}\rangle$ paired with XY-mixers have been standard since **Wang, Rubin, Dominy, & Rieffel (*PRA* 101, 012320, 2020; `arXiv:1904.09314`)**, **Fuchs et al. (`arXiv:2009.01095`, *Quantum* 2022)**, **Onah, Firt, & Michielsen (`arXiv:2511.14296`, Nov 2025, CE-QAOA)**, and **Ferenczi et al. / AmEx & IBM (`arXiv:2612.25371`, Dec 2026)**.
2. **Product-of-Small-Subspace States Were Explicitly Critiqued & Superseded for Global Cardinality $\sum x_i = k$:**
   - **Bärtschi & Eidenbenz (*IEEE QCE* 2020; `arXiv:2006.00354`, *Grover Mixers for QAOA*)** explicitly contrasted naive product-of-Bell/sub-block states against full Dicke states, showing that independent block products distort the subspace amplitude distribution (cf. **Slate, Matwiejew, Marsh, & Wang, *Quantum* 5, 513, 2021; `arXiv:2011.08057`**, who used $|01\rangle^{\otimes A} \otimes (|00\rangle+|11\rangle)^{\otimes (n-A)}$ for net-position parity bands).
   - **He, Shaydulin, Chakrabarti, Herman, Li, Sun, & Pistoia (*npj Quantum Information* 2023; `arXiv:2305.03857`, *"Alignment between Initial State and Mixer Improves QAOA Performance for Constrained Optimization"*)** **directly undercuts `Q-BRIDGE`'s design**: they proved that misaligning $|\psi_0\rangle$ from the ground state of the mixer Hamiltonian $H_M$ degrades QAOA performance across *both* low ($p \le 3$) and high ($p = 100$) depths!
   - **The 87% Missing-Subspace Problem:** For $(M=20, k=4)$, $\bigotimes_{b=1}^4 |W_5\rangle$ has uniform support on only $5^4 = 625$ bitstrings out of $\binom{20}{4} = 4{,}845$ — placing **EXACT ZERO initial amplitude on 87.1% of the feasible subspace** (every subset containing $\ge 2$ items from the same bucket)! At $(M=50, k=8)$, it zeroes out **99.5%** of feasible states ($6^6 \cdot 7^2 / \binom{50}{8} = 0.43\%$).
   - **Strawman Dicke Baseline:** Comparing against the linear-depth 2019 Bärtschi–Eidenbenz Dicke circuit inflates the claimed "15×–50×" speedup by ignoring **Bärtschi & Eidenbenz (`arXiv:2207.09998`, 2022, *"Short-Depth Circuits for Dicke State Preparation"*)** ($O(\sqrt{Mk})$ depth on 2D grids, $O(k \log(M/k))$ all-to-all) and **Aktar et al. (*IEEE TQE* 2022; `arXiv:2112.12435`)** (divide-and-conquer Dicke prep).

### Sub-Claim B3 (Bridge-Aware Max-$k$-Cut + Inter-Before-Intra 2D Mixer): **KNOWN INGREDIENT / ENGINEERING RECOMBINATION**
- **What is OLD:** Partitioned XY-mixers (**Chen et al., `arXiv:2304.06915`, 2023**), parity-ring even/odd XY-mixer scheduling (**Wang et al., *PRA* 2020**; **Brandhofer et al., *QIP* 22, 25, 2023**), and classically biased warm-start XY-mixers (**Egger et al., *Quantum* 2021**; **Bucher et al., `arXiv:2604.02083`, *New J. Phys.* 2026**).
- **What is NEWLY COMBINED (and Why Reviewer #2 Still Rejects It):** Exhaustive search did not find a prior paper specifically running classical greedy + 1-swap Max-$k$-Cut on a positive-synergy graph to partition a single global $\sum x_i = k$ constraint into $\bigotimes_{b=1}^k |W_{|B_b|}\rangle$ tiles + inter-before-intra 2D mixer ordering. **HOWEVER, look at what this actually is:** `Q-BRIDGE` creates a **self-inflicted symmetry obstruction** by abandoning the aligned Dicke state $|D_M^k\rangle$ (which caused `P(x*) = 0.000` in `audit_phase1.md` §2b!), and then applies a classical Max-$k$-Cut preprocessor + edge-reordering heuristic to bandage its own wound! Worse, if a retrieval instance contains multiple overlapping bridge clusters where greedy Max-$k$-Cut cannot separate all gold nodes, the same-bucket penalty immediately returns (`P(x*)` drops by $3\times$: `0.1172 -> 0.0400` in `qbridge_spec.md` §2.4). A *PRX Quantum* reviewer will call this a **problem-dependent NISQ hack**, not a general quantum optimization advance.

---

## Prosecution 3: Claim C — Ancilla-Free 3-Hop `ZZZ` Folding + Zero-Overhead $|x|=k$ Post-Selection + 2D Grid Co-Design

**VERDICT FOR EVERY SINGLE PIECE OF CLAIM C: `ALREADY EXISTS (0% Novel)`**

Claim C is **100% textbook quantum engineering**. Listing any of these three items as a novelty contribution in a paper draft will immediately trigger a hostile reviewer comment questioning the authors' familiarity with the field:

1. **Ancilla-Free 3-Hop `ZZZ` Folding + 4-CNOT Ladder — ALREADY EXISTS (0% Novel):**
   - Substituting $\hat{n}_i = (I - Z_i)/2$ into $-\hat{n}_i\hat{n}_j\hat{n}_\ell$ and absorbing linear/quadratic terms into effective fields/couplings (`r_eff`, `J_eff`) is elementary algebra.
   - The 4-CNOT ancilla-free phase gadget `CNOT(i,j) -> CNOT(j,l) -> Rz(l, 2*theta) -> CNOT(j,l) -> CNOT(i,j)` is textbook **Nielsen & Chuang (2000)** and has been extensively published and executed on superconducting/trapped-ion hardware for higher-order QAOA (HUBO) in:
     - **Glos, Krawiec, & Zimborás (*npj Quantum Information* 8, 39, 2022; `arXiv:2009.07309`)** (*Space-efficient binary optimization for variational quantum computing*),
     - **Salehi, Glos, & Miszczak (*Quantum Inf. Process.* 21, 337, 2022)**,
     - **Pelofske, Bärtschi, & Eidenbenz (*npj Quantum Information* 10, 30, 2024; `arXiv:2301.00520` & `arXiv:2312.00997`)** — who already executed **127-qubit ancilla-free cubic `ZZZ` QAOA** at CNOT depth 6 on real IBM heavy-hex hardware,
     - **Shaydulin et al. (*Science Advances* 2024)** — ancilla-free 4-body `ZZZZ` parity networks for LABS on Quantinuum hardware,
     - **Romero, Cadavid et al. (*Communications Physics* 2025; `arXiv:2409.04477`)** — ancilla-free 3-body HUBO via BF-DCQO on 156-qubit IBM hardware.
2. **Zero-Overhead $|x|=k$ Symmetry Post-Selection — ALREADY EXISTS (0% Novel):**
   - Established as a standard NISQ error-mitigation primitive 6–8 years ago by **Bonet-Monroig, Sagastizabal, Singh, & O'Brien (*Phys. Rev. A* 2018)** (*"Low-cost error mitigation by symmetry verification"*), **McArdle, Yuan, & Benjamin (*PRL* 2019)** (*"Error-Mitigated Digital Quantum Simulation"*), **Arute / Google AI Quantum (*Science* 369, 1084–1089, 2020)** (exact particle-number post-selection on Google Sycamore), and **Niroula et al. (*Sci. Rep.* 12, 17171, 2022)** (Hamming-weight preservation/filtering in XY-QAOA text selection).
3. **2D-Grid Co-Design / Hardware-Native Layout & Mixer — ALREADY EXISTS (0% Novel):**
   - Thoroughly studied and experimentally demonstrated by **Harrigan et al. (*Nature Physics* 2021)** (hardware-grid vs. non-planar QAOA on Google Sycamore), **Weidenfeller et al. (*Quantum* 6, 870, 2022; `arXiv:2202.03459`)** (2D grid / heavy-hex qubit placement and SWAP routing), **Pelofske et al. (*npj QI* 10, 30, 2024)** (hardware-native whole-chip higher-order QAOA), and **Sack & Egger (*PRR* 2024)** (SAT-guided variable-to-qubit mapping on superconducting grids).
   - **Bonus Technical Contradiction:** A 2D square grid (`willow_pink`) is **bipartite** and contains **zero triangles (3-cycles)**! Therefore, any 3-hop `ZZZ` clause whose pairwise edges form a triangle CANNOT be embedded without routing overhead (~10–15 `CZ`/triple/layer as `audit_phase1.md` §2d already measured), directly contradicting the "0-SWAP 2D native" narrative whenever 3-hop clauses are actually turned on.
4. **Additional Zero-Novelty Supporting Ingredients in `qbridge_spec.md`:**
   - **CVaR$_\alpha$ ($\alpha = 0.20$) objective:** **Barkoutsos et al. (*Quantum* 4, 256, 2020)** (0% novel).
   - **FALQON feedback schedule:** **Magann et al. (*PRL* 129, 250502, 2022)** and constrained **FALQON-C** (**Rahman et al.**) (note: applying Lyapunov feedback directly to a Hamming-weight-preserving XY driver is a minor recombination, not a main claimed contribution).

---

## Prosecution 4: Claim D — Quantum Combinatorial Optimization for Multi-Hop IR / RAG Evidence Selection + Stage-2 Chiral CTQW

### What `Q-BRIDGE` Claims ([`qbridge_spec.md` §1.1, §2.1, §3.3](qbridge_spec.md#L11-L55))
1. Casts Multi-Hop, Multi-Facet RAG Evidence Selection (`MHMF-ES`) as a hard-constrained, signed, frustrated 2-body + 3-body combinatorial optimization problem generalizing Densest $k$-Subgraph, solved via gate-model constrained QAOA.
2. Uses single-particle Peierls-flux Chiral CTQW + Complex Density-Matrix Interference Scoring in Stage 2 to discover bridge passages and build the sparse signed Hamiltonian $H_C$.

### Sub-Claim D1 (Quantum Combinatorial Optimization for Multi-Hop IR / RAG): **KNOWN INGREDIENT / ENGINEERING RECOMBINATION**

**This field is ALREADY CROWDED, and `Q-BRIDGE`'s core multi-hop RAG thesis was directly scooped 5 months ago:**

1. **Direct Scoop on Multi-Hop RAG Evidence Selection — Singh & Vadlamani (`arXiv:2607.12334`, July 14, 2026):**  
   *"QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers"* ALREADY formulated HotpotQA multi-hop RAG evidence selection as binary combinatorial optimization combining **passage relevance, information-requirement coverage, support strength, redundancy reduction, complementarity/synergy, and budget compactness**—and ALREADY demonstrated beating BM25 and greedy MMR!
2. **Direct Prior Art on Constrained XY-QAOA for Text Selection on Real Hardware — Niroula et al. (*Scientific Reports* 12, 17171, 2022; `arXiv:2206.06290`):**  
   ALREADY solved cardinality-constrained text-subset selection ($\max \sum r_i x_i - \lambda \sum s_{ij} x_i x_j$ s.t. $\sum x_i = k$) via Dicke-initialized **XY-QAOA** and actually **executed it on a real 20-qubit Quantinuum trapped-ion QPU** (whereas `Q-BRIDGE` only simulates circuits classically via `qsimcirq`/QVM!).
3. **Direct 2026 Prior Art on XY-QAOA for Multi-Document Graph Selection — Keith-Norambuena & Flores-Bustos (*Electronics* 15(11), 2487, June 2026):**  
   *"Tensor Network QAOA for Document Graphs: Narrative Map Extraction from News"* ALREADY formulated multi-document graph/storyline subset selection as QUBO and solved it with both transverse-field and **XY-mixer QAOA** (scaled past 16 qubits via MPS tensor networks, benchmarked against SA and Tabu!).
4. **Established Quantum IR / RecSys Optimization Lineage (2021–2026):**  
   **Ferrari Dacrema, Felicioni, & Cremonesi (*RecSys '21*)**, **Ferrari Dacrema et al. (*SIGIR '22*)**, **Pasin, Cunha, Gonçalves, & Ferro (*SIGIR '24*)**, **Pasin & Ferro (*SIGIR '25*, KIMERA)**, and **QuantumCLEF 2023–2026** established the entire paradigm of solving Stage-2/3 IR selection/diversification tasks via quantum combinatorial optimization.
5. **Direct Prior Art on QAOA for Densest $k$-Subgraph (D$k$S):**  
   `Q-BRIDGE`'s Theorem 1 reduces quadratic `MHMF-ES` to Densest $k$-Subgraph — which was ALREADY formulated and benchmarked with Dicke/XY/Grover-mixer QAOA by **Hadfield et al. (*Algorithms* 12(2), 34, 2019)**, **Bärtschi & Eidenbenz (*IEEE QCE* 2020)**, and **Golden, Bärtschi, Eidenbenz, & O'Malley (2023)**.
6. **What Is the ONLY Remaining Delta in Claim D1?**  
   Upgrading Singh & Vadlamani's (2026) **2-local soft-penalty QUBO** for multi-hop RAG to a **3-local ($T_{ij\ell} x_i x_j x_\ell$) hard-constrained gate-model XY-QAOA** (combining Singh & Vadlamani 2026 + Niroula et al. 2022 + Pelofske/Glos/Shaydulin ancilla-free `ZZZ` gadgets). That is textbook **incremental recombination**: taking a 2026 QUBO RAG paper and swapping its solver to a 2022 constrained XY-QAOA + 2022/2024 cubic `ZZZ` gadget.

### Sub-Claim D2 (Stage-2 Chiral CTQW + Complex Density-Matrix Interference): **ALREADY EXISTS (0% Novel)**
1. **Chiral CTQW Physics:** Breaking time-reversal symmetry via Peierls magnetic phases $\varphi_{uv}$ around graph cycles to create directed transport and suppress hub sedentarity was invented in **Zimborás et al. (*Sci. Rep.* 3, 2361, 2013)**, realized experimentally in **Lu et al. (*PRA* 93, 042302, 2016)**, and analyzed for swift routing / sedentarity suppression in **Frigerio & Paris (*Linear Algebra Appl.* 673, 28–45, 2023; *AVS Quantum Sci.* 5, 025001, 2023)**. Running `scipy.sparse.linalg.expm_multiply` on a $V \le 500$ bipartite graph is a purely classical heuristic (zero quantum speedup, as `qbridge_spec.md` §5 concedes).
2. **Complex Density-Matrix Interference Scoring:** Representing a multi-facet query as $\rho_q = \sum_f w_f |\psi_{q,f}\rangle\langle\psi_{q,f}|$ and passages as complex vectors $|\phi_i\rangle \in \mathbb{C}^d$ with interference $\operatorname{Re}(\langle\phi_i|\rho_q|\phi_j\rangle\langle\phi_j|\phi_i\rangle)$ is literally textbook **Quantum-Inspired IR (QIIR)** from **Piwowarski et al. (*CIKM* 2010)**, **Zuccon & Azzopardi (*ECIR* 2010)**, **Wang et al. (*WWW* 2019)**, **Li et al. (*NAACL* 2019)**, and **Sánchez-Bellido et al. (`arXiv:2612.28510`, Dec 2026, QMMR)**!

---

## The Fatal Classical-Solver Reality Check (Why Both Physics and IR Reviewers Will Attack Simultaneously)

Even setting aside prior-art overlap, `Q-BRIDGE` sits inside a **brutal pincer between physics and IR referees**:

1. **The *SIGIR* / *NeurIPS* Pincer ("Why Use a Quantum Computer At All?"):**  
   In real multi-hop RAG, candidate pools have $M \in [10, 50]$ and context budgets $k \in [3, 10]$. As [`audit_phase1.md` §2e](audit_phase1.md#L211-L227) ALREADY proved empirically, on the hardest 3-hop Synergy-Cliff Trap 2:
   - C++ `dwave.samplers.TabuSampler` (with exact zero-penalty Freedman–Drineas cubic linearization) hits $x^*$ with **$P(x^*) = 0.86\text{–}0.92$** — **32× higher** than shallow `Q-BRIDGE` ($p=2$, $P(x^*) = 0.0268$ cross-bucket / $0.0000$ same-bucket, or `0.1172` after patching)!
   - Exact **OR-Tools CP-SAT** solves the exact 3-body `MHMF-ES` objective to **100% provable global optimality in $< 10\text{ ms}$** on a laptop CPU for $M \le 28$ (and typically milliseconds up to $M = 50$ on bounded-degree $\Delta \le 6$ sparse graphs!).
   - Therefore, any IR accuracy gain over BM25 or Greedy MMR comes **100% from formulating the classical objective $F(x)$**, NOT from quantum mechanics! A SIGIR reviewer will ask in one devastating sentence: *"Why should anyone run a noisy 204–822 `CZ` quantum circuit to get an inferior approximation of $F(x)$ when OR-Tools CP-SAT finds the exact global optimum of the identical $F(x)$ in 5 milliseconds on a CPU?"*

2. **The *PRX Quantum* / *Nature* Pincer ("Where Is the Quantum Advantage, New Physics, or Real Hardware Execution?"):**  
   - **No real QPU execution:** Niroula et al. (2022) ran on Quantinuum H1-1; Pelofske et al. (2024) ran 127Q on IBM Washington; Romero et al. (2025) ran 156Q HUBO on IBM; Harrigan et al. (2021) ran on Google Sycamore. `Q-BRIDGE` only runs classical `qsim`/QVM simulations on a Mac.
   - **No quantum scaling advantage demonstrated or proven:** Unlike Shaydulin et al. (*Sci. Adv.* 2024), which demonstrated better empirical exponential scaling than exact classical branch-and-bound on 4-body LABS up to 40 qubits, `Q-BRIDGE` has **zero** evidence of outperforming classical Tabu, Swap-SA, or CP-SAT at any RAG-relevant scale ($M \le 100$ sparse graphs of degree $\Delta \le 6$ are far easier for classical branch-and-bound/Tabu than dense 4-body LABS!).
   - **No novel quantum primitive:** Every gate identity (`PhasedFSim`), mixer fusion (`QAMPA`), CD operator (`CCD-QAOA`, `XY-CD-mixer`), state-prep tree ($W_m$), cubic gadget (`ZZZ`), post-selection (`|x|=k`), and 2D layout exists in prior art.
   - **Misaligned state-prep downgrade:** Replacing $|D_M^k\rangle$ with $\bigotimes |W_{|B_b|}\rangle$ violates initial-mixer alignment (**He et al., *npj QI* 2023**) and zeroes out 87%–99.5% of the feasible subspace.

---

## Final Brutally Honest Bottom Line

> **Question:** *"Would a top venue (PRX Quantum / SIGIR / NeurIPS) accept `Q-BRIDGE`'s quantum core as genuinely novel, or reject it as incremental engineering?"*

### **VERDICT: DECISIVE REJECT AT *PRX QUANTUM*, *NATURE*, *NEURIPS*, AND *ACM SIGIR* (AS A QUANTUM NOVELTY PAPER).**

Be 100% clear-eyed about what will happen in peer review:

1. ***Nature* / *Nature Physics* / *PRX Quantum*:** **Immediate Reject (Desk Reject or Unanimous Reviewer Reject).**  
   Every quantum building block already exists in published 2018–2026 literature (`PhasedFSimGate`, Abrams virtual-$Z$ XY, QAMPA `fSim` fusion, Falla & Safro CCD-QAOA, Ruan XY-CD-mixer, Bärtschi/Cruz/Wang/Onah $W$-state prep, Glos/Pelofske/Shaydulin ancilla-free `ZZZ`, Bonet-Monroig/Google/Niroula post-selection, Harrigan/Weidenfeller 2D grid QAOA). Presenting `PhasedFSimGate` as "Theorem 3" will actively damage credibility with quantum hardware referees. Without either (a) a genuinely new quantum algorithm/theoretical separation OR (b) real QPU hardware demonstration showing scaling advantage over classical solvers on an intractable regime, *PRX Quantum* will reject `Q-BRIDGE` as **incremental domain-applied circuit engineering**.
2. ***NeurIPS*:** **Reject.**  
   No theoretical ML/QC breakthrough, no SOTA multi-hop RAG benchmark win against modern LLM/GraphRAG rerankers, and classical CP-SAT strictly dominates the quantum solver on the exact same objective.
3. ***ACM SIGIR* (Main Research Track):** **Reject if pitched as a "Quantum Novelty" paper.**  
   Singh & Vadlamani (`arXiv:2607.12334`, Jul 2026) already scooped QUBO evidence selection on HotpotQA, and exact classical CP-SAT / Tabu solves `MHMF-ES` faster and more accurately than `Q-BRIDGE` at every RAG candidate pool size ($M \le 100$). A SIGIR paper could **only** survive if reframed completely as a **classical IR paper** (evaluating whether the 3-hop `MHMF-ES` objective + Stage-2 Chiral CTQW actually beats HippoRAG / ColBERT / BGE-Reranker / SetR on real MuSiQue & HotpotQA when solved with CP-SAT), demoting the quantum circuit to a secondary section—which defeats the purpose of claiming quantum novelty!
4. **Where `Q-BRIDGE` *Could* Honestly Be Accepted (If Claims Are Stripped of Hype and Reframed Accurately):**  
   As an **applied NISQ co-design & benchmark paper** at **IEEE QCE**, ***Quantum Machine Intelligence***, ***EPJ Quantum Technology***, or **QuantumCLEF / ACM ICTIR**, honestly framed as: *"An end-to-end 3-body hard-constrained QAOA + QAMPA-PhasedFSim + Chiral-CD engineering pipeline for multi-hop RAG evidence selection, benchmarked under realistic Google Willow/Weber QVM noise against Penalty-QUBO, Full-Dicke XY-QAOA, and classical CP-SAT/Tabu ceilings."*

### What Would Actually Be Required to Achieve Genuine Quantum Novelty?
If the team wants genuine *PRX Quantum*-level novelty rather than incremental recombination, it must stop renaming known `fSim`/QAOA tricks and solve an **unsolved quantum problem**—for example:
1. **Prove or empirically demonstrate a genuine scaling separation** (à la Shaydulin et al., *Sci. Adv.* 2024) on a **dense/frustrated higher-order ($r \ge 3$ or $4$) IR/hypergraph problem class** where OR-Tools CP-SAT, Gurobi, and C++ Tabu *actually fail or scale worse* than fixed-angle/non-variational quantum evolution (not tiny sparse $\Delta \le 6, M \le 24$ graphs where Tabu hits 92%!).
2. **Replace the misaligned Clustered-$W$ hack** with a **provably aligned, provably hardware-efficient initial-state + mixer family** (e.g., exact analytical ground state of a 2D-grid/planar XY-mixer or non-variational multi-stage interacting $k$-particle chiral quantum walk with provable spectral/hitting-time guarantees over classical walks).
3. **Execute on real quantum hardware** (not solely QVM simulation) if making NISQ hardware-native compilation claims.

---

## Verified Prosecution Bibliography (2013–2026)

1. **Zimborás, Z., et al. (2013).** "Quantum Transport Enhancement by Time-Reversal Symmetry Breaking." *Scientific Reports*, 3, 2361.
2. **Lu, D., Zimborás, Z., Laflamme, R., Baugh, J., Lloyd, S., et al. (2016).** "Chiral Quantum Walks." *Physical Review A*, 93, 042302.
3. **Hatomura, T. (2017).** "Shortcuts to adiabaticity in the infinite-range Ising model by mean-field counter-diabatic driving." *Journal of the Physical Society of Japan* (mean-field CD driving).
4. **Kivlichan, I. D., McClean, J. R., Wiebe, N., Gidney, C., Aspuru-Guzik, A., Chan, G. K.-L., & Babbush, R. (2018).** "Quantum Simulation of Electronic Structure with Linear Depth and Connectivity." *Physical Review Letters*, 120, 110501 (`arXiv:1711.04789`).
5. **Bonet-Monroig, X., Sagastizabal, R., Singh, M., & O'Brien, T. E. (2018).** "Low-cost error mitigation by symmetry verification." *Physical Review A* (`arXiv:1807.10050`).
6. **McArdle, S., Yuan, X., & Benjamin, S. (2019).** "Error-Mitigated Digital Quantum Simulation." *Physical Review Letters* (`arXiv:1807.02467`).
7. **Cruz, D., et al. (2019).** "Efficient Quantum Algorithms for GHZ and W States, and Implementation on the IBM Quantum Computer." *Advanced Quantum Technologies* (`arXiv:1807.05572`).
8. **Hadfield, S., Wang, Z., O'Gorman, B., Rieffel, E. G., Venturelli, D., & Biswas, R. (2019).** "From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz." *Algorithms*, 12(2), 34.
9. **Foxen, B., Neill, C., Dunsworth, A., et al. / Google AI Quantum (2020).** "Demonstrating a Continuous Set of Two-Qubit Gates for Near-Term Quantum Algorithms." *Physical Review Letters*, 125, 120504 (`arXiv:2001.08343`).
10. **Abrams, D. M., Didier, N., Johnson, B. R., da Silva, M. P., & Ryan, C. A. (2020).** "Implementation of XY entangling gates with a single calibrated pulse." *Nature Electronics*, 3, 744–750 (`arXiv:1912.04424`).
11. **Arute, F., et al. / Google AI Quantum (2020).** "Hartree-Fock on a superconducting qubit quantum computer." *Science*, 369(6507), 1084–1089 (`arXiv:2004.04174`).
12. **Arute, F., et al. / Google AI Quantum (2020).** "Observation of separated dynamics of charge and spin in the Fermi-Hubbard model." `arXiv:2010.07965` (Eq. 18 `PhasedFSimGate`).
13. **Cade, C., Mineh, L., Montanaro, A., & Stanisic, S. (2020).** "Strategies for solving the Fermi-Hubbard model on near-term quantum computers." *Physical Review B*, 102, 235122 (`arXiv:1912.06007`).
14. **Lacroix, N., et al. (2020).** "Improving the Performance of Deep Quantum Optimization Algorithms with Continuous Gate Sets." *PRX Quantum*, 1, 110304 (`arXiv:2005.05275`).
15. **Wang, Z., Rubin, N. C., Dominy, J. M., & Rieffel, E. G. (2020).** "XY-mixers: analytical and numerical results for the quantum alternating operator ansatz." *Physical Review A*, 101, 012320 (`arXiv:1904.09314`).
16. **Cook, J., Eidenbenz, S., & Bärtschi, A. (2020).** "The Quantum Alternating Operator Ansatz on Maximum $k$-Vertex Cover." `arXiv:1910.13483`.
17. **Bärtschi, A., & Eidenbenz, S. (2020).** "Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation." *IEEE QCE 2020* (`arXiv:2006.00354`).
18. **Harrigan, M. P., et al. (2021).** "Quantum approximate optimization of non-planar graph problems on a planar superconducting processor." *Nature Physics*.
19. **Slate, N., Matwiejew, E., Marsh, S., & Wang, J. B. (2021).** "Quantum walk-based portfolio optimisation." *Quantum*, 5, 513 (`arXiv:2011.08057`).
20. **LaRose, R., Rieffel, E., & Venturelli, D. (2022).** "Mixer-Phaser Ansätze for Quantum Optimization with Hard Constraints" (**QAMPA**). *Quantum Machine Intelligence* (`arXiv:2107.06651`).
21. **Chandarana, P., Hegade, N. N., Paul, K., Albarrán-Arriagada, F., Solano, E., del Campo, A., & Chen, X. (2022).** "Digitized-counterdiabatic quantum approximate optimization algorithm." *Physical Review Research*, 4, 013141 (`arXiv:2107.02789`).
22. **Hegade, N. N., Chandarana, P., Paul, K., Chen, X., Albarrán-Arriagada, F., & Solano, E. (2022).** "Portfolio optimization with digitized counterdiabatic quantum algorithms." *Physical Review Research*, 4, 043204 (`arXiv:2112.08347`).
23. **Wurtz, J., & Love, P. J. (2022).** "Counterdiabaticity and the quantum approximate optimization algorithm." *Quantum*, 6, 635 (`arXiv:2106.15645`).
24. **Chai, Y., Han, Y.-J., Wu, Y.-C., Li, Y., Dou, M., & Guo, G.-P. (2022).** "Shortcuts to Quantum Approximate Optimization Algorithm." *Physical Review A*, 105, 042415 (`arXiv:2112.10943`).
25. **Bärtschi, A., & Eidenbenz, S. (2022).** "Short-Depth Circuits for Dicke State Preparation." `arXiv:2207.09998`.
26. **Aktar, S., Bärtschi, A., Badawy, A.-H. A., & Eidenbenz, S. (2022).** "A Divide-and-Conquer Approach to Dicke State Preparation." *IEEE Transactions on Quantum Engineering* (`arXiv:2112.12435`).
27. **Glos, A., Krawiec, A., & Zimborás, Z. (2022).** "Space-efficient binary optimization for variational quantum computing." *npj Quantum Information*, 8, 39 (`arXiv:2009.07309`).
28. **Salehi, Ö., Glos, A., & Miszczak, J. A. (2022).** "Quadratic and higher-order unconstrained binary optimization of railway rescheduling for quantum computing." *Quantum Information Processing*, 21, 337.
29. **Weidenfeller, J., et al. (2022).** "Scaling of the quantum approximate optimization algorithm on superconducting qubit based hardware." *Quantum*, 6, 870 (`arXiv:2202.03459`).
30. **Niroula, P., Shaydulin, R., Yalovetzky, R., Minssen, P., Herman, D., Hu, S., & Pistoia, M. (2022).** "Constrained quantum optimization for extractive summarization on a trapped-ion quantum computer." *Scientific Reports*, 12, 17171 (`arXiv:2206.06290`).
31. **Brandhofer, S., et al. (2023).** "Benchmarking the performance of portfolio optimization with QAOA." *Quantum Information Processing*, 22, 25 (`arXiv:2207.10555`).
32. **Chen, B., Wu, H., Yuan, H., Wu, L., & Li, X. (2023).** "Quantum Portfolio Optimization: Binary encoding of discrete variables for QAOA with hard constraint." `arXiv:2304.06915`.
33. **He, Z., Shaydulin, R., Chakrabarti, S., Herman, D., Li, C., Sun, Y., & Pistoia, M. (2023).** "Alignment between Initial State and Mixer Improves QAOA Performance for Constrained Optimization." *npj Quantum Information* (`arXiv:2305.03857`).
34. **Frigerio, M., & Paris, M. G. A. (2023).** "Swift chiral quantum walks," *Linear Algebra and its Applications*, 673, 28–45 (`arXiv:2207.05168`); and "Quantum routing of information using chiral quantum walks," *AVS Quantum Science*, 5, 025001.
35. **Pelofske, E., Bärtschi, A., & Eidenbenz, S. (2024).** "Short-depth QAOA circuits and quantum annealing on higher-order Ising models." *npj Quantum Information*, 10, 30 (`arXiv:2301.00520`; scaling follow-up `arXiv:2312.00997`).
36. **Sack, S. H., & Egger, D. J. (2024).** "Large-scale quantum approximate optimization on nonplanar graphs with machine learning noise mitigation." *Physical Review Research*.
37. **Shaydulin, R., et al. (2024).** "Evidence of scaling advantage for the quantum approximate optimization algorithm on a classically intractable problem." *Science Advances*.
38. **Cadavid, A. G., Montalban, I., Dalal, A., Solano, E., & Hegade, N. N. (2024).** "Efficient digitized counterdiabatic quantum optimization algorithm within the impulse regime for portfolio optimization." *Physical Review Applied*, 22, 054037 (`arXiv:2308.15475`).
39. **Romero, S. V., Cadavid, A. G., et al. (2025).** "Bias-Field Digitized Counterdiabatic Quantum Optimization" (**BF-DCQO** for HUBO). *Communications Physics* (`arXiv:2409.04477`).
40. **Ruan, Y., Chen, P., Li, Q., Yang, L., Yuan, Z., Xue, X., Li, X., & Liu, Z. (2025).** "XY-mixer ansatz assisted by counterdiabatic driving for combinational optimization." *Physical Review Research*, 7, 013243.
41. **Onah, C., Firt, R., & Michielsen, K. (2025).** "Empirical Quantum Advantage in Constrained Optimization from Encoded Unitary Designs" (**CE-QAOA**). `arXiv:2511.14296`.
42. **Bucher, D., Janetschek, M., Poppel, M., Stein, J., Linnhoff-Popien, C., & Feld, S. (2026).** "Constrained Quantum Optimization via Iterative Warm-Start XY-Mixers." *New Journal of Physics* (`arXiv:2604.02083`).
43. **Falla, J., & Safro, I. (2026).** "Constrained Counterdiabatic Quantum Approximate Optimization Algorithm for Portfolio Optimization" (**CCD-QAOA**). `arXiv:2605.06858` (May 7, 2026).
44. **Keith-Norambuena, B., & Flores-Bustos, C. (2026).** "Tensor Network QAOA for Document Graphs: Narrative Map Extraction from News." *Electronics*, 15(11), 2487 (June 2026).
45. **Singh, R., & Vadlamani, M. (2026).** "QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers." `arXiv:2607.12334` (July 14, 2026).
46. **Sánchez-Bellido, M., Consuegra-Ayala, J. P., Muñoz, R., & Lloret, E. (2026).** "QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation." `arXiv:2612.28510` (Dec 17, 2026).
47. **Ferenczi, et al. / AmEx & IBM Quantum (2026).** "Constraint preserving quantum circuits for credit line optimization." `arXiv:2612.25371` (Dec 2026).
48. **Ferrari Dacrema et al. (*RecSys* '21, *SIGIR* '22); Pasin, Cunha, Gonçalves, & Ferro (*SIGIR* '24); Pasin & Ferro (*SIGIR* '25, KIMERA); QuantumCLEF (2023–2026).**
