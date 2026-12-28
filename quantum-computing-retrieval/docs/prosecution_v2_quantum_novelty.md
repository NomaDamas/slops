# Hostile Peer-Review Prosecution: Quantum Computing, QML, & QPU Novelty of Track 1 (`AS-IFPP`)

**Prosecutor:** `prosecutor-quantum-qpp` (Zero-Mercy Hostile Referee: *PRX Quantum*, *Quantum*, *Nature Physics*, *PRL*, *NeurIPS*, *ICML*)  
**Mandate:** Answer with 100% unfiltered honesty: *"Is Track 1 (`AS-IFPP`) truly solid, or was it already pointed out in prior literature and lacks real quantum/QPU novelty?"*  
**Targets Prosecuted (Read-Only):**
- [ifpp.py](../src/qbridge_v2/ifpp.py)
- [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py)
- [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md)
- [v2_exp1_ifpp.json](../results/v2_exp1_ifpp.json)
- [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json)
- [v2_exp1f_amazon_baby.json](../results/v2_exp1f_amazon_baby.json)
- Prior internal audits prosecuted for grade inflation: [audit_v2_final_prosecution.md](audit_v2_final_prosecution.md), [audit_v2_exp1e_real_qpu.md](audit_v2_exp1e_real_qpu.md), [audit_v2_exp1f_and_theory.md](audit_v2_exp1f_and_theory.md)

---

## 0. Executive Verdict (Zero Sugarcoating)

**YES — `verifier-track1-final` ([audit_v2_exp1f_and_theory.md](audit_v2_exp1f_and_theory.md)) severely over-inflated the *PRX Quantum* ("Accept / Weak Accept–to–Accept") and *Quantum* ("Solid Accept") verdicts due to internal checklist confirmation bias.**

While Track 1's code is genuinely bug-free, reproducible, and free of data fabrication, **its quantum-computing, quantum-ML, and QPU experimental novelty claims collapse under hostile external peer review.** Seven concrete, quantitatively verified fatal wounds were missed by all three prior internal audits:

1. **The Rigetti `Cepheus-1-108Q` QPU Separation Is a Classical-Strawman Illusion:** In the computational ($Z$) basis (the *only* basis ever measured on hardware), the ideal 7-qubit Dual-Rail GHZ `AS-IFPP` distribution is **100% identically reproduced** (`TVD = 6.15e-16`, `KL = 6.56e-16`, `P(dup) = 6.16e-16`, `R3/R2 = 44.78×`, `W_Hurwitz = ∞`) by a **single-component classical 2-body Ising model** (zero 3-body terms, zero hidden units, zero mixtures!) AND by a **2-component classical mixture of two trivial Symmetric $k$-DPPs** (`max_abs_diff = 1.67e-16`). Even on the **actual noisy Rigetti Job #3 (`395527b8`) histogram**, a classical 2-body Ising fit reproduces post-selected shots to **`TVD = 0.00384` (`KL = 0.00199`, `W_H = 67.3×`, `R3/R2 = 12.00×`)** and raw shots to **`TVD = 0.0497` (`KL = 0.0437`, `W_H = 32.3×`)**. Worse, because no $X/Y$-basis coherence or Bell witness was ever measured on Rigetti, the QPU data **cannot even certify that the 7-qubit state was entangled or non-Gaussian** (an incoherent coin flip between two product/Slater states gives the identical distribution!).
2. **A 3-Hidden-Unit Classical RBM Annihilates `AS-IFPP` on Its Own Synthetic Flagship (Exp 1C) With Half the Parameters:** Track 1 celebrated beating globally-optimal 2-body Ising on synthetic Exp 1C (`M=8`: `KL 0.0047 vs 0.0767`; `M=12`: `KL 0.0451 vs 0.1873`). That comparison hid two trivial classical baselines:
   - A **3-hidden-unit classical RBM** (`31` active params vs `AS-IFPP`'s `55` active / `62` raw params at $M=8$) gets **`KL = 0.000000 ± 0.000000`, `TVD = 0.000028`** (`>100×` better KL, `400×` better TVD than `AS-IFPP Exact`!). At $M=12$ (`seed=0`), a 3-hidden-unit RBM (`43` active params vs `AS-IFPP`'s `106` active / `126` raw params) gets **`KL = 0.000000`, `TVD = 0.000098`** — **`>1,100×` lower TVD than `AS-IFPP Exact` (`0.1102`)**!
   - A **4-component classical Mixture of Symmetric $k$-DPPs** (Kulesza & Taskar 2012; Gartrell 2016) ALSO gets **`KL = 0.000000`, `TVD = 0.000008`** at $M=8$!
3. **Exp 1D's Flagged "Quantum Crossover Regime" (`M=32, k=6..8, t=58`) Is a Blatant Classical-Simulation Blunder:** [v2_exp1_ifpp.json](../results/v2_exp1_ifpp.json) marks `(M=32, r=30, k=6, t=58)` and `(M=32, r=30, k=8, t=58)` as `"quantum_crossover_regime": 1` by quoting Heo et al.'s `9.4 × 10^21` magic-rank ops (`M^3 2^58`). **It forgot its own $U(1)$ Dicke subspace!** $\binom{30}{6} = 593{,}775$ (`4.75 MB` complex64) executes **exactly on 1 laptop CPU core in `0.236 seconds`**, and $\binom{30}{8} = 5{,}852{,}925$ (`46.8 MB` complex64) runs in **`~2.8 seconds` on 1 CPU core** (`< 50 ms` on a single GPU). Furthermore, for **any** fixed $k = 3$ (the *only* $k$ ever trained or run in Exp 1B/1C/1E/1F/marginal trainer), the entire Hilbert space is $\binom{M}{3} = O(M^3)$ — **polynomial-time classically simulable for every $M$ regardless of $t$**!
4. **The Quantum Circuit Ansatz Has ~0% Hardware/Circuit Novelty:** 1D nearest-neighbor Givens rotations + diagonal Hubbard `CZ`/`RZZ` phases is literally the standard 1D Fermi–Hubbard / doped-matchgate ansatz from **Jozsa & Miyake (2008)**, **Brod & Childs (2014)**, **Kivlichan et al. (*PRL* 2018)**, **Hebenstreit et al. (*PRL* 2019)**, **Arute et al. (*Science* 2020)**, and **Stanisic et al. (*Nature Comms.* 2022)**. Using non-Gaussian fermionic circuits as generative samplers was already introduced by **Bakó, Kolarovszki, & Zimborás (`arXiv:2511.13844`, Nov 2025, *Fermionic Born Machines*)**, which trained up to **160 qubits** classically.
5. **The "Active-Subspace Duplicate Beam-Splitter" Executed in Hardware Is Literally a Post-Hoc Classical Coin Flip:** In every experiment (`Exp 1B/1C/1D/1E`, `ifpp_marginal_trainer`), `U_FLO(V)` reduces to applying a disjoint terminal `givens(π/4)` between an active boundary qubit (`0` or `r-1`) and an empty `|0>` ancilla **immediately before $Z$-basis measurement** — zero quantum interference with the rest of the circuit! Spending extra physical qubits and CZ gates on a noisy QPU to perform a classical 50/50 coin flip (which degrades `P(dup)` from `0` to `0.0069` under noise and limits the 1D snake to $\le 2$ boundary duplicate pairs) is gratuitous quantum overhead.
6. **"Bakó-Style Marginal Trainer" ([ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py)) Is a Misnomer That Collapses With $M$:** Unlike Bakó et al. (`arXiv:2511.13844`), which puts magic at the *input* before a single FLO layer to get exact polynomial-time classical gradients at **160 qubits**, `AS-IFPP`'s interleaved Hubbard layers break Gaussian operator decomposition. The trainer therefore falls back to black-box SPSA (`4,802` circuit evals = `19.67M` shots per $M=16$ run, `~$8,300` on Rigetti!) whose recovered triangle mass **collapses from `57%` of target ($M=16$) $\to$ `36%` ($M=20$) $\to$ `24%` ($M=24$)** (masked by an $M^3$-inflated `"33.7× enrichment vs uniform"` metric) and has **no barren-plateau protection** in the universal $\mathfrak{su}(\binom{r}{k})$ DLA regime.
7. **On Real Data (Exp 1F Amazon Baby Registry), Quantum Loses Unanimously:** Convex 2-body classical Ising (`0.05–0.09 s` CPU) beats `AS-IFPP` on **`25/25`** Primary splits, **`10/10`** $M=16$ splits, and **`5/5`** `strollers` splits, and no real category ever approaches the `9×` PSD-NDPP barrier (`max 3.77×` at $M=12$, `4.52×` at $M=16$).

### Unfiltered Venue Verdict Table (Correcting `verifier-track1-final`'s Grade Inflation)

| Venue | `verifier-track1-final` Verdict (Inflated) | **Hostile Reality Verdict (As-Built Today)** | Why |
| :--- | :---: | :---: | :--- |
| ***PRX Quantum*** | Accept / Weak Accept–to–Accept | **STRONG REJECT / DESK REJECT** | Fails every 2025–2026 *PRX Quantum* QML/NISQ gate: classical 2-body Ising replicates the entire Rigetti QPU run (`TVD = 0.0038` post, `6e-16` ideal); 3-hidden-unit RBM crushes Exp 1C (`KL = 0.000000`); `M=32` crossover is a 0.24–2.8 s laptop blunder; 7Q Gaussian-rank-2 QPU run has zero entanglement witness and zero quantum advantage. |
| ***Quantum*** | Solid Accept | **REJECT / WEAK REJECT** *(salvageable to **Borderline / Weak Accept** ONLY after major reframing as a pure theory + physics-witness paper)* | *Quantum* accepts clean theory + modest experiments if claims are 100% airtight, but will reject any paper with the `M=32` Dicke-simulation blunder, omitted RBM/mixture/Ising baselines on Rigetti & Exp 1C, and inflated "Bakó-style" / "hardware separation" framing. |
| ***Physical Review A (PRA)*** / ***Quantum Science & Technology (QST)*** | *(not rated)* | **Borderline Accept / Weak Accept** *(after fixing Exp 1D + disclosing classical Ising/RBM/mixture equivalence)* | Realistic home for an honest, well-engineered physics study contrasting free-fermion vs. interacting-fermion point-process correlations (with a nice algebraic PSD-NDPP theorem and small Rigetti/Willow/Heron characterization). |
| ***Quantum Machine Intelligence (QMI)*** | *(not rated)* | **Weak Accept** *(after fixes)* | Fits QML empirical/expressivity benchmarking with honest negative real-world results. |
| ***NeurIPS*** / ***ICML*** / ***ACM SIGIR*** | Borderline/Weak Reject (*NeurIPS*); Reject (*SIGIR*) | **STRONG REJECT** | Unanimous: classical 0.09 s Ising wins 25/25 real splits; 3-hidden-unit RBM wins synthetic Exp 1C by `>100×–1,100×`; no practical ML/IR value. |

---

## 1. Exhaustive Prior-Art Prosecution (2018–2026): What Is Scooped vs. Actually Un-Scooped?

Live literature searches across *arXiv*, *PRX Quantum*, *Quantum*, *PRL*, *Nature Communications*, *eLife*, *J. Phys. A*, *NeurIPS*, and *ICML* (2018–2026) map the exact prior-art landscape surrounding `AS-IFPP`:

### 1.1 Prior-Art Overlap Matrix

| Component of Track 1 (`AS-IFPP`) | Closest Published Prior Art (Verified 2005–2026) | Novelty Rating | Ruthless Referee Verdict |
| :--- | :--- | :---: | :--- |
| **Quantum DPP / Free-Fermion Subset Samplers & QPU Runs** | • **Kerenidis & Prakash** (`arXiv:2202.00054`, 2022): Q-DPPs via subspace states & Clifford loaders (`RBS` Givens gates).<br>• **Kazdaghli, Kerenidis, Prakash, Kieckbusch, & Teare** (*eLife* 2024, `arXiv:2303.17893`): Q-DPP sampling on **real IBM quantum hardware** for clinical imputation.<br>• **Bardenet, Fanuel, & Feller** (*J. Phys. A* 2024, `arXiv:2305.15851`): Quantum sampling of DPPs & **Pfaffian point processes** (superconductor circuits) validated on **5Q IBM hardware**.<br>• **Fanuel & Bardenet** (`arXiv:2503.05906`, 2025): Bypassing QR orthogonalization in Q-DPPs.<br>• **Langer et al.** (`arXiv:2603.05675`, Mar 2026): Optimal matchgate preparation of fermionic Gaussian states. | **0% novel** (baseline only) | Free-fermion Q-DPPs & Pfaffian point processes on real QPUs are completely established. |
| **Non-Gaussian Fermionic Circuits / Doped Matchgates as Universal & Generative Samplers** | • **Bravyi (2005)**, **Jozsa & Miyake (*Proc. R. Soc. A* 2008)**, **Brod & Childs (*QIC* 2014)**: Matchgates/FLO + any parity-preserving non-Gaussian 2Q gate (`CZ`/`SWAP`) = universal.<br>• **Kivlichan et al. (*PRL* 2018)**, **Arute et al. (*Science* 2020)**, **Stanisic et al. (*Nat. Comms.* 2022)**, **Phasecraft 72Q Hubbard (2024–2026)**: 1D Givens + nearest-neighbor Hubbard `CZ`/`RZZ` on superconducting hardware.<br>• **Hebenstreit et al. (*PRL* 2019)**: All pure fermionic non-Gaussian states are magic states.<br>• **Oszmaniec, Dangniam, Morales, & Zimborás (*PRX Quantum* 2022)**: *Fermion Sampling* quantum advantage via FLO + magic.<br>• **Bakó, Kolarovszki, & Zimborás (`arXiv:2511.13844`, Nov 2025)**: ***Fermionic Born Machines*** — generative modeling via FLO + magic states, classically trained up to **160 qubits** via Gaussian operator decomposition.<br>• **Recio-Armengol, Ahmed, & Bowles (2025)**: *Train on classical, deploy on quantum* — **1,000-qubit** IQP Born machines (and 64–153Q IBM Heron deployment in 2025–2026).<br>• ***Unitary Designs from Doped Matchgate Circuits* (*PRX Quantum*, Nov 2026)**; **Yoshioka et al. (FQAOA)**; **Collura et al. (*Quantum* 2026)** (DPP-based sampling for fermionic magic). | **~5–10% novel** (repackaging only) | **HEAVILY OVERLAPPED.** The circuit (`FLO + Hubbard CZ/RZZ` on a 1D snake) is textbook 2018–2022 Fermi–Hubbard. Using non-Gaussian fermionic circuits as generative Born machines was **directly scooped by Bakó et al. (`arXiv:2511.13844`)** at **160Q** (vs. Track 1's `7–24Q`). |
| **Classical Simulation of Non-Gaussian Fermionic Circuits** | • **Dias & König (*Quantum* 2024)**: Fermionic Gaussian extent simulation.<br>• **Reardon-Smith, Oszmaniec, & Korzekwa (*Quantum* 2024)**: Quasiprobability simulation of FLO-dominated circuits.<br>• **Cudby & Strelchuk (`arXiv:2307.12654`, 2023)**: Gaussian decomposition of matchgate magic states.<br>• **Mele & Herasymenko (*PRX Quantum* 6, 010319, Jan 2025)**: Efficient learning with $t$ non-Gaussian gates.<br>• **Sierant, Stornati, & Turkeshi (*PRX Quantum* 7, 010302, Jan 2026)** & **Tarabunga (*PRX Quantum* 7, 033065, 2026)**: Fermionic magic monotones & Bell sampling.<br>• **Heo, Reardon-Smith, Oszmaniec, Zimborás, & Oh (`arXiv:2609.40187`, Sep 2026)**: Fast exact sampling & correlator estimation for FLO + magic inputs. | **Used incorrectly in Exp 1D** | All circuits Track 1 ever executed (`7Q, 2 CZ`, Gaussian rank `2`; `M=8..16`) are simulated in **microseconds–milliseconds**, and even Exp 1D's `"crossover"` (`M=32, k=6..8, t=58`) runs in **0.24–2.8 s** classically in the Dicke sector! |
| **Quantum Boltzmann Machines (QBMs) & Born Machine Expressivity** | • **Amin et al. (*PRX* 2018)**, **Zoufal et al. (*QMI* 2021)**, **Coopmans & Benedetti (*Comm. Phys.* 2024)**, **Wilde / Patel (EQBMs 2025–2026)**.<br>• **Bowles, Ahmed, & Schuld (`arXiv:2403.07059`, 2024)**: *"Better than classical? The subtle art of benchmarking QML."*<br>• **Cerezo, Diaz, Bermejo, et al. (*Nat. Comms.* 2024/2025)**: DLA barren-plateau theory & classical simulability trilemma. | **Exposes Track 1's blind spots** | Track 1 fails the exact benchmarking & trainability tests laid out by Bowles–Ahmed–Schuld (2024) and Cerezo et al. (2024/2025). |
| **Framing: Interacting Fermions Specifically as a Point Process Beyond PSD-NDPPs** | • **Gartrell et al.** (*NeurIPS* 2019, *ICML* 2020, *AISTATS* 2021/2022) & **Poinas** (*EJP* 2024/2026): Classical nonsymmetric DPPs.<br>• **Mixtures of DPPs** (Kulesza & Taskar 2012; Gartrell *RecSys* 2016; Mariet & Sra): Classical mixtures already induce positive correlations beyond single-kernel DPPs/NDPPs. | **Literally unprinted framing, weak significance** | **Answer to Q1a:** No prior paper (2018–2026) literally proposed *"interacting fermions (FLO + Hubbard CZ) as a point process beating PSD-NDPPs."* **However**, that is a narrow taxonomic reframing because (i) non-Gaussian fermionic generative models already exist (Bakó et al. 2025), and (ii) beating *single-kernel* PSD-NDPPs is trivially accomplished by classical 2-body Ising models, 2-component Sym-$k$-DPP mixtures, and 3-hidden-unit RBMs! |
| **Active-Subspace / Duplicate-Pair Passive Beam-Splitter (`U_FLO(V)`)** | • Standard passive fermionic beam-splitter (`givens(π/4)`) / dual-rail mode splitting (elementary textbook quantum optics). | **Literally unprinted label, mathematically trivial on hardware** | **Answer to Q1b:** No prior paper called this *"Active-Subspace Unitary Decomposition for duplicate-pair Pauli exclusion."* **However**, in every experiment actually run (Exp 1B–1E & marginal trainer), it is **just a disjoint terminal 50/50 beam-splitter on `(active_qubit, |0>)` right before $Z$-measurement** — functionally 100% identical to running on $r$ qubits and flipping a classical coin in post-processing! (See §3.3.) |

---

## 2. The Classical-Ising, Classical-Mixture, & Classical-RBM Destruction (Quantitative Proof)

All numbers below were independently computed directly against Track 1's own code ([ifpp.py](../src/qbridge_v2/ifpp.py), [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py)) and verbatim QPU data ([v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json)).

### 2.1 Trivial Classical Models Violate $\mathcal{W}_{\text{Hurwitz}} \le 1$ and $R_3/R_2 < 9$ Without Bound

1. **Trivial 2-Component Classical Mixture:** $P_{\text{mix}} = (1 - \epsilon)\delta_{000} + \epsilon\delta_{111}$ has $q_{100} = q_{010} = q_{001} = q_{110} = q_{101} = q_{011} = 0$, giving:
   $$\mathcal{W}_{\text{Hurwitz}}(P_{\text{mix}}) = +\infty, \qquad R_3 = \frac{1}{\epsilon^2}, \qquad R_2 = \frac{1}{\epsilon}, \qquad \frac{R_3}{\max(1, R_2)} = \frac{1}{\epsilon} \xrightarrow{\epsilon \to 0} +\infty.$$
2. **Trivial 1-Parameter Classical 2-Body Ferromagnetic Ising Model (ZERO 3-Body Terms, ZERO Mixtures!):**  
   On 3 binary variables $x \in \{0, 1\}^3$, let $P_{\text{Ising}}(x) \propto \exp\!\bigl(h(x_1 + x_2 + x_3) + J(x_1 x_2 + x_2 x_3 + x_1 x_3)\bigr)$. Then $q_{000} q_{111} \propto e^{3h+3J}$ while $\bigl(\sum_{\text{cyc}}\sqrt{q_i q_{jk}}\bigr)^2 = \bigl(3\sqrt{e^h \cdot e^{2h+J}}\bigr)^2 = 9 e^{3h+J}$, yielding the **exact closed-form analytic identity**:
   $$\mathcal{W}_{\text{Hurwitz}}(P_{\text{Ising-2body}}) = \frac{1}{9} e^{2J} \quad (> 1 \text{ for all } J > \ln 3 \approx 1.0986).$$
   Verified numerically (choosing $h = -\frac{3}{2}J + \frac{1}{2}\ln\frac{\epsilon}{1-\epsilon}$ with $\epsilon = \sin^2(0.15) = 0.02233$):

| Classical 2-Body Ising Coupling $J$ | $p_{123}$ | $R_3$ | $R_2$ | $R_3/\max(1, R_2)$ (vs. `9×`) | $\mathcal{W}_{\text{Hurwitz}}$ (vs. `1.0`) | Exact $\frac{1}{9}e^{2J}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.0` | `0.00069` | `14.13×` | `2.59×` | `5.45×` | `0.82×` | `0.82×` |
| `1.1` | `0.00061` | `18.95×` | `2.90×` | `6.54×` | **`1.00×`** | `1.00×` |
| `1.5` | `0.00035` | `62.85×` | `4.58×` | **`13.73×`** | **`2.23×`** | `2.23×` |
| `2.0` | `0.00017` | `290.06×` | `8.30×` | **`34.94×`** | **`6.07×`** | `6.07×` |
| `3.0` | `0.00004` | `6,317.88×` | `28.49×` | **`221.76×`** | **`44.83×`** | `44.83×` |
| `3.5` | `0.00002` | `29,346.34×` | `53.67×` | **`546.76×`** | **`121.85×`** | `121.85×` |
| `5.0` | `<1e-5` | `2,844,370×` | `384.28×` | **`7,401.77×`** | **`2,447.39×`** | `2,447.39×` |

### 2.2 Nuclear Kill Shot on Rigetti `Cepheus-1-108Q` (Exp 1B & Exp 1E): Ideal AND Noisy QPU Data Are Replicated by Classical 2-Body Ising & a 2-Component Sym-$k$-DPP Mixture!

Look at the exact 7-qubit state prepared in Exp 1B and Exp 1E (`build_dual_rail_ghz_as_ifpp(theta=0.15)`):
$$|\psi_{\text{ref}}(\theta)\rangle = \cos\theta \underbrace{\left(\frac{|1110000\rangle + |0110001\rangle}{\sqrt{2}}\right)}_{\text{1 Slater determinant } |\psi_1\rangle} + \sin\theta \underbrace{|0001110\rangle}_{\text{1 Slater determinant } |\psi_2\rangle}.$$

1. **Fermionic Gaussian Rank = 2 & Zero Basis-Measurement Interference:** $|\psi_{\text{ref}}(\theta)\rangle$ is a superposition of **only two Slater determinants** whose computational-basis supports (`{1110000, 0110001}` vs. `{0001110}`) are **100% disjoint**. Therefore, in the $Z$-basis (the *only* basis ever measured on Willow, Kingston, or Rigetti!), **all quantum cross-terms vanish identically**:
   $$P_{\text{AS-IFPP}}^{\text{7Q}}(x) = \cos^2\theta\, P_{\text{Sym-k-DPP}(Q_1)}(x) + \sin^2\theta\, P_{\text{Sym-k-DPP}(Q_2)}(x).$$
   Verified in Python: a **2-component classical mixture of two trivial rank-3 Symmetric $k$-DPPs** matches the ideal 7-qubit `AS-IFPP` distribution to **`max_abs_diff = 1.665e-16`**.
2. **Exact Reproduction by a SINGLE-COMPONENT Classical 2-Body Ising Model (Zero Mixtures, Zero 3-Body Terms!):**  
   On fixed $|x|=3$ over 7 bits, put purely pairwise repulsion $J_{0,6} = -\Lambda$ (duplicate exclusion) and $J_{u,v} = -\Lambda$ for $u \in \{0,1,2,6\}, v \in \{3,4,5\}$, plus 1-body field $h_3 = h_4 = h_5 = \frac{1}{3}\ln(2\tan^2\theta)$. The *only* three surviving $|x|=3$ bitstrings are `1110000`, `0110001`, and `0001110` with exact ideal weights!
   - At $\Lambda = 10$: `TVD = 4.44e-5`, `KL = 4.44e-5`, `P(dup) = 4.44e-5`, `R3/R2 = 44.781×`.
   - At $\Lambda = 35$: **`TVD = 6.153e-16`, `KL = 6.562e-16`, `P(dup) = 6.164e-16`, `R3/R2 = 44.7793×`, `W_Hurwitz = ∞`**!
3. **Fitting a Classical 2-Body Ising Model Directly to ACTUAL Physical Rigetti Job #3 (`395527b8`) Shots:**

| Rigetti Job #3 (`395527b8`, $N=2560$ raw / $1874$ post) | Classical 2-Body Ising Fit `KL` | Classical 2-Body Ising Fit `TVD` | `R3/max(1,R2)` (Rigetti vs. Ising Fit) | `R3/mean(R2)` (Rigetti vs. Ising Fit) | $\mathcal{W}_{\text{Hurwitz}}$ (Rigetti vs. Ising Fit) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Post-Selected `|x|=3` (35 states)** | **`0.001990`** | **`0.003843`** (`0.38%`!) | `12.23×` vs. **`12.00×`** | `15.85×` vs. **`15.55×`** | `81.09×` vs. **`67.32×`** |
| **RAW Un-Post-Selected (128 states)** | **`0.043693`** | **`0.049675`** (`4.97%`!) | `8.38×` vs. **`8.29×`** | `11.61×` vs. **`11.48×`** | `34.80×` vs. **`32.34×`** |

4. **Zero Quantum Coherence / Entanglement Verification on Rigetti:** Because Rigetti Jobs #1–#3 measured **only** `MEASURE q ro[q]` ($Z$-basis), the physical hardware experiment cannot distinguish the intended entangled GHZ state $|\psi_{\text{ref}}\rangle$ from the **completely decohered classical mixed state** $\rho_{\text{cl}} = \cos^2\theta|\psi_1\rangle\langle\psi_1| + \sin^2\theta|\psi_2\rangle\langle\psi_2|$ (which has zero inter-rail entanglement and zero quantum coherence!). A *PRX Quantum* experimental referee will immediately ask why no GHZ parity / $X$-basis witness was measured on a 7-qubit circuit.

### 2.3 Classical RBM & Mixture-of-Sym-$k$-DPPs Annihilate `AS-IFPP` on Exp 1C (`M=8` & `M=12`)

Track 1 ([as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md) §5.2) highlighted `AS-IFPP Exact` beating globally-optimal 2-body classical Ising on synthetic Exp 1C (`M=8`: `KL 0.0047 vs 0.0767`, `p = 0.00195`). **That win relies entirely on restricting the classical baseline to 0 hidden units (28 active params) while giving `AS-IFPP` 55 active / 62 raw parameters.** Adding **just 3 classical hidden units** (a tiny 2-body visible-hidden RBM with *fewer* parameters than `AS-IFPP`!) or a **4-component mixture of Symmetric $k$-DPPs** completely obliterates `AS-IFPP`:

| Benchmark (`make_triadic_catalog_instance`) | Model | Active Params (Raw) | `KL` (Mean $\pm$ Std) | `TVD` (Mean $\pm$ Std) | Verdict vs. `AS-IFPP Exact` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp 1C `M=8, k=3` (5 seeds `0..4`)** | `gartrell_psd_ndpp` | `64` | `0.3302 ± 0.0255` | `0.3146 ± 0.0298` | Loses (single-kernel wall) |
| | `classical_2body_ising_mle` (`0` hidden) | `28` (`36`) | `0.0767 ± 0.0073` *(10s)* | `0.0653 ± 0.0053` *(10s)* | Loses (no hidden units / 3-body terms) |
| | `AS-IFPP` LIVE `willow_pink` (noisy) | `55` (`62`) | `0.0721 ± 0.0094` | `0.1295 ± 0.0116` | Worse TVD than 0-hidden Ising! |
| | `AS-IFPP` `ibm_kingston` (noisy sim) | `55` (`62`) | `0.0145 ± 0.0023` | `0.0476 ± 0.0071` | Beaten by 2-hidden RBM & 3-comp DPP mix |
| | **`AS-IFPP Exact` (noiseless)** | `55` (`62`) | `0.002365 ± 0.001796` *(10s: `0.0047`)* | `0.011325 ± 0.007877` *(10s: `0.0162`)* | — |
| | **Classical RBM (`n_h = 2`, 2-body only)** | **`23`** | `0.042181 ± 0.003835` | `0.032402 ± 0.002576` | Beats `willow_pink` & Kingston TVD |
| | **Classical RBM (`n_h = 3`, 2-body only)** | **`31`** (`44%` fewer!) | **`0.000000 ± 0.000000`** | **`0.000028 ± 0.000011`** | **CRUSHES `AS-IFPP Exact` (`>100×` KL, `400×` TVD)!** |
| | **Classical Mixture of `3` Sym $k$-DPPs** | `66` | `0.016661 ± 0.002091` | `0.022577 ± 0.001950` | Beats noisy Willow & Kingston TVD |
| | **Classical Mixture of `4` Sym $k$-DPPs** | `88` | **`0.000000 ± 0.000000`** | **`0.000008 ± 0.000002`** | **CRUSHES `AS-IFPP Exact` (`>1,400×` TVD)!** |
| **Exp 1C `M=12, k=3` (`seed = 0`)** | `AS-IFPP` LIVE `willow_pink` (noisy) | `106` (`126`) | `0.242035` | `0.286305` | Worse than 0-hidden 2-body Ising (`0.1873 / 0.1780`) |
| | `AS-IFPP` `ibm_kingston` (noisy sim) | `106` (`126`) | `0.081665` | `0.152939` | — |
| | **`AS-IFPP Exact` (noiseless)** | `106` (`126`) | `0.045140` | `0.110231` | — |
| | **Classical RBM (`n_h = 3`, 2-body only)** | **`43`** (`2.5×` fewer!) | **`0.000000`** (`2.83 s`) | **`0.000098`** | **CRUSHES `AS-IFPP Exact` (`>1,100×` TVD)!** |
| | **Classical RBM (`n_h = 4`, 2-body only)** | **`54`** (`2.0×` fewer!) | **`0.000000`** (`4.29 s`) | **`0.000021`** | **CRUSHES `AS-IFPP Exact` (`>5,200×` TVD)!** |

And on **real Amazon Baby Registry data ([v2_exp1f_amazon_baby.csv](../results/v2_exp1f_amazon_baby.csv))**, you don't even need hidden units:
- **Primary Top-5 (`M=12, k=3`, $n=25$):** `ising_2body` (`0.090 s`) **`4.4403 NLL / 76.86% MPR / 40.64% Hit@1`** beats `as_ifpp_exact` (`5.216 s`) **`4.4994 / 75.55% / 39.48%`** on **`25/25` splits** (`p < 1e-5`); `as_ifpp_exact` even trails `gartrell_psd_ndpp` (`4.4887 / 76.14% / 39.84%`) in pooled means!
- **Scaling Top-2 (`M=16, k=3`, $n=10$):** `ising_2body` (`0.054 s`) **`5.2000 / 77.60% / 36.72%`** beats `as_ifpp_exact` (`7.211 s`) **`5.2983 / 75.73% / 34.77%`** on **`10/10` splits**, and `as_ifpp_exact` loses **`0/10`** to `gartrell_psd_ndpp` on Hit@1 (`34.77% vs 36.21%`, `p = 0.0078`).
- **High-Exclusivity Diagnostic (`strollers`, $n=5$):** `ising_2body` (`0.062 s`) **`3.1943 / 92.37% / 71.59%`** crushes `as_ifpp_exact` (`5.406 s`) **`3.3670 / 89.66% / 67.83%`** on **`5/5` splits**.

---

## 3. Three Additional Structural Flaws Missed by Prior Audits

### 3.1 The Exp 1D Classical-Simulation Blunder (`M=32, k=6..8` Runs in `0.24–2.8 s` on a Laptop!)

In [ifpp.py:L2236-L2272](../src/qbridge_v2/ifpp.py#L2236-L2272) and [v2_exp1_ifpp.json:L2904-L2962](../results/v2_exp1_ifpp.json#L2904-L2962), `exp1d_scaling_frontier` defines `"quantum_crossover_regime": (m >= 32 and magic_t >= 30)`, flagging `(M=32, r=30, k=6, t=58)` and `(M=32, r=30, k=8, t=58)` as classically intractable because `heo2026_magic_ops_log10 = 21.975` (`9.4 × 10^21` ops).

**This is a severe classical-complexity error that any *PRX Quantum* referee will catch in 10 seconds:**
1. **Exact $U(1)$ Dicke-Sector Statevector Triviality:** Because `AS-IFPP` strictly conserves particle number $k$, the exact Hilbert-space dimension is $\binom{r}{k}$ (NOT $2^M$ and NOT $M^3 2^t$!). Direct timing on 1 local CPU core:
   - **`(M=32, r=30, k=6, t=58)`:** $\binom{30}{6} = 593{,}775$ amplitudes (**`4.75 MB` in `complex64`**), `202` Givens + `2` Hubbard layers $\implies$ **`0.236 seconds` exact forward pass** (`~10^{11}` times cheaper than Heo26's `9.4e21`!).
   - **`(M=32, r=30, k=8, t=58)`:** $\binom{30}{8} = 5{,}852{,}925$ amplitudes (**`46.8 MB` in `complex64`**) $\implies$ **`~2.8 seconds` on 1 CPU core** (`< 0.05 s` on 1 GPU)!
   - **Every fixed-$k=3$ experiment in the entire repo** (`Exp 1B, 1C, 1E, 1F`, marginal trainer `M=16..24`): $\binom{M}{3} = O(M^3)$ — **polynomial-time classically simulable for every $M$** (even $M=100, k=3$ is only `161,700` amplitudes!).
2. **Shallow 1D Snake MPS Light-Cone Triviality:** `build_1d_snake_flo_schedule` uses a **1D nearest-neighbor chain** with `n_int_layers=2, mid_sublayers=2, w_sublayers=2`. Starting from a $k$-fermion Slater determinant (cut Schmidt rank $\le 2^k$) and applying 2 nearest-neighbor Hubbard layers + 4 nearest-neighbor brickwall Givens sublayers increases 1D MPS bond dimension by at most $2 \times 4 \times 2 \times 4 = 64$. Thus, for bounded $k$, **1D MPS simulates `AS-IFPP` in $O(M)$ linear time**!
3. **The Unnavigable Fidelity–Intractability Scissors:** Actually escaping **all three** classical simulators simultaneously (Dicke statevector $\binom{r}{k} \gtrsim 10^{10}$, Heo26/Dias–König magic rank $t \gtrsim 40$, AND 1D MPS bond dimension $\chi \gtrsim 10^4$) requires at least **`M >= 48, k >= 12`** ($\binom{46}{12} = 3.89 \times 10^{10}$, `311 GB`) **AND** $\gtrsim 25\text{--}30$ 1D brickwall layers (or a 2D interaction graph), requiring **`> 1,500–2,500` two-qubit gates** — at which point NISQ 2Q fidelity collapses to `0.998^{2000} ≈ 1.8%` on `ibm_kingston` and `0.99656^{2000} ≈ 0.1%` on `willow_pink`!

### 3.2 "Bakó-Style Marginal Trainer" Misnomer, Shot Cost, & Trainability Collapse

Calling [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py) *"Bakó-Style"* misrepresents **Bakó, Kolarovszki, & Zimborás (`arXiv:2511.13844`, Nov 2025)**:
- **What Bakó et al. actually did:** Put parameterized 4-mode magic states at the *input* followed by a **single** FLO layer (`U_FLO |magic>`). Because Heisenberg evolution of local number operators under a *single* FLO layer preserves low-degree Majorana structure, Bakó et al. evaluate exact local marginals and gradients **100% classically with ZERO shots up to 160 qubits** without barren plateaus.
- **What `AS-IFPP` actually does:** Interleaves multiple Hubbard `RZZ` interaction layers *between* FLO layers (`FLO -> Hubbard -> FLO -> Hubbard -> FLO`). That **destroys** Bakó's exact classical Gaussian-operator decomposition (Majorana operator rank explodes as $2^{O(t)}$!).
- **Resulting trainability & cost flaws in [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py):**
  1. **Monotonic collapse with $M$ masked by an $M^3$ baseline trick:** In Table 5.1 of [as_ifpp_fixed_k_theory.md](as_ifpp_fixed_k_theory.md), target triangle mass stays constant (`0.589 / 0.579 / 0.619`), yet `AS-IFPP`'s **recovered triangle mass collapses monotonically**: **`0.338` (`57.4%` of target at $M=16$) $\to$ `0.211` (`36.4%` at $M=20$) $\to$ `0.150` (`24.2%` at $M=24$)**, and loss reduction drops **`7.3× -> 3.3× -> 2.3×`**. Reporting *"33.7× enrichment vs. uniform"* masks this 2.4× collapse only because the uniform baseline shrinks as $1/\binom{M}{3} \propto M^{-3}$!
  2. **Prohibitive QPU shot cost:** 400-step SPSA uses `4,802` circuit evaluations $\times$ `4,096` shots = **`19.67M` quantum shots** per single $M=16$ training run (`~$8,300` at Rigetti Azure rates!). *(Note: Independent check confirmed removing CRN on 4,096 shots only modestly degrades `M=16` 200-step SPSA loss from `0.3460 -> 0.3715`, so CRN itself is not the main flaw — the `20M` shot bill and the scaling collapse are.)*
  3. **Zero barren-plateau guarantee:** By **Brod & Childs (2014)** and **Cerezo et al. (*Nature Comms.* 2024/2025)**, nearest-neighbor Givens + Hubbard `CZ` generates the full $\mathfrak{su}(\binom{r}{k})$ Dynamical Lie Algebra on the $k$-particle sector, which **provably suffers exponential barren plateaus** as depth and $\binom{r}{k}$ scale into the non-simulable $k = \Theta(M)$ regime.

### 3.3 The Hardware "Active-Subspace Duplicate Beam-Splitter" Is a Post-Hoc Classical Coin Flip

Look at [ifpp.py:L1838-L1841](../src/qbridge_v2/ifpp.py#L1838-L1841) and [ifpp_marginal_trainer.py:L590-L595](../src/qbridge_v2/ifpp_marginal_trainer.py#L590-L595):
- Every hardware/simulated experiment (`Exp 1B, 1C, 1D, 1E`, marginal trainer) uses **only disjoint exact duplicate pairs `(a, b)`** placed on boundary qubits (`0` and `r-1`), applying `givens(π/4)` between `a` and an empty `|0>` qubit `b` **at the very end of the circuit right before $Z$-basis measurement** (`build_active_subspace_unitary_from_features` for non-disjoint SVD near-duplicates is dead across all experiments, and Exp 1F has `0` duplicate pairs).
- Because measurement immediately follows, `givens(π/4)` on `(a, |0>)` performs **zero quantum interference** with any other mode — it maps `|00> -> |00>` and `|10> -> (|10> + |01>)/√2`, which in $Z$-basis readout is **100% mathematically identical to measuring the $r$-qubit active register and flipping a fair classical coin whenever `x_a == 1`** (literally how `sample_as_ifpp_shots` implements it!).
- Paying real QPU qubits, `2–3` extra `CZ` gates, noise-induced duplicate leakage (`P(dup) = 0.0069` on Rigetti Job #3 vs. `0.0000` classically!), and a severe topological cap of `<= 2` boundary duplicate pairs on a 1D snake just to execute a post-measurement 50/50 coin flip will draw ruthless mockery from *PRX Quantum* hardware referees.

---

## 4. Point-by-Point Verdict on the Hypothetical *PRX Quantum* / *Quantum* Referee Attack

Evaluating the exact four-part hostile referee critique from the prompt, with brutal honesty:

| Hostile Referee Claim | Truth Verdict | Exact Evidence & What (If Anything) Survives |
| :--- | :---: | :--- |
| **1. *"A 2-line classical mixture or 2-body Ising model ALSO beats PSD-NDPPs (and replicates your Rigetti Job #3 run)!"*** | **100% TRUE (FATAL to any "quantum advantage" or "beats classical" framing)** | Proved above: 3-bit classical 2-body Ising gives $\mathcal{W}_{\text{Hurwitz}} = \frac{1}{9}e^{2J} \to \infty$ and $R_3/R_2 \to \infty$; single-component 7-bit 2-body Ising replicates ideal 7Q `AS-IFPP` to `TVD = 6.15e-16` and actual Rigetti Job #3 post-selected to `TVD = 0.00384`; a 2-component Sym-$k$-DPP mixture replicates ideal 7Q `AS-IFPP` to `1.67e-16`.<br>**What survives:** ONLY a strictly scoped *single-kernel determinantal vs. interacting-fermion physics* statement (analogous to Bell/non-Gaussianity witnesses inside the fermionic family: free fermions / single-kernel PSD-NDPPs obey $\mathcal{W}_{\text{Hurwitz}} \le 1$, whereas interacting fermions break it). |
| **2. *"On real Amazon Baby Registry data, a 0.09 s classical 2-body Ising model beats your quantum circuit on 25/25 splits — and on synthetic Exp 1C, a 3-hidden-unit classical RBM beats it by `100×–1,100×`!"*** | **100% TRUE (FATAL to QML / RecSys utility claims)** | Verified verbatim on `v2_exp1f_amazon_baby.csv` (`25/25` Primary, `10/10` $M=16$, `5/5` `strollers` losses to `ising_2body`) and by our new RBM/Sym-$k$-DPP-mixture attacks on Exp 1C (`KL = 0.000000`, `TVD = 0.000028` at $M=8$ with 31 params; `KL = 0.000000`, `TVD = 0.000098` at $M=12$ with 43 params).<br>**What survives:** Honest negative empirical finding that real e-commerce baskets are 2-body pairwise-dominated (`max R3/R2 = 4.52× < 9×`) and do not require quantum or even 3-body models. |
| **3. *"Your circuit (Givens rotations + Hubbard CZ) is just standard 1D Fermi–Hubbard / doped-matchgate ansatz from Kivlichan (2018) / Jozsa–Miyake (2008) / Hebenstreit (2019), and fermionic generative sampling is already Bakó et al. (2025)."*** | **90% TRUE** | The circuit gates (`Givens + Hubbard CZ/RZZ` on a 1D chain) have **0% novelty**; generative non-Gaussian fermionic sampling is already Bakó et al. (`arXiv:2511.13844`) at 160Q; hardware Q-DPPs/Pfaffian PPs are already Kazdaghli et al. (2024) and Bardenet et al. (2024).<br>**What survives (the ~10%):** Connecting doped matchgate circuits specifically to the **PSD-NDPP impossibility frontier** (and, if validated by `prosecutor-math-ndpp`, the algebraic **Master Lemma SOS / fixed-$k=3$ Hurwitz stability proof** for PSD-NDPPs — which is a *classical matrix-analysis/probability theorem*, not a quantum circuit innovation!). |
| **4. *"2 non-Gaussian CZ gates is trivially simulable in microseconds classically, so there is ZERO quantum computational advantage here!"*** | **100% TRUE — AND WORSE THAN THE REFEREE EVEN REALIZED** | Rigetti Job #3 has `7Q`, `2 CZ`, **fermionic Gaussian rank = 2**, `128` amplitudes (`< 0.1 ms` classically). Even worse, **Exp 1D's own claimed crossover (`M=32, k=6..8, t=58`) is simulated in `0.24–2.8 s` on a single laptop CPU core** via exact $U(1)$ Dicke simulation, and every fixed-$k=3$ experiment is $O(M^3)$ polynomial-time classically simulable forever! There is **ZERO quantum computational advantage anywhere in Track 1**, not even in its extrapolated scaling frontier. |

---

## 5. Calibration Against Real 2024–2026 *PRX Quantum* & *Quantum* Acceptance Bars

Comparing Track 1 directly against papers actually accepted in *PRX Quantum* and *Quantum* in 2025–2026:

1. **What *PRX Quantum* actually accepts on fermionic/matchgate circuits (2025–2026):**
   - *Efficient Learning of Quantum States Prepared With Few Fermionic Non-Gaussian Gates* (Mele & Herasymenko, *PRX Quantum* **6**, 010319, Jan 2025) — deep quantum learning-theory theorem.
   - *Fast Mixing of Weakly Interacting Fermionic Systems at Any Temperature* (Tong & Zhan, *PRX Quantum* **6**, 030301, Jul 2025) — rigorous polynomial-time Gibbs mixing proof.
   - *Fermionic Magic Resources of Quantum Many-Body Systems* (Sierant, Stornati, & Turkeshi, *PRX Quantum* **7**, 010302, Jan 2026) — systematic many-body magic resource theory.
   - *Fermionic non-Gaussianity via Bell Sampling* (Tarabunga, *PRX Quantum* **7**, 033065, 2026) — computable monotones + efficient Bell-sampling verification algorithms.
   - *Unitary Designs from Doped Matchgate Circuits* (*PRX Quantum*, Nov 2026) — rigorous 2-design convergence bounds.
   - **Experimental QPU & generative bar (2025–2026):** 64–153Q IBM Heron IQP Born machines (Recio-Armengol et al. follow-ups), 72Q 2D Fermi–Hubbard simulations (Phasecraft), 160Q classically trained Fermionic Born Machines (Bakó et al. `arXiv:2511.13844`), and stringent QML benchmarking standards (Bowles, Ahmed, & Schuld `arXiv:2403.07059`; Schuld & Killoran *PRX Quantum* 2022; Cerezo et al. *Nat. Comms.* 2024/2025).
2. **Where Track 1 genuinely stands against that bar:**
   - **As a *PRX Quantum* submission:** **Outmatched by a wide margin.** A 7-qubit, 2-CZ, $Z$-basis-only Rigetti run with Gaussian rank 2 (equivalently a 2-component Sym-$k$-DPP mixture or 2-body classical Ising model) + a standard 1D Hubbard circuit + a broken `M=32` classical-hardness calculation + 25/25 losses to classical 2-body Ising on real data + `100×–1,100×` losses to a 3-hidden-unit classical RBM on synthetic data will be **rejected outright at *PRX Quantum***.
   - **Why `verifier-track1-final` got the verdict wrong:** `verifier-track1-final` verified *internal engineering integrity* (zero bugs, zero leaks, exact arithmetic, exact proofs) — which is genuinely high! — and mistook *"we checked off all 4 of our own internal TODOs"* for *"meets the external novelty and significance bar of PRX Quantum / Quantum."* Engineering rigor is necessary, **never sufficient**, for *PRX Quantum*.

---

## 6. Bottom-Line Truth: What Genuinely Survives & What Must Happen Next

If you want 100% honesty about **what is actually worth publishing** in Track 1 vs. what must be cut or rebuilt:

### What Genuinely Survives Hostile Prosecution
1. **The Pure-Math PSD-NDPP Hurwitz Theorem** *(subject to `prosecutor-math-ndpp`'s independent prior-art verdict)*: The Master Lemma SOS proof + fixed-$k=3$ cubic Hurwitz stability $D_1 D_2 \ge D_0 D_3$ + exact $\mathcal{W}_{\text{Hurwitz}} \le 1$ and $R_3/\bar{R}_2 \le 9/(1+8p_{123})$ + sharp $\sup = 9$ construction is mathematically crisp, verified, and genuinely non-trivial — **note, however, that this is a classical matrix-analysis / probability / DPP theorem**, not a quantum-advantage theorem!
2. **A Clean, Honest Physics Characterization Result (NOT Quantum Advantage):** Showing how non-Gaussian interactions push a particle-conserving fermionic circuit past the single-kernel determinantal/PSD-NDPP correlation ceiling ($\mathcal{W}_{\text{Hurwitz}} \le 1$) — alongside the honest negative finding on Amazon Baby Registry that real retail baskets never approach that ceiling and are dominated by convex classical 2-body Ising models.

### Realistic Venue Path (No Delusions)
- **Option A — Split & Publish to the *Right* Venues (Highest Acceptance Odds Today):**
  1. **Math / ML-Theory Paper** (if `prosecutor-math-ndpp` confirms novelty): Submit the PSD-NDPP / PSD-$k$-NDPP Hurwitz stability & triadic lift ceiling theorem (plus the Amazon Baby Registry forensic empirical ceiling analysis) to *Linear Algebra and its Applications (LAA)*, *Electronic Journal of Probability*, *AISTATS*, or *JMLR* — zero quantum baggage!
  2. **Physics / QML Characterization Paper (*PRA* / *QST* / *QMI*, or *Quantum* only after heavy surgery):** Reframe completely around *single-kernel determinantal vs. interacting-fermion point processes*; **delete** all quantum-advantage / `M=32` crossover claims (replace with honest $U(1)$ Dicke + 1D MPS complexity); **delete** the gratuitous hardware 50/50 duplicate coin-flip claim (or evaluate a genuinely non-disjoint SVD near-duplicate active subspace where classical post-processing cannot substitute!); **disclose** the classical 2-body Ising, 2-component Sym-$k$-DPP mixture, and 3-hidden-unit RBM comparisons transparently; and **add** an $X/Y$-basis GHZ coherence witness if running hardware again.
- **Option B — Only Way to Earn a Genuine *PRX Quantum* / *Quantum* Strong Accept:**
  - Abandon `k=3` and abandon toy 7-qubit $Z$-basis GHZ states. Either:
    - Adopt **Bakó et al.'s single-FLO-layer magic-input architecture** (genuinely classically trainable at $M \ge 50\text{--}100, k = \Theta(M)$!) with a **provably non-trivial non-disjoint active subspace**, OR
    - Prove a **genuine distribution-learning / sampling separation against classical 2-body Ising, bounded-width RBMs, AND mixtures of DPPs** (not just single-kernel PSD-NDPPs!), backed by a **non-simulable regime ($M \ge 48, k \ge 12$, 2D topology)** or a **verified quantum coherence + non-Gaussianity Bell-sampling witness** on hardware.
