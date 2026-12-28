# Quantum Computing × Information Retrieval (`Q-BRIDGE` V1 & `AS-IFPP` / `Trop-FSA` V2) — Archived Negative-Result Postmortem

> [!CAUTION]
> **FINAL HONEST POSTMORTEM (ZERO HYPE — SUPERSEDES ALL EARLIER INTERNAL AUDITS):**
> Hostile external-style literature & classical-baseline prosecution ([`docs/prosecution_v2_math_novelty.md`](docs/prosecution_v2_math_novelty.md), [`docs/prosecution_v2_quantum_novelty.md`](docs/prosecution_v2_quantum_novelty.md)) **overturned** the earlier inflated internal audit ([`docs/audit_v2_exp1f_and_theory.md`](docs/audit_v2_exp1f_and_theory.md)). Both quantum tracks fail top-venue peer review on novelty and classical-baseline separation; this repository is archived transparently as an engineering and negative-result record.

### Unfiltered Final Verdict Summary

| Track | Final Status | Math / Circuit Novelty | Classical-Baseline & Empirical Reality | Final Honest Venue Verdicts |
| :--- | :---: | :--- | :--- | :--- |
| **V1: `Q-BRIDGE`** | **Archived (0% Novel / Scooped)** | **0% novel:** All quantum primitives (`PhasedFSimGate`, QAMPA, CCD-QAOA, spanning-tree $W$, 4-CNOT `ZZZ`, Hamming post-selection, HotpotQA QUBO `arXiv:2607.12334`) and IR baselines are prior art ([`docs/prosecution_quantum_novelty.md`](docs/prosecution_quantum_novelty.md), [`docs/prosecution_ir_cpu_novelty.md`](docs/prosecution_ir_cpu_novelty.md)). | Classical `OR-Tools CP-SAT` and `Tabu` solve the same scalar objective in `<10 ms`; V1 IR baselines (`33M bge-small`, regex PPR) trail 2026 SOTA. | **STRONG REJECT / ARCHIVED** |
| **V2 Track 1: `AS-IFPP`** | **Overturned Negative Result** | **Math ~75–80% already known / 3-line corollary:** Both fixed-$k=3$ Theorem 1 AND the "$k \ge 4$ conjecture" follow in **3 lines for ALL $k$** from **Alimohammadi, Anari, Shiragur, & Vuong (*STOC* 2021, `arXiv:2102.02708`, `Corollary cor:p0Constrained`)** + **Poinas (*EJP* 2026, `arXiv:2406.03360`)** + Borcea–Brändén–Liggett (2009) + Routh–Hurwitz (1877/1895). Only **~20–25%** is unprinted (10-line Cauchy–Schwarz `9/(1+8 p_123)` lift corollary + `Master Lemma` $k=3$ SOS trace-ratio inequality).<br>**Circuit ~0% novel:** 1D Givens + Hubbard `CZ` is standard prior art; non-Gaussian fermionic generative sampling was scooped at **160Q** by **Bakó et al. (`arXiv:2511.13844`, Nov 2025)**; terminal duplicate `givens(π/4)` = classical 50/50 coin flip. | • Ideal 7Q `Dual-Rail GHZ` matched to **`TVD = 6.15e-16`** by single-component classical 2-body Ising and **`1.67e-16`** by 2-component Sym-$k$-DPP mixture (**zero $X/Y$-basis entanglement witness** on Rigetti).<br>• Real Rigetti Job #3 matched to **`TVD = 0.00384`** post-selected (`0.0497` raw) by classical 2-body Ising.<br>• Synthetic Exp 1C crushed (`KL = 0.000000`, **`400×–1,100×` better TVD**) by a 3-hidden-unit classical RBM with fewer parameters and by a 4-component Sym-$k$-DPP mixture.<br>• Exp 1D `M=32, k=6..8` "quantum crossover" blunder is classically simulated in **`0.24–2.8 s`** on 1 CPU core in the $U(1)$ Dicke sector.<br>• Real Amazon Baby Registry won **`25/25`** (`M=12`) and **`10/10`** (`M=16`) by convex **`0.09 s`** classical 2-body Ising. | • ***PRX Quantum*:** **STRONG REJECT / DESK REJECT**<br>• ***Quantum*:** **REJECT**<br>• ***Annals of Applied Prob.* / *NeurIPS* / *ICML* / *ACM SIGIR*:** **STRONG REJECT**<br>• *Narrow salvageable pieces only:* pure matrix-analysis note in *LAA* (`Master Lemma` / lift corollary) or honest negative-result characterization archive. |
| **V2 Track 2: `Trop-FSA`** | **100% Classical IR Prototype** | 100% classical algebraic tropical-semiring late interaction (`+2 bits/token` over frozen `GTE-ModernColBERT-v1`; zero quantum claims). | Beats frozen `MaxSim` (`+9.33 pp`, `p=1.19e-14`) & `Signed MaxSim` (`+3.54 pp`, `p=0.00139`) on `NevIR`; non-significant vs `EXCISE` (`p=0.1634`); trails `568M CE` overall (`-6.51 pp`, `p=8.06e-5`); active-voice regex fails `0/4` passive pairs. | • ***SIGIR* Short / *ECIR* / *EMNLP Findings*:** **Borderline / Weak Accept**<br>• **Full *SIGIR* / *ACL* / *EMNLP* / *ICLR*:** **Borderline / Weak Reject** |

---

## V1 Archive: `Q-BRIDGE` (0% Novel / Scooped — Historical Engineering Record)

`Q-BRIDGE` (**Quantum-Enhanced Bridge-Interference & Dicke-Subspace Global Evidence Selection**) was an initial V1 zero-QRAM hybrid quantum-classical IR prototype targeting Stage-3 combinatorial evidence selection (`MHMF-ES`, $M \in [8, 100]$). Independent post-hoc prosecution ([`docs/prosecution_quantum_novelty.md`](docs/prosecution_quantum_novelty.md), [`docs/prosecution_ir_cpu_novelty.md`](docs/prosecution_ir_cpu_novelty.md)) confirmed **0% scientific novelty** (every quantum primitive and IR component was previously published, and classical `<10 ms` solvers dominate the same scalar objective); the engineering record below is preserved strictly as an archive.

---

## Core Architecture & Technical Innovations

```text
Corpus (N = 10^6 - 10^10)
   │
   ▼  Stage 1 [Classical, O(d log N), Zero QRAM]
Hybrid BM25 + Dense Bi-Encoder (BAAI/bge-small-en-v1.5) ──► M candidates (M in [8, 100])
   │
   ▼  Stage 2 [Quantum-Inspired Classical, ~10-100 ms pairwise, Zero QRAM]
Peierls-Flux Chiral CTQW (phi = pi/2) + Complex Density-Matrix Interference
   │  • Breaks time-reversal symmetry to suppress generic hub sedentarity
   │  • Extracts sparse signed couplings J_ij = lambda_syn B_ij - lambda_red R_ij
   │    and 3-hop chain-closure triples T_ijl
   ▼
   H_C = -sum r_i n_i - sum J_ij n_i n_j - sum T_ijl n_i n_j n_l   (s.t. sum x_i = k)
   │
   ▼  Stage 3 [Gate-Model Quantum, M qubits, 0 ancillas, 2D-Grid Co-Designed]
Bridge-Aware Max-k-Cut Stratified Clustered-W Init  (|W>^{tensor k}, M-k 2D FSim gates)
   + Exact Chiral Counterdiabatic fSim Fusion       (XY + Chiral CD + ZZ -> 1 FSim / 3 CZ)
   + Ancilla-Free Exact 3-Hop Algebraic Folding     (1Q/2Q folded free + 4-CNOT ZZZ)
   + Inter-Before-Intra 2D-Grid Nearest-Neighbor Mixer (0 Mixer SWAPs on willow_pink / weber)
   + Free |x| = k Symmetry Post-Selection Error Mitigation (0 extra qubits/gates)
```

### Four Verified Technical Novelties
1. **Stage-2 Peierls-Flux Chiral CTQW (`src/qbridge/chiral_walk.py`):** Query-gradient Peierls magnetic phase ($\varphi = \pi/2$) on the passage–entity bipartite graph breaks time-reversal symmetry, resisting hub back-scattering under synthetic hub injection (`M=12, k=2` +6 hubs: beats HippoRAG-style PPR on SF-EM `53.3% vs 43.9%`, McNemar $p=0.0046$, Hop-2 Recall `58.9% vs 48.9%`, bootstrap $p=0.0006$; beats Undirected CTQW $\varphi=0$ on Hop-2 Recall `58.9% vs 56.1%`, $p=0.0128$).
2. **Bridge-Aware Max-$k$-Cut Stratified Clustered-$W$ + Inter-Before-Intra 2D-Grid Mixer (`src/qbridge/circuits.py`):** Replaces $O(kM)$-gate full Dicke preparation with $M-k$ strictly nearest-neighbor spanning-tree `FSim` gates ($2(M-k)$ `CZ`, **0 SWAPs**) while eliminating same-bucket symmetry obstructions via Max-$k$-Cut bridge partitioning and inter-before-intra edge coloring.
3. **Exact Chiral Counterdiabatic `fSim` Fusion Theorem:** The 1st-order Hamming-weight-conserving counterdiabatic generator $(X_i Y_j - Y_i X_j)$ (dressed with unfolded $(r, J, T)$ mean-field gradients, $4p/5p$ global parameters) fuses exactly (`max err = 1.15e-15`) with $(X_i X_j + Y_i Y_j)$ and $J_{ij}^{\text{eff}}\hat{n}_i\hat{n}_j$ into **a single `FSimGate`** flanked by zero-error virtual $R_z$ rotations — compiling to `3 CZ` on `willow_pink` (`GoogleCZTargetGateset`) vs `6 CZ` unfused, and `3 ISWAP**0.5` on `weber` (`SqrtIswapTargetGateset`).
4. **Ancilla-Free Exact 3-Hop Algebraic Folding:** Folds 1-body and 2-body components of $-\tilde{T}_{ij\ell}\hat{n}_i\hat{n}_j\hat{n}_\ell$ directly into virtual $R_z$ and native `FSimGate` phases at zero extra gate cost, emitting only a 4-CNOT `ZZZ` phase ladder (`max err = 1.22e-15`, **0 ancilla qubits**).

---

## Verified Experimental Highlights (Zero Classical Post-Polishing)

All experiments enforce strict **zero classical post-polishing** on quantum shots, **zero data leakage** on real IR datasets, **zero code comments/docstrings** verified via `tokenize` + `ast`, and independent Phase-1/2/3/5/6 verification audits (`docs/audit_phase1.md`, `docs/audit_phase2_code.md`, `docs/audit_phase3_experiments.md`, `docs/audit_phase5_gcp.md`, `docs/audit_phase6_beir.md`).

### 1. Exact Mathematical Identities & Pytest Suite
- `43 / 43` core & quantum unit tests pass (`tests/test_core.py`, `tests/test_quantum.py`), plus `9 / 9` Phase-5 `cuQuantum` dry-run tests (`tests/test_exp5_dryrun.py`; `52` tests total).
- All 7 core unitary/algebraic identities verified in `results/exp1_traps.json` to machine precision:
  - `Rz(+gamma * r)` positive sign: `3.22e-16`
  - Chiral CD `fSim` fusion (50 random trials): `1.15e-15`
  - Ancilla-free 3-hop folding + 4-CNOT `ZZZ` ladder: `1.22e-15`
  - Freedman–Drineas attractive cubic quadratization: `6.66e-15`
  - Spanning-tree $W_m$ preparation ($m \in \{2..6\}$): `2.22e-16`
  - Full Bärtschi–Eidenbenz Dicke state prep: `8.88e-16`
  - `DickeSubspaceSimulator` vs `cirq.Simulator(complex128)` (`M=8, 12, 16`): `8.88e-16`

### 2. Experiment 1: Synthetic Multi-Hop Traps & Ablations (`results/exp1_traps.json`, 10 Seeds)
- **Trap 1 (2-Hop Bridge-Synergy) & Trap 2 (3-Hop Synergy-Cliff):** `Top-k`, `Greedy MMR`, and `1-Swap (Top-k)` collapse to **`0%` optimal-set hit rate** across `M=8, 12, 16`; even 10x-random-restart `1-Swap` falls to `50%` (Trap 2 `M=12`) and `80%` (Trap 2 `M=16`).
- **`Q-BRIDGE (p=2, CVaR_0.20, 1024 raw shots)`** achieves **`100%` best-of-1024 optimal recovery** across ALL Trap 1 and Trap 2 scales (`M=8, 12, 16`), with zero adversarial same-bucket obstruction (`P_raw(x*) = 0.029–0.047` at `M=12, p=2`; `0.061–0.072` at `p=3`).
- **Dressed-CD & Subspace Advantage:** On `M=12`, `Q-BRIDGE p=2` delivers **`31×–47×` higher $P_{\text{raw}}(x^*)$** than Penalty-QUBO X-QAOA (`0.1289 vs 0.0042` Trap 1; `0.1373 vs 0.0029` Trap 2). On `M=16`, dressed `4p/5p` CD delivers **`39.4×` (Trap 1)** and **`26.1×` (Trap 2)** higher $P_{\text{raw}}(x^*)$ than `Stratified-W No-CD`.
- **Honest Raw-Mean vs Tail Reporting:** Because CVaR$_{0.20}$ concentrates probability mass in the upper 20% energy tail rather than maximizing full-distribution expectation, `Q-BRIDGE p=2` full-distribution `rho_raw` is `0.6325` (`CVaR_0.20 = 0.9285`, `best = 1.000`) on Trap 1 `M=12` and `0.5693` (`CVaR_0.20 = 0.8965`, `best = 1.000`) on Trap 2 `M=12` (still far above Penalty-QUBO `rho_raw = 0.2891 / 0.3710`).

![Experiment 1 Results](results/figures/fig1_exp1_traps_ablation.png)

### 3. Experiment 2: Live Google Quantum AI `willow_pink` & `weber` Noisy QVM + 105Q Scaling (`results/exp2_google_qvm.json`)
- **Live Noisy QVM Sweeps (`1,024` raw shots, `validate_circuit` PASS, `willow_pink` `GoogleCZTargetGateset` & `weber` `SqrtIswapTargetGateset` — zero `CZ` on `weber`):**
  - **`Q-BRIDGE (p=2)` achieves `100%` best-of-1024 optimal recovery across ALL 5 benchmarks on BOTH `willow_pink` and `weber`** — including `Trap 1 (M=16, k=4)` where `Q-BRIDGE` hits **`3/3 (100%)`** on `willow_pink` (`150.7 CZ`, `0` SWAPs, `44.9%` survival, `rho_raw=0.253 -> rho_post=0.565`, `P_raw=0.01465`, `TTS_99=361`) and **`3/3 (100%)`** on `weber` (`141.0 ISWAP**0.5`, `0` SWAPs, `25.4%` survival, `P_raw=0.00195`), while `Penalty-QUBO` collapses to **`0/3 (0%, P_raw=0.0000)`** on BOTH processors (`895.3` 2Q gates, `180.7` SWAPs, `9.1%` survival on Willow) and `Full-Dicke` collapses to `33%` on Willow and `0%` on Weber (`1,326–1,402` 2Q gates).
  - At `M=12, k=3` on `willow_pink`, `Q-BRIDGE` yields **`37.7×` higher `P_raw(x*)` than Penalty-QUBO** (`52.8×` vs Full-Dicke) on Trap 1 (`110.8 CZ`, `0` SWAPs, `58.5%` survival), **`27.6×`** on Trap 2 with live ancilla-free `ZZZ` (`116.0 CZ`, `1.6` SWAPs, `52.8%` survival), and **`39.0×`** on Frustrated with 3 live `ZZZ` triples (`188.0 CZ`, `42.4%` survival).
  - **Honest `rho_raw` vs `rho_post` Nuance:** On synthetic Exp 2 traps where random feasible $|x|=k$ subsets already average `~0.52–0.64`, Willow hardware gains concentrate in `rho_raw` (`+13.4` to `+21.2 pts` over Penalty-QUBO), `P_raw(x*)` (`27.6×–39.0×` at `M=12`), and `M=16` optimal recovery (`100% vs 0%`), while the synthetic `rho_post` margin is `+0.2` to `+8.4 pts` — contrasting sharply with real-Wikipedia Exp 3C where `Q-BRIDGE` achieves a **`+23.5 pts` `rho_post` gain** (`0.454 vs 0.219`, `bs p<1e-4`).
  - **Cross-Generation Hardware Lift:** `willow_pink` delivers **`3.5×–13.1×` higher `P_raw(x*)`** than Sycamore `weber` across all 5 benchmarks.
- **105-Qubit `willow_pink` Live Hardware Compilation Scaling (`estimated_2q_fidelity` paired strictly with 2Q-only `projected_fsim_2q_fidelity`):**
  - `(20, 4, p=2)`: `Q-BRIDGE 2D (0 SWAPs)` = **`174 CZ`** (`2Q fid 54.9% | proj fSim 78 gates / 89.6%`) vs `Full-Dicke` `1,671 CZ (0.31%)` vs `Harrigan Penalty-QUBO` `1,140 CZ (1.96%)`.
  - `(50, 8, p=3)`: `Q-BRIDGE 2D (0 SWAPs)` = **`660 CZ`** (`2Q fid 10.3% | proj fSim 297 gates / 66.0%`) vs `Full-Dicke` `9,365 CZ (~0%)` vs `Harrigan Penalty-QUBO` `11,025 CZ (~0%)`.
  - `(100, 10, p=3)`: `Q-BRIDGE 2D (0 SWAPs)` = **`1,323 CZ`** (`depth 362`, `2Q fid 1.04% | proj fSim 615 gates / 42.2%`) vs `Full-Dicke` `27,357 CZ` (`20.7×` cut) vs `Harrigan Penalty-QUBO` `44,550 CZ` (**`33.7×` `CZ` cut!**).

![Experiment 2 Results](results/figures/fig2_exp2_google_qvm_willow_weber.png)

### 4. Experiment 3: Real Multi-Hop IR (`HotpotQA n=180`, `MuSiQue n=150`) & Live Google Willow QVM (`results/exp3_real_ir.json`)
- **Exp 3A Stage-2 (HotpotQA Held-Out `n=180`, Zero Leakage):** Under `+6` synthetic hubs at `M=12, k=2`, **Peierls Chiral CTQW ($\varphi=\pi/2$)** achieves **`53.3%` SF-EM / `58.9%` Hop-2 Recall**, significantly outperforming HippoRAG-style PPR (`43.9%` / `48.9%`, McNemar $p=0.0046$, Hop-2 $p=0.0006$), Hybrid (`45.6%`, $p=0.0436$), and Undirected CTQW ($\varphi=0$, Hop-2 `56.1%`, $p=0.0128$). Clean `M=12, k=3` Chiral CTQW hits **`72.2%` SF-EM / `76.1%` Hop-2 Recall** (beating Dense `62.2%`, $p=0.0079$).
- **Exp 3A Stage-3 & Honest Misspecification Note:** `Q-BRIDGE p=2` matches Exact CP-SAT on the text-derived MHMF objective (`rho = 0.9865–1.0000`, McNemar $p=1.0$), beating `Tabu` at `M=20, k=3` (`55.6% vs 50.0%`, $p=0.0309$). On distractor-heavy `M=20` pools, `Greedy-MHMF` outperforms *both* `Q-BRIDGE` and Exact CP-SAT (`69.4% vs 55.0%`) due to Hamiltonian misspecification on high-synergy distractor pairs — an objective modeling frontier rather than a quantum solver gap.
- **Exp 3B Zero-Shot MuSiQue (`n=150`, `M=20`):** `Q-BRIDGE` improves over BM25 (`p=0.0044` 2-hop `k=2`; `p=0.0009` 2-hop `k=3`; `p=0.0034` 3-hop) and Dense (`+12 pts` at `k=2`, `+18 pts` at `k=3`), matching CP-SAT (`rho = 0.986–1.000`). On 4-hop `k=3`, `T_ijl` lifts Gold Recall **`+9.0 pts`** (`25.0% -> 34.0%`, $p=0.0186$). On 3-hop (`n=75`), heuristic regex extraction recovered the gold triple in only `15/75 (20%)` of questions, explaining why noisy regex `T_ijl` helped All-Bridge Recall (`+3.3 pts`) while trimming SF-EM (`-4.0 pts` Q-BRIDGE, `-5.3 pts` CP-SAT).
- **Exp 3C Unbiased Head-to-Head on Live Google Willow (`willow_pink`, 1024 Noisy Shots, `n=20` Real Hard-Bridge Questions):** Across 20 real held-out Wikipedia questions (pre-filtered where Dense/MMR failed at `0/20` SF-EM; 12 HotpotQA `k=2` + 8 MuSiQue 3-hop `k=3` with live ancilla-free `ZZZ` triples):
  - **`Q-BRIDGE (p=2)`:** **`140.5 CZ`** (`8.8` SWAPs; `0.0` SWAPs on all 12 HotpotQA 2-hop!), **`52.0%` $|x|=k$ survival**, `rho_post = 0.454` (`rho_raw = 0.243`), **`60.0%` (12/20) raw/valid Mode SF-EM**, **`100.0%` (20/20) Best-of-1024 SF-EM** (`estimated_2q_fidelity = 62.2%`, `projected_fsim_fidelity = 92.0%`).
  - **`Penalty-QUBO X-QAOA (p=2, 2-local M=12 no ancillas)`:** `467.4 CZ` (`92.8` SWAPs), `9.1%` survival, `rho_post = 0.219` (`rho_raw = 0.018`), **`0.0%` (0/20) Mode SF-EM**, `40.0%` (8/20) Best-of-1024 SF-EM (`estimated_2q_fidelity = 20.1%`, `projected_fsim_fidelity = 73.0%`).
  - **Head-to-Head Separation:** **`3.33×` fewer `CZ` gates** (`4.05×` on HotpotQA 2-hop), **`5.69×` higher $|x|=k$ survival** (`8.21×` on HotpotQA 2-hop), and statistically significant wins on **both** Mode SF-EM (`60% vs 0%`, McNemar $p=0.00049$) and Best-of-1024 SF-EM (`100% vs 40%`, McNemar $p=0.00049$).

![Experiment 3 Results](results/figures/fig3_exp3_real_ir_hotpot_musique_willow.png)

### 5. Experiment 4: Exact Dicke Scaling (`M=12→28`) & Classical Exact-Solver Timeout Wall (`M=40→100`) (`results/exp4_scaling.json`)
- **Subspace Scaling (`M=12→28`):** `Q-BRIDGE (p=2)` maintains **`100%` Trap-1 optimal recovery** through `M=24, k=4` ($\binom{24}{4} = 10{,}626$, `TTS_99 = 293`). Honestly, at `M=28, k=5` ($\binom{28}{5} = 98{,}280$), fixed shallow depth `p=2,3` degrades (`p=2` `0%` / `p=3` `33%` Trap-1 optimal within 1,024 shots), confirming circuit depth must grow gradually with $\log\binom{M}{k}$.
- **Classical Exact-Solver Timeout Wall (`M >= 60`):** On sparse frustrated 3-body instances, OR-Tools `CP-SAT` solves `M=40, k=6` in `2.92s` (`336k` branches) but hits its **15-second hard timeout with `0/3` proven optimal** across **`M=60, 80, 100`** ($\binom{100}{10} = 1.73 \times 10^{13}$), where `Swap-SA` surpasses CP-SAT's timed-out incumbent (`1.046× / 1.043× / 1.253×`). Meanwhile, 2D co-designed `Q-BRIDGE (p=2)` compiles linearly in $O(M)$ with **0 SWAPs** (`369 / 564 / 762 / 944 CZ` at `M=40 / 60 / 80 / 100`).

![Experiment 4 Results](results/figures/fig4_exp4_scaling_crossover.png)

### 6. Experiment 5: Live GCP NVIDIA L4 `cuQuantum` (20–31Q) + 32Q AVX-512 & 20–24Q Willow GPU QVM (`results/exp5_gcp_cuquantum.json`, `results/exp5_cpu32q.json`)
- **Exp 5A (`cuStateVec` Full-$2^M$, `M=20..31` on NVIDIA L4 22 GiB, single-seed `seed=0`) + 32Q AVX-512 (`c3-highmem-22`, 22 threads):**
  - Reached **$2^{31} = 2.15\text{B}$ complex64 amplitudes (`16.00 GiB` VRAM) at `234.4–238.7 GB/s` sustained DRAM bandwidth** (`79.4%–79.6%` of L4 peak; L2-cache-resident `329.2 GB/s` at `M=20, p=3` where the `8 MiB` SV fits inside L4's `48 MiB` L2; `custatevec_bindings` on `cuquantum-python-cu12==26.12.0` / `custatevec-cu12==1.16.0`).
  - `Q-BRIDGE (p=2, 3)` preserves **`100.0%` exact $|x|=k$ feasibility (`conservation_leak <= 4.44e-16`, exact full-amplitude `subspace_overlap >= 0.99999999994`)** across `M=20..31` (`M=30, k=5`: `TTS_99 = 492 / 365`, `best = 1.000`; `M=31, k=5`: `p=3` jumps `5,800×` over `p=2`'s local minimum, `P_opt = 5.63e-4`, `TTS_99 = 8,172`) AND **`100.0%` shot feasibility** over 1,024 shots on **32Q AVX-512** ($2^{32} = 4.29\text{B}$ amps, `D = 201,376`): `qbridge_p2` `230.2s` (`rho_raw = 0.5053`, `best = 0.7822`), `qbridge_p3` `321.6s` (`rho_raw = 0.5076`, `best = 0.8851`, `p_opt = 0.0` at shallow `p=2,3`).
  - Meanwhile `Penalty-QUBO X-QAOA (p=2)` (GPU-COBYLA at `M=20`, closed-form linear-ramp `analytic_penalty_qubo_params` at `M >= 24` due to exponential intractability of full-$2^M$ variational tuning) suffers an **`842×` drop (`M=20 → 31`)** and **`24,014×` Q-BRIDGE/PenQUBO feasibility gap at `M=31`**: **`3.51%` (`M=20`) → `0.036%` (`M=24`) → `0.020%` (`M=28`) → `0.007%` (`M=30`) → `0.004%` (`M=31`, `rho_raw = 0.000021`, `best = 0.0000`, `TTS_99 = 1.89e10`)**.
- **Exp 5B (Breaking Exp 4's Fixed-Depth Ceiling at `M=28, k=5`, `D=98,280`, 3 Seeds, `p=2..6`):**
  - `trap1_2hop` (`4p` CD): median `TTS_99` collapses **`47.36×`** (`43,426` at `p=2` → **`917`** at `p=6`; mean `P_opt` rises `36.02×` `0.000121 → 0.004348`; `CVaR_0.20` `0.661 → 0.721`; `best_opt_rate` `33.3% → 66.7%`).
  - `trap2_3hop` (3 live `ZZZ` triples, `5p` CD): median `TTS_99` collapses **`6.49×`** (`5,956` at `p=2` → **`918`** at `p=6`; mean `P_opt` `0.000638 → 0.004179`; **`best_opt_rate = 100.0%` (`3/3`) at `p=4` and `p=6`**).
  - All `6/6` deepest states verified in full-$2^{28}$ GPU `cuStateVec` (`overlap >= 0.999999999924`, `leak <= 4.44e-16`). *Honest scope note:* execution `cvtqm` hit the 60-minute Cloud Run cap after completing all 3 seeds × `p=2..6` for `M=28 trap1_2hop` and `M=28 trap2_3hop`, leaving `M=28 frustrated` and `M=30` outside the 60m window.
- **Exp 5C (Live `willow_pink` GPU Noisy Trajectories at `M=12, 20, 24`, `GoogleCZTargetGateset`, `validate_circuit` PASS):**
  - `M=12` Cross-Val (`512` shots): Cirq QVM vs GPU trajectory engine PASS (`Q-BRIDGE` `54.9% vs 57.6%`, $z=0.88$; `Penalty-QUBO` `10.2% vs 8.4%`, $z=0.93$).
  - `M=20` (`24` shots × 2 seeds = `48` traj/condition; `p_raw_opt = 0` at 24 shots): `trap1_2hop` `Q-BRIDGE` (`190.0 CZ, 0.0 SWAP`) **`37.5% ± 7.0%` (`18/48`, Wilson 95% CI `[25.2%, 51.6%]`)** vs `Penalty-QUBO` (`1,510.0 CZ, 312.0 SWAP`) **`6.25% ± 3.5%` (`3/48`, CI `[2.1%, 16.8%]`, Fisher $p=3.59\times10^{-4}$)**; `frustrated` `Q-BRIDGE` (`276.0 CZ, 30.5 SWAP`) **`37.5% ± 7.0%` (`18/48`)** vs `Penalty-QUBO` (`1,421.5 CZ, 280.5 SWAP`) **`10.4% ± 4.4%` (`5/48`, CI `[4.5%, 22.2%]`, Fisher $p=0.00351$)**. In a logged `512`-shot `M=20 trap1` probe (`n5gxc`), `Q-BRIDGE` hit **`40.0%` survival & `best = 1.000`** (`0.82 s/shot`), whereas `Penalty-QUBO` suffered an **`8.1×` trajectory slowdown** (`6.65 s/shot`).
  - **`M=24 trap1_2hop` (`16` shots, 1 seed — ONLY paired `M=24` case):** `Q-BRIDGE` (`232 CZ, 0 SWAP`, `97.6s`) achieves **`50.0% ± 12.5%` (`8/16`, CI `[28.0%, 72.0%]`) survival**, `rho_raw = 0.260 → rho_post = 0.519`, `best = 0.604`, while `Penalty-QUBO` (`2,269 CZ [9.78×], 461 SWAP`, `1,240.2s` [`12.7×` slower]) suffers **complete collapse: `0.0%` (`0/16`, CI `[0.0%, 19.4%]`) survival** (`rho = 0.000, best = 0.000`, Fisher $p=0.00245$). *Honest scope note:* execution `shwzf` reached its 60-minute cap after paired `M=24 trap1` plus an **unpaired Cloud Logging observation** for `M=24 frustrated Q-BRIDGE` (`373 CZ, 49 SWAP`, `12.5% ± 8.3%` [`2/16`, CI `[3.5%, 36.0%]`], `rho_post = 0.549`, `best = 0.710`), leaving `M=24 frustrated Penalty-QUBO` as `N/A — 60m timeout`.
- **Exp 5D (10 Real Native `M=20` HotpotQA + MuSiQue Questions Live on Willow GPU QVM, `20` shots/question = `200` traj/method, zero leakage/polishing):**
  - Pre-filtered hard-bridge selection (`9/10` same QIDs as Exp 3C, now at native full `M=20`; `Dense / MMR / Hybrid` all `0.0%` SF-EM by selection, `53.3%` Recall@k; population IR significance remains grounded in unconditioned Exp 3A/3B; `Q-BRIDGE vs Penalty-QUBO` is 100% unbiased).
  - **`Q-BRIDGE (p=2)`** (`261.1 CZ, 21.1 SWAP`; `0.0 SWAP` on all 6 HotpotQA): **`42.0% ± 3.5%` (`84/200`, CI `[35.4%, 48.9%]`) survival (`21.0×` vs Penalty-QUBO, Fisher $p = 5.68 \times 10^{-25}$)**, `rho_raw = 0.169 → rho_post = 0.426`, `rho_best = 0.852`, **`40.0%` (`4/10`, CI `[16.8%, 68.7%]`) Best-of-20 SF-EM** (`50.0%` HotpotQA, `25.0%` MuSiQue), **`10.0%` (`1/10`) Mode-Valid SF-EM**, `3.5%` expected raw-shot / `10.2%` expected postselected-shot SF-EM, **`71.7%` Recall@k**, `70.0%` Hop-2 Recall.
  - **`Penalty-QUBO (p=2)`** (`1,402.9 CZ [5.37×], 281.3 SWAP [13.3×]`): **`2.0% ± 1.0%` (`4/200`, CI `[0.8%, 5.0%]`) survival**, `rho_raw = 0.005 → rho_post = 0.097`, `rho_best = 0.097`, **`0.0%` (`0/10`, CI `[0.0%, 27.8%]`) Best-of-20 SF-EM**, `3.3%` Recall@k, `0.0%` Hop-2 Recall, `0.0%` Mode SF-EM.
  - *Exact Statistical Honesty:* On binary Best-of-20 SF-EM (`4/10 vs 0/10`), exact two-sided McNemar is **`p = 0.1250`** (NOT `< 0.05` at `n=10`, one-sided `p = 0.0625`, complementing Exp 3C's 1,024-shot `p = 0.00049`). Statistical significance at `M=20` is grounded in cluster-safe question-level paired tests (**`10/10` wins** on survival, `Recall@k`, `rho_best`, and `rho_raw` — exact Wilcoxon/sign **`p = 0.00195`** on all four) and pooled 200-shot Fisher survival (**`p = 5.68e-25`**).

![Experiment 5 Results](results/figures/fig5_exp5_gcp_cuquantum.png)

### 7. Experiment 6: Real Standard BEIR `TREC-COVID` Benchmark (50 Biomedical Queries, 171K CORD-19 Docs, Live Willow QVM) (`results/exp6_beir_treccovid.json`)
- **Corpus & Zero-Leakage Protocol:** Official ungated BEIR `trec-covid` (`50` queries, `171,332` CORD-19 biomedical papers, `66,336` graded qrels `{−1: 2, 0: 41,661, 1: 10,456, 2: 14,217}`, full-corpus gold `rel>=1` mean `493.5` / median `478.0` / max `1,266` per query; `rel==2` mean `284.3`). Stage-1 BM25 top-200 (`7.9s`, `9,023` unique docs embedded via local CPU `BAAI/bge-small-en-v1.5` in `202.8s`) yields mean `56.9` (`rel=2`: `41.9`) gold docs in saved top-100 hybrid pools and `14.0` (`10.9`) in top-20 hybrid pools. MHMF weights (`w_dense=0.9, alpha_syn=0.5, alpha_red=0.8, alpha_int=0.15, alpha_3=0.4, kappa=0.35`) and `CosMMR(0.40)` were calibrated strictly on `queries[:10]` (`0.5·nDCG + 0.5·Dedup-nDCG`) and evaluated strictly held-out on `queries[10:]` (`held_out_40`) plus full-benchmark `all_50`, using official BEIR/`trec_eval` linear-gain `nDCG@k` normalized by full-corpus qrels `IDCG@k`.
- **Exp 6A — Honest Single-Hop Pointwise vs Multi-Doc Non-Redundant Split (`M=20, k=5`, $\binom{20}{5}=15{,}504$, `held_out_40` | `all_50`):**
  - *Honest Single-Hop Nuance:* Because `TREC-COVID` is single-hop dense-dominated, `Dense Top-5` (`0.8055 | 0.7798`) and `Hybrid` (`0.8064 | 0.7763`) lead pointwise `nDCG@5` (vs `Q-BRIDGE best1024` `0.7798 | 0.7591`, n.s. Wilcoxon `p=0.093 | 0.137`; `Q-BRIDGE mode` `0.7937 | 0.7654`), Stage-2 walks alone trail Dense/Hybrid, and aggressively retuned **`CosMMR(0.40)`** (`nDCG@5 = 0.8045`, `Dedup-nDCG@5 = 0.4668`, `nrRel@5 = 0.410`, `ILD = 0.1544`, `Cov = 0.778`) is competitive on single-hop diversity.
  - *Verified Multi-Doc Non-Redundant Yield:* On `held_out_40` (`M=20, k=5`), **`Q-BRIDGE p=2 (best1024, rho=0.9761)`** significantly beats **`Dense Top-5`** on **`Dedup-nDCG@5` (`0.4505 vs 0.3968`, `+13.6%`, Wilcoxon `p=0.0014`, boot `p=0.0004`)**, **`nrRel@5` (`0.410 vs 0.320`, `+28.1%`, Wilcoxon `p=0.00065`)**, and **`ILD` (`0.1573 vs 0.1322`, Wilcoxon `p=2.07e-8`)**, AND beats standard **`CosMMR(0.70)`** (`Dedup 0.4170`, `+8.0%` boot `p=0.0364` / Wilcoxon `p=0.0929` n.s.; **`nrRel 0.340`, Wilcoxon `p=0.0027`**; **`ILD 0.1385`, `p=2.64e-5`**). `Q-BRIDGE p=2 (mode, rho=0.8541)` reaches `nDCG=0.7937`, `Dedup=0.4762`, `nrRel=0.430`, `ILD=0.1598`, `Cov=0.772` *(honestly noting that `Q-BRIDGE` outscoring `Exact CP-SAT` [`rho=1.000`] on `ILD` [`W_p=0.0121`]/`Dedup` reflects the `Stratified-W` bucket prior on near-optimal states rather than beating CP-SAT on MHMF energy)*. All lifts hold on `all_50` (`Dedup 0.4372 vs 0.3973`, `p=0.0048`; `nrRel 0.392 vs 0.328`, `p=0.0061`; `ILD 0.1577 vs 0.1371`, `p=2.47e-7`). At smaller `M=16, k=4`, `Q-BRIDGE` (`rho=0.9963 | 0.9945`, `all_50` `nDCG@4=0.7563`, `Dedup=0.4429`) lifts `ILD` (`p=0.0013 | 0.0071`) while `Dedup` is n.s. and `all_50` pointwise `nDCG@4` drops significantly (`-0.0359`, `W_p=0.0388`, `B_p=0.0164`); at `M=20, k=10`, `Exact CP-SAT` (`=Swap-SA=Tabu`) lifts `Dedup` (boot `p=0.019 | 0.032`, Wilcoxon `p=0.0524 | 0.0714` n.s.), `nrRel` (`W_p=0.0195 | 0.0135`), and `ILD` (`W_p=2.04e-10 | 1.08e-12`) over Dense.
- **Exp 6B — Real-Corpus Large-$M$ CP-SAT Timeout Wall & Live 105Q `willow_pink` Compilation (`q=11..20`, `M=20..100`):**
  - Real `TREC-COVID` Hamiltonians (`13.4 → 50.5` real gold docs in pool; `9.1 → 32.5` `rel=2`) trigger **100% OR-Tools CP-SAT 15-second timeouts across `M=60, 80, 100`** (`32.5ms` at `M=20` → `462.4ms` at `M=40` → **`15,083 / 15,038 / 15,061 ms`**, `0/10` proven optimal), where `Swap-SA` (`94–110ms`) surpasses CP-SAT's timed-out incumbent on **`10% → 60% → 90%`** of real queries (`1.0007× → 1.0033× → 1.0179×`; `greedy_marginal_mhmf` [`9.4ms`] also beats timed-out CP-SAT `9/10` at `M=100`). *(Framed strictly as an optimization & compilation scaling proof: unretuned `M=20`-calibrated MHMF weights over-diversify at `M=60..100`, giving `nDCG 0.653–0.697` vs Dense `0.729–0.741`.)*
  - All **`150 / 150`** live circuits for `Q-BRIDGE p=2/3` and `Full-Dicke p=2` (`50` real Hamiltonians × `3`) plus `20/20` Harrigan at `M=20` pass live `willow_pink` `validate_circuit` (`GoogleCZTargetGateset`), while `Harrigan M>=40` reports the conservative exact 3-CZ/pair analytical lower bound: at `M=100, k=10`, **`Q-BRIDGE 2D`** compiles to **`940.4 CZ` (`p=2`, `0` SWAPs, `2Q fid 3.91% | proj fSim 54.0%`)** and **`1,321.5 CZ` (`p=3`, `0` SWAPs, `2Q fid 1.05% | proj fSim 42.3%`)** vs `Full-Dicke p=2` **`23,504 CZ` (`25.0×`)** and `Harrigan Penalty-QUBO` **`29,700 CZ` (`31.6×` at `p=2`) / `44,550 CZ` (`33.7×` at `p=3`)** (paired strictly 2Q-only `estimated_2q_fidelity` vs `projected_fsim_2q_fidelity`).
- **Exp 6C — Live Google Willow (`willow_pink`) Noisy QVM on Real BEIR `TREC-COVID` (`q=11..20`, `1,024` Raw Un-Polished Shots):**
  - **`M=12, k=3`:** `Q-BRIDGE p=2` (`212.1 CZ`, `31.2` SWAPs from live `ZZZ` triples) achieves **`40.3%` survival**, **`rho_raw = 0.2333`**, **`rho_post = 0.5789`**, `best_r = 0.9980` (`mode_ir nDCG@3 = 0.8179`, `best_ir nDCG@3 = 0.7969`, `Dedup = 0.5377`, `Cov = 0.664` vs Dense `0.576`) vs `Penalty-QUBO p=2` (`473.0 CZ` [`2.23×`], `93.2` SWAPs, `18.0%` survival [`2.24×` lower], `rho_raw = 0.0704` [`3.31×` lower], `rho_post = 0.3861`, `best_r = 0.9761` [`W_p = 0.156` n.s.]) — **`10/10` paired wins (`Wilcoxon p = 0.00195`)** on survival, `rho_raw`, and `rho_post`.
  - **`M=16, k=4`:** `Q-BRIDGE p=2` (`279.6 CZ`, `41.7` SWAPs, `2Q fid 38.4% | proj fSim 83.9%`) achieves **`32.6%` survival (`3.96×`)**, **`rho_raw = 0.1859` (`5.32×`)**, **`rho_post = 0.5730`**, **`best_r = 0.9784`** (`mode_ir nDCG@4 = 0.7812 vs 0.7185 PenQUBO`, `expected_post P@4 = 0.719 vs 0.676`, `best_ir nrRel = 0.450 vs 0.400`, `Cov = 0.736 vs 0.632 Dense / 0.640 PenQUBO`) vs `Penalty-QUBO p=2` (`876.4 CZ` [`3.13×`], `174.8` SWAPs, `8.2%` survival, `rho_raw = 0.0349`, `rho_post = 0.4269`, `best_r = 0.9151`) — **`10/10` paired wins (`Wilcoxon p = 0.00195`)** on all four quantum hardware metrics *(honestly noting `n=10` IR diffs vs Dense are n.s. [`Dedup W_p=0.656, Cov W_p=0.469`; cite Exp 6A `n=40` for IR significance], and `PenQUBO`'s noise-randomized `best_ir Dedup=0.474` slightly edges `Q-BRIDGE 0.467` despite `0/10,240` exact optimal hits)*.
  - **Live Willow Walkthroughs (`M=16, k=4`):** On **Q15** (*"how long can the coronavirus live outside the body"*), `Q-BRIDGE` (`216 CZ`, `37.0%` surv) drops **one** of Dense's two duplicate `outside-Wuhan` `rel=0` decoys (`idx=9`, keeping `idx=4`) to retrieve `rel=2` *"Shell disorder analysis predicts greater resilience of the SARS-CoV-2 (COVID-19) outside the body and in body fluids"* (`nDCG@4 0.390 → 0.559`, `nrRel 0.25 → 0.50`, pool-local 25-concept `Cov 0.04 → 1.00`, while `Penalty-QUBO` stalls at `0.390`). On **Q18** (*"what are the best masks for preventing infection by Covid-19?"*), `Q-BRIDGE` (`285 CZ`, `32.5%` surv) preserves `nDCG@4 = 0.805` while replacing a near-duplicate mask review with `rel=2` *"COVID-19: emerging protective measures"* (`Dedup-nDCG@4 0.441 → 0.610`, `nrRel 0.50 → 0.75`, `ILD 0.147 → 0.174`, while `Penalty-QUBO` drops to `nDCG = 0.707`, `5.0%` surv).

![Experiment 6 Results](results/figures/fig6_exp6_beir_treccovid.png)

---

## V2 Post-Prosecution Tracks (`AS-IFPP` [Negative Result / Overturned] & `Trop-FSA` [100% Classical IR])

Following the V1 prosecution (`docs/prosecution_quantum_novelty.md`, `docs/prosecution_ir_cpu_novelty.md`) and pre-build audit (`docs/v2_prebuild_prosecution.md`), V2 split into a quantum generative point-process track (`AS-IFPP`) and a 100% classical algebraic IR track (`Trop-FSA`). **Crucially, final hostile external-style prosecutions ([`docs/prosecution_v2_math_novelty.md`](docs/prosecution_v2_math_novelty.md), [`docs/prosecution_v2_quantum_novelty.md`](docs/prosecution_v2_quantum_novelty.md)) subsequently overturned the inflated internal Track 1 audit (`docs/audit_v2_exp1f_and_theory.md`), establishing that Track 1 is ~75–80% prior art / 3-line corollary mathematically and collapsed by trivial classical baselines on every synthetic, real-data, and QPU benchmark.**

- **Pytest & Zero-Comment Audit:** Track 1 `tests/test_v2_ifpp.py` + `tests/test_v2_ifpp_theory.py` = **`18/18 PASS`** (`25.51s`), Track 2 `tests/test_v2_tropfsa.py` = **`9/9 PASS`** (`6.19s`); `0` comments, `0` docstrings (`tokenize` + `ast` verified across all `33` repository `.py` files).
- **Mandatory macOS CI Guardrail (`libomp.dylib`):** Never run Track 1 (`tests/test_v2_ifpp.py`, `tests/test_v2_ifpp_theory.py` via `qsimcirq`) and Track 2 (`tests/test_v2_tropfsa.py` via `torch`) in the same macOS arm64 Python process — importing both loads two conflicting `libomp.dylib` runtimes and aborts with `exit 134` (`OMP: Error #15`). Always invoke Track 1 and Track 2 test suites in **separate processes**.

### Track 1: `AS-IFPP` — Active-Subspace Interacting-Fermion Point Process (`src/qbridge_v2/ifpp.py`, `src/qbridge_v2/ifpp_marginal_trainer.py`) — **OVERTURNED NEGATIVE RESULT**

While engineering correctness (exact arithmetic, zero fabricated data, `18/18` pytest) was verified, hostile literature and classical-baseline prosecution (`docs/prosecution_v2_math_novelty.md`, `docs/prosecution_v2_quantum_novelty.md`) invalidated the novelty and quantum-separation claims across every experiment:

- **Exp 1A & PSD-NDPP Hurwitz Theory — ~75–80% Already Known / 3-Line Corollary (`docs/prosecution_v2_math_novelty.md`, `docs/as_ifpp_fixed_k_theory.md`):**
  - *Missed 2021 STOC Scoop (`arXiv:2102.02708`):* **Alimohammadi, Anari, Shiragur, & Vuong (*STOC* 2021)** (`Corollary cor:p0Constrained` + `Lemma lem:hom`, uncited in the draft) ALREADY proved $\Gamma_{1/2}$-sector stability of $f_k^*(z)$ for all real $L + L^\top \succeq 0$ and **all** $1 \le k \le M$. Factoring $t = u/v$ ($u = t^{1/2}, v = t^{-1/2} \in \Gamma_{1/2}$) proves **BOTH** fixed-$k=3$ Theorem 1 **AND** the draft's §3 "$k \ge 4$ open conjecture" for **all $k$ and all $T \subseteq [M]$ in 3 lines**, rendering the 2-page $k=3$ Master Lemma SOS proof redundant for Hurwitz stability.
  - *Classical / Published Unconditioned Results:* Cayley-contraction marginalization ($K + K^\top - 2K^\top K \succeq 0 \iff \|I - 2K\|_2 \le 1$) is already in **Poinas (*EJP* 2026, `arXiv:2406.03360`, Props. 1.5(a), 2.4, 3.1)** + classical passive network / Schur-complement theory; multivariate Hurwitz stability is in **AASV (2021)** via **Borcea–Brändén–Liggett (*JAMS* 2009)**; $e_3(B) \le e_1(B) e_2(B)$ is 19th-century **Routh–Hurwitz (1877/1895)** + **Lyapunov/Bendixson**.
  - *What ~20–25% Is Genuinely Unprinted:* (1) The 10-line Cauchy–Schwarz multiplicative triadic lift ceiling $R_3/\bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$ (plus $M \in \{3,4,5\}$ ceilings and $\sup = 9$ directed-cycle sharpness construction, which via AASV 2021 extends immediately to all $k \ge 3$), and (2) the $k=3$ **Master Lemma** trace-ratio SOS matrix inequality (unprinted, verified to `2.83e-15`, but only a narrow *LAA*-scope matrix inequality once AASV 2021 is cited).
  - *Classical Collapse of the Witness:* Any 3-spin classical 2-body ferromagnetic Ising model satisfies $\mathcal{W}_{\text{Hurwitz}} = \frac{1}{9}e^{2J} > 1$ for every $J > \ln 3 \approx 1.0986$ (hitting `2,447×` at $J=5$), and a 1-bit classical coin flip hits $\mathcal{W}_{\text{Hurwitz}} = +\infty$. Violating PSD-NDPP bounds proves **nothing** about quantum-vs-classical expressivity or 3-body interactions.
- **Exp 1B & Exp 1E — 7Q `Dual-Rail GHZ` (Willow/Heron Noisy Sims & Real `Rigetti Cepheus-1-108Q` QPU, `results/v2_exp1e_azure_qpu.json`, `$4.34` Azure spend, `$0.00/mo` cleaned up) — Classical-Strawman Collapse:**
  - *Ideal 7Q State:* `build_dual_rail_ghz_as_ifpp(theta=0.15)` has fermionic Gaussian rank 2 and only 3 nonzero bitstrings (`{0,1,2}`, `{1,2,6}`, `{3,4,5}`). In the $Z$-basis (the only basis measured), it is matched identically by a **single-component classical 2-body Ising model** (`TVD = 6.15e-16`, `KL = 6.56e-16`) AND a **2-component classical Sym-$k$-DPP mixture** (`max_abs_diff = 1.67e-16`).
  - *Real Physical Rigetti Job #3 (`395527b8`, `2,560` shots, `73.20%` surv, `12.23× / 15.85× / 81.09×` post, `8.38× / 11.61× / 34.80×` raw):* Matched by a 28-parameter classical 2-body Ising MLE to **`TVD = 0.00384` (`KL = 0.00199`, `12.00× / 15.55× / 67.3×`)** post-selected and **`TVD = 0.0497` (`KL = 0.0437`, `8.29× / 11.48× / 32.3×`)** raw. Because **zero $X/Y$-basis coherence or entanglement witness** was measured on Rigetti, the hardware data cannot even distinguish an entangled state from an incoherent classical coin flip.
  - *Terminal Duplicate Beam-Splitter = Classical Coin Flip:* Applying `givens(π/4)` between a boundary qubit and `|0>` right before $Z$-measurement has zero quantum interference and is equivalent to a post-hoc classical 50/50 coin flip (while noise degrades `P(dup)` from `0` to `0.0069`).
- **Exp 1C & Marginal Trainer (`src/qbridge_v2/ifpp_marginal_trainer.py`) — Crushed by Tiny Classical RBM & Misnomer Collapse:**
  - *Exp 1C Synthetic Flagship:* While `AS-IFPP Exact` (`55` active params at $M=8$: `KL = 0.0047`, `TVD = 0.0162`; `106` active params at $M=12$: `KL = 0.0451`, `TVD = 0.1102`) beat a 0-hidden-unit 2-body Ising MLE (`KL = 0.0767` / `0.1873`), a **3-hidden-unit classical RBM** with **fewer active parameters** (`31` at $M=8$; `43` at $M=12$) achieves **`KL = 0.000000`, `TVD = 0.000028`** (`400×` better TVD at $M=8$) and **`KL = 0.000000`, `TVD = 0.000098`** (`>1,100×` better TVD at $M=12$)! A **4-component classical Sym-$k$-DPP mixture** also achieves **`KL = 0.000000`, `TVD = 0.000008`** at $M=8$.
  - *Circuit & Trainer Prior Art / Collapse:* 1D Givens + Hubbard `CZ` is standard prior art (Jozsa–Miyake 2008; Brod–Childs 2014; Kivlichan 2018; Hebenstreit 2019; Arute 2020; Stanisic 2022), and non-Gaussian fermionic generative sampling was already introduced at **160 qubits** by **Bakó, Kolarovszki, & Zimborás (`arXiv:2511.13844`, Nov 2025)**. Calling `ifpp_marginal_trainer.py` "Bakó-style" is a misnomer: interleaved Hubbard layers destroy Bakó's exact Gaussian operator decomposition, forcing black-box SPSA (`4,802` evals = `19.67M` shots per $M=16$ run) whose recovered triangle mass collapses monotonically from **`57.4%` ($M=16$) $\to$ `36.4%` ($M=20$) $\to$ `24.2%` ($M=24$)** (masked by an $M^3$-inflated enrichment ratio) with no barren-plateau protection.
- **Exp 1D — Classical-Simulation Blunder (`M=32, k=6..8` Runs in `0.24–2.8 s` on 1 CPU Core!):**
  - `results/v2_exp1_ifpp.json` erroneously flagged `(M=32, r=30, k=6..8, t=58)` as `"quantum_crossover_regime": 1` via Heo26's `9.4e21` magic-rank bound while ignoring the conserved $U(1)$ Dicke sector: $\binom{30}{6} = 593{,}775$ (`4.75 MB`) runs exactly in **`0.236 s`** and $\binom{30}{8} = 5{,}852{,}925$ (`46.8 MB`) runs in **`~2.8 s`** on 1 CPU core. Every fixed-$k=3$ circuit is $O(M^3)$ polynomial-time classically simulable for all $M$, and shallow 1D snake circuits are linear-time MPS-simulable.
- **Exp 1F — Real `Amazon Baby Registry` Benchmark (`results/v2_exp1f_amazon_baby.{json,csv}`, 35/35 files SHA-256 verified) — Unanimous Classical Win:**
  - No real category approaches the `9×` PSD-NDPP barrier (max `strollers` `3.77×` at $M=12$, `4.52×` at $M=16$). Convex **`0.05–0.09 s` classical 2-body Ising (`ising_2body`)** beats `AS-IFPP Exact` unanimously on **`25/25`** Primary splits (`M=12`: `4.4403 vs 4.4994` NLL, `76.86% vs 75.55%` MPR, `40.64% vs 39.48%` Hit@1), **`10/10`** Scaling splits (`M=16`: `5.2000 vs 5.2983` NLL; `AS-IFPP` also loses `0/10` to `PSD-NDPP` on Hit@1), and **`5/5`** `strollers` splits (`3.1943 vs 3.3670` NLL).
- **Final Honest Track 1 Venue Verdicts (Overturning `docs/audit_v2_exp1f_and_theory.md` per `docs/prosecution_v2_math_novelty.md` & `docs/prosecution_v2_quantum_novelty.md`):**
  - ***PRX Quantum*:** **STRONG REJECT / DESK REJECT**.
  - ***Quantum*:** **REJECT**.
  - ***Annals of Applied Probability* / *NeurIPS* / *ICML* / *ACM SIGIR*:** **STRONG REJECT**.
  - *Only narrow salvageable pieces:* Pure matrix-analysis note in *Linear Algebra and its Applications (LAA)* (the unprinted $k=3$ Master Lemma SOS trace-ratio inequality / 10-line multiplicative lift corollary after citing AASV 2021), or an honest negative-result characterization archive.

![V2 Track 1 AS-IFPP Results](results/figures/fig_v2_1_as_ifpp.png)

![V2 Track 1 Final Synthesis: Real Amazon Baby Registry, Proved Hurwitz Bounds vs. Physical QPU, & Scalable Training](results/figures/fig_v2_3_amazon_baby_and_theory.png)

### Track 2: `Trop-FSA` — Classical Algebraic Tropical-Semiring Late Interaction (`src/qbridge_v2/trop_fsa.py`)

**100% Classical Algebraic IR — Zero Quantum-Washing:** After pre-build prosecution killed fake MPS compression (`482×` blowup vs ColBERTv2) and vanishing-product MPOs (`24.8×` inversion, `0.060` R@2 on `LIMIT`), `Trop-FSA` operates purely classically over frozen `lightonai/GTE-ModernColBERT-v1` token vectors with only **`+2 bits/token`** (`0.25 B/tok`, `<0.75%` of ColBERTv2 `34 B/tok`: 1-bit clause delimiter + 1-bit lexical negation cue):

- **Exp 2A — Real `NevIR` Test (`n = 1,383`, 100% Zero Leakage; Val `n = 225` has `0` shared queries):**
  - **`Trop-FSA (Ours)`:** **`36.95%`** All / **`41.00%`** ExplicitNeg (`n=839`) at `6.61 ms/q` E2E (`0.147 ms/q` scoring).
  - Significantly beats frozen **`GTE-ModernColBERT-v1 (MaxSim)`** (`27.62%` All / `25.63%` ExplNeg; **`+9.33 pp`, McNemar `p = 1.19e-14`**), `Widdows (2003)` (`25.45%`, `p = 2.23e-13`), and fair **`UMass Signed MaxSim`** (`33.41%` All / `35.16%` ExplNeg; **`+3.54 pp`, `p = 0.00139`**).
  - **Honest Non-Significant & Ceiling Comparisons:** Gain over **`EXCISE` Proxy** (`35.50%` All / `38.62%` ExplNeg) is **`+1.45 pp`, `p = 0.1634` (NOT statistically significant)**. Trails **`BAAI/bge-reranker-v2-m3 (568M CE)`** overall (`43.46%`, **`-6.51 pp`, `p = 8.06e-5`**), while matching CE on `ExplicitNeg` (`41.00% vs 38.86%`, `+2.15 pp`, **`p = 0.3374` NS**) at **`31.1×` lower E2E latency (`6.61 vs 205.87 ms/q`)** and **`1,400×` lower scoring latency (`0.147 ms/q`)**. (`Raw Sum-Product MPO`'s `42.67%` ExplNeg is a `D1` collapse artifact with `26.25%` All / `q1=44.97%`; isolated `RawMPO-Neg` drops to `29.92%`.) `544/1,383 (39.3%)` NevIR pairs stay in `D1_POSITIVE` due to morphological prefixes (`un-/non-/dis-/in-`) and antonyms.
- **Exp 2B — 4-Suite Compositional Diagnostics (`n = 320`, calibrated `beta_veto = 0.5`):**
  - `Role Swaps (n=100)`: `100%` acc (ties `MaxSim/SM/EXCISE` on acc, `p=1.0`), **relative margin `97.6%` vs `0.18%`**.
  - `Cross-Clause (n=100)`: `100%` acc vs `Raw MPO 22%` (`p=6.62e-24`), `568M CE 94%` (`p=0.031`), `MaxSim/SM/EXCISE 98%` (`p=0.50` NS); **relative margin `95.4%` vs `0.34%`**.
  - `Exclusion Length-Bias (n=60, 165.5 vs 17.5 tok)`: Calibrated **`beta_veto = 0.5`** achieves **`60/60 (100%)`**, **`mean_margin = 1.1086`**, `rel_margin = 29.0%` (beats `MaxSim 0%` & `Raw MPO 0%`, `p=1.73e-18`; ties `Widdows/SM/EXCISE` at `100%`; `CE 91.7%`, `p=0.0625` NS).
  - `Centroid Spike Attack (n=60)`: `100%` acc (`rel_margin 99.4%`) beats `MaxSim/SM/EXCISE 68.3%` (`p=3.81e-6`, `0.30%` margin) and `Raw MPO 6.7%` (ties `Widdows 100%`; synthetic vector-index probe, `CE N/A`).
  - **Honest Parser & Tuning Disclosures (`#114`):** `tau_order = 0.82` was tuned on Exp 2B (broad plateau `[0.70, 0.82]`, needs held-out dev/test split); the active-voice 30-verb regex triggered **`0 / 3,816` real queries** across `NevIR`/`LIMIT`/`TREC-COVID` and inverted **`0 / 4 (0.0%)`** passive-voice test pairs (`"Beats was acquired by Apple"`); `SCOPED_NEAR` triggered `0` times in `2A–2D`.
- **Exp 2C (`LIMIT-small`, `1,000` queries, `46` docs) & Exp 2D (BEIR `TREC-COVID`, `50` queries, top-20):**
  - Exact `D=1` MaxSim identity verified: **`1,000/1,000` & `50/50` `D1_POSITIVE`**, **`max |Δscore| = 0.0`** on both datasets!
  - `LIMIT-small`: `R@2 = 0.9975`, `R@10 = 1.0000`, `nDCG@10 = 0.9993` (vs `Raw Sum-Prod MPO 0.0600` R@2 & `bge-small 0.1105` R@2).
  - `TREC-COVID`: `nDCG@10 = 0.7582`, `P@10 = 0.8080` (`0.0000` degradation vs `MaxSim`, vs `Stage-1 Hybrid 0.7018` and `568M CE 0.7772`) at **`365.9×` faster E2E latency than `bge-reranker-v2-m3`** (`10.36 vs 3,789.0 ms/q`). *(Note: `0.435 vs 1.261 ms/q` score diff vs `MaxSim` is a CPU warmup artifact on the identical `compute_maxsim` path — do NOT claim faster than `MaxSim`.)*
- **Unfiltered Venue Verdict (`docs/audit_v2_final_prosecution.md`):** ***ACM SIGIR* Short / *ECIR* / *EMNLP Findings*:** **Borderline Accept / Weak Accept** *(post-cleanup of dead symbols & `beta_veto` override, with transparent reporting of all NS p-values & passive-voice limits)*; **Full *ACM SIGIR* / *ACL* / *EMNLP* / *ICLR*:** **Borderline Reject / Weak Reject** until real `ExcluIR`/`FollowIR`/`MultiConIR` benchmarks + dependency/neural passive-voice parser are added.

![V2 Track 2 Trop-FSA Results](results/figures/fig_v2_2_trop_fsa.png)

---

## Repository Structure

```text
/Volumes/SSD2/quantum-computing-retrieval/
├── pyproject.toml                   # Python 3.12 dependencies (cirq-google, qsimcirq, ortools, dwave-samplers, etc.)
├── Dockerfile.gcp                   # Production CUDA 12.6 + cuQuantum 26.12 container executed on GCP Cloud Run L4
├── README.md                        # This repository overview
├── docs/
│   ├── literature_survey.md         # 77 verified citations (2004–2026), 7 lineages, 10-family matrix, 4 kill-switches
│   ├── env_capabilities.md          # Apple M4 Max, Python 3.12, GCP <gcp-project>, & Google QCS/QVM capability audit
│   ├── gcp_gpu_plan.md              # Phase-5 GCP NVIDIA L4 cuQuantum & 32Q Spot execution plan
│   ├── qbridge_spec.md              # Frozen v1.1 mathematical & engineering specification
│   ├── audit_phase1.md              # Independent Phase-1 theory & citation audit
│   ├── audit_phase2_code.md         # Independent Phase-2 code & math audit (43/43 pytest, 0 comments)
│   ├── audit_phase3_experiments.md  # Independent Phase-3 experimental audit (Exps 1–4 PASS)
│   ├── audit_phase5_gcp.md          # Independent Phase-5 live GCP cuQuantum & zero-leak cleanup audit
│   ├── audit_phase6_beir.md         # Independent Phase-6 BEIR TREC-COVID audit (Exp 6 PASS)
│   ├── prosecution_quantum_novelty.md  # V1 hostile quantum novelty prosecution (0% novel / scooped)
│   ├── prosecution_ir_cpu_novelty.md   # V1 hostile IR & classical-CPU novelty prosecution
│   ├── v2_quantum_frontier.md       # V2 exhaustive 2015–2026 quantum-IR frontier audit
│   ├── v2_ir_sota_gaps.md           # V2 2025–2026 SOTA IR failure map (LIMIT, NevIR, ExcluIR, FollowIR, MultiConIR)
│   ├── v2_prebuild_prosecution.md   # Pre-build hostile math & baseline prosecution patching all V2 flaws
│   ├── audit_v2_final_prosecution.md# Independent final hostile prosecution of V2 Track 1 & Track 2
│   ├── audit_v2_exp1e_real_qpu.md   # Independent audit of V2-Exp 1E real physical Rigetti Cepheus-1-108Q QPU run
│   ├── as_ifpp_fixed_k_theory.md    # Fixed-k=3 & Unconditioned Hurwitz draft (subsequently overturned by AASV 2021)
│   ├── audit_v2_exp1f_and_theory.md # Earlier internal audit (superseded by hostile novelty prosecutions below)
│   ├── prosecution_v2_math_novelty.md    # Final hostile math prosecution (AASV STOC 2021 & Poinas EJP 2026 scoops)
│   └── prosecution_v2_quantum_novelty.md # Final hostile quantum/QPU prosecution (Ising, RBM, Dicke 0.24–2.8s, Bakó 160Q)
├── src/qbridge/
│   ├── hamiltonian.py               # MHMFInstance, 3-body algebraic folding, Freedman–Drineas/Rosenberg QUBOs
│   ├── chiral_walk.py               # Peierls-flux Chiral CTQW, Undirected CTQW, PPR, density-matrix interference
│   ├── circuits.py                  # Bridge-aware Stratified-W, Chiral fSim Fusion, 4-CNOT ZZZ, CVaR & FALQON
│   ├── subspace_sim.py              # Exact Hamming-weight-k DickeSubspaceSimulator
│   ├── qvm_runner.py                # Live cirq-google willow_pink (CZ) & weber (SqrtIswap) compiler/runner
│   └── baselines.py                 # Top-k, exact marginal MMR, 1-Swap, Swap-SA, dwave SA/Tabu, OR-Tools CP-SAT
├── src/qbridge_v2/
│   ├── ifpp.py                      # V2 Track 1: Active-Subspace AS-IFPP, PSD-NDPP, Willow/Heron noisy sims
│   ├── ifpp_marginal_trainer.py     # V2 Track 1: Shot-based Bakó-style marginal trainer (M=16..24) & Hurwitz QPU verifier
│   └── trop_fsa.py                  # V2 Track 2: 100% Classical Tropical-Semiring Automaton + Signed MaxSim / EXCISE
├── tests/
│   ├── test_core.py                 # 14 unit tests for hamiltonian, chiral_walk, baselines
│   ├── test_quantum.py              # 29 unit tests for identities, subspace exactness, QVM gatesets & routing
│   ├── test_exp5_dryrun.py          # 9 unit tests for Phase-5 cuQuantum/CPU fallback engine & trajectory parity
│   ├── test_v2_ifpp.py              # 10 unit tests for V2 Track 1 AS-IFPP (run in separate process on macOS!)
│   ├── test_v2_ifpp_theory.py       # 8 unit tests for Master Lemma SOS, Hurwitz bounds, QPU witness, & M=16..24 trainer
│   └── test_v2_tropfsa.py           # 9 unit tests for V2 Track 2 Trop-FSA (run in separate process on macOS!)
├── experiments/
│   ├── run_exp1_traps.py            # Exp 1: Identities, Traps 1 & 2, Frustrated, Ablations
│   ├── run_exp2_google_qvm.py       # Exp 2: Live willow_pink & weber noisy QVM + 105Q compilation scaling
│   ├── run_exp3_real_ir.py          # Exp 3: HotpotQA n=180, MuSiQue n=150, & live Willow 20-question QVM
│   ├── run_exp4_scaling.py          # Exp 4: Exact Dicke scaling (M=12..28) & CP-SAT timeout wall (M=40..100)
│   ├── run_exp5_gcp_cuquantum.py    # Exp 5: Live GCP L4 cuStateVec (20–31Q), 32Q AVX-512, & 20–24Q Willow GPU QVM
│   ├── run_exp6_beir_treccovid.py   # Exp 6: Real BEIR TREC-COVID (50 Qs, 171K docs), M=20..100 wall, & live Willow QVM
│   ├── generate_figures.py          # Publication-grade 300 DPI matplotlib figure generator (V1 Figs 1–6)
│   ├── run_v2_exp1_ifpp.py          # V2 Track 1: Exp 1A–1D (Theorems, 7Q Witness, Generative Learning, Heo26 Frontier)
│   ├── run_v2_exp1e_azure_qpu.py    # V2-Exp 1E: Real physical Rigetti Cepheus-1-108Q QPU & free QVM via Azure Quantum
│   ├── run_v2_exp1f_amazon_baby.py  # V2-Exp 1F: Real Amazon Baby Registry benchmark (M=12,16; 6 models + Willow/Heron)
│   ├── run_v2_exp2_tropfsa.py       # V2 Track 2: Exp 2A–2D (NevIR, 4-Suite Compositional, LIMIT-small, TREC-COVID)
│   └── generate_v2_figures.py       # Publication-grade 300 DPI V2 figure generator (fig_v2_1, fig_v2_2, fig_v2_3)
├── scripts/
│   ├── env_smoke_check.py           # Environment & QVM sanity verifier
│   ├── prepare_datasets.py          # Deterministic HotpotQA / MuSiQue JSONL builder
│   ├── prepare_beir_treccovid.py    # Official BEIR TREC-COVID downloader, BM25 top-200 & BGE-small top-100 builder
│   └── prepare_amazon_baby.py       # Official Amazon Baby Registry downloader & SHA-256 verifier (35 files)
├── data/
│   └── amazon_baby_registry/        # 35 SHA-256 verified official cgartrel Amazon Baby Registry files + manifest.json
└── results/
    ├── exp1_traps.{json,csv}
    ├── exp2_google_qvm.{json,csv}
    ├── exp3_real_ir.{json,csv}
    ├── exp4_scaling.{json,csv}
    ├── exp5_gcp_cuquantum.{json,csv}
    ├── exp5_cpu32q.{json,csv}
    ├── exp6_beir_treccovid.{json,csv}
    ├── v2_exp1_ifpp.{json,csv}
    ├── v2_exp1e_azure_qpu.{json,csv}
    ├── v2_exp1f_amazon_baby.{json,csv}
    ├── v2_exp2_tropfsa.{json,csv}
    ├── gcp_raw/                     # Raw GCS downloads & Cloud Run execution logs
    └── figures/
        ├── fig1_exp1_traps_ablation.png
        ├── fig2_exp2_google_qvm_willow_weber.png
        ├── fig3_exp3_real_ir_hotpot_musique_willow.png
        ├── fig4_exp4_scaling_crossover.png
        ├── fig5_exp5_gcp_cuquantum.png
        ├── fig6_exp6_beir_treccovid.png
        ├── fig_v2_1_as_ifpp.png
        ├── fig_v2_2_trop_fsa.png
        └── fig_v2_3_amazon_baby_and_theory.png
```

---

## Reproducing Locally & Optional GCP Offload

### Local Execution (macOS Apple Silicon / Linux, Python 3.12, `$0`)

```zsh
export UV_CACHE_DIR=/Volumes/SSD2/.cache/uv
export HF_HOME=/Volumes/SSD2/.cache/huggingface
export TORCH_HOME=/Volumes/SSD2/.cache/torch
export TMPDIR=/Volumes/SSD2/.tmp
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4 HF_HUB_DISABLE_XET=1

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

nice -n 10 .venv/bin/python -m pytest -v tests/test_core.py tests/test_quantum.py tests/test_exp5_dryrun.py
# macOS arm64 CI guardrail: run Track 1 (qsimcirq) and Track 2 (torch) in SEPARATE processes to avoid libomp.dylib conflict (exit 134)
nice -n 10 .venv/bin/python -m pytest -v tests/test_v2_ifpp.py tests/test_v2_ifpp_theory.py
nice -n 10 .venv/bin/python -m pytest -v tests/test_v2_tropfsa.py

nice -n 10 .venv/bin/python experiments/run_exp1_traps.py
nice -n 10 .venv/bin/python experiments/run_exp2_google_qvm.py
nice -n 10 .venv/bin/python experiments/run_exp3_real_ir.py
nice -n 10 .venv/bin/python experiments/run_exp4_scaling.py
nice -n 10 .venv/bin/python scripts/prepare_beir_treccovid.py
nice -n 10 .venv/bin/python experiments/run_exp6_beir_treccovid.py
nice -n 10 .venv/bin/python experiments/generate_figures.py

nice -n 10 .venv/bin/python experiments/run_v2_exp1_ifpp.py
nice -n 10 .venv/bin/python scripts/prepare_amazon_baby.py
nice -n 10 .venv/bin/python experiments/run_v2_exp1f_amazon_baby.py
nice -n 10 .venv/bin/python experiments/run_v2_exp2_tropfsa.py
# Optional live physical QPU run (V2-Exp 1E, requires Azure Quantum Rigetti PAYG @ $0.02/10ms, $0/mo; local equivalence check is $0)
nice -n 10 .venv/bin/python experiments/generate_v2_figures.py
```

### GCP (`<gcp-project>`) Live Phase-5 Execution, Exact Cost (`$4.89`) & Zero-Leak Cleanup

- Physical Google QPU cloud access (`quantum.googleapis.com` / `cirq_google.Engine`) remains an invite-only allowlisted research service (`Listed 0 items` on `<gcp-project>`), so all hardware-noise experiments run against authentic public calibration snapshots in **`cirq-google 1.8.0` + `qsimcirq 0.22.1`** (`willow_pink` 105Q `GoogleCZTargetGateset`, `weber` 53Q `SqrtIswapTargetGateset`).
- Experiments 1–4 & 6 ran locally on Apple M4 Max at **`$0`**. Experiment 5 executed live on GCP (`<gcp-project>`, `us-central1`) using `Dockerfile.gcp` (`nvidia/cuda:12.6.3-runtime-ubuntu22.04`, Python 3.12, `cuquantum-python-cu12==26.12.0`, `custatevec-cu12==1.16.0`, `cupy-cuda12x==14.3.0`) across Cloud Run Jobs (`1× NVIDIA L4 22 GiB + 8 vCPU + 32 GiB @ $1.4209/hr`) and one short-lived Spot GCE `c3-highmem-22` VM (`22 vCPU AVX-512, 176 GiB RAM`):
  - **Cloud Build:** `0caa4470-6a44-4569-a7a5-32bf0d6ea03b` (`631s`, `$0.17`).
  - **Cloud Run L4 Executions (`11,636s` total, `$4.59`):** `qbridge-exp5-l4-v49v5` (smoke, `$0.14`), `67vx5` (`$0.02`), `cvtqm` (`5A M=20..31` + `5B M=28`, `61m14s`, `$1.45`), `ls8vt` & `n5gxc` (cancelled 512-shot probes that cached `bge_embed_cache.npz` & captured the `8.1×` PenQUBO slowdown, `$0.80`), `9c9ws` (`5D` 10/10 native `M=20`, `30m46s`, `$0.73`), `shwzf` (`5C` `M=12, 20, 24`, `61m14s`, `$1.45`).
  - **Spot GCE 32Q VM:** `qbridge-exp5-cpu32q` (`c3-highmem-22`, `us-central1-a`, `12.5m` wall / `630.5s` Python, `$0.10`).
  - **Grand Total Est. Cost:** **`$4.89`** (`$4.59` L4 + `$0.17` Cloud Build + `$0.10` Spot 32Q + `~$0.03` storage/rounding — strictly under the `$5.00` cap).
- **Mandatory Zero-Leak Cleanup Verified:** `0` GCE instances remaining, `0` Cloud Run Jobs remaining in `us-central1`, and the `qbridge-cuquantum` Artifact Registry repository deleted (**`$0/mo`** idle compute/registry charges; residual GCS archive `gs://<gcp-bucket>` is `14.00 MiB` across `19` objects, `< $0.001/mo`).

```zsh
docker build -f Dockerfile.gcp -t qbridge-gcp:local .
docker run --rm --gpus all qbridge-gcp:local --mode full --output-dir /tmp/exp5
```
