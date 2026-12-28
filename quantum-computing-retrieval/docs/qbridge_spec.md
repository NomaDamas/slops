# `Q-BRIDGE` Engineering Specification: Architecture, Mathematical Contracts, Module APIs, and Falsifiable Verification Protocol

**Author:** `novelty-designer`  
**Status:** Frozen Engineering Specification v1.1 (Post-Phase-1-Audit, Verified Against Live `cirq-google 1.8.0`)  
**Target Package:** `/Volumes/SSD2/quantum-computing-retrieval/src/qbridge/`  
**Grounded In:** [`docs/literature_survey.md`](literature_survey.md), [`docs/novelty_candidates.md`](novelty_candidates.md), [`docs/env_capabilities.md`](env_capabilities.md), [`docs/audit_phase1.md`](audit_phase1.md)

---

## 1. Frontier Positioning (2022–2026) & Four-Kill-Switch Compliance

`Q-BRIDGE` (Quantum-Enhanced Bridge-Interference & Dicke-Subspace Global Evidence Selection) directly addresses **Unsolved Gaps 1 and 2** from `docs/literature_survey.md` while strictly passing all **Four Structural Kill-Switches**.

### 1.1 Exact Technical Delta Over the 2022–2026 State of the Art

| Prior Work (Verified in `docs/literature_survey.md`) | What It Achieved | Exact Structural Gap Left Open | How `Q-BRIDGE` Surpasses It |
| :--- | :--- | :--- | :--- |
| **Niroula et al. (2022, *Sci. Rep.*)** | Dicke-initialized XY-QAOA extractive summarization on Quantinuum trapped-ion QPU. | 2-local repulsive similarity only; full Bärtschi–Eidenbenz Dicke prep ($O(kM)$ CNOTs); no query-conditioned multi-hop synergy; no 3-body clauses; no counterdiabatic `fSim` fusion. | Adds **Stratified Clustered-$W$ prep** ($M-k$ nearest-neighbor gates, 20×–50× prep gate cut), **1-gate Chiral Counterdiabatic `fSim` fusion**, **positive multi-hop synergy**, and **ancilla-free 3-hop terms**. |
| **Kerenidis & Prakash (2022)** | QRAM-free Quantum-DPP subspace sampling via Clifford loaders ($O(d\log M)$ depth). | Strictly positive-semidefinite (repulsive) kernel; **mathematically impossible** to encode attractive multi-hop bridge synergy. | Evolves in the same exact $\binom{M}{k}$ cardinality subspace while supporting **indefinite signed** couplings ($J_{ij} = \lambda_{\text{syn}} B_{ij} - \lambda_{\text{red}} R_{ij}$) and 3-body synergy. |
| **Ferrari Dacrema / Nembrini / Pasin / Ferro / Cremonesi (2021–2026, QuantumCLEF / KIMERA)** | QUBO feature/instance selection, carousel diversification, clustering on D-Wave annealers. | Soft penalty $\Lambda(\sum x_i - k)^2$ creates dense $K_M$ clique, compresses analog dynamic range, causes minor-embedding chain breaks; 2-local only. | Eliminates cardinality penalties entirely via **hard Dicke-subspace conservation** + sparse bounded-degree $\Delta \le 6$ gate-model circuits + free $|x|=k$ post-selection error mitigation. |
| **Singh & Vadlamani (2026, `arXiv:2607.12334`)** | QUBO evidence selection for HotpotQA multi-hop RAG outperforming BM25/MMR. | Unconstrained soft-penalty 2-local QUBO on Ising/classical annealers; no gate-model constraint-preserving circuits; no native 3-hop chain clauses; no chiral walk bridge discovery. | Upgrades both front-end (**Peierls-flux Chiral CTQW** + complex interference) and solver (**hard-constrained `fSim`-fused CD-Dicke-QAOA** + native ancilla-free $T_{ij\ell}$ 3-hop gadgets). |
| **Sánchez-Bellido et al. (2026, `arXiv:2612.28510`, QMMR) & Mai et al. (2026, `arXiv:2610.38683`)** | Quantum-inspired density-matrix redundancy control (`QMMR`) and pairwise aggregation (`LLM-IRA`) for RAG. | Strictly **greedy sequential selection**—provably collapses to 0% recall on 2-hop Bridge-Synergy and 3-hop Synergy-Cliff traps. | Replaces greedy marginal updates with **global joint $\binom{M}{k}$ combinatorial optimization** capturing supermodular bridge synergy and 3-hop closure simultaneously. |
| **Shaydulin et al. (2024, *Sci. Adv.*)** | Demonstrated empirical QAOA scaling advantage over classical branch-and-bound on 4-body frustrated LABS. | Applied to physics/coding benchmark (LABS), not Information Retrieval. | Transfers the **higher-order ($r \ge 3$) frustrated spin-glass QAOA regime** directly into real multi-hop IR/RAG evidence packing (`MHMF-ES`). |

### 1.2 Four-Kill-Switch Compliance Summary
1. **Zero QRAM & No Static Stage-1 Search:** Stage 1 uses classical BM25/HNSW ($O(d \log N)$); quantum circuits act only on $M \in [8, 100]$ candidates parameterized by $O(\Delta M)$ classical scalars.
2. **Non-Dequantizable (Tang 2019 / Chia et al. 2022):** Solves NP-hard, full-rank, signed non-submodular discrete optimization generalizing Densest $k$-Subgraph (inapproximable within $M^{1/(\log\log M)^c}$ under ETH and within $M^{f(M)}$ for any $f(M)\to 0$ under Gap-ETH; Manurangsi, STOC 2017), not low-rank $\ell_2$-sampleable linear algebra.
3. **Outside the Barren-Plateau / Classical-Simulability Vice (Thanasilp 2024; Cerezo 2025):** Semantic representation stays in classical neural/lexical encoders; interacting $J_{ij} \hat{n}_i \hat{n}_j$ breaks matchgate integrability (exponential Dynamical Lie Algebra $\dim(\mathfrak{g}_k) = \Theta(\binom{M}{k}^2)$), while $4p/5p$ global tied dressed-CD parameters ($p \le 3$) with smooth warm-starts + CVaR$_\alpha$ (or optimization-free Dicke-FALQON) prevent barren-plateau training failure.
4. **Beyond Submodular/Quadratic Triviality:** Explicitly targets frustrated non-submodular 2-body + 3-body objectives where greedy Top-$k$, MMR, and 1-swap local search fail provably.

---

## 2. Exact Mathematical Contracts (Machine-Precision Verified)

> **Sign-Verification Erratum vs. Initial Sketch:** During $10^{-16}$ matrix verification for this specification, we corrected two sign/phase conventions from the draft prose in `docs/novelty_candidates.md`:
> 1. Single-qubit relevance evolution $\exp(-i\gamma(-r_i\hat{n}_i)) = \exp(+i\gamma r_i\hat{n}_i)$ equals `cirq.rz(+gamma * r_i)` (with **$+1$** sign, NOT `-gamma * r_i`, exact error `0.0`).
> 2. Exact uniform $W_m$ tree preparation using `cirq.FSimGate(theta, 0.0)` requires a single `cirq.rz(+pi/2)` **only on the receiver qubit `q_dst`** (exact error $\le 5.1 \times 10^{-16}$).  
> Every equation below is verified numerically against exact dense $2^n \times 2^n$ unitaries to $< 10^{-15}$.

### 2.1 MHMF-ES Objective and Exact Occupation-Number Hamiltonian

Given $M$ candidate passages indexed $i \in \{0, \dots, M-1\}$ and cardinality budget $k \in \{1, \dots, M-1\}$, a feasible evidence set is a binary vector $x \in \{0, 1\}^M$ with $\sum_{i=0}^{M-1} x_i = k$. The classical maximization objective is:
$$F(x) = \sum_{i=0}^{M-1} r_i x_i + \lambda_{\text{syn}} \sum_{0 \le i < j < M} B_{ij} x_i x_j - \lambda_{\text{red}} \sum_{0 \le i < j < M} R_{ij} x_i x_j + \lambda_{\text{cov}} \sum_{c=0}^{C-1} w_c \left(1 - \prod_{i \in S_c} (1 - x_i)\right) + \lambda_3 \sum_{(i,j,\ell) \in \mathcal{T}} T_{ij\ell} x_i x_j x_\ell.$$

For exact gate-model compilation (where $|S_c| \le 3$ for each top-3-filtered facet coverage clause $c$, retaining the top 3 passages per facet without ancillas), expand $1 - \prod_{i \in S_c}(1 - x_i)$ into exact linear, quadratic, and cubic occupation-number polynomials:
* $|S_c| = 1$: $x_i$;
* $|S_c| = 2$: $x_i + x_j - x_i x_j$;
* $|S_c| = 3$: $x_i + x_j + x_\ell - x_i x_j - x_i x_\ell - x_j x_\ell + x_i x_j x_\ell$.

Collecting all terms yields the **canonical signed sparse evidence Hamiltonian** (whose ground state minimizes $H_C = -F(x)$):
$$H_C = -\sum_{i=0}^{M-1} \tilde{r}_i \hat{n}_i - \sum_{(i,j) \in E_{\text{IR}}} \tilde{J}_{ij} \hat{n}_i \hat{n}_j - \sum_{(i,j,\ell) \in \mathcal{T}} \tilde{T}_{ij\ell} \hat{n}_i \hat{n}_j \hat{n}_\ell, \qquad \hat{n}_i = |1\rangle\langle 1|_i = \frac{I - Z_i}{2},$$
with bounded sparse edge set $|E_{\text{IR}}| \le \Delta M / 2$ ($\Delta \in [4, 6]$) and $|\mathcal{T}| \le M$.

### 2.2 Exact Ancilla-Free 3-Body Algebraic Folding Identity

Every 3-body term $-\tilde{T}_{ij\ell} \hat{n}_i \hat{n}_j \hat{n}_\ell$ satisfies the exact operator identity:
$$-\hat{n}_i \hat{n}_j \hat{n}_\ell = +\frac{1}{4}(\hat{n}_i + \hat{n}_j + \hat{n}_\ell) - \frac{1}{2}(\hat{n}_i \hat{n}_j + \hat{n}_i \hat{n}_\ell + \hat{n}_j \hat{n}_\ell) - \frac{1}{8}I + \frac{1}{8} Z_i Z_j Z_\ell.$$
Consequently, before circuit emission we define **folded effective coefficients**:
$$r_a^{\text{eff}} = \tilde{r}_a - \frac{1}{4}\sum_{\substack{(i,j,\ell)\in\mathcal{T}\\ a \in \{i,j,\ell\}}} \tilde{T}_{ij\ell}, \qquad J_{ab}^{\text{eff}} = \tilde{J}_{ab} + \frac{1}{2}\sum_{\substack{(i,j,\ell)\in\mathcal{T}\\ \{a,b\} \subset \{i,j,\ell\}}} \tilde{T}_{ij\ell}.$$
The 1-body and 2-body contributions of every 3-hop clause fold **at zero extra gate cost** into virtual $R_z$ and native `FSimGate` phases! The residual pure parity unitary $\exp\!\left(-i \frac{\gamma \tilde{T}_{ij\ell}}{8} Z_i Z_j Z_\ell\right)$ compiles with **zero ancillas** into the exact 4-CNOT ladder:
```text
CNOT(i, j) -> CNOT(j, l) -> Rz(l, +gamma * T_ijl / 4) -> CNOT(j, l) -> CNOT(i, j)
```
(verified against exact $\exp(+i \gamma \tilde{T}_{ij\ell} \hat{n}_i \hat{n}_j \hat{n}_\ell)$ to error **$1.58 \times 10^{-16}$**).

### 2.3 Exact Chiral Counterdiabatic `fSim` Fusion Identity (Unfolded $4p/5p$ Dressing & Cost-Before-Mixer Order)

Let $H_{XY}^{(ij)} = \frac{1}{2}(X_i X_j + Y_i Y_j)$ and $H_1^{(ij)} = -r_i \hat{n}_i - r_j \hat{n}_j$. The exact 1st-order Adiabatic Gauge Potential (AGP) commutator is:
$$i\,[H_{XY}^{(ij)},\; H_1^{(ij)}] = +\frac{1}{2}(r_j - r_i)(X_i Y_j - Y_i X_j).$$
**Crucial Audit Discovery (`docs/audit_phase1.md` §2a):** On Bridge-Synergy traps, hidden bridge passages have *lower* standalone $r_b$ than distractors ($0.15 < 0.70$), so linear-only $\alpha_1(r_j - r_i)$ stalls (whereas dressing with $J$ yielded a **19× $P(x^*)$ boost at $p=1$**!). Moreover, CD mean-field gradients must use **unfolded** physical couplings $(\tilde{r}, \tilde{J}, \tilde{T})$ (NOT folded $r^{\text{eff}}$, which subtracts $0.25 T$ from gold triple nodes!). Define per-node unfolded mean-field drivers:
$$g_{1,i} = \tilde{r}_i, \qquad g_{2,i} = \frac{k}{M}\sum_{m \neq i} \tilde{J}_{im}, \qquad g_{3,i} = \sum_{\substack{(u,v,w)\in\mathcal{T}\\ i \in \{u,v,w\}}} \tilde{T}_{uvw}.$$
For edge $(i, j)$ at layer $\ell$, the dressed chiral counterdiabatic strength is:
$$\alpha_{ij}^{(\ell)} = \alpha_{1,\ell}(g_{1,j} - g_{1,i}) + \alpha_{2,\ell}(g_{2,j} - g_{2,i}) + \alpha_{3,\ell}(g_{3,j} - g_{3,i}),$$
giving **$4p$ global scalars** $(\gamma_\ell, \beta_\ell, \alpha_{1,\ell}, \alpha_{2,\ell})$ for 2-body instances and **$5p$ global scalars** (adding $\alpha_{3,\ell}$) when $\mathcal{T} \neq \emptyset$.

**Exact Block-Diagonal Fusion Proof (`err <= 1.17e-15`):** Both $(X_i X_j + Y_i Y_j)$ and $(X_i Y_j - Y_i X_j)$ commute with $\hat{n}_i \hat{n}_j$ and $\hat{n}_i + \hat{n}_j$, preserving $\{|00\rangle, |11\rangle\} \oplus \{|01\rangle, |10\rangle\}$. Inside the 2D single-excitation block they act as $SU(2)$ generators $\sigma_x, -\sigma_y$, so $\beta_\ell \sigma_x - \alpha_{ij}^{(\ell)} \sigma_y$ rotates azimuthally to $\tilde{\theta}_{ij}^{(\ell)} \sigma_x$ via virtual $Z$-conjugation:
$$\tilde{\theta}_{ij}^{(\ell)} = \sqrt{\beta_\ell^2 + \big(\alpha_{ij}^{(\ell)}\big)^2}, \qquad \zeta_{ij}^{(\ell)} = \operatorname{atan2}\!\left(\alpha_{ij}^{(\ell)},\; \beta_\ell\right), \qquad \phi_{ij}^{(\ell)} = -\gamma_\ell J_{ij}^{\text{eff}}.$$

**Mandatory Layer-$\ell$ Chronological Cirq Gate Order (Cost BEFORE Mixer!):**
1. **1-Body Virtual Cost:** `cirq.rz(+gamma_l * r_eff[i]).on(q_i)` for all $i \in \{0,\dots,M-1\}$ (`err = 0.0`).
2. **3-Body Ancilla-Free Cost (BEFORE Mixer so every layer interferes coherently!):** For each $(i, j, \ell, \tilde{T}) \in \mathcal{T}$, emit `CNOT(i, j) -> CNOT(j, l) -> Rz(l, +gamma_l * T / 4) -> CNOT(j, l) -> CNOT(i, j)` (`4 CZ` + Hadamards, 0 ancillas).
3. **Fused Chiral-CD + XY + 2-Body Cost Blocks (Inter-Bucket Colors FIRST, then Intra-Bucket Colors):** For each edge $(i, j)$ in the colored matching layer:
   * Moment 1 ($R$): `cirq.rz(+zeta / 2).on(q_i)`, `cirq.rz(-zeta / 2).on(q_j)`
   * Moment 2: `cirq.FSimGate(theta=theta_eff, phi=phi_ij).on(q_i, q_j)`
   * Moment 3 ($L$): `cirq.rz(-zeta / 2).on(q_i)`, `cirq.rz(+zeta / 2).on(q_j)`

*Verified Native Compilation Costs (`cirq-google 1.8.0`):* `willow_pink` (`GoogleCZTargetGateset`) compiles each fused `FSimGate(theta, phi)` $\to$ **3 `CZ`** (cutting 6 `CZ` $\to$ 3 `CZ` vs. unfused XY + ZZ, zero extra `CZ` for CD) and `FSimGate(theta, 0)` $\to$ **2 `CZ`**. `weber` (`SqrtIswapTargetGateset`) compiles `FSimGate(theta, phi)` $\to$ **3 `ISWAP**0.5`**.

### 2.4 Bridge-Aware Max-$k$-Cut Stratified Clustered-$W$ Prep & Inter-Before-Intra 2D-Grid Mixer

**Audit Finding Addressed (`docs/audit_phase1.md` §2b):** Blind round-robin stratification by $r_i$ plus intra-before-inter ring mixing caused an exact symmetry obstruction (`P(x*) = 0.000` at $p=1,2$ on same-bucket interior Trap 1 and same-bucket Trap 2) because intra-bucket XY exchanges preserve per-bucket excitation counts on $|W_{|B_b|}\rangle$. We eliminate both failure modes structurally:

1. **Bridge-Aware Max-$k$-Cut Bucket Partitioning:** Partition the $M$ passages into $k$ disjoint balanced buckets $B_0, \dots, B_{k-1}$ ($m_b \in \{\lfloor M/k \rfloor, \lceil M/k \rceil\}$) using deterministic greedy + 1-swap **Max-$k$-Cut** maximizing cross-bucket positive synergy:
   $$\max_{b: [M] \to [k]} \sum_{i < j} \left(\lambda_{\text{syn}} B_{ij} + \sum_{\ell: (i,j,\ell)\in\mathcal{T}} \lambda_3 T_{ij\ell}\right)\,\mathbb{I}[b(i) \neq b(j)],$$
   tie-broken by snake-draft relevance $r_i$. This actively places bridge-linked and 3-hop-linked passages into **distinct buckets**.
2. **2D-Grid Co-Embedded Tile Placement (`willow_pink` / `weber`):**
   * Extract a compact connected $M$-qubit patch $G_{\text{2D}}$ from `device.metadata.nx_graph` and partition it into $k$ contiguous connected grid tiles $T_0, \dots, T_{k-1}$ of sizes $m_0, \dots, m_{k-1}$.
   * Map logical buckets $B_b \to T_b$ and permute passages *within* each tile via greedy local swap refinement to **maximize total $|J_{ij}^{\text{eff}}|$ lying directly on physical 2D grid couplers** (placing strongly coupled bridge pairs physically adjacent across tile boundaries!).
3. **Exact Nearest-Neighbor Spanning-Tree $W$-State Circuit (per tile $T_b$):**
   * Build a BFS spanning tree on physical 2D edges of $T_b$ from root $u_0$, emit `cirq.X(u_0)`, and for each BFS child $c$ of $u$ emit `cirq.FSimGate(arccos(sqrt((W_rem - s(c))/W_rem)), 0.0).on(u, c)` followed by `cirq.rz(+pi/2).on(c)` (`err <= 5.1e-16`, exact $M-k$ nearest-neighbor `FSim` = $2(M-k)$ `CZ`, **0 SWAPs**, **0 ancillas**).
4. **Strictly 2D-Grid Nearest-Neighbor Inter-Before-Intra Mixer (`0` Mixer SWAPs!):**
   * Partition the physical 2D grid couplers of $G_{\text{2D}}$ into **inter-bucket edges $E_{\text{inter}}^{\text{2D}}$** and **intra-bucket edges $E_{\text{intra}}^{\text{2D}}$**, edge-coloring each set independently and ALWAYS applying **all `inter` color layers strictly BEFORE `intra` color layers** in every layer $\ell$.
   * Optionally append at most $L_{\text{long}} \le k$ non-adjacent high-synergy bridge `ZZPowGate` / `FSimGate` edges (routed via `cirq.RouteCQC`) ONLY if critical bridge pairs could not fit on a 2D coupler; report both 0-SWAP 2D-native and $+k$-long-bridge `CZ` budgets explicitly.
   * **Verified Fix on Adversarial Same-Bucket Trap 2 ($M=12, k=3$):** Even when all 3 gold passages are adversarially forced into ONE bucket, our upgraded **Cost-Before-Mixer + Unfolded $5p$ CD + Inter-Before-Intra 2D Grid Mixer + CVaR$_{0.20}$** lifts Trap 2 optimal hit probability from **`0.0000` $\to$ `0.0400` at $p=2$ (`TTS_99 = 113`) and `0.0782` at $p=3$ (`TTS_99 = 57`)**, while bridge-aware cross-bucket placement achieves **`P(x*) = 0.1172` at $p=2$ (`TTS_99 = 37`)** — hitting exact $x^*$ with $>99.9999\%$ probability in $S = 1024$ raw shots!

---

## 3. Frozen Package & Module API Layout

### 3.1 Repository Tree & Global Engineering Rules

```text
/Volumes/SSD2/quantum-computing-retrieval/
├── pyproject.toml
├── docs/
│   ├── literature_survey.md
│   ├── novelty_candidates.md
│   ├── env_capabilities.md
│   ├── qbridge_spec.md
│   └── audit_phase1.md
├── src/
│   └── qbridge/
│       ├── __init__.py
│       ├── hamiltonian.py
│       ├── chiral_walk.py
│       ├── circuits.py
│       ├── subspace_sim.py
│       ├── qvm_runner.py
│       └── baselines.py
├── scripts/
│   ├── env_smoke_check.py
│   ├── run_exp1_traps.py
│   ├── run_exp2_qvm_willow.py
│   ├── run_exp3_multihop_ir.py
│   └── run_exp4_scaling.py
├── tests/
│   ├── test_identities.py
│   ├── test_subspace_agreement.py
│   ├── test_chiral_walk.py
│   └── test_baselines.py
└── results/
```

**Mandatory Host & Coding Rules (from `docs/env_capabilities.md` & global rules):**
* **Zero Code Comments:** No `#` comments, inline explanations, section banners, or docstrings in any `.py` source file. Use explicit dataclasses, type annotations, and self-documenting names.
* **Python & Storage Pin:** Python `3.12` via `uv` venv at `/Volumes/SSD2/quantum-computing-retrieval/.venv`; all caches (`UV_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TMPDIR`) strictly under `/Volumes/SSD2/.cache/` and `/Volumes/SSD2/.tmp`.
* **macOS M4 Max Safety:** Enforce `GLOBAL_CONCURRENCY <= 2`, `nice -n 10` for sweeps, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, and `qsimcirq.QSimOptions(cpu_threads=4)`.

---

### 3.2 Module 1: `src/qbridge/hamiltonian.py`

```python
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

@dataclass(frozen=True)
class MHMFInstance:
    instance_id: str
    num_candidates: int
    budget_k: int
    relevance: np.ndarray
    bridge_synergy: np.ndarray
    redundancy: np.ndarray
    facet_sets: tuple[tuple[int, ...], ...] = ()
    facet_weights: tuple[float, ...] = ()
    triples: tuple[tuple[int, int, int, float], ...] = ()
    lambda_syn: float = 1.0
    lambda_red: float = 1.0
    lambda_cov: float = 0.0
    lambda_3: float = 1.0
    gold_indices: tuple[int, ...] = ()

@dataclass(frozen=True)
class FoldedHamiltonian:
    num_qubits: int
    budget_k: int
    r_eff: np.ndarray
    j_eff_edges: tuple[tuple[int, int, float], ...]
    triples_zzz: tuple[tuple[int, int, int, float], ...]
    g1_unfolded: np.ndarray
    g2_unfolded: np.ndarray
    g3_unfolded: np.ndarray
    energy_scale: float
    constant_offset: float
```

**Required Functions & Exact Contracts:**
* `evaluate_objective(instance: MHMFInstance, bitstring: Sequence[int] | np.ndarray) -> float`  
  Computes exact $F(x)$ including all linear, quadratic, coverage, and 3-body terms.
* `evaluate_batch_objectives(instance: MHMFInstance, bitstrings: np.ndarray) -> np.ndarray`  
  Vectorized evaluation over `(N_shots, M)` uint8 arrays in microseconds.
* `build_folded_hamiltonian(instance: MHMFInstance, max_degree: int = 6, normalize: bool = True) -> FoldedHamiltonian`  
  Expands facet coverage clauses (capping each clause to top-3 passages if $|S_c| > 3$ so zero ancillas are needed), prunes $E_{\text{IR}}$ to top-$\Delta$ strongest $|J_{ij}|$ edges per node (preserving symmetry and all triple triangle edges!), stores **unfolded** mean-field CD drivers (`g1_unfolded`, `g2_unfolded`, `g3_unfolded`), applies the exact Section 2.2 3-body folding shifts (`r_eff`, `j_eff_edges`), and computes `energy_scale`.
* `to_penalty_qubo(instance: MHMFInstance, penalty_multiplier: float = 1.25) -> tuple[np.ndarray, float]`  
  Builds the standard fair symmetric QUBO matrix $Q \in \mathbb{R}^{M \times M}$ minimizing $-F_{\text{quad}}(x) + P(\sum_i x_i - k)^2$, where $P_{\text{crit}} = \max_i(|r_i| + \sum_{j \neq i} |J_{ij}|)$ and $P = \text{penalty\_multiplier} \cdot P_{\text{crit}}$ (also returns $P$). When `triples` are non-empty, `to_quadratized_qubo(instance, penalty_multiplier)` uses the exact **Freedman–Drineas (2005)** zero-penalty-inflation gadget $\min_{z\in\{0,1\}} -T z(x_i + x_j + x_\ell - 2)$ for all attractive 3-hop terms $T > 0$ (and Rosenberg fallback only if any repulsive $T < 0$ exists) so classical SA/Tabu baselines are 100% un-handicapped!
* `make_bridge_trap_2hop(num_candidates: int, budget_k: int, seed: int, barrier_strength: float = 1.0) -> MHMFInstance`  
  Deterministic generator for Trap 1 (surface distractors dominate $r_i$, true 2-hop chain wins via $B_{ab}$).
* `make_synergy_cliff_3hop(num_candidates: int, budget_k: int, seed: int, cliff_strength: float = 1.0) -> MHMFInstance`  
  Deterministic generator for Trap 2 (3-hop chain wins via $T_{abc}$ while every 1-swap and 2-swap from Top-$k$ distractors strictly lowers $F(x)$).
* `make_random_frustrated_instance(num_candidates: int, budget_k: int, degree: int, frustration_ratio: float, num_triples: int, seed: int) -> MHMFInstance`  
  Sparse signed spin-glass + 3-body benchmark generator for scaling sweeps (Exp 4).

---

### 3.3 Module 2: `src/qbridge/chiral_walk.py`

```python
@dataclass(frozen=True)
class PassageRecord:
    passage_id: str
    title: str
    text: str
    entities: tuple[str, ...]
    embedding: np.ndarray | None = None
    is_gold: bool = False

@dataclass(frozen=True)
class ChiralWalkConfig:
    evolution_times: tuple[float, ...] = (0.6, 1.2, 1.8)
    peierls_flux: float = 1.5707963267948966
    hub_penalty_kappa: float = 0.35
    relevance_potential_mu: float = 1.0
    max_degree: int = 6
    lambda_syn: float = 1.2
    lambda_red: float = 0.8
    lambda_int: float = 0.25
    lambda_3: float = 0.9
    max_triples: int = 8

@dataclass(frozen=True)
class ChiralWalkResult:
    chiral_passage_scores: np.ndarray
    bridge_synergy_matrix: np.ndarray
    redundancy_matrix: np.ndarray
    interference_matrix: np.ndarray
    triples: tuple[tuple[int, int, int, float], ...]
    bipartite_node_count: int
    runtime_ms: float
```

**Exact Stage-2 Algorithmic Contract (Purely Classical, $O(M|E_{\text{bip}}|\|H\|T)$ ~10–100 ms pairwise / $< 3\text{ ms}$ single-vector, Zero QRAM):**
1. **Entity & Bipartite Graph Construction:** Extract normalized named entities / Wikipedia titles / noun phrases per passage (using lightweight regex + title-match + IDF weighting so it runs deterministically with zero external LLM calls). Build $G_{\text{bip}} = (V_D \cup V_E, E_{\text{bip}})$ with $|V_D| = M$ passage nodes and $|V_E| \le 4M$ entity nodes (pruning stopwords / degree-1 dangling entities).
2. **Peierls Magnetic-Flux Chiral CTQW Hamiltonian ($H_{\text{bip}}^{\text{chiral}} \in \mathbb{C}^{|V| \times |V|}$):**
   * On-site potentials: $\epsilon_d = -\mu r_d^{\text{base}}$ for passages; hub-suppressing barrier $\epsilon_e = +\kappa \log(1 + \deg(e))$ for entities (preventing generic entities from trapping amplitude).
   * Directional edge phase $\varphi_{d,e}$: orient passage-to-entity edges by query-relevance gradient: if entity $e$ connects high-relevance anchor $d_a$ to lower-relevance target $d_b$ ($r_a > r_b$), assign outgoing phase $+\varphi_0 / 2$ on $(d_a, e)$ and incoming phase $+\varphi_0 / 2$ on $(e, d_b)$ (yielding net gauge-invariant Peierls flux $\Phi_\square \approx \pi/2$ around passage–entity–passage diamonds, breaking time-reversal symmetry and suppressing hub back-scattering; Frigerio & Paris, *Linear Algebra Appl.* 673, 28–45, 2023).
   * Single-query evolution $|\psi(t)\rangle = \exp(-i H_{\text{bip}}^{\text{chiral}} t)|\psi_q(0)\rangle$ uses `scipy.sparse.linalg.expm_multiply` ($O(|E_{\text{bip}}|\cdot\|H\|t) \approx 2.8\text{ ms}$). For the full pairwise bridge matrix $B_{ij}^{\text{chiral}} = \max_{t \in \mathcal{T}} \big( |\langle d_j | e^{-i H t} | d_i \rangle|^2 + |\langle d_i | e^{-i H t} | d_j \rangle|^2 \big)$, either propagate $M$ basis vectors ($O(M|E_{\text{bip}}|\|H\|T)$) or perform one Hermitian eigendecomposition `scipy.linalg.eigh` ($O(V^3)$, fast for $V \le 500$).
   * **Ablation Switch:** Setting `peierls_flux = 0.0` produces exact **Undirected CTQW**; a companion function `run_personalized_pagerank(...)` runs standard HippoRAG-style damped Personalized PageRank on the *exact same* bipartite graph for apples-to-apples Stage-2 ablation!
3. **Complex Density-Matrix Interference Scoring:**
   * Construct query facet projectors $\rho_q = \sum_f w_f |\psi_{q,f}\rangle\langle\psi_{q,f}|$ from query sub-clauses/key-entity embeddings and complex passage states $|\phi_i\rangle = \mathbf{e}_i \odot \exp(i \boldsymbol{\theta}_i)$ (where phase $\theta_{i}$ encodes query-overlap vs. bridge-novelty polarity).
   * Compute redundancy $R_{ij} = |\langle \phi_i | \phi_j \rangle|^2$ and cross-facet interference $I_{ij} = \operatorname{Re}(\langle\phi_i|\rho_q|\phi_j\rangle\langle\phi_j|\phi_i\rangle)$.
   * Detect closed 3-hop chains $(i, j, \ell)$ where $d_i$ connects to $d_j$ via bridge entity $e_1$ and $d_j$ connects to $d_\ell$ via a *distinct* bridge entity $e_2 \neq e_1$, assigning $T_{ij\ell} = \sqrt{B_{ij}^{\text{chiral}} B_{j\ell}^{\text{chiral}}} \cdot (1 - R_{i\ell})$.
4. **Factory Function:** `build_mhmf_from_passages(query: str, passages: Sequence[PassageRecord], budget_k: int, config: ChiralWalkConfig, base_scores: np.ndarray) -> tuple[MHMFInstance, ChiralWalkResult]`.

---

### 3.4 Module 3: `src/qbridge/circuits.py`

```python
@dataclass(frozen=True)
class QBridgeCircuitSpec:
    num_qubits: int
    budget_k: int
    p_layers: int
    buckets: tuple[tuple[int, ...], ...]
    inter_edge_colors: tuple[tuple[tuple[int, int], ...], ...]
    intra_edge_colors: tuple[tuple[tuple[int, int], ...], ...]
    long_range_cost_edges: tuple[tuple[int, int], ...] = ()
    use_chiral_cd: bool = True
    use_stratified_w: bool = True
    include_triples: bool = True
    param_mode: str = "5p"

@dataclass(frozen=True)
class OptimizationResult:
    best_params: np.ndarray
    best_train_score: float
    best_expected_objective: float
    best_cvar_objective: float
    num_evaluations: int
    history: tuple[float, ...]
    mode: str
```

**Required Circuit Builders (All Returning `cirq.Circuit`):**
1. `partition_bridge_aware_buckets(instance: MHMFInstance) -> tuple[tuple[int, ...], ...]`  
   Greedy + 1-swap Max-$k$-Cut balanced partition maximizing cross-bucket positive synergy $B_{ij}$ and 3-hop triples $T_{ij\ell}$ (tie-broken by snake-draft relevance $r_i$). Also exposes `partition_adversarial_same_bucket(instance)` for Exp 1 stress testing!
2. `build_2d_grid_mixer_coloring(grid_edges: Sequence[tuple[int, int]], buckets: Sequence[Sequence[int]], add_kk_quotient: bool = False) -> tuple[tuple[tuple[tuple[int, int], ...], ...], tuple[tuple[tuple[int, int], ...], ...]]`  
   Splits 2D grid couplers into `inter_edge_colors` and `intra_edge_colors` (always emitted **inter-before-intra**!). In noiseless subspace mode (no 2D constraint), optionally appends compact $K_k$ quotient inter-bucket edges.
3. `build_stratified_w_prep_circuit(qubits: Sequence[cirq.Qid], buckets: Sequence[Sequence[int]], bucket_trees: Sequence[Mapping[int, Sequence[int]]] | None = None) -> cirq.Circuit`  
   Exact Section 2.4 Spanning-Tree `FSim` + single `Rz(+pi/2)` state preparation ($M-k$ nearest-neighbor 2Q gates, 0 SWAPs, 0 ancillas).
4. `build_full_dicke_prep_circuit(qubits: Sequence[cirq.Qid], budget_k: int) -> cirq.Circuit`  
   Exact Bärtschi & Eidenbenz (2019) deterministic $|D_M^k\rangle$ circuit (SCS gates, 0 ancillas) for ablation baseline.
5. `build_qbridge_circuit(folded: FoldedHamiltonian, qubits: Sequence[cirq.Qid], params: np.ndarray, spec: QBridgeCircuitSpec, bucket_trees: Sequence[Mapping[int, Sequence[int]]] | None = None, measure: bool = False) -> cirq.Circuit`  
   * Supports all constrained variants via flags (`use_stratified_w`, `use_chiral_cd`, `param_mode in {"3p", "4p", "5p"}`):
     * **Full `Q-BRIDGE`:** `use_stratified_w=True, use_chiral_cd=True, param_mode="5p"` (or `"4p"` if no triples)
     * **Ablation 1 (Linear-$r$ CD):** `param_mode="3p"`
     * **Ablation 2 (Stratified-$W$ XY-QAOA, no CD):** `use_stratified_w=True, use_chiral_cd=False`
     * **Ablation 3 (Full-Dicke Unfused XY-QAOA):** `use_stratified_w=False, use_chiral_cd=False`
   * **Mandatory Layer Order:** Emits virtual `Rz(+gamma * r_eff)` + 4-CNOT `Rz(+gamma * T_ijl / 4)` 3-hop phase gadgets **BEFORE** the fused `FSimGate` layers (`inter_edge_colors` first, then `intra_edge_colors`), followed by any `long_range_cost_edges` `ZZPowGate`.
6. `build_penalty_qubo_x_qaoa_circuit(qubo_matrix: np.ndarray, qubits: Sequence[cirq.Qid], params: np.ndarray, p_layers: int, measure: bool = False) -> cirq.Circuit`  
   Standard literature baseline: $H^{\otimes M}$ initialization + $p$ layers of $\exp(-i\gamma_\ell H_{\text{QUBO}})$ (`cirq.rz` + `cirq.ZZPowGate`) + standard transverse-field mixer $\prod_i R_x(2\beta_\ell)$.

**Exact Parameter Optimization Contract (Zero Barren Plateaus, CVaR Tail Focus, Fast Runtime):**
* `initial_adiabatic_cd_params(p_layers: int, param_mode: str = "5p") -> np.ndarray`  
  Smooth physical ramp: $\gamma_\ell = 1.0 \cdot \frac{\ell + 0.5}{p}$, $\beta_\ell = 0.6 \cdot \left(1 - \frac{\ell + 0.5}{p}\right)$, $\alpha_{1,\ell} = 0.15 \sin(\pi\frac{\ell+0.5}{p})$, $\alpha_{2,\ell} = 0.40 \sin(\pi\frac{\ell+0.5}{p})$, $\alpha_{3,\ell} = 0.50 \sin(\pi\frac{\ell+0.5}{p})$ ($4p$ or $5p$ scalars total, independent of $M$!).
* `optimize_qbridge_parameters(instance: MHMFInstance, folded: FoldedHamiltonian, spec: QBridgeCircuitSpec, objective_mode: str = "cvar", cvar_alpha: float = 0.20, num_restarts: int = 4, maxiter: int = 180, seed: int = 0) -> OptimizationResult`  
  Optimizes exact `DickeSubspaceSimulator` distribution using **CVaR$_\alpha$ ($\alpha = 0.20$)** (Barkoutsos et al., *Quantum* 2020) or `"mean"` with 4 deterministic warm starts via COBYLA/Powell, logging BOTH `best_expected_objective` and `best_cvar_objective`.
* `run_dicke_falqon_schedule(instance: MHMFInstance, folded: FoldedHamiltonian, spec: QBridgeCircuitSpec, num_layers: int, dt: float = 0.12) -> OptimizationResult`  
  Completely **optimizer-free** feedback control baseline computing $\beta_{\ell+1} = -\langle \psi_\ell | i[H_{XY}, H_C] | \psi_\ell \rangle$ layer by layer.

---

### 3.5 Module 4: `src/qbridge/subspace_sim.py`

```python
class DickeSubspaceSimulator:
    def __init__(self, num_qubits: int, budget_k: int) -> None: ...
    @property
    def dim(self) -> int: ...
    def initial_stratified_w_state(self, buckets: Sequence[Sequence[int]]) -> np.ndarray: ...
    def initial_uniform_dicke_state(self) -> np.ndarray: ...
    def simulate_qbridge(self, folded: FoldedHamiltonian, params: np.ndarray, spec: QBridgeCircuitSpec) -> np.ndarray: ...
    def expected_objective(self, state: np.ndarray, energies: np.ndarray) -> float: ...
    def cvar_objective(self, state: np.ndarray, energies: np.ndarray, alpha: float = 0.20) -> float: ...
    def sample_bitstrings(self, state: np.ndarray, num_shots: int, seed: int) -> np.ndarray: ...
    def distribution_metrics(self, state: np.ndarray, instance: MHMFInstance, optimal_value: float, optimal_mask: int | None = None) -> dict[str, float]: ...
```

**Exact Vectorization & Verification Contract:**
* Precomputes the $D = \binom{M}{k}$ integer bitmasks (`np.uint64`) and `mask_to_idx` once per `(M, k)`.
* Precomputes `(idx_01, idx_10, idx_11)` pair index arrays ONCE per graph so repeated evaluations during optimization run as pure NumPy SIMD operations.
* Applies the **exact same Cost-Before-Mixer gate ordering** (`Rz` $\to$ 3-body `ZZZ` $\to$ `inter_edge_colors` `FSim`+chiral `Rz` $\to$ `intra_edge_colors` `FSim`+chiral `Rz` $\to$ `long_range_cost_edges`) as `circuits.py`.
* **Mandatory Unit Test:** `tests/test_subspace_agreement.py` verifies `abs(abs(np.vdot(psi_sub, psi_qsim_proj)) - 1.0) < 1e-12` for $M \in \{6, 8, 12, 16\}$ across both 2-body and 3-body instances!

---

### 3.6 Module 5: `src/qbridge/qvm_runner.py`

```python
@dataclass(frozen=True)
class QVMRunConfig:
    backend: str = "qsim_noiseless"
    processor_id: str = "willow_pink"
    num_shots: int = 1024
    cpu_threads: int = 4
    seed: int = 42
    compile_to_device: bool = True

@dataclass(frozen=True)
class QVMRunResult:
    backend: str
    processor_id: str
    target_gateset_name: str
    num_qubits: int
    compiled_two_qubit_gates: int
    compiled_single_qubit_gates: int
    compiled_depth: int
    projected_continuous_fsim_gates: int
    routed_swap_count: int
    total_shots: int
    valid_shots: int
    postselection_survival_rate: float
    raw_mean_objective: float
    raw_approx_ratio: float
    postselected_mean_objective: float
    postselected_approx_ratio: float
    best_of_shots_objective: float
    best_of_shots_approx_ratio: float
    best_of_shots_bitstring: tuple[int, ...]
    optimal_hit_probability: float
    tts_99_shots: float
    runtime_seconds: float
```

**Exact Live-Verified `cirq-google 1.8.0` Hardware-Twin Contract (Grounded in `#13` & `#14`):**
1. **Supported Backends & Mandatory Gateset Mapping (CRITICAL!):**
   * `"qsim_noiseless"`: `qsimcirq.QSimSimulator(qsim_options=qsimcirq.QSimOptions(cpu_threads=config.cpu_threads))`.
   * `"qvm_noisy"` on **`willow_pink`** (105Q, 182 couplers): MUST compile with **`cirq_google.GoogleCZTargetGateset()`** (`CZ` is the ONLY supported 2Q gate; arbitrary `FSimGate` is rejected by `validate_circuit()`; median parallel `CZ` Pauli err `0.344%`, 1Q `0.0405%`, `T1 = 70.18 us`, readout `p(1|0) = 0.372%`, `p(0|1) = 1.062%`).
   * `"qvm_noisy"` on **`weber`** (53Q, 86 couplers): MUST compile with **`cirq.SqrtIswapTargetGateset()`** (`3 ISWAP**0.5`/`FSim`, median Pauli err `2.116%`, `T1 = 15.25 us`, readout `p(1|0) = 0.880%`, `p(0|1) = 5.120%`). **NEVER compile `weber` to `CZ`** because `NoiseModelFromGoogleNoiseProperties` injects **ZERO** 2Q error on `CZ` for `weber` (`noise_injection_2q={'CZ': False, 'ISWAP**0.5': True, 'SYC': True}`)!
   * Every compiled circuit MUST pass `proc.get_device().validate_circuit(compiled)` before sampling!
2. **2D-Grid Co-Designed Layout & Routing:**
   * `place_bridge_aware_2d_grid(device: cirq_google.GridDevice, instance: MHMFInstance, buckets: Sequence[Sequence[int]]) -> tuple[list[cirq.GridQubit], list[dict[int, list[int]]], list[tuple[int, int]]]`  
     Extracts a compact connected $M$-qubit patch from `device.metadata.nx_graph`, tiles it into $k$ contiguous connected grid patches, permutes passages within tiles to maximize adjacent 2D coupler weight $|J_{ij}^{\text{eff}}|$, and returns `(grid_qubits, intra_tile_bfs_trees, physical_2d_edges)` so Stratified-$W$ prep AND the entire 2D mixer incur **ZERO routing SWAPs**.
   * `compile_for_google_processor(circuit: cirq.Circuit, processor_id: str) -> tuple[cirq.Circuit, int]`  
     Routes any non-adjacent gates (`long_range_cost_edges`, `ZZZ` triples, or Penalty-QUBO all-to-all pairs) via `cirq.RouteCQC(device.metadata.nx_graph)` (recording exact `routed_swap_count`), compiles via `cirq.optimize_for_target_gateset` into the mandatory processor gateset above, validates via `device.validate_circuit(compiled)`, and logs BOTH actual compiled 2Q gates (`CZ` or `ISWAP**0.5`) AND projected continuous-`fSim` gate counts using real `routed_swap_count`.
3. **Strict Un-Cheatable Metric Computation (ZERO Classical Post-Polishing!):**
   * Raw bitstrings `(S, M)` are evaluated strictly as sampled:
     * `postselection_survival_rate = valid_shots / total_shots`;
     * `raw_mean_objective`: mean over ALL $S$ shots, scoring infeasible $|x| \neq k$ shots as `0.0` (violating context budget);
     * `postselected_mean_objective`: mean of `F(x)` strictly over valid $|x| = k$ shots;
     * `best_of_shots_objective`: maximum `F(x)` strictly among valid $|x| = k$ shots actually sampled — **NEVER apply classical repair or greedy polishing!**
     * `tts_99_shots`: $\lceil \ln(0.01) / \ln(1 - P(x^*)) \rceil$ if $P(x^*) > 0$ else `float("inf")`.

---

### 3.7 Module 6: `src/qbridge/baselines.py`

```python
@dataclass(frozen=True)
class SolverResult:
    solver_name: str
    selected_bitstring: tuple[int, ...]
    objective_value: float
    approx_ratio: float
    is_optimal: bool
    wall_time_ms: float
    evaluations_or_reads: int
```

**Six Un-Handicapped Classical Baselines (Identical `MHMFInstance` Interface):**
1. `solve_topk(instance: MHMFInstance) -> SolverResult` — Pure pointwise relevance Top-$k$ (BM25 / Dense / Cross-Encoder baseline).
2. `solve_greedy_mmr(instance: MHMFInstance) -> SolverResult` — Exact sequential greedy maximization of marginal gain $\Delta F(i \mid S_t) = F(S_t \cup \{i\}) - F(S_t)$ at each step $t = 1 \dots k$ (even stronger than cosine-only MMR because it sees the exact $B_{ij}, R_{ij}, T_{ij\ell}$ marginal gains!).
3. `solve_1swap_local_search(instance: MHMFInstance, num_restarts: int = 10, seed: int = 0) -> SolverResult` — Best-improvement 1-swap hill climbing initialized from Top-$k$, MMR, and $8$ random $|x|=k$ subsets (explicitly testing Trap 2's 1-swap barrier!).
4. `solve_simulated_annealing(instance: MHMFInstance, num_reads: int = 256, num_sweeps: int = 1000, seed: int = 0) -> SolverResult` — Fair `dwave.samplers.SimulatedAnnealingSampler` on `to_quadratized_qubo(instance)` (plus a native cardinality-preserving **swap-move SA** `solve_swap_simulated_annealing` so SA is NOT handicapped by penalty QUBOs!).
5. `solve_tabu_search(instance: MHMFInstance, num_reads: int = 64, tenure: int | None = None, seed: int = 0) -> SolverResult` — Fair `dwave.samplers.TabuSampler` on `to_quadratized_qubo(instance)`.
6. `solve_exact_cpsat(instance: MHMFInstance, time_limit_sec: float = 30.0) -> SolverResult` — Exact global optimum via `ortools.sat.python.cp_model` (scales real weights by $10^5$ to exact integer CP-SAT variables, adds exact `y_ij == x_i AND x_j` and `z_ijl == x_i AND x_j AND x_l` indicator constraints and exact `sum(x_i) == k`!). Companion `solve_exact_bruteforce(instance)` cross-checks CP-SAT for all $M \le 22$.

---

## 4. Frozen 4-Experiment Falsifiable Verification Protocol

Every experiment script writes structured JSON + CSV outputs under `/Volumes/SSD2/quantum-computing-retrieval/results/` with fixed deterministic random seeds so every number is 100% reproducible and auditable by `@verifier`.

### Experiment 1: Algebraic Identity Proofs & Synthetic Bridge/Synergy-Cliff Traps (`scripts/run_exp1_traps.py`)
* **Part 1A (Exact Math Proofs — Automated Pytest Gate):**
  * Verify `Rz(+gamma*r)` sign (`err < 1e-14`), Chiral `fSim` Fusion Theorem (`err < 1e-14`), 3-body algebraic folding + 4-CNOT gadget (`err < 1e-14`), Freedman–Drineas attractive-cubic identity (`err = 0.0`), Spanning-Tree $W_m$ prep for $m \in \{2,3,4,5,6\}$ (`err < 1e-14`), $p=1$ inter-before-intra same-bucket reachability ($P > 0$), and `DickeSubspaceSimulator` vs. `qsimcirq` statevector agreement (`err < 1e-12` at $M \in \{8, 12, 16\}$).
* **Part 1B (Controlled Trap Benchmarks — BOTH Bridge-Aware & Adversarial Same-Bucket!):**
  * Scales: $(M, k) \in \{(8, 2), (12, 3), (16, 4), (20, 4)\}$, 30 seeded instances each of **Trap 1 (2-Hop Bridge-Synergy)** and **Trap 2 (3-Hop Synergy-Cliff)**, testing BOTH **Bridge-Aware Max-$k$-Cut buckets** AND **Adversarial Same-Bucket placement**!
  * Methods compared: Top-$k$, Greedy MMR, 1-Swap Local Search (from Top-$k$ and 10 random restarts), Swap-SA, Penalty-SA (Freedman–Drineas), Tabu (`dwave-samplers`), Penalty-QUBO X-QAOA ($p=2$), Full-Dicke Unfused XY-QAOA ($p=2$), Stratified-$W$ XY-QAOA ($\alpha=0, p=2$), Linear-$r$ CD ($3p$), **`Q-BRIDGE` ($4p/5p$ dressed CD + CVaR$_{0.20}$, $p=1,2,3$ + Dicke-FALQON)**, and Exact CP-SAT Oracle.
  * **Falsification Criteria:**
    1. Top-$k$ and Greedy MMR collapse to **$< 5\%$ optimal-set EM** on Traps 1 & 2, and Top-$k$-seeded 1-Swap collapses on Trap 2.
    2. `Q-BRIDGE` ($p=2$, raw $S=1024$ shots, zero post-polishing) achieves **$> 95\%$ best-of-$S$ optimal hit rate** on Trap 1 & Trap 2 (with strictly positive $P(x^*) \ge 0.03$ even under adversarial same-bucket Trap 2!), positive ablation lift from dressed $(r, J, T)$ CD ($4p/5p$) over both `no-CD` ($\alpha = 0$) and linear-$r$ CD ($3p$) at $p \in \{1, 2\}$, and strictly higher approximation ratio than Penalty-QUBO X-QAOA and Full-Dicke XY-QAOA **at equal 2Q gate budget / noisy QVM** (explicitly noting noiseless equal-$p$ results alongside equal-2Q-gate results!).

### Experiment 2: Google QVM Noisy Hardware-Twin Benchmark & 105Q Willow Compilation Scaling (`scripts/run_exp2_qvm_willow.py`)
* **Part 2A (Live Noisy QVM Execution — `willow_pink` `CZ` vs. `weber` `SqrtIswap`):**
  * Scales: $(M, k) \in \{(8, 2), (12, 3), (16, 4)\}$ (plus $M=20, k=4$ if single-circuit QVM runtime $< 15\text{ s}$ on M4 Max), $p = 2$, $S = 1024$ shots, 10 diverse Trap 1/Trap 2/Real-IR instances per scale.
  * Compare compiled on real `willow_pink` (`GoogleCZTargetGateset`) and `weber` (`SqrtIswapTargetGateset` — NEVER `CZ`!) 2D grid topologies:
    1. **2D Co-Designed `Q-BRIDGE`** (Bridge-Aware Max-$k$-Cut grid tiles + Inter-Before-Intra 2D mixer + Chiral `fSim` Fusion + free $|x|=k$ post-selection),
    2. **Full-Dicke Unfused XY-QAOA**,
    3. **Penalty-QUBO X-QAOA** (Harrigan SWAP-routed).
  * Record exact compiled 2Q gate count (`CZ` on `willow_pink`, `ISWAP**0.5` on `weber`), circuit depth, `RouteCQC` SWAP count, raw feasible shot fraction $P(|x|=k)$, raw approximation ratio $\rho_{\text{raw}}$, post-selected approximation ratio $\rho_{|x|=k}$ (quantifying the exact **free error-mitigation lift**!), and optimal hit rate $P(x^*)$.
* **Part 2B (105-Qubit `willow_pink` Compilation Scaling — Already Verified Live!):**
  * Compile full 2D-grid circuits directly onto the real 105-qubit `willow_pink` `GridDevice` (`validate_circuit` PASSED) for $(M, k, p) \in \{(12,3,2), (16,4,2), (20,4,2), (24,5,3), (50,8,3), (100,10,3)\}$ comparing 0-SWAP 2D `Q-BRIDGE` (`204 CZ` at $M=20$, `822 CZ` at $M=50$), `Q-BRIDGE` + $k$ `RouteCQC` long bridges (`504 CZ` at $M=20$, `2,192 CZ` at $M=50$), Full-Dicke XY-QAOA, and Harrigan Penalty-QUBO (`1,140 CZ` at $M=20$, `11,025 CZ` at $M=50$) — reporting BOTH actual compiled `CZ` counts + calibration fidelity (`0.344%`) AND projected continuous-`fSim` numbers (`0.14%`) with real `RouteCQC` SWAPs.
* **Falsification Criteria:** Under real `willow_pink` QVM noise at $M \in \{12, 16\}$, post-selected `Q-BRIDGE` must beat Penalty-QUBO X-QAOA by **$> 15$ percentage points** in approximation ratio, achieve **$> 2\times$ fewer compiled `CZ` gates**, and demonstrate strictly positive error-mitigation lift ($\rho_{|x|=k} > \rho_{\text{raw}}$) with $> 50\%$ shot survival.

### Experiment 3: Real Multi-Hop IR Benchmark on HotpotQA / MuSiQue / 2WikiMultiHopQA (`scripts/run_exp3_multihop_ir.py`)
* **Data Pipeline (100% Ungated Local Execution):** Load the pre-built deterministic JSONL datasets from `/Volumes/SSD2/quantum-computing-retrieval/data/` (`hotpotqa_bridge_200.jsonl` + `musique_multihop_150.jsonl` / 2–3 hop queries prepared by `infra-probe`) and local cached embeddings under `/Volumes/SSD2/.cache/huggingface` (`nice -n 10`, single-worker when `minsync` is idle). Build realistic $M \in \{10, 16\}$ candidate pools combining gold supporting passages + hard BM25/Dense distractors.
* **Two Cleanly Isolated Ablations:**
  * **Ablation 3A (Stage-2 Bridge Discovery):** Compare **Chiral CTQW ($\varphi = \pi/2$)** vs. **Undirected CTQW ($\varphi = 0$)** vs. **Personalized PageRank (HippoRAG-style)** vs. **BM25** vs. **Dense Bi-Encoder** on hidden-bridge-passage Mean Reciprocal Rank (MRR) and Recall@$k$, plus a controlled **Hub-Injection Stress Test** (adding high-degree generic entities).
  * **Ablation 3B (Stage-3 Global Set Selection on Identical $H_C$):** Compare **`Q-BRIDGE` (exact + noisy `willow_pink` QVM)** vs. Top-$k$, Greedy MMR, 1-Swap Local Search, Swap-SA, Tabu, Penalty-QUBO X-QAOA, and Exact CP-SAT on **Supporting-Fact Exact Match (SF-EM)**, **Evidence Recall@$k$**, and **Objective Ratio $\rho$**.
* **Falsification Criteria:** (a) Chiral CTQW improves or matches undirected CTQW & PPR on bridge recall under hub injection; (b) `Q-BRIDGE` achieves statistically significant SF-EM gain over Dense Top-$k$ and Greedy MMR ($p < 0.01$, paired bootstrap) and tracks Exact CP-SAT within $97\%$ SF-EM using raw un-polished quantum samples ($S=1024$).

### Experiment 4: Exact Dicke-Subspace Scaling & Honest Classical-Solver Crossover (`scripts/run_exp4_scaling.py`)
* **Scales:** Frustrated 2-body + 3-body `MHMF-ES` instances across $(M, k) \in \{(12, 3), (16, 4), (20, 4), (24, 5), (28, 5)\}$ ($\binom{28}{5} = 98{,}280$ feasible states on `DickeSubspaceSimulator`), plus classical wall-clock scaling for CP-SAT, Swap-SA, and `dwave` Tabu extended to $M \in \{40, 60, 80, 100\}, k \in \{6, 8, 10\}$.
* **Metrics:** Exact approximation ratio $\rho(M, p)$, optimal hit probability $P(x^*)$, **Shots-to-Solution $\text{TTS}_{99}(M)$** for `Q-BRIDGE` ($p=1,2,3$ + Dicke-FALQON) vs. Swap-SA, Tabu, and OR-Tools CP-SAT wall-clock runtime (ms).
* **Honest Reporting Rule:** Explicitly report wherever C++ `dwave.samplers.TabuSampler`, Swap-SA, or CP-SAT dominate at small $M \le 28$, and chart where exact ILP on frustrated 3-body subhypergraphs blows up while 2D co-designed `Q-BRIDGE` stays constant-depth $O(p)$.

---

## 5. Honest Limitations & Anti-Hype Checklist

Before publishing or claiming any result from `Q-BRIDGE`, every script and report MUST pass this checklist:

| Category | What We **DO** Claim (Falsifiable) | What We **DO NOT** Claim (Strictly Forbidden) |
| :--- | :--- | :--- |
| **Complexity Theory** | Stage-3 `MHMF-ES` is strongly NP-hard (reduces to D$k$S; ETH-hard within $M^{1/(\log\log M)^c}$, Gap-ETH-hard within $M^{f(M)}$ for $f(M)\to 0$); `Q-BRIDGE` avoids QRAM, avoids Tang dequantization, and has exponential DLA inside $\mathcal{H}_k$. | We do **NOT** claim $\text{NP} \subseteq \text{BQP}$, proven worst-case exponential speedup over exact classical algorithms, or superiority over classical HNSW for flat Stage-1 corpus lookup. |
| **Quantum vs. Classical Timing** | At $M \le 24$, classical CP-SAT and C++ `TabuSampler` already solve `MHMF-ES` rapidly (giving exact ground truth and a strong classical ceiling); $M \le 24$ benchmarks establish (a) **real IR accuracy wins** over BM25/Dense Top-$k$, Greedy MMR, and 1-Swap, and (b) **noisy Google Willow/Weber QVM & equal-2Q-gate wins** over Penalty-QUBO X-QAOA and Full-Dicke QAOA. | We do **NOT** claim wall-clock speedup or higher hit rate over C++ `TabuSampler` / OR-Tools CP-SAT on tiny $M \le 24$ instances, nor compare un-tuned classical baselines against heavily tuned quantum circuits. |
| **Stage-2 Chiral CTQW** | Single-particle Peierls-flux Chiral CTQW ($< 3\text{ ms}$ single-vector, $O(M|E|T)$ ~10–100 ms pairwise) is a **quantum-inspired classical** bridge-discovery & hub-suppression inductive bias. | We do **NOT** claim single-particle CTQW on $V \le 500$ nodes provides a quantum computational speedup over classical sparse linear algebra. |
| **Quantum Sample Purity** | Every quantum accuracy/approximation-ratio headline uses **raw un-polished quantum samples** (strictly separating raw $\rho_{\text{raw}}$, Hamming-weight post-selected $\rho_{|x|=k}$, and best-of-$S$ raw feasible samples). | We **NEVER** silently apply classical greedy/local-search post-repair to noisy quantum bitstrings and report the repaired score as quantum performance. |
| **Baseline Fairness** | Classical baselines include **exact marginal-gain Greedy MMR**, **multi-start 1-Swap**, **cardinality-preserving Swap-SA**, **Freedman–Drineas Penalty-SA**, **Tabu**, and **Exact CP-SAT**; Penalty-QUBO X-QAOA uses tight calibrated $P$ and equal parameter budget. | We **NEVER** inflate Penalty-QUBO's $P$ artificially, handicap classical 3-hop QUBOs with unnecessary Rosenberg penalties, or pit `Q-BRIDGE` only against weak BM25 Top-$k$. |
| **Hardware Realism** | All `willow_pink` (`GoogleCZTargetGateset`, `0.344%` CZ) and `weber` (`SqrtIswapTargetGateset`, `2.116%` $\sqrt{\text{iSWAP}}$ — never `CZ`!) numbers pass `device.validate_circuit()` and report BOTH actual compiled native 2Q counts + QVM fidelity AND projected continuous-`fSim` counts with real `RouteCQC` SWAPs. | We do **NOT** extrapolate un-routed ideal counts (`1.8x` guesses) to 100 qubits, omit 3-body `ZZZ` `CZ` costs (`4 CZ` + routing), or run `weber` with `CZ` (which injects 0 2Q noise!). |
