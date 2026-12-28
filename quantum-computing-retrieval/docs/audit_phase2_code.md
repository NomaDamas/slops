# Phase-2 Independent Code & Math Verification Audit

**Auditor:** `verifier` (Independent Critical Verifier)  
**Scope Audited:**
- `src/qbridge/` (`__init__.py`, `hamiltonian.py`, `chiral_walk.py`, `baselines.py`, `circuits.py`, `subspace_sim.py`, `qvm_runner.py`)
- `tests/` (`test_core.py`, `test_quantum.py`)
- `scripts/` (`env_smoke_check.py`, `prepare_datasets.py`)
- Cross-checked against frozen specification [qbridge_spec.md](qbridge_spec.md) v1.1 (`#20`) and QVM findings (`#13`).

**Overall Verdict: PASS (No Blocking Defects; 2 Defensive Footguns & 3 Reporting Notes Flagged for Experiment Scripts)**

---

## Executive Audit Matrix

| Check Category | Verdict | Verified Result |
| :--- | :---: | :--- |
| **1. Zero Code Comments & Docstrings Rule** | **PASS** | **0 violations** across all 11 `.py` files (`src/qbridge/`, `tests/`, `scripts/`) via Python `tokenize` (`COMMENT`) + `ast` (`get_docstring` + standalone string `Expr` literals). |
| **2. Independent `pytest` Execution** | **PASS** | **43 / 43 passed in 14.42s** (`14` in [test_core.py](../tests/test_core.py), `29` in [test_quantum.py](../tests/test_quantum.py)) under `OMP_NUM_THREADS=4 nice -n 10`. |
| **3. `hamiltonian.py` Math & Spec Fidelity** | **PASS** | 3-body + facet folding exact to **`8.882e-16`** across all 64 states; `to_quadratized_qubo` (Freedman–Drineas attractive + Rosenberg repulsive) exact to **`1.021e-14`**; duplicate/unsorted triples canonicalized cleanly; degree pruning preserves triple triangles. |
| **4. `chiral_walk.py` Leakage, Hermiticity & TRS** | **PASS** | Gold-flag toggle diff = **`0.000e+00`** (zero data leakage); Hermiticity `<1e-14`; `eigh == expm_multiply` `<1e-10`; real HotpotQA Peierls flux ($\pi/2$ vs $0$) breaks TRS on **5/5 records**. *(1 fairness-attribution note vs unweighted PPR.)* |
| **5. `baselines.py` Classical Fairness** | **PASS** | Zero handicapped baselines: exact marginal-gain MMR, multi-start 1-Swap, vectorized cardinality-preserving Swap-SA (matches BF `2.600000` on mixed triples+facets), fair `dwave` SA/Tabu (`seed=0` bug guarded, adaptive tenure, Freedman–Drineas), and exact CP-SAT matching brute force to **`0.00e+00`**. |
| **6. `circuits.py` & `subspace_sim.py` Exactness** | **PASS** | `Rz(+gamma*r)` exact `+` sign; Chiral `fSim` fusion `<1e-14`; 4-CNOT `ZZZ` `<1e-14`; Cost-Before-Mixer + Bridge-Aware Max-$k$-Cut + Inter-Before-Intra mixer; `FALQON` commutator sign & monotone climb verified; Penalty-QUBO Cirq vs optimizer exact to **`9.131e-16`**; full-feature `DickeSubspaceSimulator` vs `cirq.Simulator(complex128)` (`M=10,k=3,p=2`, `ZZZ`+`long_range`+`5p` CD) exact to **`9.46e-16`–`1.22e-15`** with `<1.2e-15` subspace leakage. |
| **7. `qvm_runner.py` QVM Guardrails & Routing** | **PASS (2 Footguns)** | Zero classical post-polishing; strict `willow_pink` $\to$ `GoogleCZTargetGateset` (`CZPowGate` only) & `weber` $\to$ `SqrtIswapTargetGateset` (`ISwapPowGate` only — NEVER `CZ`); `validate_circuit` PASS on Trap 2 (`ZZZ`+long bridges); `RouteCQC` preserves exact logical measurement bit order even with 17 SWAPs on permuted connected `GridQubit`s. **2 non-blocking defensive footguns & 1 metric-apples-to-apples note documented below.** |

---

## Detailed Verification Findings

### 1. Zero Code Comments & Docstrings Audit — **PASS**

Ran an independent Python `tokenize` + `ast` scanner across all 11 Python files in `src/qbridge/`, `tests/`, and `scripts/`:
- [__init__.py](../src/qbridge/__init__.py)
- [hamiltonian.py](../src/qbridge/hamiltonian.py)
- [chiral_walk.py](../src/qbridge/chiral_walk.py)
- [baselines.py](../src/qbridge/baselines.py)
- [circuits.py](../src/qbridge/circuits.py)
- [subspace_sim.py](../src/qbridge/subspace_sim.py)
- [qvm_runner.py](../src/qbridge/qvm_runner.py)
- [test_core.py](../tests/test_core.py)
- [test_quantum.py](../tests/test_quantum.py)
- [env_smoke_check.py](../scripts/env_smoke_check.py)
- [prepare_datasets.py](../scripts/prepare_datasets.py)

**Result:** `0` `#` comments, `0` module/class/function docstrings, `0` standalone string literals.

---

### 2. Core Modules (`hamiltonian.py`, `chiral_walk.py`, `baselines.py`) — **PASS**

#### 2.1 [hamiltonian.py](../src/qbridge/hamiltonian.py)
- **3-Body Algebraic Folding & Facet Expansion (`build_folded_hamiltonian`, [L123–L252](../src/qbridge/hamiltonian.py#L123-L252)):** Independently constructed a 6-qubit mixed instance containing BOTH attractive (`+1.2`) and repulsive (`-0.7`) triples plus 2-node and 3-node coverage facets. Reconstructed $-H_C \cdot \text{energy\_scale}$ across all $2^6 = 64$ bitstrings: **max error = `8.882e-16`**. Duplicate unsorted triples `((2,0,1,0.4), (0,2,1,0.6))` properly merge into `((0,1,2,1.0),)`. Unfolded `(g1_unfolded, g2_unfolded, g3_unfolded)` match spec §2.3 without subtracting folded $-T/4$ shifts.
- **Exact Quadratization (`to_quadratized_qubo`, [L277–L350](../src/qbridge/hamiltonian.py#L277-L350)):** Verified Freedman–Drineas exact zero-penalty gadget for $T > 0$ AND Rosenberg gadget for $T < 0$ across all 64 states (minimizing over auxiliary bits): **max error = `1.021e-14`**.
- **Reporting Note #1 (`to_penalty_qubo`, [L255–L274](../src/qbridge/hamiltonian.py#L255-L274)):** Per spec §3.2, `to_penalty_qubo` intentionally ignores `triples` (`r_quad, j_sym, _ = _canonical_terms(...)`) to produce an $M$-qubit 2-local QUBO. Experiment scripts comparing Penalty-QUBO X-QAOA on 3-hop Trap 2 must explicitly document whether Penalty-QUBO uses the $M$-qubit 2-local `to_penalty_qubo` (inherently blind to 3-body terms without ancillas) or the $(M + |\mathcal{T}|)$-qubit `to_quadratized_qubo`!

#### 2.2 [chiral_walk.py](../src/qbridge/chiral_walk.py)
- **Zero Data Leakage:** Inspected all accesses to `is_gold`, `gold_indices`, `answer`, and `bridge_entities` across `chiral_walk.py`. Verified live on real HotpotQA records (`data/hotpotqa_bridge_200.jsonl`): flipping every passage's `is_gold` flag produces **`0.000e+00`** max difference across `chiral_passage_scores`, `bridge_synergy_matrix`, `redundancy_matrix`, and `interference_matrix`. `is_gold` is only copied into passive metadata `MHMFInstance.gold_indices` at [L775](../src/qbridge/chiral_walk.py#L775).
- **Hermiticity & Non-Trivial Peierls Flux TRS Breaking:** Verified `H_chiral` is exact Hermitian, `eigh == expm_multiply`, and setting `peierls_flux = pi/2` vs `0.0` breaks time-reversal symmetry on **5/5 real HotpotQA records** (`scores diff 5.96e-3`, `bridge diff 3.95e-2`, `13.68 ms` for 37-node bipartite graph).
- **Reporting Note #2 (PPR vs Undirected CTQW Attribution, [L385–L387](../src/qbridge/chiral_walk.py#L385-L387) vs [L708–L712](../src/qbridge/chiral_walk.py#L708-L712)):** `run_chiral_ctqw` applies a `1.45x` title-entity edge boost + inverse-sqrt degree weighting + hub potential $\kappa$, whereas `run_personalized_pagerank` uses uniform `1.0` unweighted adjacency (standard HippoRAG PPR). Therefore, Exp 3 must always report **both** `Undirected CTQW (peierls_flux=0.0)` (which shares identical weights/hub barrier to isolate Peierls magnetic flux cleanly) AND `PPR` (standard classical baseline).

#### 2.3 [baselines.py](../src/qbridge/baselines.py)
- **Un-Handicapped Classical Solvers:** Verified `solve_greedy_mmr` evaluates exact marginal gain $\Delta F(i \mid S_t)$ across all MHMF terms; `solve_swap_simulated_annealing` incremental `h_field` update matches exact `evaluate_objective` (`2.600000 == BF 2.600000` on mixed triples+facets); `solve_simulated_annealing` and `solve_tabu_search` use exact Freedman–Drineas `to_quadratized_qubo`, guard `dwave-samplers 1.9.0`'s `seed=0` RNG bug (`_dwave_safe_seed`), and use adaptive Tabu tenure; `solve_exact_cpsat` matches `solve_exact_bruteforce` to **`0.00e+00`** on mixed positive/negative triples + multi-node facets.

---

### 3. Quantum Modules (`circuits.py`, `subspace_sim.py`, `qvm_runner.py`) — **PASS (with 2 Defensive Footguns)**

#### 3.1 [circuits.py](../src/qbridge/circuits.py) & [subspace_sim.py](../src/qbridge/subspace_sim.py)
- **Sign & Gate Order Verification:** Verified `cirq.rz(+angle)` at [circuits.py:L594](../src/qbridge/circuits.py#L594), exact Cost-Before-Mixer order (1-body `Rz` + 3-body 4-CNOT `ZZZ` before `inter_edge_colors` $\to$ `intra_edge_colors` fused `FSim`), exact Chiral `fSim` chronological order `Rz(+z/2,-z/2) -> FSim -> Rz(-z/2,+z/2)` ([L504–L511](../src/qbridge/circuits.py#L504-L511)), and exact Spanning-Tree $W$ prep (`Rz(+pi/2)` on child `q_dst` only, [L427–L428](../src/qbridge/circuits.py#L427-L428)).
- **Subspace Simulator Agreement (`M=10, k=3, p=2`, WITH 3-body `ZZZ` + 4 `long_range_cost_edges` + 2D grid spanning-tree `W` + `5p` CD):**
  - `(use_w=True, fuse=True)`: `err = 9.461e-16`, `subspace_leak = -8.882e-16`
  - `(use_w=False, fuse=False)`: `err = 1.208e-15`, `subspace_leak = -1.110e-15`
  - `(use_w=True, fuse=False)`: `err = 1.223e-15`, `subspace_leak = -6.661e-16`
- **Penalty-QUBO Circuit vs Optimizer Consistency:** `build_penalty_qubo_x_qaoa_circuit` matches `optimize_penalty_qubo_parameters`'s internal statevector to **`9.131e-16`** (`cirq.Simulator(dtype=np.complex128)`).
- **Dicke-FALQON Commutator Sign & Monotonicity ([L856–L870](../src/qbridge/circuits.py#L856-L870)):** Confirmed exact analytical sign $\langle \psi | i[H_{XY}, H_C] | \psi \rangle = -2\sum (h_{10}-h_{01})\operatorname{Im}(\psi_{01}^*\psi_{10})$ and verified strictly monotone energy climb across 6 layers (`1.3025 -> 1.3027 -> 1.3032 -> 1.3041 -> 1.3054 -> 1.3071 -> 1.3092`).

#### 3.2 [qvm_runner.py](../src/qbridge/qvm_runner.py)
- **Hardware Guardrails Verified Live (Trap 2, `M=12, k=3, p=2` WITH 3-body `ZZZ` + 4 long-range edges):**
  - `willow_pink`: `GoogleCZTargetGateset`, `2Q_gate_types = {'CZPowGate'}`, `swaps = 12`, `compiled_2Q = 165`, `validate_circuit` **PASS**, noisy survival `0.492`.
  - `weber`: `SqrtIswapTargetGateset`, `2Q_gate_types = {'ISwapPowGate'}` (**NEVER `CZ`**), `swaps = 12`, `compiled_2Q = 164`, `validate_circuit` **PASS**, noisy survival `0.297` (real 2Q noise verified active).
- **`RouteCQC` Measurement Permutation Integrity:** Tested deterministic basis state `|10110010>` with forced all-to-all diagonal `ZZ` gates on reversed connected `GridQubit`s (`17` inserted SWAPs): measured bitstring matched `[1, 0, 1, 1, 0, 0, 1, 0]` (`EXACT_MATCH = True`).
- **Zero Post-Polishing Verified:** [evaluate_sampled_bitstrings](../src/qbridge/qvm_runner.py#L563-L619) scores infeasible $|x| \neq k$ shots as `0.0` in `raw_mean_objective`, filters strictly by `sum(x) == k` for post-selected metrics, and takes `best_of_shots` strictly from actually sampled valid shots (no classical repair or local search).

---

### 4. Non-Blocking Defensive Footguns & Reporting Notes

No blocking bugs were found in the tested execution paths, **but** downstream experiment scripts (`exp-quantum`, `exp-ir`) and any future maintenance should note:

1. **[FOOTGUN — `qvm_runner.py` [L655–L664](../src/qbridge/qvm_runner.py#L655-L664)] `run_qvm_experiment` Default `qubit_order=None` Scrambles Permuted `GridQubit`s When `measure=False`:**
   - If a circuit is built on `grid_qubits` from `place_bridge_aware_2d_grid` (where `grid_qubits[i]` is passage `i`, not sorted by `(row, col)`) with `measure=False` AND `run_qvm_experiment` is called with `qubit_order=None`, line 660 uses `sorted(circuit.all_qubits())`, **silently scrambling the passage-to-bit mapping** (verified live: expected `[1,0,1,1,0,0,1,0]`, got `[0,1,1,0,0,1,1,0]`).
   - *Mitigation:* Always pass `measure=True` to `build_qbridge_circuit(..., qubits=grid_qubits, measure=True)` (as all current tests do) OR explicitly pass `qubit_order=grid_qubits`. (Optional hardening: raise `ValueError` in `run_qvm_experiment` when `not has_meas and qubit_order is None` on `GridQubit`s.)

2. **[FOOTGUN — `qvm_runner.py` [L490–L496](../src/qbridge/qvm_runner.py#L490-L496)] `compile_for_google_processor` Crashes `RouteCQC` on Disconnected Pre-Placed `GridQubit`s:**
   - If a caller supplies pre-placed device `GridQubit`s that form a disconnected subgraph of `device.metadata.nx_graph`, falling back to `routing_graph = graph` (105Q) with an $M$-qubit `HardCodedInitialMapper` triggers Cirq's `IndexError: list index out of range` in `route_circuit_cqc.py:527`. Always obtain qubits via `place_bridge_aware_2d_grid` or `select_compact_grid_patch` (which guarantee connected patches).

3. **[REPORTING NOTE — `qvm_runner.py` [L555–L558](../src/qbridge/qvm_runner.py#L555-L558)] `projected_fsim_fidelity` Is 2Q-Gate-Only:**
   - `estimate_compiled_fidelity` computes `projected_fsim_fidelity = (1 - 0.0014)**N_fsim` (2Q-only, excluding 1Q and readout error), whereas `estimated_total_fidelity` includes 1Q + readout error. Always pair `projected_fsim_fidelity` against `estimated_2q_fidelity` (2Q-only), OR include `(1 - avg_ro)**M` on both sides in paper tables!

---

## Independent `pytest` Output Summary

```text
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 10 .venv/bin/python -m pytest -v
tests/test_core.py:    14 passed
tests/test_quantum.py: 29 passed
Total:                 43 passed, 12 warnings (upstream qsimcirq cirq v1.9 deprecation) in 14.42s
```
