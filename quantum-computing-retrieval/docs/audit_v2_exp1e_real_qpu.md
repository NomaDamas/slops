# Independent Ruthless Audit: V2-Exp 1E Real Physical QPU Execution (`Rigetti Cepheus-1-108Q`)

**Auditor:** `verifier-qpu` (Independent Read-Only Verification Audit)  
**Targets Audited (Read-Only — Zero Code/Result Files Modified):**
- [run_v2_exp1e_azure_qpu.py](../experiments/run_v2_exp1e_azure_qpu.py)
- [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json)
- [v2_exp1e_azure_qpu.csv](../results/v2_exp1e_azure_qpu.csv)
- Reference baseline circuit: [ifpp.py](../src/qbridge_v2/ifpp.py#L469-L494) (`build_dual_rail_ghz_as_ifpp`)
- Prior baseline verdict: [audit_v2_final_prosecution.md](audit_v2_final_prosecution.md)

---

## 0. Executive Verdict Summary

**Audit Gate:** **`PASS (WITH REPORTING GUARDRAILS)`**

Every scientific, mathematical, statistical, security, and billing-cleanup claim in V2-Exp 1E (`#123`) is **independently verified to machine precision (`max_abs_diff = 0.000e+00`)**, with **zero classical post-polishing**, **zero leaked secrets**, **zero code comments/docstrings**, and **verified `$0.00/mo` Azure cleanup (`$4.34 <= $5.00` total spend)**.

| Audit Dimension | Status | Verified Result | Critical Nuance / Guardrail |
| :--- | :---: | :--- | :--- |
| **1. Zero Comments & Zero Secret Leaks** | **PASS** | `0` comments, `0` docstrings (`tokenize`+`ast`); `0` API keys, SAS URLs, storage keys, bearer tokens, subscription IDs, or tenant IDs across `.py`/`.json`/`.csv`. | Minor unused constant `MODE_NAMES` at [run_v2_exp1e_azure_qpu.py:L36](../experiments/run_v2_exp1e_azure_qpu.py#L36). |
| **2. Pure-NumPy Quil Statevector Audit** | **PASS** | From-scratch 7-qubit NumPy simulation of all 6 stored Quil circuits gives `\|<ref\|psi>\| = 1.000000000000000` (`1 - fid <= 4.44e-16`), `max_prob_diff <= 4.996e-16 < 1e-13`. | Input Quil text contains **8** logical 2Q gates (`2 CZ + 6 CNOT`); KAK-minimal CZ count is **7 CZs** (verified via Cirq `CZTargetGateset`). State-preparation equivalent (`U\|0^7>`), not full-unitary equivalent. Topology is a 7Q **T-graph tree** (max degree 3), not a 1D chain. |
| **3. Raw Histogram & Bootstrap Recomputation** | **PASS** | Exact `0.000e+00` diff vs JSON & CSV across all 12 rows. Job #3 post-selected `R3/R2 = 12.23x [10.53, 14.06]` (200k-boot `[10.51, 14.44]`, `P_boot(>9.0) = 0.999990`, `p_delta = 7.68e-5`, `p_Bonf = 2.30e-4`). | **Honesty guardrail:** NO physical job breaks `9.0x` on *raw* shots (Job #3 raw `8.38x [7.61, 9.48]`, `P(>9.0)=0.120`); unscheduled Jobs #1–#2 post-selected are `7.94x` & `7.00x` (`< 9.0x`). Job #3 gain conflates `T1/T2` scheduling with `quilc` `PARTIAL` qubit placement (`0110001:1110000 = 1.93:1`, verified NOT to inflate `R3/R2`). |
| **4. Azure Zero-Leak Cleanup & Billing** | **PASS** | Live `az group exists --name <azure-resource-group>` = `false`; `az quantum workspace list` = empty; `az storage account list` = empty. Exact ledger sum: `217 cs = $4.34` (`5,992.455 KRW`, `<= $5.00`). | **JSON hygiene catch:** Stale top-level keys `total_estimated_qpu_cost_usd` (`0.18`), `total_qpu_billing_summary` (`1` job, `0.18`), and `circuit_spec.compiled_cz_gates` (`14`) remain from the initial canary run. Always read `workspace_billing_ledger` (`$4.34`) and per-run `gate_counts`. |
| **5. Updated *PRX Quantum* Verdict** | **UPGRADED** | **Borderline Accept / Weak Accept** (`#114`) $\to$ **Weak Accept / Solid Borderline-High** (***Quantum*:** **Weak Accept / Accept**; ***NeurIPS*:** still **Weak Reject**). | Resolves Blocker #1 (real QPU shots). Still remaining for guaranteed *PRX Quantum* Strong/Solid Accept: formal fixed-$k$ algebraic proof of `9.0x`, scalable marginal trainer for $M \ge 20\text{--}32$, pinned-qubit replication, and 2-body Ising baseline in Exp 1C. |

---

## 1. Zero Comments/Docstrings & Zero Secret Leaks Audit

### 1.1 `tokenize` + `ast` Hygiene Check
Inspected [run_v2_exp1e_azure_qpu.py](../experiments/run_v2_exp1e_azure_qpu.py) (`956` lines, `36,356` bytes):
- `tokenize.COMMENT` tokens: **`0`**
- `ast.get_docstring` across module, classes, and all functions: **`0`**
- AST unused-symbol check: **`MODE_NAMES`** ([run_v2_exp1e_azure_qpu.py:L36](../experiments/run_v2_exp1e_azure_qpu.py#L36)) is the sole unused top-level constant; all functions are reachable.

### 1.2 Secret & Credential Leak Audit
Scanned [run_v2_exp1e_azure_qpu.py](../experiments/run_v2_exp1e_azure_qpu.py), [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json) (`59,587` bytes), and [v2_exp1e_azure_qpu.csv](../results/v2_exp1e_azure_qpu.csv) (`6,859` bytes) against:
1. Live Azure subscription ID and tenant ID (retrieved in-memory via `az account show`, never logged): **`0` hits** across all 3 files.
2. SAS query parameters (`sig=`, `sv=`, `sr=`, `sp=`, `se=`, `SharedAccessSignature`), Blob Storage URLs (`blob.core.windows.net`), Azure URIs, `AccountKey`, `sasUri`, `containerUri`, `inputDataUri`, `outputDataUri`, JWTs (`eyJ...`), `Bearer` tokens, and `api_key`/`secret`/`password`/`access_token`: **`0` hits** across all 3 files.
3. All `22` unique UUIDs in JSON and `6` unique UUIDs in CSV were verified to be exclusively Azure Quantum `job_id` identifiers (with `_extract_safe_job_info` at [run_v2_exp1e_azure_qpu.py:L413-L454](../experiments/run_v2_exp1e_azure_qpu.py#L413-L454) whitelisting safe metadata fields only).

---

## 2. Independent Exact Mathematical & Quil Circuit Audit

### 2.1 From-Scratch Pure-NumPy 7-Qubit Statevector Verification
We wrote a standalone pure-NumPy 7-qubit unitary simulator (independent of Cirq/Qiskit) parsing the exact `quil_program` strings stored in [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json) (respecting explicit `MEASURE q ro[idx]` permutations) and compared every output statevector $|\psi_{\text{Quil}}\rangle$ against `src/qbridge_v2/ifpp.py::build_dual_rail_ghz_as_ifpp(theta)` ($|\psi_{\text{ref}}\rangle$).

Exact analytical target state on $(a_0, b_0, c_0, a_1, b_1, c_1, a_0')$:
$$|\psi_{\text{ref}}(\theta)\rangle = \frac{\cos\theta}{\sqrt{2}}|1110000\rangle + \frac{\cos\theta}{\sqrt{2}}|0110001\rangle + \sin\theta|0001110\rangle$$

| Stored Job Group & Label | Variant | $\theta$ | Quil Ops (`1Q / CZ / CNOT`) | `\|<ref\|psi>\|` (Pure NumPy) | Relative Phase | `max_prob_diff` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qvm` `as-ifpp-7q-qvm-state_compiled_7cz_t1t2-th15` | `state_compiled_7cz_t1t2` | `0.15` | `10 / 2 / 6` (8 2Q) | `0.9999999999999996` | `0.0000°` | `4.996e-16` | **EXACT** |
| `qvm` `as-ifpp-7q-qvm-state_compiled_7cz_t1t2-th20` | `state_compiled_7cz_t1t2` | `0.20` | `10 / 2 / 6` (8 2Q) | `0.9999999999999997` | `0.0000°` | `4.441e-16` | **EXACT** |
| `diag` `as-ifpp-7q-cepheus-canary-th15-s256` | `unitary_14cz` | `0.15` | `102 / 14 / 0` (14 2Q) | `0.9999999999999996` | `90.0000°` ($i$) | `4.996e-16` | **EXACT** |
| `qpu` Job #1 `as-ifpp-7q-cepheus-job1-th15-s3072` | `state_compiled_7cz` | `0.15` | `10 / 2 / 6` (8 2Q) | `0.9999999999999996` | `0.0000°` | `4.996e-16` | **EXACT** |
| `qpu` Job #2 `as-ifpp-7q-cepheus-job2-th20-s3072` | `state_compiled_7cz` | `0.20` | `10 / 2 / 6` (8 2Q) | `0.9999999999999997` | `0.0000°` | `4.441e-16` | **EXACT** |
| `qpu` Job #3 `as-ifpp-7q-cepheus-job3-t1t2-th15-s2560` | `state_compiled_7cz_t1t2` | `0.15` | `10 / 2 / 6` (8 2Q) | `0.9999999999999996` | `0.0000°` | `4.996e-16` | **EXACT** |

Also executed `verify_local_equivalence((0.15, 0.20))` in-memory (read-only): all 6 `(variant, theta)` combinations passed with `max_prob_diff <= 9.44e-16`.

### 2.2 Three Crucial Technical Nuances Verified (Zero Cheating, Must Report Precisely)
1. **8 Logical 2Q Gates in Input Quil vs. 7 KAK-Minimal Compiled CZs:** The Quil text emitted for `state_compiled_7cz` and `state_compiled_7cz_t1t2` contains **8 two-qubit instructions** (`CZ 3 4`, `CZ 4 5`, `CNOT 3 0`, `CNOT 4 1`, `CNOT 5 2`, `CNOT 0 6`, `CNOT 0 6`, `CNOT 6 0`). The trailing 3-CNOT block on edge `(0, 6)` (`RY(pi/4) 6; CNOT 0 6; RY(-pi/4) 6; CNOT 0 6; CNOT 6 0`) has Weyl-chamber KAK interaction coordinates $(\pi/4, \pi/8, 0)$, so optimal 2Q synthesis (`cirq.CZTargetGateset`) fuses those 3 CNOTs into **2 CZs**, yielding **`7` compiled CZs** (`2 + 3 + 2`). Because Azure's `rigetti.quil-results.v1` returns only `ro` bitstrings (not post-`quilc` native Quil), the exact post-`quilc` CZ count on hardware (`7` if `quilc` fuses `(0, 6)` to 2 CZs, vs `8` if not) cannot be directly observed from the job payload — phrase accurately as *"7 KAK-minimal CZs (8 logical 2Q instructions in input Quil)"*.
2. **State-Preparation Equivalence (Not Full-Unitary Equivalence):** Both `state_compiled_7cz` and `state_compiled_7cz_t1t2` prepare the exact identical AS-IFPP quantum state from $|0^7\rangle$ ($U_{\text{7cz}}|0^7\rangle = U_{\text{ref}}|0^7\rangle$, zero classical approximation, full 7-qubit GHZ-type entanglement). They are **not** identical as full $128 \times 128$ unitaries (the `(0, 6)` block matches `givens(-pi/4)` on `{|00>, |10>}` and differs on `{|01>, |11>}`, and `t1t2` delays `X 0, 1, 2` past `CZ 3 4` and `CZ 4 5` so qubits `0, 1, 2` idle in $|0\rangle$ during the GHZ backbone instead of decaying from $|1\rangle$). This is standard, legitimate state-preparation compilation for a fixed-input sampling circuit — always label it *"state-compiled"* (distinct from the 14-CZ particle-conserving unitary).
3. **7-Qubit T-Graph Topology (Not a 1D Linear Chain):** The 6 active two-qubit edges `{(0,3), (0,6), (1,4), (2,5), (3,4), (4,5)}` have vertex degrees `{0:2, 1:1, 2:1, 3:2, 4:3, 5:2, 6:1}` — a **7-vertex T-graph tree** with a single degree-3 hub at qubit `4` (`b1`). It embeds with **0 SWAPs** on 2D square grids (`Rigetti Cepheus-1-108Q`, Google `Willow`) and heavy-hex (`IBM Heron`), **not** on a 1D chain.

---

## 3. Independent Raw Bitstring Histogram Recomputation & Statistical Forensics

### 3.1 Verbatim Reconstruction from Raw Histograms (`max_abs_diff = 0.000e+00`)
Reconstructed exact sample matrices directly from `raw_bitstring_histogram` in [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json) for all 6 stored jobs and independently recomputed `hamming_weight_histogram`, `valid_shots`, `survival_rate`, `p_tri`, `p_dup`, `r3`, `r2`, and `r3_over_max1_r2` (both `raw` and `|x|=3` `postselected`) from scratch:
- **Global max absolute difference vs. `v2_exp1e_azure_qpu.json`:** **`0.000e+00`** (all 6 jobs $\times$ 11 metrics).
- **Global max absolute difference vs. `v2_exp1e_azure_qpu.csv`:** **`0.000e+00`** (all 12 rows).
- **Sum of `raw_bitstring_histogram` counts == `shots`** and exact Hamming-weight histogram match on every job (**ZERO classical post-polishing**).

### 3.2 Complete Independently Verified Results Table (with 200,000-Resample Bootstrap & Delta-Method Significance)

| Job (`target`, `variant`, $\theta$, `shots`) | Regime | `valid/N` (`surv`) | `n_tri` (`p_tri`) | `n_dup` (`P(dup)`) | `R3` | `R2` | `R3/max(1,R2)` | JSON 500-Boot 95% CI | Indep. 200k-Boot 95% CI | `P_boot(>9.0)` (200k) | Delta-Method `z` / 1-sided `p` ($H_0 \le 9$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QVM** `59dd8d54` (`7cz_t1t2`, `0.15`, `8,192`) | Raw = Post | `8,192/8,192` (`100.0%`) | `179` (`0.0219`) | `0` (`0.0000`) | `2094.47x` | `45.77x` | **`45.77x`** | `[40.16, 52.85]` | `[39.96, 53.19]` (50k) | `1.000000` | — (ideal `44.78x`) |
| **QVM** `62c9eb9c` (`7cz_t1t2`, `0.20`, `8,192`) | Raw = Post | `8,192/8,192` (`100.0%`) | `297` (`0.0363`) | `0` (`0.0000`) | `760.79x` | `27.58x` | **`27.58x`** | `[24.56, 30.86]` | `[24.82, 31.03]` (50k) | `1.000000` | — (ideal `25.34x`) |
| **Canary** `7f0d911c` (`14cz`, `0.15`, `256`) | Raw | `84/256` (`32.81%`) | `20` (`0.0781`) | `105` (`0.4102`) | `2.85x` | `1.83x` | `1.56x` | `[1.13, 1.99]` | `[1.11, 2.02]` (50k) | `0.000000` | — |
| **Canary** `7f0d911c` (`14cz`, `0.15`, `256`) | Post `\|x\|=3` | `84/256` (`32.81%`) | `7` (`0.0833`) | `12` (`0.1429`) | `8.84x` | `2.53x` | `3.50x` | `[2.17, 4.82]` | `[2.13, 4.81]` (50k) | `0.000000` | — |
| **QPU Job #1** `ca8da9a4` (`7cz`, `0.15`, `3,072`) | Raw | `1,882/3,072` (`61.26%`) | `113` (`0.0368`) | `197` (`0.0641`) | `13.65x` | `3.43x` | `3.98x` | `[3.53, 4.39]` | `[3.55, 4.43]` | `0.000000` | `z=-14.52`, `p=1.000` |
| **QPU Job #1** `ca8da9a4` (`7cz`, `0.15`, `3,072`) | Post `\|x\|=3` | `1,882/3,072` (`61.26%`) | `68` (`0.0361`) | `27` (`0.0143`) | `60.09x` | `7.57x` | **`7.94x`** | `[6.83, 9.22]` | `[6.93, 9.11]` | `0.036780` | `z=-1.76`, `p=0.961` (**FAILS 9x**) |
| **QPU Job #2** `f7ba7eca` (`7cz`, `0.20`, `3,072`) | Raw | `1,985/3,072` (`64.62%`) | `133` (`0.0433`) | `185` (`0.0602`) | `14.17x` | `3.76x` | `3.77x` | `[3.43, 4.14]` | `[3.41, 4.17]` | `0.000000` | `z=-17.01`, `p=1.000` |
| **QPU Job #2** `f7ba7eca` (`7cz`, `0.20`, `3,072`) | Post `\|x\|=3` | `1,985/3,072` (`64.62%`) | `91` (`0.0458`) | `17` (`0.0086`) | `49.54x` | `7.07x` | **`7.00x`** | `[6.26, 7.96]` | `[6.22, 7.92]` | `0.000045` | `z=-4.02`, `p=1.000` (**FAILS 9x**) |
| **QPU Job #3** `395527b8` (`7cz_t1t2`, `0.15`, `2,560`) | Raw | `1,874/2,560` (`73.20%`) | `91` (`0.0355`) | `177` (`0.0691`) | `94.21x` | `11.24x` | **`8.38x`** | `[7.61, 9.48]` | `[7.48, 9.46]` | `0.119860` | `z=-1.20`, `p=0.885` (**BELOW 9x**) |
| **QPU Job #3** `395527b8` (`7cz_t1t2`, `0.15`, `2,560`) | **Post `\|x\|=3`** | **`1,874/2,560` (`73.20%`)** | **`62` (`0.0331`)** | **`13` (`0.0069`)** | **`179.24x`** | **`14.66x`** | **`12.23x`** | **`[10.53, 14.06]`** | **`[10.51, 14.44]`** | **`0.999990`** (`199,998/200k`) | **`z=+3.785`, `p=7.68e-5`** (**BREAKS 9x!**) |

*Note on pooled $\theta=0.15$ robustness:* Even pooling unscheduled Job #1 + scheduled Job #3 (`N = 5,632`, `valid = 3,756`), post-selected `R3/max(1, R2) = 9.68x > 9.0x` (`R3 = 97.89x`, `R2 = 10.12x`, `P(dup) = 0.0106`; raw pooled `5.94x`). Bonferroni-correcting Job #3 post-selected across all 3 physical production jobs yields `p_Bonf = 3 * 7.68e-5 = 2.30e-4 < 0.001` (and `200,000/200,000` bootstrap resamples exceed the numerical fixed-$k$ PSD-NDPP max `7.96x` from `#114`).

### 3.3 Forensic Noise & Anti-Artifact Autopsy on Job #3 (`395527b8`)
We inspected the exact marginal and joint counts of Job #3 (`n_post = 1,874`):
1. **Exact Algebraic Triadic Locking Proof:** Because $R_2$ is maximized on pair `(3, 4)` (`n_34 = 66, n_345 = 62, n_5 = 144`), the witness ratio simplifies algebraically to:
   $$\frac{R_3}{\max(1, R_2)} = \frac{P(x_5 = 1 \mid x_3 = 1, x_4 = 1)}{P(x_5 = 1)} = \frac{62 / 66}{144 / 1874} = \frac{0.9394}{0.07684} = 12.2252\times$$
   Of the `66` valid shots with `(a1, b1) = (1, 1)`, **`62/66 (93.94%)`** also fire `c1 = 1`, while unconditionally `P(c1 = 1) = 7.68%` — unmistakable physical GHZ triadic correlation.
2. **Anomalous `0110001` vs. `1110000` `1.93:1` Asymmetry & `quilc` Confounder Caught:**
   - Ideal 3-state mass (`{1110000, 0110001, 0001110}`) rises from `52.38%` raw / `85.49%` post (Job #1) to **`67.46%` raw / `92.16%` post** (Job #3), and raw TVD drops `0.4762 -> 0.3273`.
   - **HOWEVER**, Job #3 exhibits a strong `1.931:1` imbalance between `0110001` (`1,097`) and `1110000` (`568`) (vs `0.886:1` in Job #1), causing **post-selected TVD vs. ideal to be higher in Job #3 (`0.1857`) than Job #1 (`0.1589`)**! Moreover, raw marginals on `(3, 4, 5)` dropped by $>2\times$ (`[0.172, 0.109, 0.144] -> [0.077, 0.045, 0.109]`) alongside `b0, c0` $T_1$ recovery (`0.838->0.891`, `0.797->0.843`), while `1110001` (weight 4) spiked to `124` counts (`48` in Job #1).
   - **Can this asymmetry artificially inflate `R3/R2`? NO — proved mathematically:** Both `1110000` and `0110001` have `(3,4,5) = (0,0,0)` and Hamming weight `3`, so shifting probability between them leaves `R3`, `R2`, and `R3/R2` **100% invariant**. Furthermore, asymmetric `|x|=3` rejection of `(0,0,0)` states *increases* `p_tri_post` (`0.0331 > 0.0223` ideal), which *lowers* the ideal ceiling `1/p_tri` (`44.78x -> 30.23x`) and makes breaking `9.0x` **harder, not easier**.
   - **Mandatory Attribution Guardrail:** Because `PRAGMA INITIAL_REWIRING "PARTIAL"` allows `quilc` to pick a fresh physical 7-qubit subgraph on the 108Q chip (and Azure does not return the chosen physical qubit map), Job #3's jump over Job #1 reflects the **combined effect** of `T1/T2` commuting scheduling (`depth 13->11`) and `quilc` physical-qubit placement on a single (`n=1`) scheduled run — do NOT claim a controlled pinned-qubit ablation isolating `T1/T2` scheduling alone.

---

## 4. Independent Azure Zero-Leak Cleanup & Billing Verification

### 4.1 Live Read-Only Azure CLI Verification
Executed read-only Azure CLI queries against the user's active subscription:
- `az group exists --name <azure-resource-group>` $\implies$ **`false`**
- `az group list` $\implies$ `<azure-resource-group>` is **absent** (only the user's pre-existing unrelated resource groups remain).
- `az quantum workspace list` $\implies$ **empty (`0` workspaces)**.
- `az storage account list` $\implies$ **empty (`0` storage accounts)**.
- **Verified Residual Ongoing Cost:** **`$0.00/mo`**.

### 4.2 Exact Billing Ledger Arithmetic & Stale-Field Catch
Independently summed all `22` jobs recorded in `workspace_billing_ledger.jobs`:
- `12` free `rigetti.sim.qvm` jobs: `0` cs, **`$0.00`**
- `2` failed `rigetti.qpu.cepheus-1-108q` probes (`333e485c`, `394322c6`): `0` cs, **`$0.00`**
- `5` succeeded diagnostic/canary QPU probes (`7f0d911c` 256s `$0.18`, `4c6acf76` 64s `$0.10`, `955309b0` 128s `$0.10`, `def51c7a` 128s `$0.18`, `578cabc6` 128s `$0.10`): `33` cs, **`$0.66`** (`911.295 KRW`)
- `3` primary production QPU jobs (`ca8da9a4` 3,072s `$1.30`, `f7ba7eca` 3,072s `$1.30`, `395527b8` 2,560s `$1.08`): `184` cs, **`$3.68`** (`5,081.160 KRW`)
- **Grand Total:** **`217` centiseconds = `$4.34` USD (`5,992.455 KRW`)** — strictly within the **`$5.00`** hard cap (`$0.66` headroom).

> [!WARNING]
> **JSON Hygiene Catch (Stale Top-Level Keys in `results/v2_exp1e_azure_qpu.json`):** Because `_load_or_init_payload()` reloaded the file initialized during the initial 256-shot canary run, three legacy top-level keys were never updated or pruned:
> - `total_estimated_qpu_cost_usd = 0.18` (stale — true total is `workspace_billing_ledger.total_estimated_cost_usd = 4.34`)
> - `total_qpu_billing_summary = {"num_physical_qpu_jobs": 1, "total_estimated_cost_usd": 0.18, ...}` (stale canary remnant)
> - `circuit_spec.compiled_cz_gates = 14` (stale — omits `"state_compiled_cz": 7` from the new schema)
>
> **Guardrail:** All reporting and plotting scripts MUST read cumulative spend strictly from `workspace_billing_ledger` (`$4.34`, `22` jobs, `217` cs) and per-run gate counts from each job's `gate_counts`.

---

## 5. Updated *PRX Quantum* Venue Assessment (Delta from `#114`)

In [audit_v2_final_prosecution.md](audit_v2_final_prosecution.md) (`#114`), Track 1 (`AS-IFPP`) was graded **Borderline Accept / Weak Accept** at *PRX Quantum* with **Blocker #1** explicitly being *"Zero real QPU shots (both `willow_pink` QVM and `ibm_kingston` Heron are classical noisy simulations)"*.

### 5.1 What V2-Exp 1E Materially Changes
- **Blocker #1 is RESOLVED.** Executing the exact 7-qubit `AS-IFPP` witness on a real physical 108-qubit modular superconducting processor (`Rigetti Cepheus-1-108Q`) and demonstrating statistically significant violation of the universal `9.0x` PSD-NDPP triadic ceiling (**`12.23x [10.53, 14.06]`**, `p_delta = 7.68e-5`, `p_Bonf = 2.30e-4`, `P_boot(>9.0) = 0.99999`) alongside `99.31%` Pauli duplicate suppression (`P(dup) = 0.0069`) and `73.20%` `|x|=3` survival elevates Track 1 from a purely simulated theory paper into a **hardware-demonstrated quantum sampling separation**.
- **Updated Unfiltered Venue Verdicts:**
  - ***PRX Quantum*:** **Borderline Accept / Weak Accept** (`#114`) $\longrightarrow$ **Weak Accept / Solid Borderline-High** *(genuine contender for Accept; closes the #1 experimental objection).*
  - ***Quantum*:** **Weak Accept / Borderline Accept** (`#114`) $\longrightarrow$ **Weak Accept / Accept**.
  - ***NeurIPS*:** Remains **Weak Reject** *(real QPU shots strengthen physics venues, not ML venues expecting large-scale real basket datasets).*

### 5.2 What Still Remains Before Guaranteed Solid Accept at *PRX Quantum*
1. **Formal Algebraic Proof for Fixed-$k$ ($k$-NDPP) `9.0x` Ceiling:** Theorem 1 proves `R3/max(1, R2) <= 9.0` for unconditioned PSD-NDPPs; the fixed-$k$ ($M=7, k=3$) extension is verified numerically (`max 7.96x` over 100 hostile restarts in `#114`) rather than proved algebraically. Either supply the algebraic fixed-$k$ proof or explicitly scope the claim.
2. **Scalable Marginal-Matching Trainer ($M \ge 20\text{--}32$):** `train_as_ifpp` still uses exact $O(\binom{r}{k})$ Dicke-space gradients (`M = 8, 12`), leaving a gap to the Heo et al. (`arXiv:2609.40187`) $M \ge 32, t \ge 30$ classical-hardness crossover until a Bakó-style local-marginal trainer is implemented.
3. **Pinned-Qubit Hardware Replication & Raw-Shot Separation:** Repeating Job #3 (`state_compiled_7cz_t1t2`) across multiple seeds/angles on explicitly pinned physical qubits (or on an IBM Heron/Google Willow physical QPU where raw un-post-selected shots can also cross `9.0x`) would eliminate the `n=1` + `quilc` subgraph-selection confounder and post-selection dependency.
4. **Exp 1C Classical Baselines & Seed Count (from `#114`):** Add the omitted classical 2-body Ising/Boltzmann baseline (and RBM/autoregressive baseline), increase to $\ge 10$ seeds/size (escaping the `n=5` Wilcoxon floor `0.0625`), and remove dead attribute `HeronR2NoiseModel.t_meas_ns`.

---

## 6. Mandatory Reporting Guardrails for `reporter-qpu`

1. **Always distinguish `REAL QPU` vs. `NOISY SIM` AND `Raw` vs. `Post-Selected |x|=3`:**
   - Clearly show that physical `Cepheus-1-108Q` Job #3 crosses `9.0x` on **`|x|=3` post-selected** shots (`12.23x [10.53, 14.06]`, `p_delta = 7.68e-5`, `P_boot(>9.0) = 0.99999`, `P(dup) = 0.0069`, `surv = 73.20%`), while **Job #3 raw** is `8.38x [7.61, 9.48]` (`< 9.0x`, `P_boot(>9.0) = 0.120`) and **unscheduled Jobs #1–#2 post-selected** are `7.94x [6.83, 9.22]` and `7.00x [6.26, 7.96]` (`< 9.0x`).
2. **Exact Circuit & Topology Phrasing:**
   - Describe Job #1–#3 circuits as **state-compiled** (`|<ref|psi>| = 1.000000000000000`, `max_prob_diff <= 5.0e-16`), **2 non-Gaussian interaction CZs / 7 KAK-minimal compiled CZs (8 logical 2Q gates in input Quil)**, **0 SWAPs on a 7-qubit T-graph tree** (NOT *"1D linear chain"* and NOT *"unitary-equivalent 7-CZ"*).
3. **Transparent Attribution of Job #3's Gain:**
   - Note that Job #3 (`state_compiled_7cz_t1t2`, `n=1` run) combines `T1/T2` commuting gate reordering (`depth 13->11`) with `quilc` `PARTIAL` physical-qubit routing (and exhibits a benign `1.93:1` `0110001`/`1110000` asymmetry that leaves `R3/R2` invariant and raises `p_tri_post` above ideal, making the `9.0x` test strictly harder).
4. **Accurate Billing & Cleanup Citations:**
   - Report total spend strictly from `workspace_billing_ledger`: **`$4.34` (`217` cs, `5,992 KRW` across `22` jobs: `$0.66` diagnostics + `$3.68` Jobs #1–#3, `<= $5.00`)** and verified `$0.00/mo` residual cost (`<azure-resource-group>` deleted) — ignore stale top-level `$0.18` keys in JSON.
