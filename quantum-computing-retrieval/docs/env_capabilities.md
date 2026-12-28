# Environment, Hardware, GCP & Quantum Cloud Capabilities Audit

**Author:** `infra-probe`  
**Workspace:** `/Volumes/SSD2/quantum-computing-retrieval`  
**Audit Mode:** Strictly read-only (no packages installed, no cloud resources provisioned, no secrets printed or logged)

---

## Executive Summary

| Dimension | Status | Key Finding |
| :--- | :--- | :--- |
| **Workspace** | Empty (new project) | `/Volumes/SSD2/quantum-computing-retrieval` initialized as an empty non-git directory (`0 B` at audit start; research docs being added under `docs/`). |
| **Disk Space** | **CRITICAL SPLIT** | `/Volumes/SSD2` has **746 GiB free** (60% used). Root volume `/` & `/System/Volumes/Data` (`$HOME`) has **ONLY 15 GiB free (99% full)**. All `.venv`, `uv`, HuggingFace, and PyTorch caches **must** live on `/Volumes/SSD2`. |
| **Local Hardware** | **Strong (Apple M4 Max)** | 16 CPU cores (12P + 4E), 40-core GPU (Metal 4), **64 GiB Unified Memory**, macOS 26.7.3 (`arm64`). Safe for local exact statevector up to 24–26 qubits (`qsimcirq`) and exact Dicke-subspace simulation up to 30–40 qubits. |
| **macOS Concurrency / `minsync`** | **Active Risk Managed** | `minsync sync --full` was observed running during the audit (~13% CPU, ~334 MiB RSS; exited before final recheck), and swap was at `8.74 GiB / 10 GiB`. Enforce **`GLOBAL_CONCURRENCY <= 2`**, `nice -n 10`, and explicit thread caps (`OMP_NUM_THREADS=4..8`). |
| **Python Ecosystem** | **Pin to Python 3.12** | Default `python3` is **3.15.3** (missing macOS `arm64` wheels for `qsimcirq`, `ortools`, `pyqubo`, `openjij`). **`uv` + Python 3.12** (`3.12.16` / `3.12.9` already installed locally) has **100% native macOS `arm64` / pure-Python wheel coverage** across all quantum, optimization, and IR libraries. |
| **GCP (`gcloud`)** | **Authenticated (Compute Live)** | Active account `<redacted-email>` on project `<gcp-project>` (`billingEnabled: true`) with `compute.googleapis.com`, `run.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`, and `storage.googleapis.com` enabled. Secondary account `<redacted-work-email>` requires interactive reauthentication. |
| **Google Quantum AI QCS** | **No Live Physical QPU; Public QVM Ready** | `quantum.googleapis.com` is neither enabled nor publicly available on `<gcp-project>` (`Listed 0 items`; requires Google Quantum AI allowlist/sponsorship). However, **`cirq-google 1.8.0` + `qsimcirq 0.22.1` Quantum Virtual Machine (QVM)** ships real calibration/noise snapshots for **Willow (`willow_pink`, 105Q)** and **Sycamore (`weber`, `rainbow`)** publicly with **zero credentials or approval**. |
| **Other Quantum Clouds** | **No Active QPU Credentials** | IBM Quantum: unconfigured. AWS/Braket: CLI present, session expired. Azure: CLI authenticated (`<azure-subscription>`), but `Microsoft.Quantum` is `NotRegistered` (0 workspaces). D-Wave & IonQ: unconfigured. |

---

## 1. Workspace & Storage Audit

### Sanitized Observations

```text
Workspace path : /Volumes/SSD2/quantum-computing-retrieval
Initial size   : 0B (empty directory at audit start; docs/ populated by swarm)
Git status     : Not a git repository (fatal: not a git repository)

Filesystem        Size    Used   Avail Capacity  Mounted on
/dev/disk3s1s1   926Gi    12Gi    15Gi    44%    /
/dev/disk3s5     926Gi   881Gi    15Gi    99%    /System/Volumes/Data
/dev/disk8s1     1.8Ti   1.1Ti   746Gi    60%    /Volumes/SSD2
```

### Mandatory Storage Guardrail

Because `/System/Volumes/Data` (which backs `$HOME` / `$HOME`) has only **15 GiB free (99% capacity)** while `/Volumes/SSD2` has **746 GiB free**, every environment setup and experiment runner must keep all virtualenvs, package caches, model weights, and HuggingFace datasets on `/Volumes/SSD2`:

```zsh
export UV_CACHE_DIR=/Volumes/SSD2/.cache/uv
export HF_HOME=/Volumes/SSD2/.cache/huggingface
export TORCH_HOME=/Volumes/SSD2/.cache/torch
export TMPDIR=/Volumes/SSD2/.tmp
```

---

## 2. Local Compute Specs & macOS Safety Envelope

### Hardware & OS Profile

| Component | Verified Value |
| :--- | :--- |
| **Machine / OS** | Mac Studio (`arm64`), macOS `26.7.3` (`Build 25G342`, Darwin `25.6.0`) |
| **SoC** | **Apple M4 Max** |
| **CPU Cores** | **16** total (12 Performance + 4 Efficiency; 16 physical / 16 logical) |
| **GPU** | **40-core Apple M4 Max GPU** (`Metal 4`) |
| **Unified Memory** | **64 GiB** (`68,719,476,736` bytes) |
| **Memory Pressure Snapshot** | 64% system-wide memory free; encrypted swap `8,952.69 MiB` used / `10,240.00 MiB` total |
| **Container Runtime** | Docker `29.2.1` daemon active (`linux/aarch64`) |

### `minsync` Background Load Check & Concurrency Limits

- **Observed during audit (`01:16`):** A `minsync` indexing job was actively running (`PID 26418`, `/Applications/Dazzi.app/Contents/Resources/tools/bin/minsync sync --full --format json`, launched via `nice -n 10`, consuming `13.0%` CPU and `~334 MiB` RSS).
- **Recheck (`01:26`):** `minsync: not running` (finished).
- **Mandatory Local Execution Rules:**
  1. Cap total parallel heavy experiment workers at **`GLOBAL_CONCURRENCY <= 2`** (never launch 4+ parallel PyTorch/MPS/qsim workers).
  2. Prefix long CPU/simulation sweeps with `nice -n 10`.
  3. Cap simulator/BLAS thread count explicitly (`OMP_NUM_THREADS=4` to `8`, `OPENBLAS_NUM_THREADS=4`, `qsimcirq` `t=4`–`8`) so multi-worker runs do not starve macOS `WindowServer` / HID input.
  4. Check `pgrep -fl minsync` before starting heavy Metal/MPS embedding workloads; avoid overlapping `minsync` indexing with local `sentence-transformers` GPU embedding jobs.

### Local Quantum Statevector Memory & Throughput Budget (64 GiB Unified RAM)

| Qubits ($M$) | Full Statevector (`complex64` / `complex128`) | Local M4 Max Feasibility (`qsimcirq` CPU) | Dicke Subspace $\binom{M}{k}$ (`k=4` / `k=6`, `complex128`) |
| :---: | :---: | :--- | :--- |
| **12** | `32 KiB` / `64 KiB` | Instantaneous (`< 1 ms`) | `495` (`8 KiB`) / `924` (`15 KiB`) |
| **16** | `512 KiB` / `1 MiB` | Instantaneous (`1–5 ms`) | `1,820` (`29 KiB`) / `8,008` (`128 KiB`) |
| **20** | `8 MiB` / `16 MiB` | Fast (`~10–50 ms` per circuit) | `4,845` (`78 KiB`) / `38,760` (`620 KiB`) |
| **24** | `128 MiB` / `256 MiB` | Comfortable (`< 1 s` per circuit; ideal QVM upper bound) | `10,626` (`170 KiB`) / `134,596` (`2.1 MiB`) |
| **26** | `512 MiB` / `1 GiB` | Feasible single-worker (`~2–5 s` per circuit) | `14,950` (`239 KiB`) / `230,230` (`3.7 MiB`) |
| **28** | `2 GiB` / `4 GiB` | Upper practical single-worker full-Hilbert ceiling | `20,475` (`328 KiB`) / `376,740` (`6.0 MiB`) |
| **30–40** | `8 GiB` – `8 TiB` (infeasible full-Hilbert) | Requires symmetry-subspace or MPS/tensor-network sim | $\binom{30}{5}=142.5\text{k}$ (`2.3 MiB`); $\binom{40}{6}=3.84\text{M}$ (`61 MiB`) — **exact locally!** |

> **Architectural Insight:** Full gate-level noisy hardware simulation (`cirq-google` QVM + `qsimcirq`) runs cleanly on this M4 Max across **$M \in [12, 24]$ qubits** (and up to $26$ noiseless), while exact noiseless Hamming-weight-preserving (`Dicke` subspace) benchmarks can scale cleanly to **$M \in [30, 40]$** in under 64 MiB RAM.

---

## 3. Compilers, Python Environments & Package Readiness

### Installed Toolchains

| Tool | Location / Version |
| :--- | :--- |
| `uv` | `$HOME/.local/bin/uv` — `0.6.9` (**recommended** env manager) |
| `pyenv` | `/opt/homebrew/bin/pyenv` — `2.9.1` |
| `poetry` | `$HOME/.local/bin/poetry` — `1.8.2` |
| `conda` / `mamba` / `micromamba` | **NOT FOUND** |
| `clang` / `clang++` (`gcc`/`g++` shim) | `/usr/bin/clang` — Apple clang `21.0.0` |
| `cmake` | `/opt/homebrew/bin/cmake` — `4.5.2` |
| `rustc` / `cargo` | `$HOME/.cargo/bin/rustc` — `1.100.0` |
| `brew` | `/opt/homebrew/bin/brew` — `7.0.22` |

### Existing Python Interpreters & Pre-Installed Packages

| Interpreter | Version | Relevant Packages Currently Installed | Suitability |
| :--- | :--- | :--- | :--- |
| Default `python3` (Homebrew via pyenv `system`) | `3.15.3` | `numpy==2.5.5` only | **Do NOT use** — missing `arm64` wheels for `qsimcirq`, `ortools`, `pyqubo`, `openjij`. |
| Homebrew `python3.11` | `3.11.18` | `torch==2.0.1`, `mlx==0.32.2`, `scipy==1.11.2`, `numpy==1.25.1`, `sentence-transformers==2.2.2`, `scikit-learn==1.3.0`, `datasets==4.8.4`, `transformers==4.32.0`, `networkx==3.1` | **Do NOT use** — legacy ML stack; `cirq-core 1.8.0` and `scipy 1.18.1` require `>=3.12`. |
| Homebrew `python3.12` / `uv` `3.12.9` | **`3.12.16` / `3.12.9`** | Clean (none installed globally) | **OPTIMAL TARGET** — 100% pre-built macOS `arm64` wheels across entire stack. |
| `python3.13` (`/usr/local/bin/python3.13`) | `3.13.7` | Clean | Missing `cp313` wheels for `dimod` & `dwave-samplers`. |
| `python3.14` (Homebrew / `uv`) | `3.14.11` / `3.14.9` | Clean | Incompatible with `pyqubo` (`<3.14`). |

### Live PyPI Verification Matrix (macOS `arm64` Pre-Built Wheels)

Verified read-only against PyPI JSON metadata (`pypi.org/pypi/<pkg>/json`):

| Package | Latest PyPI | `requires_python` | macOS `arm64` Wheel on **Python 3.12** | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `cirq-core` | `1.8.0` | `>=3.12.0` | Yes (`pure-py`) | Requires `>=3.12` |
| `cirq-google` | `1.8.0` | `>=3.12.0` | Yes (`pure-py`) | Includes Willow/Sycamore QVM profiles |
| `qsimcirq` | `0.22.1` | `>=3.10.0` | Yes (`cp312-arm64`) | Wheels: `cp310`–`cp314` (NO `cp315`) |
| `qiskit` | `2.6.3` | `>=3.10` | Yes (`abi3-arm64`) | Stable ABI wheel |
| `qiskit-aer` | `0.18.4` | `>=3.11` | Yes (`cp312-arm64`) | Wheels: `cp311`–`cp315` |
| `qiskit-ibm-runtime` | `0.53.0` | `>=3.11` | Yes (`pure-py`) | Optional Tier 1 IBM QPU client |
| `pennylane` | `0.45.1` | `>=3.11` | Yes (`pure-py`) | Optional cross-check framework |
| `dimod` | `0.12.24` | `>=3.11` | Yes (`cp312-arm64`) | Wheels: `cp311,312,314,315` (NO `cp313`) |
| `dwave-samplers` | `1.9.0` | `>=3.11` | Yes (`cp312-arm64`) | Local SA & Tabu baselines (NO `cp313`) |
| `pyqubo` / `openjij` | `1.5.0` / `0.13.0` | `<3.14` / `<3.15` | Yes (`cp312-arm64`) | Optional QUBO/SQA helpers |
| `ortools` | `9.15.6755` | `>=3.9` | Yes (`cp312-arm64`) | CP-SAT exact solver (NO `cp315`) |
| `scipy` | `1.18.1` | `>=3.12` | Yes (`cp312-arm64`) | Requires `>=3.12` |
| `jax` / `jaxlib` | `0.12.2` | `>=3.12` | Yes (`cp312-arm64`) | Fast autodiff / subspace simulation |
| `torch` | `2.16.0` | `>=3.11` | Yes (`cp312-arm64`) | Metal MPS + CPU |
| `sentence-transformers` | `6.3.0` | `>=3.10` | Yes (`pure-py`) | Dense bi-encoder / cross-encoder |
| `rank-bm25` | `0.2.2` | any | Yes (`pure-py`) | Classical BM25 Stage-1 baseline |
| `datasets` | `5.2.0` | `>=3.10.0` | Yes (`pure-py`) | HotpotQA / MuSiQue / 2WikiMultiHopQA |
| `scikit-learn` / `networkx` / `pandas` / `matplotlib` | `1.10.0` / `3.7` / `3.1.2` / `3.11.2` | `>=3.12` | Yes (`cp312-arm64` / `pure-py`) | Graph, metrics, plotting |

---

## 4. GCP & Google Quantum AI Access Audit

### `gcloud` CLI & Project State (Sanitized)

```text
gcloud binary : $HOME/google-cloud-sdk/bin/gcloud (Google Cloud SDK 564.0.0)
Active config : <gcp-config>
Active acct   : <redacted-email>  (authenticated)
Other acct    : <redacted-work-email>    (config: default, project: <redacted-project> — session expired / reauth required)
Active proj   : <gcp-project>             (billingEnabled: true, run.region: asia-northeast3)
ADC json      : ABSENT (~/.config/gcloud/application_default_credentials.json)
Env vars      : GOOGLE_CLOUD_PROJECT=UNSET, GOOGLE_APPLICATION_CREDENTIALS=UNSET, GOOGLE_QUANTUM_PROJECT=UNSET
```

**Visible Projects under `<redacted-email>` (13 total):**
`<gcp-project>` (active), `<redacted-project-2>`, `<redacted-project-a>`, `<redacted-project-b>`, `<redacted-project-c>`, `<redacted-project-d>`, `<redacted-project-e>`, `<redacted-project-f>`, `<redacted-project-g>`, `<redacted-project-h>`, `<redacted-project-3>`, `<redacted-project-i>`, `<redacted-project-j>`.

**Enabled Compute / Cloud APIs on `<gcp-project>`:**
- `compute.googleapis.com` — **ENABLED**
- `run.googleapis.com` — **ENABLED**
- `cloudbuild.googleapis.com` — **ENABLED**
- `artifactregistry.googleapis.com` — **ENABLED**
- `storage.googleapis.com`, `storage-api.googleapis.com`, `storage-component.googleapis.com` — **ENABLED**
- `containerregistry.googleapis.com`, `bigquerystorage.googleapis.com` — **ENABLED**
- `aiplatform.googleapis.com`, `batch.googleapis.com`, `container.googleapis.com` — NOT enabled.
- Other sampled projects: `<redacted-project-2>` has `compute.googleapis.com` enabled; `<redacted-project-a>` and `<redacted-project-f>` have none of these enabled.

### Google Quantum Computing Service (`quantum.googleapis.com`) vs. Public Google Quantum AI Tools

1. **Live Physical Google QPU (`quantum.googleapis.com` / `cirq_google.Engine`):**
   - `gcloud services list --available --project=<gcp-project> --filter="config.name=quantum.googleapis.com"` returned **`Listed 0 items`**.
   - Only third-party GCP Marketplace endpoints appear under `name:quantum` (notably `nvidia-cuquantum-appliance-vmi.endpoints.nvidia-ngc-public.cloud.goog` and `alice-bob-quantum-cloud.endpoints.cloud-prod-0.cloud.goog`).
   - Verified policy: Google's Quantum Computing Service (`quantum.googleapis.com`) has no public self-service tier or commercial price list; physical Willow/Sycamore hardware access requires explicit Google Quantum AI institutional sponsorship and project/email allowlisting.
2. **Publicly Runnable Google Quantum AI Stack (Zero QCS Approval Needed Today):**
   - **`cirq-core` + `cirq-google` (`1.8.0`) + `qsimcirq` (`0.22.1`)** run completely offline locally (or inside containers on GCP Compute Engine / Cloud Run) under Apache 2.0 with **zero cloud credentials**.
   - **`cirq-google` Quantum Virtual Machine (QVM)** ships **authentic public Google hardware calibration snapshots & noise models**:
     - **`willow_pink`**: **105-qubit** Google **Willow** processor architecture (`willow_pink_d7v1-2024_08_16_calibration.json`), enforcing real 2D-grid qubit connectivity, native Google gatesets (`FSimGate` / `CZTargetGateset`), per-qubit/coupler $T_1$/$T_2$ coherence times, single- and two-qubit depolarizing/Pauli gate error rates, and asymmetric readout errors (`zero_error`, `one_error`).
     - **`weber`** and **`rainbow`**: Sycamore-generation public calibration profiles for cross-generation noise comparisons (Sycamore vs. Willow error scaling).
   - Direct Python instantiation (no QCS credentials required):
     ```python
     import cirq_google
     import qsimcirq

     sim_engine = cirq_google.engine.create_default_noisy_quantum_virtual_machine(
         processor_id="willow_pink",
         simulator_class=qsimcirq.QSimSimulator,
     )
     ```
   - Note on `qsimcirq` on Apple Silicon: Uses multi-threaded native `arm64` CPU simulation (CUDA GPU acceleration is Linux/NVIDIA-only; if GPU acceleration via cuStateVec/cuQuantum is ever needed for 28–33 qubits, GCP Compute Engine with an NVIDIA GPU on `<gcp-project>` is already enabled).

---

## 5. Other Quantum Cloud Providers & Credentials Audit

Strictly boolean presence checks (no secret values inspected or recorded):

| Provider | CLI | Auth / Env / Config Status | Live QPU Accessible Today? |
| :--- | :--- | :--- | :--- |
| **Google Quantum AI (QCS)** | `gcloud` present | Authenticated to GCP (`<gcp-project>`), `quantum.googleapis.com` unavailable (`0 items`), ADC absent | **No** (allowlist-only; **use public `cirq-google` QVM instead**) |
| **IBM Quantum** | `ibmcloud`: NOT FOUND | `QISKIT_IBM_TOKEN`, `IBM_QUANTUM_TOKEN`, `IBMQ_TOKEN`: UNSET; `~/.qiskit/*`: ABSENT | **No** *(free 10 min/mo Open Plan on 100+Q Heron QPUs available if user supplies token)* |
| **AWS / Amazon Braket** | `aws` present (`/opt/homebrew/bin/aws`) | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`: UNSET; `~/.aws/credentials`: ABSENT; `~/.aws/config`: PRESENT (`[default] region = ap-northeast-2`); `aws sts get-caller-identity` & `aws braket search-devices`: **session expired (`aws login` required)** | **No** |
| **Microsoft Azure Quantum** | `az` present (`/opt/homebrew/bin/az`) | Authenticated to `"<azure-subscription>"` (`Enabled`, `~/.azure/azureProfile.json`: PRESENT); `Microsoft.Quantum` provider: **`NotRegistered`**; 0 Quantum Workspaces; no `quantum` extension; `AZURE_QUANTUM_*`: UNSET | **No** *(subscription is active; requires explicit user approval to register provider & create workspace for IonQ/Quantinuum/Rigetti credits)* |
| **D-Wave Leap** | `dwave`: NOT FOUND | `DWAVE_API_TOKEN`, `DWAVE_CONFIG_FILE`, `~/.config/dwave/dwave.conf`, `~/.dwave.conf`: UNSET / ABSENT | **No** *(offline `dimod` + `dwave-samplers` SA/Tabu available locally)* |
| **IonQ Direct** | N/A | `IONQ_API_KEY`: UNSET | **No** |
| **LLM / HuggingFace APIs** | N/A | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`: all UNSET | Use open/ungated HF datasets & local `sentence-transformers` models |

---

## 6. Recommended Quantum Execution Stack (Actionable Today)

### Primary Execution Stack — Tier 2 (Verified, Zero Cost, Zero Cloud Approvals, Runs Today)

This stack is maximally credible for gate-model Quantum IR architectures such as `Q-BRIDGE` (native Google `FSimGate` Chiral Counterdiabatic Dicke-QAOA + Chiral CTQW front-end):

1. **Isolated Python 3.12 Environment on `/Volumes/SSD2`** (protects `/` which only has 15 GiB free):
   ```zsh
   export UV_CACHE_DIR=/Volumes/SSD2/.cache/uv
   export HF_HOME=/Volumes/SSD2/.cache/huggingface
   export TORCH_HOME=/Volumes/SSD2/.cache/torch
   uv venv --python 3.12 /Volumes/SSD2/quantum-computing-retrieval/.venv
   ```
2. **Layer A — Google Quantum AI Gate-Model & Hardware-Twin Execution (`cirq-core==1.8.0`, `cirq-google==1.8.0`, `qsimcirq==0.22.1`):**
   - **Exact Noiseless Statevector & Finite-Shot Sampling ($M \in [12, 24]$ qubits):** High-speed multi-threaded C++ `qsimcirq.QSimSimulator` (set `qsim_options=qsimcirq.QSimOptions(cpu_threads=4)` under `GLOBAL_CONCURRENCY <= 2`).
   - **Noisy Hardware-Twin QVM Validation ($M \in [12, 20]$ qubits, optionally up to $24$):** `cirq_google.engine.create_default_noisy_quantum_virtual_machine("willow_pink", simulator_class=qsimcirq.QSimSimulator)` plus Sycamore-class comparison (`weber` / `rainbow`). Validates real 2D-grid qubit routing, native `FSimGate` compilation, realistic Willow calibration noise ($T_1$, 1Q/2Q gate errors, asymmetric readout error), and symmetry post-selection ($\sum x_i = k$).
3. **Layer B — Exact Symmetry-Subspace Scaling Engine (`scipy`, `numpy`, `jax`):**
   - Exploits Hamming-weight conservation to run exact noiseless Dicke-subspace unitary evolution up to $M \in [24, 40], k \in [4, 6]$ ($\binom{40}{6} = 3.84\text{M}$ basis states, `~61 MiB` RAM), bridging the gap beyond the 26-qubit full-Hilbert ceiling.
4. **Layer C — Rigorous Classical Optimization & IR Baselines:**
   - **Exact Global Optimum & TTS Reference:** `ortools` (CP-SAT exact solver).
   - **Classical QUBO / Metaheuristic Baselines:** `dimod` + `dwave-samplers` (`SimulatedAnnealingSampler`, `TabuSampler`) to compare against standard penalty-QUBO formulations.
   - **Real Multi-Hop IR Pipeline & Datasets:** `rank-bm25`, `sentence-transformers` + `torch` (CPU or single-worker MPS when `minsync` is idle), `networkx`, `scikit-learn`, `datasets` (ungated HotpotQA / 2WikiMultiHopQA / MuSiQue).
5. **Optional Cross-Framework Check:** `qiskit==2.6.3` + `qiskit-aer==0.18.4` (enables OpenQASM 3 export and drop-in IBM Quantum hardware portability if a Tier 1 token is later added).

### Optional Tier 1 Upgrade Paths (Require Explicit User Action / Approval)

| Upgrade Option | What It Unlocks | Prerequisite (User Action Required) |
| :--- | :--- | :--- |
| **Tier 1A: GCP Cloud Compute / Cloud Run (`<gcp-project>`)** | Offload heavy multi-seed noisy QVM sweeps or spin up an NVIDIA GPU VM (`cuQuantum` / `qsimcirq` GPU for 28–33Q statevector) | User approval for GCP compute spend (`<gcp-project>` billing is already active; `compute.googleapis.com` & `run.googleapis.com` are already enabled). |
| **Tier 1B: IBM Quantum Open Plan (Free Live QPU)** | **10 min/month free** execution on live 100+ qubit IBM Heron QPUs via `qiskit-ibm-runtime` (no credit card) | User sets `IBM_QUANTUM_TOKEN` from `quantum.ibm.com`. |
| **Tier 1C: Azure Quantum (`<azure-subscription>`)** | Live trapped-ion (IonQ all-to-all, Quantinuum) or Rigetti QPUs with introductory provider credits | User approval to register `Microsoft.Quantum` and provision a Quantum Workspace on the already-authenticated Azure subscription. |
| **Tier 1D: Live Google QCS Hardware (`quantum.googleapis.com`)** | Physical Google Willow/Sycamore execution | Requires Google Quantum AI research sponsorship / project allowlist (not self-service). |
