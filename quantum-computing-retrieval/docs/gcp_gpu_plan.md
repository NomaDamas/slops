# GCP GPU & NVIDIA `cuQuantum` Execution Plan (`<gcp-project>`)

**Audit Date:** 2026-12-27  
**Audit Mode:** Strictly read-only (zero resources provisioned, zero charges incurred)  
**Target Workspace:** `/Volumes/SSD2/quantum-computing-retrieval`  
**Target Budget:** `< $2.00–$5.00` total for Experiment 5 (`20–32Q` full-Hilbert `cuStateVec`, adaptive depth `p = 2..6`, and large-scale noisy `willow_pink` QVM)

---

## Executive Summary & Recommendation

1. **Critical GCE Quota Finding (`GPUS_ALL_REGIONS = 0.0`):** Both `<gcp-project>` and `<redacted-project-2>` (the only billing-enabled projects with Compute Engine enabled under `<redacted-email>`) have a global GCE quota of **`GPUS_ALL_REGIONS = 0.0`**. Even though `<gcp-project>` lists regional `NVIDIA_L4_GPUS = 1.0` and `PREEMPTIBLE_NVIDIA_L4_GPUS = 1.0` across all 7 audited regions, GCE enforces `min(global, regional) = 0` and will reject any GCE GPU VM until `GPUS_ALL_REGIONS` is raised.
2. **Primary Recommended Deployment — Tier B: Cloud Run L4 GPU Job (`us-central1`):**
   - Cloud Run GPU quotas (`run.googleapis.com/nvidia_l4_gpu_allocation_no_zonal_redundancy`) are **completely independent** of GCE's `GPUS_ALL_REGIONS = 0.0` limit.
   - `<gcp-project>` has `billingEnabled: true`, `run.googleapis.com` enabled, active Cloud Run/Cloud Build history since Oct 2026, and `quotaIncreaseEligibility.isEligible = true`. Google Cloud automatically grants **3 NVIDIA L4 GPUs (24 GiB VRAM each, non-zonal redundancy)** in `us-central1`, `europe-west4`, or `asia-southeast1` on first deployment (or via a single quota adjustment if auto-grant does not fire).
   - **Zero idle billing leak:** Billed strictly per second while the job runs (`$1.42/hr` for `1x L4 + 8 vCPU + 32 GiB RAM` in `us-central1`, `$1.05/hr` for `1x L4 + 4 vCPU + 16 GiB RAM`), hard-capped by `--task-timeout=3600s`.
   - **Scale:** Runs full $2^M$ `complex64` statevector via `cuStateVec` up to **$M = 31$ (`16.0 GiB` SV in `24 GiB` L4 VRAM)**, GPU Dicke-subspace up to $M = 32$, and noisy `willow_pink` trajectories at $M = 20, 24$.
   - **Estimated Total Cost:** **`$0.65–$1.75`** end-to-end (20–60 min GPU execution + Cloud Build + same-region Artifact Registry + GCS results).
3. **Critical `qsimcirq` Wheel & Container Finding:**
   - Empirically verified by inspecting the PyPI wheel `qsimcirq-0.22.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` (1.58 MiB): it bundles **CPU-only** libraries (`qsim_avx512.so`, `qsim_avx2.so`, `qsim_sse.so`, `qsim_basic.so`) and **NO** `qsim_cuda.so` or `qsim_custatevec.so`. Calling `qsimcirq.QSimOptions(use_gpu=True)` with the PyPI wheel **always fails with `ValueError`**.
   - Empirically verified NGC `nvcr.io/nvidia/cuquantum-appliance:26.12-x86_64` (5.91 GiB compressed): requires **`CUDA_VERSION=13.5.1` (`NVIDIA_REQUIRE_CUDA=cuda>=13.5`)**, which **breaks** on Cloud Run's host NVIDIA 580.x driver (max CUDA 13.0).
   - **Recommended Container Stack:** `nvidia/cuda:12.6.3-runtime-ubuntu22.04` (`1.42 GiB` compressed) + Python 3.12 + prebuilt `manylinux_2_28_x86_64` PyPI wheels `cuquantum-python-cu12==26.12.0` + `custatevec-cu12==1.16.0` + `cupy-cuda12x==14.3.0` + CPU-only `torch` + `cirq-core==1.8.0` + `cirq-google==1.8.0`. Directly powers `CuStateVecEngine` in `experiments/run_exp5_gcp_cuquantum.py`, matches driver `>= 525.60.13` (works on both Cloud Run 580.x and GCE 550–580 drivers), and stays ~2.6–3.0 GiB compressed.
4. **Optional 32Q Exact Complement & Zero-Wait Backup — Tier C (`c3-highmem-22` AVX-512 CPU):**
   - `<gcp-project>` already has **`C3_CPUS = 24.0`** and **`CPUS_ALL_REGIONS = 32.0`** live today with zero quota requests.
   - A `c3-highmem-22` VM (`22 vCPU` Sapphire Rapids AVX-512, **`176 GiB` RAM**) costs `~$0.47/hr` Spot (`$1.46/hr` On-Demand) and fits **$M = 32$ (`32.0 GiB` `complex64`)** natively using `qsimcirq`'s bundled `qsim_avx512.so`—serving both as a zero-wait backup and an optional `~$0.25–$0.75` single-point `32Q` full-Hilbert verification companion if Cloud Run L4 (24 GiB, max 31Q) is used for the main suite.

---

## 1. GCP Account, Project, Billing & Services Audit

Verified via `gcloud 564.0.0` (core `2026.04.03`, beta `2026.04.03`):

| Item | Verified Value |
| :--- | :--- |
| Active Account | `<redacted-email>` |
| Active Project | `<gcp-project>` (Project Number `<gcp-project-number>`) |
| Billing Status (`<gcp-project>`) | `billingEnabled: true` |
| Required APIs Enabled (`<gcp-project>`) | `compute.googleapis.com`, `run.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`, `storage.googleapis.com`, `serviceusage.googleapis.com` — **ALL ENABLED** |
| Existing GCE VMs / Usage (`<gcp-project>`) | `0` instances, `0` CPUs in use, `0` GPUs in use |
| Existing Artifact Registry (`<gcp-project>`) | `projects/<gcp-project>/locations/asia-northeast3/repositories/<gcp-project>` (`DOCKER`, `STANDARD_REPOSITORY`, `122.9 MB`) |
| Existing GCS Buckets (`<gcp-project>`) | `gs://<gcp-project>_cloudbuild` (`US`, `STANDARD`) |
| Existing Cloud Run Workloads (`<gcp-project>`) | Services: `<internal-service>`, `<internal-service-dev>` (`asia-northeast1`); Jobs: `<internal-job>` (`asia-northeast1`, `asia-northeast3`) |
| Cloud Build History (`<gcp-project>`) | Active & verified (`SUCCESS` builds since `2026-10-20` using `<gcp-project>_cloudbuild`) |
| Active Quota Preference Overrides (`<gcp-project>`) | `[]` (none submitted yet) |

### Cross-Project Read-Only Audit (`<redacted-email>`)

All 13 active projects visible to `<redacted-email>` were audited read-only:

| Project ID | Billing Enabled | `compute` | `run` | `GPUS_ALL_REGIONS` | `CPUS_ALL_REGIONS` (limit / usage) | Usable for GCE GPU Today? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`<gcp-project>`** | **Yes** | **Yes** | **Yes** | **`0.0` / `0.0`** | **`32.0` / `0.0`** | No (Cloud Run L4 GPU & GCE CPU ready) |
| `<redacted-project-2>` | Yes | Yes | No | `0.0` / `0.0` | `32.0` / `2.0` | No |
| `<redacted-project-3>` | Yes | No | No | N/A | N/A | No |
| 10 other projects (`<redacted-project-b>`, `<redacted-project-a>`, `<redacted-project-*>`, `<redacted-project-e>`, `<redacted-project-f>`, `<redacted-project-g>`, `<redacted-project-h>`, `<redacted-project-i>`, `<redacted-project-j>`) | No | — | — | N/A | N/A | No (billing disabled) |

**Conclusion:** Keep all work inside **`<gcp-project>`**; no alternate project has non-zero GCE GPU quota.

---

## 2. GCE Compute & GPU Quota Matrix (`<gcp-project>`)

### Global Project Quotas (`gcloud compute project-info describe --project=<gcp-project>`)

| Global Metric | Limit | Usage | Increase Eligible? | Implication |
| :--- | :---: | :---: | :---: | :--- |
| **`GPUS_ALL_REGIONS`** | **`0.0`** | `0.0` | **`True`** | **Hard-blocks ALL GCE GPU VMs** (both On-Demand and Spot/Preemptible) until raised to `>= 1`. |
| `CPUS_ALL_REGIONS` | `32.0` | `0.0` | `True` | Caps total GCE vCPUs across all regions at 32 (supports `c3-highmem-22` or `n2-highmem-32` today). |
| `IN_USE_ADDRESSES` | `8.0` | `0.0` | `True` | Sufficient for ephemeral external IPs. |

### Regional Quotas Across Audited Regions (`<gcp-project>`)

Every audited region has identical GPU and high-MEM family limits (all `usage = 0.0`):

| Metric | `us-central1` | `us-east1` | `us-west1` | `asia-northeast3` | `asia-northeast1` | `europe-west4` | `asia-southeast1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NVIDIA_L4_GPUS` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| `PREEMPTIBLE_NVIDIA_L4_GPUS` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| `NVIDIA_T4_GPUS` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| `PREEMPTIBLE_NVIDIA_T4_GPUS` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| `NVIDIA_V100_GPUS` / `PREEMPTIBLE_V100` | `1.0` / `1.0` | `1.0` / `1.0` | `1.0` / `1.0` | `1.0` / `1.0` | `1.0` / `1.0` | `1.0` / `1.0` | `1.0` / `1.0` |
| `NVIDIA_A100_GPUS` / `PREEMPTIBLE_A100` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| `NVIDIA_A100_80GB_GPUS` / `PREEMPTIBLE` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| `A2_CPUS` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `C3_CPUS` (Sapphire Rapids AVX-512) | `24.0` | `24.0` | `24.0` | `24.0` | `24.0` | `24.0` | `24.0` |
| `N2_CPUS` (Ice/Cascade Lake AVX-512) | `200.0` | `200.0` | `100.0` | `200.0` | `200.0` | `200.0` | `200.0` |
| `CPUS` | `200.0` | `200.0` | `100.0` | `100.0` | `100.0` | `200.0` | `100.0` |
| `PREEMPTIBLE_CPUS` | `0.0`\* | `0.0`\* | `0.0`\* | `0.0`\* | `0.0`\* | `0.0`\* | `0.0`\* |

\* **Note on `PREEMPTIBLE_CPUS = 0.0`:** In GCP, when a project has never explicitly requested a dedicated `PREEMPTIBLE_CPUS` allocation, Spot VMs automatically fall back to standard `CPUS` / family (`C3_CPUS`, `N2_CPUS`) quotas. However, GCE **GPU** Spot VMs still require `GPUS_ALL_REGIONS >= 1` globally, so L4/T4 GCE Spot VMs cannot launch until `GPUS_ALL_REGIONS` is increased from `0` to `>= 1`. A100 VMs additionally require raising `NVIDIA_A100_GPUS` (or `PREEMPTIBLE_NVIDIA_A100_GPUS`) and `A2_CPUS`.

---

## 3. Cloud Run GPU Jobs Feasibility (`<gcp-project>`)

Verified via `gcloud run jobs create --help`, `gcloud beta quotas info describe`, and `serviceusage.googleapis.com/v1beta1`:

| Capability / Quota | Verified Status on `<gcp-project>` |
| :--- | :--- |
| CLI Support (`gcloud 564.0.0`) | **GA (`gcloud run jobs create/deploy`)** supports `--gpu=1`, `--gpu-type=nvidia-l4`, `--no-gpu-zonal-redundancy`, `--cpu=4..8`, `--memory=16Gi..32Gi`, `--task-timeout` (up to `12h` for GPU jobs), and native GCS FUSE mounts (`--add-volume`, `--add-volume-mount`). |
| `run.googleapis.com/cpu_allocation` | `200,000` milli-vCPU (200 vCPU) per region (`us-central1`, `europe-west4`, `asia-southeast1`, etc.) |
| `run.googleapis.com/mem_allocation` | `400 GiB` (`429,496,729,600` B) per region |
| `NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion` | `quotaIncreaseEligibility.isEligible = true`; pre-first-deploy bucket shows unset/`0` (`details: {}`). Per GCP Cloud Run documentation, **first deployment with `--gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy` in a supported region automatically grants a default quota of 3 L4 GPUs** (Cloud Run Jobs mandate non-zonal redundancy). |
| `NvidiaRtxPro6000GpuAllocNoZonalRedundancyPerProjectRegion` | Listed in `<gcp-project>` (`isEligible: true`, 96 GiB VRAM Blackwell GPU, min `20 vCPU` / `80 GiB` RAM, `$1.31/hr` GPU + compute = `~$3.19/hr`), but requires explicit quota request (no automatic first-deploy grant). |
| Cloud Run GPU Supported Regions | **`us-central1`** (recommended: lowest Tier 1 pricing + co-located with `US` GCS bucket), **`europe-west4`**, **`europe-west1`**, **`asia-southeast1`**. **NOT supported:** `asia-northeast1` (Tokyo) and `asia-northeast3` (Seoul). |
| Host NVIDIA Driver on Cloud Run | **Driver 580.x.x** (supports up to **CUDA 13.0**; full backwards compatibility for CUDA 12.4 / 12.6 / 12.8 / 12.9). Mounted automatically at `/usr/local/nvidia/lib64`. |
| Artifact Registry Co-Location Note | Existing repo `<gcp-project>` is in `asia-northeast3`. Pulling a ~3 GB container cross-region to `us-central1` incurs `~$0.08/GB` (`~$0.24/pull`). In Phase 2, create a dedicated `us-central1` Docker repo (`us-central1-docker.pkg.dev/<gcp-project>/qbridge-gpu`) for `$0.00` same-region Cloud Build push + Cloud Run pull. |

---

## 4. Verified `cuQuantum` / `qsimcirq` Linux `x86_64` Package & Container Audit

### 4.1 Critical Empirical Finding: `qsimcirq` PyPI Wheel Is CPU-Only

We downloaded and inspected the exact PyPI wheel **`qsimcirq-0.22.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`** (`1,653,471` bytes) plus `qsimcirq/__init__.py` and `qsim_simulator.py`:

- Shared objects bundled inside the wheel:
  - `qsimcirq/qsim_avx512.cpython-312-x86_64-linux-gnu.so` (1.02 MB — CPU AVX-512)
  - `qsimcirq/qsim_avx2.cpython-312-x86_64-linux-gnu.so` (1.14 MB — CPU AVX2)
  - `qsimcirq/qsim_sse.cpython-312-x86_64-linux-gnu.so` (0.96 MB — CPU SSE)
  - `qsimcirq/qsim_basic.cpython-312-x86_64-linux-gnu.so` (0.81 MB — CPU fallback)
  - `qsimcirq/qsim_decide.cpython-312-x86_64-linux-gnu.so` (0.23 MB — ISA dispatcher)
- **Missing:** `qsim_cuda*.so` and `qsim_custatevec*.so` are **NOT** present in the PyPI wheel.
- **Verified dispatch behavior (`qsimcirq/__init__.py` + `qsim_simulator.py`):** On a PyPI install, `qsim_gpu` and `qsim_custatevec` resolve to `None`; invoking `qsimcirq.QSimOptions(use_gpu=True)` (with `gpu_mode=0` or `gpu_mode=1`) **always raises `ValueError`**. GPU execution via `qsimcirq` requires either compiling `quantumlib/qsim` from source with `nvcc` + `CUQUANTUM_ROOT` or using NVIDIA's `cuquantum-appliance`.

### 4.2 Verified PyPI GPU Wheel Ecosystem (Python 3.12, Linux `x86_64`)

Queried live from PyPI JSON metadata on `2026-12-27`:

| Package | Latest Version | Python 3.12 Linux `x86_64` Wheel | Wheel Size | Key Dependencies & Driver Req | Verdict |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`cuquantum-python-cu12`** | `26.12.0` | `cp312-manylinux_2_28_x86_64` | `10.62 MiB` | `numpy<3.0,>=1.25`, `custatevec-cu12>=1.16.0`, `nvmath-python>=1.1.0` | **PRIMARY** — direct `cuquantum.bindings.custatevec` |
| **`custatevec-cu12`** | `1.16.0` | `py3-none-manylinux_2_28_x86_64` | `72.36 MiB` | Bundles native `libcustatevec.so` (CUDA 12) | **PRIMARY** — installed automatically with above |
| **`cupy-cuda12x`** | `14.3.0` | `cp312-manylinux_2_28_x86_64` | `158.10 MiB` | `numpy<2.7,>=2.0`, `cuda-bindings<13,>=12.9.0`; CUDA 12 minor compat driver `>=525.60.13` | **PRIMARY** — GPU arrays & custom kernels |
| **`cirq-core` / `cirq-google`** | `1.8.0` | Pure Python (`>=3.12.0`) | `< 5 MiB` | `numpy~=2.3` (`>=2.3,<2.7` cleanly satisfies both `cirq` & `cupy`!) | **PRIMARY** — Willow `willow_pink` calibration & validation |
| `qsimcirq` | `0.22.1` | `cp312-manylinux2014_x86_64` | `1.58 MiB` | **CPU-only** (AVX-512/AVX2/SSE) | CPU cross-check & Tier C AVX-512 only |
| `qiskit-aer-gpu` | `0.18.4` | `cp312-manylinux_2_28_x86_64` | prebuilt | CUDA 12 (`qiskit-aer-gpu-cu12` returns **404 Not Found**) | Not needed (`CuStateVecEngine` is Cirq-native) |
| `pennylane-lightning-gpu` | `0.45.0` | `cp312-manylinux_2_28_x86_64` | prebuilt | Uses `custatevec` | Not needed |

### 4.3 Base Image Comparison: NGC `cuquantum-appliance` vs Slim `nvidia/cuda` Runtime

Inspected live via NGC registry manifests (`nvcr.io/v2/nvidia/cuquantum-appliance`) and Docker Hub manifests (`nvidia/cuda`):

| Candidate Base Image | Compressed Size | CUDA Version | Cloud Run Driver 580.x Compat? | Pros / Cons |
| :--- | :---: | :---: | :---: | :--- |
| `nvcr.io/nvidia/cuquantum-appliance:26.12-x86_64` | `5.91 GiB` (30 layers) | `13.5.1` (`cuda>=13.5`) | **NO (CRASHES!)** | Driver 580.x caps at CUDA 13.0; too large for fast Cloud Run pulls. |
| `nvcr.io/nvidia/cuquantum-appliance:26.12-cuda12.9.2-devel-ubuntu22.04-x86_64` | `7.03 GiB` | `12.9.2` | Yes | Huge (`~18+ GiB` uncompressed); slow Cloud Build push & Cloud Run cold start. |
| `nvcr.io/nvidia/cuquantum-appliance:24.08-x86_64` | `5.38 GiB` | `12.x` | Yes | Older Conda Python / Cirq conflicts with `cirq-google==1.8.0` (`>=3.12`). |
| **`nvidia/cuda:12.6.3-runtime-ubuntu22.04`** (glibc `2.35 >= 2.28`) | **`1.42 GiB`** | **`12.6.3`** | **YES (100%)** | **RECOMMENDED.** Fast Cloud Build (~3–4 min), ~2.6–3.0 GiB compressed final image, exact Python 3.12 + `cirq-google==1.8.0` + `cuquantum-python-cu12==26.12.0` + `cupy-cuda12x==14.3.0`. |
| `nvidia/cuda:12.4.1-runtime-ubuntu22.04` | `1.37 GiB` | `12.4.1` | Yes | Also viable; `12.6.3` matches newer CUDA 12 runtime symbols slightly better. |

### 4.4 Crucial Build Hygiene Notes for Phase 2 (`Dockerfile.gcp` & `.dockerignore`)

1. **Avoid `+2.3 GiB` PyTorch CUDA bloat:** `pyproject.toml` lists `torch>=2.5.0` (only used by `sentence-transformers` for CPU embeddings). Install `torch` first from `https://download.pytorch.org/whl/cpu`, then install `-e .` + `cuquantum-python-cu12==26.12.0` + `cupy-cuda12x==14.3.0` + `numpy>=2.3,<2.7`.
2. **Add `.dockerignore` before `gcloud builds submit`:** Currently no `.dockerignore` exists, while `.venv/` sits inside the workspace root. Exclude `.venv/`, `.pytest_cache/`, `__pycache__/`, `results/`, `docs/`, `.git/` so the build context upload is `< 6 MiB`.
3. **Bake `data/` (`4.4 MiB`) into `/app/data`:** Ensures Exp 5D (`HotpotQA` / `MuSiQue`) runs offline with zero HuggingFace download risk inside Cloud Run.
4. **Compatibility with `exp5-designer` (`experiments/run_exp5_gcp_cuquantum.py`):** `CuStateVecEngine` uses `cuquantum.bindings.custatevec` + `cupy` directly, eliminating any dependency on compiling `qsimcirq` from source.

---

## 5. Exact VRAM Scaling Limits & Memory Budget

Statevector memory for $M$ qubits in `complex64` (8 bytes/amplitude, matching `cuStateVec` & `qsim`):

| Qubits $M$ | Amplitudes $2^M$ | `complex64` Statevector | `complex128` Statevector | T4 (`16 GiB`) | **L4 (`24 GiB`)** | A100 (`40 GiB`) | A100-80G / RTX PRO 6000 (`80–96 GiB`) | `c3-highmem-22` RAM (`176 GiB`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | 1,048,576 | `8 MiB` | `16 MiB` | Fits | **Fits** | Fits | Fits | Fits |
| 24 | 16,777,216 | `128 MiB` | `256 MiB` | Fits | **Fits** | Fits | Fits | Fits |
| 28 | 268,435,456 | `2.0 GiB` | `4.0 GiB` | Fits | **Fits** | Fits | Fits | Fits |
| 29 | 536,870,912 | `4.0 GiB` | `8.0 GiB` | Fits | **Fits** | Fits | Fits | Fits |
| 30 | 1,073,741,824 | `8.0 GiB` | `16.0 GiB` | Fits (`~9.5 GiB`) | **Fits (`~9.5 GiB`)** | Fits | Fits | Fits |
| **31** | **2,147,483,648** | **`16.0 GiB`** | `32.0 GiB` | OOM | **Fits (`~17.5 GiB` in-place)**\* | Fits | Fits | Fits |
| **32** | **4,294,967,296** | **`32.0 GiB`** | `64.0 GiB` | OOM | OOM | **Fits (`~34 GiB`)** | **Fits** | **Fits (`qsim_avx512`)** |
| 33 | 8,589,934,592 | `64.0 GiB` | `128.0 GiB` | OOM | OOM | OOM | Fits (`~66 GiB`) | Fits (`qsim_avx512`) |

\* **VRAM Safety Rule at $M = 31$ on L4 (`24 GiB`):** Baseline CUDA context + `cuStateVec` handle + CuPy pool takes `~1.0–1.5 GiB`. Applying gates in-place (`custatevec.apply_matrix` for 1Q/2Q gates and on-the-fly diagonal CuPy kernel without materializing a separate `float32` cost array of size $2^{31} \times 4\text{ B} = 8\text{ GiB}$) keeps peak VRAM at **`~17.5 GiB <= 24.0 GiB`**. Materializing a separate $2^{31}$ cost vector would push VRAM to `25.5 GiB` (OOM on L4). Note that `cudaMemGetInfo` auto-cap in `run_exp5_gcp_cuquantum.py` safely guards against OOM on any GPU.

---

## 6. Deployment Tiers & Cost Comparison (`us-central1`)

| Tier & Target | Ready Today (`<gcp-project>`)? | Hardware & Max Full-Hilbert $M$ | Unit Pricing (`us-central1`) | Est. Cost (45 min Exp 5 + Build/Storage) | Idle Leak Risk |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **Tier B (PRIMARY): Cloud Run L4 GPU Job** | **YES** (auto-grant 3 L4 on 1st deploy; `isEligible: true`) | `1x NVIDIA L4 (24 GiB)`, `8 vCPU`, `32 GiB RAM` -> **$M = 31$ (`complex64`)** | GPU `$0.6721/hr` + 8 vCPU `$0.5184/hr` + 32 GiB `$0.2304/hr` = **`$1.42/hr`** (`$1.05/hr` at 4 vCPU/16 GiB) | **`$1.07` GPU + `$0.10` Build/AR/GCS = `~$1.17`** (range `$0.65–$1.75`) | **ZERO** (per-second billing; terminates on exit/timeout) |
| **Tier A (Conditional): GCE L4 Spot VM (`g2-standard-8`)** | **BLOCKED** (`GPUS_ALL_REGIONS = 0`; requires quota request to `>=1`) | `1x NVIDIA L4 (24 GiB)`, `8 vCPU`, `32 GiB RAM` -> **$M = 31$** | Spot **`~$0.55/hr`** (`g2-standard-4` Spot `~$0.42/hr`); On-Demand `$0.95/hr` | **`$0.41`–`$0.83`** (max 90 min via `shutdown -h +90` + auto-delete) | Low if `shutdown -h +90` + `--max-run-duration=5400s` |
| **Tier A+ (Conditional): GCE A100 40G Spot (`a2-highgpu-1g`)** | **BLOCKED** (`GPUS_ALL_REGIONS = 0`, `NVIDIA_A100_GPUS = 0`, `A2_CPUS = 0`) | `1x A100 (40 GiB HBM2e)`, `12 vCPU`, `85 GiB RAM` -> **$M = 32$** | Spot **`~$2.20/hr`**; On-Demand `$3.67/hr` | **`$1.65`–`$2.40`** (45–60 min) | Low with `--max-run-duration` |
| **Tier B+ (Optional): Cloud Run RTX PRO 6000 Job** | Requires quota request (`isEligible: true`) | `1x RTX PRO 6000 (96 GiB)`, `20 vCPU`, `80 GiB RAM` -> **$M = 32–33$** | GPU `$1.3148/hr` + 20 vCPU `$1.2960/hr` + 80 GiB `$0.5760/hr` = **`$3.19/hr`** | **`~$1.06`** for a 20-min 32Q add-on run | **ZERO** |
| **Tier C (Zero-Wait Backup / 32Q Add-On): GCE `c3-highmem-22`** | **YES TODAY** (`C3_CPUS = 24`, `CPUS_ALL_REGIONS = 32`) | `22 vCPU` Sapphire Rapids AVX-512, **`176 GiB RAM`** -> **$M = 32$ (`qsim_avx512`)** | Spot **`~$0.47/hr`**; On-Demand `$1.46/hr` | **`$0.25–$0.75`** (30 min 32Q check) or **`$1.00–$2.90`** (2h fallback) | Low with `--max-run-duration=5400s` + `shutdown -h +90` |

### Detailed Cost Breakdown for Recommended Tier B (`us-central1`)

| Cost Component | Formula | Estimated Spend |
| :--- | :--- | :---: |
| Cloud Build (`E2_HIGHCPU_8`, ~6 min, or default free tier `2,500 min/mo`) | `0–6 min × $0.016/min` | `$0.00–$0.10` |
| Artifact Registry (`us-central1`, ~3.0 GiB compressed, deleted after run) | `3 GB × $0.10/GB-mo × (7/30)` (0.5 GB free) | `< $0.06` |
| GCS Results Bucket (`US` standard, `< 50 MB` JSON/CSV checkpoints) | `0.05 GB × $0.02/GB-mo` | `< $0.01` |
| Smoke Test Job (5 min, `1x L4 + 8 vCPU + 32 GiB`) | `300 s × ($0.0001867 + 8×$0.000018 + 32×$0.000002)` | `$0.12` |
| Full Experiment 5 Run (30–60 min, `1x L4 + 8 vCPU + 32 GiB`) | `1,800–3,600 s × $0.0003947/s` | `$0.71–$1.42` |
| **Total Estimated Spend (Tier B Primary)** | **All-in** | **`$0.85–$1.71`** |
| Optional Tier C `c3-highmem-22` Spot 32Q Single-Point Add-On (30 min) | `0.5 hr × $0.47/hr` (or `$1.46/hr` On-Demand) | `+$0.24–$0.73` |
| **Combined Grand Total (Tier B 31Q GPU + Optional Tier C 32Q Verification)** | **Well under `$2–$5` cap** | **`$1.10–$2.44`** |

---

## 7. Phase-2 Execution Runbook (NOT Executed Yet — Awaits Approval & `exp5-designer`)

### Step 1: Prepare GPU Image & `.dockerignore`
Create `.dockerignore` (excluding `.venv`, `.pytest_cache`, `__pycache__`, `results`, `docs`, `.git`) and update `Dockerfile.gcp` to use `nvidia/cuda:12.6.3-runtime-ubuntu22.04` + Python 3.12 + CPU `torch` + `cuquantum-python-cu12==26.12.0` + `cupy-cuda12x==14.3.0` + `COPY data /app/data`.

### Step 2: Same-Region Artifact Registry & Cloud Build (`us-central1`)
```bash
gcloud artifacts repositories create qbridge-gpu \
  --project=<gcp-project> \
  --location=us-central1 \
  --repository-format=docker

gcloud builds submit /Volumes/SSD2/quantum-computing-retrieval \
  --project=<gcp-project> \
  --region=us-central1 \
  --machine-type=e2-highcpu-8 \
  --config=cloudbuild.gcp.yaml
```

### Step 3: Create & Execute Cloud Run L4 GPU Job (with GCS Output Mount)
```bash
gcloud storage buckets create gs://<gcp-bucket> \
  --project=<gcp-project> \
  --location=us-central1 \
  --uniform-bucket-level-access

gcloud run jobs deploy qbridge-exp5-gpu \
  --project=<gcp-project> \
  --region=us-central1 \
  --image=us-central1-docker.pkg.dev/<gcp-project>/qbridge-gpu/qbridge:exp5 \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --cpu=8 \
  --memory=32Gi \
  --max-retries=0 \
  --task-timeout=3600s \
  --add-volume=name=exp5-out,type=cloud-storage,bucket=<gcp-bucket> \
  --add-volume-mount=volume=exp5-out,mount-path=/mnt/results \
  --command=python3 \
  --args="experiments/run_exp5_gcp_cuquantum.py,--mode,full,--max-qubits,auto,--output-dir,/mnt/results"

gcloud run jobs execute qbridge-exp5-gpu \
  --project=<gcp-project> \
  --region=us-central1 \
  --wait
```

### Step 4: Retrieve Results & Clean Up Immediately
```bash
gcloud storage cp "gs://<gcp-bucket>/*" /Volumes/SSD2/quantum-computing-retrieval/results/
gcloud run jobs delete qbridge-exp5-gpu --project=<gcp-project> --region=us-central1 --quiet
gcloud artifacts repositories delete qbridge-gpu --project=<gcp-project> --location=us-central1 --quiet
```

### Contingency Path (If Cloud Run L4 Auto-Grant Does Not Trigger)
1. Request Cloud Run L4 quota (`NvidiaL4GpuAllocNoZonalRedundancyPerProjectRegion=3` in `us-central1`) **and** GCE global GPU quota (`GPUS-ALL-REGIONS-per-project=1`) simultaneously via `gcloud beta quotas preferences create` or IAM & Admin -> Quotas.
2. If GCE `GPUS_ALL_REGIONS=1` approves first (often automatic for 1 L4), launch a Tier A Spot `g2-standard-8` VM with `--provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=5400s` and startup dead-man switch `shutdown -h +90`.
3. If both GPU quota approvals enter multi-hour manual review, execute Tier C (`c3-highmem-22`, 22 vCPU AVX-512, 176 GiB RAM, `--max-run-duration=5400s`) immediately using already-approved `C3_CPUS=24` quota.
