# Remote GPU Environment & Direct Programmatic Dataset Downloadability Audit

**Prepared by:** `data-empiricist`  
**Audit Timestamp:** 2026-12-27 (UTC+9)  
**Target Compute Node:** `ssh gpu` (`marker-multi-gpu-server-01`)

---

## Executive Summary

1. **Compute Node Status:** `ssh gpu` (`marker-multi-gpu-server-01`) is **online, fast, and ready**, featuring **3× NVIDIA RTX PRO 6000 Blackwell (96 GiB VRAM each)**, a 64-thread Threadripper PRO CPU, and **189 GiB available system RAM**. `ssh lab` (`100.127.107.126`) timed out and is **unreachable**.
2. **Critical Storage Rule:** `/` (8.3 GB free) and `/data` (15 GB free, where `$HOME=/data/home/hyunwook` resides) are at **100% capacity** — **NEVER write datasets, virtualenvs, or caches to `/tmp`, `/var/tmp`, or `~`**. Use **`/data1/hyunwook/` (67 GB free, writable)** as the primary workspace (with `UV_CACHE_DIR=/data1/hyunwook/.uv_cache` and `TMPDIR=/data1/hyunwook/tmp`), plus `/data2/hyunwook/` (24 GB free) and `/dev/shm` (39 GB RAM-backed tmpfs, ephemeral only).
3. **Software Readiness:** `/usr/local/bin/uv` is installed, outbound HTTPS to Zenodo returns `200 OK`, and existing user virtualenvs confirm Blackwell CUDA PyTorch works natively (`torch 2.16.0+cu132` and `torch 2.9.1+cu128`, `cuda=True`). We should create a clean isolated venv inside `/data1/hyunwook/micro_manifold_exp/.venv` without mutating existing user environments.
4. **Top Zero-Auth Immediately Downloadable Real Datasets:**
   - **High-Energy Physics (Real & Benchmark Jets):** **MOD CMS 2011A Real LHC Jets** (`zenodo.3340205`, 18 shards × 106 MB = 1.89 GB; single shard = 106 MB), **JetNet30** (`zenodo.6975118`, 416 MB total across `g, q, t, w, z.hdf5`, verified `200 OK` directly from `gpu`), **JetNet150** (`zenodo.6975117`, 2.03 GB), **Top Tagging** (`zenodo.2603256`, 1.65 GB).
   - **Real Quantum Hardware & Tomography:** **Brydges et al. (2019) Trapped-Ion Randomized Measurements** (`zenodo.2527010`, **2.18 MB**), **Google Sycamore d=3/5 Surface Code** (`zenodo.6804040`, **300.88 MB**), **Harvard 289-atom Rydberg MIS** (`zenodo.6462687`, **566 MB**), **Barreto & Lidar CSST Shadow Tomography** (`zenodo.18625394`, **914 MB**), **Google Willow 105Q d=3/5/7** (`zenodo.13273331`, 5.45 GB shard; avoid the 62 GB `d29` file).
   - **Bell Test & Atomic/Condensed Matter:** **Delft NV-Spin Loophole-Free Bell Test** (`4TU 12703235`, **0.15 MB**!), **QM9** (`Figshare 978904`, **86.59 MB**), **$\text{CsV}_3\text{Sb}_5$ STM** (`zenodo.10076422`, **126 MB** raw zip).
5. **Access Blockers Discovered (Avoid for Zero-Friction Execution):**
   - **Dryad (`10.5061/dryad.k6t1rj8`, Sycamore RCS):** Metadata API works, but direct file download returns `HTTP/2 401` (requires Dryad API auth token).
   - **Harvard Dataverse (`10.7910/DVN/BDCTRX`, 219-atom Rydberg):** Returns `HTTP 403` / AWS WAF challenge to scripted API clients.
   - **NIST Bell Test (`nist.gov/programs-projects/bell-test-research-software-and-data`):** Legacy page returns `HTTP 404`.

---

## 1. Remote Server Hardware, Storage & Software Audit

### 1.1 Compute & Memory (`ssh gpu` → `marker-multi-gpu-server-01`)

| Resource | Specification / Live Snapshot | Operational Notes |
| :--- | :--- | :--- |
| **Host / User** | `marker-multi-gpu-server-01` (`hyunwook`), uptime 119 days, load avg `23.76` | Multi-user shared research server |
| **GPU 0** | `NVIDIA RTX PRO 6000 Blackwell` (97,887 MiB) — 16,354 MiB used (**~81.5 GiB free**), 99% util | 2 active Python jobs |
| **GPU 1** | `NVIDIA RTX PRO 6000 Blackwell` (97,887 MiB) — 31,850 MiB used (**~66.0 GiB free**), 100% util | 1 active Python job |
| **GPU 2 (Recommended)** | `NVIDIA RTX PRO 6000 Blackwell` (97,887 MiB) — 8,187 MiB used (**~89.7 GiB free**), 99% util | Highest free VRAM (~90 GiB); set `CUDA_VISIBLE_DEVICES=2`. Note: shared GPU utilization is high, so keep batch footprints polite (<40 GiB) and verify wall-clock timing. |
| **Driver / CUDA** | NVIDIA Driver `580.173.02`, CUDA `13.0` (`nvcc` system 12.0; venvs verified with `cu128` & `cu132`) | Blackwell architecture (`sm_120`) requires modern PyTorch (`>=2.7` / `cu128` or `cu132`) |
| **CPU** | AMD Ryzen Threadripper PRO 5975WX — **32 cores / 64 threads** | Fast parallel CPU TDA (`ripser`/`gudhi`) and HDF5 preprocessing |
| **System RAM** | **377 GiB total**, **189 GiB available** (52 GiB free + 137 GiB reclaimable cache) | Easily holds tens of thousands of jets/bitstrings and pairwise distance matrices in RAM |
| **`ssh lab`** | `100.127.107.126:22` — Operation timed out | **Unreachable**; do not rely on `lab` |

### 1.2 Storage & Writable Mounts (Strict Safety Guidelines)

| Mount Point | Filesystem | Total | Used | **Available** | Writable by `hyunwook`? | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`/data1/hyunwook`** | `gpu03:/data1` | 13T | 13T | **67 GB** | **YES** | **PRIMARY WORKSPACE** (`/data1/hyunwook/micro_manifold_exp/`). Put datasets, venv, `UV_CACHE_DIR`, and `TMPDIR` here! |
| **`/data2/hyunwook`** | `gpu03:/data2` | 13T | 13T | **24 GB** | **YES** | Secondary overflow workspace if needed. |
| **`/dev/shm`** | `tmpfs` (RAM) | 189G | 150G | **39 GB** | **YES** | Fast ephemeral scratch only; must delete files on exit. |
| `/data/home/hyunwook` (`~`) | `gpu02:/data` | 1.9T | 1.8T | **15 GB** | YES (DO NOT USE) | **100% full** (`~/.cache` alone is 46 GB). **Do NOT write data or venvs here.** |
| `/` (`/tmp`, `/var/tmp`) | `/dev/nvme0n1p2` | 1.8T | 1.7T | **8.3 GB** | YES (DO NOT USE) | **100% full**. Always export `TMPDIR=/data1/hyunwook/tmp` before unpacking archives or running `uv`. |

### 1.3 Python Environments & Outbound Network

- **System Python:** `/usr/bin/python3` (Python `3.12.3`) — bare installation (no `torch`/`numpy`/`scipy`/`sklearn`/`ripser`/`ot`/`h5py`).
- **Package Manager:** `/usr/local/bin/uv` is installed globally.
- **Verified Existing User Environments (DO NOT MUTATE; confirms Blackwell CUDA support):**
  - `/data/home/hyunwook/dialogue-jepa/.venv`: Python `3.11.15`, `torch 2.16.0+cu132 (cuda=True)`, `numpy 2.4.6`, `scipy 1.17.1`, `matplotlib 3.11.2`.
  - `/data/home/hyunwook/tgr/.venv`: Python `3.11.15`, `torch 2.9.1+cu128 (cuda=True)`, `numpy 1.26.4`, `scipy 1.17.1`, `h5py 3.16.0`, `matplotlib 3.11.2`.
- **Recommended Environment Setup (Zero Risk to Existing Work):**
  - Create a dedicated isolated environment on `/data1/hyunwook/micro_manifold_exp/.venv` using:
    ```bash
    export UV_CACHE_DIR=/data1/hyunwook/.uv_cache
    export TMPDIR=/data1/hyunwook/tmp
    mkdir -p /data1/hyunwook/micro_manifold_exp "$UV_CACHE_DIR" "$TMPDIR"
    ```
  - Install `torch` (matching `cu128` index) + `numpy scipy scikit-learn h5py pot ripser persim gudhi matplotlib pandas` (total footprint ~3–4 GB on `/data1`).
- **Outbound Internet from `gpu`:**
  - `https://zenodo.org` → **`HTTP/1.1 200 OK`**; direct file HEAD test (`JetNet30 g.hdf5`) → **`HTTP/1.1 200 OK` (`content-length: 87919040`)**.

---

## 2. Direct Programmatic Dataset Downloadability Matrix

All records were queried via live REST APIs (`Zenodo`, `Figshare`, `4TU.ResearchData`, `Dryad`, `Harvard Dataverse`, `NIST RMM`). Zero gigabytes were downloaded during this audit.

### 2.1 Tier A — Zero-Auth, Fast, Directly Downloadable (Recommended for Immediate Experiments)

| Dataset | Domain | Format | Total Size (Selectable Subset) | Direct Programmatic Download URL(s) | Auth / Friction |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MOD CMS 2011A Real LHC Jets** (`zenodo.3340205`) | **Real LHC $pp$ collision jets** ($\sqrt{s}=7\text{ TeV}$, $p_T>375\text{ GeV}$) | `.h5` (HDF5, 18 shards) | **1.89 GB** total (**106 MB / shard**) | `https://zenodo.org/api/records/3340205/files/CMS_Jet300_pT375-infGeV_0_compressed.h5/content` (shards `0`–`17`) | **None (`200 OK`)** — 1–3 shards fetch in seconds |
| **JetNet30** (`zenodo.6975118`) | Simulated ~1 TeV LHC jets (`g, q, t, w, z`, 30 particles/jet) | `.hdf5` (5 files) | **416.27 MB** total (~81–84 MB/class) | `https://zenodo.org/api/records/6975118/files/{g,q,t,w,z}.hdf5/content` | **None (`200 OK` verified from `gpu`)** |
| **JetNet150** (`zenodo.6975117`) | Simulated ~1 TeV LHC jets (150 particles/jet) | `.hdf5` (5 files) | **2.03 GB** total (~393–410 MB/class) | `https://zenodo.org/api/records/6975117/files/{g,q,t,w,z}150.hdf5/content` | **None (`200 OK`)** |
| **Top Quark Tagging** (`zenodo.2603256`) | Boosted hadronic top vs. QCD jets (up to 200 constituents) | `.h5` (3 splits) | **1.65 GB** total (`test.h5` = **331.7 MB**) | `https://zenodo.org/api/records/2603256/files/{val,test,train}.h5/content` | **None (`200 OK`)** |
| **Brydges et al. (2019) Trapped-Ion** (`zenodo.2527010`) | **Real 10–20 qubit $^{40}\text{Ca}^+$ trapped-ion** randomized measurements | `.zip` (`.csv` files) | **2.18 MB** | `https://zenodo.org/api/records/2527010/files/Data_aau4963_Updated.zip/content` | **None (`200 OK`)** — instant download |
| **Google Sycamore Surface Code** (`zenodo.6804040`) | **Real Sycamore** distance-3/5 QEC syndrome bitstrings | `.zip` | **300.88 MB** | `https://zenodo.org/api/records/6804040/files/google_qec3v5_experiment_data.zip/content` | **None (`200 OK`)** |
| **Harvard 289-atom Rydberg MIS** (`zenodo.6462687`) | **Real 289-atom Rydberg array** bitstrings & tables | `.zip` / `.xlsx` (16 files) | **566.00 MB** total (`FigureS8.zip` = **17.5 MB**, `FigureS5_and_S6.zip` = **401.7 MB**) | `https://zenodo.org/api/records/6462687/files/FigureS5_and_S6.zip/content` (and `FigureS8.zip`, etc.) | **None (`200 OK`)** |
| **Barreto & Lidar CSST Shadows** (`zenodo.18625394`) | Compressed-sensing shadow tomography benchmarks | `.tar.gz` | **914.12 MB** | `https://zenodo.org/api/records/18625394/files/csst_data_v1.0.1.tar.gz/content` | **None (`200 OK`)** |
| **Delft NV-Spin Bell Test** (`4TU 12703235`, Hensen 2015) | **Real 1.3 km loophole-free** electron-spin Bell test raw trials | `.zip` | **0.15 MB** | `https://data.4tu.nl/file/e8cf2991-3153-48ad-b67d-dfd7d7d97fd3/289c4850-6ed5-45a3-8b19-de8671f873a8` | **None (`200 OK`)** — instant download |
| **QM9 Molecular Dataset** (`Figshare 978904`) | 133,885 organic molecules + 19 DFT quantum properties | `.xyz.tar.bz2` | **86.59 MB** total (`dsgdb9nsd.xyz.tar.bz2` = **82.15 MB**) | `https://ndownloader.figshare.com/files/3195389` | **None (`200 OK`)** |
| **$\text{CsV}_3\text{Sb}_5$ Kagome STM** (`zenodo.10076422`) | **Real STM/STS** spectroscopy of kagome metal | `.zip` + `.mph`/`.opju` | **356.88 MB** total (`Raw-data.zip` = **126.39 MB**) | `https://zenodo.org/api/records/10076422/files/Raw-data.zip/content` | **None (`200 OK`)** |

### 2.2 Tier B — Downloadable but Large (Use Selectively Due to 67 GB `/data1` Free Budget)

| Dataset | Total Size | Selective Smallest Useful File | Direct URL | Disk Caution |
| :--- | :--- | :--- | :--- | :--- |
| **Google Willow Surface Code** (`zenodo.13273331`) | **107.3 GB** (4 zips) | `google_105Q_surface_code_d3_d5_d7.zip` (**5.45 GB**) | `https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content` | **DO NOT** download `d29.zip` (62 GB) or `set1` (28.8 GB); only the 5.45 GB 105Q zip fits comfortably on `/data1`. |
| **ARPESNet** (`zenodo.12648783`) | **9.86 GB** (5 files) | `test_imgs.pt` (**2.50 MB**), `test_data.zip` (**3.83 GB**) | `https://zenodo.org/api/records/12648783/files/test_imgs.pt/content` | Avoid `train_data.zip` (6.03 GB) unless specifically selected as primary experiment. |

### 2.3 Tier C — Programmatic Download Blockers (Avoid Without Manual Auth/Browser)

| Dataset | API / Endpoint Checked | Exact Blocker Observed |
| :--- | :--- | :--- |
| **Google Sycamore RCS** (`10.5061/dryad.k6t1rj8`) | `https://datadryad.org/api/v2/files/<id>/download` (37 files, 12.7 GB total; e.g., `n12_m14.tar.gz` 162 MB, `n53_m14.tar.gz` 1.98 GB, `readout_raw_data.tar.gz` 27.3 MB) | Metadata API returns `200 OK`, but raw file download returns **`HTTP/2 401 Unauthorized`** from `gpu` (Dryad v2 download endpoint requires bearer token / interactive browser session). |
| **Harvard 219-atom Rydberg** (`10.7910/DVN/BDCTRX`) | `https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/BDCTRX` | Returns **`HTTP 403 Forbidden`** to scripted Python clients and `HTTP/2 301` behind `awselb/2.0` WAF to `curl`. Do **not** rely on unattended download unless fetched manually via browser or Dataverse API key. |
| **NIST Loophole-Free Bell Test** (Shalm 2015) | `https://www.nist.gov/programs-projects/bell-test-research-software-and-data` | Legacy URL returns **`HTTP 404 Not Found`**; not indexed as a single downloadable bundle on `data.nist.gov/rmm`. Use Delft 4TU (`0.15 MB`) if a real Bell-test dataset is needed. |

---

## 3. Recommended Ready-to-Run Dataset Combinations for the RTX PRO 6000 Experiment

Based on **zero-auth availability**, **compact footprint (<2 GB on `/data1/hyunwook`)**, and **genuine GPU-compute leverage**:
1. **LHC Real vs. Multi-Prong Jet Stratification & Local Singularity Audit (~630 MB total):**
   - **Real CMS 2011A Jets** (2 shards of `zenodo.3340205`, ~212 MB) + **JetNet30** (`zenodo.6975118`, 416 MB: `g, q, t, w, z`) — all `.hdf5`, immediately downloadable via Zenodo `200 OK`, ideal for GPU-batched Sinkhorn/exact EMD, multi-scale GRIDE, local punctured-annulus cohomology singularity scores, and score/diffusion-based LID.
2. **Real Quantum Hardware Cross-Regime Benchmark (~869 MB total):**
   - **Google Sycamore d=3/5 Surface Code** (`zenodo.6804040`, 301 MB) + **Harvard 289-atom Rydberg MIS** (`zenodo.6462687`, 566 MB) + **Brydges 2019 Trapped-Ion** (`zenodo.2527010`, 2.2 MB) + **Delft NV Bell Test** (`4TU 12703235`, 0.15 MB) — all zero-auth, fast, and directly comparable against matched chaotic/Haar/Porter–Thomas GPU-generated null controls!
