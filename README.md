# Micro-Manifold Lab: Empirical Discovery of Whitney Stratification & IRC Singularities in Real LHC Collider Jets

> **Does the Single Smooth Manifold Hypothesis hold in the microscopic world?**  
> This repository contains the complete, 100% reproducible codebase, verified empirical metrics, publication-grade figures, and Phase 1–2 theoretical/audit reports testing the **Single Smooth Manifold Hypothesis** vs. the **Emergent & Stratified Effective Manifold Hypothesis ($H_3$)** on real LHC proton–proton collision data (**MOD CMS 2011A Open Data**, $\sqrt{s}=7\text{ TeV}$) and controlled multi-prong benchmark jets (**JetNet30**).

---

## 한국어 요약 (Korean Executive Summary)

본 연구 저장소는 **미시세계(microscopic world)에서 단일 매끄러운 다양체 가설(Single Smooth Manifold Hypothesis)이 성립하는지, 아니면 특이점을 포함한 층화 공간(Whitney-stratified space)으로 붕괴하는지**를 실제 LHC 양성자–양성자 충돌 데이터(**CMS 2011A Open Data** + **Pythia 6 SIM/GEN**)와 다중-프롱 제트(**JetNet30**: $q, g, W, Z, t$) 위에서 세 가지 독립적 기하·위상 추정기(100% Exact LP EMD Local GRIDE, On-Shell Exact-`jacrev` FLIPD & Stańczuk Normal-Bundle SVD, Punctured-Annulus Local Persistent Homology)로 실증 검증한 결과입니다.

### 핵심 실증 발견 (3대 캘리브레이션 전부 통과 후 도출)
1. **단일 매끄러운 다양체 가설의 압도적 기각 ($H_{1a}$):** 매끄러운 단일 다양체 귀무가설($H_{0,\mathrm{smooth}}$) 대비 스케일 불변 상대분산($\mathrm{CV}^2 = \sigma^2/\mu^2$) 비율이 **실제 CMS 2011A 데이터에서 $8.36\times$ (원시 분산비 $54.27\times, p=5.0\times 10^{-4}$)**, **JetNet30 Exact-LP EMD에서 $7.64\times$ (원시 $25.90\times$)**, **평균 일치 On-Shell FLIPD에서 $16.08\times$ (원시 $15.55\times$)**로 압도적으로 기각됨.
2. **최적수송(EMD) 공간과 대수적 불변량(EFP) 공간 사이의 물리적 층화 역전(Stratification Inversion) 발견:**
   - **Exact-LP EMD 공간:** 1-프롱 쿼크/글루온의 초공선(UV) 연성 복사가 작은 스케일 $Q$에서 높은 프랙탈 차원을 형성하여 **$q(11.58) > g(11.11) > W(9.21) > Z(8.99) > t(7.50)$** (Kruskal–Wallis $p = 2.19\times 10^{-168}$, **비지도 Top vs. QCD AUROC = `0.868`**).
   - **IRC-safe EFP 공간 (On-Shell FLIPD & Stańczuk SVD):** 고정 스케일 확산은 3-프롱 탑 쿼크의 독립 다체 각도 불변량을 포착하여 **$t(5.05 / 5.55) \gg q,g,W,Z(3.68\text{–}4.19)$** (**비지도 Top vs. QCD AUROC = `0.874`**, 두 추정기 간 반상관 $\rho_S = -0.361, p = 1.23\times 10^{-77}$).
3. **검출기 해상도 거칠어짐($H_{1c}$)의 결정적 실증:** JetNet30에 CMS 열량계 격자($0.087\times 0.087$) 스미어링을 적용하면 1-프롱 UV 연성 복사가 타워로 병합되어 EMD 차원이 $9.42 \to 5.48$로 급락하고 층화 순서가 **$t(6.36) > g(5.08) > q/W/Z(4.83)$**로 완벽히 역전됨. 실제 CMS 데이터(`12.34`, `FLIPD=5.13`)는 Geant4 SIM(`13.86`, `5.04`)과 일관되며, GEN 진리값 대비 EMD 스케일 $Q_8$를 $+65\%$ 상향 이동시킴.
4. **실제 LHC 데이터에서의 국소 위상-IRC 결합 및 한계 ($H_{1b}$):** 실제 CMS 2011A 데이터에서 국소 구멍난 환(punctured-annulus) 지속 호몰로지가 **제트 질량과 입자 수를 통제한 후에도** 2-프롱 분할 변수 $\tau_{21}$과 강하게 결합됨 ($\rho_{\mathrm{partial}} = -0.3235, p = 4.38\times 10^{-16}$). 단, $d\approx 9$–$12$ 고차원에서는 $k=48$ 유한 표본 희소성으로 인해 단순 구면 귀무모형 대비 단독 특이점 탐지 한계가 존재함도 정직하게 규명.

---

## Verified Headline Results (`results/summary_metrics.json`)

| Metric / Test | Dataset / Target | Verified Value |
| :--- | :--- | :--- |
| **Calibration #1:** Sinkhorn vs. Exact LP EMD (`124,750` pairs) | JetNet30 $500\times 500$ | Pearson $r = 0.9797$, Spearman $\rho = 0.9788$ |
| **Calibration #2:** On-Shell Exact-`jacrev` FLIPD / Stańczuk SVD | Smooth $d \in \{3,6,10,15\} \subset \mathbb{R}^{34}$ | FLIPD: `3.25, 6.32, 10.29, 15.26` (MAE `0.28`); SVD: `3.12, 6.03, 10.00, 15.00` (MAE `0.04`) |
| **Calibration #3:** Punctured-Annulus Local Homology | Intersecting 2D planes in $\mathbb{R}^5$ | Singularity AUROC $= \mathbf{0.9999}$ |
| **UoM Scale-Invariant $\mathrm{CV}^2$ (Raw Var) Ratio** vs. $H_{0,\mathrm{smooth}}$ | Real CMS 2011A Data (Exact-LP EMD) | **$8.36\times$** (raw $54.27\times$, $p = 5.0\times 10^{-4}$) |
| **UoM Scale-Invariant $\mathrm{CV}^2$ (Raw Var) Ratio** vs. $H_{0,\mathrm{smooth}}$ | JetNet30 (Exact-LP EMD / On-Shell FLIPD) | **$7.64\times$** (raw $25.90\times$) / **$16.08\times$** (raw $15.55\times$, $p = 5.0\times 10^{-4}$) |
| **Unsupervised Top vs. QCD ($q/g$) AUROC** ($N=1{,}500$ landmarks) | JetNet30 (`+FLIPD` / `-Exact-GRIDE`) | **`0.874`** / **`0.868`** |
| **Real LHC IRC Partial Correlation** (ctrl. mass & $n_{\mathrm{const}}$) | Real CMS 2011A Data ($\tau_{21}$ vs. $\mathcal{S}_{\mathrm{topo}}$) | $\rho_{\mathrm{partial}} = \mathbf{-0.3235}$ ($p = 4.38\times 10^{-16}$) |

---

## Publication Figures

| Figure | Description |
| :--- | :--- |
| [`figures/fig1_calibration_panel.png`](figures/fig1_calibration_panel.png) | 3-panel calibration audit (Sinkhorn vs. Exact LP EMD, On-Shell FLIPD & Stańczuk SVD recovery, Toy Whitney singularity AUROC). |
| [`figures/fig2_jetnet_stratification.png`](figures/fig2_jetnet_stratification.png) | Scale-resolved Exact-LP GRIDE, cross-estimator prong stratification ($q,g,W,Z,t$), and EMD-vs-EFP anti-concordance scatter ($\rho_S=-0.361$). |
| [`figures/fig3_irc_singularities_topology.png`](figures/fig3_irc_singularities_topology.png) | Exact-LP punctured-annulus local homology across classes/CMS/nulls, IRC $\tau_{21}/\tau_{32}$ coupling, and unsupervised ROC curves. |
| [`figures/fig4_cms_detector_smearing_h1c.png`](figures/fig4_cms_detector_smearing_h1c.png) | $H_{1c}$ detector resolution audit: Real CMS 2011A Data vs. SIM vs. GEN + JetNet30 Truth vs. Calorimeter-Smeared inversion. |
| [`figures/fig5_normal_bundle_spectra.png`](figures/fig5_normal_bundle_spectra.png) | Stańczuk Normal-Bundle SVD singular-value spectra across JetNet classes, Real CMS Data, and $H_{0,\mathrm{smooth}}$. |

---

## Datasets & Reproducibility

All datasets are 100% public, zero-authentication Zenodo HDF5 archives (excluded from git via `.gitignore`; programmatically fetched by `src/download_data.py`):
- **JetNet30 (`g, q, w, z, t.hdf5`, 416 MB):** `doi:10.5281/zenodo.6975118`
- **MOD CMS 2011A Real LHC Open Data Jets (`CMS_Jet300_pT375-infGeV_0_compressed.h5`, 107 MB):** `doi:10.5281/zenodo.3340205`
- **MOD CMS 2011A Pythia 6 MC SIM & GEN (`SIM470..._5` & `GEN470..._6`, 333 MB):** `doi:10.5281/zenodo.3341419`

### Exact Reproduction Commands
```bash
# 1. Fetch public datasets (~855 MB total)
export EXP_BASE_DIR=/path/to/workspace
export EXP_DATA_DIR=$EXP_BASE_DIR/data
python src/download_data.py

# 2. Stage B+C (Pure CPU, 100% fork-safe Exact LP EMD + GRIDE + Ripser local topology)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u src/run_stage_bc_cpu.py

# 3. Stage A + Merge (GPU On-Shell Exact-jacrev FLIPD + Stanczuk SVD + Figures)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python -u src/run_stage_a_gpu_merge.py
```

---

## Repository Structure

```text
micro-manifold-lab/
├── README.md
├── .gitignore
├── src/
│   ├── download_data.py          # Zero-auth Zenodo HDF5 downloader + SHA256 manifest
│   ├── data_loaders.py           # JetNet30 & MOD CMS 2011A Data/SIM/GEN HDF5 loaders
│   ├── jet_features.py           # Symmetry quotienting, calorimeter smearing, IRC obs, EFP basis, nulls
│   ├── emd_gride.py              # GPU Sinkhorn-EMD, Exact LP EMD calibration, Multi-scale GRIDE
│   ├── diffusion_lid.py          # EDM denoiser, Exact-jacrev FLIPD, Stanczuk Normal-Bundle SVD
│   ├── local_topology.py         # Punctured-annulus Ripser local persistent homology + toy check
│   ├── plotting.py               # 300 DPI PNG + vector PDF publication figure suite
│   ├── run_stage_bc_cpu.py       # Fork-safe 44-thread Exact LP EMD + GRIDE + Ripser stage
│   ├── run_stage_a_gpu_merge.py  # GPU On-Shell FLIPD + Stanczuk SVD + merge & plotting stage
│   ├── run_refined.py            # Unified single-script refined reference implementation
│   └── run_all.py                # Initial full-GPU Sinkhorn + diffusion + topology reference pipeline
├── results/
│   └── summary_metrics.json      # Complete verified metrics, p-values, CIs, & calibration tables
├── figures/
│   └── fig1..fig5.{png,pdf}      # 5 publication-grade figures
└── docs/                         # Verified Phase 1–2 theoretical, dataset, experimental, & audit reports
```
