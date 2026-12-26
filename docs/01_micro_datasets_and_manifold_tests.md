# Empirical Microscopic Physics Datasets & Diagnostic Tests of the Manifold Hypothesis

**Prepared by:** `data-empiricist` (Data & Empirical Microscopic Physics Specialist)  
**Scope:** Multi-scale inventory of verified, publicly accessible microscopic/quantum/subatomic datasets; conceptual disambiguation of distinct manifold assumptions in physics; mathematical & computational diagnostic pipelines for testing smooth-manifold structure, stratification, singularities, and non-classical obstructions; and synthesis of published empirical benchmarks.

---

## Executive Summary

Asking whether "the manifold hypothesis holds in the microscopic world" is scientifically ill-posed until **four mathematically distinct geometric layers** (aligned across all swarm reports) are separated:
- **Layer A — Physical Spacetime Manifold** ($\mathcal{M}_{3+1}, g_{\mu\nu}$): smooth 4D Lorentzian manifold assumed in General Relativity and local Quantum Field Theory.
- **Layer B1 — Classical Phase-Space Manifold** ($(T^*Q, \omega)$): classical symplectic manifold admitting a single global joint probability distribution over all observables.
- **Layer B2 — Quantum State-Space / Parameter Manifold** ($\mathbb{C}P(\mathcal{H})$ with Fubini–Study metric & Berry curvature, area-law/MPS variational submanifolds, and the **Whitney-stratified** convex set $\mathcal{D}(\mathcal{H})$ of mixed density operators and singular gauge quotients).
- **Layer C — Empirical / Statistical Data Manifold** ($\mathcal{M}_{\text{data}} \subset \mathbb{R}^D$): low-dimensional subsets of detector/snapshot spaces populated by measurement outcomes.

**Core empirical finding across scales ($10^{-35}\text{ m}$ to macroscopic Bell tests):**
- **Layer B1 (Classical phase-space manifolds) is empirically falsified.** Loophole-free Bell test datasets (Delft, NIST, Vienna, BIG Bell Test) directly demonstrate non-membership in the local polytope and non-vanishing sheaf-cohomological obstructions to global sections.
- **Layer C (Empirical data manifolds) rarely remains a smooth, fixed-dimension Euclidean manifold across microscopic transitions.** Instead, real microscopic data generically form **scale-dependent, stratified, or union-of-manifolds structures**:
  - In **LHC jet data** (CMS Open Data), the effective correlation dimension *runs logarithmically with energy scale* due to QCD collinear/soft branching, collapsing toward singular lower-dimensional strata in the infrared limit.
  - In **quantum many-body snapshots and path integrals**, the intrinsic dimension (TwoNN/GRIDE) exhibits sharp non-analytic minima or kinks at phase transitions, while persistent homology ($H_0, H_1, H_2$) tracks emergent topological defects (vortices, strings, gauge center vortices).
- **Layer B2 (Quantum state/parameter spaces)** is empirically confirmed to carry Kähler geometry (superconducting qubits, NV centers, exciton-polaritons, and kagome solids via ARPES), where the Fubini–Study **quantum metric** and **Berry curvature** are directly measurable, and singularities of the quantum geometric tensor mark breakdown of adiabatic manifold smoothness at band crossings and quantum critical points.
- **Layer A (Physical spacetime microstructure)** probed via Fermi-LAT, LHAASO, and IceCube places stringent empirical lower bounds on Lorentz invariance violation (LIV) at or above the Planck energy scale ($E_{\text{QG},1} \gtrsim E_{\text{Pl}}$), leaving no empirical evidence of smooth-spacetime breakdown yet—while sharply constraining linear discrete/foamy spacetime dispersion models.

---

## 1. Conceptual Disambiguation: Canonical 4-Layer Manifold Taxonomy

Before running any geometric estimator on microscopic data, we enforce a strict 4-layer taxonomy shared with Reports `02_` and `03_` to avoid conflating four fundamentally different objects:

| Layer | Mathematical Object | Where It Lives | How It Can Fail Empirically | Primary Test Class |
| :--- | :--- | :--- | :--- | :--- |
| **Layer A: Physical Spacetime Manifold** | Smooth 4D Lorentzian manifold $(\mathcal{M}_{3+1}, g_{\mu\nu})$ with local Poincaré symmetry | Background arena of QFT / GR | Energy-dependent speed of light (modified dispersion relations), anomalous $\gamma\gamma$ pair-production thresholds, spacetime-foam decoherence of neutrino flavor | Time-of-flight lag & opacity limits (Fermi-LAT, LHAASO), astrophysical neutrino flavor interferometry (IceCube) |
| **Layer B1: Classical Phase-Space Manifold** | Symplectic manifold $(T^*Q, \omega)$ supporting a single joint distribution $\mu \in \Delta(T^*Q)$ over all observables | Classical hidden-variable / ontological state space | Violation of Bell/CHSH inequalities; contextuality (no global section gluing local measurement marginals) | Bell polytope facet tests, Abramsky–Brandenburger sheaf-theoretic linear programs, Čech cohomology obstruction classes |
| **Layer B2: Quantum State-Space / Parameter Manifold** | Projective Hilbert space $\mathbb{C}P(\mathcal{H})$ (Kähler manifold), area-law/MPS submanifolds, and Whitney-stratified $\mathcal{D}(\mathcal{H})$ / singular gauge quotients | Hilbert space $\mathcal{H}$ / control or Bloch parameter space $\Lambda$ | Rank boundaries of $\mathcal{D}(\mathcal{H})$ form a *stratified space* (not a smooth manifold); diverging Fubini–Study metric / fidelity susceptibility at quantum critical points & band degeneracies (Dirac/Weyl/flat-band touchings) | Quantum Geometric Tensor (QGT) reconstruction (quantum metric $g_{\mu\nu}$ + Berry curvature $\Omega_{\mu\nu}$), fidelity susceptibility, classical-shadow tomography |
| **Layer C: Empirical / Statistical Data Manifold** | Submanifold $\mathcal{M}_{\text{data}} \subset \mathbb{R}^D$ of dimension $d \ll D$ | Detector/snapshot feature space (bitstrings, 4-momenta, spectra) | Varying local intrinsic dimension (union of manifolds), cusps/branchings (Whitney stratified space), fractal/running scaling dimension, volume-law thermalization filling ambient space | Local Intrinsic Dimension (TwoNN, GRIDE, Levina–Bickel), local persistent cohomology singularity detectors, tangent-space alignment |

> **Why this distinction is non-negotiable:** A 256-atom Rydberg simulator or a Bell-test optical bench can produce measurement data lying on a compact, low-dimensional **Layer C** empirical data manifold (e.g., ordered $\mathbb{Z}_2$ or $\mathbb{Z}_3$ antiferromagnetic snapshots) while simultaneously exhibiting *zero* **Layer B1** classical phase-space manifold (maximal Bell nonlocality / contextuality). Conversely, completely smooth 4D Minkowski spacetime (**Layer A**) generates LHC jet ensembles whose **Layer C** empirical data space has a **scale-dependent, non-integer correlation dimension** driven by perturbative QCD splitting singularities.

---

## 2. Multi-Scale Inventory of Publicly Accessible Microscopic Physics Datasets

All portals, repositories, DOIs, and scales below have been verified directly against primary documentation and archival records.

### 2.1 High-Energy Particle Physics ($10^{-18}\text{–}10^{-19}\text{ m}$, Electroweak & TeV QCD Scale)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **CERN Open Data Portal (CMS Primary Datasets)** | $pp$ collisions at $\sqrt{s} = 7, 8, 13\text{ TeV}$ (LHC Run 1 & Run 2; $\sim 10^{-19}\text{ m}$) | Reconstructed particle-flow candidates, calorimeter clusters, tracks, `JetHT` primary datasets (ROOT / AOD / MiniAOD / NanoAOD formats) | Portal: `https://opendata.cern.ch` (CMS DOI prefix: `10.7483/OPENDATA.CMS`) | High-dimensional collider phase space; infrared/collinear (IRC) singular boundaries; jet substructure manifolds |
| **MOD CMS 2011A Open Data Jet Dataset** | Real CMS 2011A LHC $pp$ jets ($\sqrt{s}=7\text{ TeV}$, $p_T > 375\text{ GeV}$) + Pythia 6 MC | Particle-level jet constituent 4-vectors $(p_T, y, \phi, \text{PID})$ in MOD HDF5 format | Zenodo: `https://doi.org/10.5281/zenodo.3340205` (companion Pythia 6 MC bins e.g. `10.5281/zenodo.3341500`–`3341772`) | Metric space of collider events under Energy Mover's Distance (EMD); running correlation dimension $\dim(Q)$ across energy scales |
| **ATLAS Open Data (13 TeV Releases)** | $pp$ collisions at $\sqrt{s} = 13\text{ TeV}$ (ATLAS detector) | Multi-terabyte collections of leptons, photons, large-$R$ jets, and missing transverse energy (ROOT / ntuples) | Portal: `https://opendata.atlas.cern` (DOI prefix: `10.7483/OPENDATA.ATLAS`) | Multi-particle kinematic manifolds; invariant-mass resonance submanifolds; BSM topological anomalies |
| **JetNet & JetNet150** | Simulated ~1 TeV LHC jets (gluon, light quark, top quark, $W$, $Z$ bosons) | Point clouds of up to 30 (`JetNet`) or 150 (`JetNet150`) jet constituents per jet $(\eta^{\text{rel}}, \phi^{\text{rel}}, p_T^{\text{rel}})$ in HDF5 | Zenodo: `https://doi.org/10.5281/zenodo.6975118` (JetNet30) & `https://doi.org/10.5281/zenodo.6975117` (JetNet150); Kansal et al. (NeurIPS 2021, `arXiv:2106.11535`) | Permutation-invariant point-cloud manifolds; $H_0$/$H_1$ persistent homology of multi-prong decay vs. single-prong QCD radiation |
| **LHC Olympics 2020 Anomaly Detection Dataset** | Simulated $\sqrt{s}=13\text{ TeV}$ LHC dijet QCD background + hidden BSM "Black Box" resonant signals | Up to 700 hadrons per event $(p_T, \eta, \phi)$ in HDF5 (1M R&D events + 3 Black Box datasets) | Zenodo: `https://doi.org/10.5281/zenodo.4536624` (Kasieczka, Nachman, Shih) | Off-manifold / geometric anomaly detection; testing whether rare new-physics signals form distinct low-dimensional submanifolds or topological holes |
| **Top Quark Tagging Reference Dataset** | Simulated 14 TeV boosted hadronic top-quark decays vs. QCD light-quark/gluon dijets ($p_T \in [550, 650]\text{ GeV}$) | 2M jets (train/val/test), up to 200 constituent 4-momenta $(E, p_x, p_y, p_z)$ per jet in HDF5 | Zenodo: `https://doi.org/10.5281/zenodo.2603256` (Kasieczka, Plehn, Thompson, Russel) | Multi-prong (3-subjet) vs. 1-prong phase-space geometry; local intrinsic dimension & persistent Betti numbers of jet trees |

---

### 2.2 Non-Perturbative Quantum Field Theory & QCD Vacuum ($10^{-15}\text{ m}$, Femtometer Scale)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **International Lattice Data Grid (ILDG)** | 4D Euclidean discretized $SU(3)$ Yang–Mills & full QCD vacuum ($a \sim 0.04\text{–}0.15\text{ fm}$) | Markov-chain Monte Carlo gauge link configurations $U_\mu(x) \in SU(3)$ on $L_s^3 \times L_t$ hypercubic lattices (ILDG/Lime binary + XML metadata, Logical File Names) | Global Hub: `https://hpc.desy.de/ildg` & `https://ildg.org` | Non-Abelian principal fiber bundle geometry; instantons, topological charge $Q \in \mathbb{Z}$, center vortices, deconfinement phase transitions |
| **USQCD / MILC ILDG Archive** | $N_f = 2+1$ and $2+1+1$ dynamical quark ensembles (HISQ / Asqtad staggered fermions) | $SU(3)$ gauge configurations indexed by bare coupling $\beta$, quark masses, lattice spacing $a$ | Portal: `http://www.usqcd.org/ildg/` | Vacuum gauge-orbit manifold vs. redundant gauge fiber directions; topological freezing at fine $a$ |
| **Japan Lattice Data Grid (JLDG)** | Dynamical QCD ensembles (PACS-CS, JLQCD, WHOT-QCD collaborations) | $SU(3)$ lattice gauge configurations (including overlap/domain-wall chiral fermions preserving exact index theorem) | Portal: `https://www.jldg.org/` | Topological sector transitions ($\pi_3(SU(3))=\mathbb{Z}$), finite-temperature chiral & deconfinement transitions |
| **Coordinated Lattice Simulations (CLS) & OpenLat** | $N_f = 2+1$ $\mathcal{O}(a)$-improved Wilson fermions (CLS, open temporal BCs) & Stabilized Wilson Fermions (OpenLat, `openQCD`) | Large-volume gauge ensembles curated under FAIR/ILDG 2.0 standards (DESY / PUNCH4NFDI infrastructure) | OpenLat: `https://openlat1.gitlab.io`; Infrastructure: `https://www.punch4nfdi.de` | Smooth continuum limit ($a \to 0$) vs. lattice-artifact stratification; persistent homology of center-vortex surfaces |

---

### 2.3 Quantum Foundations & Non-Classicality (Loophole-Free Bell Tests)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **TU Delft Loophole-Free Bell Test (Hensen et al., 2015)** | Entangled NV-center electron spins in diamonds separated by 1.3 km (heralded entanglement swapping) | Event-by-event raw measurement records: station A/B random basis choices $(x,y) \in \{0,1\}^2$, spin readout outcomes $(a,b) \in \{\pm 1\}^2$, photon arrival timestamps | 4TU.ResearchData: `https://data.4tu.nl/` (DOI: `10.4121/uuid:6e19e9b2-4a2d-40b5-8dd3-a660bf3c0a31`) | Direct empirical falsification of classical phase-space manifold (CHSH $S = 2.42 \pm 0.20 > 2$); obstruction to global hidden-variable section |
| **NIST Loophole-Free Bell Test (Shalm et al., 2015)** | Polarization-entangled photon pairs separated by 185 m, high-efficiency TES superconducting detectors | Raw time-tagged trial-by-trial setting bits $(x,y)$ and binary detection outcomes $(a,b)$ across millions of trials + analysis scripts | NIST Portal: `https://www.nist.gov/programs-projects/bell-test-research-software-and-data` (Paper: *Phys. Rev. Lett.* 115, 250402, DOI `10.1103/PhysRevLett.115.250402`) | Extreme statistical rejection of local-realist polytope ($p < 2.3 \times 10^{-7}$); empirical test of Eberhard/CH inequalities & no-signalling polytope boundary |
| **Vienna Loophole-Free Bell Test (Giustina et al., 2015)** | Polarization-entangled photons (58 m separation, transition-edge sensors) | Trial-by-trial basis choices and photon detection events (curated quantum measurement archives on Zenodo) | Paper DOI: `10.1103/PhysRevLett.115.250401`; Zenodo Community: `https://zenodo.org/communities/quantum-physics/` | High-significance violation of Clauser–Horne–Eberhard inequality; non-classicality beyond local manifold factorizability |
| **The BIG Bell Test (2018)** | 12 independent quantum experiments worldwide (photons, single atoms, atomic ensembles, superconducting devices) driven by ~100,000 human participants | Human-generated random bitstreams + experimental measurement outcome tables across 12 physical platforms | Paper: *Nature* 557, 212–216 (2018), DOI: `10.1038/s41586-018-0085-3` (coordinated by ICFO / `thebigbelltest.org`) | Platform-independent violation of local realism; empirical sheaf-theoretic contextuality across heterogeneous quantum hardware |

---

### 2.4 Quantum Many-Body Systems & Programmable Quantum Simulators ($10^{-9}\text{–}10^{-6}\text{ m}$ Effective Lattices)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **Harvard 219-Atom Rydberg Spin-Liquid Array (Semeghini et al., 2021)** | Programmable $^{87}\text{Rb}$ neutral atoms on ruby lattice in optical tweezers ($\sim \mu\text{m}$ spacing, Rydberg blockade) | Experimental projective-measurement bitstring snapshots $\{n_i \in \{0,1\}\}_{i=1}^{219}$, $Z$- and $X$-basis string-operator measurements & numerical datasets | Harvard Dataverse: `https://doi.org/10.7910/DVN/BDCTRX` (*Science* 374, 1242–1247, 2021; companion DMRG theory code/data: `10.5281/zenodo.5553679`) | $\mathbb{Z}_2$ topological spin liquid; non-local topological loop operators vs. trivial paramagnetic phase; persistent homology of dimer/string configurations |
| **Harvard 289-Atom Rydberg Optimization & Phase-Transition Dataset (Ebadi et al., 2022)** | 2D programmable Rydberg atom arrays (up to 289 qubits) | Pulse schedules, unit-disk graph geometries, single-shot fluorescence readout bitstrings | Zenodo: `https://doi.org/10.5281/zenodo.6462687` | Many-body configuration-space intrinsic dimension; adiabatic gap closing & quantum phase transitions |
| **Fermi–Hubbard Quantum Gas Microscope Datasets (Greiner / Bohrdt / Chiu Groups)** | Ultracold $^6\text{Li}$ fermionic atoms in 2D optical lattices with single-site, spin-resolved fluorescence imaging | 2D site-resolved occupation & spin snapshots ($\uparrow, \downarrow, \text{doublon}, \text{hole}$); experimental & QMC comparison data (e.g., *Pseudogap in a Fermi-Hubbard quantum simulator*) | Zenodo & Harvard DASH (linked from Greiner/Bohrdt/Chiu publications; search `Pseudogap in a Fermi-Hubbard quantum simulator` on Zenodo) | Doped antiferromagnetic string patterns; manifold geometry of strongly correlated snapshots across doping & temperature |
| **Trapped-Ion Randomized Measurement Dataset (Brydges et al., 2019)** | 10–20 $^{40}\text{Ca}^+$ trapped-ion qubits (Innsbruck) undergoing quench dynamics | Randomized local-unitary measurement outcomes & extracted second-order Rényi entanglement entropies (`.csv`) | Zenodo: `https://doi.org/10.5281/zenodo.2527010` (*Science* 364, 260–263, 2019) | Entanglement growth from area-law (low-dimensional MPS manifold) to volume-law (high-dimensional Hilbert-space exploration) |
| **Compressed-Sensing Shadow Tomography Dataset (Barreto & Lidar, 2026)** | Randomized Pauli/Clifford measurement & compressed-sensing shadow tomography benchmarks | Measurement outcomes and expectation-value trace reconstruction datasets for shadow tomography (`CSST`) | Zenodo: `https://doi.org/10.5281/zenodo.18625394` (*Phys. Rev. A*, 2026) | Geometry of the density-matrix stratified space $\mathcal{D}(\mathcal{H})$ (**Layer B2**); sample complexity of reconstructing low-rank vs. high-rank quantum states |
| **Google Quantum AI Sycamore & Willow Datasets** | 53-qubit **Sycamore** (random circuit sampling & distance-3/5 surface code) and **Willow** (distance-3/5/7 below-threshold surface code) superconducting processors | Millions of raw RCS bitstrings $x \in \{0,1\}^{53}$ (Porter–Thomas distribution test); multi-round stabilizer syndrome bitstrings | Dryad (Sycamore RCS): `https://doi.org/10.5061/dryad.k6t1rj8` (Arute et al., 2019); Zenodo (Sycamore d=3/5): `https://doi.org/10.5281/zenodo.6804040`; Zenodo (Willow d=3/5/7): `https://doi.org/10.5281/zenodo.13273331` | Maximal Hilbert-space anti-concentration (**Layer C** data-manifold breakdown in chaotic circuits) vs. homological error chains on 2D surface-code patches |

---

### 2.5 Atomic, Molecular & Condensed-Matter Electronic Structure ($10^{-10}\text{ m}$, Ångström Scale)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **QM9 Molecular Quantum Chemistry Dataset** | 133,885 small organic molecules (C, H, O, N, F; up to 9 heavy atoms) at DFT B3LYP/6-31G(2df,p) | 3D atomic coordinates $(R_I, Z_I)$ + 19 quantum electronic/thermodynamic properties (HOMO/LUMO, dipole, polarizability, atomization energy) | Figshare: `https://doi.org/10.6084/m9.figshare.c.978904` (Ramakrishnan, Dral, Rupp, von Lilienfeld, *Scientific Data* 2014) | Low-dimensional chemical/conformational manifold modulo $E(3)$ symmetry; intrinsic dimension of potential-energy surfaces |
| **Materials Project** | >150,000 inorganic crystalline solids computed via high-throughput DFT | Crystal structures, electronic band structures $E_n(\mathbf{k})$, phonon spectra, elastic/piezoelectric tensors (REST API / JSON / pymatgen) | Portal: `https://next-gen.materialsproject.org` (Jain et al., *APL Materials* 2013) | Brillouin-zone band manifolds ($T^3 \to \text{Gr}(m, N)$); topological band inversions & symmetry-indicator classification |
| **NOMAD & Materials Cloud Archives** | Petabyte-scale FAIR computational (DFT/MD) and experimental materials repositories | Raw electronic-structure codes, JuDiT topological-insulator impurity calculations ($\text{Bi}_2\text{Se}_3$, $\text{Sb}_2\text{Te}_3$), graphene junction transport (`TBETA`) | NOMAD: `https://nomad-lab.eu`; Materials Cloud: `https://www.materialscloud.org/` (e.g., `10.24435/materialscloud:av-24`) | Topological surface states, defect-induced symmetry breaking, electronic transport manifolds |
| **Experimental ARPES & STM/STS Quantum-Material Datasets** | Graphene on $\text{Ir}(111)$/$\text{Ru}(0001)$ (ARPESNet 3D angle scans); Kagome metal $\text{CsV}_3\text{Sb}_5$ (STM/STS); Kagome metal $\text{CoSn}$ (SS-ARPES QGT) | Intensity tensors $I(k_x, k_y, E)$ with spin/polarization channels; real-space tunneling conductance maps $dI/dV(x,y,V)$ | ARPESNet Zenodo: `https://doi.org/10.5281/zenodo.12648783` & `10.5281/zenodo.12648782`; $\text{CsV}_3\text{Sb}_5$ STM Zenodo: `https://doi.org/10.5281/zenodo.10076422`; Kang et al. (*Nature Physics* 21, 110–117, 2025) | Direct experimental reconstruction of the **Quantum Geometric Tensor** (quantum metric + Berry curvature) in solids; charge-density-wave & flat-band singularities |

---

### 2.6 Planck-Scale & Spacetime Microstructure Observational Probes ($10^{-35}\text{ m}$ Probed via Cosmological Baselines)

| Dataset / Archive | Physical System & Scale | Observables & Data Structure | Verified Repository / URL / DOI | Geometric / Topological Structure Probed |
| :--- | :--- | :--- | :--- | :--- |
| **Fermi-LAT & GBM Open Gamma-Ray Archive (e.g., GRB 090510)** | Cosmological high-energy photons ($E \sim \text{keV}\text{–}31\text{ GeV}$) traversing Gpc baselines ($z = 0.903$) | Event-by-event photon lists: arrival time $t_i$, reconstructed energy $E_i$, sky direction $(\text{RA}, \text{Dec})$, instrument response functions (FITS) | NASA FSSC: `https://fermi.gsfc.nasa.gov/ssc/data/access/` (Abdo et al., *Nature* 462, 331–334, 2009) | Smooth Lorentzian light-cone invariance; linear quantum-gravity dispersion limits ($E_{\text{QG},1} > 1.2\, E_{\text{Pl}}$) |
| **LHAASO GRB 221009A Ultra-High-Energy Photon Data Release** | "BOAT" gamma-ray burst ($z=0.151$) detected by WCDA & KM2A arrays up to $>10\text{ TeV}$ | ON/OFF photon event lists, arrival times, binned light curves, energy-flux response files | NHEPSDC / IHEP DOI: `10.12402/opendata/LHAASO/20240829100037` (Cao et al., *Phys. Rev. Lett.* 133, 071501, 2024) | State-of-the-art bounds on linear & quadratic Lorentz Invariance Violation (LIV) via time-of-flight & EBL pair-production transparency |
| **IceCube Open Neutrino Data (12-Year HESE & Flavor Interferometry)** | High-energy astrophysical & atmospheric neutrinos ($E \sim \text{TeV}\text{–PeV}$) traversing Earth & cosmological baselines | Event-level deposited energies, arrival directions, angular uncertainties, event topologies (tracks vs. cascades) | Portal: `https://icecube.wisc.edu/science/data/`; 12-yr HESE Harvard Dataverse: `https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/PZNO2T` (Abbasi et al., *Nature Physics* 18, 1287–1292, 2022) | Quantum-gravity spacetime-foam decoherence & SME Lorentz-violating couplings via neutrino flavor ratios |

---

## 3. Mathematical & Computational Diagnostic Toolkit for Testing the Manifold Hypothesis on Microscopic Data

To move from philosophical speculation to falsifiable empirical tests, we decompose "testing the manifold assumption" into **six concrete diagnostic families** that can be computed directly on the datasets in Section 2.

### 3.1 Scale-Dependent & Local Intrinsic Dimensionality (LID)

A smooth $d$-dimensional Riemannian manifold $\mathcal{M} \subset \mathbb{R}^D$ has a **constant integer local dimension** $d(x, r) = d$ across scales $r$ below the manifold's reach (curvature/bottleneck radius) and above the sampling/noise scale.

1. **Maximum Likelihood Estimation (Levina & Bickel, 2004, *NIPS/NeurIPS*):** Modeling nearest-neighbor counts within radius $R$ as a local homogeneous Poisson process yields the local dimension estimate around point $x_i$ using its $k$ nearest neighbors at distances $T_1(x_i) \le \dots \le T_k(x_i)$:
   $$\hat{d}_k(x_i) = \left[\frac{1}{k-1}\sum_{j=1}^{k-1} \ln \frac{T_k(x_i)}{T_j(x_i)}\right]^{-1}$$
2. **TwoNN Estimator (Facco, d'Errico, Rodriguez, Laio, 2017, *Scientific Reports*):** Uses *only* the ratio of the second to first nearest-neighbor distances $\mu_i = r_2(x_i)/r_1(x_i)$, minimizing sensitivity to curvature and density inhomogeneity. Under uniform local density on a $d$-manifold, $\mu$ follows a Pareto distribution $P(\mu) = d\,\mu^{-d-1}$, so:
   $$-\ln\big(1 - F_{\text{emp}}(\mu)\big) = d \ln \mu$$
   Linear regression through the origin yields global $d$, while spatial clustering of local $\mu_i$ reveals multi-dimensional regions.
3. **GRIDE — Generalized Ratios Intrinsic Dimension Estimator (Denti, Doimo, Laio, Mira, 2022, *Scientific Reports*):** Generalizes TwoNN to arbitrary neighbor-order ratios $\dot{\mu}_{i; n_1, n_2} = r_{n_2}(x_i)/r_{n_1}(x_i)$ ($n_2 > n_1$). Sweeping $(n_1, n_2)$ produces a **scale-resolved dimension curve** $d(r)$:
   - *Smooth $d$-manifold + additive noise $\sigma$*: $d(r) \approx D$ for $r \lesssim \sigma$, drops sharply to a flat integer plateau $d(r) \approx d$ for $\sigma \ll r \ll \tau_{\text{reach}}$, and distorts for $r \gtrsim \tau_{\text{reach}}$.
   - *Fractal / turbulent / QCD cascade data*: no flat integer plateau; $d(r)$ runs continuously with scale $r$.
4. **Metric-Space Correlation Dimension (Komiske, Metodiev, Thaler, 2019, *PRL*):** For spaces without a canonical Euclidean embedding (like variable-cardinality collider events), define a physically meaningful metric—e.g., the **Energy Mover's Distance (EMD)** (Wasserstein-1 optimal transport cost in calorimeter $(\eta, \phi)$ space). The scale-dependent correlation dimension is:
   $$\dim(Q) = Q \frac{\partial}{\partial Q} \ln \sum_{i < j} \Theta\!\big(Q - \text{EMD}(\mathcal{E}_i, \mathcal{E}_j)\big)$$
5. **Testing Single Manifold vs. Union of Manifolds:** Fefferman, Mitter, & Narayanan (2016, *JAMS*) established theoretical sample-complexity criteria for testing whether i.i.d. points lie within Hausdorff distance $\epsilon$ of a $d$-manifold of bounded volume and reach. Empirically, Brown, Caterini, Ross, Cresswell, & Loaiza-Ganem (2023, *ICLR*) showed that real complex data often violate the single-manifold hypothesis in favor of the **Union of Manifolds Hypothesis**—tested by computing the distribution of local intrinsic dimensions $\hat{d}(x_i)$ across classes/regimes and checking for statistically significant multimodality.

---

### 3.2 Topological Data Analysis (TDA) & Persistent Homology

Even if local dimensionality is well-behaved, global topology distinguishes trivial contractible manifolds from nontrivial phase spaces, gauge orbits, and defect-carrying condensates.

- **Pipeline:** Given a point cloud $X$ (e.g., spin configurations, jet constituents, or gauge-invariant observables) with metric $\delta$, build a nested filtration of simplicial complexes (Vietoris–Rips $\text{VR}_\epsilon(X)$, Alpha, or cubical sublevel complexes for lattice fields).
- **Invariants:** Compute persistent homology groups $H_k(\mathcal{K}_\epsilon; \mathbb{F}_p)$ for $k = 0$ (connected components / clustering), $k = 1$ (non-contractible loops / vortices / flux tubes), and $k = 2$ (voids / shells / monopoles). Summarize birth–death pairs $(b_j, d_j)$ via **persistence diagrams**, **Betti curves** $\beta_k(\epsilon)$, **persistence images**, and **persistent entropy**.
- **Physical interpretation of persistent features:**
  - Long-lived $H_1$ bars in 2D spin/gauge models directly detect topological vortices, string nets, or center-vortex sheets.
  - Changes in $H_0$/$H_1$ Betti distributions across a control parameter $\lambda$ provide **unsupervised, gauge-invariant order parameters** for phase transitions—including topological transitions (BKT, $\mathbb{Z}_2$ gauge deconfinement) that lack any local Landau order parameter.

---

### 3.3 Detecting Manifold Breakdown: Singularities, Curvature & Stratified Spaces

Crucially, many microscopic spaces are **not smooth manifolds**, nor are they unstructured noise—they are **Whitney stratified spaces** (unions of smooth manifold strata of varying dimensions glued along lower-dimensional singular loci):
- **Quantum mixed states $\mathcal{D}(\mathcal{H})$:** The boundary $\partial\mathcal{D}(\mathcal{H})$ decomposes into strata of fixed rank $r = 1, \dots, N-1$; pure states ($r=1$, $\mathbb{C}P^{N-1}$) form the extreme singular edge of this convex body.
- **Collider phase space:** Soft ($E \to 0$) and collinear ($\Delta R \to 0$) QCD emissions collapse $n$-particle phase space onto lower-dimensional $(n-1)$-particle singular boundaries.
- **Phase transitions & band touchings:** Symmetry-breaking critical points and Weyl/Dirac cones create conical singularities where tangent spaces fail to vary smoothly.

**Concrete detectors of smooth-manifold breakdown:**
1. **Local Persistent Homology / Cohomology Singularity Detection:**
   - Around any interior point $x$ of a smooth $d$-manifold, a punctured spherical shell (annulus) $A_{r_1, r_2}(x) = \{y \in X : r_1 \le \|y - x\| \le r_2\}$ is homotopy-equivalent to a $(d-1)$-sphere $S^{d-1}$, whose reduced homology satisfies $\tilde{H}_{d-1}(S^{d-1}) \cong \mathbb{Z}$ and $\tilde{H}_k = 0$ otherwise.
   - At a **boundary point**, $A_{r_1, r_2}(x)$ is contractible ($\tilde{H}_k = 0$ for all $k$). At a **self-intersection / branch singularity** (e.g., two sheets crossing), $\beta_{d-1} \ge 2$ or lower-dimensional homology appears.
   - **Stolz, Tanner, Harrington, & Nanda (2020, *PNAS*)** operationalized this via local persistent cohomology ("Geometric Anomaly Detection in Data"), directly distinguishing smooth interior points from boundaries and singular intersections.
   - **von Rohrscheidt & Rieck (2023, *ICML*)** extended this to **multi-scale topological singularity detection**, mitigating scale-selection fragility in noisy high-dimensional point clouds.
2. **Tangent-Space Alignment & Local PCA Spectral Gap:**
   - Estimate local tangent spaces $T_x \mathcal{M}$ via local PCA on $k$-NN neighborhoods. On a smooth $d$-manifold, the top $d$ eigenvalues scale as $\mathcal{O}(r^2)$ while normal directions scale as $\mathcal{O}(r^4)$ (extrinsic curvature) or $\mathcal{O}(\sigma^2)$ (noise), and principal angles between $T_x \mathcal{M}$ and $T_y \mathcal{M}$ vanish linearly with $\|x-y\|$. Discontinuous jumps in principal angles or spectral rank signal crossing a singular stratum or cusp.
3. **Discrete Curvature (Forman–Ricci Curvature):**
   - Computing Forman–Ricci curvature on neighborhood/Vietoris–Rips graphs built from collider kinematic events (`arXiv:2311.06610`) quantifies local geometric distortion and bottlenecking complementary to global Betti numbers.

---

### 3.4 Quantum State-Space Geometry: Reconstructing the Quantum Geometric Tensor (QGT) & Fidelity Susceptibility

For a family of pure quantum states $|\psi(\boldsymbol{\lambda})\rangle$ parameterized by continuous controls or crystal momentum $\boldsymbol{\lambda}$ (Hamiltonian couplings, Bloch wavevector $\mathbf{k}$), the infinitesimal projective Hilbert-space geometry is governed by the **Quantum Geometric Tensor** (Provost–Vallee; Zanardi, Giorda, & Cozzini, 2007, *PRL* 99, 100603):
$$Q_{\mu\nu}(\boldsymbol{\lambda}) = \langle \partial_\mu \psi | \big(1 - |\psi\rangle\langle\psi|\big) | \partial_\nu \psi \rangle = g_{\mu\nu}(\boldsymbol{\lambda}) - \frac{i}{2}\Omega_{\mu\nu}(\boldsymbol{\lambda})$$
- **Real part $g_{\mu\nu}$ (Quantum Metric / Fubini–Study metric):** Measures infinitesimal distinguishability of neighboring quantum states, $1 - |\langle\psi(\boldsymbol{\lambda})|\psi(\boldsymbol{\lambda}+d\boldsymbol{\lambda})\rangle|^2 = g_{\mu\nu}\,d\lambda^\mu d\lambda^\nu + \mathcal{O}(d\lambda^3)$. Its diagonal component is the **fidelity susceptibility** $\chi_F$.
- **Imaginary part $\Omega_{\mu\nu}$ (Berry Curvature):** Governs adiabatic parallel transport, geometric phases, and topological Chern numbers $C = \frac{1}{2\pi}\int_{\text{BZ}} \Omega_{xy}\,d^2k \in \mathbb{Z}$.
- **Manifold-breakdown signature:** At a quantum phase transition or band-touching singularity (e.g., Dirac/Weyl point, gap closing $E_1 - E_0 \to 0$), $g_{\mu\nu}$ and $\Omega_{\mu\nu}$ **diverge** ($\propto \Delta E^{-2}$), signaling the breakdown of the smooth adiabatic ground-state manifold.
- **Empirical reconstruction protocols:**
  - *Periodic driving / quench excitation rates* in superconducting qubits (Tan et al., 2019, *PRL* 122, 210401) and diamond NV centers (Yu et al., 2020, *National Science Review* 7, 254–260).
  - *Pseudospin-texture polarimetry* in exciton-polariton microcavities (Gianfrate et al., 2020, *Nature* 578, 381).
  - *Spin-, polarization-, and angle-resolved photoemission spectroscopy (SS-ARPES)* in real crystalline solids, directly measuring the full momentum-resolved QGT in the kagome metal $\text{CoSn}$ (Kang et al., 2025, *Nature Physics* 21, 110–117).

---

### 3.5 Testing Obstructions to a Classical Phase-Space Manifold: Bell Polytopes & Sheaf Cohomology

Suppose raw empirical count tables $p(a, b \mid x, y)$ are extracted from the loophole-free Bell test datasets in Section 2.3. How do we mathematically test whether the microscopic system admits *any* classical phase-space manifold $\Gamma$ with non-contextual / local hidden variables?

1. **Bell Polytope Membership Test (Linear Programming):**
   - A classical local hidden-variable model exists iff the empirical probability vector $\mathbf{p} = \{p(a,b \mid x,y)\}$ lies inside the convex **local polytope** $\mathcal{L} = \text{conv}\{\mathbf{d}_\lambda\}$, where $\mathbf{d}_\lambda$ are deterministic assignments to all observables simultaneously.
   - Facets of $\mathcal{L}$ are Bell inequalities (CHSH, Clauser–Horne, Eberhard). Computing the **contextual fraction** $CF(\mathbf{p}) \in [0, 1]$ via a single linear program measures the exact $L_1$ obstruction to classical factorizability ($CF = 0 \iff$ global classical phase-space probability distribution exists).
2. **Sheaf-Theoretic & Cohomological Obstruction (Abramsky & Brandenburger, 2011, *NJP* 13, 113036; Abramsky, Barbosa, Kishida, Lal, & Mansfield, 2015, *CSL* / `arXiv:1502.03097`):**
   - Formalize the measurement scenario as a simplicial complex (or cover $\mathcal{M}$ of compatible measurement contexts $C \subset X$) and outcomes as a presheaf/sheaf $\mathcal{E}$ assigning local outcome distributions $e_C \in \mathcal{D}_R(\mathcal{E}(C))$ to each context $C$ such that overlaps agree on marginals (no-signalling = compatibility on overlaps).
   - **Core Theorem:** Existence of a classical phase-space model is **mathematically identical** to the existence of a **global section** $d \in \mathcal{D}_R(\mathcal{E}(X))$ whose restrictions recover every local empirical table $e_C$.
   - Strong ("All-vs-Nothing") contextuality is witnessed by a **non-vanishing first Čech cohomology class** $\gamma \in \check{H}^1(\mathcal{M}, \mathcal{F}) \neq 0$, proving that the obstruction to gluing local classical charts into a single global classical manifold is a **topological invariant**—directly analogous to how a Möbius strip or Penrose triangle is locally consistent on every small patch yet globally impossible.

---

### 3.6 Testing Physical Spacetime Manifold Smoothness & Lorentz Symmetry

To probe whether physical spacetime $\mathcal{M}_{3+1}$ ceases to be a smooth Lorentzian manifold at the Planck length $\ell_{\text{Pl}} \approx 1.6 \times 10^{-35}\text{ m}$, high-energy astrophysical datasets test phenomenological quantum-gravity deformations:
1. **Modified Dispersion Relations (Time-of-Flight Lags):**
   $$E^2 = p^2 c^2 + m^2 c^4 \pm E^2 \left(\frac{E}{E_{\text{QG}, n}}\right)^n \implies \Delta t \approx \pm \frac{1+n}{2H_0}\frac{E_h^n - E_l^n}{E_{\text{QG}, n}^n}\int_0^z \frac{(1+z')^n\,dz'}{\sqrt{\Omega_m(1+z')^3 + \Omega_\Lambda}}$$
   Applied to Fermi-LAT GRB 090510 photons (Abdo et al., 2009) and LHAASO GRB 221009A multi-TeV photons (Cao et al., 2024).
2. **Threshold Anomalies ($\gamma\gamma \to e^+e^-$ EBL Transparency):** Subluminal LIV shifts the pair-production threshold against extragalactic background light, predicting anomalous survival of $>10\text{ TeV}$ photons from distant GRBs—tightly constrained by LHAASO GRB 221009A data.
3. **Quantum-Gravity Neutrino Decoherence & SME Flavor Oscillations:** Non-smooth spacetime foam or Lorentz-violating background tensors induce energy-dependent phase shifts ($L \cdot E^n$) in astrophysical neutrino flavor ratios, tested on IceCube open HESE/flavor datasets (Abbasi et al., 2022).

---

## 4. Published Empirical Benchmarks: What Manifold & TDA Diagnostics Have Actually Found

Every study below has been verified for authors, year, venue, and empirical findings:

| Domain | Published Study | Dataset / System Analyzed | Diagnostic Method | Key Empirical Finding on the Manifold Assumption |
| :--- | :--- | :--- | :--- | :--- |
| **Quantum Phase Transitions (Snapshots)** | Mendes-Santos, Turkeshi, Dalmonte, Rodriguez (2021), *Phys. Rev. X* **11**, 011040 | Raw Monte Carlo spin configurations (2D Ising, Potts, XY / BKT transitions) | TwoNN Intrinsic Dimension $I_d$ | The data manifold's intrinsic dimension $I_d$ **drops sharply to a local minimum right at the critical point** $T_c$, acting as an unsupervised order parameter capturing universal critical exponents across 1st-order, 2nd-order, and BKT transitions. |
| **Quantum Path Integrals** | Mendes-Santos, Angelone, Rodriguez, Fazio, Dalmonte (2021), *PRX Quantum* **2**, 030332 | Quantum Monte Carlo imaginary-time worldline path integrals (transverse-field Ising, Rydberg chains) | TwoNN Intrinsic Dimension & emergent simplicial complexes | Quantum criticality manifests as **emergent dimensional compression** ("emergent simplicity") in path-integral configuration space, proving quantum many-body states concentrate on far lower-dimensional manifolds near criticality than naive Hilbert-space scaling predicts. |
| **Topological & Hidden Spin Order** | Olsthoorn, Hellsvik, Balatsky (2020), *Phys. Rev. Research* **2**, 043308; Cole, Loges, Shiu (2021), *Phys. Rev. B* **104**, 104426; Tran (2021), *Phys. Rev. E* **103**, 052127 | 2D classical/quantum spin models (Ising, XY, frustrated spin liquids, spin-nematic phases) | Persistent homology ($H_0, H_1$), persistence images, topological persistence machines | Persistent homology discovers **hidden and topological orders** (vortex unbinding, frustration, spin-nematic order) without prior knowledge of an order parameter, mapping topological defects directly to interpretable persistence features. |
| **Lattice Gauge Theory & QCD Confinement** | Sale, Lucini, Giansiracusa (2023), *Phys. Rev. D* **107**, 034501 (`arXiv:2207.13392`); Sehayek & Melko (2022), *Phys. Rev. B* **106**, 085111 (`arXiv:2201.09856`) | 4D $SU(2)$ lattice gauge configurations & $\mathbb{Z}_2$ lattice gauge theories | Persistent homology on center-vortex surfaces & plaquette filtrations | $H_1$ and $H_2$ persistent homology of center-vortex clusters cleanly separates the **confined and deconfined phases** in $SU(2)$ Yang–Mills and $\mathbb{Z}_2$ gauge theories—showing non-perturbative gauge vacua are governed by topological defect manifolds. |
| **LHC Collider Jets (Real CMS Open Data)** | Komiske, Metodiev, Thaler (2019), *Phys. Rev. Lett.* **123**, 041801 (`arXiv:1902.02346`); Komiske et al. (2020), *Phys. Rev. D* **101**, 034009 (`arXiv:1908.08542`) | Real CMS 2011A Open Data jets (`zenodo.3340205`, $p_T > 375\text{ GeV}$) + Pythia 6 MC | Energy Mover's Distance (EMD) metric space & scale-dependent correlation dimension $\dim(Q)$ | **No fixed integer manifold dimension exists:** the intrinsic correlation dimension of real LHC jets **runs logarithmically with energy resolution $Q$** (increasing as $Q$ decreases and finer QCD parton splittings resolve), directly visualizing asymptotic freedom and fractal parton-shower geometry in data space. |
| **Collider Topology & BSM Searches** | Li, Liu, Xu (`arXiv:2006.12446`); Beuria (`arXiv:2308.10588`, *Phys. Lett. B*; `arXiv:2509.19756`); Forman–Ricci collider geometry (`arXiv:2311.06610`); Mittal (`arXiv:2601.01450`) | LHC jet constituent clouds & simulated collider event ensembles (SM vs. invisible Higgs / dark matter / $Z'$) | Vietoris–Rips persistent homology ($H_0, H_1$), persistent entropy, Forman–Ricci curvature | Jet branching trees and BSM invisible-particle signatures leave distinctive **global topological ($H_1$ loop) and local discrete-curvature signatures** missed by standard kinematic cuts. |
| **Experimental Quantum Geometry in Matter** | Tan et al. (2019, *PRL*); Gianfrate et al. (2020, *Nature*); Yu et al. (2020, *Natl. Sci. Rev.*); Kang et al. (2025, *Nature Physics* **21**, 110–117) | Superconducting qubits, polariton microcavities, diamond NV centers, and kagome metal $\text{CoSn}$ (SS-ARPES) | Direct experimental reconstruction of Quantum Geometric Tensor $Q_{\mu\nu} = g_{\mu\nu} - \frac{i}{2}\Omega_{\mu\nu}$ | Confirmed that Bloch and qubit state spaces empirically obey **complex Kähler manifold geometry** with measurable quantum metric and Berry curvature, whose singularities govern topological transitions and flat-band physics. |
| **Spacetime Microstructure / LIV** | Abdo et al. (2009, *Nature* **462**, 331); Abbasi et al. (2022, *Nature Physics* **18**, 1287); Cao et al. (2024, *PRL* **133**, 071501) | Fermi-LAT GRB 090510, IceCube astrophysical neutrinos, LHAASO GRB 221009A | Time-of-flight dispersion fits, EBL pair-production opacity, neutrino flavor interferometry | Smooth Lorentzian spacetime (**Layer A**) holds down to **Planck-suppressed dispersion scales** ($E_{\text{QG},1} \gtrsim E_{\text{Pl}}$ for linear LIV; strong quadratic bounds from LHAASO reconstructed photons up to $>10\text{–}13\text{ TeV}$ in published *Science* / *PRL* 2024 analyses—whereas "18 TeV" was only the preliminary GCN circular estimate—and IceCube flavor ratios), falsifying naive linear Lorentz-breaking spacetime granularity. |

---

## 5. Actionable Cross-Scale Experimental & Computational Audit Protocol

To empirically test the manifold hypothesis across microscopic scales using the verified open datasets above, a rigorous audit pipeline should run **four complementary experiments** while controlling for known statistical traps:

### Experiment A: Running Dimension & Singularity Audit on Real LHC Jets (**Layer C**)
- **Data:** MOD CMS 2011A Open Data (`10.5281/zenodo.3340205`) + JetNet (`10.5281/zenodo.6975118`).
- **Diagnostics:** Compute pairwise EMD matrix $\to$ extract scale-dependent correlation dimension $\dim(Q)$ and GRIDE curves $d(n_1, n_2)$; run local persistent cohomology singularity detection (Stolz et al., 2020; von Rohrscheidt & Rieck, 2023) to test whether soft/collinear jets cluster on lower-dimensional singular strata of a stratified space rather than a smooth manifold.
- **Falsification Criterion:** A smooth fixed-dimension manifold hypothesis is rejected if $d(Q)$ fails to exhibit an integer plateau across scales or if local annulus homology systematically departs from $S^{d-1}$.

### Experiment B: Area-Law Manifold Compression vs. Volume-Law Breakdown in Quantum Simulators (**Layer C** / **Layer B2**)
- **Data:** Harvard 219-atom Rydberg spin liquid experimental & numerical dataset (`10.7910/DVN/BDCTRX`) vs. Google Sycamore 53-qubit random circuit bitstrings (`10.5061/dryad.k6t1rj8`).
- **Diagnostics:** Compute Hamming-distance TwoNN/GRIDE intrinsic dimension and $H_0$/$H_1$ persistent homology on raw measurement bitstrings.
- **Expected Contrast:** Ground-state/topological Rydberg snapshots exhibit strong dimensional compression and non-trivial $H_1$ loop persistence, whereas deep random quantum circuits (Sycamore) exhibit Porter–Thomas anti-concentration—an empirical demonstration of **complete data-manifold breakdown** where measurement outcomes spread uniformly across the exponential $2^N$ bitstring hypercube.

### Experiment C: Direct Verification of Classical Phase-Space Obstruction (**Layer B1**)
- **Data:** Delft NV-center Bell test (`10.4121/uuid:6e19e9b2-4a2d-40b5-8dd3-a660bf3c0a31`) & NIST Bell test (`nist.gov/programs-projects/bell-test-research-software-and-data`).
- **Diagnostics:** Reconstruct empirical probability tables $p(a,b \mid x,y)$, verify no-signalling consistency on single-party marginals, compute the Abramsky–Brandenburger **contextual fraction** $CF(\mathbf{p})$ via linear programming, and test CHSH/Eberhard facet violations with finite-sample martingale $p$-values.
- **Falsification Criterion:** $CF(\mathbf{p}) > 0$ (statistically significant) rigorously rules out any smooth or discrete classical phase-space manifold admitting a global probability section.

### Experiment D: Gauge-Orbit Quotienting & Topological Defect Manifolds in Lattice QCD (**Layer B2** / **Layer C**)
- **Data:** Public $SU(3)$ ensembles via ILDG / JLDG / OpenLat (`https://hpc.desy.de/ildg`, `https://www.jldg.org/`, `https://openlat1.gitlab.io`).
- **Diagnostics:** Never run ambient-space LID directly on raw link matrices $U_\mu(x)$ (which are dominated by unphysical gauge-group fiber orbits of dimension $8 \times V$!). First project onto **gauge-invariant observables** (plaquettes, Wilson loops, center-projected vortices, topological charge density $q(x)$), then compute cubical/Vietoris–Rips persistent homology ($H_1, H_2$) across the deconfinement transition $T_c$.

### Critical Methodological Pitfalls to Guard Against
1. **Ambient Redundancy / Symmetry Fibers:** Raw microscopic coordinates (gauge links in QCD, arbitrary molecular rotations in QM9, permutation ordering of jet particles) inflate naive intrinsic dimension unless metrics are explicitly **quotiented by the physical symmetry group** (gauge invariance, $E(3)$, $S_n$ permutation invariance).
2. **Detector Smearing & Readout Noise:** Additive experimental noise ($\sigma$) creates an artificial ambient-dimension spike $d(r) \to D$ at small neighborhood radii $r \lesssim \sigma$; multi-scale estimators (GRIDE) are mandatory to distinguish true microscopic dimension from noise floors.
3. **Curse of Dimensionality & Finite-Sample Bias:** Nearest-neighbor estimators underestimate high intrinsic dimensions ($d \gtrsim 20$) when sample size $N \ll 2^d$; finite-size scaling in $N$ and synthetic null-model calibration (comparing against matched-covariance Gaussian or uniform hypercube nulls) are essential before claiming low-dimensional manifold structure.

---

## 6. Verified Reference List

1. **Abdo, A. A. et al.** (Fermi-LAT & GBM Collaborations) (2009). *A limit on the variation of the speed of light arising from quantum gravity*. **Nature**, 462, 331–334.
2. **Abbasi, R. et al.** (IceCube Collaboration) (2022). *Search for quantum gravity using astrophysical neutrino flavour with IceCube*. **Nature Physics**, 18, 1287–1292.
3. **Abramsky, S., & Brandenburger, A.** (2011). *The sheaf-theoretic structure of non-locality and contextuality*. **New Journal of Physics**, 13, 113036 (`arXiv:1102.0264`).
4. **Abramsky, S., Barbosa, R. S., Kishida, K., Lal, R., & Mansfield, S.** (2015). *Contextuality, Cohomology and Paradox*. **CSL 2015** (`arXiv:1502.03097`).
5. **Arute, F. et al.** (Google AI Quantum) (2019). *Quantum supremacy using a programmable superconducting processor*. **Nature**, 574, 505–510. Data: Dryad `10.5061/dryad.k6t1rj8`.
6. **Barreto, J., & Lidar, D.** (2026). *Compressed-sensing shadow tomography*. **Physical Review A**. Data: Zenodo `10.5281/zenodo.18625394`.
7. **Beuria, J.** (2023/2024). *Persistent homology of collider observations: when (w)hole matters*. **Physics Letters B** (`arXiv:2308.10588`); and *Intrinsic Geometry of Collider Observations and Forman Ricci Curvature* (`arXiv:2311.06610`).
8. **BIG Bell Test Collaboration** (2018). *Challenging local realism with human choices*. **Nature**, 557, 212–216 (`10.1038/s41586-018-0085-3`).
9. **Brown, B. C. A., Caterini, A. L., Ross, B. L., Cresswell, J. C., & Loaiza-Ganem, G.** (2023). *Verifying the Union of Manifolds Hypothesis for Image Data*. **ICLR 2023**.
10. **Brydges, T. et al.** (2019). *Probing Rényi entanglement entropy via randomized measurements*. **Science**, 364, 260–263. Data: Zenodo `10.5281/zenodo.2527010`.
11. **Cao, Z. et al.** (LHAASO Collaboration) (2024). *Stringent Tests of Lorentz Invariance Violation from LHAASO Observations of GRB 221009A*. **Physical Review Letters**, 133, 071501. Data: NHEPSDC `10.12402/opendata/LHAASO/20240829100037`.
12. **Cole, A., Loges, G. J., & Shiu, G.** (2021). *Quantitative and interpretable order parameters for phase transitions from persistent homology*. **Physical Review B**, 104, 104426.
13. **Denti, F., Doimo, D., Laio, A., & Mira, A.** (2022). *The generalized ratios intrinsic dimension estimator*. **Scientific Reports**, 12, 20005.
14. **Facco, E., d'Errico, M., Rodriguez, A., & Laio, A.** (2017). *Estimating the intrinsic dimension of datasets by a minimal neighborhood information*. **Scientific Reports**, 7, 12140.
15. **Fefferman, C., Mitter, S., & Narayanan, H.** (2016). *Testing the Manifold Hypothesis*. **Journal of the American Mathematical Society**, 29, 983–1049.
16. **Gianfrate, A. et al.** (2020). *Measurement of the quantum geometric tensor and of the anomalous Hall drift*. **Nature**, 578, 381–385.
17. **Giustina, M. et al.** (2015). *Significant-Loophole-Free Test of Bell's Theorem with Entangled Photons*. **Physical Review Letters**, 115, 250401 (`10.1103/PhysRevLett.115.250401`).
18. **Hensen, B. et al.** (2015). *Loophole-free Bell inequality violation using electron spins separated by 1.3 kilometres*. **Nature**, 526, 682–686. Data: 4TU.ResearchData `10.4121/uuid:6e19e9b2-4a2d-40b5-8dd3-a660bf3c0a31`.
19. **Jain, A. et al.** (2013). *Commentary: The Materials Project: A materials genome approach to accelerating materials innovation*. **APL Materials**, 1, 011002.
20. **Kang, M., Kim, S., Yang, B.-J., Comin, R. et al.** (2025). *Measurements of the quantum geometric tensor in solids*. **Nature Physics**, 21, 110–117.
21. **Kansal, R. et al.** (2021). *Particle Cloud Generation with Message Passing Generative Adversarial Networks*. **NeurIPS 2021** (`arXiv:2106.11535`). Data: Zenodo `10.5281/zenodo.6975118` / `6975117`.
22. **Komiske, P. T., Metodiev, E. M., & Thaler, J.** (2019). *The Metric Space of Collider Events*. **Physical Review Letters**, 123, 041801 (`arXiv:1902.02346`, `10.1103/PhysRevLett.123.041801`).
23. **Komiske, P. T., Mastandrea, R., Metodiev, E. M., Naik, P., & Thaler, J.** (2020). *Exploring the Space of Jets with CMS Open Data*. **Physical Review D**, 101, 034009 (`arXiv:1908.08542`, `10.1103/PhysRevD.101.034009`). Data: Zenodo `10.5281/zenodo.3340205`.
24. **Levina, E., & Bickel, P. J.** (2004). *Maximum Likelihood Estimation of Intrinsic Dimension*. **Advances in Neural Information Processing Systems (NIPS 2004)**.
25. **Li, L., Liu, T., & Xu, S.-J.** (2020). *Jet Topology* (`arXiv:2006.12446`).
26. **Mendes-Santos, T., Turkeshi, X., Dalmonte, M., & Rodriguez, A.** (2021). *Unsupervised Learning Universal Critical Behavior via the Intrinsic Dimension*. **Physical Review X**, 11, 011040.
27. **Mendes-Santos, T., Angelone, A., Rodriguez, A., Fazio, R., & Dalmonte, M.** (2021). *Intrinsic Dimension of Path Integrals: Data Mining Quantum Criticality and Emergent Simplicity*. **PRX Quantum**, 2, 030332.
28. **Mittal, S.** (2026). *Topology-Informed Jet Tagging using Persistent Homology* (`arXiv:2601.01450`).
29. **Olsthoorn, B., Hellsvik, J., & Balatsky, A. V.** (2020). *Finding hidden order in spin models with persistent homology*. **Physical Review Research**, 2, 043308.
30. **Ramakrishnan, R., Dral, P. O., Rupp, M., & von Lilienfeld, O. A.** (2014). *Quantum chemistry structures and properties of 134 kilo molecules*. **Scientific Data**, 1, 140022. Data: Figshare `10.6084/m9.figshare.c.978904`.
31. **Sale, N., Lucini, B., & Giansiracusa, J.** (2023). *Probing center vortices and deconfinement in SU(2) lattice gauge theory with persistent homology*. **Physical Review D**, 107, 034501 (`arXiv:2207.13392`).
32. **Sehayek, D., & Melko, R. G.** (2022). *Persistent Homology of $\mathbb{Z}_2$ Gauge Theories*. **Physical Review B**, 106, 085111 (`arXiv:2201.09856`).
33. **Semeghini, G. et al.** (2021). *Probing topological spin liquids on a programmable quantum simulator*. **Science**, 374, 1242–1247. Experimental & numerical data: Harvard Dataverse `10.7910/DVN/BDCTRX` (companion DMRG simulation archive: Zenodo `10.5281/zenodo.5553679`).
34. **Shalm, L. K. et al.** (2015). *Strong Loophole-Free Test of Local Realism*. **Physical Review Letters**, 115, 250402 (`10.1103/PhysRevLett.115.250402`).
35. **Stolz, B. J., Tanner, J., Harrington, H. A., & Nanda, V.** (2020). *Geometric anomaly detection in data*. **PNAS**, 117(33), 19664–19669.
36. **Tan, X. et al.** (2019). *Experimental Measurement of the Quantum Metric Tensor and Related Topological Phase Transition with a Superconducting Qubit*. **Physical Review Letters**, 122, 210401.
37. **Tran, Q. H.** (2021). *Topological Persistence Machine of Phase Transitions*. **Physical Review E**, 103, 052127 (`arXiv:2004.03169`).
38. **von Rohrscheidt, J., & Rieck, B.** (2023). *Topological Singularity Detection at Multiple Scales*. **ICML 2023**.
39. **Yu, M. et al.** (2020). *Experimental measurement of the quantum geometric tensor using coupled qubits in diamond*. **National Science Review**, 7(2), 254–260.
40. **Zanardi, P., Giorda, P., & Cozzini, M.** (2007). *Information-Theoretic Differential Geometry of Quantum Phase Transitions*. **Physical Review Letters**, 99, 100603.
