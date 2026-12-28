# Google Quantum AI Access & Self-Service Real QPU Execution Guide (2025–2026)

**Author:** `google-qai-partners`  
**Scope:** Verified landscape of Google Quantum AI (`quantum.googleapis.com`) allowlist partners and Willow access pathways, paired with an actionable engineering and pricing guide to running `Q-BRIDGE` (`M = 12..20`) on **real physical QPUs today** without a Google allowlist.  
**Verification Basis:** Live web research and direct verification of primary documentation (`quantumai.google`, `ibm.com/quantum`, `aws.amazon.com/braket/pricing`, `learn.microsoft.com/en-us/azure/quantum`, `docs.quantinuum.com`, `nqcc.ac.uk`, `blog.google`) cross-referenced against this repository's measured `Q-BRIDGE` circuit budgets ([`README.md`](../README.md), [`docs/env_capabilities.md`](env_capabilities.md), [`docs/qbridge_spec.md`](qbridge_spec.md)).

---

## Executive Summary

1. **Google Quantum AI (`quantum.googleapis.com`) Is Strictly Allowlist-Only:** Google's Quantum Computing Service (QCS) has no commercial self-service tier or public GCP price list. Both the GCP project ID and every individual user email must be explicitly allowlisted by an internal Google sponsor or approved program ([Cirq Access Docs](https://quantumai.google/cirq/google/access)), which is why `gcloud services list --available --filter="config.name=quantum.googleapis.com"` returns `Listed 0 items` on `<gcp-project>`.
2. **Real Willow Access Pathways in 2025–2026:** External researchers access Willow through (a) the competitive **Willow Early Access Program** ([`quantumai.google/willowearlyaccess`](https://quantumai.google/willowearlyaccess); first cycle closed **May 15, 2026**, future cycles announced on the same page), (b) regional/institutional agreements such as the **UK NQCC Willow access + £250k grant program**, the **$50M University of Chicago & University of Tokyo partnership**, or **REPLIQA** (life sciences), or (c) direct joint research collaboration with a Google Quantum AI researcher.
3. **Best Real Physical QPUs to Run `Q-BRIDGE` (`M = 12..20`) RIGHT NOW:**
   - **Best `$0` Immediate Real QPU (Highest Superconducting Fidelity):** **IBM Quantum Open Plan** ([`quantum.cloud.ibm.com`](https://quantum.cloud.ibm.com/)) — **10 free minutes every 28 days** (expandable to **180 free minutes/year** after logging 20 min) on 156-qubit Heron r2 **`ibm_kingston`** (`2.03 × 10⁻³` median 2Q error, native `cz` + `rzz`, 340k CLOPS). Enough free runtime to run all 30 real-IR `Q-BRIDGE` + `Penalty-QUBO` paired hardware benchmarks (`Exp 3C` + `Exp 6C`) at **`$0.00`**.
   - **Best Willow-Isomorphic 2D Square-Grid Twin (`0 SWAPs` Direct Port, `$0`–`$2/circuit`):** **IQM `Garnet` (20Q)** and **IQM `Emerald` (54Q)** — 2D square lattice, tunable couplers, native `CZ`, ~99.5% 2Q fidelity. Available via **IQM Resonance** (**30 free monthly credits**, `$0`) or **Amazon Braket** (**`$1.78`** / **`$1.94`** per 1,024-shot task). For lowest paid cost using the **already-authenticated `"<azure-subscription>"`** subscription, **Rigetti `Cepheus-1-108Q`** (108Q modular 2D square grid, native adiabatic `CZ`, ~99.1% 2Q fidelity) costs **`~$0.40–$1.00`** per 1,024-shot circuit on Azure (`$0.02/10ms`) or **`$0.74`** on Amazon Braket.
   - **Best Zero-SWAP All-to-All QPU for 3-Hop `ZZZ` Triples:** **AQT `IBEX-Q1` (12Q)** on Amazon Braket (**`$24.36`** per 1,024 shots, exact fit for `M = 12` with **0 SWAPs** even on 3-hop `ZZZ` triples), or **IonQ `Forte-1` (36Q, native `ZZ`)** on Amazon Braket (**`$82.22`** per 1,024 shots EM-off, flat per-shot — **>2× cheaper than Azure IonQ** for `Q-BRIDGE` gate counts). **Quantinuum `H2-1`/`H2-2` (56Q, `<0.1%` 2Q error, native `RZZ`)** is the fidelity gold standard, though PAYG requires sales onboarding (`Sales@Quantinuum.com`).
   - **Important 2026 Azure Quantum Update:** Microsoft phased out the automatic `$500` free Azure Quantum Credits per provider for new pay-as-you-go workspaces (the legacy credits URL now redirects to [`/pricing`](https://learn.microsoft.com/en-us/azure/quantum/pricing)), and Quantinuum retired **H1-1** on October 15, 2025 in favor of **H2**. On Amazon Braket, **Rigetti `Ankaa-3`** was retired and replaced by **`Cepheus-1-108Q`** (April 2026), and **IonQ `Aria`** was withdrawn from on-demand Braket in favor of **`Forte-1`**.

---

## Part 1: Google Quantum AI Hardware Access & Verified Partner Ecosystem

### 1.1 Verified Google Quantum AI Hardware & Research Partners

Only organizations with directly verified primary announcements, funding programs, or peer-reviewed Sycamore/Willow co-authorships are listed below.

#### A. Academic Partners (Verified Direct Hardware / Program Access)

| Institution | Verified Relationship & Hardware Milestone | Primary Source / Verification |
| :--- | :--- | :--- |
| **UC Santa Barbara (UCSB)** | Foundational hardware campus (2014 John Martinis group integration); Santa Barbara fabrication & superconducting QPU R&D; founding partner of Google Quantum AI + Google.org's **$10M+ REPLIQA** life-sciences quantum program (May 2026). | [Google Quantum AI](https://quantumai.google/), [REPLIQA Announcement (Google Blog)](https://blog.google/innovation-and-ai/models-and-research/quantum-computing/repliqa-quantum-computing-life-sciences/) |
| **Massachusetts Institute of Technology (MIT)** | Co-authored Sycamore quantum dynamics & traversable wormhole experiments (*Nature*, 2022); founding **REPLIQA** institution (2026); on **Dec 9, 2026**, signed a landmark multi-year commercial agreement for Google Quantum AI's **first on-premises quantum computer deployment** at MIT's **Quantum Systems Laboratory (Building 39)** (installation starting 2027, operational 2028). | [MIT QSL On-Prem Announcement (QCR)](https://quantumcomputingreport.com/google-quantum-ai-and-mit-announce-first-commercial-on-premises-quantum-computer-deployment-at-mits-quantum-systems-laboratory/), [REPLIQA Blog](https://blog.google/innovation-and-ai/models-and-research/quantum-computing/repliqa-quantum-computing-life-sciences/) |
| **University of Chicago & University of Tokyo** | Announced May 2023 (G7 Hiroshima): 10-year, **$50 million** Google Quantum AI partnership granting researchers at both universities direct access to Google's superconducting processors (72Q+ era onward) to accelerate fault-tolerant QC and workforce exchange. | [Google Blog: UChicago & UTokyo $50M Partnership](https://blog.google/innovation-and-ai/products/quantum-computing-partnership-chicago-tokyo-universities/) |
| **Stanford University** | Direct Sycamore hardware co-authorship on *Time-crystalline eigenstate order on a quantum processor* (*Nature*, 2021) and *Measurement-induced entanglement and teleportation on a noisy quantum processor* (*Nature*, 2023); joint 2026 cryptographic resource estimation (ECDLP-256) with Google Quantum AI and the Ethereum Foundation. | [Google Quantum AI Research](https://quantumai.google/), *Nature* (2021, 2023) |
| **Columbia University** | Direct Sycamore hardware co-authorship (Joonho Lee, David Reichman et al.) combining classical fermionic Quantum Monte Carlo with Sycamore hardware (*Unbiasing Fermionic Quantum Monte Carlo with a Quantum Computer*, *Nature* 2022). | [Google Quantum AI Review Blog](https://blog.google/innovation-and-ai/technology/research/2021-year-review-google-quantum-ai/) |
| **Caltech** | Direct Sycamore hardware co-authorship (Maria Spiropulu et al., with Harvard, MIT, Princeton) on *Traversable wormhole dynamics on a quantum processor* (*Nature*, 2022); joint 2025 theoretical & experimental frameworks on verifiable/generative quantum advantage (H.-Y. Huang, J. Preskill). | *Nature* (2022), Caltech / Google Quantum AI |
| **UC Berkeley** | Direct **Willow** hardware collaboration (Ashok Ajoy group) applying Willow's *Quantum Echoes* (OTOC) demonstration as a "molecular ruler" for NMR spin-echo molecular geometry (*Nature*, 2025). | *Nature* (2025), Google Quantum AI / UC Berkeley |
| **Harvard University** | Co-authored Sycamore traversable-wormhole hardware paper (*Nature*, 2022); founding partner in Google Quantum AI + Google.org's **$10M+ REPLIQA** program (May 2026, alongside MIT, UCSB, **UC San Diego**, and **University of Arizona**). | [REPLIQA Blog](https://blog.google/innovation-and-ai/models-and-research/quantum-computing/repliqa-quantum-computing-life-sciences/) |
| **ETH Zurich** | Direct **Willow / below-threshold QEC** co-authorship (ETH Zurich Dept. of Physics & ETH–PSI Quantum Computing Hub) on *Quantum Error Correction Below the Surface Code Threshold* (*Nature*, Dec 2024 / `arXiv:2408.13687`). | [ETH Zurich Research Collection](https://www.research-collection.ethz.ch/bitstreams/ff784bf1-6f08-48b5-a9c6-c61d13aba053/download) |
| **King's College London & UK Consortia (via NQCC)** | Direct **Willow** hardware access awarded via the UK National Quantum Computing Centre (NQCC) – Google Quantum AI partnership for 12-month projects (2026–2027) targeting chemistry, biology, and computational neuroscience. | [NQCC & Google Quantum AI Collaboration](https://www.nqcc.ac.uk/nqcc-and-google-quantum-ai-collaboration/) |

#### B. Government & National Laboratory Partners (Verified)

| Organization | Verified Role & Hardware / Validation Collaboration | Primary Source |
| :--- | :--- | :--- |
| **NASA QuAIL (NASA Ames Research Center)** | Long-standing partner since 2013; co-authored the 2019 Sycamore *Quantum Supremacy* paper (*Nature*), hardware-algorithm co-design, and QAOA/verification benchmarking. | [NASA: Google and NASA Achieve Quantum Supremacy](https://www.nasa.gov/technology/computing/google-and-nasa-achieve-quantum-supremacy/) |
| **Sandia National Laboratories** | Multi-year collaboration with Google Quantum AI; co-authored 2024 *PNAS* research developing quantum algorithms for electronic stopping powers in high-energy-density science / inertial confinement fusion relevant to NNSA stockpile stewardship. | [Sandia News: Sandia and Google Quantum Computing](https://www.sandia.gov/research/news/sandia-and-google-unleash-new-possibilities-in-quantum-computing/) |
| **UK National Quantum Computing Centre (NQCC)** | Bilateral partnership providing UK academic teams competitive direct access to **Google Willow** paired with **up to £250,000 in NQCC research grants** per project for 12-month runs (2026–2027). | [NQCC Willow Access Funding Call](https://www.nqcc.ac.uk/funding/access-to-googles-willow-processor-for-uk-researchers/) |
| **Oak Ridge National Laboratory (ORNL)** | HPC verification partner for the 2019 Sycamore milestone (adapting Google/NASA's `qFlex` simulator onto OLCF's **Summit** supercomputer) and classical baseline reference (**Frontier** exascale) for Willow's 2024 RCS benchmark. *(Note: HPC verification/benchmarking partner rather than a public QCS cloud-user hub.)* | [OLCF / ORNL Summit Verification Report](https://www.olcf.ornl.gov/2019/10/23/quantum-processors-are-now-challenging-conventional-hpc-systems/) |

#### C. Enterprise / Industry Research Partners (Verified)

| Enterprise Partner | Verified Collaboration Scope with Google Quantum AI | Primary Source |
| :--- | :--- | :--- |
| **Volkswagen** | Strategic partnership (announced 2017) spanning EV battery material simulation, traffic routing optimization, and automotive machine learning. | [Volkswagen Group Press Release](https://www.volkswagen-group.com/en/press-releases/volkswagen-ensures-intelligent-traffic-management-with-quantum-computers-16592) |
| **Daimler / Mercedes-Benz** | Strategic cooperation agreement (2018) targeting next-generation EV battery cell chemistry simulation and mobility/logistics optimization on Google quantum systems. | Daimler AG / Google Quantum AI (2018) |
| **Covestro** | Multi-year research partnership (announced July 2020) on industrial quantum chemistry algorithms and purification-based error mitigation tested on Google Sycamore hardware. | [Covestro: Quantum Computing for Chemistry](https://www.covestro.com/en/news-pages/ch/how-quantum-computing-can-benefit-chemistry) |
| **Boehringer Ingelheim** | Announced early 2021 as the **first pharmaceutical company** to partner with Google Quantum AI on molecular dynamics simulations and computer-aided drug design. | [Boehringer Ingelheim – Google Quantum AI Cooperation](https://www.boehringer-ingelheim.com/science-innovation/human-health-innovation/computational-science/cooperation-google-quantum-ai) |
| **BASF** | Joint research on fault-tolerant / error-corrected quantum chemistry algorithms, including cobalt-free **Lithium Nickel Oxide (LNO)** EV battery cathode materials. | [Google Blog: Real-World Quantum Applications](https://blog.google/innovation-and-ai/technology/research/google-quantum-computer-real-world-applications/) |

#### D. Explicit Verification Notes (Non-Partners / Unconfirmed Links)

To avoid conflating general quantum industry activity with Google QCS allowlist access:
- **JPMorgan Chase:** **No verified direct Google Quantum AI hardware/QCS partnership.** JPMorgan's publicly documented hardware collaborations are with IBM Quantum, Quantinuum/Honeywell, and Oxford Quantum Circuits (OQC) + AMD.
- **TU Delft (QuTech), RWTH Aachen, Forschungszentrum Jülich:** World-leading European quantum institutes that actively study, benchmark, and build decoders/simulations referencing Google's published Sycamore/Willow data, but **no formal QCS hardware-access partnership or primary Sycamore/Willow experimental co-authorship** was verified (unlike ETH Zurich on the 2024 below-threshold QEC *Nature* paper).

---

### 1.2 How an External Researcher or Startup Gets Google Willow / QCS Access (2025–2026)

Per Google's official documentation ([`quantumai.google/cirq/google/access`](https://quantumai.google/cirq/google/access), updated July 22, 2026):
- **Architecture & Gatekeeping:** Access runs via GCP's `quantum.googleapis.com` (`google.cloud.quantum.v1alpha1.QuantumEngineService`) and `cirq_google.Engine`. **Both** the GCP Project ID and every individual Google account email must be added to Google Quantum AI's internal allowlist by a **Google sponsor** or approved program. Approved users do **not** pay cloud billing for QCS QPU execution (*"You do not need billing information to use the service at this time"*).
- **There Is NO Self-Service Commercial Path:** Neither an individual GCP billing account (`<gcp-project>`) nor a startup credit card can enable `quantum.googleapis.com`.

#### Four Legitimate Pathways to Physical Willow Access

1. **Willow Early Access Program ([`quantumai.google/willowearlyaccess`](https://quantumai.google/willowearlyaccess)):**
   - **Status:** The initial cycle closed **May 15, 2026** and selected applicants have been notified. The page instructs researchers to monitor it for subsequent intake windows.
   - **Strict Requirements:**
     - An **anonymized** scientific proposal (no author names, emails, or bios) tailored specifically to Willow's 105Q 2D-grid architecture and realistic noise model.
     - Explicit quantum circuits and target paper-figure observables demonstrating scientific impact and pushing beyond routine classical simulation.
     - A **dedicated research group member** (e.g., PhD student or post-doc) committed to executing the experiment, plus employer/academic institution eligibility verification via the intake form.
   - **Fit for `Q-BRIDGE`:** Because this repository already validates `Q-BRIDGE` end-to-end on `willow_pink` (`GoogleCZTargetGateset`, `validate_circuit` PASS, `M = 12..100` compilation tables, and `M = 12..24` noisy trajectories), it directly satisfies Willow Early Access's *Feasibility* and *Noise-Awareness* criteria — especially if extended to `M = 36..50` beyond exact statevector simulation with a university co-PI.
2. **National / Regional Partner Calls (e.g., UK NQCC):**
   - UK-affiliated researchers can apply via NQCC's dedicated Willow access and £250k grant track ([`nqcc.ac.uk`](https://www.nqcc.ac.uk/funding/access-to-googles-willow-processor-for-uk-researchers/)). Watch for analogous US/Japan calls through UChicago/UTokyo's $50M program.
3. **Joint Research Sponsorship with a Google Quantum AI Researcher or Partner Lab:**
   - Co-authoring a research collaboration with a Google Quantum AI scientist (who acts as internal sponsor to allowlist your GCP project and email) or partnering with an already-allowlisted university lab (UCSB, MIT, UChicago, UTokyo, Stanford, UC Berkeley, Columbia, Caltech, Harvard, ETH Zurich, King's College London).
4. **Public Zero-Approval Google Hardware Twin (Available Today):**
   - `cirq-google 1.8.0` + `qsimcirq 0.22.1` Quantum Virtual Machine ([`quantumai.google/cirq/simulate/quantum_virtual_machine`](https://quantumai.google/cirq/simulate/quantum_virtual_machine)) exposes authentic `willow_pink` (105Q) and `weber`/`rainbow` (Sycamore) calibration snapshots locally and on GCP GPU — already operational in this repository.

---

## Part 2: Self-Service Real Physical QPUs Available RIGHT NOW (No Google Allowlist)

### 2.1 Verified 2025–2026 Master Comparison Matrix

| Platform & QPU | Paradigm & Topology | Qubits | Native 2Q Gate(s) | Typical Median 2Q Error (Fidelity) | Free Tier / Credits | Self-Service Paid Pricing | `Q-BRIDGE` (`M=12..20`) Compatibility |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **IBM Quantum** — `ibm_kingston` (Heron r2) + Heron fleet | Gate superconducting, **heavy-hex** | **156** | `cz`, `rzz` | **`2.03 × 10⁻³`** (`99.80%`; best edges `~1.3–1.4e-3`) | **10 min / 28 days FREE** (+ **180 min/yr** opt-in after 20 min logged) | PAYG `$96/min` (`$1.60/s`); Flex `$72/min`; Premium `$48/min` | **Excellent (`$0` start)**; `cz` + native `rzz`; moderate heavy-hex SWAPs vs 2D grid |
| **IQM Resonance (Direct)** — `Garnet` / `Emerald` | Gate superconducting, **2D square lattice** (tunable couplers) | **20 / 54** | `CZ` (+ `PRx`) | **`~5.0 × 10⁻³`** (`~99.5%`) | **30 free credits/mo** (`~60s` Garnet / `~40s` Emerald) | Prepaid PAYG (`~0.5` / `0.75` cr/s; base `~$0.30/QPU-s`) | **Exact 2D Willow twin (`0 SWAPs` 2-hop)**; native `CZ` |
| **AWS Braket** — IQM `Garnet` / `Emerald` (`eu-north-1`) | Gate superconducting, **2D square lattice** | **20 / 54** | `CZ` (+ `PRx`) | **`~5.0 × 10⁻³`** (`~99.5%`) | None on QPUs (1 hr/mo SV1 sim free yr 1) | **`$0.30/task`** + **`$0.00145`** (Garnet) / **`$0.00160`** (Emerald) per shot | **Exact 2D Willow twin**; **`$1.78`–`$1.94`** per 1,024-shot circuit |
| **AWS Braket** — Rigetti `Cepheus-1-108Q` (`us-west-1`) | Gate superconducting, **2D modular square grid** (12×9Q chiplets) | **108** | Adiabatic `CZ` (replaces `Ankaa-3` iSWAP) | **`~9.0 × 10⁻³`** (`99.1%`, trending to `99.5%`) | None on QPU | **`$0.30/task`** + **`$0.000425/shot`** | **Exact 2D Willow twin**; cheapest paid per-shot (**`$0.74`** / 1,024 shots) |
| **Azure Quantum** — Rigetti `Cepheus-1-108Q` | Gate superconducting, **2D modular square grid** | **108** | Adiabatic `CZ` | **`~9.0 × 10⁻³`** (`99.1%`) | Free simulator; `$500` auto-credits phased out | **`$0.02 / 10ms`** (`$120/min`) active QPU time (no shot fee) | **Ready on `"<azure-subscription>"`**; **`~$0.40–$1.00`** per 1,024-shot job |
| **AWS Braket** — AQT `IBEX-Q1` (`eu-north-1`) | Gate trapped-ion ($^{40}\text{Ca}^+$), **all-to-all** | **12** | `MS` / trapped-ion entangling | Calibrated weekly (trapped-ion class) | None on QPU | **`$0.30/task`** + **`$0.02350/shot`** (max 2,000 shots/task) | **Exact `M=12` 0-SWAP fit** (even for 3-hop `ZZZ` triples); **`$24.36`** / 1,024 shots |
| **AWS Braket** — IonQ `Forte-1` / `Forte-Enterprise-1` (`us-east-1`) | Gate trapped-ion, **all-to-all** (`Aria` retired on Braket) | **36** | Native `ZZ` (+ `GPi`, `GPi2`) | **`~3.5 × 10⁻³`** (`~99.65%`) | None on QPU | **`$0.30/task`** + **`$0.08000/shot`** (min 2,500 shots if EM on) | **Full `M=12..20` 0-SWAP all-to-all**; **`$82.22`** / 1,024 shots (EM off) |
| **Azure Quantum** — IonQ `Aria 1` / `Forte 1` | Gate trapped-ion, **all-to-all** | **25 / 36** | `MS` (`Aria`) / `ZZ` (`Forte`) | **`~4.0e-3`** (`Aria`) / **`~3.5e-3`** (`Forte`) | Free 36Q simulator; `$500` auto-credits phased out | Per gate-shot (`$0.000975`/`$0.001121` per 2Q-shot) + `$12.42`–`$168.20` min | **0-SWAP all-to-all**, but **~2× pricier** than Braket for `Q-BRIDGE` gate counts (`~$174+` / 1,024 shots) |
| **Azure Quantum** — Quantinuum `H2-1` / `H2-2` (`H1-1` retired Oct 2025) | Gate trapped-ion QCCD, **all-to-all** (`Helios` 98Q `<5e-4` newest gen) | **56** | Arbitrary-angle **`RZZ`** | **`< 1.0 × 10⁻³`** (`> 99.9%`) | Free syntax checker; research grants available | Sub `$125k–$175k/mo`; PAYG per **HQC** via `Sales@Quantinuum.com` | **Fidelity gold standard (`0 SWAPs`, native `RZZ`)**, but sales-gated PAYG |
| **AWS Braket** — QuEra `Aquila` (`us-east-1`) | **Analog** neutral atoms (2D optical tweezers) | **256** | Global Rydberg Hamiltonian (no digital 2Q gates) | Analog pulse regime | None on QPU | **`$0.30/task`** + **`$0.01000/shot`** | **Incompatible** with gate-model `Q-BRIDGE` (requires analog MIS reformulation) |
| **Azure Quantum** — PASQAL `FRESNEL` | **Analog** neutral atoms (Orion Beta) | **100** | Analog Rydberg pulse | Analog pulse regime | Free/paid emulators (`€15/hr`) | **`€3,000 / QPU-hour`** | **Incompatible** with digital gate-model `Q-BRIDGE` |
| **D-Wave Leap** — `Advantage` / `Advantage2` | **Quantum Annealing** (Zephyr / Pegasus) | **4,400+** | Quadratic Ising coupler $J_{ij} Z_i Z_j$ | Analog annealing noise / chain breaks | **1 min QPU/hybrid FREE** (30-day developer trial + LaunchPad) | Annual contracts (e.g. `~$70k/yr` Marketplace) or custom enterprise | **Baseline comparison ONLY** (cannot preserve $|x|=k$ or native `ZZZ`; requires Penalty-QUBO + ancillas) |

---

### 2.2 Provider Deep Dives & Verified Pricing Nuances

#### 1. IBM Quantum Platform (`https://quantum.cloud.ibm.com/`)
- **2025–2026 Platform Migration:** IBM migrated fully to IBM Cloud at [`quantum.cloud.ibm.com`](https://quantum.cloud.ibm.com/), accessed via `qiskit-ibm-runtime` (already verified macOS `arm64`-compatible on Python 3.12 in [`docs/env_capabilities.md`](env_capabilities.md)).
- **Free Open Plan ([IBM Blog, March 16, 2026](https://www.ibm.com/quantum/blog/open-plan-updates)):**
  - **Standard allowance:** **10 minutes of real QPU runtime every 28 days** (rolling window), unlimited classical simulation.
  - **180-minute annual expansion:** Non-trial Open Plan users who log **20 minutes of compute in any 12-month period** can opt in to a one-time **180-minute allocation for the next 12 months** usable at any pace, plus access to the **IBM Quantum Credits Program** for grant-funded extensions.
  - **Hardware included:** 156-qubit Heron r2 **`ibm_kingston`** (up to **340k CLOPS**, median 2Q error **`2.03 × 10⁻³`**, dynamic circuits) alongside the Open Plan Heron fleet (`ibm_fez`, `ibm_marrakesh`, `ibm_torino` rotate by fleet lifecycle).
- **Paid Plans ([`ibm.com/quantum/products`](https://www.ibm.com/quantum/products)):** Pay-As-You-Go starts at **`$96/min`** (`$1.60/s`, billed per active QPU second); Flex prepaid blocks start at **`$72/min`**; Premium starts at **`$48/min`**.
- **Native Gateset:** `cz`, `rzz`, `rx`, `rz`, `sx`, `x`, `id` on a **heavy-hex** lattice.

#### 2. Amazon Braket (`https://aws.amazon.com/braket/pricing/` & [`braket-devices`](https://docs.aws.amazon.com/braket/latest/developerguide/braket-devices.html))
- **Billing Formula:** Flat **`$0.30` per task** + **per-shot fee** independent of circuit depth or gate count. *(AWS Free Tier gives 1 hr/mo of SV1 on-demand simulation for the first 12 months, not physical QPU time.)*
- **Verified Live QPU Catalog (Late 2026):**
  - **Rigetti `Cepheus-1-108Q`** (`us-west-1`, launched April 2026, replacing retired `Ankaa-3`): 108 qubits across a 3×4 array of twelve 9-qubit chiplets, **native adiabatic `CZ`** (~60 ns), ~99.1% median 2Q fidelity → **`$0.30 + $0.000425/shot`**.
  - **IQM `Garnet`** (20Q) & **`Emerald`** (54Q) (`eu-north-1`): 2D square lattice with tunable couplers, **native `CZ` + `PRx`**, ~99.5% median 2Q fidelity → **`$0.30 + $0.00145/shot`** (Garnet) / **`$0.30 + $0.00160/shot`** (Emerald).
  - **AQT `IBEX-Q1`** (`eu-north-1`): 12-qubit $^{40}\text{Ca}^+$ trapped-ion, **all-to-all connectivity**, max 2,000 shots/task → **`$0.30 + $0.02350/shot`**.
  - **IonQ `Forte-1` & `Forte-Enterprise-1`** (`us-east-1`, replacing withdrawn `Aria`): 36-qubit trapped-ion, **all-to-all connectivity**, native **`ZZ` + `GPi`/`GPi2`**, ~99.65% 2Q fidelity → **`$0.30 + $0.08000/shot`** (**minimum 2,500 shots = `$200.30`** when error mitigation is enabled).
  - **QuEra `Aquila`** (`us-east-1`): 256-atom analog neutral-atom QPU → **`$0.30 + $0.01000/shot`** (Analog Hamiltonian Simulation only — not gate-model).
- **Local Workspace Prerequisite:** `aws` CLI is installed (`/opt/homebrew/bin/aws`), but the local session is expired (`aws login` required before submitting tasks).

#### 3. IQM Resonance Direct (`https://resonance.iqm.tech/`)
- Direct self-service cloud from IQM with **30 free monthly credits** on the Starter tier — **no AWS account required**:
  - `IQM Garnet` (20Q 2D square lattice, native `CZ`): `~0.5 credits/sec` (**~60 free QPU seconds/month**).
  - `IQM Emerald` (54Q 2D square lattice, native `CZ`): `~0.75 credits/sec` (**~40 free QPU seconds/month**).
  - `IQM Sirius` (24Q star topology, 16 active qubits): `~0.3 credits/sec`.
- Prepaid pay-as-you-go credits do not expire (base commercial reference `~$0.30/QPU-sec`), plus timeslot reservations to bypass public queues.

#### 4. Microsoft Azure Quantum (`https://learn.microsoft.com/en-us/azure/quantum/pricing`)
- **Workspace Status on This Machine:** `az` CLI is **already authenticated** to active subscription `"<azure-subscription>"` ([`docs/env_capabilities.md`](env_capabilities.md)). Only registering `Microsoft.Quantum` and creating an Azure Quantum Workspace (with explicit user spend approval) is needed to submit live QPU jobs.
- **2026 Credit Reality Check:** Microsoft discontinued the automatic `$500` free Azure Quantum Credits per provider for general new pay-as-you-go workspaces (`azure-quantum-credits` now redirects directly to `/pricing`), and standard `$200` Azure free trial credits cannot pay for physical QPU providers. Classical simulators (IonQ 36Q simulator, Rigetti simulator) remain **free**; physical QPUs run on Pay-As-You-Go meters or targeted academic/research grants.
- **Verified Live Provider Rates on Azure Quantum:**
  - **Rigetti `Cepheus-1-108Q`:** **`$0.02 per 10-millisecond`** of QPU execution time (`$2.00/sec` = `$120/min`), zero per-shot surcharge.
  - **IonQ (`Aria 1` 25Q; `Forte 1` / `Forte Enterprise 1` 36Q):** Billed in **Azure Quantum Tokens (AQT)** by gate-shots:
    - `Aria 1`: `$0.000220 / 1Q-gate-shot`, `$0.000975 / 2Q-gate-shot`; minimum **`$12.4166`** (EM off) / **`$97.50`** (EM on, default).
    - `Forte 1` / `Forte Enterprise 1`: `$0.0001645 / 1Q-gate-shot`, `$0.001121 / 2Q-gate-shot`; minimum **`$25.7899`** (EM off) / **`$168.195`** (EM on, default).
  - **Quantinuum (`H2-1` / `H2-2`, 56Q; `H1-1` retired Oct 15, 2025 per [PCN](https://docs.quantinuum.com/systems/_static/assets/pcns/H1%20Product%20Change%20Notification%202025_07_15%20System%20Model%20H1%20Retirement.pdf)):** Billed in **HQC** (`5 + C·(N_1q + 10·N_2q + 5·N_m)/5000`). Standard/Premium monthly subscriptions are `$125,000`–`$175,000/month`; queued Pay-As-You-Go H2 access requires contacting `Sales@Quantinuum.com`. *(Quantinuum's newest 98-qubit **Helios** system achieves `<5 × 10⁻⁴` physical 2Q error via $^{137}\text{Ba}^+$ junction routing.)*
  - **PASQAL (`FRESNEL` / `FRESNEL_CAN1`, 100Q neutral-atom analog):** **`€3,000 / QPU-hour`** (`€15 / emulator-hour`).

#### 5. D-Wave Leap (`https://cloud.dwavesys.com/leap/`)
- **Free Developer Trial:** **1 minute of real QPU/hybrid solver time** (30-day window) on Advantage / Advantage2 (4,400+ qubits) + unlimited local Ocean SDK (`dimod`, `dwave-samplers`, already installed in `.venv`) + Leap IDE; qualified teams can apply for extended trial time via the **Leap Quantum LaunchPad** program.
- **Commercial Access:** Quote-based subscriptions and annual marketplace contracts (e.g., `~$70,000/year` AWS Marketplace Leap Access).
- **Exact Role for `Q-BRIDGE`:** Because D-Wave is an analog quantum annealer solving unconstrained 2-local QUBOs, it **cannot** implement Dicke-subspace conservation, chiral counterdiabatic `fSim` fusion, or ancilla-free `ZZZ` parity ladders. Its value is strictly as a **live physical-QPU Penalty-QUBO baseline** (via `to_quadratized_qubo`) to benchmark against gate-model `Q-BRIDGE`.

---

## Part 3: Hardware-to-`Q-BRIDGE` (`M = 12..20`) Engineering Fit & Exact Cost Estimates

### 3.1 Measured `Q-BRIDGE` Circuit Workload Profile (From This Repo)

From our live `willow_pink` experiments ([`README.md`](../README.md)):

| Benchmark Regime | Qubits ($M$) | Budget ($k$) | Depth ($p$) | 2D-Grid Native `CZ` Count | 2D-Grid SWAPs | All-to-All Equivalent 2Q Gates (`0 SWAPs`) | Typical 1Q Gates | Standard Shots |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Hop Trap 1 / HotpotQA** (`Exp 2`, `Exp 3C`) | `12` | `3` | `2` | **`111`** | **`0.0`** | `~100–111` | `~220` | `1,024` |
| **3-Hop MuSiQue / TREC-COVID** (`Exp 3C`, `Exp 6C`) | `12` | `3` | `2` | **`116–212`** | **`1.6–31.2`** | **`~115–125`** *(saves 3–94 2Q gates!)* | `~240` | `1,024` |
| **2-Hop Trap 1** (`Exp 2`) | `16` | `4` | `2` | **`151`** | **`0.0`** | `~140–151` | `~300` | `1,024` |
| **3-Hop TREC-COVID** (`Exp 6C`) | `16` | `4` | `2` | **`280`** | **`41.7`** | **`~155–165`** *(saves ~125 2Q gates!)* | `~320` | `1,024` |
| **2-Hop / 3-Hop Native Pool** (`Exp 5C`, `Exp 5D`) | `20` | `4` | `2` | **`174–261`** | **`0.0–21.1`** | **`~174–200`** *(saves ~63 2Q gates!)* | `~360` | `1,024` |

### 3.2 Exact Estimated Dollar Cost Per Single `Q-BRIDGE` Circuit (`1,024` Shots)

| Self-Service Target | `M = 12` 2-Hop (`~111` 2Q) | `M = 12` 3-Hop `ZZZ` (`~120` 2Q all-to-all / `212` 2D) | `M = 16` 3-Hop `ZZZ` (`~160` 2Q all-to-all / `280` 2D) | `M = 20` (`~190` 2Q all-to-all / `261` 2D) | Total Cost for 10 Paired Questions (`20` Circuits, 1,024 Shots) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IBM `ibm_kingston` (Open Plan)** | **`$0.00`** (~1–3s QPU) | **`$0.00`** (~1–3s QPU) | **`$0.00`** (~2–4s QPU) | **`$0.00`** (~2–4s QPU) | **`$0.00`** (~40–80s of 600s free quota!) |
| **IQM Resonance (`Garnet`/`Emerald`, Free Tier)** | **`$0.00`** (~1–2 cr) | **`$0.00`** (~1–2 cr) | **`$0.00`** (~1–2 cr) | **`$0.00`** (~1–2 cr) | **`$0.00`** (fits in 30 free credits/mo!) |
| **AWS Braket — Rigetti `Cepheus-1-108Q`** | **`$0.74`** | **`$0.74`** | **`$0.74`** | **`$0.74`** | **`$14.70`** |
| **Azure (`<azure-subscription>`) — Rigetti `Cepheus-1-108Q`** | **`~$0.40–$1.00`** | **`~$0.40–$1.00`** | **`~$0.50–$1.20`** | **`~$0.50–$1.20`** | **`~$10–$22`** |
| **AWS Braket — IQM `Garnet` (20Q)** | **`$1.78`** | **`$1.78`** | **`$1.78`** | **`$1.78`** | **`$35.70`** |
| **AWS Braket — IQM `Emerald` (54Q)** | **`$1.94`** | **`$1.94`** | **`$1.94`** | **`$1.94`** | **`$38.77`** |
| **AWS Braket — AQT `IBEX-Q1` (12Q All-to-All)** | **`$24.36`** | **`$24.36`** *(0 SWAPs!)* | N/A (>12Q) | N/A (>12Q) | **`$487.28`** (`M=12` only; `$122` at 256 shots) |
| **AWS Braket — IonQ `Forte-1` (36Q All-to-All, EM off)** | **`$82.22`** | **`$82.22`** *(0 SWAPs!)* | **`$82.22`** *(0 SWAPs!)* | **`$82.22`** *(0 SWAPs!)* | **`$1,644.40`** (`$415` at 256 shots) |
| **Azure (`<azure-subscription>`) — IonQ `Aria 1` (EM off)** | `~$161–$173` | `~$174–$186` *(0 SWAPs!)* | `~$227–$240` *(0 SWAPs!)* | `~$271–$283` *(0 SWAPs!)* | `~$3,500–$5,500` *(avoid at 1,024 shots; use Braket)* |
| **Azure — Quantinuum `H2-1` (56Q All-to-All, `RZZ`)** | `~286 HQC` *(use 128–256 shots → 40–75 HQC)* | `~312 HQC` *(0 SWAPs!)* | `~414 HQC` *(0 SWAPs!)* | `~491 HQC` *(0 SWAPs!)* | Sales-gated PAYG (`Sales@Quantinuum.com`) |

> **Critical Pricing Trap Discovered:** Because **Azure Quantum IonQ** bills **per gate-shot** (`$0.000975–$0.001121` per 2Q gate × shots) whereas **Amazon Braket IonQ `Forte-1`** bills a **flat `$0.08/shot`** regardless of gate count, running a `Q-BRIDGE` circuit (~110–190 2Q gates, 1,024 shots) on **Braket IonQ `Forte-1` (`$82.22`) is >2×–3× cheaper than Azure IonQ (`$174–$283`)** — and gives you the newer 36Q native-`ZZ` Forte processor instead of 25Q Aria!

### 3.3 Verdict: Which Real QPU Is the Best Match for `Q-BRIDGE` Today?

1. **Overall Winner (Zero-Cost Production Validation): IBM Quantum Open Plan (`ibm_kingston`, 156Q Heron r2)**
   - **Why:** Free (`$0`, 10 min/28d → 180 min/yr), **best superconducting 2Q fidelity (`2.03 × 10⁻³` median CZ error)** — close to Google Willow's error regime — plus native `cz` AND `rzz` gates, and plenty of qubits (`156Q`) to run `M = 12, 16, 20` (and even compile `M = 50..100`!).
   - **Tradeoff:** Heavy-hex connectivity (degree 2–3) introduces modest routing SWAPs relative to a 2D square grid, though `W_m` spanning-tree initialization stays **0 SWAPs** and `ibm_kingston`'s `2.5×` lower CZ error largely compensates.
2. **Exact Architectural Twin to Google Willow (Best Paid / Free 2D Square Grid): IQM `Garnet` (20Q) & `Emerald` (54Q)**
   - **Why:** 2D square lattice (degree 4) with tunable couplers + native `CZ` + `~99.5%` 2Q fidelity. `Q-BRIDGE`'s exact 2D-grid tile co-embedding and **0-SWAP** inter-before-intra mixer port **1-to-1 with zero algorithmic modification** (`$0` via IQM Resonance's 30 free monthly credits, or **`$1.78`–`$1.94`** per 1,024-shot task on AWS Braket).
   - **Fastest Paid Run Using Existing Local Credentials:** **Rigetti `Cepheus-1-108Q`** on the already-authenticated **`"<azure-subscription>"`** subscription (`~$0.40–$1.00`/circuit, native adiabatic `CZ`, 108Q modular 2D square grid) — slightly higher 2Q error (`~0.9%`) than IQM (`~0.5%`) and IBM (`~0.2%`), making it ideal for cheap `Q-BRIDGE vs Penalty-QUBO` survival-gap demonstrations (`M = 12..16`).
3. **Best Zero-SWAP Showcase for 3-Hop `ZZZ` Triples (`MuSiQue` / `TREC-COVID`):**
   - On 2D grids (`willow_pink`), non-adjacent 3-hop `ZZZ` triples were the **only** source of SWAPs in `Q-BRIDGE` (`31–42` SWAPs = `93–126` extra `CZ` gates in Exp 6C!).
   - For a **high-impact 0-SWAP trapped-ion validation**:
     - **`M = 12` (`Exp 3C` / `Exp 6C`):** **AQT `IBEX-Q1` (12Q)** on AWS Braket at **`$24.36`** per 1,024 shots (or **`$6.32`** at 256 shots).
     - **`M = 16..20` (`Exp 5D` / `Exp 6C`):** **IonQ `Forte-1` (36Q, native `ZZ`)** on AWS Braket at **`$20.78`** (256 shots, EM off) or **`$82.22`** (1,024 shots, EM off).
     - **If pursuing an academic grant:** **Quantinuum `H2-1`/`H2-2`** (56Q, `<0.1%` 2Q error, native `RZZ`, 0 SWAPs) will deliver the cleanest raw-shot `Q-BRIDGE` fidelity on earth.
4. **Annealing Baseline Companion (`$0`):** **D-Wave Leap Free Tier** (1 min Advantage2 QPU time) to benchmark real-QPU quantum annealing (`Penalty-QUBO` + Freedman–Drineas ancillas) directly against gate-model `Q-BRIDGE`.

---

## Part 4: Concrete Action Playbook

### Path A — `$0` Real Hardware Run Today (Recommended First Step: IBM `ibm_kingston` + IQM Resonance)

1. **IBM Quantum Open Plan (`ibm_kingston`, 156Q Heron r2):**
   - Sign in at [`https://quantum.cloud.ibm.com/`](https://quantum.cloud.ibm.com/), create an Open Plan instance, and export `IBM_QUANTUM_TOKEN`.
   - Convert `Q-BRIDGE` Cirq circuits via `cirq.qasm(circuit)` (or OpenQASM 3) → `qiskit.qasm2.loads(...)` → `generate_preset_pass_manager(optimization_level=3, backend=backend)` → `SamplerV2(mode=backend)`.
   - Run 10–20 paired `Q-BRIDGE` vs `Penalty-QUBO` real-IR queries (`M = 12` & `M = 16`, `1,024` shots) inside the free 10-minute 28-day window (`~1–2` minutes total QPU time).
2. **IQM Resonance (`Garnet` 20Q, 2D Square Grid):**
   - Sign up at [`https://resonance.iqm.tech/`](https://resonance.iqm.tech/) (30 free monthly credits), install `iqm-client[cirq]` or `qiskit-iqm`, and execute the exact 2D-grid `Q-BRIDGE` circuits directly on `Garnet` (`M = 12, 16, 20`) with native `CZ` and **0 SWAPs** on 2-hop instances.

### Path B — `<$20` Immediate Paid Run on Already-Authenticated Azure (`"<azure-subscription>"`) or AWS Braket

1. **Azure Quantum (`Rigetti Cepheus-1-108Q`, ~$10–$22 for 20 circuits):**
   ```zsh
   az provider register --namespace Microsoft.Quantum
   az extension add --name quantum
   ```
   Create an Azure Quantum workspace on `"<azure-subscription>"` with the **Rigetti Pay-As-You-Go** provider enabled (`$0.02/10ms`, native adiabatic `CZ`), and submit `Q-BRIDGE` circuits via `azure-quantum[qiskit]` or QIR.
2. **Amazon Braket (`IQM Garnet` `$1.78`/circuit or `Rigetti Cepheus` `$0.74`/circuit):**
   Re-authenticate `aws login`, enable Braket in `eu-north-1` (IQM Garnet/Emerald, AQT IBEX-Q1) or `us-west-1` (Rigetti Cepheus), and submit via `amazon-braket-sdk` (`braket.circuits.Circuit` or OpenQASM 3).

### Path C — Real-QPU 3-Hop Zero-SWAP Showcase (`<$100` Budget)

- Run 3–4 flagship hard 3-hop `Q-BRIDGE` instances (e.g., `Exp 3C` MuSiQue `k=3` + `Exp 6C` TREC-COVID `Q15`/`Q18` at `M = 12`) on **AWS Braket AQT `IBEX-Q1`** (`$24.36`/circuit at 1,024 shots, or `$6.32` at 256 shots) to empirically demonstrate **0 SWAPs on 3-hop `ZZZ` parity ladders** vs 2D-grid superconducting processors.

### Path D — Positioning `Q-BRIDGE` for Physical Google Willow Access (2027+)

1. Monitor [`https://quantumai.google/willowearlyaccess`](https://quantumai.google/willowearlyaccess) for the next proposal cycle following the May 15, 2026 cohort.
2. Pair our existing `willow_pink` QVM results (`Exp 2`, `Exp 3C`, `Exp 5C/5D`, `Exp 6C`) with an `M = 36..50` beyond-classical-simulation circuit proposal (where our Exp 4/6B scaling proves `Q-BRIDGE` compiles to `~450–660 CZ` with `0 SWAPs` while exact CP-SAT hits its timeout wall).
3. Partner with an academic PI at an existing Google Quantum AI collaborator (e.g., UTokyo, UChicago, UCSB, MIT, Stanford, UC Berkeley, Columbia, ETH Zurich, or a UK NQCC university) who can supply the required dedicated PhD/post-doc researcher and institutional eligibility.

---

## Verified Primary Sources & URLs

- **Google Quantum AI Willow Early Access Program:** [`https://quantumai.google/willowearlyaccess`](https://quantumai.google/willowearlyaccess)
- **Google Quantum AI Cirq Access & Authentication (`quantum.googleapis.com`):** [`https://quantumai.google/cirq/google/access`](https://quantumai.google/cirq/google/access)
- **Google Quantum AI Quantum Virtual Machine (`willow_pink` / `weber`):** [`https://quantumai.google/cirq/simulate/quantum_virtual_machine`](https://quantumai.google/cirq/simulate/quantum_virtual_machine)
- **UK NQCC & Google Quantum AI Willow Partnership & Grants:** [`https://www.nqcc.ac.uk/nqcc-and-google-quantum-ai-collaboration/`](https://www.nqcc.ac.uk/nqcc-and-google-quantum-ai-collaboration/) | [`https://www.nqcc.ac.uk/funding/access-to-googles-willow-processor-for-uk-researchers/`](https://www.nqcc.ac.uk/funding/access-to-googles-willow-processor-for-uk-researchers/)
- **Google Quantum AI + UChicago & UTokyo ($50M Partnership):** [`https://blog.google/innovation-and-ai/products/quantum-computing-partnership-chicago-tokyo-universities/`](https://blog.google/innovation-and-ai/products/quantum-computing-partnership-chicago-tokyo-universities/)
- **Google Quantum AI + REPLIQA (Harvard, MIT, UCSB, UCSD, U. Arizona):** [`https://blog.google/innovation-and-ai/models-and-research/quantum-computing/repliqa-quantum-computing-life-sciences/`](https://blog.google/innovation-and-ai/models-and-research/quantum-computing/repliqa-quantum-computing-life-sciences/)
- **Google Quantum AI + MIT Quantum Systems Lab On-Premises Deployment (Dec 2026):** [`https://quantumcomputingreport.com/google-quantum-ai-and-mit-announce-first-commercial-on-premises-quantum-computer-deployment-at-mits-quantum-systems-laboratory/`](https://quantumcomputingreport.com/google-quantum-ai-and-mit-announce-first-commercial-on-premises-quantum-computer-deployment-at-mits-quantum-systems-laboratory/)
- **Google Quantum AI Collaborations (NASA, ORNL, Sandia, ETH Zurich, Boehringer, BASF, Covestro, VW):**
  - NASA: [`https://www.nasa.gov/technology/computing/google-and-nasa-achieve-quantum-supremacy/`](https://www.nasa.gov/technology/computing/google-and-nasa-achieve-quantum-supremacy/)
  - ORNL Summit: [`https://www.olcf.ornl.gov/2019/10/23/quantum-processors-are-now-challenging-conventional-hpc-systems/`](https://www.olcf.ornl.gov/2019/10/23/quantum-processors-are-now-challenging-conventional-hpc-systems/)
  - Sandia: [`https://www.sandia.gov/research/news/sandia-and-google-unleash-new-possibilities-in-quantum-computing/`](https://www.sandia.gov/research/news/sandia-and-google-unleash-new-possibilities-in-quantum-computing/)
  - ETH Zurich (*Nature* 2024 QEC): [`https://www.research-collection.ethz.ch/bitstreams/ff784bf1-6f08-48b5-a9c6-c61d13aba053/download`](https://www.research-collection.ethz.ch/bitstreams/ff784bf1-6f08-48b5-a9c6-c61d13aba053/download)
  - Boehringer Ingelheim: [`https://www.boehringer-ingelheim.com/science-innovation/human-health-innovation/computational-science/cooperation-google-quantum-ai`](https://www.boehringer-ingelheim.com/science-innovation/human-health-innovation/computational-science/cooperation-google-quantum-ai)
  - BASF / Google Real-World Applications: [`https://blog.google/innovation-and-ai/technology/research/google-quantum-computer-real-world-applications/`](https://blog.google/innovation-and-ai/technology/research/google-quantum-computer-real-world-applications/)
  - Covestro: [`https://www.covestro.com/en/news-pages/ch/how-quantum-computing-can-benefit-chemistry`](https://www.covestro.com/en/news-pages/ch/how-quantum-computing-can-benefit-chemistry)
  - Volkswagen: [`https://www.volkswagen-group.com/en/press-releases/volkswagen-ensures-intelligent-traffic-management-with-quantum-computers-16592`](https://www.volkswagen-group.com/en/press-releases/volkswagen-ensures-intelligent-traffic-management-with-quantum-computers-16592)
- **IBM Quantum Platform, Open Plan Updates & Products:** [`https://quantum.cloud.ibm.com/`](https://quantum.cloud.ibm.com/) | [`https://www.ibm.com/quantum/blog/open-plan-updates`](https://www.ibm.com/quantum/blog/open-plan-updates) | [`https://www.ibm.com/quantum/products`](https://www.ibm.com/quantum/products)
- **Amazon Braket Pricing, Supported Devices & Launch Blogs:** [`https://aws.amazon.com/braket/pricing/`](https://aws.amazon.com/braket/pricing/) | [`https://docs.aws.amazon.com/braket/latest/developerguide/braket-devices.html`](https://docs.aws.amazon.com/braket/latest/developerguide/braket-devices.html) | [Rigetti Cepheus-1-108Q](https://aws.amazon.com/blogs/quantum-computing/amazon-braket-launches-rigetti-cepheus-1-108q-superconducting-device/) | [IQM Emerald 54Q](https://aws.amazon.com/blogs/quantum-computing/amazon-braket-launches-new-54-qubit-superconducting-quantum-processor-from-iqm/) | [AQT IBEX-Q1](https://aws.amazon.com/blogs/quantum-computing/amazon-braket-launches-trapped-ion-quantum-computer-from-alpine-quantum-technologies/)
- **IQM Resonance Direct Platform:** [`https://resonance.iqm.tech/`](https://resonance.iqm.tech/)
- **Microsoft Azure Quantum Pricing & Providers:** [`https://learn.microsoft.com/en-us/azure/quantum/pricing`](https://learn.microsoft.com/en-us/azure/quantum/pricing) | [IonQ](https://learn.microsoft.com/en-us/azure/quantum/provider-ionq) | [Quantinuum](https://learn.microsoft.com/en-us/azure/quantum/provider-quantinuum) | [Rigetti](https://learn.microsoft.com/en-us/azure/quantum/provider-rigetti) | [PASQAL](https://learn.microsoft.com/en-us/azure/quantum/provider-pasqal)
- **Quantinuum H1 Retirement Notice & Helios Technical Roadmap:** [`H1 Retirement PCN (PDF)`](https://docs.quantinuum.com/systems/_static/assets/pcns/H1%20Product%20Change%20Notification%202025_07_15%20System%20Model%20H1%20Retirement.pdf) | [`Quantinuum Technical Perspective`](https://www.quantinuum.com/blog/technical-perspective-by-the-end-of-the-decade-we-will-deliver-universal-fault-tolerant-quantum-computing)
- **D-Wave Leap Cloud Platform:** [`https://cloud.dwavesys.com/leap/`](https://cloud.dwavesys.com/leap/) | [`https://www.dwavequantum.com/products/cloud-platform`](https://www.dwavequantum.com/products/cloud-platform)
