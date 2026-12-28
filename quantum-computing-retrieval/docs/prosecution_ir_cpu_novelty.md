# Hostile Reviewer #2 Prosecution Brief: CPU-Runnable IR & Quantum-Inspired Components of `Q-BRIDGE`

**Prosecutor:** `prosecutor-ir-cpu` (ACL / NeurIPS / SIGIR / WWW Program Committee Audit)  
**Target Audited:** The CPU-executable Information Retrieval & Classical/Quantum-Inspired pipeline of `Q-BRIDGE`:
1. **Stage 2a:** Peierls-Flux Chiral Continuous-Time Quantum Walk (CTQW) on a Bipartite Passage–Entity Graph ([chiral_walk.py](../src/qbridge/chiral_walk.py#L243-L709))
2. **Stage 2b:** Complex Density-Matrix Interference & Redundancy Scoring ([chiral_walk.py](../src/qbridge/chiral_walk.py#L369-L449), [chiral_walk.py](../src/qbridge/chiral_walk.py#L803-L810))
3. **Stage 3 (CPU-Solved):** Non-Submodular Quadratic + 3-Hop Evidence Set Selection (`MHMF-ES`) solved via CPU `Swap-SA` / `CP-SAT` / `Tabu` ([hamiltonian.py](../src/qbridge/hamiltonian.py#L1-L176), [baselines.py](../src/qbridge/baselines.py#L291-L553))
4. **Empirical IR Claims:** Experiment 3 HotpotQA & MuSiQue ([exp3_real_ir.json](../results/exp3_real_ir.json), [exp3_real_ir.csv](../results/exp3_real_ir.csv)) and Experiment 6 BEIR TREC-COVID ([exp6_beir_treccovid.json](../results/exp6_beir_treccovid.json), [exp6_beir_treccovid.csv](../results/exp6_beir_treccovid.csv))

---

## Executive Verdict: The Brutal, Unfiltered Truth

**If you submitted the CPU/IR side of `Q-BRIDGE` to SIGIR, ACL, WWW, or NeurIPS today, it would be desk-rejected or receive unanimous Strong Reject (1/10) scores on both novelty and empirical validity.**

To answer the user's direct question straight — *without softening, spinning, or hiding behind quantum jargon*:

1. **Did you invent something genuinely new on the CPU/IR side?** **NO.** Every core conceptual ingredient already exists in 2004–2026 published literature:
   - Bipartite passage–entity graph propagation for multi-hop RAG is **HippoRAG** (NeurIPS 2024) & **HippoRAG 2** (ICML/arXiv 2025).
   - Complex Peierls-phase Magnetic Laplacians on directed graphs are **MagNet** (NeurIPS 2021) & **SigMaNet** (AAAI 2023); Chiral CTQWs breaking time-reversal symmetry / sedentarity are **Zimborás et al.** (*Sci. Rep.* 2013), **Lu et al.** (*PRA* 2016), **Frigerio & Paris** (*LAA* 2023), and **Forgehieri et al.** (chiral CTQW link prediction); CTQW graph propagation for ML is **CTQW-GNN** (Zhan et al., CIKM 2026, `arXiv:2608.20738`).
   - Complex density-matrix interference & redundancy control for RAG is a degraded rehash of **QPRP** (Zuccon & Azzopardi, ECIR 2010), **Piwowarski et al.** (CIKM 2010), **QLM** (Sordoni et al., SIGIR 2013), **QPDN/CNM** (Wang et al., WWW 2019; Li et al., NAACL 2019), and **QMMR** (Sánchez-Bellido et al., Dec 2026, `arXiv:2612.28510`).
   - Formulating multi-hop RAG evidence selection on HotpotQA as binary relevance + complementarity + coverage − redundancy optimization solved via classical Simulated Annealing / Ising / unconventional solvers is **literally published verbatim in Singh & Vadlamani (July 2026, `arXiv:2607.12334`)**, sitting atop **Gillick & Favre (2009)** ILP selection, **Ferrari Dacrema et al. (2021–2022)**, and **QuantumCLEF (2024–2026)**.
2. **Even worse — four of the CPU/IR code's headline mechanisms are mathematically degenerate, dead code, or experimental artifacts that we proved directly against your own codebase:**
   - **Dead Code #1 (`lambda_cov = 0.0`):** The "Multi-Facet" coverage term in `MHMF-ES` is hardcoded to `facet_sets=(), lambda_cov=0.0` in [chiral_walk.py](../src/qbridge/chiral_walk.py#L789-L794) and is **never activated once across Experiments 1–6**.
   - **Dead Code #2 (`I_ij < 0` is 0.0000%):** Across **all three real datasets** (HotpotQA `n=180`, MuSiQue `n=150`, TREC-COVID `n=40` — over 70,000 passage pairs), **0.000000%** of pairs have negative interference $I_{ij} < 0$. The constructive-interference code branch ([chiral_walk.py](../src/qbridge/chiral_walk.py#L804-L810)) never fires once, and turning off `lambda_int` changes HotpotQA `M=20, k=2` exact CP-SAT SF-EM by **`0.0000` (0/180 questions)**.
   - **Experimental Artifact #3 (Hub-Injection Bug):** The flagship Exp 3A claim that Chiral CTQW jumps **+10.0 pp (`0.4333 → 0.5333`)** under 6-hub injection is **NOT chiral hub suppression**. Injecting 6 uniform hubs into every passage increases mean passage degree from `4.0 → 10.0`, shrinking all coupling weights $1.6/\sqrt{\deg_d \deg_e}$ by $\sim 0.63\times$, which is mathematically equivalent to shortening the over-evolved walk time $t=(0.6,1.2,1.8)$ to $(0.3,0.6,0.9)$. We verified that (a) halving $t$ on *clean* passages with **zero hubs** reproduces the exact same jump (`0.4333 → 0.5278`), and (b) turning off **both** the hub penalty (`kappa = 0.0`) **and** Peierls chirality (`peierls_flux = 0.0`) *still* jumps undirected CTQW from `0.4167 → 0.5111` (+9.44 pp) under hub injection.
   - **Gauge-Invariance & Parity-Hack Flaw #4:** On a single bridge entity ($d_1 - e - d_2$, a tree), Peierls phases are **100% pure gauge** (mathematically identical to $\varphi = 0$). On symmetric 4-cycles, the relevance-gradient phase cancels around the loop, leaving only an arbitrary **sort-order parity hack** `parity_sign = 1.0 if (e_idx % 2 == 0) else -1.0` ([chiral_walk.py](../src/qbridge/chiral_walk.py#L320-L333)).
3. **Is the CPU prototype remotely competitive with 2025–2026 classical SOTA multi-hop RAG or BEIR retrieval?** **NO — it is not even competitive with its own simple baselines on clean data.**
   - On **clean HotpotQA (`M=20`, Distractor — where 100% of gold passages are already handed to the model!)**, `Chiral CTQW` (`33.9%` SF-EM@2) loses *statistically significantly* to plain 33M-param `bge-small` Dense (`46.1%`, `p=0.007`) and Hybrid (`46.7%`, `p=0.0038`), and exact global optimization of MHMF (`Exact CP-SAT`, `44.4%` at `k=2`, `55.0%` at `k=3`) **loses to plain Hybrid Top-k** (`46.7%` / `60.0%`) and gets **crushed by simple Greedy Marginal MHMF** (`50.0%` / `69.4%`, up to **−14.4 pp**!).
   - On **MuSiQue 3-hop (`M=20, k=3`)**, adding the signature 3-body cubic term $T_{ij\ell}$ **reduces** exact CP-SAT SF-EM by **−5.33 pp (`22.7% → 17.3%`)** because regex entity chaining recovers the true gold triple on only `15/75` (`20.0%`) of questions while flooding the Hamiltonian with ~7.2 false triples/question. On 4-hop, **every method scores `0.0%` SF-EM**.
   - On **BEIR TREC-COVID (`171,332` docs)**, `Chiral CTQW` finishes **dead last** (`nDCG@4 = 0.7736`, significantly *worse* than undirected CTQW `0.7896`, `p=0.0488`), and `Swap-SA`/`CP-SAT` is **strictly dominated on every single metric** (`nDCG`, `Dedup-nDCG`, `nrRel`, `ILD`, `Concept Coverage`) by **1998 Cosine-MMR** (once fairly calibrated to $\alpha=0.40$ on the same 10-query split) at `M=16, k=4` and `M=20, k=5`, and **massacred** at `M=60, 80, 100` by both plain `Dense Top-k` and `CosMMR(0.70)`.
   - Against real 2024–2026 classical SOTA — **HippoRAG 2** (`96.3%` R@5 HotpotQA over **9,221** passages; `74.7%` R@5 MuSiQue over **11,656** passages), **bge-reranker-v2-m3** (`0.818` TREC-COVID nDCG@10), **monoT5-3B** (`0.807`), **e5-mistral-7b / NV-Embed-v2** (`0.82–0.86`), and **DeBERTa/RoBERTa multi-hop selectors** (`63.3%` strict sentence-level Sup EM on HotpotQA; `79.2%` Support F1 on MuSiQue) — `Q-BRIDGE`'s CPU IR stack is **20–40 points behind reality**.

*(Scope note: This prosecution audits ONLY the CPU-runnable IR/classical/quantum-inspired algorithms and real-dataset IR claims. Whether Stage-3's superconducting gate-model compilation — e.g., `fSim`-fused CD-Dicke-QAOA on Google Willow — has standalone quantum-circuit novelty is outside this brief and prosecuted separately.)*

---

## Mandatory Component-by-Component Novelty Verdict Table

| Component in `Q-BRIDGE` (CPU / IR Side) | Verdict | Closest Prior Art (2004–2026) | Brutal Technical Justification |
| :--- | :---: | :--- | :--- |
| **Stage 2a: Bipartite Passage–Entity Graph Construction** ([chiral_walk.py](../src/qbridge/chiral_walk.py#L194-L294)) | **`ALREADY EXISTS`** | **HippoRAG** (Jimenez Gutierrez et al., NeurIPS 2024); **HippoRAG 2** (ICML/arXiv 2025); **LightRAG** (EMNLP 2025) | Regex proper-noun + title matching into a passage–entity bipartite graph is a *strictly weaker*, heuristic downgrade of HippoRAG 2's LLM-OpenIE triple + passage-node graph with synonym edges. |
| **Stage 2a: Peierls-Flux Chiral CTQW Propagation** ([chiral_walk.py](../src/qbridge/chiral_walk.py#L297-L341), [L614-L699](../src/qbridge/chiral_walk.py#L614-L699)) | **`INCREMENTAL RECOMBINATION`** *(and empirically broken)* | **MagNet** (Zhang et al., NeurIPS 2021); **SigMaNet** (Fiorini et al., AAAI 2023); **Zimborás et al.** (2013); **Lu et al.** (2016); **Frigerio & Paris** (2023); **CTQW-GNN** (Zhan et al., CIKM 2026, `arXiv:2608.20738`); **Forgehieri et al.** (chiral CTQW link prediction) | No prior paper put Frigerio–Paris/MagNet Peierls phases verbatim onto a HippoRAG passage–entity graph, so it is a recombination rather than a direct copy. **However**, on 2-hop trees the phase is pure gauge, symmetric 4-cycles cancel the gradient leaving an arbitrary `e_idx % 2` hack, clean real IR shows **zero** significant lift over undirected CTQW (and significant *loss* on TREC-COVID), and the Exp 3A "hub-injection win" is a degree-rescaling time-step artifact. |
| **Stage 2b: Complex Density-Matrix Interference & Redundancy** ([chiral_walk.py](../src/qbridge/chiral_walk.py#L369-L449), [L803-L810](../src/qbridge/chiral_walk.py#L803-L810)) | **`ALREADY EXISTS`** *(and mathematically degenerate)* | **van Rijsbergen** (2004); **QPRP** (Zuccon & Azzopardi, ECIR 2010); **Piwowarski et al.** (CIKM 2010); **QLM** (Sordoni et al., SIGIR 2013); **NNQLM/QMWF** (Zhang et al., 2018); **QPDN/CNM** (Wang et al., WWW 2019; Li et al., NAACL 2019); **QMMR** (Sánchez-Bellido et al., Dec 2026, `arXiv:2612.28510`) | Direct conceptual rehash of QPRP/QPDN/QMMR. Worse, in `chiral_walk.py`, query facets are never even embedded (faked via passage averages `w @ emb_mat`), `R_ij` collapses to phase-damped $\cos^2$, `I_ij < 0` is **0.0000%** across >70,000 real pairs (dead code), and disabling `lambda_int` changes HotpotQA `M=20` exact CP-SAT SF-EM by **`0.0000`**. |
| **Stage 3 (CPU): Quadratic Multi-Hop Evidence Selection (`r_i, B_ij, R_ij, cov`) solved via SA / Tabu / CP-SAT** ([hamiltonian.py](../src/qbridge/hamiltonian.py#L1-L176), [baselines.py](../src/qbridge/baselines.py#L291-L553)) | **`ALREADY EXISTS`** | **Singh & Vadlamani** (July 2026, `arXiv:2607.12334` — HotpotQA 6-term QUBO + SA/Ising); **Gillick & Favre** (2009 ILP); **Lin & Bilmes** (2011); **Cho et al.** (2019); **Ferrari Dacrema et al.** (2021–2022); **G-Retriever PCST** (He et al., NeurIPS 2024); **QuantumCLEF** (2024–2026); **SetR** (2024/2025) | **Direct scoop by Singh & Vadlamani (`arXiv:2607.12334`)**: identical binary passage variables, linear relevance, pairwise complementarity/synergy, pairwise redundancy, budget constraint, HotpotQA distractor benchmark, and CPU SA/Tabu baselines — except Singh & Vadlamani actually implemented requirement coverage (whereas Q-BRIDGE hardcoded `lambda_cov = 0.0` everywhere!) and evaluated real LLM Answer EM/F1 against SetR. Textbook Swap-SA and OR-Tools CP-SAT have zero novelty. |
| **Stage 3 (CPU): 3-Hop Cubic Chain Term (`+λ_3 T_ijl x_i x_j x_l`)** ([chiral_walk.py](../src/qbridge/chiral_walk.py#L452-L517), [hamiltonian.py](../src/qbridge/hamiltonian.py#L140-L143)) | **`INCREMENTAL RECOMBINATION`** *(and empirically harmful)* | Higher-order PUBO/HUBO optimization (Freedman & Drineas 2005; Shaydulin et al. 2024); multi-hop path extraction (**PathRAG**, AAAI 2026; **BeamDR**, NAACL 2021) | Extending quadratic QUBO evidence selection to cubic 2-path triples $T_{ij\ell} = \sqrt{B_{ij} B_{j\ell}}(1 - R_{i\ell})$ is an incremental higher-order extension. On real MuSiQue 3-hop (`n=75`), regex triple recall is only `20.0%` (`15/75`), causing $T_{ij\ell}$ to **degrade** exact CP-SAT SF-EM by **−5.33 pp (`0.2267 → 0.1733`)** and `Q-BRIDGE` SF-EM by **−4.00 pp (`0.2000 → 0.1600`)**. |
| **End-to-End CPU Multi-Hop RAG System Competitiveness (2025–2026)** | **`NOT COMPETITIVE`** | **HippoRAG 2** (2025); **IRCoT** (2023); **PathRAG** (AAAI 2026); **Query-Aware Spreading Activation** (`arXiv:2606.30133`); **bge-reranker-v2-m3**; **monoT5-3B**; **e5-mistral-7b / NV-Embed-v2** | Trails real 2024–2026 classical SOTA by **20–45 points** while evaluating on artificially pre-filtered `M=12/20` distractor pools instead of 10k–5M document corpora; loses to its own greedy heuristic on HotpotQA and to 1998 Cosine-MMR on TREC-COVID. |

---

## Prosecution 1: Stage 2a — Peierls-Flux Chiral CTQW on Passage–Entity Graphs

### 1.1 Prior Art Overlap (2012–2026)

`Q-BRIDGE` frames Stage 2a ([qbridge_spec.md](qbridge_spec.md#L219-L226)) as discovering hidden bridge passages via a Peierls-flux Chiral CTQW over a bipartite passage–entity graph $G_{\text{bip}} = (V_D \cup V_E, E_{\text{bip}})$ with hub-suppressing entity potentials $\epsilon_e = \kappa \log(1 + \deg(e))$ and directed edge phases $e^{i\varphi_{de}}$. Every single pillar of this construction already exists:

1. **Bipartite Passage–Entity Graph + Associative Walk for Multi-Hop RAG:**
   - **HippoRAG** (Jimenez Gutierrez et al., *NeurIPS 2024*) pioneered entity-KG construction + Personalized PageRank (PPR) for multi-hop RAG on **HotpotQA, MuSiQue, and 2WikiMultiHopQA**, explicitly attacking the exact same multi-hop bridge-discovery problem.
   - **HippoRAG 2** (Jimenez Gutierrez et al., *ICML / arXiv 2025*, *"From RAG to Memory: Non-Parametric Continual Learning for Large Language Models"*) went even closer to `Q-BRIDGE`'s graph topology: it explicitly incorporates **direct passage nodes alongside phrase/entity nodes** in a unified heterogeneous passage–entity graph, runs PPR seeded by both dense passage retrieval and LLM-filtered triples, and achieves **96.3% Recall@5 on HotpotQA** and **74.7% Recall@5 on MuSiQue** over corpus-wide pools of **9,221** and **11,656** passages.
   - **Query-Aware Spreading Activation** (Makarov & Glybovets, June 2026, `arXiv:2606.30133`) already diagnosed and fixed the exact limitation of query-blind PPR on multi-hop KGs by inserting per-step cosine semantic gates executed in a single Neo4j Cypher query, beating HippoRAG by **+5.3 EM / +3.4 F1** on MuSiQue.
   - **Modern GraphRAG (2024–2026):** **Microsoft GraphRAG** (2024), **G-Retriever** (He et al., *NeurIPS 2024* — Prize-Collecting Steiner Tree optimization over textual graphs), **SubgraphRAG** (ICLR 2025 — directional structural distances + parallel triple scoring), **LightRAG** (EMNLP 2025), **PathRAG** (AAAI 2026 — flow-based relational path pruning specifically to avoid neighborhood/hub noise on multi-hop QA), and **KGP / KG-RAG** all thoroughly occupy the graph-based multi-hop RAG design space.
   - By contrast, `chiral_walk.py` uses a crude **regex proper-noun extractor** (`_PROPER_PHRASE_RE`, [chiral_walk.py](../src/qbridge/chiral_walk.py#L121-L123)) + Wikipedia title string-matching on 12–20 candidate passages. That is a massive *regression* in graph quality relative to HippoRAG 2 and PathRAG.

2. **Magnetic Laplacian & Peierls Phase $e^{i\Phi}$ on Directed Graphs:**
   - **MagNet** (Zhang, He, Brugnone, Perlmutter, & Hirn, *NeurIPS 2021*, *"MagNet: A Neural Network for Directed Graphs"*) popularized the complex Hermitian **Magnetic Laplacian** with Peierls phase $e^{i 2\pi q (A_{uv} - A_{vu})}$ to encode edge directionality in graph machine learning.
   - **SigMaNet** (Fiorini et al., *AAAI 2023*) extended the Magnetic Laplacian to **signed directed graphs** ($L^\sigma$), handling both positive/negative weights and directionality simultaneously.
   - Recent GraphRAG/KG spectral work (e.g., Magnetic Laplacian positional encodings for directed knowledge graphs such as CSEncoder and spectral KPM Magnetic Laplacian comparison) already applies Magnetic Laplacians to directed KG reasoning.

3. **Chiral CTQWs & Quantum Walks in Graph ML / IR:**
   - **Physics Foundations:** **Zimborás et al.** (*Scientific Reports* 3, 2361, 2013, *"Quantum Transport Enhancement by Time-Reversal Symmetry Breaking"*), **Lu et al.** (*Physical Review A* 93, 042302, 2016, *"Chiral Quantum Walks"*), and **Frigerio & Paris** (*Linear Algebra and its Applications* 673, 28–45, 2023, *"Swift Chiral Quantum Walks"*) already established all the underlying mathematics of Peierls-phase chiral CTQWs breaking time-reversal symmetry and suppressing sedentarity/back-scattering.
   - **Applied Chiral CTQW on Complex Networks:** **Forgehieri et al.** (*"Link prediction with swarms of chiral quantum walks"*) already applied chiral CTQWs ($e^{-i H_\phi t}$) to link prediction / missing-relation discovery in real networks, explicitly noting sensitivity to evolution time $t$ and using ensembles of chiral phases.
   - **Quantum Walks in GNNs & IR:** **Paparo & Martin-Delgado** (*Sci. Rep.* 2012, 2013 — Quantum PageRank on complex networks), **Dernbach et al.** (*Applied Network Science* 2019 — Quantum Walk Neural Networks), **Melucci** (2008, 2015 — quantum walks / operational models for IR), and **CTQW-GNN** (Zhan, Gao, Li, Liu, & Sun, *ACM CIKM 2026*, `arXiv:2608.20738` — unitary CTQW propagator $e^{-iHt}$ on graphs preventing over-smoothing and heterophily collapse, with a Lieb–Robinson bound for choosing $t$).

**Exact Novelty Assessment:** Did a single prior paper apply Frigerio–Paris chiral CTQWs *specifically* to a bipartite passage–entity graph for multi-hop RAG? **No exact 1:1 prior paper was located.** However, dropping MagNet/Frigerio–Paris complex edge phases onto a regex-built HippoRAG bipartite graph is textbook **INCREMENTAL RECOMBINATION** — and as we prove next, **the implementation itself is mathematically flawed and empirically fails.**

---

### 1.2 Mathematical & Empirical Takedown of `chiral_walk.py`

#### Flaw 1: Gauge-Triviality on Single-Bridge Paths and the Arbitrary `e_idx % 2` Parity Hack
In [chiral_walk.py](../src/qbridge/chiral_walk.py#L317-L338), the Peierls phase on edge $(d, e)$ is defined as:
```python
parity_sign = 1.0 if (e_idx % 2 == 0) else -1.0
...
grad = (float(r_norm[d]) - mean_r) / (max_dev + 1e-6)
role_bias = -0.35 if is_title else 0.35
phase = 0.5 * phi0 * (grad * (0.55 + 0.45 * specificity) + 0.25 * role_bias * parity_sign)
```
A first-year quantum mechanics or spectral graph theory referee will destroy this in two sentences:
1. **Pure Gauge on Trees (Single-Bridge Hops):** Any complex phase on a tree edge can be removed by a diagonal unitary gauge transformation $D = \operatorname{diag}(e^{i\alpha_v})$, leaving all transition probabilities $|\langle d_j | e^{-iHt} | d_i \rangle|^2$ **identically unchanged**. In our read-only audit of HotpotQA `M=12` (`n=180`), **56 / 180 (31.1%)** of gold pairs share **0 or 1 entity** (`0` entities: `8`; `1` entity: `48`), where no passage–entity 4-cycle exists between the gold pair.
2. **Gradient Cancellation on Symmetric 4-Cycles & Sort-Order Hack:** Around a bipartite 4-cycle $d_1 \to e_1 \to d_2 \to e_2 \to d_1$, the net gauge-invariant Aharonov–Bohm magnetic flux is:
   $$\Phi_\square = \big(\varphi(d_1, e_1) - \varphi(d_2, e_1)\big) + \big(\varphi(d_2, e_2) - \varphi(d_1, e_2)\big).$$
   Whenever $e_1$ and $e_2$ connect the same pair (or similar-relevance neighborhoods), the `grad` terms **cancel identically**, leaving non-zero magnetic flux *exclusively* from `parity_sign = +1 if (e_idx % 2 == 0) else -1` — a completely unphysical hack that depends on whether an entity's sorted index `e_idx` happens to be even or odd! Unsurprisingly, across HotpotQA `M=12`, the mean absolute difference between the chiral and undirected bridge matrices is negligible: **$\text{mean}|B_{\text{chiral}} - B_{\text{undir}}| = 0.00225$**.

#### Flaw 2: Clean Real-World IR Shows ZERO Statistically Significant Lift from Chirality — and Significant Degradation vs. Plain Dense / Undirected CTQW
Pulling directly from [exp3_real_ir.csv](../results/exp3_real_ir.csv) (`HotpotQA heldout_180, clean`) and [exp6_beir_treccovid.csv](../results/exp6_beir_treccovid.csv) (`TREC-COVID held_out_40`):

| Dataset & Clean Regime | Metric | `Dense` (`bge-small`) | `Hybrid` | `PPR` | `Undir. CTQW` ($\varphi=0$) | **`Chiral CTQW`** ($\varphi=\pi/2$) | `Chiral` vs. `Undir.` Significance | `Chiral` vs. `Dense`/`Hybrid` Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **HotpotQA `M=12, k=2` clean** | SF-EM | **`0.4833`** | `0.4556` | `0.4056` | `0.4167` | `0.4333` | 4 vs 1 (`mc p = 0.375` **n.s.**) | **Loses to Dense (−5.0 pp) & Hybrid (−2.2 pp)** |
| **HotpotQA `M=20, k=2` clean** | SF-EM | `0.4611` | **`0.4667`** | `0.3333` | `0.3556` | `0.3389` | Chiral **worse** (−1.7 pp, `p=0.25`) | **Significantly WORSE than Dense (`p=0.0071`) & Hybrid (`p=0.0038`)** |
| **HotpotQA `M=12, k=3` clean** | SF-EM | `0.6222` | `0.6722` | `0.6556` | `0.7167` | `0.7222` | 4 vs 3 (`mc p = 1.000` **n.s.**) | Beats Dense (`p=0.0079`), **n.s.** vs Hybrid (`p=0.222`) & Undir (`p=1.0`) |
| **HotpotQA `M=20, k=3` clean** | SF-EM | `0.5778` | `0.6000` | `0.5556` | `0.5889` | `0.6111` | `mc p = 0.289` (**n.s.**) | **n.s.** vs Dense (`p=0.480`), Hybrid (`p=0.885`), PPR (`p=0.164`) |
| **TREC-COVID `M=16, k=4`** | nDCG@4 | **`0.8163`** | `0.8092` | `0.7847` | `0.7896` | `0.7736` | **Chiral WORSE (`W_p = 0.0488`)** | **Dead last among all neural/graph methods!** |
| **TREC-COVID `M=16, k=4`** | Dedup-nDCG@4 | `0.4466` | **`0.4606`** | `0.3850` | `0.3943` | `0.3822` | Chiral worse (`B_p = 0.075`) | **Significantly WORSE than Dense (`p=0.0316`) & Hybrid (`p=0.005`)** |
| **TREC-COVID `M=20, k=5`** | nDCG@5 | `0.8055` | **`0.8064`** | `0.7637` | `0.7601` | `0.7619` | `W_p = 0.853` (**n.s.**) | **Loses to Dense (−4.4 pp) & Hybrid (−4.5 pp)** |
| **TREC-COVID `M=20, k=10`** | nDCG@10 | `0.7623` | **`0.7664`** | `0.7336` | `0.7449` | `0.7437` | Chiral worse (`W_p = 0.296`) | **Loses to Dense (−1.9 pp) & Hybrid (−2.3 pp)** |

Not a single clean benchmark in the entire repository shows a statistically significant win for Peierls chirality ($\varphi = \pi/2$) over undirected CTQW ($\varphi = 0$). On `TREC-COVID M=16, k=4`, turning on Peierls flux causes a *statistically significant drop* (`W_p = 0.0488`).

#### Flaw 3 (Smoking Gun): The Exp 3A "Hub-Injection Win" Is a Degree-Rescaling / Evolution-Time Bug
In [exp3_real_ir.json](../results/exp3_real_ir.json), injecting 6 synthetic global hub entities (`generic_wiki_hub_0..5`) into every passage in [run_exp3_real_ir.py](../experiments/run_exp3_real_ir.py#L739-L746) mysteriously caused `chiral_ctqw` SF-EM@2 to **jump upward by +10.0 percentage points** (`0.4333 → 0.5333` at `M=12, k=2`; `0.3389 → 0.4333` at `M=20, k=2`). How on earth does injecting *distractor noise hubs* improve retrieval by +10%?

We ran a controlled read-only diagnostic directly against `chiral_walk.py` on the exact same `HotpotQA heldout_180` (`M=12`) split:

| Controlled Diagnostic Variant (`HotpotQA heldout_180`, `M=12`) | Mean Passage Degree $\overline{\deg_d}$ | SF-EM@2 | SF-EM@3 | Mean $B_{ij}$ |
| :--- | :---: | :---: | :---: | :---: |
| `clean`, `chiral` ($\varphi=\pi/2$), $\kappa=0.35$, default $t=(0.6, 1.2, 1.8)$ | `4.0` | `0.4333` | `0.7222` | `0.0247` |
| **`clean`, `chiral` ($\varphi=\pi/2$), $\kappa=0.35$, halved $t=(0.3, 0.6, 0.9)$ (ZERO HUBS!)** | `4.0` | **`0.5278`** | **`0.7722`** | `0.0054` |
| **`clean`, `undirected` ($\varphi=0$), $\kappa=0.35$, halved $t=(0.3, 0.6, 0.9)$ (ZERO HUBS, ZERO CHIRALITY!)** | `4.0` | **`0.5167`** | **`0.7667`** | `0.0057` |
| `hub_injected` (+6 hubs), `chiral` ($\varphi=\pi/2$), $\kappa=0.35$, $t=(0.6, 1.2, 1.8)$ | `10.0` | `0.5333` | `0.7556` | `0.0187` |
| **`hub_injected` (+6 hubs), `chiral` ($\varphi=\pi/2$), $\kappa=0.00$ (NO HUB PENALTY!)** | `10.0` | **`0.5167`** | `0.7333` | `0.0207` |
| **`hub_injected` (+6 hubs), `undirected` ($\varphi=0$), $\kappa=0.00$ (NO CHIRALITY, NO HUB PENALTY!)** | `10.0` | **`0.5111`** | **`0.7444`** | `0.0211` |

**Busted.** Adding 6 uniform hub entities to all 12 passages inflates every passage's degree from `4.0 → 10.0`, which via `base_w = 1.6 / math.sqrt(deg_d * deg_e)` ([chiral_walk.py](../src/qbridge/chiral_walk.py#L326)) shrinks every real coupling weight $H_{de}$ by $\sqrt{4/10} \approx 0.63\times$. Inside $\exp(-i H t)$, rescaling $H \to 0.63 H$ is mathematically identical to shortening the uncalibrated default walk times $t = (0.6, 1.2, 1.8)$ down to $\sim (0.38, 0.76, 1.13)$, stopping the walk from overshooting into distractors! Even with **zero hub penalty ($\kappa = 0$) and zero Peierls phase ($\varphi = 0$)**, hub injection boosts undirected CTQW by **+9.44 pp (`0.4167 → 0.5111`)** — and simply halving $t$ on *clean* graphs without hubs already achieves `0.5278` (`chiral`) vs `0.5167` (`undir`, a 2-question difference out of 180). Meanwhile, PPR uses a stationary row-stochastic Markov chain ($t \to \infty$), so hub dilution genuinely hurts PPR instead of rescaling its walk time. **The entire Exp 3A hub-injection advantage claim is an experimental artifact.**

---

## Prosecution 2: Stage 2b — Complex Density-Matrix Interference

### 2.1 Prior Art Overlap (2004–2026)

Stage 2b ([chiral_walk.py](../src/qbridge/chiral_walk.py#L369-L449)) claims to construct a multi-facet query density matrix $\rho_q = \sum_f w_f |\psi_{q,f}\rangle\langle\psi_{q,f}|$ and complex passage states $|\phi_i\rangle = \mathbf{e}_i \odot e^{i\boldsymbol{\theta}_i}$ to compute squared-overlap redundancy $R_{ij} = |\langle \phi_i | \phi_j \rangle|^2$ and cross-facet interference $I_{ij} = \operatorname{Re}(\langle \phi_i | \rho_q | \phi_j \rangle \langle \phi_j | \phi_i \rangle)$.

This is **100% ALREADY EXISTING** Quantum-Inspired IR (QIIR) theory spanning 22 years:
- **van Rijsbergen (2004)** (*The Geometry of Information Retrieval*): Hilbert-space document states and Gleason/Born-rule projective measurement.
- **Zuccon & Azzopardi (ECIR 2010, QPRP)**: Explicitly introduced quantum interference $I_{12} = 2\sqrt{P(d_1)P(d_2)}\cos\theta_{12}$ to model interdependent document ranking — destructive interference for redundancy and constructive interference for complementarity.
- **Piwowarski, Frommholz, Lalmas, & van Rijsbergen (CIKM 2010)**: Explicitly formalized multi-faceted information needs as mixed-state **density matrices** $\rho_q = \sum_f p_f |\psi_f\rangle\langle\psi_f|$.
- **Sordoni, Nie, & Bengio (SIGIR 2013, QLM)** & **Zhang et al. (AAAI 2018, NNQLM; CIKM 2018, QMWF)**: Density-matrix representations and neural quantum-like language models for QA matching.
- **Wang, Li, Melucci, & Song (WWW 2019, QPDN)** & **Li, Wang, & Melucci (NAACL 2019, CNM)**: Complex-valued Hilbert-space text embeddings factoring amplitude and complex phase polarity, feeding complex density matrices and projective measurements.
- **Sánchez-Bellido, Consuegra-Ayala, Muñoz, & Lloret (Dec 2026, `arXiv:2612.28510`, QMMR)**: Directly applies density-matrix redundancy ($\rho_{\mathcal{S}} = \frac{1}{|\mathcal{S}|}\sum_{x\in\mathcal{S}} |\psi_x\rangle\langle\psi_x|$ and squared overlap $|\langle \psi_c | \psi_x \rangle|^2$) to **RAG candidate reranking** over BGE embeddings!

### 2.2 Mathematical Collapse & Dead-Code Proof in `chiral_walk.py`

Inspecting [chiral_walk.py](../src/qbridge/chiral_walk.py#L378-L446) reveals that `Q-BRIDGE`'s implementation is actually *worse* than QPDN (2019) and QMMR (2026):

1. **It NEVER Even Embeds the Query Facets!** Whenever neural embeddings exist (100% of Exp 3 and Exp 6!), lines [385–396](../src/qbridge/chiral_walk.py#L385-L396) construct `facet_mat` by splitting the query string on English conjunctions (`and|or|which|that|who|...`), counting bag-of-words token overlap against each passage, and taking a **positive weighted average of the candidate passage embeddings themselves** (`vec = w @ emb_mat`). $\rho_q$ is not a query density matrix — it is a blurred centroid of the candidate pool.
2. **Trivial Phase Collapse:** Because `polarity` $s \in \{-1, +1\}^d$ ([L424–L425](../src/qbridge/chiral_walk.py#L424-L425)) and `phases` $= \frac{\pi}{2}\nu_i s_k$ ([L429](../src/qbridge/chiral_walk.py#L429)), Euler's formula gives exact algebraic collapse:
   $$\langle \phi_i | \phi_j \rangle = \cos\!\left(\tfrac{\pi}{2}(\nu_j - \nu_i)\right) \langle v_i, v_j \rangle + i \sin\!\left(\tfrac{\pi}{2}(\nu_j - \nu_i)\right) \langle v_i, \operatorname{diag}(s) v_j \rangle.$$
   Across 384-d `bge-small` embeddings, $\langle v_i, \operatorname{diag}(s) v_j \rangle \approx 0$, so $R_{ij}$ is just heuristic novelty-damped squared cosine similarity $\cos^2(\frac{\pi}{2}(\nu_j-\nu_i))\cos_{\text{emb}}(i,j)^2$.
3. **100.0% Dead Constructive-Interference Code Across All Real Benchmarks:** In [build_mhmf_from_passages](../src/qbridge/chiral_walk.py#L803-L810), positive $I_{ij}$ is added to redundancy $R_{ij}$ and negative $I_{ij}$ (`neg_int`) is added to bridge synergy $B_{ij}$. Because `bge-small` passage embeddings and their passage-averaged `facet_mat` lie in a tight positive cone and `rho_gram * gram.conj()` cancels the dominant phase difference $e^{i(\theta_i-\theta_j)}e^{-i(\theta_i-\theta_j)} = 1$, **we measured the exact sign distribution of $I_{ij}$ across all three real datasets**:
   - **HotpotQA `M=12` (`n=180`, 11,880 pairs):** `frac(I > 0) = 1.000000`, **`frac(I < 0) = 0.000000`**.
   - **HotpotQA `M=20` (`n=180`, 34,200 pairs):** `frac(I > 0) = 1.000000`, **`frac(I < 0) = 0.000000`**.
   - **MuSiQue `M=20` (`n=150`, 28,500 pairs):** **`frac(I < 0) = 0.000000`**.
   - **BEIR TREC-COVID `M=20` (`n=40`, 7,600 pairs):** `frac(I > 0) = 1.000000`, **`frac(I < 0) = 0.000000`**.
   Out of **82,180 real passage pairs**, **ZERO pairs** exhibit constructive interference.
4. **Zero Empirical Contribution:** Running an exact ablation (`lambda_int = 0.20` vs `0.00`) on HotpotQA `heldout_180` (`k=2`):
   - `M=20`: `CP-SAT(lambda_int=0.20) = 0.4444` vs **`CP-SAT(lambda_int=0.00) = 0.4444`** (**0.0000 delta — literally 0 out of 180 questions changed!**).
   - `M=12`: `CP-SAT(lambda_int=0.20) = 0.4833` vs `CP-SAT(lambda_int=0.00) = 0.4778` (1 single question out of 180, noise).

---

## Prosecution 3: Stage 3 (CPU-Solved) — Non-Submodular Quadratic + 3-Hop Set Selection (`Swap-SA` / `CP-SAT`)

### 3.1 Direct Scoop by Singh & Vadlamani (July 2026, `arXiv:2607.12334`) and 15+ Years of Classical Combinatorial Selection

`Q-BRIDGE`'s CPU Stage-3 formulation maximizes ([hamiltonian.py](../src/qbridge/hamiltonian.py#L117-L145)):
$$F(x) = \sum_{i} r_i x_i + \lambda_{\text{syn}} \sum_{i<j} B_{ij} x_i x_j - \lambda_{\text{red}} \sum_{i<j} R_{ij} x_i x_j + \lambda_{\text{cov}} \sum_c w_c\!\left(1 - \prod_{i\in S_c}(1-x_i)\right) + \lambda_3 \sum_{(i,j,\ell)} T_{ij\ell} x_i x_j x_\ell \quad \text{s.t. } \sum_i x_i = k.$$

Compare this line-by-line against **Singh & Vadlamani (July 2026, `arXiv:2607.12334`)**, *"QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers"*:

| Design Dimension | **Singh & Vadlamani (`arXiv:2607.12334`, July 2026)** | **`Q-BRIDGE` CPU Pipeline (Dec 2026)** |
| :--- | :--- | :--- |
| **Decision Variables** | Binary $x_i \in \{0, 1\}$ per candidate passage | Binary $x_i \in \{0, 1\}$ per candidate passage (**identical**) |
| **Linear Utility** | Relevance + support strength | Relevance $r_i x_i$ (**subset**) |
| **Pairwise Negative Term** | Redundancy penalty ($Q_{ij} > 0$) | Redundancy $-\lambda_{\text{red}} R_{ij} x_i x_j$ (**identical**) |
| **Pairwise Positive Term** | Multi-hop complementarity ($Q_{ij} < 0$) | Bridge synergy $+\lambda_{\text{syn}} B_{ij} x_i x_j$ (**identical**) |
| **Multi-Facet / Requirement Coverage** | **Actually implemented** via decomposed query requirements $\mathcal{R} = \{r_1, \dots, r_M\}$ | **DEAD CODE:** `facet_sets=(), lambda_cov=0.0` hardcoded in [chiral_walk.py](../src/qbridge/chiral_walk.py#L789-L794) and unused in **all 6 experiments**! |
| **Higher-Order 3-Body Term** | None (pure 2-local QUBO) | $+\lambda_3 T_{ij\ell} x_i x_j x_\ell$ (**hurts MuSiQue 3-hop SF-EM by −5.33 pp!**) |
| **Budget / Compactness** | Compactness / target-$K$ QUBO penalty | Hard $\sum x_i = k$ in `Swap-SA` / `CP-SAT` |
| **CPU Solvers Used** | Simulated Annealing + unconventional Ising/quantum annealers | `Swap-SA` (textbook 1-swap Metropolis SA), `dwave` Tabu, OR-Tools `CP-SAT` |
| **Primary Benchmark & Baselines** | **HotpotQA Distractor** vs BM25, Relevance top-$k$, MMR, Hybrid, Greedy Coverage, **AND SetR LLM set selector** | **HotpotQA Distractor** (`M=12,20`) + MuSiQue Distractor (`M=20`) + TREC-COVID vs BM25, `bge-small`, `CosMMR`, Greedy (**NO LLM set selector, NO Cross-Encoder, NO Answer EM/F1!**) |

Beyond Singh & Vadlamani (2026), binary combinatorial subset selection on CPUs has a massive prior literature that `Q-BRIDGE` does not beat:
- **Gillick & Favre (NAACL 2009):** Exact ILP global concept-coverage + budget-constrained multi-document selection (the exact same CP-SAT/ILP paradigm, 17 years earlier).
- **Lin & Bilmes (NAACL 2010, ACL 2011):** Submodular coverage + diversity maximization for multi-document selection.
- **Cho, Lebanoff, Foroosh, & Liu (ACL 2019):** DPP + QUBO similarity-constrained extractive multi-document selection.
- **Ferrari Dacrema et al. (RecSys 2021, SIGIR 2022) & QuantumCLEF (2024–2026):** QUBO relevance-minus-redundancy selection benchmarked on CPU SA, Tabu, ILP, and D-Wave.
- **G-Retriever (He et al., NeurIPS 2024):** Prize-Collecting Steiner Tree (PCST) combinatorial subgraph selection on textual graphs for RAG.
- **SetR & Setwise Reranking (Zhuang et al., SIGIR 2024):** Direct set-level selection of complementary passages for multi-hop RAG.

### 3.2 Devastating Empirical Failure of CPU Global Optimization (`CP-SAT` / `Swap-SA`) on Real Data

Even setting aside prior art, **optimizing `Q-BRIDGE`'s MHMF objective globally on CPU actually makes real IR WORSE than simple greedy heuristics and 1998 Cosine-MMR**:

1. **On HotpotQA (`Exp 3A`, `heldout_180`), Higher MHMF Objective Score = LOWER Retrieval Accuracy!**
   Look at [exp3_real_ir.csv](../results/exp3_real_ir.csv) across ALL FOUR HotpotQA settings:

   | HotpotQA `heldout_180` Setting | `Hybrid Top-k` SF-EM | `Greedy-Marginal-MHMF` SF-EM (MHMF $\rho$) | **`Exact CP-SAT` (`=Swap-SA` opt)** SF-EM (MHMF $\rho = 1.0$) | Global Opt Penalty vs. Greedy | Global Opt vs. Plain `Hybrid Top-k` |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `M=12, k=2` | `0.4556` | **`0.5278`** (`0.9845`) | `0.4833` (`1.0000`) | **−4.44 pp** | `+2.78 pp` (tied with Dense `0.4833`) |
   | `M=12, k=3` | `0.6722` | **`0.7111`** (`0.9708`) | `0.6389` (`1.0000`) | **−7.22 pp** | **−3.33 pp (WORSE than Hybrid!)** |
   | `M=20, k=2` | `0.4667` | **`0.5000`** (`0.9805`) | `0.4444` (`1.0000`) | **−5.56 pp** | **−2.22 pp (WORSE than Hybrid & Dense!)** |
   | `M=20, k=3` | `0.6000` | **`0.6944`** (`0.9627`) | `0.5500` (`1.0000`) | **−14.44 pp** | **−5.00 pp (WORSE than Hybrid, Dense & CosMMR!)** |

   **Let that sink in.** The entire thesis of Stage 3 is that non-submodular global combinatorial optimization (`Swap-SA` / `CP-SAT` / `Q-BRIDGE`) beats greedy sequential selection. On **real HotpotQA**, the exact opposite happens in **4 out of 4 regimes**: moving from greedy (`ρ = 0.96–0.98`) to exact global optimality (`ρ = 1.00`) **destroys SF-EM by −4.4 to −14.4 percentage points** because the noisy regex+CTQW synergy matrix $B_{ij}$ creates false-positive high-synergy distractor pairs/triples that global optimization greedily jumps into, whereas greedy's step-1 anchor (`argmax r_i`) inadvertently shields it from distractor cliques!

2. **On MuSiQue (`Exp 3B`), the 3-Hop Cubic Term $T_{ij\ell}$ Actively Hurts Real Performance:**
   From [exp3_real_ir.json](../results/exp3_real_ir.json) and [exp3_real_ir.csv](../results/exp3_real_ir.csv):
   - **Triple Extraction Bottleneck:** On MuSiQue 3-hop (`n=75`), regex entity chaining finds an average of `7.19` triples per query, yet the true gold triple is present in only **`15 / 75` (`20.0%`)** of questions (~97% of extracted triples are distractor noise!).
   - **3-Hop (`n=75, M=20, k=3`):** Adding $T_{ij\ell}$ drops `Exact CP-SAT` SF-EM from **`0.2267` (2-body) → `0.1733` (full $T_{ij\ell}$)** (**−5.33 pp**), drops Gold Recall@3 (`0.5556 → 0.5467`), and drops `Q-BRIDGE best1024` SF-EM from **`0.2000 → 0.1600`** (**−4.00 pp**). Again, simple **`Greedy-Marginal-MHMF` (`0.2267` SF-EM, `0.6044` Gold Recall@3)** beats both `CP-SAT full T_ijl` (`0.1733` / `0.5467`) and `Q-BRIDGE full T_ijl` (`0.1600` / `0.5156`).
   - **2-Hop (`n=50, M=20, k=2`):** `CP-SAT` (`0.3800` SF-EM, `0.5900` R@2) is statistically indistinguishable from `Hybrid Top-2` (`0.3600` SF-EM, `0.6300` R@2, `p = 1.0`) and loses on Recall@2 by −4.0 pp.
   - **4-Hop (`n=25, M=20, k=4`):** **0.000 SF-EM** across every method; `CP-SAT full T_ijl` Gold Recall@4 (`0.420`) loses to plain `Hybrid Top-4` (`0.460`) and `Greedy-Marginal-MHMF` (`0.480`).

3. **On Real BEIR TREC-COVID (`Exp 6A & 6B`), CPU `Swap-SA`/`CP-SAT` Loses to 1998 Cosine-MMR and Plain Dense Top-k:**
   From [exp6_beir_treccovid.csv](../results/exp6_beir_treccovid.csv) (`held_out_40` for 6A, `held_out_10` for 6B):

   | TREC-COVID Regime | Method | `nDCG@k` | `Dedup-nDCG@k` | `nrRel@k` | `ILD` | `Concept Cov` |
   | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
   | **`M=16, k=4` (`n=40`)** | `Dense Top-4` | **`0.8163`** | `0.4466` | `0.375` | `0.1269` | `0.627` |
   | | **`CosMMR (α=0.40 cal)` (1998)** | `0.8002` | **`0.5032`** | **`0.4375`** | **`0.1490`** | **`0.693`** |
   | | `Swap-SA / Exact CP-SAT` (MHMF) | `0.7980` | `0.4851` | `0.4250` | `0.1431` | `0.616` |
   | **`M=20, k=5` (`n=40`)** | `Hybrid Top-5` | **`0.8064`** | `0.4060` | `0.325` | `0.1311` | `0.704` |
   | | **`CosMMR (α=0.40 cal)` (1998)** | `0.8045` | **`0.4668`** | **`0.410`** | **`0.1544`** | **`0.778`** |
   | | `Swap-SA / Exact CP-SAT` (MHMF) | `0.7925` | `0.4331` | `0.380` | `0.1478` | `0.696` |
   | **`M=20, k=10` (`n=40`)** | `Hybrid Top-10` | **`0.7664`** | `0.3179` | `0.250` | `0.1555` | `0.905` |
   | | **`CosMMR (α=0.40 cal)` (1998)** | `0.7420` | **`0.3427`** | **`0.2725`** | `0.1656` | **`0.951`** |
   | | `Swap-SA / Exact CP-SAT` (MHMF) | `0.7461` | `0.3286` | `0.2675` | `0.1691` | `0.908` |
   | **`M=60, k=8` (`n=10`)** | **`Dense Top-8`** | **`0.7406`** | **`0.4148`** | **`0.3875`** | `0.1684` | **`0.756`** |
   | | `CosMMR (0.70)` | `0.7218` | `0.4073` | `0.3625` | `0.1724` | `0.744` |
   | | `Swap-SA` (94 ms) | `0.6971` | `0.4004` | `0.3750` | `0.1952` | `0.684` |
   | **`M=100, k=10` (`n=10`)** | **`Dense Top-10`** | **`0.7290`** | `0.3609` | `0.310` | `0.1689` | `0.836` |
   | | **`CosMMR (0.70)`** | `0.7197` | **`0.3891`** | **`0.360`** | `0.1750` | **`0.916`** |
   | | `Swap-SA` (110 ms) | `0.6699` | `0.3564` | `0.340` | `0.2094` | `0.764` |

   The moment **1998 Carbonell & Goldstein Cosine-MMR** is tuned on the *exact same 10-query calibration split* (`α = 0.40`), it **strictly beats `Swap-SA` / `Exact CP-SAT` on 5 out of 5 IR metrics** at both `M=16, k=4` and `M=20, k=5` — in `< 0.5 ms` with zero bipartite graph, zero complex matrix exponentials, and zero NP-hard solvers! And at `M=60, 80, 100`, `Swap-SA` collapses by **−4.3 to −5.9 nDCG points** below plain `Dense Top-k` and loses even on `Dedup-nDCG` to uncalibrated `CosMMR(0.70)` (while `greedy_marginal_mhmf` at `M=100` matches `Swap-SA`'s MHMF ratio `1.0176 vs 1.0179` in `9.4 ms` vs `110 ms`!).

---

## Prosecution 4: Real Benchmark Reality Check vs. 2024–2026 Classical SOTA Multi-Hop IR & BEIR

The single most dangerous illusion in `Exp 3` and `Exp 6` is comparing `Q-BRIDGE` solely against **33M-parameter single-shot `bge-small-en-v1.5`, BM25, regex PPR, and uncalibrated `CosMMR(0.70)`** — and doing so on **pre-filtered Distractor pools (`M=12` or `M=20`)** where 100% of gold supporting paragraphs are guaranteed to be inside the pool ([prepare_datasets.py](../scripts/prepare_datasets.py#L44-L220)).

Here is the unfiltered comparison against real published classical SOTA on **HotpotQA**, **MuSiQue**, and **BEIR TREC-COVID**:

### 4.1 HotpotQA Multi-Hop Retrieval Reality Check

| System / Paper | Search Pool Size | Setting | Retrieval Metric | Published / Measured Score |
| :--- | :---: | :--- | :--- | :---: |
| **`Q-BRIDGE` CPU (`Chiral CTQW` Stage-2)** | **`M = 20`** (100% oracle gold in pool) | Distractor + 10 BM25 | SF-EM@2 / Gold R@2 / SF-EM@3 / Gold R@3 | `33.9%` / `63.6%` / `61.1%` / `79.4%` |
| **`Q-BRIDGE` CPU (`Exact CP-SAT` MHMF)** | **`M = 20`** (100% oracle gold in pool) | Distractor + 10 BM25 | SF-EM@2 / Gold R@2 / SF-EM@3 / Gold R@3 | `44.4%` / `66.4%` / `55.0%` / `75.6%` |
| **`Q-BRIDGE` CPU (`Greedy-MHMF`, best CPU)** | **`M = 20`** (100% oracle gold in pool) | Distractor + 10 BM25 | SF-EM@2 / Gold R@2 / SF-EM@3 / Gold R@3 | `50.0%` / `73.3%` / `69.4%` / `83.9%` |
| **ColBERTv2** (single-shot classical baseline in HippoRAG) | **9,221 passages** (461× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@2 / Recall@5 | **`65.6%`** / **`81.7%`** |
| **HippoRAG** (Jimenez Gutierrez et al., NeurIPS 2024) | **9,221 passages** (461× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@2 / Recall@5 | `60.4%` / **`77.3%`** |
| **IRCoT + ColBERTv2** (Trivedi et al., ACL 2023) | **9,221 passages** (461× harder!) | Iterative multi-hop | Passage Recall@2 / Recall@5 | **`67.9%`** / **`82.0%`** |
| **HippoRAG 2** (Jimenez Gutierrez et al., ICML/arXiv 2025) | **9,221 passages** (461× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@5 | **`96.3%`** |
| **BeamDR** (Zhao et al., NAACL 2021) / **MDR** (ICLR 2021) / **Baleen** (2021) | **5,233,329 articles** (261,666× harder!) | FullWiki open-domain | Support Recall / Top-2 Chain Recovery | **~`68.3%`–`81%+`** |
| **SAE / HGN (RoBERTa, 2020)** *(strict sentence-level)* | `M = 10` | HotpotQA Distractor | Sentence Sup EM / Sup F1 | **`63.3%` Sup EM / `87.4–87.9%` Sup F1** |
| **Singh & Vadlamani QUBO (`arXiv:2607.12334`, 2026)** | Distractor flattened | HotpotQA Distractor | Downstream LLM Answer EM / F1 | `65.0%` EM / `75.9%` F1 *(ties Rel Top-k `65.0%` / `77.2%`!)* |

**Brutal Takeaway:** On a pool **461× larger** than `Q-BRIDGE`'s `M=20`, **HippoRAG 2** hits **96.3% Recall@5** and single-shot **ColBERTv2** hits **65.6% Recall@2** — matching `Q-BRIDGE` CP-SAT's **66.4% Recall@2** out of just 20 passages! Even 2020 RoBERTa-based HotpotQA Distractor models hit **87–88% Supporting Fact F1** at the much stricter *sentence* level.

### 4.2 MuSiQue Multi-Hop Retrieval Reality Check

| System / Paper | Search Pool Size | Hop Split | Metric | Published / Measured Score |
| :--- | :---: | :--- | :--- | :---: |
| **`Q-BRIDGE` CPU (`CP-SAT full T_ijl`)** | **`M = 20`** (100% oracle gold in pool) | 2-hop / 3-hop / 4-hop | SF-EM | `38.0%` / **`17.3%`** / **`0.0%`** |
| **`Q-BRIDGE` CPU (`CP-SAT full T_ijl`)** | **`M = 20`** (100% oracle gold in pool) | 2-hop / 3-hop / 4-hop | Gold Recall@k (`k=hops`) | `59.0%` / `54.7%` / `42.0%` |
| **Trivedi et al. `EX(SA)` (TACL 2022, RoBERTa-large)** | **`M = 20`** *(exact same pool size!)* | All 2/3/4-hop MuSiQue-Ans | Supporting Paragraph F1 | **`~79.2%`** *(~+25 pts above Q-BRIDGE!)* |
| **NV-Embed-v2** (single-shot dense, 2024) | **11,656 passages** (583× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@5 | **`69.7%`** |
| **HippoRAG** (NeurIPS 2024) / **IRCoT + HippoRAG** | **11,656 passages** (583× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@5 | `51.9–53.2%` / **`56.6%`** |
| **HippoRAG 2** (ICML/arXiv 2025) | **11,656 passages** (583× harder!) | Corpus-wide (`1,000` Qs) | Passage Recall@5 | **`74.7%`** |
| **Query-Aware Spreading Activation** (`arXiv:2606.30133`, 2026) | Corpus KG (Neo4j) | MuSiQue | Gain over HippoRAG | **+5.3 EM / +3.4 F1 over HippoRAG** |

**Brutal Takeaway:** On the **exact same `M=20` MuSiQue Distractor setting**, a four-year-old 2022 RoBERTa-large `EX(SA)` selector achieves **~79.2% Supporting Paragraph F1** vs. `Q-BRIDGE`'s `42–59%` Gold Recall (`17.3%` 3-hop SF-EM, `0.0%` 4-hop SF-EM). And over a **583× larger** corpus of 11,656 passages, **HippoRAG 2** achieves **74.7% Recall@5** and even single-shot **NV-Embed-v2** achieves **69.7% Recall@5**.

### 4.3 BEIR TREC-COVID (`171,332` Docs, 50 Queries) Reality Check

| System / Model | Type / Compute | TREC-COVID `nDCG@10` (`all_50`) | Delta vs. `Q-BRIDGE` CPU (`0.7281`) |
| :--- | :--- | :---: | :---: |
| **`e5-mistral-7b-instruct`** | 7B Dense Bi-Encoder (single-shot) | **`~0.85 – 0.86`** | **+12.2 to +13.2 pts** |
| **`NV-Embed-v2`** | 7B Dense Bi-Encoder (single-shot) | **`~0.82 – 0.84`** | **+9.2 to +11.2 pts** |
| **`bge-reranker-v2-m3`** | 568M Cross-Encoder (BM25 top-100, CPU/GPU) | **`~0.818`** | **+9.0 pts** |
| **`monoT5-3B`** | 3B Pointwise Reranker (BM25 top-100, 2020) | **`0.807`** | **+7.9 pts** |
| **`RankZephyr-7B`** | 7B Listwise LLM Reranker | **`0.726 – 0.779`** | **−0.2 to +5.1 pts** |
| **`bge-small-en-v1.5` (Stage-1 top-200 rerank, in this repo!)** | 33M Bi-Encoder (`exp6_beir_treccovid.json`) | **`0.7655`** | **+3.7 pts** |
| **`bge-large-en-v1.5`** | 335M Bi-Encoder (single-shot) | **`~0.747`** | **+1.9 pts** |
| **`Hybrid Top-10` (`M=20`, in this repo!)** | BM25 + `bge-small` (`all_50`) | **`0.7438`** | **+1.6 pts** |
| **`CosMMR(0.70)` (`M=20`, in this repo!)** | 1998 Greedy MMR (`all_50`) | **`0.7406`** | **+1.3 pts** |
| **`Q-BRIDGE` CPU (`Swap-SA` / `CP-SAT`, `M=20, k=10`)** | Chiral CTQW + Interference + MHMF (`all_50`) | **`0.7281`** *(held-out 40: `0.7461`)* | *baseline* |
| **`Q-BRIDGE` Stage-2 (`Chiral CTQW`, `M=20, k=10`)** | Bipartite Chiral CTQW (`all_50`) | **`0.7222`** *(held-out 40: `0.7437`)* | **−0.6 pts** |
| **BM25 (top-200, in this repo)** | Lexical baseline (`all_50`) | `0.6024` | −12.6 pts |

**Brutal Takeaway:** On BEIR TREC-COVID, simply running a single-shot 33M-parameter `bge-small-en-v1.5` over BM25 top-200 (`0.7655`) already beats `Q-BRIDGE`'s full CPU pipeline (`0.7281`) by **+3.74 nDCG@10 points**. Upgrading to a standard off-the-shelf CPU/GPU cross-encoder (`bge-reranker-v2-m3`, `0.818`) or modern bi-encoder (`e5-mistral-7b`, `0.85+`) leaves `Q-BRIDGE` **+9 to +13 nDCG@10 points behind** — and even for diversity/deduplication (`Dedup-nDCG`), 1998 `CosMMR(0.40)` beats `Q-BRIDGE`'s CPU MHMF solver across `k=4, 5, 10` (`0.4790 vs 0.4612`, `0.4511 vs 0.4261`, `0.3398 vs 0.3234` on `all_50`).

---

## Final Reviewer #2 Conclusion: What Should You Actually Tell the User?

Do **NOT** sell the CPU-runnable IR side of `Q-BRIDGE` as a novel or SOTA retrieval algorithm. It is neither:
1. **No Novelty on CPU/IR:** Every functional building block is either **directly scooped** (`Singh & Vadlamani, arXiv:2607.12334` for HotpotQA QUBO+SA evidence selection; `HippoRAG / HippoRAG 2` for passage–entity multi-hop retrieval; `QPRP / QPDN / QMMR arXiv:2612.28510` for density-matrix interference/redundancy; `MagNet / SigMaNet / Frigerio & Paris / CTQW-GNN` for Peierls chiral walks) or **dead/degenerate code** (`lambda_cov = 0.0`, `I_ij < 0` at `0.000%`, pure-gauge 2-hop phases + `e_idx % 2` parity hack).
2. **Broken Exp 3A Hub-Injection Evidence:** The headline Stage-2 hub-injection win (`+10 pp`) is a **degree-rescaling / walk-time artifact**, reproducible without hubs by halving $t$ and reproducible under hub injection with zero chirality and zero hub penalty.
3. **No Empirical Win on Real Clean IR:** On clean real datasets, `Q-BRIDGE`'s CPU global optimizer loses to its own greedy heuristic on HotpotQA (by up to **−14.4 pp**), loses to 2-body when adding $T_{ij\ell}$ on MuSiQue 3-hop (**−5.3 pp**), loses on **every metric** to calibrated 1998 Cosine-MMR on TREC-COVID (`M=16, 20`) and to plain `bge-small` Dense at `M=60–100`, and sits **20–45 points behind** real 2024–2026 classical multi-hop RAG SOTA (`HippoRAG 2`, `IRCoT`, `PathRAG`, `bge-reranker-v2-m3`, `e5-mistral-7b`).
4. **Actionable Honesty:** If `Q-BRIDGE` has any legitimate research value at all, it **cannot** be defended as a classical/CPU IR retrieval breakthrough — any salvageable contribution would have to rest strictly on whether the **gate-model quantum circuit compilation/subspace-solver** side survives its own separate prosecution, and even then, the IR front-end (`chiral_walk.py`) would need to be replaced by a real SOTA graph/evidence scorer (e.g., HippoRAG 2 / cross-encoder / LLM-decomposed requirement graph) rather than regex + broken Peierls walks.
