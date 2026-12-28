# Quantum Information Retrieval, Quantum Search, and Hybrid Quantum-Classical Retrieval (2004–2026): Exhaustive Survey, Complexity Audit, and Unsolved Research Gaps

## 1. Executive Summary & Scope

Over more than two decades (2004–2026), research intersecting quantum mechanics, quantum computation, and Information Retrieval (IR) has evolved through three distinct eras:

1. **The Formalism & Quantum-Inspired Era (2004–2019):** Rooted in C. J. van Rijsbergen's *The Geometry of Information Retrieval* (2004), researchers borrowed the mathematical machinery of quantum theory—Hilbert spaces, density matrices, Gleason's theorem, projective measurements, and probability interference—to build purely classical retrieval and matching models (QPRP, QLM, NNQLM, QMWF, QPDN, CNM). These models run entirely on classical CPUs/GPUs and offer representational inductive bias rather than computational speedup.
2. **The Fault-Tolerant Query & Linear-Algebra Optimism Era — and Its Reckoning (1996–2025):** Algorithms leveraging Grover's search, Dürr–Høyer minimum/top-$k$ finding, SWAP-test vector similarity, Quantum Walks, and QRAM-backed singular value estimation promised quadratic ($O(\sqrt{N})$) to exponential ($O(\mathrm{polylog}\,N)$) speedups over classical retrieval and recommendation. Between 2015 and 2025, however, four landmark theoretical barriers dismantled naive claims of quantum advantage in Stage-1 search:
   - **The QRAM & Data-Loading Wall** (Aaronson, 2015; Jaques & Rattew, 2025),
   - **Classical Dequantization** of low-rank quantum linear algebra under $\ell_2$-sampling access (Tang, 2019, 2021; Chia et al., 2022),
   - **Fault-Tolerant Constant-Factor Overheads** invalidating purely quadratic Grover speedups at practical corpus sizes (Babbush, McClean et al., 2021), and
   - **The Trainability–Simulability Vice** in variational quantum circuits and quantum kernels (McClean et al., 2018; Cerezo et al., 2021; Thanasilp et al., 2024; Larocca, Cerezo et al., 2025; Cerezo, Larocca et al., 2025).
3. **The Post-QRAM Combinatorial & RAG Reranking Pivot (2021–2026):** Recognizing that classical inverted indices and proximity-graph Approximate Nearest Neighbor (ANN) indices already solve static Stage-1 retrieval in $O(\log N)$ wall time, the sharpest IR/RecSys research (Ferrari Dacrema et al., 2021–2022; Niroula et al., 2022; QuantumCLEF 2024–2026; Singh & Vadlamani, 2026; Sánchez-Bellido et al., 2026) has shifted toward **Stage-2/Stage-3 combinatorial optimization and set-level evidence selection** on small-to-medium candidate pools ($M \ll N$), where **zero QRAM is needed** and classical accuracy genuinely runs into NP-hard combinatorial scaling.

This survey provides:
- A complete, citation-verified taxonomy of **all seven major QIR and quantum search research lines** (Section 2),
- A rigorous **cross-family complexity, assumption, and NISQ-feasibility matrix** (Section 3),
- A diagnostic **Four Kill-Switches Audit** for evaluating any proposed QIR architecture (Section 4), and
- A critical synthesis pinpointing the **three sharpest unsolved research gaps in 2026** where genuine technical novelty and defensible quantum structure remain wide open (Section 5).

---

## 2. Taxonomy of Quantum Information Retrieval & Quantum Search Research Lines

### 2.1 Quantum-Inspired Information Retrieval (QIIR): Hilbert Spaces, Density Matrices & Interference

**Core Premise.** Classical IR historically separated its foundations into Boolean logic, algebraic vector spaces, and Kolmogorovian probability theory. Quantum-Inspired IR (QIIR) adopts the mathematical formalism of finite-dimensional Hilbert spaces $\mathcal{H}$ and quantum probability (von Neumann/Lüders projections and Born's rule) as a unified classical modeling framework—executed exclusively on classical hardware.

**Foundational Lineage (2004–2013):**
- **Geometric Unification:** C. J. van Rijsbergen (2004) laid the theoretical foundation in *The Geometry of Information Retrieval*, proposing that documents, queries, and information needs be modeled as state vectors $|\psi\rangle$ or subspaces (projectors $\Pi$) in a Hilbert space $\mathcal{H}$, with relevance probabilities governed by Gleason's theorem, $\Pr(\Pi \mid \rho) = \mathrm{Tr}(\rho \Pi)$.
- **Contextual Basis Changes:** Massimo Melucci (2008, *ACM TOIS*, *"A Basis for Information Retrieval in Context"*) formalized retrieval context as a choice of orthonormal basis in vector space, framing context shift and polysemy as basis transformations rather than static bag-of-words vectors.
- **Density-Matrix Document Subspaces:** Piwowarski, Frommholz, Lalmas, and van Rijsbergen (2010, *CIKM*, *"What Can Quantum Theory Bring to Information Retrieval"*) operationalized documents and multi-faceted user needs as density operators $\rho = \sum_i p_i |\phi_i\rangle\langle\phi_i|$ (positive semidefinite, unit-trace Hermitian matrices), allowing a single operator to encode both term distributions and inter-term subspaces.
- **Quantum Probability Ranking Principle (QPRP):** Classical ranking follows Robertson's Probability Ranking Principle (PRP), which assumes document relevance events are independent—a hypothesis that breaks down in search result diversification and novelty retrieval. Zuccon and Azzopardi (2010, *ECIR*, *"Using the Quantum Probability Ranking Principle to Rank Interdependent Documents"*) replaced classical probability addition with the quantum interference law:
  $$P(d_1 \cup d_2) = P(d_1) + P(d_2) + 2\sqrt{P(d_1)P(d_2)}\cos\theta_{12}$$
  where the interference term $I_{12} = 2\sqrt{P(d_1)P(d_2)}\cos\theta_{12}$ can be negative (destructive interference, penalizing redundant documents) or positive (constructive interference, rewarding complementary documents).
- **Quantum Language Models (QLM):** Sordoni, Nie, and Bengio (2013, *SIGIR*, *"Modeling Term Dependencies with Quantum Language Models for IR"*) broke the unigram bag-of-words barrier by representing single terms as basis projectors $|e_i\rangle\langle e_i|$ and compound phrases as superposition projectors $|\phi\rangle\langle\phi|$ inside a query/document density matrix $\rho$, estimated via maximum-likelihood $R\rho R$ fixed-point iteration and scored by von Neumann divergence $-\mathrm{Tr}(\rho_q \log \rho_d)$.

**Neural & Complex-Valued QIIR (2018–2020):**
- **NNQLM:** Zhang, Niu, Su, Wang, Ma, and Song (2018, *AAAI*, *"End-to-End Quantum-like Language Models with Application to Question Answering"*) lifted QLMs into deep learning by constructing sentence density matrices from dense word embeddings and feeding joint interaction matrices into 2D CNNs for QA matching (TREC-QA, WikiQA).
- **Quantum Many-Body Wave Functions (QMWF):** Zhang, Su, Zhang, Wang, and Song (2018, *CIKM*, *"A Quantum Many-body Wave Function Inspired Language Modeling Approach"*) modeled token sequences as tensor-product many-body wave functions to capture polysemous superposition across local windows, connecting the formalism theoretically to convolutional semantic composition.
- **Complex-Valued Hilbert Spaces (QPDN & CNM):** Moving from real to complex embeddings ($\mathbb{C}^d$), Wang, Li, Melucci, and Song (2019, *WWW*, *"Semantic Hilbert Space for Text Representation Learning"*) introduced the Quantum Probability Driven Network (QPDN: unit complex word embeddings $\to$ complex outer-product mixture layer $\to$ trainable semantic measurements). In parallel, Li, Wang, and Melucci (2019, *NAACL*, *"CNM: An Interpretable Complex-valued Network for Matching"*) factored each word state into an amplitude vector (lexical magnitude) and a complex phase vector (relative polarity/context interference), computing matching features via Gleason-inspired projective measurements.
- **Definitive Survey:** Uprety, Gkoumas, and Song (2020, *ACM Computing Surveys* 53(5), arXiv:2007.04357) synthesized both representation/ranking QIIR and cognitive/interactive QIIR (modeling user relevance order effects, contextuality, and incompatibility of query facets).

**Critical Assessment:** QIIR incurs **no quantum hardware overhead** because it runs classically, typically at $O(d^2)$ matrix cost per document density matrix (compared to $O(d)$ for dot-product bi-encoders). While complex phases and density matrices provide clean interpretability and a principled non-additive interference algebra, pure QIIR matchers were largely overtaken on raw semantic accuracy by large pretrained Transformers and late-interaction/cross-encoder models (e.g., BERT cross-encoders, ColBERT). Crucially, however, QIIR's **complex interference and density-matrix set representations** have resurfaced in 2026 for *multi-document set redundancy and pairwise aggregation* in RAG (Section 2.7), where single-vector bi-encoders lack native set-level interference semantics.

---

### 2.2 Grover's Algorithm, Amplitude Amplification, Dürr–Høyer, Quantum Top-$k$, and the QRAM Wall

**Exact Algorithmic Query Bounds (Black-Box Oracle Model):**
- **Unstructured Search:** Grover (1996, *STOC*) demonstrated that locating a marked record in an unsorted database of size $N$ requires $O(\sqrt{N})$ queries to a phase oracle $O_f|x\rangle = (-1)^{f(x)}|x\rangle$, versus $\Theta(N)$ classically.
- **Asymptotic Optimality & Unknown Solutions:** Bennett, Bernstein, Brassard, and Vazirani (1997, *SIAM J. Comput.*) proved the BBBV lower bound $\Omega(\sqrt{N})$, showing Grover's quadratic speedup cannot be asymptotically improved in the unstructured black-box model. Boyer, Brassard, Høyer, and Tapp (1998, *Fortschritte der Physik*) established tight bounds $O(\sqrt{N/M})$ when the number of marked items $M$ is unknown.
- **Quantum Amplitude Amplification & Estimation (QAA/QAE):** Brassard, Høyer, Mosca, and Tapp (2002, *Contemporary Mathematics*, arXiv:quant-ph/0005055) generalized Grover's reflection to boost any quantum subroutine succeeding with probability $p$ to $O(1)$ success in $O(1/\sqrt{p})$ calls (vs. $O(1/p)$ classically), and introduced QAE to estimate amplitudes to additive error $\epsilon$ in $O(1/\epsilon)$ calls (vs. $O(1/\epsilon^2)$ classical Monte Carlo).
- **Quantum Minimum/Maximum & Top-$k$ Retrieval:** Dürr and Høyer (1996, arXiv:quant-ph/9607014) used adaptive threshold Grover search to locate the global minimum (or maximum relevance score) among $N$ items in $O(\sqrt{N})$ expected oracle queries. Extending this directly to Top-$k$ retrieval, **Dürr, Heiligman, Høyer, and Mhalla (2006, *SIAM J. Comput.*)** proved that finding the $k$ smallest (or largest) values out of $N$ items has exact bounded-error quantum query complexity:
  $$\Theta(\sqrt{kN})$$
  compared to $\Theta(N)$ classical comparisons (assuming unstructured data without a pre-built index).

**Why Naive Grover / Top-$k$ Breaks Down in Practical IR — Three Fatal Walls:**
1. **The QRAM & Data-Loading Wall:** To evaluate an IR scoring oracle over $N$ stored documents in superposition, $\sum_{x=0}^{N-1} |x\rangle|0\rangle \mapsto \sum_{x=0}^{N-1} |x\rangle|d_x\rangle$, requires Quantum Random Access Memory (QRAM). Giovannetti, Lloyd, and Maccone (2008, *PRL* 100, 160501; *PRA* 78, 052310) proposed the binary-tree **bucket-brigade QRAM**, reducing the number of *active* routing switches per query from $O(N)$ to $O(\log N)$ while still requiring $\Theta(N)$ physical routing qubits/qutrits. Although Hann, Lee, Girvin, and Jiang (2021, *PRX Quantum* 2, 020311) proved that bucket-brigade QRAM exhibits remarkable intrinsic noise resilience (query infidelity scaling polylogarithmically as $O(\mathrm{polylog}\,N)$ rather than linearly with $N$), **Aaronson (2015, *Nature Physics* 11, 291–293, *"Read the Fine Print"*)** and **Jaques & Rattew (2023 preprint; *Quantum* 9, 1922, 2025, *"QRAM: A Survey and Critique"*)** exposed the decisive bottleneck:
   - Loading $N$ classical documents from scratch takes $\Omega(N)$ classical time, erasing $O(\sqrt{N})$ advantage for one-off queries.
   - Even amortized across many queries, **Jaques & Rattew's hardware opportunity-cost argument** shows that an *active* fault-tolerant QRAM requires $\Theta(N)$ physical control and error-correction resources per routing cycle; repurposing the exact same classical silicon footprint enables massively parallel classical search over all $N$ items in $O(\log N)$ wall-clock time, eliminating any practical speedup over Grover/Dürr–Høyer. Meanwhile, scalable *passive* (ballistic) QRAM faces severe unresolved physical barriers.
2. **Fault-Tolerant Constant-Factor Overhead:** Babbush, McClean et al. (2021, *PRX Quantum*, *"Focus Beyond Quadratic Speedups for Error-Corrected Quantum Advantage"*) demonstrated that surface-code quantum error correction introduces massive constant-factor clock slowdowns ($10^3\text{–}10^5\times$ per logical Toffoli gate relative to modern classical ALUs/GPUs). Consequently, purely quadratic ($O(\sqrt{N})$) speedups fail to break even in wall-clock runtime unless $N$ is astronomically large and sequential oracle depth is tiny.
3. **Static Classical Indexing Already Beats $\sqrt{N}$:** Grover's $\Theta(\sqrt{N})$ applies strictly to *unstructured* scans. On static text/vector corpora of size $N \in [10^6, 10^{10}]$, classical inverted indices (BM25 with WAND/Block-Max WAND) and proximity graphs (HNSW, DiskANN) already achieve sub-millisecond $O(\log N)$ empirical query latency. Thus, Grover/Dürr–Høyer over a static corpus is strictly dominated by classical indexing—**unless** the search space is *unindexed, dynamically composed, or procedurally generated in-circuit* (Gap 3, Section 5).

---

### 2.3 Quantum Nearest Neighbor, Vector Search, Inner Products, Quantum LSH, and Tang Dequantization

**Early Quantum Distance & Vector-Search Subroutines:**
- **SWAP-Test Inner Products & Clustering:** Lloyd, Mohseni, and Rebentrost (2013) introduced quantum subroutines computing Euclidean distances and squared inner products $|\langle u | v \rangle|^2$ between $d$-dimensional amplitude-encoded vectors in $O(\log d / \epsilon^2)$ time per evaluation via the SWAP/Hadamard test (or $O(\log d / \epsilon)$ via amplitude estimation), assuming QRAM-backed amplitude state preparation.
- **Quantum Nearest-Neighbor Search:** Wiebe, Kapoor, and Svore (2015, *Quantum Information & Computation*, *"Quantum Algorithms for Nearest-Neighbor Methods for Supervised and Unsupervised Learning"*) combined quantum amplitude estimation for inner products/Euclidean distances with Dürr–Høyer minimum finding over $N$ stored vectors, achieving $\tilde{O}(\sqrt{N})$ query complexity in dataset size $N$ (with polynomial dependence on precision $1/\epsilon$ and sparsity $s$), again contingent on coherent oracle/QRAM access.
- **Quantum Recommendation Systems (KP-Trees):** Kerenidis and Prakash (2017, *ITCS*; preprint 2016) stored an $m \times n$ user-item preference matrix $A$ in a QRAM binary norm-tree (KP-tree) to perform Quantum Singular Value Estimation (QSVE) and sample high-value item recommendations in $O(\mathrm{poly}(k)\,\mathrm{polylog}(mn))$ time (for effective rank $k$), widely hailed at the time as an exponential quantum speedup for collaborative retrieval.

**The Dequantization Wall (2018–2022):**
- **Recommendation Systems Dequantized:** Ewin Tang (2019, *STOC*, *"A Quantum-Inspired Classical Algorithm for Recommendation Systems"*) proved that replacing QRAM KP-trees with their exact classical twin—a classical binary tree supporting **sample-and-query ($\ell_2$-norm sampling) access**—allows a classical randomized algorithm (via FKV Monte Carlo SVD) to sample from the low-rank approximation in $O(\mathrm{poly}(k)\,\mathrm{polylog}(mn))$ time. The purported exponential speedup collapsed to at most a polynomial separation.
- **qPCA & Unified QSVT Dequantization:** Tang (2021, *PRL*, *"Quantum Principal Component Analysis Only Achieves an Exponential Speedup Because of Its State Preparation Assumptions"*) extended dequantization to qPCA. Subsequently, Chia, Gilyén, Li, Lin, Tang, and Wang (2020, *STOC*; 2022, *JACM*, *"Sampling-Based Sublinear Low-Rank Matrix Arithmetic Framework for Dequantizing Quantum Machine Learning"*) unified dequantization across virtually all low-rank quantum linear-algebra / QSVT retrieval primitives whenever input matrices have $\ell_2$ sample-and-query access and bounded Frobenius-to-spectral-norm ratio $\|A\|_F / \sigma_{\min}$ (low effective rank).

**Modern Quantum $k$-NN, Quantum LSH, and Space Lower Bounds (2020–2026):**
- **Fidelity-Based QkNN:** Basheer et al. (2020, arXiv:2003.09187, *"Quantum $k$-Nearest Neighbors Algorithm"*) mapped quantum state fidelity into amplitudes and reduced $k$-NN to quantum $k$-maxima finding in $O(\sqrt{kT})$ queries for $T$ training states. Its primary genuine advantage arises when inputs are *natively quantum states* (avoiding state tomography), not classical dense embeddings.
- **NISQ-Friendly Euclidean QkNN:** Zardini et al. (2022, arXiv:2205.05333; 2024, *Quantum Machine Intelligence*, arXiv:2305.04287, *"A Quantum $k$-Nearest Neighbors Algorithm Based on the Euclidean Distance Estimation"*) eliminated complex QRAM oracles using low-qubit circuits for Euclidean distance estimation, trading asymptotic dataset speedup for small-scale NISQ executability (loading classical items sequentially still incurs $\Omega(N)$ data-preparation cost).
- **Information-Theoretic Limits of Quantum Vector Compression & Quantum LSH:** Hashemian (2026, arXiv:2602.19259, *"Quantum Sketches, Hashing, and Approximate Nearest Neighbors"*) rigorously tested whether an $n$-point ANN database can be compressed into $O(\log n)$ qubits via quantum sketches and amplitude encoding. Using Quantum Random Access Code (QRAC) arguments, the paper proves **$\Omega(n)$ qubit space lower bounds** for static ANN instances—killing hopes of exponential quantum vector-index compression—while showing that in Locality-Sensitive Hashing (LSH) candidate-bucket scanning (QLSH), amplitude amplification still delivers the BBBV-optimal quadratic query-time speedup over bucket verification (subject to coherent bucket access).

**Verdict on Quantum Vector Search:** Static dense vector retrieval (e.g., inner-product search over 768–3072d embeddings) is simultaneously boxed in by classical HNSW/IVF-PQ ($O(\log N)$ wall time), QRAC $\Omega(n)$ memory bounds, QRAM opportunity costs, and Tang dequantization on low-rank structure.

---

### 2.4 Quantum Walks and Graph-Based Information Retrieval

Quantum walks replace dissipative classical Markov diffusion ($p^{(t+1)} = P p^{(t)}$, where $P_{uv} \ge 0$) with unitary amplitude evolution ($|\psi(t)\rangle = U^t|\psi(0)\rangle$ in discrete time or $|\psi(t)\rangle = e^{-iHt}|\psi(0)\rangle$ in continuous time), introducing **coherent phase interference** and ballistic spreading ($\sigma(t) \propto t$ vs. diffusive $\sqrt{t}$).

**Algorithmic Foundations:**
- **Szegedy Quantization of Markov Chains:** Szegedy (2004, *FOCS*) gave a universal construction lifting any ergodic classical transition matrix $P$ into a bipartite discrete-time unitary walk operator $W(P)$ whose eigenphase gap scales as $\sqrt{\delta}$ versus classical spectral gap $\delta$, establishing quadratic hitting-time speedups ($\sqrt{\delta\epsilon}$ rule).
- **Continuous-Time Quantum Walk (CTQW) Spatial Search:** Childs and Goldstone (2004, *PRA* 70, 022314, *"Spatial Search by Quantum Walk"*) formulated continuous-time spatial search via the Hamiltonian $H = -\gamma L - |w\rangle\langle w|$ (graph Laplacian $L$, marked vertex $|w\rangle$), achieving optimal $O(\sqrt{N})$ search on complete graphs, hypercubes, and lattices of dimension $d > 4$.
- **Arbitrary & Random Graphs:** Chakraborty, Novo, Ambainis, and Omar (2016, *PRL* 116, 100501, *"Spatial Search by Quantum Walk is Optimal for Almost All Graphs"*) proved that high symmetry is unnecessary—CTQW spatial search is asymptotically optimal on almost all Erdős–Rényi random graphs. Resolving a nearly 20-year open problem, **Apers, Chakraborty, Novo, and Roland (2022, *PRL* 129, 160502, arXiv:2112.12746, *"Quadratic Speedup for Spatial Search by Continuous-Time Quantum Walk"*)** proved that CTQW achieves a quadratic speedup over classical random walks on *any* graph with *any* number of marked vertices by analog fast-forwarding of $e^{-tH^2}$.

**Quantum PageRank & Link-Analysis IR:**
- **Szegedy Quantum PageRank:** Paparo and Martin-Delgado (2012, *Scientific Reports*, *"Google in a Quantum Network"*) quantized Google's teleportation-damped web Markov chain via Szegedy walks. In their follow-up study on real complex/web networks, **Paparo, Müller, Comellas, and Martin-Delgado (2013, *Scientific Reports*, arXiv:1303.3891, *"Quantum Google in a Complex Network"*)** showed that time-averaged Quantum PageRank:
  1. Breaks classical ranking degeneracy among lower-ranked residual nodes,
  2. Highlights hidden "secondary hubs" and topological motifs suppressed by classical damping, and
  3. Exhibits sharper sensitivity to scale-free degree hierarchy and improved stability against damping-factor perturbations.
- **Adiabatic Search Engine Ranking:** Garnerone, Zanardi, and Lidar (2012, *PRL*, arXiv:1109.6546, *"Adiabatic Quantum Algorithm for Search Engine Ranking"*) proposed preparing the classical PageRank eigenvector as the ground state of an adiabatic Hamiltonian, suggesting polylogarithmic scaling on certain scale-free out-degree topologies. *Crucial caveat:* Subsequent critiques noted spectral-gap fragility on general graphs, and extracting a full classical ranking list of $N$ nodes from the quantum state $|\pi\rangle$ still requires $\Omega(N)$ readout measurements (though sampling top-ranked nodes takes $O(1/\pi_i)$ shots).

**Quantum Walk Propagation, GNNs, and Spreading Activation (2019–2026):**
- **Quantum Walk Neural Networks (QWNN):** Dernbach, Mohseni-Kabir, Pal, Gepner, and Towsley (2019, *Applied Network Science* 4, 76, arXiv:1801.05417) replaced classical random-walk diffusion in GNNs with learnable feature-dependent discrete-time quantum walk coins.
- **CTQW-GNNs & Spreading Activation in 2026:** Zhan, Gao, Li, Liu, and Sun (2026, *ACM CIKM 2026*, `arXiv:2608.20738`, *"Continuous-Time Quantum Walks based Graph Neural Network"*) demonstrated that unitary CTQW propagators mitigate classical GNN over-smoothing and improve performance on heterophilic graphs. Simultaneously, classical GraphRAG has revived associative **spreading activation** for multi-hop knowledge-graph retrieval (e.g., Makarov & Glybovets, 2026, `arXiv:2606.30133`, *"Query-Aware Spreading Activation for Multi-Hop Retrieval over Knowledge Graphs"*).

**Critical Assessment:** Quantum PageRank remains largely *query-independent* global authority analysis, and single-walker quantum walks on small local candidate subgraphs ($V \le 256$) are trivially simulable classically in $O(V^2)$ time (useful as a quantum-inspired inductive bias, not a computational speedup). Genuine quantum computational intractability in walk-based retrieval arises only at **large scale** (requiring coherent sparse graph-oracle circuits) or in **interacting multi-particle ($k$-walker) quantum walks** operating in the $\binom{V}{k}$-dimensional subspace (Gap 2, Section 5).

---

### 2.5 Quantum Combinatorial Optimization in IR & RecSys: QUBO, Quantum Annealing, Constrained QAOA, and Quantum DPP

Unlike Stage-1 vector lookup, **Stage-2/3 IR and RecSys tasks**—feature selection, search result diversification, slate/carousel selection, extractive summarization, clustering, and multi-hop RAG evidence selection—are **NP-hard discrete combinatorial optimization problems** over small-to-medium candidate sets $M$ ($M \in [12, 200]$), requiring **zero QRAM**.

#### A. QUBO & Quantum Annealing (D-Wave) in IR and RecSys (2021–2026)
Pioneered by the Politecnico di Milano and University of Padua groups (Maurizio Ferrari Dacrema, Paolo Cremonesi, Riccardo Nembrini, Nicola Ferro, Andrea Pasin, and collaborators):
- **Feature Selection for RecSys & Learning-to-Rank:** Nembrini, Ferrari Dacrema, and Cremonesi (2021, *Entropy*) and **Ferrari Dacrema, Moroni, Nembrini, Ferro, Faggioli, and Cremonesi (2022, *SIGIR '22*, *"Towards Feature Selection for Ranking and Classification Exploiting Quantum Annealers"*)** cast feature selection (maximizing feature-target importance minus pairwise feature redundancy) as a QUBO:
  $$\min_{x \in \{0,1\}^M} x^\top Q x + \Lambda\left(\sum_{i=1}^M x_i - k\right)^2$$
  evaluated on LETOR MQ2007 and ISTELLA with LambdaMART (nDCG@10) using D-Wave quantum annealers and hybrid solvers.
- **Diversified Multi-List / Carousel Selection:** **Ferrari Dacrema, Felicioni, and Cremonesi (2021, *RecSys '21*, *"Optimizing the Selection of Recommendation Carousels with Quantum Computing"*)** modeled streaming-platform carousel selection—balancing individual list quality against cross-carousel item overlap/diversification—as an NP-hard QUBO solved on D-Wave hardware.
- **Community Detection / Clustering:** Nembrini, Carugno, Ferrari Dacrema, and Cremonesi (2022, *RecSys '22*, *"Towards Recommender Systems with Community Detection and Quantum Computing"*) extended QUBO quantum annealing to modularity-based user/item clustering.
- **The QuantumCLEF Evaluation Lab (2024–2026):** Pasin, Ferrari Dacrema, Cremonesi, Cunha, Gonçalves, and Ferro launched and scaled **QuantumCLEF** across ECIR/SIGIR/CLEF 2024, 2025, and 2026 (including the SIGIR 2024 tutorial and the **KIMERA** cloud evaluation harness presented by Pasin & Ferro at **SIGIR 2025**). Across three editions, QuantumCLEF standardized live D-Wave QPU vs. classical Simulated Annealing benchmarks across:
  1. *Feature Selection* (IR LambdaMART nDCG@10; RecSys ItemKNN),
  2. *Instance Selection* (selecting compact training subsets for text classification/Transformer fine-tuning, added 2025–2026), and
  3. *Clustering* (QUBO $k$-medoids / document clustering).
- **Empirical Lessons from QuantumCLEF & D-Wave IR Studies:** Raw QPU annealing time ($\sim 20\,\mu\text{s}$ per read) is orders of magnitude faster than CPU Simulated Annealing, *but* solution quality frequently fails to surpass well-tuned classical Simulated Annealing / Tabu / ILP due to:
  1. **Minor-embedding overhead** onto sparse hardware topologies (Pegasus/Zephyr), causing long physical qubit chains and chain breaks on dense IR similarity matrices;
  2. **Soft quadratic penalty distortion:** enforcing $\sum_i x_i = k$ via $\Lambda(\sum x_i - k)^2$ creates an all-to-all clique of weight $\Lambda$ that compresses the effective bit precision (analog control dynamic range) of the true IR relevance/diversity couplings $Q_{ij}$;
  3. **Lack of coherent gate-level programmability** (limited to transverse-field 2-local Ising schedules; higher-order $r \ge 3$-body interactions require quadratization ancillas).

#### B. Gate-Model Constrained QAOA & Modern NISQ Optimizers (2014–2024)
- **QAOA & Constraint-Preserving Subspace Mixers:** Farhi, Goldstone, and Gutmann (2014, arXiv:1411.4028) introduced unconstrained QAOA alternating cost unitaries $e^{-i\gamma H_C}$ with transverse-field $X$-mixers. **Hadfield, Wang, O'Gorman, Rieffel, Venturelli, and Biswas (2019, *Algorithms* 12(2), 34)** generalized this to the **Quantum Alternating Operator Ansatz**, replacing soft penalty terms with **hard constraint-preserving mixers**—notably the Hamming-weight-preserving $XY$ mixer ($H_M = \sum_{(i,j)} (X_i X_j + Y_i Y_j)$) that confines evolution strictly to the $\binom{M}{k}$ feasible subspace.
- **Deterministic Dicke State Preparation & Grover Mixers:** **Bärtschi and Eidenbenz (2019, *FCT*)** constructed deterministic, ancilla-free, LNN-compatible circuits preparing the exact uniform superposition over all $\binom{M}{k}$ cardinality-$k$ subsets (Dicke state $|D^M_k\rangle$) in $O(kM)$ gates and $O(M)$ depth. **Bärtschi and Eidenbenz (2020, *IEEE QCE*)** further introduced **Grover Mixers for QAOA (GM-QAOA)**, using Dicke state preparation unitaries to perform exact, Trotter-error-free amplitude mixing over the feasible subspace.
- **Breaking QAOA Shallow-Depth & Classical-Loop Bottlenecks:**
  - *Warm-Starting QAOA* (Egger, Mareček, & Woerner, 2021, *Quantum* 5, 479) seeds circuits from classical SDP/QP relaxations to inherit classical approximation guarantees at low depth $p$;
  - *Digitized-Counterdiabatic QAOA (DC-QAOA)* (Chandarana et al., 2022, *PRR* 4, 013141) adds counterdiabatic shortcut terms to boost shallow-circuit approximation ratios;
  - *FALQON* (Magann, Rudinger, Grace, & Sarovar, 2022, *PRL* 129, 250502) eliminates the outer classical optimizer entirely using measurement-driven Lyapunov feedback.
- **Landmark Hardware Execution for Text Selection:** **Niroula, Shaydulin, Yalovetzky, Minssen, Herman, Hu, and Pistoia (2022, *Scientific Reports* 12, 17171, arXiv:2206.06290, *"Constrained Quantum Optimization for Extractive Summarization on a Trapped-Ion Quantum Computer"*)** mapped sentence-level extractive summarization (maximizing centrality/relevance minus pairwise similarity under strict sentence-count budget $k$) to Dicke-initialized **XY-QAOA**, executing it on Quantinuum trapped-ion hardware and demonstrating substantial advantage over penalty-encoded QAOA in feasibility preservation.
- **Evidence of Beyond-Quadratic QAOA Scaling on Higher-Order Frustrated Hamiltonians:** **Shaydulin et al. (2024, *Science Advances*, *"Evidence of Scaling Advantage for the Quantum Approximate Optimization Algorithm on a Classically Intractable Problem"*)** demonstrated (up to 40-qubit simulations + trapped-ion runs on the 4-body Low Autocorrelation Binary Sequences [LABS] problem) that fixed-angle QAOA combined with quantum minimum finding achieves **better empirical exponential scaling** than state-of-the-art classical branch-and-bound solvers. For QIR, this result is pivotal: **frustrated, higher-order ($r \ge 3$-local) combinatorial Hamiltonians** are dramatically harder for classical solvers—and far more favorable for gate-model QAOA—than sparse 2-local QUBOs.

#### C. Quantum Determinantal Point Processes (Q-DPP) for Diversification
- **Exact Subspace-State Sampling Without QRAM:** Classical Determinantal Point Processes (DPPs) model repulsive diversity via $\Pr[S] \propto \det(X_S X_S^\top)$, costing $O(Md^2 + d^3)$ classically for $M$ candidates in dimension $d$. **Kerenidis and Prakash (2022, arXiv:2202.00054, *"Quantum Machine Learning with Subspace States"*)** introduced quantum subspace states $|\mathrm{Col}(X)\rangle = \sum_{|S|=d} \det(X_S)|S\rangle$ prepared via Givens rotations and $O(\log M)$-depth **Clifford loaders**, enabling exact cardinality-$d$ DPP sampling in $O(Md)$ gates and $O(d\log M)$ depth with **no QRAM**.
- **Fundamental IR Limitation of Q-DPP:** Because DPP kernels must be positive semidefinite (strictly repulsive/log-submodular), Q-DPP can model diversity/redundancy suppression but **mathematically cannot encode positive multi-hop bridge synergy** (where two documents attract each other to unlock an answer!).

---

### 2.6 Quantum Kernels, QNLP (DisCoCat / `lambeq`), Quantum Metric Learning, and the Trainability–Simulability Vice

**Quantum Feature Maps, Kernels & Metric Learning:**
- **Feature-Space Kernels:** Schuld and Killoran (2019, *PRL* 122, 040504, arXiv:1803.07128) and Havlíček et al. (2019, *Nature* 567, 209–212) formalized quantum feature maps $x \mapsto |\phi(x)\rangle = U(x)|0\rangle^{\otimes n}$ inducing Hilbert-space kernels $K(x, x') = |\langle\phi(x)|\phi(x')\rangle|^2$.
- **Quantum Metric Learning:** Lloyd et al. (2020, arXiv:2001.03622, *"Quantum Embeddings for Machine Learning"*) proposed training the parameterized embedding circuit $U_\theta(x)$ itself to maximize class separation (e.g., Hilbert–Schmidt distance) in quantum feature space.
- **Rigorous Kernel Speedup — And Its Narrow Scope:** Liu, Arunachalam, and Temme (2021, *Nature Physics* 17, 1013–1017) proved a rigorous, noise-robust exponential separation for a quantum kernel classifier—*but* only on a cryptographically constructed discrete-logarithm concept class, leaving open whether natural language or IR distributions exhibit any analogous algebraic structure.

**Compositional QNLP (DisCoCat & `lambeq`):**
- **DisCoCat:** Coecke, Sadrzadeh, and Clark (2010, *"Mathematical Foundations for a Compositional Distributional Model of Meaning"*) unified pregroup grammar (categorical syntax) with distributional vector semantics via compact closed categories, mapping grammatical reductions directly onto quantum tensor networks and Bell-state post-selections/entanglement.
- **`lambeq` & Hardware QNLP:** Kartsaklis et al. (2021, arXiv:2110.04236) released `lambeq`, compiling raw English sentences into DisCoCat string diagrams and executable parameterized quantum circuits. **Lorenz et al. (2023, *JAIR* 76, 1305–1342, *"QNLP in Practice: Running Compositional Models of Meaning on a Quantum Computer"*)** ran the first real NISQ-hardware QNLP classification experiments on 100+ sentences on IBM processors.
- **IR Scaling Barrier for DisCoCat/QNLP:** Requiring syntactic parsing and dedicated parameterized ansatz gates per word restricts hardware QNLP to toy vocabularies (tens to hundreds of words) and short sentences, orders of magnitude below modern multi-paragraph retrieval corpora, while incurring variational training bottlenecks.

**The Trainability–Simulability Vice (2018–2025):**
Any attempt to use parameterized quantum circuits (VQCs) or quantum kernels as end-to-end document encoders/rerankers faces a pincer of rigorous no-go theorems:
1. **Barren Plateaus:** McClean, Boixo, Smelyanskiy, Babbush, and Neven (2018, *Nature Communications* 9, 4812, arXiv:1803.11173) proved that gradients of deep random PQCs vanish exponentially, $\mathrm{Var}[\partial_\theta C] \in O(2^{-n})$. Cerezo, Sone, Volkoff, Cincio, and Coles (2021, *Nature Communications* 12, 1791, arXiv:2001.00550) showed that **global cost functions** (measuring all $n$ qubits—such as fidelity $|\langle\phi(q)|\phi(d)\rangle|^2$ over full document encodings!) trigger barren plateaus even at $O(1)$ circuit depth; only local observables at $O(\log n)$ depth remain trainable. See **Larocca, Cerezo et al. (2025, *Nature Reviews Physics* 7, 174–189)** for the unified theory.
2. **Exponential Concentration in Quantum Kernels:** **Thanasilp, Wang, Cerezo, and Holmes (2024, *Nature Communications* 15, 5200, arXiv:2208.11060)** proved that quantum kernel matrix entries $K(x, x')$ concentrate exponentially fast toward a data-independent constant due to four distinct mechanisms: (i) high embedding expressivity, (ii) global measurements, (iii) high entanglement, and (iv) hardware noise. Distinguishing relevant from irrelevant documents then requires exponentially many measurement shots!
3. **Absence of Barren Plateaus Implies Classical Simulability:** **Cerezo, Larocca et al. (2025, *Nature Communications* 16, 7907, *"Does Provable Absence of Barren Plateaus Imply Classical Simulability?"*)** closed the escape hatch: standard architectural restrictions that provably eliminate barren plateaus (small dynamical Lie algebra, polynomial invariant subspaces, shallow local circuits) confine quantum evolution to polynomially sized subspaces simulable classically (via $\text{QESIM}$ after a polynomial data-acquisition step).

**Implication for QIR:** Using generic VQCs or global quantum kernels to replace neural Transformer text encoders is a theoretical dead end in 2026. Quantum circuits in IR should **not** encode raw text semantics from scratch; classical neural encoders excel at semantic representation, whereas quantum circuits should target **structured combinatorial optimization, phase interference over candidate/graph interactions, or non-variational / warm-started Hamiltonian evolution**.

---

### 2.7 The 2023–2026 Frontier: Quantum RAG, Quantum Reranking, QuantumCLEF, and Real Hardware Experiments

The rise of Retrieval-Augmented Generation (RAG) and multi-hop agentic search has catalyzed a sharp surge of 2024–2026 research—making it critical to separate **QC-for-IR/RAG** (using quantum/quantum-inspired methods to improve retrieval) from **IR-for-QC** (using RAG/ranking to optimize quantum circuits).

**1. QC-for-RAG & Quantum Reranking (2025–2026):**
- **QUBO-Optimized Multi-Hop RAG Evidence Selection:** **Singh and Vadlamani (2026, arXiv:2607.12334, *"QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers"*)** formulated multi-hop RAG evidence selection (evaluated on HotpotQA) as an unconstrained QUBO assigning one binary variable per candidate passage and combining six terms: passage relevance, information-requirement coverage, support strength, redundancy reduction, complementarity, and budget compactness. Their QUBO selector substantially outperformed BM25 and classical MMR and matched costly LLM-based set selectors (SetR-style), demonstrating that decoupling combinatorial context selection from LLM generation is practically viable. *Limitation:* Relies on soft-penalty unconstrained 2-local QUBO and classical/Ising annealing backends rather than constraint-preserving gate-model quantum circuits or higher-order ($r \ge 3$) multi-hop chain Hamiltonians.
- **Quantum-Inspired Redundancy Control for RAG (QMMR):** **Sánchez-Bellido, Consuegra-Ayala, Muñoz, and Lloret (2026, arXiv:2612.28510, *"QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation"*)** introduced two quantum-flavored alternatives to classical MMR across biomedical, news, scientific, and opinion datasets: `QMMR-pure` (using a $(2m+1)$-qubit SWAP test over amplitude-encoded embeddings with $m = \lceil \log_2 d \rceil$—e.g., 21 qubits for 1024-dimensional BGE embeddings—to estimate cosine-squared passage overlaps) and `QMMR-inspired` (representing the selected passage set collectively as a density matrix in Hilbert space). Both cut semantic redundancy by up to 35.9% (extractive) and 46.5% (abstractive) relative to relevance-only BGE baselines. *Limitation:* Selection remains **greedy sequential** (inheriting greedy MMR's vulnerability to multi-hop bridge traps) and relies on small-scale simulation.
- **Quantum-Inspired Pairwise Ranking Aggregation:** **Mai, Gauch, and Nkhata (2026, arXiv:2610.38683, *"Quantum-Inspired Pairwise Ranking Aggregation via Active LLM Feedback"*)** introduced LLM-IRA, fusing multiple retrievers via quantum-inspired pairwise ranking aggregation coupled with active LLM pairwise judgments.
- **Quantum-Enhanced Long-Context & Multimodal RAG (2025–2026):** Emerging preprints split between classically simulated variational quantum adapters—such as `QuPID` (Ahn, Roh, Park, Saad, Lee, & Kim, 2026, `arXiv:2609.33351`), which uses data-reuploading parameterized quantum circuits with local Pauli expectation readouts for parameter-efficient medical RAG retrieval adaptation—and classical quantum-inspired neural/spectral architectures such as `QLAM` (Nguyen, Pandey, & Luu, 2026, `arXiv:2605.13833`, quantum-inspired long-attention memory) and `Q-FSRU` (Thakur, Tariq et al., 2025, `arXiv:2509.23899`, frequency-spectral fusion with quantum-inspired RAG for medical VQA).
- **Lack of Genuine Quantum Late Interaction:** While classical late-interaction retrieval (ColBERT MaxSim and the ECIR Late Interaction Workshop lineage) has become standard for fine-grained token matching, **no verified 2023–2026 gate-model quantum algorithm achieves a non-dequantizable, QRAM-free advantage for raw token-to-token late interaction**—because loading $|Q| \times |D|$ token matrices per candidate triggers the data-loading bottleneck unless compressed into a small query-candidate interaction graph or subset Hamiltonian.

**2. Clarifying the Boundary: IR-for-QC (Not QC-for-IR):**
Several prominent 2024–2026 papers use IR/RAG to help *quantum computing* rather than the reverse, and should not be conflated with QIR algorithms:
- **Hartnett et al. (2024, *Quantum* 8, 1542, arXiv:2404.06535):** *"Learning to Rank Quantum Circuits for Hardware-Optimized Performance Enhancement"* (applying classical LTR to select optimal transpiled circuits).
- **Stapleton, Afrose, Seefried, Leyton Ortega, Humble, and Ghosal (2026, *IEEE DCAS*):** *"Quantum-RAG: Retrieval-Augmented Generation Framework for Quantum Circuit Code Generation"* (classical RAG generating Qiskit code).

**3. Real Quantum Hardware Experiments in IR / RecSys / Text Optimization (2021–2026):**
- **D-Wave Superconducting Annealers:** Most real-hardware IR/RecSys experiments run on D-Wave Advantage/Pegasus/Zephyr systems—Ferrari Dacrema et al. (RecSys 2021, SIGIR 2022), Nembrini et al. (RecSys 2022), and the multi-team **QuantumCLEF 2024–2026** benchmarks via KIMERA (Pasin & Ferro, SIGIR 2025). Scaling reaches hundreds to thousands of variables via hybrid solvers, or $\sim 100\text{–}180$ fully connected logical variables on pure QPU, constrained by minor-embedding chain breaks and soft penalty noise.
- **Trapped-Ion Gate-Model QPUs (Quantinuum / IonQ):** Niroula et al. (2022, *Scientific Reports*) executed Dicke-initialized XY-QAOA extractive summarization on real Quantinuum trapped-ion hardware (exploiting all-to-all qubit connectivity to avoid SWAP routing overhead), and Shaydulin et al. (2024, *Science Advances*) executed QAOA for 4-body LABS on trapped-ion processors.
- **Superconducting Gate-Model QPUs (IBM / Google):** Hardware Grover demonstrations remain limited to $n \le 8$ qubits due to multi-controlled diffusion gate depth and decoherence; IBM hardware QNLP experiments (Lorenz et al., 2023) ran small DisCoCat circuits on 100+ short sentences. However, modern superconducting processors (e.g., 2-qubit gate error rates of $0.1\%\text{–}0.5\%$) can natively execute **shallow-depth ($p=1\text{–}3$), $M \in [12, 24]$-qubit constraint-preserving QAOA or sparse CTQW circuits** over Stage-2/3 IR candidate pools—entirely without QRAM.

---

## 3. Comprehensive Cross-Family Comparison Matrix

Notation: $N$ = corpus size; $M$ = Stage-2 candidate pool size ($M \ll N$); $k$ = target selected/top results; $d$ = embedding dimension; $r$ = interaction locality order ($r=2$ for QUBO, $r \ge 3$ for PUBO/HUBO); $\epsilon$ = additive precision; $\kappa$ = condition number; $\delta$ = Markov spectral gap; $p$ = QAOA circuit depth; $s$ = graph sparsity.

| Research Family & Key Citations | Target IR Stage | Classical Complexity | Claimed Quantum Complexity | Hidden Assumptions (QRAM / State Prep / Depth) | NISQ Feasibility Today (2026) | Known Bottlenecks & Failure Modes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Quantum-Inspired IR (QIIR)**<br>van Rijsbergen (2004); Zuccon & Azzopardi (2010); Sordoni et al. (2013); Zhang et al. (2018); Wang et al. (2019); Li et al. (2019) | Stage 2 Scoring / Matching / Reranking | $O(M d^2)$ density matrices or $O(M d)$ complex bi-encoders (classical) | **None** (purely classical algorithm on CPU/GPU) | None (no quantum hardware needed) | **N/A (100% Classical)** | Zero computational speedup; density-matrix matchers generally trail large pretrained cross-encoders on semantic relevance unless paired with neural encoders for set interference. |
| **2. Grover / Amplitude Amplification / Dürr–Høyer Top-$k$**<br>Grover (1996); Dürr & Høyer (1996); Brassard et al. (2002); Dürr et al. (2006) | Stage 1 Unstructured Search / Top-$k$ | $\Theta(N)$ unstructured scan; $O(\log N)$ with static classical index (BM25 / HNSW) | $\Theta(\sqrt{N})$ search/min; $\Theta(\sqrt{kN})$ top-$k$ queries | **Fatal for static corpora:** requires QRAM for $\sum_x |x\rangle|d_x\rangle$; deep $O(\sqrt{N})$ coherent oracle depth | **Infeasible** ($n \le 8$ qubits on hardware due to multi-controlled gate noise) | QRAM $\Theta(N)$ hardware opportunity cost (Jaques & Rattew, 2025); QEC overhead kills quadratic speedup (Babbush et al., 2021); defeated by classical $O(\log N)$ static indices. |
| **3. Quantum Vector Search / $k$-NN / Inner Product / Q-LSH**<br>Lloyd et al. (2013); Wiebe et al. (2015); Kerenidis & Prakash (2017); Basheer et al. (2020); Zardini et al. (2024); Hashemian (2026) | Stage 1 Dense Vector Retrieval / Collaborative RecSys | $O(N d)$ exact; $O(d \log N)$ HNSW/IVF; $O(\mathrm{poly}(k)\,\mathrm{polylog}(N))$ with $\ell_2$-sampling (Tang, 2019) | $\tilde{O}(\sqrt{N}\,\mathrm{poly}(1/\epsilon))$ (Wiebe); $O(\mathrm{poly}(k)\,\mathrm{polylog}(mn))$ (KP); $O(\sqrt{kT})$ (Basheer) | QRAM / KP-tree amplitude loading; low effective rank or sparse vectors; coherent bucket access for Q-LSH | **Low** (only toy sequential Euclidean SWAP-test demos without speedup; Zardini et al., 2024) | **Double-killed:** Tang (2019, 2021) & Chia et al. (2022) dequantization for low-rank linear algebra; QRAC $\Omega(n)$ qubit space lower bound (Hashemian, 2026); QRAM data-loading wall. |
| **4. Quantum Walks & Quantum PageRank**<br>Szegedy (2004); Childs & Goldstone (2004); Paparo & Martin-Delgado (2012, 2013); Garnerone et al. (2012); Apers et al. (2022) | Graph Link Ranking / Multi-Hop Knowledge Graph Retrieval | $O(|E|\,\delta^{-1}\log(1/\epsilon))$ classical walk / PageRank; $O(V^2)$ exact dense simulation on local subgraph | $O(\delta^{-1/2})$ quadratic hitting speedup; polylog adiabatic prep on select scale-free graphs | Sparse graph oracle for $U$/$e^{-iHt}$; readout tomography takes $\Omega(N)$ shots to recover full $N$-node rank vector | **Moderate on small local subgraphs** ($V=16\text{–}64$ via $m=\log_2 V$ qubits or sparse Trotter); **Infeasible** at web scale | Single-walker CTQW on small local candidate graphs is classically simulable; full-graph readout bottleneck; classical Quantum PageRank is query-independent. |
| **5. QUBO & Quantum Annealing (D-Wave) for IR/RecSys**<br>Ferrari Dacrema et al. (2021, 2022); Nembrini et al. (2021, 2022); QuantumCLEF (2024–2026); Singh & Vadlamani (2026) | Stage 2/3 Feature Selection, Diversification, Clustering, RAG Evidence Selection | NP-hard exact ($O(2^M)$ / ILP); fast classical heuristics (SA, Tabu, Greedy MMR $O(kM)$) | Heuristic quantum tunneling in $\sim 20\,\mu\text{s}$ per anneal (no proven worst-case speedup) | **Zero QRAM!** Requires minor-embedding $M$-node dense graph onto sparse QPU; soft quadratic penalty $\Lambda(\sum x_i - k)^2$; 2-local only | **High (Live Hardware Today)** — D-Wave Advantage runs $M \sim 100$ dense / $10^3+$ sparse via hybrid | Minor-embedding chain breaks on dense IR matrices; soft penalty compresses analog dynamic range; often tied or beaten by tuned classical SA/ILP on quality (QuantumCLEF 2024–2026). |
| **6. Constrained Gate-Model QAOA (XY / GM-QAOA / DC-QAOA)**<br>Hadfield et al. (2019); Bärtschi & Eidenbenz (2019, 2020); Egger et al. (2021); Niroula et al. (2022); Shaydulin et al. (2024) | Stage 3 Extractive Summarization, Setwise Reranking, Multi-Hop Evidence Packing | NP-hard exact over $\binom{M}{k}$ subsets; greedy MMR fails on non-submodular / $r \ge 3$ terms | Heuristic; empirical scaling advantage vs. classical branch-and-bound on 4-body LABS (Shaydulin et al., 2024) | **Zero QRAM!** $O(M)$ qubits; Dicke state prep $O(kM)$ gates / $O(M)$ depth; $p$-layer cost + XY/Grover mixer depth | **High for $M \in [12, 24]$, $p \in [1, 3]$** (proven on Quantinuum trapped-ion hardware; Niroula et al., 2022) | 2-qubit gate noise accumulates with $p$ and all-to-all $ZZ$ / $ZZZ$ couplings (SWAP overhead on 2D superconducting grids unless sparse/pruned or trapped-ion); parameter optimization overhead if not warm-started/fixed-angle. |
| **7. Quantum Determinantal Point Processes (Q-DPP)**<br>Kerenidis & Prakash (2022) | Stage 3 Search Diversification / Repulsive Subset Sampling | $O(Md^2 + d^3)$ exact HKPV DPP sampling | $O(Md)$ gates, $O(d \log M)$ circuit depth via Clifford loaders | **Zero QRAM!** Requires PSD feature matrix $X \in \mathbb{R}^{M \times d}$ compiled into Givens/Clifford loader circuits | **Moderate** ($M \le 20$, small $d$ on high-fidelity NISQ devices) | Mathematically restricted to repulsive PSD kernels—**cannot encode positive multi-hop bridge synergy** or non-submodular complementarity. |
| **8. Quantum Kernels & Quantum Metric Learning**<br>Schuld & Killoran (2019); Havlíček et al. (2019); Lloyd et al. (2020); Liu et al. (2021); Thanasilp et al. (2024) | Stage 2 Pairwise Query-Document Similarity / Reranking | $O(M d)$ bi-encoder; $O(M L^2)$ Transformer cross-encoder | $O(\mathrm{poly}(n)/\epsilon^2)$ shots per kernel entry (exponential speedup only for discrete-log problems) | High-dimensional classical text must be compressed to $n$ rotation angles; pairwise $O(M^2)$ or $O(M)$ circuit evaluations | **Low-to-Moderate** (executable at small $n$, poor empirical retrieval accuracy vs. Transformers) | **Exponential kernel concentration** (Thanasilp et al., 2024) from expressivity, entanglement, global readout, and noise forces exponential shot count; non-concentrating kernels tend to be classically simulable. |
| **9. Compositional QNLP (DisCoCat / `lambeq`)**<br>Coecke et al. (2010); Kartsaklis et al. (2021); Lorenz et al. (2023) | Sentence Classification / Toy Semantic Matching | $O(L^2)$ Transformer inference (scales to billions of tokens) | Heuristic VQC parameter evaluation; no proven retrieval speedup | Requires syntactic CCG/pregroup parse + per-word PQC parameters; variational training loop | **Toy-Scale Only** (100+ short sentences on IBM hardware; Lorenz et al., 2023) | Severe vocabulary/length scaling bottleneck; barren plateaus at scale (Larocca et al., 2025); vastly outperformed by classical LLMs/encoders on real IR benchmarks. |
| **10. Hybrid Quantum-Inspired RAG Rerankers (2026)**<br>Sánchez-Bellido et al. (2026, QMMR); Mai et al. (2026, LLM-IRA) | Stage 3 RAG Context Curation & Rank Fusion | $O(k M d)$ greedy MMR; $O(M^2)$ pairwise aggregation | SWAP-test $O(\log d / \epsilon^2)$ (QMMR-pure); classical $O(d^2)$ density matrix (QMMR-inspired) | Amplitude encoding for QMMR-pure SWAP test; active LLM queries for LLM-IRA | **Classical / Small-Circuit Sim** ($(2m+1)$-qubit SWAP tests, $m=\lceil\log_2 d\rceil$, e.g. 21Q for 1024d BGE, executed via classical simulation; amplitude loading remains bottleneck for real $d$) | Greedy sequential QMMR still fails on non-submodular multi-hop bridge traps; SWAP-test amplitude loading of $d$-dim embeddings offers no speedup over classical dot products without QRAM. |

---

## 4. The Four Structural Kill-Switches of Quantum IR

Synthesizing 22 years of negative and positive results yields a strict **four-point falsification checklist**. Any new Quantum IR proposal in 2026 that fails even one of these checks is either non-novel or asymptotically untenable:

1. **Kill-Switch 1 — The QRAM & Static-Index Wall (Aaronson, 2015; Jaques & Rattew, 2025; Hashemian, 2026):**
   - *Rule:* Never target static Stage-1 corpus search over $N$ items using QRAM-dependent Grover, Dürr–Høyer, or SWAP-test inner products. Classical HNSW/BM25 already runs in $O(\log N)$, QRAC lower bounds forbid $O(\log N)$-qubit static ANN compression, and active QRAM hardware can always be repurposed for faster parallel classical search.
   - *Survival Criterion:* Operate on **Stage-2/3 candidate pools ($M \in [12, 128]$)** or **procedurally generated implicit combinatorial spaces** where the Hamiltonian or oracle is compiled directly into $O(\mathrm{poly}(M))$ gates with **zero QRAM**.
2. **Kill-Switch 2 — Tang Dequantization (Tang, 2019, 2021; Chia et al., 2022):**
   - *Rule:* Avoid low-rank matrix factorization, PCA, or linear-algebraic collaborative filtering over $\ell_2$-sampleable matrices.
   - *Survival Criterion:* Target **NP-hard, full-rank, frustrated discrete combinatorial optimization** (signed non-submodular Ising / higher-order PUBO) or **interacting multi-particle quantum dynamics** outside the low-rank QSVT dequantization envelope.
3. **Kill-Switch 3 — The Barren-Plateau / Concentration / QESIM Vice (McClean et al., 2018; Cerezo et al., 2021, 2025; Thanasilp et al., 2024; Larocca et al., 2025):**
   - *Rule:* Do not use deep random VQCs or global fidelity quantum kernels to encode raw natural language text. They either suffer exponential concentration/barren plateaus or collapse into small-DLA classically simulable models.
   - *Survival Criterion:* Keep semantic representation in classical neural encoders (bi-encoders/ColBERT/cross-encoders), and use **problem-structured, warm-started, counterdiabatic, fixed-angle, or feedback-controlled (FALQON) Hamiltonian evolution** directly over discrete retrieval decision variables or graph states.
4. **Kill-Switch 4 — Classical Submodularity & QEC Overhead (Babbush et al., 2021; QuantumCLEF 2024–2026):**
   - *Rule:* Purely quadratic speedups are non-competitive under QEC overhead, and 2-local monotone submodular objectives (like standard relevance-minus-redundancy MMR) are already $(1-1/e)$-approximated in milliseconds by classical greedy algorithms or solved easily by classical ILP/SA.
   - *Survival Criterion:* Focus on **strongly frustrated, non-submodular, and higher-order ($r \ge 3$-body) retrieval objectives**—such as multi-hop bridge synergy competing against semantic redundancy under hard budget/coverage constraints—where greedy MMR fails provably and classical branch-and-bound scales poorly (the exact regime where Shaydulin et al., 2024 found empirical QAOA scaling advantage).

---

## 5. Critical Synthesis: The Three Sharpest Unsolved Technical Gaps in 2026

Applying the Four Kill-Switches to the entire 2004–2026 literature reveals **three wide-open, high-value research gaps** where classical IR accuracy genuinely hits a computational wall *and* a QRAM-free, non-dequantizable quantum formulation offers distinct structural advantages.

### Gap 1: Hard-Constrained, Higher-Order ($r \ge 3$-Local) Frustrated Set Selection for Multi-Hop & Multi-Facet RAG

**Why Classical IR Accuracy Explodes Compute Here:**
In modern multi-hop QA (HotpotQA, MuSiQue, 2WikiMultiHopQA) and multi-aspect RAG, optimal context curation selects a fixed-budget subset $S \subset [M]$ ($|S| = k$, out of $M \in [16, 128]$ retrieved passages) maximizing a **signed, frustrated, non-submodular higher-order objective**:
$$E(x) = -\sum_{i=1}^{M} r_i x_i + \lambda_{\mathrm{red}} \sum_{i<j} S_{ij}^{\mathrm{red}} x_i x_j - \lambda_{\mathrm{syn}} \sum_{i<j} B_{ij}^{\mathrm{syn}} x_i x_j - \lambda_{\mathrm{chain}} \sum_{i<j<\ell} C_{ij\ell}^{\mathrm{hop}} x_i x_j x_\ell \quad \text{s.t. } \sum_{i=1}^M x_i = k$$
where $r_i$ is individual query relevance, $S_{ij}^{\mathrm{red}} \ge 0$ penalizes semantic redundancy, $B_{ij}^{\mathrm{syn}} \ge 0$ rewards **2-hop bridge synergy** (pairs sharing a bridge entity or answering complementary sub-questions), and $C_{ij\ell}^{\mathrm{hop}} \ge 0$ rewards **3-hop / multi-premise logical chains** (or multi-facet coverage bonuses).
- **Provable Failure of Greedy Baselines:** Because $B_{ij}^{\mathrm{syn}}$ and $C_{ij\ell}^{\mathrm{hop}}$ break submodularity, both Top-$k$ and greedy MMR provably fail on **bridge-synergy traps**—scenarios where the essential bridge passage $d_b$ has lower standalone query similarity than topically redundant distractors, so greedy selection never opens the door to the jointly optimal evidence bundle.
- **Classical Scaling Wall:** Exact subset evaluation scales as $\binom{M}{k}$; LLM listwise/setwise selectors incur severe quadratic/prompt-length latency and lost-in-the-middle degradation; converting higher-order $r \ge 3$ terms to 2-local QUBO for annealers or ILP introduces $O(M^2)$ auxiliary linearization variables and massive relaxation gaps.

**Why Prior 2022–2026 Literature Leaves This Unsolved:**
- *Niroula et al. (2022)* executed Dicke-initialized XY-QAOA on trapped-ion hardware, **but only for 2-local repulsive extractive summarization** (no query-conditioned multi-hop synergy, no 3-body chain clauses, no RAG evaluation).
- *Singh & Vadlamani (2026)* formulated HotpotQA evidence selection, **but only as soft-penalty unconstrained 2-local QUBO** (suffering quadratic penalty distortion $\Lambda(\sum x_i - k)^2$, zero higher-order chain clauses, and no constraint-preserving gate-model quantum evolution).
- *Kerenidis & Prakash (2022)* Quantum-DPP preserves cardinality $k$ cleanly, **but mathematically forbids positive attraction/synergy** because DPP kernels must be PSD repulsive.
- *Sánchez-Bellido et al. (2026)* QMMR adds quantum-inspired density-matrix redundancy control, **but stays strictly greedy sequential**.

**The Open Quantum Opportunity:**
Combine **complex Hilbert-space / bridge-entity interaction scoring** (producing signed frustrated 2-body and native 3-body phase terms $e^{-i\gamma C_{ij\ell} Z_i Z_j Z_\ell}$ with *zero* quadratization ancillas!) with **hard-constrained Dicke-subspace evolution** (Bärtschi & Eidenbenz deterministic Dicke preparation + XY or Grover mixers + warm-starting / counterdiabatic / FALQON shallow schedules). This uses only $M$ qubits, **zero QRAM**, zero penalty-term distortion, survives NISQ noise at $M \in [12, 24]$ and $p \in [1, 3]$, and directly occupies the frustrated higher-order spin-glass regime where Shaydulin et al. (2024) observed empirical QAOA scaling advantage over classical branch-and-bound.

---

### Gap 2: Interacting Multi-Walker, Phase-Interfering Quantum Walks on Query-Conditioned Passage–Entity Graphs

**Why Classical IR Accuracy Explodes Compute Here:**
In GraphRAG and multi-hop knowledge-graph retrieval, classical Personalized PageRank, spreading activation (Makarov & Glybovets, 2026), and GNN diffusion propagate strictly non-negative probability mass ($P_{uv} \ge 0$). As hop depth grows, probability mass **diffuses into generic high-degree hub nodes** (over-smoothing) and cannot cancel redundant or semantically contradictory paths via destructive interference.

**Why Prior Literature Leaves This Unsolved:**
- *Paparo & Martin-Delgado (2012, 2013)* demonstrated that Szegedy Quantum PageRank breaks degeneracy and resolves topological structure, **but only for static, query-independent global web authority**.
- *Apers et al. (2022)* established optimal quadratic CTQW spatial search on arbitrary graphs, **but only for single-marked-node hitting**, not compositional multi-hop evidence extraction.
- *Quantum-Inspired IR (Zuccon & Azzopardi, 2010; Wang et al., 2019; Li et al., 2019)* pioneered complex phase interference for polysemy and document interdependence, **but never integrated query-dependent complex phases into continuous-time quantum walk Hamiltonians over passage–entity graphs**.
- *Single-Walker Classical Simulability Caveat:* Crucially, a **single-walker** CTQW on a Stage-2 subgraph of $V \le 256$ nodes is classically simulable in $O(V^2)$ via sparse matrix exponentiation—meaning single-walker CTQW is valuable as a physics-native *inductive bias* (using complex Hermitian edge weights $H_{uv}(q) = w_{uv} e^{i\phi_{uv}(q)}$ for constructive bridge-path amplification and destructive hub/redundancy cancellation), **not** as a computational complexity separation.

**The Open Quantum Opportunity:**
Generalize from single-walker CTQW to **interacting $k$-walker (hard-core bosonic / spin-exchange) Continuous-Time Quantum Walks** on the passage–entity–query graph:
$$H_{\mathrm{int}}(q) = -\sum_{(u,v) \in E} \left(J_{uv} e^{i\phi_{uv}(q)} \sigma_u^+ \sigma_v^- + \mathrm{h.c.}\right) + \sum_{u} h_u(q) n_u + \sum_{u<v} V_{uv} n_u n_v$$
Notice the profound theoretical unification: because $\sigma_u^+ \sigma_v^- + \sigma_v^+ \sigma_u^- = \frac{1}{2}(X_u X_v + Y_u Y_v)$ conserves total particle number $\sum_u n_u = k$, an **interacting $k$-walker phase-interfering CTQW** evolves natively inside the exponentially large $\binom{V}{k}$-dimensional Dicke/excitation subspace (intractable classically as $V, k$ grow!), simultaneously performing **phase-interfering multi-hop graph transport** (via complex hopping $J_{uv} e^{i\phi_{uv}(q)}$) and **repulsive-redundancy / attractive-synergy multi-document interaction** (via $V_{uv} n_u n_v$)—strictly unifying Gap 2 with Gap 1!

---

### Gap 3: Procedural (QRAM-Free) Quantum Amplification Over Implicit Compositional Retrieval Spaces

**Why Classical IR Accuracy Explodes Compute Here:**
Classical indexing (BM25, HNSW, DiskANN) wins decisively on static single-query lookup, **but breaks down completely when retrieval requires evaluating unindexed, dynamic, query-time compositional predicates**—such as:
- Searching over exponentially many **candidate evidence combinations, query-decomposition hypotheses, or relational join paths** that cannot be pre-materialized in a static index;
- Evaluating **non-metric, asymmetric, or logical-constraint-filtered scoring predicates** over dynamically assembled combinations where triangle-inequality and proximity-graph pruning fail.

**Why Prior Literature Leaves This Unsolved:**
- Classical Grover/Dürr–Høyer IR proposals tried to speed up *static table lookup* over $N$ stored records, colliding head-on with Jaques & Rattew's QRAM opportunity cost and Hashemian's (2026) $\Omega(n)$ QRAC memory lower bound.
- Conversely, *Shaydulin et al. (2024)* demonstrated that pairing a structured QAOA state-preparation circuit with **quantum minimum finding (Dürr–Høyer)** over a *procedurally evaluated* objective (zero QRAM!) yields compound scaling gains—yet this procedural amplitude-amplification paradigm has **never been applied to IR's combinatorial retrieval spaces** (e.g., amplifying optimal evidence bundles or multi-constraint retrieval slates generated on-the-fly from a compact $M$-candidate interaction circuit).

**The Open Quantum Opportunity:**
Shift quantum search in IR from *"searching a static database stored in QRAM"* to ***"procedurally amplifying high-scoring structured retrieval combinations"***: use an $O(\mathrm{poly}(M))$-gate circuit (warm-started constrained QAOA or interacting $k$-walker CTQW) as the state-preparation unitary $\mathcal{A}$ inside Amplitude Amplification / Dürr–Høyer minimum finding over the $\binom{M}{k}$ implicit evidence space. This completely eliminates QRAM, bypasses Hashemian's static-index lower bound, and pairs structured heuristic scaling with optimal quantum search amplification as fault-tolerant hardware matures.

---

### Summary of Falsifiable Benchmark Criteria for Future Work

To legitimately prove progress on Gaps 1–3 rather than repeating historical QIR pitfalls, experimental evaluations must:
1. **Include strong classical baselines beyond weak BM25/Top-$k$:** Greedy MMR, Submodular Lazy Greedy, Classical Simulated Annealing, Tabu Search, and Exact ILP/Brute Force (for optimality gap measurement at $M \le 24$).
2. **Test explicitly on non-submodular multi-hop bridge-synergy workloads** (both controlled synthetic bridge-trap regimes where greedy MMR provably collapses AND real multi-hop IR/RAG benchmarks such as HotpotQA / MuSiQue / multi-aspect TREC diversity tracks).
3. **Measure end-to-end quantum circuit realism:** exact statevector approximation ratio, feasible-subspace probability ($\Pr[\sum x_i = k]$), finite-shot sampling variance, and realistic superconducting/trapped-ion 2-qubit gate noise models (e.g., $0.1\%\text{–}0.5\%$ depolarizing + readout noise) with explicit qubit count, two-qubit gate count, and circuit depth budgets.

---

## 6. Verified Reference Bibliography

### Quantum-Inspired Information Retrieval (QIIR)
1. **van Rijsbergen, C. J. (2004).** *The Geometry of Information Retrieval*. Cambridge University Press.
2. **Melucci, M. (2008).** "A Basis for Information Retrieval in Context." *ACM Transactions on Information Systems (TOIS)*.
3. **Piwowarski, B., Frommholz, I., Lalmas, M., & van Rijsbergen, C. J. (2010).** "What Can Quantum Theory Bring to Information Retrieval." *Proceedings of ACM CIKM 2010*.
4. **Zuccon, G., & Azzopardi, L. (2010).** "Using the Quantum Probability Ranking Principle to Rank Interdependent Documents." *Proceedings of ECIR 2010*.
5. **Sordoni, A., Nie, J.-Y., & Bengio, Y. (2013).** "Modeling Term Dependencies with Quantum Language Models for IR." *Proceedings of ACM SIGIR 2013*.
6. **Zhang, P., Niu, J., Su, Z., Wang, B., Ma, L., & Song, D. (2018).** "End-to-End Quantum-like Language Models with Application to Question Answering." *Proceedings of AAAI 2018*.
7. **Zhang, P., Su, Z., Zhang, L., Wang, B., & Song, D. (2018).** "A Quantum Many-body Wave Function Inspired Language Modeling Approach." *Proceedings of ACM CIKM 2018*.
8. **Wang, B., Li, Q., Melucci, M., & Song, D. (2019).** "Semantic Hilbert Space for Text Representation Learning." *Proceedings of The Web Conference (WWW 2019)*.
9. **Li, Q., Wang, B., & Melucci, M. (2019).** "CNM: An Interpretable Complex-valued Network for Matching." *Proceedings of NAACL 2019*.
10. **Uprety, S., Gkoumas, D., & Song, D. (2020).** "A Survey of Quantum Theory Inspired Approaches to Information Retrieval." *ACM Computing Surveys*, 53(5), Article 98. DOI: `10.1145/3402179` (`arXiv:2007.04357`).

### Quantum Search, Top-$k$, QRAM & Fault-Tolerant Overhead
11. **Grover, L. K. (1996).** "A Fast Quantum Mechanical Algorithm for Database Search." *Proceedings of ACM STOC 1996*.
12. **Dürr, C., & Høyer, P. (1996).** "A Quantum Algorithm for Finding the Minimum." `arXiv:quant-ph/9607014`.
13. **Bennett, C. H., Bernstein, E., Brassard, G., & Vazirani, U. (1997).** "Strengths and Weaknesses of Quantum Computing." *SIAM Journal on Computing*.
14. **Boyer, M., Brassard, G., Høyer, P., & Tapp, A. (1998).** "Tight Bounds on Quantum Searching." *Fortschritte der Physik*.
15. **Brassard, G., Høyer, P., Mosca, M., & Tapp, A. (2002).** "Quantum Amplitude Amplification and Estimation." *Contemporary Mathematics* (`arXiv:quant-ph/0005055`).
16. **Dürr, C., Heiligman, M., Høyer, P., & Mhalla, M. (2006).** "Quantum Query Complexity of Some Graph Problems." *SIAM Journal on Computing*.
17. **Giovannetti, V., Lloyd, S., & Maccone, L. (2008).** "Quantum Random Access Memory." *Physical Review Letters*, 100, 160501; and "Architectures for a Quantum Random Access Memory." *Physical Review A*, 78, 052310.
18. **Aaronson, S. (2015).** "Read the Fine Print." *Nature Physics*, 11, 291–293.
19. **Hann, C. T., Lee, G., Girvin, S. M., & Jiang, L. (2021).** "Resilience of Quantum Random Access Memory to Generic Noise." *PRX Quantum*, 2, 020311.
20. **Babbush, R., McClean, J. R., et al. (2021).** "Focus Beyond Quadratic Speedups for Error-Corrected Quantum Advantage." *PRX Quantum*.
21. **Jaques, S., & Rattew, A. G. (2025; preprint 2023).** "QRAM: A Survey and Critique." *Quantum*, 9, 1922.

### Quantum Nearest Neighbor, Vector Search, Quantum LSH & Dequantization
22. **Lloyd, S., Mohseni, M., & Rebentrost, P. (2013).** "Quantum Algorithms for Supervised and Unsupervised Machine Learning."
23. **Wiebe, N., Kapoor, A., & Svore, K. M. (2015).** "Quantum Algorithms for Nearest-Neighbor Methods for Supervised and Unsupervised Learning." *Quantum Information & Computation*.
24. **Kerenidis, I., & Prakash, A. (2017; preprint 2016).** "Quantum Recommendation Systems." *Proceedings of ITCS 2017*.
25. **Tang, E. (2019).** "A Quantum-Inspired Classical Algorithm for Recommendation Systems." *Proceedings of ACM STOC 2019*.
26. **Basheer, A., et al. (2020).** "Quantum $k$-Nearest Neighbors Algorithm." `arXiv:2003.09187`.
27. **Tang, E. (2021).** "Quantum Principal Component Analysis Only Achieves an Exponential Speedup Because of Its State Preparation Assumptions." *Physical Review Letters*.
28. **Chia, N.-H., Gilyén, A., Li, T., Lin, H.-H., Tang, E., & Wang, C. (2020 / 2022).** "Sampling-Based Sublinear Low-Rank Matrix Arithmetic Framework for Dequantizing Quantum Machine Learning." *STOC 2020* / *Journal of the ACM (JACM)*, 2022.
29. **Zardini, E., et al. (2022 / 2024).** "Implementation and Empirical Evaluation of a Quantum Machine Learning Pipeline for Local Classification" (`arXiv:2205.05333`) and "A Quantum $k$-Nearest Neighbors Algorithm Based on the Euclidean Distance Estimation" (*Quantum Machine Intelligence*, 2024; `arXiv:2305.04287`).
30. **Hashemian, S. (2026).** "Quantum Sketches, Hashing, and Approximate Nearest Neighbors." `arXiv:2602.19259`.

### Quantum Walks & Graph-Based Retrieval
31. **Szegedy, M. (2004).** "Quantum Speed-Up of Markov Chain Based Algorithms." *Proceedings of IEEE FOCS 2004*.
32. **Childs, A. M., & Goldstone, J. (2004).** "Spatial Search by Quantum Walk." *Physical Review A*, 70, 022314.
33. **Paparo, G. D., & Martin-Delgado, M. A. (2012).** "Google in a Quantum Network." *Scientific Reports*.
34. **Garnerone, S., Zanardi, P., & Lidar, D. A. (2012).** "Adiabatic Quantum Algorithm for Search Engine Ranking." *Physical Review Letters* (`arXiv:1109.6546`).
35. **Paparo, G. D., Müller, M., Comellas, F., & Martin-Delgado, M. A. (2013).** "Quantum Google in a Complex Network." *Scientific Reports* (`arXiv:1303.3891`).
36. **Chakraborty, S., Novo, L., Ambainis, A., & Omar, Y. (2016).** "Spatial Search by Quantum Walk is Optimal for Almost All Graphs." *Physical Review Letters*, 116, 100501.
37. **Dernbach, S., Mohseni-Kabir, A., Pal, S., Gepner, M., & Towsley, D. (2019).** "Quantum Walk Neural Networks with Feature Dependent Coins." *Applied Network Science*, 4, 76. DOI: `10.1007/s41109-019-0188-2` (`arXiv:1801.05417`).
38. **Apers, S., Chakraborty, S., Novo, L., & Roland, J. (2022).** "Quadratic Speedup for Spatial Search by Continuous-Time Quantum Walk." *Physical Review Letters*, 129(16), 160502. DOI: `10.1103/PhysRevLett.129.160502` (`arXiv:2112.12746`).
39. **Zhan, Y., Gao, Z., Li, J., Liu, Y., & Sun, H. (2026).** "Continuous-Time Quantum Walks based Graph Neural Network." *Proceedings of ACM CIKM 2026* (`arXiv:2608.20738`).
40. **Makarov, I., & Glybovets, M. (2026).** "Query-Aware Spreading Activation for Multi-Hop Retrieval over Knowledge Graphs." `arXiv:2606.30133`.

### Quantum Combinatorial Optimization in IR/RecSys, QAOA & Quantum DPP
41. **Farhi, E., Goldstone, J., & Gutmann, S. (2014).** "A Quantum Approximate Optimization Algorithm." `arXiv:1411.4028`.
42. **Hadfield, S., Wang, Z., O'Gorman, B., Rieffel, E. G., Venturelli, D., & Biswas, R. (2019).** "From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz." *Algorithms*, 12(2), 34.
43. **Bärtschi, A., & Eidenbenz, S. (2019).** "Deterministic Preparation of Dicke States." *Proceedings of FCT 2019*.
44. **Bärtschi, A., & Eidenbenz, S. (2020).** "Grover Mixers for QAOA: Shifting Complexity from Mixer Design to State Preparation." *Proceedings of IEEE QCE 2020*.
45. **Egger, D. J., Mareček, J., & Woerner, S. (2021).** "Warm-Starting Quantum Optimization." *Quantum*, 5, 479.
46. **Nembrini, R., Ferrari Dacrema, M., & Cremonesi, P. (2021).** "Feature Selection for Recommender Systems with Quantum Computing." *Entropy*.
47. **Ferrari Dacrema, M., Felicioni, N., & Cremonesi, P. (2021).** "Optimizing the Selection of Recommendation Carousels with Quantum Computing." *Proceedings of ACM RecSys '21*.
48. **Chandarana, P., Hegade, N. N., Paul, K., Albarrán-Arriagada, F., Solano, E., del Campo, A., & Chen, X. (2022).** "Digitized-Counterdiabatic Quantum Approximate Optimization Algorithm." *Physical Review Research*, 4, 013141.
49. **Magann, A. B., Rudinger, K. M., Grace, M. D., & Sarovar, M. (2022).** "Feedback-Based Quantum Optimization." *Physical Review Letters*, 129, 250502.
50. **Ferrari Dacrema, M., Moroni, F., Nembrini, R., Ferro, N., Faggioli, G., & Cremonesi, P. (2022).** "Towards Feature Selection for Ranking and Classification Exploiting Quantum Annealers." *Proceedings of ACM SIGIR '22*.
51. **Nembrini, R., Carugno, C., Ferrari Dacrema, M., & Cremonesi, P. (2022).** "Towards Recommender Systems with Community Detection and Quantum Computing." *Proceedings of ACM RecSys '22*.
52. **Kerenidis, I., & Prakash, A. (2022).** "Quantum Machine Learning with Subspace States." `arXiv:2202.00054`.
53. **Niroula, P., Shaydulin, R., Yalovetzky, R., Minssen, P., Herman, D., Hu, S., & Pistoia, M. (2022).** "Constrained Quantum Optimization for Extractive Summarization on a Trapped-Ion Quantum Computer." *Scientific Reports*, 12, 17171. DOI: `10.1038/s41598-022-20853-w` (`arXiv:2206.06290`).
54. **Shaydulin, R., et al. (2024).** "Evidence of Scaling Advantage for the Quantum Approximate Optimization Algorithm on a Classically Intractable Problem." *Science Advances*.
55. **Pasin, A., Ferrari Dacrema, M., Cremonesi, P., & Ferro, N. (2024).** "Overview of QuantumCLEF 2024" (*CLEF 2024*) and "Using and Evaluating Quantum Computing for Information Retrieval and Recommender Systems" (*SIGIR 2024* / *ECIR 2024*).
56. **Pasin, A., & Ferro, N. (2025).** "KIMERA: From Evaluation-as-a-Service to Evaluation-in-the-Cloud." *Proceedings of ACM SIGIR 2025*.
57. **Pasin, A., Ferrari Dacrema, M., Cremonesi, P., Cunha, W., Gonçalves, M. A., & Ferro, N. (2025–2026).** "QuantumCLEF 2025" and "QuantumCLEF 2026: The Third Edition of the Quantum Computing Lab at CLEF" (*ECIR* / *CLEF 2025–2026*).

### Quantum Kernels, QNLP & Trainability / Simulability Barriers
58. **Coecke, B., Sadrzadeh, M., & Clark, S. (2010).** "Mathematical Foundations for a Compositional Distributional Model of Meaning."
59. **McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018).** "Barren Plateaus in Quantum Neural Network Training Landscapes." *Nature Communications*, 9, 4812 (`arXiv:1803.11173`).
60. **Havlíček, V., et al. (2019).** "Supervised Learning with Quantum-Enhanced Feature Spaces." *Nature*, 567, 209–212.
61. **Schuld, M., & Killoran, N. (2019).** "Quantum Machine Learning in Feature Hilbert Spaces." *Physical Review Letters*, 122, 040504 (`arXiv:1803.07128`).
62. **Lloyd, S., et al. (2020).** "Quantum Embeddings for Machine Learning." `arXiv:2001.03622`.
63. **Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021).** "Cost Function Dependent Barren Plateaus in Shallow Parametrized Quantum Circuits." *Nature Communications*, 12, 1791 (`arXiv:2001.00550`).
64. **Liu, Y., Arunachalam, S., & Temme, K. (2021).** "A Rigorous and Robust Quantum Speed-up in Supervised Machine Learning." *Nature Physics*, 17, 1013–1017.
65. **Kartsaklis, D., et al. (2021).** "lambeq: An Efficient High-Level Python Library for Quantum NLP." `arXiv:2110.04236`.
66. **Lorenz, R., et al. (2023).** "QNLP in Practice: Running Compositional Models of Meaning on a Quantum Computer." *Journal of Artificial Intelligence Research (JAIR)*, 76, 1305–1342.
67. **Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2024).** "Exponential Concentration in Quantum Kernel Methods." *Nature Communications*, 15, 5200. DOI: `10.1038/s41467-024-49287-w` (`arXiv:2208.11060`).
68. **Larocca, M., Cerezo, M., et al. (2025).** "Barren Plateaus in Variational Quantum Computing." *Nature Reviews Physics*, 7, 174–189.
69. **Cerezo, M., Larocca, M., et al. (2025).** "Does Provable Absence of Barren Plateaus Imply Classical Simulability?" *Nature Communications*, 16, 7907.

### Recent 2024–2026 Quantum RAG, Reranking & IR-for-QC
70. **Hartnett, G. S., et al. (2024).** "Learning to Rank Quantum Circuits for Hardware-Optimized Performance Enhancement." *Quantum*, 8, 1542 (`arXiv:2404.06535`).
71. **Thakur, R., Tariq, Y., et al. (2025).** "Q-FSRU: Quantum-Augmented Frequency-Spectral Fusion for Medical Visual Question Answering." `arXiv:2509.23899`.
72. **Stapleton, N., Afrose, S., Seefried, E., Leyton Ortega, V., Humble, T. S., & Ghosal, T. (2026).** "Quantum-RAG: Retrieval-Augmented Generation Framework for Quantum Circuit Code Generation." *IEEE DCAS 2026*.
73. **Nguyen, H.-Q., Pandey, S., & Luu, K. (2026).** "QLAM: A Quantum Long-Attention Memory Approach to Long-Sequence Token Modeling." `arXiv:2605.13833`.
74. **Singh, R., & Vadlamani, M. (2026).** "QUBO-Optimized Evidence Selection for Retrieval-Augmented Question Answering with Unconventional Solvers." `arXiv:2607.12334`.
75. **Ahn, H., Roh, E. J., Park, S., Saad, W., Lee, H.-C., & Kim, J. (2026).** "QuPID: Quantum Parameter-Efficient Input-Dependent Retrieval Adaptation for Medical RAG." `arXiv:2609.33351`.
76. **Mai, Q., Gauch, S., & Nkhata, G. (2026).** "Quantum-Inspired Pairwise Ranking Aggregation via Active LLM Feedback." `arXiv:2610.38683`.
77. **Sánchez-Bellido, M., Consuegra-Ayala, J. P., Muñoz, R., & Lloret, E. (2026).** "QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation." `arXiv:2612.28510`.
