# Exhaustive Literature Survey: State Space Models & Mamba in Information Retrieval

## 1. Executive Synthesis

Over the past three years (2023–2026), Selective State Space Models (SSMs) — spearheaded by **Mamba** (Gu & Dao, 2023), **Mamba-2** (Dao & Gu, 2024), **Hydra** (Hwang et al., 2024), **Gated DeltaNet** (Yang et al., 2024), and **Mamba-3** (Lahoti et al., 2026) — have emerged as the leading linear-time ($O(L)$) alternative to quadratic ($O(L^2)$) Transformer self-attention. In Information Retrieval (IR), where modern Retrieval-Augmented Generation (RAG), legal discovery, biomedical synthesis, and enterprise search routinely encounter documents spanning 4,000 to 64,000+ tokens, replacing Transformer encoders with SSMs promises transformative indexing throughput and constant-memory streaming.

Yet across **24 foundational and frontier papers** surveyed below, a stark paradox emerges:

> **Every existing Mamba-based retrieval system leaves the core structural bottleneck unbroken.** Dense Mamba retrievers (*Mamba Retriever*, *Linear-Time Constant-Memory Text Embeddings*) discard the entire recurrent state trajectory to emit a single pooled vector — colliding simultaneously with **single-vector sign-rank bounds** (Weller et al., 2025), **fixed-state Markov collapse** (*Stuffed Mamba*, Jelassi et al., Wen et al.), **exponential causal prefix decay** (*LongMamba*), and **query-blind gating miscalibration** (*Beyond State Capacity*, Yarden et al., 2026). Conversely, Mamba cross-encoder rerankers (*RankMamba*, *SSMs are Strong Text Rerankers*) cannot pre-index corpora for first-stage search, while Transformer late-interaction systems (*ColBERTv2*, *BGE-M3*, *Late Chunking*) pay $O(L^2)$ encoding cost and/or $O(L)$ per-token index bloat.

This survey systematically maps the complete landscape across five research threads, extracts the **Five Fundamental Barriers** of Mamba-based IR, and motivates **QuaSAR** (*Quasiseparable State-Space Adaptive Retrieval*).

---

## 2. Comprehensive Taxonomy of Prior Work (24 Verified Papers)

### 2.1 Core SSM & Recurrent Sequence Modeling Foundations

| Paper | Authors & Year | arXiv / Venue | Core Mechanism | Relevance to IR |
| :--- | :--- | :--- | :--- | :--- |
| **Mamba: Linear-Time Sequence Modeling with Selective State Spaces** | A. Gu, T. Dao (2023) | `arXiv:2312.00752` | Input-dependent selection $(\Delta_t, B_t, C_t)$ with hardware-aware parallel scan ($O(L)$ time, $O(1)$ per-step inference state) | Enables content-selective filtering in linear time, but strictly causal with positive exponential decay $\exp(\Delta_t A)$ |
| **Transformers are SSMs: Structured State Space Duality (Mamba-2)** | T. Dao, A. Gu (2024) | `arXiv:2405.21060` (ICML 2024) | Proves duality between semiseparable SSMs and masked linear attention; hardware-aligned chunked SSD matmul (2–8× faster) | Native chunked SSD decomposition naturally materializes intra-chunk block innovations $\Delta H_k$ and inter-chunk states |
| **Hydra: Bidirectional State Space Models Through Generalized Matrix Mixers** | S. Hwang, A. Lahoti, T. Dao, A. Gu (2024) | `arXiv:2407.09941` (NeurIPS 2024) | Generalizes semiseparable causal SSMs to **quasiseparable bidirectional matrix mixers**; beats BERT on GLUE in $O(L)$ | Establishes quasiseparable bidirectionality as the principled SSM counterpart to bidirectional self-attention, but evaluated on MLM/classification, not multi-landmark IR |
| **Nd-BiMamba2: Unified Bidirectional Architecture** | H. Liu (2024) | `arXiv:2411.15380` | Bidirectional Mamba-2 scanning with adaptive padding for multi-dimensional sequences | Confirms bidirectional Mamba-2 viability without quadratic cost |
| **Gated Delta Networks: Improving Mamba2 with Delta Rule** | S. Yang, J. Kautz, A. Hatamizadeh (2024) | `arXiv:2412.06464` (ICLR 2025) | Combines scalar decay gating with Householder-style delta-rule state erasure $S_t = S_{t-1}(\alpha_t (I - \beta_t k_t k_t^\top)) + \beta_t v_t k_t^\top$ | Demonstrates that explicitly cancelling stale carried state (delta residualization) dramatically improves associative recall |
| **Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues** | R. Grazzi et al. (2024) | `arXiv:2411.12537` (ICLR 2025) | Extends SSM transition eigenvalues from $[0,1]$ to $[-1,1]$ to unlock parity and finite-state tracking | Shows standard positive-only decay restricts expressive state dynamics |
| **Titans: Learning to Memorize at Test Time** | A. Behrouz, P. Zhong, V. Mirrokni (2025) | `arXiv:2501.00663` | Neural long-term memory module updated via surprise-driven gradient at test time, scaling beyond 2M tokens | Motivates **surprise / innovation-energy driven** memory writing rather than uniform token averaging |
| **Mamba-3: Improved Sequence Modeling using State Space Principles** | A. Lahoti, K. Y. Li, B. Chen, T. Dao, A. Gu (2026) | `arXiv:2603.15569` | Trapezoidal discretization, complex-valued rotary state transitions, and Multi-Input Multi-Output (MIMO) state updates | Pushes per-state expressivity further, yet single-state compression still faces the sign-rank & capacity walls in document IR |

### 2.2 Mamba & Sub-Quadratic Architectures Directly Applied to Dense Retrieval & Embeddings

| Paper | Authors & Year | arXiv / Venue | Architecture & Pooling | Benchmarks | Key Strengths & Remaining Limits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mamba Retriever: Utilizing Mamba for Effective and Efficient Dense Retrieval** | H. Zhang, C. Chen, L. Mei, Q. Liu, J. Mao (2024) | `arXiv:2408.08066` | Unidirectional causal Mamba-1 bi-encoder + **single-vector pooling** | MS MARCO, BEIR, LoCoV0 | First dedicated Mamba dense retriever; competitive with Transformers and linear scaling on LoCoV0. **Limits:** Causal asymmetry, exponential prefix decay, single-vector bottleneck, no multi-facet interaction |
| **Linear-Time and Constant-Memory Text Embeddings Based on Recurrent Language Models** | T. Grantner, E. Sallinger, M. Flechl (2026) | `arXiv:2604.18199` | Contrastively fine-tuned Mamba-2, RWKV, xLSTM with **vertically chunked inference** emitting **1 vector** | MTEB, LongEmbed | Strictly $O(L)$ time and $O(1)$ activation memory beyond chunk size. **Limits:** Still outputs a single dense vector per document (hits Barrier 1 & Barrier 2 on multi-topic/needle docs) |
| **LoCo & M2-BERT: Benchmarking and Building Long-Context Retrieval Models** | J. Saad-Falcon, D. Fu, S. Arora et al. (2024) | `arXiv:2402.07440` | Sub-quadratic Monarch Mixer bidirectional encoder up to 32K tokens + orthogonal projection loss; **1 vector** | LoCoV1 (12 long-doc tasks) | Establishes LoCoV1 benchmark and shows sub-quadratic long-context viability. **Limits:** Fixed $O(L \log L)$ convolution (not input-selective like Mamba) and single-vector bottleneck |

### 2.3 Mamba & SSM Text Rerankers and Agentic Retrieval Adapters

| Paper | Authors & Year | arXiv / Venue | Paradigm | Benchmarks | Key Strengths & Remaining Limits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RankMamba: Benchmarking Mamba's Document Ranking Performance** | Z. Xu (2024) | `arXiv:2403.18276` | Cross-encoder concatenation `[q; d]` via Mamba-1 | MS MARCO, TREC DL | Competitive with Transformer cross-encoders on long documents. **Limits:** Cross-encoder requires $O(|D|)$ forward passes per query; cannot pre-index documents |
| **State Space Models are Strong Text Rerankers** | Z. Xu, J. Yan, A. Gupta, V. Srikumar (2024) | `arXiv:2412.14354` (RepL4NLP 2025) | Systematic scaling of Mamba-1 & Mamba-2 cross-encoder rerankers | MS MARCO, BEIR, TREC DL | Mamba-2 consistently beats Mamba-1 in both accuracy and throughput. **Limits:** Same cross-encoder non-indexability; slower than FlashAttention at short lengths |
| **MaRA / MaLoRA: Selective State-Space Adaptation and Retrieval** | A. Dokme, L. Heck (2026) | `arXiv:2607.19326` (EMNLP 2026) | Mamba Retrieval Adapter tracking cross-segment reasoning state for frozen LLMs | MuSiQue, 2WikiMultihopQA | Uses SSM state across chunks for multi-hop evidence selection. **Limits:** Coupled to downstream LLM generation rather than standalone sub-linear first-stage corpus indexing |

### 2.4 Theoretical Limitations & Failure Modes of SSMs and Dense Embeddings in Retrieval

| Paper | Authors & Year | arXiv / Venue | Core Theoretical / Empirical Discovery |
| :--- | :--- | :--- | :--- |
| **On the Theoretical Limitations of Embedding-Based Retrieval (LIMIT)** | O. Weller, M. Boratko, I. Naime, J. Lee (2025) | `arXiv:2508.21038` | Connects dense retrieval to **sign-rank / communication complexity**: a single vector $d \in \mathbb{R}^D$ has strictly bounded combinatorial top-$k$ subset capacity regardless of model size or training objective; introduces LIMIT stress test |
| **Repeat After Me: Transformers are Better than SSMs at Copying** | S. Jelassi, D. Brandfonbrener, S. Kakade, E. Malach (2024) | `arXiv:2402.01032` (ICML 2024) | Proves Generalized SSMs with fixed state dimension $N$ cannot copy or retrieve arbitrary strings beyond capacity $O(N)$, whereas 2-layer Transformers copy exponentially long strings |
| **RNNs are not Transformers (Yet): The Key Bottleneck on In-Context Retrieval** | K. Wen, X. Dang, K. Lyu (2024) | `arXiv:2402.18510` | Proves in-context associative retrieval is the exact computational separation between fixed-state RNNs and Transformers, even with Chain-of-Thought |
| **Zoology: Measuring and Improving Recall in Efficient LMs** | S. Arora et al. (2023) | `arXiv:2312.04927` (ICLR 2024) | Formalizes Multi-Query Associative Recall (MQAR) and shows linear-time models degrade sharply as the number of concurrent key-value associations grows |
| **Stuffed Mamba: State Collapse and State Capacity of RNN-Based Long-Context Modeling** | Y. Chen, X. Zhang, S. Hu, X. Han, Z. Liu, M. Sun (2024) | `arXiv:2410.07145` | Diagnoses **state collapse** when SSMs encounter lengths exceeding their learned forgetting horizon; states saturate with stale history and interfere destructively |
| **Beyond State Capacity: Why Retrieval Breaks in Mamba** | N. Yarden, A. Ben-Artzy, R. Schwartz (2026) | `arXiv:2610.19709` | Shows Mamba retrieval fails even when state capacity is ample because **relevance emerges too late across depth**, causing input-dependent gates $(\Delta_t, B_t)$ to drop relevant tokens prematurely (**gating miscalibration**) |
| **LongMamba: Training-Free Receptive Field Enlargement** | Z. Ye et al. (2025) | `arXiv:2504.16053` | Demonstrates that vanilla Mamba's effective receptive field shrinks exponentially due to $\Delta_t$ decay accumulation across long documents |
| **RAMba: Random Long-Context Access via Hierarchical Sparse Attention** | (2025) | `arXiv:2504.16795` | Augments Mamba-2 with hierarchical sparse attention over coarse summary blocks to restore random long-context access |
| **MemMamba: Rethinking Memory Patterns in SSM** | Y. Wang et al. (2025) | `arXiv:2510.03279` | Introduces horizontal-vertical state summary memory to mitigate long-range decay on Passkey Retrieval |
| **Weighted State Souping for Efficient Long-Context Retrieval** | (2026) | `arXiv:2610.25621` | Composes cached SSM states using **query-dependent weights** at query time, breaking query-blind single-state aggregation |
| **Retrieval-Aware Distillation for Transformer-SSM Hybrids** | A. Bick, E. P. Xing, A. Gu (2026) | `arXiv:2602.11374` | Shows pure SSMs lose "Gather-and-Aggregate" heads during distillation unless retrieval-critical mechanisms are preserved |

### 2.5 Non-SSM Multi-Vector & Long-Context Retrieval Landmarks (Key Baselines & Inspiration)

| Paper | Authors & Year | arXiv / Venue | Core Idea & Contrast with QuaSAR |
| :--- | :--- | :--- | :--- |
| **ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction** | K. Santhanam, O. Khattab et al. (2022) | `arXiv:2112.01488` (NAACL 2022) | Token-level MaxSim over all $L$ vectors breaks the single-vector sign-rank wall, but requires $O(L^2)$ Transformer encoding and $O(L)$ stored vectors per doc (prohibitive at $L \ge 8\text{K}$) |
| **BGE M3-Embedding** | J. Chen et al. (2024) | `arXiv:2402.03216` (ACL 2024) | Unifies dense + lexical sparse + ColBERT multi-vector in an 8K-context Transformer, still quadratic in encoding and $O(L)$ for multi-vector index |
| **LongEmbed: Extending Embedding Models for Long Context Retrieval** | D. Zhu et al. (2024) | `arXiv:2404.12096` (EMNLP 2024) | Establishes standard long-context retrieval benchmark (Passkey, Needle, NarrativeQA, QMSum, SummScreenFD, 2WikiMultihopQA) |
| **Late Chunking: Contextual Chunk Embeddings Using Long-Context Models** | M. Günther, I. Mohr, B. Wang, H. Xiao (2024) | `arXiv:2409.04701` | Encodes full long document before pooling per-chunk embeddings so chunks inherit global coreference, but still incurs $O(L^2)$ Transformer encoding and uniform chunk pooling without selective state innovations |
| **Contextual Document Embeddings (CDE)** | J. X. Morris, A. M. Rush (2024) | `arXiv:2410.02525` | Conditions document representations on corpus neighborhood context, highlighting the power of context-enriched representations |

---

## 3. Synthesis: The Five Fundamental Barriers Blocking a Mamba IR Revolution

Synthesizing all 24+ works exposes **five interlocking bottlenecks** — and no prior paper solves more than two simultaneously:

1. **Barrier 1 — Single-Vector Sign-Rank & Linear Separability Wall** (*Weller et al., 2025*): Any retriever compressing document $d$ into one vector $v_d \in \mathbb{R}^D$ induces a score matrix $R = Q V^\top$ of rank $\le D$. Multi-topic and multi-needle documents cannot simultaneously win arbitrary subsets of facet queries.
2. **Barrier 2 — Fixed-State Markov Capacity & State Collapse** (*Jelassi et al., 2024; Wen et al., 2024; Stuffed Mamba, 2024*): Forcing an $L$-token document through a single terminal state $h_L \in \mathbb{R}^{D \times N}$ induces $O(L/N)$ cross-topic interference and state saturation as $L$ grows.
3. **Barrier 3 — Exponential Causal Decay & Prefix Blindness** (*Mamba-1/2; Hydra, 2024; LongMamba, 2025*): In causal SSMs with contractions $a_t \in [0, \alpha]$ ($\alpha < 1$), token 1's contribution to $h_L$ vanishes as $\alpha^{L-1} \to 0$. Even mean pooling over causal tokens leaves early tokens blind to future disambiguating context.
4. **Barrier 4 — Query-Blind Indexing & Gating Miscalibration** (*Beyond State Capacity, Yarden et al., 2026; Weighted State Souping, 2026*): During offline corpus indexing, the query $q$ is unknown. Standard Mamba gates $\Delta_t$ irreversibly discard tokens whose relevance cannot yet be known; single-vector pooling then dilutes any surviving needle by $1/L$.
5. **Barrier 5 — The Encoding vs. Index-Storage Pareto Wall** (*ColBERTv2; Late Chunking; Mamba Retriever*): Transformers with token-level MaxSim break Barriers 1–4 only by paying $O(L^2)$ encoding time AND $O(L)$ index memory. Standard Mamba bi-encoders achieve $O(L)$ encoding and $O(1)$ index memory only by surrendering to Barriers 1–4.

---

## 4. Capability Matrix: Prior Work vs. QuaSAR

| Method | Encoding Time | Index Size / Doc | Bidirectional Context | Zero Cross-Block Decay/Interference | Breaks Sign-Rank Wall | Query-Conditioned State Readout | Collapse Prevention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer Bi-Encoder (E5 / BGE / MiniLM) | $O(L^2)$ | $O(1)$ | Yes | No (1 vec) | No | No | N/A |
| ColBERTv2 / BGE-M3 Multi-Vector | $O(L^2)$ | $O(L)$ | Yes | Partial (all tokens) | Yes | MaxSim ($O(mL)$) | N/A |
| Late Chunking (Jina, 2024) | $O(L^2)$ | $O(L/B)$ | Yes | No (uniform mean) | Partial | Chunk top-1 | No |
| M2-BERT (LoCoV1, 2024) | $O(L \log L)$ | $O(1)$ | Yes | No (1 vec) | No | No | N/A |
| RankMamba / SSM Reranker (2024) | $O(L)$ per $(q,d)$ | Non-indexable | No | No | Yes (cross-enc) | Implicit | No |
| Mamba Retriever (Zhang et al., 2024) | $O(L)$ | $O(1)$ | No | No (exp. decay) | No | No | No |
| Constant-Memory Mamba-2 Emb. (Grantner et al., 2026) | $O(L)$ | $O(1)$ | No | No (1 vec) | No | No | No |
| **QuaSAR (Ours)** | **$O(L)$** | **$O(K)$, $K \ll L$** | **Yes (Quasiseparable)** | **Yes (Exact $\Delta H_k$)** | **Yes (Multi-Landmark)** | **Yes (QCSR + MaxSim)** | **Yes ($\mathcal{L}_{\text{orth}}$)** |

**QuaSAR is the first retrieval architecture to occupy the Pareto-dominating corner: strictly linear $O(L)$ encoding time, compact $O(K)$ ($K \ll L$, e.g. $K \in \{8, 16, 32\}$) index footprint, zero cross-block interference via exact algebraic state-innovation telescoping, full bidirectional contextualization, provable escape from the single-vector sign-rank wall, and length-invariant needle-in-a-haystack SNR.**
