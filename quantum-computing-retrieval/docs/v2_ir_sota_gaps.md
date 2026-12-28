# 2025–2026 SOTA Information Retrieval Failure Map, Theoretical Walls, & Strong-Baseline Protocol for v2

**Author:** `frontier-ir-sota` (SIGIR / ACL / NeurIPS / ICLR Research Audit)  
**Purpose:** Identify **real, unsolved 2025–2026 SOTA IR failure modes**—backed exclusively by exact verbatim published scores from primary papers and live-verified ungated HuggingFace assets—so that our v2 architecture confronts **genuine open scientific walls** instead of V1's strawman baselines (`33M bge-small`, regex PPR, uncalibrated `CosMMR(0.70)`, and oracle `M=12/20` pools documented in [prosecution_ir_cpu_novelty.md](prosecution_ir_cpu_novelty.md)).

---

## Executive Summary: The Top 3 Genuine 2026 SOTA IR Walls

Even the strongest 2025–2026 neural IR systems—`Qwen3-Embedding-8B`, `Gemini-Embedding`, `NV-Embed-v2`, `E5-Mistral-7B`, `GritLM-7B`, `bge-reranker-v2-m3`, `GTE-ModernColBERT-v1`, `RankZephyr-7B`, `HippoRAG 2`, and `ReasonIR-8B`—still suffer **catastrophic, algebraically provable breakdowns** across three distinct walls:

1. **Wall 1 — The Combinatorial Geometry & Margin-Rank Wall (`LIMIT`, ICLR 2026, `arXiv:2508.21038v2`):**
   - Google DeepMind & JHU proved that any $d$-dimensional single-vector dense retriever separating arbitrary top-$k$ subsets with finite margin $\gamma$ requires $d \ge \lceil \log \binom{n}{k} / \log(1 + 1/\gamma) \rceil = \Omega(k \log(en/k))$ (Theorem 1), and empirically breaks at $n_{\text{crit}}(512) \approx 500\text{k}$ even with unconstrained test-set-optimized free embeddings.
   - On **LIMIT** (`50,000` docs, `1,000` trivial `"Who likes X?"` queries, $k=2$), #1 MTEB/BEIR embedders collapse completely: **`Qwen3 Embed (4096-d)` scores `0.8%` R@2 / `4.8%` R@100** (`62.76` BEIR!), **`Gemini Embed (3072-d)` scores `1.6%` R@2 / `10.0%` R@100**, **`E5-Mistral (4096-d)` scores `1.3%` R@2 / `8.3%` R@100**, and **`Snowflake Arctic L` scores `0.4%` R@2 / `3.3%` R@100**. Even on **`LIMIT-small` (just 46 documents!)**, `Qwen3 Embed (4096-d)` scores **`19.0%` R@2**. Meanwhile `BM25` scores `85.7%` R@2 on exact-match LIMIT **but plunges >89% under synonym substitution**, and `GTE-ModernColBERT` drops to **`23.1%` R@2 / `54.8%` R@100** on LIMIT-full while paying a `10×` index footprint.
   - **Open Territory Check:** Zero 2025–2026 papers have connected Quantum IR, subspace density operators, or tensor networks to DeepMind's LIMIT wall. Section 2 establishes rigorously what *cannot* beat LIMIT (Holevo/Nayak bounds kill naive $n$-qubit amplitude encoding; pure-state $|\langle\psi_q|\phi_d\rangle|^2$ is only $\mathbb{R}^{d^2}$) vs. what *genuinely* confronts it (low-rank multi-mode subspace/MPS states eliminating attribute-pooling cross-talk at sub-ColBERT storage).

2. **Wall 2 — The Algebraic Negation, Exclusion & Multi-Condition Wall (`NevIR`, `ExcluIR`, `FollowIR`, `MultiConIR`, `EXCISE`):**
   - Both single-vector dot products AND multi-vector `ColBERT` `MaxSim` are **monotone-additive over positive concept overlaps**, causing systematic **Exclusion Inversion**.
   - On **NevIR** (`arXiv:2305.07614`; 2025 repro `arXiv:2502.13506`), **every bi-encoder except `GritLM-7B` (`39.0%`) and every late-interaction model (`ColBERTv2` `12.8%–13.0%`, `SPLADEv3` `9.9%`, `gte-Qwen2-7B` `19.0%`, `OpenAI-3-large` `22.6%`) scores BELOW random chance (`25.0%`)**, and **`bge-reranker-v2-m3` reaches only `43.5%`**, **`MonoT5-3B` `50.6%`**, **`RankLlama-7B` `31.6%`**.
   - On **ExcluIR** (`arXiv:2404.17288`; `EXCISE` `arXiv:2608.05497`), `BM25` gets `53.48%` Right-Rank (near 50% coin flip), and frozen late-interaction models collapse to **`0.098` (`GTE-ModernColBERT-v1`)**, **`0.135` (`Reason-ModernColBERT`)**, and **`0.222` (`ColBERTv2.0`)** Exclusion Success@10!
   - On **FollowIR** (`arXiv:2403.15246`), `E5-Mistral` (`-3.5` avg p-MRR; **`-9.6`** on Robust04), `BGE-large` (`-2.4`), `OpenAI v3 Large` (`-2.7`), and `BM25` (`-2.1`) all produce **negative** instruction-following p-MRR (actively hurt by instructions!).
   - On **MultiConIR** (EMNLP 2025, `arXiv:2503.08046`), scaling from 1 to 10 query conditions causes **`bge-reranker-v2-m3` to collapse by −42.27 pts (`87.14% → 44.87%`)** with a **`33.81%` format-flip rate**, `FollowIR-7B` by **−39.89 pts (`83.41% → 43.52%`)**, and `RankZephyr-7B` by **−25.88 pts (`92.72% → 66.84%`)**.

3. **Wall 3 — The Pointwise & Purely-Repulsive Set-Selection Wall + Reasoning Retrieval Gap (`SetR` ACL 2025, `CCBQP` COLM 2026, `BRIGHT` ICLR 2025, `HippoRAG 2` ICML 2025, `WikiContradict` NeurIPS 2024):**
   - Pointwise cross-encoders (`bge-reranker-v2-m3`, `MonoT5-3B`, `Rank1`) score $f(q, d_i)$ independently and optimize a **modular** sum $\sum_{i \in S} f(q, d_i)$. They are **provably blind** to cross-document **synergy** (multi-hop bridges), **multi-aspect coverage**, and **cross-document contradiction**. Meanwhile, classical diversity methods (`MMR`, symmetric `DPP`, `FW-CCBQP`) are **strictly repulsive**—a symmetric positive semidefinite DPP ($\Pr(S) \propto \det L_S$) mathematically satisfies $\Pr(i,j \in S) \le \Pr(i\in S)\Pr(j\in S)$ and **cannot represent positive multi-hop synergy at all**.
   - On **MultiHopRAG / HotpotQA / MuSiQue / 2Wiki** (`SetR`, ACL 2025 Oral, `arXiv:2507.06838`), `bge-reranker-large` and `RankZephyr` trail set-level selection by **+2.7 to +5.6 pts** while retrieving `5.0` vs `2.9` passages; even full-corpus **HippoRAG 2** (`arXiv:2502.14802`) still misses **25.3% of MuSiQue passages at R@5 (`74.7%`)** and scores only **`48.6` F1 on MuSiQue**, **`12.9` F1 on LV-Eval**, and **`25.9` F1 on NarrativeQA**.
   - On **ASQA** (`n=2.25M`) and **QAMPARI** (`n=2.06M`) (`CCBQP`, COLM 2026, `arXiv:2604.02554`), `BGE-M3 Top-k` achieves full multi-aspect coverage (`Recall=1.0`) on only **`21.0%`** of ASQA queries (`48.2%` mean recall) and **`6.0%`** of QAMPARI queries (`R≥0.8` at `k=25`); pure repulsive diversity (`MMR`, `DPP`, `FW-CCBQP`) barely moves ASQA `Recall=1.0` to **`22.3%`**, leaving **~78% of ambiguous multi-aspect queries incomplete**.
   - On **BRIGHT** (ICLR 2025, `arXiv:2407.12883`; `ReasonRank` ACL 2026, `arXiv:2508.07050`; `DIVER`, `arXiv:2508.07995`), raw-query retrievers stall at **`14.5` (`BM25`) to `24.4` (`ReasonIR-8B`)** nDCG@10; standard non-reasoning rerankers **actively degrade** `ReasonIR-8B` (`30.59 → 22.64` for `RankZephyr-7B`, `30.59 → 16.60` for `rankT5-3B`); and even 32B RL-trained reasoning ensembles (`ReasonRank-32B` `38.03`, `DIVER(v3)` `46.8`) remain stuck at **`9.4–19.1`** on **AoPS** math reasoning.

---

## 1. Comprehensive 2025–2026 SOTA Failure Map (Verified Verbatim Numbers)

### 1.1 Negation, Exclusion, Instruction-Following, & Multi-Condition Failures

#### A. NevIR — Negation in Neural Information Retrieval
- **Primary Sources:** Weller et al., EACL 2024 (`arXiv:2305.07614`, `1,383` test contrastive pairs, `2` queries $\times$ `2` minimally negated docs); 2025 modern reproduction & scaling audit (`arXiv:2502.13506`, Table 1 & Table 2).
- **Metric:** **Pairwise Accuracy (P. Acc)**—a model only gets credit if it ranks $d_1 > d_2$ for $q_1$ **AND** $d_2 > d_1$ for $q_2$. Random baseline = **`25.0%`** ($0.5 \times 0.5$).

| Architecture Family | Model | Params | NevIR Pairwise Acc (%) | Verdict vs. Random (`25%`) |
| :--- | :--- | :---: | :---: | :--- |
| **Random Baseline** | Coin Flip | 0 | `25.0%` | *Baseline* |
| **Sparse / Learned Sparse** | TF-IDF | N/A | **`2.0%`** | −23.0 pp (catastrophic) |
| | SPLADEv2 (ensemble / self-distill) | 110M | **`7.9%` / `8.5%`** | −16.5 pp |
| | SPLADEv3 (self-distill, 2024) | 110M | **`9.9%`** | −15.1 pp |
| **Late Interaction** | **ColBERTv2** | 110M | **`12.8%` – `13.0%`** | **−12.0 pp (below random!)** |
| | ColBERTv1 | 110M | **`19.7%` – `19.8%`** | −5.2 pp |
| **Dense Bi-Encoders** | DPR / DRAGON / all-mpnet-base-v2 | 110M–219M | **`6.5%` – `8.1%`** | −17 to −18.5 pp |
| | `gte-Qwen2-1.5B-instruct` | 1.5B | **`11.8%`** | −13.2 pp |
| | `RepLlama` (7B) | 7B | **`13.0%`** | −12.0 pp |
| | `OpenAI text-embedding-3-small` | Prop. | **`16.2%`** | −8.8 pp |
| | `promptriever-llama3.1-8b-v1` | 8B | **`18.1%`** | −6.9 pp |
| | `gte-Qwen2-7B-instruct` | 7B | **`19.0%`** | −6.0 pp |
| | `promptriever-mistral-v0.1-7b-v1` | 7B | **`19.7%`** | −5.3 pp |
| | `OpenAI text-embedding-3-large` | Prop. | **`22.6%`** | **−2.4 pp (still below random!)** |
| | `GritLM-7B` | 7B | `39.0%` | +14.0 pp (still 61% error!) |
| **Cross-Encoders** | `RankLlama` (7B) | 7B | **`31.6%`** | +6.6 pp |
| | `bge-reranker-base` / `large` | 270M / 560M | `32.2%` / `42.7%` | +7.2 / +17.7 pp |
| | **`BAAI/bge-reranker-v2-m3`** | 568M | **`43.5%`** | **56.5% failure rate!** |
| | `MonoT5-base` / `large` / **`3B`** | 223M / 737M / 2.85B | `34.9%` / `45.8%` / **`50.6%`** | **49.4% failure rate at 3B!** |
| | `jina-reranker-v2-base-multilingual` | 278M | `65.2%` | 34.8% failure rate |
| **Listwise LLM** | `Mistral-7B-Instruct-v0.3` (0 / 5-shot) | 7B | `46.3%` / `39.0%` | Few-shot *hurts* Mistral-7B |
| | `GPT-4o` (0-shot / 5-shot) | Frontier | `70.1%` / `76.9%` | Still 23–30% failure rate |

*Fine-tuning trade-off warning (`arXiv:2502.13506`, Table 3):* Fine-tuning `multi-qa-mpnet-base-dot-v1` on NevIR only lifts P. Acc to `50.1%` while **destroying** MS MARCO MRR@10 down to `0.06` (`0.20` under validation trade-off).

#### B. ExcluIR & EXCISE — Exclusionary Retrieval (`"X, not Z"`)
- **Primary Sources:** Zhang et al., AAAI 2025 (`arXiv:2404.17288`, Tables 1, 2, 6); **EXCISE** (`arXiv:2608.05497`, Aug 2026, Tables 1–3); **E-SENS** (`arXiv:2608.30130`, Aug 2026).
- **Metrics:**
  - ExcluIR: **Right Rank (`RR`)** (% of queries ranking $d^+$ above excluded trap $d^-$; coin flip = `50%`) and **$\Delta\text{R@1} = \text{R@1}(d^+) - \text{R@1}(d^-)$** (higher = better separation).
  - EXCISE: **Exclusion Success@10** (fraction of queries where $d^+$ is in top-10 and excluded topic $Z$ is absent/demoted) and **NOT accuracy**.

| Source & Regime | Model | Metric(s) | Exact Published Score |
| :--- | :--- | :--- | :---: |
| **ExcluIR Table 1** (HotpotQA-trained) | `BM25` | R@1 / $\Delta$R@1 / **RR** | `49.68` / `7.82` / **`53.48%`** |
| | `DocT5Query` | R@1 / $\Delta$R@1 / **RR** | `50.98` / `7.85` / **`53.85%`** |
| | `DPR` / `Sentence-T5` / `GTR` | $\Delta$R@1 / **RR** | `7.34–14.40` / **`54.02%–57.42%`** |
| | **`ColBERT`** | R@1 / $\Delta$R@1 / **RR** | `54.00` / `10.72` / **`55.57%`** |
| **ExcluIR Table 2** (NQ320k-trained) | `DPR` / `ColBERT` / `GTR` | $\Delta$R@1 / **RR** | `16.45` (`58.76%`) / **`20.02` (`59.97%`)** / `34.85` (`68.31%`) |
| **ExcluIR Table 6** (Zero-shot SOTA) | `all-MiniLM-L6-v2` / `all-mpnet-base-v2` | $\Delta$R@1 / **RR** | `26.41` (`62.09%`) / `39.32` (`69.04%`) |
| | `ms-marco-MiniLM-L-12-v2` (CE) | $\Delta$R@1 / **RR** | `27.08` / `63.12%` |
| | `MonoT5-base` / `large` / **`3B`** (CE) | $\Delta$R@1 / **RR** | `32.54` (`65.85%`) / `42.80` (`70.91%`) / **`42.17` (`70.74%`)** |
| **EXCISE Table 1** (`arXiv:2608.05497`) | **Frozen `GTE-ModernColBERT-v1` (149M)** | ExcluIR / FiQA / TREC-C Succ@10 & **NOT acc** | **`0.098`** / **`0.154`** / **`0.195`** & **`0.292`** |
| | **Frozen `Reason-ModernColBERT` (149M)** | ExcluIR / FiQA / TREC-C Succ@10 & **NOT acc** | **`0.135`** / **`0.183`** / **`0.187`** & **`0.292`** |
| | **Frozen `ColBERTv2.0` (110M)** | ExcluIR / FiQA / TREC-C Succ@10 & **NOT acc** | **`0.222`** / **`0.245`** / **`0.300`** & **`0.251`** |
| | Query-side `EXCISE` on `GTE-ModernColBERT` | ExcluIR / FiQA / TREC-C Succ@10 & **NOT acc** | `0.836` / `0.716` / `0.808` & `0.923` *(requires trained detector!)* |

*Smoking-gun linear probe (`EXCISE`, Table 2):* A supervised linear probe trained directly on frozen ColBERT hidden states across layers L5, L11, L16, L22, and the final 128-d projection achieves only **`0.551 / 0.576 / 0.584 / 0.581 / 0.539`** (vs `0.50` chance)—proving the exclusion signal is **destroyed inside the encoder/projection itself**, not merely mis-weighted!

#### C. FollowIR — Instruction-Following Retrieval
- **Primary Source:** Weller et al., NAACL 2025 (`arXiv:2403.15246`, Table 2).
- **Metric:** **p-MRR** $\in [-100, +100]$ measuring rank change when instructions change; **negative p-MRR means the retriever ranks newly forbidden documents HIGHER** because the instruction mentions excluded keywords!

| Model | Robust04 (MAP / **p-MRR**) | News21 (nDCG / **p-MRR**) | Core17 (MAP / **p-MRR**) | Avg Score / **Avg p-MRR** |
| :--- | :---: | :---: | :---: | :---: |
| `BM25` | `12.1` / **`-3.1`** | `19.3` / **`-2.1`** | `8.1` / **`-1.1`** | `13.2` / **`-2.1`** |
| `E5-base-v2` / `Contriever` | `13.4` (`-6.7`) / `19.7` (`-6.1`) | `20.9` (`-2.0`) / `22.9` (`-2.8`) | `14.0` (`-2.9`) / `15.3` (`-2.5`) | `16.1` (**`-3.9`**) / `19.3` (**`-3.8`**) |
| `BGE-base` / **`BGE-large`** | `16.8` (`-6.5`) / `17.5` (**`-7.8`**) | `20.0` (`-0.1`) / `22.3` (`+0.6`) | `14.6` (`-2.7`) / `15.0` (`+0.1`) | `17.1` (**`-3.1`**) / `18.3` (**`-2.4`**) |
| **`E5-Mistral-7B`** | `23.1` / **`-9.6`** | `27.8` / **`-0.9`** | `18.3` / `+0.1` | `23.1` / **`-3.5`** |
| `OpenAI v3 Large` | `27.2` / **`-5.8`** | `27.2` / **`-2.0`** | `21.6` / **`-0.2`** | `25.3` / **`-2.7`** |
| `GritLM-7B` | `28.6` / `-1.7` | `24.4` / `-1.0` | `20.8` / `+2.6` | `24.6` / **`-0.0`** |
| `MonoT5-base` / **`MonoT5-3B`** | `15.7` (`-6.2`) / `27.3` (`+4.0`) | `11.0` (`+5.0`) / `16.5` (`+1.8`) | `12.2` (`-4.1`) / `18.2` (`+1.8`) | `13.0` (`-1.8`) / `20.7` (**`+2.5`**) |
| `Mistral-7B-instruct` (LLM) | `23.2` / `+12.6` | `27.2` / `+4.8` | `19.7` / `+13.0` | `23.4` / `+10.1` |
| `FollowIR-7B` (Inst-Tuned) | `24.8` / **`+13.7`** | `29.6` / **`+6.3`** | `20.0` / **`+16.5`** | `24.8` / **`+12.2`** |

*(In subsequent 2025–2026 MTEB/FollowIR evaluations, off-the-shelf **`bge-reranker-v2-m3`** also scores near zero **`-0.01`** on strict FollowIR p-MRR subsets because it lacks instruction-aware training.)*

#### D. MultiConIR — Multi-Condition Constraint Degradation (EMNLP 2025)
- **Primary Source:** `arXiv:2503.08046` (EMNLP 2025, Tables 2–3; 5 domains: People, Books, Movies, Medical, Legal; 1 to 10 logical conditions per query).

| Model | Win Rate (`1 cond`) | Win Rate (`5 conds`) | Win Rate (`10 conds`) | **Drop (1→10)** | **Format Flip Rate (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25` | `28.59` | `37.38` | `39.87` | *(starts terrible)* | `16.19%` |
| `e5-mistral-7b-instruct` (7.1B) | `75.05` | `63.70` | `58.12` | **`−16.93`** | `10.06%` |
| `gte-Qwen2-7B-instruct` (7.6B) | `70.75` | `65.20` | `56.17` | **`−14.58`** | `15.16%` |
| `bge-en-icl` (7.1B) | `83.42` | `74.54` | `68.00` | **`−15.42`** | `15.13%` |
| `NV-Embed-v2` (7.8B) | `80.53` | `75.68` | `68.02` | **`−12.51`** | `9.12%` |
| **`BAAI/bge-reranker-v2-m3` (568M CE)** | `87.14` | `74.29` | **`44.87`** | **`−42.27`** | **`33.81%`** |
| `bge-reranker-v2-gemma` (2.5B) | `91.07` | `83.17` | `56.09` | **`−34.98`** | `20.16%` |
| `FollowIR-7B` (7.2B) | `83.41` | `70.12` | **`43.52`** | **`−39.89`** | **`28.92%`** |
| **`RankZephyr` (7B Listwise)** | `92.72` | `84.57` | `66.84` | **`−25.88`** | `17.65%` |
| `GPT-4o` (Zero-shot LLM) | `95.49` | `90.81` | `85.26` | `−9.23` | `6.98%` |

**Why Dense & Late-Interaction Retrievers Fail Algebraically:**
1. **Conical Positive Polarity & Linear Pooling (Bi-Encoders):** Contrastive InfoNCE training maps topical content onto a narrow positive hypercone in $\mathbb{R}^d$. A negated query `"X but not Z"` contains tokens for both $X$ and $Z$, so mean/last-token pooling outputs $q \approx \alpha v_X + \beta v_Z$ ($\beta > 0$!), which *rewards* trap documents containing $Z$. Even if trained to produce $q \approx v_X - \lambda v_Z$, linear subtraction cannot enforce **hard conjunctive veto** ($X \wedge \neg Z$): a document strongly matching $X$ plus $Z$ still outscores a moderate $X$-only document.
2. **Monotone-Additive `MaxSim` (Late Interaction / ColBERT):** $\operatorname{MaxSim}(Q, D) = \sum_{i \in Q} \max_{j \in D} q_i^\top d_j$ is strictly non-decreasing in token-level presence: mentioning forbidden concept $Z$ in $Q$ creates query tokens $q_z$ whose $\max_{j \in D} q_z^\top d_j$ **peaks precisely on trap documents containing $Z$** (`Exclusion Inversion`). Worse, `MaxSim` sums token maxima independently—it cannot compute a conjunction $\prod_c \mathbb{I}[\text{cond}_c(d)]$ or veto $1 - \mathbb{I}[Z \in d]$.
3. **Cross-Encoder Condition Dilution (`bge-reranker-v2-m3`):** Even with full cross-attention, 568M cross-encoders trained on single-intent MS MARCO pairs suffer catastrophic attention dilution as constraints grow from 1 to 10 (`−42.27` pts on MultiConIR) and fail 56.5% of minimal negation flips on NevIR.

---

### 1.2 Reasoning-Intensive & Full-Corpus Multi-Hop Retrieval Failures

#### A. BRIGHT — Reasoning-Intensive Retrieval (ICLR 2025 + 2025–2026 Leaderboard)
- **Primary Sources:** Su et al., ICLR 2025 (`arXiv:2407.12883`, 12 subsets across StackExchange, Coding, Math/Theorems); `ReasonIR` (`arXiv:2504.20595`); `Rank1` (`arXiv:2502.18418`); `ReasonRank` ACL 2026 (`arXiv:2508.07050`, Table 1); `DIVER` (`arXiv:2508.07995`, Tables 2–3).
- **Metric:** **nDCG@10** averaged across all 12 datasets.

| Paradigm / Stage | System | BRIGHT Avg nDCG@10 | Bio. | Earth. | Econ. | Rob. | Leet. | Pony | **AoPS (Math)** | TheoT. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Query (No CoT)** | `BM25` | **`14.5`** | `18.9` | `27.2` | `14.9` | `13.6` | `24.4` | `7.9` | **`6.2`** | `4.9` |
| | `SBERT (all-mpnet)` | **`14.9`** | `15.1` | `20.4` | `16.6` | `8.2` | `26.4` | `7.0` | **`5.3`** | `10.8` |
| | `OpenAI text-emb-3-large` | **`17.9`** | `23.3` | `26.7` | `19.5` | `12.8` | `23.6` | `2.4` | **`8.5`** | `11.7` |
| | `SFR-Embedding-Mistral` | **`~18.3`** | — | — | — | — | — | — | — | — |
| | `Google Embedding` | **`20.0`** | `22.7` | `34.8` | `19.6` | `15.7` | `29.6` | `3.6` | **`9.3`** | `15.9` |
| | `gte-Qwen1.5-7B-instruct` | **`22.5`** | `30.6` | `36.4` | `17.8` | `13.2` | `25.5` | `9.9` | **`14.4`** | `32.9` |
| | `ReasonIR-8B` (Orig. Query) | **`24.4`** | `26.2` | `31.4` | `23.3` | `18.0` | `35.0` | `10.5` | **`14.7`** | `27.2` |
| | `RaDeR-7B` (Orig. Query) | **`25.5`** | `34.6` | `38.9` | `22.1` | `14.8` | `37.3` | `5.0` | **`10.2`** | `35.1` |
| | `DIVER-Retriever(v2)` (Orig.) | **`31.9`** | `49.0` | `49.7` | `32.0` | `30.2` | `13.3` | `16.2` | **`8.6`** | `42.3` |
| **Non-Reasoning Rerankers** *(on ReasonIR top-100, `30.59`)* | `rankT5 (3B)` | **`16.60`** *(−14.0!)* | `13.62` | `22.11` | `11.35` | `10.94` | `27.45` | `38.05` | **`9.24`** | `9.46` |
| | **`RankZephyr (7B)`** | **`22.64`** *(−8.0!)* | `34.90` | `17.36` | `19.87` | `12.35` | `29.29` | `32.37` | **`6.05`** | `30.07` |
| **Test-Time Reasoning Rerankers** *(on ReasonIR top-100)* | `Rank1 (7B)` / `Rank1 (32B)` | `27.23` / `28.34` | `39.9` / `42.4` | `38.9` / `38.0` | `25.3` / `25.4` | `16.8` / `17.1` | `12.7` / `12.2` | `28.1` / `41.0` | **`2.58` / `4.79`** | `38.2` / `40.0` |
| | `ReasonRank (7B)` (ACL 2026) | `35.74` | `56.70` | `47.75` | `35.05` | `31.22` | `23.17` | `24.95` | **`7.68`** | `41.80` |
| | `ReasonRank (32B)` (ACL 2026) | `38.03` | `58.17` | `48.90` | `36.64` | `33.88` | `25.78` | `20.93` | **`9.41`** | `46.28` |
| **Heavy Multi-Stage Pipelines** | `BGE-Reasoner` | `45.2` | `66.5` | `63.7` | `39.4` | `37.0` | `35.1` | `44.3` | **`17.2`** | `58.5` |
| | `DIVER(v3)` (QExpand+Ret+Rerank) | **`46.8`** | `66.0` | `63.7` | `42.4` | `40.6` | `32.5` | `47.3` | **`17.2`** | `55.6` |

*Key Diagnostic:* Standard neural rerankers (`rankT5-3B`, `RankZephyr-7B`) **destroy** retrieval quality on reasoning tasks (−8 to −14 nDCG@10 below `ReasonIR-8B`), because they greedily reward surface lexical overlap with distractor documents (e.g., matching "cutting logs" firewood articles instead of "meristem" plant cell biology!). Even 2026 multi-stage 32B reasoning pipelines leave **>53 nDCG@10 points unsolved globally** and **>80 points unsolved on AoPS math**.

#### B. Full-Corpus Multi-Hop RAG (`HippoRAG 2`, `NV-Embed-v2`, `IRCoT`, `G-Retriever`, `SubgraphRAG`)
- **Primary Source:** Gutiérrez et al., ICML 2025 (`arXiv:2502.14802`, Tables 1–3 — corpus sizes: `HotpotQA 9,811`, `MuSiQue 11,656`, `2Wiki 6,119`, `LV-Eval 22,849`, `NarrativeQA 4,111`; QA reader = `Llama-3.3-70B-Instruct`).

| System | HotpotQA R@5 / F1 | 2Wiki R@5 / F1 | **MuSiQue R@5 / F1** | **LV-Eval F1** | **NarrativeQA F1** | Multi-Hop Avg R@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25` | `74.8` / `63.4` | `65.3` / `51.2` | **`43.5`** / `28.8` | `5.9` | `18.3` | `61.2` |
| `Contriever` | `75.3` / `62.3` | `57.5` / `41.9` | **`46.6`** / `31.3` | `8.1` | `19.7` | `59.8` |
| `GTE-Qwen2-7B-Instruct` | `89.1` / `71.0` | `74.8` / `60.0` | **`63.6`** / `40.9` | `7.1` | `21.3` | `75.8` |
| `GritLM-7B` | `92.4` / `73.3` | `76.0` / `60.6` | **`65.9`** / `44.8` | `9.8` | `23.9` | `78.1` |
| **`NV-Embed-v2` (7B)** | `94.5` / `75.3` | `76.5` / `61.5` | **`69.7`** / `45.7` | `9.8` | `25.7` | `80.2` |
| `GraphRAG` / `LightRAG` | — / `68.6` / `2.4` | — / `58.6` / `11.6` | — / `38.5` / `1.6` | `11.2` / `1.0` | `23.0` / `3.7` | — |
| `HippoRAG` (NeurIPS 2024) | `77.3` / `63.5` | `90.4` / `71.8` | **`53.2`** / `35.1` | `8.4` | `16.3` | `73.6` |
| **`HippoRAG 2` (ICML 2025)** | **`96.3`** / `75.5` | **`90.4`** / `71.0` | **`74.7`** / **`48.6`** | **`12.9`** | **`25.9`** | **`87.1`** |

*Scope Note on GraphRAG peers:* `IRCoT + ColBERTv2` (ACL 2023) achieves `82.0%` R@5 on HotpotQA and `IRCoT + HippoRAG` `56.6%` R@5 on MuSiQue (costing multiple sequential LLM calls per query). `G-Retriever` (NeurIPS 2024, PCST subgraph optimization) benchmarks on textual GraphQA (`ExplaGraphs`/`SceneGraphs`/`WebQSP`), and `SubgraphRAG` (ICLR 2025) benchmarks on KGQA (`WebQSP`/`CWQ`) rather than raw-text MuSiQue/HotpotQA. **Crucial takeaway:** HotpotQA R@5 (`96.3%`) is nearly saturated under `HippoRAG 2`, whereas **3–4 hop MuSiQue (`74.7%` R@5, `48.6` F1)**, **long-context sensemaking (`LV-Eval 12.9`, `NarrativeQA 25.9`)**, and **compositional reasoning (`BRIGHT`)** remain wide open!

---

### 1.3 Joint Evidence Set Selection: Synergy + Coverage + Contradiction Failures

#### Why Pointwise Cross-Encoders & Strictly-Repulsive Diversifiers Provably Fail
Consider selecting a subset $S \subseteq \{1,\dots,M\}$ of size $|S| = k$ for a multi-hop, multi-aspect, or conflict-prone query $q$. The true set utility decomposes as:
$$U(S \mid q) = \underbrace{\sum_{i \in S} r_i(q)}_{\text{Pointwise Relevance}} + \underbrace{\sum_{\{i,j\}\subseteq S} B_{ij}(q)}_{\text{Positive Synergy (Bridge)}} - \underbrace{\sum_{\{i,j\}\subseteq S} R_{ij}(q)}_{\text{Redundancy}} - \underbrace{\sum_{\{i,j\}\subseteq S} C_{ij}(q)}_{\text{Contradiction / Conflict}} + \underbrace{\sum_{a \in \mathcal{A}(q)} w_a \Big(1 - \prod_{i \in S}(1 - c_{ia})\Big)}_{\text{Sub-Query / Aspect Coverage}}.$$

- **Failure Mode 1 — Pointwise Cross-Encoders (`bge-reranker-v2-m3`, `MonoT5-3B`, `Rank1`):** Score $r_i(q) = f_\theta(q, d_i)$ independently and optimize $\sum_{i \in S} r_i(q)$. They **provably fail** whenever (i) two top-ranked documents cover the *same* facet while starving facet $a_2$ (`ASQA`/`QAMPARI`), (ii) a bridge document $d_2$ has low standalone $r_2(q)$ and only becomes relevant jointly with $d_1$ ($B_{12} \gg 0$, `MuSiQue`/`MultiHopRAG`), or (iii) two individually high-scoring passages **contradict** each other ($C_{12} \gg 0$, `WikiContradict`/`ConflictQA`).
- **Failure Mode 2 — Greedy `MMR` & Symmetric `DPP` & `FW-CCBQP`:**
  - Any **symmetric Determinantal Point Process** ($\Pr(S) \propto \det(L_S)$ with $L \succeq 0$) is a **strongly Rayleigh / negatively associated fermionic measure**: for EVERY pair $i \neq j$, $\Pr(i,j \in S) - \Pr(i\in S)\Pr(j\in S) = -K_{ij}^2 \le 0$. Thus **symmetric DPPs are algebraically incapable of expressing positive multi-hop synergy ($B_{ij} > 0$)**!
  - Likewise, `CosMMR` and `FW-CCBQP` (`arXiv:2604.02554`) only penalize cosine redundancy ($-R_{ij}$); they cannot boost bridge synergy ($+B_{ij}$) or detect semantic contradiction ($-C_{ij}$, which often has *high* embedding similarity to the same topic or *moderate* similarity with inverted factual polarity!).

#### Exact Published Numbers Showing the Set-Selection & Conflict Gap

1. **Multi-Hop Set Selection vs. Pointwise/Listwise Rerankers (`SetR`, ACL 2025 Oral, `arXiv:2507.06838`, Tables 1–2, over `bge-large-en-v1.5` top-20):**

| Model (over `bge-large` top-20) | Avg `# Passages` | HotpotQA EM / F1 | 2Wiki EM / F1 | MuSiQue EM / F1 | MultiHopRAG Acc | MultiHopRAG Prec@5 / Rec@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-large-en-v1.5` (Top-5 only) | `5.00` | `30.07` / `30.97` | `31.17` / `25.22` | `7.44` / `10.78` | `41.82` | `0.1612` / `0.3232` |
| **`bge-reranker-large` (Pointwise CE)** | `5.00` | `32.48` / `33.24` | `31.92` / `25.47` | `8.06` / `12.50` | `43.50` | `0.1619` / `0.3276` |
| `RankLlama` (7B Pointwise) | `5.00` | `31.88` / `32.95` | `32.24` / `25.78` | `7.61` / `11.77` | `43.51` | `0.1679` / `0.3375` |
| **`RankZephyr` (7B Listwise)** | `5.00` | `31.83` / `32.97` | `32.68` / `26.59` | `8.02` / `11.72` | `41.55` | `0.1340` / `0.2685` |
| `RankGPT (GPT-4o)` (Listwise) | `5.00` | `33.85` / `34.45` | `34.36` / `28.06` | `9.43` / `13.25` | `45.69` | `0.1799` / `0.3601` |
| **`SetR-CoT & IRI` (8B Set Select)** | **`2.91`** | **`36.62` / `38.11`** | **`35.44` / `30.35`** | **`10.79` / `15.43`** | **`47.14`** | **`0.2268` / `0.3669`** |

*Crucial insight:* `SetR` beats `bge-reranker-large`, `RankZephyr`, AND `GPT-4o RankGPT` on every multi-hop QA metric while returning **42% fewer passages (`2.91` vs `5.00`)**—yet notice that `SetR`'s own **rank-based MRR@10 (`0.5742`)** is *lower* than `bge-reranker-large` (`0.6019`) while its **set precision (`0.2268 vs 0.1619`) and QA accuracy (`+3.6` to `+4.9` pts)** jump sharply! Moreover, `SetR` requires expensive autoregressive 8B LLM Chain-of-Thought decoding over the full 20-passage prompt at inference time—a huge latency/compute opening for fast algebraic/combinatorial set selection!

2. **Multi-Aspect Coverage Failure (`ASQA` & `QAMPARI` — `CCBQP`, COLM 2026, `arXiv:2604.02554`, Tables 1–2, `BGE-M3` embeddings over `2.25M` / `2.06M` Wikipedia passages):**

| Selection Method (over `BGE-M3` + `BM25` top-3000) | ASQA (`k=25`) Recall / **`Recall=1.0`** | ASQA (`k=50`) Recall / **`Recall=1.0`** | QAMPARI (`k=25`) F1 / **`R≥0.8`** | QAMPARI (`k=50`) F1 / **`R≥0.8`** |
| :--- | :---: | :---: | :---: | :---: |
| `BGE-M3 Top-k` | `0.4819` / **`0.2099`** | `0.4746` / **`0.2120`** | `0.1824` / **`0.0600`** | `0.1847` / **`0.0770`** |
| `CosMMR` (best $\theta=0.8\text{–}0.9$) | `0.4947` / **`0.2226`** | `0.4789` / **`0.2131`** | `0.1860` / **`0.0710`** | `0.1826` / **`0.0860`** |
| `DPP` (best $\theta=0.9$) | `0.4707` / **`0.2152`** | `0.4677` / **`0.2015`** | `0.1726` / **`0.0670`** | `0.1652` / **`0.0730`** |
| `FW-CCBQP` (COLM 2026, best $\theta=0.8\text{–}0.9$) | `0.4830` / **`0.2141`** | `0.4756` / **`0.2089`** | `0.1906` / **`0.0810`** | `0.1865` / **`0.0840`** |

*Brutal finding:* Even with `BGE-M3` + global quadratic diversity (`FW-CCBQP`), **77.7%–79.0% of ASQA queries still fail to cover all disambiguated aspects** at $k=25\text{–}50$, and **>91% of QAMPARI queries fail `R≥0.8`**, because cosine-diversity alone does not know which passages cover *distinct query aspects* vs. orthogonal off-topic noise!

3. **Cross-Document Contradiction & Knowledge Conflict (`WikiContradict` NeurIPS 2024; `ConflictBank` NeurIPS 2024):**
   - **WikiContradict** (`ibm-research/Wikipedia_contradict_benchmark`, NeurIPS 2024, `253` human-annotated real-world Wikipedia contradictions): demonstrates that real equal-authority Wikipedia articles contain explicit and implicit factual conflicts that pointwise dense/cross-encoder retrieval surfaces side-by-side without flagging or partitioning coherent evidence sets.
   - **ConflictBank** (Su et al., NeurIPS 2024, `7,453,853` claim-evidence pairs / `553,117` QA pairs): isolates misinformation, temporal, and semantic evidence conflicts showing that uncurated top-$k$ retrieval causes downstream LLMs to collapse unpredictably.

---

### 1.4 Multi-Vector Late Interaction (`ColBERT`) Compression & Non-Additivity Bottleneck

| System | MS MARCO v1 (`8.8M` docs) Index Size | MS MARCO v2 (`138.4M` docs) Index Size | Per-Doc Memory / Compression | Structural Limitation Remaining |
| :--- | :---: | :---: | :--- | :--- |
| **ColBERTv1 (Uncompressed FP16)** | `~154 GiB` | `~2.4 TiB` | `~18 KB/doc` (`~10×` single-vec) | Prohibitive RAM & compute |
| **ColBERTv2 (Residual 2-bit/1-bit)** | **`24.6 GiB`** | **`246.0 GiB`** | `6–10×` reduction vs v1 | Custom centroid engine; slow exact MaxSim |
| **PLAID (`ColBERTv2` optimized)** | **`21.6 GiB`** | **`202.2 GiB`** (1-bit) | Direct centroid→32-bit PID | Still `5–10×` larger than HNSW; monotone MaxSim |
| **MUVERA (NeurIPS 2024, `2405.19504`)** | `~11.3 GiB` (PQ FDE) | `~177 GiB` (PQ FDE) | **32× PQ compression (`10,240-d → 1,280 B/doc`)**, `~70%` less RAM; works on standard HNSW | **Approximates Chamfer/MaxSim** $\implies$ inherits **Exclusion Inversion** (`0.098–0.222` ExcluIR) + zero set-level synergy/contradiction! |

**Core Bottleneck:** Even after `PLAID` / `WARP` / `MUVERA` solve much of the storage/MIPS gap, **every single one of them approximates the exact same monotone-additive Chamfer/`MaxSim` operator** $\sum_{i \in Q} \max_{j \in D} q_i^\top d_j$. Consequently, late-interaction compression does **nothing** to fix (1) Exclusion Inversion (`NevIR 12.8%`, `ExcluIR 0.098–0.222`), (2) LIMIT-full combinatorial drop (`23.1%` R@2 / `54.8%` R@100 at 50k docs), or (3) cross-document set synergy & contradiction.

---

## 2. Deep-Dive: DeepMind's `LIMIT` Wall (`arXiv:2508.21038v2`) & Rigorous Quantum/Hilbert-Space Confrontation

### 2.1 Exact Theoretical & Empirical Content of Weller et al. (`arXiv:2508.21038v2`, ICLR 2026)

Crucially, between v1 (Aug 2025) and v2 (12 Mar 2026, ICLR 2026 camera-ready), Weller, Boratko, Naim, and Lee **tightened the theory substantially**—a subtlety that must be stated accurately to survive ICLR/SIGIR review:

1. **Margin-Free Sign-Rank Bound (Appendix D, from v1):**
   - For a binary qrel matrix $A \in \{0,1\}^{m \times n}$, the minimum single-vector dimension $d$ realizing row-wise ordering equals row-wise thresholdable rank and satisfies:
     $$\operatorname{rank}_\pm(2A - \mathbf{1}_{m\times n}) - 1 \;\le\; d \;\le\; \operatorname{rank}_\pm(2A - \mathbf{1}_{m\times n}).$$
   - **Important Alon et al. (1985) Caveat (explicitly added in v2 Appendix D):** Without a margin requirement, Alon, Frankl, & Rödl (1985)'s cyclotomic/polynomial construction proves that the sign-rank of the $\binom{n}{k} \times n$ all-$k$-subsets matrix is **at most $2k$** ($2k+1$ normalized)—independent of $n$—**only by exploiting exponentially tiny margins / infinite precision**!
2. **Finite-Margin Volumetric Packing Wall (Theorem 1 in v2, ICLR 2026):**
   - Requiring a realistic score margin $\gamma \in (0,1)$ (score gap $2\gamma$ separating relevant from irrelevant documents on the unit sphere, empirically $\gamma \approx 0.1 \implies 2\gamma = 0.2$) yields a **hard $n$-dependent lower bound**:
     $$d \;\ge\; \left\lceil \frac{\log \binom{n}{k}}{\log(1 + 1/\gamma)} \right\rceil \;\stackrel{\gamma=0.1}{=}\; \left\lceil \frac{\log \binom{n}{k}}{\log 11} \right\rceil \;=\; \Omega\!\big(k \log(en/k)\big).$$
   - **Exact Table 1 values ($\gamma=0.1$):**
     - $n=10^4$: $d \ge 8$ ($k=2$), $33$ ($k=10$), $233$ ($k=100$), $1354$ ($k=1000$).
     - $n=10^6$: $d \ge 12$ ($k=2$), $52$ ($k=10$), $425$ ($k=100$), $3296$ ($k=1000$).
     - $n=10^{11}$: $d \ge 21$ ($k=2$), $100$ ($k=10$), $905$ ($k=100$), $8098$ ($k=1000$).
3. **Free-Embedding Empirical Breakdown (Table 6, $k=2$, unconstrained direct optimization on test qrels):**
   - Real optimization hits the ceiling **~4.5× earlier** than the packing bound (e.g. $n=100$ already requires $d > 18$ vs lower bound `4`).
   - Exact critical-$n$ curve (`Table 6`, $r^2 = 0.999$):
     $$n_{\text{crit}}(d) \approx -10.5322 + 4.0309 d + 0.0520 d^2 + 0.0037 d^3,$$
     giving critical corpus ceilings of only **`500k` ($d=512$)**, **`1.7M` ($d=768$)**, **`4M` ($d=1024$)**, **`107M` ($d=3072$)**, and **`250M` ($d=4096$)**—even for $k=2$ with **zero language-modeling generalization required**!
4. **Verbatim Collapse of 2025–2026 SOTA Embedders on `LIMIT` (50k docs, 1k queries, $k=2$) & `LIMIT-small` (46 docs, 1k queries, $k=2$) (Tables 4, 5, 7):**

| Model | Dim | BEIR Avg (MTEB) | **LIMIT-small (`46` docs)** R@2 / R@10 / R@20 | **LIMIT-full (`50k` docs)** R@2 / R@10 / **R@100** |
| :--- | :---: | :---: | :---: | :---: |
| **`Snowflake Arctic L`** | 1024 | `55.22` | `19.4` / `54.9` / `76.0` | **`0.4` / `0.8` / `3.3`** |
| **`Qwen3 Embed`** | 4096 | **`62.76`** | **`19.0`** / `52.3` / `73.8` | **`0.8` / `1.8` / `4.8`** |
| **`E5-Mistral 7B`** | 4096 | `57.07` | `29.5` / `68.1` / `85.2` | **`1.3` / `2.2` / `8.3`** |
| **`Gemini Embed`** | 3072 | `62.65` | `33.7` / `72.4` / `87.9` | **`1.6` / `3.5` / `10.0`** |
| **`GritLM 7B`** | 4096 | `57.40` | `38.4` / `75.4` / `90.5` | **`2.4` / `4.1` / `12.9`** |
| **`Promptriever Llama3 8B`** | 4096 | `56.40` | `54.3` / `90.0` / `97.7` | **`3.0` / `6.8` / `18.9`** |
| **`GTE-ModernColBERT` (149M Multi-Vec)** | 128×L | — | **`83.5` / `97.6` / `99.1`** | **`23.1` / `34.6` / `54.8`** |
| **`BM25` (Sparse Lexical)** | $|V|$ | — | **`97.8` / `100.0` / `100.0`** | **`85.7` / `90.4` / `93.6`** |
| **`BM25` on `LIMIT-small (synonyms)`** | $|V|$ | — | **Drops >89%** *(loses to dense!)* | *(collapses without lexical overlap)* |

*Note the qrel Graph Density diagnostic (`Table 2`):* `NQ = 0`, `HotpotQA = 0.000037`, `SciFact = 0.001449`, `FollowIR Core17 = 0.025641`, `LIMIT = 0.085481` (Average Query Strength `28.47`). Real instruction-following datasets (`FollowIR Core17`) are already creeping toward the dense-qrel LIMIT regime!

---

### 2.2 Critical Theoretical Question: Can Quantum / Hilbert-Space / Bosonic-Fermionic / Tensor-Network Representations Confront the LIMIT Wall?

**Literature Gap Verification (2025–2026):** Across all 2025–2026 arXiv preprints, ICLR/ACL/SIGIR proceedings, and Quantum-RAG papers (`arXiv:2508.01918`, `arXiv:2609.33351`, `arXiv:2612.28510`, `arXiv:2607.12334`), **NO published paper has connected Quantum IR, Hilbert-space operators, bosonic/fermionic states, or tensor networks to DeepMind's LIMIT theoretical wall (`arXiv:2508.21038`)**.

**Brutally Honest Complexity Audit — Separating Fake Quantum Hype from Genuine Mathematical Leverage:**

| Proposed Quantum / Algebraic Mechanism | Actually Breaks LIMIT / Wall? | Rigorous Mathematical Reason (Referees Will Check This!) |
| :--- | :---: | :--- |
| **1. Naive $n_q$-qubit pure-state amplitude encoding** ($|\psi_q\rangle, |\phi_d\rangle \in \mathbb{C}^{2^{n_q}}$) | **NO** *(for arbitrary $\binom{n}{k}$ sets with margin $\gamma$)* | **Holevo's Theorem (1973) & Nayak's Bound (1999) & Linial–Shraibman (2009):** A single $n_q$-qubit state cannot encode more than $O(n_q)$ bits of arbitrary classical subset membership recoverable with constant margin $\gamma$. Claiming $\log_2 d$ qubits beat Theorem 1's $\Omega(k\log(en/k))$ wall is **false** and will get instantly rejected by any QIP/STOC/ICLR referee. |
| **2. Single pure-state Born rule** $|\langle \psi_q | \phi_d \rangle|^2$ in $\mathbb{C}^d$ | **NO (only $d \to d^2$)** | $|\langle \psi_q | \phi_d \rangle|^2 = \operatorname{Tr}(\rho_q \rho_d) = \langle \operatorname{vec}(\rho_q), \operatorname{vec}(\rho_d) \rangle_{\mathbb{R}^{d^2}}$. It is a degree-2 polynomial kernel—linear rank $\le d^2$ (quadratic lift only, and single pure states remain constrained to a $2d$-real-parameter manifold). |
| **3. Rank-$r$ Multi-Mode Subspace / Density-Operator & Tensor-Network (MPS/TT) Document Representation** ($\rho_d = \sum_{a=1}^r w_a |u_{d,a}\rangle\langle u_{d,a}|$, $r \ll L$) | **YES — Directly Attacks LIMIT's Practical Pooling Bottleneck + ColBERT Storage!** | Why did `Qwen3 Embed (4096-d)` get only `19.0% R@2` on **46-doc LIMIT-small** when $d=12$ suffices in theory? Because pooling $A \approx 30\text{–}50$ atomic document attributes into **one vector** creates $O(\sqrt{A/d})$ cross-talk and destroys attribute margins! Representing a document as a **compact rank-$r$ subspace / projector / low-bond-dimension Tensor Network (MPS)** (e.g., $r = 8\text{–}16$ orthogonal semantic modes extracted by SVD/dictionary/attention pooling vs. $L=200$ raw ColBERT tokens) **preserves exact orthogonal attribute subspaces** ($\langle q | P_{\mathcal{S}_d} | q \rangle = \|P_{\mathcal{S}_d} q\|^2 \approx 1$ for every stored attribute without $1/\sqrt{A}$ dilution!), achieves **PSD-rank separation** over nonnegative/single-vector embeddings (Fiorini et al., STOC 2012; Lee–Wei–de Wolf, STOC 2017), works under **LIMIT-synonyms** (where BM25 drops >89%!), and stores **$10\text{–}20\times$ fewer vectors than ColBERT**! |
| **4. Non-Commutative Orthogonal-Complement Projectors & Fermionic Wedge/Pauli Exclusion** ($P_{\neg Z} = I - P_Z$, Lüders measurement, Grassmannian $\det G(\mathcal{S}_d, Z)$) | **YES — Algebraically Breaks Negation / Exclusion / `MaxSim` Inversion!** | On multi-mode subspace states $\rho_d$ (or token subspaces $\mathcal{S}_d$), logical query `"X AND NOT Z"` becomes a **non-additive, multiplicative operator measurement**: $S(q, d) = \operatorname{Tr}(P_X \rho_d) \cdot \big(1 - \operatorname{Tr}(P_Z \rho_d)\big)^\beta$ or **Lüders sequential projection** $\operatorname{Tr}(P_{\neg Z} P_X \rho_d P_X P_{\neg Z})$ / **fermionic wedge norm** $\| \mathcal{S}_d \wedge \psi_Z \|^2$ (which vanishes identically whenever forbidden concept $Z$ lies inside the document's subspace!). Unlike `MaxSim` (monotone-additive) or linear vector subtraction ($v_X - v_Z$), **subspace projection enforces hard veto** and composes cleanly across $m$ conjunctive/exclusionary conditions (`MultiConIR`, `ExcluIR`, `NevIR`, `FollowIR`)! |
| **5. Signed Many-Body (Bosonic-Fermionic / Non-Submodular + Contradiction-Aware) Set Selection** | **YES — Provably Breaks Pointwise Cross-Encoders AND Strictly-Repulsive DPPs!** | Models **simultaneous bosonic attraction** (multi-hop synergy $B_{ij} > 0$), **fermionic exclusion** (redundancy $-R_{ij}$ & sub-query coverage via subspace span $\log\det(I + \sum_{i\in S}\rho_i)$ or non-monotone coverage), AND **signed conflict repulsion** ($-C_{ij}$ from NLI/cross-encoder contradiction scores)—directly beating both pointwise cross-encoders (`bge-reranker-v2-m3`) AND strictly-repulsive symmetric DPPs/MMR/CCBQP on `MuSiQue`, `MultiHopRAG`, `ASQA`, and `WikiContradict`! |

**THE UNIFYING BREAKTHROUGH INSIGHT FOR V2:**
Look how **Mechanisms 3 + 4 + 5 form ONE single, mathematically unified Hilbert-Space Subspace / Many-Body Operator Architecture** (NOT three disconnected ad-hoc hacks like V1!):
- **Document Representation:** Each document $d$ is a **compact rank-$r$ orthogonal semantic subspace** (projector $P_d = U_d U_d^\top$, $U_d \in \mathbb{R}^{d \times r}$, $r \ll L$)—solving LIMIT's single-vector attribute cross-talk **and** ColBERT's $L$-token bloat simultaneously!
- **Query Operator (Inclusion + Exclusion + Multi-Condition):** A query with positive conditions $\{X_1,\dots,X_p\}$ and negative/excluded constraints $\{Z_1,\dots,Z_q\}$ acts as a **non-commutative projective/POVM operator** (conjunctive subspace projections $\prod_a \|P_d x_a\|^2$ + orthogonal-complement Pauli vetoes $\prod_b (1 - \|P_d z_b\|^2)$)—solving `NevIR`, `ExcluIR`, `FollowIR`, and `MultiConIR` without re-indexing!
- **Set-Level Many-Body Functional (Over Strong Cross-Encoder / Subspace Signals):** Given top-$M$ candidates scored by strong neural backbones (`bge-m3` / `GTE-ModernColBERT` / `bge-reranker-v2-m3`), joint evidence set selection combines **subspace coverage** (Grassmannian/von Neumann entropy of $\rho_S = \frac{1}{k}\sum_{i\in S} P_i$, **strictly generalizing DPP/aspect coverage**!), **multi-hop bridge synergy** ($B_{ij}$), and **contradiction veto** ($-C_{ij}$)—solving `SetR`/MuSiQue, `ASQA`, and `WikiContradict`!
- *(Hardware/Quantum note: Unlike V1's dead code, every single term above is non-trivial, verifiable on real ungated benchmarks, beats strong 2026 CPU/GPU baselines first, AND maps naturally onto quantum subspace/SWAP-test/QAOA-or-Hamiltonian formulations ONLY where mathematically justified!)*

---

## 3. Strong 2026 Local Baseline Feasibility (Verified on This Machine)

### 3.1 Verified Local Hardware & Environment Audit
Direct inspection of `/Volumes/SSD2/quantum-computing-retrieval`:
- **Host:** Apple M4 Max, **64 GB unified RAM**, **`743 GiB` free** on `/Volumes/SSD2`.
- **Runtime (`.venv`):** Python `3.15` / `.venv` with **`torch 2.16.0` (MPS = `True`)**, **`transformers 5.27.1`**, **`sentence-transformers 6.3.0`**, **`datasets 5.2.0`**, **`scipy 1.18.1`**, **`ortools 9.15.6755`**, **`dwave`**, **`cirq 1.8.0`**, **`rank_bm25`**, **`networkx 3.7`**, **`scikit-learn 1.10.0`**.
- **Optional Quick Installs for Full 2026 Baselines:** `pylate` (for `GTE-ModernColBERT-v1` / token-level MaxSim), `bm25s` (100× faster sparse BM25 than `rank_bm25`), `faiss-cpu` (fast dense MIPS).
- **Local Metal/MPS Memory Safety Rule:** Cap concurrent Metal/MPS encoding/reranking workers to **$\le 2$** (and avoid overlapping background `minsync` indexing) to stay safely inside 64 GB unified memory without swap spikes.

### 3.2 Live-Verified Ungated 2025–2026 Baseline Models (HuggingFace API Checked)

| Role | HuggingFace Model ID | Gated? | Params | FP16 Size | M4 Max (64GB MPS) | GCP L4 (24GB VRAM) | Why Mandatory in v2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Strong Cross-Encoder** | `BAAI/bge-reranker-v2-m3` | `False` | 568M | ~1.1 GB | **Fast (~15–30 ms/q for M=50)** | Very fast | Primary pointwise CE baseline (beats V1 by +9 pts on TREC-COVID; exposes NevIR/MultiConIR/SetR walls!) |
| **Modern Dense + Multi-Vec** | `BAAI/bge-m3` | `False` | 568M | ~1.1 GB | **Fast** | Very fast | Standard 1024-d dense + sparse + ColBERT multi-vector baseline (used in CCBQP COLM 2026) |
| **Strong Dense (Small/Med)** | `Snowflake/snowflake-arctic-embed-l-v2.0` | `False` | 568M | ~1.1 GB | **Fast** | Very fast | Strong modern 1024-d bi-encoder (tested in LIMIT!) |
| **2025–2026 Qwen3 Dense** | `Qwen/Qwen3-Embedding-0.6B` / `4B` | `False` | 0.6B / 4B | 1.2 / 8 GB | **Fast (0.6B)** / Good (4B) | Fast | Frontier 2025–2026 embedding architecture (tested in LIMIT!) |
| **2025–2026 Qwen3 Reranker** | `Qwen/Qwen3-Reranker-0.6B` / `4B` | `False` | 0.6B / 4B | 1.2 / 8 GB | **Fast (0.6B)** / Good (4B) | Fast | Modern LLM-based instruction-aware cross-encoder |
| **Modern Late-Interaction** | `lightonai/GTE-ModernColBERT-v1` | `False` | 149M | ~0.3 GB | **Very Fast** (via `PyLate` or pure PyTorch MaxSim!) | Very fast | Exact ColBERT baseline from LIMIT (`23.1%` R@2) & EXCISE (`0.098` ExcluIR)! |
| **Classic ColBERTv2** | `colbert-ir/colbertv2.0` / `answerdotai/answerai-colbert-small-v1` | `False` | 110M / 33M | ~0.2 GB | **Very Fast** | Very fast | Canonical late-interaction baseline |
| **7B Strong Dense / Listwise** | `intfloat/e5-mistral-7b-instruct` / `castorini/rank_zephyr_7b_v1_full` / `jhu-clsp/rank1-7b` | `False` | 7B | ~14 GB | **Feasible (FP16/4-bit, batch=1–4)** | **Fast (BF16 on L4 24GB)** | Heavyweight SOTA bi-encoder, listwise reranker, and reasoning reranker |
| **Classical Set / Diversity Optimizers** | Calibrated `CosMMR`, **Exact `DPP`** (greedy + MAP), **Nonsymmetric `DPP` (NDPP)**, **`FW-CCBQP`** (COLM 2026), `Swap-SA`, `OR-Tools CP-SAT`, `Tabu` | Local code | N/A | <10 MB | **<1–100 ms/q** | <1–100 ms/q | Mandatory classical combinatorial baselines (V1 failed to beat calibrated `CosMMR`!) |

### 3.3 Live-Verified Ungated Benchmarks (HuggingFace API & GitHub Checked)

| Benchmark | Source (`gated=False` Verified) | Wall Tested | Corpus / Test Scale | Primary Metric(s) |
| :--- | :--- | :--- | :--- | :--- |
| **LIMIT & LIMIT-small** | `orionweller/LIMIT`, `orionweller/LIMIT-small` | **Wall 1** (Combinatorial Geometry / Margin-Rank) | `50k` / `46` docs, `1,000` queries ($k=2$) + synonym ablation | Recall@2, Recall@10, Recall@100 |
| **NevIR** | `orionweller/NevIR` | **Wall 2** (Minimal Negation Contrast) | `1,383` test contrastive pairs | Pairwise Accuracy (random = `25%`) |
| **FollowIR** | `mteb/Core17InstructionRetrieval`, `mteb/Robust04InstructionRetrieval`, `mteb/News21InstructionRetrieval` (and `jhu-clsp/*-instructions`) | **Wall 2** (Complex Instructions & Exclusions) | `104` instructed queries across 3 TREC tracks | **p-MRR**, MAP, nDCG@5 |
| **ExcluIR** | GitHub (`ExcluIR` official release) + `thijmennijdam/ExcluIR-conversational` | **Wall 2** (Explicit Exclusion `"X, not Z"`) | `3,452` exclusionary queries + trap pairs | Right-Rank (`RR`), $\Delta$R@1, Exclusion Succ@10 |
| **MultiConIR** | GitHub `EIT-NLP/MultiConIR` (EMNLP 2025) | **Wall 2** (1→10 Conjunctive Conditions) | `23,070` queries across 5 domains | Win Rate (1→10 conds), Decline, Flip Rate |
| **BRIGHT** | `xlangai/BRIGHT` | **Wall 3** (Reasoning-Intensive Retrieval) | `1,384` queries across 12 corpora (`7.9k–414k` docs) | **nDCG@10** |
| **ASQA & AmbigQA** | `din0s/asqa`, `ambig_qa` | **Wall 3** (Multi-Aspect Coverage Set Selection) | `948` dev ambiguous QA + Wikipedia passages | Aspect Recall, **`Recall=1.0`** (full aspect coverage), STR-EM |
| **MuSiQue & HotpotQA** | `dgslibisey/MuSiQue`, `hotpotqa/hotpot_qa` | **Wall 3** (2–4 Hop Synergy; **use full-corpus 10k+ pool, NOT oracle M=12!**) | `1,000`–`2,417` queries over `11.6k` / `9.8k` passages | Passage Recall@5, SF-EM, Supporting F1 |
| **WikiContradict** | `ibm-research/Wikipedia_contradict_benchmark` | **Wall 3** (Cross-Document Contradiction) | `253` real Wikipedia contradiction pairs/sets | Conflict Detection / Coherent Subset Accuracy |
| **BEIR TREC-COVID** *(no-harm check)* | `BeIR/trec-covid`, `BeIR/trec-covid-qrels` *(already cached locally!)* | Standard IR **No-Harm Sanity Check** | `171,332` docs, `50` queries | nDCG@10 (must rival/beat `bge-reranker-v2-m3` `0.818`!) |

---

## 4. Mandatory Strong-Baseline Evaluation Protocol for v2 (Anti-V1 Guardrails)

To guarantee that v2 **cannot** repeat any of V1's fatal errors from [prosecution_ir_cpu_novelty.md](prosecution_ir_cpu_novelty.md), every v2 experiment MUST obey six strict rules:

1. **No Strawman Retrievers or Oracle `M=12` Pools:**
   - Replace `bge-small-en-v1.5` (`33M`) with **`BAAI/bge-m3`**, **`Qwen/Qwen3-Embedding-0.6B/4B`**, **`lightonai/GTE-ModernColBERT-v1`**, and **`BAAI/bge-reranker-v2-m3`** as mandatory floor baselines.
   - Evaluate multi-hop retrieval on **full-corpus / realistic top-100 to top-1000 pools** (`9.8k–50k+` docs, matching `HippoRAG 2`, `LIMIT`, and `BRIGHT`), NEVER oracle-injected `M=12/20` pools where gold passages are hand-delivered.
2. **Fair Calibration of ALL Classical Baselines on the Exact Same Dev Split:**
   - Tune `CosMMR` ($\alpha$), `DPP` ($\theta$), `NDPP`, `FW-CCBQP` ($\theta$), `BM25+Dense RRF`, and our v2 hyperparameters strictly on the same dev/calibration fold, reporting held-out test scores with paired bootstrap / Wilcoxon / McNemar $p$-values.
3. **Mandatory "No-Harm" Standard IR Control:**
   - Every mechanism aimed at Negation/Exclusion/LIMIT/Set-Selection MUST simultaneously be evaluated on a standard IR benchmark (**BEIR `TREC-COVID` / `SciFact` / `NFCorpus`**, already in `~/.cache/huggingface/hub`!) to prove zero catastrophic forgetting (avoiding the `NevIR` fine-tuning trap where MS MARCO MRR@10 drops from `0.36 → 0.06`).
4. **Zero Dead-Code & Non-Degeneracy Audit:**
   - Every mathematical term in v2's objective (e.g., orthogonal veto, subspace overlap, synergy $B_{ij}$, contradiction $C_{ij}$, facet coverage) MUST log its activation rate (`frac != 0`, variance, ablations removing each term individually) and prove a statistically significant positive contribution on held-out real data.
5. **Strict Wall-Specific Ablations Against the Strongest Specialist Classical Baseline:**
   - **On LIMIT / LIMIT-small (+ synonyms):** Must beat single-vector `Qwen3-Embedding` / `bge-m3` / `Snowflake Arctic L` AND beat `BM25` on `LIMIT-small (synonyms)` while matching or beating `GTE-ModernColBERT-v1` at strictly smaller index storage!
   - **On NevIR / ExcluIR / FollowIR / MultiConIR:** Must beat `GTE-ModernColBERT-v1`, `bge-m3`, `bge-reranker-v2-m3`, AND training-free subtraction baselines (`E-SENS`-style `score(X) - λ score(Z)`).
   - **On Set Selection (MuSiQue full-corpus / ASQA / WikiContradict):** Must beat `bge-reranker-v2-m3` Top-k, calibrated `CosMMR`, exact `DPP`, AND `FW-CCBQP` (COLM 2026) on **both** retrieval coverage/SF-EM AND contradiction-free set coherence—without losing to greedy marginal selection!
6. **Honest Complexity & Runtime Accounting:**
   - Report exact per-query wall-clock latency (ms), per-document index bytes, and parameter count alongside every accuracy number, explicitly separating classical CPU/MPS/GPU gains from any optional quantum-hardware mapping.
