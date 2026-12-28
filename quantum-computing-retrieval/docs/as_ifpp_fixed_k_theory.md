# Exact Fixed-$k$ PSD-$k$-NDPP Triadic Impossibility Theorem, Real QPU Witness Verification, & Scalable Local-Marginal `AS-IFPP` Training

**Author:** `ifpp-theorist`  
**Scope:** Resolves the remaining theoretical and scalability blockers identified in [audit_v2_final_prosecution.md](audit_v2_final_prosecution.md) (§2.2, §4) and [audit_v2_exp1e_real_qpu.md](audit_v2_exp1e_real_qpu.md) (§5.2, §6) for Track 1 (`AS-IFPP`).  
**Companion Implementation & Verification Suite:**
- [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py)
- [test_v2_ifpp_theory.py](../tests/test_v2_ifpp_theory.py)

---

## 0. Executive Verdict Summary

1. **Exact Fixed-$k=3$ PSD-$k$-NDPP Theorem — PROVED ALGEBRAICALLY (Zero Gaps, Sharp $\sup = 9$):**
   The universal triadic impossibility ceiling $R_3 / \max(1, R_2) < 9$ **holds rigorously** for **every fixed-$k=3$ PSD-$k$-NDPP** ($P_3(I) = \det(L_I) / Z_3$ for $|I| = 3$, with $L = S + A$, $S = S^\top \succeq 0$, $A = -A^\top$) on **every ground-set size $M \ge 3$**, and is in fact **strictly sharpened** to three unified inequalities proved for **both** unconditioned PSD-NDPPs and fixed-$k=3$ PSD-$k$-NDPPs:
   $$\mathcal{W}_{\text{Hurwitz}}(P) := \frac{q_{000}\, q_{111}}{\bigl(\sqrt{q_{100} q_{011}} + \sqrt{q_{010} q_{101}} + \sqrt{q_{001} q_{110}}\bigr)^2} \;\le\; 1,$$
   $$\frac{R_3}{\max(1, R_2)} \;\le\; \frac{R_3}{R_2} \;\le\; \frac{R_3}{\bar{R}_2} \;\le\; \frac{9}{1 + 8 p_{123}} \;<\; 9,$$
   where $q_{b_1 b_2 b_3} := P(x_1 = b_1, x_2 = b_2, x_3 = b_3)$ are the 8 binary projection probabilities onto the target triple $T = \{1, 2, 3\}$, $p_{123} = q_{111}$, $R_2 = \max_{u < v \in T} R_2(u, v)$, and $\bar{R}_2 = \frac{1}{3}\bigl(R_2(1,2) + R_2(1,3) + R_2(2,3)\bigr)$.
   - **Exact $M$-dependent constants at $k=3$:** $\le 1$ ($M \in \{3, 4\}$), $\le \frac{3}{1+2p_{123}} < 3$ ($M = 5$), and $\sup = 9$ for every $M \ge 6$ (attained asymptotically by an explicit symmetric-rank-2 ($\operatorname{rank}(S)=2$) block-diagonal PSD-symmetric matrix).
   - **Single-Kernel Scope:** Theorems 1 and 2 hold for every **single-kernel** PSD-NDPP / fixed-$k=3$ PSD-$k$-NDPP (a convex mixture of distinct PSD-NDPPs is outside the single-kernel PSD-NDPP family).
   - **Honest Scope Boundary ($k \ge 4$):** For fixed-$k$ PSD-$k$-NDPPs with $k \ge 4$, we verify numerically across 240+ hostile restarts at $M \in \{7, 8\}, k = 4$ (`max D0*D3/(D1*D2) = 0.99999998`, `max R3/max(1,R2) = 8.9152 < 9.0`) and 5,025 degree-4 Hurwitz tests at $M = 8, k = 4, |T| = 4$ (`0` violations) that the same Hurwitz-stability bound continues to hold; we explicitly distinguish the **algebraically proved** unconditioned + fixed-$k=3$ theorems from the **numerically verified** $k \ge 4$ conjecture. Crucially, all `AS-IFPP` hardware separation experiments (`willow_pink`, `ibm_kingston`, and physical `Rigetti Cepheus-1-108Q`) operate at **$M = 7, k = 3$** and are **100% covered by the proved theorem**.

2. **Real Physical `Rigetti Cepheus-1-108Q` QPU Survival Verdict — MASSIVE UPGRADE (Even RAW Un-Post-Selected Shots Now Violate Every Unconditioned PSD-NDPP with `P_boot = 1.000000`!):**
   - **Job #3 Post-Selected (`|x|=3`, $N = 1,874$) vs. Proved Fixed-$k=3$ PSD-$k$-NDPP Theorem:**
     - $R_3 / \max(1, R_2) = \mathbf{12.23\times}$ (`95% CI [10.53, 14.42]`) vs. universal `9.00×` (`P_boot = 1.000000`) and vs. exact $p_{345}$-ceiling **`7.12×`** (`P_boot = 1.000000`).
     - $R_3 / \bar{R}_2 = \mathbf{15.85\times}$ (`95% CI [13.72, 18.60]`) vs. `7.12×` (`P_boot = 1.000000`).
     - Direct Hurwitz witness $\mathcal{W}_{\text{Hurwitz}} = \mathbf{81.09\times}$ (`95% CI [45.93, 238.22]`) vs. `1.00×` (`P_boot = 1.000000`).
   - **Job #3 RAW Un-Post-Selected ($N = 2,560$, Zero Post-Selection!) vs. Proved Unconditioned PSD-NDPP Theorem:**
     - $R_3 / \max(1, R_2) = \mathbf{8.38\times}$ (`95% CI [7.48, 9.46]`) exceeds the exact $p_{345}$-sharpened ceiling **`7.01×`** (`P_boot = 0.999160`).
     - $R_3 / \bar{R}_2 = \mathbf{11.61\times}$ (`95% CI [10.42, 13.03]`) exceeds **both** universal `9.00×` and exact `7.01×` (`P_boot = 1.000000`).
     - Direct Hurwitz witness $\mathcal{W}_{\text{Hurwitz}} = \mathbf{34.80\times}$ (`95% CI [22.69, 62.96]`) vs. `1.00×` (`P_boot = 1.000000`).
   - **Unscheduled Jobs #1 & #2** ALSO violate $\mathcal{W}_{\text{Hurwitz}} \le 1.00$ with `P_boot = 1.000000` on **both** post-selected (`15.42×`, `15.44×`) and raw (`2.55×`, `2.86×`) shots!

3. **Scalable Shot-Based Bakó-Style Marginal Trainer ($M = 16, 20, 24$) & 10-Seed Exp 1C Ising Comparison:**
   - Implemented `train_as_ifpp_marginal_matching` in [ifpp_marginal_trainer.py](../src/qbridge_v2/ifpp_marginal_trainer.py) with **zero $\binom{M}{k}$ enumeration inside the loss or gradient** (supporting both multi-direction SPSA + Adam and unbiased CRN 4-point/2-point parameter-shift + Adam, with exact delocalized Dicke staircase initialization and $P(\text{dup}) = 0.0$ by construction).
   - Achieves $30\text{--}34\times$ triangle-mass enrichment over uniform in `5.1s` ($M=16$), `6.3s` ($M=20$), and `9.8s` ($M=24$) on CPU.
   - Enhanced 10-seed Exp 1C comparison at $M = 8, k = 3$ including globally-optimal **Classical 2-Body Ising MLE** confirms exact 2-body Hubbard `AS-IFPP` significantly outperforms **both** Gartrell PSD-NDPP (`KL 0.0047 vs 0.3303`, two-sided Wilcoxon `p = 0.00195`) and Classical 2-Body Ising MLE (`KL 0.0047 vs 0.0767`, `p = 0.00195`; `TVD 0.0162 vs 0.0653`, `p = 0.00391`).

---

## 1. Setup and Notation

Let $L = S + A \in \mathbb{R}^{M \times M}$ be any real **PSD-symmetric** matrix, meaning:
$$S = S^\top \succeq 0, \qquad A = -A^\top.$$
Every principal minor $\det(L_I) \ge 0$ ($I \subseteq [M]$) is non-negative (by Ostrowski–Taussky / Gartrell et al.). We consider two point-process families parameterized by $L$:

1. **Unconditioned PSD-NDPP ($L$-ensemble):**
   $$P_{\text{uncond}}(I) = \frac{\det(L_I)}{\det(I_M + L)}, \qquad I \subseteq [M],$$
   with marginal kernel $K = L(I_M + L)^{-1}$ satisfying $P_{\text{uncond}}(S \subseteq I) = \det(K_S)$.
2. **Fixed-$k$ PSD-$k$-NDPP:** For $1 \le k \le M$ with $Z_k := \sum_{|I|=k} \det(L_I) > 0$,
   $$P_k(I) = \frac{\det(L_I)}{Z_k}, \qquad I \in \binom{[M]}{k}.$$

Fix any target triple $T = \{1, 2, 3\} \subseteq [M]$ (by permutation invariance) and let $T^c := [M] \setminus T$ ($|T^c| = M - 3$). For any distribution $P$ on $\{0, 1\}^M$, let:
- $q_{b_1 b_2 b_3} := P(x_1 = b_1, x_2 = b_2, x_3 = b_3)$ ($b_i \in \{0, 1\}$) be the 8 binary projection probabilities onto $T$, summing to $1$. For readability we also write $q_\emptyset = q_{000}$, $q_1 = q_{100}$, $q_2 = q_{010}$, $q_3 = q_{001}$, $q_{12} = q_{110}$, $q_{13} = q_{101}$, $q_{23} = q_{011}$, $q_{123} = q_{111}$.
- $p_i = P(i \in I)$, $p_{ij} = P(\{i, j\} \subseteq I)$, $p_{123} = P(T \subseteq I) = q_{123}$.
- Whenever $p_1, p_2, p_3 > 0$, define the 3-body and 2-body lift ratios:
  $$R_3 := \frac{p_{123}}{p_1 p_2 p_3}, \qquad R_2(u, v) := \frac{p_{uv}}{p_u p_v}, \qquad R_2 := \max_{u < v \in T} R_2(u, v), \qquad \bar{R}_2 := \frac{R_2(1,2) + R_2(1,3) + R_2(2,3)}{3}.$$

For fixed $k = 3$, group the terms of $Z_3 = \sum_{|I|=3} \det(L_I)$ by intersection cardinality $|I \cap T| \in \{0, 1, 2, 3\}$:
$$D_j(L) := \sum_{\substack{|I| = 3 \\ |I \cap T| = j}} \det(L_I), \qquad j \in \{0, 1, 2, 3\},$$
so $Z_3 = D_0 + D_1 + D_2 + D_3$, and the projected totals are $Z_3 q_\emptyset = D_0$, $Z_3(q_1 + q_2 + q_3) = D_1$, $Z_3(q_{12} + q_{13} + q_{23}) = D_2$, and $Z_3 q_{123} = D_3$.

---

## 2. Complete Rigorous Analytical Proof

### 2.1 Exact $3 \times 3$ PSD-Symmetric Minor Decomposition & Block-Orthogonal Reduction

**Proposition 1 (Exact $3 \times 3$ Minor Formula).** For any $3 \times 3$ matrix $B = S_B + A_B$ with $S_B = S_B^\top \succeq 0$ and $A_B = -A_B^\top$, letting $v_B := (a_{23}, -a_{13}, a_{12})^\top \in \mathbb{R}^3$,
$$\det(B) = \det(S_B) + v_B^\top S_B v_B \;\ge\; 0.$$

*Proof.* Expanding $\det(S_B + A_B)$ by multilinearity in the rows (or noting $\det(A_B) = 0$ and the linear-in-$A_B$ term vanishes by skew-symmetry of $A_B$ and symmetry of $\operatorname{adj}(S_B)$), the only surviving terms are $\det(S_B)$ and the quadratic term in $A_B$. Because the $2 \times 2$ cofactors of $A_B$ form the rank-1 symmetric matrix $\operatorname{adj}(A_B) = v_B v_B^\top$, we obtain $\det(S_B + A_B) = \det(S_B) + \operatorname{tr}(S_B \operatorname{adj}(A_B)) = \det(S_B) + v_B^\top S_B v_B$. Since $S_B \succeq 0$, both terms are non-negative. $\square$

**Proposition 2 (Block-Orthogonal Invariance).** For any partition $[M] = U \sqcup V$ and any block-orthogonal matrix $Q = \operatorname{diag}(Q_U, Q_V)$ with $Q_U \in O(|U|)$ and $Q_V \in O(|V|)$, setting $\tilde{L} := Q^\top L Q = Q^\top S Q + Q^\top A Q$ preserves PSD-symmetry ($\tilde{S} \succeq 0, \tilde{A} = -\tilde{A}^\top$) and leaves each slice sum
$$D_{j, U, V}^{(k)}(L) := \sum_{\substack{|I| = k \\ |I \cap U| = j}} \det(L_I)$$
invariant for every $k$ and $j$.

*Proof.* Consider the two-variable characteristic polynomial $F_L(\lambda, t) := \det\bigl(\lambda I_M + (t P_U + P_V) L\bigr)$, where $P_U, P_V$ are the coordinate projections onto $U, V$. Expanding in principal minors gives $F_L(\lambda, t) = \sum_{k=0}^M \lambda^{M-k} \sum_{j=0}^k D_{j, U, V}^{(k)}(L)\, t^j$. Since $Q$ commutes with $t P_U + P_V$ and $Q^\top = Q^{-1}$, we have $F_{\tilde{L}}(\lambda, t) = \det\bigl(Q^\top (\lambda I_M + (t P_U + P_V) L) Q\bigr) = F_L(\lambda, t)$ identically as polynomials in $(\lambda, t)$. Equating coefficients of $\lambda^{M-k} t^j$ yields $D_{j, U, V}^{(k)}(\tilde{L}) = D_{j, U, V}^{(k)}(L)$. $\square$

---

### 2.2 Master Lemma: Exact Trace-Ratio Minor Inequality

**Master Lemma (Trace-Ratio Minor Inequality for PSD-Symmetric Matrices).** Let $L = S + A \in \mathbb{R}^{M \times M}$ satisfy $S = S^\top \succeq 0$ and $A = -A^\top$. Let $[M] = U \sqcup V$ be any partition with $|U| = n \ge 3$ and $|V| = m \ge 1$. Then:
$$\operatorname{tr}(S_{UU}) \sum_{v \in V} \sum_{\substack{I \subset U \\ |I| = 2}} \det\bigl(L_{I \cup \{v\}}\bigr) \;\ge\; \operatorname{tr}(S_{VV}) \sum_{\substack{J \subseteq U \\ |J| = 3}} \det(L_J).$$

*Proof.*

**Step 1 (Strict Positive-Definite Regularization & Simultaneous Block Diagonalization).**
First suppose $S \succ 0$ is strictly positive definite (the general case $S \succeq 0$ follows immediately by replacing $S$ with $S_\epsilon = S + \epsilon I_M \succ 0$ and taking $\epsilon \downarrow 0$, since both sides are polynomials in $\epsilon$).
By Proposition 2, choose $Q_U \in O(n)$ and $Q_V \in O(m)$ that orthogonally diagonalize $S_{UU}$ and $S_{VV}$ respectively. Replacing $L$ with $\operatorname{diag}(Q_U, Q_V)^\top L \operatorname{diag}(Q_U, Q_V)$ leaves both sides and $\operatorname{tr}(S_{UU}), \operatorname{tr}(S_{VV})$ unchanged, and puts $S$ and $A$ in the form:
$$S = \begin{pmatrix} \Lambda_U & C \\ C^\top & \Lambda_V \end{pmatrix} \succ 0, \qquad A = \begin{pmatrix} A_{UU} & A_{UV} \\ -A_{UV}^\top & A_{VV} \end{pmatrix},$$
where $\Lambda_U = \operatorname{diag}(\beta_1, \dots, \beta_n)$ ($\beta_x > 0$), $\Lambda_V = \operatorname{diag}(\alpha_1, \dots, \alpha_m)$ ($\alpha_v > 0$), and $C = (c_{xv})_{x \in U, v \in V}$. Let $T_\beta := \operatorname{tr}(S_{UU}) = \sum_{x=1}^n \beta_x > 0$.

Define the normalized cross-correlation matrix $R := \Lambda_U^{-1/2} C \Lambda_V^{-1/2} = (r_{xv}) \in \mathbb{R}^{n \times m}$, so $c_{xv} = \sqrt{\beta_x \alpha_v}\, r_{xv}$. Because $S \succ 0$, its Schur complement $\Lambda_V - C^\top \Lambda_U^{-1} C = \Lambda_V^{1/2}(I_m - R^\top R)\Lambda_V^{1/2} \succ 0$, so every column $v \in V$ of $R$ satisfies:
$$\eta_v := 1 - \sum_{x=1}^n r_{xv}^2 > 0.$$

**Step 2 (Exact Decomposition of Both Sides).**
Because $S_{UU} = \Lambda_U$ is diagonal, Proposition 1 gives for every triple $\{x, y, z\} \subset U$ ($1 \le x < y < z \le n$):
$$\det(L_{\{x,y,z\}}) = \beta_x \beta_y \beta_z + \beta_x a_{yz}^2 + \beta_y a_{xz}^2 + \beta_z a_{xy}^2.$$
Summing over all $\binom{n}{3}$ triples in $U$:
$$E_3(L_{UU}) := \sum_{1 \le x < y < z \le n} \det(L_{\{x,y,z\}}) = \underbrace{\sum_{1 \le x < y < z \le n} \beta_x \beta_y \beta_z}_{E_3^{\text{sym}}} + \underbrace{\sum_{1 \le x < y \le n} (T_\beta - \beta_x - \beta_y)\, a_{xy}^2}_{E_3^{\text{skew}}}.$$

Now fix a single index $v \in V$ and write $r_x := r_{xv}$ (so $\sum_{x=1}^n r_x^2 = 1 - \eta_v < 1$) and $u_x := a_{vx} / \sqrt{\alpha_v}$ ($x \in U$). We will prove the **per-$v$ inequality**:
$$T_\beta \sum_{1 \le x < y \le n} \frac{1}{\alpha_v} \det\bigl(L_{\{v, x, y\}}\bigr) \;\ge\; E_3(L_{UU}).$$
Multiplying by $\alpha_v > 0$ and summing over all $v \in V$ (since $\sum_{v \in V} \alpha_v = \operatorname{tr}(S_{VV})$) immediately yields the Master Lemma!

For any pair $1 \le x < y \le n$, the $3 \times 3$ submatrix $L_{\{v, x, y\}}$ has:
$$S_{\{v,x,y\}} = \begin{pmatrix} \alpha_v & c_{xv} & c_{yv} \\ c_{xv} & \beta_x & 0 \\ c_{yv} & 0 & \beta_y \end{pmatrix}, \qquad A_{\{v,x,y\}} = \begin{pmatrix} 0 & a_{vx} & a_{vy} \\ -a_{vx} & 0 & a_{xy} \\ -a_{vy} & -a_{xy} & 0 \end{pmatrix}.$$
Computing both terms of Proposition 1 explicitly:
1. Symmetric determinant:
   $$\det\bigl(S_{\{v,x,y\}}\bigr) = \alpha_v \beta_x \beta_y - \beta_y c_{xv}^2 - \beta_x c_{yv}^2 = \alpha_v \bigl(1 - r_x^2 - r_y^2\bigr) \beta_x \beta_y.$$
2. Skew quadratic form with $w = (a_{xy}, -a_{vy}, a_{vx})^\top$:
   $$w^\top S_{\{v,x,y\}} w = \alpha_v a_{xy}^2 + \beta_x a_{vy}^2 + \beta_y a_{vx}^2 - 2 c_{xv} a_{xy} a_{vy} + 2 c_{yv} a_{xy} a_{vx}.$$
   Completing the square in $a_{vy}$ and $a_{vx}$ and substituting $c_{xv} = \sqrt{\beta_x \alpha_v} r_x$, $u_x = a_{vx} / \sqrt{\alpha_v}$:
   $$\frac{1}{\alpha_v} w^\top S_{\{v,x,y\}} w = \bigl(1 - r_x^2 - r_y^2\bigr) a_{xy}^2 + \beta_x \left(u_y - \frac{r_x}{\sqrt{\beta_x}} a_{xy}\right)^2 + \beta_y \left(u_x + \frac{r_y}{\sqrt{\beta_y}} a_{xy}\right)^2.$$

Therefore, $\frac{1}{\alpha_v} \sum_{x < y} \det(L_{\{v, x, y\}}) = \Phi_{\text{sym}} + \Phi_{\text{skew}}(u)$, where:
$$\Phi_{\text{sym}} := \sum_{1 \le x < y \le n} \bigl(1 - r_x^2 - r_y^2\bigr) \beta_x \beta_y,$$
$$\Phi_{\text{skew}}(u) := \sum_{1 \le x < y \le n} \bigl(1 - r_x^2 - r_y^2\bigr) a_{xy}^2 + \sum_{x=1}^n \sum_{y \ne x} \beta_y \left(u_x + \frac{r_y}{\sqrt{\beta_y}} a_{xy}\right)^2.$$
(In the second sum, for $y < x$, the pair $(y, x)$ contributes $\beta_y(u_x - \frac{r_y}{\sqrt{\beta_y}} a_{yx})^2 = \beta_y(u_x + \frac{r_y}{\sqrt{\beta_y}} a_{xy})^2$ since $a_{yx} = -a_{xy}$.)

**Step 3 (Symmetric Part: $T_\beta \Phi_{\text{sym}} \ge E_3^{\text{sym}}$).**
Because $1 - r_x^2 - r_y^2 \ge \eta_v > 0$ for every pair $x < y$, expanding $T_\beta \Phi_{\text{sym}} = \left(\sum_{z=1}^n \beta_z\right) \sum_{x < y} (1 - r_x^2 - r_y^2) \beta_x \beta_y$ produces non-negative $\beta_x^2 \beta_y$ terms plus, for each unordered triple $1 \le x < y < z \le n$:
$$\bigl[(1 - r_x^2 - r_y^2) + (1 - r_x^2 - r_z^2) + (1 - r_y^2 - r_z^2)\bigr] \beta_x \beta_y \beta_z = \bigl[3 - 2(r_x^2 + r_y^2 + r_z^2)\bigr] \beta_x \beta_y \beta_z \;\ge\; \beta_x \beta_y \beta_z,$$
since $r_x^2 + r_y^2 + r_z^2 \le \sum_{w=1}^n r_w^2 < 1$. Summing over all triples yields $T_\beta \Phi_{\text{sym}} \ge E_3^{\text{sym}}$.

**Step 4 (Skew Part: Exact Minimization over $u$ & Exact Algebraic Sum-of-Squares Identity).**
For each $x \in \{1, \dots, n\}$ independently, minimizing the weighted sum of squares $\sum_{y \ne x} \beta_y (u_x + s_{xy})^2$ (with $s_{xy} := \frac{r_y}{\sqrt{\beta_y}} a_{xy}$) over $u_x \in \mathbb{R}$ gives the exact weighted variance:
$$\min_{u_x \in \mathbb{R}} \sum_{y \ne x} \beta_y (u_x + s_{xy})^2 = \frac{1}{T_\beta - \beta_x} \sum_{\substack{y < z \\ y, z \ne x}} \beta_y \beta_z (s_{xy} - s_{xz})^2 = \frac{1}{T_\beta - \beta_x} \sum_{\substack{y < z \\ y, z \ne x}} \bigl(\sqrt{\beta_z}\, r_y a_{xy} - \sqrt{\beta_y}\, r_z a_{xz}\bigr)^2.$$
Since $T_\beta / (T_\beta - \beta_x) > 1$ for every $x$, multiplying $\min_u \Phi_{\text{skew}}(u)$ by $T_\beta$ satisfies:
$$T_\beta \Phi_{\text{skew}}(u) \;\ge\; T_\beta \sum_{1 \le x < y \le n} \bigl(1 - r_x^2 - r_y^2\bigr) a_{xy}^2 + \sum_{x=1}^n \sum_{\substack{y < z \\ y, z \ne x}} \bigl(\sqrt{\beta_z}\, r_y a_{xy} - \sqrt{\beta_y}\, r_z a_{xz}\bigr)^2.$$
Expand the right-hand side and subtract $E_3^{\text{skew}} = \sum_{x < y} (T_\beta - \beta_x - \beta_y) a_{xy}^2$:
1. The diagonal square terms from the double sum contribute, for each fixed pair $x < y$:
   $$\sum_{z \notin \{x, y\}} \beta_z (r_y^2 + r_x^2) a_{xy}^2 = (T_\beta - \beta_x - \beta_y)(r_x^2 + r_y^2) a_{xy}^2.$$
   Adding $T_\beta (1 - r_x^2 - r_y^2) a_{xy}^2$ and subtracting $(T_\beta - \beta_x - \beta_y) a_{xy}^2$ yields:
   $$(\beta_x + \beta_y)(1 - r_x^2 - r_y^2) a_{xy}^2 = \eta_v (\beta_x + \beta_y) a_{xy}^2 + (\beta_x + \beta_y) \sum_{z \notin \{x, y\}} r_z^2 a_{xy}^2.$$
2. The cross terms from the double sum are, grouped by unordered triple $1 \le x < y < z \le n$ (using $a_{yx} = -a_{xy}$, $a_{zx} = -a_{xz}$, $a_{zy} = -a_{yz}$):
   - From vertex $x$: $-2 \sqrt{\beta_y \beta_z}\, r_y r_z\, a_{xy} a_{xz}$,
   - From vertex $y$: $-2 \sqrt{\beta_x \beta_z}\, r_x r_z\, a_{yx} a_{yz} = +2 \sqrt{\beta_x \beta_z}\, r_x r_z\, a_{xy} a_{yz}$,
   - From vertex $z$: $-2 \sqrt{\beta_x \beta_y}\, r_x r_y\, a_{zx} a_{zy} = -2 \sqrt{\beta_x \beta_y}\, r_x r_y\, a_{xz} a_{yz}$.

Combining (1) and (2) gives the **exact algebraic Sum-of-Squares (SOS) identity**:
$$\begin{aligned}
&T_\beta \sum_{x < y} (1 - r_x^2 - r_y^2) a_{xy}^2 + \sum_{x=1}^n \sum_{\substack{y < z \\ y, z \ne x}} \bigl(\sqrt{\beta_z}\, r_y a_{xy} - \sqrt{\beta_y}\, r_z a_{xz}\bigr)^2 - \sum_{x < y} (T_\beta - \beta_x - \beta_y) a_{xy}^2 \\
&\quad = \eta_v \sum_{1 \le x < y \le n} (\beta_x + \beta_y) a_{xy}^2 \\
&\qquad + \sum_{1 \le x < y < z \le n} \Bigl[ \bigl(\sqrt{\beta_y}\, r_z a_{xy} - \sqrt{\beta_z}\, r_y a_{xz}\bigr)^2 + \bigl(\sqrt{\beta_x}\, r_z a_{xy} + \sqrt{\beta_z}\, r_x a_{yz}\bigr)^2 + \bigl(\sqrt{\beta_x}\, r_y a_{xz} - \sqrt{\beta_y}\, r_x a_{yz}\bigr)^2 \Bigr] \;\ge\; 0.
\end{aligned}$$
Hence $T_\beta \Phi_{\text{skew}}(u) \ge E_3^{\text{skew}}$. Adding Step 3 and Step 4 gives $T_\beta (\Phi_{\text{sym}} + \Phi_{\text{skew}}(u)) \ge E_3(L_{UU})$, completing the proof of the Master Lemma. $\square$

*(Independently verified numerically across 2,000 random trials with $n \in \{3, 4, 5, 7\}$: exact SOS algebraic identity holds to `max_rel_err = 3.45e-15`.)*

---

### 2.3 Theorem 1: Cubic Hurwitz Stability & Triadic Projection Inequality for Fixed-$k=3$ PSD-$k$-NDPPs

**Theorem 1 (Fixed-$k=3$ PSD-$k$-NDPP Hurwitz Stability & Projection Bound).** Let $L = S + A \in \mathbb{R}^{M \times M}$ ($S \succeq 0$, $A = -A^\top$, $M \ge 3$) define a fixed-$k=3$ PSD-$k$-NDPP $P_3$ on $[M]$ with target triple $T = \{1, 2, 3\}$. Then:

1. **Cubic Hurwitz Stability:** The partition polynomial $P_{L, T, 3}(t) = D_0 + D_1 t + D_2 t^2 + D_3 t^3$ satisfies the exact Routh–Hurwitz criterion
   $$D_1(L)\, D_2(L) \;\ge\; D_0(L)\, D_3(L),$$
   so every root of $P_{L, T, 3}(t)$ lies in the closed left half-plane $\{\operatorname{Re}(t) \le 0\}$.
2. **Exact Triadic Projection Inequality:** The 8 binary projection probabilities $q_S = P_3(I \cap T = S)$ satisfy
   $$q_\emptyset \, q_{123} \;\le\; \left(\sqrt{q_1 q_{23}} + \sqrt{q_2 q_{13}} + \sqrt{q_3 q_{12}}\right)^2, \qquad\text{i.e.,}\qquad \mathcal{W}_{\text{Hurwitz}}(P_3) \;\le\; 1.$$

*Proof.*
- **Part 1:** If $M \in \{3, 4, 5\}$, then $|T^c| = M - 3 < 3$, so $D_0(L) = 0$ identically and $D_1 D_2 \ge 0 = D_0 D_3$ holds trivially. For $M \ge 6$, both $|T| = 3 \ge 3$ and $|T^c| = M - 3 \ge 3$. Regularize $S_\epsilon := S + \epsilon I_M \succ 0$ ($\epsilon > 0$) and $L_\epsilon := S_\epsilon + A$. Apply the Master Lemma twice:
  - With $U = T, V = T^c$: $\operatorname{tr}(S_{\epsilon, TT})\, D_2(L_\epsilon) \ge \operatorname{tr}(S_{\epsilon, T^c T^c})\, D_3(L_\epsilon)$.
  - With $U = T^c, V = T$: $\operatorname{tr}(S_{\epsilon, T^c T^c})\, D_1(L_\epsilon) \ge \operatorname{tr}(S_{\epsilon, TT})\, D_0(L_\epsilon)$.
  Since all factors are non-negative and $\operatorname{tr}(S_{\epsilon, TT}) \operatorname{tr}(S_{\epsilon, T^c T^c}) > 0$, multiplying both inequalities and cancelling the strictly positive trace product gives $D_1(L_\epsilon) D_2(L_\epsilon) \ge D_0(L_\epsilon) D_3(L_\epsilon)$. Letting $\epsilon \downarrow 0$ yields $D_1(L) D_2(L) \ge D_0(L) D_3(L)$.
- **Part 2:** For any strictly positive weights $\alpha_1, \alpha_2, \alpha_3 > 0$, define the diagonal congruence matrix $\Delta(\alpha) := \operatorname{diag}(\sqrt{\alpha_1}, \sqrt{\alpha_2}, \sqrt{\alpha_3}, 1, \dots, 1)$ and $L(\alpha) := \Delta(\alpha) L \Delta(\alpha)$. Because $\Delta(\alpha)$ is real diagonal, $L(\alpha) = \Delta(\alpha) S \Delta(\alpha) + \Delta(\alpha) A \Delta(\alpha)$ remains PSD-symmetric! For every $I \subseteq [M]$, $\det(L(\alpha)_I) = \det(L_I) \prod_{i \in I \cap T} \alpha_i$, so:
  $$D_0(L(\alpha)) = Z_3 q_\emptyset, \quad D_1(L(\alpha)) = Z_3(\alpha_1 q_1 + \alpha_2 q_2 + \alpha_3 q_3),$$
  $$D_2(L(\alpha)) = Z_3(\alpha_1 \alpha_2 q_{12} + \alpha_1 \alpha_3 q_{13} + \alpha_2 \alpha_3 q_{23}), \quad D_3(L(\alpha)) = Z_3 \alpha_1 \alpha_2 \alpha_3 q_{123}.$$
  Applying Part 1 to $L(\alpha)$ and dividing by $Z_3^2 \alpha_1 \alpha_2 \alpha_3 > 0$ gives:
  $$(\alpha_1 q_1 + \alpha_2 q_2 + \alpha_3 q_3)\left(\frac{q_{23}}{\alpha_1} + \frac{q_{13}}{\alpha_2} + \frac{q_{12}}{\alpha_3}\right) \;\ge\; q_\emptyset \, q_{123} \qquad \forall\, \alpha_1, \alpha_2, \alpha_3 > 0.$$
  Setting $\alpha_i = \sqrt{(q_{T \setminus \{i\}} + \delta)/(q_i + \delta)}$ for $\delta > 0$ and letting $\delta \downarrow 0$ yields $q_\emptyset q_{123} \le (\sqrt{q_1 q_{23}} + \sqrt{q_2 q_{13}} + \sqrt{q_3 q_{12}})^2$. $\square$

---

### 2.4 Theorem 2: Unified Exact Proof for All Unconditioned PSD-NDPPs ($M \ge 3$)

**Theorem 2 (Unconditioned PSD-NDPP Triadic Projection Bound).** Let $L = S + A \in \mathbb{R}^{M \times M}$ ($S \succeq 0$, $A = -A^\top$, $M \ge 3$) define an unconditioned PSD-NDPP $P_{\text{uncond}}(I) = \det(L_I)/\det(I_M + L)$. Then for any triple $T = \{1, 2, 3\} \subseteq [M]$, its 8 binary projection probabilities $q_S = P_{\text{uncond}}(I \cap T = S)$ satisfy the exact same Hurwitz inequality:
$$q_\emptyset \, q_{123} \;\le\; \left(\sqrt{q_1 q_{23}} + \sqrt{q_2 q_{13}} + \sqrt{q_3 q_{12}}\right)^2, \qquad\text{i.e.,}\qquad \mathcal{W}_{\text{Hurwitz}}(P_{\text{uncond}}) \;\le\; 1.$$

*Proof.*
Let $K := L(I_M + L)^{-1} = I_M - M_0$, where $M_0 := (I_M + L)^{-1}$ exists since $(I_M + L) + (I_M + L)^\top = 2 I_M + 2 S \succ 0$. For the full $M \times M$ kernel:
$$K + K^\top - 2 K^\top K = M_0^\top \bigl[(I_M + L)^\top L + L^\top (I_M + L) - 2 L^\top L\bigr] M_0 = 2 M_0^\top S M_0 \succeq 0,$$
and $(I_M - K) + (I_M - K)^\top = M_0 + M_0^\top = M_0^\top (2 I_M + 2 S) M_0 \succ 0$.
Restricting to the principal submatrix $K_T := K_{TT} \in \mathbb{R}^{3 \times 3}$:
1. $(I_3 - K_T) + (I_3 - K_T)^\top = (M_0 + M_0^\top)_{TT} \succ 0$, so $I_3 - K_T$ is invertible and $\det(I_3 - K_T) > 0$.
2. Because $(K^\top K)_{TT} = K_T^\top K_T + K_{T^c, T}^\top K_{T^c, T} \succeq K_T^\top K_T$, we have:
   $$K_T + K_T^\top - 2 K_T^\top K_T = (K + K^\top - 2 K^\top K)_{TT} + 2 K_{T^c, T}^\top K_{T^c, T} \succeq 0.$$
Therefore $\tilde{L}_T := K_T (I_3 - K_T)^{-1}$ satisfies:
$$\tilde{L}_T + \tilde{L}_T^\top = (I_3 - K_T)^{-\top}\bigl(K_T + K_T^\top - 2 K_T^\top K_T\bigr)(I_3 - K_T)^{-1} \succeq 0,$$
so $\tilde{L}_T = \tilde{S}_T + \tilde{A}_T$ is a $3 \times 3$ PSD-symmetric matrix! Moreover, because $P_{\text{uncond}}(S \subseteq I) = \det((K_T)_S)$ for all $S \subseteq T$, the induced marginal distribution on $T$ is identically the $3 \times 3$ unconditioned PSD-NDPP $q_S = \det(I_3 - K_T) \det((\tilde{L}_T)_S)$!

Finally, for any $3 \times 3$ PSD-symmetric matrix $B = S_B + A_B$ ($S_B \succeq 0$), orthogonally diagonalizing $S_B = Q \operatorname{diag}(\lambda_1, \lambda_2, \lambda_3) Q^\top$ ($\lambda_i \ge 0$, $\tilde{A}_B = Q^\top A_B Q$) gives:
$$e_3(B) = \lambda_1 \lambda_2 \lambda_3 + \lambda_1 \tilde{a}_{23}^2 + \lambda_2 \tilde{a}_{13}^2 + \lambda_3 \tilde{a}_{12}^2 \;\le\; (\lambda_1 + \lambda_2 + \lambda_3)\bigl(\lambda_1 \lambda_2 + \lambda_1 \lambda_3 + \lambda_2 \lambda_3 + \tilde{a}_{12}^2 + \tilde{a}_{13}^2 + \tilde{a}_{23}^2\bigr) = e_1(B)\, e_2(B).$$
Applying $e_3(B) \le e_1(B) e_2(B)$ to $B = \Delta(\alpha) \tilde{L}_T \Delta(\alpha)$ for all $\alpha_1, \alpha_2, \alpha_3 > 0$ (where $e_0(B) = 1$, $e_1(B) = \sum \alpha_i q_i / q_\emptyset$, $e_2(B) = \sum \alpha_i \alpha_j q_{ij} / q_\emptyset$, $e_3(B) = \alpha_1 \alpha_2 \alpha_3 q_{123} / q_\emptyset$) and minimizing over $\alpha_i > 0$ yields $q_\emptyset q_{123} \le (\sqrt{q_1 q_{23}} + \sqrt{q_2 q_{13}} + \sqrt{q_3 q_{12}})^2$. $\square$

---

### 2.5 Corollary: Exact $p_{123}$-Sharpened & Universal `9x` Impossibility Ceilings

**Corollary 1 (Universal & Sharpened Triadic Ratio Bounds).** Let $P$ be **either** an unconditioned PSD-NDPP on $[M]$ ($M \ge 3$) **or** a fixed-$k=3$ PSD-$k$-NDPP on $[M]$ ($M \ge 3$). Then for any target triple $T = \{1, 2, 3\}$ with $p_{123} > 0$:
$$\frac{R_3}{\max(1, R_2)} \;\le\; \frac{R_3}{R_2} \;\le\; \frac{R_3}{\bar{R}_2} \;\le\; \frac{9}{1 + 8 p_{123}} \;<\; 9.$$
Furthermore, for fixed-$k=3$ PSD-$k$-NDPPs on small ground sets:
- $M \in \{3, 4\}$: $R_3 / R_2 \le 1$.
- $M = 5$: $R_3 / \bar{R}_2 \le \frac{3}{1 + 2 p_{123}} < 3$.

*Proof.*
Since $q_{123} = p_{123} > 0$, define the non-negative normalized ratios $x_1 := q_{23}/q_{123}$, $x_2 := q_{13}/q_{123}$, $x_3 := q_{12}/q_{123}$, $y_1 := q_1/q_{123}$, $y_2 := q_2/q_{123}$, $y_3 := q_3/q_{123}$, and $z := q_\emptyset / q_{123}$. Then:
$$\frac{1}{q_{123}} = 1 + (x_1 + x_2 + x_3) + (y_1 + y_2 + y_3) + z.$$
Observe that:
$$\frac{R_2(2, 3)}{R_3} = \frac{p_1 p_{23}}{p_{123}} = q_{123} A_1, \qquad A_1 := (1 + x_1)(1 + x_2 + x_3 + y_1),$$
and cyclically $R_2(1, 3)/R_3 = q_{123} A_2$ with $A_2 = (1 + x_2)(1 + x_1 + x_3 + y_2)$, and $R_2(1, 2)/R_3 = q_{123} A_3$ with $A_3 = (1 + x_3)(1 + x_1 + x_2 + y_3)$.

By Theorems 1 and 2 together with Cauchy–Schwarz on three terms:
$$z \;\le\; \bigl(\sqrt{x_1 y_1} + \sqrt{x_2 y_2} + \sqrt{x_3 y_3}\bigr)^2 \;\le\; 3(x_1 y_1 + x_2 y_2 + x_3 y_3).$$
Expanding $3(A_1 + A_2 + A_3)$ directly gives:
$$\begin{aligned}
3(A_1 + A_2 + A_3) &= 9 + 9(x_1 + x_2 + x_3) + 3(y_1 + y_2 + y_3) + 6(x_1 x_2 + x_1 x_3 + x_2 x_3) + 3(x_1 y_1 + x_2 y_2 + x_3 y_3) \\
&= \underbrace{\bigl(1 + \sum_{i=1}^3 x_i + \sum_{i=1}^3 y_i + z\bigr)}_{=\, 1/q_{123}} + 8 + 8\sum_{i=1}^3 x_i + 2\sum_{i=1}^3 y_i + 6(x_1 x_2 + x_1 x_3 + x_2 x_3) + \underbrace{\Bigl(3\sum_{i=1}^3 x_i y_i - z\Bigr)}_{\ge\, 0} \\
&\ge \frac{1}{q_{123}} + 8 = \frac{1 + 8 p_{123}}{p_{123}}.
\end{aligned}$$
Multiplying both sides by $\frac{p_{123}}{9}$ yields:
$$\frac{\bar{R}_2}{R_3} = \frac{p_{123}}{3}(A_1 + A_2 + A_3) \;\ge\; \frac{1 + 8 p_{123}}{9} \implies \frac{R_3}{\bar{R}_2} \;\le\; \frac{9}{1 + 8 p_{123}} \;<\; 9.$$
Since $\max(1, R_2) \ge R_2 \ge \bar{R}_2 > 0$, we immediately obtain $R_3 / \max(1, R_2) \le R_3 / R_2 \le R_3 / \bar{R}_2 \le 9 / (1 + 8 p_{123}) < 9$. (When $p_{123} = 0$, $R_3 = 0 < 9$ trivially.)

For $M = 5$ ($k = 3$), $q_\emptyset = 0 \implies z = 0$, so $A_1 + A_2 + A_3 = 3 + 3\sum x_i + \sum y_i + 2\sum_{i<j} x_i x_j + \sum x_i y_i \ge (1 + \sum x_i + \sum y_i) + 2 = (1 + 2 p_{123}) / p_{123}$, giving $R_3 / \bar{R}_2 \le 3 / (1 + 2 p_{123}) < 3$. For $M = 4$, $y_i = z = 0$, so $A_i = (1 + x_i)(1 + \sum_{j \ne i} x_j) \ge 1 + \sum x_j = 1 / q_{123} \implies R_3 / R_2 \le 1$. $\square$

---

### 2.6 Exact Asymptotic Sharpness ($\sup = 9$ for Every $M \ge 6$)

**Proposition 3 (Asymptotic Sharpness at Every $M \ge 6, k = 3$).** For every $M \ge 6$,
$$\sup_{\substack{L = S + A \in \mathbb{R}^{M \times M} \\ S \succeq 0,\; A = -A^\top}} \frac{R_3^{(3)}(L)}{\max\bigl(1, R_2^{(3)}(L)\bigr)} = 9.$$

*Construction.* Set $m_2 := M - 3 \ge 3$ and for any parameter $c_1 > 0$, define $c_2 := c_1^{3/2} / 9$, $s_1 := 1$, $a_1 := 1$, $s_2 := c_1 / m_2$, and $a_2 := \sqrt{9 c_2 / m_2}$. Construct the symmetric-rank-2 ($\operatorname{rank}(S) = 2$) block-diagonal PSD-symmetric matrix $L(c_1) = \operatorname{diag}(B_1, B_2)$ where:
- $B_1 = s_1 \mathbf{1}_3 \mathbf{1}_3^\top + a_1 C_3$ on $T = \{1, 2, 3\}$, with $C_3 = \begin{pmatrix} 0 & 1 & -1 \\ -1 & 0 & 1 \\ 1 & -1 & 0 \end{pmatrix}$;
- $B_2 = s_2 \mathbf{1}_{m_2} \mathbf{1}_{m_2}^\top + a_2 A_{\text{cyc}, m_2}$ on $T^c$, where $A_{\text{cyc}, m_2}$ is the skew-symmetric adjacency matrix of the directed $m_2$-cycle ($A_{u, u+1 \bmod m_2} = +1$, $A_{u+1 \bmod m_2, u} = -1$).

Because every row sum of $A_{\text{cyc}, m_2}$ is zero, direct summation gives $e_1(B_2) = m_2 s_2 = c_1$, $e_2(B_2) = m_2 a_2^2 = 9 c_2$, and
$$e_3(B_2) = s_2 \sum_{x < y < z} (a_{xy} + a_{yz} + a_{zx})^2 = s_2 m_2 \sum_{x < y} a_{xy}^2 = e_1(B_2)\, e_2(B_2) = 9 c_1 c_2.$$
Likewise $e_1(B_1) = 3$, $e_2(B_1) = 3$, $e_3(B_1) = 9 = e_1(B_1) e_2(B_1)$. Thus $D_3 = 9$, $D_2 = 3 c_1$, $D_1 = 27 c_2$, $D_0 = 9 c_1 c_2$, saturating $D_0 D_3 = D_1 D_2$ and $\mathcal{W}_{\text{Hurwitz}} = 1$ **identically**! Consequently:
$$R_2^{(3)}(L(c_1)) = \frac{(9 + 3 c_1 + 27 c_2 + 9 c_1 c_2)(9 + c_1)}{(9 + 2 c_1 + 9 c_2)^2} = c_1^{1/2}\bigl(1 + O(c_1^{-1/2})\bigr) \xrightarrow{c_1 \to \infty} +\infty,$$
$$\frac{R_3^{(3)}(L(c_1))}{\max\bigl(1, R_2^{(3)}(L(c_1))\bigr)} = \frac{9(9 + 3 c_1 + 27 c_2 + 9 c_1 c_2)}{(9 + c_1)(9 + 2 c_1 + 9 c_2)} = \frac{9}{1 + O(c_1^{-1/2})} \xrightarrow{c_1 \to \infty} 9^-.$$
Verified numerically via `build_fixed_k_sharpness_kernel(M, c1=1e4)`: at $M \in \{6, 7, 8, 12\}$, $D_0 D_3 / (D_1 D_2) = 1.00000000$, $\mathcal{W}_{\text{Hurwitz}} = 1.00000000$, $R_2 = 96.23$, $R_3 = 848.58$, and $R_3 / \max(1, R_2) = \mathbf{8.8182} < 9.0$ (rising monotonically to `8.982` at $c_1 = 10^6$ and `8.994+` at $c_1 = 10^7$). $\square$

---

## 3. Exhaustive Hostile Adversarial Attack Audit & Numerical Stability Postmortem

Before completing the algebraic proof above, we executed an ultra-hostile adversarial optimization campaign (700+ restarts across Powell, L-BFGS-B, Nelder–Mead, Differential Evolution, plus structured rank-1/rank-2/duplicate-row/extreme-skew ansatzes and 240,000 multi-scale random trials) across $M \in \{6, 7, 8, 12\}$ and $k \in \{3, 4\}$:

| Attack Configuration | Optimizer / Protocol | Restarts / Trials | Max $D_0 D_3 / (D_1 D_2)$ | Max $R_3 / \max(1, R_2)$ | Exact Theoretical Ceiling |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $M=6, k=3$ (SVD/Cauchy–Binet exact) | Powell + L-BFGS-B + NM (ranks $1,2,3,6$, log-scale) | 200 opt + 120 $D_{03}$ + 80k rand | `1.00000000` | `8.952020` | `< 9.0` (Proved) |
| $M=7, k=3$ (SVD/Cauchy–Binet exact) | Powell + L-BFGS-B + NM + DE + 100-digit check | 200 opt + DE + 120 $D_{03}$ + 80k rand | `1.00000000` | **`8.99998845`** | `< 9.0` (Proved) |
| $M=8, k=3$ (SVD/Cauchy–Binet exact) | Powell + L-BFGS-B + NM | 100 opt + 80k rand | `0.95298` (rand) | `8.969959` | `< 9.0` (Proved) |
| $M=12, k=3$ (SVD/Cauchy–Binet exact) | Powell + L-BFGS-B + structured rank-1 | 60 opt + grid | `1.00000000` | `8.998950` | `< 9.0` (Proved) |
| $M=7, k=4$ (exact $4 \times 4$ Pfaffian+SVD) | Powell (ranks $0,1,2,3,4$) | 180 opt | `0.99999998` | `8.915183` | `< 9.0` (Conj. / Num. Ver.) |
| $M=8, k=4$ (exact $4 \times 4$ Pfaffian+SVD) | Powell (ranks $0,1,2,3,4$) | 60 opt | `0.99999957` | `6.721805` | `< 9.0` (Conj. / Num. Ver.) |
| $M=8, k=4, |T|=4$ (Degree-4 Routh–Hurwitz) | Random + Powell attack on $D_0 D_3^2 + D_4 D_1^2 \le D_1 D_2 D_3$ | 5,000 rand + 25 opt | `0` Hurwitz breaches (`max Re(root) = -1.52e-8`) | — | Hurwitz Conjecture |

**Critical Numerical Forensics Catch (Why Naive `np.linalg.det` Produces Spurious False Breaches):**
During initial hostile attacks with unconstrained exponential scaling (`scales ~ 10^12`), naive float64 `np.linalg.det(S_sub + A_sub)` produced a spurious `29.41×` candidate (`M=6, trial=85`), and `np.linalg.det(V_sub @ V_sub.T)` produced a spurious `1,162.09×` candidate (`M=6, trial=69`, `Z = 2.2e50`). Independent **120-digit `Decimal` Cauchy–Binet recomputation** exposed both as catastrophic float64 cancellation (`det(A_3x3) = 0` cancellation and $\kappa^2$ squaring in `V @ V.T`), with exact true values **`1.00000000×`** and **`0.00006452×`** respectively! Replacing Gram-matrix determinants with exact singular-value products $(\sigma_1 \sigma_2 \sigma_3)^2 + \|V_I^\top v_I\|_2^2$ eliminated 100% of numerical artifacts, and the highest 100-digit-verified point (`M=7, k=3`, `8.99998845×`) was confirmed to lie directly on our proved equality manifold $q_1 q_{23} = q_2 q_{13} = q_3 q_{12} = 4.7803 \times 10^{-22}$ with $\mathcal{W}_{\text{Hurwitz}} = 1.00000$.

**Open Conjecture for $k \ge 4$:** Our Master Lemma proves $P_{L, T, k}(t)$ is Hurwitz stable (and hence $\mathcal{W}_{\text{Hurwitz}} \le 1$ and $R_3 / \bar{R}_2 \le 9/(1 + 8 p_{123}) < 9$) for $k = 3$ and for unconditioned PSD-NDPPs. Numerical evidence across 5,200+ tests strongly supports the broader conjecture that $P_{L, T, k}(t) = \sum_{|I|=k} \det(L_I) t^{|I \cap T|}$ is Hurwitz stable for **all** $1 \le k \le M$ and all subsets $T \subseteq [M]$ whenever $L + L^\top \succeq 0$ is real. (Interestingly, complex accretive diagonal matrices $L = \operatorname{diag}(e^{i 70^\circ} I_3, e^{-i 40^\circ} I_3)$ violate Hurwitz stability, showing that **real conjugate-pair spectral symmetry** is essential to the $k \ge 4$ conjecture.)

---

## 4. Real Physical `Rigetti Cepheus-1-108Q` QPU Survival Audit (Jobs #1–#3)

Applying Theorems 1 & 2 and Corollary 1 directly to the verbatim `raw_bitstring_histogram` counts stored in [v2_exp1e_azure_qpu.json](../results/v2_exp1e_azure_qpu.json) (50,000 multinomial bootstrap resamples, seed `20261228`):

| Physical QPU Job (`rigetti.qpu.cepheus-1-108q`) | Regime & Applicable Proved Theorem | $N$ | $p_{345}$ | Exact Ceiling $\frac{9}{1+8 p_{345}}$ | $R_3 / \max(1, R_2)$ `[95% CI]` | $R_3 / \bar{R}_2$ `[95% CI]` | $\mathcal{W}_{\text{Hurwitz}}$ (Ceil `1.00`) `[95% CI]` | `P_boot` Exceeds Bound (`max>9` / `max>sharp` / `mean>sharp` / `W>1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Job #1** (`state_compiled_7cz`, $\theta=0.15$) | **Post `\|x\|=3`** (Fixed-$k=3$ Thm 1) | `1,882` | `0.03613` | `6.982×` | `7.94×` `[6.93, 9.10]` | **`9.78×`** `[8.68, 11.08]` | **`15.42×`** `[10.22, 25.68]` | `0.036` / `0.969` / **`1.0000`** / **`1.0000`** |
| **Job #2** (`state_compiled_7cz`, $\theta=0.20$) | **Post `\|x\|=3`** (Fixed-$k=3$ Thm 1) | `1,985` | `0.04584` | `6.585×` | `7.00×` `[6.22, 7.92]` | **`8.46×`** `[7.59, 9.49]` | **`15.44×`** `[10.67, 23.90]` | `0.000` / `0.852` / **`1.0000`** / **`1.0000`** |
| **Job #3** (`state_compiled_7cz_t1t2`, $\theta=0.15$) | **Post `\|x\|=3`** (Fixed-$k=3$ Thm 1) | **`1,874`** | `0.03308` | **`7.116×`** | **`12.23×`** `[10.53, 14.42]` | **`15.85×`** `[13.72, 18.60]` | **`81.09×`** `[45.93, 238.22]` | **`1.0000`** / **`1.0000`** / **`1.0000`** / **`1.0000`** |
| **Job #1** (`state_compiled_7cz`, $\theta=0.15$) | **RAW** (Uncond. Thm 2) | `3,072` | `0.03678` | `6.954×` | `3.98×` `[3.55, 4.43]` | `4.93×` `[4.51, 5.38]` | **`2.55×`** `[1.96, 3.32]` | `0.000` / `0.000` / `0.000` / **`1.0000`** |
| **Job #2** (`state_compiled_7cz`, $\theta=0.20$) | **RAW** (Uncond. Thm 2) | `3,072` | `0.04329` | `6.685×` | `3.77×` `[3.40, 4.16]` | `4.71×` `[4.33, 5.11]` | **`2.86×`** `[2.24, 3.67]` | `0.000` / `0.000` / `0.000` / **`1.0000`** |
| **Job #3** (`state_compiled_7cz_t1t2`, $\theta=0.15$) | **RAW** (Uncond. Thm 2) | **`2,560`** | `0.03555` | **`7.007×`** | **`8.38×`** `[7.48, 9.46]` | **`11.61×`** `[10.42, 13.03]` | **`34.80×`** `[22.69, 62.96]` | `0.120` / **`0.9992`** / **`1.0000`** / **`1.0000`** |

**Reporting Guardrail:**
- Post-selected (`|x|=3`) Job #3 rigorously violates **every fixed-$k=3$ PSD-$k$-NDPP** across ALL four witnesses (including the original universal `9.00×` bound on $R_3/\max(1, R_2)$ at `12.23× [10.53, 14.42]`, `p_delta = 7.68e-5`).
- Raw (un-post-selected) Job #3 does **not** cross the loose universal `9.00×` line on $R_3/\max(1, R_2)$ (`8.38×`), **but** under our newly proved tightened Theorem 2 + Corollary 1, **even raw un-post-selected physical QPU shots** rigorously violate **every unconditioned PSD-NDPP** on $R_3/\max(1, R_2)$ vs. exact `7.01×` (`P_boot = 0.9992`), on $R_3/\bar{R}_2$ vs. universal `9.00×` (`11.61× [10.42, 13.03]`, `P_boot = 1.0000`), and on $\mathcal{W}_{\text{Hurwitz}}$ vs. `1.00×` (`34.80× [22.69, 62.96]`, `P_boot = 1.0000`)! (Note: a classical *mixture* of distinct PSD-NDPPs is outside the single-kernel PSD-NDPP family.)

---

## 5. Scalable Local-Marginal `AS-IFPP` Trainer ($M = 16, 20, 24$) & 10-Seed Exp 1C Summary

### 5.1 Shot-Based Bakó-Style Marginal Matching (`src/qbridge_v2/ifpp_marginal_trainer.py`)
To eliminate the $O(\binom{r}{k})$ full-distribution bottleneck of exact KL training, `train_as_ifpp_marginal_matching` minimizes the local 1-, 2-, and 3-body marginal matching objective
$$\mathcal{L}_{\text{marg}}(\theta) = w_1 \sum_{i=0}^{M-1} (\tilde{p}_i(\theta) - \hat{p}_i)^2 + w_2 \sum_{0 \le i < j < M} (\tilde{p}_{ij}(\theta) - \hat{p}_{ij})^2 + w_3 \sum_{t \in \mathcal{T}} (\tilde{p}_t(\theta) - \hat{p}_t)^2$$
using **exclusively sampled measurement bitstrings** (`sample_as_ifpp_shots`, zero $\binom{M}{k}$ target enumeration inside the loss or gradient; locally on CPU, `sample_as_ifpp_shots` uses vectorized $O(\binom{r}{k})$ Dicke-sector statevector simulation with optional common-random-number (CRN) shot variance reduction purely as a classical drop-in substitute for a hardware quantum sampling oracle, whereas on real quantum hardware independent hardware shots replace the Dicke backend with zero changes to the loss or parameter-shift/SPSA updates), with:
1. Exact uniform-spread Dicke staircase initialization ($\theta_{p, s} = \arccos(1 / \sqrt{r - k + 1 - s})$) preventing left-edge exponential localization on 1D chains up to $M = 24$;
2. Exclusion of physically inert final-layer $Z$-phases (which commute with computational-basis readout);
3. Two shot-based optimizers: **multi-direction CRN SPSA + Adam** (`O(1)` circuit evaluations in parameter count) and **unbiased stochastic parameter-shift + Adam** (exact 4-point Wierichs shift $\pm \pi/4, \pm 3\pi/4$ for Givens $(\theta, \phi)$ and exact 2-point shift $\pm \pi/2$ for $(z, \phi_{\text{Hubbard}})$, verified against finite differences to `< 1e-9`, with independent residual shots and CRN shift shots).

| Scale (`k=3`, 2 Hubbard layers, 0-SWAP 1D snake) | Optimizer | Loss (Init $\to$ Final) | `p1_mae` / `p2_mae` / `p3_mae` | Learned Tri Mass (Uniform / Target) | Enrichment vs Uniform | Mean $R_3$ | Learned $P(\text{dup})$ | Runtime (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $M=16, r=14$ ($\binom{14}{3}=364$) | SPSA (400 steps, 4096 shots) | `1.7002 -> 0.2345` (`7.3×`) | `0.0359 / 0.0102 / 0.0418` | `0.338` (`0.0107` / `0.589`) | **`31.6×`** | `2.36×` | **`0.0`** | `5.07 s` |
| $M=20, r=18$ ($\binom{18}{3}=816$) | SPSA (400 steps, 4096 shots) | `1.1108 -> 0.3395` (`3.3×`) | `0.0438 / 0.0097 / 0.0460` | `0.211` (`0.0070` / `0.579`) | **`30.1×`** | `1.55×` | **`0.0`** | `6.25 s` |
| $M=24, r=22$ ($\binom{22}{3}=1540$) | SPSA (400 steps, 4096 shots) | `0.9253 -> 0.4079` (`2.3×`) | `0.0328 / 0.0085 / 0.0522` | `0.150` (`0.0044` / `0.619`) | **`33.7×`** | `1.59×` | **`0.0`** | `9.84 s` |
| $M=16, r=14$ | Param-Shift (80 steps, batch 36) | `1.7002 -> 0.3119` (`5.5×`) | `0.0358 / 0.0141 / 0.0542` | `0.263` (`0.0107` / `0.589`) | **`24.6×`** | `1.65×` | **`0.0`** | `6.15 s` |
| $M=20, r=18$ | Param-Shift (80 steps, batch 36) | `1.1108 -> 0.4138` (`2.7×`) | `0.0414 / 0.0115 / 0.0545` | `0.143` (`0.0070` / `0.579`) | **`20.4×`** | `1.10×` | **`0.0`** | `9.96 s` |

### 5.2 Enhanced 10-Seed Exp 1C Comparison with Classical 2-Body Ising MLE ($M = 8, k = 3$)
Using `run_enhanced_exp1c_10seed_comparison` across $n = 10$ independent catalog seeds (`0..9`, escaping the $n = 5$ exact two-sided Wilcoxon floor `0.0625` down to `0.00195`):

| Method ($M=8, k=3$, $n=10$ seeds) | KL (Mean $\pm$ Std) | TVD (Mean $\pm$ Std) | Mean $R_3$ | `cov@8` | $P(\text{dup})$ | Two-Sided Wilcoxon $p$ vs `AS-IFPP Exact` (KL / TVD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `symmetric_kdpp` | `0.8879 ± 0.0432` | `0.5914 ± 0.0307` | `0.97×` | `0.5105` | `1.1e-5` | `0.00195` / `0.00195` |
| `gartrell_psd_ndpp` | `0.3303 ± 0.0250` | `0.3140 ± 0.0301` | `2.09×` | `0.7429` | `9.6e-9` | **`0.00195`** / **`0.00195`** |
| `classical_2body_ising_mle` (convex global opt, exact dup veto) | `0.0767 ± 0.0073` | `0.0653 ± 0.0053` | `3.87×` | `0.8884` | `0.0` | **`0.00195`** / **`0.00391`** |
| **`as_ifpp_exact`** (2-body Hubbard gates ONLY, 0 CCZ) | **`0.0047 ± 0.0072`** | **`0.0162 ± 0.0174`** | **`3.99×`** | **`0.8953`** | **`0.0`** | — |

Exact 2-body Hubbard `AS-IFPP` outperforms **globally-optimal Classical 2-Body Ising MLE** by **`16.3×` in KL** (`p = 0.00195`, paired $t$-test `p = 1.86e-8`) and **`4.0×` in TVD** (`p = 0.00391`, paired $t$-test `p = 3.12e-5`), confirming across 10 independent seeds that alternating FLO + 2-body Hubbard unitaries genuinely synthesize effective 3-body correlations beyond classical 2-body exponential families.
