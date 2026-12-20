# Multi-Product, Multi-Constraint Newsvendor Optimization (Single Warehouse / Store)

Mathematical theory for **single-location (single-warehouse / single-store) multi-product, multi-constraint newsvendor optimization**, covering **Lagrangian coordinate 1D dual binary search** (`method="oda"`, extended natively to discrete count CDFs) and the **zero-SOS2 convex incremental-delta LP/MILP** (`method="highs"`) implemented in [`src/opti_stock/inventory/newsvendor.py`](../../src/opti_stock/inventory/newsvendor.py) and exposed through [`solve_constrained_newsvendor`](../../src/opti_stock/inventory/newsvendor.py), [`solve_constrained_newsvendor_kings`](../../src/opti_stock/inventory/newsvendor.py), and [`NewsvendorPolicy`](../../src/opti_stock/inventory/policies.py).

> [!NOTE]
> **Single-location scope**: Every optimization problem below is solved for a **single warehouse or store** replenishing $N$ products under $M$ shared local constraints $A x \le b$ (working-capital budget, shelf volume, cold-storage weight, pallet slots, category sub-budgets). When a panel contains multiple independent stores or review periods, passing `group_cols=["store_id", "day"]` solves one independent single-location problem per `(store, period)` slice with no cross-location coupling.

## Contents

1. [Problem formulation & separable convex objective](#1-problem-formulation--separable-convex-objective)
2. [Lagrangian relaxation & coordinate 1D dual binary search](#2-lagrangian-relaxation--coordinate-1d-dual-binary-search)
3. [Convex incremental-delta LP & MILP model (why zero SOS2 constraints are needed)](#3-convex-incremental-delta-lp--milp-model-why-zero-sos2-constraints-are-needed)
4. [How we solve it: routing, multi-constraint King's, & simulation bridge](#4-how-we-solve-it-routing-multi-constraint-kings--simulation-bridge)
5. [Quick reference: API to theory mapping](#5-quick-reference-api-to-theory-mapping)

---

## 1. Problem formulation & separable convex objective

### 1.1 Portfolio, demand distributions, and operational constraints

Consider a single warehouse or retail store replenishing a portfolio of $N$ products ($i \in \{1, \dots, N\}$) for an upcoming protection window of $L_i + R$ periods (stochastic supplier lead time $L_i$ plus review period $R$). Each product $i$ has:

- **Protection-window demand (DDLT)** $D_i \ge 0$ with CDF $F_{D_i}(x) = \mathbb{P}(D_i \le x)$ and finite mean $\mathbb{E}[D_i]$ (primarily OptiStock's exact count [`DiscreteDistribution`](../../src/opti_stock/distributions/discrete.py), or continuous [`ContinuousQuantileDistribution`](../../src/opti_stock/distributions/quantile.py) / [`GaussianDemandDistribution`](../../src/opti_stock/inventory/newsvendor.py)).
- **Optional shelf-life demand** $D_i^{\text{SL}} = \sum_{t=0}^{L_i^{\text{SL}} - 1} X_{i,t} \ge 0$ over a finite perishability horizon of $L_i^{\text{SL}}$ periods, with CDF $F_{D_i^{\text{SL}}}(x)$ (built via [`build_shelf_life_distribution`](../../src/opti_stock/inventory/newsvendor.py) or [`compute_shelf_life_demand`](../../src/opti_stock/inventory/newsvendor.py)). Non-perishable items have $L_i^{\text{SL}} = \infty$ (`shelf_life_distributions[i] = None`).
- **Unit economics**: selling price $p_i > 0$, procurement cost $c_i > 0$, customer goodwill / shortage penalty $b_i \ge 0$, salvage value $v_i < c_i$ (default $0$), and per-cycle carry-over holding cost $h_i \ge 0$ (default $0$).

The decision vector $x = (x_1, \dots, x_N)^\top$ is the **order-up-to target inventory** across all $N$ products, subject to:

1. **$M$ shared linear constraints** (working-capital budget $\sum_i c_i x_i \le B$, shelf volume, cold-storage weight, category sub-budgets, or general mixed-sign rules):
   $$A x \le b, \qquad A \in \mathbb{R}^{M \times N},\quad b \in \mathbb{R}^M.$$
2. **Box & discrete case-pack lattice domain** $\mathcal{X}_i$:
   - **Discrete / case-pack lattice mode** (`case_pack` $p_i > 0$, with $p_i = 1$ for standard integer units): Type-1 MOQ floor $x_{\min,i} \ge 0$ and cap $x_{\max,i} \in [0, +\infty]$ snap inward to the feasible lattice:
     $$\underline{x}_i = \max\!\left(0,\; \left\lceil \frac{x_{\min,i}}{p_i} \right\rceil p_i\right), \qquad \overline{x}_i = \begin{cases} \left\lfloor \dfrac{x_{\max,i}}{p_i} \right\rfloor p_i & \text{if } x_{\max,i} < \infty, \\[6pt] +\infty & \text{if } x_{\max,i} = \infty, \end{cases}$$
     $$\mathcal{X}_i = \bigl\{\underline{x}_i + m\,p_i \;:\; m \in \mathbb{Z}_{\ge 0},\; \underline{x}_i + m\,p_i \le \overline{x}_i\bigr\}.$$
   - **Continuous mode** (`quantile_rounding="none"` and no `case_pack`): $\mathcal{X}_i = [\underline{x}_i, \overline{x}_i] \subset \mathbb{R}_{\ge 0}$.

---

### 1.2 Unified convex per-item cost function

With unit **underage cost** $C_{u,i} = p_i - c_i + b_i$:

- **Non-perishable SKU**: unsold stock after $D_i$ incurs $C_{o,i} = (c_i - v_i) + h_i$ and $C_{\text{exp},i} = 0$:
  $$f_i(x_i) = C_{u,i}\,\mathbb{E}\!\left[(D_i - x_i)^+\right] + \bigl((c_i - v_i) + h_i\bigr)\,\mathbb{E}\!\left[(x_i - D_i)^+\right].$$
- **Perishable SKU**: stock remaining after $D_i$ incurs carry-over holding $C_{o,i} = h_i$, while units exceeding full shelf-life demand $D_i^{\text{SL}}$ expire at write-off cost $C_{\text{exp},i} = c_i - v_i > 0$:
  $$f_i(x_i) = C_{u,i}\,\mathbb{E}\!\left[(D_i - x_i)^+\right] + h_i\,\mathbb{E}\!\left[(x_i - D_i)^+\right] + (c_i - v_i)\,\mathbb{E}\!\left[(x_i - D_i^{\text{SL}})^+\right].$$

Using $(D_i - x_i)^+ = D_i - x_i + (x_i - D_i)^+$ gives the **canonical convex objective**:

$$\min_{x \in \mathcal{X}} \; F(x) = \sum_{i=1}^N f_i(x_i) \quad \text{s.t.} \quad A x \le b,$$

$$f_i(x_i) = C_{u,i}\bigl(\mathbb{E}[D_i] - x_i\bigr) + (C_{u,i} + C_{o,i})_+\,\mathbb{E}\!\left[(x_i - D_i)^+\right] + C_{\text{exp},i}\,\mathbb{E}\!\left[(x_i - D_i^{\text{SL}})^+\right].$$

- **Profit equivalence**: $\mathbb{E}[\Pi(x)] = \sum_{i=1}^N (p_i - c_i)\mathbb{E}[D_i] - F(x)$, so minimizing $F(x)$ maximizes expected profit.
- **Convexity**: Because $\frac{d}{dx}\mathbb{E}[(x - D)^+] = F_D(x)$ is monotonically non-decreasing, every $f_i(x_i)$ is **convex** (diminishing marginal returns from each extra unit of safety stock), with right-derivative
  $$f'_{i,+}(x_i) = -C_{u,i} + (C_{u,i} + C_{o,i})_+\,F_{D_i}(x_i) + C_{\text{exp},i}\,F_{D_i^{\text{SL}}}(x_i)$$
  and positive asymptotic tail slope $s_{\infty,i} = -C_{u,i} + (C_{u,i} + C_{o,i})_+ + C_{\text{exp},i} > 0$.
- **Midpoint rounding (`quantile_rounding="round"`)**: On unit-step integer grids ($p_i = 1$), adding $+\frac{1}{2}\Delta_i F_{D_i}(x_i)$ to $\mathbb{E}[(x_i - D_i)^+]$ shifts the discrete unit step slope from $F_{D_i}(m)$ to $F_{D_i}(m) + \frac{1}{2}\mathbb{P}(D_i = m + 1)$, preventing `+1` ceiling bloat on zero-inflated intermittent SKUs.

---

## 2. Lagrangian relaxation & coordinate 1D dual binary search

### 2.1 Lagrangian decoupling & intuition from 1 constraint to $M$ constraints

Dualizing the coupling constraints $A x \le b$ with non-negative **resource shadow prices** $\lambda = (\lambda_1, \dots, \lambda_M)^\top \in \mathbb{R}_{\ge 0}^M$ separates the single-location portfolio into $N$ independent 1-variable problems:

$$\mathcal{L}(x, \lambda) = -\lambda^\top b + \sum_{i=1}^N \Bigl(f_i(x_i) + \gamma_i(\lambda)\,x_i\Bigr), \qquad \gamma_i(\lambda) = \sum_{m=1}^M \lambda_m A_{m,i}.$$

Here $\gamma_i(\lambda)$ is simply **SKU $i$'s total imputed shadow charge per unit** across all constrained resources at the facility. For a non-perishable SKU without box clipping, setting $f'_{i,+}(x_i) + \gamma_i(\lambda) = 0$ immediately gives the shadow-price-adjusted **critical fractile**:

$$\alpha_i(\lambda) = \operatorname{clip}\!\left(\frac{C_{u,i} - \sum_{m=1}^M \lambda_m A_{m,i}}{C_{u,i} + C_{o,i}},\; 0,\; 1\right), \qquad x_i^*(\lambda) = F_{D_i}^{-1}\!\big(\alpha_i(\lambda)\big).$$

#### How do we find the optimal shadow prices $\lambda^*$ without gradients or black-box optimizers?

Adapting the coordinate binary-search principle of **Perakis, Singhvi & Spantidakis (2020)** to single-location multi-resource constraints, whenever resource coefficients are non-negative ($A_{m,i} \ge 0$ for all $m, i$—which holds for purchasing budgets, shelf volume, cold-storage weight, pallet slots, and department sub-budgets):

1. **Search-space upper bound**: Because $\gamma_i(\lambda) \ge 0$, adding capacity constraints *never* increases any item's optimal stock above its unconstrained newsvendor optimum $x_i^{\text{unc}} = x_i^*(0)$:
   $$\underline{x}_i \le x_i^*(\lambda) \le \min\bigl(\overline{x}_i,\, x_i^{\text{unc}}\bigr) \qquad \forall i \in \{1, \dots, N\}.$$
2. **Monotonicity in each dual coordinate $\lambda_m$**: Holding all other duals $\lambda_{-m}$ fixed, increasing $\lambda_m \ge 0$ monotonically increases $\gamma_i(\lambda)$ and therefore **monotonically decreases** row $m$'s resource usage $U_m(\lambda_m; \lambda_{-m}) = \sum_{i=1}^N A_{m,i}\,x_i^*(\lambda_m, \lambda_{-m})$.
3. **Coordinate 1D Binary Search (ODA)**: Instead of gradient descent or `L-BFGS-B`, we cycle over constraints $m = 1, \dots, M$ and update each $\lambda_m$ with a **1D binary search**:
   - **Step A (Reset & test $\lambda_m = 0$)**: Temporarily set $\lambda_m = 0$ and compute $U_m(0; \lambda_{-m})$. If $U_m(0; \lambda_{-m}) \le b_m$, constraint $m$ does not bind given the other shadow prices, so $\lambda_m^{\text{new}} = 0$ *(resetting to $0$ first lets a formerly active constraint drop cleanly back to $0$ when another tighter constraint takes over!)*.
   - **Step B (1D bisection if violated)**: If $U_m(0; \lambda_{-m}) > b_m$, compute the exact analytical upper bracket that drives every item in row $m$ down to $\underline{x}_i$:
     $$\lambda_{m,\text{ub}} = \max_{i \,:\, A_{m,i} > 0} \frac{\max\bigl(0,\; -s_{i,0} - \sum_{r \ne m} \lambda_r A_{r,i}\bigr)}{A_{m,i}},$$
     where $s_{i,0}$ is item $i$'s initial cost slope at $\underline{x}_i$, and binary-search $\lambda_m \in [0, \lambda_{m,\text{ub}}]$ until $U_m(\lambda_m; \lambda_{-m}) = b_m$.

Because sparse row traversal only touches items with $A_{m,i} > 0$, one full ODA sweep costs $O(\text{nnz}(A))$ evaluations in compiled Numba.

---

### 2.2 Making ODA work on discrete count CDFs (`DiscreteDistribution`)

Perakis et al. (§3.6) prove global convergence of ODA under **continuous, strictly increasing (invertible) CDFs** $F_i$. On OptiStock's discrete count distributions (`DiscreteDistribution` on $\{0, 1, 2, \dots\}$) and `case_pack` grids ($p_i > 1$), however, $F_{D_i}^{-1}(\alpha)$ is a **staircase function**:

- A 1D binary search on a staircase cannot achieve $U_m(\lambda_m) = b_m$ with equality because $x_i(\lambda)$ jumps in discrete lumps.
- Across $M \ge 2$ coupled constraints, staircase kinks can trap naive coordinate updates before reaching the true multi-constraint dual optimum $\lambda^*$.

#### Exact Moreau-Yosida Step Smoothing & $O(1)$ Telescoping Oracle

OptiStock resolves staircase discontinuities *without* distorting non-tied SKUs (unlike linear CDF interpolation, which shifts every SKU by $\sim 0.5$ units). Recall that on lattice $\mathcal{X}_i = \{\underline{x}_i + m p_i\}$, item $i$ has exact discrete forward slopes

$$s_{i,m} = \frac{f_i\bigl(\underline{x}_i + (m + 1)p_i\bigr) - f_i\bigl(\underline{x}_i + m p_i\bigr)}{p_i}, \qquad s_{i,0} \le s_{i,1} \le \dots \le s_{i,M_i - 1} < 0,$$

for $0 \le m < M_i = (x_i^{\text{unc}} - \underline{x}_i)/p_i$. Adding a tiny proximal quadratic regularizer $\frac{\eta\,p_i}{2}\delta_{i,m}^2$ ($\eta > 0$) to each step indicator $\delta_{i,m} \in [0, 1]$ yields the **exact smooth step response**:

$$\delta_{i,m}^*(\gamma_i; \eta) = \operatorname{clip}\!\left(\frac{-\gamma_i - s_{i,m}}{\eta},\; 0,\; 1\right), \qquad \tilde{x}_i(\gamma_i; \eta) = \underline{x}_i + p_i \sum_{m=0}^{M_i - 1} \delta_{i,m}^*(\gamma_i; \eta).$$

This representation has four critical properties ([`_solve_single_item_oda_smooth_numba`](../../src/opti_stock/inventory/newsvendor.py)):

1. **Zero drift on non-tied SKUs**: Every step with $s_{i,m} \le -\gamma_i - \eta$ has $\delta_{i,m}^* = 1$, and every step with $s_{i,m} \ge -\gamma_i$ has $\delta_{i,m}^* = 0$. Only steps within $\eta$ of the marginal tie threshold $-\gamma_i$ take fractional values!
2. **Exact upper-bound invariance**: For all $\gamma_i \ge 0$ and all $m \ge M_i$, $s_{i,m} \ge 0 \implies -\gamma_i - s_{i,m} \le 0 \implies \delta_{i,m}^* = 0$, so $\underline{x}_i \le \tilde{x}_i(\gamma_i; \eta) \le x_i^{\text{unc}}$ holds **identically for every $\eta > 0$**.
3. **Smooth $C^1$ concave dual**: $D_\eta(\lambda)$ is continuously differentiable and concave on $\mathbb{R}_{\ge 0}^M$, restoring global convergence of 1D coordinate binary search. Running a 3-stage warm-started homotopy schedule $\eta \in \{10^{-2}, 3\times 10^{-4}, 10^{-6}\} \cdot \bar{s}$ moves rapidly across discrete plateaus and locks onto the exact continuous-relaxation dual $\lambda^*$.
4. **Exact $O(\log M_i)$ runtime via telescoping sum**: Two binary searches locate $m_{\text{full}} = \min\{m : s_{i,m} \ge -\gamma_i - \eta\}$ and $m_{\text{zero}} = \min\{m : s_{i,m} \ge -\gamma_i\}$. Because $\sum_{m=m_{\text{full}}}^{m_{\text{zero}}-1} s_{i,m}$ **telescopes** to $\bigl(f_i(\underline{x}_i + m_{\text{zero}} p_i) - f_i(\underline{x}_i + m_{\text{full}} p_i)\bigr) / p_i$, the fractional ramp evaluates in **$O(1)$ without looping over intermediate steps** (even across zero-probability gaps in bimodal DDLT distributions!):
   $$\tilde{x}_i(\gamma_i; \eta) = \underline{x}_i + p_i \left[ m_{\text{full}} + \frac{(m_{\text{zero}} - m_{\text{full}})(-\gamma_i) - \bigl(f_i(\underline{x}_i + m_{\text{zero}} p_i) - f_i(\underline{x}_i + m_{\text{full}} p_i)\bigr) / p_i}{\eta} \right].$$

---

### 2.3 Lattice primal recovery & certified duality gap

Once ODA converges to $\lambda^*$ with $A \tilde{x}(\lambda^*; \eta) \le b$:

1. **Guaranteed-feasible lattice floor**: Because $A \ge 0$, snapping each fractional tie item down to its lattice floor
   $$x_i^{\text{floor}} = \underline{x}_i + \left\lfloor \frac{\tilde{x}_i(\lambda^*; \eta) - \underline{x}_i}{p_i} \right\rfloor p_i \le \tilde{x}_i(\lambda^*; \eta)$$
   immediately satisfies $x^{\text{floor}} \in \mathcal{X}$ and $A x^{\text{floor}} \le A \tilde{x} \le b$, differing from $\tilde{x}$ on at most the $O(M)$ boundary tie items.
2. **Greedy marginal slack fill-in** (`_primal_polish_lattice_numba`): Any leftover discrete capacity slack $b - A x^{\text{floor}}$ is packed one lattice step $p_i$ at a time in descending order of marginal cost reduction per shadow-priced resource unit $\bigl(f_i(x_i) - f_i(x_i + p_i)\bigr) / \bigl(\sum_m \max(\lambda_m^*, 1_{\lambda_m^*=0}) A_{m,i} p_i\bigr)$.
3. **Certified lower & upper bounds (Perakis et al., Remark 1)**: Evaluating the *unregularized* discrete Lagrangian dual at $\lambda^*$ produces a **provable lower bound** (`NewsvendorResult.dual_lower_bound`) on the true optimal discrete cost $F(x^{\text{opt}})$:
   $$\text{LB} = D(\lambda^*) = -\lambda^{*\top} b + \sum_{i=1}^N \min_{x_i \in \mathcal{X}_i} \bigl(f_i(x_i) + (A^\top \lambda^*)_i\,x_i\bigr) \le F(x^{\text{opt}}) \le F(x^{\text{ODA}}) = \text{UB},$$
   yielding a certified relative optimality gap `optimality_gap = (UB - LB) / max(1, |UB|)`.

---

### 2.4 Accelerating perishable shelf life in ODA via the economic mixture CDF

For a perishable SKU with protection-window demand $D_i$ and shelf-life demand $D_i^{\text{SL}}$, the penalized marginal optimality condition couples two distinct CDFs:

$$(C_{u,i} + h_i)\,F_{D_i}(x_i) + (c_i - v_i)\,F_{D_i^{\text{SL}}}(x_i) \ge C_{u,i} - \gamma_i(\lambda).$$

Rather than re-evaluating both distributions inside every dual coordinate binary-search step, define positive economic weights $a_i = (C_{u,i} + h_i)_+$ and $b_i = c_i - v_i > 0$ and construct the **economically weighted mixture CDF** ([`build_perishable_mixture_distribution`](../../src/opti_stock/inventory/newsvendor.py)):

$$H_i(x) = \frac{a_i\,F_{D_i}(x) + b_i\,F_{D_i^{\text{SL}}}(x)}{a_i + b_i}.$$

Because $a_i \ge 0, b_i > 0$, $H_i(x)$ is a valid CDF whose random variable $Z_i \sim H_i$ satisfies $(a_i + b_i)\,\mathbb{E}[(x - Z_i)^+] = a_i\,\mathbb{E}[(x - D_i)^+] + b_i\,\mathbb{E}[(x - D_i^{\text{SL}})^+]$. This collapses the perishable newsvendor back into a **single-distribution** critical-fractile problem:

$$x_i^*(\lambda) = H_i^{-1}\!\left(\operatorname{clip}\!\left(\frac{C_{u,i} - \gamma_i(\lambda)}{a_i + b_i},\; 0,\; 1\right)\right), \qquad s_{i,m} = -C_{u,i} + (a_i + b_i)\,H_{i,m}.$$

Inside [`_solve_oda_constrained_numba`](../../src/opti_stock/inventory/newsvendor.py), OptiStock precomputes the truncated mixture marginal-slope table $s_{i,m}$ and its cumulative sum $\sum_{j < m} s_{i,j}$ **once upfront** on $[\underline{x}_i, \min(\overline{x}_i, x_i^{\text{unc}})]$ across all unit-integer, `case_pack`, discrete-convolution, and CLT-Gaussian shelf-life items, turning every inner step query [`_solve_oda_table_item_numba`](../../src/opti_stock/inventory/newsvendor.py) into L1/L2-cached contiguous array reads with zero distribution or `erfc` evaluations during the dual sweeps.

---

## 3. Convex incremental-delta LP & MILP model (why zero SOS2 constraints are needed)

When constraints have **mixed signs** ($\exists A_{m,i} < 0$, e.g., minimum aggregate spend or portfolio mix ratios) or when exact combinatorial branch-and-cut over coarse `case_pack` multiples is requested (`method="highs"`), OptiStock linearizes $F(x)$ into a sparse HiGHS LP/MILP ([`_build_incremental_pwl_model`](../../src/opti_stock/inventory/newsvendor.py)).

### 3.1 Intuition: the "marginal bucket" representation (worked numerical example)

In general non-convex piecewise-linear optimization, you need Special Ordered Sets of Type 2 (**SOS2**) or binary indicator variables so the solver cannot cherry-pick interior segments out of order. **Because newsvendor cost $f_i(x_i)$ is convex, SOS2 constraints are completely unnecessary.**

Think of incremental variables $\delta_{i,k}$ as **marginal buckets (like progressive tax brackets)**. Suppose for SKU $i$, $\underline{x}_i = 0$, unit steps $p_i = 1$, unconstrained optimum $x_i^{\text{unc}} = 4$, and exact expected cost $f_i(x_i)$ is:

| Total stock $x_i$ | Exact cost $f_i(x_i)$ | Bucket variable $\delta_{i,k} \in \{0, 1\}$ | Marginal cost change $c_{i,k} = f_i(k+1) - f_i(k)$ |
|---:|---:|---|---:|
| `0` | \$20 | — | — |
| `1` | \$12 | $\delta_{i,0}$ ("buy the 1st unit") | **$c_{i,0} = -8$** (saves \$8) |
| `2` | \$6 | $\delta_{i,1}$ ("buy the 2nd unit") | **$c_{i,1} = -6$** (saves \$6) |
| `3` | \$2 | $\delta_{i,2}$ ("buy the 3rd unit") | **$c_{i,2} = -4$** (saves \$4) |
| `4` | \$1 | $\delta_{i,3}$ ("buy the 4th unit") | **$c_{i,3} = -1$** (saves \$1) |

We write total stock and expected cost simply as:

$$x_i = \delta_{i,0} + \delta_{i,1} + \delta_{i,2} + \delta_{i,3}, \qquad \hat{f}_i(x_i) = 20 - 8\,\delta_{i,0} - 6\,\delta_{i,1} - 4\,\delta_{i,2} - 1\,\delta_{i,3}.$$

**Why can't the solver "cheat" and set $\delta_{i,0} = 0, \delta_{i,2} = 1$ without SOS2?**
1. In every constraint $A x \le b$, only the sum $x_i = \sum_k \delta_{i,k}$ appears—so $\delta_{i,0}$ and $\delta_{i,2}$ consume the **exact same** budget, volume, and weight ($A_{m,i}$).
2. In the objective (which we **minimize**), $\delta_{i,0} = 1$ saves **\$8**, whereas $\delta_{i,2} = 1$ only saves **\$4**!
3. Swapping $(\delta_{i,0}=0, \delta_{i,2}=1) \to (\delta_{i,0}=1, \delta_{i,2}=0)$ keeps every constraint identical while strictly lowering cost from \$16 to \$12.

Because convexity guarantees **monotonically non-decreasing slopes** ($c_{i,0} \le c_{i,1} \le c_{i,2} \le \dots$), **every optimal LP or MILP solution automatically fills buckets strictly from left to right** ($\delta_{i,k} = u_{i,k}$ before $\delta_{i,k+1} > 0$).

---

### 3.2 General LP / MILP matrix formulation & two-pass zoom refinement

Shifting the origin to $\underline{x}$ leaves residual capacity $\tilde{b} = b - A\underline{x}$. Over ordered breakpoints $\underline{x}_i = \xi_{i,0} < \xi_{i,1} < \dots < \xi_{i,K_i} = \bar{\xi}_i$:

- **Discrete / case-pack MILP** (`is_lattice=True`, knots $\xi_{i,k} = \underline{x}_i + m_{i,k} p_i$):
  $$x_i = \underline{x}_i + p_i \sum_{k=0}^{K_i - 1} \delta_{i,k}, \qquad \delta_{i,k} \in \{0, 1, \dots, u_{i,k}\}, \qquad u_{i,k} = m_{i,k+1} - m_{i,k}, \qquad c_{i,k} = \frac{f_i(\xi_{i,k+1}) - f_i(\xi_{i,k})}{u_{i,k}}.$$
- **Continuous LP** (`is_lattice=False`, knots $\xi_{i,k} = t_{i,k}$):
  $$x_i = \underline{x}_i + \sum_{k=0}^{K_i - 1} \delta_{i,k}, \qquad 0 \le \delta_{i,k} \le u_{i,k} = t_{i,k+1} - t_{i,k}, \qquad c_{i,k} = \frac{f_i(t_{i,k+1}) - f_i(t_{i,k})}{u_{i,k}}.$$
- **Truncation & mixed-sign unbounded ray**: When $A_{\cdot,i} \ge 0$, $\bar{\xi}_i = \min(\overline{x}_i, \max(\underline{x}_i, x_i^{\text{unc}}))$ is exact. When $\exists m : A_{m,i} < 0$ and $\overline{x}_i = \infty$ (where buying *more* than $x_i^{\text{unc}}$ can relax a constraint), the grid extends past $\max(x_i^{\text{unc}}, q_{0.9995,i})$ and appends an unbounded variable $\delta_{i,\infty} \in [0, \infty)$ with asymptotic slope $\max(c_{i,\text{last}}, \text{scale}_i \cdot s_{\infty,i}) > 0$.

$$\begin{aligned}
\min_{\delta} \quad & \sum_{i=1}^N \sum_{k \in \mathcal{K}_i} c_{i,k}\,\delta_{i,k} \\
\text{s.t.} \quad & \sum_{i=1}^N \sum_{k \in \mathcal{K}_i} (\text{scale}_i \, A_{m,i})\,\delta_{i,k} \le b_m - (A\underline{x})_m, \qquad m = 1, \dots, M, \\
& 0 \le \delta_{i,k} \le u_{i,k}, \qquad \delta_{i,k} \in \mathbb{Z} \text{ (MILP) or } \mathbb{R} \text{ (LP)}.
\end{aligned}$$

- **Exactness & 2-pass local zoom**: Whenever an item needs $M_i \le K_{\max}$ (`max_breakpoints = 48`) steps, every bucket has width $u_{i,k} = 1$, so the MILP objective equals the **exact nonlinear PMF cost** at every lattice point. If any fast mover has $M_i > 48$, Pass 1 solves on a 48-knot grid anchored around $x_i^{\text{unc}}$, and **Pass 2 zooms in** with exact unit-width buckets ($u_{i,k} = 1$) across $\hat{m}_i^{(1)} \pm 16$ steps around the Pass-1 solution.

---

## 4. How we solve it: routing, multi-constraint King's, & simulation bridge

### 4.1 End-to-end solver routing (`method="auto" | "oda" | "highs"`)

```mermaid
flowchart TD
    A["Input Portfolio (N items, M constraints)<br/>Snap box bounds to lattice [x_lb, x_ub]"] --> B{"Upfront O(M·N) Checks<br/>x_lb <= x_ub & LHS_min <= b?"}
    B -- "Violated" --> INF1["Return status='infeasible'<br/>(method_used='feasibility_check')"]
    B -- "Pass" --> C["Solve Unconstrained Optimum x_unc (λ = 0)<br/>in Compiled Numba O(N log M_i)"]
    C --> D{"M_act == 0 or<br/>A x_unc <= b + tol?"}
    D -- "Yes" --> OPT0["Return x_unc, λ = 0, gap = 0<br/>(method_used='unconstrained')"]
    D -- "No" --> E{"M_act == 1, A >= 0 &<br/>method in ('auto', 'oda')?"}
    E -- "Yes" --> F["1D Numba Shadow-Price Bisection<br/>+ Primal Lattice Polish<br/>(method_used='bisection_1d')"]
    E -- "No" --> G{"method == 'highs' or<br/>A has negative entries?"}
    G -- "Yes" --> H["2-Pass Zero-SOS2 HiGHS<br/>LP (continuous) or MILP (lattice)"]
    G -- "No (A >= 0)" --> I["Compiled Numba ODA:<br/>η-Continuation Coordinate 1D Binary Searches<br/>+ Lattice Floor & Marginal Slack Fill-In"]
    I --> J{"Coarse case_pack > 1 in 'auto'<br/>with gap > 0.5% (N <= 2000)?"}
    J -- "Yes" --> H
    J -- "No" --> OPT1["Return Optimal NewsvendorResult<br/>with Certified dual_lower_bound & optimality_gap<br/>(method_used='oda')"]
```

### 4.2 Numerical acceleration & multi-constraint King's / Forecast-King's

1. **Zero-overhead Numba slot packing (`_pack_distribution_slots`)**: Heterogeneous portfolios mixing `DiscreteDistribution` ($O(1)$ prefix CDF & first-moment lookup), `GaussianDemandDistribution` ($O(1)$ Mills-ratio normal loss), and `ContinuousQuantileDistribution` ($O(\log K)$ piecewise-linear CDF knots) compile into flat typed CSR buffers with zero Python object dispatch inside `@njit` loops.
2. **Shelf-life demand & Central Limit Theorem (`clt_threshold = 30`)**: Short shelf lives ($1 \le L_i^{\text{SL}} < 30$) use exact discrete convolution (plus $O(\log(L - H))$ binary-exponentiated `best_fit` fallback when $L_i^{\text{SL}} > H$), while long shelf lives ($L_i^{\text{SL}} \ge 30$) use $O(1)$ moment-matched `GaussianDemandDistribution`.
3. **Multi-constraint King's & Forecast-King's** ([`solve_constrained_newsvendor_kings`](../../src/opti_stock/inventory/newsvendor.py) & `NewsvendorPolicy(solver="kings" | "forecast_kings")`): Models each SKU's DDLT as $D_{+,i} = \max(0, \mathcal{N}(\mu_{D,i}, \sigma_{\text{King},i}^2))$, unlocking full multi-constraint `A @ x <= b`, `constraints={...}`, `x_min`, `case_pack`, and `shelf_life` optimization via pure Numba ODA.
4. **CSR-packed single-budget matrix sweeps**: For massive M5 scenario/budget backtests, [`PackedDDLTBundle`](../../src/opti_stock/inventory/newsvendor.py) + [`solve_packed_newsvendor_matrix`](../../src/opti_stock/inventory/newsvendor.py) runs parallel 1D bisection across $T$ periods via `numba.prange` (~1–3 ms per `3,049 SKU × 42 day` store panel).

---

## 5. Quick reference: API to theory mapping

| Mathematical problem / component | Formulation / algorithm | Public / internal API in `opti_stock` |
|---|---|---|
| General multi-constraint newsvendor | $\min_{x \in \mathcal{X}} \sum_i f_i(x_i)$ s.t. $A x \le b$ | [`solve_constrained_newsvendor`](../../src/opti_stock/inventory/newsvendor.py), [`NewsvendorResult`](../../src/opti_stock/inventory/newsvendor.py) |
| Multi-constraint King's / Forecast-King's | Zero-rectified Gaussian DDLT + ODA / MILP | [`solve_constrained_newsvendor_kings`](../../src/opti_stock/inventory/newsvendor.py), [`NewsvendorPolicy`](../../src/opti_stock/inventory/policies.py) |
| Discrete-CDF smooth ODA oracle | Moreau-Yosida $\eta$-ramp + $O(1)$ telescoping sum | [`_solve_single_item_oda_smooth_numba`](../../src/opti_stock/inventory/newsvendor.py), [`_solve_oda_constrained_numba`](../../src/opti_stock/inventory/newsvendor.py) |
| Certified Remark 1 lower bound | Unregularized weak-duality bound $D(\lambda^*) \le F(x^*)$ | [`_eval_lagrangian_dual_bound_numba`](../../src/opti_stock/inventory/newsvendor.py) (`dual_lower_bound`, `optimality_gap`) |
| Zero-SOS2 incremental-delta LP/MILP | Marginal buckets $0 \le \delta_{i,k} \le u_{i,k}$ + 2-pass local zoom | [`_build_incremental_pwl_model`](../../src/opti_stock/inventory/newsvendor.py) (`method="highs"`) |
| Shelf-life demand ($D_i^{\text{SL}}$) | Exact convolution ($L < 30$) vs. CLT Gaussian ($L \ge 30$) | [`build_shelf_life_distribution`](../../src/opti_stock/inventory/newsvendor.py), [`compute_shelf_life_demand`](../../src/opti_stock/inventory/newsvendor.py) |
| Perishable economic mixture CDF ($H_i$) | $H_i = \frac{(C_{u,i}+h_i)F_{D_i} + (c_i-v_i)F_{D_i^{\text{SL}}}}{C_{u,i}+h_i+c_i-v_i}$ + upfront slope table | [`build_perishable_mixture_distribution`](../../src/opti_stock/inventory/newsvendor.py), [`_solve_oda_table_item_numba`](../../src/opti_stock/inventory/newsvendor.py) |
| Single-budget parallel panel sweeps | CSR-packed PMFs + `prange(T)` 1D bisection | [`PackedDDLTBundle`](../../src/opti_stock/inventory/newsvendor.py), [`solve_packed_newsvendor_matrix`](../../src/opti_stock/inventory/newsvendor.py) |

---

## References

- Arrow, K. J., Harris, T., & Marschak, J. (1951). Optimal inventory policy. *Econometrica*, 19(3), 250–272.
- Lau, H.-S., & Lau, A. H.-L. (1996). The newsstand problem: A capacitated multiple-product single-period inventory problem. *European Journal of Operational Research*, 94(1), 29–42.
- Perakis, G., Singhvi, D., & Spantidakis, Y. (2020). *Leveraging the Newsvendor for Inventory Distribution at a Large Fashion e-Retailer with Depth and Capacity Constraints*. MIT Sloan / Operations Research Center Working Paper (SSRN 3632459) — source of the coordinate 1D dual binary-search & certified duality-gap framework adapted here to single-location multi-resource constraints.
