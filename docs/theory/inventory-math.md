# Mathematical Foundations of Inventory Decisions

The mathematical formulation behind OptiStock's uncertainty propagation (DDLT), periodic-review replenishment policies, King's formula, multi-product budgeted newsvendor optimization, and accrual operational cost.

> [!NOTE]
> For slide-deck derivations and visual diagrams, see [`docs/slides/prob_forecasting_main.pdf`](../slides/prob_forecasting_main.pdf).

## Contents

1. [Demand During Lead Time (DDLT)](#1-demand-during-lead-time-ddlt)
2. [Periodic-review base-stock physics](#2-periodic-review-base-stock-physics)
3. [Service-level definitions: CSL vs. fill rate](#3-service-level-definitions-csl-vs-fill-rate)
4. [King's formula and hybrid forecast-King's](#4-kings-formula-and-hybrid-forecast-kings)
5. [Single- and multi-product budgeted newsvendor](#5-single--and-multi-product-budgeted-newsvendor)
6. [Multi-period accrual operational cost](#6-multi-period-accrual-operational-cost)
7. [Why exact discrete distributions beat normal approximations](#7-why-exact-discrete-distributions-beat-normal-approximations)

---

## 1. Demand During Lead Time (DDLT)

Consider a periodic-review inventory system that reviews stock every $R$ periods (`cycle_time`) and receives supplier shipments after a stochastic integer lead time $L \in \{l_{\min}, \dots, l_{\max}\}$. An order placed at review period $t$ must protect against cumulative demand over the random exposure window $N = L + R$:

$$D_t = \sum_{k=1}^{L + R} X_{t, k}$$

where $X_{t, k}$ is the random demand on period $t + k - 1$ (`target_t_plus_0`, `target_t_plus_1`, …). Note that in `compute_lead_time_demand` / `DDLTCalculator`, `pred_first_period=True` evaluates only the first decision period in the panel, whereas `pred_first_period=False` evaluates every decision period in the panel (`pred_first_day` is accepted as an alias).

Assuming daily demands are conditionally independent given the forecast features, for any fixed realization $N = l$ the conditional distribution of $S_l = \sum_{k=1}^{l} X_{t, k}$ is the **discrete convolution**:

$$p_{S_l} = p_{X_{t, 1}} * p_{X_{t, 2}} * \dots * p_{X_{t, l}}$$

Marginalizing over the lead-time distribution yields the exact **mixture of prefix convolutions**:

$$\mathbb{P}(D_t = x) = \sum_{l = l_{\min} + R}^{l_{\max} + R} \mathbb{P}(L + R = l) \, \mathbb{P}(S_l = x)$$

Implemented in [`ddlt.py`](../../src/opti_stock/ddlt.py) (`_random_sum_aligned_numba`, `DDLTCalculator`) and [`distributions/discrete.py`](../../src/opti_stock/distributions/discrete.py) (`DiscreteDistribution.random_sum`).

---

## 2. Periodic-review base-stock physics

In [`InventorySimulator`](../../src/opti_stock/inventory/simulation.py), each SKU $i$ maintains on-hand stock $I_{i,t}$, in-transit pipeline orders $Q^{\text{pipe}}_{i,t}$, and optional backlog $B_{i,t}$. At each period $t$:

1. **Arrivals**: orders placed at earlier times $s$ with realized lead time $L_{i,s} = t - s$ arrive and increment on-hand stock.
2. **Demand realization**: realized demand $Y_{i,t}$ is fulfilled up to available on-hand stock:
   $$\text{sold}_{i,t} = \min(I^{\text{before}}_{i,t}, Y_{i,t}), \qquad \text{lost}_{i,t} = \max(0, Y_{i,t} - I^{\text{before}}_{i,t})$$
   (under backorders, `allow_backlog=True`, unmet demand carries forward in $B_{i,t}$).
3. **Order-up-to decision**: on review periods ($t \bmod R = 0$), inventory position is $\text{IP}_{i,t} = I^{\text{close}}_{i,t} + Q^{\text{pipe}}_{i,t} - B_{i,t}$, and the replenishment order is:
   $$O_{i,t} = \max\bigl(0,\; S_{i,t} - \text{IP}_{i,t}\bigr)$$
   where $S_{i,t}$ is the policy's `target_inventory`.

---

## 3. Service-level definitions: CSL vs. fill rate

- **Cycle Service Level (CSL / Type-1)**: probability of experiencing zero stockout during a period/cycle:
  $$\text{CSL} = 1 - \frac{1}{N_{\text{item-days}}} \sum_{i, t} \mathbb{I}(\text{lost}_{i,t} > 0)$$
  Setting $S_{i,t} = F_{D_{i,t}}^{-1}(\tau)$ targets $\text{CSL} \ge \tau$.
- **Fill Rate (Type-2 / volume service level)**: fraction of total demanded units served immediately from stock:
  $$\text{FR} = \frac{\sum_{i, t} \text{sold}_{i,t}}{\sum_{i, t} Y_{i,t}}$$

For intermittent demand (many zero-demand days), CSL is naturally high even with little stock, whereas fill rate measures actual unit availability. OptiStock reports both.

---

## 4. King's formula and hybrid forecast-King's

Classical **King's formula** ([`compute_kings_target_inventory`](../../src/opti_stock/inventory/simulation.py)) approximates DDLT as Gaussian using the law of total variance on historical trailing (or weekday-seasonal) demand moments $(\hat{\mu}_X, \hat{\sigma}_X)$ and lead-time moments $(\mu_N, \sigma_N^2)$ where $N = L + R$:

$$\mu_D = \mu_N \, \hat{\mu}_X, \qquad \sigma_D = \sqrt{\mu_N \, \hat{\sigma}_X^2 + \sigma_N^2 \, \hat{\mu}_X^2}$$

$$S^{\text{King}} = \text{round\_fn}\!\left(\mu_D + \Phi^{-1}(\alpha)\,\sigma_D\right)$$

**Hybrid forecast-King's** (`policy="forecast_kings"`, [`compute_forecast_kings_target_inventory`](../../src/opti_stock/inventory/simulation.py)) replaces the static historical cycle stock $\mu_N \hat{\mu}_X$ with the sum of multi-horizon ML mean forecasts $\sum_{h=1}^{\lfloor \mu_N \rfloor} \hat{\mu}_{t,h}$ (with fractional interpolation for non-integer $\mu_N$), while retaining King's normal safety stock $\Phi^{-1}(\alpha) \sigma_D$. This cleanly isolates the value of better point forecasts vs. exact DDLT convolution.

---

## 5. Single- and multi-product budgeted newsvendor

For a single SKU with selling price $p_i$, purchase cost $c_i$, goodwill shortage penalty $b_i$, and end-of-cycle salvage value $v_i$, the unconstrained optimal order-up-to level minimizes expected underage + overage cost at the **critical ratio**:

$$\alpha_i^* = \frac{c_{u,i}}{c_{u,i} + c_{o,i}} = \frac{p_i - c_i + b_i}{p_i - v_i + b_i}, \qquad S_i^* = F_{D_i}^{-1}(\alpha_i^*)$$

When all SKUs in a store share a working-capital budget $\sum_i c_i S_i \le B$, introducing a non-negative Lagrange multiplier (shadow price of capital) $k \ge 0$ yields the coupled optimality condition ([`inventory/newsvendor.py`](../../src/opti_stock/inventory/newsvendor.py)):

$$\alpha_i(k) = \operatorname{clip}\!\left(\frac{p_i - c_i(1 + k) + b_i}{p_i - v_i + b_i},\; 0,\; 1\right), \qquad S_i(k) = F_{D_i}^{-1}\!\big(\alpha_i(k)\big)$$

Because $S_i(k)$ is monotonically non-increasing in $k$, total spend $\sum_i c_i S_i(k)$ is monotone in $k$ and solved to tolerance `tol` via 1D bisection in Numba (`_solve_packed_newsvendor_matrix_numba`).

To align the single-cycle newsvendor with multi-period retail carry-over (where unsold stock is not discarded at period-end), the effective overage cost depends on the replenishment physics ([`inventory/economics.py`](../../src/opti_stock/inventory/economics.py)):

1. **Per-period backorder systems (`holding_horizon="review"`, `allow_backlog=True` with per-period backorder rate $b_{\text{per-period}}$)**: Both holding cost $h_i$ and backorder penalty $b_{\text{per-period}}$ are rates per unit-period, so scaling over the $R$-period review interval gives $C_{o,i} = h_i R$ ($v_i = \max(0,\; c_i - h_i R)$).
2. **Lost-sales retail systems (`holding_horizon="exposure"`, `allow_backlog=False` with one-time lost-sale cost $C_{u,i} = p_i - c_i + b_i$)**: In the DDLT newsvendor objective, $\mathbb{E}[(D_i - S_i)^+]$ accumulates excess demand across the full $(\mathbb{E}[L_i] + R)$-period protection window, during which a marginal physical unit of base-stock can prevent at most one lost sale ($C_{u,i}$ saved once per replenishment cycle) while incurring daily holding cost $h_i$ across non-stockout periods. Matching both terms over the $(\mathbb{E}[L_i] + R)$-period exposure cycle yields the **Huh, Janakiraman, Muckstadt & Rusmevichientong (2009)** lost-sales critical fractile (with unrestricted effective carry-over valuation $v_i = c_i - h_i(\mathbb{E}[L_i] + R) < c_i$ so $C_{o,i} = c_i - v_i$ is never artificially capped at $c_i$):

$$v_i = c_i - h_i\bigl(\mathbb{E}[L_i] + R\bigr) \implies \alpha_i(k) = \operatorname{clip}\!\left(\frac{(p_i - c_i + b_i) - k\,c_i}{(p_i - c_i + b_i) + h_i\bigl(\mathbb{E}[L_i] + R\bigr)},\; 0,\; 1\right)$$

> [!TIP]
> **General Multi-Constraint & Perishable Extension**: When multiple linear resource constraints $A x \le b$ (budget, shelf volume, cold-storage weight), Type-1 MOQ bounds $x_{\min} \le x \le x_{\max}$, `case_pack` multiples, or finite `shelf_life` perishability ($D_i^{\text{SL}}$) are present, see **[Multi-Product, Multi-Constraint Newsvendor Optimization](constrained-newsvendor.md)** for the full Lagrangian dual decomposition, zero-SOS2 incremental-delta LP/MILP formulation, and hybrid Numba + HiGHS solution pipeline (`solve_constrained_newsvendor`).

---

## 6. Multi-period accrual operational cost

Over a finite backtest window, cash-flow procurement spend (`order_placed * purchase_cost`) penalizes policies for pipeline orders placed near the end of the window. OptiStock therefore tracks **accrual operational cost** ([`compute_simulation_kpis`](../../src/opti_stock/inventory/simulation.py)):

$$\text{Operational Cost} = \sum_{i, t} \Big[\underbrace{h_i \, I^{\text{close}}_{i,t}}_{\text{holding}} + \underbrace{\bigl(\max(0, p_{i,t} - c_i) + b_i\bigr)\,\text{lost}_{i,t}}_{\text{underage}}\Big]$$

Minimizing accrual operational cost matches the newsvendor objective without end-of-horizon pipeline distortion.

---

## 7. Why exact discrete distributions beat normal approximations

Normal approximations (King's formula) fail systematically on retail panels for four reasons:
1. **Discrete integer support & zero inflation**: intermittent SKUs have point mass at $0$ and steep jumps; `ceil` rounding on King's formula adds catastrophic `+1` dead-stock bloat across thousands of slow movers.
2. **Right-skewed / bimodal lead times**: disrupted suppliers (e.g. 75% on-time at 2 days, 25% delayed to 9 days) produce multi-modal DDLT distributions whose 95th–99th percentiles are far above $\mu_D + 1.645 \sigma_D$.
3. **Non-stationary daily demand**: weekend peaks, paydays, and promotions break the i.i.d. daily assumption.
4. **Asymmetric economics**: when critical ratios span `0.68` to `0.99` under tight store budgets, accurate tail shapes are required for the Lagrangian shadow price $k$ to rank SKUs by true marginal return on capital.
