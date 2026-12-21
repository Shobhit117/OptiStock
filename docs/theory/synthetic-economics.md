# Synthetic Retail Unit-Economics & Budget Generation

Mathematical design, retail department priors, causal store budgets, and scenario suite implemented in [`src/opti_stock/inventory/economics.py`](../../src/opti_stock/inventory/economics.py) and [`scripts/generate_m5_economic_scenarios.py`](../../scripts/generate_m5_economic_scenarios.py).

## Contents

1. [Motivation and design goals](#1-motivation-and-design-goals)
2. [Aligning multi-product newsvendor with multi-period simulation](#2-aligning-multi-product-newsvendor-with-multi-period-simulation)
3. [Hierarchical retail generative model](#3-hierarchical-retail-generative-model)
4. [Scenario suite (5 worldviews × 4 budget regimes)](#4-scenario-suite-5-worldviews--4-budget-regimes)
5. [Realized diagnostics on M5](#5-realized-diagnostics-on-m5)
6. [Accrual operational cost vs. cash-flow P&L](#6-accrual-operational-cost-vs-cash-flow-pl)

---

## 1. Motivation and design goals

Public retail datasets such as **M5** provide observed unit sales and weekly store–SKU selling prices (`sell_price`), but omit internal cost-accounting variables needed for cost-optimal inventory control: wholesale cost $c_{i,s}$, daily holding/spoilage cost $h_{i,s}$, carry-over salvage value $v_{i,s}$, customer walk-away goodwill penalty $b_{i,s}$, and store working-capital budgets $B_s$.

Generating these naively (e.g. uniform random costs, `salvage_value = 0`, and a hardcoded `$15,000` store budget) introduces three structural flaws:
1. **Single-period vs. multi-period mismatch**: `salvage_value = 0` treats 100% of unsold stock at day-end as a total write-off, collapsing target service levels to ~55%.
2. **Missing category & velocity structure**: margins, perishability, and stockout penalties differ systematically across departments (`FOODS` vs. `HOUSEHOLD` vs. `HOBBIES`) and velocity tiers.
3. **Scale-dependent dollar budgets**: a flat dollar cap does not transfer across store sizes, SKU subsamples, or lead-time regimes.

---

## 2. Aligning multi-product newsvendor with multi-period simulation

In multi-period replenishment with review period $R$ (`cycle_time`) and supplier lead time $L_i$:
- **Underage cost**: $C_{u,i,t} = (p_{i,t} - c_i) + b_i$ (one-time forfeited gross margin + walk-away goodwill per lost unit).
- **Effective carry-over overage cost (`holding_horizon`)**:
  - `holding_horizon="exposure"` (**recommended for lost-sales simulations**, `allow_backlog=False`): $C_{o,i} = h_i (\mathbb{E}[L_i] + R)$, matching one-time lost-sales risk over the $(\mathbb{E}[L_i] + R)$-period DDLT exposure window against cumulative holding cost over the same replenishment cycle (Huh et al., 2009), via unrestricted carry-over valuation $v_i = c_i - h_i (\mathbb{E}[L_i] + R) < c_i$.
  - `holding_horizon="review"` (classical single-review / per-period backorder convention): $C_{o,i} = h_i R$, setting $v_i = \max(0, c_i - h_i R)$.

Substituting $v_i = c_i - C_{o,i}$ into [`solve_multi_product_newsvendor`](../../src/opti_stock/inventory/newsvendor.py) aligns the solver directly with [`InventorySimulator`](../../src/opti_stock/inventory/simulation.py):

$$\alpha_{i,t}(k) = \operatorname{clip}\!\left(\frac{(p_{i,t} - c_i + b_i) - k\,c_i}{(p_{i,t} - c_i + b_i) + C_{o,i}},\; 0,\; 1\right), \qquad q_{i,t}(k) = F_{i,t}^{-1}\!\big(\alpha_{i,t}(k)\big)$$

Physical daily `unit_holding_cost` $h_i$ charged by the simulator is identical under both `holding_horizon` modes, while causal store reference budgets $B^{\text{ref}}_s$ automatically calibrate at the corresponding unconstrained critical fractile $\alpha_{i,s}(0)$.

When unconstrained ($k = 0$), $\alpha_{i,t}(0) = C_{u,i,t} / (C_{u,i,t} + C_{o,i})$. Under a binding budget ($k > 0$), low margin-to-cost SKUs are rationed first while protecting high-margin / high-goodwill items. Deep markdowns where $p_{i,t} - c_i(1 + k) + b_i \le 0$ safely clip to $\alpha_{i,t}(k) = 0$.

---

## 3. Hierarchical retail generative model

```mermaid
flowchart LR
    A["Training Sales & Prices<br/>(period <= train_end_period)"] --> B["Causal SBC Regime, Velocity<br/>& Reference Price p_ref"]
    B --> C["Dept Priors + 'Turns vs. Earns'<br/>SKU Draws (m_i, h_i, b_i)"]
    C --> D["State Logistics Jitter<br/>& Salvage Bridge v_i = c_i - h_i R"]
    D --> E["Dynamic M5 sell_price_{i,s,t}<br/>Joined at Decision Time"]
    A --> F["Trailing Empirical DDLT<br/>Quantiles at alpha_i(0)"]
    D --> F
    F --> G["Model-Independent Store<br/>Budgets B_s(beta)"]
```

Every parameter is estimated strictly on training observations (`period <= train_end_period`, with `train_end_day` accepted as an alias) to ensure **zero look-ahead leakage**:

- **Dynamic selling price vs. causal wholesale cost**: M5's observed time-varying `sell_price` is preserved dynamically at decision time, while wholesale cost $c_{i,s}$ is anchored to each SKU's training-window median price multiplied by $(1 - m_i)$ and a small state logistics jitter, clamped at $c_{i,s} \le 0.92 \min(p^{\text{ref}}_{i,s}, p^{\text{train\_min}}_{i,s})$. Temporary retail rollbacks therefore naturally compress margin.
- **Department priors (`DEFAULT_DEPARTMENT_PRIORS`) & "Turns vs. Earns"**: baseline gross margins $m_i$ are drawn from rescaled Beta priors per department, tilted by each SKU's within-department velocity percentile $u_i \in [0, 1]$ via $\Delta m_i = \tau_{\text{vel}}(0.5 - u_i)$ (high-turn traffic builders carry tighter margins; slow-moving C-items carry higher margins).

| Department | Retail archetype | Margin prior $[m_{\min}, m_{\max}]$ | Daily holding $[h_{\min}, h_{\max}]/c$ | Goodwill $[b_{\min}, b_{\max}]/p_{\text{ref}}$ |
|---|---|---|---|---|
| `FOODS_3` | Staple high-turn grocery | 20% – 29% | 2.0% – 5.5% | 16% – 34% |
| `FOODS_1` | Refrigerated / perishable | 25% – 35% | 2.5% – 6.5% | 8% – 20% |
| `FOODS_2` | Frozen / packaged | 24% – 34% | 1.8% – 4.5% | 10% – 22% |
| `HOUSEHOLD_1` | Fast-moving consumables | 25% – 35% | 1.4% – 3.5% | 14% – 28% |
| `HOUSEHOLD_2` | Durable household | 34% – 48% | 1.8% – 4.5% | 5% – 15% |
| `HOBBIES_1` | Toys, sports & hobbies | 38% – 55% | 2.2% – 5.5% | 3% – 12% |
| `HOBBIES_2` | Seasonal / novelty long-tail | 42% – 58% | 3.5% – 8.5% | 0% – 8% |

- **Holding, shelf-space & perishability**: physical retail holding cost combines capital cost, shelf/backroom space, handling, shrinkage, and spoilage. Intermittent SKUs with zero-demand rate $z_i$ receive a space/obsolescence multiplier $1 + (\gamma_{\text{interm}} - 1) z_i$.
- **Goodwill penalty**: amplified by $1 + (\gamma_{\text{goodwill}} - 1) u_i^{1.5}$ so basket-abandonment penalties concentrate on staple A-items.
- **Causal scale-free store budgets**: parameterized by dimensionless tightness $\beta \in \{\infty, 0.95, 0.80, 0.65\}$ (`DEFAULT_BUDGET_TIGHTNESS_GRID`) applied to a **model-independent** reference budget:
  $$B_s(\beta) = \beta \cdot B^{\text{ref}}_s, \qquad B^{\text{ref}}_s = \sum_{i \in s} c_{i,s}\,\hat{S}^{\text{ref}}_{i,s}$$
  where $\hat{S}^{\text{ref}}_{i,s}$ is the trailing empirical $\alpha_{i,s}(0)$-quantile of $\lceil \mathbb{E}[L_{i,s}] + R \rceil$-day demand sums. Every forecasting model competes under the exact same dollar budget.

---

## 4. Scenario suite (5 worldviews × 4 budget regimes)

| Scenario (`ECONOMIC_SCENARIOS`) | Structure | Target $\alpha_i(0)$ range | Experimental purpose |
|---|---|---|---|
| `homogeneous_control` | Uniform 35% margin, 10% goodwill, exact $\alpha_0 \equiv 0.90$ | Exact `0.900` | Ablation control: equals 90th-percentile quantile DDLT at $\beta = \infty$ |
| `retail_realistic` | Full department priors, turns-vs-earns tilt, perishability & A-item goodwill | ~0.83 – 0.96 | Core omni-category retail benchmark |
| `perishable_high_holding` | 2.8× daily holding/spoilage, −3% margin, 0.2× goodwill | ~0.68 – 0.88 | Overage stress test (penalizes `+1` ceiling dead-stock bloat) |
| `service_critical_high_penalty` | +5% margin, 2.0× goodwill, 0.4× holding | ~0.95 – 0.99 | Upper-tail stress test (95th–99th percentile calibration) |
| `high_contrast_portfolio` | 50/50 bimodal mix of low-margin staples vs. high-margin flagships | ~0.69 – 0.98 | Capital-allocation stress test under tight budgets ($\beta < 1$) |

---

## 5. Realized diagnostics on M5

Calibrated on `CA_1`, `TX_1`, `WI_1` (`train_end_period = 1913`, `seed = 42`, 9,147 SKU-stores):

| Scenario | Mean gross margin | Mean daily holding rate | Mean goodwill ($) | $\alpha_0$ `p05` | $\alpha_0$ median | $\alpha_0$ `p95` |
|---|---:|---:|---:|---:|---:|---:|
| `homogeneous_control` | 35.0% | 7.69% | \$0.45 | `0.9000` | `0.9000` | `0.9000` |
| `retail_realistic` | 36.7% | 7.08% | \$0.79 | `0.8722` | `0.9285` | `0.9672` |
| `perishable_high_holding` | 34.2% | 12.32% | \$0.14 | `0.6791` | `0.8265` | `0.9236` |
| `service_critical_high_penalty` | 41.0% | 3.19% | \$1.14 | `0.9535` | `0.9747` | `0.9879` |
| `high_contrast_portfolio` | 41.4% | 6.42% | \$0.79 | `0.6739` | `0.9753` | `0.9892` |

---

## 6. Accrual operational cost vs. cash-flow P&L

See [Inventory Math §6](inventory-math.md#6-multi-period-accrual-operational-cost) and [Inventory Guide §5](../guides/inventory.md#5-simulation-result--kpi-reference-compute_simulation_kpis) for exact trajectory and summary KPI definitions, and [Tutorial 08](../tutorials/08-economics-newsvendor.md) for runnable Python examples.
