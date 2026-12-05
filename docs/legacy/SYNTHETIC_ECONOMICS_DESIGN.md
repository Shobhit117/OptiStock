# Synthetic Retail Unit-Economics & Budget Generation Guide

This document details the mathematical design, retail calibration, experimental scenarios, and API usage of [`src/probabilistic_modeling/inventory/economics.py`](../src/probabilistic_modeling/inventory/economics.py) and [`scripts/generate_m5_economic_scenarios.py`](../scripts/generate_m5_economic_scenarios.py).

---

## Contents

1. [Motivation & Core Design Challenges](#1-motivation--core-design-challenges)
2. [Mathematical Alignment: Multi-Product Newsvendor vs. Multi-Period Simulation](#2-mathematical-alignment-multi-product-newsvendor-vs-multi-period-simulation)
3. [Hierarchical Retail Generative Model](#3-hierarchical-retail-generative-model)
   - [3.1 Dynamic M5 Selling Price vs. Causal Reference Cost](#31-dynamic-m5-selling-price-vs-causal-reference-cost)
   - [3.2 Department Gross-Margin Priors & "Turns vs. Earns" Coupling](#32-department-gross-margin-priors--turns-vs-earns-coupling)
   - [3.3 Daily Holding, Shelf-Space & Perishability Cost](#33-daily-holding-shelf-space--perishability-cost)
   - [3.4 Customer Walk-Away / Goodwill Shortage Penalty](#34-customer-walk-away--goodwill-shortage-penalty)
   - [3.5 Causal, Scale-Free Working-Capital Store Budgets](#35-causal-scale-free-working-capital-store-budgets)
4. [Experimental Scenario Suite (5 Worldviews $\times$ 4 Budget Regimes)](#4-experimental-scenario-suite-5-worldviews--4-budget-regimes)
5. [Accrual Operational Cost vs. Cash-Flow P&L Metrics](#5-accrual-operational-cost-vs-cash-flow-pl-metrics)
6. [Code & CLI Usage](#6-code--cli-usage)

---

## 1. Motivation & Core Design Challenges

Public retail demand benchmarks such as the **M5 Walmart dataset** provide observed daily unit sales and weekly store–SKU selling prices (`sell_price`), but omit internal cost-accounting variables required for cost-optimal inventory control:
- Wholesale procurement cost ($c_{i,s}$),
- Daily inventory holding, shelf-space, shrinkage, and spoilage cost ($h_{i,s}$),
- Per-cycle leftover salvage valuation ($v_{i,s}$),
- Customer walk-away / basket-abandonment shortage penalty ($b_{i,s}$),
- Shared store-level working-capital budgets ($B_s$).

Generating these quantities naively (e.g., i.i.d. `purchase_cost ~ Uniform(0.3p, 0.8p)`, `salvage_value = 0`, and a hardcoded `$15,000` budget) introduces three structural flaws:

1. **Single-period vs. multi-period cost mismatch:** Setting `salvage_value` $v_i = 0$ in a newsvendor solver treats 100% of unsold units at the end of each review period as a total write-off ($C_{o,i} = c_i$), pulling target service levels down near ~55%, whereas a multi-period retail simulator carries leftover inventory forward to the next day and only charges daily holding cost $h_i$.
2. **Absence of retail category and velocity structure:** In brick-and-mortar retail, wholesale margins, spoilage rates, and stockout penalties vary systematically across departments (`FOODS` vs. `HOUSEHOLD` vs. `HOBBIES`) and across item velocity/intermittency tiers, while wholesale cost is predominantly SKU-consistent across stores.
3. **Scale-dependent dollar budgets:** A fixed dollar budget does not generalize across stores of different sizes (`CA_3` vs. `WI_1`), SKU subsamples (`100` vs. `3,049` SKUs), or lead-time regimes (`L = 2` vs. `L = 7` days).

---

## 2. Mathematical Alignment: Multi-Product Newsvendor vs. Multi-Period Simulation

In [`src/probabilistic_modeling/inventory/newsvendor.py`](../src/probabilistic_modeling/inventory/newsvendor.py), given DDLT distributions $F_{i,t}$ over exposure window $L_i + R$, selling price $p_{i,t}$, unit purchase cost $c_i$, shortage goodwill penalty $b_i$, salvage value $v_i$, and shared procurement budget $B$, the Lagrangian relaxation with shadow price of capital $k \ge 0$ yields the critical fractile:

$$
\alpha_{i,t}(k) = \operatorname{clip}\!\left(\frac{p_{i,t} - c_i(1 + k) + b_i}{p_{i,t} - v_i + b_i},\, 0,\, 1\right), \qquad q_{i,t}(k) = F_{i,t}^{-1}\!\big(\alpha_{i,t}(k)\big)
$$

In the multi-period lost-sales replenishment simulator ([`src/probabilistic_modeling/inventory/simulation.py`](../src/probabilistic_modeling/inventory/simulation.py)) with review period $R$ (`cycle_time`):
- **Underage cost ($C_{u,i,t}$):** Losing 1 unit of demand forfeits current gross margin $(p_{i,t} - c_i)$ plus customer goodwill penalty $b_i$:
  $$
  C_{u,i,t} = (p_{i,t} - c_i) + b_i
  $$
- **Per-cycle overage cost ($C_{o,i}$):** Carrying 1 extra unit of safety stock through a review cycle of $R$ days does *not* destroy $c_i$; the unit carries forward into the next cycle and incurs $R$ days of daily holding/spoilage/space cost $h_i$:
  $$
  C_{o,i} = h_i R
  $$

Setting the effective salvage value to the carry-over value of leftover inventory:

$$
v_i = \max(0,\, c_i - h_i R)
$$

substitutes directly into `solve_multi_product_newsvendor` without altering solver mechanics:

$$
\alpha_{i,t}(k) = \operatorname{clip}\!\left(\frac{(p_{i,t} - c_i + b_i) - k\,c_i}{(p_{i,t} - c_i + b_i) + h_i R},\, 0,\, 1\right)
$$

- **When unconstrained ($k = 0$):** $\alpha_{i,t}(0) = \frac{C_{u,i,t}}{C_{u,i,t} + C_{o,i}}$, targeting each SKU's multi-period cost-minimizing quantile.
- **When capital-constrained ($k > 0$):** Each item's numerator is penalized by $-k\,c_i$ (the shadow opportunity cost of tying up $c_i$ dollars of working capital), rationing low margin-to-cost items first while protecting high-margin / high-goodwill items.
- **Loss-leader / deep-clearance safety:** If a dynamic retail markdown ever reduces $p_{i,t}$ such that $p_{i,t} - c_i(1 + k) + b_i \le 0$ (or $p_{i,t} - v_i + b_i \le 0$), both `attach_dynamic_economics` and `solve_multi_product_newsvendor` assign $\alpha_{i,t}(k) = 0$ directly.

---

## 3. Hierarchical Retail Generative Model

```mermaid
flowchart LR
    A["Training Sales & Prices<br/>(day <= train_end_day)"] --> B["Causal SBC Regime, Velocity<br/>& Reference Price p_ref"]
    B --> C["Dept Priors + 'Turns vs. Earns'<br/>SKU Draws (m_i, h_i, b_i)"]
    C --> D["State Logistics Jitter<br/>& Salvage Bridge v_i = c_i - h_i R"]
    D --> E["Dynamic M5 sell_price_{i,s,t}<br/>Joined at Decision Time"]
    A --> F["Trailing Empirical DDLT<br/>Quantiles at alpha_i(0)"]
    D --> F
    F --> G["Model-Independent Store<br/>Budgets B_s(beta)"]
```

All parameters are calibrated strictly on historical observations with `day <= train_end_day` to guarantee **zero look-ahead leakage**.

### 3.1 Dynamic M5 Selling Price vs. Causal Reference Cost

- **Dynamic selling price ($p_{i,s,t}$):** During optimization and simulation, M5's observed time-varying `sell_price` is preserved dynamically per `(store_id, item_id, day)`. Missing pre-launch prices fall back to `sell_price_ref`.
- **Causal wholesale cost ($c_{i,s}$):** Computed from each SKU's training-window median positive price (`sku_price_ref`), multiplied by $(1 - m_i)$ and a small state-level logistics factor $\epsilon_{\text{state}} \sim \mathcal{N}(0, \sigma_{\text{state}}^2)$ across `CA`, `TX`, and `WI`, and clamped at $c_{i,s} \le 0.92 \min(p^{\text{ref}}_{i,s}, p^{\text{train\_min}}_{i,s})$.
- **Realistic promotional dynamics:** Because $c_{i,s}$ is anchored to regular baseline price while $p_{i,s,t}$ fluctuates dynamically, temporary retail rollbacks naturally compress unit margin $(p_{i,s,t} - c_{i,s})$ even as promotional demand forecasts rise.

### 3.2 Department Gross-Margin Priors & "Turns vs. Earns" Coupling

Baseline SKU gross margins $m_i = (p^{\text{ref}}_i - c_i) / p^{\text{ref}}_i$ are drawn from rescaled $\operatorname{Beta}(\alpha, \beta)$ priors calibrated to big-box / supermarket category hierarchy (`DEFAULT_DEPARTMENT_PRIORS`):

| Department | Retail Archetype | Margin Prior $[m_{\min}, m_{\max}]$ | Daily Holding Rate $[h_{\min}, h_{\max}]/c$ | Goodwill Rate $[b_{\min}, b_{\max}]/p_{\text{ref}}$ |
| :--- | :--- | :---: | :---: | :---: |
| `FOODS_3` | Staple high-turn grocery | `20% – 29%` | `2.0% – 5.5%` | `16% – 34%` |
| `FOODS_1` | Refrigerated / perishable foods | `25% – 35%` | `2.5% – 6.5%` | `8% – 20%` |
| `FOODS_2` | Frozen / specialty packaged foods | `24% – 34%` | `1.8% – 4.5%` | `10% – 22%` |
| `HOUSEHOLD_1` | Fast-moving consumables (paper/cleaning) | `25% – 35%` | `1.4% – 3.5%` | `14% – 28%` |
| `HOUSEHOLD_2` | Durable household hardware & storage | `34% – 48%` | `1.8% – 4.5%` | `5% – 15%` |
| `HOBBIES_1` | Higher-ticket toys, sports & hobbies | `38% – 55%` | `2.2% – 5.5%` | `3% – 12%` |
| `HOBBIES_2` | Seasonal, craft & novelty long-tail | `42% – 58%` | `3.5% – 8.5%` | `0% – 8%` |

Within each department, let $u_i \in [0, 1]$ denote SKU $i$'s training unit-velocity percentile rank (`0` = slowest C-item, `1` = fastest A-item). We apply a **"Turns vs. Earns"** tilt $\Delta m_i = \tau_{\text{vel}}(0.5 - u_i)$ so high-turn traffic builders operate on slightly tighter percentage margins while slow-moving C-items carry higher percentage margins to justify shelf space.

### 3.3 Daily Holding, Shelf-Space & Perishability Cost

Pure financial interest (~20–30%/yr $\approx 0.06\text{--}0.08\%$/day) would push every unconstrained critical fractile above `0.995`. In physical retail stores with daily replenishment ($R = 1$), carrying extra stock incurs **scarce shelf/backroom space opportunity cost, daily restocking labor, damage/shrinkage, spoilage, and fad obsolescence**. Intermittent SKUs with high zero-demand frequency $z_i$ receive an additional space/obsolescence multiplier $1 + (\gamma_{\text{interm}} - 1) z_i$, placing unconstrained critical fractiles across operationally realistic ranges (`~0.82 – 0.97` in `retail_realistic`).

### 3.4 Customer Walk-Away / Goodwill Shortage Penalty

Beyond immediate lost gross margin $(p_{i,s,t} - c_{i,s})$, stocking out on staple A-items risks basket abandonment and store switching. Each SKU's base goodwill rate is amplified by $1 + (\gamma_{\text{goodwill}} - 1)\,u_i^{1.5}$, concentrating goodwill penalties on high-velocity `FOODS_3` and `HOUSEHOLD_1` staples while keeping discretionary `HOBBIES_2` penalties near zero.

### 3.5 Causal, Scale-Free Working-Capital Store Budgets

Budgets are parameterized by a dimensionless **Budget Tightness Multiplier** $\beta \in \{\infty, 0.95, 0.80, 0.65\}$ applied to a **model-independent causal reference budget** $B^{\text{ref}}_s$:

$$
B_s(\beta) = \beta \cdot B^{\text{ref}}_s, \qquad B^{\text{ref}}_s = \sum_{i \in s} c_{i,s}\,\hat{S}^{\text{ref}}_{i,s}
$$

where $\hat{S}^{\text{ref}}_{i,s}$ is the empirical $\alpha_{i,s}(0)$-quantile of rolling $\lceil \mathbb{E}[L_{i,s}] + R \rceil$-day demand sums over the trailing `budget_window` (default 56) training days.

> [!IMPORTANT]
> **Fairness across competing models:** $B_s(\beta)$ depends *only* on training history, lead-time exposure, and scenario economics—never on a candidate model's predictions. Every forecasting model (GLM, Hurdle GLM, CatBoost, Empirical, King's) competes under the exact same dollar budget $B_s(\beta)$.

---

## 4. Experimental Scenario Suite (5 Worldviews $\times$ 4 Budget Regimes)

| Scenario Name | Calibration & Structure | Target $\alpha_i(0)$ Range | Experimental Purpose |
| :--- | :--- | :---: | :--- |
| **`homogeneous_control`** | Uniform 35% margin, 10% goodwill, and analytically solved daily holding rate across all SKUs ($\alpha_0 \equiv 0.90$). | Exact `0.900` (at $p_{\text{ref}}$) | **Ablation control:** At $\beta = \infty$ and static reference prices, Newsvendor equals 90th-percentile fixed-quantile DDLT *identically*, isolating cost heterogeneity vs. budget rationing. |
| **`retail_realistic`** | Full Walmart/ARTS department priors, velocity-margin tilt, perishable `FOODS` & intermittent `HOBBIES` holding, A-item goodwill. | `~0.83 – 0.96` | **Core omni-category benchmark** for realistic retail cost & profit evaluation. |
| **`perishable_high_holding`** | $2.8\times$ daily spoilage/holding rates, $-3\%$ margin shift, $0.2\times$ goodwill penalties. | `~0.68 – 0.88` | **Overage stress test:** Penalizes over-forecasting and discrete `+1` ceiling dead-stock bloat on intermittent/lumpy items. |
| **`service_critical_high_penalty`** | $+5\%$ margin shift, $2.0\times$ walk-away goodwill penalties, $0.4\times$ holding rates. | `~0.95 – 0.99` | **Upper-tail stress test:** Evaluates 95th–99th percentile DDLT tail calibration where Gaussian rules under-buffer skewed demand. |
| **`high_contrast_portfolio`** | 50/50 bimodal mix of low-margin/high-holding staples vs. high-margin/high-goodwill flagships. | Wide (`~0.69 – 0.98`) | **Capital-allocation stress test:** Maximizes the gain of Lagrangian shadow-price allocation over uniform service-level policies when $\beta < 1$. |

**Budget Tightness Grid (`DEFAULT_BUDGET_TIGHTNESS_GRID`):**
- $\beta = \infty$ (`unconstrained`): Pure SKU-level cost minimization ($k = 0$).
- $\beta = 0.95$ (`tightness_95pct`): Mild working-capital discipline; trims lowest margin-to-cost safety buffers.
- $\beta = 0.80$ (`tightness_80pct`): Moderate capital rationing across categories.
- $\beta = 0.65$ (`tightness_65pct`): Severe capital / shelf-space crunch; prioritizes high return-on-capital SKUs.

### 4.1 Realized Diagnostics on M5 (`CA_1`, `TX_1`, `WI_1`, `train_end_day = 1913`, `seed = 42`)

| Scenario | SKU-Stores | Mean Gross Margin | Mean Daily Holding Rate | Mean Goodwill Penalty (\$) | $\alpha_0$ `p05` | $\alpha_0$ Median | $\alpha_0$ `p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `homogeneous_control` | 9,147 | 35.0% | 7.69% | \$0.45 | `0.9000` | `0.9000` | `0.9000` |
| `retail_realistic` | 9,147 | 36.7% | 7.08% | \$0.79 | `0.8722` | `0.9285` | `0.9672` |
| `perishable_high_holding` | 9,147 | 34.2% | 12.32% | \$0.14 | `0.6791` | `0.8265` | `0.9236` |
| `service_critical_high_penalty` | 9,147 | 41.0% | 3.19% | \$1.14 | `0.9535` | `0.9747` | `0.9879` |
| `high_contrast_portfolio` | 9,147 | 41.4% | 6.42% | \$0.79 | `0.6739` | `0.9753` | `0.9892` |

Category & SBC-regime structure inside `retail_realistic` (`seed = 42`):
- **By Category:** `FOODS` (`31.0%` margin, median $\alpha_0 = 0.916$), `HOUSEHOLD` (`37.9%` margin, \$0.97 goodwill, median $\alpha_0 = 0.941$), `HOBBIES` (`49.1%` margin, `9.26%` holding rate, median $\alpha_0 = 0.926$).
- **By SBC Regime ("Turns vs. Earns"):** Fast-moving `smooth` items carry tight margins (`26.9%`), lower holding rates (`5.92%`), and higher critical fractiles (median `0.934`), whereas slow-moving `intermittent` items carry higher percentage margins (`38.1%`) alongside higher shelf-space/obsolescence rates (`7.09%`).
- **Causal Store Budgets (`short_concentrated`, $\mathbb{E}[L]+R = 3.1$ days):** `CA_1` $B_{\text{ref}} = \$57{,}435$ (vs. \$25,398 expected cycle COGS), `WI_1` $B_{\text{ref}} = \$46{,}414$ (\$16,192 cycle COGS), and `TX_1` $B_{\text{ref}} = \$41{,}234$ (\$16,694 cycle COGS)—demonstrating why store-adaptive budgets are essential instead of a flat \$15,000 cap.

---

## 5. Accrual Operational Cost vs. Cash-Flow P&L Metrics

Over a finite simulation horizon (e.g., 28 test days), raw cash-flow procurement spend (`order_placed * purchase_cost`) charges full unit cost $c_i$ for replenishment orders placed near Day 28 that remain in ending on-hand or in-transit pipeline stock. To ensure policies are evaluated without end-of-window inventory buildup distortion, [`InventorySimulator`](../src/probabilistic_modeling/inventory/simulation.py) computes both **Cash-Flow P&L** and **Accrual Operational Cost** metrics automatically whenever price and cost columns are present:

| Trajectory Column | Summary KPI Column | Formula & Meaning |
| :--- | :--- | :--- |
| `holding_cost` | `total_holding_cost` | $h_{i} \cdot \text{closing\_inv}_{i,t}$ — daily carry, space, and spoilage cost (Overage Cost). |
| `lost_margin_cost` | `total_lost_margin_cost` | $\max(0, p_{i,t} - c_i) \cdot \text{lost\_sales}_{i,t}$ — forfeited gross margin on unfulfilled demand (`0` if `allow_backlog=True`). |
| `shortage_cost` | `total_shortage_cost` | $b_i \cdot \text{lost\_sales}_{i,t}$ — customer goodwill / walk-away penalty. |
| `underage_cost` | `total_underage_cost` | `lost_margin_cost + shortage_cost` — total economic stockout cost $C_{u,i,t} \cdot \text{lost\_sales}_{i,t}$. |
| **`operational_cost`** | **`total_operational_cost`** | **`holding_cost + underage_cost` — primary cost metric minimized by cost-optimal policies (lower is better).** |
| `cogs_sold` | `total_cogs_sold` | $c_i \cdot \text{sold}_{i,t}$ — accrual cost of goods sold. |
| **`accrual_profit`** | **`total_accrual_profit`** | `revenue - cogs_sold - holding_cost - shortage_cost` — clean accrual net profit unaffected by Day-28 pipeline orders. |
| `net_profit` | `total_profit` | `revenue - purchase_spend - holding_cost - shortage_cost` — cash-flow net profit. |

---

## 6. Code & CLI Usage

### 6.1 Generating M5 Scenario Tables from the CLI

```powershell
# Generate all 5 scenarios (seeds 42, 43, 44) across CA_1, TX_1, WI_1 using causal training cutoff day <= 1913:
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913

# Generate across all 10 M5 stores:
python scripts/generate_m5_economic_scenarios.py --stores all --train-end-day 1913
```

Outputs written to `data/synthetic_data/economic_scenarios/`:
- `sku_economics_<scenario>_seed<seed>.parquet`: Per-`(store_id, item_id)` parameters.
- `store_budgets_<scenario>_seed<seed>.parquet`: Per-`(store_id, budget_tightness)` causal dollar budgets.
- `all_scenarios_summary.csv`: Overall, category (`FOODS`, `HOBBIES`, `HOUSEHOLD`), and SBC regime (`smooth`, `erratic`, `intermittent`, `lumpy`) summary statistics.
- `all_store_budgets.csv`: Consolidated store budget table across scenarios and seeds.

### 6.2 Python Workflow: Solving Multi-Product Newsvendor & Evaluating Cost

```python
from probabilistic_modeling import (
    generate_economic_scenario,
    simulate_inventory,
)

# 1. Generate causal unit economics & store budgets on the section's training window:
econ_bundle = generate_economic_scenario(
    sales_df=sales_slice,
    prices_df=raw_prices_slice,
    scenario="retail_realistic",
    seed=42,
    train_end_day=section.train_end_day,
    cycle_time=1,
    lead_time=lead_time_map,
    lead_time_keys=["store_id", "cat_id"],
)

# 2. Attach unit economics + dynamic M5 sell_price onto DDLT prediction rows:
ddlt_with_econ = econ_bundle.attach_to_panel(
    ddlt_predictions_df,
    prices_df=raw_prices_slice,
    cycle_time=1,
)

# 3. Look up identical store dollar budgets for a chosen tightness level (e.g. beta = 0.80):
budgets_80 = {
    st: econ_bundle.get_store_budget(st, budget_tightness=0.80)
    for st in ddlt_with_econ["store_id"].unique()
}

# 4. Solve daily per-store multi-product newsvendor & simulate multi-period replenishment:
sim_res = simulate_inventory(
    ddlt_with_econ,
    lead_time=lead_time_map,
    lead_time_keys=["store_id", "cat_id"],
    cycle_time=1,
    policy="newsvendor",
    budget=budgets_80,
    warmup_days=14,
    group_cols=["store_id", "day"],
)

print(sim_res.summary_df[[
    "fill_rate",
    "cycle_service_level",
    "total_holding_cost",
    "total_underage_cost",
    "total_operational_cost",
    "total_accrual_profit",
]])
```
