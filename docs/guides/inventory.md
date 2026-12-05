# Inventory & Decision Layer Guide

Reference for Demand During Lead Time (DDLT) computation, target-inventory policies, multi-product newsvendor optimization, and multi-period inventory simulation.

## Contents

1. [DDLT computation (`compute_lead_time_demand` & `DDLTCalculator`)](#1-ddlt-computation-compute_lead_time_demand--ddltcalculator)
2. [Target-inventory policies (`resolve_target_inventory`)](#2-target-inventory-policies-resolve_target_inventory)
3. [Multi-product newsvendor solvers](#3-multi-product-newsvendor-solvers)
4. [Multi-period inventory simulation (`InventorySimulator` / `simulate_inventory`)](#4-multi-period-inventory-simulation-inventorysimulator--simulate_inventory)
5. [Simulation result & KPI reference (`compute_simulation_kpis`)](#5-simulation-result--kpi-reference-compute_simulation_kpis)

---

## 1. DDLT computation (`compute_lead_time_demand` & `DDLTCalculator`)

Sources: [`time_series.py`](../../src/probabilistic_modeling/time_series.py), [`ddlt.py`](../../src/probabilistic_modeling/ddlt.py)

`compute_lead_time_demand(ts, model_data, lead_time, lead_time_keys, cycle_time, ...)` dispatches to `forecaster.compute_ddlt(...)` and propagates daily/periodic forecast distributions through a stochastic lead time $L$ plus a deterministic review period $R$ (`cycle_time`).

| Parameter | Default | Meaning |
|---|---|---|
| `ts` | — | `DiscreteTimeSeries`, DataFrame, or `None` (when passing `df=`) |
| `model_data` | — | Fitted `ProbabilisticForecaster` instance (or raw GLM/CatBoost/XGBoost model object) |
| `lead_time` | — | Single `DiscreteDistribution` or `dict` mapping `lead_time_keys` values → `DiscreteDistribution` |
| `lead_time_keys` | — | Grouping columns mapping rows to `lead_time` dict (e.g. `["store_id"]` or `["store_id", "cat_id"]`; `None` if scalar) |
| `cycle_time` | — | Review period $R \ge 1$ (in panel periods, e.g. `1` for daily review, `7` for weekly) |
| `service_levels` | `None` | Optional DataFrame with a `service_level` column (used when `return_distribution=False`) |
| `return_distribution` | `False` | `True`: attach full `DiscreteDistribution` objects in `demand_distribution`; `False`: compute target quantiles directly |
| `pred_first_period` | `True` | `True`: score only the earliest decision period in `gdf` (single-origin decision); `False`: compute DDLT across every decision period in `gdf` (for multi-period simulation & calibration). `pred_first_day` is accepted as an alias. |
| `max_service_level` | `None` | Tightens daily support truncation tolerance via `support_tol_for_service_level` for high-quantile / high-margin use |

**Fallback beyond forecast horizon**: if $\max(L) + R$ exceeds the model's `num_future_targets`, `DDLTCalculator` fills remaining periods from each series' pre-fitted historical fallback distribution (`series_metadata_`).

---

## 2. Target-inventory policies (`resolve_target_inventory`)

Source: [`inventory/simulation.py`](../../src/probabilistic_modeling/inventory/simulation.py)

`resolve_target_inventory(df, policy="auto", ...)` computes integer order-up-to levels `target_inventory` on each `(item, period)` row:

| Policy | Requirements on `df` / args | How `target_inventory` is computed |
|---|---|---|
| `"quantile"` | `demand_distribution` (DDLT) + `service_level` | $\tau$-quantile of the exact DDLT PMF (`quantile_rounding="ceil"`, `"round"`, or per-regime dict such as `REGIME_ADAPTIVE_ROUNDING`). Also accepts per-regime `service_level` dicts. |
| `"kings"` | `history` + `lead_time` + `cycle_time` + `service_level` | Classical King's formula (`compute_kings_target_inventory`): trailing (`kings_window=56`) or seasonal (`kings_method="seasonal"`) mean $\hat{\mu}$ and std $\hat{\sigma}$ combined via normal approximation $\mu_D + z_\alpha \sigma_D$, rounded with `kings_rounding` (`"round"`, `"ceil"`, or regime dict). |
| `"forecast_kings"` | Forecast mean columns (`target_t_plus_<h>_mu`) + `history` + `lead_time` | Hybrid policy (`compute_forecast_kings_target_inventory`): sums ML multi-horizon means over $E[L] + R$ periods for **cycle stock**, plus King's normal **safety stock** $z_\alpha \sigma_D$. |
| `"newsvendor"` | `demand_distribution` + `sell_price`, `purchase_cost`, `shortage_penalty` (optional `salvage_value`) + `budget` | Solves the daily per-group budget-constrained multi-product newsvendor via Lagrangian bisection (`solve_multi_product_newsvendor`). |
| `"precomputed"` | Existing `target_inventory` column | Uses precomputed targets directly (for custom external policies). |
| `"auto"` | — | Uses `target_inventory` if present; else `"newsvendor"` if `budget` and economic columns exist; else `"quantile"`. |

**`REGIME_ADAPTIVE_ROUNDING`**: a preset dict mapping SBC regimes to rounding modes — uses `"round"` on sparse/intermittent/lumpy SKUs (avoiding discrete `+1` ceiling dead-stock bloat) and `"ceil"` on smooth/erratic SKUs.

---

## 3. Multi-product newsvendor solvers

Source: [`inventory/newsvendor.py`](../../src/probabilistic_modeling/inventory/newsvendor.py)

- **`solve_multi_product_newsvendor(demand_distributions, selling_price, purchase_cost, shortage_penalty, available_budget, salvage_value=None, quantile_rounding="ceil")`**: solves the Lagrangian relaxation over shadow price $k \ge 0$ via bisection so total procurement spend $\sum_i c_i q_i(k) \le B$.
- **`solve_multi_product_newsvendor_kings(...)`**: identical Lagrangian interface backed by King's Gaussian DDLT moments $(\mu_D, \sigma_D)$ for fair apples-to-apples comparisons against exact DDLT newsvendor.
- **High-throughput matrix solvers**: for large scenario/budget sweeps, pack DDLT distributions once into `PackedDDLTBundle.from_distributions(...)` (flat CSR array) and call `solve_packed_newsvendor_matrix(...)` or `solve_kings_newsvendor_matrix(...)` in Numba.

See [Inventory Math](../theory/inventory-math.md) for the complete Lagrangian derivation and [Synthetic Economics](../theory/synthetic-economics.md) for unit-economics generation.

---

## 4. Multi-period inventory simulation (`InventorySimulator` / `simulate_inventory`)

Source: [`inventory/simulation.py`](../../src/probabilistic_modeling/inventory/simulation.py)

`simulate_inventory(...)` wraps `InventorySimulator(...).run(...)` and executes Numba-parallel (`prange`) replenishment trajectories. On each period $t$:

1. **Arrivals**: in-transit orders scheduled to arrive on period $t$ enter on-hand inventory (`on_hand_before_demand`).
2. **Demand fulfillment**: realized demand (`demand_col`, default `"target_t_plus_0"`) is served from on-hand stock. Unmet demand becomes `lost_sales` (`allow_backlog=False`, default) or accumulates as backlog (`allow_backlog=True`).
3. **Review & ordering**: every `cycle_time` periods, the policy computes inventory position (`on_hand + in_transit - backlog`) and places an order `max(0, target_inventory - inventory_position)` scheduled to arrive after a sampled (or expected) lead time.
4. **Warm-up slicing**: if `warmup_periods > 0`, the first `warmup_periods` periods run with full replenishment physics so pipelines reach steady state, and are then excluded from KPI summaries.

| Key parameter | Default | Meaning |
|---|---|---|
| `lead_time` / `lead_time_keys` | `1` / `None` | Stochastic lead-time distribution(s) or deterministic integer |
| `cycle_time` | `1` | Review interval $R$ in periods |
| `policy` | `"auto"` | `"quantile"`, `"kings"`, `"forecast_kings"`, `"newsvendor"`, `"precomputed"`, `"auto"` |
| `service_level` | `0.95` | Target quantile $\tau$ (scalar or per-regime dict) |
| `budget` | `None` | Purchasing budget (scalar or dict per group) for `"newsvendor"` |
| `initial_inventory` | `"target_period_0"` | Initial stock: `"target_period_0"` (or alias `"target_day_0"`), `"zero"`, scalar, or per-item array |
| `warmup_periods` | `0` | Burn-in periods excluded from KPIs (`warmup_days` accepted as alias) |
| `lead_time_mode` | `"sample"` | `"sample"` (stochastic draws) or `"expected"` (fixed rounded mean) |
| `allow_backlog` | `False` | `False` = lost sales; `True` = backorders |
| `n_mc_simulations` | `0` | Number of Monte Carlo lead-time replications for KPI confidence bands |
| `lead_times` | `None` | Optional pre-sampled lead-time matrix (enables Common Random Numbers across competing policies) |
| `freq` / `holding_cost_rate_unit` | `"D"` / `"period"` | Granularity-aware holding-cost scaling (`"day"` auto-scales to `freq`) |

---

## 5. Simulation result & KPI reference (`compute_simulation_kpis`)

`simulate_inventory` returns an `InventorySimulationResult` with:
- `trajectory_df`: period-by-period item trajectories (`demand`, `sold`, `lost_sales`, `order_placed`, `arrivals`, `on_hand_before_demand`, `closing_inv`, `in_transit_end`, plus financial columns when economics are attached).
- `summary_df`: single-row overall KPI summary.
- `item_summary_df`: per-item KPIs.
- `group_summary_df`: per-`group_cols` KPIs (if `group_cols` provided).
- `mc_summary_df`: Monte Carlo distribution of KPIs across replications (if `n_mc_simulations > 0`).
- `.summarize(group_cols=[...])`: re-aggregate KPIs on any grouping columns.

| KPI column | Definition |
|---|---|
| `fill_rate` | `total_sold / total_demand` (volume service level) |
| `cycle_service_level` | `1 - stockout_frequency` (fraction of item-periods with zero lost sales) |
| `stockout_frequency` | Fraction of item-periods with `lost_sales > 0` |
| `avg_on_hand` / `avg_closing_inv` | Mean on-hand stock before / after demand |
| `avg_in_transit` | Mean end-of-period pipeline inventory |
| `inventory_turnover` | `total_sold / avg_closing_inv` |
| `total_holding_cost` | $\sum h_i \cdot \text{closing\_inv}_{i,t}$ |
| `total_lost_margin_cost` | $\sum \max(0, p_{i,t} - c_i) \cdot \text{lost\_sales}_{i,t}$ |
| `total_shortage_cost` | $\sum b_i \cdot \text{lost\_sales}_{i,t}$ |
| `total_underage_cost` | `total_lost_margin_cost + total_shortage_cost` |
| `total_operational_cost` | `total_holding_cost + total_underage_cost` (primary accrual cost metric) |
| `total_accrual_profit` | `total_revenue - total_cogs_sold - total_holding_cost - total_shortage_cost` |
| `total_profit` / `profit_margin_pct` | Cash-flow net profit (`revenue - purchase_spend - holding - shortage`) and margin % |
