# Inventory & Decision Layer Guide

Reference for Demand During Lead Time (DDLT) computation, target-inventory policies, multi-product newsvendor optimization, and multi-period inventory simulation.

## Contents

1. [DDLT computation (`compute_lead_time_demand` & `DDLTCalculator`)](#1-ddlt-computation-compute_lead_time_demand--ddltcalculator)
2. [Target-inventory policies (`ReplenishmentPolicy` & `resolve_target_inventory`)](#2-target-inventory-policies-replenishmentpolicy--resolve_target_inventory)
3. [Multi-product newsvendor solvers](#3-multi-product-newsvendor-solvers)
4. [Multi-period inventory simulation (`InventorySimulator` / `simulate_inventory`)](#4-multi-period-inventory-simulation-inventorysimulator--simulate_inventory)
5. [Simulation result & KPI reference (`compute_simulation_kpis`)](#5-simulation-result--kpi-reference-compute_simulation_kpis)

---

## 1. DDLT computation (`compute_lead_time_demand` & `DDLTCalculator`)

Sources: [`time_series.py`](../../src/opti_stock/time_series.py), [`ddlt.py`](../../src/opti_stock/ddlt.py)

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

## 2. Target-inventory policies (`ReplenishmentPolicy` & `resolve_target_inventory`)

Sources: [`inventory/policies.py`](../../src/opti_stock/inventory/policies.py), [`inventory/simulation.py`](../../src/opti_stock/inventory/simulation.py)

Target order-up-to levels `target_inventory` can be configured cleanly with composable `ReplenishmentPolicy` strategy objects (recommended) or legacy string names:

| Strategy class | Legacy string | How `target_inventory` is computed |
|---|---|---|
| `QuantilePolicy(service_level=0.95, rounding="auto")` | `"quantile"` | $\tau$-quantile of `demand_distribution` (`DiscreteDistribution` or `ContinuousQuantileDistribution`). Supports per-regime `service_level` and `rounding` dicts (`REGIME_ADAPTIVE_ROUNDING`). |
| `KingsPolicy(service_level=0.95, window=56, method="trailing", rounding="auto")` | `"kings"` | Classical King's formula (`compute_kings_target_inventory`) combining trailing, seasonal, or model moments via $\mu_D + z_\alpha \sigma_D$. |
| `ForecastKingsPolicy(service_level=0.95, window=56, method="trailing", rounding="auto")` | `"forecast_kings"` | Sums forward-looking multi-horizon point forecasts (`target_t_plus_<h>_mu`) over $E[L] + R$ periods for **cycle stock**, paired with King's normal **safety stock** $z_\alpha \sigma_D$. |
| `NewsvendorPolicy(budget=..., constraints=None, x_min=None, case_pack=None, shelf_life=None, solver="exact", opt_method="auto", rounding="auto")` | `"newsvendor"` / `"newsvendor_kings"` / `"newsvendor_forecast_kings"` | Solves the per-group multi-constraint newsvendor problem (`A @ x <= b`, Type-1 MOQ floor `x >= x_min`, `case_pack` multiples, and `shelf_life` perishability) via compiled Numba ODA coordinate 1D binary searches + zero-SOS2 HiGHS LP/MILP (`solver="exact"`, `"kings"`, or `"forecast_kings"`). |
| `PrecomputedPolicy()` | `"precomputed"` | Uses an existing `target_inventory` column directly. |
| `AutoPolicy(service_level=0.95, budget=None)` | `"auto"` | Uses `target_inventory` if present; else `NewsvendorPolicy` if `budget` and economic columns exist; else `QuantilePolicy`. |

- **`rounding="auto"`**: defaults to discrete integer rounding (`"ceil"` for exact quantile/newsvendor, `"round"` for King's) when `quantity_dtype="int"`, and continuous `"none"` (`float64`) when `quantity_dtype="float"`.
- **`REGIME_ADAPTIVE_ROUNDING`**: preset dict mapping SBC regimes to `"round"` on intermittent/lumpy SKUs and `"ceil"` on smooth/erratic SKUs.

---

## 3. Multi-product newsvendor solvers

Source: [`inventory/newsvendor.py`](../../src/opti_stock/inventory/newsvendor.py)

- **`solve_constrained_newsvendor(demand_distributions, selling_price, purchase_cost, shortage_penalty, salvage_value=None, *, A=None, b=None, available_budget=None, x_min=None, x_max=None, case_pack=None, shelf_life_distributions=None, holding_cost=None, method="auto", ...)`**:
  Standalone and integrated convex newsvendor solver returning a `NewsvendorResult(x, status, is_feasible, expected_cost, expected_profit, dual_variables, constraint_lhs, constraint_slack, max_violation, method_used, message)`:
  - **Multi-resource linear constraints**: $A x \le b$ (budget, shelf space, cold-storage weight, pallet slots) plus Type-1 MOQ floor $x \ge x_{\min}$, optional upper cap $x \le x_{\max}$, and `case_pack` multiples.
  - **Infeasibility detection**: certifies infeasibility when $x_{\text{lb}} > x_{\text{ub}}$ or $A x \le b$ cannot be satisfied, returning `status="infeasible"`, `is_feasible=False` (or raising `ValueError` when `raise_on_infeasible=True`).
  - **Shelf-life perishability**: accepts per-item demand-during-shelf-life distributions (`shelf_life_distributions`) and carry-over `holding_cost` to penalize expected expiration $(c_i - v_i) \mathbb{E}[(x_i - D_i^{\text{SL}})^+]$. Build $D_i^{\text{SL}}$ via `build_shelf_life_distribution(...)` or `compute_shelf_life_demand(df, shelf_life=..., clt_threshold=30)` (exact convolution with `best_fit` fallback for $1 \le L_i < \text{clt\_threshold}$, and $O(1)$ CLT `GaussianDemandDistribution` for $L_i \ge \text{clt\_threshold}$).
  - **Solver methods (`method`)**: `"auto"` (upfront $O(MN)$ checks, 1D Numba bisection for $M=1, A \ge 0$, compiled Numba **Optimal Distribution Algorithm (ODA)** via Moreau-Yosida $\eta$-smoothed 1D coordinate binary searches for $M \ge 2, A \ge 0$, and zero-SOS2 HiGHS LP/MILP for mixed-sign constraints or coarse case-pack knapsack refinement), `"oda"` (pure Numba ODA; `"lagrangian"` accepted as alias), or `"highs"` (2-pass coarse-to-unit-step HiGHS LP/MILP, zero SOS2 variables needed). Every optimal `NewsvendorResult` includes a certified `dual_lower_bound` and `optimality_gap`.
- **`solve_constrained_newsvendor_kings(mu_ddlt, sigma_king, selling_price, purchase_cost, shortage_penalty, salvage_value=None, *, A=None, b=None, ...)`**: multi-constraint Gaussian King's / Forecast-King's newsvendor solver returning a `NewsvendorResult` (also integrated into `NewsvendorPolicy(solver="kings" | "forecast_kings", constraints=..., x_min=..., case_pack=..., shelf_life=...)`).
- **`solve_multi_product_newsvendor(demand_distributions, selling_price, purchase_cost, shortage_penalty, available_budget, salvage_value=None, quantile_rounding="ceil")`**: fast single-budget Lagrangian shadow-price bisection $\sum_i c_i q_i(k) \le B$.
- **`solve_multi_product_newsvendor_kings(...)`**: identical single-budget Lagrangian interface backed by King's Gaussian DDLT moments $(\mu_D, \sigma_D)$.
- **High-throughput matrix solvers**: for large scenario/budget sweeps, pack DDLT distributions once into `PackedDDLTBundle.from_distributions(...)` (flat CSR array) and call `solve_packed_newsvendor_matrix(...)` or `solve_kings_newsvendor_matrix(...)` in Numba.

See [Multi-Constraint Newsvendor Optimization](../theory/constrained-newsvendor.md) for the complete Lagrangian relaxation, incremental-delta LP/MILP formulation, and hybrid solver architecture; [Inventory Math](../theory/inventory-math.md) for DDLT and periodic-review foundations; and [Synthetic Economics](../theory/synthetic-economics.md) for unit-economics generation.

---

## 4. Multi-period inventory simulation (`InventorySimulator` / `simulate_inventory`)

Source: [`inventory/simulation.py`](../../src/opti_stock/inventory/simulation.py)

`simulate_inventory(...)` wraps `InventorySimulator(...).run(...)` and executes Numba-parallel (`prange`) replenishment trajectories. On each period $t$:

1. **Arrivals**: in-transit orders scheduled to arrive on period $t$ enter on-hand inventory (`on_hand_before_demand`).
2. **Demand fulfillment**: realized demand (`demand_col`, default `"target_t_plus_0"`) is served from on-hand stock. Unmet demand becomes `lost_sales` (`allow_backlog=False`, default) or accumulates as backlog (`allow_backlog=True`).
3. **Review & ordering**: every `cycle_time` periods, the policy computes inventory position (`on_hand + in_transit - backlog`) and places an order `max(0, target_inventory - inventory_position)` scheduled to arrive after a sampled (or expected) lead time.
4. **Warm-up slicing**: if `warmup_periods > 0`, the first `warmup_periods` periods run with full replenishment physics so pipelines reach steady state, and are then excluded from KPI summaries.

| Key parameter | Default | Meaning |
|---|---|---|
| `lead_time` / `lead_time_keys` | `1` / `None` | Stochastic lead-time distribution(s) or deterministic integer |
| `cycle_time` | `1` | Review interval $R$ in periods |
| `policy` | `"auto"` | `ReplenishmentPolicy` instance (e.g. `QuantilePolicy(0.95)`, `NewsvendorPolicy(budget=500)`) or legacy string name |
| `quantity_dtype` | `"int"` | `"int"` (discrete `int64` units), `"float"` (continuous `float64` quantities such as kg/liters), or `"auto"` (inferred from demand values) |
| `min_order_qty` / `moq_mode` | `0` / `"top_up"` | Minimum Order Quantity on **order placed** $q_{i,t}$ (scalar or column name). `moq_mode`: `"top_up"` (`0` or $\ge \text{MOQ}$ by topping up), `"skip"` (`0` or $\ge \text{MOQ}$ by waiting until deficit $\ge \text{MOQ}$), or `"always"` ($\ge \text{MOQ}$ on every review period). |
| `case_pack` / `order_multiple` | `None` / `0` | Case-pack / lot-size multiple on **order placed** $q_{i,t}$ (`case_pack_rounding`: `"ceil"`, `"nearest"`, or `"floor"`). |
| `reorder_point` | `None` | Optional scalar or column name for `(R, s, S)` reorder threshold $s_i$ |
| `service_level` | `0.95` | Target quantile $\tau$ (scalar or per-regime dict) |
| `budget` | `None` | Optional purchasing budget passed through to `NewsvendorPolicy` / `AutoPolicy` during target-inventory resolution. The multi-period simulation trajectory itself runs unconstrained by budget (avoiding conflicts with supplier `min_order_qty` and `case_pack`) and records `pipeline_value` (`(on_hand_before_demand + in_transit_end) * purchase_cost`) as a diagnostic column. |
| `shelf_life` / `shelf_life_policy` | `None` / `"fifo"` | Optional perishability horizon in periods (scalar or per-item column; `0`/`None` = non-perishable). Default depletion is Numba-compiled `"fifo"` (`FIFODepletionPolicy()`); users can supply a custom `ShelfLifeDepletionPolicy` subclass or `callable(cohorts, needed) -> sold`. |
| `initial_inventory` | `"target_period_0"` | Initial stock: `"target_period_0"` (or alias `"target_day_0"`), `"zero"`, scalar, or per-item array |
| `warmup_periods` | `0` | Burn-in periods excluded from KPIs: integer `>= 0` or `"auto"` (`max(L) + cycle_time`; `warmup_days` accepted as alias) |
| `lead_time_mode` | `"sample"` | `"sample"` (stochastic draws), `"mean"` (rounded mean), or `"median"` (rounded median) |
| `holding_cost_per_unit` | `0.0` | Scalar holding cost per unit-period or name of a column in `df` (when `unit_holding_cost` is absent) |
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
| `total_expired` / `waste_rate` | Units expired at end of shelf life and `total_expired / (total_sold + total_expired)` |
| `total_spoilage_cost` | $\sum \max(0, c_i - v_i) \cdot \text{expired}_{i,t}$ |
| `total_holding_cost` | $\sum h_i \cdot \text{closing\_inv}_{i,t}$ |
| `total_lost_margin_cost` | $\sum \max(0, p_{i,t} - c_i) \cdot \text{lost\_sales}_{i,t}$ |
| `total_shortage_cost` | $\sum b_i \cdot \text{lost\_sales}_{i,t}$ |
| `total_underage_cost` | `total_lost_margin_cost + total_shortage_cost` |
| `total_operational_cost` | `total_holding_cost + total_underage_cost + total_spoilage_cost` (primary accrual cost metric) |
| `total_accrual_profit` | `total_revenue - total_cogs_sold - total_holding_cost - total_shortage_cost - total_spoilage_cost` |
| `total_profit` / `profit_margin_pct` | Cash-flow net profit (`revenue - purchase_spend - holding - shortage`) and margin % |
