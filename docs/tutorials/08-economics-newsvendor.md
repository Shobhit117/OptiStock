# Tutorial 08 — Unit Economics & Budgeted Multi-Product Newsvendor

> **What you'll learn:** How to generate causal synthetic unit economics and scale-free store budgets (or plug in your own real economics), solve the budget-constrained multi-product newsvendor policy, and evaluate accrual operational cost.  
> **Prerequisites:** [Tutorial 06 — Lead-Time Demand](06-lead-time-demand.md) and [Tutorial 07 — Inventory Simulation](07-inventory-simulation.md).  
> **Time:** ~15 min

A fixed 95% service level treats a low-margin perishable item and a high-margin staple identically. The **multi-product newsvendor** sets each SKU's target inventory from its own gross margin, holding cost, and stockout penalty — and allocates scarce store working capital via a Lagrangian shadow price when a store budget binds.

---

## 1. Build a demo panel with selling prices and departments

`generate_economic_scenario` uses department priors (`FOODS_1..3`, `HOUSEHOLD_1..2`, `HOBBIES_1..2` — or sensible defaults for custom departments) together with historical sales and selling prices strictly up to `train_end_period` so there is zero leakage.

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
)

def make_demo_retail_data(n_stores=2, n_items=24, n_days=420, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    calendar_df = pd.DataFrame({
        "day": days,
        "date": dates,
        "wday": ((dates.dayofweek + 2) % 7) + 1,
    })
    depts = ["FOODS_3", "HOUSEHOLD_1", "HOBBIES_1"]
    weekly = np.array([1.3, 1.2, 0.9, 0.9, 0.95, 1.0, 1.1])
    sales_rows, price_rows = [], []
    for s in range(n_stores):
        for i in range(n_items):
            dept = depts[i % len(depts)]
            cat = dept.split("_")[0]
            base = rng.gamma(shape=1.5, scale=2.0)
            mu = base * weekly[calendar_df["wday"].to_numpy() - 1]
            price = round(float(rng.uniform(2.5, 18.0)), 2)
            sales_rows.append(pd.DataFrame({
                "store_id": f"S{s+1}",
                "cat_id": cat,
                "dept_id": dept,
                "item_id": f"ITEM_{i+1:03d}",
                "day": days,
                "demand": rng.poisson(mu),
            }))
            price_rows.append(pd.DataFrame({
                "store_id": f"S{s+1}",
                "item_id": f"ITEM_{i+1:03d}",
                "day": days,
                "sell_price": price,
            }))
    return pd.concat(sales_rows, ignore_index=True), pd.concat(price_rows, ignore_index=True), calendar_df

sales_df, prices_df, calendar_df = make_demo_retail_data()

ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "cat_id", "dept_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=14,
    num_test_periods=42,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

forecaster = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
forecaster.fit(ts)

lead_time = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),
    "S2": DiscreteDistribution.from_parametric("poisson", (3.0, 1)),
}
ddlt_df = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
    max_service_level=0.995,
)
```

---

## 2. Generate causal unit economics and store budgets

Use `generate_economic_scenario` on the training window (`period <= train_end_period`), inspect the summary with `summarize_economic_scenario`, and validate invariants with `validate_economic_dataframe`:

```python
from probabilistic_modeling import (
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    generate_economic_scenario,
    summarize_economic_scenario,
    validate_economic_dataframe,
)

train_end_period = int(ts.df.loc[ts.df["is_test"] == 0, "day"].max())

econ_bundle = generate_economic_scenario(
    sales_df=sales_df,
    prices_df=prices_df,
    scenario="retail_realistic",
    seed=42,
    train_end_period=train_end_period,
    cycle_time=1,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
)

print(summarize_economic_scenario(econ_bundle.sku_economics_df).to_string(index=False))
print("Validation report:", validate_economic_dataframe(econ_bundle.sku_economics_df))
```

Notice `DEFAULT_BUDGET_TIGHTNESS_GRID = (inf, 0.95, 0.80, 0.65)`: each store's budget $B_s(\beta) = \beta \cdot B^{\text{ref}}_s$ is computed causally from trailing training history, so every competing forecasting model faces the **exact same** store dollar budget.

---

## 3. Attach economics and simulate across budget tightness levels

Attach SKU unit economics and dynamic daily selling prices onto `ddlt_df`, then run `simulate_inventory(..., policy="newsvendor")` across unconstrained ($\beta = \infty$) and constrained ($\beta = 0.80, 0.65$) budgets:

```python
from probabilistic_modeling import simulate_inventory

ddlt_with_econ = econ_bundle.attach_to_panel(ddlt_df, prices_df=prices_df, cycle_time=1)

cost_rows = []
for beta in DEFAULT_BUDGET_TIGHTNESS_GRID:
    store_budgets = {
        st: econ_bundle.get_store_budget(st, budget_tightness=beta)
        for st in ddlt_with_econ["store_id"].unique()
    }
    sim = simulate_inventory(
        ddlt_with_econ,
        lead_time=lead_time,
        lead_time_keys=["store_id"],
        cycle_time=1,
        policy="newsvendor",
        budget=store_budgets,
        ts_id_cols=["store_id", "item_id"],
        group_cols=["store_id", "day"],   # budget enforced per store per day
        warmup_periods=14,
        random_seed=42,
    )
    r = sim.summary_df.iloc[0]
    cost_rows.append({
        "beta": beta,
        "fill_rate": r["fill_rate"],
        "holding_cost": r["total_holding_cost"],
        "underage_cost": r["total_underage_cost"],
        "operational_cost": r["total_operational_cost"],
        "accrual_profit": r["total_accrual_profit"],
    })

print(pd.DataFrame(cost_rows).to_string(index=False))
```

---

## 4. Plugging in your own real unit economics

You do **not** need `generate_economic_scenario` if you have real business economics. Simply attach these columns to `ddlt_df` before calling `simulate_inventory(..., policy="newsvendor")`:

| Column | Required? | Meaning |
|---|---|---|
| `sell_price` (alias `price`) | Required | Selling price per unit $p_{i,t} > 0$ |
| `purchase_cost` (alias `cost`) | Required | Wholesale / procurement cost $c_i > 0$ |
| `shortage_penalty` (alias `shortage_cost`) | Required | Customer goodwill / walk-away penalty $b_i \ge 0$ |
| `unit_holding_cost` | Recommended | Daily holding cost per unit $h_i \ge 0$ |
| `salvage_value` | Recommended | Effective carry-over salvage value $v_i = \max(0, c_i - h_i R)$ for multi-period alignment |

> [!TIP]
> Always set `salvage_value = np.maximum(0.0, purchase_cost - unit_holding_cost * cycle_time)` in multi-period retail simulations. Leaving `salvage_value = 0` treats every unsold unit at day-end as a 100% write-off (single-period newspaper).

---

## Next steps

- Mathematical alignment between newsvendor and multi-period simulation: [Synthetic Economics Design](../theory/synthetic-economics.md)
- Complete Lagrangian derivation: [Inventory Math](../theory/inventory-math.md)
- Full 9,147-SKU M5 newsvendor cost results: [Experiments Summary](../EXPERIMENTS.md)
