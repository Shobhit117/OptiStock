# Tutorial 07 — Inventory Policies & Multi-Period Simulation

> **What you'll learn:** How to compare service-level DDLT quantile policies, classical King's formula, hybrid ML forecast + King's (`forecast_kings`), warm-up burn-in, lost sales vs. backorders, and Monte Carlo KPI bands using `simulate_inventory`.  
> **Prerequisites:** [Tutorial 06 — Lead-Time Demand](06-lead-time-demand.md).  
> **Time:** ~15 min

A better forecast only matters if it improves real inventory decisions: higher fill rate at the same stock level, or less stock at the same fill rate. `simulate_inventory` lets you test policies head-to-head under identical lead-time realizations.

---

## 1. Prepare forecasts and DDLT on the demo panel

We use a 42-period test window so we can run a **14-period steady-state warm-up** (`warmup_periods=14`) and measure KPIs cleanly on the remaining 28 periods.

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    XGBoostMeanForecaster,
    compute_lead_time_demand,
    simulate_inventory,
)

def make_demo_data(n_stores=2, n_items=20, n_days=420, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    calendar_df = pd.DataFrame({
        "day": days,
        "date": dates,
        "wday": ((dates.dayofweek + 2) % 7) + 1,
    })
    weekly = np.array([1.3, 1.2, 0.9, 0.9, 0.95, 1.0, 1.1])
    rows = []
    for s in range(n_stores):
        for i in range(n_items):
            base = rng.gamma(shape=1.5, scale=2.0)
            mu = base * weekly[calendar_df["wday"].to_numpy() - 1]
            rows.append(pd.DataFrame({
                "store_id": f"S{s+1}",
                "item_id": f"ITEM_{i+1:03d}",
                "day": days,
                "demand": rng.poisson(mu),
            }))
    return pd.concat(rows, ignore_index=True), calendar_df

sales_df, calendar_df = make_demo_data()

ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=14,
    num_test_periods=42,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

# Fit a probabilistic hurdle GLM for exact DDLT
glm = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
glm.fit(ts)

# Fit a fast mean-only XGBoost forecaster for hybrid forecast_kings
xgb_mean = XGBoostMeanForecaster(
    xgboost_params={"num_boost_round": 200, "max_depth": 4, "device": "cpu", "verbose_eval": False}
)
xgb_mean.fit(ts)
xgb_mean_preds = xgb_mean.predict(ts)

# Skewed / disrupted lead time
lead_time = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),
    "S2": DiscreteDistribution(pmf=np.array([0.70, 0.10, 0.05, 0.05, 0.10]), min_value=2, bin_size=1),
}

ddlt_df = compute_lead_time_demand(
    ts,
    glm,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
)
```

---

## 2. Compare three replenishment policies at 95% service level

Using the same `random_seed=42` ensures all policies experience the exact same stochastic lead-time draws (Common Random Numbers):

```python
from probabilistic_modeling import REGIME_ADAPTIVE_ROUNDING

common_sim = dict(
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    service_level=0.95,
    ts_id_cols=["store_id", "item_id"],
    warmup_periods=14,
    random_seed=42,
)

# Policy 1: Exact DDLT quantile (with regime-adaptive rounding)
sim_ddlt = simulate_inventory(
    ddlt_df,
    policy="quantile",
    quantile_rounding=REGIME_ADAPTIVE_ROUNDING,
    **common_sim,
)

# Policy 2: Classical King's formula (trailing 56-day mean & std)
sim_kings = simulate_inventory(
    ddlt_df,
    policy="kings",
    history=sales_df,
    kings_window=56,
    kings_rounding="round",
    **common_sim,
)

# Policy 3: Hybrid ML forecast cycle stock + King's safety stock
sim_fk = simulate_inventory(
    xgb_mean_preds,
    policy="forecast_kings",
    history=sales_df,
    kings_window=56,
    kings_rounding="round",
    **common_sim,
)

summary = pd.concat([
    sim_ddlt.summary_df.assign(policy="ddlt_glm_hurdle"),
    sim_kings.summary_df.assign(policy="kings_trailing"),
    sim_fk.summary_df.assign(policy="forecast_kings_xgb"),
], ignore_index=True)

print(summary[["policy", "fill_rate", "cycle_service_level", "avg_on_hand", "avg_closing_inv", "inventory_turnover"]].to_string(index=False))
```

---

## 3. Trace an inventory vs. fill-rate tradeoff curve

Comparing policies at a single nominal quantile (`0.95`) can be misleading because different policies achieve slightly different fill rates. Sweep across service levels to compare their **Pareto frontier** (stock required for the same realized fill rate):

```python
curve_rows = []
for sl in (0.80, 0.90, 0.95, 0.99):
    for name, df_in, pol, extra in [
        ("ddlt_glm_hurdle", ddlt_df, "quantile", {"quantile_rounding": "ceil"}),
        ("kings_trailing", ddlt_df, "kings", {"history": sales_df, "kings_rounding": "round"}),
    ]:
        res = simulate_inventory(
            df_in,
            lead_time=lead_time,
            lead_time_keys=["store_id"],
            cycle_time=1,
            policy=pol,
            service_level=sl,
            ts_id_cols=["store_id", "item_id"],
            warmup_periods=14,
            random_seed=42,
            **extra,
        )
        r = res.summary_df.iloc[0]
        curve_rows.append({
            "policy": name,
            "target_sl": sl,
            "fill_rate": r["fill_rate"],
            "csl": r["cycle_service_level"],
            "avg_on_hand": r["avg_on_hand"],
        })

print(pd.DataFrame(curve_rows).to_string(index=False))
```

---

## 4. Lost sales vs. backorders & Monte Carlo uncertainty bands

- Set `allow_backlog=True` to model backorders (unmet demand waits for the next shipment) instead of lost sales (`allow_backlog=False`, default).
- Set `n_mc_simulations=100` to run 100 Numba-parallel lead-time replications and inspect `sim.mc_summary_df` for mean and quantile bands of `fill_rate` and `avg_on_hand`.
- Inspect `sim.trajectory_df` for any single item to audit day-by-day arrivals, orders, stockouts, and closing stock.

```python
sim_mc = simulate_inventory(
    ddlt_df,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    policy="quantile",
    service_level=0.95,
    ts_id_cols=["store_id", "item_id"],
    warmup_periods=14,
    allow_backlog=False,
    n_mc_simulations=100,
    random_seed=42,
)
print(
    sim_mc.mc_summary_df[
        sim_mc.mc_summary_df["metric"].isin(["fill_rate", "cycle_service_level", "avg_on_hand"])
    ].to_string(index=False)
)
```

---

## Next steps

- Incorporate unit economics, margins, holding costs, and store budgets: [Tutorial 08 — Economics & Multi-Product Newsvendor](08-economics-newsvendor.md)
- Complete policy and KPI reference: [Inventory Guide](../guides/inventory.md)
- See full 9,147-SKU M5 policy benchmark results: [Experiments Summary](../EXPERIMENTS.md)
