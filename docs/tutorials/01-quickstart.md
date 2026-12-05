# Tutorial 01 — 5-Minute Quickstart

> **What you'll learn:** How to build a leak-free panel (`DiscreteTimeSeries`), train a probabilistic forecaster, inspect prediction outputs, compute Demand During Lead Time (DDLT), and simulate an inventory policy.  
> **Prerequisites:** OptiStock installed ([Getting Started](../getting-started.md)).  
> **Time:** ~10 min

This tutorial walks step-by-step through the complete OptiStock pipeline on a lightweight synthetic retail dataset (2 stores × 20 items × 400 days).

---

## 1. Create a synthetic retail panel

OptiStock works on **long-format** DataFrames: one row per `(series, period)` with non-negative integer demand.

```python
import numpy as np
import pandas as pd

def make_demo_data(n_stores=2, n_items=20, n_days=400, seed=0):
    """Synthetic daily retail panel: weekly seasonality, item-level scale, some slow movers."""
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    calendar_df = pd.DataFrame({
        "day": days,
        "date": dates,
        "wday": ((dates.dayofweek + 2) % 7) + 1,   # 1 = Saturday .. 7 = Friday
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
print(sales_df.head())
```

---

## 2. Build a leak-free `DiscreteTimeSeries`

[`DiscreteTimeSeries`](../../src/probabilistic_modeling/time_series.py) balances the panel, computes lagged and rolling features strictly from past periods (`<= t - 1`), creates multi-horizon targets `target_t_plus_0 .. target_t_plus_{H-1}`, and masks any training target that would leak into the test window.

```python
from probabilistic_modeling import DiscreteTimeSeries

ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    lags=(1, 7, 14),             # past demand lags (log1p-scaled)
    rolling_windows=(7, 28),     # 1-step-shifted trailing rolling means
    num_future_targets=7,        # forecast 7 daily horizons (t+0 .. t+6)
    num_test_periods=28,         # hold out the last 28 periods for backtesting
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

print("Feature columns:", ts.feature_cols)
print("Target columns:", ts.target_cols)
```

---

## 3. Fit a probabilistic forecaster and inspect predictions

We start with `GLMForecaster` (fast, interpretable Poisson / Negative-Binomial count regressions per group and horizon).

```python
from probabilistic_modeling import GLMForecaster

forecaster = GLMForecaster(train_groups=["store_id"])
forecaster.fit(ts)

predictions = forecaster.predict(ts)
print(
    predictions[["store_id", "item_id", "day", "target_t_plus_0", "target_t_plus_0_mu", "actual", "pred"]].head()
)

# Overall multi-horizon WMAPE on the 28-day test set:
wmape = predictions["abs_diff"].sum() / predictions["actual"].sum()
print(f"Test WMAPE: {wmape:.4f}")
```

What `predict()` added:
- `target_t_plus_<h>_mu` and `target_t_plus_<h>_alpha`: predicted mean and NB2 dispersion for every horizon $h = 0 \dots 6$.
- `actual`, `pred`, `under_diff`, `over_diff`, `abs_diff`: cumulative accuracy columns summed strictly over non-missing realized horizons.

---

## 4. Propagate forecasts into Demand During Lead Time (DDLT)

Next, define each store's stochastic supplier lead time as a `DiscreteDistribution` and compute exact DDLT distributions over `lead_time + cycle_time`:

```python
from probabilistic_modeling import DiscreteDistribution, compute_lead_time_demand

lead_time = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),  # mean 3 days, min 1
    "S2": DiscreteDistribution.from_parametric("poisson", (3.0, 1)),  # mean 4 days, min 1
}

ddlt_df = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,                # daily review
    return_distribution=True,
    pred_first_period=False,     # compute DDLT across all 28 test decision periods
)

# Inspect the first row's DDLT distribution:
d0 = ddlt_df["demand_distribution"].iloc[0]
print(f"First item-day DDLT: mean={d0.mean():.2f}, q95={int(d0.quantile(0.95))}")
```

---

## 5. Simulate a 95% service-level inventory policy

Feed `ddlt_df` directly into `simulate_inventory` to measure realized **fill rate**, **cycle service level**, and **average on-hand inventory** over the 28-day test window:

```python
from probabilistic_modeling import simulate_inventory

sim = simulate_inventory(
    ddlt_df,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    policy="quantile",
    service_level=0.95,
    ts_id_cols=["store_id", "item_id"],
    n_mc_simulations=50,
    random_seed=42,
)

print(sim.summary_df[["fill_rate", "cycle_service_level", "stockout_frequency", "avg_on_hand", "avg_closing_inv"]])
```

---

## Next steps

- Bring your own CSV/Parquet data, prices, and promotions: [Tutorial 02 — Your Own Data](02-your-own-data.md)
- Try CatBoost, XGBoost, hurdle GLMs, and regime routers: [Tutorial 04 — Models](04-models.md)
- Compare DDLT against King's formula and newsvendor policies: [Tutorial 07 — Inventory Simulation](07-inventory-simulation.md)
