# Tutorial 06 — Demand During Lead Time (DDLT)

> **What you'll learn:** Why lead-time demand requires full distribution convolution, how to build lead-time distributions, compute DDLT from any fitted OptiStock forecaster, inspect DDLT quantiles, and see how review period and lead-time uncertainty shape stock targets.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md).  
> **Time:** ~12 min

When you place a replenishment order today, it does not arrive instantaneously — and you will not order again until the next review period. Your stock must therefore cover cumulative demand over the random exposure window $L + R$ (lead time $L$ plus review period $R$).

---

## 1. Fit a forecaster on the demo panel

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
)

def make_demo_data(n_stores=2, n_items=20, n_days=400, seed=0):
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
    num_test_periods=28,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

forecaster = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
forecaster.fit(ts)
```

---

## 2. Define supplier lead-time distributions

You can specify lead times from a parametric distribution, an explicit PMF, or raw historical shipment delivery logs (`DiscreteDistribution.from_data` or `compute_distribution_dict`):

```python
# Option A: parametric per-store lead times
lead_time_by_store = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),  # mean 3 days, min 1
    "S2": DiscreteDistribution(
        pmf=np.array([0.70, 0.10, 0.05, 0.05, 0.10]),  # bimodal disrupted supplier: 2..6 days
        min_value=2,
        bin_size=1,
    ),
}

# Option B: fit directly from historical shipment logs
# shipment_logs = pd.DataFrame({"store_id": ..., "lead_time": ...})
# lead_time_by_store = compute_distribution_dict(shipment_logs, value="lead_time", keys=["store_id"])

for store, dist in lead_time_by_store.items():
    print(f"{store}: E[L]={dist.mean():.2f} days, std={dist.std():.2f}, max={dist.max} days")
```

---

## 3. Compute exact DDLT distributions

Call `compute_lead_time_demand` with `return_distribution=True` to attach a `DiscreteDistribution` object (`demand_distribution`) to every `(store_id, item_id, day)` test row:

```python
ddlt_df = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time_by_store,
    lead_time_keys=["store_id"],
    cycle_time=1,                # daily review (R = 1)
    return_distribution=True,
    pred_first_period=False,     # compute DDLT across all 28 test decision periods
    max_service_level=0.99,      # ensures support truncation stays safe up to 99% quantiles
)

print("DDLT rows:", len(ddlt_df))
```

---

## 4. Inspect DDLT quantiles vs. a naive `mean × E[L + R]` estimate

For each row, we can query any service-level quantile directly from `demand_distribution`:

```python
sample = ddlt_df.head(5).copy()
sample["ddlt_mean"] = [round(d.mean(), 2) for d in sample["demand_distribution"]]
sample["ddlt_std"] = [round(d.std(), 2) for d in sample["demand_distribution"]]
sample["q50"] = [int(d.quantile(0.50)) for d in sample["demand_distribution"]]
sample["q95"] = [int(d.quantile(0.95)) for d in sample["demand_distribution"]]
sample["q99"] = [int(d.quantile(0.99)) for d in sample["demand_distribution"]]

print(sample[["store_id", "item_id", "day", "ddlt_mean", "ddlt_std", "q50", "q95", "q99"]].to_string(index=False))
```

Notice how `q95` and `q99` are substantially larger than `ddlt_mean` — especially on store `S2`, whose bimodal lead-time tail adds right-skewness that a simple `mean × E[L + R]` calculation misses completely.

---

## 5. Effect of review period (`cycle_time`)

Changing `cycle_time=1` (daily ordering) to `cycle_time=7` (weekly ordering) automatically shifts the exposure window to $L + 7$ days:

```python
ddlt_weekly_review = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time_by_store,
    lead_time_keys=["store_id"],
    cycle_time=7,
    return_distribution=True,
    pred_first_period=False,
)

daily_q95 = np.mean([int(d.quantile(0.95)) for d in ddlt_df["demand_distribution"]])
weekly_q95 = np.mean([int(d.quantile(0.95)) for d in ddlt_weekly_review["demand_distribution"]])
print(f"Average 95% target — daily review (R=1): {daily_q95:.2f} | weekly review (R=7): {weekly_q95:.2f}")
```

---

## 6. Fast target-only mode (`return_distribution=False`)

If you only need a single service-level target per row and want to skip materializing Python `DiscreteDistribution` objects, pass a `service_levels` DataFrame and `return_distribution=False`:

```python
sl_df = ts.df[ts.df["is_test"] == 1][["store_id", "item_id"]].drop_duplicates().copy()
sl_df["service_level"] = 0.95

targets_only = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time_by_store,
    lead_time_keys=["store_id"],
    cycle_time=1,
    service_levels=sl_df,
    return_distribution=False,
    pred_first_period=False,
)
print(targets_only[["store_id", "item_id", "day", "target_inventory"]].head())
```

---

## Next steps

- Check whether your DDLT distributions are calibrated: [Tutorial 09 — Evaluation](09-evaluation.md#5-convolved-ddlt-calibration)
- Turn DDLT into simulated replenishment decisions and compare policies: [Tutorial 07 — Inventory Simulation](07-inventory-simulation.md)
- Read the mathematical derivation: [Inventory Math](../theory/inventory-math.md)
