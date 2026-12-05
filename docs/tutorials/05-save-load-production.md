# Tutorial 05 — Save, Load & Production Forecasting

> **What you'll learn:** How to save any fitted OptiStock forecaster as a self-contained directory bundle, reload it in a fresh process with `load_forecaster`, score new raw data with `predict_from_raw` (replaying feature engineering automatically), and compute live DDLT targets.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md) and [Tutorial 02 — Your Own Data](02-your-own-data.md).  
> **Time:** ~12 min

In production, you typically **train once** (e.g., weekly) and **predict daily** on fresh sales history without keeping the original training DataFrame in memory. OptiStock's forecaster bundles make that a two-line workflow.

---

## 1. Train in production mode (`num_test_periods=0`) and save a bundle

When `num_test_periods=0` (`num_test_days=0` is accepted as an alias), OptiStock trains on the entire available history. Calling `forecaster.save(out_dir)` writes:
- `forecaster_meta.json`: model class, column names, and configuration.
- `feature_spec.json`: complete `TimeSeriesFeatureSpec` (lags, rolling windows, calendar specs, external feature specs, and `FeatureBlock` configs).
- `series_metadata.csv`: per-series overdispersion flags, SBC regimes, and historical fallback distributions learned at training time.
- Model weights (`.csv` for GLMs, `.cbm` for CatBoost, `.ubj` for XGBoost).

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import DiscreteTimeSeries, GLMForecaster

def make_demo_data(n_stores=2, n_items=15, n_days=300, seed=0):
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

# Simulate training on days 1..280, with calendar extending to day 300
full_sales, full_cal = make_demo_data(n_days=300)
train_sales = full_sales[full_sales["day"] <= 280].copy()

ts_prod = DiscreteTimeSeries(
    train_sales,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    lags=(1, 7, 14),
    rolling_windows=(7, 28),
    num_future_targets=7,
    num_test_periods=0,          # production mode: train on all 280 periods
)
ts_prod.add_calendar_features(full_cal, day_of_week_col="wday", future_horizons=(1, 2, 3, 4, 5, 6))

forecaster = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
forecaster.fit(ts_prod)

bundle_dir = forecaster.save("artifacts/prod_glm_v1")
print("Saved bundle to:", bundle_dir)
```

---

## 2. Reload in a fresh batch job and score new raw data

In a separate script or nightly job, call `load_forecaster(bundle_dir)` (it auto-detects GLM, CatBoost, XGBoost, count GBT, router, or empirical bundles) and pass the latest raw sales + calendar to `predict_from_raw(...)`:

```python
from probabilistic_modeling import load_forecaster

loaded = load_forecaster("artifacts/prod_glm_v1")

# Suppose 7 new days of sales have arrived (days 1..287).
# Pass enough trailing history to cover max(lags, rolling_windows) — e.g. last 60 days:
recent_sales = full_sales[(full_sales["day"] >= 220) & (full_sales["day"] <= 287)].copy()

# Forecast from the latest observed period (day 287) for the next 7 days:
live_preds = loaded.predict_from_raw(
    recent_sales,
    calendar_dfs=[full_cal],
    period=287,
)
print(live_preds[["store_id", "item_id", "day", "target_t_plus_0_mu", "target_t_plus_1_mu"]].head())
```

> [!IMPORTANT]
> If your model uses `AnnualLagBlock` or `EventLiftBlock`, pass at least `400 * max(anchor_years)` days of trailing history to `predict_from_raw` so annual anchors are populated.

---

## 3. Go straight from raw data to live DDLT and stock targets

Use `loaded.transform(...)` followed by `loaded.compute_ddlt(...)` to produce live order-up-to levels directly from raw tables:

```python
from probabilistic_modeling import DiscreteDistribution

transformed_ts = loaded.transform(recent_sales, calendar_dfs=[full_cal])

lead_time = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),
    "S2": DiscreteDistribution.from_parametric("poisson", (3.0, 1)),
}

live_ddlt = loaded.compute_ddlt(
    transformed_ts,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
    period=287,
)
live_ddlt["target_q95"] = [int(d.quantile(0.95)) for d in live_ddlt["demand_distribution"]]
print(live_ddlt[["store_id", "item_id", "day", "target_q95"]].head())
```

---

## 4. Production best practices

- **Version bundles by training cutoff date** (e.g. `artifacts/xgb_2026_12_01/`) so you can roll back cleanly if live calibration drifts.
- **External feature tables**: if you registered external features via `ts.add_feature(...)`, pass `external_dfs=[price_df, promo_df]` in the exact same order to `predict_from_raw(...)` and `transform(...)`.
- **Re-training cadence**: re-fit weekly or monthly as new SKUs launch and seasonal regimes shift; `series_metadata.csv` is frozen at training time, so brand-new SKUs added after training will only get series-specific metadata on the next re-train.

## Next steps

- Understand how `TimeSeriesFeatureSpec` and bundles work internally: [Architecture Guide](../guides/architecture.md)
- Monitor live calibration with PIT and coverage: [Tutorial 09 — Evaluation](09-evaluation.md)
