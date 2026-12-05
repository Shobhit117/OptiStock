# Tutorial 02 — Forecasting Your Own Sales Data

> **What you'll learn:** How to reshape real sales data into OptiStock's long panel, handle missing days, product launches, and intermittent SKUs, attach external price and promotion tables (including future-known covariates), and choose between backtest and production modes.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md).  
> **Time:** ~15 min

---

## 1. Reshape wide data to a long panel

Many ERP and spreadsheet exports are **wide** (one column per day). OptiStock expects a **long** DataFrame with one row per `(series_id, period)`.

```python
import numpy as np
import pandas as pd

# Example wide table: rows = SKUs, columns = dates
wide_df = pd.DataFrame({
    "store_id": ["S1", "S1"],
    "item_id": ["SKU_A", "SKU_B"],
    "2025-01-01": [4, 0],
    "2025-01-02": [6, 1],
    "2025-01-03": [3, 0],
})

long_df = wide_df.melt(
    id_vars=["store_id", "item_id"],
    var_name="date",
    value_name="demand",
)
long_df["date"] = pd.to_datetime(long_df["date"])
long_df["demand"] = long_df["demand"].astype(int)
print(long_df.head())
```

---

## 2. Handle missing days, product launches, and intermittent items

Real retail tables rarely have every `(SKU, day)` row populated:

- **Missing zero-sale days**: `DiscreteTimeSeries` automatically constructs the full Cartesian product of unique `ts_id_cols × periods` and fills missing entries with `default_value=0`.
- **Pre-launch zeros**: if a SKU launched halfway through the dataset, pass `trim_leading_zeros=True` so leading zeros before its first positive sale do not bias its mean, variance, or SBC demand regime.
- **Intermittent panels**: pass `include_zero_freq=True` to add trailing zero-frequency and `log_periods_since_last_sale` features, and `downsample_zeros_frac=0.2` (or `None` to keep all rows) to speed up training on sparse panels.
- **Native categoricals vs. one-hot**: set `use_one_hot_encoding=True` for `GLMForecaster` and `use_one_hot_encoding=False` for `CatBoostQuantileForecaster` / `XGBoostQuantileForecaster`.

```python
from probabilistic_modeling import DiscreteTimeSeries

# Build a 200-day panel with a late-launching SKU and an external price/promo table
rng = np.random.default_rng(1)
dates = pd.date_range("2024-06-01", periods=200, freq="D")
rows = []
for i in range(10):
    d = rng.poisson(2.5 if i < 7 else 0.3, size=len(dates))
    if i == 9:
        d[:80] = 0  # SKU launched on day 81
    rows.append(pd.DataFrame({
        "store_id": "S1",
        "item_id": f"ITEM_{i+1:03d}",
        "date": dates,
        "demand": d,
    }))
sales_df = pd.concat(rows, ignore_index=True)

ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="date",
    var_col="demand",
    to_datetime=True,
    lags=(1, 7, 14),
    rolling_windows=(7, 28),
    num_future_targets=14,       # must cover max(lead_time) + cycle_time
    num_test_periods=28,         # backtest mode (set 0 for production)
    include_zero_freq=True,
    include_trend_features=True,
    trim_leading_zeros=True,
    downsample_zeros_frac=0.2,
    use_one_hot_encoding=False,
)
```

---

## 3. Attach external covariates (prices, promotions) with future leads

Use `ts.add_feature(...)` to join external tables. Covariates that are **known in advance** (scheduled prices, planned promotions, holidays) are attached via **negative lags** (`lags=(-1, -2, ...)`):

```python
# External price & promo table extending 14 days BEYOND sales_df (for future leads)
future_dates = pd.date_range("2024-06-01", periods=214, freq="D")
ext_rows = []
for i in range(10):
    base_price = 5.0 + i
    promo = ((future_dates.day >= 25) & (future_dates.day <= 28)).astype(int)
    price = base_price * (1.0 - 0.15 * promo)
    ext_rows.append(pd.DataFrame({
        "store_id": "S1",
        "item_id": f"ITEM_{i+1:03d}",
        "date": future_dates,
        "sell_price": price,
        "is_promo": promo,
    }))
ext_df = pd.concat(ext_rows, ignore_index=True)

# Future-known lags for horizons h = 1..13 (h=0 is attached automatically)
lead_lags = tuple(-h for h in range(1, 14))

ts.add_feature(
    ext_df,
    feature_col="sell_price",
    join_on=["store_id", "item_id"],
    lags=lead_lags,
    rolling_windows=(7, 28),
)
ts.add_feature(
    ext_df,
    feature_col="is_promo",
    join_on=["store_id", "item_id"],
    lags=lead_lags,
)

# Calendar features directly from the datetime period_col
cal_df = pd.DataFrame({"date": future_dates, "dow": future_dates.dayofweek})
ts.add_calendar_features(cal_df, day_of_week_col="dow", future_horizons=tuple(range(1, 14)))

print("Total engineered features:", len(ts.feature_cols))
```

---

## 4. Backtest mode vs. production mode

| Mode | `num_test_periods` | When to use |
|---|---|---|
| **Backtest** | `> 0` (e.g. `28`) | Evaluating models, calibrating DDLT, running inventory simulations. Training rows whose future targets cross into the test window are masked automatically. |
| **Production** | `0` | Training on 100% of available history to generate live forecasts from the latest observed period (`ts.end_period`). |

---

## 5. Data-quality checklist before training

- [ ] `demand` is non-negative integer counts (returns/negative adjustments handled before ingestion).
- [ ] `num_future_targets` is at least `max(lead_time) + cycle_time` so DDLT uses forecasts rather than falling back to stationary historical distributions.
- [ ] External tables (`calendar_df`, `ext_df`) extend at least `num_future_targets` periods past the latest sales date in production mode.
- [ ] No duplicate `(ts_id_cols, period_col)` rows in `sales_df` (aggregate duplicates first with `.groupby(...).sum()`).

## Next steps

- Add rich calendar, annual-lag, and festival-lift blocks: [Tutorial 03 — Feature Engineering](03-feature-engineering.md)
- Save your fitted model and run nightly production inference: [Tutorial 05 — Save, Load & Production](05-save-load-production.md)
