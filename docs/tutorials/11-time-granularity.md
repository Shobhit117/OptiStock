# Tutorial 11 — Non-Daily Data & Time Granularities

> **What you'll learn:** How to forecast and simulate weekly, monthly, hourly, or 30-minute demand panels using `TimeGranularity`, `freq=`, `IntradayFeatureBlock`, and granularity-aware holding-cost rates.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md) and [Tutorial 03 — Feature Engineering](03-feature-engineering.md).  
> **Time:** ~12 min

OptiStock defaults to daily panels (`freq="D"`), but [`TimeGranularity`](../../src/probabilistic_modeling/time_granularity.py) lets you work natively at **sub-daily** (`"h"`, `"30min"`, `"15min"`, `"2h"`), **super-daily** (`"W"`, `"MS"`, `"ME"`, `"7D"`), or abstract unitless (`"step"`) resolutions.

---

## 1. Inspecting a `TimeGranularity`

Use `parse_time_granularity` to see how OptiStock interprets any frequency string:

```python
from probabilistic_modeling import parse_time_granularity

for f in ["D", "h", "30min", "W", "MS", "step"]:
    g = parse_time_granularity(f)
    print(
        f"{f:5s} -> freq={g.freq:5s} | periods_per_day={g.periods_per_day:6.2f} "
        f"| seasonal={g.seasonal_periods} | primary={g.primary_seasonal_period}"
    )
```

> [!NOTE]
> Sub-daily frequencies must divide a 24-hour day (`86400` seconds) evenly (e.g., `"h"`, `"2h"`, `"30min"`, `"15min"`, `"10min"`).

---

## 2. Hourly / sub-daily panels with `IntradayFeatureBlock`

On sub-daily data, demand exhibits strong **diurnal** (hour-of-day) and **weekly-diurnal** (same hour on the same weekday) patterns, alongside daily calendar/event effects.

- `DiscreteTimeSeries(..., freq="h")` automatically builds a gap-free period grid (`complete_periods=True` by default for non-daily frequencies).
- `IntradayFeatureBlock` computes `hour_of_day`, `minute_of_hour` (when step < 1h), diurnal Fourier harmonics (`tod_sin_k`, `tod_cos_k`), weekly harmonics (`tow_sin_k`, `tow_cos_k`), optional `is_active_hour`, and leak-free trailing same-slot means (`slot_mean_<w>d`, `weekslot_mean_<m>w`).
- Daily blocks (`CalendarFeatureBlock`, `AnnualLagBlock`, `EventLiftBlock`) stay on a daily calendar axis and map onto each target timestamp `t + h` automatically!

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
    simulate_inventory,
)
from probabilistic_modeling.features import (
    CalendarDimension,
    CalendarFeatureBlock,
    GregorianCalendar,
    IntradayFeatureBlock,
)

# 1. Synthetic hourly demand for 3 items over 45 days (1,080 hours)
rng = np.random.default_rng(7)
timestamps = pd.date_range("2025-01-01 00:00:00", periods=45 * 24, freq="h")
hour = timestamps.hour.to_numpy()
diurnal = np.where((hour >= 9) & (hour < 21), 1.0 + 1.5 * np.sin(np.pi * (hour - 9) / 12.0), 0.1)

rows = []
for i in range(3):
    base = 2.0 + i
    rows.append(pd.DataFrame({
        "store_id": "S1",
        "item_id": f"ITEM_{i+1}",
        "timestamp": timestamps,
        "demand": rng.poisson(base * diurnal),
    }))
hourly_df = pd.concat(rows, ignore_index=True)

# 2. Build an hourly DiscreteTimeSeries (horizons, lags, and test window are in HOURS)
ts_hourly = DiscreteTimeSeries(
    hourly_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="timestamp",
    var_col="demand",
    freq="h",
    lags=(1, 24, 168),             # 1 hour ago, yesterday same hour, last week same hour
    rolling_windows=(24, 168),     # trailing 1 day and 7 days
    num_future_targets=24,         # forecast next 24 hours
    num_test_periods=7 * 24,       # hold out last 7 days (168 hours)
    use_one_hot_encoding=True,
)

# 3. Add IntradayFeatureBlock + daily Gregorian calendar features
ts_hourly.add_feature_block(
    IntradayFeatureBlock(
        fourier_order=2,
        weekly_fourier_order=1,
        active_hours=(9, 21),
        same_slot_windows=(7, 14),
        same_weekslot_weeks=(4,),
    )
)
dim = CalendarDimension([GregorianCalendar()], anchors=(), anchor_years=())
ts_hourly.add_feature_block(CalendarFeatureBlock(dim, columns=["is_weekend"]))

# 4. Fit, compute DDLT (lead time and cycle_time are in HOURS), and simulate
model = GLMForecaster(train_groups=["store_id"])
model.fit(ts_hourly)

# Lead time of 2–6 hours, reviewed every 4 hours
lt_hours = DiscreteDistribution.from_parametric("poisson", (2.0, 2))
ddlt = compute_lead_time_demand(
    ts_hourly,
    model,
    lead_time=lt_hours,
    lead_time_keys=None,
    cycle_time=4,
    return_distribution=True,
    pred_first_period=False,
)

# Pass freq="h" and holding_cost_rate_unit="day" if your holding rate is quoted per day
sim = simulate_inventory(
    ddlt,
    lead_time=lt_hours,
    cycle_time=4,
    policy="quantile",
    service_level=0.95,
    ts_id_cols=["store_id", "item_id"],
    period_col="timestamp",
    freq="h",
    holding_cost_rate=0.001,
    holding_cost_rate_unit="day",
)
print(sim.summary_df[["fill_rate", "cycle_service_level", "avg_on_hand"]])
```

---

## 3. Weekly and monthly (super-daily) panels

For weekly (`freq="W"`) or monthly (`freq="MS"`) data, every period argument (`lags`, `rolling_windows`, `num_future_targets`, `num_test_periods`, `lead_time`, `cycle_time`) is expressed in weeks or months:

```python
weeks = pd.date_range("2022-01-02", periods=130, freq="W")
weekly_df = pd.DataFrame({
    "store_id": "S1",
    "item_id": "SKU_A",
    "week": weeks,
    "demand": rng.poisson(25.0, size=len(weeks)),
})

ts_weekly = DiscreteTimeSeries(
    weekly_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="week",
    var_col="demand",
    freq="W",
    lags=(1, 4, 52),
    rolling_windows=(4, 12),
    num_future_targets=4,          # next 4 weeks
    num_test_periods=8,            # last 8 weeks
)
```

When `CalendarFeatureBlock` is applied to a weekly or monthly panel, daily calendar attributes are aggregated over each period's date span automatically (e.g., holiday counts/fractions across the week).

---

## 4. Key rules to remember

1. **Consistent units everywhere**: when `freq="h"`, lags, rolling windows, horizons, `num_test_periods`, `num_valid_periods`, `max_train_periods`, `lead_time`, `cycle_time`, `kings_window`, and `warmup_periods` are all measured in **periods** (hours).
2. **Holding-cost conversion**: in `simulate_inventory`, `holding_cost_rate_unit="period"` (default) applies `holding_cost_rate` once per period; set `holding_cost_rate_unit="day"` with `freq="h"` or `"W"` to auto-scale a daily holding rate to your panel's step length.
3. **Seasonal baselines**: `EmpiricalQuantileForecaster(method="seasonal", n_seasons=8)` and King's formula default to `granularity.primary_seasonal_period` (e.g. `168` for hourly, `7` for daily, `52` for weekly) unless overridden via `seasonal_period=`.

## Next steps

- Feature block reference: [Feature Engineering Guide](../guides/feature-engineering.md)
- Inventory simulation options: [Inventory Guide](../guides/inventory.md)
