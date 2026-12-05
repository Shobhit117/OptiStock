# Tutorial 03 — Feature Engineering with Calendars and Feature Blocks

> **What you'll learn:** How to combine Gregorian, event, and optional Hindu calendars in a `CalendarDimension`, attach pluggable feature blocks to `DiscreteTimeSeries`, compare model accuracy with and without blocks, and verify that saved bundles replay blocks automatically.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md) and [Tutorial 02 — Your Own Data](02-your-own-data.md).  
> **Time:** ~15 min

---

## 1. Build a multi-year demo panel with promotions

Annual lag and event-lift blocks compare today's demand against comparable dates one (or more) years earlier, so we generate **2+ years** (800 days) of synthetic data with a recurring promotion event and weekly seasonality.

```python
import numpy as np
import pandas as pd

def make_demo_data(n_stores=1, n_items=15, n_days=800, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    calendar_df = pd.DataFrame({
        "day": days,
        "date": dates,
        "wday": ((dates.dayofweek + 2) % 7) + 1,
    })
    # Recurring annual sale event (shifts slightly in civil date each year)
    promos_df = pd.DataFrame({
        "date": pd.to_datetime(["2023-11-12", "2024-10-31", "2025-10-20"]),
        "event_name": ["annual_sale", "annual_sale", "annual_sale"],
        "event_type": ["commercial", "commercial", "commercial"],
        "duration_days": [3, 3, 3],
        "is_commercial": [True, True, True],
    })
    promo_dates = set()
    for d0 in promos_df["date"]:
        for k in range(3):
            promo_dates.add(d0 + pd.Timedelta(days=k))
    is_promo = dates.isin(promo_dates).astype(float)

    weekly = np.array([1.3, 1.2, 0.9, 0.9, 0.95, 1.0, 1.1])
    rows = []
    for s in range(n_stores):
        for i in range(n_items):
            cat = "FOODS" if i < 8 else "HOUSEHOLD"
            base = rng.gamma(shape=1.5, scale=2.0)
            lift = 2.2 if cat == "FOODS" else 1.5
            mu = base * weekly[calendar_df["wday"].to_numpy() - 1] * (1.0 + (lift - 1.0) * is_promo)
            rows.append(pd.DataFrame({
                "store_id": f"S{s+1}",
                "cat_id": cat,
                "item_id": f"ITEM_{i+1:03d}",
                "day": days,
                "demand": rng.poisson(mu),
            }))
    return pd.concat(rows, ignore_index=True), calendar_df, promos_df

sales_df, calendar_df, promos_df = make_demo_data()
```

---

## 2. Assemble calendar sources into a `CalendarDimension`

A [`CalendarDimension`](../../src/probabilistic_modeling/features/calendar_dimension.py) merges date-level calendar sources once per date and computes **annual anchors** (`weekday`, `gregorian`, `festival`, and optionally `hindu`) along with event-mismatch context (`event_new`, `event_lost`, `event_match`).

```python
from probabilistic_modeling.features import (
    CalendarDimension,
    EventCalendar,
    GregorianCalendar,
    HinduCalendar,
)

greg = GregorianCalendar(paydays=(1, -1), fourier_order=2)
events = EventCalendar(
    events=promos_df,
    pre_window=5,
    post_window=2,
    track_events=["annual_sale"],
)

# Optional: for Indian retail / lunisolar demand, also include HinduCalendar():
# hindu = HinduCalendar(latitude=19.08, longitude=72.88)
# events = EventCalendar(events=promos_df, hindu_festivals=hindu, track_events=["diwali", "annual_sale"])
# dim = CalendarDimension([greg, hindu, events], anchors=("weekday", "gregorian", "hindu", "festival"), anchor_years=(1,))

dim = CalendarDimension(
    [greg, events],
    anchors=("weekday", "festival"),
    anchor_years=(1,),
)
```

---

## 3. Attach feature blocks to `DiscreteTimeSeries`

Pass `calendar_df=calendar_df` on the **first** block when `period_col` is an integer day index (it tells OptiStock how integer `day` maps to calendar `date`). Subsequent blocks reuse that mapping automatically.

```python
from probabilistic_modeling import DiscreteTimeSeries
from probabilistic_modeling.features import (
    AnnualLagBlock,
    CalendarFeatureBlock,
    DemandStatsBlock,
    EventLiftBlock,
    HierarchyBlock,
)

ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "cat_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
    include_zero_freq=True,
    use_one_hot_encoding=False,  # keep native categoricals for CatBoost / XGBoost
)

# 1. Target-day calendar & event proximity features
cal_cols = ts.add_feature_block(
    CalendarFeatureBlock(
        dim,
        columns=[
            "day_of_week", "is_weekend", "doy_sin_1", "doy_cos_1",
            "days_to_payday", "is_event_day", "event_phase", "days_to_annual_sale",
        ],
    ),
    calendar_df=calendar_df,
)

# 2. Multi-calendar annual lags + event-excluded baselines + mismatch context
annual_cols = ts.add_feature_block(AnnualLagBlock(dim, windows=(7,)))

# 3. Shrunk historical event lift (borrows strength from cat_id)
lift_cols = ts.add_feature_block(EventLiftBlock(dim, hierarchy_col="cat_id"))

# 4. Short-term demand dynamics & category hierarchy
stats_cols = ts.add_feature_block(DemandStatsBlock(windows=(7, 28)))
hier_cols = ts.add_feature_block(HierarchyBlock(level_cols=["cat_id"], windows=(7, 28)))

print("Total feature columns:", len(ts.feature_cols))
print("Sample calendar columns:", cal_cols[:6])
print("Sample lift columns:", lift_cols[:4])
```

Notice that target-day blocks create `<name>` (for horizon $h = 0$) and `<name>_lag_minus_<h>` (for $h = 1 \dots H-1$) and register them in `ts.target_horizon_map`. Global stacked models automatically collapse each family into a single target-day column.

---

## 4. Fit a model and compare against a no-block baseline

```python
from probabilistic_modeling import CatBoostQuantileForecaster, evaluate_quantile_forecasts

# Baseline without feature blocks
ts_base = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "cat_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
    use_one_hot_encoding=False,
)
ts_base.add_calendar_features(calendar_df, day_of_week_col="wday")

cb_params = {"iterations": 200, "depth": 5, "verbose": 0}
m_base = CatBoostQuantileForecaster(quantiles=(0.1, 0.5, 0.9), catboost_params=cb_params)
m_base.fit(ts_base)
pred_base = m_base.predict(ts_base)

m_rich = CatBoostQuantileForecaster(quantiles=(0.1, 0.5, 0.9), catboost_params=cb_params)
m_rich.fit(ts)
pred_rich = m_rich.predict(ts)

wmape_base = pred_base["abs_diff"].sum() / pred_base["actual"].sum()
wmape_rich = pred_rich["abs_diff"].sum() / pred_rich["actual"].sum()
print(f"Baseline WMAPE: {wmape_base:.4f} | With feature blocks: {wmape_rich:.4f}")
```

---

## 5. Automatic replay on save / load

Because every block serializes its configuration (including the `CalendarDimension`, event table, and period→date mapping) into `TimeSeriesFeatureSpec`, loading the saved bundle replays the exact same features on new raw data:

```python
from probabilistic_modeling import load_forecaster

m_rich.save("artifacts/cb_with_blocks")
loaded = load_forecaster("artifacts/cb_with_blocks")

# Pass raw history (>= 400 days so 1-year anchors are populated) without rebuilding blocks:
new_preds = loaded.predict_from_raw(sales_df, period=int(sales_df["day"].max()))
print(new_preds[["store_id", "item_id", "day", "target_t_plus_0_mu"]].head())
```

---

## Common pitfalls

- **Too little history for annual lags**: `AnnualLagBlock` needs more than 365 days of history (at least ~400 days per anchor year). Shorter histories produce `0` with `<anchor>_y1_available = 0`.
- **Adding every calendar column for GLMs**: with `use_one_hot_encoding=True`, high-cardinality categoricals like `event_name` expand into many dummies. Pass an explicit `columns=[...]` list with numeric indicators (`is_event_day`, `event_new`, `event_lost`, `hist_event_lift`) when fitting GLMs.

## Next steps

- Full reference of every calendar column and block parameter: [Feature Engineering Guide](../guides/feature-engineering.md)
- Non-daily data and `IntradayFeatureBlock`: [Tutorial 11 — Time Granularity](11-time-granularity.md)
- Compare all model families on these features: [Tutorial 04 — Models](04-models.md)
