# Tutorial 09 — Forecast Evaluation, PIT Calibration & Rolling-Origin Backtests

> **What you'll learn:** How to evaluate daily forecasts (WMAPE, pinball loss, WSPL, non-randomized discrete PIT), evaluate convolved DDLT calibration, and run a multi-section rolling-origin backtest.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md) and [Tutorial 06 — Lead-Time Demand](06-lead-time-demand.md).  
> **Time:** ~15 min

Point accuracy (WMAPE) alone cannot tell you whether your 95th-percentile stock target is well calibrated. This tutorial walks through OptiStock's full evaluation toolkit.

---

## 1. Fit a model and compute both daily forecasts and DDLT

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
)

def make_demo_data(n_stores=1, n_items=20, n_days=450, seed=0):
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
pred_df = forecaster.predict(ts)
```

---

## 2. Multi-quantile WMAPE and Pinball WMAPE

`evaluate_quantile_wmape` automatically populates quantiles for parametric models and reports per-horizon, pooled (`all_horizons`), and cumulative (`horizon_sum`) metrics:

```python
from probabilistic_modeling import evaluate_quantile_wmape

quantiles = (0.10, 0.50, 0.90, 0.95, 0.99)
wmape_df = evaluate_quantile_wmape(pred_df, target_cols=ts.target_cols, quantiles=quantiles)

print(
    wmape_df[wmape_df["target"].isin(["all_horizons", "horizon_sum"])][
        ["target", "quantile", "wmape", "pinball_wmape", "coverage"]
    ].to_string(index=False)
)
```

---

## 3. Weighted Scaled Pinball Loss (WSPL) stratified by SBC regime

WSPL scales each SKU's pinball loss by its own in-sample naive MAE so slow-moving intermittent SKUs are not drowned out by fast movers:

```python
from probabilistic_modeling import evaluate_wspl

wspl_df = evaluate_wspl(
    pred_df,
    history=ts,
    target_cols=ts.target_cols,
    quantiles=quantiles,
    stratify_by_regime=True,
)
print(wspl_df[["demand_regime_name", "n_series", "wspl"]].to_string(index=False))
```

---

## 4. Daily forecast PIT calibration

Non-randomized discrete PIT checks whether your predicted daily distributions are calibrated (ideal: `pit_mean = 0.5`, `pit_std = 0.2887`, flat decile histogram around `1.0`):

```python
from probabilistic_modeling import evaluate_forecast_pit

pit_res = evaluate_forecast_pit(pred_df, target_cols=ts.target_cols, quantiles=quantiles)
print(pit_res.report())
```

---

## 5. Convolved DDLT calibration

Daily calibration does not automatically guarantee lead-time calibration (for example, positive day-to-day autocorrelation makes convolved DDLT too narrow). Check DDLT directly with `evaluate_ddlt_calibration`:

```python
from probabilistic_modeling import evaluate_ddlt_calibration

lead_time = {"S1": DiscreteDistribution.from_parametric("poisson", (2.5, 1))}
ddlt_df = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
)

ddlt_calib = evaluate_ddlt_calibration(
    ddlt_df,
    history=sales_df,
    lead_time=lead_time,
    ts_id_cols=["store_id", "item_id"],
    lead_time_keys=["store_id"],
    cycle_time=1,
    period_col="day",
    var_col="demand",
)
print(ddlt_calib.report())
print("Trailing rows dropped (incomplete lead-time window):", ddlt_calib.n_dropped)
```

Look closely at `dispersion_ratio` in the report: values close to `1.0` indicate well-calibrated spread, while values noticeably above `1.0` indicate the DDLT distribution is too narrow.

---

## 6. Rolling-origin multi-section backtesting

A single 28-period test split can be noisy or seasonal. Use `build_panel_sections` (or its M5 daily alias `build_m5_sections`) to evaluate across multiple rolling windows:

```python
from probabilistic_modeling import build_panel_sections

sections = build_panel_sections(
    min_period=int(sales_df["day"].min()),
    max_period=int(sales_df["day"].max()),
    train_periods=250,
    test_periods=14,
    step_periods=60,
)

section_scores = []
for sec in sections:
    sub_sales = sales_df[(sales_df["day"] >= sec.train_start_period) & (sales_df["day"] <= sec.test_end_period)]
    sub_cal = calendar_df[(calendar_df["day"] >= sec.train_start_period) & (calendar_df["day"] <= sec.test_end_period)]

    ts_sec = DiscreteTimeSeries(
        sub_sales,
        ts_id_cols=["store_id", "item_id"],
        period_col="day",
        var_col="demand",
        num_future_targets=14,
        num_test_periods=sec.test_periods,
    )
    ts_sec.add_calendar_features(sub_cal, day_of_week_col="wday")
    m = GLMForecaster(train_groups=["store_id"], hurdle=True)
    m.fit(ts_sec)
    p = m.predict(ts_sec)
    wmape = float(p["abs_diff"].sum() / p["actual"].sum())
    section_scores.append({"section": sec.section_id, "test_start": sec.test_start_period, "wmape": round(wmape, 4)})

print(pd.DataFrame(section_scores).to_string(index=False))
```

---

## Next steps

- Full metric definitions and PIT interpretation table: [Evaluation Guide](../guides/evaluation.md)
- Move from calibration to operational stock decisions: [Tutorial 07 — Inventory Simulation](07-inventory-simulation.md)
