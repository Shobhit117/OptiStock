# Tutorial 04 — Comparing Forecasting Models

> **What you'll learn:** How to fit and compare `GLMForecaster`, zero-hurdle GLM, `CatBoostQuantileForecaster`, `XGBoostQuantileForecaster`, `CatBoostCountForecaster`, `EmpiricalQuantileForecaster`, and `RegimeRouterForecaster` on the exact same dataset.  
> **Prerequisites:** [Tutorial 01 — Quickstart](01-quickstart.md).  
> **Time:** ~15 min

Every forecaster in OptiStock shares the same `.fit(ts)`, `.predict(ts)`, and `.compute_ddlt(...)` contract, making apples-to-apples comparisons straightforward.

---

## 1. Build a shared demo dataset

We include a mix of fast-moving and intermittent items so the differences between standard GLMs, hurdle models, quantile GBDTs, and regime routing show up clearly.

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import DiscreteTimeSeries

def make_demo_data(n_stores=2, n_items=24, n_days=400, seed=0):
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
            if i < n_items // 2:
                # Active items
                base = rng.gamma(shape=2.0, scale=2.0)
                mu = base * weekly[calendar_df["wday"].to_numpy() - 1]
                demand = rng.poisson(mu)
            else:
                # Intermittent items (mostly zeros, occasional spikes)
                active = rng.random(n_days) < 0.15
                demand = np.where(active, rng.poisson(2.5, size=n_days) + 1, 0)
            rows.append(pd.DataFrame({
                "store_id": f"S{s+1}",
                "item_id": f"ITEM_{i+1:03d}",
                "day": days,
                "demand": demand,
            }))
    return pd.concat(rows, ignore_index=True), calendar_df

sales_df, calendar_df = make_demo_data()
```

We prepare two views of the same panel:
- `ts_ohe` (`use_one_hot_encoding=True`) for GLMs, which expect numeric dummy columns.
- `ts_cat` (`use_one_hot_encoding=False`) for CatBoost and XGBoost, which handle native categorical columns directly.

```python
common = dict(
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
    include_zero_freq=True,
)
ts_ohe = DiscreteTimeSeries(sales_df, use_one_hot_encoding=True, **common)
ts_ohe.add_calendar_features(calendar_df, day_of_week_col="wday")

ts_cat = DiscreteTimeSeries(sales_df, use_one_hot_encoding=False, **common)
ts_cat.add_calendar_features(calendar_df, day_of_week_col="wday")
```

---

## 2. Fit each model family

```python
from probabilistic_modeling import (
    CatBoostCountForecaster,
    CatBoostQuantileForecaster,
    EmpiricalQuantileForecaster,
    GLMForecaster,
    RegimeRouterForecaster,
    XGBoostQuantileForecaster,
)

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

models = {
    "empirical_trailing": (
        EmpiricalQuantileForecaster(quantiles=QUANTILES, method="trailing", window=56),
        ts_cat,
    ),
    "glm": (
        GLMForecaster(train_groups=["store_id"]),
        ts_ohe,
    ),
    "glm_hurdle": (
        GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime"),
        ts_ohe,
    ),
    "catboost_quantile": (
        CatBoostQuantileForecaster(
            quantiles=QUANTILES,
            catboost_params={"iterations": 250, "depth": 5, "verbose": 0},
        ),
        ts_cat,
    ),
    "xgboost_quantile": (
        XGBoostQuantileForecaster(
            quantiles=QUANTILES,
            xgboost_params={"num_boost_round": 250, "max_depth": 5, "device": "cpu", "verbose_eval": False},
        ),
        ts_cat,
    ),
    "catboost_count_hurdle": (
        CatBoostCountForecaster(
            distribution="nbinom",
            hurdle=True,
            catboost_params={"iterations": 250, "depth": 5, "verbose": 0},
        ),
        ts_cat,
    ),
    "regime_router": (
        RegimeRouterForecaster(
            primary_forecaster=GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime"),
            intermittent_forecaster=EmpiricalQuantileForecaster(quantiles=QUANTILES, method="trailing", window=56),
            intermittent_regimes=("intermittent",),
            quantiles=QUANTILES,
        ),
        ts_ohe,
    ),
}

predictions = {}
for name, (model, ts_view) in models.items():
    model.fit(ts_view)
    predictions[name] = model.predict(ts_view)
    print(f"Fitted {name}: {len(predictions[name])} test rows")
```

> [!TIP]
> On a machine with an NVIDIA CUDA GPU, omit `"device": "cpu"` in `XGBoostQuantileForecaster` (the default `device="auto"` uses CUDA automatically).

---

## 3. Compare all models with the same metrics

```python
from probabilistic_modeling import evaluate_forecast_pit, evaluate_quantile_wmape

rows = []
for name, pred_df in predictions.items():
    target_cols = ts_cat.target_cols
    wm = evaluate_quantile_wmape(pred_df, target_cols=target_cols, quantiles=QUANTILES)
    mean_row = wm[(wm["target"] == "all_horizons") & (wm["quantile"] == "mean")].iloc[0]
    q95_row = wm[(wm["target"] == "all_horizons") & (wm["quantile"] == "q0.95")].iloc[0]

    pit = evaluate_forecast_pit(pred_df, target_cols=target_cols, quantiles=QUANTILES)
    pit_all = pit.summary_df[pit.summary_df["horizon"] == "all_horizons"].iloc[0]

    rows.append({
        "model": name,
        "mean_wmape": mean_row["wmape"],
        "q95_pinball_wmape": q95_row["pinball_wmape"],
        "pit_ks": pit_all["pit_ks"],
        "crps": pit_all["crps"],
    })

comparison = pd.DataFrame(rows).sort_values("crps")
print(comparison.to_string(index=False))
```

---

## 4. Which model should you start with?

- **Fast, interpretable baseline or strong parametric DDLT**: `GLMForecaster(hurdle=True, velocity_tiers="demand_regime")`.
- **Rich non-linear features / many categoricals on CPU**: `CatBoostQuantileForecaster`.
- **Large retail panels (thousands of SKUs) with a CUDA GPU**: `XGBoostQuantileForecaster`.
- **Need exact parametric count tails with tree features**: `CatBoostCountForecaster(distribution="nbinom", hurdle=True)`.
- **Benchmarking your own models**: always include `EmpiricalQuantileForecaster(method="trailing")` as a floor.

## Next steps

- Deep-dive into every model parameter: [Models Guide](../guides/models.md)
- Detailed calibration and rolling-origin evaluation: [Tutorial 09 — Evaluation](09-evaluation.md)
- See full M5 head-to-head results across 9,147 SKUs: [Experiments Summary](../EXPERIMENTS.md)
