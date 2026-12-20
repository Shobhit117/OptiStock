# Core Concepts

This page introduces the mental model, data contracts, distribution abstractions, and terminology used throughout OptiStock.

## Contents

- [The end-to-end pipeline](#the-end-to-end-pipeline)
- [Panel data contracts](#panel-data-contracts)
- [Horizons and target column naming](#horizons-and-target-column-naming)
- [Backtest mode vs. production mode](#backtest-mode-vs-production-mode)
- [Predictive distributions](#predictive-distributions)
- [The forecaster interface and bundles](#the-forecaster-interface-and-bundles)
- [SBC demand regimes](#sbc-demand-regimes)
- [Time granularities](#time-granularities)
- [Glossary](#glossary)

---

## The end-to-end pipeline

OptiStock models inventory planning as a five-stage probabilistic chain:

```mermaid
flowchart LR
    H["1. Panel history<br/>DiscreteTimeSeries"] --> F["2. Daily forecasts<br/>ProbabilisticForecaster"]
    F --> D["3. Lead-time demand<br/>DDLTCalculator"]
    D --> P["4. Target inventory<br/>Quantile · King's · Newsvendor"]
    P --> S["5. Simulation & KPIs<br/>InventorySimulator"]
```

1. **Panel & features (`DiscreteTimeSeries`)** — turns raw sales history plus calendars, prices, and promotions into a balanced, leak-free panel with lags, rolling stats, multi-horizon targets, and pluggable feature blocks.
2. **Probabilistic forecasting (`ProbabilisticForecaster`)** — predicts a full probability distribution for each future horizon (either parametric count parameters or a quantile grid), not just a point estimate.
3. **Uncertainty propagation (`DDLTCalculator` / `compute_lead_time_demand`)** — convolves the horizon distributions over a stochastic supplier lead time $L$ plus a deterministic review period $R$ to produce the exact **Demand During Lead Time (DDLT)** distribution.
4. **Target-inventory policy (`resolve_target_inventory`)** — converts DDLT distributions (or forecast means + historical variance) into order-up-to levels $S_{i,t}$ via a service-level quantile, King's formula, hybrid forecast-King's, or a single-location multi-constraint multi-product newsvendor solver (`NewsvendorPolicy` / `solve_constrained_newsvendor`).
5. **Multi-period simulation (`InventorySimulator` / `simulate_inventory`)** — replays daily/periodic replenishment physics with stochastic lead times, lost sales or backorders, warm-up burn-in, and optional Monte Carlo bands to measure operational and financial KPIs.

---

## Panel data contracts

All inputs are **long-format DataFrames** with one row per `(series, period)`:

| Concept | Constructor argument | Example | Notes |
|---|---|---|---|
| Series identifiers | `ts_id_cols` | `["store_id", "item_id"]` | One or more columns uniquely identifying each time series |
| Period index | `period_col` | `"day"` or `"timestamp"` | Integer period index or datetime/Timestamp |
| Target variable | `var_col` | `"demand"` | Non-negative integer counts (missing pairs filled with `default_value=0`) |
| External tables | `add_calendar_features`, `add_feature` | `calendar_df`, `price_df` | Joined on `period_col` plus optional `join_on` keys (e.g. `["store_id", "item_id"]`) |

When `DiscreteTimeSeries` is constructed, it builds the complete Cartesian product of unique series × periods (optionally trimming pre-launch leading zeros with `trim_leading_zeros=True`) and computes per-series training metadata (`overdispersion`, SBC demand regime, optional historical fallback distributions) strictly on training rows (`is_test == 0`).

---

## Horizons and target column naming

Forecasts are generated for `num_future_targets` horizons $h = 0, 1, \dots, H-1$:

- **Ground-truth target columns**: `target_t_plus_0`, `target_t_plus_1`, …, `target_t_plus_{H-1}`.
  - On decision period $t$, `target_t_plus_0` is the realized demand of period $t$ itself; `target_t_plus_1` is period $t + 1$, and so on.
  - When computing DDLT, `pred_first_period=True` filters inference rows to the earliest decision period in the panel (single-origin scoring), whereas `pred_first_period=False` computes DDLT across **all** decision periods in the evaluation window (for multi-period simulation and DDLT calibration). (`pred_first_day` is retained as a backward-compatible alias.)
- **Prediction columns** added by `forecaster.predict(...)`:
  - `target_t_plus_<h>_mu` — predicted mean at horizon $h$ (every forecaster).
  - `target_t_plus_<h>_q<level>` — predicted quantile at level $\tau$, e.g. `target_t_plus_0_q0.95` (quantile forecasters, or populated for parametric models via `populate_model_quantiles`).
  - Parametric count models (`GLMForecaster`, `CatBoostCountForecaster`) also emit distribution parameters (`_alpha` for NB2 dispersion, plus `_pi` and `_lambda` for zero-hurdle models).

---

## Backtest mode vs. production mode

`DiscreteTimeSeries` switches between backtesting and live production via `num_test_periods` (with `num_test_days` accepted as a backward-compatible alias):

| Mode | Setting | Behavior |
|---|---|---|
| **Backtest** | `num_test_periods > 0` | The last $N$ periods are flagged `is_test = 1`. Any training-row target `target_t_plus_h` whose realization falls inside the test window is masked to `NaN`, guaranteeing **zero look-ahead leakage**. |
| **Production** | `num_test_periods = 0` | All observed periods have `is_test = 0`. You train on the entire history and forecast forward from the latest observed period. |

### Future-known covariates

Covariates whose future values are known at decision time — such as calendar dates, holidays, scheduled promotions, or planned prices — are attached via **negative lags (leads)** in `add_feature(..., lags=(-1, -2, ...))` or automatically via `CalendarFeatureBlock` / `add_calendar_features(..., future_horizons=...)`. As long as the external table extends beyond `end_period`, OptiStock aligns each target day's covariate to its corresponding horizon without leaking future demand.

---

## Predictive distributions

Every forecast distribution implements the abstract [`PredictiveDistribution`](../src/opti_stock/distributions/discrete.py) interface with `mean`, `variance`, `std`, `quantile`, `cdf_at`, `crps`, and `sample`.

Three concrete implementations are provided:

- **[`DiscreteDistribution`](../src/opti_stock/distributions/discrete.py)** — represents a PMF over an integer grid `min + k * bin_size`. Supports exact discrete convolution (`+`), i.i.d. random sums (`N @ X`), non-identical random sums (`N.random_sum([X_1, X_2, ...])`), shifting (`shift`), bin merging/splitting, parametric construction (`from_parametric`), empirical/best-fit construction (`from_data`), and plotting.
- **[`ContinuousQuantileDistribution`](../src/opti_stock/distributions/quantile.py)** — a piecewise-linear continuous quantile function built from `(quantiles, values)`. Converts to a `DiscreteDistribution` via `.to_discrete()` (or in bulk via `quantiles_to_distribution` / Numba kernels).
- **[`GaussianDemandDistribution`](../src/opti_stock/inventory/newsvendor.py)** — zero-rectified Gaussian distribution $D_+ = \max(0, \mathcal{N}(\mu, \sigma^2))$ with closed-form mean, variance, expected excess $\mathbb{E}[(x - D_+)^+]$, and censored-Gaussian CRPS, used for CLT shelf-life demand ($L \ge 30$) and multi-constraint King's newsvendor optimization.

---

## The forecaster interface and bundles

Every forecasting model subclasses [`ProbabilisticForecaster`](../src/opti_stock/models/forecasters.py) and exposes the same core workflow:

| Method | Purpose |
|---|---|
| `fit(ts)` | Trains the model on `is_test == 0` rows and captures `feature_spec_` and `series_metadata_`. |
| `predict(ts, ...)` | Produces multi-horizon predictions (means, quantiles, and/or parametric parameters). |
| `compute_ddlt(ts, lead_time=..., ...)` | Propagates forecasts through lead time + review period to return DDLT distributions or service-level targets. |
| `save(out_dir)` | Writes a **self-contained bundle** (model weights, `TimeSeriesFeatureSpec`, `series_metadata`, `forecaster_meta.json`). |
| `load_forecaster(out_dir)` | Auto-detects the saved forecaster class and reloads the complete bundle. |
| `transform(raw_df, ...)` / `predict_from_raw(raw_df, ...)` | Replays the exact training feature engineering and series metadata on brand-new raw data without needing the original training `DiscreteTimeSeries`. |

See [Tutorial 05 — Save, Load & Production](tutorials/05-save-load-production.md) and [Models Guide](guides/models.md).

---

## SBC demand regimes

Retail demand varies dramatically across SKUs. OptiStock implements the **Syntetos–Boylan–Croston (SBC)** taxonomy via [`classify_demand_regimes`](../src/opti_stock/time_series.py), classifying each series from its training-period **Average Inter-Demand Interval (ADI)** and squared **Coefficient of Variation ($\text{CV}^2$)** of positive demands:

| Regime | Condition (default thresholds) | Characteristics |
|---|---|---|
| `smooth` | $\text{ADI} < 1.32$ and $\text{CV}^2 < 0.49$ | Regular, low-volatility demand |
| `erratic` | $\text{ADI} < 1.32$ and $\text{CV}^2 \ge 0.49$ | Regular timing, volatile order sizes |
| `intermittent` | $\text{ADI} \ge 1.32$ and $\text{CV}^2 < 0.49$ | Many zero-demand periods, modest positive sizes |
| `lumpy` | $\text{ADI} \ge 1.32$ and $\text{CV}^2 \ge 0.49$ | Sparse arrivals with volatile spikes |

SBC regimes are used in three places:
1. Partitioning `GLMForecaster(velocity_tiers="demand_regime")` and `CatBoostCountForecaster`.
2. Routing each regime to a specialized model via `RegimeRouterForecaster`.
3. Regime-adaptive rounding (`REGIME_ADAPTIVE_ROUNDING`) and stratified evaluation metrics.

---

## Time granularities

Although retail examples are often daily (`freq="D"`), `DiscreteTimeSeries` supports arbitrary period granularities via [`TimeGranularity`](../src/opti_stock/time_granularity.py) (`freq="h"`, `"30min"`, `"D"`, `"W"`, `"MS"`, etc.). Calendar and annual-anchor feature blocks automatically stay on a daily calendar axis and map onto each target period, while short-term blocks and `IntradayFeatureBlock` operate at the native period resolution. Lead times and review periods are expressed in the same period units as `freq`. See [Tutorial 11 — Time Granularity](tutorials/11-time-granularity.md).

---

## Glossary

| Term | Meaning |
|---|---|
| **ADI** | Average Inter-Demand Interval — average number of periods between consecutive positive-demand observations. |
| **Adhika masa** | Intercalary Hindu lunar month inserted roughly every 2.7 years to keep the lunisolar calendar aligned with solar seasons. |
| **Annual anchor** | A past date treated as comparable to a target date (by weekday `d − 364`, Gregorian date, Hindu masa+tithi, or festival-relative day). |
| **Backorder (backlog)** | Unmet demand that waits until the next replenishment arrives (`allow_backlog=True`), as opposed to lost sales (`allow_backlog=False`). |
| **Critical ratio (critical fractile)** | Newsvendor-optimal service level $\alpha^* = \frac{c_u}{c_u + c_o}$ balancing underage cost $c_u$ against overage cost $c_o$. |
| **CRPS** | Continuous Ranked Probability Score — proper scoring rule measuring the distance between a predicted CDF and the realized outcome. |
| **$\text{CV}^2$** | Squared coefficient of variation $(\sigma / \mu)^2$ of non-zero demand sizes. |
| **Cycle service level (CSL)** | Fraction of review cycles (or item-days) with zero stockout (`1 - stockout_frequency`). |
| **Cycle stock** | Expected demand over the exposure window $E[L + R] \cdot \mu$, separate from safety stock. |
| **DDLT** | Demand During Lead Time (plus review period) — total random demand $D_t = \sum_{k=1}^{L+R} X_{t,k}$ that an order-up-to level must cover. |
| **Fill rate** | Volume service level: fraction of total demanded units fulfilled immediately from stock (`total_sold / total_demand`). |
| **Hurdle model** | Two-stage count model: a binary classifier for $P(Y > 0)$ paired with a zero-truncated count model for $Y \mid Y > 0$. |
| **Inventory position** | On-hand stock + in-transit orders − backlog. Base-stock policies order up to `target_inventory - inventory_position`. |
| **King's formula** | Classical normal-approximation target $S = \mu_D + z_\alpha \sigma_D$ where $\sigma_D = \sqrt{E[L+R]\sigma_X^2 + \text{Var}(L+R)\mu_X^2}$. |
| **Lead time ($L$)** | Random delay (in periods) between placing a replenishment order and receiving it. |
| **Newsvendor** | Economic inventory optimization choosing order-up-to levels to minimize expected underage + overage costs (optionally under a shared store budget). |
| **Order-up-to level / target inventory ($S$)** | Target inventory position restored at each review period. |
| **Overdispersion** | Count-data variance exceeding the mean ($\text{Var}(Y) > E[Y]$), modeled via Negative Binomial (NB2) with dispersion $\alpha > 0$. |
| **Pinball loss** | Asymmetric quantile check loss $\rho_\tau(y - \hat{q})$ used to train and evaluate quantile forecasts. |
| **PIT** | Probability Integral Transform — evaluates $F(Y)$ across observations; a calibrated forecast produces a uniform PIT distribution on $[0, 1]$. |
| **Quantile crossing** | Non-monotonicity $\hat{q}(\tau_1) > \hat{q}(\tau_2)$ for $\tau_1 < \tau_2$; fixed by sorting (`rearrange_quantiles`). |
| **Review period / cycle time ($R$)** | Number of periods between consecutive ordering opportunities (`cycle_time=1` for daily review). |
| **Safety stock** | Buffer inventory held above expected lead-time demand to absorb demand and lead-time uncertainty. |
| **SBC** | Syntetos–Boylan–Croston demand classification (`smooth`, `erratic`, `intermittent`, `lumpy`). |
| **Service level ($\tau$)** | Target quantile of DDLT used to set stock targets in a quantile policy. |
| **Shadow price ($\lambda$)** | Lagrange multiplier on the store purchasing budget in the multi-product newsvendor; represents marginal cost of capital per dollar. |
| **Tithi / masa / paksha** | Hindu lunar day (1–30), lunar month, and fortnight (Shukla = waxing, Krishna = waning). |
| **Warm-up (`warmup_periods`)** | Initial simulation burn-in periods run with full replenishment physics but excluded from KPIs so initial stock transients do not bias metrics (`warmup_days` accepted as alias). |
| **WMAPE** | Weighted Mean Absolute Percentage Error: $\sum |y - \hat{y}| / \sum |y|$. |
| **WSPL** | Weighted Scaled Pinball Loss — M5 competition probabilistic accuracy metric scaling pinball loss by in-sample naive MAE. |
