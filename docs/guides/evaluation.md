# Evaluation & Calibration Guide

Reference for all forecast accuracy, probabilistic calibration, and rolling-origin evaluation utilities in `probabilistic_modeling.evaluation` and `probabilistic_modeling.models`.

## Contents

1. [Overview: what to evaluate at each stage](#1-overview-what-to-evaluate-at-each-stage)
2. [Point and quantile forecast metrics](#2-point-and-quantile-forecast-metrics)
3. [Multi-quantile WMAPE (`evaluate_quantile_wmape`)](#3-multi-quantile-wmape-evaluate_quantile_wmape)
4. [Weighted Scaled Pinball Loss (`evaluate_wspl`)](#4-weighted-scaled-pinball-loss-evaluate_wspl)
5. [Non-randomized discrete PIT (`evaluate_forecast_pit`)](#5-non-randomized-discrete-pit-evaluate_forecast_pit)
6. [DDLT calibration (`evaluate_ddlt_calibration`)](#6-ddlt-calibration-evaluate_ddlt_calibration)
7. [Rolling-origin evaluation sections (`build_panel_sections` / `build_m5_sections`)](#7-rolling-origin-evaluation-sections-build_panel_sections--build_m5_sections)
8. [Interpreting PIT histograms and dispersion ratios](#8-interpreting-pit-histograms-and-dispersion-ratios)

---

## 1. Overview: what to evaluate at each stage

Evaluating only point WMAPE hides tail miscalibration, which directly drives stockouts and excess inventory. OptiStock evaluates forecasts at three levels:

| Level | Primary functions | What it catches |
|---|---|---|
| **Daily horizon** | `compute_forecasting_metrics`, `evaluate_quantile_forecasts`, `evaluate_quantile_wmape`, `evaluate_wspl`, `evaluate_forecast_pit` | Point bias, quantile sharpness, per-regime performance, horizon-level over/under-dispersion |
| **Convolved DDLT** | `evaluate_ddlt_calibration` | Compound lead-time miscalibration, day-to-day correlation loss (`dispersion_ratio > 1`), service-level coverage gaps |
| **Inventory decisions** | `simulate_inventory` / `compute_simulation_kpis` | Realized fill rate, cycle service level, average stock, accrual operational cost ([Inventory Guide](inventory.md)) |

---

## 2. Point and quantile forecast metrics

- **`compute_forecasting_metrics(pred_df, target_cols, pred_columns)`** ([`models/forecasters.py`](../../src/probabilistic_modeling/models/forecasters.py)): called automatically at the end of `.predict()`. Masks `NaN` horizons near the end of the panel so `actual` and `pred` always sum over the exact same realized days, adding `actual`, `pred`, `under_diff`, `over_diff`, and `abs_diff`. Overall WMAPE is `pred_df["abs_diff"].sum() / pred_df["actual"].sum()`.
- **`pinball_loss(y, q_pred, level)`** ([`distributions/quantile.py`](../../src/probabilistic_modeling/distributions/quantile.py)): asymmetric quantile check loss:
  $$\rho_\tau(y - \hat{q}) = \max\bigl(\tau (y - \hat{q}),\; (\tau - 1)(y - \hat{q})\bigr)$$
- **`quantile_crps(y, q_pred, levels)`** ([`distributions/quantile.py`](../../src/probabilistic_modeling/distributions/quantile.py)): approximates CRPS via trapezoidal integration of $2 \int_0^1 \rho_\tau(y - F^{-1}(\tau))\,d\tau$ across the quantile grid.
- **`evaluate_quantile_forecasts(pred_df, target_cols, quantiles, ...)`** ([`models/forecasters.py`](../../src/probabilistic_modeling/models/forecasters.py)): returns per-horizon, per-quantile `pinball_loss`, empirical `coverage`, and `crps`.

---

## 3. Multi-quantile WMAPE (`evaluate_quantile_wmape`)

Source: [`evaluation/forecast_evaluation.py`](../../src/probabilistic_modeling/evaluation/forecast_evaluation.py)

Evaluates WMAPE, under/over WMAPE, pinball loss, pinball WMAPE, and empirical coverage across all quantile levels (and `"mean"` from `<target>_mu`). Automatically calls `populate_model_quantiles` if `pred_df` comes from a parametric GLM or count GBT.

Reports three aggregation levels in the `target` column:
- Each individual horizon `target_t_plus_0 .. target_t_plus_{H-1}`.
- `"all_horizons"`: pooled across all `(row, horizon)` pairs.
- `"horizon_sum"` (when `include_horizon_sum=True`): per-row sum of actuals vs. per-row sum of quantile predictions across all realized horizons.

---

## 4. Weighted Scaled Pinball Loss (`evaluate_wspl`)

Source: [`evaluation/forecast_evaluation.py`](../../src/probabilistic_modeling/evaluation/forecast_evaluation.py)

In volume-weighted metrics like WMAPE, fast-moving `smooth` and `erratic` SKUs dominate total error while the majority of `intermittent` and `lumpy` SKUs barely register. `evaluate_wspl` follows the M5 Uncertainty competition:

1. Normalizes each series' pinball loss by its own post-first-sale in-sample 1-step naive MAE (computed in Numba via `_compute_insample_naive_scale_numba`).
2. Averages across quantiles and series (equal weights by default, or custom `weights=`).
3. When `stratify_by_regime=True` (default), reports WSPL both overall and stratified by SBC `demand_regime_name`.

---

## 5. Non-randomized discrete PIT (`evaluate_forecast_pit`)

Source: [`evaluation/forecast_evaluation.py`](../../src/probabilistic_modeling/evaluation/forecast_evaluation.py)

For discrete count data, naive $F(Y)$ is biased upward because of probability jumps at integers (especially at $Y = 0$). OptiStock uses the **non-randomized discrete PIT** (Czado, Gneiting & Held, 2009): each observation $y$ contributes uniform mass over the interval $[F(y - 1), F(y)]$ instead of a single point.

Returns a `ForecastPITResult` containing:
- `summary_df`: `pit_mean` (ideal `0.5`), `pit_std` (ideal $1/\sqrt{12} \approx 0.2887$), `pit_mae`, `pit_rmse`, `pit_ks` (KS distance from Uniform(0,1)), `bias_pct`, `crps`, `dispersion_ratio`.
- `coverage_df`: raw discrete coverage $P(Y \le q_\tau)$ and discrete-corrected PIT coverage at each calibration level $\tau$.
- `pit_df`: decile histogram densities (ideal `1.0` in every bin).
- `.report()`: concise human-readable text summary.

---

## 6. DDLT calibration (`evaluate_ddlt_calibration`)

Source: [`evaluation/ddlt_calibration.py`](../../src/probabilistic_modeling/evaluation/ddlt_calibration.py)

Evaluates predicted **compound DDLT distributions** (`demand_distribution` column from `compute_lead_time_demand(..., return_distribution=True)`) against realized cumulative demand over the replenishment window $t \dots t + L + R - 1$ weighted by the lead-time PMF $P(L = l)$:

- Automatically drops trailing decision rows whose worst-case protection window $t + \max(L) + R$ extends past the end of `history` (counted in `result.n_dropped`).
- Returns a `DDLTCalibrationResult` with `summary_df`, `coverage_df`, `pit_df`, and `.report()`.

---

## 7. Rolling-origin evaluation sections (`build_panel_sections` / `build_m5_sections`)

Source: [`evaluation/forecast_evaluation.py`](../../src/probabilistic_modeling/evaluation/forecast_evaluation.py)

`build_panel_sections(min_period, max_period, train_periods=365, test_periods=14, step_periods=None, max_sections=None)` (and its M5 daily alias `build_m5_sections(...)`) partitions any integer period index into a list of `PanelSection` (`M5Section`) windows (each exposing `train_start_period`, `train_end_period`, `test_start_period`, `test_end_period`, `train_periods`, `test_periods`, and `section_id`). Use `step_periods=train_periods` (default) for non-overlapping blocks or a smaller stride (e.g. `180` or `90`) for overlapping rolling-origin backtests.

---

## 8. Interpreting PIT histograms and dispersion ratios

| Metric | Ideal value | What deviations mean |
|---|---|---|
| `pit_mean` | `0.500` | `< 0.5`: forecast is biased **high** (actuals land in lower tail); `> 0.5`: forecast is biased **low** |
| `pit_std` | `0.2887` | `> 0.289`: forecast is **under-dispersed** (too narrow); `< 0.289`: **over-dispersed** (too wide) |
| PIT histogram shape | Flat at `1.0` | **U-shape** → too narrow; **inverted U (hump)** → too wide; **sloped** → systematic bias |
| `dispersion_ratio` = $\frac{E[(Y-\mu)^2]}{E[\sigma^2]}$ | `1.0` | **`> 1.0`** on DDLT means the convolved distribution is too narrow — the classic symptom of ignoring positive day-to-day demand autocorrelation |
| `coverage` at $\tau$ | $\ge \tau$ | Raw discrete coverage $P(Y \le q_\tau)$ naturally sits slightly above $\tau$ for low-count discrete SKUs; compare against `pit_coverage` (ideal `= τ`) |
