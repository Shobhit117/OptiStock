# Models Guide

Complete reference for every forecasting model in OptiStock: what each model outputs, key constructor parameters, DDLT integration, persistence, and when to choose each one.

## Contents

1. [Model comparison matrix](#1-model-comparison-matrix)
2. [`GLMForecaster` (Poisson / NB2 / Zero-Hurdle)](#2-glmforecaster-poisson--nb2--zero-hurdle)
3. [`CatBoostQuantileForecaster` (Global Multi-Horizon MultiQuantile)](#3-catboostquantileforecaster-global-multi-horizon-multiquantile)
4. [`XGBoostQuantileForecaster` (GPU Vector-Leaf MultiQuantile)](#4-xgboostquantileforecaster-gpu-vector-leaf-multiquantile)
5. [`XGBoostMeanForecaster` (Mean-Only Global GBDT)](#5-xgboostmeanforecaster-mean-only-global-gbdt)
6. [`CatBoostCountForecaster` (Parametric Count GBT)](#6-catboostcountforecaster-parametric-count-gbt)
7. [`XGBoostCountForecaster` & `XGBoostHurdleForecaster` (GPU/CPU Parametric Count & Hurdle GBT)](#7-xgboostcountforecaster--xgboosthurdleforecaster-gpucpu-parametric-count--hurdle-gbt)
8. [`RegimeRouterForecaster` (SBC Demand-Regime Router)](#8-regimerouterforecaster-sbc-demand-regime-router)
9. [`EmpiricalQuantileForecaster` (Rolling Baseline)](#9-empiricalquantileforecaster-rolling-baseline)
10. [Legacy models & universal bundle loading](#10-legacy-models--universal-bundle-loading)
11. [Quantile-to-PMF reconstruction & SBC regimes](#11-quantile-to-pmf-reconstruction--sbc-regimes)

---

## 1. Model comparison matrix

| Forecaster | Output type | Intermittent demand | GPU support | Relative speed | Best suited for |
|---|---|---|---|---|---|
| [`GLMForecaster`](#2-glmforecaster-poisson--nb2--zero-hurdle) | Exact parametric count PMF (`mu`, `alpha`, optional `pi`/`lambda`) | Strong with `hurdle=True` + `velocity_tiers="demand_regime"` | CPU (Numba) | Very fast | Fast, interpretable, well-calibrated count baseline and DDLT workhorse |
| [`CatBoostQuantileForecaster`](#3-catboostquantileforecaster-global-multi-horizon-multiquantile) | Multi-quantile grid + implied mean | Good (non-parametric) | CPU `MultiQuantile` or `GPUQuantileEnsemble` | Moderate | Best non-parametric quantile accuracy on CPU; native categoricals |
| [`XGBoostQuantileForecaster`](#4-xgboostquantileforecaster-gpu-vector-leaf-multiquantile) | Multi-quantile grid + implied mean | Good (`log1p` + two-regime `base_margin`) | Native CUDA `multi_output_tree` | Very fast on GPU (~46s / 3k SKUs) | Large panels with a CUDA GPU; zero structural quantile crossings |
| [`XGBoostMeanForecaster`](#5-xgboostmeanforecaster-mean-only-global-gbdt) | Point mean (`_mu`) only | Good (`count:poisson`) | Native CUDA | Very fast | Fast cycle-stock forecaster for hybrid `forecast_kings` policies |
| [`CatBoostCountForecaster`](#6-catboostcountforecaster-parametric-count-gbt) | Exact parametric count PMF (Poisson / NB2 / hurdle) | Strong with `hurdle=True` | CatBoost CPU/GPU | Moderate | Non-linear tree features with exact count-distribution tails |
| [`XGBoostCountForecaster` / `XGBoostHurdleForecaster`](#7-xgboostcountforecaster--xgboosthurdleforecaster-gpucpu-parametric-count--hurdle-gbt) | Exact parametric count PMF (Poisson / NB2 / hurdle ZTP & ZTNB2) | Strong with `hurdle=True` (`XGBoostHurdleForecaster`) | Native CUDA & CPU (`hist`) | Very fast on GPU | Fast GPU/CPU tree interactions + smooth parametric count upper tails |
| [`RegimeRouterForecaster`](#8-regimerouterforecaster-sbc-demand-regime-router) | Unified quantiles + DDLT | Dedicated branch for intermittent/lumpy SKUs | Inherits child models | Depends on children | Combining a strong active-SKU model with a specialized intermittent model |
| [`EmpiricalQuantileForecaster`](#9-empiricalquantileforecaster-rolling-baseline) | Empirical quantile grid | Native (rolling history) | CPU (Numba) | Instant | Sanity-check yardstick; every ML model should beat this on decision KPIs |

---

## 2. `GLMForecaster` (Poisson / NB2 / Zero-Hurdle)

Source: [`models/forecasters.py`](../../src/opti_stock/models/forecasters.py)

Fits grouped count GLMs per `(train_groups, horizon)` using fast Numba-accelerated log-likelihood & gradient solvers:
- **Standard mode (`hurdle=False`)**: fits **Poisson** when training variance $\le$ mean (`overdispersion == 0`) and **Negative Binomial (NB2)** when variance $>$ mean.
- **Zero-hurdle mode (`hurdle=True`)**: fits a binary **logit** for $\pi = P(Y > 0)$ plus a **zero-truncated Poisson / NB2** for positive counts $Y \mid Y > 0$. Automatically pools small subgroups into their parent group (`min_tier_pos_rows`, `min_tier_series`) and falls back to ridge-regularized fits if slope explosion is detected.

| Parameter | Default | Meaning |
|---|---|---|
| `train_groups` | `None` | Columns to partition separate GLMs (e.g. `["store_id", "cat_id"]`) |
| `hurdle` | `False` | If `True`, fit two-stage zero-hurdle logit + zero-truncated count model |
| `velocity_tiers` | `False` | Partition by `"demand_regime"` (SBC), `"velocity_tier"`, or `False` |
| `regularization_alpha` | `None` | Optional ridge/elastic-net penalty strength |
| `l1_wt` | `0.0` | Elastic-net L1 weight (`0.0` = L2 ridge) |
| `restrict_future_leads` | `False` | Restrict horizon $h$ to only its own target-day future lead |
| `min_tier_pos_rows` | `300` | Minimum positive rows required before fitting a separate tier GLM |
| `min_tier_series` | `15` | Minimum distinct series required for a separate tier GLM |
| `n_jobs` | `-1` | Parallel workers for group/horizon fitting |

**Outputs**: `target_t_plus_<h>_mu`, `target_t_plus_<h>_alpha`, and (when `hurdle=True`) `target_t_plus_<h>_pi`, `target_t_plus_<h>_lambda`.  
**DDLT path**: direct log-space Numba PMF generation (`DDLTCalculator.from_glm_group`) — no SciPy objects.  
**Bundle**: `glm_meta.json`, `glm_model.csv`, `feature_spec.json`, `series_metadata.csv`, `forecaster_meta.json`.

---

## 3. `CatBoostQuantileForecaster` (Global Multi-Horizon MultiQuantile)

Source: [`models/forecasters.py`](../../src/opti_stock/models/forecasters.py) & [`models/catboost_quantile.py`](../../src/opti_stock/models/catboost_quantile.py)

Stacks all $H$ horizons into a single long panel per partition group using `HorizonStackSpec`, aligning target-day covariates (`<feat>` + `<feat>_lag_minus_<h>`) into one column and adding explicit `horizon` and `horizon_mod_7` features:

- **CPU (`task_type="CPU"`, default)**: fits **one** global `CatBoostRegressor` with `MultiQuantile:alpha=...` predicting all $K$ quantiles jointly (~3× faster than one model per horizon with equal or better accuracy).
- **GPU (`catboost_params={"task_type": "GPU"}`)**: CatBoost does not support `MultiQuantile` on GPU, so OptiStock transparently fits a `GPUQuantileEnsemble` of independent per-quantile GPU boosters.

| Parameter | Default | Meaning |
|---|---|---|
| `quantiles` | `DEFAULT_QUANTILES` | Quantile grid (15 levels `0.01 .. 0.99` by default) |
| `train_groups` | `None` | Partition columns for separate global models |
| `extra_cat_cols` | `("item_id", "dept_id", "cat_id")` | Extra ID/hierarchy columns included as native categoricals |
| `num_valid_periods` | `28` | Leak-free temporal validation window in periods prior to test start (`num_valid_days` accepted as alias) |
| `max_train_periods` | `None` | Optional cap on trailing training history length in periods (`max_train_days` accepted as alias) |
| `catboost_params` | `None` | Dict forwarded to `CatBoostRegressor` (e.g. `iterations`, `depth`, `learning_rate`, `task_type`) |
| `tol` | `1e-4` | Support truncation tolerance for quantile → PMF conversion |
| `velocity_tiers` | `False` | Optional SBC regime / velocity partitioning |
| `horizon_subsample_frac` | `1.0` | Optional uniform subsampling of stacked rows |
| `stacked_zero_subsample_frac` | `0.25` | Staggered Horvitz–Thompson thinning of zero-target rows (keeps 100% of positive rows) |

**Outputs**: `target_t_plus_<h>_q<level>` (rearranged, non-negative) and implied mean `target_t_plus_<h>_mu`.  
**DDLT path**: `DDLTCalculator.from_quantiles_group`.  
**Bundle**: `.cbm` model files, `catboost_meta.json`, `feature_spec.json`, `series_metadata.csv`, `forecaster_meta.json`.

---

## 4. `XGBoostQuantileForecaster` (GPU Vector-Leaf MultiQuantile)

Source: [`models/xgboost_quantile.py`](../../src/opti_stock/models/xgboost_quantile.py)

GPU-native global multi-horizon quantile forecaster using XGBoost's vector-leaf **`multi_output_tree`** strategy with `reg:quantileerror`:

- **Monotone-equivariant `log1p` scaling** (`target_transform="log1p"`): trains in $\log(1 + y)$ space and inverts via $\text{expm1}$, compressing heavy-tailed retail counts without losing quantile equivariance.
- **Two-regime `base_margin` anchoring** (`anchor_col="auto"`): initializes each row's per-quantile margin from a rolling mean anchor (separate offsets for active vs. zero-anchor rows), giving strong calibration from iteration 1 and avoiding structural quantile crossings.

| Parameter | Default | Meaning |
|---|---|---|
| `quantiles` | `DEFAULT_QUANTILES` | Quantile levels to predict jointly |
| `train_groups` | `None` | Optional partition columns |
| `extra_cat_cols` | `("item_id", "dept_id", "cat_id")` | Extra categorical ID columns (`enable_categorical=True`) |
| `num_valid_periods` | `28` | Leak-free temporal validation window in periods (`num_valid_days` accepted as alias) |
| `max_train_periods` | `None` | Optional training history cap in periods (`max_train_days` accepted as alias) |
| `xgboost_params` | `None` | Dict of XGBoost params (default `device="auto"` → CUDA if available, else CPU) |
| `target_transform` | `"log1p"` | `"log1p"` or `"none"` |
| `anchor_col` | `"auto"` | Rolling-mean column used for two-regime `base_margin` (`None` disables anchoring) |
| `stacked_zero_subsample_frac` | `0.25` | Horvitz–Thompson thinning of zero-target rows |
| `horizon_subsample_frac` | `1.0` | Uniform row subsampling |
| `tol` | `1e-4` | Support truncation tolerance for DDLT |

**Outputs**: `target_t_plus_<h>_q<level>` and `target_t_plus_<h>_mu`.  
**Bundle**: `.ubj` binary boosters, `xgboost_meta.json`, `feature_spec.json`, `series_metadata.csv`, `forecaster_meta.json`.

---

## 5. `XGBoostMeanForecaster` (Mean-Only Global GBDT)

Source: [`models/xgboost_mean.py`](../../src/opti_stock/models/xgboost_mean.py)

Fast global multi-horizon point-mean forecaster built on the same `HorizonStackSpec` and `QuantileDMatrix` machinery, supporting objectives such as `"count:poisson"` (default), `"reg:squarederror"`, and `"reg:tweedie"`.

- **When to use**: pairs with `policy="forecast_kings"` (ML forecast cycle stock + King's safety stock) or `solve_multi_product_newsvendor_kings` when you want fast mean forecasts without predicting full quantile grids.
- **Note**: `compute_ddlt()` is not supported on a mean-only forecaster (use `XGBoostQuantileForecaster`, `CatBoostQuantileForecaster`, `GLMForecaster`, or `CatBoostCountForecaster` for exact DDLT distributions).

---

## 6. `CatBoostCountForecaster` (Parametric Count GBT)

Source: [`models/catboost_count.py`](../../src/opti_stock/models/catboost_count.py)

Combines gradient-boosted trees with exact parametric count PMFs:
- Fits a global stacked CatBoost Poisson regressor for the conditional mean (or, with `hurdle=True`, a `Logloss` occurrence classifier + positive-only `Poisson` magnitude regressor).
- Estimates Negative Binomial dispersion $\alpha$ on held-out validation rows per `(alpha_group_col, alpha_horizon_edges)` bucket via MLE (`fit_nb2_alpha` / `fit_ztnb2_alpha`), with hierarchical fallback to regime-pooled estimates when a bucket has fewer than `min_alpha_rows`.

| Parameter | Default | Meaning |
|---|---|---|
| `distribution` | `"nbinom"` | `"poisson"` or `"nbinom"` (NB2) |
| `hurdle` | `False` | If `True`, fit two-stage occurrence + zero-truncated count model |
| `alpha_horizon_edges` | `(0, 1, 4, 8)` | Horizon buckets for held-out dispersion estimation |
| `alpha_group_col` | `"demand_regime"` | Series grouping column for dispersion buckets |
| `min_alpha_rows` | `200` | Minimum validation rows per `(group, horizon)` bucket |

**DDLT path**: feeds exact `(mu, alpha[, pi, lambda])` directly into the Numba log-space count PMF kernels (`DDLTCalculator.from_glm_group`).

---

## 7. `XGBoostCountForecaster` & `XGBoostHurdleForecaster` (GPU/CPU Parametric Count & Hurdle GBT)

Source: [`models/xgboost_count.py`](../../src/opti_stock/models/xgboost_count.py)

Unifies GPU/CPU gradient-boosted trees (`QuantileDMatrix` + `tree_method="hist"`, `device="auto" | "cuda" | "cpu"`) with exact discrete count and zero-hurdle PMFs:
- **Standard count mode (`hurdle=False`)**: trains one global stacked conditional-mean booster (`mean_objective="count:poisson"` or `"reg:tweedie"`) with two-regime multiplicative log-link `base_margin` anchoring, paired with `"poisson"` ($\alpha = 0$) or `"nbinom"` (NB2 $\alpha$ estimated via held-out validation MLE).
- **Zero-hurdle mode (`hurdle=True`, or `XGBoostHurdleForecaster`)**: trains Stage 1 `binary:logistic` occurrence $\pi(x, h) = \mathbb{P}(Y > 0)$ (with Poisson-consistent two-regime log-odds `base_margin`) and Stage 2 positive conditional mean $m(x, h) = \mathbb{E}[Y \mid Y > 0]$ on $Y \ge 1$ rows (with zero-truncated Poisson conditional-mean `base_margin`), inverted into exact Zero-Truncated Poisson (`ZTP`) or Zero-Truncated NB2 (`ZTNB2`) parameters.

| Parameter | Default | Meaning |
|---|---|---|---|
| `distribution` | `"nbinom"` | `"nbinom"` (NB2 / ZTNB2) or `"poisson"` (Poisson / ZTP) |
| `hurdle` | `False` (`True` on `XGBoostHurdleForecaster`) | Two-stage occurrence + zero-truncated positive count model |
| `mean_objective` | `"count:poisson"` | `"count:poisson"` or `"reg:tweedie"` |
| `xgboost_params` | `None` | Shared XGBoost parameters (`device="auto"` uses CUDA if available, else CPU) |
| `zero_xgboost_params`, `positive_xgboost_params` | `None` | Optional stage-specific overrides when `hurdle=True` |
| `anchor_col` | `"auto"` | Trailing rolling-mean column used for two-regime `base_margin` (`None` disables) |
| `alpha_horizon_edges` | `(0, 1, 4, 8)` | Horizon buckets for held-out NB2 / ZTNB2 dispersion MLE |
| `alpha_group_col` | `"demand_regime"` | Series grouping column for dispersion buckets |

**DDLT path**: `DDLTCalculator.from_glm_group` (exact log-space Numba PMFs).  
**Bundle**: `.ubj` stage boosters (cross-device portable between CUDA and CPU), `xgboost_count_meta.json` / `xgboost_hurdle_meta.json`, `feature_spec.json`, `series_metadata.csv`, `forecaster_meta.json`.

---

## 8. `RegimeRouterForecaster` (SBC Demand-Regime Router)

Source: [`models/router.py`](../../src/opti_stock/models/router.py)

Partitions series by their training SBC demand regime (`classify_demand_regimes`) and trains/scores two specialized sub-forecasters behind a single `ProbabilisticForecaster` interface:

- `primary_forecaster`: default `GLMForecaster(hurdle=True, velocity_tiers="demand_regime")` for active series (`smooth`, `erratic`, `lumpy`).
- `intermittent_forecaster`: default `EmpiricalQuantileForecaster(method="trailing", window=56)` for `intermittent_regimes=("intermittent",)`.
- `intermittent_zero_threshold`: optional cutoff in `[0, 1]` (e.g. `0.95`) so only ultra-sparse series above that zero rate go to `intermittent_forecaster`.

Saves both child bundles inside subdirectories and reloads seamlessly via `load_forecaster()`.

---

## 9. `EmpiricalQuantileForecaster` (Rolling Baseline)

Source: [`models/baseline.py`](../../src/opti_stock/models/baseline.py)

Non-parametric rolling empirical-quantile yardstick using `DenseHistory`:
- `method="trailing"` (default, `window=56`): empirical quantiles over the last `window` periods `[t - window, t)`.
- `method="seasonal"` (`n_seasons=8`, `seasonal_period=None`): empirical quantiles over the last `n_seasons` same-season periods (`t + h - k * seasonal_period`; `n_weeks` is accepted as an alias).

Produces the exact same quantile and mean columns as `CatBoostQuantileForecaster`, so it drops directly into `compute_lead_time_demand`, `evaluate_ddlt_calibration`, and `simulate_inventory`.

---

## 10. Legacy models & universal bundle loading

- **`LegacyPerHorizonCatBoostForecaster`** ([`models/legacy.py`](../../src/opti_stock/models/legacy.py)): the original one-CatBoost-model-per-horizon implementation, retained for backward compatibility with older saved bundles and ablation comparisons.
- **`load_forecaster(out_dir)`** ([`models/io.py`](../../src/opti_stock/models/io.py)): inspects `forecaster_meta.json` (and legacy metadata files) to automatically instantiate and load any saved forecaster (`GLMForecaster`, `CatBoostQuantileForecaster`, `XGBoostQuantileForecaster`, `XGBoostMeanForecaster`, `XGBoostCountForecaster`, `XGBoostHurdleForecaster`, `CatBoostCountForecaster`, `RegimeRouterForecaster`, `EmpiricalQuantileForecaster`, or `LegacyPerHorizonCatBoostForecaster`).

---

## 11. Quantile-to-PMF reconstruction & SBC regimes

- **Quantile → discrete PMF** ([`distributions/quantile.py`](../../src/opti_stock/distributions/quantile.py)): applies Chernozhukov rearrangement (`rearrange_quantiles`) to eliminate quantile crossings, clips at 0, linearly interpolates the CDF over integer grid points $0, 1, \dots, M$, and differences consecutive CDF values to obtain a valid discrete PMF.
- **SBC regime classification** ([`classify_demand_regimes`](../../src/opti_stock/time_series.py)): classifies every series into `smooth`, `erratic`, `intermittent`, or `lumpy` strictly from training periods using `SBC_ADI_THRESHOLD = 1.32` and `SBC_CV2_THRESHOLD = 0.49`.
