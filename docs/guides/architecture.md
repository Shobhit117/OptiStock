# Architecture & Codebase Guide

A complete map of OptiStock's package layout, layering, module responsibilities, extension points, and test suite.

## Contents

- [Repository layout](#repository-layout)
- [Four-layer architecture](#four-layer-architecture)
- [Import conventions and lazy exports](#import-conventions-and-lazy-exports)
- [Module-by-module reference](#module-by-module-reference)
- [Extension points](#extension-points)
- [Adapting OptiStock to other domains](#adapting-optistock-to-other-domains)
- [Testing](#testing)

---

## Repository layout

```text
OptiStock/
├── pyproject.toml
├── README.md
├── src/opti_stock/
│   ├── __init__.py                  # Lazy top-level re-exports (PEP 562)
│   ├── _panel.py                    # DenseHistory O(1) 2D panel indexing
│   ├── ddlt.py                      # Numba kernels (FFT, PMF, quantiles, DDLT) & DDLTCalculator
│   ├── logging_utils.py             # Console + rotating file logging helper
│   ├── time_granularity.py          # TimeGranularity & frequency parsing (D, h, 30min, W, ...)
│   ├── time_series.py               # DiscreteTimeSeries, TimeSeriesFeatureSpec, SBC regimes, compute_lead_time_demand
│   ├── distributions/
│   │   ├── __init__.py              # Lazy exports to avoid ddlt import cycle
│   │   ├── discrete.py              # PredictiveDistribution, DiscreteDistribution, TruncatedSupportWarning
│   │   ├── quantile.py              # ContinuousQuantileDistribution, rearrangement, PMF inversion, pinball/CRPS
│   │   └── probability_utils.py     # Method-of-moments fitters & discrete RMSE
│   ├── features/
│   │   ├── __init__.py
│   │   ├── calendar_dimension.py    # CalendarDimension (annual anchors + event mismatch context)
│   │   ├── blocks.py                # FeatureBlock ABC, PeriodGrid/PanelGrid, 6 built-in blocks
│   │   └── calendars/
│   │       ├── base.py              # CalendarSource ABC + registry
│   │       ├── gregorian.py         # GregorianCalendar
│   │       ├── hindu.py             # HinduCalendar, FestivalRule, DEFAULT_FESTIVAL_RULES
│   │       └── events.py            # EventCalendar
│   ├── models/
│   │   ├── __init__.py
│   │   ├── forecasters.py           # ProbabilisticForecaster, GLMForecaster, CatBoostQuantileForecaster, load_forecaster
│   │   ├── catboost_quantile.py     # HorizonStackSpec, stacked training, GPUQuantileEnsemble
│   │   ├── catboost_count.py        # CatBoostCountForecaster (Poisson / NB2 / hurdle count GBTs)
│   │   ├── xgboost_quantile.py      # XGBoostQuantileForecaster (GPU vector-leaf MultiQuantile)
│   │   ├── xgboost_count.py         # XGBoostCountForecaster & XGBoostHurdleForecaster (GPU/CPU Poisson / NB2 / hurdle)
│   │   ├── xgboost_mean.py          # XGBoostMeanForecaster (mean-only GBDT for hybrid King's policies)
│   │   ├── router.py                # RegimeRouterForecaster (SBC regime routing)
│   │   ├── baseline.py              # EmpiricalQuantileForecaster (trailing / seasonal baselines)
│   │   └── legacy.py                # LegacyPerHorizonCatBoostForecaster (deprecated per-horizon model)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── forecast_evaluation.py   # PanelSection / M5Section, WMAPE, non-randomized discrete PIT, WSPL
│   │   └── ddlt_calibration.py      # Convolved DDLT PIT, coverage, dispersion ratio, CRPS
│   ├── inventory/
│   │   ├── __init__.py
│   │   ├── economics.py             # Synthetic unit economics, 5 scenarios, causal store budgets
│   │   ├── newsvendor.py            # Single-location multi-product, multi-constraint newsvendor (ODA & HiGHS MILP)
│   │   ├── policies.py              # Composable ReplenishmentPolicy strategies & resolve_target_inventory
│   │   └── simulation.py            # InventorySimulator (MOQ, case packs, shelf life, lost sales / backlog) & KPIs
│   └── reporting/
│       ├── __init__.py
│       ├── builders.py              # SvgFlow interactive HTML benchmark reports & 16:9 slide deck builders
│       ├── charts.py                # Reusable SVG frontier, calibration, and cost-decomposition plots
│       └── labels.py                # Shared display labels, equations, and visual styling
├── scripts/                         # M5 data prep, pipeline & experiment runners
├── notebooks/                       # Colab notebook for full M5 benchmark
├── tests/                           # pytest suite + opt-in speed benchmarks
└── docs/                            # Guides, tutorials, theory, EXPERIMENTS.md, slides/
```

---

## Four-layer architecture

OptiStock is organized into four layers with clean boundaries so each layer can be used on its own or swapped out:

```mermaid
flowchart TD
    subgraph L1["1. Panel & Feature Engineering (time_series.py, time_granularity.py, _panel.py, features/)"]
        Raw["Raw Sales + Calendar + Prices + Events"] --> DTS["DiscreteTimeSeries"]
        DTS --> Spec["TimeSeriesFeatureSpec + series_metadata"]
        DTS --> Dense["DenseHistory (O(1) 2D Matrix)"]
    end

    subgraph L2["2. Multi-Horizon Forecasters (models/)"]
        DTS --> GLM["GLMForecaster (Poisson / NB2 / Hurdle)"]
        DTS --> CBQ["CatBoostQuantileForecaster (Global MultiQuantile / GPU Ensemble)"]
        DTS --> XGBQ["XGBoostQuantileForecaster (GPU multi_output_tree)"]
        DTS --> XGBM["XGBoostMeanForecaster (Mean-only)"]
        DTS --> CBC["CatBoostCountForecaster (Poisson / NB2 / Hurdle GBT)"]
        DTS --> Emp["EmpiricalQuantileForecaster"]
        Router["RegimeRouterForecaster"] -.-> GLM & CBQ & XGBQ & CBC & Emp
    end

    subgraph L3["3. Uncertainty Propagation & Distribution Algebra (ddlt.py, distributions/)"]
        GLM & CBC -->|"mu, alpha[, pi, lambda]"| CountK["Numba Log-Space Count PMF"]
        CBQ & XGBQ & Emp -->|"Quantile Grid"| QuantK["Numba Quantile-to-PMF"]
        LT["Lead-Time DiscreteDistribution"] --> DDLT["DDLTCalculator (Direct / FFT Convolution)"]
        CountK & QuantK --> DDLT
        DDLT --> Dist["Compound DDLT DiscreteDistribution"]
    end

    subgraph L4["4. Evaluation, Optimization & Simulation (evaluation/, inventory/)"]
        Dist --> Calib["evaluate_ddlt_calibration (PIT, Coverage, CRPS)"]
        Dist --> NV["solve_constrained_newsvendor (Numba ODA & Zero-SOS2 HiGHS MILP)"]
        Dist & XGBM --> Pol["resolve_target_inventory (quantile / kings / forecast_kings / newsvendor)"]
        NV & Pol --> Sim["InventorySimulator (Numba Parallel Trajectory + MC)"]
        Sim --> KPIs["InventorySimulationResult (Fill Rate, Stock, Accrual Cost, P&L)"]
    end
```

---

## Import conventions and lazy exports

The package root [`src/opti_stock/__init__.py`](../../src/opti_stock/__init__.py) uses PEP 562 module-level `__getattr__` to lazily re-export all public classes and functions. Importing `opti_stock` does **not** eagerly import `catboost`, `xgboost`, `statsmodels`, or `matplotlib` until you touch a symbol that needs them.

```python
# Recommended for application code:
from opti_stock import (
    DiscreteTimeSeries,
    GLMForecaster,
    XGBoostQuantileForecaster,
    compute_lead_time_demand,
    simulate_inventory,
)

# Subpackage imports are also supported:
from opti_stock.features import CalendarDimension, GregorianCalendar, EventCalendar
from opti_stock.inventory import generate_economic_scenario
```

---

## Module-by-module reference

### Core infrastructure

| Module | What it does | Why it exists |
|---|---|---|
| [`time_series.py`](../../src/opti_stock/time_series.py) | `DiscreteTimeSeries`, `TimeSeriesFeatureSpec`, `classify_demand_regimes`, `compute_lead_time_demand`, `compute_distribution_dict` | Leak-free balanced panel builder, serializable feature replay, SBC classification, and unified DDLT dispatcher. |
| [`time_granularity.py`](../../src/opti_stock/time_granularity.py) | `TimeGranularity`, `parse_time_granularity` | Generalizes horizons, lags, calendar alignment, and holding-cost rates across daily, sub-daily (`h`, `30min`), and super-daily (`W`, `MS`) data. |
| [`_panel.py`](../../src/opti_stock/_panel.py) | `DenseHistory` | Maps `(series, period)` into a contiguous 2D `float64` matrix for $O(1)$ window slicing in DDLT and empirical baselines. |
| [`ddlt.py`](../../src/opti_stock/ddlt.py) | Numba kernels (`_convolve_1d_numba`, `_fft_convolve_radix2_numba`, `_count_pmf_truncated_numba`, `_quantiles_to_pmf_numba`, `_random_sum_aligned_numba`, ...) and `DDLTCalculator` | High-speed, allocation-minimal discrete distribution algebra and compound lead-time demand propagation. |
| [`logging_utils.py`](../../src/opti_stock/logging_utils.py) | `setup_logging` | Standardized console and optional file logging for pipelines and scripts. |

### Distributions (`distributions/`)

| Module | Key symbols | Role |
|---|---|---|
| [`distributions/discrete.py`](../../src/opti_stock/distributions/discrete.py) | `PredictiveDistribution`, `DiscreteDistribution`, `TruncatedSupportWarning`, `compute_best_fit_distribution` | Unified 1D discrete PMF type with `+`, `@`, `random_sum`, `quantile`, `cdf_at`, `crps`, `sample`, tail-lumping truncation tracking. |
| [`distributions/quantile.py`](../../src/opti_stock/distributions/quantile.py) | `DEFAULT_QUANTILES`, `rearrange_quantiles`, `quantiles_to_distribution`, `quantiles_to_mean`, `ContinuousQuantileDistribution`, `pinball_loss`, `quantile_crps` | Bridges quantile-grid predictions to discrete PMFs and proper scoring rules. |
| [`distributions/probability_utils.py`](../../src/opti_stock/distributions/probability_utils.py) | `fit_nbinom`, `fit_binom`, `fit_poisson`, `fit_geom`, `fit_uniform`, `rmse_discrete`, `plot_distr_fit` | Closed-form method-of-moments fitters for stationary fallback distributions and lead-time histograms. |

### Feature engineering (`features/`)

| Module | Key symbols | Role |
|---|---|---|
| [`features/calendars/base.py`](../../src/opti_stock/features/calendars/base.py) | `CalendarSource`, `register_source`, `source_from_config` | Pluggable calendar interface with JSON config serialization. |
| [`features/calendars/gregorian.py`](../../src/opti_stock/features/calendars/gregorian.py) | `GregorianCalendar` | Weekday, Fourier seasonality, month boundaries, paydays, public holidays. |
| [`features/calendars/hindu.py`](../../src/opti_stock/features/calendars/hindu.py) | `HinduCalendar`, `FestivalRule`, `DEFAULT_FESTIVAL_RULES`, `MASA_NAMES` | Dependency-free astronomical lunisolar calendar (tithi, masa, adhika masa, derived festivals). |
| [`features/calendars/events.py`](../../src/opti_stock/features/calendars/events.py) | `EventCalendar` | Pre/post event windows, days to/since, tracked-event proximity, multi-day events. |
| [`features/calendar_dimension.py`](../../src/opti_stock/features/calendar_dimension.py) | `CalendarDimension`, `ANCHORS` | Merges calendar sources and precomputes multi-calendar annual anchors + event mismatch context once per date. |
| [`features/blocks.py`](../../src/opti_stock/features/blocks.py) | `FeatureBlock`, `CalendarFeatureBlock`, `DemandStatsBlock`, `AnnualLagBlock`, `EventLiftBlock`, `HierarchyBlock`, `IntradayFeatureBlock`, `PeriodDateMapper`, `PeriodGrid` | Vectorized, leak-free feature blocks registered in `TimeSeriesFeatureSpec` and replayed automatically at inference. |

### Forecasting models (`models/`)

| Module | Key symbols | Role |
|---|---|---|
| [`models/forecasters.py`](../../src/opti_stock/models/forecasters.py) | `ProbabilisticForecaster`, `GLMForecaster`, `CatBoostQuantileForecaster`, `GLMModel`, `load_forecaster`, `compute_forecasting_metrics`, `evaluate_quantile_forecasts` | Core forecaster ABC, fast Numba-assisted Poisson/NB2/hurdle GLMs, global multi-horizon CatBoost wrapper, universal bundle loader. |
| [`models/catboost_quantile.py`](../../src/opti_stock/models/catboost_quantile.py) | `HorizonStackSpec`, `build_stacked_horizon_frame`, `GPUQuantileEnsemble`, `CatBoostQuantileModel` | Horizon stacking, target-day covariate alignment, staggered zero thinning, CPU `MultiQuantile` and GPU ensemble training. |
| [`models/catboost_count.py`](../../src/opti_stock/models/catboost_count.py) | `CatBoostCountForecaster`, `CatBoostCountModel` | Parametric count GBT (Poisson mean + held-out NB2 dispersion, optional zero-hurdle stage). |
| [`models/xgboost_quantile.py`](../../src/opti_stock/models/xgboost_quantile.py) | `XGBoostQuantileForecaster`, `XGBoostQuantileModel`, `is_xgboost_cuda_available`, `resolve_xgboost_device` | GPU-native vector-leaf `multi_output_tree` `reg:quantileerror` with `log1p` equivariance and two-regime `base_margin`. |
| [`models/xgboost_mean.py`](../../src/opti_stock/models/xgboost_mean.py) | `XGBoostMeanForecaster`, `XGBoostMeanModel` | Fast mean-only global multi-horizon XGBoost forecaster (used to power hybrid `forecast_kings` policies). |
| [`models/router.py`](../../src/opti_stock/models/router.py) | `RegimeRouterForecaster` | Routes SBC demand regimes to specialized sub-forecasters behind one `ProbabilisticForecaster` API. |
| [`models/baseline.py`](../../src/opti_stock/models/baseline.py) | `EmpiricalQuantileForecaster` | Trailing or weekday-seasonal rolling empirical-quantile yardstick. |
| [`models/legacy.py`](../../src/opti_stock/models/legacy.py) | `LegacyPerHorizonCatBoostForecaster` | Deprecated one-model-per-horizon CatBoost retained for backward-compatible bundle loading and ablations. |

### Evaluation & inventory (`evaluation/`, `inventory/`)

| Module | Key symbols | Role |
|---|---|---|
| [`evaluation/forecast_evaluation.py`](../../src/opti_stock/evaluation/forecast_evaluation.py) | `PanelSection`, `build_panel_sections`, `M5Section`, `build_m5_sections`, `populate_model_quantiles`, `evaluate_quantile_wmape`, `evaluate_forecast_pit`, `evaluate_wspl` | Rolling-origin section builder, multi-quantile WMAPE, non-randomized discrete PIT, and M5 WSPL. |
| [`evaluation/ddlt_calibration.py`](../../src/opti_stock/evaluation/ddlt_calibration.py) | `evaluate_ddlt_calibration`, `DDLTCalibrationResult` | Decision-level DDLT PIT, service-level coverage, dispersion ratio, pinball loss, and CRPS. |
| [`inventory/economics.py`](../../src/opti_stock/inventory/economics.py) | `ECONOMIC_SCENARIOS`, `generate_economic_scenario`, `generate_economic_scenario_suite`, `attach_dynamic_economics`, `validate_economic_dataframe` | Causal hierarchical retail unit economics and scale-free working-capital store budgets. |
| [`inventory/newsvendor.py`](../../src/opti_stock/inventory/newsvendor.py) | `NewsvendorResult`, `GaussianDemandDistribution`, `PackedDDLTBundle`, `solve_constrained_newsvendor`, `solve_constrained_newsvendor_kings`, `solve_multi_product_newsvendor`, `solve_multi_product_newsvendor_kings`, `solve_packed_newsvendor_matrix`, `solve_kings_newsvendor_matrix`, `build_shelf_life_distribution`, `compute_shelf_life_demand` | Single-location multi-product, multi-constraint newsvendor solvers (compiled Numba ODA coordinate 1D binary search + zero-SOS2 HiGHS LP/MILP + shelf-life perishability). |
| [`inventory/simulation.py`](../../src/opti_stock/inventory/simulation.py) | `InventorySimulator`, `simulate_inventory`, `resolve_target_inventory`, `compute_kings_target_inventory`, `compute_forecast_kings_target_inventory`, `compute_simulation_kpis`, `REGIME_ADAPTIVE_ROUNDING` | Multi-period inventory simulator with Numba-parallel trajectories, Monte Carlo bands, warm-up, and operational + financial KPIs. |

---

## Extension points

OptiStock provides three clean extension interfaces:

### 1. Custom `ProbabilisticForecaster`

Subclass [`ProbabilisticForecaster`](../../src/opti_stock/models/forecasters.py) and implement `fit(ts)`, `predict(ts, ...)`, `compute_ddlt(...)`, `save(out_dir)`, and `load(out_dir)`:

- Call `self._bind_training_context(ts)` inside `fit()` so `feature_spec_`, `series_metadata_`, and column lists are captured automatically.
- Use `self._resolve_inference_inputs(ts=ts, df=df, period=period)` inside `predict()` so your model automatically inherits `transform()` and `predict_from_raw()`.
- Emit `target_t_plus_<h>_mu` (and optionally `_q<level>` or count parameters) so `DDLTCalculator`, `evaluate_quantile_wmape`, and `simulate_inventory` work out of the box.

### 2. Custom `FeatureBlock`

Subclass [`FeatureBlock`](../../src/opti_stock/features/blocks.py) and decorate it with `@register_block`:

```python
from opti_stock.features import FeatureBlock, register_block

@register_block
class MyCustomBlock(FeatureBlock):
    block_type = "my_custom_block"

    def params(self):
        return {"window": self.window}

    def compute(self, ts, grid):
        # Compute leak-free columns using grid and attach to ts.df
        ...
```

Once registered, `ts.add_feature_block(MyCustomBlock(...))` records its config in `TimeSeriesFeatureSpec` and replays it automatically inside `load_forecaster(...).predict_from_raw(...)`.

### 3. Custom `CalendarSource`

Subclass [`CalendarSource`](../../src/opti_stock/features/calendars/base.py) with `@register_source` and implement `build(dates)`, `params()`, and `categorical_columns()`. Pass it into `CalendarDimension([GregorianCalendar(), MyCalendar()])` to integrate any regional or domain calendar.

---

## Adapting OptiStock to other domains

OptiStock has no M5-specific logic inside `src/opti_stock/`. Any problem with **non-negative integer counts per entity per period** and a **random replenishment or response delay** fits directly:

| Domain | Demand | Lead time | Decision |
|---|---|---|---|
| Retail / e-commerce | Units sold per SKU-store-day | Supplier delivery time | Order-up-to stock target |
| Spare parts / MRO | Part failures per site-week | Procurement / repair time | Spare-parts buffer |
| Healthcare | Patient arrivals / drug usage | Restocking delay | Bed or pharmacy inventory |
| Staffing / call centers | Calls per 30-min interval | Rostering / ramp delay | Staffing level at target SL |
| Manufacturing | Component consumption | Production lead time | Raw-material safety stock |

You can also bring **external forecasts** (from any third-party model) as quantile columns or mean predictions and enter OptiStock directly at `DDLTCalculator` or `simulate_inventory`.

---

## Testing

Run the test suite from the repository root:

```bash
python -m pytest -q                    # all functional tests (timing benchmarks skipped)
python -m pytest -m benchmark -s -q    # speed benchmarks with printed timings
```

| Test file | What it verifies |
|---|---|
| `tests/test_quantile_distribution.py` | Quantile rearrangement, PMF inversion, `ContinuousQuantileDistribution`, pinball loss, CRPS |
| `tests/test_quantile_search.py` | Adaptive quantile lookup, running-max monotone CDFs, defective PMF edge cases |
| `tests/test_ddlt_benchmark.py` | Numerical equivalence and speedup of Numba/FFT DDLT vs. legacy pure-NumPy implementation |
| `tests/test_glm_ddlt_numba.py` | Numba GLM/hurdle-GLM fitting, log-space PMF kernels, and DDLT parity |
| `tests/test_feature_engineering.py` | Hindu festival dates (2022–2025), adhika masa, event windows, annual anchors, leak-freedom, replay |
| `tests/test_time_granularity.py` | Sub-daily (`h`, `30min`), daily, and super-daily (`W`, `MS`) panels, `IntradayFeatureBlock`, holding-cost scaling |
| `tests/test_global_multi_horizon_catboost.py` | `HorizonStackSpec`, stacked CatBoost training, save/load, parity |
| `tests/test_catboost_count.py` | `CatBoostCountForecaster` Poisson / NB2 / hurdle variants and DDLT |
| `tests/test_xgboost_quantile.py` | `XGBoostQuantileForecaster` `log1p` equivariance, two-regime `base_margin`, save/load |
| `tests/test_demand_regimes_and_router.py` | SBC classification, `RegimeRouterForecaster` routing, save/load |
| `tests/test_forecast_evaluation.py` | `M5Section`, WMAPE, non-randomized discrete PIT, WSPL |
| `tests/test_ddlt_calibration.py` | `evaluate_ddlt_calibration` PIT, coverage, dispersion ratio, CRPS |
| `tests/test_kings_vs_ddlt.py` | King's formula, `forecast_kings`, regime-adaptive rounding, warm-up, simulation conservation identities |
| `tests/test_economic_scenarios.py` | Causal synthetic economics, 5 scenarios, budget tightness, validation |
| `tests/test_newsvendor_policies_and_xgb_mean.py` | `XGBoostMeanForecaster`, packed DDLT & King's multi-product newsvendor solvers |
