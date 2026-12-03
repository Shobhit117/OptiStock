# probabilistic-modeling

**Probabilistic demand forecasting → lead-time demand → inventory decisions → simulation**, in one Python library.

Most forecasting projects stop at a point forecast. Inventory decisions need the **full distribution of demand over the replenishment lead time**, combined with product economics and operational constraints. This library connects all of those steps, with Numba-accelerated distribution algebra underneath.

```text
Sales history + calendar / price / promo covariates
                     │
     DiscreteTimeSeries  (leak-free features, future-known covariates)
                     │
     Forecaster  ── GLM / hurdle GLM  ·  global CatBoost multi-quantile  ·  CatBoost count (Poisson / NB / hurdle)
                     │
     Daily discrete predictive distributions
                     │
     DDLT: demand during stochastic lead time + review period  (Numba / FFT)
                     │
     Target inventory ── service-level quantile  or  budgeted multi-product newsvendor
                     │
     Multi-period inventory simulation  →  fill rate, service level, stock, profit
```

> **Status:** active development (v0.3, alpha). The public API may still change. The M5 example uses synthetic lead-time and cost data.

📖 **Full documentation (architecture, models, tutorials):** [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md)
🔍 **Codebase & algorithm deep-dive guide (what/where/why for every module & `ddlt.py` internals):** [`docs/CODEBASE_GUIDE.md`](docs/CODEBASE_GUIDE.md)
📊 **Benchmark results (M5 forecasting, PIT calibration & King's Formula vs. DDLT simulations):** [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md)
🎓 **Theory slides (LaTeX/Beamer):** [`docs/slides/prob_forecasting_main.pdf`](docs/slides/prob_forecasting_main.pdf)

---

## Highlights

- **Forecasting**
  - Panel feature engineering with lags, rolling stats, calendar and external features — no train/test leakage, and production mode with **future-known covariates** (planned promotions, holidays, prices).
  - **Pluggable feature blocks** ([`docs/FEATURE_ENGINEERING.md`](docs/FEATURE_ENGINEERING.md)): Gregorian, **Hindu lunisolar** (tithi, masa, adhika masa, derived festival dates) and event calendars combined in a calendar dimension; weekday / Gregorian / Hindu / festival-aligned **annual lags** with historical event context (event this year vs. last year), event-excluded baselines, shrunk historical festival lifts, and hierarchy features.
  - Grouped **Poisson / negative-binomial GLMs** with automatic overdispersion detection, plus a **zero-hurdle GLM** for intermittent demand.
  - **Single global multi-horizon CatBoost `MultiQuantile`** model: all 14 horizons stacked into one model with target-day-aligned covariates and an explicit `horizon` feature (~3× faster than one model per horizon, with equal or better accuracy).
  - **GPU-native multi-quantile XGBoost (`XGBoostQuantileForecaster`)**: vector-leaf `multi_output_tree` `reg:quantileerror` on CUDA with monotone-equivariant `log1p` scaling and two-regime `base_margin` anchoring — trains all 13 quantiles jointly in one GPU model (~46s per 3,049-SKU store on an 8 GB RTX 4060 Ti, with zero structural quantile crossovers).
  - **Parametric count GBTs** (`CatBoostCountForecaster`): CatBoost Poisson mean + NB dispersion fitted on held-out data, optionally as a zero-hurdle model, giving exact count PMFs.
  - **Syntetos–Boylan demand-regime classification** (smooth / erratic / intermittent / lumpy), used for stratified metrics, GLM partitioning, and a `RegimeRouterForecaster` that routes regimes to different models.
  - Quantile grid → proper discrete PMF (monotone rearrangement, interpolation, tail extrapolation).
  - **Train once, predict many times**: self-contained model bundles (`save` / `load_forecaster` / `predict_from_raw`) that replay feature engineering on new raw data.
- **Uncertainty propagation**
  - `DiscreteDistribution` algebra: convolution, i.i.d. and non-identical random sums, quantiles, CDF, CRPS, sampling.
  - Demand during lead time + review period as a mixture of convolutions, with adaptive direct/FFT Numba kernels (up to ~49× faster on large supports).
- **Decisions & evaluation**
  - Service-level DDLT quantile targets, classical **King's formula** (`policy="kings"`), **hybrid ML forecast cycle stock + King's safety stock** (`policy="forecast_kings"`), or **budget-constrained multi-product newsvendor** (`policy="newsvendor"`).
  - **Numba-parallel inventory simulation** with stochastic lead times, lost sales or backorders, Monte Carlo KPI bands, and economic P&L.
  - Metrics: WMAPE, pinball loss, quantile coverage, CRPS, fill rate, cycle service level, turnover, profit.

---

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone <repo-url>
cd probabilistic_modeling
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\Activate.ps1
pip install -e .              # core library
pip install -e ".[m5,dev]"    # + M5 example scripts and tests
pip install -e ".[fft]"       # optional: rocket-fft for NumPy FFT inside Numba
```

| Extra | Adds | Needed for |
|---|---|---|
| *(core)* | numpy, pandas, scipy, statsmodels, numba, catboost, matplotlib | the library |
| `m5` | polars, pyarrow, requests | downloading/processing M5, Parquet I/O |
| `fft` | rocket-fft | optional faster FFT path |
| `dev` | pytest (+ `m5` deps) | running the tests |

---

## Quick start

```python
from probabilistic_modeling import (
    DiscreteTimeSeries, GLMForecaster, compute_lead_time_demand,
    DiscreteDistribution, simulate_inventory,
)

# 1. Features from a long panel: one row per (store_id, item_id, day) with integer demand
ts = DiscreteTimeSeries(sales_df, ts_id_cols=["store_id", "item_id"], period_col="day",
                        var_col="demand", num_future_targets=7, num_test_days=28)
ts.add_calendar_features(calendar_df, "wday")

# 2. Probabilistic forecast
forecaster = GLMForecaster(train_groups=["store_id"])
forecaster.fit(ts)
forecaster.save("artifacts/glm_bundle")          # reusable later via load_forecaster()

# 3. Demand during lead time (+ 1-day review period) for every test day
lead_time = {"CA_1": DiscreteDistribution.from_parametric("poisson", (3.0, 1))}
ddlt = compute_lead_time_demand(ts, forecaster, lead_time=lead_time, lead_time_keys=["store_id"],
                                cycle_time=1, return_distribution=True, pred_first_day=False)

# 4. Simulate a 95% service-level policy over the test period
result = simulate_inventory(ddlt, lead_time=lead_time, lead_time_keys=["store_id"],
                            policy="quantile", service_level=0.95, n_mc_simulations=100)
print(result.summary_df[["fill_rate", "cycle_service_level", "avg_on_hand"]])
```

More walkthroughs (CatBoost, model reuse, newsvendor targets, policy comparison, using the distribution algebra on its own, adapting to other domains) are in [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md#6-tutorials).

---

## End-to-end M5 example

Run from the repository root.

```bash
# 1. Download (with MD5 check), reshape and partition M5; generate synthetic lead times & economics
python scripts/process_m5_dataset.py --download

# 2. Forecast → DDLT → targets → simulation, store by store
python scripts/run_m5_pipeline.py --model glm
python scripts/run_m5_pipeline.py --model catboost --catboost-iterations 400 --catboost-train-days 365
python scripts/run_m5_pipeline.py --model glm --target-policy quantile --service-level 0.95

# 3. Is the DDLT calibrated, and does the model beat a naive baseline on decisions?
python scripts/run_m5_pipeline.py --model glm --stores CA_1 --target-policy quantile \
    --evaluate-ddlt --baseline trailing
```

<details>
<summary>All <code>run_m5_pipeline.py</code> options</summary>

| Flag | Default | Description |
|---|---|---|
| `--model` | `glm` | `glm` or `catboost` |
| `--target-policy` | `newsvendor` | `newsvendor` (budgeted) or `quantile` |
| `--service-level` | `0.95` | Quantile used with `--target-policy quantile` |
| `--budget-per-store` | `15000` | Purchasing budget per store per decision day |
| `--stores` | all | Subset of stores, e.g. `--stores CA_1 TX_2` |
| `--evaluate-ddlt` | off | Write DDLT calibration reports (coverage, PIT, dispersion ratio, CRPS) |
| `--baseline` | `none` | `trailing` / `seasonal` empirical-quantile baseline through the same DDLT, policy and simulation |
| `--baseline-window` | `56` | Baseline history window in days |
| `--quantiles` | `0.05 … 0.99` | Quantile grid for CatBoost |
| `--catboost-iterations` | `1000` | Max boosting iterations of the global multi-horizon CatBoost model |
| `--catboost-train-days` | `730` | Training history window (`0` = all) |
| `--synthetic-data-dir` | `data/synthetic_data` | Lead-time & newsvendor inputs |
| `--m5-data-dir` | `data/m5-forecasting-accuracy/partitioned_data` | Partitioned M5 Parquet files |
| `--out-dir` | `data/output` | Output directory |
| `--log-file` | – | Optional log file |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

</details>

**Outputs** (in `data/output/`, CatBoost files carry a `_catboost` suffix):

| File | Content |
|---|---|
| `glm_models_<STORE>/`, `catboost_models_<STORE>/` | Reusable forecaster bundles (`load_forecaster`) |
| `model_data_<STORE>.csv`, `feature_importance_catboost_<STORE>.csv` | GLM coefficients / CatBoost feature importances |
| `predictions[_catboost]_<STORE>.csv` | Horizon means, quantiles and `target_inventory` per item-day |
| `wmape_store*.csv`, `wmape_store_cat*.csv` | Point accuracy by store / category |
| `quantile_metrics_catboost.csv` | Pinball loss, coverage, CRPS per horizon and quantile |
| `simulation_store*.csv`, `simulation_store_cat*.csv` | Inventory simulation KPIs by store / category (one row per model) |
| `ddlt_calibration_{summary,coverage,pit}*.csv` | DDLT calibration report (`--evaluate-ddlt`) |
| `decision_benchmark*.csv`, `predictions_empirical_*_<STORE>.csv` | Model vs. baseline decision KPIs (`--baseline`) |

### Multi-section M5 forecasting & PIT calibration benchmark (`run_m5_experiments.py`)

Trains and evaluates any subset of the implemented models across multiple 1-year training + 14-day test sections of the M5 dataset:

| Group | `--models` names |
|---|---|
| Core (default) | `glm`, `glm_hurdle`, `catboost`, `empirical_trailing`, `empirical_seasonal` |
| Count GBTs | `catboost_poisson`, `catboost_nbinom`, `catboost_hurdle`, `catboost_hurdle_poisson` |
| Regime routers | `router_glm_emp`, `router_glm_emp95`, `router_cb_hurdle`, `router_cb_emp` (or `all_with_routers`) |
| Legacy | `legacy_catboost` (one CatBoost model per horizon) |

Evaluation covers:
1. **Multi-quantile WMAPE & Pinball WMAPE** (`evaluate_quantile_wmape`) across all quantiles (`q0.05 .. q0.99` and `mean`) at individual horizons, pooled across horizons (`all_horizons`), and summed across the 14-day horizon (`horizon_sum`).
2. **Probability Integral Transform (PIT) distributions** (`evaluate_forecast_pit` & `evaluate_ddlt_calibration`) at both the daily horizon level and the convolved DDLT level (`pit_mean`, `pit_std`, `pit_mae`, `pit_rmse`, `pit_ks`, decile histograms, and discrete-corrected PIT coverage).
3. **WSPL** (M5 weighted scaled pinball loss, `evaluate_wspl`), overall and stratified by demand regime.

```bash
# Run all 5 models across all 1-year sections (5 sections across 1,941 days) on store CA_1
python scripts/run_m5_experiments.py --stores CA_1

# Overlapping 6-month stride (step_days=180) across multiple stores
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --train-days 365 --test-days 14 --step-days 180

# Quick smoke run on 100 SKUs and 2 sections
python scripts/run_m5_experiments.py --stores CA_1 --max-sections 2 --sample-skus 100
```

---

## Repository layout

```text
src/probabilistic_modeling/
├── distributions/   discrete.py · quantile.py · probability_utils.py
├── models/          forecasters.py (base, GLM, global CatBoost quantile, load_forecaster)
│                    catboost_quantile.py · xgboost_quantile.py (GPU multi-quantile) · catboost_count.py
│                    router.py (SBC regime router) · baseline.py (empirical) · legacy.py
├── evaluation/      forecast_evaluation.py (WMAPE, PIT, WSPL, M5 sections) · ddlt_calibration.py
├── inventory/       newsvendor.py · simulation.py
├── ddlt.py          Numba kernels + DDLTCalculator
├── time_series.py   DiscreteTimeSeries + TimeSeriesFeatureSpec + demand-regime classification
├── features/        calendars (Gregorian · Hindu · events) · CalendarDimension · feature blocks
└── logging_utils.py
scripts/             process_m5_dataset.py · run_m5_pipeline.py · run_m5_experiments.py · run_kings_vs_ddlt_experiment.py
tests/               pytest suite + benchmarks vs. legacy implementation
docs/                DOCUMENTATION.md · FEATURE_ENGINEERING.md · CODEBASE_GUIDE.md · BENCHMARK_RESULTS.md · slides/
data/                (git-ignored) raw, processed and output data
```

---

## Development

```bash
python -m pytest -q                       # full test suite (timing benchmarks are skipped)
python -m pytest -m benchmark -s -q       # speed benchmarks with printed timings
```

Numba kernels are JIT-compiled on first use and cached on disk, so the first run is slower.

### Roadmap

- [x] Leak-free feature engineering, production mode with future-known covariates
- [x] Poisson / NB GLMs and CatBoost multi-quantile models
- [x] Quantile → distribution reconstruction, CRPS
- [x] Numba DDLT with adaptive FFT convolution
- [x] Budgeted multi-product newsvendor
- [x] Reusable forecaster bundles
- [x] Multi-period inventory simulation with decision KPIs
- [x] `src/` package layout
- [x] DDLT calibration report + empirical-quantile baseline
- [x] Numba GLM → DDLT path (~20× faster)
- [x] Rolling-origin multi-section M5 benchmark (WMAPE, PIT, WSPL, DDLT calibration)
- [x] SBC demand-regime classification, hurdle GLM, regime router
- [x] Single global multi-horizon CatBoost (replaces one model per horizon)
- [x] Parametric count GBTs (Poisson / NB / hurdle CatBoost)
- [x] GLM vs CatBoost decision benchmarking (King's formula vs DDLT simulations)
- [ ] Inventory policy experiments (base-stock, (s, S), (R, s, S), service-level vs newsvendor)
- [ ] Constrained replenishment (budget, capacity, MOQ) inside the simulation
- [ ] Publish to PyPI

---

## Disclaimer

For research, experimentation and education. The synthetic lead-time and economic inputs do not represent any real retailer; validate data, assumptions, calibration and operational constraints before using outputs for real decisions.

## Acknowledgements

Uses the [M5 Forecasting Accuracy](https://zenodo.org/records/12636070) dataset, originally released for the M5 competition.
