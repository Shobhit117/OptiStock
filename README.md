# OptiStock

**From probabilistic demand forecasts to inventory decisions — in one Python library.**

Most forecasting projects stop at a point forecast. Replenishment decisions, however, need the **full distribution of demand over the lead time and review period**, combined with unit economics and operational constraints. OptiStock connects every step of that chain — forecasting, uncertainty propagation, target-inventory policies and multi-period simulation — on top of fast, Numba-accelerated discrete distribution algebra.

```mermaid
flowchart LR
    A["Sales history<br/>+ calendar, price, promo"] --> B["DiscreteTimeSeries<br/>leak-free features"]
    B --> C["Forecaster<br/>GLM · CatBoost · XGBoost · count GBTs · router"]
    C --> D["Daily predictive<br/>distributions"]
    D --> E["DDLT<br/>lead time + review period"]
    E --> F["Target inventory<br/>quantile · King's · newsvendor"]
    F --> G["Inventory simulation<br/>fill rate · stock · cost"]
```

> [!NOTE]
> **Status:** v0.3 (alpha) — the public API may still change. OptiStock is installed as the `opti-stock` distribution and imported as **`opti_stock`**.

---

## Why OptiStock?

| You want to… | OptiStock gives you… |
|---|---|
| Forecast intermittent, count-valued retail demand | Poisson / negative-binomial / zero-hurdle GLMs, count GBTs and multi-quantile gradient boosting that all return proper **discrete** predictive distributions |
| Know how much stock covers the next *L* days | Exact **demand during lead time (DDLT)** distributions under stochastic lead times and periodic review (direct / FFT convolutions in Numba) |
| Turn forecasts into decisions | Service-level quantile targets, classical **King's formula**, hybrid forecast + King's, and **budget-constrained multi-product newsvendor** |
| Check that decisions actually work | **Numba-parallel inventory simulation** with lost sales or backorders, warm-up, Monte Carlo bands and accrual cost / P&L KPIs |
| Trust your uncertainty estimates | WMAPE, pinball, CRPS, discrete **PIT calibration**, WSPL and DDLT-level calibration reports |
| Use rich calendars | Gregorian, event and **Hindu lunisolar** calendars, festival-aligned annual lags and event-lift features as pluggable feature blocks |

## Feature overview

- **Forecasting models** — `GLMForecaster` (Poisson / NB / hurdle, SBC regime partitioning), global multi-horizon `CatBoostQuantileForecaster`, GPU-native `XGBoostQuantileForecaster`, `XGBoostMeanForecaster`, parametric `XGBoostCountForecaster` & `XGBoostHurdleForecaster` (GPU/CPU Poisson / NB / hurdle), `CatBoostCountForecaster` (Poisson / NB / hurdle), `RegimeRouterForecaster`, and `EmpiricalQuantileForecaster` baselines. → [Model guide](docs/guides/models.md)
- **Feature engineering** — leak-free lags and rolling statistics, future-known covariates (planned promotions, prices, holidays), calendar dimensions with annual anchors, event lifts, hierarchy features, intraday features. → [Feature-engineering guide](docs/guides/feature-engineering.md)
- **Any time granularity** — daily, weekly, monthly or sub-daily panels via `TimeGranularity`. → [Tutorial 11](docs/tutorials/11-time-granularity.md)
- **Distribution algebra** — `DiscreteDistribution` with convolution, random sums, quantiles, CDF, CRPS and sampling; quantile grids → proper PMFs. → [Tutorial 10](docs/tutorials/10-distribution-algebra.md)
- **Inventory layer** — DDLT, target policies, newsvendor solvers, synthetic unit economics and budgets, simulation KPIs. → [Inventory guide](docs/guides/inventory.md)
- **Train once, predict many times** — self-contained model bundles (`save` / `load_forecaster` / `predict_from_raw`) that replay feature engineering on new raw data. → [Tutorial 05](docs/tutorials/05-save-load-production.md)

---

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone https://github.com/<your-github-user>/OptiStock.git
cd OptiStock
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\Activate.ps1
pip install -e .              # core library
pip install -e ".[m5,dev]"    # + M5 example scripts and the test suite
pip install -e ".[fft]"       # optional: rocket-fft for NumPy FFT inside Numba
```

| Extra | Adds | Needed for |
|---|---|---|
| *(core)* | numpy, pandas, scipy, statsmodels, numba, catboost, xgboost, matplotlib | the library |
| `m5` | polars, pyarrow, requests | downloading / processing M5, Parquet I/O |
| `fft` | rocket-fft | optional faster FFT path inside Numba |
| `dev` | pytest (+ `m5` dependencies) | running the tests |

GPU training (CatBoost / XGBoost CUDA) is optional. See [Getting started](docs/getting-started.md) for details and troubleshooting.

---

## Quick start

```python
from opti_stock import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
    simulate_inventory,
)

# 1. Leak-free panel features from a long DataFrame (store_id, item_id, day, demand)
ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

# 2. Fit a zero-hurdle count GLM (or CatBoostQuantileForecaster / XGBoostQuantileForecaster)
forecaster = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
forecaster.fit(ts)
forecaster.save("artifacts/glm_bundle")            # reload anytime via load_forecaster()

# 3. Demand during stochastic lead time (+ 1-day review period)
lead_time = {"CA_1": DiscreteDistribution.from_parametric("poisson", (3.0, 1))}
ddlt = compute_lead_time_demand(
    ts, forecaster, lead_time=lead_time, lead_time_keys=["store_id"],
    cycle_time=1, return_distribution=True, pred_first_period=False,
)

# 4. Simulate a 95% service-level replenishment policy
result = simulate_inventory(
    ddlt, lead_time=lead_time, lead_time_keys=["store_id"],
    policy="quantile", service_level=0.95, ts_id_cols=["store_id", "item_id"],
    n_mc_simulations=100,
)
print(result.summary_df[["fill_rate", "cycle_service_level", "avg_on_hand"]])
```

Continue with the [5-minute quick-start tutorial](docs/tutorials/01-quickstart.md), which explains every step and output.

---

## Documentation

| | |
|---|---|
| 🚀 [Getting started](docs/getting-started.md) | Installation, first forecast, troubleshooting |
| 🧠 [Core concepts](docs/concepts.md) | The pipeline, data contracts, horizons, distributions, glossary |
| 🎓 [Tutorials](docs/tutorials/README.md) | 12 hands-on, step-by-step tutorials with learning paths |
| 📚 [Guides](docs/index.md#guides) | Architecture, feature engineering, models, evaluation, inventory, performance, scripts |
| 📐 [Theory](docs/index.md#theory) | Inventory math, multi-constraint newsvendor (Lagrangian & MILP), synthetic economics, GLM-tree note, [slides (PDF)](docs/slides/prob_forecasting_main.pdf) |
| 📊 [Experiments](docs/EXPERIMENTS.md) | Every benchmark on M5, headline results and exact reproduction commands |

Start at the **[documentation home](docs/index.md)**.

---

## Results at a glance

Highlights from our full-scale M5 Walmart benchmarks (**9,147 SKUs** across `CA_1`, `TX_1`, `WI_1`, 7 lead-time regimes, 5 synthetic retail economic scenarios × 4 budget regimes):

- **Calibration & speed**: `GLMForecaster(hurdle=True)` matches GBDT CRPS within `< 0.7%` across 6.57M horizon observations at 15–25× faster CPU runtime; GPU vector-leaf `XGBoostQuantileForecaster` trains in **~46s per 3,049-SKU store** with **0.00% raw quantile crossings**.
- **Operational service**: In steady state (`warmup_periods=14`, `q=0.95`), exact DDLT policies cut lost sales by **39%–40%** vs. pure King's formula and **18%–20%** vs. hybrid forecast-King's, saving up to **9.9% on-hand stock** on disrupted bimodal lead times.
- **Accrual operational cost (6,720 newsvendor portfolio simulations)**: Exact DDLT newsvendor (`round`) reduces total operational cost (holding + underage) by up to **−12.2%** (`perishable_high_holding`), **−12.1%** (`high_contrast_portfolio`), and **−15.4%** (`service_critical_high_penalty`) vs. King's formula.

Full details, tables and reproduction commands: **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

---

## Reproducing the M5 experiments

```bash
pip install -e ".[m5,dev]"
python scripts/process_m5_dataset.py --download                       # download, verify, reshape and partition M5
python scripts/run_m5_pipeline.py --model glm --stores CA_1           # forecast → DDLT → targets → simulation
python scripts/run_m5_experiments.py --stores CA_1 --max-sections 2 --sample-skus 100   # quick multi-section benchmark
```

See [Tutorial 12 — M5 end to end](docs/tutorials/12-m5-end-to-end.md), the [scripts reference](docs/guides/scripts.md) and the [experiments summary](docs/EXPERIMENTS.md).

---

## Repository layout

```text
src/opti_stock/
├── distributions/   discrete PMF algebra · quantile → distribution tools
├── models/          GLM · CatBoost quantile & count · XGBoost quantile & mean · router · empirical baseline · legacy
├── features/        calendars (Gregorian · Hindu · events) · CalendarDimension · feature blocks
├── evaluation/      WMAPE · pinball · PIT · WSPL · rolling-origin sections · DDLT calibration
├── inventory/       newsvendor solvers · synthetic economics · multi-period simulation
├── ddlt.py          Numba kernels + DDLTCalculator
├── time_series.py   DiscreteTimeSeries · TimeSeriesFeatureSpec · demand-regime classification
└── time_granularity.py
scripts/             M5 data prep, pipeline and experiment runners
tests/               pytest suite (+ opt-in speed benchmarks)
notebooks/           Colab notebook for the full M5 benchmark
docs/                guides · tutorials · theory · EXPERIMENTS.md · slides/
```

A module-by-module map is in the [architecture guide](docs/guides/architecture.md).

---

## Development

```bash
python -m pytest -q                    # full test suite (timing benchmarks skipped)
python -m pytest -m benchmark -s -q    # speed benchmarks with printed timings
```

Numba kernels are JIT-compiled on first use and cached on disk, so the first run is slower.

### Roadmap

- [x] Leak-free feature engineering with future-known covariates
- [x] Poisson / NB / hurdle GLMs, global multi-horizon CatBoost, GPU XGBoost multi-quantile, count GBTs, SBC regime router
- [x] Numba DDLT with adaptive FFT convolution
- [x] Quantile, King's, hybrid and budgeted multi-product newsvendor policies
- [x] Multi-period inventory simulation with warm-up, Monte Carlo and accrual cost KPIs
- [x] Synthetic unit economics and budget scenarios
- [x] Rolling-origin M5 benchmarks (WMAPE, PIT, WSPL, DDLT calibration, decision simulations)
- [x] Non-daily time granularities
- [ ] Further inventory policies ((s, S), (R, s, S)) and constraints (capacity, MOQ) inside the simulation
- [ ] Rename the import package to `optistock` and publish to PyPI

---

## Disclaimer

For research, experimentation and education. The synthetic lead-time and economic inputs used in the M5 experiments do not represent any real retailer; validate data, assumptions, calibration and operational constraints before using outputs for real decisions.

## Acknowledgements

Uses the [M5 Forecasting Accuracy](https://zenodo.org/records/12636070) dataset, originally released for the M5 competition.
