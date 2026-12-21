# OptiStock

**An experimental framework for probabilistic demand forecasting, stochastic lead-time propagation, multi-resource newsvendor optimization, and multi-period inventory simulation.**

```mermaid
flowchart LR
    A["Sales history<br/>+ calendar, price, OOS"] --> B["DiscreteTimeSeries<br/>leak-free features & EM de-censoring"]
    B --> C["Forecaster<br/>GLM · CatBoost · XGBoost · count/hurdle · router"]
    C --> D["Daily predictive<br/>distributions"]
    D --> E["DDLT propagation<br/>direct / FFT convolution & Gaussian"]
    E --> F["Target optimization<br/>quantile · King's · ODA / MILP newsvendor"]
    F --> G["Multi-period simulation<br/>service · waste · accrual cost"]
```

> [!NOTE]
> **Project Status:** Completed research prototype (`v0.3.0`, archived on GitHub; not published to PyPI). This repository preserves the modular Python implementation (`import opti_stock`), mathematical formulations, and reproducible M5 benchmark suite developed to study how probabilistic demand forecasts interact with downstream inventory decisions.

---

## Core Technical Contributions

OptiStock integrates four distinct methodological components within a unified Numba-accelerated computational pipeline:

### 1. Probabilistic Demand Modeling
- **Statistical & ML count/quantile forecasters** — Poisson, negative-binomial (NB2), and zero-hurdle GLMs (`GLMForecaster`); parametric count and hurdle boosted trees (`CatBoostCountForecaster`, GPU-native `XGBoostCountForecaster`, `XGBoostHurdleForecaster`); joint multi-horizon quantile boosting (`CatBoostQuantileForecaster`, vector-leaf `XGBoostQuantileForecaster`); conditional-mean boosting (`XGBoostMeanForecaster`); and Syntetos–Boylan (SBC) demand-regime routing (`RegimeRouterForecaster`). → [Models Guide](docs/guides/models.md)
- **Leak-free panel engineering & stockout de-censoring** — Arbitrary time granularities (`TimeGranularity`), future-known covariates, Gregorian / event / Hindu lunisolar calendars with festival-aligned annual lags, and Numba-parallel right-censored EM out-of-stock de-censoring (`decensor_oos`). → [Feature Engineering Guide](docs/guides/feature-engineering.md)

### 2. Stochastic Lead-Time Modeling
- **Discrete distribution algebra** — Exact PMF arithmetic (`DiscreteDistribution`), adaptive direct vs. radix-2 FFT convolution in Numba, stochastic lead-time mixtures (`DDLTCalculator`), quantile-grid-to-PMF inversion, and moment-matched Gaussian / CLT approximations. → [Inventory Math](docs/theory/inventory-math.md) · [Tutorial 10](docs/tutorials/10-distribution-algebra.md)
- **Distributional evaluation** — Non-randomized discrete Probability Integral Transform (PIT), CRPS, Weighted Scaled Pinball Loss (WSPL), Pinball WMAPE, and convolved DDLT dispersion diagnostics across rolling-origin folds. → [Evaluation Guide](docs/guides/evaluation.md)

### 3. Mathematical Optimization
- **Multi-product, multi-resource constrained newsvendor** — Single-location separable convex optimization (`solve_constrained_newsvendor`) subject to general linear resource constraints $A x \le b$ (working capital, shelf volume, weight, category sub-budgets), MOQ bounds, discrete `case_pack` lattices, and finite `shelf_life` perishability (via economically weighted protection/shelf-life mixture CDFs).
- **Structure-exploiting dual & MILP solvers** — Compiled Numba **Optimal Distribution Algorithm (`method="oda"`)** using Moreau-Yosida $\eta$-smoothed coordinate 1D binary searches with $O(1)$ telescoping slope queries and certified weak-duality optimality bounds (`dual_lower_bound`, `optimality_gap`), paired with a **zero-SOS2 incremental-delta HiGHS LP/MILP (`method="highs"`)** for mixed-sign constraints and exact lattice branch-and-cut. → [Multi-Constraint Newsvendor Theory](docs/theory/constrained-newsvendor.md)

### 4. Inventory Policy Evaluation
- **Multi-period replenishment simulation** — Numba-parallel trajectory and Monte Carlo simulation (`InventorySimulator`) supporting lost sales or backorders, warm-up burn-in, MOQs, case packs, FIFO shelf-life expiration, composable policies (`QuantilePolicy`, `KingsPolicy`, `ForecastKingsPolicy`, `NewsvendorPolicy`), causal synthetic retail economic scenarios, accrual operational cost / P&L accounting, and SvgFlow interactive HTML reports (`opti_stock.reporting`). → [Inventory Guide](docs/guides/inventory.md) · [Synthetic Economics](docs/theory/synthetic-economics.md)

---

## Key Empirical & Algorithmic Findings

Summary of results from rolling-origin benchmarks on the **M5 Walmart** dataset (up to **9,147 SKUs** across `CA_1`, `TX_1`, `WI_1`, 7 lead-time distributions, and 5 economic scenarios × 4 budget regimes; full details in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**):

1. **Simple statistical models remain competitive.**  
   Zero-hurdle GLMs matched gradient-boosted trees within `< 0.2%` on daily CRPS and `< 0.7%` on convolved DDLT CRPS across 6.57M daily horizon observations at 15–25× lower CPU compute cost—and achieved the **#1 lowest pooled operational cost (`$41.81M`, winning `66 / 140` regime cells)** when paired with an exposure-aligned multi-product newsvendor (`E11`).
2. **Explicit DDLT propagation outperforms Gaussian baselines—especially in upper tails and disrupted lead times.**  
   Across 140 exposure-aligned lost-sales newsvendor regimes (`E11`), **all six exact DDLT policies ranked `#1`–`#6` on pooled cost**, winning **`132 / 140` cells (`94.3%`)** vs. `0 / 140` for pure King's formula. On service-level frontiers, exact DDLT reduced lost sales by 39%–40% at `q = 0.95` (`E6/E7`) and saved up to **20.3% iso-service on-hand stock** under backordering on disrupted bimodal lead times (`E10`), while hybrid ML point forecasts + rounded King's safety stock remained strong, fast baselines at moderate fill rates (`85%–91%`).
3. **Statistical calibration translates into economic value only when the decision model is physically aligned.**  
   Under a naive single-review holding cost $h_i R$ (`E8/E9`), querying inflated `0.90–0.98` quantiles on multi-day lost-sales windows penalized `glm_hurdle`'s calibrated right tail by **+\$3.73M**, dropping it from **#1 to #8** and creating an artificial preference for tight budgets. Scaling holding cost over the $(\mathbb{E}[L_i] + R)$-period exposure cycle (`E11`, Huh et al., 2009) cut unconstrained portfolio cost by **\$2.3M–\$3.4M (−19% to −25%)**, restored convex budget monotonicity, and reconciled statistical calibration with realized economic performance.
4. **Inventory policy mechanics matter as much as model architecture.**  
   Integer discretization (`round` vs. `ceil` caused a **\$7.1M** shadow-price distortion on `nv_xgb_mean_kings_ceil`), simulation warm-up burn-in, and lost-sales clamping vs. backorder carryover materially alter operational outcomes—often more than swapping GBDT architectures. Even among DDLT models, specialization persists (`xgb_count_hurdle` leads unconstrained and perishable high-holding cells; `glm_hurdle` leads capital-rationed cells).
5. **Exploiting optimization structure pays off.**  
   The specialized Numba Lagrangian coordinate binary-search solver (`method="oda"`) achieved objective values within `< 0.3%–1.5%` of exact zero-SOS2 HiGHS MILP (`method="highs"`) with certified duality bounds while executing **26–32× faster** in 1,000-SKU multi-resource benchmarks (tested with and without shelf-life perishability).

---

## Conclusion

Extensive experiments on the M5 retail dataset demonstrate that probabilistic demand forecasting and downstream inventory optimization must be co-designed rather than evaluated in silos. When the decision rule properly accounts for multi-period exposure holding costs ($h_i(\mathbb{E}[L_i] + R)$) and unbiased integer rounding, calibrated discrete DDLT distributions consistently outperform Gaussian safety-stock approximations across multi-product working-capital regimes—with SBC-routed count-hurdle boosting leading unconstrained and perishable portfolios and zero-hurdle GLMs leading under tight capital rationing. Conversely, a mis-specified holding horizon ($h_i R$) or naive ceiling rounding can completely invert forecasting model rankings.

OptiStock provides a completed, modular computational testbed for reproducing and studying these statistical, algorithmic, and operational trade-offs. Potential extensions—such as cross-period demand covariance, decision-focused policy learning, and dynamic stochastic lost-sales programming—remain outside the scope of this project.

Read the full experimental synthesis, limitations, and tables in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

---

## Installation

Requires **Python ≥ 3.10**. Clone the repository and install in editable mode:

```bash
git clone https://github.com/Shobhit117/OptiStock.git
cd OptiStock
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\Activate.ps1

pip install -e ".[all,dev]"    # full research environment (models, M5 scripts, FFT, reporting, pytest)
```

| Extra | Packages added | Purpose |
|---|---|---|
| *(core)* | `numpy`, `pandas`, `scipy`, `numba` | Distribution algebra, DDLT kernels, ODA/HiGHS solvers, simulator |
| `glm` / `catboost` / `xgboost` | `statsmodels` / `catboost` / `xgboost` | Individual forecasting model backends |
| `m5` | `polars`, `pyarrow`, `requests` | Downloading, verifying, and partitioning the M5 dataset |
| `fft` | `rocket-fft` | Optional NumPy FFT acceleration inside Numba (falls back to pure-Numba radix-2 FFT) |
| `report` / `plot` | `svgflow>=1.4.3` (+ `matplotlib`) | Standalone interactive HTML experiment reports & 16:9 slide decks |
| `all` | All optional runtime extras above | Complete experimentation setup |
| `dev` | `pytest` + test dependencies | Running the unit and numerical verification suite |

---

## Reproducible End-to-End Example

```python
import numpy as np
import pandas as pd
from opti_stock import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    QuantilePolicy,
    compute_lead_time_demand,
    simulate_inventory,
)

# 1. Synthetic two-SKU daily panel (self-contained, runs in ~2 seconds)
rng = np.random.default_rng(42)
days = np.arange(1, 121)
sales_df = pd.DataFrame(
    [
        {"store_id": "S1", "item_id": f"SKU_{i}", "day": int(d), "demand": int(rng.poisson(mu))}
        for i, mu in enumerate([4.5, 1.2])
        for d in days
    ]
)
calendar_df = pd.DataFrame({"day": days, "wday": (days - 1) % 7})

# 2. Leak-free panel features + zero-hurdle count GLM
ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

forecaster = GLMForecaster(train_groups=["store_id"], hurdle=True, velocity_tiers="demand_regime")
forecaster.fit(ts)

# 3. Propagate daily distributions through stochastic supplier lead time + 1-day review period
lead_time = {"S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1))}
ddlt = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
)

# 4. Multi-period lost-sales simulation with 7-day warm-up burn-in
result = simulate_inventory(
    ddlt,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    policy=QuantilePolicy(service_level=0.95, rounding="round"),
    ts_id_cols=["store_id", "item_id"],
    warmup_periods=7,
    n_mc_simulations=50,
)
print(result.summary_df[["fill_rate", "cycle_service_level", "avg_on_hand"]])
```

### Reproducing the M5 Benchmarks

```bash
python scripts/process_m5_dataset.py --download                                         # download & partition M5
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913
python scripts/run_m5_pipeline.py --model glm --stores CA_1                             # end-to-end single-store run
python scripts/run_m5_experiments.py --stores CA_1 --max-sections 2 --sample-skus 100   # fast 100-SKU smoke benchmark
python scripts/build_m5_report.py                                                       # build HTML report & slides
```

Exact CLI commands for every experiment (`E1`–`E9`, both 100-SKU smoke runs and full 9,147-SKU reproductions) are documented in **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md#7-complete-reproduction-guide)**.

---

## Documentation & Mathematical Formulations

| Resource | Contents |
|---|---|
| [Documentation Home](docs/index.md) | Full navigation across getting started, core concepts, guides, tutorials, and theory |
| [Experiments & Reproduction Guide](docs/EXPERIMENTS.md) | Consolidated E1–E9 benchmark tables, reproduction CLI commands, limitations, and conclusion |
| [Inventory & DDLT Math](docs/theory/inventory-math.md) | Mixture-of-convolutions DDLT, periodic-review physics, King's formula, accrual cost identities |
| [Multi-Constraint Newsvendor Theory](docs/theory/constrained-newsvendor.md) | Separable convex formulation, perishable mixture CDF, Moreau-Yosida smooth Numba ODA, zero-SOS2 HiGHS LP/MILP |
| [Synthetic Retail Economics](docs/theory/synthetic-economics.md) | Causal hierarchical generative model for margins, holding, goodwill penalties, and budgets |
| [GLM-Tree Research Note](docs/theory/glmtree.md) · [Theory Slides (PDF)](docs/slides/prob_forecasting_main.pdf) | Theoretical note on Stochastic-EM GLM trees and Beamer presentation deck |
| [Tutorials (01–12)](docs/tutorials/README.md) · [Guides](docs/index.md#guides) | Step-by-step tutorials and API/architecture references |

---

## Repository Layout

```text
src/opti_stock/
├── distributions/   discrete PMF algebra · quantile-to-PMF inversion · method-of-moments utilities
├── models/          GLM · CatBoost quantile & count · XGBoost quantile, count/hurdle & mean · SBC router · baselines
├── features/        Gregorian, Hindu lunisolar & event calendars · CalendarDimension · pluggable feature blocks
├── evaluation/      WMAPE · pinball · non-randomized discrete PIT · WSPL · DDLT calibration · rolling sections
├── inventory/       ODA & HiGHS constrained newsvendor solvers · composable policies · synthetic economics · simulator
├── reporting/       SvgFlow interactive HTML benchmark reports & 16:9 slide deck builders
├── ddlt.py          Numba kernels (direct / radix-2 FFT convolution, PMF quantiles, CRPS) & DDLTCalculator
├── time_series.py   DiscreteTimeSeries · TimeSeriesFeatureSpec · SBC regimes · right-censored EM OOS de-censoring
└── time_granularity.py
scripts/             M5 data prep, end-to-end pipeline, experiment runners, and HTML report builder
tests/               pytest verification suite (+ opt-in `@pytest.mark.benchmark` timing tests)
notebooks/           Colab notebook for cloud M5 reproductions
docs/                guides · tutorials · theory · EXPERIMENTS.md · slides/
```

---

## Running the Test Suite

```bash
python -m pytest -q                    # full verification suite (machine-dependent timing benchmarks skipped)
python -m pytest -m benchmark -s -q    # opt-in Numba & solver speed benchmarks
```

---

## Known Limitations & Disclaimer

This repository is provided for research and educational reference:

- **Synthetic operational parameters**: While historical unit sales, calendars, and selling prices in `E1`–`E9` come from the [M5 Forecasting Accuracy](https://zenodo.org/records/12636070) dataset, supplier lead-time distributions, unit margins, holding/shortage parameters, shelf lives, and store budgets are synthetic experimental constructs.
- **Modeling assumptions**: DDLT convolution assumes conditionally independent forecast errors across horizons within a protection window; `NewsvendorPolicy` applies single-period constrained optimization (`A x <= b`) at each review period rather than multi-period dynamic programming; and M5 benchmarks treat recorded zero sales as uncensored demand. See [Known Limitations & Experimental Assumptions](docs/EXPERIMENTS.md#8-known-limitations--experimental-assumptions) for full methodological caveats.
