# OptiStock Tutorials

Twelve hands-on, copy-pasteable tutorials that take you from your first 5-minute forecast to full multi-product newsvendor optimization, non-daily granularities, and the M5 retail benchmark.

> [!NOTE]
> Tutorials 01–11 are completely self-contained and run on lightweight synthetic data (no downloads required). Tutorial 12 walks through the real M5 Walmart dataset.

---

## Learning paths

Pick the track that matches what you want to do:

- **I just want probabilistic forecasts**: [01 Quickstart](01-quickstart.md) → [02 Your Own Data](02-your-own-data.md) → [03 Feature Engineering](03-feature-engineering.md) → [04 Models](04-models.md) → [05 Save, Load & Production](05-save-load-production.md) → [09 Evaluation](09-evaluation.md).
- **I need inventory targets & policy simulation**: [01 Quickstart](01-quickstart.md) → [06 Lead-Time Demand](06-lead-time-demand.md) → [07 Inventory Simulation](07-inventory-simulation.md) → [08 Economics & Newsvendor](08-economics-newsvendor.md).
- **I have weekly, monthly, or hourly data**: [01 Quickstart](01-quickstart.md) → [11 Time Granularity](11-time-granularity.md) → [03 Feature Engineering](03-feature-engineering.md).
- **I only need discrete distribution math**: [10 Distribution Algebra](10-distribution-algebra.md) → [06 Lead-Time Demand](06-lead-time-demand.md).
- **I want to reproduce the M5 research benchmarks**: [12 M5 End to End](12-m5-end-to-end.md) → [Experiments Summary](../EXPERIMENTS.md).

---

## Complete tutorial catalogue

| # | Tutorial | What you'll learn | Time | Prerequisites |
|---|---|---|---|---|
| 01 | [Quickstart](01-quickstart.md) | End-to-end forecast → DDLT → 95% service-level simulation on demo data | ~10 min | [Getting Started](../getting-started.md) |
| 02 | [Using Your Own Data](02-your-own-data.md) | Shaping panels, missing days, launches, external price/promo covariates, backtest vs. production | ~15 min | Tutorial 01 |
| 03 | [Feature Engineering & Calendars](03-feature-engineering.md) | `CalendarDimension`, Gregorian/Hindu/Event calendars, annual lags, event lifts, hierarchy blocks | ~15 min | Tutorials 01–02 |
| 04 | [Comparing Forecasting Models](04-models.md) | Fitting and comparing GLM, hurdle GLM, CatBoost, XGBoost, count GBTs, baselines & regime router | ~15 min | Tutorial 01 |
| 05 | [Save, Load & Production Mode](05-save-load-production.md) | Self-contained model bundles, `load_forecaster`, `predict_from_raw`, future-known covariates | ~12 min | Tutorials 01–02 |
| 06 | [Lead-Time Demand (DDLT)](06-lead-time-demand.md) | Stochastic lead times, review periods, exact DDLT convolution vs. naive `mean × L` | ~12 min | Tutorial 01 |
| 07 | [Inventory Policies & Simulation](07-inventory-simulation.md) | Quantile, King's, hybrid `forecast_kings`, warm-up, lost sales vs. backorders, Monte Carlo bands | ~15 min | Tutorial 06 |
| 08 | [Economics & Multi-Product Newsvendor](08-economics-newsvendor.md) | Synthetic & real unit economics, store budgets, Lagrangian newsvendor, accrual operational cost | ~15 min | Tutorials 06–07 |
| 09 | [Evaluation & Calibration](09-evaluation.md) | WMAPE, pinball loss, WSPL, non-randomized discrete PIT, DDLT calibration, rolling-origin sections | ~15 min | Tutorials 01, 06 |
| 10 | [Discrete Distribution Algebra](10-distribution-algebra.md) | Standalone `DiscreteDistribution` (`+`, `@`, `random_sum`, quantiles, CRPS) & quantile-to-PMF | ~10 min | Python / NumPy |
| 11 | [Non-Daily Time Granularities](11-time-granularity.md) | Hourly, 30-min, weekly & monthly panels with `TimeGranularity` and `IntradayFeatureBlock` | ~12 min | Tutorials 01, 03 |
| 12 | [M5 Retail Benchmark End to End](12-m5-end-to-end.md) | Downloading M5, running the store pipeline, calibration checks, and smoke benchmark runs | ~20 min | `pip install -e ".[m5,dev]"` |
