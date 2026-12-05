# Getting Started with OptiStock

Install OptiStock, verify your environment, and run a complete forecast-to-inventory pipeline in under five minutes.

> [!NOTE]
> The library is branded **OptiStock** on GitHub, while its current Python distribution name is `probabilistic-modeling` and its import path is `probabilistic_modeling`. Every code example in these docs uses `import probabilistic_modeling` / `from probabilistic_modeling import ...`.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Optional GPU setup](#optional-gpu-setup)
- [Verify your installation](#verify-your-installation)
- [Your first forecast-to-inventory run](#your-first-forecast-to-inventory-run)
- [First-run Numba JIT caching](#first-run-numba-jit-caching)
- [Troubleshooting](#troubleshooting)
- [Where to go next](#where-to-go-next)

---

## Requirements

- **Python ≥ 3.10**
- Core dependencies (installed automatically): `numpy`, `pandas`, `scipy`, `statsmodels`, `numba`, `catboost`, `xgboost`, `matplotlib`.

---

## Installation

Clone the repository and install in editable mode inside a virtual environment:

```bash
git clone https://github.com/<your-github-user>/OptiStock.git
cd OptiStock
python -m venv .venv

# Activate the virtual environment:
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Core library:
pip install -e .
```

### Optional extras

| Extra | Installs | When you need it |
|---|---|---|
| *(core)* | `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `numba`, `catboost`, `xgboost` | Using the library in Python |
| `m5` | `polars`, `pyarrow`, `requests` | Running the M5 data download, preprocessing, and Parquet scripts |
| `fft` | `rocket-fft` | Optional faster NumPy FFT backend inside Numba kernels (otherwise a built-in pure-Numba radix-2 FFT is used) |
| `dev` | `pytest`, `polars`, `pyarrow`, `requests` | Running the test suite and benchmarks |

Install multiple extras together:

```bash
pip install -e ".[m5,dev]"
pip install -e ".[fft]"
```

---

## Optional GPU setup

GPU acceleration is **optional** — every model runs on CPU out of the box. If you have an NVIDIA CUDA GPU and want faster training on large panels (thousands of SKUs):

- **XGBoost (`XGBoostQuantileForecaster`, `XGBoostMeanForecaster`)**: pass `device="auto"` (default) to auto-detect CUDA via `is_xgboost_cuda_available()`, or explicitly set `device="cuda"` or `device="cpu"`.
- **CatBoost (`CatBoostQuantileForecaster`, `CatBoostCountForecaster`)**: pass `catboost_params={"task_type": "GPU"}`. Note that CatBoost's native `MultiQuantile` loss is CPU-only; when `task_type="GPU"` is passed to `CatBoostQuantileForecaster`, OptiStock automatically trains a `GPUQuantileEnsemble` of per-quantile GPU boosters behind the same interface. See [Models Guide](guides/models.md) for trade-offs.

---

## Verify your installation

Run a quick import check (top-level imports are lazy, so importing the package itself is fast):

```bash
python -c "import probabilistic_modeling as pm; print(pm.__version__)"
```

If you installed the `dev` extra, run the unit test suite (timing benchmarks are skipped by default):

```bash
python -m pytest -q
```

---

## Your first forecast-to-inventory run

This self-contained script generates a small synthetic retail panel, fits a grouped count GLM, computes demand during a stochastic lead time (DDLT), and simulates a 95% service-level replenishment policy:

```python
import numpy as np
import pandas as pd
from probabilistic_modeling import (
    DiscreteDistribution,
    DiscreteTimeSeries,
    GLMForecaster,
    compute_lead_time_demand,
    simulate_inventory,
)

# 1. Generate a small synthetic daily panel (2 stores x 20 items x 400 days)
def make_demo_data(n_stores=2, n_items=20, n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(1, n_days + 1)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    calendar_df = pd.DataFrame({
        "day": days,
        "date": dates,
        "wday": ((dates.dayofweek + 2) % 7) + 1,  # 1 = Saturday .. 7 = Friday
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

# 2. Build a leak-free panel with 7-day horizons and a 28-day test window
ts = DiscreteTimeSeries(
    sales_df,
    ts_id_cols=["store_id", "item_id"],
    period_col="day",
    var_col="demand",
    num_future_targets=7,
    num_test_periods=28,
)
ts.add_calendar_features(calendar_df, day_of_week_col="wday")

# 3. Fit a grouped Poisson / Negative-Binomial GLM forecaster
forecaster = GLMForecaster(train_groups=["store_id"])
forecaster.fit(ts)

# 4. Propagate daily forecasts through a stochastic lead time (+ 1-day review period)
lead_time = {
    "S1": DiscreteDistribution.from_parametric("poisson", (2.0, 1)),
    "S2": DiscreteDistribution.from_parametric("poisson", (3.0, 1)),
}
ddlt_df = compute_lead_time_demand(
    ts,
    forecaster,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    return_distribution=True,
    pred_first_period=False,
)

# 5. Simulate a 95% service-level quantile replenishment policy
sim = simulate_inventory(
    ddlt_df,
    lead_time=lead_time,
    lead_time_keys=["store_id"],
    cycle_time=1,
    policy="quantile",
    service_level=0.95,
    ts_id_cols=["store_id", "item_id"],
    n_mc_simulations=50,
)
print(sim.summary_df[["fill_rate", "cycle_service_level", "avg_on_hand", "avg_closing_inv"]])
```

---

## First-run Numba JIT caching

OptiStock compiles its numerical kernels (convolution, FFT, count PMF generation, DDLT accumulation, newsvendor bisection, and inventory simulation) with **Numba** (`@njit(cache=True)`).

- The **first** time you call a kernel on a new machine or after editing the source, Numba compiles it to native machine code (typically a few seconds).
- Subsequent runs load the compiled binary from Numba's on-disk cache immediately.

---

## Troubleshooting

| Symptom | Likely cause & fix |
|---|---|
| `ModuleNotFoundError: No module named 'polars'` | Install the M5 extra: `pip install -e ".[m5]"`. |
| First run takes 5–15 seconds before printing anything | Normal Numba JIT compilation; subsequent runs are cached. |
| `TruncatedSupportWarning` during high service-level quantiles (e.g. `0.9999`) | Pass `max_service_level=0.9999` to `compute_lead_time_demand` / `compute_ddlt` / `DiscreteDistribution.from_parametric`. See [Performance Guide](guides/performance.md#support-truncation--very-high-service-levels). |
| XGBoost falls back to CPU | Verify your NVIDIA driver and CUDA-enabled `xgboost` wheel. Check `from probabilistic_modeling.models.xgboost_quantile import is_xgboost_cuda_available; print(is_xgboost_cuda_available())`. |
| Memory spike on full-M5 runs (3,049+ SKUs) | Process one store at a time, keep `float32` feature blocks selective, or use the experiment runners' checkpointed subprocess mode. See [Performance Guide](guides/performance.md#memory-tips-for-large-panels). |

---

## Where to go next

- Understand the mental model and terminology: [Core Concepts](concepts.md)
- Walk through every step with explanations: [Tutorial 01 — Quickstart](tutorials/01-quickstart.md)
- Browse all 12 hands-on tutorials: [Tutorials Index](tutorials/README.md)
- Run the real-world M5 retail benchmark: [Tutorial 12 — M5 End to End](tutorials/12-m5-end-to-end.md)
