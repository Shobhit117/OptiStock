# CLI Scripts & Data Directory Reference

Complete command-line reference for all six scripts in `scripts/`, the Google Colab benchmark notebook, and the `data/` directory layout.

> [!NOTE]
> All scripts require the M5 extras: `pip install -e ".[m5,dev]"`. Run commands from the repository root.

## Contents

1. [Data directory layout](#1-data-directory-layout)
2. [`scripts/process_m5_dataset.py`](#2-scriptsprocess_m5_datasetpy)
3. [`scripts/generate_m5_economic_scenarios.py`](#3-scriptsgenerate_m5_economic_scenariospy)
4. [`scripts/run_m5_pipeline.py`](#4-scriptsrun_m5_pipelinepy)
5. [`scripts/run_m5_experiments.py`](#5-scriptsrun_m5_experimentspy)
6. [`scripts/run_kings_vs_ddlt_experiment.py`](#6-scriptsrun_kings_vs_ddlt_experimentpy)
7. [`scripts/run_newsvendor_cost_simulation.py`](#7-scriptsrun_newsvendor_cost_simulationpy)
8. [Google Colab notebook (`notebooks/m5_full_benchmark_colab.ipynb`)](#8-google-colab-notebook-notebooksm5_full_benchmark_colabipynb)

---

## 1. Data directory layout

`data/` is git-ignored and populated by the scripts:

```text
data/
├── m5-forecasting-accuracy/
│   ├── calendar.csv, sell_prices.csv, sales_train_evaluation.csv, ...
│   └── partitioned_data/
│       ├── calendar.parquet
│       ├── price.parquet
│       └── sales_data_<STORE>.parquet     # CA_1..4, TX_1..3, WI_1..3
├── synthetic_data/
│   ├── lead_time.parquet                  # baseline synthetic lead times
│   ├── newsvendor.parquet                 # baseline synthetic unit economics
│   └── economic_scenarios/                # 5-scenario causal economics & budgets
└── output/                                # pipeline & experiment CSV/log outputs
```

---

## 2. `scripts/process_m5_dataset.py`

Downloads (with MD5 checksum verification), reshapes M5 sales from wide to long via Polars, partitions by store into Parquet, and generates baseline synthetic `lead_time.parquet` and `newsvendor.parquet`.

| Flag | Default | Description |
|---|---|---|
| `--download` | off | Download and extract the M5 dataset if not already present |
| `--m5-dir` | `data/m5-forecasting-accuracy` | Raw M5 CSV directory |
| `--synthetic-dir` | `data/synthetic_data` | Output directory for baseline synthetic lead-time & newsvendor Parquet files |
| `--partitioned-dir` | `<m5-dir>/partitioned_data` | Output directory for store-partitioned Parquet files |
| `--log-file` | `None` | Optional log file path |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

```bash
python scripts/process_m5_dataset.py --download
```

---

## 3. `scripts/generate_m5_economic_scenarios.py`

Generates causal SKU-store unit economics and scale-free working-capital store budgets across the 5 experimental retail scenarios (`homogeneous_control`, `retail_realistic`, `perishable_high_holding`, `service_critical_high_penalty`, `high_contrast_portfolio`).

| Flag | Default | Description |
|---|---|---|
| `--stores` | `["CA_1"]` | Store IDs (e.g. `CA_1 TX_1 WI_1` or `all`) |
| `--scenarios` | all 5 | Subset of `ECONOMIC_SCENARIOS` or `all` |
| `--seeds` | `42 43 44` | Random seeds per stochastic scenario (`homogeneous_control` uses first seed) |
| `--train-end-day` | `1913` | Causal training cutoff day (zero look-ahead into days 1914..1941) |
| `--cycle-time` | `1` | Review period $R$ in days |
| `--lead-time-profile` | `short_concentrated` | Lead-time profile used to calibrate causal reference store budgets |
| `--budget-window` | `56` | Trailing training days for reference budget calibration |
| `--budget-tightness` | `inf 0.95 0.80 0.65` | Dimensionless budget multipliers $\beta$ |
| `--sample-skus` / `--sample-seed` | `None` / `42` | Optional SKU subsampling for quick tests |
| `--data-dir` | `data/m5-forecasting-accuracy/partitioned_data` | Partitioned M5 Parquet directory |
| `--output-dir` | `data/synthetic_data/economic_scenarios` | Output directory |
| `--log-level` | `INFO` | Logging verbosity |

```bash
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913
```

---

## 4. `scripts/run_m5_pipeline.py`

Runs the full single-split store-by-store pipeline: feature engineering → model training → prediction → DDLT → target inventory (`newsvendor` or `quantile`) → 28-day inventory simulation, with optional DDLT calibration report and empirical baseline benchmark.

| Flag | Default | Description |
|---|---|---|
| `--model` | `glm` | `glm`, `glm_hurdle`, `catboost`, `xgboost` |
| `--stores` | all | Subset of store IDs (e.g. `CA_1 TX_2`) |
| `--target-policy` | `newsvendor` | `newsvendor` (budgeted) or `quantile` |
| `--service-level` | `0.95` | Target quantile when `--target-policy quantile` |
| `--budget-per-store` | `15000` | Purchasing budget per store per decision day |
| `--quantiles` | `0.01 … 0.99` | Quantile grid for quantile models |
| `--catboost-iterations` | `1000` | Max iterations for global multi-horizon CatBoost |
| `--catboost-train-days` | `730` | Trailing training history for CatBoost (`0` = full history) |
| `--evaluate-ddlt` | off | Write DDLT calibration CSVs (`summary`, `coverage`, `pit`) |
| `--baseline` | `none` | `none`, `trailing`, or `seasonal` empirical baseline through the same pipeline |
| `--baseline-window` | `56` | Trailing window (days) for empirical baseline |
| `--synthetic-data-dir` | `data/synthetic_data` | Synthetic lead-time & newsvendor directory |
| `--m5-data-dir` | `data/m5-forecasting-accuracy/partitioned_data` | Partitioned M5 directory |
| `--out-dir` | `data/output` | Output directory (bundles, predictions, WMAPE, simulation KPIs) |
| `--log-file` / `--log-level` | `None` / `INFO` | Optional log file and verbosity |

```bash
python scripts/run_m5_pipeline.py --model glm_hurdle --stores CA_1 --target-policy quantile --service-level 0.95 --evaluate-ddlt --baseline trailing
```

---

## 5. `scripts/run_m5_experiments.py`

Multi-section rolling-origin forecasting & PIT calibration benchmark across any subset of models, stores, and the 7 synthetic lead-time profiles. Supports per-`(store, section)` checkpointing with `--resume`.

**Available `--models` choices**:
- Core (`all`): `glm`, `glm_hurdle`, `catboost`, `xgboost`, `empirical_trailing`, `empirical_seasonal`
- Count GBTs: `catboost_poisson`, `catboost_nbinom`, `catboost_hurdle`, `catboost_hurdle_poisson`
- Regime routers: `router_glm_emp`, `router_glm_emp95`, `router_cb_hurdle`, `router_cb_emp` (or `all_with_routers`)
- Legacy: `legacy_catboost`

| Flag | Default | Description |
|---|---|---|
| `--stores` | `["CA_1"]` | Store IDs (`CA_1 TX_1 WI_1`, etc.) |
| `--models` | core models | Model names to evaluate |
| `--train-days` / `--test-days` / `--step-days` | `365` / `14` / `365` | Section training length, test length, and stride |
| `--max-sections` / `--start-day` | `None` / `None` | Optional section count cap and starting day |
| `--horizon` | `14` | Daily forecast horizons $H$ |
| `--pred-first-day` | off | Evaluate only the first decision day of each section |
| `--sample-skus` / `--sample-seed` | `None` / `None` | Subsample SKUs per store for smoke tests |
| `--downsample-zeros-frac` | `0.2` | Fraction of all-zero training rows retained |
| `--catboost-iterations` / `--xgboost-iterations` | `500` / `500` | Boosting iterations |
| `--xgboost-device` | `auto` | `auto`, `cuda`, `gpu`, `cpu` |
| `--n-jobs` | `-1` | CPU threads |
| `--trailing-window` / `--seasonal-weeks` | `56` / `8` | Empirical baseline windows |
| `--quantiles` / `--calibration-levels` / `--n-pit-bins` | defaults | Quantile grid, PIT coverage levels, histogram bins |
| `--skip-ddlt` | off | Skip DDLT convolution & DDLT PIT evaluation |
| `--lead-time-profiles` | `["short_concentrated"]` | Subset of the 7 lead-time profiles or `all` |
| `--data-dir` / `--output-dir` | partitioned / `data/output/experiments` | Input and output directories |
| `--resume` | off | Save/resume per-`(store, section)` checkpoints |
| `--log-level` | `INFO` | Logging verbosity |

**Outputs**: `quantile_wmape_{summary,by_cat,by_section}.csv`, `forecast_pit_{summary,coverage,histogram,by_section}.csv`, `ddlt_pit_{summary,coverage,histogram,by_section}.csv`, `wspl_{summary,by_section}.csv`, `sections_manifest.csv`, `m5_experiments.log`.

---

## 6. `scripts/run_kings_vs_ddlt_experiment.py`

Head-to-head multi-period inventory simulation comparing pure King's formula, hybrid ML forecast + King's (`fcst_kings_*`), and exact DDLT quantile policies across service levels `0.80 … 0.99` and all 7 lead-time profiles, with `warmup_days=14` steady-state burn-in and shared lead-time draws (CRN).

| Flag | Default | Description |
|---|---|---|
| `--stores` | `["CA_1"]` | Store IDs or `all` |
| `--models` | `glm glm_hurdle empirical_trailing empirical_seasonal` | Models to simulate (also supports `catboost`, `xgboost`, `all`) |
| `--service-levels` | `0.80 0.85 0.90 0.95 0.99` | Target instock quantiles |
| `--lead-time-profiles` | `["short_concentrated"]` | Subset of 7 profiles or `all` |
| `--train-days` / `--warmup-days` / `--test-days` | `365` / `14` / `28` | Training, burn-in warm-up, and scored test days |
| `--step-days` / `--max-sections` | `365` / `2` | Section stride and count |
| `--horizon` / `--cycle-time` / `--kings-window` | `14` / `1` / `56` | Horizon, review period, King's rolling window |
| `--initial-inventory-mode` | `common_cycle_stock` | `common_cycle_stock`, `target_day_0`, `zero` |
| `--sample-skus` / `--sample-seed` | `None` / `42` | Optional SKU subsampling |
| `--catboost-iterations` / `--catboost-task-type` | `500` / `auto` | CatBoost iterations & `auto`/`GPU`/`CPU` |
| `--xgboost-iterations` / `--xgboost-device` / `--xgboost-multi-strategy` | `500` / `auto` / `multi_output_tree` | XGBoost training options |
| `--no-forecast-kings` / `--skip-kings` | off | Toggle hybrid or pure King's policies |
| `--merge-from-dir` | `None` | Merge existing per-section checkpoints from another run |
| `--resume` | off | Per-`(store, section)` checkpointing |
| `--output-dir` | `data/output/experiments_kings_vs_ddlt` | Output directory |

---

## 7. `scripts/run_newsvendor_cost_simulation.py`

Evaluates multi-product newsvendor operational cost across all **5 economic scenarios × 4 budget tightness regimes × 7 lead-time profiles**, comparing exact DDLT newsvendor (`glm_hurdle`, `xgboost` quantile) against King's newsvendor (`trailing`, `xgboost_mean`). Uses subprocess isolation per `(store, section)` with a Win32 Job Object RAM cap (`--max-worker-ram-gb`) and train-once / convolve-once reuse.

| Flag | Default | Description |
|---|---|---|
| `--stores` | `CA_1 TX_1 WI_1` | Store IDs |
| `--scenarios` / `--econ-seed` | all 5 / `42` | Economic scenarios & seed |
| `--budget-tightness` | `inf 0.95 0.80 0.65` | Budget tightness multipliers $\beta$ |
| `--lead-time-profiles` | `["all"]` | Subset of 7 profiles or `all` |
| `--train-days` / `--warmup-days` / `--test-days` | `365` / `14` / `28` | Window lengths |
| `--step-days` / `--max-sections` / `--horizon` / `--cycle-time` | `365` / `2` / `14` / `1` | Section & replenishment settings |
| `--xgboost-iterations` / `--xgboost-mean-iterations` | `500` / `500` | Boosting rounds for quantile and mean XGBoost |
| `--xgboost-mean-objective` | `count:poisson` | `count:poisson`, `reg:tweedie`, `reg:squarederror` |
| `--xgboost-device` | `cuda` | `auto`, `cuda`, `gpu`, `cpu` |
| `--n-jobs` / `--max-worker-ram-gb` | `4` / `6.0` | Thread cap and per-worker OS RAM cap (GB) |
| `--sample-skus` / `--sample-seed` | `None` / `42` | Optional SKU subsampling |
| `--include-ddlt-round` | `True` | Include nearest-integer DDLT rounding variants |
| `--resume` | off | Checkpoint resume |
| `--output-dir` | `data/output/experiments_newsvendor_cost` | Output directory |

---

## 8. Google Colab notebook (`notebooks/m5_full_benchmark_colab.ipynb`)

For running full-SKU (3,049+ SKUs/store) benchmarks without local RAM constraints, [`notebooks/m5_full_benchmark_colab.ipynb`](../../notebooks/m5_full_benchmark_colab.ipynb) mounts Google Drive for persistent Parquet storage and `--resume` checkpoints, installs `.[m5,fft,dev]`, and executes both `run_m5_experiments.py` and `run_kings_vs_ddlt_experiment.py`. Enable **High-RAM** and **Background execution** in Colab before launching long runs.
