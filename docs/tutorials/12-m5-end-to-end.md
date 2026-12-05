# Tutorial 12 — Running the M5 Retail Benchmark End to End

> **What you'll learn:** How to download and partition the real M5 Walmart dataset, run the store-level forecasting and simulation pipeline, inspect calibration reports and baselines, and execute fast 100-SKU smoke runs of all three research benchmarks.  
> **Prerequisites:** `pip install -e ".[m5,dev]"` ([Getting Started](../getting-started.md)).  
> **Time:** ~20 min (including one-time M5 download)

All commands below are run from the repository root.

---

## 1. Download and partition M5

`process_m5_dataset.py --download` fetches the official M5 archive from Zenodo (with MD5 verification), reshapes the wide daily sales table into store-partitioned Parquet files using Polars, and creates baseline synthetic `lead_time.parquet` and `newsvendor.parquet`:

```bash
python scripts/process_m5_dataset.py --download
```

This populates `data/m5-forecasting-accuracy/partitioned_data/` (`sales_data_CA_1.parquet` … `sales_data_WI_3.parquet`, `calendar.parquet`, `price.parquet`).

---

## 2. Generate causal synthetic economic scenarios (optional)

If you want to run the 5-scenario multi-product newsvendor experiments, generate the causal unit-economics and store-budget tables:

```bash
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913
```

---

## 3. Run the end-to-end store pipeline (`run_m5_pipeline.py`)

Start with a single store (`CA_1`, 3,049 SKUs) using a zero-hurdle GLM, a 95% service-level policy, DDLT calibration diagnostics, and a trailing empirical baseline for comparison:

```bash
python scripts/run_m5_pipeline.py \
    --model glm_hurdle \
    --stores CA_1 \
    --target-policy quantile \
    --service-level 0.95 \
    --evaluate-ddlt \
    --baseline trailing
```

Try CatBoost or GPU XGBoost on the same store:

```bash
python scripts/run_m5_pipeline.py --model catboost --stores CA_1 --catboost-iterations 400 --catboost-train-days 365
python scripts/run_m5_pipeline.py --model xgboost --stores CA_1 --target-policy newsvendor --budget-per-store 15000
```

### Inspecting the outputs in `data/output/`

| File | What to look at |
|---|---|
| `glm_models_CA_1/` / `catboost_models_CA_1/` | Reusable model bundles (`load_forecaster(...)`) |
| `predictions_CA_1.csv` | Per-item-day horizon means, quantiles, and `target_inventory` |
| `wmape_store.csv`, `wmape_store_cat.csv` | Point accuracy by store and category (`FOODS`, `HOBBIES`, `HOUSEHOLD`) |
| `simulation_store.csv`, `simulation_store_cat.csv` | Realized fill rate, cycle service level, stock, turnover, and profit |
| `ddlt_calibration_summary.csv`, `ddlt_calibration_coverage.csv` | Convolved DDLT PIT, coverage gaps, dispersion ratio, and CRPS |
| `decision_benchmark.csv` | Head-to-head model vs. empirical baseline decision KPIs |

---

## 4. Run fast 100-SKU smoke benchmarks

Before launching multi-hour full-SKU runs, verify the three experiment suites on 100 sampled SKUs:

### A. Multi-section forecasting & PIT calibration (~2 min)

```bash
python scripts/run_m5_experiments.py \
    --stores CA_1 \
    --max-sections 2 \
    --sample-skus 100 \
    --sample-seed 42
```

### B. King's formula vs. DDLT inventory simulation (~2.5–3 min)

```bash
python scripts/run_kings_vs_ddlt_experiment.py \
    --stores CA_1 TX_1 WI_1 \
    --models glm_hurdle catboost xgboost \
    --lead-time-profiles all \
    --max-sections 2 \
    --warmup-days 14 \
    --sample-skus 100 \
    --sample-seed 42
```

### C. Multi-product newsvendor operational cost (~35s on GPU, or pass `--xgboost-device cpu`)

```bash
python scripts/run_newsvendor_cost_simulation.py \
    --stores CA_1 TX_1 WI_1 \
    --sample-skus 100 \
    --max-sections 2 \
    --output-dir data/output/experiments_newsvendor_cost_smoke
```

---

## Next steps

- Full CLI flag reference for every script: [Scripts Guide](../guides/scripts.md)
- Complete summary of all M5 experimental results and full-scale reproduction commands: [Experiments Summary](../EXPERIMENTS.md)
