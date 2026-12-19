# OptiStock Experimental Summary & Reproduction Guide

A single consolidated summary of all probabilistic forecasting, DDLT calibration, replenishment policy, and multi-product newsvendor cost experiments conducted on the **M5 Walmart** dataset, together with exact CLI commands to reproduce every result.

> [!NOTE]
> The original, longer per-experiment markdown reports have been archived temporarily under `docs/legacy/` (`BENCHMARK_RESULTS.md`, `NEWSVENDOR_COST_SIMULATION_RESULTS.md`, `SYNTHETIC_ECONOMICS_DESIGN.md`). This document supersedes them as the single entry point for experimental findings and reproducibility.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Experiment map (E1–E8)](#2-experiment-map-e1e8)
3. [Common experimental setup](#3-common-experimental-setup)
4. [Forecasting & DDLT calibration experiments (E1–E4)](#4-forecasting--ddlt-calibration-experiments-e1e4)
5. [Service-level inventory simulation experiments (E5–E7)](#5-service-level-inventory-simulation-experiments-e5e7)
6. [Multi-product newsvendor operational cost benchmark (E8)](#6-multi-product-newsvendor-operational-cost-benchmark-e8)
7. [Complete reproduction guide](#7-complete-reproduction-guide)
8. [Open questions & future experiments](#8-open-questions--future-experiments)

---

## 1. Executive summary

### Headline findings

- **Zero-Hurdle GLM (`glm_hurdle`) matches GBDT calibration at 15–25× faster CPU speed**: Across **6.57M daily horizon observations** (all 3,049 SKUs/store, 11 sections), `glm_hurdle` matches `catboost` within `< 0.2%` on daily CRPS (`0.6178` vs. `0.6190`) and `< 0.7%` on convolved DDLT CRPS (`1.4068` vs. `1.3968`), with better bias (`-1.30%` vs. `-2.92%`) and better dispersion calibration (`1.0259` vs. `1.0892`).
- **Single global multi-horizon CatBoost is 3.0× faster than per-horizon CatBoost** (`24.3s` vs. `73.5s` per section) with better WSPL (`0.2945` vs. `0.3022`), daily CRPS (`0.4194` vs. `0.4230`), and near-zero DDLT bias (`+0.07%` vs. `-1.54%`).
- **GPU vector-leaf `XGBoostQuantileForecaster` trains 6.3× faster than GPU CatBoost** (`45.8s` vs. `~290s` per 3,049-SKU store-section on an 8 GB RTX 4060 Ti) with **0.00% raw quantile crossings** (`0 / 753,184` rows) and beats CPU `MultiQuantile` CatBoost on Pareto on-hand savings across all 7 lead-time profiles.
- **Clear 3-rung operational hierarchy across all 7 lead-time profiles and all 3 retail categories**: **Pure King's formula** $<$ **Hybrid ML Forecast Cycle Stock + King's Safety Stock** $<$ **Exact Discrete DDLT Convolution**.
- **Warm-up burn-in (`warmup_days = 14`) is essential for unbiased inventory simulation**: Cold-start (`warmup_days = 0`) simulations froze on-hand stock over the first $L$ days and masked `+1.4 pp` to `+2.1 pp` of DDLT fill rate. In steady state (`q = 0.95`, 9,147 SKUs), DDLT policies cut lost sales by **39%–40%** vs. pure King's and **18%–20%** vs. hybrid forecast-King's.
- **Exact DDLT shines where Gaussian safety stock breaks down**: On `bimodal_disrupted` lead times, `ddlt_catboost` / `ddlt_glm_hurdle` reach **97.7%–97.9% fill rate** at `q = 0.95` (vs. `94.5%` pure King's) and save up to **9.9% on-hand stock** over hybrid forecast-King's at `97.6%` fill rate; on intermittent `HOBBIES`, DDLT cuts lost sales by **53%–56%**.
- **Multi-product newsvendor cost benchmark (8,400 portfolio simulations, 9,147 SKUs)**: Exact DDLT newsvendor with nearest-integer rounding cuts accrual operational cost by **up to −13.8% (`perishable_high_holding`), −12.5% (`high_contrast_portfolio`), and −15.2% (`service_critical_high_penalty`)** vs. `nv_kings_ceil` on regional replenishment. Across all **140 `(lead-time × scenario × budget)` regime cells**, **`nv_ddlt_xgb_count_hurdle_round`** (routing `smooth`/`erratic` SKUs to GPU `XGBoostCountForecaster(nbinom)` and `intermittent`/`lumpy` SKUs to GPU `XGBoostHurdleForecaster(nbinom)`) achieves the **#1 lowest pooled operational cost (`$43.84M` vs. `$44.20M` `nv_xgb_mean_kings_round` and `$44.27M` `nv_ddlt_xgboost_round`)** and wins **50 / 140 cells** (#1 most wins of any policy), training in **~30–41s/section** on GPU.
- **Never pair a log-link ML mean forecaster with King's `ceil` rounding**: `nv_xgb_mean_kings_ceil` suffers catastrophic `+1` dead-stock bloat on zero-history SKUs and Lagrangian shadow-price poisoning (+`$30k–$90k` worse cost). Always use **`round`** (`nv_xgb_mean_kings_round`), which trains in **7.1s/section** on GPU and captures 50%–85% of DDLT's cost savings.
- **SBC regime routing and parametric count/hurdle GBTs**: While routing intermittent SKUs to *empirical* baselines hurts WSPL (`0.568` vs. `0.508`), routing `smooth`/`erratic` SKUs to `XGBoostCountForecaster(nbinom)` and `intermittent`/`lumpy` SKUs to `XGBoostHurdleForecaster(nbinom)` (`router_xgb_count_hurdle`) beats multi-quantile `XGBoostQuantileForecaster` on 100-SKU WSPL (`0.5407` vs. `0.5489`) in less than half the fit time (`2.06s` vs. `4.95s`). Plain Poisson and Hurdle-Poisson (`ZTP`) GBTs are severely under-dispersed (`4.1–5.3` dispersion ratio) and not recommended without NB2 / ZTNB2 dispersion.

### Policy & model decision matrix

| Operational / economic regime | Recommended model & policy | Why it wins |
|---|---|---|
| **Best all-weather GPU portfolio cost & perishable / high-holding items** | `RegimeRouterForecaster(XGBoostCount(nbinom), XGBoostHurdle(nbinom))` + `newsvendor` (`round`) | **#1 lowest pooled cost across all 140 cells** (`50/140` wins; up to **−13.8%** on `perishable_high_holding` & **−12.5%** on `high_contrast_portfolio`); separates zero-inflation from basket dispersion |
| **Fast, interpretable, well-calibrated baseline** (CPU only) | `GLMForecaster(hurdle=True, velocity_tiers="demand_regime")` + DDLT | ~3–35s/store; near-GBDT CRPS & PIT; smooth parametric upper tails |
| **Heterogeneous margins & tight store budgets** ($\beta \in \{0.80, 0.95\}$) | `XGBoostQuantileForecaster` or `xgb_count_hurdle` (GPU) + `newsvendor` (`round`) | Up to **−11.1%** (`0.80`) / **−10.8%** (`0.95`) operational cost vs. King's; captures nonlinear SKU skew without over-buffering lumpy tails |
| **High stockout penalties / severe budget crunch** ($\beta = 0.65$) | `GLMForecaster(hurdle=True)` + `newsvendor` (`round`) | Smooth ZTP/ZTNB2 upper tails (`0.95–0.995`) rank marginal shortage risk cleanly (**up to −15.2% to −15.4% cost**) |
| **Disrupted / bimodal lead times & high service targets** ($\ge 95\%$) | `ddlt_glm_hurdle`, `ddlt_catboost`, `ddlt_xgboost`, or `ddlt_xgb_count_hurdle` | Exact mixture-of-convolutions covers secondary delay modes where Gaussian King's hits a ceiling |
| **Ultra-fast GPU training (~7s/store) or unconstrained long $L$** | `XGBoostMeanForecaster` + `forecast_kings` / King's newsvendor (`round`) | **6–7× faster** than multi-quantile GBDT; CLT makes long-window sums closer to Gaussian |

---

## 2. Experiment map (E1–E8)

| ID | Question | Scope (stores / SKUs / sections) | Script | Output directory (`data/output/...`) | Status / notes |
|---|---|---|---|---|---|
| **E1** | Multi-model daily & DDLT calibration (5 models) | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec (117.6k obs) | `run_m5_experiments.py` | `experiments_multistore_v2/` | Used legacy per-horizon CatBoost |
| **E2** | Sensitivity across 7 synthetic lead-time regimes | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec · 7 profiles | `run_m5_experiments.py` | `experiments_lead_time/` | Demonstrates exact mixture-of-convolutions |
| **E3** | Full-SKU forecasting & DDLT calibration | `CA_1, CA_2, CA_3` · 3,049 SKUs · 11 sec (6.57M obs) | `run_m5_experiments.py` | `m5_results/data/output/experiments_full_skus/` | Diagnosed & fixed base `glm` ridge stability |
| **E4** | Model upgrades: routers, global CatBoost, count GBTs | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec | `run_m5_experiments.py` | `experiments_router_100sku/`, `experiments_cb_count_100sku/` | Global CatBoost became default |
| **E5** | Cold-start King's vs. hybrid vs. DDLT (`warmup=0`) | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_kings_vs_ddlt_hurdle/`, `experiments_inventory_policies/` | **Superseded by E6/E7** (`warmup_days=14`) |
| **E6** | Steady-state warm-up (`warmup=14`) + shared lead times | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_inventory_policies_warmup14/` (+ `100sku` CPU control) | Current steady-state baseline (GLM + CatBoost) |
| **E7** | GPU `XGBoostQuantileForecaster` vs. GLM / CatBoost / King's | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_inventory_policies_warmup14_xgb/` (+ `100sku`) | ~9.5 min on RTX 4060 Ti |
| **E8** | Multi-product newsvendor accrual cost (5 scenarios × 4 budgets) | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles (8,400 sims) | `run_newsvendor_cost_simulation.py` | `experiments_newsvendor_cost/` | ~15 min base + ~9.5 min `xgb_count_hurdle` merge |
| **E9** | GPU `XGBoostCountForecaster` & `XGBoostHurdleForecaster` + full-SKU sim/newsvendor merge | `CA_1, TX_1, WI_1` · 100-SKU ablation + 9,147-SKU E7/E8 merge | `run_m5_experiments.py`, `run_kings_vs_ddlt_experiment.py`, `run_newsvendor_cost_simulation.py` | `experiments_xgb_count_100sku/`, merged into E7 & E8 dirs | `nv_ddlt_xgb_count_hurdle_round` #1 pooled cost (50/140 wins) |

---

## 3. Common experimental setup

- **Dataset**: [M5 Forecasting Accuracy](https://zenodo.org/records/12636070) (Walmart daily unit sales, 3,049 SKUs/store across `FOODS`, `HOBBIES`, `HOUSEHOLD`). Most multi-store benchmarks use `CA_1`, `TX_1`, and `WI_1` (one representative store per state = **9,147 SKUs**).
- **Rolling-origin protocol**: 365-day training windows followed by 14-day (forecasting) or 14-day warm-up + 28-day scored (simulation) out-of-sample windows (`horizon = 14`, `cycle_time = 1`, `downsample_zeros_frac = 0.20` with reciprocal importance weighting).
- **7 synthetic lead-time profiles** (review period $R = 1$ day):

| Profile ID | Support $L$ (days) | PMF $P(L = \ell)$ | $\mathbb{E}[L]$ | $\text{SD}(L)$ | Supply-chain interpretation |
|---|---:|---|---:|---:|---|
| `deterministic_short` | $\{2\}$ | `[1.00]` | 2.00 | 0.00 | Fixed 2-day replenishment |
| `short_concentrated` | $\{1, 2, 3\}$ | `[0.20, 0.50, 0.30]` | 2.10 | 0.70 | Regional DC replenishment (baseline) |
| `right_skewed` | $\{1..7\}$ | `[0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02]` | 2.32 | 1.50 | Fast modal delivery + transit tail |
| `bimodal_disrupted` | $\{1..10\}$ | `[0.30, 0.40, 0.05, 0, 0, 0, 0, 0.05, 0.12, 0.08]` | 3.61 | 3.19 | 75% normal (1–3d) + 25% disrupted (8–10d) |
| `uniform_wide` | $\{1..10\}$ | `[0.10] × 10` | 5.50 | 2.87 | Uninformative 1–10d uncertainty |
| `long_symmetric` | $\{4..10\}$ | `[0.05, 0.15, 0.25, 0.30, 0.15, 0.07, 0.03]` | 6.68 | 1.34 | Cross-country transit (~1 week) |
| `deterministic_long` | $\{7\}$ | `[1.00]` | 7.00 | 0.00 | Fixed weekly 7-day lead time |

- **5 synthetic economic scenarios × 4 budget tightness regimes** ($\beta \in \{\infty, 0.95, 0.80, 0.65\}$): `homogeneous_control`, `retail_realistic`, `perishable_high_holding`, `service_critical_high_penalty`, `high_contrast_portfolio` — see [Synthetic Economics Design](theory/synthetic-economics.md).
- **Hardware**: Local GPU experiments (E6–E8) ran on an NVIDIA RTX 4060 Ti (8 GB VRAM) + 32 GB system RAM; full-SKU CPU calibration (E3) ran on high-RAM cloud / Colab VMs.
- **Metrics**: WMAPE, Pinball WMAPE, WSPL, non-randomized discrete PIT, DDLT dispersion ratio, fill rate, cycle service level, accrual operational cost — see [Evaluation Guide](guides/evaluation.md) and [Inventory Guide](guides/inventory.md).

---

## 4. Forecasting & DDLT calibration experiments (E1–E4)

### E1 & E3 — Daily & convolved DDLT calibration (Full-SKU 11-section benchmark, 6.57M horizon obs)

Full 3,049-SKU/store results across 11 rolling 1-year sections (`CA_1` sec 1–5, `CA_2` sec 1–5, `CA_3` sec 1; 469,546 DDLT decision rows, 8.19M demand units):

| Model | Daily Bias | Daily CRPS | Daily Disp. Ratio | Daily PIT MAE | Daily `mean` WMAPE | Daily `q0.50` WMAPE | DDLT CRPS | DDLT Disp. Ratio | DDLT PIT MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`glm_hurdle`** | **-1.30%** | **0.6178** | **1.0259** | 0.0122 | 75.64% | **68.06%** | 1.4068 | **1.3171** | 0.0369 |
| **`catboost`** *(per-horizon)* | -2.92% | 0.6190 | 1.0892 | **0.0077** | **75.52%** | 68.82% | **1.3968** | 1.4730 | **0.0248** |
| `empirical_trailing` | -7.45% | 0.6508 | 1.3004 | 0.0550 | 76.22% | 71.13% | 1.5452 | 1.7653 | 0.1202 |
| `empirical_seasonal` | -11.37% | 0.6819 | 2.1044 | 0.1618 | 77.77% | 72.18% | 1.5788 | 2.4530 | 0.2075 |

> [!NOTE]
> An unregularized base `glm` (`hurdle=False`) suffered log-link overflow on sparse `FOODS` subgroups during E3; adding default L2 ridge stabilization (`effective_reg_alpha = 1e-3`) and a collinearity guard in `models/forecasters.py` completely eliminated the instability (matching `glm_hurdle` at `67.15%` vs. `67.42%` `FOODS` WMAPE).

### E2 — 7-profile lead-time sensitivity (100-SKU multi-store, 8,400 rows/profile)

Across all 7 lead-time regimes, `glm_hurdle` achieved the #1 lowest DDLT CRPS and #1 lowest Pinball WMAPE at every service level $\tau \in \{0.50, 0.80, 0.90, 0.95, 0.99\}$:
- **Best calibration under high lead-time variance (`bimodal_disrupted`)**: `glm_hurdle` reached near-perfect PIT uniformity (`PIT MAE = 0.0285`, `PIT KS = 0.0062`, upper-tail density `1.0612`) because the exact mixture of convolutions captures the bimodal delay variance $(\mathbb{E}[D])^2 \text{Var}(L)$.
- **Positive daily autocorrelation on long fixed lead times (`deterministic_long`, $L+R=8$d)**: dispersion ratio rises to `2.86` for `glm_hurdle` (`-5.03 pp` coverage gap at $\tau=0.90$, still cutting the `-11.88 pp` empirical-trailing deficit by more than half).

### E4 — Forecasting model upgrades (100-SKU multi-store)

- **Global multi-horizon CatBoost vs. per-horizon `legacy_catboost`** (28-day test windows, step 28; produced by an equivalent standalone evaluation script): fit time dropped from **73.5s → 24.3s/section (3.0× faster)**, overall WSPL improved `0.3022 → 0.2945`, daily CRPS `0.4230 → 0.4194`, and DDLT bias `-1.54% → +0.07%`.
- **Parametric count GBTs (`CatBoostCountForecaster`)** (14-day test windows): `catboost` global `MultiQuantile` led WSPL (`0.5092`, `11.2s/sec`), followed closely by `catboost_hurdle` NB (`0.5117`, `14.7s/sec`) and `glm_hurdle` (`0.5161`, `3.0s/sec`, best daily CRPS `0.5023` and DDLT CRPS `1.0780`). Non-hurdle `catboost_nbinom` (`0.5309`) and `catboost_poisson` (`0.5367`, daily dispersion ratio `6.0`) trailed.
- **SBC regime routers (`RegimeRouterForecaster`)**: routing intermittent SKUs from CatBoost to `glm_hurdle` (`router_cb_hurdle`) saved ~35% CatBoost fit time (`57.0s → 37.0s`) with comparable WSPL (`0.5173` vs. `0.5149`), whereas routing intermittent SKUs to empirical baselines degraded WSPL (`0.555–0.570`).
- **GPU parametric count & zero-hurdle XGBoost (`XGBoostCountForecaster` & `XGBoostHurdleForecaster`, E9 100-SKU multi-store ablation on CUDA)**:
  - Plain Poisson (`xgboost_poisson`, disp. ratio `5.29`) and Hurdle-Poisson ZTP (`xgboost_hurdle_poisson`, disp. ratio `4.13`) severely under-disperse multi-unit baskets; adding held-out ZTNB2 dispersion (`xgboost_hurdle`, `1.93s/sec`) cuts daily dispersion ratio to `1.72` and achieves the best daily CRPS among all XGBoost models (`0.5148` vs. `0.5171` multi-quantile `xgboost`).
  - Single-stage `xgboost_nbinom` (`0.71s/sec`, 7× faster than multi-quantile `xgboost`) achieves the best XGBoost convolved DDLT CRPS (`1.1237` on `short_concentrated`, `2.2836` on `bimodal_disrupted`) and `#1` DDLT PIT MAE (`0.0471`).
  - **SBC-routed `router_xgb_count_hurdle`** (`xgboost_nbinom` on `smooth`/`erratic` + `xgboost_hurdle` on `intermittent`/`lumpy`, `2.06s/sec`) beats every standalone XGBoost model on overall WSPL (`0.5407` vs. `0.5489` multi-quantile `xgboost`) and achieves the lowest 100-SKU newsvendor operational cost across all 5 economic scenarios (`$122,140` vs. `$123,741` `xgboost_hurdle_tweedie`, `$123,982` `xgboost_hurdle`, and `$126,925` `xgboost_nbinom`), motivating its selection for full 9,147-SKU evaluation in E7 and E8 below.

---

## 5. Service-level inventory simulation experiments (E5–E7)

All steady-state numbers below come from **E6 + E7** (`CA_1`, `TX_1`, `WI_1` — **9,147 SKUs**, 2 rolling sections, **14-day warm-up + 28-day scored** = `512,232` item-days and `505,101` units of actual demand per profile, identical shared lead-time draws).

> [!NOTE]
> In E6, full-SKU GPU CatBoost ran `GPUQuantileEnsemble` (13 per-quantile GPU boosters, ~290s/section) because CatBoost's CUDA backend does not support `MultiQuantile`. A 100-SKU CPU `MultiQuantile` control (`experiments_inventory_policies_100sku_warmup14`) confirmed the exact same warm-up lift and 3-rung policy ordering. E7's `XGBoostQuantileForecaster` is a true single joint `multi_output_tree` GPU model (~45.8s/section).

### Head-to-head steady-state performance at `q = 0.95` (`warmup_days = 14`, 9,147 SKUs)

| Lead-Time Profile | Policy | Fill Rate | Cycle SL | Lost Sales | Avg On-Hand | Pareto On-Hand Saving vs. `kings_ceil` |
|---|---|---:|---:|---:|---:|---:|
| **`bimodal_disrupted`** | `ddlt_catboost` (GPU ens.) | **97.87%** | 99.27% | **10,762** | 10.06 | **+10.65%** |
| | `ddlt_glm_hurdle` | 97.74% | **99.32%** | 11,414 | 10.40 | +10.06% |
| | `ddlt_xgboost` (GPU multi-Q) | 97.44% | 99.23% | 12,912 | 9.87 | +9.33% |
| | `ddlt_xgb_count_hurdle` (GPU NB2+ZTNB2) | 97.00% | 98.99% | 15,150 | 9.78 | +5.63% |
| | `fcst_kings_xgboost_round` | 95.34% | 98.43% | 23,527 | **7.62** | +9.40% |
| | `kings_trailing_ceil` | 94.46% | 98.24% | 28,004 | 7.72 | *baseline* |
| **`right_skewed`** | `ddlt_catboost` (GPU ens.) | **95.93%** | 98.67% | **20,535** | 6.26 | **+8.77%** |
| | `ddlt_glm_hurdle` | 95.82% | **98.69%** | 21,121 | 6.35 | +7.13% |
| | `ddlt_xgboost` (GPU multi-Q) | 95.37% | 98.62% | 23,391 | 6.15 | +6.45% |
| | `ddlt_xgb_count_hurdle` (GPU NB2+ZTNB2) | 94.99% | 98.34% | 25,320 | 6.07 | +3.69% |
| | `fcst_kings_xgboost_round` | 93.24% | 97.70% | 34,133 | **5.06** | +6.97% |
| | `kings_trailing_ceil` | 92.52% | 97.69% | 37,801 | 5.21 | *baseline* |
| **`short_concentrated`** | `ddlt_catboost` (GPU ens.) | **94.43%** | **98.32%** | **28,156** | 5.08 | +7.47% |
| | `ddlt_glm_hurdle` | 94.29% | 98.21% | 28,846 | 5.05 | +7.31% |
| | `ddlt_xgboost` (GPU multi-Q) | 93.87% | 98.19% | 30,951 | 4.97 | +6.39% |
| | `ddlt_xgb_count_hurdle` (GPU NB2+ZTNB2) | 93.72% | 97.95% | 31,696 | 4.92 | +5.68% |
| | `fcst_kings_xgboost_round` | 91.82% | 97.27% | 41,327 | **4.25** | **+7.49%** |
| | `kings_trailing_ceil` | 90.98% | 97.30% | 45,570 | 4.41 | *baseline* |
| **`deterministic_long`** | `ddlt_glm_hurdle` | **92.78%** | 98.02% | **36,444** | 7.41 | +3.21% |
| | `ddlt_catboost` (GPU ens.) | 92.74% | **98.09%** | 36,648 | 7.29 | +3.81% |
| | `ddlt_xgboost` (GPU multi-Q) | 92.27% | 97.95% | 39,033 | 6.97 | +5.59% |
| | `ddlt_xgb_count_hurdle` (GPU NB2+ZTNB2) | 92.21% | 97.70% | 39,364 | 6.95 | +5.15% |
| | `fcst_kings_xgboost_round` | 91.07% | 97.35% | 45,105 | **6.11** | **+7.96%** |
| | `kings_trailing_ceil` | 89.67% | 97.05% | 52,172 | **6.10** | *baseline* |

### 7-profile pooled tradeoff curve (Full 9,147 SKUs, `warmup_days = 14`)

| Target $q$ | `kings_trailing_ceil` FR / OH | `fcst_kings_xgboost_ceil` FR / OH | `ddlt_xgb_count_hurdle` FR / OH | `ddlt_xgboost` FR / OH | `ddlt_xgboost_round` FR / OH | `ddlt_glm_hurdle` FR / OH | `ddlt_catboost` FR / OH |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.85** | 86.92% / 4.51 | 89.28% / 4.85 | 88.58% / 4.70 | 88.75% / 4.70 | 87.57% / 4.44 | **89.91%** / 5.08 | 89.23% / 4.83 |
| **0.90** | 89.14% / 5.09 | 91.27% / 5.43 | 91.37% / 5.56 | 91.59% / 5.57 | 90.77% / 5.28 | **92.38%** / 5.93 | 92.11% / 5.73 |
| **0.95** | 91.64% / 5.98 | 93.42% / 6.32 | 94.18% / 6.93 | 94.42% / 6.98 | 93.94% / 6.66 | 94.85% / 7.31 | **94.96%** / 7.18 |
| **0.99** | 94.57% / 7.71 | 95.83% / 8.08 | 96.89% / 9.96 | 97.04% / 9.87 | 96.89% / 9.58 | 97.25% / 10.43 | **97.58%** / 10.25 |

---

## 6. Multi-product newsvendor operational cost benchmark (E8 & E9)

Executed **8,400 multi-product newsvendor portfolio simulations** (6 store-sections × 7 lead-time profiles × 5 economic scenarios × 4 budget regimes × 10 policies = 4.30B simulated item-day steps) using `PackedDDLTBundle` (~17 ms per 3,049-SKU 42-day simulation).

All four learned forecasters (`glm_hurdle`, `xgboost_mean`, `xgboost_quantile`, and SBC-routed `xgb_count_hurdle`) achieved closely matched point accuracy (`-0.98%` to `-1.77%` pooled bias; `34.37%`–`34.91%` 14-day sum WMAPE; `74.97%`–`76.01%` daily WMAPE), isolating the **pure value of distributional tail shape, zero-hurdle regime separation, rounding, and DDLT convolution**.

### Pooled leaderboard across all 140 regime cells (7 lead-time profiles × 5 scenarios × 4 budgets)

| Policy | Forecaster + Decision Rule | Fit+Pred / sec | Summed Operational Cost (140 cells) | Cells Won (of 140) |
|---|---|---:|---:|---:|
| **`nv_ddlt_xgb_count_hurdle_round`** | **SBC-Routed GPU `XGBoostCount(NB2)` + `XGBoostHurdle(ZTNB2)` + DDLT (`round`)** | **41.4s** | **\$43,838,560** | **50 (35.7%)** |
| `nv_xgb_mean_kings_round` | GPU `XGBoostMean(count:poisson)` + King's SS (`round`) | **7.1s** | \$44,199,550 | 30 (21.4%) |
| `nv_ddlt_xgboost_round` | GPU `XGBoostQuantile(multi_output_tree)` + DDLT (`round`) | 49.0s | \$44,273,250 | 21 (15.0%) |
| `nv_kings_round` | Trailing 56d King's Formula (`round`) | <0.1s | \$44,720,018 | 16 (11.4%) |
| `nv_kings_ceil` | Trailing 56d King's Formula (`ceil`, baseline) | <0.1s | \$45,502,511 | 0 (0.0%) |
| `nv_ddlt_glm_hurdle_round` | CPU `GLMForecaster(hurdle=True)` + DDLT (`round`) | 35.8s | \$45,540,874 | 23 (16.4%) |

### Total accrual operational cost (\$) on regional replenishment (`short_concentrated`, 9,147 SKUs)

*Lower is better (`Holding Cost + Underage Cost`); every \$1 saved adds \$1 directly to `total_accrual_profit`.*

| Scenario | Budget ($\beta$) | `nv_kings_ceil` | `nv_kings_round` | `nv_xgb_mean_kings_round` | `nv_ddlt_glm_hurdle_round` | `nv_ddlt_xgboost_round` | `nv_ddlt_xgb_count_hurdle_round` | Best saving vs. `nv_kings_ceil` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`retail_realistic`** | `unconstrained` | \$303,150 | \$293,298 | **\$284,637** | \$291,506 | \$289,058 | \$285,818 | **-6.11%** |
| | `0.95` | \$293,930 | \$291,067 | \$281,843 | \$285,463 | \$281,647 | **\$280,391** | **-4.61%** |
| | `0.80` | \$298,970 | \$295,761 | \$284,919 | \$283,593 | **\$282,443** | \$282,545 | **-5.53%** |
| | `0.65` | \$325,065 | \$319,980 | \$307,621 | **\$297,172** | \$303,528 | \$303,511 | **-8.58%** |
| **`high_contrast_portfolio`** | `unconstrained` | \$242,979 | \$232,674 | \$225,045 | \$217,451 | \$213,702 | **\$212,552** | **-12.52%** |
| | `0.80` | \$228,754 | \$228,776 | \$217,582 | \$207,136 | **\$203,302** | \$206,856 | **-11.13%** |
| | `0.65` | \$236,164 | \$238,278 | \$224,412 | **\$213,010** | \$215,281 | \$218,455 | **-9.80%** |
| **`service_critical_high_penalty`** | `unconstrained` | \$191,496 | \$192,963 | **\$179,042** | \$182,728 | \$185,866 | \$184,092 | **-6.50%** |
| | `0.80` | \$218,296 | \$216,653 | \$201,387 | **\$193,299** | \$199,037 | \$200,775 | **-11.45%** |
| | `0.65` | \$267,827 | \$264,673 | \$246,222 | **\$227,260** | \$241,982 | \$243,081 | **-15.15%** |
| **`perishable_high_holding`** | `unconstrained` | \$363,816 | \$337,005 | \$339,125 | \$332,596 | \$319,501 | **\$313,798** | **-13.75%** |
| | `0.80` | \$307,510 | \$299,617 | \$299,802 | \$305,756 | \$294,314 | **\$292,642** | **-4.83%** |
| | `0.65` | \$308,884 | \$297,808 | \$297,662 | \$296,599 | \$290,122 | **\$289,517** | **-6.27%** |
| **`homogeneous_control`** | `unconstrained` | \$310,917 | \$296,918 | \$291,246 | \$295,474 | \$292,766 | **\$289,167** | **-7.00%** |
| | `0.80` | \$290,835 | \$287,681 | \$279,231 | \$280,254 | **\$277,963** | \$278,628 | **-4.43%** |
| | `0.65` | \$308,963 | \$302,437 | \$292,744 | **\$284,840** | \$289,894 | \$290,526 | **-7.81%** |

### Key mechanistic insights from E8 & E9

1. **Why `nv_ddlt_xgb_count_hurdle_round` wins #1 overall pooled cost (50/140 cells) and dominates `perishable_high_holding` (24/28 cells across all 7 lead-time profiles)**: Routing `smooth`/`erratic` items (~8%–10% of SKUs) to single-stage NB2 XGBoost avoids binary-hurdle split variance when $\pi \approx 1$, while routing `intermittent`/`lumpy` items (~90% of SKUs) to two-stage Zero-Hurdle ZTNB2 XGBoost isolates exact zero-occurrence probability $1 - \hat{\pi}$ from positive basket dispersion $\hat{\alpha}$. Under moderate-to-low critical ratios (`0.68–0.92`, `perishable_high_holding` and unconstrained `high_contrast_portfolio`), sharp zero mass prevents over-buffering slow movers while nonlinear GBDT covariates track promo/weekday spikes on fast movers.
2. **Specialization across extreme economic corners**: **`nv_ddlt_xgboost_round`** wins `high_contrast_portfolio` at $\beta = 0.80$ across all 7 lead-time profiles (−4.6% to −11.6% vs. `nv_kings_ceil`); **`nv_ddlt_glm_hurdle_round`** wins `service_critical_high_penalty` at $\beta = 0.65$ across all 7 profiles (−8.0% to −15.4%).
3. **Moderate capital discipline ($\beta \in \{0.80, 0.95\}$) reduces total operational cost by 10%–18% vs. unconstrained ($\beta = \infty$) on long lead times** (`bimodal_disrupted`, `uniform_wide`, `long_symmetric`, `deterministic_long`) because in lost-sales daily review, mild shadow pricing $k > 0$ regularizes single-period over-buffering on overlapping $L+1$-day windows.
4. **Why `nv_xgb_mean_kings_ceil` fails**: `count:poisson` predicts small positive means ($\sim 0.03$) on zero-history SKUs where $\sigma_{\text{King}} = 0$; `ceil(0.03) = 1` locks thousands of inactive SKUs at 1 unit regardless of shadow price $k$, inflating $k$ from `0.089` to `0.284` and starving A-items. Switching to `round` eliminates this completely.

---

## 7. Complete reproduction guide

### Step 0 — Environment & M5 data prep (one-time)

# E9 (100-SKU ablation): GPU XGBoost count, hurdle, Tweedie, and SBC-routed count+hurdle
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --xgboost-device auto \
  --models glm_hurdle xgboost xgboost_poisson xgboost_nbinom xgboost_tweedie_nbinom \
           xgboost_hurdle_poisson xgboost_hurdle xgboost_hurdle_tweedie router_xgb_count_hurdle \
  --lead-time-profiles short_concentrated bimodal_disrupted \
  --output-dir data/output/experiments_xgb_count_100sku
```bash
pip install -e ".[m5,dev]"
pip install -e ".[fft]"                                # optional: rocket-fft
python scripts/process_m5_dataset.py --download        # downloads & partitions M5
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913
```

### Fast 100-SKU smoke reproductions (~1–3 minutes each)

```bash
# E1/E2: 100-SKU forecasting + 7-profile DDLT calibration
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --lead-time-profiles all \
  --output-dir data/output/experiments_lead_time --resume

# E4: Regime routers & count GBTs
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --models all_with_routers \
  --output-dir data/output/experiments_router_100sku
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 \
  --models glm_hurdle catboost catboost_poisson catboost_nbinom catboost_hurdle catboost_hurdle_poisson \
  --output-dir data/output/experiments_cb_count_100sku

# E6/E7: 100-SKU steady-state King's vs. DDLT (CPU CatBoost + GPU/CPU XGBoost)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models glm_hurdle catboost xgboost --catboost-task-type CPU --xgboost-device auto \
  --output-dir data/output/experiments_inventory_policies_100sku_warmup14_xgb --resume

# E8: 100-SKU multi-product newsvendor cost (~35s on GPU)
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 1 --lead-time-profiles all --scenarios all --xgboost-device auto \
  --output-dir data/output/experiments_newsvendor_cost_100sku
# E9 (100-SKU ablation): GPU XGBoost count, hurdle, Tweedie, and SBC-routed count+hurdle
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --xgboost-device auto \
  --models glm_hurdle xgboost xgboost_poisson xgboost_nbinom xgboost_tweedie_nbinom \
           xgboost_hurdle_poisson xgboost_hurdle xgboost_hurdle_tweedie router_xgb_count_hurdle \
  --lead-time-profiles short_concentrated bimodal_disrupted \
  --output-dir data/output/experiments_xgb_count_100sku
```

### Full-SKU reproductions (9,147 SKUs across `CA_1`, `TX_1`, `WI_1`)

All runners support `--resume` to checkpoint each completed `(store, section)` on disk. For cloud/Colab execution of E3 and E6, see [`notebooks/m5_full_benchmark_colab.ipynb`](../notebooks/m5_full_benchmark_colab.ipynb).

```bash
# E3: Full-SKU multi-section forecasting & PIT calibration (use High-RAM / Colab for 11 sections)
python scripts/run_m5_experiments.py --stores CA_1 CA_2 CA_3 --models all \
  --train-days 365 --test-days 14 --step-days 365 --horizon 14 \
  --output-dir data/output/experiments_full_skus --resume

# E6: Full 9,147-SKU 14-day warm-up simulation (GLM Hurdle + GPU CatBoost)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --models glm_hurdle catboost --lead-time-profiles all --warmup-days 14 --test-days 28 \
  --catboost-task-type GPU --resume --output-dir data/output/experiments_inventory_policies_warmup14

# E7: Add GPU XGBoost multi-quantile and merge E6 checkpoints (~9.5 min on RTX 4060 Ti)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models xgboost --xgboost-device cuda \
  --merge-from-dir data/output/experiments_inventory_policies_warmup14 \
  --output-dir data/output/experiments_inventory_policies_warmup14_xgb --resume

# E8: Full 9,147-SKU multi-product newsvendor cost benchmark
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all --scenarios all \
  --xgboost-device cuda --max-worker-ram-gb 10.0 --resume \
  --output-dir data/output/experiments_newsvendor_cost

# E9: Run ONLY SBC-routed XGBoost Count + Hurdle on full 9,147 SKUs and merge into E7 & E8 checkpoints
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models xgb_count_hurdle --xgboost-device cuda --skip-kings \
  --merge-from-dir data/output/experiments_inventory_policies_warmup14_xgb \
  --output-dir data/output/experiments_inventory_policies_warmup14_xgb_router --resume
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all --scenarios all \
  --models xgb_count_hurdle --xgboost-device cuda --max-worker-ram-gb 10.0 \
  --merge-from-dir data/output/experiments_newsvendor_cost \
  --output-dir data/output/experiments_newsvendor_cost_xgb_router --resume
```

### Reproducibility notes & caveats

- **Determinism**: all experiments fix `sample_seed=42`, `econ_seed=42`, and `random_seed=42`; simulations inject shared pre-sampled lead-time matrices (`Common Random Numbers`) across policies.
- **GPU vs. CPU CatBoost**: `--catboost-task-type GPU` trains `GPUQuantileEnsemble` (13 independent boosters), whereas `CPU` trains 1 joint `MultiQuantile` booster; expect minor numeric differences between the two.
- **Windows RAM cap**: `run_newsvendor_cost_simulation.py` isolates each `(store, section)` in a subprocess with a Win32 Job Object hard limit (`--max-worker-ram-gb`, default `6.0`; pass `10.0` for full 3,049-SKU sections).

---

## 8. Open questions & future experiments

- **Multi-day demand autocorrelation**: accounting for positive cross-day covariance $\text{Cov}(X_i, X_j) > 0$ on long deterministic lead times (`deterministic_long`, where DDLT dispersion ratio reaches `2.2–2.9`).
- **Richer replenishment policies**: $(s, S)$, $(R, s, S)$, minimum order quantities (MOQs), and warehouse capacity constraints inside `InventorySimulator`.
- **Feature-block ablations on Indian retail**: validating `HinduCalendar`, `AnnualLagBlock(anchors=("hindu", "festival"))`, and `EventLiftBlock` on multi-year regional lunisolar retail data.
- **Lost-sales base-stock calibration**: evaluating whether a dynamic-programming or shrinkage-adjusted critical fractile outperforms static single-period $\alpha_0$ on long lost-sales lead times.
