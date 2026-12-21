# OptiStock Experimental Summary & Reproduction Guide

A single consolidated summary of all probabilistic forecasting, DDLT calibration, replenishment policy, backorder vs. lost-sales Pareto frontier, and multi-product newsvendor cost experiments conducted on the **M5 Walmart** dataset, together with exact CLI commands to reproduce every result.

> [!NOTE]
> Earlier per-experiment working reports are archived under `docs/legacy/` (`BENCHMARK_RESULTS.md`, `NEWSVENDOR_COST_SIMULATION_RESULTS.md`, `SYNTHETIC_ECONOMICS_DESIGN.md`). This document supersedes them as the authoritative record of experimental findings (`E1`–`E11`), reproducibility commands, limitations, and project conclusions.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Experiment map (E1–E11)](#2-experiment-map-e1e11)
3. [Common experimental setup](#3-common-experimental-setup)
4. [Forecasting & DDLT calibration experiments (E1–E4, E9-100sku)](#4-forecasting--ddlt-calibration-experiments-e1e4-e9-100sku)
5. [Service-level inventory simulation: lost sales vs. backorders (E5–E7, E10)](#5-service-level-inventory-simulation-lost-sales-vs-backorders-e5e7-e10)
6. [Multi-product newsvendor operational cost benchmark (E8, E9 & E11)](#6-multi-product-newsvendor-operational-cost-benchmark-e8-e9--e11)
7. [Complete reproduction guide](#7-complete-reproduction-guide)
8. [Known limitations & experimental assumptions](#8-known-limitations--experimental-assumptions)
9. [Conclusion](#9-conclusion)

---

## 1. Executive summary

### Headline findings

- **Zero-Hurdle GLM (`glm_hurdle`) matches GBDT calibration at 15–25× faster CPU speed — and ranks #1 on exposure-aligned portfolio cost**: Across **6.57M daily horizon observations** (all 3,049 SKUs/store, 11 sections), `glm_hurdle` matches `catboost` within `< 0.2%` on daily CRPS (`0.6178` vs. `0.6190`) and `< 0.7%` on convolved DDLT CRPS (`1.4068` vs. `1.3968`), with lower bias (`-1.30%` vs. `-2.92%`) and better dispersion calibration (`1.0259` vs. `1.0892`). When paired with an exposure-aligned lost-sales newsvendor (`E11`), **`nv_ddlt_glm_hurdle_round` achieves the #1 lowest pooled operational cost across all 140 regime cells (`$41.81M`, winning `66 / 140` cells)**.
- **Exposure-horizon holding alignment (`E11`, $C_o = h_i(\mathbb{E}[L_i] + R)$) validates the end-to-end probabilistic DDLT hierarchy**: Replacing the naive single-review holding cost $h_i R$ (`E8/E9`) with the Huh et al. (2009) lost-sales exposure-cycle holding cost $h_i(\mathbb{E}[L_i] + R)$ (`E11`, keeping identical physical simulator costs) **places all 6 exact DDLT policies in Ranks #1–#6** (`$41.81M–$42.37M`), ahead of Hybrid ML Mean + Rounded King's (`#7`, `$42.77M`) and Pure King's (`#8–#9`, `$43.83M–$44.30M`). Exact DDLT policies win **`132 / 140` regime cells (`94.3%`)** (Pure King's wins **`0 / 140`**), unconstrained portfolio cost drops by **\$2.3M–\$3.4M (−19% to −25%)**, and the `E8` paradox where artificial budget caps beat unlimited capital disappears completely.
- **Co-design insight — mis-specifying the decision layer can invert forecast model rankings**: Under the mis-specified $h_i R$ overage horizon (`E8/E9`), querying inflated `0.90–0.98` fractiles on multi-day lost-sales windows penalized `glm_hurdle`'s well-calibrated right tail by **+\$3.73M**, pushing it from **#1 (`$41.81M`) down to #8 (`$45.54M`)** behind covariate-free `nv_kings_round` (`$44.72M`). Statistical calibration translates reliably into economic value only when the optimization model's cost horizon and rounding rule match the physical replenishment system.
- **Backordering (`E10`, `allow_backlog = True`) removes lost-sales pipeline clamping and widens DDLT's Pareto edge**: Under backordering with exact Type-2 immediate shelf fill rate, DDLT's 7-profile mean iso-service on-hand savings vs. `kings_trailing_ceil` at `q = 0.95` increase across every model (`+6.95% → +9.25%` for `ddlt_glm_hurdle`, `+7.22% → +8.58%` for `ddlt_xgboost_round`, and up to **`+20.29%`** on `bimodal_disrupted` at `q = 0.99`), while Hybrid Forecast + Rounded King's (`fcst_kings_*_round`) remains a strong baseline at moderate fill rates (`85%–91%`) before hitting a `~93%–94%` fill-rate ceiling where full DDLT reaches `95%–96%`.
- **GPU model engineering & SBC regime routing (`E4, E7, E9, E11`)**:
  - Single global multi-horizon CatBoost trains **3.0× faster** than per-horizon CatBoost (`24.3s` vs. `73.5s`/section) with better WSPL (`0.2945` vs. `0.3022`).
  - GPU vector-leaf `XGBoostQuantileForecaster` trains **6.3× faster** than GPU CatBoost (`45.8s` vs. `~290s`/section) with **0.00% raw quantile crossings** (`0 / 753,184` rows).
  - SBC-routed **`xgb_count_hurdle`** (`XGBoostCountForecaster(nbinom)` on `smooth`/`erratic` + `XGBoostHurdleForecaster(nbinom)` on `intermittent`/`lumpy`) achieves the **#1 lowest unconstrained 35-cell operational cost (`$9.73M`, `14 / 35` unconstrained wins)** in `E11` and dominates `perishable_high_holding`.
- **Integer discretization (`round` vs. `ceil`) and solver structure**: Pairing a log-link ML mean forecaster (`count:poisson`) with `ceil` (`nv_xgb_mean_kings_ceil`) locks zero-history SKUs at `ceil(0.03) = 1` unit and inflates Lagrangian shadow prices (`+$5.5M–$7.1M` pooled excess cost vs. `round`). For general multi-resource constraints $Ax \le b$ with MOQs, case packs, and shelf-life perishability, the Moreau-Yosida $\eta$-smoothed Numba Lagrangian solver (`method="oda"`) matches zero-SOS2 HiGHS MILP (`method="highs"`) within `< 0.3%–1.5%` (with certified duality bounds) while executing **26–32× faster** on 1,000-SKU benchmarks.

### Policy & model decision matrix (exposure-aligned `E11` & service frontiers `E6–E10`)

| Operational / economic regime | Top-performing model & policy | Empirical strengths & observations |
|---|---|---|
| **Best overall portfolio cost & capital-constrained replenishment** ($\beta \le 0.95$) | `GLMForecaster(hurdle=True, velocity_tiers="demand_regime")` + `newsvendor` (`round`, `exposure`) | **#1 lowest pooled cost across all 140 cells (`$41.81M`, `66/140` wins)**; up to **−12.6% pooled / −15% regional cost** on `service_critical_high_penalty`; ~3–36s CPU fit |
| **Unconstrained working capital ($\beta = \infty$) & perishable / high-holding items** | `RegimeRouterForecaster(XGBoostCount(nbinom), XGBoostHurdle(nbinom))` + `newsvendor` (`exposure`) | **#1 lowest unconstrained 35-cell cost (`$9.73M`, `14/35` unconstrained wins)** and leads `perishable_high_holding`; separates zero mass from basket dispersion |
| **Heterogeneous margins (`high_contrast_portfolio`, $\beta \in \{\infty, 0.95\}$)** | `XGBoostQuantileForecaster` (GPU `multi_output_tree`) + `newsvendor` (`round`, `exposure`) | **−6.8% to −7.8% pooled cost** vs. `nv_kings_ceil`; joint non-parametric quantiles capture promotional & cross-SKU skew |
| **Disrupted / bimodal lead times & high service targets** ($\ge 94\%$ fill rate) | `ddlt_glm_hurdle`, `ddlt_catboost`, `ddlt_xgboost`, or `ddlt_xgb_count_hurdle` | Exact mixture-of-convolutions cuts lost sales by **39%–40%** (`allow_backlog=False`) and saves up to **20.3% on-hand stock** (`allow_backlog=True` at `q = 0.99`) |
| **Fast GPU baseline (~7s/store) or moderate service targets (`85%–91%` FR)** | `XGBoostMeanForecaster` / `fcst_kings_*_round` (`round` mandatory, never `ceil`) | **6–7× faster** than multi-quantile GBDT; competitive at moderate fractiles (`#7` pooled newsvendor cost, `8/140` wins) |

---

## 2. Experiment map (E1–E11)

| ID | Question | Scope (stores / SKUs / sections) | Script | Output directory (`data/output/...`) | Status / notes |
|---|---|---|---|---|---|
| **E1** | Multi-model daily & DDLT calibration (5 models) | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec (117.6k obs) | `run_m5_experiments.py` | `experiments_multistore_v2/` | Legacy per-horizon CatBoost |
| **E2** | Sensitivity across 7 synthetic lead-time regimes | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec · 7 profiles | `run_m5_experiments.py` | `experiments_lead_time/` | Exact mixture-of-convolutions |
| **E3** | Full-SKU forecasting & DDLT calibration | `CA_1, CA_2, CA_3` · 3,049 SKUs · 11 sec (6.57M obs) | `run_m5_experiments.py` | `m5_results/data/output/experiments_full_skus/` | Fixed base `glm` ridge stability |
| **E4** | Model upgrades: routers, global CatBoost, count GBTs | `CA_1, TX_1, WI_1` · 100 SKUs · 2 sec | `run_m5_experiments.py` | `experiments_router_100sku/`, `experiments_cb_count_100sku/` | Global CatBoost became default |
| **E5** | Cold-start King's vs. hybrid vs. DDLT (`warmup=0`) | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_kings_vs_ddlt_hurdle/`, `experiments_inventory_policies/` | **Superseded by E6/E7** (`warmup=14`) |
| **E6** | Steady-state lost-sales Pareto (`warmup=14`, GLM + CB) | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_inventory_policies_warmup14/` (+ `100sku`) | Lost-sales baseline (`allow_backlog=False`) |
| **E7** | Add GPU `XGBoostQuantileForecaster` to lost-sales Pareto | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_inventory_policies_warmup14_xgb/` | Merged E6 checkpoints |
| **E8** | Review-horizon (`h * R`) multi-product newsvendor cost | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_newsvendor_cost_simulation.py` | `experiments_newsvendor_cost/` | Diagnostic baseline (`holding_horizon=review`) |
| **E9** | GPU `XGBoostCount` & `XGBoostHurdle` + E7/E8 merge | `CA_1, TX_1, WI_1` · 100-SKU + 9,147-SKU merge | `run_m5_experiments.py`, `run_kings_vs_ddlt_experiment.py`, `run_newsvendor_cost_simulation.py` | `experiments_xgb_count_100sku/`, `..._xgb_router/` | Merged `xgb_count_hurdle` into E7 & E8 |
| **E10** | **Backordering (`allow_backlog=True`) Type-2 Pareto** | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles | `run_kings_vs_ddlt_experiment.py` | `experiments_inventory_policies_warmup14_backlog/` | Removes lost-sales pipeline clamping |
| **E11** | **Exposure-horizon (`h * (E[L]+R)`) newsvendor cost** | `CA_1, TX_1, WI_1` · 9,147 SKUs · 2 sec · 7 profiles (8,400 sims) | `run_newsvendor_cost_simulation.py` | `experiments_newsvendor_cost_exposure_h/` | **Primary lost-sales economic benchmark** |

---

## 3. Common experimental setup

- **Dataset**: [M5 Forecasting Accuracy](https://zenodo.org/records/12636070) (Walmart daily unit sales, 3,049 SKUs/store across `FOODS`, `HOBBIES`, `HOUSEHOLD`). Multi-store simulations (`E6`–`E11`) evaluate `CA_1`, `TX_1`, and `WI_1` (one store per state = **9,147 SKUs**).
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
- **Hardware**: Local GPU benchmarks (`E6`–`E11`) ran on an NVIDIA RTX 4060 Ti (8 GB VRAM); full-SKU 11-section CPU calibration (`E3`) ran on high-RAM cloud / Colab VMs.
- **Metrics**: WMAPE, Pinball WMAPE, WSPL, non-randomized discrete PIT, DDLT dispersion ratio, Type-2 immediate fill rate, Type-1 cycle service level, accrual operational cost — see [Evaluation Guide](guides/evaluation.md) and [Inventory Guide](guides/inventory.md).

---

## 4. Forecasting & DDLT calibration experiments (E1–E4, E9-100sku)

### E1 & E3 — Daily & convolved DDLT calibration (Full-SKU 11-section benchmark, 6.57M horizon obs)

Full 3,049-SKU/store results across 11 rolling 1-year sections (`CA_1` sec 1–5, `CA_2` sec 1–5, `CA_3` sec 1; 469,546 DDLT decision rows, 8.19M demand units):

| Model | Daily Bias | Daily CRPS | Daily Disp. Ratio | Daily PIT MAE | Daily `mean` WMAPE | Daily `q0.50` WMAPE | DDLT CRPS | DDLT Disp. Ratio | DDLT PIT MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`glm_hurdle`** | **-1.30%** | **0.6178** | **1.0259** | 0.0122 | 75.64% | **68.06%** | 1.4068 | **1.3171** | 0.0369 |
| **`catboost`** *(per-horizon)* | -2.92% | 0.6190 | 1.0892 | **0.0077** | **75.52%** | 68.82% | **1.3968** | 1.4730 | **0.0248** |
| `empirical_trailing` | -7.45% | 0.6508 | 1.3004 | 0.0550 | 76.22% | 71.13% | 1.5452 | 1.7653 | 0.1202 |
| `empirical_seasonal` | -11.37% | 0.6819 | 2.1044 | 0.1618 | 77.77% | 72.18% | 1.5788 | 2.4530 | 0.2075 |

> [!NOTE]
> An unregularized base `glm` (`hurdle=False`) suffered log-link overflow on sparse `FOODS` subgroups during E3; adding default L2 ridge stabilization (`effective_reg_alpha = 1e-3`) and a collinearity guard in `models/glm.py` eliminated the instability (matching `glm_hurdle` at `67.15%` vs. `67.42%` `FOODS` WMAPE).

### E2 — 7-profile lead-time sensitivity (100-SKU multi-store, 8,400 rows/profile)

Across all 7 lead-time regimes, `glm_hurdle` achieved the #1 lowest DDLT CRPS and #1 lowest Pinball WMAPE at every service level $\tau \in \{0.50, 0.80, 0.90, 0.95, 0.99\}$:
- **Calibration under high lead-time variance (`bimodal_disrupted`)**: `glm_hurdle` reached near-uniform PIT (`PIT MAE = 0.0285`, `PIT KS = 0.0062`, upper-tail density `1.0612`) because the exact mixture of convolutions propagates bimodal delay variance $(\mathbb{E}[D])^2 \text{Var}(L)$.
- **Positive daily autocorrelation on long fixed lead times (`deterministic_long`, $L+R=8$d)**: dispersion ratio rises to `2.86` for `glm_hurdle` (`-5.03 pp` coverage gap at $\tau=0.90$, still cutting the `-11.88 pp` empirical-trailing deficit by more than half).

### E4 & E9-100sku — Forecasting model upgrades (100-SKU multi-store)

- **Global multi-horizon CatBoost vs. per-horizon `legacy_catboost`**: fit time dropped from **73.5s → 24.3s/section (3.0× faster)**, WSPL improved `0.3022 → 0.2945`, daily CRPS `0.4230 → 0.4194`, and DDLT bias `-1.54% → +0.07%`.
- **Parametric count GBTs (`CatBoostCountForecaster`)**: `catboost` global `MultiQuantile` led WSPL (`0.5092`, `11.2s/sec`), followed closely by `catboost_hurdle` NB (`0.5117`, `14.7s/sec`) and `glm_hurdle` (`0.5161`, `3.0s/sec`, best daily CRPS `0.5023` and DDLT CRPS `1.0780`). Non-hurdle `catboost_nbinom` (`0.5309`) and `catboost_poisson` (`0.5367`, daily dispersion ratio `6.0`) trailed.
- **GPU parametric count & zero-hurdle XGBoost (`XGBoostCountForecaster` & `XGBoostHurdleForecaster`, E9 100-SKU ablation on CUDA)**:
  - Plain Poisson (`xgboost_poisson`, disp. ratio `5.29`) and Hurdle-Poisson ZTP (`xgboost_hurdle_poisson`, disp. ratio `4.13`) severely under-disperse multi-unit baskets; adding held-out ZTNB2 dispersion (`xgboost_hurdle`, `1.93s/sec`) cuts daily dispersion ratio to `1.72` and achieves the best daily CRPS among all XGBoost models (`0.5148` vs. `0.5171` multi-quantile `xgboost`).
  - **SBC-routed `router_xgb_count_hurdle`** (`xgboost_nbinom` on `smooth`/`erratic` + `xgboost_hurdle` on `intermittent`/`lumpy`, `2.06s/sec`) beat every standalone XGBoost model on overall WSPL (`0.5407` vs. `0.5489` multi-quantile `xgboost`) in less than half the fit time.

---

## 5. Service-level inventory simulation: lost sales vs. backorders (E5–E7, E10)

All steady-state numbers below evaluate `CA_1`, `TX_1`, `WI_1` (**9,147 SKUs**, 2 rolling sections, **14-day warm-up + 28-day scored** = `512,232` item-days and `505,101` demand units per profile, identical shared lead-time draws).

### 5.1 Lost-sales steady-state performance (`allow_backlog = False`, E6/E7/E9) at `q = 0.95`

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

### 5.2 Backordering (`allow_backlog = True`, E10) vs. Lost-Sales (`allow_backlog = False`) Pareto Frontiers

Under backordering (`E10`), unmet demand carries forward in backlog (subtracted from inventory position `IP = on_hand + in_transit - backlog` and cleared FIFO from incoming shipments before serving new arrivals), so net inventory satisfies $I^{\text{close}}_{t+L} - B_{t+L} = S_t - D_{t, L+R}$ without lost-sales pipeline clamping. Fill rate is measured strictly as **Type-2 immediate shelf fulfillment** (`immediate_sold / total_demand`).

#### Pooled 7-profile tradeoff curve (`Type-2 Immediate Fill Rate % / Avg On-Hand`, 9,147 SKUs)

| Policy | Mode | `q = 0.80` | `q = 0.85` | `q = 0.90` | `q = 0.95` | `q = 0.99` |
|---|---|---:|---:|---:|---:|---:|
| **`kings_trailing_ceil`** | **Backlog** | 75.46% / 4.00 | 79.01% / 4.45 | 82.65% / 5.03 | 86.70% / 5.93 | 91.45% / 7.68 |
| | *Lost Sales* | *84.77% / 4.06* | *86.92% / 4.51* | *89.14% / 5.09* | *91.64% / 5.98* | *94.57% / 7.71* |
| **`fcst_kings_xgboost_round`** | **Backlog** | 77.01% / 3.89 | 80.73% / 4.34 | 84.49% / 4.92 | 88.56% / 5.83 | 93.00% / 7.59 |
| | *Lost Sales* | *85.90% / 3.99* | *88.06% / 4.43* | *90.26% / 5.01* | *92.69% / 5.89* | *95.40% / 7.64* |
| **`fcst_kings_glm_hurdle_round`** | **Backlog** | 79.76% / 4.16 | 83.19% / 4.61 | 86.58% / 5.20 | 90.15% / 6.12 | 93.90% / 7.90 |
| | *Lost Sales* | *87.31% / 4.27* | *89.31% / 4.72* | *91.33% / 5.30* | *93.51% / 6.19* | *95.90% / 7.94* |
| **`ddlt_xgb_count_hurdle_round`** | **Backlog** | 75.03% / 3.74 | 80.33% / 4.38 | 85.36% / 5.24 | 90.34% / 6.61 | 95.00% / 9.58 |
| | *Lost Sales* | *84.12% / 3.83* | *87.35% / 4.47* | *90.48% / 5.31* | *93.64% / 6.67* | *96.69% / 9.62* |
| **`ddlt_xgboost_round`** | **Backlog** | 74.80% / 3.71 | 80.23% / 4.34 | 85.47% / 5.19 | 90.59% / 6.56 | 95.25% / 9.51 |
| | *Lost Sales* | *84.33% / 3.82* | *87.57% / 4.44* | *90.77% / 5.28* | *93.94% / 6.66* | *96.89% / 9.58* |
| **`ddlt_glm_hurdle_round`** | **Backlog** | 77.93% / 4.06 | 82.79% / 4.72 | 87.24% / 5.58 | 91.59% / 6.95 | 95.63% / 9.99 |
| | *Lost Sales* | *86.00% / 4.19* | *88.91% / 4.84* | *91.64% / 5.68* | *94.40% / 7.02* | *97.06% / 10.03* |
| **`ddlt_glm_hurdle`** (`ceil`) | **Backlog** | **79.95%** / 4.30 | **84.32%** / 4.97 | **88.34%** / 5.84 | **92.24%** / 7.24 | **95.89%** / 10.39 |
| | *Lost Sales* | *87.30% / 4.42* | *89.91% / 5.08* | *92.38% / 5.93* | *94.85% / 7.31* | *97.25% / 10.43* |

#### Iso-service Pareto on-hand stock savings (%) vs. `kings_trailing_ceil` (`E10` Backorders vs. `E6/E7` Lost Sales)

| Policy | `q = 0.95` Mean (7 Profiles)<br>**Backlog** *(vs. Lost Sales)* | `q = 0.95` `bimodal_disrupted`<br>**Backlog** *(vs. Lost Sales)* | `q = 0.95` `deterministic_long`<br>**Backlog** *(vs. Lost Sales)* | `q = 0.99` `bimodal_disrupted`<br>**Backlog** | `q = 0.99` Mean (7 Profiles)<br>**Backlog** |
|---|---:|---:|---:|---:|---:|
| **`fcst_kings_glm_hurdle_round`** | **+11.47%** *(+9.51%)* | **+15.51%** *(+13.28%)* | **+9.36%** *(+7.01%)* | +17.08% | **+12.31%** |
| **`ddlt_glm_hurdle`** | **+9.25%** *(+6.95%)* | +12.73% *(+10.06%)* | +6.37% *(+3.21%)* | **+20.29%** | +11.20% |
| **`ddlt_glm_hurdle_round`** | **+9.21%** *(+6.38%)* | +11.70% *(+8.43%)* | +7.20% *(+3.78%)* | +19.40% | +10.88% |
| **`fcst_kings_xgboost_round`** | **+8.85%** *(+8.19%)* | +10.16% *(+9.40%)* | +8.24% *(+7.96%)* | +11.33% | +9.31% |
| **`fcst_kings_xgb_count_hurdle_round`** | **+8.69%** *(+7.42%)* | +9.34% *(+7.83%)* | +9.05% *(+7.68%)* | +9.80% | +8.67% |
| **`ddlt_xgboost_round`** | **+8.58%** *(+7.22%)* | +10.35% *(+8.57%)* | +7.58% *(+5.93%)* | +17.32% | +8.41% |
| **`ddlt_xgboost`** | **+8.45%** *(+7.21%)* | +10.96% *(+9.33%)* | +6.77% *(+5.59%)* | +17.73% | +9.05% |
| **`ddlt_xgb_count_hurdle`** | **+7.67%** *(+5.70%)* | +8.20% *(+5.63%)* | +7.85% *(+5.15%)* | +13.56% | +7.32% |
| **`ddlt_xgb_count_hurdle_round`** | **+6.78%** *(+4.46%)* | +7.23% *(+4.53%)* | +7.72% *(+4.23%)* | +12.60% | +5.43% |

- **Effect of removing lost-sales pipeline clamping**: Under lost sales, stockout episodes reset without draining subsequent shipments, compressing the realized fill-rate gap at `q = 0.95` to `+3.21 pp` (`91.64%` King's vs. `94.85%` `ddlt_glm_hurdle`). Under backorders, the gap widens to **`+5.54 pp`** (`86.70%` vs. `92.24%`, and **`+7.32 pp`** on `HOBBIES | bimodal_disrupted`), lifting DDLT Pareto savings by `+1.3` to `+3.1 pp` and ordering `ddlt_glm_hurdle` (`+9.25%`) ahead of `ddlt_xgboost_round` (`+8.58%`) in alignment with CRPS.
- **Moderate vs. upper-tail service regimes**: At moderate fill rates (`85%–91%`) and unimodal lead times, Hybrid Forecast + Rounded King's (`fcst_kings_*_round`) matches or edges out full DDLT on iso-service on-hand stock, whereas above `~93%–94%` fill rate (or under `bimodal_disrupted` at `q = 0.99`), Gaussian safety stock hits a ceiling while full DDLT reaches `95%–96%` fill rate and saves up to `17.3%–20.3%` on-hand stock.

---

## 6. Multi-product newsvendor operational cost benchmark (E8, E9 & E11)

Executed **8,400 multi-product newsvendor portfolio simulations per holding-horizon regime** (6 store-sections × 7 lead-time profiles × 5 economic scenarios × 4 budget regimes × 10 policies = 4.30B simulated item-day steps per sweep) using `PackedDDLTBundle` (~17 ms per 3,049-SKU 42-day simulation, `allow_backlog = False`).

All four learned forecasters (`glm_hurdle`, `xgboost_mean`, `xgboost_quantile`, and SBC-routed `xgb_count_hurdle`) achieved comparable aggregate point accuracy (`-0.98%` to `-1.77%` pooled bias; `34.37%`–`34.91%` 14-day sum WMAPE; `74.97%`–`76.01%` daily WMAPE). While SKU-level point predictions are not held experimentally identical across model families, this aggregate parity indicates that downstream cost differences are driven largely by distributional shape, decision-horizon alignment, integer discretization, and lead-time propagation.

### 6.1 Primary benchmark (`E11`): Exposure-horizon holding alignment ($C_o = h_i(\mathbb{E}[L_i] + R)$) vs. review-horizon baseline (`E8/E9`, $C_o = h_i R$)

In lost-sales replenishment (`allow_backlog = False`), underage cost $C_{u,i} = (p_{i,t} - c_i) + b_i$ is a **one-time** lost-margin + walk-away charge per unfulfilled unit, whereas holding cost $h_i$ is charged **every period**. In the DDLT newsvendor surrogate, $\mathbb{E}[(D_i - S_i)^+]$ sums excess demand across the entire $(\mathbb{E}[L_i] + R)$-period protection window, during which a marginal unit of base-stock can prevent at most one lost sale while incurring daily holding charges across non-stockout periods. Scaling the newsvendor's carry-over overage cost from $h_i R$ (`E8/E9`, `holding_horizon="review"`) to **$h_i(\mathbb{E}[L_i] + R)$** (`E11`, `holding_horizon="exposure"`, Huh et al., 2009)—while charging the **exact same physical daily `unit_holding_cost` $h_i$ and underage cost $C_{u,i}$** in the simulator—transforms the 140-cell leaderboard:

| Rank (`E11`) | Policy | Forecaster + Decision Rule | Fit+Pred / sec | **`E11` Summed Cost ($h(\mathbb{E}[L]+R)$)** | **Vs. `kings_ceil`** | **`E11` Cells Won (`/140`)** | **`E11` Unconstr. Cost (`35` cells)** | *`E8/E9` Cost ($h \cdot R$)* | *`E8/E9` Rank (`Wins`)* |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`nv_ddlt_glm_hurdle_round`** | CPU `GLMForecaster(hurdle=True)` + DDLT (`round`) | 35.8s | **\$41,807,042** | **−5.62%** | **66 (47.1%)** | \$9,890,633 | *\$45,540,874* | *#8 (23)* |
| **2** | **`nv_ddlt_glm_hurdle`** | CPU `GLMForecaster(hurdle=True)` + DDLT (`ceil`) | 35.8s | **\$42,097,968** | **−4.97%** | **12 (8.6%)** | \$9,962,306 | *\$46,460,913* | *#9 (0)* |
| **3** | **`nv_ddlt_xgb_count_hurdle`** | SBC-Routed GPU `XGBCount(NB2)` + `XGBHurdle(ZTNB2)` + DDLT (`ceil`) | 41.4s | **\$42,207,032** | **−4.72%** | **21 (15.0%)** | **\$9,726,074 (#1)** | *\$44,400,856* | *#4 (4)* |
| **4** | **`nv_ddlt_xgboost_round`** | GPU `XGBoostQuantile(multi_output_tree)` + DDLT (`round`) | 49.0s | **\$42,230,110** | **−4.67%** | **14 (10.0%)** | \$9,779,363 | *\$44,273,250* | *#3 (20)* |
| **5** | **`nv_ddlt_xgb_count_hurdle_round`** | SBC-Routed GPU `XGBCount(NB2)` + `XGBHurdle(ZTNB2)` + DDLT (`round`) | 41.4s | **\$42,351,803** | **−4.39%** | **15 (10.7%)** | \$9,815,723 | *\$43,838,560* | *#1 (46)* |
| **6** | **`nv_ddlt_xgboost`** | GPU `XGBoostQuantile(multi_output_tree)` + DDLT (`ceil`) | 49.0s | **\$42,368,247** | **−4.36%** | **4 (2.9%)** | \$9,776,550 | *\$45,169,006* | *#6 (1)* |
| *7* | `nv_xgb_mean_kings_round` | GPU `XGBoostMean(count:poisson)` + King's SS (`round`) | **7.1s** | \$42,767,360 | −3.46% | 8 (5.7%) | \$9,903,746 | *\$44,199,550* | *#2 (30)* |
| *8* | `nv_kings_round` | Trailing 56d King's Formula (`round`) | <0.1s | \$43,834,807 | −1.05% | **0 (0.0%)** | \$10,170,338 | *\$44,720,018* | *#5 (16)* |
| *9* | `nv_kings_ceil` | Trailing 56d King's Formula (`ceil`, baseline) | <0.1s | \$44,298,592 | 0.00% | 0 (0.0%) | \$10,255,650 | *\$45,502,511* | *#7 (0)* |
| *10* | `nv_xgb_mean_kings_ceil` | GPU `XGBoostMean(count:poisson)` + King's SS (`ceil`) | 7.1s | \$49,873,686 | +12.59% | 0 (0.0%) | \$11,244,300 | *\$50,039,504* | *#10 (0)* |

### 6.2 Pooled 7-lead-time-profile mean operational cost (\$) by scenario × budget (`E11`, $h_i(\mathbb{E}[L_i] + R)$, 9,147 SKUs)

*Lower is better (`Holding Cost + Underage Cost`); every \$1 saved adds \$1 directly to `total_accrual_profit`.*

| Scenario | Budget ($\beta$) | `nv_kings_ceil` | `nv_kings_round` | `nv_xgb_mean_kings_round` | `nv_ddlt_glm_hurdle_round` | `nv_ddlt_xgboost_round` | `nv_ddlt_xgb_count_hurdle` | `nv_ddlt_xgb_count_hurdle_round` | Winning Policy & Saving vs. `nv_kings_ceil` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`retail_realistic`** | `unconstrained` | \$326,845 | \$325,844 | \$315,095 | \$318,953 | \$316,800 | **\$312,933** | \$317,034 | `nv_ddlt_xgb_count_hurdle` (**−4.26%**) |
| | `0.95` | \$339,025 | \$336,163 | \$327,930 | **\$324,911** | \$326,123 | \$325,058 | \$325,958 | `nv_ddlt_glm_hurdle_round` (**−4.16%**) |
| | `0.80` | \$364,340 | \$359,561 | \$351,035 | **\$341,206** | \$348,157 | \$348,094 | \$348,037 | `nv_ddlt_glm_hurdle_round` (**−6.35%**) |
| | `0.65` | \$406,049 | \$399,476 | \$389,992 | **\$374,609** | \$386,790 | \$388,109 | \$387,784 | `nv_ddlt_glm_hurdle_round` (**−7.74%**) |
| **`high_contrast_portfolio`** | `unconstrained` | \$248,986 | \$247,515 | \$238,861 | \$233,024 | **\$229,557** | \$231,197 | \$232,482 | `nv_ddlt_xgboost_round` (**−7.80%**) |
| | `0.95` | \$251,695 | \$251,841 | \$243,091 | \$235,324 | **\$234,483** | \$236,575 | \$237,116 | `nv_ddlt_xgboost_round` (**−6.84%**) |
| | `0.80` | \$260,447 | \$262,729 | \$251,178 | **\$242,820** | \$246,359 | \$247,389 | \$249,127 | `nv_ddlt_glm_hurdle_round` (**−6.77%**) |
| | `0.65` | \$279,976 | \$282,717 | \$268,522 | **\$260,092** | \$268,079 | \$267,271 | \$270,366 | `nv_ddlt_glm_hurdle_round` (**−7.10%**) |
| **`service_critical_high_penalty`** | `unconstrained` | \$232,604 | \$238,776 | **\$220,198** | \$222,316 | \$221,511 | \$220,756 | \$224,974 | `nv_xgb_mean_kings_round` (**−5.33%**) |
| | `0.95` | \$253,253 | \$252,920 | \$237,396 | **\$230,913** | \$237,683 | \$237,965 | \$239,672 | `nv_ddlt_glm_hurdle_round` (**−8.82%**) |
| | `0.80` | \$294,940 | \$293,231 | \$275,919 | **\$260,262** | \$275,087 | \$275,178 | \$275,847 | `nv_ddlt_glm_hurdle_round` (**−11.76%**) |
| | `0.65` | \$361,546 | \$358,144 | \$339,168 | **\$315,906** | \$337,646 | \$338,792 | \$338,432 | `nv_ddlt_glm_hurdle_round` (**−12.62%**) |
| **`perishable_high_holding`** | `unconstrained` | \$334,199 | \$321,937 | \$328,649 | \$323,644 | \$315,996 | \$315,230 | **\$315,067** | `nv_ddlt_xgb_count_hurdle_round` (**−5.72%**) |
| | `0.95` | \$328,432 | \$321,144 | \$326,981 | \$323,789 | \$317,158 | \$316,712 | **\$316,665** | `nv_ddlt_xgb_count_hurdle_round` (**−3.58%**) |
| | `0.80` | \$332,065 | \$323,925 | \$329,291 | \$324,352 | \$320,650 | \$320,605 | **\$320,554** | `nv_ddlt_xgb_count_hurdle_round` (**−3.47%**) |
| | `0.65` | \$343,859 | \$334,405 | \$338,708 | \$330,196 | **\$329,732** | \$330,458 | \$330,332 | `nv_ddlt_xgboost_round` (**−4.11%**) |
| **`homogeneous_control`** | `unconstrained` | \$322,459 | \$318,833 | \$312,018 | \$315,011 | \$313,188 | **\$309,323** | \$312,689 | `nv_ddlt_xgb_count_hurdle` (**−4.07%**) |
| | `0.95` | \$328,494 | \$324,888 | \$319,768 | \$318,255 | \$318,281 | **\$316,847** | \$317,813 | `nv_ddlt_xgb_count_hurdle` (**−3.55%**) |
| | `0.80` | \$345,655 | \$340,056 | \$334,558 | **\$327,413** | \$331,318 | \$331,669 | \$331,428 | `nv_ddlt_glm_hurdle_round` (**−5.28%**) |
| | `0.65` | \$373,499 | \$368,011 | \$361,266 | **\$349,439** | \$358,275 | \$359,415 | \$358,882 | `nv_ddlt_glm_hurdle_round` (**−6.44%**) |

### 6.3 Empirical observations & mechanistic interpretations from E8, E9 & E11

1. **Resolution of the forecast-to-decision anomaly (`E8/E9` vs. `E11`)**:
   - Under `holding_horizon="review"` ($C_o = h_i R$, `E8/E9`), `nv_ddlt_glm_hurdle_round` ranked `#8` (`$45.54M`), behind `nv_kings_round` (`$44.72M`) and `nv_xgb_mean_kings_round` (`$44.20M`), and imposing an `80%` budget cap ($\beta = 0.80$) *reduced* cost by `10%–18%` on long lead times.
   - Because $h_i R$ under-weighted holding cost by $(\mathbb{E}[L_i] + R)/R$ (up to `8×` at $L=7, R=1$), unconstrained policies targeted inflated `0.90–0.98` fractiles, penalizing whichever model estimated the fattest right tail (`glm_hurdle`), while budget shadow prices $k > 0$ acted as ad-hoc shrinkage.
   - Once `holding_horizon="exposure"` ($C_o = h_i(\mathbb{E}[L_i] + R)$, `E11`) aligns the holding horizon with the protection window, **unconstrained cost drops by \$2.3M–\$3.4M**, realized cost increases monotonically as budgets tighten ($\beta = \infty < 0.95 < 0.80 < 0.65$), **all 6 DDLT policies take Ranks #1–#6**, and **`nv_ddlt_glm_hurdle_round` rises to #1 overall (`$41.81M`, `66/140` wins)**.
2. **Complementary strengths across DDLT model families in `E11`**:
   - **Unconstrained & high-holding regimes**: `nv_ddlt_xgb_count_hurdle` / `_round` (`#1` unconstrained cost at `$9.73M`, `36/140` total wins across `ceil` + `round`) and `nv_ddlt_xgboost_round` (`14/140` wins) excel when shadow price $k = 0$ or holding costs are steep (`perishable_high_holding`, unconstrained `retail_realistic`, `high_contrast_portfolio`), plausibly because tree-based covariates capture promotional/calendar spikes while explicit zero-hurdle probabilities avoid over-stocking intermittent SKUs at lower critical fractiles (`0.38–0.80`).
   - **Capital-rationed regimes ($\beta \in \{0.95, 0.80, 0.65\}$)**: `nv_ddlt_glm_hurdle_round` (`66/140` wins) leads across binding budgets, plausibly because smooth parametric ZTP/ZTNB2 CDFs rank cross-SKU marginal shortage risk per dollar cleanly under positive shadow prices $k > 0$.
3. **Integer discretization (`round` vs. `ceil`) on log-link point forecasters**: Across both `E8` and `E11`, `nv_xgb_mean_kings_ceil` (`$49.87M`) incurs **+\$7.1M** higher pooled cost than `nv_xgb_mean_kings_round` (`$42.77M`) because `count:poisson` predicts small positive means ($\sim 0.03$) on zero-history SKUs where $\sigma_{\text{King}} = 0$, locking inactive SKUs at `ceil(0.03) = 1` unit and inflating shadow prices $k$.
4. **Multi-resource optimization solver efficiency**: Beyond single-budget bisection (`~17 ms` per 3,049-SKU 42-day panel), the Moreau-Yosida $\eta$-smoothed Numba Lagrangian coordinate binary-search solver (`method="oda"` in [`solve_constrained_newsvendor`](../src/opti_stock/inventory/newsvendor.py), documented in [Multi-Constraint Newsvendor Optimization](theory/constrained-newsvendor.md)) matched zero-SOS2 HiGHS MILP (`method="highs"`) objective values within `< 0.3%–1.5%` (with certified weak-duality bounds) while executing **26–32× faster** in 1,000-SKU multi-resource benchmarks (with and without shelf-life perishability).

---

## 7. Complete reproduction guide

### Step 0 — Environment & M5 data prep (one-time)

```bash
pip install -e ".[all,dev]"                            # core + models, M5, FFT & SvgFlow reporting
python scripts/process_m5_dataset.py --download        # downloads & partitions M5
python scripts/generate_m5_economic_scenarios.py --stores CA_1 TX_1 WI_1 --train-end-day 1913
```

### Fast 100-SKU smoke reproductions (~1–3 minutes each)

```bash
# E1/E2: 100-SKU forecasting + 7-profile DDLT calibration
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --lead-time-profiles all \
  --output-dir data/output/experiments_lead_time --resume

# E4: Regime routers & CatBoost count GBTs
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --models all_with_routers \
  --output-dir data/output/experiments_router_100sku
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 \
  --models glm_hurdle catboost catboost_poisson catboost_nbinom catboost_hurdle catboost_hurdle_poisson \
  --output-dir data/output/experiments_cb_count_100sku

# E9 (100-SKU ablation): GPU XGBoost count, hurdle, Tweedie, and SBC-routed count+hurdle
python scripts/run_m5_experiments.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --downsample-zeros-frac 0.2 --xgboost-device auto \
  --models glm_hurdle xgboost xgboost_poisson xgboost_nbinom xgboost_tweedie_nbinom \
           xgboost_hurdle_poisson xgboost_hurdle xgboost_hurdle_tweedie router_xgb_count_hurdle \
  --lead-time-profiles short_concentrated bimodal_disrupted \
  --output-dir data/output/experiments_xgb_count_100sku

# E6/E7/E10: 100-SKU steady-state King's vs. DDLT (lost sales or --allow-backlog)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models glm_hurdle catboost xgboost xgb_count_hurdle --catboost-task-type CPU --xgboost-device auto \
  --output-dir data/output/experiments_inventory_policies_100sku_warmup14_xgb --resume

# E11: 100-SKU exposure-aligned multi-product newsvendor cost (~45s on GPU)
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 --sample-skus 100 --sample-seed 42 \
  --max-sections 1 --lead-time-profiles all --scenarios all --models all \
  --holding-horizon exposure --xgboost-device auto \
  --output-dir data/output/experiments_newsvendor_cost_100sku
```

### Full-SKU reproductions (9,147 SKUs across `CA_1`, `TX_1`, `WI_1`)

All runners support `--resume` to checkpoint each completed `(store, section)` on disk. For cloud/Colab execution of E3 and E6, see [`notebooks/m5_full_benchmark_colab.ipynb`](../notebooks/m5_full_benchmark_colab.ipynb).

```bash
# E3: Full-SKU 11-section forecasting & PIT calibration (use High-RAM / Colab for 11 sections)
python scripts/run_m5_experiments.py --stores CA_1 CA_2 CA_3 --models all \
  --train-days 365 --test-days 14 --step-days 365 --horizon 14 \
  --output-dir data/output/experiments_full_skus --resume

# E6 + E7 + E9: Full 9,147-SKU 14-day warm-up lost-sales Pareto simulation (allow_backlog=False)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --models glm_hurdle catboost --lead-time-profiles all --warmup-days 14 --test-days 28 \
  --catboost-task-type GPU --resume --output-dir data/output/experiments_inventory_policies_warmup14
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models xgboost --xgboost-device cuda \
  --merge-from-dir data/output/experiments_inventory_policies_warmup14 \
  --output-dir data/output/experiments_inventory_policies_warmup14_xgb --resume
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models xgb_count_hurdle --xgboost-device cuda --skip-kings \
  --merge-from-dir data/output/experiments_inventory_policies_warmup14_xgb \
  --output-dir data/output/experiments_inventory_policies_warmup14_xgb_router --resume

# E10: Full 9,147-SKU 14-day warm-up backordering Pareto simulation (allow_backlog=True)
python scripts/run_kings_vs_ddlt_experiment.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all \
  --models glm_hurdle xgboost xgb_count_hurdle --xgboost-device cuda --allow-backlog --resume \
  --output-dir data/output/experiments_inventory_policies_warmup14_backlog

# E11 (Primary): Full 9,147-SKU exposure-horizon (h * (E[L] + R)) multi-product newsvendor cost (~21 min on RTX 4060 Ti)
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all --scenarios all \
  --models all --holding-horizon exposure --xgboost-device cuda --max-worker-ram-gb 10.0 --resume \
  --output-dir data/output/experiments_newsvendor_cost_exposure_h

# E8 + E9 (Diagnostic baseline): Review-horizon (h * R) multi-product newsvendor cost
python scripts/run_newsvendor_cost_simulation.py --stores CA_1 TX_1 WI_1 \
  --max-sections 2 --warmup-days 14 --test-days 28 --lead-time-profiles all --scenarios all \
  --models all --holding-horizon review --xgboost-device cuda --max-worker-ram-gb 10.0 --resume \
  --output-dir data/output/experiments_newsvendor_cost_xgb_router

# Regenerate consolidated & per-experiment SvgFlow interactive HTML reports and 16:9 slide decks
python scripts/build_m5_report.py --all-dirs
```

### Reproducibility notes & caveats

- **Determinism**: all experiments fix `sample_seed=42`, `econ_seed=42`, and `random_seed=42`; simulations inject shared pre-sampled lead-time matrices (`Common Random Numbers`) across policies.
- **GPU vs. CPU CatBoost**: `--catboost-task-type GPU` trains `GPUQuantileEnsemble` (13 independent boosters), whereas `CPU` trains 1 joint `MultiQuantile` booster; expect minor numeric differences between the two.
- **Windows RAM cap**: `run_newsvendor_cost_simulation.py` isolates each `(store, section)` in a subprocess with a Win32 Job Object hard limit (`--max-worker-ram-gb`, default `6.0`; pass `10.0` for full 3,049-SKU sections).

---

## 8. Known limitations & experimental assumptions

1. **Differences in evaluation populations across experiment stages**: Full-SKU forecasting calibration (`E3`, 11 annual sections across `CA_1, CA_2, CA_3`), 100-SKU model/lead-time ablations (`E1, E2, E4, E9-100sku`), and full-SKU multi-period inventory and newsvendor simulations (`E6–E11`, 2 annual sections across `CA_1, TX_1, WI_1`, 9,147 SKUs) share rolling-origin conventions (`horizon = 14`, `cycle_time = 1`) but are not evaluated over identical store-section samples.
2. **Comparable rather than experimentally fixed point forecasts**: Although the learned forecasters in `E8–E11` achieved similar aggregate bias (`-0.98%` to `-1.77%`) and 14-day WMAPE (`34.37%`–`34.91%`), item-day conditional means were produced organically by each model rather than forced equal via mean-matching.
3. **Synthetic lead times, unit economics, and budgets**: While demand trajectories, calendars, and selling prices come from the M5 Walmart dataset, the 7 supplier lead-time distributions, 5 SKU unit-economics scenarios, and 4 store budget caps are synthetic experimental constructs (see [Synthetic Retail Economics](theory/synthetic-economics.md)).
4. **Conditional cross-day independence in DDLT convolution**: `DDLTCalculator` convolves per-horizon predictive PMFs assuming conditionally independent daily forecast errors across horizons $t, \dots, t + \ell$. Unmodeled positive cross-day error covariance likely contributes to convolved under-dispersion on long fixed lead times (`deterministic_long` dispersion ratio `2.2–2.9` in `E2`).
5. **Second-order multi-period approximations**: Even with exposure-horizon holding alignment $C_o = h_i(\mathbb{E}[L_i] + R)$ (`E11`), offline matrix newsvendor sweeps do not impose day-by-day irreversibility floors $S_{i,t} \ge \text{IP}_{i,t}$ during promotional cliffs, and i.i.d. daily lead-time draws permit order crossing when $\text{Var}(L) > 0$.
6. **Uncensored demand assumption on M5**: M5 records observed unit sales without store inventory or stockout indicators. Although `DiscreteTimeSeries` supports right-censored EM out-of-stock de-censoring when stockout flags are available, all M5 experiments treat recorded zeros as uncensored demand.

---

## 9. Conclusion

OptiStock was developed as an experimental framework for investigating how probabilistic demand forecasting, stochastic lead-time propagation, mathematical optimization, and replenishment policy design interact to determine operational inventory performance.

Extensive rolling-origin experiments across 9,147 SKUs of the M5 retail dataset establish five main findings:

- **Computationally inexpensive statistical models remain highly competitive**: Zero-hurdle generalized linear models match gradient-boosted trees within `< 0.7%` on daily and convolved DDLT CRPS at 15–25× lower CPU compute cost, and achieve the lowest pooled operational cost (`66 / 140` regime cells won) under exposure-aligned newsvendor replenishment.
- **Explicit discrete DDLT propagation delivers consistent gains when paired with an aligned decision model**: Across 140 exposure-aligned lost-sales newsvendor regimes (`E11`), all six exact DDLT policies outperform hybrid forecast-King's and pure Gaussian King's baselines (`132 / 140` cells won), while cutting lost sales by `39%–40%` (`E6/E7`) and saving up to `20.3%` iso-service on-hand stock under backordering on disrupted lead times (`E10`). At moderate service targets (`85%–91%` fill rate) and regular lead times, however, hybrid ML point forecasts paired with rounded Gaussian safety stock remain strong, low-cost baselines.
- **Forecast-to-decision alignment (co-design) is critical**: Improvements in probabilistic calibration (CRPS, PIT, WSPL) translate into lower realized operational costs only when the downstream optimization objective reflects multi-period replenishment physics. Mis-specifying the lost-sales holding horizon as $h_i R$ instead of $h_i(\mathbb{E}[L_i] + R)$ (`E8/E9` vs. `E11`) inflated unconstrained stock, induced an artificial preference for budget rationing, and inverted model rankings (`#1` $\leftrightarrow$ `#8`, a \$3.73M swing on `nv_ddlt_glm_hurdle_round`).
- **Discretization and operational mechanics have first-order economic impact**: Nearest-integer vs. ceiling rounding (`+$7.1M` shadow-price distortion on `nv_xgb_mean_kings_ceil`), simulation warm-up burn-in, and lost-sales clamping vs. backorder carryover materially shift realized performance—often by more than switching between GLM and GBDT architectures.
- **Exploiting separable convex structure accelerates multi-resource decisions**: The Moreau-Yosida $\eta$-smoothed Numba Lagrangian coordinate binary-search solver (`method="oda"`) matches zero-SOS2 HiGHS MILP (`method="highs"`) objective values within `< 0.3%–1.5%` with certified duality bounds while running 26–32× faster on 1,000-SKU multi-resource benchmarks.

Overall, forecasting models should not be evaluated independently of the inventory control policies in which they operate. Within the exposure-aligned regimes even among exact DDLT policies, no single forecaster wins universally: SBC-routed GPU count-hurdle (`xgb_count_hurdle`) and multi-quantile XGBoost lead unconstrained and high-holding perishable portfolios, whereas parametric zero-hurdle GLMs lead under binding working-capital budgets and high shortage penalties.

OptiStock preserves a modular, reproducible computational framework for studying these trade-offs empirically. Potential extensions—including cross-period demand covariance in convolution, end-to-end decision-focused learning, and multi-period lost-sales dynamic programming—remain outside the scope of this project.
