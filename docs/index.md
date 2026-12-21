# OptiStock Documentation

Welcome to the **OptiStock** documentation. OptiStock connects probabilistic demand forecasting, exact discrete lead-time demand (DDLT) propagation, target-inventory optimization, and multi-period simulation in one Python library (`import opti_stock`).

---

## Start here

| Page | Purpose |
|---|---|
| [Getting Started](getting-started.md) | Installation, optional extras & GPU setup, 20-line first run, troubleshooting |
| [Core Concepts](concepts.md) | End-to-end pipeline, data contracts, horizons, distributions, SBC regimes, glossary |
| [Tutorials Index](tutorials/README.md) | 12 hands-on tutorials with curated learning paths |
| [Experiments Summary & Conclusion](EXPERIMENTS.md) | Consolidated M5 benchmark results (E1–E9), reproduction commands, limitations, and project conclusion |

---

## Tutorials

1. [01 — 5-Minute Quickstart](tutorials/01-quickstart.md)
2. [02 — Forecasting Your Own Sales Data](tutorials/02-your-own-data.md)
3. [03 — Feature Engineering & Calendars](tutorials/03-feature-engineering.md)
4. [04 — Comparing Forecasting Models](tutorials/04-models.md)
5. [05 — Save, Load & Production Mode](tutorials/05-save-load-production.md)
6. [06 — Lead-Time Demand (DDLT)](tutorials/06-lead-time-demand.md)
7. [07 — Inventory Policies & Simulation](tutorials/07-inventory-simulation.md)
8. [08 — Unit Economics & Multi-Product Newsvendor](tutorials/08-economics-newsvendor.md)
9. [09 — Evaluation & Calibration](tutorials/09-evaluation.md)
10. [10 — Discrete Distribution Algebra](tutorials/10-distribution-algebra.md)
11. [11 — Non-Daily Time Granularities](tutorials/11-time-granularity.md)
12. [12 — M5 Retail Benchmark End to End](tutorials/12-m5-end-to-end.md)

---

## Guides

| Guide | Covers |
|---|---|
| [Architecture & Codebase Guide](guides/architecture.md) | Repository layout, four-layer design, module map, extension points, test suite |
| [Feature Engineering Guide](guides/feature-engineering.md) | Built-in features, Gregorian/Hindu/Event calendars, `CalendarDimension`, all 6 feature blocks |
| [Models Guide](guides/models.md) | Comparison matrix and parameter reference for all 8 forecasters + `load_forecaster` |
| [Evaluation & Calibration Guide](guides/evaluation.md) | WMAPE, pinball, CRPS, WSPL, non-randomized discrete PIT, DDLT calibration, rolling sections |
| [Inventory & Decision Layer Guide](guides/inventory.md) | DDLT API, target policies (`quantile`, `kings`, `forecast_kings`, `newsvendor`), simulator & KPIs |
| [Performance & Numerical Engineering](guides/performance.md) | Numba kernels, direct vs. radix-2 FFT, tail lumping, `DenseHistory`, GPU & memory tips |
| [CLI Scripts & Data Reference](guides/scripts.md) | Exhaustive flags, outputs, and examples for all 6 `scripts/*.py` + Colab notebook |

---

## Theory

| Document | Covers |
|---|---|
| [Inventory Math](theory/inventory-math.md) | DDLT mixture-of-convolutions, periodic-review physics, King's formula, Lagrangian newsvendor, accrual cost |
| [Multi-Constraint Newsvendor Optimization](theory/constrained-newsvendor.md) | General $A x \le b$ + case-pack + shelf-life newsvendor: discrete-CDF ODA binary search, zero-SOS2 LP/MILP, multi-constraint King's |
| [Synthetic Retail Economics](theory/synthetic-economics.md) | Hierarchical unit-economics generative model, 5 scenarios × 4 budgets, realized M5 diagnostics |
| [Research Note: `glmtree` (GLM Trees via SEM)](theory/glmtree.md) | Mathematical foundations of Stochastic-EM GLM trees and zero-hurdle extension (not yet implemented in Python) |
| [Theory Slides (PDF)](slides/prob_forecasting_main.pdf) | LaTeX/Beamer presentation of probabilistic forecasting and inventory theory |
