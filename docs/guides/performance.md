# Performance & Numerical Engineering Guide

How OptiStock keeps discrete distribution algebra, multi-horizon GBDT training, newsvendor optimization, and inventory simulation fast and numerically accurate at retail scale.

## Contents

- [Numba kernels and JIT caching](#numba-kernels-and-jit-caching)
- [Convolution: direct vs. radix-2 FFT](#convolution-direct-vs-radix-2-fft)
- [Support truncation and very high service levels](#support-truncation-and-very-high-service-levels)
- [Adaptive quantile lookup and prefix CDFs](#adaptive-quantile-lookup-and-prefix-cdfs)
- [Log-space count PMFs and quantile-to-PMF inversion](#log-space-count-pmfs-and-quantile-to-pmf-inversion)
- [O(1) panel indexing with DenseHistory](#o1-panel-indexing-with-densehistory)
- [GPU training (XGBoost and CatBoost)](#gpu-training-xgboost-and-catboost)
- [Memory tips for large panels](#memory-tips-for-large-panels)

---

## Numba kernels and JIT caching

The numerically heavy routines in [`ddlt.py`](../../src/probabilistic_modeling/ddlt.py), [`inventory/newsvendor.py`](../../src/probabilistic_modeling/inventory/newsvendor.py), [`inventory/simulation.py`](../../src/probabilistic_modeling/inventory/simulation.py), and [`evaluation/`](../../src/probabilistic_modeling/evaluation/) are compiled with Numba (`@njit(cache=True)`).

| Technique | Module | Effect |
|---|---|---|
| Fused random-sum kernel accumulating directly into one output vector | `ddlt.py` | Eliminates intermediate 2D matrices |
| Log-space Poisson / NB2 / hurdle PMF kernels feeding DDLT directly | `ddlt.py` | ~20× faster than per-day SciPy objects |
| Adaptive direct vs. radix-2 FFT convolution (2-in-1 real packing) | `ddlt.py` | 12×–49× speedup on 10k–25k-bin supports |
| Optional `rocket-fft` integration (`pip install -e ".[fft]"`) | `ddlt.py` | Uses NumPy FFT inside Numba when installed |
| Negligible tail trimming (`_trim_pmf_numba`) | `ddlt.py` | Keeps intermediate supports compact |
| $O(1)$-memory scalar quantile scan + adaptive CDF binary search | `ddlt.py` | Up to ~70× faster on multi-quantile queries |
| Packed DDLT CSR layout + Numba Lagrangian bisection | `inventory/newsvendor.py` | Solves 3,049-SKU daily budgeted newsvendor in milliseconds |
| `prange` parallel loops over items and Monte Carlo runs | `inventory/simulation.py`, `ddlt.py` | Scales linearly across CPU cores |

> [!TIP]
> The first call to any Numba kernel compiles it and writes the binary to Numba's on-disk cache. Subsequent runs in new Python processes reuse the cache immediately.

---

## Convolution: direct vs. radix-2 FFT

When convolving two discrete PMFs $a$ (length $n$) and $b$ (length $m$), [`_convolve_1d_numba`](../../src/probabilistic_modeling/ddlt.py) switches automatically based on the work estimate $n \cdot m$:

- **Small supports ($n \cdot m \le 4096$)**: runs `_direct_convolve_1d_numba`, a cache-friendly $O(n \cdot m)$ loop that skips zero entries (`if ai == 0.0: continue`) with no FFT buffer allocations.
- **Large supports ($n \cdot m > 4096$)**: runs `_fft_convolve_radix2_numba` in $O(N \log N)$ where $N = 2^{\lceil \log_2(n + m - 1) \rceil}$.

### 2-in-1 real-signal complex packing

Because both PMFs $a$ and $b$ are real-valued, OptiStock packs them into a single complex array $z[k] = a[k] + i\,b[k]$. Using Hermitian conjugate symmetry of real DFTs ($A[-k \bmod N] = A^*[k]$), the pointwise spectral product $C[k] = A[k]B[k]$ is recovered directly from $Z = \text{DFT}(z)$:

$$C[k] = -\frac{i}{4}\left(Z[k]^2 - \left(Z^*[-k \bmod N]\right)^2\right)$$

This cuts the convolution from **3 FFT passes to 2** (one forward FFT + one inverse FFT, ~33% faster). Tiny negative roundoff ($\sim -10^{-16}$) is clamped to $0$ and mass is rescaled to $\sum a \cdot \sum b$.

---

## Support truncation and very high service levels

Infinite-support count distributions (Poisson, NB2) are represented on a finite integer grid $\{0, 1, \dots, K\}$ where $\mathbb{P}(X > K) \le \text{tol}$ (default `tol = 1e-4`).

### Tail lumping (not renormalization)

Instead of dividing every probability by $1 - \varepsilon$ (which would inflate every interior CDF value and compound across $m$ convolutions as $(1 - \varepsilon)^{-m}$), OptiStock **lumps** the truncated upper-tail mass $\varepsilon = \mathbb{P}(X > K)$ into the final bin $K$:

- Every interior CDF value $F(x)$ for $x < K$ remains **exact**.
- Each `DiscreteDistribution` tracks its cumulative upper-tail truncation bound `truncation_tol` across `+` and `random_sum`.
- If you later query `dist.quantile(alpha)` where $1 - \alpha \le \text{truncation\_tol}$ and the quantile lands on the last bin $K$, OptiStock emits a [`TruncatedSupportWarning`](../../src/probabilistic_modeling/distributions/discrete.py).

### Guarding high service levels (99.9%+ / high-margin newsvendor)

When solving high-margin newsvendor problems or targeting very high service levels $\alpha_{\max}$, use [`support_tol_for_service_level(max_service_level, n_terms)`](../../src/probabilistic_modeling/ddlt.py):

$$\text{tol}_{\text{daily}} = \min\!\left(\text{base\_tol},\; \frac{1 - \alpha_{\max}}{10 \cdot m}\right)$$

so the combined upper-tail mass across $m$ convolutions stays an order of magnitude below $1 - \alpha_{\max}$.

- `DDLTCalculator` applies this automatically from the `service_level` column (target mode) or from `max_service_level=` (distribution mode, also accepted by `compute_lead_time_demand` and `forecaster.compute_ddlt`).
- Single parametric distributions accept `DiscreteDistribution.from_parametric(..., max_service_level=0.9999)`.

---

## Adaptive quantile lookup and prefix CDFs

- **Single query (`_pmf_quantile_scalar_numba`)**: scans `cum += pmf[i]` in a scalar register with $O(1)$ memory and exits as soon as `cum >= alpha - 1e-12`.
- **Many queries (`_pmf_quantiles_numba`)**: when querying $m \ge 8$ quantiles on a support of length $n \ge 64$, builds a running-max monotone CDF once in $O(n)$ (`_pmf_to_cdf_numba`) and binary-searches each level in $O(\log n)$.
- **Running-max monotone CDFs**: protects against IEEE-754 sum overshoot (`1.0000000000000002`) without snapping genuinely defective PMFs ($\sum p < 1 - 10^{-9}$) to $1.0$.
- **Prefix convolution CDFs (`_build_prefix_cdfs_numba`)**: precomputes $k$-fold self-convolutions of historical fallback distributions when a lead time exceeds the forecast horizon $H$.

---

## Log-space count PMFs and quantile-to-PMF inversion

- **Count PMFs (`_count_pmf_truncated_numba`, `_hurdle_count_pmf_truncated_numba`)**: evaluates Poisson, NB2, zero-truncated Poisson, and zero-truncated NB2 probabilities directly in log-space inside Numba (using `math.lgamma`), dynamically doubling the buffer until `cum >= 1 - tol` and `k >= mu`.
- **Random-sum accumulation (`_random_sum_aligned_numba`)**: maintains a single running convolution $S_l = S_{l-1} * X_l$ as $l$ steps from $1$ to $l_{\max}$ and accumulates $w_l \cdot S_l$ into the output array, requiring only $l_{\max} - 1$ convolutions instead of $O(l_{\max}^2)$.
- **Quantile spline inversion (`_quantiles_to_pmf_numba`)**: rearranges quantile predictions into monotone non-negative knots, interpolates the CDF at every integer $x \in \{0, \dots, M\}$, differences $p(x) = F(x) - F(x-1)$, and normalizes.

---

## O(1) panel indexing with DenseHistory

[`DenseHistory`](../../src/probabilistic_modeling/_panel.py) maps `(series_key, period)` pairs into a contiguous 2D `float64` matrix `values[s, t]` plus a boolean `valid[s, t]` mask. Multi-step DDLT lookups and rolling empirical baselines (`EmpiricalQuantileForecaster`) slice `values[s, t_start:t_end]` in $O(1)$ time instead of repeated DataFrame boolean filtering.

---

## GPU training (XGBoost and CatBoost)

- **XGBoost (`XGBoostQuantileForecaster`, `XGBoostMeanForecaster`)**: uses `tree_method="hist"` and `device="auto"` (resolves to `"cuda"` when a CUDA GPU is available via `is_xgboost_cuda_available()`). `XGBoostQuantileForecaster` trains all quantiles jointly in a single `multi_output_tree` vector-leaf model on GPU (~46 seconds per 3,049-SKU M5 store on an 8 GB RTX 4060 Ti).
- **CatBoost (`CatBoostQuantileForecaster`)**: on CPU (`task_type="CPU"`, default), trains one global multi-horizon `MultiQuantile` model per group. On GPU (`task_type="GPU"`), CatBoost does not support `MultiQuantile`, so OptiStock automatically trains a `GPUQuantileEnsemble` of independent per-quantile GPU boosters.

---

## Memory tips for large panels

1. **Process one store/partition at a time** when working with thousands of SKUs (as `scripts/run_m5_pipeline.py` does).
2. **Be selective with horizon-aligned feature blocks**: `CalendarFeatureBlock` and `AnnualLagBlock` create one column per horizon (`rows × features × H`, stored as `float32`). Pass an explicit `columns=[...]` list rather than materializing every calendar column.
3. **Use `stacked_zero_subsample_frac`** on `CatBoostQuantileForecaster` and `XGBoostQuantileForecaster` to thin redundant zero-target rows with Horvitz–Thompson reweighting (preserves unbiased calibration while cutting memory and training time).
4. **Use `return_distribution=False`** in `compute_lead_time_demand` when you only need a single service-level quantile target and do not need the full `DiscreteDistribution` objects in memory.
5. **Packed newsvendor solver**: for large multi-scenario or multi-budget sweeps, pack DDLT distributions once into a [`PackedDDLTBundle`](../../src/probabilistic_modeling/inventory/newsvendor.py) and reuse it across scenarios and budget levels with `solve_packed_newsvendor_matrix`.
