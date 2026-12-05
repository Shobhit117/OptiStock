# Tutorial 10 — Discrete Distribution Algebra

> **What you'll learn:** How to build, combine, query, score, and sample discrete probability distributions on their own — without needing a forecasting pipeline.  
> **Prerequisites:** Basic NumPy and Python.  
> **Time:** ~10 min

OptiStock's distribution layer (`probabilistic_modeling.distributions`) is completely standalone. You can use it for risk modeling, supply-chain lead-time math, queue sizing, or converting any external model's quantile predictions into exact discrete PMFs.

---

## 1. Create distributions from parametric families or data

Use [`DiscreteDistribution`](../../src/probabilistic_modeling/distributions/discrete.py) to construct distributions from parametric families (`poisson`, `nbinom`, `binom`, `geom`, `uniform`), from a raw PMF array, or directly from historical observations.

```python
import numpy as np
from probabilistic_modeling import DiscreteDistribution

# From a parametric family: SciPy parameter tuple (mu, loc) for Poisson
daily_demand = DiscreteDistribution.from_parametric("poisson", (4.5, 0))
lead_time = DiscreteDistribution.from_parametric("poisson", (2.5, 1))  # shifted by +1 (min = 1 day)

# From an explicit PMF over {1, 2, 3, 4}
custom_lt = DiscreteDistribution(
    pmf=np.array([0.2, 0.5, 0.2, 0.1]),
    min_value=1,
    bin_size=1,
)

# From historical observations (empirical PMF or automatic method-of-moments best fit)
rng = np.random.default_rng(42)
obs = rng.negative_binomial(n=3, p=0.4, size=500)
emp_dist = DiscreteDistribution.from_data(obs, method="actual")
fit_dist = DiscreteDistribution.from_data(obs, method="best_fit")

print(f"Daily demand: mean={daily_demand.mean():.2f}, std={daily_demand.std():.2f}")
print(f"Best-fit family for obs: {fit_dist.best_fit} with params {fit_dist.best_fit_params}")
```

> [!TIP]
> If you plan to query extreme upper quantiles (such as `0.9999`), pass `max_service_level=0.9999` to `from_parametric` so the finite support truncation tolerance is automatically tightened.

---

## 2. Query quantiles, CDF, CRPS, and draw samples

Every distribution implements the `PredictiveDistribution` interface:

```python
# Quantiles (order-up-to levels at 50%, 90%, 95%, 99%)
q_levels = [0.50, 0.90, 0.95, 0.99]
print("Quantiles:", dict(zip(q_levels, daily_demand.quantile(q_levels))))

# Cumulative probability P(X <= x)
print("P(X <= 5):", float(daily_demand.cdf_at(5)))

# Continuous Ranked Probability Score (lower is better) against realized observations
y_realized = np.array([3, 5, 7, 2, 6])
print("Mean CRPS:", float(np.mean(daily_demand.crps(y_realized))))

# Reproducible random sampling
samples = daily_demand.sample(size=1000, rng=42)
print("Sample mean:", float(samples.mean()))
```

---

## 3. Add independent random variables with `+` (convolution)

Adding two `DiscreteDistribution` objects computes their exact discrete convolution (automatically choosing direct or radix-2 FFT convolution in Numba):

```python
weekday_demand = DiscreteDistribution.from_parametric("poisson", (3.0, 0))
weekend_demand = DiscreteDistribution.from_parametric("poisson", (7.0, 0))

two_day_demand = weekday_demand + weekend_demand
print(f"2-day mean={two_day_demand.mean():.2f}, 95th pct={int(two_day_demand.quantile(0.95))}")
```

You can also shift a distribution's support by a deterministic integer constant with `.shift(by, inplace=False)`:

```python
# Total coverage window N = L + R (lead time + 1-day review period)
exposure_days = custom_lt.shift(1, inplace=False)
print("Exposure support:", exposure_days.support())
```

---

## 4. Compound random sums: `@` (i.i.d.) and `random_sum` (non-identical)

This is the core operation behind Demand During Lead Time (DDLT): summing a **random number** $N$ of daily demands.

- **`N @ X`** computes $S = X_1 + \dots + X_N$ when daily demands are **i.i.d.** copies of `X`.
- **`N.random_sum([X_1, X_2, ...], default_distr=fallback)`** computes $S = X_1 + \dots + X_N$ when each future day has its **own** (non-stationary) forecast distribution (for example, weekday vs. weekend or promotion days).

```python
# Case A: i.i.d. daily demand over random exposure window N = L + R
ddlt_iid = exposure_days @ daily_demand
print(f"i.i.d. DDLT: mean={ddlt_iid.mean():.2f}, q95={int(ddlt_iid.quantile(0.95))}")

# Case B: non-stationary daily forecasts (e.g., Mon-Tue-Wed-Thu-Fri-Sat)
horizon_dists = [
    DiscreteDistribution.from_parametric("poisson", (3.0, 0)),
    DiscreteDistribution.from_parametric("poisson", (3.0, 0)),
    DiscreteDistribution.from_parametric("poisson", (3.5, 0)),
    DiscreteDistribution.from_parametric("poisson", (6.5, 0)),  # promo / weekend spike
    DiscreteDistribution.from_parametric("poisson", (7.0, 0)),
]
ddlt_nonstationary = exposure_days.random_sum(horizon_dists, default_distr=daily_demand)
print(
    f"Non-stationary DDLT: mean={ddlt_nonstationary.mean():.2f}, "
    f"q95={int(ddlt_nonstationary.quantile(0.95))}"
)
```

> [!NOTE]
> If `exposure_days.max` exceeds `len(horizon_dists)`, `random_sum` automatically pads the remaining days using `default_distr`.

---

## 5. Convert quantile predictions into discrete distributions

If you have quantile forecasts from **any** model (CatBoost, XGBoost, LightGBM, neural nets, etc.), OptiStock converts them into a proper `DiscreteDistribution` or `ContinuousQuantileDistribution`:

```python
from probabilistic_modeling import (
    ContinuousQuantileDistribution,
    pinball_loss,
    quantile_crps,
    quantiles_to_distribution,
    rearrange_quantiles,
)

levels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
# Suppose a model output has a slight quantile crossing at 0.25 vs 0.50:
raw_q = np.array([0.0, 1.0, 3.2, 2.9, 5.0, 7.5, 9.2, 13.0])

# 1. Fix crossings and clip negatives (Chernozhukov rearrangement)
clean_q = rearrange_quantiles(raw_q, lower_bound=0.0)

# 2. Convert directly to a DiscreteDistribution (ready for + and random_sum)
pmf_dist = quantiles_to_distribution(levels, clean_q)
print(f"Reconstructed PMF: mean={pmf_dist.mean():.2f}, q95={int(pmf_dist.quantile(0.95))}")

# 3. Or inspect as a piecewise-linear ContinuousQuantileDistribution
cont_dist = ContinuousQuantileDistribution(levels, clean_q)
print("Continuous median:", float(cont_dist.quantile(0.50)))

# 4. Score against realized demand y = 4
print("Pinball loss @ 0.90:", float(pinball_loss(np.array([4.0]), np.array([clean_q[5]]), 0.90)[0]))
print("Quantile CRPS:", float(quantile_crps(np.array([4.0]), clean_q[None, :], levels)[0]))
```

---

## 6. Coarse binning and plotting

For very high-volume SKUs (thousands of units per period), you can coarsen or refine the grid with `merge_bins` / `split_bins`, and visualize any PMF with `.plot()`:

```python
coarse = ddlt_nonstationary.merge_bins(level=2, inplace=False)
fine = coarse.split_bins(inplace=False)
# ddlt_nonstationary.plot(title="Demand During Lead Time", xlabel="Units", ylabel="Probability")
```

---

## Next steps

- Propagate full panel forecasts into DDLT automatically: [Tutorial 06 — Lead-Time Demand](06-lead-time-demand.md)
- Learn how the Numba FFT and tail-lumping kernels work under the hood: [Performance Guide](../guides/performance.md)
- Read the mathematical background: [Inventory Math](../theory/inventory-math.md)
