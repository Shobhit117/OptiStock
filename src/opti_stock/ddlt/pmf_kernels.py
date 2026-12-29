"""Numba random-sum convolution, quantile-to-PMF, count/hurdle PMF, and batch DDLT kernels."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from opti_stock.ddlt.convolution import (
    DEFAULT_SUPPORT_TOL,
    DEFAULT_TAIL_TOL,
    _LEFT_LIMIT_EPS,
    _convolve_1d_numba,
    _trim_pmf_numba,
)
from opti_stock.ddlt.quantiles_kernels import _pmf_quantile_scalar_numba

_QUANTILE_PMF_MAX_SUPPORT = 10_000
_COUNT_PMF_MAX_SUPPORT = 250_000


@njit(cache=True)
def _random_sum_aligned_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    rv_pmfs: NumbaList,
    rv_mins: np.ndarray,
    bin_size: int,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, int]:
    """
    Compute the PMF and minimum support value of a random sum of non-identically distributed
    discrete random variables:

        S = X_1 + X_2 + ... + X_N,   where N ~ (lt_pmf, lt_min, bin_size=1)

    and each summand ``X_j`` has PMF ``rv_pmfs[j - 1]`` starting at ``rv_mins[j - 1]`` on a
    shared grid spacing ``bin_size``.

    What it does (step-by-step)
    ---------------------------
    1. **Forward convolution pass (`n = 0, 1, ..., lt_max`)**:
       Starts with ``curr_pmf = [1.0]`` at ``curr_min = 0`` (the 0-day sum ``S_0 = 0``).
       - Whenever ``n >= lt_min`` and ``w = P(N = n) = lt_pmf[n - lt_min] > 0``, saves the
         current partial convolution ``(curr_pmf, curr_min)`` along with weight ``w``, and
         updates the global support bounds ``[overall_min, overall_max]``.
       - If ``n < lt_max``, trims ``rv_pmfs[n]``, convolves ``curr_pmf`` with ``rv_pmfs[n]``
         via :func:`_convolve_1d_numba`, renormalizes, adds ``r_min`` to ``curr_min``, and
         trims negligible outer tails (``<= tail_tol``).
    2. **1D mixture accumulation**:
       Allocates a single 1D array ``out_pmf`` covering ``[overall_min, overall_max]`` and
       adds ``w * saved_pmfs[idx]`` at the appropriate offset ``(saved_mins[idx] - overall_min) // bin_size``.
    3. **Final normalization and tail trim**:
       Renormalizes ``out_pmf`` to sum to ``1.0`` and trims any leading/trailing bins ``<= tail_tol``.

    Why it is needed
    ----------------
    In inventory replenishment, both the daily forecasts ``X_1, X_2, ...`` (which vary by day of
    week, promotion, horizon) and the replenishment window length ``N = L + R`` are random.
    A naive implementation that builds a 2D ``(n_lead_times, max_support)`` matrix and multiplies
    by ``lt_pmf`` wastes massive memory when supports reach 10,000+ bins. Accumulating directly
    into a 1D output vector and trimming ``1e-9`` tails after each step makes DDLT computation
    fast and cache-friendly.

    Where it is used
    ----------------
    - :func:`_ddlt_from_quantiles_row_numba` (CatBoost / Empirical quantile -> DDLT path)
    - :func:`_ddlt_from_glm_row_numba` (Poisson / NB2 GLM -> DDLT path)
    - :meth:`DiscreteDistribution.random_sum` (general distribution algebra)
    """
    lt_max = lt_min + len(lt_pmf) - 1
    n_terms = len(lt_pmf)

    saved_pmfs = NumbaList()
    saved_mins = np.empty(n_terms, dtype=np.int64)
    saved_weights = np.empty(n_terms, dtype=np.float64)
    n_saved = 0

    # Base case for n = 0 summands: point mass of 1.0 at 0
    curr_pmf = np.ones(1, dtype=np.float64)
    curr_min = 0
    overall_min = 0
    overall_max = 0

    # Step 1: Forward pass through n = 0, 1, ..., lt_max summands
    for n in range(lt_max + 1):
        # If n is in the support of N = L + R with positive weight, snapshot S_n:
        if n >= lt_min:
            w = lt_pmf[n - lt_min]
            if w > 0.0:
                c_max = curr_min + bin_size * (len(curr_pmf) - 1)
                if n_saved == 0:
                    overall_min = curr_min
                    overall_max = c_max
                else:
                    if curr_min < overall_min:
                        overall_min = curr_min
                    if c_max > overall_max:
                        overall_max = c_max
                saved_pmfs.append(curr_pmf)
                saved_mins[n_saved] = curr_min
                saved_weights[n_saved] = w
                n_saved += 1
        # Advance from S_n to S_{n+1} = S_n + X_{n+1}:
        if n < lt_max:
            r_pmf, r_min = _trim_pmf_numba(rv_pmfs[n], int(rv_mins[n]), bin_size, tail_tol)
            curr_pmf = _convolve_1d_numba(curr_pmf, r_pmf)
            s = np.sum(curr_pmf)
            if s > 0.0:
                curr_pmf /= s
            curr_min += r_min
            curr_pmf, curr_min = _trim_pmf_numba(curr_pmf, curr_min, bin_size, tail_tol)

    if n_saved == 0:
        return np.ones(1, dtype=np.float64), 0

    # Step 2: Accumulate the mixture sum_n P(N = n) * P(S_n = y) into a single 1D array
    width = (overall_max - overall_min) // bin_size + 1
    out_pmf = np.zeros(width, dtype=np.float64)
    for idx in range(n_saved):
        p = saved_pmfs[idx]
        w = saved_weights[idx]
        start = (saved_mins[idx] - overall_min) // bin_size
        for k in range(len(p)):
            out_pmf[start + k] += w * p[k]

    # Step 3: Normalize and trim negligible outer tails
    total = np.sum(out_pmf)
    if total > 0.0:
        out_pmf /= total
    out_pmf, overall_min = _trim_pmf_numba(out_pmf, overall_min, bin_size, tail_tol)
    return out_pmf, overall_min

@njit(cache=True)
def _quantiles_to_pmf_numba(
    levels: np.ndarray,
    values: np.ndarray,
    tol: float = 1e-4,
    max_support: int = -1,
) -> tuple[np.ndarray, int]:
    """
    Reconstruct a discrete non-negative integer PMF ``(pmf, min_value)`` from a single
    vector of predicted quantiles ``values`` at probability levels ``levels``.

    What it does (4-stage algorithm)
    --------------------------------
    Given quantile levels ``0 < tau_0 < tau_1 < ... < tau_{K-1} < 1`` and raw predicted
    quantiles ``values``:
    1. **Monotone rearrangement & non-negativity**:
       Sorts ``values`` in ascending order (eliminating quantile crossing without increasing
       pinball loss) and clips negative predictions to ``0.0``.
    2. **Tail extrapolation**:
       - *Lower tail* (down to ``tau = 0``): linearly extrapolates the first segment
         ``(tau_0, q_0) -> (tau_1, q_1)`` back to ``tau = 0`` and clips at ``0.0``:
         ``q_zero = max(0, q_0 - slope_lo * tau_0)``.
       - *Upper tail* (above ``tau_{K-1}`` up to ``1 - tol``): fits an exponential tail
         ``Q(tau) = q_{K-1} + theta * ln((1 - tau_{K-1}) / (1 - tau))`` passing through
         the last two knots ``(tau_{K-2}, q_{K-2})`` and ``(tau_{K-1}, q_{K-1})``:
         ``theta = (q_{K-1} - q_{K-2}) / ln((1 - tau_{K-2}) / (1 - tau_{K-1}))``.
         Evaluates ``q_upper = Q(1 - tol)`` and sets the integer support cap
         ``y_max = floor(q_upper + 0.5)`` (optionally capped at ``max_support``).
    3. **Continuous CDF evaluation at half-integers**:
       Defines integer demand via rounding: ``D = round(Q(U))`` for ``U ~ Uniform(0, 1)``,
       so ``P(D <= y) = P(Q(U) < y + 0.5)``. Evaluates ``cdf[y] = Q^{-1}(y + 0.5 - 1e-9)``
       for ``y = 0, 1, ..., y_max`` using piecewise-linear interpolation on ``[0, q_{K-1}]``
       and the exact exponential CDF ``1 - (1 - tau_{K-1}) * exp(-(x - q_{K-1}) / theta)``
       above ``q_{K-1}``, lumping all remaining tail mass at ``cdf[y_max] = 1.0``.
    4. **Differencing & support trimming**:
       Computes ``pmf[y] = max(0, cdf[y] - cdf[y - 1])``, slices from the first to the last
       positive-probability integer ``[first, last]``, and normalizes to sum to ``1.0``.

    Why it is needed
    ----------------
    Distribution-free quantile models (CatBoost ``MultiQuantile``, ``EmpiricalQuantileForecaster``)
    output a finite set of quantiles per day, whereas convolution (``D_1 + ... + D_L``) requires
    a full discrete PMF on the non-negative integers. Compiling this reconstruction in Numba
    allows converting hundreds of thousands of (item, day, horizon) quantile vectors per second.

    Where it is used
    ----------------
    - :func:`_quantiles_to_mean_batch_numba` (computing expected value ``mu`` from quantiles)
    - :func:`_ddlt_from_quantiles_row_numba` (building daily PMFs inside the quantile DDLT loop)
    - :func:`opti_stock.distributions.quantile.quantiles_to_pmf` (and ``quantiles_to_distribution``)
    """
    k_len = len(levels)
    # 1. Monotone rearrangement (sort) and clip at 0:
    q = np.sort(values.astype(np.float64))
    for i in range(k_len):
        if q[i] < 0.0:
            q[i] = 0.0

    # 2a. Linear lower-tail extrapolation down to tau = 0:
    slope_lo = (q[1] - q[0]) / (levels[1] - levels[0])
    q_zero = q[0] - slope_lo * levels[0]
    if q_zero < 0.0:
        q_zero = 0.0

    # 2b. Exponential upper-tail scale parameter theta from the last two quantile knots:
    theta = (q[k_len - 1] - q[k_len - 2]) / np.log((1.0 - levels[k_len - 2]) / (1.0 - levels[k_len - 1]))
    if tol < 1.0 - levels[k_len - 1]:
        q_upper = q[k_len - 1] + theta * np.log((1.0 - levels[k_len - 1]) / tol)
        # Guard against explosive log-scale upper-tail extrapolation on noisy extreme quantiles:
        safe_tail_cap = max(q[k_len - 1] + 50.0, 4.0 * q[k_len - 1])
        if q_upper > safe_tail_cap:
            q_upper = safe_tail_cap
    else:
        q_upper = q[k_len - 1]

    y_max = int(np.floor(q_upper + 0.5))
    eff_cap = _QUANTILE_PMF_MAX_SUPPORT if max_support < 0 else max_support
    if eff_cap >= 0 and y_max > eff_cap:
        y_max = eff_cap
    if y_max < 0:
        y_max = 0

    # 3. Build piecewise-linear knots (tau = 0, tau_0, ..., tau_{K-1}) and evaluate CDF at y + 0.5 - eps:
    knots_q = np.empty(k_len + 1, dtype=np.float64)
    knots_tau = np.empty(k_len + 1, dtype=np.float64)
    knots_q[0] = q_zero
    knots_tau[0] = 0.0
    for i in range(k_len):
        knots_q[i + 1] = q[i]
        knots_tau[i + 1] = levels[i]

    x = np.arange(y_max + 1, dtype=np.float64) + 0.5 - _LEFT_LIMIT_EPS
    cdf = np.interp(x, knots_q, knots_tau)

    # Apply exponential upper tail for half-integers exceeding the highest quantile knot q_{K-1}:
    q_last = q[k_len - 1]
    tau_last = levels[k_len - 1]
    for i in range(y_max + 1):
        if x[i] > q_last:
            if theta > 0.0:
                cdf[i] = 1.0 - (1.0 - tau_last) * np.exp(-(x[i] - q_last) / theta)
            else:
                cdf[i] = 1.0
    # Lump remaining upper-tail mass (<= tol) into the final bin y_max:
    cdf[y_max] = 1.0

    # 4. Difference the discrete CDF to obtain the PMF and trim leading/trailing zeros:
    pmf_full = np.empty(y_max + 1, dtype=np.float64)
    prev = 0.0
    first = -1
    last = 0
    for i in range(y_max + 1):
        diff = cdf[i] - prev
        prev = cdf[i]
        if diff < 0.0:
            diff = 0.0
        pmf_full[i] = diff
        if diff > 0.0:
            if first == -1:
                first = i
            last = i

    if first == -1:
        out = np.ones(1, dtype=np.float64)
        return out, 0

    out = pmf_full[first : last + 1].copy()
    s = np.sum(out)
    if s > 0.0:
        out /= s
    return out, first

@njit(parallel=True, cache=True)
def _quantiles_to_mean_batch_numba(
    levels: np.ndarray,
    values_matrix: np.ndarray,
    tol: float = 1e-4,
    max_support: int = -1,
) -> np.ndarray:
    """
    Parallel Numba computation of the reconstructed discrete distribution mean ``E[D]``
    for every row of a ``(n_rows, n_quantiles)`` matrix.

    What it does
    ------------
    Uses ``numba.prange`` across rows to reconstruct each row's discrete PMF via
    :func:`_quantiles_to_pmf_numba` and compute ``sum_k (min_val + k) * pmf[k]`` without
    persisting the intermediate PMF arrays in memory.

    Why it is needed
    ----------------
    Quantile regression predicts quantiles (including the median ``q_0.5``), not the mean
    ``E[D]``. For skewed/intermittent count data, the median is often 0 while the mean is > 0,
    so point accuracy metrics (WMAPE, bias) require the expected value ``target_t_plus_<h>_mu``
    of the reconstructed distribution.

    Where it is used
    ----------------
    - :func:`opti_stock.distributions.quantile.quantiles_to_mean`
    - :meth:`CatBoostQuantileForecaster.predict` (populates ``target_t_plus_<h>_mu``)
    """
    n_rows = values_matrix.shape[0]
    means = np.empty(n_rows, dtype=np.float64)
    for i in prange(n_rows):
        pmf, min_val = _quantiles_to_pmf_numba(levels, values_matrix[i], tol, max_support)
        acc = 0.0
        for k in range(len(pmf)):
            acc += (min_val + k) * pmf[k]
        means[i] = acc
    return means

@njit(cache=True)
def _ddlt_from_quantiles_row_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    levels: np.ndarray,
    row_quantiles: np.ndarray,
    default_pmf: np.ndarray,
    default_min: int,
    tol: float = 1e-4,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, int]:
    """
    Fused single-row kernel that converts one item-day's multi-horizon quantile matrix
    ``row_quantiles`` of shape ``(horizon, n_quantiles)`` into daily PMFs and computes
    its random-sum DDLT distribution ``(ddlt_pmf, ddlt_min)`` in one compiled call.

    What it does
    ------------
    1. For each forecast horizon ``h = 0, ..., horizon - 1``, reconstructs the daily PMF
       ``(pmf, min_val)`` from ``row_quantiles[h]`` using :func:`_quantiles_to_pmf_numba`.
    2. If the maximum replenishment window ``lt_max = max(L + R)`` exceeds ``horizon``,
       pads the remaining days ``h = horizon, ..., lt_max - 1`` with the series' historical
       fallback distribution ``(default_pmf, default_min)``.
    3. Calls :func:`_random_sum_aligned_numba` to compute the lead-time mixture of convolutions.

    Why it is needed
    ----------------
    Keeping both the quantile-to-PMF reconstruction for all ``H`` horizons and the random-sum
    convolution inside a single Numba call avoids creating ``H`` Python ``DiscreteDistribution``
    wrapper objects per row.

    Where it is used
    ----------------
    Called per row inside :meth:`DDLTCalculator.from_quantiles_group`.
    """
    horizon = row_quantiles.shape[0]
    lt_max = lt_min + len(lt_pmf) - 1
    total_days = lt_max if lt_max > horizon else horizon

    rv_pmfs = NumbaList()
    rv_mins = np.empty(total_days, dtype=np.int64)
    for h in range(horizon):
        pmf, min_val = _quantiles_to_pmf_numba(levels, row_quantiles[h], tol, -1)
        rv_pmfs.append(pmf)
        rv_mins[h] = min_val
    for h in range(horizon, total_days):
        rv_pmfs.append(default_pmf)
        rv_mins[h] = default_min

    return _random_sum_aligned_numba(lt_pmf, lt_min, rv_pmfs, rv_mins, 1, tail_tol)

@njit(cache=True)
def _count_pmf_truncated_numba(mu: float, alpha: float, tol: float) -> np.ndarray:
    """
    Build a truncated Poisson(``mu``) or Negative-Binomial NB2(``mu``, ``alpha``) PMF on
    ``[0, K]`` directly in compiled Numba code, lumping the upper tail ``1 - F(K)`` into bin ``K``.

    What it does
    ------------
    - When ``alpha <= 0`` or ``alpha`` is ``NaN``, evaluates the **Poisson(mu)** PMF:
          log P(X = k) = k * log(mu) - mu - lgamma(k + 1)
    - When ``alpha > 0``, evaluates the **NB2(mu, alpha)** PMF with mean ``mu`` and variance
      ``mu * (1 + alpha * mu)``, matching SciPy's ``stats.nbinom(n, p)`` parameterization
      where ``n = 1 / alpha`` and ``p = 1 / (1 + mu * alpha)``:
          log P(X = k) = lgamma(k + n) - lgamma(n) - lgamma(k + 1) + n * log(p) + k * log(1 - p)
    - Pre-allocates an initial buffer of ``int(mu + 12 * sd + 32)`` bins (which covers almost
      all normal tolerances without reallocation) and dynamically doubles the buffer if ``k``
      exceeds capacity (for extreme heavy tails or ultra-tight ``tol``).
    - Stops at the smallest ``K`` where the cumulative sum ``cdf >= 1 - tol``, adds the
      remaining tail mass ``1 - cdf`` into the last bin ``out[K]`` (lumping, matching
      :func:`opti_stock.distributions.discrete._lump_upper_tail`), and normalizes.

    Why it is needed
    ----------------
    Previously, computing DDLT for a GLM required calling ``scipy.stats.nbinom.ppf`` and
    ``scipy.stats.nbinom.pmf`` in Python for every ``(item, day, horizon)`` — hundreds of
    thousands of SciPy object dispatches per store. Evaluating the PMF in log space via
    ``math.lgamma`` inside Numba eliminates SciPy overhead completely (~20x speedup on GLM DDLT)
    and prevents floating-point underflow when ``mu`` is large.

    Where it is used
    ----------------
    Called by :func:`_ddlt_from_glm_row_numba` (and tested against SciPy in ``tests/test_glm_ddlt_numba.py``).
    """
    if not (mu > 0.0):
        return np.ones(1, dtype=np.float64)
    use_nb = alpha > 0.0  # Evaluates to False when alpha is NaN or <= 0 (Poisson case)
    target = 1.0 - tol

    n = 0.0
    log_p_term = 0.0
    log_q = 0.0
    lg_n = 0.0
    log_mu = 0.0
    if use_nb:
        n = 1.0 / alpha
        p = 1.0 / (1.0 + mu * alpha)
        log_p_term = n * math.log(p)
        log_q = math.log1p(-p) if p < 1.0 else -np.inf
        lg_n = math.lgamma(n)
        sd = math.sqrt(mu * (1.0 + mu * alpha))
    else:
        log_mu = math.log(mu)
        sd = math.sqrt(mu)

    # Initial buffer size: mean + 12 standard deviations + 32 bins (clamped to _COUNT_PMF_MAX_SUPPORT)
    max_sup = _COUNT_PMF_MAX_SUPPORT
    cap_est = mu + 12.0 * sd + 32.0
    if not (cap_est < max_sup):
        cap = max_sup
    else:
        cap = max(int(cap_est), 2)
    pmf = np.empty(cap, dtype=np.float64)
    cdf = 0.0
    k = 0
    while True:
        # Dynamically double buffer if heavy NB2 tail exceeds initial capacity:
        if k >= cap:
            if cap >= max_sup:
                k -= 1
                break
            new_cap = min(cap * 2, max_sup)
            grown = np.empty(new_cap, dtype=np.float64)
            grown[:cap] = pmf
            pmf = grown
            cap = new_cap
        if use_nb:
            lp = math.lgamma(k + n) - lg_n - math.lgamma(k + 1.0) + log_p_term
            if k > 0:
                lp += k * log_q
        else:
            lp = k * log_mu - mu - math.lgamma(k + 1.0)
        pk = math.exp(lp)
        pmf[k] = pk
        cdf += pk
        if cdf >= target:
            break
        k += 1

    out = pmf[: k + 1].copy()
    # Lump the truncated upper-tail probability mass 1 - F(K) into the last bin K:
    tail = 1.0 - cdf
    if tail > 0.0:
        out[k] += tail
    s = np.sum(out)
    if s > 0.0:
        out /= s
    return out

@njit(cache=True)
def _hurdle_count_pmf_truncated_numba(pi: float, lam: float, alpha: float, tol: float) -> np.ndarray:
    """
    Build a truncated Zero-Hurdle Poisson(``pi``, ``lam``) or Zero-Hurdle Negative-Binomial
    NB2(``pi``, ``lam``, ``alpha``) PMF on ``[0, K]`` directly in compiled Numba code.

    What it does
    ------------
    Models a two-part hurdle count distribution where:
    - ``P(Y = 0) = 1 - pi`` (with ``pi = P(Y > 0)`` in ``[0, 1]``), and
    - For ``k >= 1``, ``P(Y = k) = pi * p_base(k) / (1 - p_base(0))``, where ``p_base`` is the
      untruncated Poisson(``lam``) PMF (when ``alpha <= 0`` or ``NaN``) or NB2(``lam``, ``alpha``)
      PMF (when ``alpha > 0``).
    - If ``pi`` is ``NaN``, falls back to :func:`_count_pmf_truncated_numba` with mean ``lam``.
    - If ``pi <= 0``, returns a degenerate point mass ``[1.0]`` at ``0``.
    - If ``lam <= 1e-12`` (or ``1 - p_base(0) <= 1e-15``), all positive mass concentrates at
      ``k = 1``, returning ``[1 - pi, pi]`` on ``{0, 1}``.
    - Accumulates the zero-truncated conditional CDF ``cdf_pos = sum_{j=1}^k q_+(j)`` until
      ``cdf_pos >= 1 - tol`` (guaranteeing that the unconditional truncated upper tail is at most
      ``pi * tol <= tol`` and that the unconditional mean ``pi * lam / (1 - p_base(0))`` is
      preserved even when ``pi`` is very small), then lumps ``pi * (1 - cdf_pos)`` into bin ``K``.

    Where it is used
    ----------------
    Called by :func:`_ddlt_from_hurdle_glm_row_numba` inside :meth:`DDLTCalculator.from_glm_group`.
    """
    if math.isnan(pi):
        return _count_pmf_truncated_numba(lam, alpha, tol)
    if not (pi > 0.0):
        return np.ones(1, dtype=np.float64)
    if pi > 1.0:
        pi = 1.0
    if not (lam > 1e-12):
        out_deg = np.empty(2, dtype=np.float64)
        out_deg[0] = 1.0 - pi
        out_deg[1] = pi
        return out_deg

    use_nb = alpha > 0.0
    target = 1.0 - tol

    n = 0.0
    log_p_term = 0.0
    log_q = 0.0
    lg_n = 0.0
    log_lam = 0.0
    if use_nb:
        n = 1.0 / alpha
        p = 1.0 / (1.0 + lam * alpha)
        log_p_term = n * math.log(p)
        log_q = math.log1p(-p) if p < 1.0 else -np.inf
        lg_n = math.lgamma(n)
        sd = math.sqrt(lam * (1.0 + lam * alpha))
        pos_mass = -math.expm1(log_p_term)
    else:
        log_lam = math.log(lam)
        sd = math.sqrt(lam)
        pos_mass = -math.expm1(-lam)

    if not (pos_mass > 1e-15):
        out_deg = np.empty(2, dtype=np.float64)
        out_deg[0] = 1.0 - pi
        out_deg[1] = pi
        return out_deg

    log_pos_mass = math.log(pos_mass)
    max_sup = _COUNT_PMF_MAX_SUPPORT
    cap_est = lam + 12.0 * sd + 32.0
    if not (cap_est < max_sup):
        cap = max_sup
    else:
        cap = max(int(cap_est), 2)
    pmf = np.empty(cap, dtype=np.float64)
    pmf[0] = 1.0 - pi
    cdf_pos = 0.0
    k = 1
    while True:
        if k >= cap:
            if cap >= max_sup:
                k -= 1
                break
            new_cap = min(cap * 2, max_sup)
            grown = np.empty(new_cap, dtype=np.float64)
            grown[:cap] = pmf
            pmf = grown
            cap = new_cap
        if use_nb:
            lp = math.lgamma(k + n) - lg_n - math.lgamma(k + 1.0) + log_p_term + k * log_q - log_pos_mass
        else:
            lp = k * log_lam - lam - math.lgamma(k + 1.0) - log_pos_mass
        qk = math.exp(lp)
        pmf[k] = pi * qk
        cdf_pos += qk
        if cdf_pos >= target:
            break
        k += 1

    out = pmf[: k + 1].copy()
    tail_pos = 1.0 - cdf_pos
    if tail_pos > 0.0:
        out[k] += pi * tail_pos
    s = np.sum(out)
    if s > 0.0:
        out /= s
    return out

@njit(cache=True)
def _ddlt_from_glm_row_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    mu_row: np.ndarray,
    alpha_row: np.ndarray,
    default_pmf: np.ndarray,
    default_min: int,
    tol: float = DEFAULT_SUPPORT_TOL,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, int]:
    """
    Fused single-row kernel that builds per-horizon Poisson/NB2 PMFs from GLM parameters
    ``(mu_row, alpha_row)`` and computes the random-sum DDLT distribution ``(ddlt_pmf, ddlt_min)``
    in one compiled call.

    What it does
    ------------
    1. For each forecast horizon ``h = 0, ..., horizon - 1``, builds the count PMF on ``[0, K_h]``
       from ``(mu_row[h], alpha_row[h])`` via :func:`_count_pmf_truncated_numba`.
    2. For any days beyond ``horizon`` up to ``lt_max = max(L + R)``, appends the series'
       historical fallback distribution ``(default_pmf, default_min)``.
    3. Calls :func:`_random_sum_aligned_numba` to compute the mixture of convolutions over ``L + R``.

    Why it is needed
    ----------------
    GLM counterpart of :func:`_ddlt_from_quantiles_row_numba`; keeps PMF construction and
    convolution entirely inside compiled Numba code without creating intermediate Python objects.

    Where it is used
    ----------------
    Called per row inside :meth:`DDLTCalculator.from_glm_group`.
    """
    horizon = len(mu_row)
    lt_max = lt_min + len(lt_pmf) - 1
    if lt_max <= 0:
        return np.ones(1, dtype=np.float64), 0
    total_days = lt_max if lt_max > horizon else horizon

    rv_pmfs = NumbaList()
    rv_mins = np.empty(total_days, dtype=np.int64)
    for h in range(horizon):
        rv_pmfs.append(_count_pmf_truncated_numba(mu_row[h], alpha_row[h], tol))
        rv_mins[h] = 0
    for h in range(horizon, total_days):
        rv_pmfs.append(default_pmf)
        rv_mins[h] = default_min

    return _random_sum_aligned_numba(lt_pmf, lt_min, rv_pmfs, rv_mins, 1, tail_tol)

@njit(cache=True)
def _ddlt_from_hurdle_glm_row_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    pi_row: np.ndarray,
    lam_row: np.ndarray,
    alpha_row: np.ndarray,
    default_pmf: np.ndarray,
    default_min: int,
    tol: float = DEFAULT_SUPPORT_TOL,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, int]:
    """
    Fused single-row kernel that builds per-horizon Zero-Hurdle Poisson/NB2 PMFs from
    ``(pi_row, lam_row, alpha_row)`` and computes the random-sum DDLT distribution
    ``(ddlt_pmf, ddlt_min)`` in one compiled call.

    Where it is used
    ----------------
    Called per row inside :meth:`DDLTCalculator.from_glm_group` when hurdle GLM parameter
    columns (``<target>_pi`` and ``<target>_lambda``) are present.
    """
    horizon = len(lam_row)
    lt_max = lt_min + len(lt_pmf) - 1
    if lt_max <= 0:
        return np.ones(1, dtype=np.float64), 0
    total_days = lt_max if lt_max > horizon else horizon

    rv_pmfs = NumbaList()
    rv_mins = np.empty(total_days, dtype=np.int64)
    for h in range(horizon):
        rv_pmfs.append(_hurdle_count_pmf_truncated_numba(pi_row[h], lam_row[h], alpha_row[h], tol))
        rv_mins[h] = 0
    for h in range(horizon, total_days):
        rv_pmfs.append(default_pmf)
        rv_mins[h] = default_min

    return _random_sum_aligned_numba(lt_pmf, lt_min, rv_pmfs, rv_mins, 1, tail_tol)

@njit(parallel=True, nogil=True, cache=True)
def _ddlt_from_quantiles_batch_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    levels: np.ndarray,
    q_matrix: np.ndarray,
    default_pmf_flat: np.ndarray,
    default_offsets: np.ndarray,
    default_mins: np.ndarray,
    row_default_idx: np.ndarray,
    service_levels: np.ndarray,
    return_distribution: bool,
    tol: float = 1e-4,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-core parallel batch kernel (``numba.prange``) computing DDLT distributions or
    service-level ``target_inventory`` across all rows of ``q_matrix`` of shape
    ``(n_rows, horizon, n_quantiles)``.

    Returns
    -------
    pmf_flat : np.ndarray (1D float64)
        Concatenated DDLT PMFs across all rows when ``return_distribution=True`` (empty otherwise).
    offsets : np.ndarray (1D int64)
        Slice boundaries of length ``n_rows + 1`` into ``pmf_flat`` when ``return_distribution=True``.
    mins : np.ndarray (1D int64)
        Minimum support value per row when ``return_distribution=True``.
    targets : np.ndarray (1D int64)
        Integer ``target_inventory`` per row when ``return_distribution=False`` (empty otherwise).
    """
    n_rows = q_matrix.shape[0]
    dummy_pmf = np.ones(1, dtype=np.float64)

    if not return_distribution:
        targets = np.empty(n_rows, dtype=np.int64)
        for i in prange(n_rows):
            d_idx = row_default_idx[i]
            if d_idx >= 0:
                d_pmf = default_pmf_flat[default_offsets[d_idx] : default_offsets[d_idx + 1]]
                d_min = int(default_mins[d_idx])
            else:
                d_pmf = dummy_pmf
                d_min = 0
            ddlt_pmf, ddlt_min = _ddlt_from_quantiles_row_numba(
                lt_pmf, lt_min, levels, q_matrix[i], d_pmf, d_min, tol, tail_tol
            )
            targets[i] = _pmf_quantile_scalar_numba(ddlt_pmf, ddlt_min, 1, float(service_levels[i]))
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            targets,
        )

    pmf_list = NumbaList()
    for _ in range(n_rows):
        pmf_list.append(np.empty(0, dtype=np.float64))
    mins = np.empty(n_rows, dtype=np.int64)
    lengths = np.empty(n_rows, dtype=np.int64)

    for i in prange(n_rows):
        idx = int(i)
        d_idx = row_default_idx[idx]
        if d_idx >= 0:
            d_pmf = default_pmf_flat[default_offsets[d_idx] : default_offsets[d_idx + 1]]
            d_min = int(default_mins[d_idx])
        else:
            d_pmf = dummy_pmf
            d_min = 0
        ddlt_pmf, ddlt_min = _ddlt_from_quantiles_row_numba(
            lt_pmf, lt_min, levels, q_matrix[idx], d_pmf, d_min, tol, tail_tol
        )
        pmf_list[idx] = ddlt_pmf
        mins[idx] = ddlt_min
        lengths[idx] = len(ddlt_pmf)

    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    for i in range(n_rows):
        offsets[i + 1] = offsets[i] + lengths[i]
    pmf_flat = np.empty(offsets[n_rows], dtype=np.float64)
    for i in prange(n_rows):
        idx = int(i)
        s = offsets[idx]
        arr = pmf_list[idx]
        n_arr = len(arr)
        for k in range(n_arr):
            pmf_flat[s + int(k)] = arr[k]

    return pmf_flat, offsets, mins, np.empty(0, dtype=np.int64)

@njit(parallel=True, nogil=True, cache=True)
def _ddlt_from_glm_batch_numba(
    lt_pmf: np.ndarray,
    lt_min: int,
    mu_arr: np.ndarray,
    alpha_arr: np.ndarray,
    pi_arr: np.ndarray,
    lam_arr: np.ndarray,
    use_hurdle: bool,
    default_pmf_flat: np.ndarray,
    default_offsets: np.ndarray,
    default_mins: np.ndarray,
    row_default_idx: np.ndarray,
    service_levels: np.ndarray,
    return_distribution: bool,
    tol: float = DEFAULT_SUPPORT_TOL,
    tail_tol: float = DEFAULT_TAIL_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-core parallel batch kernel (``numba.prange``) computing DDLT distributions or
    service-level ``target_inventory`` across all rows of standard GLM ``(mu_arr, alpha_arr)``
    or Zero-Hurdle GLM ``(pi_arr, lam_arr, alpha_arr)`` parameter matrices.
    """
    n_rows = mu_arr.shape[0]
    dummy_pmf = np.ones(1, dtype=np.float64)

    if not return_distribution:
        targets = np.empty(n_rows, dtype=np.int64)
        for i in prange(n_rows):
            d_idx = row_default_idx[i]
            if d_idx >= 0:
                d_pmf = default_pmf_flat[default_offsets[d_idx] : default_offsets[d_idx + 1]]
                d_min = int(default_mins[d_idx])
            else:
                d_pmf = dummy_pmf
                d_min = 0
            if use_hurdle:
                ddlt_pmf, ddlt_min = _ddlt_from_hurdle_glm_row_numba(
                    lt_pmf, lt_min, pi_arr[i], lam_arr[i], alpha_arr[i], d_pmf, d_min, tol, tail_tol
                )
            else:
                ddlt_pmf, ddlt_min = _ddlt_from_glm_row_numba(
                    lt_pmf, lt_min, mu_arr[i], alpha_arr[i], d_pmf, d_min, tol, tail_tol
                )
            targets[i] = _pmf_quantile_scalar_numba(ddlt_pmf, ddlt_min, 1, float(service_levels[i]))
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            targets,
        )

    pmf_list = NumbaList()
    for _ in range(n_rows):
        pmf_list.append(np.empty(0, dtype=np.float64))
    mins = np.empty(n_rows, dtype=np.int64)
    lengths = np.empty(n_rows, dtype=np.int64)

    for i in prange(n_rows):
        idx = int(i)
        d_idx = row_default_idx[idx]
        if d_idx >= 0:
            d_pmf = default_pmf_flat[default_offsets[d_idx] : default_offsets[d_idx + 1]]
            d_min = int(default_mins[d_idx])
        else:
            d_pmf = dummy_pmf
            d_min = 0
        if use_hurdle:
            ddlt_pmf, ddlt_min = _ddlt_from_hurdle_glm_row_numba(
                lt_pmf, lt_min, pi_arr[idx], lam_arr[idx], alpha_arr[idx], d_pmf, d_min, tol, tail_tol
            )
        else:
            ddlt_pmf, ddlt_min = _ddlt_from_glm_row_numba(
                lt_pmf, lt_min, mu_arr[idx], alpha_arr[idx], d_pmf, d_min, tol, tail_tol
            )
        pmf_list[idx] = ddlt_pmf
        mins[idx] = ddlt_min
        lengths[idx] = len(ddlt_pmf)

    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    for i in range(n_rows):
        offsets[i + 1] = offsets[i] + lengths[i]
    pmf_flat = np.empty(offsets[n_rows], dtype=np.float64)
    for i in prange(n_rows):
        idx = int(i)
        s = offsets[idx]
        arr = pmf_list[idx]
        n_arr = len(arr)
        for k in range(n_arr):
            pmf_flat[s + int(k)] = arr[k]

    return pmf_flat, offsets, mins, np.empty(0, dtype=np.int64)
