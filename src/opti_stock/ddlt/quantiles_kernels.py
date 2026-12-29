"""Numba PMF/CDF quantile lookup, batch CDF table, and CRPS kernels."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from opti_stock.ddlt.convolution import (
    QUANTILE_BSEARCH_MIN_QUERIES,
    QUANTILE_BSEARCH_MIN_SUPPORT,
)


@njit(cache=True)
def _pmf_quantile_scalar_numba(pmf: np.ndarray, min_val: int, bin_size: int, q: float) -> int:
    """
    Evaluate a single discrete quantile ``F^{-1}(q) = min{x : F(x) >= q}`` directly from a PMF.

    What it does
    ------------
    Accumulates ``csum += pmf[i]`` from ``i = 0`` upward and returns ``min_val + i * bin_size``
    at the first index where ``csum >= q`` (or the maximum support point if round-off leaves
    ``sum(pmf) < q``).

    Why it is needed
    ----------------
    For a **single** quantile query on a PMF, building a full CDF array first would cost ``O(n)``
    time and ``O(n)`` memory, whereas an early-exit linear scan costs ``O(answer_index) <= O(n)``
    time and **zero** memory allocations.

    Where it is used
    ----------------
    - :func:`_pmf_quantiles_numba` (when number of queries < 8 or support < 64)
    - :func:`_batch_pmf_quantiles_numba` (one quantile per product in newsvendor / target resolution)
    - :meth:`DDLTCalculator.from_quantiles_group` & :meth:`DDLTCalculator.from_glm_group`
    - :func:`_sample_lead_times_numba` & :func:`_simulate_inventory_mc_numba` (lead-time draws)
    - :func:`_ddlt_calibration_kernel` (evaluating DDLT quantiles in calibration reports)
    """
    n = len(pmf)
    if q <= 0.0 or n <= 1:
        return min_val
    csum = 0.0
    for i in range(n):
        csum += pmf[i]
        if csum >= q:
            return min_val + i * bin_size
    return min_val + (n - 1) * bin_size

@njit(cache=True)
def _pmf_quantile_round_scalar_numba(pmf: np.ndarray, min_val: int, bin_size: int, q: float) -> int:
    """
    Evaluate a nearest-integer linearly-interpolated discrete quantile from a PMF.

    What it does
    ------------
    Finds the first bin ``i`` where ``F(x_i) = csum + pmf[i] >= q``. Under piecewise-linear
    interpolation of the discrete CDF across the jump ``[F(x_{i-1}), F(x_i)] = [csum, csum + pmf[i]]``,
    the continuous quantile is ``x_{i-1} + bin_size * (q - csum) / pmf[i]``. Rounding that
    continuous quantile to the nearest support point selects ``x_{i-1}`` when ``i > 0`` and
    ``(q - csum) < 0.5 * pmf[i]``, and ``x_i`` otherwise.
    """
    n = len(pmf)
    if q <= 0.0 or n <= 1:
        return min_val
    csum = 0.0
    for i in range(n):
        pi = pmf[i]
        if csum + pi >= q or csum + pi >= 1.0 - 1e-12:
            if i > 0 and (q - csum) < 0.5 * pi:
                return min_val + (i - 1) * bin_size
            return min_val + i * bin_size
        csum += pi
    return min_val + (n - 1) * bin_size

@njit(cache=True)
def _pmf_to_cdf_numba(pmf: np.ndarray) -> np.ndarray:
    """
    Build a guaranteed non-decreasing CDF array from ``pmf`` using a running maximum.

    What it does
    ------------
    Computes the sequential cumulative sum ``csum += pmf[i]`` in the exact same floating-point
    addition order as :func:`_pmf_quantile_scalar_numba`, and stores ``cdf[i] = max_{j <= i} csum_j``.

    Why it is needed
    ----------------
     Binary search (:func:`_cdf_quantile_scalar_numba`) requires a monotonically non-decreasing
    array. More subtly, tracking the running maximum ensures that the first index ``i`` where
    ``cdf[i] >= q`` is **bit-for-bit identical** to the first index where the early-exit linear
    scan in :func:`_pmf_quantile_scalar_numba` reaches ``q`` (even if ``pmf`` had tiny negative
    values).

    Where it is used
    ----------------
    Called by :func:`_pmf_quantiles_numba` when batch-querying many quantiles from one PMF.
    """
    n = len(pmf)
    cdf = np.empty(n, dtype=np.float64)
    csum = 0.0
    run_max = -np.inf
    for i in range(n):
        csum += pmf[i]
        if csum > run_max:
            run_max = csum
        cdf[i] = run_max
    return cdf

@njit(cache=True)
def _cdf_quantile_scalar_numba(
    cdf: np.ndarray, start: int, n: int, min_val: int, bin_size: int, q: float
) -> int:
    """
    Binary search (``O(log n)``) for the smallest index ``i`` in ``cdf[start : start + n]``
    satisfying ``cdf[start + i] >= q``.

    What it does
    ------------
    Performs standard lower-bound binary search over ``[0, n - 1]`` and maps the winning bin
    index ``lo`` back to the support value ``min_val + lo * bin_size``.

    Why it is needed
    ----------------
    Once a CDF is built, binary search answers each quantile query in ``O(log n)`` instead of
    ``O(n)``. Initializing ``hi = n - 1`` (the last valid bin index) also gracefully handles
    the edge case ``q > cdf[-1]`` caused by floating-point sum ``1 - eps``: the loop converges
    to ``lo = n - 1`` (the maximum support value), matching :func:`_pmf_quantile_scalar_numba`.

    Where it is used
    ----------------
    - :func:`_pmf_quantiles_numba` (multi-query quantile lookup and ``DiscreteDistribution.sample``)
    - :func:`_batch_cdf_quantiles_numba` (batch lookup over precomputed flat CDF tables)
    """
    if q <= 0.0 or n <= 1:
        return min_val
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf[start + mid] >= q:
            hi = mid
        else:
            lo = mid + 1
    return min_val + lo * bin_size

@njit(cache=True)
def _pmf_quantiles_numba(pmf: np.ndarray, min_val: int, bin_size: int, q_arr: np.ndarray) -> np.ndarray:
    """
    Vectorized quantile evaluation on a single PMF with adaptive algorithm selection.

    What it does
    ------------
    Given ``m = len(q_arr)`` probability levels and a PMF of length ``n = len(pmf)``:
    - If ``m >= 8`` (`QUANTILE_BSEARCH_MIN_QUERIES`) and ``n >= 64`` (`QUANTILE_BSEARCH_MIN_SUPPORT`),
      builds the CDF once (`O(n)`) and binary-searches each query (`O(m log n)`).
    - Otherwise, runs the zero-allocation early-exit linear scan per query.

    Why it is needed
    ----------------
    :meth:`DiscreteDistribution.quantile` and :meth:`DiscreteDistribution.sample` are called
    both with 1–3 queries (where allocating a CDF is wasted work) and with 10,000+ uniform
    random numbers during Monte Carlo sampling (where linear scan would be 70x slower).
    Both paths return identical integers.

    Where it is used
    ----------------
    - :meth:`DiscreteDistribution.quantile`
    - :meth:`DiscreteDistribution.sample`
    """
    m = len(q_arr)
    n = len(pmf)
    out = np.empty(m, dtype=np.int64)
    if m >= QUANTILE_BSEARCH_MIN_QUERIES and n >= QUANTILE_BSEARCH_MIN_SUPPORT:
        cdf = _pmf_to_cdf_numba(pmf)
        for k in range(m):
            out[k] = _cdf_quantile_scalar_numba(cdf, 0, n, min_val, bin_size, q_arr[k])
    else:
        for k in range(m):
            out[k] = _pmf_quantile_scalar_numba(pmf, min_val, bin_size, q_arr[k])
    return out

@njit(cache=True)
def _pmf_quantiles_linear_numba(pmf: np.ndarray, min_val: int, bin_size: int, q_arr: np.ndarray) -> np.ndarray:
    """
    Reference linear-scan quantile implementation (``O(m * n)``).

    Where it is used
    ----------------
    Used in ``tests/test_quantile_search.py`` to verify that adaptive binary search
    (:func:`_pmf_quantiles_numba`) produces bit-identical results to linear scan.
    """
    m = len(q_arr)
    out = np.empty(m, dtype=np.int64)
    for k in range(m):
        out[k] = _pmf_quantile_scalar_numba(pmf, min_val, bin_size, q_arr[k])
    return out

@njit(cache=True)
def _build_cdfs_flat_numba(pmf_flat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """
    Build running-max CDFs for a batch of variable-length PMFs packed into a single 1D array.

    What it does
    ------------
    ``pmf_flat`` stores ``K`` PMFs back-to-back, where PMF ``i`` occupies slice
    ``pmf_flat[offsets[i] : offsets[i + 1]]``. Computes the cumulative sum (with running max)
    within each segment and returns ``cdf_flat`` with the exact same offsets.

    Why it is needed
    ----------------
    Packing variable-length PMFs into a single contiguous 1D array avoids Numba `typed.List`
    boxing overhead when repeatedly querying a collection of distributions.

    Where it is used
    ----------------
    Called by :func:`build_cdf_table`.
    """
    cdf_flat = np.empty(len(pmf_flat), dtype=np.float64)
    for i in range(len(offsets) - 1):
        s = offsets[i]
        e = offsets[i + 1]
        csum = 0.0
        run_max = -np.inf
        for j in range(s, e):
            csum += pmf_flat[j]
            if csum > run_max:
                run_max = csum
            cdf_flat[j] = run_max
    return cdf_flat

@njit(cache=True)
def _batch_cdf_quantiles_numba(
    cdf_flat: np.ndarray,
    offsets: np.ndarray,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """
    Binary-search one quantile level ``alphas[i]`` per product on precomputed flat CDFs.

    What it does
    ------------
    For each distribution ``i = 0, ..., n - 1``, binary-searches ``cdf_flat[offsets[i]:offsets[i+1]]``
    for ``alphas[i]`` in ``O(log n_i)`` time.

    Where it is used
    ----------------
    Used with :func:`build_cdf_table` or :func:`_build_prefix_cdfs_numba` when evaluating
    repeated quantile vectors across a batch of distributions (e.g. in ``tests/test_quantile_search.py``).
    """
    n = len(offsets) - 1
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        s = offsets[i]
        out[i] = _cdf_quantile_scalar_numba(
            cdf_flat, s, offsets[i + 1] - s, int(mins[i]), int(bin_sizes[i]), float(alphas[i])
        )
    return out

@njit(cache=True)
def _build_prefix_cdfs_numba(pmfs: NumbaList, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build only the first ``lengths[i]`` CDF bins of each PMF in ``pmfs`` into a flat layout.

    What it does
    ------------
    Allocates a flat array sized to ``sum(lengths)`` and computes the running-max CDF of each
    ``pmfs[i]`` only up to index ``lengths[i] - 1``.

    Why it is needed
    ----------------
    When an upper bound on the answer index is already known for every distribution ``i``
    (for instance, after computing the unconstrained ``k = 0`` newsvendor solution, increasing
    the shadow price ``k > 0`` can only *decrease* each product's critical fractile and order
    quantity), we never need CDF bins beyond the unconstrained index. Building only the prefix
    avoids summing long upper tails that binary search will never visit.

    Where it is used
    ----------------
    Tested and benchmarked in ``tests/test_quantile_search.py``.
    """
    n = len(pmfs)
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        li = lengths[i]
        if li > len(pmfs[i]):
            li = len(pmfs[i])
        if li < 1:
            li = 1
        offsets[i + 1] = offsets[i] + li
    cdf_flat = np.empty(offsets[n], dtype=np.float64)
    for i in range(n):
        p = pmfs[i]
        s = offsets[i]
        csum = 0.0
        run_max = -np.inf
        for j in range(offsets[i + 1] - s):
            csum += p[j]
            if csum > run_max:
                run_max = csum
            cdf_flat[s + j] = run_max
    return cdf_flat, offsets

def build_cdf_table(pmfs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Concatenate a list of PMF arrays and build all of their CDFs in one compiled pass.

    What it does
    ------------
    Packs ``pmfs`` into a single contiguous array ``pmf_flat`` with index boundaries ``offsets``
    and calls :func:`_build_cdfs_flat_numba`.

    Returns
    -------
    cdf_flat : np.ndarray
        1D array containing all CDFs concatenated back-to-back.
    offsets : np.ndarray
        1D integer array of length ``len(pmfs) + 1`` where distribution ``i`` occupies
        ``cdf_flat[offsets[i] : offsets[i + 1]]``.

    Where it is used
    ----------------
    Paired with :func:`_batch_cdf_quantiles_numba` when querying the same list of distributions
    across many iterations.
    """
    lengths = np.fromiter((len(p) for p in pmfs), dtype=np.int64, count=len(pmfs))
    offsets = np.zeros(len(pmfs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if len(pmfs) == 0:
        return np.empty(0, dtype=np.float64), offsets
    pmf_flat = np.ascontiguousarray(np.concatenate(pmfs), dtype=np.float64)
    return _build_cdfs_flat_numba(pmf_flat, offsets), offsets

@njit(cache=True)
def _batch_pmf_quantiles_numba(
    pmfs: NumbaList,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """
    Evaluate one quantile ``alphas[i]`` for each product distribution ``i`` in compiled code.

    What it does
    ------------
    Loops over ``i = 0, ..., len(pmfs) - 1`` and calls :func:`_pmf_quantile_scalar_numba`
    for ``(pmfs[i], mins[i], bin_sizes[i], alphas[i])``.

    Why it is needed
    ----------------
    Eliminates Python loop overhead and temporary CDF allocations when computing target
    inventories across thousands of SKUs (either at a fixed service level or inside each
    step of the multi-product newsvendor binary search).

    Where it is used
    ----------------
    - :func:`opti_stock.inventory.newsvendor.solve_multi_product_newsvendor`
    - :func:`opti_stock.inventory.simulation.resolve_target_inventory`
    """
    n = len(pmfs)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = _pmf_quantile_scalar_numba(pmfs[i], int(mins[i]), int(bin_sizes[i]), float(alphas[i]))
    return out

@njit(cache=True)
def _batch_pmf_quantiles_round_numba(
    pmfs: NumbaList,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """
    Evaluate one nearest-integer linearly-interpolated quantile ``alphas[i]`` for each
    product distribution ``i`` in compiled code.
    """
    n = len(pmfs)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = _pmf_quantile_round_scalar_numba(pmfs[i], int(mins[i]), int(bin_sizes[i]), float(alphas[i]))
    return out

@njit(cache=True)
def _pmf_crps_scalar_numba(pmf: np.ndarray, min_val: int, bin_size: int, y: float) -> float:
    """
    Compute the exact Continuous/Discrete Ranked Probability Score (CRPS) for one observation ``y``
    directly from a discrete PMF in ``O(1)`` auxiliary memory.

    What it does
    ------------
    Evaluates the integral:

        CRPS(F, y) = int_{-inf}^{+inf} (F(x) - 1{x >= y})^2 dx

    Because a discrete distribution has a step-function CDF that is constant (`F(x) = csum`) on
    each interval ``[x_lo, x_hi) = [min_val + i * bin_size, min_val + (i + 1) * bin_size)``:
    - For ``x < x_first`` (`F(x) = 0`): if ``y < x_first``, ``(0 - 1)^2 = 1`` integrates to ``x_first - y``.
    - On each interior step ``[x_lo, x_hi)`` of width ``step = bin_size``:
      * If ``y <= x_lo``, ``1{x >= y} = 1``, so the integrand is ``(1 - csum)^2 * step``.
      * If ``y >= x_hi``, ``1{x >= y} = 0``, so the integrand is ``csum^2 * step``.
      * If ``x_lo < y < x_hi`` (non-integer ``y`` or ``bin_size > 1``), the interval splits at ``y``.
    - For ``x >= x_last`` (`F(x) = 1`): if ``y > x_last``, ``(1 - 0)^2 = 1`` integrates to ``y - x_last``.

    Why it is needed
    ----------------
    CRPS is the standard proper scoring rule for evaluating full predictive distributions in
    the same units as demand. Computing it on the fly without allocating a CDF array makes
    evaluating tens of thousands of DDLT distributions fast and memory-free.

    Where it is used
    ----------------
    - :func:`_pmf_crps_numba`
    - :meth:`DiscreteDistribution.crps`
    - :func:`opti_stock.evaluation.ddlt_calibration._ddlt_calibration_kernel`
    """
    n = len(pmf)
    x_first = float(min_val)
    x_last = float(min_val + (n - 1) * bin_size)
    score = 0.0
    # Contribution from (-inf, x_first) when observation y is below the support minimum:
    if y < x_first:
        score += x_first - y

    csum = 0.0
    step = float(bin_size)
    # Contribution from each step interval [x_lo, x_hi) between support points:
    for i in range(n - 1):
        csum += pmf[i]
        if csum > 1.0:
            csum = 1.0
        x_lo = float(min_val + i * bin_size)
        x_hi = x_lo + step
        if y <= x_lo:
            diff = 1.0 - csum
            score += step * diff * diff
        elif y >= x_hi:
            score += step * csum * csum
        else:
            diff = 1.0 - csum
            score += (y - x_lo) * csum * csum + (x_hi - y) * diff * diff

    # Contribution from [x_last, +inf) when observation y exceeds the support maximum:
    if y > x_last:
        score += y - x_last
    return score

@njit(cache=True)
def _pmf_crps_numba(pmf: np.ndarray, min_val: int, bin_size: int, y_arr: np.ndarray) -> np.ndarray:
    """
    Vectorized CRPS evaluation on a single PMF across an array of observations ``y_arr``.

    Where it is used
    ----------------
    Called by :meth:`DiscreteDistribution.crps` when given a 1D/ND array of observations.
    """
    m = len(y_arr)
    out = np.empty(m, dtype=np.float64)
    for k in range(m):
        out[k] = _pmf_crps_scalar_numba(pmf, min_val, bin_size, float(y_arr[k]))
    return out
