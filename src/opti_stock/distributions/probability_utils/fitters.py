"""Closed-form method-of-moments fitters, batch parametric wrapper, and diagnostic plotting."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from opti_stock.distributions.probability_utils.decensoring import (
    _fit_batch_series_censored_em_numba,
)
from opti_stock.distributions.probability_utils.hurdle import (
    DISTR_ID_BINOM,
    DISTR_ID_GEOM,
    DISTR_ID_HURDLE_NBINOM,
    DISTR_ID_HURDLE_POISSON,
    DISTR_ID_NBINOM,
    DISTR_ID_POISSON,
    DISTR_ID_UNIFORM,
    DISTR_NAMES,
    _solve_ztp_lambda_numba,
    _solve_ztnb2_moments_numba,
    hurdle_nbinom_dist,
    hurdle_poisson_dist,
)
from opti_stock.distributions.probability_utils.numba_fitters import (
    _fit_batch_series_numba,
)


def rmse_discrete(data: np.ndarray, distr, params: tuple) -> float:
    """
    Compute the Root Mean Squared Error (scaled by 100, in percentage points) between an
    empirical histogram of ``data`` and the theoretical PMF ``distr.pmf(x, *params)``
    over ``[min(min(data), support_low), max(data)]``.

    Used by :func:`compute_best_fit_distribution` to select the best parametric family.
    """
    low = int(np.min(data))
    high = int(np.max(data))
    supp_low, _ = distr.support(*params)
    start = min(low, int(supp_low)) if np.isfinite(supp_low) else low
    x = np.arange(start, high + 1)
    values, counts = np.unique(data, return_counts=True)
    counts = counts / np.sum(counts)
    hist = dict(zip(values, counts))
    pmf = np.asarray(distr.pmf(x, *params), dtype=np.float64)
    hist_vals = np.array([hist.get(int(val), 0.0) for val in x], dtype=np.float64)
    rmse = 100.0 * float(np.sqrt(np.mean((pmf - hist_vals) ** 2)))
    return rmse

def fit_nbinom(data: np.ndarray) -> tuple[float, float, int]:
    """
    Method-of-moments estimator for ``scipy.stats.nbinom(n, p, loc)``.

    Shifts ``x = data - min(data)`` and matches sample mean ``mu`` and variance ``var``:
    since ``E[X] = n * (1 - p) / p`` and ``Var(X) = n * (1 - p) / p^2 = E[X] / p``,
    we have ``p = min(mu / var, 0.999)`` and ``n = p * mu / (1 - p)``.
    """
    loc = int(np.min(data))
    x = data - loc
    mu = float(np.mean(x))
    var = float(np.var(x))
    if mu == 0.0:
        return (1.0, 1.0, loc)
    p0 = min(mu / var, 0.999) if var > 0.0 else 0.999
    n0 = p0 * mu / (1.0 - p0)
    return (float(n0), float(p0), loc)

def fit_binom(data: np.ndarray) -> tuple[int, float, int]:
    """
    Method-of-moments estimator for ``scipy.stats.binom(n, p, loc)`` with ``loc = min(data)``,
    ``n = max(data) - min(data)``, and ``p = mean(data - loc) / n``.
    """
    loc = int(np.min(data))
    high = int(np.max(data))
    n = int(high - loc)
    if n == 0:
        return (1, 0.0, loc)
    mu = float(np.mean(data - loc))
    p = mu / n
    return (n, float(p), loc)

def fit_poisson(data: np.ndarray) -> tuple[float, int]:
    """
    Method-of-moments estimator for ``scipy.stats.poisson(mu, loc)`` with ``loc = min(data)``
    and ``mu = mean(data - loc)``.
    """
    loc = int(np.min(data))
    mu = float(np.mean(data - loc))
    return (mu, loc)

def fit_geom(data: np.ndarray) -> tuple[float, int]:
    """
    Method-of-moments estimator for ``scipy.stats.geom(p, loc)`` (supported on ``{loc+1, loc+2, ...}``)
    with ``loc = min(data) - 1`` and ``p = 1 / mean(data - min(data) + 1)``.
    """
    loc = int(np.min(data))
    mu = float(np.mean(data - loc + 1))
    return (1.0 / mu, loc - 1)

def fit_uniform(data: np.ndarray) -> tuple[int, int, int]:
    """
    Estimator for ``scipy.stats.randint(low, high, loc=0)`` over ``[min(data), max(data)]``
    (note: SciPy's ``randint(low, high)`` has support ``{low, ..., high - 1}``).
    """
    low = int(np.min(data))
    high = int(np.max(data)) + 1
    return (low, high, 0)

def fit_hurdle_poisson(data: np.ndarray) -> tuple[float, float, int]:
    """
    Method-of-moments / MLE estimator for :data:`hurdle_poisson_dist` ``(pi, lam, loc)``.

    For non-negative count data (``min(data) >= 0``), places the hurdle at ``loc = 0``,
    estimates ``pi = mean(data > 0)``, and solves ``lam / (1 - exp(-lam)) = mean(data[data > 0])``
    via :func:`_solve_ztp_lambda_numba`.
    """
    min_val = int(np.min(data))
    loc = min_val if min_val < 0 else 0
    y = np.asarray(data, dtype=np.float64) - float(loc)
    pos = y[y > 0.0]
    if len(pos) == 0:
        return (0.0, 0.0, loc)
    pi = float(len(pos)) / float(len(y))
    m_pos = float(np.mean(pos))
    lam = float(_solve_ztp_lambda_numba(m_pos))
    return (pi, lam, loc)

def fit_hurdle_nbinom(data: np.ndarray) -> tuple[float, float, float] | tuple[float, float, float, int]:
    """
    Method-of-moments estimator for :data:`hurdle_nbinom_dist` ``(pi, lam, alpha[, loc])``.

    For non-negative count data (``min(data) >= 0``), places the hurdle at ``0`` and returns
    the 3-tuple ``(pi, lam, alpha)`` so it fits directly into ``series_metadata``'s
    ``distr_param_0..2`` columns. Solves the exact 1D monotone ZTNB2 moment equation via
    :func:`_solve_ztnb2_moments_numba` (gracefully returning ``alpha = 0.0`` when positive
    counts are equidispersed or underdispersed relative to ZTP).
    """
    min_val = int(np.min(data))
    loc = min_val if min_val < 0 else 0
    y = np.asarray(data, dtype=np.float64) - float(loc)
    pos = y[y > 0.0]
    if len(pos) == 0:
        return (0.0, 0.0, 0.0) if loc == 0 else (0.0, 0.0, 0.0, loc)
    pi = float(len(pos)) / float(len(y))
    m_pos = float(np.mean(pos))
    v_pos = float(np.var(pos))
    lam, alpha = _solve_ztnb2_moments_numba(m_pos, v_pos)
    if loc == 0:
        return (pi, float(lam), float(alpha))
    return (pi, float(lam), float(alpha), loc)

def unpack_numba_fit_result(distr_id: int, p0: float, p1: float, p2: float, p3: float = 0.0) -> tuple[str, tuple]:
    """Convert raw Numba output ``(distr_id, p0, p1, p2, p3)`` to ``(distr_name, params_tuple)``."""
    did = int(distr_id)
    name = DISTR_NAMES[did]
    if did == DISTR_ID_NBINOM:
        return name, (float(p0), float(p1), int(round(p2)))
    if did == DISTR_ID_BINOM:
        return name, (int(round(p0)), float(p1), int(round(p2)))
    if did == DISTR_ID_POISSON:
        return name, (float(p0), int(round(p1)))
    if did == DISTR_ID_GEOM:
        return name, (float(p0), int(round(p1)))
    if did == DISTR_ID_UNIFORM:
        return name, (int(round(p0)), int(round(p1)), int(round(p2)))
    if did == DISTR_ID_HURDLE_POISSON:
        return name, (float(p0), float(p1), int(round(p2)))
    loc_i = int(round(p3))
    if loc_i == 0:
        return name, (float(p0), float(p1), float(p2))
    return name, (float(p0), float(p1), float(p2), loc_i)

def fit_best_parametric_batch(
    flat_data: np.ndarray,
    offsets: np.ndarray,
    flat_censored: np.ndarray | None = None,
    em_iters: int = 3,
) -> tuple[list[str], np.ndarray]:
    """
    Fit the best parametric distribution across all 7 families for ``M`` series in parallel via Numba.

    Parameters
    ----------
    flat_data : 1D np.ndarray of int64
        Concatenated training demand observations across all ``M`` series.
    offsets : 1D np.ndarray of int64 of length ``M + 1``
        CSR slice boundaries ``[start_0, start_1, ..., total_len]``.
    flat_censored : optional 1D np.ndarray of uint8 / int8 / bool
        Optional right-censoring / stockout indicator aligned with ``flat_data``. When supplied
        and any entry is non-zero, runs :func:`_fit_batch_series_censored_em_numba` for ``em_iters``
        E-M passes so right-censored stockouts do not bias the fitted distributions low.
    em_iters : int, default 3
        Number of expected-histogram EM iterations when ``flat_censored`` has censored entries.

    Returns
    -------
    names : list[str] of length ``M``
        Selected best-fit distribution name per series.
    param_cols : 2D np.ndarray of float64, shape ``(M, 3)``
        Columns ``[distr_param_0, distr_param_1, distr_param_2]`` (with ``np.nan`` for unused
        3rd parameter slots on 2-parameter ``poisson`` and ``geom`` families).
    """
    flat_i64 = np.ascontiguousarray(flat_data, dtype=np.int64)
    off_i64 = np.ascontiguousarray(offsets, dtype=np.int64)
    if flat_censored is not None:
        cens_u8 = np.ascontiguousarray(flat_censored, dtype=np.uint8)
        if np.any(cens_u8 != 0):
            ids, raw_params = _fit_batch_series_censored_em_numba(flat_i64, cens_u8, off_i64, int(em_iters))
        else:
            ids, raw_params = _fit_batch_series_numba(flat_i64, off_i64)
    else:
        ids, raw_params = _fit_batch_series_numba(flat_i64, off_i64)

    m = len(ids)
    names: list[str] = [""] * m
    out_params = np.full((m, 3), np.nan, dtype=np.float64)

    for s in range(m):
        did = int(ids[s])
        if did < 0:
            # Rare >250k-unit series Python fallback:
            from opti_stock.distributions.discrete import _compute_best_fit_python

            bf_name, bf_params = _compute_best_fit_python(flat_i64[off_i64[s] : off_i64[s + 1]])
            names[s] = bf_name
            for j in range(min(len(bf_params), 3)):
                out_params[s, j] = float(bf_params[j])
        else:
            names[s] = DISTR_NAMES[did]
            out_params[s, 0] = raw_params[s, 0]
            out_params[s, 1] = raw_params[s, 1]
            if did not in (DISTR_ID_POISSON, DISTR_ID_GEOM):
                out_params[s, 2] = raw_params[s, 2]

    return names, out_params

def plot_distr_fit(data: np.ndarray, distr, params: tuple):
    """Plot the empirical histogram of ``data`` against a fitted discrete PMF ``distr(*params)``."""
    import matplotlib.pyplot as plt  # optional, imported lazily (plotting only)
    from matplotlib.ticker import MaxNLocator

    data = np.array(np.round(data), dtype=int)
    x_u, y_u = np.unique(data, return_counts=True)
    y_u = y_u / np.sum(y_u)
    hist = dict(zip(x_u, y_u))
    low, high = int(np.min(data)), int(np.max(data))
    x = np.arange(low, high + 1)
    y_fit = distr.pmf(x, *params)
    y = np.array([hist.get(int(k), 0.0) for k in x])
    plt.figure()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.bar(x, y, color="orange", label="data")
    plt.vlines(x, 0, y_fit, color="blue", label="fit")
    plt.legend(loc="best")
