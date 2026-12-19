"""
Method-of-moments fitting, Zero-Hurdle discrete distributions, goodness-of-fit utilities,
and Numba-accelerated batch fitting / right-censored OOS de-censoring kernels.

What this module does
---------------------
1. Provides closed-form / 1D-monotone method-of-moments parameter estimators for 7 discrete
   parametric families:
   - ``fit_nbinom`` -> ``scipy.stats.nbinom(n, p, loc)``
   - ``fit_binom`` -> ``scipy.stats.binom(n, p, loc)``
   - ``fit_poisson`` -> ``scipy.stats.poisson(mu, loc)``
   - ``fit_geom`` -> ``scipy.stats.geom(p, loc)``
   - ``fit_uniform`` -> ``scipy.stats.randint(low, high, loc=0)``
   - ``fit_hurdle_poisson`` -> ``hurdle_poisson_dist(pi, lam, loc=0)``
   - ``fit_hurdle_nbinom`` -> ``hurdle_nbinom_dist(pi, lam, alpha[, loc=0])``
2. Defines SciPy-compatible discrete distribution objects :data:`hurdle_poisson_dist` and
   :data:`hurdle_nbinom_dist` implementing ``.pmf``, ``.cdf``, ``.sf``, ``.ppf``, ``.mean``,
   and ``.support``.
3. Provides parallel Numba kernels (`@njit(parallel=True, nogil=True, cache=True)`) for:
   - Single-series and multi-thousand-series best-fit parametric distribution selection
     (:func:`fit_best_parametric_single`, :func:`fit_best_parametric_batch`),
   - Right-censored Expectation-Maximization (EM) distribution fitting on expected histograms
     (:func:`fit_best_parametric_censored_batch`),
   - Conditional tail expectation OOS de-censoring
     ``E[D | D >= c] = (mu - sum_{k < c} k p(k)) / (1 - sum_{k < c} p(k))``
     with exact upper-tail ratio recurrence when ``F(c - 1) >= 0.99`` so extreme censoring caps
     never suffer floating-point cancellation (:func:`conditional_tail_mean_parametric`,
     :func:`decensor_series_batch_numba`).
"""
from __future__ import annotations

import math
from numba import njit, prange
import numpy as np
from scipy import stats

# Integer IDs used across Numba kernels (matching `DISTR_NAMES` order):
DISTR_ID_NBINOM = 0
DISTR_ID_BINOM = 1
DISTR_ID_POISSON = 2
DISTR_ID_GEOM = 3
DISTR_ID_UNIFORM = 4
DISTR_ID_HURDLE_POISSON = 5
DISTR_ID_HURDLE_NBINOM = 6

DISTR_NAMES: tuple[str, ...] = (
    "nbinom",
    "binom",
    "poisson",
    "geom",
    "uniform",
    "hurdle_poisson",
    "hurdle_nbinom",
)
DISTR_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DISTR_NAMES)}


# ---------------------------------------------------------------------------
# Numba low-level helpers: ZTP / ZTNB2 1D monotone method-of-moments solvers
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _solve_ztp_lambda_numba(m_pos: float) -> float:
    """
    Solve ``lam / (1 - exp(-lam)) = m_pos`` for ``lam >= 0`` via 48-step bisection.
    The mapping ``lam -> lam / (1 - exp(-lam))`` is strictly increasing on ``(0, inf)``
    with limit ``1`` as ``lam -> 0+``.
    """
    if m_pos <= 1.0 + 1e-9:
        return max(2.0 * (m_pos - 1.0), 0.0)
    lo = 1e-11
    hi = max(m_pos + 1.0, 2.0)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        pos_mass = -math.expm1(-mid) if mid < 40.0 else 1.0
        val = mid / pos_mass
        if val < m_pos:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(nogil=True, cache=True)
def _solve_ztnb2_moments_numba(m_pos: float, v_pos: float) -> tuple[float, float]:
    """
    Closed-form + 1D monotone bisection method-of-moments estimator for Zero-Truncated NB2
    ``(lam, alpha)`` given positive sample mean ``m_pos = E[Y | Y > 0]`` and positive sample
    variance ``v_pos = Var(Y | Y > 0)``.

    Algebraic reduction
    -------------------
    For ZTNB2(lam, alpha):
        m_+ = lam / (1 - (1 + alpha * lam)^(-1 / alpha))
        v_+ = m_+ * (1 + (1 + alpha) * lam - m_+)
    Therefore ``(1 + alpha) * lam = C`` where ``C = v_+ / m_+ + m_+ - 1 > 0``, eliminating
    ``lam(alpha) = C / (1 + alpha)`` and leaving a strictly decreasing 1D equation in ``log(alpha)``.
    When ``v_pos <= v_ZTP``, returns the Poisson limit ``(lam_ztp, 0.0)``.
    """
    if m_pos <= 1.0 + 1e-7:
        return max(2.0 * (m_pos - 1.0), 0.0), 0.0

    lam_ztp = _solve_ztp_lambda_numba(m_pos)
    v_ztp = m_pos * (1.0 + lam_ztp - m_pos)
    if v_pos <= v_ztp + 1e-9:
        return lam_ztp, 0.0

    c_const = (v_pos / m_pos) + m_pos - 1.0
    if c_const <= 1e-12:
        return lam_ztp, 0.0

    lo = -14.0  # alpha ~ 8.3e-7
    hi = 10.0   # alpha ~ 22026
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        alpha = math.exp(mid)
        lam = c_const / (1.0 + alpha)
        u = alpha * lam
        log_p0 = -(1.0 / alpha) * math.log1p(u) if u > 0.0 else 0.0
        if log_p0 > -1e-12:
            f_val = 1.0 + 0.5 * (1.0 + alpha) * lam
        elif log_p0 < -45.0:
            f_val = lam
        else:
            f_val = lam / (-math.expm1(log_p0))
        # f_val(alpha) is strictly decreasing in alpha:
        if f_val > m_pos:
            lo = mid
        else:
            hi = mid

    alpha_hat = math.exp(0.5 * (lo + hi))
    lam_hat = c_const / (1.0 + alpha_hat)
    return lam_hat, alpha_hat


# ---------------------------------------------------------------------------
# SciPy-compatible Zero-Hurdle Discrete Distribution classes
# ---------------------------------------------------------------------------


class _HurdlePoissonDist:
    """
    SciPy-compatible discrete Zero-Hurdle Poisson distribution ``(pi, lam, loc=0)``.

    Parameterization
    ----------------
    For shifted count ``Y = X - loc`` on ``{0, 1, 2, ...}``:
    - ``P(X = loc) = 1 - pi``
    - ``P(X = loc + k) = pi * exp(-lam) * lam^k / (k! * (1 - exp(-lam)))`` for integer ``k >= 1``
    As ``lam -> 0+``, the positive ZTP component converges to a point mass at ``loc + 1``.
    """

    name = "hurdle_poisson"

    @staticmethod
    def _parse_params(pi: float, lam: float, loc: float = 0) -> tuple[float, float, int]:
        pi_f = float(np.clip(float(pi), 0.0, 1.0))
        lam_f = max(float(lam), 0.0)
        loc_i = int(round(float(loc)))
        return pi_f, lam_f, loc_i

    def support(self, pi: float, lam: float, loc: float = 0) -> tuple[int, float]:
        pi_f, lam_f, loc_i = self._parse_params(pi, lam, loc)
        if pi_f <= 0.0:
            return (loc_i, float(loc_i))
        low = loc_i + 1 if pi_f >= 1.0 else loc_i
        if lam_f <= 0.0:
            return (low, float(loc_i + 1))
        return (low, np.inf)

    def mean(self, pi: float, lam: float, loc: float = 0) -> float:
        pi_f, lam_f, loc_i = self._parse_params(pi, lam, loc)
        if pi_f <= 0.0:
            return float(loc_i)
        if lam_f <= 1e-12:
            return float(loc_i) + pi_f * (1.0 + 0.5 * lam_f)
        pos_mass = -math.expm1(-lam_f) if lam_f < 45.0 else 1.0
        return float(loc_i) + pi_f * (lam_f / pos_mass)

    def pmf(self, k: np.ndarray | float | int, pi: float, lam: float, loc: float = 0) -> np.ndarray | float:
        pi_f, lam_f, loc_i = self._parse_params(pi, lam, loc)
        is_scalar = np.ndim(k) == 0
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        out = np.zeros_like(k_arr, dtype=np.float64)
        is_int = np.isfinite(k_arr) & (np.floor(k_arr) == k_arr)
        y = k_arr - float(loc_i)

        zero_mask = is_int & (y == 0.0)
        if np.any(zero_mask):
            out[zero_mask] = 1.0 - pi_f

        if pi_f > 0.0:
            pos_mask = is_int & (y >= 1.0)
            if np.any(pos_mask):
                y_pos = y[pos_mask]
                if lam_f <= 1e-12:
                    out[pos_mask] = np.where(y_pos == 1.0, pi_f, 0.0)
                else:
                    pos_mass = -math.expm1(-lam_f) if lam_f < 45.0 else 1.0
                    out[pos_mask] = pi_f * stats.poisson.pmf(y_pos, lam_f) / pos_mass

        return float(out[0]) if is_scalar else out

    def sf(self, k: np.ndarray | float | int, pi: float, lam: float, loc: float = 0) -> np.ndarray | float:
        pi_f, lam_f, loc_i = self._parse_params(pi, lam, loc)
        is_scalar = np.ndim(k) == 0
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        y = np.floor(k_arr) - float(loc_i)
        out = np.zeros_like(k_arr, dtype=np.float64)

        below_zero = y < 0.0
        at_zero = y == 0.0
        above_zero = y >= 1.0

        out[below_zero] = 1.0
        out[at_zero] = pi_f
        if pi_f > 0.0 and np.any(above_zero):
            if lam_f <= 1e-12:
                out[above_zero] = 0.0
            else:
                pos_mass = -math.expm1(-lam_f) if lam_f < 45.0 else 1.0
                out[above_zero] = np.clip(pi_f * stats.poisson.sf(y[above_zero], lam_f) / pos_mass, 0.0, 1.0)

        return float(out[0]) if is_scalar else out

    def cdf(self, k: np.ndarray | float | int, pi: float, lam: float, loc: float = 0) -> np.ndarray | float:
        sf_val = self.sf(k, pi, lam, loc)
        if np.ndim(k) == 0:
            return float(1.0 - float(sf_val))
        return 1.0 - np.asarray(sf_val, dtype=np.float64)

    def ppf(self, q: np.ndarray | float, pi: float, lam: float, loc: float = 0) -> np.ndarray | float:
        pi_f, lam_f, loc_i = self._parse_params(pi, lam, loc)
        is_scalar = np.ndim(q) == 0
        q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((q_arr < 0.0) | (q_arr > 1.0)):
            out = np.full_like(q_arr, np.nan, dtype=np.float64)
            valid = (q_arr >= 0.0) & (q_arr <= 1.0)
            if np.any(valid):
                out[valid] = self.ppf(q_arr[valid], pi_f, lam_f, loc_i)
            return float(out[0]) if is_scalar else out

        low_supp = loc_i + 1 if pi_f >= 1.0 else loc_i
        out = np.full_like(q_arr, float(loc_i), dtype=np.float64)
        out[q_arr <= 0.0] = float(low_supp - 1)

        pos_q = (q_arr > (1.0 - pi_f)) & (q_arr > 0.0)
        if pi_f > 0.0 and np.any(pos_q):
            if lam_f <= 1e-12:
                out[pos_q] = float(loc_i + 1)
            else:
                p0 = math.exp(-lam_f) if lam_f < 700.0 else 0.0
                pos_mass = -math.expm1(-lam_f) if lam_f < 45.0 else 1.0
                u = np.clip((q_arr[pos_q] - (1.0 - pi_f)) / pi_f, 0.0, 1.0)
                q_base = np.clip(p0 + pos_mass * u, 0.0, 1.0 - 1e-16)
                y_q = np.maximum(1.0, stats.poisson.ppf(q_base, lam_f))
                y_q = np.where(q_arr[pos_q] >= 1.0, np.inf, y_q)
                out[pos_q] = float(loc_i) + y_q

        if pi_f >= 1.0:
            zero_to_pos = (q_arr > 0.0) & (~pos_q)
            out[zero_to_pos] = float(loc_i + 1)

        return float(out[0]) if is_scalar else out


class _HurdleNBinomDist:
    """
    SciPy-compatible discrete Zero-Hurdle Negative Binomial (NB2) distribution
    ``(pi, lam, alpha[, loc=0])``.

    Parameterization
    ----------------
    For shifted count ``Y = X - loc`` on ``{0, 1, 2, ...}``:
    - ``P(X = loc) = 1 - pi``
    - For integer ``k >= 1``, ``Y | Y > 0`` follows a Zero-Truncated NB2 distribution with
      untruncated mean ``lam > 0`` and dispersion ``alpha >= 0`` (``r = 1 / alpha``,
      ``p = r / (r + lam)`` in ``scipy.stats.nbinom(r, p)``).
    - Seamlessly reduces to :class:`_HurdlePoissonDist` as ``alpha -> 0+``.
    - Accepts 3 parameters ``(pi, lam, alpha)`` (``loc = 0``) so it fits natively into
      ``series_metadata``'s ``(distr_param_0, distr_param_1, distr_param_2)`` columns, as well
      as 4 parameters ``(pi, lam, alpha, loc)`` after :meth:`DiscreteDistribution.shift`.
    """

    name = "hurdle_nbinom"

    @staticmethod
    def _parse_params(pi: float, lam: float, alpha: float, loc: float = 0) -> tuple[float, float, float, int]:
        pi_f = float(np.clip(float(pi), 0.0, 1.0))
        lam_f = max(float(lam), 0.0)
        alpha_f = max(float(alpha), 0.0) if np.isfinite(alpha) else 0.0
        loc_i = int(round(float(loc)))
        return pi_f, lam_f, alpha_f, loc_i

    def support(self, pi: float, lam: float, alpha: float, loc: float = 0) -> tuple[int, float]:
        pi_f, lam_f, _, loc_i = self._parse_params(pi, lam, alpha, loc)
        if pi_f <= 0.0:
            return (loc_i, float(loc_i))
        low = loc_i + 1 if pi_f >= 1.0 else loc_i
        if lam_f <= 0.0:
            return (low, float(loc_i + 1))
        return (low, np.inf)

    def mean(self, pi: float, lam: float, alpha: float, loc: float = 0) -> float:
        pi_f, lam_f, alpha_f, loc_i = self._parse_params(pi, lam, alpha, loc)
        if pi_f <= 0.0:
            return float(loc_i)
        if lam_f <= 1e-12:
            return float(loc_i) + pi_f
        if alpha_f <= 1e-12:
            return hurdle_poisson_dist.mean(pi_f, lam_f, loc_i)
        log_p0 = -(1.0 / alpha_f) * math.log1p(alpha_f * lam_f)
        if log_p0 > -1e-12:
            cond_mu = 1.0 + 0.5 * (1.0 + alpha_f) * lam_f
        elif log_p0 < -45.0:
            cond_mu = max(lam_f, 1.0)
        else:
            cond_mu = max(lam_f / (-math.expm1(log_p0)), 1.0)
        return float(loc_i) + pi_f * cond_mu

    def pmf(
        self, k: np.ndarray | float | int, pi: float, lam: float, alpha: float, loc: float = 0
    ) -> np.ndarray | float:
        pi_f, lam_f, alpha_f, loc_i = self._parse_params(pi, lam, alpha, loc)
        if alpha_f <= 1e-12:
            return hurdle_poisson_dist.pmf(k, pi_f, lam_f, loc_i)

        is_scalar = np.ndim(k) == 0
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        out = np.zeros_like(k_arr, dtype=np.float64)
        is_int = np.isfinite(k_arr) & (np.floor(k_arr) == k_arr)
        y = k_arr - float(loc_i)

        zero_mask = is_int & (y == 0.0)
        if np.any(zero_mask):
            out[zero_mask] = 1.0 - pi_f

        if pi_f > 0.0:
            pos_mask = is_int & (y >= 1.0)
            if np.any(pos_mask):
                y_pos = y[pos_mask]
                if lam_f <= 1e-12:
                    out[pos_mask] = np.where(y_pos == 1.0, pi_f, 0.0)
                else:
                    r = 1.0 / alpha_f
                    p = r / (r + lam_f)
                    log_p0 = -(1.0 / alpha_f) * math.log1p(alpha_f * lam_f)
                    pos_mass = -math.expm1(log_p0) if log_p0 > -45.0 else 1.0
                    if pos_mass <= 1e-15:
                        out[pos_mask] = np.where(y_pos == 1.0, pi_f, 0.0)
                    else:
                        out[pos_mask] = pi_f * stats.nbinom.pmf(y_pos, r, p) / pos_mass

        return float(out[0]) if is_scalar else out

    def sf(
        self, k: np.ndarray | float | int, pi: float, lam: float, alpha: float, loc: float = 0
    ) -> np.ndarray | float:
        pi_f, lam_f, alpha_f, loc_i = self._parse_params(pi, lam, alpha, loc)
        if alpha_f <= 1e-12:
            return hurdle_poisson_dist.sf(k, pi_f, lam_f, loc_i)

        is_scalar = np.ndim(k) == 0
        k_arr = np.atleast_1d(np.asarray(k, dtype=np.float64))
        y = np.floor(k_arr) - float(loc_i)
        out = np.zeros_like(k_arr, dtype=np.float64)

        below_zero = y < 0.0
        at_zero = y == 0.0
        above_zero = y >= 1.0

        out[below_zero] = 1.0
        out[at_zero] = pi_f
        if pi_f > 0.0 and np.any(above_zero):
            if lam_f <= 1e-12:
                out[above_zero] = 0.0
            else:
                r = 1.0 / alpha_f
                p = r / (r + lam_f)
                log_p0 = -(1.0 / alpha_f) * math.log1p(alpha_f * lam_f)
                pos_mass = -math.expm1(log_p0) if log_p0 > -45.0 else 1.0
                if pos_mass <= 1e-15:
                    out[above_zero] = 0.0
                else:
                    out[above_zero] = np.clip(pi_f * stats.nbinom.sf(y[above_zero], r, p) / pos_mass, 0.0, 1.0)

        return float(out[0]) if is_scalar else out

    def cdf(
        self, k: np.ndarray | float | int, pi: float, lam: float, alpha: float, loc: float = 0
    ) -> np.ndarray | float:
        sf_val = self.sf(k, pi, lam, alpha, loc)
        if np.ndim(k) == 0:
            return float(1.0 - float(sf_val))
        return 1.0 - np.asarray(sf_val, dtype=np.float64)

    def ppf(
        self, q: np.ndarray | float, pi: float, lam: float, alpha: float, loc: float = 0
    ) -> np.ndarray | float:
        pi_f, lam_f, alpha_f, loc_i = self._parse_params(pi, lam, alpha, loc)
        if alpha_f <= 1e-12:
            return hurdle_poisson_dist.ppf(q, pi_f, lam_f, loc_i)

        is_scalar = np.ndim(q) == 0
        q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((q_arr < 0.0) | (q_arr > 1.0)):
            out = np.full_like(q_arr, np.nan, dtype=np.float64)
            valid = (q_arr >= 0.0) & (q_arr <= 1.0)
            if np.any(valid):
                out[valid] = self.ppf(q_arr[valid], pi_f, lam_f, alpha_f, loc_i)
            return float(out[0]) if is_scalar else out

        low_supp = loc_i + 1 if pi_f >= 1.0 else loc_i
        out = np.full_like(q_arr, float(loc_i), dtype=np.float64)
        out[q_arr <= 0.0] = float(low_supp - 1)

        pos_q = (q_arr > (1.0 - pi_f)) & (q_arr > 0.0)
        if pi_f > 0.0 and np.any(pos_q):
            if lam_f <= 1e-12:
                out[pos_q] = float(loc_i + 1)
            else:
                r = 1.0 / alpha_f
                p = r / (r + lam_f)
                log_p0 = -(1.0 / alpha_f) * math.log1p(alpha_f * lam_f)
                p0 = math.exp(log_p0) if log_p0 > -700.0 else 0.0
                pos_mass = -math.expm1(log_p0) if log_p0 > -45.0 else 1.0
                if pos_mass <= 1e-15:
                    out[pos_q] = float(loc_i + 1)
                else:
                    u = np.clip((q_arr[pos_q] - (1.0 - pi_f)) / pi_f, 0.0, 1.0)
                    q_base = np.clip(p0 + pos_mass * u, 0.0, 1.0 - 1e-16)
                    y_q = np.maximum(1.0, stats.nbinom.ppf(q_base, r, p))
                    y_q = np.where(q_arr[pos_q] >= 1.0, np.inf, y_q)
                    out[pos_q] = float(loc_i) + y_q

        if pi_f >= 1.0:
            zero_to_pos = (q_arr > 0.0) & (~pos_q)
            out[zero_to_pos] = float(loc_i + 1)

        return float(out[0]) if is_scalar else out


hurdle_poisson_dist = _HurdlePoissonDist()
hurdle_nbinom_dist = _HurdleNBinomDist()


# ---------------------------------------------------------------------------
# Python method-of-moments estimators & RMSE scorer
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Numba-accelerated PMF scoring, 7-family best-fit, EM censored fit, and OOS de-censoring
# ---------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _rmse_hurdle_poisson_branch_numba(
    pi: float,
    lam: float,
    loc: int,
    hist: np.ndarray,
    grid_low: int,
    start: int,
    obs_high: int,
    n_bins: int,
) -> float:
    """Non-recursive helper for Hurdle-Poisson RMSE (shared with Hurdle-NB ``alpha -> 0`` limit)."""
    sse = 0.0
    log_pos_mass = math.log(-math.expm1(-lam)) if (0.0 < lam < 45.0) else 0.0
    log_lam = math.log(lam) if lam > 1e-15 else -1e30
    log_untrunc = -lam
    for x in range(start, obs_high + 1):
        k = x - loc
        if k < 0:
            pmf_x = 0.0
        elif k == 0:
            pmf_x = 1.0 - pi
        elif pi <= 0.0:
            pmf_x = 0.0
        elif lam <= 1e-12:
            pmf_x = pi if k == 1 else 0.0
        else:
            if k == 1:
                log_untrunc = -lam + log_lam
            else:
                log_untrunc += log_lam - math.log(float(k))
            lp = log_untrunc - log_pos_mass
            pmf_x = pi * math.exp(lp) if lp > -745.0 else 0.0
        diff = pmf_x - hist[x - grid_low]
        sse += diff * diff
    return 100.0 * math.sqrt(sse / float(n_bins))


@njit(nogil=True, cache=True)
def _rmse_from_hist_shifted_numba(
    distr_id: int,
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    hist: np.ndarray,
    grid_low: int,
    obs_low: int,
    obs_high: int,
) -> float:
    """
    Evaluate ``100 * sqrt(mean((pmf(x) - hist(x))^2))`` over ``x in [start, obs_high]``
    using O(1)-per-bin log-recurrences with zero ``lgamma`` calls inside the inner loop.
    ``hist`` is indexed such that ``hist[x - grid_low]`` gives the empirical probability at ``x``.
    """
    # Determine support lower bound for start of RMSE range:
    if distr_id == DISTR_ID_HURDLE_POISSON:
        loc_h = int(round(p2))
        supp_low = loc_h + 1 if (p0 >= 1.0 and p0 > 0.0) else loc_h
    elif distr_id == DISTR_ID_HURDLE_NBINOM:
        loc_h = int(round(p3))
        supp_low = loc_h + 1 if (p0 >= 1.0 and p0 > 0.0) else loc_h
    else:
        supp_low = obs_low

    start = obs_low if obs_low <= supp_low else supp_low
    n_bins = obs_high - start + 1
    if n_bins <= 0:
        return 0.0

    sse = 0.0

    if distr_id == DISTR_ID_NBINOM:
        n_r = p0
        prob_p = p1
        loc = int(round(p2))
        if prob_p >= 1.0 - 1e-15:
            for x in range(start, obs_high + 1):
                pmf_x = 1.0 if x == loc else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff
        else:
            log_q = math.log(1.0 - prob_p)
            log_pmf = n_r * math.log(prob_p)
            for x in range(start, obs_high + 1):
                k = x - loc
                if k < 0:
                    pmf_x = 0.0
                elif k == 0:
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                else:
                    log_pmf += math.log((k - 1.0 + n_r) / k) + log_q
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff

    elif distr_id == DISTR_ID_BINOM:
        n_b = int(round(p0))
        prob_p = p1
        loc = int(round(p2))
        if prob_p <= 1e-15:
            for x in range(start, obs_high + 1):
                pmf_x = 1.0 if x == loc else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff
        elif prob_p >= 1.0 - 1e-15:
            for x in range(start, obs_high + 1):
                pmf_x = 1.0 if x == loc + n_b else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff
        else:
            log_odds = math.log(prob_p / (1.0 - prob_p))
            log_pmf = n_b * math.log(1.0 - prob_p)
            for x in range(start, obs_high + 1):
                k = x - loc
                if k < 0 or k > n_b:
                    pmf_x = 0.0
                elif k == 0:
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                else:
                    log_pmf += math.log((n_b - k + 1.0) / k) + log_odds
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff

    elif distr_id == DISTR_ID_POISSON:
        mu = p0
        loc = int(round(p1))
        if mu <= 1e-15:
            for x in range(start, obs_high + 1):
                pmf_x = 1.0 if x == loc else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff
        else:
            log_mu = math.log(mu)
            log_pmf = -mu
            for x in range(start, obs_high + 1):
                k = x - loc
                if k < 0:
                    pmf_x = 0.0
                elif k == 0:
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                else:
                    log_pmf += log_mu - math.log(float(k))
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff

    elif distr_id == DISTR_ID_GEOM:
        prob_p = p0
        loc = int(round(p1))
        if prob_p >= 1.0 - 1e-15:
            for x in range(start, obs_high + 1):
                pmf_x = 1.0 if x == loc + 1 else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff
        else:
            log_q = math.log(1.0 - prob_p)
            log_pmf = math.log(prob_p)
            for x in range(start, obs_high + 1):
                k = x - loc
                if k < 1:
                    pmf_x = 0.0
                elif k == 1:
                    pmf_x = prob_p
                else:
                    log_pmf += log_q
                    pmf_x = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
                diff = pmf_x - hist[x - grid_low]
                sse += diff * diff

    elif distr_id == DISTR_ID_UNIFORM:
        u_low = int(round(p0))
        u_high = int(round(p1))
        inv_span = 1.0 / float(max(u_high - u_low, 1))
        for x in range(start, obs_high + 1):
            pmf_x = inv_span if (u_low <= x < u_high) else 0.0
            diff = pmf_x - hist[x - grid_low]
            sse += diff * diff

    elif distr_id == DISTR_ID_HURDLE_POISSON:
        return _rmse_hurdle_poisson_branch_numba(
            p0, p1, int(round(p2)), hist, grid_low, start, obs_high, n_bins
        )

    else:  # DISTR_ID_HURDLE_NBINOM
        pi = p0
        lam = p1
        alpha = p2
        loc = int(round(p3))
        if alpha <= 1e-12:
            return _rmse_hurdle_poisson_branch_numba(
                pi, lam, loc, hist, grid_low, start, obs_high, n_bins
            )
        r = 1.0 / alpha
        prob_p = r / (r + lam) if (r + lam) > 0.0 else 1.0
        log_p0 = -(1.0 / alpha) * math.log1p(alpha * lam) if lam > 0.0 else 0.0
        log_pos_mass = math.log(-math.expm1(log_p0)) if (-45.0 < log_p0 < -1e-15) else 0.0
        log_q = math.log(1.0 - prob_p) if prob_p < 1.0 - 1e-15 else -1e30
        log_untrunc = log_p0
        for x in range(start, obs_high + 1):
            k = x - loc
            if k < 0:
                pmf_x = 0.0
            elif k == 0:
                pmf_x = 1.0 - pi
            elif pi <= 0.0:
                pmf_x = 0.0
            elif lam <= 1e-12 or log_p0 >= -1e-15:
                pmf_x = pi if k == 1 else 0.0
            else:
                if k == 1:
                    log_untrunc = log_p0 + math.log(r) + log_q
                else:
                    log_untrunc += math.log((k - 1.0 + r) / k) + log_q
                lp = log_untrunc - log_pos_mass
                pmf_x = pi * math.exp(lp) if lp > -745.0 else 0.0
            diff = pmf_x - hist[x - grid_low]
            sse += diff * diff

    return 100.0 * math.sqrt(sse / float(n_bins))


@njit(nogil=True, cache=True)
def _fit_all_7_from_hist_numba(
    hist: np.ndarray,
    grid_low: int,
    obs_low: int,
    obs_high: int,
    allow_bounded: bool = True,
) -> tuple[int, float, float, float, float]:
    """
    Given a normalized probability histogram ``hist`` over ``[grid_low, obs_high]`` (where
    ``grid_low = min(0, obs_low)``), compute moments for all 7 families (`nbinom`, `binom`,
    `poisson`, `geom`, `uniform`, `hurdle_poisson`, `hurdle_nbinom`) and return
    ``(best_id, p0, p1, p2, p3)`` minimizing PMF RMSE.
    """
    loc = obs_low
    loc_f = float(loc)
    mu_shift = 0.0
    m2_shift = 0.0

    hurdle_loc = obs_low if obs_low < 0 else 0
    pi = 0.0
    pos_s1 = 0.0
    pos_s2 = 0.0

    for x in range(obs_low, obs_high + 1):
        w = hist[x - grid_low]
        if w <= 0.0:
            continue
        dx = float(x - loc)
        mu_shift += w * dx
        m2_shift += w * dx * dx

        yh = x - hurdle_loc
        if yh > 0:
            pi += w
            yhf = float(yh)
            pos_s1 += w * yhf
            pos_s2 += w * yhf * yhf

    var_shift = max(m2_shift - mu_shift * mu_shift, 0.0)
    pi = min(max(pi, 0.0), 1.0)

    best_id = DISTR_ID_NBINOM
    best_p0 = 1.0
    best_p1 = 1.0
    best_p2 = loc_f
    best_p3 = 0.0
    best_rmse = 1e308

    # 0. nbinom(n, p, loc)
    if mu_shift <= 0.0:
        nb_n, nb_p = 1.0, 1.0
    else:
        nb_p = min(mu_shift / var_shift, 0.999) if var_shift > 0.0 else 0.999
        nb_n = nb_p * mu_shift / (1.0 - nb_p)
    rmse = _rmse_from_hist_shifted_numba(
        DISTR_ID_NBINOM, nb_n, nb_p, loc_f, 0.0, hist, grid_low, obs_low, obs_high
    )
    if rmse < best_rmse:
        best_rmse = rmse
        best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_NBINOM, nb_n, nb_p, loc_f, 0.0

    # 1. binom(n, p, loc)
    if allow_bounded:
        b_n = obs_high - loc
        if b_n <= 0:
            b_nf, b_p = 1.0, 0.0
        else:
            b_nf = float(b_n)
            b_p = min(max(mu_shift / b_nf, 0.0), 1.0)
        rmse = _rmse_from_hist_shifted_numba(
            DISTR_ID_BINOM, b_nf, b_p, loc_f, 0.0, hist, grid_low, obs_low, obs_high
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_BINOM, b_nf, b_p, loc_f, 0.0

    # 2. poisson(mu, loc)
    rmse = _rmse_from_hist_shifted_numba(
        DISTR_ID_POISSON, mu_shift, loc_f, 0.0, 0.0, hist, grid_low, obs_low, obs_high
    )
    if rmse < best_rmse:
        best_rmse = rmse
        best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_POISSON, mu_shift, loc_f, 0.0, 0.0

    # 3. geom(p, loc - 1)
    g_p = 1.0 / (mu_shift + 1.0)
    g_loc = float(loc - 1)
    rmse = _rmse_from_hist_shifted_numba(
        DISTR_ID_GEOM, g_p, g_loc, 0.0, 0.0, hist, grid_low, obs_low, obs_high
    )
    if rmse < best_rmse:
        best_rmse = rmse
        best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_GEOM, g_p, g_loc, 0.0, 0.0

    # 4. uniform(low, high + 1, 0)
    if allow_bounded:
        u_low = float(obs_low)
        u_high = float(obs_high + 1)
        rmse = _rmse_from_hist_shifted_numba(
            DISTR_ID_UNIFORM, u_low, u_high, 0.0, 0.0, hist, grid_low, obs_low, obs_high
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_UNIFORM, u_low, u_high, 0.0, 0.0

    # 5. hurdle_poisson(pi, lam, hurdle_loc) & 6. hurdle_nbinom(pi, lam, alpha, hurdle_loc)
    hloc_f = float(hurdle_loc)
    if pi <= 1e-15:
        hp_pi, hp_lam = 0.0, 0.0
        hnb_pi, hnb_lam, hnb_alpha = 0.0, 0.0, 0.0
    else:
        m_pos = pos_s1 / pi
        v_pos = max((pos_s2 / pi) - m_pos * m_pos, 0.0)
        hp_pi = pi
        hp_lam = _solve_ztp_lambda_numba(m_pos)
        hnb_pi = pi
        hnb_lam, hnb_alpha = _solve_ztnb2_moments_numba(m_pos, v_pos)

    rmse = _rmse_from_hist_shifted_numba(
        DISTR_ID_HURDLE_POISSON, hp_pi, hp_lam, hloc_f, 0.0, hist, grid_low, obs_low, obs_high
    )
    if rmse < best_rmse:
        best_rmse = rmse
        best_id, best_p0, best_p1, best_p2, best_p3 = DISTR_ID_HURDLE_POISSON, hp_pi, hp_lam, hloc_f, 0.0

    rmse = _rmse_from_hist_shifted_numba(
        DISTR_ID_HURDLE_NBINOM, hnb_pi, hnb_lam, hnb_alpha, hloc_f, hist, grid_low, obs_low, obs_high
    )
    if rmse < best_rmse:
        best_rmse = rmse
        best_id, best_p0, best_p1, best_p2, best_p3 = (
            DISTR_ID_HURDLE_NBINOM,
            hnb_pi,
            hnb_lam,
            hnb_alpha,
            hloc_f,
        )

    return best_id, best_p0, best_p1, best_p2, best_p3


@njit(nogil=True, cache=True)
def _fit_single_series_numba(data: np.ndarray) -> tuple[int, float, float, float, float]:
    """Fast Numba 7-family fitter for a single 1D integer array ``data``."""
    n = data.shape[0]
    if n == 0:
        return DISTR_ID_NBINOM, 1.0, 1.0, 0.0, 0.0

    obs_low = int(data[0])
    obs_high = int(data[0])
    for i in range(1, n):
        v = int(data[i])
        if v < obs_low:
            obs_low = v
        if v > obs_high:
            obs_high = v

    grid_low = obs_low if obs_low < 0 else 0
    span = obs_high - grid_low + 1
    if span > 250_000:
        # Rare extreme-outlier guard (>250k max daily units): signal Python fallback with id = -1
        return -1, 0.0, 0.0, 0.0, 0.0

    hist = np.zeros(span, dtype=np.float64)
    inv_n = 1.0 / float(n)
    for i in range(n):
        hist[int(data[i]) - grid_low] += inv_n

    return _fit_all_7_from_hist_numba(hist, grid_low, obs_low, obs_high)


@njit(parallel=True, nogil=True, cache=True)
def _fit_batch_series_numba(
    flat_data: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel multi-core (`prange`) 7-family parametric distribution fitter over ``M`` series
    packed in CSR format ``(flat_data, offsets)``.
    """
    m = offsets.shape[0] - 1
    ids = np.empty(m, dtype=np.int64)
    params = np.empty((m, 4), dtype=np.float64)

    for s in prange(m):
        start = offsets[s]
        end = offsets[s + 1]
        if end <= start:
            ids[s] = DISTR_ID_NBINOM
            params[s, 0] = 1.0
            params[s, 1] = 1.0
            params[s, 2] = 0.0
            params[s, 3] = 0.0
        else:
            did, p0, p1, p2, p3 = _fit_single_series_numba(flat_data[start:end])
            ids[s] = did
            params[s, 0] = p0
            params[s, 1] = p1
            params[s, 2] = p2
            params[s, 3] = p3

    return ids, params


@njit(nogil=True, cache=True)
def _eval_pmf_hurdle_poisson_grid_numba(
    pi: float,
    lam: float,
    loc: int,
    grid_low: int,
    grid_high: int,
    out_pmf: np.ndarray,
) -> None:
    """Non-recursive helper filling ``out_pmf`` for Hurdle-Poisson."""
    if grid_low <= loc <= grid_high:
        out_pmf[loc - grid_low] = 1.0 - pi
    if pi <= 0.0:
        return
    if lam <= 1e-12:
        if grid_low <= loc + 1 <= grid_high:
            out_pmf[loc + 1 - grid_low] = pi
        return
    log_pos_mass = math.log(-math.expm1(-lam)) if lam < 45.0 else 0.0
    log_lam = math.log(lam)
    log_untrunc = -lam
    for k in range(1, grid_high - loc + 1):
        if k == 1:
            log_untrunc = -lam + log_lam
        else:
            log_untrunc += log_lam - math.log(float(k))
        x = loc + k
        if x >= grid_low:
            lp = log_untrunc - log_pos_mass
            out_pmf[x - grid_low] = pi * math.exp(lp) if lp > -745.0 else 0.0


@njit(nogil=True, cache=True)
def _eval_pmf_grid_numba(
    distr_id: int,
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    grid_low: int,
    grid_high: int,
    out_pmf: np.ndarray,
) -> None:
    """Fill ``out_pmf[0 .. grid_high - grid_low]`` with PMF values on ``[grid_low, grid_high]``."""
    for idx in range(grid_high - grid_low + 1):
        out_pmf[idx] = 0.0

    if distr_id == DISTR_ID_NBINOM:
        n_r, prob_p, loc = p0, p1, int(round(p2))
        if prob_p >= 1.0 - 1e-15:
            if grid_low <= loc <= grid_high:
                out_pmf[loc - grid_low] = 1.0
            return
        log_q = math.log(1.0 - prob_p)
        log_pmf = n_r * math.log(prob_p)
        x0 = loc if loc >= grid_low else grid_low
        # Advance from loc to x0 if needed:
        for k in range(1, x0 - loc + 1):
            log_pmf += math.log((k - 1.0 + n_r) / k) + log_q
        for x in range(x0, grid_high + 1):
            k = x - loc
            if k > max(0, x0 - loc):
                log_pmf += math.log((k - 1.0 + n_r) / k) + log_q
            out_pmf[x - grid_low] = math.exp(log_pmf) if log_pmf > -745.0 else 0.0

    elif distr_id == DISTR_ID_BINOM:
        n_b, prob_p, loc = int(round(p0)), p1, int(round(p2))
        if prob_p <= 1e-15:
            if grid_low <= loc <= grid_high:
                out_pmf[loc - grid_low] = 1.0
            return
        if prob_p >= 1.0 - 1e-15:
            if grid_low <= loc + n_b <= grid_high:
                out_pmf[loc + n_b - grid_low] = 1.0
            return
        log_odds = math.log(prob_p / (1.0 - prob_p))
        log_pmf = n_b * math.log(1.0 - prob_p)
        hi = min(grid_high, loc + n_b)
        for k in range(0, hi - loc + 1):
            if k > 0:
                log_pmf += math.log((n_b - k + 1.0) / k) + log_odds
            x = loc + k
            if x >= grid_low:
                out_pmf[x - grid_low] = math.exp(log_pmf) if log_pmf > -745.0 else 0.0

    elif distr_id == DISTR_ID_POISSON:
        mu, loc = p0, int(round(p1))
        if mu <= 1e-15:
            if grid_low <= loc <= grid_high:
                out_pmf[loc - grid_low] = 1.0
            return
        log_mu = math.log(mu)
        log_pmf = -mu
        for k in range(0, grid_high - loc + 1):
            if k > 0:
                log_pmf += log_mu - math.log(float(k))
            x = loc + k
            if x >= grid_low:
                out_pmf[x - grid_low] = math.exp(log_pmf) if log_pmf > -745.0 else 0.0

    elif distr_id == DISTR_ID_GEOM:
        prob_p, loc = p0, int(round(p1))
        if prob_p >= 1.0 - 1e-15:
            if grid_low <= loc + 1 <= grid_high:
                out_pmf[loc + 1 - grid_low] = 1.0
            return
        log_q = math.log(1.0 - prob_p)
        log_pmf = math.log(prob_p)
        for k in range(1, grid_high - loc + 1):
            if k > 1:
                log_pmf += log_q
            x = loc + k
            if x >= grid_low:
                out_pmf[x - grid_low] = math.exp(log_pmf) if log_pmf > -745.0 else 0.0

    elif distr_id == DISTR_ID_UNIFORM:
        u_low, u_high = int(round(p0)), int(round(p1))
        inv_span = 1.0 / float(max(u_high - u_low, 1))
        lo = max(grid_low, u_low)
        hi = min(grid_high, u_high - 1)
        for x in range(lo, hi + 1):
            out_pmf[x - grid_low] = inv_span

    elif distr_id == DISTR_ID_HURDLE_POISSON:
        _eval_pmf_hurdle_poisson_grid_numba(p0, p1, int(round(p2)), grid_low, grid_high, out_pmf)

    else:  # DISTR_ID_HURDLE_NBINOM
        pi, lam, alpha, loc = p0, p1, p2, int(round(p3))
        if alpha <= 1e-12:
            _eval_pmf_hurdle_poisson_grid_numba(pi, lam, loc, grid_low, grid_high, out_pmf)
            return
        if grid_low <= loc <= grid_high:
            out_pmf[loc - grid_low] = 1.0 - pi
        if pi <= 0.0:
            return
        log_p0 = -(1.0 / alpha) * math.log1p(alpha * lam) if lam > 0.0 else 0.0
        if lam <= 1e-12 or log_p0 >= -1e-15:
            if grid_low <= loc + 1 <= grid_high:
                out_pmf[loc + 1 - grid_low] = pi
            return
        r = 1.0 / alpha
        prob_p = r / (r + lam)
        log_q = math.log(1.0 - prob_p)
        log_pos_mass = math.log(-math.expm1(log_p0)) if log_p0 > -45.0 else 0.0
        log_untrunc = log_p0
        for k in range(1, grid_high - loc + 1):
            if k == 1:
                log_untrunc = log_p0 + math.log(r) + log_q
            else:
                log_untrunc += math.log((k - 1.0 + r) / k) + log_q
            x = loc + k
            if x >= grid_low:
                lp = log_untrunc - log_pos_mass
                out_pmf[x - grid_low] = pi * math.exp(lp) if lp > -745.0 else 0.0


@njit(nogil=True, cache=True)
def _parametric_mean_numba(distr_id: int, p0: float, p1: float, p2: float, p3: float = 0.0) -> float:
    """Exact theoretical unconditional mean ``E[D]`` for any of the 7 supported parametric families."""
    if distr_id == DISTR_ID_NBINOM:
        n_r, prob_p, loc = p0, p1, p2
        if prob_p >= 1.0 - 1e-15:
            return loc
        return loc + n_r * (1.0 - prob_p) / prob_p
    if distr_id == DISTR_ID_BINOM:
        return p2 + p0 * p1
    if distr_id == DISTR_ID_POISSON:
        return p1 + p0
    if distr_id == DISTR_ID_GEOM:
        return p1 + (1.0 / max(p0, 1e-15))
    if distr_id == DISTR_ID_UNIFORM:
        return 0.5 * (p0 + p1 - 1.0)
    if distr_id == DISTR_ID_HURDLE_POISSON:
        pi, lam, loc = p0, p1, p2
        if pi <= 0.0:
            return loc
        if lam <= 1e-12:
            return loc + pi * (1.0 + 0.5 * lam)
        pos_mass = -math.expm1(-lam) if lam < 45.0 else 1.0
        return loc + pi * (lam / pos_mass)
    # DISTR_ID_HURDLE_NBINOM
    pi, lam, alpha, loc = p0, p1, p2, p3
    if pi <= 0.0:
        return loc
    if lam <= 1e-12:
        return loc + pi
    if alpha <= 1e-12:
        pos_mass = -math.expm1(-lam) if lam < 45.0 else 1.0
        return loc + pi * (lam / pos_mass)
    log_p0 = -(1.0 / alpha) * math.log1p(alpha * lam)
    if log_p0 > -1e-12:
        cond_mu = 1.0 + 0.5 * (1.0 + alpha) * lam
    elif log_p0 < -45.0:
        cond_mu = max(lam, 1.0)
    else:
        cond_mu = max(lam / (-math.expm1(log_p0)), 1.0)
    return loc + pi * cond_mu


@njit(nogil=True, cache=True)
def _upper_tail_poisson_ratio_numba(lam: float, loc: int, c: int) -> float:
    """Non-recursive upper-tail ratio recurrence for Poisson / Hurdle-Poisson."""
    if lam <= 1e-12:
        return float(c)
    m0 = c - loc
    denom_sum = 1.0
    numer_sum = 0.0
    term = 1.0
    for j in range(1, 10000):
        m = m0 + j
        if m <= 0:
            break
        term *= lam / float(m)
        denom_sum += term
        numer_sum += float(j) * term
        if term <= 1e-16 * denom_sum and m > lam:
            break
    return float(c) + (numer_sum / denom_sum)


@njit(nogil=True, cache=True)
def _upper_tail_ratio_mean_numba(
    distr_id: int,
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    c: int,
) -> float:
    """
    Cancellation-free upper-tail evaluation of ``E[D | D >= c]`` when ``F(c - 1) >= 0.99``:
        E[D | D >= c] = c + (sum_{j >= 1} j * prod_{m=1}^j r(c + m)) / (1 + sum_{j >= 1} prod_{m=1}^j r(c + m))
    where ``r(k) = p(k) / p(k - 1)``. Converges to machine precision in a few steps even when
    ``P(D >= c) < 1e-100`` (where ``1 - F(c - 1)`` would round to ``0.0`` in IEEE-754 float64).
    """
    if distr_id == DISTR_ID_POISSON or distr_id == DISTR_ID_HURDLE_POISSON:
        lam = p0 if distr_id == DISTR_ID_POISSON else p1
        loc = int(round(p1 if distr_id == DISTR_ID_POISSON else p2))
        if distr_id == DISTR_ID_HURDLE_POISSON and p0 <= 0.0:
            return float(c)
        return _upper_tail_poisson_ratio_numba(lam, loc, c)

    if distr_id == DISTR_ID_NBINOM or distr_id == DISTR_ID_HURDLE_NBINOM:
        if distr_id == DISTR_ID_NBINOM:
            r_nb = p0
            prob_p = p1
            loc = int(round(p2))
            if prob_p >= 1.0 - 1e-15:
                return float(c)
        else:
            pi, lam, alpha, loc = p0, p1, p2, int(round(p3))
            if pi <= 0.0 or lam <= 1e-12:
                return float(c)
            if alpha <= 1e-12:
                return _upper_tail_poisson_ratio_numba(lam, loc, c)
            r_nb = 1.0 / alpha
            prob_p = r_nb / (r_nb + lam)
        q = 1.0 - prob_p
        m0 = c - loc
        denom_sum = 1.0
        numer_sum = 0.0
        term = 1.0
        for j in range(1, 20000):
            m = m0 + j
            if m <= 0:
                break
            ratio = ((float(m) - 1.0 + r_nb) / float(m)) * q
            term *= ratio
            denom_sum += term
            numer_sum += float(j) * term
            if term <= 1e-16 * denom_sum and ratio < 1.0:
                break
        return float(c) + (numer_sum / denom_sum)

    if distr_id == DISTR_ID_BINOM:
        n_b, prob_p, loc = int(round(p0)), p1, int(round(p2))
        m0 = c - loc
        if m0 >= n_b or prob_p <= 1e-15:
            return float(c)
        if prob_p >= 1.0 - 1e-15:
            return float(max(c, loc + n_b))
        odds = prob_p / (1.0 - prob_p)
        denom_sum = 1.0
        numer_sum = 0.0
        term = 1.0
        for j in range(1, n_b - m0 + 1):
            m = m0 + j
            term *= ((float(n_b - m + 1)) / float(m)) * odds
            denom_sum += term
            numer_sum += float(j) * term
            if term <= 1e-16 * denom_sum and float(n_b - m) * odds < float(m):
                break
        return float(c) + (numer_sum / denom_sum)

    return float(c)


@njit(nogil=True, cache=True)
def _conditional_tail_hurdle_poisson_numba(
    pi: float,
    lam: float,
    loc: int,
    mu: float,
    c: int,
    c_val: float,
) -> float:
    """Non-recursive conditional tail expectation ``E[D | D >= c]`` for Hurdle-Poisson."""
    if c <= loc:
        return max(mu, float(c_val))
    if pi <= 0.0:
        return float(c_val)
    if lam <= 1e-12:
        return float(loc + 1) if c <= loc + 1 else float(c_val)
    if c == loc + 1:
        pos_mass = -math.expm1(-lam) if lam < 45.0 else 1.0
        return max(float(loc) + (lam / pos_mass), float(c_val))
    if float(c - loc) > lam + 8.0 * math.sqrt(lam + 1.0) + 20.0:
        return max(_upper_tail_poisson_ratio_numba(lam, loc, c), float(c_val))
    log_pos_mass = math.log(-math.expm1(-lam)) if lam < 45.0 else 0.0
    log_lam = math.log(lam)
    cdf_sum = 1.0 - pi
    mean_trunc = float(loc) * (1.0 - pi)
    log_untrunc = -lam
    pos_cdf = 0.0
    for m in range(1, c - loc):
        if m == 1:
            log_untrunc = -lam + log_lam
        else:
            log_untrunc += log_lam - math.log(float(m))
        lp = log_untrunc - log_pos_mass
        p_cond = math.exp(lp) if lp > -745.0 else 0.0
        pos_cdf += p_cond
        pk = pi * p_cond
        cdf_sum += pk
        mean_trunc += float(loc + m) * pk
        if pos_cdf >= 0.99:
            return max(_upper_tail_poisson_ratio_numba(lam, loc, c), float(c_val))
    sf = 1.0 - cdf_sum
    if sf <= 1e-12:
        return max(_upper_tail_poisson_ratio_numba(lam, loc, c), float(c_val))
    return max((mu - mean_trunc) / sf, float(c_val))


@njit(nogil=True, cache=True)
def conditional_tail_mean_numba(
    distr_id: int,
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    c_val: float,
) -> float:
    """
    Compute the right-censored conditional expectation:

        E[D | D >= c] = (mu - sum_{k < c} k * p(k)) / (1 - sum_{k < c} p(k))

    for integer threshold ``c = ceil(c_val)``. Uses exact closed forms for ``c <= support_low``,
    ``uniform``, and ``geom``, and automatically switches to the cancellation-free upper-tail
    ratio recurrence (:func:`_upper_tail_ratio_mean_numba`) whenever ``F(c - 1) >= 0.99``.
    """
    c = int(math.ceil(c_val)) if c_val > 0.0 else int(math.floor(c_val))
    mu = _parametric_mean_numba(distr_id, p0, p1, p2, p3)

    # Closed-form O(1) cases first:
    if distr_id == DISTR_ID_UNIFORM:
        u_low = int(round(p0))
        u_high_incl = int(round(p1)) - 1
        if c <= u_low:
            return max(mu, float(c_val))
        if c > u_high_incl:
            return float(c_val)
        return max(0.5 * float(c + u_high_incl), float(c_val))

    if distr_id == DISTR_ID_GEOM:
        prob_p = max(min(p0, 1.0), 1e-15)
        loc = int(round(p1))
        if c <= loc + 1:
            return max(mu, float(c_val))
        if prob_p >= 1.0 - 1e-15:
            return float(c_val)
        # Memoryless property of Geometric(p) on {loc + 1, loc + 2, ...}:
        return max(float(c - 1) + (1.0 / prob_p), float(c_val))

    if distr_id == DISTR_ID_BINOM:
        n_b, prob_p, loc = int(round(p0)), p1, int(round(p2))
        if c <= loc:
            return max(mu, float(c_val))
        if c > loc + n_b or prob_p <= 1e-15:
            return float(c_val)
        if prob_p >= 1.0 - 1e-15:
            return max(float(loc + n_b), float(c_val))
        log_odds = math.log(prob_p / (1.0 - prob_p))
        log_pmf = n_b * math.log(1.0 - prob_p)
        cdf_sum = 0.0
        mean_trunc = 0.0
        for m in range(0, c - loc):
            if m > 0:
                log_pmf += math.log(float(n_b - m + 1) / float(m)) + log_odds
            pk = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
            cdf_sum += pk
            mean_trunc += float(loc + m) * pk
            if cdf_sum >= 0.99:
                return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        sf = 1.0 - cdf_sum
        if sf <= 1e-12:
            return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        return max((mu - mean_trunc) / sf, float(c_val))

    if distr_id == DISTR_ID_POISSON:
        lam, loc = p0, int(round(p1))
        if c <= loc:
            return max(mu, float(c_val))
        if lam <= 1e-12:
            return float(c_val)
        if float(c - loc) > lam + 8.0 * math.sqrt(lam + 1.0) + 20.0:
            return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        log_lam = math.log(lam)
        log_pmf = -lam
        cdf_sum = 0.0
        mean_trunc = 0.0
        for m in range(0, c - loc):
            if m > 0:
                log_pmf += log_lam - math.log(float(m))
            pk = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
            cdf_sum += pk
            mean_trunc += float(loc + m) * pk
            if cdf_sum >= 0.99:
                return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        sf = 1.0 - cdf_sum
        return max((mu - mean_trunc) / sf, float(c_val))

    if distr_id == DISTR_ID_NBINOM:
        r_nb, prob_p, loc = p0, p1, int(round(p2))
        if c <= loc:
            return max(mu, float(c_val))
        if prob_p >= 1.0 - 1e-15:
            return float(c_val)
        nb_sd = math.sqrt(r_nb * (1.0 - prob_p)) / prob_p
        if float(c - loc) > (mu - loc) + 12.0 * nb_sd + 30.0:
            return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        log_q = math.log(1.0 - prob_p)
        log_pmf = r_nb * math.log(prob_p)
        cdf_sum = 0.0
        mean_trunc = 0.0
        for m in range(0, c - loc):
            if m > 0:
                log_pmf += math.log((float(m) - 1.0 + r_nb) / float(m)) + log_q
            pk = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
            cdf_sum += pk
            mean_trunc += float(loc + m) * pk
            if cdf_sum >= 0.99:
                return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
        sf = 1.0 - cdf_sum
        return max((mu - mean_trunc) / sf, float(c_val))

    if distr_id == DISTR_ID_HURDLE_POISSON:
        return _conditional_tail_hurdle_poisson_numba(p0, p1, int(round(p2)), mu, c, c_val)

    # DISTR_ID_HURDLE_NBINOM
    pi, lam, alpha, loc = p0, p1, p2, int(round(p3))
    if alpha <= 1e-12:
        return _conditional_tail_hurdle_poisson_numba(pi, lam, loc, mu, c, c_val)
    if c <= loc:
        return max(mu, float(c_val))
    if pi <= 0.0:
        return float(c_val)
    log_p0 = -(1.0 / alpha) * math.log1p(alpha * lam) if lam > 0.0 else 0.0
    if lam <= 1e-12 or log_p0 >= -1e-15:
        return float(loc + 1) if c <= loc + 1 else float(c_val)
    if c == loc + 1:
        pos_mass = -math.expm1(log_p0) if log_p0 > -45.0 else 1.0
        return max(float(loc) + max(lam / pos_mass, 1.0), float(c_val))
    r_nb = 1.0 / alpha
    prob_p = r_nb / (r_nb + lam)
    nb_sd = math.sqrt(r_nb * (1.0 - prob_p)) / prob_p
    if float(c - loc) > lam + 12.0 * nb_sd + 30.0:
        return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
    log_q = math.log(1.0 - prob_p)
    log_pos_mass = math.log(-math.expm1(log_p0)) if log_p0 > -45.0 else 0.0
    cdf_sum = 1.0 - pi
    mean_trunc = float(loc) * (1.0 - pi)
    log_untrunc = log_p0
    pos_cdf = 0.0
    for m in range(1, c - loc):
        if m == 1:
            log_untrunc = log_p0 + math.log(r_nb) + log_q
        else:
            log_untrunc += math.log((float(m) - 1.0 + r_nb) / float(m)) + log_q
        lp = log_untrunc - log_pos_mass
        p_cond = math.exp(lp) if lp > -745.0 else 0.0
        pos_cdf += p_cond
        pk = pi * p_cond
        cdf_sum += pk
        mean_trunc += float(loc + m) * pk
        if pos_cdf >= 0.99:
            return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
    sf = 1.0 - cdf_sum
    if sf <= 1e-12:
        return max(_upper_tail_ratio_mean_numba(distr_id, p0, p1, p2, p3, c), float(c_val))
    return max((mu - mean_trunc) / sf, float(c_val))


@njit(nogil=True, cache=True)
def _fit_single_series_censored_em_numba(
    data: np.ndarray,
    censored: np.ndarray,
    em_iters: int,
) -> tuple[int, float, float, float, float]:
    """
    Right-censored Expectation-Maximization (EM) 7-family distribution fitter for a single series.

    How it works
    ------------
    1. **Initialization**: Fits the initial best-fit distribution on uncensored observations
       (or on all observations if every period was censored; if uncensored mean is smaller than
       the observed overall mean due to mid-day sellouts ``c >= 1``, blends/upgrades the initial
       support using all observations so the upper tail is never trapped on a narrow ``binom``/``uniform``).
    2. **E-Step (Expected Histogram)**: Adds exact uncensored counts on ``k`` and, for each distinct
       censoring threshold ``c`` with ``c_counts[c] > 0``, distributes ``c_counts[c]`` across
       ``k >= c`` proportionally to ``p^{(m)}(k) / P^{(m)}(D >= c)``. Preserves full tail variance
       instead of collapsing censored observations onto a single point spike!
    3. **M-Step**: Re-fits all 7 parametric families (`nbinom`, `binom`, `poisson`, `geom`,
       `uniform`, `hurdle_poisson`, `hurdle_nbinom`) on the expected histogram.
    """
    n = data.shape[0]
    if n == 0:
        return DISTR_ID_NBINOM, 1.0, 1.0, 0.0, 0.0

    n_cens = 0
    obs_low = int(data[0])
    obs_high = int(data[0])
    max_cens = -1
    max_uncens = -1
    uncens_sum = 0.0
    all_sum = 0.0
    for i in range(n):
        v = int(data[i])
        if v < obs_low:
            obs_low = v
        if v > obs_high:
            obs_high = v
        all_sum += float(v)
        if censored[i] != 0:
            n_cens += 1
            if v > max_cens:
                max_cens = v
        else:
            uncens_sum += float(v)
            if v > max_uncens:
                max_uncens = v

    if n_cens == 0:
        return _fit_single_series_numba(data)

    n_uncens = n - n_cens
    if n_uncens == 0 or obs_high > 50_000:
        return _fit_single_series_numba(data)

    # Initial fit on uncensored observations:
    uncens_arr = np.empty(n_uncens, dtype=np.int64)
    u_idx = 0
    for i in range(n):
        if censored[i] == 0:
            uncens_arr[u_idx] = data[i]
            u_idx += 1
    did, p0, p1, p2, p3 = _fit_single_series_numba(uncens_arr)
    if did < 0:
        return did, p0, p1, p2, p3

    # Important guard: if uncensored observations only saw low-demand days [0..C-1] because
    # every day with D >= C stocked out, `binom` or `uniform` on [0..C-1] has ZERO probability
    # mass on k >= C! In that case initialize with an unbounded Poisson/NB2 whose mean is at least
    # max(uncens_mean, all_mean) so the E-step has positive support over the censored tail k >= C:
    mu_init = _parametric_mean_numba(did, p0, p1, p2, p3)
    all_mean = all_sum / float(n)
    if did == DISTR_ID_BINOM or did == DISTR_ID_UNIFORM or mu_init < all_mean or obs_high > int(round(mu_init)):
        if did == DISTR_ID_BINOM or did == DISTR_ID_UNIFORM:
            seed_mu = max(mu_init, all_mean, 0.5 * float(max(obs_high, 1)))
            did = DISTR_ID_POISSON
            p0, p1, p2, p3 = seed_mu, 0.0, 0.0, 0.0

    if em_iters <= 0:
        return did, p0, p1, p2, p3

    grid_low = obs_low if obs_low < 0 else 0
    # Allow the expected histogram tail to extend past `obs_high` so right-censored tails aren't clipped:
    tail_cap = min(max(obs_high * 4 + 25, int(all_mean * 6.0) + 30), 50_000)
    span = tail_cap - grid_low + 1

    uncens_counts = np.zeros(span, dtype=np.float64)
    cens_counts = np.zeros(obs_high - grid_low + 1, dtype=np.int64)
    for i in range(n):
        v = int(data[i])
        if censored[i] == 0:
            uncens_counts[v - grid_low] += 1.0
        else:
            cens_counts[v - grid_low] += 1

    pmf_buf = np.zeros(span, dtype=np.float64)
    exp_hist = np.zeros(span, dtype=np.float64)
    inv_n = 1.0 / float(n)

    # If the largest observed sales were right-censored shelf-stockout caps (max_cens >= max_uncens > 0),
    # true demand is unbounded above the shelf cap, so bounded `binom` / `uniform` must not trap EM:
    final_allow_bounded = not (max_cens > 0 and max_cens >= max_uncens)

    for it in range(em_iters):
        _eval_pmf_grid_numba(did, p0, p1, p2, p3, grid_low, tail_cap, pmf_buf)

        # Reverse cumulative tail probabilities tail_sf[idx] = sum_{j >= idx} pmf_buf[j]:
        # Include remaining upper tail beyond `tail_cap` in the last bin:
        pmf_sum = 0.0
        for idx in range(span):
            pmf_sum += pmf_buf[idx]
        if pmf_sum < 1.0:
            pmf_buf[span - 1] += 1.0 - pmf_sum

        for idx in range(span):
            exp_hist[idx] = uncens_counts[idx]

        # Add expected conditional tail counts for each distinct censoring cap c:
        # Use a backward suffix sum of multiplier weights so total E-step work is O(span) — NOT O(span^2)!
        tail_sf = 0.0
        # First compute tail_sf at every index in [0 .. obs_high - grid_low]:
        sf_arr = np.zeros(obs_high - grid_low + 1, dtype=np.float64)
        for idx in range(span - 1, obs_high - grid_low, -1):
            tail_sf += pmf_buf[idx]
        for idx in range(obs_high - grid_low, -1, -1):
            tail_sf += pmf_buf[idx]
            sf_arr[idx] = tail_sf

        # Prefix sum of `cens_counts[c_idx] / sf_arr[c_idx]` gives the total conditional weight multiplier at each k!
        running_mult = 0.0
        point_spike = 0.0
        eff_high = obs_high
        for idx in range(span):
            point_spike = 0.0
            if idx <= obs_high - grid_low:
                cnt_c = cens_counts[idx]
                if cnt_c > 0:
                    sf_c = sf_arr[idx]
                    if sf_c > 1e-12:
                        running_mult += float(cnt_c) / sf_c
                    else:
                        point_spike = float(cnt_c)
            added = running_mult * pmf_buf[idx] + point_spike
            exp_hist[idx] += added
            if exp_hist[idx] * inv_n > 1e-7 and (grid_low + idx) > eff_high:
                eff_high = grid_low + idx

        # Normalize expected histogram to sum to 1.0:
        total_w = 0.0
        for idx in range(eff_high - grid_low + 1):
            total_w += exp_hist[idx]
        if total_w <= 0.0:
            break
        inv_w = 1.0 / total_w
        for idx in range(eff_high - grid_low + 1):
            exp_hist[idx] *= inv_w

        # Determine effective lower bound with positive probability:
        eff_low = obs_low
        for idx in range(obs_low - grid_low + 1):
            if exp_hist[idx] > 1e-12:
                eff_low = grid_low + idx
                break

        allow_b = final_allow_bounded and (it == em_iters - 1)
        did, p0, p1, p2, p3 = _fit_all_7_from_hist_numba(exp_hist, grid_low, eff_low, eff_high, allow_b)

    return did, p0, p1, p2, p3


@njit(parallel=True, nogil=True, cache=True)
def _fit_batch_series_censored_em_numba(
    flat_data: np.ndarray,
    flat_censored: np.ndarray,
    offsets: np.ndarray,
    em_iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel multi-core (`prange`) right-censored EM 7-family distribution fitter over ``M`` series."""
    m = offsets.shape[0] - 1
    ids = np.empty(m, dtype=np.int64)
    params = np.empty((m, 4), dtype=np.float64)

    for s in prange(m):
        start = offsets[s]
        end = offsets[s + 1]
        if end <= start:
            ids[s] = DISTR_ID_NBINOM
            params[s, 0] = 1.0
            params[s, 1] = 1.0
            params[s, 2] = 0.0
            params[s, 3] = 0.0
        else:
            did, p0, p1, p2, p3 = _fit_single_series_censored_em_numba(
                flat_data[start:end], flat_censored[start:end], em_iters
            )
            ids[s] = did
            params[s, 0] = p0
            params[s, 1] = p1
            params[s, 2] = p2
            params[s, 3] = p3

    return ids, params


@njit(parallel=True, nogil=True, cache=True)
def decensor_panel_numba(
    y_obs: np.ndarray,
    is_censored: np.ndarray,
    row_series_idx: np.ndarray,
    series_distr_ids: np.ndarray,
    series_params: np.ndarray,
) -> np.ndarray:
    """
    Parallel multi-core (`prange`) OOS de-censoring kernel over an entire ``N``-row panel.

    For each row ``i``:
    - If ``is_censored[i] == 0`` or ``series_idx < 0``, copies ``y_obs[i]`` unchanged.
    - If ``is_censored[i] != 0``, replaces ``y_obs[i]`` with ``E[D | D >= y_obs[i]]`` under
      that series' fitted parametric distribution ``(series_distr_ids[s], series_params[s, 0..3])``.
    """
    n = y_obs.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in prange(n):
        yi = float(y_obs[i])
        if is_censored[i] == 0 or not math.isfinite(yi):
            out[i] = yi
            continue
        s = row_series_idx[i]
        if s < 0:
            out[i] = yi
            continue
        did = int(series_distr_ids[s])
        if did < 0:
            out[i] = yi
            continue
        out[i] = conditional_tail_mean_numba(
            did,
            series_params[s, 0],
            series_params[s, 1],
            series_params[s, 2],
            series_params[s, 3],
            yi,
        )
    return out


# ---------------------------------------------------------------------------
# Public Python wrappers for batch fitting & OOS conditional tail expectation
# ---------------------------------------------------------------------------


def conditional_tail_mean_parametric(distr_name: str, params: tuple, c: float | int) -> float:
    """
    Evaluate ``E[D | D >= c] = (mu - sum_{k < c} k p(k)) / (1 - sum_{k < c} p(k))``
    for any distribution in ``SUPPORTED_DISTRS`` (`nbinom`, `binom`, `poisson`, `geom`,
    `uniform`, `hurdle_poisson`, `hurdle_nbinom`).
    """
    if distr_name not in DISTR_NAME_TO_ID:
        raise ValueError(f"Unsupported distribution '{distr_name}'. Expected one of {DISTR_NAMES}.")
    did = DISTR_NAME_TO_ID[distr_name]
    padded = [0.0, 0.0, 0.0, 0.0]
    for idx, val in enumerate(params[:4]):
        if val is not None and not np.isnan(float(val)):
            padded[idx] = float(val)
    return float(conditional_tail_mean_numba(did, padded[0], padded[1], padded[2], padded[3], float(c)))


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
