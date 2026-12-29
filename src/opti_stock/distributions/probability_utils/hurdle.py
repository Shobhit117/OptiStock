"""Distribution IDs, ZTP/ZTNB2 method-of-moments solvers, and SciPy-compatible hurdle distributions."""
from __future__ import annotations

import math

from numba import njit
import numpy as np
from scipy import stats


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
