"""Standard normal Numba helpers, King's quantile kernels, and GaussianDemandDistribution."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from opti_stock.distributions.discrete import PredictiveDistribution


_INV_SQRT2 = 0.70710678118654752440

_SQRT_2PI = 2.50662827463100050242

_INV_SQRT_PI = 0.56418958354775628695

@njit(cache=True)
def _std_norm_cdf_numba(z: float) -> float:
    """Cancellation-free standard normal CDF ``Phi(z)``."""
    return 0.5 * math.erfc(-z * _INV_SQRT2)

@njit(cache=True)
def _std_norm_pdf_numba(z: float) -> float:
    """Standard normal density ``phi(z)`` without underflow issues."""
    if abs(z) > 38.5:
        return 0.0
    return math.exp(-0.5 * z * z) / _SQRT_2PI

@njit(cache=True)
def _std_norm_loss_g_numba(z: float) -> float:
    """
    Standard normal upper/lower partial expectation ``G(z) = z * Phi(z) + phi(z) = E[(z - Z)^+]``
    for ``Z ~ N(0, 1)``, using an asymptotic Mills-ratio expansion for ``z < -8`` to avoid
    catastrophic cancellation in the far left tail.
    """
    if z < -38.5:
        return 0.0
    if z < -8.0:
        t = -z
        inv_t2 = 1.0 / (t * t)
        poly = inv_t2 * (1.0 - inv_t2 * (3.0 - inv_t2 * (15.0 - 105.0 * inv_t2)))
        val = _std_norm_pdf_numba(t) * poly
        return val if val > 0.0 else 0.0
    if z > 38.5:
        return z
    val = z * _std_norm_cdf_numba(z) + _std_norm_pdf_numba(z)
    return val if val > 0.0 else 0.0

@njit(cache=True)
def _ndtri_scalar_numba(p: float) -> float:
    """
    IEEE-754 float64 precision standard normal quantile ``Phi^{-1}(p)`` via Acklam's rational
    approximation refined by one cubic-convergence Halley step against ``libm`` ``erfc``.
    """
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if p == 0.5:
        return 0.0

    # Clamp extreme machine-epsilon tails for numerical safety:
    if p < 1e-300:
        p = 1e-300
    elif p > 1.0 - 1e-16:
        p = 1.0 - 1e-16

    # Acklam rational coefficients:
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )

    # Single Halley refinement step -> full IEEE-754 float64 precision (~1e-16):
    # Compute Phi(z) - p without catastrophic cancellation in upper tail:
    if z <= 0.0:
        err = 0.5 * math.erfc(-z * _INV_SQRT2) - p
    else:
        err = (1.0 - p) - 0.5 * math.erfc(z * _INV_SQRT2)
    u = err * _SQRT_2PI * math.exp(0.5 * z * z)
    z = z - u / (1.0 + 0.5 * z * u)
    return z

@njit(cache=True)
def _kings_quantile_float_scalar_numba(mu: float, sigma: float, alpha: float) -> float:
    """Evaluate continuous float64 King's target inventory at critical fractile ``alpha``."""
    if alpha <= 0.0:
        return 0.0
    if sigma <= 0.0:
        return mu if mu > 0.0 else 0.0
    a_clamped = alpha if alpha < 1.0 - 1e-12 else (1.0 - 1e-12)
    raw = mu + _ndtri_scalar_numba(a_clamped) * sigma
    return raw if raw > 0.0 else 0.0

@njit(cache=True)
def _kings_quantile_scalar_numba(mu: float, sigma: float, alpha: float, use_round: bool) -> int:
    """Evaluate integer King's target inventory at critical fractile ``alpha``."""
    if alpha <= 0.0:
        return 0
    raw = _kings_quantile_float_scalar_numba(mu, sigma, alpha)
    if use_round:
        return int(np.rint(raw))
    return int(math.ceil(raw))

@njit(cache=True)
def _kings_quantiles_vec_numba(
    mu_vec: np.ndarray,
    sigma_vec: np.ndarray,
    alpha_vec: np.ndarray,
    use_round: bool,
) -> np.ndarray:
    """Batch-evaluate integer King's target inventory across ``N`` products."""
    n = len(mu_vec)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = _kings_quantile_scalar_numba(
            float(mu_vec[i]), float(sigma_vec[i]), float(alpha_vec[i]), use_round
        )
    return out

@njit(cache=True)
def _kings_quantiles_float_vec_numba(
    mu_vec: np.ndarray,
    sigma_vec: np.ndarray,
    alpha_vec: np.ndarray,
) -> np.ndarray:
    """Batch-evaluate continuous float64 King's target inventory across ``N`` products."""
    n = len(mu_vec)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _kings_quantile_float_scalar_numba(
            float(mu_vec[i]), float(sigma_vec[i]), float(alpha_vec[i])
        )
    return out

class GaussianDemandDistribution(PredictiveDistribution):
    """
    Zero-rectified Gaussian predictive distribution ``D_+ = max(0, N(mu, sigma^2))``.

    Why it is needed
    ----------------
    1. **Central Limit Theorem (CLT) shelf-life demand**: When an item's shelf life ``L`` is
       long (``L >= clt_threshold``, e.g. 30–365 periods), convolving ``L`` discrete PMFs is
       unnecessary; summing the ``L`` period means and variances produces a ``GaussianDemandDistribution``
       in ``O(1)`` time whose expected spoilage ``E[(x - D_+)^+]`` evaluates analytically in ``O(1)``.
    2. **Standalone Gaussian newsvendor**: Allows callers of :func:`solve_constrained_newsvendor`
       to pass normal demand forecasts directly as first-class :class:`PredictiveDistribution` objects.
    """

    def __init__(self, mu: float, sigma: float):
        mu_f = float(mu)
        sig_f = float(sigma)
        if not math.isfinite(mu_f) or not math.isfinite(sig_f):
            raise ValueError(f"mu and sigma must be finite, got mu={mu!r}, sigma={sigma!r}.")
        if sig_f < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma!r}.")
        self.mu = mu_f
        self.sigma = sig_f
        self._g0 = float(_std_norm_loss_g_numba(-mu_f / sig_f)) if sig_f > 1e-12 else 0.0

    def __repr__(self) -> str:
        return f"GaussianDemandDistribution(mu={self.mu:.4f}, sigma={self.sigma:.4f})"

    def mean(self) -> float:
        """Analytical expected value ``E[max(0, N(mu, sigma^2))]``."""
        if self.sigma <= 1e-12:
            return max(0.0, self.mu)
        return float(self.mu + self.sigma * self._g0)

    def variance(self) -> float:
        """Analytical variance ``Var(max(0, N(mu, sigma^2)))``."""
        if self.sigma <= 1e-12:
            return 0.0
        alpha0 = -self.mu / self.sigma
        p_pos = float(_std_norm_cdf_numba(-alpha0))
        phi0 = float(_std_norm_pdf_numba(alpha0))
        e_x2 = (self.mu * self.mu + self.sigma * self.sigma) * p_pos + self.mu * self.sigma * phi0
        m = self.mean()
        return float(max(0.0, e_x2 - m * m))

    def quantile(self, q: list | np.ndarray | float) -> np.ndarray:
        """Evaluate ``F_{D_+}^{-1}(q) = max(0, mu + sigma * Phi^{-1}(q))``."""
        q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((q_arr < 0.0) | (q_arr > 1.0)):
            raise ValueError("Quantiles must lie between 0 and 1.")
        out = np.empty(q_arr.shape, dtype=np.float64)
        flat_q = q_arr.ravel()
        flat_out = out.ravel()
        for idx in range(len(flat_q)):
            qi = float(flat_q[idx])
            if qi <= 0.0:
                flat_out[idx] = 0.0
            elif self.sigma <= 1e-12:
                flat_out[idx] = max(0.0, self.mu)
            elif qi >= 1.0:
                flat_out[idx] = np.inf
            else:
                val = self.mu + self.sigma * float(_ndtri_scalar_numba(qi))
                flat_out[idx] = val if val > 0.0 else 0.0
        return out

    def cdf_at(self, x: list | np.ndarray | float) -> np.ndarray:
        """Evaluate ``P(D_+ <= x)`` at one or more values ``x``."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        out = np.empty(x_arr.shape, dtype=np.float64)
        flat_x = x_arr.ravel()
        flat_out = out.ravel()
        for idx in range(len(flat_x)):
            xi = float(flat_x[idx])
            if xi < 0.0:
                flat_out[idx] = 0.0
            elif self.sigma <= 1e-12:
                flat_out[idx] = 1.0 if xi >= max(0.0, self.mu) else 0.0
            else:
                flat_out[idx] = float(_std_norm_cdf_numba((xi - self.mu) / self.sigma))
        return out

    def expected_excess(self, x: float) -> float:
        """Analytical expected excess ``E[(x - D_+)^+]`` for ``x >= 0``."""
        xf = float(x)
        if xf <= 0.0:
            return 0.0
        if self.sigma <= 1e-12:
            return max(0.0, xf - max(0.0, self.mu))
        gz = float(_std_norm_loss_g_numba((xf - self.mu) / self.sigma))
        return float(self.sigma * max(0.0, gz - self._g0))

    def crps(self, y: float | list | np.ndarray) -> float | np.ndarray:
        """Closed-form censored-Gaussian CRPS (Thorarinsdottir & Gneiting, 2010) at threshold 0."""
        single = np.ndim(y) == 0
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.empty(len(y_arr), dtype=np.float64)
        if self.sigma <= 1e-12:
            m0 = max(0.0, self.mu)
            out[:] = np.abs(y_arr - m0)
            return float(out[0]) if single else out

        c = -self.mu / self.sigma
        phi_c = float(_std_norm_pdf_numba(c))
        cdf_c = float(_std_norm_cdf_numba(c))
        cdf_sqrt2_neg_c = float(_std_norm_cdf_numba(-math.sqrt(2.0) * c))
        const_tail = _INV_SQRT_PI * cdf_sqrt2_neg_c + c * (cdf_c * cdf_c) + 2.0 * cdf_c * phi_c

        for idx in range(len(y_arr)):
            yi = float(y_arr[idx])
            y_pos = yi if yi >= 0.0 else 0.0
            z = (y_pos - self.mu) / self.sigma
            cdf_z = float(_std_norm_cdf_numba(z))
            phi_z = float(_std_norm_pdf_numba(z))
            score = self.sigma * (z * (2.0 * cdf_z - 1.0) + 2.0 * phi_z - const_tail)
            if yi < 0.0:
                score += -yi
            out[idx] = max(0.0, score)
        return float(out[0]) if single else out

    def sample(self, size: int = 1, rng: np.random.Generator | int | None = None) -> np.ndarray:
        """Draw ``size`` samples from ``max(0, N(mu, sigma^2))``."""
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        if self.sigma <= 1e-12:
            return np.full(int(size), max(0.0, self.mu), dtype=np.float64)
        return np.maximum(0.0, gen.normal(loc=self.mu, scale=self.sigma, size=int(size)))
