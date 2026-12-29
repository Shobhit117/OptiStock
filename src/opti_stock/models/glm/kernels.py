"""Numba analytical NLL/gradient and batch prediction kernels for Poisson, NB2, and Zero-Hurdle GLMs."""
from __future__ import annotations

import math

from numba import njit, prange
import numpy as np


def _hurdle_conditional_mean(lam: np.ndarray | float, alpha: float | None) -> np.ndarray | float:
    """
    Computes the conditional positive expectation `E[Y | Y > 0] = lambda / (1 - P_0(lambda, alpha))`
    for a Zero-Truncated Poisson (`alpha is None`, `NaN`, or `<= 0`) or Zero-Truncated NB2 (`alpha > 0`).

    Why this helper is needed
    -------------------------
    In a Zero-Hurdle GLM, the count stage models `Y | Y > 0` using a zero-truncated distribution
    with untruncated rate parameter `lambda = exp(X @ beta_count)`. The unconditional mean is:

        mu = E[Y] = pi * E[Y | Y > 0] = pi * lambda / (1 - P_0(lambda, alpha))

    where `P_0(lambda) = exp(-lambda)` for Poisson and `P_0(lambda, alpha) = (1 + alpha * lambda)^(-1/alpha)`
    for NB2. Using `-expm1(...)` and clamping the conditional mean at `>= 1.0` preserves full
    floating-point precision as `lambda -> 0+` (where `lambda / (1 - P_0) -> 1.0`).
    """
    is_scalar = np.ndim(lam) == 0
    lam_arr = np.asarray(lam, dtype=np.float64)
    use_nb = alpha is not None and np.isfinite(alpha) and float(alpha) > 0.0
    if use_nb:
        a = float(alpha)
        log_p0 = -(1.0 / a) * np.log1p(np.maximum(a * lam_arr, 0.0))
        pos_mass = -np.expm1(log_p0)
    else:
        pos_mass = -np.expm1(-np.maximum(lam_arr, 0.0))

    cond_mu = np.where(pos_mass > 1e-12, np.maximum(lam_arr / np.maximum(pos_mass, 1e-12), 1.0), 1.0)
    return float(cond_mu) if is_scalar else cond_mu

@njit(parallel=True, nogil=True, cache=True)
def _predict_glm_batch_numba(
    X_mat: np.ndarray,
    row_group_id: np.ndarray,
    count_intercepts: np.ndarray,
    count_weights: np.ndarray,
    hurdle_intercepts: np.ndarray,
    hurdle_weights: np.ndarray,
    alphas: np.ndarray,
    is_hurdle_mat: np.ndarray,
    valid_model_mat: np.ndarray,
    has_any_hurdle: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Multi-core parallel Numba kernel (`numba.prange`) that evaluates all `H` forecast horizons
    simultaneously across all `N` rows for standard Poisson/NB2 and Zero-Hurdle Poisson/NB2 GLMs.

    Returns
    -------
    mu_out : np.ndarray of shape (N, H)
    alpha_out : np.ndarray of shape (N, H)
    pi_out : np.ndarray of shape (N, H) when `has_any_hurdle=True` else (0, 0)
    lam_out : np.ndarray of shape (N, H) when `has_any_hurdle=True` else (0, 0)
    """
    n_rows, n_feats = X_mat.shape
    n_horizons = count_intercepts.shape[1]
    mu_out = np.empty((n_rows, n_horizons), dtype=np.float64)
    alpha_out = np.empty((n_rows, n_horizons), dtype=np.float64)
    if has_any_hurdle:
        pi_out = np.empty((n_rows, n_horizons), dtype=np.float64)
        lam_out = np.empty((n_rows, n_horizons), dtype=np.float64)
    else:
        pi_out = np.empty((0, 0), dtype=np.float64)
        lam_out = np.empty((0, 0), dtype=np.float64)

    for i in prange(n_rows):
        g = row_group_id[i]
        if g < 0:
            for h in range(n_horizons):
                mu_out[i, h] = np.nan
                alpha_out[i, h] = np.nan
                if has_any_hurdle:
                    pi_out[i, h] = np.nan
                    lam_out[i, h] = np.nan
            continue

        for h in range(n_horizons):
            if valid_model_mat[g, h] == 0:
                mu_out[i, h] = np.nan
                alpha_out[i, h] = np.nan
                if has_any_hurdle:
                    pi_out[i, h] = np.nan
                    lam_out[i, h] = np.nan
                continue

            z = count_intercepts[g, h]
            for p in range(n_feats):
                z += X_mat[i, p] * count_weights[g, h, p]
            if z < -50.0:
                z = -50.0
            elif z > 50.0:
                z = 50.0
            lam = math.exp(z)
            a = alphas[g, h]
            alpha_out[i, h] = a

            if is_hurdle_mat[g, h] == 1:
                z_h = hurdle_intercepts[g, h]
                for p in range(n_feats):
                    z_h += X_mat[i, p] * hurdle_weights[g, h, p]
                if z_h < -50.0:
                    z_h = -50.0
                elif z_h > 50.0:
                    z_h = 50.0
                pi = 1.0 / (1.0 + math.exp(-z_h))
                if a > 0.0:
                    u = a * lam if a * lam > 0.0 else 0.0
                    log_p0 = -(1.0 / a) * math.log1p(u)
                    pos_mass = -math.expm1(log_p0)
                else:
                    pos_mass = -math.expm1(-(lam if lam > 0.0 else 0.0))
                if pos_mass > 1e-12:
                    ratio = lam / pos_mass
                    cond_mu = ratio if ratio > 1.0 else 1.0
                else:
                    cond_mu = 1.0
                mu_out[i, h] = pi * cond_mu
                if has_any_hurdle:
                    pi_out[i, h] = pi
                    lam_out[i, h] = lam
            else:
                mu_out[i, h] = lam
                if has_any_hurdle:
                    pi_out[i, h] = np.nan
                    lam_out[i, h] = np.nan

    return mu_out, alpha_out, pi_out, lam_out

@njit(nogil=True, cache=True)
def _digamma_scalar(x: float) -> float:
    """Fast scalar digamma function psi(x) = d/dx ln(Gamma(x)) for x > 0."""
    res = 0.0
    while x < 8.0:
        res -= 1.0 / x
        x += 1.0
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    res += math.log(x) - 0.5 * inv_x
    res -= inv_x2 * (
        (1.0 / 12.0)
        - inv_x2 * (
            (1.0 / 120.0)
            - inv_x2 * ((1.0 / 252.0) - inv_x2 * ((1.0 / 240.0) - inv_x2 * (5.0 / 660.0)))
        )
    )
    return res

@njit(nogil=True, cache=True)
def _logit_nll_and_grad_eta(
    y: np.ndarray, eta: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """
    Analytical weighted average negative log-likelihood and linear-predictor gradient for
    binary Logistic Regression (`Y in {0, 1}`, `pi = 1 / (1 + exp(-eta))`).
    """
    n = y.shape[0]
    grad_eta = np.empty(n, dtype=np.float64)
    nll = 0.0
    w_sum = 0.0
    for i in range(n):
        w_sum += weights[i]
    inv_w = 1.0 / w_sum if w_sum > 0.0 else (1.0 / max(n, 1))
    for i in range(n):
        yi = y[i]
        wi = weights[i]
        ei = eta[i]
        if ei < -30.0:
            ei = -30.0
        elif ei > 30.0:
            ei = 30.0
        if ei >= 0.0:
            exp_neg = math.exp(-ei)
            pi = 1.0 / (1.0 + exp_neg)
            log1p_exp = ei + math.log1p(exp_neg)
        else:
            exp_pos = math.exp(ei)
            pi = exp_pos / (1.0 + exp_pos)
            log1p_exp = math.log1p(exp_pos)
        ll_i = yi * ei - log1p_exp
        nll -= wi * ll_i
        grad_eta[i] = wi * (pi - yi) * inv_w
    return nll * inv_w, grad_eta

@njit(nogil=True, cache=True)
def _poisson_nll_and_grad_eta(
    y: np.ndarray, eta: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """
    Analytical weighted average negative log-likelihood and linear-predictor gradient for
    standard Poisson Regression (`Y >= 0`, `mu = exp(eta)`).
    """
    n = y.shape[0]
    grad_eta = np.empty(n, dtype=np.float64)
    nll = 0.0
    w_sum = 0.0
    for i in range(n):
        w_sum += weights[i]
    inv_w = 1.0 / w_sum if w_sum > 0.0 else (1.0 / max(n, 1))
    for i in range(n):
        yi = y[i]
        wi = weights[i]
        ei = eta[i]
        if ei < -30.0:
            ei = -30.0
        elif ei > 30.0:
            ei = 30.0
        mu = math.exp(ei)
        ll_i = yi * ei - mu - math.lgamma(yi + 1.0)
        nll -= wi * ll_i
        grad_eta[i] = wi * (mu - yi) * inv_w
    return nll * inv_w, grad_eta

@njit(nogil=True, cache=True)
def _nb2_nll_and_grad_eta(
    y: np.ndarray, eta: np.ndarray, log_alpha: float, weights: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """
    Analytical weighted average negative log-likelihood and gradients w.r.t. linear predictor `eta`
    and `log_alpha = ln(alpha)` for standard Negative Binomial NB2 (`Y >= 0`, `mu = exp(eta)`).
    """
    n = y.shape[0]
    grad_eta = np.empty(n, dtype=np.float64)
    if log_alpha < -15.0:
        log_alpha = -15.0
    elif log_alpha > 10.0:
        log_alpha = 10.0
    alpha = math.exp(log_alpha)
    r = math.exp(-log_alpha)
    lgamma_r = math.lgamma(r)
    digamma_r = _digamma_scalar(r)
    r_log_r = -r * log_alpha

    nll = 0.0
    grad_tau = 0.0
    w_sum = 0.0
    for i in range(n):
        w_sum += weights[i]
    inv_w = 1.0 / w_sum if w_sum > 0.0 else (1.0 / max(n, 1))

    for i in range(n):
        yi = y[i]
        wi = weights[i]
        ei = eta[i]
        if ei < -30.0:
            ei = -30.0
        elif ei > 30.0:
            ei = 30.0
        mu = math.exp(ei)
        u = alpha * mu
        denom = 1.0 + u
        log1p_u = math.log1p(u)

        ll_i = (
            math.lgamma(yi + r)
            - lgamma_r
            - math.lgamma(yi + 1.0)
            + r_log_r
            + yi * ei
            - (yi + r) * math.log(r + mu)
        )
        nll -= wi * ll_i
        grad_eta[i] = wi * ((mu - yi) / denom) * inv_w

        d_ll_dr = (
            _digamma_scalar(yi + r)
            - digamma_r
            - log1p_u
            + (mu - yi) / (r + mu)
        )
        # Since r = exp(-log_alpha), dr / d(log_alpha) = -r, so d(-ll_i)/d(log_alpha) = r * d_ll_dr
        grad_tau += wi * (r * d_ll_dr) * inv_w

    return nll * inv_w, grad_eta, grad_tau

@njit(nogil=True, cache=True)
def _ztp_nll_and_grad_eta(y: np.ndarray, eta: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Analytical average negative log-likelihood and linear-predictor gradient for
    Zero-Truncated Poisson (`Y | Y > 0`, `y >= 1`).
    """
    n = y.shape[0]
    grad_eta = np.empty(n, dtype=np.float64)
    nll = 0.0
    inv_n = 1.0 / n
    for i in range(n):
        yi = y[i]
        ei = eta[i]
        if ei < -30.0:
            ei = -30.0
        elif ei > 30.0:
            ei = 30.0
        lam = math.exp(ei)
        if lam < 1e-12:
            log_pos = ei - 0.5 * lam
            cond_mu = 1.0 + 0.5 * lam
        else:
            pos_mass = -math.expm1(-lam)
            log_pos = math.log(pos_mass)
            cond_mu = lam / pos_mass
        ll_i = yi * ei - lam - math.lgamma(yi + 1.0) - log_pos
        nll -= ll_i
        grad_eta[i] = (cond_mu - yi) * inv_n
    return nll * inv_n, grad_eta

@njit(nogil=True, cache=True)
def _ztnb2_nll_and_grad_eta(
    y: np.ndarray, eta: np.ndarray, log_alpha: float
) -> tuple[float, np.ndarray, float]:
    """
    Analytical average negative log-likelihood and gradients w.r.t. linear predictor `eta`
    and `log_alpha = ln(alpha)` for Zero-Truncated Negative Binomial NB2 (`Y | Y > 0`, `y >= 1`).
    """
    n = y.shape[0]
    grad_eta = np.empty(n, dtype=np.float64)
    if log_alpha < -15.0:
        log_alpha = -15.0
    elif log_alpha > 10.0:
        log_alpha = 10.0
    alpha = math.exp(log_alpha)
    r = math.exp(-log_alpha)
    lgamma_r = math.lgamma(r)
    digamma_r = _digamma_scalar(r)
    r_log_r = -r * log_alpha

    nll = 0.0
    grad_tau = 0.0
    inv_n = 1.0 / n

    for i in range(n):
        yi = y[i]
        ei = eta[i]
        if ei < -30.0:
            ei = -30.0
        elif ei > 30.0:
            ei = 30.0
        lam = math.exp(ei)
        u = alpha * lam
        denom = 1.0 + u
        log1p_u = math.log1p(u)
        log_p0 = -r * log1p_u

        if log_p0 > -1e-12:
            pos_mass = max(-log_p0, 1e-15)
            log_pos = math.log(pos_mass)
            p0_over_pos = (1.0 + log_p0) / pos_mass
            cond_mu = 1.0 + 0.5 * (1.0 + alpha) * lam
        else:
            pos_mass = -math.expm1(log_p0)
            log_pos = math.log(pos_mass)
            p0 = math.exp(log_p0)
            p0_over_pos = p0 / pos_mass
            cond_mu = lam / pos_mass

        ll_i = (
            math.lgamma(yi + r)
            - lgamma_r
            - math.lgamma(yi + 1.0)
            + r_log_r
            + yi * ei
            - (yi + r) * math.log(r + lam)
            - log_pos
        )
        nll -= ll_i
        grad_eta[i] = ((cond_mu - yi) / denom) * inv_n

        d_logp0_dr = -log1p_u + (u / denom)
        d_ll_dr = (
            _digamma_scalar(yi + r)
            - digamma_r
            - log1p_u
            + (lam - yi) / (r + lam)
            + p0_over_pos * d_logp0_dr
        )
        # Since r = exp(-log_alpha), dr / d(log_alpha) = -r, so d(-ll_i)/d(log_alpha) = r * d_ll_dr
        grad_tau += (r * d_ll_dr) * inv_n

    return nll * inv_n, grad_eta, grad_tau
