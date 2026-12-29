"""Numba-accelerated histogram RMSE evaluation and 7-family batch distribution fitting."""
from __future__ import annotations

import math

from numba import njit, prange
import numpy as np

from opti_stock.distributions.probability_utils.hurdle import (
    DISTR_ID_BINOM,
    DISTR_ID_GEOM,
    DISTR_ID_HURDLE_NBINOM,
    DISTR_ID_HURDLE_POISSON,
    DISTR_ID_NBINOM,
    DISTR_ID_POISSON,
    DISTR_ID_UNIFORM,
    _solve_ztp_lambda_numba,
    _solve_ztnb2_moments_numba,
)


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
