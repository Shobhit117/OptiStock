"""Numba conditional tail expectation and right-censored EM OOS de-censoring kernels."""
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
    DISTR_NAMES,
    DISTR_NAME_TO_ID,
)
from opti_stock.distributions.probability_utils.numba_fitters import (
    _eval_pmf_grid_numba,
    _fit_all_7_from_hist_numba,
    _fit_single_series_numba,
    _parametric_mean_numba,
)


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
