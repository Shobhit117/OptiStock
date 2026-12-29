"""Numba kernels for penalized single-item solves, 1D bisection, lattice polish, and Lagrangian dual bounds."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from opti_stock.inventory.newsvendor.slots import (
    _SLOT_NONE,
    _eval_item_cost_numba,
    _eval_item_deriv_numba,
)


@njit(cache=True)
def _solve_single_item_penalized_numba(
    i: int,
    gamma: float,
    x_lb: float,
    x_ub: float,
    step: float,
    init_hi: float,
    search_cap: float,
    use_round_adj: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """
    Exact ``O(log M_i)`` minimizer of ``f_i(x_i) + gamma * x_i`` over ``x_i in [x_lb, x_ub]``
    (restricted to ``x_lb + m * step`` when ``step > 0``).
    """
    s_inf = -cu_vec[i] + cu_plus_co_vec[i] + (cexp_vec[i] if int(s_tags[i]) != _SLOT_NONE else 0.0)
    eff_ub = x_ub if not math.isinf(x_ub) else search_cap

    if step > 0.0:
        max_m = int(math.floor((eff_ub - x_lb) / step + 1e-9))
        if max_m <= 0:
            return x_lb
        if math.isinf(x_ub) and s_inf + gamma <= 1e-12:
            return x_lb + float(max_m) * step
        if use_round_adj and (cu_vec[i] - gamma) <= 0.0:
            return x_lb

        # Check slope at m = 0:
        f0 = _eval_item_cost_numba(
            i, x_lb, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        f1 = _eval_item_cost_numba(
            i, x_lb + step, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        slope0 = (f1 - f0) / step + gamma
        if (slope0 > 1e-14) if use_round_adj else (slope0 >= -1e-14):
            return x_lb

        hi_m = int(math.ceil((init_hi - x_lb) / step))
        if hi_m < 1:
            hi_m = 1
        if hi_m > max_m:
            hi_m = max_m

        while hi_m < max_m:
            xh = x_lb + float(hi_m) * step
            fh0 = _eval_item_cost_numba(
                i, xh, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            fh1 = _eval_item_cost_numba(
                i, xh + step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            sh = (fh1 - fh0) / step + gamma
            if (sh > 1e-14) if use_round_adj else (sh >= -1e-14):
                break
            hi_m = hi_m * 2
            if hi_m > max_m:
                hi_m = max_m

        lo_m = 0
        while lo_m < hi_m:
            mid = (lo_m + hi_m) >> 1
            xm = x_lb + float(mid) * step
            fm0 = _eval_item_cost_numba(
                i, xm, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            fm1 = _eval_item_cost_numba(
                i, xm + step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            sm = (fm1 - fm0) / step + gamma
            cond = (sm > 1e-14) if use_round_adj else (sm >= -1e-14)
            if cond:
                hi_m = mid
            else:
                lo_m = mid + 1
        return x_lb + float(lo_m) * step

    # Continuous mode (step == 0):
    if eff_ub <= x_lb:
        return x_lb
    if math.isinf(x_ub) and s_inf + gamma <= 1e-12:
        return eff_ub

    d_lo = _eval_item_deriv_numba(
        i, x_lb, cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
        s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
    ) + gamma
    if d_lo >= 0.0:
        return x_lb

    hi_x = init_hi if init_hi > x_lb + 1.0 else (x_lb + 1.0)
    if hi_x > eff_ub:
        hi_x = eff_ub
    while hi_x < eff_ub:
        d_hi = _eval_item_deriv_numba(
            i, hi_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        ) + gamma
        if d_hi >= 0.0:
            break
        hi_x = x_lb + 2.0 * (hi_x - x_lb)
        if hi_x > eff_ub:
            hi_x = eff_ub

    d_top = _eval_item_deriv_numba(
        i, hi_x, cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
        s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
    ) + gamma
    if d_top <= 0.0:
        return hi_x

    lo_x = x_lb
    for _ in range(54):
        mid_x = 0.5 * (lo_x + hi_x)
        dm = _eval_item_deriv_numba(
            i, mid_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        ) + gamma
        if dm >= 0.0:
            hi_x = mid_x
        else:
            lo_x = mid_x
    return 0.5 * (lo_x + hi_x)

@njit(cache=True)
def _solve_all_items_penalized_numba(
    gamma_vec: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    init_hi: np.ndarray,
    search_cap: np.ndarray,
    use_round_adj: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> np.ndarray:
    """Batch-solve all ``N`` separable Lagrangian item subproblems."""
    n = len(gamma_vec)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _solve_single_item_penalized_numba(
            i,
            gamma_vec[i],
            x_lb[i],
            x_ub[i],
            step_vec[i],
            init_hi[i],
            search_cap[i],
            use_round_adj,
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
        )
    return out

@njit(cache=True)
def _eval_total_cost_numba(
    x_vec: np.ndarray,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """Evaluate exact total newsvendor objective ``sum_{i=0}^{N-1} f_i(x_i)``."""
    tot = 0.0
    for i in range(len(x_vec)):
        tot += _eval_item_cost_numba(
            i,
            x_vec[i],
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
            False,
        )
    return tot

@njit(cache=True)
def _bisect_1d_constrained_numba(
    a_row: np.ndarray,
    b_cap: float,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    search_cap: np.ndarray,
    use_round_adj: bool,
    max_iters: int,
    tol: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fast 1D Numba shadow-price bisection for ``a_row @ x <= b_cap`` with ``a_row >= 0``."""
    n = len(a_row)
    lam_ub = 0.0
    for i in range(n):
        ai = a_row[i]
        if ai > 1e-15:
            if step_vec[i] > 0.0:
                f0 = _eval_item_cost_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                f1 = _eval_item_cost_numba(
                    i, x_lb[i] + step_vec[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                s0 = (f1 - f0) / step_vec[i]
            else:
                s0 = _eval_item_deriv_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                    s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
                )
            if -s0 > 0.0:
                cand = (-s0) / ai
                if cand > lam_ub:
                    lam_ub = cand
            if cu_vec[i] > 0.0:
                cand2 = cu_vec[i] / ai
                if cand2 > lam_ub:
                    lam_ub = cand2

    lam_ub = lam_ub * (1.0 + 1e-7) + 1e-9
    lam_lb = 0.0
    gamma_vec = np.empty(n, dtype=np.float64)

    for _ in range(max_iters):
        lam_mid = 0.5 * (lam_lb + lam_ub)
        for i in range(n):
            gamma_vec[i] = lam_mid * a_row[i]
        x_mid = _solve_all_items_penalized_numba(
            gamma_vec, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj,
            cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
        )
        used = 0.0
        for i in range(n):
            used += a_row[i] * x_mid[i]
        if used <= b_cap:
            lam_ub = lam_mid
        else:
            lam_lb = lam_mid
        if (lam_ub - lam_lb) <= tol * (1.0 if lam_ub < 1.0 else lam_ub):
            break

    for i in range(n):
        gamma_vec[i] = lam_ub * a_row[i]
    x_final = _solve_all_items_penalized_numba(
        gamma_vec, x_lb, x_ub, step_vec, x_unc, search_cap, use_round_adj,
        cu_vec, cu_plus_co_vec, cexp_vec,
        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
    )
    return x_final, lam_ub

@njit(cache=True)
def _primal_polish_lattice_numba(
    x_in: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lam: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    feas_tol_vec: np.ndarray,
    do_fill_in: bool,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> np.ndarray:
    """
    Compiled Numba discrete primal repair & greedy slack fill-in on the lattice ``x_lb + m * step``:
    1. If ``A @ x > b`` (due to discrete jump ties at the optimal dual ``lambda``), greedily steps
       down items ``x_i -> x_i - step_i`` with minimum cost increase per unit of violation removed.
    2. Once ``A @ x <= b`` and ``do_fill_in=True``, greedily steps up items ``x_i -> x_i + step_i``
       that strictly reduce expected cost ``f_i`` without violating any constraint ``A @ x <= b``.
    """
    m_con, n = A.shape
    x = x_in.copy()
    lhs = np.zeros(m_con, dtype=np.float64)
    for m in range(m_con):
        s_val = 0.0
        for i in range(n):
            s_val += A[m, i] * x[i]
        lhs[m] = s_val

    cur_f = np.empty(n, dtype=np.float64)
    for i in range(n):
        cur_f[i] = _eval_item_cost_numba(
            i, x[i], cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            False,
        )

    # Phase 1: Feasibility repair (step down / up toward feasibility):
    max_repair_steps = max(2000, 20 * n)
    for _ in range(max_repair_steps):
        any_viol = False
        for m in range(m_con):
            if lhs[m] - b[m] > feas_tol_vec[m]:
                any_viol = True
                break
        if not any_viol:
            break

        best_i = -1
        best_dir = 0.0
        best_ratio = np.inf

        for i in range(n):
            st = step_vec[i]
            if st <= 0.0:
                continue
            # Candidate step down (-st):
            if x[i] - st >= x_lb[i] - 1e-12:
                red = 0.0
                worsens = False
                for m in range(m_con):
                    viol = lhs[m] - b[m]
                    delta_lhs = -A[m, i] * st
                    if viol > feas_tol_vec[m]:
                        if delta_lhs < 0.0:
                            gain = -delta_lhs if -delta_lhs < viol else viol
                            red += gain
                        elif delta_lhs > 1e-15:
                            worsens = True
                            break
                    else:
                        if lhs[m] + delta_lhs - b[m] > feas_tol_vec[m]:
                            worsens = True
                            break
                if not worsens and red > 1e-15:
                    f_dn = _eval_item_cost_numba(
                        i, x[i] - st, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        False,
                    )
                    df_cost = f_dn - cur_f[i]
                    ratio = (df_cost if df_cost > 0.0 else 0.0) / red
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_i = i
                        best_dir = -st

        if best_i < 0:
            break
        x[best_i] += best_dir
        for m in range(m_con):
            lhs[m] += A[m, best_i] * best_dir
        cur_f[best_i] = _eval_item_cost_numba(
            best_i, x[best_i], cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            False,
        )

    if not do_fill_in:
        return x

    # Check feasibility before fill-in:
    for m in range(m_con):
        if lhs[m] - b[m] > feas_tol_vec[m]:
            return x

    # Phase 2: Greedy marginal slack fill-in (cache next-step costs once, update O(M) per step):
    next_f = np.empty(n, dtype=np.float64)
    can_up = np.zeros(n, dtype=np.int8)
    res_weight = np.empty(n, dtype=np.float64)
    for i in range(n):
        st = step_vec[i]
        rw = 0.0
        for m in range(m_con):
            if A[m, i] > 0.0:
                w = lam[m] if lam[m] > 1e-6 else 1.0
                rw += w * A[m, i] * st
        res_weight[i] = rw if rw > 1e-12 else 1.0
        if st > 0.0 and x[i] + st <= x_ub[i] + 1e-12:
            nf = _eval_item_cost_numba(
                i, x[i] + st, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                False,
            )
            next_f[i] = nf
            if nf < cur_f[i] - 1e-12:
                can_up[i] = 1

    max_fill_steps = max(2000, 20 * n)
    for _ in range(max_fill_steps):
        best_i = -1
        best_score = 0.0
        for i in range(n):
            if can_up[i] == 0:
                continue
            st = step_vec[i]
            fits = True
            for m in range(m_con):
                if lhs[m] + A[m, i] * st - b[m] > feas_tol_vec[m]:
                    fits = False
                    break
            if not fits:
                can_up[i] = 0
                continue
            gain = cur_f[i] - next_f[i]
            score = gain / res_weight[i]
            if score > best_score:
                best_score = score
                best_i = i

        if best_i < 0:
            break

        st_b = step_vec[best_i]
        x[best_i] += st_b
        cur_f[best_i] = next_f[best_i]
        for m in range(m_con):
            lhs[m] += A[m, best_i] * st_b

        if x[best_i] + st_b <= x_ub[best_i] + 1e-12:
            nf = _eval_item_cost_numba(
                best_i, x[best_i] + st_b, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                False,
            )
            next_f[best_i] = nf
            can_up[best_i] = 1 if (nf < cur_f[best_i] - 1e-12) else 0
        else:
            can_up[best_i] = 0

    return x

@njit(cache=True)
def _eval_lagrangian_dual_bound_numba(
    A: np.ndarray,
    b: np.ndarray,
    lam: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    init_hi: np.ndarray,
    search_cap: np.ndarray,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_means: np.ndarray,
    p_cdf: np.ndarray,
    p_kpmf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_gg0: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_kint: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_means: np.ndarray,
    s_cdf: np.ndarray,
    s_kpmf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_gg0: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_kint: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """
    Evaluate the exact unregularized Lagrangian dual lower bound (Perakis et al., 2020, Remark 1):
        D(lambda) = -lambda^T b + sum_{i=1}^N min_{x_i in X_i} [f_i(x_i) + (A^T lambda)_i * x_i]
    Guaranteed by weak duality to satisfy ``D(lambda) <= F(x)`` for every feasible ``x in X``
    with ``A @ x <= b`` whenever ``lambda >= 0``.
    """
    m_con, n = A.shape
    gamma = np.zeros(n, dtype=np.float64)
    lam_dot_b = 0.0
    for m in range(m_con):
        lm = lam[m] if lam[m] > 0.0 else 0.0
        if lm > 0.0:
            lam_dot_b += lm * b[m]
            for i in range(n):
                gamma[i] += lm * A[m, i]

    x_star = _solve_all_items_penalized_numba(
        gamma,
        x_lb,
        x_ub,
        step_vec,
        init_hi,
        search_cap,
        False,
        cu_vec,
        cu_plus_co_vec,
        cexp_vec,
        p_tags,
        p_means,
        p_cdf,
        p_kpmf,
        p_doff,
        p_dlen,
        p_dmin,
        p_dbin,
        p_gmu,
        p_gsig,
        p_gg0,
        p_kx,
        p_kcdf,
        p_kint,
        p_koff,
        p_klen,
        s_tags,
        s_means,
        s_cdf,
        s_kpmf,
        s_doff,
        s_dlen,
        s_dmin,
        s_dbin,
        s_gmu,
        s_gsig,
        s_gg0,
        s_kx,
        s_kcdf,
        s_kint,
        s_koff,
        s_klen,
    )
    dual_val = -lam_dot_b
    for i in range(n):
        fi = _eval_item_cost_numba(
            i,
            x_star[i],
            cu_vec,
            cu_plus_co_vec,
            cexp_vec,
            p_tags,
            p_means,
            p_cdf,
            p_kpmf,
            p_doff,
            p_dlen,
            p_dmin,
            p_dbin,
            p_gmu,
            p_gsig,
            p_gg0,
            p_kx,
            p_kcdf,
            p_kint,
            p_koff,
            p_klen,
            s_tags,
            s_means,
            s_cdf,
            s_kpmf,
            s_doff,
            s_dlen,
            s_dmin,
            s_dbin,
            s_gmu,
            s_gsig,
            s_gg0,
            s_kx,
            s_kcdf,
            s_kint,
            s_koff,
            s_klen,
            False,
        )
        dual_val += fi + gamma[i] * x_star[i]
    return dual_val
