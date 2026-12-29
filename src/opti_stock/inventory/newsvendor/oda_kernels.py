"""Numba Optimal Dual Ascent (ODA) multi-constraint newsvendor kernels."""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from numba.typed import List as NumbaList

from opti_stock.inventory.newsvendor.lagrangian_kernels import (
    _eval_lagrangian_dual_bound_numba,
    _eval_total_cost_numba,
    _primal_polish_lattice_numba,
    _solve_all_items_penalized_numba,
    _solve_single_item_penalized_numba,
)
from opti_stock.inventory.newsvendor.slots import (
    _SLOT_DISCRETE,
    _SLOT_GAUSSIAN,
    _SLOT_KNOTS,
    _SLOT_NONE,
    _eval_item_cost_numba,
    _eval_item_deriv_numba,
    _eval_slot_cdf_numba,
)


@njit(cache=True)
def _solve_single_item_oda_smooth_numba(
    i: int,
    gamma: float,
    eta: float,
    x_lb: float,
    top_x: float,
    step: float,
    max_m: int,
    s0: float,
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
    Exact ``O(log M_i)`` Moreau-Yosida smooth primal response ``tilde_x_i(gamma; eta)`` for ODA
    coordinate binary search on both discrete/case-pack CDFs (``step > 0``) and continuous CDFs (``step == 0``).

    In discrete/case-pack mode, adds proximal curvature ``(eta / 2) * delta_{i,m}^2`` to each incremental
    step ``delta_{i,m} in [0, 1]``, making ``delta_{i,m}^*(gamma) = clip((-gamma - s_{i,m}) / eta, 0, 1)``
    continuous and strictly decreasing on active ramps while collapsing the ramp sum via an exact ``O(1)``
    telescoping difference ``f_i(x_lb + m_zero * step) - f_i(x_lb + m_full * step)``.
    """
    if step > 0.0:
        if max_m <= 0:
            return x_lb
        neg_g = -gamma
        if neg_g <= s0:
            return x_lb

        thresh_full = neg_g - eta
        if thresh_full <= s0:
            m_full = 0
        else:
            lo = 0
            hi = max_m
            while lo < hi:
                mid = (lo + hi) >> 1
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
                sm = (fm1 - fm0) / step
                if sm >= thresh_full:
                    hi = mid
                else:
                    lo = mid + 1
            m_full = lo

        if m_full >= max_m:
            return x_lb + float(max_m) * step

        xf0 = x_lb + float(m_full) * step
        f_mfull = _eval_item_cost_numba(
            i, xf0, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        f_mfull_next = _eval_item_cost_numba(
            i, xf0 + step, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            use_round_adj,
        )
        s_mfull = (f_mfull_next - f_mfull) / step
        if s_mfull >= neg_g:
            return xf0

        if m_full + 1 >= max_m:
            m_zero = max_m
            f_mzero = f_mfull_next
        else:
            f_mfull_next2 = _eval_item_cost_numba(
                i, xf0 + 2.0 * step, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                use_round_adj,
            )
            if (f_mfull_next2 - f_mfull_next) / step >= neg_g:
                m_zero = m_full + 1
                f_mzero = f_mfull_next
            else:
                lo2 = m_full + 2
                hi2 = max_m
                while lo2 < hi2:
                    mid2 = (lo2 + hi2) >> 1
                    xm2 = x_lb + float(mid2) * step
                    fa = _eval_item_cost_numba(
                        i, xm2, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    fb = _eval_item_cost_numba(
                        i, xm2 + step, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    if (fb - fa) / step >= neg_g:
                        hi2 = mid2
                    else:
                        lo2 = mid2 + 1
                m_zero = lo2
                f_mzero = _eval_item_cost_numba(
                    i, x_lb + float(m_zero) * step, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )

        cnt = float(m_zero - m_full)
        sum_slopes = (f_mzero - f_mfull) / step
        frac = (cnt * neg_g - sum_slopes) / eta
        if frac < 0.0:
            frac = 0.0
        elif frac > cnt:
            frac = cnt
        return x_lb + (float(m_full) + frac) * step

    if top_x <= x_lb + 1e-14:
        return x_lb
    if s0 + gamma >= 0.0:
        return x_lb
    span = top_x - x_lb
    inv_span = 1.0 / (span if span > 1.0 else 1.0)
    d_hi = (
        _eval_item_deriv_numba(
            i, top_x, cu_vec, cu_plus_co_vec, cexp_vec,
            p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
            s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
        )
        + eta * (top_x - x_lb) * inv_span
        + gamma
    )
    if d_hi <= 0.0:
        return top_x

    lo_x = x_lb
    hi_x = top_x
    for _ in range(52):
        mid_x = 0.5 * (lo_x + hi_x)
        dm = (
            _eval_item_deriv_numba(
                i, mid_x, cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
            )
            + eta * (mid_x - x_lb) * inv_span
            + gamma
        )
        if dm >= 0.0:
            hi_x = mid_x
        else:
            lo_x = mid_x
    return 0.5 * (lo_x + hi_x)

@njit(cache=True, inline="always")
def _solve_oda_table_item_numba(
    gamma: float,
    eta: float,
    x_lb: float,
    step: float,
    max_m: int,
    s_off: int,
    f_off: int,
    s_flat: np.ndarray,
    csum_s_flat: np.ndarray,
) -> float:
    """
    Fast ``O(log M_i)`` L1/L2-cached table lookup for ``tilde_x_i(gamma; eta)`` over precomputed
    economically weighted mixture marginal slopes ``s_flat[s_off : s_off + max_m]`` and cumulative
    slopes ``csum_s_flat[f_off : f_off + max_m + 1]``.
    """
    if max_m <= 0:
        return x_lb
    neg_g = -gamma
    s0 = s_flat[s_off]
    if neg_g <= s0:
        return x_lb

    thresh_full = neg_g - eta
    s_last = s_flat[s_off + max_m - 1]
    if thresh_full <= s0:
        m_full = 0
    elif s_last < thresh_full:
        return x_lb + float(max_m) * step
    else:
        lo = 0
        hi = max_m
        while lo < hi:
            mid = (lo + hi) >> 1
            if s_flat[s_off + mid] >= thresh_full:
                hi = mid
            else:
                lo = mid + 1
        m_full = lo

    if m_full >= max_m:
        return x_lb + float(max_m) * step

    s_mfull = s_flat[s_off + m_full]
    if s_mfull >= neg_g:
        return x_lb + float(m_full) * step

    if m_full + 1 >= max_m:
        m_zero = max_m
    elif s_flat[s_off + m_full + 1] >= neg_g:
        m_zero = m_full + 1
    elif s_last < neg_g:
        m_zero = max_m
    else:
        lo2 = m_full + 2
        hi2 = max_m
        while lo2 < hi2:
            mid2 = (lo2 + hi2) >> 1
            if s_flat[s_off + mid2] >= neg_g:
                hi2 = mid2
            else:
                lo2 = mid2 + 1
        m_zero = lo2

    cnt = float(m_zero - m_full)
    sum_slopes = csum_s_flat[f_off + m_zero] - csum_s_flat[f_off + m_full]
    frac = (cnt * neg_g - sum_slopes) / eta
    if frac < 0.0:
        frac = 0.0
    elif frac > cnt:
        frac = cnt
    return x_lb + (float(m_full) + frac) * step

@njit(cache=True)
def _solve_oda_constrained_numba(
    A: np.ndarray,
    b: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    feas_tol_vec: np.ndarray,
    is_lattice: bool,
    all_primary_discrete: bool,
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
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generalized Optimal Distribution Algorithm (Perakis, Singhvi & Spantidakis, 2020) via pure
    compiled Numba 1D coordinate dual binary searches over ``A @ x <= b`` (``A >= 0``), extended
    to discrete count CDFs, case-pack lattices, and perishable shelf-life mixtures via upfront
    precomputation of the economically weighted mixture marginal-slope & cumulative-slope tables.
    """
    m_con, n = A.shape
    top_vec = np.empty(n, dtype=np.float64)
    max_m_vec = np.zeros(n, dtype=np.int64)
    oda_step = np.zeros(n, dtype=np.float64)
    table_m = np.zeros(n, dtype=np.int64)
    s0_vec = np.zeros(n, dtype=np.float64)

    tot_table_steps = 0
    for i in range(n):
        tx = x_unc[i] if x_unc[i] > x_lb[i] else x_lb[i]
        if tx > x_ub[i]:
            tx = x_ub[i]
        top_vec[i] = tx
        st = step_vec[i]
        if st > 0.0:
            mm = int(math.floor((tx - x_lb[i]) / st + 1e-9))
            mm = mm if mm > 0 else 0
            max_m_vec[i] = mm
            oda_step[i] = st
            table_m[i] = mm
            tot_table_steps += mm
        else:
            span_i = tx - x_lb[i]
            if span_i > 1e-14:
                is_pwl_disc = (int(p_tags[i]) == _SLOT_DISCRETE) and (
                    (int(s_tags[i]) == _SLOT_NONE)
                    or (int(s_tags[i]) == _SLOT_DISCRETE and int(s_dbin[i]) == int(p_dbin[i]))
                )
                if is_pwl_disc:
                    dk = float(p_dbin[i])
                    lb_al = abs(x_lb[i] - math.floor(x_lb[i] / dk + 0.5) * dk) <= 1e-9
                    tx_al = abs(tx - math.floor(tx / dk + 0.5) * dk) <= 1e-9
                    if lb_al and tx_al:
                        mm_c = int(math.floor(span_i / dk + 0.5))
                        if mm_c > 0:
                            oda_step[i] = dk
                            table_m[i] = mm_c
                            tot_table_steps += mm_c
                            continue
                if (
                    int(p_tags[i]) == _SLOT_DISCRETE
                    and abs(x_lb[i] - math.floor(x_lb[i] + 0.5)) <= 1e-9
                    and abs(tx - math.floor(tx + 0.5)) <= 1e-9
                    and span_i <= 256.0
                ):
                    mm_c = 4 * int(math.floor(span_i + 0.5))
                    if mm_c < 32:
                        mm_c = 32
                else:
                    mm_c = 256
                oda_step[i] = span_i / float(mm_c)
                table_m[i] = mm_c
                tot_table_steps += mm_c

    # Precompute economically weighted mixture marginal slopes s_{i,m} = -C_{u,i} + (a_i + b_i) H_{i,m}
    # and cumulative slope sums once upfront whenever total segments fit comfortably in cache (<= 4M):
    use_table = tot_table_steps <= 4_000_000
    s_off = np.zeros(n, dtype=np.int64)
    f_off = np.zeros(n, dtype=np.int64)
    if use_table:
        s_flat = np.empty(tot_table_steps, dtype=np.float64)
        csum_s_flat = np.empty(tot_table_steps + n, dtype=np.float64)
    else:
        s_flat = np.empty(0, dtype=np.float64)
        csum_s_flat = np.empty(0, dtype=np.float64)

    s_cur = 0
    f_cur = 0
    slope_acc = 0.0
    slope_cnt = 0
    for i in range(n):
        if use_table:
            mm = table_m[i]
            s_off[i] = s_cur
            f_off[i] = f_cur
            csum_s_flat[f_cur] = 0.0
            if mm > 0:
                st_i = oda_step[i]
                lb_i = x_lb[i]
                prev_f = _eval_item_cost_numba(
                    i, lb_i, cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                    use_round_adj,
                )
                prev_s = -1e300
                acc_s = 0.0
                for m_step in range(mm):
                    nxt_f = _eval_item_cost_numba(
                        i, lb_i + float(m_step + 1) * st_i, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    sm = (nxt_f - prev_f) / st_i
                    if sm < prev_s:
                        sm = prev_s
                    prev_s = sm
                    prev_f = nxt_f
                    s_flat[s_cur + m_step] = sm
                    acc_s += sm
                    csum_s_flat[f_cur + m_step + 1] = acc_s
                s0 = s_flat[s_cur]
                s0_vec[i] = s0
                if s0 < 0.0:
                    slope_acc += -s0
                    slope_cnt += 1
            s_cur += mm
            f_cur += mm + 1
        else:
            st = step_vec[i]
            if st > 0.0:
                if max_m_vec[i] > 0:
                    f0 = _eval_item_cost_numba(
                        i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    f1 = _eval_item_cost_numba(
                        i, x_lb[i] + st, cu_vec, cu_plus_co_vec, cexp_vec,
                        p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                        s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        use_round_adj,
                    )
                    s0 = (f1 - f0) / st
                    s0_vec[i] = s0
                    if s0 < 0.0:
                        slope_acc += -s0
                        slope_cnt += 1
            elif top_vec[i] > x_lb[i] + 1e-14:
                s0 = _eval_item_deriv_numba(
                    i, x_lb[i], cu_vec, cu_plus_co_vec, cexp_vec,
                    p_tags, p_cdf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_kx, p_kcdf, p_koff, p_klen,
                    s_tags, s_cdf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_kx, s_kcdf, s_koff, s_klen,
                )
                s0_vec[i] = s0
                if s0 < 0.0:
                    slope_acc += -s0
                    slope_cnt += 1

    slope_scale = (slope_acc / float(slope_cnt)) if slope_cnt > 0 else 1.0
    if slope_scale < 1e-3:
        slope_scale = 1e-3

    nnz = 0
    for m in range(m_con):
        for i in range(n):
            if A[m, i] > 1e-15:
                nnz += 1
    a_indptr = np.zeros(m_con + 1, dtype=np.int64)
    a_indices = np.empty(nnz, dtype=np.int64)
    a_data = np.empty(nnz, dtype=np.float64)
    cursor = 0
    for m in range(m_con):
        a_indptr[m] = cursor
        for i in range(n):
            val = A[m, i]
            if val > 1e-15:
                a_indices[cursor] = i
                a_data[cursor] = val
                cursor += 1
    a_indptr[m_con] = cursor

    lam = np.zeros(m_con, dtype=np.float64)
    gamma = np.zeros(n, dtype=np.float64)

    if use_table or is_lattice or all_primary_discrete:
        eta_schedule = np.array(
            [1e-2 * slope_scale, 3e-4 * slope_scale, 1e-6 * slope_scale], dtype=np.float64
        )
    else:
        eta_schedule = np.array([1e-5 * slope_scale, 1e-9 * slope_scale], dtype=np.float64)

    sweeps_per_stage = max(80, int(max_iters))
    prev_dlam = np.zeros(m_con, dtype=np.float64)
    cur_dlam = np.zeros(m_con, dtype=np.float64)
    lam_before = np.empty(m_con, dtype=np.float64)

    for s_idx in range(len(eta_schedule)):
        eta = eta_schedule[s_idx]
        stage_tol = tol * (10.0 if s_idx == 0 else (2.0 if s_idx + 1 < len(eta_schedule) else 0.25))
        max_bisect = 26 if s_idx == 0 else (36 if s_idx + 1 < len(eta_schedule) else 50)
        for p_zero_i in range(m_con):
            prev_dlam[p_zero_i] = 0.0
        for sw_idx in range(sweeps_per_stage):
            for m in range(m_con):
                lam_before[m] = lam[m]
            max_rel_lam_diff = 0.0
            max_lam_val = 1.0
            for m in range(m_con):
                start_p = a_indptr[m]
                end_p = a_indptr[m + 1]
                old_lm = lam[m]
                if start_p == end_p:
                    lam[m] = 0.0
                    continue

                if old_lm > 0.0:
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        g_new = gamma[idx_i] - old_lm * a_data[p]
                        gamma[idx_i] = g_new if g_new > 0.0 else 0.0

                lhs_zero = 0.0
                lam_ub = 0.0
                for p in range(start_p, end_p):
                    idx_i = a_indices[p]
                    a_mi = a_data[p]
                    if use_table:
                        xi0 = _solve_oda_table_item_numba(
                            gamma[idx_i], eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                            s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                        )
                    else:
                        xi0 = _solve_single_item_oda_smooth_numba(
                            idx_i, gamma[idx_i], eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                            max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                            cu_vec, cu_plus_co_vec, cexp_vec,
                            p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                            s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                        )
                    lhs_zero += a_mi * xi0
                    rem = -s0_vec[idx_i] - gamma[idx_i]
                    if rem > 0.0:
                        cand = rem / a_mi
                        if cand > lam_ub:
                            lam_ub = cand

                cap_m = b[m]
                denom_cap = abs(cap_m) if abs(cap_m) > 1.0 else 1.0
                row_btol = feas_tol_vec[m] * 0.25
                stage_btol = 0.05 * stage_tol * denom_cap
                if stage_btol > row_btol:
                    row_btol = stage_btol
                if lhs_zero <= cap_m + row_btol:
                    new_lm = 0.0
                else:
                    lo = 0.0
                    hi = lam_ub * (1.0 + 1e-8) + 1e-11
                    for _ in range(max_bisect):
                        mid = 0.5 * (lo + hi)
                        lhs_mid = 0.0
                        if use_table:
                            for p in range(start_p, end_p):
                                idx_i = a_indices[p]
                                a_mi = a_data[p]
                                lhs_mid += a_mi * _solve_oda_table_item_numba(
                                    gamma[idx_i] + mid * a_mi, eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                                    s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                                )
                        else:
                            for p in range(start_p, end_p):
                                idx_i = a_indices[p]
                                a_mi = a_data[p]
                                lhs_mid += a_mi * _solve_single_item_oda_smooth_numba(
                                    idx_i, gamma[idx_i] + mid * a_mi, eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                                    max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                                    cu_vec, cu_plus_co_vec, cexp_vec,
                                    p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                                    s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                                )
                        if lhs_mid > cap_m:
                            lo = mid
                        else:
                            hi = mid
                        if abs(lhs_mid - cap_m) <= row_btol or (hi - lo) <= 1e-12 * (1.0 if hi < 1.0 else hi):
                            break
                    new_lm = hi
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        gamma[idx_i] += new_lm * a_data[p]

                lam[m] = new_lm
                if new_lm > max_lam_val:
                    max_lam_val = new_lm
                diff_lm = abs(new_lm - old_lm)
                if diff_lm > max_rel_lam_diff:
                    max_rel_lam_diff = diff_lm

            if max_rel_lam_diff <= stage_tol * max_lam_val:
                kkt_ok = True
                for m in range(m_con):
                    start_p = a_indptr[m]
                    end_p = a_indptr[m + 1]
                    lhs_m = 0.0
                    for p in range(start_p, end_p):
                        idx_i = a_indices[p]
                        if use_table:
                            xim = _solve_oda_table_item_numba(
                                gamma[idx_i], eta, x_lb[idx_i], oda_step[idx_i], table_m[idx_i],
                                s_off[idx_i], f_off[idx_i], s_flat, csum_s_flat,
                            )
                        else:
                            xim = _solve_single_item_oda_smooth_numba(
                                idx_i, gamma[idx_i], eta, x_lb[idx_i], top_vec[idx_i], step_vec[idx_i],
                                max_m_vec[idx_i], s0_vec[idx_i], use_round_adj,
                                cu_vec, cu_plus_co_vec, cexp_vec,
                                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
                            )
                        lhs_m += a_data[p] * xim
                    denom_b = abs(b[m]) if abs(b[m]) > 1.0 else 1.0
                    err_m = abs(lhs_m - b[m]) if lam[m] > 0.0 else (lhs_m - b[m] if lhs_m > b[m] else 0.0)
                    if err_m > stage_tol * denom_b + feas_tol_vec[m]:
                        kkt_ok = False
                        break
                if kkt_ok:
                    break

            # Safe geometric ridge extrapolation when consecutive Gauss-Seidel dual displacements
            # align strongly (e.g. collinear store budget + department sub-budget constraints):
            dot_cc = 0.0
            dot_pp = 0.0
            dot_cp = 0.0
            for m in range(m_con):
                dl = lam[m] - lam_before[m]
                cur_dlam[m] = dl
                dot_cc += dl * dl
                dot_pp += prev_dlam[m] * prev_dlam[m]
                dot_cp += dl * prev_dlam[m]
            if sw_idx >= 2 and (sw_idx % 3 == 2) and dot_cc > 1e-24 and dot_pp > 1e-24 and dot_cp > 0.0:
                cos_sim = dot_cp / math.sqrt(dot_cc * dot_pp)
                if cos_sim > 0.90:
                    ratio = math.sqrt(dot_cc / dot_pp)
                    if ratio > 0.92:
                        ratio = 0.92
                    extrap = ratio / (1.0 - ratio)
                    if extrap > 6.0:
                        extrap = 6.0
                    for m in range(m_con):
                        nl = lam[m] + extrap * cur_dlam[m]
                        lam[m] = nl if nl > 0.0 else 0.0
                    for i in range(n):
                        gamma[i] = 0.0
                    for m in range(m_con):
                        lm_val = lam[m]
                        if lm_val > 0.0:
                            for p in range(a_indptr[m], a_indptr[m + 1]):
                                gamma[a_indices[p]] += lm_val * a_data[p]
                    for m in range(m_con):
                        prev_dlam[m] = 0.0
                    continue
            for m in range(m_con):
                prev_dlam[m] = cur_dlam[m]

    eta_final = eta_schedule[len(eta_schedule) - 1]
    x_smooth = np.empty(n, dtype=np.float64)
    for i in range(n):
        if use_table:
            x_smooth[i] = _solve_oda_table_item_numba(
                gamma[i], eta_final, x_lb[i], oda_step[i], table_m[i],
                s_off[i], f_off[i], s_flat, csum_s_flat,
            )
        else:
            x_smooth[i] = _solve_single_item_oda_smooth_numba(
                i, gamma[i], eta_final, x_lb[i], top_vec[i], step_vec[i],
                max_m_vec[i], s0_vec[i], use_round_adj,
                cu_vec, cu_plus_co_vec, cexp_vec,
                p_tags, p_means, p_cdf, p_kpmf, p_doff, p_dlen, p_dmin, p_dbin, p_gmu, p_gsig, p_gg0, p_kx, p_kcdf, p_kint, p_koff, p_klen,
                s_tags, s_means, s_cdf, s_kpmf, s_doff, s_dlen, s_dmin, s_dbin, s_gmu, s_gsig, s_gg0, s_kx, s_kcdf, s_kint, s_koff, s_klen,
            )
    return x_smooth, lam
