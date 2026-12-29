"""NewsvendorResult dataclass, distribution slot packing, and Numba item cost/derivative kernels."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numba import njit
from numba.typed import List as NumbaList

from opti_stock.distributions.discrete import DiscreteDistribution, PredictiveDistribution
from opti_stock.inventory.newsvendor.gaussian import (
    GaussianDemandDistribution,
    _std_norm_cdf_numba,
    _std_norm_loss_g_numba,
)


_SLOT_NONE = 0

_SLOT_DISCRETE = 1

_SLOT_GAUSSIAN = 2

_SLOT_KNOTS = 3

@dataclass
class NewsvendorResult:
    """
    Structured solution returned by :func:`solve_constrained_newsvendor`.

    Attributes
    ----------
    x : np.ndarray
        Optimal target inventory vector of length ``N`` (`int64` on integer/case-pack grids,
        `float64` in continuous mode or `NaN` when ``is_feasible=False``).
    status : {"optimal", "infeasible"}
        Solver termination status.
    is_feasible : bool
        ``True`` if a solution satisfying ``A @ x <= b`` and ``x_min <= x <= x_max`` exists.
    expected_cost : float
        Total expected newsvendor underage + holding + overage/spoilage cost ``sum_i f_i(x_i)``
        evaluated on the exact distributions (`NaN` if infeasible).
    expected_profit : float
        Total expected economic profit ``sum_i (p_i - c_i) E[D_i] - expected_cost`` (`NaN` if infeasible).
    dual_variables : np.ndarray
        Non-negative shadow-price vector ``lambda`` of length ``M`` associated with ``A @ x <= b``.
    constraint_lhs : np.ndarray
        Resource usage vector ``A @ x`` of length ``M`` (evaluated at ``x_lb`` when box-feasible
        but capacity-infeasible, or ``NaN`` when box-infeasible).
    constraint_slack : np.ndarray
        Remaining capacity vector ``b - A @ x`` of length ``M``.
    max_violation : float
        ``max(0.0, max_m(A_m x - b_m))`` (strictly ``> 0`` when capacity-infeasible).
    method_used : str
        Algorithmic path executed (e.g. ``"unconstrained"``, ``"bisection_1d"``,
        ``"oda"``, ``"highs_lp"``, ``"highs_milp"``).
    message : str
        Human-readable diagnostic summary.
    dual_lower_bound : float
        Certified Lagrangian dual lower bound ``D(lambda^*) <= F(x^*)`` on ``expected_cost``
        (Perakis, Singhvi & Spantidakis, 2020, Remark 1; ``NaN`` if infeasible).
    optimality_gap : float
        Certified relative duality gap ``max(0, expected_cost - dual_lower_bound) / max(1, |expected_cost|)``
        (``0.0`` when strong duality holds; ``NaN`` if infeasible).
    """

    x: np.ndarray
    status: str
    is_feasible: bool
    expected_cost: float
    dual_variables: np.ndarray
    constraint_lhs: np.ndarray
    constraint_slack: np.ndarray
    max_violation: float
    method_used: str
    expected_profit: float = float("nan")
    message: str = ""
    dual_lower_bound: float = float("nan")
    optimality_gap: float = float("nan")

def _pack_distribution_slots(
    dists: Sequence[PredictiveDistribution | tuple[float, float] | None],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Pack a heterogeneous sequence of ``N`` :class:`PredictiveDistribution` objects (or ``None``)
    into flat contiguous arrays for zero-overhead compiled Numba evaluation.
    """
    n = len(dists)
    tags = np.zeros(n, dtype=np.int64)
    means = np.zeros(n, dtype=np.float64)
    q9995 = np.zeros(n, dtype=np.float64)

    # Discrete CSR buffers:
    disc_offsets = np.zeros(n, dtype=np.int64)
    disc_lengths = np.zeros(n, dtype=np.int64)
    disc_mins = np.zeros(n, dtype=np.int64)
    disc_bins = np.ones(n, dtype=np.int64)
    cdf_chunks: list[np.ndarray] = []
    kpmf_chunks: list[np.ndarray] = []
    disc_cursor = 0

    # Gaussian buffers:
    gauss_mu = np.zeros(n, dtype=np.float64)
    gauss_sigma = np.zeros(n, dtype=np.float64)
    gauss_g0 = np.zeros(n, dtype=np.float64)

    # Continuous piecewise-linear CDF knot CSR buffers:
    knot_offsets = np.zeros(n, dtype=np.int64)
    knot_lengths = np.zeros(n, dtype=np.int64)
    kx_chunks: list[np.ndarray] = []
    kcdf_chunks: list[np.ndarray] = []
    kint_chunks: list[np.ndarray] = []
    knot_cursor = 0

    for i, d in enumerate(dists):
        if d is None:
            tags[i] = _SLOT_NONE
            continue

        if isinstance(d, tuple) and len(d) == 2:
            d = GaussianDemandDistribution(float(d[0]), float(d[1]))

        if isinstance(d, DiscreteDistribution):
            if d.min < 0:
                raise ValueError(f"Demand distribution at index {i} has negative minimum support ({d.min}).")
            tags[i] = _SLOT_DISCRETE
            pmf = np.asarray(d.pmf, dtype=np.float64)
            ln = len(pmf)
            sup = int(d.min) + int(d.bin_size) * np.arange(ln, dtype=np.float64)
            cdf = np.maximum.accumulate(np.cumsum(pmf))
            if cdf[-1] > 0.0:
                cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
            kpmf = np.cumsum(sup * pmf)
            means[i] = float(kpmf[-1])
            q9995[i] = float(sup[-1])
            disc_offsets[i] = disc_cursor
            disc_lengths[i] = ln
            disc_mins[i] = int(d.min)
            disc_bins[i] = int(d.bin_size)
            cdf_chunks.append(np.ascontiguousarray(cdf, dtype=np.float64))
            kpmf_chunks.append(np.ascontiguousarray(kpmf, dtype=np.float64))
            disc_cursor += ln
        elif isinstance(d, GaussianDemandDistribution):
            tags[i] = _SLOT_GAUSSIAN
            gauss_mu[i] = float(d.mu)
            gauss_sigma[i] = float(d.sigma)
            gauss_g0[i] = float(d._g0)
            means[i] = float(d.mean())
            q9995[i] = float(np.atleast_1d(d.quantile(0.9995))[0])
        elif isinstance(d, PredictiveDistribution):
            tags[i] = _SLOT_KNOTS
            knots_tau = getattr(d, "_knots_tau", None)
            knots_q = getattr(d, "_knots_q", None)
            theta = getattr(d, "theta", None)
            tol_d = float(getattr(d, "tol", 1e-4))
            if knots_tau is not None and knots_q is not None:
                tau_last = float(knots_tau[-1])
                if theta is not None and float(theta) > 0.0 and tol_d < 1.0 - tau_last:
                    tail_taus = 1.0 - np.geomspace(1.0 - tau_last, tol_d, 33)[1:]
                    u_grid = np.concatenate([knots_tau, tail_taus])
                else:
                    u_grid = np.asarray(knots_tau, dtype=np.float64)
                x_raw = np.maximum(0.0, np.atleast_1d(d.quantile(u_grid)).astype(np.float64))
                cdf_raw = np.clip(u_grid / max(1e-12, float(u_grid[-1])), 0.0, 1.0)
            else:
                u_grid = np.concatenate(
                    [np.linspace(0.0, 0.95, 96, endpoint=False), np.linspace(0.95, 0.9995, 33)]
                )
                x_raw = np.maximum(0.0, np.atleast_1d(d.quantile(u_grid)).astype(np.float64))
                cdf_raw = np.clip(np.atleast_1d(d.cdf_at(x_raw)).astype(np.float64), 0.0, 1.0)
                cdf_raw[-1] = 1.0

            # Deduplicate identical x knots keeping highest CDF (right-continuous CDF):
            if x_raw[0] > 0.0:
                x_raw = np.concatenate(([0.0], x_raw))
                cdf_raw = np.concatenate(([0.0], cdf_raw))
            kx_list = [float(x_raw[0])]
            kc_list = [float(cdf_raw[0])]
            for xi, ci in zip(x_raw[1:], cdf_raw[1:]):
                xf = float(xi)
                cf = max(kc_list[-1], float(ci))
                if xf <= kx_list[-1] + 1e-12:
                    kc_list[-1] = cf
                else:
                    kx_list.append(xf)
                    kc_list.append(cf)
            kc_list[-1] = 1.0
            kx_arr = np.asarray(kx_list, dtype=np.float64)
            kc_arr = np.asarray(kc_list, dtype=np.float64)
            kint_arr = np.zeros(len(kx_arr), dtype=np.float64)
            for j in range(len(kx_arr) - 1):
                dx = kx_arr[j + 1] - kx_arr[j]
                kint_arr[j + 1] = kint_arr[j] + 0.5 * (kc_arr[j] + kc_arr[j + 1]) * dx

            # Consistent mean E[D] = x_max - int_0^{x_max} F(t) dt:
            means[i] = max(0.0, float(kx_arr[-1] - kint_arr[-1]))
            q9995[i] = float(kx_arr[-1])
            knot_offsets[i] = knot_cursor
            knot_lengths[i] = len(kx_arr)
            kx_chunks.append(kx_arr)
            kcdf_chunks.append(kc_arr)
            kint_chunks.append(kint_arr)
            knot_cursor += len(kx_arr)
        else:
            raise TypeError(
                f"Expected PredictiveDistribution (or None) at index {i}, got {type(d).__name__}."
            )

    cdf_flat = np.concatenate(cdf_chunks) if cdf_chunks else np.empty(0, dtype=np.float64)
    kpmf_flat = np.concatenate(kpmf_chunks) if kpmf_chunks else np.empty(0, dtype=np.float64)
    kx_flat = np.concatenate(kx_chunks) if kx_chunks else np.empty(0, dtype=np.float64)
    kcdf_flat = np.concatenate(kcdf_chunks) if kcdf_chunks else np.empty(0, dtype=np.float64)
    kint_flat = np.concatenate(kint_chunks) if kint_chunks else np.empty(0, dtype=np.float64)

    return (
        tags,
        means,
        q9995,
        cdf_flat,
        kpmf_flat,
        disc_offsets,
        disc_lengths,
        disc_mins,
        disc_bins,
        gauss_mu,
        gauss_sigma,
        gauss_g0,
        kx_flat,
        kcdf_flat,
        kint_flat,
        knot_offsets,
        knot_lengths,
    )

@njit(cache=True)
def _eval_slot_excess_numba(
    x: float,
    tag: int,
    mean_d: float,
    cdf_flat: np.ndarray,
    kpmf_flat: np.ndarray,
    d_off: int,
    d_len: int,
    d_min: int,
    d_bin: int,
    g_mu: float,
    g_sig: float,
    g_g0: float,
    kx_flat: np.ndarray,
    kcdf_flat: np.ndarray,
    kint_flat: np.ndarray,
    k_off: int,
    k_len: int,
    use_round_adj: bool,
) -> float:
    """
    Evaluate ``E[(x - D)^+]`` for one packed distribution slot in ``O(1)`` (or ``O(log K)`` for knots).
    """
    if tag == _SLOT_NONE or x < 0.0:
        return 0.0

    if tag == _SLOT_DISCRETE:
        s_min = float(d_min)
        bs = float(d_bin)
        if x < s_min:
            return 0.0
        if x == s_min:
            if use_round_adj and d_len > 0:
                return 0.5 * bs * cdf_flat[d_off]
            return 0.0
        s_max = s_min + float(d_len - 1) * bs
        if x >= s_max:
            base_ex = x - mean_d
            if use_round_adj:
                base_ex += 0.5 * bs
            return base_ex if base_ex > 0.0 else 0.0
        idx = int(math.floor((x - s_min) / bs))
        if idx < 0:
            idx = 0
        elif idx >= d_len:
            idx = d_len - 1
        c_val = cdf_flat[d_off + idx]
        kp_val = kpmf_flat[d_off + idx]
        ex = x * c_val - kp_val
        if use_round_adj:
            ex += 0.5 * bs * c_val
        return ex if ex > 0.0 else 0.0

    if tag == _SLOT_GAUSSIAN:
        if g_sig <= 1e-12:
            m0 = g_mu if g_mu > 0.0 else 0.0
            return (x - m0) if x > m0 else 0.0
        gz = _std_norm_loss_g_numba((x - g_mu) / g_sig)
        diff = gz - g_g0
        return g_sig * diff if diff > 0.0 else 0.0

    # _SLOT_KNOTS:
    x_first = kx_flat[k_off]
    if x <= x_first:
        return 0.0
    x_last = kx_flat[k_off + k_len - 1]
    if x >= x_last:
        ex = kint_flat[k_off + k_len - 1] + (x - x_last)
        return ex if ex > 0.0 else 0.0
    lo = 0
    hi = k_len - 2
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if kx_flat[k_off + mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    x0 = kx_flat[k_off + lo]
    x1 = kx_flat[k_off + lo + 1]
    c0 = kcdf_flat[k_off + lo]
    c1 = kcdf_flat[k_off + lo + 1]
    dx = x - x0
    seg = x1 - x0
    slope = (c1 - c0) / seg if seg > 1e-15 else 0.0
    ex = kint_flat[k_off + lo] + dx * (c0 + 0.5 * slope * dx)
    return ex if ex > 0.0 else 0.0

@njit(cache=True)
def _eval_slot_cdf_numba(
    x: float,
    tag: int,
    cdf_flat: np.ndarray,
    d_off: int,
    d_len: int,
    d_min: int,
    d_bin: int,
    g_mu: float,
    g_sig: float,
    kx_flat: np.ndarray,
    kcdf_flat: np.ndarray,
    k_off: int,
    k_len: int,
) -> float:
    """Evaluate continuous/right-continuous ``F(x) = P(D <= x)`` for one packed distribution slot."""
    if tag == _SLOT_NONE or x < 0.0:
        return 0.0
    if tag == _SLOT_DISCRETE:
        s_min = float(d_min)
        if x < s_min:
            return 0.0
        bs = float(d_bin)
        idx = int(math.floor((x - s_min) / bs))
        if idx >= d_len - 1:
            return 1.0
        return cdf_flat[d_off + idx]
    if tag == _SLOT_GAUSSIAN:
        if g_sig <= 1e-12:
            m0 = g_mu if g_mu > 0.0 else 0.0
            return 1.0 if x >= m0 else 0.0
        return _std_norm_cdf_numba((x - g_mu) / g_sig)
    # _SLOT_KNOTS:
    x_first = kx_flat[k_off]
    if x < x_first:
        return 0.0
    x_last = kx_flat[k_off + k_len - 1]
    if x >= x_last:
        return 1.0
    lo = 0
    hi = k_len - 2
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if kx_flat[k_off + mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    x0 = kx_flat[k_off + lo]
    x1 = kx_flat[k_off + lo + 1]
    c0 = kcdf_flat[k_off + lo]
    c1 = kcdf_flat[k_off + lo + 1]
    seg = x1 - x0
    if seg <= 1e-15:
        return c1
    return c0 + (c1 - c0) * ((x - x0) / seg)

@njit(cache=True)
def _eval_item_cost_numba(
    i: int,
    x: float,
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
    use_round_adj: bool,
) -> float:
    """
    Evaluate convex per-item newsvendor cost:
        f_i(x) = C_{u,i} * (E[D_i] - x) + (C_{u,i} + C_{o,i})_+ * E[(x - D_i)^+]
                 + C_{exp,i} * E[(x - D_i^{SL})^+]
    """
    ex_d = _eval_slot_excess_numba(
        x,
        int(p_tags[i]),
        p_means[i],
        p_cdf,
        p_kpmf,
        int(p_doff[i]),
        int(p_dlen[i]),
        int(p_dmin[i]),
        int(p_dbin[i]),
        p_gmu[i],
        p_gsig[i],
        p_gg0[i],
        p_kx,
        p_kcdf,
        p_kint,
        int(p_koff[i]),
        int(p_klen[i]),
        use_round_adj,
    )
    cost = cu_vec[i] * (p_means[i] - x) + cu_plus_co_vec[i] * ex_d
    if int(s_tags[i]) != _SLOT_NONE and cexp_vec[i] > 0.0:
        ex_sl = _eval_slot_excess_numba(
            x,
            int(s_tags[i]),
            s_means[i],
            s_cdf,
            s_kpmf,
            int(s_doff[i]),
            int(s_dlen[i]),
            int(s_dmin[i]),
            int(s_dbin[i]),
            s_gmu[i],
            s_gsig[i],
            s_gg0[i],
            s_kx,
            s_kcdf,
            s_kint,
            int(s_koff[i]),
            int(s_klen[i]),
            False,
        )
        cost += cexp_vec[i] * ex_sl
    return cost

@njit(cache=True)
def _eval_item_deriv_numba(
    i: int,
    x: float,
    cu_vec: np.ndarray,
    cu_plus_co_vec: np.ndarray,
    cexp_vec: np.ndarray,
    p_tags: np.ndarray,
    p_cdf: np.ndarray,
    p_doff: np.ndarray,
    p_dlen: np.ndarray,
    p_dmin: np.ndarray,
    p_dbin: np.ndarray,
    p_gmu: np.ndarray,
    p_gsig: np.ndarray,
    p_kx: np.ndarray,
    p_kcdf: np.ndarray,
    p_koff: np.ndarray,
    p_klen: np.ndarray,
    s_tags: np.ndarray,
    s_cdf: np.ndarray,
    s_doff: np.ndarray,
    s_dlen: np.ndarray,
    s_dmin: np.ndarray,
    s_dbin: np.ndarray,
    s_gmu: np.ndarray,
    s_gsig: np.ndarray,
    s_kx: np.ndarray,
    s_kcdf: np.ndarray,
    s_koff: np.ndarray,
    s_klen: np.ndarray,
) -> float:
    """Evaluate right-hand derivative ``f_i'(x)`` in continuous mode."""
    cdf_d = _eval_slot_cdf_numba(
        x,
        int(p_tags[i]),
        p_cdf,
        int(p_doff[i]),
        int(p_dlen[i]),
        int(p_dmin[i]),
        int(p_dbin[i]),
        p_gmu[i],
        p_gsig[i],
        p_kx,
        p_kcdf,
        int(p_koff[i]),
        int(p_klen[i]),
    )
    deriv = -cu_vec[i] + cu_plus_co_vec[i] * cdf_d
    if int(s_tags[i]) != _SLOT_NONE and cexp_vec[i] > 0.0:
        cdf_sl = _eval_slot_cdf_numba(
            x,
            int(s_tags[i]),
            s_cdf,
            int(s_doff[i]),
            int(s_dlen[i]),
            int(s_dmin[i]),
            int(s_dbin[i]),
            s_gmu[i],
            s_gsig[i],
            s_kx,
            s_kcdf,
            int(s_koff[i]),
            int(s_klen[i]),
        )
        deriv += cexp_vec[i] * cdf_sl
    return deriv
