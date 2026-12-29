"""Zero-SOS2 incremental piecewise-linear LP/MILP builder for HiGHS."""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse

from opti_stock.inventory.newsvendor.slots import (
    _SLOT_DISCRETE,
    _SLOT_GAUSSIAN,
    _SLOT_KNOTS,
    _SLOT_NONE,
    _eval_item_cost_numba,
)


def _build_incremental_pwl_model(
    A: np.ndarray,
    b: np.ndarray,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    step_vec: np.ndarray,
    x_unc: np.ndarray,
    q9995_top: np.ndarray,
    has_neg_A: np.ndarray,
    is_lattice: bool,
    max_breakpoints: int,
    eval_item_cost_fn: Any,
    asymptotic_slopes: np.ndarray,
    disc_kink_steps: np.ndarray | None = None,
    zoom_centers: np.ndarray | None = None,
    zoom_radius_steps: int = 12,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    sparse.csc_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
]:
    """
    Construct the sparse incremental-delta convex piecewise-linear LP/MILP formulation:
        x_i = x_lb[i] + scale_i * sum_{k} delta_{i,k}
    where ``0 <= delta_{i,k} <= ub_{i,k}`` (with ``scale_i = step_vec[i]`` and ``integrality = 1``
    in lattice mode, or ``scale_i = 1.0`` and ``integrality = 0`` in continuous mode).

    Because ``f_i`` is convex, segment slopes ``c_{i,0} <= c_{i,1} <= ...`` are monotonically
    non-decreasing, requiring **zero SOS2 or binary variables**!
    """
    m_con, n = A.shape
    b_rhs = b - A @ x_lb

    c_list: list[float] = []
    ub_list: list[float] = []
    var_item_idx: list[int] = []
    var_scales: list[float] = []
    any_coarse_lattice = False

    for i in range(n):
        lb_i = float(x_lb[i])
        ub_i = float(x_ub[i])
        if has_neg_A[i]:
            if math.isfinite(ub_i):
                top_i = ub_i
            else:
                base_top = max(float(x_unc[i]), float(q9995_top[i]), lb_i + (20.0 * step_vec[i] if is_lattice else 20.0))
                top_i = base_top
        else:
            top_i = min(ub_i, max(lb_i, float(x_unc[i])))

        if is_lattice:
            st = float(step_vec[i])
            total_steps = max(0, int(round((top_i - lb_i) / st)))
            if total_steps > 0:
                if zoom_centers is not None:
                    c_m = int(round((float(zoom_centers[i]) - lb_i) / st))
                    c_m = max(0, min(total_steps, c_m))
                    lo_z = max(0, c_m - zoom_radius_steps)
                    hi_z = min(total_steps, c_m + zoom_radius_steps)
                    fine = np.arange(lo_z, hi_z + 1, dtype=np.int64)
                    left_coarse = (
                        np.unique(np.rint(np.linspace(0, lo_z, min(lo_z + 1, 10))).astype(np.int64))
                        if lo_z > 0
                        else np.empty(0, dtype=np.int64)
                    )
                    right_coarse = (
                        np.unique(
                            np.rint(np.linspace(hi_z, total_steps, min(total_steps - hi_z + 1, 10))).astype(np.int64)
                        )
                        if hi_z < total_steps
                        else np.empty(0, dtype=np.int64)
                    )
                    m_knots = np.unique(np.concatenate([left_coarse, fine, right_coarse]))
                elif total_steps <= max_breakpoints:
                    m_knots = np.arange(0, total_steps + 1, dtype=np.int64)
                else:
                    any_coarse_lattice = True
                    # Concentrate half the knots near x_unc[i] and spread the rest across [0, total_steps]:
                    unc_m = max(0, min(total_steps, int(round((float(x_unc[i]) - lb_i) / st))))
                    n_global = max(4, max_breakpoints // 2)
                    g_knots = np.rint(np.linspace(0, total_steps, n_global + 1)).astype(np.int64)
                    rad = max(4, max_breakpoints // 4)
                    l_lo = max(0, unc_m - rad)
                    l_hi = min(total_steps, unc_m + rad)
                    l_knots = np.arange(l_lo, l_hi + 1, max(1, (l_hi - l_lo) // max(1, max_breakpoints // 2)), dtype=np.int64)
                    m_knots = np.unique(np.concatenate([g_knots, l_knots, np.array([0, unc_m, total_steps], dtype=np.int64)]))

                f_vals = np.array([eval_item_cost_fn(i, lb_i + float(m) * st) for m in m_knots], dtype=np.float64)
                prev_slope = -np.inf
                for k in range(len(m_knots) - 1):
                    dm = int(m_knots[k + 1] - m_knots[k])
                    if dm <= 0:
                        continue
                    slope_pack = (f_vals[k + 1] - f_vals[k]) / float(dm)
                    if slope_pack < prev_slope:
                        slope_pack = prev_slope
                    prev_slope = slope_pack
                    c_list.append(float(slope_pack))
                    ub_list.append(float(dm))
                    var_item_idx.append(i)
                    var_scales.append(st)

            if has_neg_A[i] and math.isinf(ub_i):
                ray_slope = max(
                    c_list[-1] if (var_item_idx and var_item_idx[-1] == i) else -np.inf,
                    float(asymptotic_slopes[i]) * st,
                )
                c_list.append(float(ray_slope))
                ub_list.append(np.inf)
                var_item_idx.append(i)
                var_scales.append(st)
        else:
            span = top_i - lb_i
            if span > 1e-12:
                dk_i = float(disc_kink_steps[i]) if disc_kink_steps is not None else 0.0
                if dk_i > 0.0:
                    # Discrete PMF has exact piecewise-linear kinks exclusively at multiples of dk_i:
                    k_lo = int(math.ceil((lb_i + 1e-12) / dk_i))
                    k_hi = int(math.floor((top_i - 1e-12) / dk_i))
                    n_kinks = max(0, k_hi - k_lo + 1)
                    if n_kinks <= max(max_breakpoints, 128):
                        mid_kinks = (
                            (np.arange(k_lo, k_hi + 1, dtype=np.float64) * dk_i)
                            if n_kinks > 0
                            else np.empty(0, dtype=np.float64)
                        )
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), mid_kinks, np.array([top_i], dtype=np.float64)])
                        )
                    elif zoom_centers is not None:
                        zc_k = int(round(max(lb_i, min(top_i, float(zoom_centers[i]))) / dk_i))
                        zlo_k = max(k_lo, zc_k - zoom_radius_steps)
                        zhi_k = min(k_hi, zc_k + zoom_radius_steps)
                        fine_k = np.arange(zlo_k, zhi_k + 1, dtype=np.int64)
                        left_k = (
                            np.rint(np.linspace(k_lo, zlo_k, min(zlo_k - k_lo + 1, 10))).astype(np.int64)
                            if zlo_k > k_lo
                            else np.empty(0, dtype=np.int64)
                        )
                        right_k = (
                            np.rint(np.linspace(zhi_k, k_hi, min(k_hi - zhi_k + 1, 10))).astype(np.int64)
                            if zhi_k < k_hi
                            else np.empty(0, dtype=np.int64)
                        )
                        all_k = np.unique(np.concatenate([left_k, fine_k, right_k])).astype(np.float64) * dk_i
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), all_k, np.array([top_i], dtype=np.float64)])
                        )
                    else:
                        any_coarse_lattice = True
                        sub_k = np.unique(np.rint(np.linspace(k_lo, k_hi, max_breakpoints)).astype(np.int64)).astype(np.float64) * dk_i
                        t_knots = np.unique(
                            np.concatenate([np.array([lb_i], dtype=np.float64), sub_k, np.array([top_i], dtype=np.float64)])
                        )
                elif zoom_centers is not None:
                    zc = max(lb_i, min(top_i, float(zoom_centers[i])))
                    rad_x = max(1e-3, 0.08 * span)
                    zlo = max(lb_i, zc - rad_x)
                    zhi = min(top_i, zc + rad_x)
                    t_knots = np.unique(
                        np.concatenate(
                            [
                                np.linspace(lb_i, zlo, 8),
                                np.linspace(zlo, zhi, max_breakpoints),
                                np.linspace(zhi, top_i, 8),
                            ]
                        )
                    )
                else:
                    t_knots = np.linspace(lb_i, top_i, max_breakpoints + 1)

                f_vals = np.array([eval_item_cost_fn(i, float(t)) for t in t_knots], dtype=np.float64)
                prev_slope = -np.inf
                for k in range(len(t_knots) - 1):
                    dt = float(t_knots[k + 1] - t_knots[k])
                    if dt <= 1e-14:
                        continue
                    slope_u = (f_vals[k + 1] - f_vals[k]) / dt
                    if slope_u < prev_slope:
                        slope_u = prev_slope
                    prev_slope = slope_u
                    c_list.append(float(slope_u))
                    ub_list.append(dt)
                    var_item_idx.append(i)
                    var_scales.append(1.0)

            if has_neg_A[i] and math.isinf(ub_i):
                ray_slope = max(
                    c_list[-1] if (var_item_idx and var_item_idx[-1] == i) else -np.inf,
                    float(asymptotic_slopes[i]),
                )
                c_list.append(float(ray_slope))
                ub_list.append(np.inf)
                var_item_idx.append(i)
                var_scales.append(1.0)

    n_vars = len(c_list)
    c_vec = np.asarray(c_list, dtype=np.float64)
    ub_vec = np.asarray(ub_list, dtype=np.float64)
    item_idx_arr = np.asarray(var_item_idx, dtype=np.int64)
    scale_arr = np.asarray(var_scales, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int8) if is_lattice else np.zeros(n_vars, dtype=np.int8)

    if n_vars == 0 or m_con == 0:
        A_csc = sparse.csc_matrix((m_con, n_vars), dtype=np.float64)
    else:
        # Build sparse matrix A_delta[:, v] = A[:, item_idx_arr[v]] * scale_arr[v]:
        A_dense_cols = A[:, item_idx_arr] * scale_arr[None, :]
        A_csc = sparse.csc_matrix(A_dense_cols)

    return c_vec, ub_vec, integrality, A_csc, b_rhs, item_idx_arr, scale_arr, any_coarse_lattice

def _reconstruct_x_from_deltas(
    deltas: np.ndarray,
    x_lb: np.ndarray,
    item_idx_arr: np.ndarray,
    scale_arr: np.ndarray,
) -> np.ndarray:
    x = x_lb.astype(np.float64).copy()
    if len(deltas) > 0:
        np.add.at(x, item_idx_arr, deltas * scale_arr)
    return x

def _broadcast_1d_param(
    val: Any,
    n: int,
    name: str,
    default_val: float,
    allow_inf: bool = False,
) -> np.ndarray:
    if val is None:
        return np.full(n, default_val, dtype=np.float64)
    if np.ndim(val) == 0:
        arr = np.full(n, float(val), dtype=np.float64)
    else:
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"{name} length mismatch: expected ({n},), got {arr.shape}.")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN values.")
    if not allow_inf and np.any(np.isinf(arr)):
        raise ValueError(f"{name} must be finite.")
    return arr
