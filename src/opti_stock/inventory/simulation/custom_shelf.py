"""Python trajectory loop supporting custom ShelfLifeDepletionPolicy callbacks."""
from __future__ import annotations

import math

import numpy as np

from opti_stock.inventory.policies import ShelfLifeDepletionPolicy
from opti_stock.inventory.simulation.kernels import _compute_desired_order_float_numba


def _simulate_trajectory_custom_shelf_policy(
    demand_mat: np.ndarray,
    target_mat: np.ndarray,
    lead_times_mat: np.ndarray,
    initial_on_hand: np.ndarray,
    cycle_time: int,
    allow_backlog: bool,
    min_order_qty_vec: np.ndarray,
    order_multiple_vec: np.ndarray,
    reorder_point_vec: np.ndarray,
    has_reorder_point: bool,
    moq_mode_code: int,
    pack_round_code: int,
    shelf_life_vec: np.ndarray,
    max_shelf_life: int,
    stockout_eps: float,
    depletion_policy: ShelfLifeDepletionPolicy,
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
]:
    """
    Flexible trajectory execution path used when a caller supplies a custom Python
    :class:`ShelfLifeDepletionPolicy` (or callable) instead of the built-in Numba `'fifo'` kernel.
    """
    n_items, n_periods = demand_mat.shape
    qty_dtype = demand_mat.dtype
    zero = qty_dtype.type(0)
    is_float = stockout_eps > 0.0
    max_lt = int(np.max(lead_times_mat)) if lead_times_mat.size > 0 else 0
    buf_len = n_periods + max(0, max_lt) + 2

    opening_inv = np.empty((n_items, n_periods), dtype=qty_dtype)
    arrivals_out = np.empty((n_items, n_periods), dtype=qty_dtype)
    on_hand_before_demand = np.empty((n_items, n_periods), dtype=qty_dtype)
    in_transit_before_order = np.empty((n_items, n_periods), dtype=qty_dtype)
    inv_pos_out = np.empty((n_items, n_periods), dtype=qty_dtype)
    order_placed = np.empty((n_items, n_periods), dtype=qty_dtype)
    sold = np.empty((n_items, n_periods), dtype=qty_dtype)
    lost_sales = np.empty((n_items, n_periods), dtype=qty_dtype)
    expired_out = np.zeros((n_items, n_periods), dtype=qty_dtype)
    closing_inv = np.empty((n_items, n_periods), dtype=qty_dtype)
    in_transit_end = np.empty((n_items, n_periods), dtype=qty_dtype)

    for i in range(n_items):
        arrivals_buf = np.zeros(buf_len, dtype=qty_dtype)
        oh = initial_on_hand[i] if initial_on_hand[i] >= zero else zero
        it = zero
        bl = zero
        sl_i = int(shelf_life_vec[i])
        c_view = np.zeros(sl_i, dtype=qty_dtype) if sl_i > 0 else np.zeros(0, dtype=qty_dtype)
        if sl_i > 0:
            c_view[sl_i - 1] = oh

        moq_f = float(min_order_qty_vec[i])
        mult_f = float(order_multiple_vec[i])
        rop_f = float(reorder_point_vec[i])

        for t in range(n_periods):
            opening_inv[i, t] = oh
            arr = arrivals_buf[t]
            arrivals_out[i, t] = arr
            if arr > zero:
                oh = oh + arr
                it = it - arr
                if is_float and it < 1e-12:
                    it = zero
                if sl_i > 0:
                    c_view[sl_i - 1] = c_view[sl_i - 1] + arr
            on_hand_before_demand[i, t] = oh
            in_transit_before_order[i, t] = it
            inv_pos = oh + it - bl
            inv_pos_out[i, t] = inv_pos

            if cycle_time <= 1 or (t % cycle_time == 0):
                qf = _compute_desired_order_float_numba(
                    float(target_mat[i, t]),
                    float(inv_pos),
                    moq_f,
                    mult_f,
                    rop_f,
                    has_reorder_point,
                    moq_mode_code,
                    pack_round_code,
                    is_float,
                    stockout_eps,
                )
            else:
                qf = 0.0

            if qf <= (stockout_eps if is_float else 0.0):
                q = zero
            elif is_float:
                q = qty_dtype.type(qf)
            else:
                q = qty_dtype.type(int(math.floor(qf + 0.5)))

            order_placed[i, t] = q
            if q > zero:
                lt = int(lead_times_mat[i, t])
                if lt <= 0:
                    oh = oh + q
                    arrivals_out[i, t] = arrivals_out[i, t] + q
                    on_hand_before_demand[i, t] = oh
                    if sl_i > 0:
                        c_view[sl_i - 1] = c_view[sl_i - 1] + q
                else:
                    arrivals_buf[t + lt] = arrivals_buf[t + lt] + q
                    it = it + q

            d = demand_mat[i, t] if demand_mat[i, t] >= zero else zero
            needed = d + bl
            if sl_i > 0:
                if oh <= zero or needed <= zero:
                    s = zero
                else:
                    s_raw = depletion_policy.deplete(c_view, float(needed) if is_float else int(needed))
                    s = qty_dtype.type(float(s_raw) if is_float else int(round(float(s_raw))))
                    if np.any(c_view < -(1e-9 if is_float else 0)):
                        raise ValueError("Custom ShelfLifeDepletionPolicy depleted cohort below 0.")
                    if is_float:
                        c_view[c_view < 1e-12] = zero
                unfulfilled = needed - s
                if is_float and unfulfilled <= stockout_eps:
                    unfulfilled = zero
                bl = unfulfilled if (allow_backlog and unfulfilled > zero) else zero
                exp_u = c_view[0]
                if is_float and exp_u < 1e-12:
                    exp_u = zero
                expired_out[i, t] = exp_u
                if sl_i > 1:
                    c_view[:-1] = c_view[1:]
                c_view[sl_i - 1] = zero
                oh = qty_dtype.type(c_view.sum())
            else:
                if oh >= needed:
                    s = needed
                    oh = oh - needed
                    unfulfilled = zero
                    bl = zero
                else:
                    s = oh
                    unfulfilled = needed - oh
                    oh = zero
                    bl = unfulfilled if allow_backlog else zero

            sold[i, t] = s
            lost_sales[i, t] = unfulfilled
            closing_inv[i, t] = oh
            in_transit_end[i, t] = it

    return (
        opening_inv,
        arrivals_out,
        on_hand_before_demand,
        in_transit_before_order,
        inv_pos_out,
        order_placed,
        sold,
        lost_sales,
        expired_out,
        closing_inv,
        in_transit_end,
    )
