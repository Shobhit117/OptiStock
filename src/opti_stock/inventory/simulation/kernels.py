"""Numba-accelerated inventory trajectory and Monte Carlo simulation kernels."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from opti_stock.ddlt import _pmf_quantile_scalar_numba


@njit(cache=True)
def _sample_lead_times_numba(
    pmfs: NumbaList,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    item_lt_idx: np.ndarray,
    u_mat: np.ndarray,
) -> np.ndarray:
    """
    Maps a `(n_items, n_days)` matrix of uniform random numbers `u_mat` in `[0, 1)`
    into integer lead times using `O(1)`-memory PMF quantile inversion.

    What it does
    ------------
    For each item `i`, looks up its lead-time distribution index `k = item_lt_idx[i]`
    and evaluates `_pmf_quantile_scalar_numba(pmfs[k], mins[k], bin_sizes[k], u_mat[i, t])`
    for every day `t`.

    Why it is needed
    ----------------
    Calling `DiscreteDistribution.sample()` inside a Python loop over thousands of items
    and days would allocate temporary CDF arrays on every call. Using `_pmf_quantile_scalar_numba`
    over a pre-generated uniform matrix `u_mat` performs inverse-CDF sampling in compiled
    machine code with zero heap allocations.

    Where it is used
    ----------------
    Called by `InventorySimulator.run` when `lead_time_mode="sample"` (with random `u_mat`)
    or `lead_time_mode="median"` (with `u_mat = 0.5`).
    """
    n_items, n_days = u_mat.shape
    out = np.empty((n_items, n_days), dtype=np.int64)
    for i in range(n_items):
        k = item_lt_idx[i]
        pmf = pmfs[k]
        mn = int(mins[k])
        bs = int(bin_sizes[k])
        for t in range(n_days):
            out[i, t] = _pmf_quantile_scalar_numba(pmf, mn, bs, float(u_mat[i, t]))
    return out

MOQ_MODE_TOP_UP = 0     # semi-continuous ("top_up"): q = 0 if raw <= 0 else max(raw, moq)

MOQ_MODE_SKIP = 1       # semi-continuous ("skip"):   q = 0 if raw < moq else raw

MOQ_MODE_ALWAYS = 2     # hard floor ("always"):      q = max(raw, moq) on review periods

PACK_ROUND_CEIL = 0     # round positive order up to next case-pack multiple

PACK_ROUND_NEAREST = 1  # round positive order to nearest case-pack multiple (respecting MOQ if > 0)

PACK_ROUND_FLOOR = 2    # round positive order down to case-pack multiple

def _parse_moq_mode(moq_mode: str) -> int:
    m = str(moq_mode).strip().lower()
    if m in ("top_up", "round_up", "semi_continuous", "bump"):
        return MOQ_MODE_TOP_UP
    if m in ("skip", "wait", "threshold"):
        return MOQ_MODE_SKIP
    if m in ("always", "hard", "min_order"):
        return MOQ_MODE_ALWAYS
    raise ValueError(
        f"Unsupported moq_mode={moq_mode!r}. Choose from 'top_up' (0 or >= MOQ by topping up), "
        "'skip' (0 or >= MOQ by waiting until deficit >= MOQ), or 'always' (always order >= MOQ on review periods)."
    )

def _parse_case_pack_rounding(case_pack_rounding: str) -> int:
    r = str(case_pack_rounding).strip().lower()
    if r == "ceil":
        return PACK_ROUND_CEIL
    if r in ("round", "nearest"):
        return PACK_ROUND_NEAREST
    if r == "floor":
        return PACK_ROUND_FLOOR
    raise ValueError(
        f"Unsupported case_pack_rounding={case_pack_rounding!r}. Choose from 'ceil', 'nearest' ('round'), or 'floor'."
    )

@njit(cache=True)
def _compute_desired_order_float_numba(
    target_val: float,
    inv_pos_val: float,
    moq_f: float,
    mult_f: float,
    rop_f: float,
    has_reorder_point: bool,
    moq_mode_code: int,
    pack_round_code: int,
    is_float: bool,
    stockout_eps: float,
) -> float:
    """
    Compute desired order quantity ``q >= 0`` for a single item on a review period, enforcing
    reorder point, MOQ (on order quantity), and case-pack lot multiples (on order quantity).
    """
    if has_reorder_point and inv_pos_val > rop_f:
        return 0.0
    raw_q = target_val - inv_pos_val
    eps_q = stockout_eps if is_float else 0.0

    if moq_mode_code == MOQ_MODE_ALWAYS:
        q_f = raw_q if raw_q > moq_f else moq_f
        if q_f <= eps_q:
            return 0.0
    elif moq_mode_code == MOQ_MODE_SKIP:
        if raw_q <= eps_q:
            return 0.0
        if moq_f > 0.0 and raw_q < moq_f - 1e-12:
            return 0.0
        q_f = raw_q
    else:  # MOQ_MODE_TOP_UP
        if raw_q <= eps_q:
            return 0.0
        q_f = moq_f if (moq_f > 0.0 and raw_q < moq_f) else raw_q

    if mult_f > 0.0:
        ratio = q_f / mult_f
        if pack_round_code == PACK_ROUND_FLOOR:
            units = math.floor(ratio + 1e-12)
        elif pack_round_code == PACK_ROUND_NEAREST:
            units = math.floor(ratio + 0.5)
        else:
            units = math.ceil(ratio - 1e-12)
        q_f = units * mult_f
        if moq_f > 0.0:
            min_units = math.ceil(moq_f / mult_f - 1e-12)
            min_valid = min_units * mult_f
            if q_f < min_valid - 1e-12:
                if moq_mode_code == MOQ_MODE_SKIP and pack_round_code == PACK_ROUND_FLOOR:
                    return 0.0
                q_f = min_valid
        elif q_f <= eps_q:
            return 0.0
    return q_f

@njit(cache=True)
def _deplete_fifo_numba(
    cohort_row: np.ndarray,
    shelf_life_i: int,
    needed,
    zero,
    is_float: bool,
):
    """Deplete up to ``needed`` units from ``cohort_row[0 .. shelf_life_i - 1]`` oldest-first (FIFO)."""
    rem = needed
    sold_val = zero
    for a in range(shelf_life_i):
        avail_a = cohort_row[a]
        if avail_a <= zero:
            continue
        if avail_a >= rem:
            cohort_row[a] = avail_a - rem
            if is_float and cohort_row[a] < 1e-12:
                cohort_row[a] = zero
            sold_val = sold_val + rem
            rem = zero
            break
        else:
            sold_val = sold_val + avail_a
            rem = rem - avail_a
            cohort_row[a] = zero
    return sold_val

@njit(parallel=True, cache=True)
def _simulate_inventory_trajectory_ext_numba(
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
    Dtype-polymorphic (`int64` or `float64`) parallel Numba kernel simulating multi-period
    order-up-to replenishment across ``n_items`` in parallel (`prange(n_items)`) with:
    - Order-quantity MOQ (`top_up`, `skip`, or `always`) and case-pack lot multiples (`ceil`, `nearest`, `floor`),
    - Optional finite FIFO shelf-life age-cohort tracking and expiration (`expired_out`).
    """
    n_items, n_periods = demand_mat.shape
    qty_dtype = demand_mat.dtype
    zero = demand_mat.dtype.type(0)
    is_float = stockout_eps > 0.0

    max_lt = 0
    for i in range(n_items):
        for t in range(n_periods):
            if lead_times_mat[i, t] > max_lt:
                max_lt = int(lead_times_mat[i, t])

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

    buf_len = n_periods + max_lt + 2

    for i in prange(n_items):
        arrivals_buf = np.zeros(buf_len, dtype=qty_dtype)
        oh = initial_on_hand[i]
        if oh < zero:
            oh = zero
        it = zero
        bl = zero
        sl_i = int(shelf_life_vec[i]) if max_shelf_life > 0 else 0
        cohort_row = np.zeros(sl_i, dtype=qty_dtype) if sl_i > 0 else np.zeros(0, dtype=qty_dtype)
        if sl_i > 0:
            cohort_row[sl_i - 1] = oh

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
                    cohort_row[sl_i - 1] = cohort_row[sl_i - 1] + arr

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
                q = demand_mat.dtype.type(qf)
            else:
                q = demand_mat.dtype.type(int(math.floor(qf + 0.5)))

            order_placed[i, t] = q

            if q > zero:
                lt = int(lead_times_mat[i, t])
                if lt <= 0:
                    oh = oh + q
                    arrivals_out[i, t] = arrivals_out[i, t] + q
                    on_hand_before_demand[i, t] = oh
                    if sl_i > 0:
                        cohort_row[sl_i - 1] = cohort_row[sl_i - 1] + q
                else:
                    arrivals_buf[t + lt] = arrivals_buf[t + lt] + q
                    it = it + q

            d = demand_mat[i, t]
            if d < zero:
                d = zero
            needed = d + bl

            if sl_i > 0:
                if oh <= zero or needed <= zero:
                    s = zero
                else:
                    s = _deplete_fifo_numba(cohort_row, sl_i, needed, zero, is_float)
                unfulfilled = needed - s
                if is_float and unfulfilled <= stockout_eps:
                    unfulfilled = zero
                bl = unfulfilled if (allow_backlog and unfulfilled > zero) else zero

                exp_u = cohort_row[0]
                if is_float and exp_u < 1e-12:
                    exp_u = zero
                expired_out[i, t] = exp_u
                new_oh = zero
                for a in range(sl_i - 1):
                    v_next = cohort_row[a + 1]
                    cohort_row[a] = v_next
                    new_oh = new_oh + v_next
                cohort_row[sl_i - 1] = zero
                oh = new_oh
            else:
                if oh >= needed:
                    s = needed
                    oh = oh - needed
                    if is_float and oh < 1e-12:
                        oh = zero
                    unfulfilled = zero
                    bl = zero
                else:
                    s = oh
                    unfulfilled = needed - oh
                    if is_float and unfulfilled <= stockout_eps:
                        unfulfilled = zero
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

@njit(cache=True)
def _simulate_inventory_trajectory_core_numba(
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
    stockout_eps: float,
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
]:
    """Backward-compatible 10-output trajectory wrapper around :func:`_simulate_inventory_trajectory_ext_numba`."""
    n_items = demand_mat.shape[0]
    sl_zeros = np.zeros(n_items, dtype=np.int64)
    (
        opening_inv,
        arrivals_out,
        on_hand_before_demand,
        in_transit_before_order,
        inv_pos_out,
        order_placed,
        sold,
        lost_sales,
        _expired_out,
        closing_inv,
        in_transit_end,
    ) = _simulate_inventory_trajectory_ext_numba(
        demand_mat,
        target_mat,
        lead_times_mat,
        initial_on_hand,
        cycle_time,
        allow_backlog,
        min_order_qty_vec,
        order_multiple_vec,
        reorder_point_vec,
        has_reorder_point,
        MOQ_MODE_TOP_UP,
        PACK_ROUND_CEIL,
        sl_zeros,
        0,
        stockout_eps,
    )
    return (
        opening_inv,
        arrivals_out,
        on_hand_before_demand,
        in_transit_before_order,
        inv_pos_out,
        order_placed,
        sold,
        lost_sales,
        closing_inv,
        in_transit_end,
    )

@njit(cache=True)
def _simulate_inventory_trajectory_numba(
    demand_mat: np.ndarray,
    target_mat: np.ndarray,
    lead_times_mat: np.ndarray,
    initial_on_hand: np.ndarray,
    cycle_time: int = 1,
    allow_backlog: bool = False,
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
]:
    """
    Parallel Numba kernel simulating multi-period order-up-to replenishment across
    `n_items` and `n_periods` for either `int64` or `float64` quantity matrices.
    """
    n_items = demand_mat.shape[0]
    zeros_q = np.zeros(n_items, dtype=demand_mat.dtype)
    eps = 0.0 if demand_mat.dtype == np.dtype(np.int64) else 1e-9
    return _simulate_inventory_trajectory_core_numba(
        demand_mat,
        target_mat,
        lead_times_mat,
        initial_on_hand,
        cycle_time,
        allow_backlog,
        zeros_q,
        zeros_q,
        zeros_q,
        False,
        eps,
    )

@njit(parallel=True, cache=True)
def _simulate_inventory_mc_ext_numba(
    demand_mat: np.ndarray,
    target_mat: np.ndarray,
    pmfs: NumbaList,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    item_lt_idx: np.ndarray,
    initial_on_hand: np.ndarray,
    u_cube: np.ndarray,
    cycle_time: int,
    allow_backlog: bool,
    warmup_periods: int,
    min_order_qty_vec: np.ndarray,
    order_multiple_vec: np.ndarray,
    reorder_point_vec: np.ndarray,
    has_reorder_point: bool,
    moq_mode_code: int,
    pack_round_code: int,
    shelf_life_vec: np.ndarray,
    max_shelf_life: int,
    stockout_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Dtype-polymorphic (`int64` or `float64`) parallel Monte Carlo kernel simulating ``n_sims``
    independent stochastic lead-time replications with order MOQ, case-pack multiples, and
    optional FIFO shelf-life expiration.
    """
    n_sims, n_items, n_periods = u_cube.shape
    qty_dtype = demand_mat.dtype
    zero = demand_mat.dtype.type(0)
    is_float = stockout_eps > 0.0

    max_lt = 0
    for k in range(len(pmfs)):
        hi = int(mins[k]) + int(bin_sizes[k]) * (len(pmfs[k]) - 1)
        if hi > max_lt:
            max_lt = hi
    buf_len = n_periods + max_lt + 2

    tot_sold = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_imm_sold = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_lost = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_ordered = np.zeros((n_sims, n_items), dtype=qty_dtype)
    tot_expired = np.zeros((n_sims, n_items), dtype=qty_dtype)
    sum_closing_inv = np.zeros((n_sims, n_items), dtype=qty_dtype)
    stockout_periods = np.zeros((n_sims, n_items), dtype=np.int64)

    for sim in prange(n_sims):
        for i in range(n_items):
            arrivals_buf = np.zeros(buf_len, dtype=qty_dtype)
            oh = initial_on_hand[i]
            if oh < zero:
                oh = zero
            it = zero
            bl = zero
            sl_i = int(shelf_life_vec[i]) if max_shelf_life > 0 else 0
            cohort_row = np.zeros(sl_i, dtype=qty_dtype) if sl_i > 0 else np.zeros(0, dtype=qty_dtype)
            if sl_i > 0:
                cohort_row[sl_i - 1] = oh

            moq_f = float(min_order_qty_vec[i])
            mult_f = float(order_multiple_vec[i])
            rop_f = float(reorder_point_vec[i])
            k_lt = item_lt_idx[i]
            pmf = pmfs[k_lt]
            mn = int(mins[k_lt])
            bs = int(bin_sizes[k_lt])

            s_acc = zero
            imm_acc = zero
            l_acc = zero
            o_acc = zero
            e_acc = zero
            c_acc = zero
            so_acc = 0

            for t in range(n_periods):
                arr = arrivals_buf[t]
                if arr > zero:
                    oh = oh + arr
                    it = it - arr
                    if is_float and it < 1e-12:
                        it = zero
                    if sl_i > 0:
                        cohort_row[sl_i - 1] = cohort_row[sl_i - 1] + arr

                inv_pos = oh + it - bl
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
                    q = demand_mat.dtype.type(qf)
                else:
                    q = demand_mat.dtype.type(int(math.floor(qf + 0.5)))

                if t >= warmup_periods:
                    o_acc = o_acc + q

                if q > zero:
                    lt = _pmf_quantile_scalar_numba(pmf, mn, bs, float(u_cube[sim, i, t]))
                    if lt <= 0:
                        oh = oh + q
                        if sl_i > 0:
                            cohort_row[sl_i - 1] = cohort_row[sl_i - 1] + q
                    else:
                        arrivals_buf[t + lt] = arrivals_buf[t + lt] + q
                        it = it + q

                d = demand_mat[i, t]
                if d < zero:
                    d = zero
                needed = d + bl
                exp_u = zero

                if sl_i > 0:
                    if oh <= zero or needed <= zero:
                        s = zero
                    else:
                        s = _deplete_fifo_numba(cohort_row, sl_i, needed, zero, is_float)
                    unfulfilled = needed - s
                    if is_float and unfulfilled <= stockout_eps:
                        unfulfilled = zero
                    bl = unfulfilled if (allow_backlog and unfulfilled > zero) else zero
                    exp_u = cohort_row[0]
                    if is_float and exp_u < 1e-12:
                        exp_u = zero
                    new_oh = zero
                    for a in range(sl_i - 1):
                        v_next = cohort_row[a + 1]
                        cohort_row[a] = v_next
                        new_oh = new_oh + v_next
                    cohort_row[sl_i - 1] = zero
                    oh = new_oh
                else:
                    if oh >= needed:
                        s = needed
                        oh = oh - needed
                        if is_float and oh < 1e-12:
                            oh = zero
                        unfulfilled = zero
                        bl = zero
                    else:
                        s = oh
                        unfulfilled = needed - oh
                        if is_float and unfulfilled <= stockout_eps:
                            unfulfilled = zero
                        oh = zero
                        bl = unfulfilled if allow_backlog else zero

                if t >= warmup_periods:
                    s_acc = s_acc + s
                    unmet_new = d if unfulfilled > d else unfulfilled
                    imm_acc = imm_acc + (d - unmet_new)
                    l_acc = l_acc + unfulfilled
                    e_acc = e_acc + exp_u
                    c_acc = c_acc + oh
                    if unfulfilled > (stockout_eps if is_float else zero):
                        so_acc += 1

            tot_sold[sim, i] = s_acc
            tot_imm_sold[sim, i] = imm_acc
            tot_lost[sim, i] = l_acc
            tot_ordered[sim, i] = o_acc
            tot_expired[sim, i] = e_acc
            sum_closing_inv[sim, i] = c_acc
            stockout_periods[sim, i] = so_acc

    return tot_sold, tot_imm_sold, tot_lost, tot_ordered, tot_expired, sum_closing_inv, stockout_periods

def _simulate_inventory_mc_numba(
    demand_mat: np.ndarray,
    target_mat: np.ndarray,
    pmfs: NumbaList,
    mins: np.ndarray,
    bin_sizes: np.ndarray,
    item_lt_idx: np.ndarray,
    initial_on_hand: np.ndarray,
    u_cube: np.ndarray,
    cycle_time: int = 1,
    allow_backlog: bool = False,
    warmup_periods: int = 0,
    min_order_qty_vec: np.ndarray | None = None,
    order_multiple_vec: np.ndarray | None = None,
    reorder_point_vec: np.ndarray | None = None,
    has_reorder_point: bool = False,
    stockout_eps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible 5-output Monte Carlo wrapper around :func:`_simulate_inventory_mc_ext_numba`."""
    n_items = demand_mat.shape[0]
    zeros_q = np.zeros(n_items, dtype=demand_mat.dtype)
    moq_v = zeros_q if min_order_qty_vec is None else min_order_qty_vec
    mult_v = zeros_q if order_multiple_vec is None else order_multiple_vec
    rop_v = zeros_q if reorder_point_vec is None else reorder_point_vec
    sl_zeros = np.zeros(n_items, dtype=np.int64)
    tot_s, _tot_imm, tot_l, tot_o, _tot_exp, sum_c, so_p = _simulate_inventory_mc_ext_numba(
        demand_mat,
        target_mat,
        pmfs,
        mins,
        bin_sizes,
        item_lt_idx,
        initial_on_hand,
        u_cube,
        cycle_time,
        allow_backlog,
        warmup_periods,
        moq_v,
        mult_v,
        rop_v,
        has_reorder_point,
        MOQ_MODE_TOP_UP,
        PACK_ROUND_CEIL,
        sl_zeros,
        0,
        stockout_eps,
    )
    return tot_s, tot_l, tot_o, sum_c, so_p
